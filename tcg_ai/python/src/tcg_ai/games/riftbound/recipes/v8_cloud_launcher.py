"""V8 云端训练一键编排与硬安全门禁启动器（4090-2 标准运行手册生成与静态校验）

统一编排并实时通过各真实 CLI 入口的 `parse_args` 校验 4 类云端训练与上线门禁计划：
- **Plan A**：`Human-BC-V1 -> Human-BC-V2` 无损续训（基于 `v8_value_fixed_rl.yaml`，开启
  `--smooth-terminal-only`、`--enable-raw-head`、`--pub-priv-raw-blend 0.25`、
  `--value-residual-max-grad-norm 1.0`，可选挂接错题残局库 `--endgame-bank-jsonl`，并强制
  配套 `TCG 训练实时可视化面板维护约定` 的每 500 轮 R-Elo 无中断守护）；
- **Plan B**：Worst-5 高吞吐定向克星（基于 `exploiter_fast_worst5.yaml`，启用
  `--hotstart-latest-main`、`--focus-decks <scorecard.json>`、`--microbatch-accumulate 4`
  与 `--overlap-accumulation`）；
- **Plan C**：P4 原型专精回蒸主网（对接 `distill_pipeline.py` 注册表与 `distillation/train.py`，
  贯通 `--value-head-residual-dim 128`、`--value-residual-lr-scale 1.5` 与热启动双条件早停
  `--warm-early-stop-spec-acc 0.92`）；
- **Plan D**：双口径 `leaf_greedy` 6 维 Scorecard 体检 + `training_audit.py` 五红线自动化上线守门；
- **Plan E**：V8.5 思维链离线三阶段训练与验收流水线（基于 `train_cot_v8_cli.py`，默认启用
  `--disable-window-residual --nontrivial-eval-filter`，落盘 `cot_v8_adapter.safetensors` 后
  通过 `TCG_COT_ADAPTER_PATH` 一键接入工作台）。

内置硬安全门禁：
1. 全部命令参数实调各目标模块真实 `parse_args` 校验（杜绝拼写错位或非法组合上云踩坑）；
2. 多任务并发拓扑严格核验物理 GPU 索引、宿主机占用卡与物理 CPU 核范围互不重叠（冲突即抛 `ValueError`）；
3. 强制注入 `MALLOC_MMAP_THRESHOLD_=268435456`、`MALLOC_TRIM_THRESHOLD_=-1` 与显式 `CUDA_VISIBLE_DEVICES`。
"""

from __future__ import annotations

import argparse
import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from tcg_ai.common.cli import recipes as recipes_mod
from tcg_ai.common.cli import train as train_cli
from tcg_ai.common.cli import train_exploiter as exploiter_cli
from tcg_ai.common.evaluation import scorecard as scorecard_cli
from tcg_ai.common.training.distillation import train as distill_cli
from tcg_ai.common.training.distributed.async_p0 import parse_cpu_core_list
from tcg_ai.games.riftbound.evaluation import train_cot_v8_cli as cot_cli
from tcg_ai.games.riftbound.evaluation import training_audit as audit_cli

LAUNCHER_SCHEMA = "v8-cloud-launcher/1"

#: 4090-2 长跑多进程内存防碎片强制环境变量（Rust EnvPool + PyTorch 必须注入）。
REQUIRED_MALLOC_ENV: dict[str, str] = {
    "MALLOC_MMAP_THRESHOLD_": "268435456",
    "MALLOC_TRIM_THRESHOLD_": "-1",
}


def parse_core_spec_union(spec: str) -> set[int]:
    """解析单组或多进程分号/冒号分隔的物理 CPU 核规格（如 `'0-15;16-31'`）为并集

    Args:
        spec: CPU 核范围字符串，支持逗号、连字符以及分号/冒号分隔的多 rank 核组。

    Returns:
        所有涉及的物理核编号集合。

    Raises:
        ValueError: 核规格为空、语法错误或同一作业内不同 rank 核组互相重叠。
    """
    sep = ";" if ";" in spec else ":"
    groups = [g.strip() for g in spec.split(sep) if g.strip()]
    if not groups:
        raise ValueError(f"empty CPU core specification: {spec!r}")
    union: set[int] = set()
    for idx, grp in enumerate(groups):
        cores = set(parse_cpu_core_list(grp))
        overlap = union & cores
        if overlap:
            raise ValueError(f"intra-job CPU core overlap at rank group {idx}: {sorted(overlap)}")
        union.update(cores)
    return union


def format_core_ranges(cores: Sequence[int] | set[int]) -> str:
    """将整数物理核集合压缩为紧凑的 `taskset -c` 区间字符串（如 `'0-31'`）"""
    ordered = sorted(set(int(c) for c in cores))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for cur in ordered[1:]:
        if cur == prev + 1:
            prev = cur
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = cur
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


@dataclass(frozen=True)
class ResourceAllocation:
    """单个云端作业的物理 GPU、物理 CPU 核与禁碰卡隔离配置

    Attributes:
        job_name: 作业可读名称。
        gpus: 本作业独占使用的物理 GPU 索引元组（空元组表示纯 CPU 作业）。
        cpu_cores: 分配给本作业的物理 CPU 核规格（双卡主训可用 `'0-15;16-31'` 按 rank 切分）。
        forbid_gpus: 本作业显式禁止触碰的物理 GPU 索引元组（如守护进程禁碰主网与宿主机他人卡）。
    """

    job_name: str
    gpus: tuple[int, ...]
    cpu_cores: str
    forbid_gpus: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.job_name.strip():
            raise ValueError("job_name must be non-empty")
        if any(g < 0 for g in self.gpus) or len(set(self.gpus)) != len(self.gpus):
            raise ValueError(f"invalid or duplicate GPUs for {self.job_name}: {self.gpus}")
        if any(g < 0 for g in self.forbid_gpus):
            raise ValueError(f"invalid forbid_gpus for {self.job_name}: {self.forbid_gpus}")
        gpu_conflict = set(self.gpus) & set(self.forbid_gpus)
        if gpu_conflict:
            raise ValueError(f"{self.job_name} requests forbidden GPUs: {sorted(gpu_conflict)}")
        parse_core_spec_union(self.cpu_cores)

    @property
    def core_set(self) -> set[int]:
        """返回本作业占用的全部物理 CPU 核编号集合"""
        return parse_core_spec_union(self.cpu_cores)

    @property
    def cuda_visible_devices(self) -> str:
        """返回应注入本作业的 `CUDA_VISIBLE_DEVICES` 环境变量值"""
        return ",".join(str(g) for g in self.gpus)


@dataclass(frozen=True)
class CloudJobSpec:
    """单条经过编排与校验的云端作业规格

    Attributes:
        plan_id: 计划编号（如 `plan_a_main`、`plan_a_watcher`、`plan_b_exploiter`）。
        title: 中文标题说明。
        launcher: 启动方式（`python` 或 `torchrun`）。
        target: Python 模块路径（如 `tcg_ai.common.cli.train`）或独立脚本路径。
        is_module: `True` 表示以 `-m <target>` 运行，`False` 表示直接运行脚本路径。
        argv: 传给目标入口的参数列表。
        env: 启动前注入的完整环境变量字典（含内存分配器参数与 `CUDA_VISIBLE_DEVICES`）。
        resources: 物理卡与物理核隔离配置。
        notes: 可选运维注意事项列表。
    """

    plan_id: str
    title: str
    launcher: Literal["python", "torchrun"]
    target: str
    is_module: bool
    argv: tuple[str, ...]
    env: dict[str, str]
    resources: ResourceAllocation
    notes: tuple[str, ...] = ()

    def shell_command(
        self,
        *,
        python_bin: str = ".venv/bin/python",
        torchrun_bin: str = ".venv/bin/torchrun",
        master_port: int = 29501,
    ) -> str:
        """渲染可直接在 `4090-2` bash 中执行的完整隔离启动命令"""
        env_prefix = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in sorted(self.env.items()))
        core_range = format_core_ranges(self.resources.core_set)
        taskset_prefix = f"taskset -c {core_range}" if core_range else ""
        if self.launcher == "torchrun":
            nproc = max(1, len(self.resources.gpus))
            exec_parts = [
                torchrun_bin,
                f"--nproc_per_node={nproc}",
                f"--master_port={master_port}",
                "-m" if self.is_module else "",
                self.target,
                *self.argv,
            ]
        else:
            exec_parts = [python_bin, "-m" if self.is_module else "", self.target, *self.argv]
        cmd_body = " ".join(shlex.quote(p) for p in exec_parts if p)
        parts = [p for p in (env_prefix, taskset_prefix, cmd_body) if p]
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的作业字典"""
        return {
            "plan_id": self.plan_id,
            "title": self.title,
            "launcher": self.launcher,
            "target": self.target,
            "is_module": self.is_module,
            "argv": list(self.argv),
            "env": dict(self.env),
            "resources": {
                "job_name": self.resources.job_name,
                "gpus": list(self.resources.gpus),
                "cpu_cores": self.resources.cpu_cores,
                "forbid_gpus": list(self.resources.forbid_gpus),
            },
            "notes": list(self.notes),
            "shell_command": self.shell_command(),
        }


def _build_env(
    resources: ResourceAllocation,
    *,
    tcg_data_dir: str,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    rank_count = max(1, len(resources.gpus)) if ";" in resources.cpu_cores or ":" in resources.cpu_cores else 1
    threads_per_rank = max(1, min(8, len(resources.core_set) // rank_count))
    env: dict[str, str] = {
        **REQUIRED_MALLOC_ENV,
        "CUDA_VISIBLE_DEVICES": resources.cuda_visible_devices,
        "TCG_DATA_DIR": tcg_data_dir,
        "OMP_NUM_THREADS": str(threads_per_rank),
        "RAYON_NUM_THREADS": str(threads_per_rank),
    }
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


def build_plan_a_human_bc_v2(
    *,
    run_dir: str,
    pack: str,
    decks: str,
    embeddings: str,
    tcg_data_dir: str,
    gpus: tuple[int, ...] = (2, 3),
    cpu_cores: str = "0-15;16-31",
    resume_ckpt: str | None = None,
    init_checkpoint: str | None = None,
    total_updates: int = 30_000,
    lr: float = 3e-5,
    pub_priv_raw_blend: float = 0.25,
    value_residual_max_grad_norm: float = 1.0,
    endgame_bank_jsonl: str | None = None,
    endgame_mix_prob: float = 0.15,
    endgame_warmup_updates: int = 500,
    endgame_holdout_series: str | None = None,
    external_exploiter_dir: str | None = None,
    use_recipe: bool = True,
    watcher_script: str = "tools/tcg-train-monitor/watch_relo_500u.py",
    watcher_cpu_cores: str = "32-39",
    watcher_prefer_gpus: tuple[int, ...] = (4, 5, 6),
    host_occupied_gpus: tuple[int, ...] = (0, 1, 7),
    compat_load_watcher: bool = False,
) -> tuple[CloudJobSpec, CloudJobSpec]:
    """构建 Plan A（`Human-BC-V1 -> Human-BC-V2` 无损续训）及配套 500 轮 R-Elo 无中断守护

    Args:
        run_dir: 本轮实验根目录（主训输出位于 `<run_dir>/main`，评测输出位于 `<run_dir>/evals`）。
        pack: 冻结规则包 `.tcgpak` 路径。
        decks: 训练构筑目录路径。
        embeddings: BGE-M3 外置卡文 `.safetensors` 路径。
        tcg_data_dir: 远端 `TCG_DATA_DIR` 路径。
        gpus: 主训独占物理 GPU 元组（默认双卡 `(2, 3)`）。
        cpu_cores: 按 rank 分号隔离的物理 CPU 核规格（默认 `'0-15;16-31'`）。
        resume_ckpt: 续训完整断点路径（与 `init_checkpoint` 二选一；若均为空则默认指向 `<run_dir>/main/latest.pt`）。
        init_checkpoint: 热启动推理权重路径（与 `resume_ckpt` 互斥）。
        total_updates: 目标总更新步数。
        lr: 主网学习率。
        pub_priv_raw_blend: 无偏原奖特权混合权重（默认 `0.25`）。
        value_residual_max_grad_norm: 128d 公开价值残差旁路独立梯度裁剪上限（默认 `1.0`）。
        endgame_bank_jsonl: 可选错题残局库 JSONL 路径（传入时自动挂接残局重置课表）。
        endgame_mix_prob: 启用残局库时的稳态重置混合比例（默认 `0.15`）。
        endgame_warmup_updates: 残局重置比例爬坡步数（默认 `500`）。
        endgame_holdout_series: 可选额外禁入留出集 `series_id` 清单路径。
        external_exploiter_dir: 可选监听克星毕业共享目录（缺省 `<run_dir>/graduates`）。
        use_recipe: 是否通过 `--recipe v8_value_fixed_rl` 启动（默认 `True`）。
        watcher_script: R-Elo 500 轮守护脚本路径。
        watcher_cpu_cores: 守护进程物理 CPU 核范围（须与主训及其他作业互不重叠）。
        watcher_prefer_gpus: 守护进程首选空闲评测 GPU 列表。
        host_occupied_gpus: 宿主机他人占用卡（自动并入守护 `--forbid-gpus`）。
        compat_load_watcher: 是否向守护脚本透传 `--compat-load`（跨卡包权重同台评测时开启）。

    Returns:
        `(main_job, watcher_job)` 二元组。
    """
    if resume_ckpt and init_checkpoint:
        raise ValueError("resume_ckpt and init_checkpoint are mutually exclusive")
    main_out = f"{run_dir.rstrip('/')}/main"
    grads_dir = external_exploiter_dir or f"{run_dir.rstrip('/')}/graduates"

    argv: list[str] = []
    if use_recipe:
        argv.extend(["--recipe", "v8_value_fixed_rl"])
    else:
        argv.extend(
            [
                "--tier",
                "auto",
                "--payment-version",
                "2",
                "--fold-equivalent-runes",
                "--suppress-basic-runes",
                "--enable-transition",
                "--threaded-prefetch",
                "--pub-vtrace-weight",
                "0.5",
                "--pub-value-smoothing",
                "0.03",
                "--async-dual-stream",
                "--async-max-lag",
                "1",
                "--num-envs",
                "256",
                "--unroll-steps",
                "16",
                "--learner-chunk-steps",
                "4",
                "--keep-k-chunks",
                "2",
                "--bf16",
            ]
        )
    argv.extend(
        [
            "--out-dir",
            main_out,
            "--pack",
            pack,
            "--decks",
            decks,
            "--embeddings",
            embeddings,
            "--external-exploiter-dir",
            grads_dir,
            "--smooth-terminal-only",
            "--value-head-residual-dim",
            "128",
            "--value-residual-max-grad-norm",
            str(value_residual_max_grad_norm),
            "--enable-raw-head",
            "--pub-priv-raw-blend",
            str(pub_priv_raw_blend),
            "--lr",
            str(lr),
            "--total-updates",
            str(total_updates),
            "--cpu-affinity-per-rank",
            cpu_cores,
        ]
    )
    if init_checkpoint:
        argv.extend(["--init-checkpoint", init_checkpoint])
    else:
        argv.extend(["--resume", resume_ckpt or f"{main_out}/latest.pt"])
    if endgame_bank_jsonl:
        argv.extend(
            [
                "--endgame-bank-jsonl",
                endgame_bank_jsonl,
                "--endgame-mix-prob",
                str(endgame_mix_prob),
                "--endgame-warmup-updates",
                str(endgame_warmup_updates),
            ]
        )
        if endgame_holdout_series:
            argv.extend(["--endgame-holdout-series", endgame_holdout_series])

    main_res = ResourceAllocation(
        job_name="plan_a_main",
        gpus=tuple(gpus),
        cpu_cores=cpu_cores,
        forbid_gpus=tuple(host_occupied_gpus),
    )
    main_job = CloudJobSpec(
        plan_id="plan_a_main",
        title="Plan A：Human-BC-V1 -> Human-BC-V2 价值修复无损续训（v8_value_fixed_rl）",
        launcher="torchrun" if len(gpus) > 1 else "python",
        target="tcg_ai.common.cli.train",
        is_module=True,
        argv=tuple(argv),
        env=_build_env(main_res, tcg_data_dir=tcg_data_dir),
        resources=main_res,
        notes=(
            "默认启用 --smooth-terminal-only 根除 16 步 TD 自举复合平滑收缩畸变。",
            "续训旧 Human-BC-V1 latest.pt 时自动零初始化挂载 385 参数 delta_raw 且逐位保留原 AdamW 动量。",
        ),
    )

    forbid_all = tuple(sorted(set(gpus) | set(host_occupied_gpus)))
    eff_prefer = tuple(g for g in watcher_prefer_gpus if g not in forbid_all)
    watcher_argv: list[str] = [
        "--run-dir",
        run_dir,
        "--interval",
        "500",
        "--pack",
        pack,
        "--decks",
        decks,
        "--embeddings",
        embeddings,
        "--forbid-gpus",
        ",".join(str(g) for g in forbid_all),
    ]
    if eff_prefer:
        watcher_argv.extend(["--prefer-gpus", ",".join(str(g) for g in eff_prefer)])
    if compat_load_watcher:
        watcher_argv.append("--compat-load")

    watcher_res = ResourceAllocation(
        job_name="plan_a_watcher",
        gpus=(),
        cpu_cores=watcher_cpu_cores,
        forbid_gpus=forbid_all,
    )
    watcher_job = CloudJobSpec(
        plan_id="plan_a_watcher",
        title="Plan A 伴随守护：无中断每 500 轮官方 R-Elo 评测与五面板事件追踪",
        launcher="python",
        target=watcher_script,
        is_module=False,
        argv=tuple(watcher_argv),
        env=_build_env(watcher_res, tcg_data_dir=tcg_data_dir),
        resources=watcher_res,
        notes=(
            "严格遵循《TCG 训练实时可视化面板维护约定》：通过 --forbid-gpus 硬锁主网与他人占用卡。",
            "守护主进程不常驻 GPU，仅在逢 500 轮且首选卡空闲（<500 MiB 且无进程）时拉起评测并立即放卡。",
        ),
    )
    return main_job, watcher_job


def build_plan_b_exploiter_worst5(
    *,
    run_dir: str,
    pack: str,
    decks: str,
    embeddings: str,
    initial_target: str,
    scorecard_json: str,
    tcg_data_dir: str,
    gpu: int = 4,
    cpu_cores: str = "40-55",
    focus_deck_prob: float = 0.70,
    microbatch_accumulate: int = 4,
    num_envs: int = 512,
    use_recipe: bool = True,
    host_occupied_gpus: tuple[int, ...] = (0, 1, 7),
) -> CloudJobSpec:
    """构建 Plan B（Worst-5 高吞吐定向克星，直连最新主网权重）"""
    root = run_dir.rstrip("/")
    argv: list[str] = []
    if use_recipe:
        argv.extend(["--recipe", "exploiter_fast_worst5"])
    else:
        argv.extend(
            [
                "--exploiter-v3",
                "--payment-version",
                "2",
                "--fold-equivalent-runes",
                "--suppress-basic-runes",
                "--threaded-prefetch",
                "--unroll-steps",
                "16",
                "--learner-chunk-steps",
                "4",
                "--keep-k-chunks",
                "2",
                "--bf16",
            ]
        )
    argv.extend(
        [
            "--out-dir",
            f"{root}/me_worst5",
            "--graduates-dir",
            f"{root}/graduates",
            "--initial-target",
            initial_target,
            "--target-watch-dir",
            f"{root}/main/snapshots",
            "--hotstart-latest-main",
            "--focus-decks",
            scorecard_json,
            "--focus-deck-prob",
            str(focus_deck_prob),
            "--num-envs",
            str(num_envs),
            "--microbatch-accumulate",
            str(microbatch_accumulate),
            "--overlap-accumulation",
            "--pack",
            pack,
            "--decks",
            decks,
            "--embeddings",
            embeddings,
        ]
    )
    res = ResourceAllocation(
        job_name="plan_b_exploiter",
        gpus=(int(gpu),),
        cpu_cores=cpu_cores,
        forbid_gpus=tuple(host_occupied_gpus),
    )
    eff_frames = num_envs * 16 * microbatch_accumulate
    return CloudJobSpec(
        plan_id="plan_b_exploiter",
        title="Plan B：Worst-5 高吞吐定向克星（exploiter_fast_worst5）",
        launcher="python",
        target="tcg_ai.common.cli.train_exploiter",
        is_module=True,
        argv=tuple(argv),
        env=_build_env(res, tcg_data_dir=tcg_data_dir),
        resources=res,
        notes=(
            (
                f"单步有效批大小 {eff_frames:,} 帧（{num_envs}×16×{microbatch_accumulate}），"
                "配 --overlap-accumulation 隐藏采样空泡。"
            ),
            "通过 --focus-decks 直接解析 scorecard.py 最新 Worst-5 构筑并保持同发牌配对换席零座位偏置。",
        ),
    )


def build_plan_c_p4_distill(
    *,
    out_dir: str,
    pack: str,
    decks: str,
    embeddings: str,
    teacher_registry: str,
    init_student: str,
    tcg_data_dir: str,
    gpus: tuple[int, ...] = (5,),
    cpu_cores: str = "56-71",
    tier: str = "tiny",
    value_head_residual_dim: int = 128,
    value_residual_lr_scale: float = 1.5,
    warm_early_stop_winrate: float = 0.495,
    warm_early_stop_spec_acc: float = 0.92,
    total_frames: int = 40_000_000,
    d1_frames: int = 15_000_000,
    host_occupied_gpus: tuple[int, ...] = (0, 1, 7),
) -> CloudJobSpec:
    """构建 Plan C（P4 原型专精 → 通用主网协同回蒸命令）"""
    argv = [
        "--out-dir",
        out_dir,
        "--pack",
        pack,
        "--decks",
        decks,
        "--embeddings",
        embeddings,
        "--teacher-registry",
        teacher_registry,
        "--init-student",
        init_student,
        "--tier",
        tier,
        "--enable-transition",
        "--value-head-residual-dim",
        str(value_head_residual_dim),
        "--value-residual-lr-scale",
        str(value_residual_lr_scale),
        "--warm-early-stop-winrate",
        str(warm_early_stop_winrate),
        "--warm-early-stop-spec-acc",
        str(warm_early_stop_spec_acc),
        "--total-frames",
        str(total_frames),
        "--d1-frames",
        str(d1_frames),
        "--payment-version",
        "2",
        "--fold-equivalent-runes",
        "--suppress-basic-runes",
        "--bf16",
    ]
    res = ResourceAllocation(
        job_name="plan_c_distill",
        gpus=tuple(gpus),
        cpu_cores=cpu_cores,
        forbid_gpus=tuple(host_occupied_gpus),
    )
    return CloudJobSpec(
        plan_id="plan_c_distill",
        title="Plan C：P4 原型专精回蒸主网（128d 残差贯通 + 1.5× 独立学习率 + 双条件早停）",
        launcher="torchrun" if len(gpus) > 1 else "python",
        target="tcg_ai.common.training.distillation.train",
        is_module=True,
        argv=tuple(argv),
        env=_build_env(res, tcg_data_dir=tcg_data_dir),
        resources=res,
        notes=(
            (
                "前置使用 python -m tcg_ai.games.riftbound.specialization.distill_pipeline "
                "筛过五重门禁生成 teachers_gN.json。"
            ),
            "热启动双条件早停要求全局胜率 >= 49.5% 且专精 Top-1 拟合率 >= 92%，彻底防止第 0 步误停。",
        ),
    )


def build_plan_d_scorecard_and_audit(
    *,
    checkpoint_name: str,
    candidate_weights: str,
    opponent_weights: str,
    pack: str,
    decks: str,
    embeddings: str,
    relo_jsonl: str,
    out_dir: str,
    tcg_data_dir: str,
    gpu: int = 6,
    cpu_cores: str = "72-85",
    num_pairs: int = 144,
    num_envs: int = 32,
    compat_load: bool = False,
    plasticity_json: str | None = None,
    host_occupied_gpus: tuple[int, ...] = (0, 1, 7),
) -> tuple[CloudJobSpec, CloudJobSpec]:
    """构建 Plan D（双口径 `leaf_greedy` 6 维 Scorecard 体检 + 五红线自动化上线门禁审计）"""
    root = out_dir.rstrip("/")
    sc_json = f"{root}/scorecard.json"
    sc_md = f"{root}/scorecard.md"
    sc_argv = [
        "--weights",
        candidate_weights,
        "--opponent-weights",
        opponent_weights,
        "--pack",
        pack,
        "--decks",
        decks,
        "--embeddings",
        embeddings,
        "--num-pairs",
        str(num_pairs),
        "--num-envs",
        str(num_envs),
        "--device",
        "cuda",
        "--bf16",
        "--out-json",
        sc_json,
        "--out-md",
        sc_md,
    ]
    if compat_load:
        sc_argv.append("--compat-load")
    sc_res = ResourceAllocation(
        job_name="plan_d_scorecard",
        gpus=(int(gpu),),
        cpu_cores=cpu_cores,
        forbid_gpus=tuple(host_occupied_gpus),
    )
    scorecard_job = CloudJobSpec(
        plan_id="plan_d_scorecard",
        title="Plan D-1：6 维自动化体检（主口径 leaf_greedy + pv2，288 局开/闭表 + E5 + 校准塑性）",
        launcher="python",
        target="tcg_ai.common.evaluation.scorecard",
        is_module=True,
        argv=tuple(sc_argv),
        env=_build_env(sc_res, tcg_data_dir=tcg_data_dir),
        resources=sc_res,
        notes=(
            "严格锁定 leaf_greedy + pv2 主口径，拦截仅 sample_t1.0 虚高而工作台贪心崩塌的权重。",
            "产出的 scorecard.json 可同时喂给 Plan B（Worst-5 定向克星）与 Plan D-2（五红线审计）。",
        ),
    )

    audit_argv = [
        "--name",
        checkpoint_name,
        "--relo-jsonl",
        relo_jsonl,
        "--scorecard-json",
        sc_json,
        "--reference-rival",
        "v7_star",
        "--out-json",
        f"{root}/audit_gate.json",
        "--out-md",
        f"{root}/audit_gate.md",
    ]
    if plasticity_json:
        audit_argv.extend(["--plasticity-json", plasticity_json])
    audit_res = ResourceAllocation(
        job_name="plan_d_audit",
        gpus=(),
        cpu_cores=cpu_cores,
        forbid_gpus=tuple(host_occupied_gpus),
    )
    audit_job = CloudJobSpec(
        plan_id="plan_d_audit",
        title="Plan D-2：五大上线红线自动守门裁决（PROMOTE / HOLD / REJECT）",
        launcher="python",
        target="tcg_ai.games.riftbound.evaluation.training_audit",
        is_module=True,
        argv=tuple(audit_argv),
        env=_build_env(audit_res, tcg_data_dir=tcg_data_dir),
        resources=audit_res,
        notes=(
            (
                "在 Plan D-1 完成后串行执行（复用同核组、零 GPU 占用），"
                "逐条校验采样/贪心落差、E5 P90、ECE-10、错局数与 Worst-5。"
            ),
        ),
    )
    return scorecard_job, audit_job


def build_plan_e_v85_cot(
    *,
    out_dir: str,
    weights: str,
    tcg_data_dir: str,
    gpu: int = 6,
    cpu_cores: str = "72-85",
    num_games: int = 1200,
    num_envs: int = 32,
    closed_ratio: float = 0.5,
    temperature: float = 0.35,
    deck_source: str = "tournament",
    batch_size: int = 32,
    stage_a_epochs: int = 6,
    stage_b_epochs: int = 6,
    stage_c_epochs: int = 8,
    disable_window_residual: bool = True,
    nontrivial_eval_filter: bool = True,
    adapter_filename: str = "cot_v8_adapter.safetensors",
    save_dataset: str | None = None,
    lock_path: str | None = None,
    host_occupied_gpus: tuple[int, ...] = (0, 1, 7),
) -> CloudJobSpec:
    """构建 Plan E（V8.5 思维链离线三阶段训练与验收流水线，默认启用 #84 最优无窗口残差构型）

    Args:
        out_dir: V8.5 CoT 产物输出目录（产出 `cot_v8_adapter.safetensors`、`cot_train_report.json` 与复盘样例）。
        weights: 冻结底座强模型 `.inference.safetensors` 路径（如 `u13723` 或 `Human-BC-V2`）。
        tcg_data_dir: 远端 `TCG_DATA_DIR` 路径。
        gpu: 分配给 Plan E 的单卡 GPU 索引（与 Plan D 串行复用单卡与同核组，不与 Plan A/B/C 重叠）。
        cpu_cores: 分配给 Plan E 的物理 CPU 核区间。
        num_games: 50/50 闭表/开表实盘采集对局数（默认 `1200` 局）。
        num_envs: 并发采集环境池槽数。
        closed_ratio: 闭表对局占比（默认 `0.5`）。
        temperature: 采集采样温度（默认 `0.35`）。
        deck_source: 构筑源（`tournament` / `ood` / `mixed`）。
        batch_size: `CoTBatch` 训练小批大小。
        stage_a_epochs: Stage A 读牌与姿态预热轮数。
        stage_b_epochs: Stage B 浅树退火轮数。
        stage_c_epochs: Stage C 联合微调与在线反事实门控轮数。
        disable_window_residual: 是否禁用 `DiscreteWindowResidual`（默认 `True`，对齐 `#84` 实测更优且快 `1.6×`）。
        nontrivial_eval_filter: 是否独立统计非平凡留费帧留出 AUC（默认 `True`）。
        adapter_filename: 导出的纯旁路 `.safetensors` 文件名。
        save_dataset: 可选离线 `.pt` 数据集缓存保存路径。
        lock_path: 可选资产锁 `evaluation_lock.json` 路径。
        host_occupied_gpus: 宿主机他人占用卡元组。

    Returns:
        Plan E 的 `CloudJobSpec`。
    """
    root = out_dir.rstrip("/")
    adapter_full = f"{root}/{adapter_filename}"
    argv: list[str] = [
        "--out-dir",
        root,
        "--weights",
        weights,
        "--num-games",
        str(num_games),
        "--num-envs",
        str(num_envs),
        "--closed-ratio",
        str(closed_ratio),
        "--temperature",
        str(temperature),
        "--deck-source",
        deck_source,
        "--device",
        "cuda",
        "--batch-size",
        str(batch_size),
        "--stage-a-epochs",
        str(stage_a_epochs),
        "--stage-b-epochs",
        str(stage_b_epochs),
        "--stage-c-epochs",
        str(stage_c_epochs),
        "--adapter-filename",
        adapter_filename,
        "--disable-window-residual" if disable_window_residual else "--no-disable-window-residual",
        "--nontrivial-eval-filter" if nontrivial_eval_filter else "--no-nontrivial-eval-filter",
    ]
    if save_dataset:
        argv.extend(["--save-dataset", save_dataset])
    if lock_path:
        argv.extend(["--lock-path", lock_path])

    res = ResourceAllocation(
        job_name="plan_e_v85_cot",
        gpus=(int(gpu),),
        cpu_cores=cpu_cores,
        forbid_gpus=tuple(host_occupied_gpus),
    )
    return CloudJobSpec(
        plan_id="plan_e_v85_cot",
        title="Plan E：V8.5 思维链离线三阶段训练与验收流水线（CoTTrainer Stage A->B->C）",
        launcher="python",
        target="tcg_ai.games.riftbound.evaluation.train_cot_v8_cli",
        is_module=True,
        argv=tuple(argv),
        env=_build_env(res, tcg_data_dir=tcg_data_dir),
        resources=res,
        notes=(
            "默认启用 #84 实测最优 --disable-window-residual（提速 1.6x 且 AUC 略优）与 --nontrivial-eval-filter。",
            f"验收落盘后直接设置环境变量 TCG_COT_ADAPTER_PATH={adapter_full} 即可无侵入挂载至工作台 AI Coach。",
            "与 Plan D 串行复用同卡与同物理核组，严禁与 Plan A/B/C 争抢 GPU 或 CPU 核。",
        ),
    )


def _strip_recipe_flag(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    out: list[str] = []
    recipe_name: str | None = None
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok == "--recipe" and idx + 1 < len(argv):
            recipe_name = argv[idx + 1]
            idx += 2
            continue
        if tok.startswith("--recipe="):
            recipe_name = tok.split("=", 1)[1]
            idx += 1
            continue
        out.append(tok)
        idx += 1
    return recipe_name, out


def _verify_recipe_yaml_exists(recipe_name: str, *, expected_kind: str) -> None:
    path = Path(recipe_name)
    if path.parent == Path(".") and not path.is_file():
        path = recipes_mod.RECIPES / path.with_suffix(".yaml").name
    if not path.is_file():
        raise ValueError(f"recipe file not found: {recipe_name!r} ({path})")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("kind") != expected_kind:
        raise ValueError(f"recipe {recipe_name!r} kind mismatch: expected {expected_kind!r}")


def validate_job_cli_args(
    job: CloudJobSpec,
    *,
    validate_recipe_assets: bool = False,
) -> dict[str, Any]:
    """实调目标模块真实 `parse_args` 校验单条作业的全部命令行参数合法性

    Args:
        job: 待校验的云端作业规格。
        validate_recipe_assets: 当本地存在 `--pack` / `--resume` 等真实资产路径时设为 `True`，
            连同 `--recipe` 资产锁一起全量校验；为 `False`（面向远端 POSIX 路径预演）时先独立校验
            YAML 配方结构，再将全部其余显式参数送入真实 `parse_args` 校验。

    Returns:
        校验摘要字典（含 `plan_id`、`target`、`parsed_keys`）。

    Raises:
        ValueError: 任一命令行参数非法、缺失必选参数或与入口约束冲突。
    """
    argv_list = list(job.argv)
    try:
        if job.target == "tcg_ai.common.cli.train":
            if not validate_recipe_assets:
                r_name, stripped = _strip_recipe_flag(argv_list)
                if r_name is not None:
                    _verify_recipe_yaml_exists(r_name, expected_kind="main")
                ns = train_cli.parse_args(stripped)
            else:
                ns = train_cli.parse_args(argv_list)
        elif job.target == "tcg_ai.common.cli.train_exploiter":
            if not validate_recipe_assets:
                r_name, stripped = _strip_recipe_flag(argv_list)
                if r_name is not None:
                    _verify_recipe_yaml_exists(r_name, expected_kind="me")
                ns = exploiter_cli.parse_args(stripped)
            else:
                ns = exploiter_cli.parse_args(argv_list)
        elif job.target == "tcg_ai.common.training.distillation.train":
            ns = distill_cli.parse_args(argv_list)
        elif job.target == "tcg_ai.common.evaluation.scorecard":
            ns = scorecard_cli.parse_args(argv_list)
        elif job.target == "tcg_ai.games.riftbound.evaluation.training_audit":
            ns = audit_cli.parse_args(argv_list)
        elif job.target == "tcg_ai.games.riftbound.evaluation.train_cot_v8_cli":
            ns = cot_cli.build_arg_parser().parse_args(argv_list)
        elif job.plan_id == "plan_a_watcher":
            if "--run-dir" not in argv_list or "--forbid-gpus" not in argv_list:
                raise ValueError("plan_a_watcher requires --run-dir and --forbid-gpus")
            return {"plan_id": job.plan_id, "target": job.target, "parsed_keys": len(argv_list)}
        else:
            raise ValueError(f"unsupported launcher target for CLI validation: {job.target!r}")
    except SystemExit as exc:
        raise ValueError(f"CLI parse_args failed for {job.plan_id} ({job.target}): exit={exc.code}") from exc
    return {"plan_id": job.plan_id, "target": job.target, "parsed_keys": len(vars(ns))}


def validate_launch_bundle(
    jobs: Sequence[CloudJobSpec],
    *,
    host_occupied_gpus: Sequence[int] = (),
    sequential_pairs: Sequence[tuple[str, str]] = (
        ("plan_d_scorecard", "plan_d_audit"),
        ("plan_d_scorecard", "plan_e_v85_cot"),
        ("plan_d_audit", "plan_e_v85_cot"),
    ),
    validate_recipe_assets: bool = False,
) -> dict[str, Any]:
    """执行全套云端启动硬安全门禁自检（GPU/CPU 隔离 + 内存优化 env + 真实 `parse_args`）

    Args:
        jobs: 拟并发或协同执行的云端作业序列。
        host_occupied_gpus: 宿主机他人正在占用的物理 GPU 索引列表（严禁任何作业触碰）。
        sequential_pairs: 明确串行衔接（不并发）的 `(job_a_id, job_b_id)` 对，允许共享同核组。
        validate_recipe_assets: 是否启用 `--recipe` 本地资产存在性校验。

    Returns:
        结构化安全门禁自检报告字典。

    Raises:
        ValueError: 存在 GPU 冲突、物理 CPU 核冲突、缺失强制内存优化/隔离环境变量、
            主训缺少守护隔离或任一 CLI 参数解析失败。
    """
    if not jobs:
        raise ValueError("launch bundle must contain at least one job")

    occupied_set = {int(g) for g in host_occupied_gpus}
    seq_pairs_norm = {tuple(sorted(pair)) for pair in sequential_pairs}
    gpu_owner: dict[int, str] = {}
    core_owners: dict[int, list[str]] = {}
    cli_checks: list[dict[str, Any]] = []

    for job in jobs:
        # 1) 强制内存防碎片与 CUDA_VISIBLE_DEVICES 显式隔离核验。
        for req_k, req_v in REQUIRED_MALLOC_ENV.items():
            if job.env.get(req_k) != req_v:
                raise ValueError(
                    f"{job.plan_id} missing or mismatched mandatory env {req_k}={req_v!r} (got {job.env.get(req_k)!r})"
                )
        if "CUDA_VISIBLE_DEVICES" not in job.env:
            raise ValueError(f"{job.plan_id} must explicitly set CUDA_VISIBLE_DEVICES")
        if job.env["CUDA_VISIBLE_DEVICES"] != job.resources.cuda_visible_devices:
            raise ValueError(
                f"{job.plan_id} CUDA_VISIBLE_DEVICES={job.env['CUDA_VISIBLE_DEVICES']!r} "
                f"disagrees with resources.gpus={job.resources.gpus}"
            )

        # 2) 物理 GPU 冲突校验（宿主机他人卡 + 多任务互锁）。
        for gpu in job.resources.gpus:
            if gpu in occupied_set:
                raise ValueError(f"{job.plan_id} collides with host_occupied_gpus on GPU {gpu}")
            if gpu in gpu_owner and tuple(sorted((gpu_owner[gpu], job.plan_id))) not in seq_pairs_norm:
                raise ValueError(f"GPU overlap on GPU {gpu}: {gpu_owner[gpu]} vs {job.plan_id}")
            gpu_owner[gpu] = job.plan_id

        # 3) 物理 CPU 核范围互不重叠校验（允许声明的串行衔接对共用同核组）。
        for core in sorted(job.resources.core_set):
            for prev_job in core_owners.get(core, ()):
                if tuple(sorted((prev_job, job.plan_id))) not in seq_pairs_norm:
                    raise ValueError(f"CPU core overlap on core {core}: {prev_job} vs {job.plan_id}")
            core_owners.setdefault(core, []).append(job.plan_id)

        # 4) 实调目标入口真实 parse_args 校验全部参数。
        cli_checks.append(validate_job_cli_args(job, validate_recipe_assets=validate_recipe_assets))

    # 5) 核验主训与每 500 轮 R-Elo 守护的卡池隔离约定。
    by_id = {j.plan_id: j for j in jobs}
    if "plan_a_main" in by_id and "plan_a_watcher" in by_id:
        main_gpus = set(by_id["plan_a_main"].resources.gpus)
        watcher_forbid = set(by_id["plan_a_watcher"].resources.forbid_gpus)
        missing_forbid = (main_gpus | occupied_set) - watcher_forbid
        if missing_forbid:
            raise ValueError(
                f"plan_a_watcher --forbid-gpus must cover main + host_occupied GPUs; missing={sorted(missing_forbid)}"
            )

    return {
        "schema": LAUNCHER_SCHEMA,
        "status": "PASS",
        "job_count": len(jobs),
        "allocated_gpus": sorted(gpu_owner.keys()),
        "host_occupied_gpus": sorted(occupied_set),
        "allocated_cpu_cores": format_core_ranges(core_owners.keys()),
        "total_cpu_cores": len(core_owners),
        "mandatory_env_verified": sorted(REQUIRED_MALLOC_ENV.keys()) + ["CUDA_VISIBLE_DEVICES"],
        "cli_checks": cli_checks,
    }


# 启动命令与 .venv 一样从远端仓库根执行，数据目录与仓库并列。
_DEFAULT_REMOTE_DATA = "../data"
_DEFAULT_ENDGAME_BANK = "{data}/endgame/mined_human_blunders.jsonl"
_DEFAULT_ENDGAME_HOLDOUT = "{data}/endgame/holdout_series.txt"


def build_default_4090_bundle(
    *,
    run_root: str | None = None,
    tcg_data_dir: str = _DEFAULT_REMOTE_DATA,
    pack: str | None = None,
    decks: str = "tcg_database/games/riftbound/decks/tournament",
    embeddings: str | None = None,
    resume_ckpt: str | None = None,
    initial_target: str | None = None,
    endgame_bank_jsonl: str | None = _DEFAULT_ENDGAME_BANK,
    endgame_holdout_series: str | None = _DEFAULT_ENDGAME_HOLDOUT,
    host_occupied_gpus: tuple[int, ...] = (0, 1, 7),
) -> tuple[list[CloudJobSpec], dict[str, Any]]:
    """构造覆盖 Plan A/B/C/D 的标准 `4090-2` 零冲突运行包并执行全量门禁校验"""
    data = tcg_data_dir.rstrip("/")
    stem = "riftbound_2026-11-29_standard_v136_tournament-validation"
    run_root = run_root or f"{data}/runs/riftbound/human_bc_v2_v8"
    pack = pack or f"{data}/packs/riftbound/{stem}.tcgpak"
    embeddings = embeddings or f"{data}/embeddings/riftbound/{stem}_bge-m3-1024d.safetensors"
    resume_ckpt = resume_ckpt or f"{data}/runs/riftbound/human_bc_v1_20261224/main/latest.pt"
    initial_target = initial_target or f"{data}/models/riftbound/M1_star_pureB.inference.safetensors"
    if endgame_bank_jsonl == _DEFAULT_ENDGAME_BANK:
        endgame_bank_jsonl = _DEFAULT_ENDGAME_BANK.format(data=data)
    if endgame_holdout_series == _DEFAULT_ENDGAME_HOLDOUT:
        endgame_holdout_series = _DEFAULT_ENDGAME_HOLDOUT.format(data=data)
    plan_a_main, plan_a_watcher = build_plan_a_human_bc_v2(
        run_dir=run_root,
        pack=pack,
        decks=decks,
        embeddings=embeddings,
        tcg_data_dir=tcg_data_dir,
        gpus=(2, 3),
        cpu_cores="0-15;16-31",
        resume_ckpt=resume_ckpt,
        endgame_bank_jsonl=endgame_bank_jsonl,
        endgame_holdout_series=endgame_holdout_series,
        watcher_cpu_cores="32-39",
        watcher_prefer_gpus=(4, 5, 6),
        host_occupied_gpus=host_occupied_gpus,
    )
    scorecard_out = f"{run_root.rstrip('/')}/evals/scorecard_latest"
    plan_b = build_plan_b_exploiter_worst5(
        run_dir=run_root,
        pack=pack,
        decks=decks,
        embeddings=embeddings,
        initial_target=initial_target,
        scorecard_json=f"{scorecard_out}/scorecard.json",
        tcg_data_dir=tcg_data_dir,
        gpu=4,
        cpu_cores="40-55",
        host_occupied_gpus=host_occupied_gpus,
    )
    plan_c = build_plan_c_p4_distill(
        out_dir=f"{run_root.rstrip('/')}/p4_distill",
        pack=pack,
        decks=decks,
        embeddings=embeddings,
        teacher_registry=f"{run_root.rstrip('/')}/p4_distill/teachers_g1.json",
        init_student=f"{run_root.rstrip('/')}/main/stage2_rnad.inference.safetensors",
        tcg_data_dir=tcg_data_dir,
        gpus=(5,),
        cpu_cores="56-71",
        host_occupied_gpus=host_occupied_gpus,
    )
    plan_d_sc, plan_d_audit = build_plan_d_scorecard_and_audit(
        checkpoint_name="Human-BC-V2 candidate",
        candidate_weights=f"{run_root.rstrip('/')}/main/stage2_rnad.inference.safetensors",
        opponent_weights=initial_target,
        pack=pack,
        decks=decks,
        embeddings=embeddings,
        relo_jsonl=f"{run_root.rstrip('/')}/evals/relo_500u.jsonl",
        out_dir=scorecard_out,
        tcg_data_dir=tcg_data_dir,
        gpu=6,
        cpu_cores="72-85",
        host_occupied_gpus=host_occupied_gpus,
    )
    plan_e = build_plan_e_v85_cot(
        out_dir=f"{run_root.rstrip('/')}/v85_cot",
        weights=f"{run_root.rstrip('/')}/main/stage2_rnad.inference.safetensors",
        tcg_data_dir=tcg_data_dir,
        gpu=6,
        cpu_cores="72-85",
        save_dataset=f"{run_root.rstrip('/')}/v85_cot/cot_dataset.pt",
        host_occupied_gpus=host_occupied_gpus,
    )
    jobs = [plan_a_main, plan_a_watcher, plan_b, plan_c, plan_d_sc, plan_d_audit, plan_e]
    report = validate_launch_bundle(jobs, host_occupied_gpus=host_occupied_gpus)
    return jobs, report


def render_cloud_handbook_markdown(
    jobs: Sequence[CloudJobSpec],
    report: Mapping[str, Any],
) -> str:
    """将校验通过的云端编排计划渲染为可直接贴入 Obsidian / 运维终端的中文 Markdown 手册"""
    lines = [
        "# V8 云端训练一键编排与安全门禁启动手册（4090-2）",
        "",
        f"- 门禁自检状态：**`{report['status']}`**（共 `{report['job_count']}` 项作业全部通过真实 `parse_args` 校验）",
        f"- 独占分配 GPU：`{report['allocated_gpus']}` · 宿主机禁碰 GPU：`{report['host_occupied_gpus']}`",
        f"- 物理 CPU 核零重叠拓扑：`{report['allocated_cpu_cores']}`（共 `{report['total_cpu_cores']}` 核）",
        f"- 强制环境变量：`{', '.join(report['mandatory_env_verified'])}`",
        "",
        "## 资源隔离拓扑总表",
        "",
        "| 计划 ID | 作业说明 | GPU | 物理 CPU 核 | 禁碰 GPU | 启动方式 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for job in jobs:
        gpu_str = ",".join(str(g) for g in job.resources.gpus) if job.resources.gpus else "CPU-only"
        forbid_str = ",".join(str(g) for g in job.resources.forbid_gpus) if job.resources.forbid_gpus else "-"
        lines.append(
            f"| `{job.plan_id}` | {job.title} | `{gpu_str}` | `{job.resources.cpu_cores}` | `{forbid_str}` | "
            f"`{job.launcher}` |"
        )
    lines.append("")
    for idx, job in enumerate(jobs, start=1):
        lines.extend(
            [
                f"## {idx}. {job.title}",
                "",
                "```bash",
                job.shell_command(),
                "```",
                "",
            ]
        )
        for note in job.notes:
            lines.append(f"- {note}")
        if job.notes:
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 V8 云端训练启动编排器命令行参数"""
    cli = argparse.ArgumentParser(description="V8 云端训练一键编排与硬安全门禁启动器（Plan A–E）")
    cli.add_argument("--smoke", action="store_true", help="生成并校验标准 4090-2 Plan A–E 全量运行手册")
    cli.add_argument(
        "--run-root",
        default=None,
        help="远端实验根目录，默认位于数据根的 runs/riftbound/human_bc_v2_v8",
    )
    cli.add_argument("--tcg-data-dir", default=_DEFAULT_REMOTE_DATA, help="远端 TCG_DATA_DIR，默认相对仓库根为 ../data")
    cli.add_argument("--host-occupied-gpus", default="0,1,7", help="逗号分隔的宿主机他人占用卡列表（严禁触碰）")
    cli.add_argument("--out-md", type=Path, default=None, help="可选 Markdown 启动手册导出路径")
    cli.add_argument("--out-json", type=Path, default=None, help="可选结构化 JSON 编排清单导出路径")
    return cli.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """运行 V8 云端训练编排器并输出校验通过的启动手册"""
    args = parse_args(argv)
    occupied = tuple(int(tok.strip()) for tok in args.host_occupied_gpus.split(",") if tok.strip())
    jobs, report = build_default_4090_bundle(
        run_root=args.run_root,
        tcg_data_dir=args.tcg_data_dir,
        host_occupied_gpus=occupied,
    )
    handbook = render_cloud_handbook_markdown(jobs, report)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(handbook, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"report": report, "jobs": [j.to_dict() for j in jobs]}
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(handbook, flush=True)


if __name__ == "__main__":
    main()
