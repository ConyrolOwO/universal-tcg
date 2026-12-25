"""V6 Stage C 多教师精确路由在线蒸馏训练脚本（D1 教师热启动 + D2 学生自博弈 DAgger）

核心设计契约：
1. 极简多教师精确路由：`--base-teacher`（50k 母本）+ 可重复 `--specialist <deck_id>=<path>[@<sha256>]`，
   按当前行动席的构筑索引精确匹配（含镜像双席与开局换牌，严禁按传奇匹配）；任何加载或元数据错配立即报错退出。
2. 全枚举精确软目标：复用 `Feat4EnvPool.observe_and_legal_batch` 一次返回的完整动作树，由路由教师单次前向
   （启用 D1 纯评分剪枝 + 延后 `v_probs` D2H）产出无噪声 `teacher_probs` 与 `v_T`，`<1%` 非枚举帧仅推进环境不入池。
3. 专精局双席价值防冲突：完赛后统一回填价值目标——双席均非专精用 `0.5 * σ(v_T) + 0.5 * z`（`alpha_g = 0.5`），
   任一席为专精构筑则双席强制 `alpha_g = 0.0`（100% 终局胜负 `z`）；入在线 FIFO 缓冲乱序抽批，每帧最多复用 2 次梯度。
4. 两段 DAgger 与早停：D1 由路由教师采样（温度 1 + 3% `response` 探索，采样与打标共用一次前向），D2 切换学生采样
   （支持 `beta` 爬坡），每 5M 帧换席抽测对 50k 母本，胜率达 `45%` 即提前交接 RL；全程按 `base / specialist` 分组监控。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor

from tcg_ai.common.checkpoint.weights import (
    build_v4_model_from_safetensors,
    read_v4_config_from_safetensors,
    save_v4_inference_safetensors,
    warm_start_with_new_modules,
)
from tcg_ai.common.feat4 import FEAT4_COLUMNS, V4Model, V4ModelConfig, WorldBatch, adapt_batch
from tcg_ai.common.features.actions import ActionBatch
from tcg_ai.common.features.card_table import CardFeatureTable, load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules, add_rule_arguments
from tcg_ai.common.models.decoder import beam_search
from tcg_ai.common.training import compute_v4_bc_loss_from_actions, sample_chain_action
from tcg_ai.common.training.distributed.collectives import (
    broadcast_modules,
    cleanup_distributed,
    cosine_lr,
    init_distributed,
    sync_distributed_grads,
)
from tcg_ai.common.training.learner.stage2_runner import merge_frame_records_to_obs as _merge_feat4
from tcg_ai.common.training.rollout.shards import TOKEN_TABLES, FrameRecord, frame_tables
from tcg_ai.common.training.runtime import ROOT, bridge

_CHAIN_COL = FEAT4_COLUMNS["global"].index("is_chain_window")
_V6_LOCKED_SEED_LO = 961_215_600_000_001
_V6_LOCKED_SEED_HI = 961_215_699_999_999
BASE_TEACHER_KEY = -1


def sha256_file(path: str | Path) -> str:
    """计算文件的 SHA-256 小写十六进制摘要

    Args:
        path: 待校验文件路径。

    Returns:
        64 位小写十六进制 SHA-256 字符串。
    """
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def build_student_config(
    tier: str,
    *,
    card_id_dropout: float = 0.1,
    value_head_residual_dim: int = 0,
) -> V4ModelConfig:
    """按容量档位构造蒸馏学生模型配置

    Args:
        tier: 学生容量档位（`tiny` / `s2` / `base`）。
        card_id_dropout: 训练期卡牌 ID 嵌入丢弃率。
        value_head_residual_dim: 公开价值头隐藏残差维度（默认 `0` 关闭，支持如 `128`）。

    Returns:
        对应的 `V4ModelConfig`。

    Raises:
        ValueError: 未知容量档位或残差维度为负。
    """
    if value_head_residual_dim < 0:
        raise ValueError(f"value_head_residual_dim must be nonnegative, got {value_head_residual_dim}")
    if tier == "tiny":
        return V4ModelConfig.tiny(
            card_id_dropout=card_id_dropout,
            value_head_residual_dim=value_head_residual_dim,
        )
    if tier == "s2":
        return V4ModelConfig.s2(
            card_id_dropout=card_id_dropout,
            value_head_residual_dim=value_head_residual_dim,
        )
    if tier == "base":
        return V4ModelConfig.base(
            card_id_dropout=card_id_dropout,
            value_head_residual_dim=value_head_residual_dim,
        )
    raise ValueError(f"unsupported student tier: {tier!r}")


def resolve_student_value_head_residual_dim(
    cli_dim: int,
    *,
    init_cfg: V4ModelConfig | None = None,
    resume_dim: int = 0,
) -> int:
    """解析蒸馏学生应采用的公开价值头隐藏残差维度

    优先级与契约：
    - 若 `--resume` 断点已携带非零 `value_head_residual_dim`，必须保持一致并自动恢复；
    - 若热启动 `--init-student` 已携带非零 `value_head_residual_dim`，缺省自动继承，显式指定须一致；
    - 若热启动父网残差维度为 0 而命令行指定正值，允许经 `warm_start_with_new_modules` 零初始化挂接新残差分支；
    - 冷启动时直接使用命令行指定值（支持 `s2` + `128` 等扩容配置）。

    Args:
        cli_dim: 命令行 `--value-head-residual-dim` 传入值（`0` 表示自动继承或关闭）。
        init_cfg: 可选的 `--init-student` 母本配置。
        resume_dim: 可选的 `--resume` 断点模型配置中的残差维度。

    Returns:
        最终生效的 `value_head_residual_dim`。

    Raises:
        ValueError: 参数为负，或显式指定值与已有热启动/续训残差维度冲突。
    """
    if cli_dim < 0 or resume_dim < 0:
        raise ValueError(f"value_head_residual_dim must be nonnegative, got cli={cli_dim}, resume={resume_dim}")
    if resume_dim > 0:
        if cli_dim > 0 and cli_dim != resume_dim:
            raise ValueError(f"--value-head-residual-dim ({cli_dim}) conflicts with resume checkpoint ({resume_dim})")
        return resume_dim
    if init_cfg is not None:
        init_dim = int(init_cfg.value_head_residual_dim)
        if cli_dim > 0:
            if init_dim > 0 and cli_dim != init_dim:
                raise ValueError(f"--value-head-residual-dim ({cli_dim}) conflicts with --init-student ({init_dim})")
            return cli_dim
        return init_dim
    return cli_dim


def should_early_stop(
    *,
    is_warm_start: bool,
    eval_winrate: float,
    early_stop_winrate: float,
    warm_early_stop_winrate: float = 0.495,
    warm_early_stop_spec_acc: float = 0.92,
    specialist_top1_acc: float | None = None,
    has_specialists: bool = True,
) -> tuple[bool, str]:
    """区分冷启动与热启动的 D2 蒸馏早停判定

    冷启动沿用单阈值 `eval_winrate >= early_stop_winrate`；热启动（`--init-student` 或续训携带
    `parent_sha256`）因初始即与母本 ~50% 对等，改为双条件门禁：全局胜率不低于
    `warm_early_stop_winrate` 且专精教师 Top-1 拟合率达到 `warm_early_stop_spec_acc`（无专精教师时
    仅核验胜率门禁）。当 `early_stop_winrate <= 0` 时全局关闭早停。

    Args:
        is_warm_start: 当前训练是否属于热启动学生。
        eval_winrate: D2 周期换席抽测相对母本的全局胜率。
        early_stop_winrate: 冷启动早停胜率阈值（`<= 0` 全局关闭早停）。
        warm_early_stop_winrate: 热启动全局胜率下限阈值（`<= 0` 关闭热启动早停）。
        warm_early_stop_spec_acc: 热启动专精教师 Top-1 拟合率下限阈值。
        specialist_top1_acc: 本评估窗口内的专精教师动作 Top-1 拟合率；尚无专精样本时为 `None`。
        has_specialists: 当前路由是否注册了至少一个专精教师。

    Returns:
        `(triggered, reason)` 二元组。
    """
    if early_stop_winrate <= 0.0:
        return False, "early_stop disabled (early_stop_winrate <= 0)"
    if not is_warm_start:
        if eval_winrate >= early_stop_winrate:
            return (
                True,
                f"cold_start winrate {eval_winrate * 100:.2f}% >= {early_stop_winrate * 100:.2f}%",
            )
        return (
            False,
            f"cold_start winrate {eval_winrate * 100:.2f}% < {early_stop_winrate * 100:.2f}%",
        )
    if warm_early_stop_winrate <= 0.0:
        return False, "warm_start early_stop disabled (warm_early_stop_winrate <= 0)"
    wr_ok = eval_winrate >= warm_early_stop_winrate
    if has_specialists:
        spec_ok = specialist_top1_acc is not None and specialist_top1_acc >= warm_early_stop_spec_acc
        spec_desc = f"{specialist_top1_acc * 100:.2f}%" if specialist_top1_acc is not None else "n/a"
    else:
        spec_ok = True
        spec_desc = "no_specialists"
    if wr_ok and spec_ok:
        return (
            True,
            f"warm_start dual gate met (winrate {eval_winrate * 100:.2f}% >= {warm_early_stop_winrate * 100:.2f}%, "
            f"spec_top1 {spec_desc} >= {warm_early_stop_spec_acc * 100:.2f}%)",
        )
    return (
        False,
        f"warm_start dual gate pending (winrate {eval_winrate * 100:.2f}%/{warm_early_stop_winrate * 100:.2f}%, "
        f"spec_top1 {spec_desc}/{warm_early_stop_spec_acc * 100:.2f}%)",
    )


def resolve_deck_index(raw_key: str, deck_ids: Sequence[str]) -> int:
    """将精确构筑索引或精确构筑 ID 解析为 0 基下标（严禁按传奇或子串模糊匹配）

    Args:
        raw_key: 整数索引字符串（如 `'30'`）或精确构筑 ID（如 `'manila-kennen'`）。
        deck_ids: 环境有序构筑 ID 列表。

    Returns:
        0 基构筑索引。

    Raises:
        ValueError: 构筑键为空、越界或未精确命中任何构筑 ID。
    """
    key = raw_key.strip()
    if not key:
        raise ValueError("empty deck key")
    if key.isdecimal():
        idx = int(key)
        if not 0 <= idx < len(deck_ids):
            raise ValueError(f"deck index {idx} out of range [0, {len(deck_ids)})")
        return idx
    try:
        return list(deck_ids).index(key)
    except ValueError as exc:
        raise ValueError(f"unknown deck identifier {key!r}; exact deck index or deck_id required") from exc


def parse_specialist_specs(
    specs: Sequence[str] | None,
    deck_ids: Sequence[str],
) -> dict[int, tuple[Path, str | None]]:
    """解析可重复 `--specialist <deck_id>=<path>[@<sha256>]` 参数

    Args:
        specs: 命令行传入的专精映射字符串序列。
        deck_ids: 环境有序构筑 ID 列表。

    Returns:
        `deck_index -> (safetensors_path, expected_sha256)` 字典。

    Raises:
        FileNotFoundError: 专精权重文件不存在。
        ValueError: 语法错误、构筑重复或期望 SHA-256 格式非法。
    """
    parsed: dict[int, tuple[Path, str | None]] = {}
    if not specs:
        return parsed
    for spec in specs:
        token = spec.strip()
        if "=" not in token:
            raise ValueError(f"invalid --specialist {spec!r}; expected <deck_id>=<path>[@<sha256>]")
        raw_deck, rhs = token.split("=", 1)
        idx = resolve_deck_index(raw_deck, deck_ids)
        if idx in parsed:
            raise ValueError(f"duplicate --specialist for deck {idx} ({deck_ids[idx]})")
        expected_sha: str | None = None
        if "@" in rhs:
            raw_path, raw_sha = rhs.rsplit("@", 1)
            sha_clean = raw_sha.strip().lower()
            if len(sha_clean) != 64 or any(c not in "0123456789abcdef" for c in sha_clean):
                raise ValueError(f"invalid specialist SHA-256 {raw_sha!r} in {spec!r}")
            expected_sha = sha_clean
        else:
            raw_path = rhs
        path = Path(raw_path.strip())
        if not path.is_file():
            raise FileNotFoundError(f"specialist weights file not found for deck {idx} ({deck_ids[idx]}): {path}")
        parsed[idx] = (path, expected_sha)
    return parsed


def parse_teacher_registry(
    registry_path: Path,
    deck_ids: Sequence[str],
) -> tuple[Path, str | None, dict[int, tuple[Path, str | None]], dict[int, list[str] | None]]:
    """解析 V7 §9.4 教师注册表 JSON（`schema = v7-teachers/1`）

    Args:
        registry_path: `teachers_gN.json` 路径。
        deck_ids: 环境有序构筑 ID 列表。

    Returns:
        四元组 `(base_path, base_sha256, specialist_specs, expected_feature_sets)`；
        其中 `expected_feature_sets` 的键为 `BASE_TEACHER_KEY` 或专精构筑下标。

    Raises:
        FileNotFoundError: 注册表或其中声明的权重文件不存在。
        ValueError: Schema 不匹配、SHA-256 格式非法或构筑键无效。
    """
    if not registry_path.is_file():
        raise FileNotFoundError(f"teacher registry not found: {registry_path}")
    raw = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema") != "v7-teachers/1":
        raise ValueError(f"unsupported teacher registry schema in {registry_path}; expected 'v7-teachers/1'")

    def _resolve_entry(label: str, entry: Any) -> tuple[Path, str | None, list[str] | None]:
        if not isinstance(entry, dict) or not entry.get("path"):
            raise ValueError(f"registry entry {label!r} must be an object with non-empty 'path'")
        p = Path(str(entry["path"]))
        if not p.is_absolute():
            p = (registry_path.parent / p).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"registry weights not found for {label}: {p}")
        exp_sha: str | None = None
        if entry.get("sha256") is not None:
            sha_clean = str(entry["sha256"]).strip().lower()
            if len(sha_clean) != 64 or any(c not in "0123456789abcdef" for c in sha_clean):
                raise ValueError(f"invalid sha256 for {label} in {registry_path}: {entry['sha256']!r}")
            exp_sha = sha_clean
        exp_fs: list[str] | None = None
        if entry.get("feature_set") is not None:
            fs = entry["feature_set"]
            if not isinstance(fs, list) or not all(isinstance(x, str) for x in fs):
                raise ValueError(f"invalid feature_set for {label} in {registry_path}")
            exp_fs = list(fs)
        return p, exp_sha, exp_fs

    base_path, base_sha, base_fs = _resolve_entry("base", raw.get("base"))
    expected_fs: dict[int, list[str] | None] = {BASE_TEACHER_KEY: base_fs}

    raw_teachers = raw.get("teachers", {})
    if not isinstance(raw_teachers, dict):
        raise ValueError(f"registry 'teachers' must be an object in {registry_path}")
    specs: dict[int, tuple[Path, str | None]] = {}
    for raw_deck, entry in raw_teachers.items():
        idx = resolve_deck_index(str(raw_deck), deck_ids)
        if idx in specs:
            raise ValueError(f"duplicate specialist entry for deck {idx} ({deck_ids[idx]}) in {registry_path}")
        spec_path, spec_sha, spec_fs = _resolve_entry(f"teachers[{raw_deck}]", entry)
        specs[idx] = (spec_path, spec_sha)
        expected_fs[idx] = spec_fs

    return base_path, base_sha, specs, expected_fs


def _batch_transition_kwargs(model: V4Model, batch: Mapping[str, Any]) -> dict[str, Any]:
    """按模型配置提取 `trans28.v1` 重排输入（缺失时硬报错，绝不静默跳过）"""
    if not model.config.transition_dim:
        return {}
    if "transition_feat" not in batch or "trans_valid" not in batch:
        raise ValueError("model requires trans28.v1 inputs but batch lacks transition_feat/trans_valid")
    return {"transition_feat": batch["transition_feat"], "trans_valid": batch["trans_valid"]}


def _pack_records_transition(
    records: Sequence[FrameRecord],
    frame_offs: np.ndarray,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """将全枚举 `FrameRecord` 列表的 `transition_feat` 与 `trans_valid` 打包到目标设备"""
    total_paths = int(frame_offs[-1])
    features = np.zeros((total_paths, 28), dtype=np.float16)
    for i, rec in enumerate(records):
        a, b = int(frame_offs[i]), int(frame_offs[i + 1])
        if rec.transition_feat is None:
            raise ValueError("missing transition_feat on trans28.v1 distill FrameRecord")
        rows = features[a:b]
        if rec.transition_feat.shape != rows.shape:
            raise ValueError(f"transition_feat shape mismatch: got {rec.transition_feat.shape}, expected {rows.shape}")
        rows[:] = rec.transition_feat
    valid = np.asarray([bool(r.trans_valid) for r in records], dtype=np.bool_)
    return (
        torch.from_numpy(features).to(device, non_blocking=True),
        torch.from_numpy(valid).to(device, non_blocking=True),
    )


def build_distill_deck_weights(
    deck_ids: Sequence[str],
    specialist_indices: Sequence[int],
    raw_specs: Sequence[str] | None = None,
    *,
    default_specialist_weight: float = 3.0,
    max_specialist_share: float = 0.30,
) -> list[float]:
    """构造蒸馏期逐构筑座位抽样概率分布（专精默认 `r = 3`，总专精占比 30% 封顶）

    支持两种 `--deck-weight` 传参形式：
    1. 标量（如 `--deck-weight 3.0` 或 `--deck-weight 5.0`）：统一设置所有已注册专精构筑的权重 `r`；
    2. 键值覆盖（如 `--deck-weight 30=5.0` 或 `--deck-weight manila-kennen=4.0`）：覆盖指定构筑权重。

    Args:
        deck_ids: 环境有序构筑 ID 列表。
        specialist_indices: 已注册的专精构筑索引集合。
        raw_specs: 可选命令行 `--deck-weight` 字符串序列。
        default_specialist_weight: 未单独覆盖时专精构筑的默认座位权重 `r`。
        max_specialist_share: 全部专精构筑合计抽样占比封顶上限（默认 `0.30`）。

    Returns:
        长度为 `len(deck_ids)`、和为 `1.0` 的抽样概率列表。

    Raises:
        ValueError: 权重非正、封顶比例越界或构筑键未知。
    """
    num_decks = len(deck_ids)
    if num_decks < 1:
        raise ValueError("deck_ids must be non-empty")
    if not math.isfinite(default_specialist_weight) or default_specialist_weight <= 0.0:
        raise ValueError("default_specialist_weight must be finite and positive")
    if not math.isfinite(max_specialist_share) or not 0.0 < max_specialist_share <= 1.0:
        raise ValueError("max_specialist_share must be in (0, 1]")

    spec_set = set(specialist_indices)
    for idx in spec_set:
        if not 0 <= idx < num_decks:
            raise ValueError(f"specialist index {idx} out of range [0, {num_decks})")

    weights = [default_specialist_weight if i in spec_set else 1.0 for i in range(num_decks)]
    explicit_upweighted = set(spec_set)

    if raw_specs:
        for raw_item in raw_specs:
            for part in raw_item.split(","):
                token = part.strip()
                if not token:
                    continue
                if "=" not in token:
                    scalar = float(token)
                    if not math.isfinite(scalar) or scalar <= 0.0:
                        raise ValueError(f"deck weight multiplier must be finite and positive, got {token!r}")
                    for idx in spec_set:
                        weights[idx] = scalar
                else:
                    raw_deck, raw_w = token.split("=", 1)
                    idx = resolve_deck_index(raw_deck, deck_ids)
                    val = float(raw_w)
                    if not math.isfinite(val) or val <= 0.0:
                        raise ValueError(f"deck weight for {deck_ids[idx]} must be finite and positive, got {raw_w!r}")
                    weights[idx] = val
                    if val > 1.0:
                        explicit_upweighted.add(idx)

    capped_group = [i for i in sorted(explicit_upweighted) if weights[i] > 1.0]
    if capped_group and max_specialist_share < 1.0 and len(capped_group) < num_decks:
        spec_mass = sum(weights[i] for i in capped_group)
        base_mass = sum(weights[i] for i in range(num_decks) if i not in capped_group)
        if base_mass > 0.0 and spec_mass / (spec_mass + base_mass) > max_specialist_share:
            scale = (max_specialist_share / (1.0 - max_specialist_share)) * (base_mass / spec_mass)
            for i in capped_group:
                weights[i] *= scale

    total = sum(weights)
    return [w / total for w in weights]


def compute_distill_value_target(
    v_teacher_prob: float,
    terminal_outcome: float,
    *,
    is_specialist_game: bool,
    alpha_general: float = 0.5,
) -> float:
    """计算完赛后的无冲突蒸馏价值目标

    当对局任一席位包含专精构筑时，双席统一强制 `alpha_g = 0.0`（100% 真实终局胜负 `z`），
    彻底消除专精价值头（预期强专精）与 50k 母本价值头（预期弱专精）在同一局内的拉扯。

    Args:
        v_teacher_prob: 路由教师在该帧给出的公开胜率预测 `σ(v_T)`，位于 `[0, 1]`。
        terminal_outcome: 该帧当前行动席的真实终局胜负 `z`（胜 `1.0`、负 `0.0`、平 `0.5`）。
        is_specialist_game: 该局双席中是否至少有一席为已注册专精构筑。
        alpha_general: 双方均非专精时的教师软价值混合权重，默认 `0.5`。

    Returns:
        位于 `[0, 1]` 的公开价值监督目标。

    Raises:
        ValueError: 输入概率越界或混合系数非法。
    """
    if not (0.0 <= v_teacher_prob <= 1.0 and 0.0 <= terminal_outcome <= 1.0):
        raise ValueError("v_teacher_prob and terminal_outcome must lie in [0, 1]")
    if not math.isfinite(alpha_general) or not 0.0 <= alpha_general <= 1.0:
        raise ValueError("alpha_general must lie in [0, 1]")
    alpha = 0.0 if is_specialist_game else alpha_general
    return float(alpha * v_teacher_prob + (1.0 - alpha) * terminal_outcome)


def compute_dagger_beta(
    collected_frames: int,
    *,
    d1_frames: int,
    beta_start: float = 0.5,
    beta_end: float = 1.0,
    beta_ramp_frames: int = 5_000_000,
) -> float:
    """计算当前采集帧数对应的学生执行概率 `beta`（D1 恒为 `0.0`，D2 从 `beta_start` 线性爬升至 `beta_end`）

    Args:
        collected_frames: 全局已采集的常规环境决策帧数。
        d1_frames: D1 教师热启动阶段总帧数。
        beta_start: 进入 D2 起点时的学生执行概率。
        beta_end: D2 稳态学生执行概率。
        beta_ramp_frames: 从 `beta_start` 线性过渡到 `beta_end` 的帧数（`<= 0` 表示进入 D2 立即取 `beta_end`）。

    Returns:
        位于 `[0.0, 1.0]` 的学生执行概率。
    """
    if collected_frames < d1_frames:
        return 0.0
    if beta_ramp_frames <= 0:
        return float(beta_end)
    progress = min(1.0, max(0.0, (collected_frames - d1_frames) / float(beta_ramp_frames)))
    return float(beta_start + (beta_end - beta_start) * progress)


class TeacherRouter:
    """按座位与精确构筑 ID 路由的多教师推理器（零静默回退）

    Attributes:
        base_teacher: V5 50k 通用冻结母本模型。
        specialists: `deck_index -> 专精合并推理模型` 映射字典。
        base_sha256: 母本文件 SHA-256。
        specialist_sha256: 各专精权重文件 SHA-256。
    """

    def __init__(
        self,
        base_teacher: V4Model,
        specialists: Mapping[int, V4Model],
        *,
        base_sha256: str = "",
        specialist_sha256: Mapping[int, str] | None = None,
    ) -> None:
        """初始化并锁定全部教师为无梯度推理态

        Args:
            base_teacher: 已严格校验加载的 50k 母本模型。
            specialists: 已严格校验加载的专精教师字典（键为 0 基构筑索引）。
            base_sha256: 母本权重文件 SHA-256。
            specialist_sha256: 各专精权重文件 SHA-256 映射。

        Raises:
            ValueError: 专精索引非法或教师构筑摘要模式不一致。
        """
        self.base_teacher = base_teacher.requires_grad_(False).eval()
        self.specialists: dict[int, V4Model] = {}
        base_deck_mode = (base_teacher.config.use_deck_summary, base_teacher.config.own_deck_only)
        for idx, model in specialists.items():
            if type(idx) is not int or idx < 0:
                raise ValueError(f"specialist key must be non-negative int deck index, got {idx!r}")
            if (model.config.use_deck_summary, model.config.own_deck_only) != base_deck_mode:
                raise ValueError(f"specialist {idx} deck_summary config mismatches base teacher")
            self.specialists[idx] = model.requires_grad_(False).eval()
        self.base_sha256 = base_sha256
        self.specialist_sha256 = dict(specialist_sha256 or {})

    @classmethod
    def from_safetensors(
        cls,
        base_path: str | Path,
        specialist_specs: Mapping[int, tuple[Path, str | None]],
        table: CardFeatureTable | Tensor,
        *,
        card_ids_sha256: str,
        embedding_sha256: str,
        device: torch.device | str,
        expected_base_sha256: str | None = None,
    ) -> TeacherRouter:
        """从 safetensors 文件集合严格校验 SHA-256 与 feat4 元数据并构建多教师路由器

        任何文件缺失、SHA-256 不符或 `feat4` 元数据错配均立即抛错退出，绝不静默回退 50k。

        Args:
            base_path: 50k 母本 `.safetensors` 路径。
            specialist_specs: `deck_index -> (path, expected_sha256)` 映射。
            table: 对齐当前卡包的 `CardFeatureTable`。
            card_ids_sha256: 当前环境有序卡牌 ID 摘要。
            embedding_sha256: 当前卡文摘要。
            device: 教师驻留设备。
            expected_base_sha256: 可选的母本期望 SHA-256。

        Returns:
            已就绪的 `TeacherRouter` 实例。

        Raises:
            FileNotFoundError: 任一权重文件不存在。
            ValueError: SHA-256 或 `feat4` 元数据不匹配。
        """
        base_file = Path(base_path)
        if not base_file.is_file():
            raise FileNotFoundError(f"base teacher weights not found: {base_file}")
        base_sha = sha256_file(base_file)
        if expected_base_sha256 is not None and base_sha != expected_base_sha256.strip().lower():
            raise ValueError(f"base teacher SHA-256 mismatch: expected {expected_base_sha256}, got {base_sha}")

        base_model = build_v4_model_from_safetensors(
            base_file,
            table,
            card_ids_sha256=card_ids_sha256,
            embedding_sha256=embedding_sha256,
            device=device,
        )

        spec_models: dict[int, V4Model] = {}
        spec_shas: dict[int, str] = {}
        for deck_idx, (spec_path, exp_sha) in sorted(specialist_specs.items()):
            if not spec_path.is_file():
                raise FileNotFoundError(f"specialist weights not found for deck {deck_idx}: {spec_path}")
            actual_sha = sha256_file(spec_path)
            if exp_sha is not None and actual_sha != exp_sha:
                raise ValueError(f"specialist deck {deck_idx} SHA-256 mismatch: expected {exp_sha}, got {actual_sha}")
            spec_models[deck_idx] = build_v4_model_from_safetensors(
                spec_path,
                table,
                card_ids_sha256=card_ids_sha256,
                embedding_sha256=embedding_sha256,
                device=device,
            )
            spec_shas[deck_idx] = actual_sha

        return cls(base_model, spec_models, base_sha256=base_sha, specialist_sha256=spec_shas)

    def route_key(self, d0: int, d1: int, actor: int) -> int:
        """按当前行动席位与双席构筑索引返回路由教师键（专精返回 `deck_index`，否则返回 `-1`）

        Args:
            d0: 席位 0 的构筑索引。
            d1: 席位 1 的构筑索引。
            actor: 当前行动席（`0` 或 `1`）。

        Returns:
            命中的专精构筑索引，或 `BASE_TEACHER_KEY`（`-1`）。

        Raises:
            ValueError: `actor` 不是 `0` 或 `1`。
        """
        if actor not in (0, 1):
            raise ValueError(f"expected actor in (0, 1), got {actor!r}")
        acting_deck = d0 if actor == 0 else d1
        return acting_deck if acting_deck in self.specialists else BASE_TEACHER_KEY

    def get_teacher(self, key: int) -> V4Model:
        """按路由键取得对应冻结教师模型"""
        if key == BASE_TEACHER_KEY:
            return self.base_teacher
        if key not in self.specialists:
            raise KeyError(f"unregistered specialist route key: {key}")
        return self.specialists[key]

    def is_specialist_game(self, d0: int, d1: int) -> bool:
        """判定一局游戏是否包含任一专精构筑（用于双席强制 `alpha_g = 0`）"""
        return (d0 in self.specialists) or (d1 in self.specialists)

    @torch.inference_mode()
    def label_records(
        self,
        records: Sequence[FrameRecord],
        acting_decks: Sequence[int],
        *,
        device: torch.device,
        use_bf16: bool = False,
    ) -> tuple[list[np.ndarray], np.ndarray, list[int]]:
        """将任意顺序的全枚举帧按行动席构筑拆成最多 `k + 1` 组整帧前向，并按原帧序还原软目标

        Args:
            records: 待打标的全枚举 `FrameRecord` 列表（每帧含 `path_lengths` 条完整合法路径）。
            acting_decks: 与 `records` 等长的当前行动席构筑索引列表。
            device: 推理设备。
            use_bf16: 是否开启 CUDA BF16 autocast。

        Returns:
            三元组 `(probs_per_frame, v_probs, route_keys)`：
            `probs_per_frame[i]` 为第 `i` 帧在完整动作树上的归一 `float32` 软分布，
            `v_probs[i]` 为对应路由教师预测的 `σ(v_T)`，`route_keys[i]` 为实际命中的教师键。

        Raises:
            ValueError: 输入长度不一致或存在空路径帧。
        """
        n_frames = len(records)
        if len(acting_decks) != n_frames:
            raise ValueError("records and acting_decks length mismatch")
        if n_frames == 0:
            return [], np.empty(0, dtype=np.float32), []

        groups: dict[int, list[int]] = defaultdict(list)
        route_keys: list[int] = []
        for idx, deck_idx in enumerate(acting_decks):
            key = int(deck_idx) if int(deck_idx) in self.specialists else BASE_TEACHER_KEY
            route_keys.append(key)
            groups[key].append(idx)

        out_probs: list[np.ndarray | None] = [None] * n_frames
        out_v = np.zeros(n_frames, dtype=np.float32)

        for key, indices in groups.items():
            teacher = self.get_teacher(key)
            sub_recs = [records[i] for i in indices]
            obs = merge_frame_records_to_obs(sub_recs)
            seqs, frame_offs, masks = _build_multipath_csr_from_records(sub_recs)
            world_batch = adapt_batch(obs, device=device, config=teacher.config)
            trans_kw: dict[str, Any] = {}
            if teacher.config.transition_dim:
                t_feat, t_valid = _pack_records_transition(sub_recs, frame_offs, device=device)
                trans_kw = {"transition_feat": t_feat, "trans_valid": t_valid}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                encoded = teacher.encode(world_batch)
                v_gpu = encoded.v_pub_logit.float().sigmoid()
                log_pi_gpu = teacher.decoder.score_log_probs(encoded, seqs, frame_offs, masks, **trans_kw)
            log_pi_cpu = log_pi_gpu.float().cpu()
            v_cpu = v_gpu.cpu().numpy()
            for local_i, orig_i in enumerate(indices):
                a, b = int(frame_offs[local_i]), int(frame_offs[local_i + 1])
                out_probs[orig_i] = torch.softmax(log_pi_cpu[a:b], dim=0).numpy().astype(np.float32, copy=False)
                out_v[orig_i] = float(v_cpu[local_i])

        return [p for p in out_probs if p is not None], out_v, route_keys


@dataclass
class _PendingFrame:
    """对局在途尚未揭晓终局胜负 `z` 的已打标全枚举帧"""

    record: FrameRecord
    v_teacher_prob: float
    is_specialist_seat: bool


@dataclass
class _DistillEpisode:
    """单环境槽当前在途对局元数据与待回填帧列表"""

    d0: int = 0
    d1: int = 0
    seed: int = 1
    game_id: int = 0
    steps: int = 0
    is_specialist_game: bool = False
    pending: list[_PendingFrame] = field(default_factory=list)


@dataclass
class DistillItem:
    """已完成终局价值混合、驻留在线 FIFO 缓冲的蒸馏训练样本

    Attributes:
        record: 含完整枚举动作树与无噪声 `teacher_probs` 的单帧公开记录。
        value_target: 终局无冲突混合后的公开价值目标。
        is_specialist_seat: 本帧行动席是否属于专精构筑（供在线分组监控）。
        uses: 已参与学生梯度更新的次数。
    """

    record: FrameRecord
    value_target: float
    is_specialist_seat: bool
    uses: int = 0


class OnlineDistillBuffer:
    """在线 FIFO 蒸馏样本缓冲池（支持乱序抽批与单帧最多 `max_replay` 次梯度复用，零重跑教师）"""

    def __init__(self, capacity: int = 32768, *, max_replay: int = 2) -> None:
        """初始化在线 FIFO 蒸馏缓冲池

        Args:
            capacity: 缓冲池最大驻留帧数，超出时按 FIFO 淘汰最旧样本。
            max_replay: 每帧允许被抽取训练的最大梯度更新次数（规格默认 `2`）。

        Raises:
            ValueError: 容量或最大复用次数非正。
        """
        if capacity < 1 or max_replay < 1:
            raise ValueError("capacity and max_replay must be positive")
        self.capacity = int(capacity)
        self.max_replay = int(max_replay)
        self._items: deque[DistillItem] = deque()
        self.total_added = 0
        self.total_evicted_fifo = 0
        self.total_evicted_replay = 0

    def __len__(self) -> int:
        return len(self._items)

    def add_completed_game(
        self,
        pending_frames: Sequence[_PendingFrame],
        *,
        winner: int,
        is_specialist_game: bool,
        alpha_general: float = 0.5,
    ) -> int:
        """在整局正常完赛后按专精/常规规则回填价值目标并压入在线 FIFO 缓冲

        Args:
            pending_frames: 该局在途缓存的全枚举帧序列。
            winner: 获胜席位（`0` 或 `1`）。
            is_specialist_game: 该局双席中是否含任一专精构筑。
            alpha_general: 双席均非专精时的教师价值混合系数（默认 `0.5`）。

        Returns:
            本次实际入池的帧数。
        """
        if winner not in (0, 1):
            raise ValueError(f"expected winner in (0, 1), got {winner!r}")
        added = 0
        for item in pending_frames:
            z = 1.0 if item.record.actor == winner else 0.0
            target_v = compute_distill_value_target(
                item.v_teacher_prob,
                z,
                is_specialist_game=is_specialist_game,
                alpha_general=alpha_general,
            )
            while len(self._items) >= self.capacity:
                self._items.popleft()
                self.total_evicted_fifo += 1
            self._items.append(
                DistillItem(
                    record=item.record,
                    value_target=target_v,
                    is_specialist_seat=item.is_specialist_seat,
                    uses=0,
                )
            )
            added += 1
            self.total_added += 1
        return added

    def sample_batch(self, batch_size: int, rng: random.Random) -> list[DistillItem]:
        """无放回随机抽取一批样本，递增使用计数并立即淘汰达到 `max_replay` 上限的样本

        Args:
            batch_size: 请求批大小。
            rng: Python 随机源。

        Returns:
            抽中的 `DistillItem` 列表。

        Raises:
            ValueError: 批大小非正或当前池内样本不足。
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        n_avail = len(self._items)
        if n_avail < batch_size:
            raise ValueError(f"buffer has {n_avail} items, fewer than batch_size={batch_size}")
        chosen_indices = set(rng.sample(range(n_avail), batch_size))
        batch: list[DistillItem] = []
        survivors: deque[DistillItem] = deque()
        for idx, item in enumerate(self._items):
            if idx in chosen_indices:
                item.uses += 1
                batch.append(item)
                if item.uses < self.max_replay:
                    survivors.append(item)
                else:
                    self.total_evicted_replay += 1
            else:
                survivors.append(item)
        self._items = survivors
        rng.shuffle(batch)
        return batch


def split_exhaustive_obs_to_records(
    obs: Mapping[str, Any],
    sequences: Mapping[str, np.ndarray],
    frame_offsets: np.ndarray,
    masks: Mapping[str, np.ndarray],
    exhaustive_flags: Sequence[bool],
    teacher_probs_by_frame: Mapping[int, np.ndarray],
    *,
    transition_feat: np.ndarray | None = None,
    trans_valid: np.ndarray | None = None,
) -> dict[int, FrameRecord]:
    """从 `observe_and_legal_batch` 结果中仅提取指定 `exhaustive=True` 帧的多路径 `FrameRecord`

    Args:
        obs: 多帧 `feat4` 观察字典。
        sequences: 全批次规范完整路径 CSR。
        frame_offsets: 帧到路径的偏移数组。
        masks: 逐路径符号的合法候选 CSR。
        exhaustive_flags: 每帧是否完成全枚举。
        teacher_probs_by_frame: 需要提取的帧下标到无噪声归一 `teacher_probs` 的映射。

    Returns:
        `frame_idx -> 多路径 FrameRecord` 字典。
    """
    if not teacher_probs_by_frame:
        return {}
    frames = np.asarray(obs["frames"], dtype=np.uint64)
    n_frames = len(frames)
    glob = np.asarray(obs["global"], dtype=np.int64)
    players = np.asarray(obs["global_player"], dtype=np.int64).reshape(n_frames, 2, -1)
    token_header = np.asarray(obs["token_header"], dtype=np.int64)
    entity_dyn = np.asarray(obs["entity_dyn"], dtype=np.int64)
    rel = np.asarray(obs["rel_bitmask_u16"], dtype=np.uint16)
    syn_bits = np.asarray(obs["syn_bitmask_u16"], dtype=np.uint16) if "syn_bitmask_u16" in obs else None
    syn_sc = np.asarray(obs["syn_entity_scalars"], dtype=np.float32) if "syn_entity_scalars" in obs else None
    t_feat_all = np.asarray(transition_feat, dtype=np.float16) if transition_feat is not None else None
    t_valid_all = np.asarray(trans_valid, dtype=np.bool_) if trans_valid is not None else None
    pages = np.asarray(obs["pages"], dtype=np.uint64)
    page_keys = np.asarray(obs["page_keys"], dtype=np.uint64)

    path_syms = np.asarray(sequences["symbols"], dtype=np.uint64)
    path_offs = np.asarray(sequences["offsets"], dtype=np.int64)
    mask_syms = np.asarray(masks["symbols"], dtype=np.uint64)
    mask_offs = np.asarray(masks["offsets"], dtype=np.int64)

    token_starts = frames[:, 3].astype(np.int64)
    token_ends = (frames[:, 3] + frames[:, 4]).astype(np.int64)
    frame_edges = np.arange(n_frames + 1, dtype=np.int64)
    side_bounds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in frame_tables(dict(obs)):
        arr = np.asarray(obs[name], dtype=np.int64)
        edges = np.searchsorted(arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64), frame_edges)
        side_bounds[name] = (arr, edges[:-1], edges[1:])
    for name in TOKEN_TABLES:
        arr = np.asarray(obs[name], dtype=np.int64)
        col = arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64)
        starts = np.searchsorted(col, token_starts)
        ends = np.searchsorted(col, token_ends)
        side_bounds[name] = (arr, starts, ends)

    out: dict[int, FrameRecord] = {}
    for i, probs in teacher_probs_by_frame.items():
        if not exhaustive_flags[i]:
            continue
        k0, k1 = int(frame_offsets[i]), int(frame_offsets[i + 1])
        if k1 <= k0:
            continue
        f_row = frames[i].copy()
        t_start = int(f_row[3])
        t_len = int(f_row[4])
        r_start = int(f_row[7])
        p_start = int(f_row[8])
        p_count = int(f_row[9])

        p_slice = pages[p_start : p_start + p_count].copy()
        if len(p_slice):
            k_start = int(p_slice[0, 1])
            k_end = int(p_slice[-1, 1] + p_slice[-1, 2])
            p_slice[:, 0] = 0
            p_slice[:, 1] -= k_start
            pk_slice = page_keys[k_start:k_end].copy()
        else:
            pk_slice = np.empty((0, 4), dtype=np.uint64)

        f_row[3] = 0
        f_row[7] = 0
        f_row[8] = 0

        side: dict[str, np.ndarray] = {}
        for name in frame_tables(dict(obs)):
            arr, a, b = side_bounds[name]
            sub = arr[a[i] : b[i]].copy()
            if len(sub):
                sub[:, 0] = 0
            side[name] = sub
        for name in TOKEN_TABLES:
            arr, a, b = side_bounds[name]
            sub = arr[a[i] : b[i]].copy()
            if len(sub):
                sub[:, 0] -= t_start
            side[name] = sub

        s0, s1 = int(path_offs[k0]), int(path_offs[k1])
        p_lens = np.diff(path_offs[k0 : k1 + 1]).astype(np.uint64)
        m0, m1 = int(mask_offs[s0]), int(mask_offs[s1])
        m_lens = np.diff(mask_offs[s0 : s1 + 1]).astype(np.uint64)

        out[i] = FrameRecord(
            frame=f_row,
            global_row=glob[i].copy(),
            global_player=players[i].copy(),
            token_header=token_header[t_start : t_start + t_len].copy(),
            entity_dyn=entity_dyn[t_start : t_start + t_len].copy(),
            rel_bitmask_u16=rel[r_start : r_start + t_len * t_len].copy(),
            pages=p_slice,
            page_keys=pk_slice,
            side_tables=side,
            path_symbols=path_syms[s0:s1].copy(),
            mask_symbols=mask_syms[m0:m1].copy(),
            mask_lengths=m_lens,
            actor=int(f_row[0]),
            is_forced=(k1 - k0 == 1),
            persona_id=0,
            path_lengths=p_lens,
            teacher_probs=np.asarray(probs, dtype=np.float32).copy(),
            transition_feat=t_feat_all[k0:k1].copy() if t_feat_all is not None else None,
            trans_valid=bool(t_valid_all[i]) if t_valid_all is not None else False,
            syn_bitmask_u16=syn_bits[r_start : r_start + t_len * t_len].copy() if syn_bits is not None else None,
            syn_entity_scalars=syn_sc[t_start : t_start + t_len].copy() if syn_sc is not None else None,
        )
    return out


def merge_frame_records_to_obs(records: Sequence[FrameRecord]) -> dict[str, Any]:
    """合并蒸馏样本并保留旧教师附带的协同列

    Args:
        records: 按训练批次顺序排列的多路径记录。

    Returns:
        公开观测表。混合批次中缺失协同列的帧按实际节点数补零。

    Raises:
        ValueError: 输入记录为空。
    """
    obs = _merge_feat4(records)
    if not any(r.syn_bitmask_u16 is not None for r in records):
        return obs
    bits, scalars = [], []
    for rec in records:
        n = int(rec.frame[4])
        bits.append(rec.syn_bitmask_u16 if rec.syn_bitmask_u16 is not None else np.zeros(n * n, dtype=np.uint16))
        scalars.append(
            rec.syn_entity_scalars if rec.syn_entity_scalars is not None else np.zeros((n, 5), dtype=np.float32)
        )
    obs["syn_bitmask_u16"] = np.concatenate(bits, dtype=np.uint16)
    obs["syn_entity_scalars"] = np.concatenate(scalars, dtype=np.float32)
    return obs


def _build_multipath_csr_from_records(
    records: Sequence[FrameRecord],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    per_plens = [
        np.asarray(r.path_lengths, dtype=np.uint64)
        if r.path_lengths is not None
        else np.array([len(r.path_symbols)], dtype=np.uint64)
        for r in records
    ]
    if any(len(pl) == 0 for pl in per_plens):
        raise ValueError("distillation requires at least one complete path per FrameRecord")
    frame_counts = np.asarray([len(pl) for pl in per_plens], dtype=np.uint64)
    frame_offs = np.zeros(len(records) + 1, dtype=np.uint64)
    np.cumsum(frame_counts, out=frame_offs[1:])

    all_plens = np.concatenate(per_plens, axis=0).astype(np.uint64, copy=False)
    path_offs = np.zeros(len(all_plens) + 1, dtype=np.uint64)
    np.cumsum(all_plens, out=path_offs[1:])
    path_syms = np.concatenate([r.path_symbols for r in records], axis=0).astype(np.uint64, copy=False)
    sequences = {"symbols": path_syms, "offsets": path_offs}

    all_mlens = np.concatenate([r.mask_lengths for r in records], axis=0).astype(np.uint64, copy=False)
    mask_offs = np.zeros(len(all_mlens) + 1, dtype=np.uint64)
    np.cumsum(all_mlens, out=mask_offs[1:])
    mask_syms = np.concatenate([r.mask_symbols for r in records], axis=0).astype(np.uint64, copy=False)
    masks = {"symbols": mask_syms, "offsets": mask_offs}
    return sequences, frame_offs, masks


def _pack_distill_minibatch_full(
    items: Sequence[DistillItem],
    *,
    device: torch.device,
    config: V4ModelConfig,
) -> tuple[WorldBatch, ActionBatch, np.ndarray, Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
    if not items:
        raise ValueError("items must be non-empty")
    records = [it.record for it in items]
    obs = merge_frame_records_to_obs(records)
    world = adapt_batch(obs, device=device, config=config)
    sequences, frame_offs, masks = _build_multipath_csr_from_records(records)
    actions = ActionBatch.pack(world, sequences, frame_offs, masks)
    t_feat: Tensor | None = None
    t_valid: Tensor | None = None
    if config.transition_dim:
        t_feat, t_valid = _pack_records_transition(records, frame_offs, device=device)
    probs_np = np.concatenate(
        [
            np.asarray(r.teacher_probs, dtype=np.float32)
            if r.teacher_probs is not None
            else np.ones(1, dtype=np.float32)
            for r in records
        ],
        axis=0,
    )
    outcomes_np = np.asarray([it.value_target for it in items], dtype=np.float32)
    spec_np = np.asarray([it.is_specialist_seat for it in items], dtype=np.bool_)
    return (
        world,
        actions,
        frame_offs,
        torch.as_tensor(outcomes_np, dtype=torch.float32, device=device),
        torch.as_tensor(probs_np, dtype=torch.float32, device=device),
        torch.as_tensor(spec_np, dtype=torch.bool, device=device),
        t_feat,
        t_valid,
    )


def pack_distill_minibatch(
    items: Sequence[DistillItem],
    *,
    device: torch.device,
    config: V4ModelConfig,
) -> tuple[WorldBatch, ActionBatch, Tensor, Tensor, Tensor]:
    """将一批 `DistillItem` 打包为可直接送入 `compute_v4_bc_loss_from_actions` 的设备张量

    Args:
        items: 非空蒸馏样本序列。
        device: 目标训练设备。
        config: 学生模型配置。

    Returns:
        五元组 `(world, actions, outcomes, teacher_probs, is_specialist_mask)`。
    """
    world, actions, _frame_offs, outcomes, teacher_probs, spec_mask, _tf, _tv = _pack_distill_minibatch_full(
        items, device=device, config=config
    )
    return world, actions, outcomes, teacher_probs, spec_mask


def run_student_distill_step(
    student: V4Model,
    items: Sequence[DistillItem],
    *,
    device: torch.device,
    use_bf16: bool = False,
    value_weight: float = 0.25,
    z_weight: float = 1e-4,
    delta_l2_weight: float = 0.0,
) -> tuple[Tensor, dict[str, float], dict[str, float]]:
    """单次学生前向调用 `compute_v4_bc_loss_from_actions` 并零额外前向提取 `base / specialist` 分组指标

    Args:
        student: 处于训练态的学生模型。
        items: 当前小批样本列表。
        device: 计算设备。
        use_bf16: 是否开启 CUDA BF16 autocast。
        value_weight: 公开价值 BCE 损失权重（规格默认 `0.25`）。
        z_weight: 配分函数平方正则系数（规格默认 `1e-4`）。
        delta_l2_weight: `trans28.v1` 重排增量 L2 正则系数（V7 §9.5 默认 `1e-4`）。

    Returns:
        三元组 `(loss_tensor, loss_metrics, group_sums)`；其中 `group_sums` 含 `base_*` 与 `spec_*`
        逐帧加总统计，便于单卡或跨卡精确按样本数归约。
    """
    world, actions, frame_offs, outcomes, teacher_probs, spec_mask, t_feat, t_valid = _pack_distill_minibatch_full(
        items, device=device, config=student.config
    )
    per_frame: dict[str, Tensor] = {}
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        loss_out = compute_v4_bc_loss_from_actions(
            student,
            world,
            actions,
            outcomes=outcomes,
            teacher_probs=teacher_probs,
            label_smoothing=0.0,
            entropy_coef=0.0,
            value_weight=value_weight,
            value_smoothing=0.0,
            z_weight=z_weight,
            frame_offsets=frame_offs if student.config.transition_dim else None,
            transition_feat=t_feat,
            trans_valid=t_valid,
            delta_l2_weight=delta_l2_weight if student.config.transition_dim else 0.0,
            per_frame_out=per_frame,
        )

    with torch.no_grad():
        frame_ce = per_frame["frame_ce"]
        frame_top1 = per_frame["frame_top1"]
        frame_brier = per_frame["frame_brier"]
        base_mask = ~spec_mask
        group_sums = {
            "base_n": float(base_mask.sum().item()),
            "base_ce_sum": float(frame_ce[base_mask].sum().item()),
            "base_top1_sum": float(frame_top1[base_mask].sum().item()),
            "base_brier_sum": float(frame_brier[base_mask].sum().item()),
            "spec_n": float(spec_mask.sum().item()),
            "spec_ce_sum": float(frame_ce[spec_mask].sum().item()),
            "spec_top1_sum": float(frame_top1[spec_mask].sum().item()),
            "spec_brier_sum": float(frame_brier[spec_mask].sum().item()),
        }

    return loss_out.loss, loss_out.metrics, group_sums


def build_distill_optimizer(
    student: V4Model,
    *,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    value_lr_scale: float = 0.25,
    value_weight_decay: float = 1e-2,
    value_residual_lr_scale: float = 1.5,
    device: torch.device,
) -> torch.optim.AdamW:
    """按规格构造学生优化器（公开价值主头 `0.25x`、价值残差分支独立 `1.5x` 放大）

    Args:
        student: 待优化的蒸馏学生模型。
        lr: 主干峰值学习率。
        weight_decay: 主干与价值残差分支的权重衰减。
        value_lr_scale: 基础公开价值头学习率缩放倍率（默认 `0.25`）。
        value_weight_decay: 基础公开价值头权重衰减（默认 `1e-2`）。
        value_residual_lr_scale: `encoder.value_head.residual.*` 独立学习率缩放倍率（默认 `1.5`）。
        device: 训练设备，CUDA 时自动启用融合 AdamW。

    Returns:
        配置好分组学习率倍率的 `AdamW` 优化器；无残差分支时维持 2 组以向后兼容旧断点。
    """
    value_residual_params = [
        p for name, p in student.named_parameters() if name.startswith("encoder.value_head.residual.")
    ]
    value_params = [
        p
        for name, p in student.named_parameters()
        if name.startswith("encoder.value_head.") and not name.startswith("encoder.value_head.residual.")
    ]
    base_params = [p for name, p in student.named_parameters() if not name.startswith("encoder.value_head.")]
    param_groups: list[dict[str, Any]] = [
        {
            "params": base_params,
            "lr": lr,
            "weight_decay": weight_decay,
            "lr_scale": 1.0,
            "group_name": "base",
        },
        {
            "params": value_params,
            "lr": lr * value_lr_scale,
            "weight_decay": value_weight_decay,
            "lr_scale": value_lr_scale,
            "group_name": "value_head",
        },
    ]
    if value_residual_params:
        param_groups.append(
            {
                "params": value_residual_params,
                "lr": lr * value_residual_lr_scale,
                "weight_decay": weight_decay,
                "lr_scale": value_residual_lr_scale,
                "group_name": "value_head_residual",
            }
        )
    return torch.optim.AdamW(param_groups, fused=device.type == "cuda")


def _draw_safe_seed(rng: random.Random) -> int:
    while True:
        seed = rng.getrandbits(63) or 1
        if not (_V6_LOCKED_SEED_LO <= seed <= _V6_LOCKED_SEED_HI):
            return seed


def _reset_distill_slots(
    pool: Any,
    slots: Sequence[int],
    episodes: list[_DistillEpisode],
    *,
    deck_probs: Sequence[float],
    router: TeacherRouter,
    rng: random.Random,
    next_game_id: list[int],
    max_forced: int,
) -> tuple[int, int]:
    err_cnt = 0
    done_cnt = 0
    num_decks = len(deck_probs)
    deck_indices = list(range(num_decks))
    pending = list(slots)
    while pending:
        games = []
        for s in pending:
            d0, d1 = rng.choices(deck_indices, weights=deck_probs, k=2)
            seed = _draw_safe_seed(rng)
            gid = next_game_id[0]
            next_game_id[0] += 1
            episodes[s] = _DistillEpisode(
                d0=d0,
                d1=d1,
                seed=seed,
                game_id=gid,
                steps=0,
                is_specialist_game=router.is_specialist_game(d0, d1),
                pending=[],
            )
            games.append((s, d0, d1, seed))
        pool.reset_slots(games)
        winners, errors, _ = pool.fold_forced_slots(pending, max_forced=max_forced)
        retry = []
        for s, w, e in zip(pending, winners, errors, strict=True):
            if e is not None:
                err_cnt += 1
                retry.append(s)
            elif w is not None:
                done_cnt += 1
                retry.append(s)
        pending = retry
    return err_cnt, done_cnt


def _sample_action_from_log_pi(
    lp: Tensor,
    *,
    is_chain_window: bool,
    path_syms: np.ndarray,
    path_offs: np.ndarray,
    a: int,
    b: int,
    temperature: float,
    epsilon_chain: float,
    proposal_mode: str,
    torch_rng: torch.Generator,
) -> int:
    if temperature != 1.0 and temperature > 0.0:
        lp_scaled = torch.log_softmax(lp / temperature, dim=0)
    else:
        lp_scaled = torch.log_softmax(lp, dim=0)
    if is_chain_window and epsilon_chain > 0.0:
        cands = [path_syms[int(path_offs[p]) : int(path_offs[p + 1])].tolist() for p in range(a, b)]
        choice = sample_chain_action(
            lp_scaled,
            cands,
            is_chain_window=True,
            epsilon_chain=epsilon_chain,
            proposal_mode=proposal_mode,
            generator=torch_rng,
        )
        return int(choice.index)
    probs = lp_scaled.exp()
    return int(torch.multinomial(probs, 1, generator=torch_rng).item())


@torch.inference_mode()
def _collect_distill_unroll(
    pool: Any,
    episodes: list[_DistillEpisode],
    *,
    student: V4Model,
    router: TeacherRouter,
    buffer: OnlineDistillBuffer,
    deck_probs: Sequence[float],
    unroll_steps: int,
    beta: float,
    alpha_general: float,
    temperature: float,
    epsilon_chain: float,
    proposal_mode: str,
    limit: int,
    beam_width: int,
    max_game_steps: int,
    max_forced: int,
    device: torch.device,
    use_bf16: bool,
    rng: random.Random,
    torch_rng: torch.Generator,
    next_game_id: list[int],
) -> dict[str, int]:
    """执行一段在线蒸馏采样与路由教师全枚举打标（D1 零额外前向，D2 教师仅打标一次）"""
    num_envs = len(episodes)
    student.eval()
    stats = {
        "env_frames": 0,
        "labeled_frames": 0,
        "buffered_frames": 0,
        "beam_skipped": 0,
        "forced_steps": 0,
        "completed_games": 0,
        "error_games": 0,
        "cap_games": 0,
    }

    for _ in range(unroll_steps):
        info = pool.active_actors()
        live_slots = info["slot_ids"].tolist()
        live_actors = info["actors"].tolist()
        actor_by_slot = dict(zip(live_slots, live_actors, strict=True))

        groups: dict[int, list[int]] = defaultdict(list)
        err_slots: set[int] = set()
        for s in range(num_envs):
            if s not in actor_by_slot:
                err_slots.add(s)
                continue
            ep = episodes[s]
            key = router.route_key(ep.d0, ep.d1, int(actor_by_slot[s]))
            groups[key].append(s)

        step_actions: list[tuple[int, list[list[int]]]] = []
        student_exec_jobs: list[tuple[dict[str, Any], list[int], list[int]]] = []

        for key, group_slots in groups.items():
            teacher = router.get_teacher(key)
            is_spec_seat = key != BASE_TEACHER_KEY
            batch = pool.observe_and_legal_batch(group_slots, limit=limit)
            for err_slot, _msg in batch["errors"]:
                err_slots.add(int(err_slot))
            for f_slot, f_path in zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True):
                stats["forced_steps"] += 1
                step_actions.append((int(f_slot), f_path))

            m_slots = [int(s) for s in batch["model_slots"].tolist()]
            if not m_slots:
                continue
            stats["env_frames"] += len(m_slots)

            obs = batch["observation"]
            seqs = batch["sequences"]
            frame_offs = batch["frame_offsets"]
            masks = batch["masks"]
            exhaustive = [bool(x) for x in batch["exhaustive"].tolist()]

            # 路由教师单次前向（D1 纯评分剪枝 + 延后 v_probs D2H）：仅在存在常规全枚举帧或需教师执子时执行。
            use_student_flags = [(beta >= 1.0) or (beta > 0.0 and rng.random() < beta) for _ in range(len(m_slots))]
            has_any_exhaustive = int(frame_offs[-1]) > 0
            need_teacher_beam = any(
                (not ex) and (not use_s) for ex, use_s in zip(exhaustive, use_student_flags, strict=True)
            )

            teacher_encoded = None
            teacher_lp_all: Tensor | None = None
            teacher_v_probs: np.ndarray | None = None
            if has_any_exhaustive or need_teacher_beam:
                t_world = adapt_batch(obs, device=device, config=teacher.config)
                t_trans_kw = _batch_transition_kwargs(teacher, batch) if has_any_exhaustive else {}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    teacher_encoded = teacher.encode(t_world)
                    t_lp_gpu = (
                        teacher.decoder.score_log_probs(teacher_encoded, seqs, frame_offs, masks, **t_trans_kw)
                        if has_any_exhaustive
                        else None
                    )
                    t_v_gpu = teacher_encoded.v_pub_logit.float().sigmoid()
                if t_lp_gpu is not None:
                    teacher_lp_all = t_lp_gpu.float().cpu()
                teacher_v_probs = t_v_gpu.cpu().numpy()

            probs_by_frame: dict[int, np.ndarray] = {}
            if has_any_exhaustive:
                assert teacher_lp_all is not None
                for i, ex in enumerate(exhaustive):
                    if ex:
                        a, b = int(frame_offs[i]), int(frame_offs[i + 1])
                        probs_by_frame[i] = (
                            torch.softmax(teacher_lp_all[a:b], dim=0).numpy().astype(np.float32, copy=False)
                        )

            records_by_frame = split_exhaustive_obs_to_records(
                obs,
                seqs,
                frame_offs,
                masks,
                exhaustive,
                probs_by_frame,
                transition_feat=batch.get("transition_feat") if student.config.transition_dim else None,
                trans_valid=batch.get("trans_valid") if student.config.transition_dim else None,
            )
            for i, rec in records_by_frame.items():
                assert teacher_v_probs is not None
                slot_id = m_slots[i]
                episodes[slot_id].pending.append(
                    _PendingFrame(
                        record=rec,
                        v_teacher_prob=float(teacher_v_probs[i]),
                        is_specialist_seat=is_spec_seat,
                    )
                )
                stats["labeled_frames"] += 1

            path_offs = seqs["offsets"]
            path_syms = seqs["symbols"]
            chain_flags = obs["global"][:, _CHAIN_COL].astype(bool)

            stu_indices: list[int] = []
            stu_slots: list[int] = []
            for i, slot_id in enumerate(m_slots):
                if not exhaustive[i]:
                    stats["beam_skipped"] += 1
                if use_student_flags[i]:
                    stu_indices.append(i)
                    stu_slots.append(slot_id)
                elif exhaustive[i]:
                    assert teacher_lp_all is not None
                    a, b = int(frame_offs[i]), int(frame_offs[i + 1])
                    pick = _sample_action_from_log_pi(
                        teacher_lp_all[a:b],
                        is_chain_window=bool(chain_flags[i]),
                        path_syms=path_syms,
                        path_offs=path_offs,
                        a=a,
                        b=b,
                        temperature=temperature,
                        epsilon_chain=epsilon_chain,
                        proposal_mode=proposal_mode,
                        torch_rng=torch_rng,
                    )
                    p_idx = a + pick
                    s0, s1 = int(path_offs[p_idx]), int(path_offs[p_idx + 1])
                    step_actions.append((slot_id, path_syms[s0:s1].tolist()))
                else:
                    assert teacher_encoded is not None
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        single = teacher_encoded.select(torch.tensor([i], device=device))
                        candidates = beam_search(
                            teacher.decoder,
                            single,
                            lambda paths, slot=slot_id: pool.prefix_masks([(slot, p) for p in paths]),
                            beam_width,
                        )
                    beam_lp = torch.tensor([sc for _, sc in candidates], dtype=torch.float32)
                    beam_dist = torch.log_softmax(beam_lp / max(temperature, 1e-4), dim=0)
                    pick = int(torch.multinomial(beam_dist.exp(), 1, generator=torch_rng).item())
                    step_actions.append((slot_id, candidates[pick][0]))

            if stu_indices:
                student_exec_jobs.append((batch, stu_indices, stu_slots))

        # D2 学生执子：复用已取出的 batch 观察做一次学生推理选动作（不重复调 Rust observe）。
        for batch, stu_indices, stu_slots in student_exec_jobs:
            obs = batch["observation"]
            seqs = batch["sequences"]
            frame_offs = batch["frame_offsets"]
            masks = batch["masks"]
            exhaustive = [bool(x) for x in batch["exhaustive"].tolist()]
            path_offs = seqs["offsets"]
            path_syms = seqs["symbols"]
            chain_flags = obs["global"][:, _CHAIN_COL].astype(bool)

            s_world = adapt_batch(obs, device=device, config=student.config)
            s_trans_kw = _batch_transition_kwargs(student, batch) if int(frame_offs[-1]) > 0 else {}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                s_encoded = student.encode(s_world)
                s_lp_gpu = (
                    student.decoder.score_log_probs(s_encoded, seqs, frame_offs, masks, **s_trans_kw)
                    if int(frame_offs[-1]) > 0
                    else None
                )
            s_lp_all = s_lp_gpu.float().cpu() if s_lp_gpu is not None else None

            for i, slot_id in zip(stu_indices, stu_slots, strict=True):
                if exhaustive[i]:
                    assert s_lp_all is not None
                    a, b = int(frame_offs[i]), int(frame_offs[i + 1])
                    pick = _sample_action_from_log_pi(
                        s_lp_all[a:b],
                        is_chain_window=bool(chain_flags[i]),
                        path_syms=path_syms,
                        path_offs=path_offs,
                        a=a,
                        b=b,
                        temperature=temperature,
                        epsilon_chain=epsilon_chain,
                        proposal_mode=proposal_mode,
                        torch_rng=torch_rng,
                    )
                    p_idx = a + pick
                    s0, s1 = int(path_offs[p_idx]), int(path_offs[p_idx + 1])
                    step_actions.append((slot_id, path_syms[s0:s1].tolist()))
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        single = s_encoded.select(torch.tensor([i], device=device))
                        candidates = beam_search(
                            student.decoder,
                            single,
                            lambda paths, slot=slot_id: pool.prefix_masks([(slot, p) for p in paths]),
                            beam_width,
                        )
                    beam_lp = torch.tensor([sc for _, sc in candidates], dtype=torch.float32)
                    beam_dist = torch.log_softmax(beam_lp / max(temperature, 1e-4), dim=0)
                    pick = int(torch.multinomial(beam_dist.exp(), 1, generator=torch_rng).item())
                    step_actions.append((slot_id, candidates[pick][0]))

        reset_needed: list[int] = list(err_slots)
        for s in err_slots:
            episodes[s].pending.clear()
            stats["error_games"] += 1

        if step_actions:
            winners, errors, _ = pool.step_resilient_and_fold_forced(step_actions, max_forced=max_forced)
            for (s, _), winner, err in zip(step_actions, winners, errors, strict=True):
                ep = episodes[s]
                ep.steps += 1
                if err is not None:
                    ep.pending.clear()
                    stats["error_games"] += 1
                    reset_needed.append(s)
                elif winner is not None:
                    stats["completed_games"] += 1
                    if ep.pending:
                        stats["buffered_frames"] += buffer.add_completed_game(
                            ep.pending,
                            winner=int(winner),
                            is_specialist_game=ep.is_specialist_game,
                            alpha_general=alpha_general,
                        )
                        ep.pending.clear()
                    reset_needed.append(s)
                elif ep.steps >= max_game_steps:
                    ep.pending.clear()
                    stats["cap_games"] += 1
                    reset_needed.append(s)

        if reset_needed:
            e_r, d_r = _reset_distill_slots(
                pool,
                sorted(set(reset_needed)),
                episodes,
                deck_probs=deck_probs,
                router=router,
                rng=rng,
                next_game_id=next_game_id,
                max_forced=max_forced,
            )
            stats["error_games"] += e_r
            stats["completed_games"] += d_r

    return stats


def _pick_step_greedy(
    path_syms: np.ndarray,
    path_offs: np.ndarray,
    log_p_t: np.ndarray,
    start: int,
    end: int,
) -> int:
    alive = list(range(start, end))
    step = 0
    while len(alive) > 1:
        best_score = -float("inf")
        best_sym: tuple[int, int, int, int] | None = None
        for p_idx in alive:
            s0 = int(path_offs[p_idx])
            s1 = int(path_offs[p_idx + 1])
            if s0 + step >= s1:
                continue
            score = float(log_p_t[p_idx, step])
            sym = (
                int(path_syms[s0 + step, 0]),
                int(path_syms[s0 + step, 1]),
                int(path_syms[s0 + step, 2]),
                int(path_syms[s0 + step, 3]),
            )
            if score > best_score:
                best_score = score
                best_sym = sym
        if best_sym is None:
            break
        alive = [
            p_idx
            for p_idx in alive
            if int(path_offs[p_idx]) + step < int(path_offs[p_idx + 1])
            and (
                int(path_syms[int(path_offs[p_idx]) + step, 0]),
                int(path_syms[int(path_offs[p_idx]) + step, 1]),
                int(path_syms[int(path_offs[p_idx]) + step, 2]),
                int(path_syms[int(path_offs[p_idx]) + step, 3]),
            )
            == best_sym
        ]
        step += 1
    return alive[0] - start


@torch.inference_mode()
def evaluate_student_vs_base(
    ext: Any,
    *,
    pack: Path,
    decks: Path,
    rules: Feat4Rules,
    student: V4Model,
    base_teacher: V4Model,
    specialist_indices: Sequence[int],
    num_pairs: int,
    num_envs: int,
    limit: int,
    max_steps: int,
    seed: int,
    rank: int,
    world_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, Any]:
    """在 D2 阶段按同发牌换席快速抽测学生对 50k 母本的胜率（支持多卡分簇并行归约）"""
    student.eval()
    base_teacher.eval()
    pool_kwargs = rules.pool_kwargs()
    if student.config.use_deck_summary or base_teacher.config.use_deck_summary:
        pool_kwargs["use_deck_summary"] = True
    eval_uses_transition = bool(student.config.transition_dim or base_teacher.config.transition_dim)
    if eval_uses_transition:
        pool_kwargs["enable_transition"] = True
    local_pairs = [p for p in range(num_pairs) if p % world_size == rank]
    local_games: list[tuple[int, int, int, int]] = []
    rng = random.Random(seed)
    probe_pool = ext.Feat4EnvPool(
        str(pack), str(decks), max(1, min(num_envs, max(1, 2 * len(local_pairs)))), known_to_viewer=True, **pool_kwargs
    )
    num_decks = len(probe_pool.deck_ids)
    spec_set = set(specialist_indices)

    all_schedule: list[tuple[int, int, int, int]] = []
    for pair_idx in range(num_pairs):
        d0 = pair_idx % num_decks
        d1 = rng.randrange(num_decks)
        g_seed = seed + pair_idx * 131 + 17
        if _V6_LOCKED_SEED_LO <= g_seed <= _V6_LOCKED_SEED_HI:
            g_seed += 200_000_000
        if pair_idx % world_size == rank:
            all_schedule.append((d0, d1, g_seed, 0))
            all_schedule.append((d0, d1, g_seed, 1))
    local_games = all_schedule

    active: dict[int, tuple[int, int, int, int]] = {}  # slot -> (d0, d1, student_seat, steps)
    cursor = 0
    max_slots = max(1, min(num_envs, len(local_games)))
    wins = total = non_spec_wins = non_spec_total = spec_wins = spec_total = err_cnt = cap_cnt = 0

    while active or cursor < len(local_games):
        resets = []
        for slot in range(max_slots):
            if slot in active or cursor >= len(local_games):
                continue
            d0, d1, g_seed, s_seat = local_games[cursor]
            cursor += 1
            active[slot] = (d0, d1, s_seat, 0)
            resets.append((slot, d0, d1, g_seed))
        if not active:
            break
        if resets:
            probe_pool.reset_slots(resets)

        info = probe_pool.active_actors()
        side_slots: list[list[int]] = [[], []]
        for slot, actor in zip(info["slot_ids"].tolist(), info["actors"].tolist(), strict=True):
            if slot not in active:
                continue
            side = 0 if int(actor) == active[slot][2] else 1
            side_slots[side].append(int(slot))

        actions: list[tuple[int, list[list[int]]]] = []
        bad_slots: set[int] = set()
        for side, runner in ((0, student), (1, base_teacher)):
            slots_here = side_slots[side]
            if not slots_here:
                continue
            obs_kw: dict[str, Any] = {}
            if eval_uses_transition and not runner.config.transition_dim:
                obs_kw["compute_transition"] = False
            batch = probe_pool.observe_and_legal_batch(slots_here, limit=limit, **obs_kw)
            for err_slot, _msg in batch["errors"]:
                bad_slots.add(int(err_slot))
            for f_slot, f_path in zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True):
                actions.append((int(f_slot), f_path))
            m_slots = [int(s) for s in batch["model_slots"].tolist()]
            if not m_slots:
                continue
            w_batch = adapt_batch(batch["observation"], device=device, config=runner.config)
            seqs = batch["sequences"]
            f_offs = batch["frame_offsets"]
            masks = batch["masks"]
            ex_flags = batch["exhaustive"].tolist()
            has_ex = int(f_offs[-1]) > 0
            r_trans_kw = _batch_transition_kwargs(runner, batch) if has_ex else {}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                enc = runner.encode(w_batch)
                if runner.config.transition_dim:
                    lp_gpu = runner.decoder.score_log_probs(enc, seqs, f_offs, masks, **r_trans_kw) if has_ex else None
                    step_lp_gpu = None
                else:
                    lp_gpu = None
                    step_lp_gpu = (
                        runner.decoder.score_log_probs(enc, seqs, f_offs, masks, return_step_logp=True)[1]
                        if has_ex
                        else None
                    )
            lp_cpu = lp_gpu.float().cpu() if lp_gpu is not None else None
            step_lp = step_lp_gpu.float().cpu().numpy() if step_lp_gpu is not None else None
            p_offs = seqs["offsets"]
            p_syms = seqs["symbols"]
            for i, slot_id in enumerate(m_slots):
                if ex_flags[i]:
                    a, b = int(f_offs[i]), int(f_offs[i + 1])
                    if runner.config.transition_dim:
                        assert lp_cpu is not None
                        pick = int(torch.argmax(lp_cpu[a:b]).item())
                    else:
                        assert step_lp is not None
                        pick = _pick_step_greedy(p_syms, p_offs, step_lp, a, b)
                    p_idx = a + pick
                    s0, s1 = int(p_offs[p_idx]), int(p_offs[p_idx + 1])
                    actions.append((slot_id, p_syms[s0:s1].tolist()))
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        single = enc.select(torch.tensor([i], device=device))
                        cands = beam_search(
                            runner.decoder,
                            single,
                            lambda paths, s=slot_id: probe_pool.prefix_masks([(s, p) for p in paths]),
                            1,
                        )
                    actions.append((slot_id, max(cands, key=lambda x: x[1])[0]))

        for slot_id in bad_slots:
            active.pop(slot_id, None)
            err_cnt += 1

        if actions:
            winners, errors = probe_pool.step_resilient(actions)
            for (slot_id, _), winner, err in zip(actions, winners, errors, strict=True):
                if slot_id not in active:
                    continue
                d0, d1, s_seat, steps = active[slot_id]
                steps += 1
                if err is not None:
                    err_cnt += 1
                    active.pop(slot_id, None)
                elif winner is not None:
                    won = int(int(winner) == s_seat)
                    wins += won
                    total += 1
                    stu_deck = d0 if s_seat == 0 else d1
                    if stu_deck in spec_set:
                        spec_wins += won
                        spec_total += 1
                    else:
                        non_spec_wins += won
                        non_spec_total += 1
                    active.pop(slot_id, None)
                elif steps >= max_steps:
                    cap_cnt += 1
                    active.pop(slot_id, None)
                else:
                    active[slot_id] = (d0, d1, s_seat, steps)

    vec = torch.tensor(
        [wins, total, non_spec_wins, non_spec_total, spec_wins, spec_total, err_cnt, cap_cnt],
        dtype=torch.int64,
        device=device,
    )
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    w_all, n_all, w_ns, n_ns, w_sp, n_sp, e_all, c_all = [int(x) for x in vec.tolist()]
    return {
        "eval_games": n_all,
        "eval_wins": w_all,
        "eval_winrate": round(w_all / max(n_all, 1), 4),
        "eval_non_specialist_games": n_ns,
        "eval_non_specialist_winrate": round(w_ns / max(n_ns, 1), 4) if n_ns else None,
        "eval_specialist_games": n_sp,
        "eval_specialist_winrate": round(w_sp / max(n_sp, 1), 4) if n_sp else None,
        "eval_error_games": e_all,
        "eval_cap_games": c_all,
    }


def save_distill_checkpoint(
    path: Path,
    *,
    student: V4Model,
    optimizer: torch.optim.Optimizer,
    tier: str,
    global_step: int,
    collected_frames: int,
    trained_samples: int,
    next_eval_frames: int,
    best_eval_winrate: float,
    counters: Mapping[str, int],
    metadata: Mapping[str, Any],
) -> None:
    """原子写入完整蒸馏续训断点 `latest.pt`"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload = {
        "feat_abi_version": "feat4",
        "tier": tier,
        "model_config": asdict(student.config),
        **metadata,
        "global_step": int(global_step),
        "collected_frames": int(collected_frames),
        "trained_samples": int(trained_samples),
        "next_eval_frames": int(next_eval_frames),
        "best_eval_winrate": float(best_eval_winrate),
        "counters": {k: int(v) for k, v in counters.items()},
        "model": student.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_distill_checkpoint(
    path: Path,
    *,
    student: V4Model,
    optimizer: torch.optim.AdamW,
    card_ids_sha256: str,
) -> dict[str, Any]:
    """从完整蒸馏断点恢复学生参数、优化器动量与累计帧计数器

    Args:
        path: 待恢复的 `.pt` 断点文件。
        student: 已按目标档位构造的学生模型。
        optimizer: 已按相同参数分组构造的 `AdamW` 优化器。
        card_ids_sha256: 当前环境有序卡牌 ID 摘要。

    Returns:
        包含 `global_step`、`collected_frames`、`trained_samples`、`next_eval_frames`、
        `best_eval_winrate` 与 `counters` 的恢复状态字典。

    Raises:
        ValueError: ABI、卡表摘要或模型配置不匹配。
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("feat_abi_version") != "feat4" or ckpt.get("card_ids_sha256") != card_ids_sha256:
        raise ValueError("distill resume checkpoint ABI or card_ids_sha256 mismatch")
    saved_cfg = dict(ckpt.get("model_config", {}))
    if "buckets" in saved_cfg and isinstance(saved_cfg["buckets"], list):
        saved_cfg["buckets"] = tuple(saved_cfg["buckets"])
    if V4ModelConfig(**saved_cfg) != student.config:
        raise ValueError("distill resume checkpoint model_config mismatch")
    student.load_state_dict(ckpt["model"])
    fused = optimizer.defaults["fused"]
    param_groups = [
        dict(group, fused=fused, foreach=None if fused else group.get("foreach"))
        for group in ckpt["optimizer"]["param_groups"]
    ]
    optimizer.load_state_dict({**ckpt["optimizer"], "param_groups": param_groups})
    return {
        "global_step": int(ckpt.get("global_step", 0)),
        "collected_frames": int(ckpt.get("collected_frames", 0)),
        "trained_samples": int(ckpt.get("trained_samples", 0)),
        "next_eval_frames": int(ckpt.get("next_eval_frames", 0)),
        "best_eval_winrate": float(ckpt.get("best_eval_winrate", 0.0)),
        "parent_sha256": ckpt.get("parent_sha256"),
        "counters": {k: int(v) for k, v in ckpt.get("counters", {}).items()},
    }


@torch.no_grad()
def verify_warm_start_parity(
    pool: Any,
    student: V4Model,
    parent: V4Model,
    *,
    num_slots: int,
    limit: int,
    device: torch.device,
) -> tuple[int, int]:
    """V7 §4.5 热启动第 0 步自检：验证学生与父网在真实初始帧上 `v_pub_logit` 与 `log_pi` 逐位一致"""
    probe_slots = list(range(max(1, min(num_slots, 16))))
    batch = pool.observe_and_legal_batch(probe_slots, limit=limit)
    m_slots = batch["model_slots"].tolist()
    if not m_slots:
        return 0, 0
    obs = batch["observation"]
    seqs = batch["sequences"]
    frame_offs = batch["frame_offsets"]
    masks = batch["masks"]
    has_ex = int(frame_offs[-1]) > 0

    student.eval()
    parent.eval()
    w_stu = adapt_batch(obs, device=device, config=student.config)
    w_par = adapt_batch(obs, device=device, config=parent.config)
    enc_stu = student.encode(w_stu)
    enc_par = parent.encode(w_par)
    v_diff = float((enc_stu.v_pub_logit.float() - enc_par.v_pub_logit.float()).abs().max().item())
    if v_diff != 0.0:
        raise ValueError(f"warm-start step-0 parity failed on v_pub_logit: max_abs_diff={v_diff}")
    if has_ex:
        lp_stu = student.decoder.score_log_probs(
            enc_stu, seqs, frame_offs, masks, **_batch_transition_kwargs(student, batch)
        )
        lp_par = parent.decoder.score_log_probs(
            enc_par, seqs, frame_offs, masks, **_batch_transition_kwargs(parent, batch)
        )
        lp_diff = float((lp_stu.float() - lp_par.float()).abs().max().item())
        if lp_diff != 0.0:
            raise ValueError(f"warm-start step-0 parity failed on log_pi: max_abs_diff={lp_diff}")
    return len(m_slots), int(frame_offs[-1])


def _peek_any_transition_dim(args: argparse.Namespace) -> bool:
    """在创建环境池前探测教师/热启/续训权重是否任一启用了 `trans28.v1`"""
    if args.enable_transition:
        return True
    paths: list[Path] = []
    if args.teacher_registry is not None:
        raw = json.loads(args.teacher_registry.read_text(encoding="utf-8"))
        base_entry = raw.get("base") or {}
        if base_entry.get("path"):
            p = Path(str(base_entry["path"]))
            paths.append(p if p.is_absolute() else (args.teacher_registry.parent / p).resolve())
        for entry in (raw.get("teachers") or {}).values():
            if isinstance(entry, dict) and entry.get("path"):
                p = Path(str(entry["path"]))
                paths.append(p if p.is_absolute() else (args.teacher_registry.parent / p).resolve())
    if args.base_teacher is not None:
        paths.append(args.base_teacher)
    for spec in args.specialist or ():
        if "=" in spec:
            rhs = spec.split("=", 1)[1]
            raw_path = rhs.rsplit("@", 1)[0] if "@" in rhs else rhs
            paths.append(Path(raw_path.strip()))
    if args.init_student is not None:
        paths.append(args.init_student)
    for p in paths:
        if p.is_file() and read_v4_config_from_safetensors(p).transition_dim > 0:
            return True
    if args.resume is not None and args.resume.is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if int((ckpt.get("model_config") or {}).get("transition_dim", 0)) > 0:
            return True
    return False


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 V6 多教师精确路由蒸馏训练参数"""
    cli = argparse.ArgumentParser(description="V6 Stage C 多教师精确路由在线蒸馏（tiny / s2）")
    cli.add_argument("--out-dir", type=Path, required=True, help="断点、快照与指标日志输出目录")
    cli.add_argument("--pack", type=Path, required=True, help="V136 .tcgpak 路径")
    cli.add_argument(
        "--decks", type=Path, default=ROOT / "tcg_database/games/riftbound/decks/tournament", help="赛事构筑目录"
    )
    cli.add_argument("--embeddings", type=Path, help="BGE-M3 外置卡文 .safetensors 路径")
    cli.add_argument(
        "--base-teacher",
        type=Path,
        default=None,
        help="通用母本 .inference.safetensors（与 --teacher-registry 二选一）",
    )
    cli.add_argument("--expected-base-sha256", help="可选的母本期望 SHA-256 强校验值")
    cli.add_argument(
        "--specialist",
        action="append",
        help="专精教师映射 <deck_id>=<path>[@<sha256>]（支持重复传入，严禁按传奇模糊匹配）",
    )
    cli.add_argument(
        "--teacher-registry",
        type=Path,
        default=None,
        help="V7 §9.4 教师注册表 JSON 路径（schema=v7-teachers/1，与 --base-teacher/--specialist 互斥）",
    )
    cli.add_argument("--tier", choices=("tiny", "s2", "base"), default="tiny", help="学生模型容量档位（默认 tiny）")
    cli.add_argument("--enable-transition", action="store_true", help="为学生启用 trans28.v1 decoder.reranker")
    cli.add_argument(
        "--value-head-residual-dim",
        type=int,
        default=0,
        help="学生公开价值头隐藏残差维度（0 表示继承 --init-student/--resume 配置或关闭，>0 显式指定如 128）",
    )
    cli.add_argument("--init-student", type=Path, help="可选的学生初始推理权重 .safetensors（支持 V7 热启动自检）")
    cli.add_argument("--resume", type=Path, help="从已有蒸馏 latest.pt 断点冷启动续训")
    cli.add_argument("--card-id-dropout", type=float, default=0.1, help="学生训练期卡牌 ID 嵌入丢弃率")
    cli.add_argument(
        "--deck-weight",
        action="append",
        help="专精座位抽样权重（默认 3.0；可传标量如 5.0 或键值覆盖如 30=5.0）",
    )
    cli.add_argument("--max-specialist-share", type=float, default=0.30, help="总专精座位抽样占比封顶（默认 0.30）")
    cli.add_argument("--d1-frames", type=int, default=8_000_000, help="D1 教师热启动全局帧预算（规格 5M-10M）")
    cli.add_argument("--total-frames", type=int, default=25_000_000, help="D1+D2 全局蒸馏总帧预算（规格 20M-30M）")
    cli.add_argument("--dagger-beta-start", type=float, default=0.5, help="D2 起点学生执子概率 beta_start")
    cli.add_argument("--dagger-beta-end", type=float, default=1.0, help="D2 稳态学生执子概率 beta_end")
    cli.add_argument("--dagger-beta-ramp-frames", type=int, default=5_000_000, help="D2 beta 线性爬坡帧数")
    cli.add_argument("--alpha-general", type=float, default=0.5, help="双方均非专精时的教师软价值混合权重")
    cli.add_argument("--num-envs", type=int, default=128, help="每卡并发环境槽位数")
    cli.add_argument("--unroll-steps", type=int, default=8, help="每轮采集推进步数")
    cli.add_argument("--batch-size", type=int, default=128, help="每卡单次梯度更新帧批大小")
    cli.add_argument("--max-replay", type=int, default=2, help="每帧在线 FIFO 缓冲最大梯度复用次数（规格最多 2 次）")
    cli.add_argument("--buffer-capacity", type=int, default=32768, help="每卡在线 FIFO 缓冲最大帧容量")
    cli.add_argument("--min-buffer-frames", type=int, default=512, help="启动学生更新前的最低每卡缓冲帧数")
    cli.add_argument("--max-updates-per-collect", type=int, default=16, help="单轮采集后最多连续执行的学生更新步数")
    cli.add_argument("--lr", type=float, default=3e-4, help="AdamW 峰值学习率（规格 3e-4）")
    cli.add_argument("--min-lr", type=float, default=3e-5, help="Cosine 退火终点学习率（规格 3e-5）")
    cli.add_argument("--warmup-frac", type=float, default=0.02, help="线性预热比例（规格 2%%）")
    cli.add_argument("--weight-decay", type=float, default=1e-4, help="主干 AdamW 权重衰减（规格 1e-4）")
    cli.add_argument("--value-weight", type=float, default=0.25, help="公开价值 BCE 权重 lambda_v（规格 0.25）")
    cli.add_argument("--value-lr-scale", type=float, default=0.25, help="价值头学习率缩放倍率（规格 0.25）")
    cli.add_argument(
        "--value-residual-lr-scale",
        type=float,
        default=1.5,
        help="公开价值头残差分支（encoder.value_head.residual.*）学习率缩放倍率（默认 1.5）",
    )
    cli.add_argument("--value-weight-decay", type=float, default=1e-2, help="价值头独立权重衰减（规格 1e-2）")
    cli.add_argument("--z-loss-weight", type=float, default=1e-4, help="配分函数平方正则权重（规格 1e-4）")
    cli.add_argument(
        "--delta-l2-weight",
        type=float,
        default=1e-4,
        help="trans28.v1 重排增量 L2 正则权重（V7 §9.5 默认 1e-4）",
    )
    cli.add_argument("--max-wall-seconds", type=float, default=0.0, help="可选的墙钟时间上限（秒，0 表示不限）")
    cli.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪上限（规格 1.0）")
    cli.add_argument("--temperature", type=float, default=1.0, help="采样动作温度")
    cli.add_argument("--epsilon-chain", type=float, default=0.03, help="链窗口响应探索率（规格 3%%）")
    cli.add_argument(
        "--proposal-mode",
        choices=("uniform", "hierarchical", "response"),
        default="response",
        help="链窗口探索提案模式（默认 response）",
    )
    add_rule_arguments(cli, search=False)
    cli.add_argument("--eval-every-frames", type=int, default=5_000_000, help="D2 抽测对 50k 的全局帧间隔（0 关闭）")
    cli.add_argument("--eval-pairs", type=int, default=216, help="每次 D2 快速抽测的同发牌换席簇数（216 簇 = 432 局）")
    cli.add_argument("--eval-envs", type=int, default=72, help="抽测每卡并发槽位数")
    cli.add_argument(
        "--early-stop-winrate",
        type=float,
        default=0.45,
        help="冷启动 D2 抽测对母本早停胜率阈值（默认 0.45；<= 0 全局关闭早停）",
    )
    cli.add_argument(
        "--warm-early-stop-winrate",
        type=float,
        default=0.495,
        help="热启动（--init-student）D2 抽测早停全局胜率下限（默认 0.495；<= 0 关闭热启动早停）",
    )
    cli.add_argument(
        "--warm-early-stop-spec-acc",
        type=float,
        default=0.92,
        help="热启动（--init-student）D2 早停所需的专精教师 Top-1 拟合率下限（默认 0.92）",
    )
    cli.add_argument("--snapshot-every-steps", type=int, default=1000, help="导出学生推理快照的更新步间隔")
    cli.add_argument("--checkpoint-every-steps", type=int, default=1000, help="保存完整续训断点的更新步间隔")
    cli.add_argument("--log-interval", type=int, default=20, help="按 base/specialist 分组打印日志的更新步间隔")
    cli.add_argument("--limit", type=int, default=4096, help="单帧完整动作枚举上限")
    cli.add_argument("--beam-width", type=int, default=16, help="罕见非枚举帧推进环境使用的束宽")
    cli.add_argument("--max-game-steps", type=int, default=1024, help="单局最大决策步上限")
    cli.add_argument("--max-forced", type=int, default=64, help="连续强制单步折叠上限")
    cli.add_argument("--bf16", action="store_true", help="开启 CUDA BF16 混合精度")
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_argument("--seed", type=int, default=20261216)
    args = cli.parse_args(argv)

    if args.teacher_registry is not None and (args.base_teacher is not None or args.specialist):
        cli.error("--teacher-registry cannot be combined with --base-teacher or --specialist")
    if args.teacher_registry is None and args.base_teacher is None:
        cli.error("either --base-teacher or --teacher-registry is required")
    if args.delta_l2_weight < 0.0 or args.max_wall_seconds < 0.0:
        cli.error("delta-l2-weight and max-wall-seconds must be nonnegative")
    if args.total_frames < 1 or args.d1_frames < 0:
        cli.error("total-frames must be positive and d1-frames must be nonnegative")
    if (
        min(
            args.num_envs,
            args.unroll_steps,
            args.batch_size,
            args.max_replay,
            args.buffer_capacity,
            args.min_buffer_frames,
            args.max_updates_per_collect,
            args.snapshot_every_steps,
            args.checkpoint_every_steps,
            args.log_interval,
            args.limit,
            args.beam_width,
            args.max_game_steps,
            args.max_forced,
        )
        < 1
    ):
        cli.error("environment, batch, buffer and interval arguments must be positive")
    if args.max_replay > 2:
        cli.error("max-replay cannot exceed 2 per V6 Stage C specification")
    if args.min_buffer_frames < args.batch_size or args.buffer_capacity < args.min_buffer_frames:
        cli.error("require batch_size <= min_buffer_frames <= buffer_capacity")
    if not (0.0 <= args.dagger_beta_start <= 1.0 and 0.0 <= args.dagger_beta_end <= 1.0):
        cli.error("dagger beta must lie in [0, 1]")
    if not 0.0 <= args.alpha_general <= 1.0:
        cli.error("alpha-general must lie in [0, 1]")
    if not 0.0 < args.max_specialist_share <= 1.0:
        cli.error("max-specialist-share must lie in (0, 1]")
    if args.lr <= 0.0 or args.min_lr <= 0.0 or args.min_lr > args.lr:
        cli.error("require 0 < min-lr <= lr")
    if args.value_head_residual_dim < 0:
        cli.error("value-head-residual-dim must be nonnegative")
    if args.value_lr_scale <= 0.0 or args.value_residual_lr_scale <= 0.0:
        cli.error("value-lr-scale and value-residual-lr-scale must be positive")
    if not 0.0 <= args.warm_early_stop_spec_acc <= 1.0:
        cli.error("warm-early-stop-spec-acc must lie in [0, 1]")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """执行 V6 多教师精确路由在线蒸馏主循环"""
    args = parse_args(argv)
    rank, _local_rank, world_size, device = init_distributed(args.device)
    try:
        use_bf16 = bool(args.bf16 and device.type == "cuda")
        torch.manual_seed(args.seed + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + rank)
            torch.set_float32_matmul_precision("high")
        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        ext = bridge(training=False)
        rules = Feat4Rules.from_args(args)
        pool_kwargs = rules.pool_kwargs()
        if _peek_any_transition_dim(args):
            pool_kwargs["enable_transition"] = True
        pool = ext.Feat4EnvPool(
            str(args.pack),
            str(args.decks),
            args.num_envs,
            known_to_viewer=True,
            **pool_kwargs,
        )
        rules.check_pool(pool)
        card_ids = list(pool.card_ids)
        deck_ids = list(pool.deck_ids)
        table = load_aligned_card_features(
            card_ids,
            args.embeddings,
            struct_features=pool.card_struct_features(),
            fallback_emb_dim=1024,
        )
        pack_sha256 = sha256_file(args.pack)
        card_ids_sha256 = compute_card_ids_sha256(card_ids)
        embedding_sha256 = (
            table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
        )
        metadata = {"card_ids_sha256": card_ids_sha256, "embedding_sha256": embedding_sha256}

        expected_feature_sets: dict[int, list[str] | None] = {}
        if args.teacher_registry is not None:
            base_teacher_path, expected_base_sha, specialist_specs, expected_feature_sets = parse_teacher_registry(
                args.teacher_registry, deck_ids
            )
        else:
            assert args.base_teacher is not None
            base_teacher_path = args.base_teacher
            expected_base_sha = args.expected_base_sha256
            specialist_specs = parse_specialist_specs(args.specialist, deck_ids)

        router = TeacherRouter.from_safetensors(
            base_teacher_path,
            specialist_specs,
            table,
            card_ids_sha256=card_ids_sha256,
            embedding_sha256=embedding_sha256,
            device=device,
            expected_base_sha256=expected_base_sha,
        )
        for route_k, exp_fs in expected_feature_sets.items():
            if exp_fs is not None:
                actual_fs = router.get_teacher(route_k).config.feature_set
                if actual_fs != exp_fs:
                    raise ValueError(
                        f"teacher registry feature_set mismatch for route {route_k}: expected {exp_fs}, got {actual_fs}"
                    )
        if router.base_teacher.config.use_deck_summary:
            raise ValueError("distillation requires standard public feat4 teachers (use_deck_summary=False)")

        deck_probs = build_distill_deck_weights(
            deck_ids,
            list(router.specialists.keys()),
            args.deck_weight,
            default_specialist_weight=3.0,
            max_specialist_share=args.max_specialist_share,
        )

        init_cfg = read_v4_config_from_safetensors(args.init_student) if args.init_student is not None else None
        resume_trans_dim = 0
        resume_val_res_dim = 0
        if args.resume is not None and args.resume.is_file():
            resume_ckpt_hdr = torch.load(args.resume, map_location="cpu", weights_only=False)
            resume_model_cfg = resume_ckpt_hdr.get("model_config") or {}
            resume_trans_dim = int(resume_model_cfg.get("transition_dim", 0))
            resume_val_res_dim = int(resume_model_cfg.get("value_head_residual_dim", 0))
            del resume_ckpt_hdr
        student_transition_dim = (
            28
            if (
                args.enable_transition or (init_cfg is not None and init_cfg.transition_dim > 0) or resume_trans_dim > 0
            )
            else 0
        )
        student_val_res_dim = resolve_student_value_head_residual_dim(
            args.value_head_residual_dim,
            init_cfg=init_cfg,
            resume_dim=resume_val_res_dim,
        )
        student_cfg = replace(
            build_student_config(args.tier, card_id_dropout=args.card_id_dropout),
            use_deck_summary=False,
            own_deck_only=False,
            transition_dim=student_transition_dim,
            value_head_residual_dim=student_val_res_dim,
        )
        student = V4Model(student_cfg, table).to(device)
        parent_sha256: str | None = None
        warm_start_parent: V4Model | None = None
        if args.init_student is not None and args.resume is None:
            assert init_cfg is not None
            parent_sha256 = sha256_file(args.init_student)
            target_for_warm = replace(student_cfg, card_id_dropout=init_cfg.card_id_dropout)
            warm_loaded = warm_start_with_new_modules(args.init_student, target_for_warm, table)
            student.load_state_dict(warm_loaded.state_dict())
            del warm_loaded
            warm_start_parent = build_v4_model_from_safetensors(
                args.init_student,
                table,
                card_ids_sha256=card_ids_sha256,
                embedding_sha256=embedding_sha256,
                device=device,
            )

        optimizer = build_distill_optimizer(
            student,
            lr=args.lr,
            weight_decay=args.weight_decay,
            value_lr_scale=args.value_lr_scale,
            value_weight_decay=args.value_weight_decay,
            value_residual_lr_scale=args.value_residual_lr_scale,
            device=device,
        )

        global_step = 0
        collected_frames = 0
        trained_samples = 0
        next_eval_frames = (
            max(args.d1_frames + args.eval_every_frames, args.eval_every_frames) if args.eval_every_frames > 0 else 0
        )
        best_eval_winrate = 0.0
        counters = {
            "completed_games": 0,
            "error_games": 0,
            "cap_games": 0,
            "labeled_frames": 0,
            "buffered_frames": 0,
            "beam_skipped": 0,
            "forced_steps": 0,
        }

        if args.resume is not None:
            restored = load_distill_checkpoint(
                args.resume,
                student=student,
                optimizer=optimizer,
                card_ids_sha256=card_ids_sha256,
            )
            global_step = restored["global_step"]
            collected_frames = restored["collected_frames"]
            trained_samples = restored["trained_samples"]
            if restored["next_eval_frames"] > 0:
                next_eval_frames = restored["next_eval_frames"]
            best_eval_winrate = restored["best_eval_winrate"]
            if restored.get("parent_sha256") is not None:
                parent_sha256 = str(restored["parent_sha256"])
            counters.update(restored["counters"])

        broadcast_modules(student)

        est_total_steps = max(
            1,
            int(math.ceil((args.total_frames * args.max_replay) / float(args.batch_size * world_size))),
        )
        min_lr_ratio = args.min_lr / args.lr

        spec_share = sum(deck_probs[i] for i in router.specialists)
        student_params = sum(p.numel() for p in student.parameters())
        if rank == 0:
            spec_desc = (
                ", ".join(
                    f"{idx}:{deck_ids[idx]}@{router.specialist_sha256[idx][:12]}(p={deck_probs[idx] * 100:.2f}%)"
                    for idx in sorted(router.specialists)
                )
                or "none"
            )
            print(
                f"[V6-Distill] student={args.tier}({student_params:,}, fs={student.config.feature_set}) "
                f"world_size={world_size} bf16={use_bf16} "
                f"base_teacher={base_teacher_path.name}@{router.base_sha256[:12]} "
                f"specialists=[{spec_desc}] spec_seat_share={spec_share * 100:.2f}% "
                f"d1_frames={args.d1_frames:,} total_frames={args.total_frames:,} est_steps={est_total_steps:,} "
                f"replay<={args.max_replay} alpha_general={args.alpha_general} spec_alpha=0.0",
                flush=True,
            )

        rng = random.Random(args.seed + rank * 100_003 + global_step)
        torch_rng = torch.Generator(device="cpu").manual_seed(args.seed + rank * 100_003 + global_step)
        next_game_id = [rank * 100_000_000_000 + global_step * 10_000]
        buffer = OnlineDistillBuffer(args.buffer_capacity, max_replay=args.max_replay)

        episodes = [_DistillEpisode() for _ in range(args.num_envs)]
        e0, d0_cnt = _reset_distill_slots(
            pool,
            list(range(args.num_envs)),
            episodes,
            deck_probs=deck_probs,
            router=router,
            rng=rng,
            next_game_id=next_game_id,
            max_forced=args.max_forced,
        )
        if e0 or d0_cnt:
            init_vec = torch.tensor([d0_cnt, e0], dtype=torch.int64, device=device)
            if world_size > 1:
                dist.all_reduce(init_vec, op=dist.ReduceOp.SUM)
            counters["completed_games"] += int(init_vec[0].item())
            counters["error_games"] += int(init_vec[1].item())

        if warm_start_parent is not None:
            p_frames, p_paths = verify_warm_start_parity(
                pool,
                student,
                warm_start_parent,
                num_slots=args.num_envs,
                limit=args.limit,
                device=device,
            )
            del warm_start_parent
            if rank == 0:
                print(
                    f"[V7-Distill Parity] warm_start_zero_err=True "
                    f"(frames={p_frames}, paths={p_paths}, parent_sha256={parent_sha256[:12]})",
                    flush=True,
                )

        metrics_path = args.out_dir / "metrics.jsonl"
        evals_path = args.out_dir / "evals.jsonl"
        latest_ckpt = args.out_dir / "latest.pt"
        latest_inf = args.out_dir / "tiny_route.inference.safetensors"
        best_inf = args.out_dir / "tiny_route_best.inference.safetensors"
        save_meta = {**metadata, **({"parent_sha256": parent_sha256} if parent_sha256 is not None else {})}

        ckpt_extra_meta = {
            **save_meta,
            "pack_sha256": pack_sha256,
            "base_teacher_sha256": router.base_sha256,
            "specialist_sha256": {str(k): v for k, v in sorted(router.specialist_sha256.items())},
            "action_rules": rules.metadata(),
        }

        t_start = time.perf_counter()
        t_window = t_start
        window_trained = 0
        group_accum = np.zeros(8, dtype=np.float64)
        eval_spec_accum = np.zeros(2, dtype=np.float64)
        last_spec_top1_acc: float | None = None
        is_warm_start = (args.init_student is not None) or (parent_sha256 is not None)
        early_stopped = False
        last_eval: dict[str, Any] | None = None

        while collected_frames < args.total_frames and not early_stopped:
            beta = compute_dagger_beta(
                collected_frames,
                d1_frames=args.d1_frames,
                beta_start=args.dagger_beta_start,
                beta_end=args.dagger_beta_end,
                beta_ramp_frames=args.dagger_beta_ramp_frames,
            )
            phase = "D1_teacher" if collected_frames < args.d1_frames else "D2_dagger"

            c_stats = _collect_distill_unroll(
                pool,
                episodes,
                student=student,
                router=router,
                buffer=buffer,
                deck_probs=deck_probs,
                unroll_steps=args.unroll_steps,
                beta=beta,
                alpha_general=args.alpha_general,
                temperature=args.temperature,
                epsilon_chain=args.epsilon_chain,
                proposal_mode=args.proposal_mode,
                limit=args.limit,
                beam_width=args.beam_width,
                max_game_steps=args.max_game_steps,
                max_forced=args.max_forced,
                device=device,
                use_bf16=use_bf16,
                rng=rng,
                torch_rng=torch_rng,
                next_game_id=next_game_id,
            )

            stat_keys = (
                "env_frames",
                "labeled_frames",
                "buffered_frames",
                "beam_skipped",
                "forced_steps",
                "completed_games",
                "error_games",
                "cap_games",
            )
            c_vec = torch.tensor(
                [c_stats[k] for k in stat_keys] + [len(buffer)],
                dtype=torch.int64,
                device=device,
            )
            if world_size > 1:
                sum_part = c_vec[:-1].clone()
                min_buf = c_vec[-1:].clone()
                dist.all_reduce(sum_part, op=dist.ReduceOp.SUM)
                dist.all_reduce(min_buf, op=dist.ReduceOp.MIN)
            else:
                sum_part = c_vec[:-1]
                min_buf = c_vec[-1:]

            collected_frames += int(sum_part[0].item())
            for idx, key in enumerate(stat_keys[1:], start=1):
                counters[key] += int(sum_part[idx].item())
            if counters["error_games"] > 0:
                raise RuntimeError(f"aborting distillation due to error_games={counters['error_games']} > 0")

            min_avail = int(min_buf[0].item())
            if min_avail < args.min_buffer_frames:
                continue

            updates_possible = min(
                args.max_updates_per_collect,
                max(1, (min_avail - args.min_buffer_frames) // args.batch_size + 1),
            )

            student.train()
            for _ in range(updates_possible):
                lr = cosine_lr(
                    min(global_step, est_total_steps - 1),
                    est_total_steps,
                    args.lr,
                    args.warmup_frac,
                    min_lr_ratio,
                )
                for grp in optimizer.param_groups:
                    grp["lr"] = lr * float(grp.get("lr_scale", 1.0))

                batch_items = buffer.sample_batch(args.batch_size, rng)
                optimizer.zero_grad(set_to_none=True)
                loss_t, loss_metrics, grp_sums = run_student_distill_step(
                    student,
                    batch_items,
                    device=device,
                    use_bf16=use_bf16,
                    value_weight=args.value_weight,
                    z_weight=args.z_loss_weight,
                    delta_l2_weight=args.delta_l2_weight if student.config.transition_dim else 0.0,
                )
                loss_t.backward()
                sync_distributed_grads(student.parameters())
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip, error_if_nonfinite=True)
                )
                optimizer.step()

                global_step += 1
                step_samples = args.batch_size * world_size
                trained_samples += step_samples
                window_trained += step_samples
                group_accum += np.array(
                    [
                        grp_sums["base_n"],
                        grp_sums["base_ce_sum"],
                        grp_sums["base_top1_sum"],
                        grp_sums["base_brier_sum"],
                        grp_sums["spec_n"],
                        grp_sums["spec_ce_sum"],
                        grp_sums["spec_top1_sum"],
                        grp_sums["spec_brier_sum"],
                    ],
                    dtype=np.float64,
                )
                eval_spec_accum += np.array(
                    [grp_sums["spec_n"], grp_sums["spec_top1_sum"]],
                    dtype=np.float64,
                )

                if global_step % args.log_interval == 0:
                    g_tensor = torch.as_tensor(group_accum, dtype=torch.float64, device=device)
                    if world_size > 1:
                        dist.all_reduce(g_tensor, op=dist.ReduceOp.SUM)
                    g_vals = g_tensor.cpu().tolist()
                    group_accum.fill(0.0)

                    now = time.perf_counter()
                    sps = window_trained / max(now - t_window, 1e-6)
                    t_window = now
                    window_trained = 0

                    base_n = g_vals[0]
                    spec_n = g_vals[4]
                    base_ce = g_vals[1] / max(base_n, 1.0)
                    base_top1 = g_vals[2] / max(base_n, 1.0)
                    base_brier = g_vals[3] / max(base_n, 1.0)
                    spec_ce = g_vals[5] / max(spec_n, 1.0) if spec_n > 0 else None
                    spec_top1 = g_vals[6] / max(spec_n, 1.0) if spec_n > 0 else None
                    spec_brier = g_vals[7] / max(spec_n, 1.0) if spec_n > 0 else None

                    if rank == 0:
                        peak_vram = (
                            torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                        )
                        row = {
                            "step": global_step,
                            "phase": phase,
                            "beta": round(beta, 4),
                            "collected_frames": collected_frames,
                            "trained_samples": trained_samples,
                            "completed_games": counters["completed_games"],
                            "error_games": counters["error_games"],
                            "cap_games": counters["cap_games"],
                            "beam_skipped": counters["beam_skipped"],
                            "buffer_len_rank0": len(buffer),
                            "lr": lr,
                            "grad_norm": round(grad_norm, 5),
                            "samples_per_sec": round(sps, 1),
                            "peak_vram_gb": round(peak_vram, 2),
                            "base_frames": int(base_n),
                            "base_soft_ce": round(base_ce, 5),
                            "base_top1_acc": round(base_top1, 4),
                            "base_v_brier": round(base_brier, 5),
                            "specialist_frames": int(spec_n),
                            "specialist_soft_ce": round(spec_ce, 5) if spec_ce is not None else None,
                            "specialist_top1_acc": round(spec_top1, 4) if spec_top1 is not None else None,
                            "specialist_v_brier": round(spec_brier, 5) if spec_brier is not None else None,
                            **{k: round(v, 5) for k, v in loss_metrics.items()},
                        }
                        with metrics_path.open("a", encoding="utf-8") as mf:
                            mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                        spec_str = (
                            f"spec(n={int(spec_n)},ce={spec_ce:.4f},top1={spec_top1:.3f},brier={spec_brier:.4f})"
                            if spec_ce is not None and spec_top1 is not None and spec_brier is not None
                            else "spec(n=0)"
                        )
                        delta_str = (
                            f" d_l2={row['delta_l2']:.4f} |d|={row['delta_abs_mean']:.3f}" if "delta_l2" in row else ""
                        )
                        print(
                            f"[V6-Distill {phase} step={global_step} frames={collected_frames:,}/{args.total_frames:,} "
                            f"beta={beta:.2f}] sps={sps:.0f} games={counters['completed_games']} "
                            f"base(n={int(base_n)},ce={base_ce:.4f},top1={base_top1:.3f},brier={base_brier:.4f}) "
                            f"{spec_str} z={row['z_loss']:.3f}{delta_str} lr={lr:.2e} vram={peak_vram:.2f}G",
                            flush=True,
                        )

                if global_step % args.snapshot_every_steps == 0:
                    snap_file = args.out_dir / "snapshots" / f"distill_s{global_step:06d}.inference.safetensors"
                    if rank == 0:
                        save_v4_inference_safetensors(snap_file, student, card_ids=card_ids, **save_meta)
                        save_v4_inference_safetensors(latest_inf, student, card_ids=card_ids, **save_meta)
                    if world_size > 1:
                        dist.barrier()

                if global_step % args.checkpoint_every_steps == 0:
                    if rank == 0:
                        save_distill_checkpoint(
                            latest_ckpt,
                            student=student,
                            optimizer=optimizer,
                            tier=args.tier,
                            global_step=global_step,
                            collected_frames=collected_frames,
                            trained_samples=trained_samples,
                            next_eval_frames=next_eval_frames,
                            best_eval_winrate=best_eval_winrate,
                            counters=counters,
                            metadata=ckpt_extra_meta,
                        )
                    if world_size > 1:
                        dist.barrier()

            # D2 阶段周期同发牌换席抽测对母本，按冷/热启动早停契约决定是否提前交接 RL。
            if (
                args.eval_every_frames > 0
                and collected_frames >= args.d1_frames
                and collected_frames >= next_eval_frames
            ):
                spec_eval_tensor = torch.as_tensor(eval_spec_accum, dtype=torch.float64, device=device)
                if world_size > 1:
                    dist.all_reduce(spec_eval_tensor, op=dist.ReduceOp.SUM)
                spec_eval_n, spec_eval_top1_sum = spec_eval_tensor.cpu().tolist()
                eval_spec_accum.fill(0.0)
                if spec_eval_n > 0:
                    last_spec_top1_acc = float(spec_eval_top1_sum / spec_eval_n)

                eval_row = evaluate_student_vs_base(
                    ext,
                    pack=args.pack,
                    decks=args.decks,
                    rules=rules,
                    student=student,
                    base_teacher=router.base_teacher,
                    specialist_indices=list(router.specialists.keys()),
                    num_pairs=args.eval_pairs,
                    num_envs=args.eval_envs,
                    limit=args.limit,
                    max_steps=args.max_game_steps * 2,
                    seed=args.seed + 50_000_000 + next_eval_frames,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    use_bf16=use_bf16,
                )
                eval_row.update(
                    step=global_step,
                    collected_frames=collected_frames,
                    beta=round(beta, 4),
                    eval_specialist_top1_acc=(round(last_spec_top1_acc, 4) if last_spec_top1_acc is not None else None),
                )
                last_eval = eval_row
                while next_eval_frames <= collected_frames:
                    next_eval_frames += args.eval_every_frames

                wr = float(eval_row["eval_winrate"])
                if rank == 0:
                    mile_snap = args.out_dir / "snapshots" / f"distill_f{collected_frames:09d}.inference.safetensors"
                    save_v4_inference_safetensors(mile_snap, student, card_ids=card_ids, **save_meta)
                    save_v4_inference_safetensors(latest_inf, student, card_ids=card_ids, **save_meta)
                    if wr >= best_eval_winrate:
                        best_eval_winrate = wr
                        save_v4_inference_safetensors(best_inf, student, card_ids=card_ids, **save_meta)
                    save_distill_checkpoint(
                        latest_ckpt,
                        student=student,
                        optimizer=optimizer,
                        tier=args.tier,
                        global_step=global_step,
                        collected_frames=collected_frames,
                        trained_samples=trained_samples,
                        next_eval_frames=next_eval_frames,
                        best_eval_winrate=best_eval_winrate,
                        counters=counters,
                        metadata=ckpt_extra_meta,
                    )
                    with evals_path.open("a", encoding="utf-8") as ef:
                        ef.write(json.dumps(eval_row, ensure_ascii=False) + "\n")
                    spec_top1_str = f"{last_spec_top1_acc:.3f}" if last_spec_top1_acc is not None else "None"
                    print(
                        f"[V6-Distill Eval frames={collected_frames:,}] vs_base={wr * 100:.2f}% "
                        f"({eval_row['eval_wins']}/{eval_row['eval_games']}, "
                        f"non_spec={eval_row['eval_non_specialist_winrate']}, "
                        f"spec={eval_row['eval_specialist_winrate']}, "
                        f"spec_top1={spec_top1_str}, "
                        f"err={eval_row['eval_error_games']}, cap={eval_row['eval_cap_games']})",
                        flush=True,
                    )
                else:
                    best_eval_winrate = max(best_eval_winrate, wr)

                if eval_row["eval_error_games"] > 0:
                    raise RuntimeError(f"eval_error_games={eval_row['eval_error_games']} > 0")
                stop_now, stop_reason = should_early_stop(
                    is_warm_start=is_warm_start,
                    eval_winrate=wr,
                    early_stop_winrate=args.early_stop_winrate,
                    warm_early_stop_winrate=args.warm_early_stop_winrate,
                    warm_early_stop_spec_acc=args.warm_early_stop_spec_acc,
                    specialist_top1_acc=last_spec_top1_acc,
                    has_specialists=bool(router.specialists),
                )
                if stop_now:
                    early_stopped = True
                    if rank == 0:
                        print(
                            f"[V6-Distill EarlyStop] {stop_reason} at {collected_frames:,} frames; handing off to RL.",
                            flush=True,
                        )
                if world_size > 1:
                    dist.barrier()

            if args.max_wall_seconds > 0.0 and not early_stopped:
                hit_wall = torch.tensor(
                    [1 if (time.perf_counter() - t_start) >= args.max_wall_seconds else 0],
                    dtype=torch.int64,
                    device=device,
                )
                if world_size > 1:
                    dist.all_reduce(hit_wall, op=dist.ReduceOp.MAX)
                if int(hit_wall[0].item()) > 0:
                    if rank == 0:
                        print(
                            f"[V6-Distill WallStop] reached max_wall_seconds={args.max_wall_seconds:.1f}s "
                            f"at step={global_step}, frames={collected_frames:,}.",
                            flush=True,
                        )
                    break

        if rank == 0:
            elapsed = time.perf_counter() - t_start
            save_v4_inference_safetensors(latest_inf, student, card_ids=card_ids, **save_meta)
            if not best_inf.is_file():
                save_v4_inference_safetensors(best_inf, student, card_ids=card_ids, **save_meta)
            save_distill_checkpoint(
                latest_ckpt,
                student=student,
                optimizer=optimizer,
                tier=args.tier,
                global_step=global_step,
                collected_frames=collected_frames,
                trained_samples=trained_samples,
                next_eval_frames=next_eval_frames,
                best_eval_winrate=best_eval_winrate,
                counters=counters,
                metadata=ckpt_extra_meta,
            )
            summary = {
                "feat_abi_version": "feat4",
                "tier": args.tier,
                "student_parameters": student_params,
                "world_size": world_size,
                "bf16": use_bf16,
                "global_step": global_step,
                "collected_frames": collected_frames,
                "trained_samples": trained_samples,
                "early_stopped": early_stopped,
                "best_eval_winrate": best_eval_winrate,
                "last_eval": last_eval,
                "elapsed_seconds": round(elapsed, 2),
                "latest_checkpoint": str(latest_ckpt),
                "inference_weights": str(latest_inf),
                "best_inference_weights": str(best_inf),
                "counters": counters,
                **ckpt_extra_meta,
            }
            (args.out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[V6-Distill Complete] step={global_step} frames={collected_frames:,} "
                f"early_stopped={early_stopped} elapsed={elapsed:.1f}s",
                flush=True,
            )
        if world_size > 1:
            dist.barrier()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
