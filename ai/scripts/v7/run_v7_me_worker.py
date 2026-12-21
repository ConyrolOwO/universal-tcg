"""V7 对手池 v2（P0）独立卡主网克星（ME）最佳响应训练进程

在独立 GPU 上持续对冻结的主网快照 `theta_main(g)` 训练真正的最佳响应克星（§2.2）：
1. 静止靶：每代开始冻结主网最新快照，整代 100% 只打该静止靶；第 1 代锁定初始母本（兼作 §1.4 独立 BR 探针）。
2. 最佳响应目标：关闭移动 R-NaD 弹簧，仅保留固定初始化锚点 `pi_init` 的弱 KL（`beta_anc = 0.01`，全代不同步），
   学习率取主网 3–5 倍，小熵正则在前 20% 步数线性衰减至 0。
3. 交替初始化：奇数代从当前靶初始化起步快，偶数代可从较老里程碑快照初始化增加风格多样性。
4. 按质量毕业：在最后 `1,024` 局滑动窗口内胜率 `>= 0.58` 且 Wilson 95% 下界 `> 0.50` 即提前毕业；
   达到单代预算上限时仅当 `LB95 > 0.50` 才入池，否则直接丢弃；每代均写入 `me_history.jsonl` 追踪主网可剥削度。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

import torch

_AI_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_V4 = _AI_ROOT / "scripts/v4"
for _p in (str(_AI_ROOT), str(_SCRIPTS_V4)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_v4_stage2_rnad as s2_mod  # noqa: E402

from tcg_ai.contracts import compute_card_ids_sha256  # noqa: E402
from tcg_ai.embeddings import load_aligned_card_features  # noqa: E402
from tcg_ai.training.league import wilson_lower_bound  # noqa: E402
from tcg_ai.v4 import PrivilegedCritic, V4Model  # noqa: E402
from tcg_ai.v4.checkpoint import (  # noqa: E402
    build_v4_model_from_safetensors,
    read_v4_config_from_safetensors,
    save_v4_inference_safetensors,
)
from tcg_ai.v4.rules import Feat4Rules, add_rule_arguments  # noqa: E402
from tcg_ai.v4.training import ChainDiagnostics  # noqa: E402
from tcg_ai.v4.training import v6_adapter as adapter  # noqa: E402
from tcg_ai.v4.training.runtime import ROOT, bridge  # noqa: E402
from tcg_ai.v4.training.stage2_runner import CompiledSnapshotCache, run_chunked_rnad_update  # noqa: E402

_SNAP_RE = re.compile(r"rnad_u(\d+)\.inference\.safetensors$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def find_latest_main_snapshot(watch_dir: Path | None, fallback: Path) -> tuple[Path, int]:
    """查找主网快照目录中步数最新的公开推理权重，缺省回退至初始母本

    Args:
        watch_dir: 主网 `snapshots/` 目录（可为 `None` 或尚无快照）。
        fallback: 初始目标权重路径。

    Returns:
        `(snapshot_path, update_step)` 二元组。
    """
    if watch_dir is not None and watch_dir.is_dir():
        best_u = -1
        best_path: Path | None = None
        for p in watch_dir.glob("rnad_u*.inference.safetensors"):
            m = _SNAP_RE.search(p.name)
            if m and p.is_file():
                u = int(m.group(1))
                if u > best_u:
                    best_u = u
                    best_path = p
        if best_path is not None:
            return best_path, best_u
    return fallback, 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析独立 GPU 主网克星（ME）训练参数"""
    cli = argparse.ArgumentParser(description="V7 对手池 v2 独立卡主网克星（ME）最佳响应训练器")
    cli.add_argument("--out-dir", type=Path, required=True, help="克星工作与历史日志目录")
    cli.add_argument("--graduates-dir", type=Path, required=True, help="主网监听的毕业克星共享目录")
    cli.add_argument("--initial-target", type=Path, required=True, help="第 1 代静止靶（初始最强母本 safetensors）")
    cli.add_argument("--initial-critic-ckpt", type=Path, default=None, help="可选的母本完整 .pt，供第 1 代继承 Critic")
    cli.add_argument(
        "--target-watch-dir", type=Path, default=None, help="主网 snapshots/ 目录（第 2 代起自动取最新靶）"
    )
    cli.add_argument(
        "--alt-init-milestone",
        action="append",
        type=Path,
        default=None,
        help="可选的较老里程碑权重列表，偶数代循环从中初始化以增强风格多样性",
    )
    cli.add_argument("--pack", type=Path, required=True, help="冻结卡包 .tcgpak")
    cli.add_argument(
        "--decks", type=Path, default=ROOT / "tcg_database/games/riftbound/decks/tournament", help="构筑目录"
    )
    cli.add_argument("--embeddings", type=Path, default=None, help="BGE-M3 外置卡文 .safetensors")
    add_rule_arguments(cli, search=False)
    cli.add_argument("--num-envs", type=int, default=512)
    cli.add_argument("--unroll-steps", type=int, default=16)
    cli.add_argument("--learner-chunk-steps", type=int, default=1)
    cli.add_argument("--keep-k-chunks", type=int, default=1)
    cli.add_argument("--grad-accum-steps", type=int, default=1, help="梯度累积微批数（放大有效学习帧批大小并降噪）")
    cli.add_argument(
        "--forced-deck",
        action="append",
        type=str,
        default=None,
        help="可选构筑克星（DE）锁定构筑清单；配置后按代轮换只练该构筑并导出 *.de.json",
    )
    cli.add_argument("--min-gain", type=float, default=0.0, help="DE 提前毕业相对起跑基线胜率的最小净增幅")
    cli.add_argument("--baseline-games", type=int, default=512, help="DE 测算自然起跑胜率的初期局数")
    cli.add_argument("--lr", type=float, default=6e-5, help="ME 学习率（单卡推荐主网的 2 倍，配合 warmup）")
    cli.add_argument("--lr-warmup-steps", type=int, default=20, help="冷启动 AdamW 策略线性预热步数")
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--use-lora", action="store_true", help="冻结母本主干，仅训练零初始化 LoRA 旁路与完整重排头")
    cli.add_argument("--lora-rank", type=int, choices=(8, 16), default=16, help="启用 --use-lora 时的低秩维度")
    cli.add_argument("--top-encoder-layers", type=int, default=None, help="编码器顶层 LoRA 层数（缺省 depth//2）")
    cli.add_argument(
        "--beta-anc", type=float, default=0.01, help="锚点 KL 正则系数（配合 --reg-sync-interval 构成近端信赖域）"
    )
    cli.add_argument(
        "--reg-sync-interval",
        type=int,
        default=0,
        help="近端镜像下降锚点同步步间隔（0 表示锁定 pi_init 不同步；>0 每 N 步同步至当前策略）",
    )
    cli.add_argument("--reg-sync-max-kl", type=float, default=0.15, help="近端锚点同步允许的最大 kl_to_reg 护栏")
    cli.add_argument("--entropy-coef", type=float, default=0.005, help="ME 初始熵正则系数")
    cli.add_argument("--entropy-floor", type=float, default=0.0, help="熵正则线性衰减下限")
    cli.add_argument("--entropy-decay-frac", type=float, default=0.20, help="熵正则线性衰减至下限占单代预算比例")
    cli.add_argument("--log-ratio-clip", type=float, default=5.0)
    cli.add_argument("--vtrace-value-clip", type=float, default=1.5)
    cli.add_argument("--adv-clip", type=float, default=2.0)
    cli.add_argument("--neg-prob-floor", type=float, default=0.01)
    cli.add_argument("--z-loss-weight", type=float, default=1e-3)
    cli.add_argument("--logit-l2-weight", type=float, default=1e-3)
    cli.add_argument("--grad-clip", type=float, default=1.0)
    cli.add_argument("--temperature", type=float, default=1.0)
    cli.add_argument("--epsilon-chain", type=float, default=0.03)
    cli.add_argument("--proposal-mode", choices=("uniform", "hierarchical", "response"), default="response")
    cli.add_argument("--limit", type=int, default=4096)
    cli.add_argument("--beam-width", type=int, default=32)
    cli.add_argument("--max-game-steps", type=int, default=1024)
    cli.add_argument("--max-forced", type=int, default=64)
    cli.add_argument("--window-games", type=int, default=1024, help="质量门禁滑动评估窗口大小")
    cli.add_argument("--grad-winrate", type=float, default=0.58, help="滑动窗口提前毕业胜率线")
    cli.add_argument("--min-cap-games", type=int, default=256, help="预算上限按 LB95>0.5 入池所需的最低窗口局数")
    cli.add_argument("--max-steps-per-gen", type=int, default=450, help="单代 ME 最大更新步数")
    cli.add_argument("--max-gen-wall-seconds", type=float, default=9000.0, help="单代 ME 墙钟上限（秒，默认 2.5h）")
    cli.add_argument("--critic-warmup-steps", type=int, default=15, help="从异构/较老里程碑初始化时的 Critic 预热步数")
    cli.add_argument("--max-generations", type=int, default=0, help="最大训练代数（0 表示持续运行至停机条件）")
    cli.add_argument("--max-total-wall-seconds", type=float, default=0.0, help="总墙钟硬上限（秒，0 表示不限）")
    cli.add_argument("--stop-file", type=Path, default=None, help="检测到该文件即在本步后安全停机放卡")
    cli.add_argument(
        "--export-final-path",
        type=Path,
        default=None,
        help="可选导出路径：无论是否毕业，单代结束均导出合并推理权重供离线换席竞技场评测",
    )
    cli.add_argument("--log-interval", type=int, default=10)
    cli.add_argument("--bf16", action="store_true")
    cli.add_argument("--pipe0-prefetch", action="store_true")
    cli.add_argument("--threaded-prefetch", action="store_true", help="在独立 CPU 线程预取下一组，自动启用 pipe0")
    cli.add_argument(
        "--overlap-accumulation",
        action="store_true",
        help="同一次更新内重叠下一微批采样与当前微批学习，仅在 CUDA 且梯度累积至少 2 次时生效",
    )
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_argument("--seed", type=int, default=20261221)
    args = cli.parse_args(argv)
    if args.threaded_prefetch:
        args.pipe0_prefetch = True
    if (
        args.lr <= 0.0
        or args.lr_warmup_steps < 0
        or args.beta_anc < 0.0
        or args.reg_sync_interval < 0
        or args.entropy_floor < 0.0
        or args.entropy_floor > args.entropy_coef
        or not 0.0 <= args.entropy_decay_frac <= 1.0
    ):
        cli.error("invalid lr, lr-warmup-steps, beta-anc, reg-sync-interval, or entropy settings")
    if (
        min(
            args.num_envs,
            args.unroll_steps,
            args.grad_accum_steps,
            args.window_games,
            args.max_steps_per_gen,
            args.log_interval,
        )
        < 1
    ):
        cli.error("num-envs, unroll-steps, grad-accum-steps, window-games, max-steps-per-gen, log-interval must be >=1")
    return args


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


_Sample = tuple[s2_mod.RolloutBatch, dict[str, Any]]


def _iter_microbatches(
    collect: Callable[[], _Sample],
    count: int,
    executor: ThreadPoolExecutor | None,
    stream: torch.cuda.Stream | None,
) -> Iterator[_Sample]:
    """在同一次梯度累积内按序采样，最多提前一批，不跨过权重更新边界"""
    if executor is None:
        for _ in range(count):
            yield collect()
        return

    assert stream is not None
    stream.wait_stream(torch.cuda.current_stream(stream.device))

    def _sample() -> _Sample:
        with torch.cuda.stream(stream):
            try:
                return collect()
            finally:
                stream.synchronize()

    pending = executor.submit(_sample)
    for micro in range(count):
        result = pending.result()
        if micro + 1 < count:
            pending = executor.submit(_sample)
        yield result


def main(argv: Sequence[str] | None = None) -> None:
    """运行独立卡 ME 最佳响应循环并将达标克星实时发布至主网共享目录"""
    args = parse_args(argv)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    with ExitStack() as workers:
        _train(args, device, workers)


def _train(args: argparse.Namespace, device: torch.device, workers: ExitStack) -> None:
    use_bf16 = bool(args.bf16 and device.type == "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.graduates_dir.mkdir(parents=True, exist_ok=True)
    forced_decks = [d.strip() for d in (args.forced_deck or ()) if d.strip()]
    is_de_mode = bool(forced_decks)
    worker_tag = "V7-DE" if is_de_mode else "V7-ME"
    history_path = args.out_dir / ("de_history.jsonl" if is_de_mode else "me_history.jsonl")

    target_cfg = read_v4_config_from_safetensors(args.initial_target)
    ext = bridge(training=True)
    rules = Feat4Rules.from_args(args)
    pool_kwargs = rules.pool_kwargs()
    if target_cfg.transition_dim:
        pool_kwargs["enable_transition"] = True
    if target_cfg.num_syn_bits:
        raise ValueError("run_v7_me_worker currently expects feat4 or feat4+trans28.v1 models")

    pool = ext.Feat4EnvPool(
        str(args.pack),
        str(args.decks),
        args.num_envs,
        known_to_viewer=True,
        enable_privileged=True,
        **pool_kwargs,
    )
    card_ids = list(pool.card_ids)
    deck_ids = list(pool.deck_ids)
    num_decks = len(deck_ids)
    forced_deck_indices: list[tuple[str, int]] = []
    for dk in forced_decks:
        if dk not in deck_ids:
            raise ValueError(f"unknown --forced-deck {dk!r}; available={deck_ids[:8]}...")
        forced_deck_indices.append((dk, deck_ids.index(dk)))
    table = load_aligned_card_features(
        card_ids, args.embeddings, struct_features=pool.card_struct_features(), fallback_emb_dim=1024
    )
    card_ids_sha256 = compute_card_ids_sha256(card_ids)
    embedding_sha256 = (
        table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    )
    metadata = {"card_ids_sha256": card_ids_sha256, "embedding_sha256": embedding_sha256}

    cfg = target_cfg
    me_model = V4Model(cfg, table).to(device)
    plain_model = V4Model(cfg, table).to(device).requires_grad_(False).eval()
    # 先注册组内预取线程，退出时先等采样线程收尾，再关闭它依赖的预取池。
    prefetch_executor = None
    if args.threaded_prefetch:
        prefetch_executor = workers.enter_context(
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="group-prefetch")
        )
    sample_executor = None
    sample_stream = None
    sample_model = plain_model if args.use_lora else me_model
    if args.overlap_accumulation and args.grad_accum_steps > 1 and device.type == "cuda":
        sample_model = deepcopy(plain_model).requires_grad_(False).eval()
        sample_stream = torch.cuda.Stream(device=device)
        sample_executor = workers.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="me-collect"))
    me_critic = PrivilegedCritic(cfg).to(device)
    me_anchor = V4Model(cfg, table).to(device).requires_grad_(False).eval()
    target_model = V4Model(cfg, table).to(device).requires_grad_(False).eval()
    snapshot_cache = CompiledSnapshotCache(cfg, table, device, gpu_cache_size=2, metadata=metadata)

    # 若提供母本完整 .pt，缓存其 Critic 权重供第 1 代零冷启动继承。
    initial_critic_state: dict[str, torch.Tensor] | None = None
    if args.initial_critic_ckpt is not None and args.initial_critic_ckpt.is_file():
        ckpt_hdr = torch.load(args.initial_critic_ckpt, map_location="cpu", weights_only=False)
        if "critic" in ckpt_hdr:
            initial_critic_state = {k: v.clone() for k, v in ckpt_hdr["critic"].items()}
        del ckpt_hdr

    alt_milestones = [p for p in (args.alt_init_milestone or ()) if p.is_file()]
    t_total_start = time.perf_counter()
    gen = 0
    next_game_id = [900_000_000_000]
    opp_mgr = s2_mod._ActiveOpponentManager(1, 32)
    diagnostics = ChainDiagnostics()

    print(
        f"[{worker_tag}-Worker] started device={device} bf16={use_bf16} fs={cfg.feature_set} "
        f"envs={args.num_envs} unroll={args.unroll_steps} accum={args.grad_accum_steps} "
        f"lora={(f'r{args.lora_rank}' if args.use_lora else 'off')} "
        f"lr={args.lr:.2e}(warmup={args.lr_warmup_steps}) "
        f"beta_anc={args.beta_anc}(sync={args.reg_sync_interval}) eps_chain={args.epsilon_chain} "
        f"ent={args.entropy_coef}->{args.entropy_floor}(decay={args.entropy_decay_frac:.2f}) "
        f"gate=(win={args.window_games}, wr>={args.grad_winrate:.2f}, min_gain={args.min_gain:.2f}, lb95>0.50) "
        f"forced_decks={forced_decks} alt_milestones={[p.name for p in alt_milestones]} "
        f"overlap_accumulation={sample_executor is not None} threaded_prefetch={args.threaded_prefetch}",
        flush=True,
    )

    while True:
        if args.stop_file is not None and args.stop_file.exists():
            print(f"[V7-ME-Worker] stop file detected ({args.stop_file}); exiting cleanly.", flush=True)
            break
        if args.max_generations > 0 and gen >= args.max_generations:
            print(f"[V7-ME-Worker] reached max_generations={args.max_generations}; exiting.", flush=True)
            break
        if args.max_total_wall_seconds > 0.0 and (time.perf_counter() - t_total_start) >= args.max_total_wall_seconds:
            print(
                f"[V7-ME-Worker] reached max_total_wall_seconds={args.max_total_wall_seconds:.1f}s; exiting.",
                flush=True,
            )
            break

        gen += 1
        cur_deck_name: str | None = None
        cur_deck_idx: int | None = None
        if forced_deck_indices:
            cur_deck_name, cur_deck_idx = forced_deck_indices[(gen - 1) % len(forced_deck_indices)]
        if gen == 1 and not is_de_mode:
            target_path, target_u = args.initial_target, 0
        else:
            target_path, target_u = find_latest_main_snapshot(args.target_watch_dir, args.initial_target)

        loaded_target = build_v4_model_from_safetensors(
            target_path,
            table,
            card_ids_sha256=card_ids_sha256,
            embedding_sha256=embedding_sha256,
            device=device,
        )
        target_model.load_state_dict(loaded_target.state_dict())
        del loaded_target
        target_sha = _sha256_file(target_path)

        # 奇数代从当前静止靶初始化；偶数代（若配置）从较老里程碑初始化以扩大策略风格覆盖。
        use_alt = bool(alt_milestones) and (gen % 2 == 0)
        if use_alt:
            init_path = alt_milestones[((gen // 2) - 1) % len(alt_milestones)]
            loaded_init = build_v4_model_from_safetensors(
                init_path,
                table,
                card_ids_sha256=card_ids_sha256,
                embedding_sha256=embedding_sha256,
                device=device,
            )
            init_state = loaded_init.state_dict()
            del loaded_init
            init_source = f"milestone:{init_path.name}"
            warmup_steps = args.critic_warmup_steps
        else:
            init_path = target_path
            init_state = target_model.state_dict()
            init_source = f"target:{target_path.name}"
            warmup_steps = 0 if (gen == 1 and initial_critic_state is not None) else args.critic_warmup_steps

        plain_model.load_state_dict(init_state)
        me_anchor.load_state_dict(init_state)

        if args.use_lora:
            me_model = V4Model(cfg, table).to(device)
            me_model.load_state_dict(init_state)
            me_critic = PrivilegedCritic(cfg).to(device)
            if gen == 1 and initial_critic_state is not None:
                me_critic.load_state_dict(initial_critic_state)
            elif gen > 1 and not use_alt and initial_critic_state is not None:
                me_critic.load_state_dict(initial_critic_state)
            adapter.inject(
                me_model,
                args.lora_rank,
                seed=args.seed + gen * 17,
                top_encoder_layers=args.top_encoder_layers,
            )
            adapter.inject(me_critic, args.lora_rank, seed=args.seed + gen * 17 + 1)
            adapter.merge_into_plain(me_model, plain_model)
            train_params = adapter.trainable_parameters(me_model) + adapter.trainable_parameters(me_critic)
            if sample_executor is None:
                sample_model = plain_model
        else:
            me_model.load_state_dict(init_state)
            if gen == 1 and initial_critic_state is not None:
                me_critic.load_state_dict(initial_critic_state)
            elif gen > 1 and use_alt:
                me_critic = PrivilegedCritic(cfg).to(device)
            train_params = list(me_model.parameters()) + list(me_critic.parameters())
            if sample_executor is None:
                sample_model = me_model

        optimizer = torch.optim.AdamW(
            train_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=device.type == "cuda",
        )

        rng = random.Random(args.seed + gen * 100_003)
        torch_rng = torch.Generator(device="cpu").manual_seed(args.seed + gen * 100_003)
        episodes = [s2_mod._SlotEpisode() for _ in range(args.num_envs)]
        s2_mod._reset_and_fold_slots(
            pool,
            list(range(args.num_envs)),
            episodes,
            num_decks=num_decks,
            rng=rng,
            next_game_id=next_game_id,
            league=None,
            opp_mgr=opp_mgr,
            exploiter_mode=True,
            max_forced=args.max_forced,
            deck_ids=deck_ids,
            forced_learner_deck_idx=cur_deck_idx,
        )

        recent_scores: deque[float] = deque(maxlen=args.window_games)
        baseline_scores: list[float] = []
        base_wr: float | None = None
        total_games = 0
        total_wins = 0.0
        error_games = 0
        cap_games = 0
        gen_t0 = time.perf_counter()
        last_kl = 0.0
        reg_syncs = 0
        decision = "continue"
        stop_requested = False

        deck_banner = f" deck={cur_deck_name}" if cur_deck_name else ""
        print(
            f"[{worker_tag} Gen {gen:03d} START]{deck_banner} target={target_path.name}(u={target_u}, "
            f"sha={target_sha[:12]}) init={init_source} warmup={warmup_steps} "
            f"max_steps={args.max_steps_per_gen} max_wall={args.max_gen_wall_seconds:.0f}s",
            flush=True,
        )

        step = 0
        while step < args.max_steps_per_gen:
            if args.stop_file is not None and args.stop_file.exists():
                stop_requested = True
                break
            if (
                args.max_total_wall_seconds > 0.0
                and (time.perf_counter() - t_total_start) >= args.max_total_wall_seconds
            ):
                stop_requested = True
                break

            step += 1
            in_warmup = step <= warmup_steps
            eff_steps = max(0, step - warmup_steps)
            if in_warmup:
                lr_now = args.lr
            elif args.lr_warmup_steps > 0 and eff_steps <= args.lr_warmup_steps:
                lr_now = args.lr * (float(eff_steps) / float(args.lr_warmup_steps))
            else:
                lr_now = args.lr
            for group in optimizer.param_groups:
                group["lr"] = lr_now
            decay_steps = max(1.0, float(args.max_steps_per_gen) * args.entropy_decay_frac)
            ent_now = (
                args.entropy_floor
                + (args.entropy_coef - args.entropy_floor) * max(0.0, 1.0 - float(eff_steps) / decay_steps)
                if args.entropy_decay_frac > 0.0
                else args.entropy_coef
            )

            accum = args.grad_accum_steps
            acc_kl = 0.0
            acc_z = 0.0
            acc_pol = 0.0
            acc_priv = 0.0
            acc_ess = 0.0
            cur_plain = plain_model if args.use_lora else me_model
            if sample_executor is not None:
                sample_model.load_state_dict(cur_plain.state_dict())
            collect = partial(
                s2_mod._collect_unroll,
                pool,
                episodes,
                learner_model=sample_model,
                main_frozen_model=target_model,
                snapshot_cache=snapshot_cache,
                league=None,
                opp_mgr=opp_mgr,
                exploiter_mode=True,
                unroll_steps=args.unroll_steps,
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
                diagnostics=diagnostics,
                pipe0_prefetch=args.pipe0_prefetch,
                prefetch_executor=prefetch_executor,
                forced_learner_deck_idx=cur_deck_idx,
            )
            batches = _iter_microbatches(collect, accum, sample_executor, sample_stream)
            for micro, (rollout, r_stats) in enumerate(batches):
                metrics = run_chunked_rnad_update(
                    me_model,
                    me_anchor,
                    me_critic,
                    optimizer,
                    rollout,
                    device=device,
                    chunk_steps=args.learner_chunk_steps,
                    use_bf16=use_bf16,
                    # 独立克星沿用最佳响应目标，公开估值只由主网训练。
                    pub_vtrace_weight=0.0,
                    eta=args.beta_anc,
                    log_ratio_clip=args.log_ratio_clip,
                    vtrace_value_clip=args.vtrace_value_clip,
                    adv_clip=args.adv_clip,
                    neg_prob_floor=args.neg_prob_floor,
                    entropy_coef=ent_now,
                    z_weight=args.z_loss_weight,
                    logit_l2_weight=args.logit_l2_weight,
                    critic_warmup=in_warmup,
                    grad_clip=args.grad_clip,
                    keep_k_chunks=args.keep_k_chunks,
                    zero_grad=(micro == 0),
                    step_optimizer=(micro == accum - 1),
                    loss_scale=1.0 / float(accum),
                )
                scores = [float(x) for x in r_stats.get("exp_train_scores", ())]
                recent_scores.extend(scores)
                if base_wr is None:
                    baseline_scores.extend(scores)
                    if len(baseline_scores) >= args.baseline_games:
                        base_wr = sum(baseline_scores[: args.baseline_games]) / float(args.baseline_games)
                total_wins += sum(scores)
                total_games += len(scores)
                error_games += int(r_stats.get("error_games", 0))
                cap_games += int(r_stats.get("cap_games", 0))
                acc_kl += float(metrics.get("kl_to_reg", 0.0))
                acc_z += float(metrics.get("z_loss", 0.0))
                acc_pol += float(metrics.get("loss_policy", 0.0))
                acc_priv += float(metrics.get("loss_v_priv", 0.0))
                acc_ess += float(metrics.get("ess", 1.0))

            last_kl = acc_kl / float(accum)
            mean_z = acc_z / float(accum)
            mean_pol = acc_pol / float(accum)
            mean_priv = acc_priv / float(accum)
            mean_ess = acc_ess / float(accum)

            if args.use_lora:
                adapter.merge_into_plain(me_model, plain_model)
            if (
                args.reg_sync_interval > 0
                and not in_warmup
                and eff_steps > 0
                and eff_steps % args.reg_sync_interval == 0
                and last_kl <= args.reg_sync_max_kl
                and mean_z <= 10.0
            ):
                me_anchor.load_state_dict((plain_model if args.use_lora else me_model).state_dict())
                reg_syncs += 1

            w_n = len(recent_scores)
            w_wins = sum(recent_scores)
            w_wr = w_wins / max(w_n, 1)
            w_lb = wilson_lower_bound(w_wins, w_n)
            elapsed_gen = time.perf_counter() - gen_t0
            ref_base = base_wr if base_wr is not None else 0.50
            gain_pp = (w_wr - ref_base) * 100.0

            if step % args.log_interval == 0:
                vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                deck_col = f" ({cur_deck_name})" if cur_deck_name else ""
                base_col = f" base={ref_base * 100:.1f}% gain={gain_pp:+.2f}pp" if is_de_mode else ""
                sync_col = f" syncs={reg_syncs}" if args.reg_sync_interval > 0 else ""
                print(
                    f"[{worker_tag} Gen {gen:03d}{deck_col} s{step:04d}/{args.max_steps_per_gen}] "
                    f"gpuh={elapsed_gen / 3600.0:.3f} lr={lr_now:.1e} games={total_games} "
                    f"win({w_n})={w_wr * 100:.2f}% lb95={w_lb * 100:.2f}%{base_col} "
                    f"kl_init={last_kl:.4f} z={mean_z:.2f} "
                    f"pol={mean_pol:.3f} priv={mean_priv:.3f} "
                    f"ent={ent_now:.4f} ess={mean_ess:.1f} "
                    f"err={error_games} cap={cap_games} vram={vram:.2f}G{sync_col}",
                    flush=True,
                )

            if is_de_mode:
                req_wr = (ref_base + args.min_gain) if args.min_gain > 0.0 else args.grad_winrate
                grad_ready = (
                    not in_warmup
                    and base_wr is not None
                    and total_games >= args.baseline_games + args.window_games
                    and w_n >= args.window_games
                    and w_wr >= req_wr
                    and w_lb > ref_base + 0.015
                )
            else:
                grad_ready = not in_warmup and w_n >= args.window_games and w_wr >= args.grad_winrate and w_lb > 0.50
            if grad_ready:
                decision = "graduate_early"
                break
            if args.max_gen_wall_seconds > 0.0 and elapsed_gen >= args.max_gen_wall_seconds:
                break

        w_n = len(recent_scores)
        w_wins = sum(recent_scores)
        w_wr = w_wins / max(w_n, 1)
        w_lb = wilson_lower_bound(w_wins, w_n)
        gen_gpuh = (time.perf_counter() - gen_t0) / 3600.0
        ref_base = base_wr if base_wr is not None else 0.50
        gain_pp = (w_wr - ref_base) * 100.0

        if decision == "continue":
            if w_n >= min(args.min_cap_games, args.window_games):
                if is_de_mode:
                    # DE 达预算上限：需相对该构筑起跑基线有统计显著净增益（lb95 > base + 1pp）。
                    if w_lb > ref_base + 0.01:
                        decision = "graduate_cap"
                    else:
                        decision = "discard"
                elif w_lb > 0.50:
                    decision = "graduate_cap"
                else:
                    decision = "discard"
            else:
                decision = "discard"

        admitted = decision in ("graduate_early", "graduate_cap")
        if is_de_mode and cur_deck_name:
            safe_deck = re.sub(r"[^a-zA-Z0-9_-]+", "_", cur_deck_name)
            sid = f"de_gen{gen:03d}_{safe_deck}_t{target_u:06d}"
            meta_suffix = ".de.json"
        else:
            sid = f"me_gen{gen:03d}_t{target_u:06d}"
            meta_suffix = ".meta.json"
        w_out = args.graduates_dir / f"{sid}.inference.safetensors"
        meta_out = args.graduates_dir / f"{sid}{meta_suffix}"
        w_sha: str | None = None

        export_model = plain_model if args.use_lora else me_model
        if args.use_lora:
            adapter.merge_into_plain(me_model, plain_model)
        if args.export_final_path is not None:
            args.export_final_path.parent.mkdir(parents=True, exist_ok=True)
            save_v4_inference_safetensors(
                args.export_final_path,
                export_model,
                card_ids=card_ids,
                parent_sha256=target_sha,
                **metadata,
            )

        if admitted:
            save_v4_inference_safetensors(
                w_out,
                export_model,
                card_ids=card_ids,
                parent_sha256=target_sha,
                **metadata,
            )
            w_sha = _sha256_file(w_out)
            _atomic_write_json(
                meta_out,
                {
                    "snapshot_id": sid,
                    "worker_kind": "DE" if is_de_mode else "ME",
                    "forced_deck_id": cur_deck_name,
                    "admitted": True,
                    "decision": decision,
                    "generation": gen,
                    "weights_path": str(w_out.resolve()),
                    "sha256": w_sha,
                    "target_update": target_u,
                    "target_path": str(target_path),
                    "target_sha256": target_sha,
                    "init_source": init_source,
                    "steps": step,
                    "grad_accum_steps": args.grad_accum_steps,
                    "gpu_hours": round(gen_gpuh, 4),
                    "total_games": total_games,
                    "window_games": w_n,
                    "base_winrate": round(ref_base, 6),
                    "grad_winrate": round(w_wr, 6),
                    "gain_pp": round(gain_pp, 2),
                    "wilson_lb95": round(w_lb, 6),
                    "kl_to_init": round(last_kl, 6),
                    "error_games": error_games,
                    "cap_games": cap_games,
                },
            )

        hist_row = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "worker_kind": "DE" if is_de_mode else "ME",
            "forced_deck_id": cur_deck_name,
            "generation": gen,
            "snapshot_id": sid,
            "admitted": admitted,
            "decision": decision,
            "target_update": target_u,
            "target_name": target_path.name,
            "init_source": init_source,
            "steps": step,
            "grad_accum_steps": args.grad_accum_steps,
            "gpu_hours": round(gen_gpuh, 4),
            "total_games": total_games,
            "window_games": w_n,
            "base_winrate": round(ref_base, 6),
            "window_winrate": round(w_wr, 6),
            "gain_pp": round(gain_pp, 2),
            "wilson_lb95": round(w_lb, 6),
            "cum_winrate": round(total_wins / max(total_games, 1), 6),
            "kl_to_init": round(last_kl, 6),
            "error_games": error_games,
            "cap_games": cap_games,
            "weights_path": str(w_out) if admitted else None,
            "sha256": w_sha,
        }
        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(hist_row, ensure_ascii=False) + "\n")
        print(
            f"[{worker_tag} Gen {gen:03d} {decision.upper()}]{deck_banner} admitted={admitted} steps={step} "
            f"gpuh={gen_gpuh:.3f} win({w_n})={w_wr * 100:.2f}% lb95={w_lb * 100:.2f}% "
            f"base={ref_base * 100:.1f}% gain={gain_pp:+.2f}pp kl_init={last_kl:.4f} "
            f"err={error_games} cap={cap_games}",
            flush=True,
        )

        if stop_requested:
            break


if __name__ == "__main__":
    main()
