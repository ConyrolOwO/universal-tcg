"""Stage 1 轻度高熵行为克隆（BC）与价值/信念三头预热训练脚本（支持分片流式加载与多卡 DDP）

严格遵循“只破冰、不死学”的防熵坍缩纪律（默认 1–2 epochs、Label Smoothing 0.05、高熵正则 0.02），
支持单卡或 `torchrun --nproc_per_node=N` 多卡同步梯度训练，按分片流式加载避免大规模采样内存溢出；
每个 epoch 结束后在留出验证集上核算策略熵、Belief ROC-AUC 与特权/公开 Critic Brier 差值，
并导出 Stage 2 续训断点及剥离特权头的纯净 `.safetensors` 推理权重。
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from tcg_ai.common.cli.flat import bridge
from tcg_ai.common.cli.sampling import (
    AI_ROOT,
    ALLOC_KEYS,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    PRIV_KEYS,
    PUB_KEYS,
    SET_KEYS,
    append_jsonl,
    build_allocate_decisions,
    build_batches_from_arrays,
    build_pointer_decisions,
    capture_rng_state,
    cleanup_distributed,
    compute_binary_roc_auc,
    init_distributed,
    load_card_table,
    make_artifact_metadata,
    make_lr_scheduler,
    restore_rng_state,
    save_checkpoint,
    save_json,
)
from tcg_ai.common.features.contracts import (
    OPP_BELIEF_SLOTS,
    ArtifactAbiMetadata,
    ChoiceSchemaKind,
    ModelConfig,
    validate_abi_metadata,
)
from tcg_ai.common.training.rollout.runner import TrainingBundle

SHARD_KEYS: tuple[str, ...] = (
    *PUB_KEYS,
    *PRIV_KEYS,
    *ALLOC_KEYS,
    *SET_KEYS,
    "teacher_action",
    "teacher_policy",
    "is_random_explore",
    "pointer_is_ordered",
    "teacher_alloc_target",
    "outcome",
    "outcome_valid",
    "terminal_status",
    "aux_tempo_target",
    "aux_tempo_mask",
)
SHARD_ABI_KEYS = ("feat_abi_version", "pack_sha256", "card_ids_sha256")
ABLATION_MAX_SHARDS = 108
ABLATION_CHECKPOINT_EVERY_STEPS = 1000


def _discover_shards(data_dir: Path, max_shards: int | None = None) -> list[Path]:
    """递归发现目录下全部 `shard_*.npz` 分片并按分片序号均衡交错排序（兼容多并行采集子目录）"""
    paths = sorted(data_dir.rglob("shard_*.npz"), key=lambda path: (path.name, path.parent.as_posix()))
    if not paths:
        raise FileNotFoundError(f"未在 {data_dir} 中找到 shard_*.npz 分片")
    if max_shards is not None:
        paths = paths[:max_shards]
    return paths


def _load_shard_group(
    train_entries: list[tuple[Path, np.ndarray | None]],
    group: np.ndarray,
    abi: ArtifactAbiMetadata,
) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
    """加载单个混洗缓冲分片组并返回各分片张量与长度数组"""
    shards: list[dict[str, np.ndarray]] = []
    for shard_ord in group:
        shard_path, subset_idx = train_entries[int(shard_ord)]
        arrays = _load_single_shard(shard_path, abi)
        shards.append(arrays if subset_idx is None else {k: v[subset_idx] for k, v in arrays.items()})
    sizes = np.asarray([len(shard["teacher_action"]) for shard in shards])
    return shards, sizes


def _iter_prefetched_groups(
    train_entries: list[tuple[Path, np.ndarray | None]],
    groups: list[np.ndarray],
    abi: ArtifactAbiMetadata,
    *,
    enabled: bool = True,
) -> Iterator[tuple[np.ndarray, list[dict[str, np.ndarray]], np.ndarray]]:
    """双缓冲按组迭代分片，在 GPU 计算当前组时由后台线程预取并解压下一组"""
    if not groups:
        return
    if not enabled or len(groups) == 1:
        for group in groups:
            shards, sizes = _load_shard_group(train_entries, group, abi)
            yield group, shards, sizes
        return

    with ThreadPoolExecutor(max_workers=1) as loader:
        pending: Future[tuple[list[dict[str, np.ndarray]], np.ndarray]] = loader.submit(
            _load_shard_group, train_entries, groups[0], abi
        )
        for idx, group in enumerate(groups):
            shards, sizes = pending.result()
            if idx + 1 < len(groups):
                pending = loader.submit(_load_shard_group, train_entries, groups[idx + 1], abi)
            yield group, shards, sizes


def _save_bc_checkpoint(
    out_dir: Path,
    bundle: TrainingBundle,
    abi: ArtifactAbiMetadata,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    device: torch.device,
    epoch: int,
    step: int,
    epoch_step: int,
    epoch_complete: bool,
    shuffle_seed: int,
    tag: str | None = None,
) -> dict[str, object] | None:
    """原子落盘当前 BC 断点，并在指定标签时同步导出纯净推理权重"""
    rng = capture_rng_state(device)
    all_rng = [rng]
    if dist.is_initialized():
        all_rng = [None] * dist.get_world_size()
        dist.all_gather_object(all_rng, rng)
        if dist.get_rank() != 0:
            return None
    payload = {
        "epoch": epoch,
        "step": step,
        "epoch_step": epoch_step,
        "epoch_complete": epoch_complete,
        "shuffle_seed": shuffle_seed,
        "abi_metadata": asdict(abi),
        "policy_net": bundle.policy_net.state_dict(),
        "priv_critic": bundle.priv_critic.state_dict(),
        "optimizer": bundle.optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng_states": all_rng,
        "stage": "stage1_bc",
    }
    save_checkpoint(out_dir / "stage1_bc.pt", payload)
    if tag is not None:
        save_checkpoint(out_dir / f"stage1_bc_{tag}.pt", payload)
        return bundle.export_inference_weights(out_dir / f"stage1_bc_{tag}.inference.safetensors", abi)
    return bundle.export_inference_weights(out_dir / "stage1_bc.inference.safetensors", abi)


def _validate_shard_header(data: np.lib.npyio.NpzFile, path: Path, abi: ArtifactAbiMetadata) -> None:
    for key in SHARD_ABI_KEYS:
        if key not in data or data[key].shape != () or data[key].item() != getattr(abi, key):
            raise ValueError(f"{path} 的分片 ABI {key} 与当前训练资产不符")


def _load_single_shard(path: Path, abi: ArtifactAbiMetadata) -> dict[str, np.ndarray]:
    """校验 feat3 分片身份后读取监督列并保留原始 dtype"""
    with np.load(path, allow_pickle=False) as data:
        _validate_shard_header(data, path, abi)
        if missing := set(SHARD_KEYS).difference(data.files):
            raise ValueError(f"{path} 缺少 feat3 监督列 {sorted(missing)}")
        return {key: data[key] for key in SHARD_KEYS}


def _epoch_plan(
    seed: int,
    epoch: int,
    n_shards: int,
    group_size: int,
) -> tuple[np.random.Generator, list[np.ndarray]]:
    rng = np.random.default_rng(seed + epoch * 9973)
    order = rng.permutation(n_shards)
    return rng, [order[offset : offset + group_size] for offset in range(0, len(order), group_size)]


def _count_epoch_steps(groups: list[np.ndarray], sizes: np.ndarray, world_size: int, batch_size: int) -> int:
    return sum((int(sizes[group].sum()) // world_size + batch_size - 1) // batch_size for group in groups)


def _mixed_batch(
    shards: list[dict[str, np.ndarray]],
    sizes: np.ndarray,
    indices: np.ndarray,
) -> dict[str, np.ndarray]:
    boundaries = np.cumsum(sizes)
    shard_ids = np.searchsorted(boundaries, indices, side="right")
    offsets = boundaries - sizes
    sources = [(shards[i], shard_ids == i, indices[shard_ids == i] - offsets[i]) for i in np.unique(shard_ids)]
    batch: dict[str, np.ndarray] = {}
    for key, sample in sources[0][0].items():
        shape = tuple(map(max, zip(*(shard[key].shape[1:] for shard, _, _ in sources), strict=True)))
        mixed = np.empty((len(indices), *shape), dtype=sample.dtype)
        for shard, dest, rows in sources:
            source = shard[key]
            if source.shape[1:] != shape:
                mixed[dest] = -1 if key == "teacher_set_indices" else 0
            selection = (dest, *(slice(0, size) for size in source.shape[1:]))
            mixed[selection] = source[rows]
        batch[key] = mixed
    return batch


@torch.no_grad()
def _evaluate_validation_shards(
    bundle: TrainingBundle,
    val_entries: list[tuple[Path, np.ndarray | None]],
    batch_size: int,
    device: torch.device,
    max_val_samples: int,
    abi: ArtifactAbiMetadata,
    *,
    skip_random_explore: bool,
) -> dict[str, float]:
    """在留出验证分片上流式计算策略准确度、策略熵、Belief ROC-AUC 与双价值头 Brier 指标"""
    bundle.policy_net.eval()
    bundle.priv_critic.eval()
    amp_enabled = device.type == "cuda"

    correct = 0
    schema_counts = dict.fromkeys(ChoiceSchemaKind, 0)
    schema_nll = dict.fromkeys(ChoiceSchemaKind, 0.0)
    total = 0
    outcome_count = 0
    entropy_sum = 0.0
    priv_brier_sum = 0.0
    pub_brier_sum = 0.0
    belief_probs_all: list[np.ndarray] = []
    belief_targets_all: list[np.ndarray] = []

    for shard_path, subset_idx in val_entries:
        if total >= max_val_samples:
            break
        arrays = _load_single_shard(shard_path, abi)
        n_shard = len(arrays["teacher_action"])
        val_indices = subset_idx if subset_idx is not None else np.arange(n_shard, dtype=np.int64)
        remain = max_val_samples - total
        if len(val_indices) > remain:
            val_indices = val_indices[:remain]

        for start in range(0, len(val_indices), batch_size):
            idx = val_indices[start : start + batch_size]
            pub, priv, _actions, outcomes = build_batches_from_arrays(arrays, idx, device)
            pointer = build_pointer_decisions(arrays, idx, device)
            allocate = build_allocate_decisions(arrays, idx, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = bundle.policy_net(pub)
                v_priv = bundle.priv_critic(out, priv, bundle.policy_net, entity_mask=pub.entity_mask)
                structured, structured_logp, _, structured_entropy = bundle.evaluate_structured(
                    bundle.policy_net,
                    out,
                    pointer,
                    allocate,
                    cand_mask=pub.cand_mask,
                )

            logits = out.option_logits.float()
            log_p = F.log_softmax(torch.where(pub.cand_mask.any(-1, keepdim=True), logits, 0.0), dim=-1)
            probs = log_p.exp()
            safe_log_p = torch.where(pub.cand_mask, log_p, torch.zeros_like(log_p))
            safe_p = torch.where(pub.cand_mask, probs, torch.zeros_like(probs))
            ent = -(safe_p * safe_log_p).sum(dim=-1)

            teacher_policy = torch.as_tensor(arrays["teacher_policy"][idx], device=device)
            option = pub.choice_schema_kind == ChoiceSchemaKind.OPTION
            if skip_random_explore:
                option &= ~torch.as_tensor(arrays["is_random_explore"][idx], device=device)
            correct += int(((logits.argmax(dim=-1) == teacher_policy.argmax(dim=-1)) & option).sum().item())
            schema_counts[ChoiceSchemaKind.OPTION] += int(option.sum().item())
            schema_nll[ChoiceSchemaKind.OPTION] -= float((teacher_policy[option] * safe_log_p[option]).sum().item())
            for schema in (ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED, ChoiceSchemaKind.ALLOCATE):
                active = structured & (pub.choice_schema_kind == schema)
                schema_counts[schema] += int(active.sum().item())
                schema_nll[schema] -= float(structured_logp[active].sum().item())
            total += len(idx)
            entropy_sum += float((ent[option].sum() + structured_entropy[structured].sum()).item())

            valid = torch.as_tensor(arrays["outcome_valid"][idx], device=device)
            p_priv = ((v_priv.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            p_pub = ((out.public_value.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            priv_brier_sum += float(((p_priv[valid] - outcomes[valid]) ** 2).sum().item())
            pub_brier_sum += float(((p_pub[valid] - outcomes[valid]) ** 2).sum().item())
            outcome_count += int(valid.sum().item())

            b_mask = pub.deck_tracker_mask[:, -OPP_BELIEF_SLOTS:]
            if b_mask.any():
                b_prob = torch.sigmoid(out.belief_logits.float())[b_mask].cpu().numpy()
                b_tgt = priv.belief_target.float()[b_mask].cpu().numpy()
                belief_probs_all.append(b_prob)
                belief_targets_all.append(b_tgt)

    denom = max(outcome_count, 1)
    priv_brier, pub_brier = priv_brier_sum / denom, pub_brier_sum / denom
    if belief_probs_all:
        roc_auc = compute_binary_roc_auc(
            np.concatenate(belief_probs_all, axis=0),
            np.concatenate(belief_targets_all, axis=0),
        )
    else:
        roc_auc = 0.5

    metrics = {
        "val_samples": float(total),
        "val_top1_acc": round(correct / max(schema_counts[ChoiceSchemaKind.OPTION], 1), 4),
        "val_outcome_samples": float(outcome_count),
        "val_policy_entropy": round(entropy_sum / max(sum(schema_counts.values()), 1), 4),
        "val_belief_roc_auc": round(roc_auc, 4),
        "val_priv_brier": round(priv_brier, 4),
        "val_pub_brier": round(pub_brier, 4),
        "val_brier_gap": round(pub_brier - priv_brier, 4),
    }
    for schema, count in schema_counts.items():
        prefix = f"val_{schema.name.lower()}"
        metrics[f"{prefix}_samples"] = float(count)
        if count:
            metrics[f"{prefix}_nll"] = round(schema_nll[schema] / count, 4)
    return metrics


def parse_args() -> argparse.Namespace:
    """解析 Stage 1 轻度 BC 训练命令行参数"""
    parser = argparse.ArgumentParser(description="Stage 1 轻度高熵 BC 与 feat3 多头预热训练（支持多卡 DDP）")
    parser.add_argument("--data-dir", type=Path, required=True, help="Stage 1 分片目录（支持递归扫描子目录）")
    parser.add_argument("--out-dir", type=Path, required=True, help="断点、日志与推理权重输出目录")
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v3_tiny.yaml")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--epochs", type=int, default=2, help="轻度 BC 轮数（建议 1–2）")
    parser.add_argument("--batch-size", type=int, default=128, help="每卡训练微批大小")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW 学习率")
    parser.add_argument("--warmup-frac", type=float, default=0.05, help="线性学习率预热的训练步占比")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="余弦衰减结束时的最小学习率比例")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="教师软标签在合法动作上的平滑比例")
    parser.add_argument("--skip-random-explore", action="store_true", help="跳过 ε 探索步的 Option 策略监督")
    parser.add_argument("--resume", type=Path, help="恢复已保存的 Stage 1 断点")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="尾部留出验证分片/样本占比")
    parser.add_argument("--max-val-samples", type=int, default=65536, help="单轮留出验证评估上限样本数")
    parser.add_argument(
        "--max-shards",
        type=int,
        default=None,
        help=f"可选限制加载分片数（--ablation 预设默认 {ABLATION_MAX_SHARDS} 片，约 1.5 万局 / 350 万样本）",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help=(
            f"消融实验快捷预设：未显式指定时默认 --max-shards {ABLATION_MAX_SHARDS} 与 "
            f"--checkpoint-every-steps {ABLATION_CHECKPOINT_EVERY_STEPS}，将 Stage 1 BC 控制在 20–25 分钟"
        ),
    )
    parser.add_argument(
        "--checkpoint-every-steps",
        type=int,
        default=None,
        help="可选每 N 个训练步中途原子落盘断点与纯净推理权重（0 关闭；--ablation 默认 1000）",
    )
    parser.add_argument("--shuffle-shards", type=int, default=6, choices=range(4, 9), help="每个混洗缓冲的分片数")
    parser.add_argument(
        "--no-prefetch",
        action="store_true",
        help="关闭双缓冲后台线程预取下一组混洗分片（默认开启以隐藏 CPU 解压耗时）",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42, help="训练随机种子，续训的分片混洗沿用断点中的种子")
    return parser.parse_args()


def _resolve_run_options(args: argparse.Namespace) -> tuple[int | None, int, bool]:
    """解析消融预设与显式参数，返回 `(max_shards, checkpoint_every_steps, prefetch)`"""
    max_shards = args.max_shards
    if max_shards is None and args.ablation:
        max_shards = ABLATION_MAX_SHARDS
    if max_shards is not None and max_shards <= 0:
        raise ValueError("--max-shards 必须为正整数")

    ckpt_every = args.checkpoint_every_steps
    if ckpt_every is None:
        ckpt_every = ABLATION_CHECKPOINT_EVERY_STEPS if args.ablation else 0
    if ckpt_every < 0:
        raise ValueError("--checkpoint-every-steps 不能为负数")

    return max_shards, ckpt_every, not args.no_prefetch


def _split_shards(
    paths: list[Path],
    abi: ArtifactAbiMetadata,
    val_ratio: float,
) -> tuple[
    list[tuple[Path, np.ndarray | None]],
    list[tuple[Path, np.ndarray | None]],
    np.ndarray,
]:
    sizes = []
    game_ids = None
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            _validate_shard_header(shard, path, abi)
            sizes.append(len(shard["teacher_action"]))
            if len(paths) == 1 and "game_id" in shard:
                game_ids = shard["game_id"]
    if val_ratio == 0:
        return [(path, None) for path in paths], [], np.asarray(sizes)
    if len(paths) > 1:
        split = max(1, min(len(paths) - 1, len(paths) - int(round(len(paths) * val_ratio))))
        return (
            [(path, None) for path in paths[:split]],
            [(path, None) for path in paths[split:]],
            np.asarray(sizes[:split]),
        )
    size = sizes[0]
    split = max(1, size - max(1, int(size * val_ratio)))
    if game_ids is not None:
        # 采集分片始终按整局排列。单分片也优先按局划分，避免同局出现在训练与验证集。
        boundaries = np.flatnonzero(game_ids[1:] != game_ids[:-1]) + 1
        if not len(boundaries):
            return [(paths[0], None)], [], np.asarray(sizes)
        split = int(boundaries[np.argmin(np.abs(boundaries - split))])
    return [(paths[0], np.arange(split))], [(paths[0], np.arange(split, size))], np.asarray([split])


def main() -> None:
    """运行 Stage 1 轻度 BC 流式分片训练、验证门禁统计并导出断点与纯净推理权重"""
    args = parse_args()
    if min(args.epochs, args.batch_size) <= 0 or not 0.0 <= args.val_ratio < 1.0:
        raise ValueError("--epochs/--batch-size 必须为正数，--val-ratio 必须位于 [0, 1)")
    if not 0.0 <= args.label_smoothing <= 1.0:
        raise ValueError("--label-smoothing 必须位于 [0, 1]")
    max_shards, checkpoint_every_steps, prefetch = _resolve_run_options(args)
    device, rank, _local_rank, world_size = init_distributed(args.device)
    is_main = rank == 0

    try:
        if is_main:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        random.seed(args.seed + rank)
        np.random.seed((args.seed + rank) % (2**32))
        torch.manual_seed(args.seed)
        shard_paths = _discover_shards(args.data_dir, max_shards=max_shards)

        cfg = ModelConfig.from_yaml(args.model_config)
        pool = bridge.RiftboundEnvPool(str(args.pack_path), str(args.decks_dir), 1, enable_privileged=False)
        card_ids = pool.card_ids()
        card_table = load_card_table(card_ids, args.emb_path, struct_features=pool.card_struct_features())
        abi = make_artifact_metadata(cfg, card_table, args.pack_path, card_ids=card_ids)
        del pool
        resumed = None
        if args.resume is not None:
            resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
            validate_abi_metadata(resumed.get("abi_metadata", {}), abi)
        shuffle_seed = args.seed if resumed is None else int(resumed["shuffle_seed"])
        train_entries, val_entries, train_sizes = _split_shards(shard_paths, abi, args.val_ratio)
        epoch_counts = [
            _count_epoch_steps(
                _epoch_plan(shuffle_seed, epoch, len(train_entries), args.shuffle_shards)[1],
                train_sizes,
                world_size,
                args.batch_size,
            )
            for epoch in range(1, args.epochs + 1)
        ]
        if not all(epoch_counts):
            raise ValueError("至少一个训练轮次无法为每个 rank 分配训练步")
        bundle = TrainingBundle(cfg, card_table, device=device, lr=args.lr)
        scheduler = make_lr_scheduler(bundle.optimizer, sum(epoch_counts), args.warmup_frac, args.min_lr_ratio)
        bundle.broadcast_parameters(src=0)

        metrics_path = args.out_dir / "metrics.jsonl"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        final_val: dict[str, float] = {}
        total_train_samples_seen = 0
        global_steps = 0
        first_epoch = 1
        resume_epoch_step = 0
        if resumed is not None:
            epoch, epoch_step = int(resumed["epoch"]), int(resumed["epoch_step"])
            global_steps = int(resumed["step"])
            complete = bool(resumed["epoch_complete"])
            if (
                resumed.get("stage") != "stage1_bc"
                or not 1 <= epoch <= args.epochs
                or not 0 <= epoch_step <= epoch_counts[epoch - 1]
                or (complete and epoch_step != epoch_counts[epoch - 1])
                or global_steps != sum(epoch_counts[: epoch - 1]) + epoch_step
                or len(resumed["rng_states"]) != world_size
            ):
                raise ValueError("Stage 1 断点进度与当前轮次、分片步数或 rank 数量不兼容")
            bundle.policy_net.load_state_dict(resumed["policy_net"])
            bundle.priv_critic.load_state_dict(resumed["priv_critic"])
            bundle.optimizer.load_state_dict(resumed["optimizer"])
            scheduler.load_state_dict(resumed["scheduler"])
            restore_rng_state(resumed["rng_states"][rank], device)
            first_epoch = epoch + int(complete)
            resume_epoch_step = 0 if complete else epoch_step
            if is_main:
                print(f"[Stage1 BC] 恢复 {args.resume}，epoch={first_epoch}, step={global_steps}", flush=True)
        t_all = time.perf_counter()

        for epoch in range(first_epoch, args.epochs + 1):
            # 所有 rank 使用相同 epoch 种子打乱分片顺序与片内排列，保证多卡同步步数完全一致
            ep_rng, groups = _epoch_plan(shuffle_seed, epoch, len(train_entries), args.shuffle_shards)
            t_ep = time.perf_counter()
            loss_acc = {
                "total": 0.0,
                "policy": 0.0,
                "v_priv": 0.0,
                "v_pub": 0.0,
                "belief": 0.0,
                "entropy": 0.0,
            }
            steps = 0
            epoch_step = 0
            epoch_global_samples = 0
            shard_i = 0

            for group, shards, sizes in _iter_prefetched_groups(train_entries, groups, abi, enabled=prefetch):
                perm = ep_rng.permutation(int(sizes.sum()))
                usable = (len(perm) // world_size) * world_size
                rank_idx = perm[rank:usable:world_size]
                epoch_global_samples += usable

                for start in range(0, len(rank_idx), args.batch_size):
                    epoch_step += 1
                    if epoch == first_epoch and epoch_step <= resume_epoch_step:
                        continue
                    batch = _mixed_batch(shards, sizes, rank_idx[start : start + args.batch_size])
                    idx = np.arange(len(batch["teacher_action"]))
                    pub, priv, actions, outcomes = build_batches_from_arrays(batch, idx, device)
                    bd = bundle.stage1_bc_step(
                        pub,
                        priv,
                        actions,
                        outcomes,
                        use_amp=True,
                        pointer_decisions=build_pointer_decisions(batch, idx, device),
                        allocate_decisions=build_allocate_decisions(batch, idx, device),
                        teacher_policy=torch.as_tensor(batch["teacher_policy"], device=device),
                        is_random_explore=torch.as_tensor(batch["is_random_explore"], device=device),
                        skip_random_explore=args.skip_random_explore,
                        outcome_valid=torch.as_tensor(batch["outcome_valid"], device=device),
                        aux_tempo_target=torch.as_tensor(batch["aux_tempo_target"], device=device),
                        aux_tempo_mask=torch.as_tensor(batch["aux_tempo_mask"], device=device),
                        label_smoothing=args.label_smoothing,
                    )
                    scheduler.step()
                    loss_acc["total"] += float(bd.total.item())
                    loss_acc["policy"] += float(bd.policy.item())
                    loss_acc["v_priv"] += float(bd.priv_value.item())
                    loss_acc["v_pub"] += float(bd.pub_value.item())
                    loss_acc["belief"] += float(bd.belief.item())
                    loss_acc["entropy"] += float(bd.entropy.item())
                    steps += 1
                    global_steps += 1

                    if checkpoint_every_steps > 0 and global_steps % checkpoint_every_steps == 0:
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        _save_bc_checkpoint(
                            args.out_dir,
                            bundle,
                            abi,
                            scheduler,
                            device=device,
                            epoch=epoch,
                            step=global_steps,
                            epoch_step=epoch_step,
                            epoch_complete=False,
                            shuffle_seed=shuffle_seed,
                            tag=f"step{global_steps:06d}",
                        )
                        if is_main:
                            print(
                                f"[Stage1 BC][epoch {epoch}/{args.epochs}][step {global_steps}] "
                                f"已中途落盘断点 stage1_bc_step{global_steps:06d}.pt",
                                flush=True,
                            )
                        if world_size > 1:
                            dist.barrier()

                del shards
                shard_i += len(group)
                if is_main:
                    dt_ep = max(time.perf_counter() - t_ep, 1e-6)
                    print(
                        f"[Stage1 BC][epoch {epoch}/{args.epochs}] shard={shard_i}/{len(train_entries)} "
                        f"loss={loss_acc['total'] / max(steps, 1):.4f} "
                        f"({epoch_global_samples / dt_ep:.1f} samp/s)",
                        flush=True,
                    )

            total_train_samples_seen = epoch_global_samples
            if device.type == "cuda":
                torch.cuda.synchronize()
            if world_size > 1:
                dist.barrier()
            ep_sec = time.perf_counter() - t_ep

            if is_main:
                val_stats = _evaluate_validation_shards(
                    bundle,
                    val_entries,
                    args.batch_size,
                    device,
                    max_val_samples=args.max_val_samples,
                    abi=abi,
                    skip_random_explore=args.skip_random_explore,
                )
                final_val = val_stats
                row = {
                    "epoch": epoch,
                    "step": global_steps,
                    "world_size": world_size,
                    "train_shards": len(train_entries),
                    "train_samples": epoch_global_samples,
                    "train_steps": steps,
                    "lr": bundle.optimizer.param_groups[0]["lr"],
                    "train_samples_per_sec": round(epoch_global_samples / max(ep_sec, 1e-6), 1),
                    **{f"train_{k}": round(v / max(steps, 1), 4) for k, v in loss_acc.items()},
                    **val_stats,
                }
                append_jsonl(metrics_path, row)
                print(
                    f"[Stage1 BC][epoch {epoch}/{args.epochs}][gpus={world_size}] "
                    f"loss={row['train_total']:.4f} ent={row['val_policy_entropy']:.3f} "
                    f"acc={row['val_top1_acc']:.3f} belief_auc={row['val_belief_roc_auc']:.3f} "
                    f"brier(priv/pub/gap)={row['val_priv_brier']:.4f}/{row['val_pub_brier']:.4f}/"
                    f"{row['val_brier_gap']:+.4f} ({row['train_samples_per_sec']:.1f} samp/s)",
                    flush=True,
                )
            # 所有 rank 的 RNG 随本轮断点一起保存。
            _save_bc_checkpoint(
                args.out_dir,
                bundle,
                abi,
                scheduler,
                device=device,
                epoch=epoch,
                step=global_steps,
                epoch_step=epoch_step,
                epoch_complete=True,
                shuffle_seed=shuffle_seed,
                tag=f"e{epoch}",
            )
            if world_size > 1:
                dist.barrier()

        infer_meta = _save_bc_checkpoint(
            args.out_dir,
            bundle,
            abi,
            scheduler,
            device=device,
            epoch=args.epochs,
            step=global_steps,
            epoch_step=epoch_counts[-1],
            epoch_complete=True,
            shuffle_seed=shuffle_seed,
        )
        if is_main:
            assert infer_meta is not None
            ckpt_path = args.out_dir / "stage1_bc.pt"
            peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0
            summary = {
                "world_size": world_size,
                "train_shards": len(train_entries),
                "val_shards": len(val_entries),
                "max_shards": max_shards,
                "ablation": args.ablation,
                "prefetch": prefetch,
                "checkpoint_every_steps": checkpoint_every_steps,
                "total_steps": global_steps,
                "train_samples_per_epoch": total_train_samples_seen,
                "epochs": args.epochs,
                "elapsed_seconds": round(time.perf_counter() - t_all, 2),
                "peak_vram_gb": round(peak_vram, 2),
                "checkpoint": str(ckpt_path),
                "inference_weights": infer_meta,
                "final_val": final_val,
            }
            save_json(args.out_dir / "summary.json", summary)
            print(
                f"[Stage1 BC] 完成 -> checkpoint={ckpt_path.name} "
                f"infer={Path(infer_meta['path']).name} peak_VRAM={peak_vram:.2f}GB",
                flush=True,
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
