"""Stage 1 轻度高熵行为克隆（BC）与价值/信念三头预热训练脚本（支持分片流式加载与多卡 DDP）

严格遵循“只破冰、不死学”的防熵坍缩纪律（默认 1–2 epochs、Label Smoothing 0.05、高熵正则 0.02），
支持单卡或 `torchrun --nproc_per_node=N` 多卡同步梯度训练，按分片流式加载避免大规模采样内存溢出；
每个 epoch 结束后在留出验证集上核算策略熵、Belief ROC-AUC 与特权/公开 Critic Brier 差值，
并导出 Stage 2 续训断点及剥离特权头的纯净 `.safetensors` 推理权重。
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import _tcg_ai_bridge as bridge
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from _common import (
    AI_ROOT,
    ALLOC_KEYS,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    PRIV_KEYS,
    PUB_KEYS,
    SET_KEYS,
    append_jsonl,
    build_batches_from_arrays,
    build_set_decisions,
    cleanup_distributed,
    compute_binary_roc_auc,
    init_distributed,
    load_card_table,
    pack_set_traces,
    save_checkpoint,
    save_json,
)

from tcg_ai.contracts import ModelConfig
from tcg_ai.training.runner import TrainingBundle

SHARD_KEYS: tuple[str, ...] = (*PUB_KEYS, *PRIV_KEYS, "teacher_action", "outcome")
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
) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
    """加载单个混洗缓冲分片组并返回各分片张量与长度数组"""
    shards: list[dict[str, np.ndarray]] = []
    for shard_ord in group:
        shard_path, subset_idx = train_entries[int(shard_ord)]
        arrays = _load_single_shard(shard_path)
        shards.append(arrays if subset_idx is None else {k: v[subset_idx] for k, v in arrays.items()})
    sizes = np.asarray([len(shard["teacher_action"]) for shard in shards])
    return shards, sizes


def _iter_prefetched_groups(
    train_entries: list[tuple[Path, np.ndarray | None]],
    groups: list[np.ndarray],
    *,
    enabled: bool = True,
) -> Iterator[tuple[np.ndarray, list[dict[str, np.ndarray]], np.ndarray]]:
    """双缓冲按组迭代分片，在 GPU 计算当前组时由后台线程预取并解压下一组"""
    if not groups:
        return
    if not enabled or len(groups) == 1:
        for group in groups:
            shards, sizes = _load_shard_group(train_entries, group)
            yield group, shards, sizes
        return

    with ThreadPoolExecutor(max_workers=1) as loader:
        pending: Future[tuple[list[dict[str, np.ndarray]], np.ndarray]] = loader.submit(
            _load_shard_group, train_entries, groups[0]
        )
        for idx, group in enumerate(groups):
            shards, sizes = pending.result()
            if idx + 1 < len(groups):
                pending = loader.submit(_load_shard_group, train_entries, groups[idx + 1])
            yield group, shards, sizes


def _save_bc_checkpoint(
    out_dir: Path,
    bundle: TrainingBundle,
    model_config: Path,
    *,
    epoch: int,
    step: int,
    tag: str | None = None,
) -> dict[str, object]:
    """原子落盘当前 BC 断点，并在指定标签时同步导出纯净推理权重"""
    payload = {
        "epoch": epoch,
        "step": step,
        "critic_public_prior": bundle.priv_critic.use_public_prior,
        "policy_net": bundle.policy_net.state_dict(),
        "priv_critic": bundle.priv_critic.state_dict(),
        "optimizer": bundle.optimizer.state_dict(),
        "model_config": str(model_config),
        "stage": "stage1_bc",
    }
    save_checkpoint(out_dir / "stage1_bc.pt", payload)
    if tag is not None:
        save_checkpoint(out_dir / f"stage1_bc_{tag}.pt", payload)
        return bundle.export_inference_weights(out_dir / f"stage1_bc_{tag}.inference.safetensors")
    return bundle.export_inference_weights(out_dir / "stage1_bc.inference.safetensors")


def _load_single_shard(path: Path) -> dict[str, np.ndarray]:
    """加载单个 `.npz` 分片并保持原始紧凑浮点精度（float16），降低宿主内存占用"""
    with np.load(path) as data:
        arrays = {k: data[k] for k in (*SHARD_KEYS, *ALLOC_KEYS, *SET_KEYS) if k in data}
    n_rows = len(arrays["teacher_action"])
    if "teacher_set_indices" not in arrays:
        arrays.update(pack_set_traces([None] * n_rows, width=0))
    arrays.setdefault("choice_alloc_min_each", np.zeros(n_rows, dtype=np.uint16))
    arrays.setdefault("choice_alloc_max_each", arrays["choice_budget"])
    arrays.setdefault("choice_alloc_allow_unused", np.zeros(n_rows, dtype=bool))
    return arrays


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
) -> dict[str, float]:
    """在留出验证分片上流式计算策略准确度、策略熵、Belief ROC-AUC 与双价值头 Brier 指标"""
    bundle.policy_net.eval()
    bundle.priv_critic.eval()
    amp_enabled = device.type == "cuda"

    correct = 0
    option_count = 0
    set_count = 0
    set_nll_sum = 0.0
    total = 0
    entropy_sum = 0.0
    priv_brier_sum = 0.0
    pub_brier_sum = 0.0
    belief_probs_all: list[np.ndarray] = []
    belief_targets_all: list[np.ndarray] = []

    for shard_path, subset_idx in val_entries:
        if total >= max_val_samples:
            break
        arrays = _load_single_shard(shard_path)
        n_shard = len(arrays["teacher_action"])
        val_indices = subset_idx if subset_idx is not None else np.arange(n_shard, dtype=np.int64)
        remain = max_val_samples - total
        if len(val_indices) > remain:
            val_indices = val_indices[:remain]

        for start in range(0, len(val_indices), batch_size):
            idx = val_indices[start : start + batch_size]
            pub, priv, actions, outcomes = build_batches_from_arrays(arrays, idx, device)
            decisions = build_set_decisions(arrays, idx, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = bundle.policy_net(pub)
                v_priv = bundle.priv_critic(out.h_cls, priv, bundle.policy_net)
                active, set_logp, _, set_entropy = bundle.evaluate_set(bundle.policy_net, out, decisions)

            logits = out.option_logits.float()
            log_p = F.log_softmax(logits, dim=-1)
            probs = log_p.exp()
            safe_log_p = torch.where(pub.cand_mask, log_p, torch.zeros_like(log_p))
            safe_p = torch.where(pub.cand_mask, probs, torch.zeros_like(probs))
            ent = -(safe_p * safe_log_p).sum(dim=-1)

            preds = logits.argmax(dim=-1)
            option = actions >= 0
            correct += int(((preds == actions) & option).sum().item())
            option_count += int(option.sum().item())
            set_count += int(active.sum().item())
            set_nll_sum -= float(set_logp.sum().item())
            total += int(actions.numel())
            entropy_sum += float((torch.where(option, ent, set_entropy)).sum().item())

            y_win = ((outcomes + 1.0) * 0.5).clamp(0.0, 1.0)
            p_priv = ((v_priv.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            p_pub = ((out.public_value.float() + 1.0) * 0.5).clamp(0.0, 1.0)
            priv_brier_sum += float(((p_priv - y_win) ** 2).sum().item())
            pub_brier_sum += float(((p_pub - y_win) ** 2).sum().item())

            b_mask = pub.deck_tracker_mask[:, -24:]
            if b_mask.any():
                b_prob = torch.sigmoid(out.belief_logits.float())[b_mask].cpu().numpy()
                b_tgt = priv.belief_target.float()[b_mask].cpu().numpy()
                belief_probs_all.append(b_prob)
                belief_targets_all.append(b_tgt)

    denom = max(total, 1)
    priv_brier = priv_brier_sum / denom
    pub_brier = pub_brier_sum / denom
    if belief_probs_all:
        roc_auc = compute_binary_roc_auc(
            np.concatenate(belief_probs_all, axis=0),
            np.concatenate(belief_targets_all, axis=0),
        )
    else:
        roc_auc = 0.5

    return {
        "val_samples": float(total),
        "val_top1_acc": round(correct / max(option_count, 1), 4),
        "val_set_samples": float(set_count),
        "val_set_nll": round(set_nll_sum / max(set_count, 1), 4),
        "val_policy_entropy": round(entropy_sum / denom, 4),
        "val_belief_roc_auc": round(roc_auc, 4),
        "val_priv_brier": round(priv_brier, 4),
        "val_pub_brier": round(pub_brier, 4),
        "val_brier_gap": round(pub_brier - priv_brier, 4),
    }


def parse_args() -> argparse.Namespace:
    """解析 Stage 1 轻度 BC 训练命令行参数"""
    parser = argparse.ArgumentParser(description="Stage 1 轻度高熵 BC 与三头预热训练（支持多卡 DDP）")
    parser.add_argument("--data-dir", type=Path, required=True, help="Stage 1 分片目录（支持递归扫描子目录）")
    parser.add_argument("--out-dir", type=Path, required=True, help="断点、日志与推理权重输出目录")
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v2_tiny.yaml")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--epochs", type=int, default=2, help="轻度 BC 轮数（建议 1–2）")
    parser.add_argument("--batch-size", type=int, default=128, help="每卡训练微批大小")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW 学习率")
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
    parser.add_argument("--seed", type=int, default=42)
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


def main() -> None:
    """运行 Stage 1 轻度 BC 流式分片训练、验证门禁统计并导出断点与纯净推理权重"""
    args = parse_args()
    max_shards, checkpoint_every_steps, prefetch = _resolve_run_options(args)
    device, rank, _local_rank, world_size = init_distributed(args.device)
    is_main = rank == 0

    try:
        if is_main:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        torch.manual_seed(args.seed)
        shard_paths = _discover_shards(args.data_dir, max_shards=max_shards)

        # 按分片切分训练与留出验证（多于 1 个分片时独立留出尾部完整分片，彻底杜绝同局跨集泄露）
        train_entries: list[tuple[Path, np.ndarray | None]] = []
        val_entries: list[tuple[Path, np.ndarray | None]] = []
        if len(shard_paths) == 1:
            only_arr = _load_single_shard(shard_paths[0])
            n_only = len(only_arr["teacher_action"])
            n_val = max(1, int(n_only * args.val_ratio))
            n_tr = n_only - n_val
            if n_tr < world_size * 2:
                raise ValueError(f"单分片样本总数过少（{n_only}），无法切分训练/验证集")
            train_entries.append((shard_paths[0], np.arange(0, n_tr, dtype=np.int64)))
            val_entries.append((shard_paths[0], np.arange(n_tr, n_only, dtype=np.int64)))
        else:
            n_val_shards = max(1, int(round(len(shard_paths) * args.val_ratio)))
            n_val_shards = min(n_val_shards, len(shard_paths) - 1)
            for p in shard_paths[:-n_val_shards]:
                train_entries.append((p, None))
            for p in shard_paths[-n_val_shards:]:
                val_entries.append((p, None))

        pool = bridge.RiftboundEnvPool(str(args.pack_path), str(args.decks_dir), 1, enable_privileged=False)
        card_table = load_card_table(pool.card_ids(), args.emb_path)
        del pool

        cfg = ModelConfig.from_yaml(args.model_config)
        bundle = TrainingBundle(cfg, card_table, device=device, lr=args.lr)
        bundle.broadcast_parameters(src=0)

        metrics_path = args.out_dir / "metrics.jsonl"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        final_val: dict[str, float] = {}
        total_train_samples_seen = 0
        global_steps = 0
        t_all = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            # 所有 rank 使用相同 epoch 种子打乱分片顺序与片内排列，保证多卡同步步数完全一致
            ep_rng = np.random.default_rng(args.seed + epoch * 9973)
            order = ep_rng.permutation(len(train_entries))
            groups = [
                order[offset : offset + args.shuffle_shards] for offset in range(0, len(order), args.shuffle_shards)
            ]
            t_ep = time.perf_counter()
            loss_acc = {"total": 0.0, "policy": 0.0, "v_priv": 0.0, "v_pub": 0.0, "belief": 0.0, "entropy": 0.0}
            steps = 0
            epoch_global_samples = 0
            shard_i = 0

            for group, shards, sizes in _iter_prefetched_groups(train_entries, groups, enabled=prefetch):
                perm = ep_rng.permutation(int(sizes.sum()))
                usable = (len(perm) // world_size) * world_size
                rank_idx = perm[rank:usable:world_size]
                epoch_global_samples += usable

                for start in range(0, len(rank_idx), args.batch_size):
                    batch = _mixed_batch(shards, sizes, rank_idx[start : start + args.batch_size])
                    idx = np.arange(len(batch["teacher_action"]))
                    pub, priv, actions, outcomes = build_batches_from_arrays(batch, idx, device)
                    decisions = build_set_decisions(batch, idx, device)
                    bd = bundle.stage1_bc_step(pub, priv, actions, outcomes, use_amp=True, set_decisions=decisions)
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
                        if is_main:
                            _save_bc_checkpoint(
                                args.out_dir,
                                bundle,
                                args.model_config,
                                epoch=epoch,
                                step=global_steps,
                                tag=f"step{global_steps:06d}",
                            )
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
                        f"[Stage1 BC][epoch {epoch}/{args.epochs}] shard={shard_i}/{len(order)} "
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
                )
                final_val = val_stats
                row = {
                    "epoch": epoch,
                    "step": global_steps,
                    "world_size": world_size,
                    "train_shards": len(train_entries),
                    "train_samples": epoch_global_samples,
                    "train_steps": steps,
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
                # 每轮结束即刻落盘分轮断点与最新断点，防止后续轮次中断丢失
                _save_bc_checkpoint(
                    args.out_dir,
                    bundle,
                    args.model_config,
                    epoch=epoch,
                    step=global_steps,
                    tag=f"e{epoch}",
                )
            if world_size > 1:
                dist.barrier()

        if is_main:
            ckpt_path = args.out_dir / "stage1_bc.pt"
            infer_meta = _save_bc_checkpoint(
                args.out_dir,
                bundle,
                args.model_config,
                epoch=args.epochs,
                step=global_steps,
                tag=None,
            )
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
