"""Stage 1 V4 高熵防坍缩行为克隆与公开价值预热训练脚本（支持多卡 DDP、BF16 与 torch.compile）

按分片流式加载整局 `feat4` 数据并严格按分片切分训练/验证集，采用后台多线程预取 CPU 分桶打包、
显式扁平梯度 `all_reduce`（兼容 `torch.compile` 与条件激活层）、Warmup + Cosine 学习率日程、
完整续训断点与原子 `safetensors` 推理权重（附带 `card_ids` 清单以支持后续扩卡零样本验证）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import random
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from tcg_ai.common.checkpoint.weights import save_v4_inference_safetensors
from tcg_ai.common.feat4 import V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.training import compute_v4_bc_loss_from_actions
from tcg_ai.common.training.rollout.shards import (
    load_v4_shard,
    merge_v4_shards,
    move_action_batch,
    move_world_batch,
    pack_minibatch_cpu,
)
from tcg_ai.common.training.runtime import ROOT, bridge


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _init_dist(device_arg: str) -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available())
    if world_size > 1:
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            dist.init_process_group(backend=backend, device_id=device)
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend=backend)
    else:
        device = torch.device("cuda:0") if use_cuda else torch.device("cpu")
    return rank, local_rank, world_size, device


def _cleanup_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


@torch.no_grad()
def _broadcast_parameters(model: torch.nn.Module) -> None:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return
    for param in model.parameters():
        dist.broadcast(param.data, src=0)
    for buf in model.buffers():
        dist.broadcast(buf.data, src=0)


def _sync_distributed_grads(model: torch.nn.Module) -> None:
    """按 dtype 扁平聚合所有可训练参数梯度，安全兼容条件未激活分支与共享权重"""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return
    params_by_dtype: dict[torch.dtype, list[torch.nn.Parameter]] = {}
    for param in model.parameters():
        if param.requires_grad:
            params_by_dtype.setdefault(param.dtype, []).append(param)
    world_size = dist.get_world_size()
    for params in params_by_dtype.values():
        grad_size = sum(p.numel() for p in params)
        flat = params[0].new_zeros(grad_size + len(params))
        offset = 0
        for idx, param in enumerate(params):
            end = offset + param.numel()
            if param.grad is not None:
                flat[offset:end].copy_(param.grad.reshape(-1))
                flat[grad_size + idx] = 1
            offset = end
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat[:grad_size].div_(world_size)
        present = flat[grad_size:].tolist()
        offset = 0
        for param, is_used in zip(params, present, strict=True):
            end = offset + param.numel()
            if is_used:
                avg = flat[offset:end].view_as(param)
                if param.grad is None:
                    param.grad = avg.clone()
                else:
                    param.grad.copy_(avg)
            offset = end


def _discover_shards(data_dir: Path, max_shards: int | None) -> list[Path]:
    paths = sorted(data_dir.rglob("shard_*.npz"), key=lambda p: (p.name, p.parent.as_posix()))
    if not paths:
        raise FileNotFoundError(f"no shard_*.npz found under {data_dir}")
    if max_shards is not None:
        paths = paths[:max_shards]
    return paths


def _build_config(
    tier: str,
    *,
    no_thermometer: bool,
    no_film: bool,
    card_id_dropout: float,
    value_head_residual_dim: int = 0,
) -> V4ModelConfig:
    opts = {
        "use_thermometer": not no_thermometer,
        "use_film": not no_film,
        "card_id_dropout": card_id_dropout,
        "value_head_residual_dim": value_head_residual_dim,
    }
    if tier == "tiny":
        return V4ModelConfig.tiny(**opts)
    if tier == "base":
        return V4ModelConfig.base(**opts)
    if tier == "large":
        return V4ModelConfig.large(**opts)
    raise ValueError(f"unknown V4 tier: {tier!r}")


def _make_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float, min_lr_ratio: float) -> float:
    warmup = max(1, int(total_steps * warmup_frac))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _load_and_merge_group(
    shard_paths: list[Path],
    group_indices: list[int],
    *,
    pack_sha256: str,
    card_ids_sha256: str,
) -> dict[str, np.ndarray]:
    if len(group_indices) == 1:
        return load_v4_shard(shard_paths[group_indices[0]], pack_sha256=pack_sha256, card_ids_sha256=card_ids_sha256)
    with ThreadPoolExecutor(max_workers=min(6, len(group_indices))) as pool:
        futs = [
            pool.submit(load_v4_shard, shard_paths[idx], pack_sha256=pack_sha256, card_ids_sha256=card_ids_sha256)
            for idx in group_indices
        ]
        loaded = [fut.result() for fut in futs]
    return merge_v4_shards(loaded)


def _iter_shard_batches(
    shard: dict[str, np.ndarray],
    *,
    batch_size: int,
    rank: int,
    world_size: int,
    seed: int,
    shuffle: bool,
    config: V4ModelConfig,
    pack_workers: int,
    prefetch: int,
    drop_last: bool,
    skip_random_explore: bool = False,
):
    if skip_random_explore and "is_random_explore" in shard:
        order = np.flatnonzero(~shard["is_random_explore"]).astype(np.int64)
    else:
        order = np.arange(len(shard["outcomes"]), dtype=np.int64)
    n_total = len(order)
    if shuffle:
        np.random.default_rng(seed).shuffle(order)
    usable = (n_total // (batch_size * world_size)) * (batch_size * world_size) if drop_last else n_total
    if usable == 0:
        return
    chunks: list[np.ndarray] = []
    step_span = batch_size * world_size
    for start in range(0, usable, step_span):
        sub = order[start + rank * batch_size : start + (rank + 1) * batch_size]
        if len(sub) > 0:
            chunks.append(sub)
    if not chunks:
        return

    if pack_workers <= 1:
        for sub in chunks:
            yield pack_minibatch_cpu(shard, sub, config, return_value_valid=True)
        return

    q: queue.Queue[Any] = queue.Queue(maxsize=max(2, prefetch))
    sentinel = object()

    def producer() -> None:
        try:
            with ThreadPoolExecutor(max_workers=pack_workers) as executor:
                pending: list[Future] = []
                for sub in chunks:
                    pending.append(executor.submit(pack_minibatch_cpu, shard, sub, config, return_value_valid=True))
                    if len(pending) >= prefetch:
                        q.put(("ok", pending.pop(0).result()))
                for fut in pending:
                    q.put(("ok", fut.result()))
        except BaseException as exc:  # noqa: BLE001
            q.put(("err", exc))
        finally:
            q.put((sentinel, None))

    thread = threading.Thread(target=producer, daemon=True)
    thread.start()
    while True:
        tag, item = q.get()
        if tag is sentinel:
            break
        if tag == "err":
            raise item
        yield item
    thread.join()


@torch.no_grad()
def _evaluate(
    model: V4Model,
    val_shards: list[Path],
    *,
    pack_sha256: str,
    card_ids_sha256: str,
    batch_size: int,
    max_val_samples: int,
    rank: int,
    world_size: int,
    device: torch.device,
    use_bf16: bool,
    pack_workers: int,
    skip_random_explore: bool = False,
) -> dict[str, float]:
    model.eval()
    sums = torch.zeros(8, dtype=torch.float64, device=device)
    seen = 0
    for shard_path in val_shards:
        if max_val_samples > 0 and seen >= max_val_samples:
            break
        shard = load_v4_shard(shard_path, pack_sha256=pack_sha256, card_ids_sha256=card_ids_sha256)
        for world_cpu, actions_cpu, outcomes_cpu, probs_cpu, valid_cpu in _iter_shard_batches(
            shard,
            batch_size=batch_size,
            rank=rank,
            world_size=world_size,
            seed=0,
            shuffle=False,
            config=model.config,
            pack_workers=pack_workers,
            prefetch=4,
            drop_last=False,
            skip_random_explore=skip_random_explore,
        ):
            world = move_world_batch(world_cpu, device, non_blocking=device.type == "cuda")
            actions = move_action_batch(actions_cpu, device, non_blocking=device.type == "cuda")
            outcomes = outcomes_cpu.to(device, non_blocking=device.type == "cuda")
            teacher_probs = probs_cpu.to(device, non_blocking=device.type == "cuda")
            value_valid = valid_cpu.to(device, non_blocking=device.type == "cuda")
            n = len(outcomes)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                res = compute_v4_bc_loss_from_actions(
                    model,
                    world,
                    actions,
                    outcomes=outcomes,
                    teacher_probs=teacher_probs,
                    label_smoothing=0.0,
                    entropy_coef=0.0,
                    value_weight=1.0,
                    value_valid=value_valid,
                    z_weight=0.0,
                )
            m = res.metrics
            nf = m["non_forced_frames"]
            vv = m.get("value_valid_frames", float(n))
            sums[0] += m["nll"] * n
            sums[1] += m["top1_path_acc"] * n
            sums[2] += m["top1_non_forced_acc"] * nf
            sums[3] += m["v_pub_brier"] * vv
            sums[4] += m["mean_step_entropy"] * n
            sums[5] += float(n)
            sums[6] += float(nf)
            sums[7] += float(vv)
            seen += n * world_size
            if max_val_samples > 0 and seen >= max_val_samples:
                break

    if dist.is_available() and dist.is_initialized() and world_size > 1:
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    total = max(float(sums[5].item()), 1.0)
    total_nf = max(float(sums[6].item()), 1.0)
    total_vv = max(float(sums[7].item()), 1.0)
    return {
        "val_samples": int(sums[5].item()),
        "val_non_forced_samples": int(sums[6].item()),
        "val_value_valid_samples": int(sums[7].item()),
        "val_nll": float(sums[0].item() / total),
        "val_top1_path": float(sums[1].item() / total),
        "val_top1_non_forced": float(sums[2].item() / total_nf),
        "val_v_pub_brier": float(sums[3].item() / total_vv),
        "val_entropy": float(sums[4].item() / total),
    }


def parse_args() -> argparse.Namespace:
    """解析 Stage 1 V4 BC 训练参数"""
    cli = argparse.ArgumentParser(description="Stage 1 V4 高熵 BC 多卡训练脚本")
    cli.add_argument("--data-dir", type=Path, required=True, help="V4 shard_*.npz 所在目录")
    cli.add_argument("--out-dir", type=Path, required=True, help="权重、日志与摘要输出目录")
    cli.add_argument("--pack", type=Path, required=True, help="V136 .tcgpak 路径")
    cli.add_argument(
        "--decks", type=Path, default=ROOT / "tcg_database/games/riftbound/decks/tournament", help="赛事构筑目录"
    )
    cli.add_argument("--embeddings", type=Path, help="BGE-M3 外置卡文 .safetensors 路径")
    cli.add_argument("--tier", choices=("tiny", "base", "large"), default="base", help="V4 模型容量档位")
    cli.add_argument("--no-thermometer", action="store_true", help="消融：关闭温度计编码")
    cli.add_argument("--no-film", action="store_true", help="消融：关闭动态 FiLM")
    cli.add_argument("--card-id-dropout", type=float, default=0.1, help="训练期卡牌 ID 嵌入整卡丢弃率")
    cli.add_argument(
        "--value-head-residual-dim",
        type=int,
        default=0,
        help="公开价值头规范化宽残差旁路隐层宽度（0 关闭，推荐 128）",
    )
    cli.add_argument("--max-shards", type=int, help="限制使用的最大分片数（如 108 做 Gate 1 快速对照）")
    cli.add_argument("--val-ratio", type=float, default=0.05, help="按分片留出的验证集比例")
    cli.add_argument("--max-val-samples", type=int, default=65536, help="每次验证最多评估的全局样本数")
    cli.add_argument("--epochs", type=int, default=2, help="训练轮数（软目标推荐 2-3 轮）")
    cli.add_argument("--shuffle-shards", type=int, default=6, help="每组联合混洗的分片数（打破单分片相关）")
    cli.add_argument("--skip-random-explore", action="store_true", help="是否跳过 ε 随机探索帧")
    cli.add_argument("--batch-size", type=int, default=128, help="每卡单步批大小")
    cli.add_argument("--lr", type=float, default=3e-4, help="峰值学习率")
    cli.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减")
    cli.add_argument("--warmup-frac", type=float, default=0.05, help="线性预热步数比例")
    cli.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine 退火最低学习率比例")
    cli.add_argument("--label-smoothing", type=float, default=0.0, help="多候选步均匀平滑系数（软教师默认 0.0）")
    cli.add_argument("--entropy-coef", type=float, default=0.0, help="策略熵正则系数（软教师默认 0.0）")
    cli.add_argument("--value-weight", type=float, default=0.25, help="公开胜率 BCE 权重（抑制单组价值背题）")
    cli.add_argument("--value-smoothing", type=float, default=0.04, help="训练期公开胜率目标轻度平滑系数")
    cli.add_argument(
        "--value-subsample", type=float, default=0.125, help="每步参与公开价值反传的帧采样比例（稀释单局 200 帧重复）"
    )
    cli.add_argument("--value-lr-scale", type=float, default=0.25, help="公开价值头相对主干的独立学习率缩放系数")
    cli.add_argument("--value-weight-decay", type=float, default=1e-2, help="公开价值头独立权重衰减")
    cli.add_argument("--z-weight", type=float, default=1e-4, help="配分函数平方正则权重")
    cli.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪范数上限")
    cli.add_argument("--pack-workers", type=int, default=4, help="CPU 后台分桶打包线程数")
    cli.add_argument("--checkpoint-every-steps", type=int, default=500, help="周期保存完整续训断点的步数间隔")
    cli.add_argument("--log-interval", type=int, default=20, help="控制台与 JSONL 日志记录间隔步数")
    cli.add_argument("--resume", type=Path, help="从已有 stage1_bc.pt 续训")
    cli.add_argument("--bf16", action="store_true", help="开启 CUDA BF16 混合精度（默认在 CUDA 上推荐开启）")
    cli.add_argument("--compile", action="store_true", help="开启 PyTorch Inductor 整图编译")
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_argument("--seed", type=int, default=20261210)
    args = cli.parse_args()
    if (
        min(
            args.epochs,
            args.shuffle_shards,
            args.batch_size,
            args.checkpoint_every_steps,
            args.log_interval,
            args.pack_workers,
        )
        < 1
    ):
        cli.error(
            "epochs, shuffle-shards, batch-size, checkpoint-every-steps, log-interval and pack-workers must be positive"
        )
    if not 0.0 <= args.val_ratio < 0.5:
        cli.error("val-ratio must be in [0, 0.5)")
    if not 0.0 < args.value_subsample <= 1.0 or not 0.0 <= args.value_smoothing < 0.5 or args.value_lr_scale <= 0.0:
        cli.error("invalid value-subsample, value-smoothing or value-lr-scale")
    if args.value_head_residual_dim < 0:
        cli.error("value-head-residual-dim must be non-negative")
    return args


def _save_full_checkpoint(
    path: Path,
    *,
    model: V4Model,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    shard_cursor: int,
    global_step: int,
    total_samples: int,
    metadata: dict[str, str],
    tier: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "feat_abi_version": "feat4",
            "tier": tier,
            "model_config": asdict(model.config),
            **metadata,
            "epoch": epoch,
            "shard_cursor": shard_cursor,
            "group_cursor": shard_cursor,
            "global_step": global_step,
            "total_samples": total_samples,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        tmp,
    )
    os.replace(tmp, path)


def main() -> None:
    """运行多卡分片流式 V4 Stage 1 BC 训练并导出推理权重与留出评估摘要"""
    args = parse_args()
    rank, _local_rank, world_size, device = _init_dist(args.device)
    try:
        use_bf16 = bool(args.bf16 and device.type == "cuda")
        torch.manual_seed(args.seed + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + rank)
            torch.set_float32_matmul_precision("high")
        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        ext = bridge(training=False)
        pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True)
        card_ids = list(pool.card_ids)
        struct = pool.card_struct_features()
        table = load_aligned_card_features(card_ids, args.embeddings, struct_features=struct, fallback_emb_dim=1024)
        pack_sha256 = _sha256_file(args.pack)
        card_ids_sha256 = compute_card_ids_sha256(card_ids)
        embedding_sha256 = (
            table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
        )
        metadata = {"card_ids_sha256": card_ids_sha256, "embedding_sha256": embedding_sha256}

        cfg = _build_config(
            args.tier,
            no_thermometer=args.no_thermometer,
            no_film=args.no_film,
            card_id_dropout=args.card_id_dropout,
            value_head_residual_dim=args.value_head_residual_dim,
        )
        model = V4Model(cfg, table).to(device)
        value_params = [p for name, p in model.named_parameters() if name.startswith("encoder.value_head.")]
        base_params = [p for name, p in model.named_parameters() if not name.startswith("encoder.value_head.")]
        optimizer = torch.optim.AdamW(
            [
                {"params": base_params, "lr": args.lr, "weight_decay": args.weight_decay, "lr_scale": 1.0},
                {
                    "params": value_params,
                    "lr": args.lr * args.value_lr_scale,
                    "weight_decay": args.value_weight_decay,
                    "lr_scale": args.value_lr_scale,
                },
            ]
        )

        start_epoch = 0
        start_group_cursor = 0
        global_step = 0
        total_samples = 0
        if args.resume is not None:
            ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
            if ckpt.get("feat_abi_version") != "feat4" or ckpt.get("card_ids_sha256") != card_ids_sha256:
                raise ValueError("resume checkpoint ABI or card_ids_sha256 mismatch")
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            start_epoch = int(ckpt.get("epoch", 0))
            start_group_cursor = int(ckpt.get("group_cursor", ckpt.get("shard_cursor", 0)))
            global_step = int(ckpt.get("global_step", 0))
            total_samples = int(ckpt.get("total_samples", 0))

        _broadcast_parameters(model)
        if args.compile:
            model.enable_compile()

        all_shards = _discover_shards(args.data_dir, args.max_shards)
        n_val = (
            max(1, int(round(len(all_shards) * args.val_ratio))) if args.val_ratio > 0 and len(all_shards) >= 2 else 0
        )
        val_shards = all_shards[-n_val:] if n_val > 0 else []
        train_shards = all_shards[:-n_val] if n_val > 0 else all_shards

        # 用首个训练分片快速估算总更新步数，构造平滑 Warmup + Cosine 学习率曲线。
        probe = load_v4_shard(train_shards[0], pack_sha256=pack_sha256, card_ids_sha256=card_ids_sha256)
        probe_n = (
            int((~probe["is_random_explore"]).sum())
            if args.skip_random_explore and "is_random_explore" in probe
            else len(probe["outcomes"])
        )
        est_steps_per_shard = max(1e-6, probe_n / (args.batch_size * world_size))
        est_total_steps = max(1, int(round(est_steps_per_shard * len(train_shards) * args.epochs)))
        del probe

        num_params = sum(p.numel() for p in model.parameters())
        if rank == 0:
            print(
                f"[V4-BC] tier={args.tier} params={num_params:,} world_size={world_size} "
                f"bf16={use_bf16} compile={args.compile} train_shards={len(train_shards)} "
                f"val_shards={len(val_shards)} shuffle_shards={args.shuffle_shards} "
                f"epochs={args.epochs} est_steps={est_total_steps}",
                flush=True,
            )

        metrics_path = args.out_dir / "metrics.jsonl"
        ckpt_path = args.out_dir / "stage1_bc.pt"
        inf_path = args.out_dir / "stage1_bc.inference.safetensors"
        best_inf_path = args.out_dir / "stage1_bc_best.inference.safetensors"
        best_val_nll = float("inf")
        best_epoch = 0
        t_start = time.perf_counter()
        window_t = t_start
        window_samples = 0
        epoch_summaries: list[dict[str, Any]] = []

        for epoch in range(start_epoch, args.epochs):
            epoch_order = list(range(len(train_shards)))
            random.Random(args.seed + epoch * 9973).shuffle(epoch_order)
            groups = [epoch_order[i : i + args.shuffle_shards] for i in range(0, len(epoch_order), args.shuffle_shards)]
            cursor_start = start_group_cursor if epoch == start_epoch else 0
            model.train()

            with ThreadPoolExecutor(max_workers=1) as shard_loader:
                next_fut: Future | None = None
                if cursor_start < len(groups):
                    next_fut = shard_loader.submit(
                        _load_and_merge_group,
                        train_shards,
                        groups[cursor_start],
                        pack_sha256=pack_sha256,
                        card_ids_sha256=card_ids_sha256,
                    )

                for cursor in range(cursor_start, len(groups)):
                    assert next_fut is not None
                    shard = next_fut.result()
                    if cursor + 1 < len(groups):
                        next_fut = shard_loader.submit(
                            _load_and_merge_group,
                            train_shards,
                            groups[cursor + 1],
                            pack_sha256=pack_sha256,
                            card_ids_sha256=card_ids_sha256,
                        )
                    else:
                        next_fut = None

                    for world_cpu, actions_cpu, outcomes_cpu, probs_cpu, valid_cpu in _iter_shard_batches(
                        shard,
                        batch_size=args.batch_size,
                        rank=rank,
                        world_size=world_size,
                        seed=args.seed + epoch * 100_003 + cursor,
                        shuffle=True,
                        config=cfg,
                        pack_workers=args.pack_workers,
                        prefetch=max(4, args.pack_workers * 2),
                        drop_last=world_size > 1,
                        skip_random_explore=args.skip_random_explore,
                    ):
                        lr = _make_lr(global_step, est_total_steps, args.lr, args.warmup_frac, args.min_lr_ratio)
                        for group in optimizer.param_groups:
                            group["lr"] = lr * float(group.get("lr_scale", 1.0))

                        world = move_world_batch(world_cpu, device, non_blocking=device.type == "cuda")
                        actions = move_action_batch(actions_cpu, device, non_blocking=device.type == "cuda")
                        outcomes = outcomes_cpu.to(device, non_blocking=device.type == "cuda")
                        teacher_probs = probs_cpu.to(device, non_blocking=device.type == "cuda")
                        value_valid = valid_cpu.to(device, non_blocking=device.type == "cuda")
                        has_partial = not bool(value_valid.all())
                        if args.value_subsample < 1.0:
                            valid_idx = torch.nonzero(value_valid, as_tuple=False).squeeze(-1)
                            value_mask = torch.zeros(len(outcomes), dtype=torch.bool, device=device)
                            if len(valid_idx) > 0:
                                n_keep = max(1, int(round(len(valid_idx) * args.value_subsample)))
                                perm = torch.randperm(len(valid_idx), device=device)[:n_keep]
                                value_mask[valid_idx[perm]] = True
                        elif has_partial:
                            value_mask = value_valid
                        else:
                            value_mask = None

                        optimizer.zero_grad(set_to_none=True)
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            loss_out = compute_v4_bc_loss_from_actions(
                                model,
                                world,
                                actions,
                                outcomes=outcomes,
                                teacher_probs=teacher_probs,
                                label_smoothing=args.label_smoothing,
                                entropy_coef=args.entropy_coef,
                                value_weight=args.value_weight,
                                value_smoothing=args.value_smoothing,
                                value_mask=value_mask,
                                value_valid=value_valid if has_partial else None,
                                z_weight=args.z_weight,
                            )
                        loss_out.loss.backward()
                        _sync_distributed_grads(model)
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                        )
                        optimizer.step()

                        step_samples = len(outcomes) * world_size
                        global_step += 1
                        total_samples += step_samples
                        window_samples += step_samples

                        if global_step % args.log_interval == 0:
                            now = time.perf_counter()
                            sps = window_samples / max(now - window_t, 1e-6)
                            window_t = now
                            window_samples = 0
                            if rank == 0:
                                peak_vram = (
                                    torch.cuda.max_memory_allocated(device) / (1024**3)
                                    if device.type == "cuda"
                                    else 0.0
                                )
                                row = {
                                    "epoch": epoch + 1,
                                    "group": cursor + 1,
                                    "groups_total": len(groups),
                                    "step": global_step,
                                    "total_samples": total_samples,
                                    "lr": lr,
                                    "grad_norm": grad_norm,
                                    "samples_per_sec": round(sps, 1),
                                    "peak_vram_gb": round(peak_vram, 2),
                                    **{k: round(v, 5) for k, v in loss_out.metrics.items()},
                                }
                                with metrics_path.open("a", encoding="utf-8") as mf:
                                    mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                                print(
                                    f"[V4-BC e{epoch + 1} grp{cursor + 1}/{len(groups)} step={global_step}] "
                                    f"loss={row['loss']:.4f} nll={row['nll']:.4f} "
                                    f"top1_nf={row['top1_non_forced_acc']:.3f} "
                                    f"brier={row['v_pub_brier']:.4f} ent={row['mean_step_entropy']:.3f} "
                                    f"sps={row['samples_per_sec']:.0f} vram={peak_vram:.2f}G lr={lr:.2e}",
                                    flush=True,
                                )

                        if global_step % args.checkpoint_every_steps == 0 and rank == 0:
                            _save_full_checkpoint(
                                ckpt_path,
                                model=model,
                                optimizer=optimizer,
                                epoch=epoch,
                                shard_cursor=cursor,
                                global_step=global_step,
                                total_samples=total_samples,
                                metadata=metadata,
                                tier=args.tier,
                            )
                            save_v4_inference_safetensors(
                                inf_path,
                                model,
                                card_ids=card_ids,
                                **metadata,
                            )

            val_metrics = (
                _evaluate(
                    model,
                    val_shards,
                    pack_sha256=pack_sha256,
                    card_ids_sha256=card_ids_sha256,
                    batch_size=args.batch_size,
                    max_val_samples=args.max_val_samples,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    use_bf16=use_bf16,
                    pack_workers=args.pack_workers,
                    skip_random_explore=args.skip_random_explore,
                )
                if val_shards
                else {}
            )
            if rank == 0:
                _save_full_checkpoint(
                    ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch + 1,
                    shard_cursor=0,
                    global_step=global_step,
                    total_samples=total_samples,
                    metadata=metadata,
                    tier=args.tier,
                )
                ep_inf_path = args.out_dir / f"stage1_bc_e{epoch + 1}.inference.safetensors"
                save_v4_inference_safetensors(ep_inf_path, model, card_ids=card_ids, **metadata)
                save_v4_inference_safetensors(inf_path, model, card_ids=card_ids, **metadata)
                cur_nll = float(val_metrics.get("val_nll", float("inf")))
                if not val_metrics or cur_nll < best_val_nll:
                    best_val_nll = cur_nll
                    best_epoch = epoch + 1
                    save_v4_inference_safetensors(best_inf_path, model, card_ids=card_ids, **metadata)
                ep_summary = {
                    "epoch": epoch + 1,
                    "step": global_step,
                    "total_samples": total_samples,
                    "inference_weights": str(ep_inf_path),
                    **val_metrics,
                }
                epoch_summaries.append(ep_summary)
                print(f"[V4-BC Epoch {epoch + 1} Done] {json.dumps(ep_summary, ensure_ascii=False)}", flush=True)
            if world_size > 1:
                dist.barrier()

        if rank == 0:
            elapsed = time.perf_counter() - t_start
            summary = {
                "feat_abi_version": "feat4",
                "tier": args.tier,
                "parameters": num_params,
                "world_size": world_size,
                "bf16": use_bf16,
                "compile": args.compile,
                "train_shards": len(train_shards),
                "val_shards": len(val_shards),
                "shuffle_shards": args.shuffle_shards,
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "global_step": global_step,
                "total_samples": total_samples,
                "elapsed_seconds": round(elapsed, 2),
                "avg_samples_per_sec": round(total_samples / max(elapsed, 1e-6), 1),
                "checkpoint": str(ckpt_path),
                "inference_weights": str(inf_path),
                "best_inference_weights": str(best_inf_path),
                "pack_sha256": pack_sha256,
                **metadata,
                "epoch_summaries": epoch_summaries,
                **(epoch_summaries[-1] if epoch_summaries else {}),
            }
            (args.out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"[V4-BC Complete] elapsed={elapsed:.1f}s avg_sps={summary['avg_samples_per_sec']:.0f}", flush=True)
    finally:
        _cleanup_dist()


if __name__ == "__main__":
    main()
