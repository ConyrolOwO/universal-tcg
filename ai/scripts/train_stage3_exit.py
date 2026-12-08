"""Stage 3 ExIt 搜索策略蒸馏与公开价值重校准训练"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import _tcg_ai_bridge as bridge
import numpy as np
import torch
import torch.distributed as dist
from _common import (
    AI_ROOT,
    ALLOC_KEYS,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    PUB_KEYS,
    SET_KEYS,
    append_jsonl,
    build_set_decisions,
    cleanup_distributed,
    init_distributed,
    load_card_table,
    load_public_net_from_weights,
    save_checkpoint,
    save_json,
)
from safetensors.torch import save_file
from train_stage1_bc import _discover_shards, _mixed_batch

from tcg_ai.contracts import ChoiceSchemaKind, ModelConfig, PublicObsBatch
from tcg_ai.model.network import TcgPolicyValueNet
from tcg_ai.training.exit_distill import ExitDistillConfig, ExitDistiller, compute_exit_loss

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from tcg_ai.training.runner import SetDecisions

EXIT_KEYS = ("search_policy", "search_policy_valid", "outcome", "search_value")
TRAIN_METRICS = ("total", "policy", "set_nll", "v_mse", "belief_kl", "entropy")
MetricValue = float | int | None


@dataclass
class _Progress:
    epoch: int = 0
    epoch_step: int = 0
    step: int = 0
    epoch_complete: bool = True
    best_score: float = math.inf
    best_step: int = 0
    final_val: dict[str, MetricValue] = field(default_factory=dict)
    last_report: dict[str, MetricValue] = field(default_factory=dict)


def _load_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        arrays = {key: data[key] for key in (*PUB_KEYS, *EXIT_KEYS, *SET_KEYS)}
        arrays.update({key: data[key] for key in ALLOC_KEYS if key in data})
        if "search_best_option" in data:
            arrays["search_best_option"] = data["search_best_option"]
        else:
            arrays["search_best_option"] = np.full(len(arrays["outcome"]), -1, dtype=np.int16)
    n = len(arrays["outcome"])
    arrays.setdefault("choice_alloc_min_each", np.zeros(n, dtype=np.uint16))
    arrays.setdefault("choice_alloc_max_each", arrays["choice_budget"])
    arrays.setdefault("choice_alloc_allow_unused", np.zeros(n, dtype=bool))
    return arrays


def _load_group(paths: list[Path], group: np.ndarray) -> list[dict[str, np.ndarray]]:
    return [_load_shard(paths[int(shard_id)]) for shard_id in group]


def _prefetched_groups(
    paths: list[Path], groups: list[np.ndarray], *, enabled: bool
) -> Iterator[list[dict[str, np.ndarray]]]:
    """在训练当前混洗组时解压下一组，保持至多两组缓冲"""
    if not enabled or len(groups) < 2:
        for group in groups:
            yield _load_group(paths, group)
        return
    with ThreadPoolExecutor(max_workers=1) as loader:
        pending = loader.submit(_load_group, paths, groups[0])
        for index in range(len(groups)):
            loaded = pending.result()
            if index + 1 < len(groups):
                pending = loader.submit(_load_group, paths, groups[index + 1])
            yield loaded
            del loaded


def _epoch_groups(
    shard_count: int, shuffle_shards: int, seed: int, epoch: int
) -> tuple[np.random.Generator, list[np.ndarray]]:
    rng = np.random.default_rng(seed + epoch * 9973)
    order = rng.permutation(shard_count)
    return rng, [order[i : i + shuffle_shards] for i in range(0, shard_count, shuffle_shards)]


def _shard_sizes(paths: list[Path]) -> np.ndarray:
    sizes: list[int] = []
    for path in paths:
        with np.load(path) as data:
            size = len(data["outcome"])
        if not size:
            raise ValueError(f"空训练分片：{path}")
        sizes.append(size)
    return np.asarray(sizes, dtype=np.int64)


def _batch_from_arrays(
    arrays: dict[str, np.ndarray], indices: np.ndarray, device: torch.device
) -> tuple[tuple[PublicObsBatch, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], SetDecisions | None]:
    raw = {key: arrays[key][indices] for key in (*PUB_KEYS, *ALLOC_KEYS)}
    pub = PublicObsBatch.from_bridge_dict(raw, device=device)
    batch = (
        pub,
        torch.as_tensor(arrays["search_policy"][indices], dtype=torch.float32, device=device),
        torch.as_tensor(arrays["search_policy_valid"][indices], dtype=torch.bool, device=device),
        torch.as_tensor(arrays["outcome"][indices], dtype=torch.float32, device=device),
        torch.as_tensor(arrays["search_value"][indices], dtype=torch.float32, device=device),
    )
    return batch, build_set_decisions(arrays, indices, device)


@torch.no_grad()
def _validate(
    distiller: ExitDistiller,
    config: ExitDistillConfig,
    paths: list[Path],
    batch_size: int,
    device: torch.device,
) -> dict[str, MetricValue]:
    distiller.net.eval()
    n_rows = n_option = n_set = n_decisive = 0
    # 顺序为 KL、NLL、信念 KL 及有效槽数，后续各项用于终局 MSE、Pearson r 与符号准确率。
    sums = torch.zeros(11, dtype=torch.float64, device=device)
    top1_counts = torch.zeros(2, dtype=torch.int64, device=device)
    for path in paths:
        arrays = _load_shard(path)
        for start in range(0, len(arrays["outcome"]), batch_size):
            idx = np.arange(start, min(start + batch_size, len(arrays["outcome"])))
            batch, decisions = _batch_from_arrays(arrays, idx, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = compute_exit_loss(
                    distiller.net, distiller.anchor_net, *batch, config=config, set_decisions=decisions
                )
            pred = loss.v_pred.double()
            outcome = batch[3].double()
            decisive = outcome != 0.0
            pub, _, policy_valid, _, _ = batch
            best_option = torch.as_tensor(arrays["search_best_option"][idx], dtype=torch.long, device=device)
            safe_option = best_option.clamp(0, pub.cand_mask.size(-1) - 1)
            top1_mask = (
                policy_valid
                & (pub.choice_schema_kind == ChoiceSchemaKind.OPTION)
                & (best_option == safe_option)
                & pub.cand_mask.gather(1, safe_option[:, None]).squeeze(1)
            )
            greedy = loss.option_logits.masked_fill(~pub.cand_mask, -torch.inf).argmax(dim=-1)
            top1_counts += torch.stack(((top1_mask & (greedy == best_option)).sum(), top1_mask.sum()))
            sums += torch.stack(
                (
                    loss.policy_kl * loss.option_count,
                    loss.set_nll * loss.set_count,
                    loss.belief_kl * loss.belief_count,
                    loss.belief_count,
                    (pred - outcome).square().sum(),
                    pred.sum(),
                    outcome.sum(),
                    pred.square().sum(),
                    outcome.square().sum(),
                    (pred * outcome).sum(),
                    ((pred.sign() == outcome) & decisive).sum(),
                )
            )
            n_rows += len(idx)
            n_option += loss.option_count
            n_set += loss.set_count
            n_decisive += int(np.count_nonzero(arrays["outcome"][idx]))
    policy_kl, set_nll, belief_kl, n_belief, sq_error, x, y, xx, yy, xy, correct = sums.tolist()
    n_top1_correct, n_top1 = top1_counts.tolist()
    if n_rows == 0:
        raise ValueError("留出验证分片没有可用样本")
    x_var, y_var = max(xx - x * x / n_rows, 0.0), max(yy - y * y / n_rows, 0.0)
    denominator = math.sqrt(x_var * y_var)
    correlation = (xy - x * y / n_rows) / denominator if denominator else 0.0
    return {
        "val_samples": n_rows,
        "val_option_samples": n_option,
        "val_set_samples": n_set,
        "val_top1_samples": n_top1,
        "val_top1_agree": n_top1_correct / n_top1 if n_top1 else None,
        "val_v_decisive_samples": n_decisive,
        "val_policy_kl": policy_kl / max(n_option, 1),
        "val_set_nll": set_nll / max(n_set, 1),
        "val_belief_kl": belief_kl / max(n_belief, 1),
        "val_v_mse": sq_error / n_rows,
        "val_v_corr": min(1.0, max(-1.0, correlation)),
        "val_v_sign_acc": correct / max(n_decisive, 1),
    }


def _save_training_state(
    out_dir: Path,
    distiller: ExitDistiller,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    progress: _Progress,
    train_sums: list[float],
    layout: dict[str, object],
    *,
    rank: int,
    world_size: int,
    device: torch.device,
    record_best: bool = False,
) -> None:
    distiller.assert_rank_consistency()
    local_rng = {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    rng_states: list[dict[str, torch.Tensor | None] | None] = [local_rng]
    if world_size > 1:
        rng_states = [None] * world_size
        dist.all_gather_object(rng_states, local_rng)
    if rank != 0:
        return
    payload = {
        **asdict(progress),
        "stage": "stage3_exit",
        "layout": layout,
        "policy_net": distiller.net.state_dict(),
        "anchor_net": distiller.anchor_net.state_dict(),
        "optimizer": distiller.optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rank_rng": rng_states,
        "epoch_train_sums": train_sums,
    }
    save_checkpoint(out_dir / "latest.pt", payload)
    if record_best:
        save_checkpoint(out_dir / "best.pt", payload)


def _global_train_sums(sums: torch.Tensor, rank: int, world_size: int) -> list[float]:
    totals = sums.clone()
    if world_size > 1:
        dist.reduce(totals, dst=0)
    return totals.tolist() if rank == 0 else []


def _validation_score(metrics: dict[str, MetricValue], config: ExitDistillConfig) -> float:
    metric, coef = (
        ("val_policy_kl", config.policy_coef) if metrics["val_option_samples"] else ("val_set_nll", config.set_coef)
    )
    policy_loss, value_mse = metrics[metric], metrics["val_v_mse"]
    assert policy_loss is not None and value_mse is not None
    return coef * policy_loss + config.value_coef * value_mse


def _restore_metrics(path: Path, source: Path, progress: _Progress) -> None:
    """从已落盘的轮次报告恢复日志，避免从旧断点重跑时重复追加"""
    report = progress.last_report
    last_epoch = report.get("epoch", 0)
    rows: list[dict[str, MetricValue]] = []
    if source.exists():
        for line in source.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # 写入中被中断的最后一行由断点报告恢复。
            if row["epoch"] < last_epoch:
                rows.append(row)
    if report:
        rows.append(report)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        temporary_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _restore_outputs(
    out_dir: Path, resume: Path, checkpoint: dict[str, Any], progress: _Progress, config: ExitDistillConfig
) -> None:
    src_best, dst_best = resume.parent / "best.pt", out_dir / "best.pt"
    has_legacy_metrics = bool(progress.final_val) and "val_top1_agree" not in progress.final_val
    if has_legacy_metrics:
        for report in (progress.final_val, progress.last_report):
            if report:
                report.update(val_top1_samples=0, val_top1_agree=None)
    best = None
    if progress.epoch_complete and progress.step == progress.best_step:
        best = checkpoint  # latest.pt 已落盘但 best.pt 或日志可能尚未写入。
    elif progress.best_step and src_best.is_file():
        previous = torch.load(src_best, map_location="cpu", weights_only=True)
        if (
            previous.get("stage") == "stage3_exit"
            and previous.get("layout") == checkpoint["layout"]
            and previous.get("step") == progress.best_step
            and previous.get("epoch_complete")
            and progress.best_score in (previous.get("best_score"), _validation_score(previous["final_val"], config))
        ):
            best = previous

    # 旧断点按策略 KL 排名，恢复时用新指标重新比较仍可用的已验证权重。
    best_score, best_step = (
        (math.inf, 0) if best is None else (_validation_score(best["final_val"], config), best["step"])
    )
    if progress.epoch_complete:
        resumed_score = _validation_score(progress.final_val, config)
        if best is None or resumed_score < best_score:
            best, best_score, best_step = checkpoint, resumed_score, progress.step

    latest = out_dir / "latest.pt"
    changed_best = (progress.best_score, progress.best_step) != (best_score, best_step)
    best_needs_write = best is not None and (
        best is checkpoint or src_best.resolve() != dst_best.resolve() or best["best_score"] != best_score
    )
    progress.best_score, progress.best_step = best_score, best_step
    checkpoint.update(best_score=best_score, best_step=best_step)
    if resume.resolve() != latest.resolve() or changed_best or has_legacy_metrics:
        save_checkpoint(latest, checkpoint)
    if best is not None and best_needs_write:
        best.update(best_score=best_score, best_step=best_step)
        save_checkpoint(dst_best, best)
    _restore_metrics(out_dir / "metrics.jsonl", resume.parent / "metrics.jsonl", progress)


def _export_best(checkpoint_path: Path, path: Path) -> dict[str, str | int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    tensors = {key: tensor.detach().contiguous() for key, tensor in checkpoint["policy_net"].items()}
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        save_file(tensors, str(temporary_path))
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return {
        "path": str(path),
        "checkpoint": str(checkpoint_path),
        "tensor_count": len(tensors),
        "param_count": sum(t.numel() for t in tensors.values()),
    }


def parse_args() -> argparse.Namespace:
    """解析 Stage 3 ExIt 蒸馏训练命令行参数

    Returns:
        训练资源、损失系数和断点配置。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="已完成采集的 Stage 3 分片目录")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v2_tiny.yaml")
    parser.add_argument("--init-weights", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None, help="恢复 Stage 3 的 latest.pt 或 best.pt")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=2, help="总训练轮数。恢复时包含已完成轮数")
    parser.add_argument("--batch-size", type=int, default=256, help="每个 rank 的梯度微批大小")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--policy-coef", type=float, default=1.0)
    parser.add_argument("--set-coef", type=float, default=1.0)
    parser.add_argument("--value-coef", type=float, default=1.0)
    parser.add_argument("--search-value-weight", type=float, default=0.25)
    parser.add_argument("--belief-mode", choices=("anchor_kl", "freeze"), default="anchor_kl")
    parser.add_argument("--belief-anchor-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.005)
    parser.add_argument("--val-shards", type=int, default=None, help="留出末尾整片数，默认 10%%（至少 1 片）")
    parser.add_argument("--shuffle-shards", type=int, default=6, help="每个混洗缓冲中的分片数")
    parser.add_argument("--no-prefetch", action="store_true", help="关闭分片组双缓冲预取")
    parser.add_argument("--checkpoint-every-steps", type=int, default=0, help="每 N 步保存 latest.pt，0 表示仅按轮保存")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.shuffle_shards) < 1 or args.seed < 0:
        parser.error("--epochs、--batch-size、--shuffle-shards 必须为正整数，--seed 不能为负数")
    if args.checkpoint_every_steps < 0 or args.val_shards is not None and args.val_shards < 1:
        parser.error("--checkpoint-every-steps 不能为负数，--val-shards 必须为正整数")
    if not 0.0 <= args.min_lr <= args.lr or args.lr <= 0.0 or not math.isfinite(args.lr):
        parser.error("学习率必须为有限值，且满足 0 <= --min-lr <= --lr 与 --lr > 0")
    if args.weight_decay < 0 or args.grad_clip <= 0 or not all(map(math.isfinite, (args.weight_decay, args.grad_clip))):
        parser.error("--weight-decay 必须为有限非负数，--grad-clip 必须为有限正数")
    return args


def _run(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    t_all = time.perf_counter()
    is_main = rank == 0
    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed + rank)
    paths = _discover_shards(args.data_dir)
    n_val = args.val_shards if args.val_shards is not None else max(1, round(len(paths) * 0.1))
    if n_val >= len(paths):
        raise ValueError(
            f"发现 {len(paths)} 个分片，留出 {n_val} 个验证分片后必须仍有训练分片。"
            "请采集至少两个整局分片，并检查 --val-shards。"
        )
    train_paths, val_paths = paths[:-n_val], paths[-n_val:]
    sizes = _shard_sizes(train_paths)
    config = ExitDistillConfig(
        policy_coef=args.policy_coef,
        set_coef=args.set_coef,
        value_coef=args.value_coef,
        search_value_weight=args.search_value_weight,
        belief_mode=args.belief_mode,
        belief_anchor_coef=args.belief_anchor_coef,
        entropy_coef=args.entropy_coef,
    )
    layout = {
        "shards": [path.relative_to(args.data_dir).as_posix() for path in paths],
        "train_shard_sizes": sizes.tolist(),
        "val_shards": n_val,
        "world_size": world_size,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "shuffle_shards": args.shuffle_shards,
        "loss": asdict(config),
    }
    plan: list[tuple[int, int]] = []
    for epoch in range(1, args.epochs + 1):
        _, groups = _epoch_groups(len(train_paths), args.shuffle_shards, args.seed, epoch)
        local_counts = [int(sizes[group].sum()) // world_size for group in groups]
        steps = sum(math.ceil(n / args.batch_size) for n in local_counts)
        if steps == 0:
            raise ValueError("训练混洗组没有足够样本可分配给所有 rank")
        plan.append((steps, sum(local_counts) * world_size))

    pool = bridge.RiftboundEnvPool(str(args.pack_path), str(args.decks_dir), 1, enable_privileged=False)
    card_table = load_card_table(pool.card_ids(), args.emb_path)
    del pool
    model_config = ModelConfig.from_yaml(args.model_config)
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    progress = _Progress()
    if checkpoint is None:
        net = load_public_net_from_weights(model_config, card_table, args.init_weights, device)
    else:
        if checkpoint.get("stage") != "stage3_exit" or checkpoint.get("layout") != layout:
            raise ValueError("Stage 3 断点与当前分片、训练配置或 rank 数不一致")
        net = TcgPolicyValueNet(model_config, card_table).to(device)
        net.load_state_dict(checkpoint["policy_net"])
        progress = _Progress(**{key: checkpoint[key] for key in asdict(progress)})
        if not 1 <= progress.epoch <= args.epochs or not 0 < progress.epoch_step <= plan[progress.epoch - 1][0]:
            raise ValueError("Stage 3 断点的轮数或轮内步数超出当前训练计划")
        if progress.step != sum(steps for steps, _ in plan[: progress.epoch - 1]) + progress.epoch_step or (
            progress.epoch_complete and progress.epoch_step != plan[progress.epoch - 1][0]
        ):
            raise ValueError("Stage 3 断点的全局步数与轮次游标不一致")

    anchor = copy.deepcopy(net).requires_grad_(False).eval()
    distiller = ExitDistiller(
        net, anchor, config=config, lr=args.lr, weight_decay=args.weight_decay, grad_clip=args.grad_clip
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        distiller.optimizer, T_max=sum(steps for steps, _ in plan), eta_min=args.min_lr
    )
    resumed_sums = None
    if checkpoint is not None:
        anchor.load_state_dict(checkpoint["anchor_net"])
        distiller.optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        rng_state = checkpoint["rank_rng"][rank]
        torch.set_rng_state(rng_state["torch"])
        if device.type == "cuda" and rng_state["cuda"] is not None:
            torch.cuda.set_rng_state(rng_state["cuda"], device=device)
        if not progress.epoch_complete:
            resumed_sums = checkpoint["epoch_train_sums"]
        if is_main:
            _restore_outputs(args.out_dir, args.resume, checkpoint, progress, config)
        del checkpoint
    distiller.broadcast_parameters()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    start_epoch = progress.epoch + int(progress.epoch_complete)
    for epoch in range(start_epoch, args.epochs + 1):
        t_epoch = time.perf_counter()
        skipped = progress.epoch_step if epoch == progress.epoch and not progress.epoch_complete else 0
        progress.epoch, progress.epoch_complete = epoch, False
        ep_rng, groups = _epoch_groups(len(train_paths), args.shuffle_shards, args.seed, epoch)
        sums = (
            torch.as_tensor(resumed_sums, dtype=torch.float64, device=device)
            if (is_main and resumed_sums is not None)
            else torch.zeros(len(TRAIN_METRICS), dtype=torch.float64, device=device)
        )
        resumed_sums = None
        epoch_step = 0
        for shards in _prefetched_groups(train_paths, groups, enabled=not args.no_prefetch):
            group_sizes = np.asarray([len(shard["outcome"]) for shard in shards])
            perm = ep_rng.permutation(int(group_sizes.sum()))
            usable = len(perm) // world_size * world_size
            rank_idx = perm[rank:usable:world_size]
            for start in range(0, len(rank_idx), args.batch_size):
                epoch_step += 1
                if epoch_step <= skipped:
                    continue
                arrays = _mixed_batch(shards, group_sizes, rank_idx[start : start + args.batch_size])
                batch, decisions = _batch_from_arrays(arrays, np.arange(len(arrays["outcome"])), device)
                loss = distiller.step(*batch, set_decisions=decisions)
                sums += torch.stack(
                    (loss.total, loss.policy, loss.set_nll, loss.value, loss.belief_kl, loss.entropy)
                ).detach()
                # 延长已恢复的训练时，余下轮次维持原余弦计划的最低学习率。
                if scheduler.last_epoch < scheduler.T_max:
                    scheduler.step()
                progress.epoch_step = epoch_step
                progress.step += 1
                if args.checkpoint_every_steps and progress.step % args.checkpoint_every_steps == 0:
                    totals = _global_train_sums(sums, rank, world_size)
                    _save_training_state(
                        args.out_dir,
                        distiller,
                        scheduler,
                        progress,
                        totals,
                        layout,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                    )
            del shards

        progress.epoch_complete = True
        totals = _global_train_sums(sums, rank, world_size)
        best = False
        if is_main:
            progress.final_val = _validate(distiller, config, val_paths, args.batch_size, device)
            score = _validation_score(progress.final_val, config)
            if score < progress.best_score:
                progress.best_score, progress.best_step, best = score, progress.step, True
            steps, train_samples = plan[epoch - 1]
            train_metrics = {
                f"train_{name}": value / (steps * world_size) for name, value in zip(TRAIN_METRICS, totals, strict=True)
            }
            progress.last_report = {
                "epoch": epoch,
                "step": progress.step,
                "world_size": world_size,
                "train_shards": len(train_paths),
                "train_samples": train_samples,
                "train_steps": steps,
                "lr": scheduler.get_last_lr()[0],
                "elapsed_seconds": round(time.perf_counter() - t_epoch, 3),
                **train_metrics,
                **progress.final_val,
            }
        _save_training_state(
            args.out_dir,
            distiller,
            scheduler,
            progress,
            totals,
            layout,
            rank=rank,
            world_size=world_size,
            device=device,
            record_best=best,
        )
        if is_main:
            report = progress.last_report
            append_jsonl(args.out_dir / "metrics.jsonl", report)
            top1 = report["val_top1_agree"]
            top1_display = "n/a" if top1 is None else f"{top1:.4f}"
            print(
                f"[Stage3 ExIt][epoch {epoch}/{args.epochs}][step {progress.step}] "
                f"loss={report['train_total']:.4f} KL={report['val_policy_kl']:.4f} top1={top1_display} "
                f"v_mse={report['val_v_mse']:.4f} v_corr={report['val_v_corr']:.4f} "
                f"v_sign_acc={report['val_v_sign_acc']:.4f}",
                flush=True,
            )

    if is_main:
        inference = _export_best(args.out_dir / "best.pt", args.out_dir / "exit_gen.inference.safetensors")
        save_json(
            args.out_dir / "summary.json",
            {
                "world_size": world_size,
                "epochs": progress.epoch,
                "total_steps": progress.step,
                "best_step": progress.best_step,
                "best_score": progress.best_score,
                "train_shards": len(train_paths),
                "val_shards": len(val_paths),
                "train_samples_per_epoch": plan[progress.epoch - 1][1],
                "shuffle_shards": args.shuffle_shards,
                "prefetch": not args.no_prefetch,
                "checkpoint_every_steps": args.checkpoint_every_steps,
                "elapsed_seconds": round(time.perf_counter() - t_all, 3),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3)
                if device.type == "cuda"
                else 0.0,
                "final_val": progress.final_val,
                "inference_weights": inference,
            },
        )


def main() -> None:
    """运行公开 ExIt 蒸馏、整片验证与推理权重导出"""
    args = parse_args()
    device, rank, _local_rank, world_size = init_distributed(args.device)
    try:
        _run(args, device, rank, world_size)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
