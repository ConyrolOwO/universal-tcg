"""Stage 3 ExIt 全四形态搜索策略蒸馏与公开价值终局重校准训练"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist
from safetensors import safe_open

from tcg_ai.common.cli.flat import bridge
from tcg_ai.common.cli.flat.train_stage1_bc import _discover_shards, _mixed_batch
from tcg_ai.common.cli.sampling import (
    AI_ROOT,
    ALLOC_KEYS,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    PUB_KEYS,
    SET_KEYS,
    append_jsonl,
    build_allocate_decisions,
    build_pointer_decisions,
    capture_rng_state,
    cleanup_distributed,
    init_distributed,
    load_card_table,
    load_warmstart_public_net,
    make_artifact_metadata,
    make_lr_scheduler,
    restore_rng_state,
    save_checkpoint,
    save_json,
)
from tcg_ai.common.features.contracts import (
    ArtifactAbiMetadata,
    ChoiceSchemaKind,
    ModelConfig,
    PublicObsBatch,
    save_inference_safetensors,
    validate_abi_metadata,
)
from tcg_ai.common.models.graph_policy.network import TcgPolicyValueNet
from tcg_ai.common.training.distillation.exit_distill import (
    ExitDistillConfig,
    ExitDistiller,
    compute_exit_loss,
    signed_to_prob,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from tcg_ai.common.features.card_table import CardFeatureTable
    from tcg_ai.common.training.rollout.runner import AllocateDecisions, PointerDecisions

SHARD_ABI_KEYS = ("feat_abi_version", "pack_sha256", "card_ids_sha256")
EXIT_KEYS = ("search_policy", "search_policy_valid", "outcome", "search_value")
TRAIN_METRICS = (
    "total",
    "policy",
    "option_ce",
    "set_nll",
    "ordered_nll",
    "allocate_nll",
    "v_bce",
    "aux_search_bce",
    "belief_kl",
    "entropy",
)
ECE_NUM_BINS = 10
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


def _validate_shard_header(data: np.lib.npyio.NpzFile, path: Path, abi: ArtifactAbiMetadata) -> None:
    for key in SHARD_ABI_KEYS:
        if key not in data or data[key].shape != () or data[key].item() != getattr(abi, key):
            raise ValueError(f"{path} 的分片 ABI {key} 与当前训练资产不符")


def _load_shard(path: Path, abi: ArtifactAbiMetadata) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        _validate_shard_header(data, path, abi)
        required = (*PUB_KEYS, *ALLOC_KEYS, *EXIT_KEYS, *SET_KEYS)
        if missing := set(required).difference(data.files):
            raise ValueError(f"{path} 缺少 Stage 3 feat3 监督列 {sorted(missing)}")
        if data["search_policy"].dtype != np.float32:
            raise ValueError(f"{path} 的 search_policy 必须为 float32，实际为 {data['search_policy'].dtype}")
        arrays = {key: data[key] for key in required}
        n = len(arrays["outcome"])
        arrays["outcome_valid"] = (
            data["outcome_valid"].astype(bool) if "outcome_valid" in data else np.ones(n, dtype=bool)
        )
        arrays["pointer_is_ordered"] = (
            data["pointer_is_ordered"].astype(bool)
            if "pointer_is_ordered" in data
            else (arrays["choice_schema_kind"] == ChoiceSchemaKind.ORDERED)
        )
        if "teacher_alloc_target" in data:
            arrays["teacher_alloc_target"] = data["teacher_alloc_target"]
            arrays["search_allocate_valid"] = (
                data["search_allocate_valid"].astype(bool)
                if "search_allocate_valid" in data
                else (arrays["choice_schema_kind"] == ChoiceSchemaKind.ALLOCATE)
            )
        arrays["search_best_option"] = (
            data["search_best_option"] if "search_best_option" in data else np.full(n, -1, dtype=np.int16)
        )
    return arrays


def _load_group(paths: list[Path], group: np.ndarray, abi: ArtifactAbiMetadata) -> list[dict[str, np.ndarray]]:
    return [_load_shard(paths[int(shard_id)], abi) for shard_id in group]


def _prefetched_groups(
    paths: list[Path], groups: list[np.ndarray], abi: ArtifactAbiMetadata, *, enabled: bool
) -> Iterator[list[dict[str, np.ndarray]]]:
    """在训练当前混洗组时解压下一组，保持至多两组缓冲"""
    if not enabled or len(groups) < 2:
        for group in groups:
            yield _load_group(paths, group, abi)
        return
    with ThreadPoolExecutor(max_workers=1) as loader:
        pending = loader.submit(_load_group, paths, groups[0], abi)
        for index in range(len(groups)):
            loaded = pending.result()
            if index + 1 < len(groups):
                pending = loader.submit(_load_group, paths, groups[index + 1], abi)
            yield loaded
            del loaded


def _epoch_groups(
    shard_count: int, shuffle_shards: int, seed: int, epoch: int
) -> tuple[np.random.Generator, list[np.ndarray]]:
    rng = np.random.default_rng(seed + epoch * 9973)
    order = rng.permutation(shard_count)
    return rng, [order[i : i + shuffle_shards] for i in range(0, shard_count, shuffle_shards)]


def _shard_sizes(paths: list[Path], abi: ArtifactAbiMetadata) -> np.ndarray:
    sizes: list[int] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            _validate_shard_header(data, path, abi)
            size = len(data["outcome"])
        if not size:
            raise ValueError(f"空训练分片：{path}")
        sizes.append(size)
    return np.asarray(sizes, dtype=np.int64)


def _batch_from_arrays(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
) -> tuple[
    tuple[PublicObsBatch, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    torch.Tensor,
    PointerDecisions | None,
    AllocateDecisions | None,
]:
    raw = {key: arrays[key][indices] for key in (*PUB_KEYS, *ALLOC_KEYS)}
    pub = PublicObsBatch.from_bridge_dict(raw, device=device)
    batch = (
        pub,
        torch.as_tensor(arrays["search_policy"][indices], dtype=torch.float32, device=device),
        torch.as_tensor(arrays["search_policy_valid"][indices], dtype=torch.bool, device=device),
        torch.as_tensor(arrays["outcome"][indices], dtype=torch.float32, device=device),
        torch.as_tensor(arrays["search_value"][indices], dtype=torch.float32, device=device),
    )
    outcome_valid = torch.as_tensor(arrays["outcome_valid"][indices], dtype=torch.bool, device=device)
    return (
        batch,
        outcome_valid,
        build_pointer_decisions(arrays, indices, device),
        build_allocate_decisions(arrays, indices, device),
    )


@torch.no_grad()
def _validate(
    distiller: ExitDistiller,
    config: ExitDistillConfig,
    paths: list[Path],
    batch_size: int,
    device: torch.device,
    abi: ArtifactAbiMetadata,
) -> dict[str, MetricValue]:
    distiller.net.eval()
    n_rows = n_option = n_set = n_ordered = n_allocate = n_value = n_decisive = 0
    sums = torch.zeros(14, dtype=torch.float64, device=device)
    top1_counts = torch.zeros(2, dtype=torch.int64, device=device)
    ece_counts = torch.zeros(ECE_NUM_BINS, dtype=torch.float64, device=device)
    ece_prob_sums = torch.zeros(ECE_NUM_BINS, dtype=torch.float64, device=device)
    ece_target_sums = torch.zeros(ECE_NUM_BINS, dtype=torch.float64, device=device)

    for path in paths:
        arrays = _load_shard(path, abi)
        for start in range(0, len(arrays["outcome"]), batch_size):
            idx = np.arange(start, min(start + batch_size, len(arrays["outcome"])))
            batch, outcome_valid, pointers, allocates = _batch_from_arrays(arrays, idx, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = compute_exit_loss(
                    distiller.net,
                    distiller.anchor_net,
                    *batch,
                    outcome_valid=outcome_valid,
                    config=config,
                    pointer_decisions=pointers,
                    allocate_decisions=allocates,
                    sync_ddp_counts=False,
                )

            pub, _, policy_valid, raw_outcome, _ = batch
            valid_val = (~pub.done) & outcome_valid
            pred_v = loss.v_pred.double()
            pred_p = loss.v_prob.double()
            target_v = raw_outcome.double()
            target_p = signed_to_prob(raw_outcome).double()

            if valid_val.any():
                pv = pred_v[valid_val]
                tv = target_v[valid_val]
                pp = pred_p[valid_val]
                tp = target_p[valid_val]
                decisive = tv != 0.0
                n_decisive += int(decisive.sum().item())
                bins = (pp * ECE_NUM_BINS).floor().long().clamp(0, ECE_NUM_BINS - 1)
                ece_counts.scatter_add_(0, bins, torch.ones_like(pp))
                ece_prob_sums.scatter_add_(0, bins, pp)
                ece_target_sums.scatter_add_(0, bins, tp)
                sq_err_v = (pv - tv).square().sum()
                brier_sum = (pp - tp).square().sum()
                x_sum, y_sum = pv.sum(), tv.sum()
                xx_sum, yy_sum, xy_sum = pv.square().sum(), tv.square().sum(), (pv * tv).sum()
                sign_correct = ((pv.sign() == tv) & decisive).sum().double()
            else:
                z64 = sums.new_zeros(())
                sq_err_v = brier_sum = x_sum = y_sum = xx_sum = yy_sum = xy_sum = sign_correct = z64

            best_option = torch.as_tensor(arrays["search_best_option"][idx], dtype=torch.long, device=device)
            safe_option = best_option.clamp(0, pub.cand_mask.size(-1) - 1)
            top1_mask = (
                (~pub.done)
                & policy_valid
                & (pub.choice_schema_kind == ChoiceSchemaKind.OPTION)
                & (best_option == safe_option)
                & pub.cand_mask.gather(1, safe_option[:, None]).squeeze(1)
            )
            greedy = loss.option_logits.masked_fill(~pub.cand_mask, -torch.inf).argmax(dim=-1)
            top1_counts += torch.stack(((top1_mask & (greedy == best_option)).sum(), top1_mask.sum()))

            sums += torch.stack(
                (
                    loss.policy_kl.double() * loss.option_count,
                    loss.set_nll.double() * loss.set_count,
                    loss.ordered_nll.double() * loss.ordered_count,
                    loss.allocate_nll.double() * loss.allocate_count,
                    loss.value.double() * loss.value_count,
                    loss.aux_search_value.double() * len(idx),
                    loss.belief_kl.double() * loss.belief_count.double(),
                    loss.belief_count.double(),
                    brier_sum,
                    sq_err_v,
                    x_sum,
                    y_sum,
                    xx_sum,
                    yy_sum,
                )
            )
            # 复用单独累加标量避免张量定长限制。
            if valid_val.any():
                pass
            n_rows += len(idx)
            n_option += loss.option_count
            n_set += loss.set_count
            n_ordered += loss.ordered_count
            n_allocate += loss.allocate_count
            n_value += loss.value_count
            if start == 0 and path == paths[0]:
                corr_xy_sign = torch.zeros(2, dtype=torch.float64, device=device)
            corr_xy_sign += torch.stack((xy_sum, sign_correct))

    if n_rows == 0:
        raise ValueError("留出验证分片没有可用样本")

    (
        policy_kl,
        set_nll,
        ordered_nll,
        allocate_nll,
        v_bce_sum,
        aux_bce_sum,
        belief_kl,
        n_belief,
        brier_total,
        sq_error,
        x,
        y,
        xx,
        yy,
    ) = sums.tolist()
    xy, correct = corr_xy_sign.tolist()
    n_top1_correct, n_top1 = top1_counts.tolist()

    denom_v = max(n_value, 1)
    x_var, y_var = max(xx - x * x / denom_v, 0.0), max(yy - y * y / denom_v, 0.0)
    denominator = math.sqrt(x_var * y_var)
    correlation = (xy - x * y / denom_v) / denominator if (n_value > 0 and denominator > 0.0) else 0.0
    non_empty_bins = ece_counts > 0
    ece = (
        float((ece_prob_sums[non_empty_bins] - ece_target_sums[non_empty_bins]).abs().sum().item()) / denom_v
        if n_value > 0
        else 0.0
    )

    return {
        "val_samples": n_rows,
        "val_outcome_valid_samples": n_value,
        "val_option_samples": n_option,
        "val_set_samples": n_set,
        "val_ordered_samples": n_ordered,
        "val_allocate_samples": n_allocate,
        "val_top1_samples": n_top1,
        "val_top1_agree": n_top1_correct / n_top1 if n_top1 else None,
        "val_v_decisive_samples": n_decisive,
        "val_policy_kl": policy_kl / n_option if n_option else None,
        "val_set_nll": set_nll / n_set if n_set else None,
        "val_ordered_nll": ordered_nll / n_ordered if n_ordered else None,
        "val_allocate_nll": allocate_nll / n_allocate if n_allocate else None,
        "val_belief_kl": belief_kl / max(n_belief, 1.0),
        "val_v_bce": v_bce_sum / denom_v,
        "val_aux_search_bce": aux_bce_sum / n_rows,
        "val_v_brier": brier_total / denom_v,
        "val_v_ece": ece,
        "val_v_mse": sq_error / denom_v,
        "val_v_corr": min(1.0, max(-1.0, correlation)),
        "val_v_sign_acc": correct / max(n_decisive, 1),
    }


def _validation_score(metrics: dict[str, MetricValue], config: ExitDistillConfig) -> float:
    """按统一有效策略步分母汇总各形态验证损失，并叠加终局校准 BCE

    Args:
        metrics: `_validate` 返回的验证集统计字典。
        config: 当前蒸馏损失权重。

    Returns:
        用于挑选 `best.pt` 的标量验证分（越小越优）。
    """
    total_policy = 0
    weighted_policy = 0.0
    for count_key, metric_key, coef in (
        ("val_option_samples", "val_policy_kl", config.policy_coef),
        ("val_set_samples", "val_set_nll", config.set_coef),
        ("val_ordered_samples", "val_ordered_nll", config.ordered_coef),
        ("val_allocate_samples", "val_allocate_nll", config.allocate_coef),
    ):
        count = int(metrics.get(count_key) or 0)
        value = metrics.get(metric_key)
        if count > 0 and value is not None:
            weighted_policy += coef * float(value) * count
            total_policy += count
    policy_score = weighted_policy / total_policy if total_policy > 0 else 0.0
    valid_outcomes = int(metrics.get("val_outcome_valid_samples") or 0)
    v_bce = metrics.get("val_v_bce")
    if v_bce is None:
        v_mse = float(metrics.get("val_v_mse") or 0.0)
        value_score = v_mse if valid_outcomes > 0 else 0.0
    else:
        value_score = float(v_bce) if valid_outcomes > 0 else 0.0
    return policy_score + config.value_coef * value_score


def _save_training_state(
    out_dir: Path,
    distiller: ExitDistiller,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    progress: _Progress,
    train_sums: list[float],
    layout: dict[str, object],
    abi: ArtifactAbiMetadata,
    *,
    rank: int,
    world_size: int,
    device: torch.device,
    record_best: bool = False,
) -> None:
    distiller.assert_rank_consistency()
    local_rng = capture_rng_state(device)
    rng_states: list[dict[str, Any] | None] = [local_rng]
    if world_size > 1:
        rng_states = [None] * world_size
        dist.all_gather_object(rng_states, local_rng)
    if rank != 0:
        return
    payload = {
        **asdict(progress),
        "stage": "stage3_exit",
        "abi_metadata": asdict(abi),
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


def _restore_metrics(path: Path, source: Path, progress: _Progress) -> None:
    """从已落盘的轮次报告恢复日志，避免从旧断点重跑时重复追加"""
    report = progress.last_report
    last_epoch = int(report.get("epoch") or 0)
    rows: list[dict[str, MetricValue]] = []
    if source.exists():
        for line in source.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if int(row.get("epoch", 0)) < last_epoch:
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
    out_dir: Path,
    resume: Path,
    checkpoint: dict[str, Any],
    progress: _Progress,
    config: ExitDistillConfig,
    abi: ArtifactAbiMetadata,
) -> None:
    src_best, dst_best = resume.parent / "best.pt", out_dir / "best.pt"
    best = None
    if progress.epoch_complete and progress.step == progress.best_step:
        best = checkpoint
    elif progress.best_step and src_best.is_file():
        previous = torch.load(src_best, map_location="cpu", weights_only=True)
        if (
            previous.get("stage") == "stage3_exit"
            and previous.get("layout") == checkpoint["layout"]
            and previous.get("abi_metadata") == asdict(abi)
            and previous.get("step") == progress.best_step
            and previous.get("epoch_complete")
        ):
            best = previous

    best_score, best_step = (
        (math.inf, 0) if best is None else (_validation_score(best["final_val"], config), int(best["step"]))
    )
    if progress.epoch_complete and progress.final_val:
        resumed_score = _validation_score(progress.final_val, config)
        if best is None or resumed_score < best_score:
            best, best_score, best_step = checkpoint, resumed_score, progress.step

    latest = out_dir / "latest.pt"
    changed_best = (progress.best_score, progress.best_step) != (best_score, best_step)
    best_needs_write = best is not None and (
        best is checkpoint or src_best.resolve() != dst_best.resolve() or best.get("best_score") != best_score
    )
    progress.best_score, progress.best_step = best_score, best_step
    checkpoint.update(best_score=best_score, best_step=best_step)
    if resume.resolve() != latest.resolve() or changed_best:
        save_checkpoint(latest, checkpoint)
    if best is not None and best_needs_write:
        best.update(best_score=best_score, best_step=best_step)
        save_checkpoint(dst_best, best)
    _restore_metrics(out_dir / "metrics.jsonl", resume.parent / "metrics.jsonl", progress)


def _export_best(
    checkpoint_path: Path,
    path: Path,
    model_config: ModelConfig,
    card_table: CardFeatureTable,
    abi: ArtifactAbiMetadata,
) -> dict[str, str | int]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    validate_abi_metadata(checkpoint.get("abi_metadata", {}), abi)
    export_net = TcgPolicyValueNet(model_config, card_table)
    export_net.load_state_dict(checkpoint["policy_net"], strict=True)
    save_inference_safetensors(path, export_net, abi)
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        param_count = sum(handle.get_tensor(key).numel() for key in keys)
    return {
        "path": str(path),
        "checkpoint": str(checkpoint_path),
        "tensor_count": len(keys),
        "param_count": int(param_count),
        "feat_abi_version": abi.feat_abi_version,
        "pack_sha256": abi.pack_sha256,
        "card_ids_sha256": abi.card_ids_sha256,
        "embedding_sha256": abi.embedding_sha256,
    }


def parse_args() -> argparse.Namespace:
    """解析 Stage 3 ExIt 蒸馏训练命令行参数

    Returns:
        训练资源、损失系数和断点配置。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="已完成采集的 Stage 3 feat3 分片目录")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v3_tiny.yaml")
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
    parser.add_argument("--warmup-frac", type=float, default=0.05, help="线性学习率预热步数占比")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--policy-coef", type=float, default=1.0)
    parser.add_argument("--set-coef", type=float, default=1.0)
    parser.add_argument("--ordered-coef", type=float, default=1.0)
    parser.add_argument("--allocate-coef", type=float, default=1.0)
    parser.add_argument("--value-coef", type=float, default=1.0)
    parser.add_argument(
        "--search-value-mode",
        choices=("aux_head", "mix_primary"),
        default="aux_head",
        help="搜索价值接入方式（默认 aux_head 走独立辅助头保护主终局头）",
    )
    parser.add_argument("--aux-search-value-coef", type=float, default=0.25)
    parser.add_argument("--search-value-weight", type=float, default=0.0, help="mix_primary 模式下搜索估值混合占比")
    parser.add_argument(
        "--use-aux-search-value-head",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="显式控制是否挂载训练专用的 aux_search_value_head（导出推理权重时自动剥离）",
    )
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
    if args.checkpoint_every_steps < 0 or (args.val_shards is not None and args.val_shards < 1):
        parser.error("--checkpoint-every-steps 不能为负数，--val-shards 必须为正整数")
    if not 0.0 <= args.min_lr <= args.lr or args.lr <= 0.0 or not math.isfinite(args.lr):
        parser.error("学习率必须为有限值，且满足 0 <= --min-lr <= --lr 与 --lr > 0")
    if not 0.0 <= args.warmup_frac < 1.0:
        parser.error("--warmup-frac 必须位于 [0, 1)")
    if args.weight_decay < 0 or args.grad_clip <= 0 or not all(map(math.isfinite, (args.weight_decay, args.grad_clip))):
        parser.error("--weight-decay 必须为有限非负数，--grad-clip 必须为有限正数")
    return args


def _run(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    t_all = time.perf_counter()
    is_main = rank == 0
    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()
    torch.manual_seed(args.seed + rank)

    pool = bridge.RiftboundEnvPool(str(args.pack_path), str(args.decks_dir), 1, enable_privileged=False)
    card_ids = pool.card_ids()
    struct_features = pool.card_struct_features() if hasattr(pool, "card_struct_features") else None
    card_table = load_card_table(card_ids, args.emb_path, struct_features=struct_features)
    del pool

    base_model_config = ModelConfig.from_yaml(args.model_config)
    use_aux_head = (
        bool(args.use_aux_search_value_head)
        if args.use_aux_search_value_head is not None
        else (
            base_model_config.use_aux_search_value_head
            or (args.search_value_mode == "aux_head" and args.aux_search_value_coef > 0.0)
        )
    )
    model_config = replace(base_model_config, use_aux_search_value_head=use_aux_head)
    if args.search_value_mode == "aux_head" and args.aux_search_value_coef > 0.0 and not use_aux_head:
        raise ValueError("启用 aux_head 搜索价值监督时不能关闭 --no-use-aux-search-value-head")
    abi = make_artifact_metadata(model_config, card_table, args.pack_path, card_ids=card_ids)

    paths = _discover_shards(args.data_dir)
    n_val = args.val_shards if args.val_shards is not None else max(1, round(len(paths) * 0.1))
    if n_val >= len(paths):
        raise ValueError(
            f"发现 {len(paths)} 个分片，留出 {n_val} 个验证分片后必须仍有训练分片。"
            "请采集至少两个整局分片，并检查 --val-shards。"
        )
    train_paths, val_paths = paths[:-n_val], paths[-n_val:]
    sizes = _shard_sizes(train_paths, abi)
    config = ExitDistillConfig(
        policy_coef=args.policy_coef,
        set_coef=args.set_coef,
        ordered_coef=args.ordered_coef,
        allocate_coef=args.allocate_coef,
        value_coef=args.value_coef,
        search_value_mode=args.search_value_mode,
        aux_search_value_coef=args.aux_search_value_coef,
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

    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    progress = _Progress()
    if checkpoint is None:
        net = load_warmstart_public_net(model_config, card_table, args.init_weights, device, expected_metadata=abi)
    else:
        validate_abi_metadata(checkpoint.get("abi_metadata", {}), abi)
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
    total_planned_steps = sum(steps for steps, _ in plan)
    scheduler = make_lr_scheduler(distiller.optimizer, total_planned_steps, args.warmup_frac, args.min_lr / args.lr)
    resumed_sums = None
    if checkpoint is not None:
        anchor.load_state_dict(checkpoint["anchor_net"])
        distiller.optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        horizon_extended = False
        for curve in scheduler.lr_lambdas:
            horizon_extended |= curve.total_steps < total_planned_steps
            curve.total_steps = max(curve.total_steps, total_planned_steps)
        if horizon_extended:
            for group, base_lr, curve in zip(
                distiller.optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas, strict=True
            ):
                group["lr"] = base_lr * curve(scheduler.last_epoch)
            scheduler._last_lr = [group["lr"] for group in distiller.optimizer.param_groups]
        rng_state = checkpoint["rank_rng"][rank]
        restore_rng_state(rng_state, device)
        if not progress.epoch_complete:
            resumed_sums = checkpoint["epoch_train_sums"]
        if is_main:
            _restore_outputs(args.out_dir, args.resume, checkpoint, progress, config, abi)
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
        for shards in _prefetched_groups(train_paths, groups, abi, enabled=not args.no_prefetch):
            group_sizes = np.asarray([len(shard["outcome"]) for shard in shards])
            perm = ep_rng.permutation(int(group_sizes.sum()))
            usable = len(perm) // world_size * world_size
            rank_idx = perm[rank:usable:world_size]
            for start in range(0, len(rank_idx), args.batch_size):
                epoch_step += 1
                if epoch_step <= skipped:
                    continue
                arrays = _mixed_batch(shards, group_sizes, rank_idx[start : start + args.batch_size])
                batch, outcome_valid, pointers, allocates = _batch_from_arrays(
                    arrays, np.arange(len(arrays["outcome"])), device
                )
                loss = distiller.step(
                    *batch,
                    outcome_valid=outcome_valid,
                    pointer_decisions=pointers,
                    allocate_decisions=allocates,
                )
                sums += torch.stack(
                    (
                        loss.total,
                        loss.policy,
                        loss.option_ce,
                        loss.set_nll,
                        loss.ordered_nll,
                        loss.allocate_nll,
                        loss.value,
                        loss.aux_search_value,
                        loss.belief_kl,
                        loss.entropy,
                    )
                ).detach()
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
                        abi,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                    )
            del shards

        progress.epoch_complete = True
        totals = _global_train_sums(sums, rank, world_size)
        best = False
        if is_main:
            progress.final_val = _validate(distiller, config, val_paths, args.batch_size, device, abi)
            score = _validation_score(progress.final_val, config)
            if score < progress.best_score:
                progress.best_score, progress.best_step, best = score, progress.step, True
            steps, train_samples = plan[epoch - 1]
            # 反传项乘了 ddp_scale=world_size，全局求和后按 steps * world_size^2 还原批次均值。
            scaled_names = {"total", "policy", "v_bce", "aux_search_bce", "entropy"}
            train_metrics = {
                f"train_{name}": (
                    value / (steps * world_size * world_size) if name in scaled_names else value / (steps * world_size)
                )
                for name, value in zip(TRAIN_METRICS, totals, strict=True)
            }
            progress.last_report = {
                "epoch": epoch,
                "step": progress.step,
                "world_size": world_size,
                "train_shards": len(train_paths),
                "train_samples": train_samples,
                "train_steps": steps,
                "lr": distiller.optimizer.param_groups[0]["lr"],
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
            abi,
            rank=rank,
            world_size=world_size,
            device=device,
            record_best=best,
        )
        if is_main:
            report = progress.last_report
            append_jsonl(args.out_dir / "metrics.jsonl", report)
            top1 = report["val_top1_agree"]
            kl = report["val_policy_kl"]
            top1_display = "n/a" if top1 is None else f"{top1:.4f}"
            kl_display = "n/a" if kl is None else f"{kl:.4f}"
            print(
                f"[Stage3 ExIt][epoch {epoch}/{args.epochs}][step {progress.step}] "
                f"loss={report['train_total']:.4f} KL={kl_display} top1={top1_display} "
                f"brier={report['val_v_brier']:.4f} ece={report['val_v_ece']:.4f} "
                f"v_mse={report['val_v_mse']:.4f} v_sign={report['val_v_sign_acc']:.4f}",
                flush=True,
            )

    if world_size > 1:
        dist.barrier()
    if is_main:
        inference = _export_best(
            args.out_dir / "best.pt",
            args.out_dir / "exit_gen.inference.safetensors",
            model_config,
            card_table,
            abi,
        )
        save_json(
            args.out_dir / "summary.json",
            {
                "abi_metadata": asdict(abi),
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
                "search_value_mode": config.search_value_mode,
                "use_aux_search_value_head": model_config.use_aux_search_value_head,
                "elapsed_seconds": round(time.perf_counter() - t_all, 3),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated(device) / 1024**3, 3)
                if device.type == "cuda"
                else 0.0,
                "final_val": progress.final_val,
                "inference_weights": inference,
            },
        )


def main() -> None:
    """运行公开 ExIt 蒸馏、整片验证与带 feat3 ABI 的推理权重导出"""
    args = parse_args()
    device, rank, _local_rank, world_size = init_distributed(args.device)
    try:
        _run(args, device, rank, world_size)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
