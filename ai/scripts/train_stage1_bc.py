"""Stage 1 轻度高熵行为克隆（BC）与价值/信念三头预热训练脚本

严格遵循“只破冰、不死学”的防熵坍缩纪律（默认 1–2 epochs、Label Smoothing 0.05、高熵正则 0.02），
每个 epoch 结束后在留出验证集上核算策略熵、Belief ROC-AUC 与特权/公开 Critic Brier 差值，
并导出 Stage 2 续训断点及剥离特权头的纯净 `.safetensors` 推理权重。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import _tcg_ai_bridge as bridge
import numpy as np
import torch
import torch.nn.functional as F
from _common import (
    AI_ROOT,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    PRIV_KEYS,
    PUB_KEYS,
    append_jsonl,
    build_batches_from_arrays,
    compute_binary_roc_auc,
    load_card_table,
    resolve_device,
    save_json,
)

from tcg_ai.contracts import ModelConfig
from tcg_ai.training.runner import TrainingBundle


def _load_shards(data_dir: Path, max_shards: int | None = None) -> dict[str, np.ndarray]:
    """合并加载目录下全部 `shard_*.npz` 分片"""
    paths = sorted(data_dir.glob("shard_*.npz"))
    if not paths:
        raise FileNotFoundError(f"未在 {data_dir} 中找到 shard_*.npz 分片")
    if max_shards is not None:
        paths = paths[:max_shards]

    keys = (*PUB_KEYS, *PRIV_KEYS, "teacher_action", "outcome")
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    for path in paths:
        with np.load(path) as data:
            for k in keys:
                arr = data[k]
                if arr.dtype == np.float16:
                    arr = arr.astype(np.float32)
                buckets[k].append(arr)
    return {k: np.concatenate(v, axis=0) for k, v in buckets.items()}


@torch.no_grad()
def _evaluate_validation(
    bundle: TrainingBundle,
    arrays: dict[str, np.ndarray],
    val_indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """在留出验证集上计算策略准确度、策略熵、Belief ROC-AUC 与双价值头 Brier 指标"""
    bundle.policy_net.eval()
    bundle.priv_critic.eval()
    amp_enabled = device.type == "cuda"

    correct = 0
    total = 0
    entropy_sum = 0.0
    priv_brier_sum = 0.0
    pub_brier_sum = 0.0
    belief_probs_all: list[np.ndarray] = []
    belief_targets_all: list[np.ndarray] = []

    for start in range(0, len(val_indices), batch_size):
        idx = val_indices[start : start + batch_size]
        pub, priv, actions, outcomes = build_batches_from_arrays(arrays, idx, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = bundle.policy_net(pub)
            v_priv = bundle.priv_critic(out.h_cls, priv, bundle.policy_net)

        logits = out.option_logits.float()
        log_p = F.log_softmax(logits, dim=-1)
        probs = log_p.exp()
        safe_log_p = torch.where(pub.cand_mask, log_p, torch.zeros_like(log_p))
        safe_p = torch.where(pub.cand_mask, probs, torch.zeros_like(probs))
        ent = -(safe_p * safe_log_p).sum(dim=-1)

        preds = logits.argmax(dim=-1)
        correct += int((preds == actions).sum().item())
        total += int(actions.numel())
        entropy_sum += float(ent.sum().item())

        # 将 [-1, 1] 价值映射到 [0, 1] 胜率计算 Brier 分数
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
        "val_top1_acc": round(correct / denom, 4),
        "val_policy_entropy": round(entropy_sum / denom, 4),
        "val_belief_roc_auc": round(roc_auc, 4),
        "val_priv_brier": round(priv_brier, 4),
        "val_pub_brier": round(pub_brier, 4),
        "val_brier_gap": round(pub_brier - priv_brier, 4),
    }


def parse_args() -> argparse.Namespace:
    """解析 Stage 1 轻度 BC 训练命令行参数"""
    parser = argparse.ArgumentParser(description="Stage 1 轻度高熵 BC 与三头预热训练")
    parser.add_argument("--data-dir", type=Path, required=True, help="Stage 1 分片目录")
    parser.add_argument("--out-dir", type=Path, required=True, help="断点、日志与推理权重输出目录")
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v2_tiny.yaml")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--epochs", type=int, default=2, help="轻度 BC 轮数（建议 1–2）")
    parser.add_argument("--batch-size", type=int, default=128, help="训练微批大小")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW 学习率")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="尾部留出验证集占比")
    parser.add_argument("--max-shards", type=int, default=None, help="可选限制加载分片数（用于快速冒烟）")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """运行 Stage 1 轻度 BC 训练、验证门禁统计并导出断点与纯净推理权重"""
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)

    pool = bridge.RiftboundEnvPool(str(args.pack_path), str(args.decks_dir), 1, enable_privileged=False)
    card_table = load_card_table(pool.card_ids(), args.emb_path)
    del pool

    cfg = ModelConfig.from_yaml(args.model_config)
    bundle = TrainingBundle(cfg, card_table, device=device, lr=args.lr)

    arrays = _load_shards(args.data_dir, max_shards=args.max_shards)
    n_total = len(arrays["teacher_action"])
    n_val = max(1, int(n_total * args.val_ratio))
    n_train = n_total - n_val
    if n_train <= 0:
        raise ValueError(f"样本总数过少（{n_total}），无法切分训练/验证集")

    train_pool = np.arange(0, n_train, dtype=np.int64)
    val_indices = np.arange(n_train, n_total, dtype=np.int64)

    metrics_path = args.out_dir / "metrics.jsonl"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    final_val: dict[str, float] = {}
    t_all = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        np_rng.shuffle(train_pool)
        t_ep = time.perf_counter()
        loss_acc = {"total": 0.0, "policy": 0.0, "v_priv": 0.0, "v_pub": 0.0, "belief": 0.0, "entropy": 0.0}
        steps = 0

        for start in range(0, n_train, args.batch_size):
            idx = train_pool[start : start + args.batch_size]
            if len(idx) < 2:
                continue
            pub, priv, actions, outcomes = build_batches_from_arrays(arrays, idx, device)
            bd = bundle.stage1_bc_step(pub, priv, actions, outcomes, use_amp=True)
            loss_acc["total"] += float(bd.total.item())
            loss_acc["policy"] += float(bd.policy.item())
            loss_acc["v_priv"] += float(bd.priv_value.item())
            loss_acc["v_pub"] += float(bd.pub_value.item())
            loss_acc["belief"] += float(bd.belief.item())
            loss_acc["entropy"] += float(bd.entropy.item())
            steps += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_sec = time.perf_counter() - t_ep
        val_stats = _evaluate_validation(bundle, arrays, val_indices, args.batch_size, device)
        final_val = val_stats
        row = {
            "epoch": epoch,
            "train_steps": steps,
            "train_samples_per_sec": round(n_train / max(ep_sec, 1e-6), 1),
            **{f"train_{k}": round(v / max(steps, 1), 4) for k, v in loss_acc.items()},
            **val_stats,
        }
        append_jsonl(metrics_path, row)
        print(
            f"[Stage1 BC][epoch {epoch}/{args.epochs}] "
            f"loss={row['train_total']:.4f} ent={row['val_policy_entropy']:.3f} "
            f"acc={row['val_top1_acc']:.3f} belief_auc={row['val_belief_roc_auc']:.3f} "
            f"brier(priv/pub/gap)={row['val_priv_brier']:.4f}/{row['val_pub_brier']:.4f}/{row['val_brier_gap']:+.4f} "
            f"({row['train_samples_per_sec']:.1f} samp/s)"
        )

    ckpt_path = args.out_dir / "stage1_bc.pt"
    torch.save(
        {
            "policy_net": bundle.policy_net.state_dict(),
            "priv_critic": bundle.priv_critic.state_dict(),
            "optimizer": bundle.optimizer.state_dict(),
            "model_config": str(args.model_config),
            "stage": "stage1_bc",
        },
        ckpt_path,
    )
    infer_meta = bundle.export_inference_weights(args.out_dir / "stage1_bc.inference.safetensors")
    peak_vram = (torch.cuda.max_memory_allocated() / (1024**3)) if device.type == "cuda" else 0.0
    summary = {
        "total_samples": n_total,
        "train_samples": n_train,
        "val_samples": n_val,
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
        f"infer={Path(infer_meta['path']).name} peak_VRAM={peak_vram:.2f}GB"
    )


if __name__ == "__main__":
    main()
