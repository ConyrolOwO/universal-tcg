"""在冻结断点上测量三卡平均后的排序梯度，选择候选损失量级，全程不更新参数。"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from eval_v45_holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK, _load_model
from v5_relay_arena import _hash

from tcg_ai.v4.training.chain_supervision import ChainSupervisionDataset, compute_fork_ranking_loss
from tcg_ai.v4.training.runtime import bridge


def _norm(params):
    return float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params if p.grad is not None])))


def _quantile(values):
    return {
        k: float(x) for k, x in zip(("p10", "p50", "p90", "max"), np.quantile(values, (0.1, 0.5, 0.9, 1)), strict=True)
    }


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--metrics", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--rounds", type=int, default=16)
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(624680)
    device = torch.device("cpu")
    model = _load_model(bridge(training=False), args.pack, args.decks, args.embeddings, args.weights, device)
    # 关闭 dropout，测量策略当前工作点下的纯排序梯度。
    ds = ChainSupervisionDataset.load(args.data)
    if not ds.forks:
        raise ValueError("no ranking examples")
    rng = random.Random(922767)
    rows = []
    for _ in range(args.rounds):
        model.zero_grad(set_to_none=True)
        losses = []
        accuracy = []
        identities = []
        for _ in range(3):
            batch = ds.sample_forks(16, rng)
            identities.extend(s.frame_id for s in batch)
            loss, stats = compute_fork_ranking_loss(model, batch, device=device)
            (loss / 3).backward()
            losses.append(stats["loss_fork_rank"])
            accuracy.append(stats["fork_rank_acc"])
        rows.append(
            dict(
                norm=_norm(model.parameters()),
                encoder_norm=_norm(model.encoder.parameters()),
                loss=float(np.mean(losses)),
                acc=float(np.mean(accuracy)),
                unique=len(set(identities)),
            )
        )
    primary = [r["pre_clip_grad_norm"] for r in map(json.loads, args.metrics.read_text(encoding="utf8").splitlines())]
    typical = float(np.median(primary[-25:]))
    norms = np.array([r["norm"] for r in rows])
    summary = dict(
        gradient=_quantile(norms),
        reference_grad_median=typical,
        relative_norm={str(k): _quantile(norms * k / typical) for k in (0.025, 0.01, 0.005, 0.0025, 0.001, 0.0005)},
        unique_mean=float(np.mean([r["unique"] for r in rows])),
    )
    data = dict(
        teacher=_hash(args.weights),
        dataset=_hash(args.data / "manifest.json"),
        metrics=str(args.metrics),
        metrics_sha256=_hash(args.metrics),
        summary=summary,
        rows=rows,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    _main()
