"""在冻结的同根分叉上逐对计算动作联合对数概率差，隔离训练与各类留出。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK, _load_model
from tcg_ai.common.features.batch import adapt_batch
from tcg_ai.common.training.learner.chain_supervision import ChainSupervisionDataset, _pack_fork_pair_inputs
from tcg_ai.common.training.rollout.trajectory import merge_observations
from tcg_ai.common.training.runtime import bridge

SPLITS = ("train", "seen", "family", "decks")


def _summarize(rows):
    diff = np.asarray([r["margin"] for r in rows], dtype=np.float64)
    if not len(diff):
        return None
    if not np.isfinite(diff).all():
        raise ValueError("non-finite joint log probability")
    return {
        "hits": int((diff > 0.0).sum()),
        "n": len(rows),
        "accuracy": float((diff > 0.0).mean()),
        "median_margin": float(np.median(diff)),
        "mean_margin": float(diff.mean()),
        "mean_pair_nll": float(np.logaddexp(0, -diff).mean()),
        "wrong_by_5": int((diff < -5.0).sum()),
    }


def _breakdown(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
        if row["kind"] == "response":
            groups["all_response"].append(row)
            groups["prefer_pass" if row["preferred"] else "prefer_action"].append(row)
    return {"overall": _summarize(rows), **{k: _summarize(v) for k, v in sorted(groups.items())}}


@torch.inference_mode()
def _score(model, samples, evidence, device, batch_size, split):
    rows = []
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        merged = merge_observations([x.obs for x in batch])
        obs = adapt_batch(merged, device=device, config=model.config)
        seqs, frames, masks = _pack_fork_pair_inputs(batch)
        scores = model.decoder.score_sequences(model.encode(obs), seqs, frames, masks)
        lp = scores.log_pi.float().view(len(batch), 2).cpu().tolist()
        for x, (good, bad) in zip(batch, lp, strict=True):
            row = evidence[x.frame_id]
            if row["split"] != split or row["category"] != x.category:
                raise ValueError("frame mismatch")
            rows.append(
                dict(
                    frame=x.frame_id,
                    split=split,
                    category=x.category,
                    subject=row["subject"],
                    kind=row["kind"],
                    preferred=row["preferred"],
                    delta=row["confirm"]["delta"],
                    lp_preferred=good,
                    lp_other=bad,
                    margin=good - bad,
                )
            )
    return rows


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, nargs="+", required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--batch", type=int, default=24)
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    ext = bridge(training=False)
    manifest = args.data / "accepted.jsonl"
    with manifest.open(encoding="utf8") as f:
        evidence = {r["frame_id"]: r for r in map(json.loads, f)}
    splits = {
        k: ChainSupervisionDataset.load(args.data / k).forks
        for k in SPLITS
        if (args.data / k / "manifest.json").is_file()
    }
    if sum(map(len, splits.values())) != len(evidence):
        raise ValueError("incomplete dataset")
    args.out.mkdir(parents=True, exist_ok=True)
    for weights in args.weights:
        model = _load_model(ext, args.pack, args.decks, args.embeddings, weights, device)
        details = []
        stats = {}
        for name, samples in splits.items():
            rows = _score(model, samples, evidence, device, args.batch, name)
            details.extend(rows)
            stats[name] = _breakdown(rows)
        stats["heldout"] = _breakdown([r for r in details if r["split"] != "train"])
        data = dict(
            weights=str(weights),
            sha256=_sha(weights),
            pairs_sha256=_sha(manifest),
            device=args.device,
            batch=args.batch,
            summary=stats,
            details=details,
        )
        path = args.out / f"{weights.parent.name}_{weights.stem}.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
        print(
            path.name,
            {k: [v["overall"]["hits"], v["overall"]["n"]] for k, v in stats.items() if v["overall"]},
            flush=True,
        )


if __name__ == "__main__":
    _main()
