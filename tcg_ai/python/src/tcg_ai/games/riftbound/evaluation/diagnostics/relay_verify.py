"""按原始动作重放冻结排序题，并可选用另一个冻结模型在新世界复核标签。"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK, _load_model
from tcg_ai.common.training import ChainSupervisionDataset, extract_leaf_with_masks
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_pairs import CAP, _snapshot, arm_digest
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_arena import _choose, _hash
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_pairs import RULES, _difference
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_score import SPLITS


def _restore(pool, row, sample, slots):
    game = (*[pool.deck_ids.index(deck) for deck in row["decks"]], row["seed"])
    pool.reset([game] * slots, first_seat=row["first_seat"])
    for wire in row["history"]:
        if pool.step([(0, wire)])[0] is not None:
            raise ValueError("history reached terminal before public root")
    digest, batch = _snapshot(pool, 0)
    if digest != row["root_sha256"]:
        raise ValueError(f"public root changed at {sample.frame_id}")
    for name, actual in sample.obs.items():
        if name != "abi" and not np.array_equal(actual, batch["observation"][name]):
            raise ValueError(f"observation differs at {sample.frame_id} {name}")
    paths = [p.tolist() for p in split_paths(batch["sequences"])]
    for arm, prefix in enumerate(("preferred", "disfavored")):
        index = paths.index(row["arms"][row["preferred"] ^ arm])
        arrays = extract_leaf_with_masks(batch["sequences"], batch["masks"], index)
        for suffix, value in zip(("path", "mask_syms", "mask_lens"), arrays, strict=True):
            if not np.array_equal(getattr(sample, prefix + "_" + suffix), value):
                raise ValueError(f"ballot differs at {sample.frame_id} {prefix} {suffix}")


def _arm(pool, row, wire, seeds, model, device):
    pool.diagnostic_worlds(0, seeds)
    live = list(range(1, len(seeds) + 1))
    if any(_snapshot(pool, s)[0] != row["root_sha256"] for s in live):
        raise ValueError("sampled world changed public information")
    results = [None] * len(live)
    for i in range(CAP):
        if not i:
            moves = [(s, wire) for s in live]
        else:
            moves = [(s, p) for s, p, *_ in _choose(pool, model, live, device, "both", 4096)]
        if sorted(s for s, _ in moves) != live:
            raise ValueError("incomplete rollout")
        winners, errors, _ = pool.step_resilient_and_fold_forced(moves, max_forced=64)
        live = []
        for (s, _), w, error in zip(moves, winners, errors, strict=True):
            if w is None and not error:
                live.append(s)
            else:
                results[s - 1] = dict(winner=w, error=error, decisions=i + 1)
        if not live:
            break
        live.sort()
    for s in live:
        results[s - 1] = dict(winner=None, error="cap", decisions=CAP)
    return results


def _stats(rows):
    done = [r for r in rows if r.get("complete")]
    if not done:
        return {"n": len(rows), "complete": 0}
    delta = [r["delta"] for r in done]
    return {
        "n": len(rows),
        "complete": len(done),
        "support": sum(x > 0 for x in delta),
        "tie": sum(x == 0 for x in delta),
        "reverse": sum(x < 0 for x in delta),
        "strong_support": sum(r["delta"] > 0 and r["p"] <= 0.01 for r in done),
        "strong_reverse": sum(r["delta"] < 0 and r["p"] <= 0.01 for r in done),
        "mean_delta": float(np.mean(delta)),
        "by_category": dict(Counter(r["category"] for r in done)),
    }


@torch.inference_mode()
def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--worlds", type=int, default=32)
    cli.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    cli.add_argument("--limit", type=int)
    args = cli.parse_args()
    if args.worlds < 1 or (args.limit is not None and args.limit < 1):
        cli.error("worlds and limit must be positive")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    ext = bridge(training=False)
    slots = 1 + (args.worlds if args.weights else 0)
    pool = ext.Feat4EnvPool(
        str(args.pack),
        str(args.decks),
        slots,
        use_deck_summary=True,
        known_to_viewer=True,
        enable_privileged=bool(args.weights),
        **RULES.pool_kwargs(),
    )
    manifest = args.data / "accepted.jsonl"
    with manifest.open(encoding="utf8") as f:
        evidence = {r["frame_id"]: r for r in map(json.loads, f)}
    model = None
    policy = {}
    if args.weights:
        model = _load_model(ext, args.pack, args.decks, args.embeddings, args.weights, device)
        policy = dict(
            weights=str(args.weights),
            sha256=_hash(args.weights),
            dll_sha256=_hash(ext.__file__),
            pack_sha256=_hash(args.pack),
            emb_sha256=_hash(args.embeddings),
            action_rules=RULES.metadata(),
            deck_ids=list(pool.deck_ids),
            bf16=device.type == "cuda",
            mode="step_greedy",
            worlds=args.worlds,
        )
    samples = [
        x
        for k in args.splits
        if (args.data / k / "manifest.json").exists()
        for x in ChainSupervisionDataset.load(args.data / k).forks
    ]
    random.Random(8320219).shuffle(samples)
    if args.limit:
        samples = samples[: args.limit]
    if not samples:
        raise ValueError("empty audit")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, sample in enumerate(samples, 1):
        row = evidence[sample.frame_id]
        _restore(pool, row, sample, slots)
        result = dict(frame=sample.frame_id, split=row["split"], category=row["category"])
        if model is not None:
            seeds = random.Random((row["seed"] << 32) + row["request"] + 0x5ED1).sample(range(1, 2**52), args.worlds)
            if not set(seeds).isdisjoint([*row["screen"]["seeds"], *row["confirm"]["seeds"]]):
                raise ValueError("reused teacher seeds")
            arms = [row["arms"][row["preferred"] ^ i] for i in (0, 1)]
            results = [_arm(pool, row, wire, seeds, model, device) for wire in arms]
            hashes = [arm_digest(row["root_sha256"], seeds, w, policy, r) for w, r in zip(arms, results, strict=True)]
            result.update(seeds=seeds, results=results, checksums=hashes, **_difference(results, row["actor"]))
        rows.append(result)
        if idx % 25 == 0 or idx == len(samples):
            report = dict(
                verified=len(rows),
                planned=len(samples),
                teacher=policy,
                pairs_sha256=_hash(manifest),
                summary=_stats(rows),
                by_split={k: _stats([r for r in rows if r["split"] == k]) for k in args.splits},
                rows=rows,
            )
            temp = args.out.with_suffix(".tmp")
            temp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
            temp.replace(args.out)
            print(idx, len(samples), report["summary"], flush=True)


if __name__ == "__main__":
    _main()
