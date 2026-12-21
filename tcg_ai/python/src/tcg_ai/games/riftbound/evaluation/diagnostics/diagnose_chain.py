"""在冻结 V4 上复原链窗口，生成独立种子分叉数据和三通路因果消融。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from tcg_ai.common.training.runtime import DATA_ROOT, ROOT, bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import (
    ablate,
    contrast,
    load_frame,
    permute_unordered,
    score_frame,
)
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_runtime import (
    BUCKETS,
    DEFAULT,
    _classify,
    _model,
    _persist,
    _pool,
    _read,
    _write,
)


def _anchors(ext, out, manifest):
    pool = _pool(ext)
    old = DATA_ROOT / "replays/riftbound"
    for folder, game, steps, label in [
        ("local_vs_codex_u16k_r1_mcts", 2, [156, 166], "R1_G2"),
        ("local_vs_codex_u16k", 3, [181], "R0_G3"),
    ]:
        state = json.loads((old / folder / f"game_{game:02}_state.json").read_text(encoding="utf8"))
        trace = json.loads((old / folder / "postmortem" / f"game_{game:02}_trace.json").read_text(encoding="utf8"))
        wanted = {state["history"][s - 1]["request_id"]: s for s in steps}
        setup = [pool.deck_ids.index(state["deck0"]), pool.deck_ids.index(state["deck1"]), state["seed"]]
        pool.reset([tuple(setup)], first_seat=state["starting_seat"])
        history = []
        for _ in range(2):
            [(_, p)] = pool.tactical_actions()
            history.append(p)
            pool.step([(0, p)])
        for native_index, row in enumerate(trace):
            req = row["request_id"]
            if row["decision_index"] != native_index:
                raise ValueError("原生录像序号不连续")
            if req in wanted:
                record = _read(pool)
                if record is None or record[0]["frames"][0, :2].tolist() != [row["actor_seat"], req]:
                    raise ValueError(f"锚点偏移 {label} {req}")
                s = wanted[req]
                fields = _classify(*record[:2], pool.card_ids) or {"tags": []}
                _persist(
                    out,
                    manifest,
                    f"{label}_S{s}",
                    {
                        **fields,
                        "tags": ["anchor", *fields["tags"]],
                        "seed": setup[2],
                        "step": s,
                        "setup": setup,
                        "first": state["starting_seat"],
                        "history": history.copy(),
                    },
                    record,
                    pool.card_ids,
                )
                if s == max(steps):
                    break
            [(kind, value)] = row["action"].items()
            if kind == "Allocate":
                value = [v for pair in value for v in pair]
            p = pool.encode(0, kind.lower(), value if isinstance(value, list) else [value])
            history.append(p)
            pool.step([(0, p)])


def _collect(ext, out, manifest, args):
    pool = _pool(ext)
    cards = pool.card_ids
    from collections import defaultdict

    used = defaultdict(set)
    for r in manifest.values():
        if r.get("sample"):
            used[r["bucket"]].add(r["seed"])
    rng = np.random.default_rng(args.seed)
    for g in range(args.games):
        seed = args.seed + g
        decks = rng.integers(len(pool.deck_ids), size=2).tolist()
        setup = [*decks, seed]
        pool.reset([tuple(setup)])
        history = []
        for step in range(1500):
            record = _read(pool)
            if record:
                obs, seqs, _ = record
                info = _classify(obs, seqs, cards)
                if info:
                    candidates = [tag for tag in info["tags"] if len(used[tag]) < args.count and seed not in used[tag]]
                    if candidates:
                        bucket = min(candidates, key=lambda tag: len(used[tag]))
                        key = f"{bucket}_{seed}_{step}"
                        _persist(
                            out,
                            manifest,
                            key,
                            {
                                **info,
                                "bucket": bucket,
                                "sample": True,
                                "seed": seed,
                                "step": step,
                                "setup": setup,
                                "first": None,
                                "history": history.copy(),
                            },
                            record,
                            cards,
                        )
                        used[bucket].add(seed)
            if all(len(used[t]) >= args.count for t in BUCKETS):
                return
            [(_, p)] = pool.tactical_actions(0.6, 0.04)
            if pool.step([(0, p)])[0] is not None:
                break
            history.append(p)
        if g % 10 == 0:
            print("harvest", g, {k: len(v) for k, v in used.items()}, flush=True)


def _stars(ext, out, manifest, args):
    if sum("strict_falling_star" in row["tags"] for row in manifest.values()) >= 2:
        return
    pool = _pool(ext)
    stars = ["budapest-08", "budapest-10", "manila-06", "budapest-09", "budapest-11", "budapest-14"]
    counters = ["budapest-04", "budapest-05", "budapest-06", "budapest-07", "manila-06", "shanghai-nasus"]
    for g in range(args.games):
        seed = args.seed + 100000 + g
        setup = [
            pool.deck_ids.index(counters[g % len(counters)]),
            pool.deck_ids.index(stars[(g // len(counters) + g) % len(stars)]),
            seed,
        ]
        pool.reset([tuple(setup)])
        history = []
        for step in range(1400):
            record = _read(pool)
            if record:
                info = _classify(*record[:2], pool.card_ids)
                if info and info["top_card"] == "riftbound:falling-star" and "hostile_target" in info["tags"]:
                    key = f"falling_star_{seed}_{step}"
                    _persist(
                        out,
                        manifest,
                        key,
                        {
                            **info,
                            "tags": ["strict_falling_star", *info["tags"]],
                            "sample": False,
                            "seed": seed,
                            "step": step,
                            "setup": setup,
                            "first": None,
                            "history": history.copy(),
                        },
                        record,
                        pool.card_ids,
                    )
                    if sum("strict_falling_star" in f["tags"] for f in manifest.values()) >= 2:
                        return
                    break
            [(_, path)] = pool.tactical_actions(0.6, 0.04)
            if pool.step([(0, path)])[0] is not None:
                break
            history.append(path)


def _ablate(out, manifest, net):
    rows = []
    for f in manifest.values():
        obs, seqs, masks, _ = load_frame(out / f["file"])
        lp, v = score_frame(net, obs, seqs, masks)
        base = contrast(lp, seqs, obs)
        npobs, ns, nm, moved = permute_unordered(obs, seqs, masks, seed=f["seed"])
        pl, pv = score_frame(net, npobs, ns, nm)
        row = {
            "id": f["id"],
            "seed": f["seed"],
            "tags": f["tags"],
            "base": {**base, "v_pub": v, "probabilities": np.exp(lp).tolist()},
            "permutation": {
                "moved": moved,
                "max_abs_diff": float(max(abs(np.exp(pl) - np.exp(lp)))),
                "v_abs_diff": abs(v - pv),
            },
            "arms": {},
        }
        for relation, ord_, num in [
            (r, o, n) for r in (None, "both") for o in (False, True) for n in (False, True) if r or o or n
        ] + [("target", False, False), ("score", False, False), ("all", False, False), ("all", True, True)]:
            p, vv = score_frame(net, ablate(obs, relation, ordered=ord_, numeric=num), seqs, masks)
            alt = contrast(p, seqs, obs)
            row["arms"][f"{relation or 'intact'}_ordered{int(ord_)}_numeric{int(num)}"] = {
                "delta_v": vv - v,
                "delta_log_odds": None if base["log_odds"] is None else alt["log_odds"] - base["log_odds"],
                "target_mass_delta": alt["target_mass"] - base["target_mass"],
                "top_leaf": alt["top_leaf"],
                "total_variation": float(abs(np.exp(lp) - np.exp(p)).sum() / 2),
            }
        rows.append(row)
    _write(out / "chain_ablation.json", rows)


def main():
    """读取离线模型与独立规则库，按子命令执行可复现诊断。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "anchors",
            "collect",
            "ablate",
            "fork",
            "flip",
            "stars",
            "summarize",
            "target-pairs",
            "target-holdout",
        ],
    )
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--seed", type=int, default=4512000)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--games", type=int, default=1500)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    expected = ROOT / "tcg_ai/bridge/target-l1/release/_tcg_ai_bridge.dll"
    if Path(os.environ.get("TCG_FEAT4_EXTENSION", "")).resolve() != expected.resolve():
        raise ValueError("本评测须显式绑定 target-l1 的独立 DLL")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    ext = bridge(training=False)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "frames").mkdir(exist_ok=True)
    mf = args.out / "frame_manifest.json"
    manifest = {r["id"]: r for r in json.loads(mf.read_text(encoding="utf8"))} if mf.exists() else {}
    if args.stage == "anchors":
        _anchors(ext, args.out, manifest)
    elif args.stage == "stars":
        _stars(ext, args.out, manifest, args)
    elif args.stage == "collect":
        _collect(ext, args.out, manifest, args)
    elif args.stage == "ablate":
        _ablate(args.out, manifest, _model(_pool(ext), args.device))
    else:
        from tcg_ai.games.riftbound.evaluation.diagnostics.chain_forks import (
            finish_summary,
            run_flips,
            run_forks,
            target_pairs,
        )

        net = _model(_pool(ext), args.device)
        if args.stage == "target-holdout":
            target_pairs(ext, args.out, manifest, net, holdout=True)
            return
        {"fork": run_forks, "flip": run_flips, "summarize": finish_summary, "target-pairs": target_pairs}[args.stage](
            ext, args.out, manifest, net
        )


if __name__ == "__main__":
    main()
