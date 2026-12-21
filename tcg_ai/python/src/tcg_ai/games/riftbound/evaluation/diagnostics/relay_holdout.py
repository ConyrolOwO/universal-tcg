"""按原生历史恢复冻结题面的己方登记库存。原观察全部相等才输出新副本。"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_HOLDOUT_DIR, DEFAULT_PACK
from tcg_ai.common.training.learner.chain_supervision import _load_obs_npz, save_obs_npz
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths


def _frames(index):
    for a in index["beneficiary_flip_pairs"]:
        for k in ("winner_view", "loser_view"):
            yield a["seed"], a["decks"], a[k]["obs_file"], True
    for a in index["response_direction_flip_pairs"]:
        for k in ("positive", "negative"):
            yield a[k]["seed"], a[k]["decks"], a[k]["obs_file"], False
    for a in index["target_choice_flip_pairs"]:
        yield a["seed"], a["decks"], a["obs_file"], False


def _recover(args):
    ext = bridge(training=False)
    raw = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True)
    full = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True, use_deck_summary=True)
    index = json.loads((args.source / "holdout_flips.json").read_text(encoding="utf8"))
    grouped = defaultdict(list)
    for seed, decks, file, beneficiary in _frames(index):
        expected = _load_obs_npz(args.source / file)
        grouped[(seed, *decks)].append((file, expected, beneficiary))
    found = {}
    misses = {}
    for (seed, a, b), records in sorted(grouped.items()):
        game = (raw.deck_ids.index(a), raw.deck_ids.index(b), seed)
        for pool in (raw, full):
            pool.reset([game])
        history = []
        for _ in range(900):
            batch = raw.observe_and_legal_batch([0], limit=4096)
            if batch["errors"]:
                raise ValueError(batch["errors"])
            forced = len(batch["forced_slots"]) > 0
            actual = raw.observe() if forced else batch["observation"]
            actor, req = map(int, actual["frames"][0, :2])
            need_pass = False
            for file, expected, beneficiary in records:
                if file in found or (actor, req) != tuple(expected["frames"][0, :2]):
                    continue
                original = raw.observe()
                added = full.observe()
                bad = [k for k in expected if not np.array_equal(expected[k], original[k])]
                if bad:
                    misses[file] = bad
                    continue
                unequal = [k for k in expected if not np.array_equal(expected[k], added[k])]
                # 某些历史协议的对手池来自旧的可见区重算，冻结评测仍逐项保留旧值。
                if set(unequal) - {"opp_pool"}:
                    raise ValueError((file, unequal))
                table = added["own_pool"]
                save_obs_npz(args.out / file, {**expected, "own_pool": table})
                found[file] = dict(
                    seed=seed,
                    setup=game,
                    request=req,
                    viewer=actor,
                    history=list(history),
                    rows=len(table),
                    original_opp_pool_retained=bool(unequal),
                )
                need_pass |= beneficiary
                misses.pop(file, None)
            if all(r[0] in found for r in records):
                break
            if forced:
                wire = batch["forced_paths"][0]
            else:
                [(_, wire)] = raw.tactical_actions_for_slots([0], temperature=0.65, epsilon=0.05)
                if need_pass and batch["exhaustive"][0]:
                    paths = split_paths(batch["sequences"])
                    wire = next((p.tolist() for p in paths if p[0, 1] == 1), wire)
            history.append(np.asarray(wire).tolist())
            winners = [p.step([(0, wire)])[0] for p in (raw, full)]
            if winners[0] != winners[1]:
                raise ValueError("legacy and tracked replay diverged")
            if winners[0] is not None:
                break
        for file, _, _ in records:
            if file not in found:
                misses.setdefault(file, ["request missing"])
    args.out.mkdir(exist_ok=True, parents=True)
    stats = dict(
        n=len(found),
        games=len(grouped),
        misses=misses,
        old_opp_pool=sum(x["original_opp_pool_retained"] for x in found.values()),
    )
    print(stats, flush=True)
    (args.out / "recovered.json").write_text(json.dumps(dict(**stats, frames=found), indent=1), encoding="utf8")
    if misses:
        raise ValueError("incomplete original public replay")
    for path in (args.source / "holdout_frames").glob("*_pair.npz"):
        shutil.copyfile(path, args.out / "holdout_frames" / path.name)
    shutil.copyfile(args.source / "holdout_flips.json", args.out / "holdout_flips.json")


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--source", type=Path, default=DEFAULT_HOLDOUT_DIR)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.source.resolve() == args.out.resolve():
        cli.error("请指定独立输出目录")
    _recover(args)


if __name__ == "__main__":
    _main()
