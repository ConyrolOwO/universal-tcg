"""在同一原生轨迹上逐请求比对 V2 的完整选票、AI 投影和唯一动作推进。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_PACK
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_arena import _hash, _schedule
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_pairs import RULES


def _full(pool):
    seq = pool.legal_sequences(0, 65536)
    if not seq["exhaustive"]:
        raise ValueError("projection audit exceeded census limit")
    return [tuple(map(tuple, x.tolist())) for x in split_paths(seq)]


def _same_observation(a, b):
    if set(a) != set(b) or any(not np.array_equal(a[k], b[k]) for k in a):
        raise ValueError("changed observer state")


def _game(raw, filtered, skip, spec):
    setup = [(spec["d0"], spec["d1"], spec["seed"])]
    for p in (raw, filtered, skip):
        p.reset(setup, first_seat=spec["new_seat"])
    tally = Counter()
    replay = hashlib.sha256()
    winners, errors, _ = skip.fold_forced_slots([0], max_forced=1024)
    winner = None
    raw_winner = None
    for _ in range(2048):
        if errors[0]:
            raise ValueError(errors)
        if winner is not None:
            break
        obs = filtered.observe()
        _same_observation(obs, raw.observe())
        full = _full(raw)
        paths = _full(filtered)
        if not paths or not set(paths) <= set(full):
            raise ValueError("empty or invented action")
        extra = set(full) - set(paths)
        if any(p[0][1] not in (18, 19) for p in extra):
            raise ValueError("non-resource action removed")
        tally["raw_leaves"] += len(full)
        tally["filtered_leaves"] += len(paths)
        tally["changed"] += bool(extra)
        tally["raw_multi"] += len(full) > 1
        tally["forced_after_filter"] += len(full) > 1 and len(paths) == 1
        tally["non_basic_same_verb"] += sum(p[0][1] in (18, 19) for p in paths)
        tally["requests"] += 1
        tally["seat_" + str(obs["frames"][0, 0])] += 1
        proposal = filtered.tactical_actions_for_slots([0], temperature=0.65, epsilon=0.05)
        action = np.asarray(proposal[0][1]).tolist()
        if tuple(map(tuple, action)) not in paths:
            raise ValueError("action absent from ballot")
        native = filtered.decode(0, action)
        if raw.decode(0, action) != native or raw.encode(0, *native) != action or filtered.encode(0, *native) != action:
            raise ValueError("native index changed")
        prefixes = [(0, action[:j]) for j in range(len(action))]
        masks = split_paths(filtered.prefix_masks(prefixes))
        if len(masks) != len(action):
            raise ValueError("missing prefix masks")
        for j, mask in enumerate(masks):
            legal = {p[j] for p in paths if p[:j] == tuple(map(tuple, action[:j])) and len(p) > j}
            if {tuple(x) for x in mask} != legal:
                raise ValueError(("prefix masks differ", spec, tally["requests"], action, j, legal, mask))
            tally["prefixes"] += 1
        if len(paths) > 1:
            if winners[0] is not None:
                raise ValueError("skipped a decision before terminal")
            _same_observation(obs, skip.observe())
            if paths != _full(skip):
                raise ValueError("forced transition changed later ballot")
            winners, errors, _ = skip.step_resilient_and_fold_forced(proposal, max_forced=1024)
            tally["model_decisions"] += 1
        else:
            tally["sole_pass"] += action[0][1] == 1
        replay.update(np.asarray(action, dtype=np.uint64).tobytes())
        winner = filtered.step(proposal)[0]
        raw_winner = raw.step(proposal)[0]
        if raw_winner != winner:
            raise ValueError("full trajectory outcome differs")
    if winner is None or winners[0] != winner or errors[0]:
        raise ValueError("forced transition changed winner or game too long")
    return dict(**spec, winner=winner, counts=dict(tally), sha256=replay.hexdigest())


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--rounds", type=int, default=2)
    args = cli.parse_args()
    ext = bridge(training=False)

    def make(rules):
        return ext.Feat4EnvPool(
            str(args.pack), str(args.decks), 1, use_deck_summary=True, known_to_viewer=True, **rules.pool_kwargs()
        )

    raw = make(Feat4Rules(True, False, 2, False))
    filtered = make(Feat4Rules(True, False, 2, True))
    skip = make(RULES)
    totals = Counter()
    games = []
    for i, spec in enumerate(_schedule(len(skip.deck_ids), args.rounds, 3900001)):
        row = _game(raw, filtered, skip, spec)
        totals.update(row["counts"])
        games.append(row)
        if (i + 1) % 12 == 0:
            print(len(games), dict(totals), flush=True)
    report = dict(
        totals=dict(totals),
        games=games,
        pack=_hash(args.pack),
        extension=_hash(ext.__file__),
        deck_ids=skip.deck_ids,
        rules=RULES.metadata(),
    )
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    _main()
