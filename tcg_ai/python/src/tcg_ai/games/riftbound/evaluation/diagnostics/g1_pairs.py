"""G1 同世界双分支终局续演，训练标签只来自两臂完成的配对结果。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random

import numpy as np

from tcg_ai.common.assets import optional_default
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.p1 import PACK, ROOT, SOURCE, _extension

OUT = ROOT / "target/v5-g0-g1-bundle"
RELAY = optional_default("relay_cases")
TACTICAL = {"temperature": 0.65, "epsilon": 0.025, "legacy": False, "use_slot_personas": False}
CAP = 768


def _pool(ext, n):
    return ext.Feat4EnvPool(
        str(PACK), str(SOURCE), n, known_to_viewer=True, enable_privileged=True, use_deck_summary=True
    )


def _wire(path):
    return [list(symbol) for symbol in path]


def _relay():
    cases = json.loads(RELAY.read_text(encoding="utf8"))
    excluded = {c["seed"] for c in cases if c["primary"]}
    rows = []
    for c in cases:
        if c["primary"]:
            continue
        assert c["variant"] == "base" and c["seed"] not in excluded
        assert c["trace"][6]["req"] == 13
        history = c["history"] + [s["targets"][0] for s in c["trace"][:6]]
        rows.append(
            dict(
                case=f"reserve-{c['seed']}-r13",
                game=c["setup"],
                first=0,
                history=history,
                left=c["trace"][6]["targets"][0],
            )
        )
    assert len(rows) == 8 and len(excluded) == 25
    return rows


def _late_roots(ext, count, *, pressure=False):
    # 先按公开比分和完整票面选题，不看分支将来胜负。换用与主集无关的对局和种子。
    pool = _pool(ext, 1)
    rows = []
    for k in range(512):
        game = [(2 * k) % len(pool.deck_ids), (2 * k + 3) % len(pool.deck_ids), (94000 if pressure else 93000) + k]
        pool.reset([tuple(game)], first_seat=0)
        history = []
        for _ in range(CAP):
            chosen = pool.tactical_actions_for_slots([0], **TACTICAL)
            wire = _wire(chosen[0][1])
            if wire[0][1] == 10:
                obs = pool.observe_for_slots([0])
                fields = obs["token_header"][:, 0] == 4
                urgent = int(obs["global_player"][1, 1]) >= 7 and np.any(obs["entity_dyn"][fields, 16] == 0)
                eligible = urgent if pressure else int(obs["global_player"][0, 1]) >= 6
                if eligible:
                    legal = pool.legal_sequences(0, 4096)
                    if legal["exhaustive"] and any(p[0, 1] == 2 for p in split_paths(legal)):
                        rows.append(dict(case=f"late-{game[2]}", game=game, first=0, history=history, left=wire))
                        break
            history.append(wire)
            if pool.step(chosen)[0] is not None:
                break
        if len(rows) == count:
            return rows
    raise RuntimeError("公开赛点题数量不足")


def _snapshot(pool, slot):
    batch = pool.observe_and_legal_batch([slot], limit=4096)
    assert list(batch["model_slots"]) == [slot] and batch["exhaustive"][0]
    digest = hashlib.sha256()
    for table in ("observation", "sequences", "masks"):
        for name, item in sorted(batch[table].items()):
            if name == "slot_ids":
                continue
            array = np.asarray(item)
            digest.update(f"{table}.{name}.{array.dtype}.{array.shape}".encode())
            digest.update(array.tobytes())
    return digest.hexdigest(), batch


def arm_digest(root, worlds, wire, policy, results):
    """采集时绑定公开根、首招、有序世界、教师和逐盘结果，防止离线换臂。"""
    data = [root, worlds, wire, policy, results]
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _arm(pool, seeds, wire, expected):
    # 从未动过的源槽重新采样，两臂都把同一世界放在同一槽位。
    pool.diagnostic_worlds(0, seeds)
    active = list(range(1, len(seeds) + 1))
    for slot in active:
        digest, _ = _snapshot(pool, slot)
        if digest != expected:
            raise ValueError("确定化世界改变了根观察、合法路径或掩码")
    out = [{"winner": None, "steps": 0, "error": None} for _ in seeds]
    for step in range(CAP):
        moves = [(i, wire) for i in active] if not step else pool.tactical_actions_for_slots(active, **TACTICAL)
        assert sorted(slot for slot, _ in moves) == active
        winners, errors = pool.step_resilient(moves)
        active = []
        for (slot, _), winner, error in zip(moves, winners, errors, strict=True):
            if winner is None and not error:
                active.append(slot)
            else:
                out[slot - 1] = dict(winner=winner, steps=step + 1, error=error)
        if not active:
            break
        active.sort()
    for slot in active:
        out[slot - 1].update(steps=CAP, error="step_cap")
    return out, arm_digest(expected, seeds, wire, TACTICAL, out)


def _label(scores):
    # 每个未完成的世界保守计入 [-1,+1]。配对差的跨度为 2，Hoeffding 不要求不同槽同分布。
    n = len(scores)
    differences = [left - right for left, right in scores if left is not None and right is not None]
    missing = n - len(differences)
    mean = sum(differences) / n
    radius = math.sqrt(2 * math.log(40) / n) + missing / n
    lo, hi = max(-1.0, mean - radius), min(1.0, mean + radius)
    label = None if missing else 1 if lo > 0 else -1 if hi < 0 else None
    return dict(delta=None if missing else mean, ci95=[lo, hi], hard_label=label, missing=missing)


def _measure(pool, row, n):
    game = row["game"]
    pool.reset([tuple(game)] * (n + 1), first_seat=row["first"])
    for step in row["history"]:
        assert pool.step([(0, step)]) == [None]
    digest, batch = _snapshot(pool, 0)
    obs = batch["observation"]
    actor, request = obs["frames"][0, :2].tolist()
    wires = [p.tolist() for p in split_paths(batch["sequences"])]
    (right,) = [path for path in wires if path[0][1] == 2]
    assert row["left"] in wires and row["left"] != right
    seeds = random.Random(720241 + game[2]).sample(range(1, 2**52), n)
    sampled = [_arm(pool, seeds, path, digest) for path in (row["left"], right)]
    arms, checksums = zip(*sampled, strict=True)
    assert _snapshot(pool, 0)[0] == digest
    scores = [
        [int(r["winner"] == actor) if r["winner"] in (0, 1) and not r["error"] else None for r in pair]
        for pair in zip(*arms, strict=True)
    ]
    return {
        **row,
        "actor": actor,
        "request": request,
        "right": right,
        "worlds": seeds,
        "scores": scores,
        "decks": [pool.deck_ids[i] for i in game[:2]],
        "public_scores": obs["global_player"][:, 1].tolist(),
        "root_sha256": digest,
        "arms": arms,
        "arm_sha256": checksums,
        "tactical": TACTICAL,
        **_label(scores),
    }


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extend", action="store_true", help="严格从首批 16 对追加公开赛点样本")
    args = parser.parse_args()
    ext = _extension()
    result = {
        "dll_sha256": hashlib.sha256(
            (ROOT / "tcg_ai/bridge/target-l1/release/_tcg_ai_bridge.dll").read_bytes()
        ).hexdigest(),
        "worlds": "WorldPlan source 0, paired slots 1..N, same seed and tactical(request,slot)",
        "rules": {
            "known_to_viewer": True,
            "use_deck_summary": True,
            "payment_version": 0,
            "fold_equivalent_runes": False,
        },
        "ci": "paired Hoeffding 95%, pointwise only; missing or overlapping zero = no label",
        "step_cap": CAP,
        "cases": [],
    }
    batches = []
    if args.extend:
        previous = json.loads((OUT / "q_pairs.json").read_text(encoding="utf8"))
        rows = previous.pop("cases")
        assert previous == {k: v for k, v in result.items() if k != "cases"} and len(rows) == 16
        result["cases"] = rows
    else:
        batches.extend([(_relay(), 32), (_late_roots(ext, 8), 64)])
    result["selection"] = [
        "8 non-primary base relay roots r13, recorded play vs EndTurn, 32 worlds each",
        "8 first tactical Move with EndTurn legal and own score >=6, games from seed 93000, 64 worlds",
        "after first 16: 8 first tactical Move with EndTurn legal, enemy >=7 and controls site, "
        "games from seed 94000, 64 worlds",
    ]
    batches.append((_late_roots(ext, 8, pressure=True), 64))
    for inputs, n in batches:
        pool = _pool(ext, n + 1)
        for row in inputs:
            measured = _measure(pool, row, n)
            result["cases"].append(measured)
            print(row["case"], measured["delta"], measured["ci95"], measured["hard_label"], flush=True)
            (OUT / "q_pairs.partial.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    assert len(result["cases"]) == len({c["game"][2] for c in result["cases"]}) == 24
    (OUT / "q_pairs.partial.json").replace(OUT / "q_pairs.json")


if __name__ == "__main__":
    _main()
