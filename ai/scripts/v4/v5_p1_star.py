"""核对原生星落双指下的存活、目标和裂隙重打，保留完整复现路径。"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from v5_p1 import MANIFEST, SOURCE, _extension, _frame, _pools, _quiet, _save, _submit

STAR = "riftbound:falling-star"
BREACH = "riftbound:temporal-breach"
STUDENT = "riftbound:ravenbloom-student"


def _construct(pool, cards, seed):
    setup = (pool.deck_ids.index("shanghai-nasus"), pool.deck_ids.index("budapest-10"), seed)
    pool.reset_slots([(0, *setup)], first_seat=0)
    history = []
    played = False
    for step in range(65):
        obs, paths, names = _frame(pool, 0, cards)
        seat = int(obs["frames"][0, 0])
        if obs["global"][0, 0] > 11:
            break
        top = [
            cards[h[4]]
            for h, d in zip(obs["token_header"], obs["entity_dyn"], strict=True)
            if h[0] == 11 and h[4] >= 0 and d[5] == 1
        ]
        if seat == 0 and top == [STAR] and any(BREACH in n and n.startswith("Reveal") for n in names):
            return {
                "id": f"p1_falling_star_{seed}_{step}",
                "history": history,
                "first": 0,
                "setup": setup,
                "seed": seed,
                "request": int(obs["frames"][0, 1]),
                "actor": seat,
                "step": step,
                "top_card": STAR,
                "tags": ["strict_falling_star", "hostile_target", "scripted"],
            }
        idx = 0
        if "EndTurn" in names and seat == 0:
            hide = next((i for i, n in enumerate(names) if BREACH in n and n.startswith("HideOrSet")), None)
            move = next((i for i, n in enumerate(names) if n.startswith("Move ") and "riftbound:" in n), None)
            if hide is not None:
                idx = hide
            elif move is not None:
                idx = move
            elif not played:
                idx = next((i for i, n in enumerate(names) if n.startswith("Play ") and STUDENT in n), 0)
                played = idx != 0
        elif "EndTurn" in names:
            idx = next((i for i, n in enumerate(names) if n.startswith("Play ") and STAR in n), 0)
        elif seat == 1 and "Pass" not in names and obs["global"][0, 0] > 0:
            idx = next((i for i, n in enumerate(names) if STUDENT in n), 0)
        if pool.step([(0, paths[idx])])[0] is not None:
            break
        history.append(paths[idx])
    return None


def _follow(pool, mirror, cards, record, line):
    pool.reset_slots([(0, *record["setup"])], first_seat=record["first"])
    mirror.reset([tuple(record["setup"])], first_seat=record["first"])
    for path in record["history"]:
        if _submit(pool, mirror, path, 0) is not None:
            raise RuntimeError("预期到达下一次决策却提前终局")
    pool.diagnostic_copy_slots(0, [1])
    root = json.loads(mirror.describe_public_slot(0))
    item = root["chain"][-1]
    a, b = item["targets"]
    assert item["card_id"] == STAR and item["controller"] != record["actor"] and a["handle"] == b["handle"]
    target = a["card_id"]
    original = next(c for c in root["board"] if c["handle"] == a["handle"])
    assert original["owner"] == record["actor"]
    trace = []
    for step in range(40):
        obs, paths, names = _frame(pool, 1, cards)
        desc = json.loads(mirror.describe_public_slot(0))
        assert int(obs["frames"][0, 1]) == desc["request_id"]
        live = [c for c in desc["board"] if c.get("card_id") == target and c["owner"] == record["actor"]]
        discarded = [c for c in desc["zones"][record["actor"]]["discard"] if c["card_id"] == target]
        assert len(live) <= 1
        if step and _quiet(obs, [p[0][1] for p in paths]):
            return dict(
                target=target,
                original_might=original["might"],
                initial_damage=original["damage"],
                live=live,
                discarded=discarded,
                banished=[c for c in desc["zones"][record["actor"]]["banish"] if c["card_id"] == target],
                trace=trace,
                wire_paths=[r["wire"] for r in trace],
                scores=desc["scores"],
            )
        pick = names.index("Pass") if "Pass" in names else 0
        if step == 0 and line != "pass":
            source = "riftbound:discipline" if line == "discipline" else BREACH
            pick = next(i for i, n in enumerate(names) if source in n)
        if step == 1 and line != "pass":
            pick = next(i for i, n in enumerate(names) if ("riftbound:scuttle-crab" if line == "crab" else target) in n)
        trace.append(
            dict(
                actor=desc["active_seat"],
                request=desc["request_id"],
                wire=paths[pick],
                action=names[pick],
                chain=[(it["id"], it["card_id"]) for it in desc["chain"]],
                targets=[(c["handle"], c["zone_id"], c["might"], c["damage"]) for c in live],
            )
        )
        if _submit(pool, mirror, paths[pick], 1) is not None:
            raise RuntimeError("预期到达下一次决策却提前终局")
    raise RuntimeError("未能抵达下一主阶段")


def _measure():
    pool, mirror = _pools(_extension(), SOURCE)
    cards = pool.card_ids
    records = [r for r in json.loads(MANIFEST.read_text(encoding="utf8")) if "strict_falling_star" in r["tags"]]
    for seed in (229, 217, 277):
        rec = _construct(pool, cards, seed)
        assert rec is not None
        obs, paths, names = _frame(pool, 0, cards)
        rec.update(
            reactive_cards=[cards[int(obs["token_header"][p[1][1], 4])] for p in paths if p[0][1] in (5, 9)],
            response_indices=[i for i, p in enumerate(paths) if p[0][1] in (5, 9)],
            top_token=int(obs["ordered_targets"][0, 1]),
            target_tokens=obs["ordered_targets"][:, 4].tolist(),
        )
        records.append(rec)
    results = []
    for record in records:
        lines = ["pass", "breach"]
        if record["seed"] == 4612005:
            lines.append("crab")
        if record["seed"] in (229, 217, 277):
            lines.append("discipline")
        outcomes = {k: _follow(pool, mirror, cards, record, k) for k in lines}
        valid = (
            not outcomes["pass"]["live"] and bool(outcomes["pass"]["discarded"]) and bool(outcomes["breach"]["live"])
        )
        results.append(
            dict(
                **record,
                branches=outcomes,
                certified_rescue=valid,
                pass_wire_paths=outcomes["pass"]["wire_paths"],
                expected_wire_paths=outcomes["breach"]["wire_paths"] if valid else [],
            )
        )
        print(
            record["id"],
            valid,
            {
                line: [(u["card_id"], u["might"], u["damage"]) for u in result["live"]]
                for line, result in outcomes.items()
            },
            flush=True,
        )
    _save("star", results)


if __name__ == "__main__":
    _measure()
