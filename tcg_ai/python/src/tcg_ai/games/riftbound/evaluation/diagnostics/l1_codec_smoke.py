"""复跑 36 套赛事构筑的镜像桥接门禁，并保留逐局核验记录。"""

from __future__ import annotations

import argparse
import json

import numpy as np

from tcg_ai.games.riftbound.evaluation.diagnostics.l1_local import OUT, local_bridge, save_result, world_pool

SEED = 45_113_000
OFFSET = 11
DECKS = 36
OUTPUT = "task1_codec_arena_replay.json"


def _clone_check(pool):
    pool.diagnostic_copy_slots(0, [1])
    for invalid in ([0], [1, 1], [1, 72]):
        try:
            pool.diagnostic_copy_slots(0, invalid)
        except ValueError:
            continue
        raise RuntimeError(f"克隆接口接受了非法目标 {invalid}")
    for _ in range(3):
        expected, actual = (pool.legal_sequences(j, limit=64) for j in (0, 1))
        if not all(np.array_equal(expected[k], actual[k]) for k in ("offsets", "symbols")):
            raise RuntimeError("两个克隆槽合法叶或指针作用域不同")
        first = expected["symbols"][: expected["offsets"][1]].tolist()
        pool.step([(0, first), (1, first)])
    return True


def _arena(ext):
    pool = world_pool(ext, DECKS * 2)
    ids = pool.deck_ids
    if len(ids) != DECKS:
        raise RuntimeError(f"当前构筑数 {len(ids)}，本门禁预期 {DECKS}")
    games = []
    rows = []
    for i in range(DECKS):
        j = (i + OFFSET) % DECKS
        for a, b in ((i, j), (j, i)):
            games.append((a, b, SEED + i))
            rows.append(
                dict(
                    slot=len(rows),
                    deck0=ids[a],
                    deck1=ids[b],
                    seed=SEED + i,
                    decisions=0,
                    forced=0,
                    winner=None,
                    error=None,
                )
            )
    pool.reset(games, first_seat=0)
    clone_ok = _clone_check(pool)
    pool.reset(games, first_seat=0)
    for _ in range(1000):
        actions = pool.tactical_actions(temperature=0.6, epsilon=0.02)
        if not actions:
            break
        winners, errors, folded = pool.step_resilient_and_fold_forced(actions)
        for (slot, _), winner, error, forced in zip(actions, winners, errors, folded, strict=True):
            row = rows[slot]
            row["decisions"] += 1
            row["forced"] += int(forced)
            row["error"] = error
            if winner is not None:
                row["winner"] = int(winner)
    failed = [r for r in rows if r["error"] is not None]
    return {
        "abi": ext.FEAT4_ABI_VERSION,
        "games": len(rows),
        "decks": DECKS,
        "seed_base": SEED,
        "opponent_offset": OFFSET,
        "first_seat": 0,
        "strategy": "tactical(temp=0.6, epsilon=0.02); same seeds swapped deck seats",
        "decisions": sum(r["decisions"] for r in rows),
        "forced": sum(r["forced"] for r in rows),
        "bridge_errors": len(failed),
        "collisions": sum("collision" in r["error"].lower() for r in failed),
        "copy_slots_equal_paths_after_three_steps": clone_ok,
        "games_detail": rows,
    }


def main():
    """运行桥接门禁并核对历史汇总，按需独立复跑全部镜像局。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-repeat", action="store_true", help="重新建池，再逐局比较结果及两种决策数")
    args = parser.parse_args()
    ext = local_bridge()
    result = _arena(ext)
    reference = OUT / "task1_codec_arena.json"
    if reference.is_file():
        original = json.loads(reference.read_text(encoding="utf-8-sig"))
        keys = (
            "games",
            "decks",
            "seed_base",
            "opponent_offset",
            "first_seat",
            "decisions",
            "forced",
            "bridge_errors",
            "collisions",
            "copy_slots_equal_paths_after_three_steps",
        )
        result["reference_checks"] = {k: result[k] == original[k] for k in keys}
    if args.verify_repeat:
        other = _arena(ext)["games_detail"]
        result["verified_repeat_games"] = sum(a == b for a, b in zip(result["games_detail"], other, strict=True))
    result["completed_games"] = sum(r["winner"] in (0, 1) for r in result["games_detail"])
    save_result(OUTPUT, result)
    if (
        result["bridge_errors"]
        or result["completed_games"] != DECKS * 2
        or not all(result.get("reference_checks", {}).values())
        or (args.verify_repeat and result["verified_repeat_games"] != DECKS * 2)
    ):
        raise RuntimeError(f"门禁结果有差异，详见 {OUT / OUTPUT}")
    print(
        f"{result['games']} games, {result['decisions']} decisions + {result['forced']} forced, "
        f"0 collisions. Evidence {OUT / OUTPUT}"
    )


if __name__ == "__main__":
    main()
