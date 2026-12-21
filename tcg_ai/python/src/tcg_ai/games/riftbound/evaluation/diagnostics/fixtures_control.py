"""从 14 条原生解构造单链树，检查两秒评测的判定器不会误报或漏报。"""

from types import SimpleNamespace

import numpy as np

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures import _frame
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures_eval import _audit
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import read_json, write_json


def _pack(observations):
    # 只重组判定器所需的公开表，按 pack_worlds 的帧偏移规则拼接。
    keys = ("frames", "global", "global_player", "token_header", "entity_dyn", "rel_bitmask_u16")
    batch = {k: np.concatenate([o[k] for o in observations]) for k in keys}
    n = batch["frames"][:, 4]
    batch["frames"][:, 3] = n.cumsum() - n
    batch["frames"][:, 7] = (n * n).cumsum() - n * n
    return batch


def _check(pool, fixture, solution):
    pool.reset([(*map(pool.deck_ids.index, fixture["decks"]), fixture["seed"])], first_seat=fixture["first_seat"])
    for move in fixture["history"]:
        pool.step([(0, move)])
    nodes = []
    observations = []
    for index in range(len(solution) + 1):
        obs, _, paths = _frame(pool)
        observations.append(obs)
        edges = []
        if index < len(solution):
            move = solution[index]
            edges.append((paths.index(move), index + 1, 1, 1))
            pool.step([(0, move)])
        nodes.append((0, index, int(obs["frames"][0, 0]), paths, edges, False))

    def _project(slot, world, ids):
        assert slot == world == 0
        return _pack([observations[i] for i in ids])

    replay = SimpleNamespace(diagnostic_tree=lambda: [(0, nodes)], diagnostic_positions=_project)
    full = _audit(replay, fixture, solution[0])
    assert full["solved_exact_steps"] and full["solved_chosen_branch"]
    assert full["witness"]["wire"] == solution
    # 最后一条边未回传，即使树里已有结算帧也不能得分。
    j, child, tick, _ = nodes[-2][4][0]
    nodes[-2][4][0] = (j, child, tick, 0)
    partial = _audit(replay, fixture, solution[0])
    assert not partial["solved_any"]
    return {"id": fixture["id"], "first": solution[0], "full": full["solved_any"], "partial": partial["solved_any"]}


def _main():
    ext = lib.local_bridge()
    pool = lib.world_pool(ext, 1)
    rows = []
    for fixture in read_json("fixtures.json"):
        for solution in [fixture["solution"], *(a["solution"] for a in fixture["alternates"])]:
            rows.append(_check(pool, fixture, solution))
    write_json("fixtures_control.json", rows)
    print(len(rows), sum(r["full"] for r in rows), sum(r["partial"] for r in rows))


if __name__ == "__main__":
    _main()
