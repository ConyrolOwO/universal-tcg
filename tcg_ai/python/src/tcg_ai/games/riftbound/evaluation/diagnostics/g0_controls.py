"""复播 14 条可行解，分别核对完整、条件 Pass 和尾边缺失三种诊断树"""

from __future__ import annotations

import json
from types import SimpleNamespace

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures import _frame
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures_control import _pack
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_goals import audit_fixture
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import OUT
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import read_json


def _verify(pool, fixture, solution):
    pool.reset([(*map(pool.deck_ids.index, fixture["decks"]), fixture["seed"])], first_seat=fixture["first_seat"])
    for action in fixture["history"]:
        pool.step([(0, action)])
    nodes, frames, conditional = [], [], []
    for i in range(len(solution) + 1):
        obs, _, paths = _frame(pool)
        frames.append(obs)
        actor = int(obs["frames"][0, 0])
        edges = []
        if i < len(solution):
            action = solution[i]
            j = paths.index(action)
            edges.append((j, i + 1, 1, 1))
            if action[0][1] == 1 and len(paths) > 1:
                conditional.append((0, i, j, 1))
            pool.step([(0, action)])
        nodes.append((0, i, actor, paths, edges, False))

    def verify(marked):
        trace = SimpleNamespace(
            diagnostic_g0=lambda: [(0, marked)],
            diagnostic_positions=lambda slot, world, ids: _pack([frames[i] for i in ids]),
        )
        return audit_fixture(trace, nodes, fixture, solution[0])

    plain = verify([])
    conditional_result = verify(conditional)
    assert plain["solved_clean"] and plain["solved_exact_steps"] and plain["solved_chosen_branch"]
    assert all(plain["reference_settled"][: fixture["steps"]])
    assert conditional_result["solved_any"] and not conditional_result["solved_ordinary_support"]
    j, child, tick, _ = nodes[-2][4][0]
    nodes[-2][4][0] = (j, child, tick, 0)
    partial = verify([])
    assert not partial["solved_any"]
    return dict(
        id=fixture["id"],
        full=plain["solved_clean"],
        missing_tail=partial["solved_any"],
        conditional_only=not conditional_result["solved_ordinary_support"],
        reference=plain["reference_settled"],
    )


def _main():
    ext = local.local_bridge()
    pool = local.world_pool(ext, 1)
    rows = []
    for fixture in read_json("fixtures.json"):
        for solution in [fixture["solution"], *(a["solution"] for a in fixture["alternates"])]:
            rows.append(_verify(pool, fixture, solution))
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "taskC_controls.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf8")
    print(len(rows), sum(r["full"] for r in rows), sum(r["missing_tail"] for r in rows))


if __name__ == "__main__":
    _main()
