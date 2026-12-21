"""G0 组合技的事后同世界路径审计，目标和参考解只在投票结束后使用"""

from __future__ import annotations

from collections import defaultdict

from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures import is_solved
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures_eval import _slice
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import ACTIVE


def _wire(path):
    return tuple(map(tuple, path))


def audit_fixture(search, nodes, fixture, best, verified=()):
    """逐世界核对主动步、条件 Pass 依赖、参考前缀和实际结算目标

    Args:
        search: 已经结束投票的单槽搜索器。
        nodes: 该槽原生诊断树，按世界和节点编号排序。
        fixture: 冻结题目及经原生回放验证的参考解集合。
        best: 搜索最终选择的原生动作。
        verified: 逐世界按对手网络响应复核过的实际终点。

    Returns:
        已回传边构成的同回合各层触达、按世界计的参考前缀、结算和见证线路。
    """
    actor = fixture["actor"]
    best = _wire(best) if best is not None else None
    cond = {(w, i, j): c for w, i, j, c in dict(search.diagnostic_g0())[0]}
    references = [fixture["solution"], *(a["solution"] for a in fixture["alternates"])]
    starts = {_wire(p) for p in fixture["first_moves"]}
    prefixes = {tuple(map(_wire, line[:k])) for line in references for k in range(1, len(line) + 1)}
    stats = defaultdict(lambda: defaultdict(set))
    positions = defaultdict(list)
    reachable = {}
    solved = []

    verified_nodes = {(w, i) for w, i, same in verified if same}

    def record(world, path, winner=None, obs=None, endpoint=None):
        depth, moves, conditional, dependent, counter = path
        stats["settled"][depth].add(world)
        if not dependent:
            stats["settled_supported"][depth].add(world)
        if not conditional:
            stats["settled_clean"][depth].add(world)
        if moves in prefixes:
            stats["reference_settled"][depth].add(world)
        if moves[0] in starts:
            stats["first_branch_settled"][depth].add(world)
        if is_solved(fixture, obs, winner=winner):
            solved.append(
                dict(
                    world=world,
                    steps=depth,
                    wire=moves,
                    conditional_seen=conditional,
                    needs_conditional=dependent,
                    opponent_non_pass=counter,
                    chosen=moves[0] == best,
                    known_first=moves[0] in starts,
                    verified=(world, endpoint) in verified_nodes,
                )
            )

    for world, i, seat, actions, used, _ in nodes:
        if not i:
            reachable[world, i] = (0, (), False, False, False)
        if (world, i) not in reachable:
            continue
        depth, moves, conditional, dependent, counter = reachable[world, i]
        main = seat == actor and any(p[0][1] == 2 for p in actions)
        if main and depth:
            positions[world].append(i)
        for j, child, _, visits in used:
            if not visits:
                continue
            move = _wire(actions[j])
            verb = move[0][1]
            if verb == 2:
                continue
            start = main and len(actions) > 1 and verb in ACTIVE
            step = depth + int(start)
            prefix = (*moves, move)
            c = cond.get((world, i, j), 0)
            assert 0 <= c <= visits
            if not i and move in starts:
                stats["first"][1].add(world)
            if start:
                stats["submitted"][step].add(world)
                if prefix in prefixes:
                    stats["reference_submitted"][step].add(world)
            trace = (
                step,
                prefix,
                conditional or c > 0,
                dependent or c == visits,
                counter or (seat != actor and len(actions) > 1 and verb != 1),
            )
            if child >= 0:
                reachable[world, child] = trace
            elif step:
                record(world, trace, winner=-child - 1)
    for w, ids in positions.items():
        obs = search.diagnostic_positions(0, w, ids)
        assert len(obs["frames"]) == len(ids)
        for i, node in enumerate(ids):
            current = _slice(obs, i)
            assert int(current["frames"][0, 0]) == actor
            if int(current["global"][0, 0]) == fixture["turn"]:
                record(w, reachable[w, node], obs=current, endpoint=node)

    def counts(name):
        return [len(stats[name][k]) for k in range(1, 5)]

    winner = min(
        solved, key=lambda r: (r["needs_conditional"], r["conditional_seen"], r["steps"], not r["chosen"]), default=None
    )
    return {
        "expected_steps": fixture["steps"],
        "first_visited_worlds": len(stats["first"][1]),
        "first_hit": best in starts,
        **{
            name: counts(name)
            for name in (
                "submitted",
                "settled",
                "settled_supported",
                "settled_clean",
                "first_branch_settled",
                "reference_submitted",
                "reference_settled",
            )
        },
        "max_active_settled": max((k for k, v in stats["settled"].items() if v), default=0),
        "solved_any": bool(solved),
        "solved_worlds": len({r["world"] for r in solved}),
        "solved_chosen_branch": any(r["chosen"] for r in solved),
        "solved_exact_steps": any(r["steps"] == fixture["steps"] for r in solved),
        "solved_ordinary_support": any(not r["needs_conditional"] for r in solved),
        "solved_clean": any(not r["conditional_seen"] for r in solved),
        "solved_opponent_non_pass": any(r["opponent_non_pass"] for r in solved),
        "solved_verified": any(r["verified"] for r in solved),
        "witness": winner,
    }
