"""在完成投票后按世界回溯复核路径，独立判定原方案和应变是否到达公开目标。"""

import argparse
import json
from collections import Counter

import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures import is_solved
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_bench import MODEL, _restore
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_goals import audit_fixture
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import environment
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_options import bundle_options
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_runner import _asset, search
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import load_model, read_json

OUT = lib.ROOT / "target/v5-g0-g1-bundle"


def verdict(planned, counter, achieved, reason):
    """仅对原本达标的方案统计三类结果，保留未决和未达标提名。"""
    if not planned:
        return "non_target"
    if counter is None:
        return "plan_hit" if reason == "plan" and achieved else "unresolved"
    if achieved:
        return "adapted_hit"
    return "interrupted" if reason in {"terminal", "end_turn", "turn_changed"} else "unresolved"


def responses(s, tree, fixture, result):
    """按父边恢复中间落点和反制节点，不向对手视角查询未公开状态。"""
    pred = {}
    active = set()
    for w, i, actor, paths, edges, _auto in tree:
        # 宽 Beam 可能未接纳 EndTurn。是否为同回合安静主阶段由公开观察判定。
        if actor == fixture["actor"]:
            active.add((w, i))
        for j, child, _, n in edges:
            if child >= 0 and n:
                pred[w, child] = (i, paths[j][0][1])
    rows = []
    for w, (target, end, counter, steps, reason, winner) in result["response_reviews"]:

        def hit(i, world=w):
            return (world, i) in active and is_solved(fixture, s.diagnostic_positions(0, world, [i]))

        path = []
        node = end
        while node:
            parent, verb = pred[w, node]
            path.append((parent, verb, node))
            node = parent
        path.reverse()
        planned = hit(target)
        if counter is None:
            achieved = reason == "plan" and hit(end)
        else:
            # 不能把分歧前一度达标误报为应变成功。
            post = [i for i, (parent, _, _) in enumerate(path) if parent == counter]
            assert post or (counter == end and winner is not None)
            if post:
                assert path[post[0]][1] != 1
            achieved = winner == fixture["actor"]
            if post:
                achieved |= any(hit(child) for _, _, child in path[post[0] :])
        rows.append(
            dict(
                world=w,
                planned_node=target,
                planned_hit=planned,
                actual_node=end,
                counter=counter,
                steps=steps,
                reason=reason,
                winner=winner,
                achieved=achieved,
                path=path,
                verdict=verdict(planned, counter, achieved, reason),
            )
        )
    return rows


@torch.inference_mode()
def main():
    """六题逐世界完成全量复核，独立于计时和原发牌见证。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ext = lib.local_bridge()
    net = load_model(ext, device="cuda")
    rows = []
    for fixture in read_json("fixtures.json"):
        case = {"fixture": fixture}
        pool = environment(ext, case, True)
        _restore(pool, case)
        row = dict(id=fixture["id"])

        def inspect(s, results, trees, f=fixture, record=row):
            r = results[0]
            assert r["completed_sims"] == 1024
            record.update(audit_fixture(s, trees[0], f, r["best_action"], r["verified"]))
            record["reviews"] = responses(s, trees[0], f, r)
            record["counts"] = dict(Counter(x["verdict"] for x in record["reviews"]))
            record["counters"] = sum(x["counter"] is not None for x in record["reviews"])
            record["adapted"] = sum(x["steps"] > 0 for x in record["reviews"])
            record["new_hits"] = sum(
                x["counter"] is not None and not x["planned_hit"] and x["achieved"] for x in record["reviews"]
            )

        opts = bundle_options("G0-Full", deadline=200000)
        if args.long:
            opts.update(adapt_steps=64, max_depth=96)
        row["options"] = opts
        search(ext, net, pool, 1, opts, l1=True, accelerated=True, version=_asset(MODEL), after=inspect)
        rows.append(row)
        print(row["id"], row["counts"], row["counters"], row["adapted"])
    path = OUT / ("tree_reviews_long.json" if args.long else "tree_reviews.json")
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
