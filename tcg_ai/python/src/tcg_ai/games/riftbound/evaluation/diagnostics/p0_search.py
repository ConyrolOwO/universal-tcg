"""V5 P0 原生搜索与路径审计。只读逐边数据，不将夹具目标输入策略。"""

import argparse
import time
from collections import Counter

import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.common.inference.policy import evaluate_mcts_wave
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import OUT, env, load_model, read_json, write_json

GROUPS = ("A", "B", "C1", "C2", "D1", "D2")
ACTIVE = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17}


def options(group, sims=32, deadline=180000, q=0):
    """创建互相正交的搜索选项，扩展组 D+ 仅叠加局部选参。"""
    base = group.rstrip("+")
    fold = base.startswith(("D", "B"))
    return dict(
        sims_per_world=sims,
        max_depth=64,
        quiescence_depth=abs(q),
        deadline_ms=deadline,
        exploration={"1": "first_visit", "2": "gumbel_sh"}.get(base[-1], "puct"),
        unified_fold=fold,
        skip_forced=fold,
        local_parameters=group.endswith("+"),
        pass_extension=q < 0,
    )


def prepare(pool, cases, req=None):
    """按请求数对齐原生历史，并校验回放未提前结束。"""
    seats = {c.get("first", 0) for c in cases}
    assert len(seats) == 1
    pool.reset([tuple(c["setup"]) for c in cases], first_seat=seats.pop())
    histories = [c["history"] + [t["targets"][0] for t in c.get("trace", []) if req and t["req"] < req] for c in cases]
    for n in range(max(map(len, histories))):
        actions = [(i, h[n]) for i, h in enumerate(histories) if n < len(h)]
        winners = pool.step(actions)
        if any(w is not None for w in winners):
            raise RuntimeError("回放未达到约定根已提前结束")


def counted_tree(nodes):
    """按世界计已回传边与多选父节点。主动动作有一支回到主阶段或终局才计完成。"""
    counts = Counter(native=0, multi=0, active=0, auto=0, max_multi=0, max_active=0, max_native=0)
    depths = {}
    pending = {}
    settled = set()
    counts.update(multi_nodes=0, settled=0, max_settled=0)
    for w, i, actor, actions, used, auto in nodes:
        if i == 0:
            depths[w, 0] = (0, 0, 0)
        if (w, i) not in depths:
            continue
        key = pending.get((w, i))
        main = any(p[0][1] == 2 for p in actions)
        if key is not None and main:
            settled.add(key)
            counts["max_settled"] = max(counts["max_settled"], depths[w, i][2])
            key = None
        counts["multi_nodes"] += int(len(actions) > 1 and any(edge[3] for edge in used))
        for j, child, _, visits in used:
            if not visits:
                continue
            mult = int(len(actions) > 1)
            active = int(mult and actor == nodes[0][2] and actions[j][0][1] in ACTIVE and main)
            old = depths[w, i]
            d = (old[0] + 1, old[1] + mult, old[2] + active)
            current = (w, i, j) if active else key
            if current is not None:
                if child < 0:
                    settled.add(current)
                    counts["max_settled"] = max(counts["max_settled"], d[2])
                else:
                    pending[w, child] = current
            depths[w, child] = d
            counts.update(native=1, multi=mult, active=active, auto=int(auto))
            for k, x in zip(("max_native", "max_multi", "max_active"), d, strict=True):
                counts[k] = max(counts[k], x)
    counts["settled"] = len(settled)
    return dict(counts)


def audit(case, req, nodes, result):
    """沿同一世界严格匹配原生前缀，多个魅惑副本均算合法。"""
    trace = case["trace"][req - 7 :]
    tree = {(w, i): (paths, edges) for w, i, _, paths, edges, _ in nodes}
    candidates = [(w, 0) for w, i in tree if i == 0]
    calls = []
    depth = req
    first = {}
    entered = {}
    for t in trace:
        nxt = []
        r = t["req"]
        ticks = []
        for w, i in candidates:
            paths, edges = tree[w, i]
            target = [j for j, p in enumerate(paths) if p in t["targets"]]
            if target:
                entered[r] = True
            for j, child, sim, n in edges:
                if j in target and n:
                    ticks.append(sim)
                    if child >= 0:
                        nxt.append((w, child))
        if ticks:
            first[r] = min(ticks)
            depth = r + 1
        calls.append(len(nxt))
        if not nxt:
            break
        candidates = nxt
    best = result["best_action"]
    return dict(
        seed=case["seed"],
        variant=case["variant"],
        field=case["field"],
        req=req,
        legal=len(trace[0]["actions"]),
        target_legal=bool(trace[0]["targets"]),
        admitted=len(result["prior"]),
        in_tree=req in entered,
        visited=req in first,
        sim_first=first.get(req),
        claimed=depth >= 13,
        charm_in=13 in entered,
        charm_visited=13 in first,
        charm_first=first.get(13),
        destination=depth >= 16,
        combat=depth >= 18,
        resolved=depth >= 20,
        combat_sim=first.get(17),
        resolved_sim=first.get(19),
        last_req=depth,
        combat_own_view=depth >= 19,
        coverage=calls,
        chosen=best in trace[0]["targets"],
        best=best,
        best_name=trace[0]["names"][trace[0]["actions"].index(best)],
    )


@torch.inference_mode()
def search(ext, model, pool, n, opts, worlds=4, seed=100, autocast=True):
    """运行多根波次，不将诊断树导出开销计入搜索时间。"""
    start = time.perf_counter()
    s = ext.Feat4MctsBatchSearch(pool, list(range(n)), num_worlds=worlds, seed=seed, options=opts)
    calls = Counter()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        while not s.is_done():
            wave = s.observe_leaves()
            calls.update(r[0] for r in wave["rows"])
            if not wave["rows"] and s.is_done():
                break
            s.apply_leaf_evaluations(evaluate_mcts_wave(model, s, wave))
    results = s.finish()
    seconds = time.perf_counter() - start
    trees = dict(s.diagnostic_tree())
    for i, r in enumerate(results):
        r["account"] = dict(
            **counted_tree(trees[i]),
            evaluations=calls[i],
            sims=r["completed_sims"],
            timeout=r["timed_out"],
            qsteps=r["quiescence_steps"],
            batch_s=seconds,
        )
    return results, trees


def partitions(cases):
    """同一对的两侧固定在相同槽号，保持搜索种子、动作顺序和世界抽样对应。"""
    base = {c["seed"]: c for c in cases if c["variant"] == "base"}
    for field in sorted({c["field"] for c in base.values()}):
        regular = [c for c in base.values() if c["field"] == field]
        yield regular
        counter = [c for c in cases if c["variant"] == field]
        if counter:
            assert [c["seed"] for c in counter] == [c["seed"] for c in regular]
            yield counter


def main():
    """在同一批对局上依次运行矩阵，按配置和战场断点续跑。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--groups", nargs="+", default=GROUPS)
    parser.add_argument("--req", nargs="+", type=int, default=[13, 7])
    parser.add_argument("--sims", type=int, default=32)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--q", nargs="+", type=int, default=[0])
    parser.add_argument("--prefix", default="p0")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ext = lib.local_bridge()
    model = load_model(ext, device="cuda")
    cases = read_json("relay_cases.json")
    batches = list(partitions(cases))
    for q in args.q:
        for req in args.req:
            for g in args.groups:
                opts = options(g, args.sims, q=q)
                for k, original in enumerate(batches):
                    if args.limit and k:
                        break
                    chunk = original[: args.limit or None]
                    path = f"{args.prefix}/{g}_req{req}_q{q}_{k}.json"
                    (OUT / args.prefix).mkdir(exist_ok=True)
                    if (OUT / path).exists():
                        prev = read_json(path)
                        assert (
                            len(prev) == len(chunk) and prev[0]["options"] == opts and prev[0]["worlds"] == args.worlds
                        )
                        continue
                    pool = env(ext, len(chunk), chunk[0]["variant"], opts["unified_fold"])
                    prepare(pool, chunk, req)
                    results, trees = search(ext, model, pool, len(chunk), opts, args.worlds)
                    rows = []
                    for i, (case, r) in enumerate(zip(chunk, results, strict=True)):
                        assert r["reached_target_sims"], r["account"]
                        row = audit(case, req, trees[i], r)
                        rows.append(
                            dict(
                                group=g,
                                options=opts,
                                q=q,
                                worlds=args.worlds,
                                search_seed=100 + i,
                                **row,
                                **r["account"],
                            )
                        )
                    write_json(path, rows)
                    print(
                        path,
                        len(rows),
                        [sum(r[t] for r in rows) for t in ("visited", "charm_visited", "resolved", "chosen")],
                        round(rows[0]["batch_s"], 2),
                        flush=True,
                    )
                    del trees, results, pool


if __name__ == "__main__":
    main()
