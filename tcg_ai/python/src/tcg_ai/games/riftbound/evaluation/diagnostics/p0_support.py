"""额外的折叠一致性与链上静止延伸对照。"""

import argparse
import json

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.common.assets import optional_default
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import env, frame, load_model, read_json, write_json
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import GROUPS, options, prepare, search


def find_split(ext):
    """按 T5 原生选票 11 项含 8 个符文的条件恢复旧局面，固化原生历史。"""
    pool = env(ext)
    decks = list(pool.deck_ids)
    setup = [decks.index("budapest-06"), decks.index("budapest-04"), 6001]
    for first in [0, None, 1]:
        for temp, eps in [
            (0.6, 0.02),
            (0.65, 0.05),
            (0.0, 0.0),
            (0.65, 0.025),
            (0.6, 0.04),
            (0.65, 0.0),
            (0.6, 0.0),
            (0.7, 0.05),
            (-1, 0),
        ]:
            pool.reset([tuple(setup)], first_seat=first)
            history = []
            for _ in range(160):
                obs, ps, ns, _ = frame(pool)
                turn = int(obs["global"][0, 0])
                if turn > 5:
                    break
                if turn == 5 and len(ps) == 11 and sum(n.startswith("Resource") for n in ns) == 8 and "EndTurn" in ns:
                    root = dict(
                        setup=setup, first=first, history=history, temp=temp, eps=eps, request=int(obs["frames"][0, 1])
                    )
                    f = env(ext, fold=True)
                    prepare(f, [root])
                    _, paths, names, _ = frame(f)
                    if len(paths) == 7:
                        counts = []
                        for unified in [False, True]:
                            s = ext.Feat4MctsBatchSearch(
                                f, [0], num_worlds=1, seed=100, options={"unified_fold": unified}
                            )
                            wave = s.observe_leaves()
                            counts.append(int(wave["rows"][0][3]))
                            if unified:
                                from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths

                                assert [p.tolist() for p in split_paths(wave["sequences"])] == paths
                        assert counts == [11, 7]
                        write_json("split.json", dict(**root, native=ns, folded=names, search_width=counts))
                        print("split", first, temp, eps, root["request"], counts)
                        return
                act = pool.tactical_actions(temp, eps)[0][1] if temp >= 0 else ps[0]
                history.append(act)
                if pool.step([(0, act)])[0] is not None:
                    break
    raise RuntimeError("未找到 11/7 差异")


def frames():
    """恢复历史帧，保留有实证反制、严格星落和不可救锚点。"""
    raw = json.loads((optional_default("frame_manifest.json")).read_text(encoding="utf8"))
    return [
        r for r in raw if r["id"] in ("R1_G2_S156", "hostile_target_4512055_135") or "strict_falling_star" in r["tags"]
    ]


def verify_windows(ext):
    """同一原生路径在两种环境逐帧比对。回收再过须能重开己方机会。"""
    pools = {}
    rows = []
    for c in read_json("relay_cases.json"):
        variant = c["variant"]
        if variant not in pools:
            pools[variant] = [env(ext, variant=variant, fold=f) for f in (False, True)]
        raw, folded = pools[variant]
        for p in (raw, folded):
            prepare(p, [c], 7)
        for t in c["trace"]:
            a, actions, _, _ = frame(raw)
            b, legal, _, _ = frame(folded)
            assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
            path = t["targets"][0]
            assert path in actions and path in legal
            for p in (raw, folded):
                assert p.step([(0, path)])[0] is None
        assert np.array_equal(raw.observe()["global_player"], folded.observe()["global_player"])
        for req in (10, 12, 17):
            for fold, pool in enumerate((raw, folded)):
                prepare(pool, [c], req)
                o, ps, names, _ = frame(pool)
                assert o["frames"][0, 0] == 1 and "Pass" in names
                i = next(i for i, n in enumerate(names) if n.startswith("ResourceRecycle"))
                pool.step([(0, ps[i])])
                _, paths, after, _ = frame(pool)
                pool.step([(0, paths[after.index("Pass")])])
                obs, _, resumed, _ = frame(pool)
                assert obs["frames"][0, 0] == 0 and "Pass" in resumed
                assert obs["frames"][0, 1] == req + 2
                rows.append(dict(seed=c["seed"], variant=variant, fold=fold, req=req, before=names, resumed=resumed))
    assert len(rows) == 348
    write_json("windows.json", rows)
    print("windows", len(rows), "discipline", sum(any("discipline" in n for n in r["resumed"]) for r in rows))


def votes(ext, model):
    """同一主例按根动作拆分先验、世界覆盖、根票与均值，未访问时不解释 Q。"""
    from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths

    case = read_json("relay_cases.json")[0]
    assert case["seed"] == 1 and case["variant"] == "base"
    rows = []
    for req in (13, 7):
        for group, q in (("A", 0), ("D2+", 0), ("D2+", -6)):
            opts = options(group, 64, q=q)
            pool = env(ext, fold=opts["unified_fold"])
            prepare(pool, [case], req)
            result = search(ext, model, pool, 1, opts, 16)[0][0]
            assert result["reached_target_sims"]
            trace = case["trace"][req - 7]
            for j, seq in enumerate(split_paths(result["actions"])):
                wire = seq.tolist()
                hits = [v[j] for v in result["per_world_visits"]]
                row = dict(
                    req=req,
                    group=group,
                    q=q,
                    action=trace["names"][trace["actions"].index(wire)],
                    target=wire in trace["targets"],
                    best=wire == result["best_action"],
                    prior=float(result["prior"][j]),
                    visits=sum(hits),
                    worlds=sum(n > 0 for n in hits),
                    mean=float(result["q_means"][j]) if sum(hits) else None,
                    per_world=hits,
                )
                rows.append(row)
                if row["target"] or row["best"]:
                    print(row, flush=True)
    write_json("votes.json", rows)


def main():
    """在独立帧上检查各模式是否选择 Pass 或根响应。"""
    a = argparse.ArgumentParser()
    a.add_argument("--mode", choices=["split", "s156", "quiet", "rescue", "windows", "votes"], required=True)
    args = a.parse_args()
    torch.set_num_threads(2)
    ext = lib.local_bridge()
    if args.mode == "windows":
        verify_windows(ext)
        return
    if args.mode == "split":
        find_split(ext)
        return
    model = load_model(ext, device="cuda")
    if args.mode == "votes":
        votes(ext, model)
        return
    rows = []
    items = frames()
    if args.mode == "quiet":
        items = [r for r in items if "strict_falling_star" not in r["tags"]] + read_json("task3_star.json")
    if args.mode == "rescue":
        items = read_json("task3_rescue.json")
        if isinstance(items, dict):
            items = [items]
    for r in items:
        if args.mode == "s156" and r["id"] != "R1_G2_S156":
            continue
        for g in GROUPS if args.mode == "s156" else ["A", "D2+"]:
            pool = env(ext, fold=g.startswith(("D", "B")))
            prepare(pool, [r])
            obs, ps, ns, _ = frame(pool)
            assert r.get("request", int(obs["frames"][0, 1])) == int(obs["frames"][0, 1])
            for q in [0] if args.mode == "s156" else [0, 2, -6]:
                opts = options(g, 64 if args.mode == "s156" else 32, q=q)
                # 救赛点帧出现宽度递增，重复候选须满足引擎 1e-5 一致性校验。
                use_bf16 = args.mode != "rescue"
                result = search(ext, model, pool, 1, opts, 16 if args.mode == "s156" else 4, autocast=use_bf16)[0][0]
                from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths

                visits = np.array(result["per_world_visits"]).sum(axis=0)
                paths = [p.tolist() for p in split_paths(result["actions"])]
                vote = {ns[ps.index(p)]: int(v) for p, v in zip(paths, visits, strict=True)}
                best = ns[ps.index(result["best_action"])]
                expected = r.get("expected_wire_paths", [])
                path = result["best_action"]
                accepted = [a["trace"][0]["wire"] for a in r.get("responses", []) if a["status"] == "quiet"]
                if expected and expected[0] not in accepted:
                    accepted.append(expected[0])
                first_ok = path in accepted
                row = dict(
                    id=r["id"],
                    expected_first=expected[:1],
                    accepted=accepted,
                    correct_first=first_ok,
                    group=g,
                    q=q,
                    precision="bf16" if use_bf16 else "fp32",
                    options=opts,
                    best=best,
                    wire=result["best_action"],
                    root=vote,
                    priors=[float(x) for x in result["prior"]],
                    recycle=sum(v for n, v in vote.items() if n.startswith("ResourceRecycle")),
                    **result["account"],
                )
                print(r["id"], g, q, best, row["recycle"], flush=True)
                rows.append(row)
    write_json(args.mode + ".json", rows)


if __name__ == "__main__":
    main()
