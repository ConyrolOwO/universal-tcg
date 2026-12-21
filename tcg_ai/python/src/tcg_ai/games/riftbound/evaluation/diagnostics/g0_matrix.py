"""G0 主线、独立消融与安全矩阵。题目的目标轨迹只传给投票后的审计。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_bench import MODEL
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import OUT, PREVIOUS, environment
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_options import bundle_options, options
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_runner import _asset, search
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import frame, load_model, read_json
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import ACTIVE, audit, partitions, prepare
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import options as p0_options
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_support import frames

MAIN = ("A", "G0-Lite", "G0-FastPass", "G0-Full")
ABLATIONS = ("G0-Stage", "G0-Vote")
WORLDS = 16
SEED = 100


def _stages(nodes):
    """只统计同一世界、同一行动方、不跨结束回合的主动请求。"""
    depth = {}
    submitted, returned = defaultdict(set), defaultdict(set)
    for w, i, actor, paths, edges, _ in nodes:
        if not i:
            depth[w, i] = 0
        if (w, i) not in depth:
            continue
        d = depth[w, i]
        main = actor == nodes[0][2] and any(p[0][1] == 2 for p in paths)
        if main and d:
            returned[d].add(w)
        for j, child, _, visits in edges:
            verb = paths[j][0][1]
            if not visits or verb == 2:
                continue
            active = main and len(paths) > 1 and verb in ACTIVE
            if active:
                submitted[d + 1].add(w)
            if child >= 0:
                depth[w, child] = d + int(active)
            else:
                returned[d + int(active)].add(w)
    return {
        name: [len(data[i]) for i in range(1, 5)] for name, data in (("submitted", submitted), ("returned", returned))
    }


def _witness(s, slot, case, req, nodes, conditional, result):
    """区分走过结算、逐边有非条件支持和整线真实重验。"""
    pending = {(w, 0): (req, False) for w in range(WORLDS)}
    verified = {(w, i) for w, i, same in result["verified"] if same}
    scores, supported, checked = set(), set(), set()
    for w, i, actor, paths, edges, _ in nodes:
        if (w, i) not in pending:
            continue
        r, needs_pass = pending[w, i]
        if r == 20:
            assert actor == nodes[0][2]
            obs = s.diagnostic_positions(slot, w, [i])
            assert int(obs["frames"][0, 1]) == r
            assert obs["global_player"][:, 1].tolist() == case["score"]
            scores.add(w)
            if not needs_pass:
                supported.add(w)
            if (w, i) in verified:
                checked.add(w)
            continue
        for j, child, _, visits in edges:
            if not visits or child < 0 or paths[j] not in case["trace"][r - 7]["targets"]:
                continue
            c = conditional.get((w, i, j), 0)
            assert 0 <= c <= visits
            pending[w, child] = (r + 1, needs_pass or c == visits)
    return dict(settled_worlds=len(scores), supported_worlds=len(supported), verified_worlds=len(checked))


def _vote(paths, names, result):
    actions = [p.tolist() for p in split_paths(result["actions"])]
    tally = []
    for j, a in enumerate(actions):
        votes = [w[j] for w in result["per_world_visits"]]
        accounts = {}
        for key in ("probe", "review"):
            counts = [w[j] for w in result.get(f"per_world_{key}_visits", [])]
            values = [w[j] for w in result.get(f"per_world_{key}_q", [])]
            if counts:
                assert all((n == 0) == (v is None) for n, v in zip(counts, values, strict=True))
                accounts[key] = sum(counts)
                accounts[key + "_q"] = (
                    sum(n * (v or 0) for n, v in zip(counts, values, strict=True)) / sum(counts)
                    if sum(counts)
                    else None
                )
        tally.append(
            dict(
                name=names[paths.index(a)],
                visits=sum(votes),
                prior=float(result["prior"][j]),
                logp=float(result["log_pi"][j]),
                q=float(result["q_means"][j]) if sum(votes) else None,
                worlds=sum(n > 0 for n in votes),
                chosen=a == result["best_action"],
                original=a == result["original_action"],
                **accounts,
            )
        )
    assert sum(r["visits"] + r.get("probe", 0) + r.get("review", 0) for r in tally) == result["completed_sims"]
    return tally


def _relay(ext, net, chunk, group, track, req, offset, version, bundle=False, graphs=None):
    wall = track == "wall"
    if group == "P6":
        if track != "fixed":
            raise ValueError("P6 仅作为同 128 模拟的额外对照")
        opts = dict(p0_options("D2+", 8, q=-6), parallel_worlds=True)
    else:
        opts = (bundle_options if bundle else options)(group, 8 if track == "fixed" else 64, 2000 if wall else 180000)
    variant = chunk[0]["variant"]
    decks = lib.DEFAULT_DECKS_DIR if variant == "base" else PREVIOUS / "decks" / variant
    p = ext.Feat4EnvPool(
        str(lib.DEFAULT_PACK_PATH),
        str(decks),
        len(chunk),
        known_to_viewer=True,
        fold_equivalent_runes=opts["unified_fold"],
        skip_forced=opts["skip_forced"],
        payment_version=0,
    )
    prepare(p, chunk, req)
    rows = []

    def inspect(s, results, trees):
        cond = dict(s.diagnostic_g0())
        for i, (c, r) in enumerate(zip(chunk, results, strict=True)):
            assert r["worlds_validated"] == WORLDS
            assert wall or r["reached_target_sims"]
            t = c["trace"][req - 7]
            row = audit(c, req, trees[i], r)
            row.update(_stages(trees[i]))
            row.update(_witness(s, i, c, req, trees[i], {(w, n, j): k for w, n, j, k in cond[i]}, r))
            assert row["resolved"] == bool(row["settled_worlds"])
            row.update(
                group=group,
                track=track,
                opts=opts,
                payment_version=0,
                worlds=WORLDS,
                primary=c["primary"],
                search_seed=SEED + offset + i,
                old_vote=t["names"][t["actions"].index(r["original_action"])],
                old_chosen=r["original_action"] in t["targets"],
                tally=_vote(t["actions"], t["names"], r),
                **_diagnostics(r),
            )
            rows.append(row)

    search(
        ext,
        net,
        p,
        len(chunk),
        opts,
        worlds=WORLDS,
        seed=SEED + offset,
        l1=wall and bundle,
        accelerated=bundle,
        graphs=graphs,
        version=version,
        after=inspect,
        submit=wall,
    )
    return rows


def _diagnostics(result):
    return {
        key: result[key]
        for key in (
            "completed_sims",
            "account",
            "bench",
            "fast_pass_steps",
            "fast_pass_us",
            "review_sims",
            "review_pairs",
            "verified",
            "reviewed",
            "response_reviews",
            "guarded",
            "timed_out",
        )
    }


def _safety(ext, model, group, case, track, kind, l1, bundle=False, graphs=None):
    opts = (bundle_options if bundle else options)(group, 64, 2000 if track == "wall" else 180000)
    pool = environment(ext, case, opts["unified_fold"])
    prepare(pool, [case])
    obs, paths, names, _ = frame(pool)
    assert obs["frames"][0, 1] == case["request"]
    rs, _ = search(
        ext,
        model,
        pool,
        1,
        opts,
        worlds=WORLDS,
        seed=SEED,
        l1=l1,
        version=_asset(MODEL),
        submit=True,
        accelerated=bundle,
        graphs=graphs,
    )
    r = rs[0]
    assert track == "wall" or r["reached_target_sims"]
    tally = _vote(paths, names, r)
    wire = r["best_action"]
    expected = case.get("expected_wire_paths", [])[:1]
    accepted = expected + [a["trace"][0]["wire"] for a in case.get("responses", []) if a["status"] == "quiet"]
    return dict(
        id=case["id"],
        kind=kind,
        track=track,
        group=group + ("+L1" if l1 else ""),
        opts=opts,
        best=names[paths.index(wire)],
        wire=wire,
        passed=wire[0][1] == 1,
        positive=bool(accepted),
        correct_first=wire in accepted if accepted else None,
        tally=tally,
        recycle=sum(a["visits"] for a in tally if a["name"].startswith("ResourceRecycle")),
        **_diagnostics(r),
    )


def _write(path, rows):
    with path.open("a", encoding="utf8") as dst:
        for r in rows:
            dst.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def _identity(ext):
    files = dict(
        model=MODEL,
        dll=ext.__file__,
        pack=lib.DEFAULT_PACK_PATH,
        emb=lib.DEFAULT_EMB_PATH,
        roots=PREVIOUS / "relay_cases.json",
        matrix=__file__,
    )
    meta = dict(
        gpu=torch.cuda.get_device_name(0),
        precision="cuda_bf16",
        torch=str(torch.__version__),
        worlds=WORLDS,
        seed=SEED,
        sha={name: _asset(file) for name, file in files.items()},
    )
    assert meta["sha"]["model"].startswith("b912a25d4a97") and torch.cuda.is_bf16_supported()
    return meta


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", nargs="+", default=["fixed", "wall"], choices=["fixed", "deep", "wall"])
    parser.add_argument("--safety", action="store_true")
    parser.add_argument("--bundle", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--groups", nargs="+", default=MAIN, choices=MAIN + ABLATIONS + ("P6",))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--req", nargs="+", type=int, choices=[7, 13])
    parser.add_argument("--prefix", default="")
    a = parser.parse_args()
    torch.set_num_threads(2)
    ext = lib.local_bridge()
    meta = _identity(ext)
    model = load_model(ext, device="cuda")
    stem = a.prefix + ("safety" if a.safety else "relay")
    directory = OUT.with_name("v5-g0-g1-bundle") if a.bundle else OUT
    graphs = None
    if a.bundle:
        meta.update(bundle=True, wall_l1=not a.safety, graphs=a.graphs)
    if a.graphs:
        if not a.bundle or a.tracks != ["wall"]:
            parser.error("--graphs requires --bundle --tracks wall")
        from tcg_ai.games.riftbound.evaluation.diagnostics.bundle_graphs import prepare_graphs
        from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import positions

        graphs, record = prepare_graphs(ext, model, positions())
        (directory / (stem + "_capture.json")).write_text(json.dumps(record, indent=2), encoding="utf8")
    path = directory / (stem + ".jsonl")
    meta_file = directory / (stem + "_meta.json")
    if path.exists() and (not a.resume or json.loads(meta_file.read_text(encoding="utf8")) != meta):
        raise RuntimeError("有旧记录，需同一版本显式续跑")
    meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            root = r["id"] if a.safety else (r["req"], r["seed"], r["variant"])
            done.add((r["track"], r["group"], root))
    cases = read_json("relay_cases.json")
    _relay(ext, model, [cases[0]], "G0-Full", "fixed", 7, 0, meta["sha"]["model"], a.bundle)
    for track in a.tracks:
        if a.safety:
            suites = [
                ("star", read_json("task3_star.json")),
                ("rescue", read_json("task3_rescue.json")),
                ("s156", [r for r in frames() if r["id"] == "R1_G2_S156"]),
            ]
            for kind, items in suites:
                for case in items:
                    for g in a.groups:
                        for l1 in [False, True] if track == "wall" and g in ("A", "G0-Full") else [False]:
                            if (track, g + ("+L1" if l1 else ""), case["id"]) in done:
                                continue
                            row = _safety(ext, model, g, case, track, kind, l1, a.bundle, graphs)
                            _write(path, [row])
                            print(track, row["group"], case["id"], row["best"], row["completed_sims"], flush=True)
            continue
        size = {"fixed": 14, "deep": 6, "wall": 1}[track]
        for req in a.req or ([7, 13] if track == "fixed" else [7]):
            for g in [*a.groups, *(ABLATIONS if a.ablate and req == 7 else ())]:
                for cohort in partitions(cases):
                    for start in range(0, len(cohort), size):
                        chunk = cohort[start : start + size]
                        prev = [(track, g, (req, c["seed"], c["variant"])) in done for c in chunk]
                        if all(prev):
                            continue
                        assert not any(prev)
                        rows = _relay(ext, model, chunk, g, track, req, start, meta["sha"]["model"], a.bundle, graphs)
                        _write(path, rows)
                        print(
                            track,
                            req,
                            g,
                            chunk[0]["variant"],
                            start,
                            len(rows),
                            sum(r["resolved"] for r in rows),
                            round(rows[0]["bench"]["wall_ms"]),
                            flush=True,
                        )


if __name__ == "__main__":
    _main()
