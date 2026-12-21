"""按上一轮同一批原生根轮换复测 G0-Full，长局和分段同步诊断单独报告"""

import argparse
import json

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.games.riftbound.evaluation.diagnostics.bundle_long import OUT
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_bench import SEED, _metadata, _restore
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import OUT as OLD
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import environment, positions
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_options import bundle_options
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_runner import search
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import load_model, read_json

BASE = "G0-Full"
CACHED = BASE + "+L1"


def _roots():
    meta = json.loads((OLD / "taskC_meta.json").read_text(encoding="utf8"))
    records = [json.loads(s) for s in (OLD / "taskC_runs.jsonl").read_text(encoding="utf8").splitlines()]
    reference = {r["id"]: r["root_hash"] for r in records if r["group"] == BASE and r["track"] == "equal"}
    lookup = {r["id"]: dict(r, reference=reference[r["id"]]) for r in positions()}
    roots = [lookup[i] for i in meta["ids"]]
    assert len(roots) == len(reference) == len(set(reference.values())) == 24
    data = json.loads((OUT / "timing_long_inputs.json").read_text(encoding="utf8"))
    long = [r for batch in data for r in batch["roots"]]
    long.sort(key=lambda r: (-r["pages"], -r["tokens"]))
    return roots, long[:2], meta


def _measure(ext, model, case, pool, meta, group, deadline, *, profile=False, sims=64, worlds=16, graphs=None):
    obs, paths, _, h = _restore(pool, case)
    assert case.get("reference", h) == h
    opts = bundle_options(BASE, sims=sims, deadline=deadline)
    results, _ = search(
        ext,
        model,
        pool,
        1,
        opts,
        worlds=worlds,
        seed=SEED,
        l1=group == CACHED,
        version=meta["model_sha"],
        submit=True,
        accelerated=True,
        profile=profile,
        graphs=graphs,
    )
    r = results[0]
    assert r["best_action"] in paths and r["worlds_validated"] == worlds
    visits = {
        key: np.array(r[f"per_world_{prefix}visits"]).sum(axis=0).tolist()
        for key, prefix in (("ordinary", ""), ("probe", "probe_"), ("review", "review_"))
    }
    completed = r["completed_sims"]
    assert sum(map(sum, visits.values())) == completed
    assert r["reached_target_sims"] == (completed == worlds * sims)
    assert completed == worlds * sims or deadline == 2000
    bench = r["bench"]
    assert abs(sum(bench["stages_ms"].values()) - bench["wall_ms"]) < 1e-4
    assert bench["rows"] == bench["forward_rows"] + bench["previous"] + bench["same"]
    return {
        "id": case["id"],
        "kind": case["kind"],
        "seed": case["seed"],
        "root_hash": h,
        "turn": int(obs["global"][0, 0]),
        "request": int(obs["frames"][0, 1]),
        "tokens": int(obs["frames"][0, 4]),
        "pages": int(obs["frames"][0, 9]),
        "legal": len(paths),
        "group": group,
        "track": "clock" if deadline == 2000 else "equal",
        "opts": opts,
        "worlds": worlds,
        "best": r["best_action"],
        "actions": [p.tolist() for p in split_paths(r["actions"])],
        "votes": visits,
        "completed_sims": completed,
        "over_2s": bench["wall_ms"] > 2000,
        **bench,
        **{
            key: r[key]
            for key in (
                "reached_target_sims",
                "guarded",
                "timed_out",
                "world_validate_us",
                "tree_advance_us",
                "encode_us",
                "vote_us",
                "fast_pass_us",
                "fast_pass_steps",
                "review_sims",
                "review_pairs",
            )
        },
    }


def _schedule(roots):
    for i, case in enumerate(roots):
        budgets = (200_000, 2000) if i % 2 == 0 else (2000, 200_000)
        for j, deadline in enumerate(budgets):
            # 两个预算的先后顺序和 L1 的先后顺序独立轮换，每四根一周期。
            groups = (BASE, CACHED) if (i // 2 + j + i) % 2 == 0 else (CACHED, BASE)
            for name in groups:
                yield case, name, deadline


def _append(path, row):
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _load(path, resume):
    if not path.exists():
        return {}
    if not resume:
        raise ValueError("已有计时记录，禁止覆盖，续跑须传 --resume")
    lines = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    rows = {}
    for r in lines:
        ms = r["opts"]["deadline_ms"]
        assert r["opts"] == bundle_options(BASE, deadline=ms)
        rows[r["id"], r["group"], ms] = r
    assert len(rows) == len(lines)
    return rows


@torch.inference_mode()
def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--repeat", action="store_true", help="同配置完整复测，结果与首轮隔离")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.graphs = args.graphs or args.ordered
    torch.set_num_threads(2)
    ext = local.local_bridge()
    roots, extra, original = _roots()
    cases = roots + extra
    meta = _metadata(ext, args.gpu, cases)
    meta.update(accelerated=True, native_key=True, split_visits=True, adapt_steps=24)
    for name in ("model_sha", "pack_sha", "embedding_sha", "fixtures_sha", "extra_sha", "duels_sha"):
        assert meta[name] == original[name]
    model = load_model(ext, device="cuda" if args.gpu else "cpu")
    if not args.gpu:
        for case in cases:
            pool = environment(ext, case, True)
            _restore(pool, case)
            if case["kind"] == "long":
                r = _measure(ext, model, case, pool, meta, CACHED, 200_000, sims=2, worlds=2)
                print(case["id"], r["tokens"], r["legal"], r["completed_sims"])
        return

    assert meta["device"] == original["device"] and torch.cuda.is_bf16_supported()
    assert meta["rayon"] == original["rayon"] and meta["precision"] == original["precision"]
    path = OUT / "ordered" if args.ordered else OUT / "graphs" if args.graphs else OUT
    if args.repeat:
        path = path / "repeat"
    path.mkdir(parents=True, exist_ok=True)
    graphs = None
    if args.graphs:
        from tcg_ai.games.riftbound.evaluation.diagnostics.bundle_graphs import prepare_graphs

        meta["graphs"] = True
        if args.ordered:
            meta["ordered_graphs"] = True
        graphs, record = prepare_graphs(ext, model, roots, ordered=args.ordered)
        (path / "timing_graph_warm.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
        print("graph warm", record["cold_seconds"], record["buckets"], flush=True)
    config = path / "timing_meta.json"
    data = path / "timing_runs.jsonl"
    traces = path / "timing_profile.jsonl"
    if config.exists():
        assert json.loads(config.read_text(encoding="utf8")) == meta
    else:
        config.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    done, split = _load(data, args.resume), _load(traces, args.resume)
    warm = dict(read_json("relay_cases.json")[-1], id="warm", kind="warm", req=7)
    for name in (BASE, CACHED):
        _measure(ext, model, warm, environment(ext, warm, True), meta, name, 200_000, sims=8, graphs=graphs)

    pools = {}

    def run(case, group, ms, *, profile=False):
        variant = case.get("variant", "base")
        if variant not in pools:
            pools[variant] = environment(ext, case, True)
        return _measure(ext, model, case, pools[variant], meta, group, ms, profile=profile, graphs=graphs)

    for case, name, deadline in _schedule(cases):
        key = case["id"], name, deadline
        if key in done:
            continue
        row = run(case, name, deadline)
        _append(data, row)
        done[key] = row
        print(len(done), *key, row["completed_sims"], round(row["wall_ms"], 2), flush=True)
    assert len(done) == 4 * len(cases)
    # 单独重跑一组完整搜索，分段同步不得挤占硬限或改写正式结果。
    missed = {
        r["id"]
        for r in done.values()
        if r["group"] == CACHED and r["track"] == "clock" and not r["reached_target_sims"]
    }
    slowest = max(
        (r for r in done.values() if r["group"] == CACHED and r["track"] == "equal" and r["kind"] != "long"),
        key=lambda r: r["wall_ms"],
    )
    for case in cases:
        if case["id"] not in missed | {slowest["id"]} and case["kind"] not in ("wide", "long"):
            continue
        key = case["id"], CACHED, 200_000
        if key in split:
            continue
        row = run(case, CACHED, 200_000, profile=True)
        assert row["root_hash"] == done[key]["root_hash"]
        _append(traces, row)
        print("profile", case["id"], row["wall_ms"], flush=True)


if __name__ == "__main__":
    _main()
