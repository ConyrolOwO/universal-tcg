"""V5 任务 4 的逐根计时和低频威胁分层诊断，默认只跑 CPU 自检"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.assets import optional_default
from tcg_ai.common.inference.policy import evaluate_mcts_wave
from tcg_ai.games.riftbound.evaluation.diagnostics.bench_cache import _Cache, _check_keys
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import counted_tree

OUT = local.ROOT / "target/v5-p0-feasibility"
SNAPS = optional_default("relay_probe").parent
SEARCH_SEED = 100
PROFILES = (16, 8, 4)
# 诊断基线 CSV 的前八个实际根，依行序取前缀，不按搜索结果筛选。
FIXTURES = (
    (1, "forge-of-the-fluft", 24),
    (2, "rakelstake", 24),
    (4, "hunters-circle", 23),
    (6, "forge-of-the-fluft", 25),
    (7, "rakelstake", 23),
    (9, "hunters-circle", 22),
    (14, "forge-of-the-fluft", 26),
    (16, "hunters-circle", 20),
)


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save(name, value):
    path = OUT / f"task4_{name}.json"
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _load_start(pool, fixture):
    seed, field, legal = fixture
    decks = [pool.deck_ids.index(name) for name in ("budapest-master-yi", "manila-riven")]
    pool.reset([(*decks, seed)], first_seat=0)
    for _ in range(64):
        batch = pool.observe_and_legal_batch([0], limit=4096)
        if len(batch["forced_slots"]):
            pool.step([(0, batch["forced_paths"][0])])
            continue
        obs, seq = batch["observation"], batch["sequences"]
        names = action_names(obs, seq, pool.card_ids)
        turn = int(obs["global"][0, 0])
        request = int(obs["frames"][0, 1])
        if turn < 5:
            action = next(
                (
                    i
                    for i, n in enumerate(names)
                    if n.startswith("Play") and ("master-yi-tempered" in n or "riven-deserter" in n)
                ),
                0,
            )
        elif request == 7:
            action = next(i for i, n in enumerate(names) if n.startswith("Move") and field in n)
        elif request == 13:
            assert turn == 5 and obs["global_player"][:, 1].tolist() == [1, 0]
            assert len(names) == legal and any("charm" in n for n in names)
            return obs
        else:
            action = names.index("Pass")
        pool.step([(0, split_paths(seq)[action].tolist())])
    raise AssertionError("未能复现 T5 req 13")


def _depths(search):
    # 在墙钟结束后读调试树。终局也算走了一条边，超时前只展开但没回传的边不计。
    counts = counted_tree(search.diagnostic_tree()[0][1])
    return {
        "max_visited_depth": counts["max_native"],
        "max_decision_depth": counts["max_multi"],
        "max_active_depth": counts["max_active"],
    }


def _smoke(ext, pool, model, version, *, bf16=False):
    for fixture in FIXTURES:
        _load_start(pool, fixture)
    _load_start(pool, FIXTURES[0])
    search = ext.Feat4MctsBatchSearch(
        pool, [0], num_worlds=4, seed=SEARCH_SEED, options={"sims_per_world": 8, "deadline_ms": 60_000}
    )
    cache = _Cache(version, enabled=True)
    deltas = []
    mutations = set()
    while not search.is_done():
        wave = search.observe_leaves()
        mutations.update(_check_keys(wave, version))
        expected = evaluate_mcts_wave(model, search, wave)
        actual = cache.evaluate(model, search, wave)
        # 同一观察换绑定，强制验证跨波复用和地址回填，不计入性能统计。
        rebound = {**wave, "rows": [(slot, leaf + 1000, *rest) for slot, leaf, *rest in wave["rows"]]}
        replay = cache.evaluate(model, search, rebound)
        for old, new, again in zip(expected, actual, replay, strict=True):
            assert old[:2] == new[:2] and (new[0], new[1] + 1000, *new[2:]) == again
            deltas.append([abs(old[2] - new[2]), max(abs(np.subtract(old[3], new[3])))])
        search.apply_leaf_evaluations(actual)
    out = search.finish()[0]
    assert cache.previous >= (cache.rows - cache.bypass) // 2 > 0 and out["completed_sims"] == 32
    delta = np.max(deltas, axis=0)
    if not bf16:
        assert delta[0] < 1e-4 and delta[1] < 1e-3
    return {
        "checked_fixtures": len(FIXTURES),
        "version_miss": True,
        "one_bit_misses": sorted(mutations),
        "rebound_included": True,
        "max_abs_v_logpi": delta.tolist(),
        **cache.stats(),
        **_depths(search),
    }


def _measure(ext, pool, model, version, root, worlds, deadline, enabled, target=1024):
    options = {
        "sims_per_world": target // worlds,
        "deadline_ms": deadline,
        "max_depth": 64,
        "k_enum": 64,
        "quiescence_depth": 0,
    }
    torch.cuda.synchronize()
    started = perf_counter_ns()
    cache = _Cache(version, enabled)
    search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=worlds, seed=SEARCH_SEED, options=options)
    leaf_depth = 0
    while not search.is_done():
        wave = search.observe_leaves()
        if not wave["rows"]:
            assert search.is_done()
            break
        leaf_depth = max(leaf_depth, max(r[4] for r in wave["rows"]))
        try:
            replies = cache.evaluate(model, search, wave)
        except ValueError as exc:
            if str(exc) != "search deadline reached" or not search.is_done():
                raise
            break
        search.apply_leaf_evaluations(replies)
    out = search.finish()[0]
    torch.cuda.synchronize()
    ms = (perf_counter_ns() - started) * 1e-6
    assert out["worlds_validated"] == worlds
    assert sum(map(sum, out["per_world_visits"])) == out["completed_sims"]
    if deadline > 2000:
        assert out["completed_sims"] == target and not out["timed_out"]
    names = action_names(root, out["actions"], pool.card_ids)
    visits = np.sum(out["per_world_visits"], axis=0)
    paths = [a.tolist() for a in split_paths(out["actions"])]
    best = names[paths.index([list(sym) for sym in out["best_action"]])] if paths else None
    return {
        "cache": enabled,
        "worlds": worlds,
        "search_seed": SEARCH_SEED,
        "deadline_ms": deadline,
        "sims_per_world": options["sims_per_world"],
        "wall_ms": ms,
        "wall_over_2s": ms > 2000,
        "max_leaf_depth": leaf_depth,
        "best": best,
        "actions": names,
        "visits": visits.tolist(),
        "charm_visits": sum(int(v) for n, v in zip(names, visits, strict=True) if "charm" in n),
        "q_means": out["q_means"].tolist(),
        **{
            k: out[k]
            for k in (
                "completed_sims",
                "timed_out",
                "reached_target_sims",
                "total_us",
                "tree_advance_us",
                "encode_us",
                "world_validate_us",
            )
        },
        **cache.stats(),
        **_depths(search),
    }


def _summary(rows):
    groups = []
    for deadline in (200_000, 2000):
        for worlds in PROFILES:
            match = [r for r in rows if r["deadline_ms"] == deadline and r["worlds"] == worlds]
            base = {r["game_seed"]: r for r in match if not r["cache"]}
            for enabled in (False, True):
                group = [r for r in match if r["cache"] == enabled]
                ref = [base[r["game_seed"]] for r in group]
                count = len(group)
                pairs = list(zip(group, ref, strict=True))
                assert all(r["actions"] == b["actions"] for r, b in pairs)

                def total(key, batch=group):
                    return sum(r[key] for r in batch)

                groups.append(
                    {
                        "deadline_ms": deadline,
                        "worlds": worlds,
                        "cache": enabled,
                        "n": count,
                        "sims": [r["completed_sims"] for r in group],
                        "mean_sims": total("completed_sims") / count,
                        "wall_ms_p50_p95_p99": np.percentile([r["wall_ms"] for r in group], [50, 95, 99]).tolist(),
                        "wall_over_2s": total("wall_over_2s") / count,
                        "rust_timeout": total("timed_out") / count,
                        "full": total("reached_target_sims") / count,
                        "max_leaf": max(r["max_leaf_depth"] for r in group),
                        "max_visited": max(r["max_visited_depth"] for r in group),
                        "max_decision": max(r["max_decision_depth"] for r in group),
                        "max_active": max(r["max_active_depth"] for r in group),
                        "charm_visits": total("charm_visits"),
                        "rows": total("rows"),
                        "forward_rows": total("forward_rows"),
                        "bypass": total("bypass_rows"),
                        "same_wave": total("same_wave_hits"),
                        "cross_wave": total("cross_wave_hits"),
                        "skipped_waves": total("skipped_waves"),
                        "waves": total("waves"),
                        "hit_ratio": 1 - total("forward_rows") / total("rows"),
                        "wall_speedup": total("wall_ms", ref) / total("wall_ms"),
                        "throughput_speedup": (
                            total("wall_ms", ref)
                            / total("wall_ms")
                            * total("completed_sims")
                            / total("completed_sims", ref)
                        ),
                        "same_best": sum(r["best"] == b["best"] for r, b in pairs),
                        "same_visits": sum(r["visits"] == b["visits"] for r, b in pairs),
                        "max_q_diff": float(max(max(abs(np.subtract(r["q_means"], b["q_means"]))) for r, b in pairs)),
                    }
                )
    return groups


def _risk():
    # 嵌套样本配对，不向判别器暴露实际隐藏世界。条件于致命响应真实可负担的一类局面。
    n, seed, prevalence = 200_000, 20261212, 0.25
    rng = np.random.default_rng(seed)
    draws = rng.random((n, 16)) < 0.1
    miss = {w: ~draws[:, :w].any(axis=1) for w in PROFILES}
    screen = rng.random(n)
    tradeoffs = []
    for low in (8, 4):
        for fnr in (0, 0.05, 0.10, 0.25, 1):
            value = (1 - fnr) * 0.9**16 + fnr * 0.9**low
            high = prevalence * (1 - fnr)
            tradeoffs.append(
                {
                    "low_worlds": low,
                    "false_negative": fnr,
                    "conditional_miss": value,
                    "empirical": float(np.where(screen < fnr, miss[low], miss[16]).mean()),
                    "extra_miss_vs_16": value - 0.9**16,
                    "mean_worlds_with_no_false_positives": high * 16 + (1 - high) * low,
                }
            )
    return {
        "trials": n,
        "seed": seed,
        "assumed_risk_prevalence": prevalence,
        "conditional_lethal": 0.1,
        "fixed": {w: {"exact_miss": 0.9**w, "empirical": float(miss[w].mean())} for w in PROFILES},
        "max_fnr_for_1pp": {w: 0.01 / (0.9**w - 0.9**16) for w in (8, 4)},
        "policies": tradeoffs,
    }


@torch.inference_mode()
def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--samples", type=int, choices=range(1, len(FIXTURES) + 1), default=6)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ext = local.local_bridge()
    pool = ext.Feat4EnvPool(
        str(local.DEFAULT_PACK_PATH), str(local.DEFAULT_DECKS_DIR), 1, known_to_viewer=True, fold_equivalent_runes=False
    )
    local.SNAPS = SNAPS
    meta = {
        "model_sha": _sha(SNAPS / "rnad_u002000.inference.safetensors"),
        "emb_sha": _sha(local.DEFAULT_EMB_PATH),
        "pack_sha": _sha(local.DEFAULT_PACK_PATH),
        "dll_sha": _sha(ext.__file__),
        "torch": str(torch.__version__),
        "dtype": "bf16-autocast" if args.gpu else "fp32",
    }
    OUT.mkdir(exist_ok=True, parents=True)
    if not args.gpu:
        version = json.dumps(meta, sort_keys=True)
        model = local.frozen_model(pool, 2000, "cpu")
        _save("risk", _risk())
        check = _smoke(ext, pool, model, version)
        _save("smoke", {"meta": meta, **check})
        print(check)
        return
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    meta.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    version = json.dumps(meta, sort_keys=True)
    assert "4070" in meta["gpu"]
    model = local.frozen_model(pool, 2000, "cuda")
    rows = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        audit = _smoke(ext, pool, model, version, bf16=True)
        _save("smoke_bf16", {"meta": meta, **audit})
        root = _load_start(pool, FIXTURES[0])
        for worlds in PROFILES:
            _measure(ext, pool, model, version, root, worlds, 200_000, True, target=128)
        for i, fixture in enumerate(FIXTURES[: args.samples]):
            root = _load_start(pool, fixture)
            # 轮转配比和预算、交替开关先后次序。每次搜索独立冷缓存。
            for deadline in (200_000, 2000) if i % 2 == 0 else (2000, 200_000):
                for j in range(len(PROFILES)):
                    worlds = PROFILES[(i + j) % len(PROFILES)]
                    for enabled in (False, True) if (i + PROFILES.index(worlds)) % 2 == 0 else (True, False):
                        r = _measure(ext, pool, model, version, root, worlds, deadline, enabled)
                        rows.append({"game_seed": fixture[0], "field": fixture[1], **r})
                        _save("runs", {"meta": meta, "rows": rows})
                        print(
                            f"{fixture[0]} {worlds=} {deadline=} {enabled=} {r['completed_sims']} {r['wall_ms']:.2f}",
                            flush=True,
                        )
    _save("groups", {"meta": meta, "groups": _summary(rows)})


if __name__ == "__main__":
    _main()
