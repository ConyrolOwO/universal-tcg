"""用历史公开帧重复测量纯 CPU 的成键与部分命中重排成本"""

import json
from time import perf_counter_ns

import numpy as np

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.training.rollout.trajectory import merge_observations, merge_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.bench_cache import _join, _key, _split
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import load_frame
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache import _compact, _keys
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import OUT


def _batch(items):
    obs, seq, masks, names = zip(*items, strict=True)
    return {
        "observation": merge_observations(obs),
        "sequences": merge_paths(seq),
        "masks": merge_paths(masks),
        "sequence_offsets": np.cumsum([0, *map(len, names)], dtype=np.uint64),
        "rows": [(0, i, "enumerate", len(n), 1, i) for i, n in enumerate(names)],
    }


def _microbenchmark(wave, old):
    keep = [0, 2, 3, 5, 7, 8, 10, 15]
    start = perf_counter_ns()
    if old:
        parts = list(_split(wave))
        keys = [_key("v", part) for part in parts]
    else:
        keys = _keys(wave, "v")
    seen = dict.fromkeys(keys)
    assert all(k in seen for k in keys)
    middle = perf_counter_ns()
    reduced = _join([parts[i] for i in keep]) if old else _compact(wave, keep)
    done = perf_counter_ns()
    return middle - start, done - middle, reduced


def _audit():
    samples = [load_frame(p) for p in sorted((local.ROOT / "target/v45-l1-review").rglob("*.npz"))]
    assert len(samples) >= 16
    waves = [_batch([samples[(i + j) % len(samples)] for j in range(16)]) for i in range(0, len(samples), 16)]
    timings = {True: [], False: []}
    for i in range(11):
        for wave in waves:
            values = {}
            for old in (True, False) if i % 2 == 0 else (False, True):
                key, compact, values[old] = _microbenchmark(wave, old)
                if i:
                    timings[old].append([key, compact, key + compact])
            assert _keys(values[True], "v") == _keys(values[False], "v")
    stats = {}
    for old, times in timings.items():
        a = np.array(times) * 1e-6
        stats["p0" if old else "g0"] = {
            "samples": len(a),
            "mean_ms": a.mean(axis=0).tolist(),
            "p50_ms": np.median(a, axis=0).tolist(),
            "p95_ms": np.percentile(a, 95, axis=0).tolist(),
        }
    result = {
        "frames": len(samples),
        "peak_tokens": max(int(x[0]["frames"][0, 4]) for x in samples),
        "peak_pages": max(int(x[0]["frames"][0, 9]) for x in samples),
        "layout": ["key_lookup", "repack_8_of_16", "combined"],
        **stats,
    }
    print(result)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "taskC_cost.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    _audit()
