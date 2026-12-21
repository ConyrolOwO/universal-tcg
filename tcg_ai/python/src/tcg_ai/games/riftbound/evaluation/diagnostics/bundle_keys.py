"""在旧 G0 同一批公开张量上比较 Python 与 Rust 严格键及查表耗时"""

import json
from time import perf_counter_ns

import numpy as np

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.games.riftbound.evaluation.diagnostics.bundle_long import OUT
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import load_frame
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache import _compact, _keys
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache_audit import _batch


def _main():
    ext = local.local_bridge()
    data = [load_frame(p) for p in sorted((local.ROOT / "target/v45-l1-review").rglob("*.npz"))]
    waves = []
    for i in range(0, len(data), 16):
        w = _batch([data[(i + j) % len(data)] for j in range(16)])
        w["protected_offsets"] = np.zeros(17, dtype=np.uint64)
        waves.append(w)
    costs = {"python": [], "rust": []}
    strict, reverse = {}, {}
    version = ("frozen", "bf16", "stable_beam_v1")
    for i in range(11):
        for w in waves:
            pairs = {}
            for key in ("python", "rust") if i % 2 == 0 else ("rust", "python"):
                start = perf_counter_ns()
                keys = _keys(w, version) if key == "python" else [(version, b) for b in ext.feat4_l1_keys(w)]
                seen = dict.fromkeys(keys)
                assert all(k in seen for k in keys)
                elapsed = perf_counter_ns() - start
                if i:
                    costs[key].append(elapsed / 1e6)
                pairs[key] = keys
            if not i:
                for old, new in zip(pairs["python"], pairs["rust"], strict=True):
                    assert strict.setdefault(old, new) == new and reverse.setdefault(new, old) == old
                for ids in ([1], [0, 2, 3, 5, 7, 8, 10, 15]):
                    small = _compact(w, ids)
                    small["protected_offsets"] = np.zeros(len(ids) + 1, dtype=np.uint64)
                    assert ext.feat4_l1_keys(small) == [pairs["rust"][j][1] for j in ids]
    result = {"frames": len(data), "distinct": len(strict), "ms": costs}
    result["p50_p95_ms"] = {k: np.percentile(v, [50, 95]).tolist() for k, v in costs.items()}
    print(len(data), len(strict), result["p50_p95_ms"])
    (OUT / "timing_keys.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    _main()
