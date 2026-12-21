"""在真实中盘根的公开副本上补测 256 边界溢出，合成波不用于行动或自然计时分母"""

from __future__ import annotations

import argparse
import json
from time import perf_counter_ns

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.assets import optional_default
from tcg_ai.common.training.rollout.trajectory import merge_observations, merge_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache import WaveCache, _compact, _keys
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import OUT, environment, positions
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_runner import _asset, _metadata
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import load_model
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import prepare


def _overflow(obs, size):
    # 仅复制已公开的非提示实体，附加行不入任何合法掩码，不向原生引擎回写。
    data = dict(obs)
    frame = obs["frames"].copy()
    viewer, request = frame[0, :2]
    n = int(frame[0, 4])
    assert 64 < n < 256 < size
    ids = np.flatnonzero((obs["token_header"][:, 0] == 10) & (obs["entity_dyn"][:, 25] == 0))
    choose = np.resize(ids, size - n)
    for key in ("token_header", "entity_dyn"):
        data[key] = np.concatenate([obs[key], obs[key][choose]])
    rel = np.zeros((size, size), dtype=np.uint16)
    rel[:n, :n] = obs["rel_bitmask_u16"].reshape(n, n)
    data["rel_bitmask_u16"] = rel.ravel()
    context = np.flatnonzero((np.arange(size) < 3) | (data["entity_dyn"][:, 25] != 0))
    rest = np.setdiff1d(np.arange(size), context)
    pages, keys = [], []
    stride = 256 - len(context)
    for i in range(0, len(rest), stride):
        owned = rest[i : i + stride]
        page = np.concatenate([context, owned])
        bucket = next(k for k in (64, 128, 192, 256) if k >= len(page))
        pages.append([0, len(keys), len(page), bucket])
        for j, index in enumerate(page):
            keys.append([viewer, request, index, int(not i or j >= len(context))])
    frame[0, 4:7] = size
    frame[0, 9] = len(pages)
    data.update(
        frames=frame,
        bucket_counts=np.array([[size, 1]], dtype=np.uint64),
        pages=np.asarray(pages, dtype=np.uint64),
        page_keys=np.asarray(keys, dtype=np.uint64),
    )
    return data


def _batch(ext, pool):
    # 16 行，两种页长布局。该波仅用于验证前向和重排，动态 Beam 不走此分支。
    s = ext.Feat4MctsBatchSearch(
        pool, [0], num_worlds=16, seed=100, options={"sims_per_world": 1, "deadline_ms": 30_000}
    )
    w = s.observe_leaves()
    _, _, kind, width, *_ = w["rows"][0]
    assert kind == "enumerate"
    obs = [_overflow(w["observation"], k) for k in (257, 265)]
    return {
        "observation": merge_observations(obs * 8),
        "rows": [(0, i, "enumerate", width, 0, i) for i in range(16)],
        "sequences": merge_paths([w["sequences"]] * 16),
        "sequence_offsets": np.arange(17, dtype=np.uint64) * width,
        "masks": merge_paths([w["masks"]] * 16),
        "protected_offsets": np.zeros(17, dtype=np.uint64),
    }


def _time(model, wave, enabled, version):
    cache = WaveCache(version, enabled=enabled)
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    start = perf_counter_ns()
    replies = cache.evaluate(model, None, wave)
    if next(model.parameters()).is_cuda:
        torch.cuda.synchronize()
    ms = (perf_counter_ns() - start) / 1e6
    return ms, replies


@torch.inference_mode()
def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    gpu = parser.parse_args().gpu
    torch.set_num_threads(2)
    ext = local.local_bridge()
    model = load_model(ext, device="cuda" if gpu else "cpu")
    sha = _asset(optional_default("relay_probe"))
    version = _metadata(ext, model, sha, gpu)
    rows = []
    for source in positions():
        if source["kind"] != "large":
            continue
        pool = environment(ext, source, False)
        prepare(pool, [source])
        wave = _batch(ext, pool)
        keys = _keys(wave, version)
        assert len(set(keys)) == 2
        assert _keys(_compact(wave, [1, 4, 7]), version) == [keys[i] for i in (1, 4, 7)]
        assert (wave["observation"]["frames"][:, 9] == 2).all()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=gpu):
            for i in range(5 if gpu else 1):
                values = {}
                for enabled in (False, True) if i % 2 == 0 else (True, False):
                    values[enabled] = _time(model, wave, enabled, version)
                if gpu and not i:
                    continue
                delta = np.array(
                    [
                        [abs(a[2] - b[2]), max(abs(np.subtract(a[3], b[3])))]
                        for a, b in zip(values[False][1], values[True][1], strict=True)
                    ]
                )
                assert np.isfinite(delta).all()
                rows.append(
                    dict(
                        source=source["id"],
                        true_tokens=source["tokens"],
                        stress_tokens=[257, 265],
                        pages=2,
                        width=16,
                        unique=2,
                        off_ms=values[False][0],
                        on_ms=values[True][0],
                        max_abs_delta_v_logpi=delta.max(axis=0).tolist(),
                    )
                )
    print(rows)
    name = "taskC_pages.json" if gpu else "taskC_pages_cpu.json"
    (OUT / name).write_text(json.dumps({"version": version, "rows": rows}, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    _main()
