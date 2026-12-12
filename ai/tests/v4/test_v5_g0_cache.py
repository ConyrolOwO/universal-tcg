"""G0 严格视角缓存的键、重排、分波和动态掩码回归"""

import importlib
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.v4.inference import evaluate_mcts_wave
from tcg_ai.v4.training.trajectory import merge_observations, pack_paths
from tcg_ai.v4.wave_buffers import WaveBuffers


@pytest.fixture
def cache_module(monkeypatch):
    """在测试作用域内加载独立实验脚本"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/v4"))
    return importlib.import_module("v5_g0_cache")


def _wave(packed_world):
    obs = [packed_world(n) for n in (12, 257, 22, 257)]
    # 测试多页、帧侧表、非单调的帧内 token 索引、候选数不同及重复合法动作集。
    for item in obs:
        item["opp_pool"] = np.array([[0, 3, 1]])
        item["quotes"] = np.array([[7, 1, 2], [5, 2, 3]])
    counts = [1, 2, 1, 2]
    paths = [[(0, i % 2 + 1, 0, 0), (0, 0, 0, 0)] for i in (0, 0, 1, 1, 0, 1)]
    return {
        "rows": [(0, i, "enumerate", count, 1, i) for i, count in enumerate(counts)],
        "observation": merge_observations(obs),
        "sequences": pack_paths(paths),
        "sequence_offsets": np.cumsum([0, *counts], dtype=np.uint64),
        "masks": pack_paths([[token] for p in paths for token in p]),
        "protected_offsets": np.zeros(len(obs) + 1, dtype=np.uint64),
    }


def test_cache_compaction_matches_full_tensor_keys(cache_module, packed_world):
    """全表成键保留单帧信息，并消除批偏移与帧号差异"""
    w = _wave(packed_world)
    original = cache_module._keys(w, "v1")
    assert original[1] == original[3] and original[0] != original[2]
    assert all(k != v for k, v in zip(original, cache_module._keys(w, "v2"), strict=True))
    for ids in ([1], [3], [0, 1, 3], [1, 2], [0, 1, 2, 3]):
        sub = cache_module._compact(w, ids)
        assert cache_module._keys(sub, "v1") == [original[i] for i in ids]
    for group in ("observation", "sequences", "masks"):
        for name, array in w[group].items():
            if not isinstance(array, np.ndarray) or not array.size:
                continue
            changed = array.copy()
            if name == "offsets":
                changed[1] += 1
            else:
                changed.flat[-1] = int(changed.flat[-1]) ^ 1
            other = {**w, group: {**w[group], name: changed}}
            if name == "bucket_counts":
                with pytest.raises(ValueError, match="分桶"):
                    cache_module._keys(other, "v1")
            else:
                assert cache_module._keys(other, "v1") != original, name


def test_cache_cross_wave_and_dynamic_bypass(monkeypatch, cache_module, packed_world):
    """同波去重、跨波命中重绑地址，含 Beam 或保护请求的波整体旁路"""
    rows = []

    def infer(model, search, wave, *, stable_beam):
        assert stable_beam
        rows.append(len(wave["rows"]))
        return [(slot, i, 0.3, [-0.1] * n, []) for slot, i, _, n, *_ in wave["rows"]]

    monkeypatch.setattr(cache_module, "evaluate_mcts_wave", infer)
    w = _wave(packed_world)
    cache = cache_module.WaveCache(("v1",), enabled=True)
    first = cache.evaluate(None, None, w)
    rebound = [(5, i + 100, *tail) for _, i, *tail in w["rows"]]
    second = cache.evaluate(None, None, {**w, "rows": rebound})
    assert all((5, r[1] + 100, *r[2:]) == v for r, v in zip(first, second, strict=True))
    assert (cache.same, cache.previous, cache.skipped) == (1, 4, 1)
    for kind in ("beam", "protected"):
        mixed = [(0, 0, kind, 1, 1, 0), *w["rows"][1:]]
        cache.evaluate(None, None, {**w, "rows": mixed})
    cache.evaluate(None, None, {**w, "protected_offsets": np.ones(5, dtype=np.uint64)})
    assert rows == [3, 4, 4, 4] and cache.bypass == 12


def test_cache_admission_always_forwards_cold_waves(monkeypatch, cache_module, packed_world):
    """低命中冷却期完整求值，复测时只能复用已按全键保存的输入"""
    rows = []

    def infer(model, search, wave, *, stable_beam):
        rows.append(len(wave["rows"]))
        return [(slot, i, 0.3, [-0.1] * n, []) for slot, i, _, n, *_ in wave["rows"]]

    monkeypatch.setattr(cache_module, "evaluate_mcts_wave", infer)
    w = _wave(packed_world)
    cache = cache_module.WaveCache(("v1",), enabled=True, adaptive=True)
    for i in range(8):
        w["observation"]["global"][:, 0] = i
        cache.evaluate(None, None, w)
    for _ in range(9):
        cache.evaluate(None, None, w)
    assert rows == [3] * 8 + [4] * 6
    assert (cache.cold, cache.same, cache.previous, cache.skipped) == (24, 8, 12, 3)


def test_native_l1_exact_keys(ext, packed_world, cache_module):
    """严格字节键归一化地址和多页索引，观察、动作、掩码、分界及己方池均不可省略"""
    w = _wave(packed_world)
    w["observation"]["own_pool"] = np.array([[1, 5, 2], [3, 5, 2]], dtype=np.int64)
    original = ext.feat4_l1_keys(w)
    assert original[1] == original[3] and original[0] != original[2]
    for ids in ([1], [0, 1, 3], [1, 2], [0, 1, 2, 3]):
        part = cache_module._compact(w, ids)
        part["protected_offsets"] = np.zeros(len(ids) + 1, dtype=np.uint64)
        assert ext.feat4_l1_keys(part) == [original[i] for i in ids]
    for group in ("observation", "sequences", "masks"):
        for name, array in w[group].items():
            if not isinstance(array, np.ndarray) or not array.size:
                continue
            changed = array.copy()
            if name == "offsets":
                changed[1] += 1
            elif name == "frames":
                changed[-1, 0] ^= 1
            else:
                changed.flat[-1] = int(changed.flat[-1]) ^ 1
            other = {**w, group: {**w[group], name: changed}}
            if name == "bucket_counts":
                with pytest.raises(ValueError):
                    ext.feat4_l1_keys(other)
            else:
                assert ext.feat4_l1_keys(other) != original, name
    with pytest.raises(ValueError):
        ext.feat4_l1_keys({**w, "protected_offsets": np.arange(5, dtype=np.uint64)})
    with pytest.raises(ValueError):
        ext.feat4_l1_keys({**w, "observation": {**w["observation"], "unknown": 0}})
    # 已有同样长度的空表也必须与未启用的模式隔离。
    w["observation"]["own_pool"] = np.empty((0, 3), dtype=np.int64)
    assert ext.feat4_l1_keys(w)[0] == original[0]
    del w["observation"]["own_pool"]
    assert ext.feat4_l1_keys(w)[0] != original[0]


@torch.inference_mode()
@pytest.mark.parametrize("bf16", [False, True])
def test_wave_buffers_match_normal_and_refresh_dirty_rows(packed_world, make_model, bf16):
    """整批设备传输和枚举合并回读与原求值一致，复用后不会读到旧内容"""
    model = make_model(16).eval()
    buffers = WaveBuffers()
    wave = _wave(packed_world)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        for score in (0, 2, 5):
            wave["observation"]["global_player"][0, 1] = score
            plain = evaluate_mcts_wave(model, None, wave, stable_beam=True)
            fast = evaluate_mcts_wave(model, None, wave, stable_beam=True, buffers=buffers)
            assert plain == fast
    assert buffers.worlds.grows == buffers.paths.grows == 1 and buffers.reads == 3
    wave["masks"]["symbols"][0, 1] = 7
    with pytest.raises(ValueError, match="outside"):
        evaluate_mcts_wave(model, None, wave, stable_beam=True, buffers=buffers)


@torch.inference_mode()
def test_native_l1_real_mcts_matches_complete_python_keys(ext, cache_module, make_model, pack_path, decks_dir):
    """逐波比较实包多世界原生键与原有全表键，相同网络拼包下访问和回复完全相同"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True)
    pool.reset([(0, 1, 8)], first_seat=0)
    for _ in range(2):
        pool.step([(0, pool.encode(0, "set", []))])
    model = make_model(len(pool.card_ids)).eval()
    search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=4, options={"sims_per_world": 6, "deadline_ms": 60000})
    py = cache_module.WaveCache(("v",), enabled=True)
    native = cache_module.WaveCache(("v",), enabled=True, native=ext.feat4_l1_keys, buffers=WaveBuffers())
    forward, reverse = {}, {}
    while not search.is_done():
        wave = search.observe_leaves()
        if not wave["protected_offsets"][-1] and all(r[2] == "enumerate" for r in wave["rows"]):
            keys = cache_module._keys(wave, ("v",))
            for a, b in zip(keys, ext.feat4_l1_keys(wave), strict=True):
                assert forward.setdefault(a, b) == b and reverse.setdefault(b, a) == a
        expected = py.evaluate(model, search, wave)
        actual = native.evaluate(model, search, wave)
        assert expected == actual and (py.same, py.previous) == (native.same, native.previous)
        search.apply_leaf_evaluations(actual)
    assert len(forward) > 1 and search.finish()[0]["completed_sims"] == 24
