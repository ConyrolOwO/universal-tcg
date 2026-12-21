"""G0 加宽与保护动作的评分一致性、概率守恒和原生拒错回归。"""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tcg_ai.common.inference.policy import evaluate_mcts_wave
from tcg_ai.common.training.rollout.trajectory import merge_observations, pack_paths


@torch.inference_mode()
def test_v136_stable_beam_rejects_score_corruption(ext, pack_path, decks_dir, make_model):
    """闭表根保护补评与加宽共用原始分布，真实篡改仍由 Rust 原子拒绝"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=False)
    pool.reset([(0, 0, 3000)])
    for _ in range(2):
        pool.step([(0, pool.encode(0, "set", []))])
    model = make_model(len(pool.card_ids), seed=4).eval()
    opts = {"force_beam": True, "b0": 1, "b_max": 3, "alpha": 1.0, "sims_per_world": 3, "deadline_ms": 60000}
    search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=2, hypotheses=[[0]], options=opts)
    admitted = {}
    corrupt = False
    requests = []
    while not search.is_done():
        wave = search.observe_leaves()
        replies = evaluate_mcts_wave(model, search, wave, stable_beam=True, columns=ext.FEAT4_COLUMNS)
        for row, reply in zip(wave["rows"], replies, strict=True):
            slot, leaf, kind, width, depth, _ = row
            if depth:
                continue
            requests.append((kind, width))
            seq = wave["sequences"]
            paths = reply[4] or [seq["symbols"][i:j] for i, j in pairwise(seq["offsets"])]
            for i, path in enumerate(paths):
                key = tuple(map(tuple, path))
                if key in admitted and kind == "beam" and not corrupt:
                    assert len(replies) == 1
                    invalid = reply[3].copy()
                    invalid[i] -= 2e-5
                    with pytest.raises(ValueError, match="inconsistent joint score for admitted action"):
                        search.apply_leaf_evaluations([(slot, leaf, reply[2], invalid, reply[4])])
                    corrupt = True
                assert abs(admitted.setdefault(key, reply[3][i]) - reply[3][i]) <= 1e-5
        search.apply_leaf_evaluations(replies)
    result = search.finish()[0]
    assert corrupt and requests == [("beam", 1), ("protected", 1), ("beam", 2), ("beam", 3)]
    assert result["completed_sims"] == 6 and result["protected_rescore_count"] == 1
    assert abs(np.exp(list(admitted.values())).sum() - result["z_union_mass"]) < 1e-5


_STOP = (0, 0, 0, 0)
_PLAY = (0, 5, 0, 0)
_CHOICES = [(1, i, 0, 71) for i in range(5, 26)]
_ACTS = [(_PLAY, p, _STOP) for p in _CHOICES]


def _prefixes(_slot, _leaf, paths):
    masks = []
    for prefix in paths:
        masks.append(([_PLAY], _CHOICES, [_STOP])[len(prefix)])
    return pack_paths(masks)


def _mixed_wave(packed_world, width, *, alone=False):
    view = packed_world(n=28)
    wave = dict(
        rows=[(2, 42, "beam", width, 3, 0)],
        observation=view,
        sequence_offsets=np.array([0, 0], dtype=np.uint64),
        sequences=pack_paths([]),
        masks=pack_paths([]),
    )
    if alone:
        return wave
    # 多页邻居放前面，同视角保护动作补算放最后，测试 CSR 和帧归属偏移。
    wave["observation"] = merge_observations([packed_world(n=260, viewer=1, request=92), view, view])
    wave["rows"] = [(1, 41, "enumerate", 1, 1, 1), *wave["rows"], (2, 43, "protected", 3, 0, None)]
    wave["sequence_offsets"] = np.array([0, 1, 1, 4], dtype=np.uint64)
    wave["sequences"] = pack_paths([((0, 1, 0, 0), _STOP), _ACTS[20], _ACTS[0], _ACTS[12]])
    wave["masks"] = pack_paths([[(0, 1, 0, 0)], [_STOP]] + [[_PLAY], _CHOICES, [_STOP]] * 3)
    return wave


@torch.inference_mode()
def test_bf16_widen_across_prefix_blocks_and_pages(make_model, packed_world):
    """重排拼包和跨分块加宽后，重复动作与保护补算仍返回同一 BF16 网络分布"""
    model = make_model(16).eval()
    search = SimpleNamespace(prefix_masks=_prefixes)
    widths = []
    handle = model.decoder.layers[0].qkv.register_forward_hook(
        lambda _, args, out: widths.append((len(out), out.dtype))
    )
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            initial = evaluate_mcts_wave(model, search, _mixed_wave(packed_world, 4, alone=True), stable_beam=True)[0]
            wave = _mixed_wave(packed_world, 21)
            enum, widened, protected = evaluate_mcts_wave(model, search, wave, stable_beam=True)
            baseline = evaluate_mcts_wave(model, search, wave)
            explicit = evaluate_mcts_wave(model, search, wave, stable_beam=False)
    finally:
        handle.remove()
    assert baseline == explicit and enum == baseline[0]
    assert (16, torch.bfloat16) in widths and initial[2] == widened[2] == protected[2]
    scores = {tuple(map(tuple, path)): value for path, value in zip(widened[4], widened[3], strict=True)}
    assert set(scores) == set(_ACTS) and abs(np.exp(widened[3]).sum() - 1) < 1e-5
    for path, value in zip(initial[4], initial[3], strict=True):
        assert scores[tuple(map(tuple, path))] == value
    assert [scores[_ACTS[i]] for i in (20, 0, 12)] == protected[3]
    # 保护动作与 Beam 的原生掩码各自验证。不可用首次打分掩盖本次过期指针。
    wave["masks"]["symbols"][3, 3] = 99
    with pytest.raises(ValueError, match="stale"):
        evaluate_mcts_wave(model, search, wave, stable_beam=True)
