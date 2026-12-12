"""P1 单请求后果、原始副本扣补和闭表构筑隔离回归。"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/v4"))

from v5_p1 import _proceed, _quiet
from v5_p1_probe import _forward, _open_frame, _registered, _remaining_counts


def test_v5_p1_ends_at_active_main_only():
    """链空但仍有对决、触发或未决参数时，不得贴静止标签"""
    obs = {"global": np.zeros((1, 19), dtype=np.int64)}
    g = obs["global"][0]
    g[8] = -1
    assert not _quiet(obs, [21, 21])
    assert _proceed([21, 21]) is None
    assert _proceed([21]) == 0
    assert _proceed([5, 1, 19]) == 1
    assert _quiet(obs, [2, 5])
    g[8] = 15
    assert not _quiet(obs, [2, 5])
    g[8] = -1
    g[5] = 7
    assert not _quiet(obs, [2, 5])
    g[5] = 0
    g[6] = 1
    assert not _quiet(obs, [2, 5])


def test_v5_p1_inventory_public_transitions():
    """同一原始副本跨区只扣一次，洗回恢复，公开定位另扣，衍生物不占注册副本"""
    original = {17: 3, 32: 1}
    states = {}
    for zone in ("hand", "field", "grave", "banish", "return_hand"):
        states["a"] = (17, zone)
        assert _remaining_counts(original, states) == {17: 2, 32: 1}
    states["a"] = (17, "unknown_deck")
    states["copy"] = (17, "generated")
    assert _remaining_counts(original, states) == original
    states["b"] = (17, "known_position")
    states["c"] = (17, "outside")
    assert _remaining_counts(original, states) == {17: 1, 32: 1}
    with pytest.raises(ValueError, match="身份"):
        _remaining_counts(original, {"a": (17, "ambiguous")})
    with pytest.raises(ValueError, match="注册"):
        _remaining_counts(original, {"b": (32, "outside"), "c": (32, "outside")})


def test_v5_p1_closed_swap_and_gate(ext, pack_path, decks_dir, make_model):
    """门控打开时换未公开对手副本仍逐位一致，门控关闭时契合原模型"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=False)
    net = make_model(len(pool.card_ids)).eval()
    registered = _registered(pool.card_ids, "budapest-06")
    # Tiny 夹具的默认冻结底座全零，显式用非零数据区分真正注入与空操作。
    with torch.no_grad():
        gen = torch.Generator().manual_seed(123)
        values = net.encoder.tokens.card_table[2:]
        values.normal_(generator=gen)
    ref = _open_frame(pool, "budapest-05", 119, 1)
    swap = _open_frame(pool, "manila-09", 119, 1)
    baseline = _forward(net, ref, registered)
    on = _forward(net, ref, registered, gate=1.0)
    assert np.array_equal(_forward(net, ref, registered, gate=0.0), baseline)
    assert not np.array_equal(baseline, on)
    assert np.array_equal(on, _forward(net, swap, registered, gate=1.0))
    assert not np.array_equal(baseline, _forward(net, ref, registered, zeros=True))
    obs, seq, masks = swap
    assert obs["opp_pool"].size == 0
    corrupted = dict(obs, opp_pool=np.array([[0, 20, 1]], dtype=np.int64))
    with pytest.raises(ValueError):
        _forward(net, (corrupted, seq, masks), registered, gate=1.0)
