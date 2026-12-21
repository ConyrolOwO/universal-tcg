"""教练读牌的公开信息边界、权重兼容及两阶段推理回归。"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tcg_ai.games.riftbound.adapters.hand import HandReader, _load_calibrated, _matches_legacy_config, _printed_cost
from tcg_ui.games.riftbound.backend.agents.m1 import M1Runtime


def _pool(cfg, bridge, *, public=True, seat=0, steps=2):
    pool = bridge.Feat4EnvPool(str(cfg.pack_path), str(cfg.tournament_decks_dir), 1, known_to_viewer=public)
    pool.reset([(0, 1, 12345)], first_seat=seat)
    for _ in range(steps):
        pool.step(pool.tactical_actions(0.0, 0.0, False))
    return pool


def _reader(cfg, bridge):
    return HandReader(M1Runtime(cfg, bridge, lambda slug, fallback: slug))


@pytest.mark.parametrize("seat", [0, 1])
def test_opening_prior_uses_only_viewer_inventory(cfg, bridge, seat):
    """双席换牌直接按公开库存算整手至少一张，跳过模型与支付判断"""
    pool = _pool(cfg, bridge, seat=seat, steps=0)
    reader = _reader(cfg, bridge)
    result = reader.prepare(pool, mulligan=True)
    rows, meta = result.refine()
    assert meta["state"] == "baseline" and meta["draws"] == 0
    assert meta["hand_size"] == 4 and meta["inventory_size"] == 39
    stock = {pool.card_ids[i]: int(n) for _, i, n in pool.observe()["opp_pool"]}
    assert {r["card_id"]: r["remaining"] for r in rows} == stock
    for row in rows:
        prior = 1 - math.comb(39 - row["remaining"], 4) / math.comb(39, 4)
        assert row["prob"] == row["hypergeom"] == pytest.approx(prior)
        assert row["source"] == "baseline" and row["affordable"] is None
    assert reader._net is None


def test_closed_and_empty_frames_do_not_infer(cfg, bridge):
    """闭表和无暗手帧均不能以模型或私有构筑填入猜测"""
    reader = _reader(cfg, bridge)
    closed = _pool(cfg, bridge, public=False)
    rows, meta = reader.prepare(closed, mulligan=False).refine()
    assert not rows and meta["state"] == "unavailable" and "闭表" in meta["reason"]
    for other in (3, 5, 11):
        closed.reset([(0, other, 12345)], first_seat=0)
        for _ in range(2):
            closed.step(closed.tactical_actions(0.0, 0.0, False))
        assert reader.prepare(closed, mulligan=False).refine() == (rows, meta)
    raw = _pool(cfg, bridge).observe()
    raw["global_player"][1, 9] = 0
    rows, meta = reader.prepare(SimpleNamespace(observe=lambda: raw), mulligan=False).refine()
    assert not rows and meta["state"] == "empty" and meta["total_hand_size"] > 0
    assert reader._net is None


def test_refine_frozen_frame_with_concealed_card(cfg, bridge):
    """公开计划包含暗置限制，推进原池后异步推理仍与原帧一致"""
    if not cfg.belief_path or not cfg.belief_path.is_file():
        pytest.skip("需要 M1 校准读牌快照")
    pool = _pool(cfg, bridge, steps=27)
    reader = _reader(cfg, bridge)
    before = pool.observe()
    result = reader.prepare(pool, mulligan=False)
    assert result.meta["state"] == "pending" and result.meta["concealed"] > 0
    assert all(r["source"] == "baseline" for r in result.rows)
    assert reader._net is None
    np.testing.assert_array_equal(before["frames"], pool.observe()["frames"])
    rows, meta = result.refine()
    assert meta["state"] == "ready" and meta["draws"] == 1024
    assert not reader._net.training and next(reader._net.parameters()).device.type == "cpu"
    assert all(r["source"] == "model" and 0 <= r["prob"] <= 1 for r in rows)
    assert all((r["prob"] * 1024).is_integer() for r in rows)
    assert any(r["prob"] != r["hypergeom"] for r in rows)
    assert [r["prob"] for r in rows] == sorted([r["prob"] for r in rows], reverse=True)
    assert {r["card_id"]: r["hypergeom"] for r in rows} == {r["card_id"]: r["prob"] for r in result.rows}
    pool.reset([(4, 7, 999)], first_seat=1)
    before["opp_pool"][:] = 0
    assert result.refine() == (rows, meta)
    assert result.meta["state"] == "pending"
    json.dumps((rows, meta), allow_nan=False)


def test_disabled_missing_and_bad_weights_fall_back_to_prior(cfg, bridge, tmp_path):
    """未启用、缺文件与误配策略文件均保留可展示的超几何值"""
    pool = _pool(cfg, bridge)
    for path in (None, tmp_path / "missing.safetensors", cfg.weights_path):
        reader = _reader(replace(cfg, belief_path=path), bridge)
        estimate = reader.prepare(pool, mulligan=False)
        rows, meta = estimate.refine()
        assert meta["state"] == "baseline" and meta["reason"] and not meta["draws"]
        assert rows and all(r["source"] == "baseline" and r["hypergeom"] == r["prob"] for r in rows)
        assert reader._net is None


def _config_json(config):
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def test_old_belief_metadata_only_accepts_missing_disabled_gate(cfg, bridge, tmp_path):
    """精确接受当前和两种旧配置，拒绝其他配置变化、摘要不符、坏温度和损坏张量。"""
    import torch
    from safetensors.torch import save_file

    from tcg_ai.common.checkpoint.weights import _belief_metadata, _belief_parameters
    from tcg_ai.common.models.belief_net import BeliefNet
    from tcg_ai.common.models.config import V4ModelConfig

    with torch.random.fork_rng(devices=[]):
        net = BeliefNet(torch.randn(16, 12), V4ModelConfig.tiny(d_model=16, nhead=2, d_ff=32, encoder_layers=1))
    path = tmp_path / "belief.safetensors"
    ids, embedding = "a" * 64, "b" * 64
    meta = dict(_belief_metadata(net, ids, embedding), temperature="1.5")
    tensors = _belief_parameters(net)
    old = json.loads(meta["belief_config_json"])
    assert old.pop("use_deck_summary") is False
    no_summary = dict(meta, belief_config_json=_config_json(old))
    for field in ("own_deck_only", "deck_graph", "num_syn_bits", "syn_entity_scalars", "transition_dim"):
        del old[field]
    legacy = dict(meta, belief_config_json=_config_json(old))
    for metadata in (meta, no_summary, legacy):
        save_file(tensors, path, metadata=metadata)
        loaded = _load_calibrated(path, net, ids, embedding)
        assert loaded.temperature == 1.5 and not loaded.training
    for key, value in (
        ("card_ids_sha256", "f" * 64),
        ("embedding_sha256", "f" * 64),
        ("card_table_sha256", "f" * 64),
        ("feat_abi_version", "feat3"),
        ("temperature", "nan"),
        ("temperature", "0"),
        ("unknown", "1"),
        ("belief_config_json", _config_json(dict(old, d_model=32))),
        ("belief_config_json", _config_json(dict(old, unknown=False))),
        ("belief_config_json", _config_json(dict(old, transition_dim=0))),
        ("belief_config_json", _config_json(dict(old, use_deck_summary=True))),
        ("belief_config_json", _config_json(old) + " "),
    ):
        save_file(tensors, path, metadata={**legacy, key: value})
        with pytest.raises(ValueError):
            _load_calibrated(path, net, ids, embedding)
    first = next(iter(tensors))
    for patch in (
        {"other": torch.ones(1)},
        {first: tensors[first].unsqueeze(0)},
        {first: tensors[first].double()},
        {first: torch.full_like(tensors[first], float("nan"))},
    ):
        save_file({**tensors, **patch}, path, metadata=legacy)
        with pytest.raises(ValueError):
            _load_calibrated(path, net, ids, embedding)
    save_file({key: tensor for key, tensor in tensors.items() if key != first}, path, metadata=legacy)
    with pytest.raises(ValueError):
        _load_calibrated(path, net, ids, embedding)


def test_legacy_belief_requires_exact_disabled_defaults(cfg, bridge):
    """旧配置缺失的选项必须在当前模型中全部关闭，布尔值和整数零也不可混用。"""
    from dataclasses import asdict

    from tcg_ai.common.models.config import V4ModelConfig

    current = asdict(V4ModelConfig.tiny())
    enabled = {
        "use_deck_summary": True,
        "own_deck_only": True,
        "deck_graph": True,
        "num_syn_bits": 16,
        "syn_entity_scalars": 5,
        "transition_dim": 28,
    }
    legacy = _config_json({key: value for key, value in current.items() if key not in enabled})
    assert _matches_legacy_config(legacy, _config_json(current))
    for key, value in enabled.items():
        wrong_type = 0 if value is True else False
        for invalid in (value, wrong_type):
            assert not _matches_legacy_config(legacy, _config_json({**current, key: invalid}))


def test_printed_cost_checks_power_domains_and_credits():
    """基础费用考虑领域、法术限定资源和决战专用能量"""
    resources = {"available_resources": 2, **{f"dialect{i}": 0 for i in range(15)}}
    features = np.zeros(64)
    assert _printed_cost(features, resources, False) == ("", None)
    features[[0, 5, 17]] = 1
    features[1:3] = 3 / 12, 2 / 6
    resources.update(dialect14=1, dialect7=1, dialect0=2, dialect13=1)
    assert _printed_cost(features, resources, True) == ("3费/2力", False)
    resources["dialect12"] = 1
    assert _printed_cost(features, resources, False) == ("3费/2力", False)
    assert _printed_cost(features, resources, True) == ("3费/2力", True)
    assert _printed_cost(features, {}, False) == ("3费/2力", None)
