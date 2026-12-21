"""G1 构筑残差的真实热启动、隐私、分片及配对标签约束。"""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from tcg_ai.common.checkpoint.weights import load_v4_inference_safetensors, save_v4_inference_safetensors
from tcg_ai.common.feat4 import FEAT4_COLUMNS, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.training.learner.stage2_runner import merge_frame_records_to_obs, split_obs_to_frame_records
from tcg_ai.common.training.rollout.shards import load_v4_shard, merge_v4_shards, slice_v4_shard, write_v4_shard
from tcg_ai.common.training.rollout.trajectory import merge_observations
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_deck import _env, audit_decks
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_eval import evaluate
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_pairs import _label, _measure, _pool, _relay


def test_relay_full_actions_closed_worlds_and_open_lists(ext):
    """锁定开局、中盘、换席和两个独立确定化世界的所有原生动作与价值"""
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        result = audit_decks(ext)
    finally:
        torch.set_num_threads(old)
    rows = result["rows"]
    assert {r["seat"] for r in rows} == {0, 1}
    assert {r["frame"] for r in rows if not r["public"]} == {"opening", "turn5", "world_0", "world_1"}
    assert all(max(r["hot"].values()) == 0 for r in rows)
    assert all(max(r["swap"].values()) == 0 for r in rows if not r["public"])
    assert all(min(r["swap"].values()) > 0 for r in rows if r["public"])
    assert result["gate_gradient"] != 0


def test_deck_gate_round_trip_and_legacy_keys(tmp_path, packed_world):
    """兼容旧结构与开启后的精确恢复，拒绝将带门控的存档无提示降级"""
    assert "own_pool" not in FEAT4_COLUMNS
    cfg = V4ModelConfig.tiny(d_model=32, d_ff=64, nhead=2, encoder_layers=1, decoder_layers=1)
    table = torch.randn(128, 16)
    old = V4Model(cfg, table).eval()
    new = V4Model(replace(cfg, use_deck_summary=True), table).eval()
    assert set(new.state_dict()) - set(old.state_dict()) == {"encoder.deck_gate"}
    assert new.encoder.deck_gate.item() == 0
    hashes = dict(card_ids_sha256="a" * 64, embedding_sha256="b" * 64)
    path = tmp_path / "summary.safetensors"
    save_v4_inference_safetensors(path, old, **hashes)
    load_v4_inference_safetensors(path, new, **hashes)
    obs = packed_world(271)
    with pytest.raises(ValueError, match="own_pool"):
        adapt_batch(obs, config=new.config)
    frame = {**obs, "own_pool": np.array([[0, 4, 3], [0, 7, 1]], dtype=np.int64)}
    with pytest.raises(ValueError, match="mixed"):
        merge_observations([obs, frame])
    with pytest.raises(ValueError, match="duplicate"):
        adapt_batch(dict(frame, own_pool=frame["own_pool"][[0, 0]]))
    with torch.no_grad():
        batch = adapt_batch(frame, config=new.config)
        assert torch.equal(old(adapt_batch(obs)).h, new(batch).h)
        cards = new.encoder.tokens.project_cards(torch.tensor([6, 9]))
        summary = new.encoder.deck_summary(batch)
        torch.testing.assert_close(summary[0, 0], (3 * cards[0] + cards[1]) / 4)
        assert summary[0, 1].count_nonzero() == 0
        new.encoder.deck_gate.fill_(0.75)
        assert not torch.equal(old(adapt_batch(obs)).h, new(batch).h)
        save_v4_inference_safetensors(path, new, **hashes)
        new.encoder.deck_gate.zero_()
    load_v4_inference_safetensors(path, new, **hashes)
    assert new.encoder.deck_gate.item() == 0.75
    with pytest.raises(ValueError, match="metadata mismatch"):
        load_v4_inference_safetensors(path, old, **hashes)


def test_deck_summary_shard_reordering(ext, tmp_path):
    """单帧记录、乱序重复分片和训练合批保留各帧台账"""
    pool = _env(ext, True, True)
    pool.reset([(0, 1, 45)], first_seat=0)
    inputs = []
    records = []
    for _ in range(2):
        batch = pool.observe_and_legal_batch([0], limit=4096)
        obs = batch["observation"]
        inputs.append(obs)
        seq, masks = batch["sequences"], batch["masks"]
        path = seq["symbols"][: int(seq["offsets"][1])]
        bounds = masks["offsets"][: len(path) + 1]
        records.extend(
            split_obs_to_frame_records(obs, [path], [(masks["symbols"][: int(bounds[-1])], np.diff(bounds))])
        )
        assert pool.step([(0, path.tolist())]) == [None]
    path = write_v4_shard(
        tmp_path / "shard.npz",
        records,
        outcomes=[0, 1],
        game_ids=[10, 10],
        pack_sha256="a" * 64,
        card_ids_sha256="b" * 64,
    )
    shard = load_v4_shard(path)
    data = merge_v4_shards([shard, shard])
    obs, *_ = slice_v4_shard(data, [3, 0, 1])
    truth = merge_observations([inputs[1], inputs[0], inputs[1]])
    other = merge_frame_records_to_obs([records[1], records[0], records[1]])
    for name in ("own_pool", "opp_pool"):
        np.testing.assert_array_equal(obs[name], truth[name])
        np.testing.assert_array_equal(other[name], truth[name])
    assert adapt_batch(obs).own_pool is not None


def test_q_world_pairing_and_uncertainty_mask(ext):
    """配对必须可复演，样本过少或非终局不能得到硬标签"""
    pool = _pool(ext, 3)
    row = _relay()[0]
    sample = _measure(pool, row, 2)
    assert sample == _measure(pool, row, 2)
    assert sample["hard_label"] is None and sample["missing"] == 0
    assert _label([[1, 0]] * 32)["hard_label"] == 1
    assert _label([[0, 1]] * 32)["hard_label"] == -1
    assert _label([[0, 1]] * 32 + [[1, None]])["hard_label"] is None
    assert _label([[0, 1], [1, 0]] * 32)["hard_label"] is None


def test_exported_policy_evaluation_has_fixed_denominators(ext):
    """用窄公开网跑全套真实前缀，检查分母、同名目标概率去重和 S156 无阳性"""
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        n = len(_env(ext, True, True).card_ids)
        config = V4ModelConfig.tiny(
            d_model=32, d_ff=64, nhead=2, encoder_layers=1, decoder_layers=1, use_deck_summary=True
        )
        net = V4Model(config, torch.zeros(n + 2, 16)).eval()
        result = evaluate(ext, net)
    finally:
        torch.set_num_threads(old)
    json.dumps(result, allow_nan=False)
    assert result["deck"] and len(result["rows"]) == 160
    assert all(result["relay"][str(q)]["pairs"] == 25 for q in (7, 13, 15))
    assert [result["safety"][kind]["positive"] for kind in ("star", "rescue", "s156")] == [3, 4, 0]
    responses = [r for r in result["rows"] if r["kind"] == "relay"]
    assert sum(len(r["targets"]) == 2 for r in responses) == 8
    assert all(0 <= r["p"] <= 1.00001 and 1 <= r["rank"] <= r["legal"] for r in responses)
    assert next(r["hit"] for r in result["rows"] if r["kind"] == "s156") is None
