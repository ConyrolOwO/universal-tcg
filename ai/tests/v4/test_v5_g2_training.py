"""验证异构快照热切、强制步侧表及评论家预热恢复。"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from tcg_ai.v4 import PrivilegedCritic, V4Model, V4ModelConfig
from tcg_ai.v4.checkpoint import save_v4_inference_safetensors
from tcg_ai.v4.training.chain_supervision import _load_obs_npz, save_obs_npz
from tcg_ai.v4.training.stage2_runner import CompiledSnapshotCache
from tcg_ai.v4.training.trajectory import merge_observations


@pytest.fixture
def train(monkeypatch):
    """导入当前检出目录中的 Stage 2 入口"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/v4"))
    import train_v4_stage2_rnad

    return train_v4_stage2_rnad


def _small_config():
    return V4ModelConfig.tiny(d_model=32, d_ff=64, nhead=2, encoder_layers=1, decoder_layers=1)


def test_transition_snapshot_slot_cleared_for_legacy(tmp_path):
    """在一个槽位内交替加载两代快照，拒绝损坏快照且不污染当前对手"""
    cfg = _small_config()
    table = torch.randn(24, 16)
    old = V4Model(cfg, table)
    new = V4Model(replace(cfg, transition_dim=28), table)
    with torch.no_grad():
        new.decoder.reranker.out.weight.fill_(0.625)
    meta = {"card_ids_sha256": "a" * 64, "embedding_sha256": "b" * 64}
    old_file = tmp_path / "old.safetensors"
    new_file = tmp_path / "new.safetensors"
    save_v4_inference_safetensors(old_file, old, **meta)
    save_v4_inference_safetensors(new_file, new, **meta)
    cache = CompiledSnapshotCache(
        new.config, table, torch.device("cpu"), cpu_cache_size=2, gpu_cache_size=1, metadata=meta
    )
    slot = cache.get_runner("new", new_file)
    assert torch.all(slot.decoder.reranker.out.weight == 0.625)
    assert cache.get_runner("old", old_file) is slot
    assert not slot.decoder.reranker.out.weight.count_nonzero()
    for key, param in old.named_parameters():
        torch.testing.assert_close(slot.get_parameter(key), param, atol=0, rtol=0)
    assert cache.get_runner("new", new_file) is slot
    assert torch.all(slot.decoder.reranker.out.weight == 0.625)

    bad = tmp_path / "bad.safetensors"
    with safe_open(new_file, framework="pt") as source:
        header = source.metadata()
    tensors = load_file(new_file)
    save_file(tensors, bad, metadata={**header, "embedding_sha256": "c" * 64})
    with pytest.raises(ValueError, match="assets mismatch"):
        cache.get_runner("bad_asset", bad)
    del tensors["decoder.reranker.out.weight"]
    save_file(tensors, bad, metadata=header)
    with pytest.raises(ValueError, match="keys mismatch"):
        cache.get_runner("bad_reranker", bad)
    assert cache.get_runner("new", new_file) is slot
    assert torch.all(slot.decoder.reranker.out.weight == 0.625)


def test_deck_forced_slot_round_trip(train, packed_world, tmp_path):
    """强制槽回退和监督落盘保持本帧公开台账，不混入相邻槽位"""
    first = dict(packed_world(), own_pool=np.asarray([[0, 3, 2]]))
    last = dict(packed_world(n=271), own_pool=np.asarray([[0, 4, 2], [0, 5, 1]]))
    merged = merge_observations([first, last])
    single = train._extract_single_slot_obs(merged, 1)
    path = tmp_path / "frame.npz"
    save_obs_npz(path, single)
    reloaded = _load_obs_npz(path)
    for name in ("frames", "pages", "own_pool"):
        np.testing.assert_array_equal(single[name], last[name])
        np.testing.assert_array_equal(reloaded[name], last[name])


def test_legacy_lr_schedule_resume(train):
    """无重排头的旧模型保持单组参数顺序和调度学习率"""
    cfg = _small_config()
    model = V4Model(cfg, torch.randn(24, 16))
    critic = PrivilegedCritic(cfg)
    args = argparse.Namespace(lr=1e-3, weight_decay=1e-4)
    saved = train._learner_optimizer(model, critic, args, torch.device("cpu")).state_dict()
    restored = train._learner_optimizer(model, critic, args, torch.device("cpu"))
    train._load_optimizer_state(restored, saved)
    train._schedule_learner(restored, 3e-5)
    groups = restored.param_groups
    assert len(groups) == 1
    assert groups[0]["lr"] == 3e-5
    expected = [*model.parameters(), *critic.parameters()]
    assert list(map(id, groups[0]["params"])) == list(map(id, expected))


def test_resume_mid_critic_warmup(train, ext, pack_path, decks_dir, tmp_path, monkeypatch):
    """首次更新后重启，继续原定预热，进入 R-NaD 后再启用公开价值损失"""
    monkeypatch.setattr(train, "_build_config", lambda tier: _small_config())
    monkeypatch.setattr(train, "bridge", lambda training: ext)
    args = [
        "train",
        "--out-dir",
        str(tmp_path),
        "--pack",
        pack_path,
        "--decks",
        decks_dir,
        "--device",
        "cpu",
        "--num-envs",
        "4",
        "--unroll-steps",
        "7",
        "--learner-chunk-steps",
        "3",
        "--disable-league",
        "--fold-equivalent-runes",
        "--payment-version",
        "1",
        "--log-interval",
        "1",
    ]
    latest = tmp_path / "latest.pt"
    prior_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            first = ["--total-updates", "1", "--reset-priv-critic", "--critic-warmup-updates", "2"]
            monkeypatch.setattr(sys, "argv", [*args, *first])
            train.main()
            state = torch.load(latest, weights_only=False, map_location="cpu")
            assert state["critic_warmup_until"] == 2
            monkeypatch.setattr(sys, "argv", [*args, "--resume", str(latest), "--total-updates", "3"])
            train.main()
    finally:
        torch.set_num_threads(prior_threads)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
    assert [r["phase"] for r in rows] == ["critic_warmup", "critic_warmup", "rnad"]
    assert all(r["loss_v_pub"] == 0 for r in rows[:2])
    assert rows[-1]["loss_v_pub"] == rows[-1]["loss_v_pub_vtrace"] > 0
