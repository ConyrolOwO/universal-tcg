"""V7 阶段 0 的特征版本、异构推理与零漂移热启动回归。"""

import hashlib
import json
from dataclasses import replace
from importlib import import_module

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.v4.checkpoint import (
    build_v4_model_from_safetensors,
    load_v4_inference_safetensors,
    load_v4_inference_safetensors_compat,
    save_v4_inference_safetensors,
    warm_start_with_new_modules,
)
from tcg_ai.v4.training.runtime import ROOT, inference_config
from tcg_ai.v4.training.trajectory import pack_paths

_BASE = V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1)
_A = replace(_BASE, num_syn_bits=16, syn_entity_scalars=5)
_B = replace(_BASE, transition_dim=28)
_BOTH = replace(_A, transition_dim=28)
_CARDS = [str(i) for i in range(16)]


@pytest.fixture
def _assets():
    table = load_aligned_card_features(_CARDS, fallback_emb_dim=16)
    return table, {
        "card_ids_sha256": compute_card_ids_sha256(_CARDS),
        "embedding_sha256": hashlib.sha256(table.frozen_embeddings.numpy()).hexdigest(),
    }


def _metadata(path):
    with safe_open(path, framework="pt") as reader:
        return reader.metadata()


def test_feature_set_round_trip_and_arena_isolation(_assets, tmp_path, monkeypatch):
    """逐一核验四种版本和父哈希，直接加载与跨包加载均不修改其他控制器及全局随机流"""
    monkeypatch.syspath_prepend(str(ROOT / "ai/scripts/v4"))
    arena = import_module("eval_v4_policy_arena")
    table, hashes = _assets
    configs = [
        (_BASE, ["feat4"]),
        (_B, ["feat4", "trans28.v1"]),
        (_A, ["feat4", "feat4.1"]),
        (_BOTH, ["feat4", "feat4.1", "trans28.v1"]),
    ]
    loaded = []
    for idx, (cfg, features) in enumerate(configs):
        path = tmp_path / f"model-{idx}.inference.safetensors"
        net = V4Model(cfg, table)
        save_v4_inference_safetensors(path, net, card_ids=_CARDS, parent_sha256="b" * 64, **hashes)
        meta = _metadata(path)
        assert json.loads(meta["feature_set"]) == cfg.feature_set == features
        assert meta["parent_sha256"] == "b" * 64 and inference_config(path) == cfg
        before = torch.random.get_rng_state()
        model, _ = arena._load_controller(
            path, table, card_ids=_CARDS, device=torch.device("cpu"), compat_load=idx % 2 == 1, **hashes
        )
        assert torch.equal(torch.random.get_rng_state(), before)
        loaded.append(model)
    assert [model.config for model in loaded] == [cfg for cfg, _ in configs]
    assert len({m.decoder.start.data_ptr() for m in loaded}) == len(loaded)


def test_feature_fields_and_metadata_fail_closed(_assets, tmp_path):
    """拒绝覆盖旧 ABI、部分启用轨 A、无效版本或父哈希以及缺失关键配置的文件"""
    for options in (
        {"num_rel_bits": 32},
        {"num_syn_bits": 16},
        {"syn_entity_scalars": 5},
        {"num_syn_bits": 1, "syn_entity_scalars": 5},
        {"deck_graph": True},
        {"transition_dim": 16},
        {"transition_dim": False},
        {"num_syn_bits": 16.0, "syn_entity_scalars": 5},
    ):
        with pytest.raises(ValueError):
            replace(_BASE, **options)

    table, hashes = _assets
    path = tmp_path / "source.safetensors"
    model = V4Model(_BOTH, table)
    with pytest.raises(ValueError, match="parent_sha256"):
        save_v4_inference_safetensors(path, model, parent_sha256="not-a-hash", **hashes)
    save_v4_inference_safetensors(path, model, card_ids=_CARDS, **hashes)
    meta, tensors = _metadata(path), load_file(path)
    raw = json.loads(meta["model_config_json"])
    del raw["deck_graph"]
    invalid = [
        {k: v for k, v in meta.items() if k != "feature_set"},
        {k: v for k, v in meta.items() if k != "card_table_sha256"},
        dict(meta, feature_set='["feat4","trans28.v1","feat4.1"]'),
        dict(meta, feature_set='["feat4"]'),
        dict(meta, feature_set="feat4"),
        dict(meta, card_ids_json="[]"),
        dict(meta, parent_sha256="0" * 63),
        dict(meta, model_config_json=json.dumps(raw, sort_keys=True, separators=(",", ":"))),
    ]
    for i, bad in enumerate(invalid):
        corrupt = tmp_path / f"bad-{i}.safetensors"
        save_file(tensors, corrupt, metadata=bad)
        with pytest.raises(ValueError):
            inference_config(corrupt)
        with pytest.raises(ValueError):
            load_v4_inference_safetensors(corrupt, model, **hashes)
        with pytest.raises(ValueError):
            load_v4_inference_safetensors_compat(corrupt, model, target_card_ids=_CARDS)


@torch.no_grad()
def test_legacy_warm_start_bitwise_and_new_parameter_guards(_assets, packed_world, tmp_path, monkeypatch):
    """对旧文件逐位核验策略与价值，用测试投影检查新增参数白名单、零初始化和扩展方向"""
    table, hashes = _assets
    original = V4Model(_BASE, table).eval()
    current = tmp_path / "current.safetensors"
    save_v4_inference_safetensors(current, original, card_ids=_CARDS, **hashes)
    meta, params = _metadata(current), load_file(current)
    del meta["feature_set"]
    assert "parent_sha256" not in meta
    assert (
        not {"num_syn_bits", "syn_entity_scalars", "deck_graph", "transition_dim"}
        & json.loads(meta["model_config_json"]).keys()
    )
    legacy = tmp_path / "legacy.safetensors"
    save_file(params, legacy, metadata=meta)
    assert inference_config(legacy).feature_set == ["feat4"]

    # 首版只测试新增参数的契约，正式协同通道和重排网络由后续阶段接入。
    init = V4Model.__init__

    def with_projections(self, cfg, table):
        init(self, cfg, table)
        if cfg.transition_dim:
            self.decoder.reranker = nn.Linear(cfg.transition_dim, 1)
            nn.init.zeros_(self.decoder.reranker.weight)
            nn.init.zeros_(self.decoder.reranker.bias)
        if cfg.num_syn_bits:
            layer = self.encoder.layers[0]
            layer.syn_bias = nn.Linear(cfg.num_syn_bits, cfg.nhead, bias=False)
            nn.init.zeros_(layer.syn_bias.weight)

    monkeypatch.setattr(V4Model, "__init__", with_projections)
    batch = adapt_batch(packed_world())
    stop, skip, play = ([0, i, 0, 0] for i in (0, 1, 5))
    paths = pack_paths([[skip, stop], [play, stop]])
    masks = pack_paths([[skip, play], [stop], [skip, play], [stop]])

    def scores(net):
        world = net.encode(batch)
        scores = net.decoder.score_sequences(world, paths, np.array([0, 2]), masks)
        return world.v_pub_logit, scores.log_pi

    def parity(parent, target):
        for old, loaded, warm in zip(scores(original), scores(parent), scores(target), strict=True):
            assert torch.equal(old, loaded) and torch.equal(old, warm)
        assert torch.count_nonzero(target.decoder.reranker(torch.ones(2, 28))) == 0
        assert torch.count_nonzero(target.encoder.layers[0].syn_bias(torch.ones(2, 16))) == 0

    target = warm_start_with_new_modules(legacy, _BOTH, table, strict_zero_parity_fn=parity)
    assert all(torch.equal(target.get_parameter(name), tensor) for name, tensor in params.items())
    assert target.decoder.verb_embedding is target.encoder.tokens.verb_embedding
    # 轨 B 已经训练过时，接力加 A 不得重置 B。
    b_only = warm_start_with_new_modules(legacy, _B, table)
    b_only.decoder.reranker.bias.fill_(1)
    trained = tmp_path / "trained.safetensors"
    save_v4_inference_safetensors(trained, b_only, **hashes)
    assert build_v4_model_from_safetensors(trained, table).decoder.reranker.bias.item() == 1
    merged = warm_start_with_new_modules(trained, _BOTH, table)
    assert merged.decoder.reranker.bias.item() == 1 and not merged.encoder.layers[0].syn_bias.weight.count_nonzero()
    with pytest.raises(ValueError, match="feature_set"):
        warm_start_with_new_modules(trained, _A, table)
    with pytest.raises(ValueError, match="parity"):
        warm_start_with_new_modules(legacy, _B, table, strict_zero_parity_fn=lambda *_: False)

    def bad_init(self, cfg, table):
        with_projections(self, cfg, table)
        if cfg.transition_dim:
            self.decoder.reranker.bias.fill_(1)
        if cfg.num_syn_bits:
            self.encoder.unregistered_projection = nn.Linear(1, 1)

    monkeypatch.setattr(V4Model, "__init__", bad_init)
    with pytest.raises(ValueError, match="zero initialization"):
        warm_start_with_new_modules(legacy, _B, table)
    with pytest.raises(ValueError, match="unregistered_projection"):
        warm_start_with_new_modules(legacy, _A, table)
    missing = {k: v for k, v in params.items() if k != "decoder.start"}
    unexpected = {**params, "decoder.reranker.bias": torch.zeros(1)}
    for i, bad in enumerate((missing, unexpected)):
        corrupt = tmp_path / f"corrupt-{i}.safetensors"
        save_file(bad, corrupt, metadata=meta)
        with pytest.raises(ValueError, match="parameter keys"):
            warm_start_with_new_modules(corrupt, _BOTH, table)
