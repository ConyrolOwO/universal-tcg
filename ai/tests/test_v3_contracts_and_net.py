"""feat3 张量、卡表与跨产物 ABI 的联合验收"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from tcg_ai import contracts
from tcg_ai.contracts import (
    FEAT_ABI_VERSION,
    ArtifactAbiMetadata,
    ModelConfig,
    PublicObsBatch,
    compute_card_ids_sha256,
    compute_file_sha256,
    load_inference_safetensors,
    save_inference_safetensors,
    validate_abi_metadata,
)
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.model.network import TcgPolicyValueNetV3

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = Path(os.environ.get("TCG_DATA_DIR", _REPO_ROOT / "assets"))
_PACK_BASENAME = "riftbound_2026-11-29_standard_v136_tournament-validation"
_PACK_PATH = Path(os.environ.get("TCG_PACK_PATH", _DATA_ROOT / "packs/riftbound" / f"{_PACK_BASENAME}.tcgpak"))
_EMBEDDING_PATH = Path(
    os.environ.get("TCG_EMB_PATH", _DATA_ROOT / "embeddings/riftbound" / f"{_PACK_BASENAME}_bge-m3-1024d.safetensors")
)
_DECKS_DIR = _REPO_ROOT / "tcg_database/games/riftbound/decks/tournament"
_CPU = torch.device("cpu")
_BRIDGE_CONSTANTS = {
    "FEAT_ABI_VERSION": "feat3",
    "GLOBAL_DIM": 136,
    "CHOICE_META_DIM": 16,
    "ENTITY_FEAT_DIM": 80,
    "CAND_FEAT_DIM": 32,
    "HISTORY_FEAT_DIM": 16,
    "CARD_STRUCT_DIM": 64,
    "NUM_REL_EDGE_TYPES": 11,
    "NUM_ACTION_KINDS": 1024,
    "MAX_ENTITIES": 96,
    "MAX_HISTORY": 32,
    "MAX_DECK_TRACKER": 48,
    "OPP_BELIEF_SLOTS": 24,
    "DECK_TRACKER_FEAT_DIM": 16,
    "MAX_CANDIDATES": 64,
    "MAX_PRIV_TOKENS": 32,
    "PRIV_FEAT_DIM": 20,
}


@pytest.fixture(scope="module")
def v136_pool() -> Any:
    """返回载有真实 v136 规则包的公共环境"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not _PACK_PATH.is_file() or not _DECKS_DIR.is_dir():
        pytest.skip("缺少 v136 规则包或赛事牌表")
    pool = bridge.RiftboundEnvPool(str(_PACK_PATH), str(_DECKS_DIR), 2)
    pool.reset([(0, 1, 31), (1, 2, 32)])
    return pool


def test_bridge_and_python_agree_on_every_exported_abi_constant() -> None:
    """逐项比对 Rust、Python 与冻结 ABI 表"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    for name, expected in _BRIDGE_CONSTANTS.items():
        assert getattr(bridge, name) == getattr(contracts, name) == expected, name
    assert contracts.DEFAULT_CARD_EMB_DIM == 1024
    assert contracts.AUX_TEMPO_DIM == 3


@pytest.mark.parametrize(
    ("name", "dims"),
    [
        ("tiny", (192, 4, 3, 512, 96, 64, 32)),
        ("base", (384, 8, 6, 1024, 192, 64, 64)),
        ("large", (512, 8, 8, 1536, 256, 64, 64)),
    ],
)
def test_v3_presets_serialize_full_canonical_configs(name: str, dims: tuple[int, ...]) -> None:
    """校验模型档位尺寸与配置 JSON 的稳定回环"""
    cfg = ModelConfig.from_yaml(_REPO_ROOT / "ai/configs" / f"model_v3_{name}.yaml")
    assert cfg.name == f"v3-{name}"
    assert (
        cfg.d_model,
        cfg.nhead,
        cfg.num_layers,
        cfg.d_ff,
        cfg.card_proj_dim,
        cfg.card_struct_dim,
        cfg.card_delta_dim,
    ) == dims
    assert cfg == ModelConfig(**json.loads(cfg.to_canonical_json()))
    assert cfg.to_canonical_json() == json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"))
    assert cfg.embed_init_std == 0.02
    assert cfg.option_logit_cap is None


def test_real_v136_card_table_aligns_all_frozen_vectors_and_rust_structure(v136_pool: Any) -> None:
    """验证真实 1106 张卡文向量与 Rust 结构表的同序对齐"""
    if not _EMBEDDING_PATH.is_file():
        pytest.skip("缺少 v136 1024d 卡文向量")
    card_ids = v136_pool.card_ids()
    struct = v136_pool.card_struct_features()
    table = load_aligned_card_features(card_ids, _EMBEDDING_PATH, struct_features=struct)
    manifest = json.loads(_EMBEDDING_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    assert table.matched_count == table.total_cards == 1106
    assert table.frozen_embeddings.shape == (1108, 1024)
    assert table.frozen_embeddings.isfinite().all()
    assert torch.count_nonzero(table.frozen_embeddings[:2]) == 0
    assert table.struct_features.shape == (1108, 64)
    assert torch.count_nonzero(table.struct_features[:2]) == 0
    assert torch.count_nonzero(table.struct_features[2:]) > 0
    assert torch.equal(table.struct_features, torch.from_numpy(struct))
    assert table.card_ids_sha256 == manifest["scope"]["ordered_card_ids_sha256"]
    assert table.embedding_sha256 == manifest["matrix_sha256"]


@pytest.mark.parametrize(
    ("key", "suffix"),
    [
        ("global_feat", (96,)),
        ("choice_meta_feat", (8,)),
        ("entity_num_feat", (96, 48)),
        ("history_feat", (32, 24)),
        ("cand_feat", (64, 40)),
    ],
)
def test_public_batch_rejects_every_incompatible_feature_width(
    v136_pool: Any, key: str, suffix: tuple[int, ...]
) -> None:
    """即使没有 ABI 标记，也拒绝旧版或畸形张量"""
    raw = v136_pool.observe_public()
    raw.pop("feat_abi_version")
    raw[key] = np.zeros((2, *suffix), dtype=np.float32)
    with pytest.raises(ValueError, match=key):
        PublicObsBatch.from_bridge_dict(raw, _CPU)


def test_public_batch_transfers_new_fields_and_rejects_legacy_abi(v136_pool: Any) -> None:
    """验证新特征和指针类型随公开批次正确传输与拼接"""
    raw = v136_pool.observe_public()
    assert raw["feat_abi_version"] == v136_pool.feat_abi_version() == FEAT_ABI_VERSION
    obs = PublicObsBatch.from_bridge_dict(raw, _CPU)
    combined = PublicObsBatch.concat([obs, obs])
    assert combined.batch_size == 4
    assert combined.choice_meta_feat.shape == (4, 16)
    assert combined.choice_meta_feat.dtype == torch.float32
    for name in ("prompt_source_card_id", "prompt_source_ptr", "history_action_kind", "cand_action_kind"):
        actual = getattr(combined, name)
        expected = torch.as_tensor(raw[name], dtype=torch.long)
        assert actual.dtype == torch.long
        assert torch.equal(actual[:2], expected)
        assert torch.equal(actual[2:], expected)

    with pytest.raises(ValueError, match="feat_abi_version"):
        PublicObsBatch.from_bridge_dict({**raw, "feat_abi_version": "feat2"}, _CPU)
    raw.pop("history_action_kind")
    with pytest.raises(ValueError, match="history_action_kind"):
        PublicObsBatch.from_bridge_dict(raw, _CPU)


def test_public_batch_requires_native_integer_allocation_constraints(v136_pool: Any) -> None:
    """活动分配选票缺少原生约束时拒绝构造或拼接"""
    raw = v136_pool.observe_public()
    raw["choice_schema_kind"][:] = contracts.ChoiceSchemaKind.ALLOCATE
    obs = PublicObsBatch.from_bridge_dict(raw, _CPU)
    with pytest.raises(ValueError, match="Allocate"):
        PublicObsBatch.concat([obs, replace(obs, choice_alloc_max_each=None)])
    raw.pop("choice_alloc_min_each")
    with pytest.raises(ValueError, match="Allocate"):
        PublicObsBatch.from_bridge_dict(raw, _CPU)


def test_card_table_reorders_manifest_rows_and_rejects_bad_alignment(tmp_path: Path) -> None:
    """校验逐行重排、部分匹配、维度与哈希检查"""
    path = tmp_path / "sample.safetensors"
    matrix = torch.arange(6, dtype=torch.float32).view(2, 3)
    save_file({"embeddings": matrix}, str(path))
    sidecar = path.with_suffix(".json")
    meta = {"rows": ["riftbound:b", "riftbound:a"], "sha256": compute_file_sha256(path), "embedding_dim": 3}
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    ids = ["riftbound:a", "riftbound:b"]
    table = load_aligned_card_features(ids, path)
    assert table.card_ids_sha256 == compute_card_ids_sha256(ids)
    assert table.embedding_sha256 == meta["sha256"]
    torch.testing.assert_close(table.frozen_embeddings[2:], matrix.flip(0))

    with pytest.raises(ValueError, match="1/2"):
        load_aligned_card_features(["riftbound:b", "riftbound:absent"], path)
    partial = load_aligned_card_features(["riftbound:b", "riftbound:absent"], path, strict_alignment=False)
    assert partial.matched_count == 1
    assert not partial.frozen_embeddings[-1].any()
    for key, bad_value in (("sha256", "wrong"), ("embedding_dim", 4)):
        sidecar.write_text(json.dumps({**meta, key: bad_value}), encoding="utf-8")
        with pytest.raises(ValueError, match=key):
            load_aligned_card_features(ids, path)


def test_card_table_rejects_nonfinite_vectors_and_invalid_structure(tmp_path: Path) -> None:
    """拦截非有限向量、错误形状和预留行污染"""
    offline = load_aligned_card_features(["a"])
    assert offline.frozen_embeddings.shape == (3, 1024)
    assert offline.card_ids_sha256 is None
    assert offline.embedding_sha256 is None

    with pytest.raises(ValueError, match="结构表"):
        load_aligned_card_features(["a"], struct_features=np.zeros((3, 63)))
    corrupt = torch.zeros((3, 64))
    corrupt[1, 0] = 1
    with pytest.raises(ValueError, match="HIDDEN_BACK"):
        load_aligned_card_features(["a"], struct_features=corrupt)
    corrupt[1, 0] = 0
    corrupt[2, 0] = float("inf")
    with pytest.raises(ValueError, match="有限"):
        load_aligned_card_features(["a"], struct_features=corrupt)

    path = tmp_path / "nonfinite.safetensors"
    save_file({"embeddings": torch.tensor([[0.0, float("nan")]])}, str(path))
    with pytest.raises(ValueError, match="有限"):
        load_aligned_card_features(["a"], path)


def _test_metadata(cfg: ModelConfig) -> ArtifactAbiMetadata:
    return ArtifactAbiMetadata(FEAT_ABI_VERSION, "a" * 64, "b" * 64, "c" * 64, cfg.to_canonical_json())


def test_npz_shards_and_pt_checkpoints_share_abi_validation(tmp_path: Path) -> None:
    """校验 Unicode 标量分片、训练断点和旧版分片拒绝行为"""
    cfg = ModelConfig(use_aux_search_value_head=True, detach_backbone_for_priv=True)
    meta = _test_metadata(cfg)
    deploy_meta = _test_metadata(cfg.for_inference())
    header = asdict(meta)

    current = tmp_path / "current.npz"
    np.savez(current, **header)
    with np.load(current, allow_pickle=False) as shard:
        assert validate_abi_metadata(shard, meta) == meta
        with pytest.raises(ValueError, match="model_config_json"):
            validate_abi_metadata(shard, deploy_meta)

    old = tmp_path / "old.npz"
    np.savez(old, **{**header, "feat_abi_version": "feat2"})
    with np.load(old, allow_pickle=False) as shard, pytest.raises(ValueError, match="feat_abi_version"):
        validate_abi_metadata(shard, meta)

    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"metadata": header, "step": 17}, checkpoint)
    state = torch.load(checkpoint, weights_only=True)
    assert validate_abi_metadata(state["metadata"], meta) == meta
    with pytest.raises(ValueError, match="model_config_json"):
        validate_abi_metadata(state["metadata"], deploy_meta)


def test_public_inference_artifact_strips_training_only_weights_and_rejects_tampering(tmp_path: Path) -> None:
    """公开推理产物仅加载 ABI 一致的公开权重"""
    deploy_cfg = ModelConfig(d_model=8, nhead=1, num_layers=1, d_ff=16, card_proj_dim=4, option_logit_cap=15.0)
    cfg = replace(deploy_cfg, use_aux_search_value_head=True, detach_backbone_for_priv=True)
    assert cfg.for_inference() == deploy_cfg
    table = load_aligned_card_features(["card"])
    net = TcgPolicyValueNetV3(cfg, table)
    net.privileged_critic = nn.Linear(8, 1)
    assert any(name.startswith("aux_search_value_head.") for name in net.state_dict())
    meta = _test_metadata(cfg)
    deploy_meta = _test_metadata(deploy_cfg)
    deploy_header = asdict(deploy_meta)
    path = tmp_path / "public.inference.safetensors"
    save_inference_safetensors(path, net, meta)
    with safe_open(str(path), framework="pt") as artifact:
        assert artifact.metadata() == deploy_header
    loaded = load_inference_safetensors(path, expected_metadata=deploy_meta)
    assert load_inference_safetensors(path, expected_metadata=meta).keys() == loaded.keys()
    assert loaded.keys() == {
        key for key in net.state_dict() if not key.startswith(("privileged_critic.", "aux_search_value_head."))
    }
    for name, weight in loaded.items():
        assert torch.equal(weight, net.state_dict()[name])
    deployment = TcgPolicyValueNetV3(deploy_cfg, table)
    deployment.load_state_dict(loaded, strict=True)

    save_inference_safetensors(path, net, deploy_meta)
    legacy = tmp_path / "legacy.inference.safetensors"
    save_file(loaded, str(legacy), metadata=asdict(meta))
    deployment.load_state_dict(load_inference_safetensors(legacy, expected_metadata=deploy_meta), strict=True)

    different_meta = _test_metadata(replace(deploy_cfg, option_logit_cap=12.0))
    with pytest.raises(ValueError, match="model_config_json"):
        save_inference_safetensors(path, net, different_meta)

    for field_name, value in (
        ("feat_abi_version", "feat2"),
        ("pack_sha256", "f" * 64),
        ("card_ids_sha256", "f" * 64),
        ("embedding_sha256", "f" * 64),
        ("model_config_json", different_meta.model_config_json),
        ("model_config_json", "{}"),
    ):
        tampered = {**deploy_header, field_name: value}
        save_file({"public.weight": torch.ones(1)}, str(path), metadata=tampered)
        with pytest.raises(ValueError, match=field_name):
            load_inference_safetensors(path, expected_metadata=deploy_meta)
        tampered.pop(field_name)
        save_file({"public.weight": torch.ones(1)}, str(path), metadata=tampered)
        with pytest.raises(ValueError, match=field_name):
            load_inference_safetensors(path, expected_metadata=deploy_meta)

    save_file({"privileged_critic.weight": torch.ones(1)}, str(path), metadata=deploy_header)
    with pytest.raises(ValueError, match="训练专用"):
        load_inference_safetensors(path, expected_metadata=deploy_meta)
