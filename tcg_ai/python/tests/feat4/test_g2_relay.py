"""验证离线构筑摘要快照元数据与闭表隐私。"""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from tcg_ai.common.assets import asset_path
from tcg_ai.common.training.runtime import inference_config


@pytest.mark.parametrize("flag", [True, False, "true"])
def test_gate_metadata_mismatch_rejected(tmp_path, flag):
    """拒绝元数据和实际门参数不一致的快照"""
    path = tmp_path / "bad.safetensors"
    tensors = {"encoder.deck_gate": torch.zeros(())} if not flag else {}
    save_file(
        tensors,
        path,
        metadata={"feat_abi_version": "feat4", "model_config_json": json.dumps({"use_deck_summary": flag})},
    )
    with pytest.raises(ValueError, match="deck summary"):
        inference_config(path)


def test_u5k_deck_privacy(ext, pack_path, decks_dir, monkeypatch, tmp_path):
    """核验旧权重升档和闭表换构筑，覆盖双方视角及确定化子节点"""
    weight = asset_path("relay")
    asset_path("embeddings")
    from tcg_ai.games.riftbound.evaluation.diagnostics import g1_deck

    def make_pool(ext, public, enabled):
        return ext.Feat4EnvPool(
            pack_path,
            decks_dir,
            1,
            known_to_viewer=public,
            use_deck_summary=enabled,
            payment_version=1,
            fold_equivalent_runes=True,
        )

    monkeypatch.setattr(g1_deck, "WEIGHT", weight)
    monkeypatch.setattr(g1_deck, "_env", make_pool)
    result = g1_deck.audit_decks(ext, seeds=(100, 101, 102, 103))
    rows = result["rows"]
    assert len(rows) == 48 and all(max(r["hot"].values()) == 0 for r in rows)
    assert all(max(r["swap"].values()) == 0 for r in rows if not r["public"])
    assert all(min(r["swap"].values()) > 0 for r in rows if r["public"])
    (tmp_path / "privacy.json").write_text(json.dumps(result, indent=2), encoding="utf8")
