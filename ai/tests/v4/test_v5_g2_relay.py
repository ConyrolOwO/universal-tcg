"""验证离线构筑摘要快照元数据与闭表隐私。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tcg_ai.v4.training.runtime import inference_config

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "ai/scripts/v4"
WEIGHT = ROOT / "runs/v4_base_feat4_3x4090/stage2_v45_relay_u12k/snapshots/rnad_u005000.inference.safetensors"
EMBED = (
    ROOT.parent
    / "tcg_database_v2/embeddings/riftbound_2026-11-29_standard_v136_tournament-validation_bge-m3-1024d.safetensors"
)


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
    if not WEIGHT.is_file() or not EMBED.is_file():
        pytest.skip("需要本地 relay u005000 和 V136 卡文向量")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import v5_g1_deck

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

    monkeypatch.setattr(v5_g1_deck, "WEIGHT", WEIGHT)
    monkeypatch.setattr(v5_g1_deck, "_env", make_pool)
    result = v5_g1_deck.audit_decks(ext, seeds=(100, 101, 102, 103))
    rows = result["rows"]
    assert len(rows) == 48 and all(max(r["hot"].values()) == 0 for r in rows)
    assert all(max(r["swap"].values()) == 0 for r in rows if not r["public"])
    assert all(min(r["swap"].values()) > 0 for r in rows if r["public"])
    (tmp_path / "privacy.json").write_text(json.dumps(result, indent=2), encoding="utf8")
