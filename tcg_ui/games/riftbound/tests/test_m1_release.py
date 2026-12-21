"""工作台发行、席位投影能力和纯双人启动的独立回归"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace

import pytest

from tcg_ai.common.assets import REPO_ROOT, load_release
from tcg_ui.games.riftbound.backend.bridge import load_bridge
from tcg_ui.games.riftbound.backend.config import load_config


def _candidate(release, tmp_path, monkeypatch):
    manifest = tmp_path / "candidate.json"
    manifest.write_text(json.dumps(release), encoding="utf-8")
    monkeypatch.setenv("TCG_MANIFEST", str(manifest))
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "session"))
    monkeypatch.delenv("RIFTBOUND_WORKBENCH_NO_AI", raising=False)


def test_no_ai_needs_neither_model_assets_nor_torch(tmp_path, monkeypatch):
    """在无任何 AI 登记的发行上启动手控服务，不导入 PyTorch 或推理模块"""
    release = load_release()
    for key in ("models", "embeddings", "inference_baseline"):
        del release[key]
    release["ui"] = {"catalog": release["ui"]["catalog"]}
    _candidate(release, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="inference_baseline"):
        load_config()
    script = """
import sys
from tcg_ui.games.riftbound.backend.__main__ import build_service
service, jobs, cfg = build_service(port=0, no_ai=True)
try:
    assert cfg.weights_path is cfg.embeddings_path is cfg.belief_path is None
    assert service._registry.default_id() == 'human'
    assert [item['id'] for item in service._registry.list_json()] == ['human']
    assert not any(mod.startswith(('torch', 'tcg_ai.common.inference', 'tcg_ai.common.search',
                                   'tcg_ai.games.riftbound.adapters')) for mod in sys.modules)
    assert len(service._card_ids) == 1106
finally:
    service.shutdown()
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True, cwd=REPO_ROOT, timeout=60, env=os.environ.copy())


@pytest.mark.parametrize(
    "section,key",
    [
        ("pack", "sha256"),
        ("catalog", "ordered_card_ids_sha256"),
        ("catalog", "snapshot_id"),
        ("model", "embedding_sha256"),
        ("belief", "pack_sha256"),
        ("model", "sha256"),
        ("ui", "recommendations_sha256"),
    ],
)
def test_asset_mismatch_is_fatal(section, key, tmp_path, monkeypatch):
    """不能混用其他发行的卡序、模型、向量、读牌或推荐表"""
    release = load_release()
    if section == "model":
        target = next(model for model in release["models"] if model["model_id"] == release["inference_baseline"])
    elif section == "catalog" and key == "snapshot_id":
        target = release
    elif section in {"catalog", "belief"}:
        target = release["ui"].setdefault(section, {})
    else:
        target = release[section]
    target[key] = "0" * 64
    _candidate(release, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="与发行不匹配"):
        load_config()


def test_projection_and_build_identity_required_even_without_ai(monkeypatch):
    """双人模式也必须使用同一发行编译且支持按席位投影的桥"""
    cfg = load_config(no_ai=True)
    bridge = load_bridge(cfg)
    with pytest.raises(RuntimeError, match="提交"):
        load_bridge(replace(cfg, release_sha="0" * 40))
    with pytest.raises(RuntimeError, match="原生卡序"):
        load_bridge(replace(cfg, card_ids_sha256="0" * 64))
    monkeypatch.setattr(bridge, "BRIDGE_CAPABILITIES", ["feat4", "trans28.v1"])
    with pytest.raises(RuntimeError, match="viewer_public_projection"):
        load_bridge(cfg)


def test_package_contracts_still_importable():
    """保留原入口的三个公开类型且与定义模块共用相同对象"""
    from tcg_ai import ChoiceSchemaKind, ModelConfig, PublicObsBatch
    from tcg_ai.common.features import contracts

    assert (ChoiceSchemaKind, ModelConfig, PublicObsBatch) == (
        contracts.ChoiceSchemaKind,
        contracts.ModelConfig,
        contracts.PublicObsBatch,
    )
