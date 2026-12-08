"""验证 Riftbound 卡文模板和向量清单，测试运行期间无需模型或外部资产"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture
def exporter(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """加载可独立运行的导出脚本

    Args:
        monkeypatch: 用于添加脚本目录的 pytest fixture。

    Returns:
        导出脚本模块。
    """
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("export_card_embeddings")


def test_text_template_keeps_full_rules_effect_and_zero_values(exporter: ModuleType) -> None:
    """规则与附着效果保留全文，缺省值与零值分开且关键字顺序稳定

    Args:
        exporter: 待测试的导出脚本。
    """
    payload = {
        "card_types": ["gear"],
        "super_types": ["equipment"],
        "domains": ["order", "body"],
        "cost": {"energy": 0, "power": None},
        "stats": {"might": None, "might_bonus": 2},
        "keywords": [{"name": "Shield"}, {"name": "Equip"}, {"name": "Shield"}],
    }
    assert exporter._card_text("星火", "ZH", "第一行\r\n第二行\r末行", "附着后加成。", payload) == (
        "Name: 星火\n"
        "Types: gear\n"
        "Supertypes: equipment\n"
        "Domains: order, body\n"
        "Energy: 0\n"
        "Power: null\n"
        "Might: null\n"
        "Might bonus: 2\n"
        "Keywords: Equip, Shield\n"
        "Rules language: ZH\n"
        "Rules text:\n第一行\n第二行\n末行\n"
        "Attached effect text:\n附着后加成。"
    )


def _export_fixture(exporter: ModuleType, tmp_path: Path) -> tuple[Path, list[str], list[str], dict[str, str]]:
    matrix_path = tmp_path / "test_bge-m3-1024d.safetensors"
    card_ids = ["riftbound:z-test", "riftbound:a-test"]
    texts = ["星火", "规则全文\nSpell effect"]
    scope = {"game_id": "riftbound", "pack_filename": "v136.tcgpak", "pack_sha256": "fixture"}
    matrix = np.eye(len(card_ids), exporter.DIMENSIONS, dtype=np.float32)
    exporter._export(matrix_path, card_ids, texts, scope, matrix, "cpu")
    return matrix_path, card_ids, texts, scope


def test_manifest_roundtrips_pack_order_and_sha256(exporter: ModuleType, tmp_path: Path) -> None:
    """验证实写文件、V2 加载器和逐行清单都按规则包顺序对齐

    Args:
        exporter: 待测试的导出脚本。
        tmp_path: 保存测试产物的临时目录。
    """
    matrix_path, card_ids, texts, scope = _export_fixture(exporter, tmp_path)
    assert exporter._verify_artifacts(matrix_path, card_ids, texts, scope) == (1.0, 1.0)
    manifest = json.loads(matrix_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["matrix_sha256"] == hashlib.sha256(matrix_path.read_bytes()).hexdigest()
    assert manifest["model"]["model_revision"] == exporter.MODEL_REVISION
    assert [row["card_def_id"] for row in manifest["rows"]] == [0, 1]
    assert [row["card_id"] for row in manifest["rows"]] == card_ids
    assert manifest["rows"][0]["input_sha256"] == hashlib.sha256("星火".encode()).hexdigest()
    vector = np.eye(1, exporter.DIMENSIONS, dtype="<f4")[0].tobytes()
    assert manifest["rows"][0]["vector_sha256"] == hashlib.sha256(vector).hexdigest()


@pytest.mark.parametrize("tampered_key", ["matrix_sha256", "input_sha256", "vector_sha256", "card_id", "model"])
def test_manifest_verification_rejects_tampering(exporter: ModuleType, tmp_path: Path, tampered_key: str) -> None:
    """清单中的文件指纹、行指纹、卡 ID 或模型规格篡改时校验失败

    Args:
        exporter: 待测试的导出脚本。
        tmp_path: 保存测试产物的临时目录。
        tampered_key: 要替换的清单字段。
    """
    matrix_path, card_ids, texts, scope = _export_fixture(exporter, tmp_path)
    manifest_path = matrix_path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    section = manifest if tampered_key in manifest else manifest["rows"][0]
    section[tampered_key] = "tampered"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致|不匹配"):
        exporter._verify_artifacts(matrix_path, card_ids, texts, scope)


def test_export_preserves_existing_different_file(exporter: ModuleType, tmp_path: Path) -> None:
    """同名文件内容不同时拒绝更改两份既有产物

    Args:
        exporter: 待测试的导出脚本。
        tmp_path: 保存测试产物的临时目录。
    """
    matrix_path, card_ids, texts, scope = _export_fixture(exporter, tmp_path)
    manifest_path = matrix_path.with_suffix(".json")
    old_matrix = matrix_path.read_bytes()
    old_manifest = manifest_path.read_bytes()
    different_matrix = np.eye(2, exporter.DIMENSIONS, dtype=np.float32)[::-1]
    with pytest.raises(FileExistsError, match="目标已存在"):
        exporter._export(matrix_path, card_ids, texts, scope, different_matrix, "cpu")
    assert matrix_path.read_bytes() == old_matrix
    assert manifest_path.read_bytes() == old_manifest
