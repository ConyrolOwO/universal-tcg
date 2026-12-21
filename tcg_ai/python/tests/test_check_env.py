"""隔离验证自检命令，覆盖清单、双端资产选择及多项错误汇报"""

import hashlib
import json
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save

from tcg_ai.common import assets
from tcg_ai.common.checkpoint.weights import _inference_config
from tcg_ai.common.cli import check_env
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.models.config import V4ModelConfig

_HEAD = "1" * 40
_IDS = ["game:a", "game:b"]


def _file(root: Path, name: str, content: bytes | dict) -> dict:
    raw = content if isinstance(content, bytes) else json.dumps(content).encode()
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {"path": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _split(root: Path, split: str, group: str, origin: str) -> dict:
    deck = {"game_id": "game", "target_format": "standard", "metadata": {"origin_kind": origin}}
    name = f"tcg_database/games/game/decks/{group}/one.json"
    file = _file(root, name, {"deck_id": split, "deck": deck})
    row = {
        "deck_id": split,
        "game_id": "game",
        "target_format": "standard",
        "group": group,
        "path": name,
        "origin_kind": origin,
        "file_sha256": file["sha256"],
        "deck_sha256": "a" * 64,
    }
    digest = hashlib.sha256(f"{row['deck_sha256']}  {split}\n".encode()).hexdigest()
    index = {
        "game_id": "game",
        "git_sha": _HEAD,
        "path_base": "git_root",
        "split": split,
        "aggregate_sha256": digest,
        "decks": [row],
    }
    return {**_file(root, f"{split}.json", index), "count": 1, "aggregate_sha256": digest}


def _weights(root: Path, pack: dict, embeddings: dict) -> list[dict]:
    cfg = V4ModelConfig()
    config = _inference_config(cfg)
    digests = {
        "embedding_sha256": embeddings["sha256"],
        "card_ids_sha256": pack["ordered_card_ids_sha256"],
        "card_table_sha256": pack["card_table_sha256"],
    }
    metadata = {**digests, "model_config_json": json.dumps(config), "feat_abi_version": "feat4"}
    models = []
    for i in range(5):
        data = save({"weight": torch.tensor([i])}, metadata=metadata)
        models.append(
            {
                **_file(root, f"{i}.safetensors", data),
                **digests,
                "kind": "inference_safetensors",
                "role": "baseline_inference" if i == 0 else "league_anchor" if i < 4 else "evaluation_reference",
                "pinned": i < 4,
                "anchor_number": i + 1 if i < 4 else None,
                "feature_abi": "feat4",
                "feature_set": cfg.feature_set,
                "has_reranker": False,
                "model_config": json.loads(json.dumps(config)),
                "model_id": f"model{i}",
                "availability": ["local", "4090-2"],
            }
        )
    for key in ("resume", "latest"):
        raw = key.encode()
        models.append(
            {
                "path": f"{key}.pt",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "model_id": key,
                "availability": ["4090-2"],
                "kind": "full_checkpoint",
            }
        )
    return models


@pytest.fixture
def release(tmp_path, monkeypatch):
    """创建最小双端发行与桥替身，测试不需要 Git 工作树、真实权重或原生扩展"""
    root = tmp_path.resolve()
    for name in (
        "TCG_HOST",
        "TCG_DECKS_DIR",
        "TCG_PACK_PATH",
        "TCG_RIFTBOUND_V136_PACK",
        "TCG_B10_PACK_PATH",
        "TCG_EMB_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TCG_DATA_DIR", str(root))
    monkeypatch.setattr(assets, "REPO_ROOT", root)
    monkeypatch.setattr(check_env, "REPO_ROOT", root)
    monkeypatch.setattr(check_env.tcg_ai, "__file__", str(root / "tcg_ai/python/src/tcg_ai/__init__.py"))
    monkeypatch.setattr(check_env.platform, "node", lambda: "desktop")
    monkeypatch.setattr(
        check_env, "_git", lambda *args: {"--show-toplevel": str(root), "HEAD": _HEAD}.get(args[-1], "")
    )
    binary = root / f"bridge{EXTENSION_SUFFIXES[0]}"
    binary.write_bytes(b"native")
    monkeypatch.setenv("TCG_FEAT4_EXTENSION", str(binary))
    pool = SimpleNamespace(card_ids=_IDS, card_struct_features=lambda: torch.zeros(4, 64))
    ext = SimpleNamespace(
        BRIDGE_GIT_SHA=_HEAD,
        BRIDGE_CAPABILITIES=["fixture"],
        __file__=str(binary),
        Feat4EnvPool=lambda *args, **kwargs: pool,
    )
    monkeypatch.setattr(check_env, "load_bridge", lambda: ext)
    ordered = compute_card_ids_sha256(_IDS)
    pack = {
        **_file(root, "main.tcgpak", b"main"),
        "snapshot_id": "snapshot",
        "ordered_card_ids_sha256": ordered,
        "card_count": 2,
        "card_table_sha256": hashlib.sha256(torch.zeros(4, 66).numpy()).hexdigest(),
        "usage": "training_and_inference",
    }
    ood = {**pack, **_file(root, "ood.tcgpak", b"ood"), "usage": "holdout_evaluation_only"}
    matrix = _file(root, "matrix.safetensors", save({"embeddings": torch.zeros(2, 2)}))
    scope = {
        "game_id": "game",
        "snapshot_id": "snapshot",
        "ordered_card_ids_sha256": ordered,
        "pack_sha256": pack["sha256"],
    }
    model = {"dimensions": 2}
    index = {
        "scope": scope,
        "model": model,
        "matrix_sha256": matrix["sha256"],
        "rows": [
            {"card_id": card, "card_def_id": i, "vector_sha256": hashlib.sha256(bytes(8)).hexdigest()}
            for i, card in enumerate(_IDS)
        ],
    }
    embeddings = {
        **matrix,
        **scope,
        "model": model,
        "rows": 2,
        "dimensions": 2,
        "index": _file(root, "matrix.json", index),
    }
    release = {
        "schema_version": 1,
        "path_base": "TCG_DATA_DIR",
        "game_id": "game",
        "format_id": "standard",
        "snapshot_id": "snapshot",
        "git_sha": _HEAD,
        "hosts": {"4090-2": "worker"},
        "pack": pack,
        "evaluation_packs": [ood],
        "embeddings": embeddings,
        "decks": {
            "path_base": "git_root",
            "contract": "tcg.deck.v1",
            "train": _split(root, "train", "tournament", "tournament"),
            "holdout": _split(root, "holdout", "tournament-ood/city", "tournament_ood"),
        },
        "models": _weights(root, pack, embeddings),
        "inference_baseline": "model0",
        "league_anchors": [f"model{i}" for i in range(4)],
    }
    _file(root, "manifests/game/current.json", release)
    return root, release, ext


def test_check_env_local_and_server(release, monkeypatch, capsys):
    """本机按登记跳过远端断点，服务器必须两份完整断点均通过"""
    root, _, _ = release
    assert check_env.main(["--game", "game", "--require-caps", "fixture"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] and report["unavailable_locally"] == ["resume", "latest"]
    assert len(report["files"]) == 11
    assert report["embedding_rows"] == 2
    assert set(report["decks"]) == {"train", "holdout"}
    monkeypatch.setattr(check_env.platform, "node", lambda: "worker")
    report = check_env.check_environment("game", required_caps=["fixture"])
    assert report["host"] == "4090-2" and not report["ok"]
    assert all(any(key in error for error in report["errors"]) for key in ("resume.pt", "latest.pt"))
    for name in ("resume", "latest"):
        (root / f"{name}.pt").write_bytes(name.encode())
    report = check_env.check_environment("game", required_caps=["fixture"])
    assert report["ok"] and len(report["files"]) == 13
    monkeypatch.setattr(check_env.platform, "node", lambda: "unknown")
    assert check_env.check_environment("game", required_caps=["fixture"])["host"] == "4090-2"
    monkeypatch.setenv("TCG_HOST", "local")
    assert check_env.check_environment("game", required_caps=["fixture"])["host"] == "local"
    assert check_env.check_environment("game", required_caps=["fixture"], host="4090-2")["host"] == "4090-2"


def test_check_env_collects_independent_failures(release, capsys):
    """单次调用列出桥版本、能力、发行版本、路径、卡组和模型配置错误"""
    root, data, ext = release
    ext.BRIDGE_GIT_SHA = "2" * 40
    data["git_sha"] = "3" * 40
    data["pack"]["path"] = "../outside.tcgpak"
    data["models"][0]["embedding_sha256"] = "0" * 64
    data["league_anchors"].pop()
    (root / "ood.tcgpak").write_bytes(b"bad")
    (root / "1.safetensors").unlink()
    _file(root, "other.json", data)
    assert check_env.main(["--game", "game", "--manifest", str(root / "other.json"), "--require-caps", "missing"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert not report["ok"]
    errors = "\n".join(report["errors"])
    for item in (
        "BRIDGE_GIT_SHA",
        "missing",
        "发行版本",
        "路径越界",
        "ood.tcgpak",
        "holdout",
        "固定锚点",
        "embedding_sha256",
        "1.safetensors",
    ):
        assert item in errors


def test_check_env_rejects_reordered_rows_and_deck_drift(release):
    """重新生成索引摘要也不能掩盖行号错位、牌表漂移或额外牌表"""
    root, data, _ = release
    index = json.loads((root / "matrix.json").read_bytes())
    index["rows"].reverse()
    data["embeddings"]["index"] = _file(root, "matrix.json", index)
    _file(root, "manifests/game/current.json", data)
    base = root / "tcg_database/games/game/decks"
    (base / "tournament/one.json").write_bytes(b"invalid")
    (base / "tournament-ood/city/two.json").write_bytes(b"extra")
    report = check_env.check_environment("game", required_caps=["fixture"])
    errors = "\n".join(report["errors"])
    assert not report["ok"] and "card_def_id" in errors and "one.json" in errors and "two.json" in errors


def test_check_env_rejects_vector_drift_with_updated_matrix_digest(release):
    """文件摘要一致时仍逐行比对向量到卡牌的绑定"""
    root, data, _ = release
    index = json.loads((root / "matrix.json").read_bytes())
    index["rows"][1]["vector_sha256"] = "1" * 64
    data["embeddings"]["index"] = _file(root, "matrix.json", index)
    _file(root, "manifests/game/current.json", data)
    report = check_env.check_environment("game", required_caps=["fixture"])
    assert not report["ok"] and "第 1 行向量" in "\n".join(report["errors"])


def test_check_env_without_data_or_extension(release, monkeypatch):
    """未配置资产根、桥安装失败、工作树改动三项均生成明确诊断"""
    monkeypatch.delenv("TCG_DATA_DIR")
    monkeypatch.setattr(check_env, "load_bridge", lambda: __import__("_missing_bridge_for_test"))
    git = check_env._git
    monkeypatch.setattr(check_env, "_git", lambda *args: " M source" if args[0] == "status" else git(*args))
    report = check_env.check_environment()
    errors = "\n".join(report["errors"])
    assert not report["ok"] and "TCG_DATA_DIR" in errors and "_missing_bridge_for_test" in errors and "source" in errors
