"""验证脱敏世界、原生动作证据与导出范围的一致性"""

from __future__ import annotations

import hashlib
import json

import pytest

from tcg_ai.games.riftbound.riftatlas import verify_training_export as training


def _digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sample() -> tuple[dict, dict]:
    tokens = [
        {
            "header": {
                "kind": kind,
                "role": "Container",
                "topology": "UnorderedSet",
                "local_position": 0,
                "definition": None,
            },
            "entity": {
                **dict.fromkeys(training.IR_FIELDS["entity"], 0),
                "cost_modifiers": [],
            },
            "event": None,
        }
        for kind in ["GameState", "Player", "Player"]
    ]
    ir = {
        "abi": "feat4",
        "viewer": 1,
        "request": 9,
        "global": dict.fromkeys(training.IR_FIELDS["global"], 0),
        "players": [dict.fromkeys(training.IR_FIELDS["player"], 0) for _ in range(2)],
        "tokens": tokens,
        "relations": {"stride": 3, "bits": [0] * 9},
        "ordered_targets": [],
        "decklist_visibility": "UnknownToViewer",
        "opp_pool": {},
        "own_pool": None,
        "syn_bitmask_u16": None,
        "syn_entity_scalars": None,
        "known_deck_positions": [[True, 0, 100]],
        "revealed_faces": [],
        "untrimmed_len": 3,
    }
    wire_path = [[0, 21, 0, 0], [1, 2, 1, 9], [0, 0, 0, 0]]
    return {"game": 4, "decision": 3, "ir": ir, "wirePath": wire_path}, {
        "ir_viewer": 1,
        "ir_request": 9,
        "ir_tokens": 3,
        "ir_sha256": _digest(ir),
        "wire_path": wire_path,
    }


def _encode(row: dict) -> tuple[bytes, dict]:
    data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    return data, {
        "path": "feat4-export.jsonl",
        "sha256": hashlib.sha256(data).hexdigest(),
        "gameCount": 1,
        "decisionCount": 1,
    }


def test_export_reproduces_the_native_decision() -> None:
    """完全匹配的脱敏世界和动作通过校验"""
    row, proof = _sample()
    data, manifest = _encode(row)
    assert training.validate_manifest(manifest, {4: 1}) == []
    assert training.validate_rows([data], manifest, {(4, 3): proof}) == []


@pytest.mark.parametrize("change", ["raw_id", "unexpected_key", "open_deck", "nested_name", "wrong_wire"])
def test_private_or_modified_export_is_rejected(change: str) -> None:
    """禁止识别原始身份、开放牌表和不匹配的原生选票"""
    row, proof = _sample()
    if change == "raw_id":
        row["game"] = "ZYSVS7BZCLLF"
    elif change == "unexpected_key":
        row["rawFrame"] = 14
    elif change == "open_deck":
        row["ir"]["opp_pool"] = {"110": 2}
    elif change == "nested_name":
        row["ir"]["tokens"][2]["header"]["name"] = "original player name"
    else:
        row["wirePath"] = [[0, 21, 0, 0], [1, 1, 1, 9], [0, 0, 0, 0]]
    data, manifest = _encode(row)
    assert training.validate_rows([data], manifest, {(4, 3): proof})


def test_ir_value_must_match_the_native_hash() -> None:
    """合法结构下重写一个属性仍会触发原生摘要错误"""
    row, proof = _sample()
    row["ir"]["global"]["turn"] = 43
    data, manifest = _encode(row)
    errors = training.validate_rows([data], manifest, {(4, 3): proof})
    assert any("native proof SHA-256" in error for error in errors)


def test_duplicate_and_omitted_decisions_fail_reconciliation() -> None:
    """导出清单覆盖每个已证明决策一次"""
    row, proof = _sample()
    data, manifest = _encode(row)
    assert any("duplicate decision" in e for e in training.validate_rows([data, data], manifest, {(4, 3): proof}))
    assert any("does not cover exactly" in e for e in training.validate_rows([], manifest, {(4, 3): proof}))


def test_export_manifest_is_optional_only_without_eligible_games() -> None:
    """没有可训练局时可省略清单，合格局需要声明"""
    assert training.validate_manifest(None, {}) == []
    assert training.validate_manifest(None, {0: 1})
    _, manifest = _encode(_sample()[0])
    assert training.validate_manifest(manifest, {})


@pytest.mark.parametrize("key", ["own_pool", "syn_bitmask_u16", "syn_entity_scalars"])
def test_non_null_auxiliary_features_are_rejected(key: str) -> None:
    """即使摘要被一起替换，也拒绝携带附加特征的回放"""
    row, proof = _sample()
    row["ir"][key] = []
    assert not training._valid_ir(row["ir"], proof)
    del row["ir"][key]
    assert not training._valid_ir(row["ir"], proof)
