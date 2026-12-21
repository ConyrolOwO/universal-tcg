"""验证脱敏片段与本地原生证据的匹配约束"""

from __future__ import annotations

import hashlib
import json

import pytest

from tcg_ai.games.riftbound.riftatlas.verify_segments import verify

from .test_verify_training_export import _sample

PACK_SHA256 = "a" * 64


def _export_fixture(segment: int = 0) -> tuple[dict, dict, dict]:
    decision, native = _sample()
    row = {**decision, "game": 0, "segment": segment}
    evidence = {
        "game": row["game"],
        "segment": row["segment"],
        "decision": row["decision"],
        "actor": native["ir_viewer"],
        "rawFrom": 17,
        "sourceRaw": 18,
        "checkpointRaw": 20,
        "irSha256": native["ir_sha256"],
        "wirePath": native["wire_path"],
    }
    recovery = {"status": "recovered", "branches": 2, "anchorRaw": 17}
    game = {
        "diagnostic": "kept only in the local manifest",
        "recovery": recovery if segment else None,
    }
    return row, evidence, game


def _encode(rows: list[dict], proofs: list[dict], game: dict) -> tuple[dict, bytes, list[bytes]]:
    lines = [(json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows]
    private = json.dumps(proofs, ensure_ascii=False).encode("utf-8")
    segments = {(row["game"], row["segment"]) for row in rows}
    return (
        {
            "schemaVersion": 1,
            "packSha256": PACK_SHA256,
            "games": [game],
            "export": {
                "path": "decisions.jsonl",
                "evidencePath": "evidence.json",
                "sha256": hashlib.sha256(b"".join(lines)).hexdigest(),
                "evidenceSha256": hashlib.sha256(private).hexdigest(),
                "decisionCount": len(rows),
                "segmentCount": len(segments),
            },
        },
        private,
        lines,
    )


@pytest.mark.parametrize("segment", [0, 1])
def test_accepts_matching_prefix_and_recovered_evidence(segment: int) -> None:
    """前缀和恢复片段均须有相符的脱敏输出及原生证明"""
    row, evidence, game = _export_fixture(segment)
    assert verify(*_encode([row], [evidence], game), pack_sha256=PACK_SHA256) == []


@pytest.mark.parametrize("site", ["one_branch", "unresolved", "straddles_anchor", "bool_branch"])
def test_requires_an_evidenced_rejoin_after_the_gap(site: str) -> None:
    """恢复片段需要真实恢复记录和至少两条分支"""
    row, evidence, game = _export_fixture(segment=1)
    if site == "one_branch":
        game["recovery"]["branches"] = 1
    elif site == "unresolved":
        game["recovery"]["status"] = "unresolved"
    elif site == "straddles_anchor":
        game["recovery"]["anchorRaw"] = 18
    else:
        game["recovery"]["branches"] = True
    assert any("recovered anchor" in err for err in verify(*_encode([row], [evidence], game)))


@pytest.mark.parametrize(
    "field, value",
    [("rawFrom", 18), ("sourceRaw", 21), ("checkpointRaw", 17), ("actor", True)],
)
def test_rejects_invalid_human_source_and_checkpoint_order(field: str, value: object) -> None:
    """玩家席位须有效，源帧须处于动作前状态与检查点之间"""
    row, evidence, game = _export_fixture()
    evidence[field] = value
    assert any("source/checkpoint ordering" in err for err in verify(*_encode([row], [evidence], game)))


@pytest.mark.parametrize("change", ["raw_id", "extra_field", "private_pool", "wire_scope", "seat", "ir_hash"])
def test_public_rows_are_safe_and_proven(change: str) -> None:
    """只通过双方匹配的序号、封闭牌表、动作路径及原生摘要"""
    row, evidence, game = _export_fixture()
    if change == "raw_id":
        row["game"] = "ZYSVS7BZCLLF"
    elif change == "extra_field":
        row["playerName"] = "private raw display name"
    elif change == "private_pool":
        row["ir"]["opp_pool"] = {"102": 1}
    elif change == "wire_scope":
        row["wirePath"][1][3] = 8
    elif change == "seat":
        evidence["actor"] = 0
    else:
        row["ir"]["global"]["turn"] = 14
    assert verify(*_encode([row], [evidence], game))


def test_byte_hashes_and_counts_are_verified() -> None:
    """重写文件、错误统计和重复决策都会被发现"""
    row, evidence, game = _export_fixture()
    manifest, private, lines = _encode([row], [evidence], game)
    assert any("private evidence SHA" in err for err in verify(manifest, private + b" ", lines))
    assert any("public JSONL SHA" in err for err in verify(manifest, private, [lines[0] + b" "]))
    manifest["export"]["segmentCount"] = 2
    assert any("declared segment count" in err for err in verify(manifest, private, lines))
    assert any("duplicate decision" in err for err in verify(*_encode([row, row], [evidence], game)))


def test_accepts_no_exported_decisions_when_counts_and_hashes_are_empty() -> None:
    """无合格决策时可提供对应的空验收文件"""
    assert verify(*_encode([], [], {})) == []


def test_pin_reports_to_the_requested_pack() -> None:
    """合法的不同摘要仍不能替代指定的卡包"""
    row, evidence, game = _export_fixture()
    assert any("requested pack" in err for err in verify(*_encode([row], [evidence], game), pack_sha256="f" * 64))
