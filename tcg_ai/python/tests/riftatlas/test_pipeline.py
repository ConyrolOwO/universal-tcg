"""核对真实复演片段及跨文件证据边界"""

import hashlib
import json

import pytest

from tcg_ai.games.riftbound.riftatlas import __main__ as pipeline
from tcg_ai.games.riftbound.riftatlas.paths import review_root


@pytest.mark.parametrize(
    "args",
    [
        ["--run", "../private"],
        ["--run", "test", "--games", "../frame"],
        ["--run", "test", "--games", "SBXJ8VUS8DXQ", "SBXJ8VUS8DXQ"],
    ],
)
def test_invalid_selection_stops_before_build(args: list[str]) -> None:
    """未知样本、重复编号及越界目录在构建之前被拒绝"""
    assert pipeline.main(args) == 1


def test_anchor_must_precede_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    """即使私有摘要匹配也不能跨越首次差异帧"""
    monkeypatch.setattr(pipeline.verify_audit, "_valid_wire_proof", lambda proof: True)
    row = {"actor": 0, "decision": 1, "rawFrom": 4, "checkpointRaw": 6, "irSha256": "a" * 64, "wirePath": []}
    proof = {"ir_viewer": 0, "request_actor": 0, "ir_sha256": row["irSha256"], "wire_path": []}
    witness = {"proof": proof, "error": None, "decision": 1, "raw_from": 4, "checkpoint_raw": 6}
    game = {"firstMainRaw": 4, "firstGapRaw": 7}
    assert pipeline._prefix_matches(row, witness, game)
    assert not pipeline._prefix_matches(row, witness, game | {"firstGapRaw": 6})
    assert not pipeline._prefix_matches(row | {"actor": 1}, witness, game)
    assert not pipeline._prefix_matches(row | {"irSha256": "b" * 64}, witness, game)


def test_real_replay_segments_if_present() -> None:
    """存在本地完整证据时，逐行复核实包、原生决策与脱敏投影"""
    root = review_root()
    if not (root / "segments/manifest.json").is_file():
        pytest.skip("无本地片段证据")
    report = json.loads((root / "audit_report.json").read_bytes())
    digest = report["pack"]["fileSha256"]
    release = pipeline.load_release()
    packs = [release["pack"], *release["evaluation_packs"]]
    (entry,) = (p for p in packs if p["sha256"] == digest)
    pack = pipeline.contained(pipeline.data_root(), entry["path"])
    assert hashlib.sha256(pack.read_bytes()).hexdigest() == digest
    result = pipeline._verify(root, [], pack, report["kernelBaseline"], digest)
    assert result["verified_decisions"] >= result["verified_segments"] > 0
    if not result["whole_matches_eligible"]:
        assert report["trainingExport"] is None
