"""用合成报告验证 Track A 验收与人工裁决约束"""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import pytest

from tcg_ai.games.riftbound.riftatlas import verify_audit
from tcg_ai.games.riftbound.riftatlas.apply_manual_review import apply_review

GAME = "ZYSVS7BZCLLF"


def _valid_report() -> dict:
    return {
        "schemaVersion": verify_audit.SCHEMA_VERSION,
        "track": "A",
        "pack": {"path": "catalog.tcgpak"},
        "games": [GAME],
        "summary": {
            "gameCount": 1,
            "setupAligned": 1,
            "feat4Proven": 1,
            "driverClassifications": {"CONVERTER_GAP": 1},
            "totalDecisions": 2,
            "totalCheckpointsPassed": 1,
            "totalReplaySteps": 3,
        },
        "results": [
            {
                "game": GAME,
                "replay": {
                    "canSwitchPerspective": True,
                    "frameCount": 8,
                    "effectiveSteps": 4,
                    "rewinds": 1,
                    "rewindDetails": [
                        {
                            "raw": 6,
                            "target": 3,
                            "discardedSteps": 2,
                            "discardedFrames": 2,
                        }
                    ],
                    "unresolvedRewinds": [],
                },
                "intents": {
                    "coveredSteps": 4,
                    "foldedSteps": 4,
                    "rewinds": 1,
                    "unresolvedRewinds": 0,
                },
                "setupAlignment": {
                    "ok": True,
                    "firstMain": {"ok": True, "stateDiffs": []},
                },
                "feat4": {
                    "ok": True,
                    "openingProofs": 2,
                    "alignedDriverDecisions": 1,
                    "driverProofs": 1,
                    "driverProofFailures": 0,
                },
                "driver": {
                    "ok": False,
                    "classification": "CONVERTER_GAP",
                    "decisions": 2,
                    "submittedDecisions": 1,
                    "checkpointsPassed": 1,
                    "macroCheckpoints": {"total": 2, "compared": 1, "passed": 1},
                    "alignedSteps": 1,
                    "totalReplaySteps": 3,
                    "divergence": {
                        "state_diffs": [],
                        "replay_window": [],
                        "candidates": [],
                        "reason": "no mapping",
                    },
                },
            },
        ],
    }


def _rule_review(report: dict) -> dict:
    return {
        GAME: {
            "classification": "SUSPECTED_KERNEL_DIFF",
            "sliceSha256": verify_audit.divergence_fingerprint(report["pack"], report["results"][0]),
            "ruleSources": ["https://example.com/rules#section"],
            "evidence": ["this test only exercises evidence binding"],
        }
    }


def _validate(report: object) -> list[str]:
    return verify_audit.validate(report, require_full_cohort=False)


def test_valid_debug_report() -> None:
    """显式的调试子集可通过校验"""
    assert _validate(_valid_report()) == []


def test_full_cohort_required_by_default() -> None:
    """正式审计必须包含指定的 25 局"""
    assert any("expected match" in error for error in verify_audit.validate(_valid_report()))


def test_results_must_match_game_list_even_when_counts_agree() -> None:
    """局数一致时仍拒绝重复条目"""
    report = _valid_report()
    report["games"].append("6UPF9XYBPZ8A")
    report["results"].append(report["results"][0])
    assert any("listed games" in error for error in _validate(report))


def test_legacy_report_requires_regeneration() -> None:
    """旧版抽样资料不能通过新版证据核验"""
    report = _valid_report()
    report["schemaVersion"] = 1
    assert any("schemaVersion" in error for error in _validate(report))


def test_pack_and_summary_are_required() -> None:
    """缺失身份或统计段落时应返回明确错误"""
    report = _valid_report()
    del report["summary"]
    del report["pack"]
    errors = _validate(report)
    assert any("summary" in error for error in errors)
    assert any("pack" in error for error in errors)


def test_malformed_report_is_rejected_without_exception() -> None:
    """非对象及非法嵌套类型均返回可读错误"""
    assert _validate([])
    report = _valid_report()
    report["results"][0]["driver"] = []
    assert any("driver" in error for error in _validate(report))


def test_rewind_totals_are_reconciled() -> None:
    """被撤销与保留步数必须能还原原始帧数"""
    report = _valid_report()
    report["results"][0]["replay"]["rewindDetails"][0]["discardedSteps"] = 1
    assert any("folded actions" in error for error in _validate(report))


def test_counter_mismatch_is_detected_even_for_valid_classifications() -> None:
    """汇总计数由本次逐局结果推导"""
    report = _valid_report()
    report["summary"]["totalDecisions"] = 3
    assert any("totalDecisions" in error for error in _validate(report))


def test_mismatched_prefix_cannot_be_exported_as_training() -> None:
    """未对齐前缀不能标记成可用训练样本"""
    report = _valid_report()
    report["results"][0]["trainingEligible"] = True
    assert any("training sample" in error for error in _validate(report))


def test_clean_verdict_requires_verified_terminal() -> None:
    """即使帧数用尽也需要匹配的终局证据"""
    report = _valid_report()
    report["summary"]["driverClassifications"] = {"CLEAN_FULL": 1}
    driver = report["results"][0]["driver"]
    driver.update(classification="CLEAN_FULL", alignedSteps=3, ok=True, divergence=None)
    assert any("verified terminal" in error for error in _validate(report))


def test_smoke_paths_do_not_replace_missing_driver_proofs() -> None:
    """额外抽样无法代替与回放前缀关联的证明"""
    report = _valid_report()
    report["results"][0]["feat4"].update(mainProofs=4, alignedDriverDecisions=2)
    assert any("do not reconcile" in error for error in _validate(report))


def test_default_review_does_not_impute_previous_manual_verdict() -> None:
    """已知对局重新运行后不会继承旧的规则归因"""
    report = _valid_report()
    result = apply_review(report, {}, require_full_cohort=False)
    assert result["results"][0]["manualReview"]["classification"] == "CONVERTER_GAP"
    assert "manualReview" not in report["results"][0]


@pytest.mark.parametrize("change", ["reason", "pack"])
def test_rule_verdict_rejects_stale_fingerprints(change: str) -> None:
    """分歧切片或卡包身份变化会使人工裁决过期"""
    report = _valid_report()
    adjudications = _rule_review(report)
    result = apply_review(report, adjudications, require_full_cohort=False)
    assert _validate(result) == []
    if change == "reason":
        report["results"][0]["driver"]["divergence"]["reason"] = "different slice"
    else:
        report["pack"]["path"] = "new.tcgpak"
    with pytest.raises(ValueError, match="stale"):
        apply_review(report, adjudications, require_full_cohort=False)


def test_real_audit_report_if_present() -> None:
    """当前版完整验收报告生成后也须通过校验"""
    path = verify_audit.DEFAULT_REPORT
    if not path.is_file():
        pytest.skip("尚未生成完整审计报告")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("schemaVersion") != verify_audit.SCHEMA_VERSION:
        pytest.skip("等待新证据格式的审计报告")
    previous_pack = "c7ba4034257a6f42ecf0bf4cc3b5f90229893249d7ed3ca6a241728537ab8f03"
    historical = report.get("pack", {}).get("contentSha256") == previous_pack and len(report.get("games", [])) == 11
    assert verify_audit.validate(report, require_full_cohort=not historical) == []


def _wire_proof() -> dict:
    return {
        "roundtrip_bijection": True,
        "path_legal": True,
        "ir_validated": True,
        "ir_viewer": 1,
        "request_actor": 1,
        "ir_request": 9,
        "ir_tokens": 20,
        "ir_serialized_bytes": 20000,
        "chosen_path": ["SelectTarget", "Ptr(viewer=1,request=9,index=5)", "Stop"],
        "wire_path": [[0, 21, 0, 0], [1, 5, 1, 9], [0, 0, 0, 0]],
    }


def test_wire_proof_is_bound_to_actor_request_and_stop() -> None:
    """动作路径始终属于同一选票且只在末尾包含 STOP"""
    proof = _wire_proof()
    assert verify_audit._valid_wire_proof(proof)
    proof["wire_path"][1][3] = 8
    assert not verify_audit._valid_wire_proof(proof)
    proof["wire_path"][1][3] = 9
    proof["wire_path"][0] = []
    assert not verify_audit._valid_wire_proof(proof)


def test_expected_ids_are_required_even_for_25_entries() -> None:
    """25 条结果须逐局对应指定的候选包覆盖名单"""
    report = _valid_report()
    games = sorted(verify_audit.TRACK_A_GAMES)
    assert len(games) == 25
    entry = report["results"][0]
    report["results"] = [{**entry, "game": game} for game in games]
    report["games"] = games
    report["summary"] = {
        key: value * 25 if type(value) is int else {"CONVERTER_GAP": 25} for key, value in report["summary"].items()
    }
    assert verify_audit.validate(report) == []
    report["games"][-1] = "UNLISTEDGAME"
    report["results"][-1]["game"] = "UNLISTEDGAME"
    assert any("expected match" in error for error in verify_audit.validate(report))


def test_training_eligible_game_needs_a_manifest_and_every_submitted_decision() -> None:
    """干净终局仍须有导出声明和每个实际提交动作的证明"""
    report = _valid_report()
    entry = report["results"][0]
    entry["trainingEligible"] = True
    entry["driver"].update(
        ok=True,
        classification="CLEAN_FULL",
        alignedSteps=3,
        divergence=None,
        macroCheckpoints={"total": 2, "compared": 2, "passed": 2},
        terminal={
            "verified": True,
            "finalSnapshotMatched": True,
            "replayWinner": 0,
            "kernelWinner": 0,
            "expectedScore": [8, 3],
            "observedScore": [8, 3],
        },
    )
    report["summary"]["driverClassifications"] = {"CLEAN_FULL": 1}
    assert any("need a trainingExport" in error for error in _validate(report))
    report["trainingExport"] = {
        "path": "feat4-export.jsonl",
        "sha256": "a" * 64,
        "gameCount": 1,
        "decisionCount": 1,
    }
    assert _validate(report) == []
    entry["driver"]["submittedDecisions"] = 2
    assert any("proof for all submissions" in error for error in _validate(report))


def _audit_files(root: Path) -> tuple[dict, Path]:
    """构造独立的 TCGPAK v2 摘要和同一局的三份原生侧证。"""
    header = bytearray(256)
    body = b"synthetic"
    struct.pack_into("<8sHHHHQHH", header, 0, b"TCGPAK\0\0", 2, 256, 1, 1, len(body), 9, 4)
    header[64:73] = b"riftbound"
    header[128:132] = b"test"
    content = hashlib.sha256(header[:32] + header[64:] + body)
    header[32:64] = content.digest()
    pack = root / "actual.tcgpak"
    pack.write_bytes(header + body)
    digest = hashlib.sha256(header + body).hexdigest()
    report = _valid_report()
    report["pack"].update(fileSha256=digest, contentSha256=content.hexdigest())
    report["kernelBaseline"] = "a" * 40
    entry = report["results"][0]
    anchors = [{"decision": 0, "checkpoint_raw": 1, "proof": _wire_proof()}]
    artifacts = {
        "setupAlignment": {**entry["setupAlignment"], "packSha256": digest},
        "driver": {
            "ok": False,
            "classification": "CONVERTER_GAP",
            "decisions": 2,
            "submitted_decisions": 1,
            "checkpoints_passed": 1,
            "total_replay_steps": 3,
            "aligned_steps": 1,
            "divergence": entry["driver"]["divergence"],
            "feat4_proofs": anchors,
        },
        "feat4": {**entry["feat4"], "opening": [_wire_proof(), _wire_proof()], "driver": anchors},
    }
    for stage, artifact in artifacts.items():
        path = root / f"{stage}.json"
        entry[stage]["report"] = path.name
        path.write_text(json.dumps({"game": GAME, **artifact}), encoding="utf-8")
    return report, pack


@pytest.mark.parametrize("key", ["fileSha256", "contentSha256", "kernelBaseline"])
def test_report_is_bound_to_the_selected_pack_and_kernel(tmp_path: Path, key: str) -> None:
    """基线与两种卡包摘要均须与调用方指定的输入完全相符。"""
    report, pack = _audit_files(tmp_path)
    rev = report["kernelBaseline"]
    assert verify_audit.validate(report, require_full_cohort=False, pack=pack, kernel_rev=rev) == []
    section = report if key == "kernelBaseline" else report["pack"]
    for replacement in (None, "b" * len(section[key])):
        section[key] = replacement
        errors = verify_audit.validate(report, require_full_cohort=False, pack=pack, kernel_rev=rev)
        assert any(key in error for error in errors)


def test_forged_content_or_invalid_pack_cannot_pass_with_matching_file_digest(tmp_path: Path) -> None:
    """报告照抄损坏文件的整包摘要和包头摘要也无法通过。"""
    report, pack = _audit_files(tmp_path)
    raw = pack.read_bytes()
    for damaged in (raw[:-1] + b"!", raw[:64], b"OTHER!" + raw[6:]):
        pack.write_bytes(damaged)
        report["pack"]["fileSha256"] = hashlib.sha256(damaged).hexdigest()
        assert verify_audit.validate(report, require_full_cohort=False, pack=pack)
    assert verify_audit.validate(report, require_full_cohort=False, pack=tmp_path / "missing.tcgpak")


def test_cli_checks_pack_kernel_and_setup_artifact(tmp_path: Path) -> None:
    """显式指定基线和实包时自动回读逐局开局证据。"""
    report, pack = _audit_files(tmp_path)
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    args = [str(path), "--allow-subset", "--pack", str(pack), "--kernel-rev", report["kernelBaseline"]]
    assert verify_audit.main(args) == 0
    assert verify_audit.main([*args[:-1], "b" * 40]) == 1
    setup_path = tmp_path / "setupAlignment.json"
    setup = json.loads(setup_path.read_bytes())
    setup["packSha256"] = report["pack"]["contentSha256"]
    setup_path.write_text(json.dumps(setup), encoding="utf-8")
    assert verify_audit.main(args) == 1


@pytest.mark.parametrize("stage", ["setupAlignment", "driver", "feat4"])
def test_stage_error_cannot_hide_results_or_missing_training_evidence(tmp_path: Path, stage: str) -> None:
    """错误字段不能豁免已有结果的侧证或任何可训练对局的侧证。"""
    report, _ = _audit_files(tmp_path)
    entry = report["results"][0]
    del entry[stage]["report"]
    entry[stage]["error"] = "missing"
    assert any("error cannot" in error for error in _validate(report))
    assert any("report path is missing" in error for error in verify_audit.validate_artifacts(report, tmp_path))
    entry[stage] = {"error": "missing"} if stage == "driver" else {"ok": False, "error": "missing"}
    entry["trainingEligible"] = True
    assert any("report path is missing" in error for error in verify_audit.validate_artifacts(report, tmp_path))


def test_failed_setup_without_artifact_is_allowed_for_ineligible_game(tmp_path: Path) -> None:
    """原生程序真实失败的非训练对局允许仅记录错误。"""
    report, _ = _audit_files(tmp_path)
    report["results"][0]["setupAlignment"] = {"ok": False, "error": "failed"}
    report["summary"]["setupAligned"] = 0
    assert _validate(report) == []
    assert verify_audit.validate_artifacts(report, tmp_path) == []
