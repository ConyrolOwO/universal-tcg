"""验证 RiftAtlas 验收报告的证据、口径和统计"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter
from pathlib import Path

from tcg_ai.games.riftbound.riftatlas import verify_training_export
from tcg_ai.games.riftbound.riftatlas.paths import review_root

TRACK_A_GAMES = frozenset(
    [
        "ZYSVS7BZCLLF",
        "6UPF9XYBPZ8A",
        "NCW6TX364YGN",
        "TNBJR78FZ8S2",
        "U49RLSSQKZPQ",
        "DVC3DDLTPV4V",
        "QL8T5JBZM5HM",
        "TT8HG3HWEFKX",
        "GHMVRSG5L4CJ",
        "QJS5PFB2XUJ3",
        "SBXJ8VUS8DXQ",
        "6BGB8ZYFRYRU",
        "6TSTR47DD2T7",
        "7Y4VDR5QKZ2F",
        "923KZZ4TXFHP",
        "9CC7NKFC9JSX",
        "CD6YT6YFFZXP",
        "CHAGVBKT37QL",
        "F77XMT7387YU",
        "G3S4KNNZUU9N",
        "G7MZ6VLMCVE2",
        "MXXT6XPGASPL",
        "QL3N7YM52EV4",
        "SHMA6JS6PJUN",
        "U6X6CNN8WD45",
    ]
)
CLEAN = frozenset({"CLEAN_FULL", "CLEAN_CONCEDED"})
REVIEWABLE = frozenset({"HUMAN_OR_SIM_ERROR", "SUSPECTED_KERNEL_DIFF"})
FINAL_CLASSES = CLEAN | REVIEWABLE | {"CONVERTER_GAP"}
DIVERGED = REVIEWABLE | {"CONVERTER_GAP", "KERNEL_FINISHED_EARLY"}
RAW_CLASSES = (
    CLEAN
    | DIVERGED
    | {
        "CLEAN_CONCEDED_PARTIAL",
        "DRIVER_BUDGET_EXHAUSTED",
        "DRIVER_ERROR",
    }
)
SCHEMA_VERSION = 2

DEFAULT_REPORT = review_root() / "audit_report.json"


def divergence_fingerprint(pack: dict, entry: dict) -> str:
    """求指定卡包、对局与完整分歧切片的证据指纹

    Args:
        pack: 报告中的卡包身份。
        entry: 对局记录，包含待复核的驱动分歧。

    Returns:
        采用确定排序 JSON 序列化的 SHA-256。
    """
    material = {
        "pack": pack,
        "game": entry["game"],
        "divergence": entry["driver"]["divergence"],
    }
    encoded = json.dumps(material, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _counter(record: dict, key: str, label: str, errors: list[str]) -> int:
    value = record.get(key)
    if type(value) is not int or value < 0:
        errors.append(f"{label}.{key} must be a non-negative integer")
        return 0
    return value


def _section(entry: dict, key: str, label: str, errors: list[str]) -> dict:
    value = entry.get(key)
    if not isinstance(value, dict):
        errors.append(f"{label}.{key} must be an object")
        return {}
    return value


def _compare_count(summary: dict, key: str, actual: int, errors: list[str], *, label: str = "summary") -> None:
    value = summary.get(key)
    if type(value) is not int or value != actual:
        errors.append(f"{label}.{key} is {value!r}, computed {actual}")


def _validate_replay(entry: dict, label: str, errors: list[str]) -> int:
    replay = _section(entry, "replay", label, errors)
    intents = _section(entry, "intents", label, errors)
    if replay.get("canSwitchPerspective") is not True:
        errors.append(f"{label}: full-information flag missing")
    original = _counter(replay, "frameCount", label, errors)
    effective = _counter(replay, "effectiveSteps", label, errors)
    rewinds = _counter(replay, "rewinds", label, errors)
    unresolved = replay.get("unresolvedRewinds")
    details = replay.get("rewindDetails")
    if not isinstance(unresolved, list) or not isinstance(details, list):
        errors.append(f"{label}: absent rewind evidence")
        return effective
    if len(details) != rewinds:
        errors.append(f"{label}: rewind count does not match details")
    discarded = 0
    for detail in details:
        if not isinstance(detail, dict):
            errors.append(f"{label}: invalid rewind detail")
            continue
        raw = _counter(detail, "raw", label, errors)
        target = _counter(detail, "target", label, errors)
        if not target < raw < original:
            errors.append(f"{label}: rewind must point to an earlier frame")
        discarded += _counter(detail, "discardedSteps", label, errors)
        _counter(detail, "discardedFrames", label, errors)
    if not unresolved and original != 1 + effective + rewinds + discarded:
        errors.append(f"{label}: frame count does not reconcile with folded actions")
    for name in ("coveredSteps", "foldedSteps"):
        _compare_count(intents, name, effective, errors, label=f"{label}.intents")
    _compare_count(intents, "rewinds", rewinds, errors, label=f"{label}.intents")
    _compare_count(intents, "unresolvedRewinds", len(unresolved), errors, label=f"{label}.intents")
    return effective


def _valid_terminal(driver: dict) -> bool:
    terminal = driver.get("terminal")
    if not isinstance(terminal, dict):
        return False
    winner = terminal.get("replayWinner")
    kernel_winner = terminal.get("kernelWinner")
    expected = terminal.get("expectedScore")
    observed = terminal.get("observedScore")
    if (
        terminal.get("verified") is not True
        or terminal.get("finalSnapshotMatched") is not True
        or type(winner) is not int
        or winner not in (0, 1)
        or not isinstance(expected, list)
        or len(expected) != 2
        or any(type(score) is not int or score < 0 for score in expected)
        or not isinstance(observed, list)
        or any(type(score) is not int for score in observed)
        or expected != observed
    ):
        return False
    if driver["classification"] == "CLEAN_FULL":
        return type(kernel_winner) is int and kernel_winner == winner and expected[winner] >= 8
    return kernel_winner is None or (type(kernel_winner) is int and kernel_winner == winner)


def _validate_driver(entry: dict, label: str, folded: int, errors: list[str]) -> tuple[str, int, int, int, int]:
    driver = _section(entry, "driver", label, errors)
    if isinstance(driver.get("error"), str) and not driver.get("classification"):
        return "DRIVER_ERROR", 0, 0, 0, 0
    classification = driver.get("classification")
    if not isinstance(classification, str) or classification not in RAW_CLASSES:
        errors.append(f"{label}: unknown driver classification {classification!r}")
        return "DRIVER_ERROR", 0, 0, 0, 0
    decisions = _counter(driver, "decisions", label, errors)
    submitted = _counter(driver, "submittedDecisions", label, errors)
    checkpoints = _counter(driver, "checkpointsPassed", label, errors)
    total = _counter(driver, "totalReplaySteps", label, errors)
    aligned = _counter(driver, "alignedSteps", label, errors)
    macro = _section(driver, "macroCheckpoints", label, errors)
    macro_total = _counter(macro, "total", label, errors)
    macro_passed = _counter(macro, "passed", label, errors)
    macro_compared = _counter(macro, "compared", label, errors)
    if not aligned <= total <= folded or submitted > decisions:
        errors.append(f"{label}: driver coverage exceeds replay steps or decision count")
    if not macro_passed <= macro_compared <= macro_total:
        errors.append(f"{label}: macro checkpoints do not reconcile")
    divergence = driver.get("divergence")
    if classification in CLEAN:
        replay = entry.get("replay")
        if (
            driver.get("ok") is not True
            or divergence is not None
            or not _valid_terminal(driver)
            or total == 0
            or aligned != total
            or macro_passed != macro_total
            or not isinstance(replay, dict)
            or replay.get("unresolvedRewinds") != []
        ):
            errors.append(f"{label}: clean verdict requires full exact alignment and verified terminal evidence")
    elif classification in DIVERGED and not isinstance(divergence, dict):
        errors.append(f"{label}: divergence classification without a slice")
    if isinstance(divergence, dict):
        for key in ("state_diffs", "replay_window", "candidates"):
            if not isinstance(divergence.get(key), list):
                errors.append(f"{label}: divergence slice missing {key}")
        if not isinstance(divergence.get("reason"), str) or not divergence["reason"].strip():
            errors.append(f"{label}: divergence slice missing reason")
    return classification, decisions, submitted, checkpoints, total


def _validate_proof(entry: dict, label: str, decisions: int, errors: list[str]) -> bool:
    proof = _section(entry, "feat4", label, errors)
    if isinstance(proof.get("error"), str) and proof.get("ok") is False:
        return False
    opening = _counter(proof, "openingProofs", label, errors)
    driver = _counter(proof, "driverProofs", label, errors)
    failures = _counter(proof, "driverProofFailures", label, errors)
    aligned = _counter(proof, "alignedDriverDecisions", label, errors)
    if opening > 2 or driver + failures != aligned or aligned > decisions:
        errors.append(f"{label}: feat4 proofs do not reconcile with aligned driver decisions")
    ok = proof.get("ok") is True
    if ok and (opening != 2 or failures):
        errors.append(f"{label}: feat4 success lacks the opening proofs or contains driver proof failures")
    return ok


def _validate_review(entry: dict, pack: dict, label: str, raw: str, errors: list[str]) -> str:
    review = _section(entry, "manualReview", label, errors)
    final = review.get("classification")
    if not isinstance(final, str) or final not in FINAL_CLASSES:
        errors.append(f"{label}: unknown manual classification {final!r}")
        return "CONVERTER_GAP"
    if (final in CLEAN or raw in CLEAN) and final != raw:
        errors.append(f"{label}: review cannot alter a clean verdict")
    if final in REVIEWABLE:
        driver = entry.get("driver")
        if not isinstance(driver, dict) or not isinstance(driver.get("divergence"), dict):
            errors.append(f"{label}: rule adjudication lacks a divergence slice")
        elif review.get("sliceSha256") != divergence_fingerprint(pack, entry):
            errors.append(f"{label}: manual adjudication is stale for this slice or pack")
        for field in ("ruleSources", "evidence"):
            values = review.get(field)
            if (
                not isinstance(values, list)
                or not values
                or any(not isinstance(v, str) or not v.strip() for v in values)
            ):
                errors.append(f"{label}: rule adjudication lacks {field}")
    return final


def _validate_pack(identity: dict, path: Path, errors: list[str]) -> None:
    """按 tcg-pack 的 TCGPAK v2 布局核对实包，不信任报告内的路径或摘要。"""
    try:
        raw = path.read_bytes()
    except OSError as error:
        errors.append(f"cannot read requested pack: {error}")
        return
    if len(raw) <= 256 or raw[:8] != b"TCGPAK\0\0":
        errors.append("requested pack lacks a TCGPAK header or body")
        return
    version, size, ir, dialect, body, game, snapshot = struct.unpack_from("<HHHHQHH", raw, 8)
    if (
        (version, size) != (2, 256)
        or not ir
        or not dialect
        or not 0 < body == len(raw) - size <= 0x7FFF_FFFF
        or any(raw[28:32])
        or game != len(b"riftbound")
        or raw[64:128] != b"riftbound".ljust(64, b"\0")
        or not 0 < snapshot <= 128
        or any(raw[128 + snapshot : size])
    ):
        errors.append("requested pack has an invalid Riftbound TCGPAK v2 header")
        return
    # content_digest 跳过摘要槽本身，整包摘要则覆盖该槽。
    content = hashlib.sha256(raw[:32])
    content.update(memoryview(raw)[64:])
    if raw[32:64] != content.digest():
        errors.append("requested pack has an invalid content checksum")
    if identity.get("fileSha256") != hashlib.sha256(raw).hexdigest():
        errors.append("pack.fileSha256 does not match the requested pack")
    if identity.get("contentSha256") != content.hexdigest():
        errors.append("pack.contentSha256 does not match the requested pack")


def _failed_stage(stage: str, section: dict) -> bool:
    """仅原生程序未产出证据时的错误记录可省略报告。"""
    reason = section.get("error")
    if not isinstance(reason, str) or not reason.strip():
        return False
    if stage == "driver":
        return section.keys() == {"error"}
    return section.keys() == {"ok", "error"} and section["ok"] is False


def validate(
    report: object,
    *,
    require_full_cohort: bool = True,
    pack: Path | None = None,
    kernel_rev: str | None = None,
) -> list[str]:
    """逐局核对验收报告，返回全部发现的问题

    Args:
        report: 解码后的报告对象。
        require_full_cohort: 是否要求完整的 25 局 Track A 样本。
        pack: 独立指定的实包路径，用于重算文件与内容摘要。
        kernel_rev: 独立指定的预期内核基线。

    Returns:
        验收问题清单，空清单表示报告通过验证。
    """
    if not isinstance(report, dict):
        return ["report must be an object"]
    errors: list[str] = []
    if type(report.get("schemaVersion")) is not int or report["schemaVersion"] != SCHEMA_VERSION:
        errors.append(f"schemaVersion must be {SCHEMA_VERSION}")
    if report.get("track") != "A":
        errors.append("track must be 'A'")
    games = report.get("games")
    if not isinstance(games, list) or not games or any(not isinstance(game, str) or not game for game in games):
        return [*errors, "games must be a non-empty list of IDs"]
    if len(set(games)) != len(games) or (require_full_cohort and set(games) != TRACK_A_GAMES):
        errors.append("games must contain each expected match exactly once")
    results = report.get("results")
    if not isinstance(results, list) or any(not isinstance(entry, dict) for entry in results):
        return [*errors, "results must be a list of objects"]
    if [entry.get("game") for entry in results] != games:
        errors.append("results must match the listed games in order without duplicates")
    summary = _section(report, "summary", "report", errors)
    identity = _section(report, "pack", "report", errors)
    if pack is not None:
        _validate_pack(identity, pack, errors)
    if kernel_rev is not None and (not kernel_rev.strip() or report.get("kernelBaseline") != kernel_rev):
        errors.append("kernelBaseline does not match the requested kernel revision")
    reviewed = "review" in report
    raw_counts: Counter[str] = Counter()
    final_counts: Counter[str] = Counter()
    totals = Counter(
        gameCount=len(results),
        setupAligned=0,
        feat4Proven=0,
        totalDecisions=0,
        totalCheckpointsPassed=0,
        totalReplaySteps=0,
    )
    eligible: dict[int, int] = {}
    for ordinal, entry in enumerate(results):
        label = str(entry.get("game"))
        for stage in ("setupAlignment", "driver", "feat4"):
            section = entry.get(stage)
            if isinstance(section, dict) and "error" in section and not _failed_stage(stage, section):
                errors.append(f"{label}.{stage}: error cannot be combined with stage results")
        folded = _validate_replay(entry, label, errors)
        raw, decisions, submitted, checkpoints, total = _validate_driver(entry, label, folded, errors)
        proof_ok = _validate_proof(entry, label, submitted, errors)
        setup = _section(entry, "setupAlignment", label, errors)
        setup_ok = setup.get("ok") is True
        if setup_ok:
            first_main = _section(setup, "firstMain", label, errors)
            if first_main.get("ok") is not True or first_main.get("stateDiffs") != []:
                errors.append(f"{label}: setup success requires the exact first-main checkpoint")
        raw_counts[raw] += 1
        totals["setupAligned"] += setup_ok
        totals["feat4Proven"] += proof_ok
        totals["totalDecisions"] += decisions
        totals["totalCheckpointsPassed"] += checkpoints
        totals["totalReplaySteps"] += total
        if reviewed:
            final_counts[_validate_review(entry, identity, label, raw, errors)] += 1
        elif entry.get("manualReview") is not None:
            errors.append(f"{label}: manual verdict without a review summary")
        if entry.get("trainingEligible") is True:
            proof = entry.get("feat4")
            if (
                raw not in CLEAN
                or not (setup_ok and proof_ok)
                or submitted == 0
                or not isinstance(proof, dict)
                or proof.get("driverProofs") != submitted
                or proof.get("driverProofFailures") != 0
            ):
                errors.append(f"{label}: training sample requires clean terminal and feat4 proof for all submissions")
            else:
                eligible[ordinal] = submitted
    errors.extend(verify_training_export.validate_manifest(report.get("trainingExport"), eligible))
    for key, actual in totals.items():
        _compare_count(summary, key, actual, errors)
    if summary.get("driverClassifications") != dict(raw_counts):
        errors.append("summary.driverClassifications does not match per-game results")
    if reviewed:
        review = _section(report, "review", "report", errors)
        if review.get("classificationCounts") != dict(final_counts):
            errors.append("review.classificationCounts does not match per-game results")
        _compare_count(
            review,
            "cleanCases",
            sum(final_counts[kind] for kind in CLEAN),
            errors,
            label="review",
        )
        _compare_count(
            review,
            "humanErrorCasesProven",
            final_counts["HUMAN_OR_SIM_ERROR"],
            errors,
            label="review",
        )
    return errors


def _sidecar(
    entry: dict,
    stage: str,
    root: Path,
    errors: list[str],
) -> dict | None:
    section = entry[stage]
    path = section.get("report")
    game = entry["game"]
    if entry.get("trainingEligible") is not True and _failed_stage(stage, section):
        return None
    try:
        if not isinstance(path, str):
            raise TypeError("report path is missing")
        resolved = (root / path).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("report path escapes the evidence directory")
        artifact = json.loads(resolved.read_bytes(), object_pairs_hook=verify_training_export._unique_object)
        if not isinstance(artifact, dict) or artifact.get("game") != game:
            raise ValueError("report belongs to another game")
        if artifact.get("ok") is True and artifact.get("error") is not None:
            raise ValueError("successful evidence cannot contain an error")
    except (OSError, TypeError, ValueError) as error:
        errors.append(f"{game}.{stage}: {error}")
        return None
    return artifact


def _valid_wire_proof(proof: object) -> bool:
    if not isinstance(proof, dict) or any(
        proof.get(flag) is not True for flag in ("roundtrip_bijection", "path_legal", "ir_validated")
    ):
        return False
    wire = proof.get("wire_path")
    path = proof.get("chosen_path")
    if (
        not isinstance(wire, list)
        or len(wire) < 2
        or not isinstance(path, list)
        or len(path) != len(wire)
        or wire[-1] != [0, 0, 0, 0]
        or wire[0] == [0, 0, 0, 0]
        or any(not isinstance(symbol, str) or not symbol for symbol in path)
        or path[-1] != "Stop"
    ):
        return False
    viewer, request = proof.get("ir_viewer"), proof.get("ir_request")
    if (
        type(viewer) is not int
        or viewer not in (0, 1)
        or proof.get("request_actor") != viewer
        or type(request) is not int
        or request <= 0
        or any(type(proof.get(field)) is not int or proof[field] <= 0 for field in ("ir_tokens", "ir_serialized_bytes"))
    ):
        return False
    for row in wire:
        if not isinstance(row, list) or len(row) != 4 or any(type(cell) is not int or cell < 0 for cell in row):
            return False
        tag, _, row_viewer, row_request = row
        if tag not in (0, 1, 2):
            return False
        if (row_viewer, row_request) != ((viewer, request) if tag == 1 else (0, 0)):
            return False
    return wire[0][0] == 0 and [0, 0, 0, 0] not in wire[:-1]


def validate_artifacts(report: dict, root: Path) -> list[str]:
    """核对已通过结构校验的报告与同目录原生证据

    Args:
        report: 已通过 validate 的验收报告。
        root: 包含各阶段证据的输出目录。

    Returns:
        无法重算或不匹配的证据清单。
    """
    errors: list[str] = []
    root = root.resolve()
    export_proofs: dict[tuple[int, int], dict] = {}
    for ordinal, entry in enumerate(report["results"]):
        game = entry["game"]
        setup = _sidecar(entry, "setupAlignment", root, errors)
        if setup is not None:
            summary = entry["setupAlignment"]
            if setup.get("ok") is not summary.get("ok") or setup.get("firstMain") != summary.get("firstMain"):
                errors.append(f"{game}: setup status or first main disagrees with its detailed evidence")
            if "fileSha256" in report["pack"] and setup.get("packSha256") != report["pack"]["fileSha256"]:
                errors.append(f"{game}: setup packSha256 disagrees with the audited pack")
        driver = _sidecar(entry, "driver", root, errors)
        if driver is not None:
            counts = {
                "ok": "ok",
                "classification": "classification",
                "decisions": "decisions",
                "submitted_decisions": "submittedDecisions",
                "checkpoints_passed": "checkpointsPassed",
                "total_replay_steps": "totalReplaySteps",
                "aligned_steps": "alignedSteps",
                "divergence": "divergence",
                "terminal": "terminal",
            }
            if any(driver.get(source) != entry["driver"].get(summary) for source, summary in counts.items()):
                errors.append(f"{game}: driver summary disagrees with its detailed evidence")
            anchors = driver.get("feat4_proofs")
            if not isinstance(anchors, list) or any(not isinstance(anchor, dict) for anchor in anchors):
                errors.append(f"{game}: driver lacks aligned feat4 records")
            else:
                passed = [anchor["proof"] for anchor in anchors if anchor.get("proof") is not None]
                failures = len(anchors) - len(passed)
                section = entry["feat4"]
                if any(type(anchor.get("checkpoint_raw")) is not int for anchor in anchors):
                    errors.append(f"{game}: feat4 evidence contains an unaligned driver input")
                if len(passed) != section.get("driverProofs") or failures != section.get("driverProofFailures"):
                    errors.append(f"{game}: feat4 tally disagrees with aligned driver records")
                if any(not _valid_wire_proof(proof) for proof in passed):
                    errors.append(f"{game}: invalid native feat4 wire proof")
                elif entry.get("trainingEligible") is True:
                    for anchor in anchors:
                        decision = anchor.get("decision")
                        proof = anchor.get("proof")
                        if (
                            type(decision) is not int
                            or not 0 <= decision < entry["driver"]["decisions"]
                            or proof is None
                        ):
                            errors.append(f"{game}: training decision lacks an authenticated native proof")
                            continue
                        key = ordinal, decision
                        if key in export_proofs:
                            errors.append(f"{game}: duplicate training decision in native evidence")
                        export_proofs[key] = proof
        feat4 = _sidecar(entry, "feat4", root, errors)
        if feat4 is not None:
            fields = ("openingProofs", "alignedDriverDecisions", "driverProofs", "driverProofFailures")
            if feat4.get("ok") is not entry["feat4"].get("ok") or any(
                feat4.get(key) != entry["feat4"].get(key) for key in fields
            ):
                errors.append(f"{game}: feat4 summary disagrees with its detailed evidence")
            if driver is not None and feat4.get("driver") != driver.get("feat4_proofs"):
                errors.append(f"{game}: feat4 evidence does not reproduce the driver anchors")
            opening = feat4.get("opening")
            if (
                not isinstance(opening, list)
                or len(opening) != entry["feat4"].get("openingProofs")
                or any(not _valid_wire_proof(proof) for proof in opening)
            ):
                errors.append(f"{game}: invalid or missing feat4 opening proof")
    export = report.get("trainingExport")
    if export is not None and not errors:
        errors.extend(verify_training_export.verify_file(root, export, export_proofs))
    return errors


def _arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--allow-subset", action="store_true", help="验证显式选取的调试对局")
    parser.add_argument("--pack", type=Path, help="核对指定的符文战场实包及逐局证据")
    parser.add_argument("--kernel-rev", help="核对指定的内核基线及逐局证据")
    parser.add_argument(
        "--verify-artifacts",
        action="store_true",
        help="回读各局开局、驱动和动作路径证据",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """执行验收检查并输出统计和退出码

    Args:
        argv: 除脚本名之外的命令行参数。

    Returns:
        报告有效时返回 0，否则返回 1。
    """
    args = _arguments(argv)
    try:
        report = json.loads(args.report.read_bytes(), object_pairs_hook=verify_training_export._unique_object)
    except (OSError, ValueError) as error:
        print(f"INVALID: {error}", file=sys.stderr)
        return 1
    errors = validate(report, require_full_cohort=not args.allow_subset, pack=args.pack, kernel_rev=args.kernel_rev)
    if not errors and (
        args.verify_artifacts
        or args.pack is not None
        or args.kernel_rev is not None
        or report.get("trainingExport") is not None
    ):
        errors = validate_artifacts(report, args.report.parent)
    if errors:
        print("\n".join(f"INVALID: {error}" for error in errors), file=sys.stderr)
        return 1
    summary = report["summary"]
    print(json.dumps(summary, sort_keys=True, ensure_ascii=False))
    if "review" in report:
        verdicts = report["review"]["classificationCounts"]
        print(f"manual verdicts {json.dumps(verdicts, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
