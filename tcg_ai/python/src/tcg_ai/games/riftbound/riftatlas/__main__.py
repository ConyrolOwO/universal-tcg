"""使用已登记卡包运行独立的 RiftAtlas 复演、片段取证和脱敏校验"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from tcg_ai.common.assets import REPO_ROOT, contained, data_root, decks_dir, load_release, release_entry
from tcg_ai.games.riftbound.riftatlas import verify_audit, verify_segments, verify_training_export


def _read(path: Path):
    return json.loads(path.read_bytes(), object_pairs_hook=verify_training_export._unique_object)


def _prefix_matches(row: dict, witness: dict, game: dict) -> bool:
    proof = witness["proof"]
    gap = game["firstGapRaw"]
    return (
        witness["error"] is None
        and witness["decision"] == row["decision"]
        and game["firstMainRaw"] <= witness["raw_from"] == row["rawFrom"]
        and witness["checkpoint_raw"] == row["checkpointRaw"]
        and (gap is None or row["checkpointRaw"] < gap)
        and row["actor"] == proof["ir_viewer"] == proof["request_actor"]
        and row["irSha256"] == proof["ir_sha256"]
        and row["wirePath"] == proof["wire_path"]
        and verify_audit._valid_wire_proof(proof)
    )


def _bind_segments(report: dict, root: Path, manifest: dict, evidence: list[dict]) -> None:
    if not manifest["export"]["decisionCount"] or manifest["kernelBaseline"] != report["kernelBaseline"]:
        raise ValueError("empty or stale decision evidence")
    if [g["game"] for g in manifest["games"]] != report["games"]:
        raise ValueError("segment cohort or order mismatch")
    counts = Counter((row["game"], row["segment"]) for row in evidence)
    for i, (game, result) in enumerate(zip(manifest["games"], report["results"], strict=True)):
        entry = result["driver"]
        trace = _read(verify_segments._file_inside(root, entry["report"]))
        gap = (trace["divergence"] or {}).get("target_raw")
        recovery = game["recovery"]
        recovered = recovery["status"] == "recovered"
        if (
            game["firstGapRaw"] != gap
            or game["firstMainRaw"] != trace["first_main_raw"]
            or counts[i, 0] != game["prefixDecisions"]
            or counts[i, 1] != (recovery["decisionCount"] if recovered else 0)
        ):
            raise ValueError("decision bounds or segment counts disagree with replay")
        proofs = {p["decision"]: p for p in trace["feat4_proofs"]}
        for row in evidence:
            if row["game"] != i:
                continue
            if row["segment"] == 0:
                if not _prefix_matches(row, proofs[row["decision"]], game):
                    raise ValueError("decision disagrees with anchored Rust proof")
            elif (
                not recovered
                or recovery["gapRaw"] != gap
                or not gap < recovery["anchorRaw"] <= row["rawFrom"]
                or not verify_training_export._is_digest(recovery["anchorSha256"])
                or len(recovery["nextGapRawByBranch"]) != recovery["branches"]
                or any(stop is not None and row["checkpointRaw"] >= stop for stop in recovery["nextGapRawByBranch"])
            ):
                raise ValueError("decision outside common branch interval")


def _verify(root: Path, games: list[str], pack: Path, rev: str, digest: str) -> dict:
    report = _read(root / "audit_report.json")
    errors = verify_audit.validate(report, require_full_cohort=not games, pack=pack, kernel_rev=rev)
    if errors or (games and report["games"] != games):
        raise ValueError(errors or "wrong cohort")
    errors = verify_audit.validate_artifacts(report, root)
    summary = report["summary"]
    if errors or summary["setupAligned"] != len(report["games"]) or summary["feat4Proven"] != len(report["games"]):
        raise ValueError(errors or "incomplete setup or feat4 proof")
    seg = root / "segments"
    manifest = _read(seg / "manifest.json")
    export = manifest["export"]
    private = verify_segments._file_inside(seg, export["evidencePath"]).read_bytes()
    with verify_segments._file_inside(seg, export["path"]).open("rb") as rows:
        errors = verify_segments.verify(manifest, private, rows, pack_sha256=digest)
    if errors:
        raise ValueError(errors)
    _bind_segments(report, root, manifest, json.loads(private))
    return {
        "git_sha": rev,
        "pack_sha256": digest,
        "replay": summary,
        "whole_matches_eligible": sum(r["trainingEligible"] for r in report["results"]),
        "verified_segments": export["segmentCount"],
        "verified_decisions": export["decisionCount"],
        "decisions_sha256": export["sha256"],
    }


def _run(args: argparse.Namespace) -> dict:
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,78}", args.run):
        raise ValueError("invalid run name")
    if len(set(args.games)) != len(args.games) or not set(args.games) <= verify_audit.TRACK_A_GAMES:
        raise ValueError("expected distinct Track A games")
    base = data_root()
    raw = contained(base, "replays/riftbound/raw/replays")
    root = contained(base, f"replays/riftbound/reviews/{args.run}")
    entry = release_entry(load_release(), "ood_pack" if args.evaluation else "main_pack")
    pack = contained(base, entry["path"])
    if hashlib.sha256(pack.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("pack differs from release")
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    if not args.verify_only:
        if root.exists():
            raise FileExistsError(root)
        for game in args.games or verify_audit.TRACK_A_GAMES:
            replay = contained(raw, f"{game}.replay.json")
            if not replay.is_file():
                raise FileNotFoundError(replay)
        target = Path(os.environ.get("CARGO_TARGET_DIR", REPO_ROOT / "target/riftatlas")).resolve()
        native = Path(__file__).resolve().parent / "native/Cargo.toml"
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "--manifest-path", native, "--target-dir", target],
            check=True,
            cwd=REPO_ROOT,
        )
        exe = target / "release" / ("riftatlas-replay.exe" if os.name == "nt" else "riftatlas-replay")
        root.mkdir(parents=True, exist_ok=False)
        env = os.environ | {
            "RIFTATLAS_KERNEL_REV": rev,
            "RIFTATLAS_REPLAYS": str(raw),
            "RIFTATLAS_REVIEW_ROOT": str(root),
            "RIFTATLAS_PACK": str(pack),
            "RIFTATLAS_DECKS": str(decks_dir(explicit=REPO_ROOT / "tcg_database/games/riftbound/decks/tournament")),
        }
        flags = ["--games", ",".join(args.games)] if args.games else []
        for mode in ("audit", "salvage"):
            with (root / f"{mode}.log").open("xb") as log:
                subprocess.run([exe, mode, *flags], env=env, cwd=REPO_ROOT, check=True, stdout=log, stderr=log)
    result = _verify(root, args.games, pack, rev, entry["sha256"])
    result["pack_usage"] = entry["usage"]
    if not args.verify_only:
        with (root / "verified.json").open("x", encoding="utf-8") as output:
            json.dump(result, output, sort_keys=True, indent=2)
    elif result != _read(root / "verified.json"):
        raise ValueError("review receipt mismatch")
    return result


def main(argv: list[str]) -> int:
    """运行核验并输出已验证的片段数与可完整复演的对局数

    Args:
        argv: 命令行参数，运行名称对应独立的私有证据目录。

    Returns:
        0 表示片段核验成功，1 表示证据缺失或校验不符。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--games", nargs="+", default=[])
    parser.add_argument("--evaluation", action="store_true", help="仅评估，禁止将留出包结果用于训练")
    parser.add_argument("--verify-only", action="store_true", help="回读本次提交的既有证据")
    args = parser.parse_args(argv)
    try:
        result = _run(args)
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.CalledProcessError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
