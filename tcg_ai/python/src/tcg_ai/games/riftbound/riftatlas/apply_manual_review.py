"""为本次回放审计添加与当前分歧证据绑定的分类"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from tcg_ai.games.riftbound.riftatlas.verify_audit import (
    CLEAN,
    DEFAULT_REPORT,
    REVIEWABLE,
    divergence_fingerprint,
    validate,
)
from tcg_ai.games.riftbound.riftatlas.verify_training_export import _unique_object


def _default_review(entry: dict) -> dict:
    driver = entry["driver"]
    raw = driver.get("classification")
    if raw in CLEAN:
        verdict = raw
        evidence = "内核终局与回放终局已通过检查"
    else:
        verdict = "CONVERTER_GAP"
        divergence = driver.get("divergence") or {}
        evidence = divergence.get("reason") or driver.get("error") or f"驱动结果 {raw}"
    return {
        "classification": verdict,
        "needsKernelConfirmation": False,
        "evidence": [evidence],
        "notes": [],
    }


def apply_review(report: dict, adjudications: dict, *, require_full_cohort: bool = True) -> dict:
    """根据本次运行的切片重新生成审阅覆盖层

    Args:
        report: 机器生成的审计报告。
        adjudications: 以对局 ID 为键的人工规则裁决。
        require_full_cohort: 是否要求涵盖全部 25 局。

    Returns:
        添加审阅覆盖层的报告副本。

    Raises:
        TypeError: 输入并非报告和裁决对象。
        ValueError: 报告、指定的对局或裁决证据无效。
    """
    if not isinstance(report, dict) or not isinstance(adjudications, dict):
        raise TypeError("report and adjudications must be objects")
    results = report.get("results")
    if not isinstance(results, list) or any(not isinstance(entry, dict) for entry in results):
        raise ValueError("results must contain per-game objects")

    raw = {key: value for key, value in report.items() if key != "review"}
    raw["results"] = [{key: value for key, value in entry.items() if key != "manualReview"} for entry in results]
    errors = validate(raw, require_full_cohort=require_full_cohort)
    if errors:
        raise ValueError("\n".join(errors))
    unknown = adjudications.keys() - set(raw["games"])
    if unknown:
        raise ValueError(f"adjudications contain unlisted games {sorted(unknown)}")

    for entry in raw["results"]:
        game = entry["game"]
        verdict = _default_review(entry)
        if game in adjudications:
            evidence = adjudications[game]
            classification = evidence.get("classification") if isinstance(evidence, dict) else None
            if not isinstance(classification, str) or classification not in REVIEWABLE:
                raise ValueError(f"{game}: adjudication must specify an evidence-based rule verdict")
            verdict = {
                **evidence,
                "needsKernelConfirmation": classification == "SUSPECTED_KERNEL_DIFF",
            }
        entry["manualReview"] = verdict

    counts = Counter(entry["manualReview"]["classification"] for entry in raw["results"])
    raw["review"] = {
        "method": "保留机器驱动结果，规则裁决仅在当前卡包与完整分歧切片指纹匹配后采用",
        "classificationCounts": dict(sorted(counts.items())),
        "humanErrorCasesProven": counts["HUMAN_OR_SIM_ERROR"],
        "cleanCases": sum(counts[classification] for classification in CLEAN),
    }
    errors = validate(raw, require_full_cohort=require_full_cohort)
    if errors:
        raise ValueError("\n".join(errors))
    return raw


def _arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="另存经核对的报告，默认写入同目录 audit_reviewed.json")
    parser.add_argument("report", nargs="?", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--adjudications", type=Path, help="提供对局 ID 到人工裁决的 JSON 映射")
    parser.add_argument("--allow-subset", action="store_true", help="处理显式选取的调试对局")
    parser.add_argument("--fingerprints", action="store_true", help="只打印当前分歧证据指纹")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """读取本次审计并应用经证据校验的人工裁决

    Args:
        argv: 除脚本名之外的命令行参数。

    Returns:
        处理成功时返回 0，否则返回 1。
    """
    args = _arguments(argv)
    try:
        report = json.loads(args.report.read_bytes(), object_pairs_hook=_unique_object)
        if args.fingerprints:
            errors = validate(report, require_full_cohort=not args.allow_subset)
            if errors:
                raise ValueError("\n".join(errors))
            fingerprints = {
                entry["game"]: divergence_fingerprint(report["pack"], entry)
                for entry in report["results"]
                if isinstance(entry["driver"].get("divergence"), dict)
            }
            print(json.dumps(fingerprints, indent=2, sort_keys=True))
            return 0
        adjudications = (
            json.loads(args.adjudications.read_bytes(), object_pairs_hook=_unique_object) if args.adjudications else {}
        )
        revised = apply_review(report, adjudications, require_full_cohort=not args.allow_subset)
        dest = args.output or args.report.with_name("audit_reviewed.json")
        if dest.resolve().parent != args.report.resolve().parent:
            raise ValueError("审阅报告必须与证据位于同一目录")
        payload = json.dumps(revised, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        with dest.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
    except (OSError, TypeError, ValueError) as error:
        print(f"INVALID: {error}", file=sys.stderr)
        return 1
    print(json.dumps(revised["review"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
