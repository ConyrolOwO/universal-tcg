"""复跑公开模型的 E5 留出集与暗区置换检查，拒绝缺失或退化的验收结果。"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from tcg_ai.common.assets import asset_path, decks_dir


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="本次 E5 完整 JSON 回执的路径")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"请为本次 E5 检查指定新路径 {args.out}")
    holdout = asset_path("e5_holdout").parent
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "tcg_ai.common.evaluation.hidden_information",
            "--device",
            "cpu",
            "--weights",
            str(asset_path("M1_star_pureB")),
            "--pack",
            str(asset_path("main_pack")),
            "--embeddings",
            str(asset_path("embeddings")),
            "--decks",
            str(decks_dir()),
            "--holdout-dir",
            str(holdout),
            "--out",
            str(args.out),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
    )
    report = json.loads(args.out.read_text(encoding="utf-8"))
    if report["weights_sha256"] != "2e4d6df2be6423dfe6f8cd2b6612d9998fa2723895260bb98c81b4f59b72bbaa":
        raise AssertionError("E5 未采用冻结 M1 权重")
    summary = report["holdout_summary"]
    leakage = report["hidden_zone_zero_leakage"]
    if leakage["passed"] is not True or leakage["checked_forks"] != 4:
        raise AssertionError(f"E5 未通过全部 4 个暗区分叉检查 {leakage}")
    if summary["beneficiary_flip"]["provably_lost_n"] != 22 or not 0 <= report["provably_lost_p90"] <= 0.03:
        raise AssertionError("必败帧应为 22 个且公开价值 P90 不超过 0.03")
    if (summary["overall_bidirectional_hits"], summary["total_certified_pairs"]) != (39, 46):
        raise AssertionError("E5 认证双向翻转命中与历史 39/46 不符")


if __name__ == "__main__":
    _main()
