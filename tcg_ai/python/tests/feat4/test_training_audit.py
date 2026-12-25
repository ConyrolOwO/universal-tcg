"""云端训练巡检与上线门禁自动审计器（training_audit.py）纯 CPU 单元测试"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import tcg_ai.games.riftbound.evaluation.training_audit as ta


def test_smoke_reproduces_u13723_hold_and_u14000_reject(tmp_path: Path):
    """内置 `--smoke` 复现 `4090-2` 实测数据：u13723 判 HOLD、Human-BC-V1 u14000 判 REJECT"""
    out_json = tmp_path / "audit_smoke.json"
    out_md = tmp_path / "audit_smoke.md"
    ta.main(["--smoke", "--out-json", str(out_json), "--out-md", str(out_md)])

    comp = json.loads(out_json.read_text(encoding="utf-8"))
    md = out_md.read_text(encoding="utf-8")
    by_name = {row["checkpoint_name"]: row for row in comp["checkpoints"]}

    r13723 = by_name["Nemesis V2 u13723"]
    assert r13723["verdict"] == "HOLD"
    assert r13723["rules"]["sample_greedy_collapse"]["status"] == "PASS"
    assert r13723["rules"]["e5_safety"]["status"] == "PASS"
    assert r13723["rules"]["kernel_error_regression"]["status"] == "PASS"
    assert r13723["rules"]["td_calibration_distortion"]["status"] == "HOLD"
    assert r13723["rules"]["plasticity_and_weak_decks"]["status"] == "HOLD"

    r14000 = by_name["Human-BC-V1 u14000"]
    assert r14000["verdict"] == "REJECT"
    assert r14000["rules"]["sample_greedy_collapse"]["status"] == "REJECT"
    assert math.isclose(r14000["metrics"]["sample_greedy_gap_pp"], 9.88, abs_tol=1e-2)
    assert r14000["rules"]["e5_safety"]["status"] == "REJECT"
    assert r14000["rules"]["kernel_error_regression"]["status"] == "REJECT"
    assert r14000["metrics"]["total_error_games"] == 21
    assert r14000["rules"]["td_calibration_distortion"]["status"] == "HOLD"
    assert r14000["rules"]["plasticity_and_weak_decks"]["status"] == "HOLD"

    assert comp["recommended_release"] is None
    assert comp["safest_fallback"] == "Nemesis V2 u13723"
    assert "Nemesis V2 u13723" in md and "Human-BC-V1 u14000" in md and "REJECT" in md


def test_file_parsers_and_all_five_rules_promote_vs_reject(tmp_path: Path):
    """端到端解析真实 `relo_500u.jsonl`、`plasticity_audit_*.json` 与 `scorecard.py` JSON 并核验 5 条红线"""
    relo_path = tmp_path / "relo_500u.jsonl"
    relo_rows = [
        {"update": 13500, "r_elo": 2040.0, "cond_ci95": [2020.0, 2060.0], "gatekeepers": []},
        {
            "update": 15000,
            "label": "Human-BC-V2 u15000",
            "r_elo": 2105.4,
            "cond_ci95": [2088.0, 2122.0],
            "delta_vs_baseline": 40.4,
            "gatekeepers": [
                {
                    "id": "v7_star",
                    "rival_r_elo": 2018.0,
                    "wins": 715,
                    "losses": 437,
                    "draws": 0,
                    "games": 1152,
                    "winrate": 0.6207,
                    "error_games": 0,
                    "cap_games": 0,
                },
                {
                    "id": "v5_50k",
                    "rival_r_elo": 1860.3,
                    "wins": 900,
                    "losses": 252,
                    "draws": 0,
                    "games": 1152,
                    "winrate": 0.7813,
                    "error_games": 0,
                    "cap_games": 0,
                },
            ],
        },
    ]
    relo_path.write_text("\n".join(json.dumps(r) for r in relo_rows) + "\n", encoding="utf-8")

    plasticity_path = tmp_path / "plasticity_audit_u15000.json"
    plasticity_path.write_text(
        json.dumps(
            {
                "has_residual_head": True,
                "value_head_residual_dim": 128,
                "residual_std_share": 0.28,
                "mlp": {"dormant_010": 0.18, "erank_cov": 18.5},
                "residual": {"dormant_010": 0.02, "erank_cov": 44.2},
            }
        ),
        encoding="utf-8",
    )

    scorecard_path = tmp_path / "scorecard_u15000.json"
    scorecard_path.write_text(
        json.dumps(
            {
                "schema": "tcg-scorecard/1",
                "weights": "rnad_u015000.inference.safetensors",
                "primary_decode_metric": "leaf_greedy",
                "dimensions": {
                    "tactical_safety": {
                        "holdout_summary": {
                            "overall_bidirectional_acc": 41 / 46,
                            "transition_zeroed_pairs": 0,
                            "beneficiary_flip": {"provably_lost_v_pub_p90": 0.018},
                        },
                        "hidden_zone_zero_leakage": {"passed": True, "checked_forks": 4},
                    },
                    "closed_vs_open": {
                        "open_winrate": 0.610,
                        "closed_winrate": 0.605,
                        "delta_pp": -0.5,
                        "open_errors": 0,
                        "closed_errors": 0,
                    },
                    "value_calibration_plasticity": {
                        "calibration": {"brier_score": 0.132, "ece_10": 0.024},
                        "reversal": {"high_conf_reversal_rate": 0.031},
                    },
                    "opening_tempo_health": {
                        "worst5_mean_winrate": 0.44,
                        "seat_gap_pp": 1.2,
                        "trans_cov": 0.985,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "v2_audit.json"
    ta.main(
        [
            "--name",
            "Human-BC-V2 u15000",
            "--relo-jsonl",
            str(relo_path),
            "--plasticity-json",
            str(plasticity_path),
            "--scorecard-json",
            str(scorecard_path),
            "--out-json",
            str(out_json),
        ]
    )
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["verdict"] == "PROMOTE"
    assert report["update"] == 15000
    assert all(info["status"] == "PASS" for info in report["rules"].values())
    assert not report["reject_reasons"] and not report["hold_reasons"]

    # 暗区零泄露失败必须直接触发 REJECT。
    leak_report = ta.audit_checkpoint_release(
        checkpoint_name="LeakyModel",
        relo_jsonl=relo_path,
        plasticity_json=plasticity_path,
        scorecard_record={
            "open_winrate": 0.61,
            "closed_winrate": 0.61,
            "open_errors": 0,
            "closed_errors": 0,
            "provably_lost_v_pub_p90": 0.01,
            "hidden_zone_zero_leakage_passed": False,
            "ece_10": 0.02,
            "high_conf_reversal_rate": 0.02,
            "worst5_mean_winrate": 0.45,
        },
    )
    assert leak_report["verdict"] == "REJECT"
    assert leak_report["rules"]["e5_safety"]["status"] == "REJECT"


def test_moderate_sample_greedy_gap_and_cli_validation():
    """验证 5–8 pp 中度贪心落差触发 HOLD，且空参 CLI 报错拦截"""
    mid = ta.audit_checkpoint_release(
        checkpoint_name="MidGap",
        sample_winrate_override=0.60,
        greedy_winrate_override=0.535,  # 6.5 pp 落在 (5.0, 8.0] -> HOLD
        relo_record={
            "update": 1000,
            "r_elo": 2050.0,
            "cond_ci95": [2030.0, 2070.0],
            "gatekeepers": {},
            "total_error_games": 0,
        },
        scorecard_record={
            "open_winrate": 0.535,
            "closed_winrate": 0.535,
            "open_errors": 0,
            "closed_errors": 0,
            "provably_lost_v_pub_p90": 0.02,
            "hidden_zone_zero_leakage_passed": True,
            "ece_10": 0.02,
            "high_conf_reversal_rate": 0.03,
            "worst5_mean_winrate": 0.42,
            "plasticity": {"has_residual_head": False, "residual_std_share": 0.0},
        },
    )
    assert mid["verdict"] == "HOLD"
    assert mid["rules"]["sample_greedy_collapse"]["status"] == "HOLD"

    with pytest.raises(ValueError, match="--smoke"):
        ta.main([])
