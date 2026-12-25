"""符文战场 P4 原型专精 → 通用主网协同蒸馏编排管线回归测试（零冲突独立测试文件）。"""

from __future__ import annotations

import hashlib
import json

import pytest

import tcg_ai.common.training.distillation.train as distill_mod
import tcg_ai.games.riftbound.specialization.distill_pipeline as pipe_mod
from tcg_ai.games.riftbound.specialization.archetype_router import DeckListSpec
from tcg_ai.games.riftbound.specialization.distill_pipeline import (
    TEACHER_REGISTRY_SCHEMA,
    P4DistillPipelineConfig,
    SpecialistAdmissionConfig,
    SpecialistEvalMetrics,
    build_p4_distill_plan,
    evaluate_specialist_admission,
    extract_scorecard_redlines,
    run_smoke_demo,
    select_top_k_archetype_clusters,
)


def _deck(deck_id: str, legend: str, cards: dict[str, int]) -> DeckListSpec:
    return DeckListSpec(deck_id=deck_id, legend=legend, chosen_champion=f"{legend}-ch", main_counts=cards)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_select_top_k_archetype_clusters_priority_and_split_detection():
    """验证 Top-K 原型聚类准确识别同传奇裂变、短板加权与去混淆回蒸权重区间"""
    # 传奇 A 裂变为两套异构构筑（各 2 套 + 1 套），传奇 B 为单一构筑（2 套）。
    decks = [
        _deck("k-bud-1", "riftbound:kennen", {f"riftbound:a_{i}": 3 for i in range(13)}),
        _deck(
            "k-bud-2",
            "riftbound:kennen",
            {**{f"riftbound:a_{i}": 3 for i in range(11)}, "riftbound:x1": 3, "riftbound:x2": 3},
        ),
        _deck("k-man-1", "riftbound:kennen", {f"riftbound:b_{i}": 3 for i in range(13)}),
        _deck("mid-1", "riftbound:nasus", {f"riftbound:c_{i}": 3 for i in range(13)}),
        _deck("mid-2", "riftbound:nasus", {f"riftbound:c_{i}": 3 for i in range(13)}),
    ]
    selected = select_top_k_archetype_clusters(
        decks,
        k=3,
        max_distance=0.45,
        deck_weakness_scores={"k-bud-1": 0.90, "k-bud-2": 0.85, "mid-1": 0.15, "mid-2": 0.15},
        warm_start_parent="models/u13723.safetensors",
        min_distill_weight=2.0,
        max_distill_weight=5.0,
    )
    assert len(selected) == 3
    by_medoid = {c.medoid_deck_id: c for c in selected}
    # 凯南被拆成 2 个簇，裂变计数 == 2，且布达佩斯凯南因高短板 + 裂变应位列 #1。
    assert selected[0].legend == "riftbound:kennen"
    assert selected[0].sample_count == 2
    assert selected[0].legend_split_count == 2
    assert selected[0].recommended_lora_rank == 16
    assert by_medoid["k-man-1"].legend_split_count == 2
    # 内瑟斯未裂变（计数 == 1）。
    nasus_cl = next(c for c in selected if c.legend == "riftbound:nasus")
    assert nasus_cl.legend_split_count == 1
    assert all(2.0 <= c.recommended_distill_weight <= 5.0 for c in selected)
    assert all(c.warm_start_parent == "models/u13723.safetensors" for c in selected)


def test_specialist_admission_five_gates_and_scorecard_extraction(tmp_path):
    """验证专精教师五重准入门禁精准放行达标专家，拦截弱增益/遗忘/E5超标/暗区泄露/校准崩塌/错局"""
    good_weights = tmp_path / "good_spec.inference.safetensors"
    good_bytes = b"dummy-specialist-weights-v1"
    good_weights.write_bytes(good_bytes)
    good_sha = _sha256_bytes(good_bytes)

    good_sc = {
        "dimensions": {
            "tactical_safety": {
                "holdout_summary": {"beneficiary_flip": {"provably_lost_v_pub_p90": 0.012}},
                "hidden_zone_zero_leakage": {"passed": True, "max_abs_diff": 0.0},
            },
            "value_calibration_plasticity": {
                "calibration": {"ece_10": 0.021},
                "reversal": {"high_conf_reversal_rate": 0.018},
            },
            "opening_tempo_health": {"error_games": 0},
        }
    }
    redlines = extract_scorecard_redlines(good_sc)
    assert redlines["e5_provably_lost_p90"] == pytest.approx(0.012)
    assert redlines["hidden_zone_zero_leakage_passed"] is True
    assert redlines["ece_10"] == pytest.approx(0.021)

    strict_cfg = SpecialistAdmissionConfig(require_weights_exist=True)

    # 1) 全项达标 -> ADMIT。
    v_ok = evaluate_specialist_admission(
        SpecialistEvalMetrics(
            cluster_id="overlap-00",
            medoid_deck_id="budapest-12",
            weights_path=good_weights,
            weights_sha256=good_sha,
            net_gain_pp=3.57,
            net_gain_lb95_pp=1.20,
            mirror_winrate=0.604,
            non_target_delta_pp=0.30,
            scorecard_report=good_sc,
        ),
        config=strict_cfg,
    )
    assert v_ok.admitted is True
    assert v_ok.failed_reasons == ()

    # 2) E5 P90 超红线（0.1407 > 0.05）+ ECE 超标（0.0845 > 0.04）-> REJECT。
    bad_sc = {
        "dimensions": {
            "tactical_safety": {
                "holdout_summary": {"beneficiary_flip": {"provably_lost_v_pub_p90": 0.1407}},
                "hidden_zone_zero_leakage": {"passed": False, "max_abs_diff": 0.002},
            },
            "value_calibration_plasticity": {
                "calibration": {"ece_10": 0.0845},
                "reversal": {"high_conf_reversal_rate": 0.08},
            },
            "opening_tempo_health": {"error_games": 2},
        }
    }
    v_bad = evaluate_specialist_admission(
        SpecialistEvalMetrics(
            cluster_id="overlap-01",
            medoid_deck_id="bad-spec",
            weights_path=good_weights,
            weights_sha256="0" * 64,  # SHA 不匹配
            net_gain_pp=0.90,  # 增益不足
            net_gain_lb95_pp=-0.10,
            mirror_winrate=0.51,
            non_target_delta_pp=-2.50,  # 非目标遗忘
            scorecard_report=bad_sc,
        ),
        config=strict_cfg,
    )
    assert v_bad.admitted is False
    assert not v_bad.gain_gate_pass
    assert not v_bad.forgetting_gate_pass
    assert not v_bad.e5_safety_gate_pass
    assert not v_bad.calibration_gate_pass
    assert not v_bad.health_gate_pass
    assert len(v_bad.failed_reasons) >= 7


def test_build_p4_distill_plan_registry_roundtrip_with_distill_train(tmp_path):
    """验证 P4 计划生成的 v7-teachers/1 注册表与 CLI 参数可直接被 distillation/train.py 零漂移消费"""
    base_w = tmp_path / "u13723.inference.safetensors"
    spec_ok_w = tmp_path / "b12.inference.safetensors"
    spec_bad_w = tmp_path / "bad.inference.safetensors"
    base_w.write_bytes(b"base-bytes")
    spec_ok_w.write_bytes(b"spec-ok-bytes")
    spec_bad_w.write_bytes(b"spec-bad-bytes")

    decks = [
        _deck("budapest-12", "riftbound:kennen", {f"riftbound:a_{i}": 3 for i in range(13)}),
        _deck(
            "budapest-15",
            "riftbound:kennen",
            {**{f"riftbound:a_{i}": 3 for i in range(11)}, "riftbound:y1": 3, "riftbound:y2": 3},
        ),
        _deck("manila-kennen", "riftbound:kennen", {f"riftbound:b_{i}": 3 for i in range(13)}),
    ]
    clusters = select_top_k_archetype_clusters(decks, k=2, max_distance=0.45)
    bud_cl = next(c for c in clusters if "budapest-12" in c.member_deck_ids)
    man_cl = next(c for c in clusters if "manila-kennen" in c.member_deck_ids)

    candidates = [
        SpecialistEvalMetrics(
            cluster_id=bud_cl.cluster_id,
            medoid_deck_id=bud_cl.medoid_deck_id,
            target_deck_ids=bud_cl.member_deck_ids,
            weights_path=spec_ok_w,
            net_gain_pp=3.57,
            net_gain_lb95_pp=1.10,
            mirror_winrate=0.60,
            non_target_delta_pp=0.20,
        ),
        SpecialistEvalMetrics(
            cluster_id=man_cl.cluster_id,
            medoid_deck_id=man_cl.medoid_deck_id,
            target_deck_ids=man_cl.member_deck_ids,
            weights_path=spec_bad_w,
            net_gain_pp=0.86,  # 应被门禁拦截
            non_target_delta_pp=0.0,
        ),
    ]

    run_dir = tmp_path / "p4_out"
    pipe_cfg = P4DistillPipelineConfig(
        generation=2,
        out_dir=run_dir,
        pack_path=tmp_path / "v136.tcgpak",
        decks_dir=tmp_path / "decks",
        base_teacher_path=base_w,
        student_tier="tiny",
        warm_start=True,
        value_head_residual_dim=128,
        value_residual_lr_scale=1.5,
        warm_early_stop_winrate=0.495,
        warm_early_stop_spec_acc=0.92,
    )
    plan = build_p4_distill_plan(
        clusters,
        candidates,
        pipeline_config=pipe_cfg,
        admission_config=SpecialistAdmissionConfig(require_weights_exist=True),
        validate_cli=True,
    )
    assert plan.cli_validated is True
    assert plan.admitted_count == 1 and plan.rejected_count == 1
    assert set(plan.admitted_deck_weights.keys()) == {"budapest-12", "budapest-15"}
    assert "manila-kennen" not in plan.teacher_registry_payload["teachers"]

    # 落盘注册表并直接喂给 distillation/train.py::parse_teacher_registry 与 parse_args 做真契约核验！
    written = plan.write_artifacts(run_dir)
    deck_ids = ["budapest-12", "budapest-15", "manila-kennen"]
    p_base, s_base, s_specs, exp_fs = distill_mod.parse_teacher_registry(written["registry"], deck_ids)
    assert p_base == base_w.resolve()
    assert s_base == _sha256_bytes(b"base-bytes")
    assert set(s_specs.keys()) == {0, 1}
    assert exp_fs[0] == ["feat4", "trans28.v1"]

    parsed_cli = distill_mod.parse_args(list(plan.distill_argv))
    assert parsed_cli.value_head_residual_dim == 128
    assert parsed_cli.value_residual_lr_scale == pytest.approx(1.5)
    assert parsed_cli.warm_early_stop_winrate == pytest.approx(0.495)
    assert parsed_cli.warm_early_stop_spec_acc == pytest.approx(0.92)
    assert parsed_cli.init_student == base_w
    assert parsed_cli.enable_transition is True

    # 冷启动扩容 s2 + 128d 残差头（不带 --init-student）。
    s2_cfg = P4DistillPipelineConfig(
        generation=3,
        out_dir=tmp_path / "p4_s2",
        base_teacher_path=base_w,
        student_tier="s2",
        warm_start=False,
        value_head_residual_dim=128,
    )
    plan_s2 = build_p4_distill_plan(clusters, candidates[:1], pipeline_config=s2_cfg, validate_cli=True)
    parsed_s2 = distill_mod.parse_args(list(plan_s2.distill_argv))
    assert parsed_s2.tier == "s2" and parsed_s2.init_student is None and parsed_s2.value_head_residual_dim == 128


def test_distill_pipeline_smoke_demo_and_cli(tmp_path, capsys):
    """验证 --smoke 在真实 36 套赛事构筑上生成 K=8 原型蒸馏计划并通过全部参数校验"""
    out_dir = tmp_path / "smoke_p4"
    plan = run_smoke_demo(k=8, out_dir=out_dir)
    assert len(plan.selected_clusters) == 8
    assert plan.admitted_count == 5 and plan.rejected_count == 3
    assert plan.cli_validated is True
    assert plan.teacher_registry_payload["schema"] == TEACHER_REGISTRY_SCHEMA
    assert (out_dir / "teachers_g2.json").is_file()
    assert (out_dir / "p4_distill_plan_g2.json").is_file()
    assert (out_dir / "p4_distill_report_g2.md").is_file()

    # 验证 CLI 入口。
    cli_out = tmp_path / "smoke_cli"
    pipe_mod.main(["--smoke", "--top-k", "8", "--out-dir", str(cli_out)])
    captured = capsys.readouterr()
    assert "P4 原型专精 → 通用主网协同蒸馏执行计划" in captured.out
    assert "--value-head-residual-dim 128" in captured.out
    assert "--value-residual-lr-scale 1.5" in captured.out
    assert "--warm-early-stop-spec-acc 0.92" in captured.out
    loaded_plan = json.loads((cli_out / "p4_distill_plan_g2.json").read_text(encoding="utf-8"))
    assert loaded_plan["admitted_count"] == 5 and loaded_plan["rejected_count"] == 3
