"""通用残局课表桥接器（endgame_curriculum.py）留出零泄漏、退火混合与在线优先采样测试。"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from tcg_ai.common.training.endgame_curriculum import (
    DEFAULT_TACTICAL_CATEGORIES,
    EndgameCurriculumConfig,
    EndgameResetMixScheduler,
    EndgameSample,
    HoldoutLeakageError,
    assert_zero_holdout_leakage,
    normalize_macro_category,
)


def _raw_row(
    record_id: str,
    *,
    category: str = "MISSED_LETHAL_DIRECT",
    series_id: str = "series_01",
    split: str = "train",
    abstained: bool = False,
    eligible_for_rl_reset: bool = True,
    fingerprint: str = "",
    pool_weight: float = 1.0,
    pack_sha256: str = "pack_v136",
    wp_gap: float = 0.25,
) -> dict:
    return {
        "schema_version": "riftbound-endgame-bank/v1",
        "record_id": record_id,
        "pack_sha256": pack_sha256,
        "deck0": "manila-09",
        "deck1": "budapest-12",
        "seed": 20261225,
        "first_seat": 0,
        "turn": 6,
        "step": 22,
        "actor": 0,
        "phase_tag": "main",
        "action_prefix": [[[1, 0, 0, 0]], [[2, 1, 0, 0]]],
        "mistake_category": category,
        "severity": "blunder",
        "wp_gap": wp_gap,
        "abstained": abstained,
        "abstention_verdict": "abstain_close_margin" if abstained else "confident_better",
        "difficulty_bucket": "hard",
        "game_id": f"game_{record_id}",
        "series_id": series_id,
        "split": split,
        "public_board_fingerprint": fingerprint or f"fp_{record_id}",
        "pool_weight": pool_weight,
        "eligible_for_rl_reset": eligible_for_rl_reset,
        "source": "selfplay",
    }


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def test_holdout_leakage_rejection_and_mixed_partition(tmp_path: Path):
    """验证 assert_zero_holdout_leakage 强制拒收 split==holdout、holdout_series 与盘面指纹泄漏"""
    train_s = EndgameSample.from_dict(_raw_row("tr_1", series_id="s_train", split="train", fingerprint="fp_tr1"))
    holdout_split = EndgameSample.from_dict(_raw_row("ho_1", series_id="s_ho", split="holdout", fingerprint="fp_ho1"))
    holdout_ser = EndgameSample.from_dict(_raw_row("tr_leak_ser", series_id="s_ho", split="train", fingerprint="fp_x"))
    holdout_fp = EndgameSample.from_dict(_raw_row("tr_leak_fp", series_id="s_ok", split="train", fingerprint="fp_ho1"))

    assert_zero_holdout_leakage([train_s], holdout_series={"s_ho"}, holdout_fingerprints={"fp_ho1"})

    with pytest.raises(HoldoutLeakageError, match="split=='holdout'"):
        assert_zero_holdout_leakage([train_s, holdout_split])
    with pytest.raises(HoldoutLeakageError, match="holdout_series"):
        assert_zero_holdout_leakage([train_s, holdout_ser], holdout_series={"s_ho"})
    with pytest.raises(HoldoutLeakageError, match="holdout_fingerprint"):
        assert_zero_holdout_leakage([train_s, holdout_fp], holdout_fingerprints={"fp_ho1"})

    # 默认严格模式下从 JSONL 加载含 holdout 行的文件必须拒收。
    mixed_path = _write_jsonl(
        tmp_path / "mixed.jsonl",
        [
            _raw_row("tr_a", series_id="s_train_a", split="train"),
            _raw_row("ho_a", series_id="s_holdout_a", split="holdout"),
        ],
    )
    with pytest.raises(HoldoutLeakageError, match="split=='holdout'"):
        EndgameResetMixScheduler.from_jsonl(mixed_path)

    # 显式开启 allow_partition_mixed_jsonl 时自动剥离 holdout 并登记黑名单；若同 series 跨集仍会报错。
    sched = EndgameResetMixScheduler.from_jsonl(mixed_path, allow_partition_mixed_jsonl=True)
    assert sched.active_count == 1
    assert sched.samples[0].record_id == "tr_a"
    metrics = sched.summary_metrics()
    assert metrics["holdout_series_blocked"] == 1
    assert metrics["holdout_fingerprints_blocked"] == 1

    cross_series_path = _write_jsonl(
        tmp_path / "cross_series.jsonl",
        [
            _raw_row("tr_dup", series_id="s_shared", split="train"),
            _raw_row("ho_dup", series_id="s_shared", split="holdout"),
        ],
    )
    with pytest.raises(HoldoutLeakageError, match="holdout_series"):
        EndgameResetMixScheduler.from_jsonl(cross_series_path, allow_partition_mixed_jsonl=True)


def test_abstention_filtering_coach_compatibility_and_annealing_ramp(tmp_path: Path):
    """验证自动过滤 abstained/不可重置样本、兼容 AI Coach 导出及线性/余弦混合比例平滑爬坡"""
    coach_row = {
        "record_id": "coach_001",
        "mistake_category": "combo_order_error",
        "verdict": "clear_best",
        "seed": "9876543210123456789",
        "deck0": "manila-09",
        "deck1": "manila-kennen",
        "turn": 7,
        "step": 25,
        "actor": 1,
        "wp_gap": 0.19,
        "series_id": "coach_s1",
    }
    coach_abstained = {
        "record_id": "coach_abstain_002",
        "mistake_category": "mana_misplay",
        "verdict": "uncertain_abstain",
        "seed": "12345",
        "series_id": "coach_s2",
    }
    jsonl_path = _write_jsonl(
        tmp_path / "train_bank.jsonl",
        [
            _raw_row("ok_lethal", category="MISSED_LETHAL_COMBO", series_id="s1"),
            _raw_row("abstained_row", category="BATTLEFIELD_OVERCOMMIT", series_id="s2", abstained=True),
            _raw_row("mulligan_row", category="MULLIGAN_ERROR", series_id="s3", eligible_for_rl_reset=False),
            coach_row,
            coach_abstained,
        ],
    )
    cfg = EndgameCurriculumConfig(
        mix_prob_start=0.0,
        mix_prob_end=0.15,
        ramp_start_step=100,
        ramp_steps=1000,
        ramp_schedule="linear",
    )
    sched = EndgameResetMixScheduler.from_jsonl(jsonl_path, config=cfg)
    assert sched.active_count == 2
    assert {s.record_id for s in sched.samples} == {"ok_lethal", "coach_001"}
    assert {s.category for s in sched.samples} == {"MISSED_LETHAL", "COMBO_ORDER_ERROR"}
    assert sched.filtered_abstained == 2
    assert sched.filtered_ineligible == 1
    assert normalize_macro_category("MISSED_LETHAL_COMBO") == "MISSED_LETHAL"
    assert normalize_macro_category("sequencing_error") == "COMBO_ORDER_ERROR"

    # 线性爬坡：step <= 100 为 0.0，中点 600 为 0.075，终点 >= 1100 锁在 0.15。
    assert sched.mix_prob_at(0) == pytest.approx(0.0)
    assert sched.mix_prob_at(100) == pytest.approx(0.0)
    assert sched.mix_prob_at(600) == pytest.approx(0.075)
    assert sched.mix_prob_at(1100) == pytest.approx(0.15)
    assert sched.mix_prob_at(5000) == pytest.approx(0.15)

    # 余弦爬坡同样平滑单调。
    cos_sched = EndgameResetMixScheduler(
        sched.samples,
        config=EndgameCurriculumConfig(mix_prob_start=0.0, mix_prob_end=0.20, ramp_steps=100, ramp_schedule="cosine"),
    )
    probs = [cos_sched.mix_prob_at(s) for s in (0, 25, 50, 75, 100)]
    assert probs[0] == pytest.approx(0.0)
    assert probs[2] == pytest.approx(0.10)
    assert probs[4] == pytest.approx(0.20)
    assert all(a < b for a, b in zip(probs, probs[1:], strict=False))

    # 空池安全返回 0.0 混合比例，全部走常规开局。
    empty_sched = EndgameResetMixScheduler(config=cfg)
    assert empty_sched.mix_prob_at(5000) == 0.0
    plans = empty_sched.plan_slot_resets([0, 1, 2], step=5000, rng=random.Random(1))
    assert all(p.mode == "standard" and p.sample is None and p.reset_spec is None for p in plans)


def test_eight_category_balancing_and_online_prioritized_mastery_floor():
    """验证 8 类逆频均衡防止高频大类淹没稀缺斩杀/组合技，及在线 EMA 困难度优先采样与 >=90% 掌握保底"""
    # 构造 50 道高频「战场过度投入」vs 2 道稀缺「错过斩杀」vs 2 道稀缺「组合技顺序错误」。
    samples = [
        EndgameSample.from_dict(_raw_row(f"oc_{i}", category="BATTLEFIELD_OVERCOMMIT", series_id=f"s_oc_{i}"))
        for i in range(50)
    ]
    samples.extend(
        EndgameSample.from_dict(_raw_row(f"lt_{i}", category="MISSED_LETHAL_DIRECT", series_id=f"s_lt_{i}"))
        for i in range(2)
    )
    samples.extend(
        EndgameSample.from_dict(_raw_row(f"co_{i}", category="COMBO_ORDER_ERROR", series_id=f"s_co_{i}"))
        for i in range(2)
    )

    cfg = EndgameCurriculumConfig(
        mix_prob_start=0.15,
        mix_prob_end=0.15,
        ramp_steps=0,
        category_balance_alpha=1.0,
        ema_decay=0.80,
        mastery_threshold=0.90,
        mastery_min_visits=3,
        mastery_floor_multiplier=0.15,
    )
    sched = EndgameResetMixScheduler(samples, config=cfg)

    # 1) 初始全题 EMA 均为 0.5：尽管条数 50:2:2，三大激活类总抽样质量必须精确 1/3 : 1/3 : 1/3。
    m0 = sched.summary_metrics(step=0)
    for cat in ("BATTLEFIELD_OVERCOMMIT", "MISSED_LETHAL", "COMBO_ORDER_ERROR"):
        assert m0["by_category"][cat]["sampling_mass"] == pytest.approx(1.0 / 3.0, abs=1e-5)

    # 2) 在线反馈：lt_0 连续失败（0%），lt_1 连续通过 5 次达到 >=90% 掌握门槛。
    sched.record_outcomes([("lt_0", False), ("lt_0", False), ("lt_0", False)])
    sched.record_outcomes([("lt_1", True), ("lt_1", True), ("lt_1", True), ("lt_1", True), ("lt_1", True)])
    assert not sched.is_mastered("lt_0")
    assert sched.is_mastered("lt_1")

    dist_samples, dist_probs = sched.sampling_distribution()
    prob_map = {s.record_id: p for s, p in zip(dist_samples, dist_probs, strict=True)}
    # 常错题 lt_0 权重必须显著高于已掌握题 lt_1（> 50 倍），且 lt_1 严格大于 0 保底防遗忘。
    assert prob_map["lt_0"] > prob_map["lt_1"] * 50.0
    assert prob_map["lt_1"] > 0.0

    # 若已掌握题 lt_1 后续发生策略退化连续出错，EMA 回落并自动解除掌握、重新拉高权重。
    sched.record_outcomes([("lt_1", False), ("lt_1", False)])
    assert not sched.is_mastered("lt_1")
    _, probs_after = sched.sampling_distribution()
    prob_map_after = {s.record_id: p for s, p in zip(dist_samples, probs_after, strict=True)}
    assert prob_map_after["lt_1"] > prob_map["lt_1"] * 10.0


def test_slot_reset_plans_summary_metrics_and_state_roundtrip():
    """验证逐槽重置计划比例、summary.json 8 类掌握曲线字典与断点 state_dict 往返一致"""
    samples = [
        EndgameSample.from_dict(_raw_row(f"cat_{idx}", category=cat, series_id=f"ser_{idx}"))
        for idx, cat in enumerate(DEFAULT_TACTICAL_CATEGORIES)
        if cat != "MULLIGAN_ERROR"
    ]
    cfg = EndgameCurriculumConfig(
        mix_prob_start=0.0,
        mix_prob_end=0.20,
        ramp_steps=100,
        mastery_min_visits=2,
        mastery_threshold=0.90,
    )
    sched = EndgameResetMixScheduler(samples, config=cfg)
    rng = random.Random(20261225)

    # 在终点 step=100（mix_prob=0.20）批量派发 2,000 个槽重置，经验残局占比应落在 20% ± 3%。
    plans = sched.plan_slot_resets(list(range(2000)), step=100, rng=rng)
    assert len(plans) == 2000
    endgame_plans = [p for p in plans if p.mode == "endgame"]
    emp_ratio = len(endgame_plans) / 2000.0
    assert 0.17 <= emp_ratio <= 0.23
    for plan in endgame_plans[:10]:
        assert plan.sample is not None and plan.reset_spec is not None
        assert plan.reset_spec["record_id"] == plan.sample.record_id
        assert plan.reset_spec["deck0"] == "manila-09"
        assert plan.reset_spec["action_prefix"] == [[[1, 0, 0, 0]], [[2, 1, 0, 0]]]

    # 模拟第 0 类已掌握、第 1 类未掌握，验证 summary_metrics 可完整 JSON 序列化并追踪 8 类曲线。
    sched.record_outcomes([(samples[0].record_id, True), (samples[0].record_id, True)])
    sched.record_outcomes([(samples[1].record_id, False), (samples[1].record_id, False)])
    summary = sched.summary_metrics(step=100)
    dumped = json.dumps(summary, ensure_ascii=False)
    assert json.loads(dumped)["current_mix_prob"] == pytest.approx(0.20)
    assert set(DEFAULT_TACTICAL_CATEGORIES).issubset(summary["by_category"].keys())
    assert summary["overall_mastered_count"] == 1
    assert summary["by_category"][samples[0].category]["mastered_ratio"] == pytest.approx(1.0)
    assert summary["by_category"][samples[1].category]["mean_ema_pass_rate"] == pytest.approx(0.0)

    # 断点 state_dict -> load_state_dict 完整恢复所有在线统计。
    saved = sched.state_dict()
    restored = EndgameResetMixScheduler(samples, config=cfg)
    restored.load_state_dict(saved)
    assert restored.summary_metrics(step=100) == summary
    assert restored.sampling_distribution()[1] == pytest.approx(sched.sampling_distribution()[1])
