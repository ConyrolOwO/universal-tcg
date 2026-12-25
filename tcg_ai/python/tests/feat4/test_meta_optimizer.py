"""符文战场 P3 环境针对性构筑排序、防操作偏差强度标定与 BO3 8 张备牌求解器回归测试。"""

from __future__ import annotations

import json

import pytest

import tcg_ai.games.riftbound.specialization.meta_optimizer as meta_opt_mod
from tcg_ai.games.riftbound.specialization.archetype_router import (
    DeckListSpec,
    PilotBiasRiskScorer,
    PilotBiasRiskTier,
    bo3_match_winrate,
)
from tcg_ai.games.riftbound.specialization.meta_optimizer import (
    CandidateDeckProfile,
    CardMarginalEffect,
    MetaDeckOptimizer,
    MetaOptimizerConfig,
    MetaTarget,
    calibrate_deck_strength,
    optimize_sideboard_plan,
    run_smoke_demo,
)


def _deck(
    deck_id: str,
    main: dict[str, int],
    *,
    legend: str = "riftbound:leg-0",
    chosen_champion: str = "riftbound:champ-0",
    sideboard: dict[str, int] | None = None,
) -> DeckListSpec:
    return DeckListSpec(
        deck_id=deck_id,
        legend=legend,
        chosen_champion=chosen_champion,
        main_counts=main,
        sideboard=sideboard or {},
    )


def test_calibrate_deck_strength_anti_pilot_bias_and_ci():
    """验证去混淆强度标定：已标定构筑收窄误差，未标定 HIGH 风险构筑自动放大潜能上界并防误淘汰"""
    targets = [
        MetaTarget("meta-a", 0.5),
        MetaTarget("meta-b", 0.3),
        MetaTarget("meta-c", 0.2),
    ]
    train_ref = [_deck("ref-1", {f"riftbound:known_{i}": 3 for i in range(13)})]
    scorer = PilotBiasRiskScorer(train_ref)

    unseen_deck = _deck("unseen-combo", {f"riftbound:new_{i}": 3 for i in range(13)}, legend="riftbound:leg-new")
    bias_high = scorer.score(unseen_deck)
    assert bias_high.tier is PilotBiasRiskTier.HIGH

    # 1) 仅提供冻结胜率 + HIGH 风险 -> 保持点估计诚实，但放宽 potential_ceiling 并置位防误淘汰。
    cal_frozen = calibrate_deck_strength(
        unseen_deck.deck_id,
        {"meta-a": 0.48, "meta-b": 0.46, "meta-c": 0.50},
        targets,
        games_per_matchup={"meta-a": 100, "meta-b": 100, "meta-c": 100},
        pilot_bias=bias_high,
    )
    assert cal_frozen.is_tta_calibrated is False
    assert cal_frozen.needs_tta_before_pruning is True
    assert cal_frozen.delta_proficiency == pytest.approx(0.0)
    assert cal_frozen.raw_expected_winrate == pytest.approx(0.5 * 0.48 + 0.3 * 0.46 + 0.2 * 0.50, abs=1e-6)
    assert cal_frozen.pilot_bias_uncertainty >= 0.06
    assert cal_frozen.potential_ceiling > cal_frozen.calibrated_expected_winrate + 0.08

    # 2) 提供 TTA / 搜索标定胜率 -> 使用适应后胜率，显著收窄认知不确定度并关闭未标定告警。
    cal_adapted = calibrate_deck_strength(
        unseen_deck.deck_id,
        {"meta-a": 0.48, "meta-b": 0.46, "meta-c": 0.50},
        targets,
        adapted_winrates={"meta-a": 0.60, "meta-b": 0.58, "meta-c": 0.55},
        games_per_matchup={"meta-a": 400, "meta-b": 400, "meta-c": 400},
        pilot_bias=bias_high,
    )
    assert cal_adapted.is_tta_calibrated is True
    assert cal_adapted.needs_tta_before_pruning is False
    assert cal_adapted.delta_proficiency > 0.10
    assert cal_adapted.pilot_bias_uncertainty < cal_frozen.pilot_bias_uncertainty
    assert cal_adapted.stat_se < cal_frozen.stat_se

    # 3) 缺少对阵胜率硬报错。
    with pytest.raises(ValueError, match="missing raw_winrate"):
        calibrate_deck_strength("broken", {"meta-a": 0.5}, targets)


def test_optimize_sideboard_plan_conservation_caps_diminishing_and_uncertainty():
    """验证 8 张备牌求解器的张数守恒、同名 3 张上限、不自换、边际递减与不确定度保守抑制"""
    main = {
        "riftbound:core-a": 3,
        "riftbound:core-b": 3,
        "riftbound:flex-c": 2,  # 备牌另有 2 张，换入最多 1 张即达 3 张上限
        "riftbound:dead-d": 3,
        "riftbound:dead-e": 2,
    }
    sb = {
        "riftbound:sb-counter": 3,
        "riftbound:sb-wipe": 2,
        "riftbound:flex-c": 2,
        "riftbound:sb-noisy": 1,
    }
    assert sum(sb.values()) == 8
    my_deck = _deck("my-control", main, chosen_champion="riftbound:champ-x", sideboard=sb)

    effects = {
        "riftbound:sb-counter": CardMarginalEffect(
            "riftbound:sb-counter", 0.032, uncertainty=0.004, role_tag="counter"
        ),
        "riftbound:sb-wipe": CardMarginalEffect("riftbound:sb-wipe", 0.026, uncertainty=0.004, role_tag="sweeper"),
        "riftbound:flex-c": CardMarginalEffect("riftbound:flex-c", 0.022, uncertainty=0.002, role_tag="flex"),
        # 噪音极高的备牌：原始 +0.020 但 uncertainty=0.060，保守惩罚后为负值，不得换入。
        "riftbound:sb-noisy": CardMarginalEffect("riftbound:sb-noisy", 0.020, uncertainty=0.060, role_tag="noisy"),
        "riftbound:core-a": CardMarginalEffect("riftbound:core-a", 0.045, uncertainty=0.002, role_tag="core"),
        "riftbound:core-b": CardMarginalEffect("riftbound:core-b", 0.040, uncertainty=0.002, role_tag="core"),
        "riftbound:dead-d": CardMarginalEffect("riftbound:dead-d", -0.020, uncertainty=0.003, role_tag="dead"),
        "riftbound:dead-e": CardMarginalEffect("riftbound:dead-e", -0.015, uncertainty=0.003, role_tag="dead"),
    }

    plan = optimize_sideboard_plan(my_deck, "opp-combo", 0.45, effects, uncertainty_penalty=0.5)
    assert plan.swap_count == sum(plan.in_cards.values()) == sum(plan.out_cards.values())
    assert 1 <= plan.swap_count <= 8
    # 张数严格守恒。
    assert sum(plan.post_board_main_counts.values()) == sum(main.values())
    assert sum(plan.remaining_sideboard_counts.values()) == sum(sb.values())
    # 不得将同一张牌既换入又换出，且任意单卡主牌上限 <= 3。
    assert set(plan.in_cards).isdisjoint(plan.out_cards)
    assert all(cnt <= 3 for cnt in plan.post_board_main_counts.values())
    # flex-c 原主牌已有 2 张，最多换入 1 张；高不确定度 sb-noisy 不得换入；高价值 core-a/b 不得被换出。
    assert plan.in_cards.get("riftbound:flex-c", 0) <= 1
    assert "riftbound:sb-noisy" not in plan.in_cards
    assert "riftbound:core-a" not in plan.out_cards and "riftbound:core-b" not in plan.out_cards
    # 死牌 dead-d（3 张）与 dead-e（2 张）应被全部换出。
    assert plan.out_cards.get("riftbound:dead-d", 0) == 3
    assert plan.out_cards.get("riftbound:dead-e", 0) == 2
    # 换备后 BO3 大场胜率严格高于不换备基线且与解析公式一致。
    assert plan.expected_post_sb_winrate > plan.g1_winrate
    assert plan.expected_bo3_match_winrate == pytest.approx(
        bo3_match_winrate(plan.g1_winrate, plan.expected_post_sb_winrate), abs=1e-6
    )
    assert plan.expected_bo3_gain > 0.0

    # 关闭不确定度惩罚时，sb-noisy 可被纳入考虑（对比验证不确定度机制生效）。
    effects_noisy_only = {
        "riftbound:sb-noisy": CardMarginalEffect("riftbound:sb-noisy", 0.020, uncertainty=0.060),
        "riftbound:dead-e": CardMarginalEffect("riftbound:dead-e", -0.005, uncertainty=0.001),
    }
    tiny_deck = _deck("tiny", {"riftbound:dead-e": 2}, sideboard={"riftbound:sb-noisy": 1})
    p_cons = optimize_sideboard_plan(tiny_deck, "opp", 0.50, effects_noisy_only, uncertainty_penalty=0.5)
    p_risk = optimize_sideboard_plan(tiny_deck, "opp", 0.50, effects_noisy_only, uncertainty_penalty=0.0)
    assert p_cons.swap_count == 0
    assert p_risk.swap_count == 1 and p_risk.in_cards == {"riftbound:sb-noisy": 1}

    # 备牌超过 8 张硬报错。
    illegal_sb_deck = _deck("bad-sb", main, sideboard={"riftbound:a": 3, "riftbound:b": 3, "riftbound:c": 3})
    with pytest.raises(ValueError, match="exceeds max_sideboard_size=8"):
        optimize_sideboard_plan(illegal_sb_deck, "opp", 0.50, {})


def test_meta_deck_optimizer_ranking_reversal_robustness_and_protection():
    """验证环境针对排序：榜首反转检测、极端劣势对阵 DRO/CVaR 惩罚、未标定高风险保护与显式 Post-SB 覆盖"""
    targets = [
        MetaTarget("meta-1", 0.30),
        MetaTarget("meta-2", 0.25),
        MetaTarget("meta-3", 0.20),
        MetaTarget("meta-4", 0.15),
        MetaTarget("meta-5", 0.10),
    ]
    mids = [t.deck_id for t in targets]

    known_main = {f"riftbound:k_{i}": 3 for i in range(13)}
    sb = {"riftbound:sb_1": 3, "riftbound:sb_2": 3, "riftbound:sb_3": 2}
    scorer = PilotBiasRiskScorer([_deck("train-ref", known_main)])

    # 候选 1：低操作门槛稳健中速（冻结 53.6%，适应 54.0%）。
    c_mid = CandidateDeckProfile(
        deck=_deck("cand-mid", known_main, sideboard=sb),
        raw_g1_winrates=dict(zip(mids, [0.54, 0.54, 0.53, 0.53, 0.54], strict=True)),
        adapted_g1_winrates=dict(zip(mids, [0.54, 0.54, 0.54, 0.54, 0.54], strict=True)),
        explicit_post_sb_winrates=dict(zip(mids, [0.55, 0.55, 0.54, 0.54, 0.55], strict=True)),
        games_per_matchup=dict.fromkeys(mids, 200),
        ood_winrate=0.53,
    )
    # 候选 2：高操作门槛组合技（冻结被低估到 47.0%，TTA 标定后 58.6% 且备牌强势 -> 应夺得 #1 且触发反转）。
    c_combo = CandidateDeckProfile(
        deck=_deck("cand-combo", known_main, sideboard=sb),
        raw_g1_winrates=dict(zip(mids, [0.47, 0.46, 0.48, 0.47, 0.47], strict=True)),
        adapted_g1_winrates=dict(zip(mids, [0.59, 0.58, 0.58, 0.59, 0.59], strict=True)),
        explicit_post_sb_winrates=dict(zip(mids, [0.63, 0.62, 0.60, 0.62, 0.61], strict=True)),
        games_per_matchup=dict.fromkeys(mids, 200),
        ood_winrate=0.55,
    )
    # 候选 3：偏科极端卡组（均值同 54.0%，但对 meta-5 只有 22% 惨败 -> DRO/CVaR/最差对阵显著拉低排名）。
    c_polar = CandidateDeckProfile(
        deck=_deck("cand-polarized", known_main, sideboard=sb),
        raw_g1_winrates=dict(zip(mids, [0.62, 0.60, 0.56, 0.52, 0.22], strict=True)),
        adapted_g1_winrates=dict(zip(mids, [0.62, 0.60, 0.56, 0.52, 0.22], strict=True)),
        explicit_post_sb_winrates=dict(zip(mids, [0.62, 0.60, 0.56, 0.52, 0.24], strict=True)),
        games_per_matchup=dict.fromkeys(mids, 200),
        ood_winrate=0.53,
    )
    # 候选 4：未见传奇未标定卡组（冻结 50%，未做 TTA -> 应进入 protected_candidates 禁止直接淘汰）。
    c_rogue = CandidateDeckProfile(
        deck=_deck("cand-unseen-rogue", {f"riftbound:u_{i}": 3 for i in range(13)}, legend="riftbound:u-leg"),
        raw_g1_winrates=dict(zip(mids, [0.51, 0.50, 0.50, 0.51, 0.50], strict=True)),
        adapted_g1_winrates=None,
        games_per_matchup=dict.fromkeys(mids, 40),
        ood_winrate=0.50,
    )

    optimizer = MetaDeckOptimizer(
        targets, config=MetaOptimizerConfig(dro_rho=0.20, cvar_alpha=0.25), risk_scorer=scorer
    )
    summary = optimizer.rank_candidates([c_mid, c_combo, c_polar, c_rogue])

    assert summary.pilot_bias_rank_reversal is True
    assert summary.ranked_candidates[0].deck_id == "cand-combo"
    assert summary.ranked_candidates[0].rank == 1

    by_id = {r.deck_id: r for r in summary.ranked_candidates}
    # 稳健中速的鲁棒保底与综合分必须高于均值相近但存在 22% 死穴的偏科卡组。
    assert by_id["cand-mid"].robust_floor_score > by_id["cand-polarized"].robust_floor_score
    assert by_id["cand-mid"].composite_score > by_id["cand-polarized"].composite_score
    assert by_id["cand-polarized"].worst_bo3_matchup_id == "meta-5"
    # 未见传奇未标定构筑受保护。
    assert "cand-unseen-rogue" in summary.protected_candidates

    md = summary.format_markdown_report()
    assert "cand-combo" in md and "cand-unseen-rogue" in md
    payload = summary.to_dict()
    assert len(payload["ranked_candidates"]) == 4


def test_meta_optimizer_smoke_demo_and_cli(tmp_path, capsys):
    """验证 --smoke 端到端离线演练（基于真实 36 套赛事构筑模拟 6 套主流环境）与 JSON 导出"""
    summary = run_smoke_demo()
    assert len(summary.meta_shares) == 6
    assert sum(summary.meta_shares.values()) == pytest.approx(1.0, abs=1e-9)
    assert summary.pilot_bias_rank_reversal is True
    assert summary.ranked_candidates[0].deck_id == "cand-kennen-combo-tuned"
    assert "cand-unseen-rogue-uncalibrated" in summary.protected_candidates

    for res in summary.ranked_candidates:
        for plan in res.sideboard_plans.values():
            assert 0 <= plan.swap_count <= 8
            assert sum(plan.in_cards.values()) == sum(plan.out_cards.values()) == plan.swap_count
            assert plan.expected_bo3_gain >= 0.0

    out_json = tmp_path / "smoke_meta.json"
    meta_opt_mod.main(["--smoke", "--out-json", str(out_json)])
    captured = capsys.readouterr()
    assert "环境针对性构筑排序与 BO3 换备评估" in captured.out
    assert out_json.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["ranked_candidates"][0]["deck_id"] == "cand-kennen-combo-tuned"
