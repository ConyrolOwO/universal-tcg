"""8 类战略错题自动挖矿、四重统计弃权判据与人类创新盲区课程单元测试"""

from __future__ import annotations

import numpy as np
import pytest

from tcg_ai.games.riftbound.evaluation.error_miner import (
    VERB_ACTIVATE1,
    VERB_ATTACK,
    VERB_CHOOSE_ORDER,
    VERB_END_TURN,
    VERB_MOVE,
    VERB_MULLIGAN_SWAP,
    VERB_PASS,
    VERB_PLAY,
    VERB_RESOURCE_RECYCLE,
    AbstentionConfig,
    AbstentionVerdict,
    BlunderBankDeduplicator,
    BlunderCategory,
    BlunderSeverity,
    DecisionFeatureSnapshot,
    PairedWorldComparison,
    RegretCurriculumTracker,
    classify_strategic_blunder,
    compute_regret_curriculum_weights,
    evaluate_abstention,
    evaluate_human_innovation_slice,
    split_series_train_holdout,
)


def _trans28(**overrides: float) -> list[float]:
    vec = [0.0] * 28
    for idx_str, val in overrides.items():
        vec[int(idx_str.removeprefix("d"))] = float(val)
    return vec


def _clear_paired(best_mean: float = 0.72, played_mean: float = 0.44, n_worlds: int = 16) -> PairedWorldComparison:
    """构造跨世界方差大但配对差稳定显著的 CRN 样本"""
    offsets = np.linspace(-0.22, 0.22, n_worlds)
    q_best = np.clip(best_mean + offsets, 0.0, 1.0).tolist()
    q_played = np.clip(played_mean + offsets, 0.0, 1.0).tolist()
    return PairedWorldComparison(q_best_worlds=q_best, q_played_worlds=q_played, v_pub=best_mean)


# ============================================================================
# 一、四重统计弃权判据边界测试
# ============================================================================


def test_abstention_confident_better_separates_aleatoric_world_variance():
    """跨暗手世界胜率本身波动极大，但同世界配对差稳定显著时应判定 CONFIDENT_BETTER"""
    # 模拟“对手有无反制使两招胜率在 20%–85% 大幅波动”，但每个世界内推荐动作稳定多赢 +22%。
    q_played = [0.18, 0.62, 0.24, 0.68, 0.20, 0.64, 0.28, 0.66, 0.22, 0.65, 0.25, 0.60]
    q_best = [p + 0.22 for p in q_played]
    report = evaluate_abstention(PairedWorldComparison(q_best_worlds=q_best, q_played_worlds=q_played, v_pub=0.65))

    assert report.verdict == AbstentionVerdict.CONFIDENT_BETTER
    assert report.is_abstained is False
    assert report.is_actionable is True
    assert report.world_std_played > 0.20  # 暗手随机方差很大
    assert report.paired_std < 1e-9  # 配对决策比较方差几乎为零
    assert report.ci95_low >= 0.20
    assert report.training_label_weight == 1.0


def test_abstention_gate1_close_margin_ci_crosses_zero():
    """配对均值接近且 95% 区间跨零时触发 ABSTAIN_CLOSE_MARGIN 且训练标签权重归零"""
    q_best = [0.55, 0.48, 0.52, 0.49, 0.54, 0.47, 0.51, 0.50, 0.53, 0.46, 0.52, 0.49]
    q_played = [0.52, 0.51, 0.50, 0.52, 0.51, 0.50, 0.49, 0.52, 0.50, 0.49, 0.51, 0.50]
    report = evaluate_abstention(PairedWorldComparison(q_best_worlds=q_best, q_played_worlds=q_played))

    assert report.verdict == AbstentionVerdict.ABSTAIN_CLOSE_MARGIN
    assert report.is_abstained is True
    assert report.is_actionable is False
    assert report.ci95_low <= 0.0
    assert report.training_label_weight == 0.0
    assert report.recommend_rl_reset is False


def test_abstention_gate2_hidden_sensitive_high_flip_and_iqr():
    """跨暗手世界反转率 > 35% 且 IQR > 0.30 时触发 ABSTAIN_HIDDEN_SENSITIVE，且推荐送入 RL 重置"""
    # 7 个世界里最优招大胜 +0.42，5 个暗手世界里原招反胜 -0.24（反转率 5/12=41.7% > 35%，IQR=0.66 > 0.30）。
    q_played = [0.35] * 7 + [0.72] * 5
    q_best = [0.77] * 7 + [0.48] * 5
    report = evaluate_abstention(PairedWorldComparison(q_best_worlds=q_best, q_played_worlds=q_played))

    assert report.verdict == AbstentionVerdict.ABSTAIN_HIDDEN_SENSITIVE
    assert report.is_abstained is True
    assert report.flip_rate == pytest.approx(5.0 / 12.0)
    assert report.iqr_diff > 0.30
    assert report.training_label_weight == 0.0
    assert report.recommend_rl_reset is True


def test_abstention_gate3_policy_dependent_dual_checkpoint_and_vpub_gap():
    """双检查点显著反号或 V_pub 与续演均值偏差过大时触发 ABSTAIN_POLICY_DEPENDENT"""
    # 3a. 双独立检查点符号相反且各自显著。
    q_best_1 = [0.72] * 12
    q_played_1 = [0.50] * 12
    q_best_2 = [0.40] * 12
    q_played_2 = [0.64] * 12
    report_dual = evaluate_abstention(
        PairedWorldComparison(
            q_best_worlds=q_best_1,
            q_played_worlds=q_played_1,
            secondary_q_best_worlds=q_best_2,
            secondary_q_played_worlds=q_played_2,
        )
    )
    assert report_dual.verdict == AbstentionVerdict.ABSTAIN_POLICY_DEPENDENT
    assert report_dual.secondary_conflict is True
    assert report_dual.training_label_weight == 0.0
    assert report_dual.recommend_rl_reset is True

    # 3b. 公开价值头估计 0.25，但真实续演均值达 0.72（偏差 0.47 > 0.25）。
    report_gap = evaluate_abstention(
        PairedWorldComparison(q_best_worlds=[0.72] * 12, q_played_worlds=[0.48] * 12, v_pub=0.25)
    )
    assert report_gap.verdict == AbstentionVerdict.ABSTAIN_POLICY_DEPENDENT
    assert report_gap.value_rollout_gap == pytest.approx(0.47)
    assert report_gap.training_label_weight == 0.0


def test_abstention_gate4_ood_deck_low_ess_and_zero_hypotheses():
    """闭表世界权重 ESS/W < 0.30 或兼容构筑假设数为 0 时触发 ABSTAIN_OOD_DECK"""
    # 10 个世界中仅第 0 个世界占 0.96 权重 -> ESS ≈ 1.08, ESS/W ≈ 0.108 < 0.30。
    collapsed_weights = [0.96] + [0.04 / 9.0] * 9
    report_ess = evaluate_abstention(
        PairedWorldComparison(
            q_best_worlds=[0.75] * 10,
            q_played_worlds=[0.45] * 10,
            world_weights=collapsed_weights,
        )
    )
    assert report_ess.verdict == AbstentionVerdict.ABSTAIN_OOD_DECK
    assert report_ess.world_ess_ratio < 0.30
    assert report_ess.training_label_weight == 0.0
    assert report_ess.recommend_rl_reset is False

    report_zero = evaluate_abstention(
        PairedWorldComparison(
            q_best_worlds=[0.75] * 8,
            q_played_worlds=[0.45] * 8,
            compatible_hypotheses=0,
        )
    )
    assert report_zero.verdict == AbstentionVerdict.ABSTAIN_OOD_DECK


def test_abstention_slight_edge_and_two_stage_confirmation():
    """温和优势给出连续降权 SLIGHT_EDGE；提供独立确认组时拒绝初筛假阳性"""
    # 初筛貌似大胜，但独立确认组跨零 -> 必须按独立确认组弃权，防胜者诅咒。
    comp_curse = PairedWorldComparison(
        q_best_worlds=[0.80] * 8,
        q_played_worlds=[0.50] * 8,
        confirm_q_best_worlds=[0.52, 0.49, 0.51, 0.50, 0.48, 0.53, 0.50, 0.49],
        confirm_q_played_worlds=[0.50, 0.51, 0.50, 0.51, 0.50, 0.50, 0.51, 0.50],
    )
    assert evaluate_abstention(comp_curse).verdict == AbstentionVerdict.ABSTAIN_CLOSE_MARGIN

    # 温和但稳定的 +0.05 优势（低于 confident 0.06，但高于 min 0.04 且 CI > 0）-> SLIGHT_EDGE。
    comp_slight = PairedWorldComparison(
        q_best_worlds=[0.55 + 0.01 * (i % 3) for i in range(16)],
        q_played_worlds=[0.50 + 0.01 * (i % 3) for i in range(16)],
    )
    rep_slight = evaluate_abstention(comp_slight, cfg=AbstentionConfig(confident_effect_size=0.06))
    assert rep_slight.verdict == AbstentionVerdict.SLIGHT_EDGE
    assert 0.0 < rep_slight.training_label_weight < 1.0


# ============================================================================
# 二、8 类战略错题分类器全覆盖测试
# ============================================================================


def test_classify_all_eight_strategic_blunder_categories():
    """逐项验证 8 类战略错题（含 ①a/①b 细分）与三级严重度精准命中"""
    # ①a 错过直接斩杀
    res_1a = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g1",
            series_id="M0001",
            turn=7,
            step=80,
            actor=0,
            phase_tag="main",
            public_board_fingerprint="fp_1a",
            points_to_win_actor=1,
            played_verb=VERB_END_TURN,
            best_verb=VERB_MOVE,
            best_trans28=_trans28(d0=1.0),
        ),
        _clear_paired(0.95, 0.45),
    )
    assert res_1a.category == BlunderCategory.MISSED_LETHAL_DIRECT
    assert res_1a.severity == BlunderSeverity.BLUNDER
    assert res_1a.eligible_for_blunder_bank is True

    # ①b 错过两回合内组合斩杀
    res_1b = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g2",
            series_id="M0002",
            turn=8,
            step=92,
            actor=0,
            phase_tag="main",
            public_board_fingerprint="fp_1b",
            points_to_win_actor=2,
            played_verb=VERB_PLAY,
            best_verb=VERB_ACTIVATE1,
            best_win_within_2_turns_prob=0.94,
        ),
        _clear_paired(0.92, 0.50),
    )
    assert res_1b.category == BlunderCategory.MISSED_LETHAL_COMBO
    assert res_1b.severity == BlunderSeverity.BLUNDER

    # ② 未防对手斩杀
    res_2 = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g3",
            series_id="M0003",
            turn=7,
            step=75,
            actor=1,
            phase_tag="chain",
            public_board_fingerprint="fp_2",
            points_to_win_opp=1,
            is_chain_window=True,
            all_pass_opp_lethal=True,
            played_verb=VERB_PASS,
            best_verb=VERB_PLAY,
            opp_win_within_1_turn_after_played_prob=0.92,
        ),
        _clear_paired(0.62, 0.12),
    )
    assert res_2.category == BlunderCategory.UNDEFENDED_OPP_LETHAL
    assert res_2.severity == BlunderSeverity.BLUNDER

    # ③ 战场过度投入（对应视频第 5 回合全攻 vs 双留基地）
    res_3 = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g4",
            series_id="M0004",
            turn=5,
            step=48,
            actor=0,
            phase_tag="main",
            public_board_fingerprint="fp_3",
            played_verb=VERB_MOVE,
            best_verb=VERB_END_TURN,
            played_commits_to_battlefield=2,
            best_commits_to_battlefield=0,
            played_followup_own_unit_delta=-2.2,
            played_trans28=_trans28(d14=1.0, d19=0.10, d20=-0.35),
            best_trans28=_trans28(d19=0.45),
        ),
        _clear_paired(0.58, 0.44),
    )
    assert res_3.category == BlunderCategory.BATTLEFIELD_OVERCOMMIT
    assert res_3.severity == BlunderSeverity.MISTAKE

    # ④ 错误撤退与放弃占场
    res_4 = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g5",
            series_id="M0005",
            turn=6,
            step=61,
            actor=0,
            phase_tag="main",
            public_board_fingerprint="fp_4",
            occupied_battlefields=2,
            points_to_win_actor=3,
            played_verb=VERB_END_TURN,
            best_verb=VERB_MOVE,
            played_trans28=_trans28(d17=0.0, d2=0.0),
            best_trans28=_trans28(d17=0.5, d2=0.125),
        ),
        _clear_paired(0.68, 0.48),
    )
    assert res_4.category == BlunderCategory.BAD_RETREAT_OR_CONCEDE
    assert res_4.severity == BlunderSeverity.MISTAKE

    # ⑤ 留费与反制失误（5a 交锋窗口漏反制 + 5b 主阶段 tap-out 失留费）
    res_5a = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g6a",
            series_id="M0006",
            turn=6,
            step=58,
            actor=1,
            phase_tag="battle",
            public_board_fingerprint="fp_5a",
            is_showdown=True,
            played_verb=VERB_PASS,
            best_verb=VERB_PLAY,
        ),
        _clear_paired(0.70, 0.52),
    )
    assert res_5a.category == BlunderCategory.MANA_OR_COUNTER_MISPLAY

    res_5b = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g6b",
            series_id="M0006",
            turn=5,
            step=44,
            actor=0,
            phase_tag="main",
            public_board_fingerprint="fp_5b",
            has_instant_response_in_hand_or_hidden=True,
            min_reaction_cost=2,
            best_keeps_counter_response_next_turn=True,
            played_verb=VERB_PLAY,
            best_verb=VERB_END_TURN,
            played_trans28=_trans28(d19=1.0 / 12.0),
            best_trans28=_trans28(d19=3.0 / 12.0),
        ),
        _clear_paired(0.66, 0.50),
    )
    assert res_5b.category == BlunderCategory.MANA_OR_COUNTER_MISPLAY

    # ⑥ 组合技顺序错误（主阶段次序错 + 触发排序错）
    res_6a = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g7a",
            series_id="M0007",
            turn=6,
            step=64,
            actor=0,
            phase_tag="main",
            public_board_fingerprint="fp_6a",
            played_verb=VERB_ATTACK,
            best_verb=VERB_ACTIVATE1,
            played_action_in_best_pv_same_turn=True,
        ),
        _clear_paired(0.74, 0.56),
    )
    assert res_6a.category == BlunderCategory.COMBO_ORDER_ERROR

    res_6b = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g7b",
            series_id="M0007",
            turn=6,
            step=65,
            actor=0,
            phase_tag="trigger",
            public_board_fingerprint="fp_6b",
            played_verb=VERB_CHOOSE_ORDER,
            best_verb=VERB_CHOOSE_ORDER,
        ),
        _clear_paired(0.70, 0.52),
    )
    assert res_6b.category == BlunderCategory.COMBO_ORDER_ERROR

    # ⑦ 起手调度错误
    res_7 = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g8",
            series_id="M0008",
            turn=0,
            step=0,
            actor=0,
            phase_tag="mulligan",
            public_board_fingerprint="fp_7",
            played_verb=VERB_MULLIGAN_SWAP,
            best_verb=VERB_MULLIGAN_SWAP,
        ),
        _clear_paired(0.57, 0.47, n_worlds=32),
    )
    assert res_7.category == BlunderCategory.MULLIGAN_ERROR
    assert res_7.eligible_for_blunder_bank is True
    assert res_7.eligible_for_rl_reset is False  # 起手调度单列开局库，不进中盘快照槽

    # ⑧ 跨回合资源规划错误
    res_8 = classify_strategic_blunder(
        DecisionFeatureSnapshot(
            game_id="g9",
            series_id="M0009",
            turn=4,
            step=34,
            actor=0,
            phase_tag="main",
            public_board_fingerprint="fp_8",
            played_verb=VERB_RESOURCE_RECYCLE,
            best_verb=VERB_PLAY,
            uses_rune_recycle_or_ramp=True,
            short_term_vpub_gap_1turn=0.03,
            played_trans28=_trans28(d21=-0.25, d19=0.25),
            best_trans28=_trans28(d21=0.0, d19=0.35),
        ),
        _clear_paired(0.64, 0.49),
    )
    assert res_8.category == BlunderCategory.CROSS_TURN_RESOURCE_ERROR
    assert res_8.severity == BlunderSeverity.MISTAKE


def test_hopeless_position_and_abstained_position_rejected_from_blunder_bank():
    """无解烂局（如 16% vs 2%）与触发弃权的模糊局绝不标为错题"""
    snap = DecisionFeatureSnapshot(
        game_id="g_bad",
        series_id="M0010",
        turn=8,
        step=90,
        actor=0,
        phase_tag="main",
        public_board_fingerprint="fp_hopeless",
        played_verb=VERB_END_TURN,
        best_verb=VERB_MOVE,
        occupied_battlefields=1,
    )
    hopeless = classify_strategic_blunder(snap, _clear_paired(0.16, 0.02))
    assert hopeless.category is None
    assert hopeless.eligible_for_blunder_bank is False

    abstained = classify_strategic_blunder(
        snap,
        PairedWorldComparison(
            q_best_worlds=[0.52, 0.48, 0.51, 0.49, 0.53, 0.47, 0.50, 0.50],
            q_played_worlds=[0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
        ),
    )
    assert abstained.abstention.is_abstained is True
    assert abstained.category is None
    assert abstained.eligible_for_blunder_bank is False


# ============================================================================
# 三、防刷屏去重配额、85/15 隔离切分、人类创新盲区与动态遗憾重加权测试
# ============================================================================


def test_deduplicator_per_game_turn_gap_fingerprint_and_bucket_quota():
    """验证单局最多 2 题、最小间隔 >= 2 回合、指纹去重与分桶配额 <= 3%"""

    def make_item(
        game_id: str,
        turn: int,
        fp: str,
        legend: str = "yi_vs_riven",
        best_q: float = 0.68,
        played_q: float = 0.46,
    ):
        snap = DecisionFeatureSnapshot(
            game_id=game_id,
            series_id=f"S_{game_id}",
            turn=turn,
            step=turn * 10,
            actor=0,
            phase_tag="main",
            public_board_fingerprint=fp,
            legend_pair=legend,
            occupied_battlefields=1,
            played_verb=VERB_END_TURN,
            best_verb=VERB_MOVE,
            best_trans28=_trans28(d17=0.5),
        )
        return classify_strategic_blunder(snap, _clear_paired(best_q, played_q))

    # 目标容量 100、单桶上限 3% -> 每桶硬上限为 3。
    dedup = BlunderBankDeduplicator(target_capacity=100, max_per_game=2, min_turn_gap=2, max_bucket_share=0.03)
    assert dedup.max_per_bucket == 3

    items = [
        # 同一局 gA 给更高胜率差确保优先排序：回合 5 入选，回合 6（间隔 1 被拒），
        # 回合 7（间隔 2 入选），回合 10（超出单局上限 2 被拒）。
        make_item("gA", 5, "fp_a5", "k_vs_r", best_q=0.76, played_q=0.46),
        make_item("gA", 6, "fp_a6", "k_vs_r", best_q=0.76, played_q=0.46),
        make_item("gA", 7, "fp_a7", "k_vs_r", best_q=0.76, played_q=0.46),
        make_item("gA", 10, "fp_a10", "k_vs_r", best_q=0.76, played_q=0.46),
        # 重复指纹应被过滤。
        make_item("gB", 5, "fp_a5", "k_vs_r", best_q=0.70, played_q=0.46),
        # 同桶 (BAD_RETREAT_OR_CONCEDE, k_vs_r, t5_7) 已有 2 条（gA t5/t7），再补 2 条时仅第 1 条过桶上限 3。
        make_item("gC", 6, "fp_c6", "k_vs_r", best_q=0.69, played_q=0.46),
        make_item("gD", 6, "fp_d6", "k_vs_r", best_q=0.68, played_q=0.46),
        # 不同对阵桶正常入选。
        make_item("gE", 6, "fp_e6", "fiora_vs_morde", best_q=0.68, played_q=0.46),
    ]
    kept = dedup.select(items)
    kept_fps = [x.snapshot.public_board_fingerprint for x in kept]
    assert kept_fps == ["fp_a5", "fp_a7", "fp_c6", "fp_e6"]


def test_series_85_15_deterministic_zero_leak_split():
    """同一 BO3 series 恒定落入同一划分，大样本比例逼近 85/15"""
    for sid in ("M00001", "M00123", "M09999"):
        first = split_series_train_holdout(sid)
        assert all(split_series_train_holdout(sid) == first for _ in range(5))

    splits = [split_series_train_holdout(f"M{i:05d}") for i in range(4000)]
    holdout_rate = splits.count("holdout") / len(splits)
    assert 0.13 <= holdout_rate <= 0.17


def test_human_innovation_anti_confirmation_bias_and_3x_weight():
    """主网盲目自信（V_pub=0.86）但人类冷门走法（pi=0.03）配对反超 +0.16 时应获 3× 权重"""
    comp = PairedWorldComparison(
        q_best_worlds=[0.66 + 0.02 * (i % 4) for i in range(16)],
        q_played_worlds=[0.50 + 0.02 * (i % 4) for i in range(16)],
        v_pub=0.86,  # 常规 [0.30, 0.70] 会漏掉，反确认偏误 [0.08, 0.92] 必须捞回
    )
    res = evaluate_human_innovation_slice(0.03, comp)
    assert res.is_human_innovation is True
    assert res.pool_weight == pytest.approx(3.0)
    assert res.human_q_gain >= 0.15

    # 主网本来就会选的高先验走法（pi=0.45）不记作创新盲区。
    res_common = evaluate_human_innovation_slice(0.45, comp)
    assert res_common.is_human_innovation is False
    assert res_common.pool_weight < 3.0

    # 极端必死局（V_pub=0.02）拒绝入池。
    comp_dead = PairedWorldComparison(q_best_worlds=[0.20] * 12, q_played_worlds=[0.05] * 12, v_pub=0.02)
    res_dead = evaluate_human_innovation_slice(0.02, comp_dead)
    assert res_dead.is_human_innovation is False
    assert res_dead.pool_weight == 0.0


def test_regret_curriculum_weights_formula_and_ema_tracker():
    """验证动态遗憾重加权公式单调性、防遗忘地板 0.20 与在线 EMA 追踪器"""
    weights = compute_regret_curriculum_weights(
        value_abs_errors=[0.01, 0.45, 0.01],
        winrates=[0.99, 0.50, 0.01],
    )
    assert weights.sum() == pytest.approx(1.0)
    # 高误差+焦灼局（索引 1）权重最高；已学会的极化局（索引 0/2）受 0.20 地板保护不归零。
    assert weights[1] > weights[0]
    assert weights[0] == pytest.approx(weights[2])
    expected_mid = max(0.20, (0.45 + 0.05) * np.sqrt(0.5 * 0.5 + 0.02))
    expected_floor = 0.20
    assert weights[1] / weights[0] == pytest.approx(expected_mid / expected_floor, rel=1e-6)

    tracker = RegretCurriculumTracker(["easy", "hard", "human_blindspot"], base_multipliers=[1.0, 1.0, 3.0])
    for _ in range(15):
        tracker.update("easy", outcome=1.0, v_pub=0.99)
        tracker.update("hard", outcome=0.0, v_pub=0.65)
        tracker.update("human_blindspot", outcome=1.0, v_pub=0.45)
    probs = tracker.sampling_probs()
    assert probs.sum() == pytest.approx(1.0)
    assert probs[2] > probs[1] > probs[0] > 0.0
