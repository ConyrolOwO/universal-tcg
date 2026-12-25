r"""符文战场 P3 环境针对性构筑排序与 BO3 换备联合优化器（去 AI 操作偏差版）

设计目标（衔接 `archetype_router.py` 与视频 10:30 环境针对构筑思路）：
1. **防操作偏差强度标定（`calibrate_deck_strength`）**：结合冻结通用主网初筛胜率、TTA / LoRA Soup
   / 搜索适应后胜率与 `PilotBiasRiskScorer` 风险档位，同时输出点估计、统计 + 认知置信区间与
   `needs_tta_before_pruning` 保护标记，防止“AI 自身不擅长操作复杂构筑而错误淘汰强卡组”。
2. **单对局 BO3 8 张备牌精确求解器（`optimize_sideboard_plan`）**：在满足 8 张备牌上限、主牌总张数
   严格 1-for-1 守恒、单卡上限（3 张）与不自换约束下，引入边际递减与显式不确定度惩罚，给出最优
   `in_cards / out_cards` 换备方案及精确 BO3 大场胜率增量（$P_{\text{BO3}} = p_2^2 + 2 p_1 p_2 (1 - p_2)$）。
3. **3–10 套预期环境联合优化排序（`MetaDeckOptimizer`）**：联合优化校准后 BO1 期望胜率、BO3 换备后
   期望大场胜率、未知环境偏移鲁棒底线（$L_1$-ball DRO + $\text{CVaR}_\alpha$ + 最差对阵保底）与
   OOD 未知环境泛化项，并检测冻结初筛与适应后榜首反转与待保护候选构筑。
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tcg_ai.common.training.runtime import ROOT
from tcg_ai.games.riftbound.specialization.archetype_router import (
    DeckListSpec,
    MatchupEvalEntry,
    MetaDeconfoundedReport,
    PilotBiasRiskReport,
    PilotBiasRiskScorer,
    PilotBiasRiskTier,
    bo3_match_winrate,
    compute_l1_dro_lower_bound,
    compute_weighted_cvar,
    detect_pilot_bias_rank_reversal,
    load_deck_spec,
)

DEFAULT_TOURNAMENT_DECKS_DIR = ROOT / "tcg_database/games/riftbound/decks/tournament"


def _normalize_shares(targets: Sequence[MetaTarget]) -> dict[str, float]:
    if not targets:
        raise ValueError("meta_targets must be non-empty")
    seen: set[str] = set()
    total = 0.0
    for target in targets:
        if target.deck_id in seen:
            raise ValueError(f"duplicate meta target deck_id: {target.deck_id!r}")
        if target.meta_share < 0.0:
            raise ValueError(f"meta_share must be nonnegative for {target.deck_id!r}: {target.meta_share}")
        seen.add(target.deck_id)
        total += float(target.meta_share)
    if total <= 0.0:
        raise ValueError("sum of meta_shares must be positive")
    return {t.deck_id: float(t.meta_share) / total for t in targets}


@dataclass(frozen=True)
class MetaTarget:
    """预期比赛环境中的单套主流对手构筑及其占比

    Attributes:
        deck_id: 主流对手构筑稳定标识。
        meta_share: 预期环境占比（自动按总和归一化）。
        deck: 可选的完整构筑对象，便于附带牌表结构诊断。
    """

    deck_id: str
    meta_share: float
    deck: DeckListSpec | None = None

    def __post_init__(self) -> None:
        if not self.deck_id.strip():
            raise ValueError("meta target deck_id must be non-empty")
        if self.meta_share < 0.0:
            raise ValueError(f"meta_share must be nonnegative, got {self.meta_share}")


@dataclass(frozen=True)
class CardMarginalEffect:
    """单张卡牌在特定对局中的边际胜率贡献估计（用于 BO3 换备求解）

    Attributes:
        card_id: 卡牌 ID。
        delta_winrate: 单张投入主牌相对中性基准的期望胜率边际贡献（正值代表换入增益，负值代表卡手累赘）。
        uncertainty: 边际贡献估计的标准误或认知不确定度（非负）；求解换备时自动施加保守惩罚。
        diminishing_factor: 同名多张投入时的递减系数（区间 `(0, 1]`，默认 `0.85`）。
        role_tag: 可选功能标签（如 `"removal"`、`"anti-combo"`、`"sweeper"`、`"dead-slot"`）。
    """

    card_id: str
    delta_winrate: float
    uncertainty: float = 0.0
    diminishing_factor: float = 0.85
    role_tag: str = ""

    def __post_init__(self) -> None:
        if not self.card_id.strip():
            raise ValueError("card_id must be non-empty")
        if self.uncertainty < 0.0:
            raise ValueError(f"uncertainty must be nonnegative, got {self.uncertainty}")
        if not 0.0 < self.diminishing_factor <= 1.0:
            raise ValueError(f"diminishing_factor must lie in (0, 1], got {self.diminishing_factor}")

    def copy_value(self, copy_index: int) -> float:
        """计算第 `copy_index` 张（1 基）同名牌在主牌中的边际胜率贡献

        正贡献卡牌按 `diminishing_factor ** (copy_index - 1)` 递减；负贡献卡手牌每张均计完整惩罚。

        Args:
            copy_index: 同名卡牌在主牌中的 1 基序号（`1, 2, 3`）。

        Returns:
            该张拷贝的原始边际胜率贡献。
        """
        if copy_index < 1:
            raise ValueError(f"copy_index must be >= 1, got {copy_index}")
        if self.delta_winrate >= 0.0:
            return float(self.delta_winrate * (self.diminishing_factor ** (copy_index - 1)))
        return float(self.delta_winrate)


@dataclass(frozen=True)
class CalibratedDeckStrength:
    """防 AI 操作偏差修正后的单套候选构筑强度标定结果

    Attributes:
        deck_id: 候选构筑 ID。
        raw_expected_winrate: 冻结通用主网在预期环境上的加权期望胜率。
        calibrated_expected_winrate: 经 TTA / LoRA Soup / 搜索去混淆标定后的加权期望胜率。
        delta_proficiency: 熟练度修正增量（`calibrated - raw`）。
        stat_se: 统计抽样标准误。
        pilot_bias_uncertainty: 由 AI 操作短板引入的认知不确定度（未标定高风险构筑显著放大）。
        ci_low: 综合保守下界。
        ci_high: 综合保守上界（含未标定高风险构筑的上行潜能空间）。
        potential_ceiling: 防止错误淘汰的乐观上界（`min(1.0, calibrated + z*stat_se + pilot_bias_uncertainty)`）。
        is_tta_calibrated: 是否已提供去混淆适应/搜索胜率。
        needs_tta_before_pruning: 是否因未标定高操作偏差风险而禁止凭冻结分淘汰。
        calibrated_matchup_winrates: 各预期主流对阵的标定后 G1 胜率映射。
        pilot_bias_tier: 操作偏差风险等级（未提供评分报告时为 `None`）。
        proficiency_note: 人类可读的熟练度修正说明。
    """

    deck_id: str
    raw_expected_winrate: float
    calibrated_expected_winrate: float
    delta_proficiency: float
    stat_se: float
    pilot_bias_uncertainty: float
    ci_low: float
    ci_high: float
    potential_ceiling: float
    is_tta_calibrated: bool
    needs_tta_before_pruning: bool
    calibrated_matchup_winrates: dict[str, float]
    pilot_bias_tier: PilotBiasRiskTier | None = None
    proficiency_note: str = ""


def calibrate_deck_strength(
    deck_id: str,
    raw_winrates: Mapping[str, float],
    meta_targets: Sequence[MetaTarget],
    *,
    adapted_winrates: Mapping[str, float] | None = None,
    games_per_matchup: Mapping[str, int] | None = None,
    pilot_bias: PilotBiasRiskReport | None = None,
    confidence_z: float = 1.96,
    uncalibrated_bias_uplift_cap: float = 0.12,
) -> CalibratedDeckStrength:
    """结合操作偏差风险与 TTA/搜索适应数据对候选构筑强度执行去混淆标定

    核心机制：
    - 若已提供 `adapted_winrates`（来自路由 LoRA Soup、TTA 快适或搜索上限标定），以适应后胜率作为
      点估计并收窄认知不确定度，同时记录熟练度修正量 $\\Delta_{\\text{TTA}}$；
    - 若仅提供冻结通用主网胜率且 `pilot_bias.tier` 为 `HIGH`（或 `MEDIUM`），保持点估计诚实不虚高，
      但显著放宽上行潜能上界 `potential_ceiling` 并置位 `needs_tta_before_pruning=True`，阻止优化器
      因为“AI 不会打”而过早淘汰强构筑。

    Args:
        deck_id: 候选构筑 ID。
        raw_winrates: 冻结通用主网对预期环境各对手的 G1 胜率映射。
        meta_targets: 预期比赛环境中的主流对手列表与占比。
        adapted_winrates: 可选的去混淆适应/搜索标定胜率映射（缺失项回退至 `raw_winrates`）。
        games_per_matchup: 可选的各对阵有效对局数，用于估计二项抽样标准误。
        pilot_bias: 可选的零 GPU 操作偏差风险评分报告。
        confidence_z: 置信区间倍乘系数（默认 `1.96` 对应 95% CI）。
        uncalibrated_bias_uplift_cap: 未标定高风险构筑允许放宽的最大上行潜能幅度。

    Returns:
        结构化的 `CalibratedDeckStrength` 标定结果。

    Raises:
        ValueError: 缺少必要对阵胜率、胜率越界或 `confidence_z < 0`。
    """
    if confidence_z < 0.0:
        raise ValueError(f"confidence_z must be nonnegative, got {confidence_z}")
    shares = _normalize_shares(meta_targets)
    games_map = games_per_matchup or {}

    calibrated_map: dict[str, float] = {}
    raw_exp = 0.0
    cal_exp = 0.0
    stat_var = 0.0
    adapted_covered = 0

    for target in meta_targets:
        oid = target.deck_id
        if oid not in raw_winrates:
            raise ValueError(f"missing raw_winrate for matchup {oid!r} in candidate {deck_id!r}")
        raw_w = float(raw_winrates[oid])
        if not 0.0 <= raw_w <= 1.0:
            raise ValueError(f"raw_winrate out of [0, 1] for {oid!r}: {raw_w}")

        if adapted_winrates is not None and oid in adapted_winrates:
            cal_w = float(adapted_winrates[oid])
            if not 0.0 <= cal_w <= 1.0:
                raise ValueError(f"adapted_winrate out of [0, 1] for {oid!r}: {cal_w}")
            adapted_covered += 1
        else:
            cal_w = raw_w

        share = shares[oid]
        calibrated_map[oid] = cal_w
        raw_exp += share * raw_w
        cal_exp += share * cal_w

        n_games = int(games_map.get(oid, 0))
        if n_games > 0:
            # 拉普拉斯平滑防止 0/1 极端样本导致方差坍缩为 0。
            p_smooth = (cal_w * n_games + 0.5) / (n_games + 1.0)
            var_j = p_smooth * (1.0 - p_smooth) / n_games
        else:
            var_j = 0.03**2
        stat_var += (share**2) * var_j

    stat_se = math.sqrt(max(0.0, stat_var))
    is_calibrated = adapted_covered == len(meta_targets)
    risk_score = float(pilot_bias.risk_score) if pilot_bias is not None else 0.0
    tier = pilot_bias.tier if pilot_bias is not None else None

    if is_calibrated:
        bias_unc = 0.015 * risk_score
        needs_tta = False
        note = f"tta_calibrated (delta={cal_exp - raw_exp:+.4f}, residual_bias_unc={bias_unc:.4f})"
    elif tier is PilotBiasRiskTier.HIGH:
        bias_unc = min(float(uncalibrated_bias_uplift_cap), max(0.06, 0.14 * risk_score))
        needs_tta = True
        note = f"uncalibrated_high_pilot_bias (risk={risk_score:.3f}, uplift_ceiling=+{bias_unc:.3f}; do not prune)"
    elif tier is PilotBiasRiskTier.MEDIUM:
        bias_unc = min(float(uncalibrated_bias_uplift_cap), max(0.025, 0.07 * risk_score))
        needs_tta = False
        note = f"uncalibrated_medium_pilot_bias (risk={risk_score:.3f}, recommend_lora_soup_or_search)"
    else:
        bias_unc = 0.01 * risk_score
        needs_tta = False
        note = "low_pilot_bias_generalist_reliable"

    half_stat = confidence_z * stat_se
    ci_low = max(0.0, cal_exp - half_stat)
    potential_ceiling = min(1.0, cal_exp + half_stat + bias_unc)
    ci_high = potential_ceiling

    return CalibratedDeckStrength(
        deck_id=deck_id,
        raw_expected_winrate=round(raw_exp, 6),
        calibrated_expected_winrate=round(cal_exp, 6),
        delta_proficiency=round(cal_exp - raw_exp, 6),
        stat_se=round(stat_se, 6),
        pilot_bias_uncertainty=round(bias_unc, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        potential_ceiling=round(potential_ceiling, 6),
        is_tta_calibrated=is_calibrated,
        needs_tta_before_pruning=needs_tta,
        calibrated_matchup_winrates=calibrated_map,
        pilot_bias_tier=tier,
        proficiency_note=note,
    )


@dataclass(frozen=True)
class SideboardPlan:
    """单个主流对局的 BO3 最优换备方案与净胜率增益估计

    Attributes:
        opponent_deck_id: 目标对手构筑 ID。
        in_cards: 从备牌换入主牌的卡牌及张数映射。
        out_cards: 从主牌换出至备牌的卡牌及张数映射。
        swap_count: 换备总张数（严格满足 `sum(in) == sum(out) <= max_sideboard_size`）。
        g1_winrate: 换备前第一局胜率。
        expected_post_sb_winrate: 换备后第二、三局期望胜率（按保守增益折算）。
        expected_bo3_match_winrate: 换备后精确 BO3 大场胜率。
        baseline_bo3_match_winrate: 不换备时的 BO3 大场胜率基线。
        expected_bo3_gain: 换备带来的净 BO3 大场胜率提升。
        expected_raw_gain: 未扣不确定度惩罚的原始单局净增益。
        conservative_net_gain: 扣除不确定度惩罚后的保守单局净增益。
        post_board_main_counts: 换备完成后的主牌张数映射（张数严格守恒）。
        remaining_sideboard_counts: 换备完成后的备牌张数映射（张数严格守恒）。
        rationale: 逐对换入/换出理由摘要。
    """

    opponent_deck_id: str
    in_cards: dict[str, int]
    out_cards: dict[str, int]
    swap_count: int
    g1_winrate: float
    expected_post_sb_winrate: float
    expected_bo3_match_winrate: float
    baseline_bo3_match_winrate: float
    expected_bo3_gain: float
    expected_raw_gain: float
    conservative_net_gain: float
    post_board_main_counts: dict[str, int]
    remaining_sideboard_counts: dict[str, int]
    rationale: tuple[str, ...] = ()


def optimize_sideboard_plan(
    deck: DeckListSpec,
    opponent_deck_id: str,
    g1_winrate: float,
    card_effects: Mapping[str, CardMarginalEffect],
    *,
    max_sideboard_size: int = 8,
    max_copies_per_card: int = 3,
    uncertainty_penalty: float = 0.5,
    min_swap_gain: float = 1e-6,
    max_post_sb_shift: float = 0.25,
) -> SideboardPlan:
    """在 8 张备牌与主牌张数严格守恒约束下求解单对局全局最优 BO3 换备方案

    约束条件：
    1. 备牌总数不得超过 `max_sideboard_size`（符文战场标准为 8 张）；
    2. 换入总张数严格等于换出总张数，换备后主牌总张数与备牌总张数均保持守恒；
    3. 换备后任意单卡在主牌（含选定英雄）中的张数不超过 `max_copies_per_card`（默认 3 张），
       且严禁将同一张牌同时换入又换出；
    4. 对每张候选换入/换出单卡扣除 `uncertainty_penalty * uncertainty` 保守惩罚，防止噪声估计引起过度换备。

    Args:
        deck: 含主牌与备牌的我方构筑。
        opponent_deck_id: 目标对手构筑 ID。
        g1_winrate: 换备前（G1）单局胜率（区间 `[0, 1]`）。
        card_effects: 该对局中各卡牌的边际胜率贡献映射（缺省卡牌按 `delta=0, uncertainty=0` 视为中性）。
        max_sideboard_size: 合法备牌张数上限（默认 `8`）。
        max_copies_per_card: 换备后主牌同名卡牌张数上限（默认 `3`）。
        uncertainty_penalty: 不确定度保守惩罚系数（默认 `0.5`）。
        min_swap_gain: 触发单对 1-for-1 换备的最小净保守增益门槛。
        max_post_sb_shift: 换备引起单局胜率变动的安全封顶幅度（防极端线性外推）。

    Returns:
        最优 `SideboardPlan`（若无正向换备机会则返回 `swap_count=0` 的零换备方案）。

    Raises:
        ValueError: 备牌超过张数上限、胜率或超参越界。
    """
    if not 0.0 <= g1_winrate <= 1.0:
        raise ValueError(f"g1_winrate must lie in [0, 1], got {g1_winrate}")
    if max_sideboard_size < 0 or max_copies_per_card < 1:
        raise ValueError("max_sideboard_size must be >= 0 and max_copies_per_card >= 1")
    if uncertainty_penalty < 0.0 or max_post_sb_shift < 0.0:
        raise ValueError("uncertainty_penalty and max_post_sb_shift must be nonnegative")

    main_counts = dict(deck.main_counts)
    sb_counts = dict(deck.sideboard)
    sb_total = sum(sb_counts.values())
    if sb_total > max_sideboard_size:
        raise ValueError(
            f"deck {deck.deck_id!r} sideboard size {sb_total} exceeds max_sideboard_size={max_sideboard_size}"
        )

    champ_id = deck.chosen_champion
    champ_bonus = 1 if champ_id else 0

    # 为每张可换入备牌与可换出主牌生成带单调边际价值的原子拷贝槽。
    # 每项元组：(conservative_score, raw_score, card_id, copy_idx, role_tag)
    in_slots: list[tuple[float, float, str, int, str]] = []
    for cid, sb_cnt in sorted(sb_counts.items()):
        existing_in_main = main_counts.get(cid, 0) + (champ_bonus if cid == champ_id else 0)
        headroom = max(0, max_copies_per_card - existing_in_main)
        legal_in = min(sb_cnt, headroom)
        eff = card_effects.get(cid)
        for offset in range(1, legal_in + 1):
            target_copy_idx = existing_in_main + offset
            raw_val = eff.copy_value(target_copy_idx) if eff is not None else 0.0
            unc = eff.uncertainty if eff is not None else 0.0
            cons_val = raw_val - uncertainty_penalty * unc
            role = eff.role_tag if eff is not None else ""
            in_slots.append((cons_val, raw_val, cid, target_copy_idx, role))

    out_slots: list[tuple[float, float, str, int, str]] = []
    for cid, m_cnt in sorted(main_counts.items()):
        eff = card_effects.get(cid)
        base_extra = champ_bonus if cid == champ_id else 0
        # 优先切掉同名牌中边际贡献最低的最高序号拷贝（m_cnt -> 1）。
        for rem_idx in range(m_cnt, 0, -1):
            copy_idx = rem_idx + base_extra
            raw_loss = eff.copy_value(copy_idx) if eff is not None else 0.0
            unc = eff.uncertainty if eff is not None else 0.0
            raw_gain_cut = -raw_loss
            cons_gain_cut = raw_gain_cut - uncertainty_penalty * unc
            role = eff.role_tag if eff is not None else ""
            out_slots.append((cons_gain_cut, raw_gain_cut, cid, copy_idx, role))

    in_slots.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
    out_slots.sort(key=lambda item: (-item[0], -item[1], item[2], -item[3]))

    # 在不把同一张卡牌同时换入又换出的约束下做精确贪心配对（因双方单调降序，无同卡冲突即全局最优）。
    in_cards: dict[str, int] = {}
    out_cards: dict[str, int] = {}
    used_out = [False] * len(out_slots)
    total_cons_gain = 0.0
    total_raw_gain = 0.0
    rationale: list[str] = []

    max_swaps = min(max_sideboard_size, len(in_slots), len(out_slots))
    swaps = 0
    for in_cons, in_raw, in_cid, _in_idx, in_role in in_slots:
        if swaps >= max_swaps:
            break
        # 若该卡已被选为换出，禁止再换入。
        if in_cid in out_cards:
            continue
        best_out_pos = -1
        best_pair_cons = min_swap_gain
        for pos, (out_cons, _out_raw, out_cid, _out_idx, _out_role) in enumerate(out_slots):
            if used_out[pos]:
                continue
            if out_cid == in_cid or out_cid in in_cards:
                continue
            pair_cons = in_cons + out_cons
            if pair_cons > best_pair_cons:
                best_pair_cons = pair_cons
                best_out_pos = pos
                # out_slots 已按 out_cons 降序，首个合法元素即最优配对。
                break
        if best_out_pos < 0:
            break

        out_cons, out_raw, out_cid, _out_idx, out_role = out_slots[best_out_pos]
        used_out[best_out_pos] = True
        in_cards[in_cid] = in_cards.get(in_cid, 0) + 1
        out_cards[out_cid] = out_cards.get(out_cid, 0) + 1
        total_cons_gain += in_cons + out_cons
        total_raw_gain += in_raw + out_raw
        swaps += 1
        in_tag = f"[{in_role}]" if in_role else ""
        out_tag = f"[{out_role}]" if out_role else ""
        rationale.append(
            f"+1 {in_cid}{in_tag} / -1 {out_cid}{out_tag} (raw={in_raw + out_raw:+.4f}, cons={in_cons + out_cons:+.4f})"
        )

    post_main = dict(main_counts)
    rem_sb = dict(sb_counts)
    for cid, cnt in in_cards.items():
        post_main[cid] = post_main.get(cid, 0) + cnt
        rem_sb[cid] = rem_sb.get(cid, 0) - cnt
        if rem_sb[cid] == 0:
            del rem_sb[cid]
    for cid, cnt in out_cards.items():
        post_main[cid] = post_main.get(cid, 0) - cnt
        if post_main[cid] == 0:
            del post_main[cid]
        rem_sb[cid] = rem_sb.get(cid, 0) + cnt

    effective_shift = max(-max_post_sb_shift, min(max_post_sb_shift, total_cons_gain))
    post_sb_wr = float(min(0.99, max(0.01, g1_winrate + effective_shift))) if swaps > 0 else float(g1_winrate)
    base_bo3 = bo3_match_winrate(g1_winrate, g1_winrate)
    opt_bo3 = bo3_match_winrate(g1_winrate, post_sb_wr)

    return SideboardPlan(
        opponent_deck_id=opponent_deck_id,
        in_cards=in_cards,
        out_cards=out_cards,
        swap_count=swaps,
        g1_winrate=round(float(g1_winrate), 6),
        expected_post_sb_winrate=round(post_sb_wr, 6),
        expected_bo3_match_winrate=round(opt_bo3, 6),
        baseline_bo3_match_winrate=round(base_bo3, 6),
        expected_bo3_gain=round(opt_bo3 - base_bo3, 6),
        expected_raw_gain=round(total_raw_gain, 6),
        conservative_net_gain=round(total_cons_gain, 6),
        post_board_main_counts=post_main,
        remaining_sideboard_counts=rem_sb,
        rationale=tuple(rationale),
    )


@dataclass(frozen=True)
class CandidateDeckProfile:
    """参与环境针对性构筑排序的单套我方候选构筑档案

    Attributes:
        deck: 我方候选构筑（含主牌与可选 8 张备牌）。
        raw_g1_winrates: 冻结通用主网对预期环境各主流构筑的 G1 胜率。
        adapted_g1_winrates: 可选的经 TTA / LoRA Soup / 搜索去混淆标定后的 G1 胜率。
        games_per_matchup: 可选的各对阵样本局数。
        matchup_card_effects: 可选的各对局单卡边际胜率贡献，用于自动求解最优 BO3 换备方案。
        explicit_post_sb_winrates: 可选的实测换备后（G2/G3）胜率，传入时直接采用而非估算。
        ood_winrate: 可选的未知环境 OOD 泛化胜率。
        pilot_bias: 可选的预计算操作偏差风险报告；缺省且优化器配置了评分器时自动计算。
    """

    deck: DeckListSpec
    raw_g1_winrates: Mapping[str, float]
    adapted_g1_winrates: Mapping[str, float] | None = None
    games_per_matchup: Mapping[str, int] = field(default_factory=dict)
    matchup_card_effects: Mapping[str, Mapping[str, CardMarginalEffect]] = field(default_factory=dict)
    explicit_post_sb_winrates: Mapping[str, float] | None = None
    ood_winrate: float | None = None
    pilot_bias: PilotBiasRiskReport | None = None


@dataclass(frozen=True)
class MetaOptimizerConfig:
    """环境针对性构筑与 BO3 换备联合优化器超参配置"""

    w_bo1_expected: float = 0.25
    w_bo3_expected: float = 0.40
    w_robust_floor: float = 0.25
    w_ood_robustness: float = 0.10
    dro_rho: float = 0.20
    cvar_alpha: float = 0.25
    uncertainty_penalty: float = 0.50
    max_sideboard_size: int = 8
    max_copies_per_card: int = 3
    confidence_z: float = 1.96

    def __post_init__(self) -> None:
        weights = (self.w_bo1_expected, self.w_bo3_expected, self.w_robust_floor, self.w_ood_robustness)
        if any(w < 0.0 for w in weights) or sum(weights) <= 0.0:
            raise ValueError("objective weights must be nonnegative and sum to a positive value")
        if not 0.0 <= self.dro_rho <= 2.0:
            raise ValueError(f"dro_rho must lie in [0, 2], got {self.dro_rho}")
        if not 0.0 < self.cvar_alpha <= 1.0:
            raise ValueError(f"cvar_alpha must lie in (0, 1], got {self.cvar_alpha}")


@dataclass(frozen=True)
class RankedDeckResult:
    """单套候选构筑在预期比赛环境中的联合排序结果

    Attributes:
        rank: 排序名次（1 基）。
        deck_id: 候选构筑 ID。
        composite_score: 综合优化目标分（BO1 校准期望 + BO3 大场期望 + 鲁棒底线 + OOD 正则）。
        calibration: AI 操作熟练度去混淆标定结果（含置信区间与防误淘汰标记）。
        deconfounded_report: 对齐 `archetype_router.MetaDeconfoundedReport` 的详细报告。
        bo3_expected_match_winrate: 预期环境加权 BO3 大场胜率。
        bo3_dro_lower_bound: 预期环境 $L_1$-ball 分布偏移下的 BO3 最坏大场胜率下界。
        bo3_cvar_lower_bound: 最差 $\\alpha$ 尾部对阵的 BO3 加权 $\\text{CVaR}_\\alpha$。
        worst_bo3_matchup_id: 最差 BO3 对阵的对手构筑 ID。
        worst_bo3_match_winrate: 最差 BO3 对阵的大场胜率。
        robust_floor_score: 融合 DRO、CVaR 与最差对阵的鲁棒保底分。
        sideboard_plans: 面向各预期主流对手的 BO3 最优换备方案映射。
    """

    rank: int
    deck_id: str
    composite_score: float
    calibration: CalibratedDeckStrength
    deconfounded_report: MetaDeconfoundedReport
    bo3_expected_match_winrate: float
    bo3_dro_lower_bound: float
    bo3_cvar_lower_bound: float
    worst_bo3_matchup_id: str
    worst_bo3_match_winrate: float
    robust_floor_score: float
    sideboard_plans: dict[str, SideboardPlan]

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的单套构筑排序结果"""
        return {
            "rank": self.rank,
            "deck_id": self.deck_id,
            "composite_score": self.composite_score,
            "raw_bo1_expected": self.calibration.raw_expected_winrate,
            "calibrated_bo1_expected": self.calibration.calibrated_expected_winrate,
            "delta_proficiency": self.calibration.delta_proficiency,
            "ci_low": self.calibration.ci_low,
            "ci_high": self.calibration.ci_high,
            "potential_ceiling": self.calibration.potential_ceiling,
            "needs_tta_before_pruning": self.calibration.needs_tta_before_pruning,
            "pilot_bias_tier": (
                self.calibration.pilot_bias_tier.value if self.calibration.pilot_bias_tier is not None else None
            ),
            "bo3_expected_match_winrate": self.bo3_expected_match_winrate,
            "bo3_dro_lower_bound": self.bo3_dro_lower_bound,
            "bo3_cvar_lower_bound": self.bo3_cvar_lower_bound,
            "worst_bo3_matchup_id": self.worst_bo3_matchup_id,
            "worst_bo3_match_winrate": self.worst_bo3_match_winrate,
            "robust_floor_score": self.robust_floor_score,
            "ood_winrate": self.deconfounded_report.ood_winrate,
            "sideboard_swaps": {
                oid: {
                    "swap_count": plan.swap_count,
                    "in_cards": plan.in_cards,
                    "out_cards": plan.out_cards,
                    "expected_bo3_gain": plan.expected_bo3_gain,
                }
                for oid, plan in self.sideboard_plans.items()
            },
        }


@dataclass(frozen=True)
class MetaOptimizationSummary:
    """环境针对性构筑与 BO3 换备联合优化总览

    Attributes:
        meta_shares: 归一化后的预期主流环境占比映射。
        ranked_candidates: 按综合分降序排列的候选构筑结果元组。
        pilot_bias_rank_reversal: 冻结通用初筛第一名与去混淆标定第一名是否发生反转。
        protected_candidates: 因未做 TTA 标定且潜在上限不低于当前榜首而被保护免于淘汰的构筑 ID。
    """

    meta_shares: dict[str, float]
    ranked_candidates: tuple[RankedDeckResult, ...]
    pilot_bias_rank_reversal: bool
    protected_candidates: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的总览字典"""
        return {
            "meta_shares": self.meta_shares,
            "pilot_bias_rank_reversal": self.pilot_bias_rank_reversal,
            "protected_candidates": list(self.protected_candidates),
            "ranked_candidates": [r.to_dict() for r in self.ranked_candidates],
        }

    def format_markdown_report(self) -> str:
        """生成可直接粘贴至 Obsidian 笔记的环境针对构筑与 BO3 换备对比报表"""
        lines = [
            "### 环境针对性构筑排序与 BO3 换备评估",
            "",
            "- 预期环境占比：" + ", ".join(f"`{oid}` {share * 100:.1f}%" for oid, share in self.meta_shares.items()),
            f"- 冻结/去混淆榜首反转：`{self.pilot_bias_rank_reversal}`",
            "- 防操作偏差保护名单（暂缓淘汰、建议补做 TTA/搜索标定）："
            + (", ".join(f"`{cid}`" for cid in self.protected_candidates) if self.protected_candidates else "无"),
            "",
            "| 排名 | 构筑 ID | 综合分 | 冻结 BO1 | 校准 BO1 (ΔTTA) "
            "| 95% 区间 / 潜能上限 | BO3 大场 | BO3 DRO | 最差 BO3 | 风险档 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in self.ranked_candidates:
            tier_s = r.calibration.pilot_bias_tier.value if r.calibration.pilot_bias_tier is not None else "-"
            lines.append(
                f"| #{r.rank} | `{r.deck_id}` | {r.composite_score * 100:.2f}% | "
                f"{r.calibration.raw_expected_winrate * 100:.2f}% | "
                f"{r.calibration.calibrated_expected_winrate * 100:.2f}% "
                f"({r.calibration.delta_proficiency * 100:+.2f}pp) | "
                f"[{r.calibration.ci_low * 100:.1f}%, {r.calibration.potential_ceiling * 100:.1f}%] | "
                f"{r.bo3_expected_match_winrate * 100:.2f}% | "
                f"{r.bo3_dro_lower_bound * 100:.2f}% | "
                f"{r.worst_bo3_match_winrate * 100:.2f}% (`{r.worst_bo3_matchup_id}`) | "
                f"`{tier_s}` |"
            )
        return "\n".join(lines)


class MetaDeckOptimizer:
    """面向 3–10 套预期比赛环境的去混淆主牌构筑排序与 BO3 换备联合优化器"""

    def __init__(
        self,
        meta_targets: Sequence[MetaTarget],
        *,
        config: MetaOptimizerConfig | None = None,
        risk_scorer: PilotBiasRiskScorer | None = None,
    ) -> None:
        """初始化环境针对性构筑优化器

        Args:
            meta_targets: 预期比赛环境的主流对手构筑与占比列表（典型规模 3–10 套）。
            config: 可选的目标权重与 DRO/CVaR/备牌超参配置。
            risk_scorer: 可选的操作偏差风险评分器；传入时自动为未附带风险报告的候选构筑评分。
        """
        self.meta_targets = tuple(meta_targets)
        self.meta_shares = _normalize_shares(self.meta_targets)
        self.config = config or MetaOptimizerConfig()
        self.risk_scorer = risk_scorer

    def evaluate_candidate(self, profile: CandidateDeckProfile) -> RankedDeckResult:
        """对单套候选构筑执行去混淆标定、全对局 BO3 换备求解与稳健综合打分

        Args:
            profile: 候选构筑档案（主牌、备牌、对阵胜率、单卡边际贡献等）。

        Returns:
            未编号（`rank=0`）的 `RankedDeckResult`。
        """
        cfg = self.config
        bias_rep = profile.pilot_bias
        if bias_rep is None and self.risk_scorer is not None:
            bias_rep = self.risk_scorer.score(profile.deck)

        calibration = calibrate_deck_strength(
            profile.deck.deck_id,
            profile.raw_g1_winrates,
            self.meta_targets,
            adapted_winrates=profile.adapted_g1_winrates,
            games_per_matchup=profile.games_per_matchup,
            pilot_bias=bias_rep,
            confidence_z=cfg.confidence_z,
        )

        plans: dict[str, SideboardPlan] = {}
        entries: list[MatchupEvalEntry] = []
        bo3_wrs: list[float] = []
        weights: list[float] = []

        for target in self.meta_targets:
            oid = target.deck_id
            share = self.meta_shares[oid]
            raw_g1 = float(profile.raw_g1_winrates[oid])
            cal_g1 = float(calibration.calibrated_matchup_winrates[oid])
            card_effs = profile.matchup_card_effects.get(oid, {})

            plan = optimize_sideboard_plan(
                profile.deck,
                oid,
                cal_g1,
                card_effs,
                max_sideboard_size=cfg.max_sideboard_size,
                max_copies_per_card=cfg.max_copies_per_card,
                uncertainty_penalty=cfg.uncertainty_penalty,
            )
            if profile.explicit_post_sb_winrates is not None and oid in profile.explicit_post_sb_winrates:
                post_sb_wr = float(profile.explicit_post_sb_winrates[oid])
                if not 0.0 <= post_sb_wr <= 1.0:
                    raise ValueError(f"explicit_post_sb_winrate out of [0, 1] for {oid!r}: {post_sb_wr}")
                bo3_wr = bo3_match_winrate(cal_g1, post_sb_wr)
                base_bo3 = bo3_match_winrate(cal_g1, cal_g1)
                plan = SideboardPlan(
                    opponent_deck_id=oid,
                    in_cards=plan.in_cards,
                    out_cards=plan.out_cards,
                    swap_count=plan.swap_count,
                    g1_winrate=plan.g1_winrate,
                    expected_post_sb_winrate=round(post_sb_wr, 6),
                    expected_bo3_match_winrate=round(bo3_wr, 6),
                    baseline_bo3_match_winrate=round(base_bo3, 6),
                    expected_bo3_gain=round(bo3_wr - base_bo3, 6),
                    expected_raw_gain=plan.expected_raw_gain,
                    conservative_net_gain=plan.conservative_net_gain,
                    post_board_main_counts=plan.post_board_main_counts,
                    remaining_sideboard_counts=plan.remaining_sideboard_counts,
                    rationale=plan.rationale,
                )
            else:
                post_sb_wr = plan.expected_post_sb_winrate
                bo3_wr = plan.expected_bo3_match_winrate

            plans[oid] = plan
            bo3_wrs.append(bo3_wr)
            weights.append(share)
            entries.append(
                MatchupEvalEntry(
                    opponent_deck_id=oid,
                    meta_weight=share,
                    frozen_winrate=raw_g1,
                    adapted_winrate=cal_g1,
                    bo3_post_sideboard_winrate=post_sb_wr,
                    games=int(profile.games_per_matchup.get(oid, 0)),
                )
            )

        deconf_report = MetaDeconfoundedReport.from_matchups(
            profile.deck.deck_id,
            entries,
            dro_rho=cfg.dro_rho,
            cvar_alpha=cfg.cvar_alpha,
            ood_winrate=profile.ood_winrate,
            pilot_bias=bias_rep,
        )

        bo3_exp = float(np.dot(weights, bo3_wrs))
        bo3_dro = compute_l1_dro_lower_bound(bo3_wrs, weights, rho=cfg.dro_rho)
        bo3_cvar = compute_weighted_cvar(bo3_wrs, weights, alpha=cfg.cvar_alpha)
        worst_idx = int(np.argmin(bo3_wrs))
        worst_id = self.meta_targets[worst_idx].deck_id
        worst_wr = float(bo3_wrs[worst_idx])

        robust_floor = 0.50 * bo3_dro + 0.30 * bo3_cvar + 0.20 * worst_wr
        ood_term = float(profile.ood_winrate) if profile.ood_winrate is not None else bo3_dro

        w_sum = cfg.w_bo1_expected + cfg.w_bo3_expected + cfg.w_robust_floor + cfg.w_ood_robustness
        composite = (
            cfg.w_bo1_expected * calibration.calibrated_expected_winrate
            + cfg.w_bo3_expected * bo3_exp
            + cfg.w_robust_floor * robust_floor
            + cfg.w_ood_robustness * ood_term
        ) / w_sum

        return RankedDeckResult(
            rank=0,
            deck_id=profile.deck.deck_id,
            composite_score=round(float(composite), 6),
            calibration=calibration,
            deconfounded_report=deconf_report,
            bo3_expected_match_winrate=round(bo3_exp, 6),
            bo3_dro_lower_bound=round(bo3_dro, 6),
            bo3_cvar_lower_bound=round(bo3_cvar, 6),
            worst_bo3_matchup_id=worst_id,
            worst_bo3_match_winrate=round(worst_wr, 6),
            robust_floor_score=round(float(robust_floor), 6),
            sideboard_plans=plans,
        )

    def rank_candidates(self, candidates: Sequence[CandidateDeckProfile]) -> MetaOptimizationSummary:
        """对全部候选构筑执行联合评估、去混淆排序与防误淘汰保护检测

        Args:
            candidates: 候选我方构筑档案序列。

        Returns:
            包含最终排名、榜首反转标记与待保护构筑名单的 `MetaOptimizationSummary`。

        Raises:
            ValueError: 候选构筑列表为空。
        """
        if not candidates:
            raise ValueError("candidates must be non-empty")

        raw_results = [self.evaluate_candidate(c) for c in candidates]
        raw_results.sort(
            key=lambda r: (
                -r.composite_score,
                -r.bo3_expected_match_winrate,
                -r.bo3_dro_lower_bound,
                r.deck_id,
            )
        )
        ranked = tuple(
            RankedDeckResult(
                rank=idx,
                deck_id=r.deck_id,
                composite_score=r.composite_score,
                calibration=r.calibration,
                deconfounded_report=r.deconfounded_report,
                bo3_expected_match_winrate=r.bo3_expected_match_winrate,
                bo3_dro_lower_bound=r.bo3_dro_lower_bound,
                bo3_cvar_lower_bound=r.bo3_cvar_lower_bound,
                worst_bo3_matchup_id=r.worst_bo3_matchup_id,
                worst_bo3_match_winrate=r.worst_bo3_match_winrate,
                robust_floor_score=r.robust_floor_score,
                sideboard_plans=r.sideboard_plans,
            )
            for idx, r in enumerate(raw_results, start=1)
        )

        reversal = detect_pilot_bias_rank_reversal([r.deconfounded_report for r in ranked])
        top_bo1 = ranked[0].calibration.calibrated_expected_winrate
        protected = tuple(
            r.deck_id
            for r in ranked[1:]
            if r.calibration.needs_tta_before_pruning and r.calibration.potential_ceiling >= top_bo1 - 1e-9
        )

        return MetaOptimizationSummary(
            meta_shares=dict(self.meta_shares),
            ranked_candidates=ranked,
            pilot_bias_rank_reversal=reversal,
            protected_candidates=protected,
        )


def _with_demo_sideboard(base_deck: DeckListSpec, sb_cards: Mapping[str, int], *, new_id: str) -> DeckListSpec:
    return DeckListSpec(
        deck_id=new_id,
        legend=base_deck.legend,
        chosen_champion=base_deck.chosen_champion,
        main_counts=base_deck.main_counts,
        battlefields=base_deck.battlefields,
        runes=base_deck.runes,
        sideboard=sb_cards,
    )


def run_smoke_demo(decks_dir: Path = DEFAULT_TOURNAMENT_DECKS_DIR) -> MetaOptimizationSummary:
    """基于本地 36 套真实赛事构筑模拟 6 套主流比赛环境的端到端离线演练

    演示要点：
    - 从真实赛事目录选取 6 套主流对手构成预期环境（含布达佩斯凯南、刀妹、卡莎、莉莉娅、内瑟斯与安妮）；
    - 构建 4 套带 8 张备牌的我方候选构筑（含 1 套冻结初筛低估但 TTA 标定后登顶的组合技构筑、
      以及 1 套高新颖度未标定而被自动放入保护名单的探索构筑）；
    - 联合求解主牌排序与逐对局 8 张备牌最优换备计划。

    Args:
        decks_dir: 真实赛事构筑 JSON 目录；不存在时回退至合成演示牌表。

    Returns:
        完整的 `MetaOptimizationSummary` 结果对象。
    """
    loaded: dict[str, DeckListSpec] = {}
    if decks_dir.is_dir():
        for p in sorted(decks_dir.glob("*.json")):
            spec = load_deck_spec(p)
            loaded[spec.deck_id] = spec

    preferred_meta = [
        ("budapest-12", 0.24),
        ("budapest-irelia", 0.20),
        ("budapest-05", 0.18),
        ("budapest-06", 0.14),
        ("manila-kennen", 0.12),
        ("budapest-04", 0.12),
    ]
    if all(did in loaded for did, _ in preferred_meta):
        meta_targets = [MetaTarget(did, share, loaded[did]) for did, share in preferred_meta]
        training_ref = list(loaded.values())
        base_mid = loaded["budapest-06"]
        base_combo = loaded["budapest-12"]
        base_tempo = loaded["budapest-05"]
    else:
        meta_targets = [
            MetaTarget(
                did,
                share,
                DeckListSpec(
                    deck_id=did,
                    legend=f"riftbound:leg-{idx}",
                    chosen_champion=f"riftbound:ch-{idx}",
                    main_counts={f"riftbound:m{idx}_c{j}": 3 for j in range(13)},
                ),
            )
            for idx, (did, share) in enumerate(preferred_meta)
        ]
        training_ref = [t.deck for t in meta_targets if t.deck is not None]
        base_mid = training_ref[3]
        base_combo = training_ref[0]
        base_tempo = training_ref[2]

    scorer = PilotBiasRiskScorer(training_ref)

    # 选主牌中真实存在的两张低效位，构造 8 张针对备牌与单卡边际贡献。
    def _pick_cut_cards(deck: DeckListSpec) -> list[str]:
        return [cid for cid, cnt in sorted(deck.main_counts.items()) if cnt >= 2][:3]

    sb_tech = {
        "riftbound:tech-counterspell": 3,
        "riftbound:tech-boardwipe": 3,
        "riftbound:tech-gravehate": 2,
    }
    mid_deck = _with_demo_sideboard(base_mid, sb_tech, new_id="cand-midrange-safe")
    combo_deck = _with_demo_sideboard(base_combo, sb_tech, new_id="cand-kennen-combo-tuned")
    tempo_deck = _with_demo_sideboard(base_tempo, sb_tech, new_id="cand-lillia-tempo")
    rogue_deck = DeckListSpec(
        deck_id="cand-unseen-rogue-uncalibrated",
        legend="riftbound:unseen-legend-smoke",
        chosen_champion="riftbound:unseen-champ-smoke",
        main_counts={f"riftbound:unseen-card-{i:02d}": 3 for i in range(13)},
        sideboard=sb_tech,
    )

    def _build_effects(deck: DeckListSpec, bonus_scale: float) -> dict[str, dict[str, CardMarginalEffect]]:
        cuts = _pick_cut_cards(deck)
        per_opp: dict[str, dict[str, CardMarginalEffect]] = {}
        for idx, target in enumerate(meta_targets):
            effs: dict[str, CardMarginalEffect] = {
                "riftbound:tech-counterspell": CardMarginalEffect(
                    "riftbound:tech-counterspell",
                    delta_winrate=bonus_scale * (0.028 if idx in (0, 1, 4) else 0.004),
                    uncertainty=0.006,
                    role_tag="anti-combo",
                ),
                "riftbound:tech-boardwipe": CardMarginalEffect(
                    "riftbound:tech-boardwipe",
                    delta_winrate=bonus_scale * (0.025 if idx in (2, 3, 5) else 0.002),
                    uncertainty=0.006,
                    role_tag="sweeper",
                ),
                "riftbound:tech-gravehate": CardMarginalEffect(
                    "riftbound:tech-gravehate",
                    delta_winrate=bonus_scale * (0.022 if idx in (0, 3) else -0.005),
                    uncertainty=0.008,
                    role_tag="gravehate",
                ),
            }
            for c_idx, cid in enumerate(cuts):
                effs[cid] = CardMarginalEffect(
                    cid,
                    delta_winrate=-0.014 if (c_idx + idx) % 2 == 0 else 0.010,
                    uncertainty=0.004,
                    role_tag="dead-slot" if (c_idx + idx) % 2 == 0 else "core",
                )
            per_opp[target.deck_id] = effs
        return per_opp

    mids = [t.deck_id for t in meta_targets]
    candidates = [
        CandidateDeckProfile(
            deck=mid_deck,
            raw_g1_winrates=dict(zip(mids, [0.52, 0.54, 0.53, 0.51, 0.55, 0.52], strict=True)),
            adapted_g1_winrates=dict(zip(mids, [0.53, 0.54, 0.53, 0.52, 0.55, 0.52], strict=True)),
            games_per_matchup=dict.fromkeys(mids, 120),
            matchup_card_effects=_build_effects(mid_deck, 0.8),
            ood_winrate=0.52,
        ),
        CandidateDeckProfile(
            deck=combo_deck,
            raw_g1_winrates=dict(zip(mids, [0.47, 0.46, 0.49, 0.48, 0.45, 0.48], strict=True)),
            adapted_g1_winrates=dict(zip(mids, [0.58, 0.57, 0.56, 0.59, 0.54, 0.56], strict=True)),
            games_per_matchup=dict.fromkeys(mids, 120),
            matchup_card_effects=_build_effects(combo_deck, 1.15),
            ood_winrate=0.54,
        ),
        CandidateDeckProfile(
            deck=tempo_deck,
            raw_g1_winrates=dict(zip(mids, [0.56, 0.55, 0.52, 0.34, 0.54, 0.51], strict=True)),
            adapted_g1_winrates=dict(zip(mids, [0.57, 0.56, 0.52, 0.36, 0.55, 0.52], strict=True)),
            games_per_matchup=dict.fromkeys(mids, 120),
            matchup_card_effects=_build_effects(tempo_deck, 0.9),
            ood_winrate=0.50,
        ),
        CandidateDeckProfile(
            deck=rogue_deck,
            raw_g1_winrates=dict(zip(mids, [0.49, 0.48, 0.50, 0.51, 0.49, 0.48], strict=True)),
            adapted_g1_winrates=None,  # 故意未做 TTA 标定，验证 HIGH 风险保护名单自动拦护！
            games_per_matchup=dict.fromkeys(mids, 60),
            matchup_card_effects=_build_effects(rogue_deck, 1.0),
            ood_winrate=0.50,
        ),
    ]

    optimizer = MetaDeckOptimizer(meta_targets, risk_scorer=scorer)
    return optimizer.rank_candidates(candidates)


def main(argv: Sequence[str] | None = None) -> None:
    """环境针对性构筑与 BO3 换备优化器命令行入口"""
    cli = argparse.ArgumentParser(description="符文战场 P3 环境针对性构筑与 BO3 换备优化器")
    cli.add_argument("--smoke", action="store_true", help="基于 36 套真实赛事构筑运行 6 套主流环境离线演练")
    cli.add_argument("--decks-dir", type=Path, default=DEFAULT_TOURNAMENT_DECKS_DIR, help="赛事构筑 JSON 目录")
    cli.add_argument("--out-json", type=Path, default=None, help="可选输出 JSON 报告路径")
    args = cli.parse_args(argv)

    if not args.smoke:
        cli.error("目前命令行入口需传入 --smoke 执行离线演练，业务调用请直接导入 MetaDeckOptimizer")

    summary = run_smoke_demo(args.decks_dir)
    print(summary.format_markdown_report())
    top = summary.ranked_candidates[0]
    print("\n### 榜首构筑逐对局 BO3 换备方案")
    for oid, plan in top.sideboard_plans.items():
        print(
            f"- vs `{oid}`: swaps={plan.swap_count}, G1={plan.g1_winrate * 100:.2f}% -> "
            f"PostSB={plan.expected_post_sb_winrate * 100:.2f}% | "
            f"BO3={plan.baseline_bo3_match_winrate * 100:.2f}% -> {plan.expected_bo3_match_winrate * 100:.2f}% "
            f"({plan.expected_bo3_gain * 100:+.2f}pp) | in={plan.in_cards} out={plan.out_cards}"
        )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
