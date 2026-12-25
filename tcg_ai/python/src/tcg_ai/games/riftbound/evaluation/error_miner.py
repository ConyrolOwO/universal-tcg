"""8 类战略错题自动挖矿、四重统计弃权判据与动态遗憾课程重加权模块

本模块面向符文战场 AI Coach 局后复盘与残局重置自博弈闭环，提供：
1. 四重统计弃权判据（配对世界簇 Bootstrap 置信区间 + 精确符号/Wilcoxon 检验、
   跨暗手世界最优动作反转率与 IQR、估值/双检查点分歧、闭表假设有效样本量 ESS），
   确保在胜负接近或高度依赖暗手时诚实拒答，不向学生网络灌输噪声标签。
2. 8 类战略错题可编程自动分类器与三级严重度分级，以及单局上限、最小回合间隔、
   公开盘面指纹与分桶配额去重器。
3. 反确认偏误人类创新盲区筛选器、`series` 确定性 85/15 零泄漏切分与动态遗憾重加权器。
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

import numpy as np

# 对齐 feat4::Verb 与 endgame_common.py 的稳定动作动词编号。
VERB_STOP = 0
VERB_PASS = 1
VERB_END_TURN = 2
VERB_PLAY = 5
VERB_PLAY_ALT1 = 6
VERB_PLAY_ALT2 = 7
VERB_HIDE_OR_SET = 8
VERB_REVEAL_OR_FLIP = 9
VERB_MOVE = 10
VERB_ATTACK = 11
VERB_BLOCK = 12
VERB_EQUIP_OR_ATTACH = 13
VERB_ACTIVATE1 = 15
VERB_ACTIVATE2 = 16
VERB_ACTIVATE3 = 17
VERB_RESOURCE_RECYCLE = 19
VERB_SELECT_TARGET = 21
VERB_MULLIGAN_SWAP = 22
VERB_CHOOSE_ORDER = 24
VERB_CHOOSE_ALLOCATE = 25

PASSIVE_VERBS = frozenset({VERB_PASS, VERB_END_TURN})
AGGRESSIVE_VERBS = frozenset({VERB_MOVE, VERB_ATTACK, VERB_PLAY, VERB_PLAY_ALT1, VERB_PLAY_ALT2})
BOARD_CONTEST_VERBS = frozenset(
    {
        VERB_MOVE,
        VERB_ATTACK,
        VERB_PLAY,
        VERB_PLAY_ALT1,
        VERB_PLAY_ALT2,
        VERB_REVEAL_OR_FLIP,
        VERB_ACTIVATE1,
        VERB_ACTIVATE2,
        VERB_ACTIVATE3,
    }
)
SEQUENCING_CHOICE_VERBS = frozenset({VERB_CHOOSE_ORDER, VERB_CHOOSE_ALLOCATE, VERB_SELECT_TARGET})


# ============================================================================
# 一、四重统计弃权判据（不确定性建模与拒答机制）
# ============================================================================


class AbstentionVerdict(StrEnum):
    """多世界配对续演对比的最终可信度裁决"""

    CONFIDENT_BETTER = "CONFIDENT_BETTER"
    """通过全部四重统计门禁且效应量与置信下界均达高置信标准，可明确判定更优动作"""

    SLIGHT_EDGE = "SLIGHT_EDGE"
    """通过全部四重统计门禁但优势幅度较温和，建议展示轻微优势并在训练权重上连续降权"""

    ABSTAIN_CLOSE_MARGIN = "ABSTAIN_CLOSE_MARGIN"
    """配对置信区间跨零、假设检验不显著或效应量过小，胜率接近无法定论"""

    ABSTAIN_HIDDEN_SENSITIVE = "ABSTAIN_HIDDEN_SENSITIVE"
    """不同暗手世界间最优动作频繁反转且分差离散过大，结论高度依赖对手暗手"""

    ABSTAIN_POLICY_DEPENDENT = "ABSTAIN_POLICY_DEPENDENT"
    """公开价值头与终局续演严重分歧，或两个独立检查点给出相反且显著的裁决"""

    ABSTAIN_OOD_DECK = "ABSTAIN_OOD_DECK"
    """闭表构筑假设无兼容解或有效世界权重占比 ESS 过低，拒绝编造多世界胜率"""


@dataclass(frozen=True)
class AbstentionConfig:
    """四重统计弃权判据的超参数配置

    Attributes:
        alpha: 显著性水平上限，默认 0.05。
        bootstrap_samples: 整世界簇 Bootstrap 重抽次数，默认 5000。
        min_effect_size: 进入可行动判定的最小配对胜率均值差，默认 0.04。
        confident_effect_size: 进入高置信判定的最小配对胜率均值差，默认 0.06。
        confident_lcb95: 进入高置信判定的最小配对 95% 置信下界，默认 0.03。
        flip_tie_eps: 判定单个世界是否为非平局分化的容差阈值。
        max_flip_rate: 允许的最大跨暗手世界最优动作反转率上限，默认 0.35。
        max_iqr: 与反转率联动触发暗手敏感弃权的四分位距上限，默认 0.30。
        max_value_rollout_gap: 公开价值头与续演终局均值允许的最大绝对偏差，默认 0.25。
        min_world_ess_ratio: 闭表世界重要性权重最小有效样本比 ESS / W，默认 0.30。
        seed: Bootstrap 确定性随机种子。
    """

    alpha: float = 0.05
    bootstrap_samples: int = 5000
    min_effect_size: float = 0.04
    confident_effect_size: float = 0.06
    confident_lcb95: float = 0.03
    flip_tie_eps: float = 1e-6
    max_flip_rate: float = 0.35
    max_iqr: float = 0.30
    max_value_rollout_gap: float = 0.25
    min_world_ess_ratio: float = 0.30
    seed: int = 20261225


@dataclass(frozen=True)
class PairedWorldComparison:
    """同一决策点在 CRN 配对隐藏世界下的多分支续演结果

    Attributes:
        q_best_worlds: 候选最优动作在各兼容世界内的续演胜率均值列表，长度 W。
        q_played_worlds: 实际执行动作（或次优动作）在同 W 个配对世界内的续演胜率均值列表。
        world_weights: 可选世界重要性权重列表，缺省视为均匀等权。
        v_pub: 可选当前决策点的公开价值头胜率估计（[0, 1]）。
        secondary_q_best_worlds: 可选第二独立检查点对候选最优动作的配对续演均值。
        secondary_q_played_worlds: 可选第二独立检查点对实际动作的配对续演均值。
        confirm_q_best_worlds: 可选二阶段独立确认世界组的最优动作续演均值（防选择偏误）。
        confirm_q_played_worlds: 可选二阶段独立确认世界组的实际动作续演均值。
        compatible_hypotheses: 闭表模式下的兼容对手构筑假设数量；为 0 时直接触发 OOD 弃权。
    """

    q_best_worlds: Sequence[float]
    q_played_worlds: Sequence[float]
    world_weights: Sequence[float] | None = None
    v_pub: float | None = None
    secondary_q_best_worlds: Sequence[float] | None = None
    secondary_q_played_worlds: Sequence[float] | None = None
    confirm_q_best_worlds: Sequence[float] | None = None
    confirm_q_played_worlds: Sequence[float] | None = None
    compatible_hypotheses: int | None = None


@dataclass(frozen=True)
class AbstentionReport:
    """四重统计弃权检验的结构化诊断报告

    Attributes:
        verdict: 最终六档裁决标签。
        is_abstained: 是否触发拒答/弃权。
        is_actionable: 是否可输出确定性的动作优劣建议。
        num_worlds: 参与统计推断的有效世界数 W。
        mean_best: 候选最优动作的期望胜率。
        mean_played: 实际动作的期望胜率。
        mean_diff: 配对胜率差均值 E[Q(a*) - Q(a_played)]。
        world_std_best: 最优动作的跨世界标准差（刻画暗手/牌序随机不确定性）。
        world_std_played: 实际动作的跨世界标准差。
        paired_std: 同世界配对差值的标准差（刻画动作×暗手交互不确定性）。
        ci95_low: 整世界簇 Bootstrap 95% 置信下界。
        ci95_high: 整世界簇 Bootstrap 95% 置信上界。
        sign_test_p: 双侧精确二项符号检验 p 值。
        wilcoxon_p: 双侧配对 Wilcoxon 符号秩检验 p 值。
        flip_rate: 跨暗手世界最优动作反转率 rho_flip。
        iqr_diff: 配对差值四分位距 IQR(D_w)。
        value_rollout_gap: 公开价值头与续演终局胜率的绝对偏差（未提供 v_pub 时为 None）。
        secondary_conflict: 双独立检查点是否出现相反且各自显著的符号冲突。
        world_ess_ratio: 世界权重的有效样本占比 ESS / W。
        training_label_weight: 供离线诊断/软标签使用的安全权重（弃权严格为 0.0）。
        recommend_rl_reset: 是否推荐送入在线 RL 残局重置池自演（而非 SFT 硬标）。
        reason_zh: 面向复盘 UI 与审计日志的诚实中文说明。
    """

    verdict: AbstentionVerdict
    is_abstained: bool
    is_actionable: bool
    num_worlds: int
    mean_best: float
    mean_played: float
    mean_diff: float
    world_std_best: float
    world_std_played: float
    paired_std: float
    ci95_low: float
    ci95_high: float
    sign_test_p: float
    wilcoxon_p: float
    flip_rate: float
    iqr_diff: float
    value_rollout_gap: float | None
    secondary_conflict: bool
    world_ess_ratio: float
    training_label_weight: float
    recommend_rl_reset: bool
    reason_zh: str


def compute_world_ess_ratio(weights: Sequence[float] | None, num_worlds: int) -> float:
    """计算世界重要性权重的归一化有效样本占比 ESS / W

    Args:
        weights: 长度为 W 的非负权重序列，为 None 时按等权处理。
        num_worlds: 采样世界总数 W。

    Returns:
        位于 [0.0, 1.0] 的有效样本比例。

    Raises:
        ValueError: 权重长度与世界数不符，或包含负数/非有限值。
    """
    if num_worlds <= 0:
        return 0.0
    if weights is None:
        return 1.0
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != num_worlds:
        raise ValueError(f"world_weights 长度 ({len(arr)}) 必须等于世界数 ({num_worlds})")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("world_weights 必须全部为有限非负数")
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    denom = float(np.square(arr).sum())
    if denom <= 0.0:
        return 0.0
    ess = (total * total) / denom
    return float(min(1.0, max(0.0, ess / float(num_worlds))))


def exact_two_sided_sign_test_p(diffs: np.ndarray, *, tie_eps: float = 1e-6) -> float:
    """计算配对差值的精确双侧二项符号检验 p 值

    Args:
        diffs: 一维同世界配对差值数组。
        tie_eps: 判定为平局的绝对值容差。

    Returns:
        精确双侧 p 值，位于 [0.0, 1.0]。
    """
    pos = int(np.sum(diffs > tie_eps))
    neg = int(np.sum(diffs < -tie_eps))
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    # 在对数域累加避免大 n 时 2**n 浮点溢出。
    log_denom = n * math.log(2.0)
    tail = sum(
        math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom) for i in range(k + 1)
    )
    return float(min(1.0, max(0.0, 2.0 * tail)))


def wilcoxon_signed_rank_p(diffs: np.ndarray, *, tie_eps: float = 1e-6) -> float:
    """计算配对差值的双侧 Wilcoxon 符号秩检验 p 值（零外部 SciPy 依赖）

    对无平局且有效非零对数 n <= 20 的样本采用精确子集和动态规划求尾概率；
    对存在平局或 n > 20 的样本采用带平局方差修正与连续性修正的正态近似。

    Args:
        diffs: 一维同世界配对差值数组。
        tie_eps: 判定为零差平局的绝对值容差。

    Returns:
        双侧 p 值，位于 [0.0, 1.0]。
    """
    nonzero = diffs[np.abs(diffs) > tie_eps]
    n = len(nonzero)
    if n == 0:
        return 1.0

    abs_vals = np.abs(nonzero)
    order = np.argsort(abs_vals, kind="mergesort")
    sorted_abs = abs_vals[order]
    ranks = np.empty(n, dtype=np.float64)
    tie_counts: list[int] = []

    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(sorted_abs[j] - sorted_abs[i]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        if j - i > 1:
            tie_counts.append(j - i)
        i = j

    w_pos = float(np.sum(ranks[nonzero > tie_eps]))
    w_neg = float(np.sum(ranks[nonzero < -tie_eps]))
    stat = min(w_pos, w_neg)

    # 无平局小样本精确分布 DP：统计和 <= floor(stat) 的符号组合数。
    if not tie_counts and n <= 20:
        target = int(math.floor(stat + 1e-9))
        max_sum = n * (n + 1) // 2
        dp = [0] * (max_sum + 1)
        dp[0] = 1
        for r in range(1, n + 1):
            for s in range(max_sum, r - 1, -1):
                dp[s] += dp[s - r]
        tail_ways = sum(dp[: min(target, max_sum) + 1])
        return float(min(1.0, max(0.0, 2.0 * tail_ways / float(1 << n))))

    mean_w = n * (n + 1) / 4.0
    tie_corr = sum(t * (t * t - 1) for t in tie_counts)
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 1e-12:
        return 1.0
    z = (abs(w_pos - mean_w) - 0.5) / math.sqrt(var_w)
    if z <= 0.0:
        return 1.0
    return float(min(1.0, max(0.0, math.erfc(z / math.sqrt(2.0)))))


def paired_cluster_bootstrap_ci(
    diffs: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    n_samples: int = 5000,
    alpha: float = 0.05,
    seed: int = 20261225,
) -> tuple[float, float]:
    """按世界整簇执行 Bootstrap 重抽样，返回双侧 (1 - alpha) 置信区间

    Args:
        diffs: 一维同世界配对差值数组，长度 W。
        weights: 可选已归一化世界权重数组，长度 W。
        n_samples: Bootstrap 重抽次数。
        alpha: 显著性水平，默认 0.05 对应 95% 区间。
        seed: 确定性随机种子。

    Returns:
        `(ci_low, ci_high)` 二元组。

    Raises:
        ValueError: 数组为空或重抽次数非正。
    """
    n = len(diffs)
    if n == 0:
        raise ValueError("diffs 不能为空")
    if n_samples <= 0:
        raise ValueError("n_samples 必须为正整数")
    if n == 1 or float(np.ptp(diffs)) <= 1e-15:
        val = float(diffs[0])
        return val, val

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_samples, n))
    sampled = diffs[idx]
    if weights is None:
        means = sampled.mean(axis=1)
    else:
        w_samp = weights[idx]
        w_sum = w_samp.sum(axis=1)
        means = np.where(w_sum > 0.0, (sampled * w_samp).sum(axis=1) / np.maximum(w_sum, 1e-30), 0.0)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


def _normalize_world_arrays(
    q_best: Sequence[float],
    q_played: Sequence[float],
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    best = np.asarray(q_best, dtype=np.float64)
    played = np.asarray(q_played, dtype=np.float64)
    if best.ndim != 1 or played.ndim != 1 or len(best) != len(played):
        raise ValueError("q_best_worlds 与 q_played_worlds 必须为等长一维序列")
    if len(best) == 0:
        raise ValueError("配对世界数 W 必须至少为 1")
    if not (np.all(np.isfinite(best)) and np.all(np.isfinite(played))):
        raise ValueError("续演胜率包含非有限数值")
    w_norm: np.ndarray | None = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or len(w_arr) != len(best):
            raise ValueError("world_weights 长度必须与世界数一致")
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError("world_weights 必须为有限非负数")
        w_sum = float(w_arr.sum())
        w_norm = (w_arr / w_sum) if w_sum > 0.0 else np.zeros_like(w_arr)
    return best, played, w_norm


def _weighted_mean_and_std(values: np.ndarray, weights: np.ndarray | None) -> tuple[float, float]:
    if weights is None or float(weights.sum()) <= 0.0:
        mean = float(values.mean())
        std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        return mean, std
    mean = float(np.sum(values * weights))
    var = float(np.sum(weights * np.square(values - mean)))
    return mean, math.sqrt(max(0.0, var))


def _check_secondary_conflict(
    primary_mean: float,
    primary_ci_low: float,
    primary_ci_high: float,
    comparison: PairedWorldComparison,
    cfg: AbstentionConfig,
) -> bool:
    if comparison.secondary_q_best_worlds is None or comparison.secondary_q_played_worlds is None:
        return False
    sec_best, sec_played, _ = _normalize_world_arrays(
        comparison.secondary_q_best_worlds,
        comparison.secondary_q_played_worlds,
    )
    sec_diffs = sec_best - sec_played
    sec_mean = float(sec_diffs.mean())
    sec_low, sec_high = paired_cluster_bootstrap_ci(
        sec_diffs,
        n_samples=min(cfg.bootstrap_samples, 2000),
        alpha=cfg.alpha,
        seed=cfg.seed ^ 0x5A5A5A5A,
    )
    primary_pos = primary_mean >= cfg.min_effect_size and primary_ci_low > 0.0
    primary_neg = primary_mean <= -cfg.min_effect_size and primary_ci_high < 0.0
    secondary_pos = sec_mean >= cfg.min_effect_size and sec_low > 0.0
    secondary_neg = sec_mean <= -cfg.min_effect_size and sec_high < 0.0
    return (primary_pos and secondary_neg) or (primary_neg and secondary_pos)


def evaluate_abstention(
    comparison: PairedWorldComparison,
    *,
    cfg: AbstentionConfig | None = None,
) -> AbstentionReport:
    """执行四重统计弃权判据，区分暗手随机方差与真实决策比较不确定性

    若传入二阶段独立确认世界组（`confirm_q_best_worlds` / `confirm_q_played_worlds`），
    核心统计推断与置信区间默认以独立确认组为准，消除初筛选择偏误（Winner's Curse）。

    Args:
        comparison: 同世界配对续演对比输入。
        cfg: 可选弃权阈值配置，缺省使用标准配置。

    Returns:
        包含裁决标签、全部统计量、安全训练权重与中文解释的 `AbstentionReport`。

    Raises:
        ValueError: 输入世界序列为空、长度不一致或含非法数值。
    """
    config = cfg or AbstentionConfig()
    use_confirm = comparison.confirm_q_best_worlds is not None and comparison.confirm_q_played_worlds is not None
    raw_best = comparison.confirm_q_best_worlds if use_confirm else comparison.q_best_worlds
    raw_played = comparison.confirm_q_played_worlds if use_confirm else comparison.q_played_worlds
    raw_weights = None if use_confirm else comparison.world_weights
    assert raw_best is not None and raw_played is not None

    best, played, w_norm = _normalize_world_arrays(raw_best, raw_played, raw_weights)
    num_worlds = len(best)
    ess_ratio = compute_world_ess_ratio(raw_weights, num_worlds)
    diffs = best - played

    mean_best, std_best = _weighted_mean_and_std(best, w_norm)
    mean_played, std_played = _weighted_mean_and_std(played, w_norm)
    mean_diff, std_diff = _weighted_mean_and_std(diffs, w_norm)

    ci_low, ci_high = paired_cluster_bootstrap_ci(
        diffs,
        weights=w_norm,
        n_samples=config.bootstrap_samples,
        alpha=config.alpha,
        seed=config.seed,
    )
    sign_p = exact_two_sided_sign_test_p(diffs, tie_eps=config.flip_tie_eps)
    wilcoxon_p = wilcoxon_signed_rank_p(diffs, tie_eps=config.flip_tie_eps)

    non_tie_mask = np.abs(diffs) > config.flip_tie_eps
    non_tie_count = int(np.sum(non_tie_mask))
    flip_count = int(np.sum(diffs < -config.flip_tie_eps))
    flip_rate = float(flip_count / non_tie_count) if non_tie_count > 0 else 0.0
    iqr_diff = float(np.quantile(diffs, 0.75) - np.quantile(diffs, 0.25))

    val_gap = abs(mean_best - float(comparison.v_pub)) if comparison.v_pub is not None else None
    sec_conflict = _check_secondary_conflict(mean_diff, ci_low, ci_high, comparison, config)

    # 盘面仍具可逆转博弈空间（非必死垃圾局或必胜碾压局）时，暗手敏感/模型分歧局最适合送入在线 RL 自演。
    is_reversible_tension = 0.15 <= max(mean_best, mean_played) <= 0.90 and min(mean_best, mean_played) <= 0.85

    # Gate 4：闭表构筑假设覆盖不足 / 世界权重坍缩。
    if (comparison.compatible_hypotheses is not None and comparison.compatible_hypotheses <= 0) or (
        ess_ratio < config.min_world_ess_ratio
    ):
        return AbstentionReport(
            verdict=AbstentionVerdict.ABSTAIN_OOD_DECK,
            is_abstained=True,
            is_actionable=False,
            num_worlds=num_worlds,
            mean_best=mean_best,
            mean_played=mean_played,
            mean_diff=mean_diff,
            world_std_best=std_best,
            world_std_played=std_played,
            paired_std=std_diff,
            ci95_low=ci_low,
            ci95_high=ci_high,
            sign_test_p=sign_p,
            wilcoxon_p=wilcoxon_p,
            flip_rate=flip_rate,
            iqr_diff=iqr_diff,
            value_rollout_gap=val_gap,
            secondary_conflict=sec_conflict,
            world_ess_ratio=ess_ratio,
            training_label_weight=0.0,
            recommend_rl_reset=False,
            reason_zh=(
                f"闭表构筑假设支撑不足（ESS/W={ess_ratio:.2f} < {config.min_world_ess_ratio:.2f}），"
                "当前信息不足以支撑多世界定论。"
            ),
        )

    # Gate 3：估值头与终局续演严重背离，或双检查点给出相反且显著裁决。
    if sec_conflict or (val_gap is not None and val_gap > config.max_value_rollout_gap):
        reason = (
            "两个独立检查点续演给出相反且显著的优劣裁决，当前策略评估尚不稳定，拒绝强下定论。"
            if sec_conflict
            else (
                f"公开价值头（{comparison.v_pub:.1%}）与终局续演均值（{mean_best:.1%}）偏差达 "
                f"{val_gap:.1%}，超过阈值 {config.max_value_rollout_gap:.1%}，暂无法可靠定论。"
            )
        )
        return AbstentionReport(
            verdict=AbstentionVerdict.ABSTAIN_POLICY_DEPENDENT,
            is_abstained=True,
            is_actionable=False,
            num_worlds=num_worlds,
            mean_best=mean_best,
            mean_played=mean_played,
            mean_diff=mean_diff,
            world_std_best=std_best,
            world_std_played=std_played,
            paired_std=std_diff,
            ci95_low=ci_low,
            ci95_high=ci_high,
            sign_test_p=sign_p,
            wilcoxon_p=wilcoxon_p,
            flip_rate=flip_rate,
            iqr_diff=iqr_diff,
            value_rollout_gap=val_gap,
            secondary_conflict=sec_conflict,
            world_ess_ratio=ess_ratio,
            training_label_weight=0.0,
            recommend_rl_reset=is_reversible_tension,
            reason_zh=reason,
        )

    # Gate 2：暗手世界反转率与分差 IQR 同时过高（高度依赖对手暗手，应转为条件建议）。
    if flip_rate > config.max_flip_rate and iqr_diff > config.max_iqr:
        return AbstentionReport(
            verdict=AbstentionVerdict.ABSTAIN_HIDDEN_SENSITIVE,
            is_abstained=True,
            is_actionable=False,
            num_worlds=num_worlds,
            mean_best=mean_best,
            mean_played=mean_played,
            mean_diff=mean_diff,
            world_std_best=std_best,
            world_std_played=std_played,
            paired_std=std_diff,
            ci95_low=ci_low,
            ci95_high=ci_high,
            sign_test_p=sign_p,
            wilcoxon_p=wilcoxon_p,
            flip_rate=flip_rate,
            iqr_diff=iqr_diff,
            value_rollout_gap=val_gap,
            secondary_conflict=sec_conflict,
            world_ess_ratio=ess_ratio,
            training_label_weight=0.0,
            recommend_rl_reset=is_reversible_tension,
            reason_zh=(
                f"高度依赖对手暗手（{flip_rate:.0%} 暗手世界中最优动作反转，分差 IQR={iqr_diff:.1%}），"
                "无绝对定论，建议结合读牌条件拆解。"
            ),
        )

    # Gate 1：配对置信区间跨零、非参数检验不显著或均值差低于最小效应量。
    p_eff = wilcoxon_p if non_tie_count >= 5 else sign_p
    if ci_low <= 0.0 or p_eff > config.alpha or mean_diff < config.min_effect_size:
        return AbstentionReport(
            verdict=AbstentionVerdict.ABSTAIN_CLOSE_MARGIN,
            is_abstained=True,
            is_actionable=False,
            num_worlds=num_worlds,
            mean_best=mean_best,
            mean_played=mean_played,
            mean_diff=mean_diff,
            world_std_best=std_best,
            world_std_played=std_played,
            paired_std=std_diff,
            ci95_low=ci_low,
            ci95_high=ci_high,
            sign_test_p=sign_p,
            wilcoxon_p=wilcoxon_p,
            flip_rate=flip_rate,
            iqr_diff=iqr_diff,
            value_rollout_gap=val_gap,
            secondary_conflict=sec_conflict,
            world_ess_ratio=ess_ratio,
            training_label_weight=0.0,
            recommend_rl_reset=False,
            reason_zh=(
                f"胜率接近无法定论（配对差 {mean_diff:+.1%}，95% 区间 [{ci_low:+.1%}, {ci_high:+.1%}]，"
                f"p={p_eff:.3f}）。"
            ),
        )

    # 通过全部四重统计门禁：按效应量与置信下界区分高置信与轻微优势。
    if mean_diff >= config.confident_effect_size and ci_low >= config.confident_lcb95:
        return AbstentionReport(
            verdict=AbstentionVerdict.CONFIDENT_BETTER,
            is_abstained=False,
            is_actionable=True,
            num_worlds=num_worlds,
            mean_best=mean_best,
            mean_played=mean_played,
            mean_diff=mean_diff,
            world_std_best=std_best,
            world_std_played=std_played,
            paired_std=std_diff,
            ci95_low=ci_low,
            ci95_high=ci_high,
            sign_test_p=sign_p,
            wilcoxon_p=wilcoxon_p,
            flip_rate=flip_rate,
            iqr_diff=iqr_diff,
            value_rollout_gap=val_gap,
            secondary_conflict=sec_conflict,
            world_ess_ratio=ess_ratio,
            training_label_weight=1.0,
            recommend_rl_reset=is_reversible_tension,
            reason_zh=(
                f"推荐动作显著更优（{mean_best:.1%} vs {mean_played:.1%}，配对差 "
                f"{mean_diff:+.1%} [{ci_low:+.1%}, {ci_high:+.1%}]）。"
            ),
        )

    soft_weight = float(min(1.0, max(0.0, ci_low / 0.10)))
    return AbstentionReport(
        verdict=AbstentionVerdict.SLIGHT_EDGE,
        is_abstained=False,
        is_actionable=True,
        num_worlds=num_worlds,
        mean_best=mean_best,
        mean_played=mean_played,
        mean_diff=mean_diff,
        world_std_best=std_best,
        world_std_played=std_played,
        paired_std=std_diff,
        ci95_low=ci_low,
        ci95_high=ci_high,
        sign_test_p=sign_p,
        wilcoxon_p=wilcoxon_p,
        flip_rate=flip_rate,
        iqr_diff=iqr_diff,
        value_rollout_gap=val_gap,
        secondary_conflict=sec_conflict,
        world_ess_ratio=ess_ratio,
        training_label_weight=soft_weight,
        recommend_rl_reset=is_reversible_tension,
        reason_zh=(
            f"推荐动作略占优势（{mean_best:.1%} vs {mean_played:.1%}，配对差 "
            f"{mean_diff:+.1%} [{ci_low:+.1%}, {ci_high:+.1%}]）。"
        ),
    )


# ============================================================================
# 二、8 类战略错题可编程自动分类器与防刷屏去重器
# ============================================================================


class BlunderCategory(StrEnum):
    """8 类战略错题分类标签（① 错过斩杀拆分为直接与组合两档）"""

    MISSED_LETHAL_DIRECT = "MISSED_LETHAL_DIRECT"
    """①a 错过单步明牌直接斩杀"""

    MISSED_LETHAL_COMBO = "MISSED_LETHAL_COMBO"
    """①b 错过两回合内多步组合斩杀"""

    UNDEFENDED_OPP_LETHAL = "UNDEFENDED_OPP_LETHAL"
    """② 未防对手斩杀或面对公开必败未交有效防守"""

    BATTLEFIELD_OVERCOMMIT = "BATTLEFIELD_OVERCOMMIT"
    """③ 主阶段战场过度投入导致反打清场或失去留守与留费"""

    BAD_RETREAT_OR_CONCEDE = "BAD_RETREAT_OR_CONCEDE"
    """④ 错误撤退、过早过回合或放弃可争夺/可守住的战场"""

    MANA_OR_COUNTER_MISPLAY = "MANA_OR_COUNTER_MISPLAY"
    """⑤ 交锋/链响应时机失误或主阶段盲目耗空费用失去反制能力"""

    COMBO_ORDER_ERROR = "COMBO_ORDER_ERROR"
    """⑥ 同回合组合技、触发排序、分伤或目标选择次序错误"""

    MULLIGAN_ERROR = "MULLIGAN_ERROR"
    """⑦ Turn 0 起手调度换牌组合错误"""

    CROSS_TURN_RESOURCE_ERROR = "CROSS_TURN_RESOURCE_ERROR"
    """⑧ 跨回合符文产能、手牌续航或长期节奏规划失误"""


class BlunderSeverity(StrEnum):
    """错题胜率损失三级严重度"""

    NONE = "none"
    """未达到错题门槛或触发不确定性弃权"""

    INACCURACY = "inaccuracy"
    """轻微不精准（配对胜率损失 [0.06, 0.12)）"""

    MISTAKE = "mistake"
    """明显失误（配对胜率损失 [0.12, 0.22)）"""

    BLUNDER = "blunder"
    """严重漏招/败着（配对胜率损失 >= 0.22）"""


@dataclass(frozen=True)
class DecisionFeatureSnapshot:
    """单个决策点的规则统计量、动作动词与 `trans28.v1` 特征快照

    Attributes:
        game_id: 对局唯一标识。
        series_id: 系列赛（BO1/BO3）标识，用于 85/15 严格隔离切分。
        turn: 当前回合号（起手调度为 0）。
        step: 对局内决策步序号。
        actor: 当前行动席位（0 或 1）。
        phase_tag: 窗口标签（`main` / `chain` / `battle` / `choice` / `trigger` / `mulligan`）。
        public_board_fingerprint: 公开盘面规范 SHA-256 指纹（来自 `endgame_metrics_for_slots`）。
        legend_pair: 双方传奇标识对（用于分桶配额去重）。
        points_to_win_actor: 行动方距获胜目标所需分数。
        points_to_win_opp: 对手距获胜目标所需分数。
        occupied_battlefields: 当前有单位/盖牌占驻的战场数。
        contested_battlefields: 当前双方争夺或交锋中的战场数。
        concealed_count: 场上暗置盖伏牌数量。
        is_chain_window: 是否处于法术/技能链响应窗口。
        is_showdown: 是否处于交锋窗口。
        actor_available_resources: 行动方当前可用总资源。
        opp_available_resources: 对手当前可用总资源。
        played_verb: 实际动作首动词编号（`feat4::Verb`）。
        best_verb: 候选更优动作首动词编号（`feat4::Verb`）。
        played_trans28: 可选实际动作对应的 28 维公开前向模拟摘要。
        best_trans28: 可选更优动作对应的 28 维公开前向模拟摘要。
        all_pass_own_lethal: 公开全让过探针下己方是否直接斩杀。
        all_pass_opp_lethal: 公开全让过探针下对手是否直接斩杀。
        all_pass_provably_lost: 公开全让过探针下己方是否明牌必败。
        best_win_within_2_turns_prob: 选更优动作后在 2 回合内终局获胜的概率。
        opp_win_within_1_turn_after_played_prob: 选实际动作后在 1 回合内被对手终结的概率。
        played_commits_to_battlefield: 实际动作向战场额外投入的单位数量。
        best_commits_to_battlefield: 更优动作向战场额外投入的单位数量。
        played_followup_own_unit_delta: 实际动作在随后 1–2 回合造成的己方单位净变化均值。
        played_retreats_from_battlefield: 实际动作是否主动撤离或放弃占场。
        has_instant_response_in_hand_or_hidden: 己方手牌或盖伏区是否存在可即时响应牌。
        min_reaction_cost: 手牌/盖伏区即时响应牌所需的最小留费门槛。
        best_keeps_counter_response_next_turn: 选更优动作后是否在随后 1 回合成功触发反制响应。
        played_action_in_best_pv_same_turn: 实际动作对应牌/招是否出现在更优动作的同回合主变线中。
        uses_rune_recycle_or_ramp: 任一对比动作是否涉及符文回收/跳费/长期资源转换。
        short_term_vpub_gap_1turn: 两分支在 1 回合后的短期公开胜率差绝对值。
        ai_prob_for_human_action: 主网赋予人类实际动作的先验概率（用于创新盲区识别）。
    """

    game_id: str
    series_id: str
    turn: int
    step: int
    actor: int
    phase_tag: str
    public_board_fingerprint: str
    legend_pair: str = "unknown_vs_unknown"
    points_to_win_actor: int = 8
    points_to_win_opp: int = 8
    occupied_battlefields: int = 0
    contested_battlefields: int = 0
    concealed_count: int = 0
    is_chain_window: bool = False
    is_showdown: bool = False
    actor_available_resources: int = 0
    opp_available_resources: int = 0
    played_verb: int = VERB_PASS
    best_verb: int = VERB_PASS
    played_trans28: Sequence[float] | None = None
    best_trans28: Sequence[float] | None = None
    all_pass_own_lethal: bool = False
    all_pass_opp_lethal: bool = False
    all_pass_provably_lost: bool = False
    best_win_within_2_turns_prob: float = 0.0
    opp_win_within_1_turn_after_played_prob: float = 0.0
    played_commits_to_battlefield: int = 0
    best_commits_to_battlefield: int = 0
    played_followup_own_unit_delta: float = 0.0
    played_retreats_from_battlefield: bool = False
    has_instant_response_in_hand_or_hidden: bool = False
    min_reaction_cost: int = 0
    best_keeps_counter_response_next_turn: bool = False
    played_action_in_best_pv_same_turn: bool = False
    uses_rune_recycle_or_ramp: bool = False
    short_term_vpub_gap_1turn: float | None = None
    ai_prob_for_human_action: float | None = None


@dataclass(frozen=True)
class BlunderClassification:
    """单个决策点的错题自动分类、严重度与入库资格结果

    Attributes:
        snapshot: 原始决策点特征快照。
        abstention: 四重统计弃权报告。
        category: 命中的 8 类战略错题标签；弃权或未过门槛时为 None。
        severity: 三级严重度分级。
        eligible_for_blunder_bank: 是否具备进入错题残局库的资格。
        eligible_for_rl_reset: 是否适合做中盘残局重置（起手调度单列开局库，不进中盘快照槽）。
        pool_weight: 建议残局池初始抽样权重（默认 1.0，人类创新盲区可提升至 3.0）。
        diagnostic_note: 命中规则的简短中文说明。
    """

    snapshot: DecisionFeatureSnapshot
    abstention: AbstentionReport
    category: BlunderCategory | None
    severity: BlunderSeverity
    eligible_for_blunder_bank: bool
    eligible_for_rl_reset: bool
    pool_weight: float
    diagnostic_note: str


def _grade_severity(delta_q: float) -> BlunderSeverity:
    if delta_q >= 0.22:
        return BlunderSeverity.BLUNDER
    if delta_q >= 0.12:
        return BlunderSeverity.MISTAKE
    if delta_q >= 0.06:
        return BlunderSeverity.INACCURACY
    return BlunderSeverity.NONE


def _trans_val(vec: Sequence[float] | None, index: int, default: float = 0.0) -> float:
    if vec is None or index >= len(vec):
        return default
    return float(vec[index])


def _turn_bucket(turn: int) -> str:
    if turn == 0:
        return "t0_mulligan"
    if turn <= 4:
        return "t1_4"
    if turn <= 7:
        return "t5_7"
    return "t8_plus"


def classify_strategic_blunder(
    snapshot: DecisionFeatureSnapshot,
    comparison: PairedWorldComparison,
    *,
    abstention_cfg: AbstentionConfig | None = None,
) -> BlunderClassification:
    """结合四重统计弃权门禁与引擎/trans28 特征对决策点执行 8 类战略错题自动分类

    Args:
        snapshot: 决策点的盘面、动作与前向模拟特征快照。
        comparison: 同世界配对多分支续演对比结果。
        abstention_cfg: 可选统计弃权配置。

    Returns:
        结构化 `BlunderClassification`，含弃权报告、错题大类、严重度与入库建议。
    """
    report = evaluate_abstention(comparison, cfg=abstention_cfg)
    if report.is_abstained:
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=None,
            severity=BlunderSeverity.NONE,
            eligible_for_blunder_bank=False,
            eligible_for_rl_reset=report.recommend_rl_reset and snapshot.phase_tag != "mulligan",
            pool_weight=1.0 if report.recommend_rl_reset else 0.0,
            diagnostic_note=f"触发统计弃权（{report.verdict.value}），拒绝生成错题标签。",
        )

    delta_q = report.mean_diff
    severity = _grade_severity(delta_q)

    # ⑦ 起手调度错误：Turn 0 独立门槛（delta_q >= 0.08 且 LCB95 > 0.02），不进中盘快照槽。
    if snapshot.phase_tag == "mulligan" or snapshot.turn == 0 or snapshot.played_verb == VERB_MULLIGAN_SWAP:
        if delta_q >= 0.08 and report.ci95_low > 0.02:
            return BlunderClassification(
                snapshot=snapshot,
                abstention=report,
                category=BlunderCategory.MULLIGAN_ERROR,
                severity=severity,
                eligible_for_blunder_bank=True,
                eligible_for_rl_reset=False,
                pool_weight=1.0,
                diagnostic_note="起手换牌组合显著劣于最优调度方案，归入开局调度错题集。",
            )
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=None,
            severity=BlunderSeverity.NONE,
            eligible_for_blunder_bank=False,
            eligible_for_rl_reset=False,
            pool_weight=0.0,
            diagnostic_note="起手调度胜率差未达 0.08 错题门槛。",
        )

    # 无解烂局与平庸碾压护栏（允许救命/斩杀类大幅逆转例外放行）。
    max_q = max(report.mean_best, report.mean_played)
    min_q = min(report.mean_best, report.mean_played)
    is_lethal_reversal = report.mean_best >= 0.70 and report.mean_played <= 0.45
    if not is_lethal_reversal and (max_q < 0.20 or min_q > 0.85):
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=None,
            severity=BlunderSeverity.NONE,
            eligible_for_blunder_bank=False,
            eligible_for_rl_reset=False,
            pool_weight=0.0,
            diagnostic_note="处于一边倒无解烂局或必胜垃圾时间，按护栏过滤。",
        )

    if report.ci95_low < 0.03 or delta_q < 0.12:
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=None,
            severity=severity,
            eligible_for_blunder_bank=False,
            eligible_for_rl_reset=False,
            pool_weight=0.0,
            diagnostic_note="胜率损失或置信下界未达到战略错题入库门槛。",
        )

    played_t28 = snapshot.played_trans28
    best_t28 = snapshot.best_trans28

    # ① 错过斩杀（直接单步斩杀 vs 两回合内组合斩杀）。
    if snapshot.points_to_win_actor <= 2 and delta_q >= 0.20 and report.mean_played <= 0.65:
        if _trans_val(best_t28, 0) >= 0.99 or snapshot.all_pass_own_lethal:
            return BlunderClassification(
                snapshot=snapshot,
                abstention=report,
                category=BlunderCategory.MISSED_LETHAL_DIRECT,
                severity=severity,
                eligible_for_blunder_bank=True,
                eligible_for_rl_reset=True,
                pool_weight=1.0,
                diagnostic_note="赛点阶段错过公开可证的直接斩杀路径。",
            )
        if snapshot.best_win_within_2_turns_prob >= 0.90:
            return BlunderClassification(
                snapshot=snapshot,
                abstention=report,
                category=BlunderCategory.MISSED_LETHAL_COMBO,
                severity=severity,
                eligible_for_blunder_bank=True,
                eligible_for_rl_reset=True,
                pool_weight=1.5,
                diagnostic_note="赛点阶段错过两回合内高胜率组合斩杀线路。",
            )

    # ② 未防对手斩杀。
    if snapshot.points_to_win_opp <= 2 and delta_q >= 0.18 and report.mean_best >= 0.35:
        passive_on_lethal = (snapshot.all_pass_opp_lethal or snapshot.all_pass_provably_lost) and (
            snapshot.played_verb in PASSIVE_VERBS
        )
        if snapshot.opp_win_within_1_turn_after_played_prob >= 0.85 or passive_on_lethal:
            return BlunderClassification(
                snapshot=snapshot,
                abstention=report,
                category=BlunderCategory.UNDEFENDED_OPP_LETHAL,
                severity=severity,
                eligible_for_blunder_bank=True,
                eligible_for_rl_reset=True,
                pool_weight=1.5,
                diagnostic_note="对手临近致胜分时未采取有效防守或反制，导致一回合内落败。",
            )

    # ⑤ 留费与反制失误（5a 交锋/链窗口 Pass ↔ 非 Pass 反转；5b 主阶段盲目 tap-out 失留费）。
    in_response_window = snapshot.is_chain_window or snapshot.is_showdown or snapshot.phase_tag in ("chain", "battle")
    pass_play_flip = (snapshot.played_verb == VERB_PASS) != (snapshot.best_verb == VERB_PASS)
    if in_response_window and pass_play_flip:
        sub_note = "漏反制" if snapshot.played_verb == VERB_PASS else "误反制/浪费反制"
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=BlunderCategory.MANA_OR_COUNTER_MISPLAY,
            severity=severity,
            eligible_for_blunder_bank=True,
            eligible_for_rl_reset=True,
            pool_weight=1.5,
            diagnostic_note=f"交锋/链响应窗口出现{sub_note}失误。",
        )

    played_end_res = _trans_val(played_t28, 19, default=float(snapshot.actor_available_resources) / 12.0) * 12.0
    best_end_res = _trans_val(best_t28, 19, default=float(snapshot.actor_available_resources) / 12.0) * 12.0
    if (
        snapshot.phase_tag == "main"
        and snapshot.has_instant_response_in_hand_or_hidden
        and snapshot.min_reaction_cost > 0
        and played_end_res + 1e-6 < float(snapshot.min_reaction_cost) <= best_end_res + 1e-6
        and (snapshot.best_keeps_counter_response_next_turn or best_end_res - played_end_res >= 1.0)
    ):
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=BlunderCategory.MANA_OR_COUNTER_MISPLAY,
            severity=severity,
            eligible_for_blunder_bank=True,
            eligible_for_rl_reset=True,
            pool_weight=1.5,
            diagnostic_note="主阶段过度耗费跌破响应费阈值，错失后续对手回合关键反制。",
        )

    # ⑥ 组合技顺序错误。
    is_choice_order_err = (
        snapshot.phase_tag in ("trigger", "choice") and snapshot.played_verb in SEQUENCING_CHOICE_VERBS
    )
    is_active_sequence_err = (
        snapshot.played_verb not in PASSIVE_VERBS
        and snapshot.best_verb not in PASSIVE_VERBS
        and snapshot.played_action_in_best_pv_same_turn
    )
    if is_choice_order_err or is_active_sequence_err:
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=BlunderCategory.COMBO_ORDER_ERROR,
            severity=severity,
            eligible_for_blunder_bank=True,
            eligible_for_rl_reset=True,
            pool_weight=1.3,
            diagnostic_note="同回合组合出牌、触发排序或分伤结算次序错误。",
        )

    # ③ 战场过度投入。
    over_committed_units = snapshot.played_commits_to_battlefield > snapshot.best_commits_to_battlefield
    aggressive_vs_hold = snapshot.played_verb in AGGRESSIVE_VERBS and (
        snapshot.best_verb in PASSIVE_VERBS or over_committed_units or best_end_res > played_end_res + 0.5
    )
    combat_burn = _trans_val(played_t28, 14) > 0.0 or _trans_val(played_t28, 20) < -0.25
    if (
        snapshot.phase_tag == "main"
        and (over_committed_units or (aggressive_vs_hold and combat_burn))
        and (
            snapshot.played_followup_own_unit_delta <= -2.0
            or over_committed_units
            or best_end_res > played_end_res + 0.5
        )
    ):
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=BlunderCategory.BATTLEFIELD_OVERCOMMIT,
            severity=severity,
            eligible_for_blunder_bank=True,
            eligible_for_rl_reset=True,
            pool_weight=1.2,
            diagnostic_note="主阶段向战场投入过多战力/资源，相比保留基地或局部出击显著亏胜率。",
        )

    # ④ 错误撤退与放弃占场。
    played_ctrl = _trans_val(played_t28, 17)
    best_ctrl = _trans_val(best_t28, 17)
    played_score = _trans_val(played_t28, 2)
    best_score = _trans_val(best_t28, 2)
    contestable = (
        snapshot.occupied_battlefields >= 1 or snapshot.contested_battlefields >= 1 or snapshot.points_to_win_actor <= 3
    )
    if (
        contestable
        and (snapshot.played_verb in PASSIVE_VERBS or snapshot.played_retreats_from_battlefield)
        and (
            best_ctrl > played_ctrl + 1e-6
            or best_score > played_score + 1e-6
            or snapshot.best_verb in BOARD_CONTEST_VERBS
        )
    ):
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=BlunderCategory.BAD_RETREAT_OR_CONCEDE,
            severity=severity,
            eligible_for_blunder_bank=True,
            eligible_for_rl_reset=True,
            pool_weight=1.2,
            diagnostic_note="在可争夺或可守住战场时过早撤退/让过，拱手让出占场与得分权。",
        )

    # ⑧ 跨回合资源规划错误（排除 ①–⑦ 后的中后期主阶段长期节奏/续航分化）。
    played_hand_delta = _trans_val(played_t28, 21)
    best_hand_delta = _trans_val(best_t28, 21)
    resource_signal = (
        snapshot.uses_rune_recycle_or_ramp
        or snapshot.played_verb == VERB_RESOURCE_RECYCLE
        or snapshot.best_verb == VERB_RESOURCE_RECYCLE
        or (snapshot.short_term_vpub_gap_1turn is not None and snapshot.short_term_vpub_gap_1turn < 0.06)
        or abs(best_hand_delta - played_hand_delta) >= 0.12
        or abs(best_end_res - played_end_res) >= 1.0
    )
    if snapshot.turn >= 3 and snapshot.phase_tag == "main" and resource_signal:
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=BlunderCategory.CROSS_TURN_RESOURCE_ERROR,
            severity=severity,
            eligible_for_blunder_bank=True,
            eligible_for_rl_reset=True,
            pool_weight=1.0,
            diagnostic_note="短期盘面差距不明显，但在跨回合符文产能、手牌续航或长期节奏上显著落后。",
        )

    # 中后期其它有效主阶段战略失误归入 ⑧ 兜底，保证无孤儿遗漏。
    if snapshot.turn >= 3 and snapshot.phase_tag == "main":
        return BlunderClassification(
            snapshot=snapshot,
            abstention=report,
            category=BlunderCategory.CROSS_TURN_RESOURCE_ERROR,
            severity=severity,
            eligible_for_blunder_bank=True,
            eligible_for_rl_reset=True,
            pool_weight=1.0,
            diagnostic_note="中后期主阶段跨回合布局偏离最优路线。",
        )

    return BlunderClassification(
        snapshot=snapshot,
        abstention=report,
        category=None,
        severity=severity,
        eligible_for_blunder_bank=False,
        eligible_for_rl_reset=False,
        pool_weight=0.0,
        diagnostic_note="前期非典型窗口小分歧，不归入 8 类核心战略错题库。",
    )


@dataclass
class BlunderBankDeduplicator:
    """错题残局库防刷屏去重与分桶配额控制器

    执行四项硬约束：
    1. 公开盘面指纹全局唯一去重；
    2. 同一局最多保留 `max_per_game`（默认 2）道错题；
    3. 同一局内任意两道错题回合间隔至少 `min_turn_gap`（默认 2 回合），防止烂局滚雪球连报错题；
    4. 按 `(category, legend_pair, turn_bucket)` 封顶单桶占比不超过 `max_bucket_share`（默认 3%）。

    Attributes:
        target_capacity: 目标残局库容量上限，用于换算单桶硬上限。
        max_per_game: 单局最多留存错题数，默认 2。
        min_turn_gap: 同局内保留错题的最小回合间隔，默认 2。
        max_bucket_share: 单个 `(category, legend_pair, turn_bucket)` 桶占总库的最大比例，默认 0.03。
    """

    target_capacity: int = 3000
    max_per_game: int = 2
    min_turn_gap: int = 2
    max_bucket_share: float = 0.03
    _seen_fingerprints: set[str] = field(default_factory=set, init=False, repr=False)
    _game_turns: dict[str, list[int]] = field(default_factory=dict, init=False, repr=False)
    _bucket_counts: Counter[tuple[str, str, str]] = field(default_factory=Counter, init=False, repr=False)

    @property
    def max_per_bucket(self) -> int:
        """返回按目标容量与占比上限换算的单个分桶硬上限"""
        return max(1, int(math.floor(self.target_capacity * self.max_bucket_share)))

    def select(self, candidates: Sequence[BlunderClassification]) -> list[BlunderClassification]:
        """按严重度、权重与根因先后顺序筛选不重复、不过载的错题集合

        Args:
            candidates: 经 `classify_strategic_blunder` 产出的候选错题列表。

        Returns:
            通过全部去重与配额约束的最终留存错题列表。
        """
        severity_rank = {
            BlunderSeverity.BLUNDER: 3,
            BlunderSeverity.MISTAKE: 2,
            BlunderSeverity.INACCURACY: 1,
            BlunderSeverity.NONE: 0,
        }
        eligible = [c for c in candidates if c.eligible_for_blunder_bank and c.category is not None]
        # 优先保留高权重、高严重度、且在同局内更早引发崩盘的根因步。
        ordered = sorted(
            eligible,
            key=lambda c: (
                -c.pool_weight,
                -severity_rank[c.severity],
                -round(c.abstention.mean_diff, 4),
                c.snapshot.turn,
                c.snapshot.step,
            ),
        )

        selected: list[BlunderClassification] = []
        bucket_cap = self.max_per_bucket
        for item in ordered:
            if len(selected) >= self.target_capacity:
                break
            snap = item.snapshot
            assert item.category is not None
            if snap.public_board_fingerprint and snap.public_board_fingerprint in self._seen_fingerprints:
                continue
            prev_turns = self._game_turns.get(snap.game_id, [])
            if len(prev_turns) >= self.max_per_game:
                continue
            if any(abs(snap.turn - prev_t) < self.min_turn_gap for prev_t in prev_turns):
                continue
            bucket = (item.category.value, snap.legend_pair, _turn_bucket(snap.turn))
            if self._bucket_counts[bucket] >= bucket_cap:
                continue

            if snap.public_board_fingerprint:
                self._seen_fingerprints.add(snap.public_board_fingerprint)
            self._game_turns.setdefault(snap.game_id, []).append(snap.turn)
            self._bucket_counts[bucket] += 1
            selected.append(item)
        return selected


# ============================================================================
# 三、反确认偏误人类创新盲区筛选、85/15 隔离切分与动态遗憾重加权
# ============================================================================


@dataclass(frozen=True)
class HumanInnovationResult:
    """人类创新盲区筛选与加权判定结果

    Attributes:
        is_human_innovation: 是否确认为“AI 几乎不考虑但人类实战反超”的创新盲区。
        pool_weight: 分配给该样本的残局重置池抽样权重（创新盲区为 3.0）。
        human_q_gain: 人类实际动作相对主网首选的配对胜率净增 E[Q(a_human) - Q(a_AI)]。
        abstention: 配对续演的四重统计检验报告。
        reason_zh: 筛选结论中文说明。
    """

    is_human_innovation: bool
    pool_weight: float
    human_q_gain: float
    abstention: AbstentionReport
    reason_zh: str


def split_series_train_holdout(
    series_id: str,
    *,
    holdout_ratio: float = 0.15,
    salt: str = "riftbound-v7-series-85-15",
) -> Literal["train", "holdout"]:
    """按 `series_id` 做确定性哈希切分，确保同一 BO3 系列赛严格隔离于训练或留出集

    Args:
        series_id: 对局所属系列赛唯一标识（如 `M00006`）。
        holdout_ratio: 独立留出集占比，默认 0.15（对应 85/15 切分）。
        salt: 固定哈希盐值，保证跨机器与跨运行完全可复现。

    Returns:
        `"train"` 或 `"holdout"`。

    Raises:
        ValueError: `series_id` 为空或 `holdout_ratio` 越界。
    """
    cleaned = series_id.strip()
    if not cleaned:
        raise ValueError("series_id 不能为空")
    if not 0.0 < holdout_ratio < 1.0:
        raise ValueError("holdout_ratio 必须严格位于 (0, 1) 内")
    digest = hashlib.sha256(f"{salt}:{cleaned}".encode()).digest()
    bucket_u64 = int.from_bytes(digest[:8], "big")
    unit = bucket_u64 / float(1 << 64)
    return "holdout" if unit < holdout_ratio else "train"


def evaluate_human_innovation_slice(
    ai_prob_human: float,
    human_vs_ai_comparison: PairedWorldComparison,
    *,
    max_ai_prob: float = 0.08,
    min_q_gain: float = 0.08,
    v_pub_bounds: tuple[float, float] = (0.08, 0.92),
    innovation_weight: float = 3.0,
    abstention_cfg: AbstentionConfig | None = None,
) -> HumanInnovationResult:
    """执行反确认偏误人类创新盲区筛选（放宽 V_pub 区间以捕获 AI 盲目自信局）

    `human_vs_ai_comparison` 中约定 `q_best_worlds` 为人类实际动作 $a_{\\text{human}}$ 的
    各世界续演胜率，`q_played_worlds` 为主网首选动作 $a_{\\text{AI}}$ 的同世界续演胜率。

    Args:
        ai_prob_human: 当前主网赋予人类实际走法的先验概率。
        human_vs_ai_comparison: 人类走法对比主网首选的 CRN 配对世界续演数据。
        max_ai_prob: 判定为“AI 几乎不考虑”的先验概率上限，默认 0.08。
        min_q_gain: 确认人类走法实质反超的配对胜率均值差下限，默认 0.08。
        v_pub_bounds: 反确认偏误放宽后的公开胜率合法区间，默认 `(0.08, 0.92)`。
        innovation_weight: 创新盲区残局池权重倍率，默认 3.0。
        abstention_cfg: 可选统计弃权配置。

    Returns:
        `HumanInnovationResult`，标注是否为人类创新盲区及对应残局池权重。

    Raises:
        ValueError: `ai_prob_human` 不在 `[0, 1]` 或权重非正。
    """
    if not 0.0 <= ai_prob_human <= 1.0:
        raise ValueError(f"ai_prob_human 必须位于 [0, 1]，实际为 {ai_prob_human}")
    if innovation_weight <= 1.0:
        raise ValueError("innovation_weight 必须大于 1.0")

    base_cfg = abstention_cfg or AbstentionConfig()
    # 反确认偏误通道专门用于揪出主网估值自信但实测错误的盲区，因此校验时不因 v_pub 偏差提前否决。
    eval_comp = PairedWorldComparison(
        q_best_worlds=human_vs_ai_comparison.q_best_worlds,
        q_played_worlds=human_vs_ai_comparison.q_played_worlds,
        world_weights=human_vs_ai_comparison.world_weights,
        v_pub=None,
        secondary_q_best_worlds=human_vs_ai_comparison.secondary_q_best_worlds,
        secondary_q_played_worlds=human_vs_ai_comparison.secondary_q_played_worlds,
        confirm_q_best_worlds=human_vs_ai_comparison.confirm_q_best_worlds,
        confirm_q_played_worlds=human_vs_ai_comparison.confirm_q_played_worlds,
        compatible_hypotheses=human_vs_ai_comparison.compatible_hypotheses,
    )
    report = evaluate_abstention(eval_comp, cfg=base_cfg)
    gain = report.mean_diff

    v_pub = human_vs_ai_comparison.v_pub
    if v_pub is not None and not (v_pub_bounds[0] <= v_pub <= v_pub_bounds[1]):
        return HumanInnovationResult(
            is_human_innovation=False,
            pool_weight=0.0,
            human_q_gain=gain,
            abstention=report,
            reason_zh=f"公开胜率 {v_pub:.2f} 超出反确认偏误允许区间 {v_pub_bounds}，剔除极端死局。",
        )

    if ai_prob_human < max_ai_prob and gain >= min_q_gain and report.is_actionable:
        return HumanInnovationResult(
            is_human_innovation=True,
            pool_weight=innovation_weight,
            human_q_gain=gain,
            abstention=report,
            reason_zh=(
                f"捕获人类创新盲区：主网先验仅 {ai_prob_human:.1%}，配对续演反超 "
                f"{gain:+.1%} [{report.ci95_low:+.1%}, {report.ci95_high:+.1%}]，赋予 {innovation_weight:.1f}× 权重。"
            ),
        )

    fallback_weight = 1.0 if report.recommend_rl_reset else 0.0
    return HumanInnovationResult(
        is_human_innovation=False,
        pool_weight=fallback_weight,
        human_q_gain=gain,
        abstention=report,
        reason_zh="未同时满足低先验高反超及统计显著性条件，按常规切片处理。",
    )


def compute_regret_curriculum_weights(
    value_abs_errors: Sequence[float],
    winrates: Sequence[float],
    *,
    floor_weight: float = 0.20,
    error_eps: float = 0.05,
    var_eps: float = 0.02,
) -> np.ndarray:
    """计算在线动态遗憾/价值误差课程的归一化抽样权重

    依据公式 `w_b ∝ max(floor_weight, (e_bar_b + error_eps) * sqrt(p_b * (1 - p_b) + var_eps))`
    把训练预算倾斜向仍具高价值误差与胜负悬念的残局，同时保留防遗忘地板。

    Args:
        value_abs_errors: 各残局桶的滑动平均公开价值绝对误差 `|z - sigmoid(V_pub)|`。
        winrates: 各残局桶的滑动平均胜率估计 `p_b`，位于 `[0, 1]`。
        floor_weight: 防旧残局遗忘的最小未归一化权重地板，默认 0.20。
        error_eps: 误差平滑项，默认 0.05。
        var_eps: 胜率方差平滑项，默认 0.02。

    Returns:
        归一化的一维 `float64` 抽样概率向量，和严格为 1.0。

    Raises:
        ValueError: 输入为空、长度不匹配或包含非法数值。
    """
    err = np.asarray(value_abs_errors, dtype=np.float64)
    wr = np.asarray(winrates, dtype=np.float64)
    if err.ndim != 1 or wr.ndim != 1 or len(err) != len(wr) or len(err) == 0:
        raise ValueError("value_abs_errors 与 winrates 必须为非空等长一维序列")
    if not (np.all(np.isfinite(err)) and np.all(np.isfinite(wr))):
        raise ValueError("输入误差或胜率包含非有限值")
    if floor_weight <= 0.0:
        raise ValueError("floor_weight 必须为正数以防止残局遗忘")

    clipped_err = np.clip(err, 0.0, 1.0)
    clipped_wr = np.clip(wr, 0.0, 1.0)
    raw = np.maximum(
        floor_weight,
        (clipped_err + error_eps) * np.sqrt(clipped_wr * (1.0 - clipped_wr) + var_eps),
    )
    return raw / float(raw.sum())


class RegretCurriculumTracker:
    """在线维护每份残局原型的 EMA 公开价值误差与胜率，动态输出抽样分布

    Attributes:
        ids: 有序残局原型标识列表。
        base_multipliers: 静态先验倍率（如人类创新盲区为 3.0，其余为 1.0）。
        ema_decay: 在线滑动平均衰减系数，默认 0.90。
        floor_weight: 防遗忘权重地板，默认 0.20。
    """

    def __init__(
        self,
        ids: Sequence[str],
        *,
        base_multipliers: Sequence[float] | None = None,
        ema_decay: float = 0.90,
        floor_weight: float = 0.20,
    ) -> None:
        """初始化动态遗憾课程追踪器

        Args:
            ids: 唯一残局原型标识序列。
            base_multipliers: 可选各原型的静态基础倍率，缺省全为 1.0。
            ema_decay: EMA 历史保留系数，位于 (0, 1)。
            floor_weight: 防遗忘最小权重地板，默认 0.20。

        Raises:
            ValueError: 标识为空/重复、倍率不合法或衰减系数越界。
        """
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("残局标识列表必须非空且唯一")
        if not 0.0 < ema_decay < 1.0:
            raise ValueError("ema_decay 必须位于 (0, 1)")
        if base_multipliers is not None:
            mults = np.asarray(base_multipliers, dtype=np.float64)
            if len(mults) != len(ids) or np.any(mults <= 0.0) or not np.all(np.isfinite(mults)):
                raise ValueError("base_multipliers 必须与 ids 等长且全部为有限正数")
        else:
            mults = np.ones(len(ids), dtype=np.float64)

        self.ids = tuple(ids)
        self._index = {pid: idx for idx, pid in enumerate(self.ids)}
        self.base_multipliers = mults
        self.ema_decay = float(ema_decay)
        self.floor_weight = float(floor_weight)
        # 初始假设未知残局为焦灼高误差（e=0.35, p=0.50），保证冷启动探索充分。
        self._ema_abs_error = np.full(len(ids), 0.35, dtype=np.float64)
        self._ema_winrate = np.full(len(ids), 0.50, dtype=np.float64)

    def update(self, proto_id: str, *, outcome: float, v_pub: float) -> None:
        """用最新一局残局终局回报与公开价值预测刷新对应原型的 EMA 统计

        Args:
            proto_id: 残局原型标识。
            outcome: 终局胜负值（0.0 / 0.5 / 1.0）。
            v_pub: 开局重置帧上的公开胜率预测（[0, 1]）。

        Raises:
            KeyError: 未知的 `proto_id`。
        """
        idx = self._index[proto_id]
        abs_err = abs(float(outcome) - float(v_pub))
        d = self.ema_decay
        self._ema_abs_error[idx] = d * self._ema_abs_error[idx] + (1.0 - d) * abs_err
        self._ema_winrate[idx] = d * self._ema_winrate[idx] + (1.0 - d) * float(outcome)

    def sampling_probs(self) -> np.ndarray:
        """返回融合动态遗憾权重与静态创新倍率后的归一化抽样概率"""
        dynamic = compute_regret_curriculum_weights(
            self._ema_abs_error,
            self._ema_winrate,
            floor_weight=self.floor_weight,
        )
        combined = dynamic * self.base_multipliers
        return combined / float(combined.sum())
