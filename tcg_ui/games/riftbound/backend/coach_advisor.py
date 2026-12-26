"""AI Coach 多候选胜率对照、不确定度主动弃权提示与 Wave 2A 错题导出模块。

设计原则（严格零泄露）：
1. **允许 AI 承认自己无法判断哪一步更好**：当多世界胜率差落入误差带、跨世界方差/配对
   置信区间重叠、闭表未见传奇且世界数偏少、或纯网高熵无搜索依据时，主动输出
   `uncertain_abstain` 弃权提示，绝不强行编造确定结论。
2. **通俗直白的多候选对照**：将 Top 候选的胜率/先验并列排布（如「动作A 58.0% / 动作B 52.0%
   / 动作C 49.0%」），附带中文复盘摘要。
3. **对齐 Wave 2A 错题库 Schema**：对未弃权且胜率掉点 `>= 8 pp` 的关键帧执行 8 类战略错题
   初筛，导出标准化 JSONL 供残局重置与专项 RL 消费。
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from threading import Lock
from typing import Any

_LOG = logging.getLogger(__name__)
_COT_WRAPPER_LOCK = Lock()
_COT_WRAPPER_CACHE: dict[tuple[str, int, int, int], Any] = {}
_COT_WRAPPER_CACHE_MAX = 4

#: 裁决枚举：明确更优。
VERDICT_CLEAR_BEST = "clear_best"
#: 裁决枚举：微弱倾向。
VERDICT_SLIGHT_EDGE = "slight_edge"
#: 裁决枚举：误差内无法断言更优，主动弃权。
VERDICT_UNCERTAIN_ABSTAIN = "uncertain_abstain"

#: 面向界面展示的裁决中文标签。
VERDICT_LABELS_ZH: dict[str, str] = {
    VERDICT_CLEAR_BEST: "明确更优",
    VERDICT_SLIGHT_EDGE: "微弱倾向",
    VERDICT_UNCERTAIN_ABSTAIN: "不确定 · AI 主动弃权",
}

#: 对齐 Wave 2A `error_miner.py::BlunderCategory` 的 8 类战略错题中文标签。
MISTAKE_CATEGORY_ZH: dict[str, str] = {
    "MISSED_LETHAL_DIRECT": "错过直接斩杀",
    "MISSED_LETHAL_COMBO": "错过组合斩杀",
    "UNDEFENDED_OPP_LETHAL": "未防对手斩杀",
    "BATTLEFIELD_OVERCOMMIT": "战场过度投入",
    "BAD_RETREAT_OR_CONCEDE": "错误撤退/过早放弃",
    "MANA_OR_COUNTER_MISPLAY": "留费与反制失误",
    "COMBO_ORDER_ERROR": "组合技/触发次序错误",
    "MULLIGAN_ERROR": "起手调度错误",
    "CROSS_TURN_RESOURCE_ERROR": "跨回合资源/节奏规划失误",
}

#: 错题导出默认胜率损失门槛（8 个百分点）。
BLUNDER_EXPORT_MIN_GAP = 0.08
#: 胜率差接近门槛（2.5 个百分点）。
CLOSE_WP_GAP = 0.025
#: 明确更优门槛（6.0 个百分点）。
CLEAR_WP_GAP = 0.06
#: 极小胜率差无条件弃权门槛（1.5 个百分点）。
TINY_WP_GAP = 0.015
#: 纯网直选高熵/接近先验弃权门槛。
PURE_NET_CLOSE_PRIOR_GAP = 0.15
PURE_NET_HIGH_ENTROPY = 0.78

#: 弃权原因中文解释。
_ABSTAIN_REASON_ZH: dict[str, str] = {
    "close_margin_low_worlds": "前两选胜率差小于 2.5 pp 且采样世界数偏少（<4）",
    "closed_unseen_legend_margin": "闭表未见传奇构筑且前两选胜率差小于 2.5 pp",
    "close_margin_tiny": "前两选胜率差小于 1.5 pp，处于统计误差带内",
    "paired_ci_overlap": "同世界配对复核的 95% 置信区间跨零，无法确认显著更优",
    "paired_flip_sensitive": "跨暗手世界最优动作频繁反转，高度依赖对手未知手牌",
    "high_world_variance": "多世界胜率标准差较大，候选置信区间存在明显重叠",
    "incomplete_search": "搜索提前超时/截止，已完成模拟数不足以支撑定论",
    "pure_net_high_entropy": "仅纯网直选且前两选偏好接近，建议开启多世界搜索复核",
    "no_mcts_comparison": "候选缺少可比的多世界胜率统计，仅作先验参考",
}

_PASSIVE_LABELS = ("让过", "结束回合", "跳过", "放弃")
_RESOURCE_LABELS = ("横置", "回收符文", "产费")


def _action_sig(action: Mapping[str, Any] | None) -> tuple[str, Any] | None:
    """将 JSON 动作字典归一化为可哈希签名。"""
    if not isinstance(action, Mapping):
        return None
    kind = str(action.get("kind") or "")
    payload = action.get("payload")
    if not kind:
        return None
    if isinstance(payload, list):
        if kind == "allocate":
            items = tuple(sorted((int(pair[0]), int(pair[1])) for pair in payload))
        elif kind == "set":
            items = tuple(sorted(int(x) for x in payload))
        else:
            items = tuple(int(x) for x in payload)
        return kind, items
    try:
        return kind, int(payload)
    except (TypeError, ValueError):
        return kind, payload


def _candidate_winrate(row: Mapping[str, Any]) -> float | None:
    """读取候选的真实搜索胜率（优先配对复核 Q，其次普通 Q，纯网返回 None）。"""
    for key in ("review_q", "q_mean"):
        val = row.get(key)
        if isinstance(val, (int, float)) and math.isfinite(val):
            return float(val)
    return None


def _normalized_entropy(priors: Sequence[float]) -> float:
    """计算先验分布的归一化香农熵（[0, 1]）。"""
    clean = [float(p) for p in priors if isinstance(p, (int, float)) and p > 0.0 and math.isfinite(p)]
    if len(clean) <= 1:
        return 0.0
    total = sum(clean)
    if total <= 0.0:
        return 0.0
    probs = [p / total for p in clean]
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    return float(min(1.0, max(0.0, entropy / math.log(len(probs)))))


def _paired_review_diagnostics(
    best: Mapping[str, Any],
    second: Mapping[str, Any],
) -> tuple[int, float | None, float | None, float | None]:
    """基于两个候选的 `review_world_q` 计算同世界配对复核统计。

    Returns:
        `(配对世界数, 配对均值差, 95% 下界近似, 反转率)`。
    """
    w1 = best.get("review_world_q")
    w2 = second.get("review_world_q")
    if not isinstance(w1, list) or not isinstance(w2, list):
        return 0, None, None, None
    diffs: list[float] = []
    for a, b in zip(w1, w2, strict=False):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isfinite(a) and math.isfinite(b):
            diffs.append(float(a) - float(b))
    n = len(diffs)
    if n == 0:
        return 0, None, None, None
    mean = sum(diffs) / n
    if n == 1:
        return 1, mean, None, 0.0 if mean >= 0 else 1.0
    var = sum((d - mean) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var / n)
    lcb95 = mean - 1.96 * se
    flips = sum(1 for d in diffs if d < -1e-6)
    return n, mean, lcb95, flips / n


def _grade_severity(delta_wp: float) -> str:
    """将胜率损失映射为 Wave 2A 三级严重度。"""
    if delta_wp >= 0.22:
        return "blunder"
    if delta_wp >= 0.12:
        return "mistake"
    if delta_wp >= BLUNDER_EXPORT_MIN_GAP:
        return "inaccuracy"
    return "none"


def _is_passive_label(label: str) -> bool:
    return any(tok in label for tok in _PASSIVE_LABELS)


def screen_mistake_category(
    *,
    best_candidate: Mapping[str, Any],
    played_candidate: Mapping[str, Any] | None,
    delta_wp: float,
    desc: Mapping[str, Any] | None = None,
    turn: int | None = None,
) -> tuple[str, str]:
    """按 Wave 2A `BlunderCategory` 8 类战略错题体系执行轻量初筛。

    Args:
        best_candidate: AI 推荐最优候选字典。
        played_candidate: 玩家或模型实际选择的候选字典（不在 Top-K 时可为空）。
        delta_wp: 推荐相对实走的胜率损失（`[0, 1]`）。
        desc: 可选的公开局面描述。
        turn: 可选回合号（换牌为 0）。

    Returns:
        `(category_id, severity)` 二元组。
    """
    severity = _grade_severity(delta_wp)
    if severity == "none":
        return "", "none"

    window = str((desc or {}).get("window") or "")
    phase = str((desc or {}).get("phase") or "")
    schema_kind = str(((desc or {}).get("choice_schema") or {}).get("kind") or "")
    raw_turn = turn if turn is not None else (desc or {}).get("turn")
    resolved_turn = int(raw_turn) if raw_turn is not None else None
    best_label = str(best_candidate.get("label_zh") or "")
    played_label = str((played_candidate or {}).get("label_zh") or "")
    best_wp = _candidate_winrate(best_candidate) or 0.5

    # ⑦ 起手调度错误（仅在显式 Turn 0 或 Mulligan 窗口触发，避免缺省无 desc 时误标）。
    if resolved_turn == 0 or window.startswith("Mulligan") or phase == "Mulligan":
        return "MULLIGAN_ERROR", severity

    # 读取公开分差（距获胜分）。
    win_target = int((desc or {}).get("win_target") or 8)
    scores = (desc or {}).get("scores")
    viewer = (desc or {}).get("viewer_seat")
    own_dist = 8
    opp_dist = 8
    if isinstance(scores, list) and len(scores) == 2 and isinstance(viewer, int) and viewer in (0, 1):
        own_dist = max(0, win_target - int(scores[viewer]))
        opp_dist = max(0, win_target - int(scores[1 - viewer]))

    # ① 错过斩杀（直接 vs 组合）。
    if own_dist <= 2 and delta_wp >= 0.20 and best_wp >= 0.75:
        if delta_wp >= 0.30 or best_wp >= 0.92:
            return "MISSED_LETHAL_DIRECT", severity
        return "MISSED_LETHAL_COMBO", severity

    # ② 未防对手斩杀。
    if opp_dist <= 2 and delta_wp >= 0.18 and _is_passive_label(played_label):
        return "UNDEFENDED_OPP_LETHAL", severity

    # ⑤ 留费与反制失误（交锋/连锁窗口响应反转）。
    in_response = any(tag in window for tag in ("Showdown", "SpellPriority", "Chain")) or bool(
        (desc or {}).get("chain")
    )
    if in_response and (_is_passive_label(played_label) != _is_passive_label(best_label)):
        return "MANA_OR_COUNTER_MISPLAY", severity

    # ⑥ 组合技 / 触发排序 / 分伤目标次序错误。
    if schema_kind in ("Ordered", "Allocate", "Set") or any(
        tag in window for tag in ("Trigger", "Effect", "Combat", "Target", "Modal")
    ):
        return "COMBO_ORDER_ERROR", severity

    # ③ 战场过度投入（激进出牌/移动 vs 推荐保守让过/结束回合）。
    if not _is_passive_label(played_label) and _is_passive_label(best_label):
        return "BATTLEFIELD_OVERCOMMIT", severity

    # ④ 错误撤退或过早结束回合放弃可争夺战场。
    if _is_passive_label(played_label) and not _is_passive_label(best_label):
        return "BAD_RETREAT_OR_CONCEDE", severity

    # ⑧ 跨回合符文资源与节奏规划失误（兜底）。
    return "CROSS_TURN_RESOURCE_ERROR", severity


def advise_position(
    analysis_data: Mapping[str, Any],
    *,
    played_action: Mapping[str, Any] | None = None,
    desc: Mapping[str, Any] | None = None,
    max_candidates: int = 4,
) -> dict[str, Any]:
    """为单帧分析生成多候选并列胜率对照、不确定度弃权结论与错题初筛摘要。

    Args:
        analysis_data: `Analysis.to_json()` 字典。
        played_action: 可选的实际执行动作（`{kind, payload}`，用于局后复盘对照）。
        desc: 可选的席位公开局面描述（用于赛点/窗口错题初筛，绝不读私表）。
        max_candidates: 对照表最多展示的候选动作数，默认 4。

    Returns:
        可 JSON 序列化的 `coach_advisor` 字典。
    """
    raw_cands = list(analysis_data.get("top_candidates") or ())
    search = analysis_data.get("search") if isinstance(analysis_data.get("search"), Mapping) else {}
    effective_budget = str(analysis_data.get("effective_budget") or analysis_data.get("budget_id") or "")
    sims = int(analysis_data.get("sims") or search.get("completed_sims") or 0)
    worlds = int(analysis_data.get("worlds") or search.get("worlds") or 0)
    closed_meta = search.get("closed_posterior") if isinstance(search.get("closed_posterior"), Mapping) else None
    unseen_legend = bool(closed_meta and closed_meta.get("unseen_legend"))

    played_sig = _action_sig(played_action)
    best = next((c for c in raw_cands if c.get("is_best")), raw_cands[0] if raw_cands else None)

    # 优先展示非纯产费的核心候选（保持推荐首行置顶，若玩家实走也在候选内一并纳入对照）。
    primary: list[Mapping[str, Any]] = []
    if best is not None:
        primary.append(best)
    for row in raw_cands:
        if row is best:
            continue
        if row.get("is_resource") and _action_sig(row.get("action")) != played_sig:
            continue
        primary.append(row)
    if len(primary) < 2:
        for row in raw_cands:
            if row not in primary:
                primary.append(row)

    # 确保玩家实走动作若在 raw_cands 中被纳入对照表（即使排名超过 max_candidates）。
    played_row = next(
        (r for r in raw_cands if played_sig is not None and _action_sig(r.get("action")) == played_sig),
        None,
    )
    display_rows = primary[: max(1, max_candidates)]
    if played_row is not None and played_row not in display_rows:
        display_rows = [*display_rows[: max(1, max_candidates - 1)], played_row]

    best_wp = _candidate_winrate(best) if best is not None else None
    comparisons: list[dict[str, Any]] = []
    for row in display_rows:
        wp = _candidate_winrate(row)
        delta_pp = round((wp - best_wp) * 100.0, 2) if (wp is not None and best_wp is not None) else None
        comparisons.append(
            {
                "candidate_index": int(row.get("candidate_index", -1)),
                "label_zh": str(row.get("label_zh") or "未知动作"),
                "is_best": bool(row is best),
                "is_played": bool(played_sig is not None and _action_sig(row.get("action")) == played_sig),
                "winrate": round(wp, 4) if wp is not None else None,
                "q_std": round(float(row["q_std"]), 4) if isinstance(row.get("q_std"), (int, float)) else None,
                "prior": round(float(row.get("prior") or 0.0), 4),
                "visit_share": round(float(row.get("visit_share") or 0.0), 4),
                "delta_vs_best_pp": delta_pp,
            }
        )

    # 无候选或唯一强制动作：无需弃权。
    if best is None or effective_budget == "forced" or len(primary) <= 1:
        label = str(best.get("label_zh") or "唯一动作") if best is not None else "无候选"
        return {
            "verdict": VERDICT_CLEAR_BEST,
            "verdict_zh": VERDICT_LABELS_ZH[VERDICT_CLEAR_BEST],
            "abstained": False,
            "abstain_reasons": [],
            "uncertainty_note_zh": "",
            "summary_zh": f"当前仅有唯一主选项「{label}」，无需取舍。",
            "candidates": comparisons,
            "wp_gap_pp": None,
            "prior_gap_pp": None,
            "played_delta_wp_pp": 0.0 if played_sig is not None else None,
            "mistake_eligible": False,
            "mistake_category": None,
            "mistake_category_zh": "",
            "severity": "none",
        }

    second = primary[1]
    second_wp = _candidate_winrate(second)
    p1 = float(best.get("prior") or 0.0)
    p2 = float(second.get("prior") or 0.0)
    prior_gap = max(0.0, p1 - p2)
    wp_gap = (best_wp - second_wp) if (best_wp is not None and second_wp is not None) else None

    abstain_reasons: list[str] = []
    verdict = VERDICT_SLIGHT_EDGE

    if sims > 0 and wp_gap is not None:
        # 保护 0：搜索未完成过半目标模拟时拒绝下强结论。
        target_sims = int(search.get("target_sims") or 0)
        if bool(search.get("timed_out")) and target_sims > 0 and sims * 2 < target_sims:
            abstain_reasons.append("incomplete_search")

        # 保护 1：前两选胜率差过小 + 低世界数 / 闭表未见传奇。
        if wp_gap < TINY_WP_GAP:
            abstain_reasons.append("close_margin_tiny")
        elif wp_gap < CLOSE_WP_GAP:
            if unseen_legend:
                abstain_reasons.append("closed_unseen_legend_margin")
            elif worlds < 4 or sims < 32:
                abstain_reasons.append("close_margin_low_worlds")

        # 保护 2：多世界配对复核置信区间重叠 / 跨世界反转率过高，或边际标准差置信区间重叠。
        n_paired, _, paired_lcb95, flip_rate = _paired_review_diagnostics(best, second)
        if n_paired >= 2:
            if paired_lcb95 is not None and paired_lcb95 <= 0.0:
                abstain_reasons.append("paired_ci_overlap")
            if flip_rate is not None and flip_rate >= 0.35:
                abstain_reasons.append("paired_flip_sensitive")
        else:
            std1 = float(best.get("q_std") or 0.0)
            std2 = float(second.get("q_std") or 0.0)
            if std1 > 0.0 or std2 > 0.0:
                w1_cnt = int(best.get("worlds_visited") or worlds or 1)
                w2_cnt = int(second.get("worlds_visited") or worlds or 1)
                eff_w = max(1, min(w1_cnt, w2_cnt))
                se = math.sqrt(std1 * std1 + std2 * std2) / math.sqrt(eff_w)
                # 1.28 * SE 对应约 90% 单侧重叠门限；若单动作跨世界波动极大也触发保护。
                if wp_gap < 1.28 * se or (max(std1, std2) >= 0.28 and wp_gap < CLEAR_WP_GAP):
                    abstain_reasons.append("high_world_variance")

        if abstain_reasons:
            verdict = VERDICT_UNCERTAIN_ABSTAIN
        elif wp_gap >= CLEAR_WP_GAP:
            verdict = VERDICT_CLEAR_BEST
        elif wp_gap >= CLOSE_WP_GAP:
            verdict = VERDICT_SLIGHT_EDGE
        else:
            abstain_reasons.append("close_margin_tiny")
            verdict = VERDICT_UNCERTAIN_ABSTAIN
    else:
        # 保护 3：纯网直选（无 MCTS 搜索或次优未被搜索访问）。
        entropy_norm = _normalized_entropy([float(c.get("prior") or 0.0) for c in primary])
        if sims > 0 and wp_gap is None:
            abstain_reasons.append("no_mcts_comparison")
            verdict = VERDICT_UNCERTAIN_ABSTAIN
        elif prior_gap < PURE_NET_CLOSE_PRIOR_GAP or (entropy_norm >= PURE_NET_HIGH_ENTROPY and p1 < 0.45):
            abstain_reasons.append("pure_net_high_entropy")
            verdict = VERDICT_UNCERTAIN_ABSTAIN
        elif prior_gap >= 0.35 and p1 >= 0.55:
            verdict = VERDICT_CLEAR_BEST
        else:
            verdict = VERDICT_SLIGHT_EDGE

    abstained = verdict == VERDICT_UNCERTAIN_ABSTAIN
    uncertainty_note = "；".join(_ABSTAIN_REASON_ZH.get(code, code) for code in abstain_reasons)

    # 生成类似「动作A 58.0% / 动作B 52.0% / 动作C 49.0%」的并列胜率对照文案。
    if sims > 0 and any(c["winrate"] is not None for c in comparisons):
        parts = [
            f"「{c['label_zh']}」{c['winrate'] * 100:.1f}%"
            if c["winrate"] is not None
            else f"「{c['label_zh']}」先验{c['prior'] * 100:.0f}%"
            for c in comparisons[:3]
        ]
        compare_line = " / ".join(parts)
    else:
        parts = [f"「{c['label_zh']}」{c['prior'] * 100:.0f}%" for c in comparisons[:3]]
        compare_line = "纯网先验：" + " / ".join(parts)

    best_label = str(best.get("label_zh") or "推荐动作")
    if abstained:
        summary_zh = f"{compare_line}。当前误差内无法断言哪一步更优，AI 主动弃权（{uncertainty_note}）。"
    elif verdict == VERDICT_CLEAR_BEST:
        if wp_gap is not None:
            summary_zh = f"{compare_line}。推荐「{best_label}」，领先次选 +{wp_gap * 100:.1f} pp。"
        else:
            summary_zh = f"{compare_line}。纯网明确偏向「{best_label}」（领先次选 +{prior_gap * 100:.1f} pp）。"
    else:
        if wp_gap is not None:
            summary_zh = f"{compare_line}。微弱倾向「{best_label}」（+{wp_gap * 100:.1f} pp），实盘可结合读牌权衡。"
        else:
            summary_zh = f"{compare_line}。纯网略偏向「{best_label}」，可启用多世界搜索进一步核验。"

    # 复盘对照实走动作：判断胜率损失是否达到错题导出门槛（>= 8 pp 且未弃权）。
    played_delta_wp: float | None = None
    if played_sig is not None:
        if _action_sig(best.get("action")) == played_sig:
            played_delta_wp = 0.0
        elif best_wp is not None and played_row is not None:
            played_wp = _candidate_winrate(played_row)
            if played_wp is not None:
                played_delta_wp = max(0.0, best_wp - played_wp)

    mistake_category: str | None = None
    severity = "none"
    mistake_eligible = False
    if not abstained and played_delta_wp is not None and played_delta_wp >= BLUNDER_EXPORT_MIN_GAP:
        cat, sev = screen_mistake_category(
            best_candidate=best,
            played_candidate=played_row,
            delta_wp=played_delta_wp,
            desc=desc,
        )
        if cat:
            mistake_category = cat
            severity = sev
            mistake_eligible = True

    return {
        "verdict": verdict,
        "verdict_zh": VERDICT_LABELS_ZH[verdict],
        "abstained": abstained,
        "abstain_reasons": abstain_reasons,
        "uncertainty_note_zh": uncertainty_note,
        "summary_zh": summary_zh,
        "candidates": comparisons,
        "wp_gap_pp": round(wp_gap * 100.0, 2) if wp_gap is not None else None,
        "prior_gap_pp": round(prior_gap * 100.0, 2),
        "played_delta_wp_pp": round(played_delta_wp * 100.0, 2) if played_delta_wp is not None else None,
        "mistake_eligible": mistake_eligible,
        "mistake_category": mistake_category,
        "mistake_category_zh": MISTAKE_CATEGORY_ZH.get(mistake_category or "", ""),
        "severity": severity,
    }


def _phase_tag_from_desc(desc: Mapping[str, Any] | None, turn: int) -> str:
    """将公开局面窗口映射为 `error_miner.py` 规范的 `phase_tag`。"""
    window = str((desc or {}).get("window") or "")
    phase = str((desc or {}).get("phase") or "")
    if turn == 0 or window.startswith("Mulligan") or phase == "Mulligan":
        return "mulligan"
    if "Showdown" in window or phase == "Combat":
        return "battle"
    if "SpellPriority" in window or "Chain" in window or bool((desc or {}).get("chain")):
        return "chain"
    if "Trigger" in window:
        return "trigger"
    if "Main" in window or phase == "Main":
        return "main"
    return "choice"


def build_mistake_record(
    *,
    match_id: str,
    pack_sha256: str,
    decks: Sequence[str],
    seed: int,
    first_seat: int,
    step: int,
    turn: int,
    actor: int,
    analysis_data: Mapping[str, Any],
    advisor: Mapping[str, Any],
    played_action: Mapping[str, Any],
    action_prefix: Sequence[Mapping[str, Any]],
    desc: Mapping[str, Any] | None = None,
    series_id: str | None = None,
    include_abstained: bool = False,
) -> dict[str, Any] | None:
    """构造对齐 Wave 2A 错题库（`error_miner.py` / `endgame_bank.py`）的标准错题记录。

    Args:
        match_id: 对局标识。
        pack_sha256: 规则包 SHA-256。
        decks: 双方卡组标识列表 `[deck0, deck1]`。
        seed: 对局随机种子（导出为字符串以保 64 位无损）。
        first_seat: 先手席位。
        step: 决策步号（0 起始）。
        turn: 回合号。
        actor: 行动席位（必须等于授权观看席位，严守零泄露）。
        analysis_data: 当前步的 `Analysis.to_json()` 字典。
        advisor: `advise_position(...)` 返回的顾问结论。
        played_action: 实际执行动作 `{kind, payload}`。
        action_prefix: 到达当前步之前的规范动作前缀列表（用于确定性重放）。
        desc: 可选公开局面描述。
        series_id: 可选系列赛标识（缺省复用 `match_id`）。
        include_abstained: 是否允许导出已弃权或未达阈值的审计记录（默认 False，只导合格错题）。

    Returns:
        标准错题字典；不满足导出条件时返回 None。
    """
    abstained = bool(advisor.get("abstained"))
    eligible = bool(advisor.get("mistake_eligible"))
    if not eligible and not include_abstained:
        return None

    delta_pp = advisor.get("played_delta_wp_pp")
    wp_gap = round(float(delta_pp) / 100.0, 6) if isinstance(delta_pp, (int, float)) else 0.0
    cands = list(advisor.get("candidates") or ())
    best_row = next((c for c in cands if c.get("is_best")), cands[0] if cands else {})
    played_row = next((c for c in cands if c.get("is_played")), {})
    search = analysis_data.get("search") if isinstance(analysis_data.get("search"), Mapping) else {}

    return {
        "schema": "riftbound.mistake_bank.v1",
        "game_id": match_id,
        "series_id": series_id or match_id,
        "pack_sha256": pack_sha256,
        "decks": list(decks),
        "seed": str(seed),
        "first_seat": int(first_seat),
        "step": int(step),
        "turn": int(turn),
        "actor": int(actor),
        "phase_tag": _phase_tag_from_desc(desc, int(turn)),
        "mistake_category": advisor.get("mistake_category"),
        "mistake_category_zh": advisor.get("mistake_category_zh") or "",
        "severity": advisor.get("severity") or "none",
        "abstained": abstained,
        "eligible_for_blunder_bank": eligible,
        "verdict": advisor.get("verdict") or VERDICT_UNCERTAIN_ABSTAIN,
        "abstain_reasons": list(advisor.get("abstain_reasons") or ()),
        "wp_gap": wp_gap,
        "wp_gap_pp": round(wp_gap * 100.0, 2),
        "best_winrate": best_row.get("winrate"),
        "played_winrate": played_row.get("winrate"),
        "public_winrate": analysis_data.get("public_winrate"),
        "worlds": int(analysis_data.get("worlds") or search.get("worlds") or 0),
        "sims": int(analysis_data.get("sims") or search.get("completed_sims") or 0),
        "model_id": str(analysis_data.get("model_id") or ""),
        "effective_budget": str(analysis_data.get("effective_budget") or analysis_data.get("budget_id") or ""),
        "best_action": analysis_data.get("best_action"),
        "best_label_zh": str(best_row.get("label_zh") or ""),
        "played_action": dict(played_action),
        "played_label_zh": str(played_row.get("label_zh") or ""),
        "candidate_comparisons": cands,
        "action_prefix": [dict(a) for a in action_prefix],
        "summary_zh": str(advisor.get("summary_zh") or ""),
        "exported_at": round(time.time(), 3),
    }


def export_mistakes_jsonl(
    records: Sequence[Mapping[str, Any]],
    output_path: Path | None = None,
) -> str:
    """将标准错题记录列表序列化为紧凑 UTF-8 JSONL，可选原子落盘。

    Args:
        records: `build_mistake_record` 生成的错题记录序列。
        output_path: 可选输出文件路径；提供时采用临时文件原子替换写出。

    Returns:
        UTF-8 JSONL 文本（每条一行，非空时末尾带换行）。
    """
    import json

    lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in records]
    text = ("\n".join(lines) + "\n") if lines else ""
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(target)
    return text


def clear_cot_adapter_cache() -> None:
    """清空进程内缓存的 V8.5 CoT 旁路包装实例。"""
    with _COT_WRAPPER_LOCK:
        _COT_WRAPPER_CACHE.clear()


def _load_cached_cot_wrapper(adapter_path: Path, base_model: Any) -> Any:
    """按文件版本与底座对象懒加载并缓存零漂移 `BeliefPlanCoTWrapper`（绝不改动底座权重）。"""
    import json

    import torch
    from safetensors import safe_open

    from tcg_ai.common.models.cot_v8 import BeliefPlanCoTWrapper, CoTConfig, GateConfig
    from tcg_ai.common.training.cot_trainer import load_cot_adapter

    resolved = adapter_path.resolve()
    stat = resolved.stat()
    cache_key = (str(resolved), stat.st_mtime_ns, stat.st_size, id(base_model))
    with _COT_WRAPPER_LOCK:
        cached = _COT_WRAPPER_CACHE.get(cache_key)
        if cached is not None:
            return cached

    with safe_open(str(resolved), framework="pt", device="cpu") as reader:
        meta = dict(reader.metadata() or {})
    if "cot_config_json" in meta:
        saved_cot = json.loads(meta["cot_config_json"])
        saved_gate = GateConfig(**saved_cot.pop("gate"))
        cot_cfg = CoTConfig(**saved_cot, gate=saved_gate)
    else:
        cot_cfg = CoTConfig()

    wrapper = BeliefPlanCoTWrapper(base_model, cot_config=cot_cfg)
    first_param = next(base_model.parameters(), None)
    target_device = first_param.device if first_param is not None else torch.device("cpu")
    # 仅将 CoT 旁路子模块迁移至底座设备并设为推理只读，严禁修改 base_model 状态。
    for child_name, child in wrapper.named_children():
        if child_name != "base_model":
            child.to(device=target_device)
            child.eval()
            child.requires_grad_(False)

    load_cot_adapter(resolved, wrapper, strict=True)

    with _COT_WRAPPER_LOCK:
        if len(_COT_WRAPPER_CACHE) >= _COT_WRAPPER_CACHE_MAX and cache_key not in _COT_WRAPPER_CACHE:
            oldest_key = next(iter(_COT_WRAPPER_CACHE))
            _COT_WRAPPER_CACHE.pop(oldest_key, None)
        _COT_WRAPPER_CACHE[cache_key] = wrapper
    return wrapper


def attach_optional_cot_card(
    data: dict[str, Any],
    *,
    cot_adapter_path: str | Path | None = None,
    cot_trace: Mapping[str, Any] | None = None,
    adapter: Any = None,
    ctx: Any = None,
    desc: Mapping[str, Any] | None = None,
    base_model: Any = None,
    world_batch: Any = None,
    sequences: Any = None,
    frame_offsets: Any = None,
    masks: Any = None,
    transition_feat: Any = None,
    trans_valid: Any = None,
    entity_labels: Mapping[int | str, str] | None = None,
    action_labels: Mapping[str, str] | None = None,
    force_gate: bool = False,
    adapter_id: str | None = None,
    adapter_name: str | None = None,
    record_notice_on_failure: bool = False,
) -> dict[str, Any] | None:
    """按需生成并挂载 V8.5 思维链中文复盘卡片（`data["cot_coach_card"]`）。

    设计契约：
    1. **未配置时零开销**：`cot_adapter_path` 与 `cot_trace` 均为 `None` 时立刻返回 `None`，
       不导入 `torch` 或任何 CoT 模块，不修改 `data`。
    2. **零漂移隔离**：加载 `.safetensors` 旁路时严格复用只读 `base_model`，绝不改动底座参数。
    3. **容错降级**：文件缺失、损坏、维度不匹配或观测异常时仅记录告警并跳过，绝不阻断现有分析。

    Args:
        data: `Analysis.to_json()` 载荷字典，成功时就地写入 `data["cot_coach_card"]`。
        cot_adapter_path: 可选的 V8.5 CoT 旁路 `.safetensors` 路径。
        cot_trace: 可选已生成的单帧 CoT 解释字典（传入时直接格式化，无需再跑模型）。
        adapter: 可选工作台 AI 适配器（通常为 `M1Adapter`），用于获取冻结底座与已同步镜像。
        ctx: 可选权威局面上下文（用于确认镜像已同步并提取当前公开观测）。
        desc: 可选公开局面描述（保留接口扩展位）。
        base_model: 可选显式传入的冻结 `V4Model`（优先于 `adapter._load()`）。
        world_batch: 可选显式传入的 `WorldBatch`（优先于镜像实时观测）。
        sequences: 可选规范路径 CSR（配合 `world_batch` 用于门控与动作重排）。
        frame_offsets: 可选帧路径偏移（配合 `sequences` 使用）。
        masks: 可选逐符号合法掩码 CSR（配合 `sequences` 使用）。
        transition_feat: 可选 `trans28.v1` 特征张量。
        trans_valid: 可选 `trans28.v1` 有效掩码。
        entity_labels: 可选公开实体槽位中文名映射。
        action_labels: 可选动作中文覆写映射。
        force_gate: 是否强制开启 CoT 门控（默认 False，遵循门控路由）。

    Returns:
        生成的 `riftbound.cot_coach_card.v1` 卡片字典；未启用或跳过时返回 `None`。
    """
    _ = desc
    if cot_trace is None and cot_adapter_path is None:
        return None

    try:
        if cot_trace is not None:
            from tcg_ai.games.riftbound.adapters.cot_coach import format_cot_coach_card

            card = format_cot_coach_card(
                cot_trace,
                entity_labels=entity_labels,
                action_labels=action_labels,
            )
            data["cot_coach_card"] = card
            return card

        assert cot_adapter_path is not None
        path = Path(cot_adapter_path)
        if not path.is_file():
            _LOG.warning("可选 V8.5 CoT 旁路文件不存在，已跳过：%s", path)
            if record_notice_on_failure:
                data["cot_coach_notice_zh"] = f"思维链旁路文件不存在（{path.name}），已自动回退为常规教练分析。"
            return None

        model = base_model
        if model is None:
            load_fn = getattr(adapter, "_load", None)
            if not callable(load_fn) or not getattr(adapter, "ready", False):
                if record_notice_on_failure:
                    data["cot_coach_notice_zh"] = "当前所选教练模型不支持思维链旁路，已展示常规分析。"
                return None
            model = load_fn()

        wrapper = _load_cached_cot_wrapper(path, model)

        import torch

        from tcg_ai.games.riftbound.adapters.cot_coach import format_cot_coach_cards_from_output

        first_param = next(model.parameters(), None)
        target_device = first_param.device if first_param is not None else torch.device("cpu")

        wb = world_batch
        seqs = sequences
        foffs = frame_offsets
        m_csr = masks
        t_feat = transition_feat
        t_valid = trans_valid

        if wb is None:
            if adapter is None or ctx is None or not hasattr(adapter, "mirror"):
                return None
            from tcg_ai.common.features.batch import adapt_batch
            from tcg_ai.common.inference.policy import transition_inputs

            adapter_lock = getattr(adapter, "_lock", None) or nullcontext()
            with adapter_lock:
                mirror = adapter.mirror
                mirror.sync(ctx)
                pool = mirror.pool
                obs_kwargs: dict[str, Any] = {}
                if not getattr(model.config, "transition_dim", 0) and bool(getattr(pool, "enable_transition", False)):
                    obs_kwargs["compute_transition"] = False
                batch = pool.observe_and_legal_batch([0], limit=4096, **obs_kwargs)
                if batch.get("errors"):
                    raise RuntimeError(f"M1 引擎观测失败：{batch['errors'][0][1]}")
                forced = bool(len(batch["forced_slots"]))
                obs = pool.observe() if forced else batch["observation"]
                wb = adapt_batch(obs, device=target_device, config=model.config)
                if not forced and batch["exhaustive"][0]:
                    seqs = batch["sequences"]
                    foffs = batch["frame_offsets"]
                    m_csr = batch["masks"]
                    t_inputs = transition_inputs(model, batch)
                    t_feat = t_inputs.get("transition_feat")
                    t_valid = t_inputs.get("trans_valid")

        fwd_kwargs: dict[str, Any] = {"force_gate": bool(force_gate)}
        if seqs is not None and foffs is not None and m_csr is not None:
            fwd_kwargs["sequences"] = seqs
            fwd_kwargs["frame_offsets"] = foffs
            fwd_kwargs["masks"] = m_csr
            if t_feat is not None:
                fwd_kwargs["transition_feat"] = t_feat
            if t_valid is not None:
                fwd_kwargs["trans_valid"] = t_valid

        runtime = getattr(adapter, "_runtime", None) if adapter is not None else None
        infer_lock = getattr(runtime, "inference_lock", None) or nullcontext()
        with (
            infer_lock,
            torch.inference_mode(),
            torch.amp.autocast(
                device_type=target_device.type,
                dtype=torch.bfloat16,
                enabled=target_device.type == "cuda",
            ),
        ):
            output = wrapper(wb, **fwd_kwargs)
            cards = format_cot_coach_cards_from_output(
                wrapper,
                output,
                entity_labels_by_frame=[entity_labels] if entity_labels is not None else None,
                action_labels=action_labels,
            )

        if not cards:
            return None
        card = cards[0]
        if adapter_id:
            card["adapter_id"] = str(adapter_id)
        if adapter_name:
            card["adapter_name"] = str(adapter_name)
        data["cot_coach_card"] = card
        return card
    except Exception as exc:
        _LOG.warning("可选 V8.5 CoT 旁路生成失败，已跳过：%s", exc)
        if record_notice_on_failure:
            data["cot_coach_notice_zh"] = "思维链旁路加载失败或与当前底座维度不兼容，已优雅降级为常规教练分析。"
        return None
