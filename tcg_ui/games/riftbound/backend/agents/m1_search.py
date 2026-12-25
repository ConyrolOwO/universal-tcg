"""工作台和分卡组评测共用的 M1 动态搜索档位与 6 路公开信号路由器。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# 各档为世界数、每世界模拟次数。保持原生合法动作和未折叠符文下标。
SEARCH_LEVELS = {"m1_standard": (2, 8), "m1_deep": (4, 16)}

# feat4::Verb 稳定编号。产费和让过仍是可选动作，但不单独触发搜索。
_PASS = 1
_END_TURN = 2
_RESOURCE_TAP = 18
_RESOURCE_RECYCLE = 19
_PASS_AND_RESOURCES = frozenset({_PASS, _END_TURN, _RESOURCE_TAP, _RESOURCE_RECYCLE})

# feat4 window_type 稳定编号（与 adapter/feat3.rs window_index 对齐）。
_WINDOW_MAIN = 0
_WINDOW_SHOWDOWN_FOCUS = 1
_WINDOW_SHOWDOWN_PRIORITY = 2
_WINDOW_SPELL_PRIORITY = 3
_SHOWDOWN_WINDOWS = frozenset({_WINDOW_SHOWDOWN_FOCUS, _WINDOW_SHOWDOWN_PRIORITY, _WINDOW_SPELL_PRIORITY})


@dataclass(frozen=True)
class SearchPlan:
    """动态搜索路由决策结果（严格基于公开观测与策略输出）。

    Attributes:
        should_search: 是否进入多世界树搜索。
        tier: 动态算力档位（0=纯网直选，1=常规主阶段，2=交锋/陷阱/分歧，3=赛点/高能组合）。
        signals: 命中的公开信号标签列表（S1–S6）。
        worlds: 计划世界数。
        sims: 计划每世界模拟次数。
        deadline_ms: 计划时间预算（毫秒）。
        options_overrides: 需要叠加到 MCTS 选项上的参数覆写。
        reason: 面向工作台展示的中文路由说明。
    """

    should_search: bool
    tier: int
    signals: tuple[str, ...]
    worlds: int
    sims: int
    deadline_ms: int
    options_overrides: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


def search_main_action(sequences: dict, start: int, stop: int) -> bool:
    """判断当前完整枚举是否包含主阶段的实际出牌、移动或其他非产费选择。

    Args:
        sequences: 引擎的路径压缩表。
        start: 当前帧首条路径的下标。
        stop: 当前帧路径区间的右端点，不含该项。

    Returns:
        同时存在结束回合和非资源行动时返回 True。
    """
    offsets = sequences["offsets"][start:stop]
    verbs = set(map(int, sequences["symbols"][offsets, 1]))
    return _END_TURN in verbs and not verbs.issubset(_PASS_AND_RESOURCES)


def _distinct_non_resource_sources(sequences: Mapping[str, Any], start: int, stop: int) -> int:
    """统计当前帧中非资源动作涉及的不同动作族/源实体个数。"""
    offsets = sequences["offsets"]
    symbols = sequences["symbols"]
    sources: set[tuple[int, int]] = set()
    for idx in range(start, stop):
        lo = int(offsets[idx])
        hi = int(offsets[idx + 1])
        if lo >= hi:
            continue
        verb = int(symbols[lo, 1])
        if verb in _PASS_AND_RESOURCES:
            continue
        # 路径第 2 个符号通常是动作源实体指针（若无则用 -1 占位）。
        src = int(symbols[lo + 1, 1]) if lo + 1 < hi and int(symbols[lo + 1, 0]) == 1 else -1
        sources.add((verb, src))
    return len(sources)


# S4 策略与 trans28 重排分歧默认门槛：仅评估有效竞争候选，屏蔽低概率尾部噪声。
_S4_DEFAULT_TOP_K = 3
_S4_DEFAULT_MIN_PROB = 0.05
_S4_DEFAULT_DELTA_THRESHOLD = 1.5


def _softmax(log_pi: np.ndarray) -> np.ndarray:
    """数值稳定 softmax，将对数策略归一化为概率分布。"""
    arr = np.asarray(log_pi, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr
    shifted = arr - float(np.max(arr))
    exp_v = np.exp(np.clip(shifted, -700.0, 0.0))
    total = float(exp_v.sum())
    if total <= 0.0 or not np.isfinite(total):
        out = np.zeros_like(arr)
        out[int(np.argmax(arr))] = 1.0
        return out
    return exp_v / total


def _detect_policy_trans_divergence(
    log_pi_base: np.ndarray | None,
    log_pi_final: np.ndarray | None,
    reranker_delta_max: float | None,
    *,
    top_k: int = _S4_DEFAULT_TOP_K,
    min_prob: float = _S4_DEFAULT_MIN_PROB,
    delta_threshold: float = _S4_DEFAULT_DELTA_THRESHOLD,
) -> bool:
    """判定基础策略与 `trans28` 重排头在有效竞争候选集合上是否存在真实方向分歧。

    当同时提供 `log_pi_base` 与 `log_pi_final` 时，忽略全动作尾部最大值 `reranker_delta_max`，
    仅在基础策略或重排策略的 Top-K 且 `max(p_base, p_final) >= min_prob` 有效竞争候选上判定：
    1. 重排后首选动作与基础策略 `top1` 不一致（`argmax` 翻转）；
    2. 或某有效竞争候选相对 `base_top1` 的 `trans28` 净重排优势
       `(log_pi_final[j] - log_pi_base[j]) - (log_pi_final[top1] - log_pi_base[top1]) >= delta_threshold`
       （帧内归一化常数 `log Z` 自动抵消，且顺向强化 `base_top1` 不会误触）。

    若调用方未提供完整向量（旧接口兼容），才退回标量 `reranker_delta_max >= delta_threshold`。
    """
    if log_pi_base is not None and log_pi_final is not None:
        base_arr = np.asarray(log_pi_base, dtype=np.float64).ravel()
        final_arr = np.asarray(log_pi_final, dtype=np.float64).ravel()
        if base_arr.size < 2 or base_arr.size != final_arr.size:
            return False
        base_top1 = int(np.argmax(base_arr))
        final_top1 = int(np.argmax(final_arr))
        if base_top1 != final_top1:
            return True

        p_base = _softmax(base_arr)
        p_final = _softmax(final_arr)
        k = max(2, min(int(top_k), int(base_arr.size)))
        top_base = set(np.argsort(-p_base, kind="mergesort")[:k].tolist())
        top_final = set(np.argsort(-p_final, kind="mergesort")[:k].tolist())
        contenders = [
            idx
            for idx in (top_base | top_final)
            if idx != base_top1 and max(float(p_base[idx]), float(p_final[idx])) >= float(min_prob)
        ]
        if not contenders:
            return False
        rel_delta = (final_arr - base_arr) - float(final_arr[base_top1] - base_arr[base_top1])
        return any(float(rel_delta[idx]) >= float(delta_threshold) for idx in contenders)

    return reranker_delta_max is not None and float(reranker_delta_max) >= float(delta_threshold)


def _top_margin(log_pi: np.ndarray | None) -> float | None:
    """计算对数策略前两名之差，候选少于 2 个时返回 None。"""
    if log_pi is None:
        return None
    arr = np.asarray(log_pi, dtype=np.float64).ravel()
    if arr.size < 2:
        return None
    top2 = np.partition(arr, -2)[-2:]
    return float(top2[1] - top2[0])


def plan_dynamic_search(
    obs: Mapping[str, Any] | None,
    sequences: Mapping[str, Any],
    start: int,
    stop: int,
    *,
    base_budget: str = "m1_standard",
    base_worlds: int | None = None,
    base_sims: int | None = None,
    base_deadline_ms: int | None = None,
    log_pi_base: np.ndarray | None = None,
    log_pi_final: np.ndarray | None = None,
    reranker_delta_max: float | None = None,
    trans_valid: bool = True,
    transition_feat: np.ndarray | None = None,
    v_pub: float = 0.5,
    prev_v_pub: float | None = None,
    allow_budget_escalation: bool = False,
    s4_top_k: int = _S4_DEFAULT_TOP_K,
    s4_min_prob: float = _S4_DEFAULT_MIN_PROB,
    s4_delta_threshold: float = _S4_DEFAULT_DELTA_THRESHOLD,
) -> SearchPlan:
    """基于 6 路纯公开信号规划当前决策帧的搜索档位与参数覆写。

    信号定义（100% 公开、零特权泄露）：
        - **S1 (`S1_match_point`)**：任一方处于赛点（距胜利 `<=1`）、存在计分/获胜触发、
          或挂起据守分可直接达标。
        - **S2 (`S2_showdown`)**：处于交锋/连锁响应窗口（`ShowdownFocus / ShowdownPriority /
          SpellPriority` 或 `chain_len > 0`）且存在非产费的真实响应动作。
        - **S3 (`S3_opp_trap`)**：对手场上存在盖伏牌（`concealed_count > 0`），或第 3 回合起
          对手留有 `>=3` 可用资源且握有未知手牌（防低熵撞反制/陷阱）。
        - **S4 (`S4_policy_trans_div`)**：基础策略与 `trans28` 重排头在有效竞争候选集合
          （Top-`s4_top_k` 且概率 `>= s4_min_prob`）上首选动作翻转，或竞争候选相对 `top1`
          的净重排优势 `>= s4_delta_threshold`（屏蔽低概率尾部废招噪声）；或高能阶段 `trans28`
          失效需树搜索兜底。
        - **S5 (`S5_value_swing`)**：公开胜率相对上帧跳变 `>= 0.12`，或焦灼局面（`0.35..0.65`）
          下前两选差距 `< 0.6`。
        - **S6 (`S6_main_combo`)**：主阶段高能多源组合局面（可用资源 `>=4` 且 `>=2` 个不同
          非资源动作源）。

    Args:
        obs: 当前帧的 `feat4` 公开观测字典（缺失时退化为仅按合法动作判定）。
        sequences: 引擎合法路径 CSR 字典。
        start: 当前帧路径起止左端点。
        stop: 当前帧路径起止右端点（不含）。
        base_budget: 档位名称（如 `"m1_standard"` / `"m1_deep"` / `"m1_dynamic"`）。
        base_worlds: 档位基准世界数。
        base_sims: 档位基准每世界模拟次数。
        base_deadline_ms: 档位基准时间预算（毫秒）。
        log_pi_base: 重排前基础策略对数分数（可选）。
        log_pi_final: 重排后最终策略对数分数（可选）。
        reranker_delta_max: 旧接口兼容的标量重排最大偏移（仅缺少向量时回退使用）。
        trans_valid: 当前帧 `trans28` 特征是否有效。
        transition_feat: 可选 `[N_actions, 28]` 公开过渡特征，用于检测终局/分差跳变。
        v_pub: 当前公开胜率估计（`[0, 1]`）。
        prev_v_pub: 同对局同席位上一决策帧的公开胜率估计（可选）。
        allow_budget_escalation: 是否允许高危 Tier 2/3 突破基准世界/模拟上限。
        s4_top_k: S4 竞争候选集合的 Top-K 上限（默认 `3`）。
        s4_min_prob: S4 竞争候选的最低策略概率门槛（默认 `0.05`）。
        s4_delta_threshold: S4 竞争候选相对 `top1` 的净重排优势门槛（默认 `1.5`）。

    Returns:
        结构化搜索计划 `SearchPlan`。
    """
    default_worlds, default_sims = SEARCH_LEVELS.get(base_budget, (2, 8))
    worlds = int(base_worlds if base_worlds is not None else default_worlds)
    sims = int(base_sims if base_sims is not None else default_sims)
    deadline_ms = int(base_deadline_ms if base_deadline_ms is not None else (900 if sims <= 8 else 1800))

    n_actions = max(0, int(stop) - int(start))
    if n_actions <= 1:
        return SearchPlan(False, 0, (), 0, 0, 0, {}, "当前仅有一个合法动作，由模型直选")

    offsets = sequences["offsets"][start:stop]
    verbs = set(map(int, sequences["symbols"][offsets, 1]))
    has_non_resource = bool(verbs) and not verbs.issubset(_PASS_AND_RESOURCES)
    if not has_non_resource:
        return SearchPlan(False, 0, (), 0, 0, 0, {}, "此步仅含让过或基础产费，由 M1 直选")

    is_main_action = _END_TURN in verbs

    # 提取公开标量（全部来自 feat4 公开观测）。
    turn = 1
    window_type = _WINDOW_MAIN if is_main_action else -1
    chain_len = 0
    is_chain_window = False
    own_dist = 8
    opp_dist = 8
    own_match_point = False
    opp_match_point = False
    own_pending_hold = 0
    opp_pending_hold = 0
    own_avail = 0
    opp_avail = 0
    opp_hidden_hand = 0
    opp_concealed = 0
    has_scoring_trigger = False

    if obs is not None and "global" in obs and len(obs["global"]) > 0:
        g = np.asarray(obs["global"])[0]
        turn = max(1, int(g[0]))
        window_type = int(g[5])
        chain_len = max(0, int(g[6]))
        is_chain_window = bool(int(g[18])) if g.shape[0] > 18 else False
        if "global_player" in obs and len(obs["global_player"]) >= 2:
            gp = np.asarray(obs["global_player"]).reshape(-1, 2, obs["global_player"].shape[-1])[0]
            own_gp, opp_gp = gp[0], gp[1]
            own_dist = max(0, int(own_gp[3]))
            opp_dist = max(0, int(opp_gp[3]))
            own_match_point = bool(int(own_gp[4])) or own_dist <= 1
            opp_match_point = bool(int(opp_gp[4])) or opp_dist <= 1
            own_pending_hold = max(0, int(own_gp[5]))
            opp_pending_hold = max(0, int(opp_gp[5]))
            own_avail = max(0, int(own_gp[7]))
            opp_avail = max(0, int(opp_gp[7]))
            opp_hidden_hand = max(0, int(opp_gp[9]))
            opp_concealed = max(0, int(opp_gp[12]))
        if "entity_dyn" in obs and len(obs["entity_dyn"]) > 0:
            dyn = np.asarray(obs["entity_dyn"])
            if dyn.ndim == 2 and dyn.shape[1] > 15:
                has_scoring_trigger = bool(np.any(dyn[:, 15] > 0))

    # 可选检查 trans28 是否提示有直接终局候选。
    trans_terminal_swing = False
    if transition_feat is not None and trans_valid:
        tf = np.asarray(transition_feat, dtype=np.float32)
        if tf.ndim == 2 and tf.shape[0] >= stop and tf.shape[1] >= 2:
            frame_tf = tf[start:stop]
            # 任一候选出现显著正/负终局或分差标志（保守阈值防止噪声误触）。
            if frame_tf.shape[0] >= 2 and float(np.max(np.abs(frame_tf[:, 0]))) >= 0.9:
                trans_terminal_swing = True

    signals: list[str] = []

    # S1: 赛点 / 致胜触发 / 挂起据守达标。
    s1 = (
        own_match_point
        or opp_match_point
        or has_scoring_trigger
        or (own_pending_hold > 0 and own_pending_hold >= own_dist)
        or (opp_pending_hold > 0 and opp_pending_hold >= opp_dist)
        or trans_terminal_swing
    )
    if s1:
        signals.append("S1_match_point")

    # S2: 交锋或连锁响应窗口且具备真实非产费响应。
    s2 = window_type in _SHOWDOWN_WINDOWS or is_chain_window or chain_len > 0
    if s2:
        signals.append("S2_showdown")

    # S3: 对手盖伏陷阱或第 3 回合起留 >=3 费且有未知手牌。
    s3 = opp_concealed > 0 or (opp_avail >= 3 and opp_hidden_hand >= 1 and (turn >= 3 or s2))
    if s3:
        signals.append("S3_opp_trap")

    # S4: 基础策略与 trans28 重排头在有效竞争候选集合上的真实分歧，或高能阶段重排失效。
    s4 = _detect_policy_trans_divergence(
        log_pi_base,
        log_pi_final,
        reranker_delta_max,
        top_k=s4_top_k,
        min_prob=s4_min_prob,
        delta_threshold=s4_delta_threshold,
    ) or (not trans_valid and turn >= 3 and (is_main_action or s2))
    if s4:
        signals.append("S4_policy_trans_div")

    # S5: 公开胜率剧烈跳变或焦灼且前两选接近。
    margin = _top_margin(log_pi_final if log_pi_final is not None else log_pi_base)
    s5 = (prev_v_pub is not None and abs(float(v_pub) - float(prev_v_pub)) >= 0.12) or (
        0.35 <= float(v_pub) <= 0.65 and margin is not None and margin < 0.6 and turn >= 3
    )
    if s5:
        signals.append("S5_value_swing")

    # S6: 主阶段高能多源组合局面。
    s6 = is_main_action and own_avail >= 4 and turn >= 3 and _distinct_non_resource_sources(sequences, start, stop) >= 2
    if s6:
        signals.append("S6_main_combo")

    should_search = (
        is_main_action or s1 or s2 or (s3 and (s4 or s5)) or (s4 and window_type in (_WINDOW_MAIN, *_SHOWDOWN_WINDOWS))
    )
    if not should_search:
        return SearchPlan(False, 0, tuple(signals), 0, 0, 0, {}, "此步不涉及关键主行动或交锋响应，由 M1 直选")

    if s1 or (s6 and (s3 or s4 or s5)):
        tier = 3
    elif s2 or s3 or s4 or s5:
        tier = 2
    else:
        tier = 1

    if allow_budget_escalation:
        if tier == 3:
            worlds = max(worlds, 8)
            sims = max(sims, 24)
            deadline_ms = max(deadline_ms, 3000)
        elif tier == 2:
            worlds = max(worlds, 4)
            sims = max(sims, 16)
            deadline_ms = max(deadline_ms, 1800)

    overrides: dict[str, Any] = {}
    if tier == 2:
        overrides = {
            "quiescence_depth": 4,
            "protect_responses": True,
            "risk_lambda": 0.08,
        }
    elif tier == 3:
        overrides = {
            "quiescence_depth": 4,
            "protect_responses": True,
            "risk_lambda": 0.10,
        }
        if sims >= 12:
            overrides.update(
                exploration="first_visit",
                first_budget=min(8, max(4, sims // 2)),
                split_visits=True,
                review_top_k=3,
                review_rounds=2,
            )

    if tier == 3:
        reason = "赛点或高能组合关键帧，启用深层响应与复核搜索"
    elif s2:
        reason = "交锋或连锁响应窗口，启用静止搜索与响应保护"
    elif tier == 2:
        reason = "检测到对手陷阱、重排分歧或胜率波动，提升风险厌恶与响应搜索"
    else:
        reason = "常规主阶段行动，执行标准多世界搜索"

    return SearchPlan(
        should_search=True,
        tier=tier,
        signals=tuple(signals),
        worlds=worlds,
        sims=sims,
        deadline_ms=deadline_ms,
        options_overrides=overrides,
        reason=reason,
    )
