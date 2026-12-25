"""纯策略解码温控、响应窗保守门控与公开价值平局微调诊断工具。

针对 `#80` 发现的现役策略网 `sample_t1.0 -> leaf_greedy` 系统性胜率落差
（`Nemesis V2 u13723` `-6.17 pp`、`Human-BC-V1 u14000` `-9.88 pp`）以及 `#96` 暴露的
`chain/battle` 响应窗过度交牌现象，提供零额外搜索开销的统一解码策略族与逐阶段归因器：

1. **统一可对比解码策略家族（`DecodeStrategy`）**：
   - `leaf_greedy`（$T = 0$，确定性 `argmax(log_pi)`）
   - `sample_t1.0`（$T = 1.0$，按原联合策略分布采样）
   - `low_temp_sample`（低温采样，如 T ∈ {0.25, 0.50}）
   - `top_p_nucleus`（核采样，如 $p = 0.85, T = 0.50$）
   - `response_cautious_greedy`（仅在 `battle / chain` 交锋响应窗对 `Pass` 施加可配置保守偏移或温和温控）
   - `vpub_tiebreak_greedy`（在 Top-1/Top-2 接近时，用 `trans28.v1` 或公开价值做零前向成本平局微调）
2. **逐帧熵与动作分布漂移归因器**：
   按 `main / battle / chain / mulligan` 四阶段统计策略熵、Top-1/Top-2 边际、
   相对 `leaf_greedy` 分歧率、动作族分裂反转率、重复循环率、交锋/连锁窗 `Pass` 率，
   并在同发牌换席对局中换算预期 `R-Elo` 差值与 95% 区间。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tcg_ai.common.assets import CONFIG_DIR
from tcg_ai.common.checkpoint.weights import build_v4_model_from_safetensors
from tcg_ai.common.evaluation.arena import _bootstrap_cluster_ci95, _make_balanced_swap_schedule
from tcg_ai.common.feat4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.batch import FEAT4_COLUMNS
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.inference.policy import transition_inputs
from tcg_ai.common.models.decoder import beam_search
from tcg_ai.common.training.runtime import bridge, locked_asset_path
from tcg_ai.games.riftbound.evaluation.endgame_common import (
    ENDGAME_RULES,
    TOURNAMENT_DECKS_DIR,
    VERB_END_TURN,
    VERB_PASS,
)

DECODE_ABLATION_SCHEMA_VERSION = "riftbound.decode_ablation.v1"

#: 公开全局头列索引，严格对齐 `FEAT4_COLUMNS["global"]`。
_G_TURN = FEAT4_COLUMNS["global"].index("turn")
_G_IS_MY_TURN = FEAT4_COLUMNS["global"].index("is_my_turn")
_G_PHASE_ID = FEAT4_COLUMNS["global"].index("phase_id")
_G_WINDOW_TYPE = FEAT4_COLUMNS["global"].index("window_type")
_G_CHAIN_LEN = FEAT4_COLUMNS["global"].index("chain_len")
_G_SHOWDOWN_SITE = FEAT4_COLUMNS["global"].index("showdown_site")
_G_IS_CHAIN_WINDOW = FEAT4_COLUMNS["global"].index("is_chain_window")

#: 起手换牌动词编号（对齐 `endgame_common.VERB_NAMES`）。
VERB_MULLIGAN_SWAP = 22
#: 非被动主动响应动词范围（Play..Activate3）。
_ACTIVE_ACTION_VERBS = frozenset(range(5, 18))
#: 统计的四阶段固定顺序。
PHASE_TAGS: tuple[str, ...] = ("main", "battle", "chain", "mulligan")
#: 交锋与连锁响应窗口集合。
RESPONSE_PHASES: frozenset[str] = frozenset({"battle", "chain"})


class DecodeStrategyKind(StrEnum):
    """纯策略推理阶段的可对比解码模式枚举"""

    LEAF_GREEDY = "leaf_greedy"
    SAMPLE_T1 = "sample_t1.0"
    LOW_TEMP_SAMPLE = "low_temp_sample"
    TOP_P_NUCLEUS = "top_p_nucleus"
    RESPONSE_CAUTIOUS_GREEDY = "response_cautious_greedy"
    VPUB_TIEBREAK_GREEDY = "vpub_tiebreak_greedy"


@dataclass(frozen=True)
class DecodeStrategy:
    """单个可对比纯策略解码配置

    Attributes:
        name: 策略唯一可读名称。
        kind: 解码策略家族类型。
        temperature: 采样温度（贪心类为 `0.0`，采样类须为正数）。
        top_p: 核采样累积概率截断阈值，范围 `(0, 1]`。
        pass_bonus_logit: `response_cautious_greedy` / `vpub_tiebreak_greedy` 在交锋/连锁窗
            向合法 `Pass` 动作施加的保守对数先验加成。
        response_temperature: `response_cautious_greedy` 在交锋/连锁窗的可选温和采样温度
            （`0.0` 表示确定性选优，`> 0` 表示保守加成后按该温度采样）。
        tie_margin_prob: `vpub_tiebreak_greedy` 触发平局微调的 Top-1 与 Top-2 先验概率差门槛。
        tie_vpub_weight: 平局微调中公开价值 / `trans28.v1` 评分对对数先验的加成系数。
    """

    name: str
    kind: DecodeStrategyKind
    temperature: float = 0.0
    top_p: float = 1.0
    pass_bonus_logit: float = 0.0
    response_temperature: float = 0.0
    tie_margin_prob: float = 0.08
    tie_vpub_weight: float = 0.50

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("strategy name must be non-empty")
        for attr in (
            "temperature",
            "top_p",
            "pass_bonus_logit",
            "response_temperature",
            "tie_margin_prob",
            "tie_vpub_weight",
        ):
            val = float(getattr(self, attr))
            if not math.isfinite(val):
                raise ValueError(f"{attr} must be finite, got {val!r}")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0")
        if self.kind in (DecodeStrategyKind.SAMPLE_T1, DecodeStrategyKind.LOW_TEMP_SAMPLE) and self.temperature <= 0.0:
            raise ValueError(f"{self.kind.value} requires temperature > 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must lie in (0, 1]")
        if self.response_temperature < 0.0:
            raise ValueError("response_temperature must be >= 0")
        if not 0.0 <= self.tie_margin_prob <= 1.0:
            raise ValueError("tie_margin_prob must lie in [0, 1]")
        if self.tie_vpub_weight < 0.0:
            raise ValueError("tie_vpub_weight must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的策略参数字典"""
        return {
            "name": self.name,
            "kind": self.kind.value,
            "temperature": round(float(self.temperature), 6),
            "top_p": round(float(self.top_p), 6),
            "pass_bonus_logit": round(float(self.pass_bonus_logit), 6),
            "response_temperature": round(float(self.response_temperature), 6),
            "tie_margin_prob": round(float(self.tie_margin_prob), 6),
            "tie_vpub_weight": round(float(self.tie_vpub_weight), 6),
        }


#: 默认全套 7 组可对比纯策略解码配置。
DEFAULT_DECODE_STRATEGIES: tuple[DecodeStrategy, ...] = (
    DecodeStrategy(name="leaf_greedy", kind=DecodeStrategyKind.LEAF_GREEDY, temperature=0.0),
    DecodeStrategy(name="sample_t1.0", kind=DecodeStrategyKind.SAMPLE_T1, temperature=1.0),
    DecodeStrategy(name="low_temp_0.25", kind=DecodeStrategyKind.LOW_TEMP_SAMPLE, temperature=0.25),
    DecodeStrategy(name="low_temp_0.50", kind=DecodeStrategyKind.LOW_TEMP_SAMPLE, temperature=0.50),
    DecodeStrategy(name="top_p_0.85_t0.50", kind=DecodeStrategyKind.TOP_P_NUCLEUS, temperature=0.50, top_p=0.85),
    DecodeStrategy(
        name="response_cautious_greedy",
        kind=DecodeStrategyKind.RESPONSE_CAUTIOUS_GREEDY,
        temperature=0.0,
        pass_bonus_logit=0.45,
        response_temperature=0.0,
    ),
    DecodeStrategy(
        name="vpub_tiebreak_greedy",
        kind=DecodeStrategyKind.VPUB_TIEBREAK_GREEDY,
        temperature=0.0,
        pass_bonus_logit=0.25,
        tie_margin_prob=0.10,
        tie_vpub_weight=0.60,
    ),
)

_PRESET_MAP: dict[str, DecodeStrategy] = {s.name: s for s in DEFAULT_DECODE_STRATEGIES}


def resolve_strategy_presets(names: Sequence[str] | None = None) -> list[DecodeStrategy]:
    """按预设名解析待对比的解码策略列表

    Args:
        names: 策略名序列；为 `None` 或空时返回全部默认 7 组策略。

    Returns:
        保序去重后的 `DecodeStrategy` 列表。

    Raises:
        ValueError: 包含未知策略名。
    """
    if not names:
        return list(DEFAULT_DECODE_STRATEGIES)
    out: list[DecodeStrategy] = []
    seen: set[str] = set()
    for raw in names:
        for token in str(raw).split(","):
            key = token.strip()
            if not key or key in seen:
                continue
            if key not in _PRESET_MAP:
                known = ", ".join(sorted(_PRESET_MAP))
                raise ValueError(f"unknown decode strategy {key!r}; supported presets: {known}")
            seen.add(key)
            out.append(_PRESET_MAP[key])
    if not out:
        return list(DEFAULT_DECODE_STRATEGIES)
    return out


def _stable_softmax(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """数值稳定的温度 softmax"""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("logits must be a non-empty 1D array")
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return np.full(len(arr), 1.0 / len(arr), dtype=np.float64)
    t = max(float(temperature), 1e-6)
    shifted = np.where(finite_mask, (arr - float(np.max(arr[finite_mask]))) / t, -1e9)
    exp_v = np.where(finite_mask, np.exp(np.clip(shifted, -700.0, 0.0)), 0.0)
    total = float(exp_v.sum())
    if total <= 0.0 or not math.isfinite(total):
        probs = np.zeros(len(arr), dtype=np.float64)
        probs[int(np.argmax(np.where(finite_mask, arr, -np.inf)))] = 1.0
        return probs
    return exp_v / total


def classify_frame_phase(
    global_row: Sequence[int | float] | np.ndarray,
    *,
    first_verbs: Sequence[int] | None = None,
) -> str:
    """根据公开全局头与候选首动词将决策帧划分为 `main / battle / chain / mulligan`

    Args:
        global_row: 单帧 `observation["global"]` 行向量（至少 19 列）。
        first_verbs: 可选本帧合法动作的首动词编号列表。

    Returns:
        四阶段标签之一：`"mulligan"`、`"chain"`、`"battle"` 或 `"main"`。
    """
    if first_verbs and any(int(v) == VERB_MULLIGAN_SWAP for v in first_verbs):
        return "mulligan"
    row = np.asarray(global_row)
    if row.ndim != 1 or len(row) <= _G_IS_CHAIN_WINDOW:
        return "main"
    turn = int(row[_G_TURN])
    is_my_turn = int(row[_G_IS_MY_TURN]) > 0
    phase_id = int(row[_G_PHASE_ID])
    window_type = int(row[_G_WINDOW_TYPE])
    chain_len = int(row[_G_CHAIN_LEN])
    showdown_site = int(row[_G_SHOWDOWN_SITE])
    is_chain_flag = int(row[_G_IS_CHAIN_WINDOW]) > 0

    if turn == 0 and phase_id == 0 and window_type == 0 and not is_my_turn:
        return "mulligan"
    if window_type == 3 or is_chain_flag or chain_len > 0:
        return "chain"
    if window_type in (1, 2) or showdown_site >= 0:
        return "battle"
    return "main"


def extract_first_verbs(sequences: Mapping[str, np.ndarray], a: int, b: int) -> list[int]:
    """提取 CSR 切片 `[a, b)` 内每条候选规范路径的首动词编号（非动词首符记 `-1`）"""
    offsets = sequences["offsets"]
    symbols = sequences["symbols"]
    verbs: list[int] = []
    for idx in range(a, b):
        s0 = int(offsets[idx])
        s1 = int(offsets[idx + 1])
        if s0 < s1 and int(symbols[s0, 0]) == 0:
            verbs.append(int(symbols[s0, 1]))
        else:
            verbs.append(-1)
    return verbs


def extract_action_family_keys(sequences: Mapping[str, np.ndarray], a: int, b: int) -> list[tuple[int, int, int]]:
    """提取每条候选路径的动作族签名 `(verb, second_kind, second_val)`，用于诊断多目标概率稀释"""
    offsets = sequences["offsets"]
    symbols = sequences["symbols"]
    families: list[tuple[int, int, int]] = []
    for idx in range(a, b):
        s0 = int(offsets[idx])
        s1 = int(offsets[idx + 1])
        if s0 >= s1:
            families.append((-1, -1, -1))
            continue
        v = int(symbols[s0, 1]) if int(symbols[s0, 0]) == 0 else -1
        if s0 + 1 < s1:
            families.append((v, int(symbols[s0 + 1, 0]), int(symbols[s0 + 1, 1])))
        else:
            families.append((v, 0, 0))
    return families


def trans28_tiebreak_score(row: Sequence[float] | np.ndarray) -> float:
    """将单条候选动作的公开 `trans28.v1` 摘要压缩为 `(-1, 1)` 有界局势微调分

    严格使用 `transition.rs::Summary` 公开列（立即胜负、得分/控区/单位/战力/交锋/手牌/残费），
    零隐藏信息、零额外神经前向开销。
    """
    arr = np.asarray(row, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < 23 or not np.all(np.isfinite(arr[:23])):
        return 0.0
    raw = (
        4.0 * (arr[0] - arr[1])
        + 1.8 * (arr[2] - arr[4])
        + 0.7 * (arr[17] - arr[18])
        + 0.6 * (arr[6] - arr[8])
        + 0.4 * (arr[10] - arr[12])
        + 0.5 * (arr[14] * arr[15])
        + 0.25 * (arr[21] - arr[22])
        + 0.10 * arr[19]
    )
    return float(math.tanh(raw / 2.0))


def _apply_top_p(probs: np.ndarray, top_p: float) -> np.ndarray:
    """按累积概率阈值 `top_p` 截断尾部候选并重新归一化（至少保留 Top-1 候选）"""
    if top_p >= 1.0 or len(probs) <= 1:
        return probs
    order = np.argsort(-probs, kind="mergesort")
    sorted_p = probs[order]
    cumsum = np.cumsum(sorted_p)
    keep_count = int(np.searchsorted(cumsum, top_p, side="left")) + 1
    keep_count = max(1, min(len(probs), keep_count))
    kept = np.zeros_like(probs)
    keep_idx = order[:keep_count]
    kept[keep_idx] = probs[keep_idx]
    total = float(kept.sum())
    if total <= 0.0:
        kept[order[0]] = 1.0
        return kept
    return kept / total


def effective_action_probs(
    log_pi: Sequence[float] | np.ndarray,
    strategy: DecodeStrategy,
    *,
    phase_tag: str = "main",
    first_verbs: Sequence[int] | None = None,
    transition_feat: np.ndarray | None = None,
    trans_valid: bool = False,
    candidate_values: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """计算指定解码策略在单帧合法动作上的精确有效概率分布

    对于确定性策略（`leaf_greedy`、无温度 `response_cautious_greedy`、`vpub_tiebreak_greedy`），
    返回在所选动作处为 `1.0` 的 one-hot 分布；对于随机/核采样策略，返回归一化采样概率分布。

    Args:
        log_pi: 完整合法动作联合对数概率 `[K]`。
        strategy: 解码策略配置。
        phase_tag: 当前决策阶段标签（`main / battle / chain / mulligan`）。
        first_verbs: 可选合法动作首动词编号 `[K]`。
        transition_feat: 可选该帧公开 `trans28.v1` 特征 `[K, 28]`。
        trans_valid: 该帧 `trans28.v1` 是否有效。
        candidate_values: 可选外部候选公开价值 `[K]`（如 1-step `v_pub` 估值，优先于 `trans28`）。

    Returns:
        和为 `1.0` 的非负概率向量 `[K]`。
    """
    lp = np.asarray(log_pi, dtype=np.float64)
    k = len(lp)
    if k == 0:
        raise ValueError("log_pi must be non-empty")
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    kind = strategy.kind
    if kind is DecodeStrategyKind.LEAF_GREEDY:
        out = np.zeros(k, dtype=np.float64)
        out[int(np.argmax(lp))] = 1.0
        return out

    if kind is DecodeStrategyKind.SAMPLE_T1:
        return _stable_softmax(lp, temperature=strategy.temperature)

    if kind is DecodeStrategyKind.LOW_TEMP_SAMPLE:
        return _stable_softmax(lp, temperature=strategy.temperature)

    if kind is DecodeStrategyKind.TOP_P_NUCLEUS:
        temp = strategy.temperature if strategy.temperature > 0.0 else 1.0
        base_p = _stable_softmax(lp, temperature=temp)
        return _apply_top_p(base_p, strategy.top_p)

    adjusted = lp.copy()
    in_response = phase_tag in RESPONSE_PHASES
    has_verbs = first_verbs is not None and len(first_verbs) == k
    if in_response and has_verbs and strategy.pass_bonus_logit != 0.0:
        assert first_verbs is not None
        for idx, verb in enumerate(first_verbs):
            if int(verb) == VERB_PASS:
                adjusted[idx] += float(strategy.pass_bonus_logit)

    if kind is DecodeStrategyKind.RESPONSE_CAUTIOUS_GREEDY:
        if in_response and strategy.response_temperature > 0.0:
            probs = _stable_softmax(adjusted, temperature=strategy.response_temperature)
            return _apply_top_p(probs, strategy.top_p)
        out = np.zeros(k, dtype=np.float64)
        out[int(np.argmax(adjusted))] = 1.0
        return out

    if kind is DecodeStrategyKind.VPUB_TIEBREAK_GREEDY:
        base_probs = _stable_softmax(lp, temperature=1.0)
        order = np.argsort(-base_probs, kind="mergesort")
        top1_p = float(base_probs[order[0]])
        top2_p = float(base_probs[order[1]])
        if (top1_p - top2_p) <= strategy.tie_margin_prob and strategy.tie_vpub_weight > 0.0:
            # 仅对落入平局窄带内的候选叠加公开价值或 trans28 微调，防止低先验噪声反客为主。
            tie_floor = max(0.0, top1_p - max(strategy.tie_margin_prob, 1e-6))
            tie_mask = base_probs >= tie_floor
            tie_scores = np.zeros(k, dtype=np.float64)
            if candidate_values is not None and len(candidate_values) == k:
                vals = np.asarray(candidate_values, dtype=np.float64)
                finite = np.isfinite(vals)
                if np.any(finite):
                    mean_v = float(vals[finite].mean())
                    tie_scores = np.where(finite, np.clip(vals - mean_v, -1.0, 1.0), 0.0)
            elif trans_valid and transition_feat is not None and len(transition_feat) == k:
                raw_t = np.array([trans28_tiebreak_score(transition_feat[i]) for i in range(k)], dtype=np.float64)
                tie_scores = raw_t - float(raw_t[tie_mask].mean()) if np.any(tie_mask) else raw_t
            adjusted = np.where(tie_mask, adjusted + strategy.tie_vpub_weight * tie_scores, adjusted)
        out = np.zeros(k, dtype=np.float64)
        out[int(np.argmax(adjusted))] = 1.0
        return out

    raise ValueError(f"unsupported DecodeStrategyKind: {kind!r}")


def select_action_index(
    log_pi: Sequence[float] | np.ndarray,
    strategy: DecodeStrategy,
    rng: np.random.Generator,
    *,
    phase_tag: str = "main",
    first_verbs: Sequence[int] | None = None,
    transition_feat: np.ndarray | None = None,
    trans_valid: bool = False,
    candidate_values: Sequence[float] | np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
    """按指定解码策略选择单帧合法动作下标，并同步返回有效分布

    Args:
        log_pi: 候选动作联合对数概率 `[K]`。
        strategy: 解码策略配置。
        rng: 局部确定性 NumPy 随机数生成器（绝不污染全局随机状态）。
        phase_tag: 阶段标签。
        first_verbs: 候选首动词列表。
        transition_feat: 可选 `trans28.v1` 特征 `[K, 28]`。
        trans_valid: `trans28.v1` 是否有效。
        candidate_values: 可选候选公开价值 `[K]`。

    Returns:
        `(picked_index, effective_probs)`。
    """
    probs = effective_action_probs(
        log_pi,
        strategy,
        phase_tag=phase_tag,
        first_verbs=first_verbs,
        transition_feat=transition_feat,
        trans_valid=trans_valid,
        candidate_values=candidate_values,
    )
    if float(probs.max()) >= 1.0 - 1e-12:
        return int(np.argmax(probs)), probs
    picked = int(rng.choice(len(probs), p=probs))
    return picked, probs


def winrate_to_elo_delta(winrate: float, *, eps: float = 1e-4) -> float:
    """将胜率 `w` 换算为标准预期 R-Elo 差值 `400 * log10(w / (1 - w))`（边界平滑截断无 NaN/Inf）"""
    if not math.isfinite(winrate):
        return 0.0
    w = min(1.0 - eps, max(eps, float(winrate)))
    return float(400.0 * math.log10(w / (1.0 - w)))


def wilson_ci_95(score_sum: float, total: int) -> tuple[float, float]:
    """计算二项/半胜率得分的 95% Wilson 置信区间"""
    if total <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    p = min(1.0, max(0.0, float(score_sum) / float(total)))
    denom = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return (max(0.0, (center - margin) / denom), min(1.0, (center + margin) / denom))


@dataclass(frozen=True)
class RecordedDecisionFrame:
    """可供离线零开销多策略对比归因的单帧公开策略快照"""

    phase_tag: str
    log_pi: np.ndarray
    first_verbs: tuple[int, ...] = ()
    action_families: tuple[tuple[int, int, int], ...] = ()
    transition_feat: np.ndarray | None = None
    trans_valid: bool = False
    candidate_values: np.ndarray | None = None
    turn: int = 0
    board_signature: str = ""
    action_wires: tuple[str, ...] = ()


class _PhaseBucket:
    """单个阶段的逐帧熵、分布漂移、动作族分裂与交锋 `Pass` 率在线累计器"""

    def __init__(self) -> None:
        self.frames: int = 0
        self.entropy_sum: float = 0.0
        self.norm_entropy_sum: float = 0.0
        self.top1_prob_sum: float = 0.0
        self.top1_top2_margin_sum: float = 0.0
        self.close_tie_frames: int = 0
        self.greedy_disagree_emp: int = 0
        self.greedy_disagree_exp: float = 0.0
        self.sample_t1_disagree_exp: float = 0.0
        self.kl_from_sample_t1_sum: float = 0.0
        self.pass_legal_frames: int = 0
        self.pass_picked_emp: int = 0
        self.pass_prob_exp: float = 0.0
        self.family_split_frames: int = 0
        self.family_flip_vs_greedy: int = 0
        self.repeat_loop_events: int = 0

    def add(
        self,
        *,
        base_probs: np.ndarray,
        eff_probs: np.ndarray,
        picked: int,
        first_verbs: Sequence[int] | None = None,
        action_families: Sequence[tuple[int, int, int]] | None = None,
        is_repeat_loop: bool = False,
        tie_threshold: float = 0.08,
    ) -> None:
        k = len(base_probs)
        if k <= 1:
            return
        self.frames += 1
        safe_base = np.clip(base_probs, 1e-12, 1.0)
        ent = float(-np.sum(base_probs * np.log(safe_base)))
        norm_ent = ent / math.log(k)
        self.entropy_sum += ent
        self.norm_entropy_sum += norm_ent

        order = np.argsort(-base_probs, kind="mergesort")
        top1_idx = int(order[0])
        top1_p = float(base_probs[top1_idx])
        top2_p = float(base_probs[order[1]])
        margin = top1_p - top2_p
        self.top1_prob_sum += top1_p
        self.top1_top2_margin_sum += margin
        if margin <= tie_threshold:
            self.close_tie_frames += 1

        if picked != top1_idx:
            self.greedy_disagree_emp += 1
        self.greedy_disagree_exp += float(1.0 - eff_probs[top1_idx])
        self.sample_t1_disagree_exp += float(1.0 - np.dot(eff_probs, base_probs))

        nz = eff_probs > 1e-12
        kl = float(np.sum(eff_probs[nz] * (np.log(eff_probs[nz]) - np.log(safe_base[nz]))))
        self.kl_from_sample_t1_sum += max(0.0, kl)

        if first_verbs is not None and len(first_verbs) == k:
            pass_indices = [i for i, v in enumerate(first_verbs) if int(v) == VERB_PASS]
            if pass_indices:
                self.pass_legal_frames += 1
                if picked in pass_indices:
                    self.pass_picked_emp += 1
                self.pass_prob_exp += float(sum(eff_probs[i] for i in pass_indices))

        if action_families is not None and len(action_families) == k:
            fam_mass: dict[tuple[int, int, int], float] = defaultdict(float)
            for idx, fam in enumerate(action_families):
                fam_mass[fam] += float(base_probs[idx])
            if len(fam_mass) >= 2:
                self.family_split_frames += 1
                best_fam = max(fam_mass.items(), key=lambda item: item[1])[0]
                if action_families[top1_idx] != best_fam:
                    self.family_flip_vs_greedy += 1

        if is_repeat_loop:
            self.repeat_loop_events += 1

    def to_dict(self) -> dict[str, Any]:
        n = self.frames
        if n == 0:
            return {
                "frames": 0,
                "mean_entropy": 0.0,
                "mean_norm_entropy": 0.0,
                "mean_top1_prob": 0.0,
                "mean_top1_top2_margin": 0.0,
                "close_tie_rate": 0.0,
                "greedy_disagreement_rate": 0.0,
                "expected_greedy_disagreement_rate": 0.0,
                "sample_t1_disagreement_rate": 0.0,
                "kl_from_sample_t1": 0.0,
                "pass_legal_frames": 0,
                "pass_rate_when_legal": None,
                "expected_pass_rate_when_legal": None,
                "argmax_vs_family_flip_rate": None,
                "repeat_loop_events": 0,
                "repeat_loop_rate": 0.0,
            }
        return {
            "frames": n,
            "mean_entropy": round(self.entropy_sum / n, 6),
            "mean_norm_entropy": round(self.norm_entropy_sum / n, 6),
            "mean_top1_prob": round(self.top1_prob_sum / n, 6),
            "mean_top1_top2_margin": round(self.top1_top2_margin_sum / n, 6),
            "close_tie_rate": round(self.close_tie_frames / n, 6),
            "greedy_disagreement_rate": round(self.greedy_disagree_emp / n, 6),
            "expected_greedy_disagreement_rate": round(self.greedy_disagree_exp / n, 6),
            "sample_t1_disagreement_rate": round(self.sample_t1_disagree_exp / n, 6),
            "kl_from_sample_t1": round(self.kl_from_sample_t1_sum / n, 6),
            "pass_legal_frames": self.pass_legal_frames,
            "pass_rate_when_legal": (
                round(self.pass_picked_emp / self.pass_legal_frames, 6) if self.pass_legal_frames else None
            ),
            "expected_pass_rate_when_legal": (
                round(self.pass_prob_exp / self.pass_legal_frames, 6) if self.pass_legal_frames else None
            ),
            "argmax_vs_family_flip_rate": (
                round(self.family_flip_vs_greedy / self.family_split_frames, 6) if self.family_split_frames else None
            ),
            "repeat_loop_events": self.repeat_loop_events,
            "repeat_loop_rate": round(self.repeat_loop_events / n, 6),
        }


class PhaseAttributionTracker:
    """按 `main / battle / chain / mulligan` 及全局汇总追踪解码分布漂移与重复循环率"""

    def __init__(self) -> None:
        self._overall = _PhaseBucket()
        self._by_phase: dict[str, _PhaseBucket] = {tag: _PhaseBucket() for tag in PHASE_TAGS}

    def record(
        self,
        *,
        phase_tag: str,
        log_pi: Sequence[float] | np.ndarray,
        eff_probs: np.ndarray,
        picked: int,
        first_verbs: Sequence[int] | None = None,
        action_families: Sequence[tuple[int, int, int]] | None = None,
        is_repeat_loop: bool = False,
    ) -> None:
        tag = phase_tag if phase_tag in self._by_phase else "main"
        base_probs = _stable_softmax(np.asarray(log_pi, dtype=np.float64), temperature=1.0)
        self._overall.add(
            base_probs=base_probs,
            eff_probs=eff_probs,
            picked=picked,
            first_verbs=first_verbs,
            action_families=action_families,
            is_repeat_loop=is_repeat_loop,
        )
        self._by_phase[tag].add(
            base_probs=base_probs,
            eff_probs=eff_probs,
            picked=picked,
            first_verbs=first_verbs,
            action_families=action_families,
            is_repeat_loop=is_repeat_loop,
        )

    def summary(self) -> dict[str, Any]:
        """导出全局与四阶段完整归因统计字典"""
        by_phase = {tag: self._by_phase[tag].to_dict() for tag in PHASE_TAGS}
        # 额外合并 battle + chain 方便一眼观察响应窗 Pass 率变化。
        resp_legal = self._by_phase["battle"].pass_legal_frames + self._by_phase["chain"].pass_legal_frames
        resp_emp = self._by_phase["battle"].pass_picked_emp + self._by_phase["chain"].pass_picked_emp
        resp_exp = self._by_phase["battle"].pass_prob_exp + self._by_phase["chain"].pass_prob_exp
        return {
            "overall": self._overall.to_dict(),
            "by_phase": by_phase,
            "response_window_pass_rate": round(resp_emp / resp_legal, 6) if resp_legal else None,
            "response_window_expected_pass_rate": round(resp_exp / resp_legal, 6) if resp_legal else None,
            "response_window_pass_legal_frames": resp_legal,
        }


def _public_frame_fingerprint(obs: Mapping[str, Any], frame_idx: int) -> str:
    """为单帧公开盘面（全局头 + 双方玩家头 + 实体动态）生成轻量指纹，用于检测同局面重复循环"""
    h = hashlib.blake2b(digest_size=8)
    g_row = np.asarray(obs["global"][frame_idx], dtype=np.int64)
    p_rows = np.asarray(obs["global_player"][2 * frame_idx : 2 * frame_idx + 2], dtype=np.int64)
    h.update(g_row.tobytes())
    h.update(p_rows.tobytes())
    frame_meta = obs["frames"][frame_idx]
    start, length = int(frame_meta[3]), int(frame_meta[4])
    if length > 0:
        h.update(np.asarray(obs["token_header"][start : start + length], dtype=np.int64).tobytes())
    return h.hexdigest()


def attribute_strategies_on_frames(
    frames: Sequence[RecordedDecisionFrame],
    strategies: Sequence[DecodeStrategy] = DEFAULT_DECODE_STRATEGIES,
    *,
    seed: int = 20261225,
) -> dict[str, Any]:
    """在完全相同的决策帧集合上离线对照多套解码策略的逐阶段熵、分歧率与响应窗 `Pass` 率

    Args:
        frames: 录制的公开决策帧列表。
        strategies: 待对比的解码策略序列。
        seed: 确定性采样随机种子。

    Returns:
        包含逐策略逐阶段归因表及 `leaf_greedy` vs `sample_t1.0` 漂移摘要的字典。
    """
    per_strategy: dict[str, Any] = {}
    for idx, strat in enumerate(strategies):
        rng = np.random.default_rng(seed + idx * 1009)
        tracker = PhaseAttributionTracker()
        seen_state_actions: set[tuple[int, str, str, str]] = set()
        for frame in frames:
            if len(frame.log_pi) <= 1:
                continue
            picked, eff_probs = select_action_index(
                frame.log_pi,
                strat,
                rng,
                phase_tag=frame.phase_tag,
                first_verbs=frame.first_verbs or None,
                transition_feat=frame.transition_feat,
                trans_valid=frame.trans_valid,
                candidate_values=frame.candidate_values,
            )
            is_loop = False
            if frame.board_signature and frame.action_wires and picked < len(frame.action_wires):
                wire_key = frame.action_wires[picked]
                verb = frame.first_verbs[picked] if picked < len(frame.first_verbs) else -1
                if verb not in (VERB_PASS, VERB_END_TURN, VERB_MULLIGAN_SWAP):
                    sig = (frame.turn, frame.phase_tag, frame.board_signature, wire_key)
                    is_loop = sig in seen_state_actions
                    seen_state_actions.add(sig)
            tracker.record(
                phase_tag=frame.phase_tag,
                log_pi=frame.log_pi,
                eff_probs=eff_probs,
                picked=picked,
                first_verbs=frame.first_verbs or None,
                action_families=frame.action_families or None,
                is_repeat_loop=is_loop,
            )
        per_strategy[strat.name] = {
            "strategy": strat.to_dict(),
            "attribution": tracker.summary(),
        }
    return {
        "schema_version": DECODE_ABLATION_SCHEMA_VERSION,
        "num_frames": len(frames),
        "strategies": per_strategy,
    }


@torch.inference_mode()
def _choose_strategy_actions(
    pool: Any,
    model: V4Model,
    slots: Sequence[int],
    *,
    strategy: DecodeStrategy,
    rng: np.random.Generator,
    limit: int,
    beam_width: int,
    device: torch.device,
    use_bf16: bool,
    tracker: PhaseAttributionTracker | None = None,
    slot_loop_history: dict[int, set[tuple[int, str, str, str]]] | None = None,
    record_frames: list[RecordedDecisionFrame] | None = None,
    max_record_frames: int = 0,
) -> tuple[list[tuple[int, list[list[int]]]], set[int], int, int, int, float]:
    """对一组活动槽位执行单批模型推理并按 `DecodeStrategy` 选招，同时累计逐阶段归因"""
    step_actions: list[tuple[int, list[list[int]]]] = []
    errored: set[int] = set()
    forced_cnt = 0
    model_cnt = 0
    beam_cnt = 0
    if not slots:
        return step_actions, errored, forced_cnt, model_cnt, beam_cnt, 0.0

    started = time.perf_counter()
    obs_kwargs: dict[str, Any] = {}
    if not model.config.transition_dim:
        obs_kwargs["compute_transition"] = False
    if not model.config.num_syn_bits and bool(getattr(pool, "enable_synergy", False)):
        obs_kwargs["compute_synergy"] = False
    batch = pool.observe_and_legal_batch(list(slots), limit=limit, **obs_kwargs)
    for err_slot, _msg in batch["errors"]:
        errored.add(int(err_slot))
    for f_slot, f_path in zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True):
        forced_cnt += 1
        step_actions.append((int(f_slot), f_path))

    m_slots = batch["model_slots"].tolist()
    if not m_slots:
        return step_actions, errored, forced_cnt, model_cnt, beam_cnt, (time.perf_counter() - started) * 1000.0

    model_cnt += len(m_slots)
    obs = batch["observation"]
    world_batch = adapt_batch(obs, device=device, config=model.config)
    exhaustive = batch["exhaustive"].tolist()
    frame_offs = batch["frame_offsets"]
    transition = transition_inputs(model, batch)
    seqs = batch["sequences"]
    masks = batch["masks"]
    log_pi_all: np.ndarray | None = None
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        encoded = model.encode(world_batch)
        if int(frame_offs[-1]) > 0:
            lp_gpu = model.decoder.score_log_probs(encoded, seqs, frame_offs, masks, **transition)
            log_pi_all = lp_gpu.float().cpu().numpy()

    path_offs = seqs["offsets"]
    path_syms = seqs["symbols"]
    trans_feat_all = batch.get("transition_feat")
    trans_valid_all = batch.get("trans_valid")

    for i, slot in enumerate(m_slots):
        slot_id = int(slot)
        if exhaustive[i]:
            assert log_pi_all is not None
            a, b = int(frame_offs[i]), int(frame_offs[i + 1])
            lp = log_pi_all[a:b]
            verbs = extract_first_verbs(seqs, a, b)
            families = extract_action_family_keys(seqs, a, b)
            g_row = obs["global"][i]
            phase_tag = classify_frame_phase(g_row, first_verbs=verbs)
            t_valid = bool(trans_valid_all[i]) if trans_valid_all is not None and i < len(trans_valid_all) else False
            t_slice = trans_feat_all[a:b] if (t_valid and trans_feat_all is not None) else None

            picked, eff_probs = select_action_index(
                lp,
                strategy,
                rng,
                phase_tag=phase_tag,
                first_verbs=verbs,
                transition_feat=t_slice,
                trans_valid=t_valid,
            )
            p_idx = a + picked
            s0, s1 = int(path_offs[p_idx]), int(path_offs[p_idx + 1])
            chosen_wire = path_syms[s0:s1].tolist()
            step_actions.append((slot_id, chosen_wire))

            is_loop = False
            board_fp = ""
            turn_num = int(g_row[_G_TURN]) if len(g_row) > _G_TURN else 0
            if slot_loop_history is not None and len(lp) > 1:
                board_fp = _public_frame_fingerprint(obs, i)
                chosen_verb = verbs[picked] if picked < len(verbs) else -1
                if chosen_verb not in (VERB_PASS, VERB_END_TURN, VERB_MULLIGAN_SWAP):
                    wire_key = json.dumps(chosen_wire, separators=(",", ":"))
                    sig = (turn_num, phase_tag, board_fp, wire_key)
                    hist = slot_loop_history.setdefault(slot_id, set())
                    is_loop = sig in hist
                    hist.add(sig)

            if tracker is not None:
                tracker.record(
                    phase_tag=phase_tag,
                    log_pi=lp,
                    eff_probs=eff_probs,
                    picked=picked,
                    first_verbs=verbs,
                    action_families=families,
                    is_repeat_loop=is_loop,
                )

            if record_frames is not None and len(record_frames) < max_record_frames and len(lp) > 1:
                if not board_fp:
                    board_fp = _public_frame_fingerprint(obs, i)
                wires = tuple(
                    json.dumps(path_syms[int(path_offs[j]) : int(path_offs[j + 1])].tolist(), separators=(",", ":"))
                    for j in range(a, b)
                )
                record_frames.append(
                    RecordedDecisionFrame(
                        phase_tag=phase_tag,
                        log_pi=lp.copy(),
                        first_verbs=tuple(verbs),
                        action_families=tuple(families),
                        transition_feat=t_slice.copy() if t_slice is not None else None,
                        trans_valid=t_valid,
                        turn=turn_num,
                        board_signature=board_fp,
                        action_wires=wires,
                    )
                )
        else:
            beam_cnt += 1
            width = 1 if strategy.kind is DecodeStrategyKind.LEAF_GREEDY else beam_width
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                single = encoded.select(torch.tensor([i], device=device))
                candidates = beam_search(
                    model.decoder,
                    single,
                    lambda paths, s=slot_id: pool.prefix_masks([(s, p) for p in paths]),
                    width,
                )
            best_path = max(candidates, key=lambda item: item[1])[0]
            step_actions.append((slot_id, best_path))

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return step_actions, errored, forced_cnt, model_cnt, beam_cnt, elapsed_ms


@torch.inference_mode()
def evaluate_single_strategy_paired(
    pool: Any,
    model: V4Model,
    strategy: DecodeStrategy,
    *,
    opponent_mode: str = "strategy",
    opponent_model: V4Model | None = None,
    opponent_strategy: DecodeStrategy | None = None,
    num_pairs: int = 18,
    num_envs: int = 36,
    limit: int = 4096,
    beam_width: int = 4,
    max_steps: int = 1200,
    seed: int = 20261225,
    device: torch.device | None = None,
    use_bf16: bool = False,
    record_frames: list[RecordedDecisionFrame] | None = None,
    max_record_frames: int = 0,
) -> dict[str, Any]:
    """在同发牌双席交换协议下评测单个解码策略，输出胜率、95% 区间、预期 R-Elo 与四阶段归因

    Args:
        pool: 已初始化的 `Feat4EnvPool`。
        model: 候选方 `V4Model`。
        strategy: 待评测解码策略。
        opponent_mode: 对手模式，`"strategy"`（模型按 `opponent_strategy` 执白/黑）或 `"tactical"`。
        opponent_model: 对手模型（`opponent_mode == "strategy"` 且缺省时复用 `model`）。
        opponent_strategy: 对手解码策略（缺省为 `sample_t1.0`）。
        num_pairs: 同发牌换席簇数（总对局数 = `2 * num_pairs`）。
        num_envs: 并发槽位数。
        limit: 每帧合法路径枚举上限。
        beam_width: 超限时的束宽回退。
        max_steps: 单局最大步数上限。
        seed: 确定性发牌与采样种子。
        device: 推理设备（缺省使用 CPU）。
        use_bf16: 是否在 CUDA 上启用 bfloat16 autocast。
        record_frames: 可选决策帧收集列表（用于后续零开销离线全策略归因对照）。
        max_record_frames: 最多收集的非强制决策帧数。

    Returns:
        结构化单策略评测战报字典。
    """
    run_device = device if device is not None else torch.device("cpu")
    opp_model = opponent_model if opponent_model is not None else model
    opp_strat = opponent_strategy or _PRESET_MAP["sample_t1.0"]
    deck_ids = list(pool.deck_ids)
    schedule = _make_balanced_swap_schedule(len(deck_ids), num_pairs, seed)
    total_games = len(schedule)
    next_idx = 0

    cand_rng = np.random.default_rng(seed + 17)
    opp_rng = np.random.default_rng(seed + 9973)
    tracker = PhaseAttributionTracker()
    slot_loop_history: dict[int, set[tuple[int, str, str, str]]] = {}

    active_meta: dict[int, dict[str, int]] = {}
    init_games: list[tuple[int, int, int, int]] = []
    for slot in range(min(num_envs, total_games)):
        spec = schedule[next_idx]
        next_idx += 1
        init_games.append((slot, spec["d0"], spec["d1"], spec["seed"]))
        active_meta[slot] = {
            "pair": spec["pair"],
            "cand_seat": spec["cand_seat"],
            "steps": 0,
        }
        slot_loop_history[slot] = set()
    pool.reset_slots(init_games)

    wins = 0
    losses = 0
    draws = 0
    cap_games = 0
    error_games = 0
    seat_wins = [0, 0]
    seat_games = [0, 0]
    cluster_scores: dict[int, list[float]] = defaultdict(list)

    forced_decisions = 0
    model_decisions = 0
    beam_fallbacks = 0
    cand_infer_ms_total = 0.0
    wall_start = time.perf_counter()

    while active_meta:
        info = pool.active_actors()
        live_slots = info["slot_ids"].tolist()
        live_actors = info["actors"].tolist()
        cand_slots: list[int] = []
        opp_slots: list[int] = []
        for slot, actor in zip(live_slots, live_actors, strict=True):
            meta = active_meta.get(int(slot))
            if meta is None:
                continue
            if int(actor) == meta["cand_seat"]:
                cand_slots.append(int(slot))
            else:
                opp_slots.append(int(slot))

        step_actions: list[tuple[int, list[list[int]]]] = []
        errored_slots: set[int] = set()

        if cand_slots:
            acts, errs, f_c, m_c, b_c, ms_c = _choose_strategy_actions(
                pool,
                model,
                cand_slots,
                strategy=strategy,
                rng=cand_rng,
                limit=limit,
                beam_width=beam_width,
                device=run_device,
                use_bf16=use_bf16,
                tracker=tracker,
                slot_loop_history=slot_loop_history,
                record_frames=record_frames,
                max_record_frames=max_record_frames,
            )
            step_actions.extend(acts)
            errored_slots.update(errs)
            forced_decisions += f_c
            model_decisions += m_c
            beam_fallbacks += b_c
            cand_infer_ms_total += ms_c

        if opp_slots:
            if opponent_mode == "tactical":
                try:
                    tac = pool.tactical_actions(0.0, 0.0, False)
                    opp_set = set(opp_slots)
                    for s_id, wire in tac:
                        if int(s_id) in opp_set:
                            step_actions.append((int(s_id), wire))
                except ValueError:
                    for slot in opp_slots:
                        try:
                            step_actions.extend(
                                pool.tactical_actions_for_slots([slot], temperature=0.0, epsilon=0.0, legacy=False)
                            )
                        except ValueError:
                            errored_slots.add(int(slot))
            else:
                acts, errs, _f_o, _m_o, _b_o, _ms_o = _choose_strategy_actions(
                    pool,
                    opp_model,
                    opp_slots,
                    strategy=opp_strat,
                    rng=opp_rng,
                    limit=limit,
                    beam_width=beam_width,
                    device=run_device,
                    use_bf16=use_bf16,
                )
                step_actions.extend(acts)
                errored_slots.update(errs)

        step_winners: dict[int, int] = {}
        if step_actions:
            winners_res, errors_res = pool.step_resilient(step_actions)
            for (s_id, _wire), winner, err in zip(step_actions, winners_res, errors_res, strict=True):
                slot_id = int(s_id)
                if slot_id in active_meta:
                    active_meta[slot_id]["steps"] += 1
                if err is not None:
                    errored_slots.add(slot_id)
                elif winner is not None:
                    step_winners[slot_id] = int(winner)

        after = pool.active_actors()
        winners_arr = after["winners"].tolist()
        to_reset: list[tuple[int, int, int, int]] = []
        finished_slots: list[int] = []
        for slot_id, meta in list(active_meta.items()):
            fallback_w = int(winners_arr[slot_id]) if slot_id < len(winners_arr) else -1
            w = step_winners.get(slot_id, fallback_w)
            if slot_id in errored_slots:
                error_games += 1
                finished_slots.append(slot_id)
            elif w >= 0:
                c_seat = meta["cand_seat"]
                seat_games[c_seat] += 1
                if w == c_seat:
                    wins += 1
                    seat_wins[c_seat] += 1
                    cluster_scores[meta["pair"]].append(1.0)
                else:
                    losses += 1
                    cluster_scores[meta["pair"]].append(0.0)
                finished_slots.append(slot_id)
            elif meta["steps"] >= max_steps:
                draws += 1
                cap_games += 1
                cluster_scores[meta["pair"]].append(0.5)
                finished_slots.append(slot_id)

        for slot_id in finished_slots:
            active_meta.pop(slot_id, None)
            slot_loop_history.pop(slot_id, None)
            if next_idx < total_games:
                spec = schedule[next_idx]
                next_idx += 1
                to_reset.append((slot_id, spec["d0"], spec["d1"], spec["seed"]))
                active_meta[slot_id] = {
                    "pair": spec["pair"],
                    "cand_seat": spec["cand_seat"],
                    "steps": 0,
                }
                slot_loop_history[slot_id] = set()
        if to_reset:
            pool.reset_slots(to_reset)

    finished_total = wins + losses + draws
    score_sum = wins + 0.5 * draws
    winrate = (score_sum / finished_total) if finished_total > 0 else 0.0
    ci_lo, ci_hi = wilson_ci_95(score_sum, finished_total)
    cluster_means = [float(np.mean(vals)) for vals in cluster_scores.values() if vals]
    boot_ci = _bootstrap_cluster_ci95(cluster_means, reps=2000, seed=seed + 31)
    elo_vs_opp = winrate_to_elo_delta(winrate) if finished_total > 0 else 0.0
    wall_sec = time.perf_counter() - wall_start
    avg_step_ms = (cand_infer_ms_total / model_decisions) if model_decisions > 0 else 0.0

    return {
        "strategy": strategy.to_dict(),
        "opponent": "tactical" if opponent_mode == "tactical" else opp_strat.name,
        "games_scheduled": total_games,
        "games_finished": finished_total,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "cap_games": cap_games,
        "error_games": error_games,
        "winrate": round(winrate, 6),
        "wilson_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "cluster_bootstrap_ci95": boot_ci,
        "expected_relo_delta_vs_opponent": round(elo_vs_opp, 2),
        "seat0_winrate": round(seat_wins[0] / seat_games[0], 6) if seat_games[0] else None,
        "seat1_winrate": round(seat_wins[1] / seat_games[1], 6) if seat_games[1] else None,
        "forced_decisions": forced_decisions,
        "model_decisions": model_decisions,
        "beam_fallbacks": beam_fallbacks,
        "avg_model_decision_ms": round(avg_step_ms, 4),
        "wall_seconds": round(wall_sec, 3),
        "attribution": tracker.summary(),
    }


def evaluate_decode_strategies(
    pool: Any,
    model: V4Model,
    strategies: Sequence[DecodeStrategy] = DEFAULT_DECODE_STRATEGIES,
    *,
    opponent_mode: str = "strategy",
    opponent_model: V4Model | None = None,
    opponent_strategy: DecodeStrategy | None = None,
    num_pairs: int = 18,
    num_envs: int = 36,
    limit: int = 4096,
    beam_width: int = 4,
    max_steps: int = 1200,
    seed: int = 20261225,
    device: torch.device | None = None,
    use_bf16: bool = False,
    collect_shared_frames: int = 256,
) -> dict[str, Any]:
    """批量运行全部候选解码策略对照，并输出相对 `leaf_greedy` 与 `sample_t1.0` 的预期 R-Elo 与归因报告"""
    run_device = device if device is not None else torch.device("cpu")
    shared_frames: list[RecordedDecisionFrame] = []
    results: list[dict[str, Any]] = []

    for idx, strat in enumerate(strategies):
        # 优先在首个策略运行期间顺便录制公开决策帧，供同帧离线跨策略归因使用。
        rec_buf = shared_frames if (idx == 0 and collect_shared_frames > 0) else None
        res = evaluate_single_strategy_paired(
            pool,
            model,
            strat,
            opponent_mode=opponent_mode,
            opponent_model=opponent_model,
            opponent_strategy=opponent_strategy,
            num_pairs=num_pairs,
            num_envs=num_envs,
            limit=limit,
            beam_width=beam_width,
            max_steps=max_steps,
            seed=seed,
            device=run_device,
            use_bf16=use_bf16,
            record_frames=rec_buf,
            max_record_frames=collect_shared_frames,
        )
        results.append(res)

    by_name = {row["strategy"]["name"]: row for row in results}
    greedy_row = by_name.get("leaf_greedy")
    sample_row = by_name.get("sample_t1.0")
    greedy_wr = float(greedy_row["winrate"]) if greedy_row else None
    sample_wr = float(sample_row["winrate"]) if sample_row else None
    greedy_elo = float(greedy_row["expected_relo_delta_vs_opponent"]) if greedy_row else None
    sample_elo = float(sample_row["expected_relo_delta_vs_opponent"]) if sample_row else None

    for row in results:
        wr = float(row["winrate"])
        elo = float(row["expected_relo_delta_vs_opponent"])
        row["delta_pp_vs_leaf_greedy"] = round((wr - greedy_wr) * 100.0, 2) if greedy_wr is not None else None
        row["delta_pp_vs_sample_t1"] = round((wr - sample_wr) * 100.0, 2) if sample_wr is not None else None
        row["expected_relo_vs_leaf_greedy"] = round(elo - greedy_elo, 2) if greedy_elo is not None else None
        row["expected_relo_vs_sample_t1"] = round(elo - sample_elo, 2) if sample_elo is not None else None

    shared_offline = (
        attribute_strategies_on_frames(shared_frames, strategies, seed=seed + 77) if shared_frames else None
    )

    best_row = max(results, key=lambda r: (r["winrate"], -r["avg_model_decision_ms"])) if results else None
    diagnostics = _summarize_root_cause_findings(results, shared_offline)

    report: dict[str, Any] = {
        "schema_version": DECODE_ABLATION_SCHEMA_VERSION,
        "opponent": "tactical"
        if opponent_mode == "tactical"
        else (opponent_strategy or _PRESET_MAP["sample_t1.0"]).name,
        "num_pairs_per_strategy": num_pairs,
        "games_per_strategy": 2 * num_pairs,
        "seed": seed,
        "device": str(run_device),
        "best_strategy": best_row["strategy"]["name"] if best_row else None,
        "results": results,
        "shared_frame_offline_attribution": shared_offline,
        "diagnostic_findings_zh": diagnostics,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report


def _summarize_root_cause_findings(
    results: Sequence[dict[str, Any]],
    shared_offline: Mapping[str, Any] | None,
) -> list[str]:
    """根据逐阶段熵、分歧率、响应窗 Pass 率与循环率自动提炼中文根因诊断要点"""
    findings: list[str] = []
    by_name = {r["strategy"]["name"]: r for r in results}
    g = by_name.get("leaf_greedy")
    s = by_name.get("sample_t1.0")
    if g and s:
        gap_pp = (float(g["winrate"]) - float(s["winrate"])) * 100.0
        elo_gap = float(g["expected_relo_delta_vs_opponent"]) - float(s["expected_relo_delta_vs_opponent"])
        findings.append(f"leaf_greedy 相对 sample_t1.0 胜率差 {gap_pp:+.2f} pp（预期 R-Elo 差 {elo_gap:+.1f}）。")
        g_loop = float(g["attribution"]["overall"]["repeat_loop_rate"])
        s_loop = float(s["attribution"]["overall"]["repeat_loop_rate"])
        if g_loop > s_loop + 0.005:
            findings.append(
                f"确定性贪心循环率偏高：leaf_greedy={g_loop * 100.0:.2f}% vs sample_t1.0={s_loop * 100.0:.2f}%。"
            )
        g_pass = g["attribution"].get("response_window_pass_rate")
        s_pass = s["attribution"].get("response_window_pass_rate")
        if isinstance(g_pass, (int, float)) and isinstance(s_pass, (int, float)):
            findings.append(
                f"交锋/连锁响应窗 Pass 率：leaf_greedy={g_pass * 100.0:.1f}% vs sample_t1.0={s_pass * 100.0:.1f}%。"
            )

    if shared_offline and shared_offline.get("strategies"):
        sample_off = shared_offline["strategies"].get("sample_t1.0", {}).get("attribution", {})
        by_phase = sample_off.get("by_phase", {})
        phase_parts: list[str] = []
        for tag in PHASE_TAGS:
            p_stat = by_phase.get(tag, {})
            if p_stat.get("frames", 0) > 0:
                dis = float(p_stat["expected_greedy_disagreement_rate"]) * 100.0
                ent = float(p_stat["mean_entropy"])
                flip = p_stat.get("argmax_vs_family_flip_rate")
                flip_txt = f"/族分裂反转 {flip * 100.0:.1f}%" if isinstance(flip, (int, float)) else ""
                phase_parts.append(f"{tag}(H={ent:.2f}, 偏离贪心 {dis:.1f}%{flip_txt})")
        if phase_parts:
            findings.append("同帧离线四阶段漂移画像：" + "；".join(phase_parts) + "。")

    best = max(results, key=lambda r: r["winrate"]) if results else None
    if best and g and best["strategy"]["name"] != "leaf_greedy":
        gain = (float(best["winrate"]) - float(g["winrate"])) * 100.0
        findings.append(
            f"零搜索开销最优解码策略为 `{best['strategy']['name']}`，"
            f"相对 `leaf_greedy` 变动 {gain:+.2f} pp，单步推理均值 {best['avg_model_decision_ms']:.2f} ms。"
        )
    return findings


def render_decode_ablation_markdown(report: Mapping[str, Any]) -> str:
    """将完整解码温控与归因战报渲染为可直接粘贴至 Obsidian 的中文 Markdown 表格"""
    lines = [
        "## 纯策略解码温控与公开价值平局微调诊断报告",
        "",
        f"- **对手基准**：`{report.get('opponent')}`｜**每策略局数**：`{report.get('games_per_strategy')}` "
        f"（`{report.get('num_pairs_per_strategy')}` 组同发牌换席）｜**设备**：`{report.get('device')}`",
        f"- **当前最优解码策略**：`{report.get('best_strategy')}`",
        "",
        "### 1. 解码策略总榜（零额外搜索开销）",
        "",
        "| 策略 | 胜率 | 95% Wilson CI | Δ vs Greedy | Δ vs T=1.0 | 预期 ΔR-Elo | "
        "偏离贪心率 | 响应窗 Pass 率 | 循环率 | 单步 (ms) |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.get("results", []):
        name = row["strategy"]["name"]
        wr = float(row["winrate"]) * 100.0
        ci = row["wilson_ci95"]
        dg = row.get("delta_pp_vs_leaf_greedy")
        ds = row.get("delta_pp_vs_sample_t1")
        elo = float(row["expected_relo_delta_vs_opponent"])
        att = row["attribution"]
        ov = att["overall"]
        dis = float(ov["greedy_disagreement_rate"]) * 100.0
        p_resp = att.get("response_window_pass_rate")
        p_resp_txt = f"{float(p_resp) * 100.0:.1f}%" if isinstance(p_resp, (int, float)) else "-"
        loop_pct = float(ov["repeat_loop_rate"]) * 100.0
        ms = float(row["avg_model_decision_ms"])
        dg_txt = f"{dg:+.2f} pp" if isinstance(dg, (int, float)) else "-"
        ds_txt = f"{ds:+.2f} pp" if isinstance(ds, (int, float)) else "-"
        lines.append(
            f"| `{name}` | `{wr:.2f}%` | `[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]` | "
            f"`{dg_txt}` | `{ds_txt}` | `{elo:+.1f}` | `{dis:.1f}%` | `{p_resp_txt}` | `{loop_pct:.2f}%` | `{ms:.2f}` |"
        )

    lines.extend(
        [
            "",
            "### 2. 四阶段逐帧熵与动作分布漂移归因（`main / battle / chain / mulligan`）",
            "",
            "| 策略 | 阶段 | 帧数 | 均值熵 H | Top-1 | Top1-Top2 差 | 偏离贪心率 | 族分裂反转率 | 合法 Pass 率 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report.get("results", []):
        name = row["strategy"]["name"]
        by_phase = row["attribution"]["by_phase"]
        for tag in PHASE_TAGS:
            st = by_phase[tag]
            if st["frames"] == 0:
                continue
            flip = st.get("argmax_vs_family_flip_rate")
            flip_txt = f"{float(flip) * 100.0:.1f}%" if isinstance(flip, (int, float)) else "-"
            pr = st.get("pass_rate_when_legal")
            pr_txt = f"{float(pr) * 100.0:.1f}%" if isinstance(pr, (int, float)) else "-"
            lines.append(
                f"| `{name}` | `{tag}` | {st['frames']} | {st['mean_entropy']:.3f} | "
                f"{st['mean_top1_prob'] * 100.0:.1f}% | {st['mean_top1_top2_margin'] * 100.0:.1f}% | "
                f"{st['greedy_disagreement_rate'] * 100.0:.1f}% | {flip_txt} | {pr_txt} |"
            )

    findings = report.get("diagnostic_findings_zh", [])
    if findings:
        lines.extend(["", "### 3. 自动归因要点", ""])
        for item in findings:
            lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def _create_pool(pack_path: Path, decks_dir: Path, num_envs: int, rules: Feat4Rules, *, enable_transition: bool) -> Any:
    ext = bridge(training=False)
    return ext.Feat4EnvPool(
        str(pack_path),
        str(decks_dir),
        int(num_envs),
        known_to_viewer=True,
        enable_privileged=False,
        enable_transition=bool(enable_transition),
        payment_version=rules.payment_version,
        suppress_basic_runes=rules.suppress_basic_runes,
        fold_equivalent_runes=rules.fold_equivalent_runes,
    )


def run_smoke_ablation(
    *,
    lock_path: Path = CONFIG_DIR / "evaluation_lock.json",
    strategies: Sequence[DecodeStrategy] = DEFAULT_DECODE_STRATEGIES,
    num_pairs: int = 2,
    seed: int = 20261225,
) -> dict[str, Any]:
    """纯 CPU 快速自检：使用真实 `Feat4EnvPool` + 轻量 `V4Model` 完整跑通全部策略与四阶段归因"""
    torch.manual_seed(seed)
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    pack_path = locked_asset_path(lock, "main_pack")
    pool = _create_pool(pack_path, TOURNAMENT_DECKS_DIR, max(2, 2 * num_pairs), ENDGAME_RULES, enable_transition=True)
    num_cards = max(len(pool.card_ids) + 4, 1024)
    tiny_cfg = V4ModelConfig(
        d_model=32,
        nhead=4,
        d_ff=64,
        encoder_layers=1,
        decoder_layers=1,
        transition_dim=28,
        value_head_residual_dim=32,
    )
    model = V4Model(tiny_cfg, torch.randn((num_cards, 8))).eval()
    model.requires_grad_(False)
    report = evaluate_decode_strategies(
        pool,
        model,
        strategies,
        opponent_mode="tactical",
        num_pairs=num_pairs,
        num_envs=max(2, 2 * num_pairs),
        max_steps=160,
        seed=seed,
        device=torch.device("cpu"),
        use_bf16=False,
        collect_shared_frames=96,
    )
    report["mode"] = "smoke_cpu_tiny_v4"
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析纯策略解码温控与归因诊断 CLI 参数"""
    parser = argparse.ArgumentParser(description="Riftbound 纯策略解码温控、响应窗保守门控与平局微调诊断工具")
    parser.add_argument("--smoke", action="store_true", help="纯 CPU 快速闭环自检（绝不触碰 GPU）")
    parser.add_argument("--lock", type=Path, default=CONFIG_DIR / "evaluation_lock.json", help="冻结资产锁路径")
    parser.add_argument("--weights", type=Path, help="待测 V4 推理权重 .inference.safetensors")
    parser.add_argument("--opponent-weights", type=Path, help="可选对手 V4 推理权重（缺省与候选同模型）")
    parser.add_argument(
        "--opponent-mode",
        choices=("strategy", "tactical"),
        default="strategy",
        help="对手类型：strategy（按 --opponent-strategy 解码）或 tactical（规则教师）",
    )
    parser.add_argument("--opponent-strategy", type=str, default="sample_t1.0", help="对手解码策略预设名")
    parser.add_argument(
        "--strategies",
        type=str,
        default=",".join(s.name for s in DEFAULT_DECODE_STRATEGIES),
        help="逗号分隔的待评测解码策略预设名",
    )
    parser.add_argument("--decks-dir", type=Path, default=TOURNAMENT_DECKS_DIR, help="构筑目录")
    parser.add_argument("--num-pairs", type=int, default=18, help="每策略同发牌换席簇数（对局数=2×num_pairs）")
    parser.add_argument("--num-envs", type=int, default=36, help="并发环境池槽数")
    parser.add_argument("--max-steps", type=int, default=1200, help="单局最大决策步数")
    parser.add_argument("--seed", type=int, default=20261225, help="确定性发牌与采样随机种子")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu", help="推理设备（默认 cpu）")
    parser.add_argument("--out-json", type=Path, help="可选结构化 JSON 战报落盘路径")
    parser.add_argument("--out-md", type=Path, help="可选 Obsidian Markdown 报告落盘路径")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口：执行 `--smoke` 纯 CPU 自检或真实权重多策略解码对照"""
    args = parse_args(argv)
    strategies = resolve_strategy_presets([args.strategies])

    if args.smoke:
        report = run_smoke_ablation(
            lock_path=args.lock,
            strategies=strategies,
            num_pairs=min(max(1, int(args.num_pairs)), 2),
            seed=int(args.seed),
        )
    else:
        if args.weights is None:
            raise ValueError("non-smoke mode requires --weights <path-to-.inference.safetensors>")
        device_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        device = torch.device(device_str)
        use_bf16 = device.type == "cuda"
        lock = json.loads(args.lock.read_text(encoding="utf-8"))
        pack_path = locked_asset_path(lock, "main_pack")
        emb_path = locked_asset_path(lock, "embeddings")
        emb_meta = locked_asset_path(lock, "embeddings_meta")

        pool = _create_pool(pack_path, args.decks_dir, args.num_envs, ENDGAME_RULES, enable_transition=True)
        table = load_aligned_card_features(
            list(pool.card_ids),
            emb_path,
            emb_meta,
            struct_features=pool.card_struct_features(),
        )
        model = build_v4_model_from_safetensors(
            args.weights,
            table,
            card_ids=list(pool.card_ids),
            card_ids_sha256=table.card_ids_sha256,
            device=device,
        )
        model.eval()
        opp_model = model
        if args.opponent_weights is not None:
            opp_model = build_v4_model_from_safetensors(
                args.opponent_weights,
                table,
                card_ids=list(pool.card_ids),
                card_ids_sha256=table.card_ids_sha256,
                device=device,
            )
            opp_model.eval()
        opp_strat = resolve_strategy_presets([args.opponent_strategy])[0]
        report = evaluate_decode_strategies(
            pool,
            model,
            strategies,
            opponent_mode=args.opponent_mode,
            opponent_model=opp_model,
            opponent_strategy=opp_strat,
            num_pairs=int(args.num_pairs),
            num_envs=int(args.num_envs),
            max_steps=int(args.max_steps),
            seed=int(args.seed),
            device=device,
            use_bf16=use_bf16,
        )
        report["mode"] = "full_checkpoint"
        report["weights_path"] = str(args.weights)

    md_text = render_decode_ablation_markdown(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
