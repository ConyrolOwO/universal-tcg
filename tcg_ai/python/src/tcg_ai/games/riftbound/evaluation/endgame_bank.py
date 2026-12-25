"""8 类错题残局库管理器、去偏均衡课程、AI Coach 导入适配与实局错题挖掘管线

本模块承接 `error_miner.py` 的四重统计弃权判定与 8 类战略错题分类结果，构建面向
在线 RL 残局重置训练与独立留出集复测的标准错题残局库，提供：
1. 确定性复现规范数据结构 `EndgameBankRecord` 与 JSONL 导出/加载/重放核验；
2. `EndgameBankCurriculum`：四重去重限流、8 大错题类别温度去偏重采样（防止高频
   「战场过度投入」淹没「错过斩杀」「组合技顺序错误」等稀缺关键题）、静态创新倍率与
   动态遗憾课程融合，以及严格的 `series` 级 85/15 零泄漏隔离校验；
3. AI Coach 单局导出错题帧适配器（支持单条记录、JSONL 及工作台整局导出自动合并入库）；
4. 本机轻量 `u13723` vs `M1*`（或战术基线）`pv2` 规则实局错题挖掘与配对多世界验证管线。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np

from tcg_ai.games.riftbound.evaluation.error_miner import (
    VERB_ATTACK,
    VERB_MOVE,
    VERB_PASS,
    VERB_RESOURCE_RECYCLE,
    AbstentionConfig,
    AbstentionVerdict,
    BlunderCategory,
    BlunderClassification,
    BlunderSeverity,
    DecisionFeatureSnapshot,
    PairedWorldComparison,
    RegretCurriculumTracker,
    classify_strategic_blunder,
    evaluate_abstention,
    evaluate_human_innovation_slice,
    split_series_train_holdout,
)

# 8 大战略错题聚合桶定义（将 ①a 直接斩杀与 ①b 组合斩杀统一归入 MISSED_LETHAL 宏观桶用于均衡重采样）。
EIGHT_CATEGORY_BUCKETS: tuple[str, ...] = (
    "MISSED_LETHAL",
    "UNDEFENDED_OPP_LETHAL",
    "BATTLEFIELD_OVERCOMMIT",
    "BAD_RETREAT_OR_CONCEDE",
    "MANA_OR_COUNTER_MISPLAY",
    "COMBO_ORDER_ERROR",
    "MULLIGAN_ERROR",
    "CROSS_TURN_RESOURCE_ERROR",
)

_CATEGORY_TO_MACRO: dict[str, str] = {
    BlunderCategory.MISSED_LETHAL_DIRECT.value: "MISSED_LETHAL",
    BlunderCategory.MISSED_LETHAL_COMBO.value: "MISSED_LETHAL",
    "MISSED_LETHAL": "MISSED_LETHAL",
    BlunderCategory.UNDEFENDED_OPP_LETHAL.value: "UNDEFENDED_OPP_LETHAL",
    BlunderCategory.BATTLEFIELD_OVERCOMMIT.value: "BATTLEFIELD_OVERCOMMIT",
    BlunderCategory.BAD_RETREAT_OR_CONCEDE.value: "BAD_RETREAT_OR_CONCEDE",
    BlunderCategory.MANA_OR_COUNTER_MISPLAY.value: "MANA_OR_COUNTER_MISPLAY",
    BlunderCategory.COMBO_ORDER_ERROR.value: "COMBO_ORDER_ERROR",
    BlunderCategory.MULLIGAN_ERROR.value: "MULLIGAN_ERROR",
    BlunderCategory.CROSS_TURN_RESOURCE_ERROR.value: "CROSS_TURN_RESOURCE_ERROR",
}

# AI Coach 或外部脚本常见别名到标准 BlunderCategory 的规范化映射。
_CATEGORY_ALIASES: dict[str, str] = {
    "missed_lethal": BlunderCategory.MISSED_LETHAL_DIRECT.value,
    "missed_lethal_direct": BlunderCategory.MISSED_LETHAL_DIRECT.value,
    "missed_lethal_combo": BlunderCategory.MISSED_LETHAL_COMBO.value,
    "undefended_opp_lethal": BlunderCategory.UNDEFENDED_OPP_LETHAL.value,
    "missed_defense": BlunderCategory.UNDEFENDED_OPP_LETHAL.value,
    "battlefield_overcommit": BlunderCategory.BATTLEFIELD_OVERCOMMIT.value,
    "overcommit": BlunderCategory.BATTLEFIELD_OVERCOMMIT.value,
    "bad_retreat_or_concede": BlunderCategory.BAD_RETREAT_OR_CONCEDE.value,
    "bad_retreat": BlunderCategory.BAD_RETREAT_OR_CONCEDE.value,
    "mana_or_counter_misplay": BlunderCategory.MANA_OR_COUNTER_MISPLAY.value,
    "mana_misplay": BlunderCategory.MANA_OR_COUNTER_MISPLAY.value,
    "counter_misplay": BlunderCategory.MANA_OR_COUNTER_MISPLAY.value,
    "combo_order_error": BlunderCategory.COMBO_ORDER_ERROR.value,
    "sequencing_error": BlunderCategory.COMBO_ORDER_ERROR.value,
    "mulligan_error": BlunderCategory.MULLIGAN_ERROR.value,
    "cross_turn_resource_error": BlunderCategory.CROSS_TURN_RESOURCE_ERROR.value,
    "resource_planning_error": BlunderCategory.CROSS_TURN_RESOURCE_ERROR.value,
}

# AI Coach verdict 简写到标准 AbstentionVerdict 的规范化映射。
_COACH_VERDICT_MAP: dict[str, tuple[str, bool]] = {
    "clear_best": (AbstentionVerdict.CONFIDENT_BETTER.value, False),
    "confident_better": (AbstentionVerdict.CONFIDENT_BETTER.value, False),
    "slight_edge": (AbstentionVerdict.SLIGHT_EDGE.value, False),
    "uncertain_abstain": (AbstentionVerdict.ABSTAIN_CLOSE_MARGIN.value, True),
    "abstain_close_margin": (AbstentionVerdict.ABSTAIN_CLOSE_MARGIN.value, True),
    "abstain_hidden_sensitive": (AbstentionVerdict.ABSTAIN_HIDDEN_SENSITIVE.value, True),
    "abstain_policy_dependent": (AbstentionVerdict.ABSTAIN_POLICY_DEPENDENT.value, True),
    "abstain_ood_deck": (AbstentionVerdict.ABSTAIN_OOD_DECK.value, True),
}

BANK_SCHEMA_VERSION = "riftbound-endgame-bank/v1"


class SeriesLeakageError(ValueError):
    """训练集与独立留出集出现 `series_id` 或局面指纹跨集泄漏时抛出的异常"""


class DifficultyBucket(StrEnum):
    """错题残局三档难度分桶"""

    EASY = "easy"
    """明显单步大漏招或直接明牌斩杀，暗手敏感度极低"""

    MEDIUM = "medium"
    """常规中残局策略失误，具有中等决策张力"""

    HARD = "hard"
    """高张力关键窗、组合技次序、反制留费或含显著暗手博弈的复杂难题"""


def macro_blunder_category(category: str | BlunderCategory | None) -> str | None:
    """将细粒度错题标签归并为 8 大战略错题标准桶名称

    Args:
        category: 细粒度错题枚举或字符串。

    Returns:
        8 大类之一的标准桶名；无类别或不可识别时返回 `None`。
    """
    if category is None:
        return None
    raw = category.value if isinstance(category, BlunderCategory) else str(category).strip()
    if not raw:
        return None
    if raw in _CATEGORY_TO_MACRO:
        return _CATEGORY_TO_MACRO[raw]
    norm = _CATEGORY_ALIASES.get(raw.lower())
    return _CATEGORY_TO_MACRO.get(norm) if norm is not None else None


def normalize_category_name(category: str | BlunderCategory | None) -> str | None:
    """将多种别名或大小写归一化为标准 `BlunderCategory` 枚举值字符串

    Args:
        category: 原始错题类别。

    Returns:
        标准 `BlunderCategory.value`；无类别时返回 `None`。

    Raises:
        ValueError: 传入了非空但无法识别的错题类别字符串。
    """
    if category is None:
        return None
    if isinstance(category, BlunderCategory):
        return category.value
    raw = str(category).strip()
    if not raw or raw.lower() in ("none", "null"):
        return None
    if raw in {c.value for c in BlunderCategory}:
        return raw
    mapped = _CATEGORY_ALIASES.get(raw.lower())
    if mapped is None:
        raise ValueError(f"无法识别的错题类别: {category!r}")
    return mapped


def assign_difficulty_bucket(
    *,
    category: str | BlunderCategory | None,
    wp_gap: float,
    flip_rate: float = 0.0,
    phase_tag: str = "main",
    v_pub: float | None = None,
) -> DifficultyBucket:
    """根据错题类型、胜率损失、暗手反转率与窗口复杂度判定三档难度桶

    Args:
        category: 战略错题分类。
        wp_gap: 候选最优动作相对实际动作的配对胜率差。
        flip_rate: 跨暗手世界最优动作反转率。
        phase_tag: 当前决策窗口标签。
        v_pub: 可选当前公开价值头胜率估计。

    Returns:
        `DifficultyBucket.EASY` / `MEDIUM` / `HARD`。
    """
    cat = normalize_category_name(category) if category is not None else None
    gap = max(0.0, float(wp_gap))
    flip = max(0.0, float(flip_rate))
    phase = phase_tag.strip().lower()

    # 明显的单步直斩 / 明牌必防漏招且几乎无暗手波动 → EASY。
    if flip < 0.05 and (
        (
            cat in (BlunderCategory.MISSED_LETHAL_DIRECT.value, BlunderCategory.UNDEFENDED_OPP_LETHAL.value)
            and gap >= 0.22
        )
        or (gap >= 0.30 and phase == "main")
    ):
        return DifficultyBucket.EASY

    # 高暗手反转率、响应/交锋/触发窗、组合技/留费/跨回合规划，或焦灼均势的细腻胜率差 → HARD。
    close_tension = v_pub is not None and abs(float(v_pub) - 0.5) <= 0.20 and 0.12 <= gap < 0.22
    complex_cat = cat in (
        BlunderCategory.COMBO_ORDER_ERROR.value,
        BlunderCategory.MANA_OR_COUNTER_MISPLAY.value,
        BlunderCategory.CROSS_TURN_RESOURCE_ERROR.value,
        BlunderCategory.MISSED_LETHAL_COMBO.value,
    )
    if flip >= 0.15 or phase in ("chain", "battle", "trigger", "choice") or complex_cat or close_tension:
        return DifficultyBucket.HARD

    return DifficultyBucket.MEDIUM


def _turn_bucket(turn: int) -> str:
    if turn <= 0:
        return "t0_mulligan"
    if turn <= 4:
        return "t1_4"
    if turn <= 7:
        return "t5_7"
    return "t8_plus"


def _is_wire_row(row: Any) -> bool:
    return isinstance(row, (list, tuple)) and len(row) == 4 and all(isinstance(x, (int, np.integer)) for x in row)


def _normalize_wire_path(path: Any) -> list[list[int]]:
    if not path:
        return []
    if isinstance(path, Mapping):
        # 兼容工作台 UI JSON 动作格式（{kind, payload}），非 feat4 wire 路径时返回空列表并在 extra 保留原动作。
        return []
    out: list[list[int]] = []
    for row in path:
        if _is_wire_row(row):
            out.append([int(row[0]), int(row[1]), int(row[2]), int(row[3])])
        else:
            raise ValueError(f"非法 feat4 wire 符号行: {row!r}")
    return out


def _normalize_action_prefix(prefix: Any) -> list[list[list[int]]]:
    if not prefix:
        return []
    if isinstance(prefix, list) and prefix and isinstance(prefix[0], Mapping):
        # 兼容工作台 riftbound.mistake_bank.v1 的 UI JSON action_prefix 列表。
        return []
    return [_normalize_wire_path(step_wire) for step_wire in prefix]


def _default_record_id(
    game_id: str,
    turn: int,
    step: int,
    actor: int,
    fingerprint: str,
) -> str:
    raw = f"{game_id}:{turn}:{step}:{actor}:{fingerprint}".encode()
    digest = hashlib.sha256(raw).hexdigest()[:12]
    return f"eb_{game_id}_t{turn}_s{step}_{digest}"


@dataclass(frozen=True)
class EndgameBankRecord:
    """可确定性复现的标准化错题残局记录（同时承载训练残局与弃权审计元信息）

    Attributes:
        record_id: 残局记录全局唯一编号。
        pack_sha256: 对应规则包 SHA-256，确保跨包不误重放。
        deck0: 先手/席位 0 卡组 ID。
        deck1: 后手/席位 1 卡组 ID。
        seed: 对局确定性随机种子（配合 `action_prefix` 可从 Turn 0 逐位重放）。
        turn: 当前决策回合数（起手调度为 0）。
        step: 对局内决策步序号。
        actor: 当前行动席位（0 或 1）。
        phase_tag: 决策窗口标签。
        action_prefix: 从 Turn 0 起到达当前决策点的规范 feat4 动作线协议序列。
        mistake_category: 8 类战略错题标签；弃权或未达错题门槛时为 `None`。
        severity: 三级严重度（`none` / `inaccuracy` / `mistake` / `blunder`）。
        best_action_path: 更优动作的规范 feat4 动作路径。
        played_action_path: 实际执行动作的规范 feat4 动作路径。
        wp_gap: 配对世界胜率差均值 `E[Q(a*) - Q(a_played)]`。
        wp_best: 更优动作配对续演胜率均值。
        wp_played: 实际动作配对续演胜率均值。
        abstained: 是否触发四重统计弃权。
        abstention_verdict: 六档统计裁决标签。
        difficulty_bucket: 三档难度桶（`easy` / `medium` / `hard`）。
        game_id: 所属单局唯一标识。
        series_id: 所属系列赛标识（85/15 零泄漏隔离切分键）。
        split: 确定性数据集归属（`train` / `holdout`）。
        public_board_fingerprint: 公开盘面规范 SHA-256 指纹。
        legend_pair: 双方传奇标识对（分桶限流键）。
        source: 样本来源（`selfplay` / `human` / `ai_coach`）。
        first_seat: 可选固定先手席位（与 `Feat4EnvPool.reset_slots(..., first_seat=...)` 对齐）。
        ci95_low: 配对簇 Bootstrap 95% 置信下界。
        ci95_high: 配对簇 Bootstrap 95% 置信上界。
        flip_rate: 跨暗手世界最优动作反转率。
        iqr_diff: 配对差值四分位距。
        v_pub: 可选当前公开价值头胜率估计。
        pool_weight: 样本先验采样权重（人类创新盲区可为 3.0）。
        is_human_innovation: 是否属于反确认偏误人类创新盲区切片。
        eligible_for_rl_reset: 是否适合进入在线 RL 残局重置槽（起手调度为 `False`）。
        played_action_desc: 可读实际动作描述。
        best_action_desc: 可读更优动作描述。
        reason_zh: 统计裁决或错题归因中文说明。
        snapshot_b64: 可选 `TCGENDG\\0` 二进制快照的 Base64 编码，用于毫秒级 `load_snapshot_exact`。
        schema_version: 导出协议版本号。
        extra: 扩展审计字典（如模型名、世界数、AI 概率等）。
    """

    record_id: str
    pack_sha256: str
    deck0: str
    deck1: str
    seed: int
    turn: int
    step: int
    actor: int
    phase_tag: str
    action_prefix: list[list[list[int]]]
    mistake_category: str | None
    severity: str
    best_action_path: list[list[int]]
    played_action_path: list[list[int]]
    wp_gap: float
    wp_best: float
    wp_played: float
    abstained: bool
    abstention_verdict: str
    difficulty_bucket: str
    game_id: str
    series_id: str
    split: Literal["train", "holdout"]
    public_board_fingerprint: str
    legend_pair: str = "unknown_vs_unknown"
    source: str = "selfplay"
    first_seat: int | None = None
    ci95_low: float = 0.0
    ci95_high: float = 0.0
    flip_rate: float = 0.0
    iqr_diff: float = 0.0
    v_pub: float | None = None
    pool_weight: float = 1.0
    is_human_innovation: bool = False
    eligible_for_rl_reset: bool = True
    played_action_desc: str = ""
    best_action_desc: str = ""
    reason_zh: str = ""
    snapshot_b64: str | None = None
    schema_version: str = BANK_SCHEMA_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def macro_category(self) -> str | None:
        """返回归并后的 8 大错题宏观桶名"""
        return macro_blunder_category(self.mistake_category)

    @property
    def is_trainable_blunder(self) -> bool:
        """返回该记录是否为非弃权且归属 8 类错题的可训练残局"""
        return (not self.abstained) and (self.mistake_category is not None) and (self.pool_weight > 0.0)

    def to_dict(self) -> dict[str, Any]:
        """转换为可确定性序列化为 JSONL 的字典"""
        return {
            "schema_version": self.schema_version,
            "record_id": self.record_id,
            "pack_sha256": self.pack_sha256,
            "deck0": self.deck0,
            "deck1": self.deck1,
            "seed": int(self.seed),
            "first_seat": self.first_seat,
            "turn": int(self.turn),
            "step": int(self.step),
            "actor": int(self.actor),
            "phase_tag": self.phase_tag,
            "action_prefix": self.action_prefix,
            "mistake_category": self.mistake_category,
            "macro_category": self.macro_category,
            "severity": self.severity,
            "played_action_path": self.played_action_path,
            "best_action_path": self.best_action_path,
            "played_action_desc": self.played_action_desc,
            "best_action_desc": self.best_action_desc,
            "wp_played": round(float(self.wp_played), 6),
            "wp_best": round(float(self.wp_best), 6),
            "wp_gap": round(float(self.wp_gap), 6),
            "ci95_low": round(float(self.ci95_low), 6),
            "ci95_high": round(float(self.ci95_high), 6),
            "flip_rate": round(float(self.flip_rate), 6),
            "iqr_diff": round(float(self.iqr_diff), 6),
            "v_pub": None if self.v_pub is None else round(float(self.v_pub), 6),
            "abstained": bool(self.abstained),
            "abstention_verdict": self.abstention_verdict,
            "difficulty_bucket": self.difficulty_bucket,
            "game_id": self.game_id,
            "series_id": self.series_id,
            "split": self.split,
            "public_board_fingerprint": self.public_board_fingerprint,
            "legend_pair": self.legend_pair,
            "source": self.source,
            "pool_weight": round(float(self.pool_weight), 6),
            "is_human_innovation": bool(self.is_human_innovation),
            "eligible_for_rl_reset": bool(self.eligible_for_rl_reset),
            "reason_zh": self.reason_zh,
            "snapshot_b64": self.snapshot_b64,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        holdout_ratio: float = 0.15,
    ) -> EndgameBankRecord:
        """从标准化字典反序列化 `EndgameBankRecord`

        Args:
            payload: JSONL 单行解析后的字典。
            holdout_ratio: 当缺省 `split` 时按 `series_id` 推导的留出集比例。

        Returns:
            解析校验后的 `EndgameBankRecord`。
        """
        cat = normalize_category_name(payload.get("mistake_category"))
        series_id = str(payload.get("series_id") or payload.get("game_id") or "unknown_series").strip()
        game_id = str(payload.get("game_id") or series_id).strip()
        raw_split = payload.get("split")
        if raw_split in ("train", "holdout"):
            split: Literal["train", "holdout"] = raw_split
        else:
            split = split_series_train_holdout(series_id, holdout_ratio=holdout_ratio)

        turn = int(payload.get("turn", 0))
        step = int(payload.get("step", 0))
        actor = int(payload.get("actor", 0))
        phase_tag = str(payload.get("phase_tag", "main"))
        wp_gap = float(payload.get("wp_gap", 0.0))
        flip_rate = float(payload.get("flip_rate", 0.0))
        v_pub_raw = payload.get("v_pub")
        v_pub = None if v_pub_raw is None else float(v_pub_raw)
        raw_diff = payload.get("difficulty_bucket")
        if raw_diff in {d.value for d in DifficultyBucket}:
            difficulty = str(raw_diff)
        else:
            difficulty = assign_difficulty_bucket(
                category=cat,
                wp_gap=wp_gap,
                flip_rate=flip_rate,
                phase_tag=phase_tag,
                v_pub=v_pub,
            ).value

        fingerprint = str(payload.get("public_board_fingerprint", ""))
        record_id = str(payload.get("record_id") or _default_record_id(game_id, turn, step, actor, fingerprint))
        first_seat_raw = payload.get("first_seat")
        first_seat = None if first_seat_raw is None else int(first_seat_raw)

        return cls(
            record_id=record_id,
            pack_sha256=str(payload.get("pack_sha256", "")),
            deck0=str(payload.get("deck0", "")),
            deck1=str(payload.get("deck1", "")),
            seed=int(payload.get("seed", 0)),
            first_seat=first_seat,
            turn=turn,
            step=step,
            actor=actor,
            phase_tag=phase_tag,
            action_prefix=_normalize_action_prefix(payload.get("action_prefix")),
            mistake_category=cat,
            severity=str(payload.get("severity", BlunderSeverity.NONE.value)),
            played_action_path=_normalize_wire_path(payload.get("played_action_path")),
            best_action_path=_normalize_wire_path(payload.get("best_action_path")),
            played_action_desc=str(payload.get("played_action_desc", "")),
            best_action_desc=str(payload.get("best_action_desc", "")),
            wp_played=float(payload.get("wp_played", 0.0)),
            wp_best=float(payload.get("wp_best", 0.0)),
            wp_gap=wp_gap,
            ci95_low=float(payload.get("ci95_low", 0.0)),
            ci95_high=float(payload.get("ci95_high", 0.0)),
            flip_rate=flip_rate,
            iqr_diff=float(payload.get("iqr_diff", 0.0)),
            v_pub=v_pub,
            abstained=bool(payload.get("abstained", False)),
            abstention_verdict=str(payload.get("abstention_verdict", AbstentionVerdict.ABSTAIN_CLOSE_MARGIN.value)),
            difficulty_bucket=difficulty,
            game_id=game_id,
            series_id=series_id,
            split=split,
            public_board_fingerprint=fingerprint,
            legend_pair=str(payload.get("legend_pair", "unknown_vs_unknown")),
            source=str(payload.get("source", "selfplay")),
            pool_weight=float(payload.get("pool_weight", 1.0)),
            is_human_innovation=bool(payload.get("is_human_innovation", False)),
            eligible_for_rl_reset=bool(payload.get("eligible_for_rl_reset", phase_tag != "mulligan")),
            reason_zh=str(payload.get("reason_zh", "")),
            snapshot_b64=None if payload.get("snapshot_b64") is None else str(payload["snapshot_b64"]),
            schema_version=str(payload.get("schema_version", BANK_SCHEMA_VERSION)),
            extra=dict(payload.get("extra", {})),
        )


def record_from_classification(
    classification: BlunderClassification,
    *,
    pack_sha256: str,
    deck0: str,
    deck1: str,
    seed: int,
    action_prefix: Sequence[Sequence[Sequence[int]]],
    played_action_path: Sequence[Sequence[int]],
    best_action_path: Sequence[Sequence[int]],
    first_seat: int | None = None,
    source: str = "selfplay",
    v_pub: float | None = None,
    played_action_desc: str = "",
    best_action_desc: str = "",
    snapshot_bytes: bytes | None = None,
    is_human_innovation: bool = False,
    pool_weight_override: float | None = None,
    holdout_ratio: float = 0.15,
    extra: Mapping[str, Any] | None = None,
) -> EndgameBankRecord:
    """将 `error_miner.BlunderClassification` 与确定性重放元数据封装为标准残局记录

    Args:
        classification: `classify_strategic_blunder` 输出。
        pack_sha256: 规则包 SHA-256。
        deck0: 席位 0 构筑 ID。
        deck1: 席位 1 构筑 ID。
        seed: 对局确定性种子。
        action_prefix: 从 Turn 0 到达该局面的动作线协议前缀。
        played_action_path: 实际动作线协议。
        best_action_path: 更优动作线协议。
        first_seat: 可选固定先手席位。
        source: 来源标签（`selfplay` / `human` / `ai_coach`）。
        v_pub: 当前公开价值头胜率估计。
        played_action_desc: 实际动作可读描述。
        best_action_desc: 更优动作可读描述。
        snapshot_bytes: 可选 `TCGENDG\\0` 二进制快照字节。
        is_human_innovation: 是否属于人类创新盲区切片。
        pool_weight_override: 可选覆盖抽样权重（如创新盲区 3.0）。
        holdout_ratio: `series_id` 确定性留出比例，默认 0.15。
        extra: 额外元数据字典。

    Returns:
        `EndgameBankRecord` 实例。
    """
    snap = classification.snapshot
    rep = classification.abstention
    cat_str = classification.category.value if classification.category is not None else None
    split = split_series_train_holdout(snap.series_id, holdout_ratio=holdout_ratio)
    diff_bucket = assign_difficulty_bucket(
        category=cat_str,
        wp_gap=rep.mean_diff,
        flip_rate=rep.flip_rate,
        phase_tag=snap.phase_tag,
        v_pub=v_pub,
    )
    weight = classification.pool_weight if pool_weight_override is None else float(pool_weight_override)
    if is_human_innovation and pool_weight_override is None:
        weight = max(weight, 3.0)

    return EndgameBankRecord(
        record_id=_default_record_id(snap.game_id, snap.turn, snap.step, snap.actor, snap.public_board_fingerprint),
        pack_sha256=pack_sha256,
        deck0=deck0,
        deck1=deck1,
        seed=int(seed),
        first_seat=first_seat,
        turn=int(snap.turn),
        step=int(snap.step),
        actor=int(snap.actor),
        phase_tag=snap.phase_tag,
        action_prefix=_normalize_action_prefix(action_prefix),
        mistake_category=cat_str,
        severity=classification.severity.value,
        played_action_path=_normalize_wire_path(played_action_path),
        best_action_path=_normalize_wire_path(best_action_path),
        played_action_desc=played_action_desc,
        best_action_desc=best_action_desc,
        wp_played=float(rep.mean_played),
        wp_best=float(rep.mean_best),
        wp_gap=float(rep.mean_diff),
        ci95_low=float(rep.ci95_low),
        ci95_high=float(rep.ci95_high),
        flip_rate=float(rep.flip_rate),
        iqr_diff=float(rep.iqr_diff),
        v_pub=v_pub,
        abstained=bool(rep.is_abstained),
        abstention_verdict=rep.verdict.value,
        difficulty_bucket=diff_bucket.value,
        game_id=snap.game_id,
        series_id=snap.series_id,
        split=split,
        public_board_fingerprint=snap.public_board_fingerprint,
        legend_pair=snap.legend_pair,
        source=source,
        pool_weight=float(weight),
        is_human_innovation=bool(is_human_innovation),
        eligible_for_rl_reset=bool(classification.eligible_for_rl_reset),
        reason_zh=classification.diagnostic_note if not rep.is_abstained else rep.reason_zh,
        snapshot_b64=base64.b64encode(snapshot_bytes).decode("ascii") if snapshot_bytes else None,
        extra=dict(extra or {}),
    )


# ============================================================================
# 一、严格 series 级零泄漏隔离校验与 JSONL 确定性读写
# ============================================================================


def assert_zero_series_leakage(
    train_records: Sequence[EndgameBankRecord],
    holdout_records: Sequence[EndgameBankRecord],
    *,
    check_fingerprints: bool = True,
) -> None:
    """严格校验训练集与留出集在 `series_id` 与公开盘面指纹上零重叠

    Args:
        train_records: 训练集残局记录列表。
        holdout_records: 独立留出集残局记录列表。
        check_fingerprints: 是否同时校验非空 `public_board_fingerprint` 无跨集重复。

    Raises:
        SeriesLeakageError: 检测到 `series_id` 重叠、错误 `split` 标记或跨集盘面指纹泄露。
    """
    bad_train_splits = [r.record_id for r in train_records if r.split != "train"]
    bad_holdout_splits = [r.record_id for r in holdout_records if r.split != "holdout"]
    if bad_train_splits or bad_holdout_splits:
        raise SeriesLeakageError(
            f"检测到 split 标记越界：train 含非 train 记录 {len(bad_train_splits)} 条，"
            f"holdout 含非 holdout 记录 {len(bad_holdout_splits)} 条"
        )

    train_series = {r.series_id for r in train_records}
    holdout_series = {r.series_id for r in holdout_records}
    overlap_series = sorted(train_series & holdout_series)
    if overlap_series:
        sample = ", ".join(overlap_series[:5])
        raise SeriesLeakageError(f"检测到 series_id 跨集泄漏（共 {len(overlap_series)} 个系列赛，示例: {sample}）")

    if check_fingerprints:
        train_fps = {r.public_board_fingerprint for r in train_records if r.public_board_fingerprint}
        holdout_fps = {r.public_board_fingerprint for r in holdout_records if r.public_board_fingerprint}
        overlap_fps = sorted(train_fps & holdout_fps)
        if overlap_fps:
            raise SeriesLeakageError(
                f"检测到公开盘面指纹跨集泄漏（共 {len(overlap_fps)} 个重复盘面，示例: {overlap_fps[0][:16]}）"
            )


def export_jsonl(
    path: Path | str,
    records: Sequence[EndgameBankRecord],
    *,
    sort_deterministic: bool = True,
) -> Path:
    """将残局记录确定性导出为 UTF-8 JSONL 文件

    Args:
        path: 目标 JSONL 文件路径。
        records: 待导出残局记录列表。
        sort_deterministic: 是否按 `(split, series_id, game_id, turn, step, record_id)` 排序输出。

    Returns:
        写入完成的目标路径。
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = (
        sorted(records, key=lambda r: (r.split, r.series_id, r.game_id, r.turn, r.step, r.record_id))
        if sort_deterministic
        else list(records)
    )
    lines = [json.dumps(rec.to_dict(), ensure_ascii=False, sort_keys=True) for rec in ordered]
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def load_jsonl(
    path: Path | str,
    *,
    holdout_ratio: float = 0.15,
) -> list[EndgameBankRecord]:
    """从 JSONL 文件加载标准化 `EndgameBankRecord` 列表

    Args:
        path: JSONL 文件路径。
        holdout_ratio: 当行内缺省 `split` 时用于推导的留出集比例。

    Returns:
        反序列化后的记录列表。
    """
    in_path = Path(path)
    records: list[EndgameBankRecord] = []
    for line_no, raw in enumerate(in_path.read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{in_path} 第 {line_no} 行 JSON 解析失败: {exc}") from exc
        records.append(EndgameBankRecord.from_dict(payload, holdout_ratio=holdout_ratio))
    return records


def verify_record_replay(pool: Any, record: EndgameBankRecord, *, slot: int = 0) -> dict[str, Any]:
    """在 `Feat4EnvPool` 上核验单条残局记录的确定性复现精度

    优先按 `(deck0, deck1, seed, first_seat)` + `action_prefix` 从 Turn 0 逐步行进重放；
    若同时携带 `snapshot_b64` 则额外比对 `load_snapshot_exact` 的指纹一致性。

    Args:
        pool: 已加载匹配规则包与卡组目录的 `Feat4EnvPool`。
        record: 待核验的残局记录。
        slot: 用于复现验证的槽位编号，默认 0。

    Returns:
        包含 `replayed_ok`、`fingerprint_match`、`snapshot_match` 与重放到达指标的诊断字典。
    """
    deck_ids = list(pool.deck_ids)
    deck_to_idx = {did: idx for idx, did in enumerate(deck_ids)}
    if record.deck0 not in deck_to_idx or record.deck1 not in deck_to_idx:
        return {
            "record_id": record.record_id,
            "replayed_ok": False,
            "fingerprint_match": False,
            "snapshot_match": None,
            "error": f"构筑未在环境池目录中: ({record.deck0}, {record.deck1})",
        }

    d0 = deck_to_idx[record.deck0]
    d1 = deck_to_idx[record.deck1]
    pool.reset_slots([(slot, d0, d1, int(record.seed))], first_seat=record.first_seat)
    for step_idx, wire in enumerate(record.action_prefix):
        winners = pool.step([(slot, wire)])
        if winners[0] is not None:
            return {
                "record_id": record.record_id,
                "replayed_ok": False,
                "fingerprint_match": False,
                "snapshot_match": None,
                "error": f"action_prefix 在第 {step_idx} 步提前终局 (winner={winners[0]})",
            }

    metrics = pool.endgame_metrics_for_slots([slot], compute_fingerprints=True, compute_legal_count=False)[0]
    actual_fp = str(metrics["public_board_fingerprint"])
    fp_match = (not record.public_board_fingerprint) or (actual_fp == record.public_board_fingerprint)
    turn_match = int(metrics["turn"]) == record.turn
    actor_match = int(metrics["actor"]) == record.actor

    snap_match: bool | None = None
    if record.snapshot_b64:
        blob = base64.b64decode(record.snapshot_b64)
        pool.load_snapshot_exact(slot, blob)
        snap_metrics = pool.endgame_metrics_for_slots([slot], compute_fingerprints=True, compute_legal_count=False)[0]
        snap_fp = str(snap_metrics["public_board_fingerprint"])
        snap_match = (not record.public_board_fingerprint) or (snap_fp == record.public_board_fingerprint)

    ok = fp_match and turn_match and actor_match and (snap_match is not False)
    return {
        "record_id": record.record_id,
        "replayed_ok": ok,
        "fingerprint_match": fp_match,
        "turn_match": turn_match,
        "actor_match": actor_match,
        "snapshot_match": snap_match,
        "actual_turn": int(metrics["turn"]),
        "actual_actor": int(metrics["actor"]),
        "actual_phase_tag": str(metrics["phase_tag"]),
        "actual_fingerprint": actual_fp,
    }


# ============================================================================
# 二、AI Coach 错题帧导入适配器
# ============================================================================


def adapt_coach_frame(
    frame: Mapping[str, Any],
    *,
    default_pack_sha256: str = "",
    default_game_id: str = "",
    default_series_id: str = "",
    default_decks: tuple[str, str] = ("", ""),
    default_seed: int = 0,
    holdout_ratio: float = 0.15,
) -> EndgameBankRecord:
    """将工作台 AI Coach 导出的单条错题帧适配为标准 `EndgameBankRecord`

    兼容 `tcg_ui/games/riftbound/backend/coach_advisor.py` 的导出字段别名
    （如 `delta_wp`、`verdict=clear_best/slight_edge/uncertain_abstain`、`summary_zh`、`decks`），
    同时兼容 `error_miner.py` 原生字段名。

    Args:
        frame: 工作台导出的单帧字典。
        default_pack_sha256: 帧内缺失时使用的默认卡包 SHA-256。
        default_game_id: 帧内缺失时使用的默认对局 ID。
        default_series_id: 帧内缺失时使用的默认系列赛 ID。
        default_decks: 帧内缺失时使用的默认双方卡组 `(deck0, deck1)`。
        default_seed: 帧内缺失时使用的默认对局种子。
        holdout_ratio: 确定性 85/15 留出比例。

    Returns:
        规范化后的 `EndgameBankRecord`。
    """
    decks_raw = frame.get("decks") or frame.get("deck_slugs")
    if isinstance(decks_raw, (list, tuple)) and len(decks_raw) >= 2:
        deck0, deck1 = str(decks_raw[0]), str(decks_raw[1])
    else:
        deck0 = str(frame.get("deck0") or default_decks[0])
        deck1 = str(frame.get("deck1") or default_decks[1])

    pack_sha = str(frame.get("pack_sha256") or default_pack_sha256)
    game_id = str(frame.get("game_id") or frame.get("match_id") or default_game_id or "coach_match")
    series_id = str(frame.get("series_id") or default_series_id or game_id)
    seed = int(frame.get("seed", default_seed))
    turn = int(frame.get("turn", 0))
    step = int(frame.get("step", frame.get("ply", 0)))
    actor = int(frame.get("actor", frame.get("seat", 0)))
    phase_tag = str(frame.get("phase_tag") or frame.get("phase") or "main")

    # 统一裁决标签与弃权标记。
    raw_verdict = str(frame.get("abstention_verdict") or frame.get("verdict") or "").strip()
    mapped_verdict, implied_abstain = _COACH_VERDICT_MAP.get(
        raw_verdict.lower(),
        (
            raw_verdict
            if raw_verdict in {v.value for v in AbstentionVerdict}
            else AbstentionVerdict.ABSTAIN_CLOSE_MARGIN.value,
            raw_verdict.lower().startswith("abstain") or raw_verdict.lower() == "uncertain",
        ),
    )
    abstained = bool(frame["abstained"]) if "abstained" in frame else implied_abstain

    wp_gap_raw = frame.get("wp_gap", frame.get("delta_wp", frame.get("mean_diff", 0.0)))
    wp_gap = float(wp_gap_raw)
    # 兼容百分点写法（如 coach 导出 12.5 表示 12.5 pp = 0.125）。
    if wp_gap > 1.0:
        wp_gap /= 100.0
    raw_best_wp = frame.get("wp_best", frame.get("best_wp", frame.get("best_winrate")))
    wp_best = float(0.5 + 0.5 * wp_gap if raw_best_wp is None else raw_best_wp)
    raw_played_wp = frame.get("wp_played", frame.get("played_wp", frame.get("played_winrate")))
    wp_played = float(max(0.0, wp_best - wp_gap) if raw_played_wp is None else raw_played_wp)
    if wp_best > 1.0:
        wp_best /= 100.0
    if wp_played > 1.0:
        wp_played /= 100.0

    raw_cat = frame.get("mistake_category", frame.get("category"))
    cat = None if abstained else normalize_category_name(raw_cat)
    severity = str(frame.get("severity") or "")
    if severity not in {s.value for s in BlunderSeverity}:
        if abstained or cat is None:
            severity = BlunderSeverity.NONE.value
        elif wp_gap >= 0.22:
            severity = BlunderSeverity.BLUNDER.value
        elif wp_gap >= 0.12:
            severity = BlunderSeverity.MISTAKE.value
        elif wp_gap >= 0.06:
            severity = BlunderSeverity.INACCURACY.value
        else:
            severity = BlunderSeverity.NONE.value

    flip_rate = float(frame.get("flip_rate", 0.0))
    v_pub_raw = frame.get("v_pub", frame.get("public_winrate"))
    v_pub = None if v_pub_raw is None else float(v_pub_raw)
    fingerprint = str(frame.get("public_board_fingerprint") or frame.get("board_fingerprint") or "")
    if not fingerprint:
        # 若工作台导出缺少 Rust 指纹，基于对局与前缀生成稳定降级指纹避免误合并。
        fp_src = json.dumps(
            {
                "pack_sha256": pack_sha,
                "deck0": deck0,
                "deck1": deck1,
                "seed": seed,
                "turn": turn,
                "step": step,
                "actor": actor,
                "prefix_len": len(frame.get("action_prefix") or []),
            },
            sort_keys=True,
        ).encode("utf-8")
        fingerprint = f"coach_{hashlib.sha256(fp_src).hexdigest()[:24]}"

    raw_prefix = frame.get("action_prefix")
    raw_best_act = frame.get("best_action_path") or frame.get("best_action")
    raw_played_act = frame.get("played_action_path") or frame.get("played_action")
    action_prefix = _normalize_action_prefix(raw_prefix)
    best_path = _normalize_wire_path(raw_best_act)
    played_path = _normalize_wire_path(raw_played_act)
    legend_pair = str(frame.get("legend_pair") or (f"{deck0}_vs_{deck1}" if deck0 and deck1 else "unknown_vs_unknown"))

    extra_meta = dict(frame.get("extra", {}))
    if isinstance(raw_prefix, list) and raw_prefix and isinstance(raw_prefix[0], Mapping):
        extra_meta["ui_action_prefix"] = [dict(a) for a in raw_prefix]
    if isinstance(raw_best_act, Mapping):
        extra_meta["ui_best_action"] = dict(raw_best_act)
    if isinstance(raw_played_act, Mapping):
        extra_meta["ui_played_action"] = dict(raw_played_act)
    if frame.get("schema"):
        extra_meta["source_schema"] = str(frame["schema"])
    if frame.get("abstain_reasons"):
        extra_meta["abstain_reasons"] = list(frame["abstain_reasons"])
    if frame.get("model_id"):
        extra_meta["model_id"] = str(frame["model_id"])

    difficulty = assign_difficulty_bucket(
        category=cat,
        wp_gap=wp_gap,
        flip_rate=flip_rate,
        phase_tag=phase_tag,
        v_pub=v_pub,
    ).value
    split = split_series_train_holdout(series_id, holdout_ratio=holdout_ratio)

    return EndgameBankRecord(
        record_id=str(frame.get("record_id") or _default_record_id(game_id, turn, step, actor, fingerprint)),
        pack_sha256=pack_sha,
        deck0=deck0,
        deck1=deck1,
        seed=seed,
        first_seat=None if frame.get("first_seat") is None else int(frame["first_seat"]),
        turn=turn,
        step=step,
        actor=actor,
        phase_tag=phase_tag,
        action_prefix=action_prefix,
        mistake_category=cat,
        severity=severity,
        played_action_path=played_path,
        best_action_path=best_path,
        played_action_desc=str(
            frame.get("played_action_desc") or frame.get("played_label_zh") or frame.get("played_label") or ""
        ),
        best_action_desc=str(
            frame.get("best_action_desc") or frame.get("best_label_zh") or frame.get("best_label") or ""
        ),
        wp_played=wp_played,
        wp_best=wp_best,
        wp_gap=wp_gap,
        ci95_low=float(frame.get("ci95_low", 0.0)),
        ci95_high=float(frame.get("ci95_high", 0.0)),
        flip_rate=flip_rate,
        iqr_diff=float(frame.get("iqr_diff", 0.0)),
        v_pub=v_pub,
        abstained=abstained,
        abstention_verdict=mapped_verdict,
        difficulty_bucket=difficulty,
        game_id=game_id,
        series_id=series_id,
        split=split,
        public_board_fingerprint=fingerprint,
        legend_pair=legend_pair,
        source=str(frame.get("source") or "ai_coach"),
        pool_weight=0.0 if abstained or cat is None else float(frame.get("pool_weight", 1.0)),
        is_human_innovation=bool(frame.get("is_human_innovation", False)),
        eligible_for_rl_reset=bool(frame.get("eligible_for_rl_reset", (not abstained) and phase_tag != "mulligan")),
        reason_zh=str(frame.get("reason_zh") or frame.get("summary_zh") or ""),
        snapshot_b64=None if frame.get("snapshot_b64") is None else str(frame["snapshot_b64"]),
        extra=extra_meta,
    )


def import_coach_payload(
    payload: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    holdout_ratio: float = 0.15,
) -> list[EndgameBankRecord]:
    """从工作台导出的单局 JSON 对象或错题帧列表批量解析 `EndgameBankRecord`

    Args:
        payload: 整局导出字典（含 `blunders` / `coach_records` / `frames` / `analysis_history`）或帧列表。
        holdout_ratio: 确定性 85/15 留出比例。

    Returns:
        适配完成的全部记录列表（保留弃权记录供统计审计）。
    """
    if isinstance(payload, Mapping):
        default_pack = str(payload.get("pack_sha256", ""))
        default_game = str(payload.get("game_id") or payload.get("match_id") or "")
        default_series = str(payload.get("series_id") or default_game)
        raw_decks = (
            payload.get("decks")
            or payload.get("deck_slugs")
            or (
                payload.get("deck0", ""),
                payload.get("deck1", ""),
            )
        )
        default_decks = (
            (str(raw_decks[0]), str(raw_decks[1]))
            if isinstance(raw_decks, (list, tuple)) and len(raw_decks) >= 2
            else ("", "")
        )
        default_seed = int(payload.get("seed", 0))

        frames_obj: Any = None
        for key in ("blunders", "coach_records", "frames", "records"):
            if key in payload and isinstance(payload[key], list):
                frames_obj = payload[key]
                break
        if frames_obj is None and isinstance(payload.get("analysis_history"), Mapping):
            frames_obj = list(payload["analysis_history"].values())
        if frames_obj is None:
            frames_obj = [payload]

        return [
            adapt_coach_frame(
                item,
                default_pack_sha256=default_pack,
                default_game_id=default_game,
                default_series_id=default_series,
                default_decks=default_decks,
                default_seed=default_seed,
                holdout_ratio=holdout_ratio,
            )
            for item in frames_obj
            if isinstance(item, Mapping)
        ]

    return [adapt_coach_frame(item, holdout_ratio=holdout_ratio) for item in payload if isinstance(item, Mapping)]


# ============================================================================
# 三、错题残局库管理器与 8 类去偏均衡课程（EndgameBankCurriculum）
# ============================================================================


@dataclass(frozen=True)
class CurriculumConfig:
    """错题残局库去重与 8 类去偏重采样配置

    Attributes:
        balance_temperature: 类别频率去偏温度 `tau in [0.0, 1.0]`。
            `0.0` 表示 8 大错题类别严格等权，`1.0` 保持原始频率，默认 `0.35`（强去偏同时保留大类样本信息）。
        group_eight_categories: 是否将 `MISSED_LETHAL_DIRECT` 与 `MISSED_LETHAL_COMBO` 合并到 8 大类桶内平衡。
        target_capacity: 去重库容量上限，用于换算单桶配额。
        max_per_game: 单局最多保留错题数，默认 2。
        min_turn_gap: 同局保留错题最小回合间隔，默认 2。
        max_bucket_share: 单个 `(category, legend_pair, turn_bucket)` 分桶占比上限，默认 0.03。
        holdout_ratio: `series_id` 确定性留出集占比，默认 0.15。
        category_boosts: 可选按 8 大类施加的先验倍率（如对斩杀与组合技适度加权）。
    """

    balance_temperature: float = 0.35
    group_eight_categories: bool = True
    target_capacity: int = 3000
    max_per_game: int = 2
    min_turn_gap: int = 2
    max_bucket_share: float = 0.03
    holdout_ratio: float = 0.15
    category_boosts: Mapping[str, float] = field(default_factory=dict)


def compute_category_balanced_weights(
    records: Sequence[EndgameBankRecord],
    *,
    balance_temperature: float = 0.35,
    group_eight_categories: bool = True,
    category_boosts: Mapping[str, float] | None = None,
    dynamic_weights: np.ndarray | None = None,
) -> np.ndarray:
    """计算 8 类去偏均衡与先验/动态课程融合后的归一化采样概率

    核心去偏规则：设类别 `c` 的样本数为 `N_c`，类内先验权重总和为 `W_c`，则类目标总质量
    `M_c ∝ (N_c ** balance_temperature) * boost_c`，样本 `i` 获得类内归一化比例
    `w_i / W_c * M_c`。当 `balance_temperature == 0.0` 且无额外 `category_boosts` 时，
    所有非空类别的总抽样概率严格相等，彻底杜绝高频「战场过度投入」淹没稀缺「错过斩杀」和
    「组合技顺序错误」。

    Args:
        records: 可训练错题残局记录序列。
        balance_temperature: 频率去偏温度，位于 `[0.0, 1.0]`。
        group_eight_categories: 是否按 8 大类归并计算类别频次。
        category_boosts: 可选按类别名叠加的额外先验倍率。
        dynamic_weights: 可选与 `records` 等长的动态遗憾权重向量（如来自 `RegretCurriculumTracker`）。

    Returns:
        归一化的一维 `float64` 采样概率数组，和为 `1.0`。

    Raises:
        ValueError: `records` 为空、温度越界或动态权重维度不匹配。
    """
    if not records:
        raise ValueError("records 不能为空")
    if not 0.0 <= balance_temperature <= 1.0:
        raise ValueError(f"balance_temperature 必须位于 [0.0, 1.0]，实际为 {balance_temperature}")
    if dynamic_weights is not None:
        dyn = np.asarray(dynamic_weights, dtype=np.float64)
        if dyn.ndim != 1 or len(dyn) != len(records) or np.any(dyn < 0.0) or not np.all(np.isfinite(dyn)):
            raise ValueError("dynamic_weights 必须为与 records 等长的非负有限一维数组")
    else:
        dyn = np.ones(len(records), dtype=np.float64)

    boosts = category_boosts or {}
    keys: list[str] = []
    counts: Counter[str] = Counter()
    intra_sums: defaultdict[str, float] = defaultdict(float)
    raw_intra = np.empty(len(records), dtype=np.float64)

    for idx, rec in enumerate(records):
        cat_key = (rec.macro_category if group_eight_categories else rec.mistake_category) or "UNCATEGORIZED"
        keys.append(cat_key)
        counts[cat_key] += 1
        w = max(1e-6, float(rec.pool_weight)) * max(1e-6, float(dyn[idx]))
        raw_intra[idx] = w
        intra_sums[cat_key] += w

    out = np.empty(len(records), dtype=np.float64)
    for idx, cat_key in enumerate(keys):
        boost = float(boosts.get(cat_key, 1.0))
        if boost <= 0.0:
            raise ValueError(f"类别 {cat_key} 的 boost 必须为正数")
        class_mass = (float(counts[cat_key]) ** balance_temperature) * boost
        out[idx] = class_mass * (raw_intra[idx] / intra_sums[cat_key])

    total = float(out.sum())
    if total <= 0.0:
        raise ValueError("计算得到的采样总权重必须为正")
    return out / total


class EndgameBankCurriculum:
    """8 类错题残局库管理器：支持合并入库、四重去重、85/15 隔离检验与去偏课程采样

    Attributes:
        config: 课程与去重配置。
    """

    def __init__(
        self,
        records: Iterable[EndgameBankRecord] = (),
        *,
        config: CurriculumConfig | None = None,
    ) -> None:
        """初始化错题残局库管理器

        Args:
            records: 初始残局记录迭代对象（可同时包含弃权审计记录与有效错题记录）。
            config: 去重与均衡重采样配置。
        """
        self.config = config or CurriculumConfig()
        self._all_records: list[EndgameBankRecord] = list(records)
        self._deduped_trainable: list[EndgameBankRecord] = []
        self._tracker: RegretCurriculumTracker | None = None
        self._rebuild_trainable()

    @property
    def all_records(self) -> list[EndgameBankRecord]:
        """返回包含弃权记录在内的全量审计记录拷贝"""
        return list(self._all_records)

    @property
    def trainable_records(self) -> list[EndgameBankRecord]:
        """返回通过弃权过滤与四重去重限流后的可训练错题残局列表"""
        return list(self._deduped_trainable)

    def add_records(self, records: Iterable[EndgameBankRecord]) -> int:
        """向库中追加新记录并重建去重索引与动态课程追踪器

        Args:
            records: 新增残局记录。

        Returns:
            本次新增的原始记录条数。
        """
        incoming = list(records)
        self._all_records.extend(incoming)
        self._rebuild_trainable()
        return len(incoming)

    def import_coach(self, payload: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, int]:
        """导入工作台 AI Coach 导出的单局或批量错题帧并自动合并去重

        Args:
            payload: 工作台导出 JSON 对象或错题帧列表。

        Returns:
            导入回执统计（`imported_total`、`abstained_skipped`、`trainable_added`、`bank_trainable_size`）。
        """
        before_trainable = len(self._deduped_trainable)
        adapted = import_coach_payload(payload, holdout_ratio=self.config.holdout_ratio)
        abstained_cnt = sum(1 for r in adapted if r.abstained or r.mistake_category is None)
        self.add_records(adapted)
        after_trainable = len(self._deduped_trainable)
        return {
            "imported_total": len(adapted),
            "abstained_skipped": abstained_cnt,
            "trainable_added": max(0, after_trainable - before_trainable),
            "bank_trainable_size": after_trainable,
        }

    def _rebuild_trainable(self) -> None:
        severity_rank = {
            BlunderSeverity.BLUNDER.value: 3,
            BlunderSeverity.MISTAKE.value: 2,
            BlunderSeverity.INACCURACY.value: 1,
            BlunderSeverity.NONE.value: 0,
        }
        eligible = [r for r in self._all_records if r.is_trainable_blunder]
        ordered = sorted(
            eligible,
            key=lambda r: (
                -r.pool_weight,
                -severity_rank.get(r.severity, 0),
                -round(r.wp_gap, 4),
                r.turn,
                r.step,
                r.record_id,
            ),
        )

        bucket_cap = max(1, int(math.floor(self.config.target_capacity * self.config.max_bucket_share)))
        seen_fps: set[str] = set()
        seen_ids: set[str] = set()
        game_turns: dict[str, list[int]] = {}
        bucket_counts: Counter[tuple[str, str, str]] = Counter()
        selected: list[EndgameBankRecord] = []

        for rec in ordered:
            if len(selected) >= self.config.target_capacity:
                break
            if rec.record_id in seen_ids:
                continue
            if rec.public_board_fingerprint and rec.public_board_fingerprint in seen_fps:
                continue
            prev_turns = game_turns.get(rec.game_id, [])
            if len(prev_turns) >= self.config.max_per_game:
                continue
            if any(abs(rec.turn - pt) < self.config.min_turn_gap for pt in prev_turns):
                continue
            assert rec.mistake_category is not None
            bucket = (rec.mistake_category, rec.legend_pair, _turn_bucket(rec.turn))
            if bucket_counts[bucket] >= bucket_cap:
                continue

            seen_ids.add(rec.record_id)
            if rec.public_board_fingerprint:
                seen_fps.add(rec.public_board_fingerprint)
            game_turns.setdefault(rec.game_id, []).append(rec.turn)
            bucket_counts[bucket] += 1
            selected.append(rec)

        self._deduped_trainable = selected
        if selected:
            self._tracker = RegretCurriculumTracker(
                [r.record_id for r in selected],
                base_multipliers=[max(1e-6, r.pool_weight) for r in selected],
            )
        else:
            self._tracker = None

    def split_train_holdout(
        self,
        *,
        trainable_only: bool = True,
        check_fingerprints: bool = True,
    ) -> tuple[list[EndgameBankRecord], list[EndgameBankRecord]]:
        """返回经严格 `series` 级零泄漏校验的 `(train_records, holdout_records)`

        Args:
            trainable_only: 为 True 时仅划分非弃权去重后的可训练错题，否则划分全量记录。
            check_fingerprints: 是否同时强制盘面指纹无跨集重叠。

        Returns:
            `(train_records, holdout_records)` 二元组。

        Raises:
            SeriesLeakageError: 检测到 `series_id` 或盘面指纹跨集泄漏。
        """
        source = self._deduped_trainable if trainable_only else self._all_records
        train_recs = [r for r in source if r.split == "train"]
        holdout_recs = [r for r in source if r.split == "holdout"]
        assert_zero_series_leakage(train_recs, holdout_recs, check_fingerprints=check_fingerprints)
        return train_recs, holdout_recs

    def update_regret_feedback(self, record_id: str, *, outcome: float, v_pub: float) -> None:
        """以在线 RL 残局重置对局的终局结果更新该残局的动态遗憾权重

        Args:
            record_id: 残局记录 ID。
            outcome: 终局胜负值（0.0 / 0.5 / 1.0）。
            v_pub: 开局重置帧公开价值预测（[0, 1]）。
        """
        if self._tracker is None:
            raise KeyError(f"残局库为空，无法更新 {record_id}")
        self._tracker.update(record_id, outcome=outcome, v_pub=v_pub)

    def _filter_pool(
        self,
        *,
        split: Literal["train", "holdout", "all"] = "train",
        difficulty: str | DifficultyBucket | None = None,
        rl_reset_only: bool = False,
    ) -> list[EndgameBankRecord]:
        pool = self._deduped_trainable
        if split != "all":
            pool = [r for r in pool if r.split == split]
        if difficulty is not None:
            target_diff = difficulty.value if isinstance(difficulty, DifficultyBucket) else str(difficulty)
            pool = [r for r in pool if r.difficulty_bucket == target_diff]
        if rl_reset_only:
            pool = [r for r in pool if r.eligible_for_rl_reset]
        return pool

    def sampling_distribution(
        self,
        *,
        split: Literal["train", "holdout", "all"] = "train",
        difficulty: str | DifficultyBucket | None = None,
        rl_reset_only: bool = False,
        use_regret_feedback: bool = False,
    ) -> tuple[list[EndgameBankRecord], np.ndarray]:
        """返回指定过滤子集上的 8 类去偏均衡采样分布

        Args:
            split: 数据集切分（默认 `"train"`，防止误将留出集抽进训练）。
            difficulty: 可选难度桶筛选。
            rl_reset_only: 是否仅抽取适合中残局重置槽的记录（排除 Turn 0 起手调度）。
            use_regret_feedback: 是否乘上在线 `RegretCurriculumTracker` 的动态遗憾反馈权重。

        Returns:
            `(候选记录列表, 对应归一化概率向量)`。
        """
        pool = self._filter_pool(split=split, difficulty=difficulty, rl_reset_only=rl_reset_only)
        if not pool:
            raise ValueError(
                f"当前过滤条件下无可用错题残局 (split={split}, difficulty={difficulty}, rl_reset_only={rl_reset_only})"
            )

        dyn_weights: np.ndarray | None = None
        if use_regret_feedback and self._tracker is not None:
            full_probs = self._tracker.sampling_probs()
            prob_by_id = dict(zip(self._tracker.ids, full_probs.tolist(), strict=True))
            # 将 tracker 中的静态倍率剥离，避免与 compute_category_balanced_weights 中的 pool_weight 重复相乘。
            dyn_weights = np.asarray(
                [prob_by_id[r.record_id] / max(1e-6, r.pool_weight) for r in pool],
                dtype=np.float64,
            )

        probs = compute_category_balanced_weights(
            pool,
            balance_temperature=self.config.balance_temperature,
            group_eight_categories=self.config.group_eight_categories,
            category_boosts=self.config.category_boosts,
            dynamic_weights=dyn_weights,
        )
        return pool, probs

    def category_sampling_shares(
        self,
        *,
        split: Literal["train", "holdout", "all"] = "train",
        rl_reset_only: bool = False,
        use_regret_feedback: bool = False,
    ) -> dict[str, float]:
        """计算各错题类别在去偏课程下的实际期望采样占比

        Args:
            split: 数据集切分。
            rl_reset_only: 是否仅统计可做中残局重置的记录。
            use_regret_feedback: 是否融合动态遗憾反馈。

        Returns:
            按类别名映射至期望抽样概率的字典（总和为 1.0）。
        """
        pool, probs = self.sampling_distribution(
            split=split,
            rl_reset_only=rl_reset_only,
            use_regret_feedback=use_regret_feedback,
        )
        shares: defaultdict[str, float] = defaultdict(float)
        for rec, prob in zip(pool, probs.tolist(), strict=True):
            key = (
                rec.macro_category if self.config.group_eight_categories else rec.mistake_category
            ) or "UNCATEGORIZED"
            shares[key] += prob
        return {k: round(v, 6) for k, v in sorted(shares.items())}

    def sample_batch(
        self,
        batch_size: int,
        *,
        rng: np.random.Generator | None = None,
        split: Literal["train", "holdout", "all"] = "train",
        difficulty: str | DifficultyBucket | None = None,
        rl_reset_only: bool = False,
        use_regret_feedback: bool = False,
        replace: bool = True,
    ) -> list[EndgameBankRecord]:
        """按 8 类去偏均衡课程抽取一批错题残局供在线 RL 重置或专项评测使用

        Args:
            batch_size: 抽取条数。
            rng: 可选 NumPy 随机数生成器。
            split: 数据集切分（默认 `"train"`）。
            difficulty: 可选难度分桶过滤。
            rl_reset_only: 是否仅抽取适合中残局重置的样本。
            use_regret_feedback: 是否融合动态遗憾权重。
            replace: 是否放回抽样，默认 True。

        Returns:
            抽取的 `EndgameBankRecord` 列表。
        """
        if batch_size <= 0:
            raise ValueError("batch_size 必须为正整数")
        pool, probs = self.sampling_distribution(
            split=split,
            difficulty=difficulty,
            rl_reset_only=rl_reset_only,
            use_regret_feedback=use_regret_feedback,
        )
        gen = rng if rng is not None else np.random.default_rng()
        if not replace and batch_size > len(pool):
            raise ValueError(f"无放回抽样数量 ({batch_size}) 不能超过候选池大小 ({len(pool)})")
        indices = gen.choice(len(pool), size=batch_size, replace=replace, p=probs)
        return [pool[int(i)] for i in indices]

    def summary(self) -> dict[str, Any]:
        """生成面向实验看板与审计报告的残局库全量统计摘要"""
        total = len(self._all_records)
        abstained_recs = [r for r in self._all_records if r.abstained]
        non_abstained_recs = [r for r in self._all_records if not r.abstained]
        verdict_counts = Counter(r.abstention_verdict for r in self._all_records)
        raw_cat_counts = Counter(r.mistake_category for r in self._all_records if r.mistake_category is not None)
        dedup_cat_counts = Counter(
            r.mistake_category for r in self._deduped_trainable if r.mistake_category is not None
        )
        dedup_macro_counts = Counter(r.macro_category for r in self._deduped_trainable if r.macro_category is not None)
        difficulty_counts = Counter(r.difficulty_bucket for r in self._deduped_trainable)
        severity_counts = Counter(r.severity for r in self._deduped_trainable)
        source_counts = Counter(r.source for r in self._deduped_trainable)

        train_recs, holdout_recs = self.split_train_holdout(trainable_only=True, check_fingerprints=True)
        train_series = {r.series_id for r in train_recs}
        holdout_series = {r.series_id for r in holdout_recs}
        reproducible_cnt = sum(1 for r in self._deduped_trainable if r.pack_sha256 and r.deck0 and r.deck1)
        rl_reset_cnt = sum(1 for r in self._deduped_trainable if r.eligible_for_rl_reset)
        wp_gaps = [r.wp_gap for r in self._deduped_trainable]

        sampling_shares = self.category_sampling_shares(split="all") if self._deduped_trainable else {}
        return {
            "schema_version": BANK_SCHEMA_VERSION,
            "total_evaluated_frames": total,
            "abstained_count": len(abstained_recs),
            "abstention_rate": round(len(abstained_recs) / total, 4) if total else 0.0,
            "non_abstained_count": len(non_abstained_recs),
            "verdict_distribution": dict(sorted(verdict_counts.items())),
            "raw_category_distribution": dict(sorted(raw_cat_counts.items())),
            "deduped_trainable_count": len(self._deduped_trainable),
            "deduped_category_distribution": dict(sorted(dedup_cat_counts.items())),
            "deduped_eight_category_distribution": {
                k: int(dedup_macro_counts.get(k, 0)) for k in EIGHT_CATEGORY_BUCKETS
            },
            "category_sampling_shares": sampling_shares,
            "difficulty_distribution": {d.value: int(difficulty_counts.get(d.value, 0)) for d in DifficultyBucket},
            "severity_distribution": dict(sorted(severity_counts.items())),
            "source_distribution": dict(sorted(source_counts.items())),
            "train_count": len(train_recs),
            "holdout_count": len(holdout_recs),
            "train_series_count": len(train_series),
            "holdout_series_count": len(holdout_series),
            "zero_series_leakage_verified": True,
            "reproducible_count": reproducible_cnt,
            "rl_reset_eligible_count": rl_reset_cnt,
            "mean_wp_gap": round(float(np.mean(wp_gaps)), 4) if wp_gaps else 0.0,
            "median_wp_gap": round(float(np.median(wp_gaps)), 4) if wp_gaps else 0.0,
        }


# ============================================================================
# 四、本机真实对局错题挖掘首轮演练（u13723 vs M1* / pv2 规则）
# ============================================================================


@dataclass(frozen=True)
class LiveMiningConfig:
    """本机真实对局错题挖掘演练配置

    Attributes:
        primary_weights: 主评估/主对局模型 `.inference.safetensors` 路径（如 `rnad_u013723`）。
        opponent_weights: 对手/次级参考模型路径（如 `M1_star_pureB`）；为 None 时使用主模型自博弈。
        lock_path: `evaluation_lock.json` 路径。
        out_dir: 产物输出目录（建议指向 scratch 目录，勿污染代码仓库）。
        num_games: 采样真实对局总数（偶数配对先后手，默认 20）。
        num_envs: 并行环境槽位上限，默认 20。
        worlds_per_candidate: 每个候选关键帧用于 CRN 配对续演的确定化世界数 W，默认 8。
        rollouts_per_world: 每个配对世界内的轻量采样续演次数 R，默认 2。
        rollout_temperature: 配对续演时的轻量采样温度（R=1 时用 0.0 贪心），默认 0.15。
        max_candidates_per_game: 单局最多送入配对多世界验证的初筛候选帧数，默认 3。
        max_total_candidates: 整轮演练最多进入多世界验证的候选帧总数，默认 48。
        game_temperature: 实局采集时的轻度探索温度，默认 0.20。
        include_mulligan_candidates: 是否在初筛中纳入起手调度模型分歧帧以覆盖 ⑦ 类。
        verify_replay: 是否对导出的全部非弃权可训练残局执行从 Turn 0 开始的逐位重放验证。
        seed: 顶层确定性随机种子。
        device: 推理设备（`auto` / `cuda` / `cpu`）。
    """

    primary_weights: Path
    opponent_weights: Path | None = None
    lock_path: Path | None = None
    out_dir: Path = Path("live_mining_out")
    num_games: int = 24
    num_envs: int = 24
    worlds_per_candidate: int = 12
    rollouts_per_world: int = 1
    rollout_temperature: float = 0.0
    max_candidates_per_game: int = 3
    max_total_candidates: int = 44
    game_temperature: float = 0.25
    include_mulligan_candidates: bool = True
    verify_secondary_checkpoint: bool = True
    verify_replay: bool = True
    seed: int = 20261225
    device: str = "auto"


@dataclass
class _MinedCandidate:
    game_id: str
    series_id: str
    deck0: str
    deck1: str
    deck0_idx: int
    deck1_idx: int
    seed: int
    first_seat: int
    turn: int
    step: int
    actor: int
    actor_label: str
    phase_tag: str
    action_prefix: list[list[list[int]]]
    played_wire: list[list[int]]
    alt_wire: list[list[int]]
    played_desc: str
    alt_desc: str
    v_pub_primary: float
    v_pub_alt: float
    entropy: float
    played_prob: float
    alt_prob: float
    played_trans28: list[float] | None
    alt_trans28: list[float] | None
    metrics: dict[str, Any]
    all_pass: dict[str, Any] | None
    snapshot_bytes: bytes | None
    priority: float


def _wire_first_verb(wire: Sequence[Sequence[int]]) -> int:
    for row in wire:
        if int(row[0]) == 0:
            return int(row[1])
    return VERB_PASS


def _run_paired_world_rollouts(
    assets: Any,
    candidates: Sequence[_MinedCandidate],
    *,
    worlds_per_candidate: int,
    rollouts_per_world: int,
    rollout_temperature: float,
    seed: int,
    max_rollout_steps: int = 220,
) -> list[dict[str, Any]]:
    """在 CRN 配对暗区重采样世界上并发续演候选动作对（played vs alt）"""
    from tcg_ai.games.riftbound.evaluation.endgame_common import evaluate_policy_batch

    if not candidates:
        return []

    slots_per_cand = 2 * worlds_per_candidate * rollouts_per_world
    batch_cands = max(1, min(len(candidates), 64 // max(1, slots_per_cand)))
    pool_size = batch_cands * slots_per_cand
    roll_pool = assets.make_pool(pool_size, enable_privileged=True, known_to_viewer=True)
    np_rng = np.random.default_rng(seed ^ 0xA5A5A5A5)
    out: list[dict[str, Any]] = []

    for start in range(0, len(candidates), batch_cands):
        chunk = candidates[start : start + batch_cands]
        slot_meta: dict[int, tuple[int, int, int, int]] = {}
        init_steps: list[tuple[int, list[list[int]]]] = []
        # 每个候选记录 (q_played_worlds, q_alt_worlds, win_2t_alt, opp_win_1t_played, unit_delta_played)。
        chunk_wins_played = np.zeros((len(chunk), worlds_per_candidate), dtype=np.float64)
        chunk_wins_alt = np.zeros((len(chunk), worlds_per_candidate), dtype=np.float64)
        chunk_counts_played = np.zeros((len(chunk), worlds_per_candidate), dtype=np.int32)
        chunk_counts_alt = np.zeros((len(chunk), worlds_per_candidate), dtype=np.int32)
        alt_fast_wins = np.zeros(len(chunk), dtype=np.int32)
        alt_total_runs = np.zeros(len(chunk), dtype=np.int32)
        played_fast_losses = np.zeros(len(chunk), dtype=np.int32)
        played_total_runs = np.zeros(len(chunk), dtype=np.int32)

        slot_cursor = 0
        for c_idx, cand in enumerate(chunk):
            for w in range(worlds_per_candidate):
                sample_seed = (seed + (start + c_idx) * 1009 + w * 97 + 1) & 0xFFFFFFFFFFFFFFFF
                world_seed = (seed + (start + c_idx) * 2027 + w * 131 + 7) & 0xFFFFFFFFFFFFFFFF
                base_slot = slot_cursor
                if cand.snapshot_bytes is not None:
                    roll_pool.load_snapshot_resampled(base_slot, cand.snapshot_bytes, sample_seed, world_seed)
                else:
                    # 起手调度或无快照帧：按不同洗牌种子重置并重放至当前步。
                    roll_pool.reset_slots(
                        [(base_slot, cand.deck0_idx, cand.deck1_idx, int(cand.seed))],
                        first_seat=cand.first_seat,
                    )
                    for p_wire in cand.action_prefix:
                        roll_pool.step([(base_slot, p_wire)])

                copy_dests = list(range(base_slot + 1, base_slot + 2 * rollouts_per_world))
                if copy_dests:
                    roll_pool.diagnostic_copy_slots(base_slot, copy_dests)

                for r_idx in range(rollouts_per_world):
                    s_played = base_slot + 2 * r_idx
                    s_alt = base_slot + 2 * r_idx + 1
                    slot_meta[s_played] = (c_idx, w, 0, cand.actor)
                    slot_meta[s_alt] = (c_idx, w, 1, cand.actor)
                    init_steps.append((s_played, cand.played_wire))
                    init_steps.append((s_alt, cand.alt_wire))
                slot_cursor += 2 * rollouts_per_world

        # 先各自走完第一步（played vs alt），并记录即刻胜负。
        winners, errors, _folded = roll_pool.step_resilient_and_fold_forced(init_steps, 32)
        active_slots: set[int] = set()
        for (s_id, _wire), win, err in zip(init_steps, winners, errors, strict=True):
            c_idx, w, branch, actor = slot_meta[s_id]
            if err is not None:
                continue
            if win is not None:
                won = 1.0 if int(win) == actor else 0.0
                if branch == 0:
                    chunk_wins_played[c_idx, w] += won
                    chunk_counts_played[c_idx, w] += 1
                    played_total_runs[c_idx] += 1
                    if won == 0.0:
                        played_fast_losses[c_idx] += 1
                else:
                    chunk_wins_alt[c_idx, w] += won
                    chunk_counts_alt[c_idx, w] += 1
                    alt_total_runs[c_idx] += 1
                    if won == 1.0:
                        alt_fast_wins[c_idx] += 1
            else:
                active_slots.add(s_id)

        # 并行贪心/轻温续演至终局。
        use_greedy = rollouts_per_world <= 1 or rollout_temperature <= 1e-6
        step_budget = 0
        while active_slots and step_budget < max_rollout_steps:
            step_budget += 1
            ordered_slots = sorted(active_slots)
            turns_info = roll_pool.slot_turns_and_actors(ordered_slots)
            turn_by_slot = {s: int(t) for s, (t, _a, _m) in zip(ordered_slots, turns_info, strict=True)}
            temps = None if use_greedy else [rollout_temperature] * len(ordered_slots)
            evals, eval_errs = evaluate_policy_batch(
                roll_pool,
                assets.model,
                ordered_slots,
                device=assets.device,
                use_bf16=assets.use_bf16,
                greedy=use_greedy,
                temperatures=temps,
                rng=np_rng,
                return_all_legal=False,
                need_entropy=False,
            )
            for es in eval_errs:
                active_slots.discard(es)
            step_batch = [(s, ev.chosen_wire) for s, ev in evals.items()]
            if not step_batch:
                break
            w_list, e_list, _f = roll_pool.step_resilient_and_fold_forced(step_batch, 32)
            for (s_id, _w), win, err in zip(step_batch, w_list, e_list, strict=True):
                if err is not None:
                    active_slots.discard(s_id)
                    continue
                if win is not None:
                    active_slots.discard(s_id)
                    c_idx, w_idx, branch, actor = slot_meta[s_id]
                    won = 1.0 if int(win) == actor else 0.0
                    cur_turn = turn_by_slot.get(s_id, chunk[c_idx].turn)
                    turn_delta = max(0, cur_turn - chunk[c_idx].turn)
                    if branch == 0:
                        chunk_wins_played[c_idx, w_idx] += won
                        chunk_counts_played[c_idx, w_idx] += 1
                        played_total_runs[c_idx] += 1
                        if won == 0.0 and turn_delta <= 1:
                            played_fast_losses[c_idx] += 1
                    else:
                        chunk_wins_alt[c_idx, w_idx] += won
                        chunk_counts_alt[c_idx, w_idx] += 1
                        alt_total_runs[c_idx] += 1
                        if won == 1.0 and turn_delta <= 2:
                            alt_fast_wins[c_idx] += 1

        # 超出步数上限仍未终局的极少数槽位，用主网公开价值收尾估计。
        if active_slots:
            rem_slots = sorted(active_slots)
            turns_info = roll_pool.slot_turns_and_actors(rem_slots)
            cur_actor_by_slot = {s: int(a) for s, (_t, a, _m) in zip(rem_slots, turns_info, strict=True)}
            evals, _ = evaluate_policy_batch(
                roll_pool,
                assets.model,
                rem_slots,
                device=assets.device,
                use_bf16=assets.use_bf16,
                greedy=True,
                return_all_legal=False,
                need_entropy=False,
            )
            for s_id, ev in evals.items():
                c_idx, w_idx, branch, actor = slot_meta[s_id]
                val = ev.v_pub if cur_actor_by_slot.get(s_id, actor) == actor else (1.0 - ev.v_pub)
                if branch == 0:
                    chunk_wins_played[c_idx, w_idx] += val
                    chunk_counts_played[c_idx, w_idx] += 1
                    played_total_runs[c_idx] += 1
                else:
                    chunk_wins_alt[c_idx, w_idx] += val
                    chunk_counts_alt[c_idx, w_idx] += 1
                    alt_total_runs[c_idx] += 1

        for c_idx in range(len(chunk)):
            q_played_w: list[float] = []
            q_alt_w: list[float] = []
            for w_idx in range(worlds_per_candidate):
                cp = int(chunk_counts_played[c_idx, w_idx])
                ca = int(chunk_counts_alt[c_idx, w_idx])
                if cp > 0 and ca > 0:
                    q_played_w.append(float(chunk_wins_played[c_idx, w_idx] / cp))
                    q_alt_w.append(float(chunk_wins_alt[c_idx, w_idx] / ca))
            out.append(
                {
                    "q_played_worlds": q_played_w,
                    "q_alt_worlds": q_alt_w,
                    "alt_win_within_2_turns_prob": float(alt_fast_wins[c_idx] / max(1, alt_total_runs[c_idx])),
                    "opp_win_within_1_turn_after_played_prob": float(
                        played_fast_losses[c_idx] / max(1, played_total_runs[c_idx])
                    ),
                }
            )
    return out


def mine_live_match_blunders(cfg: LiveMiningConfig) -> dict[str, Any]:
    """在本地 pv2 规则下运行真实模型对抗采样、配对多世界验证与 8 类错题残局建库

    Args:
        cfg: 本机真实挖掘演练配置。

    Returns:
        包含对局战绩、4 路弃权分布、8 类错题分布、确定性重放核验与导出路径的汇总字典。
    """
    from tcg_ai.common.assets import CONFIG_DIR
    from tcg_ai.games.riftbound.evaluation.endgame_common import (
        EndgameGenConfig,
        describe_wire_action,
        evaluate_policy_batch,
        load_endgame_assets,
        wire_key,
    )

    t_start = time.perf_counter()
    lock_path = cfg.lock_path or (CONFIG_DIR / "evaluation_lock.json")
    primary_assets = load_endgame_assets(
        EndgameGenConfig(
            lock_path=lock_path,
            weights_path=cfg.primary_weights,
            deck_source="tournament",
            device=cfg.device,
            seed=cfg.seed,
        )
    )
    opp_assets = (
        load_endgame_assets(
            EndgameGenConfig(
                lock_path=lock_path,
                weights_path=cfg.opponent_weights,
                deck_source="tournament",
                device=cfg.device,
                seed=cfg.seed + 1,
            )
        )
        if cfg.opponent_weights is not None
        else None
    )

    try:
        n_decks = len(primary_assets.deck_ids)
        n_envs = min(cfg.num_envs, max(1, cfg.num_games))
        pool = primary_assets.make_pool(n_envs, enable_privileged=True, known_to_viewer=True)
        card_ids = list(pool.card_ids)
        np_rng = np.random.default_rng(cfg.seed)

        # 配对先后手赛程：每 2 局共享同一 series_id（BO2 配对验证 85/15 series 隔离）。
        schedule: list[tuple[int, int, int, int, str, str, int]] = []
        for g_idx in range(cfg.num_games):
            pair_idx = g_idx // 2
            d0 = (pair_idx * 5) % n_decks
            d1 = (pair_idx * 11 + 3) % n_decks
            if d1 == d0 and n_decks > 1:
                d1 = (d1 + 1) % n_decks
            primary_seat = g_idx % 2
            first_seat = 0
            g_seed = ((cfg.seed + pair_idx * 1009 + g_idx * 17) * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF
            series_id = f"live_s{pair_idx:03d}_{primary_assets.deck_ids[d0]}_vs_{primary_assets.deck_ids[d1]}"
            game_id = f"{series_id}_g{g_idx % 2}"
            schedule.append((d0, d1, g_seed, first_seat, series_id, game_id, primary_seat))

        @dataclass
        class _LiveSlot:
            d0: int
            d1: int
            seed: int
            first_seat: int
            series_id: str
            game_id: str
            primary_seat: int
            action_prefix: list[list[list[int]]] = field(default_factory=list)
            step_count: int = 0
            prev_vpub: dict[int, float] = field(default_factory=dict)
            candidates: list[_MinedCandidate] = field(default_factory=list)

        active: dict[int, _LiveSlot] = {}
        cursor = 0
        games_done = 0
        primary_wins = 0
        total_frames = 0
        non_forced_frames = 0
        all_candidates: list[_MinedCandidate] = []

        t_stage1 = time.perf_counter()
        while active or cursor < len(schedule):
            resets: list[tuple[int, int, int, int]] = []
            for s_id in range(n_envs):
                if s_id not in active and cursor < len(schedule):
                    d0, d1, g_seed, f_seat, series_id, game_id, p_seat = schedule[cursor]
                    cursor += 1
                    resets.append((s_id, d0, d1, g_seed))
                    active[s_id] = _LiveSlot(
                        d0=d0,
                        d1=d1,
                        seed=g_seed,
                        first_seat=f_seat,
                        series_id=series_id,
                        game_id=game_id,
                        primary_seat=p_seat,
                    )
            if resets:
                pool.reset_slots(resets, first_seat=0)

            info = pool.active_actors()
            live_slots = [int(s) for s in info["slot_ids"].tolist() if int(s) in active]
            if not live_slots:
                active.clear()
                continue

            turns_actors = pool.slot_turns_and_actors(live_slots)
            meta_by_slot = {
                s: (int(turn), int(actor), bool(is_main))
                for s, (turn, actor, is_main) in zip(live_slots, turns_actors, strict=True)
            }
            temps = [cfg.game_temperature if meta_by_slot[s][2] else 0.0 for s in live_slots]

            primary_evals, p_errs = evaluate_policy_batch(
                pool,
                primary_assets.model,
                live_slots,
                device=primary_assets.device,
                use_bf16=primary_assets.use_bf16,
                greedy=False,
                temperatures=temps,
                rng=np_rng,
                return_all_legal=True,
                need_entropy=True,
            )
            opp_evals: dict[int, Any] = {}
            if opp_assets is not None:
                opp_evals, o_errs = evaluate_policy_batch(
                    pool,
                    opp_assets.model,
                    live_slots,
                    device=opp_assets.device,
                    use_bf16=opp_assets.use_bf16,
                    greedy=False,
                    temperatures=temps,
                    rng=np_rng,
                    return_all_legal=True,
                    need_entropy=True,
                )
                p_errs |= o_errs

            for es in p_errs:
                active.pop(es, None)

            # 提前收集需要捕获快照与特征的高价值初筛槽位。
            step_actions: list[tuple[int, list[list[int]]]] = []
            probe_slots: list[int] = []
            probe_choice: dict[
                int, tuple[list[list[int]], list[list[int]], float, float, float, float, float, float]
            ] = {}

            for s_id in live_slots:
                if s_id not in active or s_id not in primary_evals:
                    continue
                tr = active[s_id]
                turn, actor, is_main = meta_by_slot[s_id]
                p_ev = primary_evals[s_id]
                o_ev = opp_evals.get(s_id, p_ev)
                acting_primary = (actor == tr.primary_seat) or (opp_assets is None)
                actor_ev = p_ev if acting_primary else o_ev
                judge_ev = o_ev if acting_primary else p_ev

                played_wire = actor_ev.chosen_wire
                step_actions.append((s_id, played_wire))
                total_frames += 1

                if actor_ev.is_forced or len(actor_ev.legal_wires) < 2:
                    continue
                non_forced_frames += 1

                # 选择最强的不同备选动作：优先评委模型首推，其次行动模型 Top-2（或贪心首推）。
                played_k = wire_key(played_wire)
                alt_wire: list[list[int]] | None = None
                if wire_key(judge_ev.greedy_wire) != played_k:
                    alt_wire = judge_ev.greedy_wire
                elif wire_key(actor_ev.greedy_wire) != played_k:
                    alt_wire = actor_ev.greedy_wire
                else:
                    order = np.argsort(np.asarray(actor_ev.probs, dtype=np.float64))[::-1]
                    for idx in order:
                        cand_w = actor_ev.legal_wires[int(idx)]
                        if wire_key(cand_w) != played_k:
                            alt_wire = cand_w
                            break
                if alt_wire is None:
                    continue

                if not is_main and not cfg.include_mulligan_candidates:
                    continue

                # 初筛打分：先剔除极度一边倒垃圾时间（v_pub < 0.12 或 > 0.88），聚焦焦灼关键决策帧。
                disagree = wire_key(p_ev.greedy_wire) != wire_key(o_ev.greedy_wire)
                prev_v = tr.prev_vpub.get(actor)
                v_swing = abs(p_ev.v_pub - prev_v) if prev_v is not None else 0.0
                tr.prev_vpub[actor] = p_ev.v_pub
                if is_main and not (0.12 <= p_ev.v_pub <= 0.88):
                    continue

                p_prob = 0.0
                a_prob = 0.0
                alt_k = wire_key(alt_wire)
                for lw, pr in zip(p_ev.legal_wires, p_ev.probs, strict=True):
                    lk = wire_key(lw)
                    if lk == played_k:
                        p_prob = float(pr)
                    if lk == alt_k:
                        a_prob = float(pr)

                tension = 1.0 - abs(p_ev.v_pub - 0.5) * 2.0
                priority = (
                    (2.5 if disagree else 0.0)
                    + 4.0 * min(v_swing, 0.35)
                    + 1.0 * min(actor_ev.entropy, 2.0)
                    + 1.8 * max(0.0, tension)
                    + (0.8 if (not is_main and disagree) else 0.0)
                    + (0.6 if turn >= 4 else 0.0)
                )
                if priority >= 2.6:
                    probe_slots.append(s_id)
                    probe_choice[s_id] = (
                        played_wire,
                        alt_wire,
                        p_ev.v_pub,
                        o_ev.v_pub,
                        actor_ev.entropy,
                        p_prob,
                        a_prob,
                        priority,
                    )

            if probe_slots:
                metrics_list = pool.endgame_metrics_for_slots(
                    probe_slots,
                    compute_fingerprints=True,
                    compute_legal_count=False,
                )
                metrics_map = {int(m["slot_id"]): m for m in metrics_list}
                main_probes = [s for s in probe_slots if meta_by_slot[s][2]]
                all_pass_map: dict[int, dict[str, Any]] = {}
                if main_probes:
                    ap = pool.all_pass_outcomes_for_slots(main_probes, 16)
                    for idx, s_val in enumerate(ap["slot_ids"].tolist()):
                        all_pass_map[int(s_val)] = {
                            "status": int(ap["status"][idx]),
                            "opp_lethal": bool(ap["opp_lethal"][idx]),
                            "own_lethal": bool(ap["own_lethal"][idx]),
                            "provably_lost_public": bool(ap["provably_lost_public"][idx]),
                            "score_swing": float(ap["score_swing"][idx]),
                        }

                # 批量拉取 trans28 与公开观察以标注可读动作名。
                trans_batch = pool.observe_and_legal_batch(probe_slots, limit=4096)
                m_slot_to_idx = {int(s): idx for idx, s in enumerate(trans_batch["model_slots"].tolist())}
                frame_offs = trans_batch["frame_offsets"]
                path_syms = trans_batch["sequences"]["symbols"]
                path_offs = trans_batch["sequences"]["offsets"]
                trans_feat = trans_batch.get("transition_feat")
                trans_valid = trans_batch.get("trans_valid")
                obs_by_slot = {s: pool.observe_for_slots([s]) for s in probe_slots}

                for s_id in probe_slots:
                    tr = active[s_id]
                    turn, actor, is_main = meta_by_slot[s_id]
                    played_wire, alt_wire, v_pri, v_opp, ent, p_prob, a_prob, prio = probe_choice[s_id]
                    m = metrics_map[s_id]
                    snap_bytes = bytes(pool.save_snapshot(s_id)) if is_main else None

                    played_t28: list[float] | None = None
                    alt_t28: list[float] | None = None
                    if s_id in m_slot_to_idx and trans_feat is not None and trans_valid is not None:
                        f_i = m_slot_to_idx[s_id]
                        if bool(trans_valid[f_i]):
                            st = int(frame_offs[f_i])
                            en = int(frame_offs[f_i + 1])
                            pk = wire_key(played_wire)
                            ak = wire_key(alt_wire)
                            for p_idx in range(st, en):
                                pw = path_syms[int(path_offs[p_idx]) : int(path_offs[p_idx + 1])].tolist()
                                wk = wire_key(pw)
                                if wk == pk:
                                    played_t28 = [float(x) for x in trans_feat[p_idx].tolist()]
                                if wk == ak:
                                    alt_t28 = [float(x) for x in trans_feat[p_idx].tolist()]

                    obs_single = obs_by_slot[s_id]
                    played_desc = describe_wire_action(obs_single, played_wire, card_ids)
                    alt_desc = describe_wire_action(obs_single, alt_wire, card_ids)

                    # 跳过几乎不影响胜负的纯基本符文二选一微调帧，集中算力在关键博弈决策上。
                    if (
                        str(m["phase_tag"]) == "choice"
                        and played_desc.startswith("ChooseSet ")
                        and "-rune(" in played_desc
                        and alt_desc.startswith("ChooseSet ")
                        and "-rune(" in alt_desc
                    ):
                        continue

                    # 对高危窗口额外加分（赛点/交锋/连锁）。
                    window_bonus = 0.0
                    if int(m["min_points_to_win"]) <= 2:
                        window_bonus += 1.5
                    if bool(m["is_chain_window"]) or bool(m["is_showdown"]):
                        window_bonus += 1.2

                    tr.candidates.append(
                        _MinedCandidate(
                            game_id=tr.game_id,
                            series_id=tr.series_id,
                            deck0=primary_assets.deck_ids[tr.d0],
                            deck1=primary_assets.deck_ids[tr.d1],
                            deck0_idx=tr.d0,
                            deck1_idx=tr.d1,
                            seed=tr.seed,
                            first_seat=tr.first_seat,
                            turn=turn,
                            step=tr.step_count,
                            actor=actor,
                            actor_label="primary" if actor == tr.primary_seat else "opponent",
                            phase_tag=str(m["phase_tag"]),
                            action_prefix=[list(w) for w in tr.action_prefix],
                            played_wire=played_wire,
                            alt_wire=alt_wire,
                            played_desc=played_desc,
                            alt_desc=alt_desc,
                            v_pub_primary=v_pri,
                            v_pub_alt=v_opp,
                            entropy=ent,
                            played_prob=p_prob,
                            alt_prob=a_prob,
                            played_trans28=played_t28,
                            alt_trans28=alt_t28,
                            metrics=m,
                            all_pass=all_pass_map.get(s_id),
                            snapshot_bytes=snap_bytes,
                            priority=prio + window_bonus,
                        )
                    )

            # 精确步进并完整记录 action_prefix（保证从 Turn 0 100% 确定性重放）。
            winners = pool.step(step_actions)
            for (s_id, wire), win in zip(step_actions, winners, strict=True):
                tr = active[s_id]
                tr.action_prefix.append(wire)
                tr.step_count += 1
                if win is not None or tr.step_count >= 420:
                    games_done += 1
                    if win is not None and int(win) == tr.primary_seat:
                        primary_wins += 1
                    # 每局按初筛优先级与回合间隔挑 Top-K 候选送入多世界配对验证。
                    picked_game: list[_MinedCandidate] = []
                    for cand in sorted(tr.candidates, key=lambda c: (-c.priority, c.turn, c.step)):
                        if len(picked_game) >= cfg.max_candidates_per_game:
                            break
                        if any(c.turn == cand.turn and abs(c.step - cand.step) < 2 for c in picked_game):
                            continue
                        picked_game.append(cand)
                    all_candidates.extend(picked_game)
                    active.pop(s_id, None)

        stage1_sec = time.perf_counter() - t_stage1

        # 截断到预算上限（同时保证不同对局均匀覆盖）。
        all_candidates.sort(key=lambda c: (-c.priority, c.game_id, c.turn, c.step))
        selected_candidates = all_candidates[: cfg.max_total_candidates]

        t_stage2 = time.perf_counter()
        rollout_results = _run_paired_world_rollouts(
            primary_assets,
            selected_candidates,
            worlds_per_candidate=cfg.worlds_per_candidate,
            rollouts_per_world=cfg.rollouts_per_world,
            rollout_temperature=cfg.rollout_temperature,
            seed=cfg.seed + 777,
        )

        # Gate 3 双独立检查点一致性复核：对初筛胜率差 >= 0.08 的候选再用对手检查点跑同配对世界核验。
        secondary_map: dict[int, dict[str, Any]] = {}
        if cfg.verify_secondary_checkpoint and opp_assets is not None:
            promising_indices = [
                idx
                for idx, rr in enumerate(rollout_results)
                if rr["q_played_worlds"]
                and rr["q_alt_worlds"]
                and abs(float(np.mean(rr["q_alt_worlds"])) - float(np.mean(rr["q_played_worlds"]))) >= 0.08
            ]
            if promising_indices:
                sec_cands = [selected_candidates[i] for i in promising_indices]
                sec_results = _run_paired_world_rollouts(
                    opp_assets,
                    sec_cands,
                    worlds_per_candidate=cfg.worlds_per_candidate,
                    rollouts_per_world=1,
                    rollout_temperature=0.0,
                    seed=cfg.seed + 777,
                )
                for idx, sec_rr in zip(promising_indices, sec_results, strict=True):
                    secondary_map[idx] = sec_rr
        stage2_sec = time.perf_counter() - t_stage2

        # Stage 3：四重统计弃权判定 + 8 类战略错题分类 + 残局库入库。
        abst_cfg = AbstentionConfig(bootstrap_samples=2000, seed=cfg.seed)
        bank_records: list[EndgameBankRecord] = []
        innovation_hits = 0
        confirmed_good_plays = 0
        vpub_shrinkage_exceeded_25pp = 0

        for cand_idx, (cand, rr) in enumerate(zip(selected_candidates, rollout_results, strict=True)):
            q_played = rr["q_played_worlds"]
            q_alt = rr["q_alt_worlds"]
            if not q_played or not q_alt:
                continue

            sec_rr = secondary_map.get(cand_idx)
            sec_q_alt = sec_rr["q_alt_worlds"] if sec_rr and sec_rr["q_alt_worlds"] else None
            sec_q_played = sec_rr["q_played_worlds"] if sec_rr and sec_rr["q_played_worlds"] else None

            m = cand.metrics
            ap = cand.all_pass or {}
            played_verb = _wire_first_verb(cand.played_wire)
            best_verb = _wire_first_verb(cand.alt_wire)
            legend_pair = f"{cand.deck0}_vs_{cand.deck1}"
            fp = str(m.get("public_board_fingerprint") or "")
            if not fp:
                fp = f"mull_{hashlib.sha256(f'{cand.game_id}:{cand.step}'.encode()).hexdigest()[:24]}"

            # 从 trans28[25]（战场介入）与动词提取战场投入信号。
            played_crossed = (cand.played_trans28[25] > 0.0) if cand.played_trans28 else False
            alt_crossed = (cand.alt_trans28[25] > 0.0) if cand.alt_trans28 else False
            played_commits = 1 if (played_crossed or played_verb in (VERB_MOVE, VERB_ATTACK)) else 0
            best_commits = 1 if (alt_crossed or best_verb in (VERB_MOVE, VERB_ATTACK)) else 0

            mean_alt = float(np.mean(q_alt))
            mean_played = float(np.mean(q_played))
            if abs(max(mean_alt, mean_played) - cand.v_pub_primary) > 0.25:
                vpub_shrinkage_exceeded_25pp += 1

            # 统计弃权 Gate 3 采用双独立检查点一致性（u13723 vs M1*）核验，
            # 避免因行动网络本身对漏招低估（v_pub 贴近 wp_played 或 TD 收缩）误杀真实大漏招。
            if mean_played >= mean_alt:
                good_comp = PairedWorldComparison(
                    q_best_worlds=q_played,
                    q_played_worlds=q_alt,
                    v_pub=None,
                    secondary_q_best_worlds=sec_q_played,
                    secondary_q_played_worlds=sec_q_alt,
                )
                good_rep = evaluate_abstention(good_comp, cfg=abst_cfg)
                if not good_rep.is_abstained:
                    confirmed_good_plays += 1
                good_cls = BlunderClassification(
                    snapshot=DecisionFeatureSnapshot(
                        game_id=cand.game_id,
                        series_id=cand.series_id,
                        turn=cand.turn,
                        step=cand.step,
                        actor=cand.actor,
                        phase_tag=cand.phase_tag,
                        public_board_fingerprint=fp,
                        legend_pair=legend_pair,
                    ),
                    abstention=good_rep,
                    category=None,
                    severity=BlunderSeverity.NONE,
                    eligible_for_blunder_bank=False,
                    eligible_for_rl_reset=good_rep.recommend_rl_reset and cand.phase_tag != "mulligan",
                    pool_weight=0.0,
                    diagnostic_note=(
                        "实际动作经多世界验证显著优于备选动作（确认正确决策，非错题）。"
                        if not good_rep.is_abstained
                        else good_rep.reason_zh
                    ),
                )
                rec = record_from_classification(
                    good_cls,
                    pack_sha256=primary_assets.pack_sha256,
                    deck0=cand.deck0,
                    deck1=cand.deck1,
                    seed=cand.seed,
                    first_seat=cand.first_seat,
                    action_prefix=cand.action_prefix,
                    played_action_path=cand.played_wire,
                    best_action_path=cand.played_wire if not good_rep.is_abstained else cand.alt_wire,
                    source="selfplay",
                    v_pub=cand.v_pub_primary,
                    played_action_desc=cand.played_desc,
                    best_action_desc=cand.played_desc if not good_rep.is_abstained else cand.alt_desc,
                    snapshot_bytes=cand.snapshot_bytes,
                    extra={
                        "actor_model": cand.actor_label,
                        "decision_outcome": "confirmed_good_play" if not good_rep.is_abstained else "abstained",
                        "primary_weights": cfg.primary_weights.name,
                        "opponent_weights": (
                            cfg.opponent_weights.name if cfg.opponent_weights else cfg.primary_weights.name
                        ),
                        "worlds": len(q_played),
                        "rollouts_per_world": cfg.rollouts_per_world,
                        "secondary_checked": sec_q_alt is not None,
                        "v_pub_opp": round(cand.v_pub_alt, 4),
                        "v_pub_best_gap": round(abs(mean_played - cand.v_pub_primary), 4),
                        "entropy": round(cand.entropy, 4),
                        "played_prob": round(cand.played_prob, 4),
                        "alt_prob": round(cand.alt_prob, 4),
                    },
                )
                bank_records.append(rec)
                continue

            # Rust endgame.rs 中 SessionPhase::Move 归类为 choice；涉及移动目标切换时同步映射为主阶段便于错题归类。
            effective_phase = (
                "main"
                if (cand.phase_tag == "choice" and played_verb == VERB_MOVE and best_verb == VERB_MOVE)
                else cand.phase_tag
            )
            snap = DecisionFeatureSnapshot(
                game_id=cand.game_id,
                series_id=cand.series_id,
                turn=cand.turn,
                step=cand.step,
                actor=cand.actor,
                phase_tag=effective_phase,
                public_board_fingerprint=fp,
                legend_pair=legend_pair,
                points_to_win_actor=int(m.get("points_to_win_actor", 8)),
                points_to_win_opp=int(m.get("points_to_win_opp", 8)),
                occupied_battlefields=int(m.get("occupied_battlefields", 0)),
                contested_battlefields=int(m.get("contested_battlefields", 0)),
                concealed_count=int(m.get("concealed_count", 0)),
                is_chain_window=bool(m.get("is_chain_window", False)),
                is_showdown=bool(m.get("is_showdown", False)),
                actor_available_resources=int(m.get("actor_available_resources", 0)),
                opp_available_resources=int(m.get("opp_available_resources", 0)),
                played_verb=played_verb,
                best_verb=best_verb,
                played_trans28=cand.played_trans28,
                best_trans28=cand.alt_trans28,
                all_pass_own_lethal=bool(ap.get("own_lethal", False)),
                all_pass_opp_lethal=bool(ap.get("opp_lethal", False)),
                all_pass_provably_lost=bool(ap.get("provably_lost_public", False)),
                best_win_within_2_turns_prob=float(rr["alt_win_within_2_turns_prob"]),
                opp_win_within_1_turn_after_played_prob=float(rr["opp_win_within_1_turn_after_played_prob"]),
                played_commits_to_battlefield=played_commits,
                best_commits_to_battlefield=best_commits,
                uses_rune_recycle_or_ramp=(played_verb == VERB_RESOURCE_RECYCLE or best_verb == VERB_RESOURCE_RECYCLE),
                ai_prob_for_human_action=cand.alt_prob,
            )
            comp = PairedWorldComparison(
                q_best_worlds=q_alt,
                q_played_worlds=q_played,
                v_pub=None,
                secondary_q_best_worlds=sec_q_alt,
                secondary_q_played_worlds=sec_q_played,
            )
            cls_res = classify_strategic_blunder(snap, comp, abstention_cfg=abst_cfg)

            # 反确认偏误检查：备选动作主网先验极低却在配对世界显著反超。
            innov_comp = PairedWorldComparison(
                q_best_worlds=q_alt,
                q_played_worlds=q_played,
                v_pub=cand.v_pub_primary,
                secondary_q_best_worlds=sec_q_alt,
                secondary_q_played_worlds=sec_q_played,
            )
            innov = evaluate_human_innovation_slice(
                cand.alt_prob,
                innov_comp,
                abstention_cfg=abst_cfg,
            )
            if innov.is_human_innovation:
                innovation_hits += 1

            rec = record_from_classification(
                cls_res,
                pack_sha256=primary_assets.pack_sha256,
                deck0=cand.deck0,
                deck1=cand.deck1,
                seed=cand.seed,
                first_seat=cand.first_seat,
                action_prefix=cand.action_prefix,
                played_action_path=cand.played_wire,
                best_action_path=cand.alt_wire,
                source="selfplay",
                v_pub=cand.v_pub_primary,
                played_action_desc=cand.played_desc,
                best_action_desc=cand.alt_desc,
                snapshot_bytes=cand.snapshot_bytes,
                is_human_innovation=innov.is_human_innovation,
                extra={
                    "actor_model": cand.actor_label,
                    "raw_phase_tag": cand.phase_tag,
                    "decision_outcome": (
                        "abstained"
                        if cls_res.abstention.is_abstained
                        else ("blunder" if cls_res.category is not None else "minor_gap_filtered")
                    ),
                    "primary_weights": cfg.primary_weights.name,
                    "opponent_weights": cfg.opponent_weights.name if cfg.opponent_weights else cfg.primary_weights.name,
                    "worlds": len(q_played),
                    "rollouts_per_world": cfg.rollouts_per_world,
                    "secondary_checked": sec_q_alt is not None,
                    "v_pub_opp": round(cand.v_pub_alt, 4),
                    "v_pub_best_gap": round(abs(mean_alt - cand.v_pub_primary), 4),
                    "entropy": round(cand.entropy, 4),
                    "played_prob": round(cand.played_prob, 4),
                    "alt_prob": round(cand.alt_prob, 4),
                },
            )
            bank_records.append(rec)

        curriculum = EndgameBankCurriculum(bank_records)
        train_recs, holdout_recs = curriculum.split_train_holdout(trainable_only=True, check_fingerprints=True)

        # 导出标准化 JSONL 与统计汇总。
        out_dir = Path(cfg.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        all_jsonl = export_jsonl(out_dir / "mined_all_evaluated.jsonl", curriculum.all_records)
        trainable_jsonl = export_jsonl(out_dir / "mined_trainable.jsonl", curriculum.trainable_records)
        train_jsonl = export_jsonl(out_dir / "mined_train.jsonl", train_recs)
        holdout_jsonl = export_jsonl(out_dir / "mined_holdout.jsonl", holdout_recs)

        # 对全部可训练错题残局逐条执行从 Turn 0 开始的确定性重放核验。
        replay_checks: list[dict[str, Any]] = []
        replay_passed = 0
        if cfg.verify_replay and curriculum.trainable_records:
            verify_pool = primary_assets.make_pool(1, enable_privileged=True, known_to_viewer=True)
            for rec in curriculum.trainable_records:
                chk = verify_record_replay(verify_pool, rec, slot=0)
                replay_checks.append(chk)
                if chk["replayed_ok"]:
                    replay_passed += 1

        total_sec = time.perf_counter() - t_start
        bank_summary = curriculum.summary()
        report = {
            "config": {
                "primary_weights": str(cfg.primary_weights),
                "opponent_weights": str(cfg.opponent_weights) if cfg.opponent_weights else None,
                "num_games": cfg.num_games,
                "worlds_per_candidate": cfg.worlds_per_candidate,
                "rollouts_per_world": cfg.rollouts_per_world,
                "max_total_candidates": cfg.max_total_candidates,
                "seed": cfg.seed,
            },
            "match_stats": {
                "games_completed": games_done,
                "primary_wins": primary_wins,
                "primary_winrate": round(primary_wins / max(1, games_done), 4),
                "total_frames_scanned": total_frames,
                "non_forced_frames": non_forced_frames,
                "candidates_screened": len(all_candidates),
                "candidates_rollout_verified": len(selected_candidates),
                "secondary_checkpoint_verified": len(secondary_map),
                "confirmed_good_plays": confirmed_good_plays,
                "vpub_shrinkage_exceeded_25pp": vpub_shrinkage_exceeded_25pp,
                "innovation_blindspot_hits": innovation_hits,
            },
            "timing_seconds": {
                "stage1_selfplay_screening": round(stage1_sec, 2),
                "stage2_paired_world_rollouts": round(stage2_sec, 2),
                "total": round(total_sec, 2),
            },
            "bank_summary": bank_summary,
            "replay_verification": {
                "checked": len(replay_checks),
                "passed": replay_passed,
                "pass_rate": round(replay_passed / len(replay_checks), 4) if replay_checks else 1.0,
            },
            "outputs": {
                "all_evaluated_jsonl": str(all_jsonl),
                "trainable_jsonl": str(trainable_jsonl),
                "train_jsonl": str(train_jsonl),
                "holdout_jsonl": str(holdout_jsonl),
            },
        }
        (out_dir / "mining_summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return report
    finally:
        primary_assets.close()
        if opp_assets is not None:
            opp_assets.close()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="符文战场 8 类错题残局库实局挖掘与重放验证工具")
    parser.add_argument("--primary-weights", type=Path, required=True, help="主模型 .inference.safetensors 路径")
    parser.add_argument("--opponent-weights", type=Path, default=None, help="对手模型路径（可选）")
    parser.add_argument("--lock-path", type=Path, default=None, help="evaluation_lock.json 路径")
    parser.add_argument("--out-dir", type=Path, required=True, help="导出目录（建议放入 scratch）")
    parser.add_argument("--num-games", type=int, default=24, help="采样实局数量")
    parser.add_argument("--num-envs", type=int, default=24, help="并发环境槽数")
    parser.add_argument("--worlds", type=int, default=12, help="每候选 CRN 配对世界数 W")
    parser.add_argument("--rollouts-per-world", type=int, default=1, help="每世界续演次数 R")
    parser.add_argument("--max-candidates-per-game", type=int, default=3, help="单局最多送检候选数")
    parser.add_argument("--max-total-candidates", type=int, default=44, help="整轮最多多世界验证候选数")
    parser.add_argument("--no-secondary-check", action="store_true", help="跳过双检查点一致复核")
    parser.add_argument("--seed", type=int, default=20261225, help="确定性随机种子")
    parser.add_argument("--device", type=str, default="auto", help="推理设备 auto/cuda/cpu")
    parser.add_argument("--no-verify-replay", action="store_true", help="跳过 Turn 0 重放核验")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：运行本机真实对局错题挖掘并打印 JSON 战报摘要"""
    args = _build_arg_parser().parse_args(argv)
    cfg = LiveMiningConfig(
        primary_weights=args.primary_weights,
        opponent_weights=args.opponent_weights,
        lock_path=args.lock_path,
        out_dir=args.out_dir,
        num_games=args.num_games,
        num_envs=args.num_envs,
        worlds_per_candidate=args.worlds,
        rollouts_per_world=args.rollouts_per_world,
        max_candidates_per_game=args.max_candidates_per_game,
        max_total_candidates=args.max_total_candidates,
        verify_secondary_checkpoint=not args.no_secondary_check,
        verify_replay=not args.no_verify_replay,
        seed=args.seed,
        device=args.device,
    )
    report = mine_live_match_blunders(cfg)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
