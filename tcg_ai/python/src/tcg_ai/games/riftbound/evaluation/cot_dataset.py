"""V8.5 真实对局/回放轨迹 → `CoTBatch` 离线监督数据集构建器与 `.pt` 快照工具。

本模块负责打通 `Feat4EnvPool(enable_privileged=True, enable_transition=True)` 采集帧
及 ArenaBar 人类重放帧到 `CoTTrainer.fit(train_batches, val_batches)` 的最后一公里：
1. 从特权暗区特征（对齐 Rust `privileged.rs` 20 列 ABI 或卡牌字典回退）与同局后续轨迹
   自动推导 10 维 `[OPP_READ]` 威胁真值（6 维即时手牌/盖伏 + 4 维未来回溯响应/反转/抢分）；
2. 按公开赛点距、进攻意图与回合末剩余可用资源自动生成 6 类 `[STANCE]` 与 4 档 `[RESERVE]` 弱标签；
3. 从同局真实后续步抽取 4 槽 2 层 `[BRANCH_PLAN]` 目标（`ROOT_STEP`、`IF_OPP_PASS_1/2`、
   `IF_OPP_DISRUPTS`），对未观测到的反事实分支严格置位 `plan_step_mask=0.0` 防噪声污染，
   并完整透传 `abstained` 弃权掩码；
4. 提供 `series` / 整局级 80/20 零泄漏切分与纯张量安全（`weights_only=True` 兼容）的 `.pt` 快照读写。
"""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from tcg_ai.common.features.actions import PackedPaths
from tcg_ai.common.features.batch import (
    FEAT4_COLUMNS,
    TokenBatch,
    WorldBatch,
    adapt_batch,
)
from tcg_ai.common.models.config import FEAT4_ABI_VERSION, V4ModelConfig
from tcg_ai.common.models.cot_v8 import (
    NUM_OPP_THREAT_DIMS,
    OPP_THREAT_NAMES,
    PLAN_SLOTS,
    RESERVE_BUCKETS,
    PlanBranchSlot,
    PlanVerb,
    StanceKind,
)
from tcg_ai.common.training.cot_trainer import CoTBatch

COT_DATASET_SNAPSHOT_VERSION = "cot_v8_dataset_snapshot.v1"

# 稳定 `feat4` 全局与玩家头列索引（严格对齐 `common.features.batch.FEAT4_COLUMNS`）。
_G_TURN = FEAT4_COLUMNS["global"].index("turn")
_G_IS_MY_TURN = FEAT4_COLUMNS["global"].index("is_my_turn")
_G_WINDOW_TYPE = FEAT4_COLUMNS["global"].index("window_type")
_G_CHAIN_LEN = FEAT4_COLUMNS["global"].index("chain_len")
_G_SHOWDOWN_SITE = FEAT4_COLUMNS["global"].index("showdown_site")
_G_IS_CHAIN_WINDOW = FEAT4_COLUMNS["global"].index("is_chain_window")

_P_SCORE = FEAT4_COLUMNS["global_player"].index("score")
_P_DIST_TO_WIN = FEAT4_COLUMNS["global_player"].index("distance_to_win")
_P_AVAIL_RES = FEAT4_COLUMNS["global_player"].index("available_resources")
_P_CONCEALED = FEAT4_COLUMNS["global_player"].index("concealed_count")

_E_IS_OWN = FEAT4_COLUMNS["entity_dyn"].index("is_own")
_E_IS_RESOURCE = FEAT4_COLUMNS["entity_dyn"].index("is_resource_card")
_E_ZONE_KIND = FEAT4_COLUMNS["entity_dyn"].index("zone_kind")

# Rust `privileged.rs` 20 维 `priv_feat` 列索引契约。
_PRIV_KIND_OPP_HAND = 0
_PRIV_KIND_OPP_CONCEALED = 2
_PRIV_ENERGY_NORM = 8
_PRIV_MIGHT_NORM = 10
_PRIV_CAN_AFFORD = 11
_PRIV_IS_UNIT = 15
_PRIV_IS_SPELL = 16
_PRIV_IS_REACTION = 18
_PRIV_IS_HIDDEN = 19

# 对齐 `feat4` 稳定动词编号（与 `error_miner.py` 保持一致）。
_VERB_STOP = 0
_VERB_PASS = 1
_VERB_END_TURN = 2
_VERB_PLAY = 5
_VERB_PLAY_ALT1 = 6
_VERB_PLAY_ALT2 = 7
_VERB_HIDE_OR_SET = 8
_VERB_REVEAL_OR_FLIP = 9
_VERB_MOVE = 10
_VERB_ATTACK = 11
_VERB_BLOCK = 12
_VERB_EQUIP_OR_ATTACH = 13
_VERB_ACTIVATE1 = 15
_VERB_ACTIVATE2 = 16
_VERB_ACTIVATE3 = 17
_VERB_RESOURCE_RECYCLE = 19

_PASSIVE_WIRE_VERBS = frozenset({_VERB_STOP, _VERB_PASS, _VERB_END_TURN})
_PLAY_WIRE_VERBS = frozenset({_VERB_PLAY, _VERB_PLAY_ALT1, _VERB_PLAY_ALT2})
_MOVE_WIRE_VERBS = frozenset({_VERB_MOVE, _VERB_ATTACK, _VERB_BLOCK})
_ACTIVATE_WIRE_VERBS = frozenset({_VERB_EQUIP_OR_ATTACH, _VERB_ACTIVATE1, _VERB_ACTIVATE2, _VERB_ACTIVATE3})

_SHOWDOWN_WINDOWS = frozenset({1, 2, 3})

# `feat4` 19 张核心表按偏移类型分组，用于单帧观察安全拼接。
_TOKEN_INDEXED_TABLES = (
    "history_event",
    "quotes",
    "activation_quotes",
    "cost_modifiers",
    "already_selected_order",
    "produced_energy",
)
_FRAME_INDEXED_TABLES = (
    "ordered_targets",
    "opp_pool",
    "known_deck_positions",
    "revealed_faces",
)


@dataclass(frozen=True)
class CoTEpisodeFrame:
    """单局轨迹中的单个决策帧输入（兼容 `Feat4EnvPool` 实采帧与 ArenaBar 重放帧）

    Attributes:
        obs: 单帧公开 `feat4` 观察字典（可直接为顶层缓冲或含 `observation` 键）。
        sequences: 当前帧合法完整规范路径 CSR（`symbols`, `offsets`）。
        masks: 当前帧逐符号合法掩码 CSR（`symbols`, `offsets`）。
        actor: 当前行动席位编号（`0` 或 `1`）。
        turn: 当前对局回合号。
        chosen_cand_idx: 本局实际执行的候选路径下标（位于 `[0, K)`）。
        transition_feat: 可选 `trans28.v1` 候选前向摘要 `[K, 28]`。
        trans_valid: 该帧 `trans28.v1` 是否有效。
        priv_feat: 可选特权暗区特征 `[P, 20]`（严格对齐 `privileged.rs`）。
        priv_mask: 可选特权暗区有效槽位掩码 `[P]`。
        opp_hand_cards: 可选对手暗手卡牌元数据字典列表（ArenaBar 重放回退入口）。
        opp_concealed_cards: 可选对手盖伏卡牌元数据字典列表（ArenaBar 重放回退入口）。
        teacher_act_probs: 可选软策略教师分布 `[K]`；缺失时按 `chosen_cand_idx` 构造平滑分布。
        value_target: 可选公开胜率监督目标 `[0, 1]`；缺失时按整局胜负 `winner` 自动填充。
        abstained: 上游多世界不确定度弃权标记（透传至 `CoTBatch.abstained`）。
        end_of_turn_open_resources: 可选显式回合末剩余可用资源数覆写。
        explicit_opp_threats: 可选预计算 10 维威胁标签 `[10]`（覆盖自动推导）。
        explicit_counterfactual: 可选成对反事实分支监督字典（含 `opp_read`、`stance`、
            `reserve`、`plan_verbs`、`plan_ptrs`、`act_probs`、`value_target`）。
    """

    obs: Mapping[str, Any]
    sequences: PackedPaths
    masks: PackedPaths
    actor: int
    turn: int
    chosen_cand_idx: int
    transition_feat: np.ndarray | None = None
    trans_valid: bool = True
    priv_feat: np.ndarray | None = None
    priv_mask: np.ndarray | None = None
    opp_hand_cards: Sequence[Mapping[str, Any]] | None = None
    opp_concealed_cards: Sequence[Mapping[str, Any]] | None = None
    teacher_act_probs: np.ndarray | None = None
    value_target: float | None = None
    abstained: bool = False
    end_of_turn_open_resources: int | None = None
    explicit_opp_threats: np.ndarray | None = None
    explicit_counterfactual: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class CoTEpisode:
    """整局有序决策轨迹，作为 `series`/整局级零泄漏切分与未来回溯标注的最小单元

    Attributes:
        episode_id: 整局唯一标识。
        frames: 按时间升序排列的决策帧序列。
        series_id: 所属对局系列/配对种子标识（相同 `series_id` 永不跨训练/验证集切分）。
        winner: 整局胜者席位（`0`、`1`，平局或未知为 `None`）。
        metadata: 可选附加对局元数据（卡组名、开闭表模式等）。
    """

    episode_id: str
    frames: Sequence[CoTEpisodeFrame]
    series_id: str | None = None
    winner: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def effective_series_id(self) -> str:
        """返回用于零泄漏分组的规范 `series_id`（缺省回退至 `episode_id`）"""
        if self.series_id is not None and str(self.series_id).strip():
            return str(self.series_id).strip()
        return self.episode_id


@dataclass(frozen=True)
class CoTDatasetConfig:
    """`CoTBatch` 离线数据集构建与切分配置

    Attributes:
        batch_size: 每个 `CoTBatch` 包含的帧数上限。
        val_ratio: `series`/整局级验证切分占比，必须位于 `(0, 1)`。
        seed: 确定性切分与批内洗牌种子。
        device: 构造 `WorldBatch` 与标签张量的目标设备。
        label_smoothing: 仅含实际执行动作下标时的轻量动作标签平滑系数。
        min_candidates: 保留样本的最小合法候选动作数（默认 `2` 跳过单选强制帧）。
        shuffle: 是否在构建训练集批次前打乱帧序。
        drop_last: 是否丢弃末尾不足 `batch_size` 的余批。
        model_config: 可选 `V4ModelConfig`，用于 `adapt_batch` 按桶分页对齐。
    """

    batch_size: int = 32
    val_ratio: float = 0.2
    seed: int = 20261225
    device: str = "cpu"
    label_smoothing: float = 0.05
    min_candidates: int = 2
    shuffle: bool = True
    drop_last: bool = False
    model_config: V4ModelConfig | None = None

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not 0.0 < self.val_ratio < 1.0:
            raise ValueError("val_ratio must lie strictly inside (0, 1)")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError("label_smoothing must lie in [0, 1)")
        if self.min_candidates < 1:
            raise ValueError("min_candidates must be >= 1")


@dataclass(frozen=True)
class DerivedFrameLabels:
    """从单局轨迹推导出的单帧全套 V8.5 监督目标

    Attributes:
        opp_threats: 10 维对手威胁二值标签 `[10]`。
        stance: 6 类战略姿态标签（`0..5`）。
        reserve: 4 档计划留费桶标签（`0..3`）。
        plan_verbs: 4 槽条件浅树动词标签 `[4]`。
        plan_ptrs: 4 槽条件浅树指针标签 `[4]`（`-1` 表示无指针）。
        plan_step_mask: 4 槽有效监督掩码 `[4]`（未观测分支严格为 `0.0`）。
        act_teacher_probs: 帧内归一动作目标分布 `[K]`。
        value_target: 公开胜率监督目标标量 `[0, 1]`。
        abstained: 不确定度弃权布尔标记。
    """

    opp_threats: np.ndarray
    stance: int
    reserve: int
    plan_verbs: np.ndarray
    plan_ptrs: np.ndarray
    plan_step_mask: np.ndarray
    act_teacher_probs: np.ndarray
    value_target: float
    abstained: bool


@dataclass(frozen=True)
class CoTDatasetStats:
    """离线 `CoTBatch` 数据集构建质量与标签覆盖率审计摘要

    Attributes:
        num_episodes: 输入整局数。
        num_series: 唯一 `series_id` 数。
        num_frames: 最终入批的有效决策帧数。
        num_batches: 产出的 `CoTBatch` 数量。
        abstained_frames: 标记 `abstained=True` 的帧数。
        counterfactual_frames: 含成对反事实监督的帧数。
        threat_pos_rates: 10 维对手威胁正例占比映射。
        stance_counts: 6 类战略姿态样本计数映射。
        reserve_counts: 4 档留费桶样本计数映射。
        plan_slot_coverage: 4 个条件浅树槽位的有效监督掩码覆盖率。
    """

    num_episodes: int
    num_series: int
    num_frames: int
    num_batches: int
    abstained_frames: int
    counterfactual_frames: int
    threat_pos_rates: dict[str, float]
    stance_counts: dict[str, int]
    reserve_counts: dict[str, int]
    plan_slot_coverage: dict[str, float]


@dataclass(frozen=True)
class _FramePublicSummary:
    """内部使用的单帧公开盘面与动作摘要"""

    actor: int
    turn: int
    is_my_turn: bool
    is_showdown: bool
    is_chain_window: bool
    own_score: int
    opp_score: int
    own_dist_to_win: int
    opp_dist_to_win: int
    own_avail_res: int
    opp_avail_res: int
    opp_concealed: int
    own_board_units: int
    num_cands: int
    chosen_wire_verb: int
    chosen_ptr: int
    is_passive: bool


def _unwrap_obs(obs: Mapping[str, Any]) -> Mapping[str, Any]:
    """兼容顶层 `feat4` 字典与包裹在 `observation` 键内的观察字典"""
    inner = obs.get("observation", obs)
    if inner.get("abi") != FEAT4_ABI_VERSION:
        raise ValueError(f"expected feat4 observation with abi={FEAT4_ABI_VERSION!r}")
    return inner


def _candidate_path(sequences: PackedPaths, cand_idx: int) -> np.ndarray:
    """按候选下标从 CSR `PackedPaths` 取出单条规范路径 `[L, 4]`"""
    offsets = np.asarray(sequences["offsets"], dtype=np.int64)
    num_cands = len(offsets) - 1
    if cand_idx < 0 or cand_idx >= num_cands:
        raise ValueError(f"chosen_cand_idx {cand_idx} out of bounds for {num_cands} candidates")
    syms = np.asarray(sequences["symbols"], dtype=np.int64)
    a, z = int(offsets[cand_idx]), int(offsets[cand_idx + 1])
    return syms[a:z]


def _extract_wire_verb_and_ptr(path: np.ndarray) -> tuple[int, int]:
    """从规范路径 `[L, 4]` 提取主动作动词与首个实体指针（无指针返回 `-1`）"""
    verb = _VERB_STOP
    ptr = -1
    for row in path:
        kind, value = int(row[0]), int(row[1])
        if kind == 0 and verb == _VERB_STOP:
            verb = value
        elif kind == 1 and ptr < 0:
            ptr = value
    return verb, ptr


def wire_path_to_plan_step(
    path: np.ndarray | Sequence[Sequence[int]],
    *,
    reserve_bucket: int = 0,
) -> tuple[int, int]:
    """将 `feat4` 规范动作路径映射为条件浅树 `(PlanVerb, entity_ptr)` 符号对

    Args:
        path: 单条动作路径符号数组 `[L, 4]`（每行 `[kind, value, viewer, request]`）。
        reserve_bucket: 当前或回合末留费桶（`0..3`），用于区分主动结束与留费转守。

    Returns:
        `(plan_verb_id, entity_ptr)`，无指针时 `entity_ptr == -1`。
    """
    arr = np.asarray(path, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        return int(PlanVerb.END_PLAN), -1
    verb, ptr = _extract_wire_verb_and_ptr(arr)
    if verb in _PLAY_WIRE_VERBS:
        return int(PlanVerb.PLAY), ptr
    if verb in _MOVE_WIRE_VERBS:
        return int(PlanVerb.MOVE), ptr
    if verb in _ACTIVATE_WIRE_VERBS:
        return int(PlanVerb.ACTIVATE), ptr
    if verb == _VERB_REVEAL_OR_FLIP:
        return int(PlanVerb.REVEAL_FLIP), ptr
    if verb == _VERB_HIDE_OR_SET:
        return int(PlanVerb.HIDE_SET), ptr
    if verb == _VERB_PASS:
        return int(PlanVerb.PASS_BAIT), -1
    if verb == _VERB_END_TURN:
        return (int(PlanVerb.HOLD_DEFEND) if reserve_bucket >= 1 else int(PlanVerb.END_PLAN)), -1
    return int(PlanVerb.END_PLAN), -1


def _summarize_public_frame(frame: CoTEpisodeFrame) -> _FramePublicSummary:
    """从单帧 `feat4` 缓冲与执行动作提取公开盘面摘要"""
    obs = _unwrap_obs(frame.obs)
    glob = np.asarray(obs["global"], dtype=np.int64)
    players = np.asarray(obs["global_player"], dtype=np.int64)
    if glob.shape[0] != 1 or players.shape[0] != 2:
        raise ValueError("each CoTEpisodeFrame.obs must contain exactly 1 frame (global[1], global_player[2])")
    g = glob[0]
    p_own = players[0]
    p_opp = players[1]

    window_type = int(g[_G_WINDOW_TYPE])
    is_chain = bool(int(g[_G_IS_CHAIN_WINDOW]) != 0 or int(g[_G_CHAIN_LEN]) > 0)
    is_showdown = bool(window_type in _SHOWDOWN_WINDOWS or int(g[_G_SHOWDOWN_SITE]) >= 0)

    entities = np.asarray(obs["entity_dyn"], dtype=np.int64)
    # 统计己方场上非资源单位数量（用于识别交锋/连锁后是否发生单位击杀）。
    if entities.size > 0:
        is_own_ent = entities[:, _E_IS_OWN] == 1
        is_non_res = entities[:, _E_IS_RESOURCE] == 0
        # 场上/战场/基地实体均满足 `zone_kind >= 0` 且在公开实体中活跃。
        zone_active = entities[:, _E_ZONE_KIND] >= 0
        own_units = int(np.count_nonzero(is_own_ent & is_non_res & zone_active))
    else:
        own_units = 0

    offsets = np.asarray(frame.sequences["offsets"], dtype=np.int64)
    num_cands = len(offsets) - 1
    chosen_path = _candidate_path(frame.sequences, frame.chosen_cand_idx)
    chosen_verb, chosen_ptr = _extract_wire_verb_and_ptr(chosen_path)

    return _FramePublicSummary(
        actor=int(frame.actor),
        turn=int(frame.turn if frame.turn >= 0 else g[_G_TURN]),
        is_my_turn=bool(int(g[_G_IS_MY_TURN]) != 0),
        is_showdown=is_showdown,
        is_chain_window=is_chain,
        own_score=int(p_own[_P_SCORE]),
        opp_score=int(p_opp[_P_SCORE]),
        own_dist_to_win=int(p_own[_P_DIST_TO_WIN]),
        opp_dist_to_win=int(p_opp[_P_DIST_TO_WIN]),
        own_avail_res=int(p_own[_P_AVAIL_RES]),
        opp_avail_res=int(p_opp[_P_AVAIL_RES]),
        opp_concealed=int(p_opp[_P_CONCEALED]),
        own_board_units=own_units,
        num_cands=num_cands,
        chosen_wire_verb=chosen_verb,
        chosen_ptr=chosen_ptr,
        is_passive=chosen_verb in _PASSIVE_WIRE_VERBS,
    )


def derive_immediate_opp_threats(
    frame: CoTEpisodeFrame,
    *,
    opp_avail_res: int,
    is_showdown: bool,
) -> np.ndarray:
    """从特权暗区张量或重放暗手元数据推导 6 维即时对手威胁二值标签（索引 `0..5`）

    Args:
        frame: 含 `priv_feat`/`priv_mask` 或 `opp_hand_cards`/`opp_concealed_cards` 的决策帧。
        opp_avail_res: 当前对手公开可用资源数。
        is_showdown: 当前是否处于交锋/连锁窗口。

    Returns:
        长度为 6 的 `float32` 二值数组，严格对应 `OPP_THREAT_NAMES[:6]`。
    """
    out = np.zeros(6, dtype=np.float32)

    has_playable_reaction = False
    has_playable_action = False
    has_concealed_ready = False
    has_can_disrupt = False
    has_combat_swing = False
    has_high_cost_finisher = False

    if frame.priv_feat is not None:
        pf = np.asarray(frame.priv_feat, dtype=np.float32)
        if pf.ndim != 2 or pf.shape[1] < 20:
            raise ValueError(f"priv_feat must have shape [P, >=20], got {pf.shape}")
        if frame.priv_mask is not None:
            mask = np.asarray(frame.priv_mask, dtype=np.bool_).reshape(-1)
            if mask.shape[0] != pf.shape[0]:
                raise ValueError("priv_mask length mismatch with priv_feat")
        else:
            mask = np.ones(pf.shape[0], dtype=np.bool_)

        active = pf[mask]
        if active.size > 0:
            is_opp_hand = active[:, _PRIV_KIND_OPP_HAND] > 0.5
            is_opp_conc = active[:, _PRIV_KIND_OPP_CONCEALED] > 0.5
            energy = active[:, _PRIV_ENERGY_NORM] * 12.0
            might = active[:, _PRIV_MIGHT_NORM] * 12.0
            can_afford = active[:, _PRIV_CAN_AFFORD] > 0.5
            is_unit = active[:, _PRIV_IS_UNIT] > 0.5
            is_spell = active[:, _PRIV_IS_SPELL] > 0.5
            is_reaction = active[:, _PRIV_IS_REACTION] > 0.5
            is_hidden = active[:, _PRIV_IS_HIDDEN] > 0.5

            playable_react = is_opp_hand & is_reaction & can_afford
            playable_spell = is_opp_hand & is_spell & can_afford
            playable_action = playable_react | (playable_spell & (is_showdown | (energy <= 4.0)))
            conc_ready = is_opp_conc & (can_afford | is_hidden | is_reaction | (opp_avail_res >= 1))
            combat_swing = (
                playable_react
                | playable_spell
                | (is_opp_conc & can_afford)
                | (is_opp_hand & is_unit & can_afford & (might >= 4.0))
            )
            finisher = is_opp_hand & ((energy >= 5.0 - 1e-4) | (might >= 6.0 - 1e-4))

            has_playable_reaction = bool(playable_react.any())
            has_playable_action = bool(playable_action.any())
            has_concealed_ready = bool(conc_ready.any())
            has_can_disrupt = bool((playable_react | playable_spell | conc_ready).any())
            has_combat_swing = bool(combat_swing.any())
            has_high_cost_finisher = bool(finisher.any())
    else:
        for card in frame.opp_hand_cards or ():
            energy = float(card.get("energy", 0.0))
            might = float(card.get("might", 0.0))
            is_unit = bool(card.get("is_unit", False))
            is_spell = bool(card.get("is_spell", False))
            is_reaction = bool(card.get("is_reaction", False))
            is_action = bool(card.get("is_action", False))
            afford = bool(card.get("can_afford", energy <= float(opp_avail_res)))
            if is_reaction and afford:
                has_playable_reaction = True
                has_playable_action = True
                has_can_disrupt = True
                has_combat_swing = True
            if (is_action or is_spell) and afford:
                if is_showdown or is_action or energy <= 4.0:
                    has_playable_action = True
                has_can_disrupt = True
                has_combat_swing = True
            if is_unit and afford and might >= 4.0:
                has_combat_swing = True
            if energy >= 5.0 or might >= 6.0:
                has_high_cost_finisher = True

        for card in frame.opp_concealed_cards or ():
            energy = float(card.get("energy", 0.0))
            afford = bool(card.get("can_afford", energy <= float(opp_avail_res)))
            is_ready = bool(card.get("ready", afford or card.get("is_hidden", False) or opp_avail_res >= 1))
            if is_ready:
                has_concealed_ready = True
                has_can_disrupt = True
            if afford:
                has_combat_swing = True

    out[0] = float(has_playable_reaction)
    out[1] = float(has_playable_action)
    out[2] = float(has_concealed_ready)
    out[3] = float(has_can_disrupt)
    out[4] = float(has_combat_swing)
    out[5] = float(has_high_cost_finisher)
    return out


def _derive_future_opp_threats(
    idx: int,
    summaries: Sequence[_FramePublicSummary],
    winner: int | None,
) -> np.ndarray:
    """从同局 `idx` 之后的真实轨迹回溯推导 4 维未来对手威胁标签（索引 `6..9`）"""
    cur = summaries[idx]
    will_respond_window = False
    will_flip_concealed = False
    will_flip_site_or_kill = False
    next_turn_score_threat = False

    n = len(summaries)
    for j in range(idx + 1, n):
        nxt = summaries[j]
        turn_gap = nxt.turn - cur.turn
        if turn_gap > 1:
            break

        # 1) 同回合对手是否实际做出非让过响应，以及是否翻开盖伏牌。
        if turn_gap == 0 and nxt.actor != cur.actor:
            if not nxt.is_passive and nxt.chosen_wire_verb != _VERB_RESOURCE_RECYCLE:
                will_respond_window = True
            if nxt.chosen_wire_verb == _VERB_REVEAL_OR_FLIP:
                will_flip_concealed = True
        elif turn_gap == 1 and nxt.actor != cur.actor and nxt.chosen_wire_verb == _VERB_REVEAL_OR_FLIP:
            will_flip_concealed = True

        # 2) 按当前帧行动者视角读取同回合/下回合得分、单位伤亡与盖伏变化。
        if nxt.actor == cur.actor:
            if turn_gap == 0:
                if nxt.opp_concealed < cur.opp_concealed:
                    will_flip_concealed = True
                if nxt.opp_score > cur.opp_score or nxt.own_board_units < cur.own_board_units:
                    will_flip_site_or_kill = True
            if nxt.opp_score > cur.opp_score or nxt.opp_dist_to_win < cur.opp_dist_to_win:
                next_turn_score_threat = True
        else:
            # 对手视角下 `own_score` 即我方视角下的 `opp_score`。
            if turn_gap == 0 and nxt.own_score > cur.opp_score:
                will_flip_site_or_kill = True
            if nxt.own_score > cur.opp_score or nxt.own_dist_to_win < cur.opp_dist_to_win:
                next_turn_score_threat = True

    # 若对手在两回合内直接获胜，亦计入下回合抢分/致胜威胁。
    if winner is not None and winner != cur.actor:
        final_turn = summaries[-1].turn
        if final_turn - cur.turn <= 1:
            next_turn_score_threat = True

    return np.array(
        [
            float(will_respond_window),
            float(will_flip_concealed),
            float(will_flip_site_or_kill),
            float(next_turn_score_threat),
        ],
        dtype=np.float32,
    )


def _derive_reserve_bucket(
    idx: int,
    frame: CoTEpisodeFrame,
    summaries: Sequence[_FramePublicSummary],
) -> int:
    """根据同回合末实际剩余可用符文数推导 4 档 `[RESERVE]` 弱监督桶（`0 / 1 / 2 / 3+`）"""
    if frame.end_of_turn_open_resources is not None:
        return int(min(3, max(0, int(frame.end_of_turn_open_resources))))
    cur = summaries[idx]
    end_res = cur.own_avail_res
    for j in range(idx + 1, len(summaries)):
        nxt = summaries[j]
        if nxt.turn > cur.turn:
            break
        if nxt.actor == cur.actor:
            end_res = nxt.own_avail_res
    return int(min(3, max(0, end_res)))


def _derive_stance_label(
    idx: int,
    summaries: Sequence[_FramePublicSummary],
    *,
    reserve_bucket: int,
    opp_threats: np.ndarray,
    winner: int | None,
) -> int:
    """结合赛点距、进攻/试探轨迹与回合末留费推导 6 类 `[STANCE]` 弱监督标签"""
    cur = summaries[idx]

    # 检查本回合后续是否得分或继续投入。
    gained_score_this_turn = False
    later_commit_this_turn = False
    for j in range(idx + 1, len(summaries)):
        nxt = summaries[j]
        if nxt.turn > cur.turn:
            break
        if nxt.actor == cur.actor:
            if nxt.own_score > cur.own_score:
                gained_score_this_turn = True
            if nxt.chosen_wire_verb in (_PLAY_WIRE_VERBS | _MOVE_WIRE_VERBS | _ACTIVATE_WIRE_VERBS):
                later_commit_this_turn = True

    won_soon = winner is not None and winner == cur.actor and (summaries[-1].turn - cur.turn <= 1)

    if cur.own_dist_to_win <= 2 and (gained_score_this_turn or won_soon or not cur.is_passive):
        return int(StanceKind.PUSH_LETHAL)
    if cur.opp_dist_to_win <= 2:
        return int(StanceKind.DEFEND_MATCH_POINT)
    if (cur.is_showdown or cur.is_chain_window) and cur.is_passive and reserve_bucket >= 2:
        return int(StanceKind.CONCEDE_SITE_SAVE_RES)
    has_opp_pressure = bool(cur.opp_avail_res >= 2 or cur.opp_concealed > 0 or opp_threats[:4].max() > 0.5)
    if has_opp_pressure and (cur.chosen_wire_verb in {_VERB_PASS, _VERB_HIDE_OR_SET}) and later_commit_this_turn:
        return int(StanceKind.BAIT_THEN_COMMIT)
    if reserve_bucket >= 2 and (cur.is_passive or not later_commit_this_turn):
        return int(StanceKind.HOLD_AND_PROTECT)
    return int(StanceKind.TEMPO_CONTEST)


def _derive_branch_plan(
    idx: int,
    frames: Sequence[CoTEpisodeFrame],
    summaries: Sequence[_FramePublicSummary],
    *,
    reserve_bucket: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从同局后续步推导 4 槽条件浅树目标，严格屏蔽未观测分支避免噪声污染

    Returns:
        `(plan_verbs [4], plan_ptrs [4], plan_step_mask [4])`。
    """
    verbs = np.full(PLAN_SLOTS, int(PlanVerb.END_PLAN), dtype=np.int64)
    ptrs = np.full(PLAN_SLOTS, -1, dtype=np.int64)
    mask = np.zeros(PLAN_SLOTS, dtype=np.float32)

    cur = summaries[idx]
    cur_frame = frames[idx]
    root_v, root_p = wire_path_to_plan_step(
        _candidate_path(cur_frame.sequences, cur_frame.chosen_cand_idx),
        reserve_bucket=reserve_bucket,
    )
    verbs[int(PlanBranchSlot.ROOT_STEP)] = root_v
    ptrs[int(PlanBranchSlot.ROOT_STEP)] = root_p
    mask[int(PlanBranchSlot.ROOT_STEP)] = 0.0 if cur_frame.abstained else 1.0

    # 扫描同回合后续步，区分“对手未打断的主线后续步”与“对手响应反制后的应对步”。
    opp_disrupted = False
    pass_followups: list[tuple[int, int]] = []
    disrupt_followup: tuple[int, int] | None = None
    saw_turn_end = False

    for j in range(idx + 1, len(summaries)):
        nxt = summaries[j]
        if nxt.turn > cur.turn:
            saw_turn_end = True
            break
        if nxt.chosen_wire_verb == _VERB_RESOURCE_RECYCLE:
            continue
        if nxt.actor != cur.actor:
            if not nxt.is_passive:
                opp_disrupted = True
            continue
        step_v, step_p = wire_path_to_plan_step(
            _candidate_path(frames[j].sequences, frames[j].chosen_cand_idx),
            reserve_bucket=reserve_bucket,
        )
        if opp_disrupted:
            if disrupt_followup is None:
                disrupt_followup = (step_v, step_p)
                break
        elif len(pass_followups) < 2:
            pass_followups.append((step_v, step_p))

    if not cur_frame.abstained:
        if opp_disrupted:
            # 仅观测到“对手反制”分支：监督 `IF_OPP_DISRUPTS`，严格屏蔽未观测的 `IF_OPP_PASS_1/2`。
            if disrupt_followup is not None:
                verbs[int(PlanBranchSlot.IF_OPP_DISRUPTS)] = disrupt_followup[0]
                ptrs[int(PlanBranchSlot.IF_OPP_DISRUPTS)] = disrupt_followup[1]
                mask[int(PlanBranchSlot.IF_OPP_DISRUPTS)] = 1.0
        else:
            # 仅观测到“对手不响应”分支：监督 `IF_OPP_PASS_1/2`，严格屏蔽未观测的 `IF_OPP_DISRUPTS`。
            if len(pass_followups) >= 1:
                verbs[int(PlanBranchSlot.IF_OPP_PASS_1)] = pass_followups[0][0]
                ptrs[int(PlanBranchSlot.IF_OPP_PASS_1)] = pass_followups[0][1]
                mask[int(PlanBranchSlot.IF_OPP_PASS_1)] = 1.0
                if len(pass_followups) >= 2:
                    verbs[int(PlanBranchSlot.IF_OPP_PASS_2)] = pass_followups[1][0]
                    ptrs[int(PlanBranchSlot.IF_OPP_PASS_2)] = pass_followups[1][1]
                    mask[int(PlanBranchSlot.IF_OPP_PASS_2)] = 1.0
                elif saw_turn_end:
                    verbs[int(PlanBranchSlot.IF_OPP_PASS_2)] = int(PlanVerb.END_PLAN)
                    ptrs[int(PlanBranchSlot.IF_OPP_PASS_2)] = -1
                    mask[int(PlanBranchSlot.IF_OPP_PASS_2)] = 1.0
            elif saw_turn_end:
                verbs[int(PlanBranchSlot.IF_OPP_PASS_1)] = int(PlanVerb.END_PLAN)
                ptrs[int(PlanBranchSlot.IF_OPP_PASS_1)] = -1
                mask[int(PlanBranchSlot.IF_OPP_PASS_1)] = 1.0

    return verbs, ptrs, mask


def derive_episode_frame_labels(
    episode: CoTEpisode,
    *,
    label_smoothing: float = 0.05,
) -> list[DerivedFrameLabels]:
    """为单局内全部帧推导完整的 V8.5 四段式监督目标

    Args:
        episode: 完整单局决策轨迹。
        label_smoothing: 缺省软教师分布时对实际执行动作施加的平滑系数。

    Returns:
        与 `episode.frames` 等长、逐帧对齐的 `DerivedFrameLabels` 列表。
    """
    frames = episode.frames
    if not frames:
        return []
    summaries = [_summarize_public_frame(f) for f in frames]
    results: list[DerivedFrameLabels] = []

    for idx, (frame, summary) in enumerate(zip(frames, summaries, strict=True)):
        if frame.explicit_opp_threats is not None:
            threats = np.asarray(frame.explicit_opp_threats, dtype=np.float32).reshape(NUM_OPP_THREAT_DIMS)
        else:
            imm = derive_immediate_opp_threats(
                frame,
                opp_avail_res=summary.opp_avail_res,
                is_showdown=summary.is_showdown or summary.is_chain_window,
            )
            fut = _derive_future_opp_threats(idx, summaries, episode.winner)
            threats = np.concatenate((imm, fut), axis=0)

        reserve = _derive_reserve_bucket(idx, frame, summaries)
        stance = _derive_stance_label(
            idx,
            summaries,
            reserve_bucket=reserve,
            opp_threats=threats,
            winner=episode.winner,
        )
        plan_verbs, plan_ptrs, plan_mask = _derive_branch_plan(
            idx,
            frames,
            summaries,
            reserve_bucket=reserve,
        )

        # 动作监督分布。
        k = summary.num_cands
        if frame.teacher_act_probs is not None:
            act_probs = np.asarray(frame.teacher_act_probs, dtype=np.float32).reshape(-1)
            if act_probs.shape[0] != k:
                raise ValueError(f"teacher_act_probs len {act_probs.shape[0]} != {k}")
            s = float(act_probs.sum())
            act_probs = (act_probs / s) if s > 0.0 else np.full(k, 1.0 / max(k, 1), dtype=np.float32)
        else:
            if k == 1:
                act_probs = np.ones(1, dtype=np.float32)
            else:
                act_probs = np.full(k, label_smoothing / float(k - 1), dtype=np.float32)
                act_probs[frame.chosen_cand_idx] = 1.0 - label_smoothing

        # 公开胜率目标。
        if frame.value_target is not None:
            val_target = float(min(1.0, max(0.0, float(frame.value_target))))
        elif episode.winner is None:
            val_target = 0.5
        else:
            val_target = 1.0 if int(episode.winner) == summary.actor else 0.0

        results.append(
            DerivedFrameLabels(
                opp_threats=threats,
                stance=stance,
                reserve=reserve,
                plan_verbs=plan_verbs,
                plan_ptrs=plan_ptrs,
                plan_step_mask=plan_mask,
                act_teacher_probs=act_probs,
                value_target=val_target,
                abstained=bool(frame.abstained),
            )
        )
    return results


def split_cot_episodes_zero_leakage(
    episodes: Sequence[CoTEpisode],
    *,
    val_ratio: float = 0.2,
    seed: int = 20261225,
) -> tuple[list[CoTEpisode], list[CoTEpisode]]:
    """按 `series_id` / 整局粒度执行 80/20 切分并硬断言训练集与验证集零泄漏

    Args:
        episodes: 全部对局轨迹列表。
        val_ratio: 验证集 `series` 占比，必须位于 `(0, 1)`。
        seed: 确定性随机切分种子。

    Returns:
        `(train_episodes, val_episodes)` 严格互斥的对局列表。

    Raises:
        ValueError: 验证比例非法、不同 `series_id` 不足 2 个、或检测到任何跨集重叠。
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must lie strictly inside (0, 1)")
    series_order = list(dict.fromkeys(ep.effective_series_id for ep in episodes))
    if len(series_order) < 2:
        raise ValueError("zero-leakage split requires at least 2 distinct series_id / episode_id groups")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(series_order))
    n_val = max(1, min(len(series_order) - 1, int(round(len(series_order) * val_ratio))))
    val_series = {series_order[int(i)] for i in perm[:n_val]}
    train_series = {series_order[int(i)] for i in perm[n_val:]}
    if not train_series.isdisjoint(val_series):
        raise ValueError("series leakage detected between train and val splits")

    train_eps = [ep for ep in episodes if ep.effective_series_id in train_series]
    val_eps = [ep for ep in episodes if ep.effective_series_id in val_series]
    if not train_eps or not val_eps:
        raise ValueError("empty train or val episode split")

    train_ids = {ep.episode_id for ep in train_eps}
    val_ids = {ep.episode_id for ep in val_eps}
    if not train_ids.isdisjoint(val_ids):
        raise ValueError("duplicate episode_id leaked across train and val splits")
    return train_eps, val_eps


def collate_feat4_observations(obs_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """将若干单帧 `feat4` 公开观察安全拼接为可直接传入 `adapt_batch` 的多帧字典

    Args:
        obs_list: 单帧 `feat4` 观察字典序列（非空）。

    Returns:
        合并后偏移、页键与分桶统计均一致的 `feat4` 批次字典。

    Raises:
        ValueError: 输入为空或某帧缺少必需 `feat4` 缓冲。
    """
    if not obs_list:
        raise ValueError("obs_list must be nonempty")
    unwrapped = [_unwrap_obs(o) for o in obs_list]
    if len(unwrapped) == 1:
        return dict(unwrapped[0])

    has_own_pool = all("own_pool" in o for o in unwrapped)
    has_syn = all(("syn_bitmask_u16" in o and "syn_entity_scalars" in o) for o in unwrapped)

    frames_parts: list[np.ndarray] = []
    glob_parts: list[np.ndarray] = []
    player_parts: list[np.ndarray] = []
    header_parts: list[np.ndarray] = []
    entity_parts: list[np.ndarray] = []
    rel_parts: list[np.ndarray] = []
    pages_parts: list[np.ndarray] = []
    page_keys_parts: list[np.ndarray] = []
    tok_side_parts: dict[str, list[np.ndarray]] = {k: [] for k in _TOKEN_INDEXED_TABLES}
    frame_side_parts: dict[str, list[np.ndarray]] = {k: [] for k in _FRAME_INDEXED_TABLES}
    own_pool_parts: list[np.ndarray] = []
    syn_bits_parts: list[np.ndarray] = []
    syn_sc_parts: list[np.ndarray] = []

    frame_off = 0
    tok_off = 0
    rel_off = 0
    page_off = 0
    key_off = 0

    for obs in unwrapped:
        fr = np.asarray(obs["frames"], dtype=np.uint64).copy()
        n_f = fr.shape[0]
        th = np.asarray(obs["token_header"], dtype=np.int64)
        n_t = th.shape[0]
        rel = np.asarray(obs["rel_bitmask_u16"], dtype=np.uint16)
        n_r = rel.shape[0]
        pg = np.asarray(obs["pages"], dtype=np.uint64).copy()
        n_p = pg.shape[0]
        pk = np.asarray(obs["page_keys"], dtype=np.uint64)
        n_k = pk.shape[0]

        fr[:, 3] += np.uint64(tok_off)
        fr[:, 7] += np.uint64(rel_off)
        fr[:, 8] += np.uint64(page_off)
        pg[:, 0] += np.uint64(frame_off)
        pg[:, 1] += np.uint64(key_off)

        frames_parts.append(fr)
        glob_parts.append(np.asarray(obs["global"], dtype=np.int64))
        player_parts.append(np.asarray(obs["global_player"], dtype=np.int64))
        header_parts.append(th)
        entity_parts.append(np.asarray(obs["entity_dyn"], dtype=np.int64))
        rel_parts.append(rel)
        pages_parts.append(pg)
        page_keys_parts.append(pk)

        for name in _TOKEN_INDEXED_TABLES:
            arr = np.asarray(obs[name], dtype=np.int64).copy()
            if arr.size > 0:
                arr[:, 0] += tok_off
            tok_side_parts[name].append(arr)

        for name in _FRAME_INDEXED_TABLES:
            arr = np.asarray(obs[name], dtype=np.int64).copy()
            if arr.size > 0:
                arr[:, 0] += frame_off
            frame_side_parts[name].append(arr)

        if has_own_pool:
            own_arr = np.asarray(obs["own_pool"], dtype=np.int64).copy()
            if own_arr.size > 0:
                own_arr[:, 0] += frame_off
            own_pool_parts.append(own_arr)
        if has_syn:
            syn_bits_parts.append(np.asarray(obs["syn_bitmask_u16"], dtype=np.uint16))
            syn_sc_parts.append(np.asarray(obs["syn_entity_scalars"], dtype=np.float32))

        frame_off += n_f
        tok_off += n_t
        rel_off += n_r
        page_off += n_p
        key_off += n_k

    all_frames = np.concatenate(frames_parts, axis=0)
    buckets, counts = np.unique(all_frames[:, 6], return_counts=True)
    bucket_counts = np.stack((buckets.astype(np.uint64), counts.astype(np.uint64)), axis=1)

    merged: dict[str, Any] = {
        "abi": FEAT4_ABI_VERSION,
        "frames": all_frames,
        "bucket_counts": bucket_counts,
        "global": np.concatenate(glob_parts, axis=0),
        "global_player": np.concatenate(player_parts, axis=0),
        "token_header": np.concatenate(header_parts, axis=0),
        "entity_dyn": np.concatenate(entity_parts, axis=0),
        "rel_bitmask_u16": np.concatenate(rel_parts, axis=0),
        "pages": np.concatenate(pages_parts, axis=0),
        "page_keys": np.concatenate(page_keys_parts, axis=0),
    }
    for name in _TOKEN_INDEXED_TABLES:
        merged[name] = np.concatenate(tok_side_parts[name], axis=0)
    for name in _FRAME_INDEXED_TABLES:
        merged[name] = np.concatenate(frame_side_parts[name], axis=0)
    if has_own_pool:
        merged["own_pool"] = np.concatenate(own_pool_parts, axis=0)
    if has_syn:
        merged["syn_bitmask_u16"] = np.concatenate(syn_bits_parts, axis=0)
        merged["syn_entity_scalars"] = np.concatenate(syn_sc_parts, axis=0)
    return merged


def _pack_chunk_to_cot_batch(
    items: Sequence[tuple[CoTEpisodeFrame, DerivedFrameLabels]],
    config: CoTDatasetConfig,
) -> CoTBatch:
    """将一组 `(CoTEpisodeFrame, DerivedFrameLabels)` 打包为单个可直接训练的 `CoTBatch`"""
    device = torch.device(config.device)
    merged_obs = collate_feat4_observations([f.obs for f, _ in items])
    world_batch = adapt_batch(merged_obs, device=device, config=config.model_config)

    seq_syms_parts: list[np.ndarray] = []
    seq_offs = [0]
    mask_syms_parts: list[np.ndarray] = []
    mask_offs = [0]
    frame_offs = [0]
    trans_parts: list[np.ndarray] = []
    trans_valid_list: list[bool] = []

    opp_list: list[np.ndarray] = []
    stance_list: list[int] = []
    reserve_list: list[int] = []
    verb_list: list[np.ndarray] = []
    ptr_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    act_parts: list[np.ndarray] = []
    val_list: list[float] = []
    abstained_list: list[bool] = []

    has_all_cf = all(f.explicit_counterfactual is not None for f, _ in items)
    cf_opp_list: list[np.ndarray] = []
    cf_stance_list: list[int] = []
    cf_reserve_list: list[int] = []
    cf_verb_list: list[np.ndarray] = []
    cf_ptr_list: list[np.ndarray] = []
    cf_act_parts: list[np.ndarray] = []
    cf_val_list: list[float] = []

    sym_total = 0
    mask_sym_total = 0
    cand_total = 0

    for frame, lbl in items:
        s_syms = np.asarray(frame.sequences["symbols"], dtype=np.uint64)
        s_offs = np.asarray(frame.sequences["offsets"], dtype=np.int64)
        m_syms = np.asarray(frame.masks["symbols"], dtype=np.uint64)
        m_offs = np.asarray(frame.masks["offsets"], dtype=np.int64)
        k = len(s_offs) - 1

        seq_syms_parts.append(s_syms)
        seq_offs.extend((s_offs[1:] + sym_total).tolist())
        sym_total += int(s_syms.shape[0])

        mask_syms_parts.append(m_syms)
        mask_offs.extend((m_offs[1:] + mask_sym_total).tolist())
        mask_sym_total += int(m_syms.shape[0])

        cand_total += k
        frame_offs.append(cand_total)

        if frame.transition_feat is not None:
            tf = np.asarray(frame.transition_feat, dtype=np.float32)
            if tf.shape != (k, 28):
                raise ValueError(f"transition_feat shape {tf.shape} != ({k}, 28)")
            trans_parts.append(tf)
            trans_valid_list.append(bool(frame.trans_valid))
        else:
            trans_parts.append(np.zeros((k, 28), dtype=np.float32))
            trans_valid_list.append(False)

        opp_list.append(lbl.opp_threats)
        stance_list.append(lbl.stance)
        reserve_list.append(lbl.reserve)
        verb_list.append(lbl.plan_verbs)
        ptr_list.append(lbl.plan_ptrs)
        mask_list.append(lbl.plan_step_mask)
        act_parts.append(lbl.act_teacher_probs)
        val_list.append(lbl.value_target)
        abstained_list.append(lbl.abstained)

        if has_all_cf:
            cf = frame.explicit_counterfactual
            assert cf is not None
            cf_opp_list.append(np.asarray(cf["opp_read"], dtype=np.float32).reshape(NUM_OPP_THREAT_DIMS))
            cf_stance_list.append(int(cf["stance"]))
            cf_reserve_list.append(int(cf["reserve"]))
            cf_verb_list.append(np.asarray(cf["plan_verbs"], dtype=np.int64).reshape(PLAN_SLOTS))
            cf_ptr_list.append(np.asarray(cf["plan_ptrs"], dtype=np.int64).reshape(PLAN_SLOTS))
            cf_act = np.asarray(cf["act_probs"], dtype=np.float32).reshape(k)
            cf_act_parts.append(cf_act)
            cf_val_list.append(float(cf["value_target"]))

    sequences: PackedPaths = {
        "symbols": np.concatenate(seq_syms_parts, axis=0),
        "offsets": np.asarray(seq_offs, dtype=np.uint64),
    }
    masks: PackedPaths = {
        "symbols": np.concatenate(mask_syms_parts, axis=0),
        "offsets": np.asarray(mask_offs, dtype=np.uint64),
    }
    any_trans_valid = any(trans_valid_list)

    return CoTBatch(
        world_batch=world_batch,
        sequences=sequences,
        frame_offsets=np.asarray(frame_offs, dtype=np.int64),
        masks=masks,
        transition_feat=np.concatenate(trans_parts, axis=0) if any_trans_valid else None,
        trans_valid=np.asarray(trans_valid_list, dtype=np.bool_) if any_trans_valid else None,
        opp_threat_targets=torch.tensor(np.stack(opp_list, axis=0), dtype=torch.float32, device=device),
        stance_targets=torch.tensor(stance_list, dtype=torch.long, device=device),
        reserve_targets=torch.tensor(reserve_list, dtype=torch.long, device=device),
        plan_verb_targets=torch.tensor(np.stack(verb_list, axis=0), dtype=torch.long, device=device),
        plan_ptr_targets=torch.tensor(np.stack(ptr_list, axis=0), dtype=torch.long, device=device),
        plan_step_mask=torch.tensor(np.stack(mask_list, axis=0), dtype=torch.float32, device=device),
        act_teacher_probs=torch.tensor(np.concatenate(act_parts, axis=0), dtype=torch.float32, device=device),
        value_targets=torch.tensor(val_list, dtype=torch.float32, device=device),
        abstained=torch.tensor(abstained_list, dtype=torch.bool, device=device),
        counterfactual_opp_read=(
            torch.tensor(np.stack(cf_opp_list, axis=0), dtype=torch.float32, device=device) if has_all_cf else None
        ),
        counterfactual_stance_targets=(
            torch.tensor(cf_stance_list, dtype=torch.long, device=device) if has_all_cf else None
        ),
        counterfactual_reserve_targets=(
            torch.tensor(cf_reserve_list, dtype=torch.long, device=device) if has_all_cf else None
        ),
        counterfactual_plan_verbs=(
            torch.tensor(np.stack(cf_verb_list, axis=0), dtype=torch.long, device=device) if has_all_cf else None
        ),
        counterfactual_plan_ptrs=(
            torch.tensor(np.stack(cf_ptr_list, axis=0), dtype=torch.long, device=device) if has_all_cf else None
        ),
        counterfactual_act_probs=(
            torch.tensor(np.concatenate(cf_act_parts, axis=0), dtype=torch.float32, device=device)
            if has_all_cf
            else None
        ),
        counterfactual_value_targets=(
            torch.tensor(cf_val_list, dtype=torch.float32, device=device) if has_all_cf else None
        ),
    )


def build_cot_batches_from_episodes(
    episodes: Sequence[CoTEpisode],
    config: CoTDatasetConfig | None = None,
) -> tuple[list[CoTBatch], CoTDatasetStats]:
    """将多局轨迹端到端标注、筛选并打包为可直接喂入 `CoTTrainer` 的 `CoTBatch` 列表

    Args:
        episodes: 整局轨迹列表。
        config: 可选构建配置（默认 `CoTDatasetConfig()`）。

    Returns:
        `(batches, stats)` 元组，含可直接训练的 `CoTBatch` 列表与覆盖率审计摘要。
    """
    cfg = config if config is not None else CoTDatasetConfig()
    samples: list[tuple[CoTEpisodeFrame, DerivedFrameLabels]] = []

    for ep in episodes:
        labels = derive_episode_frame_labels(ep, label_smoothing=cfg.label_smoothing)
        for frame, lbl in zip(ep.frames, labels, strict=True):
            num_cands = len(np.asarray(frame.sequences["offsets"])) - 1
            if num_cands < cfg.min_candidates:
                continue
            samples.append((frame, lbl))

    n_series = len({ep.effective_series_id for ep in episodes})
    if not samples:
        empty_stats = CoTDatasetStats(
            num_episodes=len(episodes),
            num_series=n_series,
            num_frames=0,
            num_batches=0,
            abstained_frames=0,
            counterfactual_frames=0,
            threat_pos_rates={name: 0.0 for name in OPP_THREAT_NAMES},
            stance_counts={s.name: 0 for s in StanceKind},
            reserve_counts={r: 0 for r in RESERVE_BUCKETS},
            plan_slot_coverage={slot.name: 0.0 for slot in PlanBranchSlot},
        )
        return [], empty_stats

    order = np.arange(len(samples), dtype=np.int64)
    if cfg.shuffle:
        rng = np.random.default_rng(cfg.seed)
        order = rng.permutation(order)

    ordered_samples = [samples[int(i)] for i in order]
    batches: list[CoTBatch] = []
    for start in range(0, len(ordered_samples), cfg.batch_size):
        chunk = ordered_samples[start : start + cfg.batch_size]
        if cfg.drop_last and len(chunk) < cfg.batch_size:
            continue
        batches.append(_pack_chunk_to_cot_batch(chunk, cfg))

    all_threats = np.stack([lbl.opp_threats for _, lbl in ordered_samples], axis=0)
    all_masks = np.stack([lbl.plan_step_mask for _, lbl in ordered_samples], axis=0)
    stance_counter = Counter(lbl.stance for _, lbl in ordered_samples)
    reserve_counter = Counter(lbl.reserve for _, lbl in ordered_samples)

    stats = CoTDatasetStats(
        num_episodes=len(episodes),
        num_series=n_series,
        num_frames=len(ordered_samples),
        num_batches=len(batches),
        abstained_frames=sum(1 for _, lbl in ordered_samples if lbl.abstained),
        counterfactual_frames=sum(1 for f, _ in ordered_samples if f.explicit_counterfactual is not None),
        threat_pos_rates={name: float(all_threats[:, i].mean()) for i, name in enumerate(OPP_THREAT_NAMES)},
        stance_counts={s.name: int(stance_counter.get(int(s), 0)) for s in StanceKind},
        reserve_counts={r: int(reserve_counter.get(i, 0)) for i, r in enumerate(RESERVE_BUCKETS)},
        plan_slot_coverage={slot.name: float(all_masks[:, int(slot)].mean()) for slot in PlanBranchSlot},
    )
    return batches, stats


def build_train_val_cot_batches(
    episodes: Sequence[CoTEpisode],
    config: CoTDatasetConfig | None = None,
) -> tuple[list[CoTBatch], list[CoTBatch], dict[str, Any]]:
    """一步完成 `series` 级 80/20 零泄漏切分与训练/验证 `CoTBatch` 构建

    Args:
        episodes: 全部对局轨迹列表。
        config: 可选数据集构建配置。

    Returns:
        `(train_batches, val_batches, audit_summary)`。
    """
    cfg = config if config is not None else CoTDatasetConfig()
    train_eps, val_eps = split_cot_episodes_zero_leakage(episodes, val_ratio=cfg.val_ratio, seed=cfg.seed)
    val_cfg = CoTDatasetConfig(
        batch_size=cfg.batch_size,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed + 1,
        device=cfg.device,
        label_smoothing=cfg.label_smoothing,
        min_candidates=cfg.min_candidates,
        shuffle=False,
        drop_last=False,
        model_config=cfg.model_config,
    )
    train_batches, train_stats = build_cot_batches_from_episodes(train_eps, cfg)
    val_batches, val_stats = build_cot_batches_from_episodes(val_eps, val_cfg)
    train_series = {ep.effective_series_id for ep in train_eps}
    val_series = {ep.effective_series_id for ep in val_eps}
    audit = {
        "zero_series_leakage": train_series.isdisjoint(val_series),
        "train_series": len(train_series),
        "val_series": len(val_series),
        "train_stats": train_stats,
        "val_stats": val_stats,
    }
    return train_batches, val_batches, audit


def _u64_to_i64_tensor(arr: np.ndarray) -> Tensor:
    """将 `uint64` NumPy 数组无损位视图转为 CPU `int64` 张量（兼容 `weights_only=True`）"""
    u64 = np.ascontiguousarray(arr, dtype=np.uint64)
    return torch.from_numpy(u64.view(np.int64)).clone()


def _i64_tensor_to_u64(tensor: Tensor) -> np.ndarray:
    """将保存的 `int64` 张量无损位视图还原为 `uint64` NumPy 数组"""
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np.int64)
    return arr.view(np.uint64).copy()


def _serialize_token_batch(tb: TokenBatch) -> dict[str, Tensor | None]:
    return {
        "valid": tb.valid.detach().cpu(),
        "keys": tb.keys.detach().cpu(),
        "owners": tb.owners.detach().cpu(),
        "relations": tb.relations.detach().cpu(),
        "links": tb.links.detach().cpu(),
        "game": tb.game.detach().cpu(),
        "players": tb.players.detach().cpu(),
        "header": tb.header.detach().cpu(),
        "entity": tb.entity.detach().cpu(),
        "history": tb.history.detach().cpu(),
        "card_ids": tb.card_ids.detach().cpu(),
        "keywords": tb.keywords.detach().cpu(),
        "summary": tb.summary.detach().cpu(),
        "syn_relations": tb.syn_relations.detach().cpu() if tb.syn_relations is not None else None,
        "syn_scalars": tb.syn_scalars.detach().cpu() if tb.syn_scalars is not None else None,
    }


def _deserialize_token_batch(data: Mapping[str, Any], device: torch.device) -> TokenBatch:
    def _mv(key: str) -> Tensor:
        return data[key].to(device=device)

    def _mv_opt(key: str) -> Tensor | None:
        val = data.get(key)
        return val.to(device=device) if val is not None else None

    return TokenBatch(
        valid=_mv("valid"),
        keys=_mv("keys"),
        owners=_mv("owners"),
        relations=_mv("relations"),
        links=_mv("links"),
        game=_mv("game"),
        players=_mv("players"),
        header=_mv("header"),
        entity=_mv("entity"),
        history=_mv("history"),
        card_ids=_mv("card_ids"),
        keywords=_mv("keywords"),
        summary=_mv("summary"),
        syn_relations=_mv_opt("syn_relations"),
        syn_scalars=_mv_opt("syn_scalars"),
    )


def _serialize_cot_batch(batch: CoTBatch) -> dict[str, Any]:
    wb = batch.world_batch

    def _opt_t(val: Tensor | np.ndarray | None) -> Tensor | None:
        if val is None:
            return None
        return torch.as_tensor(val).detach().cpu().clone()

    return {
        "world_batch": {
            "groups": [_serialize_token_batch(g) for g in wb.groups],
            "valid": wb.valid.detach().cpu(),
            "scope": wb.scope.detach().cpu(),
            "links": wb.links.detach().cpu(),
            "cross_links": wb.cross_links.detach().cpu(),
            "cross_relations": wb.cross_relations.detach().cpu(),
            "frames": wb.frames.detach().cpu(),
            "bucket_counts": wb.bucket_counts.detach().cpu(),
            "opp_pool": wb.opp_pool.detach().cpu(),
            "known_deck_positions": wb.known_deck_positions.detach().cpu(),
            "revealed_faces": wb.revealed_faces.detach().cpu(),
            "host_keys": wb.host_keys.detach().cpu() if wb.host_keys is not None else None,
            "own_pool": wb.own_pool.detach().cpu() if wb.own_pool is not None else None,
            "cross_syn_relations": wb.cross_syn_relations.detach().cpu()
            if wb.cross_syn_relations is not None
            else None,
        },
        "sequences": {
            "symbols_i64": _u64_to_i64_tensor(batch.sequences["symbols"]),
            "offsets_i64": _u64_to_i64_tensor(batch.sequences["offsets"]),
        },
        "frame_offsets": torch.as_tensor(batch.frame_offsets, dtype=torch.int64).cpu().clone(),
        "masks": {
            "symbols_i64": _u64_to_i64_tensor(batch.masks["symbols"]),
            "offsets_i64": _u64_to_i64_tensor(batch.masks["offsets"]),
        },
        "transition_feat": _opt_t(batch.transition_feat),
        "trans_valid": _opt_t(batch.trans_valid),
        "opp_threat_targets": _opt_t(batch.opp_threat_targets),
        "stance_targets": _opt_t(batch.stance_targets),
        "reserve_targets": _opt_t(batch.reserve_targets),
        "plan_verb_targets": _opt_t(batch.plan_verb_targets),
        "plan_ptr_targets": _opt_t(batch.plan_ptr_targets),
        "plan_step_mask": _opt_t(batch.plan_step_mask),
        "act_teacher_probs": _opt_t(batch.act_teacher_probs),
        "value_targets": _opt_t(batch.value_targets),
        "abstained": _opt_t(batch.abstained),
        "counterfactual_opp_read": _opt_t(batch.counterfactual_opp_read),
        "counterfactual_stance_targets": _opt_t(batch.counterfactual_stance_targets),
        "counterfactual_reserve_targets": _opt_t(batch.counterfactual_reserve_targets),
        "counterfactual_plan_verbs": _opt_t(batch.counterfactual_plan_verbs),
        "counterfactual_plan_ptrs": _opt_t(batch.counterfactual_plan_ptrs),
        "counterfactual_act_probs": _opt_t(batch.counterfactual_act_probs),
        "counterfactual_value_targets": _opt_t(batch.counterfactual_value_targets),
    }


def _deserialize_cot_batch(data: Mapping[str, Any], device: torch.device) -> CoTBatch:
    wb_raw = data["world_batch"]

    def _mv_opt(mapping: Mapping[str, Any], key: str) -> Tensor | None:
        val = mapping.get(key)
        return val.to(device=device) if val is not None else None

    frames_t = wb_raw["frames"].to(device=device)
    host_keys = wb_raw.get("host_keys")
    if host_keys is None and device.type != "cpu":
        host_keys = wb_raw["frames"][:, [0, 1, 4]].cpu()
    elif host_keys is not None and device.type == "cpu":
        host_keys = None

    wb = WorldBatch(
        groups=tuple(_deserialize_token_batch(g, device) for g in wb_raw["groups"]),
        valid=wb_raw["valid"].to(device=device),
        scope=wb_raw["scope"].to(device=device),
        links=wb_raw["links"].to(device=device),
        cross_links=wb_raw["cross_links"].to(device=device),
        cross_relations=wb_raw["cross_relations"].to(device=device),
        frames=frames_t,
        bucket_counts=wb_raw["bucket_counts"].to(device=device),
        opp_pool=wb_raw["opp_pool"].to(device=device),
        known_deck_positions=wb_raw["known_deck_positions"].to(device=device),
        revealed_faces=wb_raw["revealed_faces"].to(device=device),
        host_keys=host_keys,
        own_pool=_mv_opt(wb_raw, "own_pool"),
        cross_syn_relations=_mv_opt(wb_raw, "cross_syn_relations"),
    )
    sequences: PackedPaths = {
        "symbols": _i64_tensor_to_u64(data["sequences"]["symbols_i64"]),
        "offsets": _i64_tensor_to_u64(data["sequences"]["offsets_i64"]),
    }
    masks: PackedPaths = {
        "symbols": _i64_tensor_to_u64(data["masks"]["symbols_i64"]),
        "offsets": _i64_tensor_to_u64(data["masks"]["offsets_i64"]),
    }
    tf = data.get("transition_feat")
    tv = data.get("trans_valid")
    return CoTBatch(
        world_batch=wb,
        sequences=sequences,
        frame_offsets=data["frame_offsets"].detach().cpu().numpy().copy(),
        masks=masks,
        transition_feat=tf.detach().cpu().numpy().copy() if tf is not None else None,
        trans_valid=tv.detach().cpu().numpy().copy() if tv is not None else None,
        opp_threat_targets=_mv_opt(data, "opp_threat_targets"),
        stance_targets=_mv_opt(data, "stance_targets"),
        reserve_targets=_mv_opt(data, "reserve_targets"),
        plan_verb_targets=_mv_opt(data, "plan_verb_targets"),
        plan_ptr_targets=_mv_opt(data, "plan_ptr_targets"),
        plan_step_mask=_mv_opt(data, "plan_step_mask"),
        act_teacher_probs=_mv_opt(data, "act_teacher_probs"),
        value_targets=_mv_opt(data, "value_targets"),
        abstained=_mv_opt(data, "abstained"),
        counterfactual_opp_read=_mv_opt(data, "counterfactual_opp_read"),
        counterfactual_stance_targets=_mv_opt(data, "counterfactual_stance_targets"),
        counterfactual_reserve_targets=_mv_opt(data, "counterfactual_reserve_targets"),
        counterfactual_plan_verbs=_mv_opt(data, "counterfactual_plan_verbs"),
        counterfactual_plan_ptrs=_mv_opt(data, "counterfactual_plan_ptrs"),
        counterfactual_act_probs=_mv_opt(data, "counterfactual_act_probs"),
        counterfactual_value_targets=_mv_opt(data, "counterfactual_value_targets"),
    )


def save_cot_dataset_snapshot(
    path: str | Path,
    train_batches: Sequence[CoTBatch],
    val_batches: Sequence[CoTBatch],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """将训练与验证 `CoTBatch` 列表原子持久化为 `weights_only=True` 兼容的 `.pt` 快照

    Args:
        path: 目标 `.pt` 文件路径。
        train_batches: 训练集 `CoTBatch` 序列。
        val_batches: 验证集 `CoTBatch` 序列。
        metadata: 可选纯基本类型谱系元数据（版本、对局数、切分种子等）。

    Returns:
        落盘后的目标路径。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": COT_DATASET_SNAPSHOT_VERSION,
        "train_batches": [_serialize_cot_batch(b) for b in train_batches],
        "val_batches": [_serialize_cot_batch(b) for b in val_batches],
        "metadata": dict(metadata) if metadata is not None else {},
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".cot_dataset_", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return target


def load_cot_dataset_snapshot(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[list[CoTBatch], list[CoTBatch], dict[str, Any]]:
    """安全加载 `.pt` 离线数据集快照并恢复为可直接训练的 `CoTBatch` 列表

    Args:
        path: `.pt` 快照文件路径。
        device: 恢复张量的目标设备。

    Returns:
        `(train_batches, val_batches, metadata)`。

    Raises:
        ValueError: 快照格式版本号不匹配。
    """
    dev = torch.device(device)
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or payload.get("format_version") != COT_DATASET_SNAPSHOT_VERSION:
        raise ValueError(f"unsupported CoT dataset snapshot format_version: {payload.get('format_version')!r}")
    train_batches = [_deserialize_cot_batch(b, dev) for b in payload["train_batches"]]
    val_batches = [_deserialize_cot_batch(b, dev) for b in payload["val_batches"]]
    metadata = dict(payload.get("metadata") or {})
    return train_batches, val_batches, metadata
