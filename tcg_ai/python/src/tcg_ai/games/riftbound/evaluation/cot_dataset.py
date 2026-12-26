"""V8.5 真实对局/回放轨迹 → `CoTBatch` 离线监督数据集构建器与 `.pt` 快照工具。

本模块负责打通 `Feat4EnvPool(enable_privileged=True, enable_transition=True)` 采集帧
及 ArenaBar 人类重放帧到 `CoTTrainer.fit(train_batches, val_batches)` 的最后一公里：
1. 从特权暗区特征（对齐 Rust `privileged.rs` 20 列 ABI 或卡牌字典回退）与同局优先权/交锋窗口
   回溯自动推导 10 维 `[OPP_READ]` 威胁真值（严格分离「拥有」「当前合法可用」「交锋可翻盘」，
   并通过 `InZone` 关系图与内核 `history_event` 精确区分单位被击杀与撤退/回手）；
2. 按公开赛点距、进攻意图与回合末剩余可用资源自动生成 6 类 `[STANCE]` 与 4 档 `[RESERVE]` 弱标签；
3. 从同局真实后续步抽取 4 槽树形 `[BRANCH_PLAN]` 目标（`ROOT_STEP`、`IF_OPP_PASS_1/2`、
   `IF_OPP_DISRUPTS`），基于帧内公开实体稳定身份将未来帧实体指针精确重映射回当前帧（硬断言
   跨帧 `definition` 错位为 0），不可映射或同名多副本无法消歧时严格置位 `plan_ptr_mask=0.0`
   同时保留 `plan_step_mask=1.0` 继续监督动词，未观测分支严格屏蔽，完整透传 `abstained`；
4. 提供 `series` / 整局级 80/20 零泄漏切分与纯张量安全（`weights_only=True` 兼容）的 `.pt` 快照读写。
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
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
    count_false_pass_plan_labels,
    map_wire_verb_to_plan_verb,
)
from tcg_ai.common.training.cot_trainer import CoTBatch
from tcg_ai.games.riftbound.evaluation.human_calibration import canonical_mainboard_signature

COT_DATASET_SNAPSHOT_VERSION = "cot_v8_dataset_snapshot.v2"
COT_DATASET_LEGACY_V1_VERSION = "cot_v8_dataset_snapshot.v1"

# 稳定 `feat4` 全局、玩家、Token 头与历史列索引（严格对齐 `common.features.batch.FEAT4_COLUMNS`）。
_G_TURN = FEAT4_COLUMNS["global"].index("turn")
_G_IS_MY_TURN = FEAT4_COLUMNS["global"].index("is_my_turn")
_G_WINDOW_TYPE = FEAT4_COLUMNS["global"].index("window_type")
_G_CHAIN_LEN = FEAT4_COLUMNS["global"].index("chain_len")
_G_STEPS_IN_TURN = FEAT4_COLUMNS["global"].index("steps_in_turn")
_G_SHOWDOWN_SITE = FEAT4_COLUMNS["global"].index("showdown_site")
_G_IS_CHAIN_WINDOW = FEAT4_COLUMNS["global"].index("is_chain_window")

_P_SCORE = FEAT4_COLUMNS["global_player"].index("score")
_P_DIST_TO_WIN = FEAT4_COLUMNS["global_player"].index("distance_to_win")
_P_AVAIL_RES = FEAT4_COLUMNS["global_player"].index("available_resources")
_P_GRAVEYARD_COUNT = FEAT4_COLUMNS["global_player"].index("graveyard_count")
_P_CONCEALED = FEAT4_COLUMNS["global_player"].index("concealed_count")

_TH_KIND = FEAT4_COLUMNS["token_header"].index("kind")
_TH_ROLE = FEAT4_COLUMNS["token_header"].index("role")
_TH_LOCAL_POS = FEAT4_COLUMNS["token_header"].index("local_position")
_TH_DEFINITION = FEAT4_COLUMNS["token_header"].index("definition")

_E_CURR_ATK = FEAT4_COLUMNS["entity_dyn"].index("curr_atk")
_E_DAMAGE_TAKEN = FEAT4_COLUMNS["entity_dyn"].index("damage_taken")
_E_IS_OWN = FEAT4_COLUMNS["entity_dyn"].index("is_own")
_E_IS_RESOURCE = FEAT4_COLUMNS["entity_dyn"].index("is_resource_card")
_E_IS_EXHAUSTED = FEAT4_COLUMNS["entity_dyn"].index("is_exhausted")
_E_IS_FACE_DOWN_HIDDEN = FEAT4_COLUMNS["entity_dyn"].index("is_face_down_hidden")
_E_CONTROLLER_IS_OWN = FEAT4_COLUMNS["entity_dyn"].index("controller_is_own")
_E_CONCEALED_SLOTS_OPP = FEAT4_COLUMNS["entity_dyn"].index("concealed_slots_opp")
_E_ZONE_KIND = FEAT4_COLUMNS["entity_dyn"].index("zone_kind")

_H_VERB = FEAT4_COLUMNS["history_event"].index("verb")
_H_ACTOR_IS_OWN = FEAT4_COLUMNS["history_event"].index("actor_is_own")
_H_TURNS_AGO = FEAT4_COLUMNS["history_event"].index("turns_ago")
_H_STEPS_AGO = FEAT4_COLUMNS["history_event"].index("steps_ago")
_H_SCORE_DELTA = FEAT4_COLUMNS["history_event"].index("score_delta")
_H_UNITS_DESTROYED = FEAT4_COLUMNS["history_event"].index("units_destroyed")

# Rust `common/features/mod.rs` 稳定 `TokenKind` / `EntityRole` / `Relation` 枚举编码。
_TK_GAME_STATE = 0
_TK_PLAYER = 1
_TK_LEGEND_CHAMPION = 2
_TK_BASE = 3
_TK_BATTLEFIELD = 4
_TK_HAND = 5
_TK_CHAIN = 6
_TK_TEMPORARY = 7
_TK_GRAVEYARD = 8
_TK_HISTORY = 9
_TK_CARD = 10
_TK_CHAIN_ITEM = 11
_TK_EVENT = 12
_TK_CHOICE_OPTION = 13

_ROLE_UNIT = 0
_REL_IN_ZONE_FWD = 1  # `1 << (Relation::InZone as u8)`

_BOARD_CONTAINER_KINDS = frozenset({_TK_BASE, _TK_BATTLEFIELD})
_OWNER_SCOPED_CONTAINER_KINDS = frozenset({_TK_PLAYER, _TK_LEGEND_CHAMPION, _TK_BASE, _TK_HAND, _TK_GRAVEYARD})
_GLOBAL_SINGLETON_KINDS = frozenset({_TK_GAME_STATE, _TK_CHAIN, _TK_HISTORY})
_EPHEMERAL_TOKEN_KINDS = frozenset({_TK_EVENT, _TK_CHOICE_OPTION})

# Rust `privileged.rs` 20 维 `priv_feat` 列索引契约。
_PRIV_KIND_OPP_HAND = 0
_PRIV_KIND_OPP_CONCEALED = 2
_PRIV_ENERGY_NORM = 8
_PRIV_MIGHT_NORM = 10
_PRIV_CAN_AFFORD = 11
_PRIV_BF_SLOT_START = 12
_PRIV_BF_SLOT_END = 15
_PRIV_IS_UNIT = 15
_PRIV_IS_SPELL = 16
_PRIV_IS_REACTION = 18
_PRIV_IS_HIDDEN = 19

# 对齐 `feat4` 稳定动词编号（底层动词 → `PlanVerb` 统一委托 `cot_v8.map_wire_verb_to_plan_verb`）。
_VERB_STOP = 0
_VERB_PASS = 1
_VERB_END_TURN = 2
_VERB_HIDE_OR_SET = 8
_VERB_REVEAL_OR_FLIP = 9
_VERB_RESOURCE_RECYCLE = 19

_PASSIVE_WIRE_VERBS = frozenset({_VERB_STOP, _VERB_PASS, _VERB_END_TURN})
_COMMIT_PLAN_VERBS = frozenset({PlanVerb.PLAY, PlanVerb.MOVE, PlanVerb.ACTIVATE})

_WINDOW_MAIN = 0
_SHOWDOWN_ONLY_WINDOWS = frozenset({1, 2})
_SHOWDOWN_WINDOWS = frozenset({1, 2, 3})

_UNMAPPABLE_REASON_KEYS: tuple[str, ...] = (
    "missing_or_newly_drawn",
    "ambiguous_duplicate",
    "ephemeral_or_hidden",
    "implausible_zone_transition",
)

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
        v_pass_target: 可选 V8.6 搜索教师对手不响应主线期望胜率目标 `[0, 1]`。
        v_disrupt_target: 可选 V8.6 搜索教师对手反制分支期望胜率目标 `[0, 1]`。
        explicit_plan_ptr_mask: 可选显式 4 槽指针监督掩码 `[4]`。
        cand_p_disrupt_targets: 可选候选条件化对手反制概率目标 `[K]`。
        cand_v_pass_targets: 可选候选条件化不被反制期望胜率目标 `[K]`。
        cand_v_disrupt_targets: 可选候选条件化被反制期望胜率目标 `[K]`。
        cand_branch_masks: 可选候选条件化分支有效掩码 `[K, ...]`。
        action_supervision_mask: 可选帧级动作与公开胜率监督开关（缺省回退 `not abstained`）。
        unique_root_plan_mask: 可选帧级唯一根规划/姿态/留费监督开关（缺省回退 `not abstained`）。
        branch_supervision_mask: 可选帧级分支价值监督开关（缺省回退 `not abstained`）。
        has_privileged_opp_obs: 可选显式标记当前帧是否具备真实对手特权暗区观测；设为 `False` 或缺省且
            无特权输入时，前 6 维即时读牌掩码自动置 `0.0` 防假负例污染。
        opp_read_mask: 可选显式 10 维读牌有效监督掩码 `[10]`（覆盖自动推导）。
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
    v_pass_target: float | None = None
    v_disrupt_target: float | None = None
    explicit_plan_ptr_mask: np.ndarray | None = None
    cand_p_disrupt_targets: np.ndarray | None = None
    cand_v_pass_targets: np.ndarray | None = None
    cand_v_disrupt_targets: np.ndarray | None = None
    cand_branch_masks: np.ndarray | None = None
    action_supervision_mask: bool | None = None
    unique_root_plan_mask: bool | None = None
    branch_supervision_mask: bool | None = None
    has_privileged_opp_obs: bool | None = None
    opp_read_mask: np.ndarray | None = None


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
        supervise_followup_ptrs: 是否对后续规划槽（`IF_OPP_PASS_1/2` 与 `IF_OPP_DISRUPTS`）
            启用跨帧实体指针监督；设为 `False` 时仅监督根指针与 4 槽动作动词。
        exclude_ood_deck_signatures: 可选 OOD 留出构筑规范主牌 SHA-256 签名黑名单；
            非空时自动按牌表内容签名过滤命中任意 OOD 构筑的对局。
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
    supervise_followup_ptrs: bool = True
    exclude_ood_deck_signatures: frozenset[str] | None = None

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
class FrameEntityIdentity:
    """单帧公开 `feat4` Token 的稳定公开身份描述，用于跨帧实体指针精确重映射

    Attributes:
        token_idx: 该实体在当前帧内的 Token 索引。
        kind: `TokenKind` 枚举编号（`0..13`）。
        role: `EntityRole` 枚举编号（`0..7`）。
        local_position: 槽内局部位置编号。
        definition: 公开卡牌定义编号（隐藏或无卡面时为 `-1`）。
        is_own: 是否归属当前视角行动方（`0` 或 `1`）。
        controller_is_own: 控制器是否归属当前视角行动方（`-1`/`0`/`1`）。
        in_zone_kind: 经 `rel_bitmask_u16` `InZone` 位解析得到的父容器 `TokenKind`（无父容器为 `-1`）。
        in_zone_def: 父容器定义编号（如具体战场卡定义，缺省 `-1`）。
        in_zone_ordinal: 父容器在同类型容器中的序位（如第 `0`/`1`/`2` 个战场，缺省 `-1`）。
        in_zone_is_own: 父容器归属标记（`-1`/`0`/`1`）。
        kind_ordinal: 当前 Token 在同 `TokenKind` 中的 0-based 序位。
        is_face_down_hidden: 是否为盖伏面朝下状态（`0` 或 `1`）。
        curr_atk: 当前可见战力值。
        damage_taken: 当前已受伤害值。
        is_exhausted: 是否处于横置耗尽状态（`0` 或 `1`）。
        zone_kind_attr: 仅对声明式临时容器有意义的 `entity_dyn.zone_kind` 原始值。
    """

    token_idx: int
    kind: int
    role: int
    local_position: int
    definition: int
    is_own: int
    controller_is_own: int
    in_zone_kind: int
    in_zone_def: int
    in_zone_ordinal: int
    in_zone_is_own: int
    kind_ordinal: int
    is_face_down_hidden: int
    curr_atk: int
    damage_taken: int
    is_exhausted: int
    zone_kind_attr: int


@dataclass(frozen=True)
class DerivedFrameLabels:
    """从单局轨迹推导出的单帧全套 V8.5 监督目标

    Attributes:
        opp_threats: 10 维对手威胁二值标签 `[10]`。
        stance: 6 类战略姿态标签（`0..5`）。
        reserve: 4 档计划留费桶标签（`0..3`）。
        plan_verbs: 4 槽条件浅树动词标签 `[4]`。
        plan_ptrs: 4 槽条件浅树主实体指针标签 `[4]`（均已重映射至当前帧坐标，`-1` 表示无指针或已屏蔽）。
        plan_step_mask: 4 槽动作动词有效监督掩码 `[4]`（未观测分支严格为 `0.0`）。
        act_teacher_probs: 帧内归一动作目标分布 `[K]`。
        value_target: 公开胜率监督目标标量 `[0, 1]`。
        abstained: 不确定度弃权布尔标记。
        plan_ptr_mask: 4 槽实体指针有效监督掩码 `[4]`（不可映射或关闭后续指针监督时置 `0.0` 屏蔽指针 CE）。
        plan_secondary_ptrs: 4 槽双指针动作（如 `Move(unit, battlefield)`）目标指针重映射结果 `[4]`。
        plan_secondary_ptr_mask: 4 槽目标指针有效监督掩码 `[4]`。
        v_pass_target: 可选对手不响应主线期望价值目标 `[0, 1]`。
        v_disrupt_target: 可选对手反制分支期望价值目标 `[0, 1]`。
        v_branch_mask: 双分支价值有效掩码 `[2]`（`[has_v_pass, has_v_disrupt]`）。
        plan_wire_verbs: 4 槽底层 `feat4` 动词编号 `[4]`（用于零误标 `PASS_BAIT` 硬审计）。
        action_supervision_mask: 可选帧级动作监督布尔标记。
        unique_root_plan_mask: 可选帧级唯一根规划监督布尔标记。
        branch_supervision_mask: 可选帧级分支价值监督布尔标记。
        opp_read_mask: 10 维读牌有效监督掩码 `[10]`（无特权暗区观测时前 6 维为 `0.0`，后 4 维为 `1.0`）。
        ptr_audit: 本帧跨帧指针重映射与双指针审计计数快照。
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
    plan_ptr_mask: np.ndarray = field(default_factory=lambda: np.zeros(PLAN_SLOTS, dtype=np.float32))
    plan_secondary_ptrs: np.ndarray = field(default_factory=lambda: np.full(PLAN_SLOTS, -1, dtype=np.int64))
    plan_secondary_ptr_mask: np.ndarray = field(default_factory=lambda: np.zeros(PLAN_SLOTS, dtype=np.float32))
    v_pass_target: float | None = None
    v_disrupt_target: float | None = None
    v_branch_mask: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    plan_wire_verbs: np.ndarray = field(default_factory=lambda: np.full(PLAN_SLOTS, -1, dtype=np.int64))
    action_supervision_mask: bool | None = None
    unique_root_plan_mask: bool | None = None
    branch_supervision_mask: bool | None = None
    opp_read_mask: np.ndarray = field(default_factory=lambda: np.ones(NUM_OPP_THREAT_DIMS, dtype=np.float32))
    ptr_audit: Mapping[str, Any] = field(default_factory=dict)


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
        plan_slot_coverage: 4 个条件浅树槽位的有效动词监督掩码覆盖率。
        ptr_remap_audit: 跨帧实体指针与双指针重映射全量审计报告（硬断言 `definition_mismatch_count == 0`）。
        branch_coverage: 规范四分支覆盖率摘要（`root` / `pass1` / `pass2` / `disrupt`）。
        ptr_valid_rate: 后续实体指针成功重映射有效率。
        ptr_masked_rate: 后续实体指针因不可映射或关闭监督被屏蔽比例。
        legal_disruption_rate: 当前优先权/交锋窗内对手实际合法反制率。
        abstained_rate: 教师不确定度弃权帧占比。
        rejection_reasons: 帧级与指针级拒收/过滤原因计数统计。
        false_pass_label_count: 已激活规划槽中误标为 `PASS_BAIT` 但底层动词非 `Pass(1)` 的总数（硬断言 `== 0`）。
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
    ptr_remap_audit: dict[str, Any] = field(default_factory=dict)
    branch_coverage: dict[str, float] = field(default_factory=dict)
    ptr_valid_rate: float = 1.0
    ptr_masked_rate: float = 0.0
    legal_disruption_rate: float = 0.0
    abstained_rate: float = 0.0
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    false_pass_label_count: int = 0

    def to_audit_dict(self) -> dict[str, Any]:
        """导出可严格零 NaN JSON 序列化的完整可审计统计字典"""
        return {
            "snapshot_version": COT_DATASET_SNAPSHOT_VERSION,
            "num_episodes": self.num_episodes,
            "num_series": self.num_series,
            "num_frames": self.num_frames,
            "num_batches": self.num_batches,
            "abstained_frames": self.abstained_frames,
            "abstained_rate": self.abstained_rate,
            "counterfactual_frames": self.counterfactual_frames,
            "branch_coverage": dict(self.branch_coverage),
            "plan_slot_coverage": dict(self.plan_slot_coverage),
            "ptr_valid_rate": self.ptr_valid_rate,
            "ptr_masked_rate": self.ptr_masked_rate,
            "legal_disruption_rate": self.legal_disruption_rate,
            "false_pass_label_count": self.false_pass_label_count,
            "rejection_reasons": dict(self.rejection_reasons),
            "ptr_remap_audit": dict(self.ptr_remap_audit),
            "threat_pos_rates": dict(self.threat_pos_rates),
            "stance_counts": dict(self.stance_counts),
            "reserve_counts": dict(self.reserve_counts),
        }


@dataclass(frozen=True)
class _FramePublicSummary:
    """内部使用的单帧公开盘面、历史与动作摘要"""

    actor: int
    turn: int
    window_type: int
    chain_len: int
    steps_in_turn: int
    showdown_site: int
    showdown_bf_slot: int
    showdown_site_has_opp_concealed: bool | None
    is_my_turn: bool
    is_showdown: bool
    is_chain_window: bool
    own_score: int
    opp_score: int
    own_dist_to_win: int
    opp_dist_to_win: int
    own_avail_res: int
    opp_avail_res: int
    own_grave_count: int
    opp_grave_count: int
    opp_concealed: int
    own_board_units: int
    opp_board_units: int
    own_grave_units: int
    opp_grave_units: int
    bf_controllers: tuple[int, ...]
    has_history_events: bool
    history_rows: tuple[tuple[int, int, int, int, int, int], ...]
    num_cands: int
    chosen_wire_verb: int
    chosen_ptr: int
    chosen_secondary_ptr: int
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


def _extract_wire_verb_and_ptrs(path: np.ndarray) -> tuple[int, int, int]:
    """从规范路径 `[L, 4]` 提取主动作动词、主体实体指针与目标实体指针（缺失为 `-1`）"""
    verb = _VERB_STOP
    primary_ptr = -1
    secondary_ptr = -1
    for row in path:
        kind, value = int(row[0]), int(row[1])
        if kind == 0 and verb == _VERB_STOP:
            verb = value
        elif kind == 1:
            if primary_ptr < 0:
                primary_ptr = value
            elif secondary_ptr < 0:
                secondary_ptr = value
    return verb, primary_ptr, secondary_ptr


def _extract_wire_verb_and_ptr(path: np.ndarray) -> tuple[int, int]:
    """从规范路径 `[L, 4]` 提取主动作动词与首个实体指针（无指针返回 `-1`）"""
    verb, primary_ptr, _ = _extract_wire_verb_and_ptrs(path)
    return verb, primary_ptr


def _wire_verb_to_plan_verb(verb: int, *, reserve_bucket: int = 0) -> int | None:
    """将 `feat4` 底层动作动词统一经 `cot_v8.map_wire_verb_to_plan_verb` 映射（未映射动词返回 `None`）"""
    mapped = map_wire_verb_to_plan_verb(verb)
    if mapped is None:
        return None
    if mapped == PlanVerb.HOLD_DEFEND:
        return int(PlanVerb.HOLD_DEFEND) if reserve_bucket >= 1 else int(PlanVerb.END_PLAN)
    return int(mapped)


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
        `(plan_verb_id, entity_ptr)`；未映射动词回退占位 `PlanVerb.END_PLAN`（绝不写 `PASS_BAIT`）且指针为 `-1`。
    """
    arr = np.asarray(path, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        return int(PlanVerb.END_PLAN), -1
    verb, ptr, _ = _extract_wire_verb_and_ptrs(arr)
    plan_verb = _wire_verb_to_plan_verb(verb, reserve_bucket=reserve_bucket)
    if plan_verb is None or plan_verb in {int(PlanVerb.PASS_BAIT), int(PlanVerb.HOLD_DEFEND), int(PlanVerb.END_PLAN)}:
        return (int(PlanVerb.END_PLAN) if plan_verb is None else plan_verb), -1
    return plan_verb, ptr


def _wire_path_to_plan_step_dual(
    path: np.ndarray | Sequence[Sequence[int]],
    *,
    reserve_bucket: int = 0,
) -> tuple[int, int | None, int, int]:
    """将 `feat4` 规范动作路径映射为 `(raw_wire_verb, plan_verb_or_none, primary_ptr, secondary_ptr)` 四元组"""
    arr = np.asarray(path, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 4:
        return -1, None, -1, -1
    verb, p1, p2 = _extract_wire_verb_and_ptrs(arr)
    plan_verb = _wire_verb_to_plan_verb(verb, reserve_bucket=reserve_bucket)
    if plan_verb is None or plan_verb in {int(PlanVerb.PASS_BAIT), int(PlanVerb.HOLD_DEFEND), int(PlanVerb.END_PLAN)}:
        return verb, plan_verb, -1, -1
    return verb, plan_verb, p1, p2


def extract_frame_entity_identities(obs: Mapping[str, Any]) -> list[FrameEntityIdentity]:
    """从单帧公开 `feat4` 观察提取全部 Token 的稳定公开身份（含 `InZone` 容器归属）

    Args:
        obs: 单帧公开 `feat4` 观察字典。

    Returns:
        与 `token_header` 行序一一对应的 `FrameEntityIdentity` 列表。
    """
    inner = _unwrap_obs(obs)
    headers = np.asarray(inner["token_header"], dtype=np.int64)
    entities = np.asarray(inner["entity_dyn"], dtype=np.int64)
    n_tok = int(headers.shape[0])
    if n_tok == 0:
        return []
    rel_flat = np.asarray(inner["rel_bitmask_u16"], dtype=np.uint16)
    rel_mat = rel_flat.reshape(n_tok, n_tok) if rel_flat.size == n_tok * n_tok else np.zeros((n_tok, n_tok), np.uint16)

    kind_ordinals = np.zeros(n_tok, dtype=np.int64)
    kind_counter: Counter[int] = Counter()
    for t in range(n_tok):
        k = int(headers[t, _TH_KIND])
        kind_ordinals[t] = kind_counter[k]
        kind_counter[k] += 1

    # 对每个 Token 按 `Relation::InZone` 位 (`rel_mat[tok, zone] & 1`) 查其所属容器。
    in_zone_mask = (rel_mat & _REL_IN_ZONE_FWD) != 0
    identities: list[FrameEntityIdentity] = []
    for t in range(n_tok):
        parents = np.flatnonzero(in_zone_mask[t])
        if parents.size > 0:
            z = int(parents[0])
            iz_kind = int(headers[z, _TH_KIND])
            iz_def = int(headers[z, _TH_DEFINITION])
            iz_ord = int(kind_ordinals[z])
            iz_own = int(entities[z, _E_IS_OWN])
        else:
            iz_kind = -1
            iz_def = -1
            iz_ord = -1
            iz_own = -1

        identities.append(
            FrameEntityIdentity(
                token_idx=t,
                kind=int(headers[t, _TH_KIND]),
                role=int(headers[t, _TH_ROLE]),
                local_position=int(headers[t, _TH_LOCAL_POS]),
                definition=int(headers[t, _TH_DEFINITION]),
                is_own=int(entities[t, _E_IS_OWN]),
                controller_is_own=int(entities[t, _E_CONTROLLER_IS_OWN]),
                in_zone_kind=iz_kind,
                in_zone_def=iz_def,
                in_zone_ordinal=iz_ord,
                in_zone_is_own=iz_own,
                kind_ordinal=int(kind_ordinals[t]),
                is_face_down_hidden=int(entities[t, _E_IS_FACE_DOWN_HIDDEN]),
                curr_atk=int(entities[t, _E_CURR_ATK]),
                damage_taken=int(entities[t, _E_DAMAGE_TAKEN]),
                is_exhausted=int(entities[t, _E_IS_EXHAUSTED]),
                zone_kind_attr=int(entities[t, _E_ZONE_KIND]),
            )
        )
    return identities


def _is_plausible_card_zone_lineage(cur_zone: int, fut_zone: int) -> bool:
    """判断同一实体卡牌从当前帧区域到同回合未来帧区域的物理迁移是否合理"""
    if cur_zone < 0 or fut_zone < 0 or cur_zone == fut_zone:
        return True
    if fut_zone == _TK_HAND:
        # 未来帧仍在手牌中的牌，若当前帧不在手牌则极可能是新抽到的另一张同名副本。
        return False
    if fut_zone == _TK_LEGEND_CHAMPION:
        return False
    if cur_zone in {_TK_GRAVEYARD, _TK_TEMPORARY}:
        return False
    if cur_zone == _TK_HAND:
        return fut_zone in {_TK_BASE, _TK_BATTLEFIELD, _TK_GRAVEYARD, _TK_TEMPORARY}
    if cur_zone == _TK_LEGEND_CHAMPION:
        return fut_zone in {_TK_BASE, _TK_BATTLEFIELD, _TK_GRAVEYARD}
    if cur_zone in _BOARD_CONTAINER_KINDS:
        return fut_zone in {_TK_BASE, _TK_BATTLEFIELD, _TK_GRAVEYARD}
    return False


def remap_entity_ptr(
    cur_identities: Sequence[FrameEntityIdentity],
    fut_identities: Sequence[FrameEntityIdentity],
    fut_ptr: int,
    *,
    same_viewer: bool = True,
) -> tuple[int, str]:
    """将未来帧的实体指针 `fut_ptr` 精确唯一重映射回当前帧 Token 索引

    仅当目标在当前帧唯一命中且通过 `TokenKind` 与 `definition` 硬一致性检验时返回
    `(cur_idx, "ok")`；新抽卡牌、衍生物、临时选项或无法消歧的同名多副本一律返回
    `(-1, reason)`，绝不输出错位索引。

    Args:
        cur_identities: 当前帧公开实体身份列表。
        fut_identities: 未来帧公开实体身份列表。
        fut_ptr: 未来帧动作路径中的实体 Token 索引。
        same_viewer: 两帧是否处于同一观察席位视角（默认 `True`）。

    Returns:
        `(mapped_cur_ptr, status)`，映射成功时 `status == "ok"` 且 `mapped_cur_ptr >= 0`。
    """
    if fut_ptr < 0 or fut_ptr >= len(fut_identities):
        return -1, "missing_or_newly_drawn"
    f = fut_identities[fut_ptr]
    f_own = f.is_own if same_viewer else (1 - f.is_own)

    def _finalize(cand: FrameEntityIdentity) -> tuple[int, str]:
        if cand.kind != f.kind:
            raise AssertionError(f"remapped TokenKind mismatch: cur={cand.kind} vs fut={f.kind}")
        if f.definition >= 0 and cand.definition != f.definition:
            raise AssertionError(f"remapped definition mismatch: cur={cand.definition} vs fut={f.definition}")
        return cand.token_idx, "ok"

    # 1) 帧内临时提示选项与历史事件绝不跨帧映射。
    if f.kind in _EPHEMERAL_TOKEN_KINDS:
        return -1, "ephemeral_or_hidden"

    # 2) 连锁项仅在当前帧已存在且定义/位置/归属唯一一致时允许重映射。
    if f.kind == _TK_CHAIN_ITEM:
        if f.definition < 0:
            return -1, "ephemeral_or_hidden"
        matches = [
            c
            for c in cur_identities
            if c.kind == _TK_CHAIN_ITEM
            and c.definition == f.definition
            and c.is_own == f_own
            and c.local_position == f.local_position
        ]
        return _finalize(matches[0]) if len(matches) == 1 else (-1, "ephemeral_or_hidden")

    # 3) 战场容器：`is_own`/`controller_is_own` 可随易主变化，按 `(definition, local_position, kind_ordinal)` 精确匹配。
    if f.kind == _TK_BATTLEFIELD:
        exact = [
            c
            for c in cur_identities
            if c.kind == _TK_BATTLEFIELD
            and c.definition == f.definition
            and c.local_position == f.local_position
            and c.kind_ordinal == f.kind_ordinal
        ]
        if len(exact) == 1:
            return _finalize(exact[0])
        if f.definition >= 0:
            by_def = [
                c
                for c in cur_identities
                if c.kind == _TK_BATTLEFIELD and c.definition == f.definition and c.local_position == f.local_position
            ]
            if len(by_def) == 1:
                return _finalize(by_def[0])
            if len(by_def) > 1:
                return -1, "ambiguous_duplicate"
        return -1, "missing_or_newly_drawn"

    # 4) 归属作用域固定容器（Player / LegendChampion / Base / Hand / Graveyard）。
    if f.kind in _OWNER_SCOPED_CONTAINER_KINDS:
        matches = [
            c
            for c in cur_identities
            if c.kind == f.kind
            and c.is_own == f_own
            and c.local_position == f.local_position
            and c.definition == f.definition
        ]
        if len(matches) == 1:
            return _finalize(matches[0])
        return -1, ("ambiguous_duplicate" if len(matches) > 1 else "missing_or_newly_drawn")

    # 5) 全局唯一容器（GameState / Chain / History）。
    if f.kind in _GLOBAL_SINGLETON_KINDS:
        matches = [c for c in cur_identities if c.kind == f.kind and c.local_position == f.local_position]
        if len(matches) == 1:
            return _finalize(matches[0])
        return -1, ("ambiguous_duplicate" if len(matches) > 1 else "missing_or_newly_drawn")

    # 6) 临时声明区容器。
    if f.kind == _TK_TEMPORARY:
        matches = [
            c
            for c in cur_identities
            if c.kind == _TK_TEMPORARY
            and c.is_own == f_own
            and c.local_position == f.local_position
            and c.zone_kind_attr == f.zone_kind_attr
        ]
        if len(matches) == 1:
            return _finalize(matches[0])
        return -1, ("ambiguous_duplicate" if len(matches) > 1 else "missing_or_newly_drawn")

    # 7) 卡牌实体（`TokenKind::Card == 10`）：先按 `(kind, definition, is_own)` 召回，再校验区域迁移并分级消歧。
    if f.kind == _TK_CARD:
        if f.definition < 0:
            return -1, "ephemeral_or_hidden"
        same_def = [
            c for c in cur_identities if c.kind == _TK_CARD and c.definition == f.definition and c.is_own == f_own
        ]
        if not same_def:
            return -1, "missing_or_newly_drawn"
        plausible = [c for c in same_def if _is_plausible_card_zone_lineage(c.in_zone_kind, f.in_zone_kind)]
        if not plausible:
            return -1, "implausible_zone_transition"
        if len(plausible) == 1:
            return _finalize(plausible[0])

        # 多副本分级消歧：任一消歧级精确收敛至 1 个候选才接受，绝不猜测。
        disambiguation_tiers = (
            lambda c: (
                c.in_zone_kind == f.in_zone_kind
                and c.in_zone_ordinal == f.in_zone_ordinal
                and c.local_position == f.local_position
                and c.is_face_down_hidden == f.is_face_down_hidden
            ),
            lambda c: (
                c.in_zone_kind == f.in_zone_kind
                and c.in_zone_ordinal == f.in_zone_ordinal
                and c.is_face_down_hidden == f.is_face_down_hidden
            ),
            lambda c: c.in_zone_kind == f.in_zone_kind and c.local_position == f.local_position,
            lambda c: c.in_zone_kind == f.in_zone_kind,
            lambda c: (
                c.in_zone_kind == f.in_zone_kind
                and c.in_zone_ordinal == f.in_zone_ordinal
                and c.curr_atk == f.curr_atk
                and c.damage_taken == f.damage_taken
                and c.is_exhausted == f.is_exhausted
            ),
        )
        for pred in disambiguation_tiers:
            narrowed = [c for c in plausible if pred(c)]
            if len(narrowed) == 1:
                return _finalize(narrowed[0])
        return -1, "ambiguous_duplicate"

    return -1, "missing_or_newly_drawn"


def count_board_and_graveyard_units(obs: Mapping[str, Any]) -> tuple[int, int, int, int]:
    """按 Rust `Relation::InZone` 位精确统计双方场上（Base/Battlefield）与墓地单位数

    彻底废弃错误的 `entity_dyn.zone_kind >= 0` 逻辑，严格解析 `rel_bitmask_u16` 的
    `Relation::InZone` 正向位（`bits[tok * L + zone] & 1`），仅统计位于
    `TokenKind::Base (3)`、`TokenKind::Battlefield (4)` 或 `TokenKind::Graveyard (8)` 内
    的明面非资源单位牌（`TokenKind::Card (10)` 且 `EntityRole::Unit (0)`），
    并按 `controller_is_own`（缺省 `-1` 时回退 `is_own`）精确区分己方与对手。

    Args:
        obs: 单帧公开 `feat4` 观察字典。

    Returns:
        `(own_board_units, opp_board_units, own_grave_units, opp_grave_units)` 四元组。
    """
    inner = _unwrap_obs(obs)
    headers = np.asarray(inner["token_header"], dtype=np.int64)
    entities = np.asarray(inner["entity_dyn"], dtype=np.int64)
    n_tok = int(headers.shape[0])
    if n_tok == 0 or entities.size == 0:
        return 0, 0, 0, 0

    rel_flat = np.asarray(inner["rel_bitmask_u16"], dtype=np.uint16)
    if rel_flat.size != n_tok * n_tok:
        return 0, 0, 0, 0
    rel_mat = rel_flat.reshape(n_tok, n_tok)

    kinds = headers[:, _TH_KIND]
    roles = headers[:, _TH_ROLE]
    is_unit_card = (
        (kinds == _TK_CARD)
        & (roles == _ROLE_UNIT)
        & (entities[:, _E_IS_RESOURCE] == 0)
        & (entities[:, _E_IS_FACE_DOWN_HIDDEN] == 0)
    )
    if not bool(is_unit_card.any()):
        return 0, 0, 0, 0

    ctrl_col = entities[:, _E_CONTROLLER_IS_OWN]
    is_own = np.where(ctrl_col >= 0, ctrl_col == 1, entities[:, _E_IS_OWN] == 1)

    board_zones = (kinds == _TK_BASE) | (kinds == _TK_BATTLEFIELD)
    if bool(board_zones.any()):
        in_board = ((rel_mat[:, board_zones] & _REL_IN_ZONE_FWD) != 0).any(axis=1)
        own_board = int(np.count_nonzero(is_unit_card & in_board & is_own))
        opp_board = int(np.count_nonzero(is_unit_card & in_board & (~is_own)))
    else:
        own_board = 0
        opp_board = 0

    grave_zones = kinds == _TK_GRAVEYARD
    if bool(grave_zones.any()):
        in_grave = ((rel_mat[:, grave_zones] & _REL_IN_ZONE_FWD) != 0).any(axis=1)
        own_grave = int(np.count_nonzero(is_unit_card & in_grave & is_own))
        opp_grave = int(np.count_nonzero(is_unit_card & in_grave & (~is_own)))
    else:
        own_grave = 0
        opp_grave = 0

    return own_board, opp_board, own_grave, opp_grave


def _summarize_public_frame(frame: CoTEpisodeFrame) -> _FramePublicSummary:
    """从单帧 `feat4` 缓冲、关系图、历史事件与执行动作提取公开盘面摘要"""
    obs = _unwrap_obs(frame.obs)
    glob = np.asarray(obs["global"], dtype=np.int64)
    players = np.asarray(obs["global_player"], dtype=np.int64)
    if glob.shape[0] != 1 or players.shape[0] != 2:
        raise ValueError("each CoTEpisodeFrame.obs must contain exactly 1 frame (global[1], global_player[2])")
    g = glob[0]
    p_own = players[0]
    p_opp = players[1]

    window_type = int(g[_G_WINDOW_TYPE])
    chain_len = int(g[_G_CHAIN_LEN])
    steps_in_turn = int(g[_G_STEPS_IN_TURN])
    showdown_site = int(g[_G_SHOWDOWN_SITE])
    is_chain = bool(int(g[_G_IS_CHAIN_WINDOW]) != 0 or chain_len > 0 or window_type == 3)
    is_showdown = bool(window_type in _SHOWDOWN_ONLY_WINDOWS or showdown_site >= 0)

    headers = np.asarray(obs["token_header"], dtype=np.int64)
    entities = np.asarray(obs["entity_dyn"], dtype=np.int64)
    bf_indices = np.flatnonzero(headers[:, _TH_KIND] == _TK_BATTLEFIELD) if headers.size > 0 else np.empty(0, np.int64)
    bf_controllers = tuple(int(entities[int(b), _E_CONTROLLER_IS_OWN]) for b in bf_indices)

    showdown_bf_slot = -1
    showdown_site_has_opp_concealed: bool | None = None
    if showdown_site >= 0 and bf_indices.size > 0:
        matches = np.flatnonzero(bf_indices == showdown_site)
        if matches.size > 0:
            showdown_bf_slot = int(matches[0])
        if showdown_site < entities.shape[0]:
            # 仅当任一战场记录了公开盖伏槽计数时才将其作为精确站点线索（兼容极简合成测试 obs）。
            total_bf_opp_conc = int(entities[bf_indices, _E_CONCEALED_SLOTS_OPP].sum())
            if total_bf_opp_conc > 0:
                showdown_site_has_opp_concealed = int(entities[showdown_site, _E_CONCEALED_SLOTS_OPP]) > 0

    own_board, opp_board, own_grave, opp_grave = count_board_and_graveyard_units(obs)

    hist_arr = np.asarray(obs["history_event"], dtype=np.int64)
    history_rows: list[tuple[int, int, int, int, int, int]] = []
    if hist_arr.size > 0:
        for row in hist_arr:
            history_rows.append(
                (
                    int(row[_H_VERB]),
                    int(row[_H_ACTOR_IS_OWN]),
                    int(row[_H_TURNS_AGO]),
                    int(row[_H_STEPS_AGO]),
                    int(row[_H_SCORE_DELTA]),
                    int(row[_H_UNITS_DESTROYED]),
                )
            )

    offsets = np.asarray(frame.sequences["offsets"], dtype=np.int64)
    num_cands = len(offsets) - 1
    chosen_path = _candidate_path(frame.sequences, frame.chosen_cand_idx)
    chosen_verb, chosen_ptr, chosen_secondary_ptr = _extract_wire_verb_and_ptrs(chosen_path)

    return _FramePublicSummary(
        actor=int(frame.actor),
        turn=int(frame.turn if frame.turn >= 0 else g[_G_TURN]),
        window_type=window_type,
        chain_len=chain_len,
        steps_in_turn=steps_in_turn,
        showdown_site=showdown_site,
        showdown_bf_slot=showdown_bf_slot,
        showdown_site_has_opp_concealed=showdown_site_has_opp_concealed,
        is_my_turn=bool(int(g[_G_IS_MY_TURN]) != 0),
        is_showdown=is_showdown,
        is_chain_window=is_chain,
        own_score=int(p_own[_P_SCORE]),
        opp_score=int(p_opp[_P_SCORE]),
        own_dist_to_win=int(p_own[_P_DIST_TO_WIN]),
        opp_dist_to_win=int(p_opp[_P_DIST_TO_WIN]),
        own_avail_res=int(p_own[_P_AVAIL_RES]),
        opp_avail_res=int(p_opp[_P_AVAIL_RES]),
        own_grave_count=int(p_own[_P_GRAVEYARD_COUNT]),
        opp_grave_count=int(p_opp[_P_GRAVEYARD_COUNT]),
        opp_concealed=int(p_opp[_P_CONCEALED]),
        own_board_units=own_board,
        opp_board_units=opp_board,
        own_grave_units=own_grave,
        opp_grave_units=opp_grave,
        bf_controllers=bf_controllers,
        has_history_events=len(history_rows) > 0,
        history_rows=tuple(history_rows),
        num_cands=num_cands,
        chosen_wire_verb=chosen_verb,
        chosen_ptr=chosen_ptr,
        chosen_secondary_ptr=chosen_secondary_ptr,
        is_passive=chosen_verb in _PASSIVE_WIRE_VERBS,
    )


def derive_immediate_opp_threats(
    frame: CoTEpisodeFrame,
    *,
    opp_avail_res: int,
    is_showdown: bool,
    is_chain_window: bool = False,
    showdown_bf_slot: int = -1,
    showdown_site_has_opp_concealed: bool | None = None,
) -> np.ndarray:
    """从特权暗区张量或重放暗手元数据推导 6 维非退化即时对手威胁二值标签（索引 `0..5`）

    严格分离「拥有」「当前窗口合法可用且付得起」「能否实质影响交锋结果」，彻底移除退化为公开
    `opp_concealed > 0` 的 `| is_hidden | (opp_avail_res >= 1)` 捷径与普通 4 攻手牌单位误标。

    Args:
        frame: 含 `priv_feat`/`priv_mask` 或 `opp_hand_cards`/`opp_concealed_cards` 的决策帧。
        opp_avail_res: 当前对手公开可用资源数。
        is_showdown: 当前是否处于交锋窗口。
        is_chain_window: 当前是否处于连锁响应窗口。
        showdown_bf_slot: 当前交锋所在战场槽位序位（`0`/`1`/`2`，非交锋时 `-1`）。
        showdown_site_has_opp_concealed: 公开战场属性是否显示当前交锋点存在对手盖伏牌（未知时 `None`）。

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
            is_spell = active[:, _PRIV_IS_SPELL] > 0.5
            is_reaction = active[:, _PRIV_IS_REACTION] > 0.5

            # 0) 真正合法可用且付得起的反应牌（不把普通慢速法术混入反应牌）。
            playable_react = is_opp_hand & is_reaction & can_afford
            # 1) 交锋窗口可用动作（反应牌，或交锋窗内可支付法术）。
            playable_action = playable_react | (is_opp_hand & is_spell & can_afford & bool(is_showdown))

            # 2) 盖伏牌严格要求 `can_afford` 且处于/可作用于当前交锋或合法连锁翻盖窗。
            bf_onehot = active[:, _PRIV_BF_SLOT_START:_PRIV_BF_SLOT_END] > 0.5
            has_bf_tag = bf_onehot.any(axis=1)
            if is_showdown:
                if 0 <= showdown_bf_slot < (_PRIV_BF_SLOT_END - _PRIV_BF_SLOT_START):
                    site_ok = np.where(has_bf_tag, bf_onehot[:, showdown_bf_slot], True)
                else:
                    site_ok = np.ones(active.shape[0], dtype=np.bool_)
                if showdown_site_has_opp_concealed is False:
                    site_ok = site_ok & has_bf_tag & False
                conc_ready = is_opp_conc & can_afford & site_ok
            elif is_chain_window:
                conc_ready = is_opp_conc & can_afford & (is_reaction | is_spell)
            else:
                conc_ready = np.zeros(active.shape[0], dtype=np.bool_)

            # 3) 当前窗口可打断/反制威胁。
            can_disrupt = playable_react | conc_ready | (playable_action & bool(is_showdown or is_chain_window))
            # 4) 能实质影响交锋结果的合法响应/翻盖/战技（严禁把普通 4 攻慢速手牌单位标为交锋翻盘！）。
            combat_swing = playable_react | conc_ready | (playable_action & bool(is_showdown))
            # 5) 暗手高费终结威胁。
            finisher = is_opp_hand & ((energy >= 5.0 - 1e-4) | (might >= 6.0 - 1e-4))

            has_playable_reaction = bool(playable_react.any())
            has_playable_action = bool(playable_action.any())
            has_concealed_ready = bool(conc_ready.any())
            has_can_disrupt = bool(can_disrupt.any())
            has_combat_swing = bool(combat_swing.any())
            has_high_cost_finisher = bool(finisher.any())
    else:
        for card in frame.opp_hand_cards or ():
            energy = float(card.get("energy", 0.0))
            might = float(card.get("might", 0.0))
            is_spell = bool(card.get("is_spell", False))
            is_reaction = bool(card.get("is_reaction", False))
            has_action_key = "is_action" in card
            is_action = bool(card.get("is_action", False))
            afford = bool(card.get("can_afford", energy <= float(opp_avail_res) + 1e-4))
            if is_reaction and afford:
                has_playable_reaction = True
                has_playable_action = True
                has_can_disrupt = True
                has_combat_swing = True
            if afford and (is_action or (not has_action_key and is_spell and is_showdown)):
                has_playable_action = True
                if is_showdown or is_chain_window:
                    has_can_disrupt = True
                if is_showdown:
                    has_combat_swing = True
            if energy >= 5.0 - 1e-4 or might >= 6.0 - 1e-4:
                has_high_cost_finisher = True

        for card in frame.opp_concealed_cards or ():
            energy = float(card.get("energy", 0.0))
            is_spell = bool(card.get("is_spell", False))
            is_reaction = bool(card.get("is_reaction", False))
            afford = bool(card.get("can_afford", energy <= float(opp_avail_res) + 1e-4))
            if not afford:
                continue
            bf_slot_raw = card.get("battlefield_slot")
            if is_showdown:
                if bf_slot_raw is not None and showdown_bf_slot >= 0:
                    site_match = int(bf_slot_raw) == showdown_bf_slot
                elif showdown_site_has_opp_concealed is False:
                    site_match = False
                else:
                    site_match = True
                card_ready = site_match
            elif is_chain_window:
                card_ready = is_reaction or is_spell
            else:
                card_ready = False
            if card_ready:
                has_concealed_ready = True
                has_can_disrupt = True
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
    """从同局 `idx` 之后的真实轨迹回溯推导 4 维未来对手威胁标签（索引 `6..9`）

    - `OPP_WILL_RESPOND_WINDOW`（6）与 `OPP_WILL_FLIP_CONCEALED`（7）严格限定在紧随 `idx`
      的当前优先权链/交锋窗口内，一旦优先权回到 `Main` 窗口或交锋/连锁结算清栈即停止扫描；
    - `OPP_WILL_FLIP_SITE_OR_KILL`（8）优先直读内核 `history_event` 的 `units_destroyed > 0`、
      `score_delta`、战场易主与 `Graveyard` 进墓地增量，严格区分真实击杀阵亡与撤退/回手/自祭。
    """
    cur = summaries[idx]
    will_respond_window = False
    will_flip_concealed = False
    will_flip_site_or_kill = False
    next_turn_score_threat = False

    in_immediate_window = True
    entered_response_window = cur.is_showdown or cur.is_chain_window
    active_showdown_site = cur.showdown_site
    saw_opp_or_combat = cur.is_showdown or cur.is_chain_window

    n = len(summaries)
    for j in range(idx + 1, n):
        nxt = summaries[j]
        turn_gap = nxt.turn - cur.turn
        if turn_gap > 1:
            break

        # ======================================================================
        # 1) 当前优先权链/交锋窗口扫描（dims 6 & 7）：回到 Main 或清栈/切换交锋点即刻停止！
        # ======================================================================
        if in_immediate_window:
            if turn_gap > 0:
                in_immediate_window = False
            elif nxt.window_type == _WINDOW_MAIN and not nxt.is_showdown and not nxt.is_chain_window:
                in_immediate_window = False
            elif active_showdown_site >= 0 and nxt.showdown_site >= 0 and nxt.showdown_site != active_showdown_site:
                in_immediate_window = False
            elif entered_response_window and not nxt.is_showdown and not nxt.is_chain_window and nxt.chain_len == 0:
                in_immediate_window = False

        # 计算从 `cur` 到 `nxt` 之间经历的同回合公开步数，用于精确定位新增 `history_event`。
        if turn_gap == 0 and cur.steps_in_turn >= 0 and nxt.steps_in_turn > cur.steps_in_turn:
            elapsed_steps = nxt.steps_in_turn - cur.steps_in_turn
        else:
            elapsed_steps = j - idx

        if in_immediate_window:
            if nxt.is_showdown or nxt.is_chain_window:
                entered_response_window = True
                if active_showdown_site < 0 and nxt.showdown_site >= 0:
                    active_showdown_site = nxt.showdown_site
            if nxt.actor != cur.actor:
                if not nxt.is_passive and nxt.chosen_wire_verb != _VERB_RESOURCE_RECYCLE:
                    will_respond_window = True
                if nxt.chosen_wire_verb == _VERB_REVEAL_OR_FLIP:
                    will_flip_concealed = True
            elif nxt.opp_concealed < cur.opp_concealed:
                will_flip_concealed = True

            # 同步检视当前窗口内新增 `history_event`，防强制快进吞掉对手翻盖记录。
            for ev_verb, ev_actor_own, ev_turns_ago, ev_steps_ago, _ev_sd, _ev_dest in nxt.history_rows:
                if ev_turns_ago != 0 or ev_steps_ago >= elapsed_steps:
                    continue
                ev_is_opp = (ev_actor_own == 0) if nxt.actor == cur.actor else (ev_actor_own == 1)
                if ev_is_opp and ev_verb == _VERB_REVEAL_OR_FLIP:
                    will_flip_concealed = True
                    will_respond_window = True

        # ======================================================================
        # 2) 同回合战场易主 / 对手得分 / 真实单位击杀判定（dim 8）与两回合内抢分威胁（dim 9）
        # ======================================================================
        same_seat = nxt.actor == cur.actor
        opp_score_now = nxt.opp_score if same_seat else nxt.own_score
        opp_dist_now = nxt.opp_dist_to_win if same_seat else nxt.own_dist_to_win
        own_units_now = nxt.own_board_units if same_seat else nxt.opp_board_units
        own_grave_units_now = nxt.own_grave_units if same_seat else nxt.opp_grave_units
        own_grave_count_now = nxt.own_grave_count if same_seat else nxt.opp_grave_count

        if turn_gap == 0:
            if nxt.is_showdown or nxt.is_chain_window or (not same_seat and not nxt.is_passive):
                saw_opp_or_combat = True

            if opp_score_now > cur.opp_score:
                will_flip_site_or_kill = True

            # 检查是否有战场控制权翻转为对手控制（`cur` 视角下由非 `0` 变为 `0`）。
            if cur.bf_controllers and len(cur.bf_controllers) == len(nxt.bf_controllers):
                for c_ctrl, n_ctrl_raw in zip(cur.bf_controllers, nxt.bf_controllers, strict=True):
                    n_ctrl = n_ctrl_raw if same_seat else (-1 if n_ctrl_raw < 0 else (1 - n_ctrl_raw))
                    if c_ctrl != 0 and n_ctrl == 0:
                        will_flip_site_or_kill = True
                        break

            own_entered_grave = (own_grave_units_now > cur.own_grave_units) or (
                own_units_now < cur.own_board_units and own_grave_count_now > cur.own_grave_count
            )
            if nxt.has_history_events:
                for _ev_verb, ev_actor_own, ev_turns_ago, ev_steps_ago, ev_sd, ev_dest in nxt.history_rows:
                    if ev_turns_ago != 0 or ev_steps_ago >= elapsed_steps:
                        continue
                    ev_is_opp = (ev_actor_own == 0) if same_seat else (ev_actor_own == 1)
                    if ev_is_opp and ev_sd > 0:
                        will_flip_site_or_kill = True
                    if ev_dest > 0 and (ev_is_opp or saw_opp_or_combat):
                        if own_entered_grave or own_units_now < cur.own_board_units:
                            will_flip_site_or_kill = True
            elif saw_opp_or_combat and own_units_now < cur.own_board_units and own_entered_grave:
                will_flip_site_or_kill = True

        if opp_score_now > cur.opp_score or opp_dist_now < cur.opp_dist_to_win:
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
            if map_wire_verb_to_plan_verb(nxt.chosen_wire_verb) in _COMMIT_PLAN_VERBS:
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
    identities: Sequence[Sequence[FrameEntityIdentity]],
    *,
    reserve_bucket: int,
    supervise_followup_ptrs: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """从同局后续步推导 4 槽条件浅树目标，跨帧精确重映射实体指针并强制零 `PASS_BAIT` 误标

    Returns:
        `(plan_verbs [4], plan_ptrs [4], plan_step_mask [4], plan_ptr_mask [4],
        plan_secondary_ptrs [4], plan_secondary_ptr_mask [4], plan_wire_verbs [4], ptr_audit)`。
    """
    verbs = np.full(PLAN_SLOTS, int(PlanVerb.END_PLAN), dtype=np.int64)
    ptrs = np.full(PLAN_SLOTS, -1, dtype=np.int64)
    step_mask = np.zeros(PLAN_SLOTS, dtype=np.float32)
    ptr_mask = np.zeros(PLAN_SLOTS, dtype=np.float32)
    sec_ptrs = np.full(PLAN_SLOTS, -1, dtype=np.int64)
    sec_ptr_mask = np.zeros(PLAN_SLOTS, dtype=np.float32)
    wire_verbs = np.full(PLAN_SLOTS, -1, dtype=np.int64)

    audit: dict[str, Any] = {
        "total_followup_ptr_attempts": 0,
        "remapped_ok": 0,
        "masked_unmappable": 0,
        "masked_disabled": 0,
        "no_ptr_steps": 0,
        "definition_mismatch_count": 0,
        "unmapped_wire_verb_masked": 0,
        "false_pass_label_count": 0,
        "unmappable_reasons": {k: 0 for k in _UNMAPPABLE_REASON_KEYS},
        "secondary_ptr_attempts": 0,
        "secondary_remapped_ok": 0,
        "secondary_masked_unmappable": 0,
        "secondary_masked_disabled": 0,
        "secondary_definition_mismatch_count": 0,
    }

    cur = summaries[idx]
    cur_frame = frames[idx]
    cur_ids = identities[idx]
    root_wire_v, root_v, root_p1, root_p2 = _wire_path_to_plan_step_dual(
        _candidate_path(cur_frame.sequences, cur_frame.chosen_cand_idx),
        reserve_bucket=reserve_bucket,
    )
    if root_p1 >= len(cur_ids):
        root_p1 = -1
    if root_p2 >= len(cur_ids):
        root_p2 = -1
    s0 = int(PlanBranchSlot.ROOT_STEP)
    wire_verbs[s0] = root_wire_v
    if root_v is None:
        # 未映射底层动词（如 ResourceTap=18 / AcceptOrPay=3）：占位 END_PLAN 绝不写 PASS_BAIT，并屏蔽规划与指针！
        verbs[s0] = int(PlanVerb.END_PLAN)
        ptrs[s0] = -1
        sec_ptrs[s0] = -1
        step_mask[s0] = 0.0
        ptr_mask[s0] = 0.0
        if not cur_frame.abstained:
            audit["unmapped_wire_verb_masked"] += 1
    else:
        verbs[s0] = root_v
        ptrs[s0] = root_p1
        sec_ptrs[s0] = root_p2
        if not cur_frame.abstained:
            step_mask[s0] = 1.0
            ptr_mask[s0] = 1.0
            if root_p2 >= 0:
                sec_ptr_mask[s0] = 1.0

    # 扫描同回合后续步，区分“对手未打断的主线后续步”与“对手立即响应反制后的应对步”。
    opp_disrupted = False
    pass_followups: list[tuple[int, int, int | None, int, int]] = []
    disrupt_followup: tuple[int, int, int | None, int, int] | None = None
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
                if not pass_followups:
                    opp_disrupted = True
                else:
                    # 对手是在我方已顺利执行后续主线步之后才打断，不属于当前帧 `idx` 的反制分支。
                    break
            continue
        fut_wire_v, step_v, fut_p1, fut_p2 = _wire_path_to_plan_step_dual(
            _candidate_path(frames[j].sequences, frames[j].chosen_cand_idx),
            reserve_bucket=reserve_bucket,
        )
        if opp_disrupted:
            if disrupt_followup is None:
                disrupt_followup = (j, fut_wire_v, step_v, fut_p1, fut_p2)
                break
        elif len(pass_followups) < 2:
            pass_followups.append((j, fut_wire_v, step_v, fut_p1, fut_p2))

    def _assign_followup(
        slot: PlanBranchSlot,
        fut_idx: int,
        fut_wire_v: int,
        step_v: int | None,
        fut_p1: int,
        fut_p2: int,
    ) -> None:
        s_i = int(slot)
        wire_verbs[s_i] = fut_wire_v
        if step_v is None:
            verbs[s_i] = int(PlanVerb.END_PLAN)
            ptrs[s_i] = -1
            step_mask[s_i] = 0.0
            ptr_mask[s_i] = 0.0
            audit["unmapped_wire_verb_masked"] += 1
            return

        verbs[s_i] = step_v
        step_mask[s_i] = 1.0
        fut_ids = identities[fut_idx]

        # 主实体指针（如 `Play(card)` / `Move(unit, ...)` 中的主体实体）。
        if fut_p1 < 0:
            ptrs[s_i] = -1
            ptr_mask[s_i] = 1.0 if supervise_followup_ptrs else 0.0
            audit["no_ptr_steps"] += 1
        elif not supervise_followup_ptrs:
            ptrs[s_i] = -1
            ptr_mask[s_i] = 0.0
            audit["total_followup_ptr_attempts"] += 1
            audit["masked_disabled"] += 1
        else:
            audit["total_followup_ptr_attempts"] += 1
            mapped_p1, status = remap_entity_ptr(cur_ids, fut_ids, fut_p1, same_viewer=True)
            if status == "ok":
                fut_def = fut_ids[fut_p1].definition
                cur_def = cur_ids[mapped_p1].definition
                if fut_def >= 0 and cur_def != fut_def:
                    audit["definition_mismatch_count"] += 1
                    raise AssertionError(f"followup primary ptr definition mismatch: cur={cur_def} vs fut={fut_def}")
                ptrs[s_i] = mapped_p1
                ptr_mask[s_i] = 1.0
                audit["remapped_ok"] += 1
            else:
                ptrs[s_i] = -1
                ptr_mask[s_i] = 0.0
                audit["masked_unmappable"] += 1
                audit["unmappable_reasons"][status] = audit["unmappable_reasons"].get(status, 0) + 1

        # 目标/目的地次指针审计（如 `Move(unit, battlefield)` / `Play(spell, target)`）。
        if fut_p2 >= 0:
            audit["secondary_ptr_attempts"] += 1
            if not supervise_followup_ptrs:
                sec_ptrs[s_i] = -1
                sec_ptr_mask[s_i] = 0.0
                audit["secondary_masked_disabled"] += 1
            else:
                mapped_p2, sec_status = remap_entity_ptr(cur_ids, fut_ids, fut_p2, same_viewer=True)
                if sec_status == "ok":
                    fut_def2 = fut_ids[fut_p2].definition
                    cur_def2 = cur_ids[mapped_p2].definition
                    if fut_def2 >= 0 and cur_def2 != fut_def2:
                        audit["secondary_definition_mismatch_count"] += 1
                        raise AssertionError(
                            f"followup secondary ptr definition mismatch: cur={cur_def2} vs fut={fut_def2}"
                        )
                    sec_ptrs[s_i] = mapped_p2
                    sec_ptr_mask[s_i] = 1.0
                    audit["secondary_remapped_ok"] += 1
                else:
                    sec_ptrs[s_i] = -1
                    sec_ptr_mask[s_i] = 0.0
                    audit["secondary_masked_unmappable"] += 1

    if not cur_frame.abstained:
        if opp_disrupted:
            # 仅观测到“对手反制”分支：监督 `IF_OPP_DISRUPTS`，严格屏蔽未观测的 `IF_OPP_PASS_1/2`。
            if disrupt_followup is not None:
                _assign_followup(PlanBranchSlot.IF_OPP_DISRUPTS, *disrupt_followup)
        else:
            # 仅观测到“对手不响应”分支：监督 `IF_OPP_PASS_1/2`，严格屏蔽未观测的 `IF_OPP_DISRUPTS`。
            if len(pass_followups) >= 1:
                _assign_followup(PlanBranchSlot.IF_OPP_PASS_1, *pass_followups[0])
                if len(pass_followups) >= 2:
                    _assign_followup(PlanBranchSlot.IF_OPP_PASS_2, *pass_followups[1])
                elif saw_turn_end:
                    s2 = int(PlanBranchSlot.IF_OPP_PASS_2)
                    wire_verbs[s2] = _VERB_STOP
                    verbs[s2] = int(PlanVerb.END_PLAN)
                    ptrs[s2] = -1
                    step_mask[s2] = 1.0
                    ptr_mask[s2] = 1.0 if supervise_followup_ptrs else 0.0
                    audit["no_ptr_steps"] += 1
            elif saw_turn_end:
                s1 = int(PlanBranchSlot.IF_OPP_PASS_1)
                wire_verbs[s1] = _VERB_STOP
                verbs[s1] = int(PlanVerb.END_PLAN)
                ptrs[s1] = -1
                step_mask[s1] = 1.0
                ptr_mask[s1] = 1.0 if supervise_followup_ptrs else 0.0
                audit["no_ptr_steps"] += 1

    if cur_frame.explicit_plan_ptr_mask is not None:
        ptr_mask = np.asarray(cur_frame.explicit_plan_ptr_mask, dtype=np.float32).reshape(PLAN_SLOTS)

    fp_cnt = count_false_pass_plan_labels(wire_verbs, verbs, step_mask)
    audit["false_pass_label_count"] = fp_cnt
    if fp_cnt != 0:
        raise AssertionError(f"false PASS_BAIT plan label detected: count={fp_cnt}, wire_verbs={wire_verbs.tolist()}")

    return verbs, ptrs, step_mask, ptr_mask, sec_ptrs, sec_ptr_mask, wire_verbs, audit


def _resolve_frame_opp_read_mask(frame: CoTEpisodeFrame) -> np.ndarray:
    """解析单帧 10 维读牌有效监督掩码（缺特权观测时自动屏蔽前 6 维即时威胁防假负例污染）"""
    if frame.opp_read_mask is not None:
        arr = np.asarray(frame.opp_read_mask, dtype=np.float32).reshape(NUM_OPP_THREAT_DIMS)
        return np.where(np.isfinite(arr) & (arr > 0.5), 1.0, 0.0).astype(np.float32)
    if frame.has_privileged_opp_obs is False:
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    if frame.has_privileged_opp_obs is True:
        return np.ones(NUM_OPP_THREAT_DIMS, dtype=np.float32)
    has_priv = (
        frame.priv_feat is not None
        or frame.opp_hand_cards is not None
        or frame.opp_concealed_cards is not None
        or frame.explicit_opp_threats is not None
    )
    if has_priv:
        return np.ones(NUM_OPP_THREAT_DIMS, dtype=np.float32)
    return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)


def derive_episode_frame_labels(
    episode: CoTEpisode,
    *,
    label_smoothing: float = 0.05,
    supervise_followup_ptrs: bool = True,
) -> list[DerivedFrameLabels]:
    """为单局内全部帧推导完整的 V8.5 四段式监督目标与跨帧指针重映射掩码

    Args:
        episode: 完整单局决策轨迹。
        label_smoothing: 缺省软教师分布时对实际执行动作施加的平滑系数。
        supervise_followup_ptrs: 是否对后续规划槽启用跨帧指针监督（设为 `False` 时仅监督根指针与动词）。

    Returns:
        与 `episode.frames` 等长、逐帧对齐的 `DerivedFrameLabels` 列表。
    """
    frames = episode.frames
    if not frames:
        return []
    summaries = [_summarize_public_frame(f) for f in frames]
    identities = [extract_frame_entity_identities(f.obs) for f in frames]
    results: list[DerivedFrameLabels] = []

    for idx, (frame, summary) in enumerate(zip(frames, summaries, strict=True)):
        if frame.explicit_opp_threats is not None:
            threats = np.asarray(frame.explicit_opp_threats, dtype=np.float32).reshape(NUM_OPP_THREAT_DIMS)
        else:
            imm = derive_immediate_opp_threats(
                frame,
                opp_avail_res=summary.opp_avail_res,
                is_showdown=summary.is_showdown,
                is_chain_window=summary.is_chain_window,
                showdown_bf_slot=summary.showdown_bf_slot,
                showdown_site_has_opp_concealed=summary.showdown_site_has_opp_concealed,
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
        (
            plan_verbs,
            plan_ptrs,
            plan_mask,
            plan_ptr_mask,
            sec_ptrs,
            sec_ptr_mask,
            plan_wire_verbs,
            ptr_audit,
        ) = _derive_branch_plan(
            idx,
            frames,
            summaries,
            identities,
            reserve_bucket=reserve,
            supervise_followup_ptrs=supervise_followup_ptrs,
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

        # 公开胜率目标与可选双分支价值目标。
        if frame.value_target is not None:
            val_target = float(min(1.0, max(0.0, float(frame.value_target))))
        elif episode.winner is None:
            val_target = 0.5
        else:
            val_target = 1.0 if int(episode.winner) == summary.actor else 0.0

        v_pass = float(min(1.0, max(0.0, float(frame.v_pass_target)))) if frame.v_pass_target is not None else None
        v_disrupt = (
            float(min(1.0, max(0.0, float(frame.v_disrupt_target)))) if frame.v_disrupt_target is not None else None
        )
        v_branch_mask = np.array([float(v_pass is not None), float(v_disrupt is not None)], dtype=np.float32)
        opp_read_mask = _resolve_frame_opp_read_mask(frame)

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
                plan_ptr_mask=plan_ptr_mask,
                plan_secondary_ptrs=sec_ptrs,
                plan_secondary_ptr_mask=sec_ptr_mask,
                v_pass_target=v_pass,
                v_disrupt_target=v_disrupt,
                v_branch_mask=v_branch_mask,
                plan_wire_verbs=plan_wire_verbs,
                action_supervision_mask=frame.action_supervision_mask,
                unique_root_plan_mask=frame.unique_root_plan_mask,
                branch_supervision_mask=frame.branch_supervision_mask,
                opp_read_mask=opp_read_mask,
                ptr_audit=ptr_audit,
            )
        )
    return results


def canonical_deck_signature(deck_or_path: Mapping[str, Any] | str | Path) -> str:
    """计算与 `ood_deck_audit.deck_mainboard_sha256` 逐位一致的规范化牌表 SHA-256 签名

    仅由规范化主牌核心区（`legend` + `chosen_champion` + `main`）决定，严格忽略文件名、
    牌序、战场与备牌，用于按牌表内容彻底隔离 Batch 11 OOD 留出构筑及其重命名/重排变体。

    Args:
        deck_or_path: 构筑 JSON 字典、含 `main_counts` 的规范字典、或 `.json` 构筑文件路径。

    Returns:
        64 位小写十六进制 SHA-256 签名。

    Raises:
        ValueError: 构筑对象缺少全部主牌核心区或路径无法解析为合法 JSON 字典。
    """
    if isinstance(deck_or_path, str | Path):
        raw_obj = json.loads(Path(deck_or_path).read_text(encoding="utf-8"))
        if not isinstance(raw_obj, Mapping):
            raise ValueError(f"expected JSON deck mapping in {deck_or_path}")
        deck_obj: Mapping[str, Any] = raw_obj
    else:
        deck_obj = deck_or_path

    if "main_counts" in deck_obj and "main" not in deck_obj and "sections" not in deck_obj:
        leg = str(deck_obj.get("legend") or "").strip()
        champ = str(deck_obj.get("chosen_champion") or "").strip()
        mc = deck_obj.get("main_counts") or {}
        normalized: dict[str, Any] = {
            "legend": [{"card_id": leg, "count": 1}] if leg else [],
            "chosen_champion": [{"card_id": champ, "count": 1}] if champ else [],
            "main": [{"card_id": str(cid), "count": int(cnt)} for cid, cnt in sorted(mc.items()) if int(cnt) > 0],
        }
        return canonical_mainboard_signature(normalized)
    return canonical_mainboard_signature(deck_obj)


def collect_ood_deck_signatures(
    source: Path | str | Sequence[Path | str | Mapping[str, Any]],
) -> frozenset[str]:
    """从 OOD 留出卡组目录或牌表集合收集规范化主牌 SHA-256 签名集合

    Args:
        source: 含 `.json` 构筑的目录路径、单个构筑路径，或构筑路径/字典序列。

    Returns:
        所有有效构筑的规范 SHA-256 签名不可变集合。
    """
    items: list[Path | str | Mapping[str, Any]]
    if isinstance(source, str | Path):
        p = Path(source)
        if p.is_dir():
            items = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() == ".json")
        else:
            items = [p]
    else:
        items = list(source)
    return frozenset(canonical_deck_signature(item) for item in items)


def _extract_episode_deck_signatures(episode: CoTEpisode) -> set[str]:
    """从对局 `metadata` 提取双方牌表的规范 SHA-256 签名集合"""
    sigs: set[str] = set()
    meta = episode.metadata or {}
    for key in ("deck0_signature", "deck1_signature", "deck0_sha256", "deck1_sha256"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            sigs.add(val.strip().lower())
    raw_list = meta.get("deck_signatures")
    if isinstance(raw_list, Sequence) and not isinstance(raw_list, str | bytes):
        for val in raw_list:
            if isinstance(val, str) and val.strip():
                sigs.add(val.strip().lower())
    for key in ("deck0_spec", "deck1_spec", "deck0_path", "deck1_path"):
        val = meta.get(key)
        if isinstance(val, Mapping | str | Path):
            sigs.add(canonical_deck_signature(val))
    return sigs


def filter_episodes_excluding_ood_decks(
    episodes: Sequence[CoTEpisode],
    ood_signatures: AbstractSet[str],
) -> tuple[list[CoTEpisode], list[CoTEpisode]]:
    """按规范牌表 SHA-256 签名过滤命中 OOD 留出池的对局（不依赖文件名）

    Args:
        episodes: 待筛查的对局轨迹序列。
        ood_signatures: OOD 留出构筑的规范 SHA-256 签名黑名单。

    Returns:
        `(kept_episodes, excluded_ood_episodes)` 二元组。
    """
    norm_ood = {str(s).strip().lower() for s in ood_signatures if str(s).strip()}
    if not norm_ood:
        return list(episodes), []
    kept: list[CoTEpisode] = []
    excluded: list[CoTEpisode] = []
    for ep in episodes:
        ep_sigs = _extract_episode_deck_signatures(ep)
        if ep_sigs and not ep_sigs.isdisjoint(norm_ood):
            excluded.append(ep)
        else:
            kept.append(ep)
    return kept, excluded


def assert_zero_ood_deck_leakage(
    episodes: Sequence[CoTEpisode],
    ood_signatures: AbstractSet[str],
) -> None:
    """硬断言对局集中没有任何构筑命中 OOD 留出池规范主牌签名

    Args:
        episodes: 待检查的对局轨迹序列。
        ood_signatures: OOD 留出构筑规范 SHA-256 签名集合。

    Raises:
        ValueError: 检出任意命中 OOD 签名的对局。
    """
    _, leaked = filter_episodes_excluding_ood_decks(episodes, ood_signatures)
    if leaked:
        ids = [ep.episode_id for ep in leaked[:5]]
        raise ValueError(f"OOD deck canonical signature leakage detected in {len(leaked)} episode(s): {ids}")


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
    opp_read_mask_list: list[np.ndarray] = []
    stance_list: list[int] = []
    reserve_list: list[int] = []
    verb_list: list[np.ndarray] = []
    ptr_list: list[np.ndarray] = []
    mask_list: list[np.ndarray] = []
    ptr_mask_list: list[np.ndarray] = []
    act_parts: list[np.ndarray] = []
    val_list: list[float] = []
    abstained_list: list[bool] = []
    action_mask_list: list[bool] = []
    plan_mask_list: list[bool] = []
    branch_mask_list: list[bool] = []
    has_any_action_mask = any(lbl.action_supervision_mask is not None for _, lbl in items)
    has_any_plan_mask = any(lbl.unique_root_plan_mask is not None for _, lbl in items)
    has_any_branch_mask = any(lbl.branch_supervision_mask is not None for _, lbl in items)
    v_pass_list: list[float] = []
    v_disrupt_list: list[float] = []
    v_branch_mask_list: list[np.ndarray] = []
    has_any_branch_value = False

    has_all_cand_branch = all(
        f.cand_p_disrupt_targets is not None
        and f.cand_v_pass_targets is not None
        and f.cand_v_disrupt_targets is not None
        and f.cand_branch_masks is not None
        for f, _ in items
    )
    cand_p_disrupt_parts: list[np.ndarray] = []
    cand_v_pass_parts: list[np.ndarray] = []
    cand_v_disrupt_parts: list[np.ndarray] = []
    cand_branch_mask_parts: list[np.ndarray] = []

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
        opp_read_mask_list.append(lbl.opp_read_mask)
        stance_list.append(lbl.stance)
        reserve_list.append(lbl.reserve)
        verb_list.append(lbl.plan_verbs)
        ptr_list.append(lbl.plan_ptrs)
        mask_list.append(lbl.plan_step_mask)
        ptr_mask_list.append(lbl.plan_ptr_mask)
        act_parts.append(lbl.act_teacher_probs)
        val_list.append(lbl.value_target)
        abstained_list.append(lbl.abstained)
        action_mask_list.append(
            (not lbl.abstained) if lbl.action_supervision_mask is None else bool(lbl.action_supervision_mask)
        )
        plan_mask_list.append(
            (not lbl.abstained) if lbl.unique_root_plan_mask is None else bool(lbl.unique_root_plan_mask)
        )
        branch_mask_list.append(
            (not lbl.abstained) if lbl.branch_supervision_mask is None else bool(lbl.branch_supervision_mask)
        )
        if lbl.v_pass_target is not None or lbl.v_disrupt_target is not None:
            has_any_branch_value = True
        v_pass_list.append(0.5 if lbl.v_pass_target is None else float(lbl.v_pass_target))
        v_disrupt_list.append(0.5 if lbl.v_disrupt_target is None else float(lbl.v_disrupt_target))
        v_branch_mask_list.append(lbl.v_branch_mask)

        if has_all_cand_branch:
            assert frame.cand_p_disrupt_targets is not None
            assert frame.cand_v_pass_targets is not None
            assert frame.cand_v_disrupt_targets is not None
            assert frame.cand_branch_masks is not None
            cand_p_disrupt_parts.append(np.asarray(frame.cand_p_disrupt_targets, dtype=np.float32).reshape(k))
            cand_v_pass_parts.append(np.asarray(frame.cand_v_pass_targets, dtype=np.float32).reshape(k))
            cand_v_disrupt_parts.append(np.asarray(frame.cand_v_disrupt_targets, dtype=np.float32).reshape(k))
            cbm = np.asarray(frame.cand_branch_masks, dtype=np.float32)
            if cbm.shape[0] != k:
                raise ValueError(f"cand_branch_masks first dim {cbm.shape[0]} != {k}")
            cand_branch_mask_parts.append(cbm)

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

    cot_fields = CoTBatch.__dataclass_fields__
    extra_batch_kwargs: dict[str, Any] = {}
    if "plan_ptr_mask" in cot_fields:
        extra_batch_kwargs["plan_ptr_mask"] = torch.tensor(
            np.stack(ptr_mask_list, axis=0), dtype=torch.float32, device=device
        )
    if "v_pass_targets" in cot_fields:
        extra_batch_kwargs["v_pass_targets"] = (
            torch.tensor(v_pass_list, dtype=torch.float32, device=device) if has_any_branch_value else None
        )
    if "v_disrupt_targets" in cot_fields:
        extra_batch_kwargs["v_disrupt_targets"] = (
            torch.tensor(v_disrupt_list, dtype=torch.float32, device=device) if has_any_branch_value else None
        )
    if "v_branch_mask" in cot_fields:
        extra_batch_kwargs["v_branch_mask"] = (
            torch.tensor(np.stack(v_branch_mask_list, axis=0), dtype=torch.float32, device=device)
            if has_any_branch_value
            else None
        )
    if "cand_p_disrupt_targets" in cot_fields:
        extra_batch_kwargs["cand_p_disrupt_targets"] = (
            torch.tensor(np.concatenate(cand_p_disrupt_parts, axis=0), dtype=torch.float32, device=device)
            if has_all_cand_branch
            else None
        )
    if "cand_v_pass_targets" in cot_fields:
        extra_batch_kwargs["cand_v_pass_targets"] = (
            torch.tensor(np.concatenate(cand_v_pass_parts, axis=0), dtype=torch.float32, device=device)
            if has_all_cand_branch
            else None
        )
    if "cand_v_disrupt_targets" in cot_fields:
        extra_batch_kwargs["cand_v_disrupt_targets"] = (
            torch.tensor(np.concatenate(cand_v_disrupt_parts, axis=0), dtype=torch.float32, device=device)
            if has_all_cand_branch
            else None
        )
    if "cand_branch_masks" in cot_fields:
        extra_batch_kwargs["cand_branch_masks"] = (
            torch.tensor(np.concatenate(cand_branch_mask_parts, axis=0), dtype=torch.float32, device=device)
            if has_all_cand_branch
            else None
        )
    if "action_supervision_mask" in cot_fields:
        extra_batch_kwargs["action_supervision_mask"] = (
            torch.tensor(action_mask_list, dtype=torch.bool, device=device) if has_any_action_mask else None
        )
    if "unique_root_plan_mask" in cot_fields:
        extra_batch_kwargs["unique_root_plan_mask"] = (
            torch.tensor(plan_mask_list, dtype=torch.bool, device=device) if has_any_plan_mask else None
        )
    if "branch_supervision_mask" in cot_fields:
        extra_batch_kwargs["branch_supervision_mask"] = (
            torch.tensor(branch_mask_list, dtype=torch.bool, device=device) if has_any_branch_mask else None
        )
    if "opp_read_mask" in cot_fields:
        extra_batch_kwargs["opp_read_mask"] = torch.tensor(
            np.stack(opp_read_mask_list, axis=0), dtype=torch.float32, device=device
        )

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
        **extra_batch_kwargs,
    )


def _aggregate_ptr_remap_audit(labels: Sequence[DerivedFrameLabels]) -> dict[str, Any]:
    """汇总全部入批帧的跨帧实体指针与双指针重映射审计计数，硬断言零定义错位"""
    total_attempts = 0
    remapped_ok = 0
    masked_unmappable = 0
    masked_disabled = 0
    no_ptr_steps = 0
    def_mismatches = 0
    unmapped_wire_verb_masked = 0
    false_pass_count = 0
    reasons: dict[str, int] = {k: 0 for k in _UNMAPPABLE_REASON_KEYS}
    sec_attempts = 0
    sec_ok = 0
    sec_unmappable = 0
    sec_disabled = 0
    sec_mismatches = 0

    for lbl in labels:
        false_pass_count += count_false_pass_plan_labels(lbl.plan_wire_verbs, lbl.plan_verbs, lbl.plan_step_mask)
        a = lbl.ptr_audit
        if not a:
            continue
        total_attempts += int(a.get("total_followup_ptr_attempts", 0))
        remapped_ok += int(a.get("remapped_ok", 0))
        masked_unmappable += int(a.get("masked_unmappable", 0))
        masked_disabled += int(a.get("masked_disabled", 0))
        no_ptr_steps += int(a.get("no_ptr_steps", 0))
        def_mismatches += int(a.get("definition_mismatch_count", 0))
        unmapped_wire_verb_masked += int(a.get("unmapped_wire_verb_masked", 0))
        for k, v in (a.get("unmappable_reasons") or {}).items():
            reasons[k] = reasons.get(k, 0) + int(v)
        sec_attempts += int(a.get("secondary_ptr_attempts", 0))
        sec_ok += int(a.get("secondary_remapped_ok", 0))
        sec_unmappable += int(a.get("secondary_masked_unmappable", 0))
        sec_disabled += int(a.get("secondary_masked_disabled", 0))
        sec_mismatches += int(a.get("secondary_definition_mismatch_count", 0))

    if def_mismatches != 0 or sec_mismatches != 0:
        raise AssertionError(
            f"cross-frame pointer definition mismatch detected: primary={def_mismatches}, secondary={sec_mismatches}"
        )
    if false_pass_count != 0:
        raise AssertionError(f"false PASS_BAIT plan label detected in dataset: count={false_pass_count}")

    all_ptr_masks = (
        np.stack([lbl.plan_ptr_mask for lbl in labels], axis=0)
        if labels
        else np.zeros((0, PLAN_SLOTS), dtype=np.float32)
    )
    active_remap_denom = remapped_ok + masked_unmappable
    ptr_valid_rate = float(remapped_ok / total_attempts) if total_attempts > 0 else 1.0
    ptr_masked_rate = float((masked_unmappable + masked_disabled) / total_attempts) if total_attempts > 0 else 0.0
    return {
        "total_followup_ptr_attempts": total_attempts,
        "remapped_ok": remapped_ok,
        "masked_unmappable": masked_unmappable,
        "masked_disabled": masked_disabled,
        "no_ptr_steps": no_ptr_steps,
        "definition_mismatch_count": def_mismatches,
        "unmapped_wire_verb_masked": unmapped_wire_verb_masked,
        "false_pass_label_count": false_pass_count,
        "ptr_valid_rate": ptr_valid_rate,
        "ptr_masked_rate": ptr_masked_rate,
        "remap_success_rate": float(remapped_ok / active_remap_denom) if active_remap_denom > 0 else 1.0,
        "unmappable_reasons": reasons,
        "secondary_ptr_attempts": sec_attempts,
        "secondary_remapped_ok": sec_ok,
        "secondary_masked_unmappable": sec_unmappable,
        "secondary_masked_disabled": sec_disabled,
        "secondary_definition_mismatch_count": sec_mismatches,
        "plan_ptr_slot_coverage": {
            slot.name: (float(all_ptr_masks[:, int(slot)].mean()) if len(labels) > 0 else 0.0)
            for slot in PlanBranchSlot
        },
    }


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
    if cfg.exclude_ood_deck_signatures:
        active_episodes, excluded_ood_episodes = filter_episodes_excluding_ood_decks(
            episodes,
            cfg.exclude_ood_deck_signatures,
        )
    else:
        active_episodes = list(episodes)
        excluded_ood_episodes = []

    samples: list[tuple[CoTEpisodeFrame, DerivedFrameLabels]] = []
    min_cand_filtered = 0

    for ep in active_episodes:
        labels = derive_episode_frame_labels(
            ep,
            label_smoothing=cfg.label_smoothing,
            supervise_followup_ptrs=cfg.supervise_followup_ptrs,
        )
        for frame, lbl in zip(ep.frames, labels, strict=True):
            num_cands = len(np.asarray(frame.sequences["offsets"])) - 1
            if num_cands < cfg.min_candidates:
                min_cand_filtered += 1
                continue
            samples.append((frame, lbl))

    n_series = len({ep.effective_series_id for ep in active_episodes})
    if not samples:
        empty_ptr_audit = _aggregate_ptr_remap_audit([])
        empty_stats = CoTDatasetStats(
            num_episodes=len(active_episodes),
            num_series=n_series,
            num_frames=0,
            num_batches=0,
            abstained_frames=0,
            counterfactual_frames=0,
            threat_pos_rates={name: 0.0 for name in OPP_THREAT_NAMES},
            stance_counts={s.name: 0 for s in StanceKind},
            reserve_counts={r: 0 for r in RESERVE_BUCKETS},
            plan_slot_coverage={slot.name: 0.0 for slot in PlanBranchSlot},
            ptr_remap_audit=empty_ptr_audit,
            branch_coverage={"root": 0.0, "pass1": 0.0, "pass2": 0.0, "disrupt": 0.0},
            ptr_valid_rate=1.0,
            ptr_masked_rate=0.0,
            legal_disruption_rate=0.0,
            abstained_rate=0.0,
            rejection_reasons={
                "ood_deck_filtered_episodes": len(excluded_ood_episodes),
                "min_candidates_filtered_frames": min_cand_filtered,
                "abstained_frames": 0,
                "unmapped_wire_verb_masked": 0,
                "ptr_masked_disabled": 0,
                **{f"ptr_unmappable_{k}": 0 for k in _UNMAPPABLE_REASON_KEYS},
            },
            false_pass_label_count=0,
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

    ordered_labels = [lbl for _, lbl in ordered_samples]
    all_threats = np.stack([lbl.opp_threats for lbl in ordered_labels], axis=0)
    all_read_masks = np.stack([lbl.opp_read_mask for lbl in ordered_labels], axis=0)
    all_masks = np.stack([lbl.plan_step_mask for lbl in ordered_labels], axis=0)
    stance_counter = Counter(lbl.stance for lbl in ordered_labels)
    reserve_counter = Counter(lbl.reserve for lbl in ordered_labels)
    ptr_audit = _aggregate_ptr_remap_audit(ordered_labels)
    threat_rates = {
        name: (float(all_threats[all_read_masks[:, i] > 0.5, i].mean()) if np.any(all_read_masks[:, i] > 0.5) else 0.0)
        for i, name in enumerate(OPP_THREAT_NAMES)
    }
    slot_cov = {slot.name: float(all_masks[:, int(slot)].mean()) for slot in PlanBranchSlot}
    abstained_cnt = sum(1 for lbl in ordered_labels if lbl.abstained)
    n_frames = len(ordered_samples)
    branch_cov = {
        "root": slot_cov["ROOT_STEP"],
        "pass1": slot_cov["IF_OPP_PASS_1"],
        "pass2": slot_cov["IF_OPP_PASS_2"],
        "disrupt": slot_cov["IF_OPP_DISRUPTS"],
    }
    rejection_reasons = {
        "ood_deck_filtered_episodes": len(excluded_ood_episodes),
        "min_candidates_filtered_frames": min_cand_filtered,
        "abstained_frames": abstained_cnt,
        "unmapped_wire_verb_masked": int(ptr_audit["unmapped_wire_verb_masked"]),
        "ptr_masked_disabled": int(ptr_audit["masked_disabled"]),
        **{f"ptr_unmappable_{k}": int(ptr_audit["unmappable_reasons"].get(k, 0)) for k in _UNMAPPABLE_REASON_KEYS},
    }

    stats = CoTDatasetStats(
        num_episodes=len(active_episodes),
        num_series=n_series,
        num_frames=n_frames,
        num_batches=len(batches),
        abstained_frames=abstained_cnt,
        counterfactual_frames=sum(1 for f, _ in ordered_samples if f.explicit_counterfactual is not None),
        threat_pos_rates=threat_rates,
        stance_counts={s.name: int(stance_counter.get(int(s), 0)) for s in StanceKind},
        reserve_counts={r: int(reserve_counter.get(i, 0)) for i, r in enumerate(RESERVE_BUCKETS)},
        plan_slot_coverage=slot_cov,
        ptr_remap_audit=ptr_audit,
        branch_coverage=branch_cov,
        ptr_valid_rate=float(ptr_audit["ptr_valid_rate"]),
        ptr_masked_rate=float(ptr_audit["ptr_masked_rate"]),
        legal_disruption_rate=float(threat_rates["OPP_WILL_RESPOND_WINDOW"]),
        abstained_rate=float(abstained_cnt / max(1, n_frames)),
        rejection_reasons=rejection_reasons,
        false_pass_label_count=int(ptr_audit["false_pass_label_count"]),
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
    if cfg.exclude_ood_deck_signatures:
        clean_episodes, excluded_ood = filter_episodes_excluding_ood_decks(
            episodes,
            cfg.exclude_ood_deck_signatures,
        )
    else:
        clean_episodes = list(episodes)
        excluded_ood = []
    train_eps, val_eps = split_cot_episodes_zero_leakage(clean_episodes, val_ratio=cfg.val_ratio, seed=cfg.seed)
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
        supervise_followup_ptrs=cfg.supervise_followup_ptrs,
        exclude_ood_deck_signatures=None,
    )
    train_cfg = CoTDatasetConfig(
        batch_size=cfg.batch_size,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        device=cfg.device,
        label_smoothing=cfg.label_smoothing,
        min_candidates=cfg.min_candidates,
        shuffle=cfg.shuffle,
        drop_last=cfg.drop_last,
        model_config=cfg.model_config,
        supervise_followup_ptrs=cfg.supervise_followup_ptrs,
        exclude_ood_deck_signatures=None,
    )
    train_batches, train_stats = build_cot_batches_from_episodes(train_eps, train_cfg)
    val_batches, val_stats = build_cot_batches_from_episodes(val_eps, val_cfg)
    train_series = {ep.effective_series_id for ep in train_eps}
    val_series = {ep.effective_series_id for ep in val_eps}
    audit = {
        "snapshot_version": COT_DATASET_SNAPSHOT_VERSION,
        "zero_series_leakage": train_series.isdisjoint(val_series),
        "ood_deck_filtered_episodes": len(excluded_ood),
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
        "plan_ptr_mask": _opt_t(getattr(batch, "plan_ptr_mask", None)),
        "v_pass_targets": _opt_t(getattr(batch, "v_pass_targets", None)),
        "v_disrupt_targets": _opt_t(getattr(batch, "v_disrupt_targets", None)),
        "v_branch_mask": _opt_t(getattr(batch, "v_branch_mask", None)),
        "cand_p_disrupt_targets": _opt_t(getattr(batch, "cand_p_disrupt_targets", None)),
        "cand_v_pass_targets": _opt_t(getattr(batch, "cand_v_pass_targets", None)),
        "cand_v_disrupt_targets": _opt_t(getattr(batch, "cand_v_disrupt_targets", None)),
        "cand_branch_masks": _opt_t(getattr(batch, "cand_branch_masks", None)),
        "action_supervision_mask": _opt_t(getattr(batch, "action_supervision_mask", None)),
        "unique_root_plan_mask": _opt_t(getattr(batch, "unique_root_plan_mask", None)),
        "branch_supervision_mask": _opt_t(getattr(batch, "branch_supervision_mask", None)),
        "opp_read_mask": _opt_t(getattr(batch, "opp_read_mask", None)),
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
    cot_fields = CoTBatch.__dataclass_fields__
    extra_deser_kwargs: dict[str, Any] = {}
    for opt_name in (
        "plan_ptr_mask",
        "v_pass_targets",
        "v_disrupt_targets",
        "v_branch_mask",
        "cand_p_disrupt_targets",
        "cand_v_pass_targets",
        "cand_v_disrupt_targets",
        "cand_branch_masks",
        "action_supervision_mask",
        "unique_root_plan_mask",
        "branch_supervision_mask",
        "opp_read_mask",
    ):
        if opt_name in cot_fields:
            extra_deser_kwargs[opt_name] = _mv_opt(data, opt_name)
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
        **extra_deser_kwargs,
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
    allow_legacy_v1: bool = False,
) -> tuple[list[CoTBatch], list[CoTBatch], dict[str, Any]]:
    """安全加载 `.pt` 离线数据集快照并恢复为可直接训练的 `CoTBatch` 列表

    默认严格要求 `cot_v8_dataset_snapshot.v2`（含跨帧指针重映射与 `InZone` 单位统计修复），
    遇到旧版 `cot_v8_dataset_snapshot.v1` 脏快照时默认显式报错拒收，防止旧脏标签混入新版训练；
    仅当诊断场景显式传入 `allow_legacy_v1=True` 时放行旧版快照。

    Args:
        path: `.pt` 快照文件路径。
        device: 恢复张量的目标设备。
        allow_legacy_v1: 是否显式放行旧版 `v1` 快照仅作离线诊断（默认 `False` 严格拒收）。

    Returns:
        `(train_batches, val_batches, metadata)`。

    Raises:
        ValueError: 快照格式版本号不匹配，或遇旧版 `v1` 快照且未显式开启 `allow_legacy_v1=True`。
    """
    dev = torch.device(device)
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("invalid CoT dataset snapshot payload: expected mapping")
    fmt_ver = payload.get("format_version")
    if fmt_ver == COT_DATASET_LEGACY_V1_VERSION:
        if not allow_legacy_v1:
            raise ValueError(
                f"rejected legacy {COT_DATASET_LEGACY_V1_VERSION!r} snapshot at {path}: "
                f"v1 snapshots lack cross-frame pointer remapping and InZone unit labels; "
                f"regenerate as {COT_DATASET_SNAPSHOT_VERSION!r} or pass allow_legacy_v1=True for diagnostics only"
            )
    elif fmt_ver != COT_DATASET_SNAPSHOT_VERSION:
        raise ValueError(
            f"unsupported CoT dataset snapshot format_version: {fmt_ver!r} (expected {COT_DATASET_SNAPSHOT_VERSION!r})"
        )
    train_batches = [_deserialize_cot_batch(b, dev) for b in payload["train_batches"]]
    val_batches = [_deserialize_cot_batch(b, dev) for b in payload["val_batches"]]
    metadata = dict(payload.get("metadata") or {})
    return train_batches, val_batches, metadata
