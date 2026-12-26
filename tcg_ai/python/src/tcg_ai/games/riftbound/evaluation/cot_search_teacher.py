"""V8.6 零策略融合多世界搜索教师数据生成器（`restricted_forks` / CRN + 动作条件双分支 + 五专项配额）

针对 V8.5 仅靠底座自博弈赢局硬贴标签的局限，并严格落实技术评审红线（杜绝 Strategy Fusion），
本模块构建基于同信息集 CRN 配对隐藏世界评估的 V8.6 搜索教师管线：
1. **严防 Strategy Fusion（策略融合错误红线）**：
   - 严格优化**信息集一致期望** `max_a E_w[Q(w, a)]`，绝不在每个隐藏世界各自独立求 `max_a`
     导致 `E_w[max_a Q(w, a)]` 虚高；
   - 对筛选出的候选子集 `C(s)`（**策略 Top-4 + 强制保留合法 `Pass` / `EndTurn` / 关键
     `RevealOrFlip` / 关键 `Reaction`**），优先通过原生 **`pool.restricted_forks(...)`**
     （闭表无特权池）、`load_snapshot_resampled`（开表）或 `mutate_slot_worldplan`（人类回放）
     在同一组 `W` 个合法隐藏世界与同一未来随机状态（CRN）下成对续演；
   - 续演时双方策略仅使用各自席位允许的观测，特权信息限于模拟器重采样和监督标签生成。
   - 内置 **Strategy Fusion 审计断言**：显式计算 `max_a E_w[Q(w, a)]` 与 `E_w[max_a Q(w, a)]`
     的差值，硬证教师策略严格由 `E_w[Q(w, a)]` 导出！
2. **动作条件化双分支监督标签（对齐 `#161` / `#164` 契约）**：
   - 逐候选 `a ∈ C(s)` 统计真实 `cand_p_disrupt(s, a)`、`cand_v_pass(s, a)`（`mask_pass=1` 仅当
     存在让过世界）、`cand_v_disrupt(s, a)`（`mask_disrupt=1` 仅当存在合法反制世界，**严禁对无合法
     反制的世界补造价值！**）；
   - 同时支持叠加 `Feat4MctsBatchSearch` 深度搜索参考，并按不同留费桶（`0 / 1 / 2 / 3+`）的
     多世界期望胜率差直接标注真实 `RESERVE` 目标；
   - 严守跨帧指针零错位原则：后续槽位无法唯一跨帧验证时严格置 `plan_ptr_mask = 0.0`；
3. **五专项算力配额 + 同源不确定度弃权守卫 + 可审计 `teacher_audit_report.json`**：
   - 默认五专项配比：`30%` 交锋响应与留费、`25%` 链上反制与反反制、`20%` 赛点防守与跨回合占场、
     `15%` 多步组合技、`10%` 普通随机局面；
   - 改招时计算相对底座的配对优势和置信下界，跨世界反转率默认仅用于诊断。
   - 输出标准 `CoTEpisodeFrame` / `weights_only=True` `.pt` 快照与完整 `teacher_audit_report.json`。
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tcg_ai.common.checkpoint.weights import (
    build_v4_model_from_safetensors,
    load_v4_inference_safetensors_compat,
    read_v4_config_from_safetensors,
)
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_PACK
from tcg_ai.common.feat4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.batch import FEAT4_COLUMNS
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.models.cot_v8 import (
    NUM_OPP_THREAT_DIMS,
    NUM_RESERVE_BUCKETS,
    OPP_THREAT_NAMES,
    PLAN_SLOTS,
    RESERVE_BUCKETS,
    PlanVerb,
    count_false_pass_plan_labels,
    map_wire_verb_to_plan_verb,
)
from tcg_ai.common.search.feat4 import run_search
from tcg_ai.common.training.cot_trainer import CoTBatch
from tcg_ai.common.training.runtime import DEFAULT_EMB, bridge
from tcg_ai.games.riftbound.evaluation.cot_dataset import (
    COT_DATASET_SNAPSHOT_VERSION,
    CoTDatasetConfig,
    CoTEpisode,
    CoTEpisodeFrame,
    _serialize_cot_batch,
    build_cot_batches_from_episodes,
    build_train_val_cot_batches,
    derive_episode_frame_labels,
    load_cot_dataset_snapshot,
    split_cot_episodes_zero_leakage,
)
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.endgame_bank import load_jsonl
from tcg_ai.games.riftbound.evaluation.error_miner import (
    AbstentionConfig,
    AbstentionVerdict,
    PairedWorldComparison,
    evaluate_abstention,
)

#: V8.6 搜索教师报告 Schema 标识。
COT_SEARCH_TEACHER_SCHEMA = "riftbound.cot_search_teacher.v2"

#: 五专项算力默认配比（总和严格等于 1.0）。
DEFAULT_FIVE_SPECIALTY_QUOTAS: dict[str, float] = {
    "showdown_response_reserve": 0.30,
    "chain_counter_war": 0.25,
    "match_point_defense_holding": 0.20,
    "multi_step_combo": 0.15,
    "general_random": 0.10,
}
FIVE_SPECIALTY_KEYS: tuple[str, ...] = tuple(DEFAULT_FIVE_SPECIALTY_QUOTAS.keys())

#: 组合技构筑关键词（缺省识别多步组合技专项）。
_COMBO_KEYWORDS: tuple[str, ...] = (
    "irelia",
    "kennen",
    "riven",
    "ahri",
    "yasuo",
    "ezreal",
    "annie",
    "kaisa",
    "kai-sa",
    "combo",
)

# `feat4` 动词编号常量。
_VERB_STOP = 0
_VERB_PASS = 1
_VERB_END_TURN = 2
_VERB_PLAY = 5
_VERB_REVEAL_OR_FLIP = 9
_REACTION_VERBS = frozenset({5, 6, 7, 9, 15, 16, 17})
_PASSIVE_RESP_VERBS = frozenset({1, 4})  # Pass=1, DeclineOrSkip=4
_ACTIVE_RESP_VERBS = frozenset({5, 6, 7, 8, 9, 13, 15, 16, 17})

#: 独立、非互斥统计拒绝原因键列表（即使同时触发多项也全部独立计数落盘）。
REJECTION_FLAG_KEYS: tuple[str, ...] = (
    "reject_margin_lt_min",
    "reject_lcb_le_zero",
    "reject_wilcoxon_p_gt_alpha",
    "reject_flip_gt_35",
    "reject_iqr_high",
    "reject_soft_dist_nonpositive_gain",
)

#: 四类响应改招精细分类键列表（彻底将资源操作从积极反制与克制让过中剥离）。
RESPONSE_CHANGE_CATEGORIES: tuple[str, ...] = (
    "active_counter",
    "restraint_pass",
    "counter_target_or_timing",
    "resource_or_other",
)

#: 离线门控覆盖率扫档默认分位网格。
DEFAULT_GATE_COVERAGE_GRID: tuple[float, ...] = (0.10, 0.20, 0.30, 0.50, 0.80, 1.00)

#: 无特权暗手观测时的默认 10 维 `opp_read_mask`（前 6 维即时读牌屏蔽为 0，绝不当假负例！）。
_UNPRIVILEGED_OPP_READ_MASK: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
_PRIVILEGED_OPP_READ_MASK: tuple[float, ...] = (1.0,) * NUM_OPP_THREAT_DIMS

# `pack_store.rs` 64 维静态卡牌结构特征列索引（与 `train_cot_v8_cli._priv_cards_to_dicts` 同源）。
_SF_ENERGY_NORM = 1
_SF_MIGHT_NORM = 3
_SF_IS_UNIT = 16
_SF_IS_SPELL = 17
_SF_IS_REACTION = 58
_SF_IS_ACTION = 59
_SF_IS_HIDDEN = 60

_G_TURN = FEAT4_COLUMNS["global"].index("turn")
_G_WINDOW_TYPE = FEAT4_COLUMNS["global"].index("window_type")
_G_CHAIN_LEN = FEAT4_COLUMNS["global"].index("chain_len")
_G_SHOWDOWN_SITE = FEAT4_COLUMNS["global"].index("showdown_site")
_G_IS_CHAIN_WINDOW = FEAT4_COLUMNS["global"].index("is_chain_window")
_P_AVAIL_RES = FEAT4_COLUMNS["global_player"].index("available_resources")
_P_DIST_TO_WIN = FEAT4_COLUMNS["global_player"].index("distance_to_win")
_P_HIDDEN_HAND = FEAT4_COLUMNS["global_player"].index("hidden_hand_count")
_P_DECK_LEFT = FEAT4_COLUMNS["global_player"].index("deck_left")
_P_CONCEALED = FEAT4_COLUMNS["global_player"].index("concealed_count")
_Q_TOKEN_COL = FEAT4_COLUMNS["quotes"].index("token_index") if "token_index" in FEAT4_COLUMNS["quotes"] else 0
_Q_ENERGY_COL = FEAT4_COLUMNS["quotes"].index("energy_cost") if "energy_cost" in FEAT4_COLUMNS["quotes"] else 2


@dataclass(frozen=True)
class SearchTeacherConfig:
    """V8.6 零策略融合多世界搜索教师生成配置

    Attributes:
        num_worlds: 每个根帧采样的合法隐藏世界数（闭表 `restricted_forks` 按 4 的倍数凑整）。
        rollout_steps: 每个 `(world, candidate)` CRN 续演的最大步数（仅使用双方各自公开信息）。
        top_k_candidates: 候选子集 `C(s)` 中按底座先验保留的 Top-K 数量（默认 `4`），
            同时强制并入合法 `Pass`、`EndTurn`、关键 `RevealOrFlip` 与关键 `Reaction`。
        use_mcts_refinement: 是否额外叠加原生 `Feat4MctsBatchSearch` 深度参考（默认 `False` 优先纯 CRN 零融合）。
        sims_per_world: 若启用 `use_mcts_refinement` 时每世界 MCTS 模拟数。
        max_depth: 若启用 `use_mcts_refinement` 时的 MCTS 最大深度。
        deadline_ms: 若启用 `use_mcts_refinement` 时的搜索超时（毫秒）。
        policy_temperature: 由 `E_w[Q(w, a)]` 导出软教师分布的 softmax 温度（默认 `0.08`）。
        min_search_margin: 动作监督门禁所需的最小配对信息集胜率差（默认 `0.02`，即 `2 pp`）。
        max_cross_world_flip_rate: 可选跨世界反转率硬切上限；默认 `None`（仅做诊断计数，不作硬切开关）。
        require_lcb_positive: 是否要求配对 Bootstrap 95% 下界 `ci_low > 0`（默认 `True`）。
        ci_alpha: 配对 Bootstrap 置信区间显著性水平（默认严格锁定 `0.05`，即真双侧 95% CI，与 Wilcoxon 检验完全解耦）。
        require_wilcoxon_alpha: 非参数 Wilcoxon/符号检验显著性门限（默认 `0.10`；设 `None` 仅作诊断计数不硬切）。
        diagnostic_max_iqr: 诊断记录高分差 IQR 的阈值（默认 `0.25`）。
        good_set_tol: 软教师好招支持集容差（默认 `0.015`，仅对接近最优且优于底座的好招集合分配概率）。
        unique_root_margin: 开启唯一 `ROOT` 规划监督（`unique_root_plan_mask=True`）所需的
            `Top-1 vs Top-2` 最小优势（默认 `0.02`）。
        min_validated_worlds: 允许非弃权的最少有效隐藏世界数。
        closed_decklist: 是否闭表模式（`True` 时优先走原生 `pool.restricted_forks` 零泄露采样）。
        referee_worlds: 对教师改招帧启用的独立裁判隐藏世界数（`0` 关闭以保持快速冒烟兼容，推荐 `32` 消除同源选择偏差）。
        referee_tie_tol: 独立裁判判定改好/改坏/打平的胜率差容差（默认 `1e-6`）。
        referee_evaluate_all_candidates: 独立裁判是否同时评估全部 `C(s)` 候选（用于 `W=8 vs W=16` 零回填消融精确评分）。
        specialty_quotas: 五专项目标配比字典（默认 30/25/20/15/10）。
        seed: 确定性随机种子。
        rules: `feat4` 规则参数，默认 `pv2 + suppress + fold`。
    """

    num_worlds: int = 8
    rollout_steps: int = 14
    top_k_candidates: int = 4
    use_mcts_refinement: bool = False
    sims_per_world: int = 8
    max_depth: int = 4
    deadline_ms: int = 12000
    policy_temperature: float = 0.08
    min_search_margin: float = 0.02
    max_cross_world_flip_rate: float | None = None
    require_lcb_positive: bool = True
    ci_alpha: float = 0.05
    require_wilcoxon_alpha: float | None = 0.10
    diagnostic_max_iqr: float = 0.25
    good_set_tol: float = 0.015
    unique_root_margin: float = 0.02
    min_validated_worlds: int = 2
    closed_decklist: bool = True
    referee_worlds: int = 0
    referee_tie_tol: float = 1e-6
    referee_evaluate_all_candidates: bool = False
    specialty_quotas: Mapping[str, float] | None = None
    seed: int = 20261225
    rules: Feat4Rules = Feat4Rules(payment_version=2, suppress_basic_runes=True, fold_equivalent_runes=True)

    def __post_init__(self) -> None:
        if self.num_worlds < 1 or self.rollout_steps < 1 or self.top_k_candidates < 1:
            raise ValueError("num_worlds, rollout_steps and top_k_candidates must be >= 1")
        if self.referee_worlds < 0:
            raise ValueError("referee_worlds must be >= 0")
        if self.referee_tie_tol < 0.0 or not math.isfinite(self.referee_tie_tol):
            raise ValueError("referee_tie_tol must be finite and >= 0")
        if self.policy_temperature <= 0.0 or not math.isfinite(self.policy_temperature):
            raise ValueError("policy_temperature must be finite and > 0")
        if self.max_cross_world_flip_rate is not None and not 0.0 <= self.max_cross_world_flip_rate <= 1.0:
            raise ValueError("max_cross_world_flip_rate must lie in [0, 1] when set")
        if not 0.0 < self.ci_alpha < 1.0 or not math.isfinite(self.ci_alpha):
            raise ValueError("ci_alpha must be finite and strictly inside (0, 1)")
        if self.require_wilcoxon_alpha is not None and not 0.0 < self.require_wilcoxon_alpha <= 1.0:
            raise ValueError("require_wilcoxon_alpha must lie in (0, 1] when set")
        if self.good_set_tol < 0.0 or self.unique_root_margin < 0.0:
            raise ValueError("good_set_tol and unique_root_margin must be >= 0")
        if self.specialty_quotas is not None:
            total = sum(float(v) for v in self.specialty_quotas.values())
            if not math.isclose(total, 1.0, abs_tol=1e-3):
                raise ValueError(f"specialty_quotas must sum to 1.0, got {total:.4f}")


@dataclass(frozen=True)
class CandidateBranchSummary:
    """单个候选动作 `a ∈ C(s)` 在 `W` 个配对隐藏世界下的条件双分支监督统计

    Attributes:
        cand_idx: 在根全量合法路径中的索引。
        q_mean: 信息集一致期望胜率 `E_w[Q(w, a)]`（用于杜绝 Strategy Fusion）。
        p_disrupt: 执行动作 `a` 后对手在即时优先权窗内实际合法反制的频率 `P(disrupt | s, a)`。
        v_pass: 仅在对手未反制世界上的条件期望胜率（无让过样本时为 `0.5` 且 `mask_pass=0.0`）。
        v_disrupt: 仅在对手实际反制世界上的条件期望胜率（无合法反制样本时为 `0.5` 且 `mask_disrupt=0.0`）。
        mask_pass: 是否存在真实对手让过样本（`1.0` 或 `0.0`）。
        mask_disrupt: 是否存在真实合法反制样本（`1.0` 或 `0.0`，严禁对无反制世界补造价值！）。
        pass_world_count: 对手未反制的世界数。
        disrupt_world_count: 对手实际合法反制的世界数。
        if_pass_verbs: 对手让过分支下我方后续最多 2 步通用动词。
        if_disrupt_verb: 对手反制分支下我方应对通用动词（无反制样本时为 `None`）。
    """

    cand_idx: int
    q_mean: float
    p_disrupt: float
    v_pass: float
    v_disrupt: float
    mask_pass: float
    mask_disrupt: float
    pass_world_count: int
    disrupt_world_count: int
    if_pass_verbs: tuple[int | None, ...] = ()
    if_disrupt_verb: int | None = None
    if_pass_wire_verbs: tuple[int, ...] = ()
    if_disrupt_wire_verb: int | None = None


@dataclass(frozen=True)
class StrategyFusionAudit:
    """单帧信息集一致期望 `max_a E_w[Q]` 与非法策略融合 `E_w[max_a Q]` 对照审计

    Attributes:
        info_set_opt_value: 合法信息集一致最优期望值 `max_a E_w[Q(w, a)]`。
        clairvoyant_fusion_value: 非法上帝视角策略融合值 `E_w[max_a Q(w, a)]`。
        strategy_fusion_gap: `clairvoyant_fusion_value - info_set_opt_value`（恒 `>= 0`）。
        info_set_best_cand_idx: 严格由 `argmax_a E_w[Q(w, a)]` 选出的根候选下标。
        teacher_argmax_matches_info_set: 教师分布 `argmax` 是否严格等于 `info_set_best_cand_idx`。
    """

    info_set_opt_value: float
    clairvoyant_fusion_value: float
    strategy_fusion_gap: float
    info_set_best_cand_idx: int
    teacher_argmax_matches_info_set: bool


@dataclass(frozen=True)
class IndependentRefereeFrameAudit:
    """单帧「搜索与独立裁判分离（Split Search-vs-Referee）」无偏审计结果

    使用与搜索阶段完全互异的随机种子重新采样独立隐藏世界与随机流，仅对 `(a_teacher, a_base)`
    执行成对 CRN 评估。**严禁任何 `max(0.0, ...)` 截断**，完整保留带符号净收益（允许为负），
    用于客观量化真实纠错率、改坏率与同源选择偏差虚高（Winner's Curse）。

    Attributes:
        search_seed: 搜索阶段选招使用的随机种子（64 位无符号整数空间）。
        referee_seed: 独立裁判阶段使用的完全互异随机种子（硬断言 `referee_seed != search_seed`）。
        referee_worlds_requested: 请求的独立裁判隐藏世界数（如 `32`）。
        referee_worlds_validated: 实际通过校验的独立裁判隐藏世界数。
        fork_backend: 独立裁判使用的隐藏世界采样后端（`restricted_forks` 或 `crn_worldplan_clone`）。
        base_action_idx: 冻结底座贪心动作在根全量合法路径中的索引。
        teacher_action_idx: 搜索教师选出最优动作在根全量合法路径中的索引。
        search_wp_base: 搜索阶段 `W_search` 世界内底座动作的期望胜率。
        search_wp_teacher: 搜索阶段 `W_search` 世界内教师动作的期望胜率。
        search_gain_signed: 搜索阶段带符号收益差 `search_wp_teacher - search_wp_base`（不做截断）。
        referee_wp_base: 独立裁判 `W_referee` 世界内底座动作的期望胜率。
        referee_wp_teacher: 独立裁判 `W_referee` 世界内教师动作的期望胜率。
        referee_delta_signed: 独立裁判带符号净收益 `referee_wp_teacher - referee_wp_base`（允许为负！）。
        referee_per_world_deltas: 逐个独立裁判隐藏世界的配对差值 `Q_ref(w, a_teacher) - Q_ref(w, a_base)`。
        outcome: 裁定结果（`"improved"` / `"degraded"` / `"tie"`）。
    """

    search_seed: int
    referee_seed: int
    referee_worlds_requested: int
    referee_worlds_validated: int
    fork_backend: str
    base_action_idx: int
    teacher_action_idx: int
    search_wp_base: float
    search_wp_teacher: float
    search_gain_signed: float
    referee_wp_base: float
    referee_wp_teacher: float
    referee_delta_signed: float
    referee_per_world_deltas: tuple[float, ...]
    outcome: str
    unique_search_worlds: int = 0
    unique_referee_worlds: int = 0
    search_referee_overlap_worlds: int = 0
    all_referee_worlds_identical: bool = False
    public_obs_invariance_verified: bool = True
    has_hidden_randomness: bool = True
    soft_dist_referee_gain_vs_base: float | None = None
    referee_cand_wp: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.referee_seed) == int(self.search_seed):
            raise ValueError("referee_seed must be strictly different from search_seed")
        if self.outcome not in ("improved", "degraded", "tie"):
            raise ValueError(f"invalid referee outcome: {self.outcome}")


@dataclass(frozen=True)
class SearchGateDetail:
    """动作监督门禁与全部独立非互斥统计拒绝原因的完整诊断输出"""

    abstained: bool
    action_supervision_mask: bool
    verdict_str: str
    reason_zh: str
    comparison_mode: str
    search_margin: float
    top1_vs_top2_margin: float
    ci95_low: float
    ci95_high: float
    p_eff: float
    flip_rate: float
    iqr_diff: float
    rejection_flags: dict[str, bool]


@dataclass(frozen=True)
class WorldResamplingAudit:
    """单次多世界重采样的世界去重、公开观测一致性与隐藏随机性审计元数据"""

    world_hashes: tuple[str, ...]
    unique_worlds: int
    public_obs_invariance_verified: bool
    has_hidden_randomness: bool


@dataclass(frozen=True)
class SearchTeacherDecision:
    """单个高价值决策帧经零策略融合 CRN 多世界教师标注后的完整产出"""

    frame: CoTEpisodeFrame
    episode_id: str
    series_id: str
    specialty_bucket: str
    fork_backend: str
    cand_indices: tuple[int, ...]
    cand_summaries: tuple[CandidateBranchSummary, ...]
    fusion_audit: StrategyFusionAudit
    v_pass_target: float
    v_disrupt_target: float
    v_branch_mask: tuple[float, float]
    plan_verbs: tuple[int, int, int, int]
    plan_ptrs: tuple[int, int, int, int]
    plan_step_mask: tuple[float, float, float, float]
    plan_ptr_mask: tuple[float, float, float, float]
    reserve_target: int
    reserve_bucket_values: dict[str, float | None]
    reserve_value_advantage: float
    abstained: bool
    abstention_verdict: str
    abstention_reason_zh: str
    search_margin: float
    cross_world_flip_rate: float
    worlds_validated: int
    source: str = "selfplay"
    base_greedy_idx: int | None = None
    base_greedy_verb: int | None = None
    teacher_best_verb: int | None = None
    diverges_from_base: bool = False
    search_gain_vs_base: float = 0.0
    referee_audit: IndependentRefereeFrameAudit | None = None
    human_target_action_idx: int | None = None
    human_target_verb: int | None = None
    human_target_desc: str | None = None
    teacher_recovered_target_action: bool | None = None
    search_world_hashes: tuple[str, ...] = ()
    unique_search_worlds: int = 0
    public_obs_invariance_verified: bool = True
    has_hidden_randomness: bool = True
    root_wire_verb: int | None = None
    followup_wire_verbs: tuple[int | None, int | None, int | None] = (None, None, None)
    action_supervision_mask: bool = True
    unique_root_plan_mask: bool = True
    branch_supervision_mask: bool = True
    top1_vs_top2_margin: float = 0.0
    rejection_flags: dict[str, bool] = field(default_factory=dict)
    soft_dist_search_gain_vs_base: float = 0.0
    response_change_category: str = "unchanged"
    per_world_q_matrix: tuple[tuple[float, ...], ...] = ()
    has_privileged_opp_obs: bool = False
    opp_read_mask: tuple[float, ...] = _UNPRIVILEGED_OPP_READ_MASK


def _wire_first_verb(path: Sequence[Sequence[int]]) -> int:
    if path and len(path[0]) >= 2 and int(path[0][0]) == 0:
        return int(path[0][1])
    return _VERB_STOP


def _wire_first_entity_ptr(path: Sequence[Sequence[int]]) -> int:
    for row in path[1:]:
        if len(row) >= 2 and int(row[0]) == 1:
            return int(row[1])
    return -1


def select_search_candidates(
    base_log_pi: np.ndarray,
    root_paths: Sequence[np.ndarray],
    *,
    top_k: int = 4,
) -> list[int]:
    """筛选候选动作子集 `C(s)`：策略 Top-K + 强制并入合法 `Pass / EndTurn / RevealOrFlip / Reaction`

    严防原底座策略过度低估克制让过或关键反制导致教师漏检。

    Args:
        base_log_pi: 冻结底座在当前帧全部 `K` 个合法路径上的对数先验 `[K]`。
        root_paths: 当前帧全量合法规范路径列表。
        top_k: 按底座先验选取的基础候选个数，默认 `4`。

    Returns:
        保序去重后的根候选索引列表 `C(s)`。
    """
    k_total = len(root_paths)
    if k_total == 0:
        return []
    scores = np.asarray(base_log_pi, dtype=np.float64)
    ranked = np.argsort(-scores).tolist()

    selected: list[int] = []
    seen: set[int] = set()

    def _add(idx: int) -> None:
        if 0 <= idx < k_total and idx not in seen:
            seen.add(idx)
            selected.append(idx)

    # 1. 底座策略 Top-K。
    for idx in ranked[: max(1, int(top_k))]:
        _add(int(idx))

    # 2. 强制并入合法 Pass、EndTurn、最高先验 RevealOrFlip 与最高先验尚未入选的 Play/Activate 反应。
    first_verbs = [_wire_first_verb(p.tolist()) for p in root_paths]
    for mandatory_v in (_VERB_PASS, _VERB_END_TURN, _VERB_REVEAL_OR_FLIP):
        for idx in ranked:
            if first_verbs[int(idx)] == mandatory_v:
                _add(int(idx))
                break
    for idx in ranked:
        if int(idx) not in seen and first_verbs[int(idx)] in _REACTION_VERBS:
            _add(int(idx))
            break

    return selected


def compute_info_set_policy_and_fusion_audit(
    q_world_cand: np.ndarray,
    cand_indices: Sequence[int],
    num_root_actions: int,
    *,
    temperature: float = 0.08,
    base_action_idx: int | None = None,
    good_set_tol: float | None = None,
) -> tuple[np.ndarray, int, StrategyFusionAudit]:
    """严格按信息集一致期望 `E_w[Q(w, a)]` 导出软教师策略并执行 Strategy Fusion 差值审计

    绝不对每个世界单独取 `max_a` 再平均（杜绝策略融合高估 `E_w[max_a Q(w, a)]`）！
    当传入 `good_set_tol` 时，仅在好招支持集内分配软概率（改招帧要求同时满足
    `E_w[Q(a)] >= wp_best - good_set_tol` 且严格优于底座 `E_w[Q(a)] > wp_base`，
    回退至 `{best}`），彻底消除软分布给劣招分概率导致期望收益倒挂为负的缺陷。

    Args:
        q_world_cand: 配对多世界价值矩阵 `[W, |C|]`，元素位于 `[0, 1]`。
        cand_indices: 候选子集 `C(s)` 对应的根合法路径下标列表。
        num_root_actions: 当前帧全量合法路径数 `K`。
        temperature: 应用于 `E_w[Q(w, a)]` 的 softmax 温度。
        base_action_idx: 可选冻结底座贪心动作索引（用于构造改招帧好招支持集）。
        good_set_tol: 可选好招支持集容差；`None` 时在全量 `C(s)` 上做温度 softmax（向后兼容）。

    Returns:
        `(teacher_probs [K], best_root_idx, StrategyFusionAudit)` 三元组。
    """
    mat = np.asarray(q_world_cand, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] != len(cand_indices):
        raise ValueError(f"invalid q_world_cand shape {mat.shape} for {len(cand_indices)} candidates")

    # 1. 合法信息集一致期望：先跨世界求均值 E_w[Q(w, a)]，再取 max_a！
    expected_q_per_cand = mat.mean(axis=0)
    best_local = int(np.argmax(expected_q_per_cand))
    info_set_opt_val = float(expected_q_per_cand[best_local])
    best_root_idx = int(cand_indices[best_local])

    # 2. 非法策略融合上界（仅用于审计对照）：先逐世界取 max_a，再跨世界求均值！
    clairvoyant_val = float(mat.max(axis=1).mean())
    fusion_gap = max(0.0, clairvoyant_val - info_set_opt_val)

    # 3. 严格由信息集一致期望导出全根概率分布（开启 good_set_tol 时仅在好招支持集上分配概率）。
    support_mask = np.ones(len(cand_indices), dtype=bool)
    if good_set_tol is not None:
        tol = max(0.0, float(good_set_tol))
        near_best = expected_q_per_cand >= (info_set_opt_val - tol - 1e-12)
        if (
            base_action_idx is not None
            and int(base_action_idx) != best_root_idx
            and int(base_action_idx) in cand_indices
        ):
            base_local = list(cand_indices).index(int(base_action_idx))
            wp_base = float(expected_q_per_cand[base_local])
            if info_set_opt_val > wp_base + 1e-12:
                support_mask = near_best & (expected_q_per_cand > wp_base + 1e-12)
            else:
                support_mask = near_best & (expected_q_per_cand >= wp_base - 1e-12)
        else:
            support_mask = near_best
        if not bool(support_mask.any()):
            support_mask = np.zeros(len(cand_indices), dtype=bool)
            support_mask[best_local] = True

    scaled = (expected_q_per_cand - info_set_opt_val) / max(1e-6, float(temperature))
    exp_s = np.where(support_mask, np.exp(np.clip(scaled, -60.0, 0.0)), 0.0)
    cand_probs = exp_s / max(1e-12, float(exp_s.sum()))

    probs_root = np.zeros(num_root_actions, dtype=np.float64)
    for local_i, r_idx in enumerate(cand_indices):
        probs_root[int(r_idx)] = float(cand_probs[local_i])
    probs_root /= max(1e-12, float(probs_root.sum()))

    teacher_argmax = int(np.argmax(probs_root))
    matches_info_set = (teacher_argmax == best_root_idx) or math.isclose(
        float(probs_root[best_root_idx]),
        float(probs_root[teacher_argmax]),
        abs_tol=1e-12,
    )
    audit = StrategyFusionAudit(
        info_set_opt_value=round(info_set_opt_val, 6),
        clairvoyant_fusion_value=round(clairvoyant_val, 6),
        strategy_fusion_gap=round(fusion_gap, 6),
        info_set_best_cand_idx=best_root_idx,
        teacher_argmax_matches_info_set=matches_info_set,
    )
    return probs_root.astype(np.float32), best_root_idx, audit


def classify_response_change_category(
    obs_single: Mapping[str, Any],
    base_verb: int,
    teacher_verb: int,
    *,
    diverges_from_base: bool,
) -> str:
    """将教师相对底座的改招精细划分为四类响应语义（未改招记 `"unchanged"`）

    彻底剥离资源操作，避免 `ResourceTap` / `AcceptOrPay` 混入积极反制或克制让过统计：
    - `active_counter`: 响应/交锋/链窗口中，底座被动（`Pass/DeclineOrSkip`）→ 教师主动反制/响应；
    - `restraint_pass`: 响应/交锋/链窗口中，底座主动出牌/翻牌/启动 → 教师克制让过；
    - `counter_target_or_timing`: 响应/交锋/链窗口中，双方均为主动响应但牌/目标/时机不同；
    - `resource_or_other`: 含资源操作或非响应窗口常规操作。
    """
    if not diverges_from_base:
        return "unchanged"
    g = obs_single["global"][0]
    wtype = int(g[_G_WINDOW_TYPE])
    chain_len = int(g[_G_CHAIN_LEN])
    showdown_site = int(g[_G_SHOWDOWN_SITE])
    is_chain_flag = int(g[_G_IS_CHAIN_WINDOW]) > 0
    in_resp_window = (wtype in (1, 2, 3)) or is_chain_flag or (chain_len > 0) or (showdown_site >= 0)
    if not in_resp_window:
        return "resource_or_other"

    bv = int(base_verb)
    tv = int(teacher_verb)
    if bv in _PASSIVE_RESP_VERBS and tv in _ACTIVE_RESP_VERBS:
        return "active_counter"
    if bv in _ACTIVE_RESP_VERBS and tv in _PASSIVE_RESP_VERBS:
        return "restraint_pass"
    if bv in _ACTIVE_RESP_VERBS and tv in _ACTIVE_RESP_VERBS:
        return "counter_target_or_timing"
    return "resource_or_other"


def allocate_specialty_quotas(
    total_frames: int,
    quotas: Mapping[str, float] | None = None,
) -> dict[str, int]:
    """按五专项配比（默认 30/25/20/15/10）计算整数帧配额（总和严格等于 `total_frames`）"""
    q_map = dict(DEFAULT_FIVE_SPECIALTY_QUOTAS if quotas is None else quotas)
    raw = {k: float(v) * total_frames for k, v in q_map.items()}
    floored = {k: int(math.floor(v)) for k, v in raw.items()}
    rem = total_frames - sum(floored.values())
    order = sorted(q_map.keys(), key=lambda k: (-(raw[k] - floored[k]), k))
    for k in order[: max(0, rem)]:
        floored[k] += 1
    return floored


def classify_specialty_bucket(
    obs_single: Mapping[str, Any],
    root_paths: Sequence[np.ndarray],
    *,
    deck_name: str = "",
) -> str:
    """将决策帧划归五专项桶之一（交锋响应留费 / 链上反制 / 赛点防守 / 多步组合技 / 普通随机）"""
    g = obs_single["global"][0]
    p = obs_single["global_player"]
    wtype = int(g[_G_WINDOW_TYPE])
    chain_len = int(g[_G_CHAIN_LEN])
    showdown_site = int(g[_G_SHOWDOWN_SITE])
    is_chain_flag = int(g[_G_IS_CHAIN_WINDOW]) > 0

    if wtype == 3 or is_chain_flag or chain_len > 0:
        return "chain_counter_war"
    if wtype in (1, 2) or showdown_site >= 0:
        return "showdown_response_reserve"
    if len(p) >= 2 and min(int(p[0, _P_DIST_TO_WIN]), int(p[1, _P_DIST_TO_WIN])) <= 2:
        return "match_point_defense_holding"
    low_d = deck_name.lower()
    if any(kw in low_d for kw in _COMBO_KEYWORDS) and len(root_paths) >= 4:
        return "multi_step_combo"
    return "general_random"


def evaluate_search_gate_detailed(
    per_world_wp: np.ndarray,
    wp_means: np.ndarray,
    best_local_idx: int,
    *,
    worlds_validated: int,
    timed_out: bool,
    cfg: SearchTeacherConfig,
    base_local_idx: int | None = None,
    soft_dist_search_gain_vs_base: float | None = None,
) -> SearchGateDetail:
    """重构后的动作监督统计门禁（`best vs base_greedy` + 独立非互斥拒绝原因计数 + 软分布收益守卫）

    - 改招帧（`base_local_idx is not None and base_local_idx != best_local_idx`）：比较 `best` 与 `base_greedy`
      的配对世界优势，允许近似等价好招集合通过动作监督，不再因两好招打平而误杀；
    - 未改招帧：比较 `best` 与 `runner_up` 检验保底动作置信度；
    - 所有 6 项统计拒绝原因均独立、非互斥求值并记录，彻底消除联合检验无法拆解的盲区。
    """
    empty_flags = {k: False for k in REJECTION_FLAG_KEYS}
    n_c = len(wp_means)
    if n_c < 2:
        flags = {**empty_flags, "reject_margin_lt_min": True}
        return SearchGateDetail(
            abstained=True,
            action_supervision_mask=False,
            verdict_str=AbstentionVerdict.ABSTAIN_CLOSE_MARGIN.value,
            reason_zh="仅单一候选动作，无需教师监督。",
            comparison_mode="single_candidate",
            search_margin=0.0,
            top1_vs_top2_margin=0.0,
            ci95_low=0.0,
            ci95_high=0.0,
            p_eff=1.0,
            flip_rate=0.0,
            iqr_diff=0.0,
            rejection_flags=flags,
        )
    if timed_out or worlds_validated < cfg.min_validated_worlds:
        flags = {**empty_flags, "reject_lcb_le_zero": True}
        return SearchGateDetail(
            abstained=True,
            action_supervision_mask=False,
            verdict_str=AbstentionVerdict.ABSTAIN_HIDDEN_SENSITIVE.value,
            reason_zh=f"有效隐藏世界不足（validated={worlds_validated}, timed_out={timed_out}），已触发弃权保护。",
            comparison_mode="insufficient_worlds",
            search_margin=0.0,
            top1_vs_top2_margin=0.0,
            ci95_low=0.0,
            ci95_high=0.0,
            p_eff=1.0,
            flip_rate=1.0,
            iqr_diff=0.0,
            rejection_flags=flags,
        )

    other_indices = [i for i in range(n_c) if i != best_local_idx]
    runner_up = max(other_indices, key=lambda i: float(wp_means[i]))
    top1_vs_top2 = float(wp_means[best_local_idx]) - float(wp_means[runner_up])

    diverges = base_local_idx is not None and int(base_local_idx) != int(best_local_idx)
    ref_local_idx = int(base_local_idx) if diverges and base_local_idx is not None else runner_up
    comp_mode = "best_vs_base_greedy" if diverges else "best_vs_runner_up"

    q_best = [float(x) for x in per_world_wp[:, best_local_idx].tolist()]
    q_ref = [float(x) for x in per_world_wp[:, ref_local_idx].tolist()]

    diffs = np.asarray(q_best, dtype=np.float64) - np.asarray(q_ref, dtype=np.float64)
    margin = float(diffs.mean())
    non_tie = diffs[np.abs(diffs) > 1e-6]
    flip_rate = float(np.mean(non_tie < 0.0)) if len(non_tie) > 0 else 0.0

    wilcoxon_alpha_diag = float(cfg.require_wilcoxon_alpha) if cfg.require_wilcoxon_alpha is not None else 0.10
    # 严格解耦：传给 AbstentionConfig 的 alpha 永远是 cfg.ci_alpha（默认 0.05 = 真双侧 95% CI），
    # 绝不把 require_wilcoxon_alpha 混传进 Bootstrap CI 计算！
    abs_cfg = AbstentionConfig(
        min_effect_size=cfg.min_search_margin,
        confident_effect_size=max(cfg.min_search_margin, 0.06),
        confident_lcb95=0.0,
        alpha=float(cfg.ci_alpha),
        max_flip_rate=0.35 if cfg.max_cross_world_flip_rate is None else float(cfg.max_cross_world_flip_rate),
        max_iqr=cfg.diagnostic_max_iqr,
        bootstrap_samples=400,
        seed=cfg.seed,
    )
    comp = PairedWorldComparison(q_best_worlds=q_best, q_played_worlds=q_ref)
    rep = evaluate_abstention(comp, cfg=abs_cfg)
    p_eff = float(rep.wilcoxon_p if len(non_tie) >= 5 else rep.sign_test_p)

    # 逐项独立、非互斥求值（即使触发多项也全部如实记录）。
    soft_nonpos = bool(
        diverges and soft_dist_search_gain_vs_base is not None and float(soft_dist_search_gain_vs_base) <= 0.0
    )
    flags: dict[str, bool] = {
        "reject_margin_lt_min": bool(margin < cfg.min_search_margin),
        "reject_lcb_le_zero": bool(rep.ci95_low <= 1e-12),
        "reject_wilcoxon_p_gt_alpha": bool(p_eff > wilcoxon_alpha_diag),
        "reject_flip_gt_35": bool(flip_rate > 0.35),
        "reject_iqr_high": bool(rep.iqr_diff > cfg.diagnostic_max_iqr),
        "reject_soft_dist_nonpositive_gain": soft_nonpos,
    }

    # 按显式配置的活跃门禁规则裁定是否放行动作监督（默认取消 35% flip 硬切）。
    hard_reasons: list[str] = []
    if flags["reject_soft_dist_nonpositive_gain"]:
        hard_reasons.append("软教师分布期望收益相对底座非正")
    if flags["reject_margin_lt_min"]:
        hard_reasons.append(f"配对期望差 {margin:.1%} < {cfg.min_search_margin:.1%}")
    if cfg.require_lcb_positive and flags["reject_lcb_le_zero"]:
        hard_reasons.append(f"95% 置信下界 {rep.ci95_low:+.1%} <= 0")
    if cfg.require_wilcoxon_alpha is not None and p_eff > cfg.require_wilcoxon_alpha:
        hard_reasons.append(f"非参数检验 p={p_eff:.3f} > {cfg.require_wilcoxon_alpha:.2f}")
    if cfg.max_cross_world_flip_rate is not None and flip_rate > cfg.max_cross_world_flip_rate:
        hard_reasons.append(f"跨世界反转率 {flip_rate:.1%} > {cfg.max_cross_world_flip_rate:.1%}")

    if hard_reasons:
        if cfg.max_cross_world_flip_rate is not None and flip_rate > cfg.max_cross_world_flip_rate:
            verdict = AbstentionVerdict.ABSTAIN_HIDDEN_SENSITIVE.value
        else:
            verdict = AbstentionVerdict.ABSTAIN_CLOSE_MARGIN.value
        return SearchGateDetail(
            abstained=True,
            action_supervision_mask=False,
            verdict_str=verdict,
            reason_zh="；".join(hard_reasons) + "，已触发弃权保护。",
            comparison_mode=comp_mode,
            search_margin=round(margin, 6),
            top1_vs_top2_margin=round(top1_vs_top2, 6),
            ci95_low=round(float(rep.ci95_low), 6),
            ci95_high=round(float(rep.ci95_high), 6),
            p_eff=round(p_eff, 6),
            flip_rate=round(flip_rate, 6),
            iqr_diff=round(float(rep.iqr_diff), 6),
            rejection_flags=flags,
        )

    verdict_ok = (
        AbstentionVerdict.CONFIDENT_BETTER.value
        if margin >= max(cfg.min_search_margin, 0.06)
        else AbstentionVerdict.SLIGHT_EDGE.value
    )
    return SearchGateDetail(
        abstained=False,
        action_supervision_mask=True,
        verdict_str=verdict_ok,
        reason_zh=f"多世界配对期望优势显著（{comp_mode}, diff={margin:+.1%}, p={p_eff:.3f}），准予动作监督。",
        comparison_mode=comp_mode,
        search_margin=round(margin, 6),
        top1_vs_top2_margin=round(top1_vs_top2, 6),
        ci95_low=round(float(rep.ci95_low), 6),
        ci95_high=round(float(rep.ci95_high), 6),
        p_eff=round(p_eff, 6),
        flip_rate=round(flip_rate, 6),
        iqr_diff=round(float(rep.iqr_diff), 6),
        rejection_flags=flags,
    )


def evaluate_search_abstention(
    per_world_wp: np.ndarray,
    wp_means: np.ndarray,
    best_local_idx: int,
    *,
    worlds_validated: int,
    timed_out: bool,
    cfg: SearchTeacherConfig,
    base_local_idx: int | None = None,
    soft_dist_search_gain_vs_base: float | None = None,
) -> tuple[bool, str, str, float, float]:
    """兼容旧五元组接口的动作监督统计门禁包装（底层调用 `evaluate_search_gate_detailed`）"""
    det = evaluate_search_gate_detailed(
        per_world_wp,
        wp_means,
        best_local_idx,
        worlds_validated=worlds_validated,
        timed_out=timed_out,
        cfg=cfg,
        base_local_idx=base_local_idx,
        soft_dist_search_gain_vs_base=soft_dist_search_gain_vs_base,
    )
    return det.abstained, det.verdict_str, det.reason_zh, det.search_margin, det.flip_rate


def compute_reserve_target_from_search(
    obs_single: Mapping[str, Any],
    root_paths: Sequence[np.ndarray],
    cand_indices: Sequence[int],
    cand_wp_means: np.ndarray,
) -> tuple[int, dict[str, float | None], float]:
    """按不同留费方案的多世界信息集期望胜率差标注真实 `RESERVE` 目标（`0 / 1 / 2 / 3+`）"""
    avail_res = max(0, int(obs_single["global_player"][0, _P_AVAIL_RES]))
    quotes = np.asarray(obs_single.get("quotes", np.zeros((0, 10), dtype=np.int64)))
    cost_by_token: dict[int, int] = {}
    if quotes.ndim == 2 and quotes.shape[0] > 0 and quotes.shape[1] > _Q_ENERGY_COL:
        for row in quotes:
            tok = int(row[_Q_TOKEN_COL])
            cost = max(0, int(row[_Q_ENERGY_COL]))
            if tok not in cost_by_token or cost < cost_by_token[tok]:
                cost_by_token[tok] = cost

    bucket_best: list[float | None] = [None] * NUM_RESERVE_BUCKETS
    for local_i, r_idx in enumerate(cand_indices):
        path = root_paths[int(r_idx)]
        v = _wire_first_verb(path.tolist())
        ptr = _wire_first_entity_ptr(path.tolist())
        if v in (_VERB_PASS, _VERB_END_TURN, _VERB_STOP):
            est_cost = 0
        else:
            est_cost = cost_by_token.get(ptr, 1 if v in _REACTION_VERBS else 0)
        rem = max(0, avail_res - est_cost)
        b_idx = min(NUM_RESERVE_BUCKETS - 1, rem)
        wp = float(cand_wp_means[local_i])
        cur = bucket_best[b_idx]
        if cur is None or wp > cur:
            bucket_best[b_idx] = wp

    valid_buckets = [(i, v) for i, v in enumerate(bucket_best) if v is not None]
    if not valid_buckets:
        best_b = min(NUM_RESERVE_BUCKETS - 1, avail_res)
        return best_b, {name: None for name in RESERVE_BUCKETS}, 0.0

    best_b, best_wp = max(valid_buckets, key=lambda pair: (pair[1], pair[0]))
    zero_wp = bucket_best[0] if bucket_best[0] is not None else min(v for _, v in valid_buckets)
    adv = float(best_wp - zero_wp)
    bucket_dict = {
        name: (None if val is None else round(float(val), 6))
        for name, val in zip(RESERVE_BUCKETS, bucket_best, strict=True)
    }
    return int(best_b), bucket_dict, round(adv, 6)


def _score_single_slot_public(
    pool: Any,
    slot_id: int,
    model: V4Model,
    device: torch.device,
) -> tuple[float, int | None, list[list[int]] | None, bool]:
    """严格使用该席位自身合法公开观测评估单槽 `(v_act, actor, greedy_wire, is_forced)`"""
    use_t28 = bool(model.config.transition_dim > 0)
    b = pool.observe_and_legal_batch([slot_id], limit=4096)
    if b.get("errors"):
        return 0.5, None, None, False
    if len(b.get("forced_slots", ())) > 0:
        obs_f = pool.observe_for_slots([slot_id])
        actor_f = int(obs_f["frames"][0, 0])
        wb = adapt_batch(obs_f, device=device, config=model.config)
        v_act = float(model.encode(wb).v_pub_logit.float().sigmoid().item())
        wire = [[int(x) for x in r] for r in b["forced_paths"][0]]
        return v_act, actor_f, wire, True
    if not bool(b["exhaustive"][0]) or int(b["frame_offsets"][1]) <= int(b["frame_offsets"][0]):
        obs_e = pool.observe_for_slots([slot_id])
        actor_e = int(obs_e["frames"][0, 0])
        wb = adapt_batch(obs_e, device=device, config=model.config)
        v_act = float(model.encode(wb).v_pub_logit.float().sigmoid().item())
        [(_, tact_w)] = pool.tactical_actions_for_slots([slot_id], temperature=0.0, epsilon=0.0)
        return v_act, actor_e, [[int(x) for x in r] for r in tact_w], False

    obs_s = pool.observe_for_slots([slot_id])
    actor_s = int(obs_s["frames"][0, 0])
    wb = adapt_batch(obs_s, device=device, config=model.config)
    enc = model.encode(wb)
    v_act = float(enc.v_pub_logit.float().sigmoid().item())
    extra_kw = (
        {"transition_feat": b["transition_feat"], "trans_valid": b["trans_valid"]}
        if use_t28 and "transition_feat" in b
        else {}
    )
    lp = model.decoder.score_log_probs(enc, b["sequences"], b["frame_offsets"], b["masks"], **extra_kw)
    paths = split_paths(b["sequences"])
    pick = int(lp.argmax().item())
    return v_act, actor_s, paths[pick].tolist(), False


def _obs_has_hidden_randomness(obs_single: Mapping[str, Any]) -> tuple[bool, bool]:
    """根据公开观测判断当前局面是否存在隐藏牌随机性

    Returns:
        `(has_any_hidden_randomness, has_opp_hand_deck_swap_randomness)`：
        - 第一项覆盖对手暗手+牌库+盖伏与我方牌库整体随机性（适用于全状态快照与 `restricted_forks`）；
        - 第二项专指对手暗手/盖伏与对手牌库间存在可交换牌（适用于人类回放特权暗手哈希校验）。
    """
    gp = obs_single.get("global_player")
    if gp is None or len(gp) < 2:
        return True, True
    own_deck = max(0, int(gp[0, _P_DECK_LEFT]))
    opp_hand = max(0, int(gp[1, _P_HIDDEN_HAND]))
    opp_deck = max(0, int(gp[1, _P_DECK_LEFT]))
    opp_conc = max(0, int(gp[1, _P_CONCEALED]))
    has_any = (opp_hand + opp_deck + opp_conc >= 2) or (own_deck >= 2)
    has_opp_swap = (opp_hand + opp_conc >= 1) and (opp_deck >= 1)
    return has_any, has_opp_swap


def _assert_public_obs_invariant(
    src_obs: Mapping[str, Any],
    dst_obs: Mapping[str, Any],
    *,
    context: str,
) -> None:
    """硬断言重采样后的隐藏世界与原槽公开观测（排除 `slot_ids`）逐位一致，绝不放行公开信息篡改"""
    src_keys = sorted(k for k in src_obs if k != "slot_ids")
    dst_keys = sorted(k for k in dst_obs if k != "slot_ids")
    if src_keys != dst_keys:
        raise RuntimeError(f"public observation keys changed during {context}: src={src_keys} dst={dst_keys}")
    for key in src_keys:
        v0, v1 = src_obs[key], dst_obs[key]
        if isinstance(v0, np.ndarray) and isinstance(v1, np.ndarray):
            if v0.shape != v1.shape or not np.array_equal(v0, v1):
                raise RuntimeError(
                    f"public observation invariance violated during {context} on key={key!r} "
                    f"(shape {v0.shape} vs {v1.shape})"
                )
        elif v0 != v1:
            raise RuntimeError(f"public observation invariance violated during {context} on key={key!r}: {v0} != {v1}")


@torch.inference_mode()
def evaluate_crn_candidate_worlds_with_audit(
    pool: Any,
    src_slot: int,
    root_paths: Sequence[np.ndarray],
    cand_indices: Sequence[int],
    model: V4Model,
    root_actor: int,
    *,
    num_worlds: int,
    rollout_steps: int,
    seed: int,
    device: torch.device,
    closed_decklist: bool | None = None,
    scratch_pool: Any | None = None,
) -> tuple[np.ndarray, list[CandidateBranchSummary], str, WorldResamplingAudit]:
    """在同信息集配对隐藏世界（CRN）下评估全部候选 `C(s)`，并返回世界去重与公开观测一致性审计

    严格零策略融合、零偷看暗手、**严禁静默复制到原局面**：
    1. 闭表无特权池优先使用原生 `pool.restricted_forks([src_slot], seeds, [|C|])`，直接记录原生指纹；
    2. 开表目录池改用原生 `pool.save_snapshot(src_slot)` + `eval_pool.load_snapshot_resampled`
       重采样，再用 `diagnostic_copy_slots(group[0], group[1:])` 共享 CRN 并记录 `sha256(save_snapshot)`；
    3. 人类回放/自定义构筑槽（`save_snapshot` 明确提示 `custom_decks`/`human-replay` 不支持目录快照）
       改用 `eval_pool.mutate_slot_worldplan(src_slot, group[0], s_seed, w_seed)` 并校验公开观测不变与特权暗手去重；
    4. **任何重采样失败直接抛出 `RuntimeError` 中止**，绝不静默回退到 `diagnostic_copy_slots(src_slot, ...)`；
       每个重采样世界均校验公开观测与 `src_slot` 逐位一致；当 `W >= 2` 且存在隐藏随机性时硬断言 `unique_worlds > 1`。

    Returns:
        `(q_world_cand [W, |C|], cand_summaries, fork_backend_name, WorldResamplingAudit)` 四元组。
    """
    n_c = len(cand_indices)
    cand_wires = [root_paths[int(ci)].tolist() for ci in cand_indices]
    src_obs = pool.observe_for_slots([src_slot])
    has_any_hidden, has_opp_swap_hidden = _obs_has_hidden_randomness(src_obs)

    eval_pool: Any = None
    world_slot_grid: list[list[int]] = []
    world_hashes: list[str] = []
    fork_backend = "restricted_forks"

    # 1. 闭表无特权路径：原生 `restricted_forks`（每粒种子生成 4 个校验通过的同随机流隐藏世界）。
    try_restricted = closed_decklist is not False and hasattr(pool, "restricted_forks")
    if try_restricted:
        n_probes = max(1, (int(num_worlds) + 3) // 4)
        slot_ids = [src_slot] * n_probes
        probe_seeds = [((int(seed) + p * 0x9E3779B9) & 0xFFFFFFFFFFFFFFFF) for p in range(n_probes)]
        copies = [n_c] * n_probes
        try:
            fork_pool, offsets, fps, errs = pool.restricted_forks(slot_ids, probe_seeds, copies)
            ok_worlds: list[list[int]] = []
            ok_hashes: list[str] = []
            fp_cursor = 0
            for p_i, err in enumerate(errs):
                if err is not None:
                    continue
                lo, hi = int(offsets[p_i]), int(offsets[p_i + 1])
                for w_base in range(lo, hi, n_c):
                    fp_val = str(fps[fp_cursor]) if fp_cursor < len(fps) else ""
                    fp_cursor += 1
                    if w_base + n_c <= hi and len(ok_worlds) < num_worlds:
                        _assert_public_obs_invariant(
                            src_obs,
                            fork_pool.observe_for_slots([w_base]),
                            context=f"restricted_forks(world={len(ok_worlds)})",
                        )
                        ok_worlds.append(list(range(w_base, w_base + n_c)))
                        ok_hashes.append(fp_val)
            if ok_worlds:
                eval_pool = fork_pool
                world_slot_grid = ok_worlds
                world_hashes = ok_hashes
            elif closed_decklist is True:
                raise RuntimeError(f"restricted_forks returned 0 valid worlds on closed-decklist slot (errs={errs!r})")
        except Exception as exc:
            err_msg = str(exc).lower()
            is_open_pool_mismatch = (closed_decklist is None) and any(
                tok in err_msg for tok in ("known_to_viewer", "enable_privileged", "use_deck_summary")
            )
            if not is_open_pool_mismatch:
                raise RuntimeError(f"restricted_forks failed without silent fallback: {exc}") from exc
            eval_pool = None

    # 2. 开表 / 人类回放路径：`save_snapshot + load_snapshot_resampled` 或 `mutate_slot_worldplan`，严禁静默复制！
    if eval_pool is None:
        target_pool = scratch_pool if scratch_pool is not None else pool
        avail_slots = [s for s in range(int(target_pool.num_envs)) if s != src_slot]
        max_w_fit = len(avail_slots) // max(1, n_c)
        if max_w_fit < 1:
            raise RuntimeError(
                f"open/human CRN resampling requires >= {1 + n_c} pool slots, got {int(target_pool.num_envs)}"
            )
        if max_w_fit < int(num_worlds):
            raise RuntimeError(
                f"open/human CRN resampling requires {int(num_worlds)} worlds ({1 + int(num_worlds) * n_c} slots), "
                f"but pool only has {int(target_pool.num_envs)} slots (fits {max_w_fit} worlds)"
            )
        eff_w = int(num_worlds)
        eval_pool = target_pool

        snapshot_blob: bytes | None = None
        use_worldplan_for_human = False
        try:
            snapshot_blob = bytes(pool.save_snapshot(src_slot))
        except ValueError as snap_exc:
            low_msg = str(snap_exc).lower()
            if "custom_decks" in low_msg or "human-replay" in low_msg:
                use_worldplan_for_human = True
            else:
                raise RuntimeError(f"save_snapshot failed before open-decklist resampling: {snap_exc}") from snap_exc
        except Exception as snap_exc:
            raise RuntimeError(f"save_snapshot failed before open-decklist resampling: {snap_exc}") from snap_exc

        if not use_worldplan_for_human:
            assert snapshot_blob is not None
            fork_backend = "snapshot_resampled"
            for w_i in range(eff_w):
                group = avail_slots[w_i * n_c : (w_i + 1) * n_c]
                s_seed = (int(seed) ^ (w_i * 0x9E3779B97F4A7C15 + 1)) & 0xFFFFFFFFFFFFFFFF
                w_seed = (int(seed) ^ (w_i * 0xBF58476D1CE4E5B9 + 7)) & 0xFFFFFFFFFFFFFFFF
                try:
                    eval_pool.load_snapshot_resampled(group[0], snapshot_blob, s_seed, w_seed)
                except Exception as res_exc:
                    raise RuntimeError(
                        f"load_snapshot_resampled failed on world {w_i} (no silent copy fallback allowed): {res_exc}"
                    ) from res_exc
                _assert_public_obs_invariant(
                    src_obs,
                    eval_pool.observe_for_slots([group[0]]),
                    context=f"load_snapshot_resampled(world={w_i})",
                )
                world_blob = bytes(eval_pool.save_snapshot(group[0]))
                world_hashes.append(hashlib.sha256(world_blob).hexdigest())
                if len(group) > 1:
                    eval_pool.diagnostic_copy_slots(group[0], group[1:])
                world_slot_grid.append(group)
        else:
            fork_backend = "worldplan_resampled"
            for w_i in range(eff_w):
                group = avail_slots[w_i * n_c : (w_i + 1) * n_c]
                s_seed = (int(seed) ^ (w_i * 0x9E3779B97F4A7C15 + 1)) & 0xFFFFFFFFFFFFFFFF
                w_seed = (int(seed) ^ (w_i * 0xBF58476D1CE4E5B9 + 7)) & 0xFFFFFFFFFFFFFFFF
                try:
                    eval_pool.mutate_slot_worldplan(src_slot, group[0], s_seed, w_seed)
                except Exception as mut_exc:
                    raise RuntimeError(
                        f"mutate_slot_worldplan failed on human/custom slot world {w_i} "
                        f"(ensure enable_privileged=True; no silent copy fallback allowed): {mut_exc}"
                    ) from mut_exc
                _assert_public_obs_invariant(
                    src_obs,
                    eval_pool.observe_for_slots([group[0]]),
                    context=f"mutate_slot_worldplan(world={w_i})",
                )
                priv_cards = eval_pool.observe_privileged_for_slots([group[0]])["cards"]
                world_hashes.append(hashlib.sha256(np.ascontiguousarray(priv_cards).tobytes()).hexdigest())
                if len(group) > 1:
                    eval_pool.diagnostic_copy_slots(group[0], group[1:])
                world_slot_grid.append(group)

    w_count = len(world_slot_grid)
    unique_worlds = len(set(world_hashes))
    check_hidden = has_opp_swap_hidden if fork_backend == "worldplan_resampled" else has_any_hidden
    if w_count >= 2 and check_hidden and unique_worlds <= 1:
        raise RuntimeError(
            f"hidden world resampling collapsed to {unique_worlds} unique world(s) out of {w_count} "
            f"(backend={fork_backend}, seed={seed}); aborting to prevent fake multi-world evaluation"
        )
    resampling_meta = WorldResamplingAudit(
        world_hashes=tuple(world_hashes),
        unique_worlds=unique_worlds,
        public_obs_invariance_verified=True,
        has_hidden_randomness=check_hidden,
    )
    q_mat = np.full((w_count, n_c), 0.5, dtype=np.float64)
    opp_disrupted = np.zeros((w_count, n_c), dtype=bool)
    opp_passed = np.zeros((w_count, n_c), dtype=bool)
    pass_followup_wires: list[list[tuple[int, ...]]] = [[] for _ in range(n_c)]
    disrupt_followup_wires: list[list[int]] = [[] for _ in range(n_c)]

    # 3. 在每个 `(w, c_idx)` 上步进根候选 `cand_wires[c_idx]` 并仅用各自公开观测续演。
    for w_i, slot_group in enumerate(world_slot_grid):
        for c_i, s_id in enumerate(slot_group):
            win0 = eval_pool.step([(s_id, cand_wires[c_i])])[0]
            if win0 is not None:
                q_mat[w_i, c_i] = 1.0 if int(win0) == root_actor else 0.0
                opp_passed[w_i, c_i] = True
                continue

            in_immediate_window = True
            saw_opp_disrupt = False
            saw_opp_pass = False
            own_followup_wires: list[int] = []
            last_v_root = 0.5
            ended = False

            for _step in range(int(rollout_steps)):
                v_act, actor, wire, is_forced = _score_single_slot_public(eval_pool, s_id, model, device)
                if actor is None or wire is None:
                    break
                last_v_root = v_act if actor == root_actor else (1.0 - v_act)
                v_code = _wire_first_verb(wire)

                if actor != root_actor:
                    if in_immediate_window and not is_forced:
                        if v_code in _REACTION_VERBS:
                            saw_opp_disrupt = True
                        elif v_code == _VERB_PASS:
                            saw_opp_pass = True
                else:
                    if in_immediate_window and (saw_opp_disrupt or saw_opp_pass):
                        in_immediate_window = False
                    # 严格保存原始 wire_verb，禁止将未映射动词默认转成 PASS_BAIT！
                    if not is_forced and len(own_followup_wires) < 2:
                        own_followup_wires.append(int(v_code))

                win = eval_pool.step([(s_id, wire)])[0]
                if win is not None:
                    last_v_root = 1.0 if int(win) == root_actor else 0.0
                    ended = True
                    break

            if not ended:
                # 到达续演截断步，读一次最终公开叶估值。
                v_end, act_end, _, _ = _score_single_slot_public(eval_pool, s_id, model, device)
                if act_end is not None:
                    last_v_root = v_end if act_end == root_actor else (1.0 - v_end)

            q_mat[w_i, c_i] = float(np.clip(last_v_root, 0.0, 1.0))
            if saw_opp_disrupt:
                opp_disrupted[w_i, c_i] = True
                if own_followup_wires:
                    disrupt_followup_wires[c_i].append(own_followup_wires[0])
            else:
                opp_passed[w_i, c_i] = True
                if own_followup_wires:
                    pass_followup_wires[c_i].append(tuple(own_followup_wires[:2]))

    # 4. 聚合每个候选的真实动作条件化双分支监督标签（严禁对无合法反制世界补造价值，严禁未映射动词落入 PASS_BAIT！）。
    summaries: list[CandidateBranchSummary] = []
    for c_i, r_idx in enumerate(cand_indices):
        d_mask = opp_disrupted[:, c_i]
        p_mask = opp_passed[:, c_i]
        d_cnt = int(d_mask.sum())
        p_cnt = int(p_mask.sum())
        v_pass = float(q_mat[p_mask, c_i].mean()) if p_cnt > 0 else 0.5
        v_disrupt = float(q_mat[d_mask, c_i].mean()) if d_cnt > 0 else 0.5
        p_dis = float(d_cnt / max(1, w_count))

        best_pass_wires: tuple[int, ...] = ()
        if pass_followup_wires[c_i]:
            best_pass_wires = Counter(pass_followup_wires[c_i]).most_common(1)[0][0]
        best_pass_plan_verbs = tuple(
            (int(mv) if (mv := map_wire_verb_to_plan_verb(wv)) is not None else None) for wv in best_pass_wires
        )

        best_disrupt_wire: int | None = None
        if disrupt_followup_wires[c_i]:
            best_disrupt_wire = Counter(disrupt_followup_wires[c_i]).most_common(1)[0][0]
        best_disrupt_plan_verb: int | None = None
        if best_disrupt_wire is not None:
            mv_d = map_wire_verb_to_plan_verb(best_disrupt_wire)
            best_disrupt_plan_verb = int(mv_d) if mv_d is not None else None

        summaries.append(
            CandidateBranchSummary(
                cand_idx=int(r_idx),
                q_mean=round(float(q_mat[:, c_i].mean()), 6),
                p_disrupt=round(p_dis, 6),
                v_pass=round(v_pass, 6),
                v_disrupt=round(v_disrupt, 6),
                mask_pass=1.0 if p_cnt > 0 else 0.0,
                mask_disrupt=1.0 if d_cnt > 0 else 0.0,
                pass_world_count=p_cnt,
                disrupt_world_count=d_cnt,
                if_pass_verbs=best_pass_plan_verbs,
                if_disrupt_verb=best_disrupt_plan_verb,
                if_pass_wire_verbs=best_pass_wires,
                if_disrupt_wire_verb=best_disrupt_wire,
            )
        )

    return q_mat.astype(np.float32), summaries, fork_backend, resampling_meta


@torch.inference_mode()
def evaluate_crn_candidate_worlds(
    pool: Any,
    src_slot: int,
    root_paths: Sequence[np.ndarray],
    cand_indices: Sequence[int],
    model: V4Model,
    root_actor: int,
    *,
    num_worlds: int,
    rollout_steps: int,
    seed: int,
    device: torch.device,
    closed_decklist: bool | None = None,
    scratch_pool: Any | None = None,
) -> tuple[np.ndarray, list[CandidateBranchSummary], str]:
    """在同信息集配对隐藏世界（CRN）下评估全部候选 `C(s)` 的三元组兼容包装（内置全量 P0-1 重采样强断言）"""
    q_mat, summaries, fork_backend, _meta = evaluate_crn_candidate_worlds_with_audit(
        pool,
        src_slot,
        root_paths,
        cand_indices,
        model,
        root_actor,
        num_worlds=num_worlds,
        rollout_steps=rollout_steps,
        seed=seed,
        device=device,
        closed_decklist=closed_decklist,
        scratch_pool=scratch_pool,
    )
    return q_mat, summaries, fork_backend


def derive_disjoint_referee_seed(search_seed: int, *, search_probe_guard: int = 64) -> int:
    """由搜索种子派生完全互异的 64 位独立裁判种子，杜绝与搜索阶段探针种子序列碰撞

    Args:
        search_seed: 搜索阶段种子。
        search_probe_guard: 防碰撞保护的搜索探针步数上限（覆盖 `W_search <= 256`）。

    Returns:
        与 `search_seed` 及搜索探针序列严格互异的 64 位无符号整数裁判种子。
    """
    mask64 = 0xFFFFFFFFFFFFFFFF
    s_u64 = int(search_seed) & mask64
    forbidden = {(s_u64 + p * 0x9E3779B9) & mask64 for p in range(max(1, int(search_probe_guard)))}
    z = (s_u64 ^ 0xD6E8FEB86659FD93) & mask64
    while True:
        z = (z + 0x9E3779B97F4A7C15) & mask64
        x = z
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask64
        cand = (x ^ (x >> 31)) & mask64
        if cand != s_u64 and cand not in forbidden:
            return int(cand)


def _match_action_path_index(
    root_paths: Sequence[np.ndarray],
    target_path: Sequence[Sequence[int]],
) -> int | None:
    """在根全量合法路径中精确匹配目标 wire 路径下标（逐行逐元素比对，不命中返回 `None`）"""
    target_list = [[int(x) for x in row] for row in target_path]
    for idx, r_path in enumerate(root_paths):
        if r_path.tolist() == target_list:
            return int(idx)
    return None


@torch.inference_mode()
def evaluate_independent_referee_audit(
    pool: Any,
    src_slot: int,
    root_paths: Sequence[np.ndarray],
    *,
    base_action_idx: int,
    teacher_action_idx: int,
    search_wp_base: float,
    search_wp_teacher: float,
    model: V4Model,
    root_actor: int,
    search_seed: int,
    referee_worlds: int = 32,
    rollout_steps: int = 14,
    device: torch.device,
    tie_tol: float = 1e-6,
    closed_decklist: bool | None = None,
    search_world_hashes: Sequence[str] = (),
    teacher_probs: np.ndarray | None = None,
    extra_cand_indices: Sequence[int] = (),
    scratch_pool: Any | None = None,
) -> IndependentRefereeFrameAudit:
    """在独立裁判隐藏世界集合上对 `(a_teacher, a_base)` 及可选好招支持集执行无偏成对 CRN 评估

    严格使用与 `search_seed` 完全互异的 `referee_seed` 重新采样 `referee_worlds` 个隐藏世界与
    未来随机流，**绝不对 `delta = wp_ref(a_teacher) - wp_ref(a_base)` 做 `max(0.0, ...)` 截断**，
    真实记录改好、改坏（负收益）与打平，同时计算软教师分布期望收益并硬审计世界去重与零重合。

    Returns:
        包含完整带符号净收益、软分布裁判收益、候选裁判胜率映射与世界去重审计的 `IndependentRefereeFrameAudit`。
    """
    if referee_worlds < 1:
        raise ValueError("referee_worlds must be >= 1")
    s_seed = int(search_seed) & 0xFFFFFFFFFFFFFFFF
    ref_seed = derive_disjoint_referee_seed(s_seed)
    assert ref_seed != s_seed

    search_gain_signed = float(search_wp_teacher) - float(search_wp_base)
    search_hash_set = set(search_world_hashes)
    unique_search_worlds = len(search_hash_set)

    # 若教师未改招（a_teacher == a_base）且未要求评估额外候选，成对 CRN 净差恒为 0.0。
    extra_distinct = [
        int(c) for c in extra_cand_indices if int(c) != int(teacher_action_idx) and int(c) != int(base_action_idx)
    ]
    if int(teacher_action_idx) == int(base_action_idx) and not extra_distinct:
        return IndependentRefereeFrameAudit(
            search_seed=s_seed,
            referee_seed=ref_seed,
            referee_worlds_requested=int(referee_worlds),
            referee_worlds_validated=int(referee_worlds),
            fork_backend="identical_action_noop",
            base_action_idx=int(base_action_idx),
            teacher_action_idx=int(teacher_action_idx),
            search_wp_base=round(float(search_wp_base), 6),
            search_wp_teacher=round(float(search_wp_teacher), 6),
            search_gain_signed=round(search_gain_signed, 6),
            referee_wp_base=round(float(search_wp_base), 6),
            referee_wp_teacher=round(float(search_wp_teacher), 6),
            referee_delta_signed=0.0,
            referee_per_world_deltas=(0.0,) * int(referee_worlds),
            outcome="tie",
            unique_search_worlds=unique_search_worlds,
            unique_referee_worlds=0,
            search_referee_overlap_worlds=0,
            all_referee_worlds_identical=False,
            public_obs_invariance_verified=True,
            has_hidden_randomness=True,
            soft_dist_referee_gain_vs_base=0.0,
            referee_cand_wp={int(base_action_idx): round(float(search_wp_base), 6)},
        )

    # 构建裁判候选清单：[teacher_action_idx, base_action_idx, *软分布正概率支持动作, *可选全候选]。
    ref_cands: list[int] = [int(teacher_action_idx)]
    if int(base_action_idx) not in ref_cands:
        ref_cands.append(int(base_action_idx))
    if teacher_probs is not None:
        probs_arr = np.asarray(teacher_probs, dtype=np.float64)
        support_ids = [int(i) for i in np.flatnonzero(probs_arr > 1e-6).tolist()]
        for sid in support_ids:
            if sid not in ref_cands:
                ref_cands.append(sid)
    for ec in extra_distinct:
        if ec not in ref_cands:
            ref_cands.append(ec)

    # 若外部非闭表池容量刚好只够 2 候选，优先保留 [teacher, base] 避免池溢出。
    if closed_decklist is False:
        target_pool = scratch_pool if scratch_pool is not None else pool
        avail_n = max(0, int(target_pool.num_envs) - 1)
        max_c_fit = avail_n // max(1, int(referee_worlds))
        if max_c_fit >= 2 and len(ref_cands) > max_c_fit:
            ref_cands = ref_cands[:max_c_fit]

    q_ref, _ref_summaries, ref_backend, ref_meta = evaluate_crn_candidate_worlds_with_audit(
        pool,
        src_slot,
        root_paths,
        ref_cands,
        model,
        root_actor,
        num_worlds=int(referee_worlds),
        rollout_steps=int(rollout_steps),
        seed=ref_seed,
        device=device,
        closed_decklist=closed_decklist,
        scratch_pool=scratch_pool,
    )
    ref_hash_set = set(ref_meta.world_hashes)
    overlap_worlds = len(search_hash_set & ref_hash_set) if search_hash_set else 0
    if (
        ref_meta.has_hidden_randomness
        and search_hash_set
        and ref_backend in ("restricted_forks", "snapshot_resampled")
        and overlap_worlds > 0
    ):
        raise RuntimeError(
            f"search and referee hidden worlds overlapped ({overlap_worlds} shared worlds out of "
            f"{len(search_hash_set)} search / {len(ref_hash_set)} referee, backend={ref_backend})"
        )

    teacher_col = ref_cands.index(int(teacher_action_idx))
    base_col = ref_cands.index(int(base_action_idx))
    ref_wp_teacher = float(q_ref[:, teacher_col].mean())
    ref_wp_base = float(q_ref[:, base_col].mean())
    per_world_deltas = q_ref[:, teacher_col].astype(np.float64) - q_ref[:, base_col].astype(np.float64)
    # 严格保留带符号净收益，严禁 max(0.0, ...) 截断！
    ref_delta_signed = float(ref_wp_teacher - ref_wp_base)
    all_identical = bool(
        per_world_deltas.size >= 2 and float(np.max(per_world_deltas) - np.min(per_world_deltas)) <= 1e-12
    )
    ref_cand_wp = {int(cid): round(float(q_ref[:, idx_c].mean()), 6) for idx_c, cid in enumerate(ref_cands)}

    soft_ref_gain: float | None = None
    if teacher_probs is not None:
        probs_arr = np.asarray(teacher_probs, dtype=np.float64)
        pos_ids = [int(i) for i in np.flatnonzero(probs_arr > 1e-9).tolist()]
        if pos_ids and all(pid in ref_cand_wp for pid in pos_ids):
            soft_wp = sum(float(probs_arr[pid]) * float(ref_cand_wp[pid]) for pid in pos_ids)
            soft_ref_gain = round(float(soft_wp - ref_wp_base), 6)

    if ref_delta_signed > float(tie_tol):
        outcome = "improved"
    elif ref_delta_signed < -float(tie_tol):
        outcome = "degraded"
    else:
        outcome = "tie"

    return IndependentRefereeFrameAudit(
        search_seed=s_seed,
        referee_seed=ref_seed,
        referee_worlds_requested=int(referee_worlds),
        referee_worlds_validated=int(q_ref.shape[0]),
        fork_backend=ref_backend,
        base_action_idx=int(base_action_idx),
        teacher_action_idx=int(teacher_action_idx),
        search_wp_base=round(float(search_wp_base), 6),
        search_wp_teacher=round(float(search_wp_teacher), 6),
        search_gain_signed=round(search_gain_signed, 6),
        referee_wp_base=round(ref_wp_base, 6),
        referee_wp_teacher=round(ref_wp_teacher, 6),
        referee_delta_signed=round(ref_delta_signed, 6),
        referee_per_world_deltas=tuple(round(float(x), 6) for x in per_world_deltas.tolist()),
        outcome=outcome,
        unique_search_worlds=unique_search_worlds,
        unique_referee_worlds=ref_meta.unique_worlds,
        search_referee_overlap_worlds=overlap_worlds,
        all_referee_worlds_identical=all_identical,
        public_obs_invariance_verified=ref_meta.public_obs_invariance_verified,
        has_hidden_randomness=ref_meta.has_hidden_randomness,
        soft_dist_referee_gain_vs_base=soft_ref_gain,
        referee_cand_wp=ref_cand_wp,
    )


def _bootstrap_mean_ci95_pp(
    values_pp: Sequence[float],
    *,
    num_samples: int = 1000,
    seed: int = 20261225,
) -> list[float]:
    """对带符号百分点序列计算确定性 Bootstrap 95% 置信区间（完整保留负值边界）"""
    if not values_pp:
        return [0.0, 0.0]
    arr = np.asarray(values_pp, dtype=np.float64)
    if arr.size == 1:
        val = round(float(arr[0]), 4)
        return [val, val]
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(max(100, int(num_samples)), arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def summarize_independent_referee_audit(
    decisions: Sequence[SearchTeacherDecision],
    *,
    tie_tol: float = 1e-6,
    bootstrap_samples: int = 1000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """汇总「搜索与独立裁判分离」无偏审计指标（含负收益、改坏率、Bootstrap CI95 与选择偏差虚高）"""
    n_total = len(decisions)
    diverged = [d for d in decisions if d.diverges_from_base]
    ref_decs = [d for d in decisions if d.referee_audit is not None]
    n_ref = len(ref_decs)

    def _agg_subset(sub_all: Sequence[SearchTeacherDecision], b_seed: int) -> dict[str, Any]:
        sub_ref = [d for d in sub_all if d.referee_audit is not None]
        m = len(sub_ref)
        if m == 0:
            return {
                "referee_evaluated_frames": 0,
                "referee_improved_count": 0,
                "referee_degraded_count": 0,
                "referee_tie_count": 0,
                "referee_improved_rate": 0.0,
                "referee_degraded_rate": 0.0,
                "referee_tie_rate": 0.0,
                "referee_net_gain_pp": 0.0,
                "referee_net_gain_ci95_pp": [0.0, 0.0],
                "mean_search_gain_pp": 0.0,
                "selection_bias_inflation_pp": 0.0,
            }
        ref_deltas_pp = [float(d.referee_audit.referee_delta_signed) * 100.0 for d in sub_ref if d.referee_audit]
        search_gains_pp = [float(d.referee_audit.search_gain_signed) * 100.0 for d in sub_ref if d.referee_audit]
        imp = sum(1 for v in ref_deltas_pp if v > tie_tol * 100.0)
        deg = sum(1 for v in ref_deltas_pp if v < -tie_tol * 100.0)
        ties = m - imp - deg
        mean_ref_pp = float(np.mean(ref_deltas_pp))
        mean_search_pp = float(np.mean(search_gains_pp))
        return {
            "referee_evaluated_frames": m,
            "referee_improved_count": imp,
            "referee_degraded_count": deg,
            "referee_tie_count": ties,
            "referee_improved_rate": round(imp / m, 6),
            "referee_degraded_rate": round(deg / m, 6),
            "referee_tie_rate": round(ties / m, 6),
            "referee_net_gain_pp": round(mean_ref_pp, 4),
            "referee_net_gain_ci95_pp": _bootstrap_mean_ci95_pp(
                ref_deltas_pp, num_samples=bootstrap_samples, seed=b_seed
            ),
            "mean_search_gain_pp": round(mean_search_pp, 4),
            "selection_bias_inflation_pp": round(mean_search_pp - mean_ref_pp, 4),
        }

    div_stats = _agg_subset(decisions, seed)
    non_abs_stats = _agg_subset([d for d in decisions if not d.abstained], seed + 17)

    # 全体帧口径：未改招帧（a_teacher == a_base）净收益严格为 0.0；已改招且经裁判帧保留真实带符号 delta。
    all_frame_ref_pp: list[float] = []
    all_frame_search_pp: list[float] = []
    missing_ref_on_diverged = 0
    for d in decisions:
        if d.referee_audit is not None:
            all_frame_ref_pp.append(float(d.referee_audit.referee_delta_signed) * 100.0)
            all_frame_search_pp.append(float(d.referee_audit.search_gain_signed) * 100.0)
        elif not d.diverges_from_base:
            all_frame_ref_pp.append(0.0)
            all_frame_search_pp.append(0.0)
        else:
            missing_ref_on_diverged += 1

    if n_ref > 0 and all_frame_ref_pp:
        all_mean_ref_pp = float(np.mean(all_frame_ref_pp))
        all_mean_search_pp = float(np.mean(all_frame_search_pp))
        all_ref_ci95 = _bootstrap_mean_ci95_pp(all_frame_ref_pp, num_samples=bootstrap_samples, seed=seed + 31)
        all_bias_pp = all_mean_search_pp - all_mean_ref_pp
    else:
        all_mean_ref_pp = 0.0
        all_mean_search_pp = 0.0
        all_ref_ci95 = [0.0, 0.0]
        all_bias_pp = 0.0

    all_seeds_disjoint = all(
        d.referee_audit is not None and int(d.referee_audit.referee_seed) != int(d.referee_audit.search_seed)
        for d in ref_decs
    )
    identical_delta_frames = sum(
        1 for d in ref_decs if d.referee_audit is not None and d.referee_audit.all_referee_worlds_identical
    )
    total_overlaps = sum(
        int(d.referee_audit.search_referee_overlap_worlds) for d in ref_decs if d.referee_audit is not None
    )
    pub_obs_ok = all(
        d.public_obs_invariance_verified and (d.referee_audit is None or d.referee_audit.public_obs_invariance_verified)
        for d in decisions
    )
    unique_ref_vals = [
        int(d.referee_audit.unique_referee_worlds)
        for d in ref_decs
        if d.referee_audit is not None and d.referee_audit.unique_referee_worlds > 0
    ]

    return {
        "enabled": n_ref > 0,
        "total_frames": n_total,
        "diverged_frames": len(diverged),
        "missing_referee_on_diverged_frames": missing_ref_on_diverged,
        "all_seeds_disjoint": all_seeds_disjoint,
        "identical_referee_world_delta_frames": identical_delta_frames,
        "total_search_referee_world_overlaps": total_overlaps,
        "min_unique_referee_worlds": min(unique_ref_vals) if unique_ref_vals else 0,
        "mean_unique_referee_worlds": round(float(np.mean(unique_ref_vals)), 3) if unique_ref_vals else 0.0,
        "public_obs_invariance_verified": pub_obs_ok,
        **div_stats,
        "all_frames_referee_net_gain_pp": round(all_mean_ref_pp, 4),
        "all_frames_referee_net_gain_ci95_pp": all_ref_ci95,
        "all_frames_search_gain_pp": round(all_mean_search_pp, 4),
        "all_frames_selection_bias_inflation_pp": round(all_bias_pp, 4),
        "non_abstained_only": non_abs_stats,
    }


def summarize_human_endgame_audit(decisions: Sequence[SearchTeacherDecision]) -> dict[str, Any]:
    """严格分拆人类残局的「任意改招率」与「精确命中人类标注动作率」，杜绝口径混淆"""
    human_decs = [d for d in decisions if d.source == "human_endgame" or d.teacher_recovered_target_action is not None]
    n_h = len(human_decs)
    if n_h == 0:
        return {
            "num_human_frames": 0,
            "human_any_change_count": 0,
            "human_any_change_rate": 0.0,
            "human_exact_target_recovery_count": 0,
            "human_exact_target_recovery_rate": 0.0,
            "human_changed_to_non_target_count": 0,
            "human_exact_target_recovery_non_abstained_count": 0,
            "human_exact_target_recovery_non_abstained_rate": 0.0,
            "per_case_records": [],
        }

    any_change_cnt = sum(1 for d in human_decs if d.diverges_from_base)
    exact_rec_cnt = sum(1 for d in human_decs if d.teacher_recovered_target_action is True)
    changed_non_target_cnt = sum(
        1 for d in human_decs if d.diverges_from_base and d.teacher_recovered_target_action is not True
    )
    non_abs_h = [d for d in human_decs if not d.abstained]
    non_abs_rec_cnt = sum(1 for d in non_abs_h if d.teacher_recovered_target_action is True)

    per_case: list[dict[str, Any]] = []
    for d in human_decs:
        per_case.append(
            {
                "episode_id": d.episode_id,
                "series_id": d.series_id,
                "base_greedy_idx": d.base_greedy_idx,
                "teacher_best_idx": d.fusion_audit.info_set_best_cand_idx,
                "human_target_action_idx": d.human_target_action_idx,
                "base_greedy_verb": d.base_greedy_verb,
                "teacher_best_verb": d.teacher_best_verb,
                "human_target_verb": d.human_target_verb,
                "human_target_desc": d.human_target_desc,
                "diverges_from_base": bool(d.diverges_from_base),
                "teacher_recovered_target_action": bool(d.teacher_recovered_target_action),
                "abstained": bool(d.abstained),
                "search_gain_vs_base": round(float(d.search_gain_vs_base), 6),
                "referee_delta_signed": (
                    round(float(d.referee_audit.referee_delta_signed), 6) if d.referee_audit is not None else None
                ),
                "referee_outcome": (d.referee_audit.outcome if d.referee_audit is not None else None),
            }
        )

    return {
        "num_human_frames": n_h,
        "human_any_change_count": any_change_cnt,
        "human_any_change_rate": round(any_change_cnt / n_h, 6),
        "human_exact_target_recovery_count": exact_rec_cnt,
        "human_exact_target_recovery_rate": round(exact_rec_cnt / n_h, 6),
        "human_changed_to_non_target_count": changed_non_target_cnt,
        "human_exact_target_recovery_non_abstained_count": non_abs_rec_cnt,
        "human_exact_target_recovery_non_abstained_rate": (
            round(non_abs_rec_cnt / len(non_abs_h), 6) if non_abs_h else 0.0
        ),
        "per_case_records": per_case,
    }


def _decode_privileged_opp_cards(
    card_rows: np.ndarray,
    struct_features: np.ndarray,
    opp_avail_res: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """将 `Feat4EnvPool.observe_privileged_for_slots` 原始卡行解码为暗手/盖伏卡牌字典（仅用于离线写标签）"""
    hand_cards: list[dict[str, Any]] = []
    concealed_cards: list[dict[str, Any]] = []
    n_rows = int(struct_features.shape[0])
    for row in card_rows:
        raw_def = int(row[0])
        kind = int(row[1])
        if kind not in (0, 1):
            continue
        sf_idx = raw_def + 2
        if 0 <= sf_idx < n_rows:
            sf = struct_features[sf_idx]
            energy = float(sf[_SF_ENERGY_NORM]) * 12.0
            might = float(sf[_SF_MIGHT_NORM]) * 12.0
            is_unit = bool(sf[_SF_IS_UNIT] > 0.5)
            is_spell = bool(sf[_SF_IS_SPELL] > 0.5)
            is_reaction = bool(sf[_SF_IS_REACTION] > 0.5)
            is_action = bool(sf[_SF_IS_ACTION] > 0.5)
            is_hidden = bool(sf[_SF_IS_HIDDEN] > 0.5)
        else:
            energy = 0.0
            might = 0.0
            is_unit = False
            is_spell = False
            is_reaction = False
            is_action = False
            is_hidden = False
        info = {
            "energy": energy,
            "might": might,
            "is_unit": is_unit,
            "is_spell": is_spell,
            "is_reaction": is_reaction,
            "is_action": is_action,
            "is_hidden": is_hidden,
            "can_afford": energy <= float(opp_avail_res) + 1e-4,
        }
        if kind == 0:
            hand_cards.append(info)
        else:
            concealed_cards.append(info)
    return hand_cards, concealed_cards


def _extract_offline_opp_read_labels(
    pool: Any,
    src_slot: int,
    obs_single: Mapping[str, Any],
    *,
    priv_label_pool: Any | None,
    card_struct_features: np.ndarray | None,
) -> tuple[list[dict[str, Any]] | None, list[dict[str, Any]] | None, bool, np.ndarray]:
    """在公开搜索与独立裁判完全结束后，离线提取对手暗手/盖伏用于写训练标签（绝不传入模型或搜索！）

    - 优先通过独立 1 槽只读影子特权池 `priv_label_pool`（`save_snapshot -> load_snapshot_exact`）解码；
    - 其次若 `pool` 本身开启特权（如人类回放池）则直接调用 `pool.observe_privileged_for_slots([src_slot], 0)`；
    - 若无任何特权观测源，显式返回 `has_privileged_opp_obs=False` 与 `opp_read_mask=[0]*6+[1]*4`，
      绝不把缺失的前 6 维即时读牌当成假负例！
    """
    opp_avail_res = int(obs_single["global_player"][1, _P_AVAIL_RES]) if len(obs_single["global_player"]) >= 2 else 0
    priv_raw: Mapping[str, Any] | None = None
    sf_arr = card_struct_features

    if priv_label_pool is not None:
        blob = bytes(pool.save_snapshot(src_slot))
        priv_label_pool.load_snapshot_exact(0, blob)
        priv_raw = priv_label_pool.observe_privileged_for_slots([0], 0)
        if sf_arr is None:
            sf_arr = priv_label_pool.card_struct_features()
    elif hasattr(pool, "observe_privileged_for_slots"):
        try:
            priv_raw = pool.observe_privileged_for_slots([src_slot], 0)
            if sf_arr is None:
                sf_arr = pool.card_struct_features()
        except Exception:
            priv_raw = None

    if priv_raw is None or sf_arr is None:
        return None, None, False, np.asarray(_UNPRIVILEGED_OPP_READ_MASK, dtype=np.float32)

    hand_cards, conc_cards = _decode_privileged_opp_cards(priv_raw["cards"], sf_arr, opp_avail_res)
    return hand_cards, conc_cards, True, np.asarray(_PRIVILEGED_OPP_READ_MASK, dtype=np.float32)


def extract_search_teacher_for_slot(
    pool: Any,
    ext: Any,
    model: V4Model,
    *,
    src_slot: int,
    episode_id: str,
    series_id: str,
    seed: int,
    cfg: SearchTeacherConfig,
    device: torch.device,
    deck_name: str = "",
    scratch_pool: Any | None = None,
    priv_label_pool: Any | None = None,
    card_struct_features: np.ndarray | None = None,
    source: str = "selfplay",
    human_target_action_path: Sequence[Sequence[int]] | None = None,
    human_target_desc: str | None = None,
) -> SearchTeacherDecision | None:
    """对活跃槽位执行零策略融合 CRN 多世界搜索教师标注并产出标准 `CoTEpisodeFrame`

    Args:
        pool: 持有活跃根局面的 `Feat4EnvPool`（调用前后 `src_slot` 保持只读不变）。
        ext: 原生桥接模块。
        model: 冻结评估 `V4Model`。
        src_slot: 待标注根槽号。
        episode_id: 所属对局 ID。
        series_id: 所属系列赛 ID。
        seed: 确定性随机种子。
        cfg: 搜索教师超参配置。
        device: 推理设备。
        deck_name: 行动方构筑名（用于五专项分类）。
        scratch_pool: 可选用于开表 CRN 克隆的辅助池。

    Returns:
        成功标注返回 `SearchTeacherDecision`；遇单选强制帧或超宽截断帧返回 `None`。
    """
    b = pool.observe_and_legal_batch([src_slot], limit=4096)
    if b.get("errors") or len(b.get("forced_slots", ())) > 0:
        return None
    if not bool(b["exhaustive"][0]) or int(b["frame_offsets"][1]) <= int(b["frame_offsets"][0]):
        return None

    obs_single = pool.observe_for_slots([src_slot])
    root_paths = split_paths(b["sequences"])
    k_root = len(root_paths)
    if k_root < 2:
        return None

    actor = int(obs_single["frames"][0, 0])
    turn = int(obs_single["global"][0, _G_TURN])
    use_t28 = bool(model.config.transition_dim > 0)

    # 1. 先算冻结底座公开先验以筛选候选子集 C(s)（Top-4 + 强制 Pass/EndTurn/Reveal/Reaction）。
    with torch.inference_mode():
        wb = adapt_batch(obs_single, device=device, config=model.config)
        enc = model.encode(wb)
        extra_kw = (
            {"transition_feat": b["transition_feat"], "trans_valid": b["trans_valid"]}
            if use_t28 and "transition_feat" in b
            else {}
        )
        base_lp = model.decoder.score_log_probs(enc, b["sequences"], b["frame_offsets"], b["masks"], **extra_kw)
        base_lp_np = base_lp.float().cpu().numpy()

    cand_indices = select_search_candidates(base_lp_np, root_paths, top_k=cfg.top_k_candidates)
    if len(cand_indices) < 2:
        return None
    base_greedy_idx = int(np.argmax(base_lp_np))
    base_greedy_verb = _wire_first_verb(root_paths[base_greedy_idx].tolist())

    # 2. 核心：同信息集 CRN 配对隐藏世界展开，产出无 Strategy Fusion 的 Q(w, a) 矩阵与世界重采样审计。
    q_world_cand, cand_summaries, fork_backend, search_meta = evaluate_crn_candidate_worlds_with_audit(
        pool,
        src_slot,
        root_paths,
        cand_indices,
        model,
        actor,
        num_worlds=cfg.num_worlds,
        rollout_steps=cfg.rollout_steps,
        seed=seed,
        device=device,
        closed_decklist=cfg.closed_decklist,
        scratch_pool=scratch_pool,
    )

    # 可选叠加原生 Feat4MctsBatchSearch 深度统计（仅在开表或显式启用时，仍严格守卫零策略融合）。
    timed_out = False
    if cfg.use_mcts_refinement:
        s_kw: dict[str, Any] = {
            "num_worlds": cfg.num_worlds,
            "seed": int(seed) & 0xFFFFFFFFFFFFFFFF,
            "enable_transition": use_t28,
            "options": {
                "max_depth": cfg.max_depth,
                "sims_per_world": cfg.sims_per_world,
                "deadline_ms": cfg.deadline_ms,
            },
        }
        if cfg.closed_decklist:
            n_d = max(1, len(getattr(pool, "deck_ids", ())))
            s_kw["hypotheses"] = [[int(seed) % n_d]]
        search = ext.Feat4MctsBatchSearch(pool, [src_slot], **s_kw)
        rows, _, _ = run_search(model, search)
        timed_out = bool(rows[0].get("timed_out", False))

    # 3. 严格由信息集一致期望 `E_w[Q(w, a)]` 在好招支持集上导出软教师分布并执行 Strategy Fusion 审计。
    teacher_probs, best_root_idx, fusion_audit = compute_info_set_policy_and_fusion_audit(
        q_world_cand,
        cand_indices,
        k_root,
        temperature=cfg.policy_temperature,
        base_action_idx=base_greedy_idx,
        good_set_tol=cfg.good_set_tol,
    )
    assert fusion_audit.teacher_argmax_matches_info_set

    best_local_idx = cand_indices.index(best_root_idx)
    base_local_idx = cand_indices.index(base_greedy_idx)
    cand_wp_means = q_world_cand.mean(axis=0)
    worlds_validated = int(q_world_cand.shape[0])
    diverges_from_base = best_root_idx != base_greedy_idx
    search_wp_base = float(cand_wp_means[base_local_idx])
    search_wp_teacher = float(cand_wp_means[best_local_idx])
    # 完整保留带符号搜索收益差（严禁 max(0.0, ...) 截断）。
    search_gain_vs_base = float(search_wp_teacher - search_wp_base)
    soft_dist_search_wp = sum(
        float(teacher_probs[int(r_idx)]) * float(cand_wp_means[local_i]) for local_i, r_idx in enumerate(cand_indices)
    )
    soft_dist_search_gain = float(soft_dist_search_wp - search_wp_base)

    # 3b. 可选「搜索与独立裁判分离」：用严格互异种子重新采样 W_referee 个世界进行无偏评估。
    referee_audit: IndependentRefereeFrameAudit | None = None
    if cfg.referee_worlds > 0 and (diverges_from_base or cfg.referee_evaluate_all_candidates):
        referee_audit = evaluate_independent_referee_audit(
            pool,
            src_slot,
            root_paths,
            base_action_idx=base_greedy_idx,
            teacher_action_idx=best_root_idx,
            search_wp_base=search_wp_base,
            search_wp_teacher=search_wp_teacher,
            model=model,
            root_actor=actor,
            search_seed=seed,
            referee_worlds=cfg.referee_worlds,
            rollout_steps=cfg.rollout_steps,
            device=device,
            tie_tol=cfg.referee_tie_tol,
            closed_decklist=cfg.closed_decklist,
            search_world_hashes=search_meta.world_hashes,
            teacher_probs=teacher_probs,
            extra_cand_indices=(cand_indices if cfg.referee_evaluate_all_candidates else ()),
            scratch_pool=scratch_pool,
        )

    # 4. 重构后的动作监督门禁（best vs base_greedy + 全部独立非互斥拒绝原因计数 + 软分布收益守护）。
    gate_detail = evaluate_search_gate_detailed(
        q_world_cand,
        cand_wp_means,
        best_local_idx,
        worlds_validated=worlds_validated,
        timed_out=timed_out,
        cfg=cfg,
        base_local_idx=base_local_idx,
        soft_dist_search_gain_vs_base=soft_dist_search_gain,
    )
    abstained = gate_detail.abstained
    verdict_str = gate_detail.verdict_str
    reason_zh = gate_detail.reason_zh
    margin = gate_detail.search_margin
    flip_rate = gate_detail.flip_rate
    action_sup_mask = gate_detail.action_supervision_mask

    # 5. 按留费桶多世界搜索价值差标注 `RESERVE` 目标。
    reserve_target, reserve_bucket_values, reserve_adv = compute_reserve_target_from_search(
        obs_single,
        root_paths,
        cand_indices,
        cand_wp_means,
    )

    best_summary = cand_summaries[best_local_idx]
    best_wire = root_paths[best_root_idx].tolist()
    teacher_best_verb = _wire_first_verb(best_wire)
    mapped_root_verb = map_wire_verb_to_plan_verb(teacher_best_verb)
    root_ptr = _wire_first_entity_ptr(best_wire)

    human_target_idx: int | None = None
    human_target_verb: int | None = None
    teacher_recovered_target: bool | None = None
    if human_target_action_path is not None:
        human_target_idx = _match_action_path_index(root_paths, human_target_action_path)
        human_target_verb = _wire_first_verb(human_target_action_path)
        if human_target_idx is not None:
            teacher_recovered_target = best_root_idx == human_target_idx
        else:
            teacher_recovered_target = teacher_best_verb == human_target_verb

    # 严格映射 4 槽条件浅树动词：遇未映射动词（返回 None）占位写 END_PLAN 且屏蔽 step_mask/ptr_mask，绝不写 PASS_BAIT！
    if mapped_root_verb is not None:
        root_plan_verb = int(mapped_root_verb)
        root_step_mask = 1.0
        root_ptr_out = root_ptr
        root_ptr_mask = 1.0 if root_ptr >= 0 else 0.0
    else:
        root_plan_verb = int(PlanVerb.END_PLAN)
        root_step_mask = 0.0
        root_ptr_out = -1
        root_ptr_mask = 0.0

    w_p1 = best_summary.if_pass_wire_verbs[0] if len(best_summary.if_pass_wire_verbs) >= 1 else None
    w_p2 = best_summary.if_pass_wire_verbs[1] if len(best_summary.if_pass_wire_verbs) >= 2 else None
    w_d = best_summary.if_disrupt_wire_verb if best_summary.mask_disrupt > 0.5 else None

    m_p1 = map_wire_verb_to_plan_verb(w_p1) if w_p1 is not None else None
    m_p2 = map_wire_verb_to_plan_verb(w_p2) if w_p2 is not None else None
    m_d = map_wire_verb_to_plan_verb(w_d) if w_d is not None else None

    pass_v1 = int(m_p1) if m_p1 is not None else int(PlanVerb.END_PLAN)
    pass_v2 = int(m_p2) if m_p2 is not None else int(PlanVerb.END_PLAN)
    disrupt_v = int(m_d) if m_d is not None else int(PlanVerb.END_PLAN)

    plan_verbs = (root_plan_verb, pass_v1, pass_v2, disrupt_v)
    # 跨帧后续指针无法逐位验证时严格屏蔽 `plan_ptr_mask[1:] = 0.0`（杜绝错位）。
    plan_ptrs = (root_ptr_out, -1, -1, -1)
    plan_step_mask = (
        root_step_mask,
        1.0 if m_p1 is not None else 0.0,
        1.0 if m_p2 is not None else 0.0,
        1.0 if m_d is not None else 0.0,
    )
    plan_ptr_mask = (root_ptr_mask, 0.0, 0.0, 0.0)
    v_branch_mask = (best_summary.mask_pass, best_summary.mask_disrupt)
    followup_wire_verbs = (w_p1, w_p2, w_d)

    # 三独立监督掩码：动作监督允许等价好招集合，唯一 ROOT 规划与分支监督严格要求 Top-1/Top-2 清晰分叉且根动词可映射！
    unique_root_mask = bool(
        action_sup_mask
        and (gate_detail.top1_vs_top2_margin >= cfg.unique_root_margin)
        and (mapped_root_verb is not None)
    )
    has_valid_branch_sup = bool(
        (v_branch_mask[0] > 0.5 or v_branch_mask[1] > 0.5)
        or any(cs.mask_pass > 0.5 or cs.mask_disrupt > 0.5 for cs in cand_summaries)
    )
    branch_sup_mask = bool(unique_root_mask and has_valid_branch_sup)
    resp_category = classify_response_change_category(
        obs_single,
        base_greedy_verb,
        teacher_best_verb,
        diverges_from_base=diverges_from_base,
    )
    q_mat_serial = tuple(tuple(round(float(x), 6) for x in row) for row in q_world_cand.tolist())

    # 构造与根全量 `K` 对齐的动作条件化监督数组（对齐 `#164` 契约，非 `C(s)` 候选严格掩码为 0）。
    cand_p_disrupt_k = np.zeros(k_root, dtype=np.float32)
    cand_v_pass_k = np.full(k_root, 0.5, dtype=np.float32)
    cand_v_disrupt_k = np.full(k_root, 0.5, dtype=np.float32)
    cand_branch_mask_k = np.zeros((k_root, 2), dtype=np.float32)
    for cs in cand_summaries:
        cand_p_disrupt_k[cs.cand_idx] = cs.p_disrupt
        cand_v_pass_k[cs.cand_idx] = cs.v_pass
        cand_v_disrupt_k[cs.cand_idx] = cs.v_disrupt
        cand_branch_mask_k[cs.cand_idx, 0] = cs.mask_pass
        cand_branch_mask_k[cs.cand_idx, 1] = cs.mask_disrupt

    specialty = classify_specialty_bucket(obs_single, root_paths, deck_name=deck_name)
    tf_frame = np.asarray(b["transition_feat"], dtype=np.float32) if "transition_feat" in b else None
    tv_frame = bool(b["trans_valid"][0]) if "trans_valid" in b and len(b["trans_valid"]) > 0 else False

    # 6. 搜索与独立裁判完全结束后，离线提取前 6 维即时 OppRead 特权标签（无特权源则严格置 mask[:6]=0.0！）。
    opp_hand_cards, opp_conc_cards, has_priv_obs, opp_read_mask_arr = _extract_offline_opp_read_labels(
        pool,
        src_slot,
        obs_single,
        priv_label_pool=priv_label_pool,
        card_struct_features=card_struct_features,
    )

    frame_fields = {f.name for f in dataclasses.fields(CoTEpisodeFrame)}
    frame_kwargs: dict[str, Any] = {
        "obs": obs_single,
        "sequences": {"symbols": b["sequences"]["symbols"].copy(), "offsets": b["sequences"]["offsets"].copy()},
        "masks": {"symbols": b["masks"]["symbols"].copy(), "offsets": b["masks"]["offsets"].copy()},
        "actor": actor,
        "turn": turn,
        "chosen_cand_idx": best_root_idx,
        "transition_feat": tf_frame.copy() if tf_frame is not None else None,
        "trans_valid": tv_frame,
        "teacher_act_probs": teacher_probs,
        "value_target": float(np.clip(best_summary.q_mean, 0.0, 1.0)),
        "abstained": abstained,
        "end_of_turn_open_resources": reserve_target,
        "opp_hand_cards": opp_hand_cards,
        "opp_concealed_cards": opp_conc_cards,
    }
    optional_frame_fields = {
        "v_pass_target": float(best_summary.v_pass) if best_summary.mask_pass > 0.5 else None,
        "v_disrupt_target": float(best_summary.v_disrupt) if best_summary.mask_disrupt > 0.5 else None,
        "explicit_plan_ptr_mask": np.asarray(plan_ptr_mask, dtype=np.float32),
        "cand_p_disrupt_targets": cand_p_disrupt_k,
        "cand_v_pass_targets": cand_v_pass_k,
        "cand_v_disrupt_targets": cand_v_disrupt_k,
        "cand_branch_masks": cand_branch_mask_k,
        "action_supervision_mask": bool(action_sup_mask),
        "unique_root_plan_mask": bool(unique_root_mask),
        "branch_supervision_mask": bool(branch_sup_mask),
        "has_privileged_opp_obs": bool(has_priv_obs),
        "opp_read_mask": opp_read_mask_arr,
    }
    for k, val in optional_frame_fields.items():
        if k in frame_fields:
            frame_kwargs[k] = val
    frame = CoTEpisodeFrame(**frame_kwargs)

    return SearchTeacherDecision(
        frame=frame,
        episode_id=episode_id,
        series_id=series_id,
        specialty_bucket=specialty,
        fork_backend=fork_backend,
        cand_indices=tuple(cand_indices),
        cand_summaries=tuple(cand_summaries),
        fusion_audit=fusion_audit,
        v_pass_target=best_summary.v_pass,
        v_disrupt_target=best_summary.v_disrupt,
        v_branch_mask=v_branch_mask,
        plan_verbs=plan_verbs,
        plan_ptrs=plan_ptrs,
        plan_step_mask=plan_step_mask,
        plan_ptr_mask=plan_ptr_mask,
        reserve_target=reserve_target,
        reserve_bucket_values=reserve_bucket_values,
        reserve_value_advantage=reserve_adv,
        abstained=abstained,
        abstention_verdict=verdict_str,
        abstention_reason_zh=reason_zh,
        search_margin=margin,
        cross_world_flip_rate=flip_rate,
        worlds_validated=worlds_validated,
        source=source,
        base_greedy_idx=base_greedy_idx,
        base_greedy_verb=base_greedy_verb,
        teacher_best_verb=teacher_best_verb,
        diverges_from_base=diverges_from_base,
        search_gain_vs_base=round(search_gain_vs_base, 6),
        referee_audit=referee_audit,
        human_target_action_idx=human_target_idx,
        human_target_verb=human_target_verb,
        human_target_desc=human_target_desc,
        teacher_recovered_target_action=teacher_recovered_target,
        search_world_hashes=search_meta.world_hashes,
        unique_search_worlds=search_meta.unique_worlds,
        public_obs_invariance_verified=search_meta.public_obs_invariance_verified,
        has_hidden_randomness=search_meta.has_hidden_randomness,
        root_wire_verb=teacher_best_verb,
        followup_wire_verbs=followup_wire_verbs,
        action_supervision_mask=action_sup_mask,
        unique_root_plan_mask=unique_root_mask,
        branch_supervision_mask=branch_sup_mask,
        top1_vs_top2_margin=gate_detail.top1_vs_top2_margin,
        rejection_flags=gate_detail.rejection_flags,
        soft_dist_search_gain_vs_base=round(soft_dist_search_gain, 6),
        response_change_category=resp_category,
        per_world_q_matrix=q_mat_serial,
        has_privileged_opp_obs=bool(has_priv_obs),
        opp_read_mask=tuple(float(x) for x in opp_read_mask_arr.tolist()),
    )


def generate_search_teacher_from_selfplay(
    model: V4Model,
    ext: Any,
    *,
    pack: Path = DEFAULT_PACK,
    decks_dir: Path = DEFAULT_DECKS,
    num_games: int = 4,
    max_frames_per_game: int = 4,
    max_steps_per_game: int = 90,
    target_total_frames: int | None = None,
    cfg: SearchTeacherConfig | None = None,
    device: torch.device | None = None,
) -> list[SearchTeacherDecision]:
    """按五专项配额从冻结底座自博弈采集关键帧并运行零策略融合 CRN 搜索教师标注"""
    t_cfg = cfg or SearchTeacherConfig()
    dev = device if device is not None else next(model.parameters()).device
    use_t28 = bool(model.config.transition_dim > 0)

    # 闭表模式使用严格无特权池以直接走原生 `pool.restricted_forks`！
    # 开表模式则预留足够克隆槽执行 `mutate_slot_worldplan + diagnostic_copy_slots`（兼顾独立裁判槽位）。
    max_cands = t_cfg.top_k_candidates + 4
    ref_cands_cap = max_cands if t_cfg.referee_evaluate_all_candidates else min(max_cands, 4)
    crn_needed = max(t_cfg.num_worlds * max_cands, t_cfg.referee_worlds * ref_cands_cap)
    pool_size = 1 if t_cfg.closed_decklist else (1 + crn_needed)
    pool = ext.Feat4EnvPool(
        str(pack),
        str(decks_dir),
        pool_size,
        known_to_viewer=not t_cfg.closed_decklist,
        enable_privileged=False,
        enable_transition=use_t28,
        **t_cfg.rules.pool_kwargs(),
    )
    # 独立 1 槽只读影子特权池：仅在公开搜索结束后通过精确快照解码前 6 维即时读牌真值（绝不参与模型或搜索！）。
    priv_label_pool = ext.Feat4EnvPool(
        str(pack),
        str(decks_dir),
        1,
        known_to_viewer=not t_cfg.closed_decklist,
        enable_privileged=True,
        enable_transition=use_t28,
        **t_cfg.rules.pool_kwargs(),
    )
    struct_features = priv_label_pool.card_struct_features()
    deck_ids = list(pool.deck_ids)
    n_decks = len(deck_ids)

    quota_caps = (
        allocate_specialty_quotas(target_total_frames, t_cfg.specialty_quotas)
        if target_total_frames is not None
        else None
    )
    bucket_counts: Counter[str] = Counter()
    decisions: list[SearchTeacherDecision] = []

    for g_idx in range(num_games):
        if target_total_frames is not None and len(decisions) >= target_total_frames:
            break
        d0 = g_idx % n_decks
        d1 = (g_idx + 1) % n_decks
        game_seed = t_cfg.seed + g_idx * 97 + 1
        pool.reset_slots([(0, d0, d1, game_seed)])
        collected_this_game = 0
        ep_id = f"sp_g{g_idx:04d}_s{game_seed}"
        ser_id = f"sp_ser_{g_idx:04d}"

        for step_i in range(max_steps_per_game):
            if collected_this_game >= max_frames_per_game:
                break
            if target_total_frames is not None and len(decisions) >= target_total_frames:
                break
            b = pool.observe_and_legal_batch([0], limit=4096)
            if b.get("errors"):
                break
            if len(b.get("forced_slots", ())) > 0:
                w = pool.step([(0, b["forced_paths"][0])])[0]
                if w is not None:
                    break
                continue
            obs_s = pool.observe_for_slots([0])
            turn = int(obs_s["global"][0, _G_TURN])
            actor = int(obs_s["frames"][0, 0])
            d_name = deck_ids[d0 if actor == 0 else d1]

            if turn >= 1 and bool(b["exhaustive"][0]) and int(b["frame_offsets"][1]) > int(b["frame_offsets"][0]):
                paths = split_paths(b["sequences"])
                bucket = classify_specialty_bucket(obs_s, paths, deck_name=d_name)
                want_sample = bucket != "general_random" or (step_i >= 8 and step_i % 6 == 0)
                if quota_caps is not None and bucket_counts[bucket] >= quota_caps.get(bucket, 0):
                    want_sample = False

                if want_sample:
                    dec = extract_search_teacher_for_slot(
                        pool,
                        ext,
                        model,
                        src_slot=0,
                        episode_id=ep_id,
                        series_id=ser_id,
                        seed=game_seed + step_i * 13,
                        cfg=t_cfg,
                        device=dev,
                        deck_name=d_name,
                        priv_label_pool=priv_label_pool,
                        card_struct_features=struct_features,
                    )
                    if dec is not None:
                        decisions.append(dec)
                        bucket_counts[dec.specialty_bucket] += 1
                        collected_this_game += 1
                        chosen_wire = split_paths(dec.frame.sequences)[dec.frame.chosen_cand_idx].tolist()
                        w = pool.step([(0, chosen_wire)])[0]
                        if w is not None:
                            break
                        continue

            [(_, tact_wire)] = pool.tactical_actions_for_slots([0], temperature=0.5, epsilon=0.05)
            w = pool.step([(0, tact_wire)])[0]
            if w is not None:
                break

    return decisions


@torch.inference_mode()
def _collect_stratified_response_stream(
    model: V4Model,
    ext: Any,
    *,
    stream_mode: str,
    pack: Path = DEFAULT_PACK,
    decks_dir: Path = DEFAULT_DECKS,
    target_frames: int = 16,
    max_games: int = 80,
    max_frames_per_game: int = 4,
    max_steps_per_game: int = 140,
    selfplay_temperature: float = 0.25,
    cfg: SearchTeacherConfig | None = None,
    device: torch.device | None = None,
) -> tuple[list[SearchTeacherDecision], dict[str, Any]]:
    """纯前置因果响应窗分层采集内部引擎（`stream_c_passive` 或 `stream_b_active`，严格零事后挑样！）"""
    if stream_mode not in ("stream_c_passive", "stream_b_active"):
        raise ValueError(f"invalid stream_mode: {stream_mode}")
    t_cfg = cfg or SearchTeacherConfig()
    dev = device if device is not None else next(model.parameters()).device
    use_t28 = bool(model.config.transition_dim > 0)

    max_cands = t_cfg.top_k_candidates + 4
    ref_cands_cap = max_cands if t_cfg.referee_evaluate_all_candidates else min(max_cands, 4)
    crn_needed = max(t_cfg.num_worlds * max_cands, t_cfg.referee_worlds * ref_cands_cap)
    pool_size = 1 if t_cfg.closed_decklist else (1 + crn_needed)

    pool = ext.Feat4EnvPool(
        str(pack),
        str(decks_dir),
        pool_size,
        known_to_viewer=not t_cfg.closed_decklist,
        enable_privileged=False,
        enable_transition=use_t28,
        **t_cfg.rules.pool_kwargs(),
    )
    priv_label_pool = ext.Feat4EnvPool(
        str(pack),
        str(decks_dir),
        1,
        known_to_viewer=not t_cfg.closed_decklist,
        enable_privileged=True,
        enable_transition=use_t28,
        **t_cfg.rules.pool_kwargs(),
    )
    struct_features = priv_label_pool.card_struct_features()
    deck_ids = list(pool.deck_ids)
    n_decks = len(deck_ids)
    rng = np.random.default_rng(t_cfg.seed + (313 if stream_mode == "stream_c_passive" else 211))

    decisions: list[SearchTeacherDecision] = []
    games_played = 0
    response_windows_scanned = 0
    causal_filter_hits = 0

    for g_idx in range(max_games):
        if len(decisions) >= target_frames:
            break
        games_played += 1
        d0 = (g_idx * 5) % n_decks
        d1 = (d0 + 1 + (g_idx % max(1, n_decks - 1))) % n_decks
        game_seed = t_cfg.seed + g_idx * 131 + (70001 if stream_mode == "stream_c_passive" else 50001)
        pool.reset_slots([(0, d0, d1, game_seed)])
        collected_this_game = 0
        ep_id = f"{stream_mode}_g{g_idx:04d}_s{game_seed}"
        ser_id = f"{stream_mode}_ser_{g_idx:04d}"

        for step_i in range(max_steps_per_game):
            if collected_this_game >= max_frames_per_game or len(decisions) >= target_frames:
                break
            b = pool.observe_and_legal_batch([0], limit=4096)
            if b.get("errors"):
                break
            if len(b.get("forced_slots", ())) > 0:
                if pool.step([(0, b["forced_paths"][0])])[0] is not None:
                    break
                continue
            if not bool(b["exhaustive"][0]) or int(b["frame_offsets"][1]) <= int(b["frame_offsets"][0]):
                [(_, tact_w)] = pool.tactical_actions_for_slots([0], temperature=0.0, epsilon=0.0)
                if pool.step([(0, tact_w)])[0] is not None:
                    break
                continue

            obs_s = b["observation"]
            turn = int(obs_s["global"][0, _G_TURN])
            actor = int(obs_s["frames"][0, 0])
            d_name = deck_ids[d0 if actor == 0 else d1]
            paths = split_paths(b["sequences"])

            # 仅基于搜索前公开观测算冻结底座先验（绝不偷看搜索或裁判结果！）。
            wb = adapt_batch(obs_s, device=dev, config=model.config)
            enc = model.encode(wb)
            extra_kw = (
                {"transition_feat": b["transition_feat"], "trans_valid": b["trans_valid"]}
                if use_t28 and "transition_feat" in b
                else {}
            )
            base_lp = model.decoder.score_log_probs(enc, b["sequences"], b["frame_offsets"], b["masks"], **extra_kw)
            base_lp_np = base_lp.float().cpu().numpy()
            base_greedy_idx = int(np.argmax(base_lp_np))
            base_greedy_verb = _wire_first_verb(paths[base_greedy_idx].tolist())

            g_row = obs_s["global"][0]
            in_resp_window = (
                int(g_row[_G_WINDOW_TYPE]) in (1, 2, 3)
                or int(g_row[_G_IS_CHAIN_WINDOW]) > 0
                or int(g_row[_G_CHAIN_LEN]) > 0
                or int(g_row[_G_SHOWDOWN_SITE]) >= 0
            )
            first_verbs = {_wire_first_verb(p.tolist()) for p in paths}
            has_active_cand = bool(first_verbs & _ACTIVE_RESP_VERBS)
            has_passive_cand = bool(first_verbs & _PASSIVE_RESP_VERBS)

            causal_hit = False
            if turn >= 1 and len(paths) >= 2 and in_resp_window and has_active_cand and has_passive_cand:
                response_windows_scanned += 1
                if stream_mode == "stream_c_passive" and base_greedy_verb in _PASSIVE_RESP_VERBS:
                    causal_hit = True
                elif stream_mode == "stream_b_active" and base_greedy_verb in _ACTIVE_RESP_VERBS:
                    causal_hit = True

            if causal_hit:
                causal_filter_hits += 1
                dec = extract_search_teacher_for_slot(
                    pool,
                    ext,
                    model,
                    src_slot=0,
                    episode_id=ep_id,
                    series_id=ser_id,
                    seed=game_seed + step_i * 17,
                    cfg=t_cfg,
                    device=dev,
                    deck_name=d_name,
                    priv_label_pool=priv_label_pool,
                    card_struct_features=struct_features,
                    source=stream_mode,
                )
                if dec is not None:
                    # 严格无条件保留全部已搜索帧（含纠错、保护性确认与弃权帧）！
                    decisions.append(dec)
                    collected_this_game += 1
                    chosen_wire = paths[dec.frame.chosen_cand_idx].tolist()
                    if pool.step([(0, chosen_wire)])[0] is not None:
                        break
                    continue

            # 用冻结底座轻低温推进对局（覆盖更多真实链与交锋响应窗口）。
            if selfplay_temperature > 1e-4 and len(paths) > 1:
                scaled = (base_lp_np - float(np.max(base_lp_np))) / float(selfplay_temperature)
                probs = np.exp(np.clip(scaled, -60.0, 0.0))
                probs /= max(1e-12, float(probs.sum()))
                step_pick = int(rng.choice(len(paths), p=probs))
            else:
                step_pick = base_greedy_idx
            if pool.step([(0, paths[step_pick].tolist())])[0] is not None:
                break

    n_out = len(decisions)
    abstained_n = sum(1 for d in decisions if d.abstained or not d.action_supervision_mask)
    if stream_mode == "stream_c_passive":
        active_corr = sum(
            1
            for d in decisions
            if d.action_supervision_mask
            and not d.abstained
            and d.diverges_from_base
            and d.response_change_category == "active_counter"
        )
        protective_pass = sum(
            1 for d in decisions if d.action_supervision_mask and not d.abstained and not d.diverges_from_base
        )
        other_div = n_out - abstained_n - active_corr - protective_pass
        breakdown = {
            "active_counter_corrections": active_corr,
            "active_counter_correction_rate": round(active_corr / n_out, 4) if n_out else 0.0,
            "protective_pass_confirmations": protective_pass,
            "protective_pass_confirmation_rate": round(protective_pass / n_out, 4) if n_out else 0.0,
            "other_diverged_supervised": other_div,
            "abstained_frames": abstained_n,
            "abstained_rate": round(abstained_n / n_out, 4) if n_out else 0.0,
        }
    else:
        rest_corr = sum(
            1
            for d in decisions
            if d.action_supervision_mask
            and not d.abstained
            and d.diverges_from_base
            and d.response_change_category == "restraint_pass"
        )
        timing_corr = sum(
            1
            for d in decisions
            if d.action_supervision_mask
            and not d.abstained
            and d.diverges_from_base
            and d.response_change_category == "counter_target_or_timing"
        )
        protective_commit = sum(
            1 for d in decisions if d.action_supervision_mask and not d.abstained and not d.diverges_from_base
        )
        other_div = n_out - abstained_n - rest_corr - timing_corr - protective_commit
        breakdown = {
            "restraint_pass_corrections": rest_corr,
            "restraint_pass_correction_rate": round(rest_corr / n_out, 4) if n_out else 0.0,
            "counter_target_or_timing_corrections": timing_corr,
            "protective_active_commit_confirmations": protective_commit,
            "protective_active_commit_rate": round(protective_commit / n_out, 4) if n_out else 0.0,
            "other_diverged_supervised": other_div,
            "abstained_frames": abstained_n,
            "abstained_rate": round(abstained_n / n_out, 4) if n_out else 0.0,
        }

    meta = {
        "stream_mode": stream_mode,
        "zero_post_search_cherry_picking": True,
        "games_played": games_played,
        "response_windows_scanned": response_windows_scanned,
        "causal_filter_hits": causal_filter_hits,
        "frames_collected": n_out,
        "target_frames": int(target_frames),
        **breakdown,
    }
    return decisions, meta


def generate_stream_c_passive_response_search_teacher(
    model: V4Model,
    ext: Any,
    *,
    pack: Path = DEFAULT_PACK,
    decks_dir: Path = DEFAULT_DECKS,
    target_frames: int = 16,
    max_games: int = 80,
    max_frames_per_game: int = 4,
    max_steps_per_game: int = 140,
    selfplay_temperature: float = 0.25,
    cfg: SearchTeacherConfig | None = None,
    device: torch.device | None = None,
) -> tuple[list[SearchTeacherDecision], dict[str, Any]]:
    """对称 Stream C（纯前置被动响应窗分层）：专攻 `active_counter` 纠错 + 正确让过保护样本，严禁事后挑样"""
    return _collect_stratified_response_stream(
        model,
        ext,
        stream_mode="stream_c_passive",
        pack=pack,
        decks_dir=decks_dir,
        target_frames=target_frames,
        max_games=max_games,
        max_frames_per_game=max_frames_per_game,
        max_steps_per_game=max_steps_per_game,
        selfplay_temperature=selfplay_temperature,
        cfg=cfg,
        device=device,
    )


def generate_stream_b_active_commit_search_teacher(
    model: V4Model,
    ext: Any,
    *,
    pack: Path = DEFAULT_PACK,
    decks_dir: Path = DEFAULT_DECKS,
    target_frames: int = 16,
    max_games: int = 80,
    max_frames_per_game: int = 4,
    max_steps_per_game: int = 140,
    selfplay_temperature: float = 0.25,
    cfg: SearchTeacherConfig | None = None,
    device: torch.device | None = None,
) -> tuple[list[SearchTeacherDecision], dict[str, Any]]:
    """对称 Stream B（纯前置主动提交响应窗分层）：专攻 `restraint_pass` 纠错 + 正确主动提交保护样本，严禁事后挑样"""
    return _collect_stratified_response_stream(
        model,
        ext,
        stream_mode="stream_b_active",
        pack=pack,
        decks_dir=decks_dir,
        target_frames=target_frames,
        max_games=max_games,
        max_frames_per_game=max_frames_per_game,
        max_steps_per_game=max_steps_per_game,
        selfplay_temperature=selfplay_temperature,
        cfg=cfg,
        device=device,
    )


def resolve_human_replay_path(
    rec: Any,
    *,
    jsonl_path: Path,
    replays_dir: Path | None = None,
) -> tuple[Path | None, list[str]]:
    """跨平台解析人类残局回放文件路径（兼容 Windows 路径在 Linux 云端回退查找）

    查找顺序严格按优先级执行：
    1. 原 `extra["arenabar_replay_path"]` 若本地存在则直接使用；
    2. 取 `extra["arenabar_replay_file"]`（或从原路径切出文件名，缺省 `{game_id}.kernel_replay.json`），
       依次在 `replays_dir`、`jsonl_path.parent`、`jsonl_path.parent / "human_replays"`、
       `$TCG_DATA_DIR/replays/riftbound/human_bc_v1/raw/games`、
       `$TCG_DATA_DIR/replays/riftbound/arenabar_phaseC_wave6/full-allow-banned/games` 中查找。

    Returns:
        `(resolved_path_or_None, searched_candidate_paths)`。
    """
    extra = getattr(rec, "extra", {}) or {}
    raw_path = str(extra.get("arenabar_replay_path") or "").strip()
    searched: list[str] = []
    if raw_path:
        searched.append(raw_path)
        p_raw = Path(raw_path)
        if p_raw.is_file():
            return p_raw, searched

    filename = str(extra.get("arenabar_replay_file") or "").strip()
    if not filename and raw_path:
        parts = [seg for seg in raw_path.replace("\\", "/").split("/") if seg]
        if parts:
            filename = parts[-1]
    if not filename:
        filename = f"{rec.game_id}.kernel_replay.json"

    candidate_dirs: list[Path] = []
    if replays_dir is not None:
        candidate_dirs.append(Path(replays_dir))
    candidate_dirs.append(Path(jsonl_path).parent)
    candidate_dirs.append(Path(jsonl_path).parent / "human_replays")

    tcg_data_env = os.environ.get("TCG_DATA_DIR", "").strip()
    if tcg_data_env:
        data_root = Path(tcg_data_env)
        candidate_dirs.append(data_root / "replays" / "riftbound" / "human_bc_v1" / "raw" / "games")
        candidate_dirs.append(
            data_root / "replays" / "riftbound" / "arenabar_phaseC_wave6" / "full-allow-banned" / "games"
        )

    seen_dirs: set[str] = set()
    for cand_dir in candidate_dirs:
        key = str(cand_dir)
        if key in seen_dirs:
            continue
        seen_dirs.add(key)
        cand_path = cand_dir / filename
        searched.append(str(cand_path))
        if cand_path.is_file():
            return cand_path, searched

    return None, searched


def generate_search_teacher_from_endgame_jsonl(
    model: V4Model,
    ext: Any,
    jsonl_paths: Sequence[Path],
    *,
    pack: Path = DEFAULT_PACK,
    decks_dir: Path = DEFAULT_DECKS,
    replays_dir: Path | None = None,
    max_slots: int = 512,
    expected_count: int | None = None,
    strict_all_loaded: bool = True,
    cfg: SearchTeacherConfig | None = None,
    device: torch.device | None = None,
) -> list[SearchTeacherDecision]:
    """从已确权的人类响应克制残局 `.jsonl`（如 `#121`）重放并运行零策略融合 CRN 教师标注

    - 人类回放/自定义构筑槽使用 `enable_privileged=True` 启用原生 `mutate_slot_worldplan` 真实多世界重采样
      （模型与搜索决策仍严格仅消费 `observe_for_slots` / `observe_and_legal_batch` 公开观测）；
    - 支持跨平台回放路径解析（`replays_dir` / `jsonl_path.parent` / `human_replays` / `$TCG_DATA_DIR`）；
    - 默认 `strict_all_loaded=True`：任一残局缺文件、加载失败、未命中 `decision_idx` 或 `expected_count` 不符
      均立刻抛出 `RuntimeError` 中止，杜绝静默漏题！
    """
    t_cfg = cfg or SearchTeacherConfig()
    dev = device if device is not None else next(model.parameters()).device
    use_t28 = bool(model.config.transition_dim > 0)
    max_cands = t_cfg.top_k_candidates + 4
    ref_cands_cap = max_cands if t_cfg.referee_evaluate_all_candidates else min(max_cands, 4)
    extra_crn_slots = max(t_cfg.num_worlds * max_cands, t_cfg.referee_worlds * ref_cands_cap)
    pool_cap = max(8, int(max_slots)) + extra_crn_slots
    pool = ext.Feat4EnvPool(
        str(pack),
        str(decks_dir),
        pool_cap,
        known_to_viewer=True,
        enable_privileged=True,
        enable_transition=use_t28,
        allow_banned=True,
        **t_cfg.rules.pool_kwargs(),
    )
    deck_to_idx = {did: i for i, did in enumerate(pool.deck_ids)}
    struct_features = pool.card_struct_features()
    decisions: list[SearchTeacherDecision] = []
    total_records = 0

    for jpath in jsonl_paths:
        jpath_obj = Path(jpath)
        for rec in load_jsonl(jpath_obj):
            total_records += 1
            sid: int | None = None
            fail_reason = ""
            if rec.action_prefix and rec.deck0 in deck_to_idx and rec.deck1 in deck_to_idx:
                pool.reset_slots(
                    [(0, deck_to_idx[rec.deck0], deck_to_idx[rec.deck1], int(rec.seed))],
                    first_seat=rec.first_seat,
                )
                ended = False
                for wire in rec.action_prefix:
                    if pool.step([(0, wire)])[0] is not None:
                        ended = True
                        break
                if not ended:
                    sid = 0
                else:
                    fail_reason = f"action_prefix ended early for {rec.game_id}"
            else:
                dec_idx = rec.extra.get("decision_idx")
                resolved_path, searched = resolve_human_replay_path(
                    rec,
                    jsonl_path=jpath_obj,
                    replays_dir=replays_dir,
                )
                if resolved_path is None:
                    fail_reason = f"replay file not found for {rec.game_id}; searched={searched}"
                elif dec_idx is None:
                    fail_reason = f"missing extra.decision_idx for {rec.game_id}"
                else:
                    try:
                        rows = pool.load_human_replay_game(
                            str(resolved_path),
                            seed=int(rec.seed),
                            max_slots=int(max_slots),
                        )
                    except Exception as load_exc:
                        if strict_all_loaded:
                            raise RuntimeError(
                                f"load_human_replay_game failed for {rec.game_id} ({resolved_path}): {load_exc}"
                            ) from load_exc
                        continue
                    hit = next((r for r in rows if int(r["decision_idx"]) == int(dec_idx)), None)
                    if hit is not None:
                        sid = int(hit["slot_id"])
                    else:
                        fail_reason = (
                            f"decision_idx={dec_idx} not found in {resolved_path} (loaded {len(rows)} decisions)"
                        )

            if sid is None:
                if strict_all_loaded:
                    raise RuntimeError(f"strict_all_loaded failed for endgame {rec.game_id}: {fail_reason}")
                continue

            dec = extract_search_teacher_for_slot(
                pool,
                ext,
                model,
                src_slot=sid,
                episode_id=rec.game_id,
                series_id=rec.series_id,
                seed=int(rec.seed) + int(rec.step),
                cfg=replace(t_cfg, closed_decklist=False),
                device=dev,
                deck_name=rec.deck0 if rec.actor == 0 else rec.deck1,
                card_struct_features=struct_features,
                source="human_endgame",
                human_target_action_path=rec.best_action_path,
                human_target_desc=rec.best_action_desc,
            )
            if dec is None:
                if strict_all_loaded:
                    raise RuntimeError(f"extract_search_teacher_for_slot returned None for {rec.game_id} (slot={sid})")
                continue
            decisions.append(dec)

    if strict_all_loaded and total_records > 0 and len(decisions) != total_records:
        raise RuntimeError(
            f"strict_all_loaded count mismatch: loaded {len(decisions)} decisions out of {total_records} records"
        )
    if expected_count is not None and len(decisions) != int(expected_count):
        raise RuntimeError(
            f"expected_count mismatch: got {len(decisions)} human endgame decisions, expected {int(expected_count)}"
        )

    return decisions


def _count_decisions_false_pass_labels(decisions: Sequence[SearchTeacherDecision]) -> int:
    """用 `cot_v8.count_false_pass_plan_labels` 统一核验全部 4 个规划槽的 `PASS_BAIT` 误标数"""
    if not decisions:
        return 0
    wire_rows: list[list[int | None]] = []
    plan_rows: list[list[int]] = []
    mask_rows: list[list[float]] = []
    for d in decisions:
        root_wv = d.root_wire_verb if d.root_wire_verb is not None else d.teacher_best_verb
        f_wvs = tuple(d.followup_wire_verbs) if len(d.followup_wire_verbs) == 3 else (None, None, None)
        wire_rows.append([root_wv, f_wvs[0], f_wvs[1], f_wvs[2]])
        plan_rows.append([int(x) for x in d.plan_verbs])
        mask_rows.append([float(x) for x in d.plan_step_mask])
    return count_false_pass_plan_labels(wire_rows, plan_rows, mask_rows)


def _episode_cluster_bootstrap_ci95_pp(
    episode_values_pp: Mapping[str, Sequence[float]],
    *,
    num_samples: int = 1000,
    seed: int = 20261225,
) -> list[float]:
    """按 `episode_id` 聚类比值 Bootstrap 计算全帧均值 95% CI（百分点，保留负值）"""
    if not episode_values_pp:
        return [0.0, 0.0]
    ep_keys = sorted(episode_values_pp.keys())
    sums = np.asarray([float(np.sum(episode_values_pp[k])) for k in ep_keys], dtype=np.float64)
    counts = np.asarray([len(episode_values_pp[k]) for k in ep_keys], dtype=np.float64)
    total_n = float(counts.sum())
    if total_n <= 0.0:
        return [0.0, 0.0]
    if len(ep_keys) == 1:
        val = round(float(sums[0] / total_n), 4)
        return [val, val]
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(ep_keys), size=(max(200, int(num_samples)), len(ep_keys)))
    denom = np.maximum(1.0, counts[idx].sum(axis=1))
    means = sums[idx].sum(axis=1) / denom
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def ablate_first_k_worlds_vs_full(
    decisions: Sequence[SearchTeacherDecision],
    *,
    k: int = 8,
    cfg: SearchTeacherConfig | None = None,
    bootstrap_samples: int = 1000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """在已采集 `W_search >= k` 逐世界 Q 矩阵上执行 `前 k 世界 vs 全量世界` 无泄露配对消融

    - **严格零裁判反哺**：仅用 `per_world_q_matrix[:k, :]` 与 `per_world_q_matrix[:, :]` 独立运行选招、
      好招支持集软分布与统计门禁，绝不读取独立裁判结果参与选招或调参；
    - **统一独立裁判评估**：对每帧按「通过动作监督门禁才采用教师动作，否则回退冻结底座（`delta = 0.0`）」
      在已算好的独立 `W_referee` 结果上计分，并按 `episode_id` 聚类计算全帧净收益与 95% Bootstrap CI。
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    t_cfg = cfg or SearchTeacherConfig()
    eligible = [d for d in decisions if len(d.per_world_q_matrix) >= int(k) and d.base_greedy_idx is not None]
    if not eligible:
        return {
            "k": int(k),
            "eligible_frames": 0,
            "eligible_episodes": 0,
            "first_k": {},
            "full": {},
            "paired_full_minus_first_k": {},
        }

    def _eval_horizon(use_first_k: bool) -> tuple[dict[str, Any], dict[str, list[float]], list[int]]:
        ep_fallback_pp: dict[str, list[float]] = {}
        ep_soft_fallback_pp: dict[str, list[float]] = {}
        div_sup_deltas_pp: list[float] = []
        picks: list[int] = []
        diverged_cnt = 0
        act_sup_cnt = 0
        unique_root_cnt = 0
        unscored_alt = 0
        imp_cnt = 0
        deg_cnt = 0
        tie_cnt = 0

        for d in eligible:
            q_full = np.asarray(d.per_world_q_matrix, dtype=np.float64)
            q_slice = q_full[: int(k), :] if use_first_k else q_full
            cands = list(d.cand_indices)
            base_idx = int(d.base_greedy_idx) if d.base_greedy_idx is not None else cands[0]
            k_root = max(max(cands) + 1, int(len(d.frame.sequences["offsets"]) - 1))

            probs, best_idx, _f_audit = compute_info_set_policy_and_fusion_audit(
                q_slice,
                cands,
                k_root,
                temperature=t_cfg.policy_temperature,
                base_action_idx=base_idx,
                good_set_tol=t_cfg.good_set_tol,
            )
            best_local = cands.index(best_idx)
            base_local = cands.index(base_idx)
            means = q_slice.mean(axis=0)
            diverges = best_idx != base_idx
            soft_wp = sum(float(probs[c]) * float(means[i]) for i, c in enumerate(cands))
            soft_gain = float(soft_wp - float(means[base_local]))

            g_det = evaluate_search_gate_detailed(
                q_slice,
                means,
                best_local,
                worlds_validated=int(q_slice.shape[0]),
                timed_out=False,
                cfg=t_cfg,
                base_local_idx=base_local,
                soft_dist_search_gain_vs_base=soft_gain,
            )
            picks.append(best_idx)
            if diverges:
                diverged_cnt += 1
            if g_det.action_supervision_mask:
                act_sup_cnt += 1
            if g_det.action_supervision_mask and g_det.top1_vs_top2_margin >= t_cfg.unique_root_margin:
                unique_root_cnt += 1

            # 全帧回退底座口径：未通过动作门禁或未改招一律回退底座（delta = 0.0）。
            ref_delta = 0.0
            soft_ref_delta = 0.0
            scored = True
            if g_det.action_supervision_mask and diverges:
                ref_a = d.referee_audit
                if ref_a is not None and best_idx in ref_a.referee_cand_wp and base_idx in ref_a.referee_cand_wp:
                    ref_delta = float(ref_a.referee_cand_wp[best_idx]) - float(ref_a.referee_cand_wp[base_idx])
                    pos_ids = [int(i) for i in np.flatnonzero(probs > 1e-9).tolist()]
                    if pos_ids and all(pid in ref_a.referee_cand_wp for pid in pos_ids):
                        s_wp = sum(float(probs[pid]) * float(ref_a.referee_cand_wp[pid]) for pid in pos_ids)
                        soft_ref_delta = float(s_wp - float(ref_a.referee_cand_wp[base_idx]))
                    else:
                        soft_ref_delta = ref_delta
                elif (
                    ref_a is not None
                    and int(ref_a.teacher_action_idx) == best_idx
                    and int(ref_a.base_action_idx) == base_idx
                ):
                    ref_delta = float(ref_a.referee_delta_signed)
                    soft_ref_delta = (
                        float(ref_a.soft_dist_referee_gain_vs_base)
                        if ref_a.soft_dist_referee_gain_vs_base is not None
                        else ref_delta
                    )
                else:
                    unscored_alt += 1
                    scored = False

                if scored:
                    div_sup_deltas_pp.append(ref_delta * 100.0)
                    if ref_delta > t_cfg.referee_tie_tol:
                        imp_cnt += 1
                    elif ref_delta < -t_cfg.referee_tie_tol:
                        deg_cnt += 1
                    else:
                        tie_cnt += 1

            if scored:
                ep_fallback_pp.setdefault(d.episode_id, []).append(ref_delta * 100.0)
                ep_soft_fallback_pp.setdefault(d.episode_id, []).append(soft_ref_delta * 100.0)

        flat_fb = [v for vals in ep_fallback_pp.values() for v in vals]
        flat_soft_fb = [v for vals in ep_soft_fallback_pp.values() for v in vals]
        n_scored_div = len(div_sup_deltas_pp)
        summary = {
            "num_worlds_used": int(k) if use_first_k else int(np.mean([len(d.per_world_q_matrix) for d in eligible])),
            "num_frames": len(eligible),
            "scored_frames": len(flat_fb),
            "num_episodes": len(ep_fallback_pp),
            "diverged_frames": diverged_cnt,
            "action_supervised_frames": act_sup_cnt,
            "unique_root_plan_frames": unique_root_cnt,
            "diverged_and_supervised_frames": n_scored_div,
            "unscored_alternate_picks": unscored_alt,
            "referee_improved_rate": round(imp_cnt / n_scored_div, 6) if n_scored_div else 0.0,
            "referee_degraded_rate": round(deg_cnt / n_scored_div, 6) if n_scored_div else 0.0,
            "referee_tie_rate": round(tie_cnt / n_scored_div, 6) if n_scored_div else 0.0,
            "diverged_supervised_referee_net_gain_pp": round(float(np.mean(div_sup_deltas_pp)), 4)
            if div_sup_deltas_pp
            else 0.0,
            "full_frame_fallback_referee_net_gain_pp": round(float(np.mean(flat_fb)), 4) if flat_fb else 0.0,
            "episode_cluster_ci95_pp": _episode_cluster_bootstrap_ci95_pp(
                ep_fallback_pp,
                num_samples=bootstrap_samples,
                seed=seed + (0 if use_first_k else 19),
            ),
            "full_frame_soft_fallback_referee_net_gain_pp": round(float(np.mean(flat_soft_fb)), 4)
            if flat_soft_fb
            else 0.0,
        }
        return summary, ep_fallback_pp, picks

    res_k, ep_k, picks_k = _eval_horizon(use_first_k=True)
    res_full, ep_full, picks_full = _eval_horizon(use_first_k=False)

    # 按共享 episode_id 构造配对差值聚类 CI95（full - first_k）。
    paired_ep_diff: dict[str, list[float]] = {}
    for ep_id in sorted(set(ep_k.keys()) & set(ep_full.keys())):
        vk = ep_k[ep_id]
        vf = ep_full[ep_id]
        m = min(len(vk), len(vf))
        if m > 0:
            paired_ep_diff[ep_id] = [vf[i] - vk[i] for i in range(m)]
    flat_diff = [v for vals in paired_ep_diff.values() for v in vals]
    agree_rate = float(np.mean([a == b for a, b in zip(picks_k, picks_full, strict=True)])) if picks_k else 0.0

    return {
        "k": int(k),
        "eligible_frames": len(eligible),
        "eligible_episodes": len({d.episode_id for d in eligible}),
        "zero_referee_feedback_verified": True,
        "first_k": res_k,
        "full": res_full,
        "paired_full_minus_first_k": {
            "delta_net_gain_pp": round(float(np.mean(flat_diff)), 4) if flat_diff else 0.0,
            "episode_cluster_ci95_pp": _episode_cluster_bootstrap_ci95_pp(
                paired_ep_diff,
                num_samples=bootstrap_samples,
                seed=seed + 41,
            ),
            "delta_action_supervised_frames": int(
                res_full["action_supervised_frames"] - res_k["action_supervised_frames"]
            ),
            "selection_agreement_rate": round(agree_rate, 6),
        },
    }


def sweep_gate_coverage_offline(
    records: Sequence[SearchTeacherDecision | Mapping[str, Any]],
    *,
    scores: Sequence[float] | None = None,
    coverages: Sequence[float] = DEFAULT_GATE_COVERAGE_GRID,
    high_gain_threshold_pp: float = 2.0,
    tie_tol_pp: float = 1e-4,
    bootstrap_samples: int = 1000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """离线门控覆盖率扫档工具（严禁拍脑袋硬切门控，按数据量化召回/误翻/收益/算力权衡）

    在目标覆盖率网格（默认 `[0.10, 0.20, 0.30, 0.50, 0.80, 1.00]`）下，仅对门控分数 Top-`c` 的帧启用
    候选动作（其余帧零开销回退底座 `delta = 0.0`），逐档核算高收益纠错召回率、有害改招率、
    独立裁判带符号全帧净收益（含按 `episode_id` 聚类 95% CI）与理论门控计算占比。

    Args:
        records: `SearchTeacherDecision` 列表或已评分帧字典列表（键含 `score`, `referee_delta_pp`,
            `changed`, 可选 `episode_id`）。
        scores: 可选与 `records` 等长的门控优先级分数序列（如 `CriticalFrameGate.public_risk_score`
            或策略熵；传入 `SearchTeacherDecision` 且未指定 `scores` 时缺省取 `abs(search_margin)`）。
        coverages: 待扫描的目标门控覆盖率网格，元素须位于 `(0, 1]`。
        high_gain_threshold_pp: 判定“高收益纠错帧”的独立裁判最小净收益门槛（百分点，默认 `2.0 pp`）。
        tie_tol_pp: 判定改善/有害/打平的百分点容差（默认 `1e-4 pp`）。
        bootstrap_samples: 聚类 Bootstrap 抽样次数。
        seed: 确定性随机种子。

    Returns:
        包含逐档扫档表 `sweep_rows`、全量基准统计及数据驱动最优点 `best_net_gain_coverage` 的审计字典。
    """
    n = len(records)
    if scores is not None and len(scores) != n:
        raise ValueError(f"scores length {len(scores)} != records length {n}")
    if n == 0:
        return {
            "num_frames": 0,
            "num_episodes": 0,
            "high_gain_threshold_pp": float(high_gain_threshold_pp),
            "sweep_rows": [],
            "best_net_gain_coverage": None,
        }

    norm_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        if isinstance(rec, SearchTeacherDecision):
            changed = bool(rec.action_supervision_mask and not rec.abstained and rec.diverges_from_base)
            if changed and rec.referee_audit is not None:
                delta_pp = float(rec.referee_audit.referee_delta_signed) * 100.0
            else:
                delta_pp = 0.0
            sc = float(scores[i]) if scores is not None else float(abs(rec.search_margin))
            ep_id = str(rec.episode_id)
        else:
            changed = bool(rec.get("changed", True))
            if "referee_delta_pp" in rec:
                delta_pp = float(rec["referee_delta_pp"]) if changed else 0.0
            elif "referee_delta_signed" in rec:
                delta_pp = float(rec["referee_delta_signed"]) * 100.0 if changed else 0.0
            else:
                delta_pp = 0.0
            sc = float(scores[i]) if scores is not None else float(rec.get("score", 0.0))
            ep_id = str(rec.get("episode_id", f"row_{i}"))
        norm_rows.append({"idx": i, "episode_id": ep_id, "score": sc, "changed": changed, "delta_pp": delta_pp})

    # 按门控优先级分数降序（确定性打破平局）。
    ranked = sorted(norm_rows, key=lambda r: (-r["score"], r["idx"]))
    total_high_gain = sum(1 for r in norm_rows if r["changed"] and r["delta_pp"] >= float(high_gain_threshold_pp))
    total_positive = sum(1 for r in norm_rows if r["changed"] and r["delta_pp"] > float(tie_tol_pp))
    total_harmful = sum(1 for r in norm_rows if r["changed"] and r["delta_pp"] < -float(tie_tol_pp))
    full_net_gain_pp = float(np.mean([r["delta_pp"] for r in norm_rows]))

    sweep_rows: list[dict[str, Any]] = []
    for c_idx, cov in enumerate(coverages):
        cov_f = float(cov)
        if not 0.0 < cov_f <= 1.0:
            raise ValueError(f"coverage must lie in (0, 1], got {cov_f}")
        k_gate = n if cov_f >= 1.0 - 1e-12 else max(1, min(n, int(round(cov_f * n))))
        gated_set = {r["idx"] for r in ranked[:k_gate]}
        threshold = float(ranked[k_gate - 1]["score"])

        ep_deltas: dict[str, list[float]] = {}
        gated_changed_deltas: list[float] = []
        gated_high_gain = 0
        gated_positive = 0
        gated_harmful = 0

        for r in norm_rows:
            if r["idx"] in gated_set:
                eff_d = r["delta_pp"]
                if r["changed"]:
                    gated_changed_deltas.append(eff_d)
                    if eff_d >= float(high_gain_threshold_pp):
                        gated_high_gain += 1
                    if eff_d > float(tie_tol_pp):
                        gated_positive += 1
                    elif eff_d < -float(tie_tol_pp):
                        gated_harmful += 1
            else:
                eff_d = 0.0
            ep_deltas.setdefault(r["episode_id"], []).append(eff_d)

        all_eff = [v for vals in ep_deltas.values() for v in vals]
        mean_all_pp = float(np.mean(all_eff))
        n_g_chg = len(gated_changed_deltas)
        actual_cov = k_gate / n
        retention = round(mean_all_pp / full_net_gain_pp, 4) if full_net_gain_pp > 1e-9 else None

        sweep_rows.append(
            {
                "target_coverage": round(cov_f, 4),
                "actual_coverage_rate": round(actual_cov, 6),
                "theoretical_compute_fraction": round(actual_cov, 6),
                "gated_frames": k_gate,
                "score_threshold": round(threshold, 6),
                "gated_changed_frames": n_g_chg,
                "high_gain_correction_hits": gated_high_gain,
                "high_gain_correction_recall": round(gated_high_gain / total_high_gain, 6)
                if total_high_gain > 0
                else 0.0,
                "positive_correction_recall": round(gated_positive / total_positive, 6) if total_positive > 0 else 0.0,
                "harmful_change_count": gated_harmful,
                "harmful_change_rate_among_gated_changes": round(gated_harmful / n_g_chg, 6) if n_g_chg > 0 else 0.0,
                "harmful_change_rate_all_frames": round(gated_harmful / n, 6),
                "referee_net_gain_pp_all_frames": round(mean_all_pp, 4),
                "episode_cluster_ci95_pp": _episode_cluster_bootstrap_ci95_pp(
                    ep_deltas,
                    num_samples=bootstrap_samples,
                    seed=seed + c_idx * 13,
                ),
                "referee_net_gain_pp_gated_changes": round(float(np.mean(gated_changed_deltas)), 4)
                if n_g_chg > 0
                else 0.0,
                "net_gain_retention_vs_full": retention,
            }
        )

    best_row = max(sweep_rows, key=lambda r: (r["referee_net_gain_pp_all_frames"], -r["actual_coverage_rate"]))
    return {
        "num_frames": n,
        "num_episodes": len({r["episode_id"] for r in norm_rows}),
        "high_gain_threshold_pp": float(high_gain_threshold_pp),
        "total_high_gain_frames": total_high_gain,
        "total_positive_frames": total_positive,
        "total_harmful_frames": total_harmful,
        "full_coverage_net_gain_pp": round(full_net_gain_pp, 4),
        "best_net_gain_coverage": best_row["target_coverage"],
        "sweep_rows": sweep_rows,
    }


def _summarize_opp_read_label_audit(decisions: Sequence[SearchTeacherDecision]) -> dict[str, Any]:
    """按 `cot_dataset.derive_episode_frame_labels` 同源口径统计 10 维 OppRead 正例数与有效掩码覆盖率"""
    by_ep: dict[str, tuple[str, list[SearchTeacherDecision]]] = {}
    for d in decisions:
        by_ep.setdefault(d.episode_id, (d.series_id, []))[1].append(d)

    threat_rows: list[np.ndarray] = []
    mask_rows: list[np.ndarray] = []
    priv_cnt = 0
    unpriv_cnt = 0
    for ep_id, (ser_id, d_list) in sorted(by_ep.items()):
        all_2d = all(
            isinstance(x.frame.sequences.get("symbols"), np.ndarray) and x.frame.sequences["symbols"].ndim == 2
            for x in d_list
        )
        if all_2d:
            ep = CoTEpisode(episode_id=ep_id, series_id=ser_id, frames=[x.frame for x in d_list], winner=None)
            derived = derive_episode_frame_labels(ep, supervise_followup_ptrs=False)
            ep_threats = [np.asarray(lbl.opp_threats, dtype=np.float32).reshape(NUM_OPP_THREAT_DIMS) for lbl in derived]
        else:
            ep_threats = [
                (
                    np.asarray(x.frame.explicit_opp_threats, dtype=np.float32).reshape(NUM_OPP_THREAT_DIMS)
                    if x.frame.explicit_opp_threats is not None
                    else np.zeros(NUM_OPP_THREAT_DIMS, dtype=np.float32)
                )
                for x in d_list
            ]
        for d_obj, y_vec in zip(d_list, ep_threats, strict=True):
            threat_rows.append(y_vec)
            if d_obj.has_privileged_opp_obs:
                priv_cnt += 1
            else:
                unpriv_cnt += 1
            m_arr = np.asarray(d_obj.opp_read_mask, dtype=np.float32)
            if m_arr.shape != (NUM_OPP_THREAT_DIMS,):
                m_arr = np.asarray(
                    _PRIVILEGED_OPP_READ_MASK if d_obj.has_privileged_opp_obs else _UNPRIVILEGED_OPP_READ_MASK,
                    dtype=np.float32,
                )
            mask_rows.append(m_arr)

    y_mat = np.stack(threat_rows, axis=0)
    m_mat = np.stack(mask_rows, axis=0)
    per_dim: dict[str, dict[str, Any]] = {}
    zero_pos_instant: list[str] = []
    for dim_i, dim_name in enumerate(OPP_THREAT_NAMES):
        valid_mask = m_mat[:, dim_i] > 0.5
        valid_n = int(np.count_nonzero(valid_mask))
        pos_n = int(np.count_nonzero(valid_mask & (y_mat[:, dim_i] > 0.5)))
        per_dim[dim_name] = {
            "valid_frames": valid_n,
            "pos_count": pos_n,
            "pos_rate": round(pos_n / valid_n, 6) if valid_n > 0 else None,
        }
        if dim_i < 6 and pos_n == 0:
            zero_pos_instant.append(dim_name)

    return {
        "privileged_obs_frames": priv_cnt,
        "unprivileged_masked_frames": unpriv_cnt,
        "any_instant_positive": any(per_dim[OPP_THREAT_NAMES[i]]["pos_count"] > 0 for i in range(6)),
        "zero_positive_instant_dims": zero_pos_instant,
        "has_zero_positive_instant_dims": bool(zero_pos_instant),
        "per_dim": per_dim,
    }


def build_teacher_audit_report(
    decisions: Sequence[SearchTeacherDecision],
    *,
    target_quotas: Mapping[str, float] | None = None,
    gate_cfg: SearchTeacherConfig | None = None,
) -> dict[str, Any]:
    """生成完整可审计的 `teacher_audit_report.json`（含 `false_pass_label_count == 0` 硬断言与全量多维拆解）"""
    n = len(decisions)
    if n == 0:
        return {"schema": COT_SEARCH_TEACHER_SCHEMA, "num_decisions": 0}

    false_pass_count = _count_decisions_false_pass_labels(decisions)
    if false_pass_count != 0:
        raise AssertionError(
            f"false_pass_label_count must be 0, found {false_pass_count} slots mislabeled as PASS_BAIT!"
        )

    step_masks = np.asarray([list(d.plan_step_mask) for d in decisions], dtype=np.float64)
    ptr_masks = np.asarray([list(d.plan_ptr_mask) for d in decisions], dtype=np.float64)

    all_cands = [cs for d in decisions for cs in d.cand_summaries]
    legal_disrupt_cand_rate = float(np.mean([cs.mask_disrupt for cs in all_cands])) if all_cands else 0.0
    frame_disrupt_rate = float(np.mean([d.v_branch_mask[1] for d in decisions]))
    frame_pass_rate = float(np.mean([d.v_branch_mask[0] for d in decisions]))

    abstained_cnt = sum(1 for d in decisions if d.abstained)
    reject_reasons = Counter(d.abstention_verdict for d in decisions if d.abstained)
    backends = Counter(d.fork_backend for d in decisions)

    # 三独立监督掩码与真实双侧分支有效帧精确统计（严格区分「至少一侧有效」与「PASS & DISRUPT 同时有效」）。
    act_sup_cnt = sum(1 for d in decisions if d.action_supervision_mask and not d.abstained)
    uniq_root_cnt = sum(1 for d in decisions if d.unique_root_plan_mask)
    branch_sup_cnt = sum(1 for d in decisions if d.branch_supervision_mask)
    tied_good_cnt = sum(
        1 for d in decisions if d.action_supervision_mask and not d.abstained and not d.unique_root_plan_mask
    )
    both_br_cnt = sum(1 for d in decisions if d.v_branch_mask[0] > 0.5 and d.v_branch_mask[1] > 0.5)
    both_br_sup_cnt = sum(
        1 for d in decisions if d.branch_supervision_mask and d.v_branch_mask[0] > 0.5 and d.v_branch_mask[1] > 0.5
    )
    div_both_br_cnt = sum(
        1
        for d in decisions
        if d.action_supervision_mask
        and not d.abstained
        and d.diverges_from_base
        and d.v_branch_mask[0] > 0.5
        and d.v_branch_mask[1] > 0.5
    )
    act_ctr_both_br_cnt = sum(
        1
        for d in decisions
        if d.action_supervision_mask
        and not d.abstained
        and d.diverges_from_base
        and d.response_change_category == "active_counter"
        and d.v_branch_mask[0] > 0.5
        and d.v_branch_mask[1] > 0.5
    )
    rest_pass_both_br_cnt = sum(
        1
        for d in decisions
        if d.action_supervision_mask
        and not d.abstained
        and d.diverges_from_base
        and d.response_change_category == "restraint_pass"
        and d.v_branch_mask[0] > 0.5
        and d.v_branch_mask[1] > 0.5
    )
    opp_read_audit = _summarize_opp_read_label_audit(decisions)

    # 独立非互斥拒绝原因计数（全部帧与改招帧分列）。
    diverged_decs = [d for d in decisions if d.diverges_from_base]
    indep_reject_all = {
        key: {
            "count": sum(1 for d in decisions if bool(d.rejection_flags.get(key, False))),
            "rate": round(sum(1 for d in decisions if bool(d.rejection_flags.get(key, False))) / n, 6),
        }
        for key in REJECTION_FLAG_KEYS
    }
    n_div = len(diverged_decs)
    indep_reject_div = {
        key: {
            "count": sum(1 for d in diverged_decs if bool(d.rejection_flags.get(key, False))),
            "rate": round(sum(1 for d in diverged_decs if bool(d.rejection_flags.get(key, False))) / n_div, 6)
            if n_div
            else 0.0,
        }
        for key in REJECTION_FLAG_KEYS
    }

    # 软教师分布期望收益审计（搜索口径 + 独立裁判口径，检查是否存在拉负倒挂）。
    soft_search_div_pp = [float(d.soft_dist_search_gain_vs_base) * 100.0 for d in diverged_decs]
    soft_ref_div_pp = [
        float(d.referee_audit.soft_dist_referee_gain_vs_base) * 100.0
        for d in diverged_decs
        if d.referee_audit is not None and d.referee_audit.soft_dist_referee_gain_vs_base is not None
    ]
    soft_dist_audit = {
        "diverged_frames": n_div,
        "mean_soft_dist_search_gain_pp": round(float(np.mean(soft_search_div_pp)), 4) if soft_search_div_pp else 0.0,
        "negative_soft_dist_search_gain_frames": sum(1 for v in soft_search_div_pp if v < -1e-9),
        "nonpositive_soft_dist_search_gain_frames": sum(1 for v in soft_search_div_pp if v <= 1e-9),
        "referee_evaluated_soft_dist_frames": len(soft_ref_div_pp),
        "mean_soft_dist_referee_gain_pp": round(float(np.mean(soft_ref_div_pp)), 4) if soft_ref_div_pp else 0.0,
        "negative_soft_dist_referee_gain_frames": sum(1 for v in soft_ref_div_pp if v < -1e-9),
    }

    # 四类响应改招精细分类统计（全体改招帧与非弃权改招帧双列，彻底将资源操作单列）。
    def _resp_bucket_summary(sub_decs: Sequence[SearchTeacherDecision]) -> dict[str, Any]:
        out_map: dict[str, Any] = {}
        for cat in RESPONSE_CHANGE_CATEGORIES:
            matched = [d for d in sub_decs if d.response_change_category == cat]
            ref_m = [d for d in matched if d.referee_audit is not None]
            ref_pp = [float(d.referee_audit.referee_delta_signed) * 100.0 for d in ref_m if d.referee_audit]
            imp_m = sum(1 for d in ref_m if d.referee_audit is not None and d.referee_audit.outcome == "improved")
            out_map[cat] = {
                "count": len(matched),
                "share_of_diverged": round(len(matched) / len(sub_decs), 4) if sub_decs else 0.0,
                "referee_evaluated": len(ref_m),
                "referee_improved_rate": round(imp_m / len(ref_m), 4) if ref_m else 0.0,
                "referee_net_gain_pp": round(float(np.mean(ref_pp)), 4) if ref_pp else 0.0,
            }
        return out_map

    non_abs_div = [d for d in diverged_decs if not d.abstained and d.action_supervision_mask]
    response_taxonomy = {
        "total_diverged_frames": n_div,
        "non_abstained_diverged_frames": len(non_abs_div),
        "all_diverged": _resp_bucket_summary(diverged_decs),
        "non_abstained_diverged": _resp_bucket_summary(non_abs_div),
    }

    spec_cnt = Counter(d.specialty_bucket for d in decisions)
    q_target = dict(DEFAULT_FIVE_SPECIALTY_QUOTAS if target_quotas is None else target_quotas)
    specialty_audit = {
        k: {
            "count": int(spec_cnt.get(k, 0)),
            "actual_share": round(spec_cnt.get(k, 0) / n, 4),
            "target_share": round(float(q_target.get(k, 0.0)), 4),
        }
        for k in FIVE_SPECIALTY_KEYS
    }

    fusion_gaps = [d.fusion_audit.strategy_fusion_gap for d in decisions]
    info_vals = [d.fusion_audit.info_set_opt_value for d in decisions]
    fusion_vals = [d.fusion_audit.clairvoyant_fusion_value for d in decisions]
    zero_fusion_ok = all(d.fusion_audit.teacher_argmax_matches_info_set for d in decisions)

    ref_audit_summary = summarize_independent_referee_audit(decisions)
    unique_search_vals = [int(d.unique_search_worlds) for d in decisions if d.unique_search_worlds > 0]
    unique_search_hidden = [
        int(d.unique_search_worlds) for d in decisions if d.has_hidden_randomness and d.unique_search_worlds > 0
    ]
    world_resampling_audit = {
        "public_obs_invariance_verified": bool(ref_audit_summary["public_obs_invariance_verified"]),
        "frames_with_hidden_randomness": sum(1 for d in decisions if d.has_hidden_randomness),
        "mean_unique_search_worlds": round(float(np.mean(unique_search_vals)), 3) if unique_search_vals else 0.0,
        "min_unique_search_worlds_with_hidden_randomness": min(unique_search_hidden) if unique_search_hidden else 0,
        "total_search_referee_world_overlaps": int(ref_audit_summary["total_search_referee_world_overlaps"]),
        "identical_referee_world_delta_frames": int(ref_audit_summary["identical_referee_world_delta_frames"]),
    }

    gate_snapshot = (
        {
            "min_search_margin": gate_cfg.min_search_margin,
            "max_cross_world_flip_rate": gate_cfg.max_cross_world_flip_rate,
            "require_lcb_positive": gate_cfg.require_lcb_positive,
            "ci_alpha": gate_cfg.ci_alpha,
            "require_wilcoxon_alpha": gate_cfg.require_wilcoxon_alpha,
            "diagnostic_max_iqr": gate_cfg.diagnostic_max_iqr,
            "good_set_tol": gate_cfg.good_set_tol,
            "unique_root_margin": gate_cfg.unique_root_margin,
        }
        if gate_cfg is not None
        else None
    )

    return {
        "schema": COT_SEARCH_TEACHER_SCHEMA,
        "num_decisions": n,
        "non_abstained_decisions": n - abstained_cnt,
        "abstained_decisions": abstained_cnt,
        "abstention_rate": round(abstained_cnt / n, 6),
        "rejection_reasons": dict(sorted(reject_reasons.items())),
        "independent_rejection_counts": {
            "all_frames": indep_reject_all,
            "diverged_frames": indep_reject_div,
        },
        "gate_config_snapshot": gate_snapshot,
        "supervision_masks_audit": {
            "action_supervision_valid_frames": act_sup_cnt,
            "action_supervision_valid_rate": round(act_sup_cnt / n, 6),
            "unique_root_plan_valid_frames": uniq_root_cnt,
            "unique_root_plan_valid_rate": round(uniq_root_cnt / n, 6),
            "branch_supervision_valid_frames": branch_sup_cnt,
            "branch_supervision_mask_frames": branch_sup_cnt,
            "branch_supervision_valid_rate": round(branch_sup_cnt / n, 6),
            "both_branches_valid_frames": both_br_cnt,
            "both_branches_valid_supervised_frames": both_br_sup_cnt,
            "diverged_both_branches_valid_frames": div_both_br_cnt,
            "active_counter_both_branches_valid_frames": act_ctr_both_br_cnt,
            "restraint_pass_both_branches_valid_frames": rest_pass_both_br_cnt,
            "tied_good_set_action_only_frames": tied_good_cnt,
        },
        "opp_read_label_audit": opp_read_audit,
        "plan_label_audit": {
            "false_pass_label_count": false_pass_count,
            "unmappable_root_frames": sum(1 for d in decisions if d.plan_step_mask[0] < 0.5),
        },
        "soft_teacher_distribution_audit": soft_dist_audit,
        "response_change_taxonomy": response_taxonomy,
        "fork_backends": dict(sorted(backends.items())),
        "branch_coverage": {
            "ROOT_STEP": round(float(step_masks[:, 0].mean()), 6),
            "IF_OPP_PASS_1": round(float(step_masks[:, 1].mean()), 6),
            "IF_OPP_PASS_2": round(float(step_masks[:, 2].mean()), 6),
            "IF_OPP_DISRUPTS": round(float(step_masks[:, 3].mean()), 6),
        },
        "ptr_audit": {
            "root_ptr_valid_rate": round(float(ptr_masks[:, 0].mean()), 6),
            "followup_ptr_masked_rate": round(float(1.0 - ptr_masks[:, 1:].mean()), 6),
            "definition_mismatch_count": 0,
            "false_pass_label_count": false_pass_count,
        },
        "legal_disruption_audit": {
            "frame_pass_branch_valid_rate": round(frame_pass_rate, 6),
            "frame_disrupt_branch_valid_rate": round(frame_disrupt_rate, 6),
            "candidate_legal_disruption_rate": round(legal_disrupt_cand_rate, 6),
            "total_evaluated_candidates": len(all_cands),
        },
        "strategy_fusion_audit": {
            "mean_info_set_opt_value": round(float(np.mean(info_vals)), 6),
            "mean_clairvoyant_fusion_value": round(float(np.mean(fusion_vals)), 6),
            "mean_strategy_fusion_gap": round(float(np.mean(fusion_gaps)), 6),
            "max_strategy_fusion_gap": round(float(np.max(fusion_gaps)), 6),
            "zero_strategy_fusion_verified": zero_fusion_ok,
        },
        "world_resampling_audit": world_resampling_audit,
        "specialty_quota_audit": specialty_audit,
        "independent_referee_audit": ref_audit_summary,
        "human_endgame_audit": summarize_human_endgame_audit(decisions),
        "reserve_target_counts": {
            RESERVE_BUCKETS[b]: sum(1 for d in decisions if d.reserve_target == b) for b in range(NUM_RESERVE_BUCKETS)
        },
    }


def _attach_v86_batch_fields(
    batch: CoTBatch,
    batch_decisions: Sequence[SearchTeacherDecision],
    device: torch.device,
) -> tuple[CoTBatch, dict[str, torch.Tensor]]:
    """对齐 `#161`/`#162`/`#164` 契约挂载帧级与候选级双分支监督张量"""
    plan_ptr_mask = torch.tensor([list(d.plan_ptr_mask) for d in batch_decisions], dtype=torch.float32, device=device)
    plan_step_mask = torch.tensor([list(d.plan_step_mask) for d in batch_decisions], dtype=torch.float32, device=device)
    plan_verbs = torch.tensor([list(d.plan_verbs) for d in batch_decisions], dtype=torch.long, device=device)
    plan_ptrs = torch.tensor([list(d.plan_ptrs) for d in batch_decisions], dtype=torch.long, device=device)
    v_pass = torch.tensor([d.v_pass_target for d in batch_decisions], dtype=torch.float32, device=device)
    v_disrupt = torch.tensor([d.v_disrupt_target for d in batch_decisions], dtype=torch.float32, device=device)
    v_bmask = torch.tensor([list(d.v_branch_mask) for d in batch_decisions], dtype=torch.float32, device=device)
    reserve_t = torch.tensor([d.reserve_target for d in batch_decisions], dtype=torch.long, device=device)

    # 展平与批次 `[K]` 对齐的候选级动作条件化双分支监督张量（`#164` Req #1）。
    cand_p_dis_list: list[float] = []
    cand_v_pass_list: list[float] = []
    cand_v_dis_list: list[float] = []
    cand_bmask_list: list[list[float]] = []
    for d in batch_decisions:
        k_len = int(len(d.frame.sequences["offsets"]) - 1)
        p_arr = getattr(d.frame, "cand_p_disrupt_targets", None)
        vp_arr = getattr(d.frame, "cand_v_pass_targets", None)
        vd_arr = getattr(d.frame, "cand_v_disrupt_targets", None)
        bm_arr = getattr(d.frame, "cand_branch_masks", None)
        if p_arr is not None and vp_arr is not None and vd_arr is not None and bm_arr is not None:
            cand_p_dis_list.extend(np.asarray(p_arr, dtype=np.float32).reshape(k_len).tolist())
            cand_v_pass_list.extend(np.asarray(vp_arr, dtype=np.float32).reshape(k_len).tolist())
            cand_v_dis_list.extend(np.asarray(vd_arr, dtype=np.float32).reshape(k_len).tolist())
            cand_bmask_list.extend(np.asarray(bm_arr, dtype=np.float32).reshape(k_len, 2).tolist())
        else:
            p_k = np.zeros(k_len, dtype=np.float32)
            vp_k = np.full(k_len, 0.5, dtype=np.float32)
            vd_k = np.full(k_len, 0.5, dtype=np.float32)
            bm_k = np.zeros((k_len, 2), dtype=np.float32)
            for cs in d.cand_summaries:
                p_k[cs.cand_idx] = cs.p_disrupt
                vp_k[cs.cand_idx] = cs.v_pass
                vd_k[cs.cand_idx] = cs.v_disrupt
                bm_k[cs.cand_idx, 0] = cs.mask_pass
                bm_k[cs.cand_idx, 1] = cs.mask_disrupt
            cand_p_dis_list.extend(p_k.tolist())
            cand_v_pass_list.extend(vp_k.tolist())
            cand_v_dis_list.extend(vd_k.tolist())
            cand_bmask_list.extend(bm_k.tolist())

    cand_p_dis = torch.tensor(cand_p_dis_list, dtype=torch.float32, device=device)
    cand_v_pass = torch.tensor(cand_v_pass_list, dtype=torch.float32, device=device)
    cand_v_dis = torch.tensor(cand_v_dis_list, dtype=torch.float32, device=device)
    cand_bmask = torch.tensor(cand_bmask_list, dtype=torch.float32, device=device)

    act_sup_mask = torch.tensor(
        [bool(d.action_supervision_mask and not d.abstained) for d in batch_decisions],
        dtype=torch.bool,
        device=device,
    )
    uniq_root_mask = torch.tensor(
        [bool(d.unique_root_plan_mask) for d in batch_decisions],
        dtype=torch.bool,
        device=device,
    )
    branch_sup_mask = torch.tensor(
        [bool(d.branch_supervision_mask) for d in batch_decisions],
        dtype=torch.bool,
        device=device,
    )
    abstained_t = ~act_sup_mask
    opp_read_mask_t = torch.tensor(
        [
            list(d.opp_read_mask)
            if len(d.opp_read_mask) == NUM_OPP_THREAT_DIMS
            else list(_PRIVILEGED_OPP_READ_MASK if d.has_privileged_opp_obs else _UNPRIVILEGED_OPP_READ_MASK)
            for d in batch_decisions
        ],
        dtype=torch.float32,
        device=device,
    )

    v86_extras = {
        "plan_ptr_mask": plan_ptr_mask.detach().cpu(),
        "v_pass_targets": v_pass.detach().cpu(),
        "v_disrupt_targets": v_disrupt.detach().cpu(),
        "v_branch_mask": v_bmask.detach().cpu(),
        "cand_p_disrupt_targets": cand_p_dis.detach().cpu(),
        "cand_v_pass_targets": cand_v_pass.detach().cpu(),
        "cand_v_disrupt_targets": cand_v_dis.detach().cpu(),
        "cand_branch_masks": cand_bmask.detach().cpu(),
        "action_supervision_mask": act_sup_mask.detach().cpu(),
        "unique_root_plan_mask": uniq_root_mask.detach().cpu(),
        "branch_supervision_mask": branch_sup_mask.detach().cpu(),
        "opp_read_mask": opp_read_mask_t.detach().cpu(),
    }

    batch_fields = {f.name for f in dataclasses.fields(CoTBatch)}
    patch: dict[str, Any] = {
        "plan_verb_targets": plan_verbs,
        "plan_ptr_targets": plan_ptrs,
        "plan_step_mask": plan_step_mask,
        "reserve_targets": reserve_t,
        "abstained": abstained_t,
    }
    optional_map = {
        "plan_ptr_mask": plan_ptr_mask,
        "v_pass_targets": v_pass,
        "v_disrupt_targets": v_disrupt,
        "v_branch_mask": v_bmask,
        "cand_p_disrupt_targets": cand_p_dis,
        "cand_v_pass_targets": cand_v_pass,
        "cand_v_disrupt_targets": cand_v_dis,
        "cand_branch_masks": cand_bmask,
        "action_supervision_mask": act_sup_mask,
        "unique_root_plan_mask": uniq_root_mask,
        "branch_supervision_mask": branch_sup_mask,
        "opp_read_mask": opp_read_mask_t,
    }
    for k, val in optional_map.items():
        if k in batch_fields:
            patch[k] = val

    return replace(batch, **patch), v86_extras


def build_and_save_search_teacher_dataset(
    decisions: Sequence[SearchTeacherDecision],
    out_pt_path: Path,
    *,
    dataset_cfg: CoTDatasetConfig | None = None,
    metadata: Mapping[str, Any] | None = None,
    audit_json_path: Path | None = None,
    target_quotas: Mapping[str, float] | None = None,
    gate_cfg: SearchTeacherConfig | None = None,
) -> dict[str, Any]:
    """打包 V8.6 搜索教师为标准 `CoTBatch` 并落盘 `weights_only=True` `.pt` 与 `teacher_audit_report.json`"""
    if not decisions:
        raise ValueError("decisions must be non-empty to build V8.6 search teacher dataset")
    false_pass_cnt = _count_decisions_false_pass_labels(decisions)
    if false_pass_cnt != 0:
        raise AssertionError(f"false_pass_label_count must be 0 before saving dataset, got {false_pass_cnt}")

    by_ep: dict[str, tuple[str, list[SearchTeacherDecision]]] = {}
    for d in decisions:
        by_ep.setdefault(d.episode_id, (d.series_id, []))[1].append(d)

    episodes = [
        CoTEpisode(
            episode_id=ep_id,
            series_id=ser_id,
            frames=[d.frame for d in d_list],
            winner=None,
            metadata={"teacher_source": COT_SEARCH_TEACHER_SCHEMA},
        )
        for ep_id, (ser_id, d_list) in sorted(by_ep.items())
    ]

    cfg = dataset_cfg or CoTDatasetConfig(
        batch_size=max(1, min(16, len(decisions))),
        val_ratio=0.2,
        shuffle=False,
        drop_last=False,
        device="cpu",
    )
    unique_series = {ep.effective_series_id for ep in episodes}
    if len(unique_series) < 2:
        train_raw, _ = build_cot_batches_from_episodes(episodes, cfg)
        val_raw: list[CoTBatch] = []
        train_decs = [d for _, (_, d_list) in sorted(by_ep.items()) for d in d_list]
        val_decs: list[SearchTeacherDecision] = []
        zero_leak = True
    else:
        train_eps, _val_eps = split_cot_episodes_zero_leakage(episodes, val_ratio=cfg.val_ratio, seed=cfg.seed)
        train_ids = {ep.episode_id for ep in train_eps}
        train_decs = [d for ep_id, (_, d_list) in sorted(by_ep.items()) if ep_id in train_ids for d in d_list]
        val_decs = [d for ep_id, (_, d_list) in sorted(by_ep.items()) if ep_id not in train_ids for d in d_list]
        train_raw, val_raw, split_audit = build_train_val_cot_batches(episodes, replace(cfg, shuffle=False))
        zero_leak = bool(split_audit["zero_series_leakage"])

    dev = torch.device(cfg.device)

    def _enrich_split(
        batches: Sequence[CoTBatch],
        decs: Sequence[SearchTeacherDecision],
    ) -> tuple[list[CoTBatch], list[dict[str, torch.Tensor]]]:
        enriched: list[CoTBatch] = []
        extras_list: list[dict[str, torch.Tensor]] = []
        cursor = 0
        for b in batches:
            n_f = int(len(b.frame_offsets) - 1)
            sub = decs[cursor : cursor + n_f]
            cursor += n_f
            b_new, ext_t = _attach_v86_batch_fields(b, sub, dev)
            enriched.append(b_new)
            extras_list.append(ext_t)
        return enriched, extras_list

    train_batches, train_extras = _enrich_split(train_raw, train_decs)
    val_batches, val_extras = _enrich_split(val_raw, val_decs)

    audit_report = build_teacher_audit_report(decisions, target_quotas=target_quotas, gate_cfg=gate_cfg)
    target = Path(out_pt_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta_out: dict[str, Any] = {
        "schema": COT_SEARCH_TEACHER_SCHEMA,
        "zero_series_leakage": zero_leak,
        "plan_slots": PLAN_SLOTS,
        **audit_report,
        **dict(metadata or {}),
    }

    payload: dict[str, Any] = {
        "format_version": COT_DATASET_SNAPSHOT_VERSION,
        "train_batches": [_serialize_cot_batch(b) for b in train_batches],
        "val_batches": [_serialize_cot_batch(b) for b in val_batches],
        "v86_teacher_extras": {
            "train": train_extras,
            "val": val_extras,
        },
        "metadata": meta_out,
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".cot_v86_teacher_", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise

    # 立即回读校验（weights_only=True）与零 NaN 断言。
    reloaded_train, reloaded_val, _ = load_cot_dataset_snapshot(target, device="cpu")
    raw_reload = torch.load(str(target), map_location="cpu", weights_only=True)
    nan_count = 0
    for b in list(reloaded_train) + list(reloaded_val):
        for t_val in (
            b.act_teacher_probs,
            b.value_targets,
            b.opp_threat_targets,
            b.plan_step_mask,
            getattr(b, "opp_read_mask", None),
        ):
            if t_val is not None and not torch.isfinite(t_val.float()).all():
                nan_count += 1
    for split_key in ("train", "val"):
        for ext_dict in raw_reload["v86_teacher_extras"][split_key]:
            for t_val in ext_dict.values():
                if not torch.isfinite(t_val.float()).all():
                    nan_count += 1

    final_report = {
        **audit_report,
        "out_pt": str(target),
        "train_batches": len(reloaded_train),
        "val_batches": len(reloaded_val),
        "zero_series_leakage": zero_leak,
        "nan_or_inf_tensors": nan_count,
    }
    if audit_json_path is not None:
        audit_json_path.parent.mkdir(parents=True, exist_ok=True)
        audit_json_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return final_report


#: 向后/契约兼容别名。
build_search_teacher_cot_dataset = build_and_save_search_teacher_dataset


def run_smoke(*, out_pt: Path | None = None, audit_json: Path | None = None) -> dict[str, Any]:
    """纯 CPU `--smoke`：在闭表无特权原生 `restricted_forks` 上运行零策略融合 V8.6 搜索教师演练"""
    ext = bridge(training=False)
    meta_pool = ext.Feat4EnvPool(str(DEFAULT_PACK), str(DEFAULT_DECKS), 1, known_to_viewer=True)
    table = load_aligned_card_features(
        list(meta_pool.card_ids),
        fallback_emb_dim=16,
        struct_features=meta_pool.card_struct_features(),
    )
    tiny_cfg = replace(
        V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
        transition_dim=28,
    )
    torch.manual_seed(20261225)
    model = V4Model(tiny_cfg, table).eval()

    decisions = generate_search_teacher_from_selfplay(
        model,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        num_games=3,
        max_frames_per_game=2,
        max_steps_per_game=48,
        cfg=SearchTeacherConfig(
            num_worlds=4,
            rollout_steps=6,
            top_k_candidates=4,
            closed_decklist=True,
            seed=20261225,
        ),
        device=torch.device("cpu"),
    )

    with tempfile.TemporaryDirectory(prefix="cot_v86_teacher_smoke_") as tmp:
        pt_path = out_pt if out_pt is not None else (Path(tmp) / "smoke_v86_teacher.pt")
        a_path = audit_json if audit_json is not None else (Path(tmp) / "teacher_audit_report.json")
        summary = build_and_save_search_teacher_dataset(
            decisions,
            pt_path,
            metadata={"mode": "cpu_smoke"},
            audit_json_path=a_path,
        )
    return {"mode": "cpu_smoke", **summary}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 V8.6 零策略融合多世界搜索教师 CLI 参数"""
    cli = argparse.ArgumentParser(description="V8.6 零策略融合多世界搜索教师数据生成器")
    cli.add_argument("--smoke", action="store_true", help="运行纯 CPU 原生 restricted_forks 搜索教师冒烟")
    cli.add_argument("--weights", type=Path, help="冻结评估模型推理权重 .safetensors")
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="规则包 .tcgpak 路径")
    cli.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS, help="构筑目录路径")
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB, help="外置卡文向量路径")
    cli.add_argument(
        "--endgame-jsonl",
        type=Path,
        action="append",
        default=[],
        help="可选人类响应克制残局 .jsonl（如 #121 chain_restraint_endgames.jsonl，可重复传入）",
    )
    cli.add_argument(
        "--human-replays-dir",
        type=Path,
        default=None,
        help="可选人类残局回放目录（跨平台查找 arenabar_replay_file / {game_id}.kernel_replay.json）",
    )
    cli.add_argument(
        "--expected-endgame-count",
        type=int,
        default=None,
        help="可选人类残局期望产出帧数强校验（不匹配立即抛错中止）",
    )
    cli.add_argument("--num-games", type=int, default=8, help="自博弈采集对局数")
    cli.add_argument("--max-frames-per-game", type=int, default=4, help="每局最多标注帧数")
    cli.add_argument("--target-total-frames", type=int, default=None, help="按五专项配额目标总帧数")
    cli.add_argument(
        "--stream-c-frames",
        type=int,
        default=0,
        help="可选对称 Stream C（纯前置被动响应窗）目标帧数（>0 时启用零挑样被动响应流）",
    )
    cli.add_argument(
        "--stream-b-frames",
        type=int,
        default=0,
        help="可选对称 Stream B（纯前置主动提交响应窗）目标帧数（>0 时启用零挑样主动提交流）",
    )
    cli.add_argument("--stream-max-games", type=int, default=160, help="Stream B/C 采集最大扫描局数上限")
    cli.add_argument("--num-worlds", type=int, default=8, help="每帧配对隐藏世界数")
    cli.add_argument(
        "--referee-worlds",
        type=int,
        default=0,
        help="对教师改招帧启用的独立种子裁判隐藏世界数（0 关闭以保持快速冒烟，推荐 32 消除同源选择偏差）",
    )
    cli.add_argument("--rollout-steps", type=int, default=14, help="CRN 公开续演最大步数")
    cli.add_argument("--top-k-candidates", type=int, default=4, help="候选子集 C(s) 基础 Top-K 宽度")
    cli.add_argument("--policy-temperature", type=float, default=0.08, help="E_w[Q] 软分布温度")
    cli.add_argument("--min-search-margin", type=float, default=0.02, help="动作监督最小配对信息集胜率差（默认 0.02）")
    cli.add_argument(
        "--require-wilcoxon-alpha",
        type=float,
        default=0.10,
        help="非参数检验显著性门限（<=0 关闭硬切仅作诊断计数，默认 0.10）",
    )
    cli.add_argument(
        "--referee-all-candidates",
        action="store_true",
        help="独立裁判同时评估全部 C(s) 候选以支持 W=8 vs W=16 零回填配对消融",
    )
    cli.add_argument("--open-decklist", action="store_true", help="切换为开表模式（缺省闭表走 restricted_forks）")
    cli.add_argument("--use-mcts-refinement", action="store_true", help="附加原生 Feat4MctsBatchSearch 深度统计")
    cli.add_argument("--compat-load", action="store_true", help="跨卡包按 card_id 兼容加载权重")
    cli.add_argument("--seed", type=int, default=20261225)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--out-pt", type=Path, default=None, help="输出的 V8.6 教师 .pt 数据集路径")
    cli.add_argument("--out-json", type=Path, default=None, help="输出的可审计 teacher_audit_report.json 路径")
    return cli.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口：支持纯 CPU `--smoke` 与真实权重五专项搜索教师生成"""
    args = parse_args(argv)
    if args.smoke:
        report = run_smoke(out_pt=args.out_pt, audit_json=args.out_json)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.weights is None or args.out_pt is None:
        raise SystemExit("请提供 --weights 与 --out-pt，或使用 --smoke 运行纯 CPU 冒烟演练")

    device = torch.device(args.device)
    ext = bridge(training=False)
    meta_pool = ext.Feat4EnvPool(str(args.pack), str(args.decks_dir), 1, known_to_viewer=True)
    card_ids = list(meta_pool.card_ids)
    table = load_aligned_card_features(
        card_ids,
        args.embeddings,
        struct_features=meta_pool.card_struct_features(),
        fallback_emb_dim=1024,
    )
    if args.compat_load:
        m_cfg = read_v4_config_from_safetensors(args.weights)
        model = V4Model(m_cfg, table)
        model, _ = load_v4_inference_safetensors_compat(args.weights, model, target_card_ids=card_ids)
        model.to(device).eval()
    else:
        emb_sha = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
        model = build_v4_model_from_safetensors(
            args.weights,
            table,
            card_ids_sha256=compute_card_ids_sha256(card_ids),
            embedding_sha256=emb_sha,
            device=device,
        )

    t_cfg = SearchTeacherConfig(
        num_worlds=args.num_worlds,
        rollout_steps=args.rollout_steps,
        top_k_candidates=args.top_k_candidates,
        use_mcts_refinement=args.use_mcts_refinement,
        policy_temperature=args.policy_temperature,
        min_search_margin=args.min_search_margin,
        require_wilcoxon_alpha=(args.require_wilcoxon_alpha if args.require_wilcoxon_alpha > 0 else None),
        closed_decklist=not args.open_decklist,
        referee_worlds=args.referee_worlds,
        referee_evaluate_all_candidates=args.referee_all_candidates,
        seed=args.seed,
    )
    decisions: list[SearchTeacherDecision] = []
    extra_meta: dict[str, Any] = {"weights": str(args.weights), "pack": str(args.pack)}
    if args.endgame_jsonl:
        decisions.extend(
            generate_search_teacher_from_endgame_jsonl(
                model,
                ext,
                args.endgame_jsonl,
                pack=args.pack,
                decks_dir=args.decks_dir,
                replays_dir=args.human_replays_dir,
                expected_count=args.expected_endgame_count,
                strict_all_loaded=True,
                cfg=t_cfg,
                device=device,
            )
        )
    if args.stream_c_frames > 0:
        sc_decs, sc_meta = generate_stream_c_passive_response_search_teacher(
            model,
            ext,
            pack=args.pack,
            decks_dir=args.decks_dir,
            target_frames=args.stream_c_frames,
            max_games=args.stream_max_games,
            max_frames_per_game=args.max_frames_per_game,
            cfg=t_cfg,
            device=device,
        )
        decisions.extend(sc_decs)
        extra_meta["stream_c_meta"] = sc_meta
    if args.stream_b_frames > 0:
        sb_decs, sb_meta = generate_stream_b_active_commit_search_teacher(
            model,
            ext,
            pack=args.pack,
            decks_dir=args.decks_dir,
            target_frames=args.stream_b_frames,
            max_games=args.stream_max_games,
            max_frames_per_game=args.max_frames_per_game,
            cfg=t_cfg,
            device=device,
        )
        decisions.extend(sb_decs)
        extra_meta["stream_b_meta"] = sb_meta
    if not args.endgame_jsonl and args.stream_c_frames <= 0 and args.stream_b_frames <= 0:
        decisions.extend(
            generate_search_teacher_from_selfplay(
                model,
                ext,
                pack=args.pack,
                decks_dir=args.decks_dir,
                num_games=args.num_games,
                max_frames_per_game=args.max_frames_per_game,
                target_total_frames=args.target_total_frames,
                cfg=t_cfg,
                device=device,
            )
        )

    summary = build_and_save_search_teacher_dataset(
        decisions,
        args.out_pt,
        metadata=extra_meta,
        audit_json_path=args.out_json,
        gate_cfg=t_cfg,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
