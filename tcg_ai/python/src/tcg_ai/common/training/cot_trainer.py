"""V8.5 结构化思维链三阶段零漂移渐进训练编排器（Stage A 预热 -> Stage B 浅树退火 -> Stage C 联合微调）。"""

from __future__ import annotations

import gc
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.features.actions import PackedPaths, _offsets
from tcg_ai.common.features.batch import TokenBatch, WorldBatch
from tcg_ai.common.models.cot_v8 import (
    CORE_OPP_THREAT_INDICES,
    NUM_OPP_THREAT_DIMS,
    OPP_THREAT_NAMES,
    BeliefPlanCoTWrapper,
    CoTConfig,
    CoTForwardOutput,
    GateConfig,
    PlanVerb,
    compute_cot_losses,
    extract_frame_headers,
    map_wire_verb_to_plan_verb,
)

COT_ADAPTER_FORMAT_VERSION = "cot_v8_adapter.v1"
COT_SHARD_SNAPSHOT_VERSION = "cot_v8_dataset_snapshot.v2"
COT_LEGACY_SHARD_SNAPSHOT_VERSION = "cot_v8_dataset_snapshot.v1"

# 决策质量干预维度索引（严格对齐 OPP_THREAT_NAMES）：
# - 无关干预维：col 5 (OPP_HIGH_COST_FINISHER)，不应诱发单窗口动作妄翻
# - 定向即时单窗威胁维：col 0 (OPP_PLAYABLE_REACTION_NOW) 与 col 3 (OPP_CAN_DISRUPT_NOW)
IRRELEVANT_THREAT_INDICES: tuple[int, ...] = (5,)
TARGETED_THREAT_INDICES: tuple[int, ...] = (0, 3)


@dataclass(frozen=True)
class CoTBatch:
    """V8.5 三阶段监督与反事实微调的统一小批数据结构

    Attributes:
        world_batch: 公开世界张量批次。
        sequences: 合法完整规范路径 CSR。
        frame_offsets: 帧到路径边界 `[B + 1]`。
        masks: 逐符号原生合法掩码 CSR。
        transition_feat: 可选 `trans28.v1` 公开过渡特征 `[K, 28]`。
        trans_valid: 可选 `trans28.v1` 帧有效掩码 `[B]`。
        opp_threat_targets: 10 维对手威胁二值标签 `[B, 10]`。
        stance_targets: 6 类战略姿态标签 `[B]`。
        reserve_targets: 4 档计划留费桶标签 `[B]`。
        plan_verb_targets: 4 槽位浅树动词标签 `[B, 4]`。
        plan_ptr_targets: 4 槽位浅树指针标签 `[B, 4]`（`-1` 或 `N` 表示无指针）。
        plan_step_mask: 4 槽位规划动词监督掩码 `[B, 4]`。
        plan_ptr_mask: 可选 4 槽位指针独立监督掩码 `[B, 4]`（`0.0` 时跳过指针 CE 而不强推 `NONE_PTR`）。
        v_pass_targets: 可选对手不响应主线期望胜率目标 `[B]`，范围 `[0, 1]`。
        v_disrupt_targets: 可选对手反制应对线期望胜率目标 `[B]`，范围 `[0, 1]`。
        v_branch_mask: 可选双分支价值有效监督掩码 `[B, 2]`（列 0 为 `v_pass`，列 1 为 `v_disrupt`）。
        cand_p_disrupt_targets: 可选候选条件化反制概率目标 `[K]`，范围 `[0, 1]`。
        cand_v_pass_targets: 可选候选不被反制期望胜率目标 `[K]`，范围 `[0, 1]`。
        cand_v_disrupt_targets: 可选候选被反制期望胜率目标 `[K]`，范围 `[0, 1]`。
        cand_branch_masks: 可选候选级分支有效监督掩码 `[K, 3]`（`p_disrupt`/`v_pass`/`v_disrupt`）或 `[K, 2]`。
        act_teacher_probs: 帧内归一动作教师分布 `[K]`。
        value_targets: 公开胜率监督目标 `[B]`，范围 `[0, 1]`。
        abstained: 标记因暗区高度不确定而弃权的帧 `[B]`，触发反幻觉残差抑制与硬标签屏蔽。
        counterfactual_opp_read: 可选成对反事实读牌概率 `[B, 10]`。
        counterfactual_stance_targets: 可选反事实姿态标签 `[B]`。
        counterfactual_reserve_targets: 可选反事实留费桶标签 `[B]`。
        counterfactual_plan_verbs: 可选反事实浅树动词标签 `[B, 4]`。
        counterfactual_plan_ptrs: 可选反事实浅树指针标签 `[B, 4]`。
        counterfactual_act_probs: 可选反事实动作分布 `[K]`。
        counterfactual_value_targets: 可选反事实公开胜率目标 `[B]`。
        action_supervision_mask: 可选帧级动作与公开胜率监督掩码 `[B]`（缺省回退 `~abstained`）。
        unique_root_plan_mask: 可选帧级唯一根规划/姿态/留费监督掩码 `[B]`（多好招近似打平时置 `False`）。
        branch_supervision_mask: 可选帧级分支价值监督掩码 `[B]`（控制 `v_branch_mask` 与 `cand_branch_masks`）。
        opp_read_mask: 可选 10 维读牌有效监督掩码 `[B, 10]`（缺失特权观测维度置 `0.0` 防假负例污染）。
    """

    world_batch: WorldBatch
    sequences: PackedPaths
    frame_offsets: np.ndarray
    masks: PackedPaths
    transition_feat: Tensor | np.ndarray | None = None
    trans_valid: Tensor | np.ndarray | None = None
    opp_threat_targets: Tensor | None = None
    stance_targets: Tensor | None = None
    reserve_targets: Tensor | None = None
    plan_verb_targets: Tensor | None = None
    plan_ptr_targets: Tensor | None = None
    plan_step_mask: Tensor | None = None
    act_teacher_probs: Tensor | None = None
    value_targets: Tensor | None = None
    abstained: Tensor | None = None
    counterfactual_opp_read: Tensor | None = None
    counterfactual_stance_targets: Tensor | None = None
    counterfactual_reserve_targets: Tensor | None = None
    counterfactual_plan_verbs: Tensor | None = None
    counterfactual_plan_ptrs: Tensor | None = None
    counterfactual_act_probs: Tensor | None = None
    counterfactual_value_targets: Tensor | None = None
    plan_ptr_mask: Tensor | None = None
    v_pass_targets: Tensor | None = None
    v_disrupt_targets: Tensor | None = None
    v_branch_mask: Tensor | None = None
    cand_p_disrupt_targets: Tensor | None = None
    cand_v_pass_targets: Tensor | None = None
    cand_v_disrupt_targets: Tensor | None = None
    cand_branch_masks: Tensor | None = None
    action_supervision_mask: Tensor | None = None
    unique_root_plan_mask: Tensor | None = None
    branch_supervision_mask: Tensor | None = None
    opp_read_mask: Tensor | None = None


@dataclass(frozen=True)
class CoTTrainConfig:
    """V8.5 三阶段训练超参数、退火日程与护栏门禁配置

    Attributes:
        stage_a_epochs: Stage A（读牌与姿态预热）轮数。
        stage_b_epochs: Stage B（浅树分支规划 + Scheduled Sampling）轮数。
        stage_c_epochs: Stage C（适配层解锁联合微调 + 反事实门控）轮数。
        stage_a_lr: Stage A 学习率。
        stage_b_lr: Stage B 学习率。
        stage_c_lr: Stage C 思维链主模块学习率。
        adapter_lr_mult: Stage C 对零初始化重排/价值适配层的学习率倍率。
        weight_decay: AdamW 权重衰减。
        grad_clip: 梯度范数裁剪上限。
        ss_start_prob: Stage B Scheduled Sampling 起始教师强制概率。
        ss_end_prob: Stage B Scheduled Sampling 终止教师强制概率。
        anti_hallucination_weight: 不确定度感知反幻觉残差抑制权重。
        abstained_residual_weight: 对 `abstained=True` 帧施加的额外残差惩罚倍数。
        read_entropy_threshold: 判定高读牌不确定度的归一化二元熵阈值（范围 `[0, 1]`）。
        kl_to_base_weight: Stage C 相对冻结底座策略的 KL 锚定惩罚权重。
        max_kl_to_base: Stage C KL-to-base 护栏告警上限。
        counterfactual_loss_weight: 成对反事实分支监督损失权重。
        min_cf_plan_change_rate: V8.1 在线忠实度门禁的姿态/规划最低变化率。
        min_cf_act_flip_rate: V8.1 在线忠实度门禁的动作最低改选率。
        force_gate_in_training: 训练前向是否强制对批内全部帧开启门控。
        stage_c_read_lr_mult: Stage C 对 `opp_read` 与 `window_residual` 的学习率倍率；
            设为 `0.0` 时严格冻结读牌头防止过拟合回落，设 `(0, 1)` 时降速微调。
        restore_best_stage_a: Stage A 结束时是否自动恢复验证集 `val_core_auc` 最佳旁路权重再进 Stage B/C。
        use_bf16: 是否在 CUDA 设备上启用 BF16 自动混合精度加速训练。
        align_train_eval_candidate_selection: 是否对齐训练与推理的候选双分支筛选集合（默认 `True` 不向
            `wrapper` 注入教师专属 `extra_cand_eval_mask`，确保仅评估 `select_key_candidates` 消除分布偏移）。
        seed: 确定性训练随机种子。
    """

    stage_a_epochs: int = 3
    stage_b_epochs: int = 4
    stage_c_epochs: int = 4
    stage_a_lr: float = 5e-4
    stage_b_lr: float = 3e-4
    stage_c_lr: float = 3e-4
    adapter_lr_mult: float = 2.5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    ss_start_prob: float = 1.0
    ss_end_prob: float = 0.0
    anti_hallucination_weight: float = 0.25
    abstained_residual_weight: float = 2.0
    read_entropy_threshold: float = 0.55
    kl_to_base_weight: float = 0.10
    max_kl_to_base: float = 0.35
    counterfactual_loss_weight: float = 0.50
    min_cf_plan_change_rate: float = 0.30
    min_cf_act_flip_rate: float = 0.12
    force_gate_in_training: bool = True
    stage_c_read_lr_mult: float = 1.0
    restore_best_stage_a: bool = False
    use_bf16: bool = False
    align_train_eval_candidate_selection: bool = True
    seed: int = 20261225

    def __post_init__(self) -> None:
        if min(self.stage_a_epochs, self.stage_b_epochs, self.stage_c_epochs) < 0:
            raise ValueError("stage epochs must be non-negative")
        if min(self.stage_a_lr, self.stage_b_lr, self.stage_c_lr, self.adapter_lr_mult, self.grad_clip) <= 0:
            raise ValueError("learning rates, adapter_lr_mult and grad_clip must be positive")
        if self.stage_c_read_lr_mult < 0.0:
            raise ValueError("stage_c_read_lr_mult must be non-negative")
        if not (0.0 <= self.ss_end_prob <= self.ss_start_prob <= 1.0):
            raise ValueError("scheduled sampling bounds must satisfy 0 <= ss_end_prob <= ss_start_prob <= 1")
        if not 0.0 <= self.read_entropy_threshold < 1.0:
            raise ValueError("read_entropy_threshold must lie in [0, 1)")
        if (
            min(
                self.anti_hallucination_weight,
                self.abstained_residual_weight,
                self.kl_to_base_weight,
                self.max_kl_to_base,
                self.counterfactual_loss_weight,
            )
            < 0.0
        ):
            raise ValueError("regularization weights and thresholds must be non-negative")


@dataclass(frozen=True)
class OnlineCounterfactualMetrics:
    """Stage C 每个 epoch 在线反事实忠实度与底座 KL 护栏统计

    Attributes:
        num_frames: 评测帧数。
        stance_change_rate: 姿态或留费桶变化率。
        plan_change_rate: 条件浅树任一槽位动词或指针变化率。
        stance_or_plan_change_rate: 姿态/留费/浅树变化并集率。
        act_flip_rate: 最终动作 `argmax(log_pi_final)` 改选率。
        act_tv_distance: 高/低威胁下动作分布平均总变差距离。
        mean_value_shift: 高威胁减低威胁公开胜率均值变化。
        kl_to_base: 当前思维链策略相对冻结底座的平均前向 KL。
        kl_guardrail_ok: `kl_to_base` 是否在 `max_kl_to_base` 护栏内。
        faithfulness_gate_ok: 是否满足 `stance_or_plan >= 30%` 且 `act_flip >= 12%`。
    """

    num_frames: int
    stance_change_rate: float
    plan_change_rate: float
    stance_or_plan_change_rate: float
    act_flip_rate: float
    act_tv_distance: float
    mean_value_shift: float
    kl_to_base: float
    kl_guardrail_ok: bool
    faithfulness_gate_ok: bool


@dataclass(frozen=True)
class DecisionQualityMetrics:
    """决策质量核心评测指标（取代盲目全 0/全 1 `12%` 改选率，区分有效纠错与有害妄翻）

    Attributes:
        num_frames: 评测总帧数。
        num_teacher_frames: 具备有效非弃权动作教师标签的帧数。
        base_top1_acc: 底座策略 `argmax(log_pi_base)` 命中教师最优动作的比例。
        cot_top1_acc: 思维链策略 `argmax(log_pi_final)` 命中教师最优动作的比例。
        base_wrong_frames: 底座错选帧数。
        base_right_frames: 底座选对帧数。
        correct_flips: 底座错选且思维链纠正为教师最优动作的帧数。
        harmful_flips: 底座选对却被思维链改错的帧数。
        correct_flip_rate: `correct_flips / num_teacher_frames`（有效纠错率）。
        harmful_flip_rate: `harmful_flips / num_teacher_frames`（有害妄翻率）。
        net_flip_gain: `correct_flip_rate - harmful_flip_rate`（净纠错增益，恒等于 `cot_top1_acc - base_top1_acc`）。
        conditional_fix_rate: 底座错选子集中的纠错率 `correct_flips / base_wrong_frames`。
        conditional_break_rate: 底座选对子集中的改错率 `harmful_flips / base_right_frames`。
        irrelevant_intervention_stability: 保持其余 9 维为自然读牌、仅拨动无关维 `OPP_HIGH_COST_FINISHER(5)`
            `0->1` 时动作 `argmax(log_pi_final)` 保持不变的稳定率（越高越防幻觉）。
        targeted_threat_sensitivity: 保持其余 8 维为自然读牌、定向拨动单窗即时威胁维
            `(OPP_PLAYABLE_REACTION_NOW(0), OPP_CAN_DISRUPT_NOW(3))` `0->1` 时姿态/留费/浅树或动作响应变化率。
        targeted_act_flip_rate: 上述定向威胁 `(0, 3)` `0->1` 干预下的动作 `argmax` 改选率。
        plan_root_legal_rate: 预测 `ROOT_STEP (verb, ptr)` 命中当前帧至少一条真实合法候选动作的比例。
    """

    num_frames: int
    num_teacher_frames: int
    base_top1_acc: float
    cot_top1_acc: float
    base_wrong_frames: int
    base_right_frames: int
    correct_flips: int
    harmful_flips: int
    correct_flip_rate: float
    harmful_flip_rate: float
    net_flip_gain: float
    conditional_fix_rate: float
    conditional_break_rate: float
    irrelevant_intervention_stability: float
    targeted_threat_sensitivity: float
    targeted_act_flip_rate: float
    plan_root_legal_rate: float


@dataclass(frozen=True)
class StageEpochMetrics:
    """单个训练 epoch 的损失、退火比例、验证读牌 AUC 与在线忠实度/决策质量日志

    Attributes:
        stage: 所属阶段标识（`"A"` / `"B"` / `"C"`）。
        epoch: 阶段内 1-based 轮号。
        scheduled_sampling_prob: 本轮末使用的 `[OPP_READ]` 教师强制概率。
        loss_total: 训练集平均总损失。
        loss_opp_read: 读牌 BCE 损失。
        loss_stance: 姿态与留费 CE 损失。
        loss_plan: 分支浅树总 CE 损失（`loss_plan_verb + loss_plan_ptr`）。
        loss_act: 动作监督损失。
        loss_value: 公开价值监督损失。
        loss_anti_hallucination: 不确定度感知反幻觉残差惩罚项。
        loss_kl_to_base: 相对底座的 KL 锚定项。
        loss_counterfactual: 成对反事实分支损失。
        val_core_auc: 验证集 4 维核心读牌均值 ROC-AUC（无验证集时为 `None`）。
        val_all_auc: 验证集 10 维读牌逐维 ROC-AUC 映射。
        counterfactual: Stage C 每轮在线反事实忠实度与 KL 护栏统计（A/B 阶段为 `None`）。
        ood_val_core_auc: 可选 OOD 留出验证集 4 维核心读牌均值 ROC-AUC。
        ood_val_all_auc: 可选 OOD 留出验证集 10 维读牌逐维 ROC-AUC 映射。
        loss_plan_verb: 分支浅树动词 CE 损失。
        loss_plan_ptr: 分支浅树指针 CE 损失（受 `plan_ptr_mask` 独立掩码控制）。
        loss_branch_value: 双分支独立价值头 `v_pass`/`v_disrupt` BCE 损失。
        loss_cand_branch: 候选条件化双分支推演头 `p_disrupt`/`v_pass`/`v_disrupt` 掩码 BCE 损失。
        decision_quality: Stage C 每轮决策质量指标（有效纠错/有害妄翻/定向敏感/无关稳定/根规划合法率）。
        val_read_audit: 验证集诚实读牌 AUC 审计字典（含 `per_dim_pos_counts`、`per_dim_valid_frames`、
            `core_defined_dims`、`core_total_dims`、`missing_or_zero_pos_core_dims`）。
        ood_val_read_audit: 可选 OOD 验证集诚实读牌 AUC 审计字典。
        branch_value_diagnostics: 可选分支价值校准与排序判别诊断字典（BCE 下界差、Brier、相关系数与排序率）。
    """

    stage: str
    epoch: int
    scheduled_sampling_prob: float
    loss_total: float
    loss_opp_read: float
    loss_stance: float
    loss_plan: float
    loss_act: float
    loss_value: float
    loss_anti_hallucination: float
    loss_kl_to_base: float
    loss_counterfactual: float
    val_core_auc: float | None = None
    val_all_auc: dict[str, float | None] = field(default_factory=dict)
    counterfactual: OnlineCounterfactualMetrics | None = None
    ood_val_core_auc: float | None = None
    ood_val_all_auc: dict[str, float | None] = field(default_factory=dict)
    loss_plan_verb: float = 0.0
    loss_plan_ptr: float = 0.0
    loss_branch_value: float = 0.0
    loss_cand_branch: float = 0.0
    decision_quality: DecisionQualityMetrics | None = None
    val_read_audit: dict[str, Any] = field(default_factory=dict)
    ood_val_read_audit: dict[str, Any] = field(default_factory=dict)
    branch_value_diagnostics: dict[str, Any] | None = None


@dataclass(frozen=True)
class CoTTrainHistory:
    """完整三阶段渐进训练历史记录

    Attributes:
        stage_a: Stage A 逐轮指标。
        stage_b: Stage B 逐轮指标。
        stage_c: Stage C 逐轮指标。
        step0_zero_drift_ok: 训练第 0 步与底座 `V4Model` 零漂移自检是否通过。
    """

    stage_a: list[StageEpochMetrics]
    stage_b: list[StageEpochMetrics]
    stage_c: list[StageEpochMetrics]
    step0_zero_drift_ok: bool


def cosine_scheduled_sampling_prob(
    step: int,
    total_steps: int,
    *,
    start_prob: float = 1.0,
    end_prob: float = 0.0,
) -> float:
    """按余弦日程计算 Scheduled Sampling 的教师强制概率（平滑自 `start_prob` 退火至 `end_prob`）

    Args:
        step: 当前 0-based 步号。
        total_steps: 总退火步数。
        start_prob: 起始教师强制概率。
        end_prob: 终止教师强制概率。

    Returns:
        位于 `[end_prob, start_prob]` 内的单调平滑退火概率。
    """
    if total_steps <= 1:
        return float(end_prob)
    progress = min(max(float(step) / float(total_steps - 1), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(end_prob + (start_prob - end_prob) * cosine)


def _binary_auc(labels: np.ndarray, probs: np.ndarray) -> float | None:
    """纯 NumPy 平均秩次二分类 ROC-AUC，供通用训练层监测留出读牌信号"""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    pos = y > 0.5
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(sorted_p):
        j = i + 1
        while j < len(sorted_p) and sorted_p[j] == sorted_p[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return (float(ranks[pos].sum()) - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def compute_honest_opp_read_auc(
    probs: np.ndarray,
    labels: np.ndarray,
    opp_read_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """按 `opp_read_mask` 仅在有效监督帧上核算诚实 10 维与 4 维核心 ROC-AUC，显式揭露缺维与零正例维

    Args:
        probs: 预测 10 维对手威胁概率 `[N, 10]`。
        labels: 真实 10 维对手威胁标签 `[N, 10]`。
        opp_read_mask: 可选有效监督掩码 `[N, 10]`（`> 0.5` 为有效；缺省全有效）。

    Returns:
        含 `num_frames`、`core_auc_mean`、`core_auc_complete_mean`、`core_auc_complete`、
        `core_defined_dims`、`core_total_dims`、`missing_or_zero_pos_core_dims`、
        `per_dim_auc`、`per_dim_pos_counts` 与 `per_dim_valid_frames` 的零 NaN 审计字典。
    """
    p_arr = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.float64)
    n_frames = int(p_arr.shape[0]) if p_arr.ndim == 2 else 0
    core_total = len(CORE_OPP_THREAT_INDICES)
    if n_frames == 0:
        return {
            "num_frames": 0,
            "core_auc_mean": None,
            "core_auc_complete_mean": None,
            "core_auc_complete": False,
            "core_defined_dims": 0,
            "core_total_dims": core_total,
            "missing_or_zero_pos_core_dims": [OPP_THREAT_NAMES[i] for i in CORE_OPP_THREAT_INDICES],
            "per_dim_auc": {name: None for name in OPP_THREAT_NAMES},
            "per_dim_pos_counts": {name: 0 for name in OPP_THREAT_NAMES},
            "per_dim_valid_frames": {name: 0 for name in OPP_THREAT_NAMES},
        }
    if opp_read_mask is not None:
        m_arr = np.asarray(opp_read_mask, dtype=np.float64) > 0.5
    else:
        m_arr = np.ones_like(y_arr, dtype=np.bool_)

    per_dim_auc: dict[str, float | None] = {}
    per_dim_pos_counts: dict[str, int] = {}
    per_dim_valid_frames: dict[str, int] = {}
    for col, name in enumerate(OPP_THREAT_NAMES):
        valid = m_arr[:, col]
        n_valid = int(np.count_nonzero(valid))
        per_dim_valid_frames[name] = n_valid
        if n_valid == 0:
            per_dim_pos_counts[name] = 0
            per_dim_auc[name] = None
            continue
        y_col = y_arr[valid, col]
        p_col = p_arr[valid, col]
        per_dim_pos_counts[name] = int(np.count_nonzero(y_col > 0.5))
        per_dim_auc[name] = _binary_auc(y_col, p_col)

    core_vals: list[float] = []
    missing_core: list[str] = []
    for idx in CORE_OPP_THREAT_INDICES:
        name = OPP_THREAT_NAMES[idx]
        val = per_dim_auc[name]
        if val is None:
            missing_core.append(name)
        else:
            core_vals.append(float(val))
    core_defined = len(core_vals)
    core_complete = core_defined == core_total
    core_mean = float(np.mean(core_vals)) if core_vals else None
    return {
        "num_frames": n_frames,
        "core_auc_mean": core_mean,
        "core_auc_complete_mean": core_mean if core_complete else None,
        "core_auc_complete": core_complete,
        "core_defined_dims": core_defined,
        "core_total_dims": core_total,
        "missing_or_zero_pos_core_dims": missing_core,
        "per_dim_auc": per_dim_auc,
        "per_dim_pos_counts": per_dim_pos_counts,
        "per_dim_valid_frames": per_dim_valid_frames,
    }


@torch.no_grad()
def evaluate_branch_value_diagnostics(
    wrapper: BeliefPlanCoTWrapper,
    batches: Sequence[CoTBatch],
) -> dict[str, Any]:
    """评估分支价值头的校准质量、相对软标签熵下界的 BCE 缺口、候选排序准确率与双侧胜负方向判别率

    Args:
        wrapper: 待评测的 `BeliefPlanCoTWrapper`。
        batches: 含分支价值与/或候选分支监督目标的验证小批序列。

    Returns:
        含 7 项核心硬指标与精确样本计数的零 NaN 诊断字典：
        `val_branch_bce`、`val_branch_bce_entropy_floor`、`val_branch_bce_gap`、`val_branch_brier`、
        `val_branch_pearson_corr`、`cand_value_ranking_acc`、`pass_minus_disrupt_sign_acc`、
        `both_branches_valid_frames`、`pass_minus_disrupt_evaluated_frames`、
        `num_branch_value_entries`、`cand_ranking_pairs`。
    """
    wrapper.eval()
    bv_logits: list[np.ndarray] = []
    bv_probs: list[np.ndarray] = []
    bv_targets: list[np.ndarray] = []

    both_valid_frames = 0
    sign_eval_frames = 0
    sign_correct_frames = 0
    cand_ranking_pairs = 0
    cand_ranking_correct = 0

    for batch in batches:
        b = batch.world_batch.valid.size(0)
        if b == 0:
            continue
        has_frame_bv = batch.v_pass_targets is not None or batch.v_disrupt_targets is not None
        has_cand_bv = any(
            x is not None
            for x in (batch.cand_p_disrupt_targets, batch.cand_v_pass_targets, batch.cand_v_disrupt_targets)
        )
        if not has_frame_bv and not has_cand_bv:
            continue

        device = batch.world_batch.valid.device
        out = wrapper(
            batch.world_batch,
            sequences=batch.sequences if has_cand_bv else None,
            frame_offsets=batch.frame_offsets if has_cand_bv else None,
            masks=batch.masks if has_cand_bv else None,
            transition_feat=batch.transition_feat if has_cand_bv else None,
            trans_valid=batch.trans_valid if has_cand_bv else None,
            force_gate=True,
        )

        if batch.branch_supervision_mask is not None:
            keep = torch.as_tensor(batch.branch_supervision_mask, dtype=torch.bool, device=device).reshape(-1)
        elif batch.abstained is not None:
            keep = ~torch.as_tensor(batch.abstained, dtype=torch.bool, device=device).reshape(-1)
        else:
            keep = torch.ones(b, dtype=torch.bool, device=device)
        keep_np = keep.detach().cpu().numpy()

        # 1) 帧级双分支价值头校准、熵下界差、Brier、相关系数与双侧有效方向一致性。
        if has_frame_bv:
            vp_l = out.plan.v_pass_logit.detach().float().cpu().numpy().astype(np.float64)
            vd_l = out.plan.v_disrupt_logit.detach().float().cpu().numpy().astype(np.float64)
            vp_p = 1.0 / (1.0 + np.exp(-np.clip(vp_l, -40.0, 40.0)))
            vd_p = 1.0 / (1.0 + np.exp(-np.clip(vd_l, -40.0, 40.0)))

            if batch.v_branch_mask is not None:
                bm = torch.as_tensor(batch.v_branch_mask, dtype=torch.float32).detach().cpu().numpy()
                m0 = (bm[:, 0] > 0.5) & keep_np
                m1 = (bm[:, 1] > 0.5) & keep_np
            else:
                m0 = keep_np if batch.v_pass_targets is not None else np.zeros(b, dtype=np.bool_)
                m1 = keep_np if batch.v_disrupt_targets is not None else np.zeros(b, dtype=np.bool_)

            vp_t = (
                torch.as_tensor(batch.v_pass_targets, dtype=torch.float32).detach().cpu().numpy().astype(np.float64)
                if batch.v_pass_targets is not None
                else None
            )
            vd_t = (
                torch.as_tensor(batch.v_disrupt_targets, dtype=torch.float32).detach().cpu().numpy().astype(np.float64)
                if batch.v_disrupt_targets is not None
                else None
            )
            if vp_t is not None:
                v0 = m0 & np.isfinite(vp_t)
                if np.any(v0):
                    bv_logits.append(vp_l[v0])
                    bv_probs.append(vp_p[v0])
                    bv_targets.append(np.clip(vp_t[v0], 0.0, 1.0))
            else:
                v0 = np.zeros(b, dtype=np.bool_)
            if vd_t is not None:
                v1 = m1 & np.isfinite(vd_t)
                if np.any(v1):
                    bv_logits.append(vd_l[v1])
                    bv_probs.append(vd_p[v1])
                    bv_targets.append(np.clip(vd_t[v1], 0.0, 1.0))
            else:
                v1 = np.zeros(b, dtype=np.bool_)

            both = v0 & v1
            both_idx = np.flatnonzero(both)
            both_valid_frames += int(both_idx.size)
            if both_idx.size > 0 and vp_t is not None and vd_t is not None:
                for fi in both_idx:
                    t_diff = float(np.clip(vp_t[fi], 0.0, 1.0) - np.clip(vd_t[fi], 0.0, 1.0))
                    if abs(t_diff) <= 1e-6:
                        continue
                    p_diff = float(vp_p[fi] - vd_p[fi])
                    sign_eval_frames += 1
                    if t_diff * p_diff > 0.0:
                        sign_correct_frames += 1

        # 2) 候选条件化分支估值同帧成对排序一致率（仅在推理对齐的 `eval_mask` 且有教师监督的候选间比对）。
        if has_cand_bv and out.cand_branch is not None and out.base_scores is not None:
            cb = out.cand_branch
            k = int(cb.q_branch.numel())
            ev_np = cb.eval_mask.detach().cpu().numpy()
            pred_q = cb.q_branch.detach().float().cpu().numpy().astype(np.float64)
            frames_np = out.base_scores.frames.detach().cpu().numpy()
            keep_cand = keep_np[frames_np] & ev_np

            if batch.cand_branch_masks is not None:
                cm = torch.as_tensor(batch.cand_branch_masks, dtype=torch.float32).detach().cpu().numpy()
                if cm.ndim == 2 and cm.shape[1] == 3:
                    m_p, m_vp, m_vd = cm[:, 0] > 0.5, cm[:, 1] > 0.5, cm[:, 2] > 0.5
                elif cm.ndim == 2 and cm.shape[1] == 2:
                    m_vp, m_vd = cm[:, 0] > 0.5, cm[:, 1] > 0.5
                    m_p = m_vp | m_vd
                else:
                    mf = cm.reshape(-1) > 0.5
                    m_p, m_vp, m_vd = mf, mf, mf
            else:
                m_p = np.ones(k, dtype=np.bool_)
                m_vp = np.ones(k, dtype=np.bool_)
                m_vd = np.ones(k, dtype=np.bool_)

            cp_t = (
                torch.as_tensor(batch.cand_p_disrupt_targets, dtype=torch.float32)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
                if batch.cand_p_disrupt_targets is not None
                else np.zeros(k, dtype=np.float64)
            )
            cvp_t = (
                torch.as_tensor(batch.cand_v_pass_targets, dtype=torch.float32)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
                if batch.cand_v_pass_targets is not None
                else np.full(k, np.nan, dtype=np.float64)
            )
            cvd_t = (
                torch.as_tensor(batch.cand_v_disrupt_targets, dtype=torch.float32)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
                if batch.cand_v_disrupt_targets is not None
                else np.full(k, np.nan, dtype=np.float64)
            )

            offsets = np.asarray(batch.frame_offsets, dtype=np.int64)
            for i in range(b):
                a, z = int(offsets[i]), int(offsets[i + 1])
                scored: list[tuple[float, float]] = []
                for c in range(a, z):
                    if not bool(keep_cand[c]):
                        continue
                    has_vp = bool(m_vp[c]) and math.isfinite(float(cvp_t[c]))
                    has_vd = bool(m_vd[c]) and math.isfinite(float(cvd_t[c]))
                    if has_vp and has_vd:
                        p_d = (
                            float(np.clip(cp_t[c], 0.0, 1.0))
                            if (bool(m_p[c]) and math.isfinite(float(cp_t[c])))
                            else 0.5
                        )
                        q_t = (1.0 - p_d) * float(np.clip(cvp_t[c], 0.0, 1.0)) + p_d * float(
                            np.clip(cvd_t[c], 0.0, 1.0)
                        )
                    elif has_vp:
                        q_t = float(np.clip(cvp_t[c], 0.0, 1.0))
                    elif has_vd:
                        q_t = float(np.clip(cvd_t[c], 0.0, 1.0))
                    else:
                        continue
                    scored.append((float(pred_q[c]), q_t))
                for u in range(len(scored)):
                    for v in range(u + 1, len(scored)):
                        t_diff = scored[u][1] - scored[v][1]
                        if abs(t_diff) <= 1e-6:
                            continue
                        cand_ranking_pairs += 1
                        if (scored[u][0] - scored[v][0]) * t_diff > 0.0:
                            cand_ranking_correct += 1

    num_entries = int(sum(arr.size for arr in bv_targets))
    val_bce: float | None = None
    val_entropy_floor: float | None = None
    val_bce_gap: float | None = None
    val_brier: float | None = None
    val_pearson: float | None = None
    if num_entries > 0:
        z_all = np.concatenate(bv_logits, axis=0)
        p_all = np.concatenate(bv_probs, axis=0)
        y_all = np.concatenate(bv_targets, axis=0)
        # 严格 FP64 计算 softplus(z) - z*y 与二元熵下界 H(y)，数学上保证 BCE - H(y) = KL(y || p) >= 0。
        bce_vec = np.logaddexp(0.0, z_all) - z_all * y_all
        ent_vec = np.zeros_like(y_all)
        interior = (y_all > 0.0) & (y_all < 1.0)
        yi = y_all[interior]
        ent_vec[interior] = -(yi * np.log(yi) + (1.0 - yi) * np.log(1.0 - yi))
        val_bce = float(bce_vec.mean())
        val_entropy_floor = float(ent_vec.mean())
        val_bce_gap = float(max(0.0, val_bce - val_entropy_floor))
        val_brier = float(np.mean(np.square(p_all - y_all)))
        if num_entries >= 2:
            p_std = float(np.std(p_all))
            y_std = float(np.std(y_all))
            if p_std > 1e-12 and y_std > 1e-12:
                corr = float(np.corrcoef(p_all, y_all)[0, 1])
                if math.isfinite(corr):
                    val_pearson = corr

    cand_acc = (float(cand_ranking_correct) / float(cand_ranking_pairs)) if cand_ranking_pairs > 0 else None
    sign_acc = (float(sign_correct_frames) / float(sign_eval_frames)) if sign_eval_frames > 0 else None
    return {
        "val_branch_bce": val_bce,
        "val_branch_bce_entropy_floor": val_entropy_floor,
        "val_branch_bce_gap": val_bce_gap,
        "val_branch_brier": val_brier,
        "val_branch_pearson_corr": val_pearson,
        "cand_value_ranking_acc": cand_acc,
        "pass_minus_disrupt_sign_acc": sign_acc,
        "both_branches_valid_frames": both_valid_frames,
        "pass_minus_disrupt_evaluated_frames": sign_eval_frames,
        "num_branch_value_entries": num_entries,
        "cand_ranking_pairs": cand_ranking_pairs,
    }


def normalized_read_entropy(opp_threat_probs: Tensor) -> Tensor:
    """计算 10 维独立伯努利读牌概率的帧级归一化二元熵（范围 `[0, 1]`）

    Args:
        opp_threat_probs: 10 维威胁概率 `[B, 10]`。

    Returns:
        每帧归一化读牌熵 `[B]`，`1.0` 表示全 0.5 最大不确定度。
    """
    p = opp_threat_probs.float().clamp(1e-6, 1.0 - 1e-6)
    ent = -(p * p.log() + (1.0 - p) * (1.0 - p).log()) / math.log(2.0)
    return ent.mean(dim=-1)


def compute_anti_hallucination_penalty(
    output: CoTForwardOutput,
    *,
    abstained: Tensor | None,
    read_entropy_threshold: float,
    abstained_residual_weight: float,
    include_plan_summary_anchor: bool = False,
    use_read_entropy: bool = True,
) -> Tensor:
    """计算不确定度感知反幻觉正则项：高读牌熵或 `abstained=True` 时强压残差幅值

    Args:
        output: 思维链前向输出。
        abstained: 可选弃权帧布尔掩码 `[B]`。
        read_entropy_threshold: 归一化读牌熵起惩阈值。
        abstained_residual_weight: 弃权帧额外抑制倍率。
        include_plan_summary_anchor: Stage B 适配层冻结期间对浅树隐态施加轻幅值锚定。
        use_read_entropy: 是否计入 10 维读牌二元熵惩罚（Arm B `plain_residual` 无读牌头时置 `False`）。

    Returns:
        标量反幻觉惩罚损失。
    """
    device = output.v_pub_logit_final.device
    b = output.v_pub_logit_final.size(0)
    if use_read_entropy:
        ent = normalized_read_entropy(output.opp_threat_probs.detach())
        denom = max(1e-4, 1.0 - read_entropy_threshold)
        excess = F.relu(ent - read_entropy_threshold) / denom
    else:
        excess = torch.zeros(b, dtype=torch.float32, device=device)
    if abstained is not None:
        abs_f = torch.as_tensor(abstained, dtype=torch.float32, device=device).reshape(b)
        frame_weight = excess + abstained_residual_weight * abs_f
    else:
        frame_weight = excess

    penalty = torch.zeros((), dtype=torch.float32, device=device)
    if output.delta_cot is not None and output.base_scores is not None:
        cand_w = frame_weight.index_select(0, output.base_scores.frames)
        penalty = penalty + (cand_w * output.delta_cot.float().square()).mean()
    penalty = penalty + (frame_weight * output.v_cot_delta.float().square()).mean()
    if include_plan_summary_anchor:
        slot_norm2 = output.plan.slot_hidden.float().square().mean(dim=(-1, -2))
        penalty = penalty + 0.05 * (frame_weight * slot_norm2).mean()
    return penalty


def compute_kl_to_base(output: CoTForwardOutput) -> Tensor:
    """计算思维链最终动作分布相对冻结底座策略的精确帧均值前向 KL

    Args:
        output: 包含 `log_pi_final` 与 `base_scores` 的思维链前向输出。

    Returns:
        非负标量 `mean_b KL(pi_final || pi_base)`。
    """
    if output.log_pi_final is None or output.base_scores is None:
        return torch.zeros((), dtype=torch.float32, device=output.v_pub_logit_final.device)
    lp_cot = output.log_pi_final.float()
    lp_base = output.base_scores.log_pi.detach().float()
    terms = lp_cot.exp() * (lp_cot - lp_base)
    per_frame = terms.new_zeros(output.base_scores.num_frames).index_add(0, output.base_scores.frames, terms)
    return per_frame.clamp_min(0.0).mean()


def _cot_state_dict(wrapper: BeliefPlanCoTWrapper) -> dict[str, Tensor]:
    """仅提取 V8.5 思维链旁路张量，严格排除底层 `base_model.*` 权重"""
    return {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in wrapper.state_dict().items()
        if not name.startswith("base_model.")
    }


def save_cot_adapter(
    path: str | Path,
    wrapper: BeliefPlanCoTWrapper,
    *,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """仅原子持久化 V8.5 思维链旁路权重（绝不修改或覆写底座 `.safetensors`）

    Args:
        path: 目标 `.safetensors` 旁路文件路径。
        wrapper: 待保存旁路参数的 `BeliefPlanCoTWrapper`。
        extra_metadata: 可选附加训练谱系或指标元数据。

    Returns:
        落盘后的目标路径。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tensors = _cot_state_dict(wrapper)
    cfg = wrapper.base_model.config
    metadata = {
        "format_version": COT_ADAPTER_FORMAT_VERSION,
        "base_d_model": str(cfg.d_model),
        "base_nhead": str(cfg.nhead),
        "base_transition_dim": str(cfg.transition_dim),
        "cot_config_json": json.dumps(asdict(wrapper.cot_config), sort_keys=True, ensure_ascii=False),
    }
    if extra_metadata is not None:
        metadata["extra_meta_json"] = json.dumps(dict(extra_metadata), sort_keys=True, ensure_ascii=False)

    fd, tmp_name = tempfile.mkstemp(prefix=".cot_adapter_", suffix=".tmp", dir=str(target.parent))
    os.close(fd)
    try:
        save_file(tensors, tmp_name, metadata=metadata)
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise
    return target


def load_cot_adapter(
    path: str | Path,
    wrapper: BeliefPlanCoTWrapper,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """校验元数据兼容性并安全恢复纯 CoT 旁路权重，保持底座 `V4Model` 逐位不动

    Args:
        path: 已保存的 CoT 旁路 `.safetensors` 文件路径。
        wrapper: 目标 `BeliefPlanCoTWrapper` 实例。
        strict: 是否要求旁路键名 100% 精确匹配。

    Returns:
        解析后的元数据字典。

    Raises:
        ValueError: 格式版本、底座维度不匹配，或文件非法包含 `base_model.` 键。
    """
    src = Path(path)
    with safe_open(str(src), framework="pt", device="cpu") as reader:
        meta = dict(reader.metadata() or {})
    if meta.get("format_version") != COT_ADAPTER_FORMAT_VERSION:
        raise ValueError(f"unsupported CoT adapter format_version: {meta.get('format_version')!r}")
    cfg = wrapper.base_model.config
    if int(meta.get("base_d_model", -1)) != cfg.d_model or int(meta.get("base_nhead", -1)) != cfg.nhead:
        raise ValueError(
            f"CoT adapter base geometry mismatch: expected d={cfg.d_model}/h={cfg.nhead}, "
            f"got d={meta.get('base_d_model')}/h={meta.get('base_nhead')}"
        )
    if "cot_config_json" in meta:
        saved_cot = json.loads(meta["cot_config_json"])
        saved_gate = GateConfig(**saved_cot.pop("gate"))
        expected_cot = CoTConfig(**saved_cot, gate=saved_gate)
        if (
            expected_cot.plan_layers != wrapper.cot_config.plan_layers
            or expected_cot.rerank_hidden_dim != wrapper.cot_config.rerank_hidden_dim
            or expected_cot.value_hidden_dim != wrapper.cot_config.value_hidden_dim
            or expected_cot.ablation_mode != wrapper.cot_config.ablation_mode
            or expected_cot.use_branch_q_in_rerank != wrapper.cot_config.use_branch_q_in_rerank
        ):
            raise ValueError("CoT adapter architecture dimensions or ablation_mode disagree with target wrapper")

    loaded = load_file(str(src), device="cpu")
    if any(k.startswith("base_model.") for k in loaded):
        raise ValueError("CoT adapter file must not contain base_model.* weights")

    expected_keys = set(_cot_state_dict(wrapper).keys())
    loaded_keys = set(loaded.keys())
    if strict and expected_keys != loaded_keys:
        missing = sorted(expected_keys - loaded_keys)
        extra = sorted(loaded_keys - expected_keys)
        raise ValueError(f"CoT adapter key mismatch: missing={missing}, unexpected={extra}")

    # 仅原位覆写旁路子模块权重，绝不触碰 base_model 参数。
    full_state = wrapper.state_dict()
    for name, tensor in loaded.items():
        if name in full_state:
            full_state[name].copy_(tensor.to(device=full_state[name].device, dtype=full_state[name].dtype))

    out: dict[str, Any] = {"format_version": meta["format_version"], "metadata": meta}
    if "extra_meta_json" in meta:
        out["extra_metadata"] = json.loads(meta["extra_meta_json"])
    return out


def _i64_tensor_to_u64(tensor: Tensor) -> np.ndarray:
    """将 `.pt` 分片中保存的 `int64` 位视图张量无损还原为 `uint64` 数组"""
    arr = np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np.int64)
    return arr.view(np.uint64).copy()


def _deserialize_shard_token_batch(data: Mapping[str, Any], device: torch.device) -> TokenBatch:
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


def _deserialize_shard_cot_batch(data: Mapping[str, Any], device: torch.device) -> CoTBatch:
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
        groups=tuple(_deserialize_shard_token_batch(g, device) for g in wb_raw["groups"]),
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
        plan_ptr_mask=_mv_opt(data, "plan_ptr_mask"),
        v_pass_targets=_mv_opt(data, "v_pass_targets"),
        v_disrupt_targets=_mv_opt(data, "v_disrupt_targets"),
        v_branch_mask=_mv_opt(data, "v_branch_mask"),
        cand_p_disrupt_targets=_mv_opt(data, "cand_p_disrupt_targets"),
        cand_v_pass_targets=_mv_opt(data, "cand_v_pass_targets"),
        cand_v_disrupt_targets=_mv_opt(data, "cand_v_disrupt_targets"),
        cand_branch_masks=_mv_opt(data, "cand_branch_masks"),
        action_supervision_mask=_mv_opt(data, "action_supervision_mask"),
        unique_root_plan_mask=_mv_opt(data, "unique_root_plan_mask"),
        branch_supervision_mask=_mv_opt(data, "branch_supervision_mask"),
        opp_read_mask=_mv_opt(data, "opp_read_mask"),
    )


def _load_cot_shard_batches(
    path: Path,
    device: torch.device,
    *,
    allow_legacy_v1: bool = False,
) -> list[CoTBatch]:
    """在 `common` 层安全加载单个 `cot_v8_dataset_snapshot.v2` `.pt` 分片（默认拒收旧版 v1 防脏数据混用）"""
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError("CoT shard snapshot payload must be a mapping")
    fmt = payload.get("format_version")
    allowed = (
        {COT_SHARD_SNAPSHOT_VERSION, COT_LEGACY_SHARD_SNAPSHOT_VERSION}
        if allow_legacy_v1
        else {COT_SHARD_SNAPSHOT_VERSION}
    )
    if fmt not in allowed:
        raise ValueError(f"unsupported CoT shard snapshot format_version: {fmt!r}")
    raw_batches = payload.get("train_batches")
    if not raw_batches:
        raw_batches = payload.get("batches") or []
    return [_deserialize_shard_cot_batch(item, device) for item in raw_batches]


def compute_flip_quality_from_probs(
    base_log_pi: Tensor | np.ndarray,
    cot_log_pi: Tensor | np.ndarray,
    referee_act_probs: Tensor | np.ndarray,
    frame_offsets: np.ndarray,
    *,
    abstained: Tensor | np.ndarray | None = None,
) -> dict[str, float | int]:
    """根据独立搜索教师/裁判动作分布核算改对率、改错率与净纠错增益

    Args:
        base_log_pi: 底座策略动作对数概率 `[K]`。
        cot_log_pi: 思维链策略动作对数概率 `[K]`。
        referee_act_probs: 独立裁判或搜索教师动作分布 `[K]`（最大值集合视为最优动作）。
        frame_offsets: 帧到候选偏移 `[B + 1]`。
        abstained: 可选弃权帧布尔掩码 `[B]`，弃权帧自动跳过。

    Returns:
        含 `num_teacher_frames`、`base_right_frames`、`base_wrong_frames`、`cot_right_frames`、
        `correct_flips`、`harmful_flips`、`base_top1_acc`、`cot_top1_acc`、`correct_flip_rate`、
        `harmful_flip_rate`、`net_flip_gain`、`conditional_fix_rate`、`conditional_break_rate` 的字典。
    """
    lp_base = (
        base_log_pi.detach().float().cpu().numpy()
        if isinstance(base_log_pi, Tensor)
        else np.asarray(base_log_pi, dtype=np.float32)
    )
    lp_cot = (
        cot_log_pi.detach().float().cpu().numpy()
        if isinstance(cot_log_pi, Tensor)
        else np.asarray(cot_log_pi, dtype=np.float32)
    )
    ref_np = (
        referee_act_probs.detach().float().cpu().numpy()
        if isinstance(referee_act_probs, Tensor)
        else np.asarray(referee_act_probs, dtype=np.float32)
    )
    offsets = np.asarray(frame_offsets, dtype=np.int64)
    b = len(offsets) - 1
    if abstained is not None:
        abs_np = (
            abstained.detach().bool().cpu().numpy()
            if isinstance(abstained, Tensor)
            else np.asarray(abstained, dtype=np.bool_)
        )
    else:
        abs_np = np.zeros(b, dtype=np.bool_)

    num_teacher = 0
    base_right = 0
    base_wrong = 0
    cot_right = 0
    correct_flips = 0
    harmful_flips = 0
    for i in range(b):
        if bool(abs_np[i]):
            continue
        a, z = int(offsets[i]), int(offsets[i + 1])
        if z - a <= 1:
            continue
        t_seg = ref_np[a:z]
        max_t = float(t_seg.max())
        if max_t <= 0.0:
            continue
        num_teacher += 1
        is_best = t_seg >= (max_t - 1e-6)
        b_ok = bool(is_best[int(np.argmax(lp_base[a:z]))])
        c_ok = bool(is_best[int(np.argmax(lp_cot[a:z]))])
        if c_ok:
            cot_right += 1
        if b_ok:
            base_right += 1
            if not c_ok:
                harmful_flips += 1
        else:
            base_wrong += 1
            if c_ok:
                correct_flips += 1

    denom = float(num_teacher) if num_teacher > 0 else 1.0
    c_rate = (correct_flips / denom) if num_teacher > 0 else 0.0
    h_rate = (harmful_flips / denom) if num_teacher > 0 else 0.0
    return {
        "num_teacher_frames": num_teacher,
        "base_right_frames": base_right,
        "base_wrong_frames": base_wrong,
        "cot_right_frames": cot_right,
        "correct_flips": correct_flips,
        "harmful_flips": harmful_flips,
        "base_top1_acc": (base_right / denom) if num_teacher > 0 else 0.0,
        "cot_top1_acc": (cot_right / denom) if num_teacher > 0 else 0.0,
        "correct_flip_rate": c_rate,
        "harmful_flip_rate": h_rate,
        "net_flip_gain": c_rate - h_rate,
        "conditional_fix_rate": (correct_flips / float(base_wrong)) if base_wrong > 0 else 0.0,
        "conditional_break_rate": (harmful_flips / float(base_right)) if base_right > 0 else 0.0,
    }


def _legal_root_plan_pairs(
    sequences: PackedPaths,
    frame_offsets: np.ndarray,
    num_frames: int,
    n_tokens: int,
) -> list[set[tuple[int, int]]]:
    """将每帧所有合法规范路径映射到 `ROOT_STEP` 允许匹配的 `(PlanVerb, ptr)` 集合"""
    symbols = np.asarray(sequences["symbols"], dtype=np.int64)
    path_offsets = _offsets(sequences["offsets"], len(symbols))
    f_offsets = _offsets(frame_offsets, len(path_offsets) - 1, num_frames)
    per_frame: list[set[tuple[int, int]]] = []
    for i in range(num_frames):
        pairs: set[tuple[int, int]] = set()
        a, z = int(f_offsets[i]), int(f_offsets[i + 1])
        for p_idx in range(a, z):
            s0 = int(path_offsets[p_idx])
            s1 = int(path_offsets[p_idx + 1])
            wire_verb = 0
            first_ptr = n_tokens
            for pos in range(s0, s1):
                kind = int(symbols[pos, 0])
                val = int(symbols[pos, 1])
                if kind == 0 and wire_verb == 0:
                    wire_verb = val
                elif kind == 1 and first_ptr == n_tokens:
                    first_ptr = val
            mapped = map_wire_verb_to_plan_verb(wire_verb)
            if mapped is None:
                continue
            if mapped == PlanVerb.HOLD_DEFEND:
                pairs.add((int(PlanVerb.HOLD_DEFEND), n_tokens))
                pairs.add((int(PlanVerb.END_PLAN), n_tokens))
            elif mapped in (PlanVerb.PASS_BAIT, PlanVerb.END_PLAN):
                pairs.add((int(mapped), n_tokens))
            else:
                pairs.add((int(mapped), first_ptr))
        per_frame.append(pairs)
    return per_frame


def _restore_cot_snapshot(wrapper: BeliefPlanCoTWrapper, snapshot: Mapping[str, Tensor]) -> None:
    """将缓存的纯 CoT 旁路参数快照原地恢复至 `wrapper`，绝不触碰 `base_model`"""
    full_state = wrapper.state_dict()
    with torch.no_grad():
        for name, tensor in snapshot.items():
            if not name.startswith("base_model.") and name in full_state:
                full_state[name].copy_(tensor.to(device=full_state[name].device, dtype=full_state[name].dtype))


class CoTTrainer:
    """V8.5 三阶段零漂移渐进训练编排器

    严格固定底层 `base_model` 权重，依次编排：
    - Stage A：读牌与姿态预热（`DiscreteWindowResidual + mode_emb + OppReadHead + StanceBudgetHead`）；
    - Stage B：2 层条件浅树分支规划 + `[OPP_READ]` 余弦退火 Scheduled Sampling（`1.0 -> 0.0`）+ 反幻觉正则；
    - Stage C：解锁 `CoTRerankAdapter` 与 `CoTValueAdapter` 联合微调 + 在线 V8.1 反事实忠实度与 KL-to-base 护栏。

    Args:
        wrapper: 待训练的 `BeliefPlanCoTWrapper`。
        config: 三阶段训练与护栏配置。
    """

    def __init__(self, wrapper: BeliefPlanCoTWrapper, config: CoTTrainConfig | None = None):
        self.wrapper = wrapper
        self.config = config or CoTTrainConfig()
        self._rng = torch.Generator(device="cpu").manual_seed(self.config.seed)

    def _set_stage_trainable(self, stage: str) -> list[dict[str, Any]]:
        """按阶段与消融模式精确冻结或解锁模块，并构建优化器参数组（底座始终冻结）"""
        w = self.wrapper
        ablation = w.cot_config.ablation_mode
        for param in w.parameters():
            param.requires_grad_(False)

        def _non_null(*mods: nn.Module | None) -> tuple[nn.Module, ...]:
            return tuple(m for m in mods if m is not None)

        adapter_mods = (w.cot_rerank, w.cot_value)

        if ablation == "plain_residual":
            if stage in ("A", "B"):
                return []
            if stage == "C":
                backbone_mods = _non_null(w.window_residual, w.mode_emb, w.plain_residual)
                for mod in (*backbone_mods, *adapter_mods):
                    mod.requires_grad_(True)
                return [
                    {"params": [p for m in backbone_mods for p in m.parameters()], "lr": self.config.stage_c_lr},
                    {
                        "params": [p for m in adapter_mods for p in m.parameters()],
                        "lr": self.config.stage_c_lr * self.config.adapter_lr_mult,
                    },
                ]
            raise ValueError(f"unsupported training stage: {stage!r}")

        if stage == "A":
            if ablation == "read_rerank":
                stage_a_mods = _non_null(w.window_residual, w.opp_read)
            else:
                stage_a_mods = _non_null(w.window_residual, w.mode_emb, w.opp_read, w.stance_budget)
            for mod in stage_a_mods:
                mod.requires_grad_(True)
            params = [p for mod in stage_a_mods for p in mod.parameters()]
            return [{"params": params, "lr": self.config.stage_a_lr}]

        if stage == "B":
            if ablation != "full_tree":
                return []
            stage_b_mods = _non_null(
                w.window_residual,
                w.mode_emb,
                w.opp_read,
                w.stance_budget,
                w.branch_plan,
                w.cot_summary,
                w.branch_val_proj,
                w.cand_branch_eval,
            )
            for mod in stage_b_mods:
                mod.requires_grad_(True)
            params = [p for mod in stage_b_mods for p in mod.parameters()]
            return [{"params": params, "lr": self.config.stage_b_lr}]

        if stage == "C":
            read_mods = _non_null(w.window_residual, w.opp_read)
            plan_mods = _non_null(
                w.mode_emb,
                w.stance_budget,
                w.branch_plan,
                w.cot_summary,
                w.branch_val_proj,
                w.cand_branch_eval,
            )
            for mod in (*plan_mods, *adapter_mods):
                mod.requires_grad_(True)
            groups: list[dict[str, Any]] = []
            if self.config.stage_c_read_lr_mult > 0.0 and read_mods:
                for mod in read_mods:
                    mod.requires_grad_(True)
                read_params = [p for mod in read_mods for p in mod.parameters()]
                groups.append({"params": read_params, "lr": self.config.stage_c_lr * self.config.stage_c_read_lr_mult})
            if plan_mods:
                plan_params = [p for mod in plan_mods for p in mod.parameters()]
                groups.append({"params": plan_params, "lr": self.config.stage_c_lr})
            adapter_params = [p for mod in adapter_mods for p in mod.parameters()]
            groups.append({"params": adapter_params, "lr": self.config.stage_c_lr * self.config.adapter_lr_mult})
            return groups
        raise ValueError(f"unsupported training stage: {stage!r}")

    @torch.no_grad()
    def verify_step0_zero_drift(self, batch: CoTBatch) -> bool:
        """在开训前自检第 0 步 `log_pi_final` 与 `v_pub_logit_final` 相对底座 `V4Model` 逐位零漂移

        Args:
            batch: 含动作枚举与可选 `trans28` 的公开验证小批。

        Returns:
            两者最大绝对误差均严格等于 `0.0` 时返回 `True`。
        """
        self.wrapper.eval()
        base = self.wrapper.base_model
        base.eval()
        ref_world = base.encode(batch.world_batch)
        rerank_kwargs: dict[str, Any] = {}
        if base.decoder.reranker is not None and (batch.transition_feat is not None or batch.trans_valid is not None):
            rerank_kwargs["transition_feat"] = batch.transition_feat
            rerank_kwargs["trans_valid"] = batch.trans_valid
        ref_scores = base.score_actions(
            batch.world_batch,
            batch.sequences,
            batch.frame_offsets,
            batch.masks,
            **rerank_kwargs,
        )
        out = self.wrapper(
            batch.world_batch,
            sequences=batch.sequences,
            frame_offsets=batch.frame_offsets,
            masks=batch.masks,
            transition_feat=batch.transition_feat,
            trans_valid=batch.trans_valid,
            force_gate=True,
        )
        assert out.log_pi_final is not None
        pi_diff = float((out.log_pi_final - ref_scores.log_pi).abs().max().item())
        val_diff = float((out.v_pub_logit_final - ref_world.v_pub_logit).abs().max().item())
        return pi_diff == 0.0 and val_diff == 0.0

    def _scheduled_opp_read_input(
        self,
        batch: CoTBatch,
        p_tf: float,
    ) -> Tensor | None:
        """构造 `[OPP_READ]` 的 Scheduled Sampling 混合概率向量（支持 `1.0 -> 0.0` 平滑切换）"""
        if self.wrapper.opp_read is None or batch.opp_threat_targets is None or p_tf <= 0.0:
            return None
        device = batch.world_batch.valid.device
        tgt = torch.as_tensor(batch.opp_threat_targets, dtype=torch.float32, device=device).clamp(0.0, 1.0)
        if p_tf >= 1.0:
            return tgt
        # 在 [0, 1) 之间按帧混合真值与当前模型自预测读牌概率（保留预测支路梯度）。
        with torch.no_grad():
            base_world = self.wrapper.base_model.encode(batch.world_batch)
            global_rows, _ = extract_frame_headers(batch.world_batch)
        h_cot = self.wrapper.window_residual(base_world.h.detach(), global_rows)
        pred_logits, _ = self.wrapper.opp_read(h_cot, base_world.valid)
        pred_probs = pred_logits.sigmoid()
        b = tgt.size(0)
        rand = torch.rand(b, generator=self._rng).to(device=device)
        use_tf = (rand < p_tf).unsqueeze(-1)
        return torch.where(use_tf, tgt, pred_probs)

    def _resolve_supervision_masks(
        self,
        batch: CoTBatch,
        device: torch.device,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        """解析三独立监督掩码 `(action_keep, plan_keep, branch_keep, anti_abstained)`，缺省回退 `~abstained`"""
        fallback_keep = (
            ~torch.as_tensor(batch.abstained, dtype=torch.bool, device=device).reshape(-1)
            if batch.abstained is not None
            else None
        )
        action_keep = (
            torch.as_tensor(batch.action_supervision_mask, dtype=torch.bool, device=device).reshape(-1)
            if batch.action_supervision_mask is not None
            else fallback_keep
        )
        plan_keep = (
            torch.as_tensor(batch.unique_root_plan_mask, dtype=torch.bool, device=device).reshape(-1)
            if batch.unique_root_plan_mask is not None
            else fallback_keep
        )
        branch_keep = (
            torch.as_tensor(batch.branch_supervision_mask, dtype=torch.bool, device=device).reshape(-1)
            if batch.branch_supervision_mask is not None
            else fallback_keep
        )
        anti_abstained = (~action_keep) if action_keep is not None else batch.abstained
        return action_keep, plan_keep, branch_keep, anti_abstained

    def _masked_act_probs(self, batch: CoTBatch, output: CoTForwardOutput) -> Tensor | None:
        """按 `action_supervision_mask`（缺省 `~abstained`）屏蔽非动作监督帧的教师概率"""
        if batch.act_teacher_probs is None or output.base_scores is None:
            return None
        device = output.v_pub_logit_final.device
        probs = torch.as_tensor(batch.act_teacher_probs, dtype=torch.float32, device=device)
        action_keep, _, _, _ = self._resolve_supervision_masks(batch, device)
        if action_keep is None:
            return probs
        keep_cand = action_keep.index_select(0, output.base_scores.frames)
        return probs.masked_fill(~keep_cand, 0.0)

    def _masked_abstained_targets(
        self,
        batch: CoTBatch,
        output: CoTForwardOutput,
        *,
        has_cand_targets: bool,
    ) -> dict[str, Tensor | None]:
        """按三独立监督掩码分别控制动作/胜率、唯一根规划/姿态/留费与分支价值监督，保留全帧读牌与非动作帧反幻觉"""
        device = output.v_pub_logit_final.device
        action_keep, plan_keep, branch_keep, anti_abstained = self._resolve_supervision_masks(batch, device)
        stance_t = batch.stance_targets
        reserve_t = batch.reserve_targets
        plan_step_m = batch.plan_step_mask
        plan_ptr_m = batch.plan_ptr_mask
        v_branch_m = batch.v_branch_mask
        cand_branch_m = batch.cand_branch_masks
        value_m: Tensor | None = action_keep.float() if action_keep is not None else None

        if plan_keep is not None:
            plan_keep_f = plan_keep.float()
            if stance_t is not None:
                s_raw = torch.as_tensor(stance_t, dtype=torch.long, device=device)
                stance_t = torch.where(plan_keep, s_raw, -100)
            if reserve_t is not None:
                r_raw = torch.as_tensor(reserve_t, dtype=torch.long, device=device)
                reserve_t = torch.where(plan_keep, r_raw, -100)
            if plan_step_m is not None:
                plan_step_m = torch.as_tensor(plan_step_m, dtype=torch.float32, device=device) * plan_keep_f.unsqueeze(
                    -1
                )
            elif batch.plan_verb_targets is not None:
                plan_step_m = plan_keep_f.unsqueeze(-1).expand(-1, output.plan.verb_logits.size(1)).clone()
            if plan_ptr_m is not None:
                plan_ptr_m = torch.as_tensor(plan_ptr_m, dtype=torch.float32, device=device) * plan_keep_f.unsqueeze(-1)

        if branch_keep is not None:
            branch_keep_f = branch_keep.float()
            if v_branch_m is not None:
                v_branch_m = torch.as_tensor(v_branch_m, dtype=torch.float32, device=device) * branch_keep_f.unsqueeze(
                    -1
                )
            elif batch.v_pass_targets is not None or batch.v_disrupt_targets is not None:
                v_branch_m = branch_keep_f.unsqueeze(-1).expand(-1, 2).clone()

            if output.base_scores is not None and has_cand_targets:
                keep_cand_f = branch_keep.index_select(0, output.base_scores.frames).float()
                if cand_branch_m is not None:
                    cm = torch.as_tensor(cand_branch_m, dtype=torch.float32, device=device)
                    cand_branch_m = cm * (keep_cand_f.unsqueeze(-1) if cm.ndim == 2 else keep_cand_f)
                else:
                    cand_branch_m = keep_cand_f.unsqueeze(-1).expand(-1, 3).clone()

        return {
            "stance_targets": stance_t,
            "reserve_targets": reserve_t,
            "plan_step_mask": plan_step_m,
            "plan_ptr_mask": plan_ptr_m,
            "v_branch_mask": v_branch_m,
            "cand_branch_masks": cand_branch_m,
            "value_mask": value_m,
            "action_keep": action_keep,
            "plan_keep": plan_keep,
            "anti_abstained": anti_abstained,
        }

    def _step_batch(
        self,
        stage: str,
        batch: CoTBatch,
        optimizer: torch.optim.Optimizer,
        trainable_params: list[nn.Parameter],
        p_tf: float,
    ) -> dict[str, float]:
        """执行单小批前向、阶段与消融定制损失计算、梯度裁剪与参数更新"""
        self.wrapper.train()
        self.wrapper.base_model.eval()
        ablation = self.wrapper.cot_config.ablation_mode
        if stage == "C" and self.config.stage_c_read_lr_mult == 0.0 and self.wrapper.opp_read is not None:
            # Stage C 冻结读牌头时关闭其 Dropout，保证下游规划与重排获得稳定读牌输入。
            self.wrapper.opp_read.eval()
            self.wrapper.window_residual.eval()
        optimizer.zero_grad(set_to_none=True)

        override_read = self._scheduled_opp_read_input(batch, p_tf) if stage == "B" else None
        effective_tf = p_tf if stage == "B" else 0.0
        has_read = ablation != "plain_residual"
        has_stance = ablation in ("read_stance_rerank", "full_tree")
        has_plan = ablation == "full_tree"
        has_cand_targets = has_plan and any(
            x is not None
            for x in (batch.cand_p_disrupt_targets, batch.cand_v_pass_targets, batch.cand_v_disrupt_targets)
        )
        include_actions = (stage == "C") or (stage == "B" and has_cand_targets)
        dev = batch.world_batch.valid.device
        extra_cand_eval_mask: Tensor | None = None
        if (
            not self.config.align_train_eval_candidate_selection
            and include_actions
            and has_cand_targets
            and batch.cand_branch_masks is not None
        ):
            cm = torch.as_tensor(batch.cand_branch_masks, dtype=torch.float32, device=dev)
            extra_cand_eval_mask = (cm.sum(dim=-1) > 0.0) if cm.ndim == 2 else (cm.reshape(-1) > 0.0)
        amp_enabled = bool(self.config.use_bf16 and dev.type == "cuda")

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            out = self.wrapper(
                batch.world_batch,
                sequences=batch.sequences if include_actions else None,
                frame_offsets=batch.frame_offsets if include_actions else None,
                masks=batch.masks if include_actions else None,
                transition_feat=batch.transition_feat if include_actions else None,
                trans_valid=batch.trans_valid if include_actions else None,
                override_opp_read=override_read,
                force_gate=self.config.force_gate_in_training,
                teacher_stance=batch.stance_targets if stage in ("A", "B") else None,
                teacher_reserve=batch.reserve_targets if stage in ("A", "B") else None,
                teacher_plan_verbs=batch.plan_verb_targets if stage == "B" else None,
                teacher_plan_ptrs=batch.plan_ptr_targets if stage == "B" else None,
                teacher_forcing_prob=effective_tf,
                detach_base_for_cot=True,
                extra_cand_eval_mask=extra_cand_eval_mask,
            )

        device = out.v_pub_logit_final.device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        loss_anti = zero
        loss_kl = zero
        loss_cf = zero
        masked = self._masked_abstained_targets(batch, out, has_cand_targets=has_cand_targets)

        if stage == "A":
            loss_main, metrics = compute_cot_losses(
                out,
                opp_threat_targets=batch.opp_threat_targets,
                opp_read_mask=batch.opp_read_mask,
                stance_targets=masked["stance_targets"] if has_stance else None,
                reserve_targets=masked["reserve_targets"] if has_stance else None,
                weights={
                    "opp_read": 1.0 if has_read else 0.0,
                    "stance": 0.6 if has_stance else 0.0,
                    "plan": 0.0,
                    "branch_value": 0.0,
                    "cand_branch": 0.0,
                    "act": 0.0,
                    "value": 0.0,
                    "delta_l2": 0.0,
                },
            )
            total = loss_main
        elif stage == "B":
            loss_main, metrics = compute_cot_losses(
                out,
                opp_threat_targets=batch.opp_threat_targets,
                opp_read_mask=batch.opp_read_mask,
                stance_targets=masked["stance_targets"],
                reserve_targets=masked["reserve_targets"],
                plan_verb_targets=batch.plan_verb_targets,
                plan_ptr_targets=batch.plan_ptr_targets,
                plan_step_mask=masked["plan_step_mask"],
                plan_ptr_mask=masked["plan_ptr_mask"],
                v_pass_targets=batch.v_pass_targets,
                v_disrupt_targets=batch.v_disrupt_targets,
                v_branch_mask=masked["v_branch_mask"],
                cand_p_disrupt_targets=batch.cand_p_disrupt_targets if has_cand_targets else None,
                cand_v_pass_targets=batch.cand_v_pass_targets if has_cand_targets else None,
                cand_v_disrupt_targets=batch.cand_v_disrupt_targets if has_cand_targets else None,
                cand_branch_masks=masked["cand_branch_masks"] if has_cand_targets else None,
                weights={
                    "opp_read": 0.5,
                    "stance": 0.5,
                    "plan": 1.0,
                    "branch_value": 0.4,
                    "cand_branch": 0.5 if has_cand_targets else 0.0,
                    "act": 0.0,
                    "value": 0.0,
                    "delta_l2": 0.0,
                },
            )
            loss_anti = compute_anti_hallucination_penalty(
                out,
                abstained=masked["anti_abstained"],
                read_entropy_threshold=self.config.read_entropy_threshold,
                abstained_residual_weight=self.config.abstained_residual_weight,
                include_plan_summary_anchor=True,
                use_read_entropy=has_read,
            )
            total = loss_main + self.config.anti_hallucination_weight * loss_anti
        else:
            # Stage C：联合微调 + 弃权屏蔽 + 反幻觉残差抑制 + KL-to-base 护栏 + 可选成对反事实监督。
            act_probs = self._masked_act_probs(batch, out)
            read_loss_w = 0.0 if (not has_read or self.config.stage_c_read_lr_mult == 0.0) else 0.3
            loss_main, metrics = compute_cot_losses(
                out,
                opp_threat_targets=batch.opp_threat_targets if has_read else None,
                opp_read_mask=batch.opp_read_mask if has_read else None,
                stance_targets=masked["stance_targets"] if has_stance else None,
                reserve_targets=masked["reserve_targets"] if has_stance else None,
                plan_verb_targets=batch.plan_verb_targets if has_plan else None,
                plan_ptr_targets=batch.plan_ptr_targets if has_plan else None,
                plan_step_mask=masked["plan_step_mask"] if has_plan else None,
                plan_ptr_mask=masked["plan_ptr_mask"] if has_plan else None,
                v_pass_targets=batch.v_pass_targets if has_plan else None,
                v_disrupt_targets=batch.v_disrupt_targets if has_plan else None,
                v_branch_mask=masked["v_branch_mask"] if has_plan else None,
                cand_p_disrupt_targets=batch.cand_p_disrupt_targets if has_cand_targets else None,
                cand_v_pass_targets=batch.cand_v_pass_targets if has_cand_targets else None,
                cand_v_disrupt_targets=batch.cand_v_disrupt_targets if has_cand_targets else None,
                cand_branch_masks=masked["cand_branch_masks"] if has_cand_targets else None,
                act_teacher_probs=act_probs,
                value_targets=batch.value_targets,
                value_mask=masked["value_mask"],
                weights={
                    "opp_read": read_loss_w,
                    "stance": 0.4 if has_stance else 0.0,
                    "plan": 0.6 if has_plan else 0.0,
                    "branch_value": 0.4 if has_plan else 0.0,
                    "cand_branch": 0.5 if has_cand_targets else 0.0,
                    "act": 1.0,
                    "value": 0.6,
                    "delta_l2": 1e-4,
                },
            )
            loss_anti = compute_anti_hallucination_penalty(
                out,
                abstained=masked["anti_abstained"],
                read_entropy_threshold=self.config.read_entropy_threshold,
                abstained_residual_weight=self.config.abstained_residual_weight,
                include_plan_summary_anchor=False,
                use_read_entropy=has_read,
            )
            loss_kl = compute_kl_to_base(out)
            total = (
                loss_main + self.config.anti_hallucination_weight * loss_anti + self.config.kl_to_base_weight * loss_kl
            )
            if has_read and batch.counterfactual_opp_read is not None and self.config.counterfactual_loss_weight > 0.0:
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    out_cf = self.wrapper(
                        batch.world_batch,
                        sequences=batch.sequences,
                        frame_offsets=batch.frame_offsets,
                        masks=batch.masks,
                        transition_feat=batch.transition_feat,
                        trans_valid=batch.trans_valid,
                        override_opp_read=batch.counterfactual_opp_read,
                        force_gate=self.config.force_gate_in_training,
                        detach_base_for_cot=True,
                    )
                cf_stance = batch.counterfactual_stance_targets
                cf_reserve = batch.counterfactual_reserve_targets
                cf_act = batch.counterfactual_act_probs
                plan_keep_cf = masked["plan_keep"]
                action_keep_cf = masked["action_keep"]
                if plan_keep_cf is not None:
                    if cf_stance is not None:
                        cf_stance = torch.where(
                            plan_keep_cf, torch.as_tensor(cf_stance, dtype=torch.long, device=device), -100
                        )
                    if cf_reserve is not None:
                        cf_reserve = torch.where(
                            plan_keep_cf, torch.as_tensor(cf_reserve, dtype=torch.long, device=device), -100
                        )
                if action_keep_cf is not None and cf_act is not None and out_cf.base_scores is not None:
                    keep_c_cf = action_keep_cf.index_select(0, out_cf.base_scores.frames)
                    cf_act = torch.as_tensor(cf_act, dtype=torch.float32, device=device).masked_fill(~keep_c_cf, 0.0)
                loss_cf_raw, _ = compute_cot_losses(
                    out_cf,
                    stance_targets=cf_stance if has_stance else None,
                    reserve_targets=cf_reserve if has_stance else None,
                    plan_verb_targets=batch.counterfactual_plan_verbs if has_plan else None,
                    plan_ptr_targets=batch.counterfactual_plan_ptrs if has_plan else None,
                    plan_step_mask=masked["plan_step_mask"] if has_plan else None,
                    plan_ptr_mask=masked["plan_ptr_mask"] if has_plan else None,
                    act_teacher_probs=cf_act,
                    value_targets=batch.counterfactual_value_targets,
                    value_mask=masked["value_mask"],
                    weights={
                        "opp_read": 0.0,
                        "stance": 0.6 if has_stance else 0.0,
                        "plan": 0.8 if has_plan else 0.0,
                        "branch_value": 0.0,
                        "cand_branch": 0.0,
                        "act": 1.0,
                        "value": 0.6,
                        "delta_l2": 1e-4,
                    },
                )
                loss_cf = loss_cf_raw
                total = total + self.config.counterfactual_loss_weight * loss_cf

        if total.requires_grad:
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, self.config.grad_clip)
            optimizer.step()

        return {
            "loss_total": float(total.detach().item()),
            "loss_opp_read": metrics["loss_opp_read"],
            "loss_stance": metrics["loss_stance"],
            "loss_plan": metrics["loss_plan"],
            "loss_plan_verb": metrics["loss_plan_verb"],
            "loss_plan_ptr": metrics["loss_plan_ptr"],
            "loss_branch_value": metrics["loss_branch_value"],
            "loss_cand_branch": metrics["loss_cand_branch"],
            "loss_act": metrics["loss_act"],
            "loss_value": metrics["loss_value"],
            "loss_anti_hallucination": float(loss_anti.detach().item()),
            "loss_kl_to_base": float(loss_kl.detach().item()),
            "loss_counterfactual": float(loss_cf.detach().item()),
        }

    @torch.no_grad()
    def evaluate_opp_read_auc_detailed(self, val_batches: Sequence[CoTBatch]) -> dict[str, Any]:
        """在留出验证批上按 `opp_read_mask` 核算诚实 10 维与 4 维核心 ROC-AUC 完整审计字典

        Args:
            val_batches: 留出验证小批序列。

        Returns:
            与 `compute_honest_opp_read_auc` 同结构的审计字典（无读牌头或空批次返回 0 帧空审计）。
        """
        if self.wrapper.opp_read is None:
            return {}
        self.wrapper.eval()
        all_probs: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        all_masks: list[np.ndarray] = []
        for batch in val_batches:
            if batch.opp_threat_targets is None:
                continue
            out = self.wrapper(batch.world_batch, force_gate=True)
            probs_np = out.opp_threat_logits.float().sigmoid().cpu().numpy()
            labels_np = torch.as_tensor(batch.opp_threat_targets, dtype=torch.float32).cpu().numpy()
            if batch.opp_read_mask is not None:
                mask_np = torch.as_tensor(batch.opp_read_mask, dtype=torch.float32).cpu().numpy()
            else:
                mask_np = np.ones_like(labels_np, dtype=np.float32)
            all_probs.append(probs_np)
            all_labels.append(labels_np)
            all_masks.append(mask_np)
        if not all_probs:
            return compute_honest_opp_read_auc(
                np.zeros((0, NUM_OPP_THREAT_DIMS), dtype=np.float64),
                np.zeros((0, NUM_OPP_THREAT_DIMS), dtype=np.float64),
            )
        return compute_honest_opp_read_auc(
            np.concatenate(all_probs, axis=0),
            np.concatenate(all_labels, axis=0),
            np.concatenate(all_masks, axis=0),
        )

    @torch.no_grad()
    def evaluate_opp_read_auc(self, val_batches: Sequence[CoTBatch]) -> tuple[float | None, dict[str, float | None]]:
        """在留出验证批上评估 10 维及 4 维核心读牌 ROC-AUC（严格遵循 `opp_read_mask`）

        Args:
            val_batches: 留出验证小批序列。

        Returns:
            `(core_mean_auc, per_dim_auc_dict)`。
        """
        detail = self.evaluate_opp_read_auc_detailed(val_batches)
        if not detail or detail.get("num_frames", 0) == 0:
            return None, {}
        return detail["core_auc_mean"], dict(detail["per_dim_auc"])

    @torch.no_grad()
    def evaluate_branch_value_diagnostics(self, eval_batches: Sequence[CoTBatch]) -> dict[str, Any]:
        """在验证小批上评估分支价值头的校准质量、软标签熵下界缺口、候选排序率与双侧方向一致率"""
        return evaluate_branch_value_diagnostics(self.wrapper, eval_batches)

    @torch.no_grad()
    def evaluate_online_counterfactual(self, eval_batches: Sequence[CoTBatch]) -> OnlineCounterfactualMetrics:
        """执行 Stage C 在线反事实忠实度篡改检测（全 0 vs 高危 1）并核算底座 KL 护栏

        Args:
            eval_batches: 评测小批序列。

        Returns:
            汇总全部评测帧的 `OnlineCounterfactualMetrics`。
        """
        self.wrapper.eval()
        total_frames = 0
        stance_changes = 0
        plan_changes = 0
        sp_changes = 0
        act_flips = 0
        tv_sum = 0.0
        val_shift_sum = 0.0
        kl_sum = 0.0

        for batch in eval_batches:
            b = batch.world_batch.valid.size(0)
            device = batch.world_batch.valid.device
            lo = torch.zeros((b, NUM_OPP_THREAT_DIMS), dtype=torch.float32, device=device)
            hi = torch.ones((b, NUM_OPP_THREAT_DIMS), dtype=torch.float32, device=device)

            out_nat = self.wrapper(
                batch.world_batch,
                sequences=batch.sequences,
                frame_offsets=batch.frame_offsets,
                masks=batch.masks,
                transition_feat=batch.transition_feat,
                trans_valid=batch.trans_valid,
                force_gate=True,
            )
            out_lo = self.wrapper(
                batch.world_batch,
                sequences=batch.sequences,
                frame_offsets=batch.frame_offsets,
                masks=batch.masks,
                transition_feat=batch.transition_feat,
                trans_valid=batch.trans_valid,
                override_opp_read=lo,
                force_gate=True,
            )
            out_hi = self.wrapper(
                batch.world_batch,
                sequences=batch.sequences,
                frame_offsets=batch.frame_offsets,
                masks=batch.masks,
                transition_feat=batch.transition_feat,
                trans_valid=batch.trans_valid,
                override_opp_read=hi,
                force_gate=True,
            )
            s_chg = (out_lo.stance_logits.argmax(-1) != out_hi.stance_logits.argmax(-1)) | (
                out_lo.reserve_logits.argmax(-1) != out_hi.reserve_logits.argmax(-1)
            )
            p_chg = (out_lo.plan.pred_verbs != out_hi.plan.pred_verbs).any(dim=-1) | (
                out_lo.plan.pred_ptrs != out_hi.plan.pred_ptrs
            ).any(dim=-1)
            sp_chg = s_chg | p_chg

            stance_changes += int(s_chg.sum().item())
            plan_changes += int(p_chg.sum().item())
            sp_changes += int(sp_chg.sum().item())
            val_shift_sum += float(
                (out_hi.v_pub_logit_final.float().sigmoid() - out_lo.v_pub_logit_final.float().sigmoid()).sum().item()
            )
            kl_sum += float(compute_kl_to_base(out_nat).item()) * b

            assert out_lo.log_pi_final is not None and out_hi.log_pi_final is not None
            offsets = np.asarray(batch.frame_offsets, dtype=np.int64)
            p_lo = out_lo.log_pi_final.float().exp().cpu().numpy()
            p_hi = out_hi.log_pi_final.float().exp().cpu().numpy()
            for i in range(b):
                a, z = int(offsets[i]), int(offsets[i + 1])
                if z <= a:
                    continue
                if int(np.argmax(p_lo[a:z])) != int(np.argmax(p_hi[a:z])):
                    act_flips += 1
                tv_sum += float(0.5 * np.abs(p_hi[a:z] - p_lo[a:z]).sum())
            total_frames += b

        if total_frames == 0:
            return OnlineCounterfactualMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, False)

        s_rate = stance_changes / total_frames
        p_rate = plan_changes / total_frames
        sp_rate = sp_changes / total_frames
        act_rate = act_flips / total_frames
        kl_mean = kl_sum / total_frames
        return OnlineCounterfactualMetrics(
            num_frames=total_frames,
            stance_change_rate=s_rate,
            plan_change_rate=p_rate,
            stance_or_plan_change_rate=sp_rate,
            act_flip_rate=act_rate,
            act_tv_distance=tv_sum / total_frames,
            mean_value_shift=val_shift_sum / total_frames,
            kl_to_base=kl_mean,
            kl_guardrail_ok=kl_mean <= self.config.max_kl_to_base,
            faithfulness_gate_ok=(
                sp_rate >= self.config.min_cf_plan_change_rate and act_rate >= self.config.min_cf_act_flip_rate
            ),
        )

    @torch.no_grad()
    def evaluate_decision_quality(
        self,
        eval_batches: Sequence[CoTBatch],
        *,
        referee_act_probs: Sequence[Tensor | np.ndarray | None] | None = None,
    ) -> DecisionQualityMetrics:
        """评估核心决策质量：有效纠错/有害妄翻净收益、无关干预稳定率、定向威胁敏感率与根规划合法率

        Args:
            eval_batches: 含动作枚举与可选教师动作分布的评测小批序列。
            referee_act_probs: 可选与 `eval_batches` 逐批对应的独立搜索教师/裁判动作分布，
                非空时优先于 `batch.act_teacher_probs` 核算有效纠错率与有害妄翻率。

        Returns:
            汇总全部评测帧的 `DecisionQualityMetrics`。
        """
        if referee_act_probs is not None and len(referee_act_probs) != len(eval_batches):
            raise ValueError("referee_act_probs length must match eval_batches length")
        self.wrapper.eval()
        ablation = self.wrapper.cot_config.ablation_mode
        has_read = self.wrapper.opp_read is not None
        has_plan = self.wrapper.branch_plan is not None

        total_frames = 0
        actionable_frames = 0
        num_teacher_frames = 0
        base_right = 0
        base_wrong = 0
        cot_right = 0
        correct_flips = 0
        harmful_flips = 0
        irrel_stable = 0
        targ_sensitive = 0
        targ_act_flips = 0
        root_legal = 0
        root_mappable_frames = 0

        for b_idx, batch in enumerate(eval_batches):
            b = batch.world_batch.valid.size(0)
            if b == 0:
                continue
            n_tokens = batch.world_batch.valid.size(1)
            offsets = np.asarray(batch.frame_offsets, dtype=np.int64)

            out_nat = self.wrapper(
                batch.world_batch,
                sequences=batch.sequences,
                frame_offsets=batch.frame_offsets,
                masks=batch.masks,
                transition_feat=batch.transition_feat,
                trans_valid=batch.trans_valid,
                force_gate=True,
            )
            assert out_nat.log_pi_final is not None and out_nat.base_scores is not None

            # 1) 相对独立裁判或教师最优动作核算有效纠错率与有害妄翻率（自动跳过 abstained 帧）。
            ref_probs = (
                referee_act_probs[b_idx]
                if (referee_act_probs is not None and referee_act_probs[b_idx] is not None)
                else batch.act_teacher_probs
            )
            if ref_probs is not None:
                eval_abstained = (
                    ~torch.as_tensor(batch.action_supervision_mask, dtype=torch.bool)
                    if batch.action_supervision_mask is not None
                    else batch.abstained
                )
                fq = compute_flip_quality_from_probs(
                    out_nat.base_scores.log_pi,
                    out_nat.log_pi_final,
                    ref_probs,
                    offsets,
                    abstained=eval_abstained,
                )
                num_teacher_frames += int(fq["num_teacher_frames"])
                base_right += int(fq["base_right_frames"])
                base_wrong += int(fq["base_wrong_frames"])
                cot_right += int(fq["cot_right_frames"])
                correct_flips += int(fq["correct_flips"])
                harmful_flips += int(fq["harmful_flips"])

            # 2) `ROOT_STEP` 规划合法率（仅 full_tree 且仅统计含可映射合法动作的帧）。
            if has_plan:
                legal_pairs = _legal_root_plan_pairs(batch.sequences, offsets, b, n_tokens)
                pred_v0 = out_nat.plan.pred_verbs[:, 0].cpu().tolist()
                pred_p0 = out_nat.plan.pred_ptrs[:, 0].cpu().tolist()
                for i in range(b):
                    if not legal_pairs[i]:
                        continue
                    root_mappable_frames += 1
                    if (int(pred_v0[i]), int(pred_p0[i])) in legal_pairs[i]:
                        root_legal += 1

            # 3) 无关维 (5) 干预稳定率与定向单窗威胁维 (0, 3) 敏感率（其余维固定在自然读牌概率）。
            if has_read:
                nat_probs = out_nat.opp_threat_probs.detach().clone()
                irrel_lo = nat_probs.clone()
                irrel_hi = nat_probs.clone()
                for col in IRRELEVANT_THREAT_INDICES:
                    irrel_lo[:, col] = 0.0
                    irrel_hi[:, col] = 1.0
                out_irrel_lo = self.wrapper(
                    batch.world_batch,
                    sequences=batch.sequences,
                    frame_offsets=batch.frame_offsets,
                    masks=batch.masks,
                    transition_feat=batch.transition_feat,
                    trans_valid=batch.trans_valid,
                    override_opp_read=irrel_lo,
                    force_gate=True,
                )
                out_irrel_hi = self.wrapper(
                    batch.world_batch,
                    sequences=batch.sequences,
                    frame_offsets=batch.frame_offsets,
                    masks=batch.masks,
                    transition_feat=batch.transition_feat,
                    trans_valid=batch.trans_valid,
                    override_opp_read=irrel_hi,
                    force_gate=True,
                )

                targ_lo = nat_probs.clone()
                targ_hi = nat_probs.clone()
                for col in TARGETED_THREAT_INDICES:
                    targ_lo[:, col] = 0.0
                    targ_hi[:, col] = 1.0
                out_targ_lo = self.wrapper(
                    batch.world_batch,
                    sequences=batch.sequences,
                    frame_offsets=batch.frame_offsets,
                    masks=batch.masks,
                    transition_feat=batch.transition_feat,
                    trans_valid=batch.trans_valid,
                    override_opp_read=targ_lo,
                    force_gate=True,
                )
                out_targ_hi = self.wrapper(
                    batch.world_batch,
                    sequences=batch.sequences,
                    frame_offsets=batch.frame_offsets,
                    masks=batch.masks,
                    transition_feat=batch.transition_feat,
                    trans_valid=batch.trans_valid,
                    override_opp_read=targ_hi,
                    force_gate=True,
                )

                assert out_irrel_lo.log_pi_final is not None and out_irrel_hi.log_pi_final is not None
                assert out_targ_lo.log_pi_final is not None and out_targ_hi.log_pi_final is not None
                lp_ir_lo = out_irrel_lo.log_pi_final.float().cpu().numpy()
                lp_ir_hi = out_irrel_hi.log_pi_final.float().cpu().numpy()
                lp_tg_lo = out_targ_lo.log_pi_final.float().cpu().numpy()
                lp_tg_hi = out_targ_hi.log_pi_final.float().cpu().numpy()

                sp_chg = torch.zeros(b, dtype=torch.bool, device=out_nat.v_pub_logit_final.device)
                if ablation in ("read_stance_rerank", "full_tree"):
                    sp_chg = (
                        sp_chg
                        | (out_targ_lo.stance_logits.argmax(-1) != out_targ_hi.stance_logits.argmax(-1))
                        | (out_targ_lo.reserve_logits.argmax(-1) != out_targ_hi.reserve_logits.argmax(-1))
                    )
                if has_plan:
                    sp_chg = (
                        sp_chg
                        | (out_targ_lo.plan.pred_verbs != out_targ_hi.plan.pred_verbs).any(dim=-1)
                        | (out_targ_lo.plan.pred_ptrs != out_targ_hi.plan.pred_ptrs).any(dim=-1)
                    )
                sp_chg_list = sp_chg.cpu().tolist()

                for i in range(b):
                    a, z = int(offsets[i]), int(offsets[i + 1])
                    act_flip_tg = False
                    if z - a >= 2:
                        actionable_frames += 1
                        if int(np.argmax(lp_ir_lo[a:z])) == int(np.argmax(lp_ir_hi[a:z])):
                            irrel_stable += 1
                        if int(np.argmax(lp_tg_lo[a:z])) != int(np.argmax(lp_tg_hi[a:z])):
                            act_flip_tg = True
                            targ_act_flips += 1
                    if sp_chg_list[i] or act_flip_tg:
                        targ_sensitive += 1
            else:
                for i in range(b):
                    a, z = int(offsets[i]), int(offsets[i + 1])
                    if z - a >= 2:
                        actionable_frames += 1
                        irrel_stable += 1

            total_frames += b

        if total_frames == 0:
            return DecisionQualityMetrics(0, 0, 0.0, 0.0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

        t_denom = float(num_teacher_frames) if num_teacher_frames > 0 else 1.0
        base_acc = (base_right / t_denom) if num_teacher_frames > 0 else 0.0
        cot_acc = (cot_right / t_denom) if num_teacher_frames > 0 else 0.0
        c_flip_rate = (correct_flips / t_denom) if num_teacher_frames > 0 else 0.0
        h_flip_rate = (harmful_flips / t_denom) if num_teacher_frames > 0 else 0.0
        net_gain = c_flip_rate - h_flip_rate
        cond_fix = (correct_flips / float(base_wrong)) if base_wrong > 0 else 0.0
        cond_brk = (harmful_flips / float(base_right)) if base_right > 0 else 0.0
        irrel_stab = (irrel_stable / float(actionable_frames)) if actionable_frames > 0 else 1.0
        targ_sens = targ_sensitive / float(total_frames)
        targ_act = (targ_act_flips / float(actionable_frames)) if actionable_frames > 0 else 0.0
        root_leg = (root_legal / float(root_mappable_frames)) if (has_plan and root_mappable_frames > 0) else 0.0

        return DecisionQualityMetrics(
            num_frames=total_frames,
            num_teacher_frames=num_teacher_frames,
            base_top1_acc=base_acc,
            cot_top1_acc=cot_acc,
            base_wrong_frames=base_wrong,
            base_right_frames=base_right,
            correct_flips=correct_flips,
            harmful_flips=harmful_flips,
            correct_flip_rate=c_flip_rate,
            harmful_flip_rate=h_flip_rate,
            net_flip_gain=net_gain,
            conditional_fix_rate=cond_fix,
            conditional_break_rate=cond_brk,
            irrelevant_intervention_stability=irrel_stab,
            targeted_threat_sensitivity=targ_sens,
            targeted_act_flip_rate=targ_act,
            plan_root_legal_rate=root_leg,
        )

    def _run_stage(
        self,
        stage: str,
        epochs: int,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch],
        ood_val_batches: Sequence[CoTBatch] | None = None,
    ) -> list[StageEpochMetrics]:
        if epochs <= 0 or not train_batches:
            return []
        param_groups = self._set_stage_trainable(stage)
        if not param_groups:
            return []
        trainable = [p for group in param_groups for p in group["params"]]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.config.weight_decay)

        total_steps = epochs * len(train_batches)
        step_idx = 0
        history: list[StageEpochMetrics] = []
        best_stage_a_auc = -1.0
        best_stage_a_snap: dict[str, Tensor] | None = None

        for ep in range(1, epochs + 1):
            accum: dict[str, float] = {}
            last_p_tf = 0.0
            for batch in train_batches:
                if stage == "B":
                    p_tf = cosine_scheduled_sampling_prob(
                        step_idx,
                        total_steps,
                        start_prob=self.config.ss_start_prob,
                        end_prob=self.config.ss_end_prob,
                    )
                elif stage == "A":
                    p_tf = 1.0
                else:
                    p_tf = 0.0
                last_p_tf = p_tf
                row = self._step_batch(stage, batch, optimizer, trainable, p_tf)
                for key, val in row.items():
                    accum[key] = accum.get(key, 0.0) + val
                step_idx += 1

            n_b = float(len(train_batches))
            avg = {k: v / n_b for k, v in accum.items()}
            val_core_auc: float | None = None
            val_all_auc: dict[str, float | None] = {}
            val_read_audit: dict[str, Any] = {}
            if val_batches:
                val_read_audit = self.evaluate_opp_read_auc_detailed(val_batches)
                if val_read_audit and val_read_audit.get("num_frames", 0) > 0:
                    val_core_auc = val_read_audit["core_auc_mean"]
                    val_all_auc = dict(val_read_audit["per_dim_auc"])
            ood_core_auc: float | None = None
            ood_all_auc: dict[str, float | None] = {}
            ood_read_audit: dict[str, Any] = {}
            if ood_val_batches:
                ood_read_audit = self.evaluate_opp_read_auc_detailed(ood_val_batches)
                if ood_read_audit and ood_read_audit.get("num_frames", 0) > 0:
                    ood_core_auc = ood_read_audit["core_auc_mean"]
                    ood_all_auc = dict(ood_read_audit["per_dim_auc"])
            if (
                stage == "A"
                and self.config.restore_best_stage_a
                and val_core_auc is not None
                and val_core_auc >= best_stage_a_auc
            ):
                best_stage_a_auc = val_core_auc
                best_stage_a_snap = _cot_state_dict(self.wrapper)

            cf_metrics: OnlineCounterfactualMetrics | None = None
            dq_metrics: DecisionQualityMetrics | None = None
            bv_diag: dict[str, Any] | None = None
            eval_pool = val_batches if val_batches else train_batches
            if (
                stage in ("B", "C")
                and self.wrapper.branch_plan is not None
                and any(
                    (
                        eb.v_pass_targets is not None
                        or eb.v_disrupt_targets is not None
                        or eb.cand_v_pass_targets is not None
                        or eb.cand_v_disrupt_targets is not None
                    )
                    for eb in eval_pool
                )
            ):
                bv_diag = self.evaluate_branch_value_diagnostics(eval_pool)
            if stage == "C":
                cf_metrics = self.evaluate_online_counterfactual(eval_pool)
                dq_metrics = self.evaluate_decision_quality(eval_pool)

            history.append(
                StageEpochMetrics(
                    stage=stage,
                    epoch=ep,
                    scheduled_sampling_prob=last_p_tf,
                    loss_total=avg["loss_total"],
                    loss_opp_read=avg["loss_opp_read"],
                    loss_stance=avg["loss_stance"],
                    loss_plan=avg["loss_plan"],
                    loss_act=avg["loss_act"],
                    loss_value=avg["loss_value"],
                    loss_anti_hallucination=avg["loss_anti_hallucination"],
                    loss_kl_to_base=avg["loss_kl_to_base"],
                    loss_counterfactual=avg["loss_counterfactual"],
                    val_core_auc=val_core_auc,
                    val_all_auc=val_all_auc,
                    counterfactual=cf_metrics,
                    ood_val_core_auc=ood_core_auc,
                    ood_val_all_auc=ood_all_auc,
                    loss_plan_verb=avg["loss_plan_verb"],
                    loss_plan_ptr=avg["loss_plan_ptr"],
                    loss_branch_value=avg["loss_branch_value"],
                    loss_cand_branch=avg["loss_cand_branch"],
                    decision_quality=dq_metrics,
                    val_read_audit=val_read_audit,
                    ood_val_read_audit=ood_read_audit,
                    branch_value_diagnostics=bv_diag,
                )
            )
        if stage == "A" and self.config.restore_best_stage_a and best_stage_a_snap is not None:
            _restore_cot_snapshot(self.wrapper, best_stage_a_snap)
        return history

    def _run_stage_sharded(
        self,
        stage: str,
        epochs: int,
        shard_paths: Sequence[Path],
        val_batches: Sequence[CoTBatch],
        ood_val_batches: Sequence[CoTBatch] | None,
        loader: Callable[[Path, torch.device], Sequence[CoTBatch]],
        device: torch.device,
    ) -> list[StageEpochMetrics]:
        """逐片流式加载与释放 `.pt` 分片执行单个阶段训练，严控主机与显存峰值"""
        if epochs <= 0 or not shard_paths:
            return []
        param_groups = self._set_stage_trainable(stage)
        if not param_groups:
            return []
        trainable = [p for group in param_groups for p in group["params"]]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.config.weight_decay)

        n_shards = len(shard_paths)
        total_shard_slots = epochs * n_shards
        history: list[StageEpochMetrics] = []
        best_stage_a_auc = -1.0
        best_stage_a_snap: dict[str, Tensor] | None = None

        for ep in range(1, epochs + 1):
            accum: dict[str, float] = {}
            total_batches_ep = 0
            last_p_tf = 0.0
            perm = torch.randperm(n_shards, generator=self._rng).tolist()

            for s_pos, shard_idx in enumerate(perm):
                shard_batches = list(loader(shard_paths[shard_idx], device))
                n_b = len(shard_batches)
                if n_b == 0:
                    del shard_batches
                    continue
                b_perm = torch.randperm(n_b, generator=self._rng).tolist()
                shard_slot = (ep - 1) * n_shards + s_pos
                for b_pos, b_idx in enumerate(b_perm):
                    if stage == "B":
                        if shard_slot == total_shard_slots - 1 and b_pos == n_b - 1:
                            progress = 1.0
                        else:
                            denom = max(1e-9, float(total_shard_slots) - 1.0 / float(max(1, n_b)))
                            progress = min(1.0, max(0.0, (float(shard_slot) + float(b_pos) / float(n_b)) / denom))
                        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                        p_tf = float(
                            self.config.ss_end_prob + (self.config.ss_start_prob - self.config.ss_end_prob) * cosine
                        )
                    elif stage == "A":
                        p_tf = 1.0
                    else:
                        p_tf = 0.0
                    last_p_tf = p_tf
                    row = self._step_batch(stage, shard_batches[b_idx], optimizer, trainable, p_tf)
                    for key, val in row.items():
                        accum[key] = accum.get(key, 0.0) + val
                    total_batches_ep += 1

                # 每片跑完立即释放主机与显存缓存，杜绝 6,000+ 局流式训练 OOM。
                del shard_batches
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            denom_b = float(max(1, total_batches_ep))
            avg = {k: v / denom_b for k, v in accum.items()}
            val_core_auc: float | None = None
            val_all_auc: dict[str, float | None] = {}
            val_read_audit: dict[str, Any] = {}
            if val_batches:
                val_read_audit = self.evaluate_opp_read_auc_detailed(val_batches)
                if val_read_audit and val_read_audit.get("num_frames", 0) > 0:
                    val_core_auc = val_read_audit["core_auc_mean"]
                    val_all_auc = dict(val_read_audit["per_dim_auc"])
            ood_core_auc: float | None = None
            ood_all_auc: dict[str, float | None] = {}
            ood_read_audit: dict[str, Any] = {}
            if ood_val_batches:
                ood_read_audit = self.evaluate_opp_read_auc_detailed(ood_val_batches)
                if ood_read_audit and ood_read_audit.get("num_frames", 0) > 0:
                    ood_core_auc = ood_read_audit["core_auc_mean"]
                    ood_all_auc = dict(ood_read_audit["per_dim_auc"])
            if (
                stage == "A"
                and self.config.restore_best_stage_a
                and val_core_auc is not None
                and val_core_auc >= best_stage_a_auc
            ):
                best_stage_a_auc = val_core_auc
                best_stage_a_snap = _cot_state_dict(self.wrapper)

            cf_metrics: OnlineCounterfactualMetrics | None = None
            dq_metrics: DecisionQualityMetrics | None = None
            bv_diag: dict[str, Any] | None = None
            if (
                stage in ("B", "C")
                and val_batches
                and self.wrapper.branch_plan is not None
                and any(
                    (
                        eb.v_pass_targets is not None
                        or eb.v_disrupt_targets is not None
                        or eb.cand_v_pass_targets is not None
                        or eb.cand_v_disrupt_targets is not None
                    )
                    for eb in val_batches
                )
            ):
                bv_diag = self.evaluate_branch_value_diagnostics(val_batches)
            if stage == "C" and val_batches:
                cf_metrics = self.evaluate_online_counterfactual(val_batches)
                dq_metrics = self.evaluate_decision_quality(val_batches)

            history.append(
                StageEpochMetrics(
                    stage=stage,
                    epoch=ep,
                    scheduled_sampling_prob=last_p_tf,
                    loss_total=avg.get("loss_total", 0.0),
                    loss_opp_read=avg.get("loss_opp_read", 0.0),
                    loss_stance=avg.get("loss_stance", 0.0),
                    loss_plan=avg.get("loss_plan", 0.0),
                    loss_act=avg.get("loss_act", 0.0),
                    loss_value=avg.get("loss_value", 0.0),
                    loss_anti_hallucination=avg.get("loss_anti_hallucination", 0.0),
                    loss_kl_to_base=avg.get("loss_kl_to_base", 0.0),
                    loss_counterfactual=avg.get("loss_counterfactual", 0.0),
                    val_core_auc=val_core_auc,
                    val_all_auc=val_all_auc,
                    counterfactual=cf_metrics,
                    ood_val_core_auc=ood_core_auc,
                    ood_val_all_auc=ood_all_auc,
                    loss_plan_verb=avg.get("loss_plan_verb", 0.0),
                    loss_plan_ptr=avg.get("loss_plan_ptr", 0.0),
                    loss_branch_value=avg.get("loss_branch_value", 0.0),
                    loss_cand_branch=avg.get("loss_cand_branch", 0.0),
                    decision_quality=dq_metrics,
                    val_read_audit=val_read_audit,
                    ood_val_read_audit=ood_read_audit,
                    branch_value_diagnostics=bv_diag,
                )
            )
        if stage == "A" and self.config.restore_best_stage_a and best_stage_a_snap is not None:
            _restore_cot_snapshot(self.wrapper, best_stage_a_snap)
        return history

    def run_stage_a(
        self,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch] = (),
        ood_val_batches: Sequence[CoTBatch] | None = None,
    ) -> list[StageEpochMetrics]:
        """执行 Stage A：冻结主干，预热 `DiscreteWindowResidual + OppReadHead + StanceBudgetHead`"""
        return self._run_stage("A", self.config.stage_a_epochs, train_batches, val_batches, ood_val_batches)

    def run_stage_b(
        self,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch] = (),
        ood_val_batches: Sequence[CoTBatch] | None = None,
    ) -> list[StageEpochMetrics]:
        """执行 Stage B：2 层浅树分支规划 + `[OPP_READ]` 余弦退火 Scheduled Sampling + 反幻觉正则"""
        return self._run_stage("B", self.config.stage_b_epochs, train_batches, val_batches, ood_val_batches)

    def run_stage_c(
        self,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch] = (),
        ood_val_batches: Sequence[CoTBatch] | None = None,
    ) -> list[StageEpochMetrics]:
        """执行 Stage C：解锁 `CoTRerankAdapter` 与 `CoTValueAdapter` 联合微调与在线反事实门控"""
        return self._run_stage("C", self.config.stage_c_epochs, train_batches, val_batches, ood_val_batches)

    def fit(
        self,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch] = (),
        *,
        ood_val_batches: Sequence[CoTBatch] | None = None,
    ) -> CoTTrainHistory:
        """依次执行第 0 步零漂移核验与 Stage A -> B -> C 全链路三阶段训练

        Args:
            train_batches: 训练集 `CoTBatch` 序列。
            val_batches: 可选同分布留出验证集 `CoTBatch` 序列。
            ood_val_batches: 可选 OOD 留出验证集 `CoTBatch` 序列。

        Returns:
            含三阶段逐轮日志与第 0 步零漂移结论的 `CoTTrainHistory`。

        Raises:
            ValueError: 训练集为空或第 0 步零漂移自检失败。
        """
        if not train_batches:
            raise ValueError("train_batches must be nonempty")
        check_batch = val_batches[0] if val_batches else train_batches[0]
        zero_drift_ok = self.verify_step0_zero_drift(check_batch)
        if not zero_drift_ok:
            raise ValueError("BeliefPlanCoTWrapper failed step-0 zero-drift check before training")
        hist_a = self.run_stage_a(train_batches, val_batches, ood_val_batches)
        hist_b = self.run_stage_b(train_batches, val_batches, ood_val_batches)
        hist_c = self.run_stage_c(train_batches, val_batches, ood_val_batches)
        return CoTTrainHistory(hist_a, hist_b, hist_c, zero_drift_ok)

    def fit_sharded(
        self,
        shard_paths: Sequence[str | Path],
        val_batches: Sequence[CoTBatch] = (),
        *,
        ood_val_batches: Sequence[CoTBatch] | None = None,
        step0_batch: CoTBatch | None = None,
        shard_loader: Callable[[Path, torch.device], Sequence[CoTBatch]] | None = None,
    ) -> CoTTrainHistory:
        """面向大规模分片（如 6,000–10,000 局）的逐片流式加载与释放三阶段训练入口

        每轮按随机顺序逐片加载 `.pt` 快照进内存、完成小批迭代后立即 `del` + `gc.collect()`
        释放主机与显存缓存，确保超大规模训练峰值内存可控且零 OOM。

        Args:
            shard_paths: 训练 `.pt` 分片路径序列（非空）。
            val_batches: 同分布留出验证集 `CoTBatch` 序列。
            ood_val_batches: 可选 OOD（如 Batch 11 未见传奇）留出验证集 `CoTBatch` 序列。
            step0_batch: 可选第 0 步零漂移校验小批；缺省取 `val_batches[0]` 或首分片首批。
            shard_loader: 可选自定义分片加载函数 `(path, device) -> Sequence[CoTBatch]`。

        Returns:
            含三阶段逐轮指标（含 OOD AUC）与第 0 步零漂移结论的 `CoTTrainHistory`。

        Raises:
            ValueError: 分片列表为空或第 0 步零漂移自检失败。
        """
        paths = [Path(p) for p in shard_paths]
        if not paths:
            raise ValueError("shard_paths must be nonempty")
        device = next(self.wrapper.parameters()).device
        loader = shard_loader if shard_loader is not None else _load_cot_shard_batches

        if step0_batch is not None:
            check_batch = step0_batch
        elif val_batches:
            check_batch = val_batches[0]
        else:
            probe_batches = list(loader(paths[0], device))
            if not probe_batches:
                raise ValueError(f"first shard contains no batches: {paths[0]}")
            check_batch = probe_batches[0]
            del probe_batches
            gc.collect()

        zero_drift_ok = self.verify_step0_zero_drift(check_batch)
        if not zero_drift_ok:
            raise ValueError("BeliefPlanCoTWrapper failed step-0 zero-drift check before sharded training")
        del check_batch
        gc.collect()

        hist_a = self._run_stage_sharded(
            "A", self.config.stage_a_epochs, paths, val_batches, ood_val_batches, loader, device
        )
        hist_b = self._run_stage_sharded(
            "B", self.config.stage_b_epochs, paths, val_batches, ood_val_batches, loader, device
        )
        hist_c = self._run_stage_sharded(
            "C", self.config.stage_c_epochs, paths, val_batches, ood_val_batches, loader, device
        )
        return CoTTrainHistory(hist_a, hist_b, hist_c, zero_drift_ok)
