"""V8.5 结构化思维链三阶段零漂移渐进训练编排器（Stage A 预热 -> Stage B 浅树退火 -> Stage C 联合微调）。"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.features.actions import PackedPaths
from tcg_ai.common.features.batch import WorldBatch
from tcg_ai.common.models.cot_v8 import (
    CORE_OPP_THREAT_INDICES,
    NUM_OPP_THREAT_DIMS,
    OPP_THREAT_NAMES,
    BeliefPlanCoTWrapper,
    CoTConfig,
    CoTForwardOutput,
    GateConfig,
    compute_cot_losses,
    extract_frame_headers,
)

COT_ADAPTER_FORMAT_VERSION = "cot_v8_adapter.v1"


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
        plan_step_mask: 4 槽位规划监督掩码 `[B, 4]`。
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
    seed: int = 20261225

    def __post_init__(self) -> None:
        if min(self.stage_a_epochs, self.stage_b_epochs, self.stage_c_epochs) < 0:
            raise ValueError("stage epochs must be non-negative")
        if min(self.stage_a_lr, self.stage_b_lr, self.stage_c_lr, self.adapter_lr_mult, self.grad_clip) <= 0:
            raise ValueError("learning rates, adapter_lr_mult and grad_clip must be positive")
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
class StageEpochMetrics:
    """单个训练 epoch 的损失、退火比例、验证读牌 AUC 与在线忠实度日志

    Attributes:
        stage: 所属阶段标识（`"A"` / `"B"` / `"C"`）。
        epoch: 阶段内 1-based 轮号。
        scheduled_sampling_prob: 本轮末使用的 `[OPP_READ]` 教师强制概率。
        loss_total: 训练集平均总损失。
        loss_opp_read: 读牌 BCE 损失。
        loss_stance: 姿态与留费 CE 损失。
        loss_plan: 分支浅树 CE 损失。
        loss_act: 动作监督损失。
        loss_value: 公开价值监督损失。
        loss_anti_hallucination: 不确定度感知反幻觉残差惩罚项。
        loss_kl_to_base: 相对底座的 KL 锚定项。
        loss_counterfactual: 成对反事实分支损失。
        val_core_auc: 验证集 4 维核心读牌均值 ROC-AUC（无验证集时为 `None`）。
        val_all_auc: 验证集 10 维读牌逐维 ROC-AUC 映射。
        counterfactual: Stage C 每轮在线反事实忠实度与 KL 护栏统计（A/B 阶段为 `None`）。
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
) -> Tensor:
    """计算不确定度感知反幻觉正则项：高读牌熵或 `abstained=True` 时强压残差幅值

    Args:
        output: 思维链前向输出。
        abstained: 可选弃权帧布尔掩码 `[B]`。
        read_entropy_threshold: 归一化读牌熵起惩阈值。
        abstained_residual_weight: 弃权帧额外抑制倍率。
        include_plan_summary_anchor: Stage B 适配层冻结期间对浅树隐态施加轻幅值锚定。

    Returns:
        标量反幻觉惩罚损失。
    """
    device = output.v_pub_logit_final.device
    b = output.v_pub_logit_final.size(0)
    ent = normalized_read_entropy(output.opp_threat_probs.detach())
    denom = max(1e-4, 1.0 - read_entropy_threshold)
    excess = F.relu(ent - read_entropy_threshold) / denom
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
        ):
            raise ValueError("CoT adapter architecture dimensions disagree with target wrapper")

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
        """按阶段精确冻结或解锁模块，并构建优化器参数组（底座始终冻结）"""
        w = self.wrapper
        for param in w.parameters():
            param.requires_grad_(False)

        stage_a_mods = (w.window_residual, w.mode_emb, w.opp_read, w.stance_budget)
        stage_b_mods = (*stage_a_mods, w.branch_plan, w.cot_summary)
        adapter_mods = (w.cot_rerank, w.cot_value)

        if stage == "A":
            for mod in stage_a_mods:
                mod.requires_grad_(True)
            params = [p for mod in stage_a_mods for p in mod.parameters()]
            return [{"params": params, "lr": self.config.stage_a_lr}]
        if stage == "B":
            for mod in stage_b_mods:
                mod.requires_grad_(True)
            params = [p for mod in stage_b_mods for p in mod.parameters()]
            return [{"params": params, "lr": self.config.stage_b_lr}]
        if stage == "C":
            for mod in (*stage_b_mods, *adapter_mods):
                mod.requires_grad_(True)
            core_params = [p for mod in stage_b_mods for p in mod.parameters()]
            adapter_params = [p for mod in adapter_mods for p in mod.parameters()]
            return [
                {"params": core_params, "lr": self.config.stage_c_lr},
                {"params": adapter_params, "lr": self.config.stage_c_lr * self.config.adapter_lr_mult},
            ]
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
        if batch.opp_threat_targets is None or p_tf <= 0.0:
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

    def _masked_act_probs(self, batch: CoTBatch, output: CoTForwardOutput) -> Tensor | None:
        """在 `abstained=True` 帧上屏蔽单世界动作硬监督，避免噪声标签污染学生策略"""
        if batch.act_teacher_probs is None or output.base_scores is None:
            return None
        device = output.v_pub_logit_final.device
        probs = torch.as_tensor(batch.act_teacher_probs, dtype=torch.float32, device=device)
        if batch.abstained is None:
            return probs
        abs_mask = torch.as_tensor(batch.abstained, dtype=torch.bool, device=device)
        keep_cand = ~abs_mask.index_select(0, output.base_scores.frames)
        return probs.masked_fill(~keep_cand, 0.0)

    def _step_batch(
        self,
        stage: str,
        batch: CoTBatch,
        optimizer: torch.optim.Optimizer,
        trainable_params: list[nn.Parameter],
        p_tf: float,
    ) -> dict[str, float]:
        """执行单小批前向、阶段定制损失计算、梯度裁剪与参数更新"""
        self.wrapper.train()
        self.wrapper.base_model.eval()
        optimizer.zero_grad(set_to_none=True)

        override_read = self._scheduled_opp_read_input(batch, p_tf) if stage == "B" else None
        effective_tf = p_tf if stage == "B" else 0.0
        include_actions = stage == "C"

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
        )

        device = out.v_pub_logit_final.device
        zero = torch.zeros((), dtype=torch.float32, device=device)
        loss_anti = zero
        loss_kl = zero
        loss_cf = zero

        if stage == "A":
            loss_main, metrics = compute_cot_losses(
                out,
                opp_threat_targets=batch.opp_threat_targets,
                stance_targets=batch.stance_targets,
                reserve_targets=batch.reserve_targets,
                weights={"opp_read": 1.0, "stance": 0.6, "plan": 0.0, "act": 0.0, "value": 0.0, "delta_l2": 0.0},
            )
            total = loss_main
        elif stage == "B":
            loss_main, metrics = compute_cot_losses(
                out,
                opp_threat_targets=batch.opp_threat_targets,
                stance_targets=batch.stance_targets,
                reserve_targets=batch.reserve_targets,
                plan_verb_targets=batch.plan_verb_targets,
                plan_ptr_targets=batch.plan_ptr_targets,
                plan_step_mask=batch.plan_step_mask,
                weights={"opp_read": 0.5, "stance": 0.5, "plan": 1.0, "act": 0.0, "value": 0.0, "delta_l2": 0.0},
            )
            loss_anti = compute_anti_hallucination_penalty(
                out,
                abstained=batch.abstained,
                read_entropy_threshold=self.config.read_entropy_threshold,
                abstained_residual_weight=self.config.abstained_residual_weight,
                include_plan_summary_anchor=True,
            )
            total = loss_main + self.config.anti_hallucination_weight * loss_anti
        else:
            # Stage C：联合微调 + 弃权屏蔽 + 反幻觉残差抑制 + KL-to-base 护栏 + 可选成对反事实监督。
            act_probs = self._masked_act_probs(batch, out)
            loss_main, metrics = compute_cot_losses(
                out,
                opp_threat_targets=batch.opp_threat_targets,
                stance_targets=batch.stance_targets,
                reserve_targets=batch.reserve_targets,
                plan_verb_targets=batch.plan_verb_targets,
                plan_ptr_targets=batch.plan_ptr_targets,
                plan_step_mask=batch.plan_step_mask,
                act_teacher_probs=act_probs,
                value_targets=batch.value_targets,
                weights={"opp_read": 0.3, "stance": 0.4, "plan": 0.6, "act": 1.0, "value": 0.6, "delta_l2": 1e-4},
            )
            loss_anti = compute_anti_hallucination_penalty(
                out,
                abstained=batch.abstained,
                read_entropy_threshold=self.config.read_entropy_threshold,
                abstained_residual_weight=self.config.abstained_residual_weight,
                include_plan_summary_anchor=False,
            )
            loss_kl = compute_kl_to_base(out)
            total = (
                loss_main + self.config.anti_hallucination_weight * loss_anti + self.config.kl_to_base_weight * loss_kl
            )
            if batch.counterfactual_opp_read is not None and self.config.counterfactual_loss_weight > 0.0:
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
                loss_cf_raw, _ = compute_cot_losses(
                    out_cf,
                    stance_targets=batch.counterfactual_stance_targets,
                    reserve_targets=batch.counterfactual_reserve_targets,
                    plan_verb_targets=batch.counterfactual_plan_verbs,
                    plan_ptr_targets=batch.counterfactual_plan_ptrs,
                    plan_step_mask=batch.plan_step_mask,
                    act_teacher_probs=batch.counterfactual_act_probs,
                    value_targets=batch.counterfactual_value_targets,
                    weights={"opp_read": 0.0, "stance": 0.6, "plan": 0.8, "act": 1.0, "value": 0.6, "delta_l2": 1e-4},
                )
                loss_cf = loss_cf_raw
                total = total + self.config.counterfactual_loss_weight * loss_cf

        total.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, self.config.grad_clip)
        optimizer.step()

        return {
            "loss_total": float(total.detach().item()),
            "loss_opp_read": metrics["loss_opp_read"],
            "loss_stance": metrics["loss_stance"],
            "loss_plan": metrics["loss_plan"],
            "loss_act": metrics["loss_act"],
            "loss_value": metrics["loss_value"],
            "loss_anti_hallucination": float(loss_anti.detach().item()),
            "loss_kl_to_base": float(loss_kl.detach().item()),
            "loss_counterfactual": float(loss_cf.detach().item()),
        }

    @torch.no_grad()
    def evaluate_opp_read_auc(self, val_batches: Sequence[CoTBatch]) -> tuple[float | None, dict[str, float | None]]:
        """在留出验证批上评估 10 维及 4 维核心读牌 ROC-AUC

        Args:
            val_batches: 留出验证小批序列。

        Returns:
            `(core_mean_auc, per_dim_auc_dict)`。
        """
        self.wrapper.eval()
        all_probs: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        for batch in val_batches:
            if batch.opp_threat_targets is None:
                continue
            out = self.wrapper(batch.world_batch, force_gate=True)
            all_probs.append(out.opp_threat_logits.float().sigmoid().cpu().numpy())
            all_labels.append(torch.as_tensor(batch.opp_threat_targets, dtype=torch.float32).cpu().numpy())
        if not all_probs:
            return None, {}
        probs = np.concatenate(all_probs, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        per_dim: dict[str, float | None] = {}
        for col, name in enumerate(OPP_THREAT_NAMES):
            per_dim[name] = _binary_auc(labels[:, col], probs[:, col])
        core_vals = [per_dim[OPP_THREAT_NAMES[i]] for i in CORE_OPP_THREAT_INDICES]
        valid_core = [v for v in core_vals if v is not None]
        core_mean = float(np.mean(valid_core)) if valid_core else None
        return core_mean, per_dim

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

    def _run_stage(
        self,
        stage: str,
        epochs: int,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch],
    ) -> list[StageEpochMetrics]:
        if epochs <= 0 or not train_batches:
            return []
        param_groups = self._set_stage_trainable(stage)
        trainable = [p for group in param_groups for p in group["params"]]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=self.config.weight_decay)

        total_steps = epochs * len(train_batches)
        step_idx = 0
        history: list[StageEpochMetrics] = []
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
            if val_batches:
                val_core_auc, val_all_auc = self.evaluate_opp_read_auc(val_batches)
            cf_metrics: OnlineCounterfactualMetrics | None = None
            if stage == "C":
                eval_pool = val_batches if val_batches else train_batches
                cf_metrics = self.evaluate_online_counterfactual(eval_pool)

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
                )
            )
        return history

    def run_stage_a(
        self,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch] = (),
    ) -> list[StageEpochMetrics]:
        """执行 Stage A：冻结主干，预热 `DiscreteWindowResidual + OppReadHead + StanceBudgetHead`"""
        return self._run_stage("A", self.config.stage_a_epochs, train_batches, val_batches)

    def run_stage_b(
        self,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch] = (),
    ) -> list[StageEpochMetrics]:
        """执行 Stage B：2 层浅树分支规划 + `[OPP_READ]` 余弦退火 Scheduled Sampling + 反幻觉正则"""
        return self._run_stage("B", self.config.stage_b_epochs, train_batches, val_batches)

    def run_stage_c(
        self,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch] = (),
    ) -> list[StageEpochMetrics]:
        """执行 Stage C：解锁 `CoTRerankAdapter` 与 `CoTValueAdapter` 联合微调与在线反事实门控"""
        return self._run_stage("C", self.config.stage_c_epochs, train_batches, val_batches)

    def fit(
        self,
        train_batches: Sequence[CoTBatch],
        val_batches: Sequence[CoTBatch] = (),
    ) -> CoTTrainHistory:
        """依次执行第 0 步零漂移核验与 Stage A -> B -> C 全链路三阶段训练

        Args:
            train_batches: 训练集 `CoTBatch` 序列。
            val_batches: 可选验证集 `CoTBatch` 序列。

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
        hist_a = self.run_stage_a(train_batches, val_batches)
        hist_b = self.run_stage_b(train_batches, val_batches)
        hist_c = self.run_stage_c(train_batches, val_batches)
        return CoTTrainHistory(hist_a, hist_b, hist_c, zero_drift_ok)
