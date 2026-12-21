"""V4 完整决策级模仿学习与零和自博弈损失。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from tcg_ai.v4.actions import ActionBatch
from tcg_ai.v4.decoder import vtrace_ratio

if TYPE_CHECKING:
    from tcg_ai.v4 import PrivilegedCritic, V4Model, WorldBatch
    from tcg_ai.v4.actions import PackedPaths


@dataclass(frozen=True)
class TrainingLoss:
    """一次联合更新的损失分解

    Attributes:
        loss: 可直接反传的总损失。
        loss_policy: 完整决策策略损失。
        loss_v_pub: 公开胜率 BCE。
        loss_v_priv: 特权残差损失，BC 中为零。
        metrics: 已断开梯度的诊断量。
    """

    loss: Tensor
    loss_policy: Tensor
    loss_v_pub: Tensor
    loss_v_priv: Tensor
    metrics: dict[str, float]


def _vector(x, ref: Tensor, dtype=torch.float32) -> Tensor:
    result = torch.as_tensor(x, dtype=dtype, device=ref.device).detach()
    if result.shape != ref.shape or not torch.isfinite(result).all():
        raise ValueError(f"expected a finite vector of shape {tuple(ref.shape)}")
    return result


def _public_loss(logits: Tensor, targets, weights, *, smoothing: float = 0.0) -> Tensor:
    targets = _vector(targets, logits)
    if torch.any((targets < 0) | (targets > 1)):
        raise ValueError("public outcomes must be probabilities")
    if smoothing:
        targets = targets * (1.0 - smoothing) + 0.5 * smoothing
    terms = F.binary_cross_entropy_with_logits(logits.float(), targets, reduction="none")
    if weights is not None:
        weights = _vector(weights, logits)
        if (weights < 0).any():
            raise ValueError("negative sampling weight")
        terms = terms * weights
    # 自归一化会改变有限批次的期望，始终按样本数求平均。
    return terms.mean()


def _result(policy, public, private, entropy, z_loss, z_weight, **diagnostics) -> TrainingLoss:
    total = policy + public + private + z_weight * z_loss
    metrics = {
        "loss": total,
        "loss_policy": policy,
        "loss_v_pub": public,
        "loss_v_priv": private,
        "mean_step_entropy": entropy,
        "z_loss": z_loss,
        **diagnostics,
    }
    values = torch.stack([x.detach().float() for x in metrics.values()]).cpu().tolist()
    return TrainingLoss(total, policy, public, private, dict(zip(metrics, values, strict=True)))


def compute_v4_bc_loss(
    model: V4Model,
    batch: WorldBatch,
    sequences: PackedPaths,
    sequence_offsets: np.ndarray,
    masks: PackedPaths,
    *,
    outcomes: Tensor,
    teacher_probs: Tensor | None = None,
    z_weight: float = 1e-4,
) -> TrainingLoss:
    """以精确联合概率拟合单标签或每帧归一的软教师

    Args:
        model: 公开策略价值网络。
        batch: 公开帧批次。
        sequences: 完整规范标签路径 CSR。
        sequence_offsets: 每帧路径区间。
        masks: 每个路径符号的原生精确合法集合。
        outcomes: 各帧当前行动席胜率标签。
        teacher_probs: 每条路径上的教师概率，缺省时每帧只提供一条路径。
        z_weight: 配分函数平方惩罚的系数。

    Returns:
        全形态交叉熵、公开价值损失和逐步诊断。

    Raises:
        ValueError: 标签缺失、教师分布未归一或胜率标签不合法。
    """
    world = model.encode(batch)
    scores = model.decoder.score_sequences(world, sequences, sequence_offsets, masks)
    probs = torch.ones_like(scores.log_pi) if teacher_probs is None else _vector(teacher_probs, scores.log_pi)
    mass = torch.zeros_like(world.v_pub_logit).index_add(0, scores.frames, probs)
    if (probs < 0).any() or not torch.allclose(mass, torch.ones_like(mass), rtol=0, atol=1e-5):
        raise ValueError("expected one normalized teacher distribution per frame")
    policy = -(probs * scores.log_pi).sum() / scores.num_frames
    public = _public_loss(world.v_pub_logit, outcomes, None)
    entropy = (scores.entropy.sum(-1) * probs).sum() / (scores.valid.sum(-1) * probs).sum()
    return _result(policy, public, policy.new_zeros(()), entropy, scores.z_loss, z_weight)


def compute_v4_bc_loss_from_actions(
    model: V4Model,
    batch: WorldBatch,
    actions: ActionBatch,
    *,
    outcomes: Tensor,
    teacher_probs: Tensor | None = None,
    label_smoothing: float = 0.0,
    entropy_coef: float = 0.0,
    value_weight: float = 1.0,
    value_smoothing: float = 0.0,
    value_mask: Tensor | None = None,
    z_weight: float = 1e-4,
    frame_offsets: np.ndarray | None = None,
    transition_feat: Tensor | np.ndarray | None = None,
    trans_valid: Tensor | np.ndarray | None = None,
    delta_l2_weight: float = 0.0,
    detach_reranker_z: bool = False,
    per_frame_out: dict[str, Tensor] | None = None,
) -> TrainingLoss:
    """用预打包 `ActionBatch` 执行软/硬分布 Stage 1 行为克隆与公开胜率监督

    Args:
        model: 公开策略价值网络。
        batch: 位于目标设备的公开帧批次。
        actions: 预打包完整规范路径 `ActionBatch`（支持每帧单路径或每帧多路径软分布）。
        outcomes: 各帧当前行动席终局胜率标签（0 或 1）。
        teacher_probs: 每条路径对应的无噪声教师概率（每帧归一至 1）；单路径对齐批次可缺省。
        label_smoothing: 在多候选前缀步上施加的均匀平滑系数（软教师默认 0.0）。
        entropy_coef: 策略熵正则系数（软教师默认 0.0）。
        value_weight: 公开胜率 BCE 损失权重。
        value_smoothing: 仅作用于训练期 BCE 目标的温和标签平滑（如 0.04），抑制单分片组价值背题。
        value_mask: 可选布尔掩码 `[B]`，仅对选中子集帧反传公开价值损失以稀释单局 200 帧重复标签。
        z_weight: 配分函数平方惩罚系数。
        frame_offsets: 启用 `trans28.v1` 重排时所需的 CPU 帧到路径边界 `[B+1]`。
        transition_feat: 可选公开过渡摘要 `[K, 28]`。
        trans_valid: 与摘要配套的帧有效位 `[B]`。
        delta_l2_weight: 有效重排帧上 `Δ^2` 的 L2 正则系数（V7 §9.5 默认 `1e-4`）。
        detach_reranker_z: 仅阻断重排支路到解码器的梯度（新模块预热可选）。
        per_frame_out: 可选输出字典；传入时零额外前向填入断开梯度的 `frame_ce`、`frame_top1` 与 `frame_brier`。

    Returns:
        含策略、公开价值、教师最大概率路径的精确 Top-1 与原始无平滑 Brier 指标的 `TrainingLoss`。

    Raises:
        ValueError: 多路径缺少归一 `teacher_probs`、分布未归一、重排输入缺失或超参越界。
    """
    if teacher_probs is None and not actions.aligned:
        raise ValueError("multi-path ActionBatch requires normalized teacher_probs")
    if (
        not 0.0 <= label_smoothing < 1.0
        or entropy_coef < 0.0
        or value_weight < 0.0
        or not 0.0 <= value_smoothing < 0.5
        or z_weight < 0.0
        or delta_l2_weight < 0.0
    ):
        raise ValueError("invalid Stage 1 BC regularization hyperparameters")

    has_transition = transition_feat is not None or trans_valid is not None
    if model.decoder.reranker is not None and has_transition:
        if frame_offsets is None or transition_feat is None or trans_valid is None:
            raise ValueError("frame_offsets, transition_feat and trans_valid must be supplied together")
        if label_smoothing > 0.0:
            raise ValueError("label_smoothing is unsupported when transition reranker is active")
        world = model.encode(batch)
        logits, scores = model.decoder.score_batch(
            world,
            actions,
            frame_offsets,
            transition_feat=transition_feat,
            trans_valid=trans_valid,
            detach_z=detach_reranker_z,
        )
    else:
        if model.decoder.reranker is not None and not has_transition and delta_l2_weight > 0.0:
            raise ValueError("reranker model with delta_l2_weight > 0 requires transition inputs")
        world = model.encode(batch)
        frame_index = None if actions.aligned else actions.frames
        logits = model.decoder(world.h, world.valid, frame_index, actions.targets)
        scores = model.decoder._scores(logits, actions, len(world.h))

    probs = torch.ones_like(scores.log_pi) if teacher_probs is None else _vector(teacher_probs, scores.log_pi)
    mass = torch.zeros_like(world.v_pub_logit).index_add(0, scores.frames, probs)
    if (probs < 0).any() or not torch.allclose(mass, torch.ones_like(mass), rtol=0, atol=1e-4):
        raise ValueError("expected one normalized teacher distribution per frame")

    valid = actions.valid
    legal = actions.legal
    logits_f = logits.float()
    masked = logits_f.masked_fill(~legal, -torch.inf)
    nll_mean = -(probs * scores.log_pi).sum() / scores.num_frames

    if label_smoothing > 0.0:
        logp_all = F.log_softmax(masked, dim=-1)
        legal_count = legal.sum(dim=-1).clamp_min(1)
        smooth_mask = valid & (legal_count > 1)
        uniform_nll = -logp_all.masked_fill(~legal, 0.0).sum(dim=-1) / legal_count.float()
        step_nll = -scores.log_p_t
        step_loss = torch.where(
            smooth_mask,
            (1.0 - label_smoothing) * step_nll + label_smoothing * uniform_nll,
            step_nll,
        )
        path_ce = step_loss.masked_fill(~valid, 0.0).sum(dim=-1)
        policy_ce = (probs * path_ce).sum() / scores.num_frames
    else:
        policy_ce = nll_mean

    mean_step_entropy = (scores.entropy.sum(dim=-1) * probs).sum() / (
        scores.valid.float().sum(dim=-1) * probs
    ).sum().clamp_min(1.0)
    policy = policy_ce - entropy_coef * mean_step_entropy

    raw_targets = _vector(outcomes, world.v_pub_logit)
    train_targets = (
        raw_targets * (1.0 - value_smoothing) + 0.5 * value_smoothing if value_smoothing > 0.0 else raw_targets
    )
    if value_mask is None:
        public_bce = _public_loss(world.v_pub_logit, train_targets, None)
    else:
        vmask = _vector(value_mask, world.v_pub_logit, dtype=torch.bool)
        if vmask.any():
            terms = F.binary_cross_entropy_with_logits(world.v_pub_logit.float(), train_targets, reduction="none")
            public_bce = (terms * vmask.float()).sum() / vmask.float().sum()
        else:
            public_bce = world.v_pub_logit.float().sum() * 0.0
    public = value_weight * public_bce

    extra_diagnostics: dict[str, Tensor] = {}
    delta_reg = policy.new_zeros(())
    if scores.delta is not None:
        valid_tv = torch.as_tensor(trans_valid, dtype=torch.bool, device=scores.delta.device)
        path_mask = valid_tv[scores.frames]
        valid_paths = path_mask.float().sum().clamp_min(1.0)
        delta_f = scores.delta.float()
        delta_l2 = delta_f.square().masked_fill(~path_mask, 0.0).sum() / valid_paths
        delta_abs = delta_f.detach().abs().masked_fill(~path_mask, 0.0).sum() / valid_paths
        delta_reg = delta_l2_weight * delta_l2
        extra_diagnostics["delta_l2"] = delta_l2
        extra_diagnostics["delta_abs_mean"] = delta_abs

    with torch.no_grad():
        if actions.aligned:
            top_idx = torch.arange(scores.num_frames, device=logits.device)
        else:
            max_p = torch.full((scores.num_frames,), -1.0, device=logits.device, dtype=probs.dtype)
            max_p.scatter_reduce_(0, scores.frames, probs, reduce="amax", include_self=True)
            is_max = probs >= (max_p[scores.frames] - 1e-7)
            path_ids = torch.arange(len(probs), device=logits.device)
            sentinel = len(probs)
            top_idx = torch.full((scores.num_frames,), sentinel, device=logits.device, dtype=torch.long)
            top_idx.scatter_reduce_(
                0,
                scores.frames,
                torch.where(is_max, path_ids, sentinel),
                reduce="amin",
                include_self=True,
            )

        pred = masked[top_idx].argmax(dim=-1)
        tgt_top = actions.targets[top_idx]
        val_top = valid[top_idx]
        leg_top = legal[top_idx]
        step_hit = (pred == tgt_top) & val_top
        step_acc = step_hit.float().sum() / val_top.float().sum().clamp_min(1.0)
        if scores.delta is not None:
            if actions.aligned:
                path_hit = torch.ones(scores.num_frames, dtype=torch.bool, device=logits.device)
            else:
                max_s = torch.full((scores.num_frames,), -torch.inf, device=logits.device, dtype=scores.log_pi.dtype)
                max_s.scatter_reduce_(0, scores.frames, scores.log_pi, reduce="amax", include_self=True)
                is_stu_max = scores.log_pi >= (max_s[scores.frames] - 1e-7)
                stu_top = torch.full((scores.num_frames,), sentinel, device=logits.device, dtype=torch.long)
                stu_top.scatter_reduce_(
                    0,
                    scores.frames,
                    torch.where(is_stu_max, path_ids, sentinel),
                    reduce="amin",
                    include_self=True,
                )
                path_hit = stu_top == top_idx
        else:
            path_hit = ((pred == tgt_top) | ~val_top).all(dim=-1)
        path_acc = path_hit.float().mean()
        non_forced = ((leg_top.sum(dim=-1) > 1) & val_top).any(dim=-1)
        nf_count = non_forced.float().sum()
        nf_acc = torch.where(
            nf_count > 0,
            (path_hit & non_forced).float().sum() / nf_count.clamp_min(1.0),
            path_acc,
        )
        v_probs = world.v_pub_logit.float().sigmoid()
        frame_brier = (v_probs - raw_targets).square()
        brier = frame_brier.mean()
        if per_frame_out is not None:
            frame_ce = torch.zeros(scores.num_frames, dtype=torch.float32, device=logits.device)
            frame_ce.index_add_(0, scores.frames, -(probs * scores.log_pi.detach().float()))
            per_frame_out["frame_ce"] = frame_ce
            per_frame_out["frame_top1"] = path_hit.float()
            per_frame_out["frame_brier"] = frame_brier

    res = _result(
        policy,
        public,
        policy.new_zeros(()),
        mean_step_entropy,
        scores.z_loss,
        z_weight,
        nll=nll_mean,
        top1_step_acc=step_acc,
        top1_path_acc=path_acc,
        top1_non_forced_acc=nf_acc,
        non_forced_frames=nf_count,
        v_pub_brier=brier,
        **extra_diagnostics,
    )
    if scores.delta is not None and delta_l2_weight > 0.0:
        total = res.loss + delta_reg
        metrics = dict(res.metrics)
        metrics["loss"] = float(total.detach().float().item())
        return TrainingLoss(total, res.loss_policy, res.loss_v_pub, res.loss_v_priv, metrics)
    return res


@torch.no_grad()
def decision_vtrace(
    log_pi: Tensor,
    behavior_logp: Tensor,
    rewards: Tensor,
    values: Tensor,
    done: Tensor,
    actors: Tensor,
    *,
    bootstrap: float = 0.0,
    gamma: float = 1.0,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """沿真实决策时间轴回算双人零和 V-trace

    Args:
        log_pi: 每个完整动作的目标联合对数概率。
        behavior_logp: 同一动作采集时的联合对数概率。
        rewards: 即时奖励，按当前行动席计。
        values: 每帧当前席位的基线。
        done: 本步后对局是否结束。
        actors: 各决策的行动席，只有换席才翻转后续价值符号。
        bootstrap: 截断片段后继状态价值，已转为最后一帧行动席视角。
        gamma: 折扣。
        rho_bar: 价值误差与策略优势的重要度截断。
        c_bar: 递推项的重要度截断。

    Returns:
        与梯度图分离的价值目标和含一次 rho 的策略优势。

    Raises:
        ValueError: 空轨迹、输入未对齐或折扣及截断参数不合法。
    """
    if values.ndim != 1 or not len(values) or not 0 <= gamma <= 1:
        raise ValueError("expected a trajectory and a discount between zero and one")
    if any(x.shape != values.shape for x in (log_pi, behavior_logp, rewards, done, actors)):
        raise ValueError("misaligned trajectory")
    rho = vtrace_ratio(log_pi, behavior_logp, rho_bar)
    c = rho if rho_bar == c_bar else vtrace_ratio(log_pi, behavior_logp, c_bar)
    discount = (~done.bool()).float() * gamma
    discount[:-1] *= torch.where(actors[1:] == actors[:-1], 1.0, -1.0)
    boundary = values.new_full((1,), float(bootstrap))
    v_next = torch.cat((values[1:], boundary))
    delta = rho * (rewards + discount * v_next - values)
    correction = torch.zeros_like(values)
    acc = values.new_zeros(())
    for i in reversed(range(len(values))):
        acc = delta[i] + discount[i] * c[i] * acc
        correction[i] = acc
    targets = values + correction
    next_target = torch.cat((targets[1:], boundary))
    return targets, rho * (rewards + discount * next_target - values)


@torch.no_grad()
def _private_tokens(model, ids, valid, roles, world):
    ids = torch.as_tensor(ids, device=world.h.device, dtype=torch.long)
    valid = torch.as_tensor(valid, device=ids.device, dtype=torch.bool)
    if ids.shape != valid.shape or ids.ndim != 2 or len(ids) != len(world.h):
        raise ValueError("expected [frames, slots] private ids and mask")
    if (ids[valid] < 2).any():
        raise ValueError("private ids must include the two reserved rows")
    x = model.encoder.tokens.project_cards(ids.masked_fill(~valid, 0)).detach()
    if roles is not None:
        roles = torch.as_tensor(roles, device=x.device, dtype=torch.long)
        if roles.shape != (*ids.shape, 3):
            raise ValueError("expected private roles [frames, slots, 3]")
        # 类型、归属和局部次序使用互相独立的频带，完全位于公开投影的梯度边界之外。
        width = (x.size(-1) + 5) // 6
        frequency = torch.exp(-math.log(10000) * torch.arange(width, device=x.device) / width)
        phase = (roles.float() + 1).unsqueeze(-1) * frequency
        code = torch.stack((phase.sin(), phase.cos()), -1).flatten(-3)
        x = x + code[..., : x.size(-1)].to(x)
    return x, valid


def _gradient_metrics(model, policy, public):
    # 仅取共同的重编码层。autograd.grad 不写入参数的 .grad，也不污染后续联合反传。
    params = [p for p in model.encoder.layers.parameters() if p.requires_grad]
    g, h = [torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True) for loss in (policy, public)]
    norms = []
    for grad in (g, h):
        norms.append(torch.stack([x.float().square().sum() for x in grad if x is not None]).sum().sqrt())
    dot = torch.stack(
        [(x.float() * y.float()).sum() for x, y in zip(g, h, strict=True) if x is not None and y is not None]
    ).sum()
    cosine = (dot / (norms[0] * norms[1]).clamp_min(1e-12)).clamp(-1.0, 1.0)
    return {
        "policy_grad_norm": norms[0],
        "value_grad_norm": norms[1],
        "policy_value_grad_cosine": cosine,
        "grad_cosine": cosine,
    }


def compute_v4_rnad_loss(
    model: V4Model,
    reg_net: V4Model,
    critic: PrivilegedCritic,
    batch: WorldBatch,
    sequences: PackedPaths,
    sequence_offsets: np.ndarray,
    masks: PackedPaths,
    *,
    behavior_logp: Tensor,
    rewards: Tensor,
    done: Tensor,
    private_ids: Tensor,
    private_valid: Tensor,
    private_roles: Tensor | None = None,
    policy_mask: Tensor | None = None,
    bootstrap: float = 0.0,
    value_batch: WorldBatch | None = None,
    value_targets: Tensor | None = None,
    value_weights: Tensor | None = None,
    policy_mode: str = "vtrace_pg",
    eta: float = 0.2,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    gamma: float = 1.0,
    neurd_clip: float = 2.0,
    neurd_p_min: float = 0.05,
    z_weight: float = 1e-4,
    measure_grad_metrics: bool = True,
) -> TrainingLoss:
    """按完整动作计算 R-NaD 奖励、特权 V-trace 与密度校正公开 BCE

    Args:
        model: 待更新的公开模型。
        reg_net: 独立参考快照，在无梯度上下文中使用。
        critic: 训练期特权残差网络。
        batch: 按时间顺序拼接的公开帧，终局后允许接另一局。
        sequences: 每帧一条实际采样的完整路径。
        sequence_offsets: 帧到路径的边界。
        masks: 逐符号原生合法集合。
        behavior_logp: 采集时完整动作的联合对数概率。
        rewards: 即时行动席奖励，末帧通常为胜负值。
        done: 每帧动作后是否终局。
        private_ids: 已加两个保留槽偏移的卡号，按帧补齐。
        private_valid: 特权输入槽位有效掩码。
        private_roles: 可选的槽类型、归属与次序。
        policy_mask: 历史对手动作设为假，保留转移且比率取一。
        bootstrap: 截断时最后行动席视角的后继估值。
        value_batch: 单独抽取的蓄水池公开帧。
        value_targets: 公开胜率标签。未另采样时可缺省，按无正则的轨迹回报监督。
        value_weights: 目标与采样概率之比。
        policy_mode: vtrace_pg 或 neurd。
        eta: 冻结策略奖励正则强度。
        rho_bar: 完整决策的重要度上界。
        c_bar: V-trace 跟踪上界。
        gamma: 折扣。
        neurd_clip: 逆概率优势及中心化分数门控阈值。
        neurd_p_min: NeuRD 的行为概率下界。
        z_weight: 有效策略步配分函数平方惩罚系数。
        measure_grad_metrics: 是否额外反传编码器以统计策略/公开价值梯度范数与余弦。

    Returns:
        可分开验证梯度隔离的联合损失及训练指标。

    Raises:
        ValueError: 策略模式、路径、轨迹或标签不合法。
    """
    if policy_mode not in {"vtrace_pg", "neurd"} or neurd_clip <= 0 or not 0 < neurd_p_min <= 1:
        raise ValueError("invalid policy mode or NeuRD configuration")
    if not np.all(np.diff(sequence_offsets) == 1):
        raise ValueError("R-NaD requires exactly one sampled complete action per decision")
    if value_batch is not None and value_targets is None:
        raise ValueError("sampled public frames require corresponding outcome labels")
    world = model.encode(batch)
    actions = ActionBatch.pack(world, sequences, sequence_offsets, masks)
    logits = model.decoder(world.h, world.valid, None if actions.aligned else actions.frames, actions.targets)
    scores = model.decoder._scores(logits, actions, len(world.h))
    logp = scores.log_pi
    behavior = _vector(behavior_logp, logp)
    reward = _vector(rewards, logp)
    terminal = _vector(done, logp, torch.bool)
    active = torch.ones_like(terminal) if policy_mask is None else _vector(policy_mask, logp, torch.bool)
    if not active.any():
        raise ValueError("trajectory contains no learner action")
    with torch.no_grad():
        reference = reg_net.decoder.score_sequences(reg_net.encode(batch), sequences, sequence_offsets, masks).log_pi
        log_ratio = torch.where(active, logp - reference, 0.0)
        target = torch.where(active, logp, behavior)
        shaped = reward - eta * log_ratio
        log_rho = (target - behavior)[active].double()
        # 用未截断比率报告 ESS。平移后取指数避免极端路径溢出。
        rel = (log_rho - log_rho.max()).exp()
        ess = rel.sum().square() / rel.square().sum()
        d = log_ratio[active].double()
        # E_μ[(π/μ)(exp(-d) + d - 1)] = KL(π || π_reg)。
        kl = ((log_rho - d).exp() + log_rho.exp() * (d - 1)).mean().clamp_min(0)
    private, valid = _private_tokens(model, private_ids, private_valid, private_roles, world)
    v_priv = critic(world, private, valid)
    vs, advantages = decision_vtrace(
        target,
        behavior,
        shaped,
        v_priv,
        terminal,
        batch.scope[:, 0],
        bootstrap=bootstrap,
        gamma=gamma,
        rho_bar=rho_bar,
        c_bar=c_bar,
    )
    loss_priv = F.smooth_l1_loss(v_priv, vs)
    if value_targets is None:
        # 仅从公开终局奖励回算监督，不向公开价值头蒸馏特权预测。
        zero = torch.zeros_like(reward)
        returns, _ = decision_vtrace(zero, zero, reward, zero, terminal, batch.scope[:, 0], bootstrap=bootstrap)
        value_targets = (returns.clamp(-1, 1) + 1) / 2
    pub_logits = world.v_pub_logit if value_batch is None else model.encode(value_batch).v_pub_logit
    loss_pub = _public_loss(pub_logits, value_targets, value_weights)
    legal = actions.legal
    steps = active[:, None] & actions.valid
    logits_f = logits.float()
    z_loss = logits_f.masked_fill(~legal, -torch.inf).logsumexp(-1)[steps].square().mean()
    entropy = scores.entropy[steps].mean()
    gate = active
    score = logp
    if policy_mode == "neurd":
        # 每个前缀先在原生合法候选上居中，然后沿唯一规范路径求和。逆概率只使用一次整条 μ。
        centered = logits_f.gather(-1, actions.targets[..., None]).squeeze(-1)
        centered = centered - logits_f.masked_fill(~legal, 0).sum(-1) / legal.sum(-1)
        score = centered.masked_fill(~steps, 0).sum(-1)
        advantages = (advantages / behavior.exp().clamp_min(neurd_p_min)).clamp(-neurd_clip, neurd_clip)
        gate = active & (
            ((advantages > 0) & (score.detach() < neurd_clip)) | ((advantages < 0) & (score.detach() > -neurd_clip))
        )
    policy = -(score * advantages * gate).sum() / active.sum()
    grad_metrics = _gradient_metrics(model, policy, loss_pub) if measure_grad_metrics else {}
    return _result(
        policy,
        loss_pub,
        loss_priv,
        entropy,
        z_loss,
        z_weight,
        kl_to_reg=kl,
        ess=ess,
        # 统计时排除 FP32 分批推理与重算的舍入抖动，递推仍精确应用 rho_bar。
        vtrace_clip_rate=(log_rho > math.log(rho_bar) + 1e-6).float().mean(),
        neurd_gate_rate=gate.float().sum() / active.sum(),
        **grad_metrics,
    )
