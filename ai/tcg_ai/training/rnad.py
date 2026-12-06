"""Stage 1 轻度行为克隆与 Stage 2 非对称 R-NaD（NeuRD + V-trace）/ PPO-Clip 损失实现"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class RNaDConfig:
    """R-NaD 与非对称 Actor-Critic 训练超参数

    Attributes:
        eta: R-NaD 策略正则化强度系数（控制向参考策略的拉回力度）。
        neurd_clip: NeuRD logit 空间优势更新硬裁剪阈值。
        vtrace_rho_bar: V-trace 重要性采样截断上限 `rho_bar`。
        vtrace_c_bar: V-trace 递归跟踪截断上限 `c_bar`。
        gamma: 折扣因子（终局胜负默认 `1.0`）。
        priv_value_coef: 特权 Critic 价值损失权重。
        pub_value_coef: 公开价值头损失权重。
        belief_coef: 对手手牌信念头 BCE 损失权重。
        aux_tempo_coef: 辅助节奏预测损失权重。
        entropy_coef: 策略熵正则系数。
        ppo_clip_eps: PPO-Clip 消融开关的裁剪范围。
    """

    eta: float = 0.2
    neurd_clip: float = 2.0
    vtrace_rho_bar: float = 1.0
    vtrace_c_bar: float = 1.0
    gamma: float = 1.0
    priv_value_coef: float = 0.5
    pub_value_coef: float = 0.5
    belief_coef: float = 0.2
    aux_tempo_coef: float = 0.05
    entropy_coef: float = 0.01
    ppo_clip_eps: float = 0.2


@dataclass
class LossBreakdown:
    """单步优化的总损失与各分项监控指标"""

    total: torch.Tensor
    policy: torch.Tensor
    priv_value: torch.Tensor
    pub_value: torch.Tensor
    belief: torch.Tensor
    entropy: torch.Tensor


def compute_vtrace_targets(
    behavior_logp: torch.Tensor,
    target_logp: torch.Tensor,
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 1.0,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    acting_seats: torch.Tensor | None = None,
    bootstrap_values: torch.Tensor | None = None,
    bootstrap_seats: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算截断重要性采样的双人零和交替席位 V-trace 价值目标与非对称优势估计

    Args:
        behavior_logp: 行为策略采样时的对数概率 `[T, B]`。
        target_logp: 当前学习策略的对数概率 `[T, B]`。
        rewards: 逐步或正则化后奖励 `[T, B]`（相对当前行动席位视角）。
        values: 特权 Critic 状态价值估计 `[T, B]`（相对当前行动席位视角）。
        dones: 终止布尔掩码 `[T, B]`（`True` 表示该步结束后终局）。
        gamma: 折扣因子。
        rho_bar: 瞬时 TD 误差重要性权重截断上限。
        c_bar: 多步回传跟踪权重截断上限。
        acting_seats: 可选每步行动席位 `[T, B]`（`0` 或 `1`）；相邻步换手时自动翻转后续价值符号。
        bootstrap_values: 可选切片末尾下一帧 `s_T` 的 Critic 自举估值 `[B]`。
        bootstrap_seats: 可选切片末尾下一帧 `s_T` 的行动席位 `[B]`。

    Returns:
        `(vtrace_targets, advantages)`，形状均为 `[T, B]`，均已 `detach`。
    """
    with torch.no_grad():
        seq_len, bsz = rewards.shape
        device = rewards.device
        ratios = torch.exp((target_logp - behavior_logp).clamp(-10.0, 10.0))
        rhos = torch.clamp(ratios, max=rho_bar)
        cs = torch.clamp(ratios, max=c_bar)

        next_values = torch.zeros_like(values)
        if seq_len > 1:
            next_values[:-1] = values[1:]
        if bootstrap_values is not None:
            next_values[-1] = bootstrap_values.to(dtype=values.dtype, device=device)

        # 双人零和博弈符号翻转：若 t+1 换由对手行动，则对方视角的价值对我方取负
        signs = torch.ones_like(values)
        if acting_seats is not None:
            if seq_len > 1:
                same_next = acting_seats[:-1] == acting_seats[1:]
                signs[:-1] = torch.where(same_next, 1.0, -1.0)
            if bootstrap_seats is not None:
                same_boot = acting_seats[-1] == bootstrap_seats.to(device=device)
                signs[-1] = torch.where(same_boot, 1.0, -1.0)

        not_done = (~dones).to(dtype=values.dtype)
        deltas = rhos * (rewards + gamma * not_done * signs * next_values - values)

        vs_minus_v = torch.zeros_like(values)
        acc = torch.zeros((bsz,), dtype=values.dtype, device=device)
        for t in range(seq_len - 1, -1, -1):
            acc = deltas[t] + gamma * not_done[t] * signs[t] * cs[t] * acc
            vs_minus_v[t] = acc

        vs = (values + vs_minus_v).clamp(-1.5, 1.5)
        next_vs = torch.zeros_like(vs)
        if seq_len > 1:
            next_vs[:-1] = vs[1:]
        if bootstrap_values is not None:
            next_vs[-1] = bootstrap_values.to(dtype=values.dtype, device=device)
        advantages = rhos * (rewards + gamma * not_done * signs * next_vs - values)
        return vs.detach(), advantages.detach()


def compute_rnad_loss(
    logits: torch.Tensor,
    reg_logits: torch.Tensor,
    actions: torch.Tensor,
    cand_mask: torch.Tensor,
    behavior_logp: torch.Tensor,
    raw_rewards: torch.Tensor,
    dones: torch.Tensor,
    v_priv: torch.Tensor,
    v_pub: torch.Tensor,
    terminal_outcomes: torch.Tensor | None,
    belief_logits: torch.Tensor,
    belief_targets: torch.Tensor,
    belief_mask: torch.Tensor,
    config: RNaDConfig,
    acting_seats: torch.Tensor | None = None,
    bootstrap_values: torch.Tensor | None = None,
    bootstrap_seats: torch.Tensor | None = None,
    policy_mask: torch.Tensor | None = None,
) -> LossBreakdown:
    """计算非对称 R-NaD（奖励正则化 + 双人零和 V-trace 特权优势 + NeuRD 策略更新）联合损失

    Args:
        logits: 当前策略动作 logits `[T, B, M]`。
        reg_logits: 冻结参考策略 `pi_reg` 的 logits `[T, B, M]`。
        actions: 实际执行动作索引 `[T, B]`。
        cand_mask: 合法候选布尔掩码 `[T, B, M]`。
        behavior_logp: 采样行为策略的对数概率 `[T, B]`。
        raw_rewards: 环境原始纯终局奖励 `[T, B]`（相对当前行动席位视角）。
        dones: 终局布尔掩码 `[T, B]`。
        v_priv: 训练期特权 Critic 输出 `[T, B]`。
        v_pub: 公开价值头输出 `[T, B]`。
        terminal_outcomes: 可选整局胜负标签 `[T, B]`；为 `None` 时用特权 V-trace 回报目标自举训练 `v_pub`。
        belief_logits: 信念头 logits `[T, B, 24]`。
        belief_targets: 信念头真实在手标签 `[T, B, 24]`。
        belief_mask: 对手未知池有效槽掩码 `[T, B, 24]`。
        config: R-NaD 超参数配置。
        acting_seats: 可选每步行动席位 `[T, B]`。
        bootstrap_values: 可选切片末尾下一帧特权 Critic 估值 `[B]`。
        bootstrap_seats: 可选切片末尾下一帧行动席位 `[B]`。
        policy_mask: 可选布尔掩码 `[T, B]`，仅在有效 `Option` 决策步计算 `option_head` 策略梯度。

    Returns:
        包含总损失及各分项的 `LossBreakdown`。
    """
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    safe_log_probs = torch.where(cand_mask, log_probs, torch.zeros_like(log_probs))
    safe_probs = torch.where(cand_mask, probs, torch.zeros_like(probs))
    with torch.no_grad():
        reg_log_probs = F.log_softmax(reg_logits.float(), dim=-1)
        safe_reg_log_probs = torch.where(cand_mask, reg_log_probs, torch.zeros_like(reg_log_probs))

    chosen_logp = safe_log_probs.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
    chosen_reg_logp = safe_reg_log_probs.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)

    # R-NaD 奖励正则化：r'_t = r_t - eta * (log pi(a_t|o_t) - log pi_reg(a_t|o_t))
    reg_penalty = (chosen_logp.detach() - chosen_reg_logp).clamp(-5.0, 5.0)
    if policy_mask is not None:
        reg_penalty = torch.where(policy_mask, reg_penalty, torch.zeros_like(reg_penalty))
    shaped_rewards = raw_rewards - config.eta * reg_penalty

    target_logp = chosen_logp.detach()
    if policy_mask is not None:
        target_logp = torch.where(policy_mask, target_logp, behavior_logp)

    vtrace_targets, advantages = compute_vtrace_targets(
        behavior_logp=behavior_logp,
        target_logp=target_logp,
        rewards=shaped_rewards,
        values=v_priv.detach(),
        dones=dones,
        gamma=config.gamma,
        rho_bar=config.vtrace_rho_bar,
        c_bar=config.vtrace_c_bar,
        acting_seats=acting_seats,
        bootstrap_values=bootstrap_values,
        bootstrap_seats=bootstrap_seats,
    )

    # NeuRD：在合法动作中心化 logit 空间做裁剪优势更新
    clipped_adv = advantages.clamp(-config.neurd_clip, config.neurd_clip)
    valid_f = cand_mask.to(dtype=torch.float32)
    safe_logits = torch.where(cand_mask, logits.float(), torch.zeros_like(logits.float()))
    mean_valid_logit = safe_logits.sum(dim=-1, keepdim=True) / valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    centered_logits = torch.where(cand_mask, safe_logits - mean_valid_logit, torch.zeros_like(safe_logits))
    chosen_centered = centered_logits.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
    if policy_mask is not None:
        pm_f = policy_mask.to(dtype=torch.float32)
        policy_loss = -((chosen_centered * clipped_adv) * pm_f).sum() / pm_f.sum().clamp(min=1.0)
    else:
        policy_loss = -(chosen_centered * clipped_adv).mean()

    priv_v_loss = F.mse_loss(v_priv.float(), vtrace_targets.float())
    pub_target = vtrace_targets.float() if terminal_outcomes is None else terminal_outcomes.float()
    pub_v_loss = F.mse_loss(v_pub.float(), pub_target)

    belief_bce = F.binary_cross_entropy_with_logits(
        belief_logits.float(),
        belief_targets.float(),
        reduction="none",
    )
    bmask_f = belief_mask.to(dtype=belief_bce.dtype)
    belief_loss = (belief_bce * bmask_f).sum() / bmask_f.sum().clamp(min=1.0)

    ent_per_step = -(safe_probs * safe_log_probs).sum(dim=-1)
    if policy_mask is not None:
        pm_f = policy_mask.to(dtype=torch.float32)
        entropy = (ent_per_step * pm_f).sum() / pm_f.sum().clamp(min=1.0)
    else:
        entropy = ent_per_step.mean()

    total = (
        policy_loss
        + config.priv_value_coef * priv_v_loss
        + config.pub_value_coef * pub_v_loss
        + config.belief_coef * belief_loss
        - config.entropy_coef * entropy
    )
    return LossBreakdown(
        total=total,
        policy=policy_loss,
        priv_value=priv_v_loss,
        pub_value=pub_v_loss,
        belief=belief_loss,
        entropy=entropy,
    )


def compute_stage1_bc_loss(
    option_logits: torch.Tensor,
    teacher_actions: torch.Tensor,
    cand_mask: torch.Tensor,
    v_priv: torch.Tensor,
    v_pub: torch.Tensor,
    outcomes: torch.Tensor,
    belief_logits: torch.Tensor,
    belief_targets: torch.Tensor,
    belief_mask: torch.Tensor,
    label_smoothing: float = 0.05,
    entropy_coef: float = 0.02,
) -> LossBreakdown:
    """计算 Stage 1 轻度行为克隆与三头（Public Value / Privileged Critic / Belief）预热损失

    Args:
        option_logits: 网络输出动作 logits `[B, M]`。
        teacher_actions: Rust 1-ply 战术教师所选动作索引 `[B]`。
        cand_mask: 合法候选布尔掩码 `[B, M]`。
        v_priv: 特权 Critic 价值输出 `[B]`。
        v_pub: 公开价值头输出 `[B]`。
        outcomes: 终局胜负标签 `[B]`。
        belief_logits: 信念头 logits `[B, 24]`。
        belief_targets: 信念头真实标签 `[B, 24]`。
        belief_mask: 有效未知池槽位掩码 `[B, 24]`。
        label_smoothing: 合法候选内的标签平滑系数，防止过拟合脚本分布。
        entropy_coef: 高熵正则系数。

    Returns:
        包含总损失及各分项的 `LossBreakdown`。
    """
    log_probs = F.log_softmax(option_logits.float(), dim=-1)
    probs = log_probs.exp()
    safe_log_probs = torch.where(cand_mask, log_probs, torch.zeros_like(log_probs))
    safe_probs = torch.where(cand_mask, probs, torch.zeros_like(probs))

    valid_f = cand_mask.to(dtype=log_probs.dtype)
    valid_cnt = valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    one_hot = F.one_hot(teacher_actions, num_classes=option_logits.shape[-1]).to(dtype=log_probs.dtype)
    smooth_target = (1.0 - label_smoothing) * one_hot + label_smoothing * (valid_f / valid_cnt)
    policy_loss = -(smooth_target * safe_log_probs).sum(dim=-1).mean()

    priv_v_loss = F.mse_loss(v_priv.float(), outcomes.float())
    pub_v_loss = F.mse_loss(v_pub.float(), outcomes.float())

    belief_bce = F.binary_cross_entropy_with_logits(
        belief_logits.float(),
        belief_targets.float(),
        reduction="none",
    )
    bmask_f = belief_mask.to(dtype=belief_bce.dtype)
    belief_loss = (belief_bce * bmask_f).sum() / bmask_f.sum().clamp(min=1.0)

    entropy = -(safe_probs * safe_log_probs).sum(dim=-1).mean()

    total = policy_loss + 0.5 * priv_v_loss + 0.5 * pub_v_loss + 0.2 * belief_loss - entropy_coef * entropy
    return LossBreakdown(
        total=total,
        policy=policy_loss,
        priv_value=priv_v_loss,
        pub_value=pub_v_loss,
        belief=belief_loss,
        entropy=entropy,
    )
