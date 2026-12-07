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
        neurd_p_min: 采样动作概率下限，用于截断逆概率权重。
        vtrace_rho_bar: V-trace 重要性采样截断上限 `rho_bar`。
        vtrace_c_bar: V-trace 递归跟踪截断上限 `c_bar`。
        gamma: 折扣因子（终局胜负默认 `1.0`）。
        policy_coef: 策略损失权重（特权 Critic 预热期可设为 `0.0`）。
        priv_value_coef: 特权 Critic 价值损失权重。
        pub_value_coef: 公开价值头损失权重。
        belief_coef: 对手手牌信念头 BCE 损失权重。
        aux_tempo_coef: 辅助节奏预测损失权重。
        entropy_coef: 策略熵正则系数。
        ppo_clip_eps: PPO-Clip 消融开关的裁剪范围。
    """

    eta: float = 0.2
    neurd_clip: float = 2.0
    neurd_p_min: float = 0.05
    vtrace_rho_bar: float = 1.0
    vtrace_c_bar: float = 1.0
    gamma: float = 1.0
    policy_coef: float = 1.0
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
    kl_to_reg: torch.Tensor | None = None
    neurd_gate_rate: torch.Tensor | None = None
    vtrace_clip_rate: torch.Tensor | None = None
    pre_clip_grad_norm: torch.Tensor | None = None


@dataclass(frozen=True)
class SetPolicyStats:
    """记录指针策略沿实际前缀的统计量

    Attributes:
        active: 有完整原生指针轨迹的决策掩码。
        logp: 当前策略的序列对数概率。
        centered: 各次指针选择中心化 logit 的和。
        entropy: 各前缀的条件熵之和。
        reg_logp: 参考策略的序列对数概率。
    """

    active: torch.Tensor
    logp: torch.Tensor
    centered: torch.Tensor
    entropy: torch.Tensor
    reg_logp: torch.Tensor | None = None


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, values, 0.0).sum() / mask.sum().clamp_min(1)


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
    loss_mask: torch.Tensor | None = None,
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
        loss_mask: 有效转移掩码。遇到无效动作时在动作前状态截断。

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

        valid = torch.ones_like(dones) if loss_mask is None else loss_mask
        not_done = (~dones & valid).to(dtype=values.dtype)
        deltas = rhos * (rewards + gamma * not_done * signs * next_values - values)
        deltas = torch.where(valid, deltas, 0.0)

        vs_minus_v = torch.zeros_like(values)
        acc = torch.zeros((bsz,), dtype=values.dtype, device=device)
        for t in range(seq_len - 1, -1, -1):
            acc = torch.where(valid[t], deltas[t] + gamma * not_done[t] * signs[t] * cs[t] * acc, 0.0)
            vs_minus_v[t] = acc

        vs = torch.where(valid, (values + vs_minus_v).clamp(-1.5, 1.5), values)
        next_vs = torch.zeros_like(vs)
        if seq_len > 1:
            next_vs[:-1] = vs[1:]
        if bootstrap_values is not None:
            next_vs[-1] = bootstrap_values.to(dtype=values.dtype, device=device)
        advantages = rhos * (rewards + gamma * not_done * signs * next_vs - values)
        return vs.detach(), torch.where(valid, advantages, 0.0).detach()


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
    loss_mask: torch.Tensor | None = None,
    set_policy: SetPolicyStats | None = None,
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
        loss_mask: 有效转移掩码 `[T, B]`，错误步以及已终止占位步为假。
        set_policy: 具有原生合法前缀的 Set 策略及参考策略统计。

    Returns:
        包含总损失及各分项的 `LossBreakdown`。
    """
    valid = torch.ones_like(dones) if loss_mask is None else loss_mask
    option_policy = (cand_mask.any(-1) if policy_mask is None else policy_mask) & valid
    set_active = torch.zeros_like(option_policy) if set_policy is None else set_policy.active & valid
    policy_active = option_policy | set_active
    log_probs = F.log_softmax(torch.where(cand_mask.any(-1, keepdim=True), logits.float(), 0.0), dim=-1)
    probs = log_probs.exp()
    safe_log_probs = torch.where(cand_mask, log_probs, torch.zeros_like(log_probs))
    safe_probs = torch.where(cand_mask, probs, torch.zeros_like(probs))
    with torch.no_grad():
        reg_log_probs = F.log_softmax(torch.where(cand_mask.any(-1, keepdim=True), reg_logits.float(), 0.0), dim=-1)
        safe_reg_log_probs = torch.where(cand_mask, reg_log_probs, torch.zeros_like(reg_log_probs))

    chosen_logp = safe_log_probs.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
    chosen_reg_logp = safe_reg_log_probs.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
    if set_policy is not None and set_policy.reg_logp is not None:
        chosen_logp = torch.where(set_active, set_policy.logp, chosen_logp)
        chosen_reg_logp = torch.where(set_active, set_policy.reg_logp, chosen_reg_logp)

    # R-NaD 奖励正则化：r'_t = r_t - eta * (log pi(a_t|o_t) - log pi_reg(a_t|o_t))
    log_ratio_to_reg = chosen_logp.detach() - chosen_reg_logp
    reg_penalty = torch.where(policy_active, log_ratio_to_reg.clamp(-5.0, 5.0), 0.0)
    shaped_rewards = torch.where(valid, raw_rewards - config.eta * reg_penalty, 0.0)
    target_logp = torch.where(policy_active, chosen_logp.detach(), behavior_logp)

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
        loss_mask=valid,
    )

    # NeuRD（Hennes et al. ICML 2020）：在合法动作中心化 logit 空间做带阈值门控的裁剪优势更新，
    # 防止已超过 ±neurd_clip 的 logit 被继续推向无穷大导致策略熵坍缩与损失震荡
    clipped_adv = advantages.clamp(-config.neurd_clip, config.neurd_clip)
    valid_f = cand_mask.to(dtype=torch.float32)
    safe_logits = torch.where(cand_mask, logits.float(), torch.zeros_like(logits.float()))
    mean_valid_logit = safe_logits.sum(dim=-1, keepdim=True) / valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    centered_logits = torch.where(cand_mask, safe_logits - mean_valid_logit, torch.zeros_like(safe_logits))
    chosen_centered = centered_logits.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
    if set_policy is not None:
        chosen_centered = torch.where(set_active, set_policy.centered, chosen_centered)

    neurd_gate = ((clipped_adv > 0.0) & (chosen_centered.detach() < config.neurd_clip)) | (
        (clipped_adv < 0.0) & (chosen_centered.detach() > -config.neurd_clip)
    )
    # 取消被采样动作本身的频率加权，低概率端截断逆权重以控制方差。
    if not 0.0 < config.neurd_p_min <= 1.0:
        raise ValueError("neurd_p_min 必须在 (0, 1] 内")
    inverse_behavior = behavior_logp.detach().exp().clamp_min(config.neurd_p_min).reciprocal()
    policy_loss = _masked_mean(-chosen_centered * clipped_adv * inverse_behavior * neurd_gate, policy_active)

    priv_v_loss = _masked_mean((v_priv.float() - vtrace_targets.float()).square(), valid)
    pub_target = vtrace_targets.float() if terminal_outcomes is None else terminal_outcomes.float()
    pub_v_loss = _masked_mean((v_pub.float() - pub_target).square(), valid)

    belief_bce = F.binary_cross_entropy_with_logits(
        belief_logits.float(),
        belief_targets.float(),
        reduction="none",
    )
    belief_loss = _masked_mean(belief_bce, belief_mask & valid.unsqueeze(-1))

    ent_per_step = -(safe_probs * safe_log_probs).sum(dim=-1)
    if set_policy is not None:
        ent_per_step = torch.where(set_active, set_policy.entropy, ent_per_step)
    entropy = _masked_mean(ent_per_step, policy_active)
    with torch.no_grad():
        option_kl = (safe_probs * (safe_log_probs - safe_reg_log_probs)).sum(dim=-1)
        # Set 的完整联合分布不可枚举，沿行为前缀估计并截断重要性权重。
        behavior_ratio = (target_logp - behavior_logp).clamp(-10.0, 10.0).exp()
        d = log_ratio_to_reg.clamp(-5.0, 5.0)
        sample_kl = behavior_ratio.clamp(max=1.0) * (torch.expm1(-d) + d)
        kl = _masked_mean(torch.where(set_active, sample_kl, option_kl), policy_active)
        gate_rate = _masked_mean(neurd_gate.float(), policy_active)
        clip_limit = min(config.vtrace_rho_bar, config.vtrace_c_bar)
        clip_rate = _masked_mean((behavior_ratio > clip_limit + 1e-6).float(), policy_active)

    total = (
        config.policy_coef * policy_loss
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
        kl_to_reg=kl,
        neurd_gate_rate=gate_rate,
        vtrace_clip_rate=clip_rate,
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
    option_mask: torch.Tensor | None = None,
    set_policy: SetPolicyStats | None = None,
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
        option_mask: 有监督标签的 Option 样本掩码。
        set_policy: 有监督标签的 Set 序列统计。

    Returns:
        包含总损失及各分项的 `LossBreakdown`。
    """
    log_probs = F.log_softmax(torch.where(cand_mask.any(-1, keepdim=True), option_logits.float(), 0.0), dim=-1)
    probs = log_probs.exp()
    safe_log_probs = torch.where(cand_mask, log_probs, torch.zeros_like(log_probs))
    safe_probs = torch.where(cand_mask, probs, torch.zeros_like(probs))

    valid_f = cand_mask.to(dtype=log_probs.dtype)
    valid_cnt = valid_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    one_hot = F.one_hot(teacher_actions.clamp_min(0), num_classes=option_logits.shape[-1]).to(dtype=log_probs.dtype)
    smooth_target = (1.0 - label_smoothing) * one_hot + label_smoothing * (valid_f / valid_cnt)
    policy_per_decision = -(smooth_target * safe_log_probs).sum(dim=-1)
    entropy_per_decision = -(safe_probs * safe_log_probs).sum(dim=-1)
    active = teacher_actions >= 0 if option_mask is None else option_mask
    if set_policy is not None:
        policy_per_decision = torch.where(set_policy.active, -set_policy.logp, policy_per_decision)
        entropy_per_decision = torch.where(set_policy.active, set_policy.entropy, entropy_per_decision)
        active = active | set_policy.active
    policy_loss = _masked_mean(policy_per_decision, active)

    priv_v_loss = F.mse_loss(v_priv.float(), outcomes.float())
    pub_v_loss = F.mse_loss(v_pub.float(), outcomes.float())

    belief_bce = F.binary_cross_entropy_with_logits(
        belief_logits.float(),
        belief_targets.float(),
        reduction="none",
    )
    bmask_f = belief_mask.to(dtype=belief_bce.dtype)
    belief_loss = (belief_bce * bmask_f).sum() / bmask_f.sum().clamp(min=1.0)

    entropy = _masked_mean(entropy_per_decision, active)

    total = policy_loss + 0.5 * priv_v_loss + 0.5 * pub_v_loss + 0.2 * belief_loss - entropy_coef * entropy
    return LossBreakdown(
        total=total,
        policy=policy_loss,
        priv_value=priv_v_loss,
        pub_value=pub_v_loss,
        belief=belief_loss,
        entropy=entropy,
    )
