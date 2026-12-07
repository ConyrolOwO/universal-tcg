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
        policy_mode: 策略更新形式；默认 `"vtrace_pg"`（R-NaD 奖励正则 + 截断 V-trace 策略梯度，
            梯度天然有界且兼容 `Option` / 多步 `Set`），可选 `"neurd"` 作为消融对照。
        neurd_clip: 策略优势（及 `"neurd"` 模式下逆概率乘积与门控）的硬裁剪上限。
        neurd_p_min: `"neurd"` 消融模式下采样动作概率下限，用于截断逆概率权重。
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
    policy_mode: str = "vtrace_pg"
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


@dataclass(frozen=True)
class RNaDTargets:
    """一次更新的全视界 V-trace 标签、有效样本和归一化分母

    Attributes:
        valid: 有效转移掩码。
        policy_active: 有效 Option 或 Set 决策掩码。
        set_active: 已记录原生前缀的有效 Set 决策掩码。
        belief_mask: 有效转移上的可监督信念槽位。
        priv_value: 特权 V-trace 价值目标。
        pub_value: 公开价值目标。
        policy_advantage: 按策略模式裁剪后的优势系数。
        denom_policy: 全视界有效策略决策数，至少为一。
        denom_valid: 全视界有效转移数，至少为一。
        denom_belief: 全视界可监督信念槽位数，至少为一。
        kl_to_reg: 全视界的参考策略 KL 监控值。
        vtrace_clip_rate: 全视界的重要性比率裁剪率。
    """

    valid: torch.Tensor
    policy_active: torch.Tensor
    set_active: torch.Tensor
    belief_mask: torch.Tensor
    priv_value: torch.Tensor
    pub_value: torch.Tensor
    policy_advantage: torch.Tensor
    denom_policy: torch.Tensor
    denom_valid: torch.Tensor
    denom_belief: torch.Tensor
    kl_to_reg: torch.Tensor
    vtrace_clip_rate: torch.Tensor

    def time_slice(self, steps: slice) -> RNaDTargets:
        """切分时间轴并沿用全视界的损失分母与诊断值

        Args:
            steps: 当前微批覆盖的时间步。

        Returns:
            当前微批使用的目标与掩码。
        """
        return RNaDTargets(
            self.valid[steps],
            self.policy_active[steps],
            self.set_active[steps],
            self.belief_mask[steps],
            self.priv_value[steps],
            self.pub_value[steps],
            self.policy_advantage[steps],
            self.denom_policy,
            self.denom_valid,
            self.denom_belief,
            self.kl_to_reg,
            self.vtrace_clip_rate,
        )


def _masked_option_logp(logits: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
    safe_logits = torch.where(cand_mask.any(-1, keepdim=True), logits.float(), 0.0)
    return torch.where(cand_mask, F.log_softmax(safe_logits, dim=-1), 0.0)


def _choose(
    options: torch.Tensor, actions: torch.Tensor, set_active: torch.Tensor, set_values: torch.Tensor | None
) -> torch.Tensor:
    chosen = options.gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1)
    if set_values is not None:
        chosen = torch.where(set_active, set_values, chosen)
    return chosen


@torch.no_grad()
def prepare_rnad_targets(
    logits: torch.Tensor,
    reg_logits: torch.Tensor,
    actions: torch.Tensor,
    cand_mask: torch.Tensor,
    behavior_logp: torch.Tensor,
    raw_rewards: torch.Tensor,
    dones: torch.Tensor,
    v_priv: torch.Tensor,
    terminal_outcomes: torch.Tensor | None,
    belief_mask: torch.Tensor,
    config: RNaDConfig,
    acting_seats: torch.Tensor | None = None,
    bootstrap_values: torch.Tensor | None = None,
    bootstrap_seats: torch.Tensor | None = None,
    policy_mask: torch.Tensor | None = None,
    loss_mask: torch.Tensor | None = None,
    set_policy: SetPolicyStats | None = None,
) -> RNaDTargets:
    """由完整轨迹构造奖励、V-trace 目标及损失分母

    Args:
        logits: 学习策略的 Option logits。
        reg_logits: 参考策略的 Option logits。
        actions: 实际 Option 索引，其他决策使用占位索引。
        cand_mask: 合法候选掩码。
        behavior_logp: 行为策略对实际动作的对数概率。
        raw_rewards: 各步当前行动者的奖励。
        dones: 各步终局掩码。
        v_priv: 全视界特权 Critic 估值。
        terminal_outcomes: 可选的公开价值监督标签。
        belief_mask: 可监督信念槽位。
        config: 损失与 V-trace 超参数。
        acting_seats: 各步行动席位。
        bootstrap_values: 切片末尾的下一状态估值。
        bootstrap_seats: 下一状态的行动席位。
        policy_mask: 有效 Option 更新掩码。
        loss_mask: 有效转移掩码。
        set_policy: 实际 Set 序列的学习策略与参考策略统计。

    Returns:
        与参数梯度断开的完整更新目标。
    """
    valid = torch.ones_like(dones) if loss_mask is None else loss_mask
    option_policy = (cand_mask.any(-1) if policy_mask is None else policy_mask) & valid
    set_active = torch.zeros_like(option_policy) if set_policy is None else set_policy.active & valid
    policy_active = option_policy | set_active
    belief_active = belief_mask & valid.unsqueeze(-1)

    log_probs = _masked_option_logp(logits, cand_mask)
    reg_log_probs = _masked_option_logp(reg_logits, cand_mask)
    chosen_logp = _choose(log_probs, actions, set_active, None if set_policy is None else set_policy.logp)
    chosen_reg_logp = _choose(reg_log_probs, actions, set_active, None if set_policy is None else set_policy.reg_logp)
    log_ratio_to_reg = chosen_logp - chosen_reg_logp
    reg_penalty = torch.where(policy_active, log_ratio_to_reg.clamp(-5.0, 5.0), 0.0)
    shaped_rewards = torch.where(valid, raw_rewards - config.eta * reg_penalty, 0.0)
    target_logp = torch.where(policy_active, chosen_logp, behavior_logp)

    vtrace_targets, advantages = compute_vtrace_targets(
        behavior_logp=behavior_logp,
        target_logp=target_logp,
        rewards=shaped_rewards,
        values=v_priv,
        dones=dones,
        gamma=config.gamma,
        rho_bar=config.vtrace_rho_bar,
        c_bar=config.vtrace_c_bar,
        acting_seats=acting_seats,
        bootstrap_values=bootstrap_values,
        bootstrap_seats=bootstrap_seats,
        loss_mask=valid,
    )
    if config.policy_mode == "neurd":
        if not 0.0 < config.neurd_p_min <= 1.0:
            raise ValueError("neurd_p_min 必须在 (0, 1] 内")
        inverse_behavior = behavior_logp.exp().clamp_min(config.neurd_p_min).reciprocal()
        advantages = advantages * inverse_behavior
    elif config.policy_mode != "vtrace_pg":
        raise ValueError(f"不支持的 policy_mode：{config.policy_mode}")

    safe_probs = torch.where(cand_mask, log_probs.exp(), 0.0)
    option_kl = (safe_probs * (log_probs - reg_log_probs)).sum(dim=-1)
    # Set 采用沿行为前缀的估计，重要性权重和参考比率按原公式截断。
    behavior_ratio = (target_logp - behavior_logp).clamp(-10.0, 10.0).exp()
    d = log_ratio_to_reg.clamp(-5.0, 5.0)
    sample_kl = behavior_ratio.clamp(max=1.0) * (torch.expm1(-d) + d)
    kl = _masked_mean(torch.where(set_active, sample_kl, option_kl), policy_active)
    clip_limit = min(config.vtrace_rho_bar, config.vtrace_c_bar)
    clip_rate = _masked_mean((behavior_ratio > clip_limit + 1e-6).float(), policy_active)

    return RNaDTargets(
        valid=valid,
        policy_active=policy_active,
        set_active=set_active,
        belief_mask=belief_active,
        priv_value=vtrace_targets.float(),
        pub_value=(vtrace_targets if terminal_outcomes is None else terminal_outcomes).float(),
        policy_advantage=advantages.clamp(-config.neurd_clip, config.neurd_clip),
        denom_policy=policy_active.sum().clamp_min(1),
        denom_valid=valid.sum().clamp_min(1),
        denom_belief=belief_active.sum().clamp_min(1),
        kl_to_reg=kl,
        vtrace_clip_rate=clip_rate,
    )


def compute_rnad_chunk_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    cand_mask: torch.Tensor,
    v_priv: torch.Tensor,
    v_pub: torch.Tensor,
    belief_logits: torch.Tensor,
    belief_targets: torch.Tensor,
    config: RNaDConfig,
    targets: RNaDTargets,
    set_policy: SetPolicyStats | None = None,
) -> LossBreakdown:
    """按全视界分母计算一个时间块对总损失的贡献

    Args:
        logits: 时间块的 Option logits。
        actions: 时间块的动作索引。
        cand_mask: 时间块的合法候选掩码。
        v_priv: 当前特权 Critic 估值。
        v_pub: 当前公开价值估值。
        belief_logits: 当前信念 logits。
        belief_targets: 当前块的信念真值。
        config: 损失超参数。
        targets: 已切分的目标与全视界分母。
        set_policy: 当前块 Set 策略的可微统计量。

    Returns:
        可以逐块累加并直接反传的损失分项。
    """
    active = targets.policy_active
    set_active = targets.set_active
    advantage = targets.policy_advantage
    log_probs = _masked_option_logp(logits, cand_mask)
    if config.policy_mode == "vtrace_pg":
        score = _choose(log_probs, actions, set_active, None if set_policy is None else set_policy.logp)
        gate = active
    else:
        safe_logits = torch.where(cand_mask, logits.float(), 0.0)
        mean_logit = safe_logits.sum(dim=-1, keepdim=True) / cand_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        centered = torch.where(cand_mask, safe_logits - mean_logit, 0.0)
        score = _choose(centered, actions, set_active, None if set_policy is None else set_policy.centered)
        detached = score.detach()
        gate = ((advantage > 0.0) & (detached < config.neurd_clip)) | (
            (advantage < 0.0) & (detached > -config.neurd_clip)
        )

    policy_loss = torch.where(active, -score * advantage * gate, 0.0).sum() / targets.denom_policy
    priv_errors = (v_priv.float() - targets.priv_value).square()
    pub_errors = (v_pub.float() - targets.pub_value).square()
    priv_v_loss = torch.where(targets.valid, priv_errors, 0.0).sum() / targets.denom_valid
    pub_v_loss = torch.where(targets.valid, pub_errors, 0.0).sum() / targets.denom_valid
    belief_bce = F.binary_cross_entropy_with_logits(belief_logits.float(), belief_targets.float(), reduction="none")
    belief_loss = torch.where(targets.belief_mask, belief_bce, 0.0).sum() / targets.denom_belief
    safe_probs = torch.where(cand_mask, log_probs.exp(), 0.0)
    ent_per_step = -(safe_probs * log_probs).sum(dim=-1)
    if set_policy is not None:
        ent_per_step = torch.where(set_active, set_policy.entropy, ent_per_step)
    entropy = torch.where(active, ent_per_step, 0.0).sum() / targets.denom_policy
    gate_rate = (active & gate).sum().float() / targets.denom_policy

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
        neurd_gate_rate=gate_rate,
    )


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

    targets = prepare_rnad_targets(
        logits=logits,
        reg_logits=reg_logits,
        actions=actions,
        cand_mask=cand_mask,
        behavior_logp=behavior_logp,
        raw_rewards=raw_rewards,
        dones=dones,
        v_priv=v_priv,
        terminal_outcomes=terminal_outcomes,
        belief_mask=belief_mask,
        config=config,
        acting_seats=acting_seats,
        bootstrap_values=bootstrap_values,
        bootstrap_seats=bootstrap_seats,
        policy_mask=policy_mask,
        loss_mask=loss_mask,
        set_policy=set_policy,
    )
    loss = compute_rnad_chunk_loss(
        logits, actions, cand_mask, v_priv, v_pub, belief_logits, belief_targets, config, targets, set_policy
    )
    loss.kl_to_reg = targets.kl_to_reg
    loss.vtrace_clip_rate = targets.vtrace_clip_rate
    return loss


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
