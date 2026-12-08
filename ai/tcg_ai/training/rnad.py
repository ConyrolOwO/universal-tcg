"""Stage 1 轻度行为克隆与 Stage 2 非对称 R-NaD（NeuRD + V-trace）/ PPO-Clip 损失实现"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.distributed as dist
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
        pub_vtrace_mix: 独立公开 V-trace BCE 的权重，默认仅使用完赛标签。
        z_loss_weight: Option 候选 logsumexp 平方的正则权重。
        logit_l2_weight: 合法 Option 候选各 logit 平方的正则权重。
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
    pub_vtrace_mix: float = 0.0
    z_loss_weight: float = 0.0
    logit_l2_weight: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.pub_vtrace_mix <= 1.0:
            raise ValueError("pub_vtrace_mix 必须在 [0, 1] 内")


@dataclass
class LossBreakdown:
    """单步优化的联合损失与监控指标

    Attributes:
        total: 含各项权重的联合训练损失。
        policy: 有效策略步的行为克隆或强化学习损失。
        priv_value: 特权 Critic 的回报拟合误差。
        pub_value: 公开价值头的 BCE 监督。
        belief: 信念头的 BCE 监督。
        entropy: 有效决策步的策略熵。
        kl_to_reg: 主战体相对冻结参考策略的 KL。
        neurd_gate_rate: 当前策略更新的优势门控通过率。
        vtrace_clip_rate: 主战体重要性比率的裁剪比例。
        pre_clip_grad_norm: 固定槽梯度聚合后、裁剪前的参数梯度范数。
        aux_tempo: 带分量掩码的节奏辅助监督损失。
        z_loss: 有效 Option 步的 logsumexp 平方均值。
        logit_l2: 有效 Option 候选 logit 的均方。
    """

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
    aux_tempo: torch.Tensor | None = None
    z_loss: torch.Tensor | None = None
    logit_l2: torch.Tensor | None = None


@dataclass(frozen=True)
class SetPolicyStats:
    """记录指针或分配策略沿实际前缀的统计量

    Attributes:
        active: 有完整原生结构化轨迹的决策掩码。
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


def _masked_sum(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask, values, 0.0).sum()


def _global_counts(*counts: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], int]:
    totals = torch.stack(counts).detach()
    rank_count = dist.get_world_size() if dist.is_initialized() else 1
    if rank_count > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return totals.clamp_min(1).unbind(), rank_count


def _bce_sum(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    logits = torch.where(mask, logits.float(), 0.0)
    labels = torch.where(mask, labels.float(), 0.0)
    return _masked_sum(F.binary_cross_entropy_with_logits(logits, labels, reduction="none"), mask)


def _tempo_sum(tempo: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    delta_mask = mask[..., 0]
    delta = torch.where(delta_mask, tempo[..., 0].float(), 0.0)
    expected_delta = torch.where(delta_mask, targets[..., 0].float(), 0.0)
    errors = F.smooth_l1_loss(delta, expected_delta, reduction="none")
    return _masked_sum(errors, delta_mask) + _bce_sum(tempo[..., 1:], targets[..., 1:], mask[..., 1:])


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
    """一次更新的 V-trace 标签、公开监督和跨 rank 归一化分母

    Attributes:
        valid: 全部有效转移，包含对手行动。
        policy_active: 仅训练方的有效策略步。
        set_active: 有完整轨迹的指针或分配步。
        belief_mask: 可监督信念槽位。
        priv_value: 带正则奖励的特权 V-trace 目标。
        pub_value: 整局真实终局期望得分。
        pub_value_mask: 可用真实终局标签的状态。
        pub_vtrace: 可选的独立公开 V-trace 目标。
        aux_tempo: 三维节奏标签。
        aux_tempo_mask: 三个节奏分量各自的有效掩码。
        policy_advantage: 裁剪后的策略优势。
        denom_policy: 全局有效策略步数，至少为一。
        denom_valid: 全局有效转移数，至少为一。
        denom_pub_value: 全局已完赛监督状态数，至少为一。
        denom_belief: 全局可监督信念槽位数，至少为一。
        denom_aux_tempo: 全局可监督节奏分量数，至少为一。
        denom_option: 全局有效 Option 步数，至少为一。
        denom_option_logits: 全局有效 Option logit 数，至少为一。
        ddp_scale: 补偿梯度平均的 rank 数。
        kl_to_reg: 参考策略 KL 的本 rank 贡献。
        vtrace_clip_rate: V-trace 比率裁剪率的本 rank 贡献。
    """

    valid: torch.Tensor
    policy_active: torch.Tensor
    set_active: torch.Tensor
    belief_mask: torch.Tensor
    priv_value: torch.Tensor
    pub_value: torch.Tensor
    pub_value_mask: torch.Tensor
    pub_vtrace: torch.Tensor | None
    aux_tempo: torch.Tensor
    aux_tempo_mask: torch.Tensor
    policy_advantage: torch.Tensor
    denom_policy: torch.Tensor
    denom_valid: torch.Tensor
    denom_pub_value: torch.Tensor
    denom_belief: torch.Tensor
    denom_aux_tempo: torch.Tensor
    denom_option: torch.Tensor
    denom_option_logits: torch.Tensor
    ddp_scale: int
    kl_to_reg: torch.Tensor
    vtrace_clip_rate: torch.Tensor

    def time_slice(self, steps: slice) -> RNaDTargets:
        """切分时间轴并沿用本次更新的全局损失分母

        Args:
            steps: 当前块覆盖的时间步。

        Returns:
            当前块使用的目标与掩码。
        """
        return replace(
            self,
            valid=self.valid[steps],
            policy_active=self.policy_active[steps],
            set_active=self.set_active[steps],
            belief_mask=self.belief_mask[steps],
            priv_value=self.priv_value[steps],
            pub_value=self.pub_value[steps],
            pub_value_mask=self.pub_value_mask[steps],
            pub_vtrace=None if self.pub_vtrace is None else self.pub_vtrace[steps],
            aux_tempo=self.aux_tempo[steps],
            aux_tempo_mask=self.aux_tempo_mask[steps],
            policy_advantage=self.policy_advantage[steps],
        )


def _masked_option_logp(logits: torch.Tensor, cand_mask: torch.Tensor) -> torch.Tensor:
    masked = logits.float().masked_fill(~cand_mask, -torch.inf)
    safe_logits = torch.where(cand_mask.any(-1, keepdim=True), masked, 0.0)
    return torch.where(cand_mask, F.log_softmax(safe_logits, dim=-1), 0.0)


def _choose(
    options: torch.Tensor, actions: torch.Tensor, set_active: torch.Tensor, set_values: torch.Tensor | None
) -> torch.Tensor:
    chosen = options.gather(dim=-1, index=actions.clamp(0, options.shape[-1] - 1).unsqueeze(-1)).squeeze(-1)
    if set_values is not None:
        chosen = torch.where(set_active, set_values, chosen)
    return chosen


def _tempo_labels(
    valid: torch.Tensor, target: torch.Tensor | None, mask: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    if target is None or mask is None:
        if target is not None or mask is not None:
            raise ValueError("节奏监督需要同时提供三维标签与掩码")
        shape = (*valid.shape, 3)
        return valid.new_zeros(shape, dtype=torch.float32), valid.new_zeros(shape)
    return target, mask & valid.unsqueeze(-1)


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
    *,
    actor_mask: torch.Tensor | None = None,
    terminal_outcome_mask: torch.Tensor | None = None,
    aux_tempo_target: torch.Tensor | None = None,
    aux_tempo_mask: torch.Tensor | None = None,
    public_values: torch.Tensor | None = None,
    public_bootstrap_values: torch.Tensor | None = None,
    extra_pub_value_count: torch.Tensor | None = None,
    extra_aux_tempo_count: torch.Tensor | None = None,
) -> RNaDTargets:
    """由完整轨迹构造训练方优势与独立的价值监督

    Args:
        logits: 学习策略的 Option logits。
        reg_logits: 参考策略的 Option logits。
        actions: 实际 Option 索引，其他形态使用占位索引。
        cand_mask: 各行合法的候选掩码。
        behavior_logp: 各席实际行为策略的对数概率。
        raw_rewards: 各步相对当前行动者的原始奖励。
        dones: 各步终局掩码。
        v_priv: 用于正则化 V-trace 的特权估值。
        terminal_outcomes: 整局期望得分标签，取值为 0、0.5 或 1。
        belief_mask: 对手未知池的有效槽位。
        config: 损失与 V-trace 超参数。
        acting_seats: 各步行动席位。
        bootstrap_values: 切片末尾的下一状态特权估值。
        bootstrap_seats: 下一状态的行动席位。
        policy_mask: 有效 Option 更新掩码。
        loss_mask: 有效转移掩码，包含合法对手行动。
        set_policy: 指针与分配的行为前缀统计。
        actor_mask: 可训练席位的行动掩码。对手动作仍参与价值回传。
        terminal_outcome_mask: 已获得可信终局标签的状态。
        aux_tempo_target: 三维节奏标签。
        aux_tempo_mask: 三个节奏分量的有效掩码。
        public_values: 启用公开 V-trace 混合时的独立公开估值。
        public_bootstrap_values: 切片末尾的下一状态公开估值。
        extra_pub_value_count: 额外完赛公开样本的本地有效标签数。
        extra_aux_tempo_count: 额外完赛公开样本的本地有效节奏标签数。

    Returns:
        与参数梯度断开的完整更新目标。

    Raises:
        ValueError: 策略模式不受支持，或指定了公开 V-trace 但缺少公开估值。
    """
    valid = torch.ones_like(dones) if loss_mask is None else loss_mask
    option_policy = cand_mask.any(-1) & valid
    if policy_mask is not None:
        option_policy = option_policy & policy_mask
    set_active = torch.zeros_like(option_policy) if set_policy is None else set_policy.active & valid
    policy_active = option_policy | set_active
    if actor_mask is not None:
        policy_active = policy_active & actor_mask
    option_active = policy_active & ~set_active
    valid_logits = cand_mask & option_active.unsqueeze(-1)
    belief_active = belief_mask & valid.unsqueeze(-1)
    tempo_target, tempo_mask = _tempo_labels(valid, aux_tempo_target, aux_tempo_mask)
    if terminal_outcomes is None:
        pub_mask = torch.zeros_like(valid)
        terminal_outcomes = torch.zeros_like(v_priv)
    else:
        pub_mask = valid if terminal_outcome_mask is None else valid & terminal_outcome_mask

    log_probs = _masked_option_logp(logits, cand_mask)
    reg_log_probs = _masked_option_logp(reg_logits, cand_mask)
    chosen_logp = _choose(log_probs, actions, set_active, None if set_policy is None else set_policy.logp)
    chosen_reg_logp = _choose(reg_log_probs, actions, set_active, None if set_policy is None else set_policy.reg_logp)
    log_ratio_to_reg = chosen_logp - chosen_reg_logp
    reg_penalty = torch.where(policy_active, log_ratio_to_reg.clamp(-5.0, 5.0), 0.0)
    shaped_rewards = torch.where(valid, raw_rewards - config.eta * reg_penalty, 0.0)
    # 冻结对手的目标策略与行为策略相同，保留其零和转移并取重要性比率一。
    target_logp = torch.where(policy_active, chosen_logp, behavior_logp)

    trace_args = dict(
        behavior_logp=behavior_logp,
        target_logp=target_logp,
        dones=dones,
        gamma=config.gamma,
        rho_bar=config.vtrace_rho_bar,
        c_bar=config.vtrace_c_bar,
        acting_seats=acting_seats,
        bootstrap_seats=bootstrap_seats,
        loss_mask=valid,
    )
    vtrace_targets, advantages = compute_vtrace_targets(
        **trace_args, rewards=shaped_rewards, values=v_priv, bootstrap_values=bootstrap_values
    )
    pub_vtrace = None
    if config.pub_vtrace_mix > 0.0:
        if public_values is None:
            raise ValueError("公开 V-trace 混合需要独立公开估值")
        public_returns, _ = compute_vtrace_targets(
            **trace_args, rewards=raw_rewards, values=public_values, bootstrap_values=public_bootstrap_values
        )
        pub_vtrace = (public_returns.float().clamp(-1.0, 1.0) + 1.0) * 0.5

    if config.policy_mode == "neurd":
        if not 0.0 < config.neurd_p_min <= 1.0:
            raise ValueError("neurd_p_min 必须在 (0, 1] 内")
        advantages = advantages * behavior_logp.exp().clamp_min(config.neurd_p_min).reciprocal()
    elif config.policy_mode != "vtrace_pg":
        raise ValueError(f"不支持的 policy_mode：{config.policy_mode}")

    pub_count = pub_mask.sum()
    tempo_count = tempo_mask.sum()
    if extra_pub_value_count is not None:
        pub_count = pub_count + extra_pub_value_count
    if extra_aux_tempo_count is not None:
        tempo_count = tempo_count + extra_aux_tempo_count
    counts, scale = _global_counts(
        policy_active.sum(),
        valid.sum(),
        pub_count,
        belief_active.sum(),
        tempo_count,
        option_active.sum(),
        valid_logits.sum(),
    )
    denom_policy, denom_valid, denom_pub_value, denom_belief, denom_tempo, denom_option, denom_logits = counts
    option_kl = (torch.where(cand_mask, log_probs.exp(), 0.0) * (log_probs - reg_log_probs)).sum(dim=-1)
    behavior_ratio = (target_logp - behavior_logp).clamp(-10.0, 10.0).exp()
    d = log_ratio_to_reg.clamp(-5.0, 5.0)
    sample_kl = behavior_ratio.clamp(max=1.0) * (torch.expm1(-d) + d)
    kl = _masked_sum(torch.where(set_active, sample_kl, option_kl), policy_active) * scale / denom_policy
    clip_limit = min(config.vtrace_rho_bar, config.vtrace_c_bar)
    clip_rate = _masked_sum((behavior_ratio > clip_limit + 1e-6).float(), policy_active) * scale / denom_policy

    return RNaDTargets(
        valid=valid,
        policy_active=policy_active,
        set_active=set_active,
        belief_mask=belief_active,
        priv_value=vtrace_targets.float(),
        pub_value=terminal_outcomes.float(),
        pub_value_mask=pub_mask,
        pub_vtrace=pub_vtrace,
        aux_tempo=tempo_target,
        aux_tempo_mask=tempo_mask,
        policy_advantage=advantages.clamp(-config.neurd_clip, config.neurd_clip),
        denom_policy=denom_policy,
        denom_valid=denom_valid,
        denom_pub_value=denom_pub_value,
        denom_belief=denom_belief,
        denom_aux_tempo=denom_tempo,
        denom_option=denom_option,
        denom_option_logits=denom_logits,
        ddp_scale=scale,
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
    *,
    aux_tempo: torch.Tensor | None = None,
    actor_mask: torch.Tensor | None = None,
) -> LossBreakdown:
    """以全局分母计算一个时间块可累加的损失

    Args:
        logits: 时间块的 Option logits。
        actions: 时间块的动作索引。
        cand_mask: 时间块的合法候选掩码。
        v_priv: 当前特权 Critic 估值。
        v_pub: 当前公开价值原始 logit。
        belief_logits: 当前信念 logits。
        belief_targets: 当前块的信念真值。
        config: 损失超参数。
        targets: 已切分的目标与全局分母。
        set_policy: 当前块结构化策略的可微统计量。
        aux_tempo: 当前块三维节奏输出。
        actor_mask: 当前块训练方行动掩码，须与构造目标时使用的掩码一致。

    Returns:
        可以逐块累加和反向传播的损失分项。
    """
    active = targets.policy_active
    if actor_mask is not None:
        active = active & actor_mask
    set_active = targets.set_active
    advantage = targets.policy_advantage
    scale = targets.ddp_scale
    log_probs = _masked_option_logp(logits, cand_mask)
    safe_logits = torch.where(cand_mask, logits.float(), 0.0)
    if config.policy_mode == "vtrace_pg":
        score = _choose(log_probs, actions, set_active, None if set_policy is None else set_policy.logp)
        gate = active
    else:
        mean_logit = safe_logits.sum(dim=-1, keepdim=True) / cand_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        centered = torch.where(cand_mask, safe_logits - mean_logit, 0.0)
        score = _choose(centered, actions, set_active, None if set_policy is None else set_policy.centered)
        detached = score.detach()
        gate = ((advantage > 0.0) & (detached < config.neurd_clip)) | (
            (advantage < 0.0) & (detached > -config.neurd_clip)
        )

    policy_loss = _masked_sum(-score * advantage * gate, active) * scale / targets.denom_policy
    priv_v_loss = (
        _masked_sum((v_priv.float() - targets.priv_value).square(), targets.valid) * scale / targets.denom_valid
    )
    pub_v_loss = _bce_sum(v_pub, targets.pub_value, targets.pub_value_mask) * scale / targets.denom_pub_value
    if targets.pub_vtrace is not None:
        bootstrap_loss = _bce_sum(v_pub, targets.pub_vtrace, targets.valid) * scale / targets.denom_valid
        pub_v_loss = (1.0 - config.pub_vtrace_mix) * pub_v_loss + config.pub_vtrace_mix * bootstrap_loss
    belief_loss = _bce_sum(belief_logits, belief_targets, targets.belief_mask) * scale / targets.denom_belief
    tempo_loss = pub_v_loss.new_zeros(())
    if aux_tempo is not None:
        tempo_loss = _tempo_sum(aux_tempo, targets.aux_tempo, targets.aux_tempo_mask) * scale / targets.denom_aux_tempo

    safe_probs = torch.where(cand_mask, log_probs.exp(), 0.0)
    ent_per_step = -(safe_probs * log_probs).sum(dim=-1)
    if set_policy is not None:
        ent_per_step = torch.where(set_active, set_policy.entropy, ent_per_step)
    entropy = _masked_sum(ent_per_step, active) * scale / targets.denom_policy
    gate_rate = (active & gate).sum().float() * scale / targets.denom_policy

    option = active & ~set_active
    z_loss = policy_loss.new_zeros(())
    if config.z_loss_weight > 0.0:
        eligible = option.unsqueeze(-1)
        partition = torch.where(eligible, safe_logits.masked_fill(~cand_mask, -torch.inf), 0.0).logsumexp(-1)
        z_loss = _masked_sum(partition.square(), option) * scale / targets.denom_option
    logit_l2 = policy_loss.new_zeros(())
    if config.logit_l2_weight > 0.0:
        logit_l2 = (
            _masked_sum(safe_logits.square(), cand_mask & option.unsqueeze(-1)) * scale / targets.denom_option_logits
        )

    total = (
        config.policy_coef * policy_loss
        + config.priv_value_coef * priv_v_loss
        + config.pub_value_coef * pub_v_loss
        + config.belief_coef * belief_loss
        + config.aux_tempo_coef * tempo_loss
        + config.z_loss_weight * z_loss
        + config.logit_l2_weight * logit_l2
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
        aux_tempo=tempo_loss,
        z_loss=z_loss,
        logit_l2=logit_l2,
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
    *,
    actor_mask: torch.Tensor | None = None,
    terminal_outcome_mask: torch.Tensor | None = None,
    aux_tempo: torch.Tensor | None = None,
    aux_tempo_target: torch.Tensor | None = None,
    aux_tempo_mask: torch.Tensor | None = None,
    public_values: torch.Tensor | None = None,
    public_bootstrap_values: torch.Tensor | None = None,
) -> LossBreakdown:
    """计算完整轨迹的非对称 R-NaD 联合损失

    Args:
        logits: 当前 Option 策略 logits。
        reg_logits: 冻结参考策略的 Option logits。
        actions: 实际 Option 动作索引。
        cand_mask: 合法候选掩码。
        behavior_logp: 各方实际行为策略的对数概率。
        raw_rewards: 相对行动席位的原始奖励。
        dones: 终局掩码。
        v_priv: 特权 Critic 输出。
        v_pub: 公开价值原始 logit。
        terminal_outcomes: 已完成对局的期望得分标签。
        belief_logits: 信念头 logits。
        belief_targets: 信念头手牌真值。
        belief_mask: 对手未知池有效槽掩码。
        config: R-NaD 超参数。
        acting_seats: 各步行动席位。
        bootstrap_values: 切片末尾的下一状态特权估值。
        bootstrap_seats: 切片末尾的下一状态行动席位。
        policy_mask: Option 策略步掩码。
        loss_mask: 有效转移掩码。
        set_policy: 指针与分配策略统计。
        actor_mask: 标记参与策略更新的行动席位。
        terminal_outcome_mask: 已获得可信终局标签的状态。
        aux_tempo: 三维节奏预测。
        aux_tempo_target: 三维节奏标签。
        aux_tempo_mask: 节奏分量有效掩码。
        public_values: 启用公开 V-trace 混合时的独立公开估值。
        public_bootstrap_values: 切片末尾的下一状态公开估值。

    Returns:
        总损失和各项损失监控值。
    """
    targets = prepare_rnad_targets(
        logits,
        reg_logits,
        actions,
        cand_mask,
        behavior_logp,
        raw_rewards,
        dones,
        v_priv,
        terminal_outcomes,
        belief_mask,
        config,
        acting_seats,
        bootstrap_values,
        bootstrap_seats,
        policy_mask,
        loss_mask,
        set_policy,
        actor_mask=actor_mask,
        terminal_outcome_mask=terminal_outcome_mask,
        aux_tempo_target=aux_tempo_target,
        aux_tempo_mask=aux_tempo_mask,
        public_values=public_values,
        public_bootstrap_values=public_bootstrap_values,
    )
    loss = compute_rnad_chunk_loss(
        logits,
        actions,
        cand_mask,
        v_priv,
        v_pub,
        belief_logits,
        belief_targets,
        config,
        targets,
        set_policy,
        aux_tempo=aux_tempo,
        actor_mask=actor_mask,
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
    *,
    teacher_policy: torch.Tensor | None = None,
    is_random_explore: torch.Tensor | None = None,
    skip_random_explore: bool = False,
    outcome_valid: torch.Tensor | None = None,
    aux_tempo: torch.Tensor | None = None,
    aux_tempo_target: torch.Tensor | None = None,
    aux_tempo_mask: torch.Tensor | None = None,
) -> LossBreakdown:
    """使用软教师策略及完整对局标签进行 Stage 1 监督

    Args:
        option_logits: Option 头的输出。
        teacher_actions: Rust 教师动作索引，未监督行填负数。
        cand_mask: 合法候选掩码。
        v_priv: 特权 Critic 价值输出。
        v_pub: 公开价值原始 logit。
        outcomes: 终局期望得分，取值为 0、0.5 或 1。
        belief_logits: 信念头 logits。
        belief_targets: 信念头手牌真值。
        belief_mask: 未知池有效槽位。
        label_smoothing: 合法候选内的标签平滑系数。
        entropy_coef: 高熵正则系数。
        option_mask: 有监督标签的 Option 样本掩码。
        set_policy: 指针或分配的完整动作统计。
        teacher_policy: 探索覆盖前的教师软策略。
        is_random_explore: 执行随机探索动作的行。
        skip_random_explore: 是否跳过随机探索步的 Option 策略监督。
        outcome_valid: 可用终局标签的行。
        aux_tempo: 三维节奏预测。
        aux_tempo_target: 三维节奏标签。
        aux_tempo_mask: 节奏分量有效掩码。

    Returns:
        总损失及各分项。四种策略共享一个跨 rank 有效步分母。
    """
    log_probs = _masked_option_logp(option_logits, cand_mask)
    safe_probs = torch.where(cand_mask, log_probs.exp(), 0.0)
    if teacher_policy is None:
        labels = F.one_hot(teacher_actions.clamp_min(0), num_classes=option_logits.shape[-1]).float()
    else:
        labels = teacher_policy.float()
    valid = cand_mask.float()
    smooth = (1.0 - label_smoothing) * labels + label_smoothing * valid / valid.sum(-1, keepdim=True).clamp_min(1.0)
    policy_per_decision = -(smooth * log_probs).sum(dim=-1)
    entropy_per_decision = -(safe_probs * log_probs).sum(dim=-1)
    active = cand_mask.any(-1) & (teacher_actions >= 0 if option_mask is None else option_mask)
    if skip_random_explore and is_random_explore is not None:
        active = active & ~is_random_explore
    if set_policy is not None:
        policy_per_decision = torch.where(set_policy.active, -set_policy.logp, policy_per_decision)
        entropy_per_decision = torch.where(set_policy.active, set_policy.entropy, entropy_per_decision)
        active = active | set_policy.active

    all_rows = torch.ones_like(active)
    observed = all_rows if outcome_valid is None else outcome_valid
    tempo_target, tempo_mask = _tempo_labels(all_rows, aux_tempo_target, aux_tempo_mask)
    counts, scale = _global_counts(active.sum(), observed.sum(), belief_mask.sum(), tempo_mask.sum())
    denom_policy, denom_value, denom_belief, denom_tempo = counts
    policy_loss = _masked_sum(policy_per_decision, active) * scale / denom_policy
    entropy = _masked_sum(entropy_per_decision, active) * scale / denom_policy
    priv_label = torch.where(observed, outcomes.float() * 2.0 - 1.0, 0.0)
    priv_loss = _masked_sum((v_priv.float() - priv_label).square(), observed) * scale / denom_value
    pub_loss = _bce_sum(v_pub, outcomes, observed) * scale / denom_value
    belief_loss = _bce_sum(belief_logits, belief_targets, belief_mask) * scale / denom_belief
    tempo_loss = pub_loss.new_zeros(())
    if aux_tempo is not None:
        tempo_loss = _tempo_sum(aux_tempo, tempo_target, tempo_mask) * scale / denom_tempo
    total = policy_loss + 0.5 * (priv_loss + pub_loss) + 0.2 * belief_loss + 0.05 * tempo_loss - entropy_coef * entropy
    return LossBreakdown(
        total=total,
        policy=policy_loss,
        priv_value=priv_loss,
        pub_value=pub_loss,
        belief=belief_loss,
        entropy=entropy,
        aux_tempo=tempo_loss,
    )
