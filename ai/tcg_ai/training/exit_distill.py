"""用公开搜索轨迹蒸馏策略并重校准公开价值头"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tcg_ai.contracts import OPP_BELIEF_SLOTS, ChoiceSchemaKind

if TYPE_CHECKING:
    from tcg_ai.contracts import PublicObsBatch
    from tcg_ai.model.network import TcgPolicyValueNet
    from tcg_ai.training.runner import SetDecisions


@dataclass(frozen=True)
class ExitDistillConfig:
    """ExIt 蒸馏与重校准的损失配置

    Attributes:
        policy_coef: Option 软目标交叉熵权重。
        set_coef: Set 序列负对数似然权重。
        value_coef: 公开价值均方误差权重。
        search_value_weight: 价值标签中搜索估值的占比。
        belief_mode: 使用冻结参考模型的 KL 约束，或冻结学习器的信念头。
        belief_anchor_coef: 锚定模式下有效信念槽的伯努利 KL 权重。
        entropy_coef: Option 策略熵正则权重。
    """

    policy_coef: float = 1.0
    set_coef: float = 1.0
    value_coef: float = 1.0
    search_value_weight: float = 0.25
    belief_mode: Literal["anchor_kl", "freeze"] = "anchor_kl"
    belief_anchor_coef: float = 0.5
    entropy_coef: float = 0.005

    def __post_init__(self) -> None:
        if not 0.0 <= self.search_value_weight <= 1.0:
            raise ValueError("search_value_weight 必须位于 [0, 1]")
        if self.belief_mode not in ("anchor_kl", "freeze"):
            raise ValueError("belief_mode 必须为 anchor_kl 或 freeze")
        for weight in (self.policy_coef, self.set_coef, self.value_coef, self.belief_anchor_coef, self.entropy_coef):
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("ExIt 损失权重必须为有限的非负数")


@dataclass
class ExitDistillLoss:
    """ExIt 单批损失与可加权汇总的公开统计

    Attributes:
        total: 用于反传的加权损失，含 Option 熵正则。
        policy: 有效 Option 行上的平均软目标交叉熵。
        set_nll: 有效 Set 行上的平均序列负对数似然。
        value: 对混合价值标签的均方误差。
        belief_kl: 有效未知池槽上的平均伯努利 KL。
        entropy: 有效 Option 行上的平均策略熵。
        policy_kl: 有效 Option 行上的搜索分布到学习器分布的平均 KL。
        v_pred: 分离梯度后的公开价值预测，可直接与真实终局比较。
        option_logits: 分离梯度后的公开 Option logits，用于核对贪心动作。
        option_count: 有效 Option 行数。
        set_count: 有效 Set 行数。
        belief_count: 有效信念槽数量的标量张量。
        pre_clip_grad_norm: 梯度同步后、裁剪前的范数，仅训练更新时填充。
    """

    total: torch.Tensor
    policy: torch.Tensor
    set_nll: torch.Tensor
    value: torch.Tensor
    belief_kl: torch.Tensor
    entropy: torch.Tensor
    policy_kl: torch.Tensor
    v_pred: torch.Tensor
    option_logits: torch.Tensor
    option_count: int
    set_count: int
    belief_count: torch.Tensor
    pre_clip_grad_norm: torch.Tensor | None = None


def _option_terms(
    logits: torch.Tensor,
    cand_mask: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logp = F.log_softmax(logits.float().masked_fill(~cand_mask, -torch.inf), dim=-1)
    safe_logp = logp.masked_fill(~cand_mask, 0.0)
    targets = targets.detach().float().masked_fill(~cand_mask, 0.0)
    # 分片中的 float16 概率还原到 float32 后，重新归一化以消除量化误差。
    targets = targets / targets.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(targets.dtype).tiny)
    policy = -(targets * safe_logp).sum(dim=-1).mean()
    entropy = -(logp.exp() * safe_logp).sum(dim=-1).mean()
    with torch.no_grad():
        kl = (policy + torch.special.xlogy(targets, targets).sum(dim=-1).mean()).clamp_min(0.0)
    return policy, entropy, kl


def _belief_kl(logits: torch.Tensor, anchor_logits: torch.Tensor) -> torch.Tensor:
    anchor_log_yes = F.logsigmoid(anchor_logits)
    anchor_log_no = F.logsigmoid(-anchor_logits)
    return (
        anchor_log_yes.exp() * (anchor_log_yes - F.logsigmoid(logits))
        + anchor_log_no.exp() * (anchor_log_no - F.logsigmoid(-logits))
    ).mean()


def compute_exit_loss(
    net: TcgPolicyValueNet,
    anchor_net: TcgPolicyValueNet,
    pub: PublicObsBatch,
    search_policy: torch.Tensor,
    search_policy_valid: torch.Tensor,
    outcome: torch.Tensor,
    search_value: torch.Tensor,
    *,
    config: ExitDistillConfig = ExitDistillConfig(),
    set_decisions: SetDecisions | None = None,
) -> ExitDistillLoss:
    """计算一个公开批次上的 ExIt 蒸馏与价值回归损失

    Args:
        net: 待训练或验证的公开网络。
        anchor_net: 热启动权重对应的冻结参考网络，使用评估模式。
        pub: 对齐动作及未知池掩码的公开观测。
        search_policy: 搜索的 Option 目标分布 `[B, 64]`。
        search_policy_valid: 标记具有 Option 搜索监督的行 `[B]`。
        outcome: 按行动方视角回填的真实终局 `[B]`。
        search_value: 按行动方视角的搜索估值 `[B]`。
        config: 蒸馏损失权重与信念护栏模式。
        set_decisions: 带原生合法性记录的稀疏 Set 标签。

    Returns:
        总损失、分项损失及公开验证统计。
    """
    out = net(pub)
    v_pred = out.public_value.float()
    zero = v_pred.new_zeros(())
    option_rows = torch.where(
        search_policy_valid & (pub.choice_schema_kind == ChoiceSchemaKind.OPTION) & pub.cand_mask.any(dim=-1)
    )[0]
    policy = entropy = policy_kl = zero
    if option_rows.numel():
        policy, entropy, policy_kl = _option_terms(
            out.option_logits[option_rows], pub.cand_mask[option_rows], search_policy[option_rows]
        )

    set_nll = zero
    set_count = 0 if set_decisions is None else set_decisions.rows.numel()
    if set_decisions is not None and set_count:
        rows = set_decisions.rows
        logp, _, _ = net.pointer_head.evaluate_sequences(
            out.h_cls[rows], out.cand_h[rows], set_decisions.selected, set_decisions.next_mask, set_decisions.can_stop
        )
        set_nll = -logp.float().mean()

    v_target = torch.lerp(outcome.detach().float(), search_value.detach().float(), config.search_value_weight)
    value = F.mse_loss(v_pred, v_target)

    belief_mask = pub.deck_tracker_mask[:, -OPP_BELIEF_SLOTS:]
    belief_rows, belief_slots = torch.where(belief_mask)
    belief_kl = zero
    if belief_rows.numel():
        logits = out.belief_logits[belief_rows, belief_slots].float()
        with torch.no_grad():
            anchor_logits = anchor_net(pub).belief_logits[belief_rows, belief_slots].float()
        if config.belief_mode == "freeze":
            logits = logits.detach()
        belief_kl = _belief_kl(logits, anchor_logits)

    total = config.policy_coef * policy + config.set_coef * set_nll + config.value_coef * value
    total = total - config.entropy_coef * entropy
    if config.belief_mode == "anchor_kl":
        total = total + config.belief_anchor_coef * belief_kl
    return ExitDistillLoss(
        total=total,
        policy=policy,
        set_nll=set_nll,
        value=value,
        belief_kl=belief_kl.detach().clamp_min(0.0),
        entropy=entropy,
        policy_kl=policy_kl,
        v_pred=v_pred.detach(),
        option_logits=out.option_logits.detach(),
        option_count=option_rows.numel(),
        set_count=set_count,
        belief_count=belief_mask.sum(),
    )


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


class ExitDistiller:
    """优化公开学习器并在多 rank 间同步条件动作头的梯度

    Args:
        net: 从热启动权重初始化的公开学习器。
        anchor_net: 独立的热启动权重副本，将设为冻结评估模式。
        config: 蒸馏损失与信念护栏配置。
        lr: AdamW 初始学习率。
        weight_decay: AdamW 权重衰减系数。
        grad_clip: 全局梯度裁剪阈值。

    Attributes:
        net: 待优化的公开学习器。
        anchor_net: 冻结的公开参考网。
        optimizer: 公开学习器的 AdamW 优化器。
    """

    def __init__(
        self,
        net: TcgPolicyValueNet,
        anchor_net: TcgPolicyValueNet,
        config: ExitDistillConfig = ExitDistillConfig(),
        *,
        lr: float = 5e-5,
        weight_decay: float = 1e-4,
        grad_clip: float = 1.0,
    ) -> None:
        self.net = net
        self.anchor_net = anchor_net.requires_grad_(False).eval()
        self.config = config
        self.grad_clip = grad_clip
        if config.belief_mode == "freeze":
            self.net.belief_head.requires_grad_(False)
        self._params = [param for param in self.net.parameters() if param.requires_grad]
        self._device = self._params[0].device
        self.optimizer = torch.optim.AdamW(self._params, lr=lr, weight_decay=weight_decay)
        self._params_by_dtype: dict[torch.dtype, list[torch.nn.Parameter]] = {}
        for param in self._params:
            self._params_by_dtype.setdefault(param.dtype, []).append(param)

    @torch.no_grad()
    def broadcast_parameters(self) -> None:
        """从 rank 0 广播学习器和冻结参考网的初始参数"""
        if _distributed():
            for net in (self.net, self.anchor_net):
                for param in net.parameters():
                    dist.broadcast(param, src=0)

    @torch.no_grad()
    def _sync_distributed_grads(self) -> None:
        if not _distributed():
            return
        world_size = dist.get_world_size()
        for params in self._params_by_dtype.values():
            grad_size = sum(param.numel() for param in params)
            flat = params[0].new_zeros(grad_size + len(params))
            slots = flat[:grad_size].split([param.numel() for param in params])
            present = flat[grad_size:]
            for index, (param, slot) in enumerate(zip(params, slots, strict=True)):
                if param.grad is not None:
                    slot.copy_(param.grad.reshape(-1))
                    present[index] = 1
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat[:grad_size].div_(world_size)
            # 全局未使用的参数保持 grad=None，AdamW 无权重衰减或动量更新。
            for param, slot, is_used in zip(params, slots, present.tolist(), strict=True):
                if is_used:
                    average = slot.view_as(param)
                    if param.grad is None:
                        param.grad = average.clone()
                    else:
                        param.grad.copy_(average)

    @torch.no_grad()
    def assert_rank_consistency(self) -> None:
        """核对所有 rank 的学习器和冻结参考网参数摘要

        Raises:
            RuntimeError: 学习器或参考网的参数在 rank 间不一致。
        """
        if not _distributed():
            return
        digest = hashlib.sha256()
        for net in (self.net, self.anchor_net):
            for param in net.parameters():
                digest.update(param.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
        local = torch.tensor(list(digest.digest()), dtype=torch.uint8, device=self._device)
        ranks = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(ranks, local)
        if any(not torch.equal(ranks[0], value) for value in ranks[1:]):
            raise RuntimeError("ExIt 断点保存前检测到各 rank 模型参数不一致")

    def step(
        self,
        pub: PublicObsBatch,
        search_policy: torch.Tensor,
        search_policy_valid: torch.Tensor,
        outcome: torch.Tensor,
        search_value: torch.Tensor,
        *,
        set_decisions: SetDecisions | None = None,
        use_amp: bool = True,
    ) -> ExitDistillLoss:
        """前向计算、同步梯度并执行一次优化更新

        Args:
            pub: 公开观测批次。
            search_policy: 搜索的 Option 目标分布。
            search_policy_valid: Option 搜索监督行掩码。
            outcome: 真实终局标签。
            search_value: 搜索估值标签。
            set_decisions: 带原生合法性记录的稀疏 Set 标签。
            use_amp: 是否在 CUDA 上开启 BF16 自动混合精度。

        Returns:
            本次更新的损失及裁剪前梯度范数。
        """
        self.net.train()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self._device.type, dtype=torch.bfloat16, enabled=use_amp and self._device.type == "cuda"):
            loss = compute_exit_loss(
                self.net,
                self.anchor_net,
                pub,
                search_policy,
                search_policy_valid,
                outcome,
                search_value,
                config=self.config,
                set_decisions=set_decisions,
            )
        loss.total.backward()
        self._sync_distributed_grads()
        loss.pre_clip_grad_norm = torch.nn.utils.clip_grad_norm_(
            self._params, max_norm=self.grad_clip, error_if_nonfinite=True
        ).detach()
        self.optimizer.step()
        return loss
