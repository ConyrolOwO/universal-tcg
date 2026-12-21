"""用公开搜索轨迹蒸馏全四形态策略并以终局 BCE 重校准公开价值头"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tcg_ai.common.features.contracts import OPP_BELIEF_SLOTS, ChoiceSchemaKind
from tcg_ai.common.training.learner.rnad import _bce_sum, _global_counts, _masked_sum

if TYPE_CHECKING:
    from tcg_ai.common.features.contracts import PublicObsBatch
    from tcg_ai.common.models.graph_policy.network import TcgPolicyValueNet
    from tcg_ai.common.training.rollout.runner import AllocateDecisions, PointerDecisions, SetDecisions

SearchValueMode = Literal["aux_head", "mix_primary"]
BeliefMode = Literal["anchor_kl", "freeze"]


def signed_to_prob(values: torch.Tensor) -> torch.Tensor:
    """将 `[-1, 1]` 有符号回报线性映射至 `[0, 1]` 胜率标签

    Args:
        values: 有符号终局或搜索估值张量。

    Returns:
        截断在 `[0, 1]` 闭区间的浮点概率张量。
    """
    return ((values.float() + 1.0) * 0.5).clamp(0.0, 1.0)


@dataclass(frozen=True)
class ExitDistillConfig:
    """ExIt 全四形态蒸馏与公开价值校准保护配置

    Attributes:
        policy_coef: Option 软目标交叉熵权重。
        set_coef: Set 指针序列负对数似然权重。
        ordered_coef: Ordered 指针序列负对数似然权重。
        allocate_coef: Allocate 预算分配负对数似然权重。
        value_coef: 公开主价值头 BCE 损失权重。
        search_value_mode: 搜索估值接入方式；默认 `aux_head` 将搜索值路由至独立辅助头以保护主头终局校准，
            `mix_primary` 按 `search_value_weight` 混入主头供对照消融。
        aux_search_value_coef: `aux_head` 模式下辅助搜索价值头 BCE 权重。
        search_value_weight: `mix_primary` 模式下主头标签中搜索估值的混合占比。
        belief_mode: 使用冻结参考模型的 KL 约束（`anchor_kl`），或冻结学习器的信念头（`freeze`）。
        belief_anchor_coef: 锚定模式下有效信念槽的伯努利 KL 权重。
        entropy_coef: 统一策略步上的平均策略熵正则权重。
    """

    policy_coef: float = 1.0
    set_coef: float = 1.0
    ordered_coef: float = 1.0
    allocate_coef: float = 1.0
    value_coef: float = 1.0
    search_value_mode: SearchValueMode = "aux_head"
    aux_search_value_coef: float = 0.25
    search_value_weight: float = 0.0
    belief_mode: BeliefMode = "anchor_kl"
    belief_anchor_coef: float = 0.5
    entropy_coef: float = 0.005

    def __post_init__(self) -> None:
        if self.search_value_mode not in ("aux_head", "mix_primary"):
            raise ValueError("search_value_mode 必须为 aux_head 或 mix_primary")
        if not 0.0 <= self.search_value_weight <= 1.0:
            raise ValueError("search_value_weight 必须位于 [0, 1]")
        if self.belief_mode not in ("anchor_kl", "freeze"):
            raise ValueError("belief_mode 必须为 anchor_kl 或 freeze")
        for weight in (
            self.policy_coef,
            self.set_coef,
            self.ordered_coef,
            self.allocate_coef,
            self.value_coef,
            self.aux_search_value_coef,
            self.belief_anchor_coef,
            self.entropy_coef,
        ):
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError("ExIt 损失权重必须为有限的非负数")


@dataclass
class ExitDistillLoss:
    """ExIt 单批损失与全四形态、校准监控统计

    Attributes:
        total: 用于反传的加权总损失（多卡下按全局有效步分母缩放）。
        policy: 统一总策略步分母下的加权策略损失。
        option_ce: 本批有效 Option 行的平均软目标交叉熵（监控用）。
        set_nll: 本批有效 Set 行的平均序列负对数似然（监控用）。
        ordered_nll: 本批有效 Ordered 行的平均序列负对数似然（监控用）。
        allocate_nll: 本批有效 Allocate 行的平均分配负对数似然（监控用）。
        value: 公开主价值头在有效终局行上的 BCE 损失。
        aux_search_value: 辅助搜索价值头的 BCE 损失（未启用时为 0）。
        belief_kl: 本批有效未知池槽上的平均伯努利 KL（监控用）。
        entropy: 统一总策略步分母下的策略熵。
        policy_kl: 本批有效 Option 行上搜索分布到学习器分布的平均 KL（监控用）。
        v_pred: 分离梯度后的公开主价值有符号预测 `[-1, 1]`。
        v_prob: 分离梯度后的公开主价值胜率预测 `[0, 1]`。
        option_logits: 分离梯度后的公开 Option logits。
        option_count: 本批有效 Option 行数。
        set_count: 本批有效 Set 行数。
        ordered_count: 本批有效 Ordered 行数。
        allocate_count: 本批有效 Allocate 行数。
        value_count: 本批有效终局监督行数。
        belief_count: 本批有效信念槽数量的标量张量。
        pre_clip_grad_norm: 梯度同步后、裁剪前的范数，仅训练更新时填充。
    """

    total: torch.Tensor
    policy: torch.Tensor
    option_ce: torch.Tensor
    set_nll: torch.Tensor
    ordered_nll: torch.Tensor
    allocate_nll: torch.Tensor
    value: torch.Tensor
    aux_search_value: torch.Tensor
    belief_kl: torch.Tensor
    entropy: torch.Tensor
    policy_kl: torch.Tensor
    v_pred: torch.Tensor
    v_prob: torch.Tensor
    option_logits: torch.Tensor
    option_count: int
    set_count: int
    ordered_count: int
    allocate_count: int
    value_count: int
    belief_count: torch.Tensor
    pre_clip_grad_norm: torch.Tensor | None = None


def _option_row_terms(
    logits: torch.Tensor,
    cand_mask: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logp = F.log_softmax(logits.float().masked_fill(~cand_mask, -torch.inf), dim=-1)
    safe_logp = logp.masked_fill(~cand_mask, 0.0)
    targets = targets.detach().float().masked_fill(~cand_mask, 0.0)
    targets = targets / targets.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(targets.dtype).tiny)
    ce_rows = -(targets * safe_logp).sum(dim=-1)
    entropy_rows = -(logp.exp() * safe_logp).sum(dim=-1)
    with torch.no_grad():
        kl_rows = (ce_rows + torch.special.xlogy(targets, targets).sum(dim=-1)).clamp_min(0.0)
    return ce_rows, entropy_rows, kl_rows


def _belief_kl_rows(logits: torch.Tensor, anchor_logits: torch.Tensor) -> torch.Tensor:
    anchor_log_yes = F.logsigmoid(anchor_logits)
    anchor_log_no = F.logsigmoid(-anchor_logits)
    return anchor_log_yes.exp() * (anchor_log_yes - F.logsigmoid(logits)) + anchor_log_no.exp() * (
        anchor_log_no - F.logsigmoid(-logits)
    )


def _resolve_counts(*counts: torch.Tensor, sync_ddp: bool) -> tuple[tuple[torch.Tensor, ...], int]:
    if sync_ddp:
        return _global_counts(*counts)
    return tuple(count.detach().clamp_min(1) for count in counts), 1


def compute_exit_loss(
    net: TcgPolicyValueNet,
    anchor_net: TcgPolicyValueNet,
    pub: PublicObsBatch,
    search_policy: torch.Tensor,
    search_policy_valid: torch.Tensor,
    outcome: torch.Tensor,
    search_value: torch.Tensor,
    *,
    outcome_valid: torch.Tensor | None = None,
    config: ExitDistillConfig = ExitDistillConfig(),
    pointer_decisions: PointerDecisions | None = None,
    set_decisions: SetDecisions | None = None,
    allocate_decisions: AllocateDecisions | None = None,
    sync_ddp_counts: bool = False,
) -> ExitDistillLoss:
    """计算公开批次上的全四形态 ExIt 蒸馏与终局校准 BCE 损失

    Args:
        net: 待训练或验证的公开网络。
        anchor_net: 热启动权重对应的冻结参考网络，使用评估模式。
        pub: 对齐动作及未知池掩码的公开观测。
        search_policy: 搜索的 Option 浮点目标分布 `[B, 64]`。
        search_policy_valid: 标记具有 Option 搜索监督的行 `[B]`。
        outcome: 按行动方视角回填的有符号真实终局 `[-1, 1]`。
        search_value: 按行动方视角的有符号搜索估值 `[-1, 1]`。
        outcome_valid: 标记具有可信真实终局（胜负或规则和局）的行；缺省时视全部非终局观测有效。
        config: 蒸馏损失权重、搜索价值路由模式与信念护栏模式。
        pointer_decisions: 带原生前缀合法性记录的稀疏 `Set` / `Ordered` 标签。
        set_decisions: `pointer_decisions` 的向后兼容别名。
        allocate_decisions: 带原始整数约束的稀疏 `Allocate` 标签。
        sync_ddp_counts: 是否跨 DDP 进程汇总全局有效步分母（训练更新开启，单 rank 独立验证关闭）。

    Returns:
        总损失、分形态监控损失及公开验证统计。

    Raises:
        ValueError: 同时传入 `pointer_decisions` 与 `set_decisions`，或启用 `aux_head` 搜索监督但网络未挂载辅助头。
    """
    if pointer_decisions is not None and set_decisions is not None:
        raise ValueError("pointer_decisions 与 set_decisions 不能同时传入")
    pointers = pointer_decisions if pointer_decisions is not None else set_decisions

    out = net(pub)
    pub_logit = out.public_value_logit.float()
    v_pred = out.public_value.float()
    v_prob = torch.sigmoid(pub_logit)
    zero = pub_logit.new_zeros(())

    option_rows = torch.where(
        (~pub.done) & search_policy_valid & (pub.choice_schema_kind == ChoiceSchemaKind.OPTION) & pub.cand_mask.any(-1)
    )[0]
    option_count = int(option_rows.numel())
    opt_ce_sum = opt_ent_sum = opt_kl_sum = zero
    if option_count:
        ce_rows, ent_rows, kl_rows = _option_row_terms(
            out.option_logits[option_rows], pub.cand_mask[option_rows], search_policy[option_rows]
        )
        opt_ce_sum = ce_rows.sum()
        opt_ent_sum = ent_rows.sum()
        opt_kl_sum = kl_rows.sum()

    set_nll_sum = ord_nll_sum = ptr_ent_sum = zero
    set_count = ordered_count = 0
    if pointers is not None and pointers.rows.numel():
        p_rows = pointers.rows
        is_ordered = (
            torch.zeros_like(p_rows, dtype=torch.bool)
            if pointers.is_ordered is None
            else pointers.is_ordered.to(device=p_rows.device, dtype=torch.bool)
        )
        ptr_logp, _, ptr_ent = net.pointer_head.evaluate_sequences(
            out.h_cls[p_rows],
            out.cand_h[p_rows],
            pointers.selected,
            pointers.next_mask,
            pointers.can_stop,
            is_ordered=is_ordered,
        )
        ptr_nll = -ptr_logp.float()
        set_mask = ~is_ordered
        set_count = int(set_mask.sum().item())
        ordered_count = int(is_ordered.sum().item())
        set_nll_sum = _masked_sum(ptr_nll, set_mask)
        ord_nll_sum = _masked_sum(ptr_nll, is_ordered)
        ptr_ent_sum = ptr_ent.float().sum()

    alloc_nll_sum = alloc_ent_sum = zero
    allocate_count = 0
    if allocate_decisions is not None and allocate_decisions.rows.numel():
        a_rows = allocate_decisions.rows
        allocate_count = int(a_rows.numel())
        alloc_logp, _, alloc_ent = net.allocate_head.evaluate_allocations(
            out.h_cls[a_rows],
            out.cand_h[a_rows],
            pub.cand_mask[a_rows],
            allocate_decisions.target_allocations,
            allocate_decisions.budget,
            allocate_decisions.min_each,
            allocate_decisions.max_each,
            allocate_decisions.allow_unused,
        )
        alloc_nll_sum = (-alloc_logp.float()).sum()
        alloc_ent_sum = alloc_ent.float().sum()

    valid_value_mask = (
        ~pub.done if outcome_valid is None else (~pub.done) & outcome_valid.to(device=pub.done.device, dtype=torch.bool)
    )
    value_count = int(valid_value_mask.sum().item())
    search_mask = ~pub.done
    belief_mask = (~pub.done).unsqueeze(-1) & pub.deck_tracker_mask[:, -OPP_BELIEF_SLOTS:]

    local_policy_steps = pub_logit.new_tensor(
        option_count + set_count + ordered_count + allocate_count, dtype=torch.long
    )
    counts, ddp_scale = _resolve_counts(
        local_policy_steps,
        valid_value_mask.sum(),
        search_mask.sum(),
        belief_mask.sum(),
        sync_ddp=sync_ddp_counts,
    )
    denom_policy, denom_value, denom_search, denom_belief = counts

    weighted_policy_sum = (
        config.policy_coef * opt_ce_sum
        + config.set_coef * set_nll_sum
        + config.ordered_coef * ord_nll_sum
        + config.allocate_coef * alloc_nll_sum
    )
    policy_loss = weighted_policy_sum * ddp_scale / denom_policy
    entropy_loss = (opt_ent_sum + ptr_ent_sum + alloc_ent_sum) * ddp_scale / denom_policy

    outcome_prob = signed_to_prob(outcome.detach())
    search_prob = signed_to_prob(search_value.detach())
    aux_search_loss = zero
    if config.search_value_mode == "aux_head":
        value_loss = _bce_sum(pub_logit, outcome_prob, valid_value_mask) * ddp_scale / denom_value
        if config.aux_search_value_coef > 0.0:
            if out.aux_search_value_logit is None:
                raise ValueError(
                    "search_value_mode='aux_head' 且 aux_search_value_coef > 0 时，需启用 use_aux_search_value_head"
                )
            aux_search_loss = (
                _bce_sum(out.aux_search_value_logit.float(), search_prob, search_mask) * ddp_scale / denom_search
            )
    else:
        mixed_prob = torch.lerp(outcome_prob, search_prob, config.search_value_weight)
        value_loss = _bce_sum(pub_logit, mixed_prob, valid_value_mask) * ddp_scale / denom_value

    belief_rows, belief_slots = torch.where(belief_mask)
    belief_kl_train = zero
    belief_kl_mean = zero
    if belief_rows.numel():
        logits = out.belief_logits[belief_rows, belief_slots].float()
        with torch.no_grad():
            anchor_logits = anchor_net(pub).belief_logits[belief_rows, belief_slots].float()
        if config.belief_mode == "freeze":
            logits = logits.detach()
        kl_terms = _belief_kl_rows(logits, anchor_logits)
        belief_kl_train = kl_terms.sum() * ddp_scale / denom_belief
        belief_kl_mean = kl_terms.detach().mean().clamp_min(0.0)

    total = policy_loss + config.value_coef * value_loss - config.entropy_coef * entropy_loss
    if config.search_value_mode == "aux_head" and config.aux_search_value_coef > 0.0:
        total = total + config.aux_search_value_coef * aux_search_loss
    if config.belief_mode == "anchor_kl":
        total = total + config.belief_anchor_coef * belief_kl_train

    option_ce = opt_ce_sum / option_count if option_count else zero
    set_nll = set_nll_sum / set_count if set_count else zero
    ordered_nll = ord_nll_sum / ordered_count if ordered_count else zero
    allocate_nll = alloc_nll_sum / allocate_count if allocate_count else zero
    policy_kl = (opt_kl_sum / option_count).clamp_min(0.0) if option_count else zero

    return ExitDistillLoss(
        total=total,
        policy=policy_loss,
        option_ce=option_ce,
        set_nll=set_nll,
        ordered_nll=ordered_nll,
        allocate_nll=allocate_nll,
        value=value_loss,
        aux_search_value=aux_search_loss,
        belief_kl=belief_kl_mean,
        entropy=entropy_loss,
        policy_kl=policy_kl.detach(),
        v_pred=v_pred.detach(),
        v_prob=v_prob.detach(),
        option_logits=out.option_logits.detach(),
        option_count=option_count,
        set_count=set_count,
        ordered_count=ordered_count,
        allocate_count=allocate_count,
        value_count=value_count,
        belief_count=belief_mask.sum(),
    )


def _distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


class ExitDistiller:
    """优化公开学习器并在多 rank 间同步全四形态与辅助头的稀疏梯度

    Args:
        net: 从热启动权重初始化的公开学习器。
        anchor_net: 独立的热启动权重副本，将设为冻结评估模式。
        config: 蒸馏损失、价值路由与信念护栏配置。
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
        outcome_valid: torch.Tensor | None = None,
        pointer_decisions: PointerDecisions | None = None,
        set_decisions: SetDecisions | None = None,
        allocate_decisions: AllocateDecisions | None = None,
        use_amp: bool = True,
    ) -> ExitDistillLoss:
        """前向计算、同步梯度并执行一次优化更新

        Args:
            pub: 公开观测批次。
            search_policy: 搜索的 Option 目标分布。
            search_policy_valid: Option 搜索监督行掩码。
            outcome: 有符号真实终局标签。
            search_value: 有符号搜索估值标签。
            outcome_valid: 可信真实终局行掩码。
            pointer_decisions: 带原生前缀合法性记录的稀疏 `Set` / `Ordered` 标签。
            set_decisions: `pointer_decisions` 的兼容别名。
            allocate_decisions: 带原始整数约束的稀疏 `Allocate` 标签。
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
                outcome_valid=outcome_valid,
                config=self.config,
                pointer_decisions=pointer_decisions,
                set_decisions=set_decisions,
                allocate_decisions=allocate_decisions,
                sync_ddp_counts=_distributed(),
            )
        loss.total.backward()
        self._sync_distributed_grads()
        loss.pre_clip_grad_norm = torch.nn.utils.clip_grad_norm_(
            self._params, max_norm=self.grad_clip, error_if_nonfinite=True
        ).detach()
        self.optimizer.step()
        return loss
