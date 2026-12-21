"""端到端训练执行器与纯净推理权重导出工具（导出时强制剥离特权 Critic）"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from tcg_ai.common.features.card_table import CardFeatureTable
from tcg_ai.common.features.contracts import (
    OPP_BELIEF_SLOTS,
    ArtifactAbiMetadata,
    ChoiceSchemaKind,
    ModelConfig,
    PrivilegedObsBatch,
    PublicObsBatch,
    save_inference_safetensors,
)
from tcg_ai.common.models.graph_policy.network import PublicForwardOutput, TcgPolicyValueNet
from tcg_ai.common.models.graph_policy.privileged import PrivilegedCriticHead
from tcg_ai.common.training.learner.rnad import (
    LossBreakdown,
    RNaDConfig,
    SetPolicyStats,
    _bce_sum,
    _tempo_sum,
    compute_rnad_chunk_loss,
    compute_stage1_bc_loss,
    prepare_rnad_targets,
)


@dataclass(frozen=True)
class PointerDecisions:
    """批次内具有原生合法性记录的集合与顺序指针决策

    Attributes:
        rows: 决策在原始微批中的行号。
        selected: 已选候选索引，以 -1 填充。
        next_mask: 每个实际前缀允许的下一候选掩码，含停止前缀。
        can_stop: 每个实际前缀是否允许停止。
        is_ordered: 各行是否为 Ordered。旧 Set 调用可省略。
    """

    rows: torch.Tensor
    selected: torch.Tensor
    next_mask: torch.Tensor
    can_stop: torch.Tensor
    is_ordered: torch.Tensor | None = None


SetDecisions = PointerDecisions


@dataclass(frozen=True)
class AllocateDecisions:
    """批次内具有原始整数约束的分配决策

    Attributes:
        rows: 决策在原始微批中的行号。
        target_allocations: 各行各候选的实际分配数。
        budget: 各行总预算。
        min_each: 各行的单候选下界。
        max_each: 各行的单候选上界。
        allow_unused: 各行是否允许剩余预算。
    """

    rows: torch.Tensor
    target_allocations: torch.Tensor
    budget: torch.Tensor
    min_each: torch.Tensor
    max_each: torch.Tensor
    allow_unused: torch.Tensor


def merge_pointer_decisions(
    decisions_seq: Sequence[PointerDecisions | None], batch_size: int
) -> PointerDecisions | None:
    """按时序合并稀疏指针决策和实际停止前缀

    Args:
        decisions_seq: 连续时间步的稀疏指针决策。
        batch_size: 单个时间步的原始批量大小。

    Returns:
        合批后的稀疏决策。整段没有指针决策时返回 None。
    """
    active_steps = [
        (step, decisions)
        for step, decisions in enumerate(decisions_seq)
        if decisions is not None and decisions.rows.numel() > 0
    ]
    if not active_steps:
        return None

    width = max(decisions.selected.shape[1] for _, decisions in active_steps)
    rows, selected, next_mask, can_stop, ordered = [], [], [], [], []
    for step, decisions in active_steps:
        padding = width - decisions.selected.shape[1]
        rows.append(decisions.rows + step * batch_size)
        ordered.append(
            torch.zeros_like(decisions.rows, dtype=torch.bool) if decisions.is_ordered is None else decisions.is_ordered
        )
        if padding > 0:
            selected.append(torch.nn.functional.pad(decisions.selected, (0, padding), value=-1))
            next_mask.append(torch.nn.functional.pad(decisions.next_mask, (0, 0, 0, padding)))
            can_stop.append(torch.nn.functional.pad(decisions.can_stop, (0, padding)))
        else:
            selected.append(decisions.selected)
            next_mask.append(decisions.next_mask)
            can_stop.append(decisions.can_stop)
    return PointerDecisions(
        rows=torch.cat(rows, dim=0),
        selected=torch.cat(selected, dim=0),
        next_mask=torch.cat(next_mask, dim=0),
        can_stop=torch.cat(can_stop, dim=0),
        is_ordered=torch.cat(ordered, dim=0),
    )


merge_set_decisions = merge_pointer_decisions


def merge_allocate_decisions(
    decisions_seq: Sequence[AllocateDecisions | None], batch_size: int
) -> AllocateDecisions | None:
    """按时序合并稀疏分配决策及原始整数约束

    Args:
        decisions_seq: 连续时间步的稀疏分配决策。
        batch_size: 单个时间步的原始批量大小。

    Returns:
        合批后的分配决策。整段没有分配决策时返回 None。
    """
    active = [(step, row) for step, row in enumerate(decisions_seq) if row is not None and row.rows.numel()]
    if not active:
        return None
    return AllocateDecisions(
        rows=torch.cat([row.rows + step * batch_size for step, row in active]),
        target_allocations=torch.cat([row.target_allocations for _, row in active]),
        budget=torch.cat([row.budget for _, row in active]),
        min_each=torch.cat([row.min_each for _, row in active]),
        max_each=torch.cat([row.max_each for _, row in active]),
        allow_unused=torch.cat([row.allow_unused for _, row in active]),
    )


class _LearnerOutput(NamedTuple):
    logits: torch.Tensor
    v_priv: torch.Tensor
    pub_logit: torch.Tensor
    public_value: torch.Tensor
    belief_logits: torch.Tensor
    aux_tempo: torch.Tensor
    set_active: torch.Tensor
    set_logp: torch.Tensor
    set_centered: torch.Tensor
    set_entropy: torch.Tensor


class TrainingBundle:
    """组合公开策略价值网络与训练期专属特权 Critic 的优化封装

    Attributes:
        policy_net: 公开主干与多头网络（未来推理与树搜索唯一保留部分）。
        priv_critic: 仅训练期挂载的特权 Critic（导出推理权重时自动剥离）。
    """

    def __init__(
        self,
        config: ModelConfig,
        card_table: CardFeatureTable,
        device: torch.device,
        lr: float = 3e-4,
        *,
        abi_metadata: ArtifactAbiMetadata | None = None,
    ) -> None:
        """建立策略、特权 Critic 和共享优化器

        Args:
            config: feat3 模型配置。
            card_table: 与当前规则包对齐的卡牌特征。
            device: 训练设备。
            lr: AdamW 初始学习率。
            abi_metadata: 导出推理权重时使用的默认产物 ABI。
        """
        self.config = config
        self.device = device
        self.abi_metadata = abi_metadata
        self.policy_net = TcgPolicyValueNet(config, card_table).to(device)
        card_fused_dim = config.card_proj_dim + int(card_table.struct_features.shape[1]) + config.card_delta_dim
        self.priv_critic = PrivilegedCriticHead(config, card_fused_dim).to(device)
        self.optimizer = torch.optim.AdamW(
            [*self.policy_net.parameters(), *self.priv_critic.parameters()],
            lr=lr,
            weight_decay=1e-4,
        )

    def broadcast_parameters(self, src: int = 0) -> None:
        """多卡分布式训练启动时从 `src` 进程广播全部模型参数，确保初始权重一致"""
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        with torch.no_grad():
            for param in (*self.policy_net.parameters(), *self.priv_critic.parameters()):
                dist.broadcast(param.data, src=src)

    def _sync_distributed_grads(self) -> None:
        """按参数固定槽聚合梯度，并保留所有 rank 均未用到的参数状态"""
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        params_by_dtype: dict[torch.dtype, list[torch.nn.Parameter]] = {}
        for param in (*self.policy_net.parameters(), *self.priv_critic.parameters()):
            if param.requires_grad:
                params_by_dtype.setdefault(param.dtype, []).append(param)
        world_size = dist.get_world_size()
        for params in params_by_dtype.values():
            grad_size = sum(param.numel() for param in params)
            flat = params[0].new_zeros(grad_size + len(params))
            offset = 0
            for index, param in enumerate(params):
                end = offset + param.numel()
                if param.grad is not None:
                    flat[offset:end].copy_(param.grad.reshape(-1))
                    flat[grad_size + index] = 1
                offset = end
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat[:grad_size].div_(world_size)
            present = flat[grad_size:].tolist()
            offset = 0
            for param, is_used in zip(params, present, strict=True):
                end = offset + param.numel()
                if is_used:
                    average = flat[offset:end].view_as(param)
                    if param.grad is None:
                        param.grad = average.clone()
                    else:
                        param.grad.copy_(average)
                offset = end

    @torch.no_grad()
    def assert_rank_consistency(self, reg_net: TcgPolicyValueNet) -> None:
        """断言各 rank 的策略、特权 Critic 与正则网参数一致

        Args:
            reg_net: 当前正则参考网络。

        Raises:
            RuntimeError: 任意 rank 的参数摘要不一致。
        """
        if not (dist.is_initialized() and dist.get_world_size() > 1):
            return
        digest = hashlib.sha256()
        for net in (self.policy_net, self.priv_critic, reg_net):
            for param in net.parameters():
                digest.update(param.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        local = torch.tensor(list(digest.digest()), dtype=torch.uint8, device=self.device)
        ranks = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(ranks, local)
        if any(not torch.equal(ranks[0], value) for value in ranks[1:]):
            raise RuntimeError("快照保存前检测到各 rank 模型参数不一致")

    def _optimizer_step(self, loss: LossBreakdown) -> None:
        loss.total.backward()
        self._apply_optimizer_step(loss)

    def _apply_optimizer_step(self, loss: LossBreakdown) -> None:
        self._sync_distributed_grads()
        loss.pre_clip_grad_norm = torch.nn.utils.clip_grad_norm_(
            [*self.policy_net.parameters(), *self.priv_critic.parameters()],
            max_norm=1.0,
            error_if_nonfinite=True,
        ).detach()
        self.optimizer.step()

    @staticmethod
    def _structured_stats(
        out: PublicForwardOutput,
        rows: torch.Tensor | None = None,
        values: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zeros = torch.zeros_like(out.public_value, dtype=torch.float32)
        active = torch.zeros_like(zeros, dtype=torch.bool)
        if rows is None or values is None:
            return active, zeros, zeros, zeros
        active[rows] = True
        logp, centered, entropy = values
        return (
            active,
            zeros.index_copy(0, rows, logp.float()),
            zeros.index_copy(0, rows, centered.float()),
            zeros.index_copy(0, rows, entropy.float()),
        )

    @staticmethod
    def evaluate_set(
        net: TcgPolicyValueNet,
        out: PublicForwardOutput,
        decisions: PointerDecisions | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """求值 Set 与 Ordered，并将结果映射回原始批次行

        Args:
            net: 待求值的策略或正则网。
            out: 对应网络的公开前向输出。
            decisions: 带原生前缀记录的稀疏指针决策。

        Returns:
            有效掩码、序列对数概率、中心化 logit 与条件熵。
        """
        if decisions is None or decisions.rows.numel() == 0:
            return TrainingBundle._structured_stats(out)
        rows = decisions.rows
        values = net.pointer_head.evaluate_sequences(
            out.h_cls[rows],
            out.cand_h[rows],
            decisions.selected,
            decisions.next_mask,
            decisions.can_stop,
            is_ordered=False if decisions.is_ordered is None else decisions.is_ordered,
        )
        return TrainingBundle._structured_stats(out, rows, values)

    @staticmethod
    def evaluate_allocate(
        net: TcgPolicyValueNet,
        out: PublicForwardOutput,
        decisions: AllocateDecisions | None,
        cand_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """依据原生选票整数约束重放 Allocate 决策

        Args:
            net: 待求值的策略或正则网。
            out: 对应网络的公开前向输出。
            decisions: 带整数分配的原生选票记录。
            cand_mask: 原生公开候选掩码。

        Returns:
            按原始批次行排列的有效掩码、对数概率、中心化 logit 与条件熵。
        """
        if decisions is None or decisions.rows.numel() == 0:
            return TrainingBundle._structured_stats(out)
        rows = decisions.rows
        values = net.allocate_head.evaluate_allocations(
            out.h_cls[rows],
            out.cand_h[rows],
            cand_mask[rows],
            decisions.target_allocations,
            decisions.budget,
            decisions.min_each,
            decisions.max_each,
            decisions.allow_unused,
        )
        return TrainingBundle._structured_stats(out, rows, values)

    @staticmethod
    def evaluate_structured(
        net: TcgPolicyValueNet,
        out: PublicForwardOutput,
        pointer: PointerDecisions | None,
        allocate: AllocateDecisions | None,
        *,
        cand_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """将指针与分配的稀疏动作统计合并至批次行

        Args:
            net: 待求值的策略或正则网。
            out: 对应网络的公开前向输出。
            pointer: 有完整前缀的 Set 和 Ordered 决策。
            allocate: 有完整整数约束的分配决策。
            cand_mask: 原生候选掩码，分配行存在时必填。

        Returns:
            按原始批次行排列的有效掩码、对数概率、中心化 logit 与条件熵。

        Raises:
            ValueError: 存在分配行却没有原生候选掩码。
        """
        ptr = TrainingBundle.evaluate_set(net, out, pointer)
        if allocate is None or not allocate.rows.numel():
            return ptr
        if cand_mask is None:
            raise ValueError("分配回放缺少原生候选掩码")
        alloc = TrainingBundle.evaluate_allocate(net, out, allocate, cand_mask)
        return ptr[0] | alloc[0], ptr[1] + alloc[1], ptr[2] + alloc[2], ptr[3] + alloc[3]

    def _forward_learner(
        self,
        pub: PublicObsBatch,
        priv: PrivilegedObsBatch,
        pointer: PointerDecisions | None,
        allocate: AllocateDecisions | None,
    ) -> _LearnerOutput:
        out = self.policy_net(pub)
        return _LearnerOutput(
            out.option_logits,
            self.priv_critic(out, priv, self.policy_net, entity_mask=pub.entity_mask),
            out.public_value_logit,
            out.public_value,
            out.belief_logits,
            out.aux_tempo,
            *self.evaluate_structured(self.policy_net, out, pointer, allocate, cand_mask=pub.cand_mask),
        )

    @torch.no_grad()
    def _bootstrap(
        self,
        public: PublicObsBatch | None,
        privileged: PrivilegedObsBatch | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if public is None or privileged is None:
            return None, None, None
        out = self.policy_net(public)
        private_value = self.priv_critic(out, privileged, self.policy_net, entity_mask=public.entity_mask)
        return private_value, out.public_value, public.acting_seat

    def stage1_bc_step(
        self,
        pub: PublicObsBatch,
        priv: PrivilegedObsBatch,
        teacher_actions: torch.Tensor,
        outcomes: torch.Tensor,
        use_amp: bool = True,
        set_decisions: SetDecisions | None = None,
        *,
        pointer_decisions: PointerDecisions | None = None,
        allocate_decisions: AllocateDecisions | None = None,
        teacher_policy: torch.Tensor | None = None,
        is_random_explore: torch.Tensor | None = None,
        skip_random_explore: bool = False,
        label_smoothing: float = 0.05,
        outcome_valid: torch.Tensor | None = None,
        aux_tempo_target: torch.Tensor | None = None,
        aux_tempo_mask: torch.Tensor | None = None,
    ) -> LossBreakdown:
        """利用软教师及整局回填标签更新模型

        Args:
            pub: 公开观测批次。
            priv: 训练期特权观测批次。
            teacher_actions: 教师实际执行的 Option 动作，其他行填负数。
            outcomes: 整局期望得分。无掩码的旧调用中，负值标识有符号标签。
            use_amp: CUDA 环境下是否开启 BF16 自动混合精度。
            set_decisions: 旧调用的 Set 前缀记录。
            pointer_decisions: Set 与 Ordered 的前缀轨迹。
            allocate_decisions: 原始整数分配约束与目标。
            teacher_policy: 随机探索覆盖前的 FP32 软教师分布。
            is_random_explore: 实际执行探索动作的行。
            skip_random_explore: 是否跳过探索行的 Option 策略监督。
            label_smoothing: 合法选项间的均匀平滑比例。
            outcome_valid: 完赛监督有效掩码。
            aux_tempo_target: 三维节奏标签。
            aux_tempo_mask: 三个节奏分量的有效掩码。

        Returns:
            本次更新的损失明细。
        """
        self.policy_net.train()
        self.priv_critic.train()
        self.optimizer.zero_grad(set_to_none=True)
        amp_enabled = use_amp and self.device.type == "cuda"
        decisions = pointer_decisions if pointer_decisions is not None else set_decisions
        if outcome_valid is None and outcomes.lt(0.0).any():
            outcomes = (outcomes + 1.0) * 0.5
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = self._forward_learner(pub, priv, decisions, allocate_decisions)
            loss = compute_stage1_bc_loss(
                option_logits=out.logits,
                teacher_actions=teacher_actions,
                cand_mask=pub.cand_mask,
                v_priv=out.v_priv,
                v_pub=out.pub_logit,
                outcomes=outcomes,
                belief_logits=out.belief_logits,
                belief_targets=priv.belief_target,
                belief_mask=pub.deck_tracker_mask[:, -OPP_BELIEF_SLOTS:],
                label_smoothing=label_smoothing,
                option_mask=(pub.choice_schema_kind == ChoiceSchemaKind.OPTION) & (teacher_actions >= 0),
                set_policy=SetPolicyStats(out.set_active, out.set_logp, out.set_centered, out.set_entropy),
                teacher_policy=teacher_policy,
                is_random_explore=is_random_explore,
                skip_random_explore=skip_random_explore,
                outcome_valid=outcome_valid,
                aux_tempo=out.aux_tempo,
                aux_tempo_target=aux_tempo_target,
                aux_tempo_mask=aux_tempo_mask,
            )
        self._optimizer_step(loss)
        return loss

    def stage2_rnad_step(
        self,
        traj_pub: list[PublicObsBatch],
        traj_priv: list[PrivilegedObsBatch],
        actions: torch.Tensor,
        behavior_logp: torch.Tensor,
        raw_rewards: torch.Tensor,
        dones: torch.Tensor,
        terminal_outcomes: torch.Tensor | None,
        reg_net: TcgPolicyValueNet,
        rnad_cfg: RNaDConfig,
        use_amp: bool = True,
        use_checkpoint: bool = False,
        acting_seats: torch.Tensor | None = None,
        bootstrap_pub: PublicObsBatch | None = None,
        bootstrap_priv: PrivilegedObsBatch | None = None,
        policy_mask: torch.Tensor | None = None,
        loss_mask: torch.Tensor | None = None,
        set_decisions: list[SetDecisions | None] | None = None,
        learner_chunk_steps: int = 2,
        *,
        pointer_decisions: list[PointerDecisions | None] | None = None,
        allocate_decisions: list[AllocateDecisions | None] | None = None,
        actor_mask: torch.Tensor | None = None,
        terminal_outcome_mask: torch.Tensor | None = None,
        aux_tempo_target: torch.Tensor | None = None,
        aux_tempo_mask: torch.Tensor | None = None,
        completed_pub: PublicObsBatch | None = None,
        completed_outcomes: torch.Tensor | None = None,
        completed_outcome_mask: torch.Tensor | None = None,
        completed_aux_target: torch.Tensor | None = None,
        completed_aux_mask: torch.Tensor | None = None,
    ) -> LossBreakdown:
        """对在线轨迹和已完成对局的公开历史执行一次更新

        Args:
            traj_pub: 按时间排列的公开观测批次。
            traj_priv: 按时间排列的特权观测批次。
            actions: 实际 Option 动作索引。
            behavior_logp: 各席实际行为策略的动作对数概率。
            raw_rewards: 相对行动者视角的原始环境奖励。
            dones: 各步动作后的终局掩码。
            terminal_outcomes: 当前轨迹有可靠终局标签时的期望得分。
            reg_net: 冻结参考策略网络。
            rnad_cfg: R-NaD 配置。
            use_amp: 是否在 CUDA 使用 BF16。
            use_checkpoint: 是否使用梯度检查点。
            acting_seats: 各步行动席位。省略时按公开轨迹推导。
            bootstrap_pub: 在线切片末尾的下一公开状态。
            bootstrap_priv: 在线切片末尾的下一特权状态。
            policy_mask: Option 策略步掩码。
            loss_mask: 有效转移掩码。
            set_decisions: 旧调用的 Set 前缀序列。
            learner_chunk_steps: 每个学习块的时间步数，零表示不分块。
            pointer_decisions: 每步 Set 和 Ordered 前缀。
            allocate_decisions: 每步原始整数分配约束与目标。
            actor_mask: 参与策略更新的行动掩码。
            terminal_outcome_mask: 当前轨迹可信终局标签的掩码。
            aux_tempo_target: 当前轨迹的三维节奏标签。
            aux_tempo_mask: 当前轨迹的三维节奏标签掩码。
            completed_pub: 跨切片保留的已完赛公开观测。
            completed_outcomes: 已完赛历史观测的期望得分。
            completed_outcome_mask: 已完赛历史观测的终局标签掩码。
            completed_aux_target: 已完赛历史观测的节奏标签。
            completed_aux_mask: 已完赛历史观测的节奏标签掩码。

        Returns:
            全部在线与已完赛监督组成的损失明细。

        Raises:
            ValueError: 轨迹或额外监督缺少配套数据。
        """
        self.policy_net.train()
        self.priv_critic.train()
        reg_net.eval()
        self.optimizer.zero_grad(set_to_none=True)

        steps, batch = actions.shape
        pointer = pointer_decisions if pointer_decisions is not None else set_decisions
        pointers = [None] * steps if pointer is None else pointer
        allocations = [None] * steps if allocate_decisions is None else allocate_decisions
        if not steps or any(len(sequence) != steps for sequence in (traj_pub, traj_priv, pointers, allocations)):
            raise ValueError("R-NaD 观测与结构化轨迹必须覆盖所有时间步")
        if acting_seats is None:
            acting_seats = torch.stack([pub.acting_seat for pub in traj_pub]).to(dtype=torch.long)
        amp_enabled = use_amp and self.device.type == "cuda"
        chunked = not use_checkpoint and learner_chunk_steps > 0 and self.config.dropout == 0.0
        if learner_chunk_steps > 0 and self.config.dropout > 0.0:
            # 随机失活时保留梯度检查点的 RNG，避免目标预计算与更新使用不同掩码。
            use_checkpoint = True
        completed_fields = (completed_outcomes, completed_outcome_mask, completed_aux_target, completed_aux_mask)
        if completed_pub is None and any(field is not None for field in completed_fields):
            raise ValueError("完赛回填标签需要对应的公开观测")
        if (completed_outcomes is None) != (completed_outcome_mask is None):
            raise ValueError("完赛回填需同时提供胜负标签及掩码")
        if (completed_aux_target is None) != (completed_aux_mask is None):
            raise ValueError("完赛回填需同时提供节奏标签及掩码")
        extra_outcomes = completed_outcome_mask.sum() if completed_outcome_mask is not None else None
        extra_tempo = completed_aux_mask.sum() if completed_aux_mask is not None else None

        per_step_cands = torch.stack([pub.cand_mask for pub in traj_pub])
        per_step_beliefs = torch.stack([pub.deck_tracker_mask[:, -OPP_BELIEF_SLOTS:] for pub in traj_pub])
        if policy_mask is None:
            policy_mask = torch.stack([pub.choice_schema_kind == ChoiceSchemaKind.OPTION for pub in traj_pub])

        def pack(
            span: slice,
        ) -> tuple[PublicObsBatch, PrivilegedObsBatch, PointerDecisions | None, AllocateDecisions | None]:
            if span.stop - span.start == 1:
                i = span.start
                return traj_pub[i], traj_priv[i], pointers[i], allocations[i]
            return (
                PublicObsBatch.concat(traj_pub[span]),
                PrivilegedObsBatch.concat(traj_priv[span]),
                merge_pointer_decisions(pointers[span], batch),
                merge_allocate_decisions(allocations[span], batch),
            )

        def as_trajectory(parts: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.cat(tuple(parts), dim=0).unflatten(0, (steps, batch))

        def forward_spans(span_width: int) -> tuple[_LearnerOutput, torch.Tensor, torch.Tensor]:
            outputs, refs, ref_structured = [], [], []
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                for start in range(0, steps, span_width):
                    pub, priv, ptr, alloc = pack(slice(start, min(start + span_width, steps)))
                    if use_checkpoint:
                        out = grad_checkpoint(self._forward_learner, pub, priv, ptr, alloc, use_reentrant=False)
                    else:
                        out = self._forward_learner(pub, priv, ptr, alloc)
                    outputs.append(out)
                    with torch.no_grad():
                        reg = reg_net(pub)
                        refs.append(reg.option_logits)
                        ref_structured.append(
                            self.evaluate_structured(reg_net, reg, ptr, alloc, cand_mask=pub.cand_mask)[1]
                        )
            trajectory = _LearnerOutput(*(as_trajectory(parts) for parts in zip(*outputs, strict=True)))
            return trajectory, as_trajectory(refs), as_trajectory(ref_structured)

        if chunked:
            with torch.no_grad():
                full, reg_logits, reg_logp = forward_spans(max(learner_chunk_steps * 2, 4))
        else:
            full, reg_logits, reg_logp = forward_spans(1)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            boot_values, boot_public, boot_seats = self._bootstrap(bootstrap_pub, bootstrap_priv)
        targets = prepare_rnad_targets(
            logits=full.logits,
            reg_logits=reg_logits,
            actions=actions,
            cand_mask=per_step_cands,
            behavior_logp=behavior_logp,
            raw_rewards=raw_rewards,
            dones=dones,
            v_priv=full.v_priv,
            terminal_outcomes=terminal_outcomes,
            belief_mask=per_step_beliefs,
            config=rnad_cfg,
            acting_seats=acting_seats,
            bootstrap_values=boot_values,
            bootstrap_seats=boot_seats,
            policy_mask=policy_mask,
            loss_mask=loss_mask,
            set_policy=SetPolicyStats(full.set_active, full.set_logp, full.set_centered, full.set_entropy, reg_logp),
            actor_mask=actor_mask,
            terminal_outcome_mask=terminal_outcome_mask,
            aux_tempo_target=aux_tempo_target,
            aux_tempo_mask=aux_tempo_mask,
            public_values=full.public_value,
            public_bootstrap_values=boot_public,
            extra_pub_value_count=extra_outcomes,
            extra_aux_tempo_count=extra_tempo,
        )
        del reg_logits, reg_logp

        def span_loss(out: _LearnerOutput, span: slice, belief_targets: torch.Tensor) -> LossBreakdown:
            return compute_rnad_chunk_loss(
                logits=out.logits,
                actions=actions[span],
                cand_mask=per_step_cands[span],
                v_priv=out.v_priv,
                v_pub=out.pub_logit,
                belief_logits=out.belief_logits,
                belief_targets=belief_targets,
                config=rnad_cfg,
                targets=targets.time_slice(span),
                set_policy=SetPolicyStats(out.set_active, out.set_logp, out.set_centered, out.set_entropy),
                aux_tempo=out.aux_tempo,
                actor_mask=None if actor_mask is None else actor_mask[span],
            )

        if chunked:
            del full
            names = (
                "total",
                "policy",
                "priv_value",
                "pub_value",
                "belief",
                "entropy",
                "neurd_gate_rate",
                "aux_tempo",
                "z_loss",
                "logit_l2",
            )
            totals = torch.zeros(len(names), dtype=torch.float32, device=self.device)
            for start in range(0, steps, learner_chunk_steps):
                span = slice(start, min(start + learner_chunk_steps, steps))
                pub, priv, ptr, alloc = pack(span)
                chunk_shape = (span.stop - span.start, batch)
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    out = self._forward_learner(pub, priv, ptr, alloc)
                    out = _LearnerOutput(*(value.unflatten(0, chunk_shape) for value in out))
                    loss = span_loss(out, span, priv.belief_target.unflatten(0, chunk_shape))
                loss.total.backward()
                totals.add_(torch.stack([getattr(loss, name).detach() for name in names]))
                del out, loss, pub, priv, ptr, alloc
            loss = LossBreakdown(**dict(zip(names, totals.unbind(), strict=True)))
        else:
            loss = span_loss(full, slice(0, steps), torch.stack([priv.belief_target for priv in traj_priv]))

        if completed_pub is not None and completed_pub.batch_size:
            # 每块独立反传。多局同一更新结束时，完整公开历史仍不必同时驻留梯度图。
            extra_totals = loss.pub_value.new_zeros(3)
            width = batch * max(1, learner_chunk_steps)
            for start in range(0, completed_pub.batch_size, width):
                span = slice(start, start + width)
                pub_rows = PublicObsBatch(
                    **{
                        field.name: values[span]
                        for field in fields(completed_pub)
                        if (values := getattr(completed_pub, field.name)) is not None
                    }
                )
                with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    public = self.policy_net(pub_rows)
                pub_extra = loss.pub_value.new_zeros(())
                aux_extra = loss.pub_value.new_zeros(())
                if completed_outcomes is not None and completed_outcome_mask is not None:
                    pub_extra = (
                        _bce_sum(public.public_value_logit, completed_outcomes[span], completed_outcome_mask[span])
                        * (1.0 - rnad_cfg.pub_vtrace_mix)
                        * targets.ddp_scale
                        / targets.denom_pub_value
                    )
                if completed_aux_target is not None and completed_aux_mask is not None:
                    aux_extra = (
                        _tempo_sum(public.aux_tempo, completed_aux_target[span], completed_aux_mask[span])
                        * targets.ddp_scale
                        / targets.denom_aux_tempo
                    )
                extra_loss = rnad_cfg.pub_value_coef * pub_extra + rnad_cfg.aux_tempo_coef * aux_extra
                if extra_loss.requires_grad:
                    extra_loss.backward()
                extra_totals.add_(torch.stack((extra_loss.detach(), pub_extra.detach(), aux_extra.detach())))
            extra_loss, pub_extra, aux_extra = extra_totals.unbind()
            assert loss.aux_tempo is not None
            loss.total = loss.total + extra_loss
            loss.pub_value = loss.pub_value + pub_extra
            loss.aux_tempo = loss.aux_tempo + aux_extra
        loss.kl_to_reg = targets.kl_to_reg
        loss.vtrace_clip_rate = targets.vtrace_clip_rate
        if chunked:
            self._apply_optimizer_step(loss)
        else:
            self._optimizer_step(loss)
        return loss

    def export_inference_weights(
        self,
        output_path: Path,
        metadata: ArtifactAbiMetadata | None = None,
    ) -> dict[str, Any]:
        """导出带完整 ABI 元数据的公开推理权重

        Args:
            output_path: 目标 safetensors 路径。
            metadata: 本次导出的 ABI 元数据，默认取训练执行器的元数据。

        Returns:
            产物路径、张量数和参数总数。

        Raises:
            ValueError: 没有可验证的产物 ABI 元数据。
        """
        artifact = self.abi_metadata if metadata is None else metadata
        if artifact is None:
            raise ValueError("导出推理权重需要完整的 feat3 ABI 元数据")
        save_inference_safetensors(output_path, self.policy_net, artifact)
        with safe_open(str(output_path), framework="pt", device="cpu") as exported:
            keys = exported.keys()
            return {
                "path": str(output_path),
                "tensor_count": len(keys),
                "param_count": sum(math.prod(exported.get_slice(name).get_shape()) for name in keys),
            }
