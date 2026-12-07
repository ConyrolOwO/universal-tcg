"""端到端训练执行器与纯净推理权重导出工具（导出时强制剥离特权 Critic）"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from tcg_ai.contracts import ModelConfig, PrivilegedObsBatch, PublicObsBatch
from tcg_ai.embeddings import CardFeatureTable
from tcg_ai.model.network import PublicForwardOutput, TcgPolicyValueNet
from tcg_ai.model.privileged import PrivilegedCriticHead
from tcg_ai.training.rnad import (
    LossBreakdown,
    RNaDConfig,
    SetPolicyStats,
    compute_rnad_chunk_loss,
    compute_rnad_loss,
    compute_stage1_bc_loss,
    prepare_rnad_targets,
)


@dataclass(frozen=True)
class SetDecisions:
    """批次内具有原生合法性记录的 Set 决策

    Attributes:
        rows: 决策在原始微批中的行号。
        selected: 已选候选索引，以 -1 填充。
        next_mask: 每个实际前缀允许的下一候选掩码，含停止前缀。
        can_stop: 每个实际前缀是否允许停止。
    """

    rows: torch.Tensor
    selected: torch.Tensor
    next_mask: torch.Tensor
    can_stop: torch.Tensor


def merge_set_decisions(decisions_seq: Sequence[SetDecisions | None], batch_size: int) -> SetDecisions | None:
    """按时序合并稀疏 Set 决策并保留实际停止前缀

    Args:
        decisions_seq: 连续时间步的稀疏 Set 决策。
        batch_size: 单个时间步的原始批量大小。
    Returns:
        合批后的稀疏决策。整段没有 Set 决策时返回 None。
    """
    active_steps = [
        (step, decisions)
        for step, decisions in enumerate(decisions_seq)
        if decisions is not None and decisions.rows.numel() > 0
    ]
    if not active_steps:
        return None

    width = max(decisions.selected.shape[1] for _, decisions in active_steps)
    rows, selected, next_mask, can_stop = [], [], [], []
    for step, decisions in active_steps:
        padding = width - decisions.selected.shape[1]
        rows.append(decisions.rows + step * batch_size)
        if padding > 0:
            selected.append(torch.nn.functional.pad(decisions.selected, (0, padding), value=-1))
            next_mask.append(torch.nn.functional.pad(decisions.next_mask, (0, 0, 0, padding)))
            can_stop.append(torch.nn.functional.pad(decisions.can_stop, (0, padding)))
        else:
            selected.append(decisions.selected)
            next_mask.append(decisions.next_mask)
            can_stop.append(decisions.can_stop)
    return SetDecisions(
        rows=torch.cat(rows, dim=0),
        selected=torch.cat(selected, dim=0),
        next_mask=torch.cat(next_mask, dim=0),
        can_stop=torch.cat(can_stop, dim=0),
    )


class _LearnerOutput(NamedTuple):
    logits: torch.Tensor
    v_priv: torch.Tensor
    v_pub: torch.Tensor
    belief_logits: torch.Tensor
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
    ) -> None:
        self.config = config
        self.device = device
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
    def evaluate_set(
        net: TcgPolicyValueNet,
        out: PublicForwardOutput,
        decisions: SetDecisions | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """以原始批次顺序返回 Set 掩码、序列对数概率、中心化 logit 和熵

        Args:
            net: 待求值的策略或正则网。
            out: 对应网络的公开前向输出。
            decisions: 带原生前缀记录的稀疏 Set 样本。

        Returns:
            四个批次张量。没有 Set 记录的行填零。
        """
        zeros = torch.zeros_like(out.public_value, dtype=torch.float32)
        active = torch.zeros_like(zeros, dtype=torch.bool)
        if decisions is None or decisions.rows.numel() == 0:
            return active, zeros, zeros, zeros
        rows = decisions.rows
        logp, centered, entropy = net.pointer_head.evaluate_sequences(
            out.h_cls[rows], out.cand_h[rows], decisions.selected, decisions.next_mask, decisions.can_stop
        )
        active[rows] = True
        return (
            active,
            zeros.index_copy(0, rows, logp.float()),
            zeros.index_copy(0, rows, centered.float()),
            zeros.index_copy(0, rows, entropy.float()),
        )

    def _forward_learner(
        self, pub: PublicObsBatch, priv: PrivilegedObsBatch, decisions: SetDecisions | None
    ) -> _LearnerOutput:
        out = self.policy_net(pub)
        return _LearnerOutput(
            out.option_logits,
            self.priv_critic(out.h_cls, priv, self.policy_net),
            out.public_value,
            out.belief_logits,
            *self.evaluate_set(self.policy_net, out, decisions),
        )

    @torch.no_grad()
    def _bootstrap(
        self,
        public: PublicObsBatch | None,
        privileged: PrivilegedObsBatch | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if public is None or privileged is None:
            return None, None
        out = self.policy_net(public)
        return self.priv_critic(out.h_cls, privileged, self.policy_net), public.acting_seat

    def stage1_bc_step(
        self,
        pub: PublicObsBatch,
        priv: PrivilegedObsBatch,
        teacher_actions: torch.Tensor,
        outcomes: torch.Tensor,
        use_amp: bool = True,
        set_decisions: SetDecisions | None = None,
    ) -> LossBreakdown:
        """执行一次 Stage 1 轻度行为克隆 + 三头预热反向传播

        Args:
            pub: 公开观测批次。
            priv: 训练期特权观测批次。
            teacher_actions: Rust 战术教师选择的动作索引 `[B]`。
            outcomes: 终局胜负标签 `[B]`。
            use_amp: CUDA 环境下是否开启 BF16 自动混合精度。
            set_decisions: Rust 教师选择的 Set 序列及各步合法掩码。

        Returns:
            本次更新的损失明细。
        """
        self.policy_net.train()
        self.priv_critic.train()
        self.optimizer.zero_grad(set_to_none=True)
        amp_enabled = use_amp and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = self.policy_net(pub)
            v_priv = self.priv_critic(out.h_cls, priv, self.policy_net)
            belief_mask = pub.deck_tracker_mask[:, -24:]
            set_policy = SetPolicyStats(*self.evaluate_set(self.policy_net, out, set_decisions))
            loss = compute_stage1_bc_loss(
                option_logits=out.option_logits,
                teacher_actions=teacher_actions,
                cand_mask=pub.cand_mask,
                v_priv=v_priv,
                v_pub=out.public_value,
                outcomes=outcomes,
                belief_logits=out.belief_logits,
                belief_targets=priv.belief_target,
                belief_mask=belief_mask,
                set_policy=set_policy,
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
    ) -> LossBreakdown:
        """在长度为 `T` 的并发轨迹切片上执行一次非对称 R-NaD 梯度更新"""
        self.policy_net.train()
        self.priv_critic.train()
        reg_net.eval()
        self.optimizer.zero_grad(set_to_none=True)

        amp_enabled = use_amp and self.device.type == "cuda"
        per_step_decisions = [None] * len(traj_pub) if set_decisions is None else set_decisions
        if not use_checkpoint and learner_chunk_steps > 0:
            if self.config.dropout == 0.0:
                return self._stage2_rnad_chunked(
                    traj_pub,
                    traj_priv,
                    actions,
                    behavior_logp,
                    raw_rewards,
                    dones,
                    terminal_outcomes,
                    reg_net,
                    rnad_cfg,
                    amp_enabled,
                    acting_seats,
                    bootstrap_pub,
                    bootstrap_priv,
                    policy_mask,
                    loss_mask,
                    per_step_decisions,
                    learner_chunk_steps,
                )
            # Stochastic dropout requires the same masks in targets and gradients.
            # Checkpointing preserves per-step RNG instead of drawing an independent prepass mask.
            use_checkpoint = True

        logits_seq, reg_logits_seq = [], []
        v_priv_seq, v_pub_seq = [], []
        belief_logits_seq, belief_targets_seq, belief_mask_seq = [], [], []
        cand_mask_seq = []
        set_active_seq, set_logp_seq, set_centered_seq, set_entropy_seq, set_reg_seq = [], [], [], [], []

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            for pub, priv, decisions in zip(traj_pub, traj_priv, per_step_decisions, strict=True):
                if use_checkpoint:
                    outputs = grad_checkpoint(self._forward_learner, pub, priv, decisions, use_reentrant=False)
                else:
                    outputs = self._forward_learner(pub, priv, decisions)
                opt_logits, v_priv, v_pub, belief_logits, set_active, set_logp, set_centered, set_entropy = outputs
                with torch.no_grad():
                    reg_out = reg_net(pub)
                    _, set_reg, _, _ = self.evaluate_set(reg_net, reg_out, decisions)
                set_active_seq.append(set_active)
                set_logp_seq.append(set_logp)
                set_centered_seq.append(set_centered)
                set_entropy_seq.append(set_entropy)
                set_reg_seq.append(set_reg)
                logits_seq.append(opt_logits)
                reg_logits_seq.append(reg_out.option_logits)
                v_priv_seq.append(v_priv)
                v_pub_seq.append(v_pub)
                belief_logits_seq.append(belief_logits)
                belief_targets_seq.append(priv.belief_target)
                belief_mask_seq.append(pub.deck_tracker_mask[:, -24:])
                cand_mask_seq.append(pub.cand_mask)

            bootstrap_values, bootstrap_seats = self._bootstrap(bootstrap_pub, bootstrap_priv)

            loss = compute_rnad_loss(
                logits=torch.stack(logits_seq, dim=0),
                reg_logits=torch.stack(reg_logits_seq, dim=0),
                actions=actions,
                cand_mask=torch.stack(cand_mask_seq, dim=0),
                behavior_logp=behavior_logp,
                raw_rewards=raw_rewards,
                dones=dones,
                v_priv=torch.stack(v_priv_seq, dim=0),
                v_pub=torch.stack(v_pub_seq, dim=0),
                terminal_outcomes=terminal_outcomes,
                belief_logits=torch.stack(belief_logits_seq, dim=0),
                belief_targets=torch.stack(belief_targets_seq, dim=0),
                belief_mask=torch.stack(belief_mask_seq, dim=0),
                config=rnad_cfg,
                acting_seats=acting_seats,
                bootstrap_values=bootstrap_values,
                bootstrap_seats=bootstrap_seats,
                policy_mask=policy_mask,
                loss_mask=loss_mask,
                set_policy=SetPolicyStats(
                    torch.stack(set_active_seq),
                    torch.stack(set_logp_seq),
                    torch.stack(set_centered_seq),
                    torch.stack(set_entropy_seq),
                    torch.stack(set_reg_seq),
                ),
            )
        self._optimizer_step(loss)
        return loss

    def _stage2_rnad_chunked(
        self,
        traj_pub: list[PublicObsBatch],
        traj_priv: list[PrivilegedObsBatch],
        actions: torch.Tensor,
        behavior_logp: torch.Tensor,
        raw_rewards: torch.Tensor,
        dones: torch.Tensor,
        terminal_outcomes: torch.Tensor | None,
        reg_net: TcgPolicyValueNet,
        config: RNaDConfig,
        amp_enabled: bool,
        acting_seats: torch.Tensor | None,
        bootstrap_pub: PublicObsBatch | None,
        bootstrap_priv: PrivilegedObsBatch | None,
        policy_mask: torch.Tensor | None,
        loss_mask: torch.Tensor | None,
        set_decisions: list[SetDecisions | None],
        chunk_steps: int,
    ) -> LossBreakdown:
        steps, batch_size = actions.shape
        per_step_cands = torch.stack([pub.cand_mask for pub in traj_pub])
        per_step_beliefs = torch.stack([pub.deck_tracker_mask[:, -24:] for pub in traj_pub])

        def pack(span: slice) -> tuple[PublicObsBatch, PrivilegedObsBatch, SetDecisions | None]:
            return (
                PublicObsBatch.concat(traj_pub[span]),
                PrivilegedObsBatch.concat(traj_priv[span]),
                merge_set_decisions(set_decisions[span], batch_size),
            )

        def as_trajectory(parts: list[torch.Tensor]) -> torch.Tensor:
            return torch.cat(parts, dim=0).unflatten(0, (steps, batch_size))

        # The full trajectory is needed once to compute V-trace across chunk boundaries.
        with torch.no_grad(), torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits, refs, values, set_active, set_logp, set_ref = [], [], [], [], [], []
            target_chunk = max(chunk_steps * 2, 4)
            for start in range(0, steps, target_chunk):
                pub, priv, decisions = pack(slice(start, start + target_chunk))
                out = self._forward_learner(pub, priv, decisions)
                reference = reg_net(pub)
                logits.append(out.logits)
                values.append(out.v_priv)
                refs.append(reference.option_logits)
                set_active.append(out.set_active)
                set_logp.append(out.set_logp)
                set_ref.append(self.evaluate_set(reg_net, reference, decisions)[1])
                del out, reference, pub, priv, decisions
            bootstrap_values, bootstrap_seats = self._bootstrap(bootstrap_pub, bootstrap_priv)
            target_set_logp = as_trajectory(set_logp)
            unused = torch.zeros_like(target_set_logp)
            targets = prepare_rnad_targets(
                logits=as_trajectory(logits),
                reg_logits=as_trajectory(refs),
                actions=actions,
                cand_mask=per_step_cands,
                behavior_logp=behavior_logp,
                raw_rewards=raw_rewards,
                dones=dones,
                v_priv=as_trajectory(values),
                terminal_outcomes=terminal_outcomes,
                belief_mask=per_step_beliefs,
                config=config,
                acting_seats=acting_seats,
                bootstrap_values=bootstrap_values,
                bootstrap_seats=bootstrap_seats,
                policy_mask=policy_mask,
                loss_mask=loss_mask,
                set_policy=SetPolicyStats(
                    as_trajectory(set_active), target_set_logp, unused, unused, as_trajectory(set_ref)
                ),
            )

        totals = torch.zeros(7, dtype=torch.float32, device=self.device)
        for start in range(0, steps, chunk_steps):
            span = slice(start, min(start + chunk_steps, steps))
            pub, priv, decisions = pack(span)
            chunk_shape = (span.stop - span.start, batch_size)
            # Independent autocast scopes release each graph and its cached casts after backward.
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                out = self._forward_learner(pub, priv, decisions)
                loss = compute_rnad_chunk_loss(
                    logits=out.logits.unflatten(0, chunk_shape),
                    actions=actions[span],
                    cand_mask=per_step_cands[span],
                    v_priv=out.v_priv.unflatten(0, chunk_shape),
                    v_pub=out.v_pub.unflatten(0, chunk_shape),
                    belief_logits=out.belief_logits.unflatten(0, chunk_shape),
                    belief_targets=priv.belief_target.unflatten(0, chunk_shape),
                    config=config,
                    targets=targets.time_slice(span),
                    set_policy=SetPolicyStats(
                        out.set_active.unflatten(0, chunk_shape),
                        out.set_logp.unflatten(0, chunk_shape),
                        out.set_centered.unflatten(0, chunk_shape),
                        out.set_entropy.unflatten(0, chunk_shape),
                    ),
                )
            loss.total.backward()
            assert loss.neurd_gate_rate is not None
            totals.add_(
                torch.stack(
                    [
                        loss.total.detach(),
                        loss.policy.detach(),
                        loss.priv_value.detach(),
                        loss.pub_value.detach(),
                        loss.belief.detach(),
                        loss.entropy.detach(),
                        loss.neurd_gate_rate,
                    ]
                )
            )
            del out, loss, pub, priv, decisions
        loss = LossBreakdown(
            *totals[:6].unbind(),
            kl_to_reg=targets.kl_to_reg,
            neurd_gate_rate=totals[6],
            vtrace_clip_rate=targets.vtrace_clip_rate,
        )
        self._apply_optimizer_step(loss)
        return loss

    def export_inference_weights(self, output_path: Path) -> dict[str, Any]:
        """导出剥离了 `PrivilegedCriticHead` 的纯净推理权重（`.safetensors`）

        Args:
            output_path: 目标 `.safetensors` 文件路径。

        Returns:
            导出的元信息字典（张量个数与参数总数）。
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        clean_state = {
            k: v.detach().cpu().contiguous() for k, v in self.policy_net.state_dict().items() if "priv" not in k.lower()
        }
        save_file(clean_state, str(output_path))
        return {
            "path": str(output_path),
            "tensor_count": len(clean_state),
            "param_count": sum(t.numel() for t in clean_state.values()),
        }
