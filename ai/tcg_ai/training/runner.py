"""端到端训练执行器与纯净推理权重导出工具（导出时强制剥离特权 Critic）"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from tcg_ai.contracts import ModelConfig, PrivilegedObsBatch, PublicObsBatch
from tcg_ai.embeddings import CardFeatureTable
from tcg_ai.model.network import PublicForwardOutput, TcgPolicyValueNet
from tcg_ai.model.privileged import PrivilegedCriticHead
from tcg_ai.training.rnad import LossBreakdown, RNaDConfig, SetPolicyStats, compute_rnad_loss, compute_stage1_bc_loss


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
    ) -> LossBreakdown:
        """在长度为 `T` 的并发轨迹切片上执行一次非对称 R-NaD 梯度更新"""
        self.policy_net.train()
        self.priv_critic.train()
        reg_net.eval()
        self.optimizer.zero_grad(set_to_none=True)

        amp_enabled = use_amp and self.device.type == "cuda"
        logits_seq, reg_logits_seq = [], []
        v_priv_seq, v_pub_seq = [], []
        belief_logits_seq, belief_targets_seq, belief_mask_seq = [], [], []
        cand_mask_seq = []
        set_active_seq, set_logp_seq, set_centered_seq, set_entropy_seq, set_reg_seq = [], [], [], [], []

        def _forward_step(
            pub_ref: PublicObsBatch,
            priv_ref: PrivilegedObsBatch,
            decisions: SetDecisions | None,
        ) -> tuple[torch.Tensor, ...]:
            step_out = self.policy_net(pub_ref)
            step_v_priv = self.priv_critic(step_out.h_cls, priv_ref, self.policy_net)
            return (
                step_out.option_logits,
                step_v_priv,
                step_out.public_value,
                step_out.belief_logits,
                *self.evaluate_set(self.policy_net, step_out, decisions),
            )

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            per_step_decisions = [None] * len(traj_pub) if set_decisions is None else set_decisions
            for pub, priv, decisions in zip(traj_pub, traj_priv, per_step_decisions, strict=True):
                if use_checkpoint:
                    outputs = grad_checkpoint(_forward_step, pub, priv, decisions, use_reentrant=False)
                else:
                    outputs = _forward_step(pub, priv, decisions)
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

            bootstrap_values: torch.Tensor | None = None
            bootstrap_seats: torch.Tensor | None = None
            if bootstrap_pub is not None and bootstrap_priv is not None:
                with torch.no_grad():
                    boot_out = self.policy_net(bootstrap_pub)
                    bootstrap_values = self.priv_critic(boot_out.h_cls, bootstrap_priv, self.policy_net)
                    bootstrap_seats = bootstrap_pub.acting_seat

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
