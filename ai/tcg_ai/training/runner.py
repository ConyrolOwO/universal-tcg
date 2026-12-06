"""端到端训练执行器与纯净推理权重导出工具（导出时强制剥离特权 Critic）"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from tcg_ai.contracts import ModelConfig, PrivilegedObsBatch, PublicObsBatch
from tcg_ai.embeddings import CardFeatureTable
from tcg_ai.model.network import TcgPolicyValueNet
from tcg_ai.model.privileged import PrivilegedCriticHead
from tcg_ai.training.rnad import LossBreakdown, RNaDConfig, compute_rnad_loss, compute_stage1_bc_loss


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

    def stage1_bc_step(
        self,
        pub: PublicObsBatch,
        priv: PrivilegedObsBatch,
        teacher_actions: torch.Tensor,
        outcomes: torch.Tensor,
        use_amp: bool = True,
    ) -> LossBreakdown:
        """执行一次 Stage 1 轻度行为克隆 + 三头预热反向传播

        Args:
            pub: 公开观测批次。
            priv: 训练期特权观测批次。
            teacher_actions: Rust 战术教师选择的动作索引 `[B]`。
            outcomes: 终局胜负标签 `[B]`。
            use_amp: CUDA 环境下是否开启 BF16 自动混合精度。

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
            )
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(
            [*self.policy_net.parameters(), *self.priv_critic.parameters()],
            max_norm=1.0,
        )
        self.optimizer.step()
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

        def _forward_step(
            global_feat: torch.Tensor,
            pub_ref: PublicObsBatch,
            priv_ref: PrivilegedObsBatch,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            _ = global_feat  # 触发 PyTorch checkpoint 至少一个浮点张量输入要求
            step_out = self.policy_net(pub_ref)
            step_v_priv = self.priv_critic(step_out.h_cls, priv_ref, self.policy_net)
            return (
                step_out.option_logits,
                step_v_priv,
                step_out.public_value,
                step_out.belief_logits,
            )

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            for pub, priv in zip(traj_pub, traj_priv, strict=True):
                if use_checkpoint:
                    anchor = pub.global_feat.detach().requires_grad_(True)
                    opt_logits, v_priv, v_pub, belief_logits = grad_checkpoint(
                        lambda gf, _p=pub, _pr=priv: _forward_step(gf, _p, _pr),
                        anchor,
                        use_reentrant=False,
                    )
                else:
                    out = self.policy_net(pub)
                    opt_logits = out.option_logits
                    v_priv = self.priv_critic(out.h_cls, priv, self.policy_net)
                    v_pub = out.public_value
                    belief_logits = out.belief_logits
                with torch.no_grad():
                    reg_out = reg_net(pub)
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
            )
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(
            [*self.policy_net.parameters(), *self.priv_critic.parameters()],
            max_norm=1.0,
        )
        self.optimizer.step()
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
