"""trans28.v1 的帧内候选重排与完整动作概率归一化。"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.features.actions import _offsets

_MAX_CANDIDATES = 32


def segment_log_softmax(
    log_pi_base: Tensor, delta: Tensor, frame_offsets: np.ndarray, frames: Tensor, trans_valid: Tensor
) -> Tensor:
    """在各帧完整合法路径上归一化重排分数，未枚举的帧沿用原始分数

    Args:
        log_pi_base: 自回归路径对数概率 [K]。
        delta: 限幅到 [-8, 8] 的重排残差 [K]。
        frame_offsets: 已校验的 CPU 帧到路径 CSR 边界。
        frames: 路径所属的帧号 [K]。
        trans_valid: 允许重排的帧掩码 [B]。

    Returns:
        与路径一一对齐的最终对数概率 [K]。
    """
    offsets = torch.as_tensor(frame_offsets, dtype=torch.long).to(delta.device, non_blocking=True)
    logits = log_pi_base + delta
    # log_pi_base <= 0 且残差有界。空帧及非枚举单路径的概率和可能为零。
    mass = torch.segment_reduce(logits.exp(), "sum", offsets=offsets, unsafe=True)
    log_z = mass.clamp_min(torch.finfo(mass.dtype).tiny).log()
    # 逐步 softmax 的联合质量数学上为 1，浮点重算会偏几个 ulp。零残差时仅消掉
    # 前向舍入误差，保留 log Z 的梯度，让第一次反传也能比较同帧未选中的候选。
    unchanged = torch.segment_reduce(delta.detach().abs(), "max", offsets=offsets, unsafe=True) == 0
    log_z = torch.where(unchanged, log_z - log_z.detach(), log_z)
    return logits - log_z.masked_fill(~trans_valid, 0.0).index_select(0, frames)


class TransitionReranker(nn.Module):
    """用公开结算后果和 STOP 表征，在同一帧的候选之间做一次自注意力

    Args:
        d_model: 策略解码器隐藏宽度。
        transition_dim: 每条路径的过渡特征维度。
        hidden_dim: 候选表征宽度。
        nhead: 帧内自注意力头数。
    """

    def __init__(self, d_model: int, transition_dim: int = 28, hidden_dim: int = 128, nhead: int = 4):
        super().__init__()
        self.transition_dim = transition_dim
        self.mlp_trans = nn.Sequential(
            nn.Linear(transition_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim), nn.RMSNorm(hidden_dim)
        )
        self.action = nn.Sequential(nn.Linear(d_model, hidden_dim), nn.RMSNorm(hidden_dim))
        self.gate_up = nn.Linear(2 * hidden_dim, 2 * hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, nhead, bias=False, batch_first=True)
        self.norm = nn.RMSNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(
        self,
        z_a: Tensor,
        transition_feat: Tensor | np.ndarray,
        frame_offsets: np.ndarray,
        trans_valid: Tensor | np.ndarray,
        *,
        detach_z: bool = False,
    ) -> Tensor:
        """返回限幅的路径级残差，无效帧严格为零

        Args:
            z_a: 自回归解码器的 STOP 表征 [K,D]。
            transition_feat: 桥接层或回放池中的公开摘要 [K,28]。
            frame_offsets: CPU 帧到路径的 CSR 边界，允许出现空帧。
            trans_valid: 桥接层提供的帧有效位 [B]。
            detach_z: 预热时仅阻断重排支路到 STOP 表征的反传。

        Returns:
            与输入路径同序的 FP32 残差 [K]。

        Raises:
            ValueError: 特征、有效位或帧边界不匹配。
        """
        offsets = _offsets(frame_offsets, len(z_a))
        counts = np.diff(offsets)
        if transition_feat.shape != (len(z_a), self.transition_dim) or trans_valid.shape != counts.shape:
            raise ValueError("transition features and validity must align with paths and frames")

        # 仅在 CPU 生成索引，避免 CUDA nonzero 的同步。大枚举帧和 Beam 不参与补齐，
        # 即使恰有一帧上千条路径，也不会将全批注意力放大到该宽度。
        rows = np.flatnonzero((counts >= 2) & (counts <= _MAX_CANDIDATES))
        result = z_a.new_zeros(len(z_a), dtype=torch.float32)
        if not len(rows):
            return result
        cols = np.arange(counts[rows].max())
        mask = cols < counts[rows, None]
        paths = (offsets[rows, None] + cols)[mask]
        device = z_a.device
        indices = torch.from_numpy(paths).to(device, non_blocking=True)
        positions = torch.from_numpy(np.flatnonzero(mask)).to(device, non_blocking=True)
        valid = torch.as_tensor(trans_valid, dtype=torch.bool).to(device, non_blocking=True)
        feat = torch.as_tensor(transition_feat).to(device, dtype=self.out.weight.dtype, non_blocking=True)
        a_emb = self.action((z_a.detach() if detach_z else z_a).index_select(0, indices))
        t_emb = self.mlp_trans(feat.index_select(0, indices))
        gate, up = self.gate_up(torch.cat((a_emb, t_emb), -1)).chunk(2, -1)
        tokens = F.silu(gate) * up
        padded = tokens.new_zeros((mask.size, tokens.shape[-1])).index_copy_(0, positions, tokens)
        padded = padded.view(*mask.shape, -1)
        padding = torch.from_numpy(~mask).to(device, non_blocking=True)
        context, _ = self.attn(padded, padded, padded, key_padding_mask=padding, need_weights=False)
        mixed = self.norm(tokens + context.flatten(0, 1).index_select(0, positions))
        delta = 8.0 * torch.tanh(self.out(mixed).squeeze(-1).float() / 8.0)
        owners = torch.from_numpy(np.repeat(rows, counts[rows])).to(device, non_blocking=True)
        return result.index_copy_(0, indices, delta.masked_fill(~valid.index_select(0, owners), 0.0))
