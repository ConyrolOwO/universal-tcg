"""训练期独立特权残差。所有进入此模块的共享表征都在边界处停止梯度。"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.encoder import EncodedWorld


class _CrossLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(
            nn.RMSNorm(width, eps=1e-6), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, query: Tensor, memory: Tensor, valid: Tensor) -> Tensor:
        b, q_len, d = query.shape
        q = self.q(self.norm(query)).view(b, q_len, self.heads, -1).transpose(1, 2)
        k, v = self.kv(memory).view(b, memory.size(1), 2, self.heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        query = query + self.out(mixed.transpose(1, 2).reshape(b, q_len, d))
        return query + self.ff(query)


class PrivilegedCritic(nn.Module):
    """用两层交叉注意力估计 [-1,1] 公开价值尺度上的训练残差。

    训练时独立构造，公开模型不持有特权输入或本模块的参数。输出保留未裁剪残差。
    """

    def __init__(self, config: V4ModelConfig):
        super().__init__()
        width = config.d_model // 2
        self.public_proj = nn.Linear(config.d_model, width)
        self.private_proj = nn.Linear(config.d_model, width)
        self.layers = nn.ModuleList(_CrossLayer(width, config.nhead) for _ in range(2))
        self.delta = nn.Sequential(nn.RMSNorm(width * 3, eps=1e-6), nn.Linear(width * 3, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, public: EncodedWorld, private_tokens: Tensor, private_valid: Tensor) -> Tensor:
        """返回不向策略网回传任何梯度的特权价值

        Args:
            public: 编码器输出的公开世界和行动席价值。
            private_tokens: [B,P,D] 隐藏信息，允许直接传共享卡文投影输出。
            private_valid: [B,P] 布尔掩码，允许某帧没有特权节点。

        Returns:
            [B] 公开价值的停止梯度副本加可训练残差。
        """
        h = self.public_proj(public.h.detach())
        private = self.private_proj(private_tokens.detach())
        memory = torch.cat((h, private), dim=1)
        valid = torch.cat((public.valid, private_valid), dim=1)
        query = h[:, :3]
        for layer in self.layers:
            query = layer(query, memory, valid)
        return public.value.detach() + self.delta(query.flatten(1)).squeeze(-1).float()
