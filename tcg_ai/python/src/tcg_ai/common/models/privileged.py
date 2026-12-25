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
    可选启用零初始化无偏原奖线性头 `delta_raw`，用于在无 R-NaD 惩罚的纯终局奖励上
    独立估计特权胜率价值。
    """

    def __init__(self, config: V4ModelConfig, enable_raw_head: bool = False):
        """初始化特权评论家

        Args:
            config: 与公开模型对齐的 V4 模型配置。
            enable_raw_head: 是否额外挂载零初始化的 385 参数无偏原奖线性头 `delta_raw`
                （默认关闭以保持存量断点与测试 100% 兼容）。
        """
        super().__init__()
        width = config.d_model // 2
        self.public_proj = nn.Linear(config.d_model, width)
        self.private_proj = nn.Linear(config.d_model, width)
        self.layers = nn.ModuleList(_CrossLayer(width, config.nhead) for _ in range(2))
        self.delta = nn.Sequential(nn.RMSNorm(width * 3, eps=1e-6), nn.Linear(width * 3, 1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        self.delta_raw: nn.Linear | None = nn.Linear(width * 3, 1) if enable_raw_head else None
        if self.delta_raw is not None:
            nn.init.zeros_(self.delta_raw.weight)
            nn.init.zeros_(self.delta_raw.bias)

    @property
    def has_raw_head(self) -> bool:
        """返回当前评论家是否已启用无偏原奖头"""
        return self.delta_raw is not None

    def _encode_normed_query(self, public: EncodedWorld, private_tokens: Tensor, private_valid: Tensor) -> Tensor:
        h = self.public_proj(public.h.detach())
        private = self.private_proj(private_tokens.detach())
        memory = torch.cat((h, private), dim=1)
        valid = torch.cat((public.valid, private_valid), dim=1)
        query = h[:, :3]
        for layer in self.layers:
            query = layer(query, memory, valid)
        return self.delta[0](query.flatten(1))

    def forward(self, public: EncodedWorld, private_tokens: Tensor, private_valid: Tensor) -> Tensor:
        """返回不向策略网回传任何梯度的特权价值

        Args:
            public: 编码器输出的公开世界和行动席价值。
            private_tokens: [B,P,D] 隐藏信息，允许直接传共享卡文投影输出。
            private_valid: [B,P] 布尔掩码，允许某帧没有特权节点。

        Returns:
            [B] 公开价值的停止梯度副本加可训练残差。
        """
        normed = self._encode_normed_query(public, private_tokens, private_valid)
        return public.value.detach() + self.delta[1](normed).squeeze(-1).float()

    def forward_raw(self, public: EncodedWorld, private_tokens: Tensor, private_valid: Tensor) -> Tensor:
        """返回不带 R-NaD 惩罚的无偏原奖特权价值，且不向公开模型回传任何梯度

        Args:
            public: 编码器输出的公开世界和行动席价值。
            private_tokens: [B,P,D] 隐藏信息，允许直接传共享卡文投影输出。
            private_valid: [B,P] 布尔掩码，允许某帧没有特权节点。

        Returns:
            [B] 公开价值的停止梯度副本加零初始化无偏原奖残差。

        Raises:
            ValueError: 当前评论家未启用 `enable_raw_head=True`。
        """
        if self.delta_raw is None:
            raise ValueError("PrivilegedCritic 未启用无偏原奖头，请构造时传入 enable_raw_head=True")
        normed = self._encode_normed_query(public, private_tokens, private_valid)
        return public.value.detach() + self.delta_raw(normed).squeeze(-1).float()

    def forward_with_raw(
        self, public: EncodedWorld, private_tokens: Tensor, private_valid: Tensor
    ) -> tuple[Tensor, Tensor]:
        """复用一次交叉注意力前向，同时返回 R-NaD 塑形特权价值与无偏原奖特权价值

        Args:
            public: 编码器输出的公开世界和行动席价值。
            private_tokens: [B,P,D] 隐藏信息，允许直接传共享卡文投影输出。
            private_valid: [B,P] 布尔掩码，允许某帧没有特权节点。

        Returns:
            `(v_priv, v_priv_raw)` 二元组，形状均为 `[B]`，两者均严格阻断向公开主干的梯度回传。

        Raises:
            ValueError: 当前评论家未启用 `enable_raw_head=True`。
        """
        if self.delta_raw is None:
            raise ValueError("PrivilegedCritic 未启用无偏原奖头，请构造时传入 enable_raw_head=True")
        normed = self._encode_normed_query(public, private_tokens, private_valid)
        base = public.value.detach()
        v_shaped = base + self.delta[1](normed).squeeze(-1).float()
        v_raw = base + self.delta_raw(normed).squeeze(-1).float()
        return v_shaped, v_raw
