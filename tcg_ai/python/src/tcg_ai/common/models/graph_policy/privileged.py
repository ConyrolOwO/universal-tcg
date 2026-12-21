"""训练期专属特权 Critic"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from tcg_ai.common.features.contracts import PRIV_FEAT_DIM
from tcg_ai.common.models.graph_policy.network import (
    RMSNorm,
    SwiGLU,
    _compile_forward,
    _mask_with_first_fallback,
    _sdpa_mha,
)

if TYPE_CHECKING:
    from tcg_ai.common.features.contracts import ModelConfig, PrivilegedObsBatch
    from tcg_ai.common.models.graph_policy.network import PublicForwardOutput, TcgPolicyValueNet


class PrivilegedCriticHead(nn.Module):
    """在公开胜率的有符号回报尺度上学习训练期特权残差

    Attributes:
        config: 控制注意力尺寸及公开主干梯度的模型配置。
    """

    def __init__(self, config: ModelConfig, card_fused_dim: int) -> None:
        """构建训练期特权回报头

        Args:
            config: 决定注意力和前馈层尺寸的模型规格。
            card_fused_dim: 共享卡牌嵌入拼接后的列数。
        """
        super().__init__()
        self.config = config
        d = config.d_model
        self.priv_proj = nn.Linear(card_fused_dim + PRIV_FEAT_DIM, d)
        self.priv_norm = RMSNorm(d)
        self.entity_norm = RMSNorm(d)
        self.entity_to_priv = nn.MultiheadAttention(d, config.nhead, dropout=config.dropout, batch_first=True)
        self.priv_to_entity = nn.MultiheadAttention(d, config.nhead, dropout=config.dropout, batch_first=True)
        self.cross_layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm_q": RMSNorm(d),
                        "norm_kv": RMSNorm(d),
                        "attn": nn.MultiheadAttention(d, config.nhead, dropout=config.dropout, batch_first=True),
                        "norm_ffn": RMSNorm(d),
                        "ffn": SwiGLU(d, config.d_ff, dropout=config.dropout),
                    }
                )
                for _ in range(config.priv_layers)
            ]
        )
        self.value_norm = RMSNorm(d)
        self.value_out = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.value_out[-1].weight)
        nn.init.zeros_(self.value_out[-1].bias)
        self._core_fn = self._forward_core

    def enable_compile(self, mode: str = "default") -> None:
        """编译特权 Critic 的张量前向函数并保留原权重键名

        Args:
            mode: 传给 `torch.compile` 的编译模式。
        """
        self._core_fn = _compile_forward(self._forward_core, mode)

    def forward(
        self,
        public: PublicForwardOutput,
        priv: PrivilegedObsBatch,
        backbone: TcgPolicyValueNet,
        *,
        entity_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """计算公开价值与无界特权回报残差之和

        Args:
            public: 当前公开前向结果，提供全局表征、实体表征和公开价值基线。
            priv: 仅训练期提供的特权真值张量批次。
            backbone: 提供共享卡牌特征嵌入的公开网络。
            entity_mask: 公开实体有效位。省略时从补零后的实体表征推断。

        Returns:
            形状为 `[B]` 的特权回报估计。公开价值基线路径始终停止梯度。
        """
        h_cls, ent_h = public.h_cls, public.ent_h
        card_emb = backbone.embed_cards(priv.priv_card_id)
        if self.config.detach_backbone_for_priv:
            h_cls, ent_h, card_emb = h_cls.detach(), ent_h.detach(), card_emb.detach()
        if entity_mask is None:
            entity_mask = ent_h.ne(0).any(dim=-1)
        delta = self._core_fn(h_cls, ent_h, entity_mask, card_emb, priv.priv_feat, priv.priv_mask)
        return public.public_value.detach() + delta

    def _forward_core(
        self,
        h_cls: torch.Tensor,
        ent_h: torch.Tensor,
        entity_mask: torch.Tensor,
        card_emb: torch.Tensor,
        priv_feat: torch.Tensor,
        priv_mask: torch.Tensor,
    ) -> torch.Tensor:
        priv_h = self.priv_proj(torch.cat([card_emb, priv_feat], dim=-1)).masked_fill(~priv_mask.unsqueeze(-1), 0.0)
        safe_priv, empty_priv = _mask_with_first_fallback(priv_mask)
        safe_entity, empty_entity = _mask_with_first_fallback(entity_mask)
        # 空序列先保留占位键处理注意力，再屏蔽其输出及投影偏置。
        entities = self.entity_norm(ent_h.masked_fill(~entity_mask.unsqueeze(-1), 0.0))
        priv_kv = self.priv_norm(priv_h)
        entity_update = _sdpa_mha(self.priv_to_entity, entities, priv_kv, priv_kv, ~safe_priv)
        entity_update = entity_update.masked_fill(empty_priv[:, None, None], 0.0)
        entities = (entities + entity_update).masked_fill(~entity_mask.unsqueeze(-1), 0.0)
        priv_update = _sdpa_mha(self.entity_to_priv, priv_kv, entities, entities, ~safe_entity)
        priv_update = priv_update.masked_fill(empty_entity[:, None, None], 0.0)
        kv = (priv_h + priv_update).masked_fill(~priv_mask.unsqueeze(-1), 0.0)

        q = h_cls.unsqueeze(1)
        for layer in self.cross_layers:
            qn = layer["norm_q"](q)
            kvn = layer["norm_kv"](kv)
            out = _sdpa_mha(layer["attn"], qn, kvn, kvn, ~safe_priv)
            q = q + out
            q = q + layer["ffn"](layer["norm_ffn"](q))

        delta = self.value_out(self.value_norm(q.squeeze(1))).squeeze(-1).float()
        return delta.masked_fill(empty_priv, 0.0)


PrivilegedCriticHeadV3 = PrivilegedCriticHead
