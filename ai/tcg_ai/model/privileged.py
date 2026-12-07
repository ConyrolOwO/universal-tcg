"""训练期专属特权 Critic 模块（推理、树搜索与评测模块严禁导入本文件）"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tcg_ai.contracts import PRIV_FEAT_DIM, ModelConfig, PrivilegedObsBatch
from tcg_ai.model.network import RMSNorm, SwiGLU, TcgPolicyValueNet


class PrivilegedCriticHead(nn.Module):
    """基于公开 `h_cls` 与特权隐藏信息做 2 层交叉注意力的低方差状态价值评估器

    Attributes:
        config: 模型配置。
        use_public_prior: 是否以公开价值为基线学习特权残差。
    """

    def __init__(self, config: ModelConfig, card_fused_dim: int) -> None:
        super().__init__()
        self.config = config
        d = config.d_model
        self.priv_proj = nn.Linear(card_fused_dim + PRIV_FEAT_DIM, d)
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
        self.value_out = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.use_public_prior = True
        nn.init.zeros_(self.value_out[-1].weight)
        nn.init.zeros_(self.value_out[-1].bias)

    def forward(
        self,
        h_cls: torch.Tensor,
        priv: PrivilegedObsBatch,
        backbone: TcgPolicyValueNet,
    ) -> torch.Tensor:
        """计算训练期特权状态价值 `V_priv(s_full) in [-1, 1]`

        Args:
            h_cls: 公开主干输出的全局表征 `[B, D]`。
            priv: 仅训练期提供的特权真值张量批次。
            backbone: 共享卡文嵌入查询的 `TcgPolicyValueNet` 实例。

        Returns:
            形状为 `[B]` 的低方差状态价值估计。
        """
        card_emb = backbone.embed_cards(priv.priv_card_id)
        kv = self.priv_proj(torch.cat([card_emb, priv.priv_feat], dim=-1))

        safe_mask = priv.priv_mask.clone()
        empty_rows = ~safe_mask.any(dim=-1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        q = h_cls.unsqueeze(1)  # [B, 1, D]
        for layer in self.cross_layers:
            qn = layer["norm_q"](q)
            kvn = layer["norm_kv"](kv)
            out, _ = layer["attn"](qn, kvn, kvn, key_padding_mask=~safe_mask, need_weights=False)
            q = q + out
            q = q + layer["ffn"](layer["norm_ffn"](q))

        q = q.squeeze(1)
        if not self.use_public_prior:
            return torch.tanh(self.value_out(q).squeeze(-1))
        # 将可公开预测的部分交给公开头，只用特权观察拟合剩余误差。
        # 公开基线独立受胜负标签训练，特权损失不改动它的输出层。
        prior = backbone.public_value_head(h_cls).detach().squeeze(-1).float()
        effect = F.rms_norm(q.float(), (q.shape[-1],))
        effect = torch.tanh(self.value_out(effect).squeeze(-1).float()) * 0.25
        return torch.tanh(prior + torch.where(empty_rows, 0.0, effect))
