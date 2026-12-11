"""V4.5 训练期通用辅助读出头：全 Pass 清栈结算预测（零推理开销，不改变 feat4 ABI）。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.v4.config import V4ModelConfig
from tcg_ai.v4.encoder import EncodedWorld


@dataclass(frozen=True)
class AllPassPrediction:
    """全 Pass 清栈后的确定性结算预测

    Attributes:
        opp_lethal_logit: 双方连续 Pass 清栈后对手立即获胜的二元对数几率 `[B]`。
        own_lethal_logit: 双方连续 Pass 清栈后我方立即获胜的二元对数几率 `[B]`。
        score_swing: 归一化净分差变化预测 `[B]`，目标范围 `[-1, 1]`（对应原始净分差除以 4 截断）。
    """

    opp_lethal_logit: Tensor
    own_lethal_logit: Tensor
    score_swing: Tensor


class AllPassAuxHead(nn.Module):
    """基于共享公开表征 `EncodedWorld.h` 预测“全 Pass 清栈结算结果”的训练期辅助头

    与特权 Critic 不同，本头仅读取脱敏公开表征且**不截断回传至主干的梯度**，
    用于在链窗口中向 `SCORES_FOR`、`TARGETS` 及链顶节点提供确定性因果梯度；
    导出 `.inference.safetensors` 时自动剥离，零线上推理成本且 100% 兼容既有权重。
    """

    def __init__(self, cfg: V4ModelConfig) -> None:
        """按主网隐藏维度与注意力头数初始化辅助池化读出头

        Args:
            cfg: 与共享公开编码器一致的 V4 模型配置。
        """
        super().__init__()
        d = cfg.d_model
        self.q_aux = nn.Parameter(torch.randn(1, cfg.nhead, 1, d // cfg.nhead) * 0.1)
        self.mlp = nn.Sequential(nn.Linear(4 * d, d // 4), nn.SiLU(), nn.Linear(d // 4, 3))

    def forward(self, world: EncodedWorld) -> AllPassPrediction:
        """从公开世界编码中池化并输出三项清栈结算预测

        Args:
            world: 编码器输出的公开上下文（保留梯度链）。

        Returns:
            包含对手即胜、我方即胜对数几率及净分差变化预测的数据对象。
        """
        h = world.h
        b, n, d = h.shape
        kv = h.view(b, n, self.q_aux.size(1), -1).transpose(1, 2)
        query = self.q_aux.to(h.dtype).expand(b, -1, -1, -1)
        pooled = F.scaled_dot_product_attention(query, kv, kv, attn_mask=world.valid[:, None, None, :])
        features = torch.cat((h[:, :3].reshape(b, 3 * d), pooled.reshape(b, d)), dim=1)
        out = self.mlp(features).float()
        return AllPassPrediction(
            opp_lethal_logit=out[:, 0],
            own_lethal_logit=out[:, 1],
            score_swing=torch.tanh(out[:, 2]),
        )
