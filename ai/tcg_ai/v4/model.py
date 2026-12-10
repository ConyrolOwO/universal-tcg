"""V4 公开策略与价值模型。"""

from __future__ import annotations

from torch import Tensor, nn

from tcg_ai.embeddings import CardFeatureTable
from tcg_ai.v4.batch import WorldBatch
from tcg_ai.v4.config import FEAT4_ABI_VERSION, V4ModelConfig
from tcg_ai.v4.decoder import V4Decoder
from tcg_ai.v4.encoder import EncodedWorld, V4Encoder


class V4Model(nn.Module):
    """公开模型，历史与动作解码共用动词向量

    Attributes:
        config: 容量、消融开关和 feat4 固定槽位。
        encoder: 图偏置编码器及公开价值头。
        decoder: 可重复消费同一上下文的轻自回归解码器。
    """

    feat_abi_version = FEAT4_ABI_VERSION

    def __init__(self, config: V4ModelConfig, card_table: CardFeatureTable | Tensor):
        super().__init__()
        self.config = config
        self.encoder = V4Encoder(config, card_table)
        self.decoder = V4Decoder(config, self.encoder.tokens.verb_embedding)

    def encode(self, batch: WorldBatch) -> EncodedWorld:
        """编码一批公开决策，供多路径打分或自回归推理复用"""
        return self.encoder(batch)

    def forward(self, batch: WorldBatch) -> EncodedWorld:
        """返回整帧公开表征和公开胜率 logit"""
        return self.encode(batch)

    def enable_compile(self, mode: str = "default", *, backend: str = "inductor") -> None:
        """编译重编码和轻解码的张量路径，保留原有权重键名

        Args:
            mode: torch.compile 的模式。
            backend: 生产默认 Inductor，Windows 上可用 eager 验证整图捕获。
        """
        import torch._dynamo

        # 同实例切换训/推模式与多桶长/路径长度时需要大于默认 8 的编译缓存槽位。
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        self.encoder.enable_compile(mode, backend=backend)
        self.decoder.enable_compile(mode, backend=backend)
