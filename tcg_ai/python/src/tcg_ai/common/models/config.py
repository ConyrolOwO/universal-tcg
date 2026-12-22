"""V4 轻重网络的容量档位及固定输入契约。"""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Self

FEAT4_ABI_VERSION = "feat4"


@dataclass(frozen=True)
class V4ModelConfig:
    """V4 公开策略网配置，默认使用 Tiny 档

    Attributes:
        d_model: Encoder 和 Decoder 共享的通道数。
        nhead: 两类注意力层的头数。
        d_ff: Encoder 的 SwiGLU 中间宽度。
        encoder_layers: 编码器深度。
        decoder_layers: 解码器深度。
        use_thermometer: 是否为核心数值展开阶跃特征。
        use_film: 是否启用动态条件调制。
        card_id_dropout: 训练期对可学习卡牌 ID 嵌入整卡置零的概率，用于保住未见新卡的卡文回退能力。
        soft_logit_cap: 两个动作头的软截断尺度。
        max_ord_bucket: 局部目标序号的最大查表桶，溢出另行编码。
        max_tokens: 常规页长上限。
        buckets: 由短到长的填充桶。
        num_verbs: 固定动词数。
        num_integers: 直接整数和十进制数位共用的槽数。
        num_rel_bits: 关系位数。
        num_keywords: 关键词位数。
        player_dialect_dim: 玩家方言特征数。
        use_deck_summary: 把可见构筑的剩余副本加权汇总到两个玩家节点。
        own_deck_only: 开启摘要时仅向己方玩家节点注入，不改变其余公开输入。
        num_syn_bits: feat4.1 协同关系位数，独立于冻结的 16 位世界图关系。
        syn_entity_scalars: 与协同关系一同启用的实体聚合标量数。
        deck_graph: 构筑图开关，首版保留为关闭状态。
        transition_dim: 公开边界前向摘要维度，0 表示禁用。
        value_head_residual_dim: 公开价值头规范化宽残差旁路隐层宽度，0 表示禁用。
    """

    d_model: int = 256
    nhead: int = 8
    d_ff: int = 688
    encoder_layers: int = 4
    decoder_layers: int = 2
    use_thermometer: bool = True
    use_film: bool = True
    card_id_dropout: float = 0.1
    soft_logit_cap: float = 30.0
    max_ord_bucket: int = 32
    max_tokens: int = 256
    buckets: tuple[int, ...] = (64, 128, 192, 256)
    num_verbs: int = 32
    num_integers: int = 16
    num_rel_bits: int = 16
    num_keywords: int = 64
    player_dialect_dim: int = 15
    use_deck_summary: bool = False
    own_deck_only: bool = False
    num_syn_bits: int = 0
    syn_entity_scalars: int = 0
    deck_graph: bool = False
    transition_dim: int = 0
    value_head_residual_dim: int = 0

    def __post_init__(self) -> None:
        if type(self.own_deck_only) is not bool or (self.own_deck_only and not self.use_deck_summary):
            raise ValueError("own_deck_only requires use_deck_summary")
        if min(self.nhead, self.d_model, self.d_ff, self.encoder_layers, self.decoder_layers, self.max_ord_bucket) < 1:
            raise ValueError("V4 模型各维度必须为正")
        if self.d_model % self.nhead or not isfinite(self.soft_logit_cap) or self.soft_logit_cap <= 0:
            raise ValueError("模型宽度必须整除头数，软截断尺度必须为有限正数")
        if not isfinite(self.card_id_dropout) or not 0.0 <= self.card_id_dropout < 1.0:
            raise ValueError("卡牌 ID 嵌入丢弃率必须位于 [0, 1)")
        if (self.num_verbs, self.num_integers, self.num_rel_bits, self.num_keywords, self.player_dialect_dim) != (
            32,
            16,
            16,
            64,
            15,
        ):
            raise ValueError("配置与 feat4 的固定槽位不兼容")
        if self.buckets != (64, 128, 192, 256) or self.max_tokens != 256:
            raise ValueError("分桶配置须与 Rust feat4 一致")
        if self.deck_graph is not False:
            raise ValueError("首版 feat4.1 要求 deck_graph=False")
        synergy = self.num_syn_bits, self.syn_entity_scalars
        if any(type(n) is not int for n in synergy) or synergy not in ((0, 0), (16, 5)):
            raise ValueError("num_syn_bits 与 syn_entity_scalars 必须同时关闭或使用 feat4.1 的 (16, 5)")
        if type(self.transition_dim) is not int or self.transition_dim not in (0, 28):
            raise ValueError("transition_dim 必须为 0 或 28")
        if type(self.value_head_residual_dim) is not int or self.value_head_residual_dim < 0:
            raise ValueError("value_head_residual_dim 必须为非负整数")

    @property
    def feature_set(self) -> list[str]:
        """按固定顺序返回公开权重的特征版本列表"""
        features = [FEAT4_ABI_VERSION]
        if self.num_syn_bits:
            features.append("feat4.1")
        if self.transition_dim:
            features.append("trans28.v1")
        return features

    @classmethod
    def tiny(cls, **options) -> Self:
        """构造 Tiny 档，关键字参数可覆盖默认配置"""
        return replace(cls(), **options)

    @classmethod
    def s2(cls, **options) -> Self:
        """构造 S2 备选档（6L / 384d / 1032 d_ff），关键字参数可覆盖默认配置"""
        return replace(cls(d_model=384, d_ff=1032, encoder_layers=6), **options)

    @classmethod
    def base(cls, **options) -> Self:
        """构造 Base 档，关键字参数可覆盖默认配置"""
        return replace(cls(d_model=512, d_ff=1376, encoder_layers=8), **options)

    @classmethod
    def large(cls, **options) -> Self:
        """构造 Large 档，关键字参数可覆盖默认配置"""
        return replace(cls(d_model=768, nhead=12, d_ff=2048, encoder_layers=12), **options)
