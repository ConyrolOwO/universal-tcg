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
