"""G1 离线辅助监督。公开主干是唯一允许导出的子模块。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.checkpoint.weights import save_v4_inference_safetensors
from tcg_ai.common.models.policy import V4Model

MODES = ("none", "F", "Q", "FQ")
SCOPES = ("probe", "decoder", "partial")


class ConsequenceHead(nn.Module):
    """分别预测得分增量、两方实体存活、场权三分类与首战四分类。"""

    def __init__(self, width: int):
        super().__init__()
        self.projection = nn.Linear(width, 11)

    def forward(self, z_a: Tensor) -> dict[str, Tensor]:
        parts = self.projection(z_a).float().split((2, 2, 3, 4), dim=-1)
        return dict(zip(("score", "alive", "control", "combat"), parts, strict=True))

    def losses(self, z_a: Tensor, labels: dict[str, Tensor], mask: dict[str, Tensor]) -> dict[str, Tensor]:
        """先选有效行再计算损失，未决字段即使为 NaN 或类别越界也不参与计算。"""
        losses = {}
        for name, pred in self(z_a).items():
            keep = mask[name]
            truth = labels[name]
            vector = name in ("score", "alive")
            if keep.shape == pred.shape[:1] and name == "score":
                keep = keep[:, None].expand_as(pred)
            if (
                keep.dtype != torch.bool
                or keep.shape != truth.shape
                or truth.shape != (pred.shape if vector else pred.shape[:1])
            ):
                raise ValueError(f"invalid target or mask for {name}")
            x, y = pred[keep], truth[keep]
            if not x.numel():
                loss = x.sum()
            elif name == "score":
                loss = F.smooth_l1_loss(x, y.float())
            elif name == "alive":
                loss = F.binary_cross_entropy_with_logits(x, y.float())
            else:
                loss = F.cross_entropy(x, y.long())
            losses[name] = loss
        return losses


@dataclass(frozen=True)
class PairedReturns:
    """一个信息集内，用同一冻结公开续策在匹配世界和随机流上的逐盘胜负。"""

    worlds: tuple[int, ...]
    policy: str
    outcomes: tuple[int, ...]
    public: bool = True

    def difference(self, other: PairedReturns, *, alpha: float = 0.05) -> tuple[float, float, float]:
        """对取值 [-1,1] 的配对差使用双侧 Hoeffding 界，不对世界内的两个臂独立抽样。"""
        import math

        n = len(self.worlds)
        if (
            not self.policy
            or not self.public
            or not other.public
            or self.policy != other.policy
            or self.worlds != other.worlds
            or not n
            or len(set(self.worlds)) != n
            or not 0 < alpha < 1
        ):
            raise ValueError("need matching independent worlds and a common frozen public policy")
        if any(len(arm.outcomes) != n or not set(arm.outcomes) <= {0, 1} for arm in (self, other)):
            raise ValueError("terminal outcomes required on both arms")
        difference = (sum(self.outcomes) - sum(other.outcomes)) / n
        radius = math.sqrt(2 * math.log(2 / alpha) / n)
        return difference, max(-1.0, difference - radius), min(1.0, difference + radius)


class ContinuationValueHead(nn.Module):
    """预测同帧兄弟动作的续演胜率差。未确定的配对不提供排序梯度。"""

    def __init__(self, width: int):
        super().__init__()
        self.value = nn.Linear(width, 1)

    def forward(self, z_a: Tensor) -> Tensor:
        return self.value(z_a).float().squeeze(-1).sigmoid()

    def loss(self, z_a: Tensor, pairs: Tensor, frames: Tensor, intervals: Tensor) -> Tensor:
        """每行区间按 [左减右收益, 下界, 上界] 排列，缺失区间置 NaN。"""
        if pairs.ndim != 2 or pairs.shape[1] != 2 or intervals.shape != (len(pairs), 3) or frames.shape != (len(z_a),):
            raise ValueError("unaligned paired supervision")
        if pairs.dtype != torch.long or (pairs < 0).any() or (pairs >= len(z_a)).any():
            raise ValueError("invalid pair indices")
        left, right = pairs.unbind(1)
        if (left == right).any() or (frames[left] != frames[right]).any():
            raise ValueError("Q requires distinct sibling actions in the same frame")
        delta, lower, upper = intervals.unbind(1)
        known = torch.isfinite(intervals).all(1)
        if (known & ((lower > delta) | (delta > upper) | (lower < -1) | (upper > 1))).any():
            raise ValueError("invalid paired interval")
        valid = known & ((lower > 0) | (upper < 0))
        p = self(z_a)
        d = p[left[valid]] - p[right[valid]]
        return F.mse_loss(d, delta[valid].float(), reduction="sum") / valid.sum().clamp_min(1)


class G1Training(nn.Module):
    """训练时外挂两个可独立消融的头，冻结探针、解码器和局部编码器共用同一网络。"""

    def __init__(self, backbone: V4Model, *, mode: str = "none", scope: str = "probe", encoder_layers: int = 1):
        super().__init__()
        if mode not in MODES or scope not in SCOPES or not 1 <= encoder_layers <= len(backbone.encoder.layers):
            raise ValueError("invalid G1 ablation")
        self.backbone = backbone.requires_grad_(False)
        if scope != "probe":
            backbone.decoder.requires_grad_(True)
            # 动词嵌入与历史编码共享，单独解冻 Decoder 时也不能改写 Encoder。
            backbone.decoder.verb_embedding.requires_grad_(False)
        if scope == "partial":
            for layer in backbone.encoder.layers[-encoder_layers:]:
                layer.requires_grad_(True)
            if backbone.config.use_deck_summary:
                backbone.encoder.deck_gate.requires_grad_(True)
        # 固定创建顺序，单头组与双头组具有逐位相同的对应头初值。
        f, q = ConsequenceHead(backbone.config.d_model), ContinuationValueHead(backbone.config.d_model)
        self.consequence = f if "F" in mode else None
        self.continuation = q if "Q" in mode else None

    def forward(self, batch, sequences, offsets, masks):
        """只向共享主干传公开观察与合法路径，标签始终在前向之后使用。"""
        return self.backbone.score_actions(batch, sequences, offsets, masks, return_stop=True)

    def export(self, path: str | Path, **metadata) -> None:
        """复用严格的 feat4 公共子树白名单，永远不序列化辅助头或优化器。"""
        save_v4_inference_safetensors(path, self.backbone, **metadata)
