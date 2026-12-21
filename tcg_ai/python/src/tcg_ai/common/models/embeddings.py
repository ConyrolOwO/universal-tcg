"""共享卡文底座、全局头、动态实体和公开历史的分块编码。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.features.batch import SUMMARY_DIM, TokenBatch
from tcg_ai.common.features.card_table import CardFeatureTable
from tcg_ai.common.models.config import V4ModelConfig


class _FeatureNorm(nn.RMSNorm):
    """在参数精度归一化投影结果，避免 BF16 输入和 FP32 权重使融合内核失效。"""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.to(self.weight.dtype))


def _mlp(inputs: int, width: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, out), _FeatureNorm(out, eps=1e-5))


def _compress(values: Tensor) -> Tensor:
    # 不把超大计数、选项标志或有符号缺省值截到同一个桶。
    return values.sign() * values.abs().log1p()


class TokenEncoder(nn.Module):
    """将同桶内的页编码为 [页数, 桶长, D]，不读取跨请求 ID

    Args:
        config: 网络容量和消融开关。
        card_table: 冻结卡文和可选结构列，或含两个预留槽的二维张量。缺省时使用 1024 维零底座。

    Attributes:
        verb_embedding: 与轻量动作解码器共享的动词原型。
        bool_embeddings: 分别编码七个三态开关的独立嵌入。
        card_projection: 可训练的共享卡文输入投影。
        card_id_embedding: 零初始化的可学习卡牌 ID 残差嵌入，保留槽 0/1 恒为零。
        film: 可选的动态调制投影。
    """

    def __init__(self, config: V4ModelConfig, card_table: CardFeatureTable | Tensor | None = None):
        super().__init__()
        self.config = config
        d = config.d_model
        inner = d
        self.no_table = card_table is None
        if isinstance(card_table, CardFeatureTable):
            raw = torch.cat((card_table.frozen_embeddings, card_table.struct_features), dim=1)
        else:
            raw = card_table if card_table is not None else torch.zeros(2, 1024)
        if raw.ndim != 2 or raw.shape[0] < 2 or not raw.shape[1]:
            raise ValueError("卡表必须为含 PAD 与 HIDDEN_BACK 的二维矩阵")
        frozen = raw.detach().float().clone()
        frozen[:2].zero_()
        self.register_buffer("card_table", frozen, persistent=False)
        self.card_projection = nn.Linear(frozen.shape[1], inner, bias=False)
        self.card_id_embedding = nn.Embedding(frozen.shape[0], inner)
        nn.init.zeros_(self.card_id_embedding.weight)
        self.role = nn.Embedding(8, inner)
        self.static = nn.Sequential(nn.SiLU(), nn.Linear(inner, d, bias=False), _FeatureNorm(d, eps=1e-5))
        self.kind = nn.Embedding(14, d)
        self.hidden_back = nn.Parameter(torch.empty(d))
        nn.init.normal_(self.hidden_back, std=0.2)
        self.verb_embedding = nn.Embedding(config.num_verbs, d)
        self.is_draw = nn.Embedding(2, d)
        self.bool_embeddings = nn.ModuleList(nn.Embedding(3, 16) for _ in range(7))
        self.dynamic = _mlp(31 + 7 * 16 + SUMMARY_DIM + (72 if config.use_thermometer else 0), inner, d)
        self.keyword = nn.Sequential(nn.Linear(config.num_keywords, d, bias=False), _FeatureNorm(d, eps=1e-5))
        self.film = nn.Linear(d, 2 * d) if config.use_film else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        self.syn_film = nn.Linear(config.syn_entity_scalars, 2 * d, bias=False) if config.syn_entity_scalars else None
        if self.syn_film is not None:
            nn.init.zeros_(self.syn_film.weight)
        self.fuse_norm = nn.RMSNorm(d, eps=1e-5)
        self.gate = nn.Linear(d, 2 * inner)
        self.out = nn.Linear(inner, d)
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)
        self.game = _mlp(19, inner, d)
        self.player = _mlp(37, inner, d)
        self.history = _mlp(10, inner, d)
        self.order = nn.Linear(16, d, bias=False)
        self.register_buffer("frequencies", torch.exp(-torch.arange(8) * 0.75), persistent=False)
        self.register_buffer("steps", torch.arange(1, 13), persistent=False)
        self.register_buffer(
            "game_scale",
            torch.tensor([40.0, 1, 1, 1, 8, 6, 16, 64, 1, 1, 1, 4, 12, 12, 32, 12, 12, 1, 1]),
            persistent=False,
        )
        self.register_buffer(
            "player_scale",
            torch.tensor([1.0, 8, 8, 8, 1, 4, 12, 12, 12, 12, 40, 40, 4, 1, 6, 6, 6, 6] + [12] * 15),
            persistent=False,
        )
        self.register_buffer("history_scale", torch.tensor([1.0, 10, 24, 8, 1, 12, 12, 12, 4, 8]), persistent=False)

    def _cards(self, ids: Tensor) -> Tensor:
        if self.no_table:
            ids = torch.zeros_like(ids)
        proj = self.card_projection(F.embedding(ids, self.card_table))
        if self.no_table:
            return proj
        # 保留槽 0 (PAD) 与 1 (HIDDEN_BACK) 不查 ID 嵌入，避免牌背混入实体身份。
        id_emb = self.card_id_embedding(ids) * (ids >= 2).unsqueeze(-1)
        if self.training and self.config.card_id_dropout > 0.0:
            keep = F.dropout(
                torch.ones(ids.shape, device=ids.device, dtype=id_emb.dtype),
                p=self.config.card_id_dropout,
                training=True,
            ).unsqueeze(-1)
            id_emb = id_emb * keep
        return proj + id_emb

    def project_cards(self, card_ids: Tensor) -> Tensor:
        """将含保留槽偏移的卡表下标投影到公共宽度

        Args:
            card_ids: 已映射的整数下标，0 为空，1 为隐藏牌背。

        Returns:
            末维为 D 的卡文投影。特权分支取用时还需 detach。
        """
        return self.static(self._cards(card_ids)) + (card_ids == 1).unsqueeze(-1) * self.hidden_back

    def _heads(self, group: TokenBatch) -> Tensor:
        game = group.game
        # 帧内下标只用于定位节点，头部编码是否处于决战，对应战场有单独标记。
        site = game[:, 8:9] >= 0
        head = self.game(_compress(torch.cat((game[:, :8], site, game[:, 9:]), -1) / self.game_scale))
        players = group.players
        thresholds = (players[..., 3:4] <= self.steps[:3]).to(self.player_scale.dtype)
        score = players[..., 1:2] / players[..., 2:3].clamp_min(1).to(self.player_scale.dtype)
        shared = self.player(torch.cat((_compress(players / self.player_scale), _compress(score), thresholds), -1))
        return torch.cat((head[:, None], shared), dim=1)

    def _dynamic(self, group: TokenBatch) -> Tensor:
        e = group.entity
        values = e.to(self.card_table.dtype)
        # 关键词和七个独立开关走专用通道，其余列各自保留。
        fields = [
            values[..., :6] / 12,
            values[..., 6:8] / 6,
            values[..., 9:10],
            _compress(values[..., 16:34]),
            _compress(values[..., 35:]),
            _compress(group.summary.to(values.dtype)),
        ]
        for layer, column in zip(self.bool_embeddings, (8, 10, 11, 12, 13, 14, 15), strict=True):
            fields.append(layer(e[..., column] + 1))
        if self.config.use_thermometer:
            fields.append((e[..., :6, None] >= self.steps).flatten(-2).to(values.dtype))
        return self.dynamic(torch.cat(fields, dim=-1))

    def _position(self, header: Tensor) -> Tensor:
        # 不使用全局序号。连续频率编码可表示超出常规页长的局部序号。
        angle = header[..., 3:4] * self.frequencies
        position = self.order(torch.cat((angle.sin(), angle.cos()), -1))
        return position * (header[..., 2:3] == 1)

    def forward(self, group: TokenBatch) -> Tensor:
        """编码独立的三头、实体和历史，统一将填充位置清零

        Args:
            group: 带有页内归属与局部序号的同桶输入。

        Returns:
            经静态、动态和关键词分块归一化的页表征。
        """
        header = group.header
        is_event = header[..., 0:1] == 12
        context = self.kind(header[..., 0]) + self._position(header)
        roles = self.role(header[..., 1])
        stat = self.static(self._cards(group.card_ids) + roles * (~is_event))
        stat = stat + (group.card_ids == 1).unsqueeze(-1) * self.hidden_back
        dyn = self._dynamic(group)
        keywords = self.keyword(group.keywords.to(self.card_table.dtype))
        if self.film is not None:
            gamma, beta = self.film(dyn).chunk(2, dim=-1)
            stat_modulated = (1 + gamma) * stat + beta
        else:
            stat_modulated = stat
        fused = stat_modulated + dyn + keywords + context
        if self.syn_film is not None and group.syn_scalars is not None:
            syn_in = _compress(group.syn_scalars.to(self.card_table.dtype))
            syn_gamma, syn_beta = self.syn_film(syn_in).chunk(2, dim=-1)
            fused = (1 + syn_gamma.to(fused.dtype)) * fused + syn_beta.to(fused.dtype)
        gate, value = self.gate(self.fuse_norm(fused)).chunk(2, dim=-1)
        entity = fused + self.out(F.silu(gate) * value)

        events = group.history
        draw = events[..., 1]
        verb = events[..., 2]
        verbs = self.verb_embedding(verb.clamp_min(0)) * ((verb >= 0) & (draw == 0)).unsqueeze(-1)
        summary = torch.cat((events[..., 3:8], events[..., 9:]), dim=-1)
        history = self.history(summary / self.history_scale) + stat + context + verbs + self.is_draw(draw)
        rest = torch.where(is_event, history, entity)
        encoded = torch.cat((self._heads(group), rest[:, 3:]), dim=1)
        return encoded.masked_fill(~group.valid.unsqueeze(-1), 0)
