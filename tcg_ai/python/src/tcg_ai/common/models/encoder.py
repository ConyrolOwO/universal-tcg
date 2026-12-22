"""按长度分桶的图偏置 Transformer、跨页归属合并和公开价值读出。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.features.batch import TokenBatch, WorldBatch
from tcg_ai.common.features.card_table import CardFeatureTable
from tcg_ai.common.features.contracts import CARD_ID_OFFSET
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.embeddings import TokenEncoder


@dataclass(frozen=True)
class EncodedWorld:
    """与原始请求顺序一致的整帧公开上下文

    Attributes:
        h: 按帧内原始指针位置排列的 [B,N,D] 表征，每个节点恰好归属一页。
        valid: [B,N] 有效节点掩码。
        scope: [B,2] 观察席和请求号，仅用于验证指针。
        v_pub_logit: [B] 公开胜率的二元对数几率。
        host_keys: 原始批次的只读 CPU 作用域与长度。重排后丢弃，直接校验所选行。
    """

    h: Tensor
    valid: Tensor
    scope: Tensor
    v_pub_logit: Tensor
    host_keys: Tensor | None = None

    @property
    def value(self) -> Tensor:
        """将当前行动席胜率映射到搜索用的 [-1,1] 价值"""
        return 2.0 * self.v_pub_logit.float().sigmoid() - 1.0

    def select(self, indices: Tensor) -> EncodedWorld:
        """按帧号选取或重复上下文，保持请求作用域

        Args:
            indices: 与上下文同设备的一维整数索引。

        Returns:
            所选帧的表征、掩码、作用域与公开估值。
        """
        return EncodedWorld(*(x.index_select(0, indices) for x in (self.h, self.valid, self.scope, self.v_pub_logit)))


def unpack_relations(bits: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """在编码器入口一次性展开 16 位多热关系

    Args:
        bits: 密集关系矩阵或跨页稀疏边的位掩码。
        dtype: 供各层 GEMM 复用的浮点精度。

    Returns:
        输入形状末尾追加 16 个通道的多热张量。
    """
    shifts = torch.arange(16, dtype=torch.int32, device=bits.device)
    return ((bits.to(torch.int32).unsqueeze(-1) >> shifts) & 1).to(dtype)


def _edge_indices(links: Tensor, n: int) -> Tensor:
    frame, source, _, _, target = links.unbind(1)
    return torch.cat(((frame * n + source) * n + target, (frame * n + target) * n + source))


class _OrderedBias(nn.Module):
    """正反向各自学习角色和局部序号的联合偏置。"""

    def __init__(self, cfg: V4ModelConfig):
        super().__init__()
        self.limit = cfg.max_ord_bucket
        self.role = nn.Embedding(256, 2 * cfg.nhead)
        self.order = nn.Embedding(self.limit + 1, 2 * cfg.nhead)
        self.overflow = nn.Linear(63, 2 * cfg.nhead, bias=False)
        nn.init.normal_(self.role.weight, std=0.08)
        nn.init.normal_(self.order.weight, std=0.12)

    def forward(self, links: Tensor) -> Tensor:
        # 超桶部分逐位编码正 i64 的全部有效位，避免截断、哈希碰撞和浮点转整误差。
        ordinal = links[:, 3]
        extra = (ordinal - self.limit).clamp_min(0).unsqueeze(1)
        bits = (extra >> torch.arange(63, device=links.device)) & 1
        role = self.role(links[:, 2])
        order = self.order(ordinal.clamp_max(self.limit)) + self.overflow(bits.to(role.dtype))
        forward, reverse = (role + order * (1 + role)).chunk(2, dim=-1)
        return torch.cat((forward, reverse), dim=0)


class _GraphLayer(nn.Module):
    def __init__(self, cfg: V4ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.heads = cfg.nhead
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.rel_bias = nn.Linear(cfg.num_rel_bits, cfg.nhead, bias=False)
        nn.init.zeros_(self.rel_bias.weight)
        self.syn_bias = nn.Linear(cfg.num_syn_bits, cfg.nhead, bias=False) if cfg.num_syn_bits else None
        if self.syn_bias is not None:
            nn.init.zeros_(self.syn_bias.weight)
        self.ordered = _OrderedBias(cfg)
        self.ff_norm = nn.RMSNorm(d, eps=1e-6)
        self.gate_up = nn.Linear(d, 2 * cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, d, bias=False)

    def _bias(
        self,
        multi_hot: Tensor,
        links: Tensor,
        offsets: Tensor,
        syn_multi_hot: Tensor | None = None,
    ) -> Tensor:
        bias = self.rel_bias(multi_hot)
        if self.syn_bias is not None and syn_multi_hot is not None:
            bias = bias + self.syn_bias(syn_multi_hot)
        # 显式 > 0 避免 PyTorch 2.6 Dynamo 对 SymInt 隐式 bool 求值而按边数静态特化重编译。
        if links.shape[0] > 0:
            # index_add 对重复端点累加，索引包含批次号，不同链的局部序号互不干扰。
            values = self.ordered(links).to(bias.dtype)
            bias = bias.reshape(-1, self.heads).index_add(0, offsets, values).view_as(bias)
        return bias

    def forward(
        self,
        x: Tensor,
        valid: Tensor,
        multi_hot: Tensor,
        links: Tensor,
        offsets: Tensor,
        syn_multi_hot: Tensor | None = None,
    ) -> Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm(x)).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mask = self._bias(multi_hot, links, offsets, syn_multi_hot).permute(0, 3, 1, 2)
        mask = mask.masked_fill(~valid[:, None, None, :], -torch.inf)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attn.transpose(1, 2).reshape(b, n, d))
        gate, up = self.gate_up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)

    def cross_page(
        self,
        h: Tensor,
        edges: Tensor,
        links: Tensor,
        syn_edges: Tensor | None = None,
    ) -> Tensor:
        """仅为页内无法共现的端点补一次稀疏双节点注意力。"""
        # 复用末层权重。不建立 N_full² 的注意力矩阵，每条边在自身和对端之间归一。
        b, n, d = h.shape
        frame, src, dst, bits = edges.unbind(1)
        source, target = frame * n + src, frame * n + dst
        flat = h.reshape(b * n, d)
        pair = torch.stack((flat.index_select(0, source), flat.index_select(0, target)), dim=1)
        qkv = self.qkv(self.norm(pair)).view(-1, 2, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        keys = source * n + dst
        sorted_keys, permutation = keys.sort()
        offsets = permutation[torch.searchsorted(sorted_keys, _edge_indices(links, n))]
        syn_mh = (
            unpack_relations(syn_edges[:, 3], h.dtype)
            if (self.syn_bias is not None and syn_edges is not None)
            else None
        )
        bias = self._bias(unpack_relations(bits, h.dtype), links, offsets, syn_mh)
        mask = torch.stack((torch.zeros_like(bias), bias), dim=-1).unsqueeze(2)
        mixed = F.scaled_dot_product_attention(q[:, :, :1], k, v, attn_mask=mask)
        delta = self.out((mixed - v[:, :, :1]).reshape(-1, d)).to(h.dtype)
        update = torch.zeros_like(flat).index_add(0, source, delta)
        degree = h.new_zeros((b * n, 1)).index_add(0, source, h.new_ones((source.numel(), 1)))
        return (flat + update / degree.clamp_min(1)).reshape_as(h)


class _ValueResidualHead(nn.Module):
    """带前置与隐层 RMSNorm 的公开价值宽残差旁路，末层严格零初始化以支持零漂移热启动。"""

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.in_norm = nn.RMSNorm(in_dim, eps=1e-6)
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.hid_norm = nn.RMSNorm(hidden_dim, eps=1e-6)
        self.out = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, features: Tensor) -> Tensor:
        """在 FP32 下计算规范化宽残差，避开 BF16 RMSNorm 未融合路径并确保第 0 步精确为零"""
        with torch.amp.autocast(features.device.type, enabled=False):
            x = self.in_norm(features.float())
            x = F.silu(self.hid_norm(self.fc1(x)))
            return self.out(x).squeeze(-1)


class PublicValueHead(nn.Module):
    """在唯一归属节点上执行多头单查询池化，输出当前行动席的胜率 logit。"""

    def __init__(self, cfg: V4ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.q_val = nn.Parameter(torch.randn(1, cfg.nhead, 1, d // cfg.nhead) * 0.1)
        self.mlp = nn.Sequential(nn.Linear(4 * d, d // 4), nn.SiLU(), nn.Linear(d // 4, 1))
        self.residual = _ValueResidualHead(4 * d, cfg.value_head_residual_dim) if cfg.value_head_residual_dim else None

    def forward(self, h: Tensor, valid: Tensor) -> Tensor:
        """拼接三个固定头和整帧池化向量，保留回传至主干的梯度"""
        b, n, d = h.shape
        kv = h.view(b, n, self.q_val.size(1), -1).transpose(1, 2)
        query = self.q_val.to(h.dtype).expand(b, -1, -1, -1)
        pooled = F.scaled_dot_product_attention(query, kv, kv, attn_mask=valid[:, None, None, :])
        features = torch.cat((h[:, :3].reshape(b, 3 * d), pooled.reshape(b, d)), dim=1)
        base = self.mlp(features).squeeze(-1).float()
        if self.residual is not None:
            return base + self.residual(features)
        return base


class V4Encoder(nn.Module):
    """重编码器，按页分桶执行图注意力，再按单次请求的原始索引合并。"""

    def __init__(self, config: V4ModelConfig, card_table: CardFeatureTable | Tensor):
        super().__init__()
        self.tokens = TokenEncoder(config, card_table)
        self.layers = nn.ModuleList(_GraphLayer(config) for _ in range(config.encoder_layers))
        self.norm = nn.RMSNorm(config.d_model, eps=1e-6)
        self.value_head = PublicValueHead(config)
        self._compiled_group = None
        if config.use_deck_summary:
            self.deck_gate = nn.Parameter(torch.zeros(()))

    def deck_summary(self, batch: WorldBatch) -> Tensor:
        """按未见注册副本数加权复用卡文投影，返回门控前表征

        Args:
            batch: 含显式己方台账和可见对手台账的批次。

        Returns:
            形状为 [帧数, 2, 通道数] 的张量。先己方再对手，未知或空池为零。

        Raises:
            ValueError: 未开启构筑汇总或缺少己方台账。
        """
        if not self.tokens.config.use_deck_summary or batch.own_pool is None:
            raise ValueError("deck summaries require use_deck_summary and own_pool")
        own, other = batch.own_pool, batch.opp_pool
        if self.tokens.config.own_deck_only:
            other = other[:0]
        b = batch.valid.size(0)
        index = torch.cat((2 * own[:, 0], 2 * other[:, 0] + 1))
        pool = torch.cat((own[:, 1:], other[:, 1:]))
        cards = self.tokens.project_cards(pool[:, 0] + CARD_ID_OFFSET).float()
        weights = pool[:, 1:].float()
        total = weights.new_zeros(2 * b, 1).index_add_(0, index, weights)
        pooled = cards.new_zeros(2 * b, cards.size(-1)).index_add_(0, index, cards * weights)
        return (pooled / total.clamp_min(1)).view(b, 2, cards.size(-1))

    def enable_compile(self, mode: str = "default", *, backend: str = "inductor") -> None:
        """编译桶内张量计算，保留原始权重键与共享投影

        Args:
            mode: torch.compile 的模式。
            backend: 生产环境默认 Inductor，图捕获测试可使用 eager。
        """
        # 顶层扁平张量入图使 dynamic=True 覆盖变批 B 与动态有序边数，避免 dataclass 嵌套特化。
        self._compiled_group = torch.compile(
            self._group_tensors, fullgraph=True, dynamic=True, mode=mode, backend=backend
        )

    def _group_tensors(
        self,
        valid: Tensor,
        keys: Tensor,
        owners: Tensor,
        relations: Tensor,
        links: Tensor,
        game: Tensor,
        players: Tensor,
        header: Tensor,
        entity: Tensor,
        history: Tensor,
        card_ids: Tensor,
        keywords: Tensor,
        summary: Tensor,
        syn_relations: Tensor | None = None,
        syn_scalars: Tensor | None = None,
        deck: Tensor | None = None,
    ) -> Tensor:
        group = TokenBatch(
            valid,
            keys,
            owners,
            relations,
            links,
            game,
            players,
            header,
            entity,
            history,
            card_ids,
            keywords,
            summary,
            syn_relations if self.tokens.config.num_syn_bits else None,
            syn_scalars if self.tokens.config.syn_entity_scalars else None,
        )
        x = self.tokens(group)
        if deck is not None:
            # 每页都保留游戏头与两个玩家头，包括非归属的跨页副本。
            players = x[:, 1:3] + (self.deck_gate * deck).to(x.dtype)
            x = torch.cat((x[:, :1], players, x[:, 3:]), dim=1)
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        multi_hot = unpack_relations(relations, dtype)
        syn_multi_hot = (
            unpack_relations(syn_relations, dtype)
            if (self.tokens.config.num_syn_bits and syn_relations is not None)
            else None
        )
        offsets = _edge_indices(links, x.shape[1])
        for layer in self.layers:
            x = layer(x, valid, multi_hot, links, offsets, syn_multi_hot)
        return x

    def _group(self, group: TokenBatch) -> Tensor:
        return self._group_tensors(
            group.valid,
            group.keys,
            group.owners,
            group.relations,
            group.links,
            group.game,
            group.players,
            group.header,
            group.entity,
            group.history,
            group.card_ids,
            group.keywords,
            group.summary,
            group.syn_relations,
            group.syn_scalars,
        )

    def forward(self, batch: WorldBatch) -> EncodedWorld:
        """每个桶只编码一次，忽略复制的非归属节点和填充

        Args:
            batch: 由 adapt_batch 校验和分桶后的公开输入。

        Returns:
            原始帧顺序的整帧上下文，可直接用于一次跨页动作归一化。
        """
        if not batch.groups:
            h = self.norm.weight.new_empty((0, 0, self.norm.weight.numel()))
            return EncodedWorld(h, batch.valid, batch.scope, h.new_empty(0, dtype=torch.float32))
        run = self._group_tensors if self._compiled_group is None else self._compiled_group
        rows = []
        positions = []
        summaries = self.deck_summary(batch) if self.tokens.config.use_deck_summary else None
        for group in batch.groups:
            local, original = group.owners.unbind(1)
            deck = None
            if summaries is not None:
                page = local // group.valid.size(1)
                frame = original // batch.valid.size(1)
                page_frames = frame.new_zeros(group.valid.size(0)).scatter_(0, page, frame)
                deck = summaries.index_select(0, page_frames)
            encoded = run(
                group.valid,
                group.keys,
                group.owners,
                group.relations,
                group.links,
                group.game,
                group.players,
                group.header,
                group.entity,
                group.history,
                group.card_ids,
                group.keywords,
                group.summary,
                group.syn_relations,
                group.syn_scalars,
                deck,
            )
            rows.append(encoded.flatten(0, 1).index_select(0, local))
            positions.append(original)
        b, n = batch.valid.shape
        flat = rows[0].new_zeros((b * n, rows[0].size(-1)))
        h = flat.index_copy(0, torch.cat(positions), torch.cat(rows)).view(b, n, -1)
        if batch.cross_relations.shape[0]:
            h = self.layers[-1].cross_page(h, batch.cross_relations, batch.cross_links, batch.cross_syn_relations)
        h = self.norm(h)
        return EncodedWorld(h, batch.valid, batch.scope, self.value_head(h, batch.valid), batch.host_keys)
