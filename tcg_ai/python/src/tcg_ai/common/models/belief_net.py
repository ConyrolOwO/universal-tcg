"""仅以冻结的公开世界和 Rust 合法前缀为条件的独立两阶段信念网络。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.features.contracts import CARD_ID_OFFSET
from tcg_ai.common.models.config import FEAT4_ABI_VERSION, V4ModelConfig
from tcg_ai.common.models.decoder import _DecoderLayer
from tcg_ai.common.models.embeddings import TokenEncoder
from tcg_ai.common.models.encoder import _edge_indices, _GraphLayer, unpack_relations

if TYPE_CHECKING:
    from tcg_ai.common.features.batch import WorldBatch
    from tcg_ai.common.features.card_table import CardFeatureTable


def _temperature(t):
    if not math.isfinite(t) or t <= 0:
        raise ValueError("belief temperature must be finite and positive")
    return float(t)


@dataclass(frozen=True)
class BeliefMemory:
    """一次根编码得到的独立公开记忆

    Attributes:
        h: 世界节点及末尾候选池的上下文向量。
        valid: 合并后的有效节点掩码。
        pool_ids: 未偏移的候选定义号，填充为负一。
        pool_features: 每种牌的剩余量和公开总量各除以四，以及整手出现先验。
        closed: 各帧是否隐藏对手构筑。
    """

    h: Tensor
    valid: Tensor
    pool_ids: Tensor
    pool_features: Tensor
    closed: Tensor

    def select(self, indices: Tensor) -> BeliefMemory:
        """按帧选择公开记忆，不重新运行编码器

        Args:
            indices: 同设备的一维帧下标。

        Returns:
            按指定顺序排列的根记忆。
        """
        return BeliefMemory(
            *(x.index_select(0, indices) for x in (self.h, self.valid, self.pool_ids, self.pool_features, self.closed))
        )


@dataclass(frozen=True)
class BeliefScores:
    """整轨迹教师强制的两阶段结果

    Attributes:
        delta: 未缩放的逐步残差，末轴按 Rust 候选顺序。
        prior: 精确对数先验，非法列为负无穷。
        targets: 每个目标的候选列号。
        valid: 实际监督步。
        constrained: 受限槽监督步。
        temperature: 本次打分所用的正温度。
    """

    delta: Tensor
    prior: Tensor
    targets: Tensor
    valid: Tensor
    constrained: Tensor
    temperature: float

    def _terms(self, temperature):
        logp = (self.prior + self.delta / _temperature(temperature)).log_softmax(-1)
        return -logp.gather(-1, self.targets[..., None]).squeeze(-1).masked_fill(~self.valid, 0.0)

    def nll(self, temperature: float) -> Tensor:
        """仅对残差缩温，逐帧重算联合负对数似然

        Args:
            temperature: 校准温度。

        Returns:
            各帧所有有效步的负对数似然之和。
        """
        return self._terms(temperature).sum(1)

    @property
    def joint(self) -> Tensor:
        """返回每帧的联合负对数似然"""
        return self.nll(self.temperature)

    @property
    def loss_con(self) -> Tensor:
        """返回每帧受限槽的负对数似然"""
        return (self._terms(self.temperature) * self.constrained).sum(1)

    @property
    def loss_hand(self) -> Tensor:
        """返回给定受限槽后的规范手牌负对数似然"""
        return (self._terms(self.temperature) * ~self.constrained).sum(1)


def _public_pool(batch, specs=None):
    # 由归属表找页到帧的对应关系。不同对局的 viewer/request 可能相同。
    b, n = batch.valid.shape
    device = batch.valid.device
    entries = [[] for _ in range(b)]
    for frame, card, count in batch.opp_pool.cpu().tolist():
        if count <= 0 or card < 0:
            raise ValueError("invalid opponent pool")
        entries[frame].append((card, count))
    m = max(map(len, entries))
    stock = np.full((b, m, 2), (-1, 0), dtype=np.int64)
    for i, rows in enumerate(entries):
        if rows:
            if len(dict(rows)) != len(rows):
                raise ValueError("duplicate public pool card")
            stock[i, : len(rows)] = sorted(rows)
    # 原始副本数只来自公开构筑物理先验。图中的复制体、易主牌和跨页裁剪不能用于倒推。
    totals = stock[:, :, 1].copy()
    if specs is not None:
        if len(specs) != b:
            raise ValueError("expected one plan per public frame")
        for i, spec in enumerate(specs):
            if spec.public_totals is not None:
                if sorted(entries[i]) != list(spec.inventory):
                    raise ValueError("mismatched public physical prior")
                totals[i, : len(entries[i])] = spec.public_totals
    total = torch.as_tensor(totals, device=device)
    ids, rem = torch.as_tensor(stock, device=device).unbind(-1)
    hands = rem.new_zeros(b)
    pages = []
    for group in batch.groups:
        local, original = group.owners.unbind(1)
        page = local // group.valid.shape[1]
        frame = original // n
        indices = frame.new_zeros(len(group.valid)).scatter_(0, page, frame)
        pages.append(indices)
        hands.index_copy_(0, indices, group.players[:, 1, 9])
    # C(N-r,H)/C(N,H) = C(N-H,r)/C(N,r)。用双精度对数阶乘并单独处理必然命中。
    size = rem.sum(-1, keepdim=True).double()
    left = size - hands[:, None]
    if m and ((left < 0) & (size > 0)).any():
        raise ValueError("hidden hand exceeds public stock")

    def fact(x):
        return (x.clamp_min(0) + 1).lgamma()

    log_miss = fact(left) + fact(size - rem) - fact(left - rem) - fact(size)
    hit = torch.where(left < rem, 1.0, -log_miss.expm1()).clamp(0, 1)
    features = torch.stack((rem.double() / 4, total.double() / 4, hit), -1)
    features = features.masked_fill((ids < 0)[..., None], 0)
    return ids, features, pages


class BeliefNet(nn.Module):
    """独立的四层图编码器与两层因果受限槽和手牌解码器

    Args:
        card_table: 含两个保留行的公开卡文和结构底座。
        config: 公开特征配置，默认使用 256 维、八头和 512 维前馈层。

    Attributes:
        temperature: 仅缩放残差的离线校准温度。
        config: 用于重建网络及校验权重的完整配置。
        feat_abi_version: 输入公开表的 ABI 版本。
    """

    feat_abi_version = FEAT4_ABI_VERSION

    def __init__(self, card_table: CardFeatureTable | Tensor, config: V4ModelConfig | None = None):
        super().__init__()
        cfg = config or V4ModelConfig.tiny(d_ff=512)
        self.config = cfg
        self.temperature = 1.0
        d = cfg.d_model
        self.tokens = TokenEncoder(cfg, card_table)
        self.pool_projection = nn.Linear(3, d)
        self.layers = nn.ModuleList(_GraphLayer(cfg) for _ in range(cfg.encoder_layers))
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.stage = nn.Embedding(2, d)
        self.start = nn.Parameter(torch.randn(d) * 0.02)
        self.register_buffer(
            "frequency", torch.exp(-math.log(10000) * torch.arange(d // 2) / (d // 2)), persistent=False
        )
        self.decoder = nn.ModuleList(_DecoderLayer(cfg) for _ in range(cfg.decoder_layers))
        self.out_norm = nn.RMSNorm(d, eps=1e-6)
        self.query = nn.Linear(d, 2 * d, bias=False)
        nn.init.zeros_(self.query.weight)

    def encode(self, batch: WorldBatch, specs=None) -> BeliefMemory:
        """在每层让公开世界与可见构筑的候选池共同注意

        Args:
            batch: 经冻结 ABI 校验的公开世界，包含历史和可见性标志。
            specs: 逐帧公开计划，提供原始公开副本数。无构筑的合成局面以当前库存为总量。

        Returns:
            可供整轨迹监督或多个世界复用的根记忆。

        Raises:
            ValueError: 空批或闭表帧带有未授权的库存。
        """
        if not batch.groups:
            raise ValueError("empty belief batch")
        closed = batch.frames[:, 2] != 0
        if batch.opp_pool.numel() and closed[batch.opp_pool[:, 0]].any():
            raise ValueError("opponent pool on a closed list")
        b, n = batch.valid.shape
        ids, features, pages = _public_pool(batch, specs)
        m = ids.shape[1]
        valid = ids >= 0
        cards = self.tokens.project_cards((ids + CARD_ID_OFFSET).masked_fill(~valid, 0))
        pool = cards + self.pool_projection(features.to(cards))
        rows = []
        positions = []
        summaries = []
        for group, frames in zip(batch.groups, pages, strict=True):
            width = group.valid.shape[1]
            x = torch.cat((self.tokens(group), pool.index_select(0, frames)), 1)
            mask = torch.cat((group.valid, valid.index_select(0, frames)), 1)
            rel = F.pad(group.relations, (0, m, 0, m))
            hot = unpack_relations(rel, x.dtype)
            offsets = _edge_indices(group.links, width + m)
            for layer in self.layers:
                x = layer(x, mask, hot, group.links, offsets)
            local, original = group.owners.unbind(1)
            rows.append(x[:, :width].flatten(0, 1).index_select(0, local))
            positions.append(original)
            summaries.append(x[:, width:])
        flat = pool.new_zeros((b * n, pool.shape[-1]))
        h = flat.index_copy(0, torch.cat(positions), torch.cat(rows)).view(b, n, -1)
        if batch.cross_relations.shape[0]:
            h = self.layers[-1].cross_page(h, batch.cross_relations, batch.cross_links)
        # 跨页只合并同帧的候选节点，保留每个公开节点的唯一归属。
        page_index = torch.cat(pages)
        count = pool.new_zeros(b).index_add(0, page_index, pool.new_ones(len(page_index)))
        pooled = torch.zeros_like(pool).index_add(0, page_index, torch.cat(summaries)) / count[:, None, None].clamp_min(
            1
        )
        h = self.norm(torch.cat((h, pooled), 1))
        mask = torch.cat((batch.valid, valid), 1)
        return BeliefMemory(h.masked_fill(~mask[..., None], 0), mask, ids, features, closed)

    def _candidates(self, memory, specs):
        if len(specs) != len(memory.h):
            raise ValueError("one public belief plan required per frame")
        inventory = [list(s.inventory) for s in specs]
        width = max(1, max(map(len, inventory)))
        ids = np.full((len(specs), width), -1, dtype=np.int64)
        closed = memory.closed.tolist()
        public = memory.pool_ids.tolist()
        counts = (memory.pool_features[:, :, 0] * 4).long().tolist()
        totals = (memory.pool_features[:, :, 1] * 4).long().tolist()
        for i, rows in enumerate(inventory):
            if not closed[i] and rows != [(c, r) for c, r in zip(public[i], counts[i], strict=True) if c >= 0]:
                raise ValueError("belief plan and public inventory disagree")
            if (
                not closed[i]
                and specs[i].public_totals is not None
                and totals[i][: len(rows)] != specs[i].public_totals
            ):
                raise ValueError("encode the public root with its original deck multiplicities")
            ids[i, : len(rows)] = [c for c, _ in rows]
        m = memory.pool_ids.shape[1]
        if any(closed) or not m:
            # 闭表只允许独立假设构筑的候选定义，不使用其数量生成池特征。
            shifted = torch.as_tensor(np.where(ids >= 0, ids + CARD_ID_OFFSET, 0), device=memory.h.device)
            vectors = self.tokens.project_cards(shifted)
            if m:
                known = F.pad(memory.h[:, -m:], (0, 0, 0, width - m))
                vectors = torch.where(memory.closed[:, None, None], vectors, known)
        else:
            vectors = memory.h[:, -m:]
        return vectors, closed

    def _decode(self, previous, stage, keys, context, key_mask, past=None, position=0, frames=None):
        angle = torch.arange(position, position + previous.shape[1], device=previous.device)[:, None] * self.frequency
        x = previous + self.stage(stage) + torch.cat((angle.sin(), angle.cos()), -1)
        cache = []
        for i, layer in enumerate(self.decoder):
            x, kv = layer(x, context[i], key_mask, frames, None if past is None else past[i])
            cache.append(kv)
        con, hand = self.query(self.out_norm(x)).chunk(2, -1)
        query = torch.where(stage[..., None].bool(), hand, con)
        return (query @ keys.transpose(1, 2) / math.sqrt(x.shape[-1])).double(), cache

    def _context(self, memory):
        return [layer.memory(memory.h) for layer in self.decoder]

    def score(self, memory: BeliefMemory, specs, labels, *, temperature=None) -> BeliefScores:
        """按相同 Rust 前缀规则并行计算受限槽和单调手牌的联合损失

        Args:
            memory: 仅由公开输入编码的根记忆。
            specs: 与帧顺序一致的 Rust 计划。
            labels: 每帧一对规范的盖伏和手牌定义号序列。
            temperature: 可选的残差温度，缺省使用模型温度。

        Returns:
            逐帧联合负对数似然及可重用的未缩温残差。

        Raises:
            ValueError: 计划、标签、温度或合法前缀无效。
        """
        temp = _temperature(self.temperature if temperature is None else temperature)
        keys, closed = self._candidates(memory, specs)
        b, m, _ = keys.shape
        steps = max(1, max(len(s.eligible) + s.hand_size for s in specs))
        prior = np.full((b, steps, m), -np.inf)
        prior[:, :, 0] = 0
        targets = np.zeros((b, steps), dtype=np.int64)
        valid = np.zeros((b, steps), dtype=bool)
        con = np.zeros_like(valid)
        for i, (spec, (slots, hand)) in enumerate(zip(specs, labels, strict=True)):
            if len(slots) != len(spec.eligible) or len(hand) != spec.hand_size:
                raise ValueError("incorrect hidden zone lengths")
            columns = {c: j for j, c in enumerate(spec.card_ids)}
            for j, card in enumerate([*slots, *hand]):
                row = spec.step(list(slots[:j]), list(hand[: max(0, j - len(slots))]))
                if card not in columns or not row["mask"][columns[card]]:
                    raise ValueError("illegal belief label")
                targets[i, j] = columns[card]
                valid[i, j] = True
                con[i, j] = j < len(slots)
                prior[i, j, : len(columns)] = np.where(row["mask"], 0.0, -np.inf) if closed[i] else row["log_prior"]

        def tensor(x):
            return torch.as_tensor(x, device=keys.device)

        y, active, restricted = map(tensor, (targets, valid, con))
        previous = keys.gather(1, y[:, :-1, None].expand(-1, -1, keys.shape[-1]))
        previous = torch.cat((self.start.expand(b, 1, -1), previous), 1)
        delta, _ = self._decode(
            previous, (~restricted).long(), keys, self._context(memory), memory.valid[:, None, None, :]
        )
        return BeliefScores(delta, tensor(prior), y, active, restricted, temp)

    def forward(self, batch: WorldBatch, specs, labels, *, temperature=None) -> BeliefScores:
        """独立编码一批公开世界并计算教师强制联合损失

        Args:
            batch: 无训练侧表的公开世界。
            specs: 逐帧 Rust 合法计划。
            labels: 规范的受限槽与手牌标签，仅作为因果前缀和目标。
            temperature: 可选残差温度。

        Returns:
            两阶段逐帧得分。
        """
        return self.score(self.encode(batch, specs), specs, labels, temperature=temperature)

    def _generate(self, memory, specs, draws, seed, temperature, *, complete, uniforms=None):
        if draws < 1:
            raise ValueError("draws must be positive")
        temp = _temperature(self.temperature if temperature is None else temperature)
        keys, closed = self._candidates(memory, specs)
        b, m, d = keys.shape
        device = keys.device
        width = b * draws
        frames = torch.arange(b, device=device).repeat_interleave(draws)
        context = self._context(memory)
        if b > 1:
            context = [tuple(t.index_select(0, frames) for t in pair) for pair in context]
        else:
            context = [tuple(t.expand(width, -1, -1, -1) for t in pair) for pair in context]
        mask = memory.valid.index_select(0, frames)[:, None, None, :]
        keys = keys.index_select(0, frames)
        ids = [list(s.card_ids) for s in specs]
        counts = [len(s.eligible) for s in specs]
        lengths = [a + s.hand_size for a, s in zip(counts, specs, strict=True)]
        con = [[] for _ in range(width)]
        hands = [[] for _ in range(width)]
        residuals = [[] for _ in range(width)]
        sums = np.zeros((width, 2))
        rng = np.random.default_rng(seed)
        previous = self.start.expand(width, 1, -1)
        past = None
        for step in range(max(lengths)):
            stage = np.repeat([int(step >= a) for a in counts], draws)
            delta, past = self._decode(
                previous, torch.as_tensor(stage[:, None], device=device), keys, context, mask, past, step
            )
            delta = delta[:, 0].cpu().numpy() / temp
            prior = np.full((width, m), -np.inf)
            prior[:, 0] = 0.0
            for i, spec in enumerate(specs):
                if step >= lengths[i]:
                    continue
                cache = {}
                for k in range(i * draws, (i + 1) * draws):
                    prefix = tuple(con[k] + hands[k])
                    if prefix not in cache:
                        row = spec.step(con[k], hands[k])
                        cache[prefix] = row["log_prior"]
                    # 外部假设构筑只给出可行集合。扣去 Rust 受限槽基线以保持闭表零先验。
                    base = cache[prefix]
                    prior[k, : len(base)] = base
                    if closed[i]:
                        delta[k, : len(base)] -= np.where(np.isfinite(base), base, 0)
            logits = delta + prior
            if not np.isfinite(logits.max(axis=1)).all():
                raise ValueError("no finite continuation for belief prefix")
            logits -= logits.max(axis=1, keepdims=True)
            logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
            cdf = np.cumsum(np.exp(logp), axis=1)
            # 使用最后一个非零区间的真实上界，避免舍入后选中尾部非法列。
            u = rng.random((width, 1)) if uniforms is None else uniforms[step].reshape(width, 1)
            selected = (cdf <= u * cdf[:, -1:]).sum(axis=1)
            for k, column in enumerate(selected):
                i = k // draws
                if step >= lengths[i]:
                    continue
                (hands if stage[k] else con)[k].append(ids[i][column])
                if complete:
                    sums[k, stage[k]] += logp[k, column]
                    residuals[k].append(delta[k, : len(ids[i])].tolist())
            previous = keys.gather(1, torch.as_tensor(selected, device=device)[:, None, None].expand(-1, 1, d))
        results = []
        for i, spec in enumerate(specs):
            rows = []
            present = np.zeros(len(ids[i]), dtype=np.float64)
            col = {c: j for j, c in enumerate(ids[i])}
            for k in range(i * draws, (i + 1) * draws):
                if not complete:
                    for card in set(hands[k]):
                        present[col[card]] += 1
                    continue
                world = spec.complete(con[k], hands[k], int(rng.integers(1 << 63)), residuals[k])
                observed = [world["log_p_con"], world["log_p_hand"], world["log_p_joint"]]
                if not np.allclose(observed, [*sums[k], sums[k].sum()], atol=1e-7, rtol=0):
                    raise ValueError("belief generation diverged from Rust score")
                rows.append(world)
            results.append(rows if complete else present / draws)
        return results

    @torch.no_grad()
    def sample(self, memory: BeliefMemory, specs, *, draws=1, seed=0, temperature=None) -> list[list[dict]]:
        """从每帧独立生成多份完整世界，复用根编码、跨注意力投影及因果缓存

        Args:
            memory: 不含私有标签的公开根记忆。
            specs: 每帧的合法计划，闭表时须来自独立选取的合法假设构筑。
            draws: 每帧并行生成的世界数。
            seed: 局部采样种子。
            temperature: 仅作用于残差的正温度。

        Returns:
            按帧和样本排列的 Rust 补全结果，手牌仍为规范序。

        Raises:
            ValueError: 采样参数、合法前缀或 Rust 联合分数不一致。
        """
        return self._generate(memory, specs, draws, seed, temperature, complete=True)

    @torch.no_grad()
    def marginals(self, memory: BeliefMemory, specs, *, draws, seed, temperature=None) -> list[np.ndarray]:
        """从无标签前缀抽样估计整手至少出现一次的概率

        Args:
            memory: 仅由公开世界编码的记忆。
            specs: 逐帧 Rust 计划。
            draws: 每帧抽样次数。
            seed: 可在校准前后复用的随机种子。
            temperature: 残差温度。

        Returns:
            按每帧原生候选顺序排列的边际概率。
        """
        # 多根大样本评测时控制跨注意力 KV 的物理复制量。切块前固定逐步随机数，
        # 同一帧在不同温度下始终使用相同的均匀数，避免取样顺序影响校准对照。
        if not memory.h.is_cuda or len(specs) * draws <= 256:
            return self._generate(memory, specs, draws, seed, temperature, complete=False)
        chunk = max(1, 256 // len(specs))
        length = max(len(s.eligible) + s.hand_size for s in specs)
        uniforms = np.random.default_rng(seed).random((length, len(specs), draws))
        hits = [np.zeros(len(s.card_ids), dtype=np.float64) for s in specs]
        for start in range(0, draws, chunk):
            size = min(draws - start, chunk)
            part = self._generate(
                memory, specs, size, seed, temperature, complete=False, uniforms=uniforms[:, :, start : start + size]
            )
            for dst, prob in zip(hits, part, strict=True):
                dst += np.rint(prob * size)
        return [x / draws for x in hits]
