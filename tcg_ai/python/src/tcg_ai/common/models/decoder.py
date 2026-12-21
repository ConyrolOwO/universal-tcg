"""V4 轻量自回归策略，共享逐步条件概率与完整决策联合分数。"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from tcg_ai.common.features.actions import VERBS, ActionBatch, PackedPaths, WireLayout, WirePath
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.reranker import TransitionReranker, segment_log_softmax

if TYPE_CHECKING:
    from tcg_ai.common.models.encoder import EncodedWorld

_KV = tuple[Tensor, Tensor]
_PREFIX_BLOCK = 16
PrefixMaskFn = Callable[[list[WirePath]], PackedPaths]
AllocationFn = Callable[[list[WirePath]], Tensor]


@dataclass(frozen=True)
class SequenceScores:
    """四种文法共享的策略训练输出。

    Attributes:
        log_pi: 各完整动作的最终联合对数概率，含可选的帧内重排。
        log_p_t: 逐步选中符号的对数概率，补齐位置为零。
        entropy: 每一步完整合法分布的熵。
        valid: 路径有效步，含最后的 STOP。
        z_loss: 所有有效步的对数配分函数平方均值。
        frames: 每条路径对应的输入帧行号。
        num_frames: 原始帧数。
        z_a: 可选的末个有效 STOP 预测位置的归一化隐藏向量 [K,D]。
        delta: 可选的重排残差 [K]，逐步概率、熵和配分正则仍来自原始解码器。
    """

    log_pi: Tensor
    log_p_t: Tensor
    entropy: Tensor
    valid: Tensor
    z_loss: Tensor
    frames: Tensor
    num_frames: int
    z_a: Tensor | None = None
    delta: Tensor | None = None


def exact_tree_entropy(scores: SequenceScores) -> Tensor:
    """对完整枚举的各帧计算联合熵，保留前缀到达概率的梯度。

    Args:
        scores: 每个完整动作恰好出现一次的教师强制结果，不能传入截断束。

    Returns:
        各帧所有局部熵按目标策略占用加权后的和。每个前缀的占用等于其叶概率之和。
    """
    entropy = scores.entropy.sum(-1) if scores.delta is None else -scores.log_pi
    contribution = scores.log_pi.exp() * entropy
    return contribution.new_zeros(scores.num_frames).index_add(0, scores.frames, contribution)


def vtrace_ratio(log_pi: Tensor, behavior_logp: Tensor, rho_bar: float = 1.0) -> Tensor:
    """按完整决策计算截断重要度比率。

    Args:
        log_pi: 目标策略的联合对数概率 [K] 或逐步值 [K,T]，补齐步取零。
        behavior_logp: 采样行为的同形状对数概率。
        rho_bar: 严格正的截断上界。

    Returns:
        每条路径累加对数差后一次截断得到的重要度比率。

    Raises:
        ValueError: 输入不对齐、维度错误或截断上界无效。
    """
    if not math.isfinite(rho_bar) or rho_bar <= 0 or log_pi.shape != behavior_logp.shape or log_pi.ndim not in (1, 2):
        raise ValueError("expected matching path scores and a positive finite rho_bar")
    ratio = log_pi - behavior_logp
    if ratio.ndim == 2:
        ratio = ratio.sum(-1)
    return ratio.clamp_max(math.log(rho_bar)).exp()


def allocation_context(target: Tensor, remaining: Tensor, remaining_valid: Tensor, features: Tensor) -> Tensor:
    """拼接 B 头可用的目标、预算特征和未扫目标平均表征。

    Args:
        target: 当前目标上下文 [K,T,D]。
        remaining: 未扫目标的上下文 [K,T,M,D]。
        remaining_valid: 有效未扫目标 [K,T,M]，可全部为假。
        features: [K,T,6]，依次为剩余比例、下界、上界、恰好致死、折半、用尽。

    Returns:
        形状为 [K,T,2D+6] 的上下文，无剩余目标时池化分量为零。

    Raises:
        ValueError: 上下文形状不一致或未扫目标掩码不是布尔值。
    """
    if (
        target.ndim != 3
        or remaining.ndim != 4
        or remaining.shape[:2] != target.shape[:2]
        or remaining.shape[-1] != target.shape[-1]
        or features.shape != (*target.shape[:-1], 6)
        or remaining_valid.shape != remaining.shape[:-1]
        or remaining_valid.dtype != torch.bool
    ):
        raise ValueError("invalid allocation context shape")
    mask = remaining_valid.unsqueeze(-1)
    summary = remaining.masked_fill(~mask, 0).sum(-2) / mask.sum(-2).clamp_min(1)
    return torch.cat((target, features.to(target), summary), -1)


def _prefix_block(t: Tensor, first: int) -> Tensor:
    part = t[first : first + _PREFIX_BLOCK]
    if len(part) == _PREFIX_BLOCK:
        return part.contiguous()
    return torch.cat((part, part[:1].expand(_PREFIX_BLOCK - len(part), *part.shape[1:])))


def _frame_rows(x: Tensor, frames: Tensor | None) -> Tensor:
    if frames is None:
        return x
    # 单帧宽束和 K-option 可直接使用零步长视图，避免每条路径复制整张图。
    if x.shape[0] == 1:
        return x.expand(frames.shape[0], *x.shape[1:])
    return x.index_select(0, frames)


class _DecoderLayer(nn.Module):
    def __init__(self, config: V4ModelConfig):
        super().__init__()
        d = config.d_model
        self.heads = config.nhead
        self.self_norm = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.self_out = nn.Linear(d, d, bias=False)
        self.cross_norm = nn.RMSNorm(d)
        self.query = nn.Linear(d, d, bias=False)
        self.memory_kv = nn.Linear(d, 2 * d, bias=False)
        self.cross_out = nn.Linear(d, d, bias=False)
        self.ff_norm = nn.RMSNorm(d)
        self.gate_up = nn.Linear(d, 2 * d, bias=False)
        self.down = nn.Linear(d, d, bias=False)

    def split_heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def memory(self, h: Tensor) -> _KV:
        k, v = self.memory_kv(h).chunk(2, -1)
        return self.split_heads(k), self.split_heads(v)

    def forward(
        self, x: Tensor, memory: _KV, key_mask: Tensor, frames: Tensor | None, past: _KV | None
    ) -> tuple[Tensor, _KV]:
        q, k, v = (self.split_heads(z) for z in self.qkv(self.self_norm(x)).chunk(3, -1))
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        # 增量模式只有末位一个查询，所有缓存键均可见。
        a = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.self_out(a.transpose(1, 2).flatten(2))
        q = self.split_heads(self.query(self.cross_norm(x)))
        mk, mv = memory
        a = F.scaled_dot_product_attention(q, _frame_rows(mk, frames), _frame_rows(mv, frames), attn_mask=key_mask)
        x = x + self.cross_out(a.transpose(1, 2).flatten(2))
        gate, up = self.gate_up(self.ff_norm(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up), (k, v)


def _distribution(logits: Tensor, legal: Tensor) -> tuple[Tensor, Tensor]:
    masked = logits.float().masked_fill(~legal, -torch.inf)
    return F.log_softmax(masked, dim=-1), masked


def has_integer_candidates(masks: PackedPaths) -> bool:
    """在 CPU 端检查合法候选掩码是否包含 `kind == 2` 整数符号

    严禁按动词或 `Allocate` 推断，也严禁在 GPU 热路径调用 `.any().item()`。

    Args:
        masks: 每个路径符号对应的原生合法候选 CSR。

    Returns:
        若合法候选中存在至少一个 `kind == 2` 整数槽则返回 `True`。
    """
    symbols = np.asarray(masks["symbols"])
    return bool(len(symbols) and (symbols[:, 0] == 2).any())


class V4Decoder(nn.Module):
    """共享动词原型、完整帧指针和独立整数头的轻量解码器。

    Args:
        config: 与公开编码器一致的容量配置。
        verb_embedding: 与公开历史共享的 32 个动词原型。
    """

    def __init__(self, config: V4ModelConfig, verb_embedding: nn.Embedding):
        super().__init__()
        d = config.d_model
        self.verb_embedding = verb_embedding
        self.integer_embedding = nn.Embedding(config.num_integers, d)
        self.start = nn.Parameter(torch.randn(d) * 0.02)
        self.pointer_role = nn.Parameter(torch.randn(d) * 0.02)
        self.layers = nn.ModuleList(_DecoderLayer(config) for _ in range(config.decoder_layers))
        self.norm = nn.RMSNorm(d)
        self.action_query = nn.Linear(d, d, bias=False)
        self.amount = nn.Sequential(nn.Linear(3 * d + 6, d // 2), nn.SiLU(), nn.Linear(d // 2, config.num_integers))
        self.cap = config.soft_logit_cap
        self.scale = d**-0.5
        self.register_buffer("frequency", 10000 ** (-torch.arange(0, d, 2).float() / d), persistent=False)
        self.reranker = TransitionReranker(d, config.transition_dim) if config.transition_dim else None

    def enable_compile(self, mode: str = "default", *, backend: str = "inductor") -> None:
        """仅编译教师强制的纯张量前向，原生 CSR 校验和搜索调度留在图外。

        Args:
            mode: torch.compile 的编译模式。
            backend: Linux 可用 inductor，本地整图验证可用 eager。
        """
        self.compile(fullgraph=True, dynamic=True, mode=mode, backend=backend)

    def _embed(self, h: Tensor, frames: Tensor | None, previous: Tensor, offset: int) -> Tensor:
        n = h.shape[1]
        verb = self.verb_embedding(previous.clamp(0, VERBS - 1))
        rows = torch.arange(h.shape[0], device=h.device) if frames is None else frames
        pointer = h[rows[:, None], (previous - VERBS).clamp(0, n - 1)] + self.pointer_role
        number = self.integer_embedding((previous - VERBS - n).clamp_min(0))
        x = torch.where((previous < VERBS).unsqueeze(-1), verb, pointer)
        x = torch.where((previous >= VERBS + n).unsqueeze(-1), number, x)
        x = torch.where((previous == -1).unsqueeze(-1), self.start, x)
        phase = (torch.arange(previous.shape[1], device=h.device) + offset)[:, None] * self.frequency
        pos = torch.cat((phase.sin(), phase.cos()), -1)[:, : h.shape[-1]]
        return x + pos.to(x)

    def _decode(
        self,
        h: Tensor,
        valid: Tensor,
        frames: Tensor | None,
        previous: Tensor,
        memory: list[_KV],
        alloc_ctx: Tensor | None,
        offset: int = 0,
        past: list[_KV] | None = None,
        compute_amount: bool = True,
    ) -> tuple[Tensor, list[_KV], Tensor]:
        x = self._embed(h, frames, previous, offset)
        key_mask = _frame_rows(valid, frames)[:, None, None, :]
        cache = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, memory[i], key_mask, frames, None if past is None else past[i])
            cache.append(kv)
        z = self.norm(x)
        # action_query 无偏置，先缩放输入等价于缩放输出，并规避 PyTorch 2.6 Inductor woq 匹配缺陷。
        q = self.action_query(z * self.scale)
        verbs = F.linear(q, self.verb_embedding.weight)
        pointers = torch.bmm(q, _frame_rows(h, frames).transpose(1, 2))
        if compute_amount or alloc_ctx is not None:
            if alloc_ctx is None:
                alloc_ctx = z.new_zeros((*z.shape[:-1], 2 * z.shape[-1] + 6))
            integers = self.amount(torch.cat((z, alloc_ctx.to(z)), -1))
        else:
            integers = verbs.new_zeros((*verbs.shape[:-1], self.integer_embedding.num_embeddings))
        logits = torch.cat((verbs, pointers, integers), -1).float()
        return self.cap * torch.tanh(logits / self.cap), cache, z

    def forward(
        self,
        h: Tensor,
        valid: Tensor,
        frames: Tensor | None,
        targets: Tensor,
        alloc_ctx: Tensor | None = None,
        *,
        compute_amount: bool = True,
    ) -> Tensor:
        """右移标签，用一次因果前向输出所有步骤的双头 logits。

        Args:
            h: 编码器公开上下文 [B,N,D]。
            valid: 有效节点掩码 [B,N]。
            frames: 每条路径对应的帧号 [K]，每帧恰好一条且同序时可传 None。
            targets: 每条路径的统一轴标签 [K,T]。
            alloc_ctx: 可选对齐至金额头的上下文 [K,T,2D+6]。
            compute_amount: 是否执行整数/金额 B 头；仅纯评分且 CPU 确认无 `kind == 2` 候选时可置 False。

        Returns:
            软截断后的 [K,T,32+N+16] 原始分数，合法掩码由上层应用。
        """
        previous = F.pad(targets[:, :-1], (1, 0), value=-1)
        memory = [layer.memory(h) for layer in self.layers]
        return self._decode(h, valid, frames, previous, memory, alloc_ctx, compute_amount=compute_amount)[0]

    def _stable_step(self, encoded, previous, memory, offset, past):
        # 同一前缀在加宽和补评时可能属于不同的批次。固定增量 GEMM 与 SDPA 的行数，
        # 补位只参与自己的注意力。保留调用方的 autocast 精度和原生指针作用域。
        if encoded.h.shape[0] != 1:
            raise ValueError("stable decoding requires exactly one frame")
        frames = previous.new_zeros(_PREFIX_BLOCK)
        chunks = []
        for first in range(0, len(previous), _PREFIX_BLOCK):
            size = min(_PREFIX_BLOCK, len(previous) - first)
            context = None if past is None else [(_prefix_block(k, first), _prefix_block(v, first)) for k, v in past]
            logits, cache, _ = self._decode(
                encoded.h, encoded.valid, frames, _prefix_block(previous, first), memory, None, offset, context
            )
            chunks.append((logits[:size], [(k[:size], v[:size]) for k, v in cache]))
        if len(chunks) == 1:
            return chunks[0]
        return torch.cat([part for part, _ in chunks]), [
            (torch.cat([k for k, _ in layer]), torch.cat([v for _, v in layer]))
            for layer in zip(*(c for _, c in chunks), strict=True)
        ]

    @staticmethod
    def _scores(logits: Tensor, batch: ActionBatch, num_frames: int, z_a: Tensor | None = None) -> SequenceScores:
        logp, masked = _distribution(logits, batch.legal)
        selected = logp.gather(-1, batch.targets[..., None]).squeeze(-1).masked_fill(~batch.valid, 0.0)
        entropy = -(logp.exp() * logp.masked_fill(~batch.legal, 0.0)).sum(-1)
        entropy = entropy.masked_fill(~batch.valid, 0.0)
        partition = torch.logsumexp(masked, dim=-1)
        z_loss = partition.square().masked_fill(~batch.valid, 0.0).sum() / batch.valid.sum()
        return SequenceScores(selected.sum(-1), selected, entropy, batch.valid, z_loss, batch.frames, num_frames, z_a)

    def _with_stop(self, encoded, batch, alloc_ctx=None, *, compute_amount=True):
        frames = None if batch.aligned else batch.frames
        previous = F.pad(batch.targets[:, :-1], (1, 0), value=-1)
        memory = [layer.memory(encoded.h) for layer in self.layers]
        logits, _, z = self._decode(
            encoded.h, encoded.valid, frames, previous, memory, alloc_ctx, compute_amount=compute_amount
        )
        # pack 已校验每条路径恰有一个末位 STOP。右移后该位置尚未读到 STOP。
        rows = torch.arange(len(z), device=z.device)
        return logits, z[rows, batch.valid.sum(1) - 1]

    def _rerank(self, log_pi, z_a, frames, offsets, transition_feat, trans_valid, *, detach_z=False):
        if transition_feat is None or trans_valid is None:
            raise ValueError("transition_feat and trans_valid must be supplied together")
        valid = torch.as_tensor(trans_valid, dtype=torch.bool).to(z_a.device, non_blocking=True)
        delta = self.reranker(z_a, transition_feat, offsets, valid, detach_z=detach_z)
        return segment_log_softmax(log_pi, delta, offsets, frames, valid), delta

    def score_batch(
        self,
        encoded: EncodedWorld,
        batch: ActionBatch,
        frame_offsets: np.ndarray,
        *,
        transition_feat: Tensor | np.ndarray | None = None,
        trans_valid: Tensor | np.ndarray | None = None,
        detach_z: bool = False,
        return_stop: bool = False,
        alloc_ctx: Tensor | None = None,
    ) -> tuple[Tensor, SequenceScores]:
        """对已打包的多路径回放批次评分，复用同一次解码的逐步 logits 和 STOP 表征

        Args:
            encoded: 按帧编码一次的公开表征。
            batch: 与表征对齐的动作和掩码。
            frame_offsets: 打包时所用的 CPU 帧到路径边界。
            transition_feat: 可选公开过渡摘要 [K,28]。
            trans_valid: 与摘要配套的帧有效位 [B]。
            detach_z: 仅阻断重排支路到解码器的梯度。
            return_stop: 无重排时是否也返回 STOP 表征。
            alloc_ctx: 可选的分配上下文。

        Returns:
            原始逐步 logits 及联合路径评分。

        Raises:
            ValueError: 过渡摘要与帧或路径不匹配。
        """
        rerank = self.reranker is not None and (transition_feat is not None or trans_valid is not None)
        if not (rerank or return_stop):
            frames = None if batch.aligned else batch.frames
            logits = self(encoded.h, encoded.valid, frames, batch.targets, alloc_ctx)
            return logits, self._scores(logits, batch, len(encoded.h))
        logits, z_a = self._with_stop(encoded, batch, alloc_ctx)
        scores = self._scores(logits, batch, len(encoded.h), z_a)
        if rerank:
            final, delta = self._rerank(
                scores.log_pi, z_a, batch.frames, frame_offsets, transition_feat, trans_valid, detach_z=detach_z
            )
            scores = replace(scores, log_pi=final, delta=delta)
        return logits, scores

    def score_sequences(
        self,
        encoded: EncodedWorld,
        sequences: PackedPaths,
        sequence_offsets: np.ndarray,
        masks: PackedPaths,
        alloc_ctx: Tensor | None = None,
        *,
        return_stop: bool = False,
        transition_feat: Tensor | np.ndarray | None = None,
        trans_valid: Tensor | np.ndarray | None = None,
        detach_z: bool = False,
    ) -> SequenceScores:
        """用同一次前向对所有帧的规范序列执行教师强制打分。

        Args:
            encoded: 原帧顺序的完整上下文。
            sequences: Rust 规范路径 CSR。
            sequence_offsets: 每个帧对应路径的起止边界。
            masks: 每个路径符号对应的原生合法候选 CSR。
            alloc_ctx: 由 allocation_context 生成的 [K,T,2D+6]，缺省为零。
            return_stop: 训练或诊断时同时收集每条路径预测 STOP 时的表征。
            transition_feat: 可选公开过渡摘要 [K,28]。
            trans_valid: 与摘要配套的帧有效位 [B]。
            detach_z: 预热时仅阻断重排支路到解码器的梯度。

        Returns:
            逐步概率、熵、联合分数、配分函数正则和有效位掩码。

        Raises:
            ValueError: CSR 损坏、指针作用域失效或标签不合法。
        """
        batch = ActionBatch.pack(encoded, sequences, sequence_offsets, masks)
        return self.score_batch(
            encoded,
            batch,
            sequence_offsets,
            transition_feat=transition_feat,
            trans_valid=trans_valid,
            detach_z=detach_z,
            return_stop=return_stop,
            alloc_ctx=alloc_ctx,
        )[1]

    def score_log_probs(
        self,
        encoded: EncodedWorld,
        sequences: PackedPaths,
        sequence_offsets: np.ndarray,
        masks: PackedPaths,
        *,
        return_step_logp: bool = False,
        transition_feat: Tensor | np.ndarray | None = None,
        trans_valid: Tensor | np.ndarray | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """纯评分剪枝接口（D1）：跳过无用熵/配分正则及未触发的整数 B 头，保持逐位零误差

        仅限无梯度纯推理、采样或蒸馏教师打标调用。利用 `encoded.host_keys` 在 CPU 端完成
        `ActionBatch.pack` 与 `kind == 2` 候选判定，保留完整 `32 + N + 16` 轴与原归约序。

        Args:
            encoded: 原帧顺序的完整公开上下文。
            sequences: Rust 规范路径 CSR。
            sequence_offsets: 每个帧对应路径的起止边界。
            masks: 每个路径符号对应的原生合法候选 CSR。
            return_step_logp: 是否同时返回逐步选中符号的对数概率 `log_p_t`（供 `step_greedy` 使用）。
            transition_feat: 可选公开过渡摘要 [K,28]。
            trans_valid: 与摘要配套的帧有效位 [B]。

        Returns:
            默认返回联合对数概率 `log_pi` `[K]`；当 `return_step_logp=True` 时返回 `(log_pi, log_p_t)`。

        Raises:
            RuntimeError: 在启用梯度的训练上下文中调用纯评分剪枝接口。
            ValueError: CSR 损坏、指针作用域失效或标签不合法。
        """
        if torch.is_grad_enabled():
            raise RuntimeError("score_log_probs is restricted to no-grad inference/scoring")
        batch = ActionBatch.pack(encoded, sequences, sequence_offsets, masks)
        has_integers = has_integer_candidates(masks)
        frames = None if batch.aligned else batch.frames
        rerank = self.reranker is not None and (transition_feat is not None or trans_valid is not None)
        if rerank:
            logits, z_a = self._with_stop(encoded, batch, compute_amount=has_integers)
        else:
            logits = self(encoded.h, encoded.valid, frames, batch.targets, compute_amount=has_integers)
        logp, _ = _distribution(logits, batch.legal)
        selected = logp.gather(-1, batch.targets[..., None]).squeeze(-1).masked_fill(~batch.valid, 0.0)
        log_pi = selected.sum(-1)
        if rerank:
            log_pi, _ = self._rerank(log_pi, z_a, batch.frames, sequence_offsets, transition_feat, trans_valid)
        if return_step_logp:
            return log_pi, selected
        return log_pi

    def score_serial(
        self,
        encoded: EncodedWorld,
        sequences: PackedPaths,
        sequence_offsets: np.ndarray,
        masks: PackedPaths,
        alloc_ctx: Tensor | None = None,
        *,
        stable_layout: bool = False,
    ) -> SequenceScores:
        """按时间步串行打分，K 条轨迹共享编码器投影并分别缓存因果 KV。

        Args:
            encoded: 原帧顺序的完整上下文。
            sequences: 需要逐步评分的规范路径 CSR。
            sequence_offsets: 帧到路径的偏移。
            masks: 各步合法候选 CSR。
            alloc_ctx: 与教师强制路径相同的逐步金额上下文。
            stable_layout: 搜索内单帧保护动作沿用 Beam 的固定分块与逐步打分，不接受外置金额上下文。

        Returns:
            与并行打分相同形状的逐步和联合结果。

        Raises:
            ValueError: CSR 损坏、指针作用域失效或标签不合法。
        """
        batch = ActionBatch.pack(encoded, sequences, sequence_offsets, masks)
        if stable_layout and alloc_ctx is not None:
            raise ValueError("external allocation context is unsupported in stable search")
        memory = [layer.memory(encoded.h) for layer in self.layers]
        previous = torch.full_like(batch.targets[:, :1], -1)
        outputs = []
        past = None
        for i in range(batch.targets.shape[1]):
            context = None if alloc_ctx is None else alloc_ctx[:, i : i + 1]
            if stable_layout:
                logits, past = self._stable_step(encoded, previous, memory, i, past)
            else:
                logits, past, _ = self._decode(
                    encoded.h, encoded.valid, batch.frames, previous, memory, context, i, past
                )
            outputs.append(logits)
            previous = batch.targets[:, i : i + 1]
        return self._scores(torch.cat(outputs, dim=1), batch, encoded.h.shape[0])

    @torch.no_grad()
    def _search(
        self,
        encoded: EncodedWorld,
        prefix_mask_fn: PrefixMaskFn,
        width: int,
        allocation_fn: AllocationFn | None,
        sample: bool,
        generator: torch.Generator | None,
        stable_layout: bool = False,
    ) -> list[tuple[WirePath, float]]:
        if width < 1 or encoded.h.shape[0] != 1:
            raise ValueError("search requires a single frame and positive width")
        if stable_layout and allocation_fn is not None:
            raise ValueError("external allocation context is unsupported in stable search")
        h = encoded.h
        layout = WireLayout.from_world(encoded)
        memory = [layer.memory(h) for layer in self.layers]
        paths: list[WirePath] = [[]]
        scores = [0.0]
        finished: list[tuple[WirePath, float]] = []
        previous = torch.full((1, 1), -1, dtype=torch.long, device=h.device)
        past = None
        while paths:
            raw = prefix_mask_fn(paths)
            legal, parents, cols = layout.masks(raw, np.zeros(len(paths), dtype=np.int64))
            if stable_layout:
                logits, past = self._stable_step(encoded, previous, memory, len(paths[0]), past)
            else:
                frames = torch.zeros(len(paths), device=h.device, dtype=torch.long)
                ctx = allocation_fn(paths) if allocation_fn is not None else None
                logits, past, _ = self._decode(h, encoded.valid, frames, previous, memory, ctx, len(paths[0]), past)
            logp, _ = _distribution(logits[:, 0], torch.as_tensor(legal, device=h.device))
            # 只把合法候选的联合分数带回 CPU。保留已完成路径参与竞争，
            # 使不同深度的叶子共享同一个束宽预算。
            flat = torch.as_tensor(parents * layout.vocab + cols, device=h.device)
            delta = logp.flatten().index_select(0, flat)
            if sample:
                pick = torch.multinomial(delta.exp(), 1, generator=generator).item()
                top = [(float(delta[pick]) + scores[0], pick)]
            else:
                joint = delta.cpu().numpy().astype(np.float64) + np.asarray(scores)[parents]
                all_scores = np.concatenate((joint, [p for _, p in finished]))
                top = [(float(all_scores[i]), i) for i in np.argsort(-all_scores, kind="stable")[:width]]
            kept, next_paths, next_scores, source, last = [], [], [], [], []
            symbols = np.asarray(raw["symbols"])
            for score, idx in top:
                if idx >= len(cols):
                    kept.append(finished[idx - len(cols)])
                    continue
                path = [*paths[parents[idx]], symbols[idx].tolist()]
                if cols[idx] == 0:
                    kept.append((path, score))
                else:
                    next_paths.append(path)
                    next_scores.append(score)
                    source.append(parents[idx])
                    last.append(cols[idx])
            paths, scores, finished = next_paths, next_scores, kept
            if paths:
                idx = torch.as_tensor(source, device=h.device, dtype=torch.long)
                past = [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in past]
                previous = torch.as_tensor(last, device=h.device, dtype=torch.long)[:, None]
        return finished


def beam_search(
    decoder: V4Decoder,
    encoded: EncodedWorld,
    prefix_mask_fn: PrefixMaskFn,
    width: int,
    *,
    allocation_fn: AllocationFn | None = None,
    stable_layout: bool = False,
) -> list[tuple[WirePath, float]]:
    """对单帧做有限宽前缀搜索，返回互异完整路径和原始联合对数概率。

    Args:
        decoder: 轻自回归网络。
        encoded: 仅包含待评估请求的一帧。
        prefix_mask_fn: 批量前缀到原生 PackedPaths 掩码的回调。
        width: 同时保留的最大路径数，包括已完成路径。
        allocation_fn: 可选的批量前缀到 [K,1,2D+6] 金额上下文的回调。
        stable_layout: 搜索内固定前缀分块，要求单帧独立编码且无外置金额上下文。

    Returns:
        按原始联合概率降序排列的路径和分数，最多 width 条。

    Raises:
        ValueError: 束宽非正、输入不止一帧或原生掩码无效。
    """
    return decoder._search(encoded, prefix_mask_fn, width, allocation_fn, False, None, stable_layout)


def sample_action(
    decoder: V4Decoder,
    encoded: EncodedWorld,
    prefix_mask_fn: PrefixMaskFn,
    *,
    generator: torch.Generator | None = None,
    allocation_fn: AllocationFn | None = None,
) -> tuple[WirePath, float]:
    """按每步完整合法分布采样一个规范动作，同时返回联合对数概率。

    Args:
        decoder: 轻量解码器。
        encoded: 待采样的单帧公开上下文。
        prefix_mask_fn: 批量前缀到合法候选 CSR 的回调。
        generator: 与推理设备匹配的可选随机数源。
        allocation_fn: 可选的逐步金额上下文回调。

    Returns:
        采样所得的完整路径和原始联合对数概率。

    Raises:
        ValueError: 输入帧数不为一或原生掩码无效。
    """
    return decoder._search(encoded, prefix_mask_fn, 1, allocation_fn, True, generator)[0]
