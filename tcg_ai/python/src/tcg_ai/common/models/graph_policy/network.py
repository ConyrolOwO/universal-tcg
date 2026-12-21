"""feat3 图偏置 Pre-LN Transformer 与全形态公开动作头"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import ParamSpec, TypeVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from tcg_ai.common.features.card_table import CardFeatureTable
from tcg_ai.common.features.contracts import (
    AUX_TEMPO_DIM,
    CAND_FEAT_DIM,
    CHOICE_META_DIM,
    DECK_TRACKER_FEAT_DIM,
    ENTITY_FEAT_DIM,
    GLOBAL_DIM,
    HISTORY_FEAT_DIM,
    MAX_CANDIDATES,
    MAX_ENTITIES,
    MAX_HISTORY,
    NUM_ACTION_KINDS,
    NUM_REL_EDGE_TYPES,
    OPP_BELIEF_SLOTS,
    ModelConfig,
    PublicObsBatch,
)

PrefixMaskFn = Callable[[list[int]], tuple[torch.Tensor, bool] | torch.Tensor]
_ForwardParams = ParamSpec("_ForwardParams")
_ForwardResult = TypeVar("_ForwardResult")


def _compile_forward(
    fn: Callable[_ForwardParams, _ForwardResult], mode: str
) -> Callable[_ForwardParams, _ForwardResult]:
    from torch._dynamo import config as dynamo_config

    # 同一前向函数会为 rollout、目标网络和带梯度训练分别编译，并且各自遍历不同桶。
    key = "recompile_limit" if hasattr(dynamo_config, "recompile_limit") else "cache_size_limit"
    compiled = torch.compile(fn, mode=mode, fullgraph=True, dynamic=True)

    def run(*args: _ForwardParams.args, **kwargs: _ForwardParams.kwargs) -> _ForwardResult:
        with dynamo_config.patch({key: max(64, getattr(dynamo_config, key))}):
            return compiled(*args, **kwargs)

    return run


def _mask_with_first_fallback(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    empty = ~mask.any(dim=-1)
    return torch.cat((mask[:, :1] | empty.unsqueeze(1), mask[:, 1:]), dim=1), empty


def _sdpa_mha(
    attn: nn.MultiheadAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    invalid_key: torch.Tensor,
) -> torch.Tensor:
    """用 `F.scaled_dot_product_attention` 执行标准 MHA，兼容 PyTorch 2.6 动态形状编译"""
    dim = attn.embed_dim
    nhead = attn.num_heads
    head_dim = attn.head_dim
    w = attn.in_proj_weight
    b = attn.in_proj_bias
    if query is key and key is value:
        qkv = F.linear(query, w, b).unflatten(-1, (3, nhead, head_dim))
        q, k, v = qkv.unbind(dim=-3)
    elif key is value:
        w_q, w_kv = w.split((dim, dim * 2), dim=0)
        b_q, b_kv = (None, None) if b is None else b.split((dim, dim * 2), dim=0)
        q = F.linear(query, w_q, b_q).unflatten(-1, (nhead, head_dim))
        kv = F.linear(key, w_kv, b_kv).unflatten(-1, (2, nhead, head_dim))
        k, v = kv.unbind(dim=-3)
    else:
        w_q, w_k, w_v = w.chunk(3, dim=0)
        b_q, b_k, b_v = (None, None, None) if b is None else b.chunk(3, dim=0)
        q = F.linear(query, w_q, b_q).unflatten(-1, (nhead, head_dim))
        k = F.linear(key, w_k, b_k).unflatten(-1, (nhead, head_dim))
        v = F.linear(value, w_v, b_v).unflatten(-1, (nhead, head_dim))
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        attn_mask=(~invalid_key)[:, None, None, :],
        dropout_p=attn.dropout if attn.training else 0.0,
    )
    return attn.out_proj(out.transpose(1, 2).contiguous().flatten(2))


class NoLegalActionError(ValueError):
    """动作选票没有满足规则的选择"""


class RMSNorm(nn.Module):
    """带可训练缩放的均方根归一化"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """初始化均方根归一化

        Args:
            dim: 输入的末维大小。
            eps: 均方根分母中的稳定常数。
        """
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对末维做 RMS 归一化并缩放

        Args:
            x: 末维与缩放权重一致的输入。
        Returns:
            形状与输入相同的归一化张量。
        """
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class SwiGLU(nn.Module):
    """SwiGLU 门控前馈子层"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        """初始化两个门控投影与输出投影

        Args:
            d_model: 输入和输出的隐藏维度。
            d_ff: 门控输入投影的隐藏维度。
            dropout: 训练时的随机失活概率。
        """
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行门控线性变换与下投影

        Args:
            x: 张量形状为 `[..., D]` 的隐藏状态。
        Returns:
            形状与输入一致的前馈更新。
        """
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class GraphBiasedTransformerBlock(nn.Module):
    """支持实体关系偏置的 Pre-LN Transformer 编码层"""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.0) -> None:
        """初始化图偏置注意力与前馈层

        Args:
            d_model: 主干隐藏维度。
            nhead: 注意力头数，须整除主干隐藏维度。
            d_ff: 前馈层隐藏维度。
            dropout: 训练时的随机失活概率。
        Raises:
            ValueError: `d_model` 不能被 `nhead` 整除。
        """
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model={d_model} 必须整除 nhead={nhead}")
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rel_bias = nn.Embedding(NUM_REL_EDGE_TYPES, nhead)
        nn.init.zeros_(self.rel_bias.weight)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        invalid_key: torch.Tensor,
        rel_edge_type: torch.Tensor,
        ent_len: int,
    ) -> torch.Tensor:
        """计算带实体关系偏置的多头自注意力与 SwiGLU 前馈

        Args:
            x: 序列隐状态 `[B, L, D]`，其中 `1..1+ent_len` 为实体区块。
            invalid_key: 共享的无效键布尔掩码 `[B, 1, 1, L]`。
            rel_edge_type: 当前实体桶的离散关系矩阵 `[B, ent_len, ent_len]`。
            ent_len: 实体桶长度。

        Returns:
            更新后的序列隐状态 `[B, L, D]`。
        """
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        rel_b = self.rel_bias(rel_edge_type).to(dtype=q.dtype).permute(0, 3, 1, 2)
        suffix = seq_len - ent_len - 1
        attn_bias = F.pad(rel_b, (1, suffix, 1, suffix)).masked_fill(invalid_key, float("-inf"))

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_bias,
            dropout_p=self.drop.p if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.drop(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class CandidateInteractionBlock(nn.Module):
    """候选对公开序列的交叉注意力与候选间自注意力"""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.0) -> None:
        """初始化候选交互层

        Args:
            d_model: 候选和公开序列的隐藏维度。
            nhead: 两个注意力层的头数。
            d_ff: 前馈层隐藏维度。
            dropout: 训练时的随机失活概率。
        """
        super().__init__()
        self.norm_q = RMSNorm(d_model)
        self.norm_kv = RMSNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_self = RMSNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_ffn = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        cand_h: torch.Tensor,
        cand_mask: torch.Tensor,
        seq_h: torch.Tensor,
        invalid_seq_key: torch.Tensor,
        invalid_cand_key: torch.Tensor,
    ) -> torch.Tensor:
        """执行候选与场面交叉交互及候选间横向对比

        Args:
            cand_h: 候选表示 `[B, M, D]`。
            cand_mask: 合法候选掩码 `[B, M]`。
            seq_h: 主干公开序列 `[B, L, D]`。
            invalid_seq_key: 交叉注意力的无效键掩码 `[B, L]`。
            invalid_cand_key: 候选自注意力的无效键掩码 `[B, M]`，每行至少保留一个键。
        Returns:
            交互后的候选表示 `[B, M, D]`。
        """
        q = self.norm_q(cand_h)
        kv = self.norm_kv(seq_h)
        cross_out = _sdpa_mha(self.cross_attn, q, kv, kv, invalid_seq_key)
        cand_h = cand_h + cross_out

        s = self.norm_self(cand_h)
        self_out = _sdpa_mha(self.self_attn, s, s, s, invalid_cand_key)
        cand_h = cand_h + self_out * cand_mask.unsqueeze(-1).to(cand_h.dtype)
        cand_h = cand_h + self.ffn(self.norm_ffn(cand_h))
        return cand_h


class AutoregressivePointerHead(nn.Module):
    """使用原生前缀硬掩码选择和重放 `Set` 与 `Ordered` 动作"""

    def __init__(self, d_model: int, max_steps: int = 16, *, embed_init_std: float | None = 0.02) -> None:
        """初始化按选票类型和步号调节的指针头

        Args:
            d_model: 全局状态与候选的隐藏维度。
            max_steps: 步号嵌入的上限，超过上限的步共享最后一项。
            embed_init_std: 类型和步号嵌入的初始标准差。`None` 沿用 PyTorch 初始化。
        """
        super().__init__()
        self.d_model = d_model
        self.stop_embed = nn.Parameter(torch.zeros(d_model))
        self.ordered_embed = nn.Embedding(2, d_model)
        self.step_pos_embed = nn.Embedding(max_steps + 1, d_model)
        if embed_init_std is not None:
            for embedding in (self.ordered_embed, self.step_pos_embed):
                nn.init.normal_(embedding.weight, std=embed_init_std)
        self.query_gru = nn.GRUCell(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.query_proj = nn.Linear(d_model, d_model, bias=False)

    def step_logits(
        self,
        state: torch.Tensor,
        cand_keys: torch.Tensor,
        valid_cand_mask: torch.Tensor,
        can_stop: torch.Tensor,
        step_idx: int,
        is_ordered: bool | torch.Tensor,
    ) -> torch.Tensor:
        """计算单步指针在 `[M 个候选 + 1 个 STOP 槽]` 上的合法 logits

        Args:
            state: 当前指针隐状态 `[B, D]`。
            cand_keys: 投影后的候选键 `[B, M, D]`。
            valid_cand_mask: 当前步允许选中的候选掩码 `[B, M]`。
            can_stop: 当前步是否允许结束选择 `[B]`。
            step_idx: 当前自回归步号。
            is_ordered: 全批次统一的选票类型，或按样本指定的 `[B]` 布尔张量。`True` 表示 `Ordered`。

        Returns:
            掩码后的 logits `[B, M + 1]`，末列为 `STOP`。
        Raises:
            ValueError: 逐样本选票类型的形状或类型不符合约定。
        """
        bsz = state.shape[0]
        pos_id = min(step_idx, self.step_pos_embed.num_embeddings - 1)
        if isinstance(is_ordered, torch.Tensor):
            if is_ordered.shape != (bsz,) or is_ordered.dtype != torch.bool:
                raise ValueError("逐样本 is_ordered 必须是形状为 [B] 的布尔张量")
            kind_embed = self.ordered_embed(is_ordered.to(device=state.device, dtype=torch.long))
        else:
            kind_embed = self.ordered_embed.weight[int(is_ordered)]
        cond = kind_embed + self.step_pos_embed.weight[pos_id]
        q = self.query_proj(state + cond)  # [B, D]
        scale = self.d_model**-0.5

        cand_logits = torch.einsum("bd,bmd->bm", q, cand_keys) * scale
        stop_key = self.key_proj(self.stop_embed).unsqueeze(0).expand(bsz, -1)
        stop_logit = (q * stop_key).sum(dim=-1, keepdim=True) * scale

        logits = torch.cat([cand_logits, stop_logit], dim=-1)
        full_mask = torch.cat([valid_cand_mask, can_stop.unsqueeze(-1)], dim=-1)
        return logits.masked_fill(~full_mask, float("-inf"))

    @staticmethod
    def _prefix_legality(
        prefix: list[int],
        cand_mask: torch.Tensor,
        min_items: int,
        max_items: int,
        is_ordered: bool,
        prefix_mask_fn: PrefixMaskFn | None,
    ) -> tuple[torch.Tensor, bool]:
        valid = cand_mask[0].clone()
        can_stop = len(prefix) >= min_items
        if len(prefix) >= max_items:
            valid.zero_()
        if prefix:
            if is_ordered:
                valid[prefix] = False
            else:
                valid[: prefix[-1] + 1] = False

        remaining_required = min_items - len(prefix)
        if remaining_required > 1:
            if is_ordered:
                valid &= valid.sum() >= remaining_required
            else:
                suffix_count = valid.flip(0).cumsum(0).flip(0)
                valid &= suffix_count >= remaining_required

        if prefix_mask_fn is not None:
            native_legality = prefix_mask_fn(prefix)
            if isinstance(native_legality, tuple):
                native_mask, native_can_stop = native_legality
                can_stop = can_stop and native_can_stop
            else:
                native_mask = native_legality
            valid &= native_mask.to(device=valid.device, dtype=torch.bool)
        return valid, can_stop

    def evaluate_sequence(
        self,
        h_cls: torch.Tensor,
        cand_h: torch.Tensor,
        cand_mask: torch.Tensor,
        selected: list[int],
        min_items: int,
        max_items: int,
        is_ordered: bool = False,
        prefix_mask_fn: PrefixMaskFn | None = None,
    ) -> torch.Tensor:
        """计算单条样本上给定合法 `Set` / `Ordered` 序列的精确联合对数概率

        Args:
            h_cls: 单样本全局表征 `[1, D]`。
            cand_h: 单样本候选表征 `[1, M, D]`。
            cand_mask: 基础合法候选掩码 `[1, M]`。
            selected: 已按规范序排列的候选下标列表。
            min_items: 选票要求的最少项数。
            max_items: 选票允许的最多项数。
            is_ordered: 是否为有序选票。
            prefix_mask_fn: 可选原生前缀回调，返回 `[M]` 合法掩码与是否可以结束。

        Returns:
            标量联合对数概率 `log pi(selected | s)`。

        Raises:
            ValueError: 指定选择不满足逐步合法约束。
        """
        device = h_cls.device
        num_cands = cand_h.shape[1]
        cand_keys = self.key_proj(cand_h)
        state = h_cls
        chosen_prefix: list[int] = []
        total_logp = torch.zeros((), dtype=torch.float32, device=device)

        for step_idx in range(len(selected) + 1):
            valid, can_stop = self._prefix_legality(
                chosen_prefix, cand_mask, min_items, max_items, is_ordered, prefix_mask_fn
            )
            if step_idx == len(selected):
                target_idx = num_cands
                allowed = can_stop
            else:
                target_idx = selected[step_idx]
                allowed = 0 <= target_idx < num_cands and bool(valid[target_idx].item())
            if not allowed:
                raise ValueError(f"指针动作在前缀 {chosen_prefix} 后不可选：{target_idx}")
            stop_tensor = torch.tensor([can_stop], dtype=torch.bool, device=device)
            logits = self.step_logits(state, cand_keys, valid.unsqueeze(0), stop_tensor, step_idx, is_ordered)
            log_probs = F.log_softmax(logits.float(), dim=-1)
            total_logp = total_logp + log_probs[0, target_idx]
            if target_idx == num_cands:
                break
            chosen_prefix.append(target_idx)
            state = self.query_gru(cand_h[:, target_idx, :], state)

        return total_logp

    def evaluate_sequences(
        self,
        h_cls: torch.Tensor,
        cand_h: torch.Tensor,
        selected: torch.Tensor,
        step_valid_masks: torch.Tensor,
        step_can_stop: torch.Tensor,
        is_ordered: bool | torch.Tensor = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """批量重放已记录合法掩码的自回归动作

        Args:
            h_cls: 全局表示 `[B, D]`。
            cand_h: 候选表示 `[B, M, D]`。
            selected: 选中索引 `[B, K]`，尾部以 `-1` 填充。
            step_valid_masks: 每步候选掩码 `[B, K+1, M]`。
            step_can_stop: 每步原生结束掩码 `[B, K+1]`。
            is_ordered: 是否保留选中顺序。传入 `[B]` 布尔张量可在同一批次重放两种选票。

        Returns:
            三个 `[B]` 张量，依次为联合对数概率、选中项中心化 logit 之和、沿已选前缀的熵之和。
        """
        bsz, num_cands, _ = cand_h.shape
        selected = selected.long()
        lengths = (selected >= 0).sum(dim=-1)
        stop_index = selected.new_full((bsz,), num_cands)
        logp = h_cls.new_zeros(bsz, dtype=torch.float32)
        centered = torch.zeros_like(logp)
        entropy = torch.zeros_like(logp)

        with torch.autocast(device_type=h_cls.device.type, enabled=False):
            state = h_cls.float()
            candidates = cand_h.float()
            cand_keys = self.key_proj(candidates)
            for step_idx in range(selected.shape[1] + 1):
                active = lengths >= step_idx
                valid = step_valid_masks[:, step_idx] & active.unsqueeze(-1)
                can_stop = step_can_stop[:, step_idx] | ~active
                if step_idx < selected.shape[1]:
                    is_pick = lengths > step_idx
                    chosen = torch.where(is_pick, selected[:, step_idx], stop_index)
                else:
                    chosen = stop_index

                logits = self.step_logits(state, cand_keys, valid, can_stop, step_idx, is_ordered)
                log_probs = F.log_softmax(logits, dim=-1)
                mask = torch.cat([valid, can_stop.unsqueeze(-1)], dim=-1)
                safe_logits = logits.masked_fill(~mask, 0.0)
                safe_log_probs = log_probs.masked_fill(~mask, 0.0)
                chosen_logp = log_probs.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
                chosen_logit = safe_logits.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
                logp = logp + chosen_logp
                centered = centered + (chosen_logit - safe_logits.sum(dim=-1) / mask.sum(dim=-1))
                entropy = entropy - (log_probs.exp() * safe_log_probs).sum(dim=-1)

                if step_idx < selected.shape[1]:
                    picked = chosen.clamp(max=num_cands - 1).view(bsz, 1, 1).expand(-1, 1, candidates.shape[-1])
                    picked_h = candidates.gather(1, picked).squeeze(1)
                    state = torch.where(is_pick.unsqueeze(-1), self.query_gru(picked_h, state), state)

        return logp, centered, entropy

    @torch.no_grad()
    def sample_sequence(
        self,
        h_cls: torch.Tensor,
        cand_h: torch.Tensor,
        cand_mask: torch.Tensor,
        min_items: int,
        max_items: int,
        temperature: float = 1.0,
        is_ordered: bool = False,
        prefix_mask_fn: PrefixMaskFn | None = None,
    ) -> tuple[list[int], torch.Tensor, list[torch.Tensor], list[bool]]:
        """按温度采样合法指针动作并保存每步掩码

        Args:
            h_cls: 单行全局表示 `[1, D]`。
            cand_h: 候选表示 `[1, M, D]`。
            cand_mask: 候选基础掩码 `[1, M]`。
            min_items: 最少选择数。
            max_items: 最多选择数。
            temperature: 对 logits 应用的采样温度。
            is_ordered: 是否保留选中顺序。
            prefix_mask_fn: 可选原生前缀回调，返回合法掩码与是否可以结束。

        Returns:
            选中索引、联合采样对数概率、逐步候选掩码及结束掩码，包含最终结束步。

        Raises:
            NoLegalActionError: 规则没有任何可完成的选择。
        """
        num_cands = cand_h.shape[1]
        cand_keys = self.key_proj(cand_h)
        state = h_cls
        prefix: list[int] = []
        step_valid_masks: list[torch.Tensor] = []
        step_can_stop: list[bool] = []
        total_logp = torch.zeros((), dtype=torch.float32, device=h_cls.device)
        for step_idx in range(max_items + 1):
            valid, can_stop = self._prefix_legality(prefix, cand_mask, min_items, max_items, is_ordered, prefix_mask_fn)
            if not can_stop and not bool(valid.any().item()):
                raise NoLegalActionError(f"指针动作在前缀 {prefix} 后没有合法后续")
            step_valid_masks.append(valid)
            step_can_stop.append(can_stop)
            stop_tensor = torch.tensor([can_stop], dtype=torch.bool, device=h_cls.device)
            logits = self.step_logits(state, cand_keys, valid.unsqueeze(0), stop_tensor, step_idx, is_ordered)
            log_probs = F.log_softmax(logits[0].float() / max(temperature, 1e-4), dim=-1)
            selected = int(torch.multinomial(log_probs.exp(), num_samples=1).item())
            total_logp = total_logp + log_probs[selected]
            if selected == num_cands:
                return prefix, total_logp, step_valid_masks, step_can_stop
            prefix.append(selected)
            state = self.query_gru(cand_h[:, selected, :], state)
        raise NoLegalActionError(f"指针动作在前缀 {prefix} 后不能结束")

    @torch.no_grad()
    def beam_search(
        self,
        h_cls: torch.Tensor,
        cand_h: torch.Tensor,
        cand_mask: torch.Tensor,
        min_items: int,
        max_items: int,
        beam_width: int = 6,
        is_ordered: bool = False,
        prefix_mask_fn: PrefixMaskFn | None = None,
    ) -> list[tuple[list[int], float]]:
        """为树搜索生成 Top-K 合法 `Set` / `Ordered` 宏动作组合（0% 非法率）

        Args:
            h_cls: 单样本全局表征 `[1, D]`。
            cand_h: 单样本候选表征 `[1, M, D]`。
            cand_mask: 基础合法候选掩码 `[1, M]`。
            min_items: 最少选择数量。
            max_items: 最多选择数量。
            beam_width: 束搜索宽度 `B`。
            is_ordered: 是否保留顺序。
            prefix_mask_fn: 可选原生前缀回调，返回合法掩码与是否可以结束。

        Returns:
            按联合对数概率降序排列的 `(selected_indices, log_prob)` 列表，至多 `beam_width` 项。
        """
        device = h_cls.device
        num_cands = cand_h.shape[1]
        cand_keys = self.key_proj(cand_h)

        beams: list[tuple[float, list[int], torch.Tensor]] = [(0.0, [], h_cls)]
        completed: list[tuple[list[int], float]] = []
        for step_idx in range(max_items + 1):
            next_beams: list[tuple[float, list[int], torch.Tensor]] = []
            for score, prefix, state in beams:
                valid, can_stop = self._prefix_legality(
                    prefix, cand_mask, min_items, max_items, is_ordered, prefix_mask_fn
                )
                if not can_stop and not bool(valid.any().item()):
                    continue
                stop_tensor = torch.tensor([can_stop], dtype=torch.bool, device=device)
                logits = self.step_logits(state, cand_keys, valid.unsqueeze(0), stop_tensor, step_idx, is_ordered)
                log_probs = F.log_softmax(logits.float(), dim=-1)[0]
                if can_stop:
                    completed.append((prefix, score + float(log_probs[num_cands].item())))
                k_take = min(beam_width, int(valid.sum().item()))
                top_vals, top_idxs = torch.topk(log_probs[:num_cands], k=k_take)
                for val, idx_t in zip(top_vals.tolist(), top_idxs.tolist(), strict=True):
                    nxt_state = self.query_gru(cand_h[:, idx_t, :], state)
                    next_beams.append((score + val, [*prefix, idx_t], nxt_state))
            if not next_beams:
                break
            next_beams.sort(key=lambda item: item[0], reverse=True)
            beams = next_beams[:beam_width]

        completed.sort(key=lambda item: item[1], reverse=True)
        return completed[:beam_width]


MAX_ALLOCATE_STEPS = 64


class AllocateHead(nn.Module):
    """为合法整数分配建立唯一的单调追加路径"""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.alloc_feat_proj = nn.Linear(4, d_model)
        self.alloc_state_proj = nn.Linear(d_model, d_model, bias=False)
        self.scorer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.stop_scorer = nn.Sequential(
            nn.Linear(d_model + 2, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )

    @staticmethod
    def _integer_tensor(value: int | torch.Tensor, device: torch.device) -> torch.Tensor:
        tensor = torch.as_tensor(value, device=device)
        if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
            raise NoLegalActionError("分配选票与目标数量必须为原始整数")
        return tensor.long()

    def _ballot(
        self,
        cand_mask: torch.Tensor,
        budget: int | torch.Tensor,
        min_each: int | torch.Tensor,
        max_each: int | torch.Tensor,
        allow_unused: bool | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        size = cand_mask.shape[0]
        device = cand_mask.device
        total, minimum, maximum = (
            self._integer_tensor(value, device).reshape(-1) for value in (budget, min_each, max_each)
        )
        unused = torch.as_tensor(allow_unused, device=device).reshape(-1)
        if unused.dtype != torch.bool or any(
            len(value) not in (1, size) for value in (total, minimum, maximum, unused)
        ):
            raise NoLegalActionError("分配选票元数据必须为标量或每行一个值")
        total, minimum, maximum, unused = (value.expand(size) for value in (total, minimum, maximum, unused))
        int32_max = torch.iinfo(torch.int32).max
        if torch.any((total < 0) | (minimum < 0) | (maximum < minimum) | (total > int32_max) | (maximum > int32_max)):
            raise NoLegalActionError("分配选票的预算和上下界超出原始整数范围")

        allocation = cand_mask.long() * minimum.unsqueeze(-1)
        remaining = total - allocation.sum(dim=-1)
        capacity = cand_mask.sum(dim=-1) * maximum
        if torch.any((remaining < 0) | (~unused & (total > capacity))):
            raise NoLegalActionError("分配选票的目标上下界与预算不相容")
        if torch.any(remaining > MAX_ALLOCATE_STEPS):
            raise ValueError(f"分配选票剩余预算超过 {MAX_ALLOCATE_STEPS} 个单位追加步")
        return allocation, total, maximum, unused

    def _step_logits(
        self,
        h_cls: torch.Tensor,
        cand_h: torch.Tensor,
        cand_mask: torch.Tensor,
        allocation: torch.Tensor,
        budget: torch.Tensor,
        max_each: torch.Tensor,
        allow_unused: torch.Tensor,
        cursor: torch.Tensor,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        capacity = (max_each.unsqueeze(-1) - allocation).masked_fill(~cand_mask, 0)
        remaining = budget - allocation.sum(dim=-1)
        suffix = capacity.flip((-1,)).cumsum(dim=-1).flip((-1,))
        indices = torch.arange(cand_h.shape[1], device=cand_h.device)
        valid = (capacity > 0) & (indices >= cursor.unsqueeze(-1))
        valid &= (suffix >= remaining.unsqueeze(-1)) | allow_unused.unsqueeze(-1)
        valid &= active.unsqueeze(-1) & (remaining > 0).unsqueeze(-1)
        # 批回放结束的行使用确定性的占位步，避免对全负无穷行求 softmax。
        stop_valid = (allow_unused & (remaining > 0)) | ~active

        unit_scale = max_each.clamp_min(1).unsqueeze(-1)
        total_scale = budget.clamp_min(1)
        remaining_fraction = remaining / total_scale
        weights = allocation / total_scale.unsqueeze(-1)
        alloc_summary = torch.einsum("bm,bmd->bd", weights.to(cand_h.dtype), cand_h)
        state = h_cls + self.alloc_state_proj(alloc_summary)
        features = torch.stack(
            (
                allocation / unit_scale,
                capacity / unit_scale,
                remaining_fraction.unsqueeze(-1).expand_as(allocation),
                allow_unused.unsqueeze(-1).expand_as(allocation),
            ),
            dim=-1,
        )
        features = features.masked_fill(~cand_mask.unsqueeze(-1), 0.0).to(cand_h.dtype)
        candidate_ctx = cand_h + self.alloc_feat_proj(features)
        logits = self.scorer(torch.cat((candidate_ctx, state.unsqueeze(1).expand_as(cand_h)), dim=-1)).squeeze(-1)
        stop_extras = torch.stack((remaining_fraction, allow_unused.float()), dim=-1).to(state.dtype)
        stop_logits = self.stop_scorer(torch.cat((state, stop_extras), dim=-1))
        legal = torch.cat((valid, stop_valid.unsqueeze(-1)), dim=-1)
        logits = torch.cat((logits, stop_logits), dim=-1).float().masked_fill(~legal, -torch.inf)
        return logits, legal

    def sample_or_evaluate(
        self,
        h_cls: torch.Tensor,
        cand_h: torch.Tensor,
        cand_mask: torch.Tensor,
        budget: int,
        min_each: int,
        max_each: int,
        allow_unused: bool,
        target_allocations: list[int] | None = None,
        greedy: bool = False,
    ) -> tuple[list[int], torch.Tensor]:
        """生成一条合法分配或求其完整路径的对数概率

        Args:
            h_cls: 单行全局表示，形状为 `[1, D]`。
            cand_h: 单行候选表示，形状为 `[1, M, D]`。
            cand_mask: 合法候选掩码，形状为 `[1, M]`。
            budget: 总可分配预算。
            min_each: 每个合法目标的分配下界。
            max_each: 每个合法目标的分配上界。
            allow_unused: 是否允许保留未使用的预算。
            target_allocations: 可选目标分配向量，含无效位置的零。
            greedy: 无目标向量时是否逐步选择最大概率动作。

        Returns:
            分配向量与可微的标量联合对数概率。

        Raises:
            NoLegalActionError: 分配配置或目标不合法。
            ValueError: 剩余预算超出追加步上限。
        """
        if target_allocations is not None:
            target = torch.as_tensor(target_allocations, device=cand_mask.device).reshape(1, -1)
            if target.numel() == 0:
                target = target.long()
            logp, _, _ = self.evaluate_allocations(
                h_cls, cand_h, cand_mask, target, budget, min_each, max_each, allow_unused
            )
            return target_allocations, logp[0]

        allocation, total, maximum, unused = self._ballot(cand_mask, budget, min_each, max_each, allow_unused)
        cursor = total.new_zeros(1)
        active = torch.ones_like(unused)
        remaining = int((total - allocation.sum(dim=-1)).item())
        logp = h_cls.float().sum() * 0.0
        for _ in range(remaining):
            logits, _ = self._step_logits(h_cls, cand_h, cand_mask, allocation, total, maximum, unused, cursor, active)
            log_probs = F.log_softmax(logits[0], dim=-1)
            chosen = log_probs.argmax() if greedy else torch.multinomial(log_probs.exp(), num_samples=1)[0]
            logp = logp + log_probs[chosen]
            if chosen.item() == cand_h.shape[1]:
                break
            cursor = chosen.unsqueeze(0)
            allocation = allocation + torch.zeros_like(allocation).scatter(1, cursor.unsqueeze(-1), 1)
        return allocation[0].tolist(), logp

    def evaluate_allocations(
        self,
        h_cls: torch.Tensor,
        cand_h: torch.Tensor,
        cand_mask: torch.Tensor,
        target_allocations: torch.Tensor,
        budget: int | torch.Tensor,
        min_each: int | torch.Tensor,
        max_each: int | torch.Tensor,
        allow_unused: bool | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """按唯一的追加路径批量重放整数分配

        Args:
            h_cls: 全局表示，形状为 `[B, D]`。
            cand_h: 候选表示，形状为 `[B, M, D]`。
            cand_mask: 合法候选掩码，形状为 `[B, M]`。
            target_allocations: 目标分配整数矩阵，形状为 `[B, M]`。
            budget: 总预算，标量或形状为 `[B]`。
            min_each: 合法目标的分配下界，标量或形状为 `[B]`。
            max_each: 合法目标的分配上界，标量或形状为 `[B]`。
            allow_unused: 是否允许保留未使用的预算，布尔标量或形状为 `[B]`。

        Returns:
            三个形状为 `[B]` 的张量，依次为联合对数概率、逐步中心化 logit 之和、沿路径的熵之和。

        Raises:
            NoLegalActionError: 分配配置或目标不合法。
            ValueError: 剩余预算超出追加步上限。
        """
        allocation, total, maximum, unused = self._ballot(cand_mask, budget, min_each, max_each, allow_unused)
        target = self._integer_tensor(target_allocations, cand_mask.device)
        if target.shape != cand_mask.shape:
            raise NoLegalActionError("目标分配必须和候选掩码形状一致")
        extra = target - allocation
        capacity = maximum.unsqueeze(-1).masked_fill(~cand_mask, 0) - allocation
        if torch.any((extra < 0) | (extra > capacity)):
            raise NoLegalActionError("目标分配不满足候选掩码或上下界")
        unspent = total - target.sum(dim=-1)
        if torch.any((unspent < 0) | (~unused & (unspent != 0))):
            raise NoLegalActionError("目标分配不满足预算")

        ends = extra.cumsum(dim=-1)
        length = extra.sum(dim=-1)
        steps = length + (unspent > 0)
        logp = h_cls.float().sum(dim=-1) * 0.0
        centered = torch.zeros_like(logp)
        entropy = torch.zeros_like(logp)
        if not steps.numel():
            return logp, centered, entropy

        cursor = torch.zeros_like(length)
        for step in range(int(steps.max().item())):
            pick = length > step
            active = steps > step
            # 走过的累计区间恰好给出当前索引，空区间（含掩码位置）会被跨过。
            chosen = torch.where(pick, (ends <= step).sum(dim=-1), cand_h.shape[1]).unsqueeze(-1)
            logits, legal = self._step_logits(
                h_cls, cand_h, cand_mask, allocation, total, maximum, unused, cursor, active
            )
            log_probs = F.log_softmax(logits, dim=-1)
            safe_logits = logits.masked_fill(~legal, 0.0)
            safe_log_probs = log_probs.masked_fill(~legal, 0.0)
            logp = logp + log_probs.gather(1, chosen).squeeze(-1)
            mean_logit = safe_logits.sum(dim=-1) / legal.sum(dim=-1)
            centered = centered + (safe_logits.gather(1, chosen).squeeze(-1) - mean_logit)
            entropy = entropy - (log_probs.exp() * safe_log_probs).sum(dim=-1)
            # 含 STOP 列的单热编码可同时处理空候选和已结束的行。
            increment = F.one_hot(chosen.squeeze(-1), num_classes=cand_h.shape[1] + 1)[:, :-1]
            allocation = allocation + increment
            cursor = torch.where(pick, chosen.squeeze(-1), cursor)

        return logp, centered, entropy

    @torch.no_grad()
    def beam_search(
        self,
        h_cls: torch.Tensor,
        cand_h: torch.Tensor,
        cand_mask: torch.Tensor,
        budget: int,
        min_each: int,
        max_each: int,
        allow_unused: bool,
        beam_width: int = 6,
    ) -> list[tuple[list[int], float]]:
        """沿单调路径搜索互异的完整分配并保留原始概率

        Args:
            h_cls: 单行全局表示，形状为 `[1, D]`。
            cand_h: 单行候选表示，形状为 `[1, M, D]`。
            cand_mask: 合法候选掩码，形状为 `[1, M]`。
            budget: 总可分配预算。
            min_each: 每个合法目标的分配下界。
            max_each: 每个合法目标的分配上界。
            allow_unused: 是否允许保留未使用的预算。
            beam_width: 保留的最大中间状态数与最多返回结果数。

        Returns:
            按原始联合对数概率降序排列的分配与分数。

        Raises:
            NoLegalActionError: 分配配置不合法。
            ValueError: 束宽非正或剩余预算超出追加步上限。
        """
        if beam_width < 1:
            raise ValueError("分配束宽必须大于零")
        allocation, total, maximum, unused = self._ballot(cand_mask, budget, min_each, max_each, allow_unused)
        initial = allocation[0].tolist()
        remaining = int((total - allocation.sum(dim=-1)).item())
        # 同一状态只有一条规范路径。已完成的路径直接保留原概率。
        beams = [(initial, 0, 0.0)]
        complete: list[tuple[list[int], float]] = []
        active = torch.ones_like(unused)
        for _ in range(remaining):
            size = len(beams)
            batch = total.new_tensor([alloc for alloc, _, _ in beams])
            cursor = total.new_tensor([index for _, index, _ in beams])
            logits, _ = self._step_logits(
                h_cls.expand(size, -1),
                cand_h.expand(size, -1, -1),
                cand_mask.expand(size, -1),
                batch,
                total.expand(size),
                maximum.expand(size),
                unused.expand(size),
                cursor,
                active.expand(size),
            )
            following = []
            for (alloc, _, score), row in zip(beams, F.log_softmax(logits, dim=-1).tolist(), strict=True):
                if allow_unused:
                    complete.append((alloc, score + row[-1]))
                for idx, log_prob in enumerate(row[:-1]):
                    if math.isfinite(log_prob):
                        updated = alloc.copy()
                        updated[idx] += 1
                        following.append((updated, idx, score + log_prob))
            if not following:
                break
            following.sort(key=lambda item: item[2], reverse=True)
            beams = following[:beam_width]
        else:
            complete.extend((alloc, score) for alloc, _, score in beams)
        complete.sort(key=lambda item: item[1], reverse=True)
        return complete[:beam_width]


@dataclass
class PublicForwardOutput:
    """公开主干和多任务头的 feat3 输出

    Attributes:
        h_cls: 批量全局表示 `[B, D]`。
        ent_h: 实体表示 `[B, MAX_ENTITIES, D]`，无效槽位补零。
        cand_h: 候选表示 `[B, MAX_CANDIDATES, D]`，无效槽位补零。
        option_logits: 单选 logits `[B, MAX_CANDIDATES]`，非法槽位为负无穷。
        public_value_logit: 公开终局胜率的未归一化 logit `[B]`。
        public_value: 映射至 `[-1, 1]` 的有符号公开价值 `[B]`。
        aux_tempo: 下回合 Hold 净分差及己方、对手致死威胁 logits `[B, 3]`。
        belief_logits: 对手手牌牌名存在性的 logits `[B, OPP_BELIEF_SLOTS]`。
        aux_search_value: 启用独立搜索值辅助头时的有符号估值 `[B]`。
        aux_search_value_logit: 启用辅助头时供 BCE 使用的原始搜索值 logit `[B]`。
    """

    h_cls: torch.Tensor
    ent_h: torch.Tensor
    cand_h: torch.Tensor
    option_logits: torch.Tensor
    public_value_logit: torch.Tensor
    public_value: torch.Tensor
    aux_tempo: torch.Tensor
    belief_logits: torch.Tensor
    aux_search_value: torch.Tensor | None = None
    aux_search_value_logit: torch.Tensor | None = None


def _gather_entities(
    ent_h: torch.Tensor, entity_mask: torch.Tensor, ptr: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = ptr.clamp(0, ent_h.shape[1] - 1)
    valid = (ptr >= 0) & (ptr < ent_h.shape[1]) & entity_mask.gather(1, indices)
    context = ent_h.gather(1, indices.unsqueeze(-1).expand(-1, -1, ent_h.shape[-1]))
    return context.masked_fill(~valid.unsqueeze(-1), 0.0), valid.unsqueeze(-1)


class TcgPolicyValueNet(nn.Module):
    """消费 feat3 公开观测的卡牌策略、价值与信念网络

    Attributes:
        config: 主干深度、维度和各头消融开关。
    """

    def __init__(self, config: ModelConfig, card_table: CardFeatureTable) -> None:
        """初始化公开主干、候选交互与各输出头

        Args:
            config: 网络维度、层数和消融开关。
            card_table: 与桥接卡牌索引对齐的静态语义和机制特征。
        """
        super().__init__()
        self.config = config
        d = config.d_model

        # 冻结卡文底座 + 结构化机制特征 + 可训练单卡残差
        self.register_buffer("frozen_card_emb", card_table.frozen_embeddings.clone(), persistent=False)
        self.register_buffer("card_struct_feat", card_table.struct_features.clone(), persistent=False)
        self.card_emb_proj = nn.Linear(card_table.emb_dim, config.card_proj_dim, bias=False)
        self.card_delta = nn.Embedding(card_table.vocab_size, config.card_delta_dim)
        nn.init.zeros_(self.card_delta.weight)
        card_fused_dim = config.card_proj_dim + int(card_table.struct_features.shape[1]) + config.card_delta_dim

        cls_input_dim = GLOBAL_DIM
        if config.concat_choice_meta_to_cls:
            cls_input_dim += CHOICE_META_DIM + card_fused_dim
        self.cls_proj = nn.Sequential(nn.Linear(cls_input_dim, d), nn.SiLU(), nn.Linear(d, d), RMSNorm(d))
        self.entity_proj = nn.Sequential(nn.Linear(card_fused_dim + ENTITY_FEAT_DIM, d), RMSNorm(d))
        self.history_proj = nn.Sequential(nn.Linear(card_fused_dim + HISTORY_FEAT_DIM, d), RMSNorm(d))
        self.deck_proj = nn.Sequential(nn.Linear(card_fused_dim + DECK_TRACKER_FEAT_DIM, d), RMSNorm(d))

        self.segment_embed = nn.Embedding(4, d)
        self.history_pos_embed = nn.Embedding(MAX_HISTORY, d)
        self.action_kind_embed = nn.Embedding(NUM_ACTION_KINDS, d)
        if config.embed_init_std is not None:
            for embedding in (self.segment_embed, self.history_pos_embed, self.action_kind_embed):
                nn.init.normal_(embedding.weight, std=config.embed_init_std)

        self.blocks = nn.ModuleList(
            [
                GraphBiasedTransformerBlock(d, config.nhead, config.d_ff, dropout=config.dropout)
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = RMSNorm(d)

        self.cand_card_proj = nn.Linear(card_fused_dim, d)
        self.cand_num_proj = nn.Linear(CAND_FEAT_DIM, d)
        self.cand_src_proj = nn.Linear(d, d)
        self.cand_dst_proj = nn.Linear(d, d)
        self.prompt_proj = nn.Linear(card_fused_dim + d + CHOICE_META_DIM, d)
        self.norm_cand_card = RMSNorm(d)
        self.norm_cand_kind = RMSNorm(d)
        self.norm_cand_num = RMSNorm(d)
        self.norm_cand_src = RMSNorm(d)
        self.norm_cand_dst = RMSNorm(d)
        self.norm_cand_prompt = RMSNorm(d)
        self.cand_fuse_norm = RMSNorm(d)
        self.cand_blocks = nn.ModuleList(
            [
                CandidateInteractionBlock(d, config.nhead, config.d_ff, dropout=config.dropout)
                for _ in range(config.cand_layers)
            ]
        )
        self.cand_final_norm = RMSNorm(d)

        # 四形态动作头
        self.option_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.pointer_head = AutoregressivePointerHead(d, embed_init_std=config.embed_init_std)
        self.allocate_head = AllocateHead(d)

        # 公开价值头、节奏辅助头与对手手牌信念头
        self.global_skip_proj = nn.Linear(GLOBAL_DIM, d)
        value_input = d * (3 if config.value_use_cand_summary else 2)
        self.public_value_head = nn.Sequential(nn.Linear(value_input, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.aux_tempo_head = nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, AUX_TEMPO_DIM))
        self.aux_search_value_head = (
            nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
            if config.use_aux_search_value_head
            else None
        )
        self.belief_head = nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self._packed_fn = self._forward_packed

    def embed_cards(self, card_ids: torch.Tensor) -> torch.Tensor:
        """拼接冻结卡文投影、机制特征与可训练单卡残差

        Args:
            card_ids: 含保留槽位的卡表索引张量。
        Returns:
            在输入维度后新增联合嵌入维度的张量。
        """
        safe_ids = card_ids.clamp(0, self.frozen_card_emb.shape[0] - 1)
        frozen = self.card_emb_proj(self.frozen_card_emb[safe_ids])
        struct = self.card_struct_feat[safe_ids].to(dtype=frozen.dtype)
        delta = self.card_delta(safe_ids).to(dtype=frozen.dtype)
        return torch.cat([frozen, struct, delta], dim=-1)

    def enable_compile(self, mode: str = "default") -> None:
        """编译分桶内的张量前向函数并保留原模型权重键名

        Args:
            mode: 传给 `torch.compile` 的编译模式。
        """
        self._packed_fn = _compile_forward(self._forward_packed, mode)

    @staticmethod
    def _bucket_sizes(obs: PublicObsBatch) -> tuple[int, int]:
        ptr_high = torch.maximum(obs.cand_src_ptr, obs.cand_dst_ptr)
        ptr_high = torch.maximum(ptr_high, obs.prompt_source_ptr.unsqueeze(-1))
        ent_mid = obs.entity_mask[:, 32:].any() | (ptr_high >= 32).any()
        ent_large = obs.entity_mask[:, 64:].any() | (ptr_high >= 64).any()
        cand_mid = obs.cand_mask[:, 16:].any()
        cand_large = obs.cand_mask[:, 32:].any()
        levels = torch.stack((ent_mid.long() + ent_large.long(), cand_mid.long() + cand_large.long()))
        ent_level, cand_level = levels.tolist()
        return (32, 64, MAX_ENTITIES)[ent_level], (16, 32, MAX_CANDIDATES)[cand_level]

    def forward(self, obs: PublicObsBatch, *, force_full: bool = False) -> PublicForwardOutput:
        """执行公开主干、候选博弈层与多任务输出头前向传播

        Args:
            obs: 严格脱敏后的公开批量观测 `PublicObsBatch`。
            force_full: 保留固定全长实体与候选维，用于数值核对和性能对照。

        Returns:
            补齐实体和候选槽位的公开主干表征及各头输出。
        """
        # 随机失活训练保留原全长形状，维持相同种子下的随机数消耗。
        if force_full or (self.training and self.config.dropout > 0.0):
            ent_len, cand_len = MAX_ENTITIES, MAX_CANDIDATES
        else:
            ent_len, cand_len = self._bucket_sizes(obs)
        h_cls, ent_h, cand_h, logits, value_logit, tempo, belief, search_logit = self._packed_fn(
            obs.global_feat,
            obs.choice_meta_feat,
            obs.prompt_source_card_id,
            obs.prompt_source_ptr,
            obs.entity_card_id[:, :ent_len],
            obs.entity_num_feat[:, :ent_len],
            obs.entity_mask[:, :ent_len],
            obs.rel_edge_type[:, :ent_len, :ent_len],
            obs.history_card_id,
            obs.history_action_kind,
            obs.history_feat,
            obs.history_mask,
            obs.deck_tracker_card_id,
            obs.deck_tracker_feat,
            obs.deck_tracker_mask,
            obs.cand_card_id[:, :cand_len],
            obs.cand_action_kind[:, :cand_len],
            obs.cand_feat[:, :cand_len],
            obs.cand_src_ptr[:, :cand_len],
            obs.cand_dst_ptr[:, :cand_len],
            obs.cand_mask[:, :cand_len],
        )
        ent_padding = MAX_ENTITIES - ent_len
        cand_padding = MAX_CANDIDATES - cand_len
        return PublicForwardOutput(
            h_cls=h_cls,
            ent_h=F.pad(ent_h, (0, 0, 0, ent_padding)) if ent_padding else ent_h,
            cand_h=F.pad(cand_h, (0, 0, 0, cand_padding)) if cand_padding else cand_h,
            option_logits=F.pad(logits, (0, cand_padding), value=float("-inf")) if cand_padding else logits,
            public_value_logit=value_logit,
            public_value=2.0 * value_logit.float().sigmoid() - 1.0,
            aux_tempo=tempo,
            belief_logits=belief,
            aux_search_value=2.0 * search_logit.float().sigmoid() - 1.0 if search_logit is not None else None,
            aux_search_value_logit=search_logit,
        )

    def _forward_packed(
        self,
        global_feat: torch.Tensor,
        choice_meta_feat: torch.Tensor,
        prompt_source_card_id: torch.Tensor,
        prompt_source_ptr: torch.Tensor,
        entity_card_id: torch.Tensor,
        entity_num_feat: torch.Tensor,
        entity_mask: torch.Tensor,
        rel_edge_type: torch.Tensor,
        history_card_id: torch.Tensor,
        history_action_kind: torch.Tensor,
        history_feat: torch.Tensor,
        history_mask: torch.Tensor,
        deck_tracker_card_id: torch.Tensor,
        deck_tracker_feat: torch.Tensor,
        deck_tracker_mask: torch.Tensor,
        cand_card_id: torch.Tensor,
        cand_action_kind: torch.Tensor,
        cand_feat: torch.Tensor,
        cand_src_ptr: torch.Tensor,
        cand_dst_ptr: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
    ]:
        bsz, ent_len = entity_card_id.shape

        prompt_card_emb = self.embed_cards(prompt_source_card_id)
        cls_input = global_feat
        if self.config.concat_choice_meta_to_cls:
            cls_input = torch.cat((global_feat, choice_meta_feat, prompt_card_emb), dim=-1)
        cls_tok = self.cls_proj(cls_input).unsqueeze(1) + self.segment_embed.weight[0]
        ent_tok = (
            self.entity_proj(torch.cat([self.embed_cards(entity_card_id), entity_num_feat], dim=-1))
            + self.segment_embed.weight[1]
        )
        hist_tok = (
            self.history_proj(torch.cat([self.embed_cards(history_card_id), history_feat], dim=-1))
            + self.action_kind_embed(history_action_kind)
            + self.history_pos_embed.weight[: history_card_id.shape[1]]
            + self.segment_embed.weight[2]
        )
        deck_tok = (
            self.deck_proj(torch.cat([self.embed_cards(deck_tracker_card_id), deck_tracker_feat], dim=-1))
            + self.segment_embed.weight[3]
        )

        seq = torch.cat([cls_tok, ent_tok, hist_tok, deck_tok], dim=1)
        cls_mask = torch.ones((bsz, 1), dtype=torch.bool, device=global_feat.device)
        seq_mask = torch.cat([cls_mask, entity_mask, history_mask, deck_tracker_mask], dim=1)
        invalid_seq_key = ~seq_mask
        invalid_key = invalid_seq_key[:, None, None, :]

        for block in self.blocks:
            seq = block(seq, invalid_key, rel_edge_type, ent_len)
        seq = self.final_norm(seq)

        h_cls = seq[:, 0, :]
        ent_h = seq[:, 1 : 1 + ent_len, :].masked_fill(~entity_mask.unsqueeze(-1), 0.0)
        opp_deck_h = seq[:, -OPP_BELIEF_SLOTS:, :]

        src_ctx, src_valid = _gather_entities(ent_h, entity_mask, cand_src_ptr)
        dst_ctx, dst_valid = _gather_entities(ent_h, entity_mask, cand_dst_ptr)
        prompt_src_ctx, _ = _gather_entities(ent_h, entity_mask, prompt_source_ptr.unsqueeze(1))
        prompt_ctx = self.prompt_proj(torch.cat((prompt_card_emb, prompt_src_ctx.squeeze(1), choice_meta_feat), dim=-1))
        cand_h = self.cand_fuse_norm(
            self.norm_cand_card(self.cand_card_proj(self.embed_cards(cand_card_id)))
            + self.norm_cand_kind(self.action_kind_embed(cand_action_kind))
            + self.norm_cand_num(self.cand_num_proj(cand_feat))
            + self.norm_cand_src(self.cand_src_proj(src_ctx)) * src_valid
            + self.norm_cand_dst(self.cand_dst_proj(dst_ctx)) * dst_valid
            + self.norm_cand_prompt(prompt_ctx).unsqueeze(1)
        )
        safe_cand_mask, _ = _mask_with_first_fallback(cand_mask)
        invalid_cand_key = ~safe_cand_mask
        for cblock in self.cand_blocks:
            cand_h = cblock(cand_h, cand_mask, seq, invalid_seq_key, invalid_cand_key)
        cand_h = self.cand_final_norm(cand_h).masked_fill(~cand_mask.unsqueeze(-1), 0.0)
        raw_opt_logits = self.option_head(cand_h).squeeze(-1)
        cap = self.config.option_logit_cap
        if cap is not None:
            raw_opt_logits = cap * torch.tanh(raw_opt_logits / cap)
        option_logits = raw_opt_logits.masked_fill(~cand_mask, float("-inf"))

        value_base = torch.cat((h_cls, self.global_skip_proj(global_feat)), dim=-1)
        value_input = value_base
        if self.config.value_use_cand_summary:
            cand_summary = cand_h.sum(dim=1) / cand_mask.sum(dim=1, keepdim=True).clamp_min(1)
            value_input = torch.cat((value_base, cand_summary), dim=-1)
        public_value_logit = self.public_value_head(value_input).squeeze(-1)
        aux_tempo = self.aux_tempo_head(value_base)
        aux_search_logit = (
            self.aux_search_value_head(value_base).squeeze(-1) if self.aux_search_value_head is not None else None
        )

        cls_for_belief = h_cls.unsqueeze(1).expand(-1, OPP_BELIEF_SLOTS, -1)
        belief_logits = self.belief_head(torch.cat([opp_deck_h, cls_for_belief], dim=-1)).squeeze(-1)

        return h_cls, ent_h, cand_h, option_logits, public_value_logit, aux_tempo, belief_logits, aux_search_logit

    def parameter_count(self) -> int:
        """返回网络中可训练标量参数的总数"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


TcgPolicyValueNetV3 = TcgPolicyValueNet
