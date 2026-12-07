"""V2 图偏置 Pre-LN Transformer 与全形态动作头网络（严禁接触任何特权真值）"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from tcg_ai.contracts import (
    CAND_FEAT_DIM,
    DECK_TRACKER_FEAT_DIM,
    ENTITY_FEAT_DIM,
    GLOBAL_DIM,
    HISTORY_FEAT_DIM,
    MAX_ENTITIES,
    NUM_REL_EDGE_TYPES,
    OPP_BELIEF_SLOTS,
    ModelConfig,
    PublicObsBatch,
)
from tcg_ai.embeddings import CardFeatureTable

PrefixMaskFn = Callable[[list[int]], tuple[torch.Tensor, bool] | torch.Tensor]


class NoLegalActionError(ValueError):
    """动作选票没有满足规则的选择"""


class RMSNorm(nn.Module):
    """均方根层归一化（Pre-LN 稳定自博弈训练）"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """对末维做 RMS 归一化并缩放"""
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class SwiGLU(nn.Module):
    """SwiGLU 门控前馈子层"""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """执行门控线性变换与下投影"""
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class GraphBiasedTransformerBlock(nn.Module):
    """支持实体区块离散关系偏置矩阵的 Pre-LN Transformer 编码层"""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.0) -> None:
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
        seq_mask: torch.Tensor,
        rel_edge_type: torch.Tensor,
    ) -> torch.Tensor:
        """计算带实体关系偏置的多头自注意力与 SwiGLU 前馈

        Args:
            x: 序列隐状态 `[B, L, D]`，其中 `1..1+MAX_ENTITIES` 为实体区块。
            seq_mask: 有效 token 布尔掩码 `[B, L]`。
            rel_edge_type: 实体离散关系矩阵 `[B, MAX_ENTITIES, MAX_ENTITIES]`。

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

        attn_bias = torch.zeros((bsz, self.nhead, seq_len, seq_len), dtype=q.dtype, device=q.device)
        ent_end = 1 + MAX_ENTITIES
        rel_b = self.rel_bias(rel_edge_type).to(dtype=q.dtype).permute(0, 3, 1, 2)
        attn_bias[:, :, 1:ent_end, 1:ent_end] = rel_b

        invalid_key = (~seq_mask).unsqueeze(1).unsqueeze(2)
        attn_bias = attn_bias.masked_fill(invalid_key, float("-inf"))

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
    """候选 -> 公开序列交叉注意力 + 候选之间横向自注意力博弈层"""

    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.0) -> None:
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
        seq_mask: torch.Tensor,
    ) -> torch.Tensor:
        """执行候选与场面交叉交互及候选间横向对比"""
        q = self.norm_q(cand_h)
        kv = self.norm_kv(seq_h)
        cross_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=~seq_mask, need_weights=False)
        cand_h = cand_h + cross_out

        s = self.norm_self(cand_h)
        # 避免整行全 mask 时触发 NaN（例如终局空槽）
        safe_mask = cand_mask.clone()
        empty_rows = ~safe_mask.any(dim=-1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        self_out, _ = self.self_attn(s, s, s, key_padding_mask=~safe_mask, need_weights=False)
        cand_h = cand_h + self_out * cand_mask.unsqueeze(-1).to(cand_h.dtype)
        cand_h = cand_h + self.ffn(self.norm_ffn(cand_h))
        return cand_h


class AutoregressivePointerHead(nn.Module):
    """覆盖 `Set`（支持 `_group_mask` 前缀硬掩码与 Beam Search）与 `Ordered` 的指针动作头"""

    def __init__(self, d_model: int, max_steps: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.stop_embed = nn.Parameter(torch.zeros(d_model))
        self.ordered_embed = nn.Embedding(2, d_model)
        self.step_pos_embed = nn.Embedding(max_steps + 1, d_model)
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
        is_ordered: bool,
    ) -> torch.Tensor:
        """计算单步指针在 `[M 个候选 + 1 个 STOP 槽]` 上的合法 logits

        Args:
            state: 当前指针隐状态 `[B, D]`。
            cand_keys: 投影后的候选键 `[B, M, D]`。
            valid_cand_mask: 当前步允许选中的候选掩码 `[B, M]`。
            can_stop: 当前步是否允许结束选择 `[B]`。
            step_idx: 当前自回归步号。
            is_ordered: `True` 表示 `Ordered` 选票，`False` 表示 `Set` 选票。

        Returns:
            掩码后的 logits `[B, M + 1]`，末列为 `STOP`。
        """
        bsz = state.shape[0]
        pos_id = min(step_idx, self.step_pos_embed.num_embeddings - 1)
        cond = self.ordered_embed.weight[int(is_ordered)] + self.step_pos_embed.weight[pos_id]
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
        is_ordered: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """批量重放已记录合法掩码的自回归动作

        Args:
            h_cls: 全局表示 `[B, D]`。
            cand_h: 候选表示 `[B, M, D]`。
            selected: 选中索引 `[B, K]`，尾部以 `-1` 填充。
            step_valid_masks: 每步候选掩码 `[B, K+1, M]`。
            step_can_stop: 每步原生结束掩码 `[B, K+1]`。
            is_ordered: 是否保留选中顺序。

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


class AllocateHead(nn.Module):
    """面向 `ChoiceSchema::Allocate`（战斗分伤与资源分配）的顺序硬约束分配头"""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.alloc_feat_proj = nn.Linear(4, d_model)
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
        """生成合法分配方案或计算给定分配方案的精确对数概率（确保 0% 越界）

        Args:
            h_cls: 单样本全局表征 `[1, D]`。
            cand_h: 单样本候选表征 `[1, M, D]`。
            cand_mask: 合法分配目标掩码 `[1, M]`。
            budget: 总可分配预算。
            min_each: 每个合法目标的最小分配量。
            max_each: 每个合法目标的最大分配量。
            allow_unused: 是否允许未用完预算提前结束。
            target_allocations: 若提供则计算该分配方案的对数概率；否则按当前策略采样。
            greedy: 无指定分配方案时是否逐单位选取最大概率目标。

        Returns:
            `(allocations_per_cand, total_log_prob)` 二元组。

        Raises:
            NoLegalActionError: 目标上下界或预算使选票没有合法分配。
        """
        device = h_cls.device
        num_cands = cand_h.shape[1]
        valid_indices = torch.nonzero(cand_mask[0], as_tuple=False).flatten().tolist()
        if (
            not 0 <= min_each <= max_each
            or len(valid_indices) * min_each > budget
            or (not allow_unused and len(valid_indices) * max_each < budget)
        ):
            raise NoLegalActionError("分配选票的目标上下界与预算不相容")
        alloc = [0] * num_cands
        remaining = budget

        # 先强制满足 min_each 硬下界
        if min_each > 0:
            for idx in valid_indices:
                alloc[idx] = min_each
                remaining -= min_each

        total_logp = torch.zeros((), dtype=torch.float32, device=device)
        if remaining <= 0 or not valid_indices:
            return alloc, total_logp

        norm_budget = float(max(budget, 1))
        norm_max = float(max(max_each, 1))

        # 若为求值模式，将目标增量拆成按索引递增的单位步序列
        eval_steps: list[int] | None = None
        if target_allocations is not None:
            eval_steps = []
            for idx in valid_indices:
                extra = max(0, target_allocations[idx] - alloc[idx])
                eval_steps.extend([idx] * extra)
            if allow_unused and sum(target_allocations) < budget:
                eval_steps.append(num_cands)  # STOP

        step_ptr = 0
        while remaining > 0:
            step_mask = torch.zeros((num_cands,), dtype=torch.bool, device=device)
            for idx in valid_indices:
                if alloc[idx] < max_each:
                    step_mask[idx] = True
            if not step_mask.any():
                break

            alloc_feats = torch.zeros((1, num_cands, 4), dtype=cand_h.dtype, device=device)
            for idx in valid_indices:
                alloc_feats[0, idx, 0] = alloc[idx] / norm_max
                alloc_feats[0, idx, 1] = (max_each - alloc[idx]) / norm_max
                alloc_feats[0, idx, 2] = remaining / norm_budget
                alloc_feats[0, idx, 3] = 1.0 if allow_unused else 0.0

            ctx = cand_h + self.alloc_feat_proj(alloc_feats)
            cls_exp = h_cls.unsqueeze(1).expand(-1, num_cands, -1)
            cand_logits = self.scorer(torch.cat([ctx, cls_exp], dim=-1)).squeeze(-1)[0]
            cand_logits = cand_logits.masked_fill(~step_mask, float("-inf"))

            stop_ctx = torch.cat(
                [
                    h_cls[0],
                    torch.tensor([remaining / norm_budget, float(allow_unused)], dtype=h_cls.dtype, device=device),
                ],
                dim=-1,
            )
            stop_logit = self.stop_scorer(stop_ctx)
            if not allow_unused:
                stop_logit = torch.full_like(stop_logit, float("-inf"))

            all_logits = torch.cat([cand_logits, stop_logit], dim=-1)
            log_probs = F.log_softmax(all_logits.float(), dim=-1)

            if eval_steps is not None:
                if step_ptr >= len(eval_steps):
                    break
                chosen = eval_steps[step_ptr]
                step_ptr += 1
            elif greedy:
                chosen = int(torch.argmax(log_probs).item())
            else:
                probs = log_probs.exp()
                chosen = int(torch.multinomial(probs, num_samples=1).item())

            total_logp = total_logp + log_probs[chosen]
            if chosen == num_cands:
                break
            alloc[chosen] += 1
            remaining -= 1

        return alloc, total_logp


@dataclass
class PublicForwardOutput:
    """公开网络前向输出结果（不包含任何特权分支）"""

    h_cls: torch.Tensor
    cand_h: torch.Tensor
    option_logits: torch.Tensor
    public_value: torch.Tensor
    aux_tempo: torch.Tensor
    belief_logits: torch.Tensor


class TcgPolicyValueNet(nn.Module):
    """V2 通用卡牌策略-价值-信念网络（仅消费脱敏公开观测 `PublicObsBatch`）"""

    def __init__(self, config: ModelConfig, card_table: CardFeatureTable) -> None:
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

        self.cls_proj = nn.Sequential(nn.Linear(GLOBAL_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.entity_proj = nn.Linear(card_fused_dim + ENTITY_FEAT_DIM, d)
        self.history_proj = nn.Linear(card_fused_dim + HISTORY_FEAT_DIM, d)
        self.deck_proj = nn.Linear(card_fused_dim + DECK_TRACKER_FEAT_DIM, d)
        self.cand_proj = nn.Linear(card_fused_dim + CAND_FEAT_DIM + d * 2, d)

        # 序列分段类型嵌入（CLS=0, Entity=1, History=2, DeckTracker=3）
        self.segment_embed = nn.Embedding(4, d)

        self.blocks = nn.ModuleList(
            [
                GraphBiasedTransformerBlock(d, config.nhead, config.d_ff, dropout=config.dropout)
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = RMSNorm(d)

        self.cand_blocks = nn.ModuleList(
            [
                CandidateInteractionBlock(d, config.nhead, config.d_ff, dropout=config.dropout)
                for _ in range(config.cand_layers)
            ]
        )

        # 四形态动作头
        self.option_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.pointer_head = AutoregressivePointerHead(d)
        self.allocate_head = AllocateHead(d)

        # 公开价值头、节奏辅助头与对手手牌信念头
        self.public_value_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.aux_tempo_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.belief_head = nn.Sequential(nn.Linear(d * 2, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))

    def embed_cards(self, card_ids: torch.Tensor) -> torch.Tensor:
        """按整型索引在 GPU 内部拼接冻结卡文投影、机制特征与可训练单卡残差"""
        safe_ids = card_ids.clamp(0, self.frozen_card_emb.shape[0] - 1)
        frozen = self.card_emb_proj(self.frozen_card_emb[safe_ids])
        struct = self.card_struct_feat[safe_ids].to(dtype=frozen.dtype)
        delta = self.card_delta(safe_ids).to(dtype=frozen.dtype)
        return torch.cat([frozen, struct, delta], dim=-1)

    def forward(self, obs: PublicObsBatch) -> PublicForwardOutput:
        """执行公开主干、候选博弈层与多任务输出头前向传播

        Args:
            obs: 严格脱敏后的公开批量观测 `PublicObsBatch`。

        Returns:
            包含 `h_cls`、`cand_h`、`option_logits`、`public_value`、`aux_tempo` 与 `belief_logits` 的结果对象。
        """
        bsz = obs.batch_size
        device = obs.global_feat.device

        cls_tok = self.cls_proj(obs.global_feat).unsqueeze(1) + self.segment_embed.weight[0]
        ent_tok = (
            self.entity_proj(torch.cat([self.embed_cards(obs.entity_card_id), obs.entity_num_feat], dim=-1))
            + self.segment_embed.weight[1]
        )
        hist_tok = (
            self.history_proj(torch.cat([self.embed_cards(obs.history_card_id), obs.history_feat], dim=-1))
            + self.segment_embed.weight[2]
        )
        deck_tok = (
            self.deck_proj(torch.cat([self.embed_cards(obs.deck_tracker_card_id), obs.deck_tracker_feat], dim=-1))
            + self.segment_embed.weight[3]
        )

        seq = torch.cat([cls_tok, ent_tok, hist_tok, deck_tok], dim=1)
        cls_mask = torch.ones((bsz, 1), dtype=torch.bool, device=device)
        seq_mask = torch.cat([cls_mask, obs.entity_mask, obs.history_mask, obs.deck_tracker_mask], dim=1)

        for block in self.blocks:
            seq = block(seq, seq_mask, obs.rel_edge_type)
        seq = self.final_norm(seq)

        h_cls = seq[:, 0, :]
        ent_end = 1 + MAX_ENTITIES
        ent_h = seq[:, 1:ent_end, :]
        opp_deck_h = seq[:, -OPP_BELIEF_SLOTS:, :]

        # 源/目标双指针 Gather 融合实体上下文
        src_valid = obs.cand_src_ptr >= 0
        dst_valid = obs.cand_dst_ptr >= 0
        src_idx = obs.cand_src_ptr.clamp(0, MAX_ENTITIES - 1).unsqueeze(-1).expand(-1, -1, ent_h.shape[-1])
        dst_idx = obs.cand_dst_ptr.clamp(0, MAX_ENTITIES - 1).unsqueeze(-1).expand(-1, -1, ent_h.shape[-1])
        src_ctx = torch.gather(ent_h, dim=1, index=src_idx) * src_valid.unsqueeze(-1).to(ent_h.dtype)
        dst_ctx = torch.gather(ent_h, dim=1, index=dst_idx) * dst_valid.unsqueeze(-1).to(ent_h.dtype)

        cand_in = torch.cat([self.embed_cards(obs.cand_card_id), obs.cand_feat, src_ctx, dst_ctx], dim=-1)
        cand_h = self.cand_proj(cand_in)
        for cblock in self.cand_blocks:
            cand_h = cblock(cand_h, obs.cand_mask, seq, seq_mask)

        raw_opt_logits = self.option_head(cand_h).squeeze(-1)
        safe_cand_mask = obs.cand_mask.clone()
        empty_cands = ~safe_cand_mask.any(dim=-1)
        if empty_cands.any():
            safe_cand_mask[empty_cands, 0] = True
        option_logits = raw_opt_logits.masked_fill(~safe_cand_mask, float("-inf"))

        public_value = torch.tanh(self.public_value_head(h_cls).squeeze(-1))
        aux_tempo = self.aux_tempo_head(h_cls).squeeze(-1)

        cls_for_belief = h_cls.unsqueeze(1).expand(-1, OPP_BELIEF_SLOTS, -1)
        belief_logits = self.belief_head(torch.cat([opp_deck_h, cls_for_belief], dim=-1)).squeeze(-1)

        return PublicForwardOutput(
            h_cls=h_cls,
            cand_h=cand_h,
            option_logits=option_logits,
            public_value=public_value,
            aux_tempo=aux_tempo,
            belief_logits=belief_logits,
        )

    def parameter_count(self) -> int:
        """统计网络可训练参数总数"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
