"""V4 Stage 2 并发向量化双人零和 V-trace、分块反传更新器与编译态热切快照缓存。"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional as F

from tcg_ai.contracts import CARD_ID_OFFSET
from tcg_ai.embeddings import CardFeatureTable
from tcg_ai.v4 import FEAT4_ABI_VERSION, FEAT4_COLUMNS, PrivilegedCritic, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.v4.actions import ActionBatch
from tcg_ai.v4.batch import WorldBatch
from tcg_ai.v4.decoder import vtrace_ratio
from tcg_ai.v4.training.distributed import sync_distributed_grads
from tcg_ai.v4.training.losses import _private_tokens, _public_loss
from tcg_ai.v4.training.reservoir import ValueSample
from tcg_ai.v4.training.shards import FRAME_TABLES, TOKEN_TABLES, FrameRecord


@dataclass(frozen=True)
class RolloutBatch:
    """单个 `[T, B]` 并发自博弈片段的全部公开/特权观测与行为轨迹

    Attributes:
        steps: 长度为 `T` 的列表，每步含 `B` 个 `FrameRecord`（与时间/槽位严格对齐）。
        privileged: 长度为 `T` 的列表，每步含 `B` 个原始 `[K, 4]` 特权卡表。
        behavior_logp: `[T, B]` 采集时的完整联合动作对数概率。
        rewards: `[T, B]` 行动席视角的即时终局奖励（`+1 / -1 / 0`）。
        done: `[T, B]` 本步之后该对局是否结束（或异常中止）。
        actors: `[T, B]` 每帧行动席（0 或 1）。
        policy_mask: `[T, B]` 是否由当前学习者控制（对手步为 False，保留零和状态转移）。
        valid_mask: `[T, B]` 有效转移掩码（若某槽异常中止则置 False，不进入任何损失）。
        next_records: 长度为 `B` 的后继引导状态 `FrameRecord`（供 `done[-1, b] == False` 的槽引导）。
        next_privileged: 长度为 `B` 的后继状态特权卡表。
        next_actors: `[B]` 后继状态行动席。
        next_valid: `[B]` 后继状态是否存活可引导（等价于 `~done[-1] & valid_mask[-1]`）。
    """

    steps: list[list[FrameRecord]]
    privileged: list[list[np.ndarray]]
    behavior_logp: np.ndarray
    rewards: np.ndarray
    done: np.ndarray
    actors: np.ndarray
    policy_mask: np.ndarray
    valid_mask: np.ndarray
    next_records: list[FrameRecord | None]
    next_privileged: list[np.ndarray | None]
    next_actors: np.ndarray
    next_valid: np.ndarray


def split_obs_to_frame_records(
    obs: dict[str, Any],
    paths: Sequence[np.ndarray],
    masks: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    is_forced: Sequence[bool] | None = None,
    persona_ids: Sequence[int] | None = None,
) -> list[FrameRecord]:
    """将多帧 `feat4` 观察及逐帧已选路径/掩码拆为独立的 `FrameRecord` 列表

    Args:
        obs: 包含 `N` 帧的 Rust `feat4` 打包观察字典。
        paths: 长度为 `N` 的路径符号数组列表，每项形状 `[S_i, 4]`。
        masks: 长度为 `N` 的 `(mask_symbols, mask_lengths)` 元组列表。
        is_forced: 可选的强制步标记列表。
        persona_ids: 可选的人格编号列表。

    Returns:
        长度为 `N` 的 `FrameRecord` 列表，各表内部偏移均已归一至帧内局部坐标。
    """
    frames = np.asarray(obs["frames"], dtype=np.uint64)
    n_frames = len(frames)
    if n_frames == 0:
        return []

    glob = np.asarray(obs["global"], dtype=np.int64)
    players = np.asarray(obs["global_player"], dtype=np.int64).reshape(n_frames, 2, -1)
    token_header = np.asarray(obs["token_header"], dtype=np.int64)
    entity_dyn = np.asarray(obs["entity_dyn"], dtype=np.int64)
    rel = np.asarray(obs["rel_bitmask_u16"], dtype=np.uint16)
    pages = np.asarray(obs["pages"], dtype=np.uint64)
    page_keys = np.asarray(obs["page_keys"], dtype=np.uint64)

    token_ends = (frames[:, 3] + frames[:, 4]).astype(np.int64)
    side_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in FRAME_TABLES:
        arr = np.asarray(obs[name], dtype=np.int64)
        col = arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64)
        starts = np.searchsorted(col, np.arange(n_frames, dtype=np.int64), side="left")
        ends = np.searchsorted(col, np.arange(n_frames, dtype=np.int64), side="right")
        side_bounds[name] = (starts, ends)
    for name in TOKEN_TABLES:
        arr = np.asarray(obs[name], dtype=np.int64)
        col = arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64)
        starts = np.searchsorted(col, frames[:, 3].astype(np.int64), side="left")
        ends = np.searchsorted(col, token_ends, side="left")
        side_bounds[name] = (starts, ends)

    records: list[FrameRecord] = []
    for i in range(n_frames):
        f_row = frames[i].copy()
        t_start = int(f_row[3])
        t_len = int(f_row[4])
        r_start = int(f_row[7])
        p_start = int(f_row[8])
        p_count = int(f_row[9])

        p_slice = pages[p_start : p_start + p_count].copy()
        if len(p_slice):
            k_start = int(p_slice[0, 1])
            k_end = int(p_slice[-1, 1] + p_slice[-1, 2])
            p_slice[:, 0] = 0
            p_slice[:, 1] -= k_start
            pk_slice = page_keys[k_start:k_end].copy()
        else:
            pk_slice = np.empty((0, 4), dtype=np.uint64)

        f_row[3] = 0
        f_row[7] = 0
        f_row[8] = 0

        side: dict[str, np.ndarray] = {}
        for name in FRAME_TABLES:
            a, b = side_bounds[name]
            sub = np.asarray(obs[name], dtype=np.int64)[a[i] : b[i]].copy()
            if len(sub):
                sub[:, 0] = 0
            side[name] = sub
        for name in TOKEN_TABLES:
            a, b = side_bounds[name]
            sub = np.asarray(obs[name], dtype=np.int64)[a[i] : b[i]].copy()
            if len(sub):
                sub[:, 0] -= t_start
            side[name] = sub

        m_syms, m_lens = masks[i]
        records.append(
            FrameRecord(
                frame=f_row,
                global_row=glob[i].copy(),
                global_player=players[i].copy(),
                token_header=token_header[t_start : t_start + t_len].copy(),
                entity_dyn=entity_dyn[t_start : t_start + t_len].copy(),
                rel_bitmask_u16=rel[r_start : r_start + t_len * t_len].copy(),
                pages=p_slice,
                page_keys=pk_slice,
                side_tables=side,
                path_symbols=np.asarray(paths[i], dtype=np.uint64).reshape(-1, 4).copy(),
                mask_symbols=np.asarray(m_syms, dtype=np.uint64).reshape(-1, 4).copy(),
                mask_lengths=np.asarray(m_lens, dtype=np.uint64).copy(),
                actor=int(f_row[0]),
                is_forced=bool(is_forced[i]) if is_forced is not None else False,
                persona_id=int(persona_ids[i]) if persona_ids is not None else 0,
            )
        )
    return records


def _concat_rows(arrays: list[np.ndarray], cols: int, dtype: np.dtype) -> np.ndarray:
    non_empty = [arr for arr in arrays if len(arr)]
    if not non_empty:
        return np.empty((0, cols), dtype=dtype)
    return np.concatenate(non_empty, axis=0)


def merge_frame_records_to_obs(records: Sequence[FrameRecord]) -> dict[str, Any]:
    """将若干 `FrameRecord` 直接拼接为标准 `feat4` 观察字典（零磁盘开销）"""
    n_frames = len(records)
    if n_frames == 0:
        raise ValueError("expected at least one FrameRecord")

    frames = np.stack([r.frame for r in records], axis=0).astype(np.uint64, copy=True)
    tok_lens = frames[:, 4].astype(np.uint64)
    rel_lens = tok_lens * tok_lens
    page_counts = frames[:, 9].astype(np.int64)

    tok_starts = np.cumsum(tok_lens, dtype=np.uint64) - tok_lens
    rel_starts = np.cumsum(rel_lens, dtype=np.uint64) - rel_lens
    page_starts = np.cumsum(page_counts.astype(np.uint64), dtype=np.uint64) - page_counts.astype(np.uint64)

    frames[:, 3] = tok_starts
    frames[:, 7] = rel_starts
    frames[:, 8] = page_starts

    pages = _concat_rows([r.pages for r in records], 4, np.dtype(np.uint64))
    if len(pages):
        pages = pages.copy()
        pages[:, 0] = np.repeat(np.arange(n_frames, dtype=np.uint64), page_counts)
        p_key_lens = pages[:, 2].astype(np.uint64)
        pages[:, 1] = np.cumsum(p_key_lens) - p_key_lens
    page_keys = _concat_rows([r.page_keys for r in records], 4, np.dtype(np.uint64))
    buckets, counts = np.unique(frames[:, 6], return_counts=True)

    obs: dict[str, Any] = {
        "abi": FEAT4_ABI_VERSION,
        "frames": frames,
        "bucket_counts": np.column_stack((buckets, counts)).astype(np.uint64),
        "global": np.stack([r.global_row for r in records], axis=0).astype(np.int64, copy=False),
        "global_player": np.concatenate([r.global_player for r in records], axis=0).astype(np.int64, copy=False),
        "token_header": _concat_rows([r.token_header for r in records], 5, np.dtype(np.int64)),
        "entity_dyn": _concat_rows([r.entity_dyn for r in records], 40, np.dtype(np.int64)),
        "rel_bitmask_u16": np.concatenate([r.rel_bitmask_u16 for r in records], axis=0).astype(np.uint16, copy=False),
        "pages": pages,
        "page_keys": page_keys,
    }
    for name in FRAME_TABLES:
        cols = len(FEAT4_COLUMNS[name])
        lens = np.asarray([len(r.side_tables[name]) for r in records], dtype=np.int64)
        arr = _concat_rows([r.side_tables[name] for r in records], cols, np.dtype(np.int64))
        if len(arr):
            arr = arr.copy()
            arr[:, 0] = np.repeat(np.arange(n_frames, dtype=np.int64), lens)
        obs[name] = arr
    for name in TOKEN_TABLES:
        cols = len(FEAT4_COLUMNS[name])
        lens = np.asarray([len(r.side_tables[name]) for r in records], dtype=np.int64)
        arr = _concat_rows([r.side_tables[name] for r in records], cols, np.dtype(np.int64))
        if len(arr):
            arr = arr.copy()
            arr[:, 0] += np.repeat(tok_starts.astype(np.int64), lens)
        obs[name] = arr
    return obs


def pack_records_world_and_actions(
    records: Sequence[FrameRecord],
    *,
    device: torch.device | str,
    config: V4ModelConfig,
) -> tuple[WorldBatch, ActionBatch]:
    """将 `FrameRecord` 列表打包为可直接送入 V4 Encoder/Decoder 的 `(WorldBatch, ActionBatch)`"""
    obs = merge_frame_records_to_obs(records)
    world = adapt_batch(obs, device=device, config=config)
    n_frames = len(records)
    path_lens = np.asarray([len(r.path_symbols) for r in records], dtype=np.uint64)
    path_offs = np.zeros(n_frames + 1, dtype=np.uint64)
    np.cumsum(path_lens, out=path_offs[1:])
    sequences = {
        "symbols": _concat_rows([r.path_symbols for r in records], 4, np.dtype(np.uint64)),
        "offsets": path_offs,
    }
    mask_lens = np.concatenate([r.mask_lengths for r in records], axis=0).astype(np.uint64, copy=False)
    mask_offs = np.zeros(len(mask_lens) + 1, dtype=np.uint64)
    np.cumsum(mask_lens, out=mask_offs[1:])
    masks = {
        "symbols": _concat_rows([r.mask_symbols for r in records], 4, np.dtype(np.uint64)),
        "offsets": mask_offs,
    }
    actions = ActionBatch.pack(world, sequences, np.arange(n_frames + 1, dtype=np.uint64), masks)
    return world, actions


def pack_privileged_batch(
    priv_list: Sequence[np.ndarray],
    device: torch.device | str,
) -> tuple[Tensor, Tensor, Tensor]:
    """将 `N` 帧特权原始 `[K_i, 4]` 数组对齐为 `(private_ids, private_valid, private_roles)`"""
    n = len(priv_list)
    max_len = max((len(arr) for arr in priv_list), default=0)
    data = np.zeros((n, max_len, 4), dtype=np.int64)
    for i, arr in enumerate(priv_list):
        if len(arr):
            data[i, : len(arr)] = arr
            data[i, : len(arr), 0] += CARD_ID_OFFSET
    cards = torch.as_tensor(data, device=device)
    return cards[..., 0], cards[..., 0] >= CARD_ID_OFFSET, cards[..., 1:]


@torch.no_grad()
def decision_vtrace_batch(
    log_pi: Tensor,
    behavior_logp: Tensor,
    rewards: Tensor,
    values: Tensor,
    done: Tensor,
    actors: Tensor,
    *,
    bootstrap: Tensor,
    bootstrap_actors: Tensor,
    gamma: float = 1.0,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """沿 `[T, B]` 并发决策时间轴回算双人零和 V-trace 目标价值与优势

    Args:
        log_pi: `[T, B]` 完整动作的目标联合对数概率（对手步已设为与 `behavior_logp` 相等）。
        behavior_logp: `[T, B]` 采集时的完整动作联合对数概率。
        rewards: `[T, B]` 每帧行动席视角的即时奖励。
        values: `[T, B]` 当前特权 Critic 基线估计。
        done: `[T, B]` 本步后对局是否终局或中止。
        actors: `[T, B]` 每帧行动席（0 或 1），换席时翻转后续价值符号。
        bootstrap: `[B]` 截断边界后继状态的价值（`next_actors` 视角）。
        bootstrap_actors: `[B]` 后继状态的行动席。
        gamma: 折扣系数。
        rho_bar: 价值误差与策略优势的重要度截断上界。
        c_bar: 递推跟踪的重要度截断上界。

    Returns:
        `(vs, advantages)`，形状均为 `[T, B]`，与梯度图分离。
    """
    if log_pi.ndim != 2 or not 0.0 <= gamma <= 1.0:
        raise ValueError("expected [T, B] tensors and gamma in [0, 1]")
    t_len, batch = log_pi.shape
    flat_lp = log_pi.float().reshape(-1)
    flat_beh = behavior_logp.float().reshape(-1)
    rho = vtrace_ratio(flat_lp, flat_beh, rho_bar).view(t_len, batch)
    c = rho if rho_bar == c_bar else vtrace_ratio(flat_lp, flat_beh, c_bar).view(t_len, batch)

    values_f = values.float()
    rewards_f = rewards.float()
    boot_f = bootstrap.float()
    done_b = done.bool()

    discount = (~done_b).float() * gamma
    if t_len > 1:
        discount[:-1] *= torch.where(actors[1:] == actors[:-1], 1.0, -1.0)
    discount[-1] *= torch.where(bootstrap_actors == actors[-1], 1.0, -1.0)

    v_next = torch.cat((values_f[1:], boot_f.unsqueeze(0)), dim=0)
    delta = rho * (rewards_f + discount * v_next - values_f)

    correction = torch.zeros_like(values_f)
    acc = torch.zeros(batch, dtype=torch.float32, device=values_f.device)
    for t in reversed(range(t_len)):
        acc = delta[t] + discount[t] * c[t] * acc
        correction[t] = acc

    vs = values_f + correction
    next_vs = torch.cat((vs[1:], boot_f.unsqueeze(0)), dim=0)
    advantages = rho * (rewards_f + discount * next_vs - values_f)
    return vs, advantages


class CompiledSnapshotCache:
    """编译态单实例原地热切权重缓存（CPU LRU + 单份 GPU 推理执行器）

    在多快照 PFSP 联赛中彻底消除按快照重复 `torch.compile` 与多模型显存碎片。
    """

    def __init__(
        self,
        config: V4ModelConfig,
        card_table: CardFeatureTable,
        device: torch.device,
        *,
        compile_net: bool = False,
        cpu_cache_size: int = 64,
    ) -> None:
        self.device = device
        self.cpu_cache_size = max(1, cpu_cache_size)
        self._cpu_states: OrderedDict[str, dict[str, Tensor]] = OrderedDict()
        self._loaded_id: str | None = None
        self.runner = V4Model(config, card_table).to(device).requires_grad_(False).eval()
        if compile_net:
            self.runner.enable_compile()

    @torch.no_grad()
    def get_runner(self, snapshot_id: str, checkpoint_path: str | Path) -> V4Model:
        """原地热切指定快照权重到 GPU 执行器并返回该只读推理模型"""
        if self._loaded_id == snapshot_id:
            return self.runner
        state = self._cpu_states.get(snapshot_id)
        if state is None:
            raw = load_file(str(checkpoint_path), device="cpu")
            # safetensors 去重了共享动词权重，恢复时需同时对齐解码器共享引用。
            state = dict(raw)
            self._cpu_states[snapshot_id] = state
            while len(self._cpu_states) > self.cpu_cache_size:
                self._cpu_states.popitem(last=False)
        else:
            self._cpu_states.move_to_end(snapshot_id)
        params = dict(
            torch.nn.ModuleDict({"encoder": self.runner.encoder, "decoder": self.runner.decoder}).named_parameters()
        )
        if set(state) != set(params):
            raise ValueError(f"snapshot {snapshot_id!r} parameter keys mismatch")
        for key, param in params.items():
            param.copy_(state[key], non_blocking=False)
        self._loaded_id = snapshot_id
        return self.runner


def run_chunked_rnad_update(
    model: V4Model,
    reg_net: V4Model,
    critic: PrivilegedCritic,
    optimizer: torch.optim.Optimizer,
    rollout: RolloutBatch,
    *,
    device: torch.device,
    chunk_steps: int = 4,
    use_bf16: bool = False,
    policy_mode: str = "vtrace_pg",
    eta: float = 0.2,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    gamma: float = 1.0,
    neurd_clip: float = 2.0,
    neurd_p_min: float = 0.05,
    z_weight: float = 1e-4,
    logit_l2_weight: float = 1e-4,
    bc_ref_net: V4Model | None = None,
    bc_kl_weight: float = 0.0,
    value_sample: ValueSample | None = None,
    critic_warmup: bool = False,
    grad_clip: float = 1.0,
) -> dict[str, float]:
    """执行完整 `[T, B]` 目标回算 + 按时间分块反传的分布式 V4 R-NaD 更新

    全轨迹共享 V-trace 目标、优势与归一化分母，分块反传后做一次跨卡扁平梯度 `all_reduce`
    与优化器更新，数学等价于整批反传而峰值激活显存降低为 `chunk_steps / T`。

    Returns:
        已脱离计算图与 GPU 的标量训练指标字典。
    """
    t_len, batch = rollout.behavior_logp.shape
    if chunk_steps < 1:
        raise ValueError("chunk_steps must be positive")
    if policy_mode not in {"vtrace_pg", "neurd"}:
        raise ValueError(f"unsupported policy_mode {policy_mode!r}")

    behavior_t = torch.as_tensor(rollout.behavior_logp, dtype=torch.float32, device=device)
    rewards_t = torch.as_tensor(rollout.rewards, dtype=torch.float32, device=device)
    done_t = torch.as_tensor(rollout.done, dtype=torch.bool, device=device)
    actors_t = torch.as_tensor(rollout.actors, dtype=torch.long, device=device)
    policy_mask_t = torch.as_tensor(rollout.policy_mask, dtype=torch.bool, device=device)
    valid_mask_t = torch.as_tensor(rollout.valid_mask, dtype=torch.bool, device=device)
    active_mask_t = policy_mask_t & valid_mask_t

    # 预先按分块打包一次，Phase 1 无梯度回算与 Phase 2 反传直接复用同一份张量。
    chunks: list[tuple[int, int, WorldBatch, ActionBatch, tuple[Tensor, Tensor, Tensor]]] = []
    for t0 in range(0, t_len, chunk_steps):
        t1 = min(t_len, t0 + chunk_steps)
        flat_recs = [rec for t in range(t0, t1) for rec in rollout.steps[t]]
        flat_priv = [p for t in range(t0, t1) for p in rollout.privileged[t]]
        w_batch, a_batch = pack_records_world_and_actions(flat_recs, device=device, config=model.config)
        priv_pack = pack_privileged_batch(flat_priv, device=device)
        chunks.append((t0, t1, w_batch, a_batch, priv_pack))

    # Phase 1：全轨迹无梯度前向，构建精确 V-trace 目标与 R-NaD 正则化奖励。
    model.eval()
    critic.eval()
    reg_net.eval()
    curr_logp = torch.zeros((t_len, batch), dtype=torch.float32, device=device)
    curr_v_priv = torch.zeros((t_len, batch), dtype=torch.float32, device=device)
    reg_logp = torch.zeros((t_len, batch), dtype=torch.float32, device=device)
    bc_logp = (
        torch.zeros((t_len, batch), dtype=torch.float32, device=device)
        if (bc_ref_net is not None and bc_kl_weight > 0.0)
        else None
    )

    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for t0, t1, w_batch, a_batch, (p_ids, p_valid, p_roles) in chunks:
            span = t1 - t0
            world = model.encode(w_batch)
            logits = model.decoder(world.h, world.valid, None, a_batch.targets)
            scores = model.decoder._scores(logits, a_batch, len(world.h))
            curr_logp[t0:t1] = scores.log_pi.float().view(span, batch)

            p_tok, p_mask = _private_tokens(model, p_ids, p_valid, p_roles, world)
            curr_v_priv[t0:t1] = critic(world, p_tok, p_mask).float().view(span, batch)

            reg_w = reg_net.encode(w_batch)
            reg_logits = reg_net.decoder(reg_w.h, reg_w.valid, None, a_batch.targets)
            reg_scores = reg_net.decoder._scores(reg_logits, a_batch, len(reg_w.h))
            reg_logp[t0:t1] = reg_scores.log_pi.float().view(span, batch)

            if bc_logp is not None and bc_ref_net is not None:
                bc_w = bc_ref_net.encode(w_batch)
                bc_logits = bc_ref_net.decoder(bc_w.h, bc_w.valid, None, a_batch.targets)
                bc_scores = bc_ref_net.decoder._scores(bc_logits, a_batch, len(bc_w.h))
                bc_logp[t0:t1] = bc_scores.log_pi.float().view(span, batch)

        bootstrap = torch.zeros(batch, dtype=torch.float32, device=device)
        boot_indices = [b for b in range(batch) if rollout.next_valid[b] and rollout.next_records[b] is not None]
        if boot_indices:
            boot_recs = [rollout.next_records[b] for b in boot_indices]
            boot_privs = [rollout.next_privileged[b] for b in boot_indices]
            assert all(r is not None for r in boot_recs) and all(p is not None for p in boot_privs)
            boot_world = adapt_batch(merge_frame_records_to_obs(boot_recs), device=device, config=model.config)  # type: ignore[arg-type]
            b_enc = model.encode(boot_world)
            bp_ids, bp_valid, bp_roles = pack_privileged_batch(boot_privs, device=device)  # type: ignore[arg-type]
            bp_tok, bp_mask = _private_tokens(model, bp_ids, bp_valid, bp_roles, b_enc)
            b_vals = critic(b_enc, bp_tok, bp_mask).float()
            bootstrap[torch.as_tensor(boot_indices, dtype=torch.long, device=device)] = b_vals

        log_ratio = torch.where(active_mask_t, curr_logp - reg_logp, 0.0)
        target_logp = torch.where(active_mask_t, curr_logp, behavior_t)
        shaped = rewards_t - eta * log_ratio
        vs, advantages = decision_vtrace_batch(
            target_logp,
            behavior_t,
            shaped,
            curr_v_priv,
            done_t | ~valid_mask_t,
            actors_t,
            bootstrap=bootstrap,
            bootstrap_actors=torch.as_tensor(rollout.next_actors, dtype=torch.long, device=device),
            gamma=gamma,
            rho_bar=rho_bar,
            c_bar=c_bar,
        )

        # 诊断统计：KL(pi || pi_reg)、未截断 ESS 与 V-trace 截断率。
        if active_mask_t.any():
            log_rho = (target_logp - behavior_t)[active_mask_t].double()
            rel = (log_rho - log_rho.max()).exp()
            ess = float((rel.sum().square() / rel.square().sum()).item())
            d_val = log_ratio[active_mask_t].double()
            kl_to_reg = float(((log_rho - d_val).exp() + log_rho.exp() * (d_val - 1.0)).mean().clamp_min(0.0).item())
            vtrace_clip = float((log_rho > math.log(rho_bar) + 1e-6).float().mean().item())
        else:
            ess, kl_to_reg, vtrace_clip = 0.0, 0.0, 0.0

    # Phase 2：按分块反传（全轨迹统一分母），梯度精确累积。
    model.train()
    critic.train()
    params = [*model.parameters(), *critic.parameters()]
    optimizer.zero_grad(set_to_none=True)

    total_active = active_mask_t.float().sum().clamp_min(1.0)
    total_valid = valid_mask_t.float().sum().clamp_min(1.0)
    total_active_steps_t = sum(
        (active_mask_t[t0:t1].reshape(-1)[:, None] & a_batch.valid).float().sum() for t0, t1, _, a_batch, _ in chunks
    )
    total_active_steps = (
        total_active_steps_t.clamp_min(1.0)
        if isinstance(total_active_steps_t, Tensor)
        else torch.tensor(1.0, device=device)
    )
    total_steps_valid = 0.0
    acc_policy = 0.0
    acc_priv = 0.0
    acc_z = 0.0
    acc_logit_l2 = 0.0
    acc_entropy = 0.0
    acc_gate = 0.0
    acc_bc_kl = 0.0
    loss_pub_val = 0.0

    for idx, (t0, t1, w_batch, a_batch, (p_ids, p_valid, p_roles)) in enumerate(chunks):
        span = t1 - t0
        act_flat = active_mask_t[t0:t1].reshape(-1)
        val_flat = valid_mask_t[t0:t1].reshape(-1)
        adv_flat = advantages[t0:t1].reshape(-1)
        vs_flat = vs[t0:t1].reshape(-1)
        beh_flat = behavior_t[t0:t1].reshape(-1)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            world = model.encode(w_batch)
            logits = model.decoder(world.h, world.valid, None, a_batch.targets)
            scores = model.decoder._scores(logits, a_batch, len(world.h))

            # 特权 Critic 始终独立更新（H.detach() + project_cards.detach() 保证公开网零梯度）。
            p_tok, p_mask = _private_tokens(model, p_ids, p_valid, p_roles, world)
            v_priv = critic(world, p_tok, p_mask).float()
            priv_terms = F.smooth_l1_loss(v_priv, vs_flat, reduction="none") * val_flat.float()
            loss_priv_chunk = priv_terms.sum() / total_valid

            legal = a_batch.legal
            steps_mask = act_flat[:, None] & a_batch.valid
            logits_f = logits.float()
            n_steps = float(steps_mask.sum().item())

            if not critic_warmup and act_flat.any():
                if policy_mode == "neurd":
                    centered = logits_f.gather(-1, a_batch.targets[..., None]).squeeze(-1)
                    centered = centered - logits_f.masked_fill(~legal, 0.0).sum(-1) / legal.sum(-1).clamp_min(1)
                    score = centered.masked_fill(~steps_mask, 0.0).sum(-1)
                    adv_scaled = (adv_flat / beh_flat.exp().clamp_min(neurd_p_min)).clamp(-neurd_clip, neurd_clip)
                    gate = act_flat & (
                        ((adv_scaled > 0) & (score.detach() < neurd_clip))
                        | ((adv_scaled < 0) & (score.detach() > -neurd_clip))
                    )
                    loss_pol_chunk = -(score * adv_scaled * gate.float()).sum() / total_active
                    acc_gate += float(gate.float().sum().item())
                else:
                    loss_pol_chunk = -(scores.log_pi * adv_flat * act_flat.float()).sum() / total_active
                    acc_gate += float(act_flat.float().sum().item())

                z_terms = logits_f.masked_fill(~legal, -torch.inf).logsumexp(-1).square()
                loss_z_chunk = z_terms[steps_mask].sum() / total_active_steps
                l2_terms = logits_f.masked_fill(~legal, 0.0).square().sum(-1) / legal.sum(-1).clamp_min(1)
                loss_l2_chunk = l2_terms[steps_mask].sum() / total_active_steps

                loss_bc_chunk = loss_priv_chunk.new_zeros(())
                if bc_logp is not None and bc_kl_weight > 0.0:
                    bc_ref_flat = bc_logp[t0:t1].reshape(-1)
                    diff = scores.log_pi - bc_ref_flat
                    loss_bc_chunk = (diff.square() * act_flat.float()).sum() / total_active

                chunk_loss = (
                    loss_pol_chunk
                    + loss_priv_chunk
                    + z_weight * loss_z_chunk
                    + logit_l2_weight * loss_l2_chunk
                    + bc_kl_weight * loss_bc_chunk
                )
                acc_policy += float(loss_pol_chunk.detach().item())
                acc_z += float(loss_z_chunk.detach().item())
                acc_logit_l2 += float(loss_l2_chunk.detach().item())
                acc_bc_kl += float(loss_bc_chunk.detach().item())
                if n_steps > 0:
                    acc_entropy += float(scores.entropy[steps_mask].sum().detach().item())
                    total_steps_valid += n_steps
            else:
                chunk_loss = loss_priv_chunk
                if n_steps > 0:
                    acc_entropy += float(scores.entropy[steps_mask].sum().detach().item())
                    total_steps_valid += n_steps

            acc_priv += float(loss_priv_chunk.detach().item())

            # 末块顺带执行一次分层蓄水池密度校正公开价值监督（梯度回传编码器）。
            if idx == len(chunks) - 1 and value_sample is not None and not critic_warmup:
                val_obs = merge_frame_records_to_obs(value_sample.records)
                val_world = adapt_batch(val_obs, device=device, config=model.config)
                pub_logits = model.encode(val_world).v_pub_logit
                loss_pub = _public_loss(pub_logits, value_sample.targets, value_sample.weights)
                chunk_loss = chunk_loss + loss_pub
                loss_pub_val = float(loss_pub.detach().item())

        chunk_loss.backward()

    sync_distributed_grads(params)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True))
    optimizer.step()

    total_loss = (
        acc_policy
        + acc_priv
        + loss_pub_val
        + z_weight * acc_z
        + logit_l2_weight * acc_logit_l2
        + bc_kl_weight * acc_bc_kl
    )
    return {
        "loss_total": total_loss,
        "loss_policy": acc_policy,
        "loss_v_priv": acc_priv,
        "loss_v_pub": loss_pub_val,
        "z_loss": acc_z,
        "logit_l2": acc_logit_l2,
        "bc_kl": acc_bc_kl,
        "entropy": acc_entropy / max(total_steps_valid, 1.0),
        "kl_to_reg": kl_to_reg,
        "ess": ess,
        "vtrace_clip_rate": vtrace_clip,
        "neurd_gate_rate": acc_gate / max(float(total_active.item()), 1.0),
        "pre_clip_grad_norm": grad_norm,
        "value_ess": float(value_sample.ess) if value_sample is not None else 0.0,
        "value_max_weight": float(value_sample.max_weight) if value_sample is not None else 0.0,
    }
