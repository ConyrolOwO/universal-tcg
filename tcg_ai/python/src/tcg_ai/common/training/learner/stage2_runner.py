"""V4 Stage 2 双人零和 V-trace、分块反传更新器与冻结对手快照缓存。"""

from __future__ import annotations

import contextlib
import math
import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional as F

from tcg_ai.common.checkpoint.weights import read_v4_config_from_safetensors
from tcg_ai.common.feat4 import FEAT4_ABI_VERSION, FEAT4_COLUMNS, PrivilegedCritic, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.actions import ActionBatch
from tcg_ai.common.features.batch import WorldBatch, _prepare_batch
from tcg_ai.common.features.card_table import CardFeatureTable
from tcg_ai.common.features.contracts import CARD_ID_OFFSET
from tcg_ai.common.models.decoder import SequenceScores, vtrace_ratio
from tcg_ai.common.training.distributed.collectives import sync_distributed_grads
from tcg_ai.common.training.learner.losses import _private_tokens
from tcg_ai.common.training.rollout.shards import TOKEN_TABLES, FrameRecord, frame_tables, shared_frame_tables

if TYPE_CHECKING:
    from tcg_ai.common.models.encoder import EncodedWorld
    from tcg_ai.common.training.learner.stage2_timing import Stage2Timing


_CHAIN_WINDOW_COL = FEAT4_COLUMNS["global"].index("is_chain_window")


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
    rare_mask: np.ndarray | None = None
    role_ids: np.ndarray | None = None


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
    side_bounds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    frame_edges = np.arange(n_frames + 1, dtype=np.int64)
    token_starts = frames[:, 3].astype(np.int64)
    for name in frame_tables(obs):
        arr = np.asarray(obs[name], dtype=np.int64)
        edges = np.searchsorted(arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64), frame_edges)
        side_bounds[name] = (arr, edges[:-1], edges[1:])
    for name in TOKEN_TABLES:
        arr = np.asarray(obs[name], dtype=np.int64)
        col = arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64)
        starts = np.searchsorted(col, token_starts)
        ends = np.searchsorted(col, token_ends)
        side_bounds[name] = (arr, starts, ends)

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
        for name in frame_tables(obs):
            arr, a, b = side_bounds[name]
            sub = arr[a[i] : b[i]].copy()
            if len(sub):
                sub[:, 0] = 0
            side[name] = sub
        for name in TOKEN_TABLES:
            arr, a, b = side_bounds[name]
            sub = arr[a[i] : b[i]].copy()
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
    """将逐帧记录合并为标准 `feat4` 公开观测

    Args:
        records: 已按目标批次顺序排列的帧记录。

    Returns:
        已重新计算全局偏移的观测表。

    Raises:
        ValueError: 输入记录为空。
    """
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
    for name in shared_frame_tables(r.side_tables for r in records):
        cols = 3 if name == "own_pool" else len(FEAT4_COLUMNS[name])
        lens = np.asarray([len(r.side_tables[name]) for r in records], dtype=np.int64)
        arr = _concat_rows([r.side_tables[name] for r in records], cols, np.dtype(np.int64))
        if len(arr):
            arr[:, 0] = np.repeat(np.arange(n_frames, dtype=np.int64), lens)
        obs[name] = arr
    tok_starts_i64 = tok_starts.astype(np.int64)
    for name in TOKEN_TABLES:
        cols = len(FEAT4_COLUMNS[name])
        lens = np.asarray([len(r.side_tables[name]) for r in records], dtype=np.int64)
        arr = _concat_rows([r.side_tables[name] for r in records], cols, np.dtype(np.int64))
        if len(arr):
            arr[:, 0] += np.repeat(tok_starts_i64, lens)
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
    return world, _pack_record_actions(records, world, multipath=bool(config.transition_dim))[0]


def _pack_record_actions(
    records: Sequence[FrameRecord], world: WorldBatch, *, multipath: bool
) -> tuple[ActionBatch, np.ndarray]:
    n_frames = len(records)
    if multipath:
        per_frame = [
            r.path_lengths if r.path_lengths is not None else np.array([len(r.path_symbols)], dtype=np.uint64)
            for r in records
        ]
        path_lens = np.concatenate(per_frame).astype(np.uint64, copy=False)
        frame_offs = np.zeros(n_frames + 1, dtype=np.int64)
        np.cumsum([len(lengths) for lengths in per_frame], out=frame_offs[1:])
    else:
        path_lens = np.asarray([len(r.path_symbols) for r in records], dtype=np.uint64)
        frame_offs = np.arange(n_frames + 1, dtype=np.uint64)
    path_offs = np.zeros(len(path_lens) + 1, dtype=np.uint64)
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
    return ActionBatch.pack(world, sequences, frame_offs, masks), frame_offs


@dataclass(frozen=True)
class _Replay:
    """帧到路径的 CPU 偏移与同设备重排输入，selected 存储全块路径行号"""

    offsets: np.ndarray
    selected: Tensor
    features: Tensor
    valid: Tensor
    exhaustive: Tensor

    @classmethod
    def pack(
        cls,
        records: Sequence[FrameRecord],
        offsets: np.ndarray,
        device: torch.device,
        *,
        require_transition: bool = True,
    ) -> _Replay:
        picks = np.asarray([r.selected_path_index for r in records], dtype=np.int64)
        if ((picks < 0) | (picks >= np.diff(offsets))).any():
            raise ValueError("selected path outside replay frame")
        # Beam 与强制帧只存执行路径。零行确保路径与动作张量始终同序，禁止重排。
        features = np.zeros((offsets[-1], 28 if require_transition else 0), dtype=np.float16)
        for i, rec in enumerate(records if require_transition else ()):
            if rec.transition_feat is None:
                if rec.trans_valid or rec.path_lengths is not None:
                    raise ValueError("missing transition features on enumerated replay frame")
                continue
            rows = features[offsets[i] : offsets[i + 1]]
            if rec.transition_feat.shape != rows.shape:
                raise ValueError("transition features disagree with replay path count")
            rows[:] = rec.transition_feat
        valid = np.asarray([r.trans_valid for r in records], dtype=bool)
        exhaustive = np.asarray([r.path_lengths is not None for r in records], dtype=bool)
        return cls(
            offsets,
            torch.from_numpy(offsets[:-1] + picks).to(device, non_blocking=True),
            torch.from_numpy(features).to(device, non_blocking=True),
            torch.from_numpy(valid).to(device, non_blocking=True),
            torch.from_numpy(exhaustive).to(device, non_blocking=True),
        )

    def select(self, indices: np.ndarray, rows: Tensor, actions: ActionBatch) -> tuple[ActionBatch, _Replay]:
        # 参考网只评活跃帧，必须同时重映射每条路径的帧号和每帧的被选路径号。
        counts = np.diff(self.offsets)[indices]
        offsets = np.zeros(len(indices) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        frames = np.repeat(np.arange(len(indices), dtype=np.int64), counts)
        shift = self.offsets[indices] - offsets[:-1]
        paths = torch.from_numpy(np.arange(offsets[-1]) + shift[frames]).to(rows.device, non_blocking=True)
        sub = ActionBatch(
            torch.from_numpy(frames).to(rows.device, non_blocking=True),
            actions.targets.index_select(0, paths),
            actions.valid.index_select(0, paths),
            actions.legal.index_select(0, paths),
            aligned=bool(np.all(counts == 1)),
        )
        return sub, _Replay(
            offsets,
            self.selected[rows] - torch.from_numpy(shift).to(rows.device, non_blocking=True),
            self.features.index_select(0, paths),
            self.valid[rows],
            self.exhaustive[rows],
        )

    def entropy(self, scores: SequenceScores) -> Tensor:
        # 已枚举的禁用帧（如 Mulligan）仍有完整联合分布。Beam 继续用沿执行路径的局部熵。
        lp = scores.log_pi.float()
        joint = lp.new_zeros(len(self.selected)).index_add(0, scores.frames, -lp.exp() * lp)
        return torch.where(self.exhaustive, joint, scores.entropy.sum(-1)[self.selected])


def _selected_logp(scores: SequenceScores, replay: _Replay | None) -> Tensor:
    return scores.log_pi if replay is None else scores.log_pi.index_select(0, replay.selected)


def _kl_sums(
    scores: SequenceScores,
    replay: _Replay,
    active: Tensor,
    ref_log_pi: Tensor,
    *,
    has_exhaustive: bool,
) -> Tensor:
    """按帧累加反向和正向 KL，参考路径仅含活跃帧，顺序与原始 CSR 一致"""
    # 参考网对活跃帧做了压缩。回填完整路径顺序后，仅保留穷举且活跃的帧。
    current = scores.log_pi.float()
    reference = torch.zeros_like(current).masked_scatter_(active[scores.frames], ref_log_pi)
    ratio = current - reference
    if not has_exhaustive:
        # 全 Beam 块没有归一化的叶分布。用对数比的二阶代理，避免 exp 溢出或截断后梯度消失。
        selected = ratio.index_select(0, replay.selected).masked_fill(~active, 0.0)
        return (0.5 * selected.square().sum()).expand(2)

    paths = torch.stack((current.exp() * ratio, -reference.exp() * ratio), dim=1)
    per_frame = paths.new_zeros((len(active), 2)).index_add_(0, scores.frames, paths)
    mask = active & replay.exhaustive
    return per_frame.clamp_min(0.0).masked_fill(~mask[:, None], 0.0).sum(0)


def _critic_r2(targets: Tensor, predictions: Tensor, valid: Tensor) -> float:
    """计算有效帧特权价值的解释方差，无可解释的目标波动时返回零"""
    target = targets[valid]
    if target.numel() < 2:
        return 0.0
    variance = target.var(correction=0)
    residual = (target - predictions[valid]).var(correction=0)
    return float(torch.where(variance > 1e-12, 1.0 - residual / variance.clamp_min(1e-12), 0.0))


def _score_chunk(
    model: V4Model,
    world: EncodedWorld,
    actions: ActionBatch,
    replay: _Replay | None,
    timing: Stage2Timing | None,
    detach_z: bool = False,
) -> tuple[Tensor, SequenceScores]:
    if timing is not None:
        timing.start_decoder()
    if replay is None:
        logits = model.decoder(world.h, world.valid, None, actions.targets)
        scores = model.decoder._scores(logits, actions, len(world.h))
    else:
        logits, scores = model.decoder.score_batch(
            world,
            actions,
            replay.offsets,
            transition_feat=replay.features,
            trans_valid=replay.valid,
            detach_z=detach_z,
        )
    if timing is not None:
        timing.stop_decoder(world.h, scores.log_pi)
    return logits, scores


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
    value_clip: float | None = None,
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
        value_clip: 可选目标价值对称截断上限，用于隔离 R-NaD 正则奖励极端尖峰。

    Returns:
        `(vs, advantages)`，形状均为 `[T, B]`，与梯度图分离。
    """
    if log_pi.ndim != 2 or not 0.0 <= gamma <= 1.0:
        raise ValueError("expected [T, B] tensors and gamma in [0, 1]")
    if value_clip is not None and (not math.isfinite(value_clip) or value_clip <= 0.0):
        raise ValueError("value_clip must be positive and finite")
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
    if value_clip is not None:
        vs = vs.clamp(-value_clip, value_clip)
    next_vs = torch.cat((vs[1:], boot_f.unsqueeze(0)), dim=0)
    advantages = rho * (rewards_f + discount * next_vs - values_f)
    return vs, advantages


@dataclass
class _GpuRunnerSlot:
    """单个 GPU 驻留推理快照槽位的借用租约与流同步事件"""

    runner: V4Model
    lease_count: int = 0
    load_done_event: torch.cuda.Event | None = None
    read_done_event: torch.cuda.Event | None = None


class CompiledSnapshotCache:
    """按快照 ID 缓存只读推理执行器，支持显式借用租约（Lease）与 CUDA 读完成事件同步

    当槽位被 LRU 淘汰复用时，仅允许回收 `lease_count == 0` 的空闲槽，并在加载流等待该槽
    上一次前向的 `read_done_event` 完成后才执行原位权重写入；若全部常驻槽均处于活跃借用中，
    自动临时扩容溢出槽并在借用归还后回收，彻底杜绝 `gpu_cache_size=1` 等低容量下的原位覆写风险。

    Args:
        config: 公开网络配置。
        card_table: 与快照训练时对齐的卡表。
        device: 执行器所在设备。
        cpu_cache_size: 主机上保留的快照数。
        gpu_cache_size: 设备上常驻保留的执行器数上限，按需分配。
        dtype: 推理执行器精度，缺省保留模型的默认精度。
        pin_memory: CUDA 未命中时是否使用页锁定暂存和流内异步传输。
        metadata: 重排快照与旧锚点均需核对的卡表和嵌入摘要。

    Raises:
        ValueError: 设备缓存容量非正或精度不受支持。
    """

    def __init__(
        self,
        config: V4ModelConfig,
        card_table: CardFeatureTable,
        device: torch.device,
        *,
        cpu_cache_size: int = 64,
        gpu_cache_size: int = 4,
        dtype: torch.dtype | None = None,
        pin_memory: bool = True,
        metadata: dict[str, str] | None = None,
    ) -> None:
        if gpu_cache_size < 1:
            raise ValueError("gpu_cache_size must be positive")
        if dtype not in (None, torch.float32, torch.bfloat16):
            raise ValueError("snapshot runner dtype must be float32 or bfloat16")
        self.device = device
        self.cpu_cache_size = max(1, cpu_cache_size)
        self.gpu_cache_size = gpu_cache_size
        self._config = config
        self._card_table = card_table
        self._dtype = dtype
        self._pin_memory = pin_memory and device.type == "cuda"
        self._lock = threading.RLock()
        self._cpu_states: OrderedDict[str, dict[str, Tensor]] = OrderedDict()
        self._snapshot_uses_reranker: dict[str, bool] = {}
        self._gpu_slots: OrderedDict[str, _GpuRunnerSlot] = OrderedDict()
        self._initial_runner: V4Model | None = self._new_runner()
        self._param_shapes = {key: param.shape for key, param in self._initial_runner.named_parameters()}
        self._zero_head: dict[str, Tensor] = {}
        self._zero_value_residual: dict[str, Tensor] = {}
        if config.transition_dim or config.value_head_residual_dim:
            self._metadata = {"feat_abi_version": FEAT4_ABI_VERSION, **(metadata or {})}
        if config.transition_dim:
            self._zero_head = {
                key: param.detach().cpu().clone()
                for key, param in self._initial_runner.named_parameters()
                if key.startswith("decoder.reranker.")
            }
        if config.value_head_residual_dim:
            self._zero_value_residual = {
                key: param.detach().cpu().clone()
                for key, param in self._initial_runner.named_parameters()
                if key.startswith("encoder.value_head.residual.")
            }

    @property
    def active_lease_count(self) -> int:
        """返回当前所有驻留快照槽的活跃借用计数总和"""
        with self._lock:
            return sum(slot.lease_count for slot in self._gpu_slots.values())

    @property
    def resident_gpu_count(self) -> int:
        """返回当前驻留于设备的推理快照槽总数（含临时溢出槽）"""
        with self._lock:
            return len(self._gpu_slots)

    def _read_snapshot(self, path: str | Path) -> dict[str, Tensor]:
        if not self._config.transition_dim and not self._config.value_head_residual_dim:
            return load_file(str(path), device="cpu")

        source = read_v4_config_from_safetensors(path)
        if source.transition_dim not in (0, self._config.transition_dim):
            raise ValueError("snapshot transition_dim mismatch")
        if source.value_head_residual_dim not in (0, self._config.value_head_residual_dim):
            raise ValueError("snapshot value_head_residual_dim mismatch")
        if (
            replace(
                source,
                card_id_dropout=self._config.card_id_dropout,
                transition_dim=self._config.transition_dim,
                value_head_residual_dim=self._config.value_head_residual_dim,
            )
            != self._config
        ):
            raise ValueError("snapshot model config mismatch")
        with safe_open(str(path), framework="pt", device="cpu") as src:
            meta = src.metadata() or {}
            if any(meta.get(k) != v for k, v in self._metadata.items()):
                raise ValueError("snapshot ABI or assets mismatch")
            state = {key: src.get_tensor(key) for key in src.keys()}
        if not source.transition_dim and self._config.transition_dim:
            if self._zero_head.keys() & state.keys():
                raise ValueError("legacy snapshot contains undeclared reranker")
            # 复用已装载同臂快照的槽时，旧对手必须重新获得严格为零的残差。
            state.update(self._zero_head)
        if not source.value_head_residual_dim and self._config.value_head_residual_dim:
            if self._zero_value_residual.keys() & state.keys():
                raise ValueError("legacy snapshot contains undeclared value residual")
            # 旧锚点复用到带价值残差旁路的槽位时，旁路末层严格置零以保持逐位等价。
            state.update(self._zero_value_residual)
        return state

    def _new_runner(self) -> V4Model:
        # 缓存何时扩容不应改变训练后续抽样或 dropout 的 CPU 随机数序列；禁用 inference_mode 以支持后续原位权重刷新。
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            runner = V4Model(self._config, self._card_table)
            runner.to(device=self.device, dtype=self._dtype).requires_grad_(False).eval()
        return runner

    def _load_cpu_state_locked(self, snapshot_id: str, checkpoint_path: str | Path) -> dict[str, Tensor]:
        state = self._cpu_states.get(snapshot_id)
        if state is None:
            state = self._read_snapshot(checkpoint_path)
            # named_parameters 与推理快照一样去重了共享动词权重。
            if state.keys() != self._param_shapes.keys():
                raise ValueError(f"snapshot {snapshot_id!r} parameter keys mismatch")
            for key, shape in self._param_shapes.items():
                if state[key].shape != shape:
                    raise ValueError(f"snapshot {snapshot_id!r} parameter {key!r} shape mismatch")
            self._cpu_states[snapshot_id] = state
            reranker_w = state.get("decoder.reranker.out.weight")
            self._snapshot_uses_reranker[snapshot_id] = bool(
                self._config.transition_dim and reranker_w is not None and reranker_w.count_nonzero().item() > 0
            )
            while len(self._cpu_states) > self.cpu_cache_size:
                self._cpu_states.popitem(last=False)
        else:
            self._cpu_states.move_to_end(snapshot_id)
        return state

    def snapshot_uses_reranker(self, snapshot_id: str, checkpoint_path: str | Path) -> bool:
        """返回指定不可变快照是否具有非零重排输出权重

        Args:
            snapshot_id: 不可变公开快照的唯一标识。
            checkpoint_path: 快照文件路径。

        Returns:
            快照启用重排头且其输出投影权重非全零时为真，否则为假。
        """
        if not self._config.transition_dim:
            return False
        with self._lock:
            cached = self._snapshot_uses_reranker.get(snapshot_id)
            if cached is not None:
                return cached
            self._load_cpu_state_locked(snapshot_id, checkpoint_path)
            return self._snapshot_uses_reranker[snapshot_id]

    def _trim_overflow_locked(self) -> None:
        while len(self._gpu_slots) > self.gpu_cache_size:
            evict_key = next((k for k, s in self._gpu_slots.items() if s.lease_count == 0), None)
            if evict_key is None:
                break
            slot = self._gpu_slots.pop(evict_key)
            if slot.read_done_event is not None:
                slot.read_done_event.synchronize()

    @torch.no_grad()
    def _acquire_slot(
        self,
        snapshot_id: str,
        checkpoint_path: str | Path,
        *,
        add_lease: bool,
        stream: torch.cuda.Stream | None = None,
    ) -> _GpuRunnerSlot:
        use_cuda = self.device.type == "cuda"
        target_stream = (stream or torch.cuda.current_stream(self.device)) if use_cuda else None
        with self._lock:
            slot = self._gpu_slots.get(snapshot_id)
            if slot is not None:
                self._gpu_slots.move_to_end(snapshot_id)
                if add_lease:
                    slot.lease_count += 1
                if use_cuda and target_stream is not None and slot.load_done_event is not None:
                    target_stream.wait_event(slot.load_done_event)
                return slot

            state = self._load_cpu_state_locked(snapshot_id, checkpoint_path)
            reused_slot: _GpuRunnerSlot | None = None
            if len(self._gpu_slots) >= self.gpu_cache_size:
                evict_key = next((k for k, s in self._gpu_slots.items() if s.lease_count == 0), None)
                if evict_key is not None:
                    reused_slot = self._gpu_slots.pop(evict_key)

            if reused_slot is not None:
                runner = reused_slot.runner
                prev_read_ev = reused_slot.read_done_event
            elif self._initial_runner is not None:
                runner, self._initial_runner = self._initial_runner, None
                prev_read_ev = None
            else:
                runner = self._new_runner()
                prev_read_ev = None

            if use_cuda and target_stream is not None:
                with torch.cuda.stream(target_stream):
                    if prev_read_ev is not None:
                        target_stream.wait_event(prev_read_ev)
                    for key, param in runner.named_parameters():
                        source = state[key]
                        if self._pin_memory:
                            source = source.to(dtype=param.dtype).pin_memory()
                        param.copy_(source, non_blocking=self._pin_memory)
                    load_ev = torch.cuda.Event()
                    load_ev.record(target_stream)
            else:
                for key, param in runner.named_parameters():
                    param.copy_(state[key], non_blocking=False)
                load_ev = None

            new_slot = _GpuRunnerSlot(
                runner=runner,
                lease_count=1 if add_lease else 0,
                load_done_event=load_ev,
                read_done_event=None,
            )
            self._gpu_slots[snapshot_id] = new_slot
            if not add_lease:
                self._trim_overflow_locked()
            return new_slot

    @contextlib.contextmanager
    def lease_runner(
        self,
        snapshot_id: str,
        checkpoint_path: str | Path,
        *,
        stream: torch.cuda.Stream | None = None,
    ) -> Iterator[V4Model]:
        """以显式租约借用指定快照的 GPU 推理执行器，退出时记录读完成 CUDA Event 并释放租约

        Args:
            snapshot_id: 不可变公开快照的唯一标识。
            checkpoint_path: 快照文件路径。
            stream: 执行前向读取的 CUDA 流；缺省取当前线程活跃 CUDA 流。

        Yields:
            借用期间受保护、绝不会被 LRU 原位覆写的 `V4Model`。
        """
        slot = self._acquire_slot(snapshot_id, checkpoint_path, add_lease=True, stream=stream)
        try:
            yield slot.runner
        finally:
            use_cuda = self.device.type == "cuda"
            read_ev: torch.cuda.Event | None = None
            if use_cuda:
                eff_stream = stream or torch.cuda.current_stream(self.device)
                read_ev = torch.cuda.Event()
                read_ev.record(eff_stream)
            with self._lock:
                if read_ev is not None:
                    slot.read_done_event = read_ev
                slot.lease_count = max(0, slot.lease_count - 1)
                self._trim_overflow_locked()

    @torch.no_grad()
    def get_runner(self, snapshot_id: str, checkpoint_path: str | Path) -> V4Model:
        """获取指定快照的驻留推理模型（兼容同步单流无租约调用）

        Args:
            snapshot_id: 不可变公开快照的唯一标识。
            checkpoint_path: 快照首次进入主机缓存时读取的文件。

        Returns:
            当前快照对应的推理模型。

        Raises:
            ValueError: 快照参数键或形状与模型不匹配。
        """
        return self._acquire_slot(snapshot_id, checkpoint_path, add_lease=False).runner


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
    eta: float = 0.2,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    gamma: float = 1.0,
    log_ratio_clip: float = 5.0,
    vtrace_value_clip: float = 1.5,
    adv_clip: float = 2.0,
    neg_prob_floor: float = 0.01,
    detach_z: bool = False,
    policy_card_id_dropout: bool = False,
    entropy_coef: float = 0.0,
    z_weight: float = 1e-4,
    logit_l2_weight: float = 1e-4,
    pub_vtrace_weight: float = 0.5,
    pub_value_smoothing: float = 0.03,
    smooth_terminal_only: bool = True,
    pub_priv_raw_blend: float = 0.0,
    critic_warmup: bool = False,
    grad_clip: float = 1.0,
    value_residual_max_grad_norm: float | None = None,
    timing: Stage2Timing | None = None,
    keep_k_chunks: int = 0,
    zero_grad: bool = True,
    step_optimizer: bool = True,
    loss_scale: float = 1.0,
    kl_mode: Literal["reward_mc", "analytic_loss"] = "reward_mc",
    analytic_kl_beta: float = 0.0,
    report_critic_r2: bool = False,
) -> dict[str, float]:
    """执行完整 `[T, B]` 目标回算 + 按时间分块反传的分布式 V4 R-NaD 更新

    每个 rank 用本地整段轨迹的学习帧数、有效帧数与动作步数归一化各项损失。
    块间共享 V-trace 目标与优势，分块反传后进行等权梯度同步。

    Args:
        model: 待训练的公开策略与价值网络。
        reg_net: 为 R-NaD 提供参考动作概率的冻结网络。
        critic: 仅在训练期读取暗区信息的特权评论家。
        optimizer: 更新主网与特权评论家的优化器。
        rollout: 时间与对局槽位对齐的采样轨迹。
        device: 学习器所在设备。
        chunk_steps: 每个反传分块的时间步数。
        use_bf16: 是否使用 bfloat16 混合精度。
        eta: R-NaD 正则化强度。
        rho_bar: 价值误差与优势的重要度截断上限。
        c_bar: V-trace 递推的重要度截断上限。
        gamma: 奖励折扣系数。
        log_ratio_clip: R-NaD 对数概率比对称截断上限，为零时关闭截断。
        vtrace_value_clip: 特权 V-trace 目标价值对称截断上限，为零时关闭截断。
        adv_clip: `vtrace_pg` 策略优势对称截断上限，为零时关闭截断。
        neg_prob_floor: 负优势平滑概率下界，重排模型作用于整条动作路径，关闭重排时作用于逐步概率。
        detach_z: 预热时仅阻断重排头沿 STOP 表征回传的梯度。
        policy_card_id_dropout: Phase 2 是否保留 `TokenEmbedder` 的 `card_id_dropout`（默认关闭）。
        entropy_coef: 策略熵奖励系数，重排帧按完整路径联合熵计算。
        z_weight: 合法动作 log-sum-exp 平方惩罚系数。
        logit_l2_weight: 合法动作 logit 均方惩罚系数。
        pub_vtrace_weight: 同流公开胜率监督权重，为零时跳过此项。
        pub_value_smoothing: 将公开胜率标签向 0.5 平滑的比例。
        smooth_terminal_only: 是否仅对真实终局有效帧施加标签平滑（默认开启），避免多段 TD
            自举反复向 0.5 复合收缩；设为 `False` 时恢复旧版对全部帧后置平滑以供 A/B 消融。
        pub_priv_raw_blend: 将无偏原奖特权价值混合入公开价值目标的比例 `α ∈ [0, 1]`（默认
            `0.0` 保持纯公开 V-trace）；大于零时要求 `critic` 启用 `enable_raw_head=True`，
            并以 `(1 - α) * y_vtrace + α * (v_priv_raw.detach() + 1) / 2` 降低公开目标方差。
        critic_warmup: 是否仅更新特权评论家。
        grad_clip: 优化器更新前的梯度范数上限。
        value_residual_max_grad_norm: 可选的公开价值宽残差旁路（`value_head.residual`）独立
            梯度范数上限；传入正有限数且模型含残差旁路时，将其从联合 `clip_grad_norm_` 中剥离
            单独裁剪，避免策略或评论家大梯度尖峰压扁残差旁路更新。
        timing: 可选的本步分段墙钟记录器。
        keep_k_chunks: 前向保留计算图的块数，负值表示保留全部块。
        zero_grad: 是否在本批开始时清空累计梯度。
        step_optimizer: 是否在本批结束时同步梯度并更新参数。
        loss_scale: 梯度累积时本批损失的缩放系数。
        kl_mode: 默认用采样对数比重塑奖励，解析模式保留原奖励并在策略损失中约束双向 KL。
        analytic_kl_beta: 解析模式的双向 KL 损失系数。
        report_critic_r2: 是否返回有效帧上特权价值预测的批内解释方差。

    Returns:
        已脱离计算图与 GPU 的标量训练指标字典。解析模式含 kl_analytic、kl_rev、kl_fwd。
        启用 report_critic_r2 时另含 critic_r2，常量目标或有效帧不足两帧时按零报告。
        当 `critic` 启用无偏原奖头时另含 `loss_v_priv_raw`；启用独立价值残差裁剪时另含
        `value_residual_pre_clip_grad_norm`。

    Raises:
        ValueError: 轨迹、分块、公开监督参数或数值护栏无效，或参考网与重排配置不匹配。
    """
    t_len, batch = rollout.behavior_logp.shape
    if not t_len or not batch:
        raise ValueError("expected a nonempty rollout")
    if chunk_steps < 1:
        raise ValueError("chunk_steps must be positive")
    if kl_mode not in ("reward_mc", "analytic_loss") or not math.isfinite(analytic_kl_beta) or analytic_kl_beta < 0:
        raise ValueError("invalid KL mode or analytic coefficient")
    analytic = kl_mode == "analytic_loss"
    if not math.isfinite(pub_vtrace_weight) or pub_vtrace_weight < 0:
        raise ValueError("invalid pub_vtrace_weight")
    if not 0.0 <= pub_value_smoothing <= 1.0:
        raise ValueError("pub_value_smoothing must be in [0, 1]")
    if not math.isfinite(pub_priv_raw_blend) or not 0.0 <= pub_priv_raw_blend <= 1.0:
        raise ValueError("pub_priv_raw_blend must be in [0, 1]")
    if value_residual_max_grad_norm is not None and (
        not math.isfinite(value_residual_max_grad_norm) or value_residual_max_grad_norm <= 0.0
    ):
        raise ValueError("value_residual_max_grad_norm must be positive and finite")
    has_raw_head = getattr(critic, "delta_raw", None) is not None
    if pub_priv_raw_blend > 0.0 and not has_raw_head:
        raise ValueError("pub_priv_raw_blend > 0 requires critic with enable_raw_head=True")
    if (
        not math.isfinite(log_ratio_clip)
        or log_ratio_clip < 0.0
        or not math.isfinite(vtrace_value_clip)
        or vtrace_value_clip < 0.0
        or not math.isfinite(adv_clip)
        or adv_clip < 0.0
        or not math.isfinite(neg_prob_floor)
        or not 0.0 <= neg_prob_floor < 1.0
        or not math.isfinite(entropy_coef)
        or entropy_coef < 0.0
    ):
        raise ValueError("invalid R-NaD numerical guardrail or entropy parameters")
    if type(keep_k_chunks) is not int:
        raise ValueError("keep_k_chunks must be an integer")
    use_onpolicy_pub = pub_vtrace_weight > 0.0 and not critic_warmup

    if timing is not None:
        timing.start()
    behavior_t = torch.as_tensor(rollout.behavior_logp, dtype=torch.float32, device=device)
    rewards_t = torch.as_tensor(rollout.rewards, dtype=torch.float32, device=device)
    done_t = torch.as_tensor(rollout.done, dtype=torch.bool, device=device)
    actors_t = torch.as_tensor(rollout.actors, dtype=torch.long, device=device)
    active_mask = rollout.policy_mask & rollout.valid_mask
    valid_mask_t = torch.as_tensor(rollout.valid_mask, dtype=torch.bool, device=device)
    active_mask_t = torch.as_tensor(active_mask, dtype=torch.bool, device=device)
    reranking = bool(model.config.transition_dim)
    multipath = reranking or analytic
    if multipath and model.config.transition_dim != reg_net.config.transition_dim:
        raise ValueError("transition replay requires a matching reference model")

    # 预先按分块打包一次，Phase 1 无梯度回算与 Phase 2 反传直接复用同一份张量。
    chunks: list[tuple[int, int, WorldBatch, ActionBatch, tuple[Tensor, Tensor, Tensor]]] = []
    reference_inputs = []
    replays: list[_Replay | None] = []
    # 分母覆盖整条轨迹。每块若有活跃穷举帧只统计它们，否则改按活跃采样帧计。
    exhaustive_counts: dict[int, int] = {}
    kl_count = 0
    ref_log_paths: dict[int, Tensor] = {}
    for t0 in range(0, t_len, chunk_steps):
        t1 = min(t_len, t0 + chunk_steps)
        flat_recs = [rec for t in range(t0, t1) for rec in rollout.steps[t]]
        flat_priv = [p for t in range(t0, t1) for p in rollout.privileged[t]]
        prepared = _prepare_batch(merge_frame_records_to_obs(flat_recs), None, model.config, True)
        w_batch = prepared.world(device)
        a_batch, frame_offs = _pack_record_actions(flat_recs, w_batch, multipath=multipath)
        replays.append(_Replay.pack(flat_recs, frame_offs, device, require_transition=reranking) if multipath else None)
        priv_pack = pack_privileged_batch(flat_priv, device=device)
        chunks.append((t0, t1, w_batch, a_batch, priv_pack))
        indices = np.flatnonzero(active_mask[t0:t1].reshape(-1))
        if analytic:
            exhaustive_counts[t0] = sum(flat_recs[i].path_lengths is not None for i in indices)
            kl_count += exhaustive_counts[t0] or len(indices)
        reference_inputs.append((indices, prepared if 0 < len(indices) < len(flat_recs) else None))
    del prepared
    if timing is not None:
        timing.stop("learner_merge_pack")

    # Phase 1：全轨迹前向（前 eff_keep_k 块逐块隔离 AMP 缓存直接带梯度保留计算图，其余块无梯度前向），
    # 构建 V-trace 目标与 R-NaD 正则化奖励，参考网仅对学习帧打分。
    num_chunks = len(chunks)
    if keep_k_chunks == 0 or policy_card_id_dropout:
        eff_keep_k = 0
    elif keep_k_chunks < 0:
        eff_keep_k = num_chunks
    else:
        eff_keep_k = min(keep_k_chunks, num_chunks)

    saved_chunks: dict[int, tuple[Any, Tensor, Any, Tensor, Tensor | None]] = {}
    reg_net.eval()
    curr_logp = torch.zeros((t_len, batch), dtype=torch.float32, device=device)
    curr_v_priv = torch.zeros((t_len, batch), dtype=torch.float32, device=device)
    curr_v_priv_raw = torch.zeros((t_len, batch), dtype=torch.float32, device=device) if has_raw_head else None
    curr_v_pub = torch.zeros((t_len, batch), dtype=torch.float32, device=device) if use_onpolicy_pub else None
    reg_logp = torch.zeros((t_len, batch), dtype=torch.float32, device=device)

    try:
        if timing is not None:
            timing.start()
        if eff_keep_k > 0:
            model.train()
            model.encoder.tokens.eval()
            critic.train()
            for chunk_idx in range(eff_keep_k):
                t0, t1, w_batch, a_batch, (p_ids, p_valid, p_roles) = chunks[chunk_idx]
                span = t1 - t0
                if use_bf16:
                    torch.clear_autocast_cache()
                with (
                    torch.enable_grad(),
                    torch.amp.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=use_bf16,
                        cache_enabled=True,
                    ),
                ):
                    world = model.encode(w_batch)
                    replay = replays[chunk_idx]
                    logits, scores = _score_chunk(model, world, a_batch, replay, timing, detach_z)
                    p_tok, p_mask = _private_tokens(model, p_ids, p_valid, p_roles, world)
                    if has_raw_head:
                        v_priv, v_priv_raw = critic.forward_with_raw(world, p_tok, p_mask)
                        v_priv = v_priv.float()
                        v_priv_raw = v_priv_raw.float()
                    else:
                        v_priv = critic(world, p_tok, p_mask).float()
                        v_priv_raw = None
                    saved_chunks[chunk_idx] = (world, logits, scores, v_priv, v_priv_raw)
                if use_bf16:
                    torch.clear_autocast_cache()
                curr_logp[t0:t1] = _selected_logp(scores, replay).detach().float().view(span, batch)
                if curr_v_pub is not None:
                    curr_v_pub[t0:t1] = (2.0 * world.v_pub_logit.detach().float().sigmoid() - 1.0).view(span, batch)
                curr_v_priv[t0:t1] = v_priv.detach().view(span, batch)
                if curr_v_priv_raw is not None:
                    assert v_priv_raw is not None
                    curr_v_priv_raw[t0:t1] = v_priv_raw.detach().view(span, batch)

        model.eval()
        critic.eval()
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            for chunk_idx in range(eff_keep_k, num_chunks):
                t0, t1, w_batch, a_batch, (p_ids, p_valid, p_roles) = chunks[chunk_idx]
                span = t1 - t0
                world = model.encode(w_batch)
                replay = replays[chunk_idx]
                logits, scores = _score_chunk(model, world, a_batch, replay, timing)
                curr_logp[t0:t1] = _selected_logp(scores, replay).float().view(span, batch)
                if curr_v_pub is not None:
                    curr_v_pub[t0:t1] = (2.0 * world.v_pub_logit.float().sigmoid() - 1.0).view(span, batch)

                p_tok, p_mask = _private_tokens(model, p_ids, p_valid, p_roles, world)
                if has_raw_head:
                    v_priv, v_priv_raw = critic.forward_with_raw(world, p_tok, p_mask)
                    curr_v_priv[t0:t1] = v_priv.float().view(span, batch)
                    assert curr_v_priv_raw is not None
                    curr_v_priv_raw[t0:t1] = v_priv_raw.float().view(span, batch)
                else:
                    curr_v_priv[t0:t1] = critic(world, p_tok, p_mask).float().view(span, batch)

            bootstrap = torch.zeros(batch, dtype=torch.float32, device=device)
            boot_v_priv_raw = torch.zeros(batch, dtype=torch.float32, device=device) if has_raw_head else None
            boot_v_pub = torch.zeros(batch, dtype=torch.float32, device=device) if use_onpolicy_pub else None
            boot_indices = [b for b in range(batch) if rollout.next_valid[b] and rollout.next_records[b] is not None]
            if boot_indices:
                boot_recs = [rollout.next_records[b] for b in boot_indices]
                boot_privs = [rollout.next_privileged[b] for b in boot_indices]
                assert all(r is not None for r in boot_recs) and all(p is not None for p in boot_privs)
                boot_world = adapt_batch(
                    merge_frame_records_to_obs(boot_recs),
                    device=device,
                    config=model.config,
                )  # type: ignore[arg-type]
                b_enc = model.encode(boot_world)
                bp_ids, bp_valid, bp_roles = pack_privileged_batch(boot_privs, device=device)  # type: ignore[arg-type]
                bp_tok, bp_mask = _private_tokens(model, bp_ids, bp_valid, bp_roles, b_enc)
                boot_idx_t = torch.as_tensor(boot_indices, dtype=torch.long, device=device)
                if has_raw_head:
                    b_vals, b_vals_raw = critic.forward_with_raw(b_enc, bp_tok, bp_mask)
                    b_vals = b_vals.float()
                    assert boot_v_priv_raw is not None
                    boot_v_priv_raw[boot_idx_t] = b_vals_raw.float()
                else:
                    b_vals = critic(b_enc, bp_tok, bp_mask).float()
                bootstrap[boot_idx_t] = b_vals
                if boot_v_pub is not None:
                    boot_v_pub[boot_idx_t] = 2.0 * b_enc.v_pub_logit.float().sigmoid() - 1.0
            if timing is not None:
                timing.stop("learner_phase1_model")

            for (t0, t1, w_batch, a_batch, _), (indices, prepared), replay in zip(
                chunks, reference_inputs, replays, strict=True
            ):
                if not len(indices):
                    continue
                if prepared is not None:
                    if timing is not None:
                        timing.start()
                    active_rows = torch.as_tensor(indices, device=device)
                    w_batch = prepared.world(device, rows=indices)
                    if replay is not None:
                        a_batch, replay = replay.select(indices, active_rows, a_batch)
                    else:
                        a_batch = ActionBatch(
                            torch.arange(len(indices), device=device),
                            *(
                                tensor.index_select(0, active_rows)
                                for tensor in (a_batch.targets, a_batch.valid, a_batch.legal)
                            ),
                            aligned=True,
                        )
                    if timing is not None:
                        timing.stop("learner_merge_pack")
                else:
                    active_rows = slice(None)

                if timing is not None:
                    timing.start()
                reg_w = reg_net.encode(w_batch)
                _, reg_scores = _score_chunk(reg_net, reg_w, a_batch, replay, timing)
                reg_logp[t0:t1].view(-1)[active_rows] = _selected_logp(reg_scores, replay).float()
                if analytic:
                    ref_log_paths[t0] = reg_scores.log_pi.float()
                if timing is not None:
                    timing.stop("learner_phase1_reg")
            reference_inputs.clear()
            del prepared

            if timing is not None:
                timing.start()
            raw_log_ratio = torch.where(active_mask_t, curr_logp - reg_logp, 0.0)
            log_ratio = raw_log_ratio.clamp(-log_ratio_clip, log_ratio_clip) if log_ratio_clip > 0.0 else raw_log_ratio
            target_logp = torch.where(active_mask_t, curr_logp, behavior_t)
            shaped = rewards_t if analytic else rewards_t - eta * log_ratio
            boot_actors_t = torch.as_tensor(rollout.next_actors, dtype=torch.long, device=device)
            vs, advantages = decision_vtrace_batch(
                target_logp,
                behavior_t,
                shaped,
                curr_v_priv,
                done_t | ~valid_mask_t,
                actors_t,
                bootstrap=bootstrap,
                bootstrap_actors=boot_actors_t,
                gamma=gamma,
                rho_bar=rho_bar,
                c_bar=c_bar,
                value_clip=vtrace_value_clip if vtrace_value_clip > 0.0 else None,
            )
            vs_raw: Tensor | None = None
            if has_raw_head:
                assert curr_v_priv_raw is not None and boot_v_priv_raw is not None
                # 无偏原奖特权头只拟合未施加 R-NaD 惩罚的纯终局胜负奖励，供公开价值目标降方差复用。
                vs_raw, _ = decision_vtrace_batch(
                    target_logp,
                    behavior_t,
                    rewards_t,
                    curr_v_priv_raw,
                    done_t | ~valid_mask_t,
                    actors_t,
                    bootstrap=boot_v_priv_raw,
                    bootstrap_actors=boot_actors_t,
                    gamma=gamma,
                    rho_bar=rho_bar,
                    c_bar=c_bar,
                    value_clip=vtrace_value_clip if vtrace_value_clip > 0.0 else None,
                )
            pub_vtrace_targets: Tensor | None = None
            if use_onpolicy_pub:
                assert curr_v_pub is not None and boot_v_pub is not None
                # 同流公开 V-trace 使用未施加 R-NaD 策略惩罚的纯胜负终局奖励，直接监督真实胜率。
                # 开启 smooth_terminal_only 时仅平滑真实终局有效帧的终局奖励，跨多段 TD 自举的
                # 非终局目标不再反复施加 (1 - smoothing) 收缩，使多跳不动点严格保持在 1 - smoothing / 2。
                pub_rewards = (
                    torch.where(done_t & valid_mask_t, rewards_t * (1.0 - pub_value_smoothing), rewards_t)
                    if (pub_value_smoothing and smooth_terminal_only)
                    else rewards_t
                )
                pub_vs, _ = decision_vtrace_batch(
                    target_logp,
                    behavior_t,
                    pub_rewards,
                    curr_v_pub,
                    done_t | ~valid_mask_t,
                    actors_t,
                    bootstrap=boot_v_pub,
                    bootstrap_actors=boot_actors_t,
                    gamma=gamma,
                    rho_bar=rho_bar,
                    c_bar=c_bar,
                )
                pub_vtrace_targets = (pub_vs.clamp(-1.0, 1.0) + 1.0) * 0.5
                if pub_value_smoothing and not smooth_terminal_only:
                    pub_vtrace_targets = pub_vtrace_targets * (1.0 - pub_value_smoothing) + 0.5 * pub_value_smoothing
                if pub_priv_raw_blend > 0.0:
                    assert curr_v_priv_raw is not None
                    priv_raw_prob = (curr_v_priv_raw.detach().clamp(-1.0, 1.0) + 1.0) * 0.5
                    pub_vtrace_targets = (
                        1.0 - pub_priv_raw_blend
                    ) * pub_vtrace_targets + pub_priv_raw_blend * priv_raw_prob

            # 诊断统计：KL(pi || pi_reg)、未截断 ESS、Learner 侧当前全帧/链窗口/稀有响应/分角色 ESS。
            chain_win_mask = np.array(
                [[bool(rec.global_row[_CHAIN_WINDOW_COL]) for rec in step_row] for step_row in rollout.steps],
                dtype=np.bool_,
            )
            active_chain_t = active_mask_t & torch.as_tensor(chain_win_mask, dtype=torch.bool, device=device)
            active_rare_t = (
                active_chain_t & torch.as_tensor(rollout.rare_mask, dtype=torch.bool, device=device)
                if rollout.rare_mask is not None
                else None
            )
            role_ids_t = (
                torch.as_tensor(rollout.role_ids, dtype=torch.long, device=device)
                if rollout.role_ids is not None
                else None
            )

            def _ess_moments(w_vec: Tensor) -> tuple[float, float, float, float]:
                cnt = float(w_vec.numel())
                if cnt <= 0.0:
                    return 0.0, 0.0, 0.0, 1.0
                sw = float(w_vec.sum().item())
                sw2 = float(w_vec.square().sum().item())
                return cnt, sw, sw2, (sw * sw) / max(cnt * sw2, 1e-30)

            role_moments: dict[int, tuple[float, float, float, float]] = {
                0: (0.0, 0.0, 0.0, 1.0),
                1: (0.0, 0.0, 0.0, 1.0),
                2: (0.0, 0.0, 0.0, 1.0),
            }
            if active_mask.any():
                log_rho_full = (target_logp - behavior_t).double()
                log_rho = log_rho_full[active_mask_t]
                rel = (log_rho - log_rho.max()).exp()
                ess = float((rel.sum().square() / rel.square().sum()).item())
                p99_abs_log_ratio = float(torch.quantile(log_rho.abs(), 0.99).item())
                all_w = log_rho.clamp(-50.0, 50.0).exp()
                all_cnt, all_sum_w, all_sum_w2, learner_all_ess = _ess_moments(all_w)
                d_val = log_ratio[active_mask_t].double()
                rho_w = log_rho.clamp(-10.0, 10.0).exp().clamp(max=1.0)
                kl_to_reg = float((rho_w * (torch.expm1(-d_val) + d_val)).mean().clamp_min(0.0).item())
                vtrace_clip = float((log_rho > math.log(rho_bar) + 1e-6).float().mean().item())
                # advantages 已乘截断后的 rho。固定同一批下一步价值，反推单步因截断丢失的绝对优势质量。
                kept = advantages[active_mask_t].double().abs()
                lost = kept * (log_rho - math.log(rho_bar)).clamp(0, 50).expm1()
                vtrace_mass_lost = float((lost.sum() / (kept + lost).sum().clamp_min(1e-12)).item())
                log_ratio_clip_rate = (
                    float((raw_log_ratio[active_mask_t].abs() > log_ratio_clip + 1e-6).float().mean().item())
                    if log_ratio_clip > 0.0
                    else 0.0
                )
                if bool(active_chain_t.any().item()):
                    chain_w = log_rho_full[active_chain_t].clamp(-50.0, 50.0).exp()
                    chain_cnt, chain_sum_w, chain_sum_w2, learner_chain_ess = _ess_moments(chain_w)
                else:
                    chain_cnt, chain_sum_w, chain_sum_w2, learner_chain_ess = 0.0, 0.0, 0.0, 1.0
                if active_rare_t is not None and bool(active_rare_t.any().item()):
                    rare_w = log_rho_full[active_rare_t].clamp(-50.0, 50.0).exp()
                    rare_cnt, rare_sum_w, rare_sum_w2, learner_rare_ess = _ess_moments(rare_w)
                else:
                    rare_cnt, rare_sum_w, rare_sum_w2, learner_rare_ess = 0.0, 0.0, 0.0, 1.0
                if role_ids_t is not None:
                    for rid in (0, 1, 2):
                        rmask = active_mask_t & (role_ids_t == rid)
                        if bool(rmask.any().item()):
                            role_moments[rid] = _ess_moments(log_rho_full[rmask].clamp(-50.0, 50.0).exp())
            else:
                ess, kl_to_reg, vtrace_clip, log_ratio_clip_rate = 0.0, 0.0, 0.0, 0.0
                vtrace_mass_lost, p99_abs_log_ratio = 0.0, 0.0
                all_cnt, all_sum_w, all_sum_w2, learner_all_ess = 0.0, 0.0, 0.0, 1.0
                chain_cnt, chain_sum_w, chain_sum_w2, learner_chain_ess = 0.0, 0.0, 0.0, 1.0
                rare_cnt, rare_sum_w, rare_sum_w2, learner_rare_ess = 0.0, 0.0, 0.0, 1.0
            if timing is not None:
                timing.stop("learner_phase1_model")

        # Phase 2：按分块反传（全轨迹统一分母），已留图块直接弹出消费并立即释放，其余块重算。
        if timing is not None:
            timing.start()
        model.train()
        critic.train()
        if not policy_card_id_dropout:
            # 采集与 Phase 1 均在 eval() 下禁用 card_id_dropout；Phase 2 同步关闭卡表子模块 dropout，
            # 防止丢卡 ID 引发 p2 - p1 ≈ -50 的离分布尖峰，同时不改 model.config 以保持 feat4 权重 ABI。
            model.encoder.tokens.eval()
        params = [*model.parameters(), *critic.parameters()]
        if zero_grad:
            optimizer.zero_grad(set_to_none=True)

        raw_active = int(active_mask.sum())
        raw_valid = int(rollout.valid_mask.sum())
        raw_paths = 0
        if multipath:
            raw_paths = sum(
                int(np.diff(replay.offsets)[active_mask[t0:t1].reshape(-1)].sum())
                for (t0, t1, *_), replay in zip(chunks, replays, strict=True)
                if replay is not None
            )
            total_active_steps_t = sum(
                (active_mask_t[t0:t1].reshape(-1)[a_batch.frames, None] & a_batch.valid).float().sum()
                for t0, t1, _, a_batch, _ in chunks
            )
        else:
            total_active_steps_t = sum(
                (active_mask_t[t0:t1].reshape(-1)[:, None] & a_batch.valid).float().sum()
                for t0, t1, _, a_batch, _ in chunks
            )
        total_paths = max(raw_paths, 1)
        total_active = max(raw_active, 1)
        total_valid = max(raw_valid, 1)
        total_active_steps = total_active_steps_t.clamp_min(1.0)
        chunk_metrics = []
        zero = torch.zeros((), device=device, dtype=torch.float32)
        delta_l2 = zero
        if analytic:
            kl_totals = zero.expand(2)

        for idx, (t0, t1, w_batch, a_batch, (p_ids, p_valid, p_roles)) in enumerate(chunks):
            act_flat = active_mask_t[t0:t1].reshape(-1)
            val_flat = valid_mask_t[t0:t1].reshape(-1)
            adv_flat = advantages[t0:t1].reshape(-1)
            vs_flat = vs[t0:t1].reshape(-1)
            replay = replays[idx]

            if use_bf16:
                torch.clear_autocast_cache()
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
                cache_enabled=True,
            ):
                if idx in saved_chunks:
                    world, logits, scores, v_priv, v_priv_raw = saved_chunks.pop(idx)
                else:
                    world = model.encode(w_batch)
                    logits, scores = _score_chunk(model, world, a_batch, replay, timing, detach_z)
                    # 特权 Critic 始终独立更新（H.detach() + project_cards.detach() 保证公开网零梯度）。
                    p_tok, p_mask = _private_tokens(model, p_ids, p_valid, p_roles, world)
                    if has_raw_head:
                        v_priv, v_priv_raw = critic.forward_with_raw(world, p_tok, p_mask)
                        v_priv = v_priv.float()
                        v_priv_raw = v_priv_raw.float()
                    else:
                        v_priv = critic(world, p_tok, p_mask).float()
                        v_priv_raw = None

                priv_terms = F.smooth_l1_loss(v_priv, vs_flat, reduction="none") * val_flat.float()
                loss_priv_chunk = priv_terms.sum() / total_valid
                loss_priv_raw_chunk = zero
                if has_raw_head:
                    assert v_priv_raw is not None and vs_raw is not None
                    vs_raw_flat = vs_raw[t0:t1].reshape(-1)
                    priv_raw_terms = F.smooth_l1_loss(v_priv_raw, vs_raw_flat, reduction="none") * val_flat.float()
                    loss_priv_raw_chunk = priv_raw_terms.sum() / total_valid

                legal = a_batch.legal
                path_mask = act_flat if replay is None else act_flat[a_batch.frames]
                steps_mask = path_mask[:, None] & a_batch.valid
                log_pi = _selected_logp(scores, replay)
                if replay is not None:
                    entropy_sum = replay.entropy(scores).masked_fill(~act_flat, 0.0).sum()
                    entropy_count = act_flat.sum()
                else:
                    entropy_sum = scores.entropy.masked_fill(~steps_mask, 0.0).sum()
                    entropy_count = steps_mask.sum()
                logits_f = logits.float()
                loss_pol_chunk = loss_z_chunk = loss_l2_chunk = loss_pub_vt_chunk = zero
                chunk_loss = loss_priv_chunk + loss_priv_raw_chunk if has_raw_head else loss_priv_chunk

                active_chunk = active_mask[t0:t1].any()
                if analytic and active_chunk:
                    assert replay is not None
                    kl_sums = _kl_sums(
                        scores, replay, act_flat, ref_log_paths.pop(t0), has_exhaustive=bool(exhaustive_counts[t0])
                    )
                    kl_chunk = kl_sums / kl_count
                    kl_totals = kl_totals + kl_chunk.detach()

                if pub_vtrace_targets is not None:
                    pub_vt_flat = pub_vtrace_targets[t0:t1].reshape(-1)
                    pub_vt_terms = (
                        F.binary_cross_entropy_with_logits(world.v_pub_logit.float(), pub_vt_flat, reduction="none")
                        * val_flat.float()
                    )
                    loss_pub_vt_chunk = pub_vt_terms.sum() / total_valid
                    chunk_loss = chunk_loss + pub_vtrace_weight * loss_pub_vt_chunk

                if not critic_warmup and active_chunk:
                    adv_pg = adv_flat.clamp(-adv_clip, adv_clip) if adv_clip > 0.0 else adv_flat
                    if neg_prob_floor > 0.0 and replay is not None:
                        # 先对最终整条路径的概率平滑，选择下标前的归一化梯度仍覆盖所有候选。
                        floored = torch.logaddexp(
                            log_pi + math.log1p(-neg_prob_floor), log_pi.new_tensor(math.log(neg_prob_floor))
                        )
                        eff_log_pi = torch.where(adv_pg < 0.0, floored, log_pi)
                    elif neg_prob_floor > 0.0:
                        # 负优势逐步平滑概率下界 log((1 - eps) * p_t + eps)：中高概率区近无偏，
                        # 当 p_t << eps 时梯度随 p_t 平滑衰减至 0，消除 -log_pi * adv 无下界饱和 logit。
                        log_keep = math.log(1.0 - neg_prob_floor)
                        log_floor = math.log(neg_prob_floor)
                        floored_step = torch.logaddexp(
                            scores.log_p_t + log_keep,
                            scores.log_p_t.new_full(scores.log_p_t.shape, log_floor),
                        )
                        floored_log_pi = floored_step.masked_fill(~a_batch.valid, 0.0).sum(-1)
                        eff_log_pi = torch.where(adv_pg < 0.0, floored_log_pi, scores.log_pi)
                    else:
                        eff_log_pi = log_pi
                    loss_pol_chunk = -(eff_log_pi * adv_pg * act_flat.float()).sum() / total_active
                    if analytic:
                        loss_pol_chunk = loss_pol_chunk + analytic_kl_beta * kl_chunk.mean()

                    z_terms = logits_f.masked_fill(~legal, -torch.inf).logsumexp(-1).square()
                    loss_z_chunk = z_terms.masked_fill(~steps_mask, 0).sum() / total_active_steps
                    l2_terms = logits_f.masked_fill(~legal, 0.0).square().sum(-1) / legal.sum(-1).clamp_min(1)
                    loss_l2_chunk = l2_terms.masked_fill(~steps_mask, 0).sum() / total_active_steps
                    ent_denom = total_active if replay is not None else total_active_steps
                    loss_ent_chunk = entropy_sum / ent_denom if entropy_coef > 0.0 else zero
                    if reranking:
                        assert scores.delta is not None
                        penalty = scores.delta.float().square().masked_fill(~path_mask, 0.0).sum() / total_paths
                        chunk_loss = chunk_loss + 1e-4 * penalty
                        delta_l2 = delta_l2 + penalty.detach()

                    chunk_loss = (
                        chunk_loss
                        + loss_pol_chunk
                        + z_weight * loss_z_chunk
                        + logit_l2_weight * loss_l2_chunk
                        - entropy_coef * loss_ent_chunk
                    )
                chunk_metrics.append(
                    torch.stack(
                        (
                            loss_pol_chunk.detach(),
                            loss_priv_chunk.detach(),
                            loss_priv_raw_chunk.detach(),
                            loss_pub_vt_chunk.detach(),
                            loss_z_chunk.detach(),
                            loss_l2_chunk.detach(),
                            entropy_sum.detach(),
                            entropy_count,
                        )
                    )
                )

            if use_bf16:
                torch.clear_autocast_cache()
            (chunk_loss * loss_scale if loss_scale != 1.0 else chunk_loss).backward()
            del world, logits, scores, v_priv, v_priv_raw, chunk_loss
    finally:
        saved_chunks.clear()

    if timing is not None:
        timing.stop("learner_phase2_fwd_bwd")
        timing.start()
    grad_norm = 0.0
    value_residual = getattr(model.encoder.value_head, "residual", None)
    decouple_value_residual = value_residual_max_grad_norm is not None and value_residual is not None
    res_grad_norm = 0.0
    if step_optimizer:
        sync_distributed_grads(params)
        if decouple_value_residual:
            assert value_residual is not None and value_residual_max_grad_norm is not None
            res_params = [p for p in value_residual.parameters() if p.requires_grad]
            res_ids = {id(p) for p in res_params}
            main_params = [p for p in params if id(p) not in res_ids]
            grad_norm = (
                float(torch.nn.utils.clip_grad_norm_(main_params, grad_clip, error_if_nonfinite=True))
                if any(p.grad is not None for p in main_params)
                else 0.0
            )
            res_grad_norm = (
                float(torch.nn.utils.clip_grad_norm_(res_params, value_residual_max_grad_norm, error_if_nonfinite=True))
                if any(p.grad is not None for p in res_params)
                else 0.0
            )
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True))
        optimizer.step()
    if timing is not None:
        timing.stop("grad_sync_optim")

    acc_policy, acc_priv, acc_priv_raw, acc_pub_vt, acc_z, acc_logit_l2, acc_entropy, total_steps_valid = (
        torch.stack(chunk_metrics).double().sum(0).tolist()
    )
    mean_entropy = acc_entropy / max(total_steps_valid, 1.0)
    ent_bonus = entropy_coef * mean_entropy if (not critic_warmup and active_mask.any()) else 0.0
    total_loss = (
        acc_policy
        + acc_priv
        + (acc_priv_raw if has_raw_head else 0.0)
        + pub_vtrace_weight * acc_pub_vt
        + z_weight * acc_z
        + logit_l2_weight * acc_logit_l2
        - ent_bonus
    )
    if reranking:
        total_loss += 1e-4 * float(delta_l2)
    extra_metrics = {}
    if has_raw_head:
        extra_metrics["loss_v_priv_raw"] = acc_priv_raw
    if decouple_value_residual:
        extra_metrics["value_residual_pre_clip_grad_norm"] = res_grad_norm
    if analytic:
        rev, fwd = kl_totals.tolist()
        extra_metrics.update(kl_rev=rev, kl_fwd=fwd, kl_analytic=0.5 * (rev + fwd))
    if report_critic_r2:
        extra_metrics["critic_r2"] = _critic_r2(vs, curr_v_priv, valid_mask_t)
    return {
        **extra_metrics,
        **({"delta_l2": float(delta_l2)} if reranking else {}),
        "loss_total": total_loss,
        "loss_policy": acc_policy,
        "loss_v_priv": acc_priv,
        "loss_v_pub": acc_pub_vt,
        "loss_v_pub_vtrace": acc_pub_vt,
        "z_loss": acc_z,
        "logit_l2": acc_logit_l2,
        "entropy": mean_entropy,
        "kl_to_reg": kl_to_reg,
        "ess": ess,
        "learner_all_ess": learner_all_ess,
        "learner_all_sum_w": all_sum_w,
        "learner_all_sum_w2": all_sum_w2,
        "learner_all_count": all_cnt,
        "learner_chain_ess": learner_chain_ess,
        "learner_chain_sum_w": chain_sum_w,
        "learner_chain_sum_w2": chain_sum_w2,
        "learner_chain_count": chain_cnt,
        "learner_rare_ess": learner_rare_ess,
        "learner_rare_sum_w": rare_sum_w,
        "learner_rare_sum_w2": rare_sum_w2,
        "learner_rare_count": rare_cnt,
        "learner_self_sum_w": role_moments[0][1],
        "learner_self_sum_w2": role_moments[0][2],
        "learner_self_count": role_moments[0][0],
        "learner_history_sum_w": role_moments[1][1],
        "learner_history_sum_w2": role_moments[1][2],
        "learner_history_count": role_moments[1][0],
        "learner_exploiter_sum_w": role_moments[2][1],
        "learner_exploiter_sum_w2": role_moments[2][2],
        "learner_exploiter_count": role_moments[2][0],
        "p99_abs_log_ratio": p99_abs_log_ratio,
        "vtrace_clip_rate": vtrace_clip,
        "vtrace_adv_mass_lost": vtrace_mass_lost,
        "log_ratio_clip_rate": log_ratio_clip_rate,
        "pre_clip_grad_norm": grad_norm,
    }
