"""V4 feat4 整局分片存储、随机切片打包与非阻塞设备搬运工具。"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from tcg_ai.common.features.actions import ActionBatch
from tcg_ai.common.features.batch import FEAT4_ABI_VERSION, FEAT4_COLUMNS, TokenBatch, WorldBatch, adapt_batch
from tcg_ai.common.models.config import V4ModelConfig

if TYPE_CHECKING:
    from collections.abc import Sequence

FRAME_TABLES: tuple[str, ...] = ("ordered_targets", "opp_pool", "known_deck_positions", "revealed_faces")
TOKEN_TABLES: tuple[str, ...] = (
    "history_event",
    "quotes",
    "activation_quotes",
    "cost_modifiers",
    "already_selected_order",
    "produced_energy",
)
SIDE_TABLES: tuple[str, ...] = (*FRAME_TABLES, *TOKEN_TABLES)


def frame_tables(observation: dict) -> tuple[str, ...]:
    """返回当前帧的稀疏表名，保留没有己方台账的旧数据格式"""
    return (*FRAME_TABLES, "own_pool") if "own_pool" in observation else FRAME_TABLES


def shared_frame_tables(observations) -> tuple[str, ...]:
    """拒绝混合缺少台账和台账实际为空的帧"""
    modes = {frame_tables(obs) for obs in observations}
    if len(modes) != 1:
        raise ValueError("mixed deck summary modes")
    return modes.pop()


_TABLE_DTYPES: dict[str, np.dtype] = {
    "frames": np.dtype(np.uint64),
    "global": np.dtype(np.int64),
    "global_player": np.dtype(np.int64),
    "token_header": np.dtype(np.int64),
    "entity_dyn": np.dtype(np.int64),
    "rel_bitmask_u16": np.dtype(np.uint16),
    "pages": np.dtype(np.uint64),
    "page_keys": np.dtype(np.uint64),
    **{name: np.dtype(np.int64) for name in SIDE_TABLES},
}


@dataclass(frozen=True)
class FrameRecord:
    """单帧公开状态与完整教师规范路径（支持单路径与无噪声多路径软分布），供采集期按局缓存并在终局回填胜负

    Attributes:
        frame: `[10]` 单帧元数据。
        global_row: `[19]` 全局游戏头。
        global_player: `[2, 33]` 双席玩家头。
        token_header: `[L, 5]` 节点类型与定义。
        entity_dyn: `[L, 40]` 节点动态属性。
        rel_bitmask_u16: `[L*L]` 展平关系位图。
        pages: `[P, 4]` 分页元数据（`frame` 归零，`key_start` 相对本帧归零）。
        page_keys: `[PK, 4]` 分页归属键。
        side_tables: 10 张稀疏侧表；其中 `FRAME_TABLES` 列 0 归零，`TOKEN_TABLES` 列 0 为帧内局部下标。
        path_symbols: `[S_total, 4]` 本帧全部规范完整动作路径拼接（每条含 STOP）。
        mask_symbols: `[M_total, 4]` 逐符号原生合法集合拼接。
        mask_lengths: `[S_total]` 每个路径符号的合法候选数量。
        actor: 本帧行动席（0 或 1）。
        is_forced: 本帧是否只有唯一合法完整动作。
        persona_id: 采集时该行动席使用的人格编号。
        path_lengths: `[K]` 本帧每条路径的符号长度；缺省 `None` 表示仅含单条完整路径。
        teacher_probs: `[K]` 本帧每条路径的无噪声教师概率（归一至 1）；缺省 `None` 表示单路径 `[1.0]`。
        is_random_explore: 采集时环境执行步是否触发了 ε 随机探索。
        step_path: `[S_step, 4]` 实际用于推进环境的单条执行路径（仅运行期使用，不落盘）。
        transition_feat: 在线重排回放的 `float16 [K, 28]` 公开摘要，顺序与路径一致。
        trans_valid: 本帧是否启用摘要重排。
        selected_path_index: 采样所选路径的帧内下标。
        syn_bitmask_u16: 可选的 `feat4.1` `uint16 [L*L]` 动态协同邻接位图。
        syn_entity_scalars: 可选的 `feat4.1` `float32 [L, 5]` 实体协同聚合标量。
    """

    frame: np.ndarray
    global_row: np.ndarray
    global_player: np.ndarray
    token_header: np.ndarray
    entity_dyn: np.ndarray
    rel_bitmask_u16: np.ndarray
    pages: np.ndarray
    page_keys: np.ndarray
    side_tables: dict[str, np.ndarray]
    path_symbols: np.ndarray
    mask_symbols: np.ndarray
    mask_lengths: np.ndarray
    actor: int
    is_forced: bool
    persona_id: int
    path_lengths: np.ndarray | None = None
    teacher_probs: np.ndarray | None = None
    is_random_explore: bool = False
    step_path: np.ndarray | None = None
    transition_feat: np.ndarray | None = None
    trans_valid: bool = False
    selected_path_index: int = 0
    syn_bitmask_u16: np.ndarray | None = None
    syn_entity_scalars: np.ndarray | None = None
    value_valid: bool = True


def split_tactical_batch(batch: dict[str, Any]) -> list[tuple[int, FrameRecord]]:
    """将 `Feat4EnvPool.tactical_observe_and_decide` 批量结果拆成逐槽 `FrameRecord`

    Args:
        batch: Rust 单遍并行采集返回的字典。

    Returns:
        按 `slot_ids` 顺序排列的 `(slot_id, FrameRecord)` 列表。
    """
    obs = batch["observation"]
    slot_ids = np.asarray(batch["slot_ids"], dtype=np.int64)
    n_frames = len(slot_ids)
    if n_frames == 0:
        return []

    frames = np.asarray(obs["frames"], dtype=np.uint64)
    glob = np.asarray(obs["global"], dtype=np.int64)
    players = np.asarray(obs["global_player"], dtype=np.int64).reshape(n_frames, 2, -1)
    token_header = np.asarray(obs["token_header"], dtype=np.int64)
    entity_dyn = np.asarray(obs["entity_dyn"], dtype=np.int64)
    rel = np.asarray(obs["rel_bitmask_u16"], dtype=np.uint16)
    syn_rel = np.asarray(obs["syn_bitmask_u16"], dtype=np.uint16) if "syn_bitmask_u16" in obs else None
    syn_sc = np.asarray(obs["syn_entity_scalars"], dtype=np.float32) if "syn_entity_scalars" in obs else None
    pages = np.asarray(obs["pages"], dtype=np.uint64)
    page_keys = np.asarray(obs["page_keys"], dtype=np.uint64)

    path_syms = np.asarray(batch["paths"]["symbols"], dtype=np.uint64)
    path_offs = np.asarray(batch["paths"]["offsets"], dtype=np.int64)
    frame_path_offs = (
        np.asarray(batch["frame_path_offsets"], dtype=np.int64)
        if "frame_path_offsets" in batch
        else np.arange(n_frames + 1, dtype=np.int64)
    )
    teacher_probs = (
        np.asarray(batch["teacher_probs"], dtype=np.float32)
        if "teacher_probs" in batch
        else np.ones(len(path_offs) - 1, dtype=np.float32)
    )
    mask_syms = np.asarray(batch["masks"]["symbols"], dtype=np.uint64)
    mask_offs = np.asarray(batch["masks"]["offsets"], dtype=np.int64)
    is_forced = np.asarray(batch["is_forced"], dtype=np.bool_)
    is_random_explore = (
        np.asarray(batch["is_random_explore"], dtype=np.bool_)
        if "is_random_explore" in batch
        else np.zeros(n_frames, dtype=np.bool_)
    )
    persona_ids = np.asarray(batch["persona_ids"], dtype=np.uint8)
    step_paths = batch.get("step_paths")

    # 一次性用 searchsorted 定位全部 10 张稀疏侧表在各帧中的区间，避免逐帧全表扫描。
    token_ends = (frames[:, 3] + frames[:, 4]).astype(np.int64)
    side_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in frame_tables(obs):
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

    records: list[tuple[int, FrameRecord]] = []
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

        k0, k1 = int(frame_path_offs[i]), int(frame_path_offs[i + 1])
        s0, s1 = int(path_offs[k0]), int(path_offs[k1])
        p_lens = np.diff(path_offs[k0 : k1 + 1]).astype(np.uint64)
        m0, m1 = int(mask_offs[s0]), int(mask_offs[s1])
        m_lens = np.diff(mask_offs[s0 : s1 + 1]).astype(np.uint64)
        step_arr = (
            np.asarray(step_paths[i], dtype=np.uint64).reshape(-1, 4)
            if step_paths is not None
            else path_syms[s0 : int(path_offs[k0 + 1])].copy()
        )

        records.append(
            (
                int(slot_ids[i]),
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
                    path_symbols=path_syms[s0:s1].copy(),
                    mask_symbols=mask_syms[m0:m1].copy(),
                    mask_lengths=m_lens,
                    actor=int(f_row[0]),
                    is_forced=bool(is_forced[i]),
                    persona_id=int(persona_ids[i]),
                    path_lengths=p_lens,
                    teacher_probs=teacher_probs[k0:k1].copy(),
                    is_random_explore=bool(is_random_explore[i]),
                    step_path=step_arr,
                    syn_bitmask_u16=syn_rel[r_start : r_start + t_len * t_len].copy() if syn_rel is not None else None,
                    syn_entity_scalars=syn_sc[t_start : t_start + t_len].copy() if syn_sc is not None else None,
                ),
            )
        )
    return records


def _concat_rows(arrays: list[np.ndarray], cols: int, dtype: np.dtype) -> np.ndarray:
    non_empty = [arr for arr in arrays if len(arr)]
    if not non_empty:
        return np.empty((0, cols), dtype=dtype)
    return np.concatenate(non_empty, axis=0)


def write_v4_shard(
    path: str | Path,
    records: Sequence[FrameRecord],
    *,
    outcomes: Sequence[float],
    game_ids: Sequence[int],
    pack_sha256: str,
    card_ids_sha256: str,
    value_valid: Sequence[bool] | None = None,
) -> Path:
    """将整局样本压缩并原子写入单个 V4 `.npz` 分片

    Args:
        path: 目标 `.npz` 分片路径。
        records: 若干已完赛对局的 `FrameRecord` 序列。
        outcomes: 与 `records` 等长的行动席胜率标签（0.0 或 1.0）。
        game_ids: 与 `records` 等长的全局唯一局号。
        pack_sha256: 卡包文件 SHA-256。
        card_ids_sha256: 有序卡牌标识 SHA-256。

    Returns:
        已落盘的最终分片路径。

    Raises:
        ValueError: 记录为空或标签长度不匹配。
    """
    n_frames = len(records)
    if n_frames == 0 or len(outcomes) != n_frames or len(game_ids) != n_frames:
        raise ValueError("shard requires non-empty aligned records, outcomes and game_ids")

    frames = np.stack([r.frame for r in records], axis=0).astype(np.uint64, copy=True)
    tok_lens = frames[:, 4].astype(np.uint64)
    rel_lens = tok_lens * tok_lens
    page_counts = frames[:, 9].astype(np.uint64)

    tok_offs = np.zeros(n_frames + 1, dtype=np.uint64)
    np.cumsum(tok_lens, out=tok_offs[1:])
    rel_offs = np.zeros(n_frames + 1, dtype=np.uint64)
    np.cumsum(rel_lens, out=rel_offs[1:])
    page_offs = np.zeros(n_frames + 1, dtype=np.uint64)
    np.cumsum(page_counts, out=page_offs[1:])

    frames[:, 3] = tok_offs[:-1]
    frames[:, 7] = rel_offs[:-1]
    frames[:, 8] = page_offs[:-1]

    pages = _concat_rows([r.pages for r in records], 4, np.dtype(np.uint64))
    if len(pages):
        pages[:, 0] = np.repeat(np.arange(n_frames, dtype=np.uint64), page_counts.astype(np.int64))
        p_key_lens = pages[:, 2].astype(np.uint64)
        pages[:, 1] = np.cumsum(p_key_lens) - p_key_lens
    page_keys = _concat_rows([r.page_keys for r in records], 4, np.dtype(np.uint64))

    payload: dict[str, Any] = {
        "feat_abi_version": np.asarray(FEAT4_ABI_VERSION),
        "pack_sha256": np.asarray(pack_sha256),
        "card_ids_sha256": np.asarray(card_ids_sha256),
        "frames": frames,
        "global": np.stack([r.global_row for r in records], axis=0).astype(np.int64, copy=False),
        "global_player": np.concatenate([r.global_player for r in records], axis=0).astype(np.int64, copy=False),
        "token_header": _concat_rows([r.token_header for r in records], 5, np.dtype(np.int64)),
        "entity_dyn": _concat_rows([r.entity_dyn for r in records], 40, np.dtype(np.int64)),
        "rel_bitmask_u16": np.concatenate([r.rel_bitmask_u16 for r in records], axis=0).astype(np.uint16, copy=False),
        "pages": pages,
        "page_keys": page_keys,
        "outcomes": np.asarray(outcomes, dtype=np.float32),
        "actors": np.asarray([r.actor for r in records], dtype=np.uint8),
        "game_ids": np.asarray(game_ids, dtype=np.uint64),
        "is_forced": np.asarray([r.is_forced for r in records], dtype=np.bool_),
        "is_random_explore": np.asarray([r.is_random_explore for r in records], dtype=np.bool_),
        "persona_ids": np.asarray([r.persona_id for r in records], dtype=np.uint8),
    }
    if value_valid is not None:
        vv = np.asarray(value_valid, dtype=np.bool_)
        if len(vv) != n_frames:
            raise ValueError("value_valid length mismatch")
        if not bool(vv.all()):
            payload["value_valid"] = vv
    elif any(not r.value_valid for r in records):
        payload["value_valid"] = np.asarray([r.value_valid for r in records], dtype=np.bool_)
    has_syn = records[0].syn_bitmask_u16 is not None
    if any(
        (r.syn_bitmask_u16 is not None) != has_syn or (r.syn_entity_scalars is not None) != has_syn for r in records
    ):
        raise ValueError("mixed synergy modes across shard records")
    if has_syn:
        payload["syn_bitmask_u16"] = np.concatenate(
            [r.syn_bitmask_u16 for r in records if r.syn_bitmask_u16 is not None], axis=0
        ).astype(np.uint16, copy=False)
        payload["syn_entity_scalars"] = _concat_rows(
            [r.syn_entity_scalars for r in records if r.syn_entity_scalars is not None], 5, np.dtype(np.float32)
        )

    for name in (*shared_frame_tables(r.side_tables for r in records), *TOKEN_TABLES):
        cols = 3 if name == "own_pool" else len(FEAT4_COLUMNS[name])
        lens = np.asarray([len(r.side_tables[name]) for r in records], dtype=np.uint64)
        offs = np.zeros(n_frames + 1, dtype=np.uint64)
        np.cumsum(lens, out=offs[1:])
        payload[name] = _concat_rows([r.side_tables[name] for r in records], cols, np.dtype(np.int64))
        payload[f"{name}_offsets"] = offs

    per_rec_plens = [
        np.asarray(r.path_lengths, dtype=np.uint64)
        if r.path_lengths is not None
        else np.array([len(r.path_symbols)], dtype=np.uint64)
        for r in records
    ]
    per_rec_probs = [
        np.asarray(r.teacher_probs, dtype=np.float32)
        if r.teacher_probs is not None
        else np.ones(len(pl), dtype=np.float32)
        for r, pl in zip(records, per_rec_plens, strict=True)
    ]
    frame_path_counts = np.asarray([len(pl) for pl in per_rec_plens], dtype=np.uint64)
    frame_path_offs = np.zeros(n_frames + 1, dtype=np.uint64)
    np.cumsum(frame_path_counts, out=frame_path_offs[1:])
    all_path_lens = np.concatenate(per_rec_plens, axis=0).astype(np.uint64, copy=False)
    path_offs = np.zeros(len(all_path_lens) + 1, dtype=np.uint64)
    np.cumsum(all_path_lens, out=path_offs[1:])
    payload["frame_path_offsets"] = frame_path_offs
    payload["path_symbols"] = _concat_rows([r.path_symbols for r in records], 4, np.dtype(np.uint64))
    payload["path_offsets"] = path_offs
    payload["teacher_probs"] = np.concatenate(per_rec_probs, axis=0).astype(np.float32, copy=False)

    mask_lens = np.concatenate([r.mask_lengths for r in records], axis=0).astype(np.uint64, copy=False)
    mask_offs = np.zeros(len(mask_lens) + 1, dtype=np.uint64)
    np.cumsum(mask_lens, out=mask_offs[1:])
    payload["mask_symbols"] = _concat_rows([r.mask_symbols for r in records], 4, np.dtype(np.uint64))
    payload["mask_offsets"] = mask_offs

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name, suffix=".tmp.npz", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def load_v4_shard(
    path: str | Path,
    *,
    pack_sha256: str | None = None,
    card_ids_sha256: str | None = None,
) -> dict[str, np.ndarray]:
    """加载并校验单个 V4 分片到内存

    Args:
        path: 分片 `.npz` 路径。
        pack_sha256: 若提供则校验卡包摘要。
        card_ids_sha256: 若提供则校验卡牌顺序摘要。

    Returns:
        包含全部世界表、CSR 偏移、路径、掩码与标签的字典。

    Raises:
        ValueError: ABI、卡包摘要或卡牌顺序摘要不匹配。
    """
    with np.load(path, allow_pickle=False) as data:
        abi = str(data["feat_abi_version"].item())
        if abi != FEAT4_ABI_VERSION:
            raise ValueError(f"shard {path} has ABI {abi!r}, expected {FEAT4_ABI_VERSION!r}")
        if pack_sha256 is not None and str(data["pack_sha256"].item()) != pack_sha256:
            raise ValueError(f"shard {path} pack_sha256 mismatch")
        if card_ids_sha256 is not None and str(data["card_ids_sha256"].item()) != card_ids_sha256:
            raise ValueError(f"shard {path} card_ids_sha256 mismatch")
        return {
            key: data[key] for key in data.files if key not in ("feat_abi_version", "pack_sha256", "card_ids_sha256")
        }


def _gather_csr(arr: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lens = (ends - starts).astype(np.int64)
    total = int(lens.sum())
    if total == 0:
        return np.empty((0, *arr.shape[1:]), dtype=arr.dtype), lens
    parts = [arr[int(a) : int(b)] for a, b in zip(starts, ends, strict=True) if b > a]
    return np.concatenate(parts, axis=0), lens


def merge_v4_shards(shards: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """将多个内存 V4 分片合并为一个连续分片字典，用于跨分片随机混洗缓冲

    Args:
        shards: 非空 `load_v4_shard` 字典序列。

    Returns:
        与单个 `load_v4_shard` 结构严格一致、可直接喂给 `slice_v4_shard` 的合并字典。

    Raises:
        ValueError: 分片列表为空。
    """
    if not shards:
        raise ValueError("shards must be non-empty")
    if len(shards) == 1:
        return shards[0]

    frames = np.concatenate([s["frames"] for s in shards], axis=0).astype(np.uint64, copy=True)
    n_total = len(frames)
    tok_lens = frames[:, 4].astype(np.uint64)
    rel_lens = tok_lens * tok_lens
    page_counts = frames[:, 9].astype(np.uint64)
    frames[:, 3] = np.cumsum(tok_lens) - tok_lens
    frames[:, 7] = np.cumsum(rel_lens) - rel_lens
    frames[:, 8] = np.cumsum(page_counts) - page_counts

    pages = _concat_rows([s["pages"] for s in shards], 4, np.dtype(np.uint64)).copy()
    if len(pages):
        pages[:, 0] = np.repeat(np.arange(n_total, dtype=np.uint64), page_counts.astype(np.int64))
        p_key_lens = pages[:, 2].astype(np.uint64)
        pages[:, 1] = np.cumsum(p_key_lens) - p_key_lens
    page_keys = _concat_rows([s["page_keys"] for s in shards], 4, np.dtype(np.uint64))

    merged: dict[str, np.ndarray] = {
        "frames": frames,
        "global": np.concatenate([s["global"] for s in shards], axis=0),
        "global_player": np.concatenate([s["global_player"] for s in shards], axis=0),
        "token_header": _concat_rows([s["token_header"] for s in shards], 5, np.dtype(np.int64)),
        "entity_dyn": _concat_rows([s["entity_dyn"] for s in shards], 40, np.dtype(np.int64)),
        "rel_bitmask_u16": np.concatenate([s["rel_bitmask_u16"] for s in shards], axis=0),
        "pages": pages,
        "page_keys": page_keys,
        "outcomes": np.concatenate([s["outcomes"] for s in shards], axis=0),
        "actors": np.concatenate([s["actors"] for s in shards], axis=0),
        "game_ids": np.concatenate([s["game_ids"] for s in shards], axis=0),
        "is_forced": np.concatenate([s["is_forced"] for s in shards], axis=0),
        "is_random_explore": np.concatenate(
            [
                s["is_random_explore"] if "is_random_explore" in s else np.zeros(len(s["outcomes"]), dtype=np.bool_)
                for s in shards
            ],
            axis=0,
        ),
        "persona_ids": np.concatenate([s["persona_ids"] for s in shards], axis=0),
    }
    if any("value_valid" in s for s in shards):
        merged["value_valid"] = np.concatenate(
            [
                s["value_valid"].astype(np.bool_, copy=False)
                if "value_valid" in s
                else np.ones(len(s["outcomes"]), dtype=np.bool_)
                for s in shards
            ],
            axis=0,
        )
    has_syn = "syn_bitmask_u16" in shards[0]
    if any(("syn_bitmask_u16" in s) != has_syn or ("syn_entity_scalars" in s) != has_syn for s in shards):
        raise ValueError("mixed synergy modes across merged shards")
    if has_syn:
        merged["syn_bitmask_u16"] = np.concatenate([s["syn_bitmask_u16"] for s in shards], axis=0)
        merged["syn_entity_scalars"] = _concat_rows([s["syn_entity_scalars"] for s in shards], 5, np.dtype(np.float32))

    for name in (*shared_frame_tables(shards), *TOKEN_TABLES):
        cols = 3 if name == "own_pool" else len(FEAT4_COLUMNS[name])
        merged[name] = _concat_rows([s[name] for s in shards], cols, np.dtype(np.int64))
        lens = np.concatenate([np.diff(s[f"{name}_offsets"].astype(np.uint64)) for s in shards], axis=0)
        offs = np.zeros(len(lens) + 1, dtype=np.uint64)
        np.cumsum(lens, out=offs[1:])
        merged[f"{name}_offsets"] = offs

    fp_lens = np.concatenate(
        [
            np.diff(s["frame_path_offsets"].astype(np.uint64))
            if "frame_path_offsets" in s
            else np.ones(len(s["outcomes"]), dtype=np.uint64)
            for s in shards
        ],
        axis=0,
    )
    fp_offs = np.zeros(len(fp_lens) + 1, dtype=np.uint64)
    np.cumsum(fp_lens, out=fp_offs[1:])
    merged["frame_path_offsets"] = fp_offs

    p_lens = np.concatenate([np.diff(s["path_offsets"].astype(np.uint64)) for s in shards], axis=0)
    p_offs = np.zeros(len(p_lens) + 1, dtype=np.uint64)
    np.cumsum(p_lens, out=p_offs[1:])
    merged["path_symbols"] = _concat_rows([s["path_symbols"] for s in shards], 4, np.dtype(np.uint64))
    merged["path_offsets"] = p_offs
    merged["teacher_probs"] = np.concatenate(
        [
            s["teacher_probs"].astype(np.float32, copy=False)
            if "teacher_probs" in s
            else np.ones(len(s["path_offsets"]) - 1, dtype=np.float32)
            for s in shards
        ],
        axis=0,
    )

    m_lens = np.concatenate([np.diff(s["mask_offsets"].astype(np.uint64)) for s in shards], axis=0)
    m_offs = np.zeros(len(m_lens) + 1, dtype=np.uint64)
    np.cumsum(m_lens, out=m_offs[1:])
    merged["mask_symbols"] = _concat_rows([s["mask_symbols"] for s in shards], 4, np.dtype(np.uint64))
    merged["mask_offsets"] = m_offs
    return merged


def slice_v4_shard(
    shard: dict[str, np.ndarray],
    indices: Sequence[int] | np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """从内存分片中按任意帧下标集切出一个标准 `feat4` 批次与对应软教师路径、概率和掩码

    Args:
        shard: `load_v4_shard` 或 `merge_v4_shards` 返回的字典。
        indices: 非空帧下标序列（支持乱序与重复）。

    Returns:
        六元组 `(obs, sequences, sequence_offsets, masks, outcomes, teacher_probs)`，
        可直接喂给 `adapt_batch`、`ActionBatch.pack` 与 `compute_v4_bc_loss`。

    Raises:
        ValueError: 下标为空。
    """
    idx = np.asarray(indices, dtype=np.int64)
    n_frames = len(idx)
    if n_frames == 0:
        raise ValueError("indices must be non-empty")

    src_frames = shard["frames"][idx]
    tok_starts = src_frames[:, 3].astype(np.int64)
    tok_lens = src_frames[:, 4].astype(np.int64)
    rel_starts = src_frames[:, 7].astype(np.int64)
    rel_lens = tok_lens * tok_lens
    page_starts = src_frames[:, 8].astype(np.int64)
    page_counts = src_frames[:, 9].astype(np.int64)

    new_frames = src_frames.copy()
    new_tok_starts = np.cumsum(tok_lens, dtype=np.uint64) - tok_lens.astype(np.uint64)
    new_rel_starts = np.cumsum(rel_lens, dtype=np.uint64) - rel_lens.astype(np.uint64)
    new_page_starts = np.cumsum(page_counts, dtype=np.uint64) - page_counts.astype(np.uint64)
    new_frames[:, 3] = new_tok_starts
    new_frames[:, 7] = new_rel_starts
    new_frames[:, 8] = new_page_starts

    token_header, _ = _gather_csr(shard["token_header"], tok_starts, tok_starts + tok_lens)
    entity_dyn, _ = _gather_csr(shard["entity_dyn"], tok_starts, tok_starts + tok_lens)
    rel_bits, _ = _gather_csr(shard["rel_bitmask_u16"], rel_starts, rel_starts + rel_lens)

    src_pages = shard["pages"]
    pages_arr, _ = _gather_csr(src_pages, page_starts, page_starts + page_counts)
    pages_arr = pages_arr.copy()
    if len(pages_arr):
        pk_starts = pages_arr[:, 1].astype(np.int64)
        pk_lens = pages_arr[:, 2].astype(np.int64)
        page_keys, _ = _gather_csr(shard["page_keys"], pk_starts, pk_starts + pk_lens)
        pages_arr[:, 0] = np.repeat(np.arange(n_frames, dtype=np.uint64), page_counts)
        pages_arr[:, 1] = np.cumsum(pk_lens.astype(np.uint64)) - pk_lens.astype(np.uint64)
    else:
        page_keys = np.empty((0, 4), dtype=np.uint64)

    players = shard["global_player"].reshape(-1, 2, shard["global_player"].shape[-1])[idx].reshape(2 * n_frames, -1)
    buckets, counts = np.unique(new_frames[:, 6], return_counts=True)

    obs: dict[str, Any] = {
        "abi": FEAT4_ABI_VERSION,
        "frames": new_frames,
        "bucket_counts": np.column_stack((buckets, counts)).astype(np.uint64),
        "global": shard["global"][idx],
        "global_player": players,
        "token_header": token_header,
        "entity_dyn": entity_dyn,
        "rel_bitmask_u16": rel_bits,
        "pages": pages_arr,
        "page_keys": page_keys,
    }
    if "syn_bitmask_u16" in shard:
        syn_bits, _ = _gather_csr(shard["syn_bitmask_u16"], rel_starts, rel_starts + rel_lens)
        syn_sc, _ = _gather_csr(shard["syn_entity_scalars"], tok_starts, tok_starts + tok_lens)
        obs["syn_bitmask_u16"] = syn_bits
        obs["syn_entity_scalars"] = syn_sc

    for name in frame_tables(shard):
        offs = shard[f"{name}_offsets"]
        arr, lens = _gather_csr(shard[name], offs[idx].astype(np.int64), offs[idx + 1].astype(np.int64))
        arr = arr.copy()
        if len(arr):
            arr[:, 0] = np.repeat(np.arange(n_frames, dtype=np.int64), lens)
        obs[name] = arr

    for name in TOKEN_TABLES:
        offs = shard[f"{name}_offsets"]
        arr, lens = _gather_csr(shard[name], offs[idx].astype(np.int64), offs[idx + 1].astype(np.int64))
        arr = arr.copy()
        if len(arr):
            arr[:, 0] += np.repeat(new_tok_starts.astype(np.int64), lens)
        obs[name] = arr

    if "frame_path_offsets" in shard:
        fp_offs = shard["frame_path_offsets"]
        fp_starts = fp_offs[idx].astype(np.int64)
        fp_ends = fp_offs[idx + 1].astype(np.int64)
    else:
        fp_starts = idx
        fp_ends = idx + 1
    src_probs = (
        shard["teacher_probs"].astype(np.float32, copy=False)
        if "teacher_probs" in shard
        else np.ones(len(shard["path_offsets"]) - 1, dtype=np.float32)
    )
    teacher_probs, frame_path_counts = _gather_csr(src_probs, fp_starts, fp_ends)
    seq_offsets = np.zeros(n_frames + 1, dtype=np.uint64)
    np.cumsum(frame_path_counts.astype(np.uint64), out=seq_offsets[1:])

    p_offs = shard["path_offsets"]
    sym_starts = p_offs[fp_starts].astype(np.int64)
    sym_ends = p_offs[fp_ends].astype(np.int64)
    path_syms, _ = _gather_csr(shard["path_symbols"], sym_starts, sym_ends)
    path_lens_parts = [np.diff(p_offs[int(a) : int(b) + 1]) for a, b in zip(fp_starts, fp_ends, strict=True)]
    path_lens = np.concatenate(path_lens_parts, axis=0).astype(np.uint64)
    new_path_offs = np.zeros(len(path_lens) + 1, dtype=np.uint64)
    np.cumsum(path_lens, out=new_path_offs[1:])
    sequences = {"symbols": path_syms, "offsets": new_path_offs}

    m_offs = shard["mask_offsets"]
    m_sym_starts = m_offs[sym_starts].astype(np.int64)
    m_sym_ends = m_offs[sym_ends].astype(np.int64)
    mask_syms, _ = _gather_csr(shard["mask_symbols"], m_sym_starts, m_sym_ends)
    mask_lens_parts = [np.diff(m_offs[int(a) : int(b) + 1]) for a, b in zip(sym_starts, sym_ends, strict=True)]
    mask_lens = np.concatenate(mask_lens_parts, axis=0).astype(np.uint64)
    new_mask_offs = np.zeros(len(mask_lens) + 1, dtype=np.uint64)
    np.cumsum(mask_lens, out=new_mask_offs[1:])
    masks = {"symbols": mask_syms, "offsets": new_mask_offs}

    outcomes = shard["outcomes"][idx].astype(np.float32, copy=False)
    return obs, sequences, seq_offsets, masks, outcomes, teacher_probs.astype(np.float32, copy=False)


def pack_minibatch_cpu(
    shard: dict[str, np.ndarray],
    indices: Sequence[int] | np.ndarray,
    config: V4ModelConfig,
    *,
    return_value_valid: bool = False,
) -> (
    tuple[WorldBatch, ActionBatch, torch.Tensor, torch.Tensor]
    | tuple[WorldBatch, ActionBatch, torch.Tensor, torch.Tensor, torch.Tensor]
):
    """在后台线程或工作进程中完成 CPU 端切片、分桶与动作掩码打包

    Args:
        shard: 已加载到内存的 V4 分片（或合并分片组）字典。
        indices: 目标批帧下标。
        config: 模型分桶配置。
        return_value_valid: 是否附加返回逐帧公开价值有效布尔掩码（兼容缺省全 True 分片）。

    Returns:
        CPU 上的 `(WorldBatch, ActionBatch, outcomes, teacher_probs)`，
        若 `return_value_valid=True` 则额外附加 `value_valid` 布尔张量。
    """
    obs, sequences, seq_offsets, masks, outcomes, teacher_probs = slice_v4_shard(shard, indices)
    world = adapt_batch(obs, device="cpu", config=config)
    actions = ActionBatch.pack(world, sequences, seq_offsets, masks)
    out_t = torch.from_numpy(outcomes.copy())
    probs_t = torch.from_numpy(teacher_probs.copy())
    if not return_value_valid:
        return world, actions, out_t, probs_t
    if "value_valid" in shard:
        idx = np.asarray(indices, dtype=np.int64)
        valid_arr = shard["value_valid"][idx].astype(np.bool_, copy=True)
    else:
        valid_arr = np.ones(len(outcomes), dtype=np.bool_)
    return world, actions, out_t, probs_t, torch.from_numpy(valid_arr)


def _move_token_batch(group: TokenBatch, device: torch.device | str, *, non_blocking: bool) -> TokenBatch:
    return TokenBatch(
        valid=group.valid.to(device, non_blocking=non_blocking),
        keys=group.keys.to(device, non_blocking=non_blocking),
        owners=group.owners.to(device, non_blocking=non_blocking),
        relations=group.relations.to(device, non_blocking=non_blocking),
        links=group.links.to(device, non_blocking=non_blocking),
        game=group.game.to(device, non_blocking=non_blocking),
        players=group.players.to(device, non_blocking=non_blocking),
        header=group.header.to(device, non_blocking=non_blocking),
        entity=group.entity.to(device, non_blocking=non_blocking),
        history=group.history.to(device, non_blocking=non_blocking),
        card_ids=group.card_ids.to(device, non_blocking=non_blocking),
        keywords=group.keywords.to(device, non_blocking=non_blocking),
        summary=group.summary.to(device, non_blocking=non_blocking),
        syn_relations=(
            group.syn_relations.to(device, non_blocking=non_blocking) if group.syn_relations is not None else None
        ),
        syn_scalars=group.syn_scalars.to(device, non_blocking=non_blocking) if group.syn_scalars is not None else None,
    )


def move_world_batch(batch: WorldBatch, device: torch.device | str, *, non_blocking: bool = True) -> WorldBatch:
    """将 CPU 上预打包的 `WorldBatch` 异步搬运到目标计算设备

    Args:
        batch: CPU 端的 `WorldBatch`。
        device: 目标设备。
        non_blocking: 是否启用异步 H2D 拷贝。

    Returns:
        位于目标设备的 `WorldBatch`，保留 CPU 只读 `host_keys`。
    """
    return WorldBatch(
        groups=tuple(_move_token_batch(g, device, non_blocking=non_blocking) for g in batch.groups),
        valid=batch.valid.to(device, non_blocking=non_blocking),
        scope=batch.scope.to(device, non_blocking=non_blocking),
        links=batch.links.to(device, non_blocking=non_blocking),
        cross_links=batch.cross_links.to(device, non_blocking=non_blocking),
        cross_relations=batch.cross_relations.to(device, non_blocking=non_blocking),
        frames=batch.frames.to(device, non_blocking=non_blocking),
        bucket_counts=batch.bucket_counts.to(device, non_blocking=non_blocking),
        opp_pool=batch.opp_pool.to(device, non_blocking=non_blocking),
        own_pool=batch.own_pool.to(device, non_blocking=non_blocking) if batch.own_pool is not None else None,
        known_deck_positions=batch.known_deck_positions.to(device, non_blocking=non_blocking),
        revealed_faces=batch.revealed_faces.to(device, non_blocking=non_blocking),
        host_keys=batch.host_keys,
        cross_syn_relations=(
            batch.cross_syn_relations.to(device, non_blocking=non_blocking)
            if batch.cross_syn_relations is not None
            else None
        ),
    )


def move_action_batch(actions: ActionBatch, device: torch.device | str, *, non_blocking: bool = True) -> ActionBatch:
    """将 CPU 上预打包的 `ActionBatch` 异步搬运到目标计算设备"""
    return ActionBatch(
        frames=actions.frames.to(device, non_blocking=non_blocking),
        targets=actions.targets.to(device, non_blocking=non_blocking),
        valid=actions.valid.to(device, non_blocking=non_blocking),
        legal=actions.legal.to(device, non_blocking=non_blocking),
        aligned=actions.aligned,
    )
