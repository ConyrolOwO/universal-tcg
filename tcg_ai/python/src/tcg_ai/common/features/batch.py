"""从 Rust feat4 扁平数值表构造按桶编组的页张量，保留逐帧归属和跨页边。"""

import threading
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from tcg_ai.common.features.contracts import CARD_ID_OFFSET
from tcg_ai.common.models.config import FEAT4_ABI_VERSION, V4ModelConfig

# 与 pack.rs::PackedWorldBatch::COLUMNS 同序。离线训练无需导入本机的动态库。
_SCHEMA = {
    "frames": (
        "viewer request opp_decklist_visibility token_start length untrimmed_len bucket relation_start "
        "page_start page_count"
    ),
    "bucket_counts": ("bucket count"),
    "global": (
        "turn starting_seat_is_own is_my_turn has_priority phase_id window_type chain_len steps_in_turn "
        "showdown_site attacker_is_own focus_is_own shape min max budget min_each max_each allow_unused "
        "is_chain_window"
    ),
    "global_player": (
        "is_own score win_target distance_to_win is_match_point pending_hold_score total_resources "
        "available_resources hand_count hidden_hand_count deck_left graveyard_count concealed_count "
        "acted_this_turn one_shot_discount one_shot_power_discount persistent_discount "
        "persistent_power_discount dialect0 dialect1 dialect2 dialect3 dialect4 dialect5 dialect6 dialect7 "
        "dialect8 dialect9 dialect10 dialect11 dialect12 dialect13 dialect14"
    ),
    "token_header": ("kind role topology local_position definition"),
    "entity_dyn": (
        "curr_atk curr_hp remaining_hp damage_taken curr_cost chain_pos_from_top atk_delta cost_delta "
        "is_own is_resource_card is_exhausted summoning_sick can_act_now is_face_down_hidden is_on_chain "
        "is_scoring_or_win_trigger controller_is_own has_scored_own has_scored_opp concealed_slots_own "
        "concealed_slots_opp hide_energy hide_power can_afford alternate_cost is_prompt_source "
        "incoming_chain_target_count zone_kind chain_kind is_reflexive selected_mode turns_on_board "
        "acted_count counters keywords option_kind option_aux option_flags stack_count"
    ),
    "history_event": (
        "token is_draw verb actor_is_own turns_ago steps_ago phase_id is_chain_response card cost_paid "
        "open_resources_after hand_size_after score_delta units_destroyed"
    ),
    "quotes": ("token energy power"),
    "activation_quotes": ("token verb energy power"),
    "cost_modifiers": ("token beneficiary_is_own destination route resource amount floor once_per_turn consumed"),
    "already_selected_order": ("token ordinal"),
    "produced_energy": ("token amount"),
    "ordered_targets": ("frame source_chain_idx role_id ordinal target_idx"),
    "opp_pool": ("frame definition count"),
    "known_deck_positions": ("frame is_own slot definition"),
    "revealed_faces": ("frame is_own definition"),
    "pages": ("frame key_start length bucket"),
    "page_keys": ("viewer request index owned"),
    "rel_bitmask_u16": ("bits"),
}
# PyO3 另为路径和掩码注册 symbols，共计 19 张世界表和 1 张动作表。
FEAT4_COLUMNS = {k: tuple(v.split()) for k, v in _SCHEMA.items()}
FEAT4_COLUMNS["symbols"] = ("kind", "value", "viewer", "request")
_SIDE = ("quotes", "activation_quotes", "cost_modifiers", "already_selected_order", "produced_energy")
# 每表条数及各列最小、最大、总和。另存决战标记、目的地折扣数和金额、来源可用金额。
SUMMARY_DIM = sum(1 + 3 * (len(FEAT4_COLUMNS[name]) - 1) for name in _SIDE) + 6


@dataclass(frozen=True)
class TokenBatch:
    """同一填充长度的若干页

    Attributes:
        valid: 页内有效槽位掩码。
        keys: 各槽的观察席、请求号、帧内指针与唯一归属标志。
        owners: 唯一归属槽的页内扁平位置与输出帧扁平位置。
        relations: 尚未拆位的页内关系矩阵。
        links: 以本组页号和页内坐标表示的有序目标。
        game: 各页的完整游戏头。
        players: 双方玩家头。
        header: 五列原始 Token 头。
        entity: 原始实体动态列。
        history: 按槽对齐的历史事件列，首列为原始扁平行号。
        card_ids: 合并公开历史牌面后，含两个保留槽的卡表下标。
        keywords: 解包后按低位到高位排列的 64 个指示量。
        summary: 五张实体侧表的分组摘要。
        syn_relations: 可选的 `feat4.1` 页内 16 位动态协同关系矩阵。
        syn_scalars: 可选的 `feat4.1` 页内 5 维实体池聚合与组合深度标量。
    """

    valid: Tensor
    keys: Tensor
    owners: Tensor
    relations: Tensor
    links: Tensor
    game: Tensor
    players: Tensor
    header: Tensor
    entity: Tensor
    history: Tensor
    card_ids: Tensor
    keywords: Tensor
    summary: Tensor
    syn_relations: Tensor | None = None
    syn_scalars: Tensor | None = None


@dataclass(frozen=True)
class WorldBatch:
    """按原请求顺序保存的完整批次

    Attributes:
        groups: 按页长分桶的编码器输入。
        valid: 原顺序的 [帧数, 最大实际长度] 掩码。
        scope: 各帧的观察席与请求号，按原始 64 位模式保存。
        links: 原始有序目标。
        cross_links: 没有任何共现页的有序目标。
        cross_relations: 没有共同页的非零关系，列为帧、源、目标、位图。
        frames: 原始长度、可见性与偏移表。
        bucket_counts: 原帧长度分桶统计。
        opp_pool: 仅公开构筑可用的候选库存。
        own_pool: 启用构筑台账时该视角未见的己方注册副本。空表表示已耗尽。
        known_deck_positions: 公开已知的牌库位置。
        revealed_faces: 已揭示牌面。
        host_keys: 加速器批次保留的只读 CPU 席位、请求号和有效长度，用于原生 CSR 校验。
        own_pool: 启用构筑台账时该视角未见的己方注册副本。空表表示已耗尽。
        cross_syn_relations: 可选的 `feat4.1` 跨页协同位图，与 `cross_relations` 行一一对齐。
    """

    groups: tuple[TokenBatch, ...]
    valid: Tensor
    scope: Tensor
    links: Tensor
    cross_links: Tensor
    cross_relations: Tensor
    frames: Tensor
    bucket_counts: Tensor
    opp_pool: Tensor
    known_deck_positions: Tensor
    revealed_faces: Tensor
    host_keys: Tensor | None = None
    own_pool: Tensor | None = None
    cross_syn_relations: Tensor | None = None


def _tables(obs, columns):
    if obs.get("abi") != FEAT4_ABI_VERSION:
        raise ValueError("expected feat4 observation")
    out = {}
    for name in _SCHEMA:
        fields = FEAT4_COLUMNS[name]
        if name not in obs:
            raise ValueError(f"missing feat4 buffer {name}")
        raw = np.asarray(obs[name])
        cols = tuple(columns.get(name, ())) if columns is not None else fields
        if (fields != cols and (len(fields) != len(cols) or set(fields) != set(cols))) or raw.dtype.kind not in "iu":
            raise ValueError(f"invalid feat4 schema for {name}")
        if name == "rel_bitmask_u16":
            if raw.ndim != 1 or raw.dtype != np.uint16:
                raise ValueError("rel_bitmask_u16 must be flat uint16")
            out[name] = raw
            continue
        if raw.ndim != 2 or raw.shape[1] != len(fields):
            raise ValueError(f"invalid feat4 shape for {name}")
        if cols != fields:
            raw = raw[:, [cols.index(f) for f in fields]]
        out[name] = raw.view(np.int64) if raw.dtype == np.uint64 else raw.astype(np.int64, copy=False)
    if "own_pool" in obs:
        own = np.asarray(obs["own_pool"])
        if own.dtype != np.int64 or own.ndim != 2 or own.shape[1] != 3:
            raise ValueError("expected int64 [frame,definition,count] in own_pool")
        out["own_pool"] = own
        for name in ("own_pool", "opp_pool"):
            frame, definition, count = out[name].T
            if np.any((frame < 0) | (frame >= len(out["frames"])) | (definition < 0) | (count <= 0)):
                raise ValueError(f"invalid registered copies in {name}")
            if len(frame) > 1:
                ordered = (frame[1:] > frame[:-1]) | ((frame[1:] == frame[:-1]) & (definition[1:] > definition[:-1]))
                if not ordered.all():
                    raise ValueError(f"duplicate or unsorted registered copies in {name}")
    has_syn_bits = "syn_bitmask_u16" in obs
    has_syn_sc = "syn_entity_scalars" in obs
    if has_syn_bits != has_syn_sc:
        raise ValueError("feat4.1 requires both syn_bitmask_u16 and syn_entity_scalars")
    if has_syn_bits:
        syn_bits = np.asarray(obs["syn_bitmask_u16"])
        if syn_bits.ndim != 1 or syn_bits.dtype != np.uint16 or len(syn_bits) != len(out["rel_bitmask_u16"]):
            raise ValueError("syn_bitmask_u16 must be flat uint16 aligned with rel_bitmask_u16")
        syn_sc = np.asarray(obs["syn_entity_scalars"])
        if (
            syn_sc.ndim != 2
            or syn_sc.shape != (len(out["token_header"]), 5)
            or syn_sc.dtype.kind != "f"
            or not np.isfinite(syn_sc).all()
        ):
            raise ValueError("syn_entity_scalars must be finite float [num_tokens, 5]")
        out["syn_bitmask_u16"] = syn_bits
        out["syn_entity_scalars"] = syn_sc.astype(np.float32, copy=False)
    return out


def _summaries(tables, count):
    out = np.zeros((count, SUMMARY_DIM), dtype=np.float32)
    frames = tables["frames"]
    sites = tables["global"][:, 8]
    if np.any((sites < -1) | (sites >= frames[:, 4])):
        raise ValueError("invalid showdown site")
    active_sites = sites >= 0
    out[frames[active_sites, 3] + sites[active_sites], -6] = 1
    start = 0
    for name in _SIDE:
        rows = tables[name]
        width = rows.shape[1] - 1
        end = start + 1 + 3 * width
        if rows.size:
            index = rows[:, 0]
            values = rows[:, 1:].astype(np.float32)
            if name == "cost_modifiers":
                # source 已是扁平行号，destination 是本帧指针。仅保留目的地类别和节点侧摘要。
                frame = np.searchsorted(frames[:, 3], index, side="right") - 1
                if (
                    np.any((rows[:, 2] < 0) | (rows[:, 2] >= frames[frame, 4]))
                    or not np.isin(rows[:, 7:], [0, 1]).all()
                ):
                    raise ValueError("invalid cost modifier destination or flags")
                destination = frames[frame, 3] + rows[:, 2]
                values[:, 1] = tables["token_header"][destination, 0]
                active = rows[:, 8] == 0
                route = rows[active, 7]
                np.add.at(out[:, -5], destination, 1)
                np.add.at(out, (destination[active], -4 + route), rows[active, 5])
                np.add.at(out, (index[active], -2 + route), rows[active, 5])
            block = out[:, start:end]
            lo, hi, total = np.split(block[:, 1:], 3, axis=1)
            lo[index] = np.inf
            hi[index] = -np.inf
            np.add.at(block[:, 0], index, 1)
            np.minimum.at(lo, index, values)
            np.maximum.at(hi, index, values)
            np.add.at(total, index, values)
        start = end
    return out


def _token_columns(tables):
    headers = tables["token_header"]
    entity = tables["entity_dyn"]
    n = len(headers)
    if len(entity) != n or (headers[:, 4] < -1).any():
        raise ValueError("invalid feat4 token rows")
    for name in (*_SIDE, "history_event"):
        indices = tables[name][:, 0]
        if np.any((indices < 0) | (indices >= n)):
            raise ValueError(f"invalid token in {name}")
    events = tables["history_event"]
    if not np.array_equal(np.sort(events[:, 0]), np.flatnonzero(headers[:, 0] == 12)):
        raise ValueError("history_event must identify every event exactly once")
    if np.any((events[:, 8] < -2) | (((events[:, 1] == 1) | (events[:, 2] == 8)) & (events[:, 8] != -2))):
        raise ValueError("invalid or unredacted history face")
    history = np.zeros((n, 14), dtype=np.int64)
    history[events[:, 0]] = events
    faces = headers[:, 4].copy()
    faces[events[:, 0]] = events[:, 8]
    ids = np.where(faces == -2, 1, np.where(faces == -1, 0, faces + CARD_ID_OFFSET))
    # 先做无符号视图，再按小端字节序解包，包括符号位上的第 64 个关键词。
    words = np.ascontiguousarray(entity[:, 34]).view(np.uint64).astype("<u8", copy=False)
    keywords = np.unpackbits(words.view(np.uint8).reshape(n, 8), axis=1, bitorder="little")
    return headers, entity, history, ids, keywords, _summaries(tables, n)


@dataclass
class _Page:
    frame: int
    keys: np.ndarray
    relations: np.ndarray
    links: np.ndarray
    syn_relations: np.ndarray | None = None


def _split(tables, config, paged, *, use_synergy: bool = False):
    by_bucket = defaultdict(list)
    remote_links = []
    remote_rel = []
    remote_syn_rel = [] if use_synergy else None
    targets = tables["ordered_targets"]
    frames = tables["frames"]
    all_rel = tables["rel_bitmask_u16"]
    all_syn = tables["syn_bitmask_u16"] if use_synergy else None
    # Rust 已按帧分组。外部调用可以乱序，稳定排序以保留同帧边的累加顺序。
    target_frames = targets[:, 0]
    if (target_frames[1:] < target_frames[:-1]).any():
        targets = targets[np.argsort(target_frames, kind="stable")]
        target_frames = targets[:, 0]
    target_offsets = np.searchsorted(target_frames, np.arange(len(frames) + 1))
    start = rel_start = 0
    for b, (viewer, request, _, offset, n, _, bucket, rel, p0, pages) in enumerate(frames):
        if n < 3 or start != offset or rel != rel_start or bucket != next((k for k in config.buckets if k >= n), n):
            raise ValueError("invalid feat4 frame offsets or bucket")
        start += n
        rel_start += n * n
        matrix = all_rel[rel:rel_start].reshape(n, n)
        syn_matrix = all_syn[rel:rel_start].reshape(n, n) if all_syn is not None else None
        links = targets[target_offsets[b] : target_offsets[b + 1]]
        if links.size and ((links < 0).any() or (links[:, [1, 4]] >= n).any() or (links[:, 2] > 255).any()):
            raise ValueError("invalid ordered target")
        if links.size:
            # 稀疏的跨页补充同样依赖双向 Targets 邻接。
            src, tgt = links[:, 1], links[:, 4]
            if np.any((matrix[src, tgt] & 64) == 0) or np.any((matrix[tgt, src] & 128) == 0):
                raise ValueError("ordered target missing forward or reverse Targets bit")
        if not paged or n <= config.max_tokens or pages == 1:
            keys = np.empty((n, 4), dtype=np.int64)
            keys[:] = [viewer, request, 0, 1]
            keys[:, 2] = np.arange(n)
            by_bucket[bucket].append(_Page(b, keys, matrix, links.copy(), syn_matrix))
            continue

        owners = np.zeros(n, dtype=np.int64)
        missing = matrix.copy()
        uncovered = np.ones(len(links), dtype=bool)
        for frame, k0, size, k in tables["pages"][p0 : p0 + pages]:
            keys = tables["page_keys"][k0 : k0 + size]
            idx = keys[:, 2]
            if (
                frame != b
                or k not in config.buckets
                or not 3 <= size <= k
                or len(keys) != size
                or not np.all(keys[:, :2] == [viewer, request])
                or not np.array_equal(idx[:3], [0, 1, 2])
                or np.any((idx < 0) | (idx >= n))
                or len(np.unique(idx)) != size
                or not np.isin(keys[:, 3], [0, 1]).all()
            ):
                raise ValueError("invalid feat4 page scope or indices")
            owners[idx] += keys[:, 3]
            local = np.full(n, -1, dtype=np.int64)
            local[idx] = np.arange(size)
            ends = local[links[:, [1, 4]]]
            together = (ends >= 0).all(axis=1)
            uncovered &= ~together
            here = links[together]
            here[:, [1, 4]] = ends[together]
            window = np.ix_(idx, idx)
            by_bucket[k].append(
                _Page(b, keys, matrix[window], here, syn_matrix[window] if syn_matrix is not None else None)
            )
            missing[window] = 0
        if not np.all(owners == 1):
            raise ValueError("every token must have exactly one owner")
        remote_links.append(links[uncovered])
        src, tgt = missing.nonzero()
        remote_rel.append(np.column_stack((np.full_like(src, b), src, tgt, missing[src, tgt])))
        if remote_syn_rel is not None and syn_matrix is not None:
            remote_syn_rel.append(np.column_stack((np.full_like(src, b), src, tgt, syn_matrix[src, tgt])))
    if start != len(tables["token_header"]) or rel_start != len(all_rel):
        raise ValueError("feat4 flat buffers do not match frame lengths")
    return by_bucket, remote_links, remote_rel, remote_syn_rel


class _PinnedSlotRing:
    """按桶长与张量槽位维护双缓冲锁页暂存区，经 CUDA Event 归还所有权"""

    def __init__(self, ring_size: int = 2) -> None:
        self._ring_size = max(2, ring_size)
        self._slots: dict[tuple[str, tuple[int, ...], torch.dtype], list[tuple[Tensor, torch.cuda.Event | None]]] = {}
        self._cursors: dict[tuple[str, tuple[int, ...], torch.dtype], int] = {}

    def upload(self, name: str, arr: np.ndarray, device: torch.device) -> Tensor:
        """通过事件保护的锁页双缓冲将连续主机数组异步拷入当前 CUDA 流"""
        c_arr = np.ascontiguousarray(arr)
        rows = c_arr.shape[0]
        if rows == 0:
            return torch.from_numpy(c_arr).to(device=device)
        cap = max(16, 1 << (rows - 1).bit_length())
        tail_shape = c_arr.shape[1:]
        with torch.inference_mode(False), torch.no_grad():
            src_t = torch.from_numpy(c_arr)
            key = (name, (cap, *tail_shape), src_t.dtype)
            ring = self._slots.get(key)
            if ring is None:
                ring = [
                    (torch.empty((cap, *tail_shape), dtype=src_t.dtype, pin_memory=True), None)
                    for _ in range(self._ring_size)
                ]
                self._slots[key] = ring
                self._cursors[key] = 0
            idx = self._cursors[key]
            self._cursors[key] = (idx + 1) % self._ring_size
            pinned_buf, done_event = ring[idx]
            if done_event is not None:
                done_event.synchronize()
            view = pinned_buf[:rows]
            view.copy_(src_t)
            stream = torch.cuda.current_stream(device)
            dst = torch.empty((rows, *tail_shape), dtype=src_t.dtype, device=device)
            dst.copy_(view, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(stream)
            ring[idx] = (pinned_buf, ev)
        return dst


class _HostGatherScratch:
    """线程私有的按页长复用主机打包工作缓冲，消除大尺寸关系矩阵反复 mmap/munmap"""

    def __init__(self) -> None:
        self.valid: dict[int, np.ndarray] = {}
        self.keys: dict[int, np.ndarray] = {}
        self.rel: dict[int, np.ndarray] = {}
        self.syn_rel: dict[int, np.ndarray] = {}
        self.pinned = _PinnedSlotRing(ring_size=2)

    def acquire(self, length: int, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """获取至少容纳 `size` 页的已清零 `(valid, keys, rel)` 切片"""
        cur = self.rel.get(length)
        if cur is None or cur.shape[0] < size:
            cap = max(16, 1 << (max(size, 1) - 1).bit_length())
            self.valid[length] = np.empty((cap, length), dtype=bool)
            self.keys[length] = np.empty((cap, length, 4), dtype=np.int64)
            self.rel[length] = np.empty((cap, length, length), dtype=np.int32)
        v_slice = self.valid[length][:size]
        k_slice = self.keys[length][:size]
        r_slice = self.rel[length][:size]
        v_slice.fill(False)
        k_slice.fill(0)
        r_slice.fill(0)
        return v_slice, k_slice, r_slice

    def acquire_syn(self, length: int, size: int) -> np.ndarray:
        """获取至少容纳 `size` 页的已清零协同关系矩阵切片"""
        cur = self.syn_rel.get(length)
        if cur is None or cur.shape[0] < size:
            cap = max(16, 1 << (max(size, 1) - 1).bit_length())
            self.syn_rel[length] = np.empty((cap, length, length), dtype=np.int32)
        s_slice = self.syn_rel[length][:size]
        s_slice.fill(0)
        return s_slice


_PACK_TLS = threading.local()
_REUSABLE_CUDA_PACKING = True


def set_reusable_cuda_packing(enabled: bool) -> None:
    """开启或关闭 CUDA 打包路径的线程本地缓冲复用与锁页双缓冲 H2D 流水

    Args:
        enabled: 为真时在 CUDA 目标设备上复用工作缓冲，为假时回退逐次新建数组。
    """
    global _REUSABLE_CUDA_PACKING
    _REUSABLE_CUDA_PACKING = bool(enabled)


def _thread_scratch() -> _HostGatherScratch:
    scratch = getattr(_PACK_TLS, "scratch", None)
    if scratch is None:
        scratch = _HostGatherScratch()
        _PACK_TLS.scratch = scratch
    return scratch


def _gather(
    tables,
    columns,
    length,
    pages,
    width,
    tensor,
    frame_map,
    *,
    cuda_device: torch.device | None = None,
    use_synergy: bool = False,
):
    size = len(pages)
    frames = tables["frames"]
    rows = np.array([p.frame for p in pages], dtype=np.int64)
    use_reuse = cuda_device is not None and _REUSABLE_CUDA_PACKING
    if use_reuse:
        scratch = _thread_scratch()
        valid, keys, rel = scratch.acquire(length, size)
        syn_rel = scratch.acquire_syn(length, size) if use_synergy else None
    else:
        scratch = None
        valid = np.zeros((size, length), dtype=bool)
        keys = np.zeros((size, length, 4), dtype=np.int64)
        rel = np.zeros((size, length, length), dtype=np.int32)
        syn_rel = np.zeros((size, length, length), dtype=np.int32) if use_synergy else None
    for i, page in enumerate(pages):
        k = len(page.keys)
        keys[i, :k] = page.keys
        valid[i, :k] = True
        rel[i, :k, :k] = page.relations
        if syn_rel is not None and page.syn_relations is not None:
            syn_rel[i, :k, :k] = page.syn_relations
    link_counts = [len(page.links) for page in pages]
    links = _join([page.links for page in pages if len(page.links)], 5)
    if len(links):
        links[:, 0] = np.repeat(np.arange(size), link_counts)
    indices = keys[:, :, 2]
    owned = keys[:, :, 3].astype(bool)
    destinations = rows if frame_map is None else frame_map[rows]
    owners = np.column_stack((np.flatnonzero(owned), (destinations[:, None] * width + indices)[owned]))
    tokens = frames[rows, 3, None] + indices
    syn_sc_col = tables["syn_entity_scalars"] if use_synergy else None
    if use_reuse and scratch is not None and cuda_device is not None:
        up = scratch.pinned.upload
        return TokenBatch(
            up(f"valid_{length}", valid, cuda_device),
            up(f"keys_{length}", keys, cuda_device),
            tensor(owners),
            up(f"rel_{length}", rel, cuda_device),
            tensor(links),
            tensor(tables["global"][rows]),
            tensor(tables["global_player"].reshape(-1, 2, 33)[rows]),
            *(tensor(x[tokens]) for x in columns),
            up(f"syn_rel_{length}", syn_rel, cuda_device) if syn_rel is not None else None,
            tensor(syn_sc_col[tokens]) if syn_sc_col is not None else None,
        )
    return TokenBatch(
        tensor(valid),
        tensor(keys),
        tensor(owners),
        tensor(rel),
        tensor(links),
        tensor(tables["global"][rows]),
        tensor(tables["global_player"].reshape(-1, 2, 33)[rows]),
        *(tensor(x[tokens]) for x in columns),
        tensor(syn_rel) if syn_rel is not None else None,
        tensor(syn_sc_col[tokens]) if syn_sc_col is not None else None,
    )


def _join(parts, width):
    return np.concatenate(parts) if parts else np.empty((0, width), dtype=np.int64)


@dataclass
class _PreparedBatch:
    tables: dict[str, np.ndarray]
    token_columns: tuple[np.ndarray, ...]
    bins: dict[int, list[_Page]]
    cross_links: np.ndarray
    cross_relations: np.ndarray
    cross_syn_relations: np.ndarray | None = None
    use_synergy: bool = False

    def world(self, device: str | torch.device, rows: np.ndarray | None = None) -> WorldBatch:
        # 子批沿用原词表宽度，以直接索引已校验的动作张量。页内源位置和帧内指针不变。
        all_frames = self.tables["frames"]
        width = int(all_frames[:, 4].max(initial=0))
        frames = all_frames
        frame_map = None
        bins = self.bins
        bucket_counts = self.tables["bucket_counts"]
        if rows is not None:
            frames = all_frames[rows]
            frame_map = np.full(len(all_frames), -1, dtype=np.int64)
            frame_map[rows] = np.arange(len(rows))
            bins = {k: [page for page in pages if frame_map[page.frame] >= 0] for k, pages in bins.items()}
            buckets, counts = np.unique(frames[:, 6], return_counts=True)
            bucket_counts = np.column_stack((buckets, counts))

        def tensor(x):
            return torch.from_numpy(x).to(device=device, non_blocking=True)

        def frame_table(table):
            if frame_map is None or not len(table):
                return tensor(table)
            targets = frame_map[table[:, 0]]
            keep = targets >= 0
            selected = table[keep]
            selected[:, 0] = targets[keep]
            return tensor(selected)

        dev_obj = torch.device(device)
        cuda_dev = dev_obj if dev_obj.type == "cuda" else None
        groups = tuple(
            _gather(
                self.tables,
                self.token_columns,
                k,
                bins[k],
                width,
                tensor,
                frame_map,
                cuda_device=cuda_dev,
                use_synergy=self.use_synergy,
            )
            for k in sorted(bins)
            if bins[k]
        )
        return WorldBatch(
            groups,
            tensor(np.arange(width) < frames[:, 4, None]),
            tensor(frames[:, :2]),
            frame_table(self.tables["ordered_targets"]),
            frame_table(self.cross_links),
            frame_table(self.cross_relations),
            tensor(frames),
            tensor(bucket_counts),
            frame_table(self.tables["opp_pool"]),
            frame_table(self.tables["known_deck_positions"]),
            frame_table(self.tables["revealed_faces"]),
            torch.from_numpy(frames[:, [0, 1, 4]]) if torch.device(device).type != "cpu" else None,
            frame_table(self.tables["own_pool"]) if "own_pool" in self.tables else None,
            frame_table(self.cross_syn_relations) if self.cross_syn_relations is not None else None,
        )


def _prepare_batch(observation, columns, config, paged, *, require_synergy: bool = True) -> _PreparedBatch:
    tables = _tables(observation.get("observation", observation), columns)
    if config is not None and config.use_deck_summary and "own_pool" not in tables:
        raise ValueError("deck summaries require an explicit own_pool")
    if config is not None and config.num_syn_bits and require_synergy and "syn_bitmask_u16" not in tables:
        raise ValueError("feat4.1 model requires syn_bitmask_u16 and syn_entity_scalars")
    use_synergy = ("syn_bitmask_u16" in tables) and (config is None or bool(config.num_syn_bits))
    frames = tables["frames"]
    if len(tables["global"]) != len(frames) or len(tables["global_player"]) != 2 * len(frames):
        raise ValueError("expected one game and two player rows per frame")
    for name in ("opp_pool", "known_deck_positions", "revealed_faces", "ordered_targets"):
        idx = tables[name][:, 0]
        if np.any((idx < 0) | (idx >= len(frames))):
            raise ValueError(f"invalid frame in {name}")
    if np.any(frames[tables["opp_pool"][:, 0], 2] != 0):
        raise ValueError("closed list contains opponent inventory")
    token_columns = _token_columns(tables)
    bins, remote_links, remote_rel, remote_syn_rel = _split(
        tables, config or V4ModelConfig(), paged, use_synergy=use_synergy
    )
    return _PreparedBatch(
        tables,
        token_columns,
        bins,
        _join(remote_links, 5),
        _join(remote_rel, 4),
        _join(remote_syn_rel, 4) if remote_syn_rel is not None else None,
        use_synergy,
    )


def adapt_batch(
    observation: Mapping,
    columns: Mapping[str, Sequence[str]] | None = None,
    *,
    device: str | torch.device = "cpu",
    paged: bool = True,
    config: V4ModelConfig | None = None,
) -> WorldBatch:
    """将环境或搜索波次中的 feat4 表适配为可直接编码的张量

    Args:
        observation: 环境观察或包含 observation 键的搜索波次。
        columns: 扩展导出的 FEAT4_COLUMNS，离线时沿用固定契约。
        device: 编码器所在设备。
        paged: 超上限帧采用 Rust 分页。关闭时按实际长度建桶。
        config: 分桶配置。

    Returns:
        含唯一归属映射、跨页边和可见性信息的批次。

    Raises:
        ValueError: ABI、尺寸、页作用域或公开信息约束不符。
    """
    return _prepare_batch(observation, columns, config, paged).world(device)
