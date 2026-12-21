"""G0 搜索内的严格视角推理缓存"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from time import perf_counter_ns

import numpy as np

from tcg_ai.common.feat4 import FEAT4_COLUMNS
from tcg_ai.common.inference.policy import _root_observation, evaluate_mcts_wave
from tcg_ai.games.riftbound.evaluation.diagnostics.bench_cache import _join, _slice_paths

_FRAME_TABLES = ("opp_pool", "known_deck_positions", "revealed_faces", "ordered_targets")
_TOKEN_TABLES = (
    "history_event",
    "quotes",
    "activation_quotes",
    "cost_modifiers",
    "already_selected_order",
    "produced_energy",
)
_TABLES = (
    "frames",
    "bucket_counts",
    "global",
    "global_player",
    "token_header",
    "entity_dyn",
    "rel_bitmask_u16",
    "pages",
    "page_keys",
    *_FRAME_TABLES,
    *_TOKEN_TABLES,
)
if set(_TABLES) != set(FEAT4_COLUMNS) - {"symbols"}:
    raise RuntimeError("feat4 表结构已更新，需要重新核对缓存键")


def _ranges(array, ends):
    # 每个分段独立为 bytes。字典散列碰撞时仍要按字节逐项相等才复用。
    if not len(array):
        return [b""] * (len(ends) - 1)
    flat = memoryview(array).cast("B")
    starts = (ends * array.strides[0]).tolist()
    return [flat[a:b].tobytes() for a, b in zip(starts, starts[1:], strict=False)]


def _spans(starts, total):
    return np.append(starts.astype(np.int64), total)


def _keys(wave, version):
    """按整波做一次偏移归一化，键保留逐表字节、类型、完整形状、动作序列和全部 CSR 分界"""
    obs = wave["observation"]
    extra = ("own_pool",) if "own_pool" in obs else ()
    if set(obs) != {*_TABLES, "abi", *extra}:
        raise ValueError("不完整或未知视角，拒绝复用")
    frames = obs["frames"].copy()
    n = len(frames)
    unique, counts = np.unique(frames[:, 6], return_counts=True)
    if not np.array_equal(obs["bucket_counts"], np.column_stack((unique, counts))):
        raise ValueError("非法分桶统计")
    indices = np.arange(n + 1, dtype=np.int64)
    tokens = _spans(frames[:, 3], len(obs["token_header"]))
    relations = _spans(frames[:, 7], len(obs["rel_bitmask_u16"]))
    pages = _spans(frames[:, 8], len(obs["pages"]))
    page_data = obs["pages"].copy()
    keys = _spans(page_data[pages[:-1], 1], len(obs["page_keys"]))
    page_data[:, 0] = 0
    page_data[:, 1] -= keys[obs["pages"][:, 0]].astype(page_data.dtype)
    frames[:, [3, 7, 8]] = 0
    # bucket_counts 是由 frames[:,6] 派生的批直方图，每个独立视角恰有一个相应 bucket。
    buckets = np.ones((n, 2), dtype=obs["bucket_counts"].dtype)
    buckets[:, 0] = frames[:, 6]
    arrays = [
        (frames, indices),
        (buckets, indices),
        (obs["global"], indices),
        (obs["global_player"], 2 * indices),
        (obs["token_header"], tokens),
        (obs["entity_dyn"], tokens),
        (obs["rel_bitmask_u16"], relations),
        (page_data, pages),
        (obs["page_keys"], keys),
    ]
    for name in (*_FRAME_TABLES, *extra, *_TOKEN_TABLES):
        table = obs[name]
        bounds = indices
        if len(table):
            table = table.copy()
            if name in _FRAME_TABLES or name == "own_pool":
                owners = table[:, 0].astype(np.int64)
                table[:, 0] = 0
            else:
                owners = np.searchsorted(tokens, table[:, 0], side="right") - 1
                table[:, 0] -= tokens[owners].astype(table.dtype)
            # 原生侧表按帧连续出表。组内行序可能不按 token 排列，必须原样保留。
            if np.any(owners[1:] < owners[:-1]) or owners[0] < 0 or owners[-1] >= n:
                raise ValueError(f"{name} 侧表帧序或指针非法")
            bounds = np.searchsorted(owners, indices)
        arrays.append((table, bounds))

    seq = wave["sequences"]
    masks = wave["masks"]
    rows = wave["sequence_offsets"]
    if rows[0] != 0 or seq["offsets"][0] != 0 or masks["offsets"][0] != 0:
        raise ValueError("非法 CSR 起始偏移")
    if any(mapping["offsets"][-1] != len(mapping["symbols"]) for mapping in (seq, masks)):
        raise ValueError("非法 CSR 尾偏移")
    symbols = seq["offsets"][rows]
    allowed = masks["offsets"][symbols]
    # 差分加各行字节边界等价于从 0 开始的独立 CSR offsets，且保留空路径。
    arrays.extend(
        (
            (np.diff(seq["offsets"]), rows),
            (seq["symbols"], symbols),
            (np.diff(masks["offsets"]), symbols),
            (masks["symbols"], allowed),
        )
    )
    schema = (rows.dtype.str, tuple((a.dtype.str, a.shape[1:]) for a, _ in arrays))
    values = zip(*(_ranges(a, ends) for a, ends in arrays), strict=True)
    return [(version, obs["abi"], row[2:4], schema, value) for row, value in zip(wave["rows"], values, strict=True)]


def _compact(wave, ids):
    # 全命中或全未命中不走此路径，仅重排部分命中的波。先把所有列一次性 gather 到紧凑本地索引。
    obs = wave["observation"]
    if len(ids) == 1:
        if len(wave["rows"]) == 1:
            return wave
        i = ids[0]
        local = _root_observation({**obs, "slot_ids": np.arange(len(wave["rows"]))}, i)
        a, b = wave["sequence_offsets"][i : i + 2].tolist()
        lo, hi = wave["sequences"]["offsets"][[a, b]].tolist()
        return _join(
            [(wave["rows"][i], local, _slice_paths(wave["sequences"], a, b), _slice_paths(wave["masks"], lo, hi))]
        )

    def select(data, spans, indices):
        lengths = spans[indices + 1] - spans[indices]
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        offsets[1:] = lengths.cumsum()
        keep = np.repeat(spans[indices] - offsets[:-1], lengths) + np.arange(offsets[-1])
        return data[keep], offsets, keep

    idx = np.array(ids)
    f = obs["frames"]
    frames = f[idx]
    buckets = np.unique(frames[:, 6], return_counts=True)
    part = {
        "abi": obs["abi"],
        "frames": frames,
        "bucket_counts": np.column_stack(buckets).astype(obs["bucket_counts"].dtype),
        "global": obs["global"][idx],
        "global_player": obs["global_player"].reshape(len(f), 2, -1)[idx].reshape(2 * len(idx), -1),
    }
    # 关系矩阵有 O(n²) 个元素，按连续字节拼接，避免额外分配同样长度的 int64 行号。
    relations = obs["rel_bitmask_u16"]
    spans = _spans(f[:, 7], len(relations))
    lengths = spans[idx + 1] - spans[idx]
    frames[:, 7] = lengths.cumsum() - lengths
    part["rel_bitmask_u16"] = np.concatenate([relations[spans[i] : spans[i + 1]] for i in ids])
    for name, col in (("token_header", 3), ("pages", 8)):
        table, starts, keep = select(obs[name], _spans(f[:, col], len(obs[name])), idx)
        part[name] = table
        frames[:, col] = starts[:-1]
        if name == "token_header":
            part["entity_dyn"] = obs["entity_dyn"][keep]
        if name == "pages":
            keys, pos, _ = select(obs["page_keys"], _spans(obs["pages"][:, 1], len(obs["page_keys"])), keep)
            table[:, 1] = pos[:-1]
            part["page_keys"] = keys

    mapping = np.full(len(f), -1, dtype=np.int64)
    mapping[idx] = np.arange(len(ids))
    part["pages"][:, 0] = mapping[part["pages"][:, 0]]
    extra = ("own_pool",) if "own_pool" in obs else ()
    for name in (*_FRAME_TABLES, *extra, *_TOKEN_TABLES):
        table = obs[name]
        if not len(table):
            part[name] = table
            continue
        frame = name in _FRAME_TABLES or name == "own_pool"
        owner = table[:, 0] if frame else np.searchsorted(f[:, 3], table[:, 0], side="right") - 1
        target = mapping[owner]
        keep = target >= 0
        sub = table[keep]
        if frame:
            sub[:, 0] = target[keep]
        else:
            delta = frames[target[keep], 3].astype(np.int64) - f[owner[keep], 3].astype(np.int64)
            sub[:, 0] += delta.astype(sub.dtype)
        part[name] = sub

    def csr(src, ids):
        symbols, offsets, keep = select(src["symbols"], src["offsets"].astype(np.int64), ids)
        return {"symbols": symbols, "offsets": offsets.astype(np.uint64)}, keep

    offsets = wave["sequence_offsets"].astype(np.int64)
    _, seq_offsets, paths = select(np.arange(offsets[-1]), offsets, idx)
    seq, symbols = csr(wave["sequences"], paths)
    masks, _ = csr(wave["masks"], symbols)
    return {
        "rows": [wave["rows"][j] for j in ids],
        "observation": part,
        "sequences": seq,
        "sequence_offsets": seq_offsets.astype(np.uint64),
        "masks": masks,
    }


@dataclass
class WaveCache:
    """保存单次搜索中的网络结果，按叶行计数，绝不共享树统计量

    Attributes:
        version: 冻结资产、模型与推理精度版本。
        enabled: 显式启用时才建键和复用。
        entries: 本次搜索内已完整求值的映射表。
        rows: 收到的叶请求数。
        waves: 推理波次。
        bypass: 无法安全缓存的旁路行数。
        adaptive: 根据近期严格命中统计，暂停低复用波的建键。
        cold: 因预估收益低而直接完整求值的枚举行数。
        native: 显式开启时由隔离扩展构造枚举行的完整字节键。
        buffers: 仅在显式加速时复用本次搜索内部的传输区。
        profile: 单独的同步诊断波记录，正式墙钟计时关闭。
        same: 同一波去重行数。
        previous: 跨波复用行数。
        skipped: 无需执行网络的波数。
        key_ns: 建键和查表纳秒数。
        compact_ns: 重组和回复重绑纳秒数。
        forward_ns: 从输入适配到 GPU 同步回写的纳秒数。
    """

    version: tuple
    enabled: bool = False
    entries: dict = field(default_factory=dict)
    rows: int = 0
    waves: int = 0
    bypass: int = 0
    same: int = 0
    previous: int = 0
    skipped: int = 0
    key_ns: int = 0
    compact_ns: int = 0
    forward_ns: int = 0
    adaptive: bool = False
    cold: int = 0
    native: object | None = None
    buffers: object | None = None
    profile: list | None = None
    _recent: deque = field(default_factory=lambda: deque(maxlen=8))

    def _evaluate(self, model, search, wave):
        args = {}
        if self.buffers is not None:
            args["buffers"] = self.buffers
        if self.profile is not None:
            args["timings"] = {}
        start = perf_counter_ns()
        try:
            return evaluate_mcts_wave(model, search, wave, stable_beam=True, **args)
        finally:
            elapsed = perf_counter_ns() - start
            self.forward_ns += elapsed
            if self.profile is not None:
                types = {r[2] for r in wave["rows"]}
                self.profile.append(
                    dict(
                        wave=self.waves,
                        kind=next(iter(types)) if len(types) == 1 else "mixed",
                        forwarded=len(wave["rows"]),
                        total_us=elapsed / 1000,
                        host_us=elapsed / 1000 - sum(args["timings"].values()),
                        **args["timings"],
                    )
                )

    def evaluate(self, model, search, wave):
        """对已知掩码按严格视角去重，对动态掩码和保护波整体旁路

        Args:
            model: 同版本的冻结模型。
            search: 保留各槽、世界和树独立状态的原生搜索器。
            wave: observe_leaves 返回的当前波次。

        Returns:
            按原叶行顺序重绑的响应。
        """
        rows = wave["rows"]
        self.rows += len(rows)
        self.waves += 1
        if not self.enabled:
            return self._evaluate(model, search, wave)
        if wave["protected_offsets"][-1] or any(r[2] != "enumerate" for r in rows):
            self.bypass += len(rows)
            return self._evaluate(model, search, wave)
        start = perf_counter_ns()
        # 小批次固定成本主导。暂停期每四波重测，任何旁路均完整推理，不使用近似键。
        if self.adaptive and len(self._recent) == 8 and self.waves % 4:
            hits, seen = zip(*self._recent, strict=True)
            if sum(hits) * 5 < sum(seen) * 2:
                self.cold += len(rows)
                self.key_ns += perf_counter_ns() - start
                return self._evaluate(model, search, wave)
        if self.native is None:
            keys = _keys(wave, self.version)
        else:
            keys = [(self.version, payload) for payload in self.native(wave)]
        missing = {}
        for i, key in enumerate(keys):
            if key in self.entries:
                self.previous += 1
            elif key in missing:
                self.same += 1
            else:
                missing[key] = i
        if self.adaptive:
            self._recent.append((len(rows) - len(missing), len(rows)))
        self.key_ns += perf_counter_ns() - start
        if missing:
            start = perf_counter_ns()
            reduced = wave if len(missing) == len(rows) else _compact(wave, list(missing.values()))
            self.compact_ns += perf_counter_ns() - start
            replies = self._evaluate(model, search, reduced)
            start = perf_counter_ns()
            for key, reply in zip(missing, replies, strict=True):
                self.entries[key] = reply[2], reply[3]
        else:
            start = perf_counter_ns()
            self.skipped += 1
        out = [(r[0], r[1], *self.entries[k], []) for r, k in zip(rows, keys, strict=True)]
        self.compact_ns += perf_counter_ns() - start
        return out
