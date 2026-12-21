"""只在单次显式启用的搜索内复用相同视角的网络响应"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tcg_ai.common.feat4 import FEAT4_COLUMNS
from tcg_ai.common.inference.policy import _root_observation, evaluate_mcts_wave
from tcg_ai.common.training.rollout.trajectory import merge_observations, merge_paths

_TABLES = tuple(k for k in FEAT4_COLUMNS if k != "symbols")


def _slice_paths(csr, start, stop):
    offsets = csr["offsets"][start : stop + 1]
    return {"symbols": csr["symbols"][offsets[0] : offsets[-1]], "offsets": offsets - offsets[0]}


def _split(wave):
    n = len(wave["rows"])
    obs = wave["observation"]
    if set(obs) != {*_TABLES, "abi"}:
        raise ValueError("未知视角表，拒绝复用")
    # 只消除同波排版引入的全局偏移。保留席位、请求号、页布局、历史和实体局部指针。
    batch = {**obs, "slot_ids": np.arange(n)}
    seq = wave["sequences"]
    for i, row in enumerate(wave["rows"]):
        a, b = wave["sequence_offsets"][i : i + 2]
        lo, hi = seq["offsets"][a], seq["offsets"][b]
        frame = _root_observation(batch, i) if n > 1 else obs
        yield row, frame, _slice_paths(seq, a, b), _slice_paths(wave["masks"], lo, hi)


def _join(parts):
    rows, obs, seq, masks = zip(*parts, strict=True)
    if len(parts) == 1:
        world, actions, allowed = obs[0], seq[0], masks[0]
    else:
        world, actions, allowed = merge_observations(obs), merge_paths(seq), merge_paths(masks)
    return {
        "rows": rows,
        "observation": world,
        "sequence_offsets": np.cumsum([0, *(row[3] for row in rows)], dtype=np.uint64),
        "sequences": actions,
        "masks": allowed,
    }


def _bytes(array):
    return array.dtype.str, array.shape, array.tobytes()


def _key(version, part):
    row, obs, seq, mask = part
    # 字典命中仍做完整字节相等检查。元组中的顺序固定，覆盖 CSR 分段和所有 STOP。
    return (
        version,
        obs["abi"],
        row[2:4],
        tuple(_bytes(obs[name]) for name in _TABLES),
        _bytes(seq["offsets"]),
        _bytes(seq["symbols"]),
        _bytes(mask["offsets"]),
        _bytes(mask["symbols"]),
    )


@dataclass
class _Cache:
    version: str
    enabled: bool = False
    entries: dict = field(default_factory=dict)
    rows: int = 0
    waves: int = 0
    bypass: int = 0
    same: int = 0
    previous: int = 0
    skipped_waves: int = 0

    def evaluate(self, model, search, wave):
        """按原行序恢复每个叶请求的推理结果

        Args:
            model: 本次搜索冻结的公开网络。
            search: 对应的 Rust 搜索器。
            wave: 当前原生叶请求波。

        Returns:
            按槽号、叶号重新绑定的推理回复。
        """
        rows = wave["rows"]
        self.rows += len(rows)
        self.waves += 1
        if not self.enabled:
            return evaluate_mcts_wave(model, search, wave)
        # Beam 的逐步动态掩码没有预先交付。整波旁路，不能仅凭公开盘面相等猜测它。
        if any(r[2] != "enumerate" for r in rows) or wave["protected_offsets"][-1]:
            self.bypass += len(rows)
            return evaluate_mcts_wave(model, search, wave)

        keys = []
        missing = {}
        for part in _split(wave):
            key = _key(self.version, part)
            keys.append(key)
            if key in self.entries:
                self.previous += 1
            elif key in missing:
                self.same += 1
            else:
                missing[key] = part
        if missing:
            reduced = wave if len(missing) == len(rows) else _join(missing.values())
            replies = evaluate_mcts_wave(model, search, reduced)
            for key, reply in zip(missing, replies, strict=True):
                self.entries[key] = reply[2], reply[3]
        else:
            self.skipped_waves += 1
        return [(r[0], r[1], *self.entries[k], []) for r, k in zip(rows, keys, strict=True)]

    def stats(self):
        """获取含旁路行在内的缓存和实际前向计数

        Returns:
            原始波数、实际评估行数及两类命中计数。
        """
        return {
            "rows": self.rows,
            "waves": self.waves,
            "forward_rows": self.rows - self.previous - self.same,
            "bypass_rows": self.bypass,
            "same_wave_hits": self.same,
            "cross_wave_hits": self.previous,
            "skipped_waves": self.skipped_waves,
        }


def _check_keys(wave, version):
    """正逆拆拼必须保留全部视角张量，每个真实非空表或掩码的单字节变化都必须使键失效"""
    parts = list(_split(wave))
    restored = _join(parts)
    assert np.array_equal(wave["sequence_offsets"], restored["sequence_offsets"])
    for family in ("observation", "sequences", "masks"):
        for name, value in wave[family].items():
            assert np.array_equal(value, restored[family][name]), (family, name)
    part = parts[0]
    key = _key(version, part)
    assert _key(version + ".changed", part) != key
    mutations = []
    for j, group in enumerate(part[1:], 1):
        for name, value in group.items():
            if not isinstance(value, np.ndarray) or value.size == 0:
                continue
            changed = list(part)
            val = value.copy()
            val.flat[0] = int(val.flat[0]) ^ 1
            changed[j] = {**group, name: val}
            assert _key(version, changed) != key
            mutations.append(f"{j}.{name}")
    return mutations
