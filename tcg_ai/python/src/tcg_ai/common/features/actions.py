"""feat4 规范动作与前缀掩码的批量校验和张量化。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from tcg_ai.common.features.batch import WorldBatch
    from tcg_ai.common.models.encoder import EncodedWorld

PackedPaths = Mapping[str, np.ndarray]
WirePath = list[list[int]]
VERBS = 32
INTEGERS = 16


def _offsets(raw: np.ndarray, total: int, rows: int | None = None) -> np.ndarray:
    a = np.asarray(raw)
    if a.ndim != 1 or not len(a) or a.dtype.kind not in "iu" or (rows is not None and len(a) != rows + 1):
        raise ValueError("invalid CSR offset shape")
    a = a.astype(np.int64, copy=False)
    if a[0] or a[-1] != total or (a[1:] < a[:-1]).any():
        raise ValueError("invalid CSR extent")
    return a


@dataclass(frozen=True)
class WireLayout:
    """按请求验证指针，并在 CPU 端将三类符号压成连续候选轴

    Attributes:
        valid: 各帧的有效 Token 掩码。
        scope: 各帧的观察席和请求号。
    """

    valid: np.ndarray
    scope: np.ndarray

    @classmethod
    def from_world(cls, world: EncodedWorld | WorldBatch) -> WireLayout:
        """每批次仅取一次有效位置与席位作用域。"""
        if world.host_keys is not None:
            # 编码器尚在执行时即可校验 CPU 原生掩码，无需同步回读 GPU。
            keys = world.host_keys.numpy()
            return cls(np.arange(world.valid.shape[1]) < keys[:, 2:3], keys[:, :2])
        return cls(world.valid.cpu().numpy(), world.scope.cpu().numpy())

    @property
    def vocab(self) -> int:
        """返回动词、指针和整数的总宽度。"""
        return VERBS + self.valid.shape[1] + INTEGERS

    def _columns(self, symbols: np.ndarray, frames: np.ndarray) -> np.ndarray:
        if symbols.shape != (len(frames), 4) or symbols.dtype.kind not in "iu":
            raise ValueError("expected integral WirePath rows [kind, value, viewer, request]")
        kind, value, viewer, request = symbols.astype(np.int64, copy=False).T
        ptr = kind == 1
        n = self.valid.shape[1]
        if ((kind < 0) | (kind > 2) | (value < 0)).any() or (
            value >= np.where(ptr, n, np.where(kind == 0, VERBS, INTEGERS))
        ).any():
            raise ValueError("symbol out of range")
        if ((~ptr) & ((viewer != 0) | (request != 0))).any():
            raise ValueError("non-pointer must have zero scope")
        owner = frames[ptr]
        if not self.valid[owner, value[ptr]].all() or not np.array_equal(
            self.scope[owner].astype(np.int64, copy=False), symbols[ptr, 2:].astype(np.int64)
        ):
            raise ValueError("stale, padded or out-of-scope pointer")
        return value + np.where(ptr, VERBS, np.where(kind == 0, 0, VERBS + n))

    def masks(self, packed: PackedPaths, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回每个前缀的合法轴及扁平合法符号对应的行列。"""
        symbols = np.asarray(packed["symbols"])
        sizes = np.diff(_offsets(packed["offsets"], len(symbols), len(frames)))
        if (sizes == 0).any():
            raise ValueError("empty continuation mask")
        rows = np.repeat(np.arange(len(frames)), sizes)
        cols = self._columns(symbols, frames[rows])
        legal = np.zeros((len(frames), self.vocab), dtype=np.bool_)
        legal[rows, cols] = True
        if np.count_nonzero(legal) != len(cols):
            raise ValueError("duplicate legal symbol")
        return legal, rows, cols


@dataclass(frozen=True)
class ActionBatch:
    """用于一次并行解码的规范动作批次

    Attributes:
        frames: 各条路径所属帧。
        targets: 统一候选轴上的标签。
        valid: 每条路径的有效步骤。
        legal: 每步精确的合法符号掩码。
        aligned: 每帧恰有一条路径时，解码器可直接复用完整 KV。
    """

    frames: Tensor
    targets: Tensor
    valid: Tensor
    legal: Tensor
    aligned: bool = False

    @classmethod
    def pack(
        cls, world: EncodedWorld | WorldBatch, sequences: PackedPaths, sequence_offsets: np.ndarray, masks: PackedPaths
    ) -> ActionBatch:
        """将路径及逐符号掩码的两级 CSR 转为右侧补齐的批次。

        Args:
            world: 按原帧次序聚合的公开输入或表征。
            sequences: 全批次规范路径，包含每条路径最后的 STOP。
            sequence_offsets: 帧到路径的偏移，可包含没有教师强制路径的 Beam 行。
            masks: 每个标签位置的原生合法集合，依次包含所有 STOP 步。

        Returns:
            在世界表征所在设备上构造的稠密标签与掩码。

        Raises:
            ValueError: CSR 损坏、指针过期、标签不合法或 STOP 位置错误。
        """
        layout = WireLayout.from_world(world)
        symbols = np.asarray(sequences["symbols"])
        offsets = _offsets(sequences["offsets"], len(symbols))
        lengths = np.diff(offsets)
        if not len(lengths) or (lengths == 0).any():
            raise ValueError("expected nonempty complete paths")
        counts = np.diff(_offsets(sequence_offsets, len(lengths), len(layout.valid)))
        frames = np.repeat(np.arange(len(counts)), counts)
        path = np.repeat(np.arange(len(lengths)), lengths)
        step = np.arange(len(path)) - offsets[path]
        columns = layout._columns(symbols, frames[path])
        if not np.array_equal(columns == 0, step == lengths[path] - 1):
            raise ValueError("each sequence needs exactly one final STOP")
        flat, _, _ = layout.masks(masks, frames[path])
        if not flat[np.arange(len(path)), columns].all():
            raise ValueError("sequence label is outside the native mask")
        shape = (len(lengths), int(lengths.max()))
        targets = np.zeros(shape, dtype=np.int64)
        targets[path, step] = columns
        valid = np.arange(shape[1])[None, :] < lengths[:, None]
        legal = np.zeros((*shape, layout.vocab), dtype=np.bool_)
        # 补齐位置只开放 STOP，确保无全 -inf 的 softmax 行，且各损失严格为零。
        legal[..., 0] = ~valid
        legal[path, step] = flat
        tensors = (
            torch.from_numpy(x).to(world.valid.device, non_blocking=True) for x in (frames, targets, valid, legal)
        )
        return cls(*tensors, aligned=bool(np.all(counts == 1)))
