"""feat4 环境动作枚举与逐波模型推理。"""

from __future__ import annotations

from functools import partial
from itertools import pairwise
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from .batch import adapt_batch
from .decoder import beam_search

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from .model import V4Model

_Packed = dict[str, np.ndarray]
_Reply = tuple[int, int, float, list[float], list[list[list[int]]]]


def enumerate_actions(pool: Any, observation: dict, *, limit: int = 4096) -> tuple[_Packed, np.ndarray, _Packed]:
    """枚举当前活动帧的完整动作并一次批查对应的原生前缀掩码

    Args:
        pool: 保持在该观察位置的 Feat4EnvPool。
        observation: pool.observe() 的结果，按 slot_ids 顺序寻址。
        limit: 每帧允许枚举的最大叶数。

    Returns:
        可直接传给解码器的序列 CSR、帧到序列的偏移、逐符号掩码 CSR。

    Raises:
        ValueError: 没有活动帧、缺少合法动作或枚举被截断。
    """
    parts = []
    frame_offsets = [0]
    path_offsets = [0]
    queries = []
    for slot in observation["slot_ids"].tolist():
        paths = pool.legal_sequences(slot, limit)
        if not paths["exhaustive"]:
            raise ValueError(f"slot {slot}: action enumeration exceeded {limit} leaves")
        if len(paths["offsets"]) < 2:
            raise ValueError(f"slot {slot}: no complete action")
        parts.append(paths["symbols"])
        frame_offsets.append(frame_offsets[-1] + len(paths["offsets"]) - 1)
        for start, end in pairwise(paths["offsets"]):
            path = paths["symbols"][start:end].tolist()
            path_offsets.append(path_offsets[-1] + len(path))
            queries.extend((slot, path[:k]) for k in range(len(path)))
    if not parts:
        raise ValueError("no active frame")
    sequences = {"symbols": np.concatenate(parts), "offsets": np.asarray(path_offsets, dtype=np.uint64)}
    return sequences, np.asarray(frame_offsets, dtype=np.uint64), pool.prefix_masks(queries)


@torch.inference_mode()
def evaluate_mcts_wave(
    model: V4Model,
    search: Any,
    wave: dict | None = None,
    *,
    columns: Mapping[str, Sequence[str]] | None = None,
    paged: bool = True,
    timings: dict[str, int] | None = None,
) -> list[_Reply]:
    """用同一次公开编码评估多根、多世界的一波叶子

    Args:
        model: 处于评估模式的 V4 公开网络。
        search: 持有当前波次的 Feat4MctsBatchSearch。
        wave: 可选的 observe_leaves() 原始结果，省略时自行读取一次。
        columns: 真实扩展的 FEAT4_COLUMNS 列契约。
        paged: 溢出帧是否按归属页编码。
        timings: 可选的分项微秒累计表，仅在要求计时时同步 CUDA。

    Returns:
        按原有行序交给 search.apply_leaf_evaluations 的回复列表。
        每行包含槽号、叶号、行动席价值、原始联合对数概率和仅 Beam 回传的完整路径。

    Raises:
        ValueError: Rust 行类型未知或返回动作数与请求不一致。
    """
    if wave is None:
        wave = search.observe_leaves()
    rows = wave["rows"]
    if not rows:
        return []
    device = next(model.parameters()).device

    def mark(name):
        nonlocal started
        if timings is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = perf_counter_ns()
            timings[name] = timings.get(name, 0) + (now - started) // 1000
            started = now

    started = perf_counter_ns() if timings is not None else 0
    batch = adapt_batch(wave["observation"], columns=columns, device=device, paged=paged, config=model.config)
    mark("pack_h2d_us")
    encoded = model.encode(batch)
    mark("encoder_us")
    offsets = wave["sequence_offsets"]
    # Beam 行的序列区间为空，其他行（包括单独补算的受保护动作）共享一次并行前向。
    teacher = []
    if offsets[-1]:
        scores = model.decoder.score_sequences(encoded, wave["sequences"], offsets, wave["masks"])
        teacher = scores.log_pi.tolist()
        mark("teacher_forcing_us")
    replies = []
    values = encoded.value.tolist()
    for i, (slot, leaf_id, kind, width, _, _) in enumerate(rows):
        if kind == "beam":
            started = perf_counter_ns() if timings is not None else 0
            single = encoded.select(torch.tensor([i], device=device))
            mask_fn = partial(search.prefix_masks, slot, leaf_id)
            candidates = beam_search(model.decoder, single, mask_fn, width)
            mark("beam_us")
            paths = [path for path, _ in candidates]
            log_pi = [score for _, score in candidates]
        elif kind in ("enumerate", "protected"):
            paths = []
            log_pi = teacher[offsets[i] : offsets[i + 1]]
        else:
            raise ValueError(f"unknown feat4 evaluation kind {kind!r}")
        if len(log_pi) != width:
            raise ValueError(f"slot {slot}, leaf {leaf_id}: expected {width} actions, received {len(log_pi)}")
        replies.append((slot, leaf_id, values[i], log_pi, paths))
    return replies
