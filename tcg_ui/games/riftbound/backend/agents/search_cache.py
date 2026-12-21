"""复用与当前 feat4 同源的精确缓存，图捕获只接受实际公开根的形状。"""

from __future__ import annotations

import hashlib
import logging
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from tcg_ai.common.search.feat4 import TransitionSearchUnavailable

_LOG = logging.getLogger(__name__)


def _same_inputs(left, right):
    """逐项核对编码、掩码和过渡特征，任何差异都重新推理。"""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_inputs(v, right[k]) for k, v in left.items())
    return np.array_equal(left, right)


def _matches_root(batch, wave):
    """仅复用同一请求、同一席位的完整枚举根，绝不复用模拟世界的叶子。"""
    if len(wave["rows"]) != 1:
        return False
    slot, _, kind, width, depth, world = wave["rows"][0]
    if (slot, kind, depth, world) != (0, "enumerate", 0, None):
        return False
    if width != batch["frame_offsets"][-1] or not np.array_equal(wave["sequence_offsets"], batch["frame_offsets"]):
        return False
    # 原生搜索用 rows 标识槽，单帧观测在 observation 中另带 slot_ids。
    obs = dict(batch["observation"])
    if "slot_ids" not in wave["observation"] and not np.array_equal(obs.pop("slot_ids", None), [slot]):
        return False
    return _same_inputs(obs, wave["observation"]) and all(
        _same_inputs(batch.get(key), wave.get(key)) for key in ("sequences", "masks", "transition_feat", "trans_valid")
    )


@lru_cache(maxsize=32)
def _digest(path, _size, _mtime_ns):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _asset(path):
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    return _digest(resolved, stat.st_size, stat.st_mtime_ns)


def _new_cache(runtime, model, path, buffers, bf16):
    # WaveCache 仅按观察与合法掩码建键且不保留 transition_feat，含重排旁路的模型直走完整波评估。
    if getattr(getattr(model, "config", None), "transition_dim", 0):
        return None
    native = getattr(runtime._bridge, "feat4_l1_keys", None)
    if native is None:
        return None
    cfg = runtime._cfg
    import torch

    from tcg_ai.common.bridge import bridge_path
    from tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache import WaveCache

    version = (
        _asset(path),
        id(model),
        _asset(cfg.pack_path),
        runtime._emb_sha,
        _asset(bridge_path(runtime._bridge)),
        str(next(model.parameters()).dtype),
        "bf16" if bf16 else "native",
        "stable-beam-v1",
        str(torch.__version__),
    )
    # 缓冲区仅复用内存，每个请求重新建 entries，不跨盘、跨玩家或跨模型共享树和输出。
    return WaveCache(version, enabled=True, adaptive=True, native=native, buffers=buffers)


def _prepare_buffers(adapter, model, batch, worlds, device):
    from tcg_ai.common.search.wave_buffers import WaveBuffers

    if adapter._wave_buffers is None:
        adapter._wave_buffers = WaveBuffers()
    buffers = adapter._wave_buffers
    enabled = os.environ.get("RIFTBOUND_WORKBENCH_CUDA_GRAPHS") == "1"
    if not enabled or device.type != "cuda" or model.config.use_deck_summary:
        buffers.graphs = None
        adapter._warm_shapes.clear()
        return buffers, 0.0
    import torch

    # 调度器可能将连续请求放到不同 CUDA 流上。页图只在捕获它的执行流上有效。
    stream = torch.cuda.current_stream(device)
    if getattr(adapter, "_graph_stream", None) != stream:
        adapter._graph_stream = stream
        buffers.graphs = None
        adapter._warm_shapes.clear()
    if len(batch.groups) != 1 or len(batch.groups[0].valid) != 1 or len(batch.groups[0].links):
        return buffers, 0.0
    group = batch.groups[0]
    key = (worlds, group.valid.shape[1])
    if key in adapter._warm_shapes:
        return buffers, 0.0
    adapter._warm_shapes.add(key)
    start = perf_counter()
    try:
        from tcg_ai.common.search.wave_graph import GroupGraphs

        if buffers.graphs is None:
            buffers.graphs = GroupGraphs(model)
        # capture 会逐值校验 BF16 eager 和 replay，只有精确相同的形状才加入可复用表。
        # 有序边、多页、未捕获的 batch 大小均由 GroupGraphs 的原路径处理。
        buffers.graphs.capture(group, worlds)
    except (ImportError, ValueError, RuntimeError) as exc:
        _LOG.warning("CUDA 图预热失败，保留普通前向：%s", exc)
        buffers.graphs = None
    return buffers, round((perf_counter() - start) * 1000, 3)


def _start_search(factory, pool, worlds, seed, options, started, *, enable_transition=False):
    elapsed = int((perf_counter() - started) * 1e6)
    extra = {"enable_transition": True} if enable_transition else {}
    try:
        return factory(pool, [0], num_worlds=worlds, seed=seed, options=options, elapsed_us=elapsed, **extra), ""
    except (ValueError, TypeError) as exc:
        message = str(exc)
        extra_rejected = (
            isinstance(exc, TypeError) and "unexpected keyword" in message and "enable_transition" in message
        )
        if (
            "unknown V4 budget parameter" not in message
            and "elapsed_us" not in message
            and not (enable_transition and extra_rejected)
        ):
            raise
        if enable_transition:
            raise TransitionSearchUnavailable("内核不支持当前重排搜索参数，保留模型策略") from exc
    # 旧版无法接收 elapsed_us，由适配器先扣除前置耗时。
    remaining = max(1, options["deadline_ms"] - int((perf_counter() - started) * 1000))
    basic = {"sims_per_world": options["sims_per_world"], "quiescence_depth": 2, "deadline_ms": remaining}
    return factory(pool, [0], num_worlds=worlds, seed=seed, options=basic), "当前内核缺少扩展搜索参数，使用旧版 PUCT"
