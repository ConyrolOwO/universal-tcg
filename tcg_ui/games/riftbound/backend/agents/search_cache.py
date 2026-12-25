"""复用与当前 feat4 同源的精确缓存，支持 trans28 摘要键与动态闭表假设启动。"""

from __future__ import annotations

import hashlib
import logging
import os
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from time import perf_counter, perf_counter_ns
from typing import Any

import numpy as np

from tcg_ai.common.search.feat4 import EmptySearchWave, TransitionSearchUnavailable

_LOG = logging.getLogger(__name__)


class ClosedSearchUnavailable(TransitionSearchUnavailable):
    """当前原生桥尚不支持 `hypothesis_specs` 闭表动态假设参数。"""


def _same_inputs(left: Any, right: Any) -> bool:
    """逐项核对编码、掩码和过渡特征，任何差异都重新推理。"""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_inputs(v, right[k]) for k, v in left.items())
    return np.array_equal(left, right)


def _matches_root(batch: dict[str, Any], wave: dict[str, Any]) -> bool:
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
def _digest(path: Path, _size: int, _mtime_ns: int) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _asset(path: Path | str) -> str:
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    return _digest(resolved, stat.st_size, stat.st_mtime_ns)


def _transition_digests(wave: dict[str, Any]) -> list[tuple[bool, tuple[int, ...], str, bytes]]:
    """为当前波的每一叶行生成 `trans_valid` 与 `transition_feat` 的精确字节摘要。"""
    n_rows = len(wave["rows"])
    trans_valid = wave.get("trans_valid")
    trans_feat = wave.get("transition_feat")
    if trans_valid is None or trans_feat is None:
        return [(False, (), "", b"")] * n_rows
    valid_arr = np.asarray(trans_valid, dtype=bool)
    feat_arr = np.asarray(trans_feat)
    seq_offsets = np.asarray(wave["sequence_offsets"], dtype=np.int64)
    out: list[tuple[bool, tuple[int, ...], str, bytes]] = []
    for i in range(n_rows):
        is_valid = bool(valid_arr[i]) if i < len(valid_arr) else False
        if not is_valid:
            out.append((False, (), feat_arr.dtype.str, b""))
            continue
        lo, hi = int(seq_offsets[i]), int(seq_offsets[i + 1])
        chunk = np.ascontiguousarray(feat_arr[lo:hi])
        digest = hashlib.blake2b(chunk.tobytes(), digest_size=16).digest()
        out.append((True, tuple(chunk.shape), chunk.dtype.str, digest))
    return out


def _compact_with_transition(wave: dict[str, Any], ids: list[int]) -> dict[str, Any]:
    """压缩部分命中的波次，同时对齐裁剪 `transition_feat` 与 `trans_valid`。"""
    from tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache import _compact

    reduced = _compact(wave, ids)
    if "trans_valid" in wave and wave["trans_valid"] is not None:
        reduced["trans_valid"] = np.asarray(wave["trans_valid"])[ids]
    if "transition_feat" in wave and wave["transition_feat"] is not None:
        feat = np.asarray(wave["transition_feat"])
        offsets = np.asarray(wave["sequence_offsets"], dtype=np.int64)
        slices = [feat[int(offsets[i]) : int(offsets[i + 1])] for i in ids]
        if slices:
            reduced["transition_feat"] = np.concatenate(slices, axis=0)
        else:
            reduced["transition_feat"] = feat[:0]
    return reduced


@dataclass
class TransitionWaveCache:
    """支持 `trans28.v1` 重排特征的精确单次搜索 L1 叶缓存。

    在原生观测与掩码键的基础上额外纳入 `(trans_valid, transition_feat)` 摘要，
    任一过渡特征位或有效位发生变化必然未命中，绝不发生跨状态误复用。

    Attributes:
        version: 冻结资产、模型与精度版本号。
        enabled: 是否启用缓存查找。
        adaptive: 是否根据近期命中率自适应暂停低收益波建键。
        native: 原生字节键构造器（`feat4_l1_keys`）；为空时退回 Python 精确键。
        buffers: 可选复用传输缓冲区。
    """

    version: tuple[Any, ...]
    enabled: bool = True
    adaptive: bool = True
    native: Any = None
    buffers: Any = None
    entries: dict[Any, tuple[Any, Any]] = field(default_factory=dict)
    rows: int = 0
    waves: int = 0
    bypass: int = 0
    same: int = 0
    previous: int = 0
    skipped: int = 0
    cold: int = 0
    key_ns: int = 0
    compact_ns: int = 0
    forward_ns: int = 0
    _recent: deque[tuple[int, int]] = field(default_factory=lambda: deque(maxlen=8))

    def _base_keys(self, wave: dict[str, Any]) -> list[Any]:
        if self.native is not None:
            return list(self.native(wave))
        from tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache import _keys

        return _keys(wave, self.version)

    def _keys_with_transition(self, wave: dict[str, Any]) -> list[Any]:
        base = self._base_keys(wave)
        trans = _transition_digests(wave)
        return [(self.version, b, t) for b, t in zip(base, trans, strict=True)]

    def _evaluate(self, model: Any, search: Any, wave: dict[str, Any], *, stable_beam: bool = True) -> list[Any]:
        from tcg_ai.common.inference.policy import evaluate_mcts_wave

        kwargs: dict[str, Any] = {"stable_beam": stable_beam}
        if self.buffers is not None:
            kwargs["buffers"] = self.buffers
        start = perf_counter_ns()
        try:
            return evaluate_mcts_wave(model, search, wave, **kwargs)
        finally:
            self.forward_ns += perf_counter_ns() - start

    def evaluate(self, model: Any, search: Any, wave: dict[str, Any], *, stable_beam: bool = True) -> list[Any]:
        """对完整枚举叶行执行含 `trans28` 摘要的严格去重，非枚举/保护波整体旁路。"""
        rows = wave["rows"]
        self.rows += len(rows)
        self.waves += 1
        if not self.enabled:
            return self._evaluate(model, search, wave, stable_beam=stable_beam)
        protected = wave.get("protected_offsets")
        if (protected is not None and len(protected) and protected[-1]) or any(r[2] != "enumerate" for r in rows):
            self.bypass += len(rows)
            return self._evaluate(model, search, wave, stable_beam=stable_beam)

        start = perf_counter_ns()
        if self.adaptive and len(self._recent) == 8 and self.waves % 4:
            hits, seen = zip(*self._recent, strict=True)
            if sum(hits) * 5 < sum(seen) * 2:
                self.cold += len(rows)
                self.key_ns += perf_counter_ns() - start
                return self._evaluate(model, search, wave, stable_beam=stable_beam)

        keys = self._keys_with_transition(wave)
        missing: dict[Any, int] = {}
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
            reduced = wave if len(missing) == len(rows) else _compact_with_transition(wave, list(missing.values()))
            self.compact_ns += perf_counter_ns() - start
            replies = self._evaluate(model, search, reduced, stable_beam=stable_beam)
            start = perf_counter_ns()
            for key, reply in zip(missing, replies, strict=True):
                self.entries[key] = (reply[2], reply[3])
        else:
            start = perf_counter_ns()
            self.skipped += 1
        out = [(r[0], r[1], *self.entries[k], []) for r, k in zip(rows, keys, strict=True)]
        self.compact_ns += perf_counter_ns() - start
        return out


def _new_cache(runtime: Any, model: Any, path: Path | str, buffers: Any, bf16: bool) -> Any:
    """为单次搜索创建精确 L1 叶缓存；支持带 `trans28` 重排头的模型。"""
    native = getattr(runtime._bridge, "feat4_l1_keys", None)
    use_transition = bool(getattr(getattr(model, "config", None), "transition_dim", 0))
    if (native is None and not use_transition) or not getattr(runtime._bridge, "__file__", None):
        return None
    cfg = runtime._cfg
    import torch

    from tcg_ai.common.bridge import bridge_path

    version = (
        _asset(path),
        id(model),
        _asset(cfg.pack_path),
        runtime._emb_sha,
        _asset(bridge_path(runtime._bridge)),
        str(next(model.parameters()).dtype),
        "bf16" if bf16 else "native",
        "stable-beam-trans-v2" if use_transition else "stable-beam-v1",
        str(torch.__version__),
    )
    if use_transition:
        return TransitionWaveCache(version, enabled=True, adaptive=True, native=native, buffers=buffers)

    from tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache import WaveCache

    # 缓冲区仅复用内存，每个请求重新建 entries，不跨盘、跨玩家或跨模型共享树和输出。
    return WaveCache(version, enabled=True, adaptive=True, native=native, buffers=buffers)


def run_search_cached(
    model: Any,
    search: Any,
    *,
    stable_beam: bool = True,
    buffers: Any = None,
    cache: Any = None,
    root_reply: Any = None,
    check_cancel: Any = None,
) -> tuple[list[dict[str, Any]], bool, bool]:
    """驱动原生多世界搜索，支持 `TransitionWaveCache` 与标准 `run_search`。

    Args:
        model: 冻结 `V4Model`。
        search: 原生 `Feat4MctsBatchSearch` 实例。
        stable_beam: 是否启用稳定束搜索。
        buffers: 可选复用传输缓冲。
        cache: 可选 `WaveCache` 或 `TransitionWaveCache`。
        root_reply: 可选的公开根复用回调。
        check_cancel: 可选取消检查回调。

    Returns:
        `(results, root_reused, root_transition)` 三元组。

    Raises:
        EmptySearchWave: 搜索未结束却返回空叶波。
    """
    if not isinstance(cache, TransitionWaveCache):
        from tcg_ai.common.search.feat4 import run_search

        return run_search(
            model,
            search,
            stable_beam=stable_beam,
            buffers=buffers,
            cache=cache,
            root_reply=root_reply,
            check_cancel=check_cancel,
        )

    from tcg_ai.common.inference.policy import evaluate_mcts_wave

    use_transition = bool(model.config.transition_dim)
    root_reused = False
    root_transition = False
    first_wave = True
    while not search.is_done():
        if check_cancel is not None:
            check_cancel()
        wave = search.observe_leaves()
        if not wave["rows"]:
            if not search.is_done():
                raise EmptySearchWave("MCTS 搜索尚未结束但返回了空叶波")
            break
        if use_transition and ("transition_feat" not in wave or "trans_valid" not in wave):
            raise TransitionSearchUnavailable("搜索内核未提供重排特征，保留模型策略")
        replies = None
        if first_wave:
            first_wave = False
            root_transition = bool(use_transition and wave["rows"][0][2] == "enumerate" and wave["trans_valid"][0])
            if root_reply is not None:
                replies = root_reply(wave)
                root_reused = replies is not None
        try:
            if replies is None:
                if cache is not None:
                    replies = cache.evaluate(model, search, wave, stable_beam=stable_beam)
                else:
                    kwargs: dict[str, Any] = {"stable_beam": stable_beam}
                    if buffers is not None:
                        kwargs["buffers"] = buffers
                    replies = evaluate_mcts_wave(model, search, wave, **kwargs)
        except ValueError as exc:
            if str(exc) != "search deadline reached" or not search.is_done():
                raise
            break
        if check_cancel is not None:
            check_cancel()
        search.apply_leaf_evaluations(replies)
    return search.finish(), root_reused, root_transition


def _prepare_buffers(adapter: Any, model: Any, batch: Any, worlds: int, device: Any) -> tuple[Any, float]:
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


def _start_search(
    factory: Any,
    pool: Any,
    worlds: int,
    seed: int,
    options: dict[str, Any],
    started: float,
    *,
    enable_transition: bool = False,
    hypothesis_specs: list[str] | None = None,
    weights: list[float] | None = None,
) -> tuple[Any, str]:
    """启动原生多世界搜索，兼容 `enable_transition` 与闭表 `hypothesis_specs` 优雅降级。"""
    elapsed = int((perf_counter() - started) * 1e6)
    extra: dict[str, Any] = {}
    if enable_transition:
        extra["enable_transition"] = True
    if hypothesis_specs is not None:
        extra["hypothesis_specs"] = [hypothesis_specs]
    if weights is not None:
        extra["weights"] = [weights]
    try:
        return factory(pool, [0], num_worlds=worlds, seed=seed, options=options, elapsed_us=elapsed, **extra), ""
    except (ValueError, TypeError) as exc:
        message = str(exc)
        if hypothesis_specs is not None and isinstance(exc, TypeError) and "hypothesis_specs" in message:
            raise ClosedSearchUnavailable("闭表多世界搜索等待原生桥更新支持 hypothesis_specs，已回退 M1 直选") from exc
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
        if hypothesis_specs is not None:
            raise ClosedSearchUnavailable("闭表多世界搜索等待原生桥支持扩展参数，已回退 M1 直选") from exc
    # 旧版无法接收 elapsed_us，由适配器先扣除前置耗时。
    remaining = max(1, options["deadline_ms"] - int((perf_counter() - started) * 1000))
    basic = {"sims_per_world": options["sims_per_world"], "quiescence_depth": 2, "deadline_ms": remaining}
    return factory(pool, [0], num_worlds=worlds, seed=seed, options=basic), "当前内核缺少扩展搜索参数，使用旧版 PUCT"
