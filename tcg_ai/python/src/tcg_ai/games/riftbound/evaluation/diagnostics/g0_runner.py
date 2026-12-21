"""G0 的统一多根搜索入口，单根计时包含可选的原生首步提交"""

from __future__ import annotations

import hashlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.search.wave_buffers import WaveBuffers
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache import WaveCache
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import counted_tree


@lru_cache(maxsize=16)
def _sha(path, size, mtime):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _asset(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return _sha(path, stat.st_size, stat.st_mtime_ns)


def _metadata(ext, model, version, bf16):
    # 缓存作用域仅本次调用。显式版本含模型文件散列，另外绑定模型实例以防复用旧快照。
    return (
        version,
        id(model),
        _asset(local.DEFAULT_PACK_PATH),
        _asset(local.DEFAULT_EMB_PATH),
        _asset(ext.__file__),
        str(next(model.parameters()).dtype),
        "bf16" if bf16 else "native",
        "stable-beam-v1",
        str(torch.__version__),
    )


@torch.inference_mode()
def search(
    ext,
    model,
    pool,
    n,
    opts,
    worlds=16,
    seed=100,
    autocast=True,
    *,
    l1=False,
    version=None,
    guard_ms=0,
    submit=False,
    after=None,
    accelerated=False,
    profile=False,
    graphs=None,
):
    """使用同一个 GPU 波次循环完成原生搜索和独立的事后诊断

    Args:
        ext: 已校验隔离路径的本地扩展。
        model: 冻结公开网络。
        pool: 已还原局面的环境。
        n: 活动槽位数，计时基准使用一根。
        opts: 原生预算配置。默认保留内含的截止预留值。
        worlds: 每根采样的世界数。
        seed: 首槽搜索种子。
        autocast: 在 CUDA 上开启 BF16。
        l1: 显式开启严格视角缓存，搜索之间不复用。
        version: 当前权重文件 SHA-256。未传时对当前模型实例隔离。
        guard_ms: 正值覆盖原生选项中的投票预留毫秒数。
        submit: 是否在计时内实际提交每个原生首招。
        after: 计时结束后调用的诊断函数，接收搜索器、结果与逐槽树。
        accelerated: 显式开启单次搜索内的设备缓冲、枚举合并读回和原生 L1 键。
        profile: 按推理分段同步 CUDA，限独立诊断使用。
        graphs: 同一冻结模型和精度下预热的可选页编码执行图。

    Returns:
        逐槽结果列表和逐槽诊断树。account 是分槽计数，bench 是整批计时。

    Raises:
        ValueError: 模型未冻结至 eval 模式或原生叶行出现异常。
    """
    if model.training:
        raise ValueError("搜索要求 eval 模式")
    device = next(model.parameters()).device
    gpu = device.type == "cuda"
    options = dict(opts)
    if guard_ms:
        options["guard_ms"] = guard_ms
    meta = _metadata(ext, model, version, autocast and gpu) if l1 else ()
    calls = Counter()
    previous_graphs = graphs.counters.copy() if graphs is not None else None
    observe_ns = advance_ns = 0
    max_depth = max_pages = max_tokens = max_width = beam_rows = 0
    if gpu:
        torch.cuda.synchronize(device)
    started = perf_counter_ns()
    cache = WaveCache(
        meta,
        enabled=l1,
        adaptive=l1,
        native=ext.feat4_l1_keys if l1 and accelerated else None,
        buffers=WaveBuffers(graphs) if accelerated else None,
        profile=[] if profile else None,
    )
    s = ext.Feat4MctsBatchSearch(pool, list(range(n)), num_worlds=worlds, seed=seed, options=options)
    init_ns = perf_counter_ns() - started
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast and gpu):
        while not s.is_done():
            now = perf_counter_ns()
            wave = s.observe_leaves()
            observe_ns += perf_counter_ns() - now
            rows = wave["rows"]
            if not rows:
                if not s.is_done():
                    raise ValueError("搜索未结束但无可评估叶")
                break
            calls.update(row[0] for row in rows)
            max_depth = max(max_depth, max(row[4] for row in rows))
            max_width = max(max_width, max(row[3] for row in rows))
            beam_rows += sum(row[2] == "beam" for row in rows)
            frames = wave["observation"]["frames"]
            max_tokens = max(max_tokens, int(frames[:, 4].max()))
            max_pages = max(max_pages, int(frames[:, 9].max()))
            try:
                replies = cache.evaluate(model, s, wave)
            except ValueError as exc:
                if str(exc) != "search deadline reached" or not s.is_done():
                    raise
                break
            now = perf_counter_ns()
            s.apply_leaf_evaluations(replies)
            advance_ns += perf_counter_ns() - now
    now = perf_counter_ns()
    results = s.finish()
    finish_ns = perf_counter_ns() - now
    now = perf_counter_ns()
    if submit:
        actions = [(r["slot"], r["best_action"]) for r in results if r["best_action"] is not None]
        if actions:
            pool.step(actions)
    submit_ns = perf_counter_ns() - now
    if gpu:
        torch.cuda.synchronize(device)
    wall_ns = perf_counter_ns() - started
    stages = {
        "init": init_ns,
        "observe": observe_ns,
        "key": cache.key_ns,
        "compact": cache.compact_ns,
        "inference": cache.forward_ns,
        "apply": advance_ns,
        "finish": finish_ns,
        "submit": submit_ns,
    }
    stages["other"] = wall_ns - sum(stages.values())
    bench = {
        "batch": n,
        "wall_ms": wall_ns / 1e6,
        "stages_ms": {k: v / 1e6 for k, v in stages.items()},
        "rows": cache.rows,
        "waves": cache.waves,
        "same": cache.same,
        "previous": cache.previous,
        "bypass": cache.bypass,
        "cold": cache.cold,
        "skipped": cache.skipped,
        "forward_rows": cache.rows - cache.previous - cache.same,
        "max_depth": max_depth,
        "max_pages": max_pages,
        "max_tokens": max_tokens,
        "max_width": max_width,
        "beam_rows": beam_rows,
    }
    if cache.buffers is not None:
        bench["input_uploads"] = cache.buffers.worlds.transfers + cache.buffers.paths.transfers
        bench["input_allocations"] = cache.buffers.worlds.grows + cache.buffers.paths.grows
        bench["combined_reads"] = cache.buffers.reads
    if profile:
        bench["profile"] = cache.profile
    if graphs is not None:
        bench["graph_replays"] = graphs.counters["replay"] - previous_graphs["replay"]
        bench["graph_fallback"] = graphs.counters["fallback"] - previous_graphs["fallback"]
        for kind in ("ordered", "links", "shape", "layout", "edge_guard"):
            bench[f"graph_{kind}"] = graphs.counters[kind] - previous_graphs[kind]
    trees = dict(s.diagnostic_tree())
    for result in results:
        slot = result["slot"]
        result["bench"] = bench
        result["account"] = dict(
            **counted_tree(trees[slot]),
            evaluations=calls[slot],
            sims=result["completed_sims"],
            timeout=result["timed_out"],
            qsteps=result["quiescence_steps"],
            batch_s=wall_ns / 1e9,
        )
    if after is not None:
        after(s, results, trees)
    return results, trees
