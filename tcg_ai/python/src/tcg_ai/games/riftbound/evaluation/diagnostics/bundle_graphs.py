"""构造冻结编码器图，用真实枚举根逐值验证公开价值与每条路径概率"""

import gc
from time import perf_counter

import numpy as np
import torch

from tcg_ai.common.features.batch import adapt_batch
from tcg_ai.common.inference.policy import evaluate_mcts_wave
from tcg_ai.common.search.wave_buffers import WaveBuffers
from tcg_ai.common.search.wave_graph import GroupGraphs
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_bench import _restore
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import environment
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_options import bundle_options


def _sample(ext, model, roots):
    out = {}
    for root in roots:
        if root["kind"] not in ("fixture", "large"):
            continue
        pool = environment(ext, root, True)
        _restore(pool, root)
        search = ext.Feat4MctsBatchSearch(
            pool, [0], num_worlds=16, seed=100, options=bundle_options("G0-Full", 1, 200_000)
        )
        wave = search.observe_leaves()
        if wave["rows"][0][2] != "enumerate":
            continue
        group = adapt_batch(wave["observation"], config=model.config, device="cuda").groups[0]
        if not len(group.links):
            out.setdefault(group.valid.size(1), (group, wave))
    if 64 not in out:
        raise ValueError("缺少单页无有序边的枚举夹具")
    return out


def _cases(wave, ordered):
    yield wave
    if ordered:
        obs = wave["observation"]
        n = int(obs["frames"][0, 4])
        for k in (1, 3, 4, 5, 2):
            rel = obs["rel_bitmask_u16"].copy()
            matrix = rel[: n * n].reshape(n, n)
            edges = np.array([[0, 3, 1, j, 4 + j] for j in range(k)], dtype=np.int64)
            matrix[3, 4 : 4 + k] |= 64
            matrix[4 : 4 + k, 3] |= 128
            if k == 2:
                edges[1, 4] = 4
            yield {**wave, "observation": {**obs, "ordered_targets": edges, "rel_bitmask_u16": rel}}


def _verify(graphs, model, samples, ordered):
    delta = [0.0, 0.0]
    calls = graphs.counters["replay"]
    for wave in (w for _, original in samples.values() for w in _cases(original, ordered)):
        # 校验重新写入而非仅重放捕获帧，保持所有合法指针、动作和掩码不变。
        players = wave["observation"]["global_player"].copy()
        players[0, 1] += 1
        wave = {**wave, "observation": {**wave["observation"], "global_player": players}}
        ref = evaluate_mcts_wave(model, None, wave, stable_beam=True)
        optimized = evaluate_mcts_wave(model, None, wave, stable_beam=True, buffers=WaveBuffers(graphs))
        for a, b in zip(ref, optimized, strict=True):
            assert a[:2] == b[:2] and a[4] == b[4]
            delta[0] = max(delta[0], abs(a[2] - b[2]))
            delta[1] = max(delta[1], max(abs(np.subtract(a[3], b[3]))))
    assert graphs.counters["replay"] > calls and delta == [0.0, 0.0]
    if ordered:
        assert graphs.counters["ordered"] >= 3 and graphs.counters["edge_guard"] >= 1
    return delta


@torch.inference_mode()
def prepare_graphs(ext, model, roots, *, ordered=False):
    """显式预热和校验，仅在单流独占正式计时前调用

    Args:
        ext: 隔离扩展。
        model: 冻结的 CUDA 推理模型。
        roots: 真实公开局面，用于获取实际张量布局。
        ordered: 同时准备带有序边掩码的执行图。

    Returns:
        可复用的页编码器执行图，以及预热时间、显存、精度和形状验证记录。
    """
    started = perf_counter()
    samples = _sample(ext, model, roots)
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fp = GroupGraphs(model, ordered=ordered)
    for group, _ in samples.values():
        fp.capture(group, 1)
        if ordered:
            fp.capture(group, 1, ordered=True)
    record = {"fp32_delta": _verify(fp, model, samples, ordered), "fp32_calls": fp.counters}
    del fp
    gc.collect()
    graphs = GroupGraphs(model, ordered=ordered)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for group, _ in samples.values():
            for size in range(1, 17):
                graphs.capture(group, size)
                if ordered:
                    graphs.capture(group, size, ordered=True)
        record["bf16_delta"] = _verify(graphs, model, samples, ordered)
        record["bf16_calls"] = graphs.counters.copy()
    torch.cuda.synchronize()
    record.update(
        cold_seconds=perf_counter() - started,
        allocated_before=before,
        allocated_after=torch.cuda.memory_allocated(),
        peak_allocated=torch.cuda.max_memory_allocated(),
        buckets=sorted(samples),
        group_delta=graphs.errors,
    )
    return graphs, record
