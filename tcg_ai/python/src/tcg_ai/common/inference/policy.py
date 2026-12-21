"""feat4 环境动作枚举与逐波模型推理。"""

from __future__ import annotations

import random
import sys
from functools import lru_cache, partial
from itertools import pairwise
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from tcg_ai.common.bridge import REQUIRED_CAPABILITIES, load_bridge, validate_capabilities
from tcg_ai.common.features.batch import _tables, adapt_batch
from tcg_ai.common.models.decoder import beam_search

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from tcg_ai.common.models.belief_net import BeliefNet
    from tcg_ai.common.models.policy import V4Model
    from tcg_ai.common.search.wave_buffers import WaveBuffers

_Packed = dict[str, np.ndarray]
_Reply = tuple[int, int, float, list[float], list[list[list[int]]]]


def transition_inputs(model: V4Model, batch: dict) -> dict:
    """按当前控制器提取重排输入，异构换席时不给旧策略传入旁路

    Args:
        model: 本轮执行评分的控制器。
        batch: 环境返回的动作批次。

    Returns:
        可直接传给路径评分接口的关键字参数。

    Raises:
        KeyError: 启用重排的控制器缺少环境过渡特征或有效位。
    """
    if not model.config.transition_dim:
        return {}
    return {"transition_feat": batch["transition_feat"], "trans_valid": batch["trans_valid"]}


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


def _csr_rows(csr, start, end):
    offsets = csr["offsets"][start : end + 1]
    return {"symbols": csr["symbols"][offsets[0] : offsets[-1]], "offsets": offsets - offsets[0]}


def _protected_scores(model, single, wave, i):
    a, b = map(int, wave["sequence_offsets"][i : i + 2])
    paths = wave["sequences"]
    masks = _csr_rows(wave["masks"], paths["offsets"][a], paths["offsets"][b])
    scores = model.decoder.score_serial(single, _csr_rows(paths, a, b), np.array([0, b - a]), masks, stable_layout=True)
    # 与 Beam 一样按顺序累加每步 FP32 log π，避免不同路径补齐长度改变求和次序。
    return [sum(row) for row in scores.log_p_t.tolist()]


@torch.inference_mode()
def evaluate_mcts_wave(
    model: V4Model,
    search: Any,
    wave: dict | None = None,
    *,
    columns: Mapping[str, Sequence[str]] | None = None,
    paged: bool = True,
    timings: dict[str, int] | None = None,
    stable_beam: bool = False,
    buffers: WaveBuffers | None = None,
) -> list[_Reply]:
    """用同一次公开编码评估多根、多世界的一波叶子

    Args:
        model: 处于评估模式的 V4 公开网络。
        search: 持有当前波次的 Feat4MctsBatchSearch。
        wave: 可选的 observe_leaves() 原始结果，省略时自行读取一次。
        columns: 真实扩展的 FEAT4_COLUMNS 列契约。
        paged: 溢出帧是否按归属页编码。
        timings: 可选的分项微秒累计表，仅在要求计时时同步 CUDA。
        stable_beam: 对加宽与保护动作按单帧、固定前缀分块评分。一次搜索中需保持一致。
        buffers: 显式复用纯枚举波的传输缓冲和合并读回，仅限单个搜索线程。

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
    stable = stable_beam and any(r[2] in ("beam", "protected") for r in rows)
    source = wave["observation"]
    if stable:
        if columns is not None:
            source = dict(_tables(source, columns), abi=source["abi"])
        source = dict(source, slot_ids=np.arange(len(rows)))
    offsets = wave["sequence_offsets"]
    extra = {}
    if "transition_feat" in wave and model.config.transition_dim:
        extra = transition_inputs(model, wave)
        extra["trans_valid"] = np.asarray(extra["trans_valid"]) & np.array([r[2] == "enumerate" for r in rows])
    # 普通枚举行保持原批量策略与验证。加宽时其他行数、页长均可能变化，不能沿用批内表征。
    if buffers is not None and not extra and offsets[-1] and all(r[2] == "enumerate" for r in rows):
        host = adapt_batch(source, columns=columns, device="cpu", paged=paged, config=model.config)
        batch = buffers._world(host, device)
        mark("pack_h2d_us")
        encoded = model.encode(batch) if buffers.graphs is None else buffers.graphs.encode(model, batch, host)
        mark("encoder_us")
        log_pi = buffers._score(model.decoder, encoded, host, wave)
        mark("teacher_forcing_us")
        values, teacher = buffers._read(encoded.value, log_pi)
        mark("combined_d2h_us")
    elif not stable or any(row[2] == "enumerate" for row in rows):
        batch = adapt_batch(wave["observation"], columns=columns, device=device, paged=paged, config=model.config)
        mark("pack_h2d_us")
        encoded = model.encode(batch)
        mark("encoder_us")
        log_pi_gpu: torch.Tensor | None = None
        if offsets[-1]:
            log_pi_gpu = model.decoder.score_log_probs(encoded, wave["sequences"], offsets, wave["masks"], **extra)
            mark("teacher_forcing_us")
        values = encoded.value.tolist()
        teacher = log_pi_gpu.tolist() if log_pi_gpu is not None else []
    replies = []
    for i, (slot, leaf_id, kind, width, _, _) in enumerate(rows):
        if kind not in ("beam", "protected", "enumerate"):
            raise ValueError(f"unknown feat4 evaluation kind {kind!r}")
        if stable and kind != "enumerate":
            batch = adapt_batch(_root_observation(source, i), device=device, paged=paged, config=model.config)
            mark("pack_h2d_us")
            single = model.encode(batch)
            mark("encoder_us")
            value = single.value.item()
        else:
            value = values[i]
        if kind == "beam":
            started = perf_counter_ns() if timings is not None else 0
            if not stable:
                single = encoded.select(torch.tensor([i], device=device))
            mask_fn = partial(search.prefix_masks, slot, leaf_id)
            candidates = beam_search(model.decoder, single, mask_fn, width, stable_layout=stable)
            mark("beam_us")
            paths = [path for path, _ in candidates]
            log_pi = [score for _, score in candidates]
        elif stable and kind == "protected":
            paths = []
            log_pi = _protected_scores(model, single, wave, i)
            mark("teacher_forcing_us")
        else:
            paths = []
            log_pi = teacher[offsets[i] : offsets[i + 1]]
        if len(log_pi) != width:
            raise ValueError(f"slot {slot}, leaf {leaf_id}: expected {width} actions, received {len(log_pi)}")
        replies.append((slot, leaf_id, value, log_pi, paths))
    return replies


def _root_observation(obs, slot):
    # 先按活动槽映射定位，再从同一快照分离当前帧。其他槽的世界长度与牌池均不得影响前向。
    rows = np.flatnonzero(obs["slot_ids"] == slot)
    if len(rows) != 1:
        raise ValueError(f"slot {slot} is not active")
    if len(obs["slot_ids"]) == 1:
        return obs
    i = int(rows[0])
    frame = obs["frames"][i : i + 1].copy()
    start, n, _, bucket, relation, page, count = map(int, frame[0, 3:])
    frame[0, [3, 7, 8]] = 0
    pages = obs["pages"][page : page + count].copy()
    first = int(pages[0, 1])
    pages[:, 0] = 0
    pages[:, 1] -= first
    root = {
        "abi": obs["abi"],
        "frames": frame,
        "bucket_counts": np.array([[bucket, 1]], dtype=np.uint64),
        "global": obs["global"][i : i + 1],
        "global_player": obs["global_player"][2 * i : 2 * i + 2],
        "token_header": obs["token_header"][start : start + n],
        "entity_dyn": obs["entity_dyn"][start : start + n],
        "rel_bitmask_u16": obs["rel_bitmask_u16"][relation : relation + n * n],
        "pages": pages,
        "page_keys": obs["page_keys"][first : first + int(pages[:, 2].sum())],
    }
    if "syn_bitmask_u16" in obs:
        root["syn_bitmask_u16"] = obs["syn_bitmask_u16"][relation : relation + n * n]
        root["syn_entity_scalars"] = obs["syn_entity_scalars"][start : start + n]
    for name in ("opp_pool", "known_deck_positions", "revealed_faces", "ordered_targets", "own_pool"):
        if name == "own_pool" and name not in obs:
            continue
        table = obs[name]
        root[name] = table[table[:, 0] == i]
        root[name][:, 0] = 0
    for name in (
        "history_event",
        "quotes",
        "activation_quotes",
        "cost_modifiers",
        "already_selected_order",
        "produced_energy",
    ):
        table = obs[name]
        root[name] = table[(table[:, 0] >= start) & (table[:, 0] < start + n)]
        root[name][:, 0] -= start
    return root


@lru_cache(maxsize=1)
def _checked_search(module):
    # 每个扩展只做一次签名检查，避免每次生成假设世界都反射原生接口。
    errors = validate_capabilities(module, REQUIRED_CAPABILITIES)
    if errors:
        raise ValueError("原生搜索桥校验失败\n" + "\n".join(errors))
    return module.Feat4MctsBatchSearch


@torch.inference_mode()
def sample_belief_worlds(
    belief_net: BeliefNet,
    pool: Any,
    slot: int,
    num_worlds: int,
    seed: int,
    *,
    hypothesis: int | None = None,
    timings: dict[str, int] | None = None,
) -> list[dict[int, list[int]]]:
    """仅编码一次公开根观察，批量生成可直接提交给 Rust 的完整世界

    Args:
        belief_net: 已加载温度的独立评估网络。
        pool: 保持在根请求上的 Feat4EnvPool，无需开启特权观察。
        slot: 原始环境槽号，允许前面的槽已结束。
        num_worlds: 同时生成的世界数。
        seed: 用于联合生成、物理手牌洗牌与其他分区的随机种子。
        hypothesis: 闭表时由外部独立选取的合法构筑索引，搜索端须传同一假设。
        timings: 可选的微秒累计表，分报公开计划与打包、网络和物理绑定。

    Returns:
        每项为完整的区域到有序卡牌定义号的映射，可使用 assignments=[worlds] 提交。

    Raises:
        ValueError: 训练模式、世界数或种子无效、槽不活动、闭表缺少合法假设或物理绑定失败。
        RuntimeError: 生成结果数量或手牌规范序不符合约定。
    """
    # 优先复用 pool 所属的扩展模块，避免多副本加载或旧版安装串读。
    module = sys.modules.get(type(pool).__module__)
    if not hasattr(module, "Feat4MctsBatchSearch"):
        module = load_bridge()
    search = _checked_search(module)

    if belief_net.training:
        raise ValueError("belief inference requires eval mode")
    if num_worlds < 1 or not 0 <= seed < 2**64:
        raise ValueError("expected positive world count and uint64 seed")
    device = next(belief_net.parameters()).device

    def mark(key):
        nonlocal started
        if timings is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = perf_counter_ns()
            timings[key] = timings.get(key, 0) + (now - started) // 1000
            started = now

    started = perf_counter_ns() if timings is not None else 0
    obs = _root_observation(pool.observe(), slot)
    spec, _ = search.belief_plan(pool, slot, hypothesis=hypothesis)
    batch = adapt_batch(obs, device=device)
    mark("belief_plan_us")
    memory = belief_net.encode(batch, [spec])
    (draws,) = belief_net.sample(memory, [spec], draws=num_worlds, seed=seed)
    mark("belief_net_us")
    if len(draws) != num_worlds:
        raise RuntimeError("belief returned the wrong number of worlds")

    # 手牌是规范排列的多重集。只洗牌映射到物理槽，不改动受限槽顺序或已生成的牌库。
    rng = random.Random(seed ^ 0xD1B54A32D192ED03)
    worlds = []
    for draw in draws:
        hand = draw["hand"].tolist()
        if hand != sorted(hand):
            raise RuntimeError("belief hand is not in canonical order")
        rng.shuffle(hand)
        worlds.append(
            search.materialize(
                pool, slot, draw["concealed"], hand, draw["deck"], seed=rng.getrandbits(64), hypothesis=hypothesis
            )
        )
    mark("belief_materialize_us")
    return worlds
