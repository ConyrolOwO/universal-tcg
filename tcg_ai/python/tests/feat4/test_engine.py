"""Gate 0 使用真实 V136 环境和独立树 PyO3 搜索器的网络联调。"""

import random
from collections import Counter
from itertools import pairwise
from time import perf_counter

import numpy as np
import pytest
import torch

from tcg_ai.common.features.batch import adapt_batch
from tcg_ai.common.inference.policy import enumerate_actions, evaluate_mcts_wave


def _paths(packed):
    return [packed["symbols"][a:b] for a, b in pairwise(packed["offsets"])]


def _key(path):
    return tuple(tuple(symbol) for symbol in path)


@torch.inference_mode()
def test_v136_normalization_and_serial_equivalence(ext, pack_path, decks_dir, make_model):
    """在真实决策的所有完整路径上逐步对拍并逐帧检查概率守恒"""
    n = 16
    rng = random.Random(763)
    pool = ext.Feat4EnvPool(pack_path, decks_dir, n, known_to_viewer=True)
    pool.reset([(i, (i + 1) % len(pool.deck_ids), 3000 + i) for i in range(n)])
    model = make_model(len(pool.card_ids)).eval()
    columns = ext.FEAT4_COLUMNS
    with pytest.raises(ValueError, match="exceeded"):
        enumerate_actions(pool, pool.observe(), limit=1)

    start = perf_counter()
    counts = Counter()
    leaves = 0
    max_mass_error = max_step_error = max_joint_error = 0.0
    while counts.total() < 1000:
        obs = pool.observe()
        paths, offsets, masks = enumerate_actions(pool, obs)
        world = model.encode(adapt_batch(obs, columns))
        teacher = model.decoder.score_sequences(world, paths, offsets, masks)
        serial = model.decoder.score_serial(world, paths, offsets, masks)

        assert teacher.log_p_t.dtype == torch.float32
        assert torch.isfinite(teacher.log_pi).all()
        assert torch.equal(teacher.valid, serial.valid)
        assert torch.equal(teacher.valid.sum(dim=1), torch.tensor(np.diff(paths["offsets"]), dtype=torch.long))
        step_error = (teacher.log_p_t - serial.log_p_t).abs()[teacher.valid].max().item()
        joint_error = (teacher.log_pi - serial.log_pi).abs().max().item()
        assert step_error < 1e-5 and joint_error < 1e-5, (step_error, joint_error)
        max_step_error = max(max_step_error, step_error)
        max_joint_error = max(max_joint_error, joint_error)

        actions = []
        choices = _paths(paths)
        assert len(teacher.log_pi) == len(choices) == offsets[-1]
        leaves += len(choices)
        shapes = obs["global"][:, columns["global"].index("shape")]
        for slot, shape, (a, b) in zip(obs["slot_ids"].tolist(), shapes, pairwise(offsets.tolist()), strict=True):
            # Rust 将换牌也编码为 Set，因此用 MulliganSwap 动词单独统计。
            kind = "Mulligan" if choices[a][0, 1] == 22 else ("Option", "Set", "Ordered", "Allocate")[shape]
            counts[kind] += 1
            mass_error = abs(teacher.log_pi[a:b].exp().sum().item() - 1)
            assert mass_error < 1e-6, (kind, slot, a, b, mass_error)
            max_mass_error = max(max_mass_error, mass_error)
            actions.append((slot, rng.choice(choices[a:b]).tolist()))
        pool.step(actions)

    assert all(counts[kind] for kind in ("Option", "Set", "Mulligan"))
    print(
        f"V136_GATE frames={counts.total()} shapes={dict(counts)} leaves={leaves} "
        f"mass={max_mass_error:.10g} step={max_step_error:.10g} joint={max_joint_error:.10g} "
        f"seconds={perf_counter() - start:.3f}"
    )


def _pool(ext, pack_path, decks_dir, *, known, size):
    pool = ext.Feat4EnvPool(pack_path, decks_dir, size, known_to_viewer=known)
    pool.reset([(0, 0, 3000 + slot) for slot in range(size)])
    for _ in range(2):
        pool.step([(slot, pool.encode(slot, "set", [])) for slot in range(size)])
    return pool


def test_v136_public_multi_root_wave_and_environment_step(ext, pack_path, decks_dir, make_model):
    """用真实 Tiny 网络驱动公开牌表多根、多世界评估，并提交选中的规范动作"""
    pool = _pool(ext, pack_path, decks_dir, known=True, size=2)
    model = make_model(len(pool.card_ids)).eval()
    search = ext.Feat4MctsBatchSearch(
        pool, [0, 1], num_worlds=2, weights=[[1, 3], [2, 1]], options={"sims_per_world": 2, "deadline_ms": 60000}
    )
    waves = 0
    while not search.is_done():
        wave = search.observe_leaves()
        assert all(row[2] == "enumerate" for row in wave["rows"])
        replies = evaluate_mcts_wave(model, search, wave, columns=ext.FEAT4_COLUMNS)
        assert all(-1 <= value <= 1 and not paths for _, _, value, _, paths in replies)
        if waves == 0:
            assert [r[0] for r in replies] == [0, 1]
        search.apply_leaf_evaluations(replies)
        waves += 1
        assert waves <= 20
    results = search.finish()
    assert len(results) == 2
    for row in results:
        assert row["reached_target_sims"] and not row["timed_out"]
        assert row["completed_sims"] == 4 and row["worlds_validated"] == 2
        assert abs(row["z_union_mass"] - 1) < 1e-6
        pool.decode(row["slot"], row["best_action"])
    pool.step([(row["slot"], row["best_action"]) for row in results])
    print(
        f"V136_ENUMERATE roots={len(results)} worlds=2 waves={waves} sims={sum(r['completed_sims'] for r in results)}"
    )


@torch.inference_mode()
def test_v136_closed_protected_rescore_and_widening(ext, pack_path, decks_dir, make_model):
    """用根上完整枚举的原始联合概率独立校验闭表 Beam 并集和受保护动作补算"""
    pool = _pool(ext, pack_path, decks_dir, known=False, size=1)
    # 固定网络初始化，使这个真实局面的首束选择 Play（非 EndTurn），稳定触发受保护动作独立补算。
    model = make_model(len(pool.card_ids), seed=4).eval()
    obs = pool.observe()
    paths, offsets, masks = enumerate_actions(pool, obs)
    world = model.encode(adapt_batch(obs, ext.FEAT4_COLUMNS))
    scores = model.decoder.score_sequences(world, paths, offsets, masks).log_pi
    assert int(paths["symbols"][paths["offsets"][int(scores.argmax())], 1]) != 2
    exhaustive = dict(zip(map(_key, _paths(paths)), scores.tolist(), strict=True))

    options = {"force_beam": True, "b0": 1, "b_max": 3, "alpha": 1.0, "sims_per_world": 3, "deadline_ms": 60000}
    search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=2, hypotheses=[[0]], options=options)
    seen = set()
    root_waves = []
    while not search.is_done():
        wave = search.observe_leaves()
        assert wave["observation"]["opp_pool"].size == 0
        replies = evaluate_mcts_wave(model, search, wave)
        for row, reply in zip(wave["rows"], replies, strict=True):
            _, _, kind, width, depth, _ = row
            if depth:
                continue
            root_waves.append((kind, width))
            # 单个闭表根有且只有一行根评估，受保护动作采用 Rust 原始路径。
            selected = reply[4] if kind == "beam" else _paths(wave["sequences"])
            for path, score in zip(selected, reply[3], strict=True):
                key = _key(path)
                assert abs(score - exhaustive[key]) < 1e-5
                seen.add(key)
        search.apply_leaf_evaluations(replies)

    (result,) = search.finish()
    assert root_waves == [("beam", 1), ("protected", 1), ("beam", 2), ("beam", 3)]
    assert result["reached_target_sims"] and not result["timed_out"] and result["completed_sims"] == 6
    assert result["protected_rescore_count"] == 1 and result["widening_count"] >= 2
    admitted = list(map(_key, _paths(result["actions"])))
    assert set(admitted) == seen and len(admitted) == len(seen)
    expected = np.array([exhaustive[key] for key in admitted])
    mass = np.exp(expected).sum()
    np.testing.assert_allclose(result["log_pi"], expected, atol=1e-5, rtol=0)
    np.testing.assert_allclose(result["prior"], np.exp(expected) / mass, atol=1e-6, rtol=0)
    assert abs(result["z_union_mass"] - mass) < 1e-6
    print(f"V136_CLOSED root_waves={root_waves} admitted={len(seen)} mass={mass:.9g} sims={result['completed_sims']}")
