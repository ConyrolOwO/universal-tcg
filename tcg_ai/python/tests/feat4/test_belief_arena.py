"""真实 V136 的多根显式确定化与闭表权限回归。"""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.inference.policy import _root_observation, evaluate_mcts_wave, sample_belief_worlds
from tcg_ai.common.models.belief_net import BeliefNet
from tcg_ai.common.training.rollout.trajectory import merge_observations


def _net(pool):
    table = load_aligned_card_features(
        pool.card_ids, fallback_emb_dim=1024, struct_features=pool.card_struct_features()
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(43)
        net = BeliefNet(table)
        # 使用非零残差，使推理包含温度和图上下文的数值路径。
        torch.nn.init.normal_(net.query.weight, std=0.005)
        net.temperature = 1.3
        return net.eval()


def _finish(ext, pool, policy, slots, groups, **kwargs):
    search = ext.Feat4MctsBatchSearch(
        pool, slots, assignments=groups, options={"max_depth": 2, "sims_per_world": 1, "deadline_ms": 30000}, **kwargs
    )
    while not search.is_done():
        search.apply_leaf_evaluations(evaluate_mcts_wave(policy, search))
    rows = search.finish()
    assert [r["slot"] for r in rows] == slots
    for row, assignments in zip(rows, groups, strict=True):
        assert row["worlds_validated"] == row["completed_sims"] == len(assignments)
        assert row["reached_target_sims"] and not row["timed_out"]
    pool.step([(row["slot"], row["best_action"]) for row in rows])


def test_explicit_two_roots_with_real_concealment(ext, pack_path, decks_dir, make_model):
    """同批普通与真实盖伏根各编码一次，32 个世界均经 Rust 校验、模拟并回到母环境"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True)
    pool.reset([(0, 1, 3000), (28, 29, 3028)])
    for _ in range(16):
        pool.step(pool.tactical_actions())
    before = pool.observe()
    assert [len(ext.Feat4MctsBatchSearch.belief_plan(pool, s)[0].eligible) for s in (0, 1)] == [0, 1]
    net = _net(pool)
    timings = {}
    with (
        patch.object(net, "encode", wraps=net.encode) as encode,
        patch.object(net, "sample", wraps=net.sample) as sample,
    ):
        groups = [sample_belief_worlds(net, pool, s, 16, 7, timings=timings) for s in (0, 1)]
        assert encode.call_count == sample.call_count == 2
        assert all(len(call.args[0].frames) == 1 for call in encode.call_args_list)
        assert [call.kwargs["draws"] for call in sample.call_args_list] == [16, 16]
    assert all(len(group) == 16 for group in groups)
    assert all(timings[k] > 0 for k in ("belief_plan_us", "belief_net_us", "belief_materialize_us"))
    assert groups[1] == sample_belief_worlds(net, pool, 1, 16, 7)
    for name, value in pool.observe().items():
        np.testing.assert_array_equal(value, before[name])
    _finish(ext, pool, make_model(len(pool.card_ids)).eval(), [0, 1], groups)
    print("BELIEF_ARENA roots=2 restricted=1 validated=32/32 sims=32", timings)


def test_closed_belief_requires_independent_hypothesis(ext, pack_path, decks_dir, make_model):
    """闭表不读取真实构筑，仅允许外部显式指定且原生校验通过的假设"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1)
    pool.reset([(0, 1, 3000)])
    for _ in range(2):
        pool.step(pool.tactical_actions())
    assert not len(pool.observe()["opp_pool"])
    net = _net(pool)
    with pytest.raises(ValueError, match="eval mode"):
        sample_belief_worlds(net.train(), pool, 0, 2, 17)
    net.eval()
    with pytest.raises(ValueError, match="closed-list"):
        sample_belief_worlds(net, pool, 0, 2, 17)
    with pytest.raises(ValueError, match="not active"):
        sample_belief_worlds(net, pool, 1, 2, 17)
    with pytest.raises(ValueError, match="world count"):
        sample_belief_worlds(net, pool, 0, 0, 17)
    worlds = sample_belief_worlds(net, pool, 0, 2, 17, hypothesis=0)
    _finish(ext, pool, make_model(len(pool.card_ids)).eval(), [0], [worlds], hypotheses=[[0]])


def test_invalid_generation_fails_without_resampling(ext, pack_path, decks_dir):
    """截断一份完整世界的牌库，第一次原生守恒失败即终止，不再生成或回退"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True)
    pool.reset([(0, 1, 3000)])
    for _ in range(2):
        pool.step(pool.tactical_actions())
    net = _net(pool)
    generate = net.sample

    def corrupt(*args, **kwargs):
        result = generate(*args, **kwargs)
        first = result[0][0]
        first["deck"] = first["deck"][:-1]
        return result

    with patch.object(net, "sample", side_effect=corrupt) as sampler:
        with pytest.raises(ValueError, match="incomplete assignment"):
            sample_belief_worlds(net, pool, 0, 4, 8)
        assert sampler.call_count == 1


def test_single_root_rebases_pages_without_other_slots(packed_world):
    """已终局槽形成稀疏编号时，单根保留全部分页、关系和局部指针，逐表与原始快照一致"""
    first, second = packed_world(16), packed_world(270)
    for obs in (first, second):
        obs["quotes"] = np.array([[3, 1, 0]], dtype=np.int64)
        obs["opp_pool"] = np.array([[0, 4, 2]], dtype=np.int64)
        obs["ordered_targets"] = np.array([[0, 3, 1, 0, 8]], dtype=np.int64)
    merged = merge_observations([first, second])
    merged["slot_ids"] = np.array([3, 7])
    for slot, original in ((7, second), (3, first)):
        copied = _root_observation(merged, slot)
        assert copied.keys() == original.keys()
        for key, expected in original.items():
            np.testing.assert_array_equal(copied[key], expected)
