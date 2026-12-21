"""G0 只用固定分数的树控制测试，无权重依赖。"""

import math

import pytest

from tcg_ai.common.features.rules import Feat4Rules, replay_native
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_config import _FOLDED, _line, _pool
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_options import bundle_options, options
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_review import verdict


@pytest.fixture
def prepared(ext, pack_path, decks_dir):
    """重建一条原生轨迹，返回可任意定位的统一池。"""
    pools = [_pool(ext, pack_path, decks_dir, r) for r in (Feat4Rules(), _FOLDED)]
    record, _ = _line(ext, pools, 1, "forge-of-the-fluft", "base")
    return pools[1], {**record, "action_rules": _FOLDED.metadata()}


def test_g0_pass_cost_and_reopen(ext, prepared):
    """付费和响应仍是实边，条件探针的第一次网络落点为己方主阶段。"""
    pool, record = prepared
    for group, req, expected in (("G0-Lite", 7, 9), ("G0-FastPass", 7, 13), ("G0-Full", 10, 11)):
        replay_native(pool, {**record, "history": record["history"][: req + 1]})
        cfg = options(group, sims=2, deadline=10000)
        probe = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=2, seed=100, options=cfg)
        wave = probe.observe_leaves()
        paths = [p.tolist() for p in split_paths(wave["sequences"])]
        slot, leaf, kind, width, _, _ = wave["rows"][0]
        assert kind == "enumerate"
        logits = [math.log(1e-8)] * width
        logits[paths.index(record["history"][req + 1])] = math.log(1 - (width - 1) * 1e-8)
        probe.apply_leaf_evaluations([(slot, leaf, 0.0, logits, [])])
        nxt = probe.observe_leaves()
        assert nxt["observation"]["frames"][:, 1].tolist() == [expected] * 2
        assert pool.observe()["frames"][0, 1] == req


def test_g0_disjoint_quotas_and_cutoff(ext, prepared):
    """复核不允许透支，预留不足一波时只能返回已完成模拟。"""
    pool, record = prepared
    replay_native(pool, {**record, "history": record["history"][:8]})
    config = options("G0-Full")
    with pytest.raises(ValueError, match="invalid G0"):
        ext.Feat4MctsBatchSearch(pool, [0], options={**config, "stage_quota": 64})
    s = ext.Feat4MctsBatchSearch(pool, [0], options={**config, "guard_ms": 1998})
    if not s.is_done():
        assert not s.observe_leaves()["rows"]
    r = s.finish()[0]
    assert r["guarded"] or r["timed_out"]
    assert not r["reviewed"] and r["completed_sims"] == 0
    assert r["best_action"] is not None
    assert not dict(s.diagnostic_g0())[0]


def test_g0_ablations():
    """阶段探索和根复核独立开关，A 只共享执行与计时设置。"""
    a, lite, probe, stage, vote, full = [
        options(g) for g in ("A", "G0-Lite", "G0-FastPass", "G0-Stage", "G0-Vote", "G0-Full")
    ]
    assert not a["unified_fold"] and not a["skip_forced"] and a["exploration"] == "puct"
    assert {**lite, "fast_pass": full["fast_pass"]} == probe
    assert {**probe, "stage_quota": full["stage_quota"]} == stage
    assert {**full, "stage_quota": 0} == vote
    assert full["review_top_k"] * full["review_rounds"] + full["stage_quota"] < full["sims_per_world"]


def test_response_labels():
    """已知达标线才有中断，截断、失败提名和反制后成功单列。"""
    assert verdict(True, None, True, "plan") == "plan_hit"
    assert verdict(True, 7, True, "end_turn") == "adapted_hit"
    assert verdict(True, 7, False, "end_turn") == "interrupted"
    assert verdict(True, 7, False, "limit") == "unresolved"
    assert verdict(False, 7, False, "terminal") == "non_target"


def test_v5_split_accounting_and_fresh_replies(ext, prepared):
    """真实符文对局根。让对手优先非 Pass，检查新请求走完且无额外投票。"""
    pool, record = prepared
    replay_native(pool, {**record, "history": record["history"][:8]})
    cfg = bundle_options("G0-Full", 64, 30000)
    cfg["k_enum"] = 256
    s = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=4, seed=100, options=cfg)
    while not s.is_done():
        wave = s.observe_leaves()
        replies = []
        starts = wave["sequence_offsets"]
        paths = list(split_paths(wave["sequences"]))
        for i, (slot, leaf, kind, width, _, _) in enumerate(wave["rows"]):
            assert kind == "enumerate"
            actor = int(wave["observation"]["frames"][i, 0])
            actions = paths[starts[i] : starts[i + 1]]
            pick = next((j for j, p in enumerate(actions) if (p[0, 1] != 1) == bool(actor)), 0)
            logits = [math.log(1e-7)] * width
            logits[pick] = math.log(1 - (width - 1) * 1e-7)
            replies.append((slot, leaf, 0.125, logits, []))
        s.apply_leaf_evaluations(replies)
    r = s.finish()[0]
    real, probe, paired = [sum(map(sum, r["per_world_" + k])) for k in ("visits", "probe_visits", "review_visits")]
    assert real >= 8 and probe > 0 and paired == r["review_pairs"] > 0
    assert real + probe + paired == r["completed_sims"] == 256
    assert any(x[2] is not None and x[3] > 0 for _, x in r["response_reviews"])
