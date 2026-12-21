"""教练搜索的字段语义、根归因和真实跨引擎选票回归。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tcg_ui.games.riftbound.backend.agents.m1 import _MCTS_PROFILES, Feat4EnvMirror, M1Adapter, M1Runtime
from tcg_ui.games.riftbound.backend.agents.search_cache import _new_cache, _start_search
from tcg_ui.games.riftbound.backend.agents.search_evidence import _attribute, _root_candidates
from tcg_ui.games.riftbound.backend.engine.session import EngineOptions
from tcg_ui.games.riftbound.tests.conftest import make_position, play_tactical

from ..backend.agents.trusted import TrustedChooseOptions


def _candidates(actions, row, chosen, original=None, top_k=8, evidence=None):
    return _root_candidates(actions, row, chosen, original, {}, 0, None, top_k, evidence)


def test_real_action_precedes_prior_and_top_k():
    """逐步贪心与联合最大冲突时，即使只看一项也保留实际选招"""
    chosen = ("option", 2)
    rows, meta = _candidates([("option", 0), ("option", 1), chosen], {"prior": [0.4, 0.35, 0.25]}, chosen, top_k=1)
    assert rows[0]["candidate_index"] == 2
    assert rows[0]["is_best"] and rows[0]["prior"] == 0.25
    assert rows[0]["q_mean"] is None and rows[0]["q_std"] is None
    assert meta["visits"] == 0 and meta["candidate_count"] == 3


def test_paired_worlds_do_not_pollute_ordinary_visits():
    """真实复核的每世界 Q 独立呈现，无普通访问的候选不使用回填 Q"""
    chosen = ("set", [3, 1])
    actions = [("option", 4), ("option", 5), chosen, ("set", [1, 3])]
    row = dict(
        prior=[0.6, 0.35, 0.03, 0.02],
        improved_policy=[0.7, 0.29, 0.01, 0.0],
        per_world_visits=[[5, 2, 0, 0], [3, 0, 0, 0]],
        per_world_probe_visits=[[0, 0, 9, 1], [0, 0, 1, 0]],
        per_world_review_visits=[[2, 0, 1, 1], [2, 0, 0, 0]],
        per_world_review_q=[[0.2, None, 0.4, 0.8], [0.0, None, None, None]],
        q_means=[0.5, -0.1, 0.7, 0.3],
        q_stds=[0.2, 0.1, 0.3, 0.2],
        worlds_validated=16,
    )
    rows, meta = _candidates(actions, row, chosen, actions[0])
    assert len(rows) == 3
    assert [meta[k] for k in ("visits", "probe_visits", "review_visits")] == [10, 11, 6]
    best, old, _ = rows
    assert old["visit_share"] == 0.8 and old["improved_policy"] == 0.7
    assert old["is_original"] and old["worlds_visited"] == 2 and old["q_mean"] == 0.75
    assert old["review_world_q"] == [0.6, 0.5] + [None] * 14
    assert best["is_best"] and best["prior"] == 0.05 and best["visit_share"] == 0
    assert best["review_world_q"] == [0.8] + [None] * 15
    assert best["q_mean"] is None and best["q_std"] is None and best["risk"] is None
    assert best["probe_visits"] == 11 and best["review_visits"] == 2
    assert best["action"] == {"kind": "set", "payload": [3, 1]}
    json.dumps(rows, allow_nan=False)


def test_evidence_stays_on_its_world_and_root():
    """相同局部节点号不能跨世界串线，后继动作和隐藏路径不得进入结果"""

    def verb(v):
        return [[0, v, 0, 0], [1, 700000003, 0, 0]]

    nodes = [
        (0, 0, 0, [verb(5), verb(10)], [(0, 1, 0, 3), (1, 3, 0, 1)], False),
        (0, 1, 1, [verb(1)], [(0, 2, 0, 2)], False),
        (0, 2, 0, [verb(5), verb(2)], [(0, 4, 0, 1)], False),
        (0, 3, 0, [verb(2)], [(0, 5, 0, 1)], True),
        (0, 5, 0, [verb(5), verb(2)], [(0, -2, 0, 1)], False),
        (1, 0, 0, [verb(5), verb(10)], [(1, 1, 0, 1)], False),
    ]
    evidence = _attribute(
        nodes,
        [(0, 1, 0, 2), (1, 0, 1, 1)],
        [(0, 4, True), (1, 1, False), (0, 3, False)],
        [
            (0, (4, 4, None, 0, "plan", None)),
            (1, (1, 1, 1, 1, "terminal", 0)),
            (0, (3, 3, None, 0, "other_deviation", None)),
        ],
    )
    actions = [("option", 0), ("option", 1)]
    rows, _ = _candidates(actions, {"prior": [0.6, 0.4]}, actions[0], evidence=evidence)
    first, second = (x["evidence"] for x in rows)
    assert first["conditional_passes"] == 2 and second["conditional_passes"] == 1
    assert first["followup_worlds"] == 1 and second["followup_worlds"] == 0
    assert first["response_kept"] == 1 and first["response_broken"] == 0
    assert second["response_broken"] == 1 and second["response_pending"] == 1
    encoded = json.dumps(rows)
    assert "700000003" not in encoded and "terminal" not in encoded


def test_accounting_and_legacy_budget(monkeypatch):
    """初始化消耗计入截止，旧版内核明确回报降级且只捕获兼容性错误"""
    calls = []

    def legacy(_pool, _slots, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ValueError("unknown V4 budget parameter guard_ms")
        return "legacy"

    monkeypatch.setattr("tcg_ui.games.riftbound.backend.agents.search_cache.perf_counter", lambda: 1.25)
    result, reason = _start_search(legacy, None, 16, 7, dict(deadline_ms=2500, sims_per_world=64), 1.0)
    assert calls[0]["elapsed_us"] == 250000
    assert result == "legacy" and "PUCT" in reason
    assert calls[-1]["options"]["deadline_ms"] == 2250

    def broken(*args, **kwargs):
        raise ValueError("invalid world assignments")

    with pytest.raises(ValueError, match="invalid world"):
        _start_search(broken, None, 16, 7, {}, 1.0)


def test_cache_boundaries(cfg, bridge):
    """每次请求新建缓存，动态掩码和保护波均旁路原生键"""
    if not hasattr(bridge, "feat4_l1_keys"):
        pytest.skip("本次扩展不含原生精确键")
    import torch

    runtime = SimpleNamespace(_cfg=cfg, _bridge=bridge, _emb_sha="emb")
    model = torch.nn.Linear(2, 1)
    a = _new_cache(runtime, model, cfg.weights_path, None, False)
    b = _new_cache(runtime, model, cfg.weights_path, None, False)
    assert a is not b and a.entries is not b.entries and a.version == b.version
    assert _new_cache(runtime, model, cfg.weights_path, None, True).version != a.version
    a._evaluate = lambda *args: [("full",)]
    for verb, count in (("beam", 0), ("enumerate", 1)):
        reply = a.evaluate(None, None, dict(rows=[(0, 1, verb, 2)], protected_offsets=[0, count]))
        assert reply == [("full",)]
    assert a.bypass == 2 and not a.entries
    a._evaluate = lambda *args: [(0, 11, 0.4, [0.2], [])]
    a.native = lambda wave: [b"complete-key"] * len(wave["rows"])
    first = a.evaluate(None, None, dict(rows=[(0, 11, "enumerate", 1)], protected_offsets=[0, 0]))
    cached = a.evaluate(None, None, dict(rows=[(0, 23, "enumerate", 1)], protected_offsets=[0, 0]))
    assert cached[0][1] == 23 and cached[0][2:] == first[0][2:] and a.previous == 1


def test_real_root_and_hand_callback(cfg, bridge, catalog, session_factory, monkeypatch):
    """真实 V136 根采用小预算检验逐波取消、只读回调与镜像下标"""
    import torch

    options = EngineOptions(fold_forced_single=False, fold_equivalent_runes=False, expose_mulligan=True)
    session = session_factory(seed=20261212, decks=(0, 3), options=options)
    runtime = M1Runtime(cfg, bridge, catalog.name)
    runtime.device = torch.device("cpu")
    adapter = M1Adapter(
        "test",
        "M1",
        cfg.weights_path,
        lambda: Feat4EnvMirror(
            bridge, cfg.pack_path, cfg.tournament_decks_dir, tournament_fingerprints=cfg.tournament_fingerprints
        ),
        runtime,
    )
    monkeypatch.setitem(_MCTS_PROFILES, "mcts_g0_full", (2, 12, True, 12000))
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_CUDA_GRAPHS", "1")
    budget = adapter.budget("mcts_g0_full")
    events = []
    opts = TrustedChooseOptions(top_k=2, on_hand=events.append)
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        first = adapter.analyze(make_position(session, 0), budget, opts)
        assert first.effective_budget == "step_greedy" and first.search["fallback_reason"]
        assert len(events) == 1 and first.belief_meta == events[0].meta
        play_tactical(session, 15)
        ctx = make_position(session, int(session.describe()["active_seat"]))
        analysis = adapter.analyze(ctx, budget, opts)
        assert len(events) == 2 and analysis.sims > 0
        assert analysis.best_action == analysis.top_candidates[0]["action"]
        assert analysis.search["graph_hits"] == 0 and analysis.search["target_sims"] == 24
        stages = ["root_ms", "search_ms", "vote_ms", "writeback_ms"]
        assert sum(analysis.search[k] for k in stages) == pytest.approx(analysis.search["elapsed_ms"], abs=0.003)
        assert sum(analysis.search[k] for k in ("visits", "probe_visits", "review_visits")) == analysis.sims
        assert session.step_count == 15
        assert all(c["q_mean"] is None for c in analysis.top_candidates if not c["visits"])
        json.dumps(analysis.to_json(), allow_nan=False)

        calls = []

        def stop():
            calls.append(1)
            if len(calls) == 8:
                raise InterruptedError("cancel")

        with pytest.raises(InterruptedError):
            adapter.analyze(ctx, budget, TrustedChooseOptions(check_cancel=stop, on_hand=events.append))
        before = len(events)
        decision = adapter.choose_action(ctx, adapter.budget("beam_8"), opts)
        assert len(events) == before
        assert decision.analysis.best_action == decision.analysis.top_candidates[0]["action"]
        assert decision.analysis.search["prior_scope"] == "beam"
        session.apply(decision.action)
    finally:
        torch.set_num_threads(old_threads)
