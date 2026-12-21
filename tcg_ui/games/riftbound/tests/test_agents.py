"""适配器注册表、原生战术选手与 M1 的基本行为"""

from __future__ import annotations

import pytest

from tcg_ui.games.riftbound.backend.agents.base import AgentUnavailable
from tcg_ui.games.riftbound.backend.agents.m1 import Feat4EnvMirror, M1Adapter
from tcg_ui.games.riftbound.backend.agents.registry import HUMAN, AgentRegistry
from tcg_ui.games.riftbound.backend.engine.session import EngineOptions
from tcg_ui.games.riftbound.tests.conftest import make_position, play_tactical

from ..backend.agents.trusted import TrustedChooseOptions

CROSS_ENGINE = EngineOptions(fold_forced_single=False, fold_equivalent_runes=False, expose_mulligan=True)


@pytest.fixture(scope="module")
def registry(cfg, bridge, catalog, tmp_path_factory):
    """注册表（模块级复用，避免重复加载卡表）。"""
    return AgentRegistry(cfg, bridge, catalog, cfg.tournament_decks_dir)


def test_registry_lists_only_default_model(registry, monkeypatch) -> None:
    """默认仅显示手控和本发行登记的 M1"""
    monkeypatch.delenv("RIFTBOUND_WORKBENCH_SHOW_ALL_MODELS", raising=False)
    by_id = {item["id"]: item for item in registry.list_json()}
    assert set(by_id) == {HUMAN, "v4_M1_star_pureB"}
    assert by_id["v4_M1_star_pureB"]["name"] == "M1* Pure-B"
    assert registry.has("tactical")
    assert not registry.has("v3_rnad_u040000")


def test_registry_lists_all_families(registry, monkeypatch) -> None:
    """显式开启全部适配器也只增加原生战术选手"""
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_SHOW_ALL_MODELS", "1")
    families = {item["family"] for item in registry.list_json()}
    assert {"human", "heuristic", "feat4"} == families
    assert registry.has(HUMAN)
    assert registry.default_id() == "v4_M1_star_pureB"
    assert registry.get(registry.default_id()).ready is True


def test_m1_missing_weights_is_not_ready(cfg, bridge) -> None:
    """M1 适配器在权重未登记时明确不可用。"""
    stub = M1Adapter(
        "stub",
        "M1 占位",
        None,
        lambda: Feat4EnvMirror(bridge, cfg.pack_path, cfg.tournament_decks_dir),
    )
    assert stub.ready is False
    assert stub.unavailable_reason
    with pytest.raises(AgentUnavailable):
        stub.choose_action(None, stub.budgets[0], TrustedChooseOptions())


def test_m1_choose_and_analyze_and_cross_engine(registry, session_factory) -> None:
    """M1 可选动作、做纯网分析，并与战术教师轮流同局无误推进。"""
    session = session_factory(seed=20261212, decks=(0, 3), first_seat=0, options=CROSS_ENGINE)
    model = registry.get(registry.default_id())
    teacher = registry.get("tactical")
    assert model.ready and teacher.ready

    # 首步 M1 调度分析与落子（逐步贪心）
    ctx0 = make_position(session, int(session.describe()["active_seat"]))
    analysis = model.analyze(ctx0, model.budget("step_greedy"), TrustedChooseOptions(top_k=5))
    assert 0.0 <= analysis.public_winrate <= 1.0
    assert analysis.top_candidates
    assert len({c["candidate_index"] for c in analysis.top_candidates}) == len(analysis.top_candidates)

    dec0 = model.choose_action(ctx0, model.budget("step_greedy"), TrustedChooseOptions(top_k=5))
    assert dec0.analysis is not None
    session.apply(dec0.action)

    # 轮流交替对弈：席 0 用 M1（覆盖 joint_greedy / beam_8），席 1 用战术教师
    for turn_idx in range(10):
        desc = session.describe()
        if desc.get("done"):
            break
        seat = int(desc["active_seat"])
        ctx = make_position(session, seat)
        if seat == 0:
            bid = "beam_8" if turn_idx == 2 else ("joint_greedy" if turn_idx == 4 else "step_greedy")
            dec = model.choose_action(ctx, model.budget(bid), TrustedChooseOptions(top_k=5))
        else:
            dec = teacher.choose_action(ctx, teacher.budget("deterministic"), TrustedChooseOptions(top_k=5))
        session.apply(dec.action)
    assert session.step_count >= 6


def test_m1_rejects_folded_rune_session(registry, session_factory) -> None:
    """权威会话开启符文折叠时，M1 明确给出不可用提示而非静默失步。"""
    session = session_factory(
        options=EngineOptions(fold_forced_single=True, fold_equivalent_runes=True, expose_mulligan=False)
    )
    model = registry.get(registry.default_id())
    ctx = make_position(session, int(session.describe()["active_seat"]))
    with pytest.raises(AgentUnavailable, match="符文折叠"):
        model.analyze(ctx, model.budget("step_greedy"), TrustedChooseOptions())


def test_heuristic_choose_and_no_analysis(registry, session_factory) -> None:
    """启发式教师能选动作，但不提供分析。"""
    session = session_factory()
    adapter = registry.get("tactical")
    budget = adapter.budget(adapter.budgets[0].id)
    ctx = make_position(session, session.describe()["active_seat"])
    decision = adapter.choose_action(ctx, budget, TrustedChooseOptions())
    assert decision.action[0] in ("option", "set", "ordered", "allocate")
    with pytest.raises(AgentUnavailable):
        adapter.analyze(ctx, budget, TrustedChooseOptions())


def test_m1_pure_net_analysis(registry, session_factory) -> None:
    """M1 纯网分析给出胜率与候选先验。"""
    session = session_factory(options=CROSS_ENGINE)
    play_tactical(session, 8)
    adapter = registry.get(registry.default_id())
    budget = adapter.budget("step_greedy")
    ctx = make_position(session, session.describe()["active_seat"])
    analysis = adapter.analyze(ctx, budget, TrustedChooseOptions(top_k=5))
    assert 0.0 <= analysis.public_winrate <= 1.0
    assert analysis.top_candidates
    assert len(analysis.top_candidates) <= 5
    payload = analysis.to_json()
    assert payload["model_id"] == adapter.id


def test_m1_pure_b_uses_transition_reranker(registry, session_factory) -> None:
    """M1* Pure-B 在非强制决策帧自动开启 trans28.v1 重排旁路。"""
    session = session_factory(seed=20261212, decks=(0, 3), first_seat=0, options=CROSS_ENGINE)
    model = registry.get("v4_M1_star_pureB")
    assert model.ready
    play_tactical(session, 4)
    seen_rerank = False
    for _ in range(12):
        desc = session.describe()
        if desc.get("done"):
            break
        ctx = make_position(session, int(desc["active_seat"]))
        decision = model.choose_action(ctx, model.budget("step_greedy"), TrustedChooseOptions(top_k=5))
        assert decision.analysis is not None
        if decision.analysis.search.get("transition_reranker"):
            seen_rerank = True
            assert decision.analysis.search.get("reranker_delta_max", 0.0) > 0.0
            break
        session.apply(decision.action)
    assert seen_rerank is True


def test_m1_mcts_decision(registry, session_factory) -> None:
    """M1 多世界 MCTS 给出访问统计。"""
    session = session_factory(options=CROSS_ENGINE)
    play_tactical(session, 8)
    adapter = registry.get(registry.default_id())
    budget = adapter.budget("mcts_fast")
    ctx = make_position(session, session.describe()["active_seat"])
    decision = adapter.choose_action(ctx, budget, TrustedChooseOptions(seed=7))
    assert decision.analysis is not None
    assert decision.analysis.sims > 0
    assert decision.analysis.worlds > 0
    assert 0.0 <= decision.analysis.search_winrate <= 1.0
    session.apply(decision.action)
