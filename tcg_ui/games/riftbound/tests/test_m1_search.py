"""M1 固定选档、根推理复用和原生搜索降级回归。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tcg_ui.games.riftbound.backend.agents.m1 import _MCTS_PROFILES
from tcg_ui.games.riftbound.backend.agents.m1_search import SEARCH_LEVELS, search_main_action
from tcg_ui.games.riftbound.backend.agents.registry import AgentRegistry
from tcg_ui.games.riftbound.backend.agents.search_cache import _matches_root
from tcg_ui.games.riftbound.backend.config import M1_MODEL_ID
from tcg_ui.games.riftbound.backend.engine.session import EngineOptions, EngineSession
from tcg_ui.games.riftbound.tests.conftest import make_position, play_tactical

from ..backend.agents.trusted import TrustedChooseOptions
from .m1_deck_arena import _policy, _search


@pytest.mark.parametrize(
    ("verbs", "expected"),
    [
        ([1, 18, 19], False),
        ([2, 18, 19], False),
        ([2, 5, 18], True),
        ([2, 10], True),
        ([2, 15, 19], True),
        ([1, 5], False),
        ([21, 21], False),
        ([22, 22], False),
    ],
)
def test_fixed_main_window(verbs, expected):
    """搜索入口只由合法动作决定，帧前后的其他选项不影响当前选择"""
    first = np.array([[0, verb, 0, 0] for verb in [2, *verbs, 5]])
    paths = {"offsets": np.arange(len(first) + 1), "symbols": first}
    assert search_main_action(paths, 1, len(first) - 1) is expected


def test_reuse_is_limited_to_identical_public_root():
    """动作顺序、掩码、过渡特征、有效位、观察或世界发生变化时禁用复用。"""
    inputs = dict(
        sequences={"symbols": np.array([5, 6])},
        masks={"symbols": np.array([1, 2])},
        transition_feat=np.array([[0.2], [0.3]]),
        trans_valid=np.array([True]),
    )
    obs = {"global": np.array([3])}
    batch = dict(inputs, observation=dict(obs, slot_ids=[0]), frame_offsets=[0, 2])
    wave = dict(inputs, observation=obs, rows=[(0, 42, "enumerate", 2, 0, None)], sequence_offsets=[0, 2])
    assert _matches_root(batch, wave)
    for patch in (
        dict(sequences={"symbols": np.array([6, 5])}),
        dict(masks={"symbols": np.array([2, 1])}),
        dict(transition_feat=np.array([[0.2], [0.4]])),
        dict(trans_valid=np.array([False])),
        dict(observation={"global": np.array([4])}),
        dict(sequence_offsets=[0, 1]),
        dict(rows=[(0, 42, "enumerate", 2, 0, 0)]),
        dict(rows=[(0, 42, "beam", 2, 0, None)]),
    ):
        assert not _matches_root(batch, dict(wave, **patch))


@pytest.fixture(scope="module")
def m1(cfg, bridge, catalog):
    """小预算走真实 CPU 模型和跨引擎选票，不依赖 GPU 时钟。"""
    import torch

    registry = AgentRegistry(cfg, bridge, catalog, cfg.tournament_decks_dir)
    registry.runtime.device = torch.device("cpu")
    assert registry.get(M1_MODEL_ID).budgets[0].id == "step_greedy"
    agent = registry.get(M1_MODEL_ID)
    assert [b.id for b in agent.budgets] == ["step_greedy", "m1_standard", "m1_deep"]
    assert agent.budget("adaptive").id == "step_greedy"
    assert agent.budget("mcts_fast").id == "mcts_fast"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield agent
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def session(session_factory):
    """固定局面包含换牌、符文、迅捷蟹和强制目标。"""
    options = EngineOptions(fold_forced_single=False, fold_equivalent_runes=False, expose_mulligan=True)
    return session_factory(seed=20261212, decks=(0, 3), options=options)


def _decision(m1, session, budget="m1_standard", top_k=1):
    ctx = make_position(session, int(session.describe()["active_seat"]))
    vote = m1.choose_action(ctx, m1.budget(budget), TrustedChooseOptions(seed=42, top_k=top_k))
    session.validate(vote.action)
    analysis = vote.analysis
    assert session.step_count == ctx.step
    assert analysis.budget_id == budget
    assert analysis.best_action == analysis.top_candidates[0]["action"]
    assert len(analysis.top_candidates) <= top_k
    return analysis


@pytest.mark.parametrize("level", list(SEARCH_LEVELS))
def test_real_fixed_decision(m1, session, monkeypatch, level):
    """两档在同一主行动上跑足不同的模拟预算，候选展示数不改变选招"""
    import torch

    worlds, sims = SEARCH_LEVELS[level]
    monkeypatch.setitem(_MCTS_PROFILES, level, (worlds, sims, False, 12000))
    for step in (0, 2, 3, 4, 6):
        play_tactical(session, step - session.step_count)
        policy = _decision(m1, session, "step_greedy")
        vote = _decision(m1, session, level)
        if step != 3:
            assert vote.sims == 0 and vote.search_winrate is None
            assert vote.effective_budget == ("forced" if step == 6 else "step_greedy")
            assert vote.best_action == policy.best_action
            assert vote.search.get("plan_reason") or vote.search["fallback_reason"]
            continue
        many = _decision(m1, session, level, top_k=8)
        assert vote.effective_budget == many.effective_budget == level
        assert vote.best_action == many.best_action and vote.sims == many.sims == worlds * sims
        assert vote.worlds == worlds
        assert vote.search["root_reused"] and vote.search["transition_reranker"]
        assert vote.search["skip_forced"] and not vote.search["l1"]
        assert vote.search["quick_label"] == policy.top_candidates[0]["label_zh"]
        # 在单槽、同精度和同搜索种子下，实测工具与工作台应返回完全相同的合法动作。
        with torch.inference_mode():
            pool = m1.mirror.pool
            actions, roots = _policy(pool, [0], m1._load(), m1._runtime.device)
            assert roots == {0}
            assert m1.mirror.decode(actions[0]) == ("option", policy.best_action["payload"])
            (row,) = _search(m1._runtime._bridge, m1, pool, [0], m1._load(), 42, level)
            assert m1.mirror.decode(row["best_action"]) == ("option", vote.best_action["payload"])


def test_deadline_and_incompatible_search_preserve_policy(m1, session, monkeypatch):
    """零模拟和旧桥都保留 M1 的已评分选招，其他搜索错误正常上抛。"""
    play_tactical(session, 3)
    policy = _decision(m1, session, "step_greedy")

    def expired(*args, **kwargs):
        assert kwargs["enable_transition"]
        return SimpleNamespace(is_done=lambda: True, finish=lambda: [dict(completed_sims=0, timed_out=True)])

    def legacy(*args, **kwargs):
        raise TypeError("got an unexpected keyword argument 'enable_transition'")

    def broken(*args, **kwargs):
        raise ValueError("invalid world assignments")

    for factory in (expired, legacy, None, broken):
        bridge = SimpleNamespace(Feat4MctsBatchSearch=factory) if factory else SimpleNamespace()
        monkeypatch.setattr(m1._runtime, "_bridge", bridge)
        if factory is broken:
            with pytest.raises(ValueError, match="invalid world"):
                _decision(m1, session)
            continue
        for budget in ("m1_standard", "m1_deep", "mcts_fast"):
            analysis = _decision(m1, session, budget)
            assert analysis.best_action == policy.best_action
            assert analysis.effective_budget == "step_greedy" and analysis.search["fallback_reason"]
            assert analysis.sims == 0 and analysis.search_winrate is None and analysis.search["transition_reranker"]
            if factory is expired:
                assert analysis.search["timed_out"] and analysis.search["completed_sims"] == 0


@pytest.mark.parametrize("private", ["custom", "modified"])
def test_private_deck_never_enables_public_inventory_search(cfg, bridge, catalog, tmp_path, private):
    """自组牌或与清单指纹不同的牌组不开放库存、读牌模型或真实构筑搜索"""
    originals = sorted(cfg.tournament_decks_dir.glob("*.json"))
    for number in (0, 3):
        source = originals[number]
        (tmp_path / source.name).write_bytes(source.read_bytes())
    opponent = tmp_path / originals[3].name
    if private == "custom":
        spec = json.loads(opponent.read_bytes())
        spec["deck_id"] = "custom-private"
        spec["deck"]["metadata"]["origin_kind"] = "custom"
        opponent.unlink()
        (tmp_path / "custom-private.json").write_text(json.dumps(spec), encoding="utf8")
    else:
        opponent.write_bytes(opponent.read_bytes() + b"\n")
    opts = EngineOptions(fold_forced_single=False, fold_equivalent_runes=False, expose_mulligan=True)
    session = EngineSession(bridge, cfg.pack_path, tmp_path, (0, 1), 20261212, 0, opts)
    registry = AgentRegistry(cfg, bridge, catalog, tmp_path)
    model = registry.get(M1_MODEL_ID)
    play_tactical(session, 3)
    ctx = make_position(session, int(session.describe()["active_seat"]))
    response = model.analyze(ctx, model.budget("m1_standard"), TrustedChooseOptions(top_k=2))
    assert not model.mirror.public_decklists
    assert response.sims == 0 and response.effective_budget == "step_greedy"
    assert "闭表" in response.search["fallback_reason"]
    assert response.belief == [] and response.belief_meta["state"] == "unavailable"
    assert registry.runtime.hand_reader._net is None
    assert not {"seed", "history", "deck_indices", "private", "privileged"}.intersection(response.to_json())
