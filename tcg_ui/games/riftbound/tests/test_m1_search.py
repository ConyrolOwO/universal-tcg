"""M1 固定选档、根推理复用和原生搜索降级回归。"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from tcg_ui.games.riftbound.backend.agents.m1 import _MCTS_PROFILES
from tcg_ui.games.riftbound.backend.agents.m1_search import SEARCH_LEVELS, plan_dynamic_search, search_main_action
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
        assert vote.search["skip_forced"] and vote.search["l1"]
        assert vote.search["l1_rows"] > 0 and vote.search["l1_hits"] >= 0
        assert vote.search["plan_tier"] >= 1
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
def test_private_deck_never_enables_public_inventory_search(cfg, bridge, catalog, tmp_path, monkeypatch, private):
    """自组牌或与清单指纹不同的牌组绝不开放公开库存或读牌模型，仅经闭表后验执行多世界搜索"""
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
    worlds, sims = SEARCH_LEVELS["m1_standard"]
    monkeypatch.setitem(_MCTS_PROFILES, "m1_standard", (worlds, sims, False, 12000))
    opts = EngineOptions(fold_forced_single=False, fold_equivalent_runes=False, expose_mulligan=True)
    session = EngineSession(bridge, cfg.pack_path, tmp_path, (0, 1), 20261212, 0, opts)
    registry = AgentRegistry(cfg, bridge, catalog, tmp_path)
    model = registry.get(M1_MODEL_ID)
    play_tactical(session, 3)
    ctx = make_position(session, int(session.describe()["active_seat"]))
    response = model.analyze(ctx, model.budget("m1_standard"), TrustedChooseOptions(seed=42, top_k=2))
    assert not model.mirror.public_decklists
    assert response.effective_budget == "m1_standard"
    assert response.worlds == worlds and response.sims == worlds * sims
    assert response.search_winrate is not None and 0.0 <= response.search_winrate <= 1.0
    closed_meta = response.search["closed_posterior"]
    assert closed_meta["mode"] == "closed_posterior"
    assert closed_meta["template_worlds"] + closed_meta["synthetic_worlds"] == worlds
    assert response.search["l1"] and response.search["transition_reranker"]
    assert response.belief == [] and response.belief_meta["state"] == "unavailable"
    assert "闭表" in response.belief_meta["reason"]
    assert registry.runtime.hand_reader._net is None
    payload = response.to_json()
    assert not {"seed", "history", "deck_indices", "private", "privileged"}.intersection(payload)
    assert "custom-private" not in json.dumps(payload, ensure_ascii=False)


def _make_s4_fixture(verbs: list[int]) -> tuple[dict, dict]:
    """构造用于验证 S4 分歧判定的常规非赛点公开观测与路径表。"""
    syms = np.array([[0, verb, 0, 0] for verb in verbs], dtype=np.int64)
    seqs = {"offsets": np.arange(len(verbs) + 1, dtype=np.int64), "symbols": syms}
    g = np.zeros((1, 19), dtype=np.int64)
    g[0, 0] = 2  # turn=2，不触发 S3/S6
    g[0, 5] = 0  # Main
    gp = np.zeros((2, 33), dtype=np.int64)
    gp[0, 0], gp[0, 3], gp[0, 7] = 1, 6, 2
    gp[1, 0], gp[1, 3], gp[1, 7], gp[1, 9] = 0, 6, 1, 3
    obs = {"global": g, "global_player": gp, "entity_dyn": np.zeros((2, 39), dtype=np.int64)}
    return obs, seqs


def test_s4_ignores_low_prob_tail_noise_and_top1_reinforcement() -> None:
    """低概率尾部废招剧烈波动或重排顺向强化 top1 时，绝不误触发 S4_policy_trans_div。"""
    obs, seqs = _make_s4_fixture([2, 5, 10, 15, 18])

    # 1) 尾部废招（p_base=0.005/0.015）出现 -4.5 / +2.0 重排剧烈波动（全局 max|delta|=4.5 >= 1.5），
    #    但重排后仍低于 5% 门槛且不影响 Top-1/Top-2，严禁误触发 S4。
    p_base = np.array([0.75, 0.20, 0.03, 0.015, 0.005], dtype=np.float64)
    log_pi_base = np.log(p_base)
    raw_delta = np.array([0.0, -0.2, 0.0, -4.5, +1.8], dtype=np.float64)
    logits_final = log_pi_base + raw_delta
    log_pi_final = logits_final - float(np.log(np.exp(logits_final).sum()))
    plan_tail = plan_dynamic_search(
        obs,
        seqs,
        0,
        5,
        log_pi_base=log_pi_base,
        log_pi_final=log_pi_final,
        reranker_delta_max=float(np.abs(raw_delta).max()),
        trans_valid=True,
    )
    assert "S4_policy_trans_div" not in plan_tail.signals
    assert plan_tail.tier == 1

    # 2) 重排打压次选（-3.0）以顺向强化 base_top1（0.65 -> 0.94），两者意见一致，也不应触发 S4。
    p_agree = np.array([0.65, 0.25, 0.06, 0.02, 0.02], dtype=np.float64)
    lp_agree_base = np.log(p_agree)
    delta_agree = np.array([+0.2, -3.0, -1.0, 0.0, 0.0], dtype=np.float64)
    lf_agree = lp_agree_base + delta_agree
    lp_agree_final = lf_agree - float(np.log(np.exp(lf_agree).sum()))
    plan_agree = plan_dynamic_search(
        obs,
        seqs,
        0,
        5,
        log_pi_base=lp_agree_base,
        log_pi_final=lp_agree_final,
        reranker_delta_max=3.0,
        trans_valid=True,
    )
    assert "S4_policy_trans_div" not in plan_agree.signals
    assert plan_agree.tier == 1


def test_s4_triggers_on_competitive_top_k_divergence_or_flip() -> None:
    """有效 Top-K 竞争候选与 top1 在 trans28 上发生首选翻转或显著反超时，精准触发 S4_policy_trans_div。"""
    obs, seqs = _make_s4_fixture([2, 5, 10, 15, 18])

    # 1) 有效 Top-2（p_base=0.14 >= 5%）在 trans28 上相对 top1 净重排优势达 +1.7 >= 1.5（逼近反超）-> 触发 S4。
    p_base = np.array([0.78, 0.14, 0.05, 0.02, 0.01], dtype=np.float64)
    lp_base = np.log(p_base)
    delta_challenge = np.array([-0.3, +1.4, 0.0, 0.0, 0.0], dtype=np.float64)
    lf_challenge = lp_base + delta_challenge
    lp_final = lf_challenge - float(np.log(np.exp(lf_challenge).sum()))
    plan_challenge = plan_dynamic_search(
        obs,
        seqs,
        0,
        5,
        log_pi_base=lp_base,
        log_pi_final=lp_final,
        reranker_delta_max=1.4,
        trans_valid=True,
    )
    assert "S4_policy_trans_div" in plan_challenge.signals
    assert plan_challenge.tier == 2

    # 2) 重排后首选直接由动作 0 翻转为动作 1（argmax flip）-> 即使幅度温和也精准触发 S4。
    lp_flip_base = np.log(np.array([0.48, 0.44, 0.04, 0.02, 0.02], dtype=np.float64))
    lp_flip_final = np.log(np.array([0.42, 0.50, 0.04, 0.02, 0.02], dtype=np.float64))
    plan_flip = plan_dynamic_search(
        obs,
        seqs,
        0,
        5,
        log_pi_base=lp_flip_base,
        log_pi_final=lp_flip_final,
        reranker_delta_max=0.3,
        trans_valid=True,
    )
    assert "S4_policy_trans_div" in plan_flip.signals
    assert plan_flip.tier == 2

    # 3) 原本低先验动作（0.01）被 trans28 大幅拉升进入有效竞争 Top-2（>= 5%）-> 绝不漏检。
    lp_surprise_base = np.log(np.array([0.82, 0.15, 0.01, 0.01, 0.01], dtype=np.float64))
    delta_surprise = np.array([0.0, 0.0, +4.0, 0.0, 0.0], dtype=np.float64)
    lf_surprise = lp_surprise_base + delta_surprise
    lp_surprise_final = lf_surprise - float(np.log(np.exp(lf_surprise).sum()))
    plan_surprise = plan_dynamic_search(
        obs,
        seqs,
        0,
        5,
        log_pi_base=lp_surprise_base,
        log_pi_final=lp_surprise_final,
        reranker_delta_max=4.0,
        trans_valid=True,
    )
    assert "S4_policy_trans_div" in plan_surprise.signals
    assert plan_surprise.tier == 2
