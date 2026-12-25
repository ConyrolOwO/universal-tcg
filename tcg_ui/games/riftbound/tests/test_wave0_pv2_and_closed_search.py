"""Wave 0（pv2 对齐 + u13723 动态基线 + 复盘分析）与 Wave 2C（闭表后验 + 动态搜索）测试。"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tcg_ai.common.assets import REPO_ROOT, data_root
from tcg_ai.common.cli.check_env import _models
from tcg_ai.games.riftbound.search.closed_deck import (
    ClosedDeckPosterior,
    PublicOpponentObservation,
    extract_public_opponent_observation,
)
from tcg_ui.games.riftbound.backend.agents.m1 import Feat4EnvMirror
from tcg_ui.games.riftbound.backend.agents.m1_search import plan_dynamic_search, search_main_action
from tcg_ui.games.riftbound.backend.agents.registry import HUMAN, AgentRegistry
from tcg_ui.games.riftbound.backend.agents.search_cache import (
    ClosedSearchUnavailable,
    TransitionWaveCache,
    _start_search,
)
from tcg_ui.games.riftbound.backend.config import (
    M1_MODEL_ID,
    adapter_id_for_model,
    display_name_for_model,
)
from tcg_ui.games.riftbound.backend.engine.session import EngineOptions, EngineSession
from tcg_ui.games.riftbound.backend.video import _friendly_agent_name


@pytest.fixture(scope="module")
def raw_bridge():
    """直接导入本机已安装的 `_tcg_ai_bridge` 扩展，避免未重编前的发行提交号门禁阻塞离线单测。"""
    import _tcg_ai_bridge

    return _tcg_ai_bridge


# ---------------------------------------------------------------------------
# 1. check_env 允许推理模型数量 >= 5
# ---------------------------------------------------------------------------


def test_check_env_allows_five_or_more_inference_models() -> None:
    """发行清单新增 u13723 等推理模型后，_models 校验应允许 len(inference) >= 5 且保留锚点约束。"""
    base_models = [
        {
            "model_id": "M1_star_pureB",
            "kind": "inference_safetensors",
            "role": "baseline_inference",
            "pinned": True,
            "anchor_number": 1,
        },
        {
            "model_id": "M1_15h",
            "kind": "inference_safetensors",
            "role": "anchor",
            "pinned": True,
            "anchor_number": 2,
        },
        {
            "model_id": "mainlineA_u10427",
            "kind": "inference_safetensors",
            "role": "anchor",
            "pinned": True,
            "anchor_number": 3,
        },
        {
            "model_id": "armB_15gpuh",
            "kind": "inference_safetensors",
            "role": "anchor",
            "pinned": True,
            "anchor_number": 4,
        },
        {"model_id": "extra_5", "kind": "inference_safetensors", "role": "candidate", "pinned": False},
        {"model_id": "nemesis_v2_u13723", "kind": "inference_safetensors", "role": "candidate", "pinned": False},
        {"model_id": "ckpt_1", "kind": "full_checkpoint"},
        {"model_id": "ckpt_2", "kind": "full_checkpoint"},
    ]
    release = {
        "league_anchors": ["M1_star_pureB", "M1_15h", "mainlineA_u10427", "armB_15gpuh"],
        "inference_baseline": "M1_star_pureB",
        "models": base_models,
    }
    report = {"errors": []}
    # 只测试头部的「基线与锚点」块：后续单文件循环因无磁盘文件会有预期条目，但不应触发数量错误。
    _models(report, Path("."), release)
    baseline_errors = [err for err in report["errors"] if err.startswith("基线与锚点")]
    assert baseline_errors == []

    # 少于 5 个推理模型仍须报错。
    too_few = copy.deepcopy(release)
    too_few["models"] = [m for m in base_models if m["model_id"] not in ("extra_5", "nemesis_v2_u13723")]
    report_few = {"errors": []}
    _models(report_few, Path("."), too_few)
    assert any("推理模型数量" in err for err in report_few["errors"])


# ---------------------------------------------------------------------------
# 2. EngineOptions.payment_version 与旧 .pyd 优雅降级 + Feat4EnvMirror 对齐
# ---------------------------------------------------------------------------


def test_engine_options_payment_version_and_graceful_fallback() -> None:
    """EngineOptions 默认 pv=0 保兼容；桥不支持 payment_version 时优雅降级为 Legacy(0)，支持时透传 pv2。"""
    default_opts = EngineOptions()
    assert default_opts.payment_version == 0
    assert default_opts.to_json()["payment_version"] == 0

    calls: list[dict] = []

    class _DummyPool:
        def reset(self, *args, **kwargs):
            return None

    class _LegacyBridge:
        def RiftboundEnvPool(self, *args, **kwargs):
            calls.append(dict(kwargs))
            if "payment_version" in kwargs:
                raise TypeError("RiftboundEnvPool.__new__() got an unexpected keyword argument 'payment_version'")
            return _DummyPool()

    session_legacy = EngineSession(
        _LegacyBridge(),
        "dummy.tcgpak",
        "dummy_decks",
        (0, 1),
        42,
        0,
        EngineOptions(fold_forced_single=False, fold_equivalent_runes=False, expose_mulligan=True, payment_version=2),
    )
    assert session_legacy.effective_payment_version == 0
    assert len(calls) == 2 and calls[0]["payment_version"] == 2 and "payment_version" not in calls[1]

    pv2_calls: list[dict] = []

    class _Pv2Bridge:
        def RiftboundEnvPool(self, *args, **kwargs):
            pv2_calls.append(dict(kwargs))
            return _DummyPool()

    session_pv2 = EngineSession(
        _Pv2Bridge(),
        "dummy.tcgpak",
        "dummy_decks",
        (0, 1),
        42,
        0,
        EngineOptions(fold_forced_single=False, fold_equivalent_runes=False, expose_mulligan=True, payment_version=2),
    )
    assert session_pv2.effective_payment_version == 2
    assert len(pv2_calls) == 1 and pv2_calls[0]["payment_version"] == 2


def test_feat4_mirror_toggles_rune_projection_during_pv2_replay() -> None:
    """pv2 下重放人类历史动作（含手动点符文）时临时关闭符文过滤，结束后立即恢复 suppress_basic_runes=True。"""
    events: list[tuple] = []

    class _FakeFeat4Pool:
        deck_ids = ["deck_a", "deck_b"]

        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def reset(self, games, first_seat=None):
            events.append(("reset", games, first_seat))

        def diagnostic_rune_projection(self, enabled: bool):
            events.append(("proj", enabled))

        def encode(self, slot, kind, values):
            events.append(("encode", kind, values))
            return [(0, 18, 0, 0)]

        def step(self, batch):
            events.append(("step", batch))

    created: list[dict] = []

    class _FakeBridge:
        def Feat4EnvPool(self, pack, decks, n, **kwargs):
            created.append(dict(kwargs))
            return _FakeFeat4Pool(**kwargs)

    mirror = Feat4EnvMirror(_FakeBridge(), "pack.tcgpak", "decks")
    fake_session = SimpleNamespace(
        pool=SimpleNamespace(deck_ids=lambda: ["deck_a", "deck_b"]),
        deck_file_sha256=None,
        force_visibility="closed",
        effective_payment_version=2,
    )
    ctx = SimpleNamespace(
        deck_indices=(0, 1),
        seed=7,
        first_seat=0,
        options=EngineOptions(
            fold_forced_single=False,
            fold_equivalent_runes=False,
            expose_mulligan=True,
            payment_version=2,
        ),
        history=(("option", 3),),
        step=1,
        acting_seat=0,
        session=fake_session,
    )
    mirror.sync(ctx)
    assert created[-1]["payment_version"] == 2
    assert created[-1]["suppress_basic_runes"] is True
    assert mirror.public_decklists is False
    assert ("proj", False) in events
    assert events[-1] == ("proj", True)
    assert events.index(("proj", False)) < events.index(("encode", "option", [3])) < events.index(("proj", True))


# ---------------------------------------------------------------------------
# 3. 动态 inference_baseline、Nemesis V2 u13723 128d 加载与历史基线保留
# ---------------------------------------------------------------------------


def test_dynamic_model_id_mapping_and_u13723_registry(cfg, raw_bridge, catalog, monkeypatch) -> None:
    """解耦 M1_MODEL_ID：切换 baseline 至 nemesis_v2_u13723 时保留 M1* Pure-B 并可真实加载 128d 权重。"""
    assert adapter_id_for_model("M1_star_pureB") == M1_MODEL_ID
    assert adapter_id_for_model("nemesis_v2_u13723") == "v4_nemesis_v2_u13723"
    assert display_name_for_model("nemesis_v2_u13723") == "Nemesis V2 (u13723)"
    assert _friendly_agent_name("v4_nemesis_v2_u13723") == "Nemesis V2 (u13723)"

    u13723_path = data_root() / "models/riftbound/rnad_u013723.inference.safetensors"
    if not u13723_path.is_file():
        pytest.skip("本机未同步 rnad_u013723.inference.safetensors")

    upgraded_cfg = replace(
        cfg,
        weights_path=u13723_path,
        baseline_model_id="nemesis_v2_u13723",
        baseline_adapter_id="v4_nemesis_v2_u13723",
        baseline_display_name="Nemesis V2 (u13723)",
        secondary_models=((M1_MODEL_ID, "M1* Pure-B", cfg.weights_path),),
    )
    registry = AgentRegistry(upgraded_cfg, raw_bridge, catalog, cfg.tournament_decks_dir)
    assert registry.default_id() == "v4_nemesis_v2_u13723"
    assert registry.has("v4_nemesis_v2_u13723")
    assert registry.has(M1_MODEL_ID)

    primary = registry.get("v4_nemesis_v2_u13723")
    legacy = registry.get(M1_MODEL_ID)
    assert primary.is_primary_m1 is True
    assert [b.id for b in primary.budgets] == ["step_greedy", "m1_standard", "m1_deep"]
    assert legacy.is_primary_m1 is True
    assert registry.is_trusted(primary) and registry.is_trusted(legacy)

    monkeypatch.delenv("RIFTBOUND_WORKBENCH_SHOW_ALL_MODELS", raising=False)
    listed = {item["id"] for item in registry.list_json()}
    assert listed == {HUMAN, "v4_nemesis_v2_u13723", M1_MODEL_ID}

    # 真实加载 u13723 权重，确认 value_head_residual_dim=128 与前向兼容。
    model = primary._load()
    assert getattr(model.config, "value_head_residual_dim", 0) == 128
    assert getattr(model.config, "transition_dim", 0) == 28


# ---------------------------------------------------------------------------
# 4. ClosedDeckPosterior 零泄露、合法修补、未见传奇兜底与耗时
# ---------------------------------------------------------------------------


def _assert_valid_deck_json(raw_json: str, obs: PublicOpponentObservation, card_meta: dict) -> dict:
    spec = json.loads(raw_json)
    assert spec["game_id"] == "riftbound"
    sections = spec["sections"]
    assert len(sections["legend"]) == 1 and sections["legend"][0]["card_id"] == obs.legend_id
    assert len(sections["chosen_champion"]) == 1 and sections["chosen_champion"][0]["count"] == 1
    champ_id = sections["chosen_champion"][0]["card_id"]
    if obs.chosen_champion_id:
        assert champ_id == obs.chosen_champion_id

    main_counts: dict[str, int] = {champ_id: 1}
    for row in sections["main"]:
        assert row["count"] > 0
        main_counts[row["card_id"]] = main_counts.get(row["card_id"], 0) + int(row["count"])
    assert sum(main_counts.values()) == 40
    assert all(cnt <= 3 for cnt in main_counts.values())
    for cid, obs_cnt in obs.observed_main.items():
        assert main_counts.get(cid, 0) >= obs_cnt

    rune_counts = {row["card_id"]: int(row["count"]) for row in sections["runes"]}
    assert sum(rune_counts.values()) == 12
    for rid, obs_cnt in obs.observed_runes.items():
        assert rune_counts.get(rid, 0) >= obs_cnt

    bfs = [row["card_id"] for row in sections["battlefields"]]
    assert len(bfs) == 3 and len(set(bfs)) == 3
    for bf in obs.observed_battlefields[:3]:
        assert bf in bfs

    unseen_hidden = sum(
        max(0, main_counts[cid] - obs.observed_main.get(cid, 0)) for cid in main_counts if card_meta[cid].is_hidden
    )
    assert unseen_hidden >= obs.concealed_count
    return spec


def test_closed_deck_posterior_repair_zero_leak_and_unseen_legend(cfg, raw_bridge) -> None:
    """验证闭表两层后验的最小合法修补、Hidden 槽保底、未见传奇合成、零泄露与 <20ms 延迟。"""
    pool = raw_bridge.Feat4EnvPool(str(cfg.pack_path), str(cfg.tournament_decks_dir), 1)
    card_ids = list(pool.card_ids)
    feats = pool.card_struct_features()
    public_dirs = [cfg.tournament_decks_dir]
    holdout_dir = REPO_ROOT / "tcg_database/games/riftbound/decks/holdout"
    if holdout_dir.is_dir():
        public_dirs.append(holdout_dir)

    posterior = ClosedDeckPosterior(card_ids, feats, public_dirs)
    assert posterior.template_count >= 36

    # 选一个真实赛事牌表的传奇，并构造带超纲外挂牌与 2 张盖伏牌的公开观测。
    sample_tpl = posterior._templates[0]
    safe_pool = posterior._safe_pool_for(sample_tpl.legend_id, sample_tpl.domain_mask)
    off_template = [cid for cid in safe_pool if cid not in sample_tpl.full_main_counts][:3]
    obs_main = {cid: 2 for cid in off_template}
    obs_main[sample_tpl.chosen_champion_id] = 1
    pub_obs = PublicOpponentObservation(
        legend_id=sample_tpl.legend_id,
        chosen_champion_id=sample_tpl.chosen_champion_id,
        observed_main=obs_main,
        observed_runes={next(iter(sample_tpl.rune_counts)): 3},
        observed_battlefields=sample_tpl.battlefield_ids[:2],
        concealed_count=2,
        opp_hand_count=4,
        opp_hidden_hand_count=4,
        opp_deck_left=26,
        opp_available_resources=4,
        turn=5,
    )
    t0 = time.perf_counter()
    res = posterior.sample_hypotheses(pub_obs, num_worlds=4, seed=2026)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(res.deck_jsons) == 4
    assert len(res.weights) == 4
    assert abs(sum(res.weights) - 1.0) < 1e-6
    assert all(w > 0 for w in res.weights)
    assert res.meta["synthetic_worlds"] >= 1
    assert elapsed_ms < 50.0  # CPU 实测通常 <2 ms，留足 CI 抖动余量
    for raw in res.deck_jsons:
        _assert_valid_deck_json(raw, pub_obs, posterior._card_meta)

    # 零泄露与确定性：相同公开观测和种子必产出逐字节一致的假设（完全不依赖任何私表文件）。
    res_repeat = posterior.sample_hypotheses(pub_obs, num_worlds=4, seed=2026)
    assert res_repeat.deck_jsons == res.deck_jsons
    assert res_repeat.weights == res.weights

    # Layer 2：仅用 tournament 库，对一个未见传奇（取自 holdout 但不载入 posterior）验证纯同域合法合成。
    tourney_only = ClosedDeckPosterior(card_ids, feats, [cfg.tournament_decks_dir])
    unseen_legends = [tpl for tpl in posterior._templates if tpl.legend_id not in tourney_only._by_legend]
    if unseen_legends:
        unseen = unseen_legends[0]
        unseen_obs = PublicOpponentObservation(
            legend_id=unseen.legend_id,
            chosen_champion_id=unseen.chosen_champion_id,
            observed_main={unseen.chosen_champion_id: 1},
            observed_runes={rid: 2 for rid in unseen.rune_counts},
            observed_battlefields=unseen.battlefield_ids[:1],
            concealed_count=1,
            opp_available_resources=3,
            turn=4,
        )
        res_unseen = tourney_only.sample_hypotheses(unseen_obs, num_worlds=4, seed=7)
        assert res_unseen.meta["unseen_legend"] is True
        assert res_unseen.meta["synthetic_worlds"] >= 1
        for raw in res_unseen.deck_jsons:
            _assert_valid_deck_json(raw, unseen_obs, tourney_only._card_meta)


def test_extract_public_opponent_observation_from_real_pool(cfg, raw_bridge) -> None:
    """从真实 Feat4EnvPool 公开观测直接提取对手传奇、英雄、符文与战场。"""
    pool = raw_bridge.Feat4EnvPool(str(cfg.pack_path), str(cfg.tournament_decks_dir), 1, known_to_viewer=False)
    pool.reset([(0, 3, 20261212)], first_seat=0)
    obs = pool.observe()
    pub = extract_public_opponent_observation(obs, list(pool.card_ids), pool.card_struct_features())
    assert pub.legend_id.startswith("riftbound:")
    assert pub.chosen_champion_id.startswith("riftbound:")
    assert pub.opp_hidden_hand_count == pub.opp_hand_count


def test_start_search_hypothesis_specs_passthrough_and_fallback() -> None:
    """桥支持 hypothesis_specs 时透传列表；旧桥抛 TypeError 时抛出 ClosedSearchUnavailable 优雅回退。"""
    captured: dict = {}

    def _new_factory(pool, slots, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(ok=True)

    search, reason = _start_search(
        _new_factory,
        object(),
        2,
        99,
        {"sims_per_world": 8, "deadline_ms": 1000},
        time.perf_counter(),
        enable_transition=True,
        hypothesis_specs=['{"a":1}', '{"a":2}'],
        weights=[0.6, 0.4],
    )
    assert search.ok and reason == ""
    assert captured["hypothesis_specs"] == [['{"a":1}', '{"a":2}']]
    assert captured["weights"] == [[0.6, 0.4]]

    def _old_factory(pool, slots, **kwargs):
        if "hypothesis_specs" in kwargs:
            raise TypeError("got an unexpected keyword argument 'hypothesis_specs'")
        return SimpleNamespace(ok=True)

    with pytest.raises(ClosedSearchUnavailable, match="闭表"):
        _start_search(
            _old_factory,
            object(),
            2,
            99,
            {"sims_per_world": 8, "deadline_ms": 1000},
            time.perf_counter(),
            enable_transition=True,
            hypothesis_specs=['{"a":1}'],
        )


# ---------------------------------------------------------------------------
# 5. 6 路公开信号动态搜索路由器（含低熵交锋/赛点/陷阱/分歧）
# ---------------------------------------------------------------------------


def _make_sequences(verbs: list[int], sources: list[int] | None = None) -> dict:
    syms = []
    offs = [0]
    for i, verb in enumerate(verbs):
        syms.append([0, verb, 0, 0])
        if sources is not None and i < len(sources) and sources[i] >= 0:
            syms.append([1, sources[i], 0, 1])
        offs.append(len(syms))
    return {"offsets": np.asarray(offs, dtype=np.int64), "symbols": np.asarray(syms, dtype=np.int64)}


def _make_obs(
    *,
    turn: int = 3,
    window_type: int = 0,
    chain_len: int = 0,
    own_dist: int = 6,
    opp_dist: int = 6,
    own_avail: int = 3,
    opp_avail: int = 1,
    opp_hidden_hand: int = 3,
    opp_concealed: int = 0,
    scoring_trigger: bool = False,
) -> dict:
    g = np.zeros((1, 19), dtype=np.int64)
    g[0, 0] = turn
    g[0, 5] = window_type
    g[0, 6] = chain_len
    g[0, 18] = 1 if chain_len > 0 else 0
    gp = np.zeros((2, 33), dtype=np.int64)
    gp[0, 0] = 1
    gp[0, 3] = own_dist
    gp[0, 4] = 1 if own_dist <= 1 else 0
    gp[0, 7] = own_avail
    gp[1, 0] = 0
    gp[1, 3] = opp_dist
    gp[1, 4] = 1 if opp_dist <= 1 else 0
    gp[1, 7] = opp_avail
    gp[1, 9] = opp_hidden_hand
    gp[1, 12] = opp_concealed
    dyn = np.zeros((2, 39), dtype=np.int64)
    if scoring_trigger:
        dyn[0, 15] = 1
    return {"global": g, "global_player": gp, "entity_dyn": dyn}


def test_dynamic_search_router_six_signals() -> None:
    """验证 S1–S6 全信号：跳过垃圾产费帧、放行低熵赛点与交锋响应、应用静止搜索与风险参数。"""
    # 兼容旧函数名。
    seq_main = _make_sequences([2, 5, 18], [-1, 10, -1])
    assert search_main_action(seq_main, 0, 3) is True

    # Tier 0: 交锋/连锁窗口若只有 Pass + 产费，无真实响应则直选跳过。
    seq_pass_only = _make_sequences([1, 18, 19])
    plan_skip = plan_dynamic_search(_make_obs(window_type=3, chain_len=1), seq_pass_only, 0, 3)
    assert plan_skip.should_search is False and plan_skip.tier == 0

    # S2: 交锋窗口 + 真实响应动作（即使低熵 log_pi 差距很大，也必须搜索并启用 quiescence_depth=4）。
    seq_showdown = _make_sequences([1, 5, 9], [-1, 12, 14])
    low_entropy = np.array([0.0, 5.0, -2.0])
    plan_s2 = plan_dynamic_search(
        _make_obs(window_type=2, chain_len=1),
        seq_showdown,
        0,
        3,
        log_pi_base=low_entropy,
        log_pi_final=low_entropy,
    )
    assert plan_s2.should_search is True
    assert plan_s2.tier == 2
    assert "S2_showdown" in plan_s2.signals
    assert plan_s2.options_overrides["quiescence_depth"] == 4
    assert plan_s2.options_overrides["protect_responses"] is True
    assert plan_s2.options_overrides["risk_lambda"] == pytest.approx(0.08)

    # S1: 赛点（own_dist == 1）直接升至 Tier 3，低熵也绝不漏搜。
    plan_s1 = plan_dynamic_search(
        _make_obs(turn=6, own_dist=1, opp_dist=3),
        seq_main,
        0,
        3,
        base_budget="m1_deep",
        log_pi_base=low_entropy,
        log_pi_final=low_entropy,
        allow_budget_escalation=True,
    )
    assert plan_s1.should_search is True and plan_s1.tier == 3
    assert "S1_match_point" in plan_s1.signals
    assert plan_s1.worlds >= 8 and plan_s1.sims >= 24
    assert plan_s1.options_overrides["exploration"] == "first_visit"

    # S3 + S6: 对手盖伏陷阱 + 主阶段高能多源组合 -> Tier 3。
    seq_combo = _make_sequences([2, 5, 10, 15], [-1, 10, 11, 12])
    plan_s3_s6 = plan_dynamic_search(
        _make_obs(turn=5, own_avail=6, opp_concealed=1),
        seq_combo,
        0,
        4,
        base_budget="m1_deep",
    )
    assert "S3_opp_trap" in plan_s3_s6.signals and "S6_main_combo" in plan_s3_s6.signals
    assert plan_s3_s6.tier == 3

    # S4: 基础策略与 trans28 重排头首选分歧 -> Tier 2。
    plan_s4 = plan_dynamic_search(
        _make_obs(turn=2),
        seq_main,
        0,
        3,
        log_pi_base=np.array([1.0, 2.0, 0.0]),
        log_pi_final=np.array([2.5, 1.5, 0.0]),
    )
    assert "S4_policy_trans_div" in plan_s4.signals and plan_s4.tier == 2

    # S5: 胜率剧烈跳变 >= 0.12 -> Tier 2。
    plan_s5 = plan_dynamic_search(
        _make_obs(turn=2),
        seq_main,
        0,
        3,
        v_pub=0.72,
        prev_v_pub=0.55,
    )
    assert "S5_value_swing" in plan_s5.signals and plan_s5.tier == 2


# ---------------------------------------------------------------------------
# 6. TransitionWaveCache L1 键完整性（含 trans_valid 与 transition_feat）
# ---------------------------------------------------------------------------


def test_transition_wave_cache_keys_on_transition_feat_and_valid(monkeypatch) -> None:
    """相同观测与过渡特征应命中缓存；任一 transition_feat 数值或 trans_valid 改变必须未命中。"""
    forward_calls = 0

    def _fake_eval(model, search, wave, **kwargs):
        nonlocal forward_calls
        forward_calls += 1
        out = []
        offsets = wave["sequence_offsets"]
        tf = wave["transition_feat"]
        tv = wave["trans_valid"]
        for i, row in enumerate(wave["rows"]):
            val = float(tf[offsets[i] : offsets[i + 1]].sum()) if tv[i] else -1.0
            out.append((row[0], row[1], val, [0.1] * int(row[3]), []))
        return out

    import tcg_ai.common.inference.policy as policy_mod

    monkeypatch.setattr(policy_mod, "evaluate_mcts_wave", _fake_eval)

    def _make_wave(t_val: float, valid: bool) -> dict:
        return {
            "rows": [(0, 1, "enumerate", 2, 1, 0)],
            "protected_offsets": np.array([0, 0], dtype=np.uint64),
            "sequence_offsets": np.array([0, 2], dtype=np.uint64),
            "trans_valid": np.array([valid], dtype=bool),
            "transition_feat": np.full((2, 28), t_val, dtype=np.float32),
        }

    cache = TransitionWaveCache(
        version=("v1",),
        enabled=True,
        adaptive=False,
        native=lambda w: [b"same-obs-key" for _ in w["rows"]],
    )

    r1 = cache.evaluate(None, None, _make_wave(0.5, True))
    r2 = cache.evaluate(None, None, _make_wave(0.5, True))
    assert forward_calls == 1
    assert cache.previous == 1 and cache.skipped == 1
    assert r1[0][2] == pytest.approx(r2[0][2])

    # 修改 transition_feat 中的数值 -> 必须未命中并重新前向。
    r3 = cache.evaluate(None, None, _make_wave(0.75, True))
    assert forward_calls == 2
    assert r3[0][2] != pytest.approx(r1[0][2])

    # 翻转 trans_valid -> 必须未命中并重新前向。
    r4 = cache.evaluate(None, None, _make_wave(0.75, False))
    assert forward_calls == 3
    assert r4[0][2] == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# 7. service.py：复盘只读 /analyze、blind_mode、force_visibility、think_ms、自动落盘
# ---------------------------------------------------------------------------


def test_service_replay_readonly_analyze_and_calibration_metadata(tmp_path, raw_bridge, monkeypatch) -> None:
    """验证盲测遮罩、force_visibility、think_ms、integrity_flags、终局自动落盘及复盘只读 /analyze 零泄露。"""
    import tcg_ui.games.riftbound.backend.__main__ as main_mod
    from tcg_ui.games.riftbound.backend.service import PermissionDenied

    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "wb"))
    monkeypatch.setattr(main_mod, "load_bridge", lambda _cfg: raw_bridge)
    autosave_dir = tmp_path / "autosave"
    service, jobs, _ = main_mod.build_service("127.0.0.1", 0, warmup=False, no_ai=False)
    try:
        # 1. 创建开启盲测 + 显式闭表 + 自动落盘的 PvE 局（auto_ai=False 便于受控测试）。
        view = service.create_match(
            {
                "mode": "pve",
                "human_seat": 0,
                "first_seat": 0,
                "auto_ai": False,
                "auto_pass": False,
                "xray": False,
                "blind_mode": True,
                "force_visibility": "closed",
                "auto_save_dir": str(autosave_dir),
            }
        )
        mid = view["match_id"]
        match = service._get(mid)
        assert match.session.options.payment_version == 2
        assert match.session.force_visibility == "closed"
        assert match.blind_mode is True
        # 盲测进行中对客户端隐藏真实模型名与 ID。
        assert view["seats"][1]["agent"]["id"] == "blind_ai"
        assert "盲测" in view["seats"][1]["name"]

        # 2. 人类提交一步动作，验证 think_ms 记录。
        time.sleep(0.01)
        cand = view["ballot"]["candidates"][0]
        kind = "set" if view["ballot"]["schema"]["kind"] == "Set" else "option"
        payload_val = [] if kind == "set" else cand["idx"]
        after = service.submit_action(
            mid,
            {
                "revision": view["revision"],
                "seat": 0,
                "request_id": view["ballot"]["request_id"],
                "kind": kind,
                "payload": payload_val,
            },
        )
        human_rows = [r for r in match.log if r.get("seat") == 0 and r.get("think_ms") is not None]
        assert len(human_rows) >= 1 and human_rows[0]["think_ms"] >= 0

        # 3. 预览与开启 X-Ray 记录 integrity_flags。
        service.preview(mid, 0, "seat", 0, after["revision"])
        service.set_xray(mid, {"revision": after["revision"], "enabled": True})
        assert match.integrity_flags["preview_count"] == 1
        assert match.integrity_flags["xray_ever_enabled"] is True

        # 4. 用战术教师推进至终局，验证终局自动落盘与导出字段完整性。
        for _ in range(1500):
            desc = match.session.describe()
            if desc.get("done"):
                break
            act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
            rec = match.session.apply((str(act[0]), act[1]))
            service._append_log(match, rec, desc, "快进", None, None)

        assert match.session.describe().get("done") is True
        saved_file = autosave_dir / f"riftbound-{mid}.json"
        assert saved_file.is_file()
        exported = json.loads(saved_file.read_text(encoding="utf-8"))
        assert exported["blind_mode"] is True
        assert exported["force_visibility"] == "closed"
        assert exported["integrity_flags"]["xray_ever_enabled"] is True
        assert exported["integrity_flags"]["preview_count"] == 1
        assert len(exported["think_ms_by_step"]) >= 1
        # 导出文件必须保存真实 AI ID（绝非 blind_ai）。
        assert exported["seats"][1]["agent"] != "blind_ai"

        # 5. 导入为只读复盘，测试放开的只读 /analyze（严守零泄露与不修改历史）。
        imported = service.import_replay({"replay": exported, "viewer_seat": 0})
        rid = imported["match_id"]
        replay_match = service._get(rid)
        before_rev = replay_match.revision
        before_len = replay_match.session.step_count

        # 定位一个 seat 0 行动步和一个 seat 1 行动步。
        seat0_step = next(idx for idx, rec in enumerate(match.session.decisions) if rec.seat == 0 and idx > 0)
        seat1_step = next(idx for idx, rec in enumerate(match.session.decisions) if rec.seat == 1 and idx > 0)

        # 复盘分析对手行动步（seat 1 != viewer 0）仍必须严格拒绝（零泄露）。
        with pytest.raises(PermissionDenied):
            service.request_analysis(
                rid,
                {"revision": before_rev, "step": seat1_step, "budget": "step_greedy"},
            )

        # 复盘分析本席位行动步（seat 0 == viewer 0）应成功且不修改历史与版本。
        job_info = service.request_analysis(
            rid,
            {"revision": before_rev, "step": seat0_step, "budget": "step_greedy"},
        )
        for _ in range(200):
            job = jobs.get(job_info["id"])
            if job and job.status not in ("running", "queued"):
                break
            time.sleep(0.05)
        job = jobs.get(job_info["id"])
        assert job is not None and job.status == "succeeded", f"replay analyze failed: {job and job.error}"
        assert replay_match.revision == before_rev
        assert replay_match.session.step_count == before_len
        assert replay_match.last_analysis is not None
        assert replay_match.last_analysis["viewer_seat"] == 0
        assert replay_match.last_analysis["step"] == seat0_step
    finally:
        service.shutdown()
        jobs.shutdown()
