"""CoT 竞技场截断局双口径统计（decided vs cap_as_draw）、配对差值 CI95 与双臂直接换席赛纯 CPU 单元测试。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

import tcg_ai.games.riftbound.evaluation.cot_arena as cot_arena
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_PACK
from tcg_ai.common.feat4 import V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.cot_v8 import PlanVerb


def test_summarize_pair_outcomes_zero_caps_exact_identity():
    """无截断局（`caps == 0`）时 `decided` 与 `cap_as_draw` 两套点估及聚类 CI95 严格一致"""
    pairs = [
        {
            "pair_id": i,
            "wins": 2 if i < 20 else (1 if i < 40 else 0),
            "losses": 0 if i < 20 else (1 if i < 40 else 2),
            "caps": 0,
            "errors": 0,
        }
        for i in range(50)
    ]
    res = cot_arena.summarize_pair_outcomes(pairs, reps=4000, seed=42)
    assert res["caps"] == 0
    assert res["completed_games"] == 100
    assert res["cot_wins"] == 60 and res["base_wins"] == 40
    assert res["cot_winrate"] == pytest.approx(0.6)
    assert res["score_rate_cap_as_draw"] == pytest.approx(res["cot_winrate"])
    assert res["cluster_bootstrap_ci95"] is not None
    assert res["score_rate_cluster_bootstrap_ci95"] == res["cluster_bootstrap_ci95"]
    lo, hi = res["cluster_bootstrap_ci95"]
    assert lo <= res["cot_winrate"] <= hi
    assert res["wilson95"] is not None
    w_lo, w_hi = res["wilson95"]
    assert w_lo <= res["cot_winrate"] <= w_hi
    assert len(res["pair_outcomes"]) == 50


def test_summarize_pair_outcomes_with_caps_dual_metric_consistency():
    """存在截断局（`caps > 0`，复现 66-77-1-0 及重度截断场景）时两套口径各自严格对齐各自 CI95"""
    # 复现 72 对 66-77-1-0：1 对 (0,1,1), 22 对 (2,0,0), 22 对 (1,1,0), 27 对 (0,2,0)。
    pairs = [{"pair_id": 0, "wins": 0, "losses": 1, "caps": 1, "errors": 0}]
    for i in range(1, 23):
        pairs.append({"pair_id": i, "wins": 2, "losses": 0, "caps": 0, "errors": 0})
    for i in range(23, 45):
        pairs.append({"pair_id": i, "wins": 1, "losses": 1, "caps": 0, "errors": 0})
    for i in range(45, 72):
        pairs.append({"pair_id": i, "wins": 0, "losses": 2, "caps": 0, "errors": 0})

    res = cot_arena.summarize_pair_outcomes(pairs, reps=6000, seed=20261225)
    assert res["cot_wins"] == 66 and res["base_wins"] == 77 and res["caps"] == 1
    assert res["completed_games"] == 143 and res["scored_games"] == 144
    assert res["cot_winrate"] == pytest.approx(66.0 / 143.0, abs=1e-6)
    assert res["score_rate_cap_as_draw"] == pytest.approx(66.5 / 144.0, abs=1e-6)
    assert res["cot_winrate"] != res["score_rate_cap_as_draw"]

    d_lo, d_hi = res["cluster_bootstrap_ci95"]
    s_lo, s_hi = res["score_rate_cluster_bootstrap_ci95"]
    assert d_lo <= res["cot_winrate"] <= d_hi
    assert s_lo <= res["score_rate_cap_as_draw"] <= s_hi

    # 重度截断场景：前半全是赢+截断（每对 1 胜 0 负 1 截断），后半全截断（0 胜 0 负 2 截断）。
    # decided 胜率必为 1.0（且 CI 紧缩在 [1.0, 1.0]），cap_as_draw 分率必为 0.75（CI 严格含 0.75）。
    heavy = [{"pair_id": i, "wins": 1, "losses": 0, "caps": 1, "errors": 0} for i in range(10)] + [
        {"pair_id": 10 + i, "wins": 0, "losses": 0, "caps": 2, "errors": 0} for i in range(10)
    ]
    res_h = cot_arena.summarize_pair_outcomes(heavy, reps=4000, seed=7)
    assert res_h["cot_winrate"] == pytest.approx(1.0)
    assert res_h["cluster_bootstrap_ci95"] == [1.0, 1.0]
    assert res_h["score_rate_cap_as_draw"] == pytest.approx(0.625)
    h_lo, h_hi = res_h["score_rate_cluster_bootstrap_ci95"]
    assert h_lo <= res_h["score_rate_cap_as_draw"] <= h_hi


def test_summarize_pair_outcomes_all_caps_and_all_errors_zero_division_guards():
    """全截断局（`completed == 0, caps > 0`）与全异常局（`scored == 0`）零除防护与无 NaN 验证"""
    all_caps = [{"pair_id": i, "wins": 0, "losses": 0, "caps": 2, "errors": 0} for i in range(6)]
    res_c = cot_arena.summarize_pair_outcomes(all_caps, reps=1000, seed=9)
    assert res_c["completed_games"] == 0 and res_c["caps"] == 12
    assert res_c["cot_winrate"] == pytest.approx(0.5)
    assert res_c["wilson95"] is None
    assert res_c["cluster_bootstrap_ci95"] is None
    assert res_c["score_rate_cap_as_draw"] == pytest.approx(0.5)
    assert res_c["score_rate_cluster_bootstrap_ci95"] == [0.5, 0.5]

    all_errs = [{"pair_id": i, "wins": 0, "losses": 0, "caps": 0, "errors": 2} for i in range(4)]
    res_e = cot_arena.summarize_pair_outcomes(all_errs, reps=1000, seed=9)
    assert res_e["completed_games"] == 0 and res_e["scored_games"] == 0 and res_e["errors"] == 8
    assert res_e["cluster_bootstrap_ci95"] is None
    assert res_e["score_rate_cluster_bootstrap_ci95"] is None
    assert res_e["wilson95"] is None


def test_compute_paired_arm_diff_ci95_and_seven_arm_integration():
    """验证同发牌配对差值 Bootstrap CI（含正向显著、不显著、含 cap 双口径与缺配对拒收）"""
    # 构造 40 对强正向配对差：cand 几乎每对多赢 1 局（含 2 对 cap），应判定双口径 POSITIVE 显著。
    cand_pairs = []
    ref_pairs = []
    for i in range(40):
        if i < 2:
            cand_pairs.append({"pair_id": i, "wins": 1, "losses": 0, "caps": 1, "errors": 0})
            ref_pairs.append({"pair_id": i, "wins": 0, "losses": 2, "caps": 0, "errors": 0})
        elif i < 30:
            cand_pairs.append({"pair_id": i, "wins": 2, "losses": 0, "caps": 0, "errors": 0})
            ref_pairs.append({"pair_id": i, "wins": 1, "losses": 1, "caps": 0, "errors": 0})
        else:
            cand_pairs.append({"pair_id": i, "wins": 1, "losses": 1, "caps": 0, "errors": 0})
            ref_pairs.append({"pair_id": i, "wins": 1, "losses": 1, "caps": 0, "errors": 0})

    rep_cand = {"arm_id": "F_noQ", **cot_arena.summarize_pair_outcomes(cand_pairs, reps=2000, seed=11)}
    rep_ref = {"arm_id": "G", **cot_arena.summarize_pair_outcomes(ref_pairs, reps=2000, seed=11)}

    diff = cot_arena.compute_paired_arm_diff_ci95(rep_cand, rep_ref, reps=10000, seed=20261225)
    assert diff["cand_label"] == "F_noQ" and diff["ref_label"] == "G"
    assert diff["shared_pairs"] == 40
    for key in ("decided", "cap_as_draw"):
        blk = diff[key]
        assert blk["diff"] > 0.30
        assert blk["ci95"][0] > 0.0 and blk["ci95"][0] <= blk["diff"] <= blk["ci95"][1]
        assert blk["significant_95"] is True
        assert blk["verdict"] == "POSITIVE"
        assert blk["p_value_two_sided"] < 0.01

    # 镜像互换顺序：结果应严格对称翻号并判定 NEGATIVE 显著。
    diff_rev = cot_arena.compute_paired_arm_diff_ci95(rep_ref, rep_cand, reps=10000, seed=20261225)
    assert diff_rev["decided"]["diff"] == pytest.approx(-diff["decided"]["diff"], abs=1e-6)
    assert diff_rev["decided"]["significant_95"] is True
    assert diff_rev["decided"]["verdict"] == "NEGATIVE"

    # 同臂自比：差值恒为 0，应判定 INCONCLUSIVE。
    diff_tie = cot_arena.compute_paired_arm_diff_ci95(rep_cand, rep_cand, reps=2000, seed=13)
    assert diff_tie["decided"]["diff"] == 0.0
    assert diff_tie["decided"]["ci95"] == [0.0, 0.0]
    assert diff_tie["decided"]["significant_95"] is False
    assert diff_tie["decided"]["verdict"] == "INCONCLUSIVE"

    # 接入 `compute_seven_arm_contrasts` 自动附加 `paired_diff_ci95`。
    contrasts = cot_arena.compute_seven_arm_contrasts(
        {
            "F": {"arena": {**rep_cand, "arm_id": "F", "step_latency_ms": {"p50": 10.0}, "cot_param_count": 100}},
            "G": {"arena": {**rep_ref, "arm_id": "G", "step_latency_ms": {"p50": 8.0}, "cot_param_count": 100}},
        }
    )
    assert len(contrasts) == 1 and contrasts[0]["contrast"] == "F_vs_G"
    assert contrasts[0]["paired_diff_ci95"] is not None
    assert contrasts[0]["paired_diff_ci95"]["decided"]["significant_95"] is True

    # 缺少 `pair_outcomes` 或无共享 `pair_id` 必须显式报错。
    with pytest.raises(ValueError, match="pair_outcomes"):
        cot_arena.compute_paired_arm_diff_ci95({"arm_id": "A"}, rep_ref)
    disjoint = {"arm_id": "X", "pair_outcomes": [{"pair_id": 999, "wins": 1, "losses": 1, "caps": 0, "errors": 0}]}
    with pytest.raises(ValueError, match="no shared pair_id"):
        cot_arena.compute_paired_arm_diff_ci95(disjoint, rep_ref)


def test_run_cot_head_to_head_arena_real_pool_zero_drift_and_dual_stats(ext):
    """真实 `Feat4EnvPool` 上纯 CPU 验证第一等公民 `run_cot_head_to_head_arena`（F-noQ vs G）与双口径产出"""
    pool = ext.Feat4EnvPool(str(DEFAULT_PACK), str(DEFAULT_DECKS), 1, known_to_viewer=True)
    table = load_aligned_card_features(
        list(pool.card_ids),
        fallback_emb_dim=16,
        struct_features=pool.card_struct_features(),
    )
    tiny_cfg = replace(
        V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
        transition_dim=28,
    )
    torch.manual_seed(20261225)
    base_model = V4Model(tiny_cfg, table).eval()
    w_fnoq, _ = cot_arena.build_cot_wrapper_for_eval(
        base_model,
        ablation_mode="full_tree",
        use_branch_q_in_rerank=False,
    )
    w_g, _ = cot_arena.build_cot_wrapper_for_eval(
        base_model,
        ablation_mode="plain_residual",
    )

    h2h = cot_arena.run_cot_head_to_head_arena(
        w_fnoq,
        w_g,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        config=cot_arena.CoTArenaConfig(
            num_pairs=2,
            batch_size=4,
            max_steps=80,
            closed_decklist=True,
            seed=20261225,
            force_gate=False,
            arm_id="F",
            ablation_mode="full_tree",
            deck_pool_tag="v136_h2h_smoke",
        ),
        arm_a_label="F_noQ",
        arm_b_label="G",
        device=torch.device("cpu"),
    )
    assert h2h["matchup"] == "F_noQ_vs_G"
    assert h2h["errors"] == 0
    assert h2h["total_games"] == 4
    assert len(h2h["pair_outcomes"]) == 2
    assert h2h["arm_a_nonforced_frames"] > 0 and h2h["arm_b_nonforced_frames"] > 0
    # 第 0 步零漂移下两臂同底座严格镜像：胜负平必对称，且两套口径合法落入各自 CI。
    assert h2h["arm_a_wins"] == h2h["arm_b_wins"]
    assert h2h["arm_a_winrate"] == pytest.approx(0.5)
    assert h2h["score_rate_cap_as_draw"] == pytest.approx(0.5)
    assert h2h["score_rate_cluster_bootstrap_ci95"] is not None
    if h2h["completed_games"] > 0:
        assert h2h["cluster_bootstrap_ci95"] is not None
    else:
        assert h2h["cluster_bootstrap_ci95"] is None
    assert h2h["arm_a_step_latency_ms"]["p50"] > 0.0 and h2h["arm_b_step_latency_ms"]["p50"] > 0.0
    assert h2h["cot_root_legal_mappable_frames"] == h2h["arm_a_root_legal_mappable_frames"]
    assert 0 <= h2h["arm_a_root_legal_mappable_frames"] <= h2h["arm_a_nonforced_frames"]


def test_unmapped_wire_verbs_never_map_to_pass_bait_or_pollute_root_legality():
    """仅含未映射动词（`ResourceTap(18)` / `AcceptOrPay(3)` 等）时返回空集，绝不误标 `PASS_BAIT` 且不污染合法率"""
    resource_tap_path = np.asarray([[0, 18, 0, 0], [1, 4, 0, 1], [0, 0, 0, 0]], dtype=np.int64)
    accept_or_pay_path = np.asarray([[0, 3, 0, 0], [0, 0, 0, 0]], dtype=np.int64)
    decline_or_skip_path = np.asarray([[0, 4, 0, 0], [0, 0, 0, 0]], dtype=np.int64)
    recycle_path = np.asarray([[0, 19, 0, 0], [1, 5, 0, 1], [0, 0, 0, 0]], dtype=np.int64)

    unmapped_only = [resource_tap_path, accept_or_pay_path, decline_or_skip_path, recycle_path]
    legal_verbs, legal_vp = cot_arena._legal_root_pairs_from_paths(unmapped_only)
    assert legal_verbs == set()
    assert legal_vp == set()
    assert int(PlanVerb.PASS_BAIT) not in legal_verbs

    # 即使模型预测 PASS_BAIT，不可映射帧也必须判定 is_mappable=False, is_legal=False，不得计入分母。
    is_mappable, is_legal = cot_arena._evaluate_root_legality_frame(
        unmapped_only,
        pred_verb=int(PlanVerb.PASS_BAIT),
        pred_ptr=10,
        n_tokens=10,
    )
    assert is_mappable is False
    assert is_legal is False

    # 混入 1 条真实 PLAY(5) 路径：只包含 PLAY，绝不能因同时存在 ResourceTap(18) 而凭空塞入 PASS_BAIT！
    play_path = np.asarray([[0, 5, 0, 0], [1, 6, 0, 1], [0, 0, 0, 0]], dtype=np.int64)
    mixed_paths = [resource_tap_path, accept_or_pay_path, play_path]
    m_verbs, m_vp = cot_arena._legal_root_pairs_from_paths(mixed_paths)
    assert m_verbs == {int(PlanVerb.PLAY)}
    assert m_vp == {(int(PlanVerb.PLAY), 6)}
    assert int(PlanVerb.PASS_BAIT) not in m_verbs

    ok_map, ok_leg = cot_arena._evaluate_root_legality_frame(
        mixed_paths,
        pred_verb=int(PlanVerb.PLAY),
        pred_ptr=6,
        n_tokens=10,
    )
    assert ok_map is True and ok_leg is True

    bad_map, bad_leg = cot_arena._evaluate_root_legality_frame(
        mixed_paths,
        pred_verb=int(PlanVerb.PASS_BAIT),
        pred_ptr=10,
        n_tokens=10,
    )
    assert bad_map is True and bad_leg is False

    # 仅在真实 Pass(1) 合法时才允许映射为 PASS_BAIT。
    pass_path = np.asarray([[0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.int64)
    p_verbs, p_vp = cot_arena._legal_root_pairs_from_paths([resource_tap_path, pass_path])
    assert p_verbs == {int(PlanVerb.PASS_BAIT)}
    assert p_vp == {(int(PlanVerb.PASS_BAIT), -1)}


def test_step_resilient_fault_isolation_and_complete_pairs_only_stats(monkeypatch):
    """验证 `step_resilient` 隔离单局引擎异常不中断整批，且 `complete_pairs_only` 严格剔除残缺换席对"""
    # 1) 单元测试 `summarize_pair_outcomes` 的 `complete_pairs_only` 剔除残缺对与异常对逻辑。
    mixed_pairs = [
        {"pair_id": 0, "wins": 1, "losses": 0, "caps": 0, "errors": 1},  # 含异常 -> 必须剔除
        {"pair_id": 1, "wins": 1, "losses": 0, "caps": 0, "errors": 0},  # 未满 2 局 -> 必须剔除
        {"pair_id": 2, "wins": 2, "losses": 0, "caps": 0, "errors": 0},  # 完整对
        {"pair_id": 3, "wins": 0, "losses": 2, "caps": 0, "errors": 0},  # 完整对
        {"pair_id": 4, "wins": 1, "losses": 1, "caps": 0, "errors": 0},  # 完整对
    ]
    sm = cot_arena.summarize_pair_outcomes(mixed_pairs, reps=4000, seed=19)
    # 全部 decided = 5 胜 3 负 (62.5%)；剔除残缺对后仅剩 pair 2/3/4 共 3 胜 3 负 (50.0%)！
    assert sm["cot_winrate"] == pytest.approx(5.0 / 8.0)
    assert sm["complete_pair_count"] == 3
    assert sm["complete_pairs_only"]["incomplete_pair_count"] == 2
    assert sm["complete_pairs_winrate"] == pytest.approx(0.5)
    assert sm["complete_pairs_cluster_bootstrap_ci95"] is not None
    c_lo, c_hi = sm["complete_pairs_cluster_bootstrap_ci95"]
    assert c_lo <= sm["complete_pairs_winrate"] <= c_hi

    # 2) 桩环境池注入单槽 `step_resilient` 异常，禁用 `step()`，验证整批 4 对正常收尾且剔除残缺对。
    class _FaultStubPool:
        def __init__(self, _pack: str, _decks: str, num_envs: int, **_kw: object) -> None:
            self.deck_ids = ["d0", "d1", "d2", "d3"]
            self.num_envs = num_envs
            self.slot_steps: dict[int, int] = {}
            self.slot_reset_idx: dict[int, int] = {}
            self.reset_counter = 0
            self.resilient_calls = 0

        def reset_slots(self, specs: list[tuple[int, int, int, int]]) -> None:
            for s, _d0, _d1, _seed in specs:
                self.slot_steps[int(s)] = 0
                self.slot_reset_idx[int(s)] = self.reset_counter
                self.reset_counter += 1

        def observe_and_legal_batch(self, slots: list[int], limit: int = 4096) -> dict[str, object]:
            del limit
            # 全部以 forced_slots 步进，纯粹检验异常隔离与完整对配对统计。
            return {
                "errors": [],
                "forced_slots": np.asarray(slots, dtype=np.int64),
                "forced_paths": [[[0, 1, 0, 0], [0, 0, 0, 0]] for _ in slots],
                "model_slots": np.asarray([], dtype=np.int64),
                "exhaustive": np.asarray([], dtype=bool),
                "frame_offsets": np.asarray([0], dtype=np.int64),
            }

        def step(self, _actions: object) -> object:
            raise AssertionError("cot_arena must call step_resilient(), never step()")

        def step_resilient(
            self, actions: list[tuple[int, list[list[int]]]]
        ) -> tuple[list[int | None], list[str | None]]:
            self.resilient_calls += 1
            wins: list[int | None] = []
            errs: list[str | None] = []
            for s_id, _wire in actions:
                idx = self.slot_reset_idx[s_id]
                # 故意在第 0 局（pair 0 席位 0）注入引擎异常，其余 7 局全部完赛。
                if idx == 0:
                    self.slot_steps.pop(s_id, None)
                    wins.append(None)
                    errs.append("injected single-slot engine error")
                    continue
                self.slot_steps[s_id] += 1
                if self.slot_steps[s_id] >= 2:
                    self.slot_steps.pop(s_id, None)
                    # 令席位 0 恒胜：完整对（pairs 1/2/3）必为 1 胜 1 负 -> 精确 50.0%！
                    wins.append(0)
                    errs.append(None)
                else:
                    wins.append(None)
                    errs.append(None)
            return wins, errs

    class _StubExt:
        def __init__(self) -> None:
            self.pools: list[_FaultStubPool] = []

        def Feat4EnvPool(self, pack: str, decks: str, num_envs: int, **kw: object) -> _FaultStubPool:  # noqa: N802
            p = _FaultStubPool(pack, decks, num_envs, **kw)
            self.pools.append(p)
            return p

    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=16)
    tiny_cfg = replace(
        V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
        transition_dim=28,
    )
    base_model = V4Model(tiny_cfg, table).eval()
    wrapper, _ = cot_arena.build_cot_wrapper_for_eval(base_model, ablation_mode="full_tree")
    stub_ext = _StubExt()
    ar = cot_arena.run_cot_paired_arena(
        wrapper,
        stub_ext,
        config=cot_arena.CoTArenaConfig(num_pairs=4, batch_size=4, max_steps=16, seed=101),
        device=torch.device("cpu"),
    )
    assert stub_ext.pools[0].resilient_calls > 0
    assert ar["errors"] == 1
    assert ar["completed_games"] == 7
    assert ar["pair_outcomes"][0]["errors"] == 1
    assert ar["complete_pair_count"] == 3
    assert ar["complete_pairs_only"]["incomplete_pair_count"] == 1
    assert ar["complete_pairs_winrate"] == pytest.approx(0.5)
    assert ar["complete_pairs_cluster_bootstrap_ci95"] is not None
    _ = monkeypatch


def test_e5_1_dual_sided_guard_separates_no_regression_from_capability_gain():
    """验证 E5.1 双侧守卫三档分级：`0/6` 积极反制且 `0/2` 留出难题必须返回 `NO_REGRESSION_ONLY` 而非 `GAIN_VERIFIED`"""

    def _sum(total: int, base_hits: int, cot_hits: int, c_flips: int, h_flips: int) -> dict[str, object]:
        return {
            "total": total,
            "base_hits": base_hits,
            "cot_hits": cot_hits,
            "base_acc": base_hits / max(1, total),
            "cot_acc": cot_hits / max(1, total),
            "correct_flips": c_flips,
            "harmful_flips": h_flips,
            "net_flip_count": c_flips - h_flips,
        }

    ben_ok = _sum(24, 24, 24, 0, 0)
    tgt_ok = _sum(16, 16, 16, 0, 0)
    pos_zero = _sum(6, 0, 0, 0, 0)
    rest_up = _sum(15, 5, 7, 2, 0)
    ho_zero = _sum(2, 0, 0, 0, 0)

    # 1) 复现历史 F-noQ 场景：零退化但积极反制 0/6 且留出难题 0/2 -> NO_REGRESSION_ONLY
    #    （严禁贴误导性绿色 PASS / GAIN_VERIFIED）。
    g_no_reg = cot_arena.evaluate_dual_sided_response_guard(ben_ok, tgt_ok, pos_zero, rest_up, ho_zero)
    assert g_no_reg["no_regression_guard_passed"] is True
    assert g_no_reg["capability_gain_verified"] is False
    assert g_no_reg["verdict_label"] == "NO_REGRESSION_ONLY"
    assert g_no_reg["pass_bias_guard_ok"] is True

    mock_e5 = {
        "beneficiary_vpub": ben_ok,
        "target_choice": tgt_ok,
        "chain_positive_react": pos_zero,
        "response_restraint_pass": rest_up,
        "response_restraint_e5_negative": _sum(6, 5, 5, 0, 0),
        "response_restraint_human": _sum(9, 0, 2, 2, 0),
        "response_restraint_human_holdout": ho_zero,
        "all_action_decision_quality": _sum(37, 21, 23, 2, 0),
        "dual_sided_response_guard": g_no_reg,
    }
    for key in mock_e5:
        if isinstance(mock_e5[key], dict) and "net_flip_count" in mock_e5[key]:
            mock_e5[key]["net_flip_gain"] = mock_e5[key]["net_flip_count"] / max(1, mock_e5[key]["total"])
    md_no_reg = cot_arena.render_cot_arena_markdown([], e5_1_eval=mock_e5)
    assert "`NO_REGRESSION_ONLY`" in md_no_reg
    assert "`PASS`" not in md_no_reg

    # 2) target_choice 退化 1 题 -> REGRESSION_FAIL。
    tgt_bad = _sum(16, 16, 15, 0, 1)
    g_tgt_bad = cot_arena.evaluate_dual_sided_response_guard(ben_ok, tgt_bad, pos_zero, rest_up, ho_zero)
    assert g_tgt_bad["no_regression_guard_passed"] is False
    assert g_tgt_bad["capability_gain_verified"] is False
    assert g_tgt_bad["verdict_label"] == "REGRESSION_FAIL"
    assert g_tgt_bad["pass_bias_guard_ok"] is False

    # 3) 牺牲积极反制换克制 Pass -> REGRESSION_FAIL 且含单边 Pass 偏置告警。
    pos_bad = _sum(6, 1, 0, 0, 1)
    g_bias = cot_arena.evaluate_dual_sided_response_guard(ben_ok, tgt_ok, pos_bad, rest_up, ho_zero)
    assert g_bias["no_regression_guard_passed"] is False
    assert g_bias["verdict_label"] == "REGRESSION_FAIL"
    assert "单边 Pass 偏置" in g_bias["reason_zh"]

    # 4) 三种真实能力提升路径均必须返回 GAIN_VERIFIED。
    g_pos_gain = cot_arena.evaluate_dual_sided_response_guard(ben_ok, tgt_ok, _sum(6, 0, 1, 1, 0), rest_up, ho_zero)
    assert g_pos_gain["no_regression_guard_passed"] is True
    assert g_pos_gain["capability_gain_verified"] is True
    assert g_pos_gain["verdict_label"] == "GAIN_VERIFIED"

    g_ho_gain = cot_arena.evaluate_dual_sided_response_guard(ben_ok, tgt_ok, pos_zero, rest_up, _sum(2, 0, 1, 1, 0))
    assert g_ho_gain["capability_gain_verified"] is True
    assert g_ho_gain["verdict_label"] == "GAIN_VERIFIED"

    g_dual_nz = cot_arena.evaluate_dual_sided_response_guard(ben_ok, tgt_ok, _sum(6, 1, 1, 0, 0), rest_up, ho_zero)
    assert g_dual_nz["capability_gain_verified"] is True
    assert g_dual_nz["verdict_label"] == "GAIN_VERIFIED"


def test_run_search_teacher_paired_arena_arm_s_real_pool_zero_referee(ext):
    """真实 `Feat4EnvPool`（`W=2, 1 pair`）纯 CPU 端到端冒烟验证实验臂 S（强断言 `referee_worlds == 0`）"""
    from tcg_ai.games.riftbound.evaluation.cot_search_teacher import SearchTeacherConfig

    pool = ext.Feat4EnvPool(str(DEFAULT_PACK), str(DEFAULT_DECKS), 1, known_to_viewer=True)
    table = load_aligned_card_features(
        list(pool.card_ids),
        fallback_emb_dim=16,
        struct_features=pool.card_struct_features(),
    )
    tiny_cfg = replace(
        V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
        transition_dim=28,
    )
    torch.manual_seed(20261225)
    base_model = V4Model(tiny_cfg, table).eval()

    # 故意传入含 `referee_worlds=16` 的外部配置，验证 Arm S 内部硬强制归零为 `referee_worlds == 0`！
    external_cfg = SearchTeacherConfig(
        num_worlds=2,
        rollout_steps=4,
        top_k_candidates=2,
        closed_decklist=True,
        referee_worlds=16,
        referee_evaluate_all_candidates=True,
    )
    res = cot_arena.run_search_teacher_paired_arena(
        base_model,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        config=cot_arena.SearchArenaConfig(
            num_pairs=1,
            batch_size=2,
            max_steps=60,
            closed_decklist=True,
            seed=20261225,
            num_worlds=2,
            rollout_steps=4,
            top_k_candidates=2,
            trigger_mode="all_nonforced",
            max_searches_per_game=2,
            deck_pool_tag="v136_arm_s_smoke",
        ),
        search_cfg=external_cfg,
        device=torch.device("cpu"),
    )
    assert res["matchup"] == "Arm_S_vs_Arm_A"
    assert res["arm_s_protocol"]["referee_worlds"] == 0
    assert res["errors"] == 0
    assert res["total_games"] == 2
    assert res["complete_pair_count"] == 1
    assert res["complete_pairs_only"]["incomplete_pair_count"] == 0
    assert res["arm_s_nonforced_frames"] > 0
    assert res["search_triggered_frames"] >= 1
    assert res["search_completed_frames"] >= 1
    assert res["search_errors"] == 0
    assert 0.0 <= res["search_trigger_rate"] <= 1.0
    assert 0.0 <= res["confidence_gate_accept_rate"] <= 1.0
    assert 0.0 <= res["action_replace_rate"] <= 1.0
    assert res["arm_s_step_latency_ms"]["p50"] > 0.0
    assert res["arm_a_step_latency_ms"]["p50"] > 0.0
    assert "search_vs_terminal_outcome" in res
    assert len(res["game_search_outcomes"]) == 2


def test_arm_s_action_replacement_records_specialty_bucket_and_terminal_stats(ext, monkeypatch):
    """覆盖实验臂 S 动作替换完整分支：用真实 `SearchTeacherDecision` 验证 `specialty_bucket` 落盘与统计归零异常"""
    import tcg_ai.games.riftbound.evaluation.cot_search_teacher as cot_search_teacher

    pool = ext.Feat4EnvPool(str(DEFAULT_PACK), str(DEFAULT_DECKS), 1, known_to_viewer=True)
    table = load_aligned_card_features(
        list(pool.card_ids),
        fallback_emb_dim=16,
        struct_features=pool.card_struct_features(),
    )
    tiny_cfg = replace(
        V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
        transition_dim=28,
    )
    torch.manual_seed(20261225)
    base_model = V4Model(tiny_cfg, table).eval()

    orig_extract = cot_search_teacher.extract_search_teacher_for_slot
    observed_referee_worlds: list[int] = []

    def _forcing_replace_extract(*args, **kwargs):
        cfg_arg = kwargs.get("cfg")
        if cfg_arg is not None:
            observed_referee_worlds.append(int(cfg_arg.referee_worlds))
        real_dec = orig_extract(*args, **kwargs)
        if real_dec is None:
            return None
        assert isinstance(real_dec, cot_search_teacher.SearchTeacherDecision)
        alt_cands = [int(c) for c in real_dec.cand_indices if int(c) != int(real_dec.base_greedy_idx)]
        if not alt_cands:
            return real_dec
        return replace(
            real_dec,
            action_supervision_mask=True,
            abstained=False,
            diverges_from_base=True,
            search_gain_vs_base=0.075,
            soft_dist_search_gain_vs_base=0.0625,
            response_change_category="active_counter",
            specialty_bucket="chain_counter_war",
            fusion_audit=replace(real_dec.fusion_audit, info_set_best_cand_idx=alt_cands[0]),
        )

    monkeypatch.setattr(cot_search_teacher, "extract_search_teacher_for_slot", _forcing_replace_extract)

    res = cot_arena.run_search_teacher_paired_arena(
        base_model,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        config=cot_arena.SearchArenaConfig(
            num_pairs=1,
            batch_size=2,
            max_steps=60,
            closed_decklist=True,
            seed=20261225,
            num_worlds=2,
            rollout_steps=3,
            top_k_candidates=2,
            trigger_mode="all_nonforced",
            max_searches_per_game=2,
            deck_pool_tag="v136_arm_s_replace_path",
        ),
        device=torch.device("cpu"),
    )

    assert observed_referee_worlds and all(w == 0 for w in observed_referee_worlds)
    assert res["errors"] == 0
    assert res["search_errors"] == 0
    assert res["confidence_gate_accepted_frames"] >= 1
    assert res["action_replaced_frames"] >= 1
    assert res["action_replace_rate"] > 0.0
    assert res["action_replace_rate_given_triggered"] > 0.0

    all_reps = [rep for g in res["game_search_outcomes"] for rep in g["replacements"]]
    assert len(all_reps) == res["action_replaced_frames"]
    for rep in all_reps:
        assert rep["specialty"] == "chain_counter_war"
        assert rep["response_change_category"] == "active_counter"
        assert rep["search_gain_vs_base"] == pytest.approx(0.075)
        assert rep["soft_dist_search_gain_vs_base"] == pytest.approx(0.0625)
        assert isinstance(rep["base_verb"], int)
        assert isinstance(rep["search_verb"], int)

    assert sum(1 for g in res["game_search_outcomes"] if g["replacements_count"] > 0) >= 1
    assert sum(g["replacements_count"] for g in res["game_search_outcomes"]) == res["action_replaced_frames"]
    for g in res["game_search_outcomes"]:
        expected_sum = round(g["replacements_count"] * 0.075, 6)
        assert g["sum_search_gain"] == pytest.approx(expected_sum)
        assert g["max_search_gain"] == pytest.approx(0.075 if g["replacements_count"] > 0 else 0.0)

    term_stats = res["search_vs_terminal_outcome"]
    expected_completed_replaced = sum(
        1 for g in res["game_search_outcomes"] if g["outcome"] in ("win", "loss") and g["replacements_count"] > 0
    )
    assert term_stats["games_with_replacement"] == expected_completed_replaced

    # 验证 `_summarize_search_vs_terminal_outcomes` 在终局完赛记录上的替换局计数与收益相关性汇总。
    completed_summary = cot_arena._summarize_search_vs_terminal_outcomes(
        [
            {**res["game_search_outcomes"][0], "outcome": "win"},
            {**res["game_search_outcomes"][1], "outcome": "loss", "sum_search_gain": 0.02},
            {"outcome": "win", "replacements_count": 2, "sum_search_gain": 0.25},
            {"outcome": "loss", "replacements_count": 0, "sum_search_gain": 0.0},
        ]
    )
    assert completed_summary["completed_games_tracked"] == 4
    assert completed_summary["games_with_replacement"] >= 2
    assert completed_summary["games_without_replacement"] == 1
    assert completed_summary["winrate_when_replaced"] is not None
    assert completed_summary["mean_sum_search_gain_on_wins"] is not None
