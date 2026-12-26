"""V8.5/V8.6 思维链 7 臂真实竞技场（cot_arena.py）与零策略融合搜索教师（cot_search_teacher.py）纯 CPU 回归测试"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import tcg_ai.games.riftbound.evaluation.build_e5_response_suite as e51
import tcg_ai.games.riftbound.evaluation.cot_arena as cot_arena
import tcg_ai.games.riftbound.evaluation.cot_search_teacher as cot_teacher
from tcg_ai.common.assets import data_root
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_PACK
from tcg_ai.common.feat4 import V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.training.learner.chain_supervision import save_obs_npz
from tcg_ai.games.riftbound.evaluation.cot_dataset import load_cot_dataset_snapshot

_TINY_T28 = replace(
    V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
    transition_dim=28,
)


def _make_tiny_v4_for_real_pool(ext: Any) -> V4Model:
    pool = ext.Feat4EnvPool(str(DEFAULT_PACK), str(DEFAULT_DECKS), 1, known_to_viewer=True)
    table = load_aligned_card_features(
        list(pool.card_ids),
        fallback_emb_dim=16,
        struct_features=pool.card_struct_features(),
    )
    torch.manual_seed(20261225)
    return V4Model(_TINY_T28, table).eval()


def _write_pair_npz(path: Path, *, pref_v: int, disf_v: int, t28_pref: float, t28_disf: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = [0, 0, 0, 0]
    p_sym = [0, pref_v, 0, 0]
    d_sym = [0, disf_v, 0, 0]
    tf = np.zeros((2, 28), dtype=np.float32)
    tf[0, 0] = float(t28_pref)
    tf[1, 0] = float(t28_disf)
    np.savez_compressed(
        path,
        preferred_path=np.asarray([p_sym, stop], dtype=np.uint64),
        preferred_mask_syms=np.asarray([p_sym, d_sym, stop], dtype=np.uint64),
        preferred_mask_lens=np.asarray([2, 1], dtype=np.int64),
        disfavored_path=np.asarray([d_sym, stop], dtype=np.uint64),
        disfavored_mask_syms=np.asarray([p_sym, d_sym, stop], dtype=np.uint64),
        disfavored_mask_lens=np.asarray([2, 1], dtype=np.int64),
        transition_feat=tf,
        trans_valid=np.asarray([True], dtype=bool),
    )


def _configure_monotonic_base_reranker(model: V4Model, sign: float) -> None:
    """令底座 `TransitionReranker` 对 `transition_feat[:, 0]` 确定性单调加权"""
    with torch.no_grad():
        rr = model.decoder.reranker
        assert rr is not None
        h_dim = rr.out.weight.shape[1]
        rr.mlp_trans[0].weight.zero_()
        rr.mlp_trans[0].bias.zero_()
        rr.mlp_trans[0].weight[:, 0] = 1.0
        rr.mlp_trans[2].weight.zero_()
        rr.mlp_trans[2].bias.zero_()
        rr.mlp_trans[2].weight[:, 0] = 1.0
        rr.gate_up.weight.zero_()
        rr.gate_up.bias.zero_()
        rr.gate_up.bias[:h_dim] = 2.0
        rr.gate_up.weight[h_dim:, h_dim:] = torch.eye(h_dim)
        rr.attn.in_proj_weight.zero_()
        rr.attn.out_proj.weight.zero_()
        rr.out.weight.fill_(sign)


def test_cot_arena_step0_zero_drift_real_env_pool_and_latency(ext):
    """① 真实 `Feat4EnvPool` 上验证 `log_pi_final` 换席对弈：第 0 步零漂移 100% 同招 + p50/mean/p95 延迟"""
    base_model = _make_tiny_v4_for_real_pool(ext)
    wrapper, meta = cot_arena.build_cot_wrapper_for_eval(base_model, ablation_mode="full_tree")
    assert meta["effective_ablation_mode"] == "full_tree"

    res = cot_arena.run_cot_paired_arena(
        wrapper,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        config=cot_arena.CoTArenaConfig(
            num_pairs=2,
            batch_size=4,
            max_steps=100,
            closed_decklist=False,
            seed=20261225,
            force_gate=False,
            arm_id="F",
            ablation_mode="full_tree",
            deck_pool_tag="v136_zero_drift_test",
        ),
        device=torch.device("cpu"),
    )
    assert res["errors"] == 0
    assert res["cot_nonforced_frames"] > 0
    assert res["action_diff_rate"] == 0.0
    assert res["cot_wins"] == res["base_wins"]
    assert res["net_winrate_gain_pp"] == 0.0
    assert 0.0 <= res["gate_active_rate"] <= 1.0
    assert 0.0 <= res["branch_root_legal_rate"] <= 1.0
    lat = res["step_latency_ms"]
    assert lat["p50"] > 0.0 and lat["mean"] > 0.0 and lat["p95"] >= lat["p50"]
    assert "equal_latency_comparison" in res
    for sc in cot_arena.SCENARIO_KEYS:
        assert sc in res["scenarios"]


def test_seven_arm_contrasts_and_dual_sided_e5_1_pass_bias_guard(packed_world, tmp_path: Path):
    """② 验证 7 臂消融 4 组关键裁决差分（E/B, F/E, G/B, F/G）与双侧 E5.1 反单边 Pass 偏置守卫"""

    # 1. 7 臂关键裁决差分验证。
    def _mock_arm(arm_id: str, wr: float, p50_ms: float, params: int, net_flips: int) -> dict[str, Any]:
        return {
            "arena": {
                "arm_id": arm_id,
                "cot_winrate": wr,
                "delta_relo": cot_arena._delta_relo_from_winrate(wr),
                "step_latency_ms": {"p50": p50_ms, "mean": p50_ms + 0.2, "p95": p50_ms + 1.0},
                "cot_param_count": params,
            },
            "e5_1": {"all_action_decision_quality": {"net_flip_count": net_flips}},
        }

    arm_reports = {
        "B": _mock_arm("B", 0.51, 3.0, 100000, 1),
        "E": _mock_arm("E", 0.53, 4.2, 101000, 3),
        "F": _mock_arm("F", 0.58, 4.3, 101000, 7),
        "G": _mock_arm("G", 0.54, 3.1, 100000, 4),
    }
    contrasts = cot_arena.compute_seven_arm_contrasts(arm_reports)
    assert [c["contrast"] for c in contrasts] == ["E_vs_B", "F_vs_E", "G_vs_B", "F_vs_G"]
    fg = next(c for c in contrasts if c["contrast"] == "F_vs_G")
    assert fg["is_mainline_merge_gate"] is True
    assert fg["delta_winrate_pp"] == pytest.approx(4.0)
    assert fg["param_diff_pct"] == pytest.approx(1.0)
    assert fg["delta_e5_1_net_flips"] == 3
    assert fg["verdict"] == "POSITIVE"

    # 2. 双侧 E5.1 守卫：验证「积极反制」退化换取「克制 Pass」时触发 pass_bias_guard_ok=False 警报！
    obs = packed_world()
    e5_src = tmp_path / "e5_src"
    suite_dir = tmp_path / "e5_1_suite"
    human_pre = tmp_path / "human_pre"

    obs_lose = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
    obs_lose["global_player"][:, 1] = [1, 7]

    frames = e5_src / "holdout_frames"
    save_obs_npz(frames / "ben_w.npz", obs)
    save_obs_npz(frames / "ben_l.npz", obs_lose)
    save_obs_npz(frames / "resp_p.npz", obs)
    save_obs_npz(frames / "resp_n.npz", obs)
    save_obs_npz(frames / "tgt_0.npz", obs)

    # 令底座（sign=-0.5）在积极反制（t28_pref=-2 < t28_disf=+2）本来答对，
    # 在克制让过（t28_pref=+2 > t28_disf=-2）本来答错。
    _write_pair_npz(frames / "resp_p_pair.npz", pref_v=5, disf_v=1, t28_pref=-2.0, t28_disf=2.0)
    _write_pair_npz(frames / "resp_n_pair.npz", pref_v=1, disf_v=5, t28_pref=2.0, t28_disf=-2.0)
    _write_pair_npz(frames / "tgt_0_pair.npz", pref_v=5, disf_v=10, t28_pref=-2.0, t28_disf=2.0)

    e5_spec = {
        "version": 1,
        "seed_range": [510000, 510010],
        "beneficiary_flip_pairs": [
            {
                "pair_id": "ben_000",
                "seed": 510001,
                "decks": ["d0", "d1"],
                "top_card": "card-0",
                "winner_view": {"obs_file": "holdout_frames/ben_w.npz"},
                "loser_view": {"obs_file": "holdout_frames/ben_l.npz", "provably_lost_public": True},
            }
        ],
        "response_direction_flip_pairs": [
            {
                "pair_id": "resp_000",
                "positive": {
                    "seed": 510002,
                    "decks": ["d0", "d1"],
                    "obs_file": "holdout_frames/resp_p.npz",
                    "pair_file": "holdout_frames/resp_p_pair.npz",
                    "react_name": "Play",
                    "top_own": True,
                },
                "negative": {
                    "seed": 510003,
                    "decks": ["d0", "d1"],
                    "obs_file": "holdout_frames/resp_n.npz",
                    "pair_file": "holdout_frames/resp_n_pair.npz",
                    "react_name": "Play",
                    "top_own": False,
                },
            }
        ],
        "target_choice_flip_pairs": [
            {
                "pair_id": "tgt_000",
                "seed": 510004,
                "decks": ["d0", "d1"],
                "contrast_tag": "sibling",
                "obs_file": "holdout_frames/tgt_0.npz",
                "pair_file": "holdout_frames/tgt_0_pair.npz",
                "preferred_name": "a",
                "disfavored_name": "b",
            }
        ],
    }
    (e5_src / "holdout_flips.json").write_text(json.dumps(e5_spec), encoding="utf-8")

    human_jsonl = tmp_path / "human_holdout.jsonl"
    human_jsonl.write_text(
        json.dumps(
            {
                "schema_version": "riftbound-endgame-bank/v1",
                "record_id": "eb_M15070_G01_t10_s123",
                "pack_sha256": "p0",
                "deck0": "d0",
                "deck1": "d1",
                "seed": 12345,
                "turn": 10,
                "step": 123,
                "actor": 0,
                "phase_tag": "battle",
                "action_prefix": [],
                "mistake_category": "MANA_OR_COUNTER_MISPLAY",
                "severity": "blunder",
                "played_action_path": [[0, 5, 0, 0], [0, 0, 0, 0]],
                "best_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
                "played_action_desc": "Play eclipse(#38)",
                "best_action_desc": "Pass",
                "wp_played": 0.5,
                "wp_best": 0.791667,
                "wp_gap": 0.291667,
                "abstained": False,
                "abstention_verdict": "CONFIDENT_BETTER",
                "difficulty_bucket": "hard",
                "game_id": "M15070_G01",
                "series_id": "M15070",
                "split": "holdout",
                "public_board_fingerprint": "fp_m15070",
                "source": "human_arenabar",
                "pool_weight": 3.0,
                "is_human_innovation": True,
                "extra": {"decision_outcome": "blunder", "raw_phase_tag": "battle"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    save_obs_npz(human_pre / "hrest_M15070_G01_t10_s123.npz", obs)
    _write_pair_npz(
        human_pre / "hrest_M15070_G01_t10_s123_pair.npz",
        pref_v=1,
        disf_v=5,
        t28_pref=2.0,
        t28_disf=-2.0,
    )
    e51.build_e5_1_response_suite(e5_src, [human_jsonl], suite_dir, pre_materialized_human_dir=human_pre)

    table = load_aligned_card_features([f"card-{i}" for i in range(16)], fallback_emb_dim=16)
    torch.manual_seed(19)
    base_model = V4Model(_TINY_T28, table).eval()
    _configure_monotonic_base_reranker(base_model, sign=-0.05)

    wrapper, _ = cot_arena.build_cot_wrapper_for_eval(base_model, ablation_mode="full_tree")
    ev_zero = cot_arena.evaluate_cot_on_e5_1(wrapper, suite_dir, torch.device("cpu"), force_gate=True)
    assert ev_zero["dual_sided_response_guard"]["pass_bias_guard_ok"] is True
    assert ev_zero["response_restraint_human_holdout"]["total"] == 1
    assert ev_zero["chain_positive_react"]["base_hits"] == 1
    assert ev_zero["response_restraint_pass"]["base_hits"] == 0

    # 故意构造「单边拉高正 t28[:, 0]（Pass 变对、但积极反制被改坏）」的坏适配器，验证双侧守卫精准报警！
    with torch.no_grad():
        cr = wrapper.cot_rerank
        d_m = base_model.config.d_model
        cr.cand_proj[1].weight.zero_()
        if cr.cand_proj[1].bias is not None:
            cr.cand_proj[1].bias.zero_()
        cr.cand_proj[1].weight[:, d_m] = 8.0
        for name, mod in cr.named_modules():
            if "film" in name and isinstance(mod, torch.nn.Linear):
                mod.weight.zero_()
                if mod.bias is not None:
                    mod.bias.zero_()
        cr.mlp[1].weight.copy_(torch.eye(cr.mlp[1].weight.shape[0]))
        cr.out.weight.fill_(3.0)
        cr.cap = 20.0

    ev_biased = cot_arena.evaluate_cot_on_e5_1(wrapper, suite_dir, torch.device("cpu"), force_gate=True)
    assert ev_biased["response_restraint_pass"]["net_flip_count"] > 0
    assert ev_biased["chain_positive_react"]["harmful_flips"] == 1
    assert ev_biased["dual_sided_response_guard"]["pass_bias_guard_ok"] is False
    assert "单边 Pass 偏置" in ev_biased["dual_sided_response_guard"]["reason_zh"]

    md = cot_arena.render_cot_arena_markdown([], e5_1_eval=ev_biased, contrasts=contrasts)
    assert "F vs G" in md
    assert "主网门禁" in md
    assert "ALERT" in md
    assert "独立冻结留出难题" in md


def test_strategy_fusion_guard_candidate_selection_and_five_quotas():
    """③ 硬证零 Strategy Fusion（严格 max_a E_w[Q] 而非 E_w[max_a Q]）、候选必选集与五专项配比"""
    # 经典策略融合陷阱矩阵：
    # 动作 0 (稳健): [0.65, 0.65] -> 信息集一致期望 0.65（唯一最优！）
    # 动作 1 (赌世界0): [1.00, 0.10] -> 信息集一致期望 0.55
    # 动作 2 (赌世界1): [0.10, 1.00] -> 信息集一致期望 0.55
    q_mat = np.asarray([[0.65, 1.00, 0.10], [0.65, 0.10, 1.00]], dtype=np.float32)
    probs, best_idx, audit = cot_teacher.compute_info_set_policy_and_fusion_audit(
        q_mat,
        cand_indices=[0, 1, 2],
        num_root_actions=4,
        temperature=0.05,
    )
    assert best_idx == 0
    assert int(np.argmax(probs)) == 0
    assert audit.teacher_argmax_matches_info_set is True
    assert audit.info_set_opt_value == pytest.approx(0.65)
    assert audit.clairvoyant_fusion_value == pytest.approx(1.00)
    assert audit.strategy_fusion_gap == pytest.approx(0.35)
    assert float(probs[3]) == 0.0  # 非候选集动作概率为 0

    # 验证 C(s) 强制保留 Pass / EndTurn / RevealOrFlip / Reaction，即使其底座先验垫底！
    stop = [0, 0, 0, 0]
    paths = [
        np.asarray([[0, 10, 0, 0], stop], dtype=np.uint64),  # Move #0
        np.asarray([[0, 10, 0, 0], stop], dtype=np.uint64),  # Move #1
        np.asarray([[0, 10, 0, 0], stop], dtype=np.uint64),  # Move #2
        np.asarray([[0, 10, 0, 0], stop], dtype=np.uint64),  # Move #3
        np.asarray([[0, 1, 0, 0], stop], dtype=np.uint64),  # Pass (低先验)
        np.asarray([[0, 2, 0, 0], stop], dtype=np.uint64),  # EndTurn (低先验)
        np.asarray([[0, 9, 0, 0], stop], dtype=np.uint64),  # RevealOrFlip (低先验)
        np.asarray([[0, 5, 0, 0], stop], dtype=np.uint64),  # Play/Reaction (低先验)
    ]
    base_lp = np.asarray([-0.1, -0.2, -0.3, -0.4, -9.0, -9.5, -10.0, -10.5], dtype=np.float32)
    picked = cot_teacher.select_search_candidates(base_lp, paths, top_k=4)
    assert set(picked) == {0, 1, 2, 3, 4, 5, 6, 7}

    # 验证五专项配比精确 30/25/20/15/10。
    quotas = cot_teacher.allocate_specialty_quotas(100)
    assert quotas == {
        "showdown_response_reserve": 30,
        "chain_counter_war": 25,
        "match_point_defense_holding": 20,
        "multi_step_combo": 15,
        "general_random": 10,
    }


def test_search_teacher_restricted_forks_audit_and_pt_roundtrip(ext, tmp_path: Path):
    """④ 原生闭表 `restricted_forks` CRN 采集 + 不确定度弃权守卫 + 可审计 JSON + `.pt` 零 NaN 往返"""
    cfg = cot_teacher.SearchTeacherConfig(
        num_worlds=4,
        rollout_steps=6,
        min_search_margin=0.08,
        max_cross_world_flip_rate=0.30,
        min_validated_worlds=2,
        closed_decklist=True,
    )
    high_flip_pw = np.asarray(
        [[0.80, 0.20], [0.20, 0.80], [0.80, 0.20], [0.20, 0.80], [0.75, 0.25], [0.30, 0.70]],
        dtype=np.float32,
    )
    ab_hi, _v1, _r1, _m1, flip_hi = cot_teacher.evaluate_search_abstention(
        high_flip_pw, high_flip_pw.mean(axis=0), 0, worlds_validated=6, timed_out=False, cfg=cfg
    )
    assert ab_hi is True
    assert flip_hi >= 0.45

    clear_pw = np.asarray(
        [[0.85, 0.40], [0.82, 0.42], [0.88, 0.45], [0.80, 0.38], [0.84, 0.41], [0.86, 0.43]],
        dtype=np.float32,
    )
    ab_ok, _v2, _r2, margin_ok, flip_ok = cot_teacher.evaluate_search_abstention(
        clear_pw, clear_pw.mean(axis=0), 0, worlds_validated=6, timed_out=False, cfg=cfg
    )
    assert ab_ok is False
    assert margin_ok > 0.35
    assert flip_ok == 0.0

    # 真实闭表无特权环境池 + 原生 `restricted_forks` CRN 零策略融合采集！
    model = _make_tiny_v4_for_real_pool(ext)
    decisions = cot_teacher.generate_search_teacher_from_selfplay(
        model,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        num_games=3,
        max_frames_per_game=2,
        max_steps_per_game=48,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    assert len(decisions) >= 2
    assert any(d.fork_backend == "restricted_forks" for d in decisions)

    for dec in decisions:
        probs = dec.frame.teacher_act_probs
        assert probs is not None
        assert np.isfinite(probs).all()
        assert (probs >= 0.0).all()
        assert float(probs.sum()) == pytest.approx(1.0, abs=1e-4)
        assert dec.fusion_audit.teacher_argmax_matches_info_set is True
        assert dec.fusion_audit.strategy_fusion_gap >= 0.0
        assert dec.plan_ptr_mask[1:] == (0.0, 0.0, 0.0)
        # 严格检查：无反制样本时 mask_disrupt 必为 0.0（严禁补造反制价值）。
        for cs in dec.cand_summaries:
            assert cs.mask_disrupt == (1.0 if cs.disrupt_world_count > 0 else 0.0)
            assert cs.mask_pass == (1.0 if cs.pass_world_count > 0 else 0.0)

    out_pt = tmp_path / "v86_teacher_test.pt"
    audit_json = tmp_path / "teacher_audit_report.json"
    summary = cot_teacher.build_and_save_search_teacher_dataset(decisions, out_pt, audit_json_path=audit_json)
    assert summary["nan_or_inf_tensors"] == 0
    assert summary["zero_series_leakage"] is True
    assert summary["strategy_fusion_audit"]["zero_strategy_fusion_verified"] is True
    assert audit_json.is_file()
    audit_loaded = json.loads(audit_json.read_text(encoding="utf-8"))
    for key in (
        "branch_coverage",
        "ptr_audit",
        "legal_disruption_audit",
        "abstention_rate",
        "rejection_reasons",
        "strategy_fusion_audit",
        "specialty_quota_audit",
    ):
        assert key in audit_loaded

    tr_batches, _val_batches, meta = load_cot_dataset_snapshot(out_pt, device="cpu")
    assert len(tr_batches) >= 1
    assert meta["schema"] == cot_teacher.COT_SEARCH_TEACHER_SCHEMA
    raw = torch.load(str(out_pt), map_location="cpu", weights_only=True)
    for ext_dict in raw["v86_teacher_extras"]["train"]:
        for key in (
            "plan_ptr_mask",
            "v_pass_targets",
            "v_disrupt_targets",
            "v_branch_mask",
            "cand_p_disrupt_targets",
            "cand_v_pass_targets",
            "cand_v_disrupt_targets",
            "cand_branch_masks",
        ):
            assert key in ext_dict
            assert torch.isfinite(ext_dict[key].float()).all()


def test_both_cli_smokes_pure_cpu(tmp_path: Path):
    """⑤ 核验 `cot_arena.py --smoke` 与 `cot_search_teacher.py --smoke` 纯 CPU 双双一键跑通"""
    a_json = tmp_path / "cot_arena_smoke.json"
    a_md = tmp_path / "cot_arena_smoke.md"
    rc_a = cot_arena.main(
        ["--smoke", "--num-pairs", "1", "--max-steps", "40", "--out-json", str(a_json), "--out-md", str(a_md)]
    )
    assert rc_a == 0
    a_data = json.loads(a_json.read_text(encoding="utf-8"))
    assert a_data["arena"]["errors"] == 0
    assert a_data["arena"]["action_diff_rate"] == 0.0
    assert a_data["contrasts"][0]["contrast"] == "F_vs_G"
    assert "F vs G" in a_md.read_text(encoding="utf-8")

    t_pt = tmp_path / "smoke_teacher.pt"
    t_json = tmp_path / "teacher_audit_report.json"
    rc_t = cot_teacher.main(["--smoke", "--out-pt", str(t_pt), "--out-json", str(t_json)])
    assert rc_t == 0
    assert t_pt.is_file()
    t_data = json.loads(t_json.read_text(encoding="utf-8"))
    assert t_data["schema"] == cot_teacher.COT_SEARCH_TEACHER_SCHEMA
    assert t_data["nan_or_inf_tensors"] == 0
    assert t_data["strategy_fusion_audit"]["zero_strategy_fusion_verified"] is True
    assert "independent_referee_audit" in t_data
    assert "human_endgame_audit" in t_data


def test_split_referee_seed_disjoint_negative_returns_and_human_metric_split(ext, packed_world):
    """⑥ 独立裁判种子互异、负收益无截断（含选择偏差虚高）与人类残局任意改招/精确命中分拆"""
    # 1. CLI 参数默认值与显式 `--referee-worlds 32` 核验。
    assert cot_teacher.parse_args([]).referee_worlds == 0
    assert cot_teacher.parse_args(["--referee-worlds", "32"]).referee_worlds == 32

    # 2. 独立裁判种子严格异于搜索种子及搜索探针序列，且拒绝同种子构造。
    mask64 = 0xFFFFFFFFFFFFFFFF
    for s_seed in (0, 1, 20261225, mask64):
        r_seed = cot_teacher.derive_disjoint_referee_seed(s_seed)
        probes = {(s_seed + p * 0x9E3779B9) & mask64 for p in range(64)}
        assert r_seed != (s_seed & mask64)
        assert r_seed not in probes

    with pytest.raises(ValueError, match="strictly different"):
        cot_teacher.IndependentRefereeFrameAudit(
            search_seed=12345,
            referee_seed=12345,
            referee_worlds_requested=8,
            referee_worlds_validated=8,
            fork_backend="restricted_forks",
            base_action_idx=0,
            teacher_action_idx=1,
            search_wp_base=0.4,
            search_wp_teacher=0.5,
            search_gain_signed=0.1,
            referee_wp_base=0.5,
            referee_wp_teacher=0.45,
            referee_delta_signed=-0.05,
            referee_per_world_deltas=(-0.05,) * 8,
            outcome="degraded",
        )

    # 3. 构造 4 例含负收益独立裁判与人类残局目标分拆决策，硬证绝不截断为 0 且口径严分。
    from tcg_ai.games.riftbound.evaluation.cot_dataset import CoTEpisodeFrame

    obs = packed_world()
    dummy_frame = CoTEpisodeFrame(
        obs=obs,
        sequences={"symbols": np.zeros((2,), dtype=np.uint64), "offsets": np.array([0, 1, 2], dtype=np.uint64)},
        masks={"symbols": np.zeros((2,), dtype=np.uint64), "offsets": np.array([0, 1, 2], dtype=np.uint64)},
        actor=0,
        turn=5,
        chosen_cand_idx=0,
    )

    def _mk_human_dec(
        ep: str,
        ser: str,
        *,
        base_idx: int,
        teacher_idx: int,
        base_v: int,
        teacher_v: int,
        target_idx: int,
        target_v: int,
        recovered: bool,
        search_gain: float,
        ref_delta: float | None,
        abstained: bool = False,
        s_seed: int = 100,
    ) -> cot_teacher.SearchTeacherDecision:
        diverged = teacher_idx != base_idx
        ref_obj = None
        if ref_delta is not None:
            r_seed = cot_teacher.derive_disjoint_referee_seed(s_seed)
            out_label = "improved" if ref_delta > 1e-6 else ("degraded" if ref_delta < -1e-6 else "tie")
            ref_obj = cot_teacher.IndependentRefereeFrameAudit(
                search_seed=s_seed,
                referee_seed=r_seed,
                referee_worlds_requested=32,
                referee_worlds_validated=32,
                fork_backend="crn_worldplan_clone",
                base_action_idx=base_idx,
                teacher_action_idx=teacher_idx,
                search_wp_base=0.50,
                search_wp_teacher=0.50 + search_gain,
                search_gain_signed=search_gain,
                referee_wp_base=0.50,
                referee_wp_teacher=0.50 + ref_delta,
                referee_delta_signed=ref_delta,
                referee_per_world_deltas=(ref_delta,) * 32,
                outcome=out_label,
            )
        return cot_teacher.SearchTeacherDecision(
            frame=dummy_frame,
            episode_id=ep,
            series_id=ser,
            specialty_bucket="chain_counter_war",
            fork_backend="crn_worldplan_clone",
            cand_indices=(0, 1),
            cand_summaries=(
                cot_teacher.CandidateBranchSummary(0, 0.5, 0.2, 0.5, 0.5, 1.0, 1.0, 4, 4),
                cot_teacher.CandidateBranchSummary(1, 0.5, 0.2, 0.5, 0.5, 1.0, 1.0, 4, 4),
            ),
            fusion_audit=cot_teacher.StrategyFusionAudit(0.6, 0.6, 0.0, teacher_idx, True),
            v_pass_target=0.5,
            v_disrupt_target=0.5,
            v_branch_mask=(1.0, 1.0),
            plan_verbs=(0, 0, 0, 0),
            plan_ptrs=(-1, -1, -1, -1),
            plan_step_mask=(1.0, 0.0, 0.0, 0.0),
            plan_ptr_mask=(0.0, 0.0, 0.0, 0.0),
            reserve_target=1,
            reserve_bucket_values={"0": 0.5, "1": 0.5, "2": None, "3+": None},
            reserve_value_advantage=0.0,
            abstained=abstained,
            abstention_verdict="ABSTAIN_CLOSE_MARGIN" if abstained else "CONFIDENT_BETTER",
            abstention_reason_zh="test",
            search_margin=abs(search_gain),
            cross_world_flip_rate=0.0,
            worlds_validated=8,
            source="human_endgame",
            base_greedy_idx=base_idx,
            base_greedy_verb=base_v,
            teacher_best_verb=teacher_v,
            diverges_from_base=diverged,
            search_gain_vs_base=search_gain,
            referee_audit=ref_obj,
            human_target_action_idx=target_idx,
            human_target_verb=target_v,
            human_target_desc="Pass",
            teacher_recovered_target_action=recovered,
        )

    # 复现典型 4 例：2 例精确恢复 Pass（其中 1 例独立裁判改好 +4pp、1 例改坏 -10pp），
    # 1 例改招成非目标 Play 且独立裁判改坏 -14pp，1 例未改招。
    decisions = [
        _mk_human_dec(
            "M01073_G01",
            "M01073",
            base_idx=1,
            teacher_idx=0,
            base_v=5,
            teacher_v=1,
            target_idx=0,
            target_v=1,
            recovered=True,
            search_gain=0.12,
            ref_delta=0.04,
            s_seed=101,
        ),
        _mk_human_dec(
            "M08751_G01",
            "M08751",
            base_idx=1,
            teacher_idx=0,
            base_v=5,
            teacher_v=1,
            target_idx=0,
            target_v=1,
            recovered=True,
            search_gain=0.15,
            ref_delta=-0.10,
            s_seed=102,
        ),
        _mk_human_dec(
            "M08826_G01",
            "M08826",
            base_idx=2,
            teacher_idx=1,
            base_v=9,
            teacher_v=5,
            target_idx=0,
            target_v=1,
            recovered=False,
            search_gain=0.10,
            ref_delta=-0.14,
            s_seed=103,
        ),
        _mk_human_dec(
            "M09725_G01",
            "M09725",
            base_idx=1,
            teacher_idx=1,
            base_v=5,
            teacher_v=5,
            target_idx=0,
            target_v=1,
            recovered=False,
            search_gain=0.0,
            ref_delta=None,
            abstained=True,
            s_seed=104,
        ),
    ]

    rep = cot_teacher.build_teacher_audit_report(decisions)
    ref_s = rep["independent_referee_audit"]
    assert ref_s["enabled"] is True
    assert ref_s["all_seeds_disjoint"] is True
    assert ref_s["referee_evaluated_frames"] == 3
    assert ref_s["referee_improved_count"] == 1
    assert ref_s["referee_degraded_count"] == 2
    assert ref_s["referee_tie_count"] == 0
    assert ref_s["referee_improved_rate"] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert ref_s["referee_degraded_rate"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    # 硬证负收益不被截断为 0，且选择偏差虚高 = 搜索均增 - 独立裁判均增！
    assert ref_s["referee_net_gain_pp"] == pytest.approx((-14.0 - 10.0 + 4.0) / 3.0, abs=1e-3)
    assert ref_s["referee_net_gain_pp"] < 0.0
    assert ref_s["referee_net_gain_ci95_pp"][0] < 0.0
    assert ref_s["all_frames_referee_net_gain_pp"] == pytest.approx(-5.0, abs=1e-3)
    assert ref_s["mean_search_gain_pp"] == pytest.approx((12.0 + 15.0 + 10.0) / 3.0, abs=1e-3)
    assert ref_s["selection_bias_inflation_pp"] == pytest.approx(
        ref_s["mean_search_gain_pp"] - ref_s["referee_net_gain_pp"],
        abs=1e-3,
    )
    assert ref_s["selection_bias_inflation_pp"] > 15.0

    # 硬证人类残局「任意改招率」与「精确命中人类标注率」严格分拆！
    hm = rep["human_endgame_audit"]
    assert hm["num_human_frames"] == 4
    assert hm["human_any_change_count"] == 3
    assert hm["human_any_change_rate"] == pytest.approx(0.75)
    assert hm["human_exact_target_recovery_count"] == 2
    assert hm["human_exact_target_recovery_rate"] == pytest.approx(0.50)
    assert hm["human_changed_to_non_target_count"] == 1
    by_ep = {row["episode_id"]: row for row in hm["per_case_records"]}
    assert by_ep["M01073_G01"]["teacher_recovered_target_action"] is True
    assert by_ep["M08826_G01"]["diverges_from_base"] is True
    assert by_ep["M08826_G01"]["teacher_recovered_target_action"] is False
    assert by_ep["M08826_G01"]["referee_delta_signed"] == pytest.approx(-0.14)

    # 4. 真实闭表无特权环境池上纯 CPU 端到端实跑 `evaluate_independent_referee_audit`！
    model = _make_tiny_v4_for_real_pool(ext)
    pool = ext.Feat4EnvPool(
        str(DEFAULT_PACK),
        str(DEFAULT_DECKS),
        1,
        known_to_viewer=False,
        enable_privileged=False,
        enable_transition=True,
        payment_version=2,
        suppress_basic_runes=True,
        fold_equivalent_runes=True,
    )
    pool.reset_slots([(0, 0, 1, 20261225)])
    root_paths: list[np.ndarray] = []
    actor = 0
    for _ in range(40):
        b = pool.observe_and_legal_batch([0], limit=4096)
        if len(b.get("forced_slots", ())) > 0:
            pool.step([(0, b["forced_paths"][0])])
            continue
        if bool(b["exhaustive"][0]) and int(b["frame_offsets"][1]) - int(b["frame_offsets"][0]) >= 2:
            obs_now = pool.observe_for_slots([0])
            if int(obs_now["global"][0, cot_teacher._G_TURN]) >= 1:
                root_paths = cot_teacher.split_paths(b["sequences"])
                actor = int(obs_now["frames"][0, 0])
                break
        [(_, tw)] = pool.tactical_actions_for_slots([0], temperature=0.0, epsilon=0.0)
        pool.step([(0, tw)])
    assert len(root_paths) >= 2

    live_ref = cot_teacher.evaluate_independent_referee_audit(
        pool,
        0,
        root_paths,
        base_action_idx=0,
        teacher_action_idx=1,
        search_wp_base=0.50,
        search_wp_teacher=0.60,
        model=model,
        root_actor=actor,
        search_seed=20261225,
        referee_worlds=4,
        rollout_steps=4,
        device=torch.device("cpu"),
    )
    assert live_ref.referee_seed != live_ref.search_seed
    assert live_ref.fork_backend == "restricted_forks"
    assert live_ref.referee_worlds_validated == 4
    assert len(live_ref.referee_per_world_deltas) == 4
    assert live_ref.referee_delta_signed == pytest.approx(
        live_ref.referee_wp_teacher - live_ref.referee_wp_base,
        abs=1e-5,
    )


def test_open_decklist_real_engine_resampling_8_vs_32_zero_overlap_and_invariance(ext):
    """⑦ 真实引擎开表 3 局 × 3 局面（9 局面）：W_search=8 / W_referee=32 全互异、零重合、公开观测零变化"""
    model = _make_tiny_v4_for_real_pool(ext)
    pool = ext.Feat4EnvPool(
        str(DEFAULT_PACK),
        str(DEFAULT_DECKS),
        70,
        known_to_viewer=True,
        enable_privileged=False,
        enable_transition=True,
        payment_version=2,
        suppress_basic_runes=True,
        fold_equivalent_runes=True,
    )

    checked_positions = 0
    for game_idx in range(3):
        pool.reset_slots([(0, game_idx, (game_idx + 1) % len(pool.deck_ids), 20261225 + game_idx * 97)])
        positions_this_game = 0
        for step_i in range(80):
            if positions_this_game >= 3:
                break
            b = pool.observe_and_legal_batch([0], limit=4096)
            if b.get("errors"):
                break
            if len(b.get("forced_slots", ())) > 0:
                if pool.step([(0, b["forced_paths"][0])])[0] is not None:
                    break
                continue
            obs_now = pool.observe_for_slots([0])
            turn = int(obs_now["global"][0, cot_teacher._G_TURN])
            if turn >= 1 and bool(b["exhaustive"][0]) and int(b["frame_offsets"][1]) - int(b["frame_offsets"][0]) >= 2:
                root_paths = cot_teacher.split_paths(b["sequences"])
                actor = int(obs_now["frames"][0, 0])
                s_seed = 20261225 + game_idx * 1000 + step_i * 17
                _q_s, _sum_s, backend_s, meta_s = cot_teacher.evaluate_crn_candidate_worlds_with_audit(
                    pool,
                    0,
                    root_paths,
                    [0, 1],
                    model,
                    actor,
                    num_worlds=8,
                    rollout_steps=1,
                    seed=s_seed,
                    device=torch.device("cpu"),
                    closed_decklist=False,
                )
                assert backend_s == "snapshot_resampled"
                assert meta_s.unique_worlds == 8
                assert meta_s.public_obs_invariance_verified is True

                ref = cot_teacher.evaluate_independent_referee_audit(
                    pool,
                    0,
                    root_paths,
                    base_action_idx=0,
                    teacher_action_idx=1,
                    search_wp_base=float(_q_s[:, 0].mean()),
                    search_wp_teacher=float(_q_s[:, 1].mean()),
                    model=model,
                    root_actor=actor,
                    search_seed=s_seed,
                    referee_worlds=32,
                    rollout_steps=1,
                    device=torch.device("cpu"),
                    closed_decklist=False,
                    search_world_hashes=meta_s.world_hashes,
                )
                assert ref.fork_backend == "snapshot_resampled"
                assert ref.unique_search_worlds == 8
                assert ref.unique_referee_worlds == 32
                assert ref.search_referee_overlap_worlds == 0
                assert ref.public_obs_invariance_verified is True
                positions_this_game += 1
                checked_positions += 1

            [(_, tw)] = pool.tactical_actions_for_slots([0], temperature=0.0, epsilon=0.0)
            if pool.step([(0, tw)])[0] is not None:
                break

    assert checked_positions == 9


def test_resampling_failure_raises_without_silent_copy_fallback(ext):
    """⑧ 注入重采样异常与退化复制：硬证立即抛错中止，绝不静默调用 `diagnostic_copy_slots` 复制原局面"""
    model = _make_tiny_v4_for_real_pool(ext)
    pool = ext.Feat4EnvPool(
        str(DEFAULT_PACK),
        str(DEFAULT_DECKS),
        16,
        known_to_viewer=True,
        enable_privileged=False,
        enable_transition=True,
        payment_version=2,
        suppress_basic_runes=True,
        fold_equivalent_runes=True,
    )
    pool.reset_slots([(0, 0, 1, 20261225)])
    root_paths: list[np.ndarray] = []
    actor = 0
    for _ in range(40):
        b = pool.observe_and_legal_batch([0], limit=4096)
        if len(b.get("forced_slots", ())) > 0:
            pool.step([(0, b["forced_paths"][0])])
            continue
        obs_now = pool.observe_for_slots([0])
        if (
            int(obs_now["global"][0, cot_teacher._G_TURN]) >= 1
            and bool(b["exhaustive"][0])
            and int(b["frame_offsets"][1]) - int(b["frame_offsets"][0]) >= 2
        ):
            root_paths = cot_teacher.split_paths(b["sequences"])
            actor = int(obs_now["frames"][0, 0])
            break
        [(_, tw)] = pool.tactical_actions_for_slots([0], temperature=0.0, epsilon=0.0)
        pool.step([(0, tw)])
    assert len(root_paths) >= 2

    class _FailingResampleProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.copy_calls = 0

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def load_snapshot_resampled(self, *_args: Any, **_kwargs: Any) -> None:
            raise ValueError("injected resample failure")

        def diagnostic_copy_slots(self, *args: Any, **kwargs: Any) -> Any:
            self.copy_calls += 1
            return self._inner.diagnostic_copy_slots(*args, **kwargs)

    proxy_fail = _FailingResampleProxy(pool)
    with pytest.raises(RuntimeError, match="no silent copy fallback"):
        cot_teacher.evaluate_crn_candidate_worlds_with_audit(
            proxy_fail,
            0,
            root_paths,
            [0, 1],
            model,
            actor,
            num_worlds=4,
            rollout_steps=1,
            seed=20261225,
            device=torch.device("cpu"),
            closed_decklist=False,
        )
    assert proxy_fail.copy_calls == 0

    class _CollapsedExactProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def load_snapshot_resampled(self, dst_slot: int, blob: bytes, _s: int, _w: int) -> None:
            self._inner.load_snapshot_exact(dst_slot, blob)

    proxy_collapsed = _CollapsedExactProxy(pool)
    with pytest.raises(RuntimeError, match="collapsed to 1 unique world"):
        cot_teacher.evaluate_crn_candidate_worlds_with_audit(
            proxy_collapsed,
            0,
            root_paths,
            [0, 1],
            model,
            actor,
            num_worlds=4,
            rollout_steps=1,
            seed=20261225,
            device=torch.device("cpu"),
            closed_decklist=False,
        )

    # 公开观测篡改检测硬断言。
    o0 = pool.observe_for_slots([0])
    o_bad = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in o0.items()}
    o_bad["global"][0, 0] += 1
    with pytest.raises(RuntimeError, match="public observation invariance violated"):
        cot_teacher._assert_public_obs_invariant(o0, o_bad, context="unit_test")


def test_human_endgame_cross_platform_path_resolution_strict(
    ext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """跨平台人类残局回放路径解析与 `strict_all_loaded` 缺题抛错"""
    # 1. CLI 参数解析核验。
    parsed = cot_teacher.parse_args(
        ["--human-replays-dir", str(tmp_path), "--expected-endgame-count", "4", "--referee-worlds", "32"]
    )
    assert parsed.human_replays_dir == tmp_path
    assert parsed.expected_endgame_count == 4
    assert parsed.referee_worlds == 32

    # 2. 五级跨平台回放路径查找顺序核验（模拟 Windows 绝对路径在 Linux 缺失）。
    from types import SimpleNamespace

    rec_mock = SimpleNamespace(
        game_id="M01073_G01",
        extra={
            "arenabar_replay_path": r"Z:\fake_windows_drive\games\M01073_G01.kernel_replay.json",
            "arenabar_replay_file": "M01073_G01.kernel_replay.json",
        },
    )
    jpath = tmp_path / "sub" / "train.jsonl"
    jpath.parent.mkdir(parents=True, exist_ok=True)
    fake_data_root = tmp_path / "tcg_data"
    monkeypatch.setenv("TCG_DATA_DIR", str(fake_data_root))

    # Tier 5: $TCG_DATA_DIR/replays/riftbound/arenabar_phaseC_wave6/full-allow-banned/games
    t5 = fake_data_root / "replays" / "riftbound" / "arenabar_phaseC_wave6" / "full-allow-banned" / "games"
    t5.mkdir(parents=True, exist_ok=True)
    f5 = t5 / "M01073_G01.kernel_replay.json"
    f5.write_text("{}", encoding="utf-8")
    hit5, _ = cot_teacher.resolve_human_replay_path(rec_mock, jsonl_path=jpath)
    assert hit5 == f5

    # Tier 4 覆盖 Tier 5: $TCG_DATA_DIR/replays/riftbound/human_bc_v1/raw/games
    t4 = fake_data_root / "replays" / "riftbound" / "human_bc_v1" / "raw" / "games"
    t4.mkdir(parents=True, exist_ok=True)
    f4 = t4 / "M01073_G01.kernel_replay.json"
    f4.write_text("{}", encoding="utf-8")
    hit4, _ = cot_teacher.resolve_human_replay_path(rec_mock, jsonl_path=jpath)
    assert hit4 == f4

    # Tier 3 覆盖 Tier 4: jsonl_path.parent / "human_replays"
    t3 = jpath.parent / "human_replays"
    t3.mkdir(parents=True, exist_ok=True)
    f3 = t3 / "M01073_G01.kernel_replay.json"
    f3.write_text("{}", encoding="utf-8")
    hit3, _ = cot_teacher.resolve_human_replay_path(rec_mock, jsonl_path=jpath)
    assert hit3 == f3

    # Tier 2 覆盖 Tier 3: jsonl_path.parent
    f2 = jpath.parent / "M01073_G01.kernel_replay.json"
    f2.write_text("{}", encoding="utf-8")
    hit2, _ = cot_teacher.resolve_human_replay_path(rec_mock, jsonl_path=jpath)
    assert hit2 == f2

    # Tier 1 覆盖 Tier 2: 显式 replays_dir
    t1 = tmp_path / "explicit_replays"
    t1.mkdir(parents=True, exist_ok=True)
    f1 = t1 / "M01073_G01.kernel_replay.json"
    f1.write_text("{}", encoding="utf-8")
    hit1, _ = cot_teacher.resolve_human_replay_path(rec_mock, jsonl_path=jpath, replays_dir=t1)
    assert hit1 == f1

    # 3. `strict_all_loaded=True` 缺题立刻抛错，绝不静默产出 0 帧！
    missing_jsonl = tmp_path / "missing_case.jsonl"
    missing_jsonl.write_text(
        json.dumps(
            {
                "schema_version": "riftbound-endgame-bank/v1",
                "record_id": "eb_missing_01",
                "pack_sha256": "p0",
                "deck0": "ab_d0",
                "deck1": "ab_d1",
                "seed": 123,
                "turn": 5,
                "step": 42,
                "actor": 0,
                "phase_tag": "chain",
                "action_prefix": [],
                "mistake_category": "MANA_OR_COUNTER_MISPLAY",
                "severity": "blunder",
                "played_action_path": [[0, 5, 0, 0], [0, 0, 0, 0]],
                "best_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
                "played_action_desc": "Play x",
                "best_action_desc": "Pass",
                "wp_played": 0.2,
                "wp_best": 0.8,
                "wp_gap": 0.6,
                "abstained": False,
                "abstention_verdict": "CONFIDENT_BETTER",
                "difficulty_bucket": "hard",
                "game_id": "M99999_G01",
                "series_id": "M99999",
                "split": "train",
                "public_board_fingerprint": "fp",
                "source": "human_arenabar",
                "extra": {
                    "arenabar_replay_path": r"Z:\nowhere\M99999_G01.kernel_replay.json",
                    "arenabar_replay_file": "M99999_G01.kernel_replay.json",
                    "decision_idx": 42,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    model = _make_tiny_v4_for_real_pool(ext)
    with pytest.raises(RuntimeError, match="replay file not found"):
        cot_teacher.generate_search_teacher_from_endgame_jsonl(
            model,
            ext,
            [missing_jsonl],
            pack=DEFAULT_PACK,
            decks_dir=DEFAULT_DECKS,
            strict_all_loaded=True,
            cfg=cot_teacher.SearchTeacherConfig(num_worlds=2, rollout_steps=1, closed_decklist=False),
            device=torch.device("cpu"),
        )


def test_real_human_endgame_world_resampling(ext, tmp_path: Path):
    """用四道可选人类训练残局验证跨平台回放定位、重采样和读牌标签"""
    train_path = os.environ.get("TCG_CHAIN_RESTRAINT_TRAIN_JSONL")
    if not train_path:
        pytest.skip("set TCG_CHAIN_RESTRAINT_TRAIN_JSONL for the four human training cases")
    real_jsonl = Path(train_path)
    wave6 = data_root() / "replays/riftbound/arenabar_phaseC_wave6"
    wave6_pack = wave6 / "packs/riftbound_wave6.tcgpak"
    real_replays_dir = wave6 / "full-allow-banned/games"
    rewritten = tmp_path / "train_rewritten_cross_platform.jsonl"
    rows_out = []
    for line in real_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        obj["extra"]["arenabar_replay_path"] = f"Z:\\nonexistent_host\\{obj['extra']['arenabar_replay_file']}"
        rows_out.append(json.dumps(obj, ensure_ascii=False))
    rewritten.write_text("\n".join(rows_out) + "\n", encoding="utf-8")

    w6_pool = ext.Feat4EnvPool(str(wave6_pack), str(DEFAULT_DECKS), 1, known_to_viewer=True)
    w6_table = load_aligned_card_features(
        list(w6_pool.card_ids),
        fallback_emb_dim=16,
        struct_features=w6_pool.card_struct_features(),
    )
    torch.manual_seed(20261225)
    w6_model = V4Model(_TINY_T28, w6_table).eval()

    decs = cot_teacher.generate_search_teacher_from_endgame_jsonl(
        w6_model,
        ext,
        [rewritten],
        pack=wave6_pack,
        decks_dir=DEFAULT_DECKS,
        replays_dir=real_replays_dir,
        expected_count=4,
        strict_all_loaded=True,
        cfg=cot_teacher.SearchTeacherConfig(
            num_worlds=4,
            referee_worlds=4,
            rollout_steps=1,
            closed_decklist=False,
            seed=20261225,
        ),
        device=torch.device("cpu"),
    )
    assert len(decs) == 4
    for d in decs:
        assert d.fork_backend == "worldplan_resampled"
        assert d.unique_search_worlds == 4
        assert d.public_obs_invariance_verified is True
        assert d.has_privileged_opp_obs is True
        assert d.opp_read_mask == (1.0,) * 10
    rep = cot_teacher.build_teacher_audit_report(decs)
    assert rep["human_endgame_audit"]["num_human_frames"] == 4
    assert rep["opp_read_label_audit"]["privileged_obs_frames"] == 4
    assert rep["world_resampling_audit"]["public_obs_invariance_verified"] is True
    assert rep["world_resampling_audit"]["min_unique_search_worlds_with_hidden_randomness"] == 4


def test_no_false_pass_bait_mislabeled_plan_and_hard_assertion(packed_world, tmp_path: Path):
    """⑩ P0 `PASS_BAIT` 误标清零：ResourceTap/AcceptOrPay 绝不标 `PASS_BAIT`，违规直接触发硬断言"""
    from tcg_ai.common.models.cot_v8 import PlanVerb, map_wire_verb_to_plan_verb
    from tcg_ai.games.riftbound.evaluation.cot_dataset import CoTEpisodeFrame

    assert map_wire_verb_to_plan_verb(1) == PlanVerb.PASS_BAIT
    for unmapped in (3, 4, 18, 19, 22, 99):
        assert map_wire_verb_to_plan_verb(unmapped) is None

    obs = packed_world()
    frame = CoTEpisodeFrame(
        obs=obs,
        sequences={"symbols": np.zeros((2,), dtype=np.uint64), "offsets": np.array([0, 1, 2], dtype=np.uint64)},
        masks={"symbols": np.zeros((2,), dtype=np.uint64), "offsets": np.array([0, 1, 2], dtype=np.uint64)},
        actor=0,
        turn=3,
        chosen_cand_idx=1,
        teacher_act_probs=np.array([0.0, 1.0], dtype=np.float32),
        value_target=0.65,
        abstained=False,
    )

    clean_res_tap_dec = cot_teacher.SearchTeacherDecision(
        frame=frame,
        episode_id="ep_restap_0",
        series_id="ser_restap_0",
        specialty_bucket="general_random",
        fork_backend="restricted_forks",
        cand_indices=(0, 1),
        cand_summaries=(
            cot_teacher.CandidateBranchSummary(0, 0.45, 0.1, 0.45, 0.45, 1.0, 1.0, 6, 2),
            cot_teacher.CandidateBranchSummary(1, 0.65, 0.1, 0.65, 0.65, 1.0, 1.0, 6, 2),
        ),
        fusion_audit=cot_teacher.StrategyFusionAudit(0.65, 0.65, 0.0, 1, True),
        v_pass_target=0.65,
        v_disrupt_target=0.65,
        v_branch_mask=(1.0, 1.0),
        plan_verbs=(int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN)),
        plan_ptrs=(-1, -1, -1, -1),
        plan_step_mask=(0.0, 0.0, 0.0, 0.0),
        plan_ptr_mask=(0.0, 0.0, 0.0, 0.0),
        reserve_target=1,
        reserve_bucket_values={"0": 0.45, "1": 0.65, "2": None, "3+": None},
        reserve_value_advantage=0.20,
        abstained=False,
        abstention_verdict="CONFIDENT_BETTER",
        abstention_reason_zh="ok",
        search_margin=0.20,
        cross_world_flip_rate=0.0,
        worlds_validated=8,
        base_greedy_idx=0,
        base_greedy_verb=1,
        teacher_best_verb=18,
        diverges_from_base=True,
        search_gain_vs_base=0.20,
        root_wire_verb=18,
        followup_wire_verbs=(18, 3, 4),
        action_supervision_mask=True,
        unique_root_plan_mask=False,
        branch_supervision_mask=False,
        top1_vs_top2_margin=0.20,
        soft_dist_search_gain_vs_base=0.20,
        response_change_category="resource_or_other",
    )
    rep = cot_teacher.build_teacher_audit_report([clean_res_tap_dec])
    assert rep["plan_label_audit"]["false_pass_label_count"] == 0
    assert rep["ptr_audit"]["false_pass_label_count"] == 0
    assert rep["plan_label_audit"]["unmappable_root_frames"] == 1
    assert rep["supervision_masks_audit"]["action_supervision_valid_frames"] == 1
    assert rep["supervision_masks_audit"]["unique_root_plan_valid_frames"] == 0

    # 故意注入 ResourceTap(18) 误标为 PASS_BAIT 且 plan_step_mask=1.0，硬证报告与落盘均抛错阻断！
    poisoned = replace(
        clean_res_tap_dec,
        plan_verbs=(int(PlanVerb.PASS_BAIT), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN)),
        plan_step_mask=(1.0, 0.0, 0.0, 0.0),
    )
    with pytest.raises(AssertionError, match="false_pass_label_count"):
        cot_teacher.build_teacher_audit_report([poisoned])
    with pytest.raises(AssertionError, match="false_pass_label_count"):
        cot_teacher.build_search_teacher_cot_dataset([poisoned], tmp_path / "poisoned.pt")


def test_abstention_gate_best_vs_base_three_masks_indep_rejects_and_soft_dist(packed_world, tmp_path: Path):
    """⑪ `best vs base_greedy` 门禁、两好招打平三掩码分离、独立非互斥拒绝计数与软分布正收益守护"""
    from tcg_ai.common.models.cot_v8 import PlanVerb
    from tcg_ai.games.riftbound.evaluation.cot_dataset import CoTEpisodeFrame

    # 1. 两等价好招（cand 1=0.60, cand 2=0.595）均大幅击败底座（cand 0=0.40），且 cand 3=0.05 是大烂招！
    q_tied_good = np.asarray(
        [
            [0.38, 0.60, 0.59, 0.05],
            [0.42, 0.62, 0.61, 0.04],
            [0.39, 0.58, 0.58, 0.06],
            [0.41, 0.61, 0.60, 0.05],
            [0.40, 0.59, 0.59, 0.05],
            [0.37, 0.60, 0.59, 0.03],
            [0.43, 0.61, 0.60, 0.07],
            [0.40, 0.59, 0.60, 0.05],
        ],
        dtype=np.float32,
    )
    cfg = cot_teacher.SearchTeacherConfig(
        min_search_margin=0.02,
        max_cross_world_flip_rate=None,
        require_lcb_positive=True,
        require_wilcoxon_alpha=0.10,
        good_set_tol=0.015,
        unique_root_margin=0.02,
        policy_temperature=0.08,
    )
    probs, best_idx, _fa = cot_teacher.compute_info_set_policy_and_fusion_audit(
        q_tied_good,
        [0, 1, 2, 3],
        num_root_actions=4,
        temperature=cfg.policy_temperature,
        base_action_idx=0,
        good_set_tol=cfg.good_set_tol,
    )
    assert best_idx == 1
    assert float(probs[0]) == 0.0  # 底座劣招不分配软概率
    assert float(probs[3]) == 0.0  # 大烂招不分配软概率，彻底根治软分布收益倒挂！
    assert float(probs[1]) > 0.0 and float(probs[2]) > 0.0  # 两等价好招均分软概率

    means = q_tied_good.mean(axis=0)
    soft_gain = float(np.dot(probs, means) - means[0])
    assert soft_gain > 0.19

    det = cot_teacher.evaluate_search_gate_detailed(
        q_tied_good,
        means,
        best_local_idx=1,
        worlds_validated=8,
        timed_out=False,
        cfg=cfg,
        base_local_idx=0,
        soft_dist_search_gain_vs_base=soft_gain,
    )
    assert det.comparison_mode == "best_vs_base_greedy"
    assert det.action_supervision_mask is True
    assert det.abstained is False
    assert det.top1_vs_top2_margin < cfg.unique_root_margin  # ~0.005 < 0.02
    unique_root_mask = det.action_supervision_mask and (det.top1_vs_top2_margin >= cfg.unique_root_margin)
    branch_mask = unique_root_mask
    assert unique_root_mask is False
    assert branch_mask is False

    # 2. 独立非互斥拒绝计数：同时触发 margin、lcb、wilcoxon、flip、soft_dist_nonpositive_gain 时全部记 True！
    q_noisy = np.asarray(
        [
            [0.50, 0.52],
            [0.50, 0.49],
            [0.50, 0.51],
            [0.50, 0.49],
            [0.50, 0.52],
            [0.50, 0.49],
            [0.50, 0.51],
            [0.50, 0.49],
        ],
        dtype=np.float32,
    )
    det_bad = cot_teacher.evaluate_search_gate_detailed(
        q_noisy,
        q_noisy.mean(axis=0),
        best_local_idx=1,
        worlds_validated=8,
        timed_out=False,
        cfg=cfg,
        base_local_idx=0,
        soft_dist_search_gain_vs_base=-0.01,
    )
    assert det_bad.action_supervision_mask is False
    assert det_bad.abstained is True
    for k in (
        "reject_margin_lt_min",
        "reject_lcb_le_zero",
        "reject_wilcoxon_p_gt_alpha",
        "reject_flip_gt_35",
        "reject_soft_dist_nonpositive_gain",
    ):
        assert det_bad.rejection_flags[k] is True

    # 3. 验证默认 `max_cross_world_flip_rate=None` 时，W=16 下 37.5% 轻微反转但强正收益帧仅诊断计数、不硬切！
    q_mild_flip = np.asarray(
        [[0.40, 0.72], [0.40, 0.70], [0.40, 0.68], [0.40, 0.71], [0.40, 0.69]] * 2 + [[0.40, 0.39]] * 6,
        dtype=np.float32,
    )
    det_mf = cot_teacher.evaluate_search_gate_detailed(
        q_mild_flip,
        q_mild_flip.mean(axis=0),
        best_local_idx=1,
        worlds_validated=16,
        timed_out=False,
        cfg=cfg,
        base_local_idx=0,
        soft_dist_search_gain_vs_base=float(q_mild_flip[:, 1].mean() - q_mild_flip[:, 0].mean()),
    )
    assert det_mf.rejection_flags["reject_flip_gt_35"] is True
    assert det_mf.action_supervision_mask is True
    # 显式开启 `max_cross_world_flip_rate=0.35` 时同一批样本被硬切，证明开关生效。
    det_mf_hard = cot_teacher.evaluate_search_gate_detailed(
        q_mild_flip,
        q_mild_flip.mean(axis=0),
        best_local_idx=1,
        worlds_validated=16,
        timed_out=False,
        cfg=replace(cfg, max_cross_world_flip_rate=0.35),
        base_local_idx=0,
        soft_dist_search_gain_vs_base=float(q_mild_flip[:, 1].mean() - q_mild_flip[:, 0].mean()),
    )
    assert det_mf_hard.action_supervision_mask is False

    # 4. 验证三独立掩码打包落盘 `.pt` 并正确挂载到 `CoTBatch` 与 `v86_teacher_extras`。
    obs = packed_world()
    sym_4 = np.asarray(
        [
            [0, 1, 0, 0],
            [0, 0, 0, 0],
            [0, 5, 0, 0],
            [0, 0, 0, 0],
            [0, 5, 0, 0],
            [0, 0, 0, 0],
            [0, 9, 0, 0],
            [0, 0, 0, 0],
        ],
        dtype=np.uint64,
    )
    f_tied = CoTEpisodeFrame(
        obs=obs,
        sequences={"symbols": sym_4, "offsets": np.array([0, 2, 4, 6, 8], dtype=np.uint64)},
        masks={"symbols": sym_4, "offsets": np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.uint64)},
        actor=0,
        turn=4,
        chosen_cand_idx=1,
        teacher_act_probs=probs,
        value_target=float(means[1]),
        abstained=False,
    )
    dec_tied = cot_teacher.SearchTeacherDecision(
        frame=f_tied,
        episode_id="ep_tied",
        series_id="ser_tied",
        specialty_bucket="showdown_response_reserve",
        fork_backend="restricted_forks",
        cand_indices=(0, 1, 2, 3),
        cand_summaries=tuple(
            cot_teacher.CandidateBranchSummary(i, float(means[i]), 0.25, float(means[i]), 0.5, 1.0, 1.0, 6, 2)
            for i in range(4)
        ),
        fusion_audit=cot_teacher.StrategyFusionAudit(float(means[1]), float(means[1]), 0.0, 1, True),
        v_pass_target=float(means[1]),
        v_disrupt_target=0.5,
        v_branch_mask=(1.0, 1.0),
        plan_verbs=(int(PlanVerb.PLAY), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN)),
        plan_ptrs=(-1, -1, -1, -1),
        plan_step_mask=(1.0, 0.0, 0.0, 0.0),
        plan_ptr_mask=(0.0, 0.0, 0.0, 0.0),
        reserve_target=2,
        reserve_bucket_values={"0": 0.4, "1": None, "2": 0.6, "3+": None},
        reserve_value_advantage=0.2,
        abstained=False,
        abstention_verdict="CONFIDENT_BETTER",
        abstention_reason_zh="ok",
        search_margin=det.search_margin,
        cross_world_flip_rate=det.flip_rate,
        worlds_validated=8,
        base_greedy_idx=0,
        base_greedy_verb=1,
        teacher_best_verb=5,
        diverges_from_base=True,
        search_gain_vs_base=float(means[1] - means[0]),
        root_wire_verb=5,
        action_supervision_mask=True,
        unique_root_plan_mask=False,
        branch_supervision_mask=False,
        top1_vs_top2_margin=det.top1_vs_top2_margin,
        rejection_flags=det.rejection_flags,
        soft_dist_search_gain_vs_base=soft_gain,
        response_change_category="active_counter",
    )
    out_pt = tmp_path / "three_masks.pt"
    out_json = tmp_path / "three_masks.json"
    summary = cot_teacher.build_search_teacher_cot_dataset([dec_tied], out_pt, audit_json_path=out_json, gate_cfg=cfg)
    assert summary["supervision_masks_audit"]["tied_good_set_action_only_frames"] == 1
    assert summary["soft_teacher_distribution_audit"]["negative_soft_dist_search_gain_frames"] == 0
    assert summary["gate_config_snapshot"]["min_search_margin"] == pytest.approx(0.02)

    raw = torch.load(str(out_pt), map_location="cpu", weights_only=True)
    ext0 = raw["v86_teacher_extras"]["train"][0]
    assert ext0["action_supervision_mask"].tolist() == [True]
    assert ext0["unique_root_plan_mask"].tolist() == [False]
    assert ext0["branch_supervision_mask"].tolist() == [False]

    reloaded_train, _, _ = load_cot_dataset_snapshot(out_pt, device="cpu")
    b0 = reloaded_train[0]
    assert b0.action_supervision_mask is not None and b0.action_supervision_mask.tolist() == [True]
    assert b0.unique_root_plan_mask is not None and b0.unique_root_plan_mask.tolist() == [False]
    assert b0.branch_supervision_mask is not None and b0.branch_supervision_mask.tolist() == [False]


def test_four_way_response_taxonomy_and_w16_first_k_ablation(packed_world):
    """⑫ 四类响应改招精细分类 + 完整 `W=16` Q 矩阵落盘与 `ablate_first_k_worlds_vs_full(k=8)` 无泄露配对消融"""
    from tcg_ai.common.models.cot_v8 import PlanVerb
    from tcg_ai.games.riftbound.evaluation.cot_dataset import CoTEpisodeFrame

    # 1. 四类响应改招精准分类核验（彻底将 ResourceTap 与主阶段动作剥离到 resource_or_other）。
    obs_resp = packed_world()
    obs_resp["global"][0, cot_teacher._G_WINDOW_TYPE] = 3  # chain window
    obs_main = packed_world()
    obs_main["global"][0, cot_teacher._G_WINDOW_TYPE] = 0
    obs_main["global"][0, cot_teacher._G_CHAIN_LEN] = 0
    obs_main["global"][0, cot_teacher._G_IS_CHAIN_WINDOW] = 0
    obs_main["global"][0, cot_teacher._G_SHOWDOWN_SITE] = -1

    assert cot_teacher.classify_response_change_category(obs_resp, 1, 5, diverges_from_base=True) == "active_counter"
    assert cot_teacher.classify_response_change_category(obs_resp, 5, 1, diverges_from_base=True) == "restraint_pass"
    assert (
        cot_teacher.classify_response_change_category(obs_resp, 5, 9, diverges_from_base=True)
        == "counter_target_or_timing"
    )
    assert (
        cot_teacher.classify_response_change_category(obs_resp, 1, 18, diverges_from_base=True) == "resource_or_other"
    )
    assert cot_teacher.classify_response_change_category(obs_main, 1, 5, diverges_from_base=True) == "resource_or_other"
    assert cot_teacher.classify_response_change_category(obs_resp, 1, 1, diverges_from_base=False) == "unchanged"

    # 2. `W=16` 全矩阵 vs 前 `k=8` 世界无泄露配对消融（按 episode_id 聚类全帧回退底座净收益与 CI95）。
    frame = CoTEpisodeFrame(
        obs=obs_resp,
        sequences={"symbols": np.zeros((3,), dtype=np.uint64), "offsets": np.array([0, 1, 2, 3], dtype=np.uint64)},
        masks={"symbols": np.zeros((3,), dtype=np.uint64), "offsets": np.array([0, 1, 2, 3], dtype=np.uint64)},
        actor=0,
        turn=6,
        chosen_cand_idx=1,
    )

    def _mk_w16_dec(
        ep_id: str,
        q16: np.ndarray,
        ref_wp_map: dict[int, float],
        cat: str,
    ) -> cot_teacher.SearchTeacherDecision:
        means16 = q16.mean(axis=0)
        best16 = int(np.argmax(means16))
        ref_delta = float(ref_wp_map[best16] - ref_wp_map[0])
        ref_audit = cot_teacher.IndependentRefereeFrameAudit(
            search_seed=1000,
            referee_seed=cot_teacher.derive_disjoint_referee_seed(1000),
            referee_worlds_requested=32,
            referee_worlds_validated=32,
            fork_backend="restricted_forks",
            base_action_idx=0,
            teacher_action_idx=best16,
            search_wp_base=float(means16[0]),
            search_wp_teacher=float(means16[best16]),
            search_gain_signed=float(means16[best16] - means16[0]),
            referee_wp_base=float(ref_wp_map[0]),
            referee_wp_teacher=float(ref_wp_map[best16]),
            referee_delta_signed=ref_delta,
            referee_per_world_deltas=(ref_delta,) * 32,
            outcome="improved" if ref_delta > 1e-6 else ("degraded" if ref_delta < -1e-6 else "tie"),
            soft_dist_referee_gain_vs_base=ref_delta,
            referee_cand_wp=ref_wp_map,
        )
        return cot_teacher.SearchTeacherDecision(
            frame=frame,
            episode_id=ep_id,
            series_id=ep_id,
            specialty_bucket="chain_counter_war",
            fork_backend="restricted_forks",
            cand_indices=(0, 1, 2),
            cand_summaries=tuple(
                cot_teacher.CandidateBranchSummary(i, float(means16[i]), 0.2, float(means16[i]), 0.5, 1.0, 1.0, 12, 4)
                for i in range(3)
            ),
            fusion_audit=cot_teacher.StrategyFusionAudit(
                float(means16[best16]), float(means16[best16]), 0.0, best16, True
            ),
            v_pass_target=float(means16[best16]),
            v_disrupt_target=0.5,
            v_branch_mask=(1.0, 1.0),
            plan_verbs=(int(PlanVerb.PLAY), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN)),
            plan_ptrs=(-1, -1, -1, -1),
            plan_step_mask=(1.0, 0.0, 0.0, 0.0),
            plan_ptr_mask=(0.0, 0.0, 0.0, 0.0),
            reserve_target=1,
            reserve_bucket_values={"0": 0.4, "1": 0.6, "2": None, "3+": None},
            reserve_value_advantage=0.2,
            abstained=False,
            abstention_verdict="CONFIDENT_BETTER",
            abstention_reason_zh="ok",
            search_margin=float(means16[best16] - means16[0]),
            cross_world_flip_rate=0.0,
            worlds_validated=16,
            base_greedy_idx=0,
            base_greedy_verb=1,
            teacher_best_verb=5 if best16 != 0 else 1,
            diverges_from_base=(best16 != 0),
            search_gain_vs_base=float(means16[best16] - means16[0]),
            referee_audit=ref_audit,
            root_wire_verb=5 if best16 != 0 else 1,
            action_supervision_mask=(best16 != 0),
            unique_root_plan_mask=(best16 != 0),
            branch_supervision_mask=(best16 != 0),
            response_change_category=cat,
            per_world_q_matrix=tuple(tuple(float(x) for x in row) for row in q16.tolist()),
        )

    # ep_a & ep_b: 前 8 世界噪声大（选错或弃权），全 16 世界稳定选出真优 cand 1（+12pp）！
    q_ab = np.asarray(
        [[0.50, 0.48, 0.51]] * 4 + [[0.50, 0.53, 0.49]] * 4 + [[0.45, 0.66, 0.44]] * 8,
        dtype=np.float32,
    )
    # ep_c: 前 8 与全 16 世界一致选出真优 cand 1（+8pp）
    q_c = np.asarray([[0.45, 0.60, 0.40]] * 16, dtype=np.float32)
    # ep_d: 底座本身最优（cand 0）
    q_d = np.asarray([[0.70, 0.45, 0.40]] * 16, dtype=np.float32)

    decs = [
        _mk_w16_dec("ep_a", q_ab, {0: 0.48, 1: 0.60, 2: 0.44}, "active_counter"),
        _mk_w16_dec("ep_b", q_ab, {0: 0.48, 1: 0.60, 2: 0.44}, "restraint_pass"),
        _mk_w16_dec("ep_c", q_c, {0: 0.50, 1: 0.58, 2: 0.45}, "counter_target_or_timing"),
        _mk_w16_dec("ep_d", q_d, {0: 0.70, 1: 0.45, 2: 0.40}, "unchanged"),
    ]
    abl = cot_teacher.ablate_first_k_worlds_vs_full(decs, k=8)
    assert abl["eligible_frames"] == 4
    assert abl["eligible_episodes"] == 4
    assert abl["zero_referee_feedback_verified"] is True
    assert abl["first_k"]["unscored_alternate_picks"] == 0
    assert abl["full"]["unscored_alternate_picks"] == 0
    assert (
        abl["full"]["full_frame_fallback_referee_net_gain_pp"]
        > abl["first_k"]["full_frame_fallback_referee_net_gain_pp"]
    )
    assert abl["paired_full_minus_first_k"]["delta_net_gain_pp"] > 0.0
    assert len(abl["paired_full_minus_first_k"]["episode_cluster_ci95_pp"]) == 2

    rep = cot_teacher.build_teacher_audit_report(decs)
    tax = rep["response_change_taxonomy"]["all_diverged"]
    assert tax["active_counter"]["count"] == 1
    assert tax["restraint_pass"]["count"] == 1
    assert tax["counter_target_or_timing"]["count"] == 1
    assert tax["resource_or_other"]["count"] == 0


def test_gate_bootstrap_ci95_alpha_strictly_decoupled_from_wilcoxon_alpha():
    """⑬ 紧急口径回归：Bootstrap 95% CI 严格锁定 `ci_alpha=0.05`，绝不随 `require_wilcoxon_alpha` 漂移为 90% CI"""
    from tcg_ai.games.riftbound.evaluation.error_miner import paired_cluster_bootstrap_ci

    # 构造 16 世界边界配对样例（均值 +2.25 pp）：
    # 双侧 90% CI 下界严格 > 0，而真双侧 95% CI（alpha=0.05）下界严格 < 0！
    diffs = np.asarray([0.05] * 12 + [-0.06] * 4, dtype=np.float64)
    seed = 20261225
    ci90_lo, _ci90_hi = paired_cluster_bootstrap_ci(diffs, n_samples=400, alpha=0.10, seed=seed)
    ci95_lo, ci95_hi = paired_cluster_bootstrap_ci(diffs, n_samples=400, alpha=0.05, seed=seed)
    assert ci90_lo > 0.0
    assert ci95_lo < 0.0

    q16 = np.stack([np.full(16, 0.50, dtype=np.float64), 0.50 + diffs], axis=1)
    means = q16.mean(axis=0)
    soft_gain = float(means[1] - means[0])

    cfg_10 = cot_teacher.SearchTeacherConfig(
        min_search_margin=0.02,
        require_lcb_positive=True,
        ci_alpha=0.05,
        require_wilcoxon_alpha=0.10,
        seed=seed,
    )
    cfg_20 = replace(cfg_10, require_wilcoxon_alpha=0.20)
    cfg_none = replace(cfg_10, require_wilcoxon_alpha=None)

    det_10 = cot_teacher.evaluate_search_gate_detailed(
        q16,
        means,
        best_local_idx=1,
        worlds_validated=16,
        timed_out=False,
        cfg=cfg_10,
        base_local_idx=0,
        soft_dist_search_gain_vs_base=soft_gain,
    )
    det_20 = cot_teacher.evaluate_search_gate_detailed(
        q16,
        means,
        best_local_idx=1,
        worlds_validated=16,
        timed_out=False,
        cfg=cfg_20,
        base_local_idx=0,
        soft_dist_search_gain_vs_base=soft_gain,
    )
    det_none = cot_teacher.evaluate_search_gate_detailed(
        q16,
        means,
        best_local_idx=1,
        worlds_validated=16,
        timed_out=False,
        cfg=cfg_none,
        base_local_idx=0,
        soft_dist_search_gain_vs_base=soft_gain,
    )

    # ① 无论 require_wilcoxon_alpha 为 0.10 / 0.20 / None，ci95 逐位完全一致且严格等于 alpha=0.05！
    assert det_10.ci95_low == det_20.ci95_low == det_none.ci95_low == round(float(ci95_lo), 6)
    assert det_10.ci95_high == det_20.ci95_high == det_none.ci95_high == round(float(ci95_hi), 6)
    # ② 真 95% CI 下界 <= 0，必须触发 reject_lcb_le_zero 且阻断动作监督！
    assert det_10.ci95_low <= 0.0
    assert det_10.rejection_flags["reject_lcb_le_zero"] is True
    assert det_10.action_supervision_mask is False
    assert det_20.rejection_flags["reject_lcb_le_zero"] is True
    assert det_20.action_supervision_mask is False


def test_opp_read_privileged_labels_and_unprivileged_mask_real_engine(ext, tmp_path: Path):
    """⑭ 真实 V136 引擎自博弈：影子特权池填满前 6 维即时读牌非零正例 + 无特权源自动屏蔽 `mask[:6]=0`"""
    model = _make_tiny_v4_for_real_pool(ext)
    cfg = cot_teacher.SearchTeacherConfig(
        num_worlds=2,
        rollout_steps=2,
        closed_decklist=True,
        seed=20261225,
    )
    decs = cot_teacher.generate_search_teacher_from_selfplay(
        model,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        num_games=4,
        max_frames_per_game=3,
        max_steps_per_game=60,
        cfg=cfg,
        device=torch.device("cpu"),
    )
    assert len(decs) >= 4
    for d in decs:
        assert d.has_privileged_opp_obs is True
        assert d.opp_read_mask == (1.0,) * 10
        assert d.frame.opp_hand_cards is not None

    out_pt = tmp_path / "opp_read_priv.pt"
    out_json = tmp_path / "opp_read_priv.json"
    summary = cot_teacher.build_search_teacher_cot_dataset(decs, out_pt, audit_json_path=out_json, gate_cfg=cfg)
    ora = summary["opp_read_label_audit"]
    assert ora["privileged_obs_frames"] == len(decs)
    assert ora["unprivileged_masked_frames"] == 0
    assert ora["any_instant_positive"] is True

    from tcg_ai.games.riftbound.evaluation.cot_dataset import load_cot_dataset_snapshot

    raw = torch.load(str(out_pt), map_location="cpu", weights_only=True)
    for ext_d in raw["v86_teacher_extras"]["train"]:
        m = ext_d["opp_read_mask"]
        assert m.shape[-1] == 10
        assert bool((m[:, :6] == 1.0).all())
    tr_b, val_b, _ = load_cot_dataset_snapshot(out_pt, device="cpu")
    all_b = list(tr_b) + list(val_b)
    assert all_b
    any_instant_pos_in_batch = False
    for b_obj in all_b:
        assert b_obj.opp_read_mask is not None
        assert b_obj.opp_read_mask.shape[-1] == 10
        assert bool((b_obj.opp_read_mask[:, :6] == 1.0).all())
        if b_obj.opp_threat_targets is not None and bool((b_obj.opp_threat_targets[:, :6] > 0.5).any()):
            any_instant_pos_in_batch = True
    assert any_instant_pos_in_batch is True

    # 无特权观测源（priv_label_pool=None 且 pool enable_privileged=False）：强制置 mask[:6] == 0.0，绝不当假负例！
    unpriv_pool = ext.Feat4EnvPool(
        str(DEFAULT_PACK),
        str(DEFAULT_DECKS),
        1,
        known_to_viewer=False,
        enable_privileged=False,
        enable_transition=True,
        payment_version=2,
        suppress_basic_runes=True,
        fold_equivalent_runes=True,
    )
    unpriv_pool.reset_slots([(0, 0, 1, 20261225)])
    dec_unpriv = None
    for _ in range(40):
        b = unpriv_pool.observe_and_legal_batch([0], limit=4096)
        if len(b.get("forced_slots", ())) > 0:
            unpriv_pool.step([(0, b["forced_paths"][0])])
            continue
        obs_now = unpriv_pool.observe_for_slots([0])
        if (
            int(obs_now["global"][0, cot_teacher._G_TURN]) >= 1
            and bool(b["exhaustive"][0])
            and int(b["frame_offsets"][1]) - int(b["frame_offsets"][0]) >= 2
        ):
            dec_unpriv = cot_teacher.extract_search_teacher_for_slot(
                unpriv_pool,
                ext,
                model,
                src_slot=0,
                episode_id="unpriv_ep",
                series_id="unpriv_ser",
                seed=20261225,
                cfg=cfg,
                device=torch.device("cpu"),
                priv_label_pool=None,
            )
            if dec_unpriv is not None:
                break
        [(_, tw)] = unpriv_pool.tactical_actions_for_slots([0], temperature=0.0, epsilon=0.0)
        unpriv_pool.step([(0, tw)])

    assert dec_unpriv is not None
    assert dec_unpriv.has_privileged_opp_obs is False
    assert dec_unpriv.opp_read_mask == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
    rep_unpriv = cot_teacher.build_teacher_audit_report([dec_unpriv])
    assert rep_unpriv["opp_read_label_audit"]["unprivileged_masked_frames"] == 1
    assert rep_unpriv["opp_read_label_audit"]["per_dim"]["OPP_PLAYABLE_REACTION_NOW"]["valid_frames"] == 0
    unpriv_pt = tmp_path / "opp_read_unpriv.pt"
    cot_teacher.build_search_teacher_cot_dataset([dec_unpriv], unpriv_pt, gate_cfg=cfg)
    u_tr, _, _ = load_cot_dataset_snapshot(unpriv_pt, device="cpu")
    assert len(u_tr) == 1 and u_tr[0].opp_read_mask is not None
    assert bool((u_tr[0].opp_read_mask[:, :6] == 0.0).all())
    assert bool((u_tr[0].opp_read_mask[:, 6:] == 1.0).all())


def test_both_branches_valid_exact_counts_audit(packed_world):
    """⑮ 精确区分 `branch_supervision_mask`（单侧也算）与真实双侧有效帧（含积极反制/克制让过细分）"""
    from tcg_ai.common.models.cot_v8 import PlanVerb
    from tcg_ai.games.riftbound.evaluation.cot_dataset import CoTEpisodeFrame

    obs = packed_world()
    sym_2 = np.asarray([[0, 1, 0, 0], [0, 0, 0, 0], [0, 5, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
    base_frame = CoTEpisodeFrame(
        obs=obs,
        sequences={"symbols": sym_2, "offsets": np.array([0, 2, 4], dtype=np.uint64)},
        masks={"symbols": sym_2, "offsets": np.array([0, 1, 2, 3, 4], dtype=np.uint64)},
        actor=0,
        turn=4,
        chosen_cand_idx=1,
    )

    def _mk(ep: str, v_mask: tuple[float, float], cat: str, *, act_sup: bool, br_sup: bool, div: bool) -> Any:
        return cot_teacher.SearchTeacherDecision(
            frame=base_frame,
            episode_id=ep,
            series_id=ep,
            specialty_bucket="chain_counter_war",
            fork_backend="restricted_forks",
            cand_indices=(0, 1),
            cand_summaries=(
                cot_teacher.CandidateBranchSummary(0, 0.4, 0.5, 0.4, 0.4, v_mask[0], v_mask[1], 4, 4),
                cot_teacher.CandidateBranchSummary(1, 0.6, 0.5, 0.6, 0.6, v_mask[0], v_mask[1], 4, 4),
            ),
            fusion_audit=cot_teacher.StrategyFusionAudit(0.6, 0.6, 0.0, 1, True),
            v_pass_target=0.6,
            v_disrupt_target=0.6,
            v_branch_mask=v_mask,
            plan_verbs=(int(PlanVerb.PLAY), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN), int(PlanVerb.END_PLAN)),
            plan_ptrs=(-1, -1, -1, -1),
            plan_step_mask=(1.0, 0.0, 0.0, 0.0),
            plan_ptr_mask=(0.0, 0.0, 0.0, 0.0),
            reserve_target=1,
            reserve_bucket_values={"0": 0.4, "1": 0.6, "2": None, "3+": None},
            reserve_value_advantage=0.2,
            abstained=(not act_sup),
            abstention_verdict="CONFIDENT_BETTER" if act_sup else "ABSTAIN_CLOSE_MARGIN",
            abstention_reason_zh="test",
            search_margin=0.2,
            cross_world_flip_rate=0.0,
            worlds_validated=8,
            base_greedy_idx=0,
            base_greedy_verb=1,
            teacher_best_verb=5,
            diverges_from_base=div,
            root_wire_verb=5,
            action_supervision_mask=act_sup,
            unique_root_plan_mask=br_sup,
            branch_supervision_mask=br_sup,
            response_change_category=cat,
        )

    decs = [
        _mk("ep1", (1.0, 1.0), "active_counter", act_sup=True, br_sup=True, div=True),
        _mk("ep2", (1.0, 0.0), "active_counter", act_sup=True, br_sup=True, div=True),  # 仅单侧有效！
        _mk("ep3", (1.0, 1.0), "restraint_pass", act_sup=True, br_sup=True, div=True),
        _mk("ep4", (1.0, 1.0), "active_counter", act_sup=False, br_sup=False, div=True),  # 弃权！
    ]
    rep = cot_teacher.build_teacher_audit_report(decs)
    sma = rep["supervision_masks_audit"]
    assert sma["branch_supervision_mask_frames"] == 3
    assert sma["both_branches_valid_frames"] == 3
    assert sma["both_branches_valid_supervised_frames"] == 2
    assert sma["diverged_both_branches_valid_frames"] == 2
    assert sma["active_counter_both_branches_valid_frames"] == 1
    assert sma["restraint_pass_both_branches_valid_frames"] == 1


def test_stream_c_passive_response_real_engine_and_offline_gate_coverage_sweep(ext):
    """⑯ 真实引擎跑通对称 Stream C（零挑样）与离线门控覆盖率扫档 `sweep_gate_coverage_offline`"""
    model = _make_tiny_v4_for_real_pool(ext)
    decs, meta = cot_teacher.generate_stream_c_passive_response_search_teacher(
        model,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        target_frames=3,
        max_games=16,
        max_frames_per_game=2,
        max_steps_per_game=100,
        cfg=cot_teacher.SearchTeacherConfig(num_worlds=4, rollout_steps=2, closed_decklist=True, seed=20261225),
        device=torch.device("cpu"),
    )
    assert meta["stream_mode"] == "stream_c_passive"
    assert meta["zero_post_search_cherry_picking"] is True
    assert len(decs) >= 1
    for d in decs:
        assert d.base_greedy_verb in (1, 4)
        assert d.has_privileged_opp_obs is True
    assert meta["active_counter_corrections"] + meta["protective_pass_confirmations"] + meta[
        "other_diverged_supervised"
    ] + meta["abstained_frames"] == len(decs)

    # 离线门控覆盖率扫档（[0.10, 0.20, 0.30, 0.50, 0.80, 1.00]）：
    # Top-3 集中全部 3 笔高收益纠错（+12 / +8 / +3 pp），低分帧充斥有害改招，验证数据驱动选出最佳覆盖率 0.30！
    scored_rows = [
        {"episode_id": "e0", "score": 0.95, "changed": True, "referee_delta_pp": 12.0},
        {"episode_id": "e1", "score": 0.90, "changed": True, "referee_delta_pp": 8.0},
        {"episode_id": "e2", "score": 0.85, "changed": True, "referee_delta_pp": 3.0},
        {"episode_id": "e3", "score": 0.60, "changed": False, "referee_delta_pp": 0.0},
        {"episode_id": "e4", "score": 0.50, "changed": True, "referee_delta_pp": -1.0},
        {"episode_id": "e5", "score": 0.40, "changed": True, "referee_delta_pp": -4.0},
        {"episode_id": "e6", "score": 0.30, "changed": True, "referee_delta_pp": -3.0},
        {"episode_id": "e7", "score": 0.20, "changed": False, "referee_delta_pp": 0.0},
        {"episode_id": "e8", "score": 0.10, "changed": False, "referee_delta_pp": 0.0},
        {"episode_id": "e9", "score": 0.05, "changed": True, "referee_delta_pp": -2.0},
    ]
    sweep = cot_teacher.sweep_gate_coverage_offline(scored_rows, high_gain_threshold_pp=2.0)
    assert sweep["num_frames"] == 10
    assert sweep["total_high_gain_frames"] == 3
    assert sweep["total_harmful_frames"] == 4
    assert [r["target_coverage"] for r in sweep["sweep_rows"]] == [0.1, 0.2, 0.3, 0.5, 0.8, 1.0]
    by_cov = {r["target_coverage"]: r for r in sweep["sweep_rows"]}

    assert by_cov[0.2]["high_gain_correction_recall"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert by_cov[0.2]["harmful_change_count"] == 0
    assert by_cov[0.2]["referee_net_gain_pp_all_frames"] == pytest.approx(2.0, abs=1e-3)

    assert by_cov[0.3]["high_gain_correction_recall"] == pytest.approx(1.0)
    assert by_cov[0.3]["harmful_change_count"] == 0
    assert by_cov[0.3]["referee_net_gain_pp_all_frames"] == pytest.approx(2.3, abs=1e-3)
    assert by_cov[0.3]["theoretical_compute_fraction"] == pytest.approx(0.3)
    assert sweep["best_net_gain_coverage"] == pytest.approx(0.3)

    assert by_cov[1.0]["harmful_change_count"] == 4
    assert by_cov[1.0]["referee_net_gain_pp_all_frames"] == pytest.approx(1.3, abs=1e-3)

    # 同时验证直接传入 SearchTeacherDecision 序列也可正常扫档。
    dec_sweep = cot_teacher.sweep_gate_coverage_offline(decs)
    assert dec_sweep["num_frames"] == len(decs)
    assert len(dec_sweep["sweep_rows"]) == 6
