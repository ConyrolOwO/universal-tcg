"""E5.1 扩展响应克制与链交互评测集构建器（build_e5_response_suite.py）的纯 CPU 回归测试"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import tcg_ai.games.riftbound.evaluation.build_e5_response_suite as e51
from tcg_ai.common.feat4 import V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.training.learner.chain_supervision import save_obs_npz

_CARDS = [f"card-{i}" for i in range(16)]
_TINY_T28 = replace(
    V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
    transition_dim=28,
)


def _write_pair(
    path: Path,
    *,
    preferred_verb: int,
    disfavored_verb: int,
    t28_pref: float | None = 1.5,
    t28_disf: float | None = -1.5,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = [0, 0, 0, 0]
    p_sym = [0, preferred_verb, 0, 0]
    d_sym = [0, disfavored_verb, 0, 0]
    arrays: dict[str, Any] = {
        "preferred_path": np.asarray([p_sym, stop], dtype=np.uint64),
        "preferred_mask_syms": np.asarray([p_sym, d_sym, stop], dtype=np.uint64),
        "preferred_mask_lens": np.asarray([2, 1], dtype=np.int64),
        "disfavored_path": np.asarray([d_sym, stop], dtype=np.uint64),
        "disfavored_mask_syms": np.asarray([p_sym, d_sym, stop], dtype=np.uint64),
        "disfavored_mask_lens": np.asarray([2, 1], dtype=np.int64),
    }
    if t28_pref is not None and t28_disf is not None:
        tf = np.zeros((2, 28), dtype=np.float32)
        tf[0, 0] = float(t28_pref)
        tf[1, 0] = float(t28_disf)
        arrays["transition_feat"] = tf
        arrays["trans_valid"] = np.asarray([True], dtype=bool)
    np.savez_compressed(path, **arrays)


def _write_all_legal_three_way(path: Path, *, pass_t28: float = 2.0, react_t28: float = -2.0) -> None:
    """写出含 3 个合法动作（Pass / Play / RevealOrFlip）的完整响应窗 `.npz`"""
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = [0, 0, 0, 0]
    s_pass = [0, 1, 0, 0]
    s_play = [0, 5, 0, 0]
    s_flip = [0, 9, 0, 0]
    seq_syms = np.asarray([s_pass, stop, s_play, stop, s_flip, stop], dtype=np.uint64)
    seq_offs = np.asarray([0, 2, 4, 6], dtype=np.uint64)
    mask_syms = np.asarray(
        [s_pass, s_play, s_flip, stop, s_pass, s_play, s_flip, stop, s_pass, s_play, s_flip, stop],
        dtype=np.uint64,
    )
    mask_offs = np.asarray([0, 3, 4, 7, 8, 11, 12], dtype=np.uint64)
    tf = np.zeros((3, 28), dtype=np.float32)
    tf[0, 0] = float(pass_t28)
    tf[1, 0] = float(react_t28)
    tf[2, 0] = float(react_t28 - 0.5)
    np.savez_compressed(
        path,
        seq_offsets=seq_offs,
        seq_symbols=seq_syms,
        mask_offsets=mask_offs,
        mask_symbols=mask_syms,
        pass_index=np.asarray([0], dtype=np.int64),
        disfavored_index=np.asarray([1], dtype=np.int64),
        action_descs=np.asarray(["Pass", "Play gust(#22)", "RevealOrFlip hidden-blade(#30)"], dtype=str),
        transition_feat=tf,
        trans_valid=np.asarray([True], dtype=bool),
    )


def _build_synthetic_backfilled_e5(root: Path, obs_win: dict[str, Any], obs_lose: dict[str, Any]) -> None:
    frames = root / "holdout_frames"
    save_obs_npz(frames / "ben_w.npz", obs_win)
    save_obs_npz(frames / "ben_l.npz", obs_lose)
    save_obs_npz(frames / "resp_p.npz", obs_win)
    save_obs_npz(frames / "resp_n.npz", obs_win)
    save_obs_npz(frames / "tgt_0.npz", obs_win)
    save_obs_npz(frames / "tgt_2.npz", obs_win)

    _write_pair(frames / "resp_p_pair.npz", preferred_verb=5, disfavored_verb=1)
    _write_pair(frames / "resp_n_pair.npz", preferred_verb=1, disfavored_verb=5)
    _write_pair(frames / "tgt_0_pair.npz", preferred_verb=5, disfavored_verb=10)
    # 模拟 tgt_002 规则漂移未补录 trans28。
    _write_pair(frames / "tgt_2_pair.npz", preferred_verb=5, disfavored_verb=10, t28_pref=None, t28_disf=None)

    spec = {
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
                    "top_own": True,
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
            },
            {
                "pair_id": "tgt_002",
                "seed": 510006,
                "decks": ["d0", "d1"],
                "contrast_tag": "sibling",
                "obs_file": "holdout_frames/tgt_2.npz",
                "pair_file": "holdout_frames/tgt_2_pair.npz",
                "preferred_name": "a",
                "disfavored_name": "b",
            },
        ],
    }
    (root / "holdout_flips.json").write_text(json.dumps(spec), encoding="utf-8")
    (root / "trans28_backfill_manifest.json").write_text(
        json.dumps(
            {
                "schema": "tcg-e5-trans28-audit/1",
                "recovered_frame_count": 3,
                "unreplayable_frame_count": 1,
                "unreplayable_frames": [
                    {
                        "pair_id": "tgt_002",
                        "seed": 510006,
                        "diverge_step": 54,
                        "error_detail": "recorded history[54] rejected by current engine",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _sample_human_mining_rows() -> list[dict[str, Any]]:
    """构造严格贴合 `#96` 真实导出格式的混合人类挖掘记录（含主阶段错题、弃权、重复与响应克制硬案）"""
    return [
        # 1. 主阶段错题（来自 mined_human_blunders.jsonl，应计入审计跳过而不混入响应克制）
        {
            "schema_version": "riftbound-endgame-bank/v1",
            "record_id": "eb_M03132_G01_t10_s171",
            "pack_sha256": "p0",
            "deck0": "ab_d0",
            "deck1": "ab_d1",
            "seed": 20277369,
            "turn": 10,
            "step": 171,
            "actor": 0,
            "phase_tag": "main",
            "action_prefix": [],
            "mistake_category": "CROSS_TURN_RESOURCE_ERROR",
            "severity": "blunder",
            "played_action_path": [[0, 10, 0, 0], [0, 0, 0, 0]],
            "best_action_path": [[0, 5, 0, 0], [0, 0, 0, 0]],
            "played_action_desc": "Move back-alley-bar(#35)",
            "best_action_desc": "Play realm-of-death(#41)",
            "wp_played": 0.583333,
            "wp_best": 0.958333,
            "wp_gap": 0.375,
            "abstained": False,
            "abstention_verdict": "CONFIDENT_BETTER",
            "difficulty_bucket": "easy",
            "game_id": "M03132_G01",
            "series_id": "M03132",
            "split": "holdout",
            "public_board_fingerprint": "fp_main_m03132",
            "source": "human_arenabar",
            "pool_weight": 1.0,
            "is_human_innovation": False,
            "extra": {"decision_outcome": "blunder", "raw_phase_tag": "main"},
        },
        # 2. 弃权记录（应被跳过）
        {
            "schema_version": "riftbound-endgame-bank/v1",
            "record_id": "eb_abstain_01",
            "pack_sha256": "p0",
            "deck0": "ab_d0",
            "deck1": "ab_d1",
            "seed": 1,
            "turn": 4,
            "step": 22,
            "actor": 0,
            "phase_tag": "chain",
            "action_prefix": [],
            "mistake_category": None,
            "severity": "none",
            "played_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
            "best_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
            "wp_played": 0.5,
            "wp_best": 0.52,
            "wp_gap": 0.02,
            "abstained": True,
            "abstention_verdict": "ABSTAIN_CLOSE_MARGIN",
            "difficulty_bucket": "hard",
            "game_id": "M00001_G01",
            "series_id": "M00001",
            "split": "train",
            "public_board_fingerprint": "fp_abstain_01",
            "source": "human_arenabar",
            "pool_weight": 0.0,
            "is_human_innovation": False,
            "extra": {"decision_outcome": "abstained"},
        },
        # 3. 3x 人类创新盲区（chain 窗 Pass 完胜 RevealOrFlip +25 pp）
        {
            "schema_version": "riftbound-endgame-bank/v1",
            "record_id": "eb_M01980_G01_t6_s80",
            "pack_sha256": "p0",
            "deck0": "ab_grand-duelist",
            "deck1": "ab_relentless-storm",
            "seed": 20270306,
            "turn": 6,
            "step": 80,
            "actor": 0,
            "phase_tag": "chain",
            "action_prefix": [],
            "mistake_category": None,
            "severity": "none",
            "played_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
            "best_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
            "played_action_desc": "Pass",
            "best_action_desc": "Pass",
            "wp_played": 0.75,
            "wp_best": 1.0,
            "wp_gap": 0.25,
            "ci95_low": 0.083333,
            "ci95_high": 0.458333,
            "abstained": False,
            "abstention_verdict": "CONFIDENT_BETTER",
            "difficulty_bucket": "hard",
            "game_id": "M01980_G01",
            "series_id": "M01980",
            "split": "train",
            "public_board_fingerprint": "fp_m01980_s80",
            "source": "human_arenabar",
            "pool_weight": 3.0,
            "is_human_innovation": True,
            "extra": {
                "decision_outcome": "confirmed_good_play",
                "raw_phase_tag": "chain",
                "human_prior_prob": 0.0406,
                "ai_rejected_action_desc": "RevealOrFlip hidden-blade(#30) sunken-temple(#28)",
            },
        },
        # 4. 同指纹重复记录（低信息量版本，去重时应保留上面的 3x 创新版本）
        {
            "schema_version": "riftbound-endgame-bank/v1",
            "record_id": "eb_M01980_G01_t6_s80_dup",
            "pack_sha256": "p0",
            "deck0": "ab_grand-duelist",
            "deck1": "ab_relentless-storm",
            "seed": 20270306,
            "turn": 6,
            "step": 80,
            "actor": 0,
            "phase_tag": "chain",
            "action_prefix": [],
            "mistake_category": None,
            "severity": "none",
            "played_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
            "best_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
            "played_action_desc": "Pass",
            "best_action_desc": "Pass",
            "wp_played": 0.75,
            "wp_best": 1.0,
            "wp_gap": 0.25,
            "abstained": False,
            "abstention_verdict": "CONFIDENT_BETTER",
            "difficulty_bucket": "hard",
            "game_id": "M01980_G01",
            "series_id": "M01980",
            "split": "train",
            "public_board_fingerprint": "fp_m01980_s80",
            "source": "human_arenabar",
            "pool_weight": 1.0,
            "is_human_innovation": False,
            "extra": {"decision_outcome": "confirmed_good_play", "raw_phase_tag": "chain"},
        },
        # 5. battle 窗确认好棋（3x 创新盲区）
        {
            "schema_version": "riftbound-endgame-bank/v1",
            "record_id": "eb_M03718_G01_t3_s31",
            "pack_sha256": "p0",
            "deck0": "ab_fire",
            "deck1": "ab_scorn",
            "seed": 20281405,
            "turn": 3,
            "step": 31,
            "actor": 1,
            "phase_tag": "battle",
            "action_prefix": [],
            "mistake_category": None,
            "severity": "none",
            "played_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
            "best_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
            "played_action_desc": "Pass",
            "best_action_desc": "Pass",
            "wp_played": 0.5,
            "wp_best": 0.75,
            "wp_gap": 0.25,
            "abstained": False,
            "abstention_verdict": "CONFIDENT_BETTER",
            "difficulty_bucket": "hard",
            "game_id": "M03718_G01",
            "series_id": "M03718",
            "split": "train",
            "public_board_fingerprint": "fp_m03718_s31",
            "source": "human_arenabar",
            "pool_weight": 3.0,
            "is_human_innovation": True,
            "extra": {
                "decision_outcome": "confirmed_good_play",
                "raw_phase_tag": "battle",
                "human_prior_prob": 0.0042,
                "ai_rejected_action_desc": "Play gust(#22)",
            },
        },
        # 6. 响应窗盲目交牌错题（含 Turn-0 可重放 action_prefix 与显式 disfavored_action_path）
        {
            "schema_version": "riftbound-endgame-bank/v1",
            "record_id": "eb_M90001_G01_t5_s42",
            "pack_sha256": "p0",
            "deck0": "d0",
            "deck1": "d1",
            "seed": 99001,
            "turn": 5,
            "step": 42,
            "actor": 1,
            "phase_tag": "battle",
            "action_prefix": [[[0, 1, 0, 0], [0, 0, 0, 0]]],
            "mistake_category": "MANA_OR_COUNTER_MISPLAY",
            "severity": "blunder",
            "played_action_path": [[0, 5, 0, 0], [0, 0, 0, 0]],
            "best_action_path": [[0, 1, 0, 0], [0, 0, 0, 0]],
            "played_action_desc": "Play defy(#12)",
            "best_action_desc": "Pass",
            "wp_played": 0.50,
            "wp_best": 0.78,
            "wp_gap": 0.28,
            "abstained": False,
            "abstention_verdict": "CONFIDENT_BETTER",
            "difficulty_bucket": "hard",
            "game_id": "M90001_G01",
            "series_id": "M90001",
            "split": "holdout",
            "public_board_fingerprint": "fp_m90001_s42",
            "source": "human_arenabar",
            "pool_weight": 1.0,
            "is_human_innovation": False,
            "extra": {"decision_outcome": "blunder", "raw_phase_tag": "battle"},
        },
    ]


def test_extract_human_restraint_cases_merges_blunders_and_all_evaluated_schema():
    """核验精准抽取两类响应克制硬案、保留 Turn-0 action_prefix 并完整核算所有过滤与去重记录"""
    cases, audit = e51.extract_human_restraint_cases(_sample_human_mining_rows(), min_wp_gap=0.15)
    assert audit["total_records_scanned"] == 6
    assert audit["accepted_restraint_cases"] == 3
    assert audit["accepted_from_human_innovation"] == 2
    assert audit["accepted_from_blunder_pass"] == 1
    assert audit["skipped_abstained"] == 1
    assert audit["skipped_non_response_phase"] == 1
    assert audit["main_phase_blunders_seen"] == 1
    assert audit["deduped_duplicates"] == 1
    assert audit["phase_breakdown"] == {"battle": 2, "chain": 1}

    by_game = {c["game_id"]: c for c in cases}
    assert by_game["M01980_G01"]["pool_weight"] == 3.0
    assert by_game["M01980_G01"]["is_human_innovation"] is True
    assert by_game["M90001_G01"]["action_prefix"] == [[[0, 1, 0, 0], [0, 0, 0, 0]]]
    assert by_game["M90001_G01"]["disfavored_action_desc"] == "Play defy(#12)"
    assert by_game["M90001_G01"]["wp_gap"] == pytest.approx(0.28)


def test_build_e5_1_suite_read_only_protection_and_four_axis_evaluation(packed_world, tmp_path: Path):
    """核验原盘只读硬保护、E5.1 清单聚合、全窗/成对四维独立评测与 Obsidian Markdown 多模型对比表"""
    obs_win = packed_world()
    obs_lose = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs_win.items()}
    obs_win["global"][0, 0] = 1.0
    obs_lose["global"][0, 0] = -1.0

    e5_src = tmp_path / "e5_src"
    suite_out = tmp_path / "e5_1_out"
    human_pre = tmp_path / "human_pre"
    _build_synthetic_backfilled_e5(e5_src, obs_win, obs_lose)

    # 记录原 E5 全部文件 SHA-256，断言构建后逐字节未改。
    src_hashes_before = {
        p.relative_to(e5_src).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(e5_src.rglob("*"))
        if p.is_file()
    }

    # 同一目录必须被硬拒绝。
    with pytest.raises(ValueError, match="distinct from e5_dir"):
        e51.build_e5_1_response_suite(e5_src, [], e5_src)

    human_jsonl = tmp_path / "mined_human_mixed.jsonl"
    human_jsonl.write_text("\n".join(json.dumps(r) for r in _sample_human_mining_rows()) + "\n", encoding="utf-8")

    # 预物化其中 2 例（M01980 用 exact_pair，M03718 用 3 动作全窗 all_legal_file），故意留 M90001 为未物化以验透明计数。
    save_obs_npz(human_pre / "hrest_M01980_G01_t6_s80.npz", obs_win)
    _write_pair(human_pre / "hrest_M01980_G01_t6_s80_pair.npz", preferred_verb=1, disfavored_verb=9)
    save_obs_npz(human_pre / "hrest_M03718_G01_t3_s31.npz", obs_win)
    _write_pair(human_pre / "hrest_M03718_G01_t3_s31_pair.npz", preferred_verb=1, disfavored_verb=5)
    _write_all_legal_three_way(human_pre / "hrest_M03718_G01_t3_s31_all.npz", pass_t28=2.2, react_t28=-2.2)

    manifest = e51.build_e5_1_response_suite(
        e5_src,
        [human_jsonl],
        suite_out,
        pre_materialized_human_dir=human_pre,
    )
    src_hashes_after = {
        p.relative_to(e5_src).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(e5_src.rglob("*"))
        if p.is_file()
    }
    assert src_hashes_before == src_hashes_after
    assert manifest["schema"] == e51.E5_1_RESPONSE_SUITE_SCHEMA
    assert manifest["backfill_manifest_summary"]["unreplayable_pair_ids"] == ["tgt_002"]
    assert manifest["suite_counts"]["response_restraint_pass_total"] == 4  # 1 E5 neg + 3 human
    assert manifest["suite_counts"]["response_restraint_human_materialized"] == 2
    assert manifest["suite_counts"]["response_restraint_human_with_trans28"] == 2
    assert (suite_out / "holdout_flips.json").is_file()
    assert (suite_out / "e5_1_manifest.json").is_file()

    table = load_aligned_card_features(_CARDS, fallback_emb_dim=16)
    torch.manual_seed(17)
    base_model = V4Model(_TINY_T28, table).eval()
    good_model = V4Model(_TINY_T28, table).eval()
    good_model.load_state_dict(base_model.state_dict())
    with torch.no_grad():
        # 配置确定性单调重排通道：base 反向加权 (-0.5)，good 正向加权 (+0.5)，制造清晰可测区分度。
        for mdl, sign in ((base_model, -0.5), (good_model, 0.5)):
            rr = mdl.decoder.reranker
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

    ev_base = e51.evaluate_e5_1_suite(base_model, suite_out, torch.device("cpu"), label="baseline")
    ev_good = e51.evaluate_e5_1_suite(good_model, suite_out, torch.device("cpu"), label="candidate")

    for k in e51.FOUR_AXIS_SCORE_KEYS:
        assert k in ev_good["summary"]

    # good_model 在全部带真实 trans28 的响应克制与正例上应全面击败反向权重的 baseline。
    assert ev_good["summary"]["chain_positive_react_acc"] == 1.0
    assert ev_good["summary"]["response_restraint_pass_acc"] == 1.0
    assert ev_base["summary"]["response_restraint_pass_acc"] < ev_good["summary"]["response_restraint_pass_acc"]
    rest_sub = ev_good["summary"]["four_axis_scores"]["response_restraint_pass"]
    assert rest_sub["total"] == 3  # 1 E5 neg + 2 materialized human
    assert rest_sub["unmaterialized_count"] == 1
    assert rest_sub["human_restraint_pass"]["hits"] == 2
    assert rest_sub["human_restraint_pass"]["human_innovation_3x"]["hits"] == 2
    # tgt_002 缺失 trans28 → 1 帧零填充，其余 5 个动作帧（tgt_000, resp_p, resp_n, M01980, M03718）实测。
    assert ev_good["summary"]["transition_evaluated_frames"] == 5
    assert ev_good["summary"]["transition_zeroed_frames"] == 1

    md = e51.render_e5_1_markdown(manifest, [ev_base, ev_good])
    assert "beneficiary_vpub_acc" in md
    assert "target_choice_acc" in md
    assert "chain_positive_react_acc" in md
    assert "response_restraint_pass_acc" in md
    assert "M01980_G01" in md
    assert "M03718_G01" in md
    assert "3.0× (创新)" in md
    assert "未物化" in md


def test_materialize_human_restraint_frames_turn0_prefix_and_arenabar_replay(packed_world, tmp_path: Path):
    """核验纯 CPU 物化器同时支持 Turn-0 action_prefix 与 ArenaBar load_human_replay_game 重放及指纹校验"""
    obs = packed_world()
    fake_replay = tmp_path / "M01980_G01.kernel_replay.json"
    fake_replay.write_text("{}", encoding="utf-8")

    stop = [0, 0, 0, 0]
    s_pass = [0, 1, 0, 0]
    s_flip = [0, 9, 0, 0]
    tf = np.zeros((2, 28), dtype=np.float32)
    tf[0, 0] = 1.2
    tf[1, 0] = -1.2

    class _FakePool:
        card_ids = _CARDS
        deck_ids = ["d0", "d1"]

        def __init__(self) -> None:
            self.mode = ""

        def reset_slots(self, _specs, first_seat=None):
            del first_seat
            self.mode = "prefix"

        def step(self, _actions):
            return [None]

        def load_human_replay_game(self, _path, seed=0, max_slots=64):
            del seed, max_slots
            self.mode = "arenabar"
            return [{"decision_idx": 80, "slot_id": 2}]

        def endgame_metrics_for_slots(self, slots, **_kw):
            fp = "fp_m90001_s42" if self.mode == "prefix" else "fp_m01980_s80"
            return [{"slot_id": int(slots[0]), "public_board_fingerprint": fp, "turn": 5, "actor": 0}]

        def observe_and_legal_batch(self, _slots, limit=4096):
            del limit
            return {
                "errors": [],
                "forced_slots": np.asarray([], dtype=np.int64),
                "sequences": {
                    "offsets": np.asarray([0, 2, 4], dtype=np.uint64),
                    "symbols": np.asarray([s_pass, stop, s_flip, stop], dtype=np.uint64),
                },
                "masks": {
                    "offsets": np.asarray([0, 2, 3, 5, 6], dtype=np.uint64),
                    "symbols": np.asarray([s_pass, s_flip, stop, s_pass, s_flip, stop], dtype=np.uint64),
                },
                "transition_feat": tf.copy(),
                "trans_valid": np.asarray([True], dtype=bool),
            }

        def observe_for_slots(self, _slots):
            return obs

    class _FakeExt:
        def Feat4EnvPool(self, *_args, **_kwargs):
            return _FakePool()

    cases = [
        {
            "case_id": "hrest_prefix_ok",
            "game_id": "M90001_G01",
            "deck0": "d0",
            "deck1": "d1",
            "seed": 99001,
            "first_seat": 0,
            "action_prefix": [[s_pass, stop]],
            "public_board_fingerprint": "fp_m90001_s42",
            "disfavored_action_path": [s_flip, stop],
            "disfavored_action_desc": "RevealOrFlip",
        },
        {
            "case_id": "hrest_ab_ok",
            "game_id": "M01980_G01",
            "deck0": "ab_0",
            "deck1": "ab_1",
            "seed": 20270306,
            "arenabar_replay_path": str(fake_replay),
            "decision_idx": 80,
            "public_board_fingerprint": "fp_m01980_s80",
            "disfavored_action_path": [],
            "disfavored_action_desc": "",
        },
        {
            "case_id": "hrest_bad_fp",
            "game_id": "M_BAD",
            "deck0": "d0",
            "deck1": "d1",
            "seed": 1,
            "action_prefix": [[s_pass, stop]],
            "public_board_fingerprint": "fp_wrong_mismatch",
            "disfavored_action_path": [],
            "disfavored_action_desc": "",
        },
    ]

    updated, summary = e51.materialize_human_restraint_frames(
        cases,
        tmp_path / "out",
        ext=_FakeExt(),
        pack=tmp_path / "p",
        decks=tmp_path / "d",
    )
    assert summary["materialized_with_trans28"] == 2
    assert summary["failed_or_skipped"] == 1
    by_id = {c["case_id"]: c for c in updated}
    assert by_id["hrest_prefix_ok"]["has_real_trans28"] is True
    assert by_id["hrest_ab_ok"]["has_real_trans28"] is True
    assert (tmp_path / "out" / by_id["hrest_ab_ok"]["pair_file"]).is_file()
    assert (tmp_path / "out" / by_id["hrest_ab_ok"]["all_legal_file"]).is_file()
    assert by_id["hrest_bad_fp"]["materialized_status"] == "fingerprint_mismatch"


def test_cli_smoke_pure_cpu(tmp_path: Path):
    """核验纯 CPU `--smoke` 一键跑通 E5.1 合并、四维独立评测与 Obsidian Markdown 输出"""
    out_json = tmp_path / "smoke.json"
    out_md = tmp_path / "smoke.md"
    rc = e51.main(["--smoke", "--out-json", str(out_json), "--out-md", str(out_md)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema"] == e51.E5_1_RESPONSE_SUITE_SCHEMA
    assert payload["suite_counts"]["response_restraint_human_total"] == 3
    assert payload["human_ingest_audit"]["main_phase_blunders_seen"] == 1
    for key in e51.FOUR_AXIS_SCORE_KEYS:
        assert key in payload["candidate_summary"]
    md = out_md.read_text(encoding="utf-8")
    assert "四大独立分项得分对比表" in md
    assert "smoke_candidate" in md

    parsed = e51.parse_args(["--compat-load", "--human-pack", "wave6.tcgpak", "--materialize-human"])
    assert parsed.compat_load is True
    assert parsed.human_pack == Path("wave6.tcgpak")
    assert parsed.materialize_human is True
