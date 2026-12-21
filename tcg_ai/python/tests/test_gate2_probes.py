"""Gate 2 固定旧教师竞技场基线、历史病灶重放与防星落反事实探针回归单测"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from test_bridge_e2e import DECKS_DIR, EMB_PATH, PACK_PATH

from tcg_ai.common.assets import CONFIG_DIR, REPO_ROOT, data_root
from tcg_ai.common.features.contracts import (
    CARD_ID_OFFSET,
    FEAT_ABI_VERSION,
    OPP_BELIEF_SLOTS,
    ModelConfig,
    save_inference_safetensors,
)
from tcg_ai.common.models.graph_policy.network import TcgPolicyValueNet

MODEL_V3_TINY = CONFIG_DIR / "model_v3_tiny.yaml"


def _run_script(script: str, args: list[str], *, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        [sys.executable, "-m", script, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2"},
        check=False,
        timeout=timeout,
    )
    assert completed.returncode == 0, f"[{script}] failed:\n{completed.stdout}\n{completed.stderr}"
    return completed


def _export_tiny_v3_weights(tmp_path: Path) -> Path:
    import _tcg_ai_bridge as bridge

    import tcg_ai.common.cli.sampling as common

    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 1, enable_privileged=False)
    card_ids = list(pool.card_ids())
    card_table = common.load_card_table(card_ids, EMB_PATH, struct_features=pool.card_struct_features())
    del pool

    cfg = ModelConfig.from_yaml(MODEL_V3_TINY)
    abi = common.make_artifact_metadata(cfg, card_table, PACK_PATH, card_ids=card_ids)
    torch.manual_seed(20261209)
    net = TcgPolicyValueNet(cfg, card_table)
    weights_path = tmp_path / "tiny_gate2.inference.safetensors"
    save_inference_safetensors(weights_path, net, abi)
    return weights_path


def test_gate2_calibration_and_counterfactual_helpers() -> None:
    """校验分层校准、整手超几何基线、ROC-AUC、bootstrap CI 与防星落反事实不变量"""
    import tcg_ai.common.cli.flat.eval_gate2_probes as mod

    probs = np.array([0.8, 0.2, 0.9, 0.1], dtype=np.float32)
    targets = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
    summary = mod.summarize_calibration(probs, targets, games=2)
    assert summary["count"] == 4
    assert summary["games"] == 2
    assert summary["brier"] == pytest.approx(0.025, abs=1e-5)
    assert summary["v_mse"] == pytest.approx(0.10, abs=1e-5)
    assert summary["v_sign_acc"] == pytest.approx(1.0, abs=1e-5)
    assert summary["ece_10"] == pytest.approx(0.15, abs=1e-5)

    # 校验整手超几何解析公式 1 - C(N-k, H) / C(N, H) 及边界情况
    hg = mod.compute_whole_hand_hypergeom_prob(
        np.array([2, 0, 2, 8], dtype=np.float32),
        np.array([10, 10, 10, 10], dtype=np.float32),
        np.array([3, 3, 0, 3], dtype=np.float32),
    )
    assert hg[0] == pytest.approx(8.0 / 15.0, abs=1e-6)
    assert hg[1] == pytest.approx(0.0, abs=1e-6)
    assert hg[2] == pytest.approx(0.0, abs=1e-6)
    assert hg[3] == pytest.approx(1.0, abs=1e-6)

    # 校验含平秩 ROC-AUC 与成对 bootstrap 置信区间
    assert mod.compute_roc_auc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([1, 0, 1, 0])) == pytest.approx(0.5)
    assert mod.compute_roc_auc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 1, 0, 0])) == pytest.approx(1.0)
    ci = mod.paired_bootstrap_mean_diff_ci95(
        np.array([0.7, 0.8, 0.9, 0.75, 0.85]),
        np.array([0.2, 0.25, 0.3, 0.2, 0.25]),
        scale=100.0,
        seed=42,
    )
    assert ci["mean"] == pytest.approx(56.0, abs=1e-3)
    assert ci["ci95_low"] > 45.0
    assert ci["p_gt_zero"] == pytest.approx(1.0)

    fs_enc = 319 + CARD_ID_OFFSET
    frame = {
        "global_feat": np.zeros((1, 136), dtype=np.float32),
        "entity_card_id": np.zeros((1, 96), dtype=np.int64),
        "entity_mask": np.zeros((1, 96), dtype=bool),
        "entity_num_feat": np.zeros((1, 96, 80), dtype=np.float32),
        "rel_edge_type": np.zeros((1, 96, 96), dtype=np.int64),
        "deck_tracker_card_id": np.zeros((1, 48), dtype=np.int64),
        "deck_tracker_mask": np.zeros((1, 48), dtype=bool),
        "deck_tracker_feat": np.zeros((1, 48, 16), dtype=np.float32),
    }
    fs_slot = 3
    opp_slot = OPP_BELIEF_SLOTS + fs_slot
    frame["deck_tracker_card_id"][0, opp_slot] = fs_enc
    frame["deck_tracker_mask"][0, opp_slot] = True
    frame["deck_tracker_feat"][0, opp_slot, 2] = 0.15

    high, zero_bel, zero_pol_deconf, zero_pol_comb = mod._make_falling_star_main_twins(frame, fs_slot)
    assert bool(high["deck_tracker_mask"][0, opp_slot]) is True
    assert float(high["deck_tracker_feat"][0, opp_slot, 14]) == 1.0
    assert float(high["global_feat"][0, 130]) >= 4.0 / 12.0 - 1e-6
    assert bool(zero_bel["deck_tracker_mask"][0, opp_slot]) is True
    assert float(zero_bel["deck_tracker_feat"][0, opp_slot, 14]) == 0.0
    assert float(zero_bel["global_feat"][0, 130]) == 0.0
    # 去混杂零星落必须严格保持对手手牌与开放资源逐字节一致，仅剥离星落槽位
    assert bool(zero_pol_deconf["deck_tracker_mask"][0, opp_slot]) is False
    assert np.array_equal(zero_pol_deconf["global_feat"][0, 98:124], high["global_feat"][0, 98:124])
    assert float(zero_pol_deconf["global_feat"][0, 130]) == pytest.approx(float(high["global_feat"][0, 130]))
    # 组合零威胁同时移除星落与对手手牌/开放费用
    assert bool(zero_pol_comb["deck_tracker_mask"][0, opp_slot]) is False
    assert float(zero_pol_comb["global_feat"][0, 130]) == 0.0
    assert float(frame["deck_tracker_feat"][0, opp_slot, 2]) == pytest.approx(0.15)

    frame["entity_mask"][0, :2] = True
    frame["entity_card_id"][0, 0] = 10
    frame["entity_card_id"][0, 1] = fs_enc
    frame["entity_num_feat"][0, 0, 77] = 0.5
    frame["rel_edge_type"][0, 1, 0] = 4
    frame["rel_edge_type"][0, 0, 1] = 10
    frame["rel_edge_type"][0, 0, 0] = 2
    frame["global_feat"][0, 36] = 1.0 / 16.0
    zero_chain = mod._make_chain_zero_threat_twin(frame, fs_enc)
    assert bool(zero_chain["entity_mask"][0, 0]) is True
    assert bool(zero_chain["entity_mask"][0, 1]) is False
    assert float(zero_chain["entity_num_feat"][0, 0, 77]) == 0.0
    assert int(zero_chain["rel_edge_type"][0, 1, 0]) == 0
    assert int(zero_chain["rel_edge_type"][0, 0, 1]) == 0
    assert int(zero_chain["rel_edge_type"][0, 0, 0]) == 2
    assert float(zero_chain["global_feat"][0, 36]) == 0.0

    # 严格链顶校验（引擎按链底到链顶输出）：压在链下的星落必须被过滤，只有 chain[-1] 为对手星落才命中
    desc_buried = {
        "board": [{"handle": 42, "controller": 0, "card_types": ["unit"], "card_id": "riftbound:dummy"}],
        "chain": [
            {"card_id": mod.FALLING_STAR_CARD_ID, "controller": 1, "targets": [{"handle": 42}]},
            {"card_id": "riftbound:battle-preparations", "controller": 1, "targets": [{"handle": 42}]},
        ],
    }
    assert mod._extract_strict_chain_top_falling_star(desc_buried, actor=0) == set()
    desc_top = {
        "board": [{"handle": 42, "controller": 0, "card_types": ["unit"], "card_id": "riftbound:dummy"}],
        "chain": [
            {"card_id": "riftbound:battle-preparations", "controller": 1, "targets": [{"handle": 42}]},
            {"card_id": mod.FALLING_STAR_CARD_ID, "controller": 1, "targets": [{"handle": 42}]},
        ],
    }
    assert mod._extract_strict_chain_top_falling_star(desc_top, actor=0) == {42}
    assert mod._extract_strict_chain_top_falling_star(desc_top, actor=1) == set()


def test_eval_arena_legacy_tactical_baseline_and_gate2_probes_e2e(tmp_path: Path) -> None:
    """在真实 v136 规则包与 36 套牌表上端到端验证旧版 1-ply 教师竞技场与 Gate 2 探针"""
    pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists() or not EMB_PATH.exists():
        pytest.skip("缺少本地 v136 规则包、1024d 卡文底座或 36 套赛事牌表")

    weights_path = _export_tiny_v3_weights(tmp_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 验证 eval_arena.py --opponent legacy_tactical 镜像对局零报错
    arena_json = tmp_path / "arena_legacy.json"
    _run_script(
        "tcg_ai.common.cli.flat.eval_arena",
        [
            "--weights",
            str(weights_path),
            "--model-config",
            str(MODEL_V3_TINY),
            "--pack-path",
            str(PACK_PATH),
            "--decks-dir",
            str(DECKS_DIR),
            "--emb-path",
            str(EMB_PATH),
            "--opponent",
            "legacy_tactical",
            "--tactical-persona",
            "balanced_lookahead",
            "--num-pairs",
            "2",
            "--num-envs",
            "4",
            "--greedy",
            "--device",
            device,
            "--out-json",
            str(arena_json),
        ],
    )
    arena_data = json.loads(arena_json.read_text(encoding="utf-8"))
    assert arena_data["feat_abi_version"] == FEAT_ABI_VERSION
    assert arena_data["opponent"] == "legacy_tactical"
    assert arena_data["valid_games"] == 4
    assert arena_data["error_games"] == 0
    assert arena_data["actual_first_games"] + arena_data["actual_second_games"] == 4
    assert 0.0 <= arena_data["actual_first_winrate"] <= 1.0
    assert 0.0 <= arena_data["actual_second_winrate"] <= 1.0
    assert arena_data["error_game_details"] == []

    # 2. 验证 eval_gate2_probes.py 全四模块端到端输出（含 Belief 整手超几何、历史重放与防星落探针）
    probe_json = tmp_path / "gate2_probes.json"
    _run_script(
        "tcg_ai.common.cli.flat.eval_gate2_probes",
        [
            "--weights",
            str(weights_path),
            "--model-config",
            str(MODEL_V3_TINY),
            "--pack-path",
            str(PACK_PATH),
            "--decks-dir",
            str(DECKS_DIR),
            "--emb-path",
            str(EMB_PATH),
            "--cal-selfplay-games",
            "2",
            "--cal-tactical-games",
            "2",
            "--cal-legacy-games",
            "2",
            "--belief-games",
            "2",
            "--belief-tactical-games",
            "2",
            "--belief-legacy-games",
            "2",
            "--num-envs",
            "4",
            "--fs-main-frames",
            "6",
            "--fs-chain-frames",
            "4",
            "--fs-max-steps",
            "1600",
            "--device",
            device,
            "--out-json",
            str(probe_json),
        ],
        timeout=240,
    )
    probe = json.loads(probe_json.read_text(encoding="utf-8"))

    cal = probe["stratified_calibration"]
    assert cal["completed_games"] == 6
    assert cal["overall"]["count"] > 0
    assert cal["per_opponent_max_ece_10"] is not None
    assert cal["by_opponent"]["selfplay"]["games"] == 2
    assert cal["by_opponent"]["tactical"]["games"] == 2
    assert cal["by_opponent"]["legacy_tactical"]["games"] == 2

    bel = probe["belief_calibration"]
    assert bel["available"] is True
    assert bel["completed_games"] == 6
    assert bel["exact_whole_hand_hypergeom_auc"] is not None
    assert bel["within_frame_games"] >= 1
    assert bel["within_frame_delta_ci95_pp"]["ci95_low"] is not None
    assert bel["by_opponent"]["selfplay"]["completed_games"] == 2
    assert bel["by_opponent"]["tactical"]["completed_games"] == 2
    assert bel["by_opponent"]["legacy_tactical"]["completed_games"] == 2
    assert "belief_cross_opponent_within_frame_beats_hypergeom_ci95" in probe["gate2_checks"]

    hist = probe["historical_regressions"]
    regression_dir = data_root() / "replays/riftbound/regression"
    r1_g2 = regression_dir / "local_vs_codex_u16k_r1_mcts" / "game_02_state.json"
    if r1_g2.is_file():
        assert hist["r1_g2_s156"]["available"] is True
        assert hist["r1_g2_s156"]["scoring_trigger_entities"] >= 1
        assert hist["r1_g2_s166"]["available"] is True
    r0_g3 = regression_dir / "local_vs_codex_u16k" / "game_03_state.json"
    if r0_g3.is_file():
        assert hist["r0_g3_s80"]["available"] is True
        assert "below_v2_bias" not in hist["r0_g3_s80"]
        assert hist["r0_g3_s167"]["available"] is True
        assert hist["r0_g3_s181"]["available"] is True
        assert hist["r0_five_games"]["available"] is True
        assert hist["r0_five_games"]["model_steps"]["count"] == 378
        assert hist["r0_five_games"]["all_steps"]["count"] == 738

    fs = probe["anti_falling_star_probe"]
    assert fs["belief_falling_star"]["frames"] == 6
    assert fs["belief_falling_star"]["delta_ci95_pp"]["ci95_low"] is not None
    assert fs["end_turn_hold_2_mana"]["frames"] == 6
    assert fs["end_turn_hold_2_mana"]["deconfounded_ci95_pp"]["ci95_low"] is not None
    assert fs["end_turn_hold_2_mana"]["combined_ci95_pp"]["ci95_low"] is not None
    ch = fs["chain_top_falling_star_response"]
    assert ch["strict_chain_top"] is True
    assert ch["frames"] >= 1
    assert ch["delta_p_react_ci95_pp"]["ci95_low"] is not None
    assert 0.0 <= ch["survival_rate_model"] <= 1.0
    assert 0.0 <= ch["survival_rate_pass"] <= 1.0
    assert 0.0 <= ch["oracle_survival_rate"] <= 1.0
    assert ch["oracle_savable_frames"] >= 0
    assert ch["recoverable_frames"] >= 0
    assert "selfplay_brier_lt_v2_p0" in probe["gate2_checks"]
    assert "fs_end_turn_deconfounded_ci95_gt_zero" in probe["gate2_checks"]
