"""Wave 0 评测防坑、6 维自动化体检与 Tier 1 推理 LLM 无头裁判的纯 CPU 回归测试"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import tcg_ai.common.evaluation.arena as arena
import tcg_ai.common.evaluation.eval_common as common
import tcg_ai.common.evaluation.holdout as holdout_mod
import tcg_ai.common.evaluation.ood as ood_mod
import tcg_ai.common.evaluation.scorecard as scorecard
import tcg_ai.games.riftbound.evaluation.llm_arena as llm_arena
from tcg_ai.common.checkpoint.weights import (
    read_action_rules_from_safetensors,
    save_v4_inference_safetensors,
    validate_action_rules_match,
)
from tcg_ai.common.feat4 import V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules

_CARDS = [f"card-{i}" for i in range(16)]
_TINY = V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1)


@pytest.fixture
def _tiny_assets():
    table = load_aligned_card_features(_CARDS, fallback_emb_dim=16)
    hashes = {
        "card_ids_sha256": compute_card_ids_sha256(_CARDS),
        "embedding_sha256": hashlib.sha256(table.frozen_embeddings.numpy()).hexdigest(),
    }
    return table, hashes


def _save_obs_npz(path: Path, obs: dict[str, Any]) -> None:
    payload = {}
    for key, val in obs.items():
        if isinstance(val, np.ndarray):
            payload[key] = val
    np.savez(path, **payload)


def _save_pair_npz(
    path: Path,
    *,
    transition_feat: np.ndarray | None = None,
    trans_valid: np.ndarray | None = None,
) -> None:
    stop = [0, 0, 0, 0]
    skip = [0, 1, 0, 0]
    play = [0, 5, 0, 0]
    payload: dict[str, Any] = {
        "preferred_path": np.asarray([play, stop], dtype=np.uint64),
        "preferred_mask_syms": np.asarray([skip, play, stop], dtype=np.uint64),
        "preferred_mask_lens": np.asarray([2, 1], dtype=np.int64),
        "disfavored_path": np.asarray([skip, stop], dtype=np.uint64),
        "disfavored_mask_syms": np.asarray([skip, play, stop], dtype=np.uint64),
        "disfavored_mask_lens": np.asarray([2, 1], dtype=np.int64),
    }
    if transition_feat is not None:
        payload["transition_feat"] = np.asarray(transition_feat, dtype=np.float32)
    if trans_valid is not None:
        payload["trans_valid"] = np.asarray(trans_valid, dtype=bool)
    np.savez(path, **payload)


def test_weights_action_rules_persistence_and_mismatch_guard(_tiny_assets, tmp_path):
    """验证 `action_rules_json` 持久化、匹配放行、失配强拦截及旧权重兼容"""
    table, hashes = _tiny_assets
    model = V4Model(_TINY, table).eval()
    pv2_rules = Feat4Rules(fold_equivalent_runes=True, payment_version=2, suppress_basic_runes=True)
    pv0_rules = Feat4Rules(fold_equivalent_runes=False, payment_version=0, suppress_basic_runes=False)
    pv2_no_suppress = Feat4Rules(fold_equivalent_runes=True, payment_version=2, suppress_basic_runes=False)

    tagged = tmp_path / "pv2.inference.safetensors"
    save_v4_inference_safetensors(tagged, model, card_ids=_CARDS, action_rules=pv2_rules, **hashes)
    assert read_action_rules_from_safetensors(tagged) == {
        "fold_equivalent_runes": True,
        "payment_version": 2,
        "suppress_basic_runes": True,
    }
    assert validate_action_rules_match(tagged, pv2_rules) is not None
    with pytest.raises(ValueError, match="action_rules mismatch"):
        validate_action_rules_match(tagged, pv0_rules)
    with pytest.raises(ValueError, match="action_rules mismatch"):
        validate_action_rules_match(tagged, pv2_no_suppress)

    legacy = tmp_path / "legacy.inference.safetensors"
    save_v4_inference_safetensors(legacy, model, card_ids=_CARDS, **hashes)
    assert read_action_rules_from_safetensors(legacy) is None
    assert validate_action_rules_match(legacy, pv0_rules, strict=False) is None
    with pytest.raises(ValueError, match="lacks action_rules_json"):
        validate_action_rules_match(legacy, pv0_rules, strict=True)


def test_holdout_real_transition_vs_zeroed_accounting(_tiny_assets, packed_world, tmp_path):
    """核验 holdout 显式统计真实 trans28 评估与零填充对数，并确保真实过渡摘要切实驱动重排头"""
    table, _ = _tiny_assets
    cfg_trans = replace(_TINY, transition_dim=28)
    model = V4Model(cfg_trans, table).eval()
    # 仅唤醒零初始化的重排末层权重，保留上游随机投影使真实 transition_feat 产生差异化残差。
    with torch.no_grad():
        gen = torch.Generator().manual_seed(7)
        model.decoder.reranker.out.weight.normal_(mean=0.0, std=0.5, generator=gen)

    obs = packed_world()
    _save_obs_npz(tmp_path / "w.npz", obs)
    _save_obs_npz(tmp_path / "l.npz", obs)
    real_feat = np.zeros((2, 28), dtype=np.float32)
    real_feat[0, 0] = 3.0
    real_feat[1, 0] = -3.0
    _save_pair_npz(tmp_path / "resp_pos.npz", transition_feat=real_feat, trans_valid=np.asarray([True]))
    _save_pair_npz(tmp_path / "resp_neg.npz")
    _save_pair_npz(tmp_path / "tgt.npz")

    spec = {
        "beneficiary_flip_pairs": [
            {
                "pair_id": "ben-1",
                "seed": 1,
                "top_card": "card-0",
                "winner_view": {"obs_file": "w.npz"},
                "loser_view": {"obs_file": "l.npz", "provably_lost_public": True},
            }
        ],
        "response_direction_flip_pairs": [
            {
                "pair_id": "resp-1",
                "positive": {
                    "seed": 2,
                    "obs_file": "w.npz",
                    "pair_file": "resp_pos.npz",
                    "react_name": "play",
                    "top_own": True,
                },
                "negative": {
                    "seed": 3,
                    "obs_file": "l.npz",
                    "pair_file": "resp_neg.npz",
                    "react_name": "pass",
                    "top_own": False,
                },
            }
        ],
        "target_choice_flip_pairs": [
            {
                "pair_id": "tgt-1",
                "seed": 4,
                "obs_file": "w.npz",
                "pair_file": "tgt.npz",
                "contrast_tag": "sibling",
                "preferred_name": "a",
                "disfavored_name": "b",
            }
        ],
    }
    (tmp_path / "holdout_flips.json").write_text(json.dumps(spec), encoding="utf-8")

    # 1) 不提供外部 provider：resp_pos 有特征，resp_neg 与 tgt 缺失 -> 0 对全实测、2 对零填充、1 帧实测、2 帧零填充。
    report_partial = holdout_mod.evaluate_holdout(model, tmp_path, torch.device("cpu"))
    s_part = report_partial["summary"]
    assert s_part["transition_required"] is True
    assert s_part["transition_evaluated_pairs"] == 0
    assert s_part["transition_zeroed_pairs"] == 2
    assert s_part["transition_evaluated_frames"] == 1
    assert s_part["transition_zeroed_frames"] == 2
    margin_zeroed = report_partial["target_rows"][0]["margin"]

    # 2) 提供 transition_provider 补齐缺失帧：全部 2 对、3 帧实测，且目标对 margin 产生实质变化。
    def provider(_obs, _pair_spec, _pair_npz):
        return real_feat.copy(), np.asarray([True], dtype=bool)

    report_full = holdout_mod.evaluate_holdout(model, tmp_path, torch.device("cpu"), transition_provider=provider)
    s_full = report_full["summary"]
    assert s_full["transition_evaluated_pairs"] == 2
    assert s_full["transition_zeroed_pairs"] == 0
    assert s_full["transition_evaluated_frames"] == 3
    assert s_full["transition_zeroed_frames"] == 0
    margin_real = report_full["target_rows"][0]["margin"]
    assert abs(margin_real - margin_zeroed) > 1e-4


def test_arena_and_ood_closed_decklist_and_pv_guard(_tiny_assets, monkeypatch, tmp_path):
    """核验 arena.py 与 ood.py 闭表透传、输出可见性元数据以及 pv0/pv2 失配强拦截"""
    table, hashes = _tiny_assets
    cfg = replace(_TINY, transition_dim=28)
    model = V4Model(cfg, table).eval()
    pv2 = Feat4Rules(fold_equivalent_runes=True, payment_version=2, suppress_basic_runes=True)
    snap = tmp_path / "cand_pv2.inference.safetensors"
    save_v4_inference_safetensors(snap, model, card_ids=_CARDS, action_rules=pv2, **hashes)

    # 1) 漏传 --payment-version 2（默认 pv0）必须在建池前立刻报错拒跑。
    out_bad = tmp_path / "bad.json"
    monkeypatch.setattr(
        arena,
        "bridge",
        lambda **kw: SimpleNamespace(Feat4EnvPool=lambda *a, **k: pytest.fail("should fail early")),
    )
    with pytest.raises(ValueError, match="action_rules mismatch"):
        arena.main(
            ["--weights", str(snap), "--pack", "p", "--decks", "d", "--device", "cpu", "--out-json", str(out_bad)]
        )

    # 2) 补齐 pv2 + --closed-decklist：验证 known_to_viewer=False 与 JSON 元数据。
    seen_kwargs: list[dict[str, Any]] = []
    fake_pool = SimpleNamespace(
        card_ids=_CARDS,
        card_struct_features=lambda: None,
        deck_ids=["d0"],
        **pv2.metadata(),
    )

    def make_pool(*_args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return fake_pool

    monkeypatch.setattr(arena, "bridge", lambda **kw: SimpleNamespace(Feat4EnvPool=make_pool))
    monkeypatch.setattr(
        arena,
        "load_aligned_card_features",
        lambda *a, **k: table,
    )
    monkeypatch.setattr(
        arena,
        "run_arena",
        lambda *a, **k: {
            "winrate": 0.6,
            "wins": 6,
            "losses": 4,
            "draws": 0,
            "error_games": 0,
            "cap_games": 0,
            "wilson_lb_95": 0.3,
            "seat0_winrate": 0.6,
            "seat1_winrate": 0.6,
            "weak_deck_count": 0,
            "elapsed_seconds": 0.1,
        },
    )
    out_closed = tmp_path / "arena_closed.json"
    arena.main(
        [
            "--weights",
            str(snap),
            "--pack",
            "p",
            "--decks",
            "d",
            "--payment-version",
            "2",
            "--fold-equivalent-runes",
            "--closed-decklist",
            "--greedy",
            "--device",
            "cpu",
            "--out-json",
            str(out_closed),
        ]
    )
    assert seen_kwargs and seen_kwargs[0]["known_to_viewer"] is False
    payload = json.loads(out_closed.read_text(encoding="utf-8"))
    assert payload["decklist_visibility"] == "closed"
    assert payload["primary_decode_metric"] == "leaf_greedy"

    # 3) 验证 ood._pool 正确透传 known_to_viewer=False。
    ood_seen: list[dict[str, Any]] = []
    tiny_deck = {
        "deck_id": "ood-0",
        "deck": {"game_id": "riftbound", "sections": {"legend": [{"card_id": "card-0", "count": 1}]}},
    }

    def ood_make_pool(_pack, _folder, _envs, **kwargs):
        ood_seen.append(dict(kwargs))
        return SimpleNamespace(
            deck_ids=["ood-0"],
            card_ids=_CARDS,
            reset_slots=lambda _resets: None,
            **common.RULES.pool_kwargs(),
        )

    ood_mod._pool(SimpleNamespace(Feat4EnvPool=ood_make_pool), "p", [tiny_deck], 1, False, known_to_viewer=False)
    assert ood_seen and ood_seen[0]["known_to_viewer"] is False


def test_scorecard_calibration_reversal_plasticity_and_markdown(_tiny_assets):
    """覆盖 Brier/ECE10、暴毙反转率、无残差(M1*)与 128d 残差(u13723/Human-BC)塑性与 Markdown 渲染"""
    table, _ = _tiny_assets

    # 1) Brier & ECE-10 数值精确性
    cal = scorecard.compute_brier_and_ece([0.9, 0.9, 0.1, 0.1], [1.0, 1.0, 0.0, 0.0], num_bins=10)
    assert cal["n_samples"] == 4
    assert math.isclose(cal["brier_score"], 0.01, abs_tol=1e-6)
    assert math.isclose(cal["ece_10"], 0.1, abs_tol=1e-6)

    # 2) V>0.85 暴毙反转率 & 相邻步大跳变
    rev = scorecard.compute_value_reversal_metrics(
        [
            {"v_pub": [0.55, 0.90, 0.40], "outcome": 0.0},
            {"v_pub": [0.60, 0.88, 0.95], "outcome": 1.0},
            {"v_pub": [0.40, 0.45, 0.30], "outcome": 0.0},
        ]
    )
    assert rev["high_conf_trajectories"] == 2
    assert rev["high_conf_reversals"] == 1
    assert rev["high_conf_reversal_rate"] == 0.5
    # 0.55->0.90 (0.35), 0.90->0.40 (0.50), 0.60->0.88 (0.28) 共 3 步 >= 0.25
    assert rev["large_swing_steps"] == 3

    # 3) PublicValueHead 塑性：无残差（M1* 形态）与 128d 残差（u13723 / Human-BC 形态）
    gen = torch.Generator().manual_seed(42)
    feats = torch.randn(64, 4 * _TINY.d_model, generator=gen)

    model_m1 = V4Model(_TINY, table).eval()
    pl_m1 = scorecard.measure_value_head_plasticity(model_m1, [feats])
    assert pl_m1["has_residual_head"] is False
    assert pl_m1["residual"] is None
    assert pl_m1["residual_std_share"] == 0.0
    assert pl_m1["mlp"]["hidden_dim"] == _TINY.d_model // 4
    assert pl_m1["mlp"]["erank_cov"] > 1.0

    cfg_res = replace(_TINY, value_head_residual_dim=128)
    model_res = V4Model(cfg_res, table).eval()
    pl_zero = scorecard.measure_value_head_plasticity(model_res, [feats])
    assert pl_zero["has_residual_head"] is True
    assert pl_zero["value_head_residual_dim"] == 128
    assert pl_zero["residual_std_share"] == 0.0
    assert pl_zero["residual"]["erank_cov"] > 1.0

    with torch.no_grad():
        torch.nn.init.normal_(model_res.encoder.value_head.residual.out.weight, std=0.2)
    pl_awake = scorecard.measure_value_head_plasticity(model_res, [feats])
    assert pl_awake["residual_std_share"] > 0.05
    assert pl_awake["residual"]["out_std"] > 0.0

    # 4) 第 6 维与门禁裁决 + Markdown 渲染
    d6 = scorecard.compute_opening_tempo_metrics(
        [
            {"seat": 0, "won": 1.0, "deck_id": "dA", "steps": 40, "model_frames": 20, "trans_valid_frames": 19},
            {"seat": 1, "won": 1.0, "deck_id": "dB", "steps": 44, "model_frames": 20, "trans_valid_frames": 20},
        ]
    )
    assert d6["seat_gap_pp"] == 0.0
    assert math.isclose(d6["trans_cov"], 39 / 40, abs_tol=1e-6)

    dims = {
        "lethal_combo": {"solved": 4, "total": 6, "solve_rate": 4 / 6},
        "tactical_safety": {
            "hidden_zone_zero_leakage": {"passed": True, "checked_forks": 4},
            "holdout_summary": {
                "overall_bidirectional_hits": 40,
                "total_certified_pairs": 46,
                "overall_bidirectional_acc": 40 / 46,
                "transition_zeroed_pairs": 0,
                "beneficiary_flip": {"provably_lost_v_pub_p90": 0.02},
            },
        },
        "closed_vs_open": {"open_winrate": 0.65, "closed_winrate": 0.64, "delta_pp": -1.0},
        "ood_closed": {"valid": True, "overall": {"candidate_winrate": 0.55, "net_pp": 2.5}},
        "value_calibration_plasticity": {
            "calibration": cal,
            "reversal": {"high_conf_reversal_rate": 0.05},
            "plasticity": pl_awake,
        },
        "opening_tempo_health": d6,
    }
    verdict = scorecard.evaluate_scorecard_gates(dims, has_transition=True)
    assert verdict["overall_status"] in ("PASS", "WARN")
    md = scorecard.render_scorecard_markdown(
        {
            "weights": "u13723.inference.safetensors",
            "feature_set": ["feat4", "trans28.v1"],
            "primary_decode_metric": "leaf_greedy",
            "action_rules": scorecard.SCORECARD_RULES.metadata(),
            "dimensions": dims,
            "gate_verdict": verdict,
        }
    )
    assert "6 维自动化模型体检报告" in md
    assert "① 必杀/组合" in md and "⑥ 起手与运行健康" in md

    # 暗区泄露必须直接触发红线 FAIL。
    dims_leak = dict(dims)
    dims_leak["tactical_safety"] = {
        "hidden_zone_zero_leakage": {"passed": False, "checked_forks": 4},
        "holdout_summary": dims["tactical_safety"]["holdout_summary"],
    }
    assert scorecard.evaluate_scorecard_gates(dims_leak)["overall_status"] == "FAIL"


def test_llm_arena_tier1_48_schedule_zero_leak_retry_and_relo_export():
    """验证 Tier 1 48 局赛程、零泄露单席投影、内联卡文、前缀重试与 tcg-relo/1 导出"""
    tour_decks = ood_mod._decks(common.DECKS, 36)
    ood_decks = ood_mod._decks(ood_mod._OOD, 94)

    # 1) Tier 1 48 局赛程平衡性与 V7 种子零重叠审计
    sched = llm_arena.build_tier1_48_schedule(tour_decks, ood_decks)
    assert len(sched) == 48
    assert Counter(g["llm_seat"] for g in sched) == {0: 24, 1: 24}
    assert Counter(g["stratum"] for g in sched) == {"open_36": 24, "closed_ood": 24}
    assert Counter(g["visibility"] for g in sched) == {"open": 24, "closed": 24}
    assert Counter((g["rival"], g["stratum"]) for g in sched) == {
        ("v5_50k", "open_36"): 12,
        ("v5_50k", "closed_ood"): 12,
        ("m1_star", "open_36"): 12,
        ("m1_star", "closed_ood"): 12,
    }
    unique_seeds = sorted({int(g["seed"]) for g in sched})
    assert len(unique_seeds) == 24
    assert common._check_seeds(unique_seeds)["overlap"] == 0

    # 2) 单席位零泄露投影与动态卡文内联
    catalog = llm_arena.CardRulesCatalog(
        cards={
            "riftbound:test-spell": {"name": "测试法术", "rules_text": "对目标单位造成 3 点伤害。"},
            "riftbound:hidden-secret": {"name": "暗藏秘密", "rules_text": "绝不应泄露的对手暗牌。"},
        }
    )
    desc_set = {
        "viewer_seat": 0,
        "active_seat": 0,
        "turn": 1,
        "phase": "Mulligan",
        "window": "Mulligan",
        "scores": [0, 0],
        "hand": [{"card_id": "riftbound:test-spell", "handle": 1}],
        "board": [
            {
                "handle": 9,
                "zone_id": 2,
                "controller": 1,
                "hidden_back": True,
                "card_id": "riftbound:hidden-secret",
            }
        ],
        "battlefields": [],
        "chain": [],
        "zones": [
            {"seat": 0, "deck_count": 36, "hand_count": 4, "rune_deck_count": 12, "visible_hand": []},
            {"seat": 1, "deck_count": 36, "hand_count": 4, "rune_deck_count": 12, "visible_hand": []},
        ],
        "choice_schema": {"kind": "Set", "min": 0, "max": 2, "candidate_count": 2},
        "set_prefix_legality": {"can_stop": True, "next_indices": [0, 1]},
        "candidates": [
            {"idx": 0, "action_kind": "Mulligan", "subject": {"card_id": "riftbound:test-spell"}},
            {"idx": 1, "action_kind": "Mulligan", "subject": {"card_id": "riftbound:test-spell"}},
        ],
    }
    view_closed = llm_arena.sanitize_llm_view(
        desc_set,
        llm_seat=0,
        visibility="closed",
        catalog=catalog,
        known_opponent_deck=[{"card_id": "riftbound:hidden-secret", "count": 3}],
    )
    assert "known_opponent_decklist" not in view_closed
    assert [g["card_id"] for g in view_closed["card_glossary"]] == ["riftbound:test-spell"]
    assert "card_id" not in view_closed["board"][0]

    with pytest.raises(ValueError, match="seat projection violation"):
        llm_arena.sanitize_llm_view(desc_set, llm_seat=1, visibility="closed", catalog=catalog)

    # 3) 对称 pv2 过滤基本符文操作
    desc_opt = {
        "viewer_seat": 0,
        "active_seat": 0,
        "choice_schema": {"kind": "Option", "candidate_count": 3},
        "candidates": [
            {"idx": 0, "action_kind": "ExhaustRune"},
            {"idx": 1, "action_kind": "RecycleRune"},
            {"idx": 2, "action_kind": "EndTurn"},
        ],
    }
    filtered = llm_arena.filter_symmetric_candidates(desc_opt, suppress_basic_runes=True)
    assert [c["idx"] for c in filtered] == [2]

    # 4) 格式错误触发重试（<=2 次）+ Set 前缀合法性校验
    class _FakeEnv:
        def set_prefix_legality(self, _slot: int, prefix: list[int]) -> tuple[list[bool], bool]:
            mask = [i not in prefix for i in range(2)]
            return mask, len(prefix) <= 2

        def validate_public_action(self, _slot: int, action: tuple[str, Any]) -> None:
            if action[0] != "set":
                raise ValueError("expected set")

    mock_retry = llm_arena.MockLLMProvider(inject_bad_format_every=1)
    dec = llm_arena.choose_llm_action(
        mock_retry,
        _FakeEnv(),
        desc_set,
        catalog,
        llm_seat=0,
        visibility="closed",
        max_format_retries=2,
    )
    assert dec.action == ("set", [])
    assert dec.attempts == 2
    assert dec.format_retries == 1
    assert dec.used_fallback is False
    assert "测试法术" in mock_retry.seen_messages[0][1]["content"]
    assert "暗藏秘密" not in mock_retry.seen_messages[0][1]["content"]

    # 连续非法输出耗尽重试 -> 触发安全保底并计入 used_fallback
    class _AlwaysBadProvider:
        model_name = "always-bad"

        def complete(self, _messages, *, timeout=120.0):
            del timeout
            return llm_arena.LLMCompletion(content='{"action": ["set", [99]]}', prompt_tokens=50, completion_tokens=5)

    dec_fb = llm_arena.choose_llm_action(
        _AlwaysBadProvider(),
        _FakeEnv(),
        desc_set,
        catalog,
        llm_seat=0,
        visibility="closed",
        max_format_retries=2,
    )
    assert dec_fb.used_fallback is True
    assert dec_fb.attempts == 3
    assert dec_fb.format_retries == 2
    assert dec_fb.action == ("set", [])

    # 5) 导出兼容 tcg-relo/1 的 pairs 与成本/重试汇总
    fake_games = []
    for g in sched:
        won = "W" if (g["pair_in_stratum"] % 2 == 0 or g["llm_seat"] == 0) else "L"
        fake_games.append(
            {
                **g,
                "steps": 30,
                "winner_seat": g["llm_seat"] if won == "W" else 1 - g["llm_seat"],
                "llm_outcome": won,
                "llm_decisions": 10,
                "format_retries": 1 if g["game_index"] % 4 == 0 else 0,
                "invalid_fallbacks": 0,
                "prompt_tokens": 1000,
                "completion_tokens": 200,
                "llm_latency_ms": 500,
                "error": None,
            }
        )
    export = llm_arena.build_calibration_export(
        fake_games,
        benchmark_id="llm_tier1_mock",
        benchmark_name="Mock Tier 1",
        subject="mock-v1",
        source="target/mock.json",
        rivals=llm_arena.DEFAULT_TIER1_RIVALS,
        preset="tier1_48",
        provider_meta={"provider": "mock", "model": "mock-v1"},
        price_input_per_1m=1.0,
        price_output_per_1m=4.0,
    )
    bench = export["tcg_relo_benchmark"]
    assert bench["rivals"] == ["v5_50k", "m1_star"]
    assert bench["min_pairs"] == 12 and bench["max_pairs"] == 12
    for rival_id in bench["rivals"]:
        events = bench["pairs"][rival_id]
        assert len(events) == 12
        assert all(re.fullmatch(r"[WDL]{2}", pair_code) for pair_code in events)
    assert math.isclose(export["summary"]["format_retry_rate"], 12 / 480, abs_tol=1e-6)
    assert export["summary"]["estimated_cost_usd"] > 0.0


def test_scorecard_compat_load_and_tactical_unpack(_tiny_assets, packed_world, monkeypatch, tmp_path):
    """核验 scorecard `--compat-load` 跨结构槽兼容加载与无对手权重时 tactical `(slot, path)` 正确拆包"""
    table_src, hashes = _tiny_assets
    # 构造仅 struct_features col61 存在差异的目标卡表（前两行 PAD/HIDDEN_BACK 全零，模拟 wave6 权重在 V136 包上体检）。
    alt_struct = np.zeros((len(_CARDS) + 2, 64), dtype=np.float32)
    alt_struct[2:, 61] = 0.5
    table_dst = load_aligned_card_features(_CARDS, struct_features=alt_struct, fallback_emb_dim=16)

    model_src = V4Model(_TINY, table_src).eval()
    snap = tmp_path / "wave6_cand.inference.safetensors"
    save_v4_inference_safetensors(
        snap,
        model_src,
        card_ids=_CARDS,
        action_rules=scorecard.SCORECARD_RULES,
        **hashes,
    )

    # 1) 验证无 --opponent-weights 时 _collect_calibration_and_health_trajectories 正确拆包 (slot, path)。
    stop = [0, 0, 0, 0]
    skip = [0, 1, 0, 0]
    play = [0, 5, 0, 0]
    obs = packed_world()

    class _FakeDiagPool:
        deck_ids = ["d0", "d1"]
        card_ids = _CARDS
        fold_equivalent_runes = scorecard.SCORECARD_RULES.fold_equivalent_runes
        skip_forced = scorecard.SCORECARD_RULES.skip_forced
        payment_version = scorecard.SCORECARD_RULES.payment_version
        suppress_basic_runes = scorecard.SCORECARD_RULES.suppress_basic_runes
        allow_banned = scorecard.SCORECARD_RULES.allow_banned

        def __init__(self):
            self.turn_actor = 0
            self.stepped_paths: list[Any] = []

        def card_struct_features(self):
            return alt_struct

        def reset_slots(self, _resets):
            self.turn_actor = 0

        def active_actors(self):
            return {"slot_ids": np.asarray([0]), "actors": np.asarray([self.turn_actor])}

        def observe_and_legal_batch(self, _slots, **_kw):
            return {
                "errors": [],
                "forced_slots": np.asarray([], dtype=np.int64),
                "forced_paths": [],
                "model_slots": np.asarray([0], dtype=np.int64),
                "exhaustive": np.asarray([True], dtype=bool),
                "observation": obs,
                "frame_offsets": np.asarray([0, 2], dtype=np.int64),
                "sequences": {
                    "offsets": np.asarray([0, 2, 4], dtype=np.uint64),
                    "symbols": np.asarray([play, stop, skip, stop], dtype=np.uint64),
                },
                "masks": {
                    "offsets": np.asarray([0, 2, 3, 5, 6], dtype=np.uint64),
                    "symbols": np.asarray([skip, play, stop, skip, play, stop], dtype=np.uint64),
                },
            }

        def tactical_actions_for_slots(self, slots, *_args):
            # 真实原生桥返回 [(slot, path), ...]。
            return [(int(slots[0]), [skip, stop])]

        def step_resilient(self, actions):
            slot, path = actions[0]
            # 若未正确拆包成 path 而是传入 (0, path)，这里立刻暴露类型错误。
            assert slot == 0 and isinstance(path, list) and all(isinstance(row, list) for row in path)
            self.stepped_paths.append(path)
            if self.turn_actor == 0:
                self.turn_actor = 1
                return [None], [None]
            return [0], [None]

    fake_pool = _FakeDiagPool()
    monkeypatch.setattr(scorecard, "bridge", lambda **kw: SimpleNamespace(Feat4EnvPool=lambda *a, **k: fake_pool))
    monkeypatch.setattr(scorecard, "load_aligned_card_features", lambda *a, **k: table_dst)

    # 未传 --compat-load 时因 card_table_sha256 不匹配必须拒载。
    out_strict = tmp_path / "strict.json"
    with pytest.raises(ValueError, match="card_table_sha256"):
        scorecard.main(
            [
                "--weights",
                str(snap),
                "--skip-dims",
                "lethal_combo,tactical_safety,closed_vs_open,ood_closed",
                "--quick",
                "--num-pairs",
                "1",
                "--device",
                "cpu",
                "--out-json",
                str(out_strict),
            ]
        )

    # 传入 --compat-load 后应成功加载、跑通无对手 tactical 拆包，并在 JSON 与 MD 显式标注 compat_load。
    out_compat = tmp_path / "compat.json"
    out_md = tmp_path / "compat.md"
    scorecard.main(
        [
            "--weights",
            str(snap),
            "--compat-load",
            "--skip-dims",
            "lethal_combo,tactical_safety,closed_vs_open,ood_closed",
            "--quick",
            "--device",
            "cpu",
            "--out-json",
            str(out_compat),
            "--out-md",
            str(out_md),
        ]
    )
    report = json.loads(out_compat.read_text(encoding="utf-8"))
    md = out_md.read_text(encoding="utf-8")
    assert report["compat_load"] is True
    assert report["compat_load_stats"]["candidate"] == {"matched_cards": 16, "new_cards": 0, "dropped_cards": 0}
    assert report["dimensions"]["opening_tempo_health"]["games"] == 8
    assert fake_pool.stepped_paths
    assert "compat_load" in md and "matched=16" in md
