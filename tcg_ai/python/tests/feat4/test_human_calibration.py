"""P0 外部真人棋力标定套件（human_calibration.py）的纯 CPU 单元测试"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

import tcg_ai.games.riftbound.evaluation.human_calibration as hc


def _make_deck(deck_id: str, legend: str, champ: str, main_cards: list[tuple[str, int]]) -> dict[str, Any]:
    return {
        "deck_id": deck_id,
        "deck": {
            "game_id": "riftbound",
            "sections": {
                "legend": [{"card_id": legend, "count": 1}],
                "chosen_champion": [{"card_id": champ, "count": 1}],
                "main": [{"card_id": cid, "count": cnt} for cid, cnt in main_cards],
                "sideboard": [{"card_id": "riftbound:side-tech", "count": 2}],
            },
        },
    }


def test_canonical_mainboard_signature_and_seen_deck_anti_mislabeling(tmp_path: Path):
    """主牌组签名对牌序/文件名/备牌不变，能精准拦截把训练构筑误标为 unseen 的记录"""
    trained_dir = tmp_path / "trained_decks"
    trained_dir.mkdir()
    d_train = _make_deck(
        "budapest-04",
        "riftbound:blade-dancer",
        "riftbound:irelia-fervent",
        [("riftbound:defy", 3), ("riftbound:scuttle-crab", 3)],
    )
    (trained_dir / "budapest-04.json").write_text(json.dumps(d_train), encoding="utf-8")

    # 换名、换牌序、改备牌，但主牌与传奇/英雄完全相同 -> 必须产出相同签名并识别为 seen。
    d_renamed_clone = {
        "deck_id": "my_secret_custom_deck",
        "deck": {
            "game_id": "riftbound",
            "sections": {
                "legend": [{"card_id": "riftbound:blade-dancer", "count": 1}],
                "chosen_champion": [{"card_id": "riftbound:irelia-fervent", "count": 1}],
                "main": [{"card_id": "riftbound:scuttle-crab", "count": 3}, {"card_id": "riftbound:defy", "count": 3}],
                "sideboard": [{"card_id": "riftbound:other-side", "count": 3}],
            },
        },
    }
    d_truly_novel = _make_deck(
        "novel_homebrew",
        "riftbound:blade-dancer",
        "riftbound:irelia-fervent",
        [("riftbound:defy", 2), ("riftbound:en-garde", 3), ("riftbound:gust", 1)],
    )
    assert hc.canonical_mainboard_signature(d_train) == hc.canonical_mainboard_signature(d_renamed_clone)
    assert hc.canonical_mainboard_signature(d_train) != hc.canonical_mainboard_signature(d_truly_novel)

    idx = hc.SeenDeckIndex.from_dirs([trained_dir])
    assert idx.total_decks == 1 and idx.unique_mainboard_signatures == 1
    assert idx.classify(deck_obj=d_renamed_clone)[0] == "seen"
    assert idx.classify(deck_obj=d_truly_novel)[0] == "unseen"

    # 故意误标为 unseen 的克隆构筑必须被纠正为 seen 且记录审计标记。
    rec_mis = hc.parse_calibration_record(
        {
            "game_id": "g_mis",
            "pair_id": "p1",
            "player_tier": "skilled",
            "deck_novelty": "unseen",
            "visibility": "closed",
            "ai_seat": "first",
            "outcome": "W",
            "think_time_sec": 30.0,
            "human_deck": d_renamed_clone,
        },
        seen_index=idx,
    )
    assert rec_mis.declared_deck_novelty == "unseen"
    assert rec_mis.effective_deck_novelty == "seen"
    assert "mislabeled_unseen_matched_training_deck" in rec_mis.audit_flags

    rec_novel = hc.parse_calibration_record(
        {
            "game_id": "g_nov",
            "pair_id": "p2",
            "player_tier": "skilled",
            "visibility": "closed",
            "ai_seat": "first",
            "outcome": "W",
            "think_time_sec": 25.0,
            "human_deck": d_truly_novel,
        },
        seen_index=idx,
    )
    assert rec_novel.effective_deck_novelty == "unseen"
    assert not rec_novel.audit_flags


def test_workbench_full_replay_ingestion_and_integrity_filters(tmp_path: Path):
    """验证直接解析工作台 `full_replay` 自动落盘格式，并过滤超时/X-Ray/异常中断局"""
    replay_ok = {
        "scope": "full_replay",
        "match_id": "m_ok_01",
        "mode": "pve",
        "decks": ["custom_human", "custom_ai"],
        "seats": [
            {"agent": "human", "budget": "default"},
            {"agent": "v4_nemesis_v2_u13723", "budget": "m1_standard"},
        ],
        "blind_mode": True,
        "force_visibility": "closed",
        "integrity_flags": {"xray_ever_enabled": False, "coach_count": 0, "preview_count": 0},
        "think_ms_by_step": [
            {"step": 1, "seat": 0, "think_ms": 12000},
            {"step": 2, "seat": 1, "think_ms": 1500},
            {"step": 3, "seat": 0, "think_ms": 28000},
        ],
        "session": {"seed": "12345", "first_seat": 1},
    }
    replay_xray = dict(
        replay_ok,
        match_id="m_xray_02",
        integrity_flags={"xray_ever_enabled": True, "coach_count": 0, "preview_count": 0},
    )
    replay_timeout = dict(
        replay_ok,
        match_id="m_timeout_03",
        think_ms_by_step=[{"step": 1, "seat": 0, "think_ms": 240_000}],
    )
    (tmp_path / "m_ok_01.json").write_text(json.dumps(replay_ok), encoding="utf-8")
    (tmp_path / "m_xray_02.json").write_text(json.dumps(replay_xray), encoding="utf-8")
    (tmp_path / "m_timeout_03.json").write_text(json.dumps(replay_timeout), encoding="utf-8")

    sidecar = tmp_path / "meta.jsonl"
    sidecar.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "match_id": "m_ok_01",
                    "player_id": "p_alice",
                    "player_tier": "skilled",
                    "deck_novelty": "unseen",
                    "pair_id": "pair_A",
                    "winner_seat": 1,
                },
                {
                    "match_id": "m_xray_02",
                    "player_tier": "skilled",
                    "deck_novelty": "unseen",
                    "winner_seat": 1,
                },
                {
                    "match_id": "m_timeout_03",
                    "player_tier": "skilled",
                    "deck_novelty": "unseen",
                    "winner_seat": 1,
                },
            )
        ),
        encoding="utf-8",
    )

    meta_map = hc.load_metadata_sidecar(sidecar)
    recs = hc.load_calibration_records(
        [tmp_path / "m_ok_01.json", tmp_path / "m_xray_02.json", tmp_path / "m_timeout_03.json"],
        metadata_map=meta_map,
    )
    assert len(recs) == 3
    ok = next(r for r in recs if r.game_id == "m_ok_01")
    # AI 在席位 1 且 first_seat == 1 -> AI 先手；人类最大思考 28s。
    assert ok.ai_seat == "first"
    assert ok.ai_won == 1.0
    assert math.isclose(ok.think_time_sec or 0.0, 28.0, abs_tol=1e-6)
    assert math.isclose(ok.mean_step_think_sec or 0.0, 20.0, abs_tol=1e-6)
    assert ok.ai_model_id == "v4_nemesis_v2_u13723"

    report = hc.evaluate_human_calibration(recs, max_think_time_sec=180.0, bootstrap_reps=200)
    assert report["audit"]["valid_games"] == 1
    assert report["audit"]["excluded_games"] == 2
    assert report["audit"]["integrity_violations"] == 1
    assert report["audit"]["think_time_violations"] == 1


def test_sprt_and_honest_80pct_certification_gates():
    """验证 Wald SPRT 数学边界、精确二项 p 值、120 局 93 胜门槛与先后手失衡拦截"""
    # 1) SPRT 数学边界：0 局 -> CONTINUE；高胜率 90/100 -> ACCEPT_H1；低胜率 40/100 -> REJECT_H1。
    s0 = hc.compute_sprt_status(0, 0)
    assert s0["decision"] == "CONTINUE"
    assert s0["expected_remaining_games_under_h1"] > 0

    s_pass = hc.compute_sprt_status(90, 100)
    assert s_pass["decision"] == "ACCEPT_H1"
    assert s_pass["expected_remaining_games_under_h1"] == 0
    assert s_pass["exact_pvalue_vs_p0"] < 0.001

    s_fail = hc.compute_sprt_status(50, 100)
    assert s_fail["decision"] == "REJECT_H1"
    assert s_fail["expected_remaining_games_at_current_rate"] is None

    # 2) 120 局（60 对）精确 93 胜 -> CERTIFIED_PASS；92 胜 -> CERTIFIED_FAIL。
    def _build_paired_records(total_pairs: int, total_wins: int) -> list[hc.HumanGameRecord]:
        out: list[hc.HumanGameRecord] = []
        wins_left = total_wins
        for p_idx in range(total_pairs):
            for seat in ("first", "second"):
                outcome = "W" if wins_left > 0 else "L"
                if wins_left > 0:
                    wins_left -= 1
                out.append(
                    hc.parse_calibration_record(
                        {
                            "game_id": f"g_{p_idx}_{seat}",
                            "pair_id": f"pair_{p_idx:03d}",
                            "ai_model_id": "v4_nemesis_v2_u13723",
                            "player_tier": "skilled",
                            "deck_novelty": "unseen",
                            "visibility": "closed",
                            "ai_seat": seat,
                            "outcome": outcome,
                            "think_time_sec": 30.0,
                        }
                    )
                )
        return out

    rep_93 = hc.evaluate_human_calibration(_build_paired_records(60, 93), bootstrap_reps=500)
    cert_93 = rep_93["certification_80pct"]
    assert cert_93["status"] == "CERTIFIED_PASS"
    assert cert_93["primary_summary"]["games"] == 120
    assert cert_93["primary_summary"]["wins"] == 93
    assert cert_93["primary_summary"]["seat_balanced"] is True
    assert cert_93["primary_summary"]["paired_bootstrap_ci95"] is not None
    assert len(rep_93["tcg_relo_pairs"]["skilled"]["v4_nemesis_v2_u13723"]) == 60

    rep_92 = hc.evaluate_human_calibration(_build_paired_records(60, 92), bootstrap_reps=500)
    assert rep_92["certification_80pct"]["status"] == "CERTIFIED_FAIL"

    # 3) 先后手失衡（全先手未配对）必须阻塞认证，不得宣布通过。
    unbalanced = [
        hc.parse_calibration_record(
            {
                "game_id": f"ub_{i}",
                "player_tier": "skilled",
                "deck_novelty": "unseen",
                "visibility": "closed",
                "ai_seat": "first",
                "outcome": "W",
                "think_time_sec": 20.0,
            }
        )
        for i in range(60)
    ]
    rep_ub = hc.evaluate_human_calibration(unbalanced, bootstrap_reps=200)
    assert rep_ub["certification_80pct"]["status"] == "BLOCKED_SEAT_IMBALANCE"


def test_cli_init_template_and_smoke_markdown(tmp_path: Path):
    """验证 `--init-template` 空白登记表生成与 `--smoke` 离线演练及 JSON/Markdown 导出"""
    tpl_path = tmp_path / "template.json"
    hc.main(["--init-template", str(tpl_path)])
    tpl = json.loads(tpl_path.read_text(encoding="utf-8"))
    assert tpl["schema"] == hc.HUMAN_CALIBRATION_SCHEMA
    assert len(tpl["records"]) == 2
    # 模板示例本身必须能被直接重新解析并通过评估。
    tpl_recs = hc.load_calibration_records([tpl_path])
    assert len(tpl_recs) == 2

    out_json = tmp_path / "smoke_report.json"
    out_md = tmp_path / "smoke_report.md"
    hc.main(["--smoke", "--out-json", str(out_json), "--out-md", str(out_md)])
    report = json.loads(out_json.read_text(encoding="utf-8"))
    md = out_md.read_text(encoding="utf-8")
    assert report["schema"] == hc.HUMAN_CALIBRATION_SCHEMA
    assert report["certification_80pct"]["primary_summary"]["games"] == 60
    assert report["certification_80pct"]["primary_summary"]["seat_balanced"] is True
    assert "80% 熟练真人诚实认证进度与 SPRT 判定" in md
    assert "熟练玩家 2×2 因子矩阵" in md
    assert "四维边际分层" in md

    with pytest.raises(ValueError, match="--inputs"):
        hc.main([])


def test_seen_deck_index_on_real_tournament_pool():
    """在仓内真实 36 套赛事构筑目录上验证规范化主牌组签名索引与未见 OOD 区分"""
    from tcg_ai.common.evaluation.eval_common import DECKS

    idx = hc.SeenDeckIndex.from_dirs([DECKS])
    assert idx.total_decks == 36
    assert idx.unique_mainboard_signatures >= 30
    sample_deck = json.loads((DECKS / "budapest-04.json").read_text(encoding="utf-8"))
    # 即使去掉 deck_id 仅凭主牌组仍被精准识破为训练见过。
    clone = {"deck": sample_deck["deck"]}
    assert idx.classify(deck_obj=clone)[0] == "seen"
    novel = _make_deck(
        "homebrew_unseen",
        "riftbound:blade-dancer",
        "riftbound:irelia-fervent",
        [("riftbound:en-garde", 3)],
    )
    assert idx.classify(deck_obj=novel)[0] == "unseen"


def test_seat_scope_nested_agent_deck_and_calibration_meta_precedence():
    """验证 `scope == 'seat'` 嵌套 `seats[i].agent`/`deck` 解析与 `calibration_meta` 优先级"""
    seat_export = {
        "scope": "seat",
        "match_id": "m_seat_01",
        "mode": "pve",
        "done": True,
        "winner_seat": 1,
        "force_visibility": "closed",
        "blind_mode": True,
        "seats": [
            {
                "seat": 0,
                "name": "你",
                "agent": {"id": "human", "name": "人类", "family": "human", "budget": "default"},
                "deck": {"id": "custom_human_slug", "name": "自构套牌"},
            },
            {
                "seat": 1,
                "name": "Nemesis V2",
                "agent": {"id": "v4_nemesis_v2_u13723", "name": "Nemesis V2", "family": "feat4", "budget": "m1_deep"},
                "deck": {"id": "budapest-04", "name": "布达佩斯4"},
            },
        ],
        "log": [{"step": 1, "seat": 0, "think_ms": 15000}],
        "calibration_meta": {
            "match_id": "m_seat_01",
            "player_tier": "competitive",
            "pair_id": "pair_cal_01",
        },
    }

    # 1) calibration_meta 透传的 player_tier / pair_id 不被吞掉，且嵌套 agent / deck 正确解析。
    rec = hc.parse_calibration_record(
        seat_export,
        metadata_override={"deck_novelty": "unseen", "first_seat": 0},
    )
    assert rec.player_tier == "competitive"
    assert rec.pair_id == "pair_cal_01"
    assert rec.ai_model_id == "v4_nemesis_v2_u13723"
    assert rec.ai_budget == "m1_deep"
    assert rec.ai_seat == "second"
    assert rec.ai_won == 1.0
    assert rec.human_deck_id == "custom_human_slug"
    assert rec.ai_deck_id == "budapest-04"
    assert math.isclose(rec.think_time_sec or 0.0, 15.0, abs_tol=1e-6)

    # 2) 验证合并优先级：metadata_override > 顶层字段 > calibration_meta。
    seat_with_top = dict(seat_export, player_tier="casual", pair_id="top_pair")
    rec_top = hc.parse_calibration_record(seat_with_top, metadata_override={"deck_novelty": "unseen"})
    assert rec_top.player_tier == "casual" and rec_top.pair_id == "top_pair"

    rec_override = hc.parse_calibration_record(
        seat_with_top,
        metadata_override={"deck_novelty": "unseen", "player_tier": "skilled", "pair_id": "override_pair"},
    )
    assert rec_override.player_tier == "skilled" and rec_override.pair_id == "override_pair"
