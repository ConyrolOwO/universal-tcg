"""Wave 2+3 工作台 `tcg_ui` 与 `tcg_ai` 跨层契约联调测试。

按模块边界规范（`test_boundaries.py`），凡同时引用 `tcg_ui` 与 `tcg_ai` 的跨层集成测试均置于本侧：
1. `MatchService.export_mistakes(...)` 导出的 JSONL → `error_miner.py` / `endgame_bank.py` 无缝消费；
2. `MatchService` 真实对局保存的 `full_replay` JSON → `human_calibration.py` 直接解析步时、可见性与胜负，
   并产出诚实 80% 熟练真人标定报表。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import tcg_ui.games.riftbound.backend.__main__ as main_mod
from tcg_ai.games.riftbound.evaluation.endgame_bank import (
    EndgameBankCurriculum,
    import_coach_payload,
)
from tcg_ai.games.riftbound.evaluation.error_miner import BlunderCategory
from tcg_ai.games.riftbound.evaluation.human_calibration import (
    SeenDeckIndex,
    evaluate_human_calibration,
    load_calibration_records,
    parse_calibration_record,
    render_human_calibration_markdown,
)
from tcg_ui.games.riftbound.backend.engine.actions import action_to_json


@pytest.fixture(scope="module")
def raw_bridge():
    """直接导入本机已安装的 `_tcg_ai_bridge` 扩展，避免只读 `current.json` 发版提交号阻塞离线联调。"""
    import _tcg_ai_bridge

    return _tcg_ai_bridge


def _play_to_finish(service, match, *, max_steps: int = 1500) -> int | None:
    """用原生战术教师推进真实对局至终局并返回真实胜者席位。"""
    for _ in range(max_steps):
        desc = match.session.describe()
        if desc.get("done"):
            winner = desc.get("winner_seat")
            return None if winner is None else int(winner)
        act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
        rec = match.session.apply((str(act[0]), act[1]))
        service._append_log(match, rec, desc, "快进", None, None)
    desc = match.session.describe()
    winner = desc.get("winner_seat")
    return None if winner is None else int(winner)


def test_service_export_mistakes_consumed_by_endgame_bank_and_error_miner(
    tmp_path: Path,
    raw_bridge,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`MatchService.export_mistakes` 导出的 JSONL 可被 `endgame_bank.py` 与 `error_miner.py` 无缝消费且严守零泄露。"""
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "wb"))
    monkeypatch.setattr(main_mod, "load_bridge", lambda _cfg: raw_bridge)
    service, jobs, _ = main_mod.build_service("127.0.0.1", 0, warmup=False, no_ai=False)
    try:
        view = service.create_match(
            {
                "mode": "pve",
                "human_seat": 0,
                "first_seat": 0,
                "auto_ai": False,
                "auto_pass": False,
                "xray": False,
                "force_visibility": "closed",
            }
        )
        mid = view["match_id"]
        match = service._get(mid)

        # 推进若干真实步骤，确保席位 0 与席位 1 均有真实历史决策记录。
        for _ in range(24):
            desc = match.session.describe()
            if desc.get("done"):
                break
            act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
            rec = match.session.apply((str(act[0]), act[1]))
            service._append_log(match, rec, desc, "对局", None, None)

        seat0_steps = [idx for idx, d in enumerate(match.session.decisions) if d.seat == 0 and idx > 0]
        seat1_steps = [idx for idx, d in enumerate(match.session.decisions) if d.seat == 1 and idx > 0]
        assert len(seat0_steps) >= 2 and len(seat1_steps) >= 1

        blunder_step, abstain_step = seat0_steps[0], seat0_steps[1]
        opp_step = seat1_steps[0]

        def _played_json(step_idx: int) -> dict:
            kind, payload = action_to_json(match.session.history[step_idx])
            return {"kind": kind, "payload": payload}

        blunder_played = _played_json(blunder_step)
        abstain_played = _played_json(abstain_step)
        opp_played = _played_json(opp_step)
        alt_best = {"kind": "option", "payload": 999}

        # 注入 3 条分析记录：授权席明确错题（-16 pp）、授权席窄差弃权（-1.0 pp）、对手席记录（严禁泄露）。
        match.analysis_history[blunder_step] = {
            "model_id": "v4_nemesis_v2_u13723",
            "viewer_seat": 0,
            "budget_id": "m1_deep",
            "effective_budget": "m1_deep",
            "public_winrate": 0.56,
            "sims": 64,
            "worlds": 4,
            "best_action": alt_best,
            "search": {"target_sims": 64, "completed_sims": 64, "worlds": 4},
            "top_candidates": [
                {
                    "candidate_index": 999,
                    "label_zh": "结束回合",
                    "prior": 0.55,
                    "visit_share": 0.70,
                    "q_mean": 0.64,
                    "q_std": 0.015,
                    "is_best": True,
                    "is_resource": False,
                    "worlds_visited": 4,
                    "action": alt_best,
                },
                {
                    "candidate_index": 0,
                    "label_zh": "打出单位：强行突进",
                    "prior": 0.30,
                    "visit_share": 0.25,
                    "q_mean": 0.48,
                    "q_std": 0.015,
                    "is_best": False,
                    "is_resource": False,
                    "worlds_visited": 4,
                    "action": blunder_played,
                },
            ],
        }
        match.analysis_history[abstain_step] = {
            "model_id": "v4_nemesis_v2_u13723",
            "viewer_seat": 0,
            "budget_id": "m1_standard",
            "effective_budget": "m1_standard",
            "public_winrate": 0.51,
            "sims": 16,
            "worlds": 2,
            "best_action": alt_best,
            "search": {"target_sims": 16, "completed_sims": 16, "worlds": 2},
            "top_candidates": [
                {
                    "candidate_index": 999,
                    "label_zh": "动作 A",
                    "prior": 0.51,
                    "visit_share": 0.52,
                    "q_mean": 0.52,
                    "q_std": 0.02,
                    "is_best": True,
                    "is_resource": False,
                    "worlds_visited": 2,
                    "action": alt_best,
                },
                {
                    "candidate_index": 0,
                    "label_zh": "动作 B",
                    "prior": 0.49,
                    "visit_share": 0.48,
                    "q_mean": 0.51,
                    "q_std": 0.02,
                    "is_best": False,
                    "is_resource": False,
                    "worlds_visited": 2,
                    "action": abstain_played,
                },
            ],
        }
        match.analysis_history[opp_step] = {
            "model_id": "v4_nemesis_v2_u13723",
            "viewer_seat": 1,
            "budget_id": "m1_deep",
            "effective_budget": "m1_deep",
            "public_winrate": 0.70,
            "sims": 64,
            "worlds": 4,
            "best_action": alt_best,
            "search": {"target_sims": 64, "completed_sims": 64, "worlds": 4},
            "top_candidates": [
                {
                    "candidate_index": 999,
                    "label_zh": "对手最优解",
                    "prior": 0.80,
                    "visit_share": 0.80,
                    "q_mean": 0.80,
                    "q_std": 0.01,
                    "is_best": True,
                    "is_resource": False,
                    "worlds_visited": 4,
                    "action": alt_best,
                },
                {
                    "candidate_index": 0,
                    "label_zh": "对手实走",
                    "prior": 0.20,
                    "visit_share": 0.20,
                    "q_mean": 0.50,
                    "q_std": 0.01,
                    "is_best": False,
                    "is_resource": False,
                    "worlds_visited": 4,
                    "action": opp_played,
                },
            ],
        }

        jsonl_path = tmp_path / "coach_mistakes.jsonl"
        exported = service.export_mistakes(
            mid,
            include_abstained=False,
            output_path=jsonl_path,
            series_id="ui_integration_series",
        )
        assert exported["count"] == 1
        assert exported["abstained_skipped"] == 1
        assert jsonl_path.is_file()

        lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == 1
        row = lines[0]
        assert row["schema"] == "riftbound.mistake_bank.v1"
        assert row["actor"] == 0 and row["step"] == blunder_step
        assert row["mistake_category"] in {cat.value for cat in BlunderCategory}

        # 验证含弃权审计的完整导出也能被 `endgame_bank.py` 准确识别并过滤弃权帧。
        exported_all = service.export_mistakes(mid, include_abstained=True, series_id="ui_integration_series")
        assert exported_all["count"] == 2
        assert all(item["actor"] == 0 for item in exported_all["records"])

        adapted = import_coach_payload(exported_all["records"])
        assert len(adapted) == 2
        trainable_adapted = [r for r in adapted if r.is_trainable_blunder]
        abstained_adapted = [r for r in adapted if r.abstained]
        assert len(trainable_adapted) == 1 and len(abstained_adapted) == 1
        assert trainable_adapted[0].seed == match.session.seed
        assert trainable_adapted[0].deck0 == match.deck_slugs[0]
        assert trainable_adapted[0].deck1 == match.deck_slugs[1]
        assert trainable_adapted[0].wp_gap == pytest.approx(0.16, abs=1e-4)
        assert trainable_adapted[0].extra["ui_best_action"] == alt_best
        assert trainable_adapted[0].extra["ui_played_action"] == blunder_played
        assert len(trainable_adapted[0].extra["ui_action_prefix"]) == blunder_step

        curriculum = EndgameBankCurriculum()
        receipt = curriculum.import_coach(lines)
        assert receipt["imported_total"] == 1
        assert receipt["abstained_skipped"] == 0
        assert receipt["trainable_added"] == 1
        assert receipt["bank_trainable_size"] == 1
        train_recs, holdout_recs = curriculum.split_train_holdout()
        assert len(train_recs) + len(holdout_recs) == 1
    finally:
        service.shutdown()
        jobs.shutdown()


def test_service_full_replay_parsed_by_human_calibration_honest_report(
    tmp_path: Path,
    raw_bridge,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """工作台真实对局的 `full_replay` JSON 应可直接被 `human_calibration.py` 准确解析并产出 80% 标定报表。"""
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "wb"))
    monkeypatch.setattr(main_mod, "load_bridge", lambda _cfg: raw_bridge)
    autosave_dir = tmp_path / "autosave_replays"
    service, jobs, _ = main_mod.build_service("127.0.0.1", 0, warmup=False, no_ai=False)
    try:
        expected_outcomes: dict[str, tuple[int, str, float]] = {}

        # 构造一对先后手平衡的真实 PvE 闭表盲测对局，人类至少提交 1 步以记录真实 think_ms。
        for first_seat in (0, 1):
            view = service.create_match(
                {
                    "mode": "pve",
                    "human_seat": 0,
                    "first_seat": first_seat,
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

            # 如当前行动席位为人类（席 0）则经由 submit_action 提交一步以记录真实 think_ms；
            # 若先手为 AI（席 1），先推进至人类首次行动再提交。
            for _ in range(16):
                desc = match.session.describe()
                if desc.get("done"):
                    break
                if int(desc["active_seat"]) == 0:
                    cur_view = service.view(match, "seat", 0)
                    time.sleep(0.015)
                    ballot = cur_view["ballot"]
                    kind = "set" if ballot["schema"]["kind"] == "Set" else "option"
                    payload_val = [] if kind == "set" else ballot["candidates"][0]["idx"]
                    service.submit_action(
                        mid,
                        {
                            "revision": cur_view["revision"],
                            "seat": 0,
                            "request_id": ballot["request_id"],
                            "kind": kind,
                            "payload": payload_val,
                        },
                    )
                    break
                act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
                rec = match.session.apply((str(act[0]), act[1]))
                service._append_log(match, rec, desc, "先手推进", None, None)

            winner_seat = _play_to_finish(service, match)
            assert match.session.describe().get("done") is True
            assert winner_seat in (0, 1)

            # 同时检验终局自动落盘文件与显式 export_replay 的导出结构一致。
            saved_file = autosave_dir / f"riftbound-{mid}.json"
            assert saved_file.is_file()
            exported = service.export_replay(mid, {"revision": match.revision, "authorize_full_replay": True})
            assert exported["scope"] == "full_replay"
            assert exported["force_visibility"] == "closed"
            assert len(exported["think_ms_by_step"]) >= 1

            ai_expected_seat = "second" if first_seat == 0 else "first"
            ai_expected_won = 1.0 if winner_seat == 1 else 0.0
            expected_outcomes[mid] = (winner_seat, ai_expected_seat, ai_expected_won)

        # 不提供 winner_seat 人工覆盖，验证真实 full_replay 能否直接被 human_calibration.py 准确解析胜负、步时与可见性。
        empty_seen = SeenDeckIndex()
        metadata_map = {
            mid: {"player_tier": "skilled", "deck_novelty": "unseen", "pair_id": "pair_ui_int_01"}
            for mid in expected_outcomes
        }
        records = load_calibration_records(
            [autosave_dir],
            metadata_map=metadata_map,
            seen_index=empty_seen,
        )
        assert len(records) == 2

        for rec in records:
            _winner, exp_seat, exp_won = expected_outcomes[rec.game_id]
            assert rec.visibility == "closed"
            assert rec.blind_mode is True
            assert rec.integrity_clean is True
            assert rec.aborted is False
            assert rec.ai_seat == exp_seat
            assert rec.think_time_sec is not None and rec.think_time_sec >= 0.0
            # 核心契约断言：完整终局回放必须携带真实胜负，绝不可因缺少 winner_seat 被静默误判为和局 0.5！
            assert rec.ai_won == exp_won, (
                f"full_replay {rec.game_id} expected ai_won={exp_won} (winner_seat={_winner}), "
                f"but human_calibration parsed ai_won={rec.ai_won}"
            )

        # 验证 server.py 附带的 calibration_meta 与 scope == "seat" 导出也可直连 human_calibration.py 零丢字段。
        sample_mid = next(iter(expected_outcomes))
        _, sample_seat, sample_won = expected_outcomes[sample_mid]
        sample_saved = json.loads((autosave_dir / f"riftbound-{sample_mid}.json").read_text(encoding="utf-8"))
        sample_saved["calibration_meta"] = {
            "match_id": sample_mid,
            "player_tier": "competitive",
            "pair_id": "pair_cal_meta_01",
        }
        rec_with_meta = parse_calibration_record(
            sample_saved,
            metadata_override={"deck_novelty": "unseen"},
            seen_index=empty_seen,
        )
        assert rec_with_meta.player_tier == "competitive"
        assert rec_with_meta.pair_id == "pair_cal_meta_01"
        assert rec_with_meta.ai_seat == sample_seat
        assert rec_with_meta.ai_won == sample_won
        assert rec_with_meta.human_deck_id == sample_saved["decks"][0]
        assert rec_with_meta.ai_deck_id == sample_saved["decks"][1]

        seat_export = service.export(sample_mid, seat=0)
        seat_export["calibration_meta"] = {
            "match_id": sample_mid,
            "player_tier": "competitive",
            "pair_id": "pair_seat_meta_01",
        }
        rec_seat = parse_calibration_record(
            seat_export,
            metadata_override={"deck_novelty": "unseen", "first_seat": sample_saved["session"]["first_seat"]},
            seen_index=empty_seen,
        )
        assert rec_seat.player_tier == "competitive"
        assert rec_seat.pair_id == "pair_seat_meta_01"
        assert rec_seat.ai_won == sample_won
        assert rec_seat.human_deck_id == sample_saved["decks"][0]
        # 闭表单席位导出严格脱敏对手构筑 ID（零泄露），仅完整复盘才保留双方 deck_id。
        assert rec_seat.ai_deck_id == ""

        report = evaluate_human_calibration(records, require_think_time_present=True)
        assert report["audit"]["valid_games"] == 2
        assert report["audit"]["excluded_games"] == 0
        assert report["overall"]["draws"] == 0
        cert = report["certification_80pct"]
        assert cert["primary_summary"]["complete_pairs"] == 1
        assert cert["primary_summary"]["seat_balanced"] is True
        assert cert["status"] == "IN_PROGRESS"
        md = render_human_calibration_markdown(report)
        assert "80%" in md and "闭表" in md
    finally:
        service.shutdown()
        jobs.shutdown()
