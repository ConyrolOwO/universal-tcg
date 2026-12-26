"""AI Coach 多候选对照、不确定度主动弃权与 Wave 2A 错题导出回归测试。"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from tcg_ai.games.riftbound.evaluation.error_miner import BlunderCategory
from tcg_ui.games.riftbound.backend.coach_advisor import (
    MISTAKE_CATEGORY_ZH,
    VERDICT_CLEAR_BEST,
    VERDICT_SLIGHT_EDGE,
    VERDICT_UNCERTAIN_ABSTAIN,
    advise_position,
    attach_optional_cot_card,
    build_mistake_record,
    clear_cot_adapter_cache,
    export_mistakes_jsonl,
    screen_mistake_category,
)


def _cand(
    idx: int,
    label: str,
    *,
    prior: float = 0.3,
    q_mean: float | None = None,
    q_std: float | None = 0.02,
    visit_share: float = 0.3,
    is_best: bool = False,
    worlds_visited: int = 4,
    review_q: float | None = None,
    review_world_q: list[float | None] | None = None,
) -> dict:
    row = {
        "candidate_index": idx,
        "label_zh": label,
        "prior": prior,
        "visit_share": visit_share,
        "q_mean": q_mean,
        "q_std": q_std,
        "is_best": is_best,
        "is_resource": False,
        "worlds_visited": worlds_visited,
        "action": {"kind": "option", "payload": idx},
    }
    if review_q is not None:
        row["review_q"] = review_q
    if review_world_q is not None:
        row["review_world_q"] = review_world_q
    return row


def test_parallel_winrate_summary_clear_best_and_slight_edge() -> None:
    """清晰优势输出 clear_best 并生成并列胜率对照，温和优势输出 slight_edge。"""
    clear_analysis = {
        "model_id": "v4_nemesis_v2_u13723",
        "budget_id": "m1_deep",
        "effective_budget": "m1_deep",
        "public_winrate": 0.54,
        "sims": 64,
        "worlds": 4,
        "best_action": {"kind": "option", "payload": 0},
        "search": {"target_sims": 64, "completed_sims": 64, "worlds": 4},
        "top_candidates": [
            _cand(0, "打出：风暴斩", prior=0.45, q_mean=0.58, q_std=0.015, is_best=True),
            _cand(1, "移动：先锋卫士 -> 战场 A", prior=0.30, q_mean=0.51, q_std=0.015),
            _cand(2, "结束回合", prior=0.25, q_mean=0.47, q_std=0.02),
        ],
    }
    adv = advise_position(clear_analysis, played_action={"kind": "option", "payload": 2})
    assert adv["verdict"] == VERDICT_CLEAR_BEST
    assert adv["abstained"] is False
    assert "58.0%" in adv["summary_zh"] and "51.0%" in adv["summary_zh"] and "47.0%" in adv["summary_zh"]
    assert adv["wp_gap_pp"] == pytest.approx(7.0)
    assert adv["played_delta_wp_pp"] == pytest.approx(11.0)
    assert adv["mistake_eligible"] is True
    assert adv["mistake_category"] == BlunderCategory.BAD_RETREAT_OR_CONCEDE.value
    assert adv["severity"] == "inaccuracy"

    # 3.5 pp 优势、4 世界低方差 -> slight_edge。
    slight_analysis = {
        **clear_analysis,
        "top_candidates": [
            _cand(0, "打出：风暴斩", prior=0.45, q_mean=0.555, q_std=0.01, is_best=True),
            _cand(1, "移动：先锋卫士 -> 战场 A", prior=0.35, q_mean=0.520, q_std=0.01),
        ],
    }
    adv_slight = advise_position(slight_analysis)
    assert adv_slight["verdict"] == VERDICT_SLIGHT_EDGE
    assert adv_slight["abstained"] is False


def test_multiple_protection_abstention_triggers() -> None:
    """验证全部不确定度弃权保护：低世界窄差、闭表未见传奇、配对 CI 跨零/反转、高方差、超时与纯网高熵。"""
    # 1. 胜率差 < 2.5 pp 且世界数 < 4。
    low_worlds = advise_position(
        {
            "sims": 16,
            "worlds": 2,
            "search": {"worlds": 2, "target_sims": 16, "completed_sims": 16},
            "top_candidates": [
                _cand(0, "动作 A", q_mean=0.540, q_std=0.01, is_best=True, worlds_visited=2),
                _cand(1, "动作 B", q_mean=0.520, q_std=0.01, worlds_visited=2),
            ],
        }
    )
    assert low_worlds["verdict"] == VERDICT_UNCERTAIN_ABSTAIN
    assert low_worlds["abstained"] is True
    assert "close_margin_low_worlds" in low_worlds["abstain_reasons"]

    # 2. 闭表未见传奇且胜率差 < 2.5 pp（即便 worlds=4 仍须保守弃权）。
    unseen_closed = advise_position(
        {
            "sims": 64,
            "worlds": 4,
            "search": {"worlds": 4, "closed_posterior": {"unseen_legend": True}},
            "top_candidates": [
                _cand(0, "动作 A", q_mean=0.540, q_std=0.01, is_best=True, worlds_visited=4),
                _cand(1, "动作 B", q_mean=0.520, q_std=0.01, worlds_visited=4),
            ],
        }
    )
    assert unseen_closed["abstained"] is True
    assert "closed_unseen_legend_margin" in unseen_closed["abstain_reasons"]

    # 3. 配对世界复核：跨暗手世界频繁反转导致置信区间跨零。
    paired_flip = advise_position(
        {
            "sims": 128,
            "worlds": 4,
            "search": {"worlds": 4, "reviewed": True},
            "top_candidates": [
                _cand(
                    0,
                    "激进出牌",
                    q_mean=0.60,
                    review_q=0.575,
                    review_world_q=[0.80, 0.80, 0.35, 0.35],
                    is_best=True,
                ),
                _cand(
                    1,
                    "留费让过",
                    q_mean=0.52,
                    review_q=0.500,
                    review_world_q=[0.40, 0.40, 0.60, 0.60],
                ),
            ],
        },
        played_action={"kind": "option", "payload": 1},
    )
    assert paired_flip["abstained"] is True
    assert "paired_ci_overlap" in paired_flip["abstain_reasons"]
    assert "paired_flip_sensitive" in paired_flip["abstain_reasons"]
    # 触发弃权时绝不可误标为错题。
    assert paired_flip["mistake_eligible"] is False

    # 4. 边际多世界方差过大导致重叠。
    high_var = advise_position(
        {
            "sims": 64,
            "worlds": 4,
            "search": {"worlds": 4},
            "top_candidates": [
                _cand(0, "动作 A", q_mean=0.56, q_std=0.30, is_best=True, worlds_visited=4),
                _cand(1, "动作 B", q_mean=0.51, q_std=0.28, worlds_visited=4),
            ],
        }
    )
    assert high_var["abstained"] is True
    assert "high_world_variance" in high_var["abstain_reasons"]

    # 5. 超时未完成一半目标模拟。
    timed_out = advise_position(
        {
            "sims": 10,
            "worlds": 4,
            "search": {"worlds": 4, "timed_out": True, "target_sims": 64, "completed_sims": 10},
            "top_candidates": [
                _cand(0, "动作 A", q_mean=0.65, q_std=0.01, is_best=True),
                _cand(1, "动作 B", q_mean=0.50, q_std=0.01),
            ],
        }
    )
    assert timed_out["abstained"] is True
    assert "incomplete_search" in timed_out["abstain_reasons"]

    # 6. 纯网直选高熵接近先验 -> 主动弃权。
    pure_net = advise_position(
        {
            "sims": 0,
            "worlds": 0,
            "effective_budget": "step_greedy",
            "top_candidates": [
                _cand(0, "动作 A", prior=0.36, q_mean=None, is_best=True),
                _cand(1, "动作 B", prior=0.33, q_mean=None),
                _cand(2, "动作 C", prior=0.31, q_mean=None),
            ],
        }
    )
    assert pure_net["verdict"] == VERDICT_UNCERTAIN_ABSTAIN
    assert "pure_net_high_entropy" in pure_net["abstain_reasons"]


def test_eight_category_mistake_screening_matches_error_miner_schema() -> None:
    """验证 8 类错题初筛标签与 Wave 2A `BlunderCategory` 枚举逐项严格一致。"""
    assert set(MISTAKE_CATEGORY_ZH) == {cat.value for cat in BlunderCategory}

    cases = [
        # ⑦ 起手调度
        (
            _cand(0, "换牌 [0, 2]", q_mean=0.60, is_best=True),
            _cand(1, "不换牌", q_mean=0.48),
            0.12,
            {"turn": 0, "window": "Mulligan", "phase": "Mulligan"},
            BlunderCategory.MULLIGAN_ERROR.value,
        ),
        # ①a 直接斩杀
        (
            _cand(0, "移动：主力 -> 战场 A", q_mean=0.96, is_best=True),
            _cand(1, "结束回合", q_mean=0.55),
            0.41,
            {"turn": 7, "window": "Main", "scores": [7, 6], "win_target": 8, "viewer_seat": 0},
            BlunderCategory.MISSED_LETHAL_DIRECT.value,
        ),
        # ①b 组合斩杀
        (
            _cand(0, "打出：组合启动", q_mean=0.84, is_best=True),
            _cand(1, "打出：过牌", q_mean=0.60),
            0.24,
            {"turn": 7, "window": "Main", "scores": [6, 5], "win_target": 8, "viewer_seat": 0},
            BlunderCategory.MISSED_LETHAL_COMBO.value,
        ),
        # ② 未防对手斩杀
        (
            _cand(0, "打出：解场法术", q_mean=0.58, is_best=True),
            _cand(1, "让过", q_mean=0.25),
            0.33,
            {"turn": 8, "window": "Main", "scores": [4, 7], "win_target": 8, "viewer_seat": 0},
            BlunderCategory.UNDEFENDED_OPP_LETHAL.value,
        ),
        # ⑤ 交锋/连锁响应失误
        (
            _cand(0, "打出：反制风墙", q_mean=0.65, is_best=True),
            _cand(1, "让过", q_mean=0.45),
            0.20,
            {"turn": 5, "window": "SpellPriority", "scores": [3, 3], "viewer_seat": 0},
            BlunderCategory.MANA_OR_COUNTER_MISPLAY.value,
        ),
        # ⑥ 组合技 / 目标 / 排序次序错误
        (
            _cand(0, "分配伤害 (3, 1)", q_mean=0.64, is_best=True),
            _cand(1, "分配伤害 (2, 2)", q_mean=0.50),
            0.14,
            {"turn": 5, "window": "Combat", "choice_schema": {"kind": "Allocate"}, "scores": [3, 3], "viewer_seat": 0},
            BlunderCategory.COMBO_ORDER_ERROR.value,
        ),
        # ③ 战场过度投入
        (
            _cand(0, "结束回合", q_mean=0.62, is_best=True),
            _cand(1, "移动：单位 -> 战场 B", q_mean=0.48),
            0.14,
            {"turn": 4, "window": "Main", "scores": [2, 2], "viewer_seat": 0},
            BlunderCategory.BATTLEFIELD_OVERCOMMIT.value,
        ),
        # ④ 错误撤退/过早放弃
        (
            _cand(0, "移动：单位 -> 战场 A", q_mean=0.64, is_best=True),
            _cand(1, "结束回合", q_mean=0.50),
            0.14,
            {"turn": 4, "window": "Main", "scores": [2, 2], "viewer_seat": 0},
            BlunderCategory.BAD_RETREAT_OR_CONCEDE.value,
        ),
        # ⑧ 跨回合资源/节奏规划
        (
            _cand(0, "打出：长期续航装备", q_mean=0.61, is_best=True),
            _cand(1, "打出：低效单卡", q_mean=0.50),
            0.11,
            {"turn": 4, "window": "Main", "scores": [2, 2], "viewer_seat": 0},
            BlunderCategory.CROSS_TURN_RESOURCE_ERROR.value,
        ),
    ]
    for best, played, gap, desc, expected_cat in cases:
        cat, sev = screen_mistake_category(best_candidate=best, played_candidate=played, delta_wp=gap, desc=desc)
        assert cat == expected_cat
        assert sev in ("inaccuracy", "mistake", "blunder")


def test_build_and_export_mistakes_jsonl_atomic(tmp_path: Path) -> None:
    """验证标准错题记录构造、弃权自动过滤与 JSONL 原子落盘。"""
    analysis = {
        "model_id": "v4_nemesis_v2_u13723",
        "effective_budget": "m1_deep",
        "public_winrate": 0.52,
        "worlds": 4,
        "sims": 64,
        "best_action": {"kind": "option", "payload": 0},
        "search": {"worlds": 4, "completed_sims": 64},
        "top_candidates": [
            _cand(0, "打出：关键反制", q_mean=0.66, q_std=0.015, is_best=True),
            _cand(1, "让过", q_mean=0.46, q_std=0.015),
        ],
    }
    desc = {"turn": 5, "window": "SpellPriority", "scores": [4, 4], "viewer_seat": 0}
    played = {"kind": "option", "payload": 1}
    advisor = advise_position(analysis, played_action=played, desc=desc)
    assert advisor["mistake_eligible"] is True

    rec = build_mistake_record(
        match_id="m_test_01",
        pack_sha256="a" * 64,
        decks=["deck_a", "deck_b"],
        seed=2**62 + 7,
        first_seat=0,
        step=12,
        turn=5,
        actor=0,
        analysis_data=analysis,
        advisor=advisor,
        played_action=played,
        action_prefix=[{"kind": "set", "payload": []}, {"kind": "option", "payload": 0}],
        desc=desc,
        series_id="series_01",
    )
    assert rec is not None
    assert rec["schema"] == "riftbound.mistake_bank.v1"
    assert rec["seed"] == str(2**62 + 7)
    assert rec["mistake_category"] == BlunderCategory.MANA_OR_COUNTER_MISPLAY.value
    assert rec["severity"] == "mistake"
    assert rec["abstained"] is False
    assert rec["wp_gap"] == pytest.approx(0.20)
    assert len(rec["action_prefix"]) == 2

    out_file = tmp_path / "mistakes" / "bank.jsonl"
    jsonl_text = export_mistakes_jsonl([rec], output_path=out_file)
    assert out_file.is_file()
    loaded = [json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(loaded) == 1 and loaded[0]["game_id"] == "m_test_01"
    assert jsonl_text == out_file.read_text(encoding="utf-8")


def test_service_attaches_coach_advisor_and_exports_mistakes(tmp_path: Path, monkeypatch) -> None:
    """端到端核验 MatchService 复盘分析自动附带 coach_advisor，且 export_mistakes 仅导出本席合格错题。"""
    import _tcg_ai_bridge

    import tcg_ui.games.riftbound.backend.__main__ as main_mod
    from tcg_ui.games.riftbound.backend.engine.actions import action_to_json

    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "wb"))
    monkeypatch.setattr(main_mod, "load_bridge", lambda _cfg: _tcg_ai_bridge)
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
            }
        )
        mid = view["match_id"]
        match = service._get(mid)
        for _ in range(12):
            desc = match.session.describe()
            if desc.get("done"):
                break
            act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
            rec = match.session.apply((str(act[0]), act[1]))
            service._append_log(match, rec, desc, "快进", None, None)

        # 找到 3 个 seat 0 步（模拟：1 个明确错题 >=8pp、1 个弃权帧）和 1 个 seat 1 步（严禁被导出）。
        seat0_steps = [i for i, d in enumerate(match.session.decisions) if d.seat == 0]
        seat1_steps = [i for i, d in enumerate(match.session.decisions) if d.seat == 1]
        assert len(seat0_steps) >= 2 and len(seat1_steps) >= 1

        s_blunder, s_abstain = seat0_steps[0], seat0_steps[1]
        s_opp = seat1_steps[0]
        k0, p0 = action_to_json(match.session.history[s_blunder])
        k1, p1 = action_to_json(match.session.history[s_abstain])
        alt_payload = (int(p0) + 1) if k0 == "option" else [0]
        alt_action = {"kind": k0, "payload": alt_payload}

        # 注入合成的已分析历史记录测试过滤与零泄露。
        match.analysis_history[s_blunder] = {
            "step": s_blunder,
            "model_id": "v4_nemesis_v2_u13723",
            "viewer_seat": 0,
            "effective_budget": "m1_deep",
            "public_winrate": 0.55,
            "worlds": 4,
            "sims": 64,
            "belief": [],
            "best_action": alt_action,
            "search": {"worlds": 4, "completed_sims": 64},
            "top_candidates": [
                {
                    "candidate_index": 99,
                    "label_zh": "打出：更优斩杀",
                    "prior": 0.55,
                    "visit_share": 0.7,
                    "q_mean": 0.68,
                    "q_std": 0.015,
                    "is_best": True,
                    "is_resource": False,
                    "worlds_visited": 4,
                    "action": alt_action,
                },
                {
                    "candidate_index": 0,
                    "label_zh": "让过",
                    "prior": 0.25,
                    "visit_share": 0.3,
                    "q_mean": 0.50,
                    "q_std": 0.015,
                    "is_best": False,
                    "is_resource": False,
                    "worlds_visited": 4,
                    "action": {"kind": k0, "payload": p0},
                },
            ],
        }
        match.analysis_history[s_abstain] = {
            "step": s_abstain,
            "model_id": "v4_nemesis_v2_u13723",
            "viewer_seat": 0,
            "effective_budget": "m1_standard",
            "public_winrate": 0.50,
            "worlds": 2,
            "sims": 16,
            "belief": [],
            "best_action": {"kind": k1, "payload": p1},
            "search": {"worlds": 2, "completed_sims": 16},
            "top_candidates": [
                _cand(0, "动作 A", q_mean=0.52, q_std=0.02, is_best=True, worlds_visited=2),
                _cand(1, "动作 B", q_mean=0.51, q_std=0.02, worlds_visited=2),
            ],
        }
        # 对手席位的分析绝不能出现在 viewer=0 的错题导出里。
        match.analysis_history[s_opp] = {
            **match.analysis_history[s_blunder],
            "step": s_opp,
            "viewer_seat": 1,
        }

        out_jsonl = tmp_path / "exported_mistakes.jsonl"
        exported = service.export_mistakes(mid, output_path=out_jsonl)
        assert exported["count"] == 1
        assert exported["abstained_skipped"] == 1
        assert exported["records"][0]["step"] == s_blunder
        assert exported["records"][0]["actor"] == 0
        assert exported["records"][0]["wp_gap_pp"] == pytest.approx(18.0)
        assert out_jsonl.is_file()

        # 推进至 seat 0 行动窗口，确保真实 request_analysis 路径每次都实测挂载 coach_advisor 字段。
        for _ in range(32):
            desc_now = match.session.describe()
            if desc_now.get("done") or int(desc_now["active_seat"]) == 0:
                break
            act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
            rec = match.session.apply((str(act[0]), act[1]))
            service._append_log(match, rec, desc_now, "快进", None, None)

        desc_now = match.session.describe()
        assert not desc_now.get("done") and int(desc_now["active_seat"]) == 0
        job_info = service.request_analysis(mid, {"revision": match.revision, "budget": "step_greedy"})
        for _ in range(200):
            job = jobs.get(job_info["id"])
            if job and job.status not in ("running", "queued"):
                break
            time.sleep(0.05)
        job = jobs.get(job_info["id"])
        assert job is not None and job.status == "succeeded"
        assert match.last_analysis is not None
        advisor_out = match.last_analysis.get("coach_advisor")
        assert isinstance(advisor_out, dict)
        assert advisor_out["verdict"] in (VERDICT_CLEAR_BEST, VERDICT_SLIGHT_EDGE, VERDICT_UNCERTAIN_ABSTAIN)
        assert isinstance(advisor_out["summary_zh"], str) and advisor_out["summary_zh"]
        # 未配置 cot_adapter_path 时保持零开销，不额外挂载 cot_coach_card。
        assert "cot_coach_card" not in match.last_analysis
    finally:
        service.shutdown()
        jobs.shutdown()


def _assert_valid_cot_coach_card(card: dict) -> None:
    """核验卡片字段与前端 CoachDrawer.tsx::CoTCoachCardView 契约逐项对齐且无 NaN。"""
    assert card["schema_version"] == "riftbound.cot_coach_card.v1"
    assert card["verdict"] in ("high_alert_branch", "tactical_plan", "uncertain_abstain")
    assert isinstance(card["uncertainty_abstained"], bool)
    assert isinstance(card["abstention_reasons"], list)
    assert isinstance(card["headline_zh"], str) and card["headline_zh"]
    assert isinstance(card["gate_active"], bool)
    assert isinstance(card["gate_mode_zh"], str) and card["gate_mode_zh"]
    assert isinstance(card["read_entropy"], (int, float))
    assert isinstance(card["max_threat_prob"], (int, float))
    assert isinstance(card["opp_read_alerts_zh"], list)
    assert isinstance(card["opp_read_alerts"], list)
    assert isinstance(card["stance_zh"], str) and card["stance_zh"]
    assert card["reserve_bucket"] in ("0", "1", "2", "3+")
    assert isinstance(card["stance_and_reserve_zh"], str) and card["stance_and_reserve_zh"]
    branches = card["conditional_branches_zh"]
    assert isinstance(branches, dict)
    for key in ("root_zh", "if_opp_pass_zh", "if_opp_disrupts_zh", "summary_zh", "divergence_level"):
        assert isinstance(branches[key], str) and branches[key]
    assert isinstance(branches["branch_divergence"], (int, float))
    assert isinstance(card["full_commentary_zh"], str) and card["full_commentary_zh"]
    json.dumps(card, ensure_ascii=False, allow_nan=False)


def test_config_cot_adapter_path_default_and_env(tmp_path: Path, monkeypatch) -> None:
    """核验 WorkbenchConfig.cot_adapter_path 默认 None，支持环境变量覆盖且 no_ai 模式强制关闭。"""
    from tcg_ui.games.riftbound.backend.config import load_config

    monkeypatch.delenv("TCG_COT_ADAPTER_PATH", raising=False)
    monkeypatch.delenv("RIFTBOUND_WORKBENCH_COT_ADAPTER_PATH", raising=False)
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "wb"))

    cfg_default = load_config(no_ai=False)
    assert cfg_default.cot_adapter_path is None

    fake_adapter = tmp_path / "v85_cot.safetensors"
    monkeypatch.setenv("TCG_COT_ADAPTER_PATH", str(fake_adapter))
    cfg_env = load_config(no_ai=False)
    assert cfg_env.cot_adapter_path == fake_adapter.resolve()

    cfg_no_ai = load_config(no_ai=True)
    assert cfg_no_ai.cot_adapter_path is None

    monkeypatch.delenv("TCG_COT_ADAPTER_PATH", raising=False)
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_COT_ADAPTER_PATH", str(fake_adapter))
    cfg_prefixed = load_config(no_ai=False)
    assert cfg_prefixed.cot_adapter_path == fake_adapter.resolve()


def test_attach_optional_cot_card_zero_overhead_roundtrip_and_fallbacks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """核验 CoT 旁路未配置零开销、真实 safetensors 零漂移往返、缓存复用及异常容错降级。"""
    import _tcg_ai_bridge
    import torch

    from tcg_ai.common.features.batch import adapt_batch
    from tcg_ai.common.models.config import V4ModelConfig
    from tcg_ai.common.models.cot_v8 import BeliefPlanCoTWrapper, CoTConfig
    from tcg_ai.common.models.policy import V4Model
    from tcg_ai.common.training.cot_trainer import save_cot_adapter
    from tcg_ui.games.riftbound.backend import coach_advisor as ca_mod
    from tcg_ui.games.riftbound.backend.config import load_config

    clear_cot_adapter_cache()

    # 1) 未配置时零开销直接返回 None，不改动原分析字典。
    plain_data: dict = {"public_winrate": 0.51}
    assert attach_optional_cot_card(plain_data) is None
    assert "cot_coach_card" not in plain_data

    # 2) 直接传入 cot_trace 时无需权重即可格式化标准卡片。
    trace_data: dict = {}
    trace_card = attach_optional_cot_card(
        trace_data,
        cot_trace={
            "gate_active": True,
            "gate_mode": "showdown_chain",
            "gate_reasons": ["MODE_A_SHOWDOWN_CHAIN", "MODE_A_CONCEALED_PRESENT"],
            "public_risk_score": 0.72,
            "opp_threat_probs": {"OPP_PLAYABLE_REACTION_NOW": 0.82, "OPP_CAN_DISRUPT_NOW": 0.76},
            "stance": "BAIT_THEN_COMMIT",
            "reserve_bucket": "2",
            "plan_root": {"verb": "PASS_BAIT", "ptr": None},
            "plan_if_pass": [{"verb": "PLAY", "ptr": 3}],
            "plan_if_disrupt": [{"verb": "HOLD_DEFEND", "ptr": None}],
            "cot_branch_divergence": 0.54,
            "v_pub_base_prob": 0.52,
            "v_pub_cot_prob": 0.56,
        },
    )
    assert trace_card is not None
    _assert_valid_cot_coach_card(trace_card)
    assert trace_data["cot_coach_card"] == trace_card

    # 3) 构造真实 feat4 观测 + 轻量 V4Model + 保存真实 CoT 旁路 safetensors 做零漂移往返。
    cfg = load_config(no_ai=True)
    pool = _tcg_ai_bridge.Feat4EnvPool(
        str(cfg.pack_path),
        str(cfg.tournament_decks_dir),
        1,
        known_to_viewer=True,
        enable_privileged=False,
    )
    pool.reset([(0, 1, 42)], first_seat=0)
    obs = pool.observe()

    num_cards = max(int(obs["token_header"][:, 4].max()) + 32 if len(obs["token_header"]) else 64, 1024)
    tiny_cfg = V4ModelConfig(
        d_model=32,
        nhead=4,
        d_ff=64,
        encoder_layers=1,
        decoder_layers=1,
        transition_dim=28,
    )
    base_model = V4Model(tiny_cfg, torch.randn((num_cards, 8))).eval()
    base_model.requires_grad_(False)
    before_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    cot_cfg = CoTConfig(plan_layers=1, rerank_hidden_dim=16, value_hidden_dim=16)
    src_wrapper = BeliefPlanCoTWrapper(base_model, cot_config=cot_cfg).eval()
    adapter_file = tmp_path / "tiny_cot_adapter.safetensors"
    save_cot_adapter(adapter_file, src_wrapper)

    wb = adapt_batch(obs, device=torch.device("cpu"), config=base_model.config)
    data_a: dict = {}
    card_a = attach_optional_cot_card(
        data_a,
        cot_adapter_path=adapter_file,
        base_model=base_model,
        world_batch=wb,
        force_gate=True,
    )
    assert card_a is not None
    _assert_valid_cot_coach_card(card_a)
    assert data_a["cot_coach_card"] == card_a
    assert len(ca_mod._COT_WRAPPER_CACHE) == 1

    # 二次调用命中缓存且底座权重逐位零改动。
    cached_before = next(iter(ca_mod._COT_WRAPPER_CACHE.values()))
    data_b: dict = {}
    card_b = attach_optional_cot_card(
        data_b,
        cot_adapter_path=adapter_file,
        base_model=base_model,
        world_batch=wb,
        force_gate=True,
    )
    assert card_b is not None
    assert next(iter(ca_mod._COT_WRAPPER_CACHE.values())) is cached_before
    for key, ref_tensor in before_state.items():
        assert torch.equal(base_model.state_dict()[key], ref_tensor), f"base_model weight mutated: {key}"

    # 4) 缺失文件 / 损坏字节 / 维度不匹配均告警并优雅跳过，绝不抛出异常。
    caplog.clear()
    missing_data: dict = {}
    assert attach_optional_cot_card(missing_data, cot_adapter_path=tmp_path / "nonexistent.safetensors") is None
    assert "cot_coach_card" not in missing_data

    corrupt_file = tmp_path / "corrupt.safetensors"
    corrupt_file.write_bytes(b"not-a-valid-safetensors-payload")
    corrupt_data: dict = {}
    assert (
        attach_optional_cot_card(
            corrupt_data,
            cot_adapter_path=corrupt_file,
            base_model=base_model,
            world_batch=wb,
        )
        is None
    )
    assert "cot_coach_card" not in corrupt_data

    other_cfg = V4ModelConfig(d_model=64, nhead=4, d_ff=128, encoder_layers=1, decoder_layers=1)
    other_base = V4Model(other_cfg, torch.randn((num_cards, 8))).eval()
    mismatch_data: dict = {}
    assert (
        attach_optional_cot_card(
            mismatch_data,
            cot_adapter_path=adapter_file,
            base_model=other_base,
            world_batch=wb,
        )
        is None
    )
    assert "cot_coach_card" not in mismatch_data
    assert any("已跳过" in rec.message for rec in caplog.records)
    clear_cot_adapter_cache()


def test_service_optional_cot_adapter_end_to_end(tmp_path: Path, monkeypatch) -> None:
    """端到端核验 MatchService 挂载真实 V8.5 CoT 旁路生成 cot_coach_card，以及损坏文件自动降级。"""
    import _tcg_ai_bridge

    import tcg_ui.games.riftbound.backend.__main__ as main_mod
    from tcg_ai.common.models.cot_v8 import BeliefPlanCoTWrapper, CoTConfig
    from tcg_ai.common.training.cot_trainer import save_cot_adapter

    clear_cot_adapter_cache()
    adapter_file = tmp_path / "real_u13723_cot_adapter.safetensors"
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "wb_cot"))
    monkeypatch.setenv("TCG_COT_ADAPTER_PATH", str(adapter_file))
    monkeypatch.setattr(main_mod, "load_bridge", lambda _cfg: _tcg_ai_bridge)

    service, jobs, _ = main_mod.build_service("127.0.0.1", 0, warmup=False, no_ai=False)
    try:
        assert service._cfg.cot_adapter_path == adapter_file.resolve()
        m1_adapter = service._registry.get(service._cfg.baseline_adapter_id)
        real_base = m1_adapter._load()
        # 保存匹配当前真实发行底座维度的零初始化 CoT 旁路文件。
        real_wrapper = BeliefPlanCoTWrapper(
            real_base,
            cot_config=CoTConfig(plan_layers=1, rerank_hidden_dim=16, value_hidden_dim=16),
        ).eval()
        save_cot_adapter(adapter_file, real_wrapper)

        view = service.create_match(
            {
                "mode": "pve",
                "human_seat": 0,
                "first_seat": 0,
                "auto_ai": False,
                "auto_pass": False,
                "xray": False,
            }
        )
        mid = view["match_id"]
        match = service._get(mid)
        for _ in range(24):
            desc_now = match.session.describe()
            if desc_now.get("done") or int(desc_now["active_seat"]) == 0:
                break
            act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
            rec = match.session.apply((str(act[0]), act[1]))
            service._append_log(match, rec, desc_now, "快进", None, None)

        desc_now = match.session.describe()
        assert not desc_now.get("done") and int(desc_now["active_seat"]) == 0
        job_info = service.request_analysis(mid, {"revision": match.revision, "budget": "step_greedy"})
        for _ in range(200):
            job = jobs.get(job_info["id"])
            if job and job.status not in ("running", "queued"):
                break
            time.sleep(0.05)
        job = jobs.get(job_info["id"])
        assert job is not None and job.status == "succeeded"
        assert match.last_analysis is not None
        assert isinstance(match.last_analysis.get("coach_advisor"), dict)
        cot_card = match.last_analysis.get("cot_coach_card")
        assert isinstance(cot_card, dict)
        _assert_valid_cot_coach_card(cot_card)

        # 覆盖损坏文件并清空缓存，确认主分析仍成功且优雅跳过 cot_coach_card。
        clear_cot_adapter_cache()
        adapter_file.write_bytes(b"corrupted-cot-adapter")
        job_info_2 = service.request_analysis(mid, {"revision": match.revision, "budget": "step_greedy"})
        for _ in range(200):
            job2 = jobs.get(job_info_2["id"])
            if job2 and job2.status not in ("running", "queued"):
                break
            time.sleep(0.05)
        job2 = jobs.get(job_info_2["id"])
        assert job2 is not None and job2.status == "succeeded"
        assert match.last_analysis is not None
        assert isinstance(match.last_analysis.get("coach_advisor"), dict)
        assert "cot_coach_card" not in match.last_analysis
    finally:
        clear_cot_adapter_cache()
        service.shutdown()
        jobs.shutdown()


def test_service_cot_entity_labels_renders_real_card_names(tmp_path: Path, monkeypatch) -> None:
    """核验 service._cot_entity_labels 贯通 attach_optional_cot_card 后，条件分支渲染真实中文卡名而非目标实体编号。"""
    import _tcg_ai_bridge
    import torch

    import tcg_ui.games.riftbound.backend.__main__ as main_mod
    from tcg_ai.common.models.cot_v8 import BeliefPlanCoTWrapper, CoTConfig, PlanVerb
    from tcg_ai.common.training.cot_trainer import save_cot_adapter

    clear_cot_adapter_cache()
    adapter_file = tmp_path / "named_u13723_cot_adapter.safetensors"
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "wb_cot_names"))
    monkeypatch.setenv("TCG_COT_ADAPTER_PATH", str(adapter_file))
    monkeypatch.setattr(main_mod, "load_bridge", lambda _cfg: _tcg_ai_bridge)

    service, jobs, _ = main_mod.build_service("127.0.0.1", 0, warmup=False, no_ai=False)
    try:
        m1_adapter = service._registry.get(service._cfg.baseline_adapter_id)
        real_base = m1_adapter._load()

        view = service.create_match(
            {
                "mode": "pve",
                "human_seat": 0,
                "first_seat": 0,
                "auto_ai": False,
                "auto_pass": False,
                "xray": False,
            }
        )
        mid = view["match_id"]
        match = service._get(mid)
        for _ in range(24):
            desc_now = match.session.describe()
            if desc_now.get("done") or int(desc_now["active_seat"]) == 0:
                break
            act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
            rec = match.session.apply((str(act[0]), act[1]))
            service._append_log(match, rec, desc_now, "快进", None, None)

        desc_now = match.session.describe()
        assert not desc_now.get("done") and int(desc_now["active_seat"]) == 0
        ctx = service._position(match, desc_now, m1_adapter)
        entity_labels = service._cot_entity_labels(m1_adapter, ctx)
        assert isinstance(entity_labels, dict) and len(entity_labels) >= 1

        # 确认映射表优先输出卡表中的本地化中文名，且与 feat4 公开槽位一致。
        sample_slot, sample_name = next(iter(entity_labels.items()))
        assert isinstance(sample_slot, int) and sample_slot >= 0
        assert isinstance(sample_name, str) and sample_name and not sample_name.startswith("目标实体 #")

        # 构造一个明确输出 PLAY 动作并指向已知公开卡牌槽位的零漂移旁路，验证端到端渲染真实卡名。
        from tcg_ai.common.features.batch import adapt_batch

        obs_now = m1_adapter.mirror.pool.observe()
        wb_now = adapt_batch(obs_now, device=next(real_base.parameters()).device, config=real_base.config)
        real_wrapper = BeliefPlanCoTWrapper(
            real_base,
            cot_config=CoTConfig(plan_layers=1, rerank_hidden_dim=16, value_hidden_dim=16),
        ).eval()
        with torch.no_grad():
            real_wrapper.branch_plan.verb_head.weight.zero_()
            real_wrapper.branch_plan.verb_head.bias.fill_(-10.0)
            real_wrapper.branch_plan.verb_head.bias[int(PlanVerb.PLAY)] = 10.0
            real_wrapper.branch_plan.none_ptr.zero_()
            # 按该帧编码表征校准 ptr_query，使 ROOT_STEP 确定性指向 sample_slot 对应的真实卡牌。
            preview_out = real_wrapper(wb_now, force_gate=True)
            h_mat = preview_out.base_world.h[0].float()
            z_root = preview_out.plan.slot_hidden[0, 0].float()
            # 找一条与其它槽位正交区分度最大的方向（减去均值后突出 sample_slot）。
            target_dir = h_mat[sample_slot] - h_mat.mean(dim=0)
            denom = float(z_root.dot(z_root).item()) + 1e-6
            real_wrapper.branch_plan.ptr_query.weight.copy_(torch.outer(target_dir, z_root) * (50.0 / denom))
        save_cot_adapter(adapter_file, real_wrapper)

        job_info = service.request_analysis(mid, {"revision": match.revision, "budget": "step_greedy"})
        for _ in range(200):
            job = jobs.get(job_info["id"])
            if job and job.status not in ("running", "queued"):
                break
            time.sleep(0.05)
        job = jobs.get(job_info["id"])
        assert job is not None and job.status == "succeeded"
        assert match.last_analysis is not None
        cot_card = match.last_analysis.get("cot_coach_card")
        assert isinstance(cot_card, dict)
        _assert_valid_cot_coach_card(cot_card)

        branches = cot_card["conditional_branches_zh"]
        branch_texts = [branches["root_zh"], branches["if_opp_pass_zh"], branches["if_opp_disrupts_zh"]]
        # 只要命中已登记卡牌槽位，就必须渲染为「真实卡名」而非 "目标实体 #N"。
        known_names = set(entity_labels.values())
        assert any(f"「{name}」" in text for text in branch_texts for name in known_names), (
            f"expected a real card name from {sorted(known_names)[:8]} in {branch_texts}"
        )
        assert not any(f"目标实体 #{slot}" in text for text in branch_texts for slot in entity_labels), (
            f"mapped card slot rendered as raw slot index in {branch_texts}"
        )
    finally:
        clear_cot_adapter_cache()
        service.shutdown()
        jobs.shutdown()


def test_cot_adapter_discovery_runtime_toggle_and_zh_battlefield_labels(tmp_path: Path, monkeypatch) -> None:
    """核验 CoT 旁路自动发现、/config 清单、/analyze 动态开关/热切/降级提示及战场英文名中文化。"""
    import _tcg_ai_bridge

    import tcg_ui.games.riftbound.backend.__main__ as main_mod
    from tcg_ai.common.models.cot_v8 import BeliefPlanCoTWrapper, CoTConfig
    from tcg_ai.common.training.cot_trainer import save_cot_adapter
    from tcg_ui.games.riftbound.backend.config import discover_cot_adapters
    from tcg_ui.games.riftbound.backend.projection import candidate_label_zh

    clear_cot_adapter_cache()
    # 1) 测试自动发现：同时识别环境变量旁路与 models/riftbound/cot_v8*.safetensors 并去重。
    fake_root = tmp_path / "data_root"
    models_dir = fake_root / "models" / "riftbound"
    models_dir.mkdir(parents=True)
    scanned_file = models_dir / "cot_v8_u16000_26k.safetensors"
    env_file = tmp_path / "cot_v8_u13723_4090.safetensors"

    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "wb_toggle"))
    monkeypatch.setenv("TCG_COT_ADAPTER_PATH", str(env_file))
    monkeypatch.setattr(main_mod, "load_bridge", lambda _cfg: _tcg_ai_bridge)

    service, jobs, _ = main_mod.build_service("127.0.0.1", 0, warmup=False, no_ai=False)
    try:
        m1_adapter = service._registry.get(service._cfg.baseline_adapter_id)
        real_base = m1_adapter._load()
        wrapper = BeliefPlanCoTWrapper(
            real_base,
            cot_config=CoTConfig(plan_layers=1, rerank_hidden_dim=16, value_hidden_dim=16),
        ).eval()
        save_cot_adapter(env_file, wrapper)
        save_cot_adapter(scanned_file, wrapper)

        discovered = discover_cot_adapters(fake_root, env_file)
        assert [item.id for item in discovered] == ["cot_v8_u13723_4090", "cot_v8_u16000_26k"]
        assert "u13723" in discovered[0].name and "4090" in discovered[0].name
        assert "u16000" in discovered[1].name and discovered[1].size_mb > 0.0

        # 2) 验证战场英文名通过 CardCatalog.zh_name_by_en + candidate_label_zh 自动中文化。
        zh_grove = service._catalog.zh_name_by_en("Grove of the God-Willow")
        assert zh_grove and zh_grove != "Grove of the God-Willow"
        move_label = candidate_label_zh(
            {"action_kind": "Move", "destination": {"zone": "Grove of the God-Willow", "zone_id": 12}},
            service._catalog.name,
            0,
        )
        assert zh_grove in move_label and "Grove of the God-Willow" not in move_label

        # 3) 验证 config() 输出完整 cot_coach 元数据。
        cfg_json = service.config()
        cot_cfg = cfg_json["cot_coach"]
        assert cot_cfg["default_enabled"] is True
        assert cot_cfg["default_adapter_id"] == "cot_v8_u13723_4090"
        assert any(a["id"] == "cot_v8_u13723_4090" and a["size_mb"] > 0 for a in cot_cfg["adapters"])
        assert all("path" not in adapter for adapter in cot_cfg["adapters"])

        # 4) 验证 /analyze 动态开关 cot_enabled=False 严格零开销不挂载，True+id 正常挂载，坏 ID 优雅提示。
        view = service.create_match(
            {
                "mode": "pve",
                "human_seat": 0,
                "first_seat": 0,
                "auto_ai": False,
                "auto_pass": False,
                "xray": False,
            }
        )
        mid = view["match_id"]
        match = service._get(mid)
        for _ in range(24):
            desc_now = match.session.describe()
            if desc_now.get("done") or int(desc_now["active_seat"]) == 0:
                break
            act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
            rec = match.session.apply((str(act[0]), act[1]))
            service._append_log(match, rec, desc_now, "快进", None, None)
        assert int(match.session.describe()["active_seat"]) == 0

        def _wait_job(payload: dict) -> dict:
            info = service.request_analysis(mid, payload)
            for _ in range(200):
                job = jobs.get(info["id"])
                if job and job.status not in ("running", "queued"):
                    break
                time.sleep(0.05)
            job = jobs.get(info["id"])
            assert job is not None and job.status == "succeeded"
            assert match.last_analysis is not None
            return match.last_analysis

        off_res = _wait_job({"revision": match.revision, "budget": "step_greedy", "cot_enabled": False})
        assert "cot_coach_card" not in off_res
        assert "cot_coach_notice_zh" not in off_res

        on_res = _wait_job(
            {
                "revision": match.revision,
                "budget": "step_greedy",
                "cot_enabled": True,
                "cot_adapter_id": "cot_v8_u13723_4090",
            }
        )
        assert isinstance(on_res.get("cot_coach_card"), dict)
        _assert_valid_cot_coach_card(on_res["cot_coach_card"])
        assert on_res["cot_coach_card"]["adapter_id"] == "cot_v8_u13723_4090"

        bad_res = _wait_job(
            {
                "revision": match.revision,
                "budget": "step_greedy",
                "cot_enabled": True,
                "cot_adapter_id": "nonexistent_cot_weight",
            }
        )
        assert "cot_coach_card" not in bad_res
        assert "未找到指定的思维链旁路权重" in str(bad_res.get("cot_coach_notice_zh") or "")
    finally:
        clear_cot_adapter_cache()
        service.shutdown()
        jobs.shutdown()
