"""V8.5 思维链 → AI Coach 中文战略解说适配器（cot_coach.py）端到端回归测试。"""

from __future__ import annotations

import json
import math

import numpy as np
import torch

from tcg_ai.common.features.batch import FEAT4_COLUMNS, WorldBatch, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.cot_v8 import (
    OPP_THREAT_NAMES,
    BeliefPlanCoTWrapper,
    CoTConfig,
    GateMode,
    GateReason,
    PlanVerb,
    StanceKind,
)
from tcg_ai.common.models.policy import V4Model
from tcg_ai.games.riftbound.adapters.cot_coach import (
    COT_COACH_CARD_SCHEMA_VERSION,
    VERDICT_HIGH_ALERT_BRANCH,
    VERDICT_UNCERTAIN_ABSTAIN,
    CoTCoachConfig,
    compute_normalized_read_entropy,
    extract_cot_explanations,
    format_cot_coach_card,
    format_cot_coach_cards_from_output,
)


def _make_tiny_world_and_wrapper(seed: int = 2026) -> tuple[BeliefPlanCoTWrapper, WorldBatch]:
    """构造最小真实 `BeliefPlanCoTWrapper` 与 2 帧公开 `WorldBatch`（交锋高危帧 + 常规低风险帧）"""
    torch.manual_seed(seed)
    cfg = V4ModelConfig.tiny(
        d_model=64,
        nhead=4,
        d_ff=128,
        encoder_layers=2,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
        value_head_residual_dim=32,
    )
    table = load_aligned_card_features([f"card_{i}" for i in range(16)], fallback_emb_dim=1024)
    base = V4Model(cfg, table).eval()
    wrapper = BeliefPlanCoTWrapper(base, CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64)).eval()

    num_frames = 2
    n_tok = 8
    bucket = 64
    glob = np.zeros((num_frames, 19), dtype=np.int64)
    # 帧 0：交锋窗口（window_type=2）+ 链长 1 + 赛点临近；帧 1：常规低风险主阶段。
    glob[0, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [6, 1, 0, 1, 5, 1, 1, 2, 1, 1, 1]
    glob[1, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [2, 1, 1, 1, 2, 0, 0, 0, -1, -1, 0]

    players = np.zeros((2 * num_frames, 33), dtype=np.int64)
    players[0, :13] = [1, 7, 8, 1, 0, 0, 6, 3, 3, 0, 20, 2, 0]
    players[1, :13] = [0, 6, 8, 2, 0, 0, 6, 3, 3, 3, 20, 2, 1]
    players[2, :13] = [1, 1, 8, 7, 0, 0, 2, 2, 4, 0, 30, 0, 0]
    players[3, :13] = [0, 1, 8, 7, 0, 0, 2, 0, 1, 1, 30, 0, 0]

    headers = np.zeros((num_frames * n_tok, 5), dtype=np.int64)
    entities = np.zeros((num_frames * n_tok, 39), dtype=np.int64)
    entities[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
    entities[:, 38] = 1
    for f in range(num_frames):
        t0 = f * n_tok
        headers[t0 : t0 + 3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
        headers[t0 + 3] = [4, 5, 0, 0, 1]
        for k in range(4, n_tok):
            headers[t0 + k] = [10, 0, 0, 0, k]
            entities[t0 + k, 0] = 4
            entities[t0 + k, 8] = 1

    pages = np.array([[0, 0, n_tok, bucket], [1, n_tok, n_tok, bucket]], dtype=np.uint64)
    page_keys = np.zeros((num_frames * n_tok, 4), dtype=np.uint64)
    for f in range(num_frames):
        for k in range(n_tok):
            page_keys[f * n_tok + k] = [0, f + 1, k, 1]
    frames = np.array(
        [
            [0, 1, 1, 0, n_tok, n_tok, bucket, 0, 0, 1],
            [0, 2, 1, n_tok, n_tok, n_tok, bucket, n_tok * n_tok, 1, 1],
        ],
        dtype=np.uint64,
    )

    unsigned = {"frames", "pages", "page_keys", "bucket_counts"}
    obs = {
        key: np.empty((0, len(cols)), dtype=np.uint64 if key in unsigned else np.int64)
        for key, cols in FEAT4_COLUMNS.items()
        if key != "symbols"
    }
    obs.update(
        {
            "abi": "feat4",
            "frames": frames,
            "bucket_counts": np.array([[bucket, num_frames]], dtype=np.uint64),
            "global": glob,
            "global_player": players,
            "token_header": headers,
            "entity_dyn": entities,
            "rel_bitmask_u16": np.zeros(num_frames * n_tok * n_tok, dtype=np.uint16),
            "pages": pages,
            "page_keys": page_keys,
        }
    )
    wb = adapt_batch(obs, device=torch.device("cpu"))
    return wrapper, wb


def test_real_tiny_wrapper_end_to_end_json_no_nan():
    """真实 tiny `BeliefPlanCoTWrapper` 前向 -> 提取解释 -> 复盘卡片，验证 JSON 严格无 NaN"""
    wrapper, wb = _make_tiny_world_and_wrapper(seed=42)

    # 通过 `override_opp_read` 分别构造确定高危读牌（帧 0）与全 0.50 极高熵读牌（帧 1）。
    override = torch.tensor(
        [
            [0.88, 0.76, 0.81, 0.72, 0.68, 0.15, 0.84, 0.62, 0.74, 0.30],
            [0.50] * len(OPP_THREAT_NAMES),
        ],
        dtype=torch.float32,
    )
    with torch.no_grad():
        out = wrapper(wb, override_opp_read=override)

    traces = extract_cot_explanations(wrapper, out)
    assert len(traces) == 2
    assert traces[0]["gate_active"] is True
    assert traces[0]["gate_mode"] == "showdown_chain"
    assert traces[0]["read_entropy"] < 0.85
    assert traces[1]["read_entropy"] > 0.99

    entity_maps = [
        {4: "风暴斩", 5: "先锋卫士", 6: "隐秘伏兵"},
        {4: "学徒法师", 5: "符文守卫"},
    ]
    cards = format_cot_coach_cards_from_output(
        wrapper,
        out,
        entity_labels_by_frame=entity_maps,
        action_labels={"PLAY:4": "施放「风暴斩」"},
    )
    assert len(cards) == 2

    # 严格禁止 NaN/Inf 的 JSON 序列化校验。
    dumped = json.dumps(cards, ensure_ascii=False, allow_nan=False)
    reloaded = json.loads(dumped)
    assert len(reloaded) == 2

    # 帧 0：高危交锋窗应触发双分支中文解说与具体对手威胁告警，不弃权。
    c0 = reloaded[0]
    assert c0["schema_version"] == COT_COACH_CARD_SCHEMA_VERSION
    assert c0["uncertainty_abstained"] is False
    assert c0["verdict"] == VERDICT_HIGH_ALERT_BRANCH
    assert "高危交锋窗" in c0["headline_zh"]
    assert len(c0["opp_read_alerts_zh"]) >= 1
    assert any("88%" in msg or "76%" in msg for msg in c0["opp_read_alerts_zh"])
    assert c0["conditional_branches_zh"]["if_opp_pass_zh"].startswith("若对手不响应 → ")
    assert c0["conditional_branches_zh"]["if_opp_disrupts_zh"].startswith("若对手强行反制 → ")
    assert "战略姿态" in c0["stance_and_reserve_zh"] and "建议留" in c0["stance_and_reserve_zh"]

    # 帧 1：全 0.50 高读牌熵必须触发不确定度主动弃权提示，严禁强行断言对手手牌。
    c1 = reloaded[1]
    assert c1["uncertainty_abstained"] is True
    assert c1["verdict"] == VERDICT_UNCERTAIN_ABSTAIN
    assert "high_read_entropy" in c1["abstention_reasons"]
    assert c1["uncertainty_note_zh"] is not None
    assert "暗区信息不足" in c1["uncertainty_note_zh"]
    assert "不强行猜测对手手牌" in c1["uncertainty_note_zh"]
    assert c1["opp_read_alerts_zh"] == []


def test_high_threat_dual_branch_card_with_custom_chinese_labels():
    """验证高威胁交锋帧的中文解说卡片完整映射实体名称、动作覆写、留费建议与双分支语义"""
    trace = {
        "gate_active": True,
        "gate_mode": GateMode.MODE_A_SHOWDOWN_CHAIN,
        "gate_reason_mask": int(
            GateReason.MODE_A_SHOWDOWN_CHAIN | GateReason.MODE_A_CONCEALED_PRESENT | GateReason.MODE_A_MATCH_POINT
        ),
        "public_risk_score": 0.82,
        "opp_threat_probs": {
            "OPP_PLAYABLE_REACTION_NOW": 0.28,
            "OPP_PLAYABLE_ACTION_SHOWDOWN": 0.71,
            "OPP_CONCEALED_READY_THREAT": 0.83,
            "OPP_CAN_DISRUPT_NOW": 0.66,
            "OPP_COMBAT_SWING_THREAT": 0.42,
            "OPP_HIGH_COST_FINISHER": 0.12,
            "OPP_WILL_RESPOND_WINDOW": 0.75,
            "OPP_WILL_FLIP_CONCEALED": 0.69,
            "OPP_WILL_FLIP_SITE_OR_KILL": 0.21,
            "OPP_NEXT_TURN_SCORE_THREAT": 0.18,
        },
        "stance": StanceKind.BAIT_THEN_COMMIT.name,
        "reserve_bucket": "2",
        "plan_root": {"verb": PlanVerb.PASS_BAIT.name, "ptr": None},
        "plan_if_pass": [
            {"verb": PlanVerb.PLAY.name, "ptr": 4},
            {"verb": PlanVerb.MOVE.name, "ptr": 5},
        ],
        "plan_if_disrupt": {"verb": PlanVerb.HOLD_DEFEND.name, "ptr": None},
        "branch_divergence": 0.78,
        "v_pub_base_prob": 0.51,
        "v_pub_cot_prob": 0.585,
    }

    card = format_cot_coach_card(
        trace,
        entity_labels={4: "风暴斩", 5: "先锋卫士"},
        action_labels={"HOLD_DEFEND": "稳守留费"},
    )
    json.dumps(card, ensure_ascii=False, allow_nan=False)

    assert card["uncertainty_abstained"] is False
    assert card["verdict"] == VERDICT_HIGH_ALERT_BRANCH
    assert card["headline_zh"] == "高危交锋窗 · 试探防反制"
    assert len(card["opp_read_alerts_zh"]) == 4  # 受 max_alerts=4 截断，按概率降序。
    assert "83%" in card["opp_read_alerts_zh"][0]
    assert any("战斗戏法" in alert and "71%" in alert for alert in card["opp_read_alerts_zh"])
    assert card["conditional_branches_zh"]["root_zh"] == "当步起手意图：让过试探"
    assert card["conditional_branches_zh"]["if_opp_pass_zh"] == "若对手不响应 → 打出「风暴斩」，随后移动「先锋卫士」"
    assert card["conditional_branches_zh"]["if_opp_disrupts_zh"] == "若对手强行反制 → 稳守留费"
    assert card["conditional_branches_zh"]["divergence_level"] == "high"
    assert "试探防反制" in card["stance_and_reserve_zh"]
    assert "建议留 2 费" in card["stance_and_reserve_zh"]
    assert card["value_summary_zh"] is not None and "+7.5 pp" in card["value_summary_zh"]
    assert "处于交锋或连锁响应窗口" in card["gate_reasons_zh"]


def test_abstention_on_skipped_gate_low_divergence_and_nan_sanitization():
    """验证门控未激活+极低分叉度触发弃权，且异常 NaN/Inf 输入被安全清理为合法 JSON"""
    low_div_trace = {
        "gate_active": False,
        "gate_mode": "skip",
        "gate_reasons": [],
        "public_risk_score": float("nan"),
        "opp_threat_probs": {
            name: (0.10 if idx % 2 == 0 else float("inf")) for idx, name in enumerate(OPP_THREAT_NAMES)
        },
        "stance": StanceKind.HOLD_AND_PROTECT,
        "reserve_bucket": 3,
        "plan_root": {"verb": PlanVerb.MOVE, "ptr": 2},
        "plan_if_pass": [{"verb": PlanVerb.END_PLAN, "ptr": None}],
        "plan_if_disrupt": {"verb": PlanVerb.HOLD_DEFEND, "ptr": None},
        "cot_branch_divergence": 0.02,
        "read_entropy": 0.45,
        "v_pub_base_prob": float("nan"),
        "v_pub_cot_prob": 0.62,
    }
    card = format_cot_coach_card(low_div_trace, config=CoTCoachConfig(low_divergence_threshold=0.08))
    serialized = json.dumps(card, ensure_ascii=False, allow_nan=False)
    assert "NaN" not in serialized and "Infinity" not in serialized

    assert card["uncertainty_abstained"] is True
    assert card["verdict"] == VERDICT_UNCERTAIN_ABSTAIN
    assert "gate_skipped_low_divergence" in card["abstention_reasons"]
    assert card["uncertainty_note_zh"] is not None
    assert "不强行猜测对手手牌" in card["uncertainty_note_zh"]
    assert card["reserve_bucket"] == "3+"
    assert card["v_pub_base_prob"] is None
    assert math.isfinite(card["public_risk_score"])

    # 验证归一化读牌熵单调性：确定读牌接近 0，全 0.50 等于 1.0。
    assert compute_normalized_read_entropy([0.01] * 10) < 0.1
    assert compute_normalized_read_entropy([0.50] * 10) == 1.0
