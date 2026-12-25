"""V8.5 离线监督数据集构建器（cot_dataset.py）端到端闭环回归测试。

验证：多局合成轨迹 -> 10 维读牌/6 姿态/4 留费/4 槽双分支（缺失分支严禁补噪）推导 ->
`series` 级 80/20 零泄漏切分 -> `.pt` 快照无损往返 -> 直接喂入 `CoTTrainer.fit()`
跑通 Stage A -> B -> C -> `format_cot_coach_cards_from_output()` 全链路闭环。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tcg_ai.common.features.batch import FEAT4_COLUMNS
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.cot_v8 import (
    NUM_OPP_THREAT_DIMS,
    BeliefPlanCoTWrapper,
    CoTConfig,
    PlanBranchSlot,
    PlanVerb,
    StanceKind,
)
from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.training.cot_trainer import CoTTrainConfig, CoTTrainer
from tcg_ai.games.riftbound.adapters.cot_coach import (
    COT_COACH_CARD_SCHEMA_VERSION,
    format_cot_coach_cards_from_output,
)
from tcg_ai.games.riftbound.evaluation.cot_dataset import (
    CoTDatasetConfig,
    CoTEpisode,
    CoTEpisodeFrame,
    build_cot_batches_from_episodes,
    build_train_val_cot_batches,
    derive_episode_frame_labels,
    load_cot_dataset_snapshot,
    save_cot_dataset_snapshot,
    split_cot_episodes_zero_leakage,
)


def _make_single_frame_obs(
    *,
    viewer: int,
    request_id: int,
    turn: int,
    is_showdown: bool,
    own_score: int,
    opp_score: int,
    own_avail_res: int,
    opp_avail_res: int,
    opp_concealed: int,
    own_unit_count: int = 3,
    high_threat_clue: bool = False,
) -> dict[str, Any]:
    """构造单帧标准 `feat4` 公开观察字典"""
    n_tok = 10
    bucket = 64
    glob = np.zeros((1, 19), dtype=np.int64)
    glob[0, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 18]] = [
        turn,
        1,
        0 if is_showdown else 1,
        1,
        5,
        1 if is_showdown else 0,
        1 if is_showdown else 0,
        3 if is_showdown else -1,
        1 if is_showdown else -1,
        1 if is_showdown else -1,
        1 if is_showdown else 0,
    ]
    players = np.zeros((2, 33), dtype=np.int64)
    players[0, :13] = [1, own_score, 8, max(0, 8 - own_score), int(own_score >= 7), 0, 5, own_avail_res, 4, 0, 24, 2, 0]
    players[1, :13] = [
        0,
        opp_score,
        8,
        max(0, 8 - opp_score),
        int(opp_score >= 7),
        0,
        5,
        opp_avail_res,
        3,
        3,
        24,
        2,
        opp_concealed,
    ]

    headers = np.zeros((n_tok, 5), dtype=np.int64)
    headers[:3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
    headers[3] = [4, 5, 0, 0, 1]
    entities = np.zeros((n_tok, 39), dtype=np.int64)
    entities[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
    entities[:, 38] = 1
    for k in range(4, n_tok):
        headers[k] = [10, 0, 0, 0, (2 + 5 * int(high_threat_clue) + k) % 14]
        entities[k, 0] = 6 if high_threat_clue else 2
        entities[k, 8] = int((k - 4) < own_unit_count)  # is_own
        entities[k, 9] = 0  # is_resource_card
        entities[k, 13] = int(k == 9 and opp_concealed > 0)
        entities[k, 27] = 1 if (k - 4) < own_unit_count else -1  # zone_kind

    pages = np.array([[0, 0, n_tok, bucket]], dtype=np.uint64)
    page_keys = np.array([[viewer, request_id, k, 1] for k in range(n_tok)], dtype=np.uint64)
    frames = np.array([[viewer, request_id, 1, 0, n_tok, n_tok, bucket, 0, 0, 1]], dtype=np.uint64)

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
            "bucket_counts": np.array([[bucket, 1]], dtype=np.uint64),
            "global": glob,
            "global_player": players,
            "token_header": headers,
            "entity_dyn": entities,
            "rel_bitmask_u16": np.zeros(n_tok * n_tok, dtype=np.uint16),
            "pages": pages,
            "page_keys": page_keys,
        }
    )
    return obs


def _make_candidates(
    *,
    viewer: int,
    request_id: int,
    is_showdown: bool,
    extra_reveal: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    """构造 3-4 条规范合法候选路径与对应 `trans28.v1` 特征"""
    first_verb = 1 if is_showdown else 2
    cand_paths = [
        [[0, first_verb, 0, 0], [0, 0, 0, 0]],  # 0: Pass / EndTurn
        [[0, 5, 0, 0], [1, 4, viewer, request_id], [0, 0, 0, 0]],  # 1: Play(ptr=4)
        [[0, 10, 0, 0], [1, 5, viewer, request_id], [0, 0, 0, 0]],  # 2: Move(ptr=5)
    ]
    step0 = [[0, first_verb, 0, 0], [0, 5, 0, 0], [0, 10, 0, 0]]
    if extra_reveal:
        cand_paths.append([[0, 9, 0, 0], [1, 6, viewer, request_id], [0, 0, 0, 0]])  # 3: RevealFlip(ptr=6)
        step0.append([0, 9, 0, 0])

    seq_syms: list[list[int]] = []
    seq_offs = [0]
    mask_syms: list[list[int]] = []
    mask_offs = [0]
    trans_rows: list[np.ndarray] = []
    for idx_c, path in enumerate(cand_paths):
        seq_syms.extend(path)
        seq_offs.append(len(seq_syms))
        for pos, sym in enumerate(path):
            allowed = step0 if pos == 0 else [sym]
            mask_syms.extend(allowed)
            mask_offs.append(len(mask_syms))
        row = np.zeros(28, dtype=np.float32)
        row[6] = 0.25 * (idx_c - 1)
        row[15] = 0.20 * (idx_c - 1)
        row[17] = 0.5 if idx_c == 2 else 0.0
        row[23] = 1.0
        trans_rows.append(row)

    seqs = {"symbols": np.asarray(seq_syms, dtype=np.uint64), "offsets": np.asarray(seq_offs, dtype=np.uint64)}
    masks = {"symbols": np.asarray(mask_syms, dtype=np.uint64), "offsets": np.asarray(mask_offs, dtype=np.uint64)}
    return seqs, masks, np.stack(trans_rows, axis=0)


def _make_priv_arrays(*, has_reaction: bool, has_concealed: bool, has_finisher: bool) -> tuple[np.ndarray, np.ndarray]:
    """按 Rust `privileged.rs` 20 列 ABI 构造特权暗区特征与掩码"""
    pf = np.zeros((4, 20), dtype=np.float32)
    pm = np.zeros(4, dtype=np.bool_)
    idx = 0
    if has_reaction:
        pf[idx, 0] = 1.0  # opp hand
        pf[idx, 7] = 1.0
        pf[idx, 8] = 2.0 / 12.0
        pf[idx, 11] = 1.0  # can_afford
        pf[idx, 16] = 1.0  # is_spell
        pf[idx, 18] = 1.0  # is_reaction
        pm[idx] = True
        idx += 1
    if has_concealed:
        pf[idx, 2] = 1.0  # opp concealed
        pf[idx, 7] = 1.0
        pf[idx, 8] = 1.0 / 12.0
        pf[idx, 11] = 1.0
        pf[idx, 19] = 1.0  # is_hidden
        pm[idx] = True
        idx += 1
    if has_finisher:
        pf[idx, 0] = 1.0  # opp hand
        pf[idx, 7] = 1.0
        pf[idx, 8] = 6.0 / 12.0  # energy=6 >= 5
        pf[idx, 10] = 7.0 / 12.0  # might=7 >= 6
        pf[idx, 15] = 1.0  # is_unit
        pm[idx] = True
        idx += 1
    return pf, pm


def _build_synthetic_episode(
    ep_idx: int,
    *,
    series_id: str,
    disrupted: bool,
    abstained_first: bool = False,
    with_counterfactual: bool = False,
) -> CoTEpisode:
    """构造单局多步合成轨迹，涵盖正常推进分支与对手响应反制分支"""
    req = 100 * ep_idx + 1
    frames: list[CoTEpisodeFrame] = []

    if disrupted:
        # 帧 0（Seat 0，交锋窗）：对手握反应+盖伏牌，Seat 0 先让过试探。
        obs0 = _make_single_frame_obs(
            viewer=0,
            request_id=req,
            turn=5,
            is_showdown=True,
            own_score=5,
            opp_score=5,
            own_avail_res=3,
            opp_avail_res=3,
            opp_concealed=1,
            own_unit_count=3,
            high_threat_clue=True,
        )
        s0, m0, t0 = _make_candidates(viewer=0, request_id=req, is_showdown=True)
        pf0, pm0 = _make_priv_arrays(has_reaction=True, has_concealed=True, has_finisher=True)
        cf0 = (
            {
                "opp_read": np.zeros(NUM_OPP_THREAT_DIMS, dtype=np.float32),
                "stance": int(StanceKind.TEMPO_CONTEST),
                "reserve": 0,
                "plan_verbs": [int(PlanVerb.MOVE), int(PlanVerb.PLAY), int(PlanVerb.MOVE), int(PlanVerb.PASS_BAIT)],
                "plan_ptrs": [5, 4, 5, -1],
                "act_probs": [0.05, 0.10, 0.85],
                "value_target": 0.78,
            }
            if with_counterfactual
            else None
        )
        frames.append(
            CoTEpisodeFrame(
                obs=obs0,
                sequences=s0,
                masks=m0,
                actor=0,
                turn=5,
                chosen_cand_idx=0,  # Pass
                transition_feat=t0,
                priv_feat=pf0,
                priv_mask=pm0,
                abstained=abstained_first,
                explicit_counterfactual=cf0,
            )
        )

        # 帧 1（Seat 1，交锋窗响应）：对手真实翻开盖伏牌反制并击杀 1 个单位！
        obs1 = _make_single_frame_obs(
            viewer=1,
            request_id=req + 1,
            turn=5,
            is_showdown=True,
            own_score=5,
            opp_score=5,
            own_avail_res=3,
            opp_avail_res=3,
            opp_concealed=0,
            own_unit_count=2,
            high_threat_clue=False,
        )
        s1, m1, t1 = _make_candidates(viewer=1, request_id=req + 1, is_showdown=True, extra_reveal=True)
        cf1 = (
            {
                "opp_read": np.ones(NUM_OPP_THREAT_DIMS, dtype=np.float32),
                "stance": int(StanceKind.HOLD_AND_PROTECT),
                "reserve": 2,
                "plan_verbs": [
                    int(PlanVerb.PASS_BAIT),
                    int(PlanVerb.PLAY),
                    int(PlanVerb.HOLD_DEFEND),
                    int(PlanVerb.HOLD_DEFEND),
                ],
                "plan_ptrs": [-1, 4, -1, -1],
                "act_probs": [0.80, 0.08, 0.06, 0.06],
                "value_target": 0.24,
            }
            if with_counterfactual
            else None
        )
        frames.append(
            CoTEpisodeFrame(
                obs=obs1,
                sequences=s1,
                masks=m1,
                actor=1,
                turn=5,
                chosen_cand_idx=3,  # RevealFlip(ptr=6)
                transition_feat=t1,
                explicit_counterfactual=cf1,
            )
        )

        # 帧 2（Seat 0，被反制后的应对步）：己方单位由 3 降至 2，改打 Play(ptr=4) 并留 2 费。
        obs2 = _make_single_frame_obs(
            viewer=0,
            request_id=req + 2,
            turn=5,
            is_showdown=False,
            own_score=5,
            opp_score=5,
            own_avail_res=2,
            opp_avail_res=1,
            opp_concealed=0,
            own_unit_count=2,
            high_threat_clue=True,
        )
        s2, m2, t2 = _make_candidates(viewer=0, request_id=req + 2, is_showdown=False)
        pf2, pm2 = _make_priv_arrays(has_reaction=False, has_concealed=False, has_finisher=True)
        cf2 = (
            {
                "opp_read": np.zeros(NUM_OPP_THREAT_DIMS, dtype=np.float32),
                "stance": int(StanceKind.TEMPO_CONTEST),
                "reserve": 0,
                "plan_verbs": [
                    int(PlanVerb.MOVE),
                    int(PlanVerb.END_PLAN),
                    int(PlanVerb.END_PLAN),
                    int(PlanVerb.END_PLAN),
                ],
                "plan_ptrs": [5, -1, -1, -1],
                "act_probs": [0.05, 0.10, 0.85],
                "value_target": 0.72,
            }
            if with_counterfactual
            else None
        )
        frames.append(
            CoTEpisodeFrame(
                obs=obs2,
                sequences=s2,
                masks=m2,
                actor=0,
                turn=5,
                chosen_cand_idx=1,  # Play(ptr=4)
                transition_feat=t2,
                priv_feat=pf2,
                priv_mask=pm2,
                explicit_counterfactual=cf2,
            )
        )

        # 帧 3（Seat 1，下回合 Turn 6）：对手抢分（opp_score 从 5 升至 6）。
        obs3 = _make_single_frame_obs(
            viewer=1,
            request_id=req + 3,
            turn=6,
            is_showdown=False,
            own_score=6,
            opp_score=5,
            own_avail_res=1,
            opp_avail_res=2,
            opp_concealed=0,
            own_unit_count=2,
            high_threat_clue=False,
        )
        s3, m3, t3 = _make_candidates(viewer=1, request_id=req + 3, is_showdown=False)
        cf3 = (
            {
                "opp_read": np.ones(NUM_OPP_THREAT_DIMS, dtype=np.float32),
                "stance": int(StanceKind.DEFEND_MATCH_POINT),
                "reserve": 2,
                "plan_verbs": [
                    int(PlanVerb.HOLD_DEFEND),
                    int(PlanVerb.END_PLAN),
                    int(PlanVerb.END_PLAN),
                    int(PlanVerb.HOLD_DEFEND),
                ],
                "plan_ptrs": [-1, -1, -1, -1],
                "act_probs": [0.85, 0.10, 0.05],
                "value_target": 0.25,
            }
            if with_counterfactual
            else None
        )
        frames.append(
            CoTEpisodeFrame(
                obs=obs3,
                sequences=s3,
                masks=m3,
                actor=1,
                turn=6,
                chosen_cand_idx=2,  # Move(ptr=5)
                transition_feat=t3,
                explicit_counterfactual=cf3,
            )
        )
        winner = 1
    else:
        # 对手未反制分支：Seat 0 同回合依次 Move(ptr=5) -> Play(ptr=4) -> EndTurn(0 费)，无对手打断。
        obs0 = _make_single_frame_obs(
            viewer=0,
            request_id=req,
            turn=4,
            is_showdown=False,
            own_score=6,
            opp_score=4,
            own_avail_res=4,
            opp_avail_res=1,
            opp_concealed=0,
            own_unit_count=3,
            high_threat_clue=False,
        )
        s0, m0, t0 = _make_candidates(viewer=0, request_id=req, is_showdown=False)
        pf0, pm0 = _make_priv_arrays(has_reaction=False, has_concealed=False, has_finisher=False)
        cf0 = (
            {
                "opp_read": np.ones(NUM_OPP_THREAT_DIMS, dtype=np.float32),
                "stance": int(StanceKind.HOLD_AND_PROTECT),
                "reserve": 2,
                "plan_verbs": [
                    int(PlanVerb.PASS_BAIT),
                    int(PlanVerb.PLAY),
                    int(PlanVerb.HOLD_DEFEND),
                    int(PlanVerb.HOLD_DEFEND),
                ],
                "plan_ptrs": [-1, 4, -1, -1],
                "act_probs": [0.85, 0.10, 0.05],
                "value_target": 0.25,
            }
            if with_counterfactual
            else None
        )
        frames.append(
            CoTEpisodeFrame(
                obs=obs0,
                sequences=s0,
                masks=m0,
                actor=0,
                turn=4,
                chosen_cand_idx=2,  # Move(ptr=5)
                transition_feat=t0,
                priv_feat=pf0,
                priv_mask=pm0,
                abstained=abstained_first,
                explicit_counterfactual=cf0,
            )
        )

        obs1 = _make_single_frame_obs(
            viewer=0,
            request_id=req + 1,
            turn=4,
            is_showdown=False,
            own_score=7,
            opp_score=4,
            own_avail_res=1,
            opp_avail_res=1,
            opp_concealed=0,
            own_unit_count=3,
            high_threat_clue=False,
        )
        s1, m1, t1 = _make_candidates(viewer=0, request_id=req + 1, is_showdown=False)
        cf1 = (
            {
                "opp_read": np.ones(NUM_OPP_THREAT_DIMS, dtype=np.float32),
                "stance": int(StanceKind.HOLD_AND_PROTECT),
                "reserve": 2,
                "plan_verbs": [
                    int(PlanVerb.HOLD_DEFEND),
                    int(PlanVerb.END_PLAN),
                    int(PlanVerb.END_PLAN),
                    int(PlanVerb.HOLD_DEFEND),
                ],
                "plan_ptrs": [-1, -1, -1, -1],
                "act_probs": [0.85, 0.10, 0.05],
                "value_target": 0.28,
            }
            if with_counterfactual
            else None
        )
        frames.append(
            CoTEpisodeFrame(
                obs=obs1,
                sequences=s1,
                masks=m1,
                actor=0,
                turn=4,
                chosen_cand_idx=1,  # Play(ptr=4)
                transition_feat=t1,
                opp_hand_cards=[{"energy": 2, "might": 2, "is_unit": True, "can_afford": False}],
                explicit_counterfactual=cf1,
            )
        )

        obs2 = _make_single_frame_obs(
            viewer=0,
            request_id=req + 2,
            turn=4,
            is_showdown=False,
            own_score=7,
            opp_score=4,
            own_avail_res=0,
            opp_avail_res=1,
            opp_concealed=0,
            own_unit_count=3,
            high_threat_clue=False,
        )
        s2, m2, t2 = _make_candidates(viewer=0, request_id=req + 2, is_showdown=False)
        cf2 = (
            {
                "opp_read": np.ones(NUM_OPP_THREAT_DIMS, dtype=np.float32),
                "stance": int(StanceKind.DEFEND_MATCH_POINT),
                "reserve": 3,
                "plan_verbs": [
                    int(PlanVerb.HOLD_DEFEND),
                    int(PlanVerb.END_PLAN),
                    int(PlanVerb.END_PLAN),
                    int(PlanVerb.HOLD_DEFEND),
                ],
                "plan_ptrs": [-1, -1, -1, -1],
                "act_probs": [0.85, 0.10, 0.05],
                "value_target": 0.30,
            }
            if with_counterfactual
            else None
        )
        frames.append(
            CoTEpisodeFrame(
                obs=obs2,
                sequences=s2,
                masks=m2,
                actor=0,
                turn=4,
                chosen_cand_idx=0,  # EndTurn
                transition_feat=t2,
                explicit_counterfactual=cf2,
            )
        )
        winner = 0

    return CoTEpisode(
        episode_id=f"ep_{ep_idx:03d}",
        series_id=series_id,
        winner=winner,
        frames=frames,
    )


def test_derive_10dim_threats_stance_reserve_and_strict_branch_masking():
    """验证 10 维读牌（6 即时 + 4 回溯）、姿态留费与双分支缺失槽位严格掩码防补噪"""
    ep_disrupted = _build_synthetic_episode(0, series_id="s0", disrupted=True)
    lbls_d = derive_episode_frame_labels(ep_disrupted)
    f0 = lbls_d[0]

    # 帧 0：特权暗区含可支付反应 + 盖伏 + 高费终结；后续对手真实翻盖、杀单位、下回合抢分。
    assert f0.opp_threats[0] == 1.0  # OPP_PLAYABLE_REACTION_NOW
    assert f0.opp_threats[1] == 1.0  # OPP_PLAYABLE_ACTION_SHOWDOWN
    assert f0.opp_threats[2] == 1.0  # OPP_CONCEALED_READY_THREAT
    assert f0.opp_threats[3] == 1.0  # OPP_CAN_DISRUPT_NOW
    assert f0.opp_threats[4] == 1.0  # OPP_COMBAT_SWING_THREAT
    assert f0.opp_threats[5] == 1.0  # OPP_HIGH_COST_FINISHER
    assert f0.opp_threats[6] == 1.0  # OPP_WILL_RESPOND_WINDOW
    assert f0.opp_threats[7] == 1.0  # OPP_WILL_FLIP_CONCEALED
    assert f0.opp_threats[8] == 1.0  # OPP_WILL_FLIP_SITE_OR_KILL
    assert f0.opp_threats[9] == 1.0  # OPP_NEXT_TURN_SCORE_THREAT
    assert f0.reserve == 2  # 回合末剩余 2 费
    assert f0.stance == int(StanceKind.CONCEDE_SITE_SAVE_RES)

    # 被对手反制分支：仅监督 ROOT 与 IF_OPP_DISRUPTS，未观测的 IF_OPP_PASS_1/2 严格掩码为 0。
    assert f0.plan_verbs[int(PlanBranchSlot.ROOT_STEP)] == int(PlanVerb.PASS_BAIT)
    assert f0.plan_verbs[int(PlanBranchSlot.IF_OPP_DISRUPTS)] == int(PlanVerb.PLAY)
    assert f0.plan_ptrs[int(PlanBranchSlot.IF_OPP_DISRUPTS)] == 4
    assert f0.plan_step_mask.tolist() == [1.0, 0.0, 0.0, 1.0]

    # 未被对手反制分支：仅监督 ROOT 与 IF_OPP_PASS_1/2，未观测的 IF_OPP_DISRUPTS 严格掩码为 0。
    ep_clean = _build_synthetic_episode(1, series_id="s1", disrupted=False)
    lbls_c = derive_episode_frame_labels(ep_clean)
    c0 = lbls_c[0]
    assert c0.opp_threats.sum() == 0.0
    assert c0.reserve == 0
    assert c0.stance == int(StanceKind.PUSH_LETHAL)
    assert c0.plan_verbs[int(PlanBranchSlot.ROOT_STEP)] == int(PlanVerb.MOVE)
    assert c0.plan_ptrs[int(PlanBranchSlot.ROOT_STEP)] == 5
    assert c0.plan_verbs[int(PlanBranchSlot.IF_OPP_PASS_1)] == int(PlanVerb.PLAY)
    assert c0.plan_ptrs[int(PlanBranchSlot.IF_OPP_PASS_1)] == 4
    assert c0.plan_verbs[int(PlanBranchSlot.IF_OPP_PASS_2)] == int(PlanVerb.END_PLAN)
    assert c0.plan_step_mask.tolist() == [1.0, 1.0, 1.0, 0.0]

    # 弃权帧：透传 `abstained=True` 且屏蔽投机规划监督。
    ep_abs = _build_synthetic_episode(2, series_id="s2", disrupted=True, abstained_first=True)
    a0 = derive_episode_frame_labels(ep_abs)[0]
    assert a0.abstained is True
    assert a0.plan_step_mask.sum() == 0.0


def test_split_cot_episodes_zero_leakage_groups_by_series():
    """验证同 `series_id` 换席对局永不跨训练集/验证集切分"""
    episodes = [_build_synthetic_episode(2 * s, series_id=f"series_{s}", disrupted=True) for s in range(5)] + [
        _build_synthetic_episode(2 * s + 1, series_id=f"series_{s}", disrupted=False) for s in range(5)
    ]
    train_eps, val_eps = split_cot_episodes_zero_leakage(episodes, val_ratio=0.2, seed=2026)
    train_series = {ep.effective_series_id for ep in train_eps}
    val_series = {ep.effective_series_id for ep in val_eps}
    assert train_series.isdisjoint(val_series)
    assert len(val_series) == 1
    assert len(train_series) == 4
    assert len(train_eps) + len(val_eps) == len(episodes)

    with pytest.raises(ValueError, match="at least 2 distinct"):
        split_cot_episodes_zero_leakage(
            [_build_synthetic_episode(0, series_id="only_one", disrupted=True)],
            val_ratio=0.2,
        )


def test_full_closed_loop_episodes_to_trainer_and_coach_card(tmp_path: Path):
    """端到端闭环：合成多局 -> 零泄漏切分 -> `.pt` 快照 -> `CoTTrainer.fit` (A->B->C) -> AI Coach 中文卡片"""
    episodes: list[CoTEpisode] = []
    for s in range(6):
        episodes.append(
            _build_synthetic_episode(
                2 * s,
                series_id=f"match_series_{s}",
                disrupted=True,
                abstained_first=(s == 0),
                with_counterfactual=True,
            )
        )
        episodes.append(
            _build_synthetic_episode(
                2 * s + 1,
                series_id=f"match_series_{s}",
                disrupted=False,
                with_counterfactual=True,
            )
        )

    ds_cfg = CoTDatasetConfig(batch_size=8, val_ratio=0.2, seed=123, shuffle=True)
    train_batches, val_batches, audit = build_train_val_cot_batches(episodes, ds_cfg)
    assert audit["zero_series_leakage"] is True
    assert len(train_batches) >= 2 and len(val_batches) >= 1
    assert audit["train_stats"].abstained_frames >= 1
    assert audit["train_stats"].plan_slot_coverage["ROOT_STEP"] > 0.5
    assert 0.0 < audit["train_stats"].plan_slot_coverage["IF_OPP_DISRUPTS"] < 1.0

    # `.pt` 快照落盘与 `weights_only=True` 安全加载逐位一致性校验。
    snap_path = tmp_path / "cot_v8_offline.pt"
    save_cot_dataset_snapshot(snap_path, train_batches, val_batches, metadata={"source": "unit_test"})
    loaded_train, loaded_val, loaded_meta = load_cot_dataset_snapshot(snap_path, device="cpu")
    assert loaded_meta["source"] == "unit_test"
    assert len(loaded_train) == len(train_batches) and len(loaded_val) == len(val_batches)
    assert loaded_train[0].opp_threat_targets is not None and train_batches[0].opp_threat_targets is not None
    assert torch.equal(loaded_train[0].opp_threat_targets, train_batches[0].opp_threat_targets)
    assert np.array_equal(loaded_train[0].frame_offsets, train_batches[0].frame_offsets)
    assert np.array_equal(loaded_train[0].sequences["symbols"], train_batches[0].sequences["symbols"])

    # 直接喂入真实 `BeliefPlanCoTWrapper` + `CoTTrainer.fit()` 跑通 Stage A -> B -> C！
    torch.manual_seed(42)
    model_cfg = V4ModelConfig.tiny(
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
    base_model = V4Model(model_cfg, table).eval()
    base_snapshot = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
    wrapper = BeliefPlanCoTWrapper(base_model, CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64))

    trainer = CoTTrainer(
        wrapper,
        CoTTrainConfig(
            stage_a_epochs=3,
            stage_b_epochs=3,
            stage_c_epochs=4,
            stage_a_lr=5e-3,
            stage_b_lr=5e-3,
            stage_c_lr=4e-3,
            adapter_lr_mult=3.0,
            counterfactual_loss_weight=0.8,
        ),
    )
    hist = trainer.fit(loaded_train, loaded_val)
    assert hist.step0_zero_drift_ok is True
    assert len(hist.stage_a) == 3 and len(hist.stage_b) == 3 and len(hist.stage_c) == 4
    assert hist.stage_b[0].scheduled_sampling_prob > hist.stage_b[-1].scheduled_sampling_prob
    assert hist.stage_b[-1].scheduled_sampling_prob == pytest.approx(0.0)
    assert hist.stage_c[-1].counterfactual is not None
    assert hist.stage_c[-1].counterfactual.num_frames > 0

    # 验证底座模型全程零改动。
    for key, before in base_snapshot.items():
        assert torch.equal(before, wrapper.base_model.state_dict()[key])

    # 直连 `format_cot_coach_cards_from_output()` 产出合法零 NaN 中文复盘卡片！
    vb = loaded_val[0]
    wrapper.eval()
    with torch.no_grad():
        out = wrapper(
            vb.world_batch,
            sequences=vb.sequences,
            frame_offsets=vb.frame_offsets,
            masks=vb.masks,
            transition_feat=vb.transition_feat,
            trans_valid=vb.trans_valid,
            force_gate=True,
        )
    cards = format_cot_coach_cards_from_output(
        wrapper,
        out,
        entity_labels_by_frame=[{4: "风暴斩", 5: "先锋卫士", 6: "隐秘伏兵"}] * vb.world_batch.valid.size(0),
    )
    assert len(cards) == vb.world_batch.valid.size(0)
    serialized = json.dumps(cards, ensure_ascii=False, allow_nan=False)
    assert COT_COACH_CARD_SCHEMA_VERSION in serialized
    for card in cards:
        assert card["schema_version"] == COT_COACH_CARD_SCHEMA_VERSION
        assert isinstance(card["headline_zh"], str) and len(card["headline_zh"]) > 0
        assert isinstance(card["full_commentary_zh"], str) and len(card["full_commentary_zh"]) > 0

    # 空输入边界安全返回空列表而不崩溃。
    empty_batches, empty_stats = build_cot_batches_from_episodes([])
    assert empty_batches == [] and empty_stats.num_frames == 0
