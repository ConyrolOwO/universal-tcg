"""V8.5 离线监督数据集构建器（cot_dataset.py）端到端闭环回归测试。

验证：多局合成轨迹 -> 10 维读牌/6 姿态/4 留费/4 槽双分支（缺失分支严禁补噪）推导 ->
`series` 级 80/20 零泄漏切分 -> `.pt` 快照无损往返 -> 直接喂入 `CoTTrainer.fit()`
跑通 Stage A -> B -> C -> `format_cot_coach_cards_from_output()` 全链路闭环。
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tcg_ai.common.assets import asset_path
from tcg_ai.common.assets import decks_dir as tournament_decks_dir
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
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.adapters.cot_coach import (
    COT_COACH_CARD_SCHEMA_VERSION,
    format_cot_coach_cards_from_output,
)
from tcg_ai.games.riftbound.evaluation.cot_dataset import (
    COT_DATASET_LEGACY_V1_VERSION,
    COT_DATASET_SNAPSHOT_VERSION,
    CoTDatasetConfig,
    CoTEpisode,
    CoTEpisodeFrame,
    assert_zero_ood_deck_leakage,
    build_cot_batches_from_episodes,
    build_train_val_cot_batches,
    canonical_deck_signature,
    collect_ood_deck_signatures,
    count_board_and_graveyard_units,
    derive_episode_frame_labels,
    derive_immediate_opp_threats,
    extract_frame_entity_identities,
    filter_episodes_excluding_ood_decks,
    load_cot_dataset_snapshot,
    remap_entity_ptr,
    save_cot_dataset_snapshot,
    split_cot_episodes_zero_leakage,
)
from tcg_ai.games.riftbound.specialization.archetype_router import load_deck_spec
from tcg_ai.games.riftbound.specialization.ood_deck_audit import deck_mainboard_sha256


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
    own_grave_count: int = 2,
    bf_controller_is_own: int = -1,
    steps_in_turn: int = 0,
    high_threat_clue: bool = False,
    history_event_rows: list[list[int]] | None = None,
) -> dict[str, Any]:
    """构造带真实 `Relation::InZone` 边与可选 `history_event` 的单帧标准 `feat4` 公开观察字典"""
    extra_events = history_event_rows or []
    base_n_tok = 11  # 0..2 头, 3 Battlefield, 4..9 Cards, 10 Own Graveyard
    n_tok = base_n_tok + len(extra_events)
    bucket = 64
    glob = np.zeros((1, 19), dtype=np.int64)
    glob[0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18]] = [
        turn,
        1,
        0 if is_showdown else 1,
        1,
        5,
        1 if is_showdown else 0,
        1 if is_showdown else 0,
        steps_in_turn,
        3 if is_showdown else -1,
        1 if is_showdown else -1,
        1 if is_showdown else -1,
        1 if is_showdown else 0,
    ]
    players = np.zeros((2, 33), dtype=np.int64)
    players[0, :13] = [
        1,
        own_score,
        8,
        max(0, 8 - own_score),
        int(own_score >= 7),
        0,
        5,
        own_avail_res,
        4,
        0,
        24,
        own_grave_count,
        0,
    ]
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
    headers[3] = [4, 5, 0, 0, 1]  # Battlefield
    headers[10] = [8, 6, 0, 0, -1]  # Own Graveyard container
    entities = np.zeros((n_tok, 39), dtype=np.int64)
    entities[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
    entities[:, 38] = 1
    entities[3, 16] = bf_controller_is_own  # controller_is_own
    entities[3, 20] = opp_concealed  # concealed_slots_opp
    entities[10, 8] = 1  # own graveyard

    rel_mat = np.zeros((n_tok, n_tok), dtype=np.uint16)
    for k in range(4, 10):
        headers[k] = [10, 0, 0, 0, (2 + 5 * int(high_threat_clue) + k) % 14]
        entities[k, 0] = 6 if high_threat_clue else 2
        is_own_u = (k - 4) < own_unit_count
        entities[k, 8] = int(is_own_u)  # is_own
        entities[k, 9] = 0  # is_resource_card
        entities[k, 13] = int(k == 9 and opp_concealed > 0)
        # 严守真实 Rust ABI：卡牌实体的 `zone_kind` 恒为 -1，所属区域通过 `Relation::InZone` 位表达。
        entities[k, 27] = -1
        if is_own_u:
            rel_mat[k, 3] |= 1
            rel_mat[3, k] |= 2

    hist_rows: list[list[int]] = []
    for ev_i, ev in enumerate(extra_events):
        tok_idx = base_n_tok + ev_i
        headers[tok_idx] = [12, 6, 1, ev_i, -1]  # TokenKind::Event
        row = list(ev)
        row[0] = tok_idx
        hist_rows.append(row)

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
            "rel_bitmask_u16": rel_mat.reshape(-1),
            "pages": pages,
            "page_keys": page_keys,
        }
    )
    if hist_rows:
        obs["history_event"] = np.asarray(hist_rows, dtype=np.int64)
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

        # 帧 2（Seat 0，被反制后的应对步）：己方单位 3->2 进墓地且历史记杀 1 单位，改打 Play(ptr=4) 留 2 费。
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
            own_grave_count=3,
            steps_in_turn=2,
            high_threat_clue=True,
            history_event_rows=[[0, 0, 9, 0, 0, 0, 5, 1, 7, 1, 1, 2, 0, 1]],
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

    # 校验 `plan_ptr_mask` 同步透传与无损快照往返。
    assert loaded_train[0].plan_ptr_mask is not None and train_batches[0].plan_ptr_mask is not None
    assert torch.equal(loaded_train[0].plan_ptr_mask, train_batches[0].plan_ptr_mask)
    assert audit["train_stats"].ptr_remap_audit["definition_mismatch_count"] == 0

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


def _make_custom_board_obs(
    *,
    viewer: int,
    request_id: int,
    turn: int,
    window_type: int,
    is_showdown: bool,
    is_chain_window: bool = False,
    showdown_site: int = -1,
    steps_in_turn: int = 0,
    own_score: int = 4,
    opp_score: int = 4,
    own_avail_res: int = 4,
    opp_avail_res: int = 3,
    own_grave_count: int = 0,
    opp_concealed: int = 0,
    bf_defs: Sequence[int] = (100, 101),
    bf_controllers: Sequence[int] = (-1, -1),
    bf_opp_concealed: Sequence[int] = (0, 0),
    cards: Sequence[tuple[int, int, str, int, int, int]] = (),
    history_rows: Sequence[Sequence[int]] = (),
    extra_filler_tokens: int = 0,
) -> dict[str, Any]:
    """构造精确可控容器与 `Relation::InZone` 拓扑的单帧 `feat4` 观察，供指针重映射与单位审计测试使用

    `cards` 元素为 `(definition, is_own, zone_tag, zone_idx, local_pos, role)`，其中
    `zone_tag ∈ {"base_own", "base_opp", "bf", "hand_own", "grave_own", "grave_opp"}`。
    """
    toks_h: list[list[int]] = [
        [0, 6, 0, 0, -1],  # 0: GameState
        [1, 6, 0, 0, -1],  # 1: Own Player
        [1, 6, 0, 0, -1],  # 2: Opp Player
    ]
    toks_e: list[list[int]] = []

    def _blank_e(*, is_own: int = 0, ctrl: int = -1, zone_kind: int = -1) -> list[int]:
        row = [0] * 39
        for col in (11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37):
            row[col] = -1
        row[8] = is_own
        row[16] = ctrl
        row[27] = zone_kind
        row[38] = 1
        return row

    toks_e.extend([_blank_e(), _blank_e(is_own=1), _blank_e(is_own=0)])

    # 插入可选填充 Token 以模拟跨帧 Token 索引漂移。
    for fi in range(extra_filler_tokens):
        toks_h.append([13, 7, 1, fi, -1])  # ChoiceOption
        toks_e.append(_blank_e())

    zones: dict[tuple[str, int], int] = {}

    def _add_zone(tag: str, z_idx: int, kind: int, role: int, def_id: int, is_own: int, ctrl: int = -1) -> int:
        idx = len(toks_h)
        toks_h.append([kind, role, 0, 0, def_id])
        e = _blank_e(is_own=is_own, ctrl=ctrl)
        toks_e.append(e)
        zones[(tag, z_idx)] = idx
        return idx

    _add_zone("base_own", 0, 3, 6, -1, 1)
    _add_zone("base_opp", 0, 3, 6, -1, 0)
    bf_tok_indices: list[int] = []
    for bi, bdef in enumerate(bf_defs):
        bctrl = int(bf_controllers[bi]) if bi < len(bf_controllers) else -1
        bidx = _add_zone("bf", bi, 4, 5, int(bdef), int(bctrl == 1), ctrl=bctrl)
        toks_e[bidx][20] = int(bf_opp_concealed[bi]) if bi < len(bf_opp_concealed) else 0
        bf_tok_indices.append(bidx)
    _add_zone("hand_own", 0, 5, 6, -1, 1)
    _add_zone("grave_own", 0, 8, 6, -1, 1)
    _add_zone("grave_opp", 0, 8, 6, -1, 0)

    edges: list[tuple[int, int]] = []
    for def_id, is_own, ztag, zidx, lpos, role in cards:
        cidx = len(toks_h)
        toks_h.append([10, int(role), 0, int(lpos), int(def_id)])
        toks_e.append(_blank_e(is_own=int(is_own)))
        edges.append((cidx, zones[(ztag, int(zidx))]))

    hist_out: list[list[int]] = []
    for hi, hrow in enumerate(history_rows):
        hidx = len(toks_h)
        toks_h.append([12, 6, 1, hi, -1])
        toks_e.append(_blank_e())
        r = list(hrow)
        r[0] = hidx
        hist_out.append(r)

    n_tok = len(toks_h)
    bucket = 64
    rel_mat = np.zeros((n_tok, n_tok), dtype=np.uint16)
    for child, parent in edges:
        rel_mat[child, parent] |= 1
        rel_mat[parent, child] |= 2

    sd_tok = bf_tok_indices[showdown_site] if (0 <= showdown_site < len(bf_tok_indices)) else -1
    glob = np.zeros((1, 19), dtype=np.int64)
    glob[0, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 18]] = [
        turn,
        1,
        1 if window_type == 0 else 0,
        1,
        5,
        window_type,
        1 if is_chain_window else 0,
        steps_in_turn,
        sd_tok,
        1 if is_showdown else -1,
        1 if is_showdown else -1,
        1 if is_chain_window else 0,
    ]
    players = np.zeros((2, 33), dtype=np.int64)
    players[0, :13] = [
        1,
        own_score,
        8,
        max(0, 8 - own_score),
        int(own_score >= 7),
        0,
        5,
        own_avail_res,
        4,
        0,
        24,
        own_grave_count,
        0,
    ]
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
        0,
        opp_concealed,
    ]

    unsigned = {"frames", "pages", "page_keys", "bucket_counts"}
    obs = {
        key: np.empty((0, len(cols)), dtype=np.uint64 if key in unsigned else np.int64)
        for key, cols in FEAT4_COLUMNS.items()
        if key != "symbols"
    }
    obs.update(
        {
            "abi": "feat4",
            "frames": np.array([[viewer, request_id, 1, 0, n_tok, n_tok, bucket, 0, 0, 1]], dtype=np.uint64),
            "bucket_counts": np.array([[bucket, 1]], dtype=np.uint64),
            "global": glob,
            "global_player": players,
            "token_header": np.asarray(toks_h, dtype=np.int64),
            "entity_dyn": np.asarray(toks_e, dtype=np.int64),
            "rel_bitmask_u16": rel_mat.reshape(-1),
            "pages": np.array([[0, 0, n_tok, bucket]], dtype=np.uint64),
            "page_keys": np.array([[viewer, request_id, k, 1] for k in range(n_tok)], dtype=np.uint64),
        }
    )
    if hist_out:
        obs["history_event"] = np.asarray(hist_out, dtype=np.int64)
    return obs


def _pack_simple_paths(paths: Sequence[Sequence[Sequence[int]]]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """把若干规范路径列表打包为 `(sequences, masks)` CSR 字典"""
    seq_syms: list[list[int]] = []
    seq_offs = [0]
    mask_syms: list[list[int]] = []
    mask_offs = [0]
    step0 = [list(p[0]) for p in paths]
    for path in paths:
        seq_syms.extend([list(r) for r in path])
        seq_offs.append(len(seq_syms))
        for pos, sym in enumerate(path):
            mask_syms.extend(step0 if pos == 0 else [list(sym)])
            mask_offs.append(len(mask_syms))
    return (
        {"symbols": np.asarray(seq_syms, dtype=np.uint64), "offsets": np.asarray(seq_offs, dtype=np.uint64)},
        {"symbols": np.asarray(mask_syms, dtype=np.uint64), "offsets": np.asarray(mask_offs, dtype=np.uint64)},
    )


def test_cross_frame_pointer_remapping_shifts_duplicates_new_cards_and_dual_ptrs():
    """验证跨帧索引漂移精确重映射、双指针审计、新抽/同名消歧屏蔽与 `supervise_followup_ptrs=False`"""
    # 帧 0（无填充偏移）：Base 内有唯一单位 def=11；Hand 内有同名两张重复牌 def=22 与 1 张 def=33；BF0 def=100。
    obs0 = _make_custom_board_obs(
        viewer=0,
        request_id=10,
        turn=4,
        window_type=0,
        is_showdown=False,
        cards=[
            (11, 1, "base_own", 0, 0, 0),  # token 10
            (22, 1, "hand_own", 0, 0, 0),  # token 11 (dup #1)
            (22, 1, "hand_own", 0, 0, 0),  # token 12 (dup #2)
            (33, 1, "hand_own", 0, 0, 0),  # token 13 (in hand)
            (33, 1, "bf", 0, 0, 0),  # token 14 (on bf0, disambiguatable by zone!)
        ],
    )
    ids0 = extract_frame_entity_identities(obs0)
    bf0_tok0 = next(x.token_idx for x in ids0 if x.kind == 4 and x.definition == 100)
    unit11_tok0 = next(x.token_idx for x in ids0 if x.kind == 10 and x.definition == 11)
    card33_hand_tok0 = next(x.token_idx for x in ids0 if x.kind == 10 and x.definition == 33 and x.in_zone_kind == 5)

    # 帧 1（插入 4 个额外临时 Token 使所有索引整体右移 +4！且新增新抽卡牌 def=99）：
    obs1 = _make_custom_board_obs(
        viewer=0,
        request_id=11,
        turn=4,
        window_type=0,
        is_showdown=False,
        extra_filler_tokens=4,
        cards=[
            (11, 1, "base_own", 0, 0, 0),
            (22, 1, "hand_own", 0, 0, 0),
            (22, 1, "hand_own", 0, 0, 0),
            (33, 1, "hand_own", 0, 0, 0),
            (33, 1, "bf", 0, 0, 0),
            (99, 1, "hand_own", 0, 0, 0),  # 新抽到的牌（帧 0 根本不存在！）
        ],
    )
    ids1 = extract_frame_entity_identities(obs1)
    bf0_tok1 = next(x.token_idx for x in ids1 if x.kind == 4 and x.definition == 100)
    unit11_tok1 = next(x.token_idx for x in ids1 if x.kind == 10 and x.definition == 11)
    dup22_tok1 = next(x.token_idx for x in ids1 if x.kind == 10 and x.definition == 22)
    card33_hand_tok1 = next(x.token_idx for x in ids1 if x.kind == 10 and x.definition == 33 and x.in_zone_kind == 5)
    new99_tok1 = next(x.token_idx for x in ids1 if x.kind == 10 and x.definition == 99)

    assert unit11_tok1 == unit11_tok0 + 4 and bf0_tok1 == bf0_tok0 + 4

    # 1) 单函数直测：唯一漂移单位、战场易主、同名异区消歧均精确映射；新抽牌与同区双副本一律拒收。
    assert remap_entity_ptr(ids0, ids1, unit11_tok1) == (unit11_tok0, "ok")
    assert remap_entity_ptr(ids0, ids1, bf0_tok1) == (bf0_tok0, "ok")
    assert remap_entity_ptr(ids0, ids1, card33_hand_tok1) == (card33_hand_tok0, "ok")
    assert remap_entity_ptr(ids0, ids1, dup22_tok1) == (-1, "ambiguous_duplicate")
    assert remap_entity_ptr(ids0, ids1, new99_tok1) == (-1, "missing_or_newly_drawn")

    # 2) 整局验证：帧 0 打 card33 -> 帧 1 Move(unit11_tok1, bf0_tok1) [双指针漂移 +4] -> 帧 2 Play(new99_tok1) [新抽]
    s0, m0 = _pack_simple_paths(
        [[[0, 5, 0, 0], [1, card33_hand_tok0, 0, 10], [0, 0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0]]]
    )
    s1, m1 = _pack_simple_paths(
        [[[0, 10, 0, 0], [1, unit11_tok1, 0, 11], [1, bf0_tok1, 0, 11], [0, 0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0]]]
    )
    s2, m2 = _pack_simple_paths([[[0, 5, 0, 0], [1, new99_tok1, 0, 11], [0, 0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0]]])
    ep = CoTEpisode(
        episode_id="ep_remap",
        series_id="s_remap",
        winner=0,
        frames=[
            CoTEpisodeFrame(obs=obs0, sequences=s0, masks=m0, actor=0, turn=4, chosen_cand_idx=0),
            CoTEpisodeFrame(obs=obs1, sequences=s1, masks=m1, actor=0, turn=4, chosen_cand_idx=0),
            CoTEpisodeFrame(obs=obs1, sequences=s2, masks=m2, actor=0, turn=4, chosen_cand_idx=0),
        ],
    )
    lbls = derive_episode_frame_labels(ep, supervise_followup_ptrs=True)
    f0 = lbls[0]
    # IF_OPP_PASS_1：Move(unit11, bf0) 主/次指针均从 +4 漂移坐标精确还原回帧 0 坐标！
    assert f0.plan_verbs[int(PlanBranchSlot.IF_OPP_PASS_1)] == int(PlanVerb.MOVE)
    assert f0.plan_ptrs[int(PlanBranchSlot.IF_OPP_PASS_1)] == unit11_tok0
    assert f0.plan_secondary_ptrs[int(PlanBranchSlot.IF_OPP_PASS_1)] == bf0_tok0
    assert f0.plan_step_mask[int(PlanBranchSlot.IF_OPP_PASS_1)] == 1.0
    assert f0.plan_ptr_mask[int(PlanBranchSlot.IF_OPP_PASS_1)] == 1.0
    assert f0.plan_secondary_ptr_mask[int(PlanBranchSlot.IF_OPP_PASS_1)] == 1.0
    # IF_OPP_PASS_2：新抽牌 def=99 无法映射回帧 0 -> 动词照常监督 (`step_mask=1`)，指针屏蔽 (`ptr_mask=0`)！
    assert f0.plan_verbs[int(PlanBranchSlot.IF_OPP_PASS_2)] == int(PlanVerb.PLAY)
    assert f0.plan_ptrs[int(PlanBranchSlot.IF_OPP_PASS_2)] == -1
    assert f0.plan_step_mask[int(PlanBranchSlot.IF_OPP_PASS_2)] == 1.0
    assert f0.plan_ptr_mask[int(PlanBranchSlot.IF_OPP_PASS_2)] == 0.0

    # 3) 验证 `supervise_followup_ptrs=False`：仅监督根指针 + 全部 4 槽动词，后续指针掩码严格为 0.0。
    batches_no_fp, stats_no_fp = build_cot_batches_from_episodes(
        [ep],
        CoTDatasetConfig(batch_size=8, shuffle=False, supervise_followup_ptrs=False),
    )
    assert len(batches_no_fp) == 1
    assert batches_no_fp[0].plan_ptr_mask is not None
    assert torch.all(batches_no_fp[0].plan_ptr_mask[:, 0] == 1.0)
    assert torch.all(batches_no_fp[0].plan_ptr_mask[:, 1:] == 0.0)
    assert stats_no_fp.ptr_remap_audit["definition_mismatch_count"] == 0
    assert stats_no_fp.ptr_remap_audit["masked_disabled"] >= 2


def test_inzone_board_units_and_kill_vs_retreat_bounce_distinction():
    """验证彻底废弃 `zone_kind >= 0`，基于 `InZone` 精确计单位并严格区分被击杀 vs 撤退/回手/自祭"""
    obs_start = _make_custom_board_obs(
        viewer=0,
        request_id=20,
        turn=5,
        window_type=1,
        is_showdown=True,
        showdown_site=0,
        steps_in_turn=1,
        cards=[
            (11, 1, "bf", 0, 0, 0),  # 己方战场单位 #1
            (12, 1, "base_own", 0, 0, 0),  # 己方基地单位 #2
            (13, 1, "hand_own", 0, 0, 0),  # 手牌单位（绝不能算场上单位！）
            (21, 0, "bf", 0, 0, 0),  # 对手战场单位 #1
        ],
    )
    # 故意把所有卡的 `entity_dyn.zone_kind` 设为 -1，再把手牌卡设为 1：验证绝不读 `zone_kind`！
    obs_start["entity_dyn"][:, 27] = -1
    ids_s = extract_frame_entity_identities(obs_start)
    hand_tok = next(x.token_idx for x in ids_s if x.in_zone_kind == 5)
    obs_start["entity_dyn"][hand_tok, 27] = 1
    assert count_board_and_graveyard_units(obs_start) == (2, 1, 0, 0)

    s_pass, m_pass = _pack_simple_paths([[[0, 1, 0, 0], [0, 0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0]]])

    # 场景 A：单位被回手到 Hand（场上单位 2 -> 1，但 `units_destroyed == 0` 且墓地未增）-> 严禁误标击杀！
    obs_bounce = _make_custom_board_obs(
        viewer=0,
        request_id=21,
        turn=5,
        window_type=0,
        is_showdown=False,
        steps_in_turn=2,
        own_grave_count=0,
        cards=[
            (11, 1, "hand_own", 0, 0, 0),  # 回手！
            (12, 1, "base_own", 0, 0, 0),
            (13, 1, "hand_own", 0, 0, 0),
            (21, 0, "bf", 0, 0, 0),
        ],
        history_rows=[[0, 0, 5, 0, 0, 0, 5, 1, 7, 1, 2, 2, 0, 0]],  # units_destroyed=0
    )
    ep_bounce = CoTEpisode(
        episode_id="ep_bounce",
        winner=0,
        frames=[
            CoTEpisodeFrame(obs=obs_start, sequences=s_pass, masks=m_pass, actor=0, turn=5, chosen_cand_idx=0),
            CoTEpisodeFrame(obs=obs_bounce, sequences=s_pass, masks=m_pass, actor=0, turn=5, chosen_cand_idx=1),
        ],
    )
    assert derive_episode_frame_labels(ep_bounce)[0].opp_threats[8] == 0.0

    # 场景 B：真实交锋/解牌击杀（`units_destroyed == 1` 且己方单位进 `Graveyard`）-> 精确标 1.0！
    obs_kill = _make_custom_board_obs(
        viewer=0,
        request_id=22,
        turn=5,
        window_type=0,
        is_showdown=False,
        steps_in_turn=2,
        own_grave_count=1,
        cards=[
            (11, 1, "grave_own", 0, 0, 0),  # 阵亡进墓地！
            (12, 1, "base_own", 0, 0, 0),
            (13, 1, "hand_own", 0, 0, 0),
            (21, 0, "bf", 0, 0, 0),
        ],
        history_rows=[[0, 0, 5, 0, 0, 0, 5, 1, 7, 1, 2, 2, 0, 1]],  # units_destroyed=1
    )
    ep_kill = CoTEpisode(
        episode_id="ep_kill",
        winner=1,
        frames=[
            CoTEpisodeFrame(obs=obs_start, sequences=s_pass, masks=m_pass, actor=0, turn=5, chosen_cand_idx=0),
            CoTEpisodeFrame(obs=obs_kill, sequences=s_pass, masks=m_pass, actor=0, turn=5, chosen_cand_idx=1),
        ],
    )
    assert derive_episode_frame_labels(ep_kill)[0].opp_threats[8] == 1.0

    # 场景 C：我方无干扰主阶段自行牺牲（无交锋、无对手行动）-> 严禁误算对手击杀！
    obs_main0 = _make_custom_board_obs(
        viewer=0,
        request_id=23,
        turn=5,
        window_type=0,
        is_showdown=False,
        steps_in_turn=1,
        cards=[(11, 1, "base_own", 0, 0, 0)],
    )
    obs_main_sac = _make_custom_board_obs(
        viewer=0,
        request_id=24,
        turn=5,
        window_type=0,
        is_showdown=False,
        steps_in_turn=2,
        own_grave_count=1,
        cards=[(11, 1, "grave_own", 0, 0, 0)],
        history_rows=[[0, 0, 5, 1, 0, 0, 5, 0, 11, 0, 4, 3, 0, 1]],  # actor_is_own=1 自祭
    )
    ep_sac = CoTEpisode(
        episode_id="ep_sac",
        winner=0,
        frames=[
            CoTEpisodeFrame(obs=obs_main0, sequences=s_pass, masks=m_pass, actor=0, turn=5, chosen_cand_idx=0),
            CoTEpisodeFrame(obs=obs_main_sac, sequences=s_pass, masks=m_pass, actor=0, turn=5, chosen_cand_idx=1),
        ],
    )
    assert derive_episode_frame_labels(ep_sac)[0].opp_threats[8] == 0.0

    # 场景 D：战场控制权由己方翻转为对手控制 -> 精确标 1.0！
    obs_bf_own = _make_custom_board_obs(
        viewer=0, request_id=25, turn=5, window_type=1, is_showdown=True, showdown_site=0, bf_controllers=(1, -1)
    )
    obs_bf_opp = _make_custom_board_obs(
        viewer=0, request_id=26, turn=5, window_type=0, is_showdown=False, bf_controllers=(0, -1)
    )
    ep_flip = CoTEpisode(
        episode_id="ep_bf_flip",
        winner=1,
        frames=[
            CoTEpisodeFrame(obs=obs_bf_own, sequences=s_pass, masks=m_pass, actor=0, turn=5, chosen_cand_idx=0),
            CoTEpisodeFrame(obs=obs_bf_opp, sequences=s_pass, masks=m_pass, actor=0, turn=5, chosen_cand_idx=1),
        ],
    )
    assert derive_episode_frame_labels(ep_flip)[0].opp_threats[8] == 1.0


def test_window_scoped_will_respond_and_will_flip_concealed_stops_at_main():
    """验证 `OPP_WILL_RESPOND_WINDOW` 与 `OPP_WILL_FLIP_CONCEALED` 遇 `Main` 清栈立即停止，不跨窗污染"""
    obs_main0 = _make_custom_board_obs(
        viewer=0, request_id=30, turn=5, window_type=0, is_showdown=False, steps_in_turn=0, opp_concealed=1
    )
    obs_main1 = _make_custom_board_obs(
        viewer=0, request_id=31, turn=5, window_type=0, is_showdown=False, steps_in_turn=1, opp_concealed=1
    )
    obs_sd_opp = _make_custom_board_obs(
        viewer=1, request_id=32, turn=5, window_type=1, is_showdown=True, showdown_site=0, steps_in_turn=2
    )
    s_main, m_main = _pack_simple_paths([[[0, 10, 0, 0], [0, 0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0]]])
    s_opp, m_opp = _pack_simple_paths([[[0, 9, 0, 0], [0, 0, 0, 0]], [[0, 1, 0, 0], [0, 0, 0, 0]]])
    ep = CoTEpisode(
        episode_id="ep_win_scope",
        winner=0,
        frames=[
            CoTEpisodeFrame(obs=obs_main0, sequences=s_main, masks=m_main, actor=0, turn=5, chosen_cand_idx=0),
            CoTEpisodeFrame(obs=obs_main1, sequences=s_main, masks=m_main, actor=0, turn=5, chosen_cand_idx=0),
            CoTEpisodeFrame(obs=obs_sd_opp, sequences=s_opp, masks=m_opp, actor=1, turn=5, chosen_cand_idx=0),
        ],
    )
    lbls = derive_episode_frame_labels(ep)
    # 帧 0 执行后立即回到我方 `Main`（帧 1），绝不把后续独立交锋窗（帧 2）的响应/翻盖误算给帧 0！
    assert lbls[0].opp_threats[6] == 0.0
    assert lbls[0].opp_threats[7] == 0.0
    # 帧 1 直接发起交锋窗导致帧 2 对手翻盖响应 -> 帧 1 精确标 1.0！
    assert lbls[1].opp_threats[6] == 1.0
    assert lbls[1].opp_threats[7] == 1.0


def test_non_degenerate_immediate_threat_labels_and_no_plain_unit_swing():
    """验证移除 `| is_hidden | (opp_avail_res >= 1)` 退化捷径与普通 4 攻手牌单位误标"""
    s0, m0 = _pack_simple_paths([[[0, 1, 0, 0], [0, 0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0]]])
    obs_main = _make_custom_board_obs(
        viewer=0, request_id=40, turn=5, window_type=0, is_showdown=False, opp_avail_res=4, opp_concealed=1
    )

    # 1) 特权暗区含普通 4 攻慢速单位 + 盖伏牌（`is_hidden=1`, `can_afford=1`, 在战场槽 1）。
    pf = np.zeros((2, 20), dtype=np.float32)
    pf[0, [0, 7, 11, 15]] = 1.0  # opp hand, can_afford, is_unit (普通慢速单位，非 Reaction/Action)
    pf[0, 8] = 3.0 / 12.0
    pf[0, 10] = 4.0 / 12.0  # might = 4
    pf[1, [2, 7, 11, 13, 19]] = 1.0  # opp concealed on battlefield slot 1 (col 12+1=13), can_afford, is_hidden
    pf[1, 8] = 1.0 / 12.0
    pm = np.array([True, True], dtype=np.bool_)
    fr = CoTEpisodeFrame(
        obs=obs_main, sequences=s0, masks=m0, actor=0, turn=5, chosen_cand_idx=0, priv_feat=pf, priv_mask=pm
    )

    # 空主阶段：即使 `opp_concealed > 0`、`is_hidden=1`、`opp_avail_res=4`，盖伏不退化为 1，普通 4 攻单位不算交锋翻盘！
    imm_main = derive_immediate_opp_threats(fr, opp_avail_res=4, is_showdown=False, is_chain_window=False)
    assert imm_main[0] == 0.0  # OPP_PLAYABLE_REACTION_NOW
    assert imm_main[2] == 0.0  # OPP_CONCEALED_READY_THREAT (绝不退化为 opp_concealed > 0!)
    assert imm_main[3] == 0.0  # OPP_CAN_DISRUPT_NOW
    assert imm_main[4] == 0.0  # OPP_COMBAT_SWING_THREAT (普通 4 攻单位绝不标正!)

    # 交锋发生在战场槽 0，但盖伏牌在战场槽 1 -> 不影响本次交锋，标 0.0！
    imm_wrong_site = derive_immediate_opp_threats(
        fr, opp_avail_res=4, is_showdown=True, showdown_bf_slot=0, showdown_site_has_opp_concealed=False
    )
    assert imm_wrong_site[2] == 0.0

    # 交锋发生在战场槽 1 且盖伏牌可支付 -> 标 1.0！
    imm_right_site = derive_immediate_opp_threats(
        fr, opp_avail_res=4, is_showdown=True, showdown_bf_slot=1, showdown_site_has_opp_concealed=True
    )
    assert imm_right_site[2] == 1.0 and imm_right_site[3] == 1.0 and imm_right_site[4] == 1.0

    # 交锋在战场槽 1 但费用不够（`can_afford=0`），即使 `is_hidden=1` 且 `opp_avail_res=2` -> 严禁标正！
    pf_unafford = pf.copy()
    pf_unafford[1, 11] = 0.0
    fr_unafford = CoTEpisodeFrame(
        obs=obs_main, sequences=s0, masks=m0, actor=0, turn=5, chosen_cand_idx=0, priv_feat=pf_unafford, priv_mask=pm
    )
    imm_unafford = derive_immediate_opp_threats(
        fr_unafford, opp_avail_res=2, is_showdown=True, showdown_bf_slot=1, showdown_site_has_opp_concealed=True
    )
    assert imm_unafford[2] == 0.0


def test_snapshot_v2_rejects_legacy_v1_by_default_and_roundtrips_v2_fields(tmp_path: Path):
    """验证快照升级为 v2、默认拒收旧版 v1 脏快照并无损往返 `plan_ptr_mask` 与双分支价值目标"""
    assert COT_DATASET_SNAPSHOT_VERSION == "cot_v8_dataset_snapshot.v2"
    ep0 = _build_synthetic_episode(0, series_id="s_v2_0", disrupted=True)
    ep1 = _build_synthetic_episode(1, series_id="s_v2_1", disrupted=False)
    # 给首局第 0 帧注入 V8.6 搜索教师双分支价值目标，验证无损写入 CoTBatch 与 v2 快照。
    f0 = ep0.frames[0]
    ep0_with_bv = CoTEpisode(
        episode_id=ep0.episode_id,
        series_id=ep0.series_id,
        winner=ep0.winner,
        frames=[
            CoTEpisodeFrame(
                obs=f0.obs,
                sequences=f0.sequences,
                masks=f0.masks,
                actor=f0.actor,
                turn=f0.turn,
                chosen_cand_idx=f0.chosen_cand_idx,
                transition_feat=f0.transition_feat,
                priv_feat=f0.priv_feat,
                priv_mask=f0.priv_mask,
                v_pass_target=0.72,
                v_disrupt_target=0.31,
            ),
            *ep0.frames[1:],
        ],
    )
    tr_b, va_b, audit = build_train_val_cot_batches([ep0_with_bv, ep1], CoTDatasetConfig(batch_size=8, val_ratio=0.5))
    assert audit["snapshot_version"] == COT_DATASET_SNAPSHOT_VERSION
    audit_dict = audit["train_stats"].to_audit_dict()
    json.dumps(audit_dict, ensure_ascii=False, allow_nan=False)
    assert set(audit_dict["branch_coverage"].keys()) == {"root", "pass1", "pass2", "disrupt"}
    assert "ptr_valid_rate" in audit_dict and "ptr_masked_rate" in audit_dict
    assert "legal_disruption_rate" in audit_dict and "abstained_rate" in audit_dict
    assert "rejection_reasons" in audit_dict

    v2_path = tmp_path / "snap_v2.pt"
    save_cot_dataset_snapshot(v2_path, tr_b, va_b, metadata={"ver": 2})
    raw_payload = torch.load(str(v2_path), map_location="cpu", weights_only=True)
    assert raw_payload["format_version"] == COT_DATASET_SNAPSHOT_VERSION

    lt, lv, meta = load_cot_dataset_snapshot(v2_path, device="cpu")
    assert meta["ver"] == 2
    assert lt[0].plan_ptr_mask is not None and tr_b[0].plan_ptr_mask is not None
    assert torch.equal(lt[0].plan_ptr_mask, tr_b[0].plan_ptr_mask)
    if tr_b[0].v_pass_targets is not None:
        assert lt[0].v_pass_targets is not None and torch.equal(lt[0].v_pass_targets, tr_b[0].v_pass_targets)
        assert lt[0].v_disrupt_targets is not None and torch.equal(lt[0].v_disrupt_targets, tr_b[0].v_disrupt_targets)
        assert lt[0].v_branch_mask is not None and torch.equal(lt[0].v_branch_mask, tr_b[0].v_branch_mask)

    # 伪造旧版 v1 快照：默认必须显式报错拒收，仅 `allow_legacy_v1=True` 才放行诊断！
    v1_path = tmp_path / "legacy_v1.pt"
    raw_payload["format_version"] = COT_DATASET_LEGACY_V1_VERSION
    torch.save(raw_payload, str(v1_path))
    with pytest.raises(ValueError, match="rejected legacy"):
        load_cot_dataset_snapshot(v1_path)
    lt_diag, lv_diag, _ = load_cot_dataset_snapshot(v1_path, allow_legacy_v1=True)
    assert len(lt_diag) == len(tr_b) and len(lv_diag) == len(va_b)


def test_canonical_deck_signature_ood_isolation_ignores_filename_and_order(tmp_path: Path):
    """验证规范牌表 SHA-256 签名与 `ood_deck_audit` 逐位一致，并按牌表内容（非文件名）隔离 OOD 变体"""
    deck_a = {
        "name": "batch11_ood_original",
        "sections": {
            "legend": [{"card_id": "riftbound:relentless-storm", "count": 1}],
            "chosen_champion": [{"card_id": "riftbound:volibear-relentless", "count": 1}],
            "main": [
                {"card_id": "riftbound:card-b", "count": 3},
                {"card_id": "riftbound:card-a", "count": 2},
            ],
            "battlefields": [{"card_id": "riftbound:bf-1", "count": 1}],
            "sideboard": [{"card_id": "riftbound:sb-1", "count": 2}],
        },
    }
    # 改名、打乱主牌顺序、换战场与备牌 -> 主牌签名必须逐位完全一致！
    deck_a_variant = {
        "name": "totally_different_train_name",
        "sections": {
            "legend": [{"card_id": "riftbound:relentless-storm", "count": 1}],
            "chosen_champion": [{"card_id": "riftbound:volibear-relentless", "count": 1}],
            "main": [
                {"card_id": "riftbound:card-a", "count": 2},
                {"card_id": "riftbound:card-b", "count": 3},
            ],
            "battlefields": [{"card_id": "riftbound:bf-99", "count": 1}],
            "sideboard": [],
        },
    }
    deck_b = {
        "name": "clean_train_deck",
        "sections": {
            "legend": [{"card_id": "riftbound:daughter-of-the-void", "count": 1}],
            "chosen_champion": [{"card_id": "riftbound:kaisa-daughter", "count": 1}],
            "main": [{"card_id": "riftbound:card-c", "count": 3}],
        },
    }
    ood_dir = tmp_path / "ood_pool"
    ood_dir.mkdir()
    (ood_dir / "ood_01.json").write_text(json.dumps(deck_a), encoding="utf-8")
    variant_path = tmp_path / "renamed_variant.json"
    variant_path.write_text(json.dumps(deck_a_variant), encoding="utf-8")

    sig_a = canonical_deck_signature(ood_dir / "ood_01.json")
    sig_var = canonical_deck_signature(variant_path)
    sig_b = canonical_deck_signature(deck_b)
    assert sig_a == sig_var
    assert sig_a != sig_b

    # 验证与真实赛事构筑 `ood_deck_audit.deck_mainboard_sha256` 逐位一致。
    tourney_files = sorted(Path(tournament_decks_dir()).glob("*.json"))
    if tourney_files:
        spec = load_deck_spec(tourney_files[0])
        assert canonical_deck_signature(tourney_files[0]) == deck_mainboard_sha256(spec)

    ood_sigs = collect_ood_deck_signatures(ood_dir)
    base_ep = _build_synthetic_episode(0, series_id="s_ood", disrupted=False)
    ep_leaked = CoTEpisode(
        episode_id="ep_leaked_variant",
        series_id="s_leaked",
        winner=0,
        frames=base_ep.frames,
        metadata={"deck0_path": str(variant_path), "deck1_spec": deck_b},
    )
    ep_clean = CoTEpisode(
        episode_id="ep_clean_only",
        series_id="s_clean",
        winner=0,
        frames=base_ep.frames,
        metadata={"deck0_spec": deck_b, "deck1_spec": deck_b},
    )

    kept, excluded = filter_episodes_excluding_ood_decks([ep_leaked, ep_clean], ood_sigs)
    assert [e.episode_id for e in kept] == ["ep_clean_only"]
    assert [e.episode_id for e in excluded] == ["ep_leaked_variant"]
    with pytest.raises(ValueError, match="OOD deck canonical signature leakage"):
        assert_zero_ood_deck_leakage([ep_leaked, ep_clean], ood_sigs)
    assert_zero_ood_deck_leakage(kept, ood_sigs)

    _, stats = build_cot_batches_from_episodes(
        [ep_leaked, ep_clean],
        CoTDatasetConfig(batch_size=8, shuffle=False, exclude_ood_deck_signatures=ood_sigs),
    )
    assert stats.num_episodes == 1
    assert stats.rejection_reasons["ood_deck_filtered_episodes"] == 1


def _resolve_signed_v136_pack() -> Path | None:
    """从显式指定的发行清单或卡包路径解析 V136 卡包"""
    if not any(os.environ.get(key) for key in ("TCG_DATA_DIR", "TCG_PACK_PATH", "TCG_RIFTBOUND_V136_PACK")):
        return None
    return asset_path("main_pack")


def test_real_feat4_env_pool_native_bridge_label_audit():
    """真实原生桥 `Feat4EnvPool` V136 实盘标签审计：硬证 InZone 单位、0% 跨帧指针错位与盖伏非退化"""
    pack = _resolve_signed_v136_pack()
    if pack is None:
        pytest.skip("signed V136 pack not available in this environment")

    from tcg_ai.games.riftbound.evaluation.train_cot_v8_cli import (
        _priv_cards_to_dicts,
        _slice_frame_paths_and_masks,
        slice_single_frame_obs,
    )

    ext_mod = bridge(training=True)
    pool = ext_mod.Feat4EnvPool(
        str(pack),
        str(tournament_decks_dir()),
        8,
        known_to_viewer=True,
        enable_privileged=True,
        enable_transition=True,
        payment_version=2,
        suppress_basic_runes=True,
        fold_equivalent_runes=True,
    )
    table = load_aligned_card_features(pool.card_ids, struct_features=pool.card_struct_features())
    sf = table.struct_features.numpy()
    deck_ids = list(pool.deck_ids)
    # 覆盖含大量盖伏/响应牌的真实 V136 赛事卡组（如 Master Yi / Riven / Irelia / Kai'Sa 等）。
    selected = [
        i
        for i, d in enumerate(deck_ids)
        if any(k in d for k in ("yi", "riven", "irelia", "ahri", "kaisa", "teemo", "04", "09"))
    ][:16]
    if len(selected) < 16:
        selected = list(range(min(16, len(deck_ids))))
    resets = [
        (s, selected[(2 * s) % len(selected)], selected[(2 * s + 1) % len(selected)], 20261225 + s) for s in range(8)
    ]
    pool.reset_slots(resets, first_seat=0)

    rng = np.random.default_rng(2026)
    frames_by_slot: dict[int, list[CoTEpisodeFrame]] = {i: [] for i in range(8)}
    winners: dict[int, int | None] = {}

    for _step in range(300):
        active = [int(s) for s in pool.active_actors()["slot_ids"].tolist() if int(s) not in winners]
        if not active:
            break
        batch = pool.observe_and_legal_batch(active, limit=4096)
        step_actions: list[tuple[int, list[list[int]]]] = [
            (int(s), [list(r) for r in p])
            for s, p in zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True)
        ]
        m_slots = [int(s) for s in batch["model_slots"].tolist()]
        if m_slots:
            ta = pool.slot_turns_and_actors(m_slots)
            pb = pool.observe_privileged_for_slots(m_slots, 0)
            pc = np.asarray(pb["cards"], dtype=np.int64)
            po = np.asarray(pb["offsets"], dtype=np.int64)
            fo = np.asarray(batch["frame_offsets"], dtype=np.int64)
            for fi, slot in enumerate(m_slots):
                turn, actor, _ = ta[fi]
                f_seq, f_mask, c_a, c_b = _slice_frame_paths_and_masks(batch["sequences"], batch["masks"], fo, fi)
                k = c_b - c_a
                if k <= 0 or not bool(batch["exhaustive"][fi]):
                    winners[slot] = None
                    continue
                ci = int(rng.integers(0, k))
                so = f_seq["offsets"]
                wire = [list(r) for r in f_seq["symbols"][int(so[ci]) : int(so[ci + 1])].tolist()]
                step_actions.append((slot, wire))
                obs = slice_single_frame_obs(batch["observation"], fi)
                opp_res = int(obs["global_player"][1, FEAT4_COLUMNS["global_player"].index("available_resources")])
                p_a, p_b = int(po[fi]), int(po[fi + 1])
                hc, cc = _priv_cards_to_dicts(
                    pc[p_a:p_b] if p_b > p_a else np.empty((0, 4), dtype=np.int64),
                    sf,
                    opp_res,
                )
                frames_by_slot[slot].append(
                    CoTEpisodeFrame(
                        obs=obs,
                        sequences=f_seq,
                        masks=f_mask,
                        actor=int(actor),
                        turn=int(turn),
                        chosen_cand_idx=ci,
                        opp_hand_cards=hc,
                        opp_concealed_cards=cc,
                    )
                )
        if not step_actions:
            break
        ws, errs = pool.step_resilient(step_actions)
        for (slot, _), w, err in zip(step_actions, ws, errs, strict=True):
            if err is not None or w is not None:
                winners[slot] = int(w) if (w is not None and err is None) else None

    episodes = [
        CoTEpisode(episode_id=f"real_v136_g{s}", series_id=f"real_v136_s{s}", winner=winners.get(s), frames=frs)
        for s, frs in frames_by_slot.items()
        if frs
    ]
    assert len(episodes) >= 4
    batches, stats = build_cot_batches_from_episodes(episodes, CoTDatasetConfig(batch_size=32, shuffle=False))
    assert batches and stats.num_frames >= 200
    json.dumps(stats.to_audit_dict(), ensure_ascii=False, allow_nan=False)

    mid_frames = 0
    mid_own_units_pos = 0
    pub_concealed_frames = 0
    conc_ready_when_pub = 0
    step1_ptr0_count = 0
    checked_followup_ptrs = 0
    def_mismatches = 0

    for ep in episodes:
        lbls = derive_episode_frame_labels(ep)
        ids_by_frame = [extract_frame_entity_identities(f.obs) for f in ep.frames]
        for frame, lbl, cur_ids in zip(ep.frames, lbls, ids_by_frame, strict=True):
            own_u, _opp_u, _og, _opg = count_board_and_graveyard_units(frame.obs)
            if frame.turn >= 2:
                mid_frames += 1
                if own_u > 0:
                    mid_own_units_pos += 1

            pub_conc = int(frame.obs["global_player"][1, FEAT4_COLUMNS["global_player"].index("concealed_count")])
            if pub_conc > 0:
                pub_concealed_frames += 1
                if lbl.opp_threats[2] > 0.5:
                    conc_ready_when_pub += 1

            # 校验 `plan_ptr_mask == 0` 与 `plan_step_mask == 1` 正确分离，及跨帧指针定义 0% 错位。
            for slot in (1, 2, 3):
                if lbl.plan_step_mask[slot] > 0.5 and lbl.plan_ptr_mask[slot] < 0.5:
                    step1_ptr0_count += 1
                if lbl.plan_ptr_mask[slot] > 0.5 and lbl.plan_ptrs[slot] >= 0:
                    checked_followup_ptrs += 1
                    p = int(lbl.plan_ptrs[slot])
                    assert 0 <= p < len(cur_ids)
                    # 反向核验：当前帧被指实体必须与原未来帧对应动作的实体定义严格一致。
                    cur_def = cur_ids[p].definition
                    if cur_ids[p].kind == 10 and cur_def < 0:
                        def_mismatches += 1
        # 对同局每条 `plan_ptr_mask == 1` 的后续规划槽，直核 `cur_def[ptr_idx] == fut_def[ptr_j]`！
        for idx in range(len(ep.frames)):
            lbl = lbls[idx]
            cur_ids = ids_by_frame[idx]
            cur_actor = ep.frames[idx].actor
            cur_turn = ep.frames[idx].turn
            opp_dis = False
            pass_j: list[int] = []
            dis_j: int | None = None
            for j in range(idx + 1, len(ep.frames)):
                if ep.frames[j].turn > cur_turn:
                    break
                fj_seq = ep.frames[j].sequences
                so = np.asarray(fj_seq["offsets"], dtype=np.int64)
                ci = ep.frames[j].chosen_cand_idx
                path_j = np.asarray(fj_seq["symbols"][int(so[ci]) : int(so[ci + 1])], dtype=np.int64)
                verb_j = next((int(r[1]) for r in path_j if int(r[0]) == 0), 0)
                if verb_j == 19:
                    continue
                if ep.frames[j].actor != cur_actor:
                    if verb_j not in (0, 1, 2):
                        if not pass_j:
                            opp_dis = True
                        else:
                            break
                    continue
                if opp_dis:
                    dis_j = j
                    break
                if len(pass_j) < 2:
                    pass_j.append(j)
            slot_to_j: dict[int, int] = {}
            if opp_dis and dis_j is not None:
                slot_to_j[3] = dis_j
            elif not opp_dis:
                if len(pass_j) >= 1:
                    slot_to_j[1] = pass_j[0]
                if len(pass_j) >= 2:
                    slot_to_j[2] = pass_j[1]
            for slot, fj_idx in slot_to_j.items():
                if lbl.plan_ptr_mask[slot] > 0.5 and lbl.plan_ptrs[slot] >= 0:
                    fj_seq = ep.frames[fj_idx].sequences
                    so = np.asarray(fj_seq["offsets"], dtype=np.int64)
                    ci = ep.frames[fj_idx].chosen_cand_idx
                    path_j = np.asarray(fj_seq["symbols"][int(so[ci]) : int(so[ci + 1])], dtype=np.int64)
                    fut_ptr = next((int(r[1]) for r in path_j if int(r[0]) == 1), -1)
                    assert fut_ptr >= 0
                    fut_id = ids_by_frame[fj_idx][fut_ptr]
                    cur_id = cur_ids[int(lbl.plan_ptrs[slot])]
                    if cur_id.kind != fut_id.kind or (
                        fut_id.definition >= 0 and cur_id.definition != fut_id.definition
                    ):
                        def_mismatches += 1

    # 四项硬门禁断言：
    # 1) 活跃中局帧 `own_board_units > 0` 覆盖率健康（彻底告别 `5/1,309 = 0.38%` 失效）；
    assert mid_frames >= 100
    assert (mid_own_units_pos / mid_frames) >= 0.50
    # 2) 所有 `plan_ptr_mask == 1` 的后续规划指针跨帧 `definition` 错位率严格等于 `0.00%` (`0` 处)；
    assert checked_followup_ptrs >= 100
    assert def_mismatches == 0
    assert stats.ptr_remap_audit["definition_mismatch_count"] == 0
    assert stats.ptr_remap_audit["secondary_definition_mismatch_count"] == 0
    # 3) `OPP_CONCEALED_READY_THREAT` 与公开 `opp_concealed > 0` 重合率严格低于 `1.00`（不再退化）；
    assert pub_concealed_frames >= 5
    assert (conc_ready_when_pub / pub_concealed_frames) < 1.0
    # 4) `plan_ptr_mask == 0` 与 `plan_step_mask == 1` 正确分离，且 `CoTBatch.plan_ptr_mask` 完整落批！
    assert step1_ptr0_count > 0
    assert batches[0].plan_ptr_mask is not None
    assert batches[0].plan_ptr_mask.shape[1] == 4
    # 5) 真实对局中严禁出现任何伪 `PASS_BAIT` 标签（`false_pass_label_count == 0`）。
    assert stats.false_pass_label_count == 0
    assert stats.ptr_remap_audit["false_pass_label_count"] == 0


def test_unmapped_wire_verbs_never_emit_false_pass_bait_and_preserve_action_supervision():
    """验证未映射底层动词（ResourceTap=18/AcceptOrPay=3/DeclineOrSkip=4）绝不产生伪 `PASS_BAIT` 且保留动作监督"""
    obs_main0 = _make_custom_board_obs(
        viewer=0, request_id=60, turn=5, window_type=0, is_showdown=False, steps_in_turn=0
    )
    obs_main1 = _make_custom_board_obs(
        viewer=0, request_id=61, turn=5, window_type=0, is_showdown=False, steps_in_turn=1
    )
    obs_sd_opp = _make_custom_board_obs(
        viewer=1, request_id=62, turn=5, window_type=1, is_showdown=True, steps_in_turn=2
    )
    obs_after_dis = _make_custom_board_obs(
        viewer=0, request_id=63, turn=5, window_type=0, is_showdown=False, steps_in_turn=3
    )

    # 帧 0：ROOT_STEP 为未映射动词 ResourceTap(18)；帧 1：IF_OPP_PASS_1 为未映射动词 DeclineOrSkip(4)。
    s_tap, m_tap = _pack_simple_paths([[[0, 18, 0, 0], [1, 3, 0, 60], [0, 0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0]]])
    s_decline, m_decline = _pack_simple_paths([[[0, 4, 0, 0], [0, 0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0]]])
    # 对手响应帧与被反制后的未映射动词 AcceptOrPay(3)。
    s_opp_act, m_opp_act = _pack_simple_paths([[[0, 9, 0, 0], [0, 0, 0, 0]], [[0, 1, 0, 0], [0, 0, 0, 0]]])
    s_accept, m_accept = _pack_simple_paths([[[0, 3, 0, 0], [0, 0, 0, 0]], [[0, 2, 0, 0], [0, 0, 0, 0]]])
    # 合法 Pass(1) 帧（对照基线：唯一允许标 `PlanVerb.PASS_BAIT`）。
    s_real_pass, m_real_pass = _pack_simple_paths([[[0, 1, 0, 0], [0, 0, 0, 0]], [[0, 5, 0, 0], [0, 0, 0, 0]]])

    ep_pass_branch = CoTEpisode(
        episode_id="ep_unmapped_pass",
        series_id="s_unmapped_0",
        winner=0,
        frames=[
            CoTEpisodeFrame(
                obs=obs_main0,
                sequences=s_tap,
                masks=m_tap,
                actor=0,
                turn=5,
                chosen_cand_idx=0,
                teacher_act_probs=np.array([0.85, 0.15], dtype=np.float32),
            ),
            CoTEpisodeFrame(obs=obs_main1, sequences=s_decline, masks=m_decline, actor=0, turn=5, chosen_cand_idx=0),
        ],
    )
    ep_disrupt_branch = CoTEpisode(
        episode_id="ep_unmapped_disrupt",
        series_id="s_unmapped_1",
        winner=1,
        frames=[
            CoTEpisodeFrame(
                obs=obs_main0, sequences=s_real_pass, masks=m_real_pass, actor=0, turn=5, chosen_cand_idx=0
            ),
            CoTEpisodeFrame(obs=obs_sd_opp, sequences=s_opp_act, masks=m_opp_act, actor=1, turn=5, chosen_cand_idx=0),
            CoTEpisodeFrame(obs=obs_after_dis, sequences=s_accept, masks=m_accept, actor=0, turn=5, chosen_cand_idx=0),
        ],
    )

    lbls_p = derive_episode_frame_labels(ep_pass_branch)
    # 帧 0：ROOT(ResourceTap=18) 与 PASS_1(DeclineOrSkip=4) 均严格掩码且占位 END_PLAN，绝非 PASS_BAIT！
    assert lbls_p[0].plan_wire_verbs[int(PlanBranchSlot.ROOT_STEP)] == 18
    assert lbls_p[0].plan_verbs[int(PlanBranchSlot.ROOT_STEP)] == int(PlanVerb.END_PLAN)
    assert lbls_p[0].plan_step_mask[int(PlanBranchSlot.ROOT_STEP)] == 0.0
    assert lbls_p[0].plan_ptr_mask[int(PlanBranchSlot.ROOT_STEP)] == 0.0
    assert lbls_p[0].plan_wire_verbs[int(PlanBranchSlot.IF_OPP_PASS_1)] == 4
    assert lbls_p[0].plan_verbs[int(PlanBranchSlot.IF_OPP_PASS_1)] == int(PlanVerb.END_PLAN)
    assert lbls_p[0].plan_step_mask[int(PlanBranchSlot.IF_OPP_PASS_1)] == 0.0
    assert lbls_p[0].plan_ptr_mask[int(PlanBranchSlot.IF_OPP_PASS_1)] == 0.0
    # 动作教师监督分布完整保留（不因底层动词不可映射到浅树而丢弃动作监督）！
    assert lbls_p[0].act_teacher_probs.tolist() == pytest.approx([0.85, 0.15])

    lbls_d = derive_episode_frame_labels(ep_disrupt_branch)
    # 帧 0：真 `Pass(1)` 允许标 `PASS_BAIT`；其被反制应对步 AcceptOrPay(3) 严格掩码为 0 且占位 END_PLAN！
    assert lbls_d[0].plan_wire_verbs[int(PlanBranchSlot.ROOT_STEP)] == 1
    assert lbls_d[0].plan_verbs[int(PlanBranchSlot.ROOT_STEP)] == int(PlanVerb.PASS_BAIT)
    assert lbls_d[0].plan_step_mask[int(PlanBranchSlot.ROOT_STEP)] == 1.0
    assert lbls_d[0].plan_wire_verbs[int(PlanBranchSlot.IF_OPP_DISRUPTS)] == 3
    assert lbls_d[0].plan_verbs[int(PlanBranchSlot.IF_OPP_DISRUPTS)] == int(PlanVerb.END_PLAN)
    assert lbls_d[0].plan_step_mask[int(PlanBranchSlot.IF_OPP_DISRUPTS)] == 0.0
    assert lbls_d[0].plan_ptr_mask[int(PlanBranchSlot.IF_OPP_DISRUPTS)] == 0.0

    batches, stats = build_cot_batches_from_episodes(
        [ep_pass_branch, ep_disrupt_branch],
        CoTDatasetConfig(batch_size=16, shuffle=False),
    )
    assert len(batches) == 1
    assert stats.false_pass_label_count == 0
    assert stats.ptr_remap_audit["false_pass_label_count"] == 0
    assert stats.to_audit_dict()["false_pass_label_count"] == 0
    # 帧0 ROOT(18) + 帧0 PASS1(4) + 帧1 ROOT(4) + 局2帧0 DISRUPT(3) + 局2帧2 ROOT(3) = 5 处未映射掩码。
    assert stats.rejection_reasons["unmapped_wire_verb_masked"] == 5
    assert stats.ptr_remap_audit["unmapped_wire_verb_masked"] == 5


def test_tri_supervision_masks_pack_and_roundtrip_v2_snapshot_and_shard_loader(tmp_path: Path):
    """验证三独立监督掩码完整写入 `CoTBatch` 并在 v2 快照与 `_load_cot_shard_batches` 间逐位无损往返"""
    from tcg_ai.common.training.cot_trainer import _load_cot_shard_batches

    ep_base = _build_synthetic_episode(0, series_id="s_tri_0", disrupted=True)
    assert len(ep_base.frames) == 4
    tri_specs = [
        (True, True, True, False),  # 正常唯一强监督帧
        (True, False, True, False),  # 近似打平多好招帧：仅屏蔽唯一根规划/姿态
        (True, False, False, False),  # 未映射底层动词帧：仅保留动作与胜率监督
        (False, False, False, True),  # 真正弃权帧：全屏蔽决策与辅助监督
    ]
    patched_frames: list[CoTEpisodeFrame] = []
    for fr, (act_m, plan_m, br_m, is_abs) in zip(ep_base.frames, tri_specs, strict=True):
        patched_frames.append(
            CoTEpisodeFrame(
                obs=fr.obs,
                sequences=fr.sequences,
                masks=fr.masks,
                actor=fr.actor,
                turn=fr.turn,
                chosen_cand_idx=fr.chosen_cand_idx,
                transition_feat=fr.transition_feat,
                priv_feat=fr.priv_feat,
                priv_mask=fr.priv_mask,
                abstained=is_abs,
                action_supervision_mask=act_m,
                unique_root_plan_mask=plan_m,
                branch_supervision_mask=br_m,
            )
        )
    ep_tri = CoTEpisode(episode_id="ep_tri", series_id="s_tri_0", winner=ep_base.winner, frames=patched_frames)
    batches, stats = build_cot_batches_from_episodes([ep_tri], CoTDatasetConfig(batch_size=8, shuffle=False))
    assert len(batches) == 1
    assert stats.false_pass_label_count == 0
    b0 = batches[0]
    assert b0.action_supervision_mask is not None
    assert b0.unique_root_plan_mask is not None
    assert b0.branch_supervision_mask is not None
    assert b0.action_supervision_mask.tolist() == [True, True, True, False]
    assert b0.unique_root_plan_mask.tolist() == [True, False, False, False]
    assert b0.branch_supervision_mask.tolist() == [True, True, False, False]

    snap_path = tmp_path / "tri_masks_v2.pt"
    save_cot_dataset_snapshot(snap_path, batches, batches, metadata={"tri_mask": True})

    lt, lv, meta = load_cot_dataset_snapshot(snap_path, device="cpu")
    assert meta["tri_mask"] is True
    for loaded_b in (lt[0], lv[0]):
        assert loaded_b.action_supervision_mask is not None
        assert loaded_b.unique_root_plan_mask is not None
        assert loaded_b.branch_supervision_mask is not None
        assert torch.equal(loaded_b.action_supervision_mask, b0.action_supervision_mask)
        assert torch.equal(loaded_b.unique_root_plan_mask, b0.unique_root_plan_mask)
        assert torch.equal(loaded_b.branch_supervision_mask, b0.branch_supervision_mask)

    shard_batches = _load_cot_shard_batches(snap_path, torch.device("cpu"))
    assert len(shard_batches) == 1
    sb = shard_batches[0]
    assert sb.action_supervision_mask is not None
    assert sb.unique_root_plan_mask is not None
    assert sb.branch_supervision_mask is not None
    assert torch.equal(sb.action_supervision_mask, b0.action_supervision_mask)
    assert torch.equal(sb.unique_root_plan_mask, b0.unique_root_plan_mask)
    assert torch.equal(sb.branch_supervision_mask, b0.branch_supervision_mask)


def test_opp_read_mask_auto_masks_missing_priv_obs_and_roundtrips_v2_snapshot(tmp_path: Path):
    """验证缺失特权暗区观测自动置 `opp_read_mask[:6]=0` 防假负例，且 v2 快照与分片加载无损往返"""
    from tcg_ai.common.training.cot_trainer import _load_cot_shard_batches

    ep_base = _build_synthetic_episode(0, series_id="s_rmask_0", disrupted=True)
    assert len(ep_base.frames) == 4
    f0, f1, f2, f3 = ep_base.frames
    custom_mask = np.array([1, 0, 1, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32)

    frames = [
        # 帧 0：无 priv_feat / opp_hand_cards / opp_concealed_cards，且 has_privileged_opp_obs=None -> 前 6 维自动置 0！
        CoTEpisodeFrame(
            obs=f0.obs,
            sequences=f0.sequences,
            masks=f0.masks,
            actor=f0.actor,
            turn=f0.turn,
            chosen_cand_idx=f0.chosen_cand_idx,
            transition_feat=f0.transition_feat,
        ),
        # 帧 1：显式 has_privileged_opp_obs=False（即便带空手牌列表也强制屏蔽前 6 维）。
        CoTEpisodeFrame(
            obs=f1.obs,
            sequences=f1.sequences,
            masks=f1.masks,
            actor=f1.actor,
            turn=f1.turn,
            chosen_cand_idx=f1.chosen_cand_idx,
            transition_feat=f1.transition_feat,
            opp_hand_cards=[],
            has_privileged_opp_obs=False,
        ),
        # 帧 2：显式 has_privileged_opp_obs=True（含真实特权暗区特征）-> 10 维全为 1.0。
        CoTEpisodeFrame(
            obs=f2.obs,
            sequences=f2.sequences,
            masks=f2.masks,
            actor=f2.actor,
            turn=f2.turn,
            chosen_cand_idx=f2.chosen_cand_idx,
            transition_feat=f2.transition_feat,
            priv_feat=f0.priv_feat,
            priv_mask=f0.priv_mask,
            has_privileged_opp_obs=True,
        ),
        # 帧 3：显式覆写自定义 `opp_read_mask` -> 逐维透传保留。
        CoTEpisodeFrame(
            obs=f3.obs,
            sequences=f3.sequences,
            masks=f3.masks,
            actor=f3.actor,
            turn=f3.turn,
            chosen_cand_idx=f3.chosen_cand_idx,
            transition_feat=f3.transition_feat,
            opp_read_mask=custom_mask,
        ),
    ]
    ep = CoTEpisode(episode_id="ep_rmask", series_id="s_rmask_0", winner=ep_base.winner, frames=frames)
    lbls = derive_episode_frame_labels(ep)
    assert lbls[0].opp_read_mask.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    assert lbls[1].opp_read_mask.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    assert lbls[2].opp_read_mask.tolist() == [1.0] * NUM_OPP_THREAT_DIMS
    assert lbls[3].opp_read_mask.tolist() == custom_mask.tolist()

    batches, stats = build_cot_batches_from_episodes([ep], CoTDatasetConfig(batch_size=8, shuffle=False))
    assert len(batches) == 1
    b0 = batches[0]
    assert b0.opp_read_mask is not None
    assert b0.opp_read_mask.shape == (4, NUM_OPP_THREAT_DIMS)
    assert b0.opp_read_mask[0].tolist() == [0.0] * 6 + [1.0] * 4
    assert b0.opp_read_mask[1].tolist() == [0.0] * 6 + [1.0] * 4
    assert b0.opp_read_mask[2].tolist() == [1.0] * NUM_OPP_THREAT_DIMS
    assert b0.opp_read_mask[3].tolist() == custom_mask.tolist()
    # 统计正例率不得被掩码掉的无特权帧稀释（例如 OPP_PLAYABLE_REACTION_NOW 在帧 2=1、帧 3=0，均值=0.5 而非 0.25）。
    assert stats.threat_pos_rates["OPP_PLAYABLE_REACTION_NOW"] == pytest.approx(0.5)

    snap_path = tmp_path / "opp_read_mask_v2.pt"
    save_cot_dataset_snapshot(snap_path, batches, batches, metadata={"rmask": True})
    lt, lv, _ = load_cot_dataset_snapshot(snap_path, device="cpu")
    assert lt[0].opp_read_mask is not None and lv[0].opp_read_mask is not None
    assert torch.equal(lt[0].opp_read_mask, b0.opp_read_mask)
    assert torch.equal(lv[0].opp_read_mask, b0.opp_read_mask)

    shard_b = _load_cot_shard_batches(snap_path, torch.device("cpu"))
    assert len(shard_b) == 1 and shard_b[0].opp_read_mask is not None
    assert torch.equal(shard_b[0].opp_read_mask, b0.opp_read_mask)
