"""V8.5 思维链一键实盘采集 + 离线三阶段训练 + 旁路落盘与中文复盘样本 CLI。

支持两种运行模式：
1. `--smoke` 纯 CPU 快速端到端闭环模式：构造 50/50 闭表/开表合成多局轨迹 ->
   `cot_dataset.py` 零泄漏切分与打包 -> `CoTTrainer.fit()`（Stage A -> B -> C）->
   非平凡留费帧（`opp_avail_res >= 2 & opp_hidden_hand >= 1`）独立 AUC 评测 ->
   `save_cot_adapter` 落盘 `cot_v8_adapter.v1` `.safetensors` -> 导出 3 条
   `riftbound.cot_coach_card.v1` 中文复盘卡片与完整 JSON 战报。
2. 实盘 `--num-games` 采集与试训模式：挂载真实 `V4Model`（如 `u13723`）与
   `Feat4EnvPool(enable_privileged=True, enable_transition=True, payment_version=2)`
   采集 50/50 闭表/开表对局，直连三阶段训练并输出可直接挂给工作台
   `TCG_COT_ADAPTER_PATH` 的纯 CoT 旁路权重。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from tcg_ai.common.features.actions import PackedPaths
from tcg_ai.common.features.batch import FEAT4_COLUMNS, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.config import FEAT4_ABI_VERSION, V4ModelConfig
from tcg_ai.common.models.cot_v8 import (
    CORE_OPP_THREAT_INDICES,
    NUM_OPP_THREAT_DIMS,
    OPP_THREAT_NAMES,
    BeliefPlanCoTWrapper,
    CoTConfig,
    PlanVerb,
    StanceKind,
    extract_frame_headers,
)
from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.training.cot_trainer import (
    CoTBatch,
    CoTTrainConfig,
    CoTTrainer,
    save_cot_adapter,
)
from tcg_ai.games.riftbound.adapters.cot_coach import format_cot_coach_cards_from_output
from tcg_ai.games.riftbound.evaluation.cot_dataset import (
    CoTDatasetConfig,
    CoTEpisode,
    CoTEpisodeFrame,
    build_train_val_cot_batches,
    load_cot_dataset_snapshot,
    save_cot_dataset_snapshot,
)
from tcg_ai.games.riftbound.evaluation.v8_probe import compute_binary_auc

_P_AVAIL_RES = FEAT4_COLUMNS["global_player"].index("available_resources")
_P_HIDDEN_HAND = FEAT4_COLUMNS["global_player"].index("hidden_hand_count")
_G_TURN = FEAT4_COLUMNS["global"].index("turn")

_TOKEN_INDEXED_TABLES = (
    "history_event",
    "quotes",
    "activation_quotes",
    "cost_modifiers",
    "already_selected_order",
    "produced_energy",
)
_FRAME_INDEXED_TABLES = (
    "ordered_targets",
    "opp_pool",
    "known_deck_positions",
    "revealed_faces",
)

# `pack_store.rs` 64 维静态卡牌结构特征列索引（用于真实 `Feat4EnvPool` 特权暗手解析）。
_SF_ENERGY_NORM = 1
_SF_MIGHT_NORM = 3
_SF_IS_UNIT = 16
_SF_IS_SPELL = 17
_SF_IS_REACTION = 58
_SF_IS_ACTION = 59
_SF_IS_HIDDEN = 60


def disable_window_residual(wrapper: BeliefPlanCoTWrapper) -> list[Any]:
    """将 `wrapper.window_residual` 冻结为严格零参数恒等映射，对齐 `#84` 实测更优更快构型

    保持 `window_residual.*` 全部参数键完整（全零张量），确保 `save_cot_adapter` /
    `load_cot_adapter(..., strict=True)` 与工作台 `TCG_COT_ADAPTER_PATH` 100% 键名兼容，
    同时跳过前向 Embedding 投影以获得更快训练/推理速度。

    Args:
        wrapper: 目标 `BeliefPlanCoTWrapper` 实例。

    Returns:
        已注册的零梯度反向钩子句柄列表。
    """
    handles: list[Any] = []
    with torch.no_grad():
        for param in wrapper.window_residual.parameters():
            param.zero_()
    for param in wrapper.window_residual.parameters():
        handles.append(param.register_hook(lambda grad: torch.zeros_like(grad)))

    def _identity_window_forward(h: Tensor, _global_rows: Tensor) -> Tensor:
        return h

    wrapper.window_residual.forward = _identity_window_forward  # type: ignore[method-assign]
    return handles


def slice_single_frame_obs(batch_obs: Mapping[str, Any], frame_idx: int) -> dict[str, Any]:
    """从多帧 `feat4` 批量观察中无损切出单帧标准 `feat4` 观察字典

    Args:
        batch_obs: 来自 `Feat4EnvPool.observe_and_legal_batch(... )["observation"]` 的批量观察。
        frame_idx: 目标帧在批次中的 0-based 行号。

    Returns:
        包含完整 19 张 `feat4` 表（及可选 `own_pool`/`feat4.1` 协同表）的单帧观察字典。

    Raises:
        IndexError: `frame_idx` 越界。
    """
    inner = batch_obs.get("observation", batch_obs)
    frames_all = np.asarray(inner["frames"], dtype=np.uint64)
    n_frames = int(frames_all.shape[0])
    if frame_idx < 0 or frame_idx >= n_frames:
        raise IndexError(f"frame_idx {frame_idx} out of range for {n_frames} frames")

    row = frames_all[frame_idx].copy()
    tok_a = int(row[3])
    tok_len = int(row[4])
    tok_b = tok_a + tok_len
    bucket = int(row[6])
    rel_a = int(row[7])
    rel_all = np.asarray(inner["rel_bitmask_u16"], dtype=np.uint16)
    rel_b = int(frames_all[frame_idx + 1, 7]) if frame_idx + 1 < n_frames else int(rel_all.shape[0])

    page_a = int(row[8])
    page_cnt = int(row[9])
    pages_all = np.asarray(inner["pages"], dtype=np.uint64)
    pages_sub = pages_all[page_a : page_a + page_cnt].copy()
    page_keys_all = np.asarray(inner["page_keys"], dtype=np.uint64)
    if page_cnt > 0:
        key_a = int(pages_sub[0, 1])
        key_b = int(pages_sub[-1, 1] + pages_sub[-1, 2])
        page_keys_sub = page_keys_all[key_a:key_b].copy()
        pages_sub[:, 0] = 0
        pages_sub[:, 1] -= np.uint64(key_a)
    else:
        page_keys_sub = np.empty((0, 4), dtype=np.uint64)

    row[3] = 0
    row[7] = 0
    row[8] = 0

    single: dict[str, Any] = {
        "abi": FEAT4_ABI_VERSION,
        "frames": row.reshape(1, -1),
        "bucket_counts": np.array([[bucket, 1]], dtype=np.uint64),
        "global": np.asarray(inner["global"], dtype=np.int64)[frame_idx : frame_idx + 1].copy(),
        "global_player": np.asarray(inner["global_player"], dtype=np.int64)[2 * frame_idx : 2 * frame_idx + 2].copy(),
        "token_header": np.asarray(inner["token_header"], dtype=np.int64)[tok_a:tok_b].copy(),
        "entity_dyn": np.asarray(inner["entity_dyn"], dtype=np.int64)[tok_a:tok_b].copy(),
        "rel_bitmask_u16": rel_all[rel_a:rel_b].copy(),
        "pages": pages_sub,
        "page_keys": page_keys_sub,
    }

    for name in _TOKEN_INDEXED_TABLES:
        arr = np.asarray(inner[name], dtype=np.int64)
        if arr.size > 0:
            sel = (arr[:, 0] >= tok_a) & (arr[:, 0] < tok_b)
            sub = arr[sel].copy()
            if sub.size > 0:
                sub[:, 0] -= tok_a
            single[name] = sub
        else:
            single[name] = arr.copy()

    for name in _FRAME_INDEXED_TABLES:
        arr = np.asarray(inner[name], dtype=np.int64)
        if arr.size > 0:
            sub = arr[arr[:, 0] == frame_idx].copy()
            if sub.size > 0:
                sub[:, 0] = 0
            single[name] = sub
        else:
            single[name] = arr.copy()

    if "own_pool" in inner:
        own = np.asarray(inner["own_pool"], dtype=np.int64)
        if own.size > 0:
            sub = own[own[:, 0] == frame_idx].copy()
            if sub.size > 0:
                sub[:, 0] = 0
            single["own_pool"] = sub
        else:
            single["own_pool"] = own.copy()

    if "syn_bitmask_u16" in inner and "syn_entity_scalars" in inner:
        single["syn_bitmask_u16"] = np.asarray(inner["syn_bitmask_u16"], dtype=np.uint16)[rel_a:rel_b].copy()
        single["syn_entity_scalars"] = np.asarray(inner["syn_entity_scalars"], dtype=np.float32)[tok_a:tok_b].copy()

    return single


def _slice_frame_paths_and_masks(
    sequences: PackedPaths,
    masks: PackedPaths,
    frame_offsets: np.ndarray,
    frame_idx: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int, int]:
    """从批量 CSR 候选路径与前缀掩码中切出单帧的 `sequences` 与 `masks`"""
    c_a, c_b = int(frame_offsets[frame_idx]), int(frame_offsets[frame_idx + 1])
    s_syms = np.asarray(sequences["symbols"], dtype=np.uint64)
    s_offs = np.asarray(sequences["offsets"], dtype=np.int64)
    m_syms = np.asarray(masks["symbols"], dtype=np.uint64)
    m_offs = np.asarray(masks["offsets"], dtype=np.int64)

    sym_a, sym_b = int(s_offs[c_a]), int(s_offs[c_b])
    mask_a, mask_b = int(m_offs[sym_a]), int(m_offs[sym_b])

    frame_seq = {
        "symbols": s_syms[sym_a:sym_b].copy(),
        "offsets": (s_offs[c_a : c_b + 1] - sym_a).astype(np.uint64),
    }
    frame_mask = {
        "symbols": m_syms[mask_a:mask_b].copy(),
        "offsets": (m_offs[sym_a : sym_b + 1] - mask_a).astype(np.uint64),
    }
    return frame_seq, frame_mask, c_a, c_b


def _priv_cards_to_dicts(
    card_rows: np.ndarray,
    struct_features: np.ndarray,
    opp_avail_res: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """将 `Feat4EnvPool.observe_privileged_for_slots` 原始卡行解码为暗手/盖伏卡牌字典"""
    hand_cards: list[dict[str, Any]] = []
    concealed_cards: list[dict[str, Any]] = []
    n_rows = int(struct_features.shape[0])
    for row in card_rows:
        raw_def = int(row[0])
        kind = int(row[1])
        if kind not in (0, 1):
            continue
        sf_idx = raw_def + 2
        if 0 <= sf_idx < n_rows:
            sf = struct_features[sf_idx]
            energy = float(sf[_SF_ENERGY_NORM]) * 12.0
            might = float(sf[_SF_MIGHT_NORM]) * 12.0
            is_unit = bool(sf[_SF_IS_UNIT] > 0.5)
            is_spell = bool(sf[_SF_IS_SPELL] > 0.5)
            is_reaction = bool(sf[_SF_IS_REACTION] > 0.5)
            is_action = bool(sf[_SF_IS_ACTION] > 0.5)
            is_hidden = bool(sf[_SF_IS_HIDDEN] > 0.5)
        else:
            energy = 0.0
            might = 0.0
            is_unit = False
            is_spell = False
            is_reaction = False
            is_action = False
            is_hidden = False
        info = {
            "energy": energy,
            "might": might,
            "is_unit": is_unit,
            "is_spell": is_spell,
            "is_reaction": is_reaction,
            "is_action": is_action,
            "is_hidden": is_hidden,
            "can_afford": energy <= float(opp_avail_res) + 1e-4,
        }
        if kind == 0:
            hand_cards.append(info)
        else:
            concealed_cards.append(info)
    return hand_cards, concealed_cards


def _compute_auc_slice(probs: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    """在布尔子集掩码上核算 10 维与 4 维核心 ROC-AUC"""
    n_sel = int(np.count_nonzero(mask))
    if n_sel == 0:
        return {
            "num_frames": 0,
            "core_auc_mean": None,
            "per_dim_auc": {name: None for name in OPP_THREAT_NAMES},
        }
    p_sub = probs[mask]
    y_sub = labels[mask]
    per_dim: dict[str, float | None] = {}
    for col, name in enumerate(OPP_THREAT_NAMES):
        per_dim[name] = compute_binary_auc(y_sub[:, col], p_sub[:, col])
    core_vals = [
        per_dim[OPP_THREAT_NAMES[i]] for i in CORE_OPP_THREAT_INDICES if per_dim[OPP_THREAT_NAMES[i]] is not None
    ]
    core_mean = float(np.mean(core_vals)) if core_vals else None
    return {
        "num_frames": n_sel,
        "core_auc_mean": round(core_mean, 6) if core_mean is not None else None,
        "per_dim_auc": {k: (round(v, 6) if v is not None else None) for k, v in per_dim.items()},
    }


@torch.no_grad()
def evaluate_holdout_read_metrics(
    wrapper: BeliefPlanCoTWrapper,
    val_batches: Sequence[CoTBatch],
    *,
    nontrivial_filter: bool = True,
    min_opp_avail_res: int = 2,
    min_opp_hidden_hand: int = 1,
) -> dict[str, Any]:
    """在留出验证批上评估全量及非平凡留费帧（`opp_avail_res >= 2 & opp_hidden_hand >= 1`）读牌 AUC

    同时按公开帧头 `frames[:, 2]`（`opp_decklist_visibility`: `0=开表, 1=闭表`）分拆
    合并 / 纯闭表 / 纯开表三组指标，完整对齐 `#84` V8.0b 评测口径。

    Args:
        wrapper: 待评测的 `BeliefPlanCoTWrapper`。
        val_batches: 留出验证集 `CoTBatch` 序列。
        nontrivial_filter: 是否统计非平凡留费帧过滤子集。
        min_opp_avail_res: 非平凡帧对手最小可用资源数。
        min_opp_hidden_hand: 非平凡帧对手最小暗手张数。

    Returns:
        包含 `all_frames` 与可选 `nontrivial_frames`（含 `merged`/`closed_only`/`open_only`）的指标字典。
    """
    wrapper.eval()
    probs_parts: list[np.ndarray] = []
    labels_parts: list[np.ndarray] = []
    nontrivial_parts: list[np.ndarray] = []
    closed_parts: list[np.ndarray] = []

    for batch in val_batches:
        if batch.opp_threat_targets is None:
            continue
        out = wrapper(batch.world_batch, force_gate=True)
        probs = out.opp_threat_logits.float().sigmoid().cpu().numpy()
        labels = torch.as_tensor(batch.opp_threat_targets, dtype=torch.float32).cpu().numpy()
        _, player_rows = extract_frame_headers(batch.world_batch)
        opp_res = player_rows[:, 1, _P_AVAIL_RES].detach().cpu().numpy()
        opp_hand = player_rows[:, 1, _P_HIDDEN_HAND].detach().cpu().numpy()
        is_nontrivial = (opp_res >= min_opp_avail_res) & (opp_hand >= min_opp_hidden_hand)
        opp_vis = batch.world_batch.frames[:, 2].detach().cpu().numpy()
        is_closed = opp_vis != 0

        probs_parts.append(probs)
        labels_parts.append(labels)
        nontrivial_parts.append(is_nontrivial)
        closed_parts.append(is_closed)

    if not probs_parts:
        empty = _compute_auc_slice(
            np.zeros((0, NUM_OPP_THREAT_DIMS)), np.zeros((0, NUM_OPP_THREAT_DIMS)), np.zeros(0, dtype=bool)
        )
        return {"all_frames": empty, "nontrivial_filter_enabled": nontrivial_filter, "nontrivial_frames": None}

    probs_all = np.concatenate(probs_parts, axis=0)
    labels_all = np.concatenate(labels_parts, axis=0)
    nt_mask = np.concatenate(nontrivial_parts, axis=0)
    closed_mask = np.concatenate(closed_parts, axis=0)
    open_mask = ~closed_mask
    all_mask = np.ones(len(probs_all), dtype=np.bool_)

    report: dict[str, Any] = {
        "all_frames": {
            "merged": _compute_auc_slice(probs_all, labels_all, all_mask),
            "closed_only": _compute_auc_slice(probs_all, labels_all, closed_mask),
            "open_only": _compute_auc_slice(probs_all, labels_all, open_mask),
        },
        "nontrivial_filter_enabled": nontrivial_filter,
        "nontrivial_criteria": {
            "min_opp_avail_res": min_opp_avail_res,
            "min_opp_hidden_hand": min_opp_hidden_hand,
        },
        "nontrivial_frames": None,
    }
    if nontrivial_filter:
        report["nontrivial_frames"] = {
            "merged": _compute_auc_slice(probs_all, labels_all, nt_mask),
            "closed_only": _compute_auc_slice(probs_all, labels_all, nt_mask & closed_mask),
            "open_only": _compute_auc_slice(probs_all, labels_all, nt_mask & open_mask),
        }
    return report


def _build_smoke_episodes(num_series: int = 8, seed: int = 20261225) -> list[CoTEpisode]:
    """构造 50/50 闭表/开表合成多局轨迹，供纯 CPU `--smoke` 快速跑通全栈闭环"""
    rng = np.random.default_rng(seed)
    n_tok = 10
    bucket = 64
    episodes: list[CoTEpisode] = []

    def _obs(
        viewer: int,
        req_id: int,
        opp_vis: int,
        turn: int,
        is_showdown: bool,
        own_score: int,
        opp_score: int,
        own_res: int,
        opp_res: int,
        opp_hand: int,
        opp_conc: int,
        own_units: int,
        high_clue: bool,
    ) -> dict[str, Any]:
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
        players[0, :13] = [1, own_score, 8, max(0, 8 - own_score), int(own_score >= 7), 0, 5, own_res, 4, 0, 24, 2, 0]
        players[1, :13] = [
            0,
            opp_score,
            8,
            max(0, 8 - opp_score),
            int(opp_score >= 7),
            0,
            5,
            opp_res,
            opp_hand,
            opp_hand,
            24,
            2,
            opp_conc,
        ]
        headers = np.zeros((n_tok, 5), dtype=np.int64)
        headers[:3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
        headers[3] = [4, 5, 0, 0, 1]
        entities = np.zeros((n_tok, 39), dtype=np.int64)
        entities[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
        entities[:, 38] = 1
        for k in range(4, n_tok):
            headers[k] = [10, 0, 0, 0, (2 + 5 * int(high_clue) + k) % 14]
            entities[k, 0] = 6 if high_clue else 2
            entities[k, 8] = int((k - 4) < own_units)
            entities[k, 9] = 0
            entities[k, 13] = int(k == 9 and opp_conc > 0)
            entities[k, 27] = 1 if (k - 4) < own_units else -1
        unsigned = {"frames", "pages", "page_keys", "bucket_counts"}
        out = {
            key: np.empty((0, len(cols)), dtype=np.uint64 if key in unsigned else np.int64)
            for key, cols in FEAT4_COLUMNS.items()
            if key != "symbols"
        }
        out.update(
            {
                "abi": FEAT4_ABI_VERSION,
                "frames": np.array([[viewer, req_id, opp_vis, 0, n_tok, n_tok, bucket, 0, 0, 1]], dtype=np.uint64),
                "bucket_counts": np.array([[bucket, 1]], dtype=np.uint64),
                "global": glob,
                "global_player": players,
                "token_header": headers,
                "entity_dyn": entities,
                "rel_bitmask_u16": np.zeros(n_tok * n_tok, dtype=np.uint16),
                "pages": np.array([[0, 0, n_tok, bucket]], dtype=np.uint64),
                "page_keys": np.array([[viewer, req_id, k, 1] for k in range(n_tok)], dtype=np.uint64),
            }
        )
        return out

    def _cands(
        viewer: int, req_id: int, is_showdown: bool
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
        first_v = 1 if is_showdown else 2
        paths = [
            [[0, first_v, 0, 0], [0, 0, 0, 0]],
            [[0, 5, 0, 0], [1, 4, viewer, req_id], [0, 0, 0, 0]],
            [[0, 10, 0, 0], [1, 5, viewer, req_id], [0, 0, 0, 0]],
        ]
        step0 = [[0, first_v, 0, 0], [0, 5, 0, 0], [0, 10, 0, 0]]
        s_syms: list[list[int]] = []
        s_offs = [0]
        m_syms: list[list[int]] = []
        m_offs = [0]
        trans = []
        for idx_c, path in enumerate(paths):
            s_syms.extend(path)
            s_offs.append(len(s_syms))
            for pos, sym in enumerate(path):
                m_syms.extend(step0 if pos == 0 else [sym])
                m_offs.append(len(m_syms))
            row = np.zeros(28, dtype=np.float32)
            row[6] = 0.25 * (idx_c - 1)
            row[15] = 0.2 * (idx_c - 1) + float(rng.normal(0.0, 0.01))
            row[17] = 0.4 if idx_c == 2 else 0.0
            row[23] = 1.0
            trans.append(row)
        return (
            {"symbols": np.asarray(s_syms, dtype=np.uint64), "offsets": np.asarray(s_offs, dtype=np.uint64)},
            {"symbols": np.asarray(m_syms, dtype=np.uint64), "offsets": np.asarray(m_offs, dtype=np.uint64)},
            np.stack(trans, axis=0),
        )

    for s in range(num_series):
        opp_vis = s % 2  # 50/50 闭表(1) / 开表(0)
        for pair_slot in range(2):
            ep_idx = 2 * s + pair_slot
            req = 500 + ep_idx * 10
            disrupted = pair_slot == 0
            frames: list[CoTEpisodeFrame] = []
            if disrupted:
                o0 = _obs(0, req, opp_vis, 5, True, 5, 5, 3, 3, 2, 1, 3, True)
                s0, m0, t0 = _cands(0, req, True)
                frames.append(
                    CoTEpisodeFrame(
                        obs=o0,
                        sequences=s0,
                        masks=m0,
                        actor=0,
                        turn=5,
                        chosen_cand_idx=0,
                        transition_feat=t0,
                        opp_hand_cards=[
                            {"energy": 2, "might": 0, "is_spell": True, "is_reaction": True, "can_afford": True},
                            {"energy": 6, "might": 6, "is_unit": True, "can_afford": False},
                        ],
                        opp_concealed_cards=[{"energy": 1, "is_hidden": True, "can_afford": True}],
                        explicit_counterfactual={
                            "opp_read": np.zeros(NUM_OPP_THREAT_DIMS, dtype=np.float32),
                            "stance": int(StanceKind.TEMPO_CONTEST),
                            "reserve": 0,
                            "plan_verbs": [
                                int(PlanVerb.MOVE),
                                int(PlanVerb.PLAY),
                                int(PlanVerb.MOVE),
                                int(PlanVerb.PASS_BAIT),
                            ],
                            "plan_ptrs": [5, 4, 5, -1],
                            "act_probs": [0.05, 0.10, 0.85],
                            "value_target": 0.78,
                        },
                    )
                )
                o1 = _obs(1, req + 1, opp_vis, 5, True, 5, 5, 3, 3, 2, 0, 2, False)
                s1, m1, t1 = _cands(1, req + 1, True)
                frames.append(
                    CoTEpisodeFrame(
                        obs=o1,
                        sequences=s1,
                        masks=m1,
                        actor=1,
                        turn=5,
                        chosen_cand_idx=1,
                        transition_feat=t1,
                        explicit_counterfactual={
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
                            "value_target": 0.24,
                        },
                    )
                )
                o2 = _obs(0, req + 2, opp_vis, 5, False, 5, 6, 2, 2, 2, 0, 2, True)
                s2, m2, t2 = _cands(0, req + 2, False)
                frames.append(
                    CoTEpisodeFrame(
                        obs=o2,
                        sequences=s2,
                        masks=m2,
                        actor=0,
                        turn=5,
                        chosen_cand_idx=1,
                        transition_feat=t2,
                        opp_hand_cards=[{"energy": 2, "is_spell": True, "is_reaction": True, "can_afford": True}],
                        explicit_counterfactual={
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
                        },
                    )
                )
                winner = 1
            else:
                o0 = _obs(0, req, opp_vis, 4, False, 6, 4, 4, 2, 2, 0, 3, False)
                s0, m0, t0 = _cands(0, req, False)
                frames.append(
                    CoTEpisodeFrame(
                        obs=o0,
                        sequences=s0,
                        masks=m0,
                        actor=0,
                        turn=4,
                        chosen_cand_idx=2,
                        transition_feat=t0,
                        opp_hand_cards=[{"energy": 3, "might": 2, "is_unit": True, "can_afford": False}],
                        explicit_counterfactual={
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
                        },
                    )
                )
                o1 = _obs(0, req + 1, opp_vis, 4, False, 7, 4, 0, 2, 1, 0, 3, False)
                s1, m1, t1 = _cands(0, req + 1, False)
                frames.append(
                    CoTEpisodeFrame(
                        obs=o1,
                        sequences=s1,
                        masks=m1,
                        actor=0,
                        turn=4,
                        chosen_cand_idx=1,
                        transition_feat=t1,
                        opp_hand_cards=[{"energy": 3, "might": 2, "is_unit": True, "can_afford": False}],
                        explicit_counterfactual={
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
                        },
                    )
                )
                winner = 0

            episodes.append(
                CoTEpisode(
                    episode_id=f"smoke_s{s:02d}_g{pair_slot}",
                    series_id=f"smoke_series_{s:02d}",
                    winner=winner,
                    frames=frames,
                    metadata={"closed_list": bool(opp_vis == 1)},
                )
            )
    return episodes


@torch.inference_mode()
def collect_real_cot_episodes(
    assets: Any,
    *,
    num_games: int,
    num_envs: int = 8,
    closed_ratio: float = 0.5,
    temperature: float = 0.35,
    max_steps_per_game: int = 320,
    seed: int = 20261225,
    collection_stats: dict[str, int] | None = None,
) -> list[CoTEpisode]:
    """在真实 `Feat4EnvPool(enable_privileged=True, enable_transition=True, payment_version=2)` 采集 50/50 闭表/开表轨迹

    采用 `pool.step_resilient(...)` 执行单槽容错步进：若单槽偶发引擎异常，自动丢弃该未完局缓冲、
    递增错误计数并立即释放复用槽位，绝不中断整批采集。

    Args:
        assets: 由 `endgame_common.load_endgame_assets` 加载完成的模型与规则包资产对象。
        num_games: 目标采集整局数量（按 `closed_ratio` 分配闭表与开表场次）。
        num_envs: 并发环境池槽数。
        closed_ratio: 闭表对局占比（默认 `0.5`）。
        temperature: 采样温度（`<= 0` 为纯贪心，建议 `0.25~0.45` 保留战术多样性）。
        max_steps_per_game: 单局最大决策步数护栏。
        seed: 确定性发牌与采样种子。
        collection_stats: 可选字典，调用后原地回填采集与单槽容错统计计数。

    Returns:
        可直接喂入 `build_train_val_cot_batches` 的 `CoTEpisode` 列表。
    """
    n_closed = int(round(num_games * closed_ratio))
    n_open = max(0, num_games - n_closed)
    n_decks = len(assets.deck_ids)
    rng = np.random.default_rng(seed)
    struct_features = assets.card_table.struct_features.detach().cpu().numpy()
    model = assets.model
    device = assets.device
    use_bf16 = bool(assets.use_bf16 and device.type == "cuda")

    all_episodes: list[CoTEpisode] = []
    stats_acc: dict[str, int] = {
        "scheduled_games": n_closed + n_open,
        "completed_games": 0,
        "observe_errors": 0,
        "step_errors": 0,
        "error_games": 0,
    }

    def _run_pool(known_to_viewer: bool, count: int, tag: str, base_seed: int) -> None:
        if count <= 0:
            return
        pool_size = min(max(1, num_envs), count)
        pool = assets.make_pool(
            pool_size,
            enable_privileged=True,
            known_to_viewer=known_to_viewer,
            enable_transition=True,
        )
        schedule: list[tuple[int, int, int, str, str]] = []
        for idx in range(count):
            pair_id = idx // 2
            d0 = (pair_id * 5 + (0 if known_to_viewer else 7)) % n_decks
            d1 = (pair_id * 11 + 3) % n_decks
            if d1 == d0 and n_decks > 1:
                d1 = (d1 + 1) % n_decks
            if idx % 2 == 1:
                d0, d1 = d1, d0
            g_seed = ((base_seed + pair_id * 1009 + idx * 17) * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF
            series_id = f"{tag}_s{pair_id:04d}"
            ep_id = f"{series_id}_g{idx % 2}"
            schedule.append((d0, d1, g_seed, series_id, ep_id))

        active_frames: dict[int, list[CoTEpisodeFrame]] = {}
        active_meta: dict[int, tuple[str, str, int]] = {}
        cursor = 0

        while active_frames or cursor < len(schedule):
            resets: list[tuple[int, int, int, int]] = []
            for s_id in range(pool_size):
                if s_id not in active_frames and cursor < len(schedule):
                    d0, d1, g_seed, s_name, e_name = schedule[cursor]
                    cursor += 1
                    resets.append((s_id, d0, d1, g_seed))
                    active_frames[s_id] = []
                    active_meta[s_id] = (s_name, e_name, 0)
            if resets:
                pool.reset_slots(resets, first_seat=0)

            info = pool.active_actors()
            live_slots = [int(s) for s in info["slot_ids"].tolist() if int(s) in active_frames]
            if not live_slots:
                active_frames.clear()
                active_meta.clear()
                continue

            obs_kwargs: dict[str, Any] = {}
            if not model.config.transition_dim:
                obs_kwargs["compute_transition"] = False
            if not model.config.num_syn_bits and bool(getattr(pool, "enable_synergy", False)):
                obs_kwargs["compute_synergy"] = False

            batch = pool.observe_and_legal_batch(live_slots, limit=4096, **obs_kwargs)
            for err_slot, _msg in batch["errors"]:
                s_err = int(err_slot)
                if s_err in active_frames:
                    active_frames.pop(s_err, None)
                    active_meta.pop(s_err, None)
                    stats_acc["observe_errors"] += 1
                    stats_acc["error_games"] += 1

            step_actions: list[tuple[int, list[list[int]]]] = []
            for f_slot, f_path in zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True):
                step_actions.append((int(f_slot), [list(r) for r in f_path]))

            m_slots = [int(s) for s in batch["model_slots"].tolist()]
            if m_slots:
                turns_actors = pool.slot_turns_and_actors(m_slots)
                priv_batch = pool.observe_privileged_for_slots(m_slots, 0)
                priv_cards = np.asarray(priv_batch["cards"], dtype=np.int64)
                priv_offs = np.asarray(priv_batch["offsets"], dtype=np.int64)

                wb = adapt_batch(batch["observation"], device=device, config=model.config)
                frame_offs = np.asarray(batch["frame_offsets"], dtype=np.int64)
                seqs = batch["sequences"]
                masks = batch["masks"]
                trans_feat_all = batch.get("transition_feat")
                trans_valid_all = batch.get("trans_valid")
                rerank_kw: dict[str, Any] = {}
                if model.decoder.reranker is not None and trans_feat_all is not None:
                    rerank_kw["transition_feat"] = trans_feat_all
                    if trans_valid_all is not None:
                        rerank_kw["trans_valid"] = trans_valid_all

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    encoded = model.encode(wb)
                    scored = model.decoder.score_sequences(encoded, seqs, frame_offs, masks, **rerank_kw)
                    log_pi_all = scored.log_pi.float().cpu().numpy()

                exhaustive = batch["exhaustive"].tolist()
                for f_idx, slot in enumerate(m_slots):
                    turn, actor, _is_main = turns_actors[f_idx]
                    f_seq, f_mask, c_a, c_b = _slice_frame_paths_and_masks(seqs, masks, frame_offs, f_idx)
                    n_cands = c_b - c_a
                    if n_cands <= 0 or not exhaustive[f_idx]:
                        active_frames.pop(slot, None)
                        active_meta.pop(slot, None)
                        continue
                    seg_lp = log_pi_all[c_a:c_b]
                    shifted = seg_lp - seg_lp.max()
                    probs_base = np.exp(shifted)
                    probs_base /= probs_base.sum()
                    if temperature > 1e-6 and n_cands > 1:
                        scaled = (seg_lp - seg_lp.max()) / temperature
                        p_samp = np.exp(scaled)
                        p_samp /= p_samp.sum()
                        chosen_idx = int(rng.choice(n_cands, p=p_samp))
                    else:
                        chosen_idx = int(np.argmax(seg_lp))

                    s_syms = f_seq["symbols"]
                    s_offs = f_seq["offsets"]
                    chosen_wire = [
                        list(r) for r in s_syms[int(s_offs[chosen_idx]) : int(s_offs[chosen_idx + 1])].tolist()
                    ]
                    step_actions.append((slot, chosen_wire))

                    single_obs = slice_single_frame_obs(batch["observation"], f_idx)
                    opp_avail_res = int(single_obs["global_player"][1, _P_AVAIL_RES])
                    p_a, p_b = int(priv_offs[f_idx]), int(priv_offs[f_idx + 1])
                    hand_cards, conc_cards = _priv_cards_to_dicts(
                        priv_cards[p_a:p_b] if p_b > p_a else np.empty((0, 4), dtype=np.int64),
                        struct_features,
                        opp_avail_res,
                    )
                    frame_tf = (
                        np.asarray(trans_feat_all[c_a:c_b], dtype=np.float32).copy()
                        if trans_feat_all is not None
                        else None
                    )
                    frame_tv = bool(trans_valid_all[f_idx]) if trans_valid_all is not None else False
                    active_frames[slot].append(
                        CoTEpisodeFrame(
                            obs=single_obs,
                            sequences=f_seq,
                            masks=f_mask,
                            actor=int(actor),
                            turn=int(turn),
                            chosen_cand_idx=chosen_idx,
                            transition_feat=frame_tf,
                            trans_valid=frame_tv,
                            opp_hand_cards=hand_cards,
                            opp_concealed_cards=conc_cards,
                            teacher_act_probs=probs_base.astype(np.float32),
                        )
                    )

            if not step_actions:
                active_frames.clear()
                active_meta.clear()
                continue

            winners, step_errors = pool.step_resilient(step_actions)
            for (s_id, _wire), win_code, err_msg in zip(step_actions, winners, step_errors, strict=True):
                if s_id not in active_frames:
                    continue
                if err_msg is not None:
                    # 单槽引擎异常：立即丢弃未完局缓冲、记入错误统计并释放槽位复用。
                    active_frames.pop(s_id, None)
                    active_meta.pop(s_id, None)
                    stats_acc["step_errors"] += 1
                    stats_acc["error_games"] += 1
                    continue
                s_name, e_name, step_cnt = active_meta[s_id]
                step_cnt += 1
                active_meta[s_id] = (s_name, e_name, step_cnt)
                w = int(win_code) if win_code is not None else -1
                if win_code is not None or step_cnt >= max_steps_per_game:
                    ep_frames = active_frames.pop(s_id)
                    active_meta.pop(s_id, None)
                    if ep_frames:
                        winner_opt = w if w in (0, 1) else None
                        # 胜方优势过滤动作监督：胜方行动帧融合 0.80*one_hot(实走)+0.20*pi_base，
                        # 败方帧锚定 pi_base，避免 `teacher == pi_base` 导致 CoTRerankAdapter 梯度为零。
                        refined_frames: list[CoTEpisodeFrame] = []
                        for fr in ep_frames:
                            if winner_opt is not None and fr.actor == winner_opt and fr.teacher_act_probs is not None:
                                base_p = np.asarray(fr.teacher_act_probs, dtype=np.float32)
                                if base_p.size > 1 and 0 <= fr.chosen_cand_idx < base_p.size:
                                    one_hot = np.zeros_like(base_p)
                                    one_hot[fr.chosen_cand_idx] = 1.0
                                    blended = 0.80 * one_hot + 0.20 * base_p
                                    blended /= float(blended.sum())
                                    fr = replace(fr, teacher_act_probs=blended.astype(np.float32))
                            refined_frames.append(fr)
                        all_episodes.append(
                            CoTEpisode(
                                episode_id=e_name,
                                series_id=s_name,
                                winner=winner_opt,
                                frames=refined_frames,
                                metadata={"closed_list": not known_to_viewer},
                            )
                        )
                        stats_acc["completed_games"] += 1

    _run_pool(False, n_closed, "closed", seed)
    _run_pool(True, n_open, "open", seed + 100_003)
    if collection_stats is not None:
        collection_stats.update(stats_acc)
    return all_episodes


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_batch_entity_labels(
    batch: CoTBatch,
    pack_card_ids: Sequence[str] | None,
) -> list[dict[int, str]] | None:
    """从 `WorldBatch` 的唯一归属表还原各帧公开实体槽位对应的真实卡牌名"""
    if not pack_card_ids:
        return None
    wb = batch.world_batch
    b, width = wb.valid.shape
    per_frame: list[dict[int, str]] = [{} for _ in range(b)]
    n_cards = len(pack_card_ids)
    for group in wb.groups:
        owners = group.owners.detach().cpu().numpy()
        if owners.size == 0:
            continue
        flat_cids = group.card_ids.detach().cpu().numpy().reshape(-1)
        for page_flat, out_flat in owners:
            cid = int(flat_cids[int(page_flat)])
            raw_def = cid - 2
            if 0 <= raw_def < n_cards:
                f_idx = int(out_flat) // width
                slot = int(out_flat) % width
                per_frame[f_idx][slot] = pack_card_ids[raw_def].removeprefix("riftbound:")
    return per_frame


def _sample_coach_cards(
    wrapper: BeliefPlanCoTWrapper,
    val_batches: Sequence[CoTBatch],
    *,
    num_cards: int = 3,
    entity_labels: Mapping[int | str, str] | None = None,
    pack_card_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """从留出验证集生成若干条 `riftbound.cot_coach_card.v1` 中文战略复盘样例（优先挑选高危/非弃权帧）"""
    wrapper.eval()
    preferred: list[dict[str, Any]] = []
    fallback: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in val_batches:
            out = wrapper(
                batch.world_batch,
                sequences=batch.sequences,
                frame_offsets=batch.frame_offsets,
                masks=batch.masks,
                transition_feat=batch.transition_feat,
                trans_valid=batch.trans_valid,
                force_gate=False,
            )
            b = batch.world_batch.valid.size(0)
            ent_maps: Sequence[Mapping[int | str, str] | None] | None
            if entity_labels is not None:
                ent_maps = [entity_labels] * b
            else:
                ent_maps = _extract_batch_entity_labels(batch, pack_card_ids)
            batch_cards = format_cot_coach_cards_from_output(wrapper, out, entity_labels_by_frame=ent_maps)
            for card in batch_cards:
                if card.get("gate_active") and not card.get("uncertainty_abstained"):
                    preferred.append(card)
                else:
                    fallback.append(card)
            if len(preferred) >= num_cards:
                break
    # 按最高威胁概率优先展示最具代表性的实战交锋/高危卡片，不足时补足其余验证帧（含诚实弃权帧）。
    preferred.sort(key=lambda c: (-float(c.get("max_threat_prob", 0.0)), float(c.get("read_entropy", 1.0))))
    selected = preferred[:num_cards]
    if len(selected) < num_cards:
        selected.extend(fallback[: num_cards - len(selected)])
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    """构造 V8.5 思维链采集与三阶段训练命令行参数解析器"""
    parser = argparse.ArgumentParser(
        description="V8.5 思维链实盘采集 -> CoTBatch 零泄漏数据集 -> Stage A/B/C 训练 -> 旁路落盘与复盘卡片 CLI"
    )
    parser.add_argument("--smoke", action="store_true", help="纯 CPU 快速端到端合成闭环冒烟模式")
    parser.add_argument("--out-dir", type=Path, default=Path("target/cot_v8_run"), help="产物输出目录")
    parser.add_argument("--num-games", type=int, default=64, help="实盘模式采集总对局数（50/50 闭表/开表）")
    parser.add_argument("--num-envs", type=int, default=8, help="实盘采集并发环境池槽数")
    parser.add_argument("--closed-ratio", type=float, default=0.5, help="实盘采集闭表对局占比")
    parser.add_argument("--temperature", type=float, default=0.35, help="实盘采集采样温度")
    parser.add_argument("--weights", type=Path, default=None, help="底座强模型 `.inference.safetensors` 路径")
    parser.add_argument("--lock-path", type=Path, default=None, help="资产锁 `evaluation_lock.json` 路径")
    parser.add_argument("--deck-source", type=str, default="tournament", help="构筑源（tournament/ood/mixed）")
    parser.add_argument("--device", type=str, default="cpu", help="运行设备（cpu/cuda/auto，--smoke 强制 cpu）")
    parser.add_argument("--seed", type=int, default=20261225, help="全局确定性随机种子")
    parser.add_argument("--batch-size", type=int, default=16, help="CoTBatch 小批大小")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="整局/series 验证集切分占比")
    parser.add_argument("--stage-a-epochs", type=int, default=4, help="Stage A 读牌与姿态预热轮数")
    parser.add_argument("--stage-b-epochs", type=int, default=4, help="Stage B 浅树退火轮数")
    parser.add_argument("--stage-c-epochs", type=int, default=6, help="Stage C 联合微调与反事实门控轮数")
    parser.add_argument("--stage-a-lr", type=float, default=5e-3, help="Stage A 学习率")
    parser.add_argument("--stage-b-lr", type=float, default=4e-3, help="Stage B 学习率")
    parser.add_argument("--stage-c-lr", type=float, default=3e-3, help="Stage C 主学习率")
    parser.add_argument("--adapter-lr-mult", type=float, default=3.0, help="Stage C 零初始化适配层学习率倍率")
    parser.add_argument("--kl-to-base-weight", type=float, default=0.05, help="Stage C 相对冻结底座的 KL 锚定权重")
    parser.add_argument("--counterfactual-loss-weight", type=float, default=0.8, help="成对反事实分支损失权重")
    parser.add_argument("--adapter-filename", type=str, default="cot_v8_adapter.safetensors", help="落盘旁路权重文件名")
    parser.add_argument(
        "--disable-window-residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="禁用 DiscreteWindowResidual（对齐 #84 实测更优且快 1.6x，默认开启）",
    )
    parser.add_argument(
        "--nontrivial-eval-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="独立汇报 opp_avail_res>=2 & opp_hidden_hand>=1 非平凡留费帧的留出 AUC（默认开启）",
    )
    parser.add_argument("--min-opp-avail-res", type=int, default=2, help="非平凡留费帧最小对手可用资源")
    parser.add_argument("--min-opp-hidden-hand", type=int, default=1, help="非平凡留费帧最小对手暗手数")
    parser.add_argument("--save-dataset", type=Path, default=None, help="可选保存离线 `.pt` 数据集快照路径")
    parser.add_argument("--load-dataset", type=Path, default=None, help="可选直接加载已有 `.pt` 数据集快照跳过采集")
    parser.add_argument("--num-sample-cards", type=int, default=3, help="导出的中文复盘卡片样例条数")
    return parser


def _build_endgame_gen_config(args: argparse.Namespace, device: torch.device) -> Any:
    """按 CLI 参数构造不可变 `EndgameGenConfig`（兼容冻结 dataclass 的 `--lock-path` 覆写）"""
    from tcg_ai.games.riftbound.evaluation.endgame_common import EndgameGenConfig

    gen_cfg = EndgameGenConfig(
        weights_path=args.weights,
        deck_source=args.deck_source,
        device=str(device),
        seed=args.seed,
        num_envs=args.num_envs,
    )
    if args.lock_path is not None:
        gen_cfg = replace(gen_cfg, lock_path=Path(args.lock_path))
    return gen_cfg


def run_cot_v8_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """执行 V8.5 采集/加载 -> 三阶段训练 -> 评测 -> 旁路落盘与复盘卡片导出全流程

    Args:
        args: `build_arg_parser().parse_args(...)` 解析得到的命令行参数。

    Returns:
        可完整无 NaN JSON 序列化的训练战报字典。
    """
    t0 = time.perf_counter()
    out_dir: Path = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device_str = "cpu" if args.smoke else str(args.device)
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    parent_meta: dict[str, Any] = {"mode": "smoke" if args.smoke else "real"}
    entity_labels: dict[int, str] | None = None
    pack_card_ids: list[str] | None = None

    if args.smoke:
        torch.manual_seed(args.seed)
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
        base_model = V4Model(model_cfg, table).to(device).eval()
        cot_cfg = CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64)
        entity_labels = {4: "风暴斩", 5: "先锋卫士", 6: "隐秘伏兵"}

        if args.load_dataset is not None:
            train_batches, val_batches, ds_meta = load_cot_dataset_snapshot(args.load_dataset, device=device)
            dataset_audit: dict[str, Any] = {"loaded_from": str(args.load_dataset), **ds_meta}
        else:
            episodes = _build_smoke_episodes(num_series=8, seed=args.seed)
            ds_cfg = CoTDatasetConfig(
                batch_size=min(args.batch_size, 8),
                val_ratio=args.val_ratio,
                seed=args.seed,
                device=str(device),
                shuffle=True,
                model_config=model_cfg,
            )
            train_batches, val_batches, raw_audit = build_train_val_cot_batches(episodes, ds_cfg)
            dataset_audit = {
                "zero_series_leakage": bool(raw_audit["zero_series_leakage"]),
                "train_series": int(raw_audit["train_series"]),
                "val_series": int(raw_audit["val_series"]),
                "train_stats": asdict(raw_audit["train_stats"]),
                "val_stats": asdict(raw_audit["val_stats"]),
            }
    else:
        from tcg_ai.games.riftbound.evaluation.endgame_common import load_endgame_assets

        gen_cfg = _build_endgame_gen_config(args, device)
        assets = load_endgame_assets(gen_cfg)
        try:
            base_model = assets.model.to(device).eval()
            cot_cfg = CoTConfig(plan_layers=2, rerank_hidden_dim=128, value_hidden_dim=128)
            info_pool = assets.make_pool(1, enable_privileged=False, known_to_viewer=True, enable_transition=False)
            pack_card_ids = list(info_pool.card_ids)
            del info_pool
            parent_meta.update(
                {
                    "weights_path": str(assets.weights_path),
                    "weights_sha256": assets.weights_sha256,
                    "pack_sha256": assets.pack_sha256,
                }
            )
            if args.load_dataset is not None:
                train_batches, val_batches, ds_meta = load_cot_dataset_snapshot(args.load_dataset, device=device)
                dataset_audit = {"loaded_from": str(args.load_dataset), **ds_meta}
            else:
                collect_stats: dict[str, int] = {}
                episodes = collect_real_cot_episodes(
                    assets,
                    num_games=args.num_games,
                    num_envs=args.num_envs,
                    closed_ratio=args.closed_ratio,
                    temperature=args.temperature,
                    seed=args.seed,
                    collection_stats=collect_stats,
                )
                ds_cfg = CoTDatasetConfig(
                    batch_size=args.batch_size,
                    val_ratio=args.val_ratio,
                    seed=args.seed,
                    device=str(device),
                    shuffle=True,
                    model_config=base_model.config,
                )
                train_batches, val_batches, raw_audit = build_train_val_cot_batches(episodes, ds_cfg)
                dataset_audit = {
                    "zero_series_leakage": bool(raw_audit["zero_series_leakage"]),
                    "train_series": int(raw_audit["train_series"]),
                    "val_series": int(raw_audit["val_series"]),
                    "collection_stats": collect_stats,
                    "train_stats": asdict(raw_audit["train_stats"]),
                    "val_stats": asdict(raw_audit["val_stats"]),
                }
        finally:
            assets.close()

    if args.save_dataset is not None:
        save_cot_dataset_snapshot(
            args.save_dataset,
            train_batches,
            val_batches,
            metadata={"mode": parent_meta["mode"], "seed": int(args.seed)},
        )

    base_before_hash = hashlib.sha256()
    for key in sorted(base_model.state_dict().keys()):
        base_before_hash.update(key.encode("utf-8"))
        base_before_hash.update(base_model.state_dict()[key].detach().cpu().contiguous().numpy().tobytes())
    base_digest_before = base_before_hash.hexdigest()

    wrapper = BeliefPlanCoTWrapper(base_model, cot_cfg).to(device)
    if args.disable_window_residual:
        disable_window_residual(wrapper)

    train_cfg = CoTTrainConfig(
        stage_a_epochs=args.stage_a_epochs,
        stage_b_epochs=args.stage_b_epochs,
        stage_c_epochs=args.stage_c_epochs,
        stage_a_lr=args.stage_a_lr,
        stage_b_lr=args.stage_b_lr,
        stage_c_lr=args.stage_c_lr,
        adapter_lr_mult=args.adapter_lr_mult,
        kl_to_base_weight=args.kl_to_base_weight,
        counterfactual_loss_weight=args.counterfactual_loss_weight,
        seed=args.seed,
    )
    trainer = CoTTrainer(wrapper, train_cfg)
    history = trainer.fit(train_batches, val_batches)

    base_after_hash = hashlib.sha256()
    for key in sorted(wrapper.base_model.state_dict().keys()):
        base_after_hash.update(key.encode("utf-8"))
        base_after_hash.update(wrapper.base_model.state_dict()[key].detach().cpu().contiguous().numpy().tobytes())
    base_model_frozen_ok = base_after_hash.hexdigest() == base_digest_before

    holdout_read = evaluate_holdout_read_metrics(
        wrapper,
        val_batches,
        nontrivial_filter=bool(args.nontrivial_eval_filter),
        min_opp_avail_res=int(args.min_opp_avail_res),
        min_opp_hidden_hand=int(args.min_opp_hidden_hand),
    )

    adapter_path = out_dir / str(args.adapter_filename)
    save_cot_adapter(
        adapter_path,
        wrapper,
        extra_metadata={
            **parent_meta,
            "disable_window_residual": bool(args.disable_window_residual),
            "nontrivial_eval_filter": bool(args.nontrivial_eval_filter),
            "seed": int(args.seed),
        },
    )

    sample_cards = _sample_coach_cards(
        wrapper,
        val_batches,
        num_cards=max(1, int(args.num_sample_cards)),
        entity_labels=entity_labels,
        pack_card_ids=pack_card_ids,
    )
    cards_path = out_dir / "sample_coach_cards.json"
    cards_path.write_text(json.dumps(sample_cards, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

    stage_c_cf = history.stage_c[-1].counterfactual if history.stage_c else None
    report: dict[str, Any] = {
        "mode": parent_meta["mode"],
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "disable_window_residual": bool(args.disable_window_residual),
        "nontrivial_eval_filter": bool(args.nontrivial_eval_filter),
        "parent_meta": parent_meta,
        "dataset_audit": dataset_audit,
        "step0_zero_drift_ok": bool(history.step0_zero_drift_ok),
        "base_model_frozen_ok": bool(base_model_frozen_ok),
        "stage_a": [asdict(m) for m in history.stage_a],
        "stage_b": [asdict(m) for m in history.stage_b],
        "stage_c": [asdict(m) for m in history.stage_c],
        "holdout_read_metrics": holdout_read,
        "final_counterfactual": asdict(stage_c_cf) if stage_c_cf is not None else None,
        "adapter_path": str(adapter_path),
        "adapter_sha256": _file_sha256(adapter_path),
        "sample_cards_path": str(cards_path),
        "sample_coach_cards": sample_cards,
    }
    report_path = out_dir / "cot_train_report.json"
    report_text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    report_path.write_text(report_text, encoding="utf-8")

    # 校验关键标量非 NaN。
    if stage_c_cf is not None and not math.isfinite(stage_c_cf.kl_to_base):
        raise RuntimeError("non-finite kl_to_base detected in final counterfactual metrics")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主入口

    Args:
        argv: 可选命令行参数列表；缺省读取 `sys.argv[1:]`。

    Returns:
        进程退出码（成功返回 `0`）。
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_cot_v8_pipeline(args)

    nt = report["holdout_read_metrics"].get("nontrivial_frames")
    nt_auc = nt["merged"]["core_auc_mean"] if isinstance(nt, dict) else None
    all_auc = report["holdout_read_metrics"]["all_frames"]["merged"]["core_auc_mean"]
    cf = report.get("final_counterfactual") or {}
    summary = {
        "mode": report["mode"],
        "elapsed_sec": report["elapsed_sec"],
        "step0_zero_drift_ok": report["step0_zero_drift_ok"],
        "disable_window_residual": report["disable_window_residual"],
        "val_all_core_auc": all_auc,
        "val_nontrivial_core_auc": nt_auc,
        "cf_stance_or_plan_change": cf.get("stance_or_plan_change_rate"),
        "cf_act_flip_rate": cf.get("act_flip_rate"),
        "cf_kl_to_base": cf.get("kl_to_base"),
        "adapter_path": report["adapter_path"],
        "num_sample_cards": len(report["sample_coach_cards"]),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
