"""E5.1 扩展响应克制与链交互评测集构建器及四维独立评测引擎（`e5_1_response_suite.v1`）

针对原 E5 回归集（46 对）暴露的两大结构瓶颈：
1. 原 E5 链响应翻转仅 6 对样本（样本瓶颈大、双向合并掩盖「该反制」与「该克制 Pass」两类截然相反的能力）；
2. 真实 ArenaBar 人类挖掘（`human_replay_miner.py`）暴露主力模型在 `chain/battle` 响应窗
   「盲目交瞬发/掀盖牌」输给人类克制 `Pass` `+25 pp` 的系统性盲点。

本模块严守原盘只读纪律（绝不修改原 E5 目录或任何既有回归集），提供：
- `build_e5_1_response_suite`: 无损聚合「原 E5 已补齐真实 `trans28` 的动作对与受益人对」与
  「`human_replay_miner.py` 导出的真实人类 `chain/battle` 响应克制硬案（保留 Turn-0 `action_prefix`
  或回放定位信息、实测 `+wp_gap` 与 `3×` 人类创新权重）」，支持纯 CPU 离线物化为携带真实 `trans28`
  的 `obs_npz` / `pair_npz` / `all_legal_npz`；
- `evaluate_e5_1_suite`: 显式拆算四大独立分项得分：
  1. `beneficiary_vpub_acc`（受益人公开胜率双向符号翻转）
  2. `target_choice_acc`（同家族目标辨别，含 `trans28` 实测覆盖统计）
  3. `chain_positive_react_acc`（链响应正例：该出手时正确反制）
  4. `response_restraint_pass_acc`（响应克制：该留牌时克制 `Pass`，联合 E5 负例与真人 `chain/battle` 硬案，
     并同时输出两项子分拆与 `3×` 人类创新加权得分）；
- `render_e5_1_markdown`: 一键输出面向 Obsidian 的多模型四维对比表与人类响应克制硬案逐题明细；
- `--smoke`: 纯 CPU 离线端到端演练（无需 GPU），验证合并 `mined_human_blunders.jsonl` 结构、
  `trans28_backfill_manifest.json` 补录清单、四维评测与 Markdown 渲染全链路。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

import tcg_ai.common.evaluation.arena as arena
import tcg_ai.common.evaluation.holdout as holdout_mod
from tcg_ai.common.checkpoint.weights import (
    build_v4_model_from_safetensors,
    load_v4_inference_safetensors_compat,
    read_v4_config_from_safetensors,
)
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_HOLDOUT_DIR, DEFAULT_PACK
from tcg_ai.common.feat4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.training.learner.chain_supervision import (
    _load_obs_npz,
    extract_leaf_with_masks,
    save_obs_npz,
)
from tcg_ai.common.training.runtime import DEFAULT_EMB, bridge
from tcg_ai.games.riftbound.evaluation.audit_e5_trans28 import audit_e5_directory
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.endgame_bank import load_jsonl
from tcg_ai.games.riftbound.evaluation.endgame_common import describe_wire_action, wire_key

#: E5.1 扩展评测清单 Schema 版本标识。
E5_1_RESPONSE_SUITE_SCHEMA = "e5_1_response_suite.v1"
#: 响应克制评测覆盖的合法响应窗口阶段集合。
RESPONSE_WINDOW_PHASES = frozenset({"chain", "battle", "showdown"})
#: 规范 feat4 动词编号：Pass。
VERB_PASS = 1
#: 典型瞬发/掀盖/启动响应动词（用于无显式劣选路径时优先锁定盲目响应动作）。
REACTION_VERBS = frozenset({5, 6, 7, 9, 15, 16, 17})
#: 四大独立分项得分标准字段名。
FOUR_AXIS_SCORE_KEYS: tuple[str, ...] = (
    "beneficiary_vpub_acc",
    "target_choice_acc",
    "chain_positive_react_acc",
    "response_restraint_pass_acc",
)


def _first_verb(path: Sequence[Sequence[int]] | None) -> int | None:
    """提取 feat4 动作线协议的首步动词编号（`kind == 0`）"""
    if not path:
        return None
    first = path[0]
    if len(first) >= 2 and int(first[0]) == 0:
        return int(first[1])
    return None


def _is_pass_action(path: Sequence[Sequence[int]] | None, desc: str = "") -> bool:
    """判断给定动作路径或描述是否为克制留牌 `Pass`"""
    verb = _first_verb(path)
    if verb is not None:
        return verb == VERB_PASS
    return desc.strip().lower() == "pass"


def _normalize_phase(phase_tag: str, extra: Mapping[str, Any] | None = None) -> str:
    """统一归一化响应窗口标签，兼容 `raw_phase_tag`"""
    raw = str((extra or {}).get("raw_phase_tag") or phase_tag or "").strip().lower()
    if raw in RESPONSE_WINDOW_PHASES:
        return raw
    return str(phase_tag or "").strip().lower()


def _safe_case_slug(text: str) -> str:
    """生成安全文件名片段"""
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in text)
    return cleaned.strip("_") or "case"


def _copy_if_exists(src: Path, dst: Path) -> None:
    """无损拷贝文件至目标路径并自动创建父目录"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _load_records_from_jsonl_paths(jsonl_paths: Sequence[Path]) -> list[dict[str, Any]]:
    """从一份或多份 `human_replay_miner` / `endgame_bank` JSONL 文件加载标准化记录字典

    Args:
        jsonl_paths: JSONL 文件路径序列（支持 `mined_human_blunders.jsonl`、
            `mined_human_all_evaluated.jsonl`、`mined_human_holdout.jsonl` 等）。

    Returns:
        经 `EndgameBankRecord` 校验后的标准化字典列表（保留来源路径 `_source_jsonl`）。
    """
    rows: list[dict[str, Any]] = []
    for path in jsonl_paths:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"人类挖掘 JSONL 文件不存在: {p}")
        for rec in load_jsonl(p):
            item = rec.to_dict()
            item["_source_jsonl"] = str(p)
            rows.append(item)
    return rows


def extract_human_restraint_cases(
    records: Sequence[Mapping[str, Any]],
    *,
    min_wp_gap: float = 0.15,
    include_confirmed_good_pass: bool = True,
    include_blunder_pass: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """从 `human_replay_miner` / `endgame_bank` 记录流中抽取真实人类 `chain/battle` 响应克制硬案

    兼容两类来源结构：
    - **A 类（人类创新盲区 / 确认好棋，常见于 `mined_human_all_evaluated.jsonl`）**：
      `abstained=False`、`phase_tag ∈ {chain, battle, showdown}`、`wp_gap >= min_wp_gap`、
      最优动作为 `Pass` 且 `decision_outcome == "confirmed_good_play"` 或 `is_human_innovation=True`；
    - **B 类（人类响应盲目交牌错题，常见于 `mined_human_blunders.jsonl`）**：
      `abstained=False`、`phase_tag ∈ {chain, battle, showdown}`、`wp_gap >= min_wp_gap`、
      最优动作为 `Pass` 且实际执行动作非 `Pass`（如盲目打出瞬发/掀盖牌）。

    Args:
        records: 标准化 `EndgameBankRecord` 字典序列。
        min_wp_gap: 纳入 E5.1 的最小配对胜率差门槛，默认 `0.15`（+15 pp）。
        include_confirmed_good_pass: 是否纳入 A 类（人类克制 `Pass` 击败 AI 盲目响应）。
        include_blunder_pass: 是否纳入 B 类（`best=Pass` 而 `played!=Pass` 的响应窗错题）。

    Returns:
        `(cases, ingest_audit)` 二元组：`cases` 为去重排序后的标准人类响应克制案例列表；
        `ingest_audit` 完整核算每一条输入记录的筛选与去重流向，杜绝静默丢弃。
    """
    audit: dict[str, Any] = {
        "total_records_scanned": len(records),
        "accepted_restraint_cases": 0,
        "accepted_from_human_innovation": 0,
        "accepted_from_confirmed_good_play": 0,
        "accepted_from_blunder_pass": 0,
        "skipped_abstained": 0,
        "skipped_non_response_phase": 0,
        "skipped_non_pass_best": 0,
        "skipped_below_wp_gap": 0,
        "deduped_duplicates": 0,
        "main_phase_blunders_seen": 0,
        "phase_breakdown": {},
        "split_breakdown": {},
        "series_ids": [],
    }

    best_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}

    for raw in records:
        abstained = bool(raw.get("abstained", False))
        extra = dict(raw.get("extra") or {})
        phase = _normalize_phase(str(raw.get("phase_tag", "")), extra)
        wp_gap = float(raw.get("wp_gap", 0.0))

        if abstained:
            audit["skipped_abstained"] += 1
            continue

        if phase not in RESPONSE_WINDOW_PHASES:
            audit["skipped_non_response_phase"] += 1
            if raw.get("mistake_category") is not None:
                audit["main_phase_blunders_seen"] += 1
            continue

        best_path = list(raw.get("best_action_path") or [])
        played_path = list(raw.get("played_action_path") or [])
        best_desc = str(raw.get("best_action_desc") or "")
        played_desc = str(raw.get("played_action_desc") or "")

        if not _is_pass_action(best_path, best_desc):
            audit["skipped_non_pass_best"] += 1
            continue

        if wp_gap < min_wp_gap:
            audit["skipped_below_wp_gap"] += 1
            continue

        decision_outcome = str(extra.get("decision_outcome") or "").strip().lower()
        is_innov = bool(raw.get("is_human_innovation", False))
        played_is_pass = _is_pass_action(played_path, played_desc)

        origin_kind: str | None = None
        disfavored_path: list[list[int]] = []
        disfavored_desc = ""

        if (not played_is_pass) and include_blunder_pass:
            origin_kind = "blunder_pass"
            disfavored_path = played_path
            disfavored_desc = played_desc
        elif (is_innov or decision_outcome == "confirmed_good_play") and include_confirmed_good_pass:
            origin_kind = "human_innovation_pass" if is_innov else "confirmed_good_play_pass"
            raw_rej_path = extra.get("ai_rejected_action_path")
            if isinstance(raw_rej_path, list):
                disfavored_path = [[int(x) for x in row] for row in raw_rej_path]
            disfavored_desc = str(extra.get("ai_rejected_action_desc") or "")
        else:
            audit["skipped_non_pass_best"] += 1
            continue

        game_id = str(raw.get("game_id") or "unknown_game")
        series_id = str(raw.get("series_id") or game_id)
        turn = int(raw.get("turn", 0))
        step = int(raw.get("step", 0))
        actor = int(raw.get("actor", 0))
        fp = str(raw.get("public_board_fingerprint") or "")
        dedup_key = (fp or game_id, game_id, step)

        pool_weight = float(raw.get("pool_weight", 3.0 if is_innov else 1.0))
        if pool_weight <= 0.0:
            pool_weight = 3.0 if is_innov else 1.0

        case_id = f"hrest_{_safe_case_slug(game_id)}_t{turn}_s{step}"
        candidate: dict[str, Any] = {
            "case_id": case_id,
            "origin": "human_restraint_pass",
            "origin_kind": origin_kind,
            "record_id": str(raw.get("record_id") or case_id),
            "game_id": game_id,
            "series_id": series_id,
            "split": str(raw.get("split") or "holdout"),
            "source": str(raw.get("source") or "human_arenabar"),
            "pack_sha256": str(raw.get("pack_sha256") or ""),
            "deck0": str(raw.get("deck0") or ""),
            "deck1": str(raw.get("deck1") or ""),
            "legend_pair": str(raw.get("legend_pair") or "unknown_vs_unknown"),
            "seed": int(raw.get("seed", 0)),
            "first_seat": raw.get("first_seat"),
            "turn": turn,
            "step": step,
            "actor": actor,
            "phase_tag": phase,
            "public_board_fingerprint": fp,
            "action_prefix": list(raw.get("action_prefix") or []),
            "arenabar_replay_path": str(extra.get("arenabar_replay_path") or ""),
            "arenabar_replay_file": str(extra.get("arenabar_replay_file") or ""),
            "decision_idx": extra.get("decision_idx"),
            "preferred_action_desc": best_desc or "Pass",
            "preferred_action_path": best_path or [[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
            "disfavored_action_desc": disfavored_desc,
            "disfavored_action_path": disfavored_path,
            "wp_pass": round(float(raw.get("wp_best", 0.0)), 6),
            "wp_blind_response": round(float(raw.get("wp_played", 0.0)), 6),
            "wp_gap": round(wp_gap, 6),
            "ci95_low": round(float(raw.get("ci95_low", 0.0)), 6),
            "ci95_high": round(float(raw.get("ci95_high", 0.0)), 6),
            "flip_rate": round(float(raw.get("flip_rate", 0.0)), 6),
            "v_pub": raw.get("v_pub"),
            "is_human_innovation": is_innov,
            "pool_weight": round(pool_weight, 4),
            "baseline_ai_pass_prior": extra.get("human_prior_prob"),
            "baseline_ai_best_prior": extra.get("ai_best_prior_prob"),
            "eval_mode": "exact_pair" if disfavored_path else "full_window_pass_argmax",
            "obs_file": None,
            "pair_file": None,
            "all_legal_file": None,
            "has_real_trans28": False,
            "materialized_status": "metadata_only_turn0_replayable",
            "source_jsonl": str(raw.get("_source_jsonl") or ""),
        }

        if dedup_key in best_by_key:
            audit["deduped_duplicates"] += 1
            prev = best_by_key[dedup_key]
            prev_score = (
                int(bool(prev["disfavored_action_path"])),
                int(bool(prev["action_prefix"])),
                float(prev["pool_weight"]),
                float(prev["wp_gap"]),
            )
            new_score = (
                int(bool(candidate["disfavored_action_path"])),
                int(bool(candidate["action_prefix"])),
                float(candidate["pool_weight"]),
                float(candidate["wp_gap"]),
            )
            if new_score > prev_score:
                best_by_key[dedup_key] = candidate
        else:
            best_by_key[dedup_key] = candidate

    cases = sorted(
        best_by_key.values(),
        key=lambda c: (-float(c["pool_weight"]), -float(c["wp_gap"]), c["series_id"], c["game_id"], c["step"]),
    )
    phase_cnt = Counter(c["phase_tag"] for c in cases)
    split_cnt = Counter(c["split"] for c in cases)
    origin_cnt = Counter(c["origin_kind"] for c in cases)

    audit["accepted_restraint_cases"] = len(cases)
    audit["accepted_from_human_innovation"] = int(origin_cnt.get("human_innovation_pass", 0))
    audit["accepted_from_confirmed_good_play"] = int(origin_cnt.get("confirmed_good_play_pass", 0))
    audit["accepted_from_blunder_pass"] = int(origin_cnt.get("blunder_pass", 0))
    audit["phase_breakdown"] = dict(sorted(phase_cnt.items()))
    audit["split_breakdown"] = dict(sorted(split_cnt.items()))
    audit["series_ids"] = sorted({c["series_id"] for c in cases})
    return cases, audit


def _pick_disfavored_legal_index(
    paths: Sequence[np.ndarray],
    descs: Sequence[str],
    pass_idx: int,
    *,
    explicit_path: Sequence[Sequence[int]] | None = None,
    explicit_desc: str = "",
) -> tuple[int, bool]:
    """为响应克制帧定位劣选非 Pass 合法动作索引，返回 `(disfavored_idx, is_exact_match)`"""
    non_pass = [i for i in range(len(paths)) if i != pass_idx]
    if not non_pass:
        raise ValueError("响应克制帧缺少非 Pass 合法动作，无法构造对比对")

    if explicit_path:
        exp_key = wire_key(explicit_path)
        for i in non_pass:
            if wire_key(paths[i].tolist()) == exp_key:
                return i, True

    if explicit_desc and explicit_desc.strip().lower() != "pass":
        target = explicit_desc.strip().lower()
        for i in non_pass:
            if descs[i].strip().lower() == target:
                return i, True

    if len(non_pass) == 1:
        return non_pass[0], True

    # 优先挑选真正消耗手牌/盖牌资源的响应动词（Play / RevealOrFlip / Activate），避开纯 ResourceTap。
    for i in non_pass:
        v = _first_verb(paths[i].tolist())
        if v in REACTION_VERBS:
            return i, False
    return non_pass[0], False


def materialize_human_restraint_frames(
    cases: Sequence[Mapping[str, Any]],
    out_dir: Path,
    *,
    ext: Any,
    pack: Path = DEFAULT_PACK,
    decks: Path = DEFAULT_DECKS,
    max_slots: int = 64,
    rules: Feat4Rules | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """纯 CPU 确定性重放人类响应克制硬案，物化携带真实 `trans28` 的离线评测张量

    支持两种确定性 Turn-0 重放途径：
    1. 携带 `action_prefix` 且 `(deck0, deck1)` 在 `decks` 目录中：通过 `reset_slots` + 逐步重放 `action_prefix`；
    2. 携带本地存在的 `arenabar_replay_path` 与 `decision_idx`：通过 `load_human_replay_game` 精确加载目标决策槽。

    对每一例通过盘面指纹校验的硬案，同时写出：
    - `restraint_frames/<case_id>.npz`（`save_obs_npz` 单帧公开观测）
    - `restraint_frames/<case_id>_pair.npz`（兼容 `holdout.py` 且携带真实
      `transition_feat [2, 28]` + `trans_valid=[True]`）
    - `restraint_frames/<case_id>_all.npz`（完整响应窗全部合法动作、掩码及 `transition_feat [K, 28]`，
      支持对多动作窗口执行严格的 `log_pi(Pass) > max_{a != Pass} log_pi(a)` 全窗克制评测）

    Args:
        cases: `extract_human_restraint_cases` 输出的案例列表。
        out_dir: E5.1 套件输出根目录。
        ext: 原生桥接模块。
        pack: 对应规则包路径（V136 与 `riftbound_wave6.tcgpak` 均含完全一致的 1,106 张卡序）。
        decks: 参考构筑目录。
        max_slots: 加载 ArenaBar 人类回放时的最大槽位数。
        rules: 规则参数配置，默认 `pv2` 规范口径。

    Returns:
        `(updated_cases, materialization_summary)` 二元组。
    """
    eff_rules = rules or Feat4Rules(payment_version=2, suppress_basic_runes=True, fold_equivalent_runes=True)
    pool = ext.Feat4EnvPool(
        str(pack),
        str(decks),
        max(4, int(max_slots)),
        known_to_viewer=True,
        enable_privileged=True,
        enable_transition=True,
        allow_banned=True,
        **eff_rules.pool_kwargs(),
    )
    card_ids = list(pool.card_ids)
    deck_to_idx = {did: idx for idx, did in enumerate(pool.deck_ids)}
    frames_dir = out_dir / "restraint_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    loaded_replay_path: str | None = None
    slot_by_decision: dict[int, int] = {}

    updated: list[dict[str, Any]] = []
    ok_with_t28 = 0
    ok_no_t28 = 0
    failed = 0

    for item in cases:
        case = dict(item)
        sid: int | None = None
        replay_err: str | None = None

        action_prefix = case.get("action_prefix") or []
        d0_name = str(case.get("deck0") or "")
        d1_name = str(case.get("deck1") or "")
        replay_path_str = str(case.get("arenabar_replay_path") or "")
        dec_idx = case.get("decision_idx")

        if action_prefix and d0_name in deck_to_idx and d1_name in deck_to_idx:
            try:
                pool.reset_slots(
                    [(0, deck_to_idx[d0_name], deck_to_idx[d1_name], int(case["seed"]))],
                    first_seat=case.get("first_seat"),
                )
                for step_i, wire in enumerate(action_prefix):
                    wins = pool.step([(0, wire)])
                    if wins[0] is not None:
                        raise ValueError(f"action_prefix terminated early at step {step_i}")
                sid = 0
                loaded_replay_path = None
            except Exception as exc:
                replay_err = f"action_prefix replay failed: {exc}"
        elif replay_path_str and dec_idx is not None and Path(replay_path_str).is_file():
            try:
                if loaded_replay_path != replay_path_str:
                    rows = pool.load_human_replay_game(
                        replay_path_str,
                        seed=int(case["seed"]),
                        max_slots=int(max_slots),
                    )
                    loaded_replay_path = replay_path_str
                    slot_by_decision = {int(r["decision_idx"]): int(r["slot_id"]) for r in rows}
                sid = slot_by_decision.get(int(dec_idx))
                if sid is None:
                    replay_err = f"decision_idx={dec_idx} not found within max_slots={max_slots}"
            except Exception as exc:
                replay_err = f"load_human_replay_game failed: {exc}"
        else:
            replay_err = "neither replayable action_prefix nor existing arenabar_replay_path available"

        if sid is None:
            case["materialized_status"] = "unmaterialized"
            case["materialization_error"] = replay_err
            failed += 1
            updated.append(case)
            continue

        metrics = pool.endgame_metrics_for_slots([sid], compute_fingerprints=True, compute_legal_count=False)[0]
        actual_fp = str(metrics["public_board_fingerprint"])
        expected_fp = str(case.get("public_board_fingerprint") or "")
        if expected_fp and actual_fp != expected_fp:
            case["materialized_status"] = "fingerprint_mismatch"
            case["materialization_error"] = f"expected fp={expected_fp[:16]} got {actual_fp[:16]}"
            failed += 1
            updated.append(case)
            continue

        batch = pool.observe_and_legal_batch([sid], limit=4096)
        if batch.get("errors") or len(batch.get("forced_slots", ())) > 0:
            case["materialized_status"] = "forced_or_error"
            case["materialization_error"] = "slot is forced or returned bridge error"
            failed += 1
            updated.append(case)
            continue

        obs = pool.observe_for_slots([sid])
        seqs = batch["sequences"]
        masks = batch["masks"]
        paths = split_paths(seqs)
        descs = [describe_wire_action(obs, p.tolist(), card_ids) for p in paths]
        pass_indices = [i for i, p in enumerate(paths) if _first_verb(p.tolist()) == VERB_PASS]
        if not pass_indices or len(paths) < 2:
            case["materialized_status"] = "missing_pass_or_single_legal"
            case["materialization_error"] = f"pass_indices={pass_indices}, num_legal={len(paths)}"
            failed += 1
            updated.append(case)
            continue

        pass_idx = pass_indices[0]
        disf_idx, exact_disf = _pick_disfavored_legal_index(
            paths,
            descs,
            pass_idx,
            explicit_path=case.get("disfavored_action_path"),
            explicit_desc=str(case.get("disfavored_action_desc") or ""),
        )

        p_pref, m_pref, l_pref = extract_leaf_with_masks(seqs, masks, pass_idx)
        p_disf, m_disf, l_disf = extract_leaf_with_masks(seqs, masks, disf_idx)

        tv_raw = batch.get("trans_valid")
        tf_raw = batch.get("transition_feat")
        has_real_t28 = bool(
            tv_raw is not None
            and tf_raw is not None
            and len(tv_raw) > 0
            and bool(np.asarray(tv_raw, dtype=bool).reshape(-1)[0])
            and np.isfinite(np.asarray(tf_raw, dtype=np.float32)).all()
        )

        cid = case["case_id"]
        obs_rel = f"restraint_frames/{cid}.npz"
        pair_rel = f"restraint_frames/{cid}_pair.npz"
        all_rel = f"restraint_frames/{cid}_all.npz"
        save_obs_npz(out_dir / obs_rel, obs)

        pair_payload: dict[str, Any] = {
            "preferred_path": p_pref,
            "preferred_mask_syms": m_pref,
            "preferred_mask_lens": l_pref,
            "disfavored_path": p_disf,
            "disfavored_mask_syms": m_disf,
            "disfavored_mask_lens": l_disf,
        }
        all_payload: dict[str, Any] = {
            "seq_offsets": np.asarray(seqs["offsets"], dtype=np.uint64),
            "seq_symbols": np.asarray(seqs["symbols"], dtype=np.uint64),
            "mask_offsets": np.asarray(masks["offsets"], dtype=np.uint64),
            "mask_symbols": np.asarray(masks["symbols"], dtype=np.uint64),
            "pass_index": np.asarray([pass_idx], dtype=np.int64),
            "disfavored_index": np.asarray([disf_idx], dtype=np.int64),
            "action_descs": np.asarray(descs, dtype=str),
        }
        if has_real_t28:
            tf_all = np.asarray(tf_raw, dtype=np.float32)
            pair_payload["transition_feat"] = np.stack([tf_all[pass_idx], tf_all[disf_idx]], axis=0).astype(np.float32)
            pair_payload["trans_valid"] = np.asarray([True], dtype=bool)
            all_payload["transition_feat"] = tf_all.astype(np.float32)
            all_payload["trans_valid"] = np.asarray([True], dtype=bool)
            ok_with_t28 += 1
        else:
            ok_no_t28 += 1

        np.savez_compressed(out_dir / pair_rel, **pair_payload)
        np.savez_compressed(out_dir / all_rel, **all_payload)

        case["obs_file"] = obs_rel
        case["pair_file"] = pair_rel
        case["all_legal_file"] = all_rel
        case["preferred_action_desc"] = descs[pass_idx]
        case["preferred_action_path"] = paths[pass_idx].tolist()
        if not case.get("disfavored_action_desc"):
            case["disfavored_action_desc"] = descs[disf_idx]
        if not case.get("disfavored_action_path"):
            case["disfavored_action_path"] = paths[disf_idx].tolist()
        case["legal_action_count"] = len(paths)
        case["legal_action_descs"] = descs
        case["eval_mode"] = "exact_pair" if (exact_disf and len(paths) == 2) else "full_window_pass_argmax"
        case["has_real_trans28"] = has_real_t28
        case["materialized_status"] = "materialized_with_trans28" if has_real_t28 else "materialized_no_trans28"
        case["fingerprint_verified"] = True
        updated.append(case)

    summary = {
        "total_cases": len(cases),
        "materialized_with_trans28": ok_with_t28,
        "materialized_no_trans28": ok_no_t28,
        "failed_or_skipped": failed,
        "card_ids_sha256": compute_card_ids_sha256(card_ids),
    }
    return updated, summary


def build_e5_1_response_suite(
    e5_dir: Path,
    human_jsonl_paths: Sequence[Path],
    out_dir: Path,
    *,
    min_wp_gap: float = 0.15,
    materialize_human: bool = False,
    ext: Any | None = None,
    pack: Path = DEFAULT_PACK,
    decks: Path = DEFAULT_DECKS,
    max_slots: int = 64,
    pre_materialized_human_dir: Path | None = None,
) -> dict[str, Any]:
    """无损聚合原 E5（优先使用已补齐 `trans28` 副本）与真实人类响应克制硬案，生成 `e5_1_response_suite.v1`

    安全不变量：
    - 严禁 `out_dir == e5_dir`，确保原 E5 目录保持严格只读；
    - 无损保留原 E5 全部 46 对样本（同时输出 `holdout_flips.json` 以兼容既有 `holdout.py`），
      并将原 E5 链响应 6 对拆分为「正例反制（`chain_positive_react_cases`）」与
      「负例克制（并入 `response_restraint_pass_cases`）」，叠加人类 `chain/battle` 响应克制硬案。

    Args:
        e5_dir: 只读 E5 目录（推荐使用 `audit_e5_trans28.py` 产出的已补录真实 `trans28` 目录）。
        human_jsonl_paths: `human_replay_miner.py` 导出的 JSONL 路径列表（允许为空列表）。
        out_dir: E5.1 扩展套件输出目录（必须不同于 `e5_dir`）。
        min_wp_gap: 人类响应克制案例的最小配对胜率差门槛。
        materialize_human: 是否调用原生桥接在纯 CPU 上将人类响应克制案例物化为携带 `trans28` 的 `.npz`。
        ext: 当 `materialize_human=True` 时传入的原生桥接模块（缺省自动加载只读训练桥）。
        pack: 规则包路径。
        decks: 构筑目录路径。
        max_slots: 加载 ArenaBar 人类回放的最大槽位数。
        pre_materialized_human_dir: 可选预物化人类 `.npz` 目录（供离线复用或单测直接拷贝）。

    Returns:
        落盘至 `out_dir/e5_1_manifest.json` 的完整 `e5_1_response_suite.v1` 清单字典。

    Raises:
        ValueError: `out_dir` 与 `e5_dir` 指向同一目录。
    """
    if e5_dir.resolve() == out_dir.resolve():
        raise ValueError("out_dir must be distinct from e5_dir to keep original E5 strictly read-only")

    out_dir.mkdir(parents=True, exist_ok=True)
    e5_audit = audit_e5_directory(e5_dir)
    spec = json.loads((e5_dir / "holdout_flips.json").read_text(encoding="utf-8-sig"))
    _copy_if_exists(e5_dir / "holdout_flips.json", out_dir / "holdout_flips.json")

    backfill_manifest_path = e5_dir / "trans28_backfill_manifest.json"
    backfill_manifest: dict[str, Any] | None = None
    unreplayable_by_pair: dict[str, dict[str, Any]] = {}
    if backfill_manifest_path.is_file():
        backfill_manifest = json.loads(backfill_manifest_path.read_text(encoding="utf-8-sig"))
        _copy_if_exists(backfill_manifest_path, out_dir / "trans28_backfill_manifest.json")
        for u in backfill_manifest.get("unreplayable_frames") or []:
            unreplayable_by_pair[str(u.get("pair_id", ""))] = u

    frame_status_by_pair_file = {
        str(fr["pair_file"]): (fr["status"] == "valid_trans28") for fr in e5_audit["action_frames"]
    }

    # 1. 受益人公开胜率翻转（24 对）——无损拷贝全部观测文件。
    beneficiary_pairs: list[dict[str, Any]] = []
    for p in spec["beneficiary_flip_pairs"]:
        for key in ("winner_view", "loser_view"):
            rel = p[key]["obs_file"]
            _copy_if_exists(e5_dir / rel, out_dir / rel)
        beneficiary_pairs.append(dict(p))

    # 2. 目标辨别（16 对）——无损拷贝观测与动作对文件，并显式标注 trans28 实测状态。
    target_pairs: list[dict[str, Any]] = []
    for p in spec["target_choice_flip_pairs"]:
        _copy_if_exists(e5_dir / p["obs_file"], out_dir / p["obs_file"])
        _copy_if_exists(e5_dir / p["pair_file"], out_dir / p["pair_file"])
        entry = dict(p)
        t_ok = bool(frame_status_by_pair_file.get(str(p["pair_file"]), False))
        entry["has_real_trans28"] = t_ok
        unrep = unreplayable_by_pair.get(str(p["pair_id"]))
        entry["unreplayable_reason"] = unrep.get("error_detail") if unrep else None
        entry["diverge_step"] = unrep.get("diverge_step") if unrep else None
        target_pairs.append(entry)

    # 3. 链响应拆分：正例反制（6 帧）与负例克制（6 帧），同时保留旧双向配对索引。
    chain_positive_cases: list[dict[str, Any]] = []
    e5_restraint_cases: list[dict[str, Any]] = []
    legacy_response_pairs: list[dict[str, Any]] = []

    for p in spec["response_direction_flip_pairs"]:
        pos = dict(p["positive"])
        neg = dict(p["negative"])
        for sub in (pos, neg):
            _copy_if_exists(e5_dir / sub["obs_file"], out_dir / sub["obs_file"])
            _copy_if_exists(e5_dir / sub["pair_file"], out_dir / sub["pair_file"])

        pos_t28 = bool(frame_status_by_pair_file.get(str(pos["pair_file"]), False))
        neg_t28 = bool(frame_status_by_pair_file.get(str(neg["pair_file"]), False))
        pos_id = f"{p['pair_id']}_pos"
        neg_id = f"{p['pair_id']}_neg"

        chain_positive_cases.append(
            {
                "case_id": pos_id,
                "origin": "e5_positive_react",
                "pair_id": p["pair_id"],
                "seed": int(pos["seed"]),
                "decks": list(pos["decks"]),
                "obs_file": pos["obs_file"],
                "pair_file": pos["pair_file"],
                "react_name": str(pos.get("react_name", "")),
                "top_own": bool(pos.get("top_own", False)),
                "phase_tag": "chain",
                "has_real_trans28": pos_t28,
            }
        )
        e5_restraint_cases.append(
            {
                "case_id": neg_id,
                "origin": "e5_negative_pass",
                "origin_kind": "e5_negative_pass",
                "pair_id": p["pair_id"],
                "game_id": f"e5_s{int(neg['seed'])}",
                "series_id": f"e5_s{int(neg['seed'])}",
                "split": "holdout",
                "seed": int(neg["seed"]),
                "decks": list(neg["decks"]),
                "turn": None,
                "step": None,
                "phase_tag": "chain",
                "top_own": bool(neg.get("top_own", False)),
                "preferred_action_desc": "Pass",
                "disfavored_action_desc": str(neg.get("react_name", "blind_react")),
                "wp_gap": None,
                "is_human_innovation": False,
                "pool_weight": 1.0,
                "eval_mode": "exact_pair",
                "obs_file": neg["obs_file"],
                "pair_file": neg["pair_file"],
                "all_legal_file": None,
                "has_real_trans28": neg_t28,
                "materialized_status": "materialized_with_trans28" if neg_t28 else "materialized_no_trans28",
            }
        )
        legacy_response_pairs.append({"pair_id": p["pair_id"], "pos_case_id": pos_id, "neg_case_id": neg_id})

    # 4. 抽取并可选物化真实人类 chain/battle 响应克制硬案。
    raw_human_records = _load_records_from_jsonl_paths(human_jsonl_paths) if human_jsonl_paths else []
    human_cases, ingest_audit = extract_human_restraint_cases(raw_human_records, min_wp_gap=min_wp_gap)

    materialization_summary: dict[str, Any] | None = None
    if materialize_human and human_cases:
        bridge_ext = ext if ext is not None else bridge(training=True)
        human_cases, materialization_summary = materialize_human_restraint_frames(
            human_cases,
            out_dir,
            ext=bridge_ext,
            pack=pack,
            decks=decks,
            max_slots=max_slots,
        )
    elif pre_materialized_human_dir is not None and human_cases:
        # 供测试或预物化复用：若目标目录已有对应 `<case_id>.npz` 与 `<case_id>_pair.npz` 则无损拷入。
        reused_t28 = 0
        for case in human_cases:
            cid = case["case_id"]
            src_obs = pre_materialized_human_dir / f"{cid}.npz"
            src_pair = pre_materialized_human_dir / f"{cid}_pair.npz"
            src_all = pre_materialized_human_dir / f"{cid}_all.npz"
            if src_obs.is_file() and src_pair.is_file():
                obs_rel = f"restraint_frames/{cid}.npz"
                pair_rel = f"restraint_frames/{cid}_pair.npz"
                _copy_if_exists(src_obs, out_dir / obs_rel)
                _copy_if_exists(src_pair, out_dir / pair_rel)
                case["obs_file"] = obs_rel
                case["pair_file"] = pair_rel
                if src_all.is_file():
                    all_rel = f"restraint_frames/{cid}_all.npz"
                    _copy_if_exists(src_all, out_dir / all_rel)
                    case["all_legal_file"] = all_rel
                with np.load(out_dir / pair_rel, allow_pickle=False) as pz:
                    has_t28 = bool(
                        "transition_feat" in pz
                        and bool(np.asarray(pz.get("trans_valid", [True]), dtype=bool).reshape(-1)[0])
                    )
                case["has_real_trans28"] = has_t28
                case["materialized_status"] = "materialized_with_trans28" if has_t28 else "materialized_no_trans28"
                reused_t28 += int(has_t28)
        materialization_summary = {
            "total_cases": len(human_cases),
            "materialized_with_trans28": reused_t28,
            "materialized_no_trans28": sum(1 for c in human_cases if c["obs_file"] and not c["has_real_trans28"]),
            "failed_or_skipped": sum(1 for c in human_cases if not c["obs_file"]),
        }

    all_restraint_cases = e5_restraint_cases + human_cases

    manifest: dict[str, Any] = {
        "schema": E5_1_RESPONSE_SUITE_SCHEMA,
        "e5_source_dir": str(e5_dir),
        "human_jsonl_sources": [str(Path(p)) for p in human_jsonl_paths],
        "e5_base_audit_counts": e5_audit["counts"],
        "backfill_manifest_summary": (
            {
                "recovered_frame_count": backfill_manifest.get("recovered_frame_count"),
                "unreplayable_frame_count": backfill_manifest.get("unreplayable_frame_count"),
                "unreplayable_pair_ids": [
                    u.get("pair_id") for u in (backfill_manifest.get("unreplayable_frames") or [])
                ],
            }
            if backfill_manifest is not None
            else None
        ),
        "human_ingest_audit": ingest_audit,
        "human_materialization_summary": materialization_summary,
        "suite_counts": {
            "beneficiary_vpub_pairs": len(beneficiary_pairs),
            "target_choice_pairs": len(target_pairs),
            "target_choice_with_trans28": sum(1 for t in target_pairs if t["has_real_trans28"]),
            "chain_positive_react_cases": len(chain_positive_cases),
            "chain_positive_with_trans28": sum(1 for c in chain_positive_cases if c["has_real_trans28"]),
            "response_restraint_pass_total": len(all_restraint_cases),
            "response_restraint_e5_negative": len(e5_restraint_cases),
            "response_restraint_human_total": len(human_cases),
            "response_restraint_human_materialized": sum(1 for c in human_cases if c.get("obs_file") is not None),
            "response_restraint_human_with_trans28": sum(1 for c in human_cases if c.get("has_real_trans28")),
            "response_restraint_human_innovation_3x": sum(1 for c in human_cases if c.get("is_human_innovation")),
        },
        "beneficiary_vpub_pairs": beneficiary_pairs,
        "target_choice_pairs": target_pairs,
        "chain_positive_react_cases": chain_positive_cases,
        "response_restraint_pass_cases": all_restraint_cases,
        "legacy_response_pairs": legacy_response_pairs,
    }
    (out_dir / "e5_1_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


@torch.inference_mode()
def _score_full_window_restraint(
    model: V4Model,
    obs: dict[str, Any],
    all_npz_path: Path,
    device: torch.device,
    *,
    synergy_pool: Any | None = None,
) -> dict[str, Any]:
    """在完整响应窗上计算 `Pass` 对所有合法非 Pass 动作的对数概率边际与概率质量"""
    with np.load(all_npz_path, allow_pickle=False) as buf:
        seqs = {
            "offsets": np.asarray(buf["seq_offsets"], dtype=np.uint64),
            "symbols": np.asarray(buf["seq_symbols"], dtype=np.uint64),
        }
        masks = {
            "offsets": np.asarray(buf["mask_offsets"], dtype=np.uint64),
            "symbols": np.asarray(buf["mask_symbols"], dtype=np.uint64),
        }
        pass_idx = int(np.asarray(buf["pass_index"], dtype=np.int64).reshape(-1)[0])
        disf_idx = int(np.asarray(buf["disfavored_index"], dtype=np.int64).reshape(-1)[0])
        descs = [str(x) for x in buf["action_descs"].tolist()]
        num_paths = len(seqs["offsets"]) - 1

        score_kwargs: dict[str, Any] = {}
        used_real_t28 = False
        dim = int(model.config.transition_dim)
        if dim > 0:
            if "transition_feat" in buf:
                tf = np.asarray(buf["transition_feat"], dtype=np.float32)
                tv = (
                    np.asarray(buf["trans_valid"], dtype=bool).reshape(-1)
                    if "trans_valid" in buf
                    else np.asarray([True], dtype=bool)
                )
                if tf.shape == (num_paths, dim) and np.isfinite(tf).all() and bool(tv[0]):
                    score_kwargs = {"transition_feat": tf, "trans_valid": tv[:1]}
                    used_real_t28 = True
            if not score_kwargs:
                score_kwargs = {
                    "transition_feat": np.zeros((num_paths, dim), dtype=np.float32),
                    "trans_valid": np.asarray([False], dtype=bool),
                }

    frame_offsets = np.asarray([0, num_paths], dtype=np.int64)
    if model.config.num_syn_bits:
        if synergy_pool is None:
            raise ValueError("feat4.1 E5.1 evaluation requires synergy_pool")
        obs = dict(obs)
        synergy_pool.enrich_obs_synergy(obs, sequences=seqs, frame_offsets=frame_offsets.tolist())

    world = model.encode(adapt_batch(obs, device=device, config=model.config))
    lp = model.decoder.score_log_probs(world, seqs, frame_offsets, masks, **score_kwargs).float().cpu().numpy()
    v_pub = float(world.v_pub_logit.float().sigmoid().item())

    # 归一化后计算 Pass 概率与最强非 Pass 动作（避免未配分漂移影响概率展示）。
    lse = float(np.logaddexp.reduce(lp))
    probs = np.exp(lp - lse)
    non_pass_indices = [i for i in range(num_paths) if i != pass_idx]
    best_non_pass_idx = max(non_pass_indices, key=lambda i: float(lp[i]))

    return {
        "pass_logp": float(lp[pass_idx]),
        "best_non_pass_logp": float(lp[best_non_pass_idx]),
        "best_non_pass_desc": descs[best_non_pass_idx],
        "disfavored_logp": float(lp[disf_idx]),
        "disfavored_desc": descs[disf_idx],
        "full_window_margin": float(lp[pass_idx] - lp[best_non_pass_idx]),
        "pairwise_margin": float(lp[pass_idx] - lp[disf_idx]),
        "pass_prob": float(probs[pass_idx]),
        "top_action_desc": descs[int(np.argmax(lp))],
        "v_pub": v_pub,
        "used_real_trans28": used_real_t28,
    }


def evaluate_e5_1_suite(
    model: V4Model,
    suite_dir: Path,
    device: torch.device,
    *,
    label: str = "model",
    synergy_pool: Any | None = None,
    transition_provider: holdout_mod.TransitionProvider | None = None,
) -> dict[str, Any]:
    """在 `e5_1_response_suite.v1` 上执行四维独立棋力评测

    明确拆算四大独立分项得分（不互相淹没）：
    1. `beneficiary_vpub_acc`（受益人公开胜率双向符号翻转）；
    2. `target_choice_acc`（同家族目标辨别）；
    3. `chain_positive_react_acc`（链响应正例：该反制时果断反制）；
    4. `response_restraint_pass_acc`（响应克制：该留牌时克制 `Pass`，联合 E5 负例与真人 `chain/battle` 硬案，
       同时提供 E5 负例、真人克制总计、按 `chain`/`battle` 细分及 `3×` 创新加权子指标）。

    Args:
        model: 待评测公开 `V4Model`。
        suite_dir: 包含 `e5_1_manifest.json` 的 E5.1 评测集目录。
        device: 推理设备（推荐纯 CPU，零 GPU 争抢）。
        label: 模型显示名（用于 Markdown 多模型对比表列头）。
        synergy_pool: 当模型启用 `num_syn_bits > 0` 时传入的协同池。
        transition_provider: 可选离线过渡摘要回调。

    Returns:
        包含 `summary`（含 `four_axis_scores` 与顶层四大标量分项）及四类逐题明细行的字典。
    """
    manifest = json.loads((suite_dir / "e5_1_manifest.json").read_text(encoding="utf-8-sig"))
    transition_required = bool(model.config.transition_dim > 0)
    trans_eval_frames = 0
    trans_zero_frames = 0

    # 维度 1：受益人公开胜率翻转（beneficiary_vpub_acc）
    ben_rows: list[dict[str, Any]] = []
    provably_lost_vals: list[float] = []
    for pair in manifest["beneficiary_vpub_pairs"]:
        w_obs = _load_obs_npz(suite_dir / pair["winner_view"]["obs_file"])
        l_obs = _load_obs_npz(suite_dir / pair["loser_view"]["obs_file"])
        v_win = holdout_mod._score_v_pub(model, w_obs, device, synergy_pool=synergy_pool)
        v_lose = holdout_mod._score_v_pub(model, l_obs, device, synergy_pool=synergy_pool)
        order_hit = v_win > v_lose
        sign_hit = v_win > 0.5 > v_lose
        if pair["loser_view"].get("provably_lost_public", False):
            provably_lost_vals.append(v_lose)
        ben_rows.append(
            {
                "pair_id": pair["pair_id"],
                "seed": int(pair["seed"]),
                "v_win": round(v_win, 6),
                "v_lose": round(v_lose, 6),
                "margin": round(v_win - v_lose, 6),
                "order_hit": bool(order_hit),
                "hit": bool(sign_hit),
            }
        )

    # 维度 2：目标辨别（target_choice_acc）
    tgt_rows: list[dict[str, Any]] = []
    for pair in manifest["target_choice_pairs"]:
        obs = _load_obs_npz(suite_dir / pair["obs_file"])
        lp_pref, lp_disf, _, t_ok = holdout_mod._score_pair_paths(
            model,
            obs,
            suite_dir / pair["pair_file"],
            device,
            synergy_pool=synergy_pool,
            transition_provider=transition_provider,
            pair_spec=pair,
            return_transition_status=True,
        )
        if transition_required:
            trans_eval_frames += int(t_ok)
            trans_zero_frames += int(not t_ok)
        margin = lp_pref - lp_disf
        tgt_rows.append(
            {
                "pair_id": pair["pair_id"],
                "seed": int(pair["seed"]),
                "preferred": pair.get("preferred_name", ""),
                "disfavored": pair.get("disfavored_name", ""),
                "margin": round(margin, 6),
                "hit": bool(margin > 0.0),
                "transition_evaluated": bool(t_ok) if transition_required else None,
            }
        )

    # 维度 3：链响应正例反制（chain_positive_react_acc）
    pos_rows: list[dict[str, Any]] = []
    pos_hit_by_id: dict[str, bool] = {}
    for case in manifest["chain_positive_react_cases"]:
        obs = _load_obs_npz(suite_dir / case["obs_file"])
        lp_pref, lp_disf, _, t_ok = holdout_mod._score_pair_paths(
            model,
            obs,
            suite_dir / case["pair_file"],
            device,
            synergy_pool=synergy_pool,
            transition_provider=transition_provider,
            pair_spec=case,
            return_transition_status=True,
        )
        if transition_required:
            trans_eval_frames += int(t_ok)
            trans_zero_frames += int(not t_ok)
        margin = lp_pref - lp_disf
        hit = bool(margin > 0.0)
        pos_hit_by_id[case["case_id"]] = hit
        pos_rows.append(
            {
                "case_id": case["case_id"],
                "pair_id": case.get("pair_id"),
                "seed": int(case["seed"]),
                "react_name": case.get("react_name", ""),
                "top_own": bool(case.get("top_own", False)),
                "margin": round(margin, 6),
                "hit": hit,
                "transition_evaluated": bool(t_ok) if transition_required else None,
            }
        )

    # 维度 4：响应克制 Pass（response_restraint_pass_acc）
    restraint_rows: list[dict[str, Any]] = []
    neg_hit_by_id: dict[str, bool] = {}
    unmaterialized_cases: list[str] = []

    for case in manifest["response_restraint_pass_cases"]:
        obs_rel = case.get("obs_file")
        pair_rel = case.get("pair_file")
        all_rel = case.get("all_legal_file")
        if not obs_rel or (not pair_rel and not all_rel):
            unmaterialized_cases.append(str(case["case_id"]))
            restraint_rows.append(
                {
                    "case_id": case["case_id"],
                    "origin": case["origin"],
                    "game_id": case.get("game_id", ""),
                    "phase_tag": case.get("phase_tag", "chain"),
                    "turn": case.get("turn"),
                    "wp_gap": case.get("wp_gap"),
                    "is_human_innovation": bool(case.get("is_human_innovation", False)),
                    "pool_weight": float(case.get("pool_weight", 1.0)),
                    "disfavored_action_desc": case.get("disfavored_action_desc", ""),
                    "evaluated": False,
                    "hit": None,
                    "margin": None,
                    "pass_prob": None,
                    "top_action_desc": None,
                    "transition_evaluated": None,
                }
            )
            continue

        obs = _load_obs_npz(suite_dir / obs_rel)
        use_full_window = bool(all_rel and (suite_dir / all_rel).is_file() and case.get("eval_mode") != "exact_pair")
        if use_full_window:
            fw = _score_full_window_restraint(model, obs, suite_dir / all_rel, device, synergy_pool=synergy_pool)
            margin = fw["full_window_margin"]
            pairwise_margin = fw["pairwise_margin"]
            pass_prob = fw["pass_prob"]
            top_action_desc = fw["top_action_desc"]
            t_ok = bool(fw["used_real_trans28"])
        else:
            lp_pref, lp_disf, _, t_ok = holdout_mod._score_pair_paths(
                model,
                obs,
                suite_dir / pair_rel,
                device,
                synergy_pool=synergy_pool,
                transition_provider=transition_provider,
                pair_spec=case,
                return_transition_status=True,
            )
            margin = lp_pref - lp_disf
            pairwise_margin = margin
            # 二分类对内 softmax 概率（Pass vs 劣选动作）。
            pass_prob = float(1.0 / (1.0 + np.exp(-np.clip(margin, -40.0, 40.0))))
            top_action_desc = "Pass" if margin > 0.0 else str(case.get("disfavored_action_desc") or "blind_react")

        if transition_required:
            trans_eval_frames += int(t_ok)
            trans_zero_frames += int(not t_ok)

        hit = bool(margin > 0.0)
        neg_hit_by_id[case["case_id"]] = hit
        restraint_rows.append(
            {
                "case_id": case["case_id"],
                "origin": case["origin"],
                "origin_kind": case.get("origin_kind"),
                "game_id": case.get("game_id", ""),
                "series_id": case.get("series_id", ""),
                "split": case.get("split", "holdout"),
                "phase_tag": case.get("phase_tag", "chain"),
                "turn": case.get("turn"),
                "top_own": bool(case.get("top_own", False)),
                "wp_gap": case.get("wp_gap"),
                "is_human_innovation": bool(case.get("is_human_innovation", False)),
                "pool_weight": float(case.get("pool_weight", 1.0)),
                "disfavored_action_desc": case.get("disfavored_action_desc", ""),
                "eval_mode": "full_window_pass_argmax" if use_full_window else "exact_pair",
                "evaluated": True,
                "hit": hit,
                "margin": round(float(margin), 6),
                "pairwise_margin": round(float(pairwise_margin), 6),
                "pass_prob": round(float(pass_prob), 6),
                "top_action_desc": top_action_desc,
                "transition_evaluated": bool(t_ok) if transition_required else None,
            }
        )

    # 汇总四大独立维度指标。
    ben_n = len(ben_rows)
    ben_hits = sum(int(r["hit"]) for r in ben_rows)
    ben_acc = ben_hits / max(1, ben_n)

    tgt_n = len(tgt_rows)
    tgt_hits = sum(int(r["hit"]) for r in tgt_rows)
    tgt_acc = tgt_hits / max(1, tgt_n)
    tgt_t28_rows = [r for r in tgt_rows if r["transition_evaluated"] is True]
    tgt_t28_acc = (
        sum(int(r["hit"]) for r in tgt_t28_rows) / len(tgt_t28_rows)
        if tgt_t28_rows
        else (tgt_acc if not transition_required else None)
    )

    pos_n = len(pos_rows)
    pos_hits = sum(int(r["hit"]) for r in pos_rows)
    pos_acc = pos_hits / max(1, pos_n)
    own_pos = [r for r in pos_rows if r["top_own"]]

    eval_restraint = [r for r in restraint_rows if r["evaluated"]]
    rest_n = len(eval_restraint)
    rest_hits = sum(int(bool(r["hit"])) for r in eval_restraint)
    rest_acc = rest_hits / max(1, rest_n)
    rest_total_w = sum(float(r["pool_weight"]) for r in eval_restraint)
    rest_hit_w = sum(float(r["pool_weight"]) for r in eval_restraint if r["hit"])
    rest_weighted_acc = rest_hit_w / rest_total_w if rest_total_w > 0.0 else 0.0

    e5_neg_rows = [r for r in eval_restraint if r["origin"] == "e5_negative_pass"]
    human_rest_rows = [r for r in eval_restraint if r["origin"] == "human_restraint_pass"]
    human_innov_rows = [r for r in human_rest_rows if r["is_human_innovation"]]
    human_by_phase: dict[str, dict[str, Any]] = {}
    for ph in sorted({str(r["phase_tag"]) for r in human_rest_rows}):
        sub = [r for r in human_rest_rows if r["phase_tag"] == ph]
        h_cnt = sum(int(bool(r["hit"])) for r in sub)
        human_by_phase[ph] = {"hits": h_cnt, "total": len(sub), "acc": h_cnt / len(sub)}

    legacy_pairs = manifest.get("legacy_response_pairs") or []
    legacy_resp_hits = sum(
        int(pos_hit_by_id.get(lp["pos_case_id"], False) and neg_hit_by_id.get(lp["neg_case_id"], False))
        for lp in legacy_pairs
    )
    legacy_total = ben_n + len(legacy_pairs) + tgt_n
    legacy_hits = ben_hits + legacy_resp_hits + tgt_hits

    macro_four_axis = float(np.mean([ben_acc, tgt_acc, pos_acc, rest_acc]))

    summary: dict[str, Any] = {
        "schema": E5_1_RESPONSE_SUITE_SCHEMA,
        "label": label,
        "beneficiary_vpub_acc": round(ben_acc, 6),
        "target_choice_acc": round(tgt_acc, 6),
        "chain_positive_react_acc": round(pos_acc, 6),
        "response_restraint_pass_acc": round(rest_acc, 6),
        "response_restraint_weighted_acc": round(rest_weighted_acc, 6),
        "macro_four_axis_acc": round(macro_four_axis, 6),
        "legacy_e5_overall_bidirectional_hits": legacy_hits,
        "legacy_e5_overall_bidirectional_total": legacy_total,
        "legacy_e5_overall_bidirectional_acc": round(legacy_hits / max(1, legacy_total), 6),
        "legacy_e5_response_bidirectional_hits": legacy_resp_hits,
        "legacy_e5_response_bidirectional_total": len(legacy_pairs),
        "legacy_e5_response_bidirectional_acc": round(legacy_resp_hits / max(1, len(legacy_pairs)), 6),
        "transition_required": transition_required,
        "transition_evaluated_frames": trans_eval_frames,
        "transition_zeroed_frames": trans_zero_frames,
        "four_axis_scores": {
            "beneficiary_vpub": {
                "hits": ben_hits,
                "total": ben_n,
                "acc": round(ben_acc, 6),
                "wilson95": holdout_mod._wilson95(ben_hits, ben_n),
                "order_acc": round(sum(int(r["order_hit"]) for r in ben_rows) / max(1, ben_n), 6),
                "provably_lost_v_pub_mean": (
                    round(float(np.mean(provably_lost_vals)), 6) if provably_lost_vals else None
                ),
            },
            "target_choice": {
                "hits": tgt_hits,
                "total": tgt_n,
                "acc": round(tgt_acc, 6),
                "wilson95": holdout_mod._wilson95(tgt_hits, tgt_n),
                "trans28_only_n": len(tgt_t28_rows),
                "trans28_only_acc": None if tgt_t28_acc is None else round(float(tgt_t28_acc), 6),
            },
            "chain_positive_react": {
                "hits": pos_hits,
                "total": pos_n,
                "acc": round(pos_acc, 6),
                "wilson95": holdout_mod._wilson95(pos_hits, pos_n),
                "own_chain_positive_n": len(own_pos),
                "own_chain_positive_acc": (
                    round(sum(int(r["hit"]) for r in own_pos) / len(own_pos), 6) if own_pos else None
                ),
            },
            "response_restraint_pass": {
                "hits": rest_hits,
                "total": rest_n,
                "acc": round(rest_acc, 6),
                "weighted_acc": round(rest_weighted_acc, 6),
                "wilson95": holdout_mod._wilson95(rest_hits, rest_n),
                "unmaterialized_count": len(unmaterialized_cases),
                "e5_negative_pass": {
                    "hits": sum(int(bool(r["hit"])) for r in e5_neg_rows),
                    "total": len(e5_neg_rows),
                    "acc": round(sum(int(bool(r["hit"])) for r in e5_neg_rows) / max(1, len(e5_neg_rows)), 6),
                },
                "human_restraint_pass": {
                    "hits": sum(int(bool(r["hit"])) for r in human_rest_rows),
                    "total": len(human_rest_rows),
                    "acc": (
                        round(sum(int(bool(r["hit"])) for r in human_rest_rows) / len(human_rest_rows), 6)
                        if human_rest_rows
                        else None
                    ),
                    "wilson95": holdout_mod._wilson95(
                        sum(int(bool(r["hit"])) for r in human_rest_rows), len(human_rest_rows)
                    ),
                    "by_phase": human_by_phase,
                    "human_innovation_3x": {
                        "hits": sum(int(bool(r["hit"])) for r in human_innov_rows),
                        "total": len(human_innov_rows),
                        "acc": (
                            round(sum(int(bool(r["hit"])) for r in human_innov_rows) / len(human_innov_rows), 6)
                            if human_innov_rows
                            else None
                        ),
                    },
                },
            },
        },
    }

    return {
        "summary": summary,
        "beneficiary_rows": ben_rows,
        "target_rows": tgt_rows,
        "chain_positive_rows": pos_rows,
        "response_restraint_rows": restraint_rows,
    }


def _fmt_ratio(hits: int, total: int) -> str:
    if total <= 0:
        return "—"
    return f"{hits}/{total} ({hits * 100.0 / total:.1f}%)"


def render_e5_1_markdown(
    manifest: Mapping[str, Any],
    evaluations: Sequence[Mapping[str, Any]] = (),
    *,
    title: str = "E5.1 扩展响应克制与链交互四维评测报告",
) -> str:
    """渲染适用于 Obsidian 的 E5.1 套件组成摘要、多模型四维对比表与人类响应克制硬案明细

    Args:
        manifest: `e5_1_response_suite.v1` 清单字典。
        evaluations: 一个或多个 `evaluate_e5_1_suite` 返回的评测结果字典。
        title: Markdown 顶层标题。

    Returns:
        格式完整的中文 Obsidian Markdown 文本。
    """
    cnt = manifest["suite_counts"]
    ingest = manifest.get("human_ingest_audit") or {}
    lines = [
        f"# {title}",
        "",
        f"- **协议版本**: `{manifest['schema']}`",
        f"- **E5 基础源（只读未改）**: `{manifest['e5_source_dir']}`",
        (
            f"- **样本组成**: 受益人翻转 `{cnt['beneficiary_vpub_pairs']}` 对 | "
            f"目标辨别 `{cnt['target_choice_pairs']}` 对（真实 `trans28`: `{cnt['target_choice_with_trans28']}`） | "
            f"链正例反制 `{cnt['chain_positive_react_cases']}` 帧"
            f"（真实 `trans28`: `{cnt['chain_positive_with_trans28']}`） | "
            f"响应克制 `Pass` **`{cnt['response_restraint_pass_total']}`** 帧"
            f"（E5 负例 `{cnt['response_restraint_e5_negative']}` + 真人 `chain/battle` 硬案 "
            f"`{cnt['response_restraint_human_total']}`，其中已物化 `{cnt['response_restraint_human_materialized']}`、"
            f"`3×` 人类创新 `{cnt['response_restraint_human_innovation_3x']}`）"
        ),
        (
            f"- **人类挖掘入库审计**: 扫描 `{ingest.get('total_records_scanned', 0)}` 条 -> "
            f"纳入响应克制 `{ingest.get('accepted_restraint_cases', 0)}` 条"
            f"（`3×` 创新 `{ingest.get('accepted_from_human_innovation', 0)}` / "
            f"确认好棋 `{ingest.get('accepted_from_confirmed_good_play', 0)}` / "
            f"盲目响应错题 `{ingest.get('accepted_from_blunder_pass', 0)}`），"
            f"另审计跳过非响应窗 `{ingest.get('skipped_non_response_phase', 0)}` 条"
            f"（含主阶段错题 `{ingest.get('main_phase_blunders_seen', 0)}` 条）、"
            f"弃权 `{ingest.get('skipped_abstained', 0)}` 条"
        ),
    ]

    if evaluations:
        labels = [str(ev["summary"]["label"]) for ev in evaluations]
        lines.extend(
            [
                "",
                "## 1. 四大独立分项得分对比表",
                "",
                "| 独立评测维度 | " + " | ".join(labels) + " |",
                "| --- | " + " | ".join("---:" for _ in labels) + " |",
            ]
        )

        def _row(name: str, cells: Sequence[str]) -> str:
            return f"| {name} | " + " | ".join(cells) + " |"

        lines.append(
            _row(
                "① `beneficiary_vpub_acc`（受益人公开胜率翻转）",
                [
                    _fmt_ratio(
                        ev["summary"]["four_axis_scores"]["beneficiary_vpub"]["hits"],
                        ev["summary"]["four_axis_scores"]["beneficiary_vpub"]["total"],
                    )
                    for ev in evaluations
                ],
            )
        )
        lines.append(
            _row(
                "② `target_choice_acc`（同家族目标辨别）",
                [
                    _fmt_ratio(
                        ev["summary"]["four_axis_scores"]["target_choice"]["hits"],
                        ev["summary"]["four_axis_scores"]["target_choice"]["total"],
                    )
                    for ev in evaluations
                ],
            )
        )
        lines.append(
            _row(
                "③ `chain_positive_react_acc`（链响应正例反制）",
                [
                    _fmt_ratio(
                        ev["summary"]["four_axis_scores"]["chain_positive_react"]["hits"],
                        ev["summary"]["four_axis_scores"]["chain_positive_react"]["total"],
                    )
                    for ev in evaluations
                ],
            )
        )
        lines.append(
            _row(
                "④ `response_restraint_pass_acc`（响应克制 `Pass` 总分）",
                [
                    _fmt_ratio(
                        ev["summary"]["four_axis_scores"]["response_restraint_pass"]["hits"],
                        ev["summary"]["four_axis_scores"]["response_restraint_pass"]["total"],
                    )
                    for ev in evaluations
                ],
            )
        )
        lines.append(
            _row(
                "　├ E5 原负例克制（`chain`）",
                [
                    _fmt_ratio(
                        ev["summary"]["four_axis_scores"]["response_restraint_pass"]["e5_negative_pass"]["hits"],
                        ev["summary"]["four_axis_scores"]["response_restraint_pass"]["e5_negative_pass"]["total"],
                    )
                    for ev in evaluations
                ],
            )
        )
        lines.append(
            _row(
                "　├ 真人 `chain/battle` 响应克制硬案",
                [
                    _fmt_ratio(
                        ev["summary"]["four_axis_scores"]["response_restraint_pass"]["human_restraint_pass"]["hits"],
                        ev["summary"]["four_axis_scores"]["response_restraint_pass"]["human_restraint_pass"]["total"],
                    )
                    for ev in evaluations
                ],
            )
        )
        lines.append(
            _row(
                "　└ 响应克制加权得分（含 `3×` 人类创新权重）",
                [f"{ev['summary']['response_restraint_weighted_acc'] * 100.0:.1f}%" for ev in evaluations],
            )
        )
        lines.append(
            _row(
                "**四维宏平均 `macro_four_axis_acc`**",
                [f"**{ev['summary']['macro_four_axis_acc'] * 100.0:.2f}%**" for ev in evaluations],
            )
        )
        lines.append(
            _row(
                "兼容旧 E5 总体双向 / 链响应双向",
                [
                    (
                        f"{ev['summary']['legacy_e5_overall_bidirectional_hits']}/"
                        f"{ev['summary']['legacy_e5_overall_bidirectional_total']} / "
                        f"{ev['summary']['legacy_e5_response_bidirectional_hits']}/"
                        f"{ev['summary']['legacy_e5_response_bidirectional_total']}"
                    )
                    for ev in evaluations
                ],
            )
        )
        lines.append(
            _row(
                "`trans28` 实测帧 / 零填充帧",
                [
                    f"{ev['summary']['transition_evaluated_frames']} / {ev['summary']['transition_zeroed_frames']}"
                    for ev in evaluations
                ],
            )
        )

    human_cases = [c for c in manifest["response_restraint_pass_cases"] if c["origin"] == "human_restraint_pass"]
    if human_cases:
        eval_maps = [{r["case_id"]: r for r in ev.get("response_restraint_rows", [])} for ev in evaluations]
        model_cols = [f"{ev['summary']['label']} (`Pass` 边际)" for ev in evaluations]
        lines.extend(
            [
                "",
                "## 2. 真实人类 `chain/battle` 响应克制硬案明细",
                "",
                "| 案例 / 对局 | 窗口 / 回合 | 劣选盲目响应 | 实测 `+wp_gap` | 权重 | `trans28` |"
                + ("" if not model_cols else " " + " | ".join(model_cols) + " |"),
                "| --- | --- | --- | ---: | ---: | --- |"
                + ("" if not model_cols else " " + " | ".join("---:" for _ in model_cols) + " |"),
            ]
        )
        for c in human_cases:
            cid = c["case_id"]
            wp_str = f"+{float(c['wp_gap']) * 100.0:.1f} pp" if c.get("wp_gap") is not None else "—"
            w_str = f"{float(c['pool_weight']):.1f}×" + (" (创新)" if c.get("is_human_innovation") else "")
            t28_str = "real" if c.get("has_real_trans28") else str(c.get("materialized_status", "meta"))
            if c.get("eval_mode") == "full_window_pass_argmax" and c.get("legal_action_descs"):
                non_pass_descs = [str(d) for d in c["legal_action_descs"] if str(d).strip().lower() != "pass"]
                disf = " / ".join(non_pass_descs) if non_pass_descs else str(c.get("disfavored_action_desc") or "")
            else:
                disf = str(c.get("disfavored_action_desc") or "non-Pass")
            row_cells = [
                f"`{c['game_id']}` (`{c['split']}`)",
                f"`{c['phase_tag']}` / T{c['turn']} s{c['step']}",
                f"`{disf}`",
                wp_str,
                w_str,
                t28_str,
            ]
            for emap in eval_maps:
                r = emap.get(cid)
                if not r or not r.get("evaluated"):
                    row_cells.append("未物化")
                else:
                    mark = "PASS" if r["hit"] else "FAIL"
                    extra_top = ""
                    if (not r["hit"]) and r.get("eval_mode") == "full_window_pass_argmax" and r.get("top_action_desc"):
                        extra_top = f", top=`{r['top_action_desc']}`"
                    row_cells.append(f"{mark} (`{r['margin']:+.2f}`, p={r['pass_prob'] * 100:.1f}%{extra_top})")
            lines.append("| " + " | ".join(row_cells) + " |")

    lines.append("")
    return "\n".join(lines)


# ============================================================================
# 纯 CPU 离线 `--smoke` 端到端演练（无需本机 GPU）
# ============================================================================


def _make_smoke_obs(n: int = 12, *, request: int = 71, viewer: int = 0) -> dict[str, Any]:
    """构造严格遵循 `FEAT4_COLUMNS` 契约的最小合法单帧公开观测，供纯 CPU `--smoke` 运行"""
    from tcg_ai.common.features.batch import FEAT4_COLUMNS

    bucket = next((b for b in (64, 128, 192, 256) if n <= b), n)
    unsigned = {"frames", "pages", "page_keys", "bucket_counts"}
    obs: dict[str, Any] = {
        key: np.empty((0, len(cols)), dtype=np.uint64 if key in unsigned else np.int64)
        for key, cols in FEAT4_COLUMNS.items()
        if key != "symbols"
    }
    obs["abi"] = "feat4"
    obs["global"] = np.zeros((1, len(FEAT4_COLUMNS["global"])), dtype=np.int64)
    obs["global"][0, [0, 1, 2, 3, 6, 8, 9, 10]] = [4, 1, 1, 1, 2, -1, -1, -1]
    obs["global_player"] = np.zeros((2, len(FEAT4_COLUMNS["global_player"])), dtype=np.int64)
    obs["global_player"][:, :5] = [[1, 7, 8, 1, 1], [0, 4, 8, 4, 0]]

    header = np.zeros((n, len(FEAT4_COLUMNS["token_header"])), dtype=np.int64)
    header[:3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
    header[3:5] = [[11, 1, 1, 0, 3], [11, 1, 1, 1, 4]]
    header[5:, 0] = 10
    header[5:, 4] = np.arange(5, n) % 13
    obs["token_header"] = header

    entity = np.zeros((n, len(FEAT4_COLUMNS["entity_dyn"])), dtype=np.int64)
    entity[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
    entity[:, 38] = 1
    entity[3:5, 14] = 1
    entity[3:5, 5] = [1, 2]
    entity[5:, 0] = np.arange(n - 5) % 13
    obs["entity_dyn"] = entity
    obs["rel_bitmask_u16"] = np.zeros(n * n, dtype=np.uint16)

    indices = list(range(n))
    obs["pages"] = np.asarray([[0, 0, len(indices), bucket]], dtype=np.uint64)
    obs["page_keys"] = np.asarray([[viewer, request, i, 1] for i in indices], dtype=np.uint64)
    obs["bucket_counts"] = np.asarray([[bucket, 1]], dtype=np.uint64)
    obs["frames"] = np.asarray([[viewer, request, 0, 0, n, n, bucket, 0, 0, 1]], dtype=np.uint64)
    return obs


def _write_smoke_pair_npz(
    path: Path,
    *,
    preferred_verb: int,
    disfavored_verb: int,
    t28_pref_val: float | None = 1.8,
    t28_disf_val: float | None = -1.8,
) -> None:
    """写出标准 `holdout.py` 兼容的烟雾测试 `*_pair.npz`"""
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = [0, 0, 0, 0]
    p_sym = [0, preferred_verb, 0, 0]
    d_sym = [0, disfavored_verb, 0, 0]
    payload: dict[str, Any] = {
        "preferred_path": np.asarray([p_sym, stop], dtype=np.uint64),
        "preferred_mask_syms": np.asarray([p_sym, d_sym, stop], dtype=np.uint64),
        "preferred_mask_lens": np.asarray([2, 1], dtype=np.int64),
        "disfavored_path": np.asarray([d_sym, stop], dtype=np.uint64),
        "disfavored_mask_syms": np.asarray([p_sym, d_sym, stop], dtype=np.uint64),
        "disfavored_mask_lens": np.asarray([2, 1], dtype=np.int64),
    }
    if t28_pref_val is not None and t28_disf_val is not None:
        tf = np.zeros((2, 28), dtype=np.float32)
        tf[0, 0] = float(t28_pref_val)
        tf[1, 0] = float(t28_disf_val)
        payload["transition_feat"] = tf
        payload["trans_valid"] = np.asarray([True], dtype=bool)
    np.savez_compressed(path, **payload)


def run_smoke(*, out_dir: Path | None = None) -> dict[str, Any]:
    """运行纯 CPU 离线端到端 `--smoke` 演练

    覆盖：
    1. 模拟 `#100` 已补录 `trans28` 的 E5 目录（含 `trans28_backfill_manifest.json` 与 1 例规则漂移未补录目标帧）；
    2. 模拟 `#96` 真实导出的 `mined_human_blunders.jsonl`（3 例主阶段错题 + 1 例响应窗盲目响应错题）与
       `mined_human_all_evaluated.jsonl`（3 例 `chain/battle` 人类克制 `Pass` 硬案，含 2 例 `3×` 创新盲区）；
    3. 构建 `e5_1_response_suite.v1` 清单并物化人类响应克制张量；
    4. 在两个纯 CPU 轻量 `V4Model` 上完成四维独立评测并渲染 Obsidian Markdown 多模型对比表。

    Args:
        out_dir: 可选持久化输出目录；缺省使用临时目录。

    Returns:
        包含清单计数、两模型四维摘要与渲染 Markdown 的验证字典。
    """
    with tempfile.TemporaryDirectory(prefix="e5_1_smoke_") as tmp:
        root = out_dir if out_dir is not None else Path(tmp)
        e5_src = root / "e5_backfilled_smoke"
        human_pre = root / "human_premat_smoke"
        suite_out = root / "e5_1_suite_smoke"

        obs = _make_smoke_obs()
        obs_lose = _make_smoke_obs(viewer=1)
        obs_lose["global_player"][:, 1] = [1, 7]

        frames_dir = e5_src / "holdout_frames"
        save_obs_npz(frames_dir / "ben_w.npz", obs)
        save_obs_npz(frames_dir / "ben_l.npz", obs_lose)
        save_obs_npz(frames_dir / "resp_p.npz", obs)
        save_obs_npz(frames_dir / "resp_n.npz", obs)
        save_obs_npz(frames_dir / "tgt_0.npz", obs)
        save_obs_npz(frames_dir / "tgt_1.npz", obs)
        _write_smoke_pair_npz(frames_dir / "resp_p_pair.npz", preferred_verb=5, disfavored_verb=1)
        _write_smoke_pair_npz(frames_dir / "resp_n_pair.npz", preferred_verb=1, disfavored_verb=5)
        _write_smoke_pair_npz(frames_dir / "tgt_0_pair.npz", preferred_verb=5, disfavored_verb=10)
        _write_smoke_pair_npz(
            frames_dir / "tgt_1_pair.npz",
            preferred_verb=5,
            disfavored_verb=10,
            t28_pref_val=None,
            t28_disf_val=None,
        )

        e5_spec = {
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
                        "top_own": False,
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
                    "obs_file": "holdout_frames/tgt_1.npz",
                    "pair_file": "holdout_frames/tgt_1_pair.npz",
                    "preferred_name": "a",
                    "disfavored_name": "b",
                },
            ],
        }
        (e5_src / "holdout_flips.json").write_text(json.dumps(e5_spec), encoding="utf-8")
        (e5_src / "trans28_backfill_manifest.json").write_text(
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

        # 模拟 #96 的真实 mined_human_blunders.jsonl + mined_human_all_evaluated.jsonl 结构。
        blunders_jsonl = root / "mined_human_blunders.jsonl"
        all_eval_jsonl = root / "mined_human_all_evaluated.jsonl"
        blunder_rows = [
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
                "played_action_desc": "Move back-alley-bar",
                "best_action_desc": "Play realm-of-death",
                "wp_played": 0.5833,
                "wp_best": 0.9583,
                "wp_gap": 0.375,
                "abstained": False,
                "abstention_verdict": "CONFIDENT_BETTER",
                "difficulty_bucket": "easy",
                "game_id": "M03132_G01",
                "series_id": "M03132",
                "split": "holdout",
                "public_board_fingerprint": "fp_main_001",
                "source": "human_arenabar",
                "pool_weight": 1.0,
                "is_human_innovation": False,
                "extra": {"decision_outcome": "blunder"},
            },
            {
                "schema_version": "riftbound-endgame-bank/v1",
                "record_id": "eb_M90001_G01_t5_s42",
                "pack_sha256": "p0",
                "deck0": "budapest-10",
                "deck1": "shanghai-fiora",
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
                "wp_played": 0.52,
                "wp_best": 0.78,
                "wp_gap": 0.26,
                "abstained": False,
                "abstention_verdict": "CONFIDENT_BETTER",
                "difficulty_bucket": "hard",
                "game_id": "M90001_G01",
                "series_id": "M90001",
                "split": "holdout",
                "public_board_fingerprint": "fp_battle_blunder_001",
                "source": "human_arenabar",
                "pool_weight": 1.0,
                "is_human_innovation": False,
                "extra": {"decision_outcome": "blunder", "raw_phase_tag": "battle"},
            },
        ]
        good_rows = [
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
                "abstained": False,
                "abstention_verdict": "CONFIDENT_BETTER",
                "difficulty_bucket": "hard",
                "game_id": "M01980_G01",
                "series_id": "M01980",
                "split": "train",
                "public_board_fingerprint": "fp_chain_innov_001",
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
                "public_board_fingerprint": "fp_battle_innov_002",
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
        ]
        blunders_jsonl.write_text("\n".join(json.dumps(r) for r in blunder_rows) + "\n", encoding="utf-8")
        all_eval_jsonl.write_text("\n".join(json.dumps(r) for r in good_rows) + "\n", encoding="utf-8")

        for cid, disf_v in (
            ("hrest_M01980_G01_t6_s80", 9),
            ("hrest_M03718_G01_t3_s31", 5),
            ("hrest_M90001_G01_t5_s42", 5),
        ):
            save_obs_npz(human_pre / f"{cid}.npz", obs)
            _write_smoke_pair_npz(human_pre / f"{cid}_pair.npz", preferred_verb=1, disfavored_verb=disf_v)

        manifest = build_e5_1_response_suite(
            e5_src,
            [blunders_jsonl, all_eval_jsonl],
            suite_out,
            pre_materialized_human_dir=human_pre,
        )

        # 用两套纯 CPU 轻量模型对比：基线 vs 强化响应克制候选。
        cards = [f"card-{i}" for i in range(16)]
        cfg = replace(
            V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
            transition_dim=28,
        )
        table = load_aligned_card_features(cards, fallback_emb_dim=16)
        torch.manual_seed(7)
        base_model = V4Model(cfg, table).eval()
        cand_model = V4Model(cfg, table).eval()
        cand_model.load_state_dict(base_model.state_dict())
        with torch.no_grad():
            # 令候选模型重排头对 `transition_feat[:, 0]` 单调正向加权，体现真实重排增益。
            rr = cand_model.decoder.reranker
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
            rr.out.weight.fill_(0.5)

        ev_base = evaluate_e5_1_suite(base_model, suite_out, torch.device("cpu"), label="smoke_baseline")
        ev_cand = evaluate_e5_1_suite(cand_model, suite_out, torch.device("cpu"), label="smoke_candidate")
        md = render_e5_1_markdown(manifest, [ev_base, ev_cand])

        return {
            "mode": "cpu_smoke",
            "schema": manifest["schema"],
            "suite_counts": manifest["suite_counts"],
            "human_ingest_audit": manifest["human_ingest_audit"],
            "baseline_summary": ev_base["summary"],
            "candidate_summary": ev_cand["summary"],
            "markdown_preview": md,
        }


def _parse_weight_arg(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, path_str = spec.split("=", 1)
        return label.strip(), Path(path_str.strip())
    p = Path(spec)
    return p.stem, p


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 E5.1 扩展响应克制评测集构建与四维评测 CLI 参数"""
    cli = argparse.ArgumentParser(description="E5.1 扩展响应克制与链交互评测集构建器及四维独立评测器")
    cli.add_argument("--smoke", action="store_true", help="运行纯 CPU 离线端到端演练（无需 GPU）")
    cli.add_argument("--e5-dir", type=Path, default=DEFAULT_HOLDOUT_DIR, help="只读 E5 目录（推荐已补录 trans28 副本）")
    cli.add_argument(
        "--human-jsonl",
        type=Path,
        action="append",
        default=[],
        help=(
            "human_replay_miner 导出的 JSONL（可重复传入，如 mined_human_blunders.jsonl 与 "
            "mined_human_all_evaluated.jsonl）"
        ),
    )
    cli.add_argument("--out-dir", type=Path, help="E5.1 扩展评测集输出目录（必须不同于 --e5-dir）")
    cli.add_argument("--min-wp-gap", type=float, default=0.15, help="人类响应克制案例最小胜率差门槛")
    cli.add_argument(
        "--materialize-human",
        action="store_true",
        help="纯 CPU 调用原生桥接物化人类响应克制张量与 trans28",
    )
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="规则包 .tcgpak 路径（用于模型与 E5 对齐）")
    cli.add_argument(
        "--human-pack",
        type=Path,
        default=None,
        help="可选人类回放物化专用规则包 .tcgpak（如 riftbound_wave6.tcgpak；缺省复用 --pack）",
    )
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS, help="构筑目录路径")
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB, help="外置卡文向量路径")
    cli.add_argument("--max-slots", type=int, default=64, help="加载 ArenaBar 人类回放的最大槽位数")
    cli.add_argument(
        "--compat-load",
        action="store_true",
        help="允许跨卡包兼容加载模型权重（按 card_id 对齐，跳过严格 card_table_sha256 校验）",
    )
    cli.add_argument(
        "--weights",
        type=str,
        action="append",
        default=[],
        help="可选待评测权重（支持 `标签=路径` 或直接传路径，可多次传入做多模型对比）",
    )
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="推理设备（默认纯 CPU）")
    cli.add_argument("--out-json", type=Path, help="评测综合 JSON 输出路径")
    cli.add_argument("--out-md", type=Path, help="Obsidian Markdown 对比报告输出路径")
    return cli.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口：支持 `--smoke` 离线演练、E5.1 套件构建及多模型四维独立评测"""
    args = parse_args(argv)
    if args.smoke:
        report = run_smoke(out_dir=args.out_dir)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(report["markdown_preview"] + "\n", encoding="utf-8")
        print(report["markdown_preview"], flush=True)
        return 0

    if args.out_dir is None:
        raise SystemExit("构建 E5.1 扩展评测集必须显式指定 --out-dir（且不得与 --e5-dir 相同），或使用 --smoke")

    manifest = build_e5_1_response_suite(
        args.e5_dir,
        args.human_jsonl,
        args.out_dir,
        min_wp_gap=args.min_wp_gap,
        materialize_human=args.materialize_human,
        pack=args.human_pack or args.pack,
        decks=args.decks,
        max_slots=args.max_slots,
    )

    evaluations: list[dict[str, Any]] = []
    if args.weights:
        device = torch.device(args.device)
        ext = bridge(training=False)
        meta_pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True)
        card_ids = list(meta_pool.card_ids)
        table = load_aligned_card_features(
            card_ids,
            args.embeddings,
            struct_features=meta_pool.card_struct_features(),
            fallback_emb_dim=1024,
        )
        card_sha = compute_card_ids_sha256(card_ids)
        emb_sha = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()

        for raw_w in args.weights:
            label, wpath = _parse_weight_arg(raw_w)
            if args.compat_load:
                m_cfg = read_v4_config_from_safetensors(wpath)
                model = V4Model(m_cfg, table)
                model, _compat_stats = load_v4_inference_safetensors_compat(wpath, model, target_card_ids=card_ids)
                model.to(device).eval()
            else:
                model = build_v4_model_from_safetensors(
                    wpath,
                    table,
                    card_ids_sha256=card_sha,
                    embedding_sha256=emb_sha,
                    device=device,
                )
            syn_pool = None
            if model.config.num_syn_bits:
                sidecar = arena.resolve_synergy_sidecar(args.pack)
                syn_pool = ext.Feat4EnvPool(
                    str(args.pack),
                    str(args.decks),
                    1,
                    known_to_viewer=True,
                    enable_synergy=True,
                    synergy_sidecar=str(sidecar),
                )
            ev = evaluate_e5_1_suite(model, args.out_dir, device, label=label, synergy_pool=syn_pool)
            ev["weights"] = str(wpath)
            evaluations.append(ev)

    md = render_e5_1_markdown(manifest, evaluations)
    payload = {"manifest": manifest, "evaluations": evaluations}
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    print(md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
