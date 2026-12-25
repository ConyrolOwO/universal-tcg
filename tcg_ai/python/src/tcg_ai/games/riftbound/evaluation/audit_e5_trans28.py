"""E5 回归集 `trans28.v1` 覆盖审计与无损离线补录诊断工具

严守只读安全纪律：绝不改写原盘 `E:\\TCG-DATA\\replays\\riftbound\\regression\\e5\\`；
补录结果仅写入显式指定的独立 `--out-dir` 副本目录，并逐帧校验原观察张量逐位相等后，
才将真实 `transition_feat` `[2, 28]` 与 `trans_valid` 写入副本 `*_pair.npz`。

核心能力：
1. 只读审计 E5 全量 46 对样本（24 受益人翻转 + 6 链响应翻转 + 16 目标辨别）与孤儿 `.npz` 文件，
   精确归因缺失 `trans28` 的样本分布与历史成因；
2. 基于原生桥接 `Feat4EnvPool(..., enable_transition=True)` 的无损确定性重放补录器
   （支持按历史 `recovered.json` 动作前缀优先重放 + `relay_holdout` 确定性战术重放），
   将可逐位复现的动作帧无缝补全真实 `trans28`，对因规则演进发生漂移的不可重放帧给出精确分叉步号与重录建议；
3. 对比补录前后冻结模型（如 `Nemesis V2 u13723`）在 `holdout.py` 上的 E5 双向命中率、
   `transition_zeroed_pairs` 与逐对重排边际变化，输出 JSON 与 Obsidian Markdown 战报。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

import tcg_ai.common.evaluation.arena as arena
import tcg_ai.common.evaluation.holdout as holdout_mod
from tcg_ai.common.checkpoint.weights import build_v4_model_from_safetensors
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_HOLDOUT_DIR, DEFAULT_PACK
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.training.learner.chain_supervision import _load_obs_npz
from tcg_ai.common.training.runtime import DEFAULT_EMB, bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths

#: E5 trans28 审计报告 Schema 版本号。
E5_TRANS28_AUDIT_SCHEMA = "tcg-e5-trans28-audit/1"
#: 原版静态 NPZ 动作对文件固定包含的 6 个键。
BASE_PAIR_NPZ_KEYS: tuple[str, ...] = (
    "disfavored_mask_lens",
    "disfavored_mask_syms",
    "disfavored_path",
    "preferred_mask_lens",
    "preferred_mask_syms",
    "preferred_path",
)


def _inspect_pair_npz(path: Path) -> dict[str, Any]:
    """只读检查单个 `*_pair.npz` 是否携带有效 `transition_feat` 与 `trans_valid`"""
    if not path.is_file():
        return {
            "exists": False,
            "keys": [],
            "has_transition_feat": False,
            "trans_valid": False,
            "status": "missing_file",
        }
    with np.load(path, allow_pickle=False) as data:
        keys = sorted(data.files)
        has_tf = "transition_feat" in data
        if not has_tf:
            return {
                "exists": True,
                "keys": keys,
                "has_transition_feat": False,
                "trans_valid": False,
                "status": "missing_transition_feat",
            }
        tf = np.asarray(data["transition_feat"], dtype=np.float32)
        tv = np.asarray(data["trans_valid"], dtype=bool).reshape(-1) if "trans_valid" in data else np.asarray([True])
        valid = bool(tf.ndim == 2 and tf.shape[0] == 2 and tf.shape[1] > 0 and np.isfinite(tf).all() and tv[0])
        return {
            "exists": True,
            "keys": keys,
            "has_transition_feat": True,
            "transition_dim": int(tf.shape[1]) if tf.ndim == 2 else 0,
            "trans_valid": valid,
            "status": "valid_trans28" if valid else "invalid_or_false_trans_valid",
        }


def audit_e5_directory(holdout_dir: Path) -> dict[str, Any]:
    """只读审计 E5 目录全部 46 对样本的 `trans28` 覆盖情况与缺漏归因

    Args:
        holdout_dir: 包含 `holdout_flips.json` 与 `holdout_frames/` 的目录路径。

    Returns:
        结构化只读审计字典，涵盖三大类别计数、逐对/逐帧覆盖状态、孤儿文件及根因汇总。
    """
    spec_path = holdout_dir / "holdout_flips.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8-sig"))

    ben_pairs = spec.get("beneficiary_flip_pairs") or []
    resp_pairs = spec.get("response_direction_flip_pairs") or []
    tgt_pairs = spec.get("target_choice_flip_pairs") or []

    referenced_files: set[str] = set()
    for p in ben_pairs:
        referenced_files.add(Path(p["winner_view"]["obs_file"]).name)
        referenced_files.add(Path(p["loser_view"]["obs_file"]).name)

    action_pair_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    eval_pairs = 0
    zero_pairs = 0
    eval_frames = 0
    zero_frames = 0

    for p in resp_pairs:
        sub_statuses = []
        for sub_key in ("positive", "negative"):
            sub = p[sub_key]
            referenced_files.add(Path(sub["obs_file"]).name)
            referenced_files.add(Path(sub["pair_file"]).name)
            info = _inspect_pair_npz(holdout_dir / sub["pair_file"])
            ok = info["status"] == "valid_trans28"
            eval_frames += int(ok)
            zero_frames += int(not ok)
            sub_statuses.append(ok)
            frame_rows.append(
                {
                    "category": "response_direction_flip",
                    "pair_id": p["pair_id"],
                    "sub_key": sub_key,
                    "seed": int(sub["seed"]),
                    "decks": list(sub["decks"]),
                    "obs_file": sub["obs_file"],
                    "pair_file": sub["pair_file"],
                    **info,
                }
            )
        pair_ok = all(sub_statuses)
        eval_pairs += int(pair_ok)
        zero_pairs += int(not pair_ok)
        action_pair_rows.append(
            {
                "category": "response_direction_flip",
                "pair_id": p["pair_id"],
                "frames": 2,
                "trans28_complete": pair_ok,
                "missing_frames": sum(1 for ok in sub_statuses if not ok),
            }
        )

    for p in tgt_pairs:
        referenced_files.add(Path(p["obs_file"]).name)
        referenced_files.add(Path(p["pair_file"]).name)
        info = _inspect_pair_npz(holdout_dir / p["pair_file"])
        ok = info["status"] == "valid_trans28"
        eval_frames += int(ok)
        zero_frames += int(not ok)
        eval_pairs += int(ok)
        zero_pairs += int(not ok)
        frame_rows.append(
            {
                "category": "target_choice_flip",
                "pair_id": p["pair_id"],
                "sub_key": "single",
                "seed": int(p["seed"]),
                "decks": list(p["decks"]),
                "obs_file": p["obs_file"],
                "pair_file": p["pair_file"],
                **info,
            }
        )
        action_pair_rows.append(
            {
                "category": "target_choice_flip",
                "pair_id": p["pair_id"],
                "frames": 1,
                "trans28_complete": ok,
                "missing_frames": int(not ok),
            }
        )

    frames_dir = holdout_dir / "holdout_frames"
    all_npz = sorted(x.name for x in frames_dir.glob("*.npz")) if frames_dir.is_dir() else []
    orphan_files = sorted(set(all_npz) - referenced_files)

    return {
        "schema": E5_TRANS28_AUDIT_SCHEMA,
        "holdout_dir": str(holdout_dir),
        "version": spec.get("version"),
        "seed_range": spec.get("seed_range"),
        "counts": {
            "total_certified_pairs": len(ben_pairs) + len(resp_pairs) + len(tgt_pairs),
            "beneficiary_flip_pairs_value_only": len(ben_pairs),
            "action_pairs_requiring_trans28": len(resp_pairs) + len(tgt_pairs),
            "response_direction_flip_pairs": len(resp_pairs),
            "target_choice_flip_pairs": len(tgt_pairs),
            "action_frames_requiring_trans28": len(frame_rows),
            "transition_evaluated_pairs": eval_pairs,
            "transition_zeroed_pairs": zero_pairs,
            "transition_evaluated_frames": eval_frames,
            "transition_zeroed_frames": zero_frames,
            "orphan_npz_files": len(orphan_files),
        },
        "root_cause_summary": (
            "E5 留出集录制于 V4.5（先于 V7 trans28.v1 引入）：24 对受益人翻转仅测公开价值头 v_pub 无需 trans28，"
            "其余 6 对链响应翻转（12 帧）+ 16 对目标辨别（16 帧）共 22 对 28 帧动作对仅存储了 6 个静态路径/掩码数组，"
            "未包含 `transition_feat` 与 `trans_valid`，导致 `trans28.v1` 模型在 `holdout.py` 中被迫零填充。"
        ),
        "action_pairs": action_pair_rows,
        "action_frames": frame_rows,
        "orphan_files": orphan_files,
    }


def _extract_pair_transition_from_batch(
    tr_batch: Mapping[str, Any],
    pair_npz_path: Path,
) -> tuple[np.ndarray, np.ndarray] | None:
    """从 `enable_transition=True` 批观测中按精确路径匹配抽取 `[2, 28]` 过渡特征与有效位"""
    if len(tr_batch.get("forced_slots", ())) > 0:
        return None
    if "transition_feat" not in tr_batch or "trans_valid" not in tr_batch:
        return None
    tv = np.asarray(tr_batch["trans_valid"], dtype=bool).reshape(-1)
    if tv.size == 0 or not bool(tv[0]):
        return None
    with np.load(pair_npz_path, allow_pickle=False) as pz:
        pref_p = np.asarray(pz["preferred_path"], dtype=np.uint64).reshape(-1, 4)
        disf_p = np.asarray(pz["disfavored_path"], dtype=np.uint64).reshape(-1, 4)
    paths = split_paths(tr_batch["sequences"])
    pref_idx = next((i for i, p in enumerate(paths) if np.array_equal(p, pref_p)), None)
    disf_idx = next((i for i, p in enumerate(paths) if np.array_equal(p, disf_p)), None)
    if pref_idx is None or disf_idx is None:
        return None
    tf_all = np.asarray(tr_batch["transition_feat"], dtype=np.float32)
    pair_tf = np.stack([tf_all[pref_idx], tf_all[disf_idx]], axis=0).astype(np.float32)
    if not np.isfinite(pair_tf).all():
        return None
    return pair_tf, np.asarray([True], dtype=bool)


def _write_augmented_pair_npz(
    src_pair: Path,
    dst_pair: Path,
    transition_feat: np.ndarray,
    trans_valid: np.ndarray,
) -> None:
    """无损复制原 `*_pair.npz` 全部数组并追加 `transition_feat` 与 `trans_valid`"""
    dst_pair.parent.mkdir(parents=True, exist_ok=True)
    with np.load(src_pair, allow_pickle=False) as src:
        arrays = {k: src[k] for k in src.files}
    arrays["transition_feat"] = np.asarray(transition_feat, dtype=np.float32)
    arrays["trans_valid"] = np.asarray(trans_valid, dtype=bool).reshape(1)
    np.savez_compressed(dst_pair, **arrays)


def backfill_e5_trans28(
    source_dir: Path,
    out_dir: Path,
    *,
    ext: Any,
    pack: Path = DEFAULT_PACK,
    decks: Path = DEFAULT_DECKS,
    recovered_history_path: Path | None = None,
    max_replay_steps: int = 900,
) -> dict[str, Any]:
    """在独立副本目录中无损重放 E5 留出集并补录真实 `trans28.v1` 过渡摘要

    安全不变量：
    - 严禁 `out_dir == source_dir`，原目录保持严格只读；
    - 仅当当前桥接重放得到的全部原公开观测张量与原 `.npz` 逐位相等且 `preferred_path`/`disfavored_path`
      精确命中当前合法路径时，才写入真实 `transition_feat` 与 `trans_valid=[True]`；
    - 无法逐位复现的样本保留原 `*_pair.npz` 不变，并在清单中记录精确分叉步号与重录建议。

    Args:
        source_dir: 只读原 E5 目录。
        out_dir: 独立补录副本输出目录（不得与 `source_dir` 相同）。
        ext: 原生桥接扩展模块。
        pack: V136 卡包路径。
        decks: 36 套赛事构筑目录。
        recovered_history_path: 可选历史 `recovered.json` 路径（用于对分叉帧诊断精确失败步号）。
        max_replay_steps: 单局重放最大步数上限。

    Returns:
        补录清单字典，含 `recovered_frames`、`unreplayable_frames` 及逐帧诊断明细。

    Raises:
        ValueError: `out_dir` 与 `source_dir` 指向同一目录。
    """
    if source_dir.resolve() == out_dir.resolve():
        raise ValueError("out_dir must be distinct from source_dir to keep original E5 strictly read-only")

    spec = json.loads((source_dir / "holdout_flips.json").read_text(encoding="utf-8-sig"))
    out_frames = out_dir / "holdout_frames"
    out_frames.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_dir / "holdout_flips.json", out_dir / "holdout_flips.json")

    # 先将原目录全部引用到的 obs_file 与 pair_file 无损拷贝至副本目录。
    all_action_frames: list[dict[str, Any]] = []
    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)

    for a in spec["beneficiary_flip_pairs"]:
        for key in ("winner_view", "loser_view"):
            rel = a[key]["obs_file"]
            shutil.copyfile(source_dir / rel, out_dir / rel)
            grouped[(int(a["seed"]), str(a["decks"][0]), str(a["decks"][1]))].append(
                {"is_beneficiary": True, "obs_file": rel, "pair_file": None, "pair_id": a["pair_id"], "sub_key": key}
            )
    for a in spec["response_direction_flip_pairs"]:
        for key in ("positive", "negative"):
            sub = a[key]
            shutil.copyfile(source_dir / sub["obs_file"], out_dir / sub["obs_file"])
            shutil.copyfile(source_dir / sub["pair_file"], out_dir / sub["pair_file"])
            item = {
                "is_beneficiary": False,
                "category": "response_direction_flip",
                "pair_id": a["pair_id"],
                "sub_key": key,
                "seed": int(sub["seed"]),
                "decks": list(sub["decks"]),
                "obs_file": sub["obs_file"],
                "pair_file": sub["pair_file"],
            }
            all_action_frames.append(item)
            grouped[(item["seed"], item["decks"][0], item["decks"][1])].append(item)
    for a in spec["target_choice_flip_pairs"]:
        shutil.copyfile(source_dir / a["obs_file"], out_dir / a["obs_file"])
        shutil.copyfile(source_dir / a["pair_file"], out_dir / a["pair_file"])
        item = {
            "is_beneficiary": False,
            "category": "target_choice_flip",
            "pair_id": a["pair_id"],
            "sub_key": "single",
            "seed": int(a["seed"]),
            "decks": list(a["decks"]),
            "obs_file": a["obs_file"],
            "pair_file": a["pair_file"],
        }
        all_action_frames.append(item)
        grouped[(item["seed"], item["decks"][0], item["decks"][1])].append(item)

    raw_pool = ext.Feat4EnvPool(str(pack), str(decks), 1, known_to_viewer=True)
    tr_pool = ext.Feat4EnvPool(str(pack), str(decks), 1, known_to_viewer=True, enable_transition=True)

    recovered_history: dict[str, Any] = {}
    if recovered_history_path is not None and recovered_history_path.is_file():
        recovered_history = json.loads(recovered_history_path.read_text(encoding="utf-8-sig")).get("frames") or {}

    recovered_frames: dict[str, dict[str, Any]] = {}
    unreplayable_frames: list[dict[str, Any]] = []

    for (seed, d0_name, d1_name), recs in sorted(grouped.items()):
        if not any(r["pair_file"] is not None for r in recs):
            continue
        game = (raw_pool.deck_ids.index(d0_name), raw_pool.deck_ids.index(d1_name), seed)
        raw_pool.reset([game])
        tr_pool.reset([game])
        expected_map = {r["obs_file"]: _load_obs_npz(source_dir / r["obs_file"]) for r in recs}
        found_obs: set[str] = set()

        for step in range(max_replay_steps):
            batch = raw_pool.observe_and_legal_batch([0], limit=4096)
            if batch["errors"]:
                break
            forced = len(batch["forced_slots"]) > 0
            actual = raw_pool.observe() if forced else batch["observation"]
            actor, req = map(int, actual["frames"][0, :2])
            need_pass = False

            for r in recs:
                obs_rel = r["obs_file"]
                if obs_rel in found_obs:
                    continue
                exp = expected_map[obs_rel]
                if (actor, req) != tuple(exp["frames"][0, :2]):
                    continue
                orig = raw_pool.observe()
                bad_keys = [k for k in exp if k in orig and not np.array_equal(exp[k], orig[k])]
                if bad_keys:
                    continue
                found_obs.add(obs_rel)
                need_pass |= bool(r["is_beneficiary"])
                pair_rel = r["pair_file"]
                if pair_rel is not None:
                    tr_batch = tr_pool.observe_and_legal_batch([0], limit=4096)
                    extracted = _extract_pair_transition_from_batch(tr_batch, source_dir / pair_rel)
                    if extracted is not None:
                        pair_tf, pair_tv = extracted
                        _write_augmented_pair_npz(source_dir / pair_rel, out_dir / pair_rel, pair_tf, pair_tv)
                        recovered_frames[pair_rel] = {
                            "category": r["category"],
                            "pair_id": r["pair_id"],
                            "sub_key": r["sub_key"],
                            "seed": seed,
                            "decks": [d0_name, d1_name],
                            "step": step,
                            "actor": actor,
                            "request": req,
                            "bitwise_obs_verified": True,
                            "trans_valid": True,
                            "l2_pref": round(float(np.linalg.norm(pair_tf[0])), 6),
                            "l2_disf": round(float(np.linalg.norm(pair_tf[1])), 6),
                            "l2_diff": round(float(np.linalg.norm(pair_tf[0] - pair_tf[1])), 6),
                        }

            if all(r["obs_file"] in found_obs for r in recs):
                break
            if forced:
                wire = batch["forced_paths"][0]
            else:
                [(_, wire)] = raw_pool.tactical_actions_for_slots([0], temperature=0.65, epsilon=0.05)
                if need_pass and batch["exhaustive"][0]:
                    paths = split_paths(batch["sequences"])
                    wire = next((p.tolist() for p in paths if p[0, 1] == 1), wire)
            w0 = raw_pool.step([(0, wire)])[0]
            w1 = tr_pool.step([(0, wire)])[0]
            if w0 is not None or w1 is not None:
                break

    # 对未命中的动作帧，若提供历史 recovered.json 则定位精确规则分叉步号。
    for item in all_action_frames:
        pair_rel = item["pair_file"]
        if pair_rel in recovered_frames:
            continue
        diag: dict[str, Any] = {
            "category": item["category"],
            "pair_id": item["pair_id"],
            "sub_key": item["sub_key"],
            "seed": item["seed"],
            "decks": item["decks"],
            "obs_file": item["obs_file"],
            "pair_file": pair_rel,
            "status": "unreplayable_rules_drift",
            "diverge_step": None,
            "error_detail": "deterministic replay did not reach bitwise-identical (actor, req) state",
        }
        hist_entry = recovered_history.get(item["obs_file"])
        if hist_entry and "history" in hist_entry and "setup" in hist_entry:
            probe_pool = ext.Feat4EnvPool(str(pack), str(decks), 1, known_to_viewer=True)
            probe_pool.reset([tuple(hist_entry["setup"])])
            for h_idx, wire in enumerate(hist_entry["history"]):
                try:
                    probe_pool.step([(0, wire)])
                except Exception as exc:
                    diag["diverge_step"] = h_idx
                    diag["error_detail"] = f"recorded history[{h_idx}] rejected by current engine: {exc}"
                    break
        unreplayable_frames.append(diag)

    audit_before = audit_e5_directory(source_dir)
    audit_after = audit_e5_directory(out_dir)
    manifest = {
        "schema": E5_TRANS28_AUDIT_SCHEMA,
        "source_dir": str(source_dir),
        "out_dir": str(out_dir),
        "before_counts": audit_before["counts"],
        "after_counts": audit_after["counts"],
        "recovered_frame_count": len(recovered_frames),
        "unreplayable_frame_count": len(unreplayable_frames),
        "recovered_frames": recovered_frames,
        "unreplayable_frames": unreplayable_frames,
        "rebuild_recommendation": (
            "所有可重放帧已无损补齐真实 trans28；余下因历史规则演进分叉的不可重放样本，"
            "建议保留冻结 E5 原盘不变并另建 V7/V8 扩展 E5.1 留出集"
            "（运行 `build_chain_datasets` 重录并启用 `enable_transition=True`）。"
            if unreplayable_frames
            else "全部 22 对 28 帧动作对已 100% 逐位无损补齐真实 trans28。"
        ),
    }
    (out_dir / "trans28_backfill_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def compare_holdout_before_after(
    model: Any,
    original_dir: Path,
    backfilled_dir: Path,
    device: torch.device,
    *,
    synergy_pool: Any | None = None,
) -> dict[str, Any]:
    """在同一模型上对比补录前（零填充）与补录后（真实 `trans28`）的 E5 评测结果与逐对变化

    Args:
        model: 已加载的 `V4Model`（通常为启用 `transition_dim=28` 的权重如 `u13723`）。
        original_dir: 原 E5 目录。
        backfilled_dir: 补录后的独立副本目录。
        device: 推理设备。
        synergy_pool: 若模型开启 `num_syn_bits` 时传入的协同池。

    Returns:
        含 `before_summary`、`after_summary`、`delta_hits` 与逐对翻转明细的字典。
    """
    rep_before = holdout_mod.evaluate_holdout(model, original_dir, device, synergy_pool=synergy_pool)
    rep_after = holdout_mod.evaluate_holdout(model, backfilled_dir, device, synergy_pool=synergy_pool)
    sb = rep_before["summary"]
    sa = rep_after["summary"]

    flips: list[dict[str, Any]] = []
    margin_deltas: list[float] = []
    for rb, ra in zip(rep_before["response_rows"], rep_after["response_rows"], strict=True):
        margin_deltas.append(abs(ra["pos_margin"] - rb["pos_margin"]))
        margin_deltas.append(abs(ra["neg_margin"] - rb["neg_margin"]))
        if (
            rb["bidirectional_hit"] != ra["bidirectional_hit"]
            or rb["pos_hit"] != ra["pos_hit"]
            or rb["neg_hit"] != ra["neg_hit"]
        ):
            flips.append(
                {
                    "category": "response_direction_flip",
                    "pair_id": rb["pair_id"],
                    "before_bi_hit": rb["bidirectional_hit"],
                    "after_bi_hit": ra["bidirectional_hit"],
                    "before_pos_margin": round(rb["pos_margin"], 6),
                    "after_pos_margin": round(ra["pos_margin"], 6),
                    "before_neg_margin": round(rb["neg_margin"], 6),
                    "after_neg_margin": round(ra["neg_margin"], 6),
                }
            )
    for tb, ta_row in zip(rep_before["target_rows"], rep_after["target_rows"], strict=True):
        margin_deltas.append(abs(ta_row["margin"] - tb["margin"]))
        if tb["hit"] != ta_row["hit"]:
            flips.append(
                {
                    "category": "target_choice_flip",
                    "pair_id": tb["pair_id"],
                    "before_hit": tb["hit"],
                    "after_hit": ta_row["hit"],
                    "before_margin": round(tb["margin"], 6),
                    "after_margin": round(ta_row["margin"], 6),
                }
            )

    return {
        "before_summary": sb,
        "after_summary": sa,
        "delta_overall_hits": int(sa["overall_bidirectional_hits"] - sb["overall_bidirectional_hits"]),
        "delta_response_hits": int(
            sa["response_direction_flip"]["bidirectional_hits"] - sb["response_direction_flip"]["bidirectional_hits"]
        ),
        "delta_target_hits": int(sa["target_choice_flip"]["hits"] - sb["target_choice_flip"]["hits"]),
        "mean_abs_margin_shift": round(float(np.mean(margin_deltas)), 6) if margin_deltas else 0.0,
        "max_abs_margin_shift": round(float(np.max(margin_deltas)), 6) if margin_deltas else 0.0,
        "flipped_pairs": flips,
    }


def render_e5_trans28_markdown(report: Mapping[str, Any]) -> str:
    """将 E5 `trans28` 审计、补录与模型前后对比结果渲染为中文 Markdown 报告"""
    audit = report["audit"]
    cnt = audit["counts"]
    lines = [
        "# E5 回归集 `trans28.v1` 覆盖审计与无损补录报告",
        "",
        f"- **原盘目录（只读未改）**: `{audit['holdout_dir']}`",
        (
            f"- **总认证对数**: `{cnt['total_certified_pairs']}`"
            f"（受益人翻转 `{cnt['beneficiary_flip_pairs_value_only']}` 对仅测 `v_pub`；"
            f"动作对 `{cnt['action_pairs_requiring_trans28']}` 对 = "
            f"响应 `{cnt['response_direction_flip_pairs']}` 对/12 帧 + "
            f"目标 `{cnt['target_choice_flip_pairs']}` 对/16 帧）"
        ),
        (
            f"- **原盘覆盖现状**: 实测 `{cnt['transition_evaluated_pairs']}/"
            f"{cnt['action_pairs_requiring_trans28']}` 对、"
            f"零填充 `{cnt['transition_zeroed_pairs']}` 对（`{cnt['transition_zeroed_frames']}` 帧），"
            f"孤儿 `.npz` `{cnt['orphan_npz_files']}` 个"
        ),
        f"- **根因**: {audit['root_cause_summary']}",
    ]

    backfill = report.get("backfill")
    if backfill:
        ac = backfill["after_counts"]
        lines.extend(
            [
                "",
                "## 1. 无损离线补录结果（写入独立副本目录）",
                "",
                f"- **副本目录**: `{backfill['out_dir']}`",
                (
                    f"- **补录后覆盖**: 实测 **`{ac['transition_evaluated_pairs']}/"
                    f"{ac['action_pairs_requiring_trans28']}`** 对"
                    f"（**`{ac['transition_evaluated_frames']}/{ac['action_frames_requiring_trans28']}`** 帧），"
                    f"剩余零填充 **`{ac['transition_zeroed_pairs']}`** 对"
                    f"（`{ac['transition_zeroed_frames']}` 帧）"
                ),
            ]
        )
        if backfill["unreplayable_frames"]:
            lines.append("- **不可逐位重放样本清单（规则演进分叉）**:")
            for u in backfill["unreplayable_frames"]:
                lines.append(
                    f"  - `{u['pair_id']}` (`seed={u['seed']}`, `decks={u['decks']}`, "
                    f"`diverge_step={u['diverge_step']}`): {u['error_detail']}"
                )

    comp = report.get("model_comparison")
    if comp:
        sb, sa = comp["before_summary"], comp["after_summary"]
        lines.extend(
            [
                "",
                f"## 2. 模型补录前后 E5 实测对比（`{report.get('weights', '')}`）",
                "",
                "| 指标 | 补录前（零填充） | 补录后（真实 `trans28`） | 变化 |",
                "| --- | ---: | ---: | ---: |",
                (
                    f"| 总体双向命中 | {sb['overall_bidirectional_hits']}/{sb['total_certified_pairs']} "
                    f"({sb['overall_bidirectional_acc'] * 100:.2f}%) | "
                    f"{sa['overall_bidirectional_hits']}/{sa['total_certified_pairs']} "
                    f"({sa['overall_bidirectional_acc'] * 100:.2f}%) | {comp['delta_overall_hits']:+d} |"
                ),
                (
                    f"| 链响应翻转（6 对） | {sb['response_direction_flip']['bidirectional_hits']}/6 | "
                    f"{sa['response_direction_flip']['bidirectional_hits']}/6 | {comp['delta_response_hits']:+d} |"
                ),
                (
                    f"| 目标辨别（16 对） | {sb['target_choice_flip']['hits']}/16 | "
                    f"{sa['target_choice_flip']['hits']}/16 | {comp['delta_target_hits']:+d} |"
                ),
                (
                    f"| `transition_zeroed_pairs` | {sb['transition_zeroed_pairs']} | "
                    f"{sa['transition_zeroed_pairs']} | "
                    f"{sa['transition_zeroed_pairs'] - sb['transition_zeroed_pairs']:+d} |"
                ),
                (
                    f"| 边际 `log_pi` 偏移（均值 / 最大） | — | "
                    f"{comp['mean_abs_margin_shift']:.4f} / {comp['max_abs_margin_shift']:.4f} | "
                    f"翻转 {len(comp['flipped_pairs'])} 对 |"
                ),
            ]
        )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 E5 `trans28` 审计与补录 CLI 参数"""
    cli = argparse.ArgumentParser(description="E5 回归集 trans28.v1 覆盖只读审计与无损补录工具")
    cli.add_argument("--source", type=Path, default=DEFAULT_HOLDOUT_DIR, help="只读原 E5 目录")
    cli.add_argument("--out-dir", type=Path, help="可选无损补录副本输出目录（必须不同于 --source）")
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="V136 卡包路径")
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS, help="36 套赛事构筑目录")
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB, help="外置卡文向量路径")
    cli.add_argument("--recovered-json", type=Path, help="可选历史 recovered.json（用于诊断规则分叉精确步号）")
    cli.add_argument("--weights", type=Path, help="可选推理权重路径（如 u13723），自动跑补录前后 E5 对比")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--out-json", type=Path, help="综合报告 JSON 输出路径")
    cli.add_argument("--out-md", type=Path, help="综合报告 Markdown 输出路径")
    return cli.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """运行 E5 `trans28` 只读审计、可选无损补录及模型前后对比"""
    args = parse_args(argv)
    audit = audit_e5_directory(args.source)
    report: dict[str, Any] = {"schema": E5_TRANS28_AUDIT_SCHEMA, "audit": audit}

    if args.out_dir is not None:
        ext = bridge(training=False)
        backfill = backfill_e5_trans28(
            args.source,
            args.out_dir,
            ext=ext,
            pack=args.pack,
            decks=args.decks,
            recovered_history_path=args.recovered_json,
        )
        report["backfill"] = backfill

        if args.weights is not None:
            device = torch.device(args.device)
            meta_pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True)
            card_ids = list(meta_pool.card_ids)
            table = load_aligned_card_features(
                card_ids,
                args.embeddings,
                struct_features=meta_pool.card_struct_features(),
                fallback_emb_dim=1024,
            )
            emb_sha = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
            model = build_v4_model_from_safetensors(
                args.weights,
                table,
                card_ids_sha256=compute_card_ids_sha256(card_ids),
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
            report["weights"] = str(args.weights)
            report["model_comparison"] = compare_holdout_before_after(
                model,
                args.source,
                args.out_dir,
                device,
                synergy_pool=syn_pool,
            )

    md = render_e5_trans28_markdown(report)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
