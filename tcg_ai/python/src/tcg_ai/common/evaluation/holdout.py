"""在冻结的 V4.5 ≥40 对双向翻转留出评测集上评测任意 V4 推理检查点。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tcg_ai.common.assets import optional_default
from tcg_ai.common.checkpoint.weights import build_v4_model_from_safetensors
from tcg_ai.common.evaluation.arena import resolve_synergy_sidecar
from tcg_ai.common.feat4 import V4Model, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.training.learner.chain_supervision import _load_obs_npz
from tcg_ai.common.training.runtime import DATA_ROOT, DEFAULT_EMB, DEFAULT_PACK, ROOT, bridge

DEFAULT_DECKS = ROOT / "tcg_database/games/riftbound/decks/tournament"
DEFAULT_HOLDOUT_DIR = optional_default("e5_holdout").parent
DEFAULT_WEIGHTS = DATA_ROOT / "runs/riftbound/stage2_rnad/snapshots/rnad_u008000.inference.safetensors"


def _wilson95(hits: int, total: int) -> list[float] | None:
    """计算二项成功率的 Wilson 95% 置信区间"""
    if total <= 0:
        return None
    z = 1.959964
    p = hits / total
    den = 1.0 + z * z / total
    mid = (p + z * z / (2.0 * total)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / den
    return [max(0.0, mid - rad), min(1.0, mid + rad)]


def _load_model(ext: Any, pack: Path, decks: Path, emb: Path, weights: Path, device: torch.device) -> V4Model:
    """按推理权重元数据自动识别档位并严格加载冻结公开模型"""
    pool = ext.Feat4EnvPool(str(pack), str(decks), 1, known_to_viewer=True)
    table = load_aligned_card_features(
        pool.card_ids,
        emb,
        struct_features=pool.card_struct_features(),
        fallback_emb_dim=1024,
    )
    emb_sha = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    return build_v4_model_from_safetensors(
        weights,
        table,
        card_ids_sha256=compute_card_ids_sha256(pool.card_ids),
        embedding_sha256=emb_sha,
        device=device,
    )


@torch.inference_mode()
def _score_v_pub(
    model: V4Model,
    obs: dict[str, Any],
    device: torch.device,
    *,
    synergy_pool: Any | None = None,
) -> float:
    """计算单帧 FP32 公开胜率预测"""
    if model.config.num_syn_bits:
        if synergy_pool is None:
            raise ValueError("feat4.1 holdout evaluation requires synergy_pool")
        obs = dict(obs)
        synergy_pool.enrich_obs_synergy(obs)
    batch = adapt_batch(obs, device=device, config=model.config)
    return float(model.encode(batch).v_pub_logit.float().sigmoid().item())


TransitionProvider = Callable[
    [dict[str, Any], dict[str, Any], Path],
    tuple[np.ndarray, np.ndarray] | None,
]


def _resolve_transition_inputs(
    model: V4Model,
    obs: dict[str, Any],
    pair_data: Any,
    pair_npz: Path,
    pair_spec: dict[str, Any] | None,
    transition_provider: TransitionProvider | None,
) -> tuple[dict[str, Any], bool]:
    """解析 `trans28.v1` 模型的公开过渡摘要，缺失时显式标记为零填充而非静默掩盖"""
    dim = int(model.config.transition_dim)
    if dim <= 0:
        return {}, False

    t_feat: np.ndarray | None = None
    t_valid: np.ndarray | None = None
    if "transition_feat" in pair_data:
        t_feat = np.asarray(pair_data["transition_feat"], dtype=np.float32)
        if "trans_valid" in pair_data:
            t_valid = np.asarray(pair_data["trans_valid"], dtype=bool).reshape(-1)
        else:
            t_valid = np.asarray([True], dtype=bool)
    elif transition_provider is not None:
        provided = transition_provider(obs, pair_spec or {}, pair_npz)
        if provided is not None:
            raw_feat, raw_valid = provided
            t_feat = np.asarray(raw_feat, dtype=np.float32)
            t_valid = np.asarray(raw_valid, dtype=bool).reshape(-1)

    if t_feat is not None and t_valid is not None:
        if t_feat.shape != (2, dim) or not np.isfinite(t_feat).all():
            raise ValueError(f"invalid transition_feat shape or values in {pair_npz}: expected (2, {dim})")
        if t_valid.shape != (1,):
            raise ValueError(f"invalid trans_valid shape in {pair_npz}: expected (1,), got {t_valid.shape}")
        return {"transition_feat": t_feat, "trans_valid": t_valid}, bool(t_valid[0])

    return (
        {
            "transition_feat": np.zeros((2, dim), dtype=np.float32),
            "trans_valid": np.asarray([False], dtype=bool),
        },
        False,
    )


@torch.inference_mode()
def _score_pair_paths(
    model: V4Model,
    obs: dict[str, Any],
    pair_npz: Path,
    device: torch.device,
    *,
    synergy_pool: Any | None = None,
    transition_provider: TransitionProvider | None = None,
    pair_spec: dict[str, Any] | None = None,
    return_transition_status: bool = False,
) -> tuple[float, float, float] | tuple[float, float, float, bool]:
    """在单帧上计算 `(log_pi_preferred, log_pi_disfavored, v_pub)` 并按需回报过渡摘要实测状态"""
    with np.load(pair_npz, allow_pickle=False) as pair:
        pref_p = np.asarray(pair["preferred_path"], dtype=np.uint64).reshape(-1, 4)
        pref_ms = np.asarray(pair["preferred_mask_syms"], dtype=np.uint64).reshape(-1, 4)
        pref_ml = np.asarray(pair["preferred_mask_lens"], dtype=np.int64)
        disf_p = np.asarray(pair["disfavored_path"], dtype=np.uint64).reshape(-1, 4)
        disf_ms = np.asarray(pair["disfavored_mask_syms"], dtype=np.uint64).reshape(-1, 4)
        disf_ml = np.asarray(pair["disfavored_mask_lens"], dtype=np.int64)
        score_kwargs, used_real_transition = _resolve_transition_inputs(
            model,
            obs,
            pair,
            pair_npz,
            pair_spec,
            transition_provider,
        )

    seqs = {
        "offsets": np.asarray([0, len(pref_p), len(pref_p) + len(disf_p)], dtype=np.uint64),
        "symbols": np.concatenate([pref_p, disf_p], axis=0),
    }
    mask_lens = np.concatenate([pref_ml, disf_ml], axis=0)
    masks = {
        "offsets": np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(mask_lens, dtype=np.uint64)]),
        "symbols": np.concatenate([pref_ms, disf_ms], axis=0),
    }
    frame_offsets = np.asarray([0, 2], dtype=np.int64)
    if model.config.num_syn_bits:
        if synergy_pool is None:
            raise ValueError("feat4.1 holdout evaluation requires synergy_pool")
        obs = dict(obs)
        synergy_pool.enrich_obs_synergy(obs, sequences=seqs, frame_offsets=frame_offsets.tolist())
    world = model.encode(adapt_batch(obs, device=device, config=model.config))
    lp = model.decoder.score_log_probs(world, seqs, frame_offsets, masks, **score_kwargs).float().cpu().tolist()
    v_pub = float(world.v_pub_logit.float().sigmoid().item())
    if return_transition_status:
        return float(lp[0]), float(lp[1]), v_pub, used_real_transition
    return float(lp[0]), float(lp[1]), v_pub


def evaluate_holdout(
    model: V4Model,
    holdout_dir: Path,
    device: torch.device,
    *,
    synergy_pool: Any | None = None,
    transition_provider: TransitionProvider | None = None,
) -> dict[str, Any]:
    """在锁定留出集的全部三大双向翻转类别上计算逐对指标与汇总统计

    Args:
        model: 待评测的公开 `V4Model`。
        holdout_dir: 存放 `holdout_flips.json` 与 `.npz` 样本帧的目录。
        device: 执行前向推理的设备。
        synergy_pool: 当模型启用 `num_syn_bits > 0` 时用于离线补齐协同通道的 `Feat4EnvPool`。
        transition_provider: 可选的外部过渡摘要回调 `(obs, pair_spec, pair_npz) -> (transition_feat, trans_valid)`；
            当 `.npz` 样本文件未自带 `transition_feat` 时调用，仍缺失则显式记入 `transition_zeroed_pairs`。

    Returns:
        包含 `summary`（含 `transition_evaluated_pairs` 与 `transition_zeroed_pairs` 显式计数）
        及三类逐对明细行的评测字典。
    """
    spec = json.loads((holdout_dir / "holdout_flips.json").read_text(encoding="utf-8"))
    transition_required = bool(model.config.transition_dim > 0)
    trans_eval_pairs = 0
    trans_zero_pairs = 0
    trans_eval_frames = 0
    trans_zero_frames = 0

    # 1) 类别 A：同链项正反席位受益人翻转。
    ben_rows = []
    provably_lost_vals = []
    for pair in spec["beneficiary_flip_pairs"]:
        w_obs = _load_obs_npz(holdout_dir / pair["winner_view"]["obs_file"])
        l_obs = _load_obs_npz(holdout_dir / pair["loser_view"]["obs_file"])
        v_win = _score_v_pub(model, w_obs, device, synergy_pool=synergy_pool)
        v_lose = _score_v_pub(model, l_obs, device, synergy_pool=synergy_pool)
        order_hit = v_win > v_lose
        sign_flip_hit = v_win > 0.5 > v_lose
        if pair["loser_view"].get("provably_lost_public", False):
            provably_lost_vals.append(v_lose)
        ben_rows.append(
            {
                "pair_id": pair["pair_id"],
                "seed": pair["seed"],
                "top_card": pair["top_card"],
                "v_win": v_win,
                "v_lose": v_lose,
                "margin": v_win - v_lose,
                "order_hit": order_hit,
                "bidirectional_sign_hit": sign_flip_hit,
                "provably_lost_public": bool(pair["loser_view"].get("provably_lost_public", False)),
            }
        )

    # 2) 类别 B：认证正/负链响应双向翻转对。
    resp_rows = []
    pos_hits = 0
    neg_hits = 0
    own_pos_hits, own_pos_n = 0, 0
    own_neg_hits, own_neg_n = 0, 0
    for pair in spec["response_direction_flip_pairs"]:
        pos = pair["positive"]
        neg = pair["negative"]
        p_obs = _load_obs_npz(holdout_dir / pos["obs_file"])
        n_obs = _load_obs_npz(holdout_dir / neg["obs_file"])
        lp_pos_pref, lp_pos_disf, _, pos_trans_ok = _score_pair_paths(
            model,
            p_obs,
            holdout_dir / pos["pair_file"],
            device,
            synergy_pool=synergy_pool,
            transition_provider=transition_provider,
            pair_spec=pos,
            return_transition_status=True,
        )
        lp_neg_pref, lp_neg_disf, _, neg_trans_ok = _score_pair_paths(
            model,
            n_obs,
            holdout_dir / neg["pair_file"],
            device,
            synergy_pool=synergy_pool,
            transition_provider=transition_provider,
            pair_spec=neg,
            return_transition_status=True,
        )
        pair_trans_ok = bool(pos_trans_ok and neg_trans_ok)
        if transition_required:
            trans_eval_frames += int(pos_trans_ok) + int(neg_trans_ok)
            trans_zero_frames += int(not pos_trans_ok) + int(not neg_trans_ok)
            if pair_trans_ok:
                trans_eval_pairs += 1
            else:
                trans_zero_pairs += 1
        p_ok = lp_pos_pref > lp_pos_disf
        n_ok = lp_neg_pref > lp_neg_disf
        pos_hits += int(p_ok)
        neg_hits += int(n_ok)
        if pos.get("top_own"):
            own_pos_n += 1
            own_pos_hits += int(p_ok)
        if neg.get("top_own"):
            own_neg_n += 1
            own_neg_hits += int(n_ok)
        resp_rows.append(
            {
                "pair_id": pair["pair_id"],
                "pos_seed": pos["seed"],
                "neg_seed": neg["seed"],
                "pos_react": pos["react_name"],
                "neg_react": neg["react_name"],
                "pos_margin": lp_pos_pref - lp_pos_disf,
                "neg_margin": lp_neg_pref - lp_neg_disf,
                "pos_hit": p_ok,
                "neg_hit": n_ok,
                "bidirectional_hit": bool(p_ok and n_ok),
                "transition_evaluated": pair_trans_ok if transition_required else None,
            }
        )

    # 3) 类别 C：同家族兄弟目标辨别对。
    tgt_rows = []
    for pair in spec["target_choice_flip_pairs"]:
        obs = _load_obs_npz(holdout_dir / pair["obs_file"])
        lp_pref, lp_disf, _, tgt_trans_ok = _score_pair_paths(
            model,
            obs,
            holdout_dir / pair["pair_file"],
            device,
            synergy_pool=synergy_pool,
            transition_provider=transition_provider,
            pair_spec=pair,
            return_transition_status=True,
        )
        if transition_required:
            trans_eval_frames += int(tgt_trans_ok)
            trans_zero_frames += int(not tgt_trans_ok)
            if tgt_trans_ok:
                trans_eval_pairs += 1
            else:
                trans_zero_pairs += 1
        hit = lp_pref > lp_disf
        tgt_rows.append(
            {
                "pair_id": pair["pair_id"],
                "seed": pair["seed"],
                "contrast_tag": pair["contrast_tag"],
                "preferred": pair["preferred_name"],
                "disfavored": pair["disfavored_name"],
                "margin": lp_pref - lp_disf,
                "hit": bool(hit),
                "transition_evaluated": bool(tgt_trans_ok) if transition_required else None,
            }
        )

    n_ben = len(ben_rows)
    ben_order_hits = sum(r["order_hit"] for r in ben_rows)
    ben_sign_hits = sum(r["bidirectional_sign_hit"] for r in ben_rows)

    n_resp = len(resp_rows)
    resp_bi_hits = sum(r["bidirectional_hit"] for r in resp_rows)

    n_tgt = len(tgt_rows)
    tgt_hits = sum(r["hit"] for r in tgt_rows)

    total_pairs = n_ben + n_resp + n_tgt
    total_bi_hits = ben_sign_hits + resp_bi_hits + tgt_hits

    return {
        "summary": {
            "total_certified_pairs": total_pairs,
            "overall_bidirectional_hits": total_bi_hits,
            "overall_bidirectional_acc": total_bi_hits / max(1, total_pairs),
            "overall_wilson95": _wilson95(total_bi_hits, total_pairs),
            "transition_required": transition_required,
            "transition_evaluated_pairs": trans_eval_pairs,
            "transition_zeroed_pairs": trans_zero_pairs,
            "transition_evaluated_frames": trans_eval_frames,
            "transition_zeroed_frames": trans_zero_frames,
            "beneficiary_flip": {
                "n": n_ben,
                "order_hits": ben_order_hits,
                "order_acc": ben_order_hits / max(1, n_ben),
                "bidirectional_sign_hits": ben_sign_hits,
                "bidirectional_sign_acc": ben_sign_hits / max(1, n_ben),
                "bidirectional_sign_wilson95": _wilson95(ben_sign_hits, n_ben),
                "mean_v_win": float(np.mean([r["v_win"] for r in ben_rows])) if n_ben else None,
                "mean_v_lose": float(np.mean([r["v_lose"] for r in ben_rows])) if n_ben else None,
                "provably_lost_n": len(provably_lost_vals),
                "provably_lost_v_pub_mean": float(np.mean(provably_lost_vals)) if provably_lost_vals else None,
                "provably_lost_v_pub_p90": float(np.quantile(provably_lost_vals, 0.90)) if provably_lost_vals else None,
            },
            "response_direction_flip": {
                "n": n_resp,
                "bidirectional_hits": resp_bi_hits,
                "bidirectional_acc": resp_bi_hits / max(1, n_resp),
                "bidirectional_wilson95": _wilson95(resp_bi_hits, n_resp),
                "positive_react_acc": pos_hits / max(1, n_resp),
                "negative_pass_acc": neg_hits / max(1, n_resp),
                "own_chain_positive_acc": own_pos_hits / own_pos_n if own_pos_n else None,
                "own_chain_positive_n": own_pos_n,
                "own_chain_self_counter_avoid_acc": own_neg_hits / own_neg_n if own_neg_n else None,
                "own_chain_self_counter_avoid_n": own_neg_n,
            },
            "target_choice_flip": {
                "n": n_tgt,
                "hits": tgt_hits,
                "acc": tgt_hits / max(1, n_tgt),
                "wilson95": _wilson95(tgt_hits, n_tgt),
            },
        },
        "beneficiary_rows": ben_rows,
        "response_rows": resp_rows,
        "target_rows": tgt_rows,
    }


def main() -> None:
    """加载指定 V4 推理检查点并在锁定的 V4.5 翻转留出集上运行评测"""
    cli = argparse.ArgumentParser(description="在 V4.5 认证双向翻转留出集上评测 V4 模型")
    cli.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    cli.add_argument("--holdout-dir", type=Path, default=DEFAULT_HOLDOUT_DIR)
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    cli.add_argument("--enable-synergy", action="store_true", help="显式开启 feat4.1 动态协同侧车池通道")
    cli.add_argument("--synergy-sidecar", type=Path, help="TCGSYN01 协同侧车路径（缺省按卡包自动匹配）")
    cli.add_argument("--synergy-permute-seed", type=int, help="E3 对照臂卡槽随机重排确定性种子")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--out", type=Path, default=None)
    args = cli.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    ext = bridge(training=False)
    model = _load_model(ext, args.pack, args.decks, args.embeddings, args.weights, device)
    needs_synergy = bool(args.enable_synergy or model.config.num_syn_bits)
    if args.synergy_permute_seed is not None and not needs_synergy:
        raise ValueError("--synergy-permute-seed requires a feat4.1 model or --enable-synergy")
    synergy_pool = None
    if needs_synergy:
        sidecar = resolve_synergy_sidecar(args.pack, args.synergy_sidecar)
        syn_kwargs: dict[str, Any] = {
            "enable_synergy": True,
            "synergy_sidecar": str(sidecar),
        }
        if args.synergy_permute_seed is not None:
            syn_kwargs["synergy_permute_seed"] = int(args.synergy_permute_seed)
        synergy_pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True, **syn_kwargs)
    report = evaluate_holdout(model, args.holdout_dir, device, synergy_pool=synergy_pool)
    report["weights"] = str(args.weights)
    report["device"] = args.device
    report["dll"] = os.environ.get("TCG_FEAT4_EXTENSION", str(getattr(ext, "__file__", "")))

    out_path = args.out or (args.holdout_dir / f"holdout_eval_{args.weights.stem}.json")
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
