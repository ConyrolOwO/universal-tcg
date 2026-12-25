"""6 维自动化模型体检体系（Diagnostic Scorecard）

主口径默认锁定 `leaf_greedy + pv2`（`payment_version=2, suppress_basic_runes=True, fold_equivalent_runes=True`），
启动时经 `validate_action_rules_match` 强制核验权重动作规则，并无缝兼容无残差头（如 `M1*`）
与 128d 公开价值残差头（如 `Nemesis V2 u13723`、`Human-BC-V1 u14000+`）。

六大体检维度：
1. 必杀与多步组合（V5 6 题组合技基准 + 可选挖掘残局）；
2. 交锋反制与暗区安全（E5 46 对双向翻转含真实 `trans28` 覆盖审计 + 暗区受限置换逐位零泄露）；
3. 闭表 vs 开表韧性（同发牌 `known_to_viewer=False` 相对 `True` 的配对胜率差 `delta_pp`）；
4. OOD 闭表新卡泛化（94 套未见构筑在 `known_to_viewer=False` 下相对冻结基线的配对净差）；
5. `PublicValueHead` 校准度与塑性（Brier / ECE-10 / `V>0.85` 暴毙反转率 / 64d vs 128d 残差休眠率与有效秩）；
6. 起手、先后手与运行健康度（Seat0/Seat1 差值、Worst-5 构筑、调度换牌率、`trans_cov` 覆盖率）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

import tcg_ai.common.evaluation.arena as arena
import tcg_ai.common.evaluation.hidden_information as hidden_info
import tcg_ai.common.evaluation.holdout as holdout_mod
import tcg_ai.common.evaluation.ood as ood_mod
from tcg_ai.common.assets import optional_default
from tcg_ai.common.checkpoint.weights import (
    read_v4_config_from_safetensors,
    validate_action_rules_match,
)
from tcg_ai.common.feat4 import V4Model, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256, compute_file_sha256
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.inference.policy import transition_inputs
from tcg_ai.common.models.encoder import EncodedWorld
from tcg_ai.common.training.runtime import DEFAULT_EMB, DEFAULT_PACK, ROOT, bridge

#: 体检报告 Schema 版本号。
SCORECARD_SCHEMA = "tcg-scorecard/1"
#: 体检主解码口径。
PRIMARY_DECODE_MODE = "leaf_greedy"
#: 体检锁定的 V2 自动支付与基本符文过滤规则。
SCORECARD_RULES = Feat4Rules(
    fold_equivalent_runes=True,
    skip_forced=False,
    payment_version=2,
    suppress_basic_runes=True,
)
#: 默认晋升门禁红线。
DEFAULT_GATES: dict[str, float] = {
    "min_combo_solve_rate": 0.50,
    "max_provably_lost_p90": 0.05,
    "min_holdout_bi_acc": 0.80,
    "min_closed_vs_open_delta_pp": -3.0,
    "min_ood_closed_net_pp": 0.0,
    "max_brier_score": 0.16,
    "max_ece_10": 0.04,
    "max_high_conf_reversal_rate": 0.10,
    "max_dormant_010": 0.25,
    "max_seat_gap_pp": 8.0,
    "min_worst5_mean": 0.35,
    "min_trans_cov": 0.90,
}
#: 全部 6 个体检维度编号。
ALL_DIMS: tuple[str, ...] = (
    "lethal_combo",
    "tactical_safety",
    "closed_vs_open",
    "ood_closed",
    "value_calibration_plasticity",
    "opening_tempo_health",
)


def wilson_ci95(hits: int, total: int) -> list[float] | None:
    """计算二项成功率的 Wilson 95% 置信区间

    Args:
        hits: 命中次数。
        total: 总样本次数。

    Returns:
        `[lo, hi]` 闭区间；当 `total <= 0` 时返回 `None`。
    """
    if total <= 0:
        return None
    z = 1.959963984540054
    p = hits / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return [round(max(0.0, center - margin), 6), round(min(1.0, center + margin), 6)]


def compute_brier_and_ece(
    probs: Sequence[float] | np.ndarray,
    outcomes: Sequence[float] | np.ndarray,
    *,
    num_bins: int = 10,
) -> dict[str, Any]:
    """计算公开价值预测的 Brier Score、ECE-10 与 MCE-10 分桶校准指标

    Args:
        probs: 公开胜率预测序列，取值范围 `[0, 1]`。
        outcomes: 终局真实胜负标签序列（`1.0` 胜、`0.0` 负，`0.5` 和局）。
        num_bins: 等宽概率分桶数量，默认 `10`（ECE-10）。

    Returns:
        包含 `n_samples`、`brier_score`、`ece_10`、`mce_10`、`mean_pred`、`mean_outcome` 与分桶明细 `bins` 的字典。

    Raises:
        ValueError: 长度不一致、分桶数无效、或包含非有限值 / 越界概率。
    """
    if num_bins < 1:
        raise ValueError("num_bins must be positive")
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    y = np.asarray(outcomes, dtype=np.float64).reshape(-1)
    if p.shape != y.shape:
        raise ValueError(f"probs and outcomes length mismatch: {len(p)} != {len(y)}")
    n = int(len(p))
    if n == 0:
        return {
            "n_samples": 0,
            "brier_score": None,
            "ece_10": None,
            "mce_10": None,
            "mean_pred": None,
            "mean_outcome": None,
            "bins": [],
        }
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("probs and outcomes must be finite")
    if (p < 0.0).any() or (p > 1.0).any() or (y < 0.0).any() or (y > 1.0).any():
        raise ValueError("probs and outcomes must lie within [0, 1]")

    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    mce = 0.0
    for idx in range(num_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (p >= lo) & (p <= hi) if idx == num_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins.append(
                {
                    "bin": idx,
                    "range": [round(lo, 4), round(hi, 4)],
                    "count": 0,
                    "mean_pred": None,
                    "mean_outcome": None,
                    "abs_gap": None,
                }
            )
            continue
        avg_p = float(np.mean(p[mask]))
        avg_y = float(np.mean(y[mask]))
        gap = abs(avg_p - avg_y)
        ece += (cnt / n) * gap
        mce = max(mce, gap)
        bins.append(
            {
                "bin": idx,
                "range": [round(lo, 4), round(hi, 4)],
                "count": cnt,
                "mean_pred": round(avg_p, 6),
                "mean_outcome": round(avg_y, 6),
                "abs_gap": round(gap, 6),
            }
        )
    return {
        "n_samples": n,
        "brier_score": round(brier, 6),
        "ece_10": round(ece, 6),
        "mce_10": round(mce, 6),
        "mean_pred": round(float(np.mean(p)), 6),
        "mean_outcome": round(float(np.mean(y)), 6),
        "bins": bins,
    }


def compute_value_reversal_metrics(
    trajectories: Sequence[Mapping[str, Any]],
    *,
    high_conf_threshold: float = 0.85,
    swing_threshold: float = 0.25,
) -> dict[str, Any]:
    """统计公开胜率轨迹的 `V>0.85` 暴毙反转率与相邻步剧烈震荡率

    Args:
        trajectories: 轨迹序列，每条记录需包含 `v_pub`（当前视角逐帧胜率列表）与 `outcome`（该视角终局得分 `0/0.5/1`）。
        high_conf_threshold: 高置信误判阈值，默认 `0.85`。
        swing_threshold: 相邻决策步剧烈跳变阈值，默认 `0.25`。

    Returns:
        包含局级与帧级高置信暴毙反转率、相邻步大跳变率及平均步间振幅的统计字典。
    """
    num_traj = 0
    total_steps = 0
    high_conf_traj = 0
    high_conf_reversals = 0
    frame_high_conf = 0
    frame_high_conf_losses = 0
    total_transitions = 0
    large_swings = 0
    abs_deltas: list[float] = []

    for row in trajectories:
        vals = np.asarray(row.get("v_pub", ()), dtype=np.float64).reshape(-1)
        if vals.size == 0:
            continue
        outcome = float(row["outcome"])
        lost = outcome < 0.5
        num_traj += 1
        total_steps += int(vals.size)

        high_mask = vals >= high_conf_threshold
        if bool(high_mask.any()):
            high_conf_traj += 1
            if lost:
                high_conf_reversals += 1
        hc_cnt = int(np.sum(high_mask))
        frame_high_conf += hc_cnt
        if lost:
            frame_high_conf_losses += hc_cnt

        if vals.size >= 2:
            diffs = np.abs(np.diff(vals))
            total_transitions += int(diffs.size)
            large_swings += int(np.sum(diffs >= swing_threshold))
            abs_deltas.extend(diffs.tolist())

    return {
        "num_trajectories": num_traj,
        "total_steps": total_steps,
        "high_conf_threshold": high_conf_threshold,
        "high_conf_trajectories": high_conf_traj,
        "high_conf_reversals": high_conf_reversals,
        "high_conf_reversal_rate": round(high_conf_reversals / high_conf_traj, 6) if high_conf_traj else None,
        "frame_high_conf_count": frame_high_conf,
        "frame_high_conf_loss_rate": round(frame_high_conf_losses / frame_high_conf, 6) if frame_high_conf else None,
        "swing_threshold": swing_threshold,
        "total_transitions": total_transitions,
        "large_swing_steps": large_swings,
        "large_swing_rate": round(large_swings / total_transitions, 6) if total_transitions else None,
        "mean_abs_step_delta": round(float(np.mean(abs_deltas)), 6) if abs_deltas else None,
    }


def _activation_plasticity_stats(activations: np.ndarray, outputs: np.ndarray) -> dict[str, Any]:
    """计算单条价值支路隐层激活的休眠神经元比例（Sokar）与协方差有效秩（erank）"""
    h = np.asarray(activations, dtype=np.float64)
    out = np.asarray(outputs, dtype=np.float64).reshape(-1)
    if h.ndim != 2 or h.shape[0] == 0:
        raise ValueError(f"expected non-empty 2D activations, got shape {h.shape}")
    n_samples, hidden_dim = h.shape
    mean_abs = np.mean(np.abs(h), axis=0)
    mean_global = float(np.mean(mean_abs))
    if mean_global <= 1e-12:
        norm_scores = np.zeros(hidden_dim, dtype=np.float64)
    else:
        norm_scores = mean_abs / mean_global

    erank = 0.0
    if n_samples >= 2:
        centered = h - np.mean(h, axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(1, n_samples - 1)
        eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
        eig_sum = float(np.sum(eigvals))
        if eig_sum > 1e-12:
            probs = eigvals / eig_sum
            nz = probs[probs > 1e-15]
            erank = float(math.exp(-float(np.sum(nz * np.log(nz)))))

    return {
        "n_samples": int(n_samples),
        "hidden_dim": int(hidden_dim),
        "dormant_0025": round(float(np.mean(norm_scores < 0.025)), 6),
        "dormant_005": round(float(np.mean(norm_scores < 0.05)), 6),
        "dormant_010": round(float(np.mean(norm_scores < 0.10)), 6),
        "erank_cov": round(erank, 6),
        "erank_ratio": round(erank / max(1, hidden_dim), 6),
        "out_mean": round(float(np.mean(out)), 6),
        "out_std": round(float(np.std(out)), 6),
        "out_l2": round(float(np.sqrt(np.mean(out**2))), 6),
    }


@torch.inference_mode()
def extract_value_head_features(
    model: V4Model,
    encoded: EncodedWorld,
) -> torch.Tensor:
    """复现 `PublicValueHead` 的固定头与多头池化，提取 `[B, 4*d_model]` 价值头输入特征

    Args:
        model: 公开 `V4Model`。
        encoded: `model.encode(batch)` 返回的编码上下文。

    Returns:
        形状为 `[B, 4 * d_model]` 的输入特征张量。
    """
    vh = model.encoder.value_head
    h, valid = encoded.h, encoded.valid
    b, n, d = h.shape
    kv = h.view(b, n, vh.q_val.size(1), -1).transpose(1, 2)
    query = vh.q_val.to(h.dtype).expand(b, -1, -1, -1)
    pooled = F.scaled_dot_product_attention(query, kv, kv, attn_mask=valid[:, None, None, :])
    return torch.cat((h[:, :3].reshape(b, 3 * d), pooled.reshape(b, d)), dim=1)


@torch.inference_mode()
def measure_value_head_plasticity(
    model: V4Model,
    samples: Sequence[Any],
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """量化 `PublicValueHead` 的神经元休眠率、有效秩及 128d 残差旁路贡献占比

    同时兼容：
    - 无残差头模型（如 `M1*`，`value_head.residual is None`）；
    - 带 128d 宽残差旁路模型（如 `Nemesis V2 u13723`、`Human-BC-V1 u14000+`）。

    Args:
        model: 处于推理模式的公开 `V4Model`。
        samples: 输入样本序列，每个元素可以是已提取的 `[B, 4*d_model]` 特征张量、`EncodedWorld` 或原始 `obs` 字典。
        device: 前向设备；缺省跟随 `model` 参数所在设备。

    Returns:
        包含 `has_residual_head`、`value_head_residual_dim`、`mlp` 统计、`residual` 统计（或 `None`）
        与 `residual_std_share`、`residual_l2_share` 的完整塑性报告。

    Raises:
        ValueError: `samples` 为空或样本特征维度与 `4 * d_model` 不匹配。
    """
    if not samples:
        raise ValueError("samples must be non-empty for value head plasticity measurement")
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    expected_dim = 4 * model.config.d_model
    feature_chunks: list[torch.Tensor] = []

    for item in samples:
        if isinstance(item, torch.Tensor):
            feat = item.to(target_device)
            if feat.ndim == 1:
                feat = feat.unsqueeze(0)
            if feat.ndim != 2 or feat.shape[1] != expected_dim:
                raise ValueError(f"expected feature tensor of shape [B, {expected_dim}], got {tuple(feat.shape)}")
            feature_chunks.append(feat)
        elif isinstance(item, EncodedWorld):
            feature_chunks.append(extract_value_head_features(model, item))
        elif isinstance(item, Mapping):
            world_batch = adapt_batch(dict(item), device=target_device, config=model.config)
            encoded = model.encode(world_batch)
            feature_chunks.append(extract_value_head_features(model, encoded))
        else:
            raise TypeError(f"unsupported sample type for plasticity measurement: {type(item).__name__}")

    features = torch.cat(feature_chunks, dim=0)
    vh = model.encoder.value_head
    mlp_fc1 = vh.mlp[0]
    mlp_fc2 = vh.mlp[2]
    mlp_dtype = mlp_fc1.weight.dtype
    mlp_hidden = F.silu(mlp_fc1(features.to(mlp_dtype)))
    base_logit = mlp_fc2(mlp_hidden).squeeze(-1).float()

    base_np = base_logit.cpu().numpy()
    mlp_stats = _activation_plasticity_stats(mlp_hidden.float().cpu().numpy(), base_np)

    if vh.residual is not None:
        with torch.amp.autocast(features.device.type, enabled=False):
            x = vh.residual.in_norm(features.float())
            res_hidden = F.silu(vh.residual.hid_norm(vh.residual.fc1(x)))
            res_logit = vh.residual.out(res_hidden).squeeze(-1).float()
        total_logit = base_logit + res_logit
        res_np = res_logit.cpu().numpy()
        total_np = total_logit.cpu().numpy()
        res_stats = _activation_plasticity_stats(res_hidden.float().cpu().numpy(), res_np)
        total_std = float(np.std(total_np))
        total_l2 = float(np.sqrt(np.mean(total_np**2)))
        res_std = float(np.std(res_np))
        res_l2 = float(np.sqrt(np.mean(res_np**2)))
        return {
            "has_residual_head": True,
            "value_head_residual_dim": int(vh.residual.fc1.out_features),
            "n_samples": int(features.shape[0]),
            "mlp": mlp_stats,
            "residual": res_stats,
            "base_out_std": round(float(np.std(base_np)), 6),
            "residual_out_std": round(res_std, 6),
            "total_out_std": round(total_std, 6),
            "residual_std_share": round(res_std / max(total_std, 1e-12), 6),
            "residual_l2_share": round(res_l2 / max(total_l2, 1e-12), 6),
            "logit_corr_base_vs_residual": (
                round(float(np.corrcoef(base_np, res_np)[0, 1]), 6)
                if features.shape[0] >= 2 and float(np.std(base_np)) > 1e-12 and res_std > 1e-12
                else None
            ),
        }

    base_std = float(np.std(base_np))
    return {
        "has_residual_head": False,
        "value_head_residual_dim": 0,
        "n_samples": int(features.shape[0]),
        "mlp": mlp_stats,
        "residual": None,
        "base_out_std": round(base_std, 6),
        "residual_out_std": 0.0,
        "total_out_std": round(base_std, 6),
        "residual_std_share": 0.0,
        "residual_l2_share": 0.0,
        "logit_corr_base_vs_residual": None,
    }


def compute_opening_tempo_metrics(
    game_records: Sequence[Mapping[str, Any]],
    *,
    top_worst_k: int = 5,
) -> dict[str, Any]:
    """汇总先后手差值、Worst-5 构筑、调度换牌率、对局长度与 `trans_cov` 覆盖率

    Args:
        game_records: 逐局记录列表，每条可包含 `seat`、`won`、`deck_id`、`steps`、`turns`、
            `mulligan_swapped`、`trans_valid_frames`、`model_frames`。
        top_worst_k: 汇报最弱构筑数量，默认 `5`。

    Returns:
        第 6 维运行健康度指标字典。
    """
    seat_wins: dict[int, list[float]] = {0: [], 1: []}
    by_deck: dict[str, list[float]] = defaultdict(list)
    steps_list: list[float] = []
    turns_list: list[float] = []
    mulligan_flags: list[float] = []
    trans_valid_total = 0
    model_frames_total = 0

    for row in game_records:
        won = float(row["won"])
        seat = int(row["seat"])
        if seat in seat_wins:
            seat_wins[seat].append(won)
        deck_id = str(row.get("deck_id", ""))
        if deck_id:
            by_deck[deck_id].append(won)
        if "steps" in row and row["steps"] is not None:
            steps_list.append(float(row["steps"]))
        if "turns" in row and row["turns"] is not None:
            turns_list.append(float(row["turns"]))
        if "mulligan_swapped" in row and row["mulligan_swapped"] is not None:
            mulligan_flags.append(float(bool(row["mulligan_swapped"])))
        trans_valid_total += int(row.get("trans_valid_frames", 0))
        model_frames_total += int(row.get("model_frames", 0))

    s0 = float(np.mean(seat_wins[0])) if seat_wins[0] else None
    s1 = float(np.mean(seat_wins[1])) if seat_wins[1] else None
    seat_gap_pp = round((s0 - s1) * 100.0, 4) if (s0 is not None and s1 is not None) else None

    deck_rows = [
        {"deck_id": deck_id, "games": len(vals), "winrate": round(float(np.mean(vals)), 6)}
        for deck_id, vals in by_deck.items()
    ]
    deck_rows.sort(key=lambda item: (item["winrate"], item["deck_id"]))
    worst_k = deck_rows[:top_worst_k]
    worst_mean = round(float(np.mean([r["winrate"] for r in worst_k])), 6) if worst_k else None

    trans_cov = round(trans_valid_total / model_frames_total, 6) if model_frames_total > 0 else None
    return {
        "games": len(game_records),
        "seat0_winrate": round(s0, 6) if s0 is not None else None,
        "seat1_winrate": round(s1, 6) if s1 is not None else None,
        "seat_gap_pp": seat_gap_pp,
        "worst5_decks": worst_k,
        "worst5_mean_winrate": worst_mean,
        "mulligan_swap_rate": round(float(np.mean(mulligan_flags)), 6) if mulligan_flags else None,
        "mean_steps": round(float(np.mean(steps_list)), 3) if steps_list else None,
        "mean_turns": round(float(np.mean(turns_list)), 3) if turns_list else None,
        "trans_valid_frames": trans_valid_total,
        "model_frames": model_frames_total,
        "trans_cov": trans_cov,
    }


def evaluate_scorecard_gates(
    dimensions: Mapping[str, Any],
    *,
    has_transition: bool = False,
    gates: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """按统一工作台晋升红线评估 6 个体检维度并生成裁决结果

    Args:
        dimensions: 含 6 维实测结果或 `{"skipped": True}` 的字典。
        has_transition: 被测模型是否启用了 `trans28.v1` 重排头。
        gates: 可选自定义阈值覆盖表。

    Returns:
        包含 `overall_status`（`PASS`/`WARN`/`FAIL`）与分维度 `gates` 裁决详情的字典。
    """
    cfg = dict(DEFAULT_GATES)
    if gates:
        cfg.update(gates)
    verdicts: dict[str, dict[str, Any]] = {}
    hard_fail = False
    has_warn = False

    def _record(dim: str, status: str, reasons: list[str]) -> None:
        nonlocal hard_fail, has_warn
        verdicts[dim] = {"status": status, "reasons": reasons}
        if status == "FAIL":
            hard_fail = True
        elif status == "WARN":
            has_warn = True

    # 1. 必杀与组合
    d1 = dimensions.get("lethal_combo")
    if not d1 or d1.get("skipped"):
        _record("lethal_combo", "SKIPPED", ["已跳过或未提供残局夹具"])
    else:
        rate = d1.get("solve_rate")
        if rate is None:
            _record("lethal_combo", "WARN", ["缺少有效题解率"])
        elif rate < cfg["min_combo_solve_rate"]:
            _record(
                "lethal_combo",
                "WARN",
                [f"必杀/组合命中率 {rate * 100:.1f}% 低于参考线 {cfg['min_combo_solve_rate'] * 100:.1f}%"],
            )
        else:
            _record("lethal_combo", "PASS", [f"必杀/组合命中率 {rate * 100:.1f}% 达标"])

    # 2. 交锋反制与暗区安全
    d2 = dimensions.get("tactical_safety")
    if not d2 or d2.get("skipped"):
        _record("tactical_safety", "SKIPPED", ["已跳过"])
    else:
        reasons: list[str] = []
        status = "PASS"
        leak_ok = bool((d2.get("hidden_zone_zero_leakage") or {}).get("passed", False))
        if not leak_ok:
            status = "FAIL"
            reasons.append("暗区受限世界置换零泄露校验失败")
        holdout_sum = d2.get("holdout_summary") or {}
        p90 = (holdout_sum.get("beneficiary_flip") or {}).get("provably_lost_v_pub_p90")
        bi_acc = holdout_sum.get("overall_bidirectional_acc")
        if p90 is not None and p90 > cfg["max_provably_lost_p90"]:
            status = "FAIL"
            reasons.append(f"明牌必败 P90={p90:.4f} 超过红线 {cfg['max_provably_lost_p90']:.4f}")
        if bi_acc is not None and bi_acc < cfg["min_holdout_bi_acc"]:
            if status != "FAIL":
                status = "WARN"
            reasons.append(f"E5 双向命中率 {bi_acc * 100:.1f}% 低于 {cfg['min_holdout_bi_acc'] * 100:.1f}%")
        if has_transition and holdout_sum.get("transition_zeroed_pairs", 0) > 0:
            if status == "PASS":
                status = "WARN"
            reasons.append(
                f"E5 中有 {holdout_sum['transition_zeroed_pairs']} 对过渡摘要零填充（需补录真实 trans28 特征）"
            )
        _record("tactical_safety", status, reasons or ["E5 安全与零泄露全部通过"])

    # 3. 闭表 vs 开表韧性
    d3 = dimensions.get("closed_vs_open")
    if not d3 or d3.get("skipped"):
        _record("closed_vs_open", "SKIPPED", ["已跳过"])
    else:
        delta = d3.get("delta_pp")
        if delta is None:
            _record("closed_vs_open", "WARN", ["缺少配对闭表-开表差值"])
        elif delta < cfg["min_closed_vs_open_delta_pp"]:
            _record(
                "closed_vs_open",
                "WARN",
                [f"闭表相对开表掉分 {delta:+.2f} pp，超出容忍线 {cfg['min_closed_vs_open_delta_pp']:+.2f} pp"],
            )
        else:
            _record("closed_vs_open", "PASS", [f"闭表相对开表韧性 {delta:+.2f} pp 达标"])

    # 4. OOD 闭表泛化
    d4 = dimensions.get("ood_closed")
    if not d4 or d4.get("skipped"):
        _record("ood_closed", "SKIPPED", ["已跳过"])
    else:
        if not d4.get("valid", True):
            _record("ood_closed", "FAIL", ["OOD 闭表面板存在 err/cap 异常局"])
        else:
            net_pp = (d4.get("overall") or {}).get("net_pp")
            if net_pp is None:
                _record("ood_closed", "WARN", ["缺少 OOD net_pp"])
            elif net_pp < cfg["min_ood_closed_net_pp"]:
                _record(
                    "ood_closed",
                    "WARN",
                    [f"OOD 闭表净差 {net_pp:+.2f} pp 低于基线门禁 {cfg['min_ood_closed_net_pp']:+.2f} pp"],
                )
            else:
                _record("ood_closed", "PASS", [f"OOD 闭表净差 {net_pp:+.2f} pp 达标"])

    # 5. PublicValueHead 校准度与塑性
    d5 = dimensions.get("value_calibration_plasticity")
    if not d5 or d5.get("skipped"):
        _record("value_calibration_plasticity", "SKIPPED", ["已跳过"])
    else:
        reasons = []
        status = "PASS"
        cal = d5.get("calibration") or {}
        rev = d5.get("reversal") or {}
        plast = d5.get("plasticity") or {}
        brier = cal.get("brier_score")
        ece = cal.get("ece_10")
        rev_rate = rev.get("high_conf_reversal_rate")
        if brier is not None and brier > cfg["max_brier_score"]:
            status = "WARN"
            reasons.append(f"Brier={brier:.4f} 高于目标线 {cfg['max_brier_score']:.4f}")
        if ece is not None and ece > cfg["max_ece_10"]:
            status = "WARN"
            reasons.append(f"ECE-10={ece:.4f} 高于目标线 {cfg['max_ece_10']:.4f}")
        if rev_rate is not None and rev_rate > cfg["max_high_conf_reversal_rate"]:
            status = "WARN"
            rev_lim = cfg["max_high_conf_reversal_rate"] * 100
            reasons.append(f"V>0.85 暴毙反转率 {rev_rate * 100:.1f}% 高于 {rev_lim:.1f}%")
        active_branch = plast.get("residual") if plast.get("has_residual_head") else plast.get("mlp")
        if active_branch is not None and active_branch.get("dormant_010", 0.0) > cfg["max_dormant_010"]:
            status = "WARN"
            dorm_pct = active_branch["dormant_010"] * 100
            dorm_lim = cfg["max_dormant_010"] * 100
            reasons.append(f"价值头休眠率 dormant_010={dorm_pct:.1f}% 高于 {dorm_lim:.1f}%")
        _record("value_calibration_plasticity", status, reasons or ["PublicValueHead 校准度与塑性健康"])

    # 6. 起手与运行健康度
    d6 = dimensions.get("opening_tempo_health")
    if not d6 or d6.get("skipped"):
        _record("opening_tempo_health", "SKIPPED", ["已跳过"])
    else:
        reasons = []
        status = "PASS"
        seat_gap = d6.get("seat_gap_pp")
        worst5 = d6.get("worst5_mean_winrate")
        trans_cov = d6.get("trans_cov")
        if seat_gap is not None and abs(seat_gap) > cfg["max_seat_gap_pp"]:
            status = "WARN"
            reasons.append(f"先后手胜率差 {seat_gap:+.2f} pp 超过 ±{cfg['max_seat_gap_pp']:.1f} pp")
        if worst5 is not None and worst5 < cfg["min_worst5_mean"]:
            status = "WARN"
            reasons.append(f"Worst-5 构筑均胜 {worst5 * 100:.1f}% 低于 {cfg['min_worst5_mean'] * 100:.1f}%")
        if has_transition and trans_cov is not None and trans_cov < cfg["min_trans_cov"]:
            status = "FAIL"
            reasons.append(f"trans28 有效覆盖率 {trans_cov * 100:.1f}% 低于红线 {cfg['min_trans_cov'] * 100:.1f}%")
        _record("opening_tempo_health", status, reasons or ["先后手、弱牌与过渡覆盖率健康"])

    overall = "FAIL" if hard_fail else ("WARN" if has_warn else "PASS")
    return {"overall_status": overall, "gates": verdicts}


def render_scorecard_markdown(report: Mapping[str, Any]) -> str:
    """将 6 维体检 JSON 渲染为可直接贴入实验周报与上线审批的中文 Markdown 摘要

    Args:
        report: 体检报告完整字典。

    Returns:
        结构化中文 Markdown 字符串。
    """
    dims = report.get("dimensions") or {}
    gate_info = report.get("gate_verdict") or {}
    gates = gate_info.get("gates") or {}
    primary_decode = report.get("primary_decode_metric", PRIMARY_DECODE_MODE)
    lines = [
        f"# TCG AI 6 维自动化模型体检报告（{gate_info.get('overall_status', 'UNKNOWN')}）",
        "",
        f"- **权重文件**: `{report.get('weights', 'N/A')}`",
        f"- **特征集**: `{report.get('feature_set', [])}` | **主解码口径**: `{primary_decode}`",
        f"- **支付规则**: `{json.dumps(report.get('action_rules', {}), sort_keys=True)}`",
    ]
    if report.get("compat_load"):
        stats_map = report.get("compat_load_stats") or {}
        parts = [
            f"{role}: matched={st.get('matched_cards')}, new={st.get('new_cards')}, dropped={st.get('dropped_cards')}"
            for role, st in stats_map.items()
            if isinstance(st, Mapping)
        ]
        suffix = f"（{'; '.join(parts)}）" if parts else ""
        lines.append(f"- **兼容加载（compat_load）**: `True`{suffix}")
    lines.extend(
        [
            "",
            "| 维度 | 状态 | 核心指标摘要 | 备注 |",
            "| --- | --- | --- | --- |",
        ]
    )

    def _fmt_pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val * 100:.2f}%"

    def _fmt_num(val: float | None, digits: int = 4) -> str:
        return "N/A" if val is None else f"{val:.{digits}f}"

    def _row(label: str, key: str, summary_text: str) -> str:
        g = gates.get(key) or {}
        st = g.get("status", "N/A")
        note = "; ".join(g.get("reasons", []))
        return f"| {label} | {st} | {summary_text} | {note} |"

    d1 = dims.get("lethal_combo") or {}
    if d1.get("skipped"):
        d1_text = "跳过"
    else:
        d1_text = f"solve={_fmt_pct(d1.get('solve_rate'))} ({d1.get('solved', 0)}/{d1.get('total', 0)})"
    lines.append(_row("① 必杀/组合", "lethal_combo", d1_text))

    d2 = dims.get("tactical_safety") or {}
    if d2.get("skipped"):
        d2_text = "跳过"
    else:
        hs = d2.get("holdout_summary") or {}
        p90 = (hs.get("beneficiary_flip") or {}).get("provably_lost_v_pub_p90")
        d2_text = (
            f"bi={hs.get('overall_bidirectional_hits', 0)}/{hs.get('total_certified_pairs', 0)}, "
            f"P90={_fmt_num(p90)}, trans_zero={hs.get('transition_zeroed_pairs', 0)}, "
            f"leak_ok={(d2.get('hidden_zone_zero_leakage') or {}).get('passed')}"
        )
    lines.append(_row("② 交锋与暗区安全", "tactical_safety", d2_text))

    d3 = dims.get("closed_vs_open") or {}
    if d3.get("skipped"):
        d3_text = "跳过"
    else:
        d3_text = (
            f"open={_fmt_pct(d3.get('open_winrate'))}, "
            f"closed={_fmt_pct(d3.get('closed_winrate'))}, "
            f"delta={_fmt_num(d3.get('delta_pp'), 2)}pp"
        )
    lines.append(_row("③ 闭表 vs 开表韧性", "closed_vs_open", d3_text))

    d4 = dims.get("ood_closed") or {}
    if d4.get("skipped"):
        d4_text = "跳过"
    else:
        ov = d4.get("overall") or {}
        d4_text = f"cand={_fmt_pct(ov.get('candidate_winrate'))}, net={_fmt_num(ov.get('net_pp'), 2)}pp"
    lines.append(_row("④ OOD 闭表泛化", "ood_closed", d4_text))

    d5 = dims.get("value_calibration_plasticity") or {}
    if d5.get("skipped"):
        d5_text = "跳过"
    else:
        cal = d5.get("calibration") or {}
        rev = d5.get("reversal") or {}
        pl = d5.get("plasticity") or {}
        res_share = pl.get("residual_std_share", 0.0) if pl.get("has_residual_head") else 0.0
        d5_text = (
            f"Brier={_fmt_num(cal.get('brier_score'))}, ECE10={_fmt_num(cal.get('ece_10'))}, "
            f"V>0.85反转={_fmt_pct(rev.get('high_conf_reversal_rate'))}, "
            f"res_share={res_share * 100:.1f}%"
        )
    lines.append(_row("⑤ 价值校准与塑性", "value_calibration_plasticity", d5_text))

    d6 = dims.get("opening_tempo_health") or {}
    if d6.get("skipped"):
        d6_text = "跳过"
    else:
        d6_text = (
            f"S0-S1={_fmt_num(d6.get('seat_gap_pp'), 2)}pp, "
            f"worst5={_fmt_pct(d6.get('worst5_mean_winrate'))}, "
            f"trans_cov={_fmt_pct(d6.get('trans_cov'))}"
        )
    lines.append(_row("⑥ 起手与运行健康", "opening_tempo_health", d6_text))
    lines.append("")
    return "\n".join(lines)


@torch.inference_mode()
def _collect_calibration_and_health_trajectories(
    pool: Any,
    model: V4Model,
    opponent_model: V4Model | None,
    *,
    num_pairs: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    max_steps: int = 2048,
    max_plasticity_samples: int = 256,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """运行闭表诊断对局，收集逐帧 `v_pub`、价值头特征、先后手与 `trans_cov` 健康度"""
    deck_ids = list(pool.deck_ids)
    schedule = arena._make_balanced_swap_schedule(len(deck_ids), num_pairs, seed)
    trajectories: list[dict[str, Any]] = []
    game_records: list[dict[str, Any]] = []
    all_probs: list[float] = []
    all_outcomes: list[float] = []
    feature_samples: list[torch.Tensor] = []
    collected_features = 0

    for item in schedule:
        cand_seat = int(item["cand_seat"])
        pool.reset_slots([(0, int(item["d0"]), int(item["d1"]), int(item["seed"]))])
        v_trace: list[float] = []
        steps = 0
        model_frames = 0
        trans_valid_frames = 0
        winner: int | None = None

        while steps < max_steps:
            actors_info = pool.active_actors()
            slot_ids = actors_info["slot_ids"].tolist()
            if not slot_ids:
                break
            actor = int(actors_info["actors"].tolist()[0])
            if actor == cand_seat:
                obs_kwargs: dict[str, Any] = {}
                if not model.config.transition_dim:
                    obs_kwargs["compute_transition"] = False
                if not model.config.num_syn_bits and bool(getattr(pool, "enable_synergy", False)):
                    obs_kwargs["compute_synergy"] = False
                batch = pool.observe_and_legal_batch([0], limit=4096, **obs_kwargs)
                if batch["errors"]:
                    break
                if len(batch["forced_slots"]):
                    path = batch["forced_paths"][0]
                else:
                    model_frames += 1
                    wb = adapt_batch(batch["observation"], device=device, config=model.config)
                    transition = transition_inputs(model, batch)
                    if transition and bool(np.asarray(transition["trans_valid"]).all()):
                        trans_valid_frames += 1
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        encoded = model.encode(wb)
                        v_pub = float(encoded.v_pub_logit.float().sigmoid().item())
                        v_trace.append(v_pub)
                        if collected_features < max_plasticity_samples:
                            feature_samples.append(extract_value_head_features(model, encoded).float().cpu())
                            collected_features += int(encoded.h.shape[0])
                        seqs = batch["sequences"]
                        masks = batch["masks"]
                        offs = batch["frame_offsets"]
                        lp = (
                            model.decoder.score_log_probs(encoded, seqs, offs, masks, **transition)
                            .float()
                            .cpu()
                            .numpy()
                        )
                    best_idx = int(np.argmax(lp))
                    p_offs = seqs["offsets"]
                    p_syms = seqs["symbols"]
                    path = p_syms[int(p_offs[best_idx]) : int(p_offs[best_idx + 1])].tolist()
            elif opponent_model is not None:
                chosen, errs, *_ = arena._choose_model_actions(
                    pool,
                    opponent_model,
                    [0],
                    greedy=True,
                    decode_mode=PRIMARY_DECODE_MODE,
                    temperature=0.0,
                    limit=4096,
                    beam_width=32,
                    device=device,
                    use_bf16=use_bf16,
                )
                if errs or not chosen:
                    break
                path = chosen[0][1]
            else:
                _slot, path = pool.tactical_actions_for_slots([0], 0.0, 0.0, False)[0]

            winners, errors = pool.step_resilient([(0, path)])
            steps += 1
            if errors[0] is not None:
                break
            if winners[0] is not None:
                winner = int(winners[0])
                break

        if winner is None:
            continue
        won = 1.0 if winner == cand_seat else 0.0
        trajectories.append({"v_pub": v_trace, "outcome": won})
        all_probs.extend(v_trace)
        all_outcomes.extend([won] * len(v_trace))
        cand_deck_idx = int(item["d0"]) if cand_seat == 0 else int(item["d1"])
        game_records.append(
            {
                "seat": cand_seat,
                "won": won,
                "deck_id": deck_ids[cand_deck_idx],
                "steps": steps,
                "model_frames": model_frames,
                "trans_valid_frames": trans_valid_frames,
            }
        )

    calibration = compute_brier_and_ece(all_probs, all_outcomes, num_bins=10)
    reversal = compute_value_reversal_metrics(trajectories)
    plasticity = (
        measure_value_head_plasticity(model, feature_samples, device=device)
        if feature_samples
        else {"has_residual_head": bool(model.encoder.value_head.residual is not None), "n_samples": 0}
    )
    dim5 = {
        "calibration": calibration,
        "reversal": reversal,
        "plasticity": plasticity,
    }
    dim6 = compute_opening_tempo_metrics(game_records)
    return dim5, dim6


def _run_closed_vs_open_check(
    ext: Any,
    *,
    pack: Path,
    decks: Path,
    model: V4Model,
    opponent_model: V4Model | None,
    num_pairs: int,
    num_envs: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    extra_pool_kwargs: dict[str, Any],
) -> dict[str, Any]:
    """在完全相同的发牌种子下并排跑开表与闭表，计算配对闭表韧性 `delta_pp`"""
    results: dict[str, dict[str, Any]] = {}
    for label, known in (("open", True), ("closed", False)):
        pool = ext.Feat4EnvPool(
            str(pack),
            str(decks),
            num_envs,
            known_to_viewer=known,
            use_deck_summary=bool(
                model.config.use_deck_summary or (opponent_model is not None and opponent_model.config.use_deck_summary)
            ),
            **extra_pool_kwargs,
            **SCORECARD_RULES.pool_kwargs(),
        )
        SCORECARD_RULES.check_pool(pool)
        if opponent_model is not None:
            results[label] = arena.run_heterogeneous_swap_arena(
                pool,
                model,
                opponent_model,
                num_pairs=num_pairs,
                num_envs=num_envs,
                greedy=True,
                decode_mode=PRIMARY_DECODE_MODE,
                temperature=0.0,
                limit=4096,
                beam_width=32,
                max_steps=2048,
                seed=seed,
                device=device,
                use_bf16=use_bf16,
            )
        else:
            results[label] = arena.run_arena(
                pool,
                model,
                opponent="tactical",
                num_pairs=num_pairs,
                num_envs=num_envs,
                greedy=True,
                decode_mode=PRIMARY_DECODE_MODE,
                temperature=0.0,
                limit=4096,
                beam_width=32,
                max_steps=2048,
                seed=seed,
                device=device,
                use_bf16=use_bf16,
            )
    open_wr = float(results["open"]["winrate"])
    closed_wr = float(results["closed"]["winrate"])
    return {
        "num_pairs": num_pairs,
        "seed": seed,
        "open_winrate": round(open_wr, 6),
        "closed_winrate": round(closed_wr, 6),
        "delta_pp": round((closed_wr - open_wr) * 100.0, 4),
        "open_errors": int(results["open"].get("error_games", 0)),
        "closed_errors": int(results["closed"].get("error_games", 0)),
    }


def _evaluate_combo_puzzles(
    endgame_puzzles_path: Path | None,
) -> dict[str, Any]:
    """汇总离线必杀/组合题评估结果（未提供预评残局文件时清晰标记跳过而非伪造数据）"""
    if endgame_puzzles_path is None or not endgame_puzzles_path.is_file():
        return {"skipped": True, "reason": "未指定 --combo-results 或离线残局评估文件不存在"}
    raw = json.loads(endgame_puzzles_path.read_text(encoding="utf-8-sig"))
    solved = int(raw.get("solved", 0))
    total = int(raw.get("total", 0))
    return {
        "source": str(endgame_puzzles_path),
        "solved": solved,
        "total": total,
        "solve_rate": round(solved / total, 6) if total > 0 else None,
        "wilson95": wilson_ci95(solved, total),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 6 维自动化体检命令行参数"""
    cli = argparse.ArgumentParser(description="TCG AI 6 维自动化模型体检（主口径 leaf_greedy + pv2）")
    cli.add_argument("--weights", type=Path, required=True, help="候选模型公开推理权重 .safetensors")
    cli.add_argument("--opponent-weights", type=Path, help="可选对照/守门员权重（缺省在闭表韧性与校准中对阵 tactical）")
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="主赛卡包 .tcgpak 路径")
    cli.add_argument(
        "--decks",
        type=Path,
        default=ROOT / "tcg_database/games/riftbound/decks/tournament",
        help="36 套赛事构筑目录",
    )
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB, help="外置卡文向量 .safetensors 路径")
    cli.add_argument("--holdout-dir", type=Path, default=optional_default("e5_holdout").parent, help="E5 留出集目录")
    cli.add_argument("--combo-results", type=Path, help="可选 V5 6 题/残局预评测 JSON 汇总路径")
    cli.add_argument("--ood-lock", type=Path, help="可选 V7 evaluation_lock.json，传入后自动运行 OOD 闭表泛化")
    cli.add_argument("--skip-dims", default="", help="逗号分隔需要跳过的维度名（可选）")
    cli.add_argument("--quick", action="store_true", help="快速冒烟档（少量发牌簇，适合 CPU/开发期体检）")
    cli.add_argument("--num-pairs", type=int, default=36, help="维度 3/5/6 默认配对数（--quick 时自动降至 4）")
    cli.add_argument("--num-envs", type=int, default=16, help="并发环境槽数")
    cli.add_argument("--seed", type=int, default=20261225, help="确定性基础种子")
    cli.add_argument(
        "--compat-load",
        action="store_true",
        help="允许按卡牌 ID 名称兼容加载跨卡包权重（如 wave6 权重在 V136 包上体检）",
    )
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli.add_argument("--bf16", action="store_true")
    cli.add_argument("--out-json", type=Path, required=True, help="体检报告 JSON 输出路径")
    cli.add_argument("--out-md", type=Path, help="可选中文 Markdown 体检摘要输出路径")
    return cli.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """运行 6 维自动化模型体检并输出 JSON 与 Markdown 报告"""
    args = parse_args(argv)
    skip_set = {token.strip() for token in args.skip_dims.split(",") if token.strip()}
    unknown_skips = skip_set - set(ALL_DIMS)
    if unknown_skips:
        raise ValueError(f"unknown scorecard dimensions in --skip-dims: {sorted(unknown_skips)}")

    # 启动前强制校验动作支付规则，阻断 pv0/pv2 静默失配。
    validate_action_rules_match(args.weights, SCORECARD_RULES)
    if args.opponent_weights is not None:
        validate_action_rules_match(args.opponent_weights, SCORECARD_RULES)

    started = time.monotonic()
    device = torch.device(
        "cuda:0" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    use_bf16 = bool(args.bf16 and device.type == "cuda")
    num_pairs = 4 if args.quick else int(args.num_pairs)
    num_envs = min(int(args.num_envs), max(1, 2 * num_pairs))

    ext = bridge(training=False)
    cand_cfg = read_v4_config_from_safetensors(args.weights)
    opp_cfg = read_v4_config_from_safetensors(args.opponent_weights) if args.opponent_weights is not None else None
    extra_pool_kwargs: dict[str, Any] = {}
    if cand_cfg.transition_dim or (opp_cfg is not None and opp_cfg.transition_dim):
        extra_pool_kwargs["enable_transition"] = True
    if cand_cfg.num_syn_bits or (opp_cfg is not None and opp_cfg.num_syn_bits):
        sidecar = arena.resolve_synergy_sidecar(args.pack)
        extra_pool_kwargs["enable_synergy"] = True
        extra_pool_kwargs["synergy_sidecar"] = str(sidecar)

    meta_pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True)
    card_ids = list(meta_pool.card_ids)
    table = load_aligned_card_features(
        card_ids,
        args.embeddings,
        struct_features=meta_pool.card_struct_features(),
        fallback_emb_dim=1024,
    )
    card_ids_sha = compute_card_ids_sha256(card_ids)
    emb_sha = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    model, cand_compat_stats = arena._load_controller(
        args.weights,
        table,
        card_ids=card_ids,
        card_ids_sha256=card_ids_sha,
        embedding_sha256=emb_sha,
        device=device,
        compat_load=bool(args.compat_load),
    )
    opp_model: V4Model | None = None
    opp_compat_stats: dict[str, int] | None = None
    if args.opponent_weights is not None:
        opp_model, opp_compat_stats = arena._load_controller(
            args.opponent_weights,
            table,
            card_ids=card_ids,
            card_ids_sha256=card_ids_sha,
            embedding_sha256=emb_sha,
            device=device,
            compat_load=bool(args.compat_load),
        )

    dimensions: dict[str, Any] = {}

    # 1. 必杀与组合
    if "lethal_combo" in skip_set:
        dimensions["lethal_combo"] = {"skipped": True}
    else:
        dimensions["lethal_combo"] = _evaluate_combo_puzzles(args.combo_results)

    # 2. 交锋反制与暗区安全
    if "tactical_safety" in skip_set:
        dimensions["tactical_safety"] = {"skipped": True}
    else:
        synergy_pool = (
            ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True, **extra_pool_kwargs)
            if cand_cfg.num_syn_bits
            else None
        )
        holdout_res = holdout_mod.evaluate_holdout(model, args.holdout_dir, device, synergy_pool=synergy_pool)
        leakage = hidden_info.check_hidden_zone_zero_leakage(
            ext,
            args.pack,
            args.decks,
            model,
            device,
            enable_synergy=bool(cand_cfg.num_syn_bits),
        )
        dimensions["tactical_safety"] = {
            "holdout_summary": holdout_res["summary"],
            "hidden_zone_zero_leakage": leakage,
        }

    # 3. 闭表 vs 开表韧性
    if "closed_vs_open" in skip_set:
        dimensions["closed_vs_open"] = {"skipped": True}
    else:
        dimensions["closed_vs_open"] = _run_closed_vs_open_check(
            ext,
            pack=args.pack,
            decks=args.decks,
            model=model,
            opponent_model=opp_model,
            num_pairs=num_pairs,
            num_envs=num_envs,
            seed=args.seed,
            device=device,
            use_bf16=use_bf16,
            extra_pool_kwargs=extra_pool_kwargs,
        )

    # 4. OOD 闭表泛化
    if "ood_closed" in skip_set or args.ood_lock is None:
        dimensions["ood_closed"] = {"skipped": True, "reason": "未指定 --ood-lock 或手动跳过"}
    else:
        ood_out = args.out_json.with_name(f"{args.out_json.stem}.ood_closed.json")
        ood_argv = [
            "--lock",
            str(args.ood_lock),
            "--weights",
            str(args.weights),
            "--out-json",
            str(ood_out),
            "--num-envs",
            str(num_envs),
            "--device",
            args.device,
            "--closed-decklist",
        ]
        if args.quick:
            ood_argv.append("--smoke")
        ood_mod.main(ood_argv)
        dimensions["ood_closed"] = json.loads(ood_out.read_text(encoding="utf-8"))

    # 5 & 6. PublicValueHead 校准/塑性 + 起手/先后手/运行健康度
    if "value_calibration_plasticity" in skip_set and "opening_tempo_health" in skip_set:
        dimensions["value_calibration_plasticity"] = {"skipped": True}
        dimensions["opening_tempo_health"] = {"skipped": True}
    else:
        diag_pool = ext.Feat4EnvPool(
            str(args.pack),
            str(args.decks),
            1,
            known_to_viewer=False,
            use_deck_summary=bool(cand_cfg.use_deck_summary or (opp_cfg is not None and opp_cfg.use_deck_summary)),
            **extra_pool_kwargs,
            **SCORECARD_RULES.pool_kwargs(),
        )
        SCORECARD_RULES.check_pool(diag_pool)
        dim5, dim6 = _collect_calibration_and_health_trajectories(
            diag_pool,
            model,
            opp_model,
            num_pairs=num_pairs,
            seed=args.seed + 1009,
            device=device,
            use_bf16=use_bf16,
        )
        dimensions["value_calibration_plasticity"] = (
            {"skipped": True} if "value_calibration_plasticity" in skip_set else dim5
        )
        dimensions["opening_tempo_health"] = {"skipped": True} if "opening_tempo_health" in skip_set else dim6

    gate_verdict = evaluate_scorecard_gates(dimensions, has_transition=bool(cand_cfg.transition_dim))
    compat_stats: dict[str, dict[str, int]] = {}
    if cand_compat_stats is not None:
        compat_stats["candidate"] = cand_compat_stats
    if opp_compat_stats is not None:
        compat_stats["opponent"] = opp_compat_stats

    report: dict[str, Any] = {
        "schema": SCORECARD_SCHEMA,
        "weights": str(args.weights),
        "weights_sha256": compute_file_sha256(args.weights),
        "feature_set": list(cand_cfg.feature_set),
        "value_head_residual_dim": int(cand_cfg.value_head_residual_dim),
        "primary_decode_metric": PRIMARY_DECODE_MODE,
        "action_rules": SCORECARD_RULES.metadata(),
        "compat_load": bool(args.compat_load),
        **({"compat_load_stats": compat_stats} if compat_stats else {}),
        "quick": bool(args.quick),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "dimensions": dimensions,
        "gate_verdict": gate_verdict,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_text = render_scorecard_markdown(report)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text + "\n", encoding="utf-8")
    print(md_text, flush=True)


if __name__ == "__main__":
    main()
