"""独立 Belief 的验证集温度拟合和整局配对留出评测。"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from tcg_ai.common.feat4 import adapt_batch
from tcg_ai.common.training.rollout.trajectory import merge_observations

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tcg_ai.common.models.belief_net import BeliefNet
    from tcg_ai.common.training.rollout.belief_data import BeliefExample


def fit_temperature(scores: Sequence, *, min_temperature: float = 0.05, max_temperature: float = 100.0) -> float:
    """在验证集上最小化两阶段联合 NLL，仅缩放模型残差

    Args:
        scores: 各验证批的教师强制结果，包含物理先验、未缩放残差、目标列及有效步掩码。
        min_temperature: 正温度下界。
        max_temperature: 有限温度上界。

    Returns:
        以逆温度为自变量求解凸目标得到的标量温度。平坦目标保持单位温度。

    Raises:
        ValueError: 边界、有效样本、先验、残差或目标无效。
    """
    if not 0 < min_temperature <= 1 <= max_temperature < math.inf:
        raise ValueError("expected positive finite temperature bounds containing one")
    rows = []
    for s in scores:
        prior, delta = (x[s.valid].detach().double().cpu().numpy() for x in (s.prior, s.delta))
        targets = s.targets[s.valid].detach().cpu().numpy()
        if not len(targets):
            continue
        if np.any((targets < 0) | (targets >= prior.shape[1])):
            raise ValueError("validation target out of bounds")
        legal = np.isfinite(prior)
        if not np.isfinite(prior[np.arange(len(targets)), targets]).all() or not np.isfinite(delta[legal]).all():
            raise ValueError("illegal target or residual")
        if not (legal | np.isneginf(prior)).all():
            raise ValueError("invalid physical prior")
        # 消除整行常数偏移，导数简化为相对所选标签的残差期望。
        rows.append((prior, np.where(legal, delta - delta[np.arange(len(targets)), targets, None], 0.0)))
    if not rows:
        raise ValueError("expected full validation trajectories with at least one decision")

    def derivative(beta):
        result = 0.0
        for prior, relative in rows:
            logits = prior + beta * relative
            mass = np.exp(logits - logits.max(1, keepdims=True))
            result += ((mass * relative).sum(1) / mass.sum(1)).sum()
        return result

    lo, hi = 1 / max_temperature, 1 / min_temperature
    if abs(derivative(1.0)) <= 1e-12:
        return 1.0
    if derivative(lo) >= 0:
        return max_temperature
    if derivative(hi) <= 0:
        return min_temperature
    for _ in range(48):
        mid = (lo + hi) / 2
        if derivative(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 2 / (lo + hi)


def _rank_pairs(y, p):
    # 每个正负对只比较一次，同分折半。按分数聚合后无需构造二次规模的配对矩阵。
    _, group = np.unique(p, return_inverse=True)
    pos = np.bincount(group[y], minlength=len(p))
    neg = np.bincount(group[~y], minlength=len(p))
    wins = float(pos @ (np.cumsum(neg) - 0.5 * neg))
    return wins, int(pos.sum()) * int(neg.sum())


def _ratio(wins, total):
    return wins / total if total else None


def _calibration(y, p, weights=None):
    if weights is None:
        weights = np.ones(len(y), dtype=np.float64)
    n = float(weights.sum())
    if not n:
        return {"brier": None, "ece_10": None}
    bins = np.minimum((p * 10).astype(int), 9)
    errors = np.bincount(bins, weights=(p - y) * weights, minlength=10)
    return {"brier": float(weights @ ((p - y) ** 2) / n), "ece_10": float(abs(errors).sum() / n)}


def _point_summary(y, p):
    wins, pairs = _rank_pairs(y, p)
    return {
        "candidates": len(p),
        "positive": int(y.sum()),
        "pairs": pairs,
        "auc": _ratio(wins, pairs),
        **_calibration(y, p),
    }


def hand_metrics(labels, probabilities, hand_sizes) -> dict:
    """按候选牌种统计整手出现概率的 AUC、Brier 与十箱 ECE

    Args:
        labels: 每个候选牌种在隐藏手牌中是否出现，重复副本仅计一次。
        probabilities: 与标签同序的整手出现概率，禁止以教师强制前缀分数代替。
        hand_sizes: 候选所属帧的隐藏手牌张数。

    Returns:
        总体和各张数指标。正负对另按两端手牌张数是否相同拆解，配对 Brier 和 ECE
        以各端点参与的配对数加权。没有可比正负对时 AUC 为 None。

    Raises:
        ValueError: 输入长度、取值或维度不合法。
    """
    y, p, h = np.asarray(labels), np.asarray(probabilities, dtype=float), np.asarray(hand_sizes)
    if p.ndim != 1 or p.shape != y.shape or y.shape != h.shape or not len(p):
        raise ValueError("expected aligned nonempty vectors")
    if not (np.isin(y, [0, 1]).all() and np.all((p >= 0) & (p <= 1)) and np.all((h >= 0) & (h == np.floor(h)))):
        raise ValueError("invalid binary targets, probabilities or hand sizes")
    y = y.astype(bool)
    same_wins = same_pairs = 0
    group_sizes = {}
    same = np.zeros(len(y), dtype=np.int64)
    for size in np.unique(h):
        mask = h == size
        yh, ph = y[mask], p[mask]
        same[mask] = np.where(yh, (~yh).sum(), yh.sum())
        group_sizes[str(int(size))] = _point_summary(yh, ph)
        wins, pairs = _rank_pairs(yh, ph)
        same_wins += wins
        same_pairs += pairs
    wins, pairs = _rank_pairs(y, p)
    different = np.where(y, (~y).sum(), y.sum()) - same
    return {
        **_point_summary(y, p),
        "by_hand_size": group_sizes,
        "macro_hand_ece_10": float(np.mean([v["ece_10"] for v in group_sizes.values()])),
        "same_hand_size": {"pairs": same_pairs, "auc": _ratio(same_wins, same_pairs), **_calibration(y, p, same)},
        "different_hand_size": {
            "pairs": pairs - same_pairs,
            "auc": _ratio(wins - same_wins, pairs - same_pairs),
            **_calibration(y, p, different),
        },
    }


def _paired(deltas, repeats, seed):
    if not deltas:
        return {"games": 0, "mean": None, "ci95": None}
    values = np.asarray(deltas, dtype=float)
    ci = None
    if len(values) >= 2:
        rng = np.random.default_rng(seed)
        means = np.concatenate(
            [rng.choice(values, (min(256, repeats - i), len(values))).mean(1) for i in range(0, repeats, 256)]
        )
        ci = np.quantile(means, [0.025, 0.975]).tolist()
    return {"games": len(values), "mean": float(values.mean()), "ci95": ci}


def _prior_marginal(spec):
    # 这是仅依赖公开库存的整手超几何基线。含受限槽时与两阶段物理分布的边际不等价。
    inventory = dict(spec.inventory)
    n, h = sum(inventory.values()), spec.hand_size
    return np.array([1 - math.comb(n - inventory[c], h) / math.comb(n, h) for c in spec.card_ids])


@dataclass
class _Frame:
    game_id: str
    source: str
    hand_size: int
    has_concealed: bool
    labels: np.ndarray
    probabilities: dict[str, np.ndarray]
    nll: dict[str, tuple[float, float]]


def _games(rows, repeats, seed):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.game_id].append(row)
    table, deltas, losses = [], [], []
    for key, game in sorted(grouped.items()):
        valid = [r for r in game if r.labels.any() and not r.labels.all()]
        result = {"game_id": key, "frames": len(game), "auc_frames": len(valid)}
        if valid:
            for name in valid[0].probabilities:
                result[name] = float(np.mean([_ratio(*_rank_pairs(r.labels, r.probabilities[name])) for r in valid]))
            diff = result["calibrated"] - result["hypergeom"]
            deltas.append(diff)
            result["delta_auc"] = diff
        delta = np.mean([sum(r.nll["calibrated"]) - sum(r.nll["physical"]) for r in game])
        result["delta_joint_nll"] = float(delta)
        losses.append(delta)
        table.append(result)
    return {
        "per_game": table,
        "mean_per_game_auc": {
            key: float(np.mean([r[key] for r in table if r["auc_frames"]])) if deltas else None
            for key in rows[0].probabilities
        },
        "delta_auc": _paired(deltas, repeats, seed),
        "delta_joint_nll": _paired(losses, repeats, seed),
    }


def _summary(rows, repeats, seed):
    if not rows:
        return {"full_frames": 0, "games": 0}
    y = np.concatenate([r.labels for r in rows])
    sizes = np.repeat([r.hand_size for r in rows], [len(r.labels) for r in rows])
    nll = {}
    for key in rows[0].nll:
        con, hand = np.mean([r.nll[key] for r in rows], axis=0)
        nll[key] = {"con": float(con), "hand": float(hand), "joint": float(con + hand)}
    return {
        "full_frames": len(rows),
        "games": len({r.game_id for r in rows}),
        "concealed_frames": sum(r.has_concealed for r in rows),
        "nll": nll,
        "hand": {
            key: hand_metrics(y, np.concatenate([r.probabilities[key] for r in rows]), sizes)
            for key in rows[0].probabilities
        }
        if len(y)
        else None,
        "within_frame": _games(rows, repeats, seed),
    }


def _encode(model, rows):
    device = next(model.parameters()).device
    public = merge_observations([r.observation for r in rows])
    specs = [r.spec for r in rows]
    return model.encode(adapt_batch(public, device=device), specs), specs


def _truth(rows):
    return [(r.concealed, r.hand) for r in rows]


def _check(rows, split, batch_size, draws):
    if not rows or batch_size < 1 or draws < 1:
        raise ValueError("nonempty data, positive batch size and marginal draw count required")
    if any(r.split != split or r.supervision not in {"full", "visible"} for r in rows):
        raise ValueError(f"expected only {split} rows with explicit supervision")
    if any(r.observation["frames"][0, 2] != 0 for r in rows):
        raise ValueError("unknown decklists require a separate public deck hypothesis")


@torch.inference_mode()
def calibrate_belief(
    model: BeliefNet,
    examples: Sequence[BeliefExample],
    *,
    batch_size: int = 8,
    draws: int = 64,
    seed: int = 0,
) -> dict:
    """仅用验证局拟合温度，再以联合 NLL 和分张数 ECE 选择温度

    Args:
        model: 独立 Belief 网络，选中温度会写回其 temperature。
        examples: 严格留出的验证集，只有全知标签参加选择。
        batch_size: 并行公开根数量。
        draws: 从完整自回归轨迹估计每帧边际的样本数。
        seed: 各候选温度共用的随机种子。

    Returns:
        优化边界内的 NLL 最优点、所有候选的联合 NLL、按手牌数分层的 ECE 和最终温度。

    Raises:
        ValueError: 分区错误、缺少完整标签或参数非法。
    """
    _check(examples, "validation", batch_size, draws)
    model.eval()
    rows = [r for r in examples if r.supervision == "full"]
    if not rows:
        raise ValueError("temperature fitting requires full validation labels")
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    scores = [model.score(*_encode(model, batch), _truth(batch), temperature=1.0) for batch in batches]
    optimum = fit_temperature(scores)
    # 在逆温度空间内插。只在 NLL 不差于未校准的候选中选择，每个手牌张数等权。
    candidates = list(dict.fromkeys([1.0, optimum, 2 / (1 + 1 / optimum)]))
    labels = np.concatenate([np.isin(r.spec.card_ids, r.hand) for r in rows])
    sizes = np.repeat([r.spec.hand_size for r in rows], [len(r.spec.card_ids) for r in rows])
    predictions = {t: [] for t in candidates}
    for i, batch in enumerate(batches):
        memory, specs = _encode(model, batch)
        for t in candidates:
            predictions[t].extend(model.marginals(memory, specs, draws=draws, seed=seed + i, temperature=t))
    stats = []
    for t in candidates:
        nll = float(torch.cat([score.nll(t) for score in scores]).double().mean())
        metrics = hand_metrics(labels, np.concatenate(predictions[t]), sizes)
        ece = metrics["macro_hand_ece_10"]
        stats.append(
            {
                "temperature": t,
                "joint_nll": nll,
                "ece_10": metrics["ece_10"],
                "macro_hand_ece_10": ece,
                "ece_10_by_hand_size": {k: v["ece_10"] for k, v in metrics["by_hand_size"].items()},
                "objective": nll + ece,
            }
        )
    selected = min((r for r in stats if r["joint_nll"] <= stats[0]["joint_nll"]), key=lambda r: r["objective"])
    model.temperature = selected["temperature"]
    return {
        "split": "validation",
        "seed": seed,
        "draws_per_frame": draws,
        "full_frames": len(rows),
        "games": len({r.game_id for r in rows}),
        "nll_optimum_temperature": optimum,
        "candidates": stats,
        "selection": "min(joint_nll + macro_hand_ece_10) subject to joint_nll <= joint_nll(T=1)",
        "temperature": model.temperature,
    }


def _marginals(model, memory, specs, draws, seed):
    raw = model.marginals(memory, specs, draws=draws, seed=seed, temperature=1.0)
    if model.temperature == 1:
        return raw, raw
    return raw, model.marginals(memory, specs, draws=draws, seed=seed, temperature=model.temperature)


def _losses(scores, temperature, rows):
    # 每帧两个阶段分别求和，不平均长度。标签只在似然路径中作为条件。
    logits = scores.prior.double() + scores.delta.double() / temperature
    effective = -logits.log_softmax(-1).gather(-1, scores.targets[..., None]).squeeze(-1)
    values = effective.masked_fill(~scores.valid, 0).cpu().numpy()
    return [
        (float(v[: len(r.concealed)].sum()), float(v[len(r.concealed) :].sum()))
        for r, v in zip(rows, values, strict=True)
    ]


def _visible(model, rows, batch_size, draws, seed):
    # 单视角样本只有已见正例。严禁把剩余候选当负例，或把不完整揭示强行补成联合轨迹。
    hits = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        memory, specs = _encode(model, batch)
        before, after = _marginals(model, memory, specs, draws, seed + i)
        for row, raw, scaled in zip(batch, before, after, strict=True):
            mask = np.isin(row.spec.card_ids, row.revealed)
            if mask.sum() != len(set(row.revealed)):
                raise ValueError("revealed card outside the public candidate inventory")
            hits.extend(zip(_prior_marginal(row.spec)[mask], raw[mask], scaled[mask], strict=True))
    return {
        "frames": len(rows),
        "games": len({r.game_id for r in rows}),
        "positive_events": len(hits),
        "mean_assigned_probability": dict(
            zip(("hypergeom", "uncalibrated", "calibrated"), np.mean(hits, axis=0).tolist(), strict=True)
        )
        if hits
        else None,
    }


@torch.inference_mode()
def evaluate_belief(
    model: BeliefNet,
    examples: Sequence[BeliefExample],
    *,
    batch_size: int = 8,
    draws: int = 64,
    bootstrap: int = 2000,
    seed: int = 0,
) -> dict:
    """用冻结温度在整局留出集比较联合似然、整手边际与帧内每局配对差

    Args:
        model: 已加载权重和温度的独立网络。
        examples: 测试分区的多源样本。
        batch_size: 并行根数量。
        draws: 每根独立完整轨迹数，校准前后使用相同的随机种子。
        bootstrap: 按整局有放回重采样的次数。
        seed: 边际估计与配对检验的随机种子。

    Returns:
        全知样本的分来源、分手牌数指标和单视角可见正例统计。配对区间单位为原始 AUC 差。
        仅一个有效对局时不推断置信区间。

    Raises:
        ValueError: 非测试分区、未知监督类型、标签非法或采样参数错误。
    """
    _check(examples, "test", batch_size, draws)
    if bootstrap < 1:
        raise ValueError("bootstrap repetitions must be positive")
    model.eval()
    frames = []
    rows = [r for r in examples if r.supervision == "full"]
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        memory, specs = _encode(model, batch)
        before, after = _marginals(model, memory, specs, draws, seed + i)
        scores = model.score(memory, specs, _truth(batch))
        raw_losses = _losses(scores, 1.0, batch)
        scaled_losses = _losses(scores, model.temperature, batch)
        for j, row in enumerate(batch):
            ref = row.spec.score(row.concealed, row.hand)
            frames.append(
                _Frame(
                    row.game_id,
                    row.source,
                    row.spec.hand_size,
                    bool(row.concealed),
                    np.isin(row.spec.card_ids, row.hand),
                    {"hypergeom": _prior_marginal(row.spec), "uncalibrated": before[j], "calibrated": after[j]},
                    {
                        "physical": (-ref["log_p_con"], -ref["log_p_hand"]),
                        "uncalibrated": raw_losses[j],
                        "calibrated": scaled_losses[j],
                    },
                )
            )
    sources = sorted({r.source for r in examples})
    return {
        "split": "test",
        "temperature": model.temperature,
        "draws_per_frame": draws,
        "bootstrap_repeats": bootstrap,
        "sampling": "unconditional ancestral draws with matched RNG before and after calibration",
        "delta_auc_unit": "fraction, averaged within frames then within games, paired game bootstrap",
        "nll_unit": "nats per complete frame",
        "seed": seed,
        "overall": _summary(frames, bootstrap, seed),
        "by_opponent": {
            source: _summary([r for r in frames if r.source == source], bootstrap, seed) for source in sources
        },
        "visible_only": {
            source: _visible(
                model,
                [r for r in examples if r.source == source and r.supervision == "visible"],
                batch_size,
                draws,
                seed,
            )
            for source in sources
        },
    }
