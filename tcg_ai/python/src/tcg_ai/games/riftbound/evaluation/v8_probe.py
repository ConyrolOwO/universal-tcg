"""V8.0 读牌上限探针与 V8.1 反事实忠实度验证工具（零泄露整局切分 + CPU 冒烟入口）。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from tcg_ai.common.features.actions import PackedPaths
from tcg_ai.common.features.batch import FEAT4_COLUMNS, WorldBatch, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.cot_v8 import (
    CORE_OPP_THREAT_INDICES,
    NUM_OPP_THREAT_DIMS,
    OPP_THREAT_NAMES,
    BeliefPlanCoTWrapper,
    CoTConfig,
    DiscreteWindowResidual,
    OppReadHead,
    PlanBranchSlot,
    extract_frame_headers,
    extract_public_read_scalars,
)
from tcg_ai.common.models.policy import V4Model

V80_GO_MIN_CORE_AUC = 0.72
V80_GO_MIN_GAIN_VS_BASELINE = 0.05
V81_GO_MIN_PLAN_CHANGE_RATE = 0.30
V81_GO_MIN_ACT_FLIP_RATE = 0.12


@dataclass(frozen=True)
class DimProbeMetric:
    """单个对手威胁维度的探针评估结果

    Attributes:
        name: 威胁维度名称。
        pos_rate: 验证集正例比例。
        baseline_auc: 简单公开标量逻辑回归基线 ROC-AUC。
        probe_auc: 神经 `OppReadHead` 探针 ROC-AUC。
        auc_gain: 探针相对公开标量基线的 AUC 增量。
        baseline_brier: 公开标量基线 Brier 分数。
        probe_brier: 神经探针 Brier 分数。
    """

    name: str
    pos_rate: float
    baseline_auc: float | None
    probe_auc: float | None
    auc_gain: float | None
    baseline_brier: float
    probe_brier: float


@dataclass(frozen=True)
class V80ProbeReport:
    """V8.0 读牌上限探针完整汇报

    Attributes:
        train_games: 训练集整局数量。
        val_games: 验证集整局数量。
        train_frames: 训练集帧数。
        val_frames: 验证集帧数。
        game_split_disjoint: 整局切分是否严格无泄漏。
        per_dim: 全部 10 维的逐维指标。
        core_baseline_auc_mean: 4 维核心指标的标量基线均值 AUC。
        core_probe_auc_mean: 4 维核心指标的神经探针均值 AUC。
        core_auc_gain_mean: 4 维核心指标的平均 AUC 增益。
        passed_go_gate: 是否同时通过 `AUC >= 0.72` 与 `gain >= +0.05` 门禁。
    """

    train_games: int
    val_games: int
    train_frames: int
    val_frames: int
    game_split_disjoint: bool
    per_dim: list[DimProbeMetric]
    core_baseline_auc_mean: float
    core_probe_auc_mean: float
    core_auc_gain_mean: float
    passed_go_gate: bool


@dataclass(frozen=True)
class V81CounterfactualReport:
    """V8.1 反事实忠实度测试报告

    Attributes:
        num_frames: 参与反事实对比的帧数。
        stance_change_rate: 战略姿态或留费桶发生翻转的帧比例。
        plan_change_rate: 条件浅树任一槽位动词或指针发生变化的帧比例。
        stance_or_plan_change_rate: 姿态/留费/浅树任一维度发生变化的并集比例。
        act_flip_rate: 最终动作 `argmax(log_pi_final)` 改选比例。
        act_tv_distance: 高/低威胁条件下动作分布平均总变差距离。
        mean_value_shift: 高威胁相对低威胁的公开胜率均值变化 `P_high - P_low`。
        mean_branch_divergence_low: 低威胁条件下的浅树条件分叉度均值。
        mean_branch_divergence_high: 高威胁条件下的浅树条件分叉度均值。
        passed_go_gate: 是否通过 `stance_or_plan >= 30%` 且 `act_flip >= 12%` 忠实度红线。
    """

    num_frames: int
    stance_change_rate: float
    plan_change_rate: float
    stance_or_plan_change_rate: float
    act_flip_rate: float
    act_tv_distance: float
    mean_value_shift: float
    mean_branch_divergence_low: float
    mean_branch_divergence_high: float
    passed_go_gate: bool


def split_games_no_leakage(
    game_ids: Sequence[Any],
    *,
    val_ratio: float = 0.2,
    seed: int = 20261225,
) -> tuple[np.ndarray, np.ndarray]:
    """按整局唯一标识执行 80/20 切分并硬断言训练与验证对局严格互斥

    Args:
        game_ids: 每帧所属的对局唯一标识（如 `(seed, deck_pair)` 或字符串）。
        val_ratio: 验证集局数占比，必须在 `(0, 1)` 之间。
        seed: 确定性切分随机种子。

    Returns:
        `(train_indices, val_indices)` 一维整数帧下标数组。

    Raises:
        ValueError: 验证比例越界、对局总数不足 2 局或切分结果出现空集。
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must lie strictly inside (0, 1)")
    n = len(game_ids)
    if n < 2:
        raise ValueError("at least 2 frames from 2 distinct games are required")
    unique_games = list(dict.fromkeys(game_ids))
    if len(unique_games) < 2:
        raise ValueError("whole-game split requires at least 2 distinct game_ids")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_games))
    n_val = max(1, min(len(unique_games) - 1, int(round(len(unique_games) * val_ratio))))
    val_set = {unique_games[int(i)] for i in perm[:n_val]}
    train_set = {unique_games[int(i)] for i in perm[n_val:]}
    if not train_set.isdisjoint(val_set):
        raise ValueError("game split leakage detected between train and val")

    train_idx = np.array([i for i, gid in enumerate(game_ids) if gid in train_set], dtype=np.int64)
    val_idx = np.array([i for i, gid in enumerate(game_ids) if gid in val_set], dtype=np.int64)
    if not len(train_idx) or not len(val_idx):
        raise ValueError("empty train or val split after whole-game partitioning")
    return train_idx, val_idx


def compute_binary_auc(labels: np.ndarray, probs: np.ndarray) -> float | None:
    """基于平均秩次（Mann-Whitney U）精确计算二分类 ROC-AUC

    Args:
        labels: 二值标签数组（0 或 1）。
        probs: 预测概率或分数数组。

    Returns:
        ROC-AUC 标量；若全为正例或全为负例则返回 `None`。
    """
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if y.shape != p.shape or not len(y):
        raise ValueError("labels and probs must be nonempty arrays of identical shape")
    pos = y > 0.5
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(sorted_p):
        j = i + 1
        while j < len(sorted_p) and sorted_p[j] == sorted_p[i]:
            j += 1
        # 并列分数取 1-based 平均秩。
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_pos = float(ranks[pos].sum())
    return (rank_sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


def compute_brier(labels: np.ndarray, probs: np.ndarray) -> float:
    """计算二分类概率预测的均方误差（Brier Score）

    Args:
        labels: 二值标签数组（0 或 1）。
        probs: 预测概率数组。

    Returns:
        Brier 分数标量。
    """
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    return float(np.mean((p - y) ** 2))


def fit_public_scalar_baseline(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    *,
    steps: int = 250,
    lr: float = 0.2,
    l2: float = 1e-3,
    seed: int = 0,
) -> np.ndarray:
    """在 12 维纯公开标量特征上训练 L2 正则多标签逻辑回归基线

    Args:
        train_x: 训练集公开标量 `[N_tr, F]`。
        train_y: 训练集 10 维二值标签 `[N_tr, D]`。
        val_x: 验证集公开标量 `[N_val, F]`。
        steps: 优化迭代步数。
        lr: Adam 学习率。
        l2: 权重衰减强度。
        seed: 确定性初始化种子。

    Returns:
        验证集预测概率 `[N_val, D]`。
    """
    mean = train_x.mean(axis=0, keepdims=True)
    std = np.where(train_x.std(axis=0, keepdims=True) > 1e-6, train_x.std(axis=0, keepdims=True), 1.0)
    x_tr = torch.as_tensor((train_x - mean) / std, dtype=torch.float32)
    y_tr = torch.as_tensor(train_y, dtype=torch.float32)
    x_va = torch.as_tensor((val_x - mean) / std, dtype=torch.float32)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        linear = torch.nn.Linear(x_tr.size(1), y_tr.size(1))
        torch.nn.init.zeros_(linear.weight)
        torch.nn.init.zeros_(linear.bias)

    opt = torch.optim.AdamW(linear.parameters(), lr=lr, weight_decay=l2)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(linear(x_tr), y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        return linear(x_va).sigmoid().cpu().numpy()


def evaluate_v80_probe(
    h_all: Tensor,
    valid_all: Tensor,
    global_rows_all: Tensor,
    player_rows_all: Tensor,
    targets_all: Tensor | np.ndarray,
    game_ids: Sequence[Any],
    model_config: V4ModelConfig,
    *,
    val_ratio: float = 0.2,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 5e-4,
    use_window_residual: bool = True,
    seed: int = 20261225,
) -> tuple[V80ProbeReport, OppReadHead]:
    """执行 V8.0 冻结主干读牌探针并与纯公开标量基线做同划分对比

    Args:
        h_all: 冻结底座编码得到的公开表征 `[M, N, D]`。
        valid_all: 有效节点掩码 `[M, N]`。
        global_rows_all: 原帧序公开全局头 `[M, 19]`。
        player_rows_all: 原帧序公开双方玩家头 `[M, 2, 33]`。
        targets_all: 10 维对手威胁二值真值 `[M, 10]`。
        game_ids: 每帧所属整局唯一标识，长度 `M`。
        model_config: 底座配置（决定 `d_model` 与 `nhead`）。
        val_ratio: 验证集对局占比。
        epochs: 探针头训练轮数。
        batch_size: 小批大小。
        lr: 探针头独立高学习率。
        use_window_residual: 是否叠装 `DiscreteWindowResidual` 补盲模块。
        seed: 随机种子。

    Returns:
        `(V80ProbeReport, trained_opp_read_head)`。

    Raises:
        ValueError: 输入张量行数或威胁维度不匹配。
    """
    m = h_all.size(0)
    y_np = np.asarray(targets_all, dtype=np.float32)
    if y_np.shape != (m, NUM_OPP_THREAT_DIMS):
        raise ValueError(f"targets_all shape {y_np.shape} != ({m}, {NUM_OPP_THREAT_DIMS})")
    train_idx, val_idx = split_games_no_leakage(game_ids, val_ratio=val_ratio, seed=seed)
    train_games = {game_ids[int(i)] for i in train_idx}
    val_games = {game_ids[int(i)] for i in val_idx}
    disjoint = train_games.isdisjoint(val_games)
    if not disjoint:
        raise ValueError("train and val games overlap")

    # 1. 纯公开标量基线。
    scalars = extract_public_read_scalars(global_rows_all, player_rows_all).detach().cpu().numpy()
    base_probs = fit_public_scalar_baseline(scalars[train_idx], y_np[train_idx], scalars[val_idx], seed=seed)

    # 2. 冻结主干表征上的 OppReadHead 探针训练。
    device = h_all.device
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = OppReadHead(model_config, NUM_OPP_THREAT_DIMS).to(device)
        win_res = DiscreteWindowResidual(model_config.d_model).to(device) if use_window_residual else None

    params = list(head.parameters()) + (list(win_res.parameters()) if win_res is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    y_tensor = torch.as_tensor(y_np, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)

    head.train()
    if win_res is not None:
        win_res.train()
    for _ in range(epochs):
        order = rng.permutation(train_idx)
        for start in range(0, len(order), batch_size):
            idx = torch.as_tensor(order[start : start + batch_size], dtype=torch.long, device=device)
            h_sub = h_all.index_select(0, idx).detach()
            if win_res is not None:
                h_sub = win_res(h_sub, global_rows_all.index_select(0, idx))
            logits, _ = head(h_sub, valid_all.index_select(0, idx))
            loss = F.binary_cross_entropy_with_logits(logits, y_tensor.index_select(0, idx))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    head.eval()
    if win_res is not None:
        win_res.eval()
    val_t = torch.as_tensor(val_idx, dtype=torch.long, device=device)
    with torch.no_grad():
        h_val = h_all.index_select(0, val_t).detach()
        if win_res is not None:
            h_val = win_res(h_val, global_rows_all.index_select(0, val_t))
        probe_probs = head(h_val, valid_all.index_select(0, val_t))[0].sigmoid().cpu().numpy()

    y_val = y_np[val_idx]
    per_dim: list[DimProbeMetric] = []
    for col, name in enumerate(OPP_THREAT_NAMES):
        b_auc = compute_binary_auc(y_val[:, col], base_probs[:, col])
        p_auc = compute_binary_auc(y_val[:, col], probe_probs[:, col])
        gain = (p_auc - b_auc) if (b_auc is not None and p_auc is not None) else None
        per_dim.append(
            DimProbeMetric(
                name=name,
                pos_rate=float(y_val[:, col].mean()),
                baseline_auc=b_auc,
                probe_auc=p_auc,
                auc_gain=gain,
                baseline_brier=compute_brier(y_val[:, col], base_probs[:, col]),
                probe_brier=compute_brier(y_val[:, col], probe_probs[:, col]),
            )
        )

    core_base = [per_dim[i].baseline_auc for i in CORE_OPP_THREAT_INDICES if per_dim[i].baseline_auc is not None]
    core_probe = [per_dim[i].probe_auc for i in CORE_OPP_THREAT_INDICES if per_dim[i].probe_auc is not None]
    core_gains = [per_dim[i].auc_gain for i in CORE_OPP_THREAT_INDICES if per_dim[i].auc_gain is not None]
    core_base_mean = float(np.mean(core_base)) if core_base else 0.0
    core_probe_mean = float(np.mean(core_probe)) if core_probe else 0.0
    core_gain_mean = float(np.mean(core_gains)) if core_gains else 0.0
    passed = bool(
        core_probe
        and len(core_probe) == len(CORE_OPP_THREAT_INDICES)
        and core_probe_mean >= V80_GO_MIN_CORE_AUC
        and core_gain_mean >= V80_GO_MIN_GAIN_VS_BASELINE
    )
    report = V80ProbeReport(
        train_games=len(train_games),
        val_games=len(val_games),
        train_frames=len(train_idx),
        val_frames=len(val_idx),
        game_split_disjoint=disjoint,
        per_dim=per_dim,
        core_baseline_auc_mean=core_base_mean,
        core_probe_auc_mean=core_probe_mean,
        core_auc_gain_mean=core_gain_mean,
        passed_go_gate=passed,
    )
    return report, head


@torch.no_grad()
def evaluate_counterfactual_faithfulness(
    wrapper: BeliefPlanCoTWrapper,
    batch: WorldBatch,
    sequences: PackedPaths,
    frame_offsets: np.ndarray,
    masks: PackedPaths,
    *,
    transition_feat: Tensor | np.ndarray | None = None,
    trans_valid: Tensor | np.ndarray | None = None,
    low_threat: Tensor | None = None,
    high_threat: Tensor | None = None,
    force_gate: bool = True,
) -> V81CounterfactualReport:
    """执行 V8.1 反事实读牌干预测试，检验思维链是否真实驱动规划与动作改选

    Args:
        wrapper: 待评测的 `BeliefPlanCoTWrapper`。
        batch: 公开世界批次。
        sequences: 合法候选路径 CSR。
        frame_offsets: 帧到路径边界 `[B + 1]`。
        masks: 逐符号合法掩码 CSR。
        transition_feat: 可选 `trans28.v1` 特征 `[K, 28]`。
        trans_valid: 可选 `trans28.v1` 有效掩码 `[B]`。
        low_threat: 可选低威胁覆写向量 `[10]` 或 `[B, 10]`，默认全 0。
        high_threat: 可选高威胁覆写向量 `[10]` 或 `[B, 10]`，默认全 1。
        force_gate: 是否强制展开全批门控，默认 `True`；为 `False` 时仅统计激活帧。

    Returns:
        包含姿态/规划变化率、动作改选率、TV 距离与 Go 门禁结论的 `V81CounterfactualReport`。
    """
    wrapper.eval()
    b = batch.valid.size(0)
    device = batch.valid.device

    def _expand(vec: Tensor | None, fill: float) -> Tensor:
        if vec is None:
            return torch.full((b, NUM_OPP_THREAT_DIMS), fill, dtype=torch.float32, device=device)
        t = torch.as_tensor(vec, dtype=torch.float32, device=device)
        if t.ndim == 1:
            return t.unsqueeze(0).expand(b, -1).clone()
        return t

    lo = _expand(low_threat, 0.0)
    hi = _expand(high_threat, 1.0)
    out_lo = wrapper(
        batch,
        sequences=sequences,
        frame_offsets=frame_offsets,
        masks=masks,
        transition_feat=transition_feat,
        trans_valid=trans_valid,
        override_opp_read=lo,
        force_gate=force_gate,
    )
    out_hi = wrapper(
        batch,
        sequences=sequences,
        frame_offsets=frame_offsets,
        masks=masks,
        transition_feat=transition_feat,
        trans_valid=trans_valid,
        override_opp_read=hi,
        force_gate=force_gate,
    )
    active_idx = torch.nonzero(out_lo.gate.active, as_tuple=False).squeeze(-1)
    n_eval = int(active_idx.numel())
    if n_eval == 0:
        return V81CounterfactualReport(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    s_changed = (
        (out_lo.stance_logits.argmax(-1) != out_hi.stance_logits.argmax(-1))
        | (out_lo.reserve_logits.argmax(-1) != out_hi.reserve_logits.argmax(-1))
    ).index_select(0, active_idx)
    p_changed = (
        (out_lo.plan.pred_verbs != out_hi.plan.pred_verbs).any(dim=-1)
        | (out_lo.plan.pred_ptrs != out_hi.plan.pred_ptrs).any(dim=-1)
    ).index_select(0, active_idx)
    sp_changed = s_changed | p_changed

    assert out_lo.log_pi_final is not None and out_hi.log_pi_final is not None
    offsets = np.asarray(frame_offsets, dtype=np.int64)
    p_lo = out_lo.log_pi_final.float().exp().cpu().numpy()
    p_hi = out_hi.log_pi_final.float().exp().cpu().numpy()
    act_flips = 0
    tv_sum = 0.0
    for idx in active_idx.cpu().tolist():
        a, z = int(offsets[idx]), int(offsets[idx + 1])
        if z <= a:
            continue
        seg_lo = p_lo[a:z]
        seg_hi = p_hi[a:z]
        if int(np.argmax(seg_lo)) != int(np.argmax(seg_hi)):
            act_flips += 1
        tv_sum += float(0.5 * np.abs(seg_hi - seg_lo).sum())

    stance_rate = float(s_changed.float().mean().item())
    plan_rate = float(p_changed.float().mean().item())
    sp_rate = float(sp_changed.float().mean().item())
    act_rate = act_flips / float(n_eval)
    tv_mean = tv_sum / float(n_eval)
    v_shift = float(
        (out_hi.v_pub_logit_final.float().sigmoid() - out_lo.v_pub_logit_final.float().sigmoid())
        .index_select(0, active_idx)
        .mean()
        .item()
    )
    div_lo = float(out_lo.plan.branch_divergence.index_select(0, active_idx).mean().item())
    div_hi = float(out_hi.plan.branch_divergence.index_select(0, active_idx).mean().item())
    passed = (sp_rate >= V81_GO_MIN_PLAN_CHANGE_RATE) and (act_rate >= V81_GO_MIN_ACT_FLIP_RATE)
    return V81CounterfactualReport(
        num_frames=n_eval,
        stance_change_rate=stance_rate,
        plan_change_rate=plan_rate,
        stance_or_plan_change_rate=sp_rate,
        act_flip_rate=act_rate,
        act_tv_distance=tv_mean,
        mean_value_shift=v_shift,
        mean_branch_divergence_low=div_lo,
        mean_branch_divergence_high=div_hi,
        passed_go_gate=passed,
    )


def _synthetic_smoke_obs_and_actions(
    num_games: int = 20,
    frames_per_game: int = 4,
    seed: int = 20261225,
) -> tuple[dict[str, Any], PackedPaths, np.ndarray, PackedPaths, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """构造带真实隐藏实体信号与交锋/主阶段混合帧的纯 CPU 合成验证集"""
    rng = np.random.default_rng(seed)
    n_frames = num_games * frames_per_game
    n_tok = 10
    bucket = 64

    glob = np.zeros((n_frames, 19), dtype=np.int64)
    players = np.zeros((2 * n_frames, 33), dtype=np.int64)
    headers = np.zeros((n_frames * n_tok, 5), dtype=np.int64)
    entities = np.zeros((n_frames * n_tok, 39), dtype=np.int64)
    entities[:, [11, 16, 21, 22, 23, 27, 28, 30, 31, 32, 35, 36, 37]] = -1
    entities[:, 38] = 1
    rel = np.zeros(n_frames * n_tok * n_tok, dtype=np.uint16)
    pages = np.zeros((n_frames, 4), dtype=np.uint64)
    page_keys = np.zeros((n_frames * n_tok, 4), dtype=np.uint64)
    frames = np.zeros((n_frames, 10), dtype=np.uint64)

    targets = np.zeros((n_frames, NUM_OPP_THREAT_DIMS), dtype=np.float32)
    game_ids: list[str] = []

    seq_syms: list[list[int]] = []
    seq_offs = [0]
    mask_syms: list[list[int]] = []
    mask_offs = [0]
    frame_offs = [0]
    trans_rows: list[np.ndarray] = []
    trans_valid = np.ones(n_frames, dtype=np.bool_)

    for f in range(n_frames):
        gid = f // frames_per_game
        game_ids.append(f"smoke_game_{gid:03d}")
        is_showdown = (f % 2) == 0
        opp_res = int(rng.integers(1, 6))
        opp_hand = int(rng.integers(1, 5))
        # 对手公开盖牌槽位与真实陷阱独立（模拟真实局中刚盖/诱饵 vs 真实高危陷阱），
        # 使单纯 12 维公开标量基线无法线性读穿，而世界图实体/历史线索可被神经探针识别。
        opp_concealed_vis = int(rng.integers(0, 2))
        latent_trap = int(rng.integers(0, 2))
        latent_tempo = int(rng.integers(0, 2))

        glob[f, 0] = 3 + (f % 6)
        glob[f, 1] = 1
        glob[f, 2] = 0 if is_showdown else 1
        glob[f, 3] = 1
        glob[f, 4] = 5
        glob[f, 5] = 1 if is_showdown else 0
        glob[f, 6] = 1 if is_showdown else 0
        glob[f, 8] = 3 if is_showdown else -1
        glob[f, 9] = 1 if is_showdown else -1
        glob[f, 10] = 1 if is_showdown else -1
        glob[f, 18] = 1 if is_showdown else 0

        players[2 * f, :13] = [1, 5, 8, 3 - (f % 2), 0, 0, 5, 4, 4, 0, 25, 2, 0]
        players[2 * f + 1, :13] = [0, 5, 8, 3 - (f % 2), 0, 0, 5, opp_res, opp_hand, opp_hand, 24, 3, opp_concealed_vis]

        t0 = f * n_tok
        headers[t0 : t0 + 3] = [[0, 6, 0, 0, -1], [1, 6, 0, 0, -1], [1, 6, 0, 0, -1]]
        headers[t0 + 3] = [4, 5, 0, 0, 1]  # Battlefield
        # 实体卡槽编码公开可读的构筑/历史信号，供神经编码器提取超越标量基线的威胁信号。
        card_base = 2 + 4 * latent_trap + 2 * latent_tempo
        for k in range(4, n_tok):
            headers[t0 + k] = [10, 0, 0, 0, (card_base + k) % 14]
            entities[t0 + k, 0] = 2 + 4 * latent_trap + 2 * latent_tempo
            entities[t0 + k, 8] = int(k < 7)
            entities[t0 + k, 13] = int(k == 9 and opp_concealed_vis == 1)

        pages[f] = [f, t0, n_tok, bucket]
        for k in range(n_tok):
            page_keys[t0 + k] = [0, f + 1, k, 1]
        frames[f] = [0, f + 1, 1, t0, n_tok, n_tok, bucket, f * n_tok * n_tok, f, 1]

        # 生成与实体/历史状态强相关、与单纯标量弱相关的 10 维威胁标签。
        p_react = float(latent_trap == 1)
        p_conc = float((latent_trap == 1) ^ (latent_tempo == 1))
        p_resp = float(latent_trap == 1 or (opp_res >= 4 and latent_tempo == 1))
        p_disr = float(latent_tempo == 1)
        targets[f] = [
            p_react,
            float(is_showdown and latent_tempo == 1),
            p_conc,
            p_disr,
            float(latent_trap == 1 and opp_res >= 2),
            float(latent_tempo == 1 and opp_res >= 3),
            p_resp,
            float(latent_trap == 1 and opp_concealed_vis == 1),
            p_disr,
            float(latent_tempo == 1),
        ]

        # 每帧 3 条合法候选：[Pass/EndTurn, Play(ptr=4), Move(ptr=5)]。
        first_verb = 1 if is_showdown else 2
        cand_paths = [
            [[0, first_verb, 0, 0], [0, 0, 0, 0]],
            [[0, 5, 0, 0], [1, 4, 0, f + 1], [0, 0, 0, 0]],
            [[0, 10, 0, 0], [1, 5, 0, f + 1], [0, 0, 0, 0]],
        ]
        step0_mask = [[0, first_verb, 0, 0], [0, 5, 0, 0], [0, 10, 0, 0]]
        for idx_c, path in enumerate(cand_paths):
            seq_syms.extend(path)
            seq_offs.append(len(seq_syms))
            for pos, sym in enumerate(path):
                allowed = step0_mask if pos == 0 else [sym]
                mask_syms.extend(allowed)
                mask_offs.append(len(mask_syms))
            t_row = np.zeros(28, dtype=np.float32)
            t_row[6] = 0.1 * (idx_c - 1)
            t_row[17] = 0.5 if idx_c == 2 else 0.0
            t_row[23] = 1.0
            trans_rows.append(t_row)
        frame_offs.append(len(seq_offs) - 1)

    unsigned = {"frames", "pages", "page_keys", "bucket_counts"}
    obs: dict[str, Any] = {
        key: np.empty((0, len(cols)), dtype=np.uint64 if key in unsigned else np.int64)
        for key, cols in FEAT4_COLUMNS.items()
        if key != "symbols"
    }
    obs.update(
        {
            "abi": "feat4",
            "frames": frames,
            "bucket_counts": np.array([[bucket, n_frames]], dtype=np.uint64),
            "global": glob,
            "global_player": players,
            "token_header": headers,
            "entity_dyn": entities,
            "rel_bitmask_u16": rel,
            "pages": pages,
            "page_keys": page_keys,
        }
    )
    sequences: PackedPaths = {
        "symbols": np.asarray(seq_syms, dtype=np.uint64),
        "offsets": np.asarray(seq_offs, dtype=np.uint64),
    }
    masks: PackedPaths = {
        "symbols": np.asarray(mask_syms, dtype=np.uint64),
        "offsets": np.asarray(mask_offs, dtype=np.uint64),
    }
    return (
        obs,
        sequences,
        np.asarray(frame_offs, dtype=np.int64),
        masks,
        np.stack(trans_rows, axis=0),
        trans_valid,
        targets,
        game_ids,
    )


def run_smoke_probe(*, seed: int = 20261225) -> dict[str, Any]:
    """运行纯 CPU 离线合成验证：完整演练 V8.0 读牌探针与 V8.1 反事实忠实度流程

    Args:
        seed: 确定性验证种子。

    Returns:
        包含 `v80_probe` 与 `v81_counterfactual` 完整指标的 JSON 友好字典。
    """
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
    base_model = V4Model(cfg, table).eval()
    wrapper = BeliefPlanCoTWrapper(base_model, CoTConfig(plan_layers=2, rerank_hidden_dim=64, value_hidden_dim=64))

    obs, seqs, f_offs, masks, trans_feat, trans_valid, targets, game_ids = _synthetic_smoke_obs_and_actions(seed=seed)
    world_batch = adapt_batch(obs, device=torch.device("cpu"), config=cfg)

    with torch.no_grad():
        encoded = base_model.encode(world_batch)
        g_rows, p_rows = extract_frame_headers(world_batch)

    v80_report, trained_head = evaluate_v80_probe(
        encoded.h,
        encoded.valid,
        g_rows,
        p_rows,
        targets,
        game_ids,
        cfg,
        epochs=60,
        batch_size=32,
        lr=3e-3,
        seed=seed,
    )

    # 载入训练好的读牌头并执行极短 CPU 反事实微调（低危偏进攻、高危偏防守/留费），
    # 完整验证从 V8.1 梯度训练到反事实忠实度门禁的端到端闭环。
    wrapper.opp_read.load_state_dict(trained_head.state_dict())
    b_frames = world_batch.valid.size(0)
    n_cands = int(f_offs[-1])
    low_act_tgt = torch.zeros(n_cands, dtype=torch.float32)
    high_act_tgt = torch.zeros(n_cands, dtype=torch.float32)
    for i in range(b_frames):
        a = int(f_offs[i])
        low_act_tgt[a + 2] = 1.0  # 低威胁走主动推进（Move）
        high_act_tgt[a] = 1.0  # 高威胁走防守/让过（Pass/EndTurn）
    low_read = torch.zeros((b_frames, NUM_OPP_THREAT_DIMS), dtype=torch.float32)
    high_read = torch.ones((b_frames, NUM_OPP_THREAT_DIMS), dtype=torch.float32)

    wrapper.train()
    wrapper.base_model.eval()
    opt = torch.optim.AdamW(wrapper.cot_parameters(), lr=2e-2)
    for _ in range(25):
        opt.zero_grad(set_to_none=True)
        out_lo = wrapper(
            world_batch,
            sequences=seqs,
            frame_offsets=f_offs,
            masks=masks,
            transition_feat=trans_feat,
            trans_valid=trans_valid,
            override_opp_read=low_read,
            force_gate=True,
            detach_base_for_cot=True,
        )
        out_hi = wrapper(
            world_batch,
            sequences=seqs,
            frame_offsets=f_offs,
            masks=masks,
            transition_feat=trans_feat,
            trans_valid=trans_valid,
            override_opp_read=high_read,
            force_gate=True,
            detach_base_for_cot=True,
        )
        assert out_lo.log_pi_final is not None and out_hi.log_pi_final is not None
        loss_lo = (
            -(low_act_tgt * out_lo.log_pi_final).sum() / b_frames
            + F.cross_entropy(out_lo.stance_logits, torch.full((b_frames,), 1, dtype=torch.long))
            + F.binary_cross_entropy_with_logits(out_lo.v_pub_logit_final, torch.full((b_frames,), 0.75))
        )
        loss_hi = (
            -(high_act_tgt * out_hi.log_pi_final).sum() / b_frames
            + F.cross_entropy(out_hi.stance_logits, torch.full((b_frames,), 3, dtype=torch.long))
            + F.binary_cross_entropy_with_logits(out_hi.v_pub_logit_final, torch.full((b_frames,), 0.25))
        )
        (loss_lo + loss_hi).backward()
        opt.step()

    wrapper.eval()
    v81_report = evaluate_counterfactual_faithfulness(
        wrapper,
        world_batch,
        seqs,
        f_offs,
        masks,
        transition_feat=trans_feat,
        trans_valid=trans_valid,
        force_gate=True,
    )
    return {
        "mode": "smoke_cpu_synthetic",
        "v80_probe": asdict(v80_report),
        "v81_counterfactual": asdict(v81_report),
        "plan_slots": [slot.name for slot in PlanBranchSlot],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """V8.0 / V8.1 探针与忠实度命令行入口

    Args:
        argv: 可选命令行参数列表。

    Returns:
        进程退出码（0 表示正常完成）。
    """
    parser = argparse.ArgumentParser(description="V8.0 读牌上限探针与 V8.1 反事实忠实度测试器")
    parser.add_argument("--smoke", action="store_true", help="运行纯 CPU 离线合成冒烟验证")
    parser.add_argument("--seed", type=int, default=20261225, help="随机种子")
    parser.add_argument("--output", type=str, default="", help="可选 JSON 输出文件路径")
    args = parser.parse_args(argv)

    if not args.smoke:
        parser.error(
            "当前离线基建入口请传入 --smoke，或从评测脚本直接调用 "
            "evaluate_v80_probe / evaluate_counterfactual_faithfulness"
        )

    result = run_smoke_probe(seed=args.seed)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
