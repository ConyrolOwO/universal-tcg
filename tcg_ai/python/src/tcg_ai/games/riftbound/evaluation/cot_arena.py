"""V8.5 / V8.6 结构化思维链 `log_pi_final` 真实竞技场与 7 臂消融评测器（Arm A–G）

本模块严格落实技术评审要求，将 CoT 验收与真实博弈胜率、等推理延迟及双侧响应质量对齐：
1. **7 臂消融矩阵与 4 组关键裁决差分（A / B / C / D / E / F / G）**：
   - Arm A：冻结底座 `V4Model`（无旁路）
   - Arm B：等参数量 `plain_residual` + 常规 SFT 教师
   - Arm C：`read_rerank`（读牌 + 重排）
   - Arm D：`read_stance_rerank`（读牌 + 姿态留费 + 重排）
   - Arm E：`full_tree` 完整树形双分支 CoT + 常规 SFT 教师
   - Arm F：`full_tree` 完整树形双分支 CoT + V8.6 零融合搜索教师
   - Arm G：等参数量 `plain_residual` + **与 Arm F 相同 V8.6 搜索教师**
   - 自动输出 **`E vs B`**、**`F vs E`**、**`G vs B`** 及决定是否合入主网的 **`F vs G`** 四组差分报告！
2. **真实 `log_pi_final` 落子竞技场 + 延迟分位（p50 / mean / p95）+ 等延迟对照**：
   - 使用 `leaf_greedy` + `pv2 + suppress + fold` 与冻结底座执行同发牌双席交换配对赛，
     支持 `V136 36 套` 与 `Batch 11 36 套 OOD` 并列汇报；
   - 强制输出真实门控开启率（`gate_active_rate`）、单步延迟 `p50 / mean / p95 (ms)`、
     等推理延迟对照档（`equal_latency_comparison`）、配对簇 Bootstrap 95% CI、Wilson 95% CI、
     `ΔR-Elo`、四场景拆解（`showdown / chain / match_point_defense / combo_decks`）与
     `action_diff_rate / branch_root_legal_rate`；
3. **双侧 E5.1 正确/错误改招直测与反单边 `Pass` 偏置守卫**：
   - 分列报告 **`chain_positive_react_acc`**（积极反制 `0/6`）与 **`response_restraint_pass_acc`**
     （克制让过，单独拆列 `holdout` 独立冻结留出难题）；
   - 内置 `pass_bias_guard_ok` 红线告警：若出现「拉高克制 `Pass` 但牺牲积极反制」立即报错拦截！
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

import tcg_ai.common.evaluation.arena as arena_mod
import tcg_ai.common.evaluation.holdout as holdout_mod
from tcg_ai.common.checkpoint.weights import (
    build_v4_model_from_safetensors,
    load_v4_inference_safetensors_compat,
    read_v4_config_from_safetensors,
)
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_PACK
from tcg_ai.common.feat4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.batch import FEAT4_COLUMNS
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.models.cot_v8 import (
    BeliefPlanCoTWrapper,
    CoTConfig,
    CriticalFrameGate,
    GateConfig,
    PlanBranchSlot,
    map_wire_verb_to_plan_verb,
)
from tcg_ai.common.models.decoder import beam_search
from tcg_ai.common.training.cot_trainer import load_cot_adapter
from tcg_ai.common.training.learner.chain_supervision import _load_obs_npz
from tcg_ai.common.training.runtime import DEFAULT_EMB, bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths

#: CoT 竞技场报告 Schema 标识。
COT_ARENA_SCHEMA = "riftbound.cot_arena.v2"
#: 支持的消融构型（与 `#161` / `#164` 严格同名）。
SUPPORTED_ABLATION_MODES: tuple[str, ...] = (
    "full_tree",
    "read_rerank",
    "read_stance_rerank",
    "plain_residual",
)
#: 正式 7 臂消融标准定义（A–G）。
SEVEN_ARM_SPECS: dict[str, dict[str, str]] = {
    "A": {"name": "base_frozen", "ablation_mode": "base_only", "teacher": "none"},
    "B": {"name": "plain_residual_sft", "ablation_mode": "plain_residual", "teacher": "sft"},
    "C": {"name": "read_rerank_sft", "ablation_mode": "read_rerank", "teacher": "sft"},
    "D": {"name": "read_stance_rerank_sft", "ablation_mode": "read_stance_rerank", "teacher": "sft"},
    "E": {"name": "full_tree_sft", "ablation_mode": "full_tree", "teacher": "sft"},
    "F": {"name": "full_tree_search_teacher", "ablation_mode": "full_tree", "teacher": "v86_search"},
    "G": {"name": "plain_residual_search_teacher", "ablation_mode": "plain_residual", "teacher": "v86_search"},
}
#: 7 臂消融强制输出的 4 组关键裁决差分（`(cand_arm, ref_arm, description_zh)`）。
KEY_ABLATION_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("E", "B", "常规 SFT 下 CoT 结构相对等参残差增益（E vs B）"),
    ("F", "E", "完整树形 CoT 上 V8.6 搜索教师相对 SFT 增益（F vs E）"),
    ("G", "B", "等参残差上 V8.6 搜索教师相对 SFT 增益（G vs B）"),
    ("F", "G", "同源 V8.6 搜索教师下 CoT 结构相对等参残差独立增益——主网合入终极裁决（F vs G）"),
)
#: 分场景统计固定桶顺序。
SCENARIO_KEYS: tuple[str, ...] = (
    "showdown",
    "chain",
    "match_point_defense",
    "combo_decks",
)
#: 组合技构筑关键词。
DEFAULT_COMBO_KEYWORDS: tuple[str, ...] = (
    "irelia",
    "kennen",
    "riven",
    "ahri",
    "yasuo",
    "ezreal",
    "annie",
    "kaisa",
    "kai-sa",
    "combo",
)

_G_TURN = FEAT4_COLUMNS["global"].index("turn")
_G_WINDOW_TYPE = FEAT4_COLUMNS["global"].index("window_type")
_G_CHAIN_LEN = FEAT4_COLUMNS["global"].index("chain_len")
_G_SHOWDOWN_SITE = FEAT4_COLUMNS["global"].index("showdown_site")
_G_IS_CHAIN_WINDOW = FEAT4_COLUMNS["global"].index("is_chain_window")
_P_DIST_TO_WIN = FEAT4_COLUMNS["global_player"].index("distance_to_win")


@dataclass(frozen=True)
class CoTArenaConfig:
    """CoT 真实竞技场对弈与 7 臂消融评测配置

    Attributes:
        num_pairs: 同发牌双席交换对数（总对局数 = `2 * num_pairs`）。
        batch_size: 并行环境池槽位数。
        max_steps: 单局最大步数上限（超出记为 `cap`）。
        closed_decklist: 是否闭表模式（`True` 时 `known_to_viewer=False`）。
        seed: 确定性发牌与随机种子。
        force_gate: 是否强制每帧启用 CoT（缺省 `False` 评测真实门控路径）。
        arm_id: 所属消融臂编号（`A`..`G`）。
        ablation_mode: 消融构型（`full_tree` / `read_rerank` / `read_stance_rerank` / `plain_residual`）。
        deck_pool_tag: 卡组池标签（如 `v136_tournament_36` 或 `batch11_ood_36`）。
        combo_deck_ids: 可选显式组合技构筑名集合。
        allow_banned: 加载 OOD / 人类构筑池时是否放开禁牌检查。
        rules: `feat4` 规则参数，默认 `pv2 + suppress + fold`。
    """

    num_pairs: int = 16
    batch_size: int = 8
    max_steps: int = 512
    closed_decklist: bool = False
    seed: int = 20261225
    force_gate: bool = False
    arm_id: str = "F"
    ablation_mode: str = "full_tree"
    deck_pool_tag: str = "v136_tournament_36"
    combo_deck_ids: frozenset[str] | None = None
    allow_banned: bool = False
    rules: Feat4Rules = Feat4Rules(payment_version=2, suppress_basic_runes=True, fold_equivalent_runes=True)

    def __post_init__(self) -> None:
        if self.num_pairs < 1 or self.batch_size < 1 or self.max_steps < 1:
            raise ValueError("num_pairs, batch_size and max_steps must be >= 1")
        if self.ablation_mode not in SUPPORTED_ABLATION_MODES:
            raise ValueError(f"unsupported ablation_mode {self.ablation_mode!r}; expected {SUPPORTED_ABLATION_MODES}")


def _construct_cot_config(
    raw_meta: Mapping[str, Any] | None = None,
    *,
    ablation_mode: str = "full_tree",
    use_branch_q_in_rerank: bool | None = None,
) -> CoTConfig:
    """兼容 `#161`/`#164` 前后两版 `CoTConfig` 构造配置"""
    valid_fields = {f.name for f in dataclasses.fields(CoTConfig)}
    kwargs: dict[str, Any] = {}
    if raw_meta:
        for k, v in raw_meta.items():
            if k == "gate" and isinstance(v, Mapping):
                gate_fields = {f.name for f in dataclasses.fields(GateConfig)}
                kwargs["gate"] = GateConfig(**{gk: gv for gk, gv in v.items() if gk in gate_fields})
            elif k in valid_fields:
                kwargs[k] = v
    if "ablation_mode" in valid_fields and "ablation_mode" not in kwargs:
        kwargs["ablation_mode"] = ablation_mode
    if "use_branch_q_in_rerank" in valid_fields and use_branch_q_in_rerank is not None:
        kwargs["use_branch_q_in_rerank"] = use_branch_q_in_rerank
    return CoTConfig(**kwargs)


def build_cot_wrapper_for_eval(
    base_model: V4Model,
    *,
    cot_adapter_path: Path | None = None,
    ablation_mode: str = "full_tree",
    cot_config: CoTConfig | None = None,
    use_branch_q_in_rerank: bool | None = None,
    strict: bool = True,
) -> tuple[BeliefPlanCoTWrapper, dict[str, Any]]:
    """构造评估模式 `BeliefPlanCoTWrapper` 并可选严格加载旁路 `.safetensors`（底座逐位冻结）"""
    meta: dict[str, Any] = {"ablation_mode": ablation_mode, "adapter_path": None}
    cfg = cot_config
    if cot_adapter_path is not None:
        with safe_open(str(cot_adapter_path), framework="pt", device="cpu") as fh:
            raw_md = dict(fh.metadata() or {})
        raw_cfg = json.loads(raw_md["cot_config_json"]) if "cot_config_json" in raw_md else None
        if cfg is None:
            cfg = _construct_cot_config(
                raw_cfg,
                ablation_mode=ablation_mode,
                use_branch_q_in_rerank=use_branch_q_in_rerank,
            )
    elif cfg is None:
        cfg = _construct_cot_config(
            None,
            ablation_mode=ablation_mode,
            use_branch_q_in_rerank=use_branch_q_in_rerank,
        )

    wrapper = BeliefPlanCoTWrapper(base_model, cfg)
    device = next(base_model.parameters()).device
    for name, mod in wrapper.named_children():
        if name != "base_model":
            mod.to(device=device)
    for name, param in wrapper.named_parameters(recurse=False):
        if not name.startswith("base_model."):
            param.data = param.data.to(device=device)

    if cot_adapter_path is not None:
        loaded_md = load_cot_adapter(cot_adapter_path, wrapper, strict=strict)
        meta.update(loaded_md)
        meta["adapter_path"] = str(cot_adapter_path)

    cot_param_count = sum(p.numel() for p in wrapper.cot_parameters())
    meta["effective_ablation_mode"] = getattr(wrapper.cot_config, "ablation_mode", ablation_mode)
    meta["cot_param_count"] = int(cot_param_count)
    wrapper.eval()
    for p in wrapper.parameters():
        p.requires_grad_(False)
    return wrapper, meta


def _delta_relo_from_winrate(winrate: float) -> float:
    p = min(1.0 - 1e-4, max(1e-4, float(winrate)))
    return round(float(-400.0 * math.log10((1.0 - p) / p)), 2)


def _ratio_cluster_bootstrap_ci95(
    numerators: Sequence[float],
    denominators: Sequence[float],
    *,
    reps: int = 2000,
    seed: int = 20261225,
) -> list[float] | None:
    """对成对聚类 `(numerator_i, denominator_i)` 执行比值 Bootstrap 95% CI（严格零除防护）"""
    num = np.asarray(numerators, dtype=np.float64)
    den = np.asarray(denominators, dtype=np.float64)
    valid = den > 0.0
    if not np.any(valid):
        return None
    num = num[valid]
    den = den[valid]
    n = len(num)
    if n == 1:
        val = round(float(num[0] / den[0]), 6)
        return [val, val]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(reps), n))
    ratios = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return [round(float(lo), 6), round(float(hi), 6)]


def summarize_pair_outcomes(
    pair_outcomes: Sequence[Mapping[str, Any]],
    *,
    reps: int = 2000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """统一核算 `decided`（排除截断局）与 `cap_as_draw`（截断局记 0.5）双口径胜率及同口径聚类 Bootstrap CI95

    - `decided` 口径：`cot_winrate = sum(wins) / sum(wins + losses)`，搭配对 `(wins_i, decided_i)`
      同口径比值聚类抽样的 `cluster_bootstrap_ci95` 与 `wilson95(wins, decided)`；
    - `cap_as_draw` 口径：`score_rate_cap_as_draw = sum(wins + 0.5 * caps) / sum(wins + losses + caps)`，
      搭配同口径比值聚类抽样的 `score_rate_cluster_bootstrap_ci95`；
    - 当 `caps == 0` 时两套点估计与 CI95 严格相等；当全部对局均截断（`completed == 0`）时安全返回
      `cluster_bootstrap_ci95 = None` 与 `wilson95 = None`，严防零除与 NaN。

    Args:
        pair_outcomes: 按 `pair_id` 整理的配对结果序列，每项含 `pair_id`、`wins`、`losses`、`caps`、`errors`。
        reps: Bootstrap 重抽样次数。
        seed: 确定性随机种子。

    Returns:
        双口径汇总统计字典（含规范排序后的 `pair_outcomes`）。
    """
    ordered = sorted(
        (
            {
                "pair_id": int(row["pair_id"]),
                "wins": int(row.get("wins", 0)),
                "losses": int(row.get("losses", 0)),
                "caps": int(row.get("caps", 0)),
                "errors": int(row.get("errors", 0)),
            }
            for row in pair_outcomes
        ),
        key=lambda r: r["pair_id"],
    )
    cot_wins = sum(r["wins"] for r in ordered)
    base_wins = sum(r["losses"] for r in ordered)
    caps = sum(r["caps"] for r in ordered)
    errors = sum(r["errors"] for r in ordered)
    completed = cot_wins + base_wins
    scored = completed + caps

    cot_wr = (cot_wins / completed) if completed > 0 else 0.5
    score_rate = ((cot_wins + 0.5 * caps) / scored) if scored > 0 else 0.5

    decided_nums = [float(r["wins"]) for r in ordered]
    decided_dens = [float(r["wins"] + r["losses"]) for r in ordered]
    cap_draw_nums = [float(r["wins"]) + 0.5 * float(r["caps"]) for r in ordered]
    cap_draw_dens = [float(r["wins"] + r["losses"] + r["caps"]) for r in ordered]

    decided_ci = _ratio_cluster_bootstrap_ci95(decided_nums, decided_dens, reps=reps, seed=seed)
    cap_draw_ci = _ratio_cluster_bootstrap_ci95(cap_draw_nums, cap_draw_dens, reps=reps, seed=seed)
    wilson_raw = holdout_mod._wilson95(cot_wins, completed) if completed > 0 else None
    wilson_ci = [round(float(x), 6) for x in wilson_raw] if wilson_raw is not None else None

    # 严格完整换席对口径（`complete_pairs_only`）：剔除任一席位有异常或未满 2 局的残缺对，保证先后手平衡。
    complete_pairs = [r for r in ordered if r["errors"] == 0 and (r["wins"] + r["losses"] + r["caps"]) == 2]
    cp_count = len(complete_pairs)
    cp_wins = sum(r["wins"] for r in complete_pairs)
    cp_losses = sum(r["losses"] for r in complete_pairs)
    cp_caps = sum(r["caps"] for r in complete_pairs)
    cp_completed = cp_wins + cp_losses
    cp_scored = cp_completed + cp_caps
    cp_wr = (cp_wins / cp_completed) if cp_completed > 0 else 0.5
    cp_score_rate = ((cp_wins + 0.5 * cp_caps) / cp_scored) if cp_scored > 0 else 0.5
    cp_decided_ci = _ratio_cluster_bootstrap_ci95(
        [float(r["wins"]) for r in complete_pairs],
        [float(r["wins"] + r["losses"]) for r in complete_pairs],
        reps=reps,
        seed=seed,
    )
    cp_cap_draw_ci = _ratio_cluster_bootstrap_ci95(
        [float(r["wins"]) + 0.5 * float(r["caps"]) for r in complete_pairs],
        [float(r["wins"] + r["losses"] + r["caps"]) for r in complete_pairs],
        reps=reps,
        seed=seed,
    )
    cp_wilson_raw = holdout_mod._wilson95(cp_wins, cp_completed) if cp_completed > 0 else None
    cp_wilson_ci = [round(float(x), 6) for x in cp_wilson_raw] if cp_wilson_raw is not None else None
    complete_pairs_summary = {
        "complete_pair_count": cp_count,
        "incomplete_pair_count": len(ordered) - cp_count,
        "complete_decided_pair_count": sum(
            1 for r in complete_pairs if (r["wins"] + r["losses"]) == 2 and r["caps"] == 0
        ),
        "wins": cp_wins,
        "losses": cp_losses,
        "caps": cp_caps,
        "completed_games": cp_completed,
        "scored_games": cp_scored,
        "winrate": round(float(cp_wr), 6),
        "net_winrate_gain_pp": round((cp_wr - 0.5) * 100.0, 3),
        "delta_relo": _delta_relo_from_winrate(cp_wr),
        "wilson95": cp_wilson_ci,
        "cluster_bootstrap_ci95": cp_decided_ci,
        "score_rate_cap_as_draw": round(float(cp_score_rate), 6),
        "score_rate_net_gain_pp": round((cp_score_rate - 0.5) * 100.0, 3),
        "score_rate_cluster_bootstrap_ci95": cp_cap_draw_ci,
    }

    return {
        "cot_wins": cot_wins,
        "base_wins": base_wins,
        "completed_games": completed,
        "caps": caps,
        "errors": errors,
        "scored_games": scored,
        "cot_winrate": round(float(cot_wr), 6),
        "net_winrate_gain_pp": round((cot_wr - 0.5) * 100.0, 3),
        "delta_relo": _delta_relo_from_winrate(cot_wr),
        "wilson95": wilson_ci,
        "cluster_bootstrap_ci95": decided_ci,
        "score_rate_cap_as_draw": round(float(score_rate), 6),
        "score_rate_net_gain_pp": round((score_rate - 0.5) * 100.0, 3),
        "score_rate_delta_relo": _delta_relo_from_winrate(score_rate),
        "score_rate_cluster_bootstrap_ci95": cap_draw_ci,
        "complete_pair_count": cp_count,
        "complete_pairs_winrate": complete_pairs_summary["winrate"],
        "complete_pairs_cluster_bootstrap_ci95": cp_decided_ci,
        "complete_pairs_only": complete_pairs_summary,
        "pair_outcomes": ordered,
    }


def _paired_ratio_diff_bootstrap(
    c_num: np.ndarray,
    c_den: np.ndarray,
    r_num: np.ndarray,
    r_den: np.ndarray,
    *,
    reps: int,
    seed: int,
) -> dict[str, Any]:
    """在同一组共享发牌组对索引上执行配对差值比值 Bootstrap，输出点估、95% CI 与双侧显著性"""
    c_tot_den = float(c_den.sum())
    r_tot_den = float(r_den.sum())
    both_valid = (c_den > 0.0) & (r_den > 0.0)
    n_both = int(np.count_nonzero(both_valid))

    if c_tot_den <= 0.0 or r_tot_den <= 0.0:
        return {
            "valid_pairs": n_both,
            "cand_rate": None,
            "ref_rate": None,
            "diff": None,
            "diff_pp": None,
            "pair_mean_diff": None,
            "ci95": None,
            "ci95_pp": None,
            "p_value_two_sided": None,
            "significant_95": False,
            "verdict": "INCONCLUSIVE",
        }

    cand_rate = float(c_num.sum() / c_tot_den)
    ref_rate = float(r_num.sum() / r_tot_den)
    diff = cand_rate - ref_rate
    pair_mean_diff = (
        float(np.mean((c_num[both_valid] / c_den[both_valid]) - (r_num[both_valid] / r_den[both_valid])))
        if n_both > 0
        else None
    )

    # 对至少有一侧含有效局的共享组对执行配对重抽样，同时过滤极少数任一侧分母归零的样本。
    any_valid = (c_den > 0.0) | (r_den > 0.0)
    cn = c_num[any_valid]
    cd = c_den[any_valid]
    rn = r_num[any_valid]
    rd = r_den[any_valid]
    n = len(cn)
    if n == 1:
        lo = hi = diff
        p_two = 1.0 if diff == 0.0 else 0.0
    else:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(int(reps), n))
        c_d_sum = cd[idx].sum(axis=1)
        r_d_sum = rd[idx].sum(axis=1)
        ok = (c_d_sum > 0.0) & (r_d_sum > 0.0)
        if not np.any(ok):
            lo = hi = diff
            p_two = 1.0
        else:
            deltas = (cn[idx][ok].sum(axis=1) / c_d_sum[ok]) - (rn[idx][ok].sum(axis=1) / r_d_sum[ok])
            lo_q, hi_q = np.quantile(deltas, [0.025, 0.975])
            lo, hi = float(lo_q), float(hi_q)
            p_le = float(np.mean(deltas <= 0.0))
            p_ge = float(np.mean(deltas >= 0.0))
            p_two = min(1.0, 2.0 * min(p_le, p_ge))

    if lo > 0.0:
        sig = True
        verdict = "POSITIVE"
    elif hi < 0.0:
        sig = True
        verdict = "NEGATIVE"
    else:
        sig = False
        verdict = "INCONCLUSIVE"

    return {
        "valid_pairs": n_both,
        "cand_rate": round(cand_rate, 6),
        "ref_rate": round(ref_rate, 6),
        "diff": round(diff, 6),
        "diff_pp": round(diff * 100.0, 3),
        "pair_mean_diff": round(pair_mean_diff, 6) if pair_mean_diff is not None else None,
        "ci95": [round(lo, 6), round(hi, 6)],
        "ci95_pp": [round(lo * 100.0, 3), round(hi * 100.0, 3)],
        "p_value_two_sided": round(p_two, 6),
        "significant_95": sig,
        "verdict": verdict,
    }


def compute_paired_arm_diff_ci95(
    report_cand: Mapping[str, Any],
    report_ref: Mapping[str, Any],
    *,
    reps: int = 10000,
    seed: int = 20261225,
) -> dict[str, Any]:
    """基于同发牌共享 `pair_outcomes` 计算两臂（如 `F vs F-noQ`、`F-noQ vs G`）的配对差值 Bootstrap 95% CI

    同时输出 `decided`（排除 `cap`）与 `cap_as_draw`（`cap` 记 `0.5`）两套严格同口径配对差值、
    95% CI 与双侧显著性判定。

    Args:
        report_cand: 候选臂竞技场报告（顶层或含 `"arena"` 子键，须包含 `pair_outcomes`）。
        report_ref: 对照臂竞技场报告（顶层或含 `"arena"` 子键，须包含 `pair_outcomes`）。
        reps: 配对 Bootstrap 重抽样次数（默认 `10000`）。
        seed: 确定性随机种子。

    Returns:
        包含 `shared_pairs`、`decided` 与 `cap_as_draw` 配对差值 CI95 及显著性判定的字典。

    Raises:
        ValueError: 任一报告缺少 `pair_outcomes` 或两者无共享 `pair_id`。
    """
    c_arena = report_cand.get("arena", report_cand)
    r_arena = report_ref.get("arena", report_ref)
    c_raw = c_arena.get("pair_outcomes")
    r_raw = r_arena.get("pair_outcomes")
    if not c_raw or not r_raw:
        raise ValueError("both report_cand and report_ref must include non-empty 'pair_outcomes'")

    c_by_id = {int(row["pair_id"]): row for row in c_raw}
    r_by_id = {int(row["pair_id"]): row for row in r_raw}
    shared_ids = sorted(set(c_by_id) & set(r_by_id))
    if not shared_ids:
        raise ValueError("no shared pair_id found between report_cand and report_ref")

    c_w = np.asarray([float(c_by_id[pid].get("wins", 0)) for pid in shared_ids], dtype=np.float64)
    c_l = np.asarray([float(c_by_id[pid].get("losses", 0)) for pid in shared_ids], dtype=np.float64)
    c_c = np.asarray([float(c_by_id[pid].get("caps", 0)) for pid in shared_ids], dtype=np.float64)

    r_w = np.asarray([float(r_by_id[pid].get("wins", 0)) for pid in shared_ids], dtype=np.float64)
    r_l = np.asarray([float(r_by_id[pid].get("losses", 0)) for pid in shared_ids], dtype=np.float64)
    r_c = np.asarray([float(r_by_id[pid].get("caps", 0)) for pid in shared_ids], dtype=np.float64)

    decided = _paired_ratio_diff_bootstrap(c_w, c_w + c_l, r_w, r_w + r_l, reps=reps, seed=seed)
    cap_as_draw = _paired_ratio_diff_bootstrap(
        c_w + 0.5 * c_c,
        c_w + c_l + c_c,
        r_w + 0.5 * r_c,
        r_w + r_l + r_c,
        reps=reps,
        seed=seed,
    )
    return {
        "cand_label": str(c_arena.get("arm_id") or c_arena.get("arm_a_label") or "cand"),
        "ref_label": str(r_arena.get("arm_id") or r_arena.get("arm_a_label") or "ref"),
        "shared_pairs": len(shared_ids),
        "reps": int(reps),
        "seed": int(seed),
        "decided": decided,
        "cap_as_draw": cap_as_draw,
    }


def _latency_percentiles_ms(samples_ms: Sequence[float]) -> dict[str, float]:
    """计算单步延迟分位统计 `p50 / mean / p95 (ms)`"""
    if not samples_ms:
        return {"p50": 0.0, "mean": 0.0, "p95": 0.0, "count": 0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50": round(float(np.quantile(arr, 0.50)), 3),
        "mean": round(float(arr.mean()), 3),
        "p95": round(float(np.quantile(arr, 0.95)), 3),
        "count": int(len(arr)),
    }


def _is_combo_deck(deck_name: str, combo_deck_ids: frozenset[str] | None) -> bool:
    if combo_deck_ids is not None:
        return deck_name in combo_deck_ids
    low = deck_name.lower()
    return any(kw in low for kw in DEFAULT_COMBO_KEYWORDS)


def _legal_root_pairs_from_paths(paths: Sequence[np.ndarray]) -> tuple[set[int], set[tuple[int, int]]]:
    """提取合法候选路径中可映射至 `PlanVerb` 的根动作集合（未映射动词严格跳过，绝不误标为 `PASS_BAIT`）"""
    legal_verbs: set[int] = set()
    legal_verb_ptrs: set[tuple[int, int]] = set()
    for path in paths:
        if len(path) == 0 or int(path[0, 0]) != 0:
            continue
        wire_v = int(path[0, 1])
        mapped = map_wire_verb_to_plan_verb(wire_v)
        if mapped is None:
            continue
        pv = int(mapped)
        legal_verbs.add(pv)
        first_ptr = -1
        for row in path[1:]:
            if int(row[0]) == 1:
                first_ptr = int(row[1])
                break
        legal_verb_ptrs.add((pv, first_ptr))
    return legal_verbs, legal_verb_ptrs


def _check_branch_root_legal(
    pred_verb: int,
    pred_ptr: int,
    n_tokens: int,
    legal_verbs: set[int],
    legal_verb_ptrs: set[tuple[int, int]],
) -> bool:
    if not legal_verbs:
        return False
    norm_ptr = -1 if pred_ptr >= n_tokens else int(pred_ptr)
    if (pred_verb, norm_ptr) in legal_verb_ptrs:
        return True
    if norm_ptr == -1 and pred_verb in legal_verbs:
        return True
    return False


def _evaluate_root_legality_frame(
    paths: Sequence[np.ndarray],
    pred_verb: int,
    pred_ptr: int,
    n_tokens: int,
) -> tuple[bool, bool]:
    """判定单帧是否存在可映射根动作以及预测 `ROOT_STEP` 是否命中合法集合，返回 `(is_mappable, is_legal)`"""
    l_verbs, l_vp = _legal_root_pairs_from_paths(paths)
    if not l_verbs:
        return False, False
    return True, _check_branch_root_legal(pred_verb, pred_ptr, n_tokens, l_verbs, l_vp)


def _frame_scenarios(
    global_row: np.ndarray,
    player_rows: np.ndarray,
    deck_name: str,
    combo_deck_ids: frozenset[str] | None,
) -> list[str]:
    tags: list[str] = []
    wtype = int(global_row[_G_WINDOW_TYPE])
    chain_len = int(global_row[_G_CHAIN_LEN])
    showdown_site = int(global_row[_G_SHOWDOWN_SITE])
    is_chain_flag = int(global_row[_G_IS_CHAIN_WINDOW]) > 0

    if wtype == 3 or is_chain_flag or chain_len > 0:
        tags.append("chain")
    if wtype in (1, 2) or showdown_site >= 0:
        tags.append("showdown")
    if len(player_rows) >= 2 and int(player_rows[1, _P_DIST_TO_WIN]) <= 2:
        tags.append("match_point_defense")
    if _is_combo_deck(deck_name, combo_deck_ids):
        tags.append("combo_decks")
    return tags


def _beam_fallback_single(
    base_model: V4Model,
    pool: Any,
    slot: int,
    device: torch.device,
) -> list[list[int]]:
    obs = pool.observe_for_slots([slot])
    batch = adapt_batch(obs, device=device, config=base_model.config)
    encoded = base_model.encode(batch)

    def _mask_fn(prefixes: Sequence[Sequence[Sequence[int]]]) -> dict[str, np.ndarray]:
        return pool.prefix_masks([(slot, list(p)) for p in prefixes])

    candidates = beam_search(base_model.decoder, encoded, _mask_fn, width=1, stable_layout=True)
    return [[int(x) for x in row] for row in candidates[0][0]]


def _slice_single_frame_actions(
    seqs_all: Mapping[str, np.ndarray],
    masks_all: Mapping[str, np.ndarray],
    a_off: int,
    b_off: int,
    tf_all: np.ndarray | None,
    tv_all: np.ndarray | None,
    row_idx: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray | None, np.ndarray | None]:
    seq_offs = np.asarray(seqs_all["offsets"][a_off : b_off + 1], dtype=np.uint64)
    sym_lo, sym_hi = int(seq_offs[0]), int(seq_offs[-1])
    seq_slice = {
        "offsets": (seq_offs - seq_offs[0]).astype(np.uint64),
        "symbols": np.asarray(seqs_all["symbols"][sym_lo:sym_hi], dtype=np.uint64),
    }
    mask_offs = np.asarray(masks_all["offsets"][sym_lo : sym_hi + 1], dtype=np.uint64)
    m_lo, m_hi = int(mask_offs[0]), int(mask_offs[-1])
    mask_slice = {
        "offsets": (mask_offs - mask_offs[0]).astype(np.uint64),
        "symbols": np.asarray(masks_all["symbols"][m_lo:m_hi], dtype=np.uint64),
    }
    sub_tf = None
    sub_tv = None
    if tf_all is not None and tv_all is not None:
        sub_tf = np.asarray(tf_all[a_off:b_off], dtype=np.float32)
        sub_tv = np.asarray([bool(tv_all[row_idx])], dtype=bool)
    return seq_slice, mask_slice, sub_tf, sub_tv


@torch.inference_mode()
def run_cot_paired_arena(
    wrapper: BeliefPlanCoTWrapper,
    ext: Any,
    *,
    pack: Path = DEFAULT_PACK,
    decks_dir: Path = DEFAULT_DECKS,
    config: CoTArenaConfig | None = None,
    device: torch.device | None = None,
    synergy_pool: Any | None = None,
    equal_latency_baseline: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """让 `BeliefPlanCoTWrapper.log_pi_final` 与冻结底座执行同发牌双席交换真实竞技场对弈

    强制输出真实门控开启率（`gate_active_rate`）、单步延迟 `p50 / mean / p95 (ms)`、
    等推理延迟对照档、发牌簇 Bootstrap 95% CI、Wilson 95% CI、`ΔR-Elo` 与四大场景拆解。
    """
    cfg = config or CoTArenaConfig()
    base_model = wrapper.base_model
    dev = device if device is not None else next(base_model.parameters()).device
    wrapper.eval()
    base_model.eval()

    use_t28 = bool(base_model.config.transition_dim > 0)
    pool_kwargs: dict[str, Any] = {
        "known_to_viewer": not cfg.closed_decklist,
        "enable_transition": use_t28,
        "allow_banned": cfg.allow_banned,
        **cfg.rules.pool_kwargs(),
    }
    if synergy_pool is not None:
        sidecar = arena_mod.resolve_synergy_sidecar(pack)
        pool_kwargs["enable_synergy"] = True
        pool_kwargs["synergy_sidecar"] = str(sidecar)

    pool = ext.Feat4EnvPool(str(pack), str(decks_dir), cfg.batch_size, **pool_kwargs)
    deck_ids = list(pool.deck_ids)
    schedule = arena_mod._make_balanced_swap_schedule(len(deck_ids), cfg.num_pairs, cfg.seed)

    pair_buckets: dict[int, dict[str, int]] = {
        int(g["pair"]): {"pair_id": int(g["pair"]), "wins": 0, "losses": 0, "caps": 0, "errors": 0} for g in schedule
    }
    cot_latencies_ms: list[float] = []
    base_latencies_ms: list[float] = []
    cot_action_diffs = 0
    cot_gate_actives = 0
    cot_root_legals = 0
    cot_root_legal_mappable = 0
    cot_nonforced_frames = 0
    exhaustive_fallbacks = 0

    scenario_stats: dict[str, dict[str, Any]] = {
        k: {
            "decisions": 0,
            "action_diffs": 0,
            "gate_actives": 0,
            "root_legals": 0,
            "root_legal_mappable": 0,
            "games_touched": 0,
            "cot_wins_when_touched": 0,
            "completed_when_touched": 0,
        }
        for k in SCENARIO_KEYS
    }

    idx = 0
    while idx < len(schedule):
        chunk = schedule[idx : idx + cfg.batch_size]
        idx += len(chunk)
        reset_specs = [(s, g["d0"], g["d1"], g["seed"]) for s, g in enumerate(chunk)]
        pool.reset_slots(reset_specs)

        alive: dict[int, dict[str, Any]] = {
            s: {
                "meta": g,
                "steps": 0,
                "touched_scenarios": set(),
                "deck_names": (deck_ids[g["d0"]], deck_ids[g["d1"]]),
            }
            for s, g in enumerate(chunk)
        }

        while alive:
            slots = sorted(alive)
            batch = pool.observe_and_legal_batch(slots, limit=4096)

            for err_item in batch.get("errors") or ():
                s_err = int(err_item[0]) if isinstance(err_item, (tuple, list)) else int(err_item)
                if s_err in alive:
                    pair_buckets[int(alive[s_err]["meta"]["pair"])]["errors"] += 1
                    alive.pop(s_err, None)

            actions_to_step: list[tuple[int, list[list[int]]]] = []

            forced_slots = [int(s) for s in batch.get("forced_slots", ())]
            forced_paths = batch.get("forced_paths", ())
            for s_f, f_path in zip(forced_slots, forced_paths, strict=True):
                if s_f in alive:
                    actions_to_step.append((s_f, [[int(x) for x in r] for r in f_path]))

            model_slots = [int(s) for s in batch.get("model_slots", ())]
            if model_slots:
                obs_all = batch["observation"]
                frame_offs = np.asarray(batch["frame_offsets"], dtype=np.int64)
                exhaustive_arr = np.asarray(batch["exhaustive"], dtype=bool)
                seqs_all = batch["sequences"]
                masks_all = batch["masks"]
                tf_all = batch.get("transition_feat")
                tv_all = batch.get("trans_valid")

                cot_rows: list[int] = []
                base_rows: list[int] = []
                for r_i, s_m in enumerate(model_slots):
                    if s_m not in alive:
                        continue
                    a_off, b_off = int(frame_offs[r_i]), int(frame_offs[r_i + 1])
                    if (not bool(exhaustive_arr[r_i])) or b_off <= a_off:
                        exhaustive_fallbacks += 1
                        wire = _beam_fallback_single(base_model, pool, s_m, dev)
                        actions_to_step.append((s_m, wire))
                        continue
                    actor = int(obs_all["frames"][r_i, 0])
                    if actor == alive[s_m]["meta"]["cand_seat"]:
                        cot_rows.append(r_i)
                    else:
                        base_rows.append(r_i)

                for r_i in base_rows:
                    t_b0 = time.perf_counter()
                    s_m = model_slots[r_i]
                    sub_obs = pool.observe_for_slots([s_m])
                    a_off, b_off = int(frame_offs[r_i]), int(frame_offs[r_i + 1])
                    seq_slice, mask_slice, sub_tf, sub_tv = _slice_single_frame_actions(
                        seqs_all, masks_all, a_off, b_off, tf_all, tv_all, r_i
                    )
                    wb = adapt_batch(sub_obs, device=dev, config=base_model.config)
                    enc = base_model.encode(wb)
                    extra_kw = (
                        {"transition_feat": sub_tf, "trans_valid": sub_tv} if use_t28 and sub_tf is not None else {}
                    )
                    lp = base_model.decoder.score_log_probs(
                        enc, seq_slice, np.asarray([0, b_off - a_off], dtype=np.int64), mask_slice, **extra_kw
                    )
                    pick = int(lp.argmax().item())
                    paths = split_paths(seq_slice)
                    actions_to_step.append((s_m, paths[pick].tolist()))
                    base_latencies_ms.append((time.perf_counter() - t_b0) * 1000.0)

                for r_i in cot_rows:
                    t_c0 = time.perf_counter()
                    s_m = model_slots[r_i]
                    sub_obs = pool.observe_for_slots([s_m])
                    a_off, b_off = int(frame_offs[r_i]), int(frame_offs[r_i + 1])
                    seq_slice, mask_slice, sub_tf, sub_tv = _slice_single_frame_actions(
                        seqs_all, masks_all, a_off, b_off, tf_all, tv_all, r_i
                    )
                    wb = adapt_batch(sub_obs, device=dev, config=base_model.config)
                    out = wrapper(
                        wb,
                        sequences=seq_slice,
                        frame_offsets=np.asarray([0, b_off - a_off], dtype=np.int64),
                        masks=mask_slice,
                        transition_feat=sub_tf if use_t28 else None,
                        trans_valid=sub_tv if use_t28 else None,
                        force_gate=cfg.force_gate,
                    )
                    assert out.log_pi_final is not None and out.base_scores is not None
                    pick_cot = int(out.log_pi_final.argmax().item())
                    pick_base = int(out.base_scores.log_pi.argmax().item())
                    paths = split_paths(seq_slice)
                    actions_to_step.append((s_m, paths[pick_cot].tolist()))
                    cot_latencies_ms.append((time.perf_counter() - t_c0) * 1000.0)

                    cot_nonforced_frames += 1
                    diff = int(pick_cot != pick_base)
                    g_act = int(bool(out.gate.active[0].item()))
                    cot_action_diffs += diff
                    cot_gate_actives += g_act

                    n_tok = int(out.base_world.valid.size(1))
                    pred_v = int(out.plan.pred_verbs[0, int(PlanBranchSlot.ROOT_STEP)].item())
                    pred_p = int(out.plan.pred_ptrs[0, int(PlanBranchSlot.ROOT_STEP)].item())
                    is_mappable, is_legal = _evaluate_root_legality_frame(paths, pred_v, pred_p, n_tok)
                    r_map = int(is_mappable)
                    r_leg = int(is_legal)
                    cot_root_legal_mappable += r_map
                    cot_root_legals += r_leg

                    actor = int(sub_obs["frames"][0, 0])
                    acting_deck = alive[s_m]["deck_names"][actor]
                    tags = _frame_scenarios(
                        sub_obs["global"][0],
                        sub_obs["global_player"],
                        acting_deck,
                        cfg.combo_deck_ids,
                    )
                    for tag in tags:
                        alive[s_m]["touched_scenarios"].add(tag)
                        st = scenario_stats[tag]
                        st["decisions"] += 1
                        st["action_diffs"] += diff
                        st["gate_actives"] += g_act
                        st["root_legal_mappable"] += r_map
                        st["root_legals"] += r_leg

            if not actions_to_step:
                break

            winners, step_errors = pool.step_resilient(actions_to_step)
            for (s_st, _wire), win, step_err in zip(actions_to_step, winners, step_errors, strict=True):
                if s_st not in alive:
                    continue
                state = alive[s_st]
                pair_id = int(state["meta"]["pair"])
                if step_err is not None:
                    pair_buckets[pair_id]["errors"] += 1
                    alive.pop(s_st, None)
                    continue
                state["steps"] += 1
                if win is not None:
                    cand_seat = state["meta"]["cand_seat"]
                    won = int(win) == cand_seat
                    if won:
                        pair_buckets[pair_id]["wins"] += 1
                    else:
                        pair_buckets[pair_id]["losses"] += 1
                    for tag in state["touched_scenarios"]:
                        st = scenario_stats[tag]
                        st["games_touched"] += 1
                        st["completed_when_touched"] += 1
                        if won:
                            st["cot_wins_when_touched"] += 1
                    alive.pop(s_st, None)
                elif state["steps"] >= cfg.max_steps:
                    pair_buckets[pair_id]["caps"] += 1
                    for tag in state["touched_scenarios"]:
                        scenario_stats[tag]["games_touched"] += 1
                    alive.pop(s_st, None)

    total_games = len(schedule)
    outcome_stats = summarize_pair_outcomes(list(pair_buckets.values()), reps=2000, seed=cfg.seed)
    cot_wins = int(outcome_stats["cot_wins"])
    base_wins = int(outcome_stats["base_wins"])
    completed = int(outcome_stats["completed_games"])
    caps = int(outcome_stats["caps"])
    errors = int(outcome_stats["errors"])
    cot_wr = float(outcome_stats["cot_winrate"])

    cot_lat = _latency_percentiles_ms(cot_latencies_ms)
    base_lat = _latency_percentiles_ms(base_latencies_ms)
    overhead_p50 = round(cot_lat["p50"] - base_lat["p50"], 3)
    overhead_mean = round(cot_lat["mean"] - base_lat["mean"], 3)
    overhead_p95 = round(cot_lat["p95"] - base_lat["p95"], 3)

    # 等推理延迟对照档（equal-latency comparison）。
    latency_ratio = round(cot_lat["mean"] / max(1e-3, base_lat["mean"]), 3) if base_lat["mean"] > 0.0 else 1.0
    equal_latency_block: dict[str, Any] = {
        "cot_step_ms_p50": cot_lat["p50"],
        "cot_step_ms_mean": cot_lat["mean"],
        "cot_step_ms_p95": cot_lat["p95"],
        "base_step_ms_p50": base_lat["p50"],
        "base_step_ms_mean": base_lat["mean"],
        "base_step_ms_p95": base_lat["p95"],
        "overhead_ms_p50": overhead_p50,
        "overhead_ms_mean": overhead_mean,
        "overhead_ms_p95": overhead_p95,
        "latency_multiplier_vs_base": latency_ratio,
        "equal_latency_baseline": None,
    }
    if equal_latency_baseline is not None:
        ref_wr = float(equal_latency_baseline.get("cot_winrate", 0.5))
        ref_ms = float(
            equal_latency_baseline.get("step_latency_ms", {}).get(
                "mean", equal_latency_baseline.get("avg_step_ms_cot", 0.0)
            )
        )
        equal_latency_block["equal_latency_baseline"] = {
            "label": str(equal_latency_baseline.get("arm_id") or equal_latency_baseline.get("label") or "baseline"),
            "ref_winrate": round(ref_wr, 6),
            "ref_step_ms_mean": round(ref_ms, 3),
            "delta_winrate_pp_vs_equal_latency": round((cot_wr - ref_wr) * 100.0, 3),
            "delta_step_ms_mean": round(cot_lat["mean"] - ref_ms, 3),
        }

    scenario_summary: dict[str, dict[str, Any]] = {}
    for tag, st in scenario_stats.items():
        dec = max(1, st["decisions"])
        comp_t = st["completed_when_touched"]
        scenario_summary[tag] = {
            "decisions": st["decisions"],
            "games_touched": st["games_touched"],
            "completed_when_touched": comp_t,
            "cot_winrate_when_touched": round(st["cot_wins_when_touched"] / comp_t, 6) if comp_t > 0 else None,
            "action_diff_rate": round(st["action_diffs"] / dec, 6) if st["decisions"] > 0 else 0.0,
            "gate_active_rate": round(st["gate_actives"] / dec, 6) if st["decisions"] > 0 else 0.0,
            "root_legal_mappable_frames": st["root_legal_mappable"],
            "branch_root_legal_rate": (
                round(st["root_legals"] / st["root_legal_mappable"], 6) if st["root_legal_mappable"] > 0 else 0.0
            ),
        }

    return {
        "schema": COT_ARENA_SCHEMA,
        "arm_id": cfg.arm_id,
        "deck_pool_tag": cfg.deck_pool_tag,
        "decks_dir": str(decks_dir),
        "num_decks": len(deck_ids),
        "ablation_mode": getattr(wrapper.cot_config, "ablation_mode", cfg.ablation_mode),
        "cot_param_count": int(sum(p.numel() for p in wrapper.cot_parameters())),
        "closed_decklist": cfg.closed_decklist,
        "payment_version": cfg.rules.payment_version,
        "num_pairs": cfg.num_pairs,
        "total_games": total_games,
        "completed_games": completed,
        "cot_wins": cot_wins,
        "base_wins": base_wins,
        "caps": caps,
        "errors": errors,
        "err_rate": round(errors / max(1, total_games), 6),
        "cap_rate": round(caps / max(1, total_games), 6),
        "exhaustive_fallbacks": exhaustive_fallbacks,
        "cot_winrate": outcome_stats["cot_winrate"],
        "net_winrate_gain_pp": outcome_stats["net_winrate_gain_pp"],
        "delta_relo": outcome_stats["delta_relo"],
        "wilson95": outcome_stats["wilson95"],
        "cluster_bootstrap_ci95": outcome_stats["cluster_bootstrap_ci95"],
        "score_rate_cap_as_draw": outcome_stats["score_rate_cap_as_draw"],
        "score_rate_net_gain_pp": outcome_stats["score_rate_net_gain_pp"],
        "score_rate_delta_relo": outcome_stats["score_rate_delta_relo"],
        "score_rate_cluster_bootstrap_ci95": outcome_stats["score_rate_cluster_bootstrap_ci95"],
        "complete_pair_count": outcome_stats["complete_pair_count"],
        "complete_pairs_winrate": outcome_stats["complete_pairs_winrate"],
        "complete_pairs_cluster_bootstrap_ci95": outcome_stats["complete_pairs_cluster_bootstrap_ci95"],
        "complete_pairs_only": outcome_stats["complete_pairs_only"],
        "pair_outcomes": outcome_stats["pair_outcomes"],
        "step_latency_ms": cot_lat,
        "base_step_latency_ms": base_lat,
        "avg_step_ms_cot": cot_lat["mean"],
        "avg_step_ms_base": base_lat["mean"],
        "cot_overhead_ms": overhead_mean,
        "equal_latency_comparison": equal_latency_block,
        "cot_nonforced_frames": cot_nonforced_frames,
        "cot_root_legal_mappable_frames": cot_root_legal_mappable,
        "action_diff_rate": round(cot_action_diffs / max(1, cot_nonforced_frames), 6),
        "gate_active_rate": round(cot_gate_actives / max(1, cot_nonforced_frames), 6),
        "branch_root_legal_rate": (
            round(cot_root_legals / cot_root_legal_mappable, 6) if cot_root_legal_mappable > 0 else 0.0
        ),
        "scenarios": scenario_summary,
    }


@torch.inference_mode()
def run_cot_head_to_head_arena(
    wrapper_a: BeliefPlanCoTWrapper,
    wrapper_b: BeliefPlanCoTWrapper,
    ext: Any,
    *,
    pack: Path = DEFAULT_PACK,
    decks_dir: Path = DEFAULT_DECKS,
    config: CoTArenaConfig | None = None,
    arm_a_label: str = "F_noQ",
    arm_b_label: str = "G",
    device: torch.device | None = None,
    synergy_pool: Any | None = None,
) -> dict[str, Any]:
    """第一等公民双臂同发牌换席直接交手竞技场（如 `F-noQ vs G` / `F vs G`）

    双方均采用真实 `log_pi_final` 与真实门控（`force_gate=cfg.force_gate`）对弈，
    严格复用 `summarize_pair_outcomes` 输出口径一致的 `decided` 与 `cap_as_draw` 双口径胜率、
    聚类 Bootstrap 95% CI、逐对 `pair_outcomes`、双方延迟分位与门控/改招/根合法率。

    Args:
        wrapper_a: 候选臂 A（胜率以 A 视角核算）。
        wrapper_b: 对照臂 B。
        ext: Rust 桥接扩展模块。
        pack: 规则包 `.tcgpak` 路径。
        decks_dir: 构筑目录路径。
        config: 竞技场对弈配置（发牌对数、开闭表、规则、种子等）。
        arm_a_label: 候选臂 A 展示标识。
        arm_b_label: 对照臂 B 展示标识。
        device: 推理设备，缺省继承 `wrapper_a.base_model` 所在设备。
        synergy_pool: 可选 `feat4.1` 协同边特征池。

    Returns:
        包含双口径胜率/CI、`pair_outcomes`、双方延迟与场景拆解的完整头对头报告字典。
    """
    cfg = config or CoTArenaConfig(arm_id="F", closed_decklist=True)
    dev = device if device is not None else next(wrapper_a.base_model.parameters()).device
    wrapper_a.eval()
    wrapper_b.eval()
    wrapper_a.base_model.eval()
    wrapper_b.base_model.eval()

    use_t28 = bool(wrapper_a.base_model.config.transition_dim > 0 or wrapper_b.base_model.config.transition_dim > 0)
    pool_kwargs: dict[str, Any] = {
        "known_to_viewer": not cfg.closed_decklist,
        "enable_transition": use_t28,
        "allow_banned": cfg.allow_banned,
        **cfg.rules.pool_kwargs(),
    }
    if synergy_pool is not None:
        sidecar = arena_mod.resolve_synergy_sidecar(pack)
        pool_kwargs["enable_synergy"] = True
        pool_kwargs["synergy_sidecar"] = str(sidecar)

    pool = ext.Feat4EnvPool(str(pack), str(decks_dir), cfg.batch_size, **pool_kwargs)
    deck_ids = list(pool.deck_ids)
    schedule = arena_mod._make_balanced_swap_schedule(len(deck_ids), cfg.num_pairs, cfg.seed)

    pair_buckets: dict[int, dict[str, int]] = {
        int(g["pair"]): {"pair_id": int(g["pair"]), "wins": 0, "losses": 0, "caps": 0, "errors": 0} for g in schedule
    }
    a_lat_ms: list[float] = []
    b_lat_ms: list[float] = []
    a_frames = 0
    b_frames = 0
    a_gate_actives = 0
    b_gate_actives = 0
    a_diffs = 0
    b_diffs = 0
    a_root_legals = 0
    b_root_legals = 0
    a_root_legal_mappable = 0
    b_root_legal_mappable = 0
    exhaustive_fallbacks = 0

    scenario_stats: dict[str, dict[str, Any]] = {
        k: {
            "decisions": 0,
            "action_diffs": 0,
            "gate_actives": 0,
            "root_legals": 0,
            "root_legal_mappable": 0,
            "games_touched": 0,
            "arm_a_wins_when_touched": 0,
            "completed_when_touched": 0,
        }
        for k in SCENARIO_KEYS
    }

    idx = 0
    while idx < len(schedule):
        chunk = schedule[idx : idx + cfg.batch_size]
        idx += len(chunk)
        pool.reset_slots([(s, g["d0"], g["d1"], g["seed"]) for s, g in enumerate(chunk)])
        alive: dict[int, dict[str, Any]] = {
            s: {
                "meta": g,
                "steps": 0,
                "touched_scenarios": set(),
                "deck_names": (deck_ids[g["d0"]], deck_ids[g["d1"]]),
            }
            for s, g in enumerate(chunk)
        }

        while alive:
            slots = sorted(alive)
            batch = pool.observe_and_legal_batch(slots, limit=4096)
            for err_item in batch.get("errors") or ():
                s_err = int(err_item[0]) if isinstance(err_item, (tuple, list)) else int(err_item)
                if s_err in alive:
                    pair_buckets[int(alive[s_err]["meta"]["pair"])]["errors"] += 1
                    alive.pop(s_err, None)

            actions_to_step: list[tuple[int, list[list[int]]]] = []
            for s_f, f_path in zip(batch.get("forced_slots", ()), batch.get("forced_paths", ()), strict=True):
                s_fi = int(s_f)
                if s_fi in alive:
                    actions_to_step.append((s_fi, [[int(x) for x in r] for r in f_path]))

            model_slots = [int(s) for s in batch.get("model_slots", ())]
            if model_slots:
                obs_all = batch["observation"]
                frame_offs = np.asarray(batch["frame_offsets"], dtype=np.int64)
                exhaustive_arr = np.asarray(batch["exhaustive"], dtype=bool)
                seqs_all = batch["sequences"]
                masks_all = batch["masks"]
                tf_all = batch.get("transition_feat")
                tv_all = batch.get("trans_valid")

                for r_i, s_m in enumerate(model_slots):
                    if s_m not in alive:
                        continue
                    a_off, b_off = int(frame_offs[r_i]), int(frame_offs[r_i + 1])
                    actor = int(obs_all["frames"][r_i, 0])
                    is_arm_a = actor == alive[s_m]["meta"]["cand_seat"]
                    w_active = wrapper_a if is_arm_a else wrapper_b

                    if (not bool(exhaustive_arr[r_i])) or b_off <= a_off:
                        exhaustive_fallbacks += 1
                        wire = _beam_fallback_single(w_active.base_model, pool, s_m, dev)
                        actions_to_step.append((s_m, wire))
                        continue

                    t0 = time.perf_counter()
                    sub_obs = pool.observe_for_slots([s_m])
                    seq_slice, mask_slice, sub_tf, sub_tv = _slice_single_frame_actions(
                        seqs_all, masks_all, a_off, b_off, tf_all, tv_all, r_i
                    )
                    wb = adapt_batch(sub_obs, device=dev, config=w_active.base_model.config)
                    w_t28 = bool(w_active.base_model.config.transition_dim > 0)
                    out = w_active(
                        wb,
                        sequences=seq_slice,
                        frame_offsets=np.asarray([0, b_off - a_off], dtype=np.int64),
                        masks=mask_slice,
                        transition_feat=sub_tf if w_t28 else None,
                        trans_valid=sub_tv if w_t28 else None,
                        force_gate=cfg.force_gate,
                    )
                    assert out.log_pi_final is not None and out.base_scores is not None
                    pick = int(out.log_pi_final.argmax().item())
                    pick_base = int(out.base_scores.log_pi.argmax().item())
                    paths = split_paths(seq_slice)
                    actions_to_step.append((s_m, paths[pick].tolist()))
                    dt_ms = (time.perf_counter() - t0) * 1000.0

                    diff = int(pick != pick_base)
                    g_act = int(bool(out.gate.active[0].item()))
                    n_tok = int(out.base_world.valid.size(1))
                    pred_v = int(out.plan.pred_verbs[0, int(PlanBranchSlot.ROOT_STEP)].item())
                    pred_p = int(out.plan.pred_ptrs[0, int(PlanBranchSlot.ROOT_STEP)].item())
                    is_mappable, is_legal = _evaluate_root_legality_frame(paths, pred_v, pred_p, n_tok)
                    r_map = int(is_mappable)
                    r_leg = int(is_legal)

                    if is_arm_a:
                        a_lat_ms.append(dt_ms)
                        a_frames += 1
                        a_gate_actives += g_act
                        a_diffs += diff
                        a_root_legal_mappable += r_map
                        a_root_legals += r_leg
                        acting_deck = alive[s_m]["deck_names"][actor]
                        tags = _frame_scenarios(
                            sub_obs["global"][0],
                            sub_obs["global_player"],
                            acting_deck,
                            cfg.combo_deck_ids,
                        )
                        for tag in tags:
                            alive[s_m]["touched_scenarios"].add(tag)
                            st = scenario_stats[tag]
                            st["decisions"] += 1
                            st["action_diffs"] += diff
                            st["gate_actives"] += g_act
                            st["root_legal_mappable"] += r_map
                            st["root_legals"] += r_leg
                    else:
                        b_lat_ms.append(dt_ms)
                        b_frames += 1
                        b_gate_actives += g_act
                        b_diffs += diff
                        b_root_legal_mappable += r_map
                        b_root_legals += r_leg

            if not actions_to_step:
                break

            winners, step_errors = pool.step_resilient(actions_to_step)
            for (s_st, _wire), win, step_err in zip(actions_to_step, winners, step_errors, strict=True):
                if s_st not in alive:
                    continue
                state = alive[s_st]
                pair_id = int(state["meta"]["pair"])
                if step_err is not None:
                    pair_buckets[pair_id]["errors"] += 1
                    alive.pop(s_st, None)
                    continue
                state["steps"] += 1
                if win is not None:
                    cand_seat = state["meta"]["cand_seat"]
                    won = int(win) == cand_seat
                    if won:
                        pair_buckets[pair_id]["wins"] += 1
                    else:
                        pair_buckets[pair_id]["losses"] += 1
                    for tag in state["touched_scenarios"]:
                        st = scenario_stats[tag]
                        st["games_touched"] += 1
                        st["completed_when_touched"] += 1
                        if won:
                            st["arm_a_wins_when_touched"] += 1
                    alive.pop(s_st, None)
                elif state["steps"] >= cfg.max_steps:
                    pair_buckets[pair_id]["caps"] += 1
                    for tag in state["touched_scenarios"]:
                        scenario_stats[tag]["games_touched"] += 1
                    alive.pop(s_st, None)

    total_games = len(schedule)
    outcome_stats = summarize_pair_outcomes(list(pair_buckets.values()), reps=2000, seed=cfg.seed)
    a_lat = _latency_percentiles_ms(a_lat_ms)
    b_lat = _latency_percentiles_ms(b_lat_ms)

    scenario_summary: dict[str, dict[str, Any]] = {}
    for tag, st in scenario_stats.items():
        dec = max(1, st["decisions"])
        comp_t = st["completed_when_touched"]
        scenario_summary[tag] = {
            "decisions": st["decisions"],
            "games_touched": st["games_touched"],
            "completed_when_touched": comp_t,
            "arm_a_winrate_when_touched": round(st["arm_a_wins_when_touched"] / comp_t, 6) if comp_t > 0 else None,
            "action_diff_rate": round(st["action_diffs"] / dec, 6) if st["decisions"] > 0 else 0.0,
            "gate_active_rate": round(st["gate_actives"] / dec, 6) if st["decisions"] > 0 else 0.0,
            "root_legal_mappable_frames": st["root_legal_mappable"],
            "branch_root_legal_rate": (
                round(st["root_legals"] / st["root_legal_mappable"], 6) if st["root_legal_mappable"] > 0 else 0.0
            ),
        }

    return {
        "schema": COT_ARENA_SCHEMA,
        "matchup": f"{arm_a_label}_vs_{arm_b_label}",
        "arm_a_label": arm_a_label,
        "arm_b_label": arm_b_label,
        "arm_a_ablation_mode": getattr(wrapper_a.cot_config, "ablation_mode", "full_tree"),
        "arm_b_ablation_mode": getattr(wrapper_b.cot_config, "ablation_mode", "plain_residual"),
        "arm_a_param_count": int(sum(p.numel() for p in wrapper_a.cot_parameters())),
        "arm_b_param_count": int(sum(p.numel() for p in wrapper_b.cot_parameters())),
        "deck_pool_tag": cfg.deck_pool_tag,
        "decks_dir": str(decks_dir),
        "num_decks": len(deck_ids),
        "closed_decklist": cfg.closed_decklist,
        "payment_version": cfg.rules.payment_version,
        "num_pairs": cfg.num_pairs,
        "total_games": total_games,
        "completed_games": outcome_stats["completed_games"],
        "arm_a_wins": outcome_stats["cot_wins"],
        "arm_b_wins": outcome_stats["base_wins"],
        "cot_wins": outcome_stats["cot_wins"],
        "base_wins": outcome_stats["base_wins"],
        "caps": outcome_stats["caps"],
        "errors": outcome_stats["errors"],
        "err_rate": round(outcome_stats["errors"] / max(1, total_games), 6),
        "cap_rate": round(outcome_stats["caps"] / max(1, total_games), 6),
        "exhaustive_fallbacks": exhaustive_fallbacks,
        "arm_a_winrate": outcome_stats["cot_winrate"],
        "cot_winrate": outcome_stats["cot_winrate"],
        "net_winrate_gain_pp": outcome_stats["net_winrate_gain_pp"],
        "delta_relo": outcome_stats["delta_relo"],
        "wilson95": outcome_stats["wilson95"],
        "cluster_bootstrap_ci95": outcome_stats["cluster_bootstrap_ci95"],
        "score_rate_cap_as_draw": outcome_stats["score_rate_cap_as_draw"],
        "score_rate_net_gain_pp": outcome_stats["score_rate_net_gain_pp"],
        "score_rate_delta_relo": outcome_stats["score_rate_delta_relo"],
        "score_rate_cluster_bootstrap_ci95": outcome_stats["score_rate_cluster_bootstrap_ci95"],
        "complete_pair_count": outcome_stats["complete_pair_count"],
        "complete_pairs_winrate": outcome_stats["complete_pairs_winrate"],
        "complete_pairs_cluster_bootstrap_ci95": outcome_stats["complete_pairs_cluster_bootstrap_ci95"],
        "complete_pairs_only": outcome_stats["complete_pairs_only"],
        "pair_outcomes": outcome_stats["pair_outcomes"],
        "arm_a_step_latency_ms": a_lat,
        "arm_b_step_latency_ms": b_lat,
        "step_latency_ms": a_lat,
        "arm_a_nonforced_frames": a_frames,
        "arm_b_nonforced_frames": b_frames,
        "cot_root_legal_mappable_frames": a_root_legal_mappable,
        "arm_a_root_legal_mappable_frames": a_root_legal_mappable,
        "arm_b_root_legal_mappable_frames": b_root_legal_mappable,
        "arm_a_gate_active_rate": round(a_gate_actives / max(1, a_frames), 6),
        "arm_b_gate_active_rate": round(b_gate_actives / max(1, b_frames), 6),
        "arm_a_action_diff_vs_base": round(a_diffs / max(1, a_frames), 6),
        "arm_b_action_diff_vs_base": round(b_diffs / max(1, b_frames), 6),
        "arm_a_branch_root_legal_rate": (
            round(a_root_legals / a_root_legal_mappable, 6) if a_root_legal_mappable > 0 else 0.0
        ),
        "arm_b_branch_root_legal_rate": (
            round(b_root_legals / b_root_legal_mappable, 6) if b_root_legal_mappable > 0 else 0.0
        ),
        "scenarios": scenario_summary,
    }


@dataclass(frozen=True)
class SearchArenaConfig:
    """实验臂 S（在线置信门控搜索）vs 实验臂 A（冻结底座）真实对局评测配置

    Attributes:
        num_pairs: 同发牌双席交换对数（总对局数 = `2 * num_pairs`）。
        batch_size: 并行环境池槽位数。
        max_steps: 单局最大步数上限（超出记为 `cap`）。
        closed_decklist: 是否闭表模式（默认 `True` 走原生 `restricted_forks` 零泄露采样）。
        seed: 确定性发牌与搜索随机种子。
        num_worlds: 在线搜索采样的隐藏世界数（默认 `16`）。
        rollout_steps: 在线 CRN 续演步数（默认 `14`）。
        top_k_candidates: 候选子集策略 Top-K 数量（默认 `4`，外加强制保留 Pass/EndTurn/RevealOrFlip/Reaction）。
        min_search_margin: 置信门禁所需最小配对信息集胜率差（默认 `0.02`）。
        require_lcb_positive: 是否要求配对 Bootstrap 95% 下界严格 `> 0`（默认 `True`）。
        ci_alpha: 配对 Bootstrap 置信区间显著性水平（默认锁定 `0.05`）。
        require_wilcoxon_alpha: 非参数 Wilcoxon 检验门限（默认 `0.10`，设 `None` 仅作诊断不硬切）。
        trigger_mode: 关键局面搜索触发器（`critical_gate` / `showdown_chain_mp` / `all_nonforced`），
            100% 仅读公开信息，严禁触碰裁判。
        gate_config: `trigger_mode == "critical_gate"` 时使用的纯公开门控阈值。
        max_searches_per_game: 可选单局最大触发搜索次数上限（`None` 表示不限）。
        deck_pool_tag: 卡组池标签（如 `v136_tournament_36`）。
        combo_deck_ids: 可选显式组合技构筑集合。
        allow_banned: 加载人类/OOD 卡池时是否放开禁牌检查。
        rules: `feat4` 规则参数，默认 `pv2 + suppress + fold`。
    """

    num_pairs: int = 16
    batch_size: int = 8
    max_steps: int = 512
    closed_decklist: bool = True
    seed: int = 20261225
    num_worlds: int = 16
    rollout_steps: int = 14
    top_k_candidates: int = 4
    min_search_margin: float = 0.02
    require_lcb_positive: bool = True
    ci_alpha: float = 0.05
    require_wilcoxon_alpha: float | None = 0.10
    trigger_mode: str = "critical_gate"
    gate_config: GateConfig = GateConfig()
    max_searches_per_game: int | None = None
    deck_pool_tag: str = "v136_tournament_36"
    combo_deck_ids: frozenset[str] | None = None
    allow_banned: bool = False
    rules: Feat4Rules = Feat4Rules(payment_version=2, suppress_basic_runes=True, fold_equivalent_runes=True)

    def __post_init__(self) -> None:
        if self.num_pairs < 1 or self.batch_size < 1 or self.max_steps < 1 or self.num_worlds < 1:
            raise ValueError("num_pairs, batch_size, max_steps and num_worlds must be >= 1")
        if self.trigger_mode not in ("critical_gate", "showdown_chain_mp", "all_nonforced"):
            raise ValueError(f"unsupported trigger_mode {self.trigger_mode!r}")
        if self.max_searches_per_game is not None and self.max_searches_per_game < 0:
            raise ValueError("max_searches_per_game must be >= 0 when set")


def _summarize_search_vs_terminal_outcomes(game_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """汇总搜索预期胜率收益与终局真实胜负的对照统计"""
    completed_recs = [r for r in game_records if r.get("outcome") in ("win", "loss")]
    replaced_recs = [r for r in completed_recs if int(r.get("replacements_count", 0)) > 0]
    unreplaced_recs = [r for r in completed_recs if int(r.get("replacements_count", 0)) == 0]

    def _wr(rows: Sequence[Mapping[str, Any]]) -> float | None:
        if not rows:
            return None
        return round(sum(1 for r in rows if r["outcome"] == "win") / float(len(rows)), 6)

    won_gains = [float(r["sum_search_gain"]) for r in replaced_recs if r["outcome"] == "win"]
    lost_gains = [float(r["sum_search_gain"]) for r in replaced_recs if r["outcome"] == "loss"]

    corr: float | None = None
    if len(replaced_recs) >= 3:
        x = np.asarray([float(r["sum_search_gain"]) for r in replaced_recs], dtype=np.float64)
        y = np.asarray([1.0 if r["outcome"] == "win" else 0.0 for r in replaced_recs], dtype=np.float64)
        if float(x.std()) > 1e-12 and float(y.std()) > 1e-12:
            corr = round(float(np.corrcoef(x, y)[0, 1]), 6)

    return {
        "completed_games_tracked": len(completed_recs),
        "games_with_replacement": len(replaced_recs),
        "games_without_replacement": len(unreplaced_recs),
        "winrate_when_replaced": _wr(replaced_recs),
        "winrate_when_not_replaced": _wr(unreplaced_recs),
        "mean_sum_search_gain_on_wins": round(float(np.mean(won_gains)), 6) if won_gains else None,
        "mean_sum_search_gain_on_losses": round(float(np.mean(lost_gains)), 6) if lost_gains else None,
        "pearson_corr_sum_gain_vs_win": corr,
    }


@torch.inference_mode()
def run_search_teacher_paired_arena(
    base_model: V4Model,
    ext: Any,
    *,
    pack: Path = DEFAULT_PACK,
    decks_dir: Path = DEFAULT_DECKS,
    config: SearchArenaConfig | None = None,
    search_cfg: Any | None = None,
    trigger_fn: Any | None = None,
    device: torch.device | None = None,
    synergy_pool: Any | None = None,
) -> dict[str, Any]:
    """实验臂 S（在线置信门控多世界搜索）vs 实验臂 A（冻结底座）真实对局同发牌换席竞技场

    严格遵循实验臂 S 协议：
    - `Arm S` 席位：先用冻结 `base_model` 计算公开先验；仅在公开关键局面触发器激活时调用
      `cot_search_teacher.extract_search_teacher_for_slot(..., cfg=SearchTeacherConfig(..., referee_worlds=0))`
      （**硬强制 `referee_worlds == 0`，实战选招绝不触碰任何裁判世界！**）；仅当
      `dec.action_supervision_mask` 为 `True`（通过置信门禁）时采纳搜索最优动作，否则回退底座动作；
    - `Arm A` 席位：纯冻结 `base_model` 贪心选招；
    - 全程使用 `step_resilient()` 隔离单局引擎异常，输出 `decided / complete_pairs_only / cap_as_draw`
      三套严格一致胜率与 95% CI、触发率、门禁采纳率、替换率、`p50/mean/p95` 延迟与预期收益-终局胜负对照。

    Args:
        base_model: 冻结评估底座 `V4Model`。
        ext: Rust 桥接扩展模块。
        pack: 规则包 `.tcgpak` 路径。
        decks_dir: 构筑目录路径。
        config: 实验臂 S 竞技场配置。
        search_cfg: 可选显式 `SearchTeacherConfig`（函数内部硬强制 `referee_worlds=0`）。
        trigger_fn: 可选自定义纯公开触发器回调 `(sub_obs, seq_slice, base_lp, v_pub_prob, entropy) -> bool`。
        device: 推理设备，缺省继承 `base_model`。
        synergy_pool: 可选 `feat4.1` 协同边特征池。

    Returns:
        包含 `S vs A` 三口径胜率/CI、搜索统计、延迟分位、预期收益-终局胜负对照与场景拆解的完整报告。
    """
    from tcg_ai.games.riftbound.evaluation.cot_search_teacher import (
        SearchTeacherConfig,
        extract_search_teacher_for_slot,
    )

    cfg = config or SearchArenaConfig()
    dev = device if device is not None else next(base_model.parameters()).device
    base_model.eval()

    if search_cfg is not None:
        eff_search_cfg = replace(
            search_cfg,
            referee_worlds=0,
            referee_evaluate_all_candidates=False,
            closed_decklist=cfg.closed_decklist,
        )
    else:
        eff_search_cfg = SearchTeacherConfig(
            num_worlds=cfg.num_worlds,
            rollout_steps=cfg.rollout_steps,
            top_k_candidates=cfg.top_k_candidates,
            min_search_margin=cfg.min_search_margin,
            require_lcb_positive=cfg.require_lcb_positive,
            ci_alpha=cfg.ci_alpha,
            require_wilcoxon_alpha=cfg.require_wilcoxon_alpha,
            closed_decklist=cfg.closed_decklist,
            referee_worlds=0,
            referee_evaluate_all_candidates=False,
            seed=cfg.seed,
            rules=cfg.rules,
        )
    # 铁律硬断言：实战选招严禁触碰任何独立裁判世界！
    assert eff_search_cfg.referee_worlds == 0

    use_t28 = bool(base_model.config.transition_dim > 0)
    pool_kwargs: dict[str, Any] = {
        "known_to_viewer": not cfg.closed_decklist,
        "enable_transition": use_t28,
        "enable_privileged": False,
        "allow_banned": cfg.allow_banned,
        **cfg.rules.pool_kwargs(),
    }
    if synergy_pool is not None:
        sidecar = arena_mod.resolve_synergy_sidecar(pack)
        pool_kwargs["enable_synergy"] = True
        pool_kwargs["synergy_sidecar"] = str(sidecar)

    pool = ext.Feat4EnvPool(str(pack), str(decks_dir), cfg.batch_size, **pool_kwargs)
    scratch_pool: Any | None = None
    if not cfg.closed_decklist:
        scratch_slots = max(16, int(eff_search_cfg.num_worlds) * (int(eff_search_cfg.top_k_candidates) + 6))
        scratch_pool = ext.Feat4EnvPool(str(pack), str(decks_dir), scratch_slots, **pool_kwargs)

    deck_ids = list(pool.deck_ids)
    schedule = arena_mod._make_balanced_swap_schedule(len(deck_ids), cfg.num_pairs, cfg.seed)
    gate_module = CriticalFrameGate(cfg.gate_config)

    pair_buckets: dict[int, dict[str, int]] = {
        int(g["pair"]): {"pair_id": int(g["pair"]), "wins": 0, "losses": 0, "caps": 0, "errors": 0} for g in schedule
    }
    arm_s_lat_ms: list[float] = []
    arm_s_search_lat_ms: list[float] = []
    arm_a_lat_ms: list[float] = []
    arm_s_nonforced_frames = 0
    search_triggered_frames = 0
    search_completed_frames = 0
    search_errors = 0
    gate_accepted_frames = 0
    action_replaced_frames = 0
    exhaustive_fallbacks = 0
    step_error_samples: list[str] = []
    game_records: list[dict[str, Any]] = []

    scenario_stats: dict[str, dict[str, Any]] = {
        k: {
            "decisions": 0,
            "search_triggered": 0,
            "gate_accepted": 0,
            "action_replaced": 0,
            "games_touched": 0,
            "arm_s_wins_when_touched": 0,
            "completed_when_touched": 0,
        }
        for k in SCENARIO_KEYS
    }

    idx = 0
    while idx < len(schedule):
        chunk = schedule[idx : idx + cfg.batch_size]
        idx += len(chunk)
        pool.reset_slots([(s, g["d0"], g["d1"], g["seed"]) for s, g in enumerate(chunk)])
        alive: dict[int, dict[str, Any]] = {
            s: {
                "meta": g,
                "steps": 0,
                "searches_used": 0,
                "replacements": [],
                "touched_scenarios": set(),
                "deck_names": (deck_ids[g["d0"]], deck_ids[g["d1"]]),
            }
            for s, g in enumerate(chunk)
        }

        while alive:
            slots = sorted(alive)
            batch = pool.observe_and_legal_batch(slots, limit=4096)
            for err_item in batch.get("errors") or ():
                s_err = int(err_item[0]) if isinstance(err_item, (tuple, list)) else int(err_item)
                if s_err in alive:
                    pair_buckets[int(alive[s_err]["meta"]["pair"])]["errors"] += 1
                    alive.pop(s_err, None)

            actions_to_step: list[tuple[int, list[list[int]]]] = []
            for s_f, f_path in zip(batch.get("forced_slots", ()), batch.get("forced_paths", ()), strict=True):
                s_fi = int(s_f)
                if s_fi in alive:
                    actions_to_step.append((s_fi, [[int(x) for x in r] for r in f_path]))

            model_slots = [int(s) for s in batch.get("model_slots", ())]
            if model_slots:
                obs_all = batch["observation"]
                frame_offs = np.asarray(batch["frame_offsets"], dtype=np.int64)
                exhaustive_arr = np.asarray(batch["exhaustive"], dtype=bool)
                seqs_all = batch["sequences"]
                masks_all = batch["masks"]
                tf_all = batch.get("transition_feat")
                tv_all = batch.get("trans_valid")

                for r_i, s_m in enumerate(model_slots):
                    if s_m not in alive:
                        continue
                    a_off, b_off = int(frame_offs[r_i]), int(frame_offs[r_i + 1])
                    if (not bool(exhaustive_arr[r_i])) or b_off <= a_off:
                        exhaustive_fallbacks += 1
                        wire = _beam_fallback_single(base_model, pool, s_m, dev)
                        actions_to_step.append((s_m, wire))
                        continue

                    actor = int(obs_all["frames"][r_i, 0])
                    is_arm_s = actor == alive[s_m]["meta"]["cand_seat"]
                    t0 = time.perf_counter()
                    sub_obs = pool.observe_for_slots([s_m])
                    seq_slice, mask_slice, sub_tf, sub_tv = _slice_single_frame_actions(
                        seqs_all, masks_all, a_off, b_off, tf_all, tv_all, r_i
                    )
                    wb = adapt_batch(sub_obs, device=dev, config=base_model.config)
                    enc = base_model.encode(wb)
                    f_offs_1 = np.asarray([0, b_off - a_off], dtype=np.int64)
                    extra_kw = (
                        {"transition_feat": sub_tf, "trans_valid": sub_tv} if use_t28 and sub_tf is not None else {}
                    )
                    base_lp = base_model.decoder.score_log_probs(enc, seq_slice, f_offs_1, mask_slice, **extra_kw)
                    pick_base = int(base_lp.argmax().item())
                    paths = split_paths(seq_slice)

                    if not is_arm_s:
                        actions_to_step.append((s_m, paths[pick_base].tolist()))
                        arm_a_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                        continue

                    # Arm S 席位：纯公开触发判断 -> W 隐藏世界零裁判置信搜索 -> 通过门禁才替换底座招。
                    arm_s_nonforced_frames += 1
                    state = alive[s_m]
                    acting_deck = state["deck_names"][actor]
                    tags = _frame_scenarios(
                        sub_obs["global"][0],
                        sub_obs["global_player"],
                        acting_deck,
                        cfg.combo_deck_ids,
                    )
                    v_pub_prob = enc.v_pub_logit.detach().float().sigmoid()
                    lp_f = base_lp.detach().float()
                    entropy = (-(lp_f.exp() * lp_f).sum()).reshape(1)

                    is_post_mulligan = int(sub_obs["global"][0, _G_TURN]) >= 1
                    within_budget = is_post_mulligan and (
                        cfg.max_searches_per_game is None or state["searches_used"] < cfg.max_searches_per_game
                    )
                    if not within_budget:
                        triggered = False
                    elif trigger_fn is not None:
                        triggered = bool(trigger_fn(sub_obs, seq_slice, lp_f, v_pub_prob, entropy))
                    elif cfg.trigger_mode == "all_nonforced":
                        triggered = True
                    elif cfg.trigger_mode == "showdown_chain_mp":
                        triggered = any(t in ("showdown", "chain", "match_point_defense") for t in tags)
                    else:
                        gate_dec = gate_module(
                            wb,
                            sequences=seq_slice,
                            frame_offsets=f_offs_1,
                            transition_feat=sub_tf if use_t28 else None,
                            trans_valid=sub_tv if use_t28 else None,
                            policy_entropy=entropy,
                            v_pub_prob=v_pub_prob,
                            force_active=False,
                        )
                        triggered = bool(gate_dec.active[0].item())

                    pick_final = pick_base
                    accepted_flag = 0
                    replaced_flag = 0
                    if triggered:
                        search_triggered_frames += 1
                        state["searches_used"] += 1
                        pair_id = int(state["meta"]["pair"])
                        frame_seed = (
                            int(cfg.seed) + pair_id * 10007 + int(state["steps"]) * 131 + int(actor) * 17
                        ) & 0xFFFFFFFFFFFFFFFF
                        try:
                            dec = extract_search_teacher_for_slot(
                                pool,
                                ext,
                                base_model,
                                src_slot=s_m,
                                episode_id=f"arm_s_p{pair_id:04d}_s{int(state['meta']['cand_seat'])}",
                                series_id=f"arm_s_p{pair_id:04d}",
                                seed=frame_seed,
                                cfg=eff_search_cfg,
                                device=dev,
                                deck_name=acting_deck,
                                scratch_pool=scratch_pool,
                                source="arm_s_live",
                            )
                        except Exception as exc:
                            search_errors += 1
                            if len(step_error_samples) < 20:
                                step_error_samples.append(f"search_err(p={pair_id},step={state['steps']}): {exc}")
                            dec = None
                        if dec is not None:
                            search_completed_frames += 1
                            if bool(dec.action_supervision_mask):
                                gate_accepted_frames += 1
                                accepted_flag = 1
                                cand_pick = int(dec.fusion_audit.info_set_best_cand_idx)
                                if 0 <= cand_pick < len(paths):
                                    pick_final = cand_pick
                                    if pick_final != pick_base:
                                        action_replaced_frames += 1
                                        replaced_flag = 1
                                        state["replacements"].append(
                                            {
                                                "step": int(state["steps"]),
                                                "search_gain_vs_base": round(float(dec.search_gain_vs_base), 6),
                                                "soft_dist_search_gain_vs_base": round(
                                                    float(dec.soft_dist_search_gain_vs_base), 6
                                                ),
                                                "response_change_category": dec.response_change_category,
                                                "specialty": dec.specialty_bucket,
                                                "base_verb": (
                                                    int(dec.base_greedy_verb)
                                                    if dec.base_greedy_verb is not None
                                                    else None
                                                ),
                                                "search_verb": (
                                                    int(dec.teacher_best_verb)
                                                    if dec.teacher_best_verb is not None
                                                    else None
                                                ),
                                            }
                                        )

                    actions_to_step.append((s_m, paths[pick_final].tolist()))
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    arm_s_lat_ms.append(dt_ms)
                    if triggered:
                        arm_s_search_lat_ms.append(dt_ms)

                    for tag in tags:
                        state["touched_scenarios"].add(tag)
                        st = scenario_stats[tag]
                        st["decisions"] += 1
                        st["search_triggered"] += int(triggered)
                        st["gate_accepted"] += accepted_flag
                        st["action_replaced"] += replaced_flag

            if not actions_to_step:
                break

            winners, step_errors = pool.step_resilient(actions_to_step)
            for (s_st, _wire), win, step_err in zip(actions_to_step, winners, step_errors, strict=True):
                if s_st not in alive:
                    continue
                state = alive[s_st]
                pair_id = int(state["meta"]["pair"])
                if step_err is not None:
                    pair_buckets[pair_id]["errors"] += 1
                    if len(step_error_samples) < 20:
                        step_error_samples.append(f"step_err(p={pair_id},step={state['steps']}): {step_err}")
                    alive.pop(s_st, None)
                    continue
                state["steps"] += 1
                if win is not None:
                    cand_seat = state["meta"]["cand_seat"]
                    won = int(win) == cand_seat
                    if won:
                        pair_buckets[pair_id]["wins"] += 1
                    else:
                        pair_buckets[pair_id]["losses"] += 1
                    for tag in state["touched_scenarios"]:
                        st = scenario_stats[tag]
                        st["games_touched"] += 1
                        st["completed_when_touched"] += 1
                        if won:
                            st["arm_s_wins_when_touched"] += 1
                    reps_list = state["replacements"]
                    game_records.append(
                        {
                            "pair_id": pair_id,
                            "cand_seat": int(cand_seat),
                            "outcome": "win" if won else "loss",
                            "steps": int(state["steps"]),
                            "searches_used": int(state["searches_used"]),
                            "replacements_count": len(reps_list),
                            "sum_search_gain": round(sum(r["search_gain_vs_base"] for r in reps_list), 6),
                            "max_search_gain": (
                                round(max(r["search_gain_vs_base"] for r in reps_list), 6) if reps_list else 0.0
                            ),
                            "replacements": reps_list,
                        }
                    )
                    alive.pop(s_st, None)
                elif state["steps"] >= cfg.max_steps:
                    pair_buckets[pair_id]["caps"] += 1
                    for tag in state["touched_scenarios"]:
                        scenario_stats[tag]["games_touched"] += 1
                    reps_list = state["replacements"]
                    game_records.append(
                        {
                            "pair_id": pair_id,
                            "cand_seat": int(state["meta"]["cand_seat"]),
                            "outcome": "cap",
                            "steps": int(state["steps"]),
                            "searches_used": int(state["searches_used"]),
                            "replacements_count": len(reps_list),
                            "sum_search_gain": round(sum(r["search_gain_vs_base"] for r in reps_list), 6),
                            "max_search_gain": (
                                round(max(r["search_gain_vs_base"] for r in reps_list), 6) if reps_list else 0.0
                            ),
                            "replacements": reps_list,
                        }
                    )
                    alive.pop(s_st, None)

    total_games = len(schedule)
    outcome_stats = summarize_pair_outcomes(list(pair_buckets.values()), reps=2000, seed=cfg.seed)
    s_lat = _latency_percentiles_ms(arm_s_lat_ms)
    s_search_lat = _latency_percentiles_ms(arm_s_search_lat_ms)
    a_lat = _latency_percentiles_ms(arm_a_lat_ms)

    scenario_summary: dict[str, dict[str, Any]] = {}
    for tag, st in scenario_stats.items():
        dec = max(1, st["decisions"])
        comp_t = st["completed_when_touched"]
        scenario_summary[tag] = {
            "decisions": st["decisions"],
            "games_touched": st["games_touched"],
            "completed_when_touched": comp_t,
            "arm_s_winrate_when_touched": round(st["arm_s_wins_when_touched"] / comp_t, 6) if comp_t > 0 else None,
            "search_trigger_rate": round(st["search_triggered"] / dec, 6) if st["decisions"] > 0 else 0.0,
            "confidence_gate_accept_rate": (
                round(st["gate_accepted"] / st["search_triggered"], 6) if st["search_triggered"] > 0 else 0.0
            ),
            "action_replace_rate": round(st["action_replaced"] / dec, 6) if st["decisions"] > 0 else 0.0,
        }

    return {
        "schema": COT_ARENA_SCHEMA,
        "matchup": "Arm_S_vs_Arm_A",
        "arm_id": "S",
        "deck_pool_tag": cfg.deck_pool_tag,
        "decks_dir": str(decks_dir),
        "num_decks": len(deck_ids),
        "closed_decklist": cfg.closed_decklist,
        "payment_version": cfg.rules.payment_version,
        "arm_s_protocol": {
            "referee_worlds": int(eff_search_cfg.referee_worlds),
            "num_worlds": int(eff_search_cfg.num_worlds),
            "rollout_steps": int(eff_search_cfg.rollout_steps),
            "top_k_candidates": int(eff_search_cfg.top_k_candidates),
            "min_search_margin": float(eff_search_cfg.min_search_margin),
            "require_lcb_positive": bool(eff_search_cfg.require_lcb_positive),
            "ci_alpha": float(eff_search_cfg.ci_alpha),
            "require_wilcoxon_alpha": eff_search_cfg.require_wilcoxon_alpha,
            "trigger_mode": cfg.trigger_mode,
            "max_searches_per_game": cfg.max_searches_per_game,
        },
        "num_pairs": cfg.num_pairs,
        "total_games": total_games,
        "completed_games": outcome_stats["completed_games"],
        "arm_s_wins": outcome_stats["cot_wins"],
        "arm_a_wins": outcome_stats["base_wins"],
        "cot_wins": outcome_stats["cot_wins"],
        "base_wins": outcome_stats["base_wins"],
        "caps": outcome_stats["caps"],
        "errors": outcome_stats["errors"],
        "err_rate": round(outcome_stats["errors"] / max(1, total_games), 6),
        "cap_rate": round(outcome_stats["caps"] / max(1, total_games), 6),
        "exhaustive_fallbacks": exhaustive_fallbacks,
        "arm_s_winrate": outcome_stats["cot_winrate"],
        "cot_winrate": outcome_stats["cot_winrate"],
        "net_winrate_gain_pp": outcome_stats["net_winrate_gain_pp"],
        "delta_relo": outcome_stats["delta_relo"],
        "wilson95": outcome_stats["wilson95"],
        "cluster_bootstrap_ci95": outcome_stats["cluster_bootstrap_ci95"],
        "score_rate_cap_as_draw": outcome_stats["score_rate_cap_as_draw"],
        "score_rate_net_gain_pp": outcome_stats["score_rate_net_gain_pp"],
        "score_rate_delta_relo": outcome_stats["score_rate_delta_relo"],
        "score_rate_cluster_bootstrap_ci95": outcome_stats["score_rate_cluster_bootstrap_ci95"],
        "complete_pair_count": outcome_stats["complete_pair_count"],
        "complete_pairs_winrate": outcome_stats["complete_pairs_winrate"],
        "complete_pairs_cluster_bootstrap_ci95": outcome_stats["complete_pairs_cluster_bootstrap_ci95"],
        "complete_pairs_only": outcome_stats["complete_pairs_only"],
        "pair_outcomes": outcome_stats["pair_outcomes"],
        "arm_s_nonforced_frames": arm_s_nonforced_frames,
        "search_triggered_frames": search_triggered_frames,
        "search_trigger_rate": round(search_triggered_frames / max(1, arm_s_nonforced_frames), 6),
        "search_completed_frames": search_completed_frames,
        "search_errors": search_errors,
        "confidence_gate_accepted_frames": gate_accepted_frames,
        "confidence_gate_accept_rate": (
            round(gate_accepted_frames / search_triggered_frames, 6) if search_triggered_frames > 0 else 0.0
        ),
        "action_replaced_frames": action_replaced_frames,
        "action_replace_rate": round(action_replaced_frames / max(1, arm_s_nonforced_frames), 6),
        "action_replace_rate_given_triggered": (
            round(action_replaced_frames / search_triggered_frames, 6) if search_triggered_frames > 0 else 0.0
        ),
        "arm_s_step_latency_ms": s_lat,
        "arm_s_search_step_latency_ms": s_search_lat,
        "arm_a_step_latency_ms": a_lat,
        "step_latency_ms": s_lat,
        "base_step_latency_ms": a_lat,
        "search_vs_terminal_outcome": _summarize_search_vs_terminal_outcomes(game_records),
        "game_search_outcomes": game_records,
        "error_samples": step_error_samples,
        "scenarios": scenario_summary,
    }


@torch.inference_mode()
def run_search_teacher_endgame_terminal_eval(
    base_model: V4Model,
    ext: Any,
    snapshots: Sequence[Mapping[str, Any]],
    *,
    pack: Path = DEFAULT_PACK,
    decks_dir: Path = DEFAULT_DECKS,
    config: SearchArenaConfig | None = None,
    search_cfg: Any | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """从指定残局快照起点成对续演至终局，对照实验臂 S（根步置信搜索）vs 实验臂 A（底座）的终局真实胜负

    每条快照含 `case_id`、`snapshot_blob`（`pool.save_snapshot` 产出字节）及可选 `root_actor`；
    两条并行槽从完全一致的残局快照出发，根步分别走 Arm S（严格 `referee_worlds=0`）与 Arm A，
    后续双方均由冻结 `base_model` 贪心续演至终局（全程 `step_resilient()`）。

    Args:
        base_model: 冻结评估底座 `V4Model`。
        ext: Rust 桥接扩展模块。
        snapshots: 残局快照字典序列（`case_id`, `snapshot_blob`, 可选 `root_actor`）。
        pack: 规则包 `.tcgpak` 路径。
        decks_dir: 构筑目录路径。
        config: 实验臂 S 配置。
        search_cfg: 可选 `SearchTeacherConfig`（硬强制 `referee_worlds=0`）。
        device: 推理设备。

    Returns:
        包含逐案终局胜负对比、根步替换率与双口径净胜率差的审计报告。
    """
    from tcg_ai.games.riftbound.evaluation.cot_search_teacher import (
        SearchTeacherConfig,
        extract_search_teacher_for_slot,
    )

    cfg = config or SearchArenaConfig(num_pairs=1, batch_size=2)
    dev = device if device is not None else next(base_model.parameters()).device
    base_model.eval()
    eff_search_cfg = (
        replace(
            search_cfg,
            referee_worlds=0,
            referee_evaluate_all_candidates=False,
            closed_decklist=cfg.closed_decklist,
        )
        if search_cfg is not None
        else SearchTeacherConfig(
            num_worlds=cfg.num_worlds,
            rollout_steps=cfg.rollout_steps,
            top_k_candidates=cfg.top_k_candidates,
            min_search_margin=cfg.min_search_margin,
            require_lcb_positive=cfg.require_lcb_positive,
            ci_alpha=cfg.ci_alpha,
            require_wilcoxon_alpha=cfg.require_wilcoxon_alpha,
            closed_decklist=cfg.closed_decklist,
            referee_worlds=0,
            referee_evaluate_all_candidates=False,
            seed=cfg.seed,
            rules=cfg.rules,
        )
    )
    assert eff_search_cfg.referee_worlds == 0

    use_t28 = bool(base_model.config.transition_dim > 0)
    pool_kwargs: dict[str, Any] = {
        "known_to_viewer": not cfg.closed_decklist,
        "enable_transition": use_t28,
        "enable_privileged": False,
        "allow_banned": cfg.allow_banned,
        **cfg.rules.pool_kwargs(),
    }
    pool = ext.Feat4EnvPool(str(pack), str(decks_dir), 2, **pool_kwargs)
    scratch_pool: Any | None = None
    if not cfg.closed_decklist:
        scratch_slots = max(16, int(eff_search_cfg.num_worlds) * (int(eff_search_cfg.top_k_candidates) + 6))
        scratch_pool = ext.Feat4EnvPool(str(pack), str(decks_dir), scratch_slots, **pool_kwargs)

    def _play_to_terminal(slot: int, root_actor: int, first_wire: list[list[int]] | None) -> tuple[str, int]:
        steps = 0
        if first_wire is not None:
            wins, errs = pool.step_resilient([(slot, first_wire)])
            if errs[0] is not None:
                return "error", steps
            steps += 1
            if wins[0] is not None:
                return ("win" if int(wins[0]) == root_actor else "loss"), steps
        while steps < cfg.max_steps:
            b = pool.observe_and_legal_batch([slot], limit=4096)
            if b.get("errors"):
                return "error", steps
            if len(b.get("forced_slots", ())) > 0:
                wire = [[int(x) for x in r] for r in b["forced_paths"][0]]
            elif len(b.get("model_slots", ())) > 0:
                if (not bool(b["exhaustive"][0])) or int(b["frame_offsets"][1]) <= int(b["frame_offsets"][0]):
                    wire = _beam_fallback_single(base_model, pool, slot, dev)
                else:
                    sub_obs = pool.observe_for_slots([slot])
                    seq_s, mask_s, sub_tf, sub_tv = _slice_single_frame_actions(
                        b["sequences"],
                        b["masks"],
                        int(b["frame_offsets"][0]),
                        int(b["frame_offsets"][1]),
                        b.get("transition_feat"),
                        b.get("trans_valid"),
                        0,
                    )
                    wb = adapt_batch(sub_obs, device=dev, config=base_model.config)
                    enc = base_model.encode(wb)
                    extra_kw = (
                        {"transition_feat": sub_tf, "trans_valid": sub_tv} if use_t28 and sub_tf is not None else {}
                    )
                    lp = base_model.decoder.score_log_probs(
                        enc,
                        seq_s,
                        np.asarray([0, int(b["frame_offsets"][1]) - int(b["frame_offsets"][0])], dtype=np.int64),
                        mask_s,
                        **extra_kw,
                    )
                    paths = split_paths(seq_s)
                    wire = paths[int(lp.argmax().item())].tolist()
            else:
                return "error", steps
            wins, errs = pool.step_resilient([(slot, wire)])
            if errs[0] is not None:
                return "error", steps
            steps += 1
            if wins[0] is not None:
                return ("win" if int(wins[0]) == root_actor else "loss"), steps
        return "cap", steps

    case_rows: list[dict[str, Any]] = []
    s_wins = 0
    a_wins = 0
    s_better = 0
    a_better = 0
    replaced_cnt = 0

    for c_idx, item in enumerate(snapshots):
        case_id = str(item.get("case_id", f"endgame_{c_idx:04d}"))
        blob = item["snapshot_blob"]
        pool.load_snapshot_exact(0, blob)
        pool.load_snapshot_exact(1, blob)
        obs0 = pool.observe_for_slots([0])
        root_actor = int(item["root_actor"]) if item.get("root_actor") is not None else int(obs0["frames"][0, 0])

        b0 = pool.observe_and_legal_batch([0], limit=4096)
        root_paths = split_paths(b0["sequences"]) if len(b0.get("model_slots", ())) > 0 else []
        if len(root_paths) < 2:
            continue

        f_offs_1 = np.asarray([0, len(root_paths)], dtype=np.int64)
        seq_s, mask_s, sub_tf, sub_tv = _slice_single_frame_actions(
            b0["sequences"], b0["masks"], 0, len(root_paths), b0.get("transition_feat"), b0.get("trans_valid"), 0
        )
        wb = adapt_batch(obs0, device=dev, config=base_model.config)
        enc = base_model.encode(wb)
        extra_kw = {"transition_feat": sub_tf, "trans_valid": sub_tv} if use_t28 and sub_tf is not None else {}
        base_lp = base_model.decoder.score_log_probs(enc, seq_s, f_offs_1, mask_s, **extra_kw)
        pick_base = int(base_lp.argmax().item())

        dec = extract_search_teacher_for_slot(
            pool,
            ext,
            base_model,
            src_slot=0,
            episode_id=case_id,
            series_id=case_id,
            seed=(int(cfg.seed) + c_idx * 9973) & 0xFFFFFFFFFFFFFFFF,
            cfg=eff_search_cfg,
            device=dev,
            scratch_pool=scratch_pool,
            source="arm_s_endgame_terminal",
        )
        pick_s = pick_base
        accepted = False
        search_gain = 0.0
        if dec is not None:
            search_gain = float(dec.search_gain_vs_base)
            if bool(dec.action_supervision_mask):
                accepted = True
                cand_pick = int(dec.fusion_audit.info_set_best_cand_idx)
                if 0 <= cand_pick < len(root_paths):
                    pick_s = cand_pick

        replaced = pick_s != pick_base
        if replaced:
            replaced_cnt += 1
        out_s, steps_s = _play_to_terminal(0, root_actor, root_paths[pick_s].tolist())
        out_a, steps_a = _play_to_terminal(1, root_actor, root_paths[pick_base].tolist())
        if out_s == "win":
            s_wins += 1
        if out_a == "win":
            a_wins += 1
        if out_s == "win" and out_a == "loss":
            s_better += 1
        elif out_s == "loss" and out_a == "win":
            a_better += 1

        case_rows.append(
            {
                "case_id": case_id,
                "root_actor": root_actor,
                "gate_accepted": accepted,
                "action_replaced": replaced,
                "search_gain_vs_base": round(search_gain, 6),
                "arm_s_outcome": out_s,
                "arm_a_outcome": out_a,
                "arm_s_steps": steps_s,
                "arm_a_steps": steps_a,
            }
        )

    n_cases = len(case_rows)
    return {
        "schema": COT_ARENA_SCHEMA,
        "mode": "endgame_terminal_eval",
        "referee_worlds": int(eff_search_cfg.referee_worlds),
        "num_cases": n_cases,
        "replaced_cases": replaced_cnt,
        "replace_rate": round(replaced_cnt / max(1, n_cases), 6),
        "arm_s_wins": s_wins,
        "arm_a_wins": a_wins,
        "arm_s_winrate": round(s_wins / max(1, n_cases), 6) if n_cases > 0 else 0.5,
        "arm_a_winrate": round(a_wins / max(1, n_cases), 6) if n_cases > 0 else 0.5,
        "net_terminal_win_gain_pp": round(((s_wins - a_wins) / max(1, n_cases)) * 100.0, 3) if n_cases > 0 else 0.0,
        "arm_s_flipped_to_win": s_better,
        "arm_s_flipped_to_loss": a_better,
        "cases": case_rows,
    }


def compute_seven_arm_contrasts(
    arm_reports: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """计算 7 臂消融（A–G）的 4 组强制裁决差分：`E vs B`、`F vs E`、`G vs B` 与 `F vs G`

    Args:
        arm_reports: 以臂编号（如 `"B"`, `"E"`, `"F"`, `"G"`）为键的评测结果字典，
            每项包含 `arena`（`run_cot_paired_arena` 输出）及可选 `e5_1`（`evaluate_cot_on_e5_1` 输出）。

    Returns:
        结构化 4 组关键差分报告列表（含胜率差、`ΔR-Elo`、延迟差、参数量比及 `F vs G` 门禁裁决）。
    """
    contrasts: list[dict[str, Any]] = []
    for cand_arm, ref_arm, desc_zh in KEY_ABLATION_CONTRASTS:
        if cand_arm not in arm_reports or ref_arm not in arm_reports:
            continue
        c_rep = arm_reports[cand_arm]
        r_rep = arm_reports[ref_arm]
        c_arena = c_rep.get("arena", c_rep)
        r_arena = r_rep.get("arena", r_rep)

        c_wr = float(c_arena["cot_winrate"])
        r_wr = float(r_arena["cot_winrate"])
        delta_pp = round((c_wr - r_wr) * 100.0, 3)
        delta_relo = round(float(c_arena["delta_relo"]) - float(r_arena["delta_relo"]), 2)

        c_p50 = float(c_arena.get("step_latency_ms", {}).get("p50", c_arena.get("avg_step_ms_cot", 0.0)))
        r_p50 = float(r_arena.get("step_latency_ms", {}).get("p50", r_arena.get("avg_step_ms_cot", 0.0)))
        c_params = int(c_arena.get("cot_param_count", 0))
        r_params = int(r_arena.get("cot_param_count", 0))
        param_diff_pct = (
            round(abs(c_params - r_params) * 100.0 / max(1, r_params), 2) if (c_params > 0 and r_params > 0) else None
        )

        c_e5 = c_rep.get("e5_1")
        r_e5 = r_rep.get("e5_1")
        delta_e5_net_flips: int | None = None
        if c_e5 is not None and r_e5 is not None:
            delta_e5_net_flips = int(c_e5["all_action_decision_quality"]["net_flip_count"]) - int(
                r_e5["all_action_decision_quality"]["net_flip_count"]
            )

        paired_diff: dict[str, Any] | None = None
        if c_arena.get("pair_outcomes") and r_arena.get("pair_outcomes"):
            c_ids = {int(row["pair_id"]) for row in c_arena["pair_outcomes"]}
            r_ids = {int(row["pair_id"]) for row in r_arena["pair_outcomes"]}
            if c_ids & r_ids:
                paired_diff = compute_paired_arm_diff_ci95(c_arena, r_arena)

        verdict = "POSITIVE" if delta_pp > 0.0 else ("TIE" if delta_pp == 0.0 else "NEGATIVE")
        contrasts.append(
            {
                "contrast": f"{cand_arm}_vs_{ref_arm}",
                "cand_arm": cand_arm,
                "ref_arm": ref_arm,
                "description_zh": desc_zh,
                "cand_winrate": round(c_wr, 6),
                "ref_winrate": round(r_wr, 6),
                "delta_winrate_pp": delta_pp,
                "delta_relo": delta_relo,
                "cand_p50_ms": round(c_p50, 3),
                "ref_p50_ms": round(r_p50, 3),
                "delta_p50_ms": round(c_p50 - r_p50, 3),
                "param_diff_pct": param_diff_pct,
                "delta_e5_1_net_flips": delta_e5_net_flips,
                "paired_diff_ci95": paired_diff,
                "verdict": verdict,
                "is_mainline_merge_gate": (cand_arm == "F" and ref_arm == "G"),
            }
        )
    return contrasts


def evaluate_dual_sided_response_guard(
    ben_sum: Mapping[str, Any],
    tgt_sum: Mapping[str, Any],
    pos_sum: Mapping[str, Any],
    rest_sum: Mapping[str, Any],
    holdout_sum: Mapping[str, Any],
) -> dict[str, Any]:
    """评估 E5.1 双侧响应守卫，严格区分「零退化（NO_REGRESSION_ONLY）」与「真实能力提升（GAIN_VERIFIED）」

    - `no_regression_guard_passed`: `beneficiary_vpub`、`target_choice` 零退化，
      且 `chain_positive_react` 无退化或单边 Pass 崩塌；
    - `capability_gain_verified`: 通过零退化守卫的前提下，满足以下任一真实能力提升条件：
      1. `chain_positive_react` 严格净提升（`net_flip_count > 0`）；
      2. `human_holdout` 独立冻结留出难题净提升（`net_flip_count > 0`）；
      3. 双侧综合净提升（`pos_net + rest_net > 0`）且积极反制非零（`pos_cot_hits > 0`）；
    - `verdict_label`: `"GAIN_VERIFIED"` / `"NO_REGRESSION_ONLY"` / `"REGRESSION_FAIL"`；
      绝不再对 `chain_positive_react == 0` 且 `human_holdout == 0` 的模型贴误导性绿色 `PASS`！
    - 保留 `pass_bias_guard_ok`（等于 `no_regression_guard_passed`）兼容既有读取逻辑。
    """
    ben_regressed = int(ben_sum["net_flip_count"]) < 0 or int(ben_sum["harmful_flips"]) > 0
    tgt_regressed = int(tgt_sum["net_flip_count"]) < 0 or int(tgt_sum["harmful_flips"]) > 0
    pos_regressed = int(pos_sum["net_flip_count"]) < 0 or int(pos_sum["harmful_flips"]) > 0
    rest_improved = int(rest_sum["net_flip_count"]) > 0

    no_regression = not (ben_regressed or tgt_regressed or pos_regressed)

    pos_improved = int(pos_sum["net_flip_count"]) > 0
    holdout_improved = int(holdout_sum["net_flip_count"]) > 0
    dual_net_with_nonzero_pos = (
        int(pos_sum["net_flip_count"]) + int(rest_sum["net_flip_count"]) > 0 and int(pos_sum["cot_hits"]) > 0
    )
    capability_gain = bool(no_regression and (pos_improved or holdout_improved or dual_net_with_nonzero_pos))

    if not no_regression:
        verdict_label = "REGRESSION_FAIL"
        if pos_regressed and rest_improved:
            reason_zh = (
                f"警报：疑似单边 Pass 偏置（克制让过净增 {int(rest_sum['net_flip_count']):+d}，"
                f"但积极反制净退化 {int(pos_sum['net_flip_count']):+d} / 改坏 {int(pos_sum['harmful_flips'])} 题）！"
            )
        else:
            bad_parts: list[str] = []
            if pos_regressed:
                bad_parts.append(
                    f"积极反制退化（净 {int(pos_sum['net_flip_count']):+d}, 改坏 {int(pos_sum['harmful_flips'])}）"
                )
            if tgt_regressed:
                bad_parts.append(
                    f"目标选择退化（净 {int(tgt_sum['net_flip_count']):+d}, 改坏 {int(tgt_sum['harmful_flips'])}）"
                )
            if ben_regressed:
                bad_parts.append(
                    f"受益方价值退化（净 {int(ben_sum['net_flip_count']):+d}, 改坏 {int(ben_sum['harmful_flips'])}）"
                )
            reason_zh = "警报：回归失败——" + "；".join(bad_parts) + "。"
    elif capability_gain:
        verdict_label = "GAIN_VERIFIED"
        reason_zh = (
            f"能力提升已验证（GAIN_VERIFIED）：零退化且实现真实提升（积极反制 {int(pos_sum['cot_hits'])}/"
            f"{int(pos_sum['total'])} [{int(pos_sum['net_flip_count']):+d}]，留出难题 "
            f"{int(holdout_sum['cot_hits'])}/{int(holdout_sum['total'])} [{int(holdout_sum['net_flip_count']):+d}]）。"
        )
    else:
        verdict_label = "NO_REGRESSION_ONLY"
        reason_zh = (
            f"仅零退化未证实能力提升（NO_REGRESSION_ONLY）：未发生回归，但积极反制仍为 "
            f"{int(pos_sum['cot_hits'])}/{int(pos_sum['total'])} 且独立留出难题仍为 "
            f"{int(holdout_sum['cot_hits'])}/{int(holdout_sum['total'])}。"
        )

    return {
        "no_regression_guard_passed": no_regression,
        "capability_gain_verified": capability_gain,
        "verdict_label": verdict_label,
        "pass_bias_guard_ok": no_regression,
        "reason_zh": reason_zh,
        "chain_positive_react_acc": pos_sum["cot_acc"],
        "response_restraint_pass_acc": rest_sum["cot_acc"],
        "human_holdout_restraint_acc": holdout_sum["cot_acc"],
    }


def _pack_pair_npz_for_cot(
    pair_npz: Path,
    transition_dim: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray | None, np.ndarray | None, bool]:
    with np.load(pair_npz, allow_pickle=False) as pair:
        pref_p = np.asarray(pair["preferred_path"], dtype=np.uint64).reshape(-1, 4)
        pref_ms = np.asarray(pair["preferred_mask_syms"], dtype=np.uint64).reshape(-1, 4)
        pref_ml = np.asarray(pair["preferred_mask_lens"], dtype=np.int64)
        disf_p = np.asarray(pair["disfavored_path"], dtype=np.uint64).reshape(-1, 4)
        disf_ms = np.asarray(pair["disfavored_mask_syms"], dtype=np.uint64).reshape(-1, 4)
        disf_ml = np.asarray(pair["disfavored_mask_lens"], dtype=np.int64)
        tf: np.ndarray | None = None
        tv: np.ndarray | None = None
        used_t28 = False
        if transition_dim > 0:
            if "transition_feat" in pair:
                tf = np.asarray(pair["transition_feat"], dtype=np.float32)
                tv = (
                    np.asarray(pair["trans_valid"], dtype=bool).reshape(-1)[:1]
                    if "trans_valid" in pair
                    else np.asarray([True], dtype=bool)
                )
                used_t28 = bool(tv[0])
            else:
                tf = np.zeros((2, transition_dim), dtype=np.float32)
                tv = np.asarray([False], dtype=bool)
    seqs = {
        "offsets": np.asarray([0, len(pref_p), len(pref_p) + len(disf_p)], dtype=np.uint64),
        "symbols": np.concatenate([pref_p, disf_p], axis=0),
    }
    mask_lens = np.concatenate([pref_ml, disf_ml], axis=0)
    masks = {
        "offsets": np.concatenate([np.zeros(1, dtype=np.uint64), np.cumsum(mask_lens, dtype=np.uint64)]),
        "symbols": np.concatenate([pref_ms, disf_ms], axis=0),
    }
    return seqs, masks, tf, tv, used_t28


def _pack_all_legal_npz_for_cot(
    all_npz: Path,
    transition_dim: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray | None, np.ndarray | None, int, bool]:
    with np.load(all_npz, allow_pickle=False) as buf:
        seqs = {
            "offsets": np.asarray(buf["seq_offsets"], dtype=np.uint64),
            "symbols": np.asarray(buf["seq_symbols"], dtype=np.uint64),
        }
        masks = {
            "offsets": np.asarray(buf["mask_offsets"], dtype=np.uint64),
            "symbols": np.asarray(buf["mask_symbols"], dtype=np.uint64),
        }
        pass_idx = int(np.asarray(buf["pass_index"], dtype=np.int64).reshape(-1)[0])
        num_paths = len(seqs["offsets"]) - 1
        tf: np.ndarray | None = None
        tv: np.ndarray | None = None
        used_t28 = False
        if transition_dim > 0:
            if "transition_feat" in buf:
                tf = np.asarray(buf["transition_feat"], dtype=np.float32)
                tv = (
                    np.asarray(buf["trans_valid"], dtype=bool).reshape(-1)[:1]
                    if "trans_valid" in buf
                    else np.asarray([True], dtype=bool)
                )
                used_t28 = bool(tv[0])
            else:
                tf = np.zeros((num_paths, transition_dim), dtype=np.float32)
                tv = np.asarray([False], dtype=bool)
    return seqs, masks, tf, tv, pass_idx, used_t28


@torch.inference_mode()
def evaluate_cot_on_e5_1(
    wrapper: BeliefPlanCoTWrapper,
    suite_dir: Path,
    device: torch.device,
    *,
    force_gate: bool = False,
    synergy_pool: Any | None = None,
) -> dict[str, Any]:
    """在 E5.1 上双侧分列评测积极反制 vs 克制让过（含独立留出切分与反单边 Pass 偏置守卫）"""
    manifest = json.loads((suite_dir / "e5_1_manifest.json").read_text(encoding="utf-8-sig"))
    base_model = wrapper.base_model
    t_dim = int(base_model.config.transition_dim)
    wrapper.eval()

    def _run_action_frame(
        obs_rel: str,
        pair_rel: str | None,
        all_rel: str | None,
        eval_mode: str,
    ) -> dict[str, Any]:
        obs = _load_obs_npz(suite_dir / obs_rel)
        use_full = bool(all_rel and (suite_dir / all_rel).is_file() and eval_mode != "exact_pair")
        if use_full:
            assert all_rel is not None
            seqs, masks, tf, tv, pass_idx, used_t28 = _pack_all_legal_npz_for_cot(suite_dir / all_rel, t_dim)
            n_paths = len(seqs["offsets"]) - 1
        else:
            assert pair_rel is not None
            seqs, masks, tf, tv, used_t28 = _pack_pair_npz_for_cot(suite_dir / pair_rel, t_dim)
            pass_idx = 0
            n_paths = 2
        f_offs = np.asarray([0, n_paths], dtype=np.int64)
        if base_model.config.num_syn_bits:
            if synergy_pool is None:
                raise ValueError("feat4.1 E5.1 CoT evaluation requires synergy_pool")
            obs = dict(obs)
            synergy_pool.enrich_obs_synergy(obs, sequences=seqs, frame_offsets=f_offs.tolist())
        wb = adapt_batch(obs, device=device, config=base_model.config)
        out = wrapper(
            wb,
            sequences=seqs,
            frame_offsets=f_offs,
            masks=masks,
            transition_feat=tf,
            trans_valid=tv,
            force_gate=force_gate,
        )
        assert out.log_pi_final is not None and out.base_scores is not None
        lp_base = out.base_scores.log_pi.float().cpu().numpy()
        lp_cot = out.log_pi_final.float().cpu().numpy()
        if use_full:
            others = [i for i in range(n_paths) if i != pass_idx]
            m_base = float(lp_base[pass_idx] - max(lp_base[i] for i in others))
            m_cot = float(lp_cot[pass_idx] - max(lp_cot[i] for i in others))
        else:
            m_base = float(lp_base[0] - lp_base[1])
            m_cot = float(lp_cot[0] - lp_cot[1])
        base_hit = m_base > 0.0
        cot_hit = m_cot > 0.0
        return {
            "base_hit": base_hit,
            "cot_hit": cot_hit,
            "base_margin": round(m_base, 6),
            "cot_margin": round(m_cot, 6),
            "margin_delta": round(m_cot - m_base, 6),
            "correct_flip": (not base_hit) and cot_hit,
            "harmful_flip": base_hit and (not cot_hit),
            "gate_active": bool(out.gate.active[0].item()),
            "used_real_trans28": used_t28,
        }

    ben_rows: list[dict[str, Any]] = []
    for pair in manifest["beneficiary_vpub_pairs"]:
        res_pair: dict[str, tuple[float, float]] = {}
        for key in ("winner_view", "loser_view"):
            obs = _load_obs_npz(suite_dir / pair[key]["obs_file"])
            if base_model.config.num_syn_bits and synergy_pool is not None:
                obs = dict(obs)
                synergy_pool.enrich_obs_synergy(obs)
            wb = adapt_batch(obs, device=device, config=base_model.config)
            out = wrapper(wb, force_gate=force_gate)
            vb = float(out.base_world.v_pub_logit.float().sigmoid().item())
            vc = float(out.v_pub_logit_final.float().sigmoid().item())
            res_pair[key] = (vb, vc)
        b_hit = res_pair["winner_view"][0] > 0.5 > res_pair["loser_view"][0]
        c_hit = res_pair["winner_view"][1] > 0.5 > res_pair["loser_view"][1]
        ben_rows.append(
            {
                "pair_id": pair["pair_id"],
                "base_hit": b_hit,
                "cot_hit": c_hit,
                "correct_flip": (not b_hit) and c_hit,
                "harmful_flip": b_hit and (not c_hit),
            }
        )

    tgt_rows = [
        {"pair_id": p["pair_id"], **_run_action_frame(p["obs_file"], p["pair_file"], None, "exact_pair")}
        for p in manifest["target_choice_pairs"]
    ]
    pos_rows = [
        {"case_id": c["case_id"], **_run_action_frame(c["obs_file"], c["pair_file"], None, "exact_pair")}
        for c in manifest["chain_positive_react_cases"]
    ]

    rest_rows: list[dict[str, Any]] = []
    for c in manifest["response_restraint_pass_cases"]:
        if not c.get("obs_file") or (not c.get("pair_file") and not c.get("all_legal_file")):
            continue
        r = _run_action_frame(
            c["obs_file"],
            c.get("pair_file"),
            c.get("all_legal_file"),
            str(c.get("eval_mode", "exact_pair")),
        )
        rest_rows.append(
            {
                "case_id": c["case_id"],
                "origin": c["origin"],
                "game_id": c.get("game_id", ""),
                "phase_tag": c.get("phase_tag", "chain"),
                "split": c.get("split", "holdout"),
                "is_human_innovation": bool(c.get("is_human_innovation", False)),
                "pool_weight": float(c.get("pool_weight", 1.0)),
                **r,
            }
        )

    def _summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        b_hits = sum(int(bool(r["base_hit"])) for r in rows)
        c_hits = sum(int(bool(r["cot_hit"])) for r in rows)
        c_flips = sum(int(bool(r["correct_flip"])) for r in rows)
        h_flips = sum(int(bool(r["harmful_flip"])) for r in rows)
        return {
            "total": n,
            "base_hits": b_hits,
            "cot_hits": c_hits,
            "base_acc": round(b_hits / max(1, n), 6) if n > 0 else None,
            "cot_acc": round(c_hits / max(1, n), 6) if n > 0 else None,
            "correct_flips": c_flips,
            "harmful_flips": h_flips,
            "net_flip_count": c_flips - h_flips,
            "correct_flip_rate": round(c_flips / max(1, n), 6) if n > 0 else 0.0,
            "harmful_flip_rate": round(h_flips / max(1, n), 6) if n > 0 else 0.0,
            "net_flip_gain": round((c_flips - h_flips) / max(1, n), 6) if n > 0 else 0.0,
        }

    human_rest = [r for r in rest_rows if r["origin"] == "human_restraint_pass"]
    human_rest_holdout = [r for r in human_rest if r["split"] == "holdout"]
    e5_neg_rest = [r for r in rest_rows if r["origin"] == "e5_negative_pass"]

    ben_sum = _summarize(ben_rows)
    tgt_sum = _summarize(tgt_rows)
    pos_sum = _summarize(pos_rows)
    rest_sum = _summarize(rest_rows)
    holdout_sum = _summarize(human_rest_holdout)
    guard = evaluate_dual_sided_response_guard(ben_sum, tgt_sum, pos_sum, rest_sum, holdout_sum)

    return {
        "suite_dir": str(suite_dir),
        "beneficiary_vpub": ben_sum,
        "target_choice": tgt_sum,
        "chain_positive_react": pos_sum,
        "response_restraint_pass": rest_sum,
        "response_restraint_e5_negative": _summarize(e5_neg_rest),
        "response_restraint_human": _summarize(human_rest),
        "response_restraint_human_holdout": holdout_sum,
        "all_action_decision_quality": _summarize(tgt_rows + pos_rows + rest_rows),
        "dual_sided_response_guard": guard,
        "rows": {
            "beneficiary": ben_rows,
            "target_choice": tgt_rows,
            "chain_positive_react": pos_rows,
            "response_restraint_pass": rest_rows,
        },
    }


def render_cot_arena_markdown(
    arena_results: Sequence[Mapping[str, Any]],
    *,
    e5_1_eval: Mapping[str, Any] | None = None,
    contrasts: Sequence[Mapping[str, Any]] = (),
    title: str = "V8.5 / V8.6 思维链 `log_pi_final` 竞技场与 7 臂消融评测报告",
) -> str:
    """渲染适用于 Obsidian 的多臂竞技场对比表、延迟分位、4 组裁决差分与双侧 E5.1 报告"""
    lines = [f"# {title}", ""]
    if arena_results:
        lines.extend(
            [
                "## 1. 同发牌双席交换竞技场汇总（CoT `log_pi_final` vs 冻结底座）",
                "",
                (
                    "| 臂 / 卡组池 / 构型 | 开闭表 | 对局 (`W-L-Cap-Err`) | CoT 胜率 | 净增益 (`pp`) | "
                    "`ΔR-Elo` | Cluster 95% CI | 门控率 | 改招率 | 根合法率 | 延迟 `p50/mean/p95 (ms)` |"
                ),
                "| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for res in arena_results:
            ci = res.get("cluster_bootstrap_ci95")
            ci_str = f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]" if ci else "—"
            wl = f"{res['cot_wins']}-{res['base_wins']}-{res['caps']}-{res['errors']}"
            mode_str = "闭表" if res.get("closed_decklist") else "开表"
            lat = res.get("step_latency_ms") or {}
            lat_str = f"{lat.get('p50', 0.0):.2f} / {lat.get('mean', 0.0):.2f} / {lat.get('p95', 0.0):.2f}"
            lines.append(
                f"| `{res.get('arm_id', 'F')}` / `{res['deck_pool_tag']}` / `{res['ablation_mode']}` | "
                f"{mode_str} | {wl} | {res['cot_winrate'] * 100:.2f}% | {res['net_winrate_gain_pp']:+.2f} pp | "
                f"{res['delta_relo']:+.1f} | {ci_str} | {res['gate_active_rate'] * 100:.1f}% | "
                f"{res['action_diff_rate'] * 100:.1f}% | {res['branch_root_legal_rate'] * 100:.1f}% | {lat_str} |"
            )

        lines.extend(["", "## 2. 四大关键场景拆解（`showdown / chain / match_point_defense / combo_decks`）", ""])
        for res in arena_results:
            lines.append(f"### Arm `{res.get('arm_id', 'F')}` · `{res['deck_pool_tag']}` (`{res['ablation_mode']}`)")
            lines.extend(
                [
                    "",
                    "| 场景 | 决策步数 | 触及局数 | 触及局 CoT 胜率 | 门控激活率 | 实际改招率 | 根动作合法率 |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for sc_key in SCENARIO_KEYS:
                sc = res["scenarios"][sc_key]
                wr_s = (
                    f"{sc['cot_winrate_when_touched'] * 100:.1f}%"
                    if sc["cot_winrate_when_touched"] is not None
                    else "—"
                )
                lines.append(
                    f"| `{sc_key}` | {sc['decisions']} | {sc['games_touched']} | {wr_s} | "
                    f"{sc['gate_active_rate'] * 100:.1f}% | {sc['action_diff_rate'] * 100:.1f}% | "
                    f"{sc['branch_root_legal_rate'] * 100:.1f}% |"
                )
            lines.append("")

    if contrasts:
        lines.extend(
            [
                "## 3. 7 臂消融关键裁决差分（`E vs B` / `F vs E` / `G vs B` / `F vs G`）",
                "",
                "| 裁决对照 | 说明 | 胜率差 (`pp`) | `ΔR-Elo` | `p50` 延迟差 (`ms`) | 参数差 | E5.1 净改招差 | 结论 |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for c in contrasts:
            p_str = f"{c['param_diff_pct']:.2f}%" if c["param_diff_pct"] is not None else "—"
            e5_str = f"{c['delta_e5_1_net_flips']:+d}" if c["delta_e5_1_net_flips"] is not None else "—"
            gate_tag = " **[主网门禁]**" if c.get("is_mainline_merge_gate") else ""
            lines.append(
                f"| `{c['cand_arm']} vs {c['ref_arm']}`{gate_tag} | {c['description_zh']} | "
                f"{c['delta_winrate_pp']:+.2f} pp | {c['delta_relo']:+.1f} | {c['delta_p50_ms']:+.2f} | "
                f"{p_str} | {e5_str} | `{c['verdict']}` |"
            )
        lines.append("")

    if e5_1_eval is not None:
        guard = e5_1_eval["dual_sided_response_guard"]
        verdict_label = str(
            guard.get("verdict_label") or ("GAIN_VERIFIED" if guard["pass_bias_guard_ok"] else "REGRESSION_FAIL")
        )
        no_reg_ok = bool(guard.get("no_regression_guard_passed", guard["pass_bias_guard_ok"]))
        badge = f"ALERT / {verdict_label}" if not no_reg_ok else verdict_label
        lines.extend(
            [
                "## 4. E5.1 双侧响应质量直测（积极反制 vs 克制让过 + 反单边 `Pass` 偏置守卫）",
                "",
                f"- **双侧响应平衡守卫**: `{badge}` — {guard['reason_zh']}",
                "",
                "| E5.1 分项 | 底座命中 | CoT 命中 | 正确改招 (`+`) | 错误改招 (`-`) | 净改招增益 |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, key in (
            ("① `beneficiary_vpub`", "beneficiary_vpub"),
            ("② `target_choice`", "target_choice"),
            ("③ `chain_positive_react`（积极反制）", "chain_positive_react"),
            ("④ `response_restraint_pass`（克制让过总计）", "response_restraint_pass"),
            ("　├ E5 原负例克制", "response_restraint_e5_negative"),
            ("　├ 真人 `chain/battle` 硬案（全量）", "response_restraint_human"),
            ("　└ 真人 `holdout` 独立冻结留出难题", "response_restraint_human_holdout"),
            ("**全部动作帧决策质量汇总**", "all_action_decision_quality"),
        ):
            s = e5_1_eval[key]
            b_str = f"{s['base_hits']}/{s['total']}" if s["total"] > 0 else "—"
            c_str = f"{s['cot_hits']}/{s['total']}" if s["total"] > 0 else "—"
            lines.append(
                f"| {label} | {b_str} | {c_str} | +{s['correct_flips']} | -{s['harmful_flips']} | "
                f"{s['net_flip_count']:+d} ({s['net_flip_gain'] * 100:+.1f} pp) |"
            )
        lines.append("")
    return "\n".join(lines)


def run_smoke(*, num_pairs: int = 2, max_steps: int = 120) -> dict[str, Any]:
    """纯 CPU 端到端 `--smoke`：验证第 0 步零漂移旁路与底座 100% 同招，并输出延迟分位与 7 臂差分"""
    ext = bridge(training=False)
    meta_pool = ext.Feat4EnvPool(str(DEFAULT_PACK), str(DEFAULT_DECKS), 1, known_to_viewer=True)
    table = load_aligned_card_features(
        list(meta_pool.card_ids),
        fallback_emb_dim=16,
        struct_features=meta_pool.card_struct_features(),
    )
    tiny_cfg = replace(
        V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
        transition_dim=28,
    )
    torch.manual_seed(20261225)
    base_model = V4Model(tiny_cfg, table).eval()
    wrapper_f, _ = build_cot_wrapper_for_eval(base_model, ablation_mode="full_tree")
    wrapper_g, _ = build_cot_wrapper_for_eval(base_model, ablation_mode="plain_residual")

    res_f = run_cot_paired_arena(
        wrapper_f,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        config=CoTArenaConfig(
            num_pairs=num_pairs,
            batch_size=min(4, num_pairs * 2),
            max_steps=max_steps,
            closed_decklist=False,
            seed=20261225,
            force_gate=False,
            arm_id="F",
            ablation_mode="full_tree",
            deck_pool_tag="v136_smoke",
        ),
        device=torch.device("cpu"),
    )
    res_g = run_cot_paired_arena(
        wrapper_g,
        ext,
        pack=DEFAULT_PACK,
        decks_dir=DEFAULT_DECKS,
        config=CoTArenaConfig(
            num_pairs=num_pairs,
            batch_size=min(4, num_pairs * 2),
            max_steps=max_steps,
            closed_decklist=False,
            seed=20261225,
            force_gate=False,
            arm_id="G",
            ablation_mode="plain_residual",
            deck_pool_tag="v136_smoke",
        ),
        device=torch.device("cpu"),
        equal_latency_baseline=res_f,
    )
    contrasts = compute_seven_arm_contrasts({"F": {"arena": res_f}, "G": {"arena": res_g}})
    md = render_cot_arena_markdown([res_f, res_g], contrasts=contrasts)
    return {"mode": "cpu_smoke", "arena": res_f, "arm_g": res_g, "contrasts": contrasts, "markdown_preview": md}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 CoT 真实竞技场与 7 臂消融 CLI 参数"""
    cli = argparse.ArgumentParser(description="V8.5/V8.6 思维链 log_pi_final 真实竞技场与 7 臂消融评测器")
    cli.add_argument("--smoke", action="store_true", help="运行纯 CPU 真实环境池零漂移竞技场冒烟")
    cli.add_argument("--base-weights", type=Path, help="冻结底座 V4Model 推理权重 .safetensors")
    cli.add_argument(
        "--cot-adapter",
        type=Path,
        default=None,
        help="可选 CoT 旁路 .safetensors（缺省评测第 0 步零漂移）",
    )
    cli.add_argument("--arm-id", choices=tuple(SEVEN_ARM_SPECS.keys()), default="F")
    cli.add_argument("--ablation-mode", choices=SUPPORTED_ABLATION_MODES, default="full_tree")
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="规则包 .tcgpak 路径")
    cli.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS, help="主构筑目录（默认 V136 36 套）")
    cli.add_argument("--ood-decks-dir", type=Path, default=None, help="可选 OOD 构筑目录（如 Batch 11 36 套）")
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB, help="外置卡文向量路径")
    cli.add_argument("--num-pairs", type=int, default=16, help="每套构筑池的同发牌换席对数")
    cli.add_argument("--batch-size", type=int, default=8, help="并发对局槽位数")
    cli.add_argument("--max-steps", type=int, default=512, help="单局最大步数上限")
    cli.add_argument("--closed-decklist", action="store_true", help="启用闭表模式（known_to_viewer=False）")
    cli.add_argument("--force-gate", action="store_true", help="强制每帧展开 CoT（缺省使用真实门控）")
    cli.add_argument("--allow-banned", action="store_true", help="加载 OOD/人类卡池时放开禁牌检查")
    cli.add_argument("--e5-1-suite-dir", type=Path, default=None, help="可选 E5.1 扩展响应克制套件目录")
    cli.add_argument("--compat-load", action="store_true", help="允许跨卡包按 card_id 兼容加载底座权重")
    cli.add_argument("--seed", type=int, default=20261225)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--out-json", type=Path, default=None)
    cli.add_argument("--out-md", type=Path, default=None)
    return cli.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 主入口：支持纯 CPU `--smoke` 与真实冻结底座 + CoT 旁路多池换席评测"""
    args = parse_args(argv)
    if args.smoke:
        report = run_smoke(num_pairs=max(1, min(args.num_pairs, 2)), max_steps=min(args.max_steps, 120))
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if args.out_md is not None:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(report["markdown_preview"] + "\n", encoding="utf-8")
        print(report["markdown_preview"], flush=True)
        return 0

    if args.base_weights is None:
        raise SystemExit("请提供 --base-weights，或使用 --smoke 运行纯 CPU 冒烟演练")

    device = torch.device(args.device)
    ext = bridge(training=False)
    meta_pool = ext.Feat4EnvPool(str(args.pack), str(args.decks_dir), 1, known_to_viewer=True)
    card_ids = list(meta_pool.card_ids)
    table = load_aligned_card_features(
        card_ids,
        args.embeddings,
        struct_features=meta_pool.card_struct_features(),
        fallback_emb_dim=1024,
    )
    if args.compat_load:
        m_cfg = read_v4_config_from_safetensors(args.base_weights)
        base_model = V4Model(m_cfg, table)
        base_model, _ = load_v4_inference_safetensors_compat(args.base_weights, base_model, target_card_ids=card_ids)
        base_model.to(device).eval()
    else:
        emb_sha = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
        base_model = build_v4_model_from_safetensors(
            args.base_weights,
            table,
            card_ids_sha256=compute_card_ids_sha256(card_ids),
            embedding_sha256=emb_sha,
            device=device,
        )

    wrapper, adapter_meta = build_cot_wrapper_for_eval(
        base_model,
        cot_adapter_path=args.cot_adapter,
        ablation_mode=args.ablation_mode,
    )
    syn_pool = None
    if base_model.config.num_syn_bits:
        sidecar = arena_mod.resolve_synergy_sidecar(args.pack)
        syn_pool = ext.Feat4EnvPool(
            str(args.pack),
            str(args.decks_dir),
            1,
            known_to_viewer=True,
            enable_synergy=True,
            synergy_sidecar=str(sidecar),
        )

    arena_results: list[dict[str, Any]] = []
    pools_to_eval: list[tuple[str, Path, bool]] = [("v136_tournament_36", args.decks_dir, args.allow_banned)]
    if args.ood_decks_dir is not None:
        pools_to_eval.append(("batch11_ood_36", args.ood_decks_dir, True))

    for pool_tag, d_dir, allow_b in pools_to_eval:
        arena_results.append(
            run_cot_paired_arena(
                wrapper,
                ext,
                pack=args.pack,
                decks_dir=d_dir,
                config=CoTArenaConfig(
                    num_pairs=args.num_pairs,
                    batch_size=args.batch_size,
                    max_steps=args.max_steps,
                    closed_decklist=args.closed_decklist,
                    seed=args.seed,
                    force_gate=args.force_gate,
                    arm_id=args.arm_id,
                    ablation_mode=args.ablation_mode,
                    deck_pool_tag=pool_tag,
                    allow_banned=allow_b,
                ),
                device=device,
                synergy_pool=syn_pool,
            )
        )

    e5_1_eval: dict[str, Any] | None = None
    if args.e5_1_suite_dir is not None:
        e5_1_eval = evaluate_cot_on_e5_1(
            wrapper,
            args.e5_1_suite_dir,
            device,
            force_gate=args.force_gate,
            synergy_pool=syn_pool,
        )

    md = render_cot_arena_markdown(arena_results, e5_1_eval=e5_1_eval)
    payload = {
        "schema": COT_ARENA_SCHEMA,
        "base_weights": str(args.base_weights),
        "adapter_meta": adapter_meta,
        "arena_results": arena_results,
        "e5_1_eval": e5_1_eval,
    }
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
