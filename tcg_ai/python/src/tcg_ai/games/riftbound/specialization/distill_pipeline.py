r"""符文战场 P4 原型专精 → 通用主网协同蒸馏编排管线

设计目标（衔接 26,994 卡组原型聚类实证与 `tcg_ai.common.training.distillation.train` 三处补齐）：
1. **Top-K 原型簇筛选与去混淆教师配比**：基于 `archetype_router.cluster_decks_by_overlap` 对真实卡组池
   （36 套赛事构筑推荐 $K=8\text{--}12$；全量人类池推荐 $K=20\text{--}32$）做无监督原型聚类，融合簇占比、
   机制/协同复杂度、同传奇裂变度与母本短板分生成专精训练清单、热启权重映射与去混淆回蒸权重。
2. **五重合格专家准入门禁（防止弱专家或病态专家污染主网）**：逐个核验同构筑净增益、非目标构筑无灾难遗忘、
   `scorecard.py` E5 明牌必败红线（`P90 <= 0.05`）与暗区零泄露、公开价值校准度（`ECE-10 <= 0.04`、
   `V>0.85` 暴毙反转 `<= 5%`）以及 `error_games == 0`，自动淘汰不合格专精。
3. **可复现 P4 蒸馏执行计划与注册表生成**：自动产出严格契合 `v7-teachers/1` 契约的 `teachers_gN.json`、
   完整对接 `tcg_ai.common.training.distillation.train`（含 `--value-head-residual-dim 128`、
   `--value-residual-lr-scale 1.5`、`--warm-early-stop-spec-acc 0.92` 与 `pv2` 规则锁）的命令行参数清单与
   Obsidian Markdown 报表。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tcg_ai.common.training.distillation.train import parse_args as parse_distill_args
from tcg_ai.common.training.runtime import ROOT
from tcg_ai.games.riftbound.specialization.archetype_router import (
    ArchetypeCluster,
    DeckListSpec,
    DualScaleDeckEmbedder,
    cluster_decks_by_overlap,
    load_deck_spec,
)

DEFAULT_TOURNAMENT_DECKS_DIR = ROOT / "tcg_database/games/riftbound/decks/tournament"
TEACHER_REGISTRY_SCHEMA = "v7-teachers/1"
P4_PLAN_SCHEMA = "v8-p4-distill-plan/1"


def load_decks_from_dir(decks_dir: str | Path, *, max_decks: int | None = None) -> list[DeckListSpec]:
    """按文件名有序加载目录中的 `.json` / `.yaml` / `.yml` 构筑文件

    Args:
        decks_dir: 构筑目录路径。
        max_decks: 可选读取数量上限（按文件名排序截断）。

    Returns:
        加载完成的 `DeckListSpec` 列表。

    Raises:
        FileNotFoundError: 目录不存在。
        ValueError: 目录中未找到任何构筑文件或 `max_decks < 1`。
    """
    root = Path(decks_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"decks directory not found: {root}")
    if max_decks is not None and max_decks < 1:
        raise ValueError(f"max_decks must be >= 1, got {max_decks}")
    files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml"})
    if max_decks is not None:
        files = files[:max_decks]
    if not files:
        raise ValueError(f"no deck files found in {root}")
    return [load_deck_spec(p) for p in files]


def _sha256_if_exists(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class ArchetypeClusterSpec:
    """单个入选 Top-K 的构筑原型簇及其专精训练与回蒸配比规格

    Attributes:
        rank: 优先级名次（1 基）。
        cluster_id: 聚类标识。
        legend: 簇中心代表构筑的传奇卡牌 ID。
        medoid_deck_id: 簇中心代表构筑 ID（专精主训练牌表）。
        member_deck_ids: 簇内全部成员构筑 ID 元组。
        sample_count: 簇内构筑数量。
        sample_share: 簇内构筑在输入卡池中的占比。
        mean_intra_wjac: 簇内平均主牌加权 Jaccard。
        legend_split_count: 该传奇在整个卡池中被拆分出的原型簇总数（`>=2` 表示同传奇异构）。
        complexity_score: 归一化机制/协同/结构复杂度分（区间 `[0, 1]`）。
        weakness_score: 归一化母本短板分（区间 `[0, 1]`，越高表示母本在该簇越弱、专精潜能越大）。
        priority_score: 综合筛选优先级分（区间 `[0, 1]`）。
        recommended_lora_rank: 推荐专精 LoRA 秩（`8` 或 `16`）。
        recommended_distill_weight: 推荐传入 `distillation/train.py --deck-weight` 的去混淆抽样权重。
        warm_start_parent: 推荐热启母本权重路径字符串。
    """

    rank: int
    cluster_id: str
    legend: str
    medoid_deck_id: str
    member_deck_ids: tuple[str, ...]
    sample_count: int
    sample_share: float
    mean_intra_wjac: float
    legend_split_count: int
    complexity_score: float
    weakness_score: float
    priority_score: float
    recommended_lora_rank: int
    recommended_distill_weight: float
    warm_start_parent: str = ""

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的原型簇规格字典"""
        return {
            "rank": self.rank,
            "cluster_id": self.cluster_id,
            "legend": self.legend,
            "medoid_deck_id": self.medoid_deck_id,
            "member_deck_ids": list(self.member_deck_ids),
            "sample_count": self.sample_count,
            "sample_share": self.sample_share,
            "mean_intra_wjac": self.mean_intra_wjac,
            "legend_split_count": self.legend_split_count,
            "complexity_score": self.complexity_score,
            "weakness_score": self.weakness_score,
            "priority_score": self.priority_score,
            "recommended_lora_rank": self.recommended_lora_rank,
            "recommended_distill_weight": self.recommended_distill_weight,
            "warm_start_parent": self.warm_start_parent,
        }


def _cluster_complexity(
    cluster: ArchetypeCluster,
    by_id: Mapping[str, DeckListSpec],
    *,
    embedder: DualScaleDeckEmbedder | None,
    legend_split_count: int,
) -> float:
    """估计原型簇的操作与协同复杂度（有 embedder 用 20 维机制/协同指纹，无则回退至结构熵与裂变度）"""
    medoid = by_id[cluster.medoid_deck_id]
    split_bonus = min(1.0, max(0.0, (legend_split_count - 1) / 3.0))

    if embedder is not None:
        mech = embedder.embed(medoid).mech_vec
        # 索引对齐 MECH_FEATURE_NAMES：7=reaction, 12=kw_density, 15=syn_enables, 18=syn_specific, 19=syn_loop。
        react = min(1.0, float(mech[7]) / 0.35)
        kw = min(1.0, float(mech[12]))
        enab = min(1.0, float(mech[15]) / 0.25)
        spec = min(1.0, float(mech[18]) / 0.20)
        loop = min(1.0, float(mech[19]) / 0.10)
        mech_cplx = 0.30 * enab + 0.20 * loop + 0.15 * spec + 0.20 * react + 0.15 * kw
        return float(max(0.0, min(1.0, 0.75 * mech_cplx + 0.25 * split_bonus)))

    # 无卡表特征时采用纯牌表结构代理：不同牌种数（越杂工具箱越复杂）+ 备牌多样性 + 同传奇裂变度。
    counts = medoid.main40_counts()
    unique_cards = len(counts)
    # 典型 39+1 构筑牌种在 13–25 之间，22+ 偏向高操作工具箱/组合技。
    toolbox_score = min(1.0, max(0.0, (unique_cards - 13.0) / 12.0))
    intra_var = min(1.0, max(0.0, (1.0 - cluster.mean_intra_wjac) / 0.45))
    return float(max(0.0, min(1.0, 0.50 * toolbox_score + 0.35 * split_bonus + 0.15 * intra_var)))


def select_top_k_archetype_clusters(
    decks: Sequence[DeckListSpec],
    *,
    k: int = 8,
    max_distance: float = 0.45,
    embedder: DualScaleDeckEmbedder | None = None,
    deck_weakness_scores: Mapping[str, float] | None = None,
    warm_start_parent: str = "",
    w_share: float = 0.35,
    w_complexity: float = 0.40,
    w_weakness: float = 0.25,
    min_distill_weight: float = 2.0,
    max_distill_weight: float = 5.0,
) -> list[ArchetypeClusterSpec]:
    """对输入构筑池执行 UPGMA 原型聚类，并按占比/复杂度/母本短板筛选 Top-K 专精目标簇

    Args:
        decks: 待聚类的构筑列表（如 36 套赛事构筑或人类池子集）。
        k: 目标入选原型簇数（赛事推荐 `8–12`，全量人类池推荐 `20–32`）。
        max_distance: `cluster_decks_by_overlap` 的平均连锁距离阈值（默认 `0.45`，即 `wJac >= 0.55`）。
        embedder: 可选双尺度特征提取器，用于精准刻画协同与反应复杂度。
        deck_weakness_scores: 可选的构筑短板映射（如 `1 - parent_winrate` 或 `scorecard` Worst-5 标记，区间 `[0, 1]`）。
        warm_start_parent: 推荐热启母本权重路径（写入规格供训练编排）。
        w_share: 样本占比优先级权重。
        w_complexity: 机制/协同复杂度优先级权重。
        w_weakness: 母本短板优先级权重。
        min_distill_weight: 去混淆回蒸抽样权重下限（默认 `2.0`）。
        max_distill_weight: 去混淆回蒸抽样权重上限（默认 `5.0`）。

    Returns:
        按优先级降序排列的 Top-K `ArchetypeClusterSpec` 列表。

    Raises:
        ValueError: `k < 1`、构筑列表为空或权重非法。
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if not decks:
        raise ValueError("decks must be non-empty")
    if min_distill_weight <= 0.0 or max_distill_weight < min_distill_weight:
        raise ValueError("require 0 < min_distill_weight <= max_distill_weight")
    w_total = w_share + w_complexity + w_weakness
    if w_share < 0.0 or w_complexity < 0.0 or w_weakness < 0.0 or w_total <= 0.0:
        raise ValueError("priority weights must be nonnegative and sum to a positive value")

    clusters = cluster_decks_by_overlap(decks, max_distance=max_distance)
    by_id = {d.deck_id: d for d in decks}
    total_decks = float(len(decks))
    weak_map = deck_weakness_scores or {}

    legend_cluster_counts = Counter(by_id[c.medoid_deck_id].legend for c in clusters)
    max_share = max(len(c.member_deck_ids) / total_decks for c in clusters)

    scored: list[tuple[float, ArchetypeCluster, float, float, float, int]] = []
    for cl in clusters:
        medoid = by_id[cl.medoid_deck_id]
        share = len(cl.member_deck_ids) / total_decks
        norm_share = share / max(max_share, 1e-12)
        split_cnt = int(legend_cluster_counts[medoid.legend])
        cplx = _cluster_complexity(cl, by_id, embedder=embedder, legend_split_count=split_cnt)

        member_weak = [max(0.0, min(1.0, float(weak_map[did]))) for did in cl.member_deck_ids if did in weak_map]
        weak = float(sum(member_weak) / len(member_weak)) if member_weak else 0.5 * cplx

        priority = (w_share * norm_share + w_complexity * cplx + w_weakness * weak) / w_total
        scored.append((priority, cl, share, cplx, weak, split_cnt))

    scored.sort(key=lambda item: (-item[0], -len(item[1].member_deck_ids), item[1].medoid_deck_id))
    selected = scored[: min(k, len(scored))]

    p_vals = [item[0] for item in selected]
    p_min = min(p_vals)
    p_span = max(max(p_vals) - p_min, 1e-12)

    specs: list[ArchetypeClusterSpec] = []
    for rank, (prio, cl, share, cplx, weak, split_cnt) in enumerate(selected, start=1):
        medoid = by_id[cl.medoid_deck_id]
        rel = (prio - p_min) / p_span if len(selected) > 1 else 0.5
        distill_w = min_distill_weight + rel * (max_distill_weight - min_distill_weight)
        lora_rank = 16 if (cplx >= 0.45 or split_cnt >= 2 or weak >= 0.60) else 8
        specs.append(
            ArchetypeClusterSpec(
                rank=rank,
                cluster_id=cl.cluster_id,
                legend=medoid.legend,
                medoid_deck_id=cl.medoid_deck_id,
                member_deck_ids=cl.member_deck_ids,
                sample_count=len(cl.member_deck_ids),
                sample_share=round(share, 6),
                mean_intra_wjac=round(cl.mean_intra_wjac, 6),
                legend_split_count=split_cnt,
                complexity_score=round(cplx, 6),
                weakness_score=round(weak, 6),
                priority_score=round(prio, 6),
                recommended_lora_rank=lora_rank,
                recommended_distill_weight=round(distill_w, 3),
                warm_start_parent=warm_start_parent,
            )
        )
    return specs


def extract_scorecard_redlines(scorecard_report: Mapping[str, Any] | None) -> dict[str, Any]:
    """从 `scorecard.py` 标准输出 JSON 中提取 E5、暗区零泄露与公开价值校准红线指标

    Args:
        scorecard_report: `scorecard.py` 导出的报告字典；为 `None` 时返回全 `None` 占位。

    Returns:
        包含 `e5_provably_lost_p90`、`hidden_zone_zero_leakage_passed`、`ece_10`、
        `high_conf_reversal_rate` 与 `error_games` 的扁平字典。
    """
    if not scorecard_report:
        return {
            "e5_provably_lost_p90": None,
            "hidden_zone_zero_leakage_passed": None,
            "ece_10": None,
            "high_conf_reversal_rate": None,
            "error_games": None,
        }
    dims = scorecard_report.get("dimensions") or {}
    d2 = dims.get("tactical_safety") or {}
    hs = d2.get("holdout_summary") or {}
    bf = hs.get("beneficiary_flip") or {}
    e5_p90 = bf.get("provably_lost_v_pub_p90")

    leak = d2.get("hidden_zone_zero_leakage")
    leak_ok: bool | None = None
    if isinstance(leak, Mapping):
        if "passed" in leak:
            leak_ok = bool(leak["passed"])
        elif "max_abs_diff" in leak:
            leak_ok = float(leak["max_abs_diff"]) == 0.0

    d5 = dims.get("value_calibration_plasticity") or {}
    cal = d5.get("calibration") or {}
    rev = d5.get("reversal") or {}

    d6 = dims.get("opening_tempo_health") or {}
    err_games = d6.get("error_games")

    return {
        "e5_provably_lost_p90": float(e5_p90) if e5_p90 is not None else None,
        "hidden_zone_zero_leakage_passed": leak_ok,
        "ece_10": float(cal["ece_10"]) if cal.get("ece_10") is not None else None,
        "high_conf_reversal_rate": (
            float(rev["high_conf_reversal_rate"]) if rev.get("high_conf_reversal_rate") is not None else None
        ),
        "error_games": int(err_games) if err_games is not None else None,
    }


@dataclass(frozen=True)
class SpecialistEvalMetrics:
    """单个候选专精教师（LoRA 合并后的公开推理权重）的准入评估指标

    Attributes:
        cluster_id: 所属原型簇 ID。
        medoid_deck_id: 专精主训练构筑 ID。
        weights_path: 已合并导出的公开 `.inference.safetensors` 路径。
        net_gain_pp: 目标构筑相对母本的净胜率增益（单位：百分点 pp，如 `+3.57`）。
        target_deck_ids: 该专精教师在 P4 蒸馏路由中负责覆盖的精确构筑 ID 元组（缺省为 `(medoid_deck_id,)`）。
        weights_sha256: 可选 64 位小写十六进制 SHA-256。
        feature_set: 特征集声明（默认 `("feat4", "trans28.v1")`）。
        net_gain_lb95_pp: 可选的净增益 95% 置信下界（传入时须 `> 0.0`）。
        mirror_winrate: 可选的同构筑镜像对母本胜率（传入时须 `>= min_mirror_winrate`）。
        non_target_delta_pp: 非目标构筑 / 留出锚点上的净胜率变化（单位 pp，负值代表遗忘退化）。
        scorecard_report: 可选的 `scorecard.py` 完整输出 JSON 字典。
        e5_provably_lost_p90: 可选直接覆写 E5 明牌必败 `P90`。
        hidden_zone_zero_leakage_passed: 可选直接覆写暗区零泄露检查结果。
        ece_10: 可选直接覆写 `ECE-10`。
        high_conf_reversal_rate: 可选直接覆写 `V>0.85` 暴毙反转率。
        error_games: 可选直接覆写异常错局数。
        distill_weight_override: 可选覆盖该专精的 P4 抽样权重。
    """

    cluster_id: str
    medoid_deck_id: str
    weights_path: Path
    net_gain_pp: float
    target_deck_ids: tuple[str, ...] = ()
    weights_sha256: str | None = None
    feature_set: tuple[str, ...] = ("feat4", "trans28.v1")
    net_gain_lb95_pp: float | None = None
    mirror_winrate: float | None = None
    non_target_delta_pp: float = 0.0
    scorecard_report: Mapping[str, Any] | None = None
    e5_provably_lost_p90: float | None = None
    hidden_zone_zero_leakage_passed: bool | None = None
    ece_10: float | None = None
    high_conf_reversal_rate: float | None = None
    error_games: int | None = None
    distill_weight_override: float | None = None

    def __post_init__(self) -> None:
        if not self.target_deck_ids:
            object.__setattr__(self, "target_deck_ids", (self.medoid_deck_id,))
        object.__setattr__(self, "weights_path", Path(self.weights_path))
        if self.weights_sha256 is not None:
            object.__setattr__(self, "weights_sha256", self.weights_sha256.strip().lower())


@dataclass(frozen=True)
class SpecialistAdmissionConfig:
    """专精 LoRA 教师进入 P4 蒸馏池的五重防污染准入门禁配置"""

    min_spec_gain_pp: float = 2.0
    min_mirror_winrate: float = 0.52
    max_forgetting_pp: float = 1.0
    max_e5_p90: float = 0.05
    max_ece_10: float = 0.04
    max_high_conf_reversal_rate: float = 0.05
    require_weights_exist: bool = False


@dataclass(frozen=True)
class SpecialistAdmissionVerdict:
    """单个候选专精教师的五重准入门禁裁决结果"""

    cluster_id: str
    medoid_deck_id: str
    target_deck_ids: tuple[str, ...]
    admitted: bool
    gain_gate_pass: bool
    forgetting_gate_pass: bool
    e5_safety_gate_pass: bool
    calibration_gate_pass: bool
    health_gate_pass: bool
    failed_reasons: tuple[str, ...]
    resolved_redlines: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的准入裁决字典"""
        return {
            "cluster_id": self.cluster_id,
            "medoid_deck_id": self.medoid_deck_id,
            "target_deck_ids": list(self.target_deck_ids),
            "admitted": self.admitted,
            "gates": {
                "gain": self.gain_gate_pass,
                "forgetting": self.forgetting_gate_pass,
                "e5_safety": self.e5_safety_gate_pass,
                "calibration": self.calibration_gate_pass,
                "health": self.health_gate_pass,
            },
            "failed_reasons": list(self.failed_reasons),
            "resolved_redlines": self.resolved_redlines,
        }


def evaluate_specialist_admission(
    metrics: SpecialistEvalMetrics,
    *,
    config: SpecialistAdmissionConfig | None = None,
) -> SpecialistAdmissionVerdict:
    """执行专精教师进入 P4 蒸馏池的五重防污染准入核验

    门禁规则：
    1. **目标净增益**：`net_gain_pp >= min_spec_gain_pp`（默认 `+2.0 pp`），若有 `net_gain_lb95_pp` 须 `> 0`，
       若有 `mirror_winrate` 须 `>= min_mirror_winrate`（默认 `52%`）；
    2. **防灾难遗忘**：非目标构筑/外部锚点变化 `non_target_delta_pp >= -max_forgetting_pp`（默认 `-1.0 pp`）；
    3. **E5 与暗区红线**：`provably_lost_v_pub_p90 <= 0.05` 且 `hidden_zone_zero_leakage` 不得失败；
    4. **公开价值校准红线**：`ece_10 <= 0.04` 且 `V>0.85` 暴毙反转率 `<= 5%`；
    5. **运行与权重健康**：`error_games == 0`，开启 `require_weights_exist` 时核验文件存在且 SHA-256 合法一致。

    Args:
        metrics: 候选专精教师的评估指标与可选 `scorecard.py` 报告。
        config: 可选门禁阈值配置。

    Returns:
        结构化的 `SpecialistAdmissionVerdict` 裁决结果。
    """
    cfg = config or SpecialistAdmissionConfig()
    sc = extract_scorecard_redlines(metrics.scorecard_report)

    e5_p90 = metrics.e5_provably_lost_p90 if metrics.e5_provably_lost_p90 is not None else sc["e5_provably_lost_p90"]
    leak_ok = (
        metrics.hidden_zone_zero_leakage_passed
        if metrics.hidden_zone_zero_leakage_passed is not None
        else sc["hidden_zone_zero_leakage_passed"]
    )
    ece_10 = metrics.ece_10 if metrics.ece_10 is not None else sc["ece_10"]
    rev_rate = (
        metrics.high_conf_reversal_rate
        if metrics.high_conf_reversal_rate is not None
        else sc["high_conf_reversal_rate"]
    )
    err_games = metrics.error_games if metrics.error_games is not None else sc["error_games"]

    reasons: list[str] = []

    # 1. 目标构筑净增益与镜像上限
    gain_ok = metrics.net_gain_pp >= cfg.min_spec_gain_pp
    if not gain_ok:
        reasons.append(f"gain_below_threshold: net_gain_pp={metrics.net_gain_pp:+.2f} < +{cfg.min_spec_gain_pp:.2f}")
    if metrics.net_gain_lb95_pp is not None and metrics.net_gain_lb95_pp <= 0.0:
        gain_ok = False
        reasons.append(f"gain_lb95_not_positive: lb95={metrics.net_gain_lb95_pp:+.2f} <= 0.00")
    if metrics.mirror_winrate is not None and metrics.mirror_winrate < cfg.min_mirror_winrate:
        gain_ok = False
        reasons.append(
            f"mirror_below_threshold: mirror={metrics.mirror_winrate * 100:.2f}% < {cfg.min_mirror_winrate * 100:.2f}%"
        )

    # 2. 非目标构筑防灾难遗忘
    forget_ok = metrics.non_target_delta_pp >= -cfg.max_forgetting_pp
    if not forget_ok:
        reasons.append(
            f"catastrophic_forgetting: non_target_delta_pp={metrics.non_target_delta_pp:+.2f} "
            f"< -{cfg.max_forgetting_pp:.2f}"
        )

    # 3. E5 明牌必败与暗区零泄露红线
    e5_ok = True
    if e5_p90 is not None and e5_p90 > cfg.max_e5_p90:
        e5_ok = False
        reasons.append(f"e5_redline_breach: provably_lost_v_pub_p90={e5_p90:.4f} > {cfg.max_e5_p90:.4f}")
    if leak_ok is False:
        e5_ok = False
        reasons.append("hidden_zone_zero_leakage_failed")

    # 4. PublicValueHead 校准红线
    cal_ok = True
    if ece_10 is not None and ece_10 > cfg.max_ece_10:
        cal_ok = False
        reasons.append(f"calibration_ece_breach: ece_10={ece_10:.4f} > {cfg.max_ece_10:.4f}")
    if rev_rate is not None and rev_rate > cfg.max_high_conf_reversal_rate:
        cal_ok = False
        reasons.append(
            f"high_conf_reversal_breach: rate={rev_rate * 100:.2f}% > {cfg.max_high_conf_reversal_rate * 100:.2f}%"
        )

    # 5. 运行健康度与权重完整性
    health_ok = True
    if err_games is not None and err_games > 0:
        health_ok = False
        reasons.append(f"engine_error_games: error_games={err_games} > 0")
    if cfg.require_weights_exist:
        if not metrics.weights_path.is_file():
            health_ok = False
            reasons.append(f"weights_file_missing: {metrics.weights_path}")
        elif metrics.weights_sha256 is not None:
            actual_sha = _sha256_if_exists(metrics.weights_path)
            if actual_sha != metrics.weights_sha256:
                health_ok = False
                reasons.append(f"weights_sha256_mismatch: expected {metrics.weights_sha256}, got {actual_sha}")

    admitted = gain_ok and forget_ok and e5_ok and cal_ok and health_ok
    return SpecialistAdmissionVerdict(
        cluster_id=metrics.cluster_id,
        medoid_deck_id=metrics.medoid_deck_id,
        target_deck_ids=metrics.target_deck_ids,
        admitted=admitted,
        gain_gate_pass=gain_ok,
        forgetting_gate_pass=forget_ok,
        e5_safety_gate_pass=e5_ok,
        calibration_gate_pass=cal_ok,
        health_gate_pass=health_ok,
        failed_reasons=tuple(reasons),
        resolved_redlines={
            "e5_provably_lost_p90": e5_p90,
            "hidden_zone_zero_leakage_passed": leak_ok,
            "ece_10": ece_10,
            "high_conf_reversal_rate": rev_rate,
            "error_games": err_games,
        },
    )


@dataclass(frozen=True)
class P4DistillPipelineConfig:
    """P4 原型专精协同蒸馏编排配置（默认对接已修复的 128d 残差头 + 1.5x 残差组 + 双条件早停）"""

    generation: int = 2
    out_dir: Path = Path("runs/v8_p4_distill")
    pack_path: Path = Path("packs/riftbound_v136.tcgpak")
    decks_dir: Path = DEFAULT_TOURNAMENT_DECKS_DIR
    embeddings_path: Path | None = None
    base_teacher_path: Path = Path("models/rnad_u013723.inference.safetensors")
    base_teacher_sha256: str | None = None
    base_feature_set: tuple[str, ...] = ("feat4", "trans28.v1")
    student_tier: str = "tiny"
    warm_start: bool = True
    enable_transition: bool = True
    value_head_residual_dim: int = 128
    value_residual_lr_scale: float = 1.5
    early_stop_winrate: float = 0.45
    warm_early_stop_winrate: float = 0.495
    warm_early_stop_spec_acc: float = 0.92
    max_specialist_share: float = 0.30
    d1_frames: int = 8_000_000
    total_frames: int = 25_000_000
    lr: float = 3e-4
    min_lr: float = 3e-5
    bf16: bool = True
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.student_tier not in {"tiny", "s2", "base"}:
            raise ValueError(f"unsupported student_tier: {self.student_tier!r}")
        if self.value_head_residual_dim < 0:
            raise ValueError("value_head_residual_dim must be nonnegative")
        if self.value_residual_lr_scale <= 0.0:
            raise ValueError("value_residual_lr_scale must be positive")
        if not 0.0 < self.max_specialist_share <= 1.0:
            raise ValueError("max_specialist_share must lie in (0, 1]")
        if not 0.0 <= self.warm_early_stop_spec_acc <= 1.0:
            raise ValueError("warm_early_stop_spec_acc must lie in [0, 1]")


@dataclass(frozen=True)
class P4DistillPlan:
    """完整的 P4 原型专精 → 通用主网蒸馏执行计划与注册表工件

    Attributes:
        schema: 计划 JSON 协议版本。
        generation: 蒸馏代次编号。
        selected_clusters: 入选 Top-K 原型簇训练清单。
        admission_verdicts: 所有候选专精的准入裁决清单。
        admitted_deck_weights: 通过准入的专精构筑 ID 到回蒸抽样权重的映射。
        teacher_registry_path: 计划写入的 `teachers_gN.json` 路径。
        teacher_registry_payload: 严格符合 `v7-teachers/1` 契约的教师注册表字典。
        distill_argv: 可直接传入 `tcg_ai.common.training.distillation.train.parse_args` 的参数元组。
        distill_command: 可直接复现执行的 CLI 命令字符串。
        cli_validated: 是否已通过 `distillation.train.parse_args` 参数合法性实检。
    """

    schema: str
    generation: int
    selected_clusters: tuple[ArchetypeClusterSpec, ...]
    admission_verdicts: tuple[SpecialistAdmissionVerdict, ...]
    admitted_deck_weights: dict[str, float]
    teacher_registry_path: Path
    teacher_registry_payload: dict[str, Any]
    distill_argv: tuple[str, ...]
    distill_command: str
    cli_validated: bool

    @property
    def admitted_count(self) -> int:
        """返回通过准入门禁的专精专家数量"""
        return sum(1 for v in self.admission_verdicts if v.admitted)

    @property
    def rejected_count(self) -> int:
        """返回被门禁拦截的专精专家数量"""
        return sum(1 for v in self.admission_verdicts if not v.admitted)

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的完整执行计划字典"""
        return {
            "schema": self.schema,
            "generation": self.generation,
            "cli_validated": self.cli_validated,
            "admitted_count": self.admitted_count,
            "rejected_count": self.rejected_count,
            "selected_clusters": [c.to_dict() for c in self.selected_clusters],
            "admission_verdicts": [v.to_dict() for v in self.admission_verdicts],
            "admitted_deck_weights": dict(self.admitted_deck_weights),
            "teacher_registry_path": str(self.teacher_registry_path),
            "teacher_registry_payload": self.teacher_registry_payload,
            "distill_argv": list(self.distill_argv),
            "distill_command": self.distill_command,
        }

    def format_markdown_report(self) -> str:
        """生成可直接粘贴至 Obsidian 的 P4 蒸馏执行计划与门禁审计报表"""
        lines = [
            f"### P4 原型专精 → 通用主网协同蒸馏执行计划（Gen-{self.generation}）",
            "",
            f"- Top-K 原型簇：`{len(self.selected_clusters)}` 个 | 准入专精：`{self.admitted_count}` 个 "
            f"| 拦截不合格专精：`{self.rejected_count}` 个 | CLI 校验：`{self.cli_validated}`",
            f"- 教师注册表：`{self.teacher_registry_path}`（`schema={TEACHER_REGISTRY_SCHEMA}`）",
            "",
            "#### 1. Top-K 原型簇训练清单",
            "| 排名 | 簇 ID | 中心构筑 | 传奇 | 簇内数 | 占比 | 同传奇裂变 | 复杂度 | 推荐 LoRA 秩 | 回蒸权重 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for c in self.selected_clusters:
            leg_short = c.legend.partition(":")[2] or c.legend
            lines.append(
                f"| #{c.rank} | `{c.cluster_id}` | `{c.medoid_deck_id}` | `{leg_short}` | "
                f"{c.sample_count} | {c.sample_share * 100:.1f}% | {c.legend_split_count} | "
                f"{c.complexity_score:.2f} | r={c.recommended_lora_rank} | {c.recommended_distill_weight:.2f} |"
            )

        if self.admission_verdicts:
            lines.extend(
                [
                    "",
                    "#### 2. 专精教师五重准入门禁裁决",
                    "| 中心构筑 | 覆盖构筑数 | 裁决 | 增益 | 防遗忘 | E5安全 | 校准 | 健康 | 拦截原因 |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for v in self.admission_verdicts:
                mark = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
                verdict_s = "ADMIT" if v.admitted else "REJECT"
                reason_s = "; ".join(v.failed_reasons) if v.failed_reasons else "-"
                lines.append(
                    f"| `{v.medoid_deck_id}` | {len(v.target_deck_ids)} | **{verdict_s}** | "
                    f"{mark(v.gain_gate_pass)} | {mark(v.forgetting_gate_pass)} | "
                    f"{mark(v.e5_safety_gate_pass)} | {mark(v.calibration_gate_pass)} | "
                    f"{mark(v.health_gate_pass)} | {reason_s} |"
                )

        lines.extend(
            [
                "",
                "#### 3. 可复现蒸馏启动命令",
                "```bash",
                self.distill_command,
                "```",
            ]
        )
        return "\n".join(lines)

    def write_artifacts(self, out_dir: str | Path) -> dict[str, Path]:
        """将注册表 JSON、完整计划 JSON 与 Markdown 报表落盘至目标目录

        Args:
            out_dir: 输出目录（自动创建）。

        Returns:
            包含 `registry`、`plan_json`、`report_md` 三个已写路径的词典。
        """
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        reg_path = root / f"teachers_g{self.generation}.json"
        plan_path = root / f"p4_distill_plan_g{self.generation}.json"
        md_path = root / f"p4_distill_report_g{self.generation}.md"
        reg_path.write_text(
            json.dumps(self.teacher_registry_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        plan_path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        md_path.write_text(self.format_markdown_report() + "\n", encoding="utf-8")
        return {"registry": reg_path, "plan_json": plan_path, "report_md": md_path}


def build_p4_distill_plan(
    selected_clusters: Sequence[ArchetypeClusterSpec],
    candidate_specialists: Sequence[SpecialistEvalMetrics],
    *,
    pipeline_config: P4DistillPipelineConfig | None = None,
    admission_config: SpecialistAdmissionConfig | None = None,
    validate_cli: bool = True,
) -> P4DistillPlan:
    """过滤不合格专精并生成对接 `distillation/train.py` 的完整 P4 蒸馏执行计划

    Args:
        selected_clusters: `select_top_k_archetype_clusters` 输出的 Top-K 原型簇清单。
        candidate_specialists: 待准入审核的专精教师评估指标列表。
        pipeline_config: P4 蒸馏训练管线超参配置。
        admission_config: 专精教师五重准入门禁配置。
        validate_cli: 为 `True` 时使用 `distillation.train.parse_args` 实时核验生成的全部 CLI 参数。

    Returns:
        包含 `v7-teachers/1` 注册表、已核验 `distill_argv` 与门禁审计明细的 `P4DistillPlan`。

    Raises:
        ValueError: 同一构筑被两个不同的准入专精重复声明。
    """
    cfg = pipeline_config or P4DistillPipelineConfig()
    adm_cfg = admission_config or SpecialistAdmissionConfig()
    cluster_by_id = {c.cluster_id: c for c in selected_clusters}

    verdicts: list[SpecialistAdmissionVerdict] = []
    teachers_entries: dict[str, dict[str, Any]] = {}
    admitted_weights: dict[str, float] = {}

    for spec in candidate_specialists:
        verdict = evaluate_specialist_admission(spec, config=adm_cfg)
        verdicts.append(verdict)
        if not verdict.admitted:
            continue

        cl_spec = cluster_by_id.get(spec.cluster_id)
        base_w = (
            float(spec.distill_weight_override)
            if spec.distill_weight_override is not None
            else (cl_spec.recommended_distill_weight if cl_spec is not None else 3.0)
        )
        # 按净增益适度加权（高上限专精获得略高回蒸比重，防止被低增益专精稀释），仍由 max_specialist_share 统一封顶。
        gain_bonus = min(1.35, max(0.85, 0.85 + 0.10 * max(0.0, spec.net_gain_pp - adm_cfg.min_spec_gain_pp)))
        deck_w = round(base_w * gain_bonus, 3)

        resolved_sha = spec.weights_sha256 or _sha256_if_exists(spec.weights_path)
        for did in spec.target_deck_ids:
            if did in teachers_entries:
                raise ValueError(f"duplicate admitted specialist mapping for deck_id: {did!r}")
            entry: dict[str, Any] = {
                "path": str(spec.weights_path),
                "feature_set": list(spec.feature_set),
                "cluster_id": spec.cluster_id,
                "medoid_deck_id": spec.medoid_deck_id,
                "net_gain_pp": round(spec.net_gain_pp, 3),
            }
            if resolved_sha is not None:
                entry["sha256"] = resolved_sha
            teachers_entries[did] = entry
            admitted_weights[did] = deck_w

    base_entry: dict[str, Any] = {
        "path": str(cfg.base_teacher_path),
        "feature_set": list(cfg.base_feature_set),
    }
    base_sha = cfg.base_teacher_sha256 or _sha256_if_exists(cfg.base_teacher_path)
    if base_sha is not None:
        base_entry["sha256"] = base_sha

    registry_path = cfg.out_dir / f"teachers_g{cfg.generation}.json"
    registry_payload: dict[str, Any] = {
        "schema": TEACHER_REGISTRY_SCHEMA,
        "gen": cfg.generation,
        "base": base_entry,
        "teachers": teachers_entries,
    }

    argv: list[str] = [
        "--out-dir",
        str(cfg.out_dir),
        "--pack",
        str(cfg.pack_path),
        "--decks",
        str(cfg.decks_dir),
        "--teacher-registry",
        str(registry_path),
        "--tier",
        cfg.student_tier,
        "--value-head-residual-dim",
        str(cfg.value_head_residual_dim),
        "--value-residual-lr-scale",
        f"{cfg.value_residual_lr_scale:g}",
        "--early-stop-winrate",
        f"{cfg.early_stop_winrate:g}",
        "--warm-early-stop-winrate",
        f"{cfg.warm_early_stop_winrate:g}",
        "--warm-early-stop-spec-acc",
        f"{cfg.warm_early_stop_spec_acc:g}",
        "--max-specialist-share",
        f"{cfg.max_specialist_share:g}",
        "--d1-frames",
        str(cfg.d1_frames),
        "--total-frames",
        str(cfg.total_frames),
        "--lr",
        f"{cfg.lr:g}",
        "--min-lr",
        f"{cfg.min_lr:g}",
        "--payment-version",
        "2",
        "--suppress-basic-runes",
        "--fold-equivalent-runes",
        "--device",
        cfg.device,
    ]
    if cfg.embeddings_path is not None:
        argv.extend(["--embeddings", str(cfg.embeddings_path)])
    if cfg.enable_transition:
        argv.append("--enable-transition")
    if cfg.warm_start:
        argv.extend(["--init-student", str(cfg.base_teacher_path)])
    if cfg.bf16:
        argv.append("--bf16")
    for did, weight in sorted(admitted_weights.items()):
        argv.extend(["--deck-weight", f"{did}={weight:.3f}"])

    cli_ok = False
    if validate_cli:
        parsed = parse_distill_args(argv)
        assert parsed.value_head_residual_dim == cfg.value_head_residual_dim
        assert parsed.value_residual_lr_scale == cfg.value_residual_lr_scale
        assert parsed.warm_early_stop_spec_acc == cfg.warm_early_stop_spec_acc
        cli_ok = True

    cmd_parts = ["python", "-m", "tcg_ai.common.training.distillation.train", *argv]
    cmd_str = " ".join(shlex.quote(part) for part in cmd_parts)

    return P4DistillPlan(
        schema=P4_PLAN_SCHEMA,
        generation=cfg.generation,
        selected_clusters=tuple(selected_clusters),
        admission_verdicts=tuple(verdicts),
        admitted_deck_weights=admitted_weights,
        teacher_registry_path=registry_path,
        teacher_registry_payload=registry_payload,
        distill_argv=tuple(argv),
        distill_command=cmd_str,
        cli_validated=cli_ok,
    )


def run_smoke_demo(
    decks_dir: Path = DEFAULT_TOURNAMENT_DECKS_DIR,
    *,
    k: int = 8,
    out_dir: Path | None = None,
) -> P4DistillPlan:
    """基于本地 36 套真实赛事构筑运行 K=8 原型聚类与 P4 蒸馏编排端到端演练

    演练覆盖：
    - 真实 36 套赛事构筑聚类筛选 Top-8 原型簇（含布达佩斯凯南、莉莉娅等裂变簇）；
    - 构造 8 位候选专精 LoRA（5 位达标放行 + 3 位典型违规分别触发增益不足、E5 `P90=0.1407` 红线与非目标遗忘拦截）；
    - 自动输出 `v7-teachers/1` 注册表并通过 `distillation.train.parse_args` 校验全部参数合法性。

    Args:
        decks_dir: 赛事构筑目录（不存在时回退至合成演示池）。
        k: 目标筛选原型簇数（默认 `8`）。
        out_dir: 可选落盘目录（不传时仅内存构建）。

    Returns:
        已校验的 `P4DistillPlan`。
    """
    if decks_dir.is_dir():
        decks = load_decks_from_dir(decks_dir)
    else:
        decks = [
            DeckListSpec(
                deck_id=f"synth-deck-{i:02d}",
                legend=f"riftbound:leg-{i // 2}",
                chosen_champion=f"riftbound:ch-{i // 2}",
                main_counts={f"riftbound:card_{i}_{j}": 3 for j in range(13)},
            )
            for i in range(12)
        ]

    # 模拟母本短板分（高协同复杂簇赋予较高短板权，模拟 scorecard Worst-5 喂入）。
    weakness = {
        "budapest-12": 0.85,
        "budapest-05": 0.80,
        "budapest-irelia": 0.78,
        "manila-kennen": 0.72,
    }
    base_path = Path("models/rnad_u013723.inference.safetensors")
    selected = select_top_k_archetype_clusters(
        decks,
        k=k,
        max_distance=0.45,
        deck_weakness_scores=weakness,
        warm_start_parent=str(base_path),
    )

    # 为 Top-K 簇模拟候选专精评测：前 5 个健康达标，后 3 个分别模拟弱增益、E5 红线与灾难遗忘拦截。
    candidates: list[SpecialistEvalMetrics] = []
    for idx, cl in enumerate(selected):
        spec_file = Path(f"models/specialists/{cl.medoid_deck_id}.inference.safetensors")
        if idx == len(selected) - 3 and len(selected) >= 6:
            # 拦截案例 1：增益不足（模拟 manila-kennen +0.86 pp）。
            candidates.append(
                SpecialistEvalMetrics(
                    cluster_id=cl.cluster_id,
                    medoid_deck_id=cl.medoid_deck_id,
                    target_deck_ids=cl.member_deck_ids,
                    weights_path=spec_file,
                    net_gain_pp=0.86,
                    net_gain_lb95_pp=-0.20,
                    mirror_winrate=0.515,
                    non_target_delta_pp=0.10,
                )
            )
        elif idx == len(selected) - 2 and len(selected) >= 6:
            # 拦截案例 2：scorecard E5 明牌必败红线超标（模拟 u14000 P90=0.1407）。
            bad_sc = {
                "dimensions": {
                    "tactical_safety": {
                        "holdout_summary": {"beneficiary_flip": {"provably_lost_v_pub_p90": 0.1407}},
                        "hidden_zone_zero_leakage": {"passed": True, "max_abs_diff": 0.0},
                    },
                    "value_calibration_plasticity": {
                        "calibration": {"ece_10": 0.0845},
                        "reversal": {"high_conf_reversal_rate": 0.072},
                    },
                    "opening_tempo_health": {"error_games": 0},
                }
            }
            candidates.append(
                SpecialistEvalMetrics(
                    cluster_id=cl.cluster_id,
                    medoid_deck_id=cl.medoid_deck_id,
                    target_deck_ids=cl.member_deck_ids,
                    weights_path=spec_file,
                    net_gain_pp=3.80,
                    net_gain_lb95_pp=1.20,
                    mirror_winrate=0.59,
                    non_target_delta_pp=0.20,
                    scorecard_report=bad_sc,
                )
            )
        elif idx == len(selected) - 1 and len(selected) >= 6:
            # 拦截案例 3：非目标构筑灾难遗忘（-2.8 pp < -1.0 pp）。
            candidates.append(
                SpecialistEvalMetrics(
                    cluster_id=cl.cluster_id,
                    medoid_deck_id=cl.medoid_deck_id,
                    target_deck_ids=cl.member_deck_ids,
                    weights_path=spec_file,
                    net_gain_pp=3.10,
                    net_gain_lb95_pp=0.90,
                    mirror_winrate=0.57,
                    non_target_delta_pp=-2.80,
                )
            )
        else:
            good_sc = {
                "dimensions": {
                    "tactical_safety": {
                        "holdout_summary": {"beneficiary_flip": {"provably_lost_v_pub_p90": 0.018}},
                        "hidden_zone_zero_leakage": {"passed": True, "max_abs_diff": 0.0},
                    },
                    "value_calibration_plasticity": {
                        "calibration": {"ece_10": 0.022},
                        "reversal": {"high_conf_reversal_rate": 0.024},
                    },
                    "opening_tempo_health": {"error_games": 0},
                }
            }
            candidates.append(
                SpecialistEvalMetrics(
                    cluster_id=cl.cluster_id,
                    medoid_deck_id=cl.medoid_deck_id,
                    target_deck_ids=cl.member_deck_ids,
                    weights_path=spec_file,
                    net_gain_pp=3.60 - 0.25 * idx,
                    net_gain_lb95_pp=1.10,
                    mirror_winrate=0.585 - 0.01 * idx,
                    non_target_delta_pp=0.15,
                    scorecard_report=good_sc,
                )
            )

    pipe_cfg = P4DistillPipelineConfig(
        generation=2,
        out_dir=out_dir or Path("runs/v8_p4_distill_smoke"),
        decks_dir=decks_dir,
        base_teacher_path=base_path,
        student_tier="tiny",
        warm_start=True,
        value_head_residual_dim=128,
        value_residual_lr_scale=1.5,
        warm_early_stop_winrate=0.495,
        warm_early_stop_spec_acc=0.92,
    )
    plan = build_p4_distill_plan(selected, candidates, pipeline_config=pipe_cfg, validate_cli=True)
    if out_dir is not None:
        plan.write_artifacts(out_dir)
    return plan


def main(argv: Sequence[str] | None = None) -> None:
    """P4 原型专精协同蒸馏编排命令行入口"""
    cli = argparse.ArgumentParser(description="符文战场 P4 原型专精 → 通用主网协同蒸馏编排管线")
    cli.add_argument("--smoke", action="store_true", help="基于真实 36 套赛事构筑运行 K=8 离线演练并校验 CLI 参数")
    cli.add_argument("--decks-dir", type=Path, default=DEFAULT_TOURNAMENT_DECKS_DIR, help="输入构筑目录")
    cli.add_argument("--top-k", type=int, default=8, help="筛选 Top-K 原型簇数（默认 8）")
    cli.add_argument("--out-dir", type=Path, default=None, help="可选落盘目录（输出注册表/计划 JSON/Markdown）")
    args = cli.parse_args(argv)

    if not args.smoke:
        cli.error("目前命令行入口需传入 --smoke 执行演练，正式编排请导入 build_p4_distill_plan")

    plan = run_smoke_demo(args.decks_dir, k=args.top_k, out_dir=args.out_dir)
    print(plan.format_markdown_report())


if __name__ == "__main__":
    main()
