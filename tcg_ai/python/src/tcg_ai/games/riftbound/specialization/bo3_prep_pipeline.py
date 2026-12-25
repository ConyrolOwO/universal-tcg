r"""符文战场 P3 大赛 BO3 一键备赛总编排器（贯通原型路由、OOD 审计、8 张合法备牌与 BO3 联合优化）

实现视频 10:30 启发的完整大赛备赛闭环：「指定 $3 \sim 10$ 套预期比赛环境主流构筑与占比 →
自动识别我方候选构筑原型与 AI 操作偏差风险 → 为无备牌人类 BO1 / OOD 构筑合成严格合法的 8 张
科技备牌池 → 联合优化去混淆 BO1/BO3/DRO+CVaR 排序与逐对局 `IN/OUT` 换备速查表 → 一键导出
Obsidian 中文《大赛 BO3 备赛战术手册》与结构化 JSON」。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tcg_ai.common.training.runtime import ROOT
from tcg_ai.games.riftbound.specialization.archetype_router import (
    ArchetypeCluster,
    DeckListSpec,
    DualScaleDeckEmbedder,
    PilotBiasRiskReport,
    PilotBiasRiskScorer,
    cluster_decks_by_overlap,
    load_deck_spec,
)
from tcg_ai.games.riftbound.specialization.meta_optimizer import (
    CandidateDeckProfile,
    CardMarginalEffect,
    MetaDeckOptimizer,
    MetaOptimizationSummary,
    MetaOptimizerConfig,
    MetaTarget,
)
from tcg_ai.games.riftbound.specialization.ood_deck_audit import (
    RIFTBOUND_DOMAINS,
    deck_mainboard_sha256,
    extract_deck_domains,
)
from tcg_ai.games.riftbound.specialization.sideboard_tech_pool import (
    ALL_TECH_ROLES,
    DomainTechPrior,
    build_matchup_card_effects,
    extract_domain_tech_prior,
    synthesize_legal_sideboard,
    validate_sideboard_legality,
)

DEFAULT_TOURNAMENT_DECKS_DIR = ROOT / "tcg_database/games/riftbound/decks/tournament"
BO3_PREP_SCHEMA = "v8-bo3-prep-playbook/1"


@dataclass(frozen=True)
class BO3PrepConfig:
    """大赛 BO3 一键备赛总编排超参配置"""

    tournament_name: str = "符文战场大赛 BO3 备赛"
    target_sideboard_size: int = 8
    max_copies_per_card: int = 3
    preferred_copies_per_tech: int = 2
    cluster_max_distance: float = 0.45
    dro_rho: float = 0.20
    cvar_alpha: float = 0.25
    uncertainty_penalty: float = 0.50
    force_resynthesize_sideboard: bool = False
    w_bo1_expected: float = 0.25
    w_bo3_expected: float = 0.40
    w_robust_floor: float = 0.25
    w_ood_robustness: float = 0.10


@dataclass(frozen=True)
class CandidatePrepInput:
    """传入大赛 BO3 备赛管线的单套我方候选构筑输入

    Attributes:
        deck: 我方候选构筑（兼容无备牌 BO1 人类构筑、Batch 11 OOD 构筑与含备牌赛事构筑）。
        raw_g1_winrates: 冻结通用主网对预期环境各主流对手的 G1 胜率映射。
        adapted_g1_winrates: 可选的经 TTA / LoRA Soup / 搜索去混淆标定后的 G1 胜率映射。
        games_per_matchup: 可选的各对阵有效样本局数。
        matchup_card_effects: 可选的自定义各对局单卡边际胜率贡献；缺省时由 `sideboard_tech_pool` 自动生成。
        explicit_post_sb_winrates: 可选的实测换备后（G2/G3）胜率覆盖。
        ood_winrate: 可选的未知环境 OOD 泛化胜率。
    """

    deck: DeckListSpec
    raw_g1_winrates: Mapping[str, float]
    adapted_g1_winrates: Mapping[str, float] | None = None
    games_per_matchup: Mapping[str, int] = field(default_factory=dict)
    matchup_card_effects: Mapping[str, Mapping[str, CardMarginalEffect]] | None = None
    explicit_post_sb_winrates: Mapping[str, float] | None = None
    ood_winrate: float | None = None


@dataclass(frozen=True)
class CandidatePrepDiagnostics:
    """单套候选构筑在备赛流水线中的原型归属、操作偏差风险与 8 张备牌合成审计"""

    deck_id: str
    legend: str
    domains: tuple[str, ...]
    mainboard_sha256: str
    archetype_cluster_id: str
    archetype_medoid_id: str
    pilot_bias: PilotBiasRiskReport
    sideboard_source: str
    sideboard: dict[str, int]
    sideboard_roles: dict[str, int]
    sideboard_distinct_roles: int
    sideboard_valid: bool
    sideboard_violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的单套候选构筑备赛诊断"""
        return {
            "deck_id": self.deck_id,
            "legend": self.legend,
            "domains": list(self.domains),
            "mainboard_sha256": self.mainboard_sha256,
            "archetype_cluster_id": self.archetype_cluster_id,
            "archetype_medoid_id": self.archetype_medoid_id,
            "pilot_bias": {
                "tier": self.pilot_bias.tier.value,
                "risk_score": self.pilot_bias.risk_score,
                "unseen_copy_ratio": self.pilot_bias.unseen_copy_ratio,
                "nearest_wjac": self.pilot_bias.nearest_wjac,
                "nearest_training_deck_id": self.pilot_bias.nearest_training_deck_id,
                "recommended_action": self.pilot_bias.recommended_action,
            },
            "sideboard_source": self.sideboard_source,
            "sideboard": dict(self.sideboard),
            "sideboard_size": sum(self.sideboard.values()),
            "sideboard_roles": dict(self.sideboard_roles),
            "sideboard_distinct_roles": self.sideboard_distinct_roles,
            "sideboard_valid": self.sideboard_valid,
            "sideboard_violations": list(self.sideboard_violations),
        }


@dataclass(frozen=True)
class BO3TournamentPrepPlaybook:
    """大赛 BO3 一键备赛完整战术手册与结构化 JSON 工件

    Attributes:
        schema: 输出 JSON 协议版本。
        tournament_name: 赛事或演练标题。
        meta_targets: 预期比赛环境的 3–10 套主流对手与占比。
        meta_archetype_clusters: 预期环境对手的 UPGMA 原型聚类结果（提示同传奇异构分化）。
        meta_domain_shares: 按预期环境占比加权的 6 大领域分布。
        tech_prior_summary: 科技备牌先验池统计摘要。
        candidate_diagnostics: 候选构筑 ID 到原型/风险/备牌审计的映射。
        optimization_summary: `MetaDeckOptimizer` 输出的联合排序与逐对局换备方案。
        all_sideboards_valid: 全部候选构筑 8 张备牌是否均实现 0 违规合法。
        recommended_deck_id: 综合排名第 1 的首推构筑 ID。
    """

    schema: str
    tournament_name: str
    meta_targets: tuple[MetaTarget, ...]
    meta_archetype_clusters: tuple[ArchetypeCluster, ...]
    meta_domain_shares: dict[str, float]
    tech_prior_summary: dict[str, Any]
    candidate_diagnostics: dict[str, CandidatePrepDiagnostics]
    optimization_summary: MetaOptimizationSummary
    all_sideboards_valid: bool
    recommended_deck_id: str

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的完整大赛备赛战术手册"""
        return {
            "schema": self.schema,
            "tournament_name": self.tournament_name,
            "recommended_deck_id": self.recommended_deck_id,
            "all_sideboards_valid": self.all_sideboards_valid,
            "meta_targets": [
                {
                    "deck_id": t.deck_id,
                    "share": round(self.optimization_summary.meta_shares[t.deck_id], 6),
                    "legend": t.deck.legend if t.deck is not None else "",
                    "domains": list(extract_deck_domains(t.deck)) if t.deck is not None else [],
                }
                for t in self.meta_targets
            ],
            "meta_archetype_clusters": [
                {
                    "cluster_id": c.cluster_id,
                    "medoid_deck_id": c.medoid_deck_id,
                    "members": list(c.member_deck_ids),
                    "mean_intra_wjac": round(c.mean_intra_wjac, 4),
                }
                for c in self.meta_archetype_clusters
            ],
            "meta_domain_shares": dict(self.meta_domain_shares),
            "tech_prior_summary": dict(self.tech_prior_summary),
            "candidate_diagnostics": {cid: diag.to_dict() for cid, diag in self.candidate_diagnostics.items()},
            "optimization_summary": self.optimization_summary.to_dict(),
        }

    def format_obsidian_playbook(self, *, top_n_sideboard_guides: int = 2) -> str:
        """渲染可直接粘贴至 Obsidian 笔记的中文《大赛 BO3 备赛战术手册》

        Args:
            top_n_sideboard_guides: 输出逐对局详细 `IN/OUT` 换备速查表的头部推荐构筑数量（默认前 2 套）。

        Returns:
            格式规范的中文 Markdown 字符串。
        """
        opt = self.optimization_summary
        lines = [
            f"# {self.tournament_name} · 大赛 BO3 备赛战术手册",
            "",
            f"- **首推主战构筑**：`{self.recommended_deck_id}`（综合分 "
            f"`{opt.ranked_candidates[0].composite_score * 100:.2f}%`，BO3 期望大场 "
            f"`{opt.ranked_candidates[0].bo3_expected_match_winrate * 100:.2f}%`）",
            f"- **8 张备牌合规审计**：`{'ALL PASS (0 violations)' if self.all_sideboards_valid else 'HAS VIOLATIONS'}`"
            f"（先验池索引 `{self.tech_prior_summary.get('total_indexed_cards', 0)}` 张，"
            f"含 `{self.tech_prior_summary.get('sideboard_prior_cards', 0)}` 张赛事高频科技卡）",
            f"- **防操作偏差告警**：冻结/适应榜首反转=`{opt.pilot_bias_rank_reversal}`；待保护未标定构筑="
            + (", ".join(f"`{cid}`" for cid in opt.protected_candidates) if opt.protected_candidates else "无"),
            "",
            "## 一、预期比赛环境与原型结构剖析",
            "",
            "| 预期主流构筑 | 环境占比 | 传奇 | 领域 | 所属原型簇 |",
            "| --- | ---: | --- | --- | --- |",
        ]
        cl_by_member = {m: c.cluster_id for c in self.meta_archetype_clusters for m in c.member_deck_ids}
        for t in self.meta_targets:
            share = opt.meta_shares[t.deck_id]
            leg = (t.deck.legend.partition(":")[2] or t.deck.legend) if t.deck is not None else "-"
            doms = "+".join(extract_deck_domains(t.deck)) if t.deck is not None else "-"
            cl_id = cl_by_member.get(t.deck_id, "-")
            lines.append(f"| `{t.deck_id}` | {share * 100:.1f}% | `{leg}` | `{doms}` | `{cl_id}` |")

        dom_desc = ", ".join(f"`{d}` {self.meta_domain_shares.get(d, 0.0) * 100:.1f}%" for d in RIFTBOUND_DOMAINS)
        lines.extend(
            [
                "",
                f"- **环境领域权重**：{dom_desc}",
                f"- **环境原型簇数**：`{len(self.meta_archetype_clusters)}` 个（同传奇若分属不同簇须分开定制换备方案）",
                "",
                "## 二、候选构筑去混淆综合排名",
                "",
                opt.format_markdown_report(),
                "",
                "## 三、候选构筑 8 张科技备牌池与合法性审计",
                "",
                "| 排名 | 构筑 ID | 领域 | 备牌来源 | 标签覆盖 | 合法性 | 8 张备牌明细 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for r in opt.ranked_candidates:
            diag = self.candidate_diagnostics[r.deck_id]
            dom_s = "+".join(diag.domains) if diag.domains else "-"
            sb_desc = ", ".join(
                f"`{(cid.partition(':')[2] or cid)}`×{cnt}" for cid, cnt in sorted(diag.sideboard.items())
            )
            valid_s = "PASS" if diag.sideboard_valid else f"FAIL({len(diag.sideboard_violations)})"
            lines.append(
                f"| #{r.rank} | `{r.deck_id}` | `{dom_s}` | `{diag.sideboard_source}` | "
                f"{diag.sideboard_distinct_roles}/4 | {valid_s} | {sb_desc} |"
            )

        lines.extend(["", "## 四、推荐构筑逐对局 BO3 换备速查表"])
        for r in opt.ranked_candidates[: max(1, top_n_sideboard_guides)]:
            diag = self.candidate_diagnostics[r.deck_id]
            dom_tag = "+".join(diag.domains)
            lines.extend(
                [
                    "",
                    f"### #{r.rank} `{r.deck_id}`（`{dom_tag}` · 风险档 `{diag.pilot_bias.tier.value}` · "
                    f"BO3 `{r.bo3_expected_match_winrate * 100:.2f}%` / DRO `{r.bo3_dro_lower_bound * 100:.2f}%`）",
                    "",
                    "| 对手构筑 | 占比 | G1 胜率 | 换备后 | BO3 大场 (净增) | 换入 (IN) | 换出 (OUT) |",
                    "| --- | ---: | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for t in self.meta_targets:
                plan = r.sideboard_plans[t.deck_id]
                share = opt.meta_shares[t.deck_id]
                in_s = (
                    ", ".join(f"+{cnt} `{(c.partition(':')[2] or c)}`" for c, cnt in sorted(plan.in_cards.items()))
                    or "-"
                )
                out_s = (
                    ", ".join(f"-{cnt} `{(c.partition(':')[2] or c)}`" for c, cnt in sorted(plan.out_cards.items()))
                    or "-"
                )
                lines.append(
                    f"| `{t.deck_id}` | {share * 100:.1f}% | {plan.g1_winrate * 100:.1f}% | "
                    f"{plan.expected_post_sb_winrate * 100:.1f}% | "
                    f"{plan.expected_bo3_match_winrate * 100:.1f}% ({plan.expected_bo3_gain * 100:+.1f}pp) | "
                    f"{in_s} | {out_s} |"
                )

        return "\n".join(lines)


def _compute_meta_domain_shares(
    meta_targets: Sequence[MetaTarget],
    meta_shares: Mapping[str, float],
) -> dict[str, float]:
    acc: Counter[str] = Counter()
    total_mass = 0.0
    for target in meta_targets:
        if target.deck is None:
            continue
        doms = extract_deck_domains(target.deck)
        if not doms:
            continue
        w = float(meta_shares[target.deck_id]) / len(doms)
        for d in doms:
            acc[d] += w
            total_mass += w
    if total_mass <= 0.0:
        return {d: 0.0 for d in RIFTBOUND_DOMAINS}
    return {d: round(float(acc.get(d, 0.0) / total_mass), 4) for d in RIFTBOUND_DOMAINS}


def run_bo3_tournament_prep(
    meta_targets: Sequence[MetaTarget],
    candidates: Sequence[CandidatePrepInput],
    *,
    reference_decks: Sequence[DeckListSpec] | str | Path = DEFAULT_TOURNAMENT_DECKS_DIR,
    tech_prior: DomainTechPrior | None = None,
    embedder: DualScaleDeckEmbedder | None = None,
    card_ids: Sequence[str] | None = None,
    card_struct_features: np.ndarray | None = None,
    config: BO3PrepConfig | None = None,
) -> BO3TournamentPrepPlaybook:
    """端到端运行 P3 大赛 BO3 一键备赛总编排流水线

    全流程自动完成：
    1. 加载参考赛事卡池并提取严格同领域合法的科技备牌先验（`extract_domain_tech_prior`）；
    2. 对预期比赛环境主流对手及候选构筑运行原型聚类（`cluster_decks_by_overlap`）与零 GPU 操作偏差
       风险评分（`PilotBiasRiskScorer`）；
    3. 为无备牌的 BO1 人类/OOD 构筑或超限备牌构筑自动合成严格合法的 8 张科技备牌池（`synthesize_legal_sideboard`）；
    4. 调用 `MetaDeckOptimizer` 执行去混淆强度标定、BO3 换备求解、DRO/CVaR 稳健排序与防误淘汰保护；
    5. 打包产出可直接渲染 Obsidian 战术手册的 `BO3TournamentPrepPlaybook`。

    Args:
        meta_targets: 预期比赛环境中的 3–10 套主流对手构筑与环境占比。
        candidates: 参与备赛筛选的我方候选构筑输入列表。
        reference_decks: 用于操作偏差评分与备牌先验提取的参考赛事构筑列表或目录。
        tech_prior: 可选预计算好的 `DomainTechPrior`；缺省时由 `reference_decks` 自动提取。
        embedder: 可选双尺度构筑特征提取器（透传给 `PilotBiasRiskScorer`）。
        card_ids: 可选规则包卡牌 ID 序列（配合 `card_struct_features` 提升四标签精度）。
        card_struct_features: 可选规则包 64 维静态结构特征矩阵。
        config: 可选备赛流水线超参配置。

    Returns:
        完整的 `BO3TournamentPrepPlaybook` 对象。

    Raises:
        ValueError: 目标环境或候选列表为空，或参考构筑目录为空。
    """
    if not meta_targets:
        raise ValueError("meta_targets must be non-empty")
    if not candidates:
        raise ValueError("candidates must be non-empty")
    cfg = config or BO3PrepConfig()

    if isinstance(reference_decks, str | Path):
        ref_dir = Path(reference_decks)
        if not ref_dir.is_dir():
            raise FileNotFoundError(f"reference_decks directory not found: {ref_dir}")
        ref_list = [
            load_deck_spec(p)
            for p in sorted(ref_dir.iterdir())
            if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml"}
        ]
    else:
        ref_list = list(reference_decks)
    if not ref_list:
        raise ValueError("reference_decks must be non-empty")

    prior = tech_prior or extract_domain_tech_prior(
        ref_list,
        card_ids=card_ids,
        card_struct_features=card_struct_features,
    )
    risk_scorer = PilotBiasRiskScorer(ref_list, embedder=embedder)

    meta_opp_decks = [t.deck for t in meta_targets if t.deck is not None]
    meta_clusters = (
        tuple(cluster_decks_by_overlap(meta_opp_decks, max_distance=cfg.cluster_max_distance)) if meta_opp_decks else ()
    )

    # 对候选构筑联合聚类以给出稳定原型归属。
    cand_decks = [c.deck for c in candidates]
    cand_clusters = cluster_decks_by_overlap(cand_decks, max_distance=cfg.cluster_max_distance)
    cand_cluster_map = {m: (cl.cluster_id, cl.medoid_deck_id) for cl in cand_clusters for m in cl.member_deck_ids}

    diagnostics: dict[str, CandidatePrepDiagnostics] = {}
    profiles: list[CandidateDeckProfile] = []

    for item in candidates:
        orig_deck = item.deck
        bias_report = risk_scorer.score(orig_deck)
        existing_sb_size = sum(orig_deck.sideboard.values())
        existing_violations = (
            validate_sideboard_legality(
                orig_deck,
                prior,
                expected_sideboard_size=cfg.target_sideboard_size,
                max_copies_per_card=cfg.max_copies_per_card,
            )
            if existing_sb_size > 0
            else ("empty_sideboard",)
        )

        if (
            not cfg.force_resynthesize_sideboard
            and existing_sb_size == cfg.target_sideboard_size
            and not existing_violations
        ):
            final_deck = orig_deck
            sb_source = "existing_legal"
            sb_violations: tuple[str, ...] = ()
            role_dist = {r.value: 0 for r in ALL_TECH_ROLES}
            for cid, cnt in final_deck.sideboard.items():
                info = prior.cards.get(cid)
                if info is not None:
                    role_dist[info.role.value] += cnt
            distinct_roles = sum(1 for v in role_dist.values() if v > 0)
        else:
            synth = synthesize_legal_sideboard(
                orig_deck,
                prior,
                meta_opponents=meta_opp_decks or ref_list[:6],
                target_sideboard_size=cfg.target_sideboard_size,
                max_copies_per_card=cfg.max_copies_per_card,
                preferred_copies_per_tech=cfg.preferred_copies_per_tech,
            )
            final_deck = synth.deck_with_sideboard
            sb_source = "synthesized_bo1" if existing_sb_size == 0 else "synthesized_normalized_8"
            sb_violations = synth.violations
            role_dist = dict(synth.role_distribution)
            distinct_roles = synth.distinct_roles_covered

        # 自动补齐未显式提供单卡边际增益的对局，实现零样板直连 meta_optimizer。
        resolved_effects: dict[str, Mapping[str, CardMarginalEffect]] = {}
        custom_effs = item.matchup_card_effects or {}
        for target in meta_targets:
            oid = target.deck_id
            if oid in custom_effs:
                resolved_effects[oid] = custom_effs[oid]
            elif target.deck is not None:
                resolved_effects[oid] = build_matchup_card_effects(final_deck, target.deck, prior)
            else:
                resolved_effects[oid] = {}

        cl_id, medoid_id = cand_cluster_map.get(orig_deck.deck_id, ("singleton", orig_deck.deck_id))
        diagnostics[orig_deck.deck_id] = CandidatePrepDiagnostics(
            deck_id=orig_deck.deck_id,
            legend=orig_deck.legend,
            domains=extract_deck_domains(orig_deck),
            mainboard_sha256=deck_mainboard_sha256(orig_deck),
            archetype_cluster_id=cl_id,
            archetype_medoid_id=medoid_id,
            pilot_bias=bias_report,
            sideboard_source=sb_source,
            sideboard=dict(final_deck.sideboard),
            sideboard_roles=role_dist,
            sideboard_distinct_roles=distinct_roles,
            sideboard_valid=(len(sb_violations) == 0),
            sideboard_violations=sb_violations,
        )

        profiles.append(
            CandidateDeckProfile(
                deck=final_deck,
                raw_g1_winrates=item.raw_g1_winrates,
                adapted_g1_winrates=item.adapted_g1_winrates,
                games_per_matchup=item.games_per_matchup,
                matchup_card_effects=resolved_effects,
                explicit_post_sb_winrates=item.explicit_post_sb_winrates,
                ood_winrate=item.ood_winrate,
                pilot_bias=bias_report,
            )
        )

    opt_cfg = MetaOptimizerConfig(
        w_bo1_expected=cfg.w_bo1_expected,
        w_bo3_expected=cfg.w_bo3_expected,
        w_robust_floor=cfg.w_robust_floor,
        w_ood_robustness=cfg.w_ood_robustness,
        dro_rho=cfg.dro_rho,
        cvar_alpha=cfg.cvar_alpha,
        uncertainty_penalty=cfg.uncertainty_penalty,
        max_sideboard_size=cfg.target_sideboard_size,
        max_copies_per_card=cfg.max_copies_per_card,
    )
    optimizer = MetaDeckOptimizer(meta_targets, config=opt_cfg, risk_scorer=risk_scorer)
    opt_summary = optimizer.rank_candidates(profiles)

    all_valid = all(d.sideboard_valid for d in diagnostics.values())
    dom_shares = _compute_meta_domain_shares(meta_targets, opt_summary.meta_shares)

    return BO3TournamentPrepPlaybook(
        schema=BO3_PREP_SCHEMA,
        tournament_name=cfg.tournament_name,
        meta_targets=tuple(meta_targets),
        meta_archetype_clusters=meta_clusters,
        meta_domain_shares=dom_shares,
        tech_prior_summary=prior.summary_dict(),
        candidate_diagnostics=diagnostics,
        optimization_summary=opt_summary,
        all_sideboards_valid=all_valid,
        recommended_deck_id=opt_summary.ranked_candidates[0].deck_id,
    )


def _strip_sideboard(deck: DeckListSpec, *, new_id: str | None = None) -> DeckListSpec:
    return DeckListSpec(
        deck_id=new_id or deck.deck_id,
        legend=deck.legend,
        chosen_champion=deck.chosen_champion,
        main_counts=deck.main_counts,
        battlefields=deck.battlefields,
        runes=deck.runes,
        sideboard={},
    )


def run_smoke_demo(
    *,
    tournament_dir: Path = DEFAULT_TOURNAMENT_DECKS_DIR,
    ood_json_path: Path | None = None,
) -> BO3TournamentPrepPlaybook:
    """基于真实 36 套赛事构筑与可选 Batch 11 黄金 OOD 留出池运行 6 套主流环境 BO3 备赛演练

    Args:
        tournament_dir: 真实 36 套赛事构筑目录。
        ood_json_path: 可选 Batch 11 黄金 OOD 清单 JSON（若存在则自动纳入 2 套真实未见传奇人类 BO1 构筑）。

    Returns:
        完整的 `BO3TournamentPrepPlaybook`。
    """
    tourney_decks = [load_deck_spec(p) for p in sorted(tournament_dir.glob("*.json"))]
    by_id = {d.deck_id: d for d in tourney_decks}

    preferred = [
        ("budapest-12", 0.24),
        ("budapest-irelia", 0.20),
        ("budapest-05", 0.18),
        ("budapest-06", 0.14),
        ("manila-kennen", 0.12),
        ("budapest-04", 0.12),
    ]
    meta_targets = [MetaTarget(did, share, by_id[did]) for did, share in preferred if did in by_id]
    mids = [t.deck_id for t in meta_targets]

    # 尝试从 Batch 11 黄金 OOD 留出池加载 2 套真实未见传奇无备牌 BO1 人类构筑；不可用时合成替代。
    ood_loaded: list[DeckListSpec] = []
    if ood_json_path is not None and ood_json_path.is_file():
        manifest = json.loads(ood_json_path.read_text(encoding="utf-8"))
        for entry in manifest.get("decks", []):
            src = entry.get("source_path")
            if entry.get("stratum") == "unseen_legend" and src and Path(src).is_file():
                ood_loaded.append(_strip_sideboard(load_deck_spec(src)))
                if len(ood_loaded) >= 2:
                    break

    if len(ood_loaded) < 2:
        ood_loaded = [
            DeckListSpec(
                deck_id="ood-unseen-calibrated",
                legend="riftbound:unseen-leg-a",
                chosen_champion="riftbound:unseen-ch-a",
                main_counts={f"riftbound:ua_{i:02d}": 3 for i in range(13)},
                runes={"riftbound:fury-rune": 6, "riftbound:mind-rune": 6},
            ),
            DeckListSpec(
                deck_id="ood-unseen-uncalibrated",
                legend="riftbound:unseen-leg-b",
                chosen_champion="riftbound:unseen-ch-b",
                main_counts={f"riftbound:ub_{i:02d}": 3 for i in range(13)},
                runes={"riftbound:calm-rune": 6, "riftbound:order-rune": 6},
            ),
        ]

    cand_combo = _strip_sideboard(by_id["budapest-12"], new_id="prep-kennen-combo")
    cand_mid = _strip_sideboard(by_id["budapest-06"], new_id="prep-nasus-midrange")
    cand_polar = _strip_sideboard(by_id["budapest-05"], new_id="prep-lillia-polarized")
    cand_ood_cal = ood_loaded[0]
    cand_ood_uncal = ood_loaded[1]

    candidates = [
        CandidatePrepInput(
            deck=cand_combo,
            raw_g1_winrates=dict(zip(mids, [0.47, 0.46, 0.49, 0.48, 0.45, 0.48], strict=True)),
            adapted_g1_winrates=dict(zip(mids, [0.58, 0.57, 0.56, 0.59, 0.55, 0.56], strict=True)),
            games_per_matchup=dict.fromkeys(mids, 120),
            ood_winrate=0.55,
        ),
        CandidatePrepInput(
            deck=cand_mid,
            raw_g1_winrates=dict(zip(mids, [0.53, 0.54, 0.53, 0.52, 0.54, 0.52], strict=True)),
            adapted_g1_winrates=dict(zip(mids, [0.53, 0.54, 0.53, 0.53, 0.54, 0.53], strict=True)),
            games_per_matchup=dict.fromkeys(mids, 120),
            ood_winrate=0.52,
        ),
        CandidatePrepInput(
            deck=cand_polar,
            raw_g1_winrates=dict(zip(mids, [0.57, 0.56, 0.52, 0.30, 0.55, 0.51], strict=True)),
            adapted_g1_winrates=dict(zip(mids, [0.58, 0.57, 0.52, 0.32, 0.55, 0.52], strict=True)),
            games_per_matchup=dict.fromkeys(mids, 120),
            ood_winrate=0.50,
        ),
        CandidatePrepInput(
            deck=cand_ood_cal,
            raw_g1_winrates=dict(zip(mids, [0.44, 0.45, 0.47, 0.46, 0.48, 0.46], strict=True)),
            adapted_g1_winrates=dict(zip(mids, [0.54, 0.53, 0.55, 0.54, 0.56, 0.53], strict=True)),
            games_per_matchup=dict.fromkeys(mids, 100),
            ood_winrate=0.54,
        ),
        CandidatePrepInput(
            deck=cand_ood_uncal,
            raw_g1_winrates=dict(zip(mids, [0.50, 0.49, 0.51, 0.50, 0.49, 0.50], strict=True)),
            adapted_g1_winrates=None,  # 故意未做 TTA 标定，验证真实未见传奇 OOD 自动触发保护名单！
            games_per_matchup=dict.fromkeys(mids, 60),
            ood_winrate=0.50,
        ),
    ]

    return run_bo3_tournament_prep(
        meta_targets,
        candidates,
        reference_decks=tourney_decks,
        config=BO3PrepConfig(tournament_name="符文战场 6 套主流环境 BO3 备赛演练"),
    )


def main(argv: Sequence[str] | None = None) -> None:
    """大赛 BO3 一键备赛总编排命令行入口"""
    cli = argparse.ArgumentParser(description="符文战场 P3 大赛 BO3 一键备赛总编排器")
    cli.add_argument(
        "--smoke", action="store_true", help="基于真实 36 套赛事卡组与 Batch 11 OOD 构筑运行 6 套主流环境演练"
    )
    cli.add_argument("--tournament-dir", type=Path, default=DEFAULT_TOURNAMENT_DECKS_DIR, help="参考赛事构筑目录")
    cli.add_argument("--ood-json", type=Path, default=None, help="可选 Batch 11 黄金 OOD 清单 JSON 路径")
    cli.add_argument("--out-md", type=Path, default=None, help="可选输出 Obsidian Markdown 战术手册路径")
    cli.add_argument("--out-json", type=Path, default=None, help="可选输出结构化 JSON 路径")
    args = cli.parse_args(argv)

    if not args.smoke:
        cli.error("目前命令行入口需传入 --smoke 执行备赛演练，自定义环境请导入 run_bo3_tournament_prep")

    playbook = run_smoke_demo(tournament_dir=args.tournament_dir, ood_json_path=args.ood_json)
    md = playbook.format_obsidian_playbook(top_n_sideboard_guides=2)
    print(md)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(playbook.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
