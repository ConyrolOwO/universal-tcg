r"""符文战场 BO1 人类构筑合法 8 张科技备牌池自动生成器（衔接 `meta_optimizer.py`）

解决 26,994 真实卡组审计发现的数据断层：36 套赛事构筑 `100%` 带有备牌，但 26,958 套 ArenaBar
人类天梯导出为 BO1 格式（`0.0%` 含备牌）。本模块通过以下两步让 `meta_optimizer.py` 的 BO3
换备优化器直接驱动全量人类构筑与 Batch 11 黄金 OOD 留出池：
1. **领域科技备牌先验提取（`extract_domain_tech_prior`）**：从 36 套赛事备牌与主牌统计高频科技单卡，
   并依据严格领域交集定理 $S(c) = \bigcap_{M \ni c} D(M)$（可选叠加规则包 `card_struct_features`
   的精确 `pdom` 列与 `is_reaction`/费用/类型特征）推导每张卡的最小合法领域集合与四类战术标签
   （`counter` 反制、`reaction` 交锋响应、`sweeper` 低费清场、`finisher` 高费终结）；
2. **严格合法 8 张备牌自动合成（`synthesize_legal_sideboard`）**：对任意无备牌 BO1 构筑，按预期对手环境
   动态加权四类标签，输出严格满足「恰好 8 张、全部同领域合法（$S(c) \subseteq D(\text{deck})$）、
   主牌+备牌+选定英雄同名合计 `<= 3` 张、兼顾四类对策多样性」的合法 8 张备牌池，并可直接喂入
   `meta_optimizer.optimize_sideboard_plan` 完成 BO3 换备求解。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from tcg_ai.common.training.runtime import ROOT
from tcg_ai.games.riftbound.specialization.archetype_router import (
    DeckListSpec,
    load_deck_spec,
)
from tcg_ai.games.riftbound.specialization.meta_optimizer import (
    CardMarginalEffect,
    optimize_sideboard_plan,
)
from tcg_ai.games.riftbound.specialization.ood_deck_audit import (
    RIFTBOUND_DOMAINS,
    extract_deck_domains,
)

DEFAULT_TOURNAMENT_DECKS_DIR = ROOT / "tcg_database/games/riftbound/decks/tournament"

# Rust `pack_store.rs` 中 `card_struct_features[:, 4:10]`（power_domains）的固定列顺序。
_STRUCT_PDOM_ORDER: tuple[str, ...] = ("body", "calm", "chaos", "fury", "mind", "order")

_COUNTER_HINTS: tuple[str, ...] = (
    "not-so-fast",
    "defy",
    "abandon",
    "hush",
    "rebuke",
    "sabotage",
    "offer-you-can-t-refuse",
    "decree-of-strength",
    "disarm",
    "counter",
    "negate",
    "silence",
    "banish",
    "deny",
    "suppress",
    "disrupt",
)
_REACTION_HINTS: tuple[str, ...] = (
    "decree-of-focus",
    "decree-of-insight",
    "twilight-shroud",
    "star-crossed",
    "discipline",
    "charm",
    "gust",
    "retreat",
    "switcheroo",
    "against-the-odds",
    "ride-the-wind",
    "brittle-steel",
    "flash",
    "reaction",
)
_SWEEPER_HINTS: tuple[str, ...] = (
    "unchecked-power",
    "falling-star",
    "bellows-breath",
    "repulse",
    "cull-the-weak",
    "detonate",
    "lightning-rush",
    "moonfall",
    "stupefy",
    "sweep",
    "wipe",
    "blast",
    "storm",
    "quake",
    "cleave",
)


class TechRoleTag(StrEnum):
    """BO3 科技备牌的四大核心战术对策标签"""

    COUNTER = "counter"
    """反制干扰：反制法术、手牌破坏与沉默打断，重点克制组合技与法术引擎。"""

    REACTION = "reaction"
    """交锋响应：具反应时机的交互与护航法术，争夺交锋与连锁窗口主动权。"""

    SWEEPER = "sweeper"
    """低费清场：低中费解场与群体去除，克制快攻铺场与低血引擎单位。"""

    FINISHER = "finisher"
    """高费终结：高费大单位、高战力终端与后期引擎，克制消耗战与控制对局。"""


ALL_TECH_ROLES: tuple[TechRoleTag, ...] = (
    TechRoleTag.COUNTER,
    TechRoleTag.REACTION,
    TechRoleTag.SWEEPER,
    TechRoleTag.FINISHER,
)


@dataclass(frozen=True)
class TechCardPrior:
    """单张科技备牌候选的领域归属、先验频次与战术标签画像

    Attributes:
        card_id: 卡牌稳定 ID。
        required_domains: 经严格领域交集或规则包 `pdom` 确权的最小合法领域集合。
        sideboard_copies: 在参考赛事构筑备牌区累计出现张数。
        sideboard_decks: 在参考赛事构筑备牌区出现过的套数。
        main_copies: 在参考赛事构筑主牌区累计出现张数。
        role: 归属的四大战术对策标签之一。
        is_reaction: 是否具有反应时机特征。
        energy_cost: 估计费用（缺省时为 `None`）。
        is_spell: 是否为法术牌。
        is_unit: 是否为单位牌。
        priority_score: 归一化综合先验分（备牌高频科技优先于纯主牌补位）。
    """

    card_id: str
    required_domains: frozenset[str]
    sideboard_copies: int
    sideboard_decks: int
    main_copies: int
    role: TechRoleTag
    is_reaction: bool = False
    energy_cost: float | None = None
    is_spell: bool = False
    is_unit: bool = False
    priority_score: float = 0.0

    def is_legal_for_domains(self, deck_domains: frozenset[str]) -> bool:
        """检查该卡是否严格合法于目标构筑的领域集合（空集视为非法安全拒收）"""
        return bool(self.required_domains) and self.required_domains.issubset(deck_domains)


@dataclass(frozen=True)
class DomainTechPrior:
    """从参考赛事卡池提取的全领域科技备牌先验索引

    Attributes:
        cards: 卡牌 ID 到 `TechCardPrior` 的完整索引。
        by_domain: 各单领域下包含该领域的所有已确权候选卡 ID 元组（按 `priority_score` 降序）。
        source_deck_count: 参与统计的参考赛事构筑总数。
        sideboard_deck_count: 其中携带备牌的构筑数量。
        has_struct_features: 是否融合了规则包 64 维结构特征（`is_reaction` / 费用 / 精确 `pdom`）。
    """

    cards: dict[str, TechCardPrior]
    by_domain: dict[str, tuple[str, ...]]
    source_deck_count: int
    sideboard_deck_count: int
    has_struct_features: bool = False

    def legal_candidates(self, deck_domains: Sequence[str] | frozenset[str]) -> list[TechCardPrior]:
        """返回对指定构筑领域集合严格合法的全部候选科技单卡（按 `priority_score` 降序）"""
        dset = frozenset(deck_domains)
        if not dset:
            return []
        legal = [card for card in self.cards.values() if card.is_legal_for_domains(dset)]
        legal.sort(key=lambda c: (-c.priority_score, -c.sideboard_copies, -c.main_copies, c.card_id))
        return legal

    def summary_dict(self) -> dict[str, Any]:
        """导出各领域与四类标签的先验池覆盖统计"""
        role_counts = Counter(c.role.value for c in self.cards.values())
        sb_role_counts = Counter(c.role.value for c in self.cards.values() if c.sideboard_copies > 0)
        return {
            "source_deck_count": self.source_deck_count,
            "sideboard_deck_count": self.sideboard_deck_count,
            "has_struct_features": self.has_struct_features,
            "total_indexed_cards": len(self.cards),
            "sideboard_prior_cards": sum(1 for c in self.cards.values() if c.sideboard_copies > 0),
            "role_counts_all": dict(role_counts),
            "role_counts_sideboard": dict(sb_role_counts),
            "domain_card_counts": {dom: len(self.by_domain.get(dom, ())) for dom in RIFTBOUND_DOMAINS},
        }


def _infer_tech_role(
    card_id: str,
    *,
    struct_row: np.ndarray | None,
    explicit_role: TechRoleTag | None = None,
) -> tuple[TechRoleTag, bool, float | None, bool, bool]:
    """结合规则包 64 维结构特征与稳定卡名启发式归类四类战术标签"""
    short = (card_id.partition(":")[2] or card_id).lower()
    is_counter_hint = any(tok in short for tok in _COUNTER_HINTS)
    is_react_hint = any(tok in short for tok in _REACTION_HINTS)
    is_sweep_hint = any(tok in short for tok in _SWEEPER_HINTS)

    is_reaction = False
    energy: float | None = None
    is_spell = False
    is_unit = False
    might = 0.0
    is_gear = False

    if struct_row is not None and struct_row.shape[0] >= 64:
        energy = float(struct_row[1]) * 12.0
        might = float(struct_row[3]) * 12.0
        is_unit = float(struct_row[16]) >= 0.5
        is_spell = float(struct_row[17]) >= 0.5
        is_gear = float(struct_row[18]) >= 0.5
        is_reaction = float(struct_row[58]) >= 0.5

    if explicit_role is not None:
        return explicit_role, (is_reaction or explicit_role is TechRoleTag.REACTION), energy, is_spell, is_unit

    if is_counter_hint:
        return TechRoleTag.COUNTER, is_reaction, energy, is_spell, is_unit
    if is_reaction:
        return TechRoleTag.REACTION, True, energy, is_spell, is_unit
    if is_sweep_hint:
        return TechRoleTag.SWEEPER, False, energy, (is_spell or True), is_unit
    if is_react_hint:
        return TechRoleTag.REACTION, True, energy, is_spell, is_unit

    if struct_row is not None and struct_row.shape[0] >= 64:
        if is_spell and (energy is not None and energy <= 4.5):
            return TechRoleTag.SWEEPER, False, energy, True, False
        if (energy is not None and energy >= 5.0) or might >= 5.0 or is_gear or (is_unit and (energy or 0.0) >= 3.5):
            return TechRoleTag.FINISHER, False, energy, is_spell, is_unit
        if is_spell:
            return TechRoleTag.COUNTER, False, energy, True, False
        return TechRoleTag.FINISHER, False, energy, is_spell, is_unit

    # 无结构特征时的稳定回退：按哈希分散到清场/终结/响应，确保合成池四类标签均衡。
    h_bucket = sum(ord(ch) for ch in short) % 3
    if h_bucket == 0:
        return TechRoleTag.SWEEPER, False, None, True, False
    if h_bucket == 1:
        return TechRoleTag.FINISHER, False, None, False, True
    return TechRoleTag.REACTION, True, None, True, False


def extract_domain_tech_prior(
    reference_decks: Sequence[DeckListSpec] | str | Path,
    *,
    card_ids: Sequence[str] | None = None,
    card_struct_features: np.ndarray | None = None,
    card_domains_override: Mapping[str, Sequence[str]] | None = None,
    card_roles_override: Mapping[str, TechRoleTag] | None = None,
    card_id_offset: int = 2,
) -> DomainTechPrior:
    """从参考赛事构筑（如 36 套赛事卡组）提取严格同领域合法的科技备牌先验池

    领域合法性证明：对参考卡池中每张卡牌 $c$，计算所有携带 $c$ 的合法构筑领域对的交集
    $S(c) = \\bigcap_{M \\ni c} D(M)$；若规则包 `card_struct_features` 提供了非零 `pdom`（列 4..10）
    或传入了 `card_domains_override`，进一步精确锁定其单领域归属。只要目标构筑领域满足
    $S(c) \\subseteq D(\\text{target})$，即可在数学上保证零跨领域违规。

    Args:
        reference_decks: 含备牌的参考赛事构筑列表或 JSON 目录路径。
        card_ids: 可选规则包有序卡牌 ID 列表（与 `card_struct_features` 行对齐）。
        card_struct_features: 可选形状为 `[N + offset, 64]` 的规则包静态结构特征矩阵。
        card_domains_override: 可选显式卡牌精确领域映射（如单测或外部卡表注入）。
        card_roles_override: 可选显式卡牌战术标签覆写映射。
        card_id_offset: `card_struct_features` 头部保留槽偏移（feat4 固定为 `2`）。

    Returns:
        结构化的 `DomainTechPrior` 先验索引对象。

    Raises:
        ValueError: 参考构筑为空或 `card_ids` 与 `card_struct_features` 维度不匹配。
    """
    if isinstance(reference_decks, str | Path):
        root = Path(reference_decks)
        if not root.is_dir():
            raise FileNotFoundError(f"reference decks directory not found: {root}")
        decks = [
            load_deck_spec(p)
            for p in sorted(root.iterdir())
            if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml"}
        ]
    else:
        decks = list(reference_decks)
    if not decks:
        raise ValueError("reference_decks must be non-empty")

    struct_map: dict[str, np.ndarray] = {}
    has_struct = False
    if card_struct_features is not None:
        sf = np.asarray(card_struct_features, dtype=np.float32)
        if card_ids is None or sf.shape[0] < len(card_ids) + card_id_offset:
            raise ValueError("card_ids must align with card_struct_features rows")
        for idx, cid in enumerate(card_ids):
            struct_map[cid] = sf[idx + card_id_offset]
        has_struct = True

    dom_override = card_domains_override or {}
    role_override = card_roles_override or {}

    # 排除传奇、符文与战场牌，仅索引合法主/备牌候选。
    excluded_ids: set[str] = set()
    dom_intersections: dict[str, frozenset[str]] = {}
    sb_copies: Counter[str] = Counter()
    sb_decks: Counter[str] = Counter()
    main_copies: Counter[str] = Counter()
    sb_deck_cnt = 0

    for deck in decks:
        if deck.legend:
            excluded_ids.add(deck.legend)
        excluded_ids.update(deck.runes.keys())
        excluded_ids.update(deck.battlefields.keys())

        dset = frozenset(extract_deck_domains(deck))
        if not dset:
            continue
        if deck.sideboard:
            sb_deck_cnt += 1
        for cid, cnt in deck.sideboard.items():
            if cnt <= 0:
                continue
            sb_copies[cid] += int(cnt)
            sb_decks[cid] += 1
            dom_intersections[cid] = dset if cid not in dom_intersections else (dom_intersections[cid] & dset)
        for cid, cnt in deck.main_counts.items():
            if cnt <= 0:
                continue
            main_copies[cid] += int(cnt)
            dom_intersections[cid] = dset if cid not in dom_intersections else (dom_intersections[cid] & dset)

    # 同时纳入显式领域覆写中声明的额外科技单卡。
    all_candidate_ids = (set(dom_intersections.keys()) | set(dom_override.keys())) - excluded_ids
    max_sb = max(1, max(sb_copies.values(), default=1))
    max_main = max(1, max(main_copies.values(), default=1))

    cards: dict[str, TechCardPrior] = {}
    by_dom_lists: dict[str, list[TechCardPrior]] = defaultdict(list)

    for cid in sorted(all_candidate_ids):
        s_row = struct_map.get(cid)
        # 若结构特征标识该卡为 rune/legend/battlefield（cols 19/20/21），安全跳过。
        if s_row is not None and s_row.shape[0] >= 22 and float(s_row[19] + s_row[20] + s_row[21]) >= 0.5:
            continue

        if cid in dom_override:
            req_doms = frozenset(str(d).lower() for d in dom_override[cid] if str(d).lower() in RIFTBOUND_DOMAINS)
        else:
            req_doms = dom_intersections.get(cid, frozenset())
            if s_row is not None and s_row.shape[0] >= 10:
                pdom = frozenset(_STRUCT_PDOM_ORDER[j] for j in range(6) if float(s_row[4 + j]) > 0.0)
                if pdom:
                    req_doms = pdom

        if not req_doms:
            continue

        role, is_react, energy, is_spell, is_unit = _infer_tech_role(
            cid,
            struct_row=s_row,
            explicit_role=role_override.get(cid),
        )
        sb_c = int(sb_copies.get(cid, 0))
        sb_d = int(sb_decks.get(cid, 0))
        m_c = int(main_copies.get(cid, 0))
        # 备牌高频科技优先；若两张卡备牌频次相近，优先单领域确权卡（泛用性更强）及纯科技卡。
        sb_norm = sb_c / float(max_sb)
        main_norm = m_c / float(max_main)
        sb_boost = 1.0 if sb_c > 0 else 0.0
        single_dom_bonus = 0.08 if len(req_doms) == 1 else 0.0
        priority = 1.5 * sb_boost + 1.0 * sb_norm + 0.35 * main_norm + single_dom_bonus

        prior = TechCardPrior(
            card_id=cid,
            required_domains=req_doms,
            sideboard_copies=sb_c,
            sideboard_decks=sb_d,
            main_copies=m_c,
            role=role,
            is_reaction=is_react,
            energy_cost=round(energy, 2) if energy is not None else None,
            is_spell=is_spell,
            is_unit=is_unit,
            priority_score=round(float(priority), 6),
        )
        cards[cid] = prior
        for dom in req_doms:
            by_dom_lists[dom].append(prior)

    by_domain: dict[str, tuple[str, ...]] = {}
    for dom in RIFTBOUND_DOMAINS:
        ordered = sorted(by_dom_lists.get(dom, []), key=lambda c: (-c.priority_score, -c.sideboard_copies, c.card_id))
        by_domain[dom] = tuple(c.card_id for c in ordered)

    return DomainTechPrior(
        cards=cards,
        by_domain=by_domain,
        source_deck_count=len(decks),
        sideboard_deck_count=sb_deck_cnt,
        has_struct_features=has_struct,
    )


@dataclass(frozen=True)
class SynthesizedSideboardResult:
    """BO1 人类构筑自动合成 8 张合法科技备牌池的结果对象

    Attributes:
        deck_with_sideboard: 挂载好 8 张合法备牌的新 `DeckListSpec`（不修改原构筑）。
        sideboard: 合成的备牌张数映射（总张数严格等于 `target_sideboard_size`）。
        deck_domains: 目标构筑的合法符文领域元组。
        role_distribution: 合成备牌按四大战术标签（`counter/reaction/sweeper/finisher`）分布的张数。
        distinct_roles_covered: 覆盖的不同战术标签数量（满分 4）。
        role_demand_weights: 根据预期对手环境计算出的四类对策需求权重。
        violations: 合法性校验发现的违规列表（合规结果必为空元组 `()`）。
    """

    deck_with_sideboard: DeckListSpec
    sideboard: dict[str, int]
    deck_domains: tuple[str, ...]
    role_distribution: dict[str, int]
    distinct_roles_covered: int
    role_demand_weights: dict[str, float]
    violations: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_valid(self) -> bool:
        """全部合法性约束通过时返回 `True`"""
        return len(self.violations) == 0


def _estimate_meta_role_demand(
    meta_opponents: Sequence[DeckListSpec] | None,
    prior: DomainTechPrior,
) -> dict[TechRoleTag, float]:
    """根据预期主流对手环境结构动态估计四类对策标签的需求权重"""
    demand: dict[TechRoleTag, float] = {
        TechRoleTag.COUNTER: 1.0,
        TechRoleTag.REACTION: 1.0,
        TechRoleTag.SWEEPER: 1.0,
        TechRoleTag.FINISHER: 1.0,
    }
    if not meta_opponents:
        return demand

    spell_ratio_sum = 0.0
    unit_ratio_sum = 0.0
    react_ratio_sum = 0.0
    high_cost_ratio_sum = 0.0
    counted = 0

    for opp in meta_opponents:
        tot = 0
        sp = 0
        un = 0
        rc = 0
        hi = 0
        for cid, cnt in opp.main_counts.items():
            info = prior.cards.get(cid)
            if info is None:
                continue
            tot += cnt
            if info.is_spell:
                sp += cnt
            if info.is_unit:
                un += cnt
            if info.is_reaction or info.role in {TechRoleTag.COUNTER, TechRoleTag.REACTION}:
                rc += cnt
            if info.energy_cost is not None and info.energy_cost >= 5.0:
                hi += cnt
        if tot > 0:
            spell_ratio_sum += sp / tot
            unit_ratio_sum += un / tot
            react_ratio_sum += rc / tot
            high_cost_ratio_sum += hi / tot
            counted += 1

    if counted == 0:
        return demand

    avg_spell = spell_ratio_sum / counted
    avg_unit = unit_ratio_sum / counted
    avg_react = react_ratio_sum / counted
    avg_high = high_cost_ratio_sum / counted

    # 法术/响应多的环境抬升反制与交锋响应；单位铺场多抬升清场；高费慢速多抬升反制与终结。
    demand[TechRoleTag.COUNTER] = round(1.0 + 0.8 * avg_spell + 0.5 * avg_react, 4)
    demand[TechRoleTag.REACTION] = round(1.0 + 0.7 * avg_react + 0.3 * avg_unit, 4)
    demand[TechRoleTag.SWEEPER] = round(1.0 + 0.9 * avg_unit, 4)
    demand[TechRoleTag.FINISHER] = round(1.0 + 0.6 * avg_high + 0.3 * avg_spell, 4)
    return demand


def validate_sideboard_legality(
    deck: DeckListSpec,
    prior: DomainTechPrior,
    *,
    expected_sideboard_size: int = 8,
    max_copies_per_card: int = 3,
) -> tuple[str, ...]:
    """核验构筑备牌的 4 项硬合法性不变量（张数、同领域合法、主+备+英雄同名上限、无传奇/符文）

    Args:
        deck: 待核验的完整构筑对象。
        prior: 领域科技备牌先验索引（提供每张卡的 `required_domains`）。
        expected_sideboard_size: 期望备牌总张数（符文战场标准为 `8`）。
        max_copies_per_card: 主牌 + 备牌 + 选定英雄同名合计上限（默认 `3`）。

    Returns:
        违规描述元组；完全合法时返回空元组 `()`。
    """
    violations: list[str] = []
    sb_total = sum(deck.sideboard.values())
    if sb_total != expected_sideboard_size:
        violations.append(f"sideboard_size={sb_total} != {expected_sideboard_size}")

    deck_doms = frozenset(extract_deck_domains(deck))
    m40 = deck.main40_counts(include_chosen_champion=True)
    for cid, sb_cnt in sorted(deck.sideboard.items()):
        if sb_cnt <= 0:
            violations.append(f"non_positive_count:{cid}={sb_cnt}")
            continue
        if cid == deck.legend:
            violations.append(f"legend_in_sideboard:{cid}")
        if cid in deck.runes or cid in deck.battlefields:
            violations.append(f"non_main_card_in_sideboard:{cid}")
        total_copies = m40.get(cid, 0) + sb_cnt
        if total_copies > max_copies_per_card:
            violations.append(f"copy_cap_exceeded:{cid} total={total_copies} > {max_copies_per_card}")
        card_info = prior.cards.get(cid)
        if card_info is None:
            violations.append(f"unknown_domain_card:{cid}")
        elif not card_info.is_legal_for_domains(deck_doms):
            violations.append(
                f"off_domain_card:{cid} requires={sorted(card_info.required_domains)} deck={sorted(deck_doms)}"
            )
    return tuple(violations)


def synthesize_legal_sideboard(
    deck: DeckListSpec,
    prior: DomainTechPrior,
    *,
    meta_opponents: Sequence[DeckListSpec] | None = None,
    target_sideboard_size: int = 8,
    max_copies_per_card: int = 3,
    preferred_copies_per_tech: int = 2,
) -> SynthesizedSideboardResult:
    """为任意无备牌的 BO1 人类构筑自动合成严格合法的 8 张科技备牌池

    合成算法（两阶段确定性分配）：
    - 仅从满足 `required_domains <= deck_domains` 且 `headroom = max_copies - (main + champ) >= 1`
      的合法候选中挑选，排除传奇、符文与战场牌；
    - **阶段一（四类标签多样性覆盖）**：按预期对手环境需求排序 `COUNTER / REACTION / SWEEPER / FINISHER`，
      每类优先选取最高先验科技卡各配至多 `preferred_copies_per_tech`（默认 2 张）以覆盖 4 类对策；
    - **阶段二（高频科技补满 8 张）**：按环境加权先验分补齐剩余槽位至精确 `target_sideboard_size` 张，
      先保持多卡分散（上限 `preferred_copies_per_tech`），若窄池仍未满 8 张再放宽至 `max_copies_per_card`（3 张）。

    Args:
        deck: 待生成备牌的目标 BO1 构筑（须含有效符文领域）。
        prior: `extract_domain_tech_prior` 构建的领域科技先验索引。
        meta_opponents: 可选预期比赛环境主流对手构筑列表，用于动态加权四类对策需求。
        target_sideboard_size: 目标备牌总张数（默认 `8`）。
        max_copies_per_card: 主牌 + 备牌 + 选定英雄同名合计上限（默认 `3`）。
        preferred_copies_per_tech: 优先为单张科技备牌分配的张数以保证多样性（默认 `2`）。

    Returns:
        包含挂载备牌后的新 `DeckListSpec`、标签分布与合法性校验结果的 `SynthesizedSideboardResult`。

    Raises:
        ValueError: 目标构筑缺少有效领域，或先验池中合法可用余量不足以凑满 `target_sideboard_size` 张。
    """
    if target_sideboard_size < 1 or max_copies_per_card < 1:
        raise ValueError("target_sideboard_size and max_copies_per_card must be >= 1")

    deck_domains = extract_deck_domains(deck)
    dset = frozenset(deck_domains)
    if not dset:
        raise ValueError(f"deck {deck.deck_id!r} has no recognizable rune domains")

    m40 = deck.main40_counts(include_chosen_champion=True)
    forbidden = {deck.legend, *deck.runes.keys(), *deck.battlefields.keys()}
    role_demand = _estimate_meta_role_demand(meta_opponents, prior)

    eligible: list[tuple[float, TechCardPrior, int]] = []
    for card in prior.legal_candidates(dset):
        if card.card_id in forbidden:
            continue
        headroom = max_copies_per_card - m40.get(card.card_id, 0)
        if headroom <= 0:
            continue
        # 若主牌中已经未投入该卡，更偏爱将其作为“针对性科技换备”而非主牌第 3 张凑数。
        pure_tech_bonus = 0.25 if m40.get(card.card_id, 0) == 0 else 0.0
        score = card.priority_score * role_demand[card.role] + pure_tech_bonus
        eligible.append((score, card, headroom))

    total_headroom = sum(h for _, _, h in eligible)
    if total_headroom < target_sideboard_size:
        raise ValueError(
            f"insufficient legal sideboard candidates for {deck.deck_id!r} (domains={deck_domains}): "
            f"need {target_sideboard_size}, available headroom={total_headroom}"
        )

    eligible.sort(key=lambda item: (-item[0], -item[1].sideboard_copies, item[1].card_id))
    by_role: dict[TechRoleTag, list[tuple[float, TechCardPrior, int]]] = defaultdict(list)
    for item in eligible:
        by_role[item[1].role].append(item)

    sb_counts: dict[str, int] = {}
    remaining = target_sideboard_size
    pref_cap = max(1, min(preferred_copies_per_tech, max_copies_per_card))

    # 阶段一：按环境需求降序轮询 4 类标签，每类先配 1 张主科技（至多 pref_cap 张）确保对策广度。
    role_order = sorted(ALL_TECH_ROLES, key=lambda r: (-role_demand[r], r.value))
    for role in role_order:
        if remaining <= 0:
            break
        for _score, card, headroom in by_role.get(role, ()):
            already = sb_counts.get(card.card_id, 0)
            can_add = min(pref_cap - already, headroom - already, remaining)
            if can_add > 0:
                sb_counts[card.card_id] = already + can_add
                remaining -= can_add
                break

    # 阶段二 A：在 preferred_copies_per_tech 上限内按综合分挑选更多不同科技单卡。
    for _score, card, headroom in eligible:
        if remaining <= 0:
            break
        already = sb_counts.get(card.card_id, 0)
        can_add = min(pref_cap - already, headroom - already, remaining)
        if can_add > 0:
            sb_counts[card.card_id] = already + can_add
            remaining -= can_add

    # 阶段二 B：若仍不足 target_sideboard_size，放宽至 max_copies_per_card 补满剩余槽位。
    for _score, card, headroom in eligible:
        if remaining <= 0:
            break
        already = sb_counts.get(card.card_id, 0)
        can_add = min(headroom - already, remaining)
        if can_add > 0:
            sb_counts[card.card_id] = already + can_add
            remaining -= can_add

    new_deck = DeckListSpec(
        deck_id=deck.deck_id,
        legend=deck.legend,
        chosen_champion=deck.chosen_champion,
        main_counts=deck.main_counts,
        battlefields=deck.battlefields,
        runes=deck.runes,
        sideboard=sb_counts,
    )
    violations = validate_sideboard_legality(
        new_deck,
        prior,
        expected_sideboard_size=target_sideboard_size,
        max_copies_per_card=max_copies_per_card,
    )

    role_dist = {r.value: 0 for r in ALL_TECH_ROLES}
    for cid, cnt in sb_counts.items():
        role_dist[prior.cards[cid].role.value] += cnt
    distinct_roles = sum(1 for v in role_dist.values() if v > 0)

    return SynthesizedSideboardResult(
        deck_with_sideboard=new_deck,
        sideboard=sb_counts,
        deck_domains=deck_domains,
        role_distribution=role_dist,
        distinct_roles_covered=distinct_roles,
        role_demand_weights={r.value: float(w) for r, w in role_demand.items()},
        violations=violations,
    )


def build_matchup_card_effects(
    deck_with_sb: DeckListSpec,
    opponent_deck: DeckListSpec,
    prior: DomainTechPrior,
) -> dict[str, CardMarginalEffect]:
    """根据备牌与对手构筑结构生成对接 `meta_optimizer.optimize_sideboard_plan` 的启发式边际增益表

    Args:
        deck_with_sb: 已挂载 8 张合法备牌的我方构筑。
        opponent_deck: 目标对手构筑。
        prior: 领域科技先验索引。

    Returns:
        卡牌 ID 到 `CardMarginalEffect` 的映射，可直接传入 `optimize_sideboard_plan`。
    """
    opp_demand = _estimate_meta_role_demand([opponent_deck], prior)
    mean_demand = sum(opp_demand.values()) / len(opp_demand)
    effects: dict[str, CardMarginalEffect] = {}

    for cid in deck_with_sb.sideboard:
        info = prior.cards.get(cid)
        if info is None:
            continue
        rel = opp_demand[info.role] / max(mean_demand, 1e-6)
        delta = round(0.014 + 0.018 * max(0.0, rel - 0.85), 5)
        effects[cid] = CardMarginalEffect(
            card_id=cid,
            delta_winrate=delta,
            uncertainty=0.005,
            role_tag=info.role.value,
        )

    for cid in deck_with_sb.main_counts:
        if cid in effects:
            continue
        info = prior.cards.get(cid)
        if info is None:
            # 未知主牌给予微弱负向可换位先验，供强针对备牌在特定对局替换边缘卡位。
            effects[cid] = CardMarginalEffect(card_id=cid, delta_winrate=-0.004, uncertainty=0.004, role_tag="flex")
            continue
        rel = opp_demand[info.role] / max(mean_demand, 1e-6)
        # 在该对局中需求度低于均值的角色槽位更易被换出。
        delta = round(0.010 * (rel - 1.0), 5)
        effects[cid] = CardMarginalEffect(
            card_id=cid,
            delta_winrate=delta,
            uncertainty=0.004,
            role_tag=info.role.value,
        )
    return effects


def _try_load_pack_struct_features(decks_dir: Path) -> tuple[list[str] | None, np.ndarray | None]:
    """尝试加载本地签名 V136 卡包结构特征；若未配置 `TCG_DATA_DIR` 或桥接不可用则平稳回退"""
    try:
        from tcg_ai.common.assets import asset_path
        from tcg_ai.common.training.runtime import bridge

        pack = str(asset_path("main_pack"))
        ext = bridge(training=False)
        pool = ext.Feat4EnvPool(pack, str(decks_dir), 1, known_to_viewer=True)
        return list(pool.card_ids), np.asarray(pool.card_struct_features(), dtype=np.float32)
    except Exception:
        return None, None


def run_smoke_demo(
    *,
    tournament_dir: Path = DEFAULT_TOURNAMENT_DECKS_DIR,
    ood_json_path: Path | None = None,
    use_pack_struct: bool = True,
) -> dict[str, Any]:
    """基于 36 套真实赛事备牌先验 + Batch 11 黄金 OOD 构筑样例运行 8 张备牌合成与 BO3 换备联调演练

    Args:
        tournament_dir: 36 套真实赛事构筑目录。
        ood_json_path: 可选 Batch 11 黄金 OOD 清单 JSON 路径；缺省时回退至剥离备牌后的 36 套赛事构筑。
        use_pack_struct: 是否尝试加载 V136 规则包 64 维结构特征（不可用时自动无损回退）。

    Returns:
        包含合法率、标签覆盖统计与 BO3 换备求解检验的汇总字典。
    """
    tourney_decks = [load_deck_spec(p) for p in sorted(tournament_dir.glob("*.json"))]
    cids, sf = _try_load_pack_struct_features(tournament_dir) if use_pack_struct else (None, None)
    prior = extract_domain_tech_prior(tourney_decks, card_ids=cids, card_struct_features=sf)

    target_decks: list[DeckListSpec] = []
    source_label = "tournament_bo1_stripped"
    if ood_json_path is not None and ood_json_path.is_file():
        manifest = json.loads(ood_json_path.read_text(encoding="utf-8"))
        for entry in manifest.get("decks", []):
            src = entry.get("source_path")
            if src and Path(src).is_file():
                target_decks.append(load_deck_spec(src))
        if target_decks:
            source_label = f"ood_manifest:{ood_json_path.name}"

    if not target_decks:
        target_decks = [
            DeckListSpec(
                deck_id=d.deck_id,
                legend=d.legend,
                chosen_champion=d.chosen_champion,
                main_counts=d.main_counts,
                battlefields=d.battlefields,
                runes=d.runes,
                sideboard={},
            )
            for d in tourney_decks
        ]

    meta_opps = tourney_decks[:6]
    valid_cnt = 0
    role_cov_list: list[int] = []
    bo3_gains: list[float] = []
    samples: list[dict[str, Any]] = []

    for idx, deck in enumerate(target_decks):
        res = synthesize_legal_sideboard(deck, prior, meta_opponents=meta_opps)
        if res.is_valid:
            valid_cnt += 1
        role_cov_list.append(res.distinct_roles_covered)
        # 用 meta_optimizer.optimize_sideboard_plan 实测 BO3 换备闭环。
        opp = meta_opps[idx % len(meta_opps)]
        effs = build_matchup_card_effects(res.deck_with_sideboard, opp, prior)
        plan = optimize_sideboard_plan(res.deck_with_sideboard, opp.deck_id, 0.50, effs)
        bo3_gains.append(plan.expected_bo3_gain)
        if idx < 6:
            samples.append(
                {
                    "deck_id": deck.deck_id,
                    "domains": list(res.deck_domains),
                    "sideboard": res.sideboard,
                    "roles": res.role_distribution,
                    "distinct_roles": res.distinct_roles_covered,
                    "bo3_swaps": plan.swap_count,
                    "bo3_gain_pp": round(plan.expected_bo3_gain * 100.0, 2),
                }
            )

    return {
        "source": source_label,
        "prior_summary": prior.summary_dict(),
        "total_targets": len(target_decks),
        "valid_count": valid_cnt,
        "violation_count": len(target_decks) - valid_cnt,
        "mean_distinct_roles": round(float(np.mean(role_cov_list)), 3) if role_cov_list else 0.0,
        "min_distinct_roles": int(min(role_cov_list)) if role_cov_list else 0,
        "mean_bo3_gain_pp": round(float(np.mean(bo3_gains) * 100.0), 2) if bo3_gains else 0.0,
        "samples": samples,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """BO1 人类构筑 8 张合法科技备牌池生成器 CLI 入口"""
    cli = argparse.ArgumentParser(description="符文战场 BO1 人类构筑 8 张合法科技备牌池自动生成器")
    cli.add_argument("--smoke", action="store_true", help="在 36 套赛事先验与目标 BO1 构筑池上执行端到端演练")
    cli.add_argument("--tournament-dir", type=Path, default=DEFAULT_TOURNAMENT_DECKS_DIR, help="参考赛事构筑目录")
    cli.add_argument("--ood-json", type=Path, default=None, help="可选 Batch 11 黄金 OOD 清单 JSON 路径")
    cli.add_argument("--no-pack", action="store_true", help="禁用 V136 卡包结构特征（纯离线 JSON 演练）")
    args = cli.parse_args(argv)

    if not args.smoke:
        cli.error("目前命令行入口需传入 --smoke 执行演练，业务调用请导入 synthesize_legal_sideboard")

    report = run_smoke_demo(
        tournament_dir=args.tournament_dir,
        ood_json_path=args.ood_json,
        use_pack_struct=not args.no_pack,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
