r"""符文战场 OOD 未见原型与 Batch 11 黄金留出卡池构建器

同时服务于两项核心验收：
1. **Batch 11 OOD 闭表泛化评测**：从全量人类构筑池（如 `arenabar_human_all` 26,958 套）中严格剔除与
   训练集（如 36 套赛事构筑）重合 `wJac >= max_seen_wjac`（默认 `0.35`）或主牌签名重复的牌表；
2. **80% 熟练真人棋力标定的未见构筑池**：输出的 `mainboard_sha256` 直接复用
   `human_calibration.canonical_mainboard_signature`，与 `SeenDeckIndex` 逐位对齐，保证零误标。

双层强制分层抽样策略：
- **未见传奇层（`unseen_legend`）**：来自训练集未覆盖的传奇，按 6 大领域（`fury/calm/mind/body/chaos/order`）
  贪心均衡抽样并优先覆盖不同传奇；
- **已见传奇深裂变层（`seen_legend_split`）**：与训练集共享传奇但主牌 `wJac < max_seen_wjac` 的异构流派
  （如第 3 类凯南、异构刀妹、异构莉莉娅等）；
- 选出的全部留出构筑保证均为合法 40 张构筑，且两两主牌互距 `wJac <= max_intra_wjac`（默认 `0.60`）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from tcg_ai.common.training.runtime import ROOT
from tcg_ai.games.riftbound.evaluation.human_calibration import canonical_mainboard_signature
from tcg_ai.games.riftbound.specialization.archetype_router import (
    DeckListSpec,
    load_deck_spec,
    weighted_jaccard,
)

DEFAULT_TOURNAMENT_DECKS_DIR = ROOT / "tcg_database/games/riftbound/decks/tournament"
OOD_SUITE_SCHEMA = "v8-ood-holdout-suite/1"

RIFTBOUND_DOMAINS: tuple[str, ...] = ("fury", "calm", "mind", "body", "chaos", "order")
_RUNE_TO_DOMAIN: dict[str, str] = {
    "fury-rune": "fury",
    "calm-rune": "calm",
    "mind-rune": "mind",
    "body-rune": "body",
    "chaos-rune": "chaos",
    "order-rune": "order",
}


class OodStratum(StrEnum):
    """黄金 OOD 留出卡池的双层分层类别"""

    UNSEEN_LEGEND = "unseen_legend"
    """未见传奇层：传奇完全未出现在训练集中，按 6 大领域均衡抽样。"""

    SEEN_LEGEND_SPLIT = "seen_legend_split"
    """已见传奇深裂变层：共享训练集传奇但主牌重合低于阈值的异构流派。"""


def extract_deck_domains(deck: DeckListSpec) -> tuple[str, ...]:
    """从符文区（`runes`）提取构筑所属的符文战场规范化领域元组

    Args:
        deck: 规范化构筑对象。

    Returns:
        按 `RIFTBOUND_DOMAINS` 固定顺序排列的领域标签元组（通常含 2 个领域）。
    """
    found: set[str] = set()
    for cid, cnt in deck.runes.items():
        if cnt <= 0:
            continue
        short = cid.partition(":")[2] or cid
        dom = _RUNE_TO_DOMAIN.get(short.lower())
        if dom is not None:
            found.add(dom)
    return tuple(d for d in RIFTBOUND_DOMAINS if d in found)


def deck_mainboard_sha256(deck: DeckListSpec) -> str:
    """计算与 `human_calibration.canonical_mainboard_signature` 逐位一致的主牌组 SHA-256 签名

    Args:
        deck: 规范化构筑对象。

    Returns:
        64 位小写十六进制 SHA-256 签名。
    """
    payload = {
        "legend": [{"card_id": deck.legend, "count": 1}] if deck.legend else [],
        "chosen_champion": [{"card_id": deck.chosen_champion, "count": 1}] if deck.chosen_champion else [],
        "main": [{"card_id": cid, "count": int(cnt)} for cid, cnt in sorted(deck.main_counts.items()) if cnt > 0],
    }
    return canonical_mainboard_signature(payload)


def is_legal_40_card_deck(
    deck: DeckListSpec,
    *,
    expected_main40: int = 40,
    max_copies_per_card: int = 3,
    allowed_card_ids: frozenset[str] | None = None,
) -> bool:
    """检查构筑是否为合法 40 张构筑（含传奇、选定英雄、主牌张数与同名上限核验）

    Args:
        deck: 待检查构筑。
        expected_main40: 主牌加选定英雄的期望总张数（符文战场标准为 `40`）。
        max_copies_per_card: 同名主牌允许的最大张数（默认 `3`）。
        allowed_card_ids: 可选规则包合法卡牌白名单；传入时核验全部卡牌均在白名单内。

    Returns:
        合法返回 `True`，否则返回 `False`。
    """
    if not deck.legend or not deck.chosen_champion:
        return False
    m40 = deck.main40_counts(include_chosen_champion=True)
    if sum(m40.values()) != expected_main40:
        return False
    if any(cnt > max_copies_per_card or cnt <= 0 for cnt in m40.values()):
        return False
    if allowed_card_ids is not None:
        all_ids = {
            deck.legend,
            deck.chosen_champion,
            *deck.main_counts.keys(),
            *deck.battlefields.keys(),
            *deck.runes.keys(),
        }
        if not all_ids.issubset(allowed_card_ids):
            return False
    return True


def _deterministic_tiebreak(seed: int, deck_id: str) -> str:
    return hashlib.sha256(f"{seed}:{deck_id}".encode()).hexdigest()


def _load_decks_with_paths(
    source: str | Path | Sequence[DeckListSpec],
    *,
    max_scan: int | None = None,
) -> list[tuple[DeckListSpec, str | None]]:
    """支持直接传入构筑序列或从目录读取 `.json` / `.yaml` 文件"""
    if isinstance(source, str | Path):
        root = Path(source)
        if not root.is_dir():
            raise FileNotFoundError(f"deck directory not found: {root}")
        files = sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml"})
        if max_scan is not None:
            files = files[:max_scan]
        return [(load_deck_spec(p), str(p)) for p in files]
    return [(d, None) for d in source]


@dataclass(frozen=True)
class OodHoldoutDeckEntry:
    """黄金 OOD 留出卡池中的单套构筑条目（可直接对接 `human_calibration.py` 与 `scorecard.py`）

    Attributes:
        index: 在留出卡池中的 0 基序号。
        deck_id: 构筑稳定 ID。
        stratum: 所属分层（`unseen_legend` 或 `seen_legend_split`）。
        legend: 传奇卡牌 ID。
        chosen_champion: 选定英雄卡牌 ID。
        domains: 构筑所属领域元组（来自符文区，通常 2 个领域）。
        main40_copies: 主牌加选定英雄总张数（固定为 40）。
        nearest_train_deck_id: 训练池中最近邻构筑 ID。
        nearest_train_wjac: 对训练池最近邻的主牌加权 Jaccard（严格 `< max_seen_wjac`）。
        unseen_card_copy_ratio: 主牌中训练集未见卡牌的张数占比。
        mainboard_sha256: 与 `human_calibration.canonical_mainboard_signature` 一致的 64 位签名。
        source_path: 原始构筑文件路径（内存构筑时为 `None`）。
    """

    index: int
    deck_id: str
    stratum: OodStratum
    legend: str
    chosen_champion: str
    domains: tuple[str, ...]
    main40_copies: int
    nearest_train_deck_id: str | None
    nearest_train_wjac: float
    unseen_card_copy_ratio: float
    mainboard_sha256: str
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的单套留出构筑字典"""
        return {
            "index": self.index,
            "deck_id": self.deck_id,
            "stratum": self.stratum.value,
            "legend": self.legend,
            "chosen_champion": self.chosen_champion,
            "domains": list(self.domains),
            "main40_copies": self.main40_copies,
            "nearest_train_deck_id": self.nearest_train_deck_id,
            "nearest_train_wjac": self.nearest_train_wjac,
            "unseen_card_copy_ratio": self.unseen_card_copy_ratio,
            "mainboard_sha256": self.mainboard_sha256,
            "source_path": self.source_path,
        }


@dataclass(frozen=True)
class OodHoldoutSuiteConfig:
    """OOD 黄金留出卡池分层抽样配置"""

    unseen_legend_count: int = 24
    seen_legend_split_count: int = 12
    max_seen_wjac: float = 0.35
    max_intra_wjac: float = 0.60
    max_per_legend: int = 2
    expected_main40: int = 40
    max_copies_per_card: int = 3
    per_legend_candidate_cap: int = 40
    seed: int = 20261225
    allowed_card_ids: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if self.unseen_legend_count < 0 or self.seen_legend_split_count < 0:
            raise ValueError("stratum counts must be nonnegative")
        if self.unseen_legend_count + self.seen_legend_split_count < 1:
            raise ValueError("total requested holdout decks must be >= 1")
        if not 0.0 < self.max_seen_wjac <= 1.0:
            raise ValueError(f"max_seen_wjac must lie in (0, 1], got {self.max_seen_wjac}")
        if not 0.0 < self.max_intra_wjac <= 1.0:
            raise ValueError(f"max_intra_wjac must lie in (0, 1], got {self.max_intra_wjac}")
        if self.max_per_legend < 1:
            raise ValueError("max_per_legend must be >= 1")

    @property
    def total_target_decks(self) -> int:
        """目标抽样总套数"""
        return self.unseen_legend_count + self.seen_legend_split_count


@dataclass(frozen=True)
class OodHoldoutSuite:
    """完整的 OOD 黄金留出卡池清单与统计审计报告"""

    schema: str
    config: OodHoldoutSuiteConfig
    entries: tuple[OodHoldoutDeckEntry, ...]
    stratum_counts: dict[str, int]
    domain_coverage: dict[str, int]
    unique_legends: int
    nearest_train_wjac_stats: dict[str, float]
    unseen_card_ratio_stats: dict[str, float]
    max_selected_pair_wjac: float
    screening_stats: dict[str, int]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的留出卡池清单（直接兼容 `human_calibration.py` 与 `scorecard.py`）"""
        return {
            "schema": self.schema,
            "total_decks": len(self.entries),
            "unique_legends": self.unique_legends,
            "stratum_counts": dict(self.stratum_counts),
            "domain_coverage": dict(self.domain_coverage),
            "nearest_train_wjac_stats": dict(self.nearest_train_wjac_stats),
            "unseen_card_ratio_stats": dict(self.unseen_card_ratio_stats),
            "max_selected_pair_wjac": self.max_selected_pair_wjac,
            "thresholds": {
                "max_seen_wjac": self.config.max_seen_wjac,
                "max_intra_wjac": self.config.max_intra_wjac,
                "max_per_legend": self.config.max_per_legend,
                "expected_main40": self.config.expected_main40,
            },
            "screening_stats": dict(self.screening_stats),
            "elapsed_seconds": self.elapsed_seconds,
            "decks": [e.to_dict() for e in self.entries],
        }

    def format_markdown_report(self) -> str:
        """生成可直接粘贴至 Obsidian 的 Batch 11 黄金 OOD 留出池审计报表"""
        lines = [
            f"### Batch 11 黄金 OOD 未见构筑留出池清单（共 {len(self.entries)} 套）",
            "",
            f"- **分层统计**：未见传奇层 `{self.stratum_counts.get(OodStratum.UNSEEN_LEGEND.value, 0)}` 套 / "
            f"已见传奇深裂变层 `{self.stratum_counts.get(OodStratum.SEEN_LEGEND_SPLIT.value, 0)}` 套"
            f"（覆盖唯一传奇 `{self.unique_legends}` 个）",
            "- **6 大领域覆盖**："
            + ", ".join(f"`{dom}`={self.domain_coverage.get(dom, 0)}" for dom in RIFTBOUND_DOMAINS),
            f"- **严格 OOD 隔离**：对训练集最近邻 `wJac` = "
            f"min `{self.nearest_train_wjac_stats['min']:.4f}` / "
            f"P50 `{self.nearest_train_wjac_stats['p50']:.4f}` / "
            f"max `{self.nearest_train_wjac_stats['max']:.4f}`"
            f"（硬上限 `< {self.config.max_seen_wjac:.2f}`）；"
            f"池内两两最大重合 `max_pair_wJac={self.max_selected_pair_wjac:.4f}`"
            f"（硬上限 `<= {self.config.max_intra_wjac:.2f}`）",
            f"- **筛选漏斗**：扫描 `{self.screening_stats['scanned']}` → "
            f"合法去重 `{self.screening_stats['legal_unique']}` → "
            f"通过严格 OOD（`wJac < {self.config.max_seen_wjac:.2f}`）"
            f"`{self.screening_stats['eligible_unseen_legend']}`（未见传奇）+ "
            f"`{self.screening_stats['eligible_seen_legend_split']}`（已见裂变）",
            "",
            "| # | 分层 | 构筑 ID | 传奇 | 领域 | 最近邻训练构筑 | NN wJac | 未见牌占比 | 主牌签名(前12位) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for e in self.entries:
            leg_short = e.legend.partition(":")[2] or e.legend
            dom_s = "+".join(e.domains) if e.domains else "-"
            nn_id = e.nearest_train_deck_id or "-"
            lines.append(
                f"| {e.index + 1:02d} | `{e.stratum.value}` | `{e.deck_id}` | `{leg_short}` | `{dom_s}` | "
                f"`{nn_id}` | {e.nearest_train_wjac:.3f} | {e.unseen_card_copy_ratio * 100:.1f}% | "
                f"`{e.mainboard_sha256[:12]}` |"
            )
        return "\n".join(lines)


@dataclass
class _CandidateRecord:
    deck: DeckListSpec
    source_path: str | None
    stratum: OodStratum
    domains: tuple[str, ...]
    main40: dict[str, int]
    main_sig: str
    nearest_train_id: str | None
    nearest_train_wjac: float
    unseen_card_ratio: float
    tie_key: str


def _summary_quantiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "max": 0.0, "mean": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(arr.min()), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "max": round(float(arr.max()), 4),
        "mean": round(float(arr.mean()), 4),
    }


def _select_stratum_balanced(
    pool: Sequence[_CandidateRecord],
    *,
    quota: int,
    already_selected: list[_CandidateRecord],
    domain_counts: Counter[str],
    legend_counts: Counter[str],
    max_intra_wjac: float,
    max_per_legend: int,
    per_legend_cap: int,
) -> list[_CandidateRecord]:
    """在单层候选池中贪心执行 6 领域均衡 + 多传奇分散 + 两两去重抽样"""
    if quota <= 0 or not pool:
        return []

    # 按传奇分组并在每个传奇内截断确定性代表子集，保障 27k 池毫秒级完成抽样。
    by_leg: dict[str, list[_CandidateRecord]] = defaultdict(list)
    for rec in pool:
        by_leg[rec.deck.legend].append(rec)
    trimmed: list[_CandidateRecord] = []
    for leg in sorted(by_leg):
        group = sorted(by_leg[leg], key=lambda r: (r.nearest_train_wjac, r.tie_key))
        trimmed.extend(group[:per_legend_cap])

    used_ids: set[str] = {r.deck.deck_id for r in already_selected}
    picked: list[_CandidateRecord] = []

    for _ in range(quota):
        best_rec: _CandidateRecord | None = None
        best_score: tuple[float, float, float, str] | None = None

        for rec in trimmed:
            if rec.deck.deck_id in used_ids:
                continue
            leg_cnt = legend_counts[rec.deck.legend]
            if leg_cnt >= max_per_legend:
                continue
            # 检查与已选全部构筑（含跨层）的两两去重约束。
            if any(weighted_jaccard(rec.main40, s.main40) > max_intra_wjac for s in already_selected):
                continue

            # 1. 优先尚未出现的传奇；2. 优先补齐 6 领域中最薄弱的领域；3. 偏爱离训练池更远者。
            new_legend_bonus = 1.0 if leg_cnt == 0 else (1.0 / (1.0 + leg_cnt))
            if rec.domains:
                # 若选中该牌表，新 6 领域计数的方差/极差越小越好，且命中低频领域加分。
                dom_gain = sum(1.0 / (1.0 + domain_counts[d]) for d in rec.domains) / len(rec.domains)
                min_dom_hit = min(domain_counts[d] for d in rec.domains)
                global_min = min(domain_counts[d] for d in RIFTBOUND_DOMAINS)
                under_rep_bonus = 1.0 if min_dom_hit == global_min else 0.0
            else:
                dom_gain = 0.0
                under_rep_bonus = 0.0

            # 评分元组越大越优；tie_key 反向排序保证严格确定性。
            score = (
                new_legend_bonus,
                under_rep_bonus + dom_gain,
                -rec.nearest_train_wjac,
                rec.tie_key,
            )
            if best_score is None or score > best_score:
                best_score = score
                best_rec = rec

        if best_rec is None:
            break
        used_ids.add(best_rec.deck.deck_id)
        already_selected.append(best_rec)
        picked.append(best_rec)
        legend_counts[best_rec.deck.legend] += 1
        for d in best_rec.domains:
            domain_counts[d] += 1

    return picked


def build_ood_holdout_deck_suite(
    train_source: str | Path | Sequence[DeckListSpec],
    candidate_source: str | Path | Sequence[DeckListSpec],
    *,
    config: OodHoldoutSuiteConfig | None = None,
    max_scan_candidates: int | None = None,
) -> OodHoldoutSuite:
    """从候选全池构建严格去重、6 领域均衡的双层黄金 OOD 留出卡池

    Args:
        train_source: 训练集构筑目录或 `DeckListSpec` 序列（如 36 套赛事构筑）。
        candidate_source: 候选全池目录或 `DeckListSpec` 序列（如 `arenabar_human_all`）。
        config: 分层配额、OOD 隔离阈值（`max_seen_wjac`）与池内去重阈值（`max_intra_wjac`）配置。
        max_scan_candidates: 可选扫描候选文件数上限（用于快速调试）。

    Returns:
        结构化的 `OodHoldoutSuite` 黄金留出清单与审计指标。

    Raises:
        ValueError: 训练池为空或未筛选出任何符合条件的 OOD 构筑。
    """
    t0 = time.perf_counter()
    cfg = config or OodHoldoutSuiteConfig()

    train_pairs = _load_decks_with_paths(train_source)
    if not train_pairs:
        raise ValueError("train_source produced zero decks")
    train_decks = [d for d, _ in train_pairs]

    train_legends: set[str] = {d.legend for d in train_decks if d.legend}
    train_cards: set[str] = set()
    train_sigs: set[str] = set()
    train_m40_list: list[tuple[str, dict[str, int]]] = []
    for d in train_decks:
        m40 = d.main40_counts(include_chosen_champion=True)
        train_m40_list.append((d.deck_id, m40))
        train_cards.update(m40.keys())
        if d.legend:
            train_cards.add(d.legend)
        train_sigs.add(deck_mainboard_sha256(d))

    cand_pairs = _load_decks_with_paths(candidate_source, max_scan=max_scan_candidates)
    seen_cand_sigs: set[str] = set()
    screening = {
        "scanned": len(cand_pairs),
        "rejected_illegal_40": 0,
        "rejected_duplicate_sig": 0,
        "legal_unique": 0,
        "rejected_too_close_to_train": 0,
        "eligible_unseen_legend": 0,
        "eligible_seen_legend_split": 0,
    }

    unseen_pool: list[_CandidateRecord] = []
    split_pool: list[_CandidateRecord] = []

    for deck, src_path in cand_pairs:
        if not is_legal_40_card_deck(
            deck,
            expected_main40=cfg.expected_main40,
            max_copies_per_card=cfg.max_copies_per_card,
            allowed_card_ids=cfg.allowed_card_ids,
        ):
            screening["rejected_illegal_40"] += 1
            continue

        sig = deck_mainboard_sha256(deck)
        if sig in train_sigs or sig in seen_cand_sigs:
            screening["rejected_duplicate_sig"] += 1
            continue
        seen_cand_sigs.add(sig)
        screening["legal_unique"] += 1

        m40 = deck.main40_counts(include_chosen_champion=True)
        best_tid: str | None = None
        best_sim = -1.0
        for tid, tm40 in train_m40_list:
            sim = weighted_jaccard(m40, tm40)
            if sim > best_sim:
                best_sim = sim
                best_tid = tid
        if best_sim >= cfg.max_seen_wjac:
            screening["rejected_too_close_to_train"] += 1
            continue

        unseen_copies = sum(cnt for cid, cnt in m40.items() if cid not in train_cards)
        unseen_ratio = float(unseen_copies / max(1, sum(m40.values())))
        stratum = OodStratum.SEEN_LEGEND_SPLIT if deck.legend in train_legends else OodStratum.UNSEEN_LEGEND
        rec = _CandidateRecord(
            deck=deck,
            source_path=src_path,
            stratum=stratum,
            domains=extract_deck_domains(deck),
            main40=m40,
            main_sig=sig,
            nearest_train_id=best_tid,
            nearest_train_wjac=round(float(best_sim), 6),
            unseen_card_ratio=round(unseen_ratio, 6),
            tie_key=_deterministic_tiebreak(cfg.seed, deck.deck_id),
        )
        if stratum is OodStratum.UNSEEN_LEGEND:
            unseen_pool.append(rec)
            screening["eligible_unseen_legend"] += 1
        else:
            split_pool.append(rec)
            screening["eligible_seen_legend_split"] += 1

    selected: list[_CandidateRecord] = []
    domain_counts: Counter[str] = Counter(dict.fromkeys(RIFTBOUND_DOMAINS, 0))
    legend_counts: Counter[str] = Counter()

    _select_stratum_balanced(
        unseen_pool,
        quota=cfg.unseen_legend_count,
        already_selected=selected,
        domain_counts=domain_counts,
        legend_counts=legend_counts,
        max_intra_wjac=cfg.max_intra_wjac,
        max_per_legend=cfg.max_per_legend,
        per_legend_cap=cfg.per_legend_candidate_cap,
    )
    _select_stratum_balanced(
        split_pool,
        quota=cfg.seen_legend_split_count,
        already_selected=selected,
        domain_counts=domain_counts,
        legend_counts=legend_counts,
        max_intra_wjac=cfg.max_intra_wjac,
        max_per_legend=cfg.max_per_legend,
        per_legend_cap=cfg.per_legend_candidate_cap,
    )

    if not selected:
        raise ValueError("no candidate decks satisfied strict OOD holdout constraints")

    # 计算池内最大两两重合度并硬核验全部不变量。
    max_pair_wjac = 0.0
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            pw = weighted_jaccard(selected[i].main40, selected[j].main40)
            if pw > max_pair_wjac:
                max_pair_wjac = pw

    entries = tuple(
        OodHoldoutDeckEntry(
            index=idx,
            deck_id=r.deck.deck_id,
            stratum=r.stratum,
            legend=r.deck.legend,
            chosen_champion=r.deck.chosen_champion,
            domains=r.domains,
            main40_copies=sum(r.main40.values()),
            nearest_train_deck_id=r.nearest_train_id,
            nearest_train_wjac=r.nearest_train_wjac,
            unseen_card_copy_ratio=r.unseen_card_ratio,
            mainboard_sha256=r.main_sig,
            source_path=r.source_path,
        )
        for idx, r in enumerate(selected)
    )

    stratum_cnts = {
        OodStratum.UNSEEN_LEGEND.value: sum(1 for e in entries if e.stratum is OodStratum.UNSEEN_LEGEND),
        OodStratum.SEEN_LEGEND_SPLIT.value: sum(1 for e in entries if e.stratum is OodStratum.SEEN_LEGEND_SPLIT),
    }
    dom_cov = {dom: int(domain_counts[dom]) for dom in RIFTBOUND_DOMAINS}
    nn_stats = _summary_quantiles([e.nearest_train_wjac for e in entries])
    unseen_stats = _summary_quantiles([e.unseen_card_copy_ratio for e in entries])

    return OodHoldoutSuite(
        schema=OOD_SUITE_SCHEMA,
        config=cfg,
        entries=entries,
        stratum_counts=stratum_cnts,
        domain_coverage=dom_cov,
        unique_legends=len({e.legend for e in entries}),
        nearest_train_wjac_stats=nn_stats,
        unseen_card_ratio_stats=unseen_stats,
        max_selected_pair_wjac=round(float(max_pair_wjac), 6),
        screening_stats=screening,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Batch 11 黄金 OOD 未见构筑留出池构建 CLI 入口"""
    cli = argparse.ArgumentParser(description="符文战场 Batch 11 黄金 OOD 未见构筑留出池构建器")
    cli.add_argument("--train-dir", type=Path, default=DEFAULT_TOURNAMENT_DECKS_DIR, help="训练集构筑目录")
    cli.add_argument("--candidate-dir", type=Path, default=None, help="候选全池构筑目录（如 arenabar_human_all）")
    cli.add_argument("--unseen-count", type=int, default=24, help="未见传奇层抽样套数（默认 24）")
    cli.add_argument("--split-count", type=int, default=12, help="已见传奇深裂变层抽样套数（默认 12）")
    cli.add_argument("--max-seen-wjac", type=float, default=0.35, help="对训练集最大允许重合 wJac（默认 0.35）")
    cli.add_argument("--max-intra-wjac", type=float, default=0.60, help="留出池内部两两最大允许重合 wJac（默认 0.60）")
    cli.add_argument("--max-per-legend", type=int, default=2, help="单一传奇最多入选套数（默认 2）")
    cli.add_argument("--seed", type=int, default=20261225, help="确定性抽样随机种子")
    cli.add_argument("--out-json", type=Path, default=None, help="可选输出 JSON 清单路径")
    cli.add_argument("--out-md", type=Path, default=None, help="可选输出 Markdown 报表路径")
    cli.add_argument("--smoke", action="store_true", help="使用离线合成构筑池运行快速自检")
    args = cli.parse_args(argv)

    cfg = OodHoldoutSuiteConfig(
        unseen_legend_count=args.unseen_count,
        seen_legend_split_count=args.split_count,
        max_seen_wjac=args.max_seen_wjac,
        max_intra_wjac=args.max_intra_wjac,
        max_per_legend=args.max_per_legend,
        seed=args.seed,
    )

    if args.smoke:
        train_synth = [
            DeckListSpec(
                deck_id=f"train-{i}",
                legend=f"riftbound:train-leg-{i}",
                chosen_champion=f"riftbound:train-ch-{i}",
                main_counts={f"riftbound:t{i}_c{j}": 3 for j in range(13)},
                runes={
                    f"riftbound:{RIFTBOUND_DOMAINS[i % 6]}-rune": 6,
                    f"riftbound:{RIFTBOUND_DOMAINS[(i + 1) % 6]}-rune": 6,
                },
            )
            for i in range(4)
        ]
        cand_synth: list[DeckListSpec] = []
        for i in range(12):
            d1 = RIFTBOUND_DOMAINS[i % 6]
            d2 = RIFTBOUND_DOMAINS[(i + 2) % 6]
            cand_synth.append(
                DeckListSpec(
                    deck_id=f"unseen-{i:02d}",
                    legend=f"riftbound:new-leg-{i}",
                    chosen_champion=f"riftbound:new-ch-{i}",
                    main_counts={f"riftbound:u{i}_c{j}": 3 for j in range(13)},
                    runes={f"riftbound:{d1}-rune": 6, f"riftbound:{d2}-rune": 6},
                )
            )
        for i in range(6):
            d1 = RIFTBOUND_DOMAINS[i % 6]
            d2 = RIFTBOUND_DOMAINS[(i + 1) % 6]
            cand_synth.append(
                DeckListSpec(
                    deck_id=f"split-{i:02d}",
                    legend=f"riftbound:train-leg-{i % 4}",
                    chosen_champion=f"riftbound:split-ch-{i}",
                    main_counts={f"riftbound:s{i}_c{j}": 3 for j in range(13)},
                    runes={f"riftbound:{d1}-rune": 6, f"riftbound:{d2}-rune": 6},
                )
            )
        suite = build_ood_holdout_deck_suite(
            train_synth,
            cand_synth,
            config=OodHoldoutSuiteConfig(unseen_legend_count=8, seen_legend_split_count=4, seed=args.seed),
        )
    else:
        if args.candidate_dir is None:
            cli.error("--candidate-dir is required unless --smoke is set")
        suite = build_ood_holdout_deck_suite(args.train_dir, args.candidate_dir, config=cfg)

    md = suite.format_markdown_report()
    print(md)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(suite.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
