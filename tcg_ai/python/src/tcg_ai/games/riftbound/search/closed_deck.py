"""闭表对局两层贝叶斯多世界对手牌表后验与合法确定化采样器。

严格零泄露不变量（Zero-Leak Invariant）：
    本模块仅读取：
    1. 当前决策帧的席位公开观测（`feat4` 公开张量与可选的公开局面描述）；
    2. 只读的公开环境卡组库（如赛事公开牌表目录与可选公开留出牌表目录）；
    3. 静态规则包的公开卡牌结构特征（`card_ids` 与 `card_struct_features`）。
    本模块绝不读取任何私有自定义卡组目录（`custom_decks`）、真实对手牌表文件、
    或引擎特权状态。
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

# feat4::TokenKind / EntityRole 固定编号（与 tcg_ai/bridge/src/common/features/mod.rs 对齐）。
_TOKEN_BATTLEFIELD = 4
_TOKEN_CARD = 10
_ROLE_LEGEND = 3
_ROLE_CHAMPION = 4

# card_struct_features 固定列位（与 pack_store.rs write_struct_features 对齐）。
_COL_HAS_PRINTED_COST = 0
_COL_ENERGY = 1
_COL_POWER = 2
_COL_PDOM_START = 4
_COL_PDOM_END = 10
_COL_RDOM_START = 10
_COL_RDOM_END = 16
_COL_TYPE_UNIT = 16
_COL_TYPE_SPELL = 17
_COL_TYPE_GEAR = 18
_COL_TYPE_RUNE = 19
_COL_TYPE_LEGEND = 20
_COL_TYPE_BATTLEFIELD = 21
_COL_IS_REACTION = 58
_COL_IS_ACTION = 59
_COL_IS_HIDDEN = 60

# 构筑硬约束。
_MAIN_SECTION_SIZE = 39  # main (39) + chosen_champion (1) = 40
_RUNE_SECTION_SIZE = 12
_BATTLEFIELD_SECTION_SIZE = 3
_COPY_LIMIT = 3


@dataclass(frozen=True)
class CardMeta:
    """从静态结构特征提取的公开单卡元数据。

    Attributes:
        card_id: 规范卡牌 ID。
        energy: 印刷能量费用（整数 0..12）。
        power: 印刷符能费用（整数 0..6）。
        power_domain_mask: 印刷符能域位掩码（6 位）。
        rune_domain_mask: 符文产域位掩码（6 位）。
        type_category: 类型编号（0=unit, 1=spell, 2=gear, 3=rune, 4=legend, 5=battlefield）。
        has_printed_cost: 是否有印刷费用（非衍生物构筑牌为真）。
        is_reaction: 是否具有反应时机（Reaction）。
        is_action_speed: 是否具有行动时机（Action）。
        is_hidden: 是否可盖伏（Hidden）。
    """

    card_id: str
    energy: int
    power: int
    power_domain_mask: int
    rune_domain_mask: int
    type_category: int
    has_printed_cost: bool
    is_reaction: bool
    is_action_speed: bool
    is_hidden: bool


@dataclass(frozen=True)
class DeckTemplate:
    """只读公开牌表模板。

    Attributes:
        deck_id: 模板标识。
        legend_id: 传奇卡牌 ID。
        chosen_champion_id: 选定英雄卡牌 ID。
        main_counts: 主牌库计数（39 张，不含选定英雄）。
        full_main_counts: 含选定英雄的主牌库总计数（40 张）。
        rune_counts: 符文牌库计数（12 张）。
        battlefield_ids: 3 张互异战场 ID。
        domain_mask: 由符文与主牌推断的传奇双域位掩码。
        prior_weight: 先验权重。
    """

    deck_id: str
    legend_id: str
    chosen_champion_id: str
    main_counts: Mapping[str, int]
    full_main_counts: Mapping[str, int]
    rune_counts: Mapping[str, int]
    battlefield_ids: tuple[str, ...]
    domain_mask: int
    prior_weight: float = 1.0


@dataclass(frozen=True)
class PublicOpponentObservation:
    """严格从当前公开观测提取的对手信息摘要。

    Attributes:
        legend_id: 对手公开传奇 ID（缺失时为空串）。
        chosen_champion_id: 对手英雄区当前可见的选定英雄 ID（已离场或不可见时为空串）。
        observed_main: 已在公开区域观测到的对手主牌库卡牌及张数。
        observed_runes: 已在公开区域观测到的对手符文卡牌及张数。
        observed_battlefields: 场上或公开区观测到的战场 ID（含双方在场战场以保合法覆盖）。
        concealed_count: 对手场上盖伏牌数量。
        opp_hand_count: 对手总手牌数。
        opp_hidden_hand_count: 对手未知手牌数。
        opp_deck_left: 对手牌库剩余张数。
        opp_available_resources: 对手当前可用总资源（就绪符文 + 浮费）。
        opp_rune_domain_counts: 对手各域公开符文总数（长度为 6）。
        turn: 当前回合数。
    """

    legend_id: str
    chosen_champion_id: str
    observed_main: Mapping[str, int] = field(default_factory=dict)
    observed_runes: Mapping[str, int] = field(default_factory=dict)
    observed_battlefields: tuple[str, ...] = ()
    concealed_count: int = 0
    opp_hand_count: int = 0
    opp_hidden_hand_count: int = 0
    opp_deck_left: int = 0
    opp_available_resources: int = 0
    opp_rune_domain_counts: tuple[int, ...] = (0, 0, 0, 0, 0, 0)
    turn: int = 1


@dataclass(frozen=True)
class ClosedDeckResult:
    """闭表多世界确定化的采样结果。

    Attributes:
        deck_jsons: 长度为 `num_worlds` 的合法 `DeckSpec` JSON 字符串列表。
        weights: 归一化后的世界后验权重列表（与 `deck_jsons` 等长，和为 1）。
        meta: 可公开的诊断摘要（不含任何私有牌表信息）。
    """

    deck_jsons: list[str]
    weights: list[float]
    meta: dict[str, Any]


def _parse_card_meta(card_ids: list[str], struct_features: np.ndarray) -> dict[str, CardMeta]:
    """从静态结构矩阵解析单卡公开元数据表。"""
    arr = np.asarray(struct_features, dtype=np.float32)
    offset = arr.shape[0] - len(card_ids)
    if offset < 0 or arr.ndim != 2 or arr.shape[1] < 64:
        raise ValueError(f"card_struct_features 形状异常: {arr.shape} vs len(card_ids)={len(card_ids)}")
    meta: dict[str, CardMeta] = {}
    for idx, cid in enumerate(card_ids):
        row = arr[idx + offset]
        pdom = 0
        rdom = 0
        for bit in range(6):
            if float(row[_COL_PDOM_START + bit]) > 0.5:
                pdom |= 1 << bit
            if float(row[_COL_RDOM_START + bit]) > 0.5:
                rdom |= 1 << bit
        type_slice = row[_COL_TYPE_UNIT : _COL_TYPE_BATTLEFIELD + 2]
        type_cat = int(np.argmax(type_slice)) if float(np.max(type_slice)) > 0.5 else 6
        meta[cid] = CardMeta(
            card_id=cid,
            energy=max(0, min(12, round(float(row[_COL_ENERGY]) * 12.0))),
            power=max(0, min(6, round(float(row[_COL_POWER]) * 6.0))),
            power_domain_mask=pdom,
            rune_domain_mask=rdom,
            type_category=type_cat,
            has_printed_cost=float(row[_COL_HAS_PRINTED_COST]) > 0.5,
            is_reaction=float(row[_COL_IS_REACTION]) > 0.5,
            is_action_speed=float(row[_COL_IS_ACTION]) > 0.5,
            is_hidden=float(row[_COL_IS_HIDDEN]) > 0.5,
        )
    return meta


def _parse_deck_file(path: Path, card_meta: Mapping[str, CardMeta]) -> DeckTemplate | None:
    """解析单个只读公开牌表文件；若字段不完整则跳过。"""
    try:
        raw = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    deck_obj = raw.get("deck") if isinstance(raw.get("deck"), dict) else raw
    sections = deck_obj.get("sections")
    if not isinstance(sections, dict):
        return None
    deck_id = str(raw.get("deck_id") or path.stem)

    def _section_counts(name: str) -> Counter[str]:
        counts: Counter[str] = Counter()
        for entry in sections.get(name) or ():
            cid = str(entry.get("card_id") or "")
            cnt = int(entry.get("count") or 0)
            if cid and cnt > 0 and cid in card_meta:
                counts[cid] += cnt
        return counts

    legends = _section_counts("legend")
    champs = _section_counts("chosen_champion")
    main = _section_counts("main")
    runes = _section_counts("runes")
    battlefields = _section_counts("battlefields")
    if len(legends) != 1 or len(champs) != 1 or sum(runes.values()) != _RUNE_SECTION_SIZE:
        return None
    if sum(main.values()) + sum(champs.values()) != _MAIN_SECTION_SIZE + 1:
        return None
    if len(battlefields) < _BATTLEFIELD_SECTION_SIZE:
        return None

    legend_id = next(iter(legends))
    champ_id = next(iter(champs))
    full_main = Counter(main)
    full_main[champ_id] += 1
    domain_mask = 0
    for r_id in runes:
        domain_mask |= card_meta[r_id].rune_domain_mask
    for c_id in full_main:
        domain_mask |= card_meta[c_id].power_domain_mask
    return DeckTemplate(
        deck_id=deck_id,
        legend_id=legend_id,
        chosen_champion_id=champ_id,
        main_counts=dict(main),
        full_main_counts=dict(full_main),
        rune_counts=dict(runes),
        battlefield_ids=tuple(sorted(battlefields.keys())[:_BATTLEFIELD_SECTION_SIZE]),
        domain_mask=domain_mask,
    )


def extract_public_opponent_observation(
    obs: Mapping[str, Any],
    card_ids: list[str],
    card_struct_features: np.ndarray,
    *,
    frame_index: int = 0,
    desc: Mapping[str, Any] | None = None,
) -> PublicOpponentObservation:
    """仅从席位公开 `feat4` 观测（及可选公开描述）提取对手可见牌信息。

    Args:
        obs: `Feat4EnvPool.observe()` 或 `observe_and_legal_batch()` 的 `observation` 字典。
        card_ids: 规则包有序卡牌 ID 列表。
        card_struct_features: 静态卡牌结构特征矩阵 `[N_cards + offset, 64]`。
        frame_index: 要提取的帧下标，默认 0。
        desc: 可选的席位公开描述（`EngineSession.describe(viewer_seat=...)`），
            仅用于补充战场归属或已明牌信息，不读取私有手牌或私表。

    Returns:
        仅含公开可见信息的对手观测摘要。
    """
    card_meta = _parse_card_meta(card_ids, card_struct_features)
    rune_by_domain: dict[int, str] = {}
    for cid, meta in card_meta.items():
        if (
            meta.type_category == 3
            and meta.rune_domain_mask
            and (meta.rune_domain_mask & (meta.rune_domain_mask - 1)) == 0
        ):
            bit = meta.rune_domain_mask.bit_length() - 1
            rune_by_domain.setdefault(bit, cid)

    frames = np.asarray(obs["frames"])
    token_start = int(frames[frame_index, 3])
    token_len = int(frames[frame_index, 4])
    headers = np.asarray(obs["token_header"])[token_start : token_start + token_len]
    dyn = np.asarray(obs["entity_dyn"])[token_start : token_start + token_len]
    global_row = np.asarray(obs["global"])[frame_index]
    gp = np.asarray(obs["global_player"]).reshape(len(frames), 2, -1)
    opp_gp = gp[frame_index, 1]

    legend_id = ""
    chosen_champion_id = ""
    observed_main: Counter[str] = Counter()
    observed_runes: Counter[str] = Counter()
    observed_battlefields: list[str] = []

    for row_idx in range(len(headers)):
        kind = int(headers[row_idx, 0])
        role = int(headers[row_idx, 1])
        def_idx = int(headers[row_idx, 4])
        if def_idx < 0 or def_idx >= len(card_ids):
            continue
        cid = card_ids[def_idx]
        meta = card_meta[cid]
        if kind == _TOKEN_BATTLEFIELD and meta.type_category == 5:
            if cid not in observed_battlefields:
                observed_battlefields.append(cid)
            continue
        if kind != _TOKEN_CARD:
            continue
        is_own = int(dyn[row_idx, 8]) != 0
        if is_own:
            continue
        is_face_down = int(dyn[row_idx, 13]) != 0
        if is_face_down:
            continue
        stack = max(1, int(dyn[row_idx, 38]))
        if role == _ROLE_LEGEND or meta.type_category == 4:
            legend_id = cid
        elif role == _ROLE_CHAMPION:
            chosen_champion_id = cid
            observed_main[cid] += 1
        elif meta.type_category == 3 or int(dyn[row_idx, 9]) != 0:
            observed_runes[cid] += stack
        elif meta.type_category in (0, 1, 2) and meta.has_printed_cost:
            observed_main[cid] += stack

    # 对手公开符文域总数（dialect[6..12] = global_player[1, 24:30]）可兜底场上符文计数。
    opp_rune_domains = tuple(max(0, int(opp_gp[24 + b])) for b in range(6)) if opp_gp.shape[0] >= 30 else (0,) * 6
    for bit, total in enumerate(opp_rune_domains):
        if total > 0 and bit in rune_by_domain:
            rcid = rune_by_domain[bit]
            if observed_runes[rcid] < total:
                observed_runes[rcid] = total

    # 仅消费公开 revealed_faces（对方已公开展示过的牌面），确保最小计入 1 张。
    revealed = obs.get("revealed_faces")
    if revealed is not None and len(revealed):
        rev_arr = np.asarray(revealed)
        for row in rev_arr:
            if int(row[0]) != frame_index or int(row[1]) != 0:
                continue
            def_idx = int(row[2])
            if 0 <= def_idx < len(card_ids):
                cid = card_ids[def_idx]
                meta = card_meta[cid]
                if meta.type_category in (0, 1, 2) and meta.has_printed_cost and observed_main[cid] == 0:
                    observed_main[cid] = 1

    # 可选补充：从公开 desc 确认对手传奇（以防极端裁剪帧）。
    if desc and not legend_id:
        viewer_seat = desc.get("viewer_seat")
        players = desc.get("players") or desc.get("seats")
        if isinstance(viewer_seat, int) and isinstance(players, list) and len(players) == 2:
            opp_info = players[1 - viewer_seat]
            if isinstance(opp_info, dict):
                leg = opp_info.get("legend")
                if isinstance(leg, dict) and isinstance(leg.get("card_id"), str):
                    legend_id = leg["card_id"]

    # 单卡张数不会超过构筑上限 3（防止复制效应导致假超限）。
    clamped_main = {cid: min(_COPY_LIMIT, cnt) for cid, cnt in observed_main.items() if cnt > 0}
    clamped_runes = {cid: min(_RUNE_SECTION_SIZE, cnt) for cid, cnt in observed_runes.items() if cnt > 0}

    return PublicOpponentObservation(
        legend_id=legend_id,
        chosen_champion_id=chosen_champion_id,
        observed_main=clamped_main,
        observed_runes=clamped_runes,
        observed_battlefields=tuple(observed_battlefields),
        concealed_count=max(0, int(opp_gp[12])),
        opp_hand_count=max(0, int(opp_gp[8])),
        opp_hidden_hand_count=max(0, int(opp_gp[9])),
        opp_deck_left=max(0, int(opp_gp[10])),
        opp_available_resources=max(0, int(opp_gp[7])),
        opp_rune_domain_counts=opp_rune_domains,
        turn=max(1, int(global_row[0])),
    )


class ClosedDeckPosterior:
    """闭表对局两层贝叶斯对手牌表后验与合法多世界生成器。

    Layer 1（环境构筑模板后验 + 最小合法修补）：
        在只读公开环境构筑库中按公开传奇匹配候选模板，以平滑多项对数似然减去
        超纲偏移惩罚计算模板后验，并对每个选中模板执行最小合法修补，保证精确满足
        40 主牌（39 main + 1 chosen_champion）、12 符文、3 互异战场、单卡 `<=3`、
        覆盖所有已明牌且未见 Hidden 牌张数 `>= concealed_count`。

    Layer 2（同域通用威胁合成器 + 对抗威胁地板）：
        从只读公开构筑库经跨传奇去签名检验得到的同域合法卡池中合成通用构筑，
        并为至少 1 个世界注入对手当前可用资源可支付的 Reaction / Hidden 威胁地板，
        覆盖改牌私构筑与未见新传奇。
    """

    def __init__(
        self,
        card_ids: list[str],
        card_struct_features: np.ndarray,
        public_deck_dirs: Iterable[Path],
    ) -> None:
        """初始化只读公开构筑先验索引。

        Args:
            card_ids: 规则包有序卡牌 ID 列表。
            card_struct_features: 规则包静态 64 维单卡结构矩阵。
            public_deck_dirs: 只读公开牌表目录集合（严禁传入 `custom_decks` 或私表目录）。
        """
        self._card_ids = list(card_ids)
        self._card_meta = _parse_card_meta(self._card_ids, card_struct_features)
        self._rune_by_domain: dict[int, str] = {}
        for cid, meta in self._card_meta.items():
            if (
                meta.type_category == 3
                and meta.rune_domain_mask
                and (meta.rune_domain_mask & (meta.rune_domain_mask - 1)) == 0
            ):
                bit = meta.rune_domain_mask.bit_length() - 1
                self._rune_by_domain.setdefault(bit, cid)

        templates: list[DeckTemplate] = []
        seen_ids: set[str] = set()
        for folder in public_deck_dirs:
            path = Path(folder)
            if not path.is_dir():
                continue
            for deck_file in sorted(path.glob("*.json")):
                if deck_file.is_symlink():
                    continue
                tpl = _parse_deck_file(deck_file, self._card_meta)
                if tpl is None or tpl.deck_id in seen_ids:
                    continue
                seen_ids.add(tpl.deck_id)
                templates.append(tpl)

        self._templates: tuple[DeckTemplate, ...] = tuple(templates)
        self._by_legend: dict[str, list[DeckTemplate]] = defaultdict(list)
        self._by_domain: dict[int, list[DeckTemplate]] = defaultdict(list)
        self._legend_domains: dict[str, int] = {}
        self._legend_champions: dict[str, Counter[str]] = defaultdict(Counter)
        self._battlefield_freq: Counter[str] = Counter()

        # 统计每张牌出现过的传奇集合与域交集，严防将某传奇专属 Signature 混入异传奇构筑。
        card_legends: dict[str, set[str]] = defaultdict(set)
        card_domain_intersection: dict[str, int] = {}
        card_total_copies: Counter[str] = Counter()
        self._legend_specific_cards: dict[str, Counter[str]] = defaultdict(Counter)

        for tpl in self._templates:
            self._by_legend[tpl.legend_id].append(tpl)
            self._by_domain[tpl.domain_mask].append(tpl)
            self._legend_domains[tpl.legend_id] = tpl.domain_mask
            self._legend_champions[tpl.legend_id][tpl.chosen_champion_id] += 1
            for bf in tpl.battlefield_ids:
                self._battlefield_freq[bf] += 1
            for cid, cnt in tpl.full_main_counts.items():
                card_legends[cid].add(tpl.legend_id)
                card_total_copies[cid] += cnt
                self._legend_specific_cards[tpl.legend_id][cid] += cnt
                if cid not in card_domain_intersection:
                    card_domain_intersection[cid] = tpl.domain_mask
                else:
                    card_domain_intersection[cid] &= tpl.domain_mask

        # 仅在 >=2 个不同传奇中出现过的牌必非 Signature，且其真实域必含于这些传奇的域交集内。
        self._safe_card_domains: dict[str, int] = {}
        self._card_freq: Counter[str] = card_total_copies
        for cid, legends in card_legends.items():
            if len(legends) >= 2:
                dom = card_domain_intersection[cid]
                if dom == 0:
                    dom = self._card_meta[cid].power_domain_mask
                self._safe_card_domains[cid] = dom

        self._all_battlefields: tuple[str, ...] = tuple(bf for bf, _ in self._battlefield_freq.most_common()) or tuple(
            cid for cid, meta in self._card_meta.items() if meta.type_category == 5
        )

    @property
    def template_count(self) -> int:
        """已加载的只读公开牌表数量。"""
        return len(self._templates)

    def _infer_domains(self, obs: PublicOpponentObservation) -> int:
        """从已知传奇、已通道符文与已明牌推断对手双域位掩码。"""
        mask = self._legend_domains.get(obs.legend_id, 0)
        for bit, count in enumerate(obs.opp_rune_domain_counts):
            if count > 0:
                mask |= 1 << bit
        for r_id in obs.observed_runes:
            meta = self._card_meta.get(r_id)
            if meta is not None:
                mask |= meta.rune_domain_mask
        for c_id in obs.observed_main:
            meta = self._card_meta.get(c_id)
            if meta is not None:
                mask |= meta.power_domain_mask
        # 若公开信息仍不足 2 个域（如极早期未见传奇），尽量保留单域或退回最常见双域。
        if mask == 0 and self._templates:
            mask = self._templates[0].domain_mask
        return mask

    def _safe_pool_for(self, legend_id: str, domain_mask: int) -> list[str]:
        """返回对 `(legend_id, domain_mask)` 保证合法的主牌候选池（按先验流行度降序）。"""
        pool: dict[str, int] = {}
        # 1. 同传奇公开牌表出现过的全部卡牌（含同传奇合法 Signature 与专属配合）。
        for cid, freq in self._legend_specific_cards.get(legend_id, {}).items():
            pool[cid] = freq * 3
        # 2. 跨传奇去签名且域子集落在 domain_mask 内的通用合法牌。
        if domain_mask:
            for cid, cdom in self._safe_card_domains.items():
                if (cdom & ~domain_mask) == 0:
                    pool[cid] = max(pool.get(cid, 0), self._card_freq[cid])
        if not pool:
            for cid, freq in self._card_freq.items():
                meta = self._card_meta[cid]
                if meta.type_category in (0, 1, 2) and meta.has_printed_cost:
                    if not domain_mask or (meta.power_domain_mask & ~domain_mask) == 0:
                        pool[cid] = freq
        return [cid for cid, _ in sorted(pool.items(), key=lambda item: (-item[1], item[0]))]

    def _score_template(self, tpl: DeckTemplate, obs: PublicOpponentObservation) -> tuple[float, int]:
        """计算模板的对数后验分数与主牌超纲张数。"""
        eps = 0.08
        denom = 40.0 + eps * max(1, len(self._card_ids))
        log_p = math.log(max(tpl.prior_weight, 1e-6))
        excess_main = 0
        for cid, k in obs.observed_main.items():
            t_k = tpl.full_main_counts.get(cid, 0)
            log_p += k * math.log((t_k + eps) / denom)
            if k > t_k:
                excess_main += k - t_k
        excess_runes = 0
        for rid, k in obs.observed_runes.items():
            t_r = tpl.rune_counts.get(rid, 0)
            if k > t_r:
                excess_runes += k - t_r
        if obs.chosen_champion_id and tpl.chosen_champion_id == obs.chosen_champion_id:
            log_p += 1.0
        elif obs.chosen_champion_id:
            log_p -= 0.8
        for bf in obs.observed_battlefields:
            if bf in tpl.battlefield_ids:
                log_p += 0.35
        log_p -= 1.65 * excess_main + 1.2 * excess_runes
        return log_p, excess_main

    def _resolve_champion(
        self,
        obs: PublicOpponentObservation,
        base_tpl: DeckTemplate | None,
    ) -> str:
        """确定合法的选定英雄 ID。"""
        if obs.chosen_champion_id:
            return obs.chosen_champion_id
        if base_tpl is not None and (not obs.legend_id or base_tpl.legend_id == obs.legend_id):
            return base_tpl.chosen_champion_id
        if obs.legend_id and self._legend_champions.get(obs.legend_id):
            return self._legend_champions[obs.legend_id].most_common(1)[0][0]
        # 未见传奇且英雄已离开英雄区时，从已观测单位里优先找匹配卡牌。
        for cid in obs.observed_main:
            meta = self._card_meta.get(cid)
            if meta is not None and meta.type_category == 0:
                return cid
        if base_tpl is not None:
            return base_tpl.chosen_champion_id
        return ""

    def _repair_runes(
        self,
        base_runes: Mapping[str, int],
        obs: PublicOpponentObservation,
        domain_mask: int,
    ) -> dict[str, int]:
        """把符文牌库修补为精确 12 张且覆盖已观测符文的合法配置。"""
        legal_runes = [
            self._rune_by_domain[bit] for bit in range(6) if (domain_mask & (1 << bit)) and bit in self._rune_by_domain
        ]
        if not legal_runes:
            legal_runes = [rid for rid in obs.observed_runes if rid in self._card_meta]
        if not legal_runes:
            legal_runes = list(base_runes.keys())
        if not legal_runes and self._rune_by_domain:
            legal_runes = [next(iter(self._rune_by_domain.values()))]

        legal_set = set(legal_runes)
        runes: Counter[str] = Counter()
        for rid, cnt in base_runes.items():
            if rid in legal_set and cnt > 0:
                runes[rid] = cnt
        for rid, cnt in obs.observed_runes.items():
            if rid in self._card_meta and cnt > 0:
                runes[rid] = max(runes[rid], cnt)
                legal_set.add(rid)
                if rid not in legal_runes:
                    legal_runes.append(rid)

        total = sum(runes.values())
        # 超出 12 张时优先扣减未观测冗余。
        while total > _RUNE_SECTION_SIZE:
            removable = sorted(
                (rid for rid, cnt in runes.items() if cnt > obs.observed_runes.get(rid, 0)),
                key=lambda rid: (-runes[rid], rid),
            )
            if not removable:
                removable = sorted((rid for rid, cnt in runes.items() if cnt > 0), key=lambda rid: (-runes[rid], rid))
            pick = removable[0]
            runes[pick] -= 1
            if runes[pick] <= 0:
                del runes[pick]
            total -= 1

        # 不足 12 张时按合法域均衡补齐。
        idx = 0
        while total < _RUNE_SECTION_SIZE and legal_runes:
            rid = legal_runes[idx % len(legal_runes)]
            runes[rid] += 1
            total += 1
            idx += 1
        return {rid: cnt for rid, cnt in sorted(runes.items()) if cnt > 0}

    def _repair_battlefields(
        self,
        base_bfs: Iterable[str],
        obs: PublicOpponentObservation,
    ) -> list[str]:
        """生成 3 张互异战场，优先覆盖场上公开战场与模板战场。"""
        chosen: list[str] = []
        for source in (obs.observed_battlefields, base_bfs, self._all_battlefields):
            for bf in source:
                if bf in self._card_meta and bf not in chosen:
                    chosen.append(bf)
                    if len(chosen) == _BATTLEFIELD_SECTION_SIZE:
                        return chosen
        return chosen

    def _repair_main_and_build(
        self,
        *,
        legend_id: str,
        champ_id: str,
        base_full_main: Mapping[str, int],
        base_runes: Mapping[str, int],
        base_bfs: Iterable[str],
        obs: PublicOpponentObservation,
        domain_mask: int,
        safe_pool: list[str],
        rng: random.Random,
        deck_name: str,
        adversarial_floor: bool = False,
    ) -> str:
        """执行最小合法修补并序列化为标准 `DeckSpec` JSON 字符串。"""
        full_main: Counter[str] = Counter()
        for cid, cnt in base_full_main.items():
            if cnt > 0 and cid in self._card_meta:
                full_main[cid] = min(_COPY_LIMIT, cnt)

        # 锁定选定英雄与全部公开已见对手主牌（严守 copy_limit <= 3）。
        locked: Counter[str] = Counter()
        if champ_id:
            locked[champ_id] = max(locked[champ_id], 1)
        for cid, cnt in obs.observed_main.items():
            if cid in self._card_meta and cnt > 0:
                locked[cid] = max(locked[cid], min(_COPY_LIMIT, cnt))

        excess_energies: list[int] = []
        for cid, min_cnt in locked.items():
            prev = full_main[cid]
            if min_cnt > prev:
                full_main[cid] = min(_COPY_LIMIT, min_cnt)
                meta = self._card_meta.get(cid)
                if meta is not None:
                    excess_energies.extend([meta.energy] * (full_main[cid] - prev))

        avg_added_energy = sum(excess_energies) / len(excess_energies) if excess_energies else 2.5

        # 若启用对抗威胁地板且对手留费/盖牌，保证未见牌池中至少含 2 张对手当前可支付的 Reaction/Hidden 牌。
        if adversarial_floor and (obs.opp_available_resources >= 2 or obs.concealed_count > 0):
            target_threats = max(2, obs.concealed_count)
            unseen_threats = sum(
                max(0, full_main[cid] - locked[cid])
                for cid in full_main
                if (
                    (m := self._card_meta.get(cid)) is not None
                    and (m.is_reaction or m.is_hidden)
                    and m.energy <= max(2, obs.opp_available_resources)
                )
            )
            if unseen_threats < target_threats:
                candidates = [
                    cid
                    for cid in safe_pool
                    if (
                        (m := self._card_meta.get(cid)) is not None
                        and (m.is_reaction or m.is_hidden)
                        and m.energy <= max(3, obs.opp_available_resources)
                        and full_main[cid] < _COPY_LIMIT
                    )
                ]
                rng.shuffle(candidates[:8])
                for cid in candidates:
                    while full_main[cid] < _COPY_LIMIT and unseen_threats < target_threats:
                        full_main[cid] += 1
                        unseen_threats += 1
                    if unseen_threats >= target_threats:
                        break

        # 强保证：未见 Hidden 牌张数 >= concealed_count（否则 WorldPlan::new 必然失败）。
        def _unseen_hidden_count() -> int:
            return sum(
                max(0, full_main[cid] - locked[cid])
                for cid in full_main
                if (m := self._card_meta.get(cid)) is not None and m.is_hidden
            )

        hidden_needed = obs.concealed_count - _unseen_hidden_count()
        if hidden_needed > 0:
            hidden_pool = [
                cid
                for cid in safe_pool
                if (m := self._card_meta.get(cid)) is not None and m.is_hidden and full_main[cid] < _COPY_LIMIT
            ]
            for cid in hidden_pool:
                while full_main[cid] < _COPY_LIMIT and hidden_needed > 0:
                    full_main[cid] += 1
                    hidden_needed -= 1
                if hidden_needed <= 0:
                    break

        target_total = _MAIN_SECTION_SIZE + 1  # 40
        total = sum(full_main.values())

        # 超出 40 张：优先裁剪未观测、非必需 Hidden、费用接近新增超纲牌的填充牌。
        while total > target_total:
            unseen_hidden = _unseen_hidden_count()
            removable = [
                cid
                for cid, cnt in full_main.items()
                if cnt > locked[cid] and not (self._card_meta[cid].is_hidden and unseen_hidden <= obs.concealed_count)
            ]
            if not removable:
                removable = [cid for cid, cnt in full_main.items() if cnt > locked[cid]]
            if not removable:
                break
            removable.sort(
                key=lambda cid: (
                    1 if self._card_meta[cid].is_reaction else 0,
                    1 if self._card_meta[cid].is_hidden else 0,
                    abs(self._card_meta[cid].energy - avg_added_energy),
                    rng.random() * 0.25,
                )
            )
            drop = removable[0]
            full_main[drop] -= 1
            if full_main[drop] <= 0:
                del full_main[drop]
            total -= 1

        # 不足 40 张：从同域安全卡池补齐。
        if total < target_total:
            for cid in safe_pool:
                while full_main[cid] < _COPY_LIMIT and total < target_total:
                    full_main[cid] += 1
                    total += 1
                if total >= target_total:
                    break

        # 拆分 chosen_champion (1 张) 与 main (39 张)。
        main_section = Counter(full_main)
        if champ_id and main_section[champ_id] > 0:
            main_section[champ_id] -= 1
            if main_section[champ_id] <= 0:
                del main_section[champ_id]

        runes = self._repair_runes(base_runes, obs, domain_mask)
        bfs = self._repair_battlefields(base_bfs, obs)

        spec = {
            "game_id": "riftbound",
            "name": deck_name,
            "target_format": "standard",
            "sections": {
                "legend": [{"card_id": legend_id, "count": 1}],
                "chosen_champion": [{"card_id": champ_id, "count": 1}],
                "main": [{"card_id": cid, "count": int(cnt)} for cid, cnt in sorted(main_section.items()) if cnt > 0],
                "runes": [{"card_id": rid, "count": int(cnt)} for rid, cnt in sorted(runes.items()) if cnt > 0],
                "battlefields": [{"card_id": bf, "count": 1} for bf in bfs],
            },
            "metadata": {"origin_kind": "closed_hypothesis"},
        }
        return json.dumps(spec, ensure_ascii=False, separators=(",", ":"))

    def _synthesize_full_main(
        self,
        obs: PublicOpponentObservation,
        champ_id: str,
        safe_pool: list[str],
        rng: random.Random,
    ) -> dict[str, int]:
        """Layer 2：按同域公开频率 + 反应/盖伏威胁权重采样一套 40 张主牌底稿。"""
        counts: Counter[str] = Counter()
        if champ_id:
            counts[champ_id] = 1
        for cid, cnt in obs.observed_main.items():
            if cid in self._card_meta:
                counts[cid] = max(counts[cid], min(_COPY_LIMIT, cnt))

        weighted: list[tuple[str, float]] = []
        for cid in safe_pool:
            meta = self._card_meta[cid]
            base_w = float(self._card_freq.get(cid, 1)) + 1.0
            if meta.is_reaction:
                base_w *= 1.35
            if meta.is_hidden:
                base_w *= 1.25
            # 轻度偏向中低费曲线，防止随机拼出全高费废牌库。
            if meta.energy <= 4:
                base_w *= 1.15
            weighted.append((cid, base_w))

        target = _MAIN_SECTION_SIZE + 1
        total = sum(counts.values())
        guard = 0
        while total < target and weighted and guard < 256:
            guard += 1
            avail = [(cid, w) for cid, w in weighted if counts[cid] < _COPY_LIMIT]
            if not avail:
                break
            cids, weights = zip(*avail, strict=True)
            pick = rng.choices(cids, weights=weights, k=1)[0]
            add = min(_COPY_LIMIT - counts[pick], target - total, rng.choice((1, 2, 2, 3)))
            counts[pick] += add
            total += add
        return dict(counts)

    def sample_hypotheses(
        self,
        obs: PublicOpponentObservation,
        num_worlds: int,
        *,
        seed: int = 0,
    ) -> ClosedDeckResult:
        """为闭表多世界 MCTS 采样 `num_worlds` 个合法对手构筑假设及归一化权重。

        Args:
            obs: 仅由公开观测提取的对手信息摘要。
            num_worlds: 需要采样的世界数量（必须 `>= 1`）。
            seed: 确定性随机种子。

        Returns:
            包含 `deck_jsons`、`weights` 与公开诊断元数据的 `ClosedDeckResult`。

        Raises:
            ValueError: `num_worlds < 1` 或缺少公开传奇导致无法构造合法牌表。
        """
        t0 = perf_counter()
        if num_worlds < 1:
            raise ValueError(f"num_worlds 必须 >= 1，实际 {num_worlds}")
        if not obs.legend_id or obs.legend_id not in self._card_meta:
            raise ValueError("缺少合法的对手公开传奇 ID，无法执行闭表确定化")

        rng = random.Random(seed)
        domain_mask = self._infer_domains(obs)
        safe_pool = self._safe_pool_for(obs.legend_id, domain_mask)
        same_legend = list(self._by_legend.get(obs.legend_id, ()))
        unseen_legend = len(same_legend) == 0

        if same_legend:
            candidates = same_legend
        else:
            # 未见传奇：退回同双域（或域重叠最大）模板作为曲线参考，并在修补时仅保留安全同域牌。
            candidates = list(self._by_domain.get(domain_mask, ()))
            if not candidates and self._templates:
                candidates = sorted(
                    self._templates,
                    key=lambda tpl: bin(tpl.domain_mask & domain_mask).count("1"),
                    reverse=True,
                )[:6]

        scored: list[tuple[DeckTemplate, float, int]] = [(tpl, *self._score_template(tpl, obs)) for tpl in candidates]
        scored.sort(key=lambda item: item[1], reverse=True)

        min_excess = min((ex for _, _, ex in scored), default=8)
        if unseen_legend:
            synth_ratio = 0.75 if scored else 1.0
        else:
            synth_ratio = min(0.65, 0.25 + 0.06 * min_excess)

        # 决定 Layer 1（模板修补）与 Layer 2（同域通用威胁合成）的世界配额。
        if not scored:
            n_synth = num_worlds
        elif num_worlds == 1:
            n_synth = 1 if unseen_legend else 0
        else:
            raw_synth = round(num_worlds * synth_ratio)
            if unseen_legend:
                n_synth = max(1, min(num_worlds, raw_synth))
            elif min_excess >= 2 or num_worlds >= 4:
                n_synth = max(1, min(num_worlds - 1, raw_synth))
            else:
                n_synth = max(0, min(num_worlds - 1, raw_synth))
        n_tpl = num_worlds - n_synth

        deck_jsons: list[str] = []
        raw_weights: list[float] = []
        picked_tpl_ids: list[str] = []

        # Layer 1：按模板后验概率采样并执行最小合法修补。
        if n_tpl > 0 and scored:
            max_lp = scored[0][1]
            tpl_probs = [math.exp(max(-40.0, lp - max_lp)) for _, lp, _ in scored]
            prob_sum = sum(tpl_probs) or 1.0
            tpl_probs = [p / prob_sum for p in tpl_probs]
            layer1_mass = max(0.15, 1.0 - synth_ratio)
            for idx in range(n_tpl):
                if idx < len(scored) and idx == 0:
                    chosen_idx = 0
                else:
                    chosen_idx = rng.choices(range(len(scored)), weights=tpl_probs, k=1)[0]
                tpl, _, _ = scored[chosen_idx]
                picked_tpl_ids.append(tpl.deck_id)
                champ_id = self._resolve_champion(obs, tpl)
                if not champ_id:
                    raise ValueError("无法确定对手合法选定英雄 ID")
                if unseen_legend:
                    # 异传奇模板只保留经跨传奇检验且域匹配的牌，防止混入其他传奇专属 Signature。
                    safe_set = set(safe_pool)
                    base_main = {cid: cnt for cid, cnt in tpl.full_main_counts.items() if cid in safe_set}
                else:
                    base_main = tpl.full_main_counts
                deck_json = self._repair_main_and_build(
                    legend_id=obs.legend_id,
                    champ_id=champ_id,
                    base_full_main=base_main,
                    base_runes=tpl.rune_counts,
                    base_bfs=tpl.battlefield_ids,
                    obs=obs,
                    domain_mask=domain_mask,
                    safe_pool=safe_pool,
                    rng=rng,
                    deck_name=f"closed-tpl-{tpl.deck_id}-w{idx}",
                    adversarial_floor=(n_synth == 0 and idx == n_tpl - 1),
                )
                deck_jsons.append(deck_json)
                raw_weights.append(layer1_mass * (tpl_probs[chosen_idx] + 1e-4))

        # Layer 2：同域通用威胁合成（含对抗反应/盖伏地板）。
        if n_synth > 0:
            ref_tpl = scored[0][0] if scored else None
            champ_id = self._resolve_champion(obs, ref_tpl)
            if not champ_id:
                raise ValueError("无法确定对手合法选定英雄 ID")
            layer2_mass = max(0.15, synth_ratio) if n_tpl > 0 else 1.0
            base_runes = ref_tpl.rune_counts if ref_tpl is not None else {}
            base_bfs = ref_tpl.battlefield_ids if ref_tpl is not None else ()
            for idx in range(n_synth):
                synth_main = self._synthesize_full_main(obs, champ_id, safe_pool, rng)
                deck_json = self._repair_main_and_build(
                    legend_id=obs.legend_id,
                    champ_id=champ_id,
                    base_full_main=synth_main,
                    base_runes=base_runes,
                    base_bfs=base_bfs,
                    obs=obs,
                    domain_mask=domain_mask,
                    safe_pool=safe_pool,
                    rng=rng,
                    deck_name=f"closed-synth-w{idx}",
                    adversarial_floor=(idx == 0),
                )
                deck_jsons.append(deck_json)
                raw_weights.append(layer2_mass / n_synth)

        total_w = sum(raw_weights)
        if total_w <= 0.0 or not math.isfinite(total_w):
            weights = [1.0 / len(deck_jsons)] * len(deck_jsons)
        else:
            weights = [w / total_w for w in raw_weights]

        elapsed_ms = round((perf_counter() - t0) * 1000.0, 3)
        return ClosedDeckResult(
            deck_jsons=deck_jsons,
            weights=weights,
            meta={
                "mode": "closed_posterior",
                "template_worlds": n_tpl,
                "synthetic_worlds": n_synth,
                "min_excess": int(min_excess),
                "unseen_legend": unseen_legend,
                "top_template_ids": picked_tpl_ids[:3],
                "domain_mask": int(domain_mask),
                "elapsed_ms": elapsed_ms,
            },
        )
