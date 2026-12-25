r"""符文战场双尺度构筑嵌入、原型聚类、置信门控 LoRA Soup 软路由与去混淆环境/BO3 评测

设计目标：
1. **构筑/原型级双尺度表征**：融合主牌按张数加权 Jaccard、冻结卡文与结构特征平均嵌入，以及 20 维
   曲线/机制/`.synergy.bin` 因果指纹，克服“仅凭传奇名称路由导致跨构筑负迁移”的短板。
2. **零推理开销置信门控 LoRA Soup 软路由**：面向玩家微调构筑（改 5–10 张牌）与未见传奇 OOD 构筑，
   给出双阶段零专家 OOD 门控权重 $(\alpha_0, \alpha_1, \dots, \alpha_K)$ 并执行一次性参数空间 FP32
   精确合并（含 `decoder.reranker` 与可选 `syn_*`），单专家满权重时与 `lora.merged_copy` 逐位等价，
   远距离 OOD 构筑安全回退至通用主网（$\alpha_0 > 0.9$ 且零负迁移）。
3. **去混淆环境针对性构筑与 BO3 换备评测辅助**：提供零 GPU 操作偏差风险评分器、基于 `Frozen /
   Adapted / Δ_TTA` 的 $L_1$-ball DRO 与加权 $\text{CVaR}_\alpha$ 稳健报告，以及 DE 克星晋升 P4
   教师池的三道自动化防误晋升门禁。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from safetensors import safe_open
from torch import Tensor, nn

from tcg_ai.common.features.card_table import CardFeatureTable
from tcg_ai.common.features.contracts import CARD_ID_OFFSET
from tcg_ai.common.models import lora
from tcg_ai.common.models.policy import V4Model

_SYNERGY_MAGIC = b"TCGSYN01"

# 与 Rust `tcg_ai/rust/src/env/sidecar.rs` 对齐的 16 位因果协同位掩码。
SYN_BIT_TRIGGERS_FWD = 1 << 0
SYN_BIT_ENABLES_FWD = 1 << 2
SYN_BIT_MODIFIES_FWD = 1 << 4
SYN_BIT_FETCHES_FWD = 1 << 6
SYN_BIT_ANSWERS_FWD = 1 << 8
SYN_BIT_SPECIFIC = 1 << 11
SYN_BIT_LOOP = 1 << 12
SYN_BIT_SUPPRESSES_FWD = 1 << 13

MECH_FEATURE_NAMES: tuple[str, ...] = (
    "energy_mean",
    "energy_std",
    "power_mean",
    "might_mean",
    "unit_ratio",
    "spell_ratio",
    "gear_ratio",
    "reaction_ratio",
    "action_ratio",
    "hidden_ratio",
    "triggered_ratio",
    "activated_ratio",
    "keyword_density",
    "domain_entropy",
    "syn_triggers",
    "syn_enables",
    "syn_modifies",
    "syn_fetches",
    "syn_specific",
    "syn_loop",
)


def _normalize_counts(raw: Mapping[str, int] | Sequence[Mapping[str, Any]] | None) -> dict[str, int]:
    """将卡牌计数映射或 `{card_id, count}` 列表规范化为正整数计数词典"""
    out: dict[str, int] = {}
    if raw is None:
        return out
    if isinstance(raw, Mapping):
        for cid, cnt in raw.items():
            c = int(cnt)
            if c > 0:
                key = str(cid).strip()
                out[key] = out.get(key, 0) + c
        return out
    for entry in raw:
        cid = str(entry.get("card_id", "")).strip()
        cnt = int(entry.get("count", 0))
        if cid and cnt > 0:
            out[cid] = out.get(cid, 0) + cnt
    return out


def _first_card_id(section: Any) -> str:
    if isinstance(section, str):
        return section.strip()
    counts = _normalize_counts(section)
    return next(iter(counts), "")


@dataclass(frozen=True)
class DeckListSpec:
    """符文战场单套构筑的标准化只读表示（预留 BO3 备牌槽位）

    Attributes:
        deck_id: 构筑稳定标识。
        legend: 传奇卡牌 ID。
        chosen_champion: 选定英雄卡牌 ID。
        main_counts: 主牌区（通常 39 张）卡牌张数映射。
        battlefields: 战场牌张数映射。
        runes: 符文牌张数映射。
        sideboard: 备牌区张数映射（面向 BO3 换备）。
    """

    deck_id: str
    legend: str = ""
    chosen_champion: str = ""
    main_counts: Mapping[str, int] = field(default_factory=dict)
    battlefields: Mapping[str, int] = field(default_factory=dict)
    runes: Mapping[str, int] = field(default_factory=dict)
    sideboard: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "main_counts", _normalize_counts(self.main_counts))
        object.__setattr__(self, "battlefields", _normalize_counts(self.battlefields))
        object.__setattr__(self, "runes", _normalize_counts(self.runes))
        object.__setattr__(self, "sideboard", _normalize_counts(self.sideboard))

    def main40_counts(self, *, include_chosen_champion: bool = True) -> dict[str, int]:
        """返回主牌（可选含 1 张选定英雄组成 40 张主牌组）的张数映射

        Args:
            include_chosen_champion: 为 `True` 时将 `chosen_champion` 并入主牌计数。

        Returns:
            按卡牌 ID 聚合的张数词典副本。
        """
        counts = dict(self.main_counts)
        if include_chosen_champion and self.chosen_champion:
            counts[self.chosen_champion] = counts.get(self.chosen_champion, 0) + 1
        return counts

    def total_main_copies(self, *, include_chosen_champion: bool = True) -> int:
        """返回主牌总张数"""
        return sum(self.main40_counts(include_chosen_champion=include_chosen_champion).values())

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, deck_id: str | None = None) -> DeckListSpec:
        """从符文战场赛事/OOD JSON 或 YAML 词典构造 `DeckListSpec`

        Args:
            raw: 解析后的构筑词典（兼容外层 `{deck_id, deck: {sections}}` 与扁平 `{sections}`）。
            deck_id: 可选覆盖构筑 ID。

        Returns:
            规范化后的 `DeckListSpec`。
        """
        inner = raw.get("deck") if isinstance(raw.get("deck"), Mapping) else raw
        sections = inner.get("sections") if isinstance(inner.get("sections"), Mapping) else inner
        resolved_id = str(deck_id or raw.get("deck_id") or inner.get("deck_id") or inner.get("name") or "unnamed")
        return cls(
            deck_id=resolved_id,
            legend=_first_card_id(sections.get("legend")),
            chosen_champion=_first_card_id(sections.get("chosen_champion")),
            main_counts=_normalize_counts(sections.get("main") or sections.get("main_counts")),
            battlefields=_normalize_counts(sections.get("battlefields")),
            runes=_normalize_counts(sections.get("runes")),
            sideboard=_normalize_counts(sections.get("sideboard")),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> DeckListSpec:
        """从 JSON 或 YAML 文件加载构筑规格

        Args:
            path: 构筑文件路径。

        Returns:
            解析得到的 `DeckListSpec`。
        """
        file_path = Path(path)
        text = file_path.read_text(encoding="utf-8")
        if file_path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        if not isinstance(data, Mapping):
            raise ValueError(f"expected mapping in deck file: {file_path}")
        return cls.from_dict(data, deck_id=data.get("deck_id") or file_path.stem)


def load_deck_spec(path: str | Path) -> DeckListSpec:
    """加载单套构筑文件（支持 `.json` / `.yaml` / `.yml`）

    Args:
        path: 构筑文件路径。

    Returns:
        规范化后的 `DeckListSpec`。
    """
    return DeckListSpec.from_file(path)


def copy_overlap(a: Mapping[str, int | float], b: Mapping[str, int | float]) -> float:
    """计算两套牌表的按张数重合总和 $\\sum_c \\min(a_c, b_c)$

    Args:
        a: 牌表 A 的卡牌张数映射。
        b: 牌表 B 的卡牌张数映射。

    Returns:
        按张数统计的重叠量。
    """
    return float(sum(min(float(a[c]), float(b[c])) for c in a.keys() & b.keys()))


def weighted_jaccard(a: Mapping[str, int | float], b: Mapping[str, int | float]) -> float:
    """计算两套牌表的按张数加权 Jaccard 相似度（支持浮点质心向量）

    Args:
        a: 牌表 A 的卡牌计数或质心均值映射。
        b: 牌表 B 的卡牌计数或质心均值映射。

    Returns:
        区间 `[0.0, 1.0]` 内的加权 Jaccard 相似度；双方均为空时返回 `1.0`。
    """
    keys = a.keys() | b.keys()
    if not keys:
        return 1.0
    inter = 0.0
    union = 0.0
    for cid in keys:
        va = max(0.0, float(a.get(cid, 0.0)))
        vb = max(0.0, float(b.get(cid, 0.0)))
        inter += min(va, vb)
        union += max(va, vb)
    if union <= 0.0:
        return 1.0
    return inter / union


def deck_weighted_jaccard(a: DeckListSpec, b: DeckListSpec, *, include_chosen_champion: bool = True) -> float:
    """计算两套 `DeckListSpec` 主牌的按张数加权 Jaccard 相似度

    Args:
        a: 构筑 A。
        b: 构筑 B。
        include_chosen_champion: 是否包含选定英雄组成 40 张主牌口径。

    Returns:
        区间 `[0.0, 1.0]` 内的加权 Jaccard 相似度。
    """
    return weighted_jaccard(
        a.main40_counts(include_chosen_champion=include_chosen_champion),
        b.main40_counts(include_chosen_champion=include_chosen_champion),
    )


class SynergySidecarTable:
    """`TCGSYN01` `.synergy.bin` 卡牌因果协同矩阵的只读加载器与构筑签名提取器"""

    def __init__(self, card_ids: Sequence[str], matrix: np.ndarray) -> None:
        """构造内存中的因果协同矩阵

        Args:
            card_ids: 与矩阵行列对齐的卡牌 ID 序列。
            matrix: 形状为 `[N, N]`、类型为 `uint16` 的有向协同位掩码矩阵。

        Raises:
            ValueError: 矩阵维度与 `card_ids` 长度不匹配。
        """
        arr = np.asarray(matrix, dtype=np.uint16)
        n = len(card_ids)
        if arr.shape != (n, n):
            raise ValueError(f"expected synergy matrix shape ({n}, {n}), got {arr.shape}")
        self.card_ids: tuple[str, ...] = tuple(card_ids)
        self.matrix: np.ndarray = arr
        self._id_to_idx: dict[str, int] = {cid: idx for idx, cid in enumerate(self.card_ids)}
        self._short_to_idx: dict[str, int] = {}
        short_counts: dict[str, int] = {}
        for idx, cid in enumerate(self.card_ids):
            short = cid.partition(":")[2] or cid
            short_counts[short] = short_counts.get(short, 0) + 1
            self._short_to_idx[short] = idx
        for short, cnt in short_counts.items():
            if cnt > 1:
                self._short_to_idx.pop(short, None)

    @classmethod
    def from_file(cls, path: str | Path) -> SynergySidecarTable:
        """从二进制 `.synergy.bin`（`TCGSYN01`）文件加载只读协同矩阵

        Args:
            path: `.synergy.bin` 文件路径。

        Returns:
            加载完成的 `SynergySidecarTable`。

        Raises:
            ValueError: 魔数、版本、头部元数据或负载字节数不符合 `TCGSYN01` 契约。
        """
        raw = Path(path).read_bytes()
        if len(raw) < 52 or raw[:8] != _SYNERGY_MAGIC:
            raise ValueError(f"invalid TCGSYN01 header in {path}")
        version = struct.unpack_from("<I", raw, 8)[0]
        if version != 1:
            raise ValueError(f"unsupported TCGSYN01 version: {version}")
        card_count, meta_len = struct.unpack_from("<II", raw, 44)
        meta_end = 52 + meta_len
        if meta_end > len(raw):
            raise ValueError(f"truncated TCGSYN01 metadata in {path}")
        meta = json.loads(raw[52:meta_end].decode("utf-8"))
        card_ids = meta.get("card_ids") or meta.get("cards")
        if not isinstance(card_ids, list) or len(card_ids) != card_count:
            raise ValueError(f"TCGSYN01 metadata card_ids mismatch: expected {card_count}")
        payload = raw[meta_end:]
        expected_bytes = card_count * card_count * 2
        if len(payload) != expected_bytes:
            raise ValueError(f"TCGSYN01 payload size mismatch: expected {expected_bytes}, got {len(payload)}")
        matrix = np.frombuffer(payload, dtype="<u2").reshape(card_count, card_count).copy()
        return cls(card_ids, matrix)

    def resolve_index(self, card_id: str) -> int | None:
        """将完整或无前缀卡牌 ID 映射为矩阵下标"""
        idx = self._id_to_idx.get(card_id)
        if idx is not None:
            return idx
        short = card_id.partition(":")[2] or card_id
        return self._short_to_idx.get(short)

    def deck_synergy_densities(self, counts: Mapping[str, int | float]) -> dict[str, float]:
        """计算单套构筑内部按张数加权的有向因果协同边密度

        Args:
            counts: 构筑主牌（及可选传奇/选定英雄）卡牌张数映射。

        Returns:
            包含 `triggers`、`enables`、`modifies`、`fetches`、`answers`、`specific`、`loop`、
            `suppresses` 与 `any` 密度的词典，各项范围在 `[0.0, 1.0]`。
        """
        bit_map = (
            ("triggers", SYN_BIT_TRIGGERS_FWD),
            ("enables", SYN_BIT_ENABLES_FWD),
            ("modifies", SYN_BIT_MODIFIES_FWD),
            ("fetches", SYN_BIT_FETCHES_FWD),
            ("answers", SYN_BIT_ANSWERS_FWD),
            ("specific", SYN_BIT_SPECIFIC),
            ("loop", SYN_BIT_LOOP),
            ("suppresses", SYN_BIT_SUPPRESSES_FWD),
        )
        matched: list[tuple[int, float]] = []
        for cid, cnt in counts.items():
            w = float(cnt)
            if w <= 0.0:
                continue
            idx = self.resolve_index(cid)
            if idx is not None:
                matched.append((idx, w))
        if not matched:
            return {name: 0.0 for name, _ in bit_map} | {"any": 0.0}

        indices = np.asarray([m[0] for m in matched], dtype=np.int64)
        weights = np.asarray([m[1] for m in matched], dtype=np.float64)
        sub = self.matrix[np.ix_(indices, indices)]
        pair_w = np.outer(weights, weights)
        # 对角线去除同一张实体与自身的无效配对：c*(c-1)。
        np.fill_diagonal(pair_w, np.maximum(0.0, weights * (weights - 1.0)))
        denom = float(pair_w.sum())
        if denom <= 0.0:
            return {name: 0.0 for name, _ in bit_map} | {"any": 0.0}

        out: dict[str, float] = {}
        for name, mask in bit_map:
            hit = (sub & mask) != 0
            out[name] = float(pair_w[hit].sum() / denom)
        out["any"] = float(pair_w[sub != 0].sum() / denom)
        return out


@dataclass(frozen=True)
class DeckFeatureBundle:
    """单套构筑的双尺度表征结果

    Attributes:
        deck_id: 构筑稳定标识。
        legend: 传奇卡牌 ID。
        main40_counts: 主牌（含选定英雄）计数映射。
        semantic_vec: L2 归一化后的语义与结构拼接均值向量。
        mech_vec: 固定 20 维曲线/机制/因果协同指纹向量（对应 `MECH_FEATURE_NAMES`）。
        matched_copy_ratio: 主牌中成功命中卡表特征的张数比例。
    """

    deck_id: str
    legend: str
    main40_counts: dict[str, int]
    semantic_vec: np.ndarray
    mech_vec: np.ndarray
    matched_copy_ratio: float


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32, copy=False)


def _hashed_card_vector(counts: Mapping[str, int], dim: int = 64) -> np.ndarray:
    """在缺少卡文/结构表时提供确定性的轻量哈希牌表向量回退"""
    vec = np.zeros(dim, dtype=np.float64)
    for cid, cnt in counts.items():
        if cnt <= 0:
            continue
        digest = hashlib.blake2b(cid.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        bucket = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[bucket] += sign * float(cnt)
    return _l2_normalize(vec.astype(np.float32))


class DualScaleDeckEmbedder:
    """双尺度构筑特征提取器：卡表张数 + 冻结 BGE-M3/64d 均值嵌入 + 20 维机制/协同指纹"""

    def __init__(
        self,
        *,
        card_ids: Sequence[str] | None = None,
        card_table: CardFeatureTable | None = None,
        synergy_table: SynergySidecarTable | None = None,
        struct_weight: float = 0.5,
    ) -> None:
        """初始化双尺度构筑特征提取器

        Args:
            card_ids: 与 `card_table` 对应的有序规则包卡牌 ID 列表。
            card_table: 可选的对齐冻结卡文嵌入与 64 维结构特征表。
            synergy_table: 可选的 `TCGSYN01` 因果协同矩阵。
            struct_weight: 拼接语义嵌入与 64 维结构嵌入时结构部分的 L2 缩放权重。

        Raises:
            ValueError: 传入了 `card_table` 却未提供匹配长度的 `card_ids`。
        """
        self.card_table = card_table
        self.synergy_table = synergy_table
        self.struct_weight = float(struct_weight)
        self._card_to_row: dict[str, int] = {}
        self._short_to_row: dict[str, int] = {}
        self._emb_np: np.ndarray | None = None
        self._struct_np: np.ndarray | None = None

        if card_table is not None:
            if card_ids is None or len(card_ids) != card_table.total_cards:
                raise ValueError("card_ids must be provided and match card_table.total_cards")
            self._emb_np = card_table.frozen_embeddings.detach().cpu().float().numpy()
            self._struct_np = card_table.struct_features.detach().cpu().float().numpy()
            short_counts: dict[str, int] = {}
            for idx, cid in enumerate(card_ids):
                row = idx + CARD_ID_OFFSET
                self._card_to_row[cid] = row
                short = cid.partition(":")[2] or cid
                short_counts[short] = short_counts.get(short, 0) + 1
                self._short_to_row[short] = row
            for short, cnt in short_counts.items():
                if cnt > 1:
                    self._short_to_row.pop(short, None)

    def _resolve_row(self, card_id: str) -> int | None:
        row = self._card_to_row.get(card_id)
        if row is not None:
            return row
        short = card_id.partition(":")[2] or card_id
        return self._short_to_row.get(short)

    def embed(self, deck: DeckListSpec, *, include_chosen_champion: bool = True) -> DeckFeatureBundle:
        """为单套构筑提取双尺度语义向量与 20 维机制/协同指纹

        Args:
            deck: 输入构筑规格。
            include_chosen_champion: 是否将选定英雄并入主牌 40 张统计。

        Returns:
            包含牌表计数、归一化语义向量与 20 维机制向量的 `DeckFeatureBundle`。
        """
        main40 = deck.main40_counts(include_chosen_champion=include_chosen_champion)
        total_copies = max(1, sum(main40.values()))
        mech = np.zeros(len(MECH_FEATURE_NAMES), dtype=np.float32)

        # 因果协同密度（允许纳入传奇与选定英雄，完整刻画传奇驱动的组合技环路）。
        syn_counts = dict(main40)
        if deck.legend:
            syn_counts[deck.legend] = syn_counts.get(deck.legend, 0) + 1
        if self.synergy_table is not None:
            syn = self.synergy_table.deck_synergy_densities(syn_counts)
            mech[14] = syn["triggers"]
            mech[15] = syn["enables"]
            mech[16] = syn["modifies"]
            mech[17] = syn["fetches"]
            mech[18] = syn["specific"]
            mech[19] = syn["loop"]

        if self._emb_np is None or self._struct_np is None:
            sem_vec = _hashed_card_vector(main40)
            return DeckFeatureBundle(
                deck_id=deck.deck_id,
                legend=deck.legend,
                main40_counts=main40,
                semantic_vec=sem_vec,
                mech_vec=mech,
                matched_copy_ratio=0.0,
            )

        rows: list[int] = []
        weights: list[float] = []
        matched_copies = 0
        for cid, cnt in main40.items():
            row = self._resolve_row(cid)
            if row is not None:
                rows.append(row)
                weights.append(float(cnt))
                matched_copies += cnt

        if not rows:
            sem_dim = self._emb_np.shape[1] + self._struct_np.shape[1]
            return DeckFeatureBundle(
                deck_id=deck.deck_id,
                legend=deck.legend,
                main40_counts=main40,
                semantic_vec=np.zeros(sem_dim, dtype=np.float32),
                mech_vec=mech,
                matched_copy_ratio=0.0,
            )

        row_idx = np.asarray(rows, dtype=np.int64)
        w_arr = np.asarray(weights, dtype=np.float64)
        w_norm = w_arr / max(float(w_arr.sum()), 1e-12)

        emb_mean = (self._emb_np[row_idx].astype(np.float64) * w_norm[:, None]).sum(axis=0)
        struct_rows = self._struct_np[row_idx].astype(np.float64)
        struct_mean = (struct_rows * w_norm[:, None]).sum(axis=0)

        emb_unit = _l2_normalize(emb_mean.astype(np.float32))
        struct_unit = _l2_normalize(struct_mean.astype(np.float32)) * self.struct_weight
        sem_vec = _l2_normalize(np.concatenate([emb_unit, struct_unit], axis=0))

        # 64 维结构特征列布局与 `tcg_ai/rust/src/env/pack_store.rs` 严格对齐。
        if struct_rows.shape[1] >= 64:
            energy = struct_rows[:, 1]
            e_mean = float((energy * w_norm).sum())
            e_var = float((((energy - e_mean) ** 2) * w_norm).sum())
            mech[0] = e_mean
            mech[1] = math.sqrt(max(0.0, e_var))
            mech[2] = float(struct_mean[2])
            mech[3] = float(struct_mean[3])
            mech[4] = float(struct_mean[16])
            mech[5] = float(struct_mean[17])
            mech[6] = float(struct_mean[18])
            mech[7] = float(struct_mean[58])
            mech[8] = float(struct_mean[59])
            mech[9] = float(struct_mean[60])
            mech[10] = float(struct_mean[61])
            mech[11] = float(struct_mean[62])
            kw_count = struct_rows[:, 23:58].sum(axis=1)
            mech[12] = float(min(1.0, (kw_count * w_norm).sum() / 4.0))
            dom_dist = np.maximum(0.0, struct_mean[4:10])
            dom_sum = float(dom_dist.sum())
            if dom_sum > 1e-12:
                p = dom_dist / dom_sum
                nz = p[p > 1e-12]
                mech[13] = float(-(nz * np.log(nz)).sum() / math.log(6.0))

        return DeckFeatureBundle(
            deck_id=deck.deck_id,
            legend=deck.legend,
            main40_counts=main40,
            semantic_vec=sem_vec,
            mech_vec=mech,
            matched_copy_ratio=float(matched_copies / total_copies),
        )


@dataclass(frozen=True)
class ArchetypeCluster:
    """构筑原型聚类结果

    Attributes:
        cluster_id: 聚类稳定标识。
        member_deck_ids: 簇内所有构筑 ID（按字典序稳定排列）。
        medoid_deck_id: 簇内平均主牌加权 Jaccard 最高的代表构筑 ID。
        centroid_counts: 簇内主牌每张卡的平均投入张数映射。
        mean_intra_wjac: 簇内成员两两主牌加权 Jaccard 均值（单成员簇为 `1.0`）。
    """

    cluster_id: str
    member_deck_ids: tuple[str, ...]
    medoid_deck_id: str
    centroid_counts: dict[str, float]
    mean_intra_wjac: float


def _summarize_cluster(
    cluster_id: str,
    members: Sequence[tuple[str, Mapping[str, int]]],
) -> ArchetypeCluster:
    ordered = sorted(members, key=lambda item: item[0])
    n = len(ordered)
    all_cards: set[str] = set()
    for _, cnts in ordered:
        all_cards.update(cnts.keys())
    centroid = {cid: sum(cnts.get(cid, 0) for _, cnts in ordered) / float(n) for cid in sorted(all_cards)}

    if n == 1:
        return ArchetypeCluster(
            cluster_id=cluster_id,
            member_deck_ids=(ordered[0][0],),
            medoid_deck_id=ordered[0][0],
            centroid_counts=centroid,
            mean_intra_wjac=1.0,
        )

    sim = np.ones((n, n), dtype=np.float64)
    pair_sum = 0.0
    pair_cnt = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = weighted_jaccard(ordered[i][1], ordered[j][1])
            sim[i, j] = sim[j, i] = s
            pair_sum += s
            pair_cnt += 1
    mean_scores = (sim.sum(axis=1) - 1.0) / float(n - 1)
    medoid_idx = int(np.argmax(mean_scores))
    return ArchetypeCluster(
        cluster_id=cluster_id,
        member_deck_ids=tuple(did for did, _ in ordered),
        medoid_deck_id=ordered[medoid_idx][0],
        centroid_counts=centroid,
        mean_intra_wjac=float(pair_sum / max(pair_cnt, 1)),
    )


def cluster_decks_by_overlap(
    decks: Sequence[DeckListSpec],
    *,
    max_distance: float = 0.45,
    include_chosen_champion: bool = True,
) -> list[ArchetypeCluster]:
    """按主牌加权 Jaccard 距离（`1 - wJac`）执行确定性平均连锁（UPGMA）构筑原型聚类

    经验阈值 `max_distance=0.45`（即簇间平均 `wJac >= 0.55`）可将同传奇同核心的微调构筑归为同一原型，
    同时把同传奇不同思路构筑（如布达佩斯凯南与马尼拉凯南 `wJac=0.238`）稳定拆分。

    Args:
        decks: 待聚类的构筑列表。
        max_distance: 簇间平均距离合并上限，取值 `(0.0, 1.0]`。
        include_chosen_champion: 是否按 40 张含选定英雄口径计算主牌重合度。

    Returns:
        按成员规模降序、中心构筑 ID 升序排列的 `ArchetypeCluster` 列表。

    Raises:
        ValueError: `max_distance` 超出 `(0.0, 1.0]`。
    """
    if not 0.0 < max_distance <= 1.0:
        raise ValueError(f"max_distance must lie in (0, 1], got {max_distance}")
    if not decks:
        return []

    ordered = sorted(decks, key=lambda d: d.deck_id)
    counts_list = [d.main40_counts(include_chosen_champion=include_chosen_champion) for d in ordered]
    n = len(ordered)
    dist_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d_ij = 1.0 - weighted_jaccard(counts_list[i], counts_list[j])
            dist_mat[i, j] = dist_mat[j, i] = d_ij

    active: list[list[int]] = [[i] for i in range(n)]
    while len(active) > 1:
        best_dist = float("inf")
        best_pair: tuple[int, int] | None = None
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                sub = dist_mat[np.ix_(active[i], active[j])]
                avg_d = float(sub.mean())
                if avg_d < best_dist - 1e-12:
                    best_dist = avg_d
                    best_pair = (i, j)
        if best_pair is None or best_dist > max_distance:
            break
        i, j = best_pair
        active[i] = sorted(active[i] + active[j])
        active.pop(j)

    raw_clusters = [
        _summarize_cluster(
            f"overlap-{idx:02d}",
            [(ordered[m].deck_id, counts_list[m]) for m in members],
        )
        for idx, members in enumerate(active)
    ]
    raw_clusters.sort(key=lambda c: (-len(c.member_deck_ids), c.medoid_deck_id))
    return [
        ArchetypeCluster(
            cluster_id=f"overlap-{idx:02d}",
            member_deck_ids=c.member_deck_ids,
            medoid_deck_id=c.medoid_deck_id,
            centroid_counts=c.centroid_counts,
            mean_intra_wjac=c.mean_intra_wjac,
        )
        for idx, c in enumerate(raw_clusters)
    ]


def cluster_decks_by_mechanics(
    bundles: Sequence[DeckFeatureBundle],
    *,
    n_clusters: int = 4,
    max_iter: int = 50,
    seed: int = 42,
) -> list[ArchetypeCluster]:
    """在标准化后的 20 维机制与因果协同空间执行确定性 K-Means++ 宏观原型聚类

    Args:
        bundles: `DualScaleDeckEmbedder.embed` 输出的构筑表征列表。
        n_clusters: 目标簇数（自动截断为不超过构筑总数）。
        max_iter: K-Means 最大迭代轮次。
        seed: 确定性初始化随机种子。

    Returns:
        按成员规模降序排列的 `ArchetypeCluster` 列表。

    Raises:
        ValueError: `n_clusters < 1` 或 `max_iter < 1`。
    """
    if n_clusters < 1 or max_iter < 1:
        raise ValueError("n_clusters and max_iter must be positive")
    if not bundles:
        return []

    ordered = sorted(bundles, key=lambda b: b.deck_id)
    k = min(n_clusters, len(ordered))
    mat = np.stack([b.mech_vec.astype(np.float64) for b in ordered], axis=0)
    mean = mat.mean(axis=0, keepdims=True)
    std = mat.std(axis=0, keepdims=True)
    std = np.where(std > 1e-8, std, 1.0)
    x = (mat - mean) / std

    rng = np.random.default_rng(seed)
    centers = np.empty((k, x.shape[1]), dtype=np.float64)
    first_idx = int(rng.integers(0, len(ordered)))
    centers[0] = x[first_idx]
    for c_idx in range(1, k):
        dists = np.min(((x[:, None, :] - centers[None, :c_idx, :]) ** 2).sum(axis=2), axis=1)
        total = float(dists.sum())
        if total <= 1e-12:
            pick = c_idx % len(ordered)
        else:
            probs = dists / total
            pick = int(rng.choice(len(ordered), p=probs))
        centers[c_idx] = x[pick]

    labels = np.zeros(len(ordered), dtype=np.int64)
    for _ in range(max_iter):
        d2 = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_idx in range(k):
            mask = labels == c_idx
            if np.any(mask):
                centers[c_idx] = x[mask].mean(axis=0)

    groups: dict[int, list[tuple[str, Mapping[str, int]]]] = {}
    for b, lbl in zip(ordered, labels.tolist(), strict=True):
        groups.setdefault(lbl, []).append((b.deck_id, b.main40_counts))
    raw_clusters = [_summarize_cluster(f"mech-{lbl:02d}", mem) for lbl, mem in groups.items()]
    raw_clusters.sort(key=lambda c: (-len(c.member_deck_ids), c.medoid_deck_id))
    return [
        ArchetypeCluster(
            cluster_id=f"mech-{idx:02d}",
            member_deck_ids=c.member_deck_ids,
            medoid_deck_id=c.medoid_deck_id,
            centroid_counts=c.centroid_counts,
            mean_intra_wjac=c.mean_intra_wjac,
        )
        for idx, c in enumerate(raw_clusters)
    ]


@dataclass(frozen=True)
class ArchetypeExpert:
    """绑定构筑原型集合的单个 LoRA 专精专家

    Attributes:
        expert_id: 专家稳定标识。
        prototype_decks: 代表该原型的参考牌表元组（可为单套主牌或簇内多套牌表）。
        adapter_state: CPU 连续 FP32 适配张量字典（格式同 `lora.adapter_state_dict`）。
        base_sha256: 可选绑定的冻结母本权重 SHA-256。
        centroid_counts: 自动由 `prototype_decks` 聚合出的主牌平均计数。
    """

    expert_id: str
    prototype_decks: tuple[DeckListSpec, ...]
    adapter_state: dict[str, Tensor]
    base_sha256: str | None = None
    centroid_counts: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.expert_id.strip():
            raise ValueError("expert_id must be non-empty")
        if not self.prototype_decks:
            raise ValueError(f"expert {self.expert_id!r} requires at least one prototype deck")
        if not self.adapter_state:
            raise ValueError(f"expert {self.expert_id!r} requires non-empty adapter_state")
        clean_state = {
            k: v.detach().to(device="cpu", dtype=torch.float32, copy=True).contiguous()
            for k, v in self.adapter_state.items()
        }
        for key, tensor in clean_state.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"non-finite tensor in expert {self.expert_id!r}: {key}")
        object.__setattr__(self, "adapter_state", clean_state)
        if not self.centroid_counts:
            n = float(len(self.prototype_decks))
            all_cards: set[str] = set()
            m_list = [d.main40_counts() for d in self.prototype_decks]
            for cnts in m_list:
                all_cards.update(cnts.keys())
            centroid = {cid: sum(cnts.get(cid, 0) for cnts in m_list) / n for cid in sorted(all_cards)}
            object.__setattr__(self, "centroid_counts", centroid)

    @classmethod
    def from_adapted_model(
        cls,
        expert_id: str,
        adapted_model: V4Model,
        prototype_decks: Sequence[DeckListSpec],
        *,
        base_sha256: str | None = None,
    ) -> ArchetypeExpert:
        """从已注入 LoRA 的 `V4Model` 提取专家快照

        Args:
            expert_id: 专家标识。
            adapted_model: 已注入 LoRA 旁路的公开模型。
            prototype_decks: 该专家覆盖的原型构筑列表。
            base_sha256: 可选母本 SHA-256。

        Returns:
            构建完成的 `ArchetypeExpert`。
        """
        return cls(
            expert_id=expert_id,
            prototype_decks=tuple(prototype_decks),
            adapter_state=lora.adapter_state_dict(adapted_model),
            base_sha256=base_sha256.lower() if base_sha256 is not None else None,
        )

    @classmethod
    def from_adapter_file(
        cls,
        expert_id: str,
        path: str | Path,
        prototype_decks: Sequence[DeckListSpec],
        *,
        expected_base_sha256: str | None = None,
    ) -> ArchetypeExpert:
        """从 `lora.save_adapter` 导出的 `.safetensors` 文件加载专家

        Args:
            expert_id: 专家标识。
            path: 适配器 `.safetensors` 文件路径。
            prototype_decks: 该专家覆盖的原型构筑列表。
            expected_base_sha256: 可选强校验母本 SHA-256。

        Returns:
            构建完成的 `ArchetypeExpert`。

        Raises:
            ValueError: 适配器格式、网络类型或母本 SHA-256 校验不通过。
        """
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            meta = dict(reader.metadata() or {})
            if meta.get("format") != lora.ADAPTER_FORMAT:
                raise ValueError(f"unsupported adapter format: {meta.get('format')!r}")
            if meta.get("network") != "V4Model":
                raise ValueError(f"expected V4Model adapter, got {meta.get('network')!r}")
            file_base_sha = (meta.get("base_sha256") or "").lower()
            if expected_base_sha256 is not None and file_base_sha != expected_base_sha256.lower():
                raise ValueError(
                    f"adapter base_sha256 mismatch for {expert_id!r}: "
                    f"expected {expected_base_sha256.lower()}, got {file_base_sha}"
                )
            state = {key: reader.get_tensor(key) for key in reader.keys()}
        return cls(
            expert_id=expert_id,
            prototype_decks=tuple(prototype_decks),
            adapter_state=state,
            base_sha256=file_base_sha or None,
        )


@dataclass(frozen=True)
class RoutingDecision:
    """单个构筑的置信门控软路由结果

    Attributes:
        deck_id: 查询构筑 ID。
        alpha_0: 生效后的零专家（通用主网）权重；触发 OOD 安全回退时为 `1.0`。
        raw_alpha_0: 未做 OOD 硬截断前的平滑门控零专家权重。
        expert_weights: 生效后的各专精专家权重映射（总和为 `1.0 - alpha_0`）。
        similarities: 查询构筑对各专家的复合相似度 `s_k`。
        wjac_scores: 查询构筑对各专家的主牌最大/质心加权 Jaccard。
        fallback_to_base: 是否因远距离 OOD 触发纯通用主网安全回退。
        exact_snap_expert_id: 命中精确单专家对齐时的专家 ID，否则为 `None`。
    """

    deck_id: str
    alpha_0: float
    raw_alpha_0: float
    expert_weights: dict[str, float]
    similarities: dict[str, float]
    wjac_scores: dict[str, float]
    fallback_to_base: bool
    exact_snap_expert_id: str | None = None


def _cosine_nonneg(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(max(0.0, min(1.0, float(np.dot(a, b)) / (na * nb))))


def _mech_rbf_similarity(a: np.ndarray, b: np.ndarray, *, gamma: float = 2.5) -> float:
    if float(np.linalg.norm(a)) <= 1e-12 and float(np.linalg.norm(b)) <= 1e-12:
        return 0.0
    d2 = float(np.sum((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float(math.exp(-gamma * d2))


def _split_adapter_keys(state: Mapping[str, Tensor]) -> tuple[set[str], set[str]]:
    """区分适配器字典中的 LoRA 线性层前缀与全量替换参数键（reranker / syn_*）"""
    lora_layers: set[str] = set()
    full_params: set[str] = set()
    for key in state:
        if key.endswith(".lora_a"):
            lora_layers.add(key[: -len(".lora_a")])
        elif key.endswith(".lora_b"):
            lora_layers.add(key[: -len(".lora_b")])
        else:
            full_params.add(key)
    for layer_name in lora_layers:
        if f"{layer_name}.lora_a" not in state or f"{layer_name}.lora_b" not in state:
            raise ValueError(f"incomplete LoRA pair for layer: {layer_name}")
    return lora_layers, full_params


class ArchetypeLoRASoupRouter:
    """双阶段置信门控 LoRA Soup 软路由器与一次性参数空间合并器

    路由机制：
    1. 计算查询构筑 $D$ 与各原型专家 $k$ 的复合相似度 $s_k(D) \\in [0, 1]$，融合主牌加权 Jaccard、
       冻结卡文/结构语义余弦与 20 维机制/协同 RBF 相似度，并对低牌表重合（`wJac < wjac_floor`）
       施加平滑门控衰减，防止不同卡牌池误激活；
    2. 阶段一按温度 `select_temperature` 计算专家内部分布 $q_k = \\text{softmax}(s_k / T_{\\text{sel}})$；
    3. 阶段二按最大相似度 $s_{\\max}$ 与 OOD 门限 `tau_ood` 计算与专家总数 $K$ 无关的置信门控
       $\\alpha_0 = 1 - \\sigma((s_{\\max} - \\tau_{\\text{ood}}) / T_{\\text{gate}})$；
       当 `raw_alpha_0 >= ood_fallback_alpha0`（默认 `0.90`）时安全回退至纯通用主网（零负迁移）；
       当唯一专家命中精确牌表匹配时自动满权重对齐（与 `lora.merged_copy` 逐位一致）；
    4. 一次性在 FP32 合并为普通公开 `V4Model`（不含 `_LoraLinear`），对局推理零额外开销。
    """

    def __init__(
        self,
        experts: Sequence[ArchetypeExpert],
        *,
        embedder: DualScaleDeckEmbedder | None = None,
        w_jaccard: float = 0.65,
        w_semantic: float = 0.20,
        w_mechanics: float = 0.15,
        wjac_floor: float = 0.35,
        tau_ood: float = 0.50,
        gate_temperature: float = 0.07,
        select_temperature: float = 0.08,
        ood_fallback_alpha0: float = 0.90,
        exact_match_threshold: float = 0.999,
        snap_exact_match: bool = True,
    ) -> None:
        """初始化原型 LoRA Soup 路由器

        Args:
            experts: 已注册的原型专家序列。
            embedder: 可选的双尺度构筑特征提取器；缺省时仅使用加权 Jaccard 与哈希语义回退。
            w_jaccard: 复合相似度中主牌加权 Jaccard 的权重。
            w_semantic: 复合相似度中语义/结构余弦的权重。
            w_mechanics: 复合相似度中 20 维机制/协同相似度的权重。
            wjac_floor: 对语义/机制分项施加线性衰减的最小重合门槛。
            tau_ood: 零专家置信门控中点阈值。
            gate_temperature: 零专家门控 Sigmoid 温度。
            select_temperature: 专家间 Softmax 选择温度。
            ood_fallback_alpha0: `raw_alpha_0` 达到此阈值时强制硬回退至纯通用主网（默认 `0.90`）。
            exact_match_threshold: 触发唯一专家满权重对齐的相似度阈值。
            snap_exact_match: 是否在精确命中单一原型时令该专家权重对齐为 `1.0`。

        Raises:
            ValueError: 专家 ID 重复、权重和不为正、母本摘要冲突或温度参数非正。
        """
        if gate_temperature <= 0.0 or select_temperature <= 0.0:
            raise ValueError("temperatures must be positive")
        if w_jaccard < 0.0 or w_semantic < 0.0 or w_mechanics < 0.0 or (w_jaccard + w_semantic + w_mechanics) <= 0.0:
            raise ValueError("similarity weights must be nonnegative and sum to a positive value")
        if not 0.0 <= ood_fallback_alpha0 <= 1.0:
            raise ValueError("ood_fallback_alpha0 must lie in [0, 1]")

        total_w = w_jaccard + w_semantic + w_mechanics
        self.w_jaccard = w_jaccard / total_w
        self.w_semantic = w_semantic / total_w
        self.w_mechanics = w_mechanics / total_w
        self.wjac_floor = max(1e-6, float(wjac_floor))
        self.tau_ood = float(tau_ood)
        self.gate_temperature = float(gate_temperature)
        self.select_temperature = float(select_temperature)
        self.ood_fallback_alpha0 = float(ood_fallback_alpha0)
        self.exact_match_threshold = float(exact_match_threshold)
        self.snap_exact_match = bool(snap_exact_match)
        self.embedder = embedder

        self._experts: dict[str, ArchetypeExpert] = {}
        self._expert_order: list[str] = []
        self._lora_layers: set[str] = set()
        self._full_params: set[str] = set()
        self._sem_centroids: dict[str, np.ndarray] = {}
        self._mech_centroids: dict[str, np.ndarray] = {}

        base_shas: set[str] = set()
        for exp in experts:
            if exp.expert_id in self._experts:
                raise ValueError(f"duplicate expert_id: {exp.expert_id!r}")
            lora_l, full_p = _split_adapter_keys(exp.adapter_state)
            self._experts[exp.expert_id] = exp
            self._expert_order.append(exp.expert_id)
            self._lora_layers.update(lora_l)
            self._full_params.update(full_p)
            if exp.base_sha256 is not None:
                base_shas.add(exp.base_sha256)
            if embedder is not None:
                bundles = [embedder.embed(d) for d in exp.prototype_decks]
                sem_mean = np.mean(np.stack([b.semantic_vec for b in bundles], axis=0), axis=0)
                mech_mean = np.mean(np.stack([b.mech_vec for b in bundles], axis=0), axis=0)
                self._sem_centroids[exp.expert_id] = _l2_normalize(sem_mean)
                self._mech_centroids[exp.expert_id] = mech_mean.astype(np.float32)

        if len(base_shas) > 1:
            raise ValueError(f"experts bind to inconsistent base_sha256 values: {sorted(base_shas)}")
        self.base_sha256: str | None = next(iter(base_shas), None)

    @property
    def expert_ids(self) -> tuple[str, ...]:
        """返回已注册专家的有序 ID 元组"""
        return tuple(self._expert_order)

    def _deck_similarity(
        self,
        deck: DeckListSpec,
        query_bundle: DeckFeatureBundle | None,
        expert: ArchetypeExpert,
    ) -> tuple[float, float]:
        q_counts = deck.main40_counts()
        proto_max_wjac = max(weighted_jaccard(q_counts, proto.main40_counts()) for proto in expert.prototype_decks)
        centroid_wjac = weighted_jaccard(q_counts, expert.centroid_counts)
        wjac = max(proto_max_wjac, centroid_wjac)

        if self.embedder is None or query_bundle is None or expert.expert_id not in self._sem_centroids:
            return wjac, wjac

        sem_sim = _cosine_nonneg(query_bundle.semantic_vec, self._sem_centroids[expert.expert_id])
        mech_sim = _mech_rbf_similarity(query_bundle.mech_vec, self._mech_centroids[expert.expert_id])
        # 当主牌张数重合低于 wjac_floor 时平滑抑制语义/机制分项，杜绝未见传奇跨牌池误激活。
        overlap_gate = min(1.0, wjac / self.wjac_floor)
        non_jac_total = self.w_semantic + self.w_mechanics
        if non_jac_total <= 1e-12:
            return wjac, wjac
        aux_sim = (self.w_semantic * sem_sim + self.w_mechanics * mech_sim) / non_jac_total
        composite = self.w_jaccard * wjac + non_jac_total * overlap_gate * aux_sim
        return float(max(0.0, min(1.0, composite))), float(wjac)

    def route(self, deck: DeckListSpec) -> RoutingDecision:
        """为目标构筑计算置信门控 LoRA Soup 路由权重

        Args:
            deck: 待路由的任意构筑（支持微调牌表与未见传奇 OOD 构筑）。

        Returns:
            包含 `alpha_0`、`expert_weights` 与相似度诊断的 `RoutingDecision`。
        """
        if not self._expert_order:
            return RoutingDecision(
                deck_id=deck.deck_id,
                alpha_0=1.0,
                raw_alpha_0=1.0,
                expert_weights={},
                similarities={},
                wjac_scores={},
                fallback_to_base=True,
            )

        q_bundle = self.embedder.embed(deck) if self.embedder is not None else None
        sims: dict[str, float] = {}
        wjacs: dict[str, float] = {}
        for eid in self._expert_order:
            s_k, w_k = self._deck_similarity(deck, q_bundle, self._experts[eid])
            sims[eid] = s_k
            wjacs[eid] = w_k

        sim_vals = np.asarray([sims[eid] for eid in self._expert_order], dtype=np.float64)
        s_max = float(sim_vals.max())
        logit = (s_max - self.tau_ood) / self.gate_temperature
        conf = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))
        raw_alpha_0 = float(1.0 - conf)

        # 精确命中单一原型时满权重对齐，保证与单 LoRA 合并逐位一致。
        if self.snap_exact_match:
            exact_hits = [
                eid
                for eid in self._expert_order
                if sims[eid] >= self.exact_match_threshold and wjacs[eid] >= self.exact_match_threshold
            ]
            if len(exact_hits) == 1:
                winner = exact_hits[0]
                return RoutingDecision(
                    deck_id=deck.deck_id,
                    alpha_0=0.0,
                    raw_alpha_0=raw_alpha_0,
                    expert_weights={eid: (1.0 if eid == winner else 0.0) for eid in self._expert_order},
                    similarities=sims,
                    wjac_scores=wjacs,
                    fallback_to_base=False,
                    exact_snap_expert_id=winner,
                )

        # 远距离 OOD 构筑直接安全回退至通用主网，消除负迁移。
        if raw_alpha_0 >= self.ood_fallback_alpha0:
            return RoutingDecision(
                deck_id=deck.deck_id,
                alpha_0=1.0,
                raw_alpha_0=raw_alpha_0,
                expert_weights={eid: 0.0 for eid in self._expert_order},
                similarities=sims,
                wjac_scores=wjacs,
                fallback_to_base=True,
            )

        scaled = (sim_vals - s_max) / self.select_temperature
        exp_v = np.exp(np.clip(scaled, -60.0, 0.0))
        q = exp_v / float(exp_v.sum())
        weights = {eid: float(conf * q[idx]) for idx, eid in enumerate(self._expert_order)}
        return RoutingDecision(
            deck_id=deck.deck_id,
            alpha_0=raw_alpha_0,
            raw_alpha_0=raw_alpha_0,
            expert_weights=weights,
            similarities=sims,
            wjac_scores=wjacs,
            fallback_to_base=False,
        )

    @torch.no_grad()
    def merge_into_plain(
        self,
        plain_model: V4Model,
        base_state: Mapping[str, Tensor],
        decision: RoutingDecision,
    ) -> V4Model:
        """在 FP32 精度将路由权重一次性合并至常规 `V4Model`（不含 `_LoraLinear`）

        当连续切换多套构筑（含回退至 OOD 构筑）时，所有受管线性层与全量替换子头均从 `base_state`
        精确重算，确保零历史残留且推理零额外开销。

        Args:
            plain_model: 目标常规公开 `V4Model`（不可含 `_LoraLinear`）。
            base_state: 通用母本的原始 `state_dict`（CPU 或同设备均可）。
            decision: `route()` 返回的路由决策。

        Returns:
            原地刷新权重后的 `plain_model`。

        Raises:
            ValueError: 目标模型含 LoRA 包装、权重键/形状不匹配或出现非有限值。
        """
        if lora.has_lora_adapters(plain_model):
            raise ValueError("plain_model must not contain _LoraLinear modules")

        active: list[tuple[ArchetypeExpert, float]] = [
            (self._experts[eid], float(w))
            for eid, w in decision.expert_weights.items()
            if float(w) > 0.0 and eid in self._experts
        ]
        exact_single = len(active) == 1 and abs(active[0][1] - 1.0) <= 1e-12 and abs(decision.alpha_0) <= 1e-12

        # 1. 合并所有受管 LoRA 线性投影层：W_eff = W_0 + sum_k alpha_k * (B_k @ A_k)。
        for layer_name in sorted(self._lora_layers):
            dst_mod = plain_model.get_submodule(layer_name)
            if type(dst_mod) is not nn.Linear:
                raise ValueError(f"expected plain nn.Linear at {layer_name}")
            w_key = f"{layer_name}.weight"
            if w_key not in base_state:
                raise ValueError(f"missing base weight key: {w_key}")
            device = dst_mod.weight.device
            base_w = base_state[w_key].detach().to(device=device, dtype=torch.float32)
            if base_w.shape != dst_mod.weight.shape:
                raise ValueError(f"shape mismatch at {w_key}")

            with torch.amp.autocast(device.type, enabled=False):
                a_key = f"{layer_name}.lora_a"
                b_key = f"{layer_name}.lora_b"
                if not active:
                    eff = base_w
                elif exact_single:
                    exp = active[0][0]
                    if a_key in exp.adapter_state and b_key in exp.adapter_state:
                        a = exp.adapter_state[a_key].to(device=device, dtype=torch.float32)
                        b = exp.adapter_state[b_key].to(device=device, dtype=torch.float32)
                        eff = base_w + b @ a
                    else:
                        eff = base_w
                else:
                    delta = torch.zeros_like(base_w, dtype=torch.float32)
                    for exp, weight in active:
                        if a_key in exp.adapter_state and b_key in exp.adapter_state:
                            a = exp.adapter_state[a_key].to(device=device, dtype=torch.float32)
                            b = exp.adapter_state[b_key].to(device=device, dtype=torch.float32)
                            delta.add_(b @ a, alpha=weight)
                    eff = base_w + delta

            if not torch.isfinite(eff).all():
                raise ValueError(f"non-finite merged weight at {w_key}")
            dst_mod.weight.copy_(eff)

        # 2. 合并全量替换参数（如 `decoder.reranker.*` 与可选 `syn_*`）：W_eff = a0*W_0 + sum_k ak*W_k。
        named_params = dict(plain_model.named_parameters())
        for param_name in sorted(self._full_params):
            if param_name not in named_params or param_name not in base_state:
                raise ValueError(f"missing full-replaced parameter in plain_model/base_state: {param_name}")
            dst_param = named_params[param_name]
            device = dst_param.device
            base_p = base_state[param_name].detach().to(device=device, dtype=torch.float32)
            if base_p.shape != dst_param.shape:
                raise ValueError(f"shape mismatch at {param_name}")

            with torch.amp.autocast(device.type, enabled=False):
                if not active:
                    eff = base_p
                elif exact_single:
                    src = active[0][0].adapter_state.get(param_name)
                    eff = base_p if src is None else src.to(device=device, dtype=torch.float32)
                else:
                    eff = base_p * float(decision.alpha_0)
                    for exp, weight in active:
                        src = exp.adapter_state.get(param_name)
                        term = base_p if src is None else src.to(device=device, dtype=torch.float32)
                        eff.add_(term, alpha=weight)

            if not torch.isfinite(eff).all():
                raise ValueError(f"non-finite merged parameter at {param_name}")
            dst_param.copy_(eff)

        return plain_model

    @torch.no_grad()
    def build_merged_model(self, base_model: V4Model, deck: DeckListSpec) -> tuple[V4Model, RoutingDecision]:
        """在不修改 `base_model` 的前提下，为指定构筑构建一次性合并后的冻结推理副本

        Args:
            base_model: 未注入 LoRA 的通用公开主网。
            deck: 目标对局构筑。

        Returns:
            `(merged_model, decision)` 二元组，其中 `merged_model` 为独立评估态常规 `V4Model`。
        """
        if lora.has_lora_adapters(base_model):
            raise ValueError("base_model must be a plain unadapted V4Model")
        decision = self.route(deck)
        merged = copy.deepcopy(base_model).requires_grad_(False).eval()
        if decision.fallback_to_base:
            return merged, decision
        base_state = {k: v.detach() for k, v in base_model.state_dict().items()}
        self.merge_into_plain(merged, base_state, decision)
        return merged, decision

    @torch.no_grad()
    def merge_explicit_weights(
        self,
        base_model: V4Model,
        expert_weights: Mapping[str, float],
        *,
        deck_id: str = "explicit",
    ) -> V4Model:
        """按显式指定的专家权重（自动补齐 `alpha_0 = 1 - sum(w)`）构造一次性合并推理副本

        Args:
            base_model: 通用公开主网。
            expert_weights: 专家 ID 到非负权重的映射，权重和不得超过 `1.0`。
            deck_id: 记录在路由决策中的构筑标识。

        Returns:
            合并后的独立冻结 `V4Model`。

        Raises:
            ValueError: 存在未知专家、负权重或权重和大于 `1.0`。
        """
        cleaned: dict[str, float] = {}
        total = 0.0
        for eid, w in expert_weights.items():
            if eid not in self._experts:
                raise ValueError(f"unknown expert_id: {eid!r}")
            wf = float(w)
            if wf < 0.0:
                raise ValueError(f"negative expert weight for {eid!r}: {wf}")
            cleaned[eid] = wf
            total += wf
        if total > 1.0 + 1e-9:
            raise ValueError(f"sum of expert_weights cannot exceed 1.0, got {total}")
        alpha_0 = max(0.0, 1.0 - total)
        decision = RoutingDecision(
            deck_id=deck_id,
            alpha_0=alpha_0,
            raw_alpha_0=alpha_0,
            expert_weights={eid: cleaned.get(eid, 0.0) for eid in self._expert_order},
            similarities={},
            wjac_scores={},
            fallback_to_base=(total <= 0.0),
        )
        merged = copy.deepcopy(base_model).requires_grad_(False).eval()
        base_state = {k: v.detach() for k, v in base_model.state_dict().items()}
        self.merge_into_plain(merged, base_state, decision)
        return merged


class PilotBiasRiskTier(StrEnum):
    """构筑评估中由 AI 操作短板引起的偏差风险等级"""

    LOW = "low"
    """低操作偏差风险：通用主网初筛结果可直接采信。"""

    MEDIUM = "medium"
    """中操作偏差风险：建议叠加路由 LoRA Soup 或短程搜索标定。"""

    HIGH = "high"
    """高操作偏差风险：禁止仅凭冻结通用主网淘汰该构筑，须先触发 TTA 快适或搜索标定。"""


@dataclass(frozen=True)
class PilotBiasRiskReport:
    """单套候选构筑的零 GPU 操作偏差风险评分报告

    Attributes:
        deck_id: 候选构筑 ID。
        risk_score: 区间 `[0.0, 1.0]` 的综合偏差风险分。
        tier: 风险保护分档（`LOW` / `MEDIUM` / `HIGH`）。
        unseen_copy_ratio: 主牌中训练集未见卡牌的张数占比。
        nearest_wjac: 与训练集最近邻构筑的主牌加权 Jaccard。
        nearest_training_deck_id: 训练集最近邻构筑 ID。
        synergy_complexity: 归一化组合技与反应复杂度（`syn_enables`、`syn_loop`、`reaction_ratio`）。
        recommended_action: 建议采用的去混淆评测动作。
    """

    deck_id: str
    risk_score: float
    tier: PilotBiasRiskTier
    unseen_copy_ratio: float
    nearest_wjac: float
    nearest_training_deck_id: str | None
    synergy_complexity: float
    recommended_action: str


class PilotBiasRiskScorer:
    """零 GPU 操作偏差风险评分器（识别冻结通用主网易低估的高风险构筑）

    权重与阈值依据 V7 36 套赛事构筑 + 94 套 OOD 构筑实证回归标定：
    未见牌张数占比（$r=-0.72$）、牌表新颖度（$1 - \\text{NN}_{\\text{wJac}}$）及协同/反应复杂度
    （`syn_enables` $r=-0.57$、`syn_loop` $r=-0.45$、`reaction` $r=-0.39$）。
    """

    def __init__(
        self,
        training_decks: Sequence[DeckListSpec],
        *,
        embedder: DualScaleDeckEmbedder | None = None,
        known_card_ids: Sequence[str] | None = None,
        medium_threshold: float = 0.25,
        high_threshold: float = 0.55,
        high_unseen_override: float = 0.35,
        high_distance_override: float = 0.75,
    ) -> None:
        """初始化操作偏差风险评分器

        Args:
            training_decks: 通用主网训练期已充分覆盖的参考构筑集合（如 36 套赛事构筑）。
            embedder: 可选的双尺度特征提取器，用于计算协同与反应复杂度。
            known_card_ids: 可选显式覆盖已见卡牌集合；缺省时由 `training_decks` 聚合。
            medium_threshold: 触发 `MEDIUM` 风险档的综合分阈值。
            high_threshold: 触发 `HIGH` 风险档的综合分阈值。
            high_unseen_override: 未见牌占比达到该阈值时直接升级为 `HIGH`。
            high_distance_override: 最近邻牌表距离 `1 - wJac` 达到该阈值时直接升级为 `HIGH`。
        """
        self.training_decks = tuple(training_decks)
        self.embedder = embedder
        self.medium_threshold = float(medium_threshold)
        self.high_threshold = float(high_threshold)
        self.high_unseen_override = float(high_unseen_override)
        self.high_distance_override = float(high_distance_override)

        if known_card_ids is not None:
            self.known_cards: frozenset[str] = frozenset(known_card_ids)
        else:
            cards: set[str] = set()
            for deck in self.training_decks:
                if deck.legend:
                    cards.add(deck.legend)
                cards.update(deck.main40_counts().keys())
            self.known_cards = frozenset(cards)

    def _synergy_complexity(self, deck: DeckListSpec) -> float:
        if self.embedder is None:
            return 0.0
        mech = self.embedder.embed(deck).mech_vec
        # 索引与 MECH_FEATURE_NAMES 对齐：7=reaction_ratio, 15=syn_enables, 18=syn_specific, 19=syn_loop。
        react = min(1.0, float(mech[7]) / 0.35)
        enab = min(1.0, float(mech[15]) / 0.25)
        spec = min(1.0, float(mech[18]) / 0.20)
        loop = min(1.0, float(mech[19]) / 0.10)
        return float(max(0.0, min(1.0, 0.35 * enab + 0.25 * loop + 0.20 * spec + 0.20 * react)))

    def score(self, deck: DeckListSpec) -> PilotBiasRiskReport:
        """评估候选构筑被冻结通用主网错误低估的操作偏差风险

        Args:
            deck: 待评估的候选构筑。

        Returns:
            包含风险分、保护分档与建议动作的 `PilotBiasRiskReport`。
        """
        counts = deck.main40_counts()
        total = max(1, sum(counts.values()))
        unseen_copies = sum(cnt for cid, cnt in counts.items() if cid not in self.known_cards)
        unseen_ratio = float(unseen_copies / total)

        nearest_wjac = 0.0
        nearest_id: str | None = None
        for ref in self.training_decks:
            sim = weighted_jaccard(counts, ref.main40_counts())
            if nearest_id is None or sim > nearest_wjac:
                nearest_wjac = sim
                nearest_id = ref.deck_id
        nn_distance = float(1.0 - nearest_wjac)
        syn_cplx = self._synergy_complexity(deck)

        risk_score = float(max(0.0, min(1.0, 0.45 * unseen_ratio + 0.35 * nn_distance + 0.20 * syn_cplx)))
        if (
            risk_score >= self.high_threshold
            or unseen_ratio >= self.high_unseen_override
            or nn_distance >= self.high_distance_override
        ):
            tier = PilotBiasRiskTier.HIGH
            action = "trigger_tta_or_search_calibration_before_pruning"
        elif risk_score >= self.medium_threshold:
            tier = PilotBiasRiskTier.MEDIUM
            action = "apply_routed_lora_soup_and_verify_with_search"
        else:
            tier = PilotBiasRiskTier.LOW
            action = "generalist_fast_screen_reliable"

        return PilotBiasRiskReport(
            deck_id=deck.deck_id,
            risk_score=round(risk_score, 6),
            tier=tier,
            unseen_copy_ratio=round(unseen_ratio, 6),
            nearest_wjac=round(nearest_wjac, 6),
            nearest_training_deck_id=nearest_id,
            synergy_complexity=round(syn_cplx, 6),
            recommended_action=action,
        )


def _normalize_meta_weights(weights: Sequence[float]) -> np.ndarray:
    arr = np.asarray(weights, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or np.any(arr < 0.0) or float(arr.sum()) <= 0.0:
        raise ValueError("meta weights must be non-empty, nonnegative, and have positive sum")
    return arr / float(arr.sum())


def compute_l1_dro_lower_bound(
    winrates: Sequence[float],
    meta_weights: Sequence[float],
    *,
    rho: float = 0.20,
) -> float:
    """闭式精确求解 $L_1$-ball 分布稳健最坏环境期望胜率下界

    求解线性规划 $\\min_{p \\in \\Delta^M,\\; \\|p - \\hat{p}\\|_1 \\le \\rho} \\sum_{j=1}^M p_j w_j$：
    在总转移概率预算 $B = \\min(\\rho / 2,\\; 1 - \\hat{p}_{j_{\\min}})$ 内，从胜率最高的对阵依次向
    最差对阵 $j_{\\min}$ 转移概率质量，时间复杂度 $O(M \\log M)$，全局精确最优。

    Args:
        winrates: 对阵各预期主流构筑的胜率序列（区间 `[0.0, 1.0]`）。
        meta_weights: 预期环境占比序列（自动归一化为概率分布 $\\hat{p}$）。
        rho: $L_1$ 分布扰动半径（取值 `[0.0, 2.0]`，默认 `0.20`）。

    Returns:
        最坏环境分布下的期望胜率下界。

    Raises:
        ValueError: 长度不匹配或参数越界。
    """
    if len(winrates) != len(meta_weights) or not winrates:
        raise ValueError("winrates and meta_weights must have identical non-empty length")
    if not 0.0 <= rho <= 2.0:
        raise ValueError(f"rho must lie in [0, 2], got {rho}")
    w = np.asarray(winrates, dtype=np.float64)
    if np.any((w < 0.0) | (w > 1.0)):
        raise ValueError("winrates must lie in [0, 1]")
    p_hat = _normalize_meta_weights(meta_weights)

    min_idx = int(np.argmin(w))
    w_min = float(w[min_idx])
    budget = min(rho / 2.0, float(1.0 - p_hat[min_idx]))
    p_adv = p_hat.copy()
    p_adv[min_idx] += budget

    # 按胜率从高到低依次削减概率质量并转移给最差对阵。
    desc_order = np.argsort(-w, kind="mergesort")
    rem = budget
    for idx in desc_order.tolist():
        if idx == min_idx or rem <= 1e-15:
            continue
        take = min(rem, float(p_adv[idx]))
        p_adv[idx] -= take
        rem -= take
    p_adv[min_idx] -= max(0.0, rem)
    return float(np.clip(np.dot(p_adv, w), w_min, float(w.max())))


def compute_weighted_cvar(
    winrates: Sequence[float],
    meta_weights: Sequence[float],
    *,
    alpha: float = 0.25,
) -> float:
    """计算预期环境分布下最差 $\\alpha$ 尾部对阵的加权条件风险价值 $\\text{CVaR}_\\alpha$

    Args:
        winrates: 对阵各预期主流构筑的胜率序列（区间 `[0.0, 1.0]`）。
        meta_weights: 预期环境占比序列（自动归一化）。
        alpha: 尾部比例，取值 `(0.0, 1.0]`（默认 `0.25`）。

    Returns:
        最差 $\\alpha$ 概率质量上的加权平均胜率。

    Raises:
        ValueError: 长度不匹配或 `alpha` 越界。
    """
    if len(winrates) != len(meta_weights) or not winrates:
        raise ValueError("winrates and meta_weights must have identical non-empty length")
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha must lie in (0, 1], got {alpha}")
    w = np.asarray(winrates, dtype=np.float64)
    if np.any((w < 0.0) | (w > 1.0)):
        raise ValueError("winrates must lie in [0, 1]")
    p = _normalize_meta_weights(meta_weights)

    asc_order = np.argsort(w, kind="mergesort")
    rem = float(alpha)
    weighted_sum = 0.0
    for idx in asc_order.tolist():
        if rem <= 1e-15:
            break
        take = min(rem, float(p[idx]))
        weighted_sum += take * float(w[idx])
        rem -= take
    return float(weighted_sum / float(alpha))


def bo3_match_winrate(g1_winrate: float, post_sideboard_winrate: float) -> float:
    """由 G1 主牌胜率与 G2/G3 换备后胜率计算解析 BO3 大场胜率

    公式：$P(\\text{BO3}) = p_2^2 + 2 p_1 p_2 (1 - p_2)$。

    Args:
        g1_winrate: 第一局（换备前）胜率 $p_1 \\in [0, 1]$。
        post_sideboard_winrate: 换备后第二、三局胜率 $p_2 \\in [0, 1]$。

    Returns:
        BO3 三局两胜大场胜率。

    Raises:
        ValueError: 输入胜率超出 `[0.0, 1.0]`。
    """
    if not (0.0 <= g1_winrate <= 1.0 and 0.0 <= post_sideboard_winrate <= 1.0):
        raise ValueError("winrates must lie in [0, 1]")
    p1 = float(g1_winrate)
    p2 = float(post_sideboard_winrate)
    return float(p2 * p2 + 2.0 * p1 * p2 * (1.0 - p2))


@dataclass(frozen=True)
class MatchupEvalEntry:
    """候选构筑对单一预期环境主流对手的去混淆评测记录

    Attributes:
        opponent_deck_id: 预期环境中的主流对手构筑 ID。
        meta_weight: 预期环境中该对手的出现占比（将在报告生成时自动归一化）。
        frozen_winrate: 冻结通用主网执子时的对阵胜率。
        adapted_winrate: 经路由 LoRA Soup / TTA 快适 / 搜索上限标定后的对阵胜率；缺省沿用 `frozen_winrate`。
        bo3_post_sideboard_winrate: 可选的 BO3 换备后（G2/G3）对阵胜率。
        games: 该对阵完成的换席有效局数。
    """

    opponent_deck_id: str
    meta_weight: float
    frozen_winrate: float
    adapted_winrate: float | None = None
    bo3_post_sideboard_winrate: float | None = None
    games: int = 0

    def __post_init__(self) -> None:
        if self.meta_weight < 0.0:
            raise ValueError(f"meta_weight must be nonnegative, got {self.meta_weight}")
        if not 0.0 <= self.frozen_winrate <= 1.0:
            raise ValueError(f"frozen_winrate must lie in [0, 1], got {self.frozen_winrate}")
        if self.adapted_winrate is not None and not 0.0 <= self.adapted_winrate <= 1.0:
            raise ValueError(f"adapted_winrate must lie in [0, 1], got {self.adapted_winrate}")
        if self.bo3_post_sideboard_winrate is not None and not 0.0 <= self.bo3_post_sideboard_winrate <= 1.0:
            raise ValueError(f"bo3_post_sideboard_winrate must lie in [0, 1], got {self.bo3_post_sideboard_winrate}")

    @property
    def effective_adapted_winrate(self) -> float:
        """返回去混淆后的有效胜率（缺省回退至 `frozen_winrate`）"""
        return float(self.frozen_winrate if self.adapted_winrate is None else self.adapted_winrate)


@dataclass(frozen=True)
class MetaDeconfoundedReport:
    """面向 3–10 套预期比赛环境的去混淆构筑强度与稳健性综合报告

    同时输出冻结基线（`frozen_expected_winrate`）、去混淆适应上限（`adapted_expected_winrate`）、
    操作短板修复增量（`delta_tta`）、$L_1$-ball DRO 最坏环境胜率下界、$\\text{CVaR}_\\alpha$ 尾部下界、
    OOD 未知环境正则混合分，以及可选的 BO3 期望大场胜率。
    """

    deck_id: str
    entries: tuple[MatchupEvalEntry, ...]
    frozen_expected_winrate: float
    adapted_expected_winrate: float
    delta_tta: float
    dro_lower_bound: float
    cvar_lower_bound: float
    worst_matchup_deck_id: str
    worst_matchup_winrate: float
    robust_composite_score: float
    dro_rho: float
    cvar_alpha: float
    ood_winrate: float | None = None
    ood_lambda: float = 0.15
    bo3_expected_match_winrate: float | None = None
    pilot_bias: PilotBiasRiskReport | None = None

    @classmethod
    def from_matchups(
        cls,
        deck_id: str,
        entries: Sequence[MatchupEvalEntry],
        *,
        dro_rho: float = 0.20,
        cvar_alpha: float = 0.25,
        ood_winrate: float | None = None,
        ood_lambda: float = 0.15,
        pilot_bias: PilotBiasRiskReport | None = None,
    ) -> MetaDeconfoundedReport:
        """从预期环境对阵清单构建去混淆综合报告

        Args:
            deck_id: 候选构筑 ID。
            entries: 对 3–10 套（或任意正数量）预期主流构筑的对阵评测记录。
            dro_rho: $L_1$-ball DRO 分布扰动半径（默认 `0.20`）。
            cvar_alpha: $\\text{CVaR}_\\alpha$ 最差对阵尾部比例（默认 `0.25`）。
            ood_winrate: 可选的未知环境 OOD 胜率（用于防止对预期环境过拟合）。
            ood_lambda: OOD 正则项混合权重（默认 `0.15`）。
            pilot_bias: 可选的操作偏差风险评分报告。

        Returns:
            构建完成的 `MetaDeconfoundedReport`。

        Raises:
            ValueError: 对阵列表为空或 `ood_winrate` / `ood_lambda` 越界。
        """
        if not entries:
            raise ValueError("entries must be non-empty")
        if not 0.0 <= ood_lambda <= 1.0:
            raise ValueError(f"ood_lambda must lie in [0, 1], got {ood_lambda}")
        if ood_winrate is not None and not 0.0 <= ood_winrate <= 1.0:
            raise ValueError(f"ood_winrate must lie in [0, 1], got {ood_winrate}")

        raw_w = [e.meta_weight for e in entries]
        p = _normalize_meta_weights(raw_w)
        frozen_arr = [e.frozen_winrate for e in entries]
        adapted_arr = [e.effective_adapted_winrate for e in entries]

        frozen_exp = float(np.dot(p, frozen_arr))
        adapted_exp = float(np.dot(p, adapted_arr))
        delta_tta = float(adapted_exp - frozen_exp)
        dro_lb = compute_l1_dro_lower_bound(adapted_arr, p.tolist(), rho=dro_rho)
        cvar_lb = compute_weighted_cvar(adapted_arr, p.tolist(), alpha=cvar_alpha)

        worst_idx = int(np.argmin(adapted_arr))
        worst_id = entries[worst_idx].opponent_deck_id
        worst_wr = float(adapted_arr[worst_idx])

        if ood_winrate is not None:
            robust_score = float((1.0 - ood_lambda) * dro_lb + ood_lambda * ood_winrate)
        else:
            robust_score = dro_lb

        bo3_exp: float | None = None
        if all(e.bo3_post_sideboard_winrate is not None for e in entries):
            bo3_arr = [
                bo3_match_winrate(e.effective_adapted_winrate, float(e.bo3_post_sideboard_winrate)) for e in entries
            ]
            bo3_exp = float(np.dot(p, bo3_arr))

        return cls(
            deck_id=deck_id,
            entries=tuple(entries),
            frozen_expected_winrate=round(frozen_exp, 6),
            adapted_expected_winrate=round(adapted_exp, 6),
            delta_tta=round(delta_tta, 6),
            dro_lower_bound=round(dro_lb, 6),
            cvar_lower_bound=round(cvar_lb, 6),
            worst_matchup_deck_id=worst_id,
            worst_matchup_winrate=round(worst_wr, 6),
            robust_composite_score=round(robust_score, 6),
            dro_rho=float(dro_rho),
            cvar_alpha=float(cvar_alpha),
            ood_winrate=round(float(ood_winrate), 6) if ood_winrate is not None else None,
            ood_lambda=float(ood_lambda),
            bo3_expected_match_winrate=round(bo3_exp, 6) if bo3_exp is not None else None,
            pilot_bias=pilot_bias,
        )

    def to_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的结构化报告词典"""
        return {
            "deck_id": self.deck_id,
            "frozen_expected_winrate": self.frozen_expected_winrate,
            "adapted_expected_winrate": self.adapted_expected_winrate,
            "delta_tta": self.delta_tta,
            "dro_lower_bound": self.dro_lower_bound,
            "cvar_lower_bound": self.cvar_lower_bound,
            "worst_matchup_deck_id": self.worst_matchup_deck_id,
            "worst_matchup_winrate": self.worst_matchup_winrate,
            "robust_composite_score": self.robust_composite_score,
            "dro_rho": self.dro_rho,
            "cvar_alpha": self.cvar_alpha,
            "ood_winrate": self.ood_winrate,
            "ood_lambda": self.ood_lambda,
            "bo3_expected_match_winrate": self.bo3_expected_match_winrate,
            "pilot_bias_tier": self.pilot_bias.tier.value if self.pilot_bias is not None else None,
            "pilot_bias_score": self.pilot_bias.risk_score if self.pilot_bias is not None else None,
        }


def detect_pilot_bias_rank_reversal(reports: Sequence[MetaDeconfoundedReport]) -> bool:
    """检测多套候选构筑在冻结初筛与去混淆适应后是否发生榜首反转

    当冻结通用主网认定的第一名与 TTA/搜索去混淆标定后的第一名不一致时返回 `True`，
    提示构筑筛选存在显著 AI 操作短板偏差。

    Args:
        reports: 候选构筑的去混淆评测报告序列。

    Returns:
        榜首发生反转时返回 `True`；不足 2 套构筑或榜首一致时返回 `False`。
    """
    if len(reports) < 2:
        return False
    frozen_best = max(reports, key=lambda r: (r.frozen_expected_winrate, r.deck_id)).deck_id
    adapted_best = max(reports, key=lambda r: (r.adapted_expected_winrate, r.deck_id)).deck_id
    return frozen_best != adapted_best


@dataclass(frozen=True)
class DePromotionInput:
    """DE 克星 / 专精 LoRA 晋升 P4 蒸馏教师池的三道门禁输入指标

    Attributes:
        deck_id: 候选专精构筑 ID。
        mirror_winrate: 同构筑镜像对母本的胜率（区间 `[0.0, 1.0]`）。
        mirror_lb95: 同构筑镜像胜率的 95% 置信下界。
        panel_gain_pp: E3 全场面板相对母本的胜率增量（单位：百分点 pp）。
        panel_gain_lb95_pp: E3 全场面板增量的 95% 置信下界（单位：百分点 pp）。
        holdout_anchor_diffs_pp: 对固定未见锚点（至少 2 个）的配对差值序列（单位：百分点 pp）。
    """

    deck_id: str
    mirror_winrate: float
    mirror_lb95: float
    panel_gain_pp: float
    panel_gain_lb95_pp: float
    holdout_anchor_diffs_pp: Sequence[float]


@dataclass(frozen=True)
class DePromotionVerdict:
    """DE 克星晋升 P4 教师池的三道门禁裁决结果

    Attributes:
        deck_id: 候选专精构筑 ID。
        promoted: 三道门禁全部通过时为 `True`。
        gate1_mirror_pass: 门禁 1（镜像胜率 `>= 52%` 且 `LB95 > 50%`）是否通过。
        gate2_panel_pass: 门禁 2（E3 面板增益 `>= +2.0 pp` 且 `LB95 > 0`）是否通过。
        gate3_holdout_pass: 门禁 3（至少 2 个外部锚点配对差值均 `>= 0`）是否通过。
        failed_reasons: 未通过门禁的详细诊断元组。
    """

    deck_id: str
    promoted: bool
    gate1_mirror_pass: bool
    gate2_panel_pass: bool
    gate3_holdout_pass: bool
    failed_reasons: tuple[str, ...]


def evaluate_de_promotion_gates(
    metrics: DePromotionInput,
    *,
    min_mirror_winrate: float = 0.52,
    min_mirror_lb95: float = 0.50,
    min_panel_gain_pp: float = 2.0,
    min_panel_lb95_pp: float = 0.0,
    min_holdout_anchors: int = 2,
    min_holdout_diff_pp: float = 0.0,
) -> DePromotionVerdict:
    """执行 DE 克星晋升 P4 蒸馏教师池的三道防误晋升门禁裁决

    设计意图：区分“真正发现更高牌理上限的专精教师”与“仅针对母本单一漏洞过拟合的畸形克星”。
    - 门禁 1（镜像上限）：`mirror_winrate >= 52%` 且 `mirror_lb95 > 50%`；
    - 门禁 2（全场通用增益）：E3 面板相对母本 `panel_gain_pp >= +2.0 pp` 且 `panel_gain_lb95_pp > 0`；
    - 门禁 3（外部锚点防过拟合）：对至少 2 个未见锚点配对差值均 `>= 0`。

    Args:
        metrics: 候选专精/克星的评测汇总指标。
        min_mirror_winrate: 门禁 1 镜像胜率下限（默认 `0.52`）。
        min_mirror_lb95: 门禁 1 镜像胜率 95% 下界严格下限（默认 `0.50`）。
        min_panel_gain_pp: 门禁 2 E3 面板增益下限（默认 `2.0` pp）。
        min_panel_lb95_pp: 门禁 2 E3 面板增益 95% 下界严格下限（默认 `0.0` pp）。
        min_holdout_anchors: 门禁 3 要求的最少外部锚点数量（默认 `2`）。
        min_holdout_diff_pp: 门禁 3 每个外部锚点允许的最低配对差值（默认 `0.0` pp）。

    Returns:
        结构化的 `DePromotionVerdict` 裁决对象。
    """
    reasons: list[str] = []

    gate1 = (metrics.mirror_winrate >= min_mirror_winrate) and (metrics.mirror_lb95 > min_mirror_lb95)
    if not gate1:
        reasons.append(
            f"gate1_mirror_failed: mirror={metrics.mirror_winrate * 100:.2f}% "
            f"(lb95={metrics.mirror_lb95 * 100:.2f}%), require >={min_mirror_winrate * 100:.2f}% "
            f"and lb95>{min_mirror_lb95 * 100:.2f}%"
        )

    gate2 = (metrics.panel_gain_pp >= min_panel_gain_pp) and (metrics.panel_gain_lb95_pp > min_panel_lb95_pp)
    if not gate2:
        reasons.append(
            f"gate2_panel_failed: gain={metrics.panel_gain_pp:+.2f}pp "
            f"(lb95={metrics.panel_gain_lb95_pp:+.2f}pp), require >={min_panel_gain_pp:+.2f}pp "
            f"and lb95>{min_panel_lb95_pp:+.2f}pp"
        )

    diffs = [float(d) for d in metrics.holdout_anchor_diffs_pp]
    gate3 = len(diffs) >= min_holdout_anchors and all(d >= min_holdout_diff_pp for d in diffs)
    if not gate3:
        reasons.append(
            f"gate3_holdout_failed: anchors={len(diffs)} (min {min_holdout_anchors}), "
            f"diffs_pp={diffs}, require all >={min_holdout_diff_pp:+.2f}pp"
        )

    return DePromotionVerdict(
        deck_id=metrics.deck_id,
        promoted=(gate1 and gate2 and gate3),
        gate1_mirror_pass=gate1,
        gate2_panel_pass=gate2,
        gate3_holdout_pass=gate3,
        failed_reasons=tuple(reasons),
    )
