"""按整局划分的 Belief 离线样本，公开输入和训练标签分文件保存。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tcg_ai.common.feat4 import FEAT4_ABI_VERSION, FEAT4_COLUMNS
from tcg_ai.common.training.runtime import bridge

if TYPE_CHECKING:
    from collections.abc import Sequence

SPLITS = ("train", "validation", "test")
_TABLES = tuple(k for k in FEAT4_COLUMNS if k != "symbols")


@dataclass(frozen=True)
class BeliefExample:
    """一帧决策前的公开观察与独立监督

    Attributes:
        observation: 行动席的单帧公开表。
        spec: 从公开库存、槽位资格与未知手牌数构造的 Rust 先验。
        game_id: 不可跨集合的整局标识。
        step: 局内原生决策序号，从零开始，不含换牌。
        source: 对手来源。
        opponent: 不可跨集合的冻结策略或快照标识。
        decks: 依席位排列的两份公开构筑名。
        split: train、validation 或 test。
        supervision: full 表示完整隐藏槽真值，visible 仅表示已见正例。
        concealed: 依物理槽序的未知盖伏定义号。
        hand: 非递减排列的未知手牌定义号，保留多重数。
        revealed: 单视角时单独记录的揭示事件，不能据此推断负例。
    """

    observation: dict
    spec: Any
    game_id: str
    step: int
    source: str
    opponent: str
    decks: tuple[str, str]
    split: str
    supervision: str
    concealed: list[int] = field(default_factory=list)
    hand: list[int] = field(default_factory=list)
    revealed: list[int] = field(default_factory=list)


def _validate(rows):
    partitions, steps, games = {}, set(), {}
    for row in rows:
        if row.split not in SPLITS or len(row.decks) != 2 or not all((*row.decks, row.opponent, row.game_id)):
            raise ValueError("invalid split or missing game identity")
        for key in (("game", row.game_id), ("opponent", row.opponent), *(("deck", d) for d in row.decks)):
            if partitions.setdefault(key, row.split) != row.split:
                raise ValueError(f"cross-split leakage: {key}")
        identity = row.decks, row.opponent, row.source, row.supervision
        if games.setdefault(row.game_id, identity) != identity or (row.game_id, row.step) in steps:
            raise ValueError("inconsistent game or duplicate request")
        steps.add((row.game_id, row.step))
        o = row.observation
        if o.get("abi") != FEAT4_ABI_VERSION or len(o["frames"]) != 1 or int(o["frames"][0, 2]) != 0:
            raise ValueError("offline supervision requires one known-list feat4 observation")
        if dict(o["opp_pool"][:, 1:].tolist()) != dict(row.spec.inventory):
            raise ValueError("prior inventory differs from public OPP_POOL")
        if row.supervision == "full" and not row.revealed:
            row.spec.score(row.concealed, row.hand)
        elif row.supervision != "visible" or not row.revealed or row.concealed or row.hand:
            raise ValueError("full labels and visible-only events must remain separate")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_dataset(path: Path | str, rows: Sequence[BeliefExample]) -> None:
    """将单帧原生数组按列拼接，保留每帧原始局部行号

    Args:
        path: 独立数据集目录。
        rows: 所有分区的样本，按给定顺序存储。

    Raises:
        ValueError: 空样本、重复决策、分区交叉或训练标签不合法。
    """
    if not rows:
        raise ValueError("empty belief dataset")
    _validate(rows)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key in _TABLES:
        chunks = [row.observation[key] for row in rows]
        arrays[key] = np.concatenate(chunks)
        arrays[key + "_offsets"] = np.cumsum([0, *map(len, chunks)], dtype=np.int64)
    np.savez_compressed(path / "public.npz", **arrays)
    public, labels = [], []
    for r in rows:
        public.append(
            dict(
                game_id=r.game_id,
                step=r.step,
                source=r.source,
                opponent=r.opponent,
                decks=r.decks,
                split=r.split,
                eligible=r.spec.eligible,
                public_totals=r.spec.public_totals,
                hand_size=r.spec.hand_size,
            )
        )
        labels.append(dict(supervision=r.supervision, concealed=r.concealed, hand=r.hand, revealed=r.revealed))
    (path / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf8")
    manifest = dict(
        feat_abi_version=FEAT4_ABI_VERSION,
        rows=public,
        public_sha256=_digest(path / "public.npz"),
        labels_sha256=_digest(path / "labels.json"),
    )
    (path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf8")


def load_dataset(path: Path | str, split: str | None = None) -> list[BeliefExample]:
    """恢复可批处理的单帧样本与 Rust 先验，先检查整套数据再选择分区

    Args:
        path: 含清单、公开表和标签的目录。
        split: 仅返回该分区，缺省返回全部。

    Returns:
        按落盘顺序恢复的离线样本。

    Raises:
        ValueError: 分区或 ABI 不合法、文件摘要错配、帧泄露或监督不一致。
    """
    if split is not None and split not in SPLITS:
        raise ValueError("unknown dataset split")
    path = Path(path)
    meta = json.loads((path / "manifest.json").read_text(encoding="utf8"))
    if (
        meta["feat_abi_version"] != FEAT4_ABI_VERSION
        or meta["public_sha256"] != _digest(path / "public.npz")
        or meta["labels_sha256"] != _digest(path / "labels.json")
    ):
        raise ValueError("dataset ABI or content mismatch")
    labels = json.loads((path / "labels.json").read_text(encoding="utf8"))
    with np.load(path / "public.npz", allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    ext = bridge()
    result = []
    for i, (item, label) in enumerate(zip(meta["rows"], labels, strict=True)):
        obs = {
            "abi": FEAT4_ABI_VERSION,
            "slot_ids": np.array([0], dtype=np.uint64),
            "winners": np.array([-1], dtype=np.int16),
        }
        for key in _TABLES:
            a, b = arrays[key + "_offsets"][i : i + 2]
            obs[key] = arrays[key][a:b]
        spec = ext.Feat4Belief(
            [tuple(x) for x in obs["opp_pool"][:, 1:].tolist()],
            item.pop("eligible"),
            item.pop("hand_size"),
            public_totals=item.pop("public_totals"),
        )
        item["decks"] = tuple(item["decks"])
        result.append(BeliefExample(obs, spec, **item, **label))
    _validate(result)
    return [r for r in result if split is None or r.split == split]
