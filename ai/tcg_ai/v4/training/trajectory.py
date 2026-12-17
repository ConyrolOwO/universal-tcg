"""合并独立单槽请求，逐级平移 Rust 的帧、页、Token 与动作偏移。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from tcg_ai.contracts import CARD_ID_OFFSET
from tcg_ai.v4 import FEAT4_ABI_VERSION, FEAT4_COLUMNS, adapt_batch

if TYPE_CHECKING:
    from tcg_ai.v4.actions import WirePath


@dataclass
class Decision:
    """单次提交时冻结的公开输入与训练侧数据

    Attributes:
        observation: 单个活动请求的公开快照。
        path: 规范动作，含最终 STOP。
        masks: 当时逐步合法集合，CSR 形式。
        private: 独立的训练真值，BC 不采集。
        behavior_logp: 实际采样策略的联合对数概率。
        prediction: 公开胜率预测。
        learner: 该行动席是否由当前策略控制。
    """

    observation: dict
    path: WirePath
    masks: dict
    private: np.ndarray | None = None
    behavior_logp: float = 0.0
    prediction: float = 0.5
    learner: bool = True

    @property
    def actor(self) -> int:
        """返回该次请求实际行动席"""
        return int(self.observation["frames"][0, 0])


def merge_observations(observations: list[dict]) -> dict:
    """按给定顺序拼接单帧观察，保留本地指针与请求作用域

    Args:
        observations: 从单槽环境采集的非空原生观察列表。

    Returns:
        可由 adapt_batch 直接消费的完整 feat4 世界表。

    Raises:
        ValueError: 存在错误 ABI、非单帧记录或空列表。
    """
    if not observations or any(o.get("abi") != FEAT4_ABI_VERSION or len(o["frames"]) != 1 for o in observations):
        raise ValueError("expected one active feat4 frame per observation")
    out = {k: np.concatenate([o[k] for o in observations]) for k in FEAT4_COLUMNS if k != "symbols"}
    if any("own_pool" in o for o in observations):
        if not all("own_pool" in o for o in observations):
            raise ValueError("mixed deck summary modes")
        out["own_pool"] = np.concatenate([o["own_pool"] for o in observations])
        out["own_pool"][:, 0] = np.repeat(np.arange(len(observations)), [len(o["own_pool"]) for o in observations])
    if any("syn_bitmask_u16" in o or "syn_entity_scalars" in o for o in observations):
        if not all("syn_bitmask_u16" in o and "syn_entity_scalars" in o for o in observations):
            raise ValueError("mixed synergy modes")
        out["syn_bitmask_u16"] = np.concatenate([o["syn_bitmask_u16"] for o in observations]).astype(
            np.uint16, copy=False
        )
        out["syn_entity_scalars"] = np.concatenate([o["syn_entity_scalars"] for o in observations]).astype(
            np.float32, copy=False
        )
    out["abi"] = FEAT4_ABI_VERSION
    rows = out["frames"]
    tokens = rows[:, 4]
    pages = rows[:, 9]

    def starts(lengths):
        return lengths.cumsum() - lengths

    rows[:, 3] = starts(tokens)
    rows[:, 7] = starts(tokens * tokens)
    rows[:, 8] = starts(pages)
    out["pages"][:, 1] = starts(out["pages"][:, 2])
    for name in ("pages", "ordered_targets", "known_deck_positions", "revealed_faces", "opp_pool"):
        out[name][:, 0] = np.repeat(np.arange(len(rows)), [len(o[name]) for o in observations])
    for name in (
        "history_event",
        "quotes",
        "activation_quotes",
        "cost_modifiers",
        "already_selected_order",
        "produced_energy",
    ):
        out[name][:, 0] += np.repeat(rows[:, 3].astype(np.int64), [len(o[name]) for o in observations])
    buckets, counts = np.unique(rows[:, 6], return_counts=True)
    out["bucket_counts"] = np.column_stack((buckets, counts)).astype(np.uint64)
    return out


def pack_paths(paths: list[WirePath]) -> dict:
    """将多条规范 WirePath 转换为无符号 64 位 CSR"""
    return {
        "symbols": np.asarray([symbol for path in paths for symbol in path], dtype=np.uint64).reshape(-1, 4),
        "offsets": np.cumsum([0, *map(len, paths)], dtype=np.uint64),
    }


def merge_paths(parts: list[dict]) -> dict:
    """合并已有 CSR，按原顺序保留每个合法集合的边界"""
    lengths = np.concatenate([np.diff(p["offsets"]) for p in parts])
    return {
        "symbols": np.concatenate([p["symbols"] for p in parts]),
        "offsets": np.cumsum(np.concatenate((np.zeros(1, dtype=np.uint64), lengths.astype(np.uint64)))),
    }


def replay(records: list[Decision], device: str):
    """为教师强制和整轨迹回算生成一帧一条已选动作的输入"""
    return (
        adapt_batch(merge_observations([r.observation for r in records]), device=device),
        pack_paths([r.path for r in records]),
        np.arange(len(records) + 1, dtype=np.uint64),
        merge_paths([r.masks for r in records]),
    )


def private_inputs(records: list[Decision], device: str):
    """在独立内存中对齐原始定义号、有效掩码及特权槽位属性"""
    lengths = [len(r.private) for r in records]
    data = np.zeros((len(records), max(lengths, default=0), 4), dtype=np.int64)
    for i, r in enumerate(records):
        data[i, : lengths[i]] = r.private
        data[i, : lengths[i], 0] += CARD_ID_OFFSET
    cards = torch.as_tensor(data, device=device)
    return {
        "private_ids": cards[..., 0],
        "private_valid": cards[..., 0] >= CARD_ID_OFFSET,
        "private_roles": cards[..., 1:],
    }
