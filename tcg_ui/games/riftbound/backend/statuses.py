"""从公开观测张量解码单位状态。

引擎的公开状态 JSON 只导出卡牌印刷关键词，不导出运行时状态；但公开观测张量
（§observe_public§ 的 §entity_num_feat§）按实体行编码了实时状态。这里按
「卡牌 ID + 战力 + 基础战力 + 伤害」把实体行匹配回公开状态里的具体单位。

列定义见 §crates/tcg-ai-bridge/src/riftbound/adapter/entities.rs§ 的
§write_visible_details§ / §write_entity_numbers§。
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: 实体数值特征列。
COL_MIGHT = 21
COL_BASE_MIGHT = 22
COL_DAMAGE = 23
COL_BUFF = 31
COL_EMPOWERED = 32
COL_STUNNED = 33
COL_IN_COMBAT = 34
COL_ATTACKING = 35

#: 战力与增益计数的归一化倍数。
MIGHT_SCALE = 12.0
BUFF_SCALE = 8.0

#: 卡牌 ID 在张量里的偏移（与 §tcg_ai.contracts.CARD_ID_OFFSET§ 一致）。
CARD_ID_OFFSET = 2


def decode_unit_statuses(
    desc: dict[str, Any],
    pub: dict[str, Any],
    card_ids: list[str],
) -> dict[int, dict[str, Any]]:
    """返回场上单位 handle 到运行时状态的映射。

    Args:
        desc: 引擎公开状态（§describe_public_slot§ 的解析结果）。
        pub: 引擎公开观测（§observe_public§ 的结果）。
        card_ids: 卡包里的卡牌 ID 列表（与张量里的卡牌序号一一对应）。

    Returns:
        §{handle: {"buff", "empowered", "stunned", "in_combat", "attacking"}}§；
        匹配不到的单位不会出现在结果里。
    """
    board = desc.get("board") or []
    if not board:
        return {}
    feat = np.asarray(pub["entity_num_feat"][0], dtype=np.float32)
    mask = np.asarray(pub["entity_mask"][0], dtype=bool)
    ids = np.asarray(pub["entity_card_id"][0], dtype=np.int64)
    slug_to_pack = {slug: idx for idx, slug in enumerate(card_ids)}
    used: set[int] = set()
    out: dict[int, dict[str, Any]] = {}
    for card in board:
        handle = card.get("handle")
        if not isinstance(handle, int) or "unit" not in (card.get("card_types") or []):
            continue
        pack_idx = slug_to_pack.get(card.get("card_id"))
        if pack_idx is None:
            continue
        might = int(card.get("might") or 0)
        base = int(card.get("base_might") or 0)
        damage = int(card.get("damage") or 0)
        for raw_slot in np.flatnonzero(mask):
            slot = int(raw_slot)
            if slot in used or int(ids[slot]) != pack_idx + CARD_ID_OFFSET:
                continue
            row = feat[slot]
            if round(float(row[COL_MIGHT]) * MIGHT_SCALE) != might:
                continue
            if round(float(row[COL_BASE_MIGHT]) * MIGHT_SCALE) != base:
                continue
            if round(float(row[COL_DAMAGE]) * MIGHT_SCALE) != damage:
                continue
            used.add(slot)
            out[handle] = {
                "buff": round(float(row[COL_BUFF]) * BUFF_SCALE),
                "empowered": bool(row[COL_EMPOWERED] > 0.5),
                "stunned": bool(row[COL_STUNNED] > 0.5),
                "in_combat": bool(row[COL_IN_COMBAT] > 0.5),
                "attacking": bool(row[COL_ATTACKING] > 0.5),
            }
            break
    return out
