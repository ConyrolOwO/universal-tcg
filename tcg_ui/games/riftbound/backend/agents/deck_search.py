"""按赛事牌组和实测版本选择 M1* Pure-B 对局档位。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from tcg_ui.games.riftbound.backend.agents.m1_search import SEARCH_LEVELS

if TYPE_CHECKING:
    from tcg_ui.games.riftbound.backend.engine.decks import DeckSummary

_TABLE = Path(__file__).with_name("m1_recommendations.json")
DIRECT = "step_greedy"
DEFAULT_MATCH_BUDGET = "m1_standard"
_BUDGETS = (DIRECT, *SEARCH_LEVELS)


def recommendation_snapshot() -> bytes:
    """读取当前推荐表快照

    Returns:
        用于检测内容变化的原始数据。文件缺失或不可读时返回空字节串。
    """
    try:
        return _TABLE.read_bytes()
    except OSError:
        return b""


def load_recommendations(
    merged_dir: Path, decks: list[DeckSummary], *, snapshot: bytes | None = None
) -> dict[str, str]:
    """读取已通过评测的档位，仅对版本一致且标识唯一的赛事牌组生效。

    Args:
        merged_dir: 引擎实际读取的卡组目录。
        decks: 合并目录内的卡组摘要。
        snapshot: 本次刷新的推荐表快照，省略时从磁盘读取。

    Returns:
        卡组标识到推荐档位的映射。缺失、失效或未评测的条目由调用方回退到标准搜索。
    """
    try:
        table = json.loads(recommendation_snapshot() if snapshot is None else snapshot)
    except ValueError:
        return {}
    if not isinstance(table, dict) or not table:
        return {}

    counts = Counter(deck.id for deck in decks)
    eligible = {deck.id for deck in decks if deck.source == "tournament" and counts[deck.id] == 1}
    result = {}
    for path in merged_dir.glob("*.json"):
        slug = path.stem
        row = table.get(slug)
        if slug not in eligible or not isinstance(row, list) or len(row) != 2:
            continue
        digest, budget = row
        if budget not in _BUDGETS:
            continue
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            continue
        if actual == digest:
            result[slug] = budget
    return result
