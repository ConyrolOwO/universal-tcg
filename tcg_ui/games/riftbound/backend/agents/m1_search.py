"""工作台和分卡组评测共用的 M1 搜索档位与入口。"""

from __future__ import annotations

# 各档为世界数、每世界模拟次数。保持原生合法动作和未折叠符文下标。
SEARCH_LEVELS = {"m1_standard": (2, 8), "m1_deep": (4, 16)}

# feat4::Verb 的稳定编号。产费和让过仍是可选动作，只是不单独触发搜索。
_END_TURN = 2
_PASS_AND_RESOURCES = {1, _END_TURN, 18, 19}


def search_main_action(sequences: dict, start: int, stop: int) -> bool:
    """判断当前完整枚举是否包含主阶段的实际出牌、移动或其他非产费选择

    Args:
        sequences: 引擎的路径压缩表。
        start: 当前帧首条路径的下标。
        stop: 当前帧路径区间的右端点，不含该项。

    Returns:
        同时存在结束回合和非资源行动时返回 True。
    """
    offsets = sequences["offsets"][start:stop]
    verbs = set(map(int, sequences["symbols"][offsets, 1]))
    return _END_TURN in verbs and not verbs.issubset(_PASS_AND_RESOURCES)
