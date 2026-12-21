"""规范动作的编解码与中文描述测试。"""

from __future__ import annotations

import pytest

from ..backend.engine.actions import (
    action_from_json,
    action_text,
    action_to_json,
    normalize_action,
)


def test_normalize_option() -> None:
    """option 动作转成整数下标。"""
    assert normalize_action("option", "3") == ("option", 3)


def test_normalize_set_and_ordered() -> None:
    """多选与排序动作转成整数列表。"""
    assert normalize_action("set", ["1", 2]) == ("set", [1, 2])
    assert normalize_action("ordered", (0, 2)) == ("ordered", [0, 2])


def test_normalize_allocate_drops_zero() -> None:
    """分配动作丢弃数量为 0 的项。"""
    assert normalize_action("allocate", [[1, 2], [2, 0]]) == ("allocate", [(1, 2)])


def test_normalize_rejects_unknown_kind() -> None:
    """未知动作类型报错。"""
    with pytest.raises(ValueError):
        normalize_action("tap", 1)


def test_normalize_rejects_bad_payload() -> None:
    """载荷类型不对时报错。"""
    with pytest.raises(ValueError):
        normalize_action("set", 3)
    with pytest.raises(ValueError):
        normalize_action("allocate", 3)


def test_normalize_amount() -> None:
    """数值动作接受裸整数与单元素列表（复盘历史里的两种写法）。"""
    assert normalize_action("amount", 3) == ("amount", 3)
    assert normalize_action("amount", [4]) == ("amount", 4)


def test_json_round_trip() -> None:
    """JSON 编解码往返一致。"""
    for action in (
        ("option", 2),
        ("set", [0, 3]),
        ("ordered", [1]),
        ("allocate", [(0, 1), (2, 3)]),
        ("amount", 3),
    ):
        assert action_from_json(action_to_json(action)) == action


def test_action_from_json_rejects_bad_shape() -> None:
    """结构不对的动作行报错。"""
    with pytest.raises(ValueError):
        action_from_json(["option"])


def test_action_text() -> None:
    """动作文本按类型渲染。"""
    cands = [{"idx": 0, "action_kind": "Pass"}, {"idx": 1, "action_kind": "PlayUnit"}]

    def label(cand):
        return cand["action_kind"]

    assert action_text(("option", 1), cands, label) == "PlayUnit"
    assert action_text(("option", 9), cands, label) == "选项 #9"
    assert action_text(("set", []), cands, label) == "确认（空选）"
    assert action_text(("set", [0, 1]), cands, label) == "多选: Pass / PlayUnit"
    assert action_text(("ordered", [1]), cands, label) == "排序: PlayUnit"
    assert action_text(("allocate", [(1, 2)]), cands, label) == "分配: PlayUnit ×2"
    assert action_text(("amount", 3), cands, label) == "数值 3"
