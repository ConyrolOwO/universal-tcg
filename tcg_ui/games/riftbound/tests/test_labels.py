"""``riftbound_workbench.labels`` 的单元测试。

覆盖每个公开函数的正常路径与未知输入路径，并断言 Rust 侧 ``action_kind`` 全集
均可在 ``ACTION_KIND_ZH`` 中查到。
"""

from __future__ import annotations

import pytest

from ..backend.labels import (
    ACTION_KIND_ZH,
    DOMAIN_NAME_ZH,
    DOMAIN_ZH,
    ENGINE_DOMAIN_ZH,
    PHASE_ZH,
    RULE_LABEL_ZH,
    WINDOW_DESC_ZH,
    WINDOW_ZH,
    action_kind_zh,
    domain_zh,
    phase_zh,
    seat_zh,
    window_zh,
    zone_zh,
)

#: Rust 侧 ``action_kind`` 全集（58 条）。
#:
#: 对应原生桥的公开动作名称。
#:   - `fn ballot_action_name(kind: u16, phase: SessionPhase)`：第 628-643 行
#:   - `fn action_name(kind: u16)`：第 645-704 行
#:
#: 另有 `opening.rs` 第 464 行与第 489 行产出的 `"Mulligan"` / `"RuleChoice"`，
#: 已包含在下列列表中。
RUST_ACTION_KINDS: tuple[str, ...] = (
    "AcceptTrigger",
    "AddCounterEnergy",
    "AllocateCombatDamage",
    "AssignSplitAmount",
    "ContinueDeploymentPayment",
    "DeclineCounterEnergy",
    "DeclineTrigger",
    "Deferred",
    "DetachEquipment",
    "EndTurn",
    "ExhaustRune",
    "Hide",
    "InspectDeckCard",
    "KeepEquipment",
    "KeepSplitTarget",
    "LegendResource",
    "Move",
    "MoveUnit",
    "Mulligan",
    "OrderShownDeckCard",
    "OrderTrigger",
    "Pass",
    "PayCounterEnergy",
    "PayOptionalDeployment",
    "PayOptionalSpellCost",
    "PaySpellRepeat",
    "PayTriggerFee",
    "PerformOptionalMove",
    "PlayGear",
    "PlaySpell",
    "PlayUnit",
    "RecycleRune",
    "RecycleShownDeckCard",
    "ResolveChoice",
    "RuleChoice",
    "SelectChainSpell",
    "SelectEquipmentHost",
    "SelectInstructedSpell",
    "SelectInstructedUnit",
    "SelectInstructedUnitDestination",
    "SelectOwnHandCard",
    "SelectReplacement",
    "SelectRuneToReady",
    "SelectSpellTarget",
    "SelectTriggerTarget",
    "SkipOptionalDeployment",
    "SkipOptionalMove",
    "SkipOptionalSpellCost",
    "SkipShowOff",
    "SkipSpellRepeat",
    "SkipTriggerFee",
    "ChooseDamagePriority",
    "ChooseEffect",
    "ChooseOverflowAmount",
    "ChooseOverflowTarget",
    "ChooseShowOff",
    "ChooseShowOffSecondary",
    "ActivateGear",
)


def test_phase_zh_known() -> None:
    """已知阶段名返回中文文案。"""
    assert phase_zh("Main") == "主要阶段"
    assert phase_zh("main") == "主要阶段"
    assert phase_zh("Mulligan") == "起手调度"


def test_phase_zh_unknown() -> None:
    """未知阶段名原样返回。"""
    assert phase_zh("NotAPhase") == "NotAPhase"
    assert phase_zh("") == ""


def test_action_kind_zh_known() -> None:
    """已知动作种类返回中文文案。"""
    assert action_kind_zh("PlayUnit") == "打出单位"
    assert action_kind_zh("EndTurn") == "结束回合"
    assert action_kind_zh("play_unit") == "打出单位"


def test_action_kind_zh_unknown() -> None:
    """未知动作种类原样返回。"""
    assert action_kind_zh("NotAnActionKind") == "NotAnActionKind"
    assert action_kind_zh("") == ""


def test_window_zh_bare_name() -> None:
    """裸窗口名直接查表。"""
    assert window_zh("main") == "主要阶段"
    assert window_zh("Main") == "主要阶段"
    assert window_zh("showdown_focus") == "交锋行动"


def test_window_zh_with_debug_arguments() -> None:
    """带括号参数的 Rust 调试串先取基名再查表。"""
    assert window_zh("Main(SeatId(0))") == "主要阶段"
    assert window_zh("ShowdownFocus(SeatId(1))") == "交锋行动"
    assert window_zh("ReadyToResolve(ChainId(7))") == "准备结算"
    assert window_zh("Ended") == "对局结束"


def test_window_zh_unknown_keeps_whole_string() -> None:
    """查不到时整串原样返回。"""
    assert window_zh("UnknownWindow") == "UnknownWindow"
    assert window_zh("UnknownWindow(SeatId(0))") == "UnknownWindow(SeatId(0))"


def test_zone_zh_viewer_perspective() -> None:
    """席位区域按观察者视角区分我方与对手。"""
    assert zone_zh("S0 base", 0) == "我方基地"
    assert zone_zh("S0 base", 1) == "对手基地"
    assert zone_zh("S1 hand", 0) == "对手手牌"
    assert zone_zh("S1 hand", 1) == "我方手牌"
    assert zone_zh("S0 deck", 0) == "我方牌库"


def test_zone_zh_battlefield() -> None:
    """战场区域的三种写法归一到同一文案。"""
    assert zone_zh("battlefield.1", 0) == "战场 1"
    assert zone_zh("battlefield 2", 1) == "战场 2"
    assert zone_zh("BF1", 0) == "战场 1"


def test_zone_zh_unknown() -> None:
    """未知区域名原样返回。"""
    assert zone_zh("S9 weird", 0) == "S9 weird"
    assert zone_zh("unknown-zone", 0) == "unknown-zone"


def test_seat_zh() -> None:
    """席位称谓随观察者视角变化。"""
    assert seat_zh(0, 0) == "我方"
    assert seat_zh(1, 0) == "对手"
    assert seat_zh(1, 1) == "我方"
    assert seat_zh(0, 1) == "对手"


def test_domain_zh_in_range() -> None:
    """合法索引按引擎数组的领域顺序返回中文名。"""
    assert domain_zh(0) == "摧破"  # Body
    assert domain_zh(1) == "翠意"  # Calm
    assert domain_zh(2) == "混沌"  # Chaos
    assert domain_zh(3) == "炽烈"  # Fury
    assert domain_zh(4) == "灵光"  # Mind
    assert domain_zh(5) == "序理"  # Order
    assert domain_zh(3) == ENGINE_DOMAIN_ZH[3]


def test_domain_zh_out_of_range() -> None:
    """越界索引返回索引本身的字符串。"""
    assert domain_zh(6) == "6"
    assert domain_zh(-1) == "-1"


def test_rust_action_kinds_all_covered() -> None:
    """Rust 侧出现的每个 action_kind 都能在 ACTION_KIND_ZH 里查到。"""
    assert len(RUST_ACTION_KINDS) == 58
    assert len(set(RUST_ACTION_KINDS)) == len(RUST_ACTION_KINDS)
    missing = [kind for kind in RUST_ACTION_KINDS if kind not in ACTION_KIND_ZH]
    assert missing == []
    for kind in RUST_ACTION_KINDS:
        assert action_kind_zh(kind) != kind
        assert action_kind_zh(kind)


def test_window_zh_falls_back_to_phase() -> None:
    """引擎把窗口写成裸阶段名时回退到阶段文案。"""
    assert window_zh("Mulligan") == "起手调度"
    assert window_zh("Channel") == "引导"
    assert window_zh("Main(SeatId(0))") == "主要阶段"
    assert window_zh("TotallyUnknown") == "TotallyUnknown"


def test_tables_are_populated() -> None:
    """各文案表非空且键类型稳定。"""
    assert isinstance(DOMAIN_ZH, tuple)
    assert len(DOMAIN_ZH) == 6
    assert DOMAIN_NAME_ZH["fury"] == "炽烈"
    assert PHASE_ZH["Main"] == "主要阶段"
    assert RULE_LABEL_ZH["MatchStarted"] == "对局开始"
    assert WINDOW_ZH["mulligan"] == "起手调度"
    assert set(WINDOW_DESC_ZH) <= set(WINDOW_ZH)
    assert ACTION_KIND_ZH["PlayUnit"] == "打出单位"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Main", "主要阶段"),
        ("main", "主要阶段"),
        ("Main(SeatId(0))", "主要阶段"),
        ("UnknownWindow(SeatId(0))", "UnknownWindow(SeatId(0))"),
    ],
)
def test_window_zh_parametrized(value: str, expected: str) -> None:
    """窗口名查询的典型输入组合。"""
    assert window_zh(value) == expected
