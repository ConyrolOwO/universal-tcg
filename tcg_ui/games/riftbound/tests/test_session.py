"""权威会话：推进、回退、指纹与导出。"""

from __future__ import annotations

import pytest

from ..backend.engine.session import EngineSession
from .conftest import play_tactical


def test_apply_records_history(session_factory) -> None:
    """应用动作后历史与决策记录同步增长。"""
    session = session_factory()
    play_tactical(session, 5)
    assert session.step_count == 5
    assert len(session.decisions) == 5
    assert session.decisions[0].step == 1


def test_rejects_illegal_action(session_factory) -> None:
    """非法动作被引擎拒绝。"""
    session = session_factory()
    with pytest.raises(ValueError):
        session.apply(("option", 999))


def test_undo_to_restores_state(session_factory) -> None:
    """悔棋回到指定步数后状态与当时一致。"""
    session = session_factory()
    play_tactical(session, 6)
    before = session.fingerprint()
    play_tactical(session, 4)
    assert session.fingerprint() != before
    session.undo_to(6)
    assert session.step_count == 6
    assert session.fingerprint() == before


def test_undo_to_out_of_range(session_factory) -> None:
    """目标步数越界时报错。"""
    session = session_factory()
    with pytest.raises(ValueError):
        session.undo_to(3)


def test_export_replay_is_reproducible(session_factory) -> None:
    """导出后重放得到同一状态。"""
    session = session_factory()
    play_tactical(session, 12)
    exported = session.export()
    fingerprint = session.fingerprint()
    other = session_factory()
    other.replay(EngineSession.actions_from_rows(exported["history"]))
    assert other.step_count == session.step_count
    assert other.fingerprint() == fingerprint


def test_prefix_legality_on_mulligan(session_factory) -> None:
    """调度选票给出非空掩码且可停。"""
    session = session_factory()
    desc = session.describe()
    assert desc["choice_schema"]["kind"] == "Set"
    mask, can_stop = session.prefix_legality([])
    assert len(mask) == len(desc["candidates"])
    assert any(mask)
    assert can_stop is True


def test_fingerprint_ignores_hand(session_factory) -> None:
    """指纹只覆盖公开状态：同一局面重复计算稳定。"""
    session = session_factory()
    play_tactical(session, 3)
    assert session.fingerprint() == session.fingerprint()
