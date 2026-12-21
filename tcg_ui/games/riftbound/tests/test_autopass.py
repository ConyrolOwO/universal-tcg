"""时点模式：无可用行动时替人类让过。"""

from __future__ import annotations

import pytest

from ..backend.projection import human_has_option


@pytest.fixture
def service(local_service, monkeypatch):
    """固定测试用原生开局"""
    monkeypatch.setattr("secrets.randbits", lambda _: 4242)
    return local_service


def _find_pointless_pass_window(match, limit: int = 800) -> bool:
    """用战术教师推进，直到出现「只剩让过」的窗口。"""
    for _ in range(limit):
        desc = match.session.describe()
        if desc.get("done"):
            return False
        kinds = {c["action_kind"] for c in desc["candidates"]}
        if desc["choice_schema"]["kind"] == "Option" and "Pass" in kinds and not human_has_option(desc):
            match.viewer = desc["active_seat"]
            return True
        raw = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
        match.session.apply((str(raw[0]), raw[1]))
    return False


def test_auto_pass_when_no_option(service) -> None:
    """开启「仅响应可用时点」后，无可用行动的让过窗口被自动处理。"""
    decks = [item["id"] for item in service.config()["decks"]]
    view = service.create_match(
        {
            "mode": "hotseat",
            "deck0": decks[0],
            "deck1": decks[1],
            "seed": 4242,
            "first_seat": 0,
            "auto_pass": True,
        }
    )
    match = service._matches[view["match_id"]]
    assert _find_pointless_pass_window(match)
    before = match.session.step_count
    steps = service._auto_pass(match)
    assert steps >= 1
    assert match.session.step_count == before + steps
    assert match.log[-1]["actor"] == "自动让过"
    assert view["priority_mode"] == "auto"


def test_full_mode_never_auto_passes(service) -> None:
    """全时点模式下不会替人类让过。"""
    decks = [item["id"] for item in service.config()["decks"]]
    view = service.create_match(
        {
            "mode": "hotseat",
            "deck0": decks[0],
            "deck1": decks[1],
            "seed": 4242,
            "first_seat": 0,
            "auto_pass": False,
        }
    )
    match = service._matches[view["match_id"]]
    assert view["priority_mode"] == "full"
    assert _find_pointless_pass_window(match)
    before = match.session.step_count
    assert service._auto_pass(match) == 0
    assert match.session.step_count == before
    # 切换到「仅响应可用时点」后立即生效：当前的无意义窗口被自动让过（可能连续多个）
    toggled = service.set_priority(view["match_id"], {"auto_pass": True, "revision": match.revision})
    assert toggled["auto_pass"] is True
    assert match.session.step_count > before
    assert match.log[-1]["actor"] == "自动让过"
