"""单位状态解码、候选可负担性与选票指引。"""

from __future__ import annotations

from ..backend.projection import (
    VIEW_SEAT,
    build_view,
    candidate_affordable,
    human_has_option,
)
from ..backend.statuses import decode_unit_statuses
from .conftest import play_tactical


def _meta(**extra):
    base = {
        "match_id": "m",
        "mode": "pve",
        "step": 0,
        "seats": [{}, {}],
        "log": [],
        "winrate": [],
        "xray": None,
        "can": {},
        "thinking": None,
    }
    base.update(extra)
    return base


def _card_ids(cfg, bridge):
    pool = bridge.RiftboundEnvPool(str(cfg.pack_path), str(cfg.tournament_decks_dir), 1, enable_privileged=False)
    return list(pool.card_ids())


def test_decode_unit_statuses_covers_board_units(cfg, bridge, session_factory) -> None:
    """场上每个单位都能匹配到一行状态。"""
    session = session_factory()
    play_tactical(session, 40)
    desc = session.describe(0)
    units = [c for c in desc.get("board") or [] if "unit" in (c.get("card_types") or [])]
    assert units
    statuses = decode_unit_statuses(desc, session.observe_public(), _card_ids(cfg, bridge))
    for card in units:
        assert int(card["handle"]) in statuses
        entry = statuses[int(card["handle"])]
        assert set(entry) == {"buff", "empowered", "stunned", "in_combat", "attacking"}
        assert isinstance(entry["buff"], int)
        assert isinstance(entry["stunned"], bool)


def test_view_exposes_combat_might_and_statuses(cfg, bridge, session_factory, catalog) -> None:
    """视图带实时战力（战力 − 伤害）与状态。"""
    session = session_factory()
    play_tactical(session, 40)
    desc = session.describe(0)
    statuses = decode_unit_statuses(desc, session.observe_public(), _card_ids(cfg, bridge))
    view = build_view(
        desc,
        viewer_seat=0,
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta=_meta(),
        statuses=statuses,
    )
    for seat in view["seats"]:
        for card in seat["base"]:
            assert card["combat_might"] == card["might"] - card["damage"]
            if "unit" in (card.get("card_types") or []):
                assert set(card["statuses"]) == {
                    "buff",
                    "empowered",
                    "stunned",
                    "in_combat",
                    "attacking",
                }


def test_view_exposes_affordability_and_guidance(session_factory, catalog) -> None:
    """候选带可负担标记，选票带「现在要做什么」指引。"""
    session = session_factory()
    view = build_view(
        session.describe(0),
        viewer_seat=0,
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta=_meta(),
    )
    ballot = view["ballot"]
    assert ballot["guidance"]["title"]
    assert all(isinstance(c["affordable"], bool) for c in ballot["candidates"])


def test_candidate_affordable() -> None:
    """V136 已校验减费和回收，在本地按就绪符文二次过滤会丢掉合法响应。"""
    res = {
        "energy": 0,
        "ready_runes": [0, 1, 1, 0, 0, 0],
        "power": [0, 0, 0, 0, 0, 0],
        "wild_power": 0,
    }
    assert candidate_affordable({"cost": {"energy": 2, "power": 0}}, res) is True
    assert candidate_affordable({"cost": {"energy": 3, "power": 0}}, res) is True
    assert candidate_affordable({"cost": {"energy": 1, "power": 1}}, res) is True
    assert candidate_affordable({"cost": {"energy": 2, "power": 2}}, res) is True
    assert candidate_affordable({"cost": None}, res) is True


def test_human_has_option() -> None:
    """资源动作 / 让过 / 结束回合不算有意义的行动。"""
    res = {
        "energy": 0,
        "ready_runes": [0, 0, 0, 0, 0, 0],
        "power": [0] * 6,
        "wild_power": 0,
    }
    desc = {
        "active_seat": 0,
        "resources": [{"seat": 0, **res}],
        "candidates": [
            {"action_kind": "ExhaustRune", "cost": None},
            {"action_kind": "RecycleRune", "cost": None},
            {"action_kind": "Pass", "cost": None},
        ],
    }
    assert human_has_option(desc) is False
    desc["candidates"].append({"action_kind": "PlaySpell", "cost": {"energy": 1, "power": 0}})
    assert human_has_option(desc) is True  # 引擎已确认可响应，不能自动让过。
    desc["resources"][0]["ready_runes"] = [1, 0, 0, 0, 0, 0]
    assert human_has_option(desc) is True
