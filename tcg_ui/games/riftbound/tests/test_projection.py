"""视图投影与零泄露。"""

from __future__ import annotations

import json

import pytest

from ..backend.projection import VIEW_SEAT, build_view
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


def test_seat_view_hides_opponent_hand(session_factory, catalog) -> None:
    """对手席位只有手牌计数，没有牌面。"""
    session = session_factory(first_seat=0)
    desc = session.describe(0)
    view = build_view(desc, viewer_seat=0, view_mode=VIEW_SEAT, catalog=catalog, match_meta=_meta())
    assert "cards" in view["seats"][0]["hand"]
    assert "cards" not in view["seats"][1]["hand"]
    assert isinstance(view["seats"][1]["hand"]["count"], int)


def test_seat_view_hides_ai_ballot_and_hand(session_factory, catalog) -> None:
    """轮到 AI 时，人类席位看不到 AI 的选票与手牌。"""
    session = session_factory(first_seat=1)
    desc = session.describe(0)
    assert desc["active_seat"] == 1
    view = build_view(desc, viewer_seat=0, view_mode=VIEW_SEAT, catalog=catalog, match_meta=_meta())
    assert view["ballot"] is None
    assert "cards" not in view["seats"][1]["hand"]


def test_reject_unscoped_view(session_factory, catalog) -> None:
    """拒绝不属于单席位的投影"""
    with pytest.raises(ValueError, match="席位"):
        build_view(
            session_factory().describe(),
            viewer_seat=1,
            view_mode="god",
            catalog=catalog,
            match_meta=_meta(),
        )


def test_no_deck_order_in_view(session_factory, catalog) -> None:
    """视图里只有牌库计数，没有任何牌库顺序。"""
    session = session_factory()
    play_tactical(session, 10)
    view = build_view(
        session.describe(0),
        viewer_seat=0,
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta=_meta(),
    )
    for seat in view["seats"]:
        assert isinstance(seat["deck_count"], int)
        assert "deck_order" not in seat
        assert "deck_cards" not in seat
    blob = json.dumps(view, ensure_ascii=False)
    assert "deck_order" not in blob
    assert "deck_cards" not in blob


def test_xray_is_dropped_for_other_seat(session_factory, catalog) -> None:
    """席位视图下只保留自己视角的分析。"""
    session = session_factory()
    xray = {"available": True, "viewer_seat": 1, "public_winrate": 0.5}
    view = build_view(
        session.describe(0),
        viewer_seat=0,
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta=_meta(xray=xray),
    )
    assert view["xray"] is None
    mine = build_view(
        session.describe(1),
        viewer_seat=1,
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta=_meta(xray=xray),
    )
    assert mine["xray"] == xray


def test_candidates_have_chinese_labels(session_factory, catalog) -> None:
    """候选带中文标签与落点文案。"""
    session = session_factory()
    play_tactical(session, 2)
    desc = session.describe()
    view = build_view(
        desc,
        viewer_seat=desc["active_seat"],
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta=_meta(),
    )
    assert view["ballot"]["candidates"]
    for cand in view["ballot"]["candidates"]:
        assert cand["label_zh"]
        assert cand["kind_zh"]


def test_board_and_battlefields_projected(session_factory, catalog) -> None:
    """场上单位归属战场，基地单位归席位。"""
    session = session_factory()
    play_tactical(session, 30)
    view = build_view(
        session.describe(0),
        viewer_seat=0,
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta=_meta(),
    )
    zone_ids = {bf["zone_id"] for bf in view["battlefields"]}
    for bf in view["battlefields"]:
        assert all(unit.get("zone_id") in zone_ids for unit in bf["units"])
    assert len(view["battlefields"]) >= 1


def test_base_zone_ids(session_factory, catalog) -> None:
    """每个席位都带基地区域编号（落点高亮与拖拽要用）。"""
    session = session_factory()
    play_tactical(session, 20)
    view = build_view(
        session.describe(0),
        viewer_seat=0,
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta=_meta(),
    )
    assert view["seats"][0]["base_zone_id"] == 7
    assert view["seats"][1]["base_zone_id"] == 19


def test_amount_ballot_meta(session_factory, catalog) -> None:
    """数值选票带范围元数据。"""
    session = session_factory()
    for _ in range(400):
        desc = session.describe()
        if desc.get("done"):
            break
        if desc["choice_schema"]["kind"] == "Amount":
            view = build_view(
                desc,
                viewer_seat=desc["active_seat"],
                view_mode=VIEW_SEAT,
                catalog=catalog,
                match_meta=_meta(),
            )
            assert view["ballot"]["amount_meta"]["min"] >= 1
            return
        raw = session.pool.select_tactical_actions(0.0, 0.0)[0]
        session.apply((str(raw[0]), raw[1]))


def test_hidden_card_with_string_handle(session_factory, catalog) -> None:
    """盖伏牌的 handle 是字符串：投影不能崩，且盖伏牌进 hidden 列表。"""
    found = False
    for seed in (101, 202, 303, 404, 505, 606):
        session = session_factory(seed=seed, decks=(seed % 36, (seed + 3) % 36), first_seat=seed % 2)
        for _ in range(400):
            desc = session.describe()
            if desc.get("done"):
                break
            if any(isinstance(card.get("handle"), str) for card in desc.get("board") or []):
                found = True
                break
            raw = session.pool.select_tactical_actions(0.0, 0.0)[0]
            session.apply((str(raw[0]), raw[1]))
        if found:
            break
    assert found, "没有构造出带盖伏牌的局面"
    desc = session.describe(0)
    view = build_view(desc, viewer_seat=0, view_mode=VIEW_SEAT, catalog=catalog, match_meta=_meta())
    hidden = [card for bf in view["battlefields"] for card in bf["hidden"]]
    assert hidden
    assert all(card.get("back") is True for card in hidden)


def test_zone_destination_fallback_for_ride_the_wind_and_rule_zones(catalog) -> None:
    """0x2c0（御风而行选落点）等 5 类区域选择码在旧 DLL 缺失 destination 时能正确补齐落点与中文文案。"""
    desc = {
        "done": False,
        "active_seat": 0,
        "viewer_seat": 0,
        "request_id": 99,
        "turn": 13,
        "phase": "Main",
        "window": "Showdown(SeatId(0))",
        "scores": [5, 4],
        "resources": [
            {
                "seat": 0,
                "energy": 0,
                "power": [0] * 6,
                "wild_power": 0,
                "ready_runes": [0] * 6,
                "rune_totals": [0] * 6,
            }
        ],
        "zones": [
            {"seat": 0, "hand_count": 2, "deck_count": 25},
            {"seat": 1, "hand_count": 4, "deck_count": 20},
        ],
        "hand": [],
        "board": [
            {
                "handle": 42,
                "card_id": "riftbound:vex-cheerless",
                "name": "Vex - Cheerless",
                "controller": 0,
                "owner": 0,
                "zone_id": 7,
                "zone": "S0 base",
            },
        ],
        "battlefields": [
            {
                "zone_id": 23,
                "name": "Abandoned Hall",
                "card_id": "riftbound:abandoned-hall",
                "controller": 0,
                "scored": [False, False],
            },
            {
                "zone_id": 25,
                "name": "Salvation Cliff",
                "card_id": "riftbound:salvation-cliff",
                "controller": None,
                "scored": [False, True],
            },
        ],
        "chain": [],
        "choice_schema": {"kind": "Option", "candidate_count": 3},
        "prompt_context": {
            "card_id": "riftbound:ride-the-wind",
            "name": "Ride the Wind",
        },
        "candidates": [
            {
                "idx": 0,
                "action_kind": "RuleChoice",
                "kind_code": 0x2C0,
                "subject": {
                    "handle": 42,
                    "card_id": "riftbound:vex-cheerless",
                    "name": "Vex - Cheerless",
                },
                "target": None,
                "destination": None,
                "aux": 25,
            },
            {
                "idx": 1,
                "action_kind": "RuleChoice",
                "kind_code": 0x2C0,
                "subject": {
                    "handle": 42,
                    "card_id": "riftbound:vex-cheerless",
                    "name": "Vex - Cheerless",
                },
                "target": None,
                "destination": None,
                "aux": 7,
            },
            {
                "idx": 2,
                "action_kind": "RuleChoice",
                "kind_code": 261,
                "subject": None,
                "target": None,
                "destination": None,
                "aux": 23,
            },
        ],
    }
    view = build_view(desc, viewer_seat=0, view_mode=VIEW_SEAT, catalog=catalog, match_meta=_meta())
    ballot = view["ballot"]
    assert ballot is not None
    c0, c1, c2 = ballot["candidates"]
    assert c0["kind"] == "ChooseSpellZone"
    assert c0["destination"]["zone_id"] == 25
    assert "Salvation Cliff" in c0["label_zh"]
    assert c1["destination"]["zone_id"] == 7
    assert "我方基地" in c1["label_zh"]
    assert c2["kind"] == "ChooseTokenDestination"
    assert c2["destination"]["zone_id"] == 23
    assert "目标区域" in ballot["guidance"]["title"]
