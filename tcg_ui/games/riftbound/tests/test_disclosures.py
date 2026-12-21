"""按观看席位验证展示快照、实时牌面、选票与对局日志。"""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import patch

import pytest

from ..backend.engine.session import EngineSession
from ..backend.projection import VIEW_SEAT, build_view
from ..backend.service import PermissionDenied


def _description():
    crab = {"card_id": "riftbound:scuttle-crab", "name": "Scuttle Crab", "energy": 1}
    shown = {"card_id": "riftbound:sabotage", "name": "Sabotage", "handle": 9}
    return {
        "viewer_seat": 0,
        "active_seat": 1,
        "turn": 7,
        "hand": [dict(crab, handle=1)],
        "zones": [
            {"seat": 0, "hand_count": 1},
            {"seat": 1, "hand_count": 3, "visible_hand": [shown]},
        ],
        "battlefields": [{"zone_id": 23}],
        "board": [
            dict(crab, zone_id=23, controller=1, handle=2),
            dict(
                crab,
                zone_id=23,
                controller=0,
                handle=3,
                hidden_back=True,
                revealed_to_viewer=True,
            ),
            dict(
                crab,
                zone_id=23,
                controller=1,
                handle="back:placed:1",
                hidden_back=True,
                revealed_to_viewer=True,
            ),
            {
                "zone_id": 23,
                "controller": 1,
                "handle": "back:placed:2",
                "hidden_back": True,
            },
        ],
        "information_events": [
            {
                "seq": 0,
                "kind": "hand_revealed",
                "player": 1,
                "cards": [crab, crab],
                "item_id": 4,
            },
            {
                "seq": 1,
                "kind": "facedown_viewing_granted",
                "player": 1,
                "viewer": 0,
                "turn": 7,
            },
            {"seq": 2, "kind": "hand_reveal_ended", "player": 1, "item_id": 4},
            {
                "seq": 3,
                "kind": "deck_top_revealed",
                "player": 1,
                "card": crab,
                "item_id": 5,
            },
            {
                "seq": 4,
                "kind": "inspected_deck_card_revealed",
                "player": 0,
                "card": crab,
                "item_id": 6,
            },
        ],
        "known_deck_positions": [dict(crab, seat=0, slot=0)],
    }


def _view(desc, catalog, seat=0):
    return build_view(
        desc,
        viewer_seat=seat,
        view_mode=VIEW_SEAT,
        catalog=catalog,
        match_meta={"step": 33, "event_times": {0: (7, 26)}},
    )


def test_live_faces_are_separate_from_snapshot_and_known_positions(catalog) -> None:
    """展示结束后保留重复牌快照，当前牌面与盖伏授权仍跟随引擎"""
    desc = _description()
    view = _view(desc, catalog)
    assert view["ballot"] is None
    own, other = view["seats"]
    assert own["hand"]["cards"][0]["name"] == "迅捷蟹"
    assert other["hand"]["count"] == 3 and "cards" not in other["hand"]
    assert [c["handle"] for c in other["hand"]["revealed_cards"]] == [9]
    field = view["battlefields"][0]
    assert [c["handle"] for c in field["units"]] == [2]
    mine, revealed, unknown = field["hidden"]
    for face in (mine, revealed):
        assert face["facedown"] and face["revealed_to_viewer"] and face["name"] == "迅捷蟹"
        assert not face.get("back")
    assert unknown == {
        "handle": "back:placed:2",
        "back": True,
        "facedown": True,
        "revealed_to_viewer": False,
        "controller": 1,
    }
    info = view["disclosures"]
    assert info["active_facedown_view"]
    assert [event["seq"] for event in info["events"]] == list(range(5))
    assert info["events"][0]["summary_zh"].count("迅捷蟹") == 2
    for event in info["events"][3:]:
        assert "迅捷蟹" in event["summary_zh"] and event["cards"][0]["energy"] == 1
    top = info["known_deck_positions"][0]
    assert (top["seat"], top["slot"], top["name"]) == (0, 0, "迅捷蟹")
    desc["turn"] += 1
    desc["known_deck_positions"] = []
    desc["zones"][1]["visible_hand"] = []
    desc["board"] = []
    later = _view(desc, catalog)
    assert later["seats"][1]["hand"] == {"count": 3}
    assert not later["disclosures"]["active_facedown_view"]
    assert not later["disclosures"]["known_deck_positions"]
    snap = later["disclosures"]["latest_opp_hand_reveal"]
    assert (snap["turn"], snap["step"], snap["seq"], snap["player"]) == (7, 26, 0, 1)
    assert [c["name"] for c in snap["cards"]] == ["迅捷蟹", "迅捷蟹"]


@pytest.mark.parametrize("source", ["riftbound:bone-skewer", "riftbound:insightful-investigator"])
def test_revealed_hand_prompt_uses_projected_source_and_subject(catalog, source) -> None:
    """用合成选票验证尚无可执行牌效的来源也能按统一协议显示中文提示"""
    desc = _description()
    shown = desc["zones"][1]["visible_hand"][0]
    desc.update(
        active_seat=0,
        choice_schema={"kind": "Option"},
        prompt_context={"card_id": source},
        candidates=[{"idx": 0, "action_kind": "PickRevealedHand", "subject": shown}],
    )
    ballot = _view(desc, catalog)["ballot"]
    assert catalog.name(source) in ballot["guidance"]["title"]
    assert catalog.name(shown["card_id"]) in ballot["candidates"][0]["label_zh"]


def test_foreign_description_cannot_be_relabelled_as_viewer(catalog) -> None:
    """把行动席描述误传给另一席时也不下发任何私有牌面或选票"""
    desc = _description()
    desc.update(
        active_seat=0,
        choice_schema={"kind": "Option"},
        candidates=[{"idx": 0, "subject": desc["hand"][0]}],
    )
    with pytest.raises(ValueError, match="席位"):
        _view(desc, catalog, 1)
    del desc["viewer_seat"]
    with pytest.raises(ValueError, match="席位"):
        _view(desc, catalog, 0)


def test_unsupported_bridge_is_rejected_without_retry(monkeypatch, session_factory, catalog) -> None:
    """旧版 DLL 只接受位置参数，非行动席不能把行动方的手牌当成自己的手牌"""
    session = session_factory()
    calls = []

    class LegacyPool:
        """模拟没有席位参数的旧桥接"""

        def describe_public_slot(self, slot):
            """返回旧桥接的单席描述"""
            calls.append(slot)
            return json.dumps(
                {
                    "active_seat": 1,
                    "zones": [{"seat": 0}, {"seat": 1}],
                    "hand": [{"card_id": "private"}],
                    "prompt_context": {"name": "private"},
                    "choice_schema": {"kind": "Set"},
                    "candidates": [{"idx": 0, "name": "private"}],
                }
            )

    monkeypatch.setattr(session, "_pool", LegacyPool())
    with pytest.raises(TypeError):
        session.describe(0)
    assert calls == []


def test_mulligan_switches_ballot_but_keeps_own_hand(session_factory, catalog) -> None:
    """用实际动态库验证双席起手、缓存和撤销后的选票边界"""
    session: EngineSession = session_factory(first_seat=1)
    actor, waiting = session.describe(), session.describe(0)
    assert actor == session.describe(1)
    assert waiting["active_seat"] == 1 and waiting["viewer_seat"] == 0
    assert waiting["candidates"] == [] and waiting["prompt_context"] is None
    assert waiting["choice_schema"] is waiting["set_prefix_legality"] is None
    before = _view(waiting, catalog)
    assert len(before["seats"][0]["hand"]["cards"]) == 4
    assert before["seats"][1]["hand"] == {"count": 4}
    session.apply(("set", []))
    assert session.describe(0)["hand"] == waiting["hand"]
    assert session.describe(0)["candidates"] and not session.describe(1)["candidates"]
    session.undo_to(0)
    assert session.describe(0) == waiting and session.describe(1) == actor


@pytest.fixture
def service(local_service):
    """绑定真实桥和隔离数据目录"""
    return local_service


def _seat_view(service, mid, seat):
    """两个独立观看身份使用同一原生会话"""
    match = service._matches[mid]
    scoped = replace(match, mode="pve", human_seat=seat, viewer=seat)
    return service.view(scoped, VIEW_SEAT, seat)


def _submit(service, mid, action, payload):
    view = service.get_match(mid)
    if view["handoff_seat"] is not None:
        view = service.handoff(mid, {"seat": view["handoff_seat"], "revision": view["revision"]})
    return service.submit_action(
        mid,
        {
            "kind": action,
            "payload": payload,
            "request_id": view["ballot"]["request_id"],
            "revision": view["revision"],
            "seat": view["viewer_seat"],
        },
    )


def _play_until(service, seed, kind):
    """用赛事卡组镜像对局，按实际合法选票推进直到首次触发指定事件。"""
    with patch("secrets.randbits", return_value=seed):
        view = service.create_match(
            {
                "mode": "hotseat",
                "deck0": "manila-13",
                "deck1": "manila-13",
                "seed": seed,
                "first_seat": 0,
                "auto_pass": False,
                "engine": {"fold_forced_single": True, "fold_equivalent_runes": True},
            }
        )
    mid = view["match_id"]
    match = service._matches[mid]
    for _ in range(40):
        action, payload = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
        _submit(service, mid, action, payload)
        if any(e["kind"] == kind for e in match.session.describe(0)["information_events"]):
            return mid
    pytest.fail(f"未触发 {kind}")


def test_scuttle_crab_during_other_seat_action_and_rewind(service) -> None:
    """迅捷蟹在对方窗口结算，核对私有授权、事件时刻、分叉、导出与悔棋"""
    mid = _play_until(service, 303, "facedown_viewing_granted")
    owner = _seat_view(service, mid, 0)
    other = _seat_view(service, mid, 1)
    assert owner["active_seat"] == 1 and owner["ballot"] is None
    assert owner["seats"][0]["hand"]["cards"] and other["seats"][0]["hand"].keys() == {"count"}
    assert set(owner["seats"][1]["hand"]) == {"count"}
    assert owner["disclosures"]["active_facedown_view"]
    assert not other["disclosures"]["active_facedown_view"]
    snap = owner["disclosures"]["latest_opp_hand_reveal"]
    assert snap["step"] == owner["step"] and snap["turn"] == owner["turn"]
    assert sorted(c["card_id"] for c in snap["cards"]) == sorted(
        c["card_id"] for c in other["seats"][1]["hand"]["cards"]
    )
    assert not other["disclosures"]["latest_opp_hand_reveal"]
    text = next(row["text"] for row in owner["log"] if "展示手牌（共" in row["text"])
    assert all(c["name"] in text for c in snap["cards"])
    grant = "本回合可查看对手正面朝下的卡牌"
    assert sum(row["text"] == grant for row in owner["log"]) == 1
    assert grant not in json.dumps(other, ensure_ascii=False)
    with pytest.raises(PermissionDenied):
        service.fork(mid, {"revision": owner["revision"]})
    with pytest.raises(PermissionDenied):
        service.undo(mid, {"revision": owner["revision"]})
    assert service.get_match(mid)["revision"] == owner["revision"]


def test_sabotage_candidates_match_clickable_revealed_cards(service) -> None:
    """破坏的选票与可点击的对手手牌使用同一观察内的句柄与中文名"""
    mid = _play_until(service, 777, "hand_revealed")
    selecting = _seat_view(service, mid, 1)
    shown = selecting["seats"][0]["hand"]
    assert len(shown["revealed_cards"]) == shown["count"] and "cards" not in shown
    faces = {card["handle"]: card for card in shown["revealed_cards"]}
    ballot = selecting["ballot"]
    assert "从对手展示的手牌中选择一张" in ballot["guidance"]["title"]
    assert ballot["candidates"]
    for candidate in ballot["candidates"]:
        assert candidate["kind"] == "PickRevealedHand"
        subject = candidate["subject"]
        card = faces[subject["handle"]]
        assert subject["card_id"] == card["card_id"]
        assert subject["name"] == card["name"] and card["name"] in candidate["label_zh"]
    target = _seat_view(service, mid, 0)
    assert target["ballot"] is None and set(target["seats"][1]["hand"]) == {"count"}
    _submit(service, mid, "option", ballot["candidates"][0]["idx"])
    after = _seat_view(service, mid, 1)
    assert after["disclosures"]["latest_opp_hand_reveal"] == selecting["disclosures"]["latest_opp_hand_reveal"]
