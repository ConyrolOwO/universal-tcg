"""本机 HTTP、SSE、同机交接、复盘授权和真实原生对局验证"""

from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from urllib.parse import quote

import pytest

from ..backend.__main__ import build_service
from ..backend.config import M1_MODEL_ID, STATIC_ROOT
from ..backend.engine.actions import action_to_json
from ..backend.http.server import WorkbenchHandler, WorkbenchServer


class _Client:
    def __init__(self, port):
        self.port = port
        self.conn = HTTPConnection("127.0.0.1", port, timeout=24)
        self.cookies = {}

    def _headers(self):
        return {
            "Cookie": "; ".join(self.cookies.values()),
            "Content-Type": "application/json",
        }

    def fetch(self, path, payload=None, *, status=200, method=None):
        self.conn.request(
            method or ("GET" if payload is None else "POST"),
            "/api/v1" + path,
            None if payload is None else json.dumps(payload),
            self._headers(),
        )
        res = self.conn.getresponse()
        data = json.loads(res.read())
        assert res.status == status, (res.status, path, data.get("error"))
        if value := res.getheader("Set-Cookie"):
            assert "HttpOnly" in value and "SameSite=Strict" in value
            self.cookies[data["match_id"]] = value.split(";", 1)[0]
        return data

    @contextmanager
    def events(self, path, seat):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(
                "GET",
                "/api/v1" + path + f"/events?seat={seat}",
                headers=self._headers(),
            )
            response = conn.getresponse()
            assert response.status == 200
            assert response.getheader("Content-Type").startswith("text/event-stream")
            yield response
        finally:
            conn.close()


def _state(response):
    while True:
        line = response.readline()
        assert line, "事件流意外中止"
        if line == b"event: state\n":
            return json.loads(response.readline().removeprefix(b"data: "))


@contextmanager
def _server(tmp_path, monkeypatch, *, ai=False):
    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path))
    monkeypatch.delenv("RIFTBOUND_WORKBENCH_NO_AI", raising=False)
    service, jobs, cfg = build_service("127.0.0.1", 0, warmup=False, no_ai=not ai)
    with WorkbenchServer(("127.0.0.1", 0), WorkbenchHandler) as server:
        server.service, server.jobs, server.cfg = service, jobs, cfg
        server.catalog = service._catalog
        server.static_root = STATIC_ROOT
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = _Client(server.server_port)
        try:
            yield service, client
        finally:
            client.conn.close()
            server.shutdown()
            service.shutdown()
            jobs.shutdown()
            thread.join(5)


def _restricted(doc):
    if isinstance(doc, dict):
        assert not (
            {
                "seed",
                "history",
                "deck_indices",
                "decisions",
                "deck_order",
                "deck_cards",
                "privileged",
                "training",
                "private_state",
                "deck_top",
                "session",
            }
            & doc.keys()
        )
        for value in doc.values():
            _restricted(value)
    elif isinstance(doc, list):
        for value in doc:
            _restricted(value)


def _seat(view, seat):
    _restricted(view)
    assert view["viewer_seat"] == seat
    assert view["view_mode"] == "seat"
    assert "cards" not in view["seats"][1 - seat]["hand"]
    assert view["seats"][1 - seat]["deck"]["id"] == ""
    if view["active_seat"] != seat:
        assert not view["ballot"]
    if view["handoff_seat"] is not None:
        assert "cards" not in view["seats"][seat]["hand"]
        assert not view["ballot"] and not view["xray"] and not view["log"]


def _start(client, **extra):
    view = client.fetch(
        "/matches",
        {
            "mode": "hotseat",
            "first_seat": 0,
            "auto_pass": False,
            "deck0": "budapest-04",
            "deck1": "budapest-05",
            **extra,
        },
        status=201,
    )
    return "/matches/" + view["match_id"], view


def _action(view, kind="set", payload=None):
    return {
        "revision": view["revision"],
        "request_id": view["ballot"]["request_id"],
        "seat": view["viewer_seat"],
        "kind": kind,
        "payload": [] if payload is None else payload,
    }


def test_workshop_roundtrip_and_ownership(tmp_path, monkeypatch):
    """在临时工作区编辑和删除牌组，不改动赛事牌表"""
    with _server(tmp_path, monkeypatch) as (_, client):
        assert client.fetch("/health")["engine"]["viewer_public_projection"]
        cfg = client.fetch("/config")
        assert not cfg["engine"]["ai_enabled"]
        assert cfg["default_model"] == "human"
        assert "pve" not in cfg["modes"]
        assert client.fetch("/catalog")
        assert len(client.fetch("/decks")["decks"]) == 36
        template = client.fetch("/decks/budapest-04")
        assert len(template["main"]) == 40 and template["champion"] in template["main"]
        draft = {**template, "name": "测试 组牌"}
        created = client.fetch("/decks", draft, status=201)
        route = "/decks/" + quote(created["id"])
        actual = client.fetch(route)
        assert sorted(actual["main"]) == sorted(draft["main"])
        assert actual["name"] == draft["name"]
        invalid = {**draft, "legend": draft["runes"][0]}
        assert "原生规则" in client.fetch("/decks", invalid, status=422)["error"]
        assert client.fetch(route) == actual
        assert _start(client, deck0=created["id"])[1]["seats"][0]["deck"]["id"] == created["id"]
        assert client.fetch(route, method="DELETE")["deleted"]
        assert not client.fetch("/decks/budapest-04", method="DELETE")["deleted"]
        client.fetch(route, status=404)
        client.fetch("/matches", {"mode": "pve"}, status=503)


def test_seat_cookie_handoff_and_revision(tmp_path, monkeypatch):
    """复用本机浏览器凭据恢复，跨席查询、重复写入和无凭据订阅均被拒绝"""
    with _server(tmp_path, monkeypatch) as (_, client):
        path, initial = _start(client)
        _seat(initial, 0)
        guest = _Client(client.port)
        try:
            for route in ("", "/events", "/export"):
                guest.fetch(path + route, status=403)
        finally:
            guest.conn.close()
        for route in (
            "?view=god",
            "?seat=1",
            "/events?seat=1",
            "/export?seat=1",
            "/preview?step=0&revision=0&seat=1",
        ):
            client.fetch(path + route, status=403)
        client.fetch(path + "/view", {"enabled": True, "revision": 0}, status=403)
        action = _action(initial)
        for field, expected in [("revision", 409), ("request_id", 409), ("seat", 403)]:
            invalid = action.copy()
            invalid.pop(field)
            client.fetch(path + "/actions", invalid, status=expected)
        client.fetch(path + "/actions", {**action, "seat": 1}, status=403)
        client.fetch(path + "/actions", {**action, "revision": False}, status=409)
        client.fetch(path + "/actions", {**action, "request_id": 9999}, status=409)
        client.fetch(path + "/ballot/prefix", {**action, "prefix": []})
        client.fetch(path + "/ballot/prefix", {**action, "prefix": [], "seat": 1}, status=403)
        assert client.fetch(path) == initial
        with client.events(path, 0) as stream:
            assert _state(stream) == initial
            blocked = client.fetch(path + "/actions", action)
            _seat(blocked, 0)
            assert blocked["handoff_seat"] == 1
            assert blocked == _state(stream) == client.fetch(path)
            client.fetch(path + "/actions", action, status=409)
            client.fetch(path + "/handoff", {"seat": 1, "revision": 0}, status=409)
            rev = blocked["revision"]
            client.fetch(path + "/handoff", {"seat": 0, "revision": rev}, status=403)
            client.fetch(path + "/preview?step=0&revision=" + str(rev), status=403)
            after = client.fetch(path + "/handoff", {"seat": 1, "revision": rev})
            _seat(after, 1)
            assert "cards" in after["seats"][1]["hand"] and after["ballot"]
            assert after["revision"] > rev
            assert b"event: state" not in stream.read()
        client.fetch(path + "?seat=0", status=403)
        client.fetch(path + "/events?seat=0", status=403)
        with client.events(path, 1) as stream:
            assert _state(stream) == after
        restricted = client.fetch(path + "/export")
        _seat(restricted, 1)
        assert restricted["scope"] == "seat"
        client.fetch("/replays/import", restricted, status=422)
        for route in ("/export", "/fork", "/undo", "/takeover"):
            client.fetch(
                path + route,
                {"authorize_full_replay": True, "revision": after["revision"]},
                status=403,
            )
        client.fetch(path + "/preview?step=0", status=409)
        assert client.fetch(path) == after


def test_terminal_replay_and_isolated_branch(tmp_path, monkeypatch):
    """经真实 HTTP 将原生对局推进至终局，验证授权复盘和独立分叉"""
    with _server(tmp_path, monkeypatch) as (service, client):
        seed = 2**62 + 129
        monkeypatch.setattr("secrets.randbits", lambda _: seed)
        path, v = _start(client)
        session = service._get(v["match_id"]).session
        for _ in range(1500):
            _seat(v, v["viewer_seat"])
            if v["done"]:
                break
            if v["handoff_seat"] is not None:
                v = client.fetch(
                    path + "/handoff",
                    {"revision": v["revision"], "seat": v["handoff_seat"]},
                )
                continue
            action = session.pool.select_tactical_actions(0.0, 0.0)[0]
            kind, value = action_to_json(action)
            v = client.fetch(path + "/actions", _action(v, kind, value))
        assert v["done"] and v["winner_seat"] in (0, 1)
        _restricted(client.fetch(path + "/export"))
        auth = {"revision": v["revision"], "authorize_full_replay": True}
        client.fetch(path + "/export", {"revision": v["revision"]}, status=403)
        client.fetch(path + "/export", {**auth, "revision": 0}, status=409)
        complete = client.fetch(path + "/export", auth)
        assert complete["scope"] == "full_replay"
        assert complete["session"]["seed"] == str(seed)
        for invalid in (True, -1, 1.0, "1.0", "+9", "９", "9e1", str(2**64)):
            bad = {**complete, "session": {**complete["session"], "seed": invalid}}
            client.fetch("/replays/import", bad, status=422)
        original = {**complete, "session": {**complete["session"], "seed": seed}}
        legacy = client.fetch("/replays/import", {"replay": original, "step": 1}, status=201)
        assert service._get(legacy["match_id"]).session.seed == seed
        assert len(complete["session"]["history"]) == v["step"]
        client.fetch("/replays/import", {**complete, "pack_sha256": "0" * 64}, status=422)
        client.fetch("/replays/import", {**complete, "deck_file_sha256": ["0" * 64] * 2}, status=409)
        imported = client.fetch("/replays/import", complete, status=201)
        replay = "/matches/" + imported["match_id"]
        _seat(imported, 0)
        assert imported["done"] and imported["scores"] == v["scores"]
        assert imported["winner_seat"] == v["winner_seat"]
        version = imported["revision"]
        preview = client.fetch(replay + f"/preview?revision={version}&step=1&seat=0")
        _seat(preview, 0)
        assert not preview["ballot"] and preview["step"] == 1
        client.fetch(replay + "/actions", {"revision": version}, status=403)
        client.fetch(
            replay + "/fork",
            {"revision": version, "from_step": v["step"] + 1},
            status=422,
        )
        fork = client.fetch(replay + "/fork", {"revision": version, "from_step": 1}, status=201)
        assert fork["step"] == 1 and fork["ballot"]
        client.fetch("/matches/" + fork["match_id"] + "/actions", _action(fork))
        assert client.fetch(replay) == imported
        assert client.fetch(path) == v


@pytest.mark.parametrize("opponent", ["tactical", M1_MODEL_ID])
def test_pve_private_ai_turn(tmp_path, monkeypatch, opponent):
    """人机局只向人类席位发送视图，即使 AI 正在行动"""
    with _server(tmp_path, monkeypatch, ai=True) as (_, client):
        path, view = _start(
            client,
            mode="pve",
            opponent=opponent,
            human_seat=0,
            auto_ai=False,
            search_budget="step_greedy" if opponent == M1_MODEL_ID else "",
        )
        after = client.fetch(path + "/actions", _action(view))
        _seat(after, 0)
        assert after["active_seat"] == 1
        client.fetch(path + "?seat=1", status=403)
        client.fetch(path + "/analyze", {"revision": after["revision"]}, status=403)
        job = client.fetch(path + "/ai/step", {"revision": after["revision"], "steps": 1})
        for _ in range(400):
            result = client.fetch("/jobs/" + job["id"])
            if result["status"] not in ("running", "queued"):
                break
            time.sleep(0.05)
        assert result["status"] == "succeeded"
        ready = client.fetch(path)
        assert ready["step"] > after["step"]
        _seat(ready, 0)
