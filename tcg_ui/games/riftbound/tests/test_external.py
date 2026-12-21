"""外部对战代理仅获得本席可见的单步投影"""

import json
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ..backend.agents.base import AgentUnavailable, Analysis, ChooseOptions, Decision, Position
from ..backend.agents.external import ExternalHttpAdapter
from .test_api import _action, _restricted, _server, _start


def test_local_http_adapter_is_scoped_to_one_seat(session_factory):
    """捕获真实 POST 载荷，拒绝错误席位且不暴露镜像内部状态"""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        """接收隔离测试中的单步建议请求"""

        def do_POST(self):
            """原样记录接收的 JSON，返回保留起手"""
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"action":["set",[]]}')

        def log_message(self, *args):
            """本机测试不记录访问日志"""

    with HTTPServer(("127.0.0.1", 0), Handler) as stub:
        thread = threading.Thread(target=stub.serve_forever, daemon=True)
        thread.start()
        try:
            adapter = ExternalHttpAdapter("test", "测试对手", f"http://127.0.0.1:{stub.server_port}/choose")
            session = session_factory()
            session.apply(("set", []))
            with pytest.raises(AgentUnavailable):
                Position.from_projection(session.describe(0), 0, session.step_count)
            position = Position.from_projection(session.describe(1), 1, session.step_count)
            decision = adapter.choose_action(position, adapter.budgets[0], ChooseOptions())
            session.validate(decision.action)
        finally:
            stub.shutdown()
            thread.join(5)
    assert len(requests) == 1
    packet = requests[0]
    assert set(packet) == {"agent", "budget", "acting_seat", "state"}
    _restricted(packet)
    assert "recent_history" not in packet["state"]
    assert packet["acting_seat"] == packet["state"]["viewer_seat"] == 1
    assert packet["state"]["hand"] == session.describe(1)["hand"]
    assert not packet["state"]["zones"][0].get("visible_hand")
    with pytest.raises(ValueError, match="本机"):
        ExternalHttpAdapter("test", "测试对手", "https://example.invalid")


def test_ordinary_adapter_receives_independent_view_before_any_io(tmp_path, monkeypatch):
    """冒用已登记的教师名称，选牌与教练调用仍只获得独立的当前席位投影。"""
    received = []

    class Probe(ExternalHttpAdapter):
        """截获服务提交给普通适配器的实参。"""

        family = "feat4"

        def choose_action(self, ctx, budget, opts):
            """记录实际决策参数。"""
            received.append((ctx, opts))
            return Decision(("set", []))

        def analyze(self, ctx, budget, opts):
            """记录实际分析参数。"""
            received.append((ctx, opts))
            return Analysis(self.id, self.name, ctx.acting_seat, budget.id)

    with _server(tmp_path, monkeypatch, ai=True) as (service, client):
        adapter = Probe("tactical", "战术教师", "http://127.0.0.1:1/unused")
        monkeypatch.setitem(service._registry._adapters, adapter.id, adapter)
        assert not service._registry.is_trusted(adapter)
        path, view = _start(client, mode="pve", opponent=adapter.id, human_seat=0, auto_ai=False)
        session = service._get(view["match_id"]).session
        for seat, command in enumerate(("/analyze", "/ai/step")):
            cached = session.describe(seat)
            hand = list(cached["hand"])
            job = client.fetch(path + command, {"revision": view["revision"], "agent_id": adapter.id, "steps": 1})
            for _ in range(100):
                result = client.fetch("/jobs/" + job["id"])
                if result["status"] not in ("queued", "running"):
                    break
                time.sleep(0.05)
            assert result["status"] == "succeeded"
            ctx, opts = received[seat]
            assert type(ctx) is Position and type(opts) is ChooseOptions
            assert set(asdict(ctx)) == {"step", "acting_seat", "state"}
            assert set(asdict(opts)) == {"top_k"}
            _restricted(asdict(ctx))
            assert ctx.acting_seat == ctx.state["viewer_seat"] == ctx.state["active_seat"] == seat
            assert ctx.step == view["step"]
            assert not ctx.state["zones"][1 - seat].get("visible_hand")
            assert "recent_history" not in ctx.state
            assert hand == ctx.state["hand"] and hand
            ctx.state["hand"].clear()
            assert cached["hand"] == hand
            if not seat:
                view = client.fetch(path + "/actions", _action(view))
        assert client.fetch(path)["step"] == 2
