"""Wave 0 外部 HTTP 适配器默认 120s 超时与可选开闭表上下文回归测试"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from tcg_ui.games.riftbound.backend.agents.base import ChooseOptions, Position
from tcg_ui.games.riftbound.backend.agents.external import DEFAULT_EXTERNAL_TIMEOUT, ExternalHttpAdapter


def test_external_http_adapter_timeout_env_and_optional_context(monkeypatch):
    """核验外部适配器默认 120s 超时、环境变量覆盖以及可选开闭表与规则上下文透传"""
    monkeypatch.delenv("TCG_EXTERNAL_TIMEOUT", raising=False)
    adapter_default = ExternalHttpAdapter("ext", "默认", "http://127.0.0.1:9999/choose")
    assert adapter_default.timeout == DEFAULT_EXTERNAL_TIMEOUT == 120.0

    monkeypatch.setenv("TCG_EXTERNAL_TIMEOUT", "45.5")
    adapter_env = ExternalHttpAdapter("ext", "环境", "http://127.0.0.1:9999/choose")
    assert adapter_env.timeout == 45.5
    adapter_explicit = ExternalHttpAdapter("ext", "显式", "http://127.0.0.1:9999/choose", timeout=18.0)
    assert adapter_explicit.timeout == 18.0

    monkeypatch.setenv("TCG_EXTERNAL_TIMEOUT", "-5")
    with pytest.raises(ValueError, match="超时"):
        ExternalHttpAdapter("ext", "非法", "http://127.0.0.1:9999/choose")
    monkeypatch.delenv("TCG_EXTERNAL_TIMEOUT", raising=False)

    with pytest.raises(ValueError, match="decklist_visibility"):
        ExternalHttpAdapter("ext", "非法表", "http://127.0.0.1:9999/choose", decklist_visibility="secret")

    captured: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"action":["option",0]}')

        def log_message(self, *_args):
            return

    with HTTPServer(("127.0.0.1", 0), Handler) as stub:
        t = threading.Thread(target=stub.serve_forever, daemon=True)
        t.start()
        try:
            pos = Position(
                step=1,
                acting_seat=0,
                state={"active_seat": 0, "viewer_seat": 0, "hand": [], "zones": [{}, {}]},
            )
            a_plain = ExternalHttpAdapter("plain", "原版", f"http://127.0.0.1:{stub.server_port}/choose")
            a_plain.choose_action(pos, a_plain.budgets[0], ChooseOptions())
            a_ctx = ExternalHttpAdapter(
                "ctx",
                "闭表",
                f"http://127.0.0.1:{stub.server_port}/choose",
                decklist_visibility="closed",
                rules_context={"payment_version": 2, "suppress_basic_runes": True},
            )
            a_ctx.choose_action(pos, a_ctx.budgets[0], ChooseOptions())
        finally:
            stub.shutdown()
            t.join(5)

    assert set(captured[0]) == {"agent", "budget", "acting_seat", "state"}
    assert captured[1]["decklist_visibility"] == "closed"
    assert captured[1]["rules_context"] == {"payment_version": 2, "suppress_basic_runes": True}
