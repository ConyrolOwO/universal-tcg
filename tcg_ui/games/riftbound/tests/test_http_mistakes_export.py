"""HTTP 错题库导出端点（GET/POST /mistakes）与真人标定元数据透传回归测试。"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

from tcg_ui.games.riftbound.backend.config import STATIC_ROOT
from tcg_ui.games.riftbound.backend.engine.actions import action_to_json
from tcg_ui.games.riftbound.backend.http.server import WorkbenchHandler, WorkbenchServer


class _HttpClient:
    """本机回环 HTTP 测试客户端，支持 JSON 与原始 NDJSON 响应校验。"""

    def __init__(self, port: int) -> None:
        self.port = port
        self.conn = HTTPConnection("127.0.0.1", port, timeout=24)
        self.cookies: dict[str, str] = {}

    def _headers(self, *, with_cookie: bool = True) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if with_cookie and self.cookies:
            headers["Cookie"] = "; ".join(self.cookies.values())
        return headers

    def raw(
        self,
        path: str,
        payload: dict | None = None,
        *,
        method: str | None = None,
        with_cookie: bool = True,
    ) -> tuple[int, dict[str, str], bytes]:
        self.conn.request(
            method or ("GET" if payload is None else "POST"),
            "/api/v1" + path,
            None if payload is None else json.dumps(payload),
            self._headers(with_cookie=with_cookie),
        )
        res = self.conn.getresponse()
        body = res.read()
        headers = {k.lower(): v for k, v in res.getheaders()}
        if (cookie := res.getheader("Set-Cookie")) and res.status == 201:
            data = json.loads(body)
            self.cookies[data["match_id"]] = cookie.split(";", 1)[0]
        return res.status, headers, body

    def json(
        self,
        path: str,
        payload: dict | None = None,
        *,
        status: int = 200,
        method: str | None = None,
        with_cookie: bool = True,
    ) -> dict:
        code, _, body = self.raw(path, payload, method=method, with_cookie=with_cookie)
        data = json.loads(body)
        assert code == status, (code, path, data.get("error"))
        return data


@contextmanager
def _live_server(tmp_path: Path, monkeypatch):
    import _tcg_ai_bridge

    import tcg_ui.games.riftbound.backend.__main__ as main_mod

    monkeypatch.setenv("RIFTBOUND_WORKBENCH_DIR", str(tmp_path / "wb"))
    monkeypatch.delenv("RIFTBOUND_WORKBENCH_NO_AI", raising=False)
    monkeypatch.setattr(main_mod, "load_bridge", lambda _cfg: _tcg_ai_bridge)
    service, jobs, cfg = main_mod.build_service("127.0.0.1", 0, warmup=False, no_ai=True)
    with WorkbenchServer(("127.0.0.1", 0), WorkbenchHandler) as server:
        server.service = service
        server.jobs = jobs
        server.cfg = cfg
        server.catalog = service._catalog
        server.static_root = STATIC_ROOT
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = _HttpClient(server.server_port)
        try:
            yield service, client
        finally:
            client.conn.close()
            server.shutdown()
            service.shutdown()
            jobs.shutdown()
            thread.join(5)


def _inject_analyses(service, match_id: str) -> tuple[int, int, int]:
    """向已推进对局注入 1 条本席错题、1 条本席弃权帧与 1 条对手席分析以检验过滤与零泄露。"""
    match = service._get(match_id)
    seat0_steps = [i for i, d in enumerate(match.session.decisions) if d.seat == 0]
    seat1_steps = [i for i, d in enumerate(match.session.decisions) if d.seat == 1]
    assert len(seat0_steps) >= 2 and len(seat1_steps) >= 1
    s_blunder, s_abstain, s_opp = seat0_steps[0], seat0_steps[1], seat1_steps[0]

    k0, p0 = action_to_json(match.session.history[s_blunder])
    k1, p1 = action_to_json(match.session.history[s_abstain])
    alt_action = {"kind": k0, "payload": (int(p0) + 1) if k0 == "option" else [0]}

    blunder_entry = {
        "step": s_blunder,
        "model_id": "v4_nemesis_v2_u13723",
        "viewer_seat": 0,
        "effective_budget": "m1_deep",
        "public_winrate": 0.55,
        "worlds": 4,
        "sims": 64,
        "belief": [],
        "best_action": alt_action,
        "search": {"worlds": 4, "completed_sims": 64},
        "top_candidates": [
            {
                "candidate_index": 99,
                "label_zh": "打出：关键反制",
                "prior": 0.55,
                "visit_share": 0.72,
                "q_mean": 0.68,
                "q_std": 0.015,
                "is_best": True,
                "is_resource": False,
                "worlds_visited": 4,
                "action": alt_action,
            },
            {
                "candidate_index": 0,
                "label_zh": "让过",
                "prior": 0.25,
                "visit_share": 0.28,
                "q_mean": 0.48,
                "q_std": 0.015,
                "is_best": False,
                "is_resource": False,
                "worlds_visited": 4,
                "action": {"kind": k0, "payload": p0},
            },
        ],
    }
    abstain_entry = {
        "step": s_abstain,
        "model_id": "v4_nemesis_v2_u13723",
        "viewer_seat": 0,
        "effective_budget": "m1_standard",
        "public_winrate": 0.50,
        "worlds": 2,
        "sims": 16,
        "belief": [],
        "best_action": {"kind": k1, "payload": p1},
        "search": {"worlds": 2, "completed_sims": 16},
        "top_candidates": [
            {
                "candidate_index": 0,
                "label_zh": "动作 A",
                "prior": 0.51,
                "visit_share": 0.52,
                "q_mean": 0.52,
                "q_std": 0.02,
                "is_best": True,
                "is_resource": False,
                "worlds_visited": 2,
                "action": {"kind": k1, "payload": p1},
            },
            {
                "candidate_index": 1,
                "label_zh": "动作 B",
                "prior": 0.49,
                "visit_share": 0.48,
                "q_mean": 0.51,
                "q_std": 0.02,
                "is_best": False,
                "is_resource": False,
                "worlds_visited": 2,
                "action": {"kind": "option", "payload": 77},
            },
        ],
    }
    with match.lock:
        match.analysis_history[s_blunder] = blunder_entry
        match.analysis_history[s_abstain] = abstain_entry
        match.analysis_history[s_opp] = {**blunder_entry, "step": s_opp, "viewer_seat": 1}
    return s_blunder, s_abstain, s_opp


def test_http_mistakes_auth_formats_zero_leak_and_calibration_meta(tmp_path: Path, monkeypatch) -> None:
    """实测 HTTP /mistakes 鉴权、JSON/NDJSON 下载、实时去种子防泄露、终局完整字段及 /export 标定透传。"""
    with _live_server(tmp_path, monkeypatch) as (service, client):
        view = client.json(
            "/matches",
            {"mode": "hotseat", "first_seat": 0, "auto_pass": False},
            status=201,
        )
        mid = view["match_id"]
        match = service._get(mid)

        # 推进 12 步（保持在未终局状态），并将 viewer 保持在 0 席。
        for _ in range(12):
            desc = match.session.describe()
            if desc.get("done"):
                break
            act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
            rec = match.session.apply((str(act[0]), act[1]))
            service._append_log(match, rec, desc, "快进", None, None)
        with match.lock:
            match.viewer = 0
        s_blunder, s_abstain, _ = _inject_analyses(service, mid)

        # 1. 缺少凭据 Cookie -> 403；请求非授权席位 -> 403；非法 format/include_abstained -> 422。
        client.json(f"/matches/{mid}/mistakes", status=403, with_cookie=False)
        client.json(f"/matches/{mid}/mistakes?seat=1", status=403)
        client.json(f"/matches/{mid}/mistakes?format=csv", status=422)
        client.json(f"/matches/{mid}/mistakes?include_abstained=maybe", status=422)

        # 2. 未终局实时 GET /mistakes（JSON）：仅导出本席非弃权错题，且严禁泄露 seed/action_prefix/decks。
        live_json = client.json(f"/matches/{mid}/mistakes?series_id=cal_s1")
        assert live_json["match_id"] == mid
        assert live_json["count"] == 1
        assert live_json["abstained_skipped"] == 1
        rec0 = live_json["records"][0]
        assert rec0["step"] == s_blunder and rec0["actor"] == 0 and rec0["series_id"] == "cal_s1"
        assert not {"seed", "decks", "action_prefix"} & set(rec0)

        # 3. include_abstained=1 应额外带出弃权审计帧（仍无对手席）。
        with_abs = client.json(f"/matches/{mid}/mistakes?include_abstained=1")
        assert with_abs["count"] == 2
        assert {r["step"] for r in with_abs["records"]} == {s_blunder, s_abstain}
        assert all(r["actor"] == 0 for r in with_abs["records"])

        # 4. GET /mistakes?format=jsonl 返回 application/x-ndjson + attachment 下载头。
        code, headers, body = client.raw(f"/matches/{mid}/mistakes/export?format=jsonl")
        assert code == 200
        assert headers["content-type"].startswith("application/x-ndjson")
        assert f'filename="riftbound-mistakes-{mid}.jsonl"' in headers["content-disposition"]
        lines = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
        assert len(lines) == 1 and lines[0]["step"] == s_blunder

        # 5. GET /export：无参数保持旧契约（不含 calibration_meta）；
        #    带 player_tier & pair_id 正确透传；非法 tier 报 422。
        plain_export = client.json(f"/matches/{mid}/export")
        assert "calibration_meta" not in plain_export
        cal_export = client.json(f"/matches/{mid}/export?player_tier=skilled&pair_id=p1")
        assert cal_export["calibration_meta"] == {
            "player_tier": "skilled",
            "pair_id": "p1",
            "game_id": "riftbound",
            "match_id": mid,
        }
        client.json(f"/matches/{mid}/export?player_tier=grandmaster", status=422)

        # 6. 推进至终局：此时 GET /mistakes 完整导出含 seed/decks/action_prefix 的 Wave 2A JSONL，
        #    且 POST /export 支持一并透传 player_tier & pair_id。
        for _ in range(1500):
            desc = match.session.describe()
            if desc.get("done"):
                break
            act = match.session.pool.select_tactical_actions(0.0, 0.0)[0]
            rec = match.session.apply((str(act[0]), act[1]))
            service._append_log(match, rec, desc, "快进", None, None)
        assert match.session.describe().get("done") is True

        done_mistakes = client.json(f"/matches/{mid}/mistakes")
        assert done_mistakes["count"] == 1
        done_rec = done_mistakes["records"][0]
        assert done_rec["seed"] == str(match.session.seed)
        assert len(done_rec["decks"]) == 2
        assert len(done_rec["action_prefix"]) == s_blunder

        # POST /mistakes 也能按 JSON 负载导出 NDJSON。
        code_p, headers_p, body_p = client.raw(
            f"/matches/{mid}/mistakes",
            {"format": "jsonl", "include_abstained": False, "series_id": "post_s2"},
            method="POST",
        )
        assert code_p == 200 and headers_p["content-type"].startswith("application/x-ndjson")
        post_rows = [json.loads(line) for line in body_p.decode("utf-8").splitlines() if line.strip()]
        assert len(post_rows) == 1 and post_rows[0]["series_id"] == "post_s2"

        # POST /export（完整授权复盘）同样透传 calibration_meta。
        full_replay = client.json(
            f"/matches/{mid}/export",
            {
                "revision": match.revision,
                "authorize_full_replay": True,
                "player_tier": "competitive",
                "pair_id": "pair_07",
            },
        )
        assert full_replay["scope"] == "full_replay"
        assert full_replay["calibration_meta"] == {
            "player_tier": "competitive",
            "pair_id": "pair_07",
            "game_id": "riftbound",
            "match_id": mid,
        }

        # GET /api/v1/config 返回结构完整的 cot_coach 旁路清单段。
        cfg_resp = client.json("/config")
        assert "cot_coach" in cfg_resp
        cot_cfg = cfg_resp["cot_coach"]
        assert isinstance(cot_cfg["default_enabled"], bool)
        assert isinstance(cot_cfg["adapters"], list)
