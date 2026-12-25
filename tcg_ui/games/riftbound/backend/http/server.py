"""标准库 HTTP 网关：REST 命令 + SSE 事件流 + 静态托管。

不引入任何 Web 框架：命令走 POST，状态与思考进度走 SSE（`GET /events`），前端
构建产物由本进程直接托管。所有接口只监听本机地址。
"""

from __future__ import annotations

import gzip
import json
import mimetypes
import re
import secrets
import sys
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from ..agents.base import AgentUnavailable
from ..bridge import kernel_info
from ..catalog import CardCatalog
from ..config import WorkbenchConfig
from ..service import Conflict, MatchService, NotFound, PermissionDenied

#: 接口前缀。
API = "/api/v1"

#: 请求体大小上限（支持导入较大的完整对局回放 JSON）。
MAX_REQUEST_BYTES = 8 << 20

#: SSE 心跳间隔（秒）。
SSE_KEEPALIVE = 15.0

#: 标定玩家分段白名单（对齐 `human_calibration.py`）。
_VALID_PLAYER_TIERS = frozenset({"casual", "skilled", "competitive"})
_BOOL_TRUE = frozenset({"1", "true", "yes"})
_BOOL_FALSE = frozenset({"0", "false", "no"})


def _parse_bool_param(raw: str | None, name: str, *, default: bool = False) -> bool:
    """解析查询参数中的布尔标志。"""
    if raw is None or raw == "":
        return default
    norm = raw.strip().lower()
    if norm in _BOOL_TRUE:
        return True
    if norm in _BOOL_FALSE:
        return False
    raise ValueError(f"{name} 仅支持 0/1 或 true/false")


def _build_calibration_meta(
    match_id: str,
    player_tier: str | None,
    pair_id: str | None,
) -> dict[str, Any] | None:
    """校验并构造可选的真人棋力标定元数据（无参数时返回 None 保持旧契约不变）。"""
    meta: dict[str, Any] = {}
    if player_tier is not None and player_tier.strip() != "":
        tier = player_tier.strip().lower()
        if tier not in _VALID_PLAYER_TIERS:
            raise ValueError("player_tier 仅支持 casual、skilled 或 competitive")
        meta["player_tier"] = tier
    if pair_id is not None and pair_id.strip() != "":
        pid = pair_id.strip()
        if len(pid) > 128:
            raise ValueError("pair_id 长度不能超过 128")
        meta["pair_id"] = pid
    if not meta:
        return None
    meta["game_id"] = "riftbound"
    meta["match_id"] = match_id
    return meta


_CONTENT_POLICY = (
    "default-src 'self'; img-src 'self' https: data: blob:; font-src 'self' data:; "
    "media-src 'self' blob:; "
    "script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'self'"
)

_MATCH_RE = re.compile(r"^/api/v1/matches/([A-Za-z0-9_-]{8,40})(/[a-z/]+)?$")
_DECK_RE = re.compile(r"^/api/v1/decks/([^/]{1,1024})$")
_JOB_RE = re.compile(r"^/api/v1/jobs/([A-Za-z0-9_-]{8,40})$")
_JOB_CANCEL_RE = re.compile(r"^/api/v1/jobs/([A-Za-z0-9_-]{8,40})/cancel$")
_VIDEO_RE = re.compile(r"^/api/v1/videos/([A-Za-z0-9_-]{8,48})$")

_FALLBACK_PAGE = (
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
    "<title>符文战场 · 对战工作台</title>"
    '<body style="background:#0b1220;color:#e2e8f0;font-family:system-ui;padding:32px">'
    "<h1>后端已就绪</h1><p>前端构建产物尚未生成（frontend/dist）。"
    '接口自检：<a style="color:#38bdf8" href="/api/v1/health">/api/v1/health</a></p></body></html>'
)


class WorkbenchServer(ThreadingHTTPServer):
    """带服务上下文的 HTTP 服务器。"""

    daemon_threads = True
    allow_reuse_address = True

    service: MatchService
    catalog: CardCatalog
    cfg: WorkbenchConfig
    static_root: Path
    jobs: Any

    def handle_error(self, request: Any, client_address: Any) -> None:
        """连接断开类异常只记一行，其余保留完整回溯。"""
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


class WorkbenchHandler(BaseHTTPRequestHandler):
    """请求处理器。"""

    server: WorkbenchServer
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, fmt: str, *args: Any) -> None:
        """静默访问日志（错误由响应体与启动日志承担）。"""
        return

    # ------------------------------------------------------------------ 工具

    def _send(
        self,
        body: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
        headers: dict[str, str] | None = None,
    ) -> None:
        """发送一个带 Content-Length 的响应。"""
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", _CONTENT_POLICY)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            # 客户端提前断开（刷新页面、取消请求）不算错误
            pass

    def _send_json(
        self,
        obj: Any,
        status: HTTPStatus = HTTPStatus.OK,
        headers: dict[str, str] | None = None,
    ) -> None:
        """发送 JSON 响应。"""
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send(
            body,
            "application/json; charset=utf-8",
            status,
            {"Cache-Control": "no-store", **(headers or {})},
        )

    def _created(self, view: dict[str, Any]) -> None:
        match_id = view["match_id"]
        match = self.server.service._get(match_id)
        cookie = f"tcg_{match_id}={match.access_token}; Path={API}/; HttpOnly; SameSite=Strict"
        self._send_json(view, HTTPStatus.CREATED, headers={"Set-Cookie": cookie})

    def _authorize(self, match_id: str, *, video_seat: int | None = None) -> None:
        cookies = SimpleCookie()
        cookies.load(self.headers.get("Cookie", ""))
        credential = cookies.get(f"tcg_{match_id}")
        match = self.server.service._get(match_id)
        if credential is None or not secrets.compare_digest(match.access_token, credential.value):
            raise PermissionDenied("缺少本机对局凭据，请返回创建该局的浏览器")
        with match.lock:
            if video_seat is not None and (
                video_seat != match.viewer or self.server.service._handoff_seat(match) is not None
            ):
                raise PermissionDenied("视频不属于当前席位")

    def _job(self, job_id: str) -> Any:
        job = self.server.jobs.get(job_id)
        if job is None or not job.match_id:
            raise NotFound("作业不存在")
        self._authorize(job.match_id)
        return job

    def _read_json(self) -> dict[str, Any]:
        """读取并解析 JSON 请求体。

        Returns:
            请求体字典；空体返回空字典。

        Raises:
            ValueError: 请求体过大或不是 JSON 对象。
        """
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 <= length <= MAX_REQUEST_BYTES:
            raise ValueError("请求体过大")
        raw = self.rfile.read(max(length, 0))
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise TypeError("请求体必须是 JSON 对象")
        return data

    def _check_local(self, *, write: bool) -> bool:
        """校验 Host 与 Origin，只允许本机访问。

        Args:
            write: 是否为写请求（写请求额外校验同源）。

        Returns:
            是否放行。
        """
        host = (self.headers.get("Host") or "").split(":")[0].strip("[]")
        if host not in ("127.0.0.1", "localhost", "::1"):
            self._send_json({"error": "仅允许本机访问"}, HTTPStatus.FORBIDDEN)
            return False
        if write:
            origin = self.headers.get("Origin")
            if origin:
                allowed = {
                    f"http://127.0.0.1:{self.server.server_port}",
                    f"http://localhost:{self.server.server_port}",
                }
                if origin not in allowed:
                    self._send_json({"error": "跨源请求被拒绝"}, HTTPStatus.FORBIDDEN)
                    return False
        return True

    def _fail(self, exc: Exception) -> None:
        """把异常映射成 JSON 错误响应。"""
        if isinstance(exc, (NotFound, KeyError)):
            status = HTTPStatus.NOT_FOUND
        elif isinstance(exc, PermissionDenied):
            status = HTTPStatus.FORBIDDEN
        elif isinstance(exc, Conflict):
            status = HTTPStatus.CONFLICT
        elif isinstance(exc, AgentUnavailable):
            status = HTTPStatus.SERVICE_UNAVAILABLE
        elif isinstance(exc, (ValueError, TypeError, IndexError, OverflowError)):
            status = HTTPStatus.UNPROCESSABLE_ENTITY
        else:
            status = HTTPStatus.INTERNAL_SERVER_ERROR
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        if status == HTTPStatus.INTERNAL_SERVER_ERROR:
            message = "服务处理失败"
        if isinstance(exc, (TypeError, IndexError, OverflowError)):
            message = "请求参数类型或范围不正确"
        self._send_json({"error": message}, status)

    # ------------------------------------------------------------------ GET

    def do_GET(self) -> None:  # BaseHTTPRequestHandler 接口
        """处理 GET 请求。"""
        if not self._check_local(write=False):
            return
        parsed = urlsplit(self.path)
        path = parsed.path
        query = parse_qs(parsed.query, keep_blank_values=True)
        view = query.get("view", [None])[0]
        seat_raw = query.get("seat", [None])[0]
        try:
            if any(len(values) != 1 for values in query.values()) or seat_raw not in (
                None,
                "0",
                "1",
            ):
                raise ValueError("请求参数重复或席位不正确")
            seat = int(seat_raw) if seat_raw is not None else None
            if path == f"{API}/health":
                self._send_json({"ok": True, "engine": kernel_info(self.server.cfg)})
                return
            if path == f"{API}/config":
                self._send_json(self.server.service.config())
                return
            if path == f"{API}/catalog":
                self._send_catalog()
                return
            if path == f"{API}/decks":
                self._send_json({"decks": self.server.service.list_decks()})
                return
            deck = _DECK_RE.fullmatch(path)
            if deck:
                self._send_json(self.server.service.deck_definition(unquote(deck.group(1))))
                return
            job = _JOB_RE.fullmatch(path)
            if job:
                self._send_json(self._job(job.group(1)).to_json())
                return
            video = _VIDEO_RE.fullmatch(path)
            if video:
                video_path, download_name, match_id, viewer = self.server.service.get_video_file(video.group(1))
                self._authorize(match_id, video_seat=viewer)
                as_attachment = query.get("download", ["0"])[0] in ("1", "true", "yes")
                self._send_video(video_path, download_name, as_attachment=as_attachment)
                return
            match = _MATCH_RE.fullmatch(path)
            if match:
                self._authorize(match.group(1))
                if view not in (None, "seat"):
                    raise PermissionDenied("仅支持已授权的席位视角")
            if match and match.group(2) is None:
                self._send_json(self.server.service.get_match(match.group(1), view, seat))
                return
            if match and match.group(2) == "/preview":
                self._send_json(
                    self.server.service.preview(
                        match.group(1),
                        int(query.get("step", ["-1"])[0]),
                        view,
                        seat,
                        query.get("revision", [None])[0],
                    )
                )
                return
            if match and match.group(2) == "/events":
                self._stream_events(match.group(1), view, seat)
                return
            if match and match.group(2) in ("/mistakes", "/mistakes/export"):
                self._send_mistakes(match.group(1), view, seat, query)
                return
            if match and match.group(2) == "/export":
                exported = self.server.service.export(match.group(1), seat=seat)
                cal_meta = _build_calibration_meta(
                    match.group(1),
                    query.get("player_tier", [None])[0],
                    query.get("pair_id", [None])[0],
                )
                if cal_meta is not None:
                    exported = dict(exported, calibration_meta=cal_meta)
                self._send_json(exported)
                return
            if path.startswith(API):
                self._send_json({"error": "未找到对应接口"}, HTTPStatus.NOT_FOUND)
                return
            self._serve_static(parsed.path)
        except (OSError, ValueError, TypeError, LookupError, RuntimeError, AgentUnavailable, OverflowError) as exc:
            self._fail(exc)

    def _send_mistakes(
        self,
        match_id: str,
        view: str | None,
        seat: int | None,
        query: dict[str, list[str]],
    ) -> None:
        """发送当前授权席位的 Wave 2A 错题导出（支持 JSON 与 NDJSON 下载，严守零泄露）。"""
        service = self.server.service
        match_obj = service._get(match_id)
        with match_obj.lock:
            service._resolve_view(match_obj, {}, view, seat)
            allow_replay_fields = match_obj.mode == "replay" or bool(match_obj.session.describe().get("done"))

        include_abstained = _parse_bool_param(
            query.get("include_abstained", [None])[0],
            "include_abstained",
            default=False,
        )
        fmt = (query.get("format", ["json"])[0] or "json").strip().lower()
        if fmt not in ("json", "jsonl"):
            raise ValueError("format 仅支持 json 或 jsonl")
        series_raw = query.get("series_id", [None])[0]
        series_id = series_raw.strip() if isinstance(series_raw, str) and series_raw.strip() else None
        if series_id is not None and len(series_id) > 128:
            raise ValueError("series_id 长度不能超过 128")

        result = service.export_mistakes(
            match_id,
            include_abstained=include_abstained,
            series_id=series_id,
        )
        records = result["records"]
        if not allow_replay_fields:
            # 未终局实时对局剥离种子、牌组与完整前缀，防止泄露开局发牌随机流。
            sanitized = [
                {k: v for k, v in row.items() if k not in ("seed", "decks", "action_prefix")} for row in records
            ]
            lines = [json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in sanitized]
            jsonl_text = ("\n".join(lines) + "\n") if lines else ""
        else:
            sanitized = records
            jsonl_text = result["jsonl"]

        if fmt == "jsonl":
            self._send(
                jsonl_text.encode("utf-8"),
                "application/x-ndjson; charset=utf-8",
                HTTPStatus.OK,
                {
                    "Cache-Control": "no-store",
                    "Content-Disposition": f'attachment; filename="riftbound-mistakes-{match_id}.jsonl"',
                },
            )
            return
        self._send_json(
            {
                "match_id": result["match_id"],
                "count": len(sanitized),
                "abstained_skipped": result["abstained_skipped"],
                "records": sanitized,
                "jsonl": jsonl_text,
            }
        )

    def _send_catalog(self) -> None:
        """发送卡表（gzip + ETag）。"""
        payload, etag = self.server.catalog.payload()
        if self.headers.get("If-None-Match") == etag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header("ETag", etag)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if "gzip" in self.headers.get("Accept-Encoding", ""):
            self._send(
                payload,
                "application/json; charset=utf-8",
                headers={
                    "Content-Encoding": "gzip",
                    "ETag": etag,
                    "Cache-Control": "no-cache",
                },
            )
        else:
            self._send(
                gzip.decompress(payload),
                "application/json; charset=utf-8",
                headers={"ETag": etag, "Cache-Control": "no-cache"},
            )

    def _serve_static(self, path: str) -> None:
        """托管前端构建产物（找不到时回退到 index.html）。"""
        root = self.server.static_root
        index = root / "index.html"
        if not index.is_file():
            self._send(_FALLBACK_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        rel = path.lstrip("/") or "index.html"
        target = (root / rel).resolve()
        if not target.is_relative_to(root.resolve()) or not target.is_file():
            target = index
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in (
            "application/javascript",
            "application/json",
        ):
            ctype += "; charset=utf-8"
        stat = target.stat()
        etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header("ETag", etag)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send(
            target.read_bytes(),
            ctype,
            headers={"ETag": etag, "Cache-Control": "no-cache"},
        )

    def _send_video(self, path: Path, download_name: str, *, as_attachment: bool) -> None:
        """发送 MP4 视频文件（支持字节 Range 分段拖动与下载头）。"""
        total = path.stat().st_size
        range_header = self.headers.get("Range")
        start = 0
        end = total - 1
        status = HTTPStatus.OK
        if range_header and range_header.startswith("bytes=") and total > 0:
            spec = range_header[6:].split(",", 1)[0].strip()
            lo, _, hi = spec.partition("-")
            try:
                if lo:
                    start = max(0, int(lo))
                    end = min(total - 1, int(hi)) if hi else total - 1
                elif hi:
                    suffix = max(1, int(hi))
                    start = max(0, total - suffix)
                    end = total - 1
            except ValueError:
                start, end = 0, total - 1
            if start > end or start >= total:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{total}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT

        length = max(0, end - start + 1) if total > 0 else 0
        try:
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", _CONTENT_POLICY)
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            if as_attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
            with path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(131072, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    # ------------------------------------------------------------------ SSE

    def _stream_events(self, match_id: str, view: str | None, seat: int | None) -> None:
        """把对局事件以 SSE 推给客户端，直到连接断开。"""
        service = self.server.service
        match = service._get(match_id)
        with match.lock:
            current = service.get_match(match_id, view, seat)
            sub = service.subscribe(match_id, view, current["viewer_seat"])
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self._sse_write("state", json.dumps(current, ensure_ascii=False, separators=(",", ":")))
            while True:
                item = sub.get(SSE_KEEPALIVE)
                if item is None:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                name, data = item
                if name == "close" or sub.viewer_seat != match.viewer:
                    break
                self._sse_write(name, data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            service.unsubscribe(match_id, sub)

    def _sse_write(self, event: str, data: str) -> None:
        """写一条 SSE 事件。"""
        self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode())
        self.wfile.flush()

    # ------------------------------------------------------------------ POST / DELETE

    def do_POST(self) -> None:  # BaseHTTPRequestHandler 接口
        """处理 POST 请求。"""
        if not self._check_local(write=True):
            return
        path = urlsplit(self.path).path
        try:
            payload = self._read_json()
            service = self.server.service
            if path == f"{API}/matches":
                self._created(service.create_match(payload))
                return
            if path == f"{API}/replays/load":
                self._created(service.load_replay(payload))
                return
            if path == f"{API}/replays/import":
                self._created(service.import_replay(payload))
                return
            job_cancel = _JOB_CANCEL_RE.fullmatch(path)
            if job_cancel:
                job_id = job_cancel.group(1)
                self._job(job_id)
                self._send_json({"cancelled": self.server.jobs.cancel(job_id), "job_id": job_id})
                return
            if path == f"{API}/decks":
                self._send_json(service.save_deck(payload), HTTPStatus.CREATED)
                return
            match = _MATCH_RE.fullmatch(path)
            if match:
                self._authorize(match.group(1))
                self._post_match(service, match.group(1), match.group(2) or "", payload)
                return
            self._send_json({"error": "未找到对应接口"}, HTTPStatus.NOT_FOUND)
        except (OSError, ValueError, TypeError, LookupError, RuntimeError, AgentUnavailable, OverflowError) as exc:
            self._fail(exc)

    def _post_match(self, service: MatchService, match_id: str, action: str, payload: dict[str, Any]) -> None:
        """分发对局子命令。"""
        if action == "/view":
            raise PermissionDenied("只允许当前席位视角")
        if action == "/fork":
            self._created(service.fork(match_id, payload))
            return
        if action == "/video":
            base_url = f"http://127.0.0.1:{self.server.server_port}"
            self._send_json(service.request_video_export(match_id, payload, server_base_url=base_url))
            return
        if action == "/export":
            exported = service.export_replay(match_id, payload)
            cal_meta = _build_calibration_meta(
                match_id,
                str(payload["player_tier"]) if payload.get("player_tier") is not None else None,
                str(payload["pair_id"]) if payload.get("pair_id") is not None else None,
            )
            if cal_meta is not None:
                exported = dict(exported, calibration_meta=cal_meta)
            self._send_json(exported)
            return
        if action in ("/mistakes", "/mistakes/export"):
            query: dict[str, list[str]] = {}
            if "include_abstained" in payload:
                query["include_abstained"] = ["1" if bool(payload["include_abstained"]) else "0"]
            if "format" in payload and payload["format"] is not None:
                query["format"] = [str(payload["format"])]
            if "series_id" in payload and payload["series_id"] is not None:
                query["series_id"] = [str(payload["series_id"])]
            seat_val = payload.get("seat")
            seat = int(seat_val) if seat_val is not None else None
            self._send_mistakes(match_id, None, seat, query)
            return
        routes = {
            "/actions": service.submit_action,
            "/ballot/prefix": service.prefix,
            "/ai/step": service.request_ai_step,
            "/ai/auto": service.set_auto,
            "/ai/cancel": service.cancel_ai,
            "/analyze": service.request_analysis,
            "/undo": service.undo,
            "/handoff": service.handoff,
            "/export": service.export_replay,
            "/takeover": service.takeover,
            "/xray": service.set_xray,
            "/priority": service.set_priority,
        }
        handler = routes.get(action)
        if handler is None:
            self._send_json({"error": "未找到对应接口"}, HTTPStatus.NOT_FOUND)
            return
        self._send_json(handler(match_id, payload))

    def do_DELETE(self) -> None:  # BaseHTTPRequestHandler 接口
        """处理 DELETE 请求。"""
        if not self._check_local(write=True):
            return
        path = urlsplit(self.path).path
        try:
            deck = _DECK_RE.fullmatch(path)
            if deck:
                self._send_json({"deleted": self.server.service.delete_deck(unquote(deck.group(1)))})
                return
            self._send_json({"error": "未找到对应接口"}, HTTPStatus.NOT_FOUND)
        except (OSError, ValueError, TypeError, LookupError, RuntimeError, AgentUnavailable, OverflowError) as exc:
            self._fail(exc)
