"""仅通过本地 HTTP 发送当前行动席位的原生投影"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from typing import Any
from urllib.parse import urlsplit

from ..agents.base import (
    CAP_EXTERNAL,
    CAP_POLICY,
    AgentUnavailable,
    Analysis,
    Budget,
    ChooseOptions,
    Decision,
    Position,
    budget_of,
)
from ..engine.actions import action_from_json

#: 外部推理型代理（含前沿思维链 LLM）的默认单步 HTTP 超时秒数。
DEFAULT_EXTERNAL_TIMEOUT = 120.0
#: 允许通过环境变量覆盖默认超时。
EXTERNAL_TIMEOUT_ENV = "TCG_EXTERNAL_TIMEOUT"
_VALID_VISIBILITY = frozenset({"open", "closed"})


def _resolve_timeout(timeout: float | None) -> float:
    """解析并校验外部代理超时秒数，支持 `TCG_EXTERNAL_TIMEOUT` 环境变量覆盖"""
    if timeout is None:
        raw = os.environ.get(EXTERNAL_TIMEOUT_ENV)
        value = DEFAULT_EXTERNAL_TIMEOUT if raw is None or not raw.strip() else float(raw)
    else:
        value = float(timeout)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"外部 Agent 超时必须是有限正数：{value}")
    return value


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_args: Any, **_kwargs: Any) -> None:
        """拒绝外部适配器的地址跳转"""
        return


class ExternalHttpAdapter:
    """通过本地 HTTP webhook 接入的外部 Agent。"""

    family = "external"
    capabilities = frozenset({CAP_EXTERNAL, CAP_POLICY})

    def __init__(
        self,
        adapter_id: str,
        name: str,
        url: str,
        timeout: float | None = None,
        *,
        decklist_visibility: str | None = None,
        rules_context: dict[str, Any] | None = None,
    ) -> None:
        """构造适配器。

        Args:
            adapter_id: 适配器 id。
            name: 展示名。
            url: 本地 webhook 地址。
            timeout: 请求超时秒数；缺省读取 `TCG_EXTERNAL_TIMEOUT` 环境变量或 120 秒。
            decklist_visibility: 可选开闭表声明（`open` / `closed`），非空时透传给外部服务。
            rules_context: 可选的牌面规则或支付规则上下文，非空时随单步请求一并发送。

        Raises:
            ValueError: 地址非本机 HTTP、超时无效或开闭表标记非法。
        """
        self.id = adapter_id
        self.name = name
        parsed = urlsplit(url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
            or parsed.username is not None
        ):
            raise ValueError("仅允许本机 HTTP 适配器")
        if decklist_visibility is not None and decklist_visibility not in _VALID_VISIBILITY:
            raise ValueError(f"decklist_visibility 必须是 open 或 closed：{decklist_visibility!r}")
        self.url = url
        self._timeout = _resolve_timeout(timeout)
        self._decklist_visibility = decklist_visibility
        self._rules_context = dict(rules_context) if rules_context is not None else None
        self.budgets = (
            Budget(
                "default",
                "外部 Agent 默认预算",
                frozenset({CAP_POLICY, CAP_EXTERNAL}),
                None,
            ),
        )

    @property
    def timeout(self) -> float:
        """生效中的 HTTP 请求超时秒数"""
        return self._timeout

    @property
    def ready(self) -> bool:
        """外部 Agent 视为就绪（连通性在首次调用时验证）。"""
        return True

    @property
    def unavailable_reason(self) -> str:
        """可用时为空串。"""
        return ""

    def budget(self, budget_id: str) -> Budget:
        """按 id 取预算。

        Args:
            budget_id: 预算 id。

        Returns:
            预算对象。
        """
        return budget_of(self, budget_id)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """向 webhook 发送 JSON 并解析响应。

        Args:
            payload: 请求体。

        Returns:
            响应 JSON。

        Raises:
            AgentUnavailable: 请求失败或响应不合法。
        """
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            # 禁止经代理或重定向向外部发送席位视图。
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
            with opener.open(request, timeout=self._timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise AgentUnavailable(f"外部 Agent {self.id} 请求失败") from exc
        if not isinstance(data, dict):
            raise AgentUnavailable(f"外部 Agent {self.id} 响应必须是 JSON 对象")
        return data

    def choose_action(self, ctx: Position, budget: Budget, opts: ChooseOptions) -> Decision:
        """请求外部 Agent 选一步动作。

        Args:
            ctx: 局面引用。
            budget: 思考预算。
            opts: 可选项。

        Returns:
            决策结果。

        Raises:
            AgentUnavailable: 席位错误、请求失败或响应缺少动作。
        """
        if (
            type(ctx) is not Position
            or ctx.state.get("active_seat") != ctx.acting_seat
            or ctx.state.get("viewer_seat") != ctx.acting_seat
        ):
            raise AgentUnavailable("外部 Agent 需要当前行动方的单席视图")
        started = time.perf_counter()
        packet: dict[str, Any] = {
            "agent": self.id,
            "budget": budget.id,
            "acting_seat": ctx.acting_seat,
            "state": ctx.state,
        }
        if self._decklist_visibility is not None:
            packet["decklist_visibility"] = self._decklist_visibility
        if self._rules_context is not None:
            packet["rules_context"] = dict(self._rules_context)
        data = self._post(packet)
        if "action" not in data:
            raise AgentUnavailable(f"外部 Agent {self.id} 响应缺少 action 字段")
        try:
            action = action_from_json(data["action"])
        except ValueError as exc:
            raise AgentUnavailable(f"外部 Agent {self.id} 返回的动作不合法") from exc
        return Decision(
            action=action,
            analysis=None,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    def analyze(self, ctx: Position, budget: Budget, opts: ChooseOptions) -> Analysis:
        """外部 Agent 的分析能力由其自身决定。

        Args:
            ctx: 局面引用。
            budget: 思考预算。
            opts: 可选项。

        Raises:
            AgentUnavailable: 始终抛出。
        """
        raise AgentUnavailable(f"外部 Agent {self.id} 未声明分析能力")
