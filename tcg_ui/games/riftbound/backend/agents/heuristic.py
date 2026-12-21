"""规则启发式 AI：引擎内置的战术教师。"""

from __future__ import annotations

import time

from tcg_ui.games.riftbound.backend.agents.base import (
    CAP_POLICY,
    AgentUnavailable,
    Analysis,
    Budget,
    Decision,
    budget_of,
)
from tcg_ui.games.riftbound.backend.engine.actions import normalize_action

from .trusted import TrustedChooseOptions, TrustedPosition


class HeuristicAdapter:
    """Rust 引擎内置的确定性战术教师（零神经网络开销）。"""

    family = "heuristic"
    capabilities = frozenset({CAP_POLICY})

    def __init__(self, adapter_id: str, name: str, *, legacy: bool = False) -> None:
        """构造适配器。

        Args:
            adapter_id: 适配器 id（`tactical` 或 `legacy_tactical`）。
            name: 展示名。
            legacy: 是否使用旧版 1-ply 教师。
        """
        self.id = adapter_id
        self.name = name
        self._legacy = legacy
        self.budgets = (Budget("deterministic", "确定性战术教师", frozenset({CAP_POLICY}), 5),)

    @property
    def ready(self) -> bool:
        """启发式教师始终可用。"""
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

    def choose_action(self, ctx: TrustedPosition, budget: Budget, opts: TrustedChooseOptions) -> Decision:
        """让战术教师选一步动作。

        Args:
            ctx: 局面引用。
            budget: 思考预算。
            opts: 可选项。

        Returns:
            决策结果（不含分析）。

        Raises:
            AgentUnavailable: 没有权威会话句柄。
        """
        if ctx.session is None:
            raise AgentUnavailable("启发式教师需要进程内会话")
        started = time.perf_counter()
        pool = ctx.session.pool
        if self._legacy:
            raw = pool.select_legacy_tactical_actions(0.0, 0.0)[0]
        else:
            raw = pool.select_tactical_actions(0.0, 0.0)[0]
        action = normalize_action(str(raw[0]), raw[1])
        return Decision(action=action, analysis=None, elapsed_ms=int((time.perf_counter() - started) * 1000))

    def analyze(self, ctx: TrustedPosition, budget: Budget, opts: TrustedChooseOptions) -> Analysis:
        """启发式教师不提供局面分析。

        Args:
            ctx: 局面引用。
            budget: 思考预算。
            opts: 可选项。

        Raises:
            AgentUnavailable: 始终抛出。
        """
        raise AgentUnavailable("启发式教师不提供胜率与读牌分析")
