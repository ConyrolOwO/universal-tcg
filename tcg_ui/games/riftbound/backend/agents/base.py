"""AgentAdapter 协议与共享数据结构。

前端只面对 `capabilities` × `budget`，不关心底层是 M1、启发式还是外部 Agent。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from tcg_ui.games.riftbound.backend.engine.actions import Action

#: 能力标签。
CAP_POLICY = "policy"
CAP_WINRATE = "winrate"
CAP_MCTS = "mcts"
CAP_BELIEF = "belief"
CAP_DECODE_MODES = "decode_modes"
CAP_EXTERNAL = "external"


class AgentUnavailable(RuntimeError):
    """适配器当前不可用（缺权重、未就绪等）。"""


@dataclass(frozen=True)
class Budget:
    """一档思考预算。

    Attributes:
        id: 预算 id。
        name: 展示名。
        capabilities: 该预算解锁的能力。
        approx_ms: 典型耗时（毫秒），未知为 None。
    """

    id: str
    name: str
    capabilities: frozenset[str]
    approx_ms: int | None = None

    def to_json(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的字典。

        Returns:
            预算描述。
        """
        return {
            "id": self.id,
            "name": self.name,
            "capabilities": sorted(self.capabilities),
            "approx_ms": self.approx_ms,
        }


_SEAT_KEYS = (
    "active_seat",
    "viewer_seat",
    "turn",
    "phase",
    "window",
    "priority_seat",
    "request_id",
    "choice_schema",
    "scores",
    "board",
    "battlefields",
    "hand",
    "zones",
    "resources",
    "chain",
    "showdown",
    "candidates",
    "set_prefix_legality",
    "prompt_context",
    "known_deck_positions",
    "information_events",
)


@dataclass(frozen=True, slots=True)
class Position:
    """普通 AI 的单步输入，只包含本席位获准查看的原生投影副本。

    Attributes:
        step: 已完成的动作数。
        acting_seat: 当前行动席位。
        state: 从原生单席位投影显式选取的局面和选票。
    """

    step: int
    acting_seat: int
    state: dict[str, Any]

    @classmethod
    def from_projection(cls, desc: dict[str, Any], seat: int, step: int) -> Position:
        """在交给普通适配器之前切断与会话缓存的所有引用。

        Args:
            desc: 按行动席位投影的原生描述。
            seat: 申请行动的席位。
            step: 当前步号。

        Returns:
            仅含 JSON 值的独立局面。

        Raises:
            AgentUnavailable: 投影不属于当前行动方。
        """
        if (
            type(seat) is not int
            or seat not in (0, 1)
            or desc.get("done")
            or any(type(desc.get(key)) is not int or desc[key] != seat for key in ("active_seat", "viewer_seat"))
        ):
            raise AgentUnavailable("当前席位没有行动权限")
        state = {key: desc[key] for key in _SEAT_KEYS if key in desc}
        return cls(step=step, acting_seat=seat, state=json.loads(json.dumps(state)))


@dataclass(frozen=True, slots=True)
class ChooseOptions:
    """普通 AI 允许返回的候选数量。"""

    top_k: int = 8


@dataclass
class Analysis:
    """局面分析结果。

    Attributes:
        model_id: 分析所用模型 id。
        model_name: 模型展示名。
        viewer_seat: 分析视角席位。
        budget_id: 预算 id。
        public_winrate: 纯网络公开胜率。
        search_winrate: 搜索根胜率（未开搜索时为 None）。
        winrate_std: 跨世界胜率标准差。
        top_candidates: 候选列表。
        belief: 对手手牌读牌。
        principal_variation: 主变例（中文动作序列）。
        sims: 完成的模拟数。
        worlds: 采样的世界数。
        elapsed_ms: 耗时。
        search: 搜索预算、时钟和复核统计。
        belief_meta: 公开读牌来源和计算状态。
        effective_budget: 实际使用的解码或搜索档位。
        best_action: 当前选票上的最终推荐。
    """

    model_id: str
    model_name: str
    viewer_seat: int
    budget_id: str
    public_winrate: float | None = None
    search_winrate: float | None = None
    winrate_std: float | None = None
    top_candidates: list[dict[str, Any]] = field(default_factory=list)
    belief: list[dict[str, Any]] = field(default_factory=list)
    principal_variation: list[str] = field(default_factory=list)
    sims: int = 0
    worlds: int = 0
    elapsed_ms: int = 0
    search: dict[str, Any] = field(default_factory=dict)
    belief_meta: dict[str, Any] = field(default_factory=dict)
    effective_budget: str = ""
    best_action: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的字典。

        Returns:
            分析结果。
        """
        return {
            "available": True,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "viewer_seat": self.viewer_seat,
            "budget_id": self.budget_id,
            "public_winrate": self.public_winrate,
            "search_winrate": self.search_winrate,
            "winrate_std": self.winrate_std,
            "top_candidates": self.top_candidates,
            "belief": self.belief,
            "principal_variation": self.principal_variation,
            "sims": self.sims,
            "worlds": self.worlds,
            "elapsed_ms": self.elapsed_ms,
            "search": self.search,
            "belief_meta": self.belief_meta,
            "effective_budget": self.effective_budget or self.budget_id,
            "best_action": self.best_action,
        }


@dataclass
class Decision:
    """一次选动作的结果。

    Attributes:
        action: 规范动作。
        analysis: 附带分析（可为 None）。
        elapsed_ms: 耗时。
    """

    action: Action
    analysis: Analysis | None = None
    elapsed_ms: int = 0


@runtime_checkable
class AgentAdapter(Protocol):
    """可插拔 AI 适配器。"""

    id: str
    name: str
    family: str
    capabilities: frozenset[str]
    budgets: tuple[Budget, ...]

    @property
    def ready(self) -> bool:
        """当前是否可用。"""
        ...

    @property
    def unavailable_reason(self) -> str:
        """不可用原因（可用时为空串）。"""
        ...

    def budget(self, budget_id: str) -> Budget:
        """按 id 取预算。

        Args:
            budget_id: 预算 id。

        Returns:
            预算对象。

        Raises:
            ValueError: 预算不存在。
        """
        ...

    def choose_action(self, ctx: Position, budget: Budget, opts: ChooseOptions) -> Decision:
        """为当前行动方选一步动作。

        Args:
            ctx: 局面引用。
            budget: 思考预算。
            opts: 可选项。

        Returns:
            决策结果。
        """
        ...

    def analyze(self, ctx: Position, budget: Budget, opts: ChooseOptions) -> Analysis:
        """分析当前局面。

        Args:
            ctx: 局面引用。
            budget: 思考预算。
            opts: 可选项。

        Returns:
            分析结果。
        """
        ...


def budget_of(adapter: Any, budget_id: str) -> Budget:
    """在适配器上按 id 取预算。

    Args:
        adapter: 适配器实例。
        budget_id: 预算 id。

    Returns:
        预算对象。

    Raises:
        ValueError: 预算不存在。
    """
    for item in adapter.budgets:
        if item.id == budget_id:
            return item
    raise ValueError(f"适配器 {adapter.id} 没有预算：{budget_id}")
