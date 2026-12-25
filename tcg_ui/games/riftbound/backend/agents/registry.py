"""仅登记本发行开放的本机手控和策略能力"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from tcg_ui.games.riftbound.backend.agents.base import (
    AgentUnavailable,
    Analysis,
    Budget,
    ChooseOptions,
    Decision,
    Position,
)
from tcg_ui.games.riftbound.backend.config import M1_MODEL_ID, WorkbenchConfig

HUMAN = "human"
_ENV_SHOW_ALL_MODELS = "RIFTBOUND_WORKBENCH_SHOW_ALL_MODELS"


class HumanAdapter:
    """人类玩家占位适配器：动作由界面提交。"""

    id = HUMAN
    name = "本机手控"
    family = "human"
    capabilities: frozenset[str] = frozenset()
    budgets: tuple[Budget, ...] = ()

    @property
    def ready(self) -> bool:
        """人类玩家始终可用。"""
        return True

    @property
    def unavailable_reason(self) -> str:
        """可用时为空串。"""
        return ""

    def budget(self, budget_id: str) -> Budget:
        """人类玩家没有思考预算。

        Args:
            budget_id: 预算 id。

        Raises:
            ValueError: 始终抛出。
        """
        raise ValueError("人类玩家没有思考预算")

    def choose_action(self, ctx: Position, budget: Budget, opts: ChooseOptions) -> Decision:
        """人类玩家不由此处选动作。

        Args:
            ctx: 局面引用。
            budget: 思考预算。
            opts: 可选项。

        Raises:
            AgentUnavailable: 始终抛出。
        """
        raise AgentUnavailable("人类玩家的动作由界面提交")

    def analyze(self, ctx: Position, budget: Budget, opts: ChooseOptions) -> Analysis:
        """人类玩家不提供分析。

        Args:
            ctx: 局面引用。
            budget: 思考预算。
            opts: 可选项。

        Raises:
            AgentUnavailable: 始终抛出。
        """
        raise AgentUnavailable("人类玩家不提供分析")


class AgentRegistry:
    """登记当前发行启用的手控、M1 和原生策略"""

    def __init__(self, cfg: WorkbenchConfig, bridge: Any, catalog: Any, decks_dir: Path) -> None:
        """按启用的能力建立适配器

        Args:
            cfg: 已核验的发行配置。
            bridge: 已安装的原生桥。
            catalog: 中文卡表。
            decks_dir: 用于对战和镜像的同一牌组目录。
        """
        self._adapters: dict[str, Any] = {HUMAN: HumanAdapter()}
        self._trusted: tuple[Any, ...] = ()
        self._default_id: str = HUMAN
        self._secondary_ids: tuple[str, ...] = ()
        if not cfg.ai_enabled:
            return
        from tcg_ai.games.riftbound.adapters.m1 import M1Runtime

        from .heuristic import HeuristicAdapter
        from .m1 import Feat4EnvMirror, M1Adapter

        self.runtime = M1Runtime(cfg, bridge, catalog.name)
        primary_id = cfg.baseline_adapter_id or M1_MODEL_ID
        primary_name = cfg.baseline_display_name or "M1* Pure-B"
        self._adapters[primary_id] = M1Adapter(
            primary_id,
            primary_name,
            cfg.weights_path,
            lambda: Feat4EnvMirror(
                bridge, cfg.pack_path, decks_dir, tournament_fingerprints=cfg.tournament_fingerprints
            ),
            runtime=self.runtime,
            note="feat4 + trans28.v1 公开推理权重",
            is_primary_m1=True,
        )
        self._default_id = primary_id

        secondary_ids: list[str] = []
        for sec_id, sec_name, sec_path in cfg.secondary_models:
            if sec_id in self._adapters:
                continue
            self._adapters[sec_id] = M1Adapter(
                sec_id,
                sec_name,
                sec_path,
                lambda: Feat4EnvMirror(
                    bridge, cfg.pack_path, decks_dir, tournament_fingerprints=cfg.tournament_fingerprints
                ),
                runtime=self.runtime,
                note="feat4 + trans28.v1 历史基线权重",
                is_primary_m1=True,
            )
            secondary_ids.append(sec_id)
        self._secondary_ids = tuple(secondary_ids)

        self._adapters["tactical"] = HeuristicAdapter("tactical", "战术教师")
        self._adapters["legacy_tactical"] = HeuristicAdapter("legacy_tactical", "单步战术教师", legacy=True)
        # 按本机装配出的实例身份授权。标识、family、能力声明均不提供信任。
        trusted_keys = (primary_id, *self._secondary_ids, "tactical", "legacy_tactical")
        self._trusted = tuple(self._adapters[key] for key in trusted_keys)
        if external := os.environ.get("RIFTBOUND_WORKBENCH_EXTERNAL_AGENTS"):
            from .external import ExternalHttpAdapter

            for item in json.loads(external):
                agent_id = str(item["id"]).strip()
                if not agent_id or agent_id in self._adapters:
                    raise ValueError("外部选手标识为空或重复")
                self._adapters[agent_id] = ExternalHttpAdapter(
                    agent_id, str(item.get("name") or agent_id), str(item["url"])
                )

    def is_trusted(self, adapter: object) -> bool:
        """判断是否为本机注册的原生教师或 M1 实例。

        Args:
            adapter: 即将执行的适配器。

        Returns:
            允许接收镜像同步输入时为真。
        """
        return any(adapter is known for known in self._trusted)

    def has(self, adapter_id: str) -> bool:
        """判断适配器是否已登记。

        Args:
            adapter_id: 适配器 id。

        Returns:
            是否存在。
        """
        return adapter_id in self._adapters

    def get(self, adapter_id: str) -> Any:
        """按 id 取适配器。

        Args:
            adapter_id: 适配器 id。

        Returns:
            适配器实例。

        Raises:
            KeyError: 适配器不存在。
        """
        if adapter_id not in self._adapters:
            raise KeyError(f"未知的 AI：{adapter_id}")
        return self._adapters[adapter_id]

    def default_id(self) -> str:
        """取本次运行的默认选手

        Returns:
            人机模式使用当前发行默认推理模型，双人模式只提供本机手控。
        """
        return self._default_id if self._default_id in self._adapters else HUMAN

    def warmup(self, adapter_id: str) -> None:
        """预加载指定模型的推理服务。

        Args:
            adapter_id: 适配器 id。
        """
        adapter = self.get(adapter_id)
        loader = getattr(adapter, "_load", None)
        if callable(loader):
            loader()

    def list_json(self) -> list[dict[str, Any]]:
        """默认列出人类、当前默认模型与保留的历史基线，设置 RIFTBOUND_WORKBENCH_SHOW_ALL_MODELS=1 可恢复完整列表。

        Returns:
            适配器描述列表。
        """
        show_all = os.environ.get(_ENV_SHOW_ALL_MODELS) == "1"
        default_id = self.default_id()
        visible_ids = {HUMAN, default_id, *self._secondary_ids}
        out: list[dict[str, Any]] = []
        for adapter in self._adapters.values():
            if not show_all and adapter.id not in visible_ids:
                continue
            out.append(
                {
                    "id": adapter.id,
                    "name": adapter.name,
                    "family": adapter.family,
                    "capabilities": sorted(adapter.capabilities),
                    "budgets": [b.to_json() for b in adapter.budgets],
                    "ready": bool(adapter.ready),
                    "unavailable_reason": adapter.unavailable_reason,
                    "note": getattr(adapter, "note", ""),
                }
            )
        return out
