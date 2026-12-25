"""权威对局会话。

会话持有一个原生引擎实例（`RiftboundEnvPool`）与完整动作历史。引擎没有快照或
克隆接口，因此悔棋、分叉与复盘都通过「重置 + 重放」实现；实测单步重放是毫秒级。
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from threading import RLock
from typing import Any

from ..engine.actions import Action, action_from_json, action_to_json, normalize_action
from ..projection import enrich_public_desc

_LOG = logging.getLogger(__name__)

#: 单局允许的最大决策步数，防止异常对局把重放拖成死循环。
MAX_STEPS = 20000

#: 计算公开状态指纹时排除的字段（手牌属于私有信息，不参与指纹）。
_PRIVATE_KEYS = frozenset(
    {
        "hand",
        "candidates",
        "prompt_context",
        "set_prefix_legality",
        "information_events",
        "known_deck_positions",
    }
)


@dataclass(frozen=True)
class EngineOptions:
    """引擎构造开关。

    Attributes:
        fold_forced_single: 是否自动折叠唯一候选的强制步骤。
        fold_equivalent_runes: 是否折叠等价的符文候选。
        expose_mulligan: 是否把起手调度暴露为真实选票。
        record_trace: 是否记录引擎内部轨迹（导出调试用）。
        payment_version: 付费引擎版本（`0`=Legacy 兼容旧回放，`1`=Overlap，`2`=Auto）。
    """

    fold_forced_single: bool = True
    fold_equivalent_runes: bool = True
    expose_mulligan: bool = False
    record_trace: bool = False
    payment_version: int = 0

    def to_json(self) -> dict[str, bool | int]:
        """导出为可 JSON 序列化的字典。

        Returns:
            包含四个布尔开关与付费版本的字典。
        """
        return {
            "fold_forced_single": self.fold_forced_single,
            "fold_equivalent_runes": self.fold_equivalent_runes,
            "expose_mulligan": self.expose_mulligan,
            "record_trace": self.record_trace,
            "payment_version": int(self.payment_version),
        }


@dataclass(frozen=True)
class DecisionRecord:
    """一步决策的元数据。

    Attributes:
        step: 决策序号（从 1 开始）。
        seat: 决策席位。
        turn: 回合号。
        phase: 阶段名。
        window: 窗口名。
        request_id: 引擎选票编号。
        action: 规范动作。
        total_decisions: 引擎累计决策数。
    """

    step: int
    seat: int
    turn: int
    phase: str
    window: str
    request_id: Any
    action: Action
    total_decisions: int

    def to_json(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的字典。

        Returns:
            该步决策的完整记录。
        """
        return {
            "step": self.step,
            "seat": self.seat,
            "turn": self.turn,
            "phase": self.phase,
            "window": self.window,
            "request_id": self.request_id,
            "action": action_to_json(self.action),
            "total_decisions": self.total_decisions,
        }


class EngineSession:
    """一局对战的权威状态与历史。

    所有公开方法都在实例锁内执行；同一会话内串行，不同会话之间互不阻塞。
    """

    def __init__(
        self,
        bridge: Any,
        pack_path: Any,
        decks_dir: Any,
        deck_indices: tuple[int, int],
        seed: int,
        first_seat: int,
        options: EngineOptions | None = None,
        personas_yaml: str = "",
    ) -> None:
        """构造会话并重置到开局局面。

        Args:
            bridge: 已加载的 `_tcg_ai_bridge` 模块。
            pack_path: 规则卡包路径。
            decks_dir: 卡组目录（通常是合并目录）。
            deck_indices: 双方卡组在目录中的下标。
            seed: 随机种子。
            first_seat: 先手席位。
            options: 引擎构造开关。
            personas_yaml: 战术教师人格配置文本，空串表示不加载。
        """
        self._lock = RLock()
        self._bridge = bridge
        self._pack_path = str(pack_path)
        self._decks_dir = str(decks_dir)
        self.deck_indices = (int(deck_indices[0]), int(deck_indices[1]))
        self.deck_file_sha256: tuple[str, str] | None = None
        self.seed = int(seed)
        self.first_seat = int(first_seat)
        self.options = options or EngineOptions()
        self.force_visibility: str | None = None
        requested_pv = int(self.options.payment_version)
        if requested_pv not in (0, 1, 2):
            raise ValueError(f"payment_version 必须为 0、1 或 2，实际 {requested_pv}")
        pool_kwargs: dict[str, Any] = {
            "enable_privileged": False,
            "fold_forced_single": self.options.fold_forced_single,
            "record_trace": self.options.record_trace,
            "fold_equivalent_runes": self.options.fold_equivalent_runes,
            "expose_mulligan": self.options.expose_mulligan,
        }
        if requested_pv != 0:
            pool_kwargs["payment_version"] = requested_pv
        try:
            self._pool = bridge.RiftboundEnvPool(
                self._pack_path,
                self._decks_dir,
                1,
                **pool_kwargs,
            )
            self.effective_payment_version = requested_pv
        except TypeError as exc:
            if requested_pv == 0 or "payment_version" not in str(exc):
                raise
            _LOG.warning(
                "当前原生桥 RiftboundEnvPool 不支持 payment_version=%s，已降级至 Legacy(0)：%s",
                requested_pv,
                exc,
            )
            pool_kwargs.pop("payment_version", None)
            self._pool = bridge.RiftboundEnvPool(
                self._pack_path,
                self._decks_dir,
                1,
                **pool_kwargs,
            )
            self.effective_payment_version = 0
        if personas_yaml:
            self._pool.load_personas_yaml(personas_yaml)
        self.history: list[Action] = []
        self.decisions: list[DecisionRecord] = []
        self._desc_cache: dict[int | None, dict[str, Any]] = {}
        self._reset_pool()

    # ------------------------------------------------------------------ 基础访问

    @property
    def pool(self) -> Any:
        """底层引擎实例（只应由适配器在持锁或搜索期间使用）。"""
        return self._pool

    @property
    def step_count(self) -> int:
        """已完成的决策步数。"""
        with self._lock:
            return len(self.history)

    def _reset_pool(self) -> None:
        """把引擎重置到开局局面。"""
        self._pool.reset(
            [(self.deck_indices[0], self.deck_indices[1], self.seed)],
            first_seat=self.first_seat,
        )
        self._desc_cache.clear()

    def describe(self, viewer_seat: int | None = None) -> dict[str, Any]:
        """返回指定席位获准查看的状态与选票

        Args:
            viewer_seat: 观看席位，省略时沿用引擎当前行动方。

        Returns:
            按当前决策步、观看席位缓存的原生引擎描述。

        Raises:
            ValueError: 席位未授权或原生桥投影视角不正确。
        """
        with self._lock:
            if viewer_seat is not None and (type(viewer_seat) is not int or viewer_seat not in (0, 1)):
                raise ValueError("观看席位只能是 0 或 1")
            if viewer_seat in self._desc_cache:
                return self._desc_cache[viewer_seat]
            raw = self._pool.describe_public_slot(0, viewer_seat=viewer_seat)
            desc = enrich_public_desc(json.loads(raw))
            actual = desc.get("viewer_seat")
            if type(actual) is not int or actual not in (0, 1) or (viewer_seat is not None and actual != viewer_seat):
                raise ValueError("原生桥未提供所需席位投影")
            self._desc_cache[viewer_seat] = desc
            self._desc_cache[actual] = desc
            if actual == desc.get("active_seat"):
                self._desc_cache[None] = desc
            return desc

    def observe_public(self) -> dict[str, Any]:
        """返回严格公开的观测张量。

        Returns:
            引擎 `observe_public` 的结果（NumPy 数组字典）。
        """
        with self._lock:
            return self._pool.observe_public()

    def prefix_legality(self, prefix: list[int]) -> tuple[list[bool], bool]:
        """查询多选 / 排序选票的前缀合法性。

        Args:
            prefix: 已选候选下标序列。

        Returns:
            `(下一候选掩码, 是否可停)`。
        """
        with self._lock:
            mask, can_stop = self._pool.set_prefix_legality(0, [int(x) for x in prefix])
            # 引擎掩码固定为 MAX_CANDIDATES 宽，这里裁剪到当前候选数，下标即候选 idx
            count = len(self.describe().get("candidates") or [])
            return [bool(x) for x in mask[:count]], bool(can_stop)

    def validate(self, action: Action) -> None:
        """在不应用的前提下校验动作。

        Args:
            action: 规范动作。

        Raises:
            ValueError: 动作不合法。
        """
        with self._lock:
            try:
                self._pool.validate_public_action(0, action)
            except Exception as exc:  # 引擎抛出的异常类型不固定，统一转成 ValueError
                raise ValueError("引擎拒绝该动作") from exc

    # ------------------------------------------------------------------ 推进与回退

    def apply(self, action: Action) -> DecisionRecord:
        """应用一步动作并记录历史。

        Args:
            action: 规范动作。

        Returns:
            这一步的决策记录。

        Raises:
            ValueError: 对局已结束、动作不合法或步数超限。
        """
        with self._lock:
            desc = self.describe()
            if desc.get("done"):
                raise ValueError("对局已结束")
            if len(self.history) >= MAX_STEPS:
                raise ValueError(f"对局步数超过上限 {MAX_STEPS}")
            self.validate(action)
            out = self._pool.step([action])
            error = out["errors"][0]
            if error is not None:
                raise ValueError("引擎拒绝该动作")
            record = DecisionRecord(
                step=len(self.history) + 1,
                seat=int(desc["active_seat"]),
                turn=int(desc["turn"]),
                phase=str(desc["phase"]),
                window=str(desc["window"]),
                request_id=desc.get("request_id"),
                action=action,
                total_decisions=int(desc.get("total_decisions") or 0),
            )
            self.history.append(action)
            self.decisions.append(record)
            self._desc_cache.clear()
            return record

    def undo_to(self, steps: int) -> None:
        """回退到指定步数（保留前 `steps` 步）。

        Args:
            steps: 目标步数。

        Raises:
            ValueError: 目标步数越界，或重放失败。
        """
        with self._lock:
            steps = int(steps)
            if steps < 0 or steps > len(self.history):
                raise ValueError(f"目标步数越界：{steps}")
            kept = self.history[:steps]
            kept_records = self.decisions[:steps]
            self._reset_pool()
            for act in kept:
                out = self._pool.step([act])
                error = out["errors"][0]
                if error is not None:
                    raise ValueError(f"悔棋重放失败：{error}")
            self.history = kept
            self.decisions = kept_records

    def replay(self, actions: list[Action]) -> None:
        """从开局重放一串动作（用于载入复盘）。

        Args:
            actions: 规范动作序列。

        Raises:
            ValueError: 重放失败。
        """
        with self._lock:
            self.undo_to(0)
            for act in actions:
                self.apply(act)

    # ------------------------------------------------------------------ 指纹与导出

    def fingerprint(self) -> str:
        """返回公开状态指纹，用于跨引擎同步校验。

        Returns:
            公开状态规范化 JSON 的 sha256 十六进制串。
        """
        with self._lock:
            desc = self.describe()
            public = {k: v for k, v in desc.items() if k not in _PRIVATE_KEYS}
            public["zones"] = [
                {k: v for k, v in zone.items() if k != "visible_hand"} for zone in desc.get("zones") or []
            ]
            public["board"] = [
                {k: card.get(k) for k in ("handle", "zone_id", "controller", "hidden_back")}
                if card.get("hidden_back")
                else card
                for card in desc.get("board") or []
            ]
            blob = json.dumps(public, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def export(self) -> dict[str, Any]:
        """导出可复现的完整对局记录。

        Returns:
            含种子、卡组、引擎开关、动作历史与逐步元数据的字典。
        """
        with self._lock:
            return {
                "seed": self.seed,
                "first_seat": self.first_seat,
                "deck_indices": list(self.deck_indices),
                "engine_options": self.options.to_json(),
                "history": [action_to_json(a) for a in self.history],
                "decisions": [d.to_json() for d in self.decisions],
            }

    @staticmethod
    def actions_from_rows(rows: list[Any]) -> list[Action]:
        """把复盘文件里的动作行转成规范动作。

        Args:
            rows: 每行是 `[kind, payload]`。

        Returns:
            规范动作列表。
        """
        return [action_from_json(row) for row in rows]


def normalize_actions(rows: list[Any]) -> list[Action]:
    """把一串 `[kind, payload]` 转成规范动作。

    Args:
        rows: 动作行列表。

    Returns:
        规范动作列表。
    """
    return [normalize_action(str(r[0]), r[1]) for r in rows]
