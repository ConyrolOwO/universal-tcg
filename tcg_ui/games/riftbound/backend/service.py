"""对局服务：注册表、四种模式、AI 编排、悔棋 / 分叉 / 接管 / 导出。

所有对局状态都在本层；引擎细节收在 `EngineSession`，视图裁剪收在 `projection`，
AI 细节收在适配器里。HTTP 层只做参数解析与错误映射。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock
from typing import Any

from ....common.backend.guard import (
    SeatDenied,
    StaleRevision,
    require_revision,
    require_seat,
)
from . import labels
from .agents.base import AgentUnavailable, Analysis, ChooseOptions, Position
from .agents.deck_search import (
    DEFAULT_MATCH_BUDGET,
    DIRECT,
    load_recommendations,
)
from .agents.registry import HUMAN, AgentRegistry
from .agents.trusted import TrustedChooseOptions, TrustedPosition
from .bridge import kernel_info
from .catalog import CardCatalog
from .coach_advisor import (
    advise_position,
    attach_optional_cot_card,
    build_mistake_record,
    export_mistakes_jsonl,
)
from .config import CotAdapterSpec, WorkbenchConfig, discover_cot_adapters
from .engine.actions import action_from_json, action_text, action_to_json, normalize_action
from .engine.decks import DeckStore
from .engine.session import DecisionRecord, EngineOptions, EngineSession
from .projection import (
    SCORE_GOAL,
    VIEW_SEAT,
    build_view,
    candidate_label_zh,
    human_has_option,
    information_event_view,
)
from .runtime.events import EventBus, Subscriber
from .runtime.jobs import CancelToken, Job, JobCancelled, JobRunner
from .statuses import decode_unit_statuses
from .video import (
    VideoExportOptions,
    build_video_storyboard,
    render_storyboard_to_mp4,
    video_export_capability,
)

#: 支持的对局模式。
MODES: tuple[str, ...] = ("pve", "ai_vs_ai", "hotseat", "replay")

#: 单局 AI 连续决策的步数上限（防止异常局面无限推进）。
AI_STEP_CAP = 512

#: 人类席位的教练分析预算。
COACH_BUDGET = "none"

#: 历史与已知推理模型的展示名兜底映射。
_KNOWN_AGENT_NAMES: dict[str, str] = {
    "v4_M1_star_pureB": "M1* Pure-B",
    "M1_star_pureB": "M1* Pure-B",
    "v4_nemesis_v2_u13723": "Nemesis V2 (u13723)",
    "nemesis_v2_u13723": "Nemesis V2 (u13723)",
}

_LOG = logging.getLogger(__name__)
_ENV_AUTOSAVE_DIR = "RIFTBOUND_WORKBENCH_AUTOSAVE_DIR"


class Conflict(RuntimeError):
    """当前状态不允许该操作（对应 HTTP 409）。"""


class PermissionDenied(PermissionError):
    """没有权限（对应 HTTP 403）。"""


class NotFound(KeyError):
    """资源不存在（对应 HTTP 404）。"""


@dataclass
class SeatBinding:
    """席位与 AI 的绑定。

    Attributes:
        agent_id: 适配器 id；人类为 `human`。
        budget_id: 思考预算 id；人类为空串。
    """

    agent_id: str
    budget_id: str = ""


@dataclass
class Match:
    """一局对战的服务端记录。

    Attributes:
        match_id: 对局号。
        mode: 对局模式。
        session: 权威会话。
        seats: 两个席位的绑定。
        human_seat: PvE 下的人类席位；其它模式为 None。
        viewer: 此客户端已获授权的观看席位。
        xray_enabled: 是否向人类下发教练分析。
        auto_pass: 时点模式：True 为「仅响应可用时点」（无可用行动时自动让过）。
        auto: AI vs AI 是否自动播放。
        auto_ai: PvE 下人类行动后是否自动让 AI 回应。
        auto_interval_ms: 自动播放间隔。
        deck_slugs: 双方卡组 slug。
        deck_names: 双方卡组展示名。
        source_replay: 复盘来源说明。
        log: 动作日志。
        winrate: 胜率曲线。
        last_analysis: 最近一次分析结果。
        job_id: 当前作业号。
    """

    match_id: str
    mode: str
    session: EngineSession
    seats: list[SeatBinding]
    human_seat: int | None
    viewer: int
    deck_slugs: tuple[str, str]
    deck_names: tuple[str, str]
    access_token: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    xray_enabled: bool = False
    auto_pass: bool = True
    auto: bool = False
    auto_ai: bool = True
    auto_interval_ms: int = 450
    source_replay: str | None = None
    log: list[dict[str, Any]] = field(default_factory=list)
    winrate: list[dict[str, Any]] = field(default_factory=list)
    last_analysis: dict[str, Any] | None = None
    coach_agent: str = ""
    revision: int = 0
    analysis_id: str = ""
    analysis_history: dict[int, dict[str, Any]] = field(default_factory=dict)
    job_id: str | None = None
    analysis_job_id: str | None = None
    replay_seats: list[dict[str, Any] | None] | None = None
    blind_mode: bool = False
    force_visibility: str | None = None
    integrity_flags: dict[str, Any] = field(
        default_factory=lambda: {"xray_ever_enabled": False, "coach_count": 0, "preview_count": 0}
    )
    prompt_shown_at: float = field(default_factory=time.perf_counter)
    auto_save_dir: Path | None = None
    auto_saved_path: str | None = None
    lock: RLock = field(default_factory=RLock)
    created_at: float = field(default_factory=time.time)


def _visible_rows(rows: list[dict[str, Any]], observer: int, mode: str, key: str) -> list[dict[str, Any]]:
    """实时、回看和导出共用同一套日志裁剪，先隔离事件再处理动作文案。"""
    result = []
    for row in rows:
        if row.get("_viewer", observer) != observer:
            continue
        visible = {k: v for k, v in row.items() if not k.startswith("_")}
        if "_viewer" not in row and row.get("seat") != observer:
            if key == "action_text":
                continue
            visible[key] = row.get("_public_action", "对手行动")
            visible["winrate_actor"] = None
        result.append(visible)
    return result


class MatchService:
    """对局服务。"""

    def __init__(
        self,
        cfg: WorkbenchConfig,
        bridge: Any,
        catalog: CardCatalog,
        registry: AgentRegistry,
        decks: DeckStore,
        jobs: JobRunner,
        events: EventBus,
        personas_yaml: str = "",
    ) -> None:
        """构造服务。

        Args:
            cfg: 工作台配置。
            bridge: 统一内核模块。
            catalog: 卡表。
            registry: 适配器注册表。
            decks: 卡组目录。
            jobs: 作业队列。
            events: 事件总线。
            personas_yaml: 战术教师人格配置文本。
        """
        self._cfg = cfg
        self._bridge = bridge
        self._catalog = catalog
        self._registry = registry
        self._decks = decks
        self._jobs = jobs
        self._events = events
        self._personas_yaml = personas_yaml
        self._matches: dict[str, Match] = {}
        self._videos: dict[str, tuple[Path, str, str, int]] = {}
        self._deck_lock = RLock()
        self._pack_sha256 = hashlib.sha256(cfg.pack_path.read_bytes()).hexdigest()
        self._meta_pool: Any = None
        self._deck_index: dict[str, int] = {}
        self._recommended_budgets: dict[str, str] = {}
        self._recommendation_snapshot = b""
        self._refresh_decks()

    # ------------------------------------------------------------------ 卡组与配置

    def _new_meta_pool(self) -> Any:
        """创建一个只用于读取卡组目录的临时引擎实例。"""
        return self._bridge.RiftboundEnvPool(
            str(self._cfg.pack_path),
            str(self._cfg.merged_decks_dir),
            1,
            enable_privileged=False,
        )

    def _refresh_decks(self) -> None:
        """检测卡组目录变化并刷新索引（热更新）。"""
        with self._deck_lock:
            self._refresh_locked()

    def _refresh_locked(self) -> None:
        changed = self._decks.refresh() or self._meta_pool is None
        if changed:
            self._meta_pool = self._new_meta_pool()
            self._card_ids = list(self._meta_pool.card_ids())
        self._refresh_recommendations(force=changed)
        self._deck_index = {slug: idx for idx, slug in enumerate(self._meta_pool.deck_ids())}

    def _refresh_recommendations(self, *, force: bool = False) -> None:
        """依据当前发行锁定的推荐表校验牌表指纹。"""
        snapshot = self._cfg.recommendations_snapshot
        if force or snapshot != self._recommendation_snapshot:
            self._recommended_budgets = load_recommendations(
                self._decks.merged_dir, self._decks.list_summaries(), snapshot=snapshot
            )
            self._recommendation_snapshot = snapshot

    def list_decks(self) -> list[dict[str, Any]]:
        """列出全部卡组。

        Returns:
            卡组摘要列表。
        """
        self._refresh_decks()
        out: list[dict[str, Any]] = []
        for item in self._decks.list_summaries(self._catalog.name):
            out.append(
                {
                    "id": item.id,
                    "name": item.name,
                    "legend_id": item.legend_id,
                    "champion_id": item.champion_id,
                    "source": item.source,
                    "recommended_budget": self._recommended_budgets.get(item.id, DEFAULT_MATCH_BUDGET),
                }
            )
        return out

    def deck_definition(self, deck_id: str) -> dict[str, Any]:
        """返回工坊可编辑的牌组副本

        Args:
            deck_id: 牌组标识。

        Returns:
            包含主牌组、自选英雄和各分区的牌表。
        """
        with self._deck_lock:
            self._refresh_decks()
            return self._decks.definition(deck_id)

    def _validate_native_deck(self, folder: Path) -> None:
        """由当前原生规则开局确认牌表可用，保留既有的同名牌表直到验证成功。"""
        try:
            draft = EngineSession(
                self._bridge, self._cfg.pack_path, folder, (0, 0), 0, 0, EngineOptions(expose_mulligan=True)
            )
            draft.describe(viewer_seat=0)
        except (ValueError, RuntimeError) as exc:
            raise ValueError("原生规则拒绝该牌组，请检查分区和自选英雄") from exc

    def save_deck(self, deck: dict[str, Any]) -> dict[str, Any]:
        """保存自定义卡组并立即生效。

        Args:
            deck: 组牌器形状的卡组。

        Returns:
            卡组摘要。

        Raises:
            ValueError: 卡组不合法。
        """
        with self._deck_lock:
            if errors := self._decks.validate(deck):
                raise ValueError("；".join(errors))
            known = set(self._card_ids)
            if (
                any(
                    card not in known
                    for zone in ("main", "runes", "battlefields", "extra_legends")
                    for card in deck.get(zone) or []
                )
                or deck["legend"] not in known
            ):
                raise ValueError("牌组包含当前规则包中不存在的卡牌")
            summary = self._decks.save_custom(deck, validate_native=self._validate_native_deck)
            self._meta_pool = None
            self._refresh_decks()
        return {
            "id": summary.id,
            "name": summary.name,
            "legend_id": summary.legend_id,
            "champion_id": summary.champion_id,
            "source": summary.source,
        }

    def delete_deck(self, deck_id: str) -> bool:
        """删除自定义卡组。

        Args:
            deck_id: 卡组 slug。

        Returns:
            是否删除成功。
        """
        with self._deck_lock:
            removed = self._decks.delete_custom(deck_id)
            if removed:
                self._meta_pool = None
            self._refresh_decks()
        return removed

    def _replay_index(self) -> dict[str, dict[str, Any]]:
        """扫描 Codex 历史对局。"""
        out: dict[str, dict[str, Any]] = {}
        for folder in self._cfg.codex_runs_dirs:
            if not folder.is_dir():
                continue
            series = "R1" if folder.name.endswith("_r1_mcts") else "R0"
            for path in sorted(folder.glob("game_*_state.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                game = path.stem.removesuffix("_state")
                out[f"{series}_{game}"] = {
                    "id": f"{series}_{game}",
                    "series": series,
                    "game": game,
                    "deck0": data.get("deck0"),
                    "deck1": data.get("deck1"),
                    "total_steps": len(data.get("history") or []),
                    "path": str(path),
                }
        return out

    def _available_cot_adapters(self) -> tuple[CotAdapterSpec, ...]:
        """实时发现可用的 V8.5 思维链旁路清单（环境变量优先，其次扫描 `models/riftbound/cot_v8*.safetensors`）。"""
        if not self._cfg.ai_enabled:
            return ()
        from tcg_ai.common.assets import data_root

        return discover_cot_adapters(data_root(), self._cfg.cot_adapter_path)

    def _cot_coach_config(self) -> dict[str, Any]:
        """构造 `/api/v1/config` 的 `cot_coach` 配置段。"""
        adapters = self._available_cot_adapters()
        default_id: str | None = None
        if self._cfg.cot_adapter_path is not None:
            env_resolved = self._cfg.cot_adapter_path.resolve()
            for spec in adapters:
                if spec.path == env_resolved:
                    default_id = spec.id
                    break
        if default_id is None and adapters:
            default_id = adapters[0].id
        return {
            "default_enabled": default_id is not None,
            "default_adapter_id": default_id,
            "adapters": [
                {
                    "id": spec.id,
                    "name": spec.name,
                    "size_mb": spec.size_mb,
                    "base_hint": spec.base_hint,
                }
                for spec in adapters
            ],
        }

    def _resolve_cot_request(
        self,
        cot_enabled: bool | None,
        cot_adapter_id: str | None,
    ) -> tuple[Path | None, CotAdapterSpec | None, str | None, bool]:
        """解析单次 `/analyze` 请求对应的 V8.5 思维链旁路路径与降级文案。

        Returns:
            `(adapter_path, adapter_spec, notice_zh, explicit_requested)`。
        """
        if cot_enabled is False:
            return None, None, None, False
        adapters = self._available_cot_adapters()
        by_id = {spec.id: spec for spec in adapters}

        if cot_adapter_id:
            spec = by_id.get(cot_adapter_id)
            if spec is not None:
                return spec.path, spec, None, True
            return None, None, f"未找到指定的思维链旁路权重（{cot_adapter_id}），已回退为常规教练分析。", True

        if cot_enabled is True:
            if self._cfg.cot_adapter_path is not None:
                env_resolved = self._cfg.cot_adapter_path.resolve()
                spec = next((item for item in adapters if item.path == env_resolved), None)
                return self._cfg.cot_adapter_path, spec, None, True
            if adapters:
                return adapters[0].path, adapters[0], None, True
            return None, None, "当前未检测到可用的 V8.5 思维链旁路权重，已展示常规教练分析。", True

        # 未显式传参时严格保持既有行为：仅在环境变量配置 cot_adapter_path 时启用，零额外开销。
        if self._cfg.cot_adapter_path is not None:
            env_resolved = self._cfg.cot_adapter_path.resolve()
            spec = next((item for item in adapters if item.path == env_resolved), None)
            return self._cfg.cot_adapter_path, spec, None, False
        return None, None, None, False

    def config(self) -> dict[str, Any]:
        """返回前端启动所需的全部配置。

        Returns:
            配置字典。
        """
        replays = self._replay_index()
        return {
            "engine": kernel_info(self._cfg),
            "agents": self._registry.list_json(),
            "default_model": self._registry.default_id(),
            "decks": self.list_decks(),
            "replays": [{k: v for k, v in item.items() if k != "path"} for item in replays.values()],
            "modes": list(MODES) if self._cfg.ai_enabled else ["hotseat", "replay"],
            "domains": list(labels.DOMAIN_ZH),
            "score_goal": SCORE_GOAL,
            "fold_defaults": {
                "human_only": {
                    "fold_forced_single": True,
                    "fold_equivalent_runes": True,
                },
                "cross_engine": {
                    "fold_forced_single": False,
                    "fold_equivalent_runes": False,
                },
            },
            "video_export": video_export_capability(self._cfg),
            "cot_coach": self._cot_coach_config(),
        }

    # ------------------------------------------------------------------ 对局生命周期

    def _get(self, match_id: str) -> Match:
        """按号取对局。

        Args:
            match_id: 对局号。

        Returns:
            对局记录。

        Raises:
            NotFound: 对局不存在。
        """
        match = self._matches.get(match_id)
        if match is None:
            raise NotFound(f"对局不存在：{match_id}")
        return match

    def _agent(self, agent_id: str) -> Any:
        """按 id 取适配器；未知 id 视为参数错误（422）而不是 404。

        Args:
            agent_id: 适配器 id。

        Returns:
            适配器实例。

        Raises:
            ValueError: 适配器不存在。
        """
        try:
            return self._registry.get(agent_id)
        except KeyError as exc:
            raise ValueError(f"未知的 AI：{agent_id}") from exc

    def _deck_index_of(self, slug: str) -> int:
        """把卡组 slug 转成引擎下标。

        Args:
            slug: 卡组 slug。

        Returns:
            引擎卡组下标。

        Raises:
            ValueError: 卡组不在目录里。
        """
        if slug not in self._deck_index:
            raise ValueError(f"卡组不在当前目录中：{slug}")
        return self._deck_index[slug]

    def _deck_name(self, slug: str) -> str:
        """取卡组展示名。"""
        for item in self.list_decks():
            if item["id"] == slug:
                return item["name"]
        return slug

    def _resolve_deck(self, requested: Any) -> str:
        """在选档前确定随机卡组，并保留未指定卡组时的原有默认值。"""
        if requested == "random":
            return secrets.choice(tuple(self._deck_index))
        return str(requested or next(iter(self._deck_index)))

    def _parse_seats(
        self, payload: dict[str, Any], mode: str, deck_slugs: tuple[str, str]
    ) -> tuple[list[SeatBinding], int | None]:
        """解析席位绑定。

        Args:
            payload: 开局参数。
            mode: 对局模式。
            deck_slugs: 两席实际使用的卡组标识。

        Returns:
            `(席位绑定列表, 人类席位或 None)`。

        Raises:
            ValueError: AI 或预算不存在。
        """
        if mode not in ("hotseat", "replay") and not self._cfg.ai_enabled:
            raise AgentUnavailable("未启用 AI，请选择本机双人模式")
        if mode == "hotseat" or mode == "replay":
            return [SeatBinding(HUMAN), SeatBinding(HUMAN)], None
        if mode == "pve":
            human = int(payload.get("human_seat", 0))
            if human not in (0, 1):
                raise ValueError("human_seat 只能是 0 或 1")
            opponent = str(payload.get("opponent") or self._registry.default_id())
            budget = str(payload.get("search_budget") or self._default_budget(opponent, deck_slugs[1 - human]))
            seats = [SeatBinding(HUMAN), SeatBinding(HUMAN)]
            if opponent == HUMAN:
                raise ValueError("人机对局需要 AI 对手")
            seats[1 - human] = SeatBinding(opponent, budget)
            return seats, human
        seats = []
        for seat in (0, 1):
            agent_id = str(payload.get(f"seat{seat}_agent") or self._registry.default_id())
            budget = str(payload.get(f"seat{seat}_search") or self._default_budget(agent_id, deck_slugs[seat]))
            if agent_id == HUMAN:
                raise ValueError("自动对局需要两名 AI")
            seats.append(SeatBinding(agent_id, budget))
        return seats, None

    def _default_budget(self, agent_id: str, deck_slug: str = "") -> str:
        """主推理模型按己方牌组推荐，未评测牌组用标准搜索，不指定牌组的教练快评用直选。"""
        adapter = self._agent(agent_id)
        if getattr(adapter, "is_primary_m1", False) or (
            agent_id == self._registry.default_id() and adapter.family == "feat4"
        ):
            return self._recommended_budgets.get(deck_slug, DEFAULT_MATCH_BUDGET) if deck_slug else DIRECT
        return adapter.budgets[0].id if adapter.budgets else ""

    def _validate_seats(self, seats: list[SeatBinding]) -> None:
        """校验席位绑定的 AI 与预算都存在。

        Raises:
            ValueError: AI 或预算不存在。
        """
        for binding in seats:
            adapter = self._agent(binding.agent_id)
            if binding.agent_id != HUMAN:
                adapter.budget(binding.budget_id)

    def _engine_options(self, payload: dict[str, Any], seats: list[SeatBinding]) -> EngineOptions:
        """推导引擎构造开关。

        Args:
            payload: 开局参数。
            seats: 席位绑定。

        Returns:
            引擎开关。
        """
        fold = payload.get("engine") or {}
        coach = self._agent(str(payload.get("coach_agent") or self._registry.default_id()))
        # 选票下标在开局时确定，教练与对战保持相同的动作编码。
        cross = (
            coach.family == "feat4"
            or self._agent(self._registry.default_id()).family == "feat4"
            or any(self._agent(s.agent_id).family == "feat4" for s in seats)
        )
        has_human = any(s.agent_id == HUMAN for s in seats)
        raw_pv = fold.get("payment_version")
        payment_version = (2 if cross else 0) if raw_pv is None else int(raw_pv)
        if payment_version not in (0, 1, 2):
            raise ValueError("payment_version 只能是 0、1 或 2")
        return EngineOptions(
            fold_forced_single=bool(fold.get("fold_forced_single", not cross)),
            fold_equivalent_runes=bool(fold.get("fold_equivalent_runes", not cross)),
            expose_mulligan=bool(fold.get("expose_mulligan", has_human or cross)),
            record_trace=False,
            payment_version=payment_version,
        )

    def _new_session(
        self,
        slugs: tuple[str, str],
        seed: int,
        first_seat: int,
        options: EngineOptions,
        expected: tuple[str, str] | None = None,
    ) -> EngineSession:
        # 目录热更新可能重排索引。先按标识解析，再核对牌表与规则包，拒绝在错误发行上重放。
        with self._deck_lock:
            self._refresh_decks()
            if hashlib.sha256(self._cfg.pack_path.read_bytes()).hexdigest() != self._pack_sha256:
                raise Conflict("规则包已变更，请重启服务")
            indices = (self._deck_index_of(slugs[0]), self._deck_index_of(slugs[1]))
            digests = (
                self._decks.file_sha256(slugs[0]),
                self._decks.file_sha256(slugs[1]),
            )
            if expected is not None and expected != digests:
                raise Conflict("牌表文件已变化，请恢复原版再复盘")
            session = EngineSession(
                self._bridge,
                self._cfg.pack_path,
                self._cfg.merged_decks_dir,
                indices,
                seed,
                first_seat,
                options,
                self._personas_yaml,
            )
            session.deck_file_sha256 = digests
            session.describe()
            return session

    @staticmethod
    def _initial_viewer(session: EngineSession, mode: str, human: int | None, payload: dict[str, Any]) -> int:
        if mode == "pve":
            return int(human or 0)
        if mode == "hotseat":
            return int(session.describe().get("active_seat") or 0)
        requested = payload.get("viewer_seat", 0)
        if type(requested) is not int or requested not in (0, 1):
            raise ValueError("无效观看席位")
        return requested

    def create_match(self, payload: dict[str, Any]) -> dict[str, Any]:
        """开一局新对局。

        Args:
            payload: 开局参数。

        Returns:
            视图模型。

        Raises:
            ValueError: 参数不合法。
        """
        mode = str(payload.get("mode") or "pve")
        if mode not in ("hotseat", "pve", "ai_vs_ai"):
            raise ValueError("请从复盘入口载入对局")
        if payload.get("god"):
            raise PermissionDenied("对局只允许按授权席位查看")
        self._refresh_decks()
        deck0 = self._resolve_deck(payload.get("deck0"))
        deck1 = self._resolve_deck(payload.get("deck1"))
        seed = secrets.randbits(63)
        first_raw = payload.get("first_seat")
        first_seat = secrets.randbelow(2) if first_raw in (None, "", "random") else int(first_raw)
        if first_seat not in (0, 1):
            raise ValueError("先手席位应为 0 或 1")
        seats, human_seat = self._parse_seats(payload, mode, (deck0, deck1))
        self._validate_seats(seats)
        options = self._engine_options(payload, seats)
        force_visibility_raw = payload.get("force_visibility")
        force_visibility: str | None = None
        if force_visibility_raw not in (None, ""):
            force_visibility = str(force_visibility_raw).strip().lower()
            if force_visibility not in ("open", "closed"):
                raise ValueError("force_visibility 只能为 open 或 closed")
        blind_mode = bool(payload.get("blind_mode", False))
        auto_save_dir = self._resolve_auto_save_dir(payload)
        session = self._new_session((deck0, deck1), seed, first_seat, options)
        session.force_visibility = force_visibility
        xray_enabled = bool(payload.get("xray", mode == "ai_vs_ai"))
        match = Match(
            match_id=secrets.token_urlsafe(12),
            mode=mode,
            session=session,
            seats=seats,
            human_seat=human_seat,
            viewer=self._initial_viewer(session, mode, human_seat, payload),
            deck_slugs=(deck0, deck1),
            deck_names=(self._deck_name(deck0), self._deck_name(deck1)),
            xray_enabled=xray_enabled,
            coach_agent=str(payload.get("coach_agent") or self._registry.default_id()),
            auto_pass=bool(payload.get("auto_pass", mode in ("pve", "hotseat"))),
            auto=bool(payload.get("auto", False)),
            auto_ai=bool(payload.get("auto_ai", True)),
            auto_interval_ms=int(payload.get("auto_interval_ms") or 450),
            blind_mode=blind_mode,
            force_visibility=force_visibility,
            integrity_flags={
                "xray_ever_enabled": bool(xray_enabled),
                "coach_count": 0,
                "preview_count": 0,
            },
            auto_save_dir=auto_save_dir,
        )
        self._matches[match.match_id] = match
        self._after_change(match)
        return self.view(match)

    def _resolve_auto_save_dir(self, payload: dict[str, Any]) -> Path | None:
        """解析终局自动落盘目录（仅在显式开启或配置环境变量时启用）。"""
        raw_dir = payload.get("auto_save_dir") or os.environ.get(_ENV_AUTOSAVE_DIR)
        if raw_dir:
            return Path(str(raw_dir)).resolve()
        if payload.get("auto_save_on_finish") is True:
            return (self._cfg.workbench_dir / "replays").resolve()
        return None

    def load_replay(self, payload: dict[str, Any]) -> dict[str, Any]:
        """载入一盘 Codex 历史对局并定位到指定步。

        Args:
            payload: `{replay_id, step, takeover_mode, opponent, search_budget}`。

        Returns:
            视图模型。

        Raises:
            NotFound: 复盘不存在。
        """
        info = self._replay_index().get(str(payload.get("replay_id") or ""))
        if info is None:
            raise NotFound(f"找不到历史复盘：{payload.get('replay_id')}")
        target = max(
            0,
            min(int(payload.get("step", info["total_steps"])), int(info["total_steps"])),
        )
        raw = json.loads(Path(info["path"]).read_text(encoding="utf-8"))
        self._refresh_decks()
        deck0, deck1 = str(raw["deck0"]), str(raw["deck1"])
        options = EngineOptions(fold_forced_single=True, fold_equivalent_runes=False, expose_mulligan=False)
        session = self._new_session((deck0, deck1), int(raw["seed"]), int(raw["starting_seat"]), options)
        rows = raw.get("history") or []
        codex_seat = int(raw.get("codex_seat", 0))
        mode = "replay"
        seats, human_seat = [SeatBinding(HUMAN), SeatBinding(HUMAN)], None
        self._validate_seats(seats)
        match = Match(
            match_id=secrets.token_urlsafe(12),
            mode=mode,
            session=session,
            seats=seats,
            human_seat=human_seat,
            viewer=codex_seat,
            deck_slugs=(deck0, deck1),
            deck_names=(self._deck_name(deck0), self._deck_name(deck1)),
            xray_enabled=False,
            coach_agent=self._registry.default_id(),
            auto_pass=bool(payload.get("auto_pass", False)),
            source_replay=f"{info['id']} @ step {target}",
        )
        # 步号从 1 开始。在目标决策之前停下，逐步保留展示发生时刻。
        for row in rows[: max(0, target - 1)]:
            record = session.apply(action_from_json(row["action"]))
            self._append_disclosures(match, record)
        self._matches[match.match_id] = match
        return self.view(match)

    def import_replay(self, payload: dict[str, Any]) -> dict[str, Any]:
        """导入工作台导出的对局 JSON（`riftbound-*.json`）并进入复盘模式。

        Args:
            payload: 导出的对局字典，或 `{replay, step, viewer_seat}` 包装对象。

        Returns:
            只读复盘的席位视图。

        Raises:
            ValueError: 缺少必要字段、卡组无法解析或动作重放失败。
        """
        raw = payload.get("replay") if isinstance(payload.get("replay"), dict) else payload
        if raw.get("game_id", "riftbound") != "riftbound":
            raise ValueError("复盘与当前游戏不一致")
        if raw.get("scope") == "seat":
            raise ValueError("席位回顾不含重放数据，请在终局后授权导出完整复盘")
        if raw.get("pack_sha256", self._pack_sha256) != self._pack_sha256:
            raise ValueError("复盘规则包与当前发行不一致")
        sess_raw = raw.get("session")
        if not isinstance(sess_raw, dict):
            raise TypeError("对局 JSON 缺少 session 字段")
        history_raw = sess_raw.get("history")
        if not isinstance(history_raw, list):
            raise TypeError("对局 JSON 缺少 session.history 字段")

        self._refresh_decks()
        raw_decks = raw.get("decks")
        resolved_slugs: list[str] = []
        for slot in (0, 1):
            slug = str(raw_decks[slot]) if isinstance(raw_decks, list) and len(raw_decks) > slot else ""
            if slug and slug in self._deck_index:
                resolved_slugs.append(slug)
            else:
                raise ValueError(f"无法解析席 {slot} 卡组：{slug or '(空)'}")

        raw_opts = sess_raw.get("engine_options") if isinstance(sess_raw.get("engine_options"), dict) else {}
        options = EngineOptions(
            fold_forced_single=bool(raw_opts.get("fold_forced_single", False)),
            fold_equivalent_runes=bool(raw_opts.get("fold_equivalent_runes", False)),
            expose_mulligan=bool(raw_opts.get("expose_mulligan", True)),
            record_trace=False,
            payment_version=int(raw_opts.get("payment_version", 0)),
        )
        seed = sess_raw.get("seed")
        if type(seed) is str and 0 < len(seed) <= 20 and seed.isascii() and seed.isdecimal():
            seed = int(seed)
        first_seat = sess_raw.get("first_seat")
        if type(seed) is not int or not 0 <= seed < 2**64 or type(first_seat) is not int or first_seat not in (0, 1):
            raise ValueError("复盘开局条件无效")
        hashes = raw.get("deck_file_sha256")
        if hashes is not None and (not isinstance(hashes, list) or len(hashes) != 2):
            raise ValueError("复盘的牌表摘要无效")
        session = self._new_session(
            (resolved_slugs[0], resolved_slugs[1]),
            seed,
            first_seat,
            options,
            tuple(hashes) if hashes is not None else None,
        )

        total = len(history_raw)
        step_raw = payload.get("step")
        target = total if step_raw in (None, "") else int(step_raw)
        if not 0 <= target <= total:
            raise ValueError("复盘步号越界")
        actions = [action_from_json(row) for row in history_raw[:target]]

        raw_seats = raw.get("seats") if isinstance(raw.get("seats"), list) else []
        replay_seats: list[dict[str, Any] | None] = []
        for slot in (0, 1):
            entry = raw_seats[slot] if slot < len(raw_seats) and isinstance(raw_seats[slot], dict) else None
            if entry is not None:
                replay_seats.append(
                    {
                        "agent": str(entry.get("agent") or HUMAN),
                        "budget": str(entry.get("budget") or ""),
                    }
                )
            else:
                replay_seats.append(None)

        default_coach = self._registry.default_id()
        source_id = str(raw.get("match_id") or "json")
        match = Match(
            match_id=secrets.token_urlsafe(12),
            mode="replay",
            session=session,
            seats=[SeatBinding(HUMAN), SeatBinding(HUMAN)],
            human_seat=None,
            viewer=self._initial_viewer(session, "replay", None, payload),
            deck_slugs=(resolved_slugs[0], resolved_slugs[1]),
            deck_names=(
                self._deck_name(resolved_slugs[0]),
                self._deck_name(resolved_slugs[1]),
            ),
            xray_enabled=False,
            coach_agent=default_coach,
            auto_pass=False,
            source_replay=f"import:{source_id}",
            replay_seats=replay_seats,
        )
        # 回放文件中的文本和分析不能当作当前席位的授权证明。按原生重放重建日志。
        for act in actions:
            before = session.describe()
            record = session.apply(act)
            self._append_log(match, record, before, "复盘", None, None)
        self._matches[match.match_id] = match
        return self.view(match)

    # ------------------------------------------------------------------ 视频导出

    def build_video_storyboard(self, match_id: str, options: VideoExportOptions) -> dict[str, Any]:
        """为指定对局编译完整视频分镜（同步纯数据，不启动浏览器）。

        Args:
            match_id: 对局号。
            options: 视频导出参数。

        Returns:
            视频分镜字典。

        Raises:
            PermissionDenied: 请求了非授权席位。
            ValueError: 对局尚无步数。
        """
        match = self._get(match_id)
        with match.lock:
            self._resolve_view(match, {}, options.perspective, options.viewer_seat)
            if self._handoff_seat(match) is not None:
                raise PermissionDenied("换手期间不能导出视频")
            if match.session.step_count == 0:
                raise ValueError("当前对局还没有可导出的步数")
            history = list(match.session.history)
            file_hashes = match.session.deck_file_sha256
            seed = match.session.seed
            first_seat = match.session.first_seat
            engine_opts = match.session.options
            deck_names = tuple(name if seat == match.viewer else "未公开" for seat, name in enumerate(match.deck_names))
            mode = match.mode
            viewer = options.viewer_seat
            seat_metas = [self._seat_meta(match, seat, viewer) for seat in (0, 1)]
            log_rows = _visible_rows(match.log, match.viewer, VIEW_SEAT, "text")
            winrate_rows = _visible_rows(match.winrate, match.viewer, VIEW_SEAT, "action_text")

        return build_video_storyboard(
            session_factory=lambda: self._new_session(match.deck_slugs, seed, first_seat, engine_opts, file_hashes),
            history=history,
            catalog=self._catalog,
            card_ids=self._card_ids,
            seat_metas=seat_metas,
            match_id=match_id,
            mode=mode,
            deck_names=deck_names,
            first_seat=first_seat,
            log_rows=log_rows,
            winrate_rows=winrate_rows,
            options=options,
        )

    def request_video_export(self, match_id: str, payload: dict[str, Any], *, server_base_url: str) -> dict[str, Any]:
        """提交异步视频导出作业并立即返回作业回执。

        Args:
            match_id: 对局号。
            payload: 视频导出参数。
            server_base_url: 当前工作台 HTTP 服务根地址。

        Returns:
            作业回执字典（客户端轮询 `GET /api/v1/jobs/{id}` 获取进度与下载地址）。

        Raises:
            AgentUnavailable: 本机缺少无头浏览器或 FFmpeg。
            PermissionDenied: 未获授权的观看席位。
            ValueError: 参数或对局状态不合法。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_revision(match, payload)
            self._resolve_view(match, {}, payload.get("perspective"), payload.get("viewer_seat"))
            options = VideoExportOptions.from_payload({"viewer_seat": match.viewer, **payload})
            cap = video_export_capability(self._cfg)
            if not cap["ready"]:
                raise AgentUnavailable(f"视频导出暂不可用：{cap['reason']}")
            self._resolve_view(match, {}, options.perspective, options.viewer_seat)
            if self._handoff_seat(match) is not None:
                raise PermissionDenied("换手期间不能导出视频")
            if match.session.step_count == 0:
                raise ValueError("当前对局还没有可导出的步数")
            history = list(match.session.history)
            file_hashes = match.session.deck_file_sha256
            seed = match.session.seed
            first_seat = match.session.first_seat
            engine_opts = match.session.options
            deck_names = tuple(name if seat == match.viewer else "未公开" for seat, name in enumerate(match.deck_names))
            mode = match.mode
            seat_metas = [self._seat_meta(match, seat, options.viewer_seat) for seat in (0, 1)]
            log_rows = _visible_rows(match.log, match.viewer, VIEW_SEAT, "text")
            winrate_rows = _visible_rows(match.winrate, match.viewer, VIEW_SEAT, "action_text")
            source_label = (match.source_replay or "").removeprefix("import:") or match_id

        safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in source_label)[:32] or match_id
        video_id = secrets.token_urlsafe(10)
        filename = f"riftbound-{safe_tag}.mp4"
        output_path = self._cfg.videos_dir / f"{video_id}.mp4"
        job_holder: list[Job] = []

        def report(progress: dict[str, Any]) -> None:
            if job_holder:
                job_holder[0].progress = progress

        def run(token: CancelToken) -> dict[str, Any]:
            report(
                {
                    "stage": "storyboard",
                    "current": 0,
                    "total": len(history),
                    "percent": 2,
                    "message": "正在重放对局并生成分镜…",
                }
            )
            token.check()
            storyboard = build_video_storyboard(
                session_factory=lambda: self._new_session(match.deck_slugs, seed, first_seat, engine_opts, file_hashes),
                history=history,
                catalog=self._catalog,
                card_ids=self._card_ids,
                seat_metas=seat_metas,
                match_id=match_id,
                mode=mode,
                deck_names=deck_names,
                first_seat=first_seat,
                log_rows=log_rows,
                winrate_rows=winrate_rows,
                options=options,
            )
            token.check()
            result = render_storyboard_to_mp4(
                storyboard,
                server_base_url=server_base_url,
                cfg=self._cfg,
                output_path=output_path,
                token=token,
                on_progress=report,
            )
            self._videos[video_id] = (
                output_path,
                filename,
                match_id,
                options.viewer_seat,
            )
            return {
                "video_id": video_id,
                "filename": filename,
                "download_url": f"/api/v1/videos/{video_id}",
                "size_bytes": result["size_bytes"],
                "duration_sec": result["duration_sec"],
                "frame_count": result["frame_count"],
                "width": result["width"],
                "height": result["height"],
                "fps": result["fps"],
                "elapsed_ms": result["elapsed_ms"],
                "preset": result["preset"],
                "perspective": result["perspective"],
            }

        job = self._jobs.submit(run, kind="video", match_id=match_id)
        job_holder.append(job)
        return job.to_json()

    def get_video_file(self, video_id: str) -> tuple[Path, str, str, int]:
        """按视频 ID 查询已生成的 MP4 文件路径与下载文件名。

        Args:
            video_id: 视频编号。

        Returns:
            `(本地路径, 下载文件名, 对局号, 授权席位)`。

        Raises:
            NotFound: 视频不存在或已被清理。
        """
        entry = self._videos.get(video_id)
        if entry is None or not entry[0].is_file():
            raise NotFound(f"视频不存在：{video_id}")
        return entry

    # ------------------------------------------------------------------ 视图

    @staticmethod
    def _resolve_view(match: Match, desc: dict[str, Any], view_mode: str | None, seat: Any) -> tuple[int, str]:
        if view_mode not in (None, VIEW_SEAT):
            raise PermissionDenied("只允许已授权的席位视角")
        if seat is not None:
            MatchService._check_seat({"seat": seat}, match.viewer)
        return match.viewer, VIEW_SEAT

    @staticmethod
    def _handoff_seat(match: Match) -> int | None:
        if match.mode != "hotseat":
            return None
        current = match.session.describe()
        if current.get("done") or current["active_seat"] == match.viewer:
            return None
        return int(current["active_seat"])

    @staticmethod
    def _check_seat(payload: dict[str, Any], expected: int) -> None:
        try:
            require_seat(payload, expected)
        except SeatDenied as exc:
            raise PermissionDenied("该席位未授权") from exc

    @staticmethod
    def _check_revision(match: Match, payload: dict[str, Any]) -> None:
        try:
            require_revision(payload, match.revision)
        except StaleRevision as exc:
            raise Conflict("局面已变化，请刷新后重试") from exc

    def _check_live(self, match: Match, payload: dict[str, Any]) -> None:
        self._check_revision(match, payload)
        if match.mode == "replay":
            raise PermissionDenied("复盘只读，请先分叉")
        if self._handoff_seat(match) is not None:
            raise PermissionDenied("请先确认换手")

    def _check_ballot(self, match: Match, payload: dict[str, Any], desc: dict[str, Any]) -> None:
        self._check_live(match, payload)
        self._check_seat(payload, match.viewer)
        if desc.get("active_seat") != match.viewer or match.seats[match.viewer].agent_id != HUMAN:
            raise PermissionDenied("当前席位没有操作权")
        if type(payload.get("request_id")) is not int or payload["request_id"] != desc.get("request_id"):
            raise Conflict("选票已过期，请重新选择")

    def handoff(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """确认同机换手，关闭前一席的事件流

        Args:
            match_id: 本机双人对局号。
            payload: 下一席位与当前局面版本。

        Returns:
            新席位的投影视图。

        Raises:
            Conflict: 当前没有待确认的换手或局面已变化。
            PermissionDenied: 请求席位不匹配。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_revision(match, payload)
            next_seat = self._handoff_seat(match)
            if next_seat is None:
                raise Conflict("无需换手")
            self._check_seat(payload, next_seat)
            self._events.close_match(match_id)
            self._invalidate(match)
            match.viewer = next_seat
            self._maybe_schedule_coach(match)
            return self.view(match)

    def _seat_meta(self, match: Match, seat: int, viewer: int) -> dict[str, Any]:
        """构造席位展示信息。"""
        binding = match.seats[seat]
        deck = (
            {"id": match.deck_slugs[seat], "name": match.deck_names[seat]}
            if seat == viewer
            else {"id": "", "name": "未公开"}
        )
        replay_seat = (
            match.replay_seats[seat] if match.replay_seats is not None and seat < len(match.replay_seats) else None
        )
        if binding.agent_id == HUMAN and replay_seat is not None:
            orig_id = str(replay_seat.get("agent") or HUMAN)
            orig_budget = str(replay_seat.get("budget") or "")
            if orig_id == HUMAN:
                adapter = self._agent(HUMAN)
                name = "你" if seat == viewer else "人类玩家"
                agent_meta = {
                    "id": adapter.id,
                    "name": adapter.name,
                    "family": adapter.family,
                    "capabilities": sorted(adapter.capabilities),
                    "budget": orig_budget,
                }
            else:
                try:
                    adapter = self._agent(orig_id)
                    name = adapter.name
                    agent_meta = {
                        "id": adapter.id,
                        "name": adapter.name,
                        "family": adapter.family,
                        "capabilities": sorted(adapter.capabilities),
                        "budget": orig_budget,
                    }
                except ValueError:
                    name = _KNOWN_AGENT_NAMES.get(orig_id, orig_id)
                    agent_meta = {
                        "id": orig_id,
                        "name": name,
                        "family": "external",
                        "capabilities": [],
                        "budget": orig_budget,
                    }
            return {
                "name": name,
                "agent": agent_meta,
                "deck": deck,
            }
        adapter = self._agent(binding.agent_id)
        if binding.agent_id == HUMAN:
            name = "你" if seat == viewer else "人类玩家"
        elif match.blind_mode and not match.session.describe().get("done"):
            return {
                "name": "AI 对手（盲测）",
                "agent": {
                    "id": "blind_ai",
                    "name": "AI 对手（盲测）",
                    "family": adapter.family,
                    "capabilities": sorted(adapter.capabilities),
                    "budget": "",
                },
                "deck": deck,
            }
        else:
            name = adapter.name
        return {
            "name": name,
            "agent": {
                "id": adapter.id,
                "name": adapter.name,
                "family": adapter.family,
                "capabilities": sorted(adapter.capabilities),
                "budget": binding.budget_id,
            },
            "deck": deck,
        }

    def _thinking(self, match: Match, desc: dict[str, Any]) -> dict[str, Any] | None:
        """返回当前思考态。"""
        # 优先展示 AI 思考，其次是分析作业
        job_id = match.job_id if self._jobs.is_active(match.job_id) else match.analysis_job_id
        if not self._jobs.is_active(job_id):
            return None
        job = self._jobs.get(job_id)
        seat = int(desc.get("active_seat") or 0)
        coach = job_id == match.analysis_job_id
        adapter = self._agent(match.coach_agent if coach else match.seats[seat].agent_id)
        started = (job.started_at or job.created_at) if job else time.time()
        masked = match.blind_mode and not coach and not desc.get("done")
        return {
            "seat": seat,
            "kind": "analyze" if coach else "ai",
            "agent_id": "blind_ai" if masked else adapter.id,
            "agent_name": "AI 对手（盲测）" if masked else adapter.name,
            "elapsed_ms": int((time.time() - started) * 1000),
        }

    def _ballot_meta(self, match: Match, desc: dict[str, Any]) -> dict[str, Any]:
        """计算选票附加元数据（多选掩码 / 分配预算）。"""
        meta: dict[str, Any] = {}
        if desc.get("done"):
            return meta
        kind = str((desc.get("choice_schema") or {}).get("kind") or "")
        if kind in ("Set", "Ordered"):
            mask, can_stop = match.session.prefix_legality([])
            meta["set_meta"] = {"mask": mask, "can_stop": can_stop}
        elif kind == "Allocate":
            pub = match.session.observe_public()
            meta["alloc_meta"] = {
                "budget": int(pub["choice_budget"][0]),
                "min_each": int(pub["choice_alloc_min_each"][0]),
                "max_each": int(pub["choice_alloc_max_each"][0]),
                "allow_unused": bool(pub["choice_alloc_allow_unused"][0]),
            }
        return meta

    def _build(self, match: Match, desc: dict[str, Any], viewer: int, mode: str) -> dict[str, Any]:
        """按观看席位构造视图。"""
        acting = int(desc.get("active_seat") or 0)
        desc = match.session.describe(viewer_seat=viewer)
        observer = viewer
        done = bool(desc.get("done"))
        pending = self._handoff_seat(match)
        visible = match.last_analysis if (match.xray_enabled or match.mode == "replay") and not done else None

        meta = {
            "match_id": match.match_id,
            "mode": match.mode,
            "revision": match.revision,
            "coach_agent": match.coach_agent,
            "xray_enabled": match.xray_enabled,
            "step": match.session.step_count,
            "seats": [self._seat_meta(match, seat, viewer) for seat in (0, 1)],
            "log": _visible_rows(match.log, observer, mode, "text")[-80:],
            "event_times": {
                row["_seq"]: (row["turn"], row["step"]) for row in match.log if row.get("_viewer") == observer
            },
            "winrate": _visible_rows(match.winrate[-240:], observer, mode, "action_text"),
            "xray": visible,
            "priority_mode": "auto" if match.auto_pass else "full",
            "can": {
                "undo": False,
                "ai_step": (not done) and match.seats[acting].agent_id != HUMAN,
                "takeover": False,
                "fork": match.mode == "replay",
            },
            "thinking": self._thinking(match, desc),
        }
        # observe_public 按行动方编码。仅让基地与战场的明置实体参与同名匹配，
        # 避免用手牌或盖伏牌的状态填充公开单位。列号为 entities.rs 的 2 + Category。
        units = [card for card in desc.get("board") or [] if not card.get("hidden_back")]
        statuses = {}
        if units:
            public = match.session.observe_public()
            features = public["entity_num_feat"]
            on_board = (features[..., 3] > 0) | (features[..., 10] > 0)
            statuses = decode_unit_statuses(
                {"board": units},
                dict(public, entity_mask=public["entity_mask"] & on_board),
                self._card_ids,
            )
        result = build_view(
            desc,
            viewer_seat=viewer,
            view_mode=mode,
            catalog=self._catalog,
            match_meta=meta,
            ballot_meta=self._ballot_meta(match, desc) if viewer == acting and match.mode != "replay" else {},
            statuses=statuses,
        )

        if match.mode == "replay" or match.seats[viewer].agent_id != HUMAN or done:
            result["ballot"] = None
        result["handoff_seat"] = pending
        if pending is not None:
            # 换手前两侧的手牌、日志和私有提示都不下发。
            result.update(
                ballot=None,
                log=[],
                winrate=[],
                xray=None,
                thinking=None,
                chain=[],
                battlefields=[],
                disclosures={
                    "viewer_seat": viewer,
                    "events": [],
                    "known_deck_positions": [],
                },
                can=dict.fromkeys(result["can"], False),
            )
            for side in result["seats"]:
                side["hand"] = {"count": side["hand"]["count"]}
                side["deck"] = {"id": "", "name": "未公开"}
                side["base"] = []
        return result

    def view(self, match: Match, view_mode: str | None = None, seat: Any = None) -> dict[str, Any]:
        """返回对局视图。

        Args:
            match: 对局。
            view_mode: 请求的视图模式。
            seat: 请求的观看席位。

        Returns:
            视图模型。
        """
        with match.lock:
            desc = match.session.describe()
            viewer, mode = self._resolve_view(match, desc, view_mode, seat)
            return self._build(match, desc, viewer, mode)

    def get_match(self, match_id: str, view_mode: str | None = None, seat: Any = None) -> dict[str, Any]:
        """按号取视图。

        Args:
            match_id: 对局号。
            view_mode: 请求的视图模式。
            seat: 请求的观看席位。

        Returns:
            视图模型。
        """
        return self.view(self._get(match_id), view_mode, seat)

    def subscribe(self, match_id: str, view_mode: str | None = None, seat: Any = None) -> Subscriber:
        """订阅对局事件流。

        Args:
            match_id: 对局号。
            view_mode: 请求的视图模式。
            seat: 请求的观看席位。

        Returns:
            订阅者对象。
        """
        match = self._get(match_id)
        with match.lock:
            desc = match.session.describe()
            viewer, mode = self._resolve_view(match, desc, view_mode, seat)
            return self._events.subscribe(match_id, viewer, mode)

    def unsubscribe(self, match_id: str, sub: Subscriber) -> None:
        """取消订阅。

        Args:
            match_id: 对局号。
            sub: 订阅者对象。
        """
        self._events.unsubscribe(match_id, sub)

    def _publish_state(self, match: Match) -> None:
        """向全部订阅者推送最新状态。"""
        subs = self._events.subscribers(match.match_id)
        if not subs:
            return
        with match.lock:
            desc = match.session.describe()
            views: dict[tuple[int, str], dict[str, Any]] = {}
            for sub in subs:
                if sub.viewer_seat != match.viewer:
                    continue
                key = self._resolve_view(match, desc, sub.view_mode, sub.viewer_seat)
                if key not in views:
                    views[key] = self._build(match, desc, key[0], key[1])
                sub.put("state", views[key])
            thinking = self._thinking(match, desc)
        for sub in subs:
            if sub.viewer_seat == match.viewer:
                sub.put("thinking", thinking)

    def _publish_analysis(self, match: Match, analysis: dict[str, Any]) -> None:
        """按观看席位过滤后推送分析结果。"""
        for sub in self._events.subscribers(match.match_id):
            if (
                sub.viewer_seat == match.viewer == analysis.get("viewer_seat")
                and (match.xray_enabled or match.mode == "replay")
                and self._handoff_seat(match) is None
            ):
                sub.put("analysis", analysis)

    # ------------------------------------------------------------------ 人类操作

    def _ensure_no_job(self, match: Match) -> None:
        """确保没有正在运行的 AI 作业。

        Raises:
            Conflict: 有作业在运行。
        """
        if self._jobs.is_active(match.job_id):
            raise Conflict("AI 正在思考，请稍候或先取消")

    def submit_action(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """提交人类动作。

        Args:
            match_id: 对局号。
            payload: `{request_id, kind, payload}`。

        Returns:
            视图模型。

        Raises:
            Conflict: AI 正在思考或选票已过期。
            PermissionDenied: 当前不是人类行动窗口。
            ValueError: 动作不合法。
        """
        match = self._get(match_id)
        with match.lock:
            self._ensure_no_job(match)
            desc = match.session.describe()
            self._check_ballot(match, payload, desc)
            if desc.get("done"):
                raise Conflict("对局已结束")
            seat = match.viewer
            request_id = payload["request_id"]
            action = normalize_action(str(payload.get("kind") or "option"), payload.get("payload"))
            if "analysis_id" in payload:
                current = match.last_analysis or {}
                if (
                    not match.analysis_id
                    or payload["analysis_id"] != match.analysis_id
                    or current.get("analysis_id") != match.analysis_id
                    or current.get("revision") != match.revision
                    or current.get("viewer_seat") != seat
                    or request_id is None
                    or current.get("request_id") != int(request_id)
                    or not any(
                        normalize_action(item["action"]["kind"], item["action"]["payload"]) == action
                        for item in current.get("top_candidates", [])
                        if item.get("action")
                    )
                ):
                    raise Conflict("推荐已失效，请在当前局面重新分析")
            think_ms = max(0, round((time.perf_counter() - match.prompt_shown_at) * 1000))
            record = match.session.apply(action)
            self._append_log(match, record, desc, "你", None, think_ms, think_ms=think_ms)
            match.prompt_shown_at = time.perf_counter()
        self._publish_state(match)
        self._after_change(match)
        return self.view(match)

    def prefix(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """查询多选 / 排序选票的前缀合法性。

        Args:
            match_id: 对局号。
            payload: `{request_id, prefix}`。

        Returns:
            `{request_id, prefix, mask, can_stop}`。

        Raises:
            Conflict: AI 正在思考或选票已过期。
        """
        match = self._get(match_id)
        with match.lock:
            self._ensure_no_job(match)
            desc = match.session.describe()
            self._check_ballot(match, payload, desc)
            prefix = [int(x) for x in (payload.get("prefix") or [])]
            mask, can_stop = match.session.prefix_legality(prefix)
        return {
            "request_id": desc.get("request_id"),
            "prefix": prefix,
            "mask": mask,
            "can_stop": can_stop,
        }

    # ------------------------------------------------------------------ AI 编排

    def _position(self, match: Match, seat: int, adapter: object) -> Position | TrustedPosition:
        """仅在本机原生适配器需要同步时传递私有输入，调用方须持锁。"""
        session = match.session
        if not self._registry.is_trusted(adapter):
            return Position.from_projection(session.describe(viewer_seat=seat), seat, session.step_count)
        return TrustedPosition(
            deck_indices=session.deck_indices,
            seed=session.seed,
            first_seat=session.first_seat,
            options=session.options,
            history=tuple(session.history),
            step=session.step_count,
            acting_seat=seat,
            session=session,
        )

    def _append_disclosures(self, match: Match, record: DecisionRecord) -> None:
        """按各席位独立的序号追加展示记录，悔棋和分叉后直接从保留的日志续写。"""
        for observer in (0, 1):
            desc = match.session.describe(viewer_seat=observer)
            events = desc.get("information_events") or []
            if not events:
                continue
            last = next(
                (row["_seq"] for row in reversed(match.log) if row.get("_viewer") == observer),
                -1,
            )
            for raw in events[last + 1 :]:
                if raw.get("viewer", observer) != observer:
                    continue
                event = information_event_view(raw, self._catalog, observer, record.turn, record.step)
                match.log.append(
                    {
                        "_viewer": observer,
                        "_seq": event["seq"],
                        "step": event["step"],
                        "turn": event["turn"],
                        "phase": record.phase,
                        "seat": event.get("viewer", event["player"]),
                        "actor": "查看授权" if "viewer" in event else "信息公开",
                        "text": event["summary_zh"],
                        "winrate_actor": None,
                        "elapsed_ms": None,
                    }
                )

    def _append_log(
        self,
        match: Match,
        record: Any,
        desc_before: dict[str, Any],
        actor: str,
        analysis: Any,
        elapsed_ms: int | None,
        *,
        think_ms: int | None = None,
    ) -> None:
        """记录一步动作与（可选的）胜率点。"""
        viewer = int(record.seat)
        cands = desc_before.get("candidates") or []
        text = action_text(
            record.action,
            cands,
            lambda cand: candidate_label_zh(cand, self._catalog.name, viewer),
        )
        if str(desc_before.get("window", "")).startswith("Mulligan"):
            public = "起手调度"
        elif record.action[0] == "option":
            selected = next((c for c in cands if c.get("idx") == record.action[1]), {})
            kind = str(selected.get("action_kind") or "")
            public = "洞察" if kind in ("PredictKeep", "PredictRecycle") else labels.action_kind_zh(kind) or "选择行动"
        else:
            public = {
                "allocate": "分配",
                "ordered": "指定顺序",
                "amount": "选择数量",
            }.get(record.action[0], "完成选择")
        winrate_actor = None
        if analysis is not None:
            winrate_actor = analysis.search_winrate if analysis.search_winrate is not None else analysis.public_winrate
            before = record.step - 1
            data = dict(
                analysis.to_json(),
                match_id=match.match_id,
                revision=match.revision,
                step=before,
                request_id=desc_before.get("request_id"),
                analysis_id="",
            )
            self._record_analysis(match, data, record.turn)
        for point in reversed(match.winrate):
            if point["step"] != record.step - 1:
                break
            point.update(action_text=text, _public_action=public)
        self._invalidate(match)
        row: dict[str, Any] = {
            "step": record.step,
            "turn": record.turn,
            "phase": record.phase,
            "seat": record.seat,
            "actor": actor,
            "text": text,
            "_public_action": public,
            "winrate_actor": winrate_actor,
            "elapsed_ms": elapsed_ms,
        }
        if think_ms is not None:
            row["think_ms"] = int(think_ms)
        match.log.append(row)
        self._append_disclosures(match, record)
        if match.session.describe().get("done"):
            self._maybe_auto_save(match)

    def _after_change(self, match: Match) -> None:
        """状态变化后：先替人类让过无意义的时点，再按模式推进 AI。"""
        if self._auto_pass(match):
            self._publish_state(match)
        with match.lock:
            match.prompt_shown_at = time.perf_counter()
        self._maybe_schedule_coach(match)
        self._maybe_schedule_ai(match)

    def _auto_pass(self, match: Match) -> int:
        """「仅响应可用时点」：人类没有可用行动时替其让过。

        Args:
            match: 对局。

        Returns:
            自动让过的步数。
        """
        steps = 0
        while steps < 64:
            with match.lock:
                desc = match.session.describe()
                if desc.get("done") or not match.auto_pass or self._handoff_seat(match) is not None:
                    break
                seat = int(desc["active_seat"])
                if match.seats[seat].agent_id != HUMAN:
                    break
                if str((desc.get("choice_schema") or {}).get("kind")) != "Option":
                    break
                cands = desc.get("candidates") or []
                pass_idx = next(
                    (int(c["idx"]) for c in cands if c.get("action_kind") == "Pass"),
                    None,
                )
                if pass_idx is None or human_has_option(desc):
                    break
                record = match.session.apply(("option", pass_idx))
                self._append_log(match, record, desc, "自动让过", None, None)
                steps += 1
        return steps

    def set_priority(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """切换时点模式。

        Args:
            match_id: 对局号。
            payload: §{auto_pass}§；True 为「仅响应可用时点」。

        Returns:
            §{auto_pass}§。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_live(match, payload)
            self._ensure_no_job(match)
            match.auto_pass = bool(payload.get("auto_pass", True))
            enabled = match.auto_pass
        self._after_change(match)
        self._publish_state(match)
        return {"auto_pass": enabled}

    def _maybe_schedule_ai(self, match: Match) -> None:
        """按模式决定是否自动推进 AI。"""
        with match.lock:
            desc = match.session.describe()
            if desc.get("done"):
                return
            seat = int(desc["active_seat"])
            if match.seats[seat].agent_id == HUMAN:
                return
            if match.mode == "pve" and not match.auto_ai:
                return
            if match.mode in ("ai_vs_ai", "replay") and not match.auto:
                return
            auto = match.mode != "pve"
        self._schedule_ai(match, steps=AI_STEP_CAP, auto=auto)

    def _maybe_schedule_coach(self, match: Match) -> None:
        """只为人类实际会拿到的选票自动快评一次，深搜始终由玩家触发。"""
        with match.lock:
            if (
                not match.xray_enabled
                or match.mode == "replay"
                or self._handoff_seat(match) is not None
                or self._jobs.is_active(match.job_id)
                or self._jobs.is_active(match.analysis_job_id)
            ):
                return
            desc = match.session.describe()
            if desc.get("done") or match.seats[int(desc["active_seat"])].agent_id != HUMAN:
                return
            if match.last_analysis and match.last_analysis.get("top_candidates"):
                return
            previous = match.analysis_history.get(match.session.step_count)
            if (
                previous
                and previous["model_id"] == match.coach_agent
                and previous["revision"] == match.revision
                and previous["match_id"] == match.match_id
                and previous["viewer_seat"] == desc["active_seat"]
                and previous["belief_meta"].get("state") != "pending"
                and previous["analysis_id"]
            ):
                match.analysis_id = secrets.token_urlsafe(12)
                match.last_analysis = dict(previous, analysis_id=match.analysis_id)
                return
            adapter = self._agent(match.coach_agent)
            if not adapter.ready or adapter.family != "feat4":
                return
            self.request_analysis(
                match.match_id,
                {
                    "agent_id": adapter.id,
                    "budget": "step_greedy",
                    "revision": match.revision,
                },
            )

    def _schedule_ai(self, match: Match, *, steps: int, auto: bool) -> dict[str, Any]:
        """提交 AI 作业。

        Args:
            match: 对局。
            steps: 最多决策步数。
            auto: 是否自动连续播放。

        Returns:
            作业描述。

        Raises:
            Conflict: 已有作业在运行，或当前没有 AI 行动窗口。
        """
        with match.lock:
            if self._jobs.is_active(match.job_id):
                raise Conflict("已有 AI 作业在运行")
            desc = match.session.describe()
            if desc.get("done") or match.seats[int(desc["active_seat"])].agent_id == HUMAN:
                raise Conflict("当前没有 AI 行动窗口")
            job = self._jobs.submit(
                lambda token: self._run_ai(match, token, steps=steps, auto=auto),
                kind="ai",
                match_id=match.match_id,
                on_done=lambda done: self._on_job_done(match, done),
            )
            match.job_id = job.id
        self._publish_state(match)
        return job.to_json()

    def _on_job_done(self, match: Match, job: Job) -> None:
        """作业结束回调。"""
        with match.lock:
            was_ai = match.job_id == job.id
            if was_ai:
                match.job_id = None
            if match.analysis_job_id == job.id:
                match.analysis_job_id = None
                if job.token.cancelled or job.error:
                    # 中途取消时恢复上一条已完成快评的执行权，丢弃无结果的读牌占位。
                    prior = match.analysis_history.get(match.session.step_count)
                    if not prior or prior["model_id"] != match.coach_agent or prior["revision"] != match.revision:
                        prior = None
                    if prior and prior["belief_meta"].get("state") == "pending":
                        prior = dict(
                            prior,
                            belief_meta=dict(
                                prior["belief_meta"],
                                state="baseline",
                                reason="读牌已取消",
                            ),
                        )
                    match.last_analysis = prior
                    match.analysis_id = prior["analysis_id"] if prior else ""
        if was_ai:
            self._maybe_schedule_coach(match)
        self._publish_state(match)

    def _run_ai(self, match: Match, token: CancelToken, *, steps: int, auto: bool) -> None:
        """AI 连续决策循环。"""
        while steps > 0 and not token.cancelled:
            self._auto_pass(match)
            with match.lock:
                desc = match.session.describe()
                if desc.get("done"):
                    return
                seat = int(desc["active_seat"])
                binding = match.seats[seat]
                if binding.agent_id == HUMAN:
                    return
                adapter = self._agent(binding.agent_id)
                ctx = self._position(match, seat, adapter)
                revision = match.revision
                budget = adapter.budget(binding.budget_id)
            try:
                decision = adapter.choose_action(
                    ctx,
                    budget,
                    TrustedChooseOptions(seed=secrets.randbits(63), top_k=8, check_cancel=token.check)
                    if isinstance(ctx, TrustedPosition)
                    else ChooseOptions(top_k=8),
                )
            except AgentUnavailable:
                self._events.publish(match.match_id, "error", {"error": "AI 暂不可用"})
                return
            with match.lock:
                if token.cancelled or match.revision != revision:
                    return
                record = match.session.apply(decision.action)
                self._append_log(
                    match,
                    record,
                    desc,
                    adapter.name,
                    decision.analysis,
                    decision.elapsed_ms,
                )
            # 先替人类让过无意义的时点，再统一推送，避免客户端看到马上会被改掉的选票
            self._auto_pass(match)
            with match.lock:
                match.prompt_shown_at = time.perf_counter()
            self._publish_state(match)
            steps -= 1
            if auto and token.wait(match.auto_interval_ms / 1000.0):
                return

    def request_ai_step(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """请求 AI 走一步（或若干步）。

        Args:
            match_id: 对局号。
            payload: `{steps}`。

        Returns:
            作业描述。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_live(match, payload)
            return self._schedule_ai(
                match,
                steps=max(1, min(AI_STEP_CAP, int(payload.get("steps") or 1))),
                auto=False,
            )

    def set_auto(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """开关 AI vs AI 自动播放。

        Args:
            match_id: 对局号。
            payload: `{enabled, interval_ms}`。

        Returns:
            当前自动播放设置。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_live(match, payload)
            if match.mode != "ai_vs_ai":
                raise PermissionDenied("仅 AI 对局可自动播放")
            match.auto = bool(payload.get("enabled", True))
            if payload.get("interval_ms") is not None:
                match.auto_interval_ms = max(0, int(payload["interval_ms"]))
            interval = match.auto_interval_ms
            enabled = match.auto
            job_id = match.job_id
        if enabled:
            try:
                self._schedule_ai(match, steps=10**9, auto=True)
            except Conflict:
                pass
        elif job_id:
            # 暂停要立刻停：取消正在跑的自动播放作业
            self._jobs.cancel(job_id)
        return {"enabled": enabled, "interval_ms": interval}

    def cancel_ai(self, match_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """取消当前 AI 作业。

        Args:
            match_id: 对局号。
            payload: 保留参数（接口层统一传请求体）。

        Returns:
            `{cancelled}`。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_live(match, payload or {})
            only_coach = (payload or {}).get("kind") == "analyze"
            job_id = None if only_coach else match.job_id
            analysis_id = match.analysis_job_id
            if not only_coach:
                match.auto = False
        cancelled = self._jobs.cancel(job_id) if job_id else False
        if analysis_id:
            cancelled = self._jobs.cancel(analysis_id) or cancelled
        return {"cancelled": cancelled, "job_id": job_id or analysis_id}

    def _invalidate(self, match: Match, *, advance: bool = True) -> None:
        """撤销旧选票的执行权，迟到的结果即使步号相同也无法回写。"""
        if match.analysis_job_id:
            self._jobs.cancel(match.analysis_job_id)
        match.analysis_job_id = None
        match.analysis_id = ""
        match.last_analysis = None
        if advance:
            match.revision += 1

    @staticmethod
    def _record_analysis(match: Match, data: dict[str, Any], turn: int) -> None:
        """胜率点按已完成的动作数定位，当前点可被同模型深搜补充。"""
        step, seat = data["step"], data["viewer_seat"]
        previous = match.analysis_history.get(step, {})
        same = previous.get("model_id") == data["model_id"] and previous.get("viewer_seat") == seat
        if same and previous.get("public_winrate") is not None:
            data["public_winrate"] = previous["public_winrate"]
        if data["effective_budget"] in (COACH_BUDGET, "step_greedy") and data["top_candidates"]:
            data["search"]["quick_label"] = data["top_candidates"][0]["label_zh"]
        elif same and previous["search"].get("quick_label"):
            data["search"]["quick_label"] = previous["search"]["quick_label"]
        match.analysis_history[step] = data
        if len(match.analysis_history) > 240:
            del match.analysis_history[min(match.analysis_history)]
        if data.get("public_winrate") is None and data.get("search_winrate") is None:
            return
        point = match.winrate[-1] if match.winrate else {}
        if point.get("step") != step:
            point = {}
            match.winrate.append(point)
        q = data.get("search_winrate")
        if q is None and same:
            q = point.get("search_winrate_actor")
        score = q if q is not None else data["public_winrate"]
        point.update(
            step=step,
            turn=turn,
            seat=seat,
            model_id=data["model_id"],
            budget_id=data["effective_budget"]
            if data["search_winrate"] is not None or q is None
            else point["budget_id"],
            winrate_seat0=round(score if seat == 0 else 1 - score, 4),
            public_winrate_actor=data["public_winrate"],
            search_winrate_actor=q,
            action_text="待行动",
        )

    @staticmethod
    def _belief_history(match: Match, data: dict[str, Any]) -> None:
        series: dict[str, list[float]] = {}
        for old in list(match.analysis_history.values())[-40:]:
            if (
                old["step"] >= data["step"]
                or old["viewer_seat"] != data["viewer_seat"]
                or old["model_id"] != data["model_id"]
            ):
                continue
            for card in old["belief"]:
                series.setdefault(card["card_id"], []).append(card["prob"])
        data["belief"] = [
            dict(card, history=[*series.get(card["card_id"], []), card["prob"]]) for card in data["belief"]
        ]

    def request_analysis(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """锁内绑定请求、模型、预算和席位，队列中的旧作业不能跟到下一张选票。

        在 `mode == "replay"` 下放开只读分析：不修改对局历史与版本号，且仅允许分析
        当前已授权席位 `match.viewer` 的决策窗口（可选通过 `payload["step"]` 定位到
        任意历史步），严守零泄露。

        Args:
            match_id: 对局号。
            payload: 指定教练、预算、可选复盘步号和当前局面身份。

        Returns:
            可查询和取消的后台作业。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_revision(match, payload)
            target_session = match.session
            live_desc = match.session.describe()
            if payload.get("step") is not None and (match.mode == "replay" or bool(live_desc.get("done"))):
                step = int(payload["step"])
                if not 0 <= step <= match.session.step_count:
                    raise ValueError("复盘分析步号越界")
                shadow_session = self._new_session(
                    match.deck_slugs,
                    match.session.seed,
                    match.session.first_seat,
                    match.session.options,
                    match.session.deck_file_sha256,
                )
                shadow_session.force_visibility = match.force_visibility
                shadow_session.replay(list(match.session.history[:step]))
                target_session = shadow_session
            desc = target_session.describe() if target_session is not match.session else live_desc
            if desc.get("done"):
                raise Conflict("对局已结束")
            if (
                payload.get("step") is None
                and payload.get("request_id") is not None
                and int(payload["request_id"]) != desc.get("request_id")
            ):
                raise Conflict("选票已变化")
            seat = int(desc["active_seat"])
            if seat != match.viewer:
                raise PermissionDenied("只能在我方决策窗口分析")
            adapter = self._agent(str(payload.get("agent_id") or match.coach_agent or self._registry.default_id()))
            budget = adapter.budget(str(payload.get("budget") or self._default_budget(adapter.id)))
            if match.analysis_job_id:
                self._jobs.cancel(match.analysis_job_id)
            if adapter.id != match.coach_agent:
                match.last_analysis = None
            match.coach_agent = adapter.id
            match.analysis_id = secrets.token_urlsafe(12)
            if match.mode != "replay":
                match.integrity_flags["coach_count"] = int(match.integrity_flags.get("coach_count", 0)) + 1
            if target_session is match.session:
                ctx = self._position(match, seat, adapter)
            elif self._registry.is_trusted(adapter):
                ctx = TrustedPosition(
                    deck_indices=target_session.deck_indices,
                    seed=target_session.seed,
                    first_seat=target_session.first_seat,
                    options=target_session.options,
                    history=tuple(target_session.history),
                    step=target_session.step_count,
                    acting_seat=seat,
                    session=target_session,
                )
            else:
                ctx = Position.from_projection(
                    target_session.describe(viewer_seat=seat),
                    seat,
                    target_session.step_count,
                )
            identity = {
                "match_id": match_id,
                "revision": match.revision,
                "step": ctx.step,
                "request_id": desc.get("request_id"),
                "analysis_id": match.analysis_id,
            }
            top_k = max(1, min(256, int(payload.get("top_k") or 64)))
            raw_cot_enabled = payload.get("cot_enabled")
            cot_enabled = None if raw_cot_enabled is None else bool(raw_cot_enabled)
            raw_adapter_id = payload.get("cot_adapter_id")
            cot_adapter_id = str(raw_adapter_id).strip() if raw_adapter_id is not None else None
            cot_adapter_id = cot_adapter_id or None
            cot_path, cot_spec, cot_notice, cot_explicit = self._resolve_cot_request(cot_enabled, cot_adapter_id)
            job = self._jobs.submit(
                lambda token: self._run_analysis(
                    match,
                    token,
                    identity,
                    adapter,
                    budget,
                    top_k,
                    ctx,
                    int(desc.get("turn") or 0),
                    desc,
                    cot_adapter_path=cot_path,
                    cot_adapter_spec=cot_spec,
                    cot_notice_zh=cot_notice,
                    cot_explicit=cot_explicit,
                ),
                kind="analyze",
                match_id=match_id,
                on_done=lambda done: self._on_job_done(match, done),
            )
            match.analysis_job_id = job.id
        self._publish_state(match)
        return dict(job.to_json(), **identity)

    def _resolve_cot_card_label(self, raw_card_id: str) -> str:
        """将 feat4 卡牌 ID 解析为面向玩家的中文卡名（无中文时回退英文或去前缀 ID）。"""
        cid = str(raw_card_id or "").strip()
        if not cid:
            return ""
        stripped = cid.removeprefix("riftbound:")
        for candidate in (cid, stripped):
            entry = self._catalog.get(candidate)
            if entry is not None:
                label = entry.get("zh_name") or entry.get("en_name") or candidate
                if label:
                    return str(label)
        return stripped

    def _cot_entity_labels(self, adapter: Any, ctx: Any) -> dict[int, str] | None:
        """从已同步的 feat4 公开观测提取槽位编号到中文卡名的映射（严格零隐藏泄露）。"""
        if adapter is None or ctx is None or not hasattr(adapter, "mirror"):
            return None
        try:
            adapter_lock = getattr(adapter, "_lock", None) or nullcontext()
            with adapter_lock:
                mirror = adapter.mirror
                mirror.sync(ctx)
                pool = mirror.pool
                card_ids = list(getattr(pool, "card_ids", ()) or ())
                if not card_ids:
                    return None
                obs = pool.observe()
            headers = obs.get("token_header")
            if headers is None or len(headers) == 0:
                return None
            faces = [int(row[4]) for row in headers]
            events = obs.get("history_event")
            if events is not None and len(events) > 0:
                n_tok = len(faces)
                for ev in events:
                    tok_idx = int(ev[0])
                    if 0 <= tok_idx < n_tok:
                        faces[tok_idx] = int(ev[8])
            labels_map: dict[int, str] = {}
            n_cards = len(card_ids)
            for slot_idx, raw_def in enumerate(faces):
                if 0 <= raw_def < n_cards:
                    label = self._resolve_cot_card_label(card_ids[raw_def])
                    if label:
                        labels_map[slot_idx] = label
            return labels_map or None
        except Exception:
            return None

    def _run_analysis(
        self,
        match: Match,
        token: CancelToken,
        identity: dict[str, Any],
        adapter: Any,
        budget: Any,
        top_k: int,
        ctx: Position | TrustedPosition,
        turn: int,
        desc: dict[str, Any] | None = None,
        *,
        cot_adapter_path: Path | None = None,
        cot_adapter_spec: CotAdapterSpec | None = None,
        cot_notice_zh: str | None = None,
        cot_explicit: bool = False,
    ) -> None:
        estimate = None
        baseline = None

        def check() -> None:
            token.check()
            if match.revision != identity["revision"] or match.analysis_id != identity["analysis_id"]:
                raise JobCancelled("分析所属局面已失效")

        def hand(snapshot: Any) -> None:
            nonlocal estimate, baseline
            with match.lock:
                check()
                old = match.last_analysis
                if old and old["belief_meta"].get("state") == "ready":
                    baseline = (old["belief"], old["belief_meta"])
                    return
                estimate = snapshot
                baseline = (snapshot.rows, snapshot.meta)
                partial = Analysis(adapter.id, adapter.name, ctx.acting_seat, budget.id).to_json()
                # 保留旧快评直到新决策完成，不能把它伪装成本次搜索结果。
                partial = dict(old or partial, belief=snapshot.rows, belief_meta=snapshot.meta)
                if not old:
                    partial.update(identity)
                self._belief_history(match, partial)
                match.last_analysis = partial
                self._publish_analysis(match, partial)

        try:
            check()
            result = adapter.analyze(
                ctx,
                budget,
                TrustedChooseOptions(top_k=top_k, on_hand=hand, check_cancel=check)
                if isinstance(ctx, TrustedPosition)
                else ChooseOptions(top_k=top_k),
            )
            data = dict(result.to_json(), **identity)
            if result.viewer_seat != ctx.acting_seat or result.model_id != adapter.id:
                raise ValueError("分析返回的席位或模型不匹配")
            if baseline:
                data["belief"], data["belief_meta"] = baseline
            if cot_notice_zh:
                data["cot_coach_notice_zh"] = cot_notice_zh
            elif cot_adapter_path is not None:
                entity_labels = self._cot_entity_labels(adapter, ctx)
                attach_optional_cot_card(
                    data,
                    cot_adapter_path=cot_adapter_path,
                    adapter=adapter,
                    ctx=ctx,
                    desc=desc,
                    entity_labels=entity_labels,
                    adapter_id=cot_adapter_spec.id if cot_adapter_spec is not None else None,
                    adapter_name=cot_adapter_spec.name if cot_adapter_spec is not None else None,
                    record_notice_on_failure=cot_explicit,
                )
            with match.lock:
                check()
                played_action: dict[str, Any] | None = None
                if (match.mode == "replay" or bool(match.session.describe().get("done"))) and 0 <= ctx.step < len(
                    match.session.history
                ):
                    kind, payload_val = action_to_json(match.session.history[ctx.step])
                    played_action = {"kind": kind, "payload": payload_val}
                data["coach_advisor"] = advise_position(data, played_action=played_action, desc=desc)
                self._belief_history(match, data)
                self._record_analysis(match, data, turn)
                match.last_analysis = data
                self._publish_analysis(match, data)
                self._publish_state(match)
            if estimate is not None and estimate.meta["state"] == "pending":
                check()
                rows, meta = estimate.refine()
                with match.lock:
                    check()
                    full = dict(data, belief=rows, belief_meta=meta)
                    self._belief_history(match, full)
                    match.last_analysis = match.analysis_history[ctx.step] = full
                    self._publish_analysis(match, full)
        except JobCancelled:
            raise
        except Exception:
            with match.lock:
                check()
                self._events.publish(match.match_id, "error", {"error": "分析暂不可用"})
            raise

    def preview(
        self,
        match_id: str,
        step: int,
        view_mode: str | None,
        seat: int | None,
        revision: str | None = None,
    ) -> dict[str, Any]:
        """在未注册的临时会话中投影历史前缀，不发事件或启动 AI。

        Args:
            match_id: 对局号。
            step: 已执行的动作数。
            view_mode: 原观看模式。
            seat: 观看席位。
            revision: 发起预览时的局面版本。

        Returns:
            仅供浏览的历史视图。
        """
        match = self._get(match_id)
        with match.lock:
            if type(revision) is str and revision.isascii() and revision.isdigit():
                revision = int(revision)
            self._check_revision(match, {"revision": revision})
            if self._handoff_seat(match) is not None:
                raise PermissionDenied("换手期间无法预览")
            session = match.session
            if not 0 <= step <= session.step_count:
                raise ValueError("预览步号越界")
            viewer, mode = self._resolve_view(match, session.describe(), view_mode, seat)
            if match.mode != "replay":
                match.integrity_flags["preview_count"] = int(match.integrity_flags.get("preview_count", 0)) + 1
            prefix = list(session.history[:step])
            shadow = replace(
                match,
                session=self._new_session(
                    match.deck_slugs,
                    session.seed,
                    session.first_seat,
                    session.options,
                    session.deck_file_sha256,
                ),
                last_analysis=match.analysis_history.get(step),
                job_id=None,
                analysis_job_id=None,
                log=[row for row in match.log if row["step"] <= step],
                winrate=[row for row in match.winrate if row["step"] < step],
                mode="replay",
                lock=RLock(),
            )
        shadow.session.replay(prefix)
        with match.lock:
            self._check_revision(match, {"revision": shadow.revision})
            self._resolve_view(match, {}, mode, viewer)
            result = self._build(shadow, shadow.session.describe(), viewer, mode)
            result.update(
                mode=match.mode,
                ballot=None,
                can=dict.fromkeys(result["can"], False),
                thinking=None,
            )
            result["can"]["fork"] = match.mode == "replay"
            if result["xray"] and result["xray"]["step"] != step:
                result["xray"] = None
            if result["xray"]:
                result["xray"] = dict(result["xray"], analysis_id="")
            return result

    def undo(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """拒绝回滚权威状态，防止反复试探未公开信息

        Args:
            match_id: 对局号。
            payload: 请求版本。

        Raises:
            PermissionDenied: 原局不可回滚。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_revision(match, payload)
            raise PermissionDenied("原局不能回滚，请从完整复盘分叉")

    def fork(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """从历史节点分叉出新对局。

        Args:
            match_id: 源对局号。
            payload: `{from_step, mode, opponent, seat0_agent, …}`。

        Returns:
            新对局的视图模型。
        """
        source = self._get(match_id)
        with source.lock:
            self._check_revision(source, payload)
            if source.mode != "replay":
                raise PermissionDenied("仅能从只读复盘分叉")
            if payload.get("god"):
                raise PermissionDenied("分叉只允许席位视角")
            from_step = int(payload.get("from_step", source.session.step_count))
            if not 0 <= from_step <= source.session.step_count:
                raise ValueError("分叉步号越界")
            history = list(source.session.history[:from_step])
            file_hashes = source.session.deck_file_sha256
            seed = source.session.seed
            first_seat = source.session.first_seat
            options = source.session.options
            deck_slugs = source.deck_slugs
            deck_names = source.deck_names
            log = [dict(row) for row in source.log if row["step"] <= from_step]
            points = [dict(row) for row in source.winrate if row["step"] < from_step]
            analyses = {i: a for i, a in source.analysis_history.items() if i < from_step}
        mode = str(payload.get("mode") or "hotseat")
        if mode not in ("pve", "hotseat", "ai_vs_ai"):
            raise ValueError("请选择可进行对战的模式")
        self._refresh_recommendations()
        seats, human_seat = self._parse_seats(payload, mode, deck_slugs)
        self._validate_seats(seats)
        session = self._new_session(deck_slugs, seed, first_seat, options, file_hashes)
        session.replay(history)
        match = Match(
            match_id=secrets.token_urlsafe(12),
            mode=mode,
            session=session,
            seats=seats,
            human_seat=human_seat,
            viewer=self._initial_viewer(session, mode, human_seat, payload),
            deck_slugs=deck_slugs,
            deck_names=deck_names,
            xray_enabled=bool(payload.get("xray", source.xray_enabled)),
            coach_agent=source.coach_agent,
            log=log,
            winrate=points,
            analysis_history=analyses,
            auto_ai=bool(payload.get("auto_ai", True)),
            auto_pass=bool(payload.get("auto_pass", mode in ("pve", "hotseat"))),
            source_replay=f"fork of {match_id} @ step {from_step}",
        )
        self._matches[match.match_id] = match
        # 保留请求的原生前缀，不在返回分叉状态前自动推进。
        return self.view(match)

    def takeover(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """禁止通过接管修改已绑定席位

        Args:
            match_id: 原对局号。
            payload: 请求版本。

        Raises:
            PermissionDenied: 不得改变原局身份。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_revision(match, payload)
            raise PermissionDenied("不能接管原局，请从复盘分叉")

    def set_xray(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """开关教练面板（是否下发分析）。

        Args:
            match_id: 对局号。
            payload: `{enabled}`。

        Returns:
            `{enabled}`。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_live(match, payload)
            agent_id = str(payload.get("agent_id") or match.coach_agent or self._registry.default_id())
            self._agent(agent_id)
            match.xray_enabled = bool(payload.get("enabled", True))
            if match.xray_enabled:
                match.integrity_flags["xray_ever_enabled"] = True
            if not match.xray_enabled or match.coach_agent != agent_id:
                self._invalidate(match, advance=False)
            match.coach_agent = agent_id
            enabled = match.xray_enabled
        if enabled:
            self._maybe_schedule_coach(match)
        self._publish_state(match)
        return {"enabled": enabled}

    def export(self, match_id: str, *, seat: int | None = None) -> dict[str, Any]:
        """导出单席位可见的局面回顾，不包含重放材料

        Args:
            match_id: 对局号。
            seat: 请求席位，缺省使用当前已授权席位。

        Returns:
            当前席位可见的状态、日志和版本。
        """
        match = self._get(match_id)
        with match.lock:
            current = self.view(match, VIEW_SEAT, seat)
            current.update(scope="seat", ballot=None, thinking=None, xray=None)
            return current

    def _build_full_replay_payload(self, match: Match) -> dict[str, Any]:
        """构建完整复盘导出字典（调用方须持 `match.lock` 且已确认终局）。"""
        desc = match.session.describe()
        think_rows = [
            {"step": int(row["step"]), "seat": int(row["seat"]), "think_ms": int(row["think_ms"])}
            for row in match.log
            if row.get("think_ms") is not None
        ]
        return {
            "scope": "full_replay",
            "game_id": "riftbound",
            "pack_sha256": self._pack_sha256,
            "bridge_git_sha": self._cfg.release_sha,
            "match_id": match.match_id,
            "revision": match.revision,
            "mode": match.mode,
            "created_at": match.created_at,
            "done": bool(desc.get("done")),
            "winner_seat": desc.get("winner_seat"),
            "decks": list(match.deck_slugs),
            "deck_file_sha256": list(match.session.deck_file_sha256 or ()),
            "seats": [{"agent": s.agent_id, "budget": s.budget_id} for s in match.seats],
            "blind_mode": bool(match.blind_mode),
            "force_visibility": match.force_visibility,
            "integrity_flags": dict(match.integrity_flags),
            "think_ms_by_step": think_rows,
            # JavaScript 的 Number 无法无损往返 64 位种子。
            "session": {**match.session.export(), "seed": str(match.session.seed)},
        }

    def _maybe_auto_save(self, match: Match) -> None:
        """若启用了终局自动落盘且尚未写入，则原子写出完整复盘 JSON。"""
        if match.auto_save_dir is None or match.auto_saved_path is not None:
            return
        try:
            match.auto_save_dir.mkdir(parents=True, exist_ok=True)
            target = match.auto_save_dir / f"riftbound-{match.match_id}.json"
            tmp = target.with_suffix(".json.tmp")
            payload = self._build_full_replay_payload(match)
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(target)
            match.auto_saved_path = str(target)
        except OSError as exc:
            _LOG.warning("终局自动落盘失败（match_id=%s）：%s", match.match_id, exc)

    def export_mistakes(
        self,
        match_id: str,
        *,
        include_abstained: bool = False,
        output_path: Path | str | None = None,
        series_id: str | None = None,
    ) -> dict[str, Any]:
        """将当前对局/复盘中已分析且未弃权的显著错题（`>=8 pp`）导出为 Wave 2A JSONL。

        严格仅消费当前授权席位 `match.viewer` 的历史分析记录，不泄露对手隐藏信息，
        不修改对局状态或版本号。

        Args:
            match_id: 对局号。
            include_abstained: 是否一并包含已触发不确定度弃权的审计帧，默认 False。
            output_path: 可选本地落盘路径（提供时原子写出 JSONL 文件）。
            series_id: 可选系列赛标识（供 Wave 2A 85/15 零泄漏切分使用）。

        Returns:
            包含 `match_id`、`count`、`abstained_skipped`、`records`、`jsonl` 与 `saved_path` 的字典。
        """
        match = self._get(match_id)
        with match.lock:
            records: list[dict[str, Any]] = []
            abstained_skipped = 0
            history = list(match.session.history)
            decisions = list(match.session.decisions)
            for step, analysis_data in sorted(match.analysis_history.items()):
                if analysis_data.get("viewer_seat") != match.viewer:
                    continue
                if not (0 <= step < len(history)):
                    continue
                kind, payload_val = action_to_json(history[step])
                played_action = {"kind": kind, "payload": payload_val}
                dec = decisions[step] if step < len(decisions) else None
                turn = int(dec.turn) if dec is not None else 0
                desc_hint = (
                    {
                        "turn": turn,
                        "phase": dec.phase,
                        "window": dec.window,
                        "viewer_seat": match.viewer,
                    }
                    if dec is not None
                    else None
                )
                advisor = advise_position(analysis_data, played_action=played_action, desc=desc_hint)
                if advisor["abstained"]:
                    abstained_skipped += 1
                prefix = [{"kind": k, "payload": p} for k, p in (action_to_json(act) for act in history[:step])]
                rec = build_mistake_record(
                    match_id=match.match_id,
                    pack_sha256=self._pack_sha256,
                    decks=match.deck_slugs,
                    seed=match.session.seed,
                    first_seat=match.session.first_seat,
                    step=step,
                    turn=turn,
                    actor=match.viewer,
                    analysis_data=analysis_data,
                    advisor=advisor,
                    played_action=played_action,
                    action_prefix=prefix,
                    desc=desc_hint,
                    series_id=series_id,
                    include_abstained=include_abstained,
                )
                if rec is not None:
                    records.append(rec)
            target = Path(output_path).resolve() if output_path is not None else None
            jsonl_text = export_mistakes_jsonl(records, output_path=target)
            return {
                "match_id": match.match_id,
                "count": len(records),
                "abstained_skipped": abstained_skipped,
                "records": records,
                "jsonl": jsonl_text,
                "saved_path": str(target) if target is not None else None,
            }

    def export_replay(self, match_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """在终局和单次明确授权后导出可复现实验记录

        Args:
            match_id: 对局号。
            payload: 当前局面版本和显式的完整复盘授权。

        Returns:
            仅供局后复盘使用的完整开局条件和规范动作。

        Raises:
            PermissionDenied: 对局未结束或未授权。
        """
        match = self._get(match_id)
        with match.lock:
            self._check_revision(match, payload)
            if payload.get("authorize_full_replay") is not True or not match.session.describe().get("done"):
                raise PermissionDenied("只有终局经明确授权后才能导出完整复盘")
            return self._build_full_replay_payload(match)

    def shutdown(self) -> None:
        """关闭服务：取消全部作业。"""
        for match in self._matches.values():
            if match.job_id:
                self._jobs.cancel(match.job_id)
        self._jobs.shutdown()
