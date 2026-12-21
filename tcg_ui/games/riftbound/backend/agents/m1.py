"""M1 选招与教练分析，通过 feat4 镜像重放权威会话并校验行动席位"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from tcg_ai.common.search.feat4 import TransitionSearchUnavailable
from tcg_ai.games.riftbound.adapters.m1 import M1Runtime
from tcg_ui.games.riftbound.backend.agents.base import (
    CAP_BELIEF,
    CAP_DECODE_MODES,
    CAP_MCTS,
    CAP_POLICY,
    CAP_WINRATE,
    AgentUnavailable,
    Analysis,
    Budget,
    Decision,
    budget_of,
)
from tcg_ui.games.riftbound.backend.agents.m1_search import SEARCH_LEVELS, search_main_action
from tcg_ui.games.riftbound.backend.agents.search_cache import (
    _matches_root,
    _new_cache,
    _prepare_buffers,
    _start_search,
)
from tcg_ui.games.riftbound.backend.agents.search_evidence import _as_json, _attribute, _root_candidates, _sig
from tcg_ui.games.riftbound.backend.config import M1_MODEL_ID
from tcg_ui.games.riftbound.backend.engine.actions import Action, normalize_action

from .trusted import TrustedChooseOptions, TrustedPosition


def _check(opts: TrustedChooseOptions):
    if opts.check_cancel is not None:
        opts.check_cancel()


#: M1 逐步贪心解码预算 id，带重排头的模型使用叶联合概率。
BUDGET_STEP_GREEDY = "step_greedy"
#: M1 联合概率最大解码预算 id。
BUDGET_JOINT_GREEDY = "joint_greedy"
#: M1 Beam-8 束搜索解码预算 id。
BUDGET_BEAM_8 = "beam_8"
#: M1 快速多世界 MCTS 预算 id（8×32 PUCT + L1）。
BUDGET_MCTS_FAST = "mcts_fast"
#: M1 竞技深搜 MCTS 预算 id（16×64 A+L1 PUCT）。
BUDGET_MCTS_TOURNAMENT = "mcts_tournament"
#: M1 组合技深搜预算 id（16×64 G0-Full + L1）。
BUDGET_MCTS_G0_FULL = "mcts_g0_full"
#: M1 极限深度 MCTS 预算 id（16×128 G0-Full + L1）。
BUDGET_MCTS_ULTRA = "mcts_ultra"

#: MCTS 搜索预算到 `(世界数, 每世界模拟数, 是否启用 G0-Full, 硬截止毫秒)` 的映射。
_MCTS_PROFILES: dict[str, tuple[int, int, bool, int]] = {
    **{
        key: (worlds, sims, False, 1500 if key == "m1_standard" else 2500)
        for key, (worlds, sims) in SEARCH_LEVELS.items()
    },
    BUDGET_MCTS_FAST: (8, 32, False, 1500),
    BUDGET_MCTS_TOURNAMENT: (16, 64, False, 2000),
    BUDGET_MCTS_G0_FULL: (16, 64, True, 2500),
    BUDGET_MCTS_ULTRA: (16, 128, True, 4500),
}


@dataclass
class _PolicyRoot:
    """本次决策的策略选招与首次枚举，生命周期限于当前镜像锁

    Attributes:
        action: 策略首选的合法动作。
        analysis: 未经过模拟的策略结果。
        batch: 完整枚举时的公开输入，否则为空。
        log_pi: 与原生路径一一对应的联合对数概率。
        value: 未舍入的当前行动席价值，范围为 [-1, 1]。
    """

    action: Action
    analysis: Analysis
    batch: dict | None
    log_pi: np.ndarray | None
    value: float

    def reply(self, wave: dict) -> list[tuple] | None:
        """仅对完全相同的枚举根回填原始策略评分

        Args:
            wave: 原生搜索的第一批叶节点。

        Returns:
            对应本次请求叶号的响应，无法复用时返回 None。
        """
        if self.batch is None or self.log_pi is None or not _matches_root(self.batch, wave):
            return None
        slot, leaf_id = wave["rows"][0][:2]
        return [(slot, leaf_id, self.value, self.log_pi.tolist(), [])]


def _pick_step_greedy(
    path_syms: np.ndarray,
    path_offs: np.ndarray,
    log_p_t: np.ndarray,
    start: int,
    end: int,
) -> int:
    """沿决策树逐符号贪心选取条件概率最高分支，避免多步动作的长度分流偏置。

    Args:
        path_syms: CSR 展平后的符号数组 `(total_tokens, 4)`。
        path_offs: 每条路径的起止偏移数组。
        log_p_t: 每条路径在每一步的条件对数概率 `(num_paths, max_len)`。
        start: 当前帧在路径表中的起始下标。
        end: 当前帧在路径表中的结束下标（不含）。

    Returns:
        选中路径相对于 `start` 的局部下标。
    """
    alive = list(range(start, end))
    step = 0
    while len(alive) > 1:
        best_score = -math.inf
        best_sym: tuple[int, int, int, int] | None = None
        for p_idx in alive:
            s0 = int(path_offs[p_idx])
            s1 = int(path_offs[p_idx + 1])
            if s0 + step >= s1:
                continue
            score = float(log_p_t[p_idx, step])
            sym = (
                int(path_syms[s0 + step, 0]),
                int(path_syms[s0 + step, 1]),
                int(path_syms[s0 + step, 2]),
                int(path_syms[s0 + step, 3]),
            )
            if score > best_score:
                best_score = score
                best_sym = sym
        if best_sym is None:
            break
        alive = [
            p_idx
            for p_idx in alive
            if int(path_offs[p_idx]) + step < int(path_offs[p_idx + 1])
            and (
                int(path_syms[int(path_offs[p_idx]) + step, 0]),
                int(path_syms[int(path_offs[p_idx]) + step, 1]),
                int(path_syms[int(path_offs[p_idx]) + step, 2]),
                int(path_syms[int(path_offs[p_idx]) + step, 3]),
            )
            == best_sym
        ]
        step += 1
    return alive[0] - start


def _softmax_probs(log_scores: np.ndarray) -> np.ndarray:
    """把一维对数分数稳健归一化为概率分布。

    Args:
        log_scores: 一维对数概率数组。

    Returns:
        和为 1 的浮点概率数组。
    """
    arr = np.asarray(log_scores, dtype=np.float64)
    if arr.size == 0:
        return arr
    shifted = arr - float(np.max(arr))
    weights = np.exp(shifted)
    total = float(np.sum(weights))
    if total <= 0.0 or not math.isfinite(total):
        return np.full(arr.shape, 1.0 / arr.size, dtype=np.float64)
    return weights / total


class Feat4EnvMirror:
    """与权威会话逐帧同步的 M1 引擎镜像。"""

    def __init__(
        self,
        bridge: Any,
        pack_path: Any,
        decks_dir: Any,
        *,
        tournament_fingerprints: tuple[tuple[str, str], ...] = (),
        enable_transition: bool = False,
    ) -> None:
        """构造镜像。

        Args:
            bridge: 统一内核模块。
            pack_path: 规则卡包路径。
            decks_dir: 卡组目录。
            tournament_fingerprints: 启动时核验的公开赛事牌组 ID 和文件摘要。
            enable_transition: 是否开启 trans28.v1 公开过渡摘要旁路。
        """
        self._bridge = bridge
        self._pack_path = str(pack_path)
        self._decks_dir = str(decks_dir)
        self._public_decks = dict(tournament_fingerprints)
        self._known_to_viewer = False
        self._enable_transition = bool(enable_transition)
        self._pool = self._new_pool()
        self._key: tuple[Any, ...] | None = None
        self._applied: list[Action] = []

    def _new_pool(self) -> Any:
        """按当前卡组目录构造单槽 `Feat4EnvPool`。"""
        kwargs: dict[str, Any] = {"known_to_viewer": self._known_to_viewer, "enable_privileged": False}
        if self._enable_transition:
            kwargs["enable_transition"] = True
        return self._bridge.Feat4EnvPool(
            self._pack_path,
            self._decks_dir,
            1,
            **kwargs,
        )

    def ensure_transition(self, required: bool) -> None:
        """按模型配置按需启用镜像的公开过渡摘要旁路。

        Args:
            required: 当前模型是否需要 `trans28.v1` 公开过渡摘要。

        Raises:
            AgentUnavailable: 当前加载的动态库不支持 `enable_transition`。
        """
        if not required or self._enable_transition:
            return
        self._enable_transition = True
        try:
            self._pool = self._new_pool()
        except TypeError as exc:
            self._enable_transition = False
            raise AgentUnavailable(f"当前内核动态库不支持 trans28.v1 公开过渡摘要：{exc}") from exc
        self._key = None
        self._applied.clear()

    @property
    def pool(self) -> Any:
        """底层 M1 引擎实例。"""
        return self._pool

    @property
    def steps(self) -> int:
        """已同步的步数。"""
        return len(self._applied)

    def encode(self, action: Action) -> Any:
        """把规范动作编码成 M1 原生符号路径。

        Args:
            action: 规范动作。

        Returns:
            `WirePath`。
        """
        kind, payload = action
        if kind in ("option", "amount"):
            values = [int(payload)]
        elif kind in ("set", "ordered"):
            values = [int(x) for x in payload]
        else:
            values = []
            for idx, amount in payload:
                values.extend([int(idx), int(amount)])
        return self._pool.encode(0, kind, values)

    def decode(self, path: Any) -> Action:
        """把 M1 原生符号路径解码回规范动作。

        Args:
            path: 完整合法动作的 `WirePath`。

        Returns:
            规范动作元组 `(kind, payload)`。
        """
        kind, values = self._pool.decode(0, path)
        if kind in ("option", "amount"):
            return normalize_action(kind, int(values[0]))
        if kind in ("set", "ordered"):
            return normalize_action(kind, [int(x) for x in values])
        pairs = [(int(values[i]), int(values[i + 1])) for i in range(0, len(values), 2)]
        return normalize_action("allocate", pairs)

    @property
    def public_decklists(self) -> bool:
        """当前对局双方是否均使用核验过的公开赛事牌表"""
        return self._known_to_viewer

    def _published(self, slug: str) -> bool:
        digest = self._public_decks.get(slug)
        if not digest:
            return False
        path = Path(self._decks_dir) / f"{slug}.json"
        return path.is_file() and not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == digest

    def _check_deck_files(self, selected: tuple[str, ...], expected: tuple[str, str]) -> None:
        """核对开局文件，拒绝同 ID 覆盖及目录读取时发生的变更。"""
        directory = Path(self._decks_dir)
        try:
            for slug, digest in zip(selected, expected, strict=True):
                name = f"{slug}.json"
                candidate = directory / name
                if Path(name).name == name and candidate.is_file():
                    files = (candidate,)
                else:
                    # 外部导入的自组牌表允许文件名与内部标识不同，仍须匹配原始字节。
                    files = directory.glob("*.json")
                if not any(
                    not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == digest for path in files
                ):
                    raise AgentUnavailable("开局牌表已变化，无法同步推理镜像")
        except OSError as exc:
            raise AgentUnavailable("无法读取开局牌表，无法同步推理镜像") from exc

    def sync(self, ctx: TrustedPosition) -> None:
        """把镜像推进到与局面引用一致（自动处理新局、悔棋、分叉与热增卡组）。

        Args:
            ctx: 局面引用。

        Raises:
            AgentUnavailable: 权威会话开启了符文折叠，无法无损映射原生动作下标。
            ValueError: 历史动作无法编码或镜像推进失败。
        """
        if ctx.options.fold_equivalent_runes:
            raise AgentUnavailable("当前对局开启了符文折叠，M1 镜像无法跨引擎同步；请在开局选择 M1 模型或关闭符文折叠")
        if ctx.session is None:
            raise AgentUnavailable("M1 镜像需要本机权威会话")
        # 自定义牌组热增会改变槽号，只按权威会话的牌组 ID 匹配新镜像。
        source = ctx.session.pool.deck_ids()
        selected = tuple(source[index] for index in ctx.deck_indices)
        expected = ctx.session.deck_file_sha256
        if expected is not None:
            self._check_deck_files(selected, expected)
        # 发行公开性与本局的一致性分别核验。直接使用原生会话时也要核对发行原件。
        public = all(self._published(slug) for slug in selected)
        key = (
            selected,
            expected,
            public,
            ctx.seed,
            ctx.first_seat,
            ctx.options.expose_mulligan,
            ctx.options.fold_forced_single,
        )
        if self._key != key:
            self._key = None
            self._applied.clear()
            self._known_to_viewer = public
            self._pool = self._new_pool()
            if expected is not None:
                self._check_deck_files(selected, expected)
        applied_len = len(self._applied)
        prefix_matches = applied_len <= ctx.step and tuple(self._applied) == ctx.history[:applied_len]
        if key != self._key or not prefix_matches:
            ids = list(self._pool.deck_ids)
            if any(ids.count(slug) != 1 for slug in selected):
                raise AgentUnavailable("当前牌组目录与开局不符，无法建立推理镜像")
            self._pool.reset(
                [(ids.index(selected[0]), ids.index(selected[1]), ctx.seed)],
                first_seat=ctx.first_seat,
            )
            if not ctx.options.expose_mulligan:
                for _ in range(2):
                    self._pool.step(self._pool.tactical_actions(0.0, 0.0, False))
            if ctx.options.fold_forced_single:
                self._pool.fold_forced_slots([0], max_forced=64)
            self._key = key
            self._applied.clear()

        while len(self._applied) < ctx.step:
            action = ctx.history[len(self._applied)]
            path = self.encode(action)
            self._pool.step([(0, path)])
            if ctx.options.fold_forced_single:
                self._pool.fold_forced_slots([0], max_forced=64)
            self._applied.append(action)

    def active_actor(self) -> int | None:
        """返回镜像当前的行动席位。

        Returns:
            行动席位；对局结束或无活动槽位时为 None。
        """
        info = self._pool.active_actors()
        actors = list(info["actors"])
        return int(actors[0]) if actors else None

    def winner(self) -> int | None:
        """返回镜像的胜者。

        Returns:
            胜者席位；未结束为 None。
        """
        info = self._pool.active_actors()
        winners = list(info["winners"])
        if not winners or int(winners[0]) < 0:
            return None
        return int(winners[0])


class M1Adapter:
    """M1 feat4 神经模型适配器（支持纯网解码、多世界 PUCT MCTS 与 G0-Full 组合技深搜）。"""

    family = "feat4"
    capabilities = frozenset({CAP_POLICY, CAP_WINRATE, CAP_BELIEF, CAP_DECODE_MODES, CAP_MCTS})

    def __init__(
        self,
        adapter_id: str,
        name: str,
        weights_path: Path | None,
        mirror_factory: Any,
        runtime: M1Runtime | None = None,
        note: str = "",
    ) -> None:
        """构造适配器。

        Args:
            adapter_id: 适配器 id。
            name: 展示名。
            weights_path: 推理权重路径；未登记时为 None。
            mirror_factory: `() -> Feat4EnvMirror`，按需创建镜像。
            runtime: M1 共享运行时；缺省时适配器不可执行推理。
            note: 备注（战绩等）。
        """
        self.id = adapter_id
        self.name = name
        self.note = note
        self._weights = weights_path
        self._mirror_factory = mirror_factory
        self._runtime = runtime
        self._mirror: Feat4EnvMirror | None = None
        self._wave_buffers: Any = None
        self._warm_shapes: set[tuple[int, int]] = set()
        self._lock = Lock()
        base_caps = frozenset({CAP_POLICY, CAP_WINRATE, CAP_BELIEF})
        decode_caps = frozenset({CAP_POLICY, CAP_WINRATE, CAP_BELIEF, CAP_DECODE_MODES})
        mcts_caps = frozenset({CAP_POLICY, CAP_WINRATE, CAP_BELIEF, CAP_MCTS})
        is_m1 = self.id == M1_MODEL_ID
        direct = "直选" if is_m1 else "逐步贪心解码（最快 · ~15ms）"
        self.budgets = (
            Budget(BUDGET_STEP_GREEDY, direct, base_caps, 15),
            Budget(BUDGET_JOINT_GREEDY, "联合概率最大（~20ms）", decode_caps, 20),
            Budget(BUDGET_BEAM_8, "Beam-8 束搜索解码（~35ms）", decode_caps, 35),
            Budget(BUDGET_MCTS_FAST, "快速多世界 MCTS（8×32 · 预算 1.5 秒）", mcts_caps, 800),
            Budget(BUDGET_MCTS_TOURNAMENT, "竞技深搜 MCTS（16×64 · 预算 2 秒）", mcts_caps, 1400),
            Budget(BUDGET_MCTS_G0_FULL, "组合技深搜 G0-Full（16×64 · 预算 2.5 秒）", mcts_caps, 1500),
            Budget(BUDGET_MCTS_ULTRA, "极限深度 MCTS（16×128 · 预算 4.5 秒）", mcts_caps, 3000),
        )
        # 兼容旧对局中显式保存的解码和搜索 ID，不把它们放进工作台选项。
        self._legacy_budgets = {}
        if is_m1:
            self._legacy_budgets = {budget.id: budget for budget in self.budgets[1:]}
            self._legacy_budgets["adaptive"] = self.budgets[0]
            self.budgets = (
                self.budgets[0],
                Budget("m1_standard", "标准搜索", mcts_caps),
                Budget("m1_deep", "深度搜索", mcts_caps),
            )

    @property
    def mirror(self) -> Feat4EnvMirror:
        """按需创建镜像。"""
        if self._mirror is None:
            self._mirror = self._mirror_factory()
        return self._mirror

    @property
    def ready(self) -> bool:
        """权重存在且运行时就绪才可用。"""
        return self._weights is not None and self._weights.is_file() and self._runtime is not None

    @property
    def unavailable_reason(self) -> str:
        """未就绪原因。"""
        if self._weights is None:
            return "M1 策略权重未登记"
        if not self._weights.is_file():
            return "M1 权重文件不存在"
        if self._runtime is None:
            return "M1 推理运行时未初始化"
        return ""

    def budget(self, budget_id: str) -> Budget:
        """按 id 取预算。

        Args:
            budget_id: 预算 id。

        Returns:
            预算对象。
        """
        return self._legacy_budgets.get(budget_id) or budget_of(self, budget_id)

    def _load(self) -> Any:
        """加载并缓存 M1 推理模型。

        Returns:
            冻结的 `V4Model`。

        Raises:
            AgentUnavailable: 权重未就绪或加载失败。
        """
        if not self.ready:
            raise AgentUnavailable(self.unavailable_reason)
        assert self._runtime is not None and self._weights is not None
        try:
            return self._runtime.model(self._weights)
        except Exception as exc:
            raise AgentUnavailable(f"模型 {self.id} 加载失败：{exc}") from exc

    def sync(self, ctx: TrustedPosition) -> Feat4EnvMirror:
        """把镜像同步到当前局面。

        Args:
            ctx: 局面引用。

        Returns:
            已同步的镜像。
        """
        with self._lock:
            self.mirror.sync(ctx)
            return self.mirror

    def _mcts_options(self, sims: int, g0_full: bool, deadline_ms: int) -> dict[str, Any]:
        """构造 G0 / A+L1 兼容的 Rust `Feat4MctsBatchSearch` 选项字典。"""
        opts: dict[str, Any] = {
            "sims_per_world": sims,
            "max_depth": 64,
            "quiescence_depth": 0,
            "deadline_ms": deadline_ms,
            "parallel_worlds": True,
            "exploration": "first_visit" if g0_full else "puct",
            # 权威选票和 M1 镜像都按未折叠的原始下标解释。
            "unified_fold": False,
            "risk_lambda": 0.05,
            "skip_forced": g0_full,
            "local_parameters": g0_full,
            "pass_extension": False,
            "fast_pass": 8 if g0_full else 0,
            "stage_quota": (sims // 2) if g0_full else 0,
            "review_top_k": 3 if g0_full else 0,
            "review_rounds": 2 if g0_full else 0,
            "split_visits": g0_full,
            "adapt_steps": 24 if g0_full else 0,
            "guard_ms": 65 if deadline_ms >= 1500 else 0,
        }
        return opts

    def _infer_mcts(self, ctx, budget, opts, model, mirror, desc, started, *, policy=None):
        """在镜像锁内搜索，G0 的树诊断仅对外提供按公开根动作聚合的证据。"""
        import torch

        from tcg_ai.common.features.batch import adapt_batch
        from tcg_ai.common.search.feat4 import EmptySearchWave, run_search

        runtime = self._runtime
        device = runtime.device
        use_bf16 = device.type == "cuda"
        bridge = runtime._bridge
        pool = mirror.pool
        worlds, sims, full, deadline = _MCTS_PROFILES[budget.id]
        options = self._mcts_options(sims, full, deadline)
        if budget.id in SEARCH_LEVELS:
            # 仅在推演树中跳过唯一合法动作，权威对局仍使用原始下标和逐步历史。
            options["skip_forced"] = True
        use_transition = bool(getattr(model.config, "transition_dim", 0))
        with (
            torch.inference_mode(),
            torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16),
        ):
            if policy is None or not use_transition:
                root = adapt_batch(pool.observe(), device=device, config=model.config)
            if policy is None:
                v_pub = float(torch.sigmoid(model.encode(root).v_pub_logit[0].float()).item())
            else:
                v_pub = policy.analysis.public_winrate
            root_ms = (time.perf_counter() - started) * 1000
            _check(opts)
            # 带过渡特征的波不能使用旧 L1 键或 CUDA 图，直接省去预热。
            buffers = cache = graphs = None
            warm_ms = 0.0
            if not use_transition:
                buffers, warm_ms = _prepare_buffers(self, model, root, worlds, device)
                cache = _new_cache(runtime, model, self._weights, buffers, use_bf16)
                graphs = buffers.graphs
            before = graphs.counters["replay"] if graphs is not None else 0
            _check(opts)
            search, reason = _start_search(
                bridge.Feat4MctsBatchSearch,
                pool,
                worlds,
                int(opts.seed) & ((1 << 64) - 1),
                options,
                started,
                enable_transition=use_transition,
            )
            legacy = bool(reason)
            if legacy:
                cache = None
            try:
                (row,), root_reused, root_transition = run_search(
                    model,
                    search,
                    stable_beam=not legacy,
                    buffers=buffers,
                    cache=cache,
                    root_reply=policy.reply if policy is not None else None,
                    check_cancel=opts.check_cancel,
                )
            except EmptySearchWave as exc:
                raise AgentUnavailable(str(exc)) from exc
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            elapsed_vote = (time.perf_counter() - started) * 1000
        _check(opts)
        completed = int(row["completed_sims"])
        vote_ms = row.get("vote_us", 0) / 1000
        progress = dict(
            target_sims=worlds * sims,
            completed_sims=completed,
            target_worlds=worlds,
            guard_ms=0 if legacy else options["guard_ms"],
            deadline_ms=deadline,
            guarded=bool(row.get("guarded")),
            timed_out=bool(row.get("timed_out")),
            root_ms=round(root_ms, 3),
            vote_ms=round(vote_ms, 3),
            search_ms=round(max(0.0, elapsed_vote - root_ms - vote_ms), 3),
            root_reused=root_reused,
            skip_forced=options["skip_forced"] and not legacy,
        )
        if policy is not None and not completed:
            # 冷启动、保护时间或截止时仍有完整的 M1 策略，无需采用引擎的任意合法占位。
            policy.analysis.search.update(progress, fallback_reason="未完成模拟，保留 M1 策略选择")
            return policy.action, policy.analysis
        if row.get("best_action") is None:
            raise AgentUnavailable("M1 MCTS 搜索未返回合法动作")
        chosen = mirror.decode(row["best_action"])
        original = mirror.decode(row["original_action"]) if row.get("original_action") is not None else None
        n = len(row["prior"])
        effective = "mcts_legacy_puct" if legacy else budget.id
        diagnostics = full and not legacy and hasattr(search, "diagnostic_tree") and hasattr(search, "diagnostic_g0")
        evidence = None
        if diagnostics and completed:
            ((_, nodes),) = search.diagnostic_tree()
            ((_, conditional),) = search.diagnostic_g0()
            evidence = _attribute(nodes, conditional, row.get("verified", ()), row.get("response_reviews", ()))
            del nodes
        if n:
            paths = row["actions"]
            offsets = paths["offsets"]
            actions = [mirror.decode(paths["symbols"][offsets[i] : offsets[i + 1]].tolist()) for i in range(n)]
            candidates, meta = _root_candidates(
                actions, row, chosen, original, desc, ctx.acting_seat, runtime.name_of, opts.top_k, evidence
            )
        else:
            # 冷启动或预留时间耗尽时原生端可能只给出一个合法动作，没有任何网络先验。
            candidates, meta = _root_candidates(
                [chosen], {"prior": [0.0]}, chosen, None, desc, ctx.acting_seat, runtime.name_of, 1
            )
        if row.get("is_forced_single_action"):
            effective, reason = "forced", "当前只有一个合法动作，无需搜索"
        elif not completed:
            effective, reason = "legal_fallback", "搜索未完成模拟，仅返回原生合法动作"
        meta.update(
            progress,
            worlds=int(row["worlds_validated"]),
            reviewed=bool(row.get("reviewed")),
            changed=original is not None and _sig(original) != _sig(chosen),
            fast_pass_steps=int(row.get("fast_pass_steps", 0)),
            review_sims=int(row.get("review_sims", 0)),
            review_pairs=int(row.get("review_pairs", 0)),
            diagnostics=bool(diagnostics and completed),
            fold_equivalent_runes=False,
            l1=cache is not None,
            l1_hits=cache.same + cache.previous if cache else 0,
            l1_bypass=cache.bypass if cache else 0,
            l1_rows=cache.rows if cache else 0,
            l1_key_ms=round(cache.key_ns / 1e6, 3) if cache else 0.0,
            graph_hits=graphs.counters["replay"] - before if graphs else 0,
            graph_warmup_ms=warm_ms,
            fallback_reason=reason,
            prior_scope="admitted",
            beam_width=0,
            stable_beam=not legacy,
            transition_reranker=root_transition,
            native_legal_action_count=row.get("native_legal_action_count"),
            native_count_exact=bool(row.get("native_count_exact")),
        )
        leader = candidates[0]
        return chosen, Analysis(
            model_id=self.id,
            model_name=self.name,
            viewer_seat=ctx.acting_seat,
            budget_id=budget.id,
            effective_budget=effective,
            public_winrate=round(v_pub, 4),
            search_winrate=leader["q_mean"] if completed else None,
            winrate_std=leader["q_std"] if completed else None,
            top_candidates=candidates,
            best_action=_as_json(chosen),
            search=meta,
            sims=completed,
            worlds=meta["worlds"],
        )

    def _infer_policy(self, ctx, budget, opts, model, mirror, desc, effective, reason) -> _PolicyRoot:
        """解码根动作，不用虚构访问次数或 Q 值占据推荐列。"""
        import torch

        from tcg_ai.common.features.batch import adapt_batch
        from tcg_ai.common.inference.policy import transition_inputs
        from tcg_ai.common.models.decoder import beam_search

        device = self._runtime.device
        pool = mirror.pool
        obs_kwargs: dict[str, Any] = {}
        if not getattr(model.config, "transition_dim", 0) and bool(getattr(pool, "enable_transition", False)):
            obs_kwargs["compute_transition"] = False
        batch = pool.observe_and_legal_batch([0], limit=4096, **obs_kwargs)
        if batch["errors"]:
            raise AgentUnavailable(f"M1 引擎观测失败：{batch['errors'][0][1]}")
        forced = bool(len(batch["forced_slots"]))
        beam_width = 0
        log_pi = None
        transition_used = False
        reranker_delta_max: float | None = None
        with (
            torch.inference_mode(),
            torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            obs = pool.observe() if forced else batch["observation"]
            enc = model.encode(adapt_batch(obs, device=device, config=model.config))
            v_pub = float(torch.sigmoid(enc.v_pub_logit[0].float()).item())
            _check(opts)
            if forced:
                actions = [mirror.decode(batch["forced_paths"][0])]
                probs = [1.0]
                pick = 0
                effective, reason = "forced", "当前只有一个合法动作"
            elif batch["exhaustive"][0] and effective != BUDGET_BEAM_8:
                seqs, foffs = batch["sequences"], batch["frame_offsets"]
                transition = transition_inputs(model, batch)
                scores = model.decoder.score_sequences(enc, seqs, foffs, batch["masks"], **transition)
                log_pi = scores.log_pi.float().cpu().numpy()
                offsets, symbols = seqs["offsets"], seqs["symbols"]
                a, b = map(int, foffs[:2])
                probs = _softmax_probs(log_pi[a:b])
                transition_used = bool(transition and len(batch["trans_valid"]) > 0 and bool(batch["trans_valid"][0]))
                if scores.delta is not None and scores.delta.numel() > 0:
                    reranker_delta_max = round(float(scores.delta[a:b].float().abs().max().item()), 4)
                # 含 trans28.v1 重排头的模型按叶联合概率（leaf_greedy）选招，确保重排残差生效。
                pick = (
                    _pick_step_greedy(symbols, offsets, scores.log_p_t.float().cpu().numpy(), a, b)
                    if effective == BUDGET_STEP_GREEDY and not transition
                    else int(np.argmax(log_pi[a:b]))
                )
                actions = [mirror.decode(symbols[offsets[i] : offsets[i + 1]].tolist()) for i in range(a, b)]
            else:
                beam_width = 8 if effective == BUDGET_BEAM_8 else 4
                if beam_width == 4:
                    effective, reason = "beam_4", "根动作无法完整枚举，改用 Beam-4"

                def masks(paths):
                    _check(opts)
                    return pool.prefix_masks([(0, p) for p in paths])

                beams = beam_search(model.decoder, enc, masks, beam_width)
                if not beams:
                    raise AgentUnavailable("M1 Beam 解码未返回合法动作")
                beams.sort(key=lambda item: float(item[1]), reverse=True)
                probs = _softmax_probs(np.asarray([float(score) for _, score in beams], dtype=np.float64))
                actions = [mirror.decode(wire) for wire, _ in beams]
                pick = 0
        chosen = actions[pick]
        candidates, meta = _root_candidates(
            actions,
            {"prior": probs},
            chosen,
            None,
            desc,
            ctx.acting_seat,
            self._runtime.name_of,
            opts.top_k,
        )
        meta.update(
            prior_scope="beam" if beam_width else "all",
            beam_width=beam_width,
            fallback_reason=reason,
            transition_reranker=transition_used,
            reranker_delta_max=reranker_delta_max,
        )
        analysis = Analysis(
            model_id=self.id,
            model_name=self.name,
            viewer_seat=ctx.acting_seat,
            budget_id=budget.id,
            effective_budget=effective,
            public_winrate=round(v_pub, 4),
            top_candidates=candidates,
            best_action=_as_json(chosen),
            search=meta,
        )
        return _PolicyRoot(chosen, analysis, batch if log_pi is not None else None, log_pi, 2 * v_pub - 1)

    def _decide(self, ctx, budget, opts, model, mirror, desc, started, is_mulligan):
        """先取得 M1 策略，再按档位决定是否继续推演，始终保留本次合法的策略选招。"""
        native = hasattr(self._runtime._bridge, "Feat4MctsBatchSearch")
        if self.id == M1_MODEL_ID and budget.id in _MCTS_PROFILES:
            policy = self._infer_policy(ctx, budget, opts, model, mirror, desc, BUDGET_STEP_GREEDY, "")
            chosen, analysis = policy.action, policy.analysis
            batch = policy.batch
            if is_mulligan:
                analysis.search["plan_reason"] = "换牌由 M1 直选"
            elif analysis.effective_budget == "forced":
                return chosen, analysis
            elif (
                budget.id in SEARCH_LEVELS
                and batch is not None
                and not search_main_action(batch["sequences"], 0, int(batch["frame_offsets"][-1]))
            ):
                analysis.search["plan_reason"] = "此步不涉及主阶段行动选择，由 M1 直选"
            elif not mirror.public_decklists:
                analysis.search["fallback_reason"] = "闭表对局不读取私有构筑，缺少公开牌表假设，由 M1 直选"
            elif not native:
                analysis.search["fallback_reason"] = "当前内核没有多世界搜索能力，保留 M1 策略选择"
            else:
                _check(opts)
                try:
                    chosen, analysis = self._infer_mcts(ctx, budget, opts, model, mirror, desc, started, policy=policy)
                except TransitionSearchUnavailable as exc:
                    analysis.search["fallback_reason"] = str(exc)
            analysis.search.update(
                quick_label=policy.analysis.top_candidates[0]["label_zh"],
                policy_changed=_sig(policy.action) != _sig(chosen),
            )
            return chosen, analysis

        effective, reason = budget.id, ""
        if budget.id in _MCTS_PROFILES:
            if is_mulligan:
                effective, reason = BUDGET_STEP_GREEDY, "换牌使用逐步贪心，正式行动时恢复搜索"
            elif not mirror.public_decklists:
                effective, reason = BUDGET_STEP_GREEDY, "闭表对局使用公开局面直选"
            elif not native:
                effective, reason = BUDGET_BEAM_8, "当前内核没有多世界搜索能力，使用 Beam-8"
            else:
                return self._infer_mcts(ctx, budget, opts, model, mirror, desc, started)
        policy = self._infer_policy(ctx, budget, opts, model, mirror, desc, effective, reason)
        return policy.action, policy.analysis

    def _infer(self, ctx: TrustedPosition, budget: Budget, opts: TrustedChooseOptions, *, coach=False):
        if ctx is None:
            raise AgentUnavailable(self.unavailable_reason or "缺少局面上下文")
        _check(opts)
        queued = time.perf_counter()
        model = self._load()
        assert self._runtime is not None
        runtime = self._runtime
        estimate = None
        desc = ctx.session.describe(viewer_seat=ctx.acting_seat) if ctx.session is not None else {}
        is_mulligan = str(desc.get("window") or "").startswith("Mulligan")
        with self._lock:
            _check(opts)
            mirror = self.mirror
            mirror.ensure_transition(bool(getattr(model.config, "transition_dim", 0)))
            mirror.sync(ctx)
            actor = mirror.active_actor()
            if actor is None:
                raise AgentUnavailable("M1 镜像显示对局已结束")
            if actor != ctx.acting_seat:
                raise AgentUnavailable(f"M1 镜像行动席位失步：镜像={actor}，会话={ctx.acting_seat}")
            if coach:
                estimate = runtime.hand_reader.prepare(mirror.pool, mulligan=is_mulligan)
                if opts.on_hand:
                    opts.on_hand(estimate)
            _check(opts)
            # 单运行时仅允许一条 M1 设备推理流。缓存载入、对局同步和队列等待单列。
            with runtime.inference_lock:
                _check(opts)
                started = time.perf_counter()
                chosen, analysis = self._decide(ctx, budget, opts, model, mirror, desc, started, is_mulligan)
        _check(opts)
        if estimate is not None:
            if opts.on_hand is None:
                analysis.belief, analysis.belief_meta = estimate.refine()
                _check(opts)
            else:
                analysis.belief, analysis.belief_meta = estimate.rows, estimate.meta
        elapsed = (time.perf_counter() - started) * 1000
        meta = analysis.search
        meta.update(setup_ms=round((started - queued) * 1000, 3), elapsed_ms=round(elapsed, 3))
        if "deadline_ms" in meta:
            meta["over_budget"] = elapsed > meta["deadline_ms"]
            meta["writeback_ms"] = round(max(0, elapsed - meta["root_ms"] - meta["search_ms"] - meta["vote_ms"]), 3)
        analysis.elapsed_ms = round(elapsed)
        return chosen, analysis, analysis.elapsed_ms

    def choose_action(self, ctx: TrustedPosition, budget: Budget, opts: TrustedChooseOptions) -> Decision:
        """为当前行动方决策并返回对应的公开分析，不额外推断对手手牌。

        Args:
            ctx: 局面引用。
            budget: 思考预算（解码模式）。
            opts: 可选项。

        Returns:
            决策结果与附带分析。

        Raises:
            AgentUnavailable: 权重未就绪、跨引擎同步受阻或推理失败。
        """
        action, analysis, elapsed_ms = self._infer(ctx, budget, opts)
        return Decision(action=action, analysis=analysis, elapsed_ms=elapsed_ms)

    def analyze(self, ctx: TrustedPosition, budget: Budget, opts: TrustedChooseOptions) -> Analysis:
        """分析当前局面，提供手牌概率、真实推荐及当前档位具备的搜索证据。

        Args:
            ctx: 局面引用。
            budget: 思考预算（解码模式）。
            opts: 可选项。

        Returns:
            局面分析结果。

        Raises:
            AgentUnavailable: 权重未就绪、跨引擎同步受阻或推理失败。
        """
        _, analysis, _ = self._infer(ctx, budget, opts, coach=True)
        return analysis
