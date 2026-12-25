"""V6 双卡同构有界异步（`lag <= 1`）执行器与 6 条 P0 正确性并发护栏。"""

from __future__ import annotations

import math
import os
import queue
import threading
from collections import Counter, deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from tcg_ai.common.models.lora import has_lora_adapters, merge_into_plain
from tcg_ai.common.models.policy import V4Model

if TYPE_CHECKING:
    import random

    from tcg_ai.common.features.card_table import CardFeatureTable
    from tcg_ai.common.models.config import V4ModelConfig
    from tcg_ai.common.models.privileged import PrivilegedCritic
    from tcg_ai.common.training.league.league import LeagueSnapshot, PFSPLeague
    from tcg_ai.common.training.learner.stage2_runner import RolloutBatch


ROLE_NAME_TO_ID: dict[str, int] = {
    "self": 0,
    "history": 1,
    "exploiter": 2,
}


@dataclass(frozen=True)
class Stage2ValueUpdateConfig:
    """透传至 `run_chunked_rnad_update` 与 `PrivilegedCritic` 的公开/特权价值更新配置

    Attributes:
        smooth_terminal_only: 是否仅对真实终局有效帧施加 `pub_value_smoothing`（默认 `True`），
            避免跨多段 16 步 TD 自举反复向 0.5 复合收缩。
        value_residual_max_grad_norm: 公开价值残差旁路独立梯度裁剪上限（默认 `1.0`；`0` 或 `None`
            表示沿用主网联合梯度裁剪）。
        pub_priv_raw_blend: 无偏原奖特权价值向公开价值目标混合的权重 `α ∈ [0, 1]`（默认 `0.0`）。
        enable_raw_head: 是否为 `PrivilegedCritic` 挂载零初始化 385 参数无偏原奖头 `delta_raw`
            （默认 `False`）。
    """

    smooth_terminal_only: bool = True
    value_residual_max_grad_norm: float | None = 1.0
    pub_priv_raw_blend: float = 0.0
    enable_raw_head: bool = False

    def __post_init__(self) -> None:
        if self.value_residual_max_grad_norm is not None and (
            not math.isfinite(self.value_residual_max_grad_norm) or self.value_residual_max_grad_norm < 0.0
        ):
            raise ValueError("value_residual_max_grad_norm must be finite and >= 0")
        if not math.isfinite(self.pub_priv_raw_blend) or not 0.0 <= self.pub_priv_raw_blend <= 1.0:
            raise ValueError("pub_priv_raw_blend must be finite and in [0, 1]")
        if self.pub_priv_raw_blend > 0.0 and not self.enable_raw_head:
            raise ValueError("pub_priv_raw_blend > 0 requires enable_raw_head=True")

    def effective_residual_grad_norm(self) -> float | None:
        """将 `0` 或 `None` 归一为 `None`（沿用主网联合裁剪），正数保留为独立残差裁剪上限"""
        if self.value_residual_max_grad_norm is None or self.value_residual_max_grad_norm == 0.0:
            return None
        return float(self.value_residual_max_grad_norm)

    def runner_kwargs(self) -> dict[str, Any]:
        """导出直接解包传给 `run_chunked_rnad_update` 的关键字参数字典"""
        return {
            "smooth_terminal_only": bool(self.smooth_terminal_only),
            "value_residual_max_grad_norm": self.effective_residual_grad_norm(),
            "pub_priv_raw_blend": float(self.pub_priv_raw_blend),
        }

    def metadata_dict(self) -> dict[str, Any]:
        """导出可写入训练断点与摘要 JSON 的配置字典"""
        data = asdict(self)
        data["effective_value_residual_max_grad_norm"] = self.effective_residual_grad_norm()
        return data


# ============================================================================
# P0-1：优化目标分母显式治理与元数据版本化
# ============================================================================


def denominator_version_tag(
    *,
    world_size: int,
    num_envs: int,
    unroll_steps: int,
) -> str:
    """生成写入断点与训练摘要的显式目标分母版本标识

    Args:
        world_size: 参与梯度同步的分布式进程数。
        num_envs: 每进程并发环境槽位数。
        unroll_steps: 每次展开的时间步长。

    Returns:
        结构化分母版本字符串。
    """
    return f"v6_per_rank_equal_w{world_size}_e{num_envs}_u{unroll_steps}"


# ============================================================================
# P0-2：显式版本信用硬锁 `max_lag = 1` 与分层拒绝账本
# ============================================================================


class StaleSegmentRejectedError(RuntimeError):
    """当采样段策略滞后超出 `max_lag` 硬上限时抛出的拒绝异常"""


class AsyncPipelineFaultError(RuntimeError):
    """当双流采样或训练线程触发故障通道唤醒时抛出的异常"""


def game_length_bucket(steps: int) -> str:
    """将对局已执行决策步数映射至分层审计桶

    Args:
        steps: 对局累计决策步数。

    Returns:
        四档局长桶标签之一。
    """
    if steps <= 32:
        return "short_le32"
    if steps <= 96:
        return "mid_33_96"
    if steps <= 256:
        return "long_97_256"
    return "xlong_gt256"


@dataclass(frozen=True)
class RejectionEntry:
    """单条过期或异常拒绝记账记录

    Attributes:
        reason: 拒绝原因（如 `stale_lag`、`observation_error`、`step_cap`）。
        role: 对局角色（`self`、`history`、`exploiter` 等）。
        deck_id: 学习者席位或主视角构筑标识。
        game_len_bucket: 对局长度分层桶。
        snapshot_id: 对手快照标识。
        lag: 触发拒绝时的策略版本滞后。
    """

    reason: str
    role: str
    deck_id: str
    game_len_bucket: str
    snapshot_id: str
    lag: int = 0


class RejectionLedger:
    """按角色、构筑、局长与快照分层统计任何过期或异常拒绝段，防止慢对局被隐性筛除"""

    def __init__(self, max_recent: int = 256) -> None:
        self._lock = threading.Lock()
        self._by_reason: Counter[str] = Counter()
        self._by_role: Counter[str] = Counter()
        self._by_deck: Counter[str] = Counter()
        self._by_len_bucket: Counter[str] = Counter()
        self._by_snapshot: Counter[str] = Counter()
        self._recent: deque[RejectionEntry] = deque(maxlen=max(16, max_recent))
        self._total: int = 0

    @property
    def total_rejected(self) -> int:
        """返回累计被拒绝的对局或采样列总数"""
        with self._lock:
            return self._total

    def record(
        self,
        *,
        reason: str,
        role: str,
        deck_id: str,
        steps: int,
        snapshot_id: str,
        lag: int = 0,
    ) -> None:
        """写入一条分层拒绝记录"""
        bucket = game_length_bucket(steps)
        entry = RejectionEntry(
            reason=str(reason),
            role=str(role),
            deck_id=str(deck_id),
            game_len_bucket=bucket,
            snapshot_id=str(snapshot_id),
            lag=int(lag),
        )
        with self._lock:
            self._total += 1
            self._by_reason[entry.reason] += 1
            self._by_role[entry.role] += 1
            self._by_deck[entry.deck_id] += 1
            self._by_len_bucket[entry.game_len_bucket] += 1
            self._by_snapshot[entry.snapshot_id] += 1
            self._recent.append(entry)

    def summary_dict(self) -> dict[str, Any]:
        """导出可写入日志与训练断点的分层拒绝统计字典"""
        with self._lock:
            return {
                "total_rejected": self._total,
                "by_reason": dict(self._by_reason),
                "by_role": dict(self._by_role),
                "by_deck": dict(self._by_deck),
                "by_game_len_bucket": dict(self._by_len_bucket),
                "by_snapshot": dict(self._by_snapshot),
            }


@dataclass(frozen=True)
class CreditTicket:
    """按目标提交号预发的显式采样列信用票据

    Attributes:
        target_commit: 绑定的 Learner 目标提交序号。
        issued_policy_version: 发票时刻的最新公开策略版本号。
        columns: 本票据授权采样的并发环境列数。
    """

    target_commit: int
    issued_policy_version: int
    columns: int


class VersionCreditController:
    """显式策略版本与在途列信用硬锁控制器（首版硬锁 `max_lag <= 1`，保留 `lag = 0` 退化开关）

    严格按目标提交号发放精确列信用，总在途采样列数恒受控于 `(max_lag + 1) * columns_per_unroll`；
    `policy_version` 仅在公开策略权重实际更新时递增（Critic 预热、Exploiter 步或跳步不递增）。

    Args:
        max_lag: 允许的最大策略滞后版本数，硬锁仅允许 `0` 或 `1`。
        columns_per_unroll: 单个 unroll 段的并发槽位列数。
        initial_commit: 起始已完成提交序号（续训时对齐 `start_update`）。
        initial_policy_version: 起始公开策略版本号。

    Raises:
        ValueError: `max_lag` 不在 `{0, 1}` 内或列数非正。
    """

    def __init__(
        self,
        *,
        max_lag: int = 1,
        columns_per_unroll: int,
        initial_commit: int = 0,
        initial_policy_version: int = 0,
    ) -> None:
        if max_lag not in (0, 1):
            raise ValueError(f"max_lag is hard-locked to {{0, 1}} under V6 P0-2, got {max_lag}")
        if columns_per_unroll < 1:
            raise ValueError("columns_per_unroll must be positive")
        self.max_lag = int(max_lag)
        self.columns_per_unroll = int(columns_per_unroll)
        self.max_in_flight_columns = (self.max_lag + 1) * self.columns_per_unroll
        self._lock = threading.Lock()
        self._commit_seq = int(initial_commit)
        self._policy_version = int(initial_policy_version)
        self._in_flight: dict[int, CreditTicket] = {}

    @property
    def commit_seq(self) -> int:
        """返回当前已完成的最新 Learner 提交序号"""
        with self._lock:
            return self._commit_seq

    @property
    def policy_version(self) -> int:
        """返回当前公开策略的实际更新版本号"""
        with self._lock:
            return self._policy_version

    @property
    def in_flight_columns(self) -> int:
        """返回当前所有已发未消票据占用的总在途列数"""
        with self._lock:
            return sum(t.columns for t in self._in_flight.values())

    def issue_credit(self, target_commit: int, columns: int | None = None) -> CreditTicket:
        """为指定目标提交号预发列信用票据

        Args:
            target_commit: 目标 Learner 提交序号。
            columns: 申请的并发列数，缺省为 `columns_per_unroll`。

        Returns:
            核准登记的 `CreditTicket`。

        Raises:
            ValueError: 提交号重复/倒退、跨度超过 `max_lag + 1` 或在途总列数超限。
        """
        cols = self.columns_per_unroll if columns is None else int(columns)
        if cols < 1 or cols > self.columns_per_unroll:
            raise ValueError(f"invalid credit columns {cols} (expected 1..{self.columns_per_unroll})")
        with self._lock:
            if target_commit <= self._commit_seq:
                raise ValueError(f"target_commit {target_commit} <= committed {self._commit_seq}")
            if target_commit in self._in_flight:
                raise ValueError(f"duplicate credit for target_commit {target_commit}")
            if target_commit - self._commit_seq > self.max_lag + 1:
                raise ValueError(
                    f"target_commit {target_commit} exceeds credit horizon "
                    f"(commit_seq={self._commit_seq}, max_lag={self.max_lag})"
                )
            cur_cols = sum(t.columns for t in self._in_flight.values())
            if cur_cols + cols > self.max_in_flight_columns:
                raise ValueError(f"in-flight column credit overflow: {cur_cols + cols} > {self.max_in_flight_columns}")
            ticket = CreditTicket(
                target_commit=int(target_commit),
                issued_policy_version=self._policy_version,
                columns=cols,
            )
            self._in_flight[int(target_commit)] = ticket
            return ticket

    def verify_and_consume(self, target_commit: int, segment_policy_version: int) -> int:
        """核验到达 Learner 的采样段信用票据与实际策略版本滞后

        Args:
            target_commit: 当前待执行的 Learner 提交序号（必须等于 `commit_seq + 1`）。
            segment_policy_version: 采样该段时锁定的公开策略版本号。

        Returns:
            核验通过的实际滞后步数 `lag`（满足 `0 <= lag <= max_lag`）。

        Raises:
            ValueError: 提交序号乱序或未预发信用票据。
            StaleSegmentRejectedError: 实际版本滞后超出 `max_lag`。
        """
        with self._lock:
            expected = self._commit_seq + 1
            if target_commit != expected:
                raise ValueError(f"out-of-order commit consumption: got {target_commit}, expected {expected}")
            ticket = self._in_flight.pop(target_commit, None)
            if ticket is None:
                raise ValueError(f"missing pre-issued credit ticket for target_commit {target_commit}")
            lag = self._policy_version - int(segment_policy_version)
            if lag < 0 or lag > self.max_lag:
                raise StaleSegmentRejectedError(
                    f"segment policy_version={segment_policy_version} rejected at learner "
                    f"policy_version={self._policy_version} (lag={lag}, max_lag={self.max_lag})"
                )
            return lag

    def discard_in_flight(self, target_commit: int) -> CreditTicket | None:
        """在停机排空或故障中止时显式回收指定在途票据"""
        with self._lock:
            return self._in_flight.pop(int(target_commit), None)

    def complete_commit(self, target_commit: int, *, public_policy_updated: bool) -> int:
        """登记 Learner 提交完成，仅当公开策略权重实际更新时递增 `policy_version`

        Args:
            target_commit: 刚完成梯度更新或预热步的提交序号。
            public_policy_updated: 本步是否实际更新了公开主网权重。

        Returns:
            提交完成后的最新 `policy_version`。

        Raises:
            ValueError: 提交序号与 `commit_seq + 1` 不一致或票据尚未核销。
        """
        with self._lock:
            if target_commit != self._commit_seq + 1:
                raise ValueError(f"cannot complete commit {target_commit} from commit_seq={self._commit_seq}")
            if target_commit in self._in_flight:
                raise ValueError(f"credit ticket {target_commit} must be consumed before completing commit")
            self._commit_seq = int(target_commit)
            if public_policy_updated:
                self._policy_version += 1
            return self._policy_version


# ============================================================================
# P0-3：Learner 侧跨进程 `w = π_now / μ` 分层 ESS 归约与 `reg` 边界监控
# ============================================================================


def _ratio_ess(sum_w: float, sum_w2: float, count: float) -> float:
    if count <= 0.0:
        return 1.0
    return (sum_w * sum_w) / max(count * sum_w2, 1e-30)


def reduce_learner_ess_diagnostics(
    metrics: dict[str, float],
    *,
    device: torch.device,
    world_size: int,
) -> dict[str, float]:
    """跨进程归约 Learner 端 `w = π_now / μ` 一阶矩、二阶矩与样本数，计算全局分层有效样本比例

    Args:
        metrics: `run_chunked_rnad_update` 返回的单进程指标字典。
        device: 当前进程张量所在设备。
        world_size: 分布式总进程数。

    Returns:
        包含全局 `all / chain / rare / self / history / exploiter` 有效样本比例与帧数的字典。
    """
    keys = ("all", "chain", "rare", "self", "history", "exploiter")
    flat_vals: list[float] = []
    for name in keys:
        flat_vals.extend(
            (
                float(metrics.get(f"learner_{name}_sum_w", 0.0)),
                float(metrics.get(f"learner_{name}_sum_w2", 0.0)),
                float(metrics.get(f"learner_{name}_count", 0.0)),
            )
        )
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        vec = torch.tensor(flat_vals, dtype=torch.float64, device=device)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        flat_vals = vec.tolist()

    out: dict[str, float] = {}
    for idx, name in enumerate(keys):
        sw, sw2, cnt = flat_vals[3 * idx : 3 * idx + 3]
        out[f"global_learner_{name}_ess"] = _ratio_ess(sw, sw2, cnt)
        out[f"global_learner_{name}_count"] = cnt
    return out


class LagAndRegBoundaryMonitor:
    """按 `lag` 与 `reg_net` 周期同步边界分层追踪 `chain_ess`、`kl_to_reg` 与优势截断损失"""

    def __init__(self, reg_update_interval: int = 100, window_size: int = 64) -> None:
        self.reg_update_interval = max(1, int(reg_update_interval))
        self._window_size = max(8, int(window_size))
        self._by_lag: dict[int, deque[tuple[float, float, float, float]]] = {
            0: deque(maxlen=self._window_size),
            1: deque(maxlen=self._window_size),
        }
        self._pre_reg_boundary: deque[tuple[float, float, float]] = deque(maxlen=16)
        self._post_reg_boundary: deque[tuple[float, float, float]] = deque(maxlen=16)

    def record(
        self,
        *,
        update: int,
        lag: int,
        chain_ess: float,
        kl_to_reg: float,
        vtrace_adv_mass_lost: float,
        p99_abs_log_ratio: float,
    ) -> None:
        """记录单步全局 Learner 离策略健康指标"""
        buf = self._by_lag.setdefault(int(lag), deque(maxlen=self._window_size))
        buf.append((float(chain_ess), float(kl_to_reg), float(vtrace_adv_mass_lost), float(p99_abs_log_ratio)))
        if update % self.reg_update_interval == 0:
            self._pre_reg_boundary.append((float(chain_ess), float(kl_to_reg), float(vtrace_adv_mass_lost)))
        elif update > 1 and (update - 1) % self.reg_update_interval == 0:
            self._post_reg_boundary.append((float(chain_ess), float(kl_to_reg), float(vtrace_adv_mass_lost)))

    def summary_dict(self) -> dict[str, Any]:
        """输出按 `lag` 与 `reg` 边界聚合的滑动均值与最差尾部读数"""
        lag_summary: dict[str, Any] = {}
        for lag_val, rows in sorted(self._by_lag.items()):
            if not rows:
                continue
            n = float(len(rows))
            lag_summary[f"lag_{lag_val}"] = {
                "steps": len(rows),
                "mean_chain_ess": sum(r[0] for r in rows) / n,
                "min_chain_ess": min(r[0] for r in rows),
                "mean_kl_to_reg": sum(r[1] for r in rows) / n,
                "max_vtrace_adv_mass_lost": max(r[2] for r in rows),
                "max_p99_abs_log_ratio": max(r[3] for r in rows),
            }
        return {
            "by_lag": lag_summary,
            "pre_reg_sync_last_kl": self._pre_reg_boundary[-1][1] if self._pre_reg_boundary else 0.0,
            "post_reg_sync_last_kl": self._post_reg_boundary[-1][1] if self._post_reg_boundary else 0.0,
        }


# ============================================================================
# P0-4：开局原子换席对角色欠额偿还调度器（5 套角色计数 + 单活跃历史对手 64 局整块刷新）
# ============================================================================


@dataclass(frozen=True)
class RoleMatchTicket:
    """开局分配给单个环境槽的原子配对票据

    Attributes:
        role: 角色类别（`self`、`history` 或 `exploiter`）。
        snapshot_id: 对手快照标识（自博弈为 `self`）。
        snapshot_path: 冻结对手权重路径（自博弈为 `None`）。
        learner_seat: 学习者控制席位（`0`、`1`，自博弈双方均为学习者时为 `-1`）。
        d0: 0 号席构筑下标。
        d1: 1 号席构筑下标。
        seed: 对局规则随机种子。
        generation: 采样世代号（供 PFSP 去重与迟到票回写）。
    """

    role: str
    snapshot_id: str
    snapshot_path: str | None
    learner_seat: int
    d0: int
    d1: int
    seed: int
    generation: int = 0


class RoleDeficitScheduler:
    """按原子换席对偿还开局角色欠额的对手调度器（严禁硬锁卡分角色）

    每次需要新开对局时，在当前可用角色集合上按累计期望开局数与实际开局数之差（欠额）选择角色，
    并一次性生成先后手互换的原子对局对（保证零座位偏置且开局占比偏差严格收敛于 `±3 pp` 以内）；
    同时维持每进程单活跃历史快照按 `refresh_games`（默认 64 局）整块刷新，彻底消除多快照碎批税。

    Args:
        active_history: 同时驻留的活跃历史对手数，默认 `1`。
        refresh_games: 刷新活跃冻结对手的对局整块大小，默认 `64`。
        generation: 当前采样器世代号。
    """

    def __init__(
        self,
        *,
        active_history: int = 1,
        refresh_games: int = 64,
        generation: int = 0,
        active_exploiter: int = 1,
    ) -> None:
        self.active_history = max(1, int(active_history))
        self.active_exploiter = max(1, int(active_exploiter))
        self.refresh_games = max(2, int(refresh_games))
        self.generation = int(generation)
        self._lock = threading.RLock()
        self._pending_pair: deque[RoleMatchTicket] = deque()
        self._history_slots: list[LeagueSnapshot] = []
        self._history_games = 0
        self._history_cursor = 0
        self._exploiter_slots: list[LeagueSnapshot] = []
        self._exploiter_games = 0
        self._exploiter_cursor = 0
        self._expected_starts: dict[str, float] = {"self": 0.0, "history": 0.0, "exploiter": 0.0}
        self._deck_index_key: tuple[int, int] | None = None
        self._deck_index_map: dict[str, int] = {}
        self.starts: Counter[str] = Counter()
        self.completions: Counter[str] = Counter()
        self.valid_frames: Counter[str] = Counter()
        self.responses: Counter[str] = Counter()
        self.rejections: Counter[str] = Counter()

    def _prune_active_slots_locked(self, league: PFSPLeague) -> None:
        active_ids = {s.snapshot_id for s in league.snapshots}
        self._history_slots = [s for s in self._history_slots if s.snapshot_id in active_ids]
        self._exploiter_slots = [s for s in self._exploiter_slots if s.snapshot_id in active_ids]

    def _pick_snapshot_for_role_locked(
        self,
        role: str,
        league: PFSPLeague,
        rng: random.Random,
    ) -> LeagueSnapshot | None:
        self._prune_active_slots_locked(league)
        if role == "history":
            while len(self._history_slots) < self.active_history:
                picked = league.sample_role_opponent("main", rng)
                if picked is None:
                    break
                self._history_slots.append(picked)
            if not self._history_slots:
                return None
            if self._history_games >= self.refresh_games:
                self._history_games = 0
                replacement = league.sample_role_opponent("main", rng)
                if replacement is not None:
                    self._history_slots[self._history_cursor % len(self._history_slots)] = replacement
                    self._history_cursor += 1
            snap = self._history_slots[0] if len(self._history_slots) == 1 else rng.choice(self._history_slots)
            self._history_games += 2
            return snap

        if role == "exploiter":
            # 新毕业的补洞克星（hole_patch_priority）立即按保底份额优先出战，不等待旧槽刷新周期。
            if league.hole_patch_prob > 0.0 and league.exploiter_prob > 0.0:
                hp_pool = league.active_hole_patch_exploiters()
                if hp_pool:
                    hp_share = min(1.0, league.hole_patch_prob / league.exploiter_prob)
                    if rng.random() < hp_share:
                        hp_weights = [(1.0 - s.main_winrate) ** 2 + 0.05 for s in hp_pool]
                        return rng.choices(hp_pool, weights=hp_weights, k=1)[0]
            while len(self._exploiter_slots) < self.active_exploiter:
                picked = league.sample_role_opponent("exploiter", rng)
                if picked is None:
                    break
                self._exploiter_slots.append(picked)
            if not self._exploiter_slots:
                return None
            if self._exploiter_games >= self.refresh_games:
                self._exploiter_games = 0
                replacement = league.sample_role_opponent("exploiter", rng)
                if replacement is not None:
                    self._exploiter_slots[self._exploiter_cursor % len(self._exploiter_slots)] = replacement
                    self._exploiter_cursor += 1
            snap = self._exploiter_slots[0] if len(self._exploiter_slots) == 1 else rng.choice(self._exploiter_slots)
            self._exploiter_games += 2
            return snap
        return None

    def _effective_probs_locked(self, league: PFSPLeague | None) -> dict[str, float]:
        if league is None:
            return {"self": 1.0, "history": 0.0, "exploiter": 0.0}
        has_hist = any(s.role == "main" for s in league.snapshots)
        has_exp = any(s.role == "exploiter" for s in league.snapshots)
        raw = {
            "self": league.self_play_prob,
            "history": league.history_prob if has_hist else 0.0,
            "exploiter": league.exploiter_prob if has_exp else 0.0,
        }
        tot = sum(raw.values())
        if tot <= 0.0:
            return {"self": 1.0, "history": 0.0, "exploiter": 0.0}
        return {k: v / tot for k, v in raw.items()}

    def _draw_decks(
        self,
        num_decks: int,
        rng: random.Random,
        deck_weights: Sequence[float] | None,
    ) -> tuple[int, int]:
        if deck_weights is None:
            return rng.randrange(num_decks), rng.randrange(num_decks)
        indices = list(range(num_decks))
        d0, d1 = rng.choices(indices, weights=deck_weights, k=2)
        return int(d0), int(d1)

    def next_ticket(
        self,
        *,
        league: PFSPLeague | None,
        num_decks: int,
        rng: random.Random,
        deck_weights: Sequence[float] | None = None,
        league_lock: threading.RLock | None = None,
        deck_ids: Sequence[str] | None = None,
    ) -> RoleMatchTicket:
        """发放下一张开局配对票据（自动按原子换席对偿还最大欠额角色）

        Args:
            league: 当前 PFSP 联赛对象；为 `None` 时全部发放纯自博弈对局。
            num_decks: 可用赛事构筑数。
            rng: 确定性随机数发生器。
            deck_weights: 可选构筑抽样概率分布。
            league_lock: 多线程双流下保护 `league` 读写的互斥锁。
            deck_ids: 可选构筑名称列表（供锁定本命构筑的 DE 构筑克星解析下标）。

        Returns:
            填充完毕的 `RoleMatchTicket`。
        """
        with self._lock:
            if not self._pending_pair:
                if league_lock is not None:
                    with league_lock:
                        self._enqueue_pair_locked(league, num_decks, rng, deck_weights, deck_ids)
                else:
                    self._enqueue_pair_locked(league, num_decks, rng, deck_weights, deck_ids)
            ticket = self._pending_pair.popleft()
            self.starts[ticket.role] += 1
            return ticket

    def _enqueue_pair_locked(
        self,
        league: PFSPLeague | None,
        num_decks: int,
        rng: random.Random,
        deck_weights: Sequence[float] | None,
        deck_ids: Sequence[str] | None = None,
    ) -> None:
        probs = self._effective_probs_locked(league)
        for role_name, prob in probs.items():
            self._expected_starts[role_name] += 2.0 * prob

        avail = [r for r, p in probs.items() if p > 0.0]
        # 比较当前欠额 expected - (starts + 队列内未领票)，同欠额按目标概率与随机微扰打破平票。
        chosen_role = max(
            avail,
            key=lambda r: (
                round(self._expected_starts[r] - self.starts[r], 9),
                probs[r],
                rng.random(),
            ),
        )
        d0, d1 = self._draw_decks(num_decks, rng, deck_weights)
        seed = rng.getrandbits(63) or 1

        snap: LeagueSnapshot | None = None
        if chosen_role != "self" and league is not None:
            snap = self._pick_snapshot_for_role_locked(chosen_role, league, rng)
            if snap is None:
                chosen_role = "self"

        if chosen_role == "self" or snap is None:
            self._pending_pair.append(RoleMatchTicket("self", "self", None, -1, d0, d1, seed, self.generation))
            self._pending_pair.append(RoleMatchTicket("self", "self", None, -1, d1, d0, seed, self.generation))
        else:
            first_seat = rng.randrange(2)
            second_seat = 1 - first_seat
            forced_idx: int | None = None
            forced_choices = snap.forced_deck_choices()
            if forced_choices and deck_ids is not None:
                cache_key = (id(deck_ids), len(deck_ids))
                if self._deck_index_key != cache_key:
                    self._deck_index_map = {dk: idx for idx, dk in enumerate(deck_ids)}
                    self._deck_index_key = cache_key
                valid_indices = [self._deck_index_map[dk] for dk in forced_choices if dk in self._deck_index_map]
                if valid_indices:
                    forced_idx = rng.choice(valid_indices)
            if forced_idx is not None:
                main_deck = d0
                g1_d0, g1_d1 = (main_deck, forced_idx) if first_seat == 0 else (forced_idx, main_deck)
                g2_d0, g2_d1 = (main_deck, forced_idx) if second_seat == 0 else (forced_idx, main_deck)
            else:
                g1_d0, g1_d1 = d0, d1
                g2_d0, g2_d1 = d0, d1
            self._pending_pair.append(
                RoleMatchTicket(
                    chosen_role,
                    snap.snapshot_id,
                    snap.checkpoint_path,
                    first_seat,
                    g1_d0,
                    g1_d1,
                    seed,
                    self.generation,
                )
            )
            self._pending_pair.append(
                RoleMatchTicket(
                    chosen_role,
                    snap.snapshot_id,
                    snap.checkpoint_path,
                    second_seat,
                    g2_d0,
                    g2_d1,
                    seed,
                    self.generation,
                )
            )

    def record_step_observations(
        self,
        *,
        role: str,
        valid_frames: int = 1,
        active_response: bool = False,
    ) -> None:
        """累计角色的有效采样帧数与链窗口主动战术响应次数"""
        with self._lock:
            self.valid_frames[role] += int(valid_frames)
            if active_response:
                self.responses[role] += 1

    def record_completion(self, role: str) -> None:
        """累计角色的正常完赛对局数"""
        with self._lock:
            self.completions[role] += 1

    def record_rejection(self, role: str) -> None:
        """累计角色的异常或超步上限拒绝局数"""
        with self._lock:
            self.rejections[role] += 1

    def start_share_deviation_pp(self) -> dict[str, float]:
        """计算各角色实际开局占比相对累计期望开局占比的百分点偏差（pp）"""
        with self._lock:
            total_actual = sum(self.starts.values())
            total_expected = sum(self._expected_starts.values())
            if total_actual <= 0 or total_expected <= 0.0:
                return {"self": 0.0, "history": 0.0, "exploiter": 0.0}
            return {
                r: 100.0 * (self.starts[r] / float(total_actual) - self._expected_starts[r] / total_expected)
                for r in ("self", "history", "exploiter")
            }

    def metrics(self) -> dict[str, Any]:
        """导出 5 套角色计数器与开局占比偏差摘要"""
        with self._lock:
            dev = self.start_share_deviation_pp()
            return {
                "starts": dict(self.starts),
                "completions": dict(self.completions),
                "valid_frames": dict(self.valid_frames),
                "responses": dict(self.responses),
                "rejections": dict(self.rejections),
                "start_deviation_pp": {k: round(v, 3) for k, v in dev.items()},
            }


# ============================================================================
# P0-6：独立故障唤醒通道、本地 HBM 公开权重双缓冲与同构双流执行器
# ============================================================================


class AsyncFaultChannel:
    """独立跨线程故障唤醒通道，异常或拒局中止时立即解除所有阻塞队列等待"""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._first_error: BaseException | None = None
        self._source: str = ""

    @property
    def has_fault(self) -> bool:
        """返回故障通道是否已被触发"""
        return self._event.is_set()

    def trigger(self, exc: BaseException, *, source: str) -> None:
        """登记首个故障根因并立即广播唤醒信号"""
        with self._lock:
            if self._first_error is None:
                self._first_error = exc
                self._source = source
            self._event.set()

    def check(self) -> None:
        """检查故障状态，若已触发则立即抛出 `AsyncPipelineFaultError`"""
        if not self._event.is_set():
            return
        with self._lock:
            err = self._first_error
            src = self._source
        if isinstance(err, AsyncPipelineFaultError):
            raise err
        raise AsyncPipelineFaultError(f"async fault signaled from {src}: {err!r}") from err

    def get_with_fault_wakeup(self, q: queue.Queue[Any], *, poll_seconds: float = 0.02) -> Any:
        """从队列阻塞取元素，期间一旦故障通道触发则毫秒级唤醒并抛出异常"""
        while True:
            self.check()
            try:
                return q.get(timeout=poll_seconds)
            except queue.Empty:
                continue

    def put_with_fault_wakeup(self, q: queue.Queue[Any], item: Any, *, poll_seconds: float = 0.02) -> None:
        """向有界队列放入元素，期间一旦故障通道触发则毫秒级唤醒并抛出异常"""
        while True:
            self.check()
            try:
                q.put(item, timeout=poll_seconds)
                return
            except queue.Full:
                continue


class DoubleBufferedPublicPolicy:
    """卡内 HBM 公开推理权重双缓冲器（零跨卡广播、零特权张量、16 步边界原子切换）

    维护两份纯公开 `V4Model` 只读推理槽（A/B）：
    - `Training Stream` 在 `optimizer.step()` 后将最新公开权重 D2D 拷入（或 LoRA 合并入）非活跃槽并挂 `ready_event`；
    - `Sampling Stream` 仅在每次 16 步 unroll 起点原子切换至已就绪的新槽并在整段内独占锁定，退出时挂 `read_event`。

    Args:
        config: 公开网络配置。
        card_table: 对齐的卡牌特征表。
        device: 驻留计算设备。
        source_model: 初始同步权重的学习者主网（纯 `V4Model` 或挂载 LoRA 的 `V4Model`）。
        initial_version: 初始公开策略版本号。
    """

    def __init__(
        self,
        config: V4ModelConfig,
        card_table: CardFeatureTable,
        device: torch.device,
        source_model: V4Model,
        *,
        initial_version: int = 0,
    ) -> None:
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self._lock = threading.Lock()
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            slot_a = V4Model(config, card_table).to(device).requires_grad_(False).eval()
            slot_b = V4Model(config, card_table).to(device).requires_grad_(False).eval()
        self._slots: tuple[V4Model, V4Model] = (slot_a, slot_b)
        self._public_param_keys = tuple(dict(slot_a.named_parameters()).keys())
        self._verify_privacy_isolation()

        self._active_idx: int = 0
        self._staged_idx: int | None = None
        self._in_use_idx: int | None = None
        self._versions: list[int] = [int(initial_version), int(initial_version)]
        self._ready_events: list[torch.cuda.Event | None] = [None, None]
        self._read_events: list[torch.cuda.Event | None] = [None, None]

        self._copy_public_weights(source_model, slot_a)
        self._copy_public_weights(source_model, slot_b)
        if device.type == "cuda":
            init_ev = torch.cuda.Event()
            init_ev.record(torch.cuda.current_stream(device))
            self._ready_events = [init_ev, init_ev]

    def _verify_privacy_isolation(self) -> None:
        forbidden_prefixes = ("critic", "private", "all_pass", "consequence", "delta_raw")
        for slot in self._slots:
            if any(p.requires_grad for p in slot.parameters()):
                raise AssertionError("DoubleBufferedPublicPolicy slot must not require gradients")
            for name, _ in slot.named_parameters():
                lowered = name.lower()
                if any(lowered.startswith(pref) for pref in forbidden_prefixes):
                    raise AssertionError(f"forbidden privileged parameter leaked into public buffer: {name}")

    @property
    def public_tensor_count(self) -> int:
        """返回单个推理缓冲槽持有的公开可学习张量总数（如 tiny=121，base=161）"""
        return len(self._public_param_keys)

    @property
    def active_version(self) -> int:
        """返回下次或当前 unroll 可见的公开策略版本号"""
        with self._lock:
            idx = self._staged_idx if self._staged_idx is not None else self._active_idx
            return self._versions[idx]

    @torch.no_grad()
    def _copy_public_weights(self, source_model: V4Model, target_slot: V4Model) -> None:
        if has_lora_adapters(source_model):
            merge_into_plain(source_model, target_slot)
            return
        src_params = dict(source_model.named_parameters())
        if tuple(src_params.keys()) != self._public_param_keys:
            raise ValueError("source_model parameter keys do not match public V4Model schema")
        for name, dst_p in target_slot.named_parameters():
            dst_p.copy_(src_params[name], non_blocking=self.device.type == "cuda")
        src_buffers = dict(source_model.named_buffers())
        for name, dst_b in target_slot.named_buffers():
            if name in src_buffers:
                dst_b.copy_(src_buffers[name], non_blocking=self.device.type == "cuda")

    @torch.no_grad()
    def publish_from_learner(
        self,
        learner_model: V4Model,
        policy_version: int,
        *,
        training_stream: torch.cuda.Stream | None = None,
    ) -> int:
        """在 `optimizer.step()` 后将最新公开权重写入非活跃双缓冲槽并记录就绪 CUDA Event

        Args:
            learner_model: 刚完成参数更新的训练主网。
            policy_version: 新公开策略版本号。
            training_stream: 执行参数更新与 D2D 拷贝的训练流。

        Returns:
            本次写入的目标缓冲槽下标（`0` 或 `1`）。

        Raises:
            RuntimeError: 目标写入槽仍被采样流锁定占用。
        """
        use_cuda = self.device.type == "cuda"
        eff_stream = (training_stream or torch.cuda.current_stream(self.device)) if use_cuda else None
        with self._lock:
            # 若采样流正在占用某一槽，必须写入另一槽；若空闲则写入 1 - _active_idx。
            busy = self._in_use_idx
            write_idx = (1 - busy) if busy is not None else (1 - self._active_idx)
            if write_idx == self._in_use_idx:
                raise RuntimeError("cannot overwrite double-buffer slot currently leased by Sampling Stream")
            prev_read_ev = self._read_events[write_idx]

            # 上次发布的槽可能尚未被采样线程领取。拷贝入队与版本、事件发布须共用同一把锁。
            if use_cuda and eff_stream is not None:
                with torch.cuda.stream(eff_stream):
                    if prev_read_ev is not None:
                        eff_stream.wait_event(prev_read_ev)
                    self._copy_public_weights(learner_model, self._slots[write_idx])
                    ready_ev = torch.cuda.Event()
                    ready_ev.record(eff_stream)
            else:
                self._copy_public_weights(learner_model, self._slots[write_idx])
                ready_ev = None

            self._versions[write_idx] = int(policy_version)
            self._ready_events[write_idx] = ready_ev
            self._staged_idx = write_idx
        return write_idx

    def acquire_for_unroll(
        self,
        *,
        sampling_stream: torch.cuda.Stream | None = None,
    ) -> tuple[int, V4Model, int]:
        """在 16 步 unroll 起点原子切换至最新已就绪槽并加锁借用整段

        Args:
            sampling_stream: 采样推理所在的独立 CUDA 流。

        Returns:
            `(slot_idx, frozen_public_model, policy_version)` 三元组。

        Raises:
            RuntimeError: 上一段 unroll 尚未归还缓冲槽锁。
        """
        with self._lock:
            if self._in_use_idx is not None:
                raise RuntimeError("previous unroll did not release DoubleBufferedPublicPolicy slot")
            if self._staged_idx is not None:
                self._active_idx = self._staged_idx
                self._staged_idx = None
            slot_idx = self._active_idx
            self._in_use_idx = slot_idx
            version = self._versions[slot_idx]
            ready_ev = self._ready_events[slot_idx]

        if self.device.type == "cuda" and ready_ev is not None:
            eff_stream = sampling_stream or torch.cuda.current_stream(self.device)
            eff_stream.wait_event(ready_ev)
        return slot_idx, self._slots[slot_idx], version

    def release_after_unroll(
        self,
        slot_idx: int,
        *,
        sampling_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """在 16 步 unroll 结束边界记录读完成 CUDA Event 并释放槽锁"""
        read_ev: torch.cuda.Event | None = None
        if self.device.type == "cuda":
            eff_stream = sampling_stream or torch.cuda.current_stream(self.device)
            read_ev = torch.cuda.Event()
            read_ev.record(eff_stream)
        with self._lock:
            if self._in_use_idx == slot_idx:
                self._in_use_idx = None
            if read_ev is not None:
                self._read_events[slot_idx] = read_ev


@dataclass
class SampledSegment:
    """由 `Sampling Stream` 完成采集并排入 Learner 消费队列的单个 `[T, B]` 段

    Attributes:
        target_commit: 绑定的目标 Learner 提交序号。
        policy_version: 采集该段时全程锁定的公开策略版本号。
        slot_idx: 使用的本地双缓冲槽下标。
        rollout: 完整 `[T, B]` 轨迹批次。
        stats: 随段暂存的对局统计、链上诊断与联赛结果。
        sampling_wall_ms: 采样线程执行该段耗费的墙钟毫秒数。
    """

    target_commit: int
    policy_version: int
    slot_idx: int
    rollout: RolloutBatch
    stats: dict[str, Any] = field(default_factory=dict)
    sampling_wall_ms: float = 0.0


class HomogeneousDualStreamRunner:
    """单进程双流同构有界异步（`max_lag <= 1`）采样–训练重叠执行器

    在每张 GPU 的单个进程内划分：
    - `Sampling Stream`（独立后台线程 + 独立 CUDA Stream + 本地 Rust 环境池 + `DoubleBufferedPublicPolicy`）；
    - `Training Stream`（主线程默认流 + 单遍 Learner 反传 + NCCL 梯度同步 + AdamW 更新）。

    支持 `max_lag = 1`（下一段采样与当前段反传并行重叠）及 `max_lag = 0`（同路径同步退化开关），
    并在写断点、插入同步在线 Exploiter 步或完赛停机前支持零残留干净排空。

    Args:
        device: 当前进程绑定的设备。
        double_buffer: 本地 HBM 公开推理权重双缓冲器。
        credit_controller: 显式版本信用硬锁控制器。
        collect_fn: 采样回调函数 `(frozen_public_model, policy_version, sampling_stream) -> (RolloutBatch, stats)`。
        fault_channel: 可选独立故障唤醒通道。
        rejection_ledger: 可选过期/异常拒绝分层账本。
        value_update_config: 可选的公开/特权价值更新超参透传配置，缺省使用默认 `Stage2ValueUpdateConfig()`。
    """

    def __init__(
        self,
        *,
        device: torch.device,
        double_buffer: DoubleBufferedPublicPolicy,
        credit_controller: VersionCreditController,
        collect_fn: Callable[[V4Model, int, torch.cuda.Stream | None], tuple[RolloutBatch, dict[str, Any]]],
        fault_channel: AsyncFaultChannel | None = None,
        rejection_ledger: RejectionLedger | None = None,
        value_update_config: Stage2ValueUpdateConfig | None = None,
    ) -> None:
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self.double_buffer = double_buffer
        self.credit_controller = credit_controller
        self._collect_fn = collect_fn
        self.fault_channel = fault_channel or AsyncFaultChannel()
        self.rejection_ledger = rejection_ledger or RejectionLedger()
        self.value_update_config = value_update_config or Stage2ValueUpdateConfig()
        self.sampling_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device) if device.type == "cuda" else None
        )
        self._cmd_queue: queue.Queue[int | None] = queue.Queue(maxsize=2)
        self._ready_queue: queue.Queue[SampledSegment] = queue.Queue(maxsize=2)
        self._pending_commits: set[int] = set()
        self._lock = threading.Lock()
        self._closed = False
        self._worker = threading.Thread(target=self._sampling_loop, name="v6-sampling-stream", daemon=True)
        self._worker.start()

    @property
    def in_flight_count(self) -> int:
        """返回已派发但尚未被 Learner 消费的采样段数量"""
        with self._lock:
            return len(self._pending_commits)

    def _sampling_loop(self) -> None:
        import time

        try:
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
        except BaseException as exc:  # noqa: BLE001
            self.fault_channel.trigger(exc, source="sampling_stream_init")
            return
        while True:
            try:
                cmd = self.fault_channel.get_with_fault_wakeup(self._cmd_queue)
            except AsyncPipelineFaultError:
                return
            if cmd is None:
                return
            target_commit = int(cmd)
            t0 = time.perf_counter()
            try:
                slot_idx, policy_model, policy_ver = self.double_buffer.acquire_for_unroll(
                    sampling_stream=self.sampling_stream
                )
                try:
                    if self.sampling_stream is not None:
                        with torch.cuda.stream(self.sampling_stream):
                            rollout, stats = self._collect_fn(policy_model, policy_ver, self.sampling_stream)
                        self.sampling_stream.synchronize()
                    else:
                        rollout, stats = self._collect_fn(policy_model, policy_ver, None)
                finally:
                    self.double_buffer.release_after_unroll(slot_idx, sampling_stream=self.sampling_stream)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                seg = SampledSegment(
                    target_commit=target_commit,
                    policy_version=policy_ver,
                    slot_idx=slot_idx,
                    rollout=rollout,
                    stats=stats,
                    sampling_wall_ms=elapsed_ms,
                )
                self.fault_channel.put_with_fault_wakeup(self._ready_queue, seg)
            except BaseException as exc:  # noqa: BLE001
                self.fault_channel.trigger(exc, source="sampling_stream")
                return

    def prefetch_for_commit(self, target_commit: int) -> CreditTicket:
        """按显式版本信用预发并异步启动 `target_commit` 的 16 步采样段"""
        self.fault_channel.check()
        with self._lock:
            if self._closed:
                raise RuntimeError("HomogeneousDualStreamRunner is already closed")
            if target_commit in self._pending_commits:
                raise ValueError(f"target_commit {target_commit} already prefetched")
            ticket = self.credit_controller.issue_credit(target_commit)
            self._pending_commits.add(int(target_commit))
        self.fault_channel.put_with_fault_wakeup(self._cmd_queue, int(target_commit))
        return ticket

    def has_prefetched(self, target_commit: int) -> bool:
        """判断指定提交号是否已处于后台预采队列中"""
        with self._lock:
            return int(target_commit) in self._pending_commits

    def consume_for_commit(self, target_commit: int) -> tuple[SampledSegment, int]:
        """阻塞等待指定提交号的采样段完成并核销版本信用票据

        Args:
            target_commit: 当前 Learner 步骤的目标提交号。

        Returns:
            `(sampled_segment, actual_lag)` 二元组。
        """
        if not self.has_prefetched(target_commit):
            self.prefetch_for_commit(target_commit)
        seg: SampledSegment = self.fault_channel.get_with_fault_wakeup(self._ready_queue)
        with self._lock:
            self._pending_commits.discard(seg.target_commit)
        if seg.target_commit != target_commit:
            err = RuntimeError(f"mismatched sampled segment commit: got {seg.target_commit}, expected {target_commit}")
            self.fault_channel.trigger(err, source="training_stream")
            raise err
        try:
            lag = self.credit_controller.verify_and_consume(target_commit, seg.policy_version)
        except StaleSegmentRejectedError as exc:
            lag_est = self.credit_controller.policy_version - seg.policy_version
            for meta in seg.stats.get("episode_audit_rows", ()):
                self.rejection_ledger.record(
                    reason="stale_lag",
                    role=str(meta.get("role", "self")),
                    deck_id=str(meta.get("deck_id", "unknown")),
                    steps=int(meta.get("steps", 0)),
                    snapshot_id=str(meta.get("snapshot_id", "self")),
                    lag=lag_est,
                )
            if not seg.stats.get("episode_audit_rows"):
                self.rejection_ledger.record(
                    reason="stale_lag",
                    role="batch",
                    deck_id="mixed",
                    steps=len(seg.rollout.steps),
                    snapshot_id="mixed",
                    lag=lag_est,
                )
            raise exc
        return seg, lag

    def runner_update_kwargs(self) -> dict[str, Any]:
        """返回需透传给 `run_chunked_rnad_update` 的公开/特权价值更新参数字典"""
        return self.value_update_config.runner_kwargs()

    def run_update(
        self,
        model: V4Model,
        reg_net: V4Model,
        critic: PrivilegedCritic,
        optimizer: torch.optim.Optimizer,
        rollout: RolloutBatch,
        **kwargs: Any,
    ) -> dict[str, float]:
        """将当前执行器持有的价值更新配置透传至 `run_chunked_rnad_update` 执行单步学习

        Args:
            model: 待更新的公开策略与价值网络。
            reg_net: 冻结参考网络。
            critic: 训练期特权评论家。
            optimizer: 优化器。
            rollout: 采样轨迹批次。
            **kwargs: 其余透传给 `run_chunked_rnad_update` 的参数（显式传入时优先生效）。

        Returns:
            `run_chunked_rnad_update` 返回的标量训练指标字典。
        """
        from tcg_ai.common.training.learner.stage2_runner import run_chunked_rnad_update

        merged = {**self.runner_update_kwargs(), **kwargs}
        return run_chunked_rnad_update(model, reg_net, critic, optimizer, rollout, device=self.device, **merged)

    def complete_step(
        self,
        target_commit: int,
        *,
        learner_model: V4Model,
        public_policy_updated: bool,
        training_stream: torch.cuda.Stream | None = None,
    ) -> int:
        """在 Learner 反传与优化器更新完成后推进版本信用并按需发布新公开权重至本地双缓冲"""
        new_version = self.credit_controller.complete_commit(
            target_commit,
            public_policy_updated=public_policy_updated,
        )
        if public_policy_updated:
            self.double_buffer.publish_from_learner(
                learner_model,
                new_version,
                training_stream=training_stream,
            )
        return new_version

    def close(self) -> None:
        """干净关闭后台采样流线程"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._cmd_queue.put_nowait(None)
        except queue.Full:
            pass
        self._worker.join(timeout=5.0)


# ============================================================================
# 多进程 NUMA / 物理核组硬隔离工具
# ============================================================================


def parse_cpu_core_list(spec: str) -> list[int]:
    """解析形如 `'4-12'` 或 `'4-8,10,12'` 的物理 CPU 核列表字符串

    Args:
        spec: 逗号分隔的单核或闭区间范围字符串。

    Returns:
        升序去重后的非负整数核编号列表。

    Raises:
        ValueError: 格式非法或区间起止倒置。
    """
    cores: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"invalid CPU core range {token!r}")
            cores.update(range(lo, hi + 1))
        else:
            val = int(token)
            if val < 0:
                raise ValueError(f"negative CPU core index {val}")
            cores.add(val)
    if not cores:
        raise ValueError(f"empty CPU core specification {spec!r}")
    return sorted(cores)


def apply_rank_cpu_affinity(per_rank_spec: str, local_rank: int) -> list[int]:
    """按分号分隔的逐进程核组规格（如 `'4-12;13-21'`）为当前 `local_rank` 绑定物理 CPU 核

    Args:
        per_rank_spec: 以 `';'` 或 `':'` 分隔的各进程核组列表；若仅有一组则所有进程共用该核组。
        local_rank: 当前节点内的进程本地序号。

    Returns:
        解析并应用（Linux 下调用 `os.sched_setaffinity`）后的核编号列表。

    Raises:
        ValueError: `local_rank` 超出核组段数或核组语法非法。
    """
    sep = ";" if ";" in per_rank_spec else ":"
    groups = [g.strip() for g in per_rank_spec.split(sep) if g.strip()]
    if not groups:
        raise ValueError("per_rank_spec must contain at least one core group")
    chosen = groups[0] if len(groups) == 1 else groups[local_rank] if 0 <= local_rank < len(groups) else None
    if chosen is None:
        raise ValueError(f"local_rank {local_rank} out of range for {len(groups)} CPU core groups: {per_rank_spec!r}")
    cores = parse_cpu_core_list(chosen)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cores))
    return cores
