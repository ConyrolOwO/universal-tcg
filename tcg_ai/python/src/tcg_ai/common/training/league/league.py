"""PFSP League 对手抽样器与防背板赛事构筑配对调度"""

from __future__ import annotations

import math
import random
from collections import OrderedDict, deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any


def wilson_lower_bound(wins: float, games: int, z: float = 1.959964) -> float:
    """计算二项胜率的精确 Wilson 置信下界（默认 95% 双侧置信区间下界）

    Args:
        wins: 累计期望胜场（允许和局计 0.5）。
        games: 有效对局总数。
        z: 标准正态分位数，默认 `1.959964`（95% 置信度）。

    Returns:
        位于 `[0.0, 1.0]` 的 Wilson 置信下界；对局数为 0 时返回 `0.0`。
    """
    if games <= 0:
        return 0.0
    n = float(games)
    p = min(1.0, max(0.0, float(wins) / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - margin) / denom)


@dataclass
class LeagueSnapshot:
    """League 历史对手池中的单个冻结检查点记录

    Attributes:
        snapshot_id: 唯一检查点标识。
        role: 角色标签（`main` 或 `exploiter`）。
        step: 冻结时的训练步数。
        checkpoint_path: 权重文件路径。
        wins_against_main: 当前主战体对该快照的胜场数（滑动统计）。
        games_against_main: 当前主战体对该快照的总场数。
        pinned: 是否为不可淘汰的外部固定锚点。
        hole_patch_priority: 新毕业克星的补洞高优标志（主网胜率回升至 >= 0.5 后自动清除）。
        grad_winrate: 克星毕业时对静止靶的最终胜率（可剥削度代理指标）。
        forced_deck_id: 可选构筑克星（DE）锁定构筑标识；非空时抽到该对手强制其执此本命构筑。
        forced_deck_ids: 可选多构筑综合克星（Bundle DE）锁定的多套构筑清单；非空时每局从中均匀抽选一套。
    """

    snapshot_id: str
    role: str
    step: int
    checkpoint_path: str
    wins_against_main: float = 1.0
    games_against_main: float = 2.0
    pinned: bool = False
    hole_patch_priority: bool = False
    grad_winrate: float | None = None
    forced_deck_id: str | None = None
    forced_deck_ids: tuple[str, ...] | None = None

    def forced_deck_choices(self) -> tuple[str, ...]:
        """返回该快照锁定的全部本命构筑清单（单套或多套综合克星统一口径）"""
        if self.forced_deck_ids:
            return tuple(self.forced_deck_ids)
        if self.forced_deck_id:
            return (self.forced_deck_id,)
        return ()

    @property
    def main_winrate(self) -> float:
        """返回主战体对该快照的平滑胜率估计"""
        return self.wins_against_main / max(self.games_against_main, 1.0)


@dataclass
class PFSPLeague:
    """按角色抽样冻结对手并管理在线克星的重置周期

    Attributes:
        max_history: 主线历史池容量。
        self_play_prob: 使用当前主战体作为对手的概率。
        history_prob: 抽样历史主战体的概率。
        exploiter_prob: 抽样冻结克星的概率。
        snapshots: 已注册的主线和克星快照。
        max_exploiters: 冻结克星池容量。
        exploiter_reset_interval: 在线克星达到此训练步数后冻结并重置。
        exploiter_reset_winrate: 达到该胜率后可提前冻结。
        exploiter_min_games: 胜率触发重置所需的最少对局数。
        exploiter_steps: 在线克星本周期内的训练步数。
        exploiter_wins: 在线克星本周期内的期望胜场数。
        exploiter_games: 在线克星本周期内的有效对局数。
        exploiter_generation: 已冻结重置的周期数。
    """

    max_history: int = 80
    self_play_prob: float = 0.50
    history_prob: float = 0.35
    exploiter_prob: float = 0.15
    snapshots: list[LeagueSnapshot] = field(default_factory=list)
    draining_snapshots: list[LeagueSnapshot] = field(default_factory=list)
    max_draining: int = 32
    max_exploiters: int = 8
    exploiter_reset_interval: int = 100
    exploiter_reset_winrate: float = 0.65
    exploiter_min_games: int = 20
    exploiter_steps: int = 0
    exploiter_wins: float = 0.0
    exploiter_games: int = 0
    exploiter_generation: int = 0
    exploiter_eviction_mode: str = "fifo"
    exploiter_quality_gate: bool = False
    exploiter_window_size: int = 1024
    exploiter_min_eval_games: int = 1024
    exploiter_grad_winrate: float = 0.58
    hole_patch_prob: float = 0.0
    hole_patch_min_games: float = 32.0
    exploiter_recent_scores: deque[float] = field(default_factory=deque)
    _active_tickets: dict[str, set[tuple[int, int]]] = field(default_factory=dict, repr=False, compare=False)
    _committed_games: OrderedDict[tuple[int, int], None] = field(default_factory=OrderedDict, repr=False, compare=False)

    def __post_init__(self) -> None:
        probabilities = (self.self_play_prob, self.history_prob, self.exploiter_prob)
        if any(not 0 <= p <= 1 for p in probabilities) or not math.isclose(sum(probabilities), 1.0):
            raise ValueError("PFSP 三个分支的概率须非负且和为 1")
        if (
            min(
                self.max_history,
                self.max_exploiters,
                self.exploiter_reset_interval,
                self.exploiter_min_games,
                self.exploiter_window_size,
                self.exploiter_min_eval_games,
            )
            < 1
        ):
            raise ValueError("联赛容量、克星重置间隔、窗口与最小场数必须为正")
        if not 0.0 <= self.exploiter_reset_winrate <= 1.0 or not 0.0 <= self.exploiter_grad_winrate <= 1.0:
            raise ValueError("克星重置与毕业胜率必须在 [0, 1] 内")
        if self.exploiter_eviction_mode not in {"fifo", "strength"}:
            raise ValueError(f"未知的克星淘汰策略 {self.exploiter_eviction_mode!r}")
        if not 0.0 <= self.hole_patch_prob <= 1.0:
            raise ValueError("补洞保底概率必须在 [0, 1] 内")
        if self.exploiter_recent_scores.maxlen != self.exploiter_window_size:
            self.exploiter_recent_scores = deque(self.exploiter_recent_scores, maxlen=self.exploiter_window_size)

    def register(self, snap: LeagueSnapshot) -> None:
        """注册冻结快照，超出角色容量时将淘汰快照转入 `draining` 状态继续接收在途对局结果

        Args:
            snap: 待归入主线或克星池的唯一快照。

        Raises:
            ValueError: 角色无效或标识已经存在。
        """
        if snap.role not in {"main", "exploiter"}:
            raise ValueError(f"未知的联赛快照角色 {snap.role!r}")
        known_ids = {s.snapshot_id for s in (*self.snapshots, *self.draining_snapshots)}
        if snap.snapshot_id == "self" or snap.snapshot_id in known_ids:
            raise ValueError(f"重复或预留的联赛快照标识 {snap.snapshot_id!r}")
        self.snapshots.append(snap)
        role_pool = [s for s in self.snapshots if s.role == snap.role]
        evicted: LeagueSnapshot | None = None
        if snap.role == "exploiter":
            evictable = [s for s in role_pool if not s.pinned]
            if len(evictable) > self.max_exploiters:
                if self.exploiter_eviction_mode == "strength":
                    easy = [s for s in evictable if s.main_winrate > 0.60]
                    candidates = easy if easy else evictable
                    evicted = max(candidates, key=lambda s: (s.main_winrate, -s.step))
                else:
                    evicted = evictable[0]
        elif snap.role == "main" and len(role_pool) > self.max_history:
            older_snaps = [s for s in role_pool[: -min(self.max_history, 5)] if not s.pinned]
            if older_snaps:
                evicted = max(older_snaps, key=lambda s: s.main_winrate)
        if evicted is not None:
            self.snapshots.remove(evicted)
            self.draining_snapshots.append(evicted)
            self._prune_draining()

    def _prune_draining(self) -> None:
        while len(self.draining_snapshots) > self.max_draining:
            candidate = next(
                (s for s in self.draining_snapshots if not self._active_tickets.get(s.snapshot_id)),
                None,
            )
            if candidate is None:
                break
            self.draining_snapshots.remove(candidate)
            self._active_tickets.pop(candidate.snapshot_id, None)

    def acquire_ticket(self, snapshot_id: str, game_id: int, generation: int = 0) -> None:
        """在开局时登记某冻结快照的在途对局发票（供 `draining` 排空与迟到回写追踪）"""
        if snapshot_id == "self":
            return
        self._active_tickets.setdefault(snapshot_id, set()).add((int(game_id), int(generation)))

    def find_snapshot(self, snapshot_id: str, *, include_draining: bool = True) -> LeagueSnapshot | None:
        """按标识查找活跃池（及可选 `draining` 池）中的快照条目"""
        for snap in self.snapshots:
            if snap.snapshot_id == snapshot_id:
                return snap
        if include_draining:
            for snap in self.draining_snapshots:
                if snap.snapshot_id == snapshot_id:
                    return snap
        return None

    def record_result(
        self,
        snapshot_id: str,
        main_won: bool | float,
        decay: float = 0.98,
        *,
        game_id: int | None = None,
        generation: int = 0,
    ) -> bool:
        """以指数滑动窗口记录主战体对活跃或 `draining` 快照的结果，支持按 `(game_id, generation)` 去重

        Args:
            snapshot_id: 本局开局锁定的对手标识。
            main_won: 主战体的胜负布尔值或期望得分，规则和局为 0.5。
            decay: 滑动窗口的保留系数。
            game_id: 可选的全局唯一对局号；传入时自动拦截重复回写并释放对应在途票。
            generation: 采样器/Worker 世代号，隔离重连旧票。

        Returns:
            实际写入统计时返回 `True`；若为重复票或无对应快照条目则返回 `False`。
        """
        if game_id is not None:
            ticket = (int(game_id), int(generation))
            if ticket in self._committed_games:
                return False
            self._committed_games[ticket] = None
            while len(self._committed_games) > 65536:
                self._committed_games.popitem(last=False)
            in_flight = self._active_tickets.get(snapshot_id)
            if in_flight is not None:
                in_flight.discard(ticket)
                if not in_flight:
                    self._active_tickets.pop(snapshot_id, None)

        target = self.find_snapshot(snapshot_id, include_draining=True)
        if target is None:
            return False
        target.wins_against_main = target.wins_against_main * decay + float(main_won)
        target.games_against_main = target.games_against_main * decay + 1.0
        if (
            target.hole_patch_priority
            and target.games_against_main >= self.hole_patch_min_games
            and target.main_winrate >= 0.50
        ):
            target.hole_patch_priority = False
        self._prune_draining()
        return True

    def record_results_ordered(
        self,
        results: Iterable[tuple[int, int, str, bool | float]],
        *,
        decay: float = 0.98,
    ) -> int:
        """将一批乱序到达的 `(game_id, generation, snapshot_id, main_won)` 按确定发局序去重回写

        消除并发多池完赛顺序抖动对指数衰减胜率（如 0.98 衰减）的非确定性扰动。

        Args:
            results: `(game_id, generation, snapshot_id, main_won)` 四元组序列。
            decay: 滑动窗口保留系数。

        Returns:
            成功去重回写的有效局数。
        """
        ordered = sorted(results, key=lambda item: (int(item[0]), int(item[1]), str(item[2])))
        committed = 0
        for gid, gen, sid, won in ordered:
            if self.record_result(sid, won, decay=decay, game_id=int(gid), generation=int(gen)):
                committed += 1
        return committed

    def active_hole_patch_exploiters(self) -> list[LeagueSnapshot]:
        """返回当前仍处于补洞高优期（主网胜率尚未回升至 >= 0.5）的新毕业克星列表"""
        return [s for s in self.snapshots if s.role == "exploiter" and s.hole_patch_priority]

    def sample_role_opponent(self, role: str, rng: random.Random) -> LeagueSnapshot | None:
        """按 PFSP 权重从指定角色池中抽样单个冻结快照（支持新克星补洞保底）

        Args:
            role: 目标角色（`main` 或 `exploiter`）。
            rng: 确定性随机数发生器。

        Returns:
            被抽中的冻结快照；对应池为空时返回 `None`。
        """
        pool = [s for s in self.snapshots if s.role == role]
        if not pool:
            return None
        if role == "exploiter" and self.hole_patch_prob > 0.0 and self.exploiter_prob > 0.0:
            hp_pool = self.active_hole_patch_exploiters()
            if hp_pool:
                hp_share = min(1.0, self.hole_patch_prob / self.exploiter_prob)
                if rng.random() < hp_share:
                    hp_weights = [(1.0 - s.main_winrate) ** 2 + 0.05 for s in hp_pool]
                    return rng.choices(hp_pool, weights=hp_weights, k=1)[0]
        weights = [(1.0 - s.main_winrate) ** 2 + 0.05 for s in pool]
        return rng.choices(pool, weights=weights, k=1)[0]

    def sample_opponent(self, rng: random.Random) -> str:
        """按 PFSP 分布抽样下一局对手标识（返回 `self` 或具体 `snapshot_id`）

        Args:
            rng: 确定性随机数发生器。

        Returns:
            对手标识符。

        Notes:
            历史池为空时历史分支回退自身。克星池为空时克星分支先回退历史池，
            历史池也为空则使用自身。存在克星时历史分支仍只抽取主线历史。
        """
        u = rng.random()
        if u < self.self_play_prob:
            return "self"

        snap: LeagueSnapshot | None = None
        if u >= self.self_play_prob + self.history_prob:
            snap = self.sample_role_opponent("exploiter", rng)
        if snap is None:
            snap = self.sample_role_opponent("main", rng)
        return "self" if snap is None else snap.snapshot_id

    @property
    def exploiter_winrate(self) -> float:
        """返回在线克星本周期对主战体的胜率"""
        return self.exploiter_wins / max(self.exploiter_games, 1)

    @property
    def exploiter_window_games(self) -> int:
        """返回在线克星滑动评估窗口内的对局数"""
        return len(self.exploiter_recent_scores)

    @property
    def exploiter_window_winrate(self) -> float:
        """返回在线克星滑动评估窗口内的胜率"""
        if not self.exploiter_recent_scores:
            return 0.0
        return sum(self.exploiter_recent_scores) / float(len(self.exploiter_recent_scores))

    @property
    def exploiter_window_lb95(self) -> float:
        """返回在线克星滑动评估窗口胜率的 Wilson 95% 下界"""
        if not self.exploiter_recent_scores:
            return 0.0
        return wilson_lower_bound(sum(self.exploiter_recent_scores), len(self.exploiter_recent_scores))

    def record_exploiter_update(self, scores: list[float]) -> None:
        """累加在线克星的训练步数与对局统计（同时写入滑动窗口）

        Args:
            scores: 本步各 rank 完成的有效对局，按克星席位给出 0、0.5 或 1。
        """
        self.exploiter_steps += 1
        self.exploiter_wins += sum(scores)
        self.exploiter_games += len(scores)
        self.exploiter_recent_scores.extend(float(s) for s in scores)

    def exploiter_graduation_decision(self) -> str:
        """按质量门禁或旧步数规则判定在线克星当前周期的去留

        Returns:
            `'graduate_early'`（提前达标入池）、`'graduate_cap'`（到上限且显著强于靶入池）、
            `'discard'`（到上限但未显著超过 50%，直接丢弃不入池）或 `'continue'`。
        """
        if not self.exploiter_quality_gate:
            if (
                self.exploiter_games >= self.exploiter_min_games
                and self.exploiter_winrate >= self.exploiter_reset_winrate
            ):
                return "graduate_early"
            if self.exploiter_steps >= self.exploiter_reset_interval:
                return "graduate_cap"
            return "continue"

        w_games = self.exploiter_window_games
        w_wr = self.exploiter_window_winrate
        w_lb = self.exploiter_window_lb95
        if w_games >= self.exploiter_min_eval_games and w_wr >= self.exploiter_grad_winrate and w_lb > 0.50:
            return "graduate_early"
        if self.exploiter_steps >= self.exploiter_reset_interval:
            min_cap_games = min(256, self.exploiter_min_eval_games)
            if w_games >= min_cap_games and w_lb > 0.50:
                return "graduate_cap"
            return "discard"
        return "continue"

    def should_reset_exploiter(self) -> bool:
        """判断克星是否结束本训练周期（入池或丢弃）"""
        return self.exploiter_graduation_decision() != "continue"

    def reset_exploiter(self) -> None:
        """开启下一克星周期并清空在线克星统计与滑动窗口"""
        self.exploiter_generation += 1
        self.exploiter_steps = 0
        self.exploiter_wins = 0.0
        self.exploiter_games = 0
        self.exploiter_recent_scores.clear()

    def state_dict(self) -> dict[str, Any]:
        """返回可随训练断点序列化的完整联赛状态（含 `draining` 队列与克星窗口）"""
        return {
            "max_history": self.max_history,
            "self_play_prob": self.self_play_prob,
            "history_prob": self.history_prob,
            "exploiter_prob": self.exploiter_prob,
            "snapshots": [asdict(s) for s in self.snapshots],
            "draining_snapshots": [asdict(s) for s in self.draining_snapshots],
            "max_draining": self.max_draining,
            "max_exploiters": self.max_exploiters,
            "exploiter_reset_interval": self.exploiter_reset_interval,
            "exploiter_reset_winrate": self.exploiter_reset_winrate,
            "exploiter_min_games": self.exploiter_min_games,
            "exploiter_steps": self.exploiter_steps,
            "exploiter_wins": self.exploiter_wins,
            "exploiter_games": self.exploiter_games,
            "exploiter_generation": self.exploiter_generation,
            "exploiter_eviction_mode": self.exploiter_eviction_mode,
            "exploiter_quality_gate": self.exploiter_quality_gate,
            "exploiter_window_size": self.exploiter_window_size,
            "exploiter_min_eval_games": self.exploiter_min_eval_games,
            "exploiter_grad_winrate": self.exploiter_grad_winrate,
            "hole_patch_prob": self.hole_patch_prob,
            "hole_patch_min_games": self.hole_patch_min_games,
            "exploiter_recent_scores": list(self.exploiter_recent_scores),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """恢复角色池、`draining` 队列、滑动胜率、超参和在线克星统计

        Args:
            state: `state_dict()` 返回的联赛状态（向后兼容不含新字段的旧断点）。
        """

        def _load_snap(raw: dict[str, Any]) -> LeagueSnapshot:
            data = dict(raw)
            raw_ids = data.get("forced_deck_ids")
            if raw_ids is not None:
                norm = tuple(str(x).strip() for x in raw_ids if str(x).strip())
                data["forced_deck_ids"] = norm or None
            return LeagueSnapshot(**data)

        win_size = int(state.get("exploiter_window_size", 1024))
        league = PFSPLeague(
            max_history=int(state["max_history"]),
            self_play_prob=float(state["self_play_prob"]),
            history_prob=float(state["history_prob"]),
            exploiter_prob=float(state["exploiter_prob"]),
            snapshots=[_load_snap(snap) for snap in state.get("snapshots", [])],
            draining_snapshots=[_load_snap(snap) for snap in state.get("draining_snapshots", [])],
            max_draining=int(state.get("max_draining", 32)),
            max_exploiters=int(state["max_exploiters"]),
            exploiter_reset_interval=int(state["exploiter_reset_interval"]),
            exploiter_reset_winrate=float(state["exploiter_reset_winrate"]),
            exploiter_min_games=int(state["exploiter_min_games"]),
            exploiter_steps=int(state["exploiter_steps"]),
            exploiter_wins=float(state["exploiter_wins"]),
            exploiter_games=int(state["exploiter_games"]),
            exploiter_generation=int(state["exploiter_generation"]),
            exploiter_eviction_mode=str(state.get("exploiter_eviction_mode", "fifo")),
            exploiter_quality_gate=bool(state.get("exploiter_quality_gate", False)),
            exploiter_window_size=win_size,
            exploiter_min_eval_games=int(state.get("exploiter_min_eval_games", 1024)),
            exploiter_grad_winrate=float(state.get("exploiter_grad_winrate", 0.58)),
            hole_patch_prob=float(state.get("hole_patch_prob", 0.0)),
            hole_patch_min_games=float(state.get("hole_patch_min_games", 32.0)),
            exploiter_recent_scores=deque(
                (float(x) for x in state.get("exploiter_recent_scores", ())),
                maxlen=win_size,
            ),
        )
        self.max_history = league.max_history
        self.self_play_prob = league.self_play_prob
        self.history_prob = league.history_prob
        self.exploiter_prob = league.exploiter_prob
        self.snapshots = league.snapshots
        self.draining_snapshots = league.draining_snapshots
        self.max_draining = league.max_draining
        self.max_exploiters = league.max_exploiters
        self.exploiter_reset_interval = league.exploiter_reset_interval
        self.exploiter_reset_winrate = league.exploiter_reset_winrate
        self.exploiter_min_games = league.exploiter_min_games
        self.exploiter_steps = league.exploiter_steps
        self.exploiter_wins = league.exploiter_wins
        self.exploiter_games = league.exploiter_games
        self.exploiter_generation = league.exploiter_generation
        self.exploiter_eviction_mode = league.exploiter_eviction_mode
        self.exploiter_quality_gate = league.exploiter_quality_gate
        self.exploiter_window_size = league.exploiter_window_size
        self.exploiter_min_eval_games = league.exploiter_min_eval_games
        self.exploiter_grad_winrate = league.exploiter_grad_winrate
        self.hole_patch_prob = league.hole_patch_prob
        self.hole_patch_min_games = league.hole_patch_min_games
        self.exploiter_recent_scores = league.exploiter_recent_scores
        self._active_tickets.clear()
        self._committed_games.clear()


def sample_balanced_matchups(
    num_envs: int,
    num_decks: int,
    base_seed: int,
    rng: random.Random,
) -> list[tuple[int, int, int]]:
    """生成先后手与 36 套构筑均衡覆盖的 `(deck_a, deck_b, seed)` 批量对阵列表

    Args:
        num_envs: 并发环境槽位数。
        num_decks: 可用赛事构筑总数（默认 36）。
        base_seed: 本轮基准随机种子。
        rng: 确定性随机数发生器。

    Returns:
        长度为 `num_envs` 的对阵三元组列表。
    """
    matchups: list[tuple[int, int, int]] = []
    for idx in range(num_envs):
        deck_a = rng.randrange(num_decks)
        deck_b = rng.randrange(num_decks)
        matchups.append((deck_a, deck_b, base_seed + idx))
    return matchups
