"""PFSP League 对手抽样器与防背板赛事构筑配对调度"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field, fields
from typing import Any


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
    """

    snapshot_id: str
    role: str
    step: int
    checkpoint_path: str
    wins_against_main: float = 1.0
    games_against_main: float = 2.0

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
    max_exploiters: int = 8
    exploiter_reset_interval: int = 100
    exploiter_reset_winrate: float = 0.65
    exploiter_min_games: int = 20
    exploiter_steps: int = 0
    exploiter_wins: float = 0.0
    exploiter_games: int = 0
    exploiter_generation: int = 0

    def __post_init__(self) -> None:
        probabilities = (self.self_play_prob, self.history_prob, self.exploiter_prob)
        if any(not 0 <= p <= 1 for p in probabilities) or not math.isclose(sum(probabilities), 1.0):
            raise ValueError("PFSP 三个分支的概率须非负且和为 1")
        if min(self.max_history, self.max_exploiters, self.exploiter_reset_interval, self.exploiter_min_games) < 1:
            raise ValueError("联赛容量、克星重置间隔和最小场数必须为正")
        if not 0.0 <= self.exploiter_reset_winrate <= 1.0:
            raise ValueError("克星重置胜率必须在 [0, 1] 内")

    def register(self, snap: LeagueSnapshot) -> None:
        """注册冻结快照并在超出角色容量时淘汰旧快照

        Args:
            snap: 待归入主线或克星池的唯一快照。

        Raises:
            ValueError: 角色无效或标识已经存在。
        """
        if snap.role not in {"main", "exploiter"}:
            raise ValueError(f"未知的联赛快照角色 {snap.role!r}")
        if snap.snapshot_id == "self" or any(known.snapshot_id == snap.snapshot_id for known in self.snapshots):
            raise ValueError(f"重复或预留的联赛快照标识 {snap.snapshot_id!r}")
        self.snapshots.append(snap)
        role_pool = [s for s in self.snapshots if s.role == snap.role]
        if snap.role == "exploiter" and len(role_pool) > self.max_exploiters:
            self.snapshots.remove(role_pool[0])
        elif snap.role == "main" and len(role_pool) > self.max_history:
            older_snaps = role_pool[: -min(self.max_history, 5)]
            self.snapshots.remove(max(older_snaps, key=lambda s: s.main_winrate))

    def record_result(self, snapshot_id: str, main_won: bool | float, decay: float = 0.98) -> None:
        """以指数滑动窗口记录主战体对冻结快照的结果

        Args:
            snapshot_id: 本局开局锁定的对手标识。当前自身或已退池的对手可无条目。
            main_won: 主战体的胜负布尔值或期望得分，规则和局为 0.5。
            decay: 滑动窗口的保留系数。
        """
        for snap in self.snapshots:
            if snap.snapshot_id == snapshot_id:
                snap.wins_against_main = snap.wins_against_main * decay + float(main_won)
                snap.games_against_main = snap.games_against_main * decay + 1.0
                return

    def sample_role_opponent(self, role: str, rng: random.Random) -> LeagueSnapshot | None:
        """按 PFSP 权重从指定角色池中抽样单个冻结快照

        Args:
            role: 目标角色（`main` 或 `exploiter`）。
            rng: 确定性随机数发生器。

        Returns:
            被抽中的冻结快照；对应池为空时返回 `None`。
        """
        pool = [s for s in self.snapshots if s.role == role]
        if not pool:
            return None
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

    def record_exploiter_update(self, scores: list[float]) -> None:
        """累加在线克星的训练步数与对局统计

        Args:
            scores: 本步各 rank 完成的有效对局，按克星席位给出 0、0.5 或 1。
        """
        self.exploiter_steps += 1
        self.exploiter_wins += sum(scores)
        self.exploiter_games += len(scores)

    def should_reset_exploiter(self) -> bool:
        """判断克星是否达到训练步数上限或提前冻结胜率"""
        return self.exploiter_steps >= self.exploiter_reset_interval or (
            self.exploiter_games >= self.exploiter_min_games and self.exploiter_winrate >= self.exploiter_reset_winrate
        )

    def reset_exploiter(self) -> None:
        """开启下一克星周期并清空在线克星统计"""
        self.exploiter_generation += 1
        self.exploiter_steps = 0
        self.exploiter_wins = 0.0
        self.exploiter_games = 0

    def state_dict(self) -> dict[str, Any]:
        """返回可随训练断点序列化的完整联赛状态"""
        return asdict(self)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """恢复角色池、滑动胜率、超参和在线克星统计

        Args:
            state: `state_dict()` 返回的联赛状态。
        """
        league = PFSPLeague(**{**state, "snapshots": [LeagueSnapshot(**snap) for snap in state["snapshots"]]})
        for descriptor in fields(self):
            setattr(self, descriptor.name, getattr(league, descriptor.name))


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
