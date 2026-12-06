"""PFSP League 对手抽样器与防背板赛事构筑配对调度"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class LeagueSnapshot:
    """League 历史对手池中的单个冻结检查点记录

    Attributes:
        snapshot_id: 唯一检查点标识。
        role: 角色标签（`main` 或 `exploiter`）。
        step: 冻结时的累计对局数。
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
    """面向 36 套赛事构筑自博弈的 PFSP 对手池（50% 自身 / 35% 难易加权历史 / 15% 克星）"""

    max_history: int = 80
    self_play_prob: float = 0.50
    history_prob: float = 0.35
    exploiter_prob: float = 0.15
    snapshots: list[LeagueSnapshot] = field(default_factory=list)

    def register(self, snap: LeagueSnapshot) -> None:
        """注册新冻结快照并在超出容量时淘汰最旧且已碾压的历史条目"""
        self.snapshots.append(snap)
        if len(self.snapshots) > self.max_history:
            main_snaps = [s for s in self.snapshots if s.role == "main"]
            if len(main_snaps) > 10:
                victim = max(main_snaps[:-5], key=lambda s: s.main_winrate)
                self.snapshots.remove(victim)

    def record_result(self, snapshot_id: str, main_won: bool, decay: float = 0.98) -> None:
        """以指数滑动窗口更新主战体对指定历史快照的胜率"""
        for snap in self.snapshots:
            if snap.snapshot_id == snapshot_id:
                snap.wins_against_main = snap.wins_against_main * decay + (1.0 if main_won else 0.0)
                snap.games_against_main = snap.games_against_main * decay + 1.0
                return

    def sample_opponent(self, rng: random.Random) -> str:
        """按 PFSP 分布抽样下一局对手标识（返回 `self` 或具体 `snapshot_id`）

        Args:
            rng: 确定性随机数发生器。

        Returns:
            对手标识符。
        """
        u = rng.random()
        if u < self.self_play_prob or not self.snapshots:
            return "self"

        exploiters = [s for s in self.snapshots if s.role == "exploiter"]
        if u >= self.self_play_prob + self.history_prob and exploiters:
            weights = [(1.0 - s.main_winrate) ** 2 + 0.05 for s in exploiters]
            return rng.choices(exploiters, weights=weights, k=1)[0].snapshot_id

        weights = [(1.0 - s.main_winrate) ** 2 + 0.05 for s in self.snapshots]
        return rng.choices(self.snapshots, weights=weights, k=1)[0].snapshot_id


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
