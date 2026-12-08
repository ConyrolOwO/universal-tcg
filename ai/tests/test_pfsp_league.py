"""PFSP 角色分支、空池回退与联赛断点回归"""

from __future__ import annotations

import json
import random
from collections import Counter

import pytest

from tcg_ai.training.league import LeagueSnapshot, PFSPLeague


def _snapshot(name: str, role: str) -> LeagueSnapshot:
    return LeagueSnapshot(name, role, 1, f"{name}.inference.safetensors")


class _FixedBranch(random.Random):
    def __init__(self, value: float) -> None:
        super().__init__(0)
        self.value = value
        self.offered: list[str] = []
        self.weights: list[float] = []

    def random(self) -> float:
        return self.value

    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        self.offered = [snapshot.snapshot_id for snapshot in population]
        self.weights = list(weights or [])
        return population[:k]


def test_pfsp_role_probabilities_and_weights() -> None:
    """十万次抽样核验分角色比例和 PFSP 平滑权重"""
    league = PFSPLeague()
    for role in ("main", "exploiter"):
        for offset in range(3):
            league.register(_snapshot(f"{role}_{offset}", role))
    for _ in range(15):
        league.record_result("main_0", True)
        league.record_result("main_1", False)
    rng = random.Random(314159)
    roles = {snap.snapshot_id: snap.role for snap in league.snapshots}
    roles["self"] = "self"
    counts = Counter(roles[league.sample_opponent(rng)] for _ in range(100_000))
    for role, probability in (("self", 0.5), ("main", 0.35), ("exploiter", 0.15)):
        assert abs(counts[role] / 100_000 - probability) < 0.005
    forced = _FixedBranch(0.6)
    assert league.sample_opponent(forced) == "main_0"
    assert forced.offered == ["main_0", "main_1", "main_2"]
    main_snaps = [snap for snap in league.snapshots if snap.role == "main"]
    assert forced.weights == pytest.approx([(1 - snap.main_winrate) ** 2 + 0.05 for snap in main_snaps])
    forced = _FixedBranch(0.95)
    assert league.sample_opponent(forced) == "exploiter_0"
    assert forced.offered == ["exploiter_0", "exploiter_1", "exploiter_2"]


def test_pfsp_cold_start_fallbacks() -> None:
    """主线及克星池分别为空时核验确定性回退"""
    league = PFSPLeague()
    assert league.sample_opponent(_FixedBranch(0.60)) == "self"
    assert league.sample_opponent(_FixedBranch(0.99)) == "self"
    league.register(_snapshot("e", "exploiter"))
    assert league.sample_opponent(_FixedBranch(0.60)) == "self"
    assert league.sample_opponent(_FixedBranch(0.99)) == "e"

    league = PFSPLeague()
    league.register(_snapshot("m", "main"))
    assert league.sample_opponent(_FixedBranch(0.51)) == "m"
    assert league.sample_opponent(_FixedBranch(0.99)) == "m"
    assert league.sample_opponent(_FixedBranch(0.1)) == "self"


def test_pfsp_checkpoint_restores_exploiter_stats_and_sampling() -> None:
    """JSON 断点还原滑动统计、角色容量及克星周期"""
    league = PFSPLeague(
        max_history=2,
        max_exploiters=1,
        exploiter_min_games=2,
        exploiter_reset_interval=2,
        exploiter_reset_winrate=0.8,
    )
    for name in ("a", "b", "c"):
        league.register(_snapshot(name, "main"))
    assert [snapshot.snapshot_id for snapshot in league.snapshots] == ["b", "c"]
    league.register(_snapshot("e1", "exploiter"))
    league.register(_snapshot("e2", "exploiter"))
    assert [snapshot.snapshot_id for snapshot in league.snapshots] == ["b", "c", "e2"]
    league.record_result("b", 0.5)
    league.record_result("c", True)
    league.record_result("e2", False)
    league.record_exploiter_update([0.5])
    assert not league.should_reset_exploiter()

    restored = PFSPLeague()
    restored.load_state_dict(json.loads(json.dumps(league.state_dict())))
    assert restored.state_dict() == league.state_dict()
    assert restored.exploiter_winrate == 0.5
    expected_rng, restored_rng = random.Random(71), random.Random(71)
    assert [restored.sample_opponent(restored_rng) for _ in range(50)] == [
        league.sample_opponent(expected_rng) for _ in range(50)
    ]
    restored.record_exploiter_update([])
    assert restored.should_reset_exploiter()
    restored.reset_exploiter()
    assert restored.exploiter_generation == 1 and restored.exploiter_steps == 0
    assert restored.exploiter_games == 0 and restored.exploiter_winrate == 0.0
    restored.record_exploiter_update([1.0, 1.0])
    assert restored.exploiter_steps == 1 and restored.should_reset_exploiter()
