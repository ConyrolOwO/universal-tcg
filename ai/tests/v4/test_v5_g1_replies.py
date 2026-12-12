"""反制审计只在原计划偏离后切换策略，按真实提交逐步检查本回合结果。"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/v4"))

import v5_g1_replies as audit


def _path(verb):
    return [[0, verb, 0, 0], [0, 0, 0, 0]]


class _Turns:
    card_ids = []

    def __init__(self):
        self.actors = [0, 1, 1, 0, 0, 1]
        self.committed = []

    def observe(self):
        index = len(self.committed)
        return dict(
            frames=np.asarray([[self.actors[index], 7 + index]]),
            global_player=np.array([[1, 0], [0, 0]]),
            **{"global": np.asarray([[4 if index == 5 else 3]])},
        )

    def step(self, actions):
        self.committed.append(actions[0][1])
        return [None]


@pytest.mark.parametrize(
    ("cap", "hit", "expected"),
    [(10, 11, "adapted"), (10, None, "interrupted"), (3, None, "truncated")],
)
def test_adaptation_is_replanned_in_each_seat(monkeypatch, cap, hit, expected):
    """反制后先由对手选参再由己方行动，不可沿用旧参数。达标后继续至换回合。"""
    pool = _Turns()
    scopes = []

    def score(model, obs, seqs, masks):
        scopes.append(tuple(obs["frames"][0]))
        return np.log(np.array([0.1, 0.9])), 0.0

    def available(pool, obs):
        verb = [5, 6, 21, 10, 2][len(pool.committed)]
        return {"symbols": np.asarray(_path(1) + _path(verb)), "offsets": [0, 2, 4]}, None, {}

    monkeypatch.setattr(audit, "_reset", lambda *_: "hash")
    monkeypatch.setattr(audit, "_root_hash", lambda *_: "hash")
    monkeypatch.setattr(audit, "enumerate_actions", available)
    monkeypatch.setattr(audit, "score_frame", score)
    monkeypatch.setattr(audit, "is_solved", lambda _, obs, winner: bool(obs["frames"][0, 1] == hit))
    fixture = {"actor": 0, "turn": 3}
    row = audit._continue(pool, fixture, [_path(5), _path(1), _path(31)], "hash", None, cap=cap)
    assert row["divergence"] == 1 and row["result"] == expected
    assert scopes == [(1, 8), (1, 9), (0, 10), (0, 11)][: cap - 1]
    assert pool.committed == [_path(v) for v in [5, 6, 21, 10, 2][:cap]]
    assert row["stop"] == ("limit" if cap < 5 else "turn_changed")
    if expected == "adapted":
        assert row["first_hit"] == 3 and not row["played"][-1]["solved"]


def test_no_deviation_needs_actual_goal_and_truncation_is_separate():
    """未完成的计划不能冒充反制打断，截断不进入胜负分母。"""
    assert audit._classify(None, 4, "plan_finished") == "planned"
    assert audit._classify(2, 5, "terminal") == "adapted"
    assert audit._classify(2, None, "terminal") == "interrupted"
    assert audit._classify(2, None, "enumeration_limit") == "truncated"
    with pytest.raises(ValueError, match="未复现"):
        audit._classify(None, None, "plan_finished")
