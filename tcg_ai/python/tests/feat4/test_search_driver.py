"""隔离验证公开逐波推理与原生搜索调度，无需模型文件或游戏宿主"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tcg_ai.common.search import feat4


class _Search:
    def __init__(self, waves):
        self.waves = iter(waves)
        self.received = []
        self.done = False

    def is_done(self):
        return self.done

    def observe_leaves(self):
        wave = next(self.waves, None)
        if wave is None:
            self.done = True
            return {"rows": []}
        return wave

    def apply_leaf_evaluations(self, replies):
        self.received.append(replies)

    def finish(self):
        return [{"completed_sims": len(self.received)}]


def _model(transition=28):
    return SimpleNamespace(config=SimpleNamespace(transition_dim=transition))


def _wave():
    return {"rows": [(0, 42, "enumerate")], "transition_feat": [1], "trans_valid": [True]}


def test_reuse_is_limited_to_the_first_request(monkeypatch):
    """同一请求重现时也只允许首波复用，后续逐波调用公开评分"""
    waves = [_wave(), _wave()]
    search = _Search(waves)
    called = []
    checks = []

    def score(model, engine, wave, **kwargs):
        assert engine is search and kwargs["stable_beam"]
        called.append(wave)
        return [("score",)]

    monkeypatch.setattr(feat4, "evaluate_mcts_wave", score)
    rows, reused, reranked = feat4.run_search(
        _model(), search, root_reply=lambda wave: [("root",)], check_cancel=lambda: checks.append(True)
    )
    assert rows == [{"completed_sims": 2}] and reused and reranked
    assert len(called) == 1 and called[0] is waves[1]
    assert search.received == [[("root",)], [("score",)]]
    assert len(checks) == 5


def test_reject_incomplete_transition_and_empty_live_wave():
    """不允许缺少重排输入或仍在搜索却没有可评节点"""
    with pytest.raises(feat4.TransitionSearchUnavailable):
        feat4.run_search(_model(), _Search([{"rows": [(0, 42, "enumerate")]}]))
    with pytest.raises(feat4.EmptySearchWave):
        feat4.run_search(_model(), _Search([{"rows": []}]))
    with pytest.raises(ValueError, match="缓存"):
        feat4.run_search(_model(), _Search([]), cache=object())


def test_cancellation_prevents_writeback():
    """评分结束与提交之间收到的取消不会污染原生搜索"""
    search = _Search([_wave()])
    checks = iter([False, True])

    def cancel():
        if next(checks):
            raise InterruptedError

    with pytest.raises(InterruptedError):
        feat4.run_search(_model(), search, root_reply=lambda wave: [("root",)], check_cancel=cancel)
    assert not search.received


@pytest.mark.parametrize("done", [False, True])
def test_deadline_is_only_handled_for_finished_requests(done):
    """仅已到期且本地已终止的搜索保留结果"""
    search = _Search([_wave()])

    def expire(model, engine, wave):
        engine.done = done
        raise ValueError("search deadline reached")

    cache = SimpleNamespace(evaluate=expire)
    if done:
        rows, reused, reranked = feat4.run_search(_model(0), search, cache=cache)
        assert rows == [{"completed_sims": 0}] and not reused and not reranked
    else:
        with pytest.raises(ValueError, match="deadline"):
            feat4.run_search(_model(0), search, cache=cache)
