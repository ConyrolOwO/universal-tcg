"""作业队列：成功、失败与取消。"""

from __future__ import annotations

import threading

from ..backend.runtime.jobs import CANCELLED, FAILED, SUCCEEDED, JobRunner


def test_success() -> None:
    """作业成功时记录结果。"""
    runner = JobRunner(max_workers=2)
    done = threading.Event()
    job = runner.submit(lambda token: 42, kind="test", on_done=lambda item: done.set())
    assert done.wait(5)
    assert job.status == SUCCEEDED
    assert job.result == 42
    runner.shutdown()


def test_failure_is_contained() -> None:
    """作业异常不会影响队列。"""
    runner = JobRunner(max_workers=1)
    done = threading.Event()

    def boom(token):
        raise RuntimeError("炸了")

    job = runner.submit(boom, kind="test", on_done=lambda item: done.set())
    assert done.wait(5)
    assert job.status == FAILED
    assert "炸了" in job.error
    runner.shutdown()


def test_cancel_running_job() -> None:
    """取消后协作式退出。"""
    runner = JobRunner(max_workers=1)
    started = threading.Event()
    done = threading.Event()

    def slow(token):
        started.set()
        token.wait(5)
        return "never"

    job = runner.submit(slow, kind="test", on_done=lambda item: done.set())
    assert started.wait(5)
    assert runner.cancel(job.id) is True
    assert done.wait(5)
    assert job.status == CANCELLED
    assert runner.is_active(job.id) is False
    runner.shutdown()


def test_cancel_unknown_job() -> None:
    """取消不存在的作业返回 False。"""
    runner = JobRunner(max_workers=1)
    assert runner.cancel("nope") is False
    assert runner.is_active(None) is False
    runner.shutdown()
