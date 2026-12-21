"""非阻塞作业队列。

AI 思考（尤其是 0.5–2 秒的 MCTS）不能占用 HTTP 线程：命令接口只负责入队并立即
返回作业号，真正的计算在线程池里跑，结果通过 SSE 推送。
"""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Event, Lock
from typing import Any

#: 作业状态取值。
QUEUED = "queued"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
CANCELLED = "cancelled"


class JobCancelled(RuntimeError):
    """作业被取消。"""


class CancelToken:
    """协作式取消令牌。"""

    def __init__(self) -> None:
        """构造令牌。"""
        self._event = Event()

    def cancel(self) -> None:
        """请求取消。"""
        self._event.set()

    @property
    def cancelled(self) -> bool:
        """是否已请求取消。"""
        return self._event.is_set()

    def check(self) -> None:
        """若已取消则抛出。

        Raises:
            JobCancelled: 已请求取消。
        """
        if self._event.is_set():
            raise JobCancelled("作业已取消")

    def wait(self, seconds: float) -> bool:
        """可被取消打断的等待。

        Args:
            seconds: 最长等待秒数。

        Returns:
            是否在等待期间被取消。
        """
        return self._event.wait(max(0.0, seconds))


@dataclass
class Job:
    """一个后台作业。

    Attributes:
        id: 作业号。
        kind: 作业类型（`ai` / `analyze` / `video`）。
        match_id: 所属对局。
        status: 当前状态。
        result: 成功时的结果。
        progress: 可选的进度字典（供长耗时作业汇报阶段与完成度）。
        error: 失败时的错误文本。
        created_at: 创建时间戳。
        started_at: 开始时间戳。
        finished_at: 结束时间戳。
    """

    id: str
    kind: str
    match_id: str | None = None
    status: str = QUEUED
    result: Any = None
    progress: dict[str, Any] | None = None
    error: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    token: CancelToken = field(default_factory=CancelToken)

    def to_json(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的字典。

        Returns:
            作业描述（不含取消令牌）。
        """
        payload: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "match_id": self.match_id,
            "status": self.status,
            "error": "作业执行失败，请检查已配置的模型或导出工具" if self.error else "",
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }
        if self.progress is not None:
            payload["progress"] = self.progress
        if self.status == SUCCEEDED and isinstance(self.result, dict):
            payload["result"] = self.result
        return payload


class JobRunner:
    """线程池作业队列。"""

    def __init__(self, max_workers: int = 2) -> None:
        """构造队列。

        Args:
            max_workers: 并发作业数。
        """
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="workbench-job")
        self._jobs: dict[str, Job] = {}
        self._lock = Lock()

    def submit(
        self,
        fn: Callable[[CancelToken], Any],
        *,
        kind: str,
        match_id: str | None = None,
        on_done: Callable[[Job], None] | None = None,
    ) -> Job:
        """提交一个作业。

        Args:
            fn: 接收取消令牌的可调用对象。
            kind: 作业类型。
            match_id: 所属对局。
            on_done: 结束回调（无论成败都会调用）。

        Returns:
            作业对象。
        """
        job = Job(id=secrets.token_urlsafe(9), kind=kind, match_id=match_id)
        with self._lock:
            self._jobs[job.id] = job
        self._executor.submit(self._run, job, fn, on_done)
        return job

    def _run(
        self,
        job: Job,
        fn: Callable[[CancelToken], Any],
        on_done: Callable[[Job], None] | None,
    ) -> None:
        """执行作业并记录结果。"""
        job.started_at = time.time()
        job.status = RUNNING
        try:
            job.result = fn(job.token)
            job.status = CANCELLED if job.token.cancelled else SUCCEEDED
        except JobCancelled as exc:
            job.status = CANCELLED
            job.error = str(exc)
        except Exception as exc:  # 作业失败不能影响服务进程
            logging.getLogger(__name__).exception("后台作业失败")
            job.status = FAILED
            job.error = str(exc)
        finally:
            job.finished_at = time.time()
            if on_done is not None:
                try:
                    on_done(job)
                except Exception:  # 回调异常不应再影响队列
                    logging.getLogger(__name__).exception("后台回调失败")

    def cancel(self, job_id: str) -> bool:
        """请求取消作业。

        Args:
            job_id: 作业号。

        Returns:
            作业是否存在。
        """
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return False
        job.token.cancel()
        return True

    def get(self, job_id: str) -> Job | None:
        """按号取作业。

        Args:
            job_id: 作业号。

        Returns:
            作业对象；不存在时为 None。
        """
        with self._lock:
            return self._jobs.get(job_id)

    def is_active(self, job_id: str | None) -> bool:
        """判断作业是否仍在排队或运行。

        Args:
            job_id: 作业号，可为空。

        Returns:
            是否仍在进行。
        """
        if not job_id:
            return False
        job = self.get(job_id)
        return job is not None and job.status in (QUEUED, RUNNING)

    def shutdown(self) -> None:
        """关闭线程池。"""
        self._executor.shutdown(wait=False, cancel_futures=True)
