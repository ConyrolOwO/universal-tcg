"""SSE 事件总线：按对局把状态、思考进度与分析结果推给订阅者。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Lock
from typing import Any

#: 单个订阅者的缓冲上限；超过后丢弃最旧事件，避免慢客户端拖垮服务。
QUEUE_SIZE = 64


@dataclass
class Subscriber:
    """一个 SSE 订阅者。

    Attributes:
        queue: 事件队列。
        viewer_seat: 观看席位。
        view_mode: 视图模式（仅席位）。
    """

    queue: Queue = field(default_factory=lambda: Queue(maxsize=QUEUE_SIZE))
    viewer_seat: int = 0
    view_mode: str = "seat"

    def put(self, event: str, data: Any) -> None:
        """放入一条事件。

        Args:
            event: 事件名。
            data: 事件数据。
        """
        item = (event, json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        try:
            self.queue.put_nowait(item)
        except Full:
            try:
                self.queue.get_nowait()
            except Empty:
                pass
            try:
                self.queue.put_nowait(item)
            except Full:
                pass

    def get(self, timeout: float) -> tuple[str, str] | None:
        """取一条事件。

        Args:
            timeout: 最长等待秒数。

        Returns:
            `(事件名, JSON 文本)`；超时返回 None。
        """
        try:
            return self.queue.get(timeout=timeout)
        except Empty:
            return None


class EventBus:
    """按对局维护订阅者列表的事件总线。"""

    def __init__(self) -> None:
        """构造总线。"""
        self._lock = Lock()
        self._subs: dict[str, list[Subscriber]] = {}

    def subscribe(self, match_id: str, viewer_seat: int, view_mode: str) -> Subscriber:
        """订阅对局事件。

        Args:
            match_id: 对局号。
            viewer_seat: 观看席位。
            view_mode: 视图模式。

        Returns:
            订阅者对象。
        """
        sub = Subscriber(viewer_seat=viewer_seat, view_mode=view_mode)
        with self._lock:
            self._subs.setdefault(match_id, []).append(sub)
        return sub

    def unsubscribe(self, match_id: str, sub: Subscriber) -> None:
        """取消订阅。

        Args:
            match_id: 对局号。
            sub: 订阅者对象。
        """
        with self._lock:
            items = self._subs.get(match_id)
            if items and sub in items:
                items.remove(sub)
            if items is not None and not items:
                self._subs.pop(match_id, None)

    def subscribers(self, match_id: str) -> list[Subscriber]:
        """返回对局的全部订阅者快照。

        Args:
            match_id: 对局号。

        Returns:
            订阅者列表。
        """
        with self._lock:
            return list(self._subs.get(match_id, []))

    def publish(self, match_id: str, event: str, data: Any) -> None:
        """向对局的全部订阅者广播一条事件。

        Args:
            match_id: 对局号。
            event: 事件名。
            data: 事件数据。
        """
        for sub in self.subscribers(match_id):
            sub.put(event, data)

    def close_match(self, match_id: str) -> None:
        """关闭对局：让全部订阅者结束。

        Args:
            match_id: 对局号。
        """
        with self._lock:
            subs = self._subs.pop(match_id, [])
        for sub in subs:
            sub.put("close", None)
