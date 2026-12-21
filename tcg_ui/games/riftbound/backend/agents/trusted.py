"""仅用于同步本机原生推理的私有输入和回调"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..engine.actions import Action
from ..engine.session import EngineOptions, EngineSession


@dataclass(frozen=True, repr=False)
class TrustedPosition:
    """只供原生教师和 M1 镜像同步的本机局面，禁止传给客户端或普通 AI

    Attributes:
        deck_indices: 双方卡组下标。
        seed: 随机种子。
        first_seat: 先手席位。
        options: 引擎构造开关。
        history: 完整动作历史。
        step: 当前步数。
        acting_seat: 当前行动席位。
        session: 本机权威会话句柄。
    """

    deck_indices: tuple[int, int]
    seed: int
    first_seat: int
    options: EngineOptions
    history: tuple[Action, ...]
    step: int
    acting_seat: int
    session: EngineSession | None = None


@dataclass(frozen=True)
class TrustedChooseOptions:
    """本机搜索使用的随机数与回调，不经过普通 AI 协议。

    Attributes:
        seed: 搜索随机种子。
        top_k: 分析返回的候选数量。
        on_hand: 向教练提交仅含公开数据的读牌快照。
        check_cancel: 作业取消时中断当前计算的回调。
    """

    seed: int = 0
    top_k: int = 8
    on_hand: Callable[[Any], None] | None = None
    check_cancel: Callable[[], None] | None = None
