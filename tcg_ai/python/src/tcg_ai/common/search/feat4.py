"""使用公开策略逐波驱动原生 feat4 树搜索"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tcg_ai.common.inference.policy import evaluate_mcts_wave


class TransitionSearchUnavailable(RuntimeError):
    """原生搜索未能提供已启用的公开过渡特征"""


class EmptySearchWave(RuntimeError):
    """原生搜索尚未完成却无法产生下一波待评节点"""


def run_search(
    model: Any,
    search: Any,
    *,
    stable_beam: bool = True,
    buffers: Any = None,
    cache: Any = None,
    root_reply: Callable[[dict], list[tuple] | None] | None = None,
    check_cancel: Callable[[], None] | None = None,
) -> tuple[list[dict], bool, bool]:
    """在调用者的推理精度上下文内评估同一个搜索请求

    Args:
        model: 冻结的公开策略。
        search: 已构造的原生批搜索。
        stable_beam: 是否对加宽和保护路径使用固定分块。
        buffers: 仅当前推理线程复用的传输缓冲。
        cache: 仅适用于不含过渡特征的波缓存。
        root_reply: 仅首波调用，输入与已评分根不同须返回 None。
        check_cancel: 每波前与送回结果前均执行的取消检查。

    Returns:
        每个槽的投票结果、是否命中已评分根、首根是否使用重排输入。

    Raises:
        EmptySearchWave: 原生搜索未完成却没有待评叶节点。
        TransitionSearchUnavailable: 需要重排的模型未获得过渡特征。
        ValueError: 搜索协议或评分无效。
    """
    use_transition = bool(model.config.transition_dim)
    if use_transition and cache is not None:
        raise ValueError("重排特征不允许使用普通波缓存")
    first_wave = True
    root_reused = root_transition = False
    while not search.is_done():
        if check_cancel is not None:
            check_cancel()
        wave = search.observe_leaves()
        if not wave["rows"]:
            if not search.is_done():
                raise EmptySearchWave("搜索请求没有可评估的叶节点")
            break
        if use_transition and ("transition_feat" not in wave or "trans_valid" not in wave):
            raise TransitionSearchUnavailable("搜索内核未提供重排特征，保留模型策略")
        replies = None
        if first_wave:
            first_wave = False
            root_transition = bool(use_transition and wave["rows"][0][2] == "enumerate" and wave["trans_valid"][0])
            if root_reply is not None:
                replies = root_reply(wave)
                root_reused = replies is not None
        try:
            if replies is None:
                if cache is None:
                    replies = evaluate_mcts_wave(model, search, wave, stable_beam=stable_beam, buffers=buffers)
                else:
                    replies = cache.evaluate(model, search, wave)
        except ValueError as exc:
            if str(exc) != "search deadline reached" or not search.is_done():
                raise
            break
        if check_cancel is not None:
            check_cancel()
        search.apply_leaf_evaluations(replies)
    return search.finish(), root_reused, root_transition
