"""Stage 2 主训的有界张量编译路径。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Generic, ParamSpec, TypeVar

import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from tcg_ai.v4.batch import WorldBatch
    from tcg_ai.v4.encoder import EncodedWorld
    from tcg_ai.v4.model import V4Model


COMPILE_SCOPES = ("none", "encoder", "learner", "all")
_LOG = logging.getLogger(__name__)
_Args = ParamSpec("_Args")
_Result = TypeVar("_Result")


class _CompileBounded(Generic[_Args, _Result]):
    """按唯一编译图增量封顶的编译包装器，覆盖有无有序边等少量分支同时防止重编译风暴。"""

    def __init__(self, forward: Callable[_Args, _Result], backend: str, *, max_graphs: int = 4):
        if max_graphs < 1:
            raise ValueError("max_graphs must be positive")
        self._forward = forward
        self._compiled = torch.compile(forward, backend=backend, fullgraph=True, dynamic=True)
        self._max_graphs = max_graphs
        self._graphs = 0

    def __call__(self, *args: _Args.args, **kwargs: _Args.kwargs) -> _Result:
        if self._compiled is None:
            return self._forward(*args, **kwargs)
        if self._graphs >= self._max_graphs:
            # 达到图数上限后锁定现有缓存；未命中的罕见形状直接执行 eager。
            with torch.compiler.set_stance("eager_on_recompile"):
                return self._compiled(*args, **kwargs)

        from torch._dynamo.exc import BackendCompilerFailed, Unsupported
        from torch._dynamo.utils import counters

        before = counters["stats"]["unique_graphs"]
        try:
            out = self._compiled(*args, **kwargs)
        except (Unsupported, BackendCompilerFailed) as exc:
            _LOG.warning("Stage 2 编译 %s 失败，后续使用 eager：%s", self._forward.__name__, exc)
            self._compiled = None
            return self._forward(*args, **kwargs)
        self._graphs += max(0, counters["stats"]["unique_graphs"] - before)
        return out


class Stage2Compiler:
    """为主训策略启用按调用点约束的编译方案

    Args:
        model: 唯一参与编译的主训模型，保留原有模块与权重键。
        scope: `none` 全部 eager，`encoder` 编译训练块的桶内编码，`learner` 联合编译
            训练块的整帧编码和同行教师强制解码，`all` 再编译主模型无梯度评估时的桶内编码。
        backend: 生产使用 Inductor，本地可使用 eager 验证图捕获。

    Raises:
        ValueError: 传入未知编译范围。
    """

    def __init__(self, model: V4Model, scope: str, *, backend: str = "inductor", max_graphs: int = 4):
        if scope not in COMPILE_SCOPES:
            raise ValueError(f"unsupported Stage 2 compile scope {scope!r}")
        self._model = model
        self._train_group = self._learner = self._eval_group = None
        if scope == "none":
            return
        if not hasattr(torch.compiler, "set_stance"):
            _LOG.warning("Stage 2 有界编译需要 PyTorch 2.6 或以上，当前使用 eager")
            return
        # 多路径重排依赖 CPU 帧偏移，不能套用假设每帧一条路径的联合编译图。
        # 保留昂贵的桶内编码图，轻解码与重排使用同一条多路径入口。
        if scope == "encoder" or model.config.transition_dim:
            self._train_group = _CompileBounded(self._train_group_forward, backend, max_graphs=max_graphs)
        else:
            self._learner = _CompileBounded(self._learner_forward, backend, max_graphs=max_graphs)
        if scope == "all":
            self._eval_group = _CompileBounded(self._eval_group_forward, backend, max_graphs=max_graphs)
            model.encoder._compiled_group = self._dispatch_eval_group

    def _train_group_forward(self, *args: Tensor) -> Tensor:
        return self._model.encoder._group_tensors(*args)

    def _eval_group_forward(self, *args: Tensor) -> Tensor:
        # 分开两个 Python 入口，让训练期 dropout 和推理各自只捕获一次。
        return self._model.encoder._group_tensors(*args)

    def _dispatch_eval_group(self, *args: Tensor) -> Tensor:
        if self._eval_group is not None and not self._model.training and not torch.is_grad_enabled():
            return self._eval_group(*args)
        return self._model.encoder._group_tensors(*args)

    def _learner_forward(self, batch: WorldBatch, targets: Tensor) -> tuple[EncodedWorld, Tensor]:
        world = self._model.encode(batch)
        return world, self._model.decoder(world.h, world.valid, None, targets)

    def forward(self, batch: WorldBatch, targets: Tensor) -> tuple[EncodedWorld, Tensor]:
        """编码训练块并对每帧一条同序动作路径进行教师强制解码

        Args:
            batch: 已校验并分桶的公开训练帧。
            targets: 每帧已打包的一条动作路径。

        Returns:
            按原顺序排列的公开编码与各步骤、各符号的原始分数。
        """
        if not self._model.training or not torch.is_grad_enabled():
            return self._learner_forward(batch, targets)
        if self._learner is not None:
            return self._learner(batch, targets)
        if self._train_group is None:
            return self._learner_forward(batch, targets)

        world = self.encode(batch)
        return world, self._model.decoder(world.h, world.valid, None, targets)

    def encode(self, batch: WorldBatch) -> EncodedWorld:
        """对训练帧应用可选的桶内编译，供单路径和多路径解码共用

        Args:
            batch: 已校验并分桶的公开训练帧。

        Returns:
            与输入按帧对齐的公开编码。
        """
        if self._train_group is None or not self._model.training or not torch.is_grad_enabled():
            return self._model.encode(batch)
        encoder = self._model.encoder
        previous = encoder._compiled_group
        encoder._compiled_group = self._train_group
        try:
            return self._model.encode(batch)
        finally:
            encoder._compiled_group = previous
