"""冻结模型的纯枚举图编码器 CUDA Graph，按真实页数和桶长捕获"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import torch


@dataclass
class _Graph:
    static: list
    graph: torch.cuda.CUDAGraph
    result: torch.Tensor
    padding: torch.Tensor | None = None

    def run(self, args):
        for index, (dst, src) in enumerate(zip(self.static, args, strict=True)):
            # 归属表只参与图外原始坐标的合并。其实际长度变化，输入缓冲保留最大容量。
            if index == 2:
                dst = dst[: len(src)]
            elif index == 4 and self.padding is not None:
                # 有序边按实际长度更新。写零后再复制，双向偏置在 index_add 之前另行屏蔽。
                dst.zero_()
                dst = dst[: len(src)]
                self.padding.fill_(True)
                self.padding[:, : len(src)].fill_(False)
            if dst is not None and dst.numel():
                if dst.shape != src.shape or dst.dtype != src.dtype:
                    raise ValueError("图捕获输入与当前张量不符")
                dst.copy_(src)
        self.graph.replay()
        return self.result


class GroupGraphs:
    """单模型、单执行流的固定形状页编码器，未捕获的形状直接求值

    Attributes:
        model: 生命周期覆盖所有回放的冻结模型。
        graphs: 按实际页数、桶长和精度隔离的静态执行图。
        counters: 回放及回退次数。
        errors: 每种形状预热输入与重放输出的误差。
    """

    def __init__(self, model, *, ordered=False):
        self.model = model
        self._ordered = ordered
        self.graphs = {}
        self.counters = Counter()
        self.errors = {}
        self._device = next(model.parameters()).device
        self._stream = torch.cuda.current_stream(self._device)
        self._run = model.encoder._group_tensors

    def _shape(self, valid, ordered=False):
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else torch.float32
        return (*valid.shape, dtype, ordered)

    @torch.inference_mode()
    def capture(self, example, pages, *, ordered=False):
        """在侧流用实际公开帧预热并捕获一种页批形状，回放后直接核对数值

        Args:
            example: 单页真实观察张量，仅用于预热。
            pages: 生产运行中将支持的实际页批大小。
            ordered: 同步捕获可完整保留最多每批 4 倍页数的有序边路径。

        Raises:
            ValueError: 预热形状或模型不满足冻结图条件。
            RuntimeError: 捕获结果与即时前向不同。
        """
        if self.model.training or len(example.valid) != 1 or self.model.config.use_deck_summary:
            raise ValueError("需要冻结的单页基础模型")
        args = []
        for name, x in vars(example).items():
            if x is None:
                args.append(None)
                continue
            if name == "owners":
                x = x.new_zeros((pages * example.valid.shape[1], 2))
            elif name == "links":
                x = x[:0]
            else:
                x = x.expand(pages, *x.shape[1:]).contiguous()
            args.append(x.clone())
        args.append(None)
        key = self._shape(args[0], ordered)
        if ordered:
            if not self._ordered:
                raise ValueError("有序边捕获需要显式开启")
            # 捕获和校验使用独立的测试副本，补上正反两个方向的关系位，不触及真实搜索。
            edges = [[i, 3, 1, j, 4 + j] for j in range(4) for i in range(pages)]
            args[4] = torch.tensor(edges, dtype=torch.long, device=self._device)
            args[3][:, 3, 4:8] |= 64
            args[3][:, 4:8, 3] |= 128
        stream = torch.cuda.Stream(device=self._device)
        stream.wait_stream(self._stream)
        with torch.cuda.stream(stream):
            expected = self._run(*args)
            static = [None if x is None else x.clone() for x in args]
            padding = None
            handles = []
            if ordered:
                padding = torch.zeros((2, len(edges)), dtype=torch.bool, device=self._device)

                def clear_padding(_layer, _inputs, bias):
                    # 对应 _OrderedBias.forward 的两段方向序。补行经过含偏置投影后必须归零。
                    return bias.masked_fill(padding.view(-1, 1), 0)

                handles = [layer.ordered.register_forward_hook(clear_padding) for layer in self.model.encoder.layers]
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            try:
                graph.capture_begin()
                result = self._run(*static)
                graph.capture_end()
            finally:
                for hook in handles:
                    hook.remove()
            captured = _Graph(static, graph, result, padding)
            lengths = [0] if not ordered else [len(edges), 1, 2 * pages, len(edges) - 1, 0]
            for n in lengths:
                check = list(args)
                check[4] = args[4][:n]
                if n != len(args[4]):
                    expected = self._run(*check)
                replay = captured.run(check)
                error = (replay.float() - expected.float()).abs().max().item()
                if error != 0:
                    raise RuntimeError(f"encoder mismatch on {key}, {n} links: {error}")
                self.errors[f"{key}/{n}"] = error
            self.graphs[key] = captured
        self._stream.wait_stream(stream)

    def __call__(self, *args):
        n = len(args[4])
        entry = self.graphs.get(self._shape(args[0], n > 0))
        if entry is None or n > len(entry.static[4]) or args[-1] is not None:
            self.counters["links" if n else "shape"] += 1
            self.counters["fallback"] += 1
            return self._run(*args)
        self.counters["replay"] += 1
        if n:
            self.counters["ordered"] += 1
        return entry.run(args)

    def encode(self, model, batch, host):
        """只在纯枚举调用期间替换页编码器，原生归属和跨页处理留在原路径。

        Args:
            model: 捕获时相同的冻结对象。
            batch: 当前设备上的完整输入批次。
            host: CPU 原始输入，检查边索引和序号时无需同步设备。

        Returns:
            本次前向的编码结果。

        Raises:
            ValueError: 捕获对象或执行流不匹配。
        """
        if model is not self.model or model.training or self._stream != torch.cuda.current_stream(self._device):
            raise ValueError("图执行需要同一冻结模型与 CUDA 流")
        encoder = model.encoder
        if encoder._compiled_group is not None or sum(len(g.valid) for g in batch.groups) != len(batch.valid):
            self.counters["fallback"] += 1
            self.counters["layout"] += 1
            return model.encode(batch)
        if self._ordered:
            for group in host.groups:
                targets = set()
                for i, source, _, ordinal, target in group.links.tolist():
                    edge = (i, min(source, target), max(source, target))
                    # 重复坐标的累加顺序、非零超桶投影不做形状替换。
                    if source == target or edge in targets or ordinal > model.config.max_ord_bucket:
                        self.counters["fallback"] += 1
                        self.counters["edge_guard"] += 1
                        return model.encode(batch)
                    targets.add(edge)
        encoder._compiled_group = self
        try:
            return model.encode(batch)
        finally:
            encoder._compiled_group = None
