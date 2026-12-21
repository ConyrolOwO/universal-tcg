"""单次推理请求内复用输入传输区和枚举输出缓冲"""

from __future__ import annotations

import torch

from tcg_ai.common.features.actions import ActionBatch
from tcg_ai.common.features.batch import TokenBatch, WorldBatch
from tcg_ai.common.models.decoder import _distribution, has_integer_candidates


class _Transfer:
    def __init__(self):
        self.host = self.data = self.ready = None
        self.transfers = self.grows = 0

    def copy(self, items, device):
        # 各列 256 字节对齐。一次 H2D 提交，同一流上先前读操作严格排在覆盖之前。
        sizes = [(x.nbytes + 255) & ~255 for x in items]
        size = sum(sizes)
        cuda = device.type == "cuda"
        if self.ready is not None:
            self.ready.synchronize()
        if self.host is None or self.host.numel() < size:
            capacity = 1 << (max(1, size) - 1).bit_length()
            self.host = torch.empty(capacity, dtype=torch.uint8, pin_memory=cuda)
            self.data = torch.empty_like(self.host, device=device) if cuda else self.host
            self.grows += 1
        pos = 0
        result = []
        for src, span in zip(items, sizes, strict=True):
            end = pos + src.nbytes
            self.host[pos:end].view(src.dtype).view(src.shape).copy_(src)
            result.append(self.data[pos:end].view(src.dtype).view(src.shape))
            pos += span
        if cuda:
            self.data[:size].copy_(self.host[:size], non_blocking=True)
            if self.ready is None:
                self.ready = torch.cuda.Event()
            self.ready.record(torch.cuda.current_stream(device))
        self.transfers += 1
        return iter(result)


class WaveBuffers:
    """仅供单个搜索线程在同一设备流逐波推理，输入视图在下一波覆盖

    Attributes:
        worlds: 公开图的主机和设备传输区。
        paths: 合法动作张量的独立传输区。
        outputs: 容纳同一波价值及联合对数概率的设备缓冲。
        reads: 价值及动作合并读回次数。
        graphs: 显式启用的冻结编码器图，可跨同一模型内的搜索复用。
    """

    def __init__(self, graphs=None):
        self.worlds = _Transfer()
        self.paths = _Transfer()
        self.outputs = None
        self.reads = 0
        self.graphs = graphs
        self._device = self._stream = None

    def _world(self, world, device):
        stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        if self._device is not None and (self._device != device or self._stream != stream):
            raise ValueError("同一推理缓冲不可切换设备或流")
        self._device, self._stream = device, stream
        # 在 CPU 端用原生作用域校验所有动作，模型仅消费下列公开字段。
        names = [k for k, v in vars(world).items() if k != "host_keys" and torch.is_tensor(v)]
        items = [getattr(world, k) for k in names]
        items.extend(t for group in world.groups for t in vars(group).values() if torch.is_tensor(t))
        data = self.worlds.copy(items, device)
        columns = {k: next(data) for k in names}
        groups = tuple(
            TokenBatch(**{k: next(data) if torch.is_tensor(v) else None for k, v in vars(group).items()})
            for group in world.groups
        )
        return WorldBatch(groups=groups, **columns)

    def _score(self, decoder, encoded, world, wave):
        # 在 GPU 编码期间由 CPU 校验 CSR、指针、STOP 和掩码，避免价值先读回造成的同步。
        actions = ActionBatch.pack(world, wave["sequences"], wave["sequence_offsets"], wave["masks"])
        has_integers = has_integer_candidates(wave["masks"])
        columns = [actions.frames, actions.targets, actions.valid, actions.legal]
        frames, targets, valid, legal = self.paths.copy(columns, self._device)
        logits = decoder(
            encoded.h,
            encoded.valid,
            None if actions.aligned else frames,
            targets,
            compute_amount=has_integers,
        )
        # 逐项复用原生解码归一化和求和顺序。省去训练需要的熵和配分函数正则。
        logp, _ = _distribution(logits, legal)
        selected = logp.gather(-1, targets[..., None]).squeeze(-1).masked_fill(~valid, 0.0)
        return selected.sum(-1)

    def _read(self, values, log_pi):
        n = len(values) + len(log_pi)
        if self.outputs is None or self.outputs.numel() < n:
            self.outputs = values.new_empty(1 << (n - 1).bit_length())
        out = self.outputs[:n]
        torch.cat((values, log_pi), out=out)
        combined = out.tolist()
        self.reads += 1
        return combined[: len(values)], combined[len(values) :]
