"""V4 多卡分布式初始化、参数广播、扁平梯度同步与学习率日程工具。"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable

import torch
import torch.distributed as dist


def init_distributed(device_arg: str = "auto") -> tuple[int, int, int, torch.device]:
    """初始化单卡或多卡 `torchrun` 进程组并返回 `(rank, local_rank, world_size, device)`

    Args:
        device_arg: 设备选项（`auto`、`cuda` 或 `cpu`）。

    Returns:
        四元组 `(rank, local_rank, world_size, device)`。
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_cuda = device_arg == "cuda" or (device_arg == "auto" and torch.cuda.is_available())
    if world_size > 1:
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            dist.init_process_group(backend=backend, device_id=device)
        else:
            device = torch.device("cpu")
            dist.init_process_group(backend=backend)
    else:
        device = torch.device("cuda:0") if use_cuda else torch.device("cpu")
    return rank, local_rank, world_size, device


def cleanup_distributed() -> None:
    """安全销毁已初始化的分布式进程组"""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


@torch.no_grad()
def broadcast_modules(*modules: torch.nn.Module) -> None:
    """从 rank 0 广播全部参数与缓冲区，确保多卡起点逐位一致"""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return
    for module in modules:
        for param in module.parameters():
            dist.broadcast(param.data, src=0)
        for buf in module.buffers():
            dist.broadcast(buf.data, src=0)


def sync_distributed_grads(params: Iterable[torch.nn.Parameter]) -> None:
    """按 dtype 扁平聚合可训练参数梯度，安全兼容条件未激活分支与共享权重

    Args:
        params: 待同步的参数可迭代对象（自动按对象标识去重）。
    """
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return
    seen: set[int] = set()
    by_dtype: dict[torch.dtype, list[torch.nn.Parameter]] = {}
    for param in params:
        pid = id(param)
        if pid in seen or not param.requires_grad:
            continue
        seen.add(pid)
        by_dtype.setdefault(param.dtype, []).append(param)
    world_size = dist.get_world_size()
    for group in by_dtype.values():
        grad_size = sum(p.numel() for p in group)
        flat = group[0].new_zeros(grad_size + len(group))
        offset = 0
        for idx, param in enumerate(group):
            end = offset + param.numel()
            if param.grad is not None:
                flat[offset:end].copy_(param.grad.reshape(-1))
                flat[grad_size + idx] = 1
            offset = end
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat[:grad_size].div_(world_size)
        present = flat[grad_size:].tolist()
        offset = 0
        for param, is_used in zip(group, present, strict=True):
            end = offset + param.numel()
            if is_used:
                avg = flat[offset:end].view_as(param)
                if param.grad is None:
                    param.grad = avg.clone()
                else:
                    param.grad.copy_(avg)
            offset = end


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float, min_lr_ratio: float) -> float:
    """计算带线性预热的余弦退火学习率"""
    warmup = max(1, int(total_steps * warmup_frac))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
