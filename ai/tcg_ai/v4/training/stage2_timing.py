"""Stage 2 单步分段墙钟计时器。"""

from __future__ import annotations

from time import perf_counter

import torch

_PHASES = (
    "rollout_rust",
    "rollout_adapt_h2d",
    "rollout_gpu_fwd",
    "rollout_snapshot_copy",
    "rollout_split_records",
    "learner_merge_pack",
    "learner_phase1_model",
    "learner_phase1_reg",
    "learner_phase2_fwd_bwd",
    "learner_pub_value",
    "grad_sync_optim",
    "exploiter",
)


class Stage2Timing:
    """在 CUDA 边界同步并累计互斥阶段的墙钟耗时

    Args:
        device: 本训练进程执行前反传的设备。
        stream: 可选绑定的独立 CUDA 流；指定时仅同步该流以避免跨流阻塞双流重叠。
    """

    def __init__(self, device: torch.device, *, stream: torch.cuda.Stream | None = None) -> None:
        self.device = device
        self._stream = stream
        self._seconds = dict.fromkeys(_PHASES, 0.0)
        self._extra_ms: dict[str, float] = {}
        self._decoder_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._sync()
        if device.type == "cuda" and stream is None:
            torch.cuda.reset_peak_memory_stats(device)
        self._update_start = perf_counter()
        self._start = self._update_start

    def _sync(self) -> None:
        if self.device.type == "cuda":
            if self._stream is not None:
                self._stream.synchronize()
            else:
                torch.cuda.synchronize(self.device)

    def start(self) -> None:
        """完成前序设备工作后开始记录一个阶段"""
        self._sync()
        self._start = perf_counter()

    def stop(self, phase: str) -> None:
        """等待当前设备工作后累加阶段耗时

        Args:
            phase: 本次测量所属的阶段名。
        """
        self._sync()
        if phase in ("rollout_consequence", "learner_consequence"):
            self._seconds.setdefault(phase, 0.0)
        self._seconds[phase] += perf_counter() - self._start

    def add_extra_ms(self, name: str, elapsed_ms: float) -> None:
        """累加由 CUDA Event 等非阻塞方式测得的细分阶段毫秒数"""
        self._extra_ms[name] = self._extra_ms.get(name, 0.0) + float(elapsed_ms)

    def _mark(self) -> torch.cuda.Event | float:
        if self.device.type != "cuda":
            return perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    def _decoder_elapsed(self, start: torch.cuda.Event | float) -> None:
        end = self._mark()
        if self.device.type == "cuda":
            self._decoder_events.append((start, end))
        else:
            self.add_extra_ms("learner_decoder_ms", (end - start) * 1000)

    def start_decoder(self) -> None:
        """记录解码前向的起点，保留外层互斥分段的起点"""
        self._decoder_start = self._mark()

    def stop_decoder(self, h: torch.Tensor, log_pi: torch.Tensor) -> None:
        """记录主网或参考网解码前向及联合分数反传至公开编码的耗时

        Args:
            h: 公开编码，解码器反向到达这里时结束计时。
            log_pi: 完整路径的联合分数，有策略梯度时从这里开始反向计时。
        """
        self._decoder_elapsed(self._decoder_start)
        if not (h.requires_grad and log_pi.requires_grad):
            return
        start = None

        def _begin(_grad):
            nonlocal start
            start = self._mark()

        def _end(_grad):
            if start is not None:
                self._decoder_elapsed(start)

        log_pi.register_hook(_begin)
        h.register_hook(_end)

    def metrics(self) -> dict[str, float]:
        """返回毫秒计时和本步 CUDA 分配显存峰值

        Returns:
            各阶段与整步墙钟毫秒数，以及 `peak_vram_mib`。
        """
        self._sync()
        wall_ms = (perf_counter() - self._update_start) * 1_000
        peak = torch.cuda.max_memory_allocated(self.device) / 2**20 if self.device.type == "cuda" else 0.0
        for begin, end in self._decoder_events:
            self.add_extra_ms("learner_decoder_ms", begin.elapsed_time(end))
        self._decoder_events.clear()
        return {
            **{phase: seconds * 1_000 for phase, seconds in self._seconds.items()},
            **self._extra_ms,
            "update_ms": wall_ms,
            "peak_vram_mib": peak,
        }
