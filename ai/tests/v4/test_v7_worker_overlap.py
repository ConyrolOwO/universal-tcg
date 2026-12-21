"""ME / DE 微批采样顺序、更新边界与异常收尾测试。"""

from __future__ import annotations

import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/v7"))

import run_v7_me_worker as worker  # noqa: E402


def test_worker_prefetch_flags_are_opt_in():
    """旧命令默认串行，线程预取自动打开组内预取，微批重叠可单独启用"""
    base = ["--out-dir", "run", "--graduates-dir", "grads", "--initial-target", "target", "--pack", "pack"]
    default = worker.parse_args(base)
    assert not (default.overlap_accumulation or default.pipe0_prefetch or default.threaded_prefetch)
    threaded = worker.parse_args([*base, "--threaded-prefetch"])
    assert threaded.pipe0_prefetch and threaded.threaded_prefetch and not threaded.overlap_accumulation
    overlap = worker.parse_args([*base, "--overlap-accumulation", "--grad-accum-steps", "4"])
    assert overlap.overlap_accumulation and not overlap.threaded_prefetch


@pytest.fixture
def fake_stream(monkeypatch):
    """用可检查的同步调用模拟独立采样流，无需本机显卡"""
    stream = Mock(device=torch.device("cuda"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "training")
    monkeypatch.setattr(torch.cuda, "stream", lambda value: nullcontext(value))
    return stream


@pytest.mark.parametrize("count", [2, 4])
def test_overlap_preserves_rng_and_stops_at_update_boundary(fake_stream, count):
    """相同随机源连续两轮与串行对齐，首批学习期间允许且只允许提前一批"""
    rng = random.Random(123)
    generator = torch.Generator().manual_seed(456)
    next_started = threading.Event()
    calls = []

    def _sample():
        calls.append(threading.get_ident())
        if len(calls) == 2:
            next_started.set()
        return rng.random(), torch.rand((), generator=generator).item()

    expected = list(worker._iter_microbatches(_sample, 2 * count, None, None))
    rng.seed(123)
    generator.manual_seed(456)
    calls.clear()
    next_started.clear()
    actual = []
    with ThreadPoolExecutor(max_workers=1) as executor:
        for step in range(2):
            batches = worker._iter_microbatches(_sample, count, executor, fake_stream)
            actual.append(next(batches))
            if step == 0:
                assert next_started.wait(timeout=5)
                assert len(calls) == 2
            actual.extend(batches)
            assert len(calls) == (step + 1) * count
    assert actual == expected
    assert len(set(calls)) == 1 and calls[0] != threading.get_ident()
    assert fake_stream.wait_stream.call_count == 2
    fake_stream.wait_stream.assert_called_with("training")
    assert fake_stream.synchronize.call_count == 2 * count


def test_overlap_propagates_failure_and_drains_stream(fake_stream):
    """后台采样失败时同步采样流并将异常传回学习线程，不再发起后续批次"""
    collect = Mock(side_effect=[("batch", {}), RuntimeError("sampling failed")])
    with ThreadPoolExecutor(max_workers=1) as executor:
        batches = worker._iter_microbatches(collect, 4, executor, fake_stream)
        assert next(batches) == ("batch", {})
        with pytest.raises(RuntimeError, match="sampling failed"):
            next(batches)
    assert collect.call_count == fake_stream.synchronize.call_count == 2
