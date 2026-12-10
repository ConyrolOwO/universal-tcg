"""采集真实固定部署流并以总有效帧数除以总墙钟时间，对照 V4-Base 和 V3-Base。"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4.benchmark import benchmark
from tcg_ai.v4.training.runtime import DEFAULT_OUT, parser, report


def main():
    """执行配对基准，另存同一序列的观测长度、原生动作、WirePath 和固定指纹"""
    cli = parser(__doc__)
    cli.set_defaults(seed=31415, device="cuda" if torch.cuda.is_available() else "cpu", out_dir=DEFAULT_OUT / "bench")
    cli.add_argument("--frames", type=int, default=512)
    cli.add_argument("--batch-size", type=int, default=64)
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    cli.add_argument("--compile", action="store_true")
    cli.add_argument("--compare-v3", action="store_true")
    cli.add_argument("--compare-gather", action="store_true", help="另测 GPU 布局回读与逐帧 KV 展开路径")
    cli.add_argument("--expect-stream-sha256", help="要求部署流与已归档序列匹配，否则立即报错")
    args = cli.parse_args()
    if args.smoke:
        args.frames, args.batch_size, args.repeats = 16, 8, 1
    if min(args.frames, args.batch_size, args.repeats, args.threads) < 1:
        cli.error("帧数、批大小、重复次数和线程数必须为正")
    if args.device == "cuda" and not torch.cuda.is_available():
        cli.error("当前无可用 CUDA 设备")
    if args.compile and sys.platform == "win32":
        cli.error("本地 Windows 使用 eager，--compile 需 Linux Inductor")
    metrics = benchmark(args)
    report(args.out_dir / "throughput.json", **metrics)


if __name__ == "__main__":
    main()
