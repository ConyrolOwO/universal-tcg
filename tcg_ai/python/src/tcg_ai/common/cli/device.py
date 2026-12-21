"""在 4090-2 已授权的单张物理卡上隔离运行 V7 评测，退出后核空并记录用量。"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def _query(index: int, fields: str) -> str:
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(index), f"--query-{fields}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).strip()


def _idle(index: int, uuid: str, log: Path, attempts: int) -> None:
    with log.open("w", encoding="utf-8") as audit:
        for attempt in range(attempts):
            if attempt:
                time.sleep(2)
            try:
                status = _query(index, "gpu=index,uuid,utilization.gpu,memory.used")
                apps = _query(index, "compute-apps=gpu_uuid,pid,used_gpu_memory")
            except (OSError, subprocess.SubprocessError) as exc:
                print(f"{time.time():.3f} nvidia-smi failed: {exc}", file=audit, flush=True)
                if attempt + 1 == attempts:
                    raise
                continue
            print(
                f"{time.time():.3f} index,uuid,utilization.gpu,memory.used\n{status}\ncompute-apps: {apps}", file=audit
            )
            physical, actual, utilization, _ = (field.strip() for field in status.split(","))
            if int(physical) != index or actual != uuid:
                raise RuntimeError("physical GPU index/UUID mismatch")
            if not apps and int(utilization) == 0:
                print("idle", file=audit)
                return
    raise RuntimeError(f"GPU {index} is not idle, see {log}")


def _run(index: int, uuid: str, folder: Path, panel: str, extension: Path, weights: Path | None) -> None:
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=uuid,
        TCG_FEAT4_EXTENSION=str(extension.resolve(strict=True)),
        RAYON_NUM_THREADS="16",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        TMPDIR=str(folder),
        TORCH_HOME=str(folder / "torch"),
        CUDA_CACHE_PATH=str(folder / "cuda"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    _idle(index, uuid, folder / "preflight.log", attempts=1)
    start = time.monotonic()
    completed = False
    try:
        if panel == "b1":
            from tcg_ai.common.evaluation.bench_transition import run_pair

            if weights is None:
                raise ValueError("missing armB training checkpoint")
            run_pair(folder, weights.resolve(strict=True), env)
        else:
            script = {"ood": "tcg_ai.common.evaluation.ood", "anchors": "tcg_ai.games.riftbound.evaluation.anchors"}[
                panel
            ]
            cmd = [sys.executable, "-m", script, "--device", "cuda", "--out-json", str(folder / f"{panel}.json")]
            if weights is not None:
                cmd.extend(["--weights", str(weights.resolve(strict=True))])
            with (folder / "eval.log").open("w", encoding="utf-8") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        completed = True
    finally:
        elapsed = time.monotonic() - start
        cost = {"index": index, "uuid": uuid, "panel": panel, "completed": completed, "gpu_hours": elapsed / 3600}
        try:
            _idle(index, uuid, folder / "release.log", attempts=15)
            cost["released"] = True
        finally:
            cost.setdefault("released", False)
            (folder / "cost.json").write_text(json.dumps(cost, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """按物理卡号和预先核准的完整 UUID 获取互斥锁，执行一次正式评测

    Raises:
        BlockingIOError: 同一物理卡已有本入口的评测任务。
        RuntimeError: 物理卡与授权不符，或评测前后无法确认空闲。
        FileExistsError: 实验目录已被占用。
    """
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", choices=("ood", "anchors", "b1"))
    cli.add_argument("--gpu", required=True, type=int, help="nvidia-smi 物理卡号")
    cli.add_argument("--uuid", required=True, help="已核准的 GPU-... 完整 UUID")
    cli.add_argument("--extension", required=True, type=Path, help="与候选特征匹配的隔离 release Python 桥")
    cli.add_argument("--out-dir", required=True, type=Path, help="新的独立实验目录")
    cli.add_argument("--weights", type=Path, help="评测候选推理权重。b1 必须传入受信任的 armB 完整 latest.pt")
    args = cli.parse_args()
    if args.panel == "b1" and args.weights is None:
        cli.error("b1 要求 --weights 指向 armB 完整断点")
    if not sys.platform.startswith("linux") or args.gpu < 0:
        cli.error("仅支持 Linux 主机的非负物理卡号")

    import fcntl

    def stop(signum, _frame):
        # 让 subprocess.run 清理本入口启动的子进程，再由 finally 核空，绝不终止其他占卡者。
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    # 锁覆盖启动、等待子进程及核空全过程。其他调度器仍须由操作者事先确认卡池授权。
    with Path(f"/tmp/tcg-v7-gpu-{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(args.gpu, args.uuid, args.out_dir.resolve(), args.panel, args.extension, args.weights)


if __name__ == "__main__":
    main()
