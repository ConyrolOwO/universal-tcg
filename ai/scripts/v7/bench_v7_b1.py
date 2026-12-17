"""在 run_v7_gpu 的单卡锁内，从同一份 armB 完整断点顺序测量 tiny 512/1。"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_WARM = 12
_MEASURE = 36
# 单独留一个尾步，避免终点保存和导出计入稳态吞吐。
_STEPS = _WARM + _MEASURE + 1


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def _report(directory, start, prior):
    rows = _read(directory / "metrics.jsonl")
    profiles = _read(directory / "profile-timing.jsonl")
    updates = list(range(start + 1, start + 1 + _STEPS))
    if any([r["update"] for r in data] != updates for data in (rows, profiles)):
        raise ValueError(f"缺步或重复记录 {directory}")
    if any(r["phase"] != "rnad" or r["world_size"] != 1 or r["async_dual_stream"] for r in rows):
        raise ValueError("需要单卡同步 R-NaD")
    measured = rows[_WARM:-1]
    timing = profiles[_WARM:-1]
    games = measured[-1]["completed_games"] - rows[_WARM - 1]["completed_games"]
    # 每步都写 metrics，samples_per_sec 的计时窗口包含完整训练环及联赛工作。
    elapsed = sum(512 * 16 / r["samples_per_sec"] for r in measured)
    wall_ms = sum(r["update_ms"] for r in timing)
    decoder_ms = sum(r["learner_decoder_ms"] for r in timing)
    if games <= 0 or not (elapsed > 0 and 0 < decoder_ms <= wall_ms and math.isfinite(elapsed + wall_ms)):
        raise ValueError("无有效完赛或计时无效")
    return {
        "measured_games": games,
        "seconds": elapsed,
        "games_per_gpuh": games * 3600 / elapsed,
        "error_games": rows[-1]["error_games"] - prior["error_games"],
        "cap_games": rows[-1]["cap_games"] - prior["cap_games"],
        "learner_decoder_pct": 100 * decoder_ms / wall_ms,
        "rollout_rust_pct": 100 * sum(r["rollout_rust"] for r in timing) / wall_ms,
        "peak_vram_mib": max(r["peak_vram_mib"] for r in profiles),
    }


def _compare(off, on):
    drop = 100 * (1 - on["games_per_gpuh"] / off["games_per_gpuh"])
    return {
        "off": off,
        "on": on,
        "throughput_loss_pct": drop,
        "evaluate_d2": on["learner_decoder_pct"] > 15,
        "passed": drop <= 25 and all(r["error_games"] == r["cap_games"] == 0 for r in (off, on)),
    }


def _args(pack, embeddings, checkpoint, end):
    return [
        sys.executable,
        str(_ROOT / "ai/scripts/v4/train_v4_stage2_rnad.py"),
        "--resume",
        str(checkpoint),
        "--pack",
        str(pack),
        "--embeddings",
        str(embeddings),
        "--total-updates",
        str(end),
        *"""--tier auto --device cuda --bf16 --compile-scope none --profile-timing
        --num-envs 512 --unroll-steps 16 --learner-chunk-steps 1 --log-interval 1
        --snapshot-interval 1000000 --checkpoint-interval 1000000
        --lr 6e-5 --warmup-frac 0 --min-lr-ratio 1 --seed 20261217
        --fold-equivalent-runes --payment-version 2 --suppress-basic-runes
        --epsilon-chain 0.03 --proposal-mode response --bc-kl-weight 0
        --entropy-coef 0.005 --z-loss-weight 0.001 --logit-l2-weight 0.001
        --reg-sync-max-kl 0.25 --reg-sync-max-z-loss 10
        --reservoir-capacity 8192 --reservoir-eviction fifo --pub-value-mode hybrid
        --pub-value-weight 0.25 --pub-value-smoothing 0.03 --pub-value-interval 4
        --reset-league --exploiter-freeze-target --active-history-opponents 1
        --active-opponent-refresh-games 64 --snapshot-gpu-cache 16
        --online-all-pass --online-all-pass-capacity 2048 --all-pass-aux-weight 0.25
        --all-pass-interval 2""".split(),
    ]


def run_pair(folder: Path, checkpoint: Path, env: dict[str, str]) -> None:
    """核对锁定资产与完整训练权重，按先关后开执行两个独立进程

    Args:
        folder: 已由单卡入口独占的输出目录。
        checkpoint: 可信来源的 armB 完整 latest.pt。
        env: 已限制可见卡及桥路径的环境。

    Raises:
        ValueError: 资产不符、非同步单卡、日志不完整或计时无效。
        RuntimeError: 门禁未通过。两臂统计仍写入 b1.json。
        subprocess.CalledProcessError: 任一臂训练失败。
    """
    import torch
    from safetensors.torch import load_file

    sys.path.insert(0, str(_ROOT / "ai"))
    lock = json.loads((_ROOT / "ai/configs/v7_stage0_lock.json").read_text(encoding="utf8"))

    def asset(key, var):
        path = Path(env.get(var, _ROOT / lock[key]["path"])).resolve(strict=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != lock[key]["sha256"]:
            raise ValueError(f"资产摘要不符 {key}")
        return path

    pack = asset("main_pack", "TCG_PACK_PATH")
    embeddings = asset("embeddings", "TCG_EMB_PATH")
    public = load_file(asset("armB_15gpuh", "TCG_V7_ARMB"))
    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    if saved["model_config"].get("transition_dim", 0) or not saved.get("all_pass_aux"):
        raise ValueError("须使用带全让过头的原版 armB 完整断点")
    if any(not torch.equal(saved["model"][k], v) for k, v in public.items()):
        raise ValueError("完整断点与冻结 armB 推理权重不匹配")
    start, prior = int(saved["update"]), saved["counters"]
    del saved, public
    env.update(MALLOC_MMAP_THRESHOLD_="268435456", MALLOC_TRIM_THRESHOLD_="-1", RAYON_NUM_THREADS="12")
    common = _args(pack, embeddings, checkpoint, start + _STEPS)
    reports = []
    for arm, flags in (("off", []), ("on", ["--enable-transition"])):
        directory = folder / arm
        cmd = [*common, "--out-dir", str(directory), *flags]
        with (folder / f"{arm}.log").open("w", encoding="utf8") as log:
            print(json.dumps(cmd), file=log, flush=True)
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        reports.append(_report(directory, start, prior))
    result = dict(
        start=start,
        warmup=_WARM,
        measured=_MEASURE,
        rayon_threads=int(env["RAYON_NUM_THREADS"]),
        **_compare(*reports),
    )
    report = json.dumps(result, indent=2, allow_nan=False)
    (folder / "b1.json").write_text(report + "\n", encoding="utf8")
    print(report, flush=True)
    if not result["passed"]:
        raise RuntimeError("B1 吞吐或完赛门禁未通过，详见 b1.json")
