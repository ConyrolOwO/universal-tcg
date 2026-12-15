"""Stage 2 V4 整千步自动 400 局双教师 Arena 监考守护脚本

监听 `stage2_rnad/snapshots/rnad_u*.inference.safetensors`，每当出现新的 `u % interval == 0`
快照时，在用户授权的 GPU 池（默认 `1,2,3`）中挑选最空闲的一张卡，自动运行 400 局镜像赛
（同时评测 `tactical` 与 `legacy_tactical`），将完整结果落盘至 `evals/arena_400_u{U:06d}.json`
并追加紧凑汇总行到 `evals/arena_every_1000.jsonl`。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4.rules import Feat4Rules, add_rule_arguments

_SNAP_RE = re.compile(r"^rnad_u(\d+)\.inference\.safetensors$")


def _pick_eval_gpu(allowed_gpus: list[int], min_free_mib: float) -> int | None:
    if not allowed_gpus or any(i < 0 for i in allowed_gpus):
        raise ValueError("expected a nonempty pool of nonnegative GPU indices")
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=" + ",".join(map(str, allowed_gpus)),
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    free_map: dict[int, float] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            free_map[int(parts[0])] = float(parts[1])
    candidates = [(free_map[idx], idx) for idx in allowed_gpus if idx in free_map and free_map[idx] >= min_free_mib]
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def parse_args() -> argparse.Namespace:
    """解析整千步 Arena 监考参数"""
    cli = argparse.ArgumentParser(description="Stage 2 V4 每 1,000 步自动 400 局双教师 Arena 监考")
    cli.add_argument("--stage2-dir", type=Path, required=True, help="Stage 2 运行输出目录")
    cli.add_argument("--pack", type=Path, required=True, help="V136 .tcgpak 路径")
    cli.add_argument("--decks", type=Path, required=True, help="赛事构筑目录")
    cli.add_argument("--embeddings", type=Path, help="BGE-M3 外置卡文路径")
    cli.add_argument("--tier", choices=("tiny", "base", "large"), default="base")
    cli.add_argument("--every", type=int, default=1000, help="评测快照步数间隔")
    cli.add_argument("--num-pairs", type=int, default=200, help="镜像对数（200 对 = 400 局）")
    cli.add_argument("--num-envs", type=int, default=72)
    add_rule_arguments(cli, search=False)
    cli.add_argument("--gpu-pool", default="1,2,3", help="允许使用的 GPU 编号池")
    cli.add_argument("--min-free-mib", type=float, default=3500.0)
    cli.add_argument("--poll-seconds", type=float, default=20.0)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--once", action="store_true", help="扫描并评完现有待评快照后立即退出")
    return cli.parse_args()


def _read_result(path: Path, rules: Feat4Rules) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if Feat4Rules.from_replay(data) != rules:
        raise ValueError(f"arena action_rules mismatch: {path}")
    return data


def _pending_snapshots(snaps_dir: Path, evals_dir: Path, every: int, rules: Feat4Rules) -> list[tuple[int, Path]]:
    items: list[tuple[int, Path]] = []
    if not snaps_dir.is_dir():
        return items
    for path in sorted(snaps_dir.iterdir()):
        m = _SNAP_RE.match(path.name)
        if not m:
            continue
        step = int(m.group(1))
        if step == 0 or step % every != 0:
            continue
        out_json = evals_dir / f"arena_400_u{step:06d}.json"
        if out_json.exists():
            # 文件名只含步号。换支付或候选配置重启时，不能把旧规则的结果视为已完成。
            _read_result(out_json, rules)
        else:
            items.append((step, path))
    items.sort(key=lambda pair: pair[0])
    return items


def main() -> None:
    """持续监听新快照并执行 400 局双教师镜像评测"""
    args = parse_args()
    rules = Feat4Rules.from_args(args)
    snaps_dir = args.stage2_dir / "snapshots"
    evals_dir = args.stage2_dir / "evals"
    evals_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = evals_dir / "arena_every_1000.jsonl"
    eval_script = Path(__file__).resolve().parent / "eval_v4_policy_arena.py"
    allowed = [int(x) for x in args.gpu_pool.split(",") if x.strip()]

    print(
        f"[V4-Watcher] Watching {snaps_dir} every {args.every} updates (pairs={args.num_pairs}, pool={allowed})",
        flush=True,
    )

    while True:
        pending = _pending_snapshots(snaps_dir, evals_dir, args.every, rules)
        for step, snap_path in pending:
            out_json = evals_dir / f"arena_400_u{step:06d}.json"
            env = os.environ.copy()
            env.setdefault("RAYON_NUM_THREADS", "24")
            env.setdefault("OMP_NUM_THREADS", "4")
            cmd = [
                sys.executable,
                str(eval_script),
                "--weights",
                str(snap_path),
                "--pack",
                str(args.pack),
                "--decks",
                str(args.decks),
                "--tier",
                args.tier,
                "--opponent",
                "both",
                "--num-pairs",
                str(args.num_pairs),
                "--num-envs",
                str(args.num_envs),
                "--greedy",
                "--out-json",
                str(out_json),
            ]
            if args.embeddings is not None:
                cmd.extend(["--embeddings", str(args.embeddings)])
            if args.fold_equivalent_runes:
                cmd.append("--fold-equivalent-runes")
            if args.payment_version:
                cmd.extend(["--payment-version", str(args.payment_version)])
            if args.suppress_basic_runes is not None:
                cmd.append("--suppress-basic-runes" if args.suppress_basic_runes else "--no-suppress-basic-runes")
            if args.device == "cuda":
                gpu = _pick_eval_gpu(allowed, args.min_free_mib)
                while gpu is None:
                    print(
                        f"[V4-Watcher] Waiting for GPU in {allowed} with >= {args.min_free_mib:.0f} MiB...", flush=True
                    )
                    time.sleep(15.0)
                    gpu = _pick_eval_gpu(allowed, args.min_free_mib)
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                cmd.extend(["--device", "cuda", "--bf16"])
            else:
                cmd.extend(["--device", "cpu"])

            print(f"[V4-Watcher] Evaluating u{step:06d} ({snap_path.name})...", flush=True)
            subprocess.run(cmd, env=env, check=True)
            data = _read_result(out_json, rules)
            res = data["results"]
            summary_row = {
                "update": step,
                "weights": str(snap_path),
                "tactical_wr": res["tactical"]["winrate"],
                "tactical_wins": res["tactical"]["wins"],
                "tactical_weak": res["tactical"]["weak_deck_count"],
                "legacy_wr": res["legacy_tactical"]["winrate"],
                "legacy_wins": res["legacy_tactical"]["wins"],
                "legacy_weak": res["legacy_tactical"]["weak_deck_count"],
                "errors": res["tactical"]["error_games"] + res["legacy_tactical"]["error_games"],
                "elapsed_s": round(res["tactical"]["elapsed_seconds"] + res["legacy_tactical"]["elapsed_seconds"], 2),
            }
            if data.get("use_deck_summary") or rules != Feat4Rules():
                summary_row.update(use_deck_summary=data.get("use_deck_summary", False), action_rules=rules.metadata())
            if data.get("use_deck_summary"):
                summary_row["own_deck_only"] = data.get("own_deck_only", False)
            with jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary_row, ensure_ascii=False) + "\n")
            print(
                f"[V4-Watcher u{step:06d}] tactical={summary_row['tactical_wr'] * 100:.2f}% "
                f"(weak={summary_row['tactical_weak']}) | legacy={summary_row['legacy_wr'] * 100:.2f}% "
                f"(weak={summary_row['legacy_weak']}) | err={summary_row['errors']} ({summary_row['elapsed_s']}s)",
                flush=True,
            )

        if args.once:
            break
        if (args.stage2_dir / "summary.json").is_file() and not _pending_snapshots(
            snaps_dir, evals_dir, args.every, rules
        ):
            print("[V4-Watcher] Stage 2 summary.json detected and all milestones evaluated; exiting.", flush=True)
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
