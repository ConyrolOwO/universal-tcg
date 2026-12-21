"""Stage 1 V4 多风格人格并发轨迹采集脚本（基于 Rust Rayon `Feat4EnvPool`）

在全部赛事构筑上满载并发采样，单槽自动重置消除长尾空转、单槽错误隔离防止偶发异常中断，
将完整对局的 `feat4` 公开世界图、规范教师路径与逐符号原生合法掩码按整局边界压缩写入 `.npz` 分片。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.v4.training.runtime import ROOT, bridge
from tcg_ai.v4.training.shards import FrameRecord, split_tactical_batch, write_v4_shard


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    """解析 Stage 1 V4 数据采集命令行参数"""
    cli = argparse.ArgumentParser(description="Stage 1 V4 多风格人格并发轨迹采集")
    cli.add_argument("--pack", type=Path, required=True, help="V136 .tcgpak 路径")
    cli.add_argument(
        "--decks", type=Path, default=ROOT / "tcg_database/games/riftbound/decks/tournament", help="赛事构筑目录"
    )
    cli.add_argument("--personas", type=Path, default=ROOT / "ai/configs/stage1_personas.yaml", help="风格人格 YAML")
    cli.add_argument("--out-dir", type=Path, required=True, help="分片输出目录")
    cli.add_argument("--num-games", type=int, default=5000, help="目标有效完赛局数")
    cli.add_argument("--num-envs", type=int, default=72, help="并发环境槽位数")
    cli.add_argument("--temperature", type=float, default=0.85, help="Softmax 采样温度")
    cli.add_argument("--epsilon", type=float, default=0.10, help="均匀探索比例")
    cli.add_argument("--max-teacher-paths", type=int, default=8, help="每帧导出的无噪声软教师路径上限")
    cli.add_argument("--legacy", action="store_true", help="是否改用旧版 legacy_tactical 教师")
    cli.add_argument("--shard-size", type=int, default=8192, help="每个 .npz 分片的目标帧数")
    cli.add_argument("--max-steps", type=int, default=2048, help="单局最大决策步数上限")
    cli.add_argument(
        "--keep-forced", action="store_true", help="是否保留唯一合法动作的强制帧（默认剔除以聚焦有效决策）"
    )
    cli.add_argument("--seed", type=int, default=20261210, help="全局随机种子")
    cli.add_argument("--worker-id", type=int, default=0, help="多进程采集时的 worker 编号，用于隔离局号和种子")
    cli.add_argument("--log-interval", type=float, default=10.0, help="日志打印时间间隔（秒）")
    args = cli.parse_args()
    if min(args.num_games, args.num_envs, args.shard_size, args.max_steps, args.max_teacher_paths) < 1:
        cli.error("num-games, num-envs, shard-size, max-steps and max-teacher-paths must be positive")
    if args.temperature < 0 or not 0.0 <= args.epsilon <= 1.0:
        cli.error("invalid temperature or epsilon")
    return args


def _next_matchup(rng: random.Random, num_decks: int, num_personas: int) -> tuple[int, int, int, tuple[int, int]]:
    deck_a = rng.randrange(num_decks)
    deck_b = rng.randrange(num_decks)
    seed = rng.getrandbits(63) or 1
    personas = (rng.randrange(num_personas), rng.randrange(num_personas))
    return deck_a, deck_b, seed, personas


def main() -> None:
    """运行多槽稳态并发采集并按整局边界写出压缩 V4 分片"""
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ext = bridge(training=False)
    pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), args.num_envs, known_to_viewer=True)
    if args.personas.is_file():
        pool.load_personas(args.personas.read_text(encoding="utf-8"))

    num_decks = len(pool.deck_ids)
    persona_names = list(pool.persona_names)
    num_personas = len(persona_names)
    pack_sha256 = _sha256_file(args.pack)
    card_ids_sha256 = compute_card_ids_sha256(pool.card_ids)

    rng = random.Random(args.seed + args.worker_id * 1_000_003)
    next_game_id = args.worker_id * 10_000_000

    init_games = []
    init_personas = []
    slot_game_ids = [0] * args.num_envs
    slot_steps = [0] * args.num_envs
    slot_buffers: list[list[FrameRecord]] = [[] for _ in range(args.num_envs)]

    for slot in range(args.num_envs):
        a, b, seed, p_pair = _next_matchup(rng, num_decks, num_personas)
        init_games.append((slot, a, b, seed))
        init_personas.append(p_pair)
        slot_game_ids[slot] = next_game_id
        next_game_id += 1
    pool.reset_slots(init_games, slot_personas=init_personas)

    shard_records: list[FrameRecord] = []
    shard_outcomes: list[float] = []
    shard_game_ids: list[int] = []
    shard_idx = 0
    written_shards: list[dict] = []

    completed_games = 0
    error_games = 0
    cap_games = 0
    total_decisions = 0
    kept_frames = 0
    total_soft_paths = 0
    explore_frames = 0
    forced_skipped = 0
    persona_counts: Counter[int] = Counter()
    start_time = time.perf_counter()
    last_log = start_time

    def flush_shard() -> None:
        nonlocal shard_idx
        if not shard_records:
            return
        shard_path = args.out_dir / f"shard_{shard_idx:04d}.npz"
        write_v4_shard(
            shard_path,
            shard_records,
            outcomes=shard_outcomes,
            game_ids=shard_game_ids,
            pack_sha256=pack_sha256,
            card_ids_sha256=card_ids_sha256,
        )
        written_shards.append(
            {
                "file": shard_path.name,
                "frames": len(shard_records),
                "games": len(set(shard_game_ids)),
                "size_bytes": shard_path.stat().st_size,
            }
        )
        shard_idx += 1
        shard_records.clear()
        shard_outcomes.clear()
        shard_game_ids.clear()

    while completed_games < args.num_games:
        batch = pool.tactical_observe_and_decide(
            temperature=args.temperature,
            epsilon=args.epsilon,
            legacy=args.legacy,
            use_slot_personas=True,
            max_teacher_paths=args.max_teacher_paths,
        )
        reset_list: list[int] = []

        for err_slot, _err_msg in batch["errors"]:
            error_games += 1
            slot_buffers[err_slot].clear()
            slot_steps[err_slot] = 0
            reset_list.append(int(err_slot))

        slot_records = split_tactical_batch(batch)
        actions: list[tuple[int, list[list[int]]]] = []
        for slot, rec in slot_records:
            slot_steps[slot] += 1
            total_decisions += 1
            if args.keep_forced or not rec.is_forced:
                slot_buffers[slot].append(rec)
                persona_counts[rec.persona_id] += 1
            else:
                forced_skipped += 1
            step_path = rec.step_path if rec.step_path is not None else rec.path_symbols
            actions.append((slot, step_path.tolist()))

        if actions:
            winners, step_errors = pool.step_resilient(actions)
            for (slot, _), winner, err in zip(actions, winners, step_errors, strict=True):
                if err is not None:
                    error_games += 1
                    slot_buffers[slot].clear()
                    slot_steps[slot] = 0
                    reset_list.append(slot)
                elif winner is not None:
                    if completed_games < args.num_games:
                        ep = slot_buffers[slot]
                        gid = slot_game_ids[slot]
                        if ep:
                            shard_records.extend(ep)
                            shard_outcomes.extend(1.0 if r.actor == winner else 0.0 for r in ep)
                            shard_game_ids.extend([gid] * len(ep))
                            kept_frames += len(ep)
                            total_soft_paths += sum(
                                len(r.path_lengths) if r.path_lengths is not None else 1 for r in ep
                            )
                            explore_frames += sum(1 for r in ep if r.is_random_explore)
                        completed_games += 1
                        if len(shard_records) >= args.shard_size:
                            flush_shard()
                    slot_buffers[slot].clear()
                    slot_steps[slot] = 0
                    reset_list.append(slot)
                elif slot_steps[slot] >= args.max_steps:
                    cap_games += 1
                    slot_buffers[slot].clear()
                    slot_steps[slot] = 0
                    reset_list.append(slot)

        if reset_list and completed_games < args.num_games:
            unique_resets = sorted(set(reset_list))
            repl_games = []
            repl_personas = []
            for slot in unique_resets:
                a, b, seed, p_pair = _next_matchup(rng, num_decks, num_personas)
                repl_games.append((slot, a, b, seed))
                repl_personas.append(p_pair)
                slot_game_ids[slot] = next_game_id
                next_game_id += 1
            pool.reset_slots(repl_games, slot_personas=repl_personas)

        now = time.perf_counter()
        if now - last_log >= args.log_interval or completed_games >= args.num_games:
            elapsed = max(now - start_time, 1e-6)
            print(
                f"[V4-Collect w{args.worker_id}] games={completed_games}/{args.num_games} "
                f"({completed_games / elapsed:.1f} g/s) frames={kept_frames} "
                f"({kept_frames / elapsed:.0f} f/s) shards={shard_idx} "
                f"err={error_games} cap={cap_games} forced_skip={forced_skipped}",
                flush=True,
            )
            last_log = now

    flush_shard()
    elapsed = time.perf_counter() - start_time
    manifest = {
        "feat_abi_version": "feat4",
        "pack_path": str(args.pack),
        "pack_sha256": pack_sha256,
        "card_ids_sha256": card_ids_sha256,
        "worker_id": args.worker_id,
        "seed": args.seed,
        "num_envs": args.num_envs,
        "temperature": args.temperature,
        "epsilon": args.epsilon,
        "max_teacher_paths": args.max_teacher_paths,
        "legacy": args.legacy,
        "keep_forced": args.keep_forced,
        "personas": persona_names,
        "persona_frame_counts": {persona_names[k]: v for k, v in sorted(persona_counts.items())},
        "completed_games": completed_games,
        "error_games": error_games,
        "cap_games": cap_games,
        "total_decisions": total_decisions,
        "kept_frames": kept_frames,
        "avg_soft_paths_per_frame": round(total_soft_paths / max(kept_frames, 1), 3),
        "explore_frame_ratio": round(explore_frames / max(kept_frames, 1), 4),
        "forced_skipped": forced_skipped,
        "num_shards": len(written_shards),
        "elapsed_seconds": round(elapsed, 2),
        "games_per_second": round(completed_games / max(elapsed, 1e-6), 2),
        "frames_per_second": round(kept_frames / max(elapsed, 1e-6), 1),
        "shards": written_shards,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / ".done").write_text("ok\n", encoding="utf-8")


if __name__ == "__main__":
    main()
