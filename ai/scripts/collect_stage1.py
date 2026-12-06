"""Stage 1 通用底层启发式 + 多风格人格并发轨迹采集脚本

通过 Rust Rayon `RiftboundEnvPool` 在全部 36 套赛事构筑上满载并发采样，
采用单槽自动重置（零长尾空转）、4 种正交全局风格人格随机配对以及 Softmax 温度/ε 探索，
为 Stage 1 轻度高熵 BC 生成带精确终局胜负标签的分片训练集。
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import _tcg_ai_bridge as bridge
import numpy as np
from _common import (
    DEFAULT_DECKS_DIR,
    DEFAULT_PACK_PATH,
    DEFAULT_PERSONAS_PATH,
    PRIV_KEYS,
    PUB_KEYS,
    save_json,
)


def _flush_shard(out_dir: Path, shard_idx: int, rows: list[dict[str, Any]]) -> Path:
    """将内存缓冲的样本压缩写入单个 `.npz` 分片"""
    packed: dict[str, np.ndarray] = {}
    for k in (*PUB_KEYS, *PRIV_KEYS):
        arr = np.stack([r[k] for r in rows], axis=0)
        # 浮点张量以 float16 压缩落盘，大幅节省磁盘与 I/O（加载时由 contract 还原为 float32）
        if arr.dtype == np.float32:
            arr = arr.astype(np.float16)
        packed[k] = arr
    packed["teacher_action"] = np.asarray([r["teacher_action"] for r in rows], dtype=np.int16)
    packed["outcome"] = np.asarray([r["outcome"] for r in rows], dtype=np.float32)

    shard_path = out_dir / f"shard_{shard_idx:04d}.npz"
    np.savez_compressed(shard_path, **packed)
    return shard_path


def parse_args() -> argparse.Namespace:
    """解析 Stage 1 数据采集命令行参数"""
    parser = argparse.ArgumentParser(description="Stage 1 通用底层启发式多风格并发轨迹采集")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH, help="689 槽 .tcgpak 路径")
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR, help="36 套赛事构筑目录")
    parser.add_argument("--personas", type=Path, default=DEFAULT_PERSONAS_PATH, help="全局风格人格 YAML 路径")
    parser.add_argument("--out-dir", type=Path, required=True, help="分片输出目录")
    parser.add_argument("--num-games", type=int, default=1000, help="目标有效完赛局数")
    parser.add_argument("--num-envs", type=int, default=72, help="Rayon 并发环境槽位数")
    parser.add_argument("--temperature", type=float, default=0.85, help="Softmax 采样温度")
    parser.add_argument("--epsilon", type=float, default=0.10, help="ε 均匀随机探索比例")
    parser.add_argument("--shard-size", type=int, default=16384, help="每个 `.npz` 分片样本条数")
    parser.add_argument("--seed", type=int, default=20261206, help="全局随机种子")
    return parser.parse_args()


def main() -> None:
    """执行 Stage 1 多风格稳态并发采样并导出分片与清单"""
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    pool = bridge.RiftboundEnvPool(
        str(args.pack_path),
        str(args.decks_dir),
        args.num_envs,
        enable_privileged=True,
        fold_forced_single=True,
        record_trace=False,
    )
    persona_names = pool.load_personas_yaml(args.personas.read_text(encoding="utf-8"))
    deck_ids = pool.deck_ids()
    num_decks = len(deck_ids)
    num_personas = len(persona_names)

    # 预先洗牌全部有序配对，保证各构筑与先后手严格均匀覆盖
    ordered_pairs = [(i, j) for i in range(num_decks) for j in range(num_decks)]
    rng.shuffle(ordered_pairs)
    pair_cursor = 0
    next_seed = args.seed + 1

    def next_assignment() -> tuple[int, int, int, int, int]:
        nonlocal pair_cursor, next_seed
        if pair_cursor >= len(ordered_pairs):
            rng.shuffle(ordered_pairs)
            pair_cursor = 0
        da, db = ordered_pairs[pair_cursor]
        pair_cursor += 1
        seed = next_seed
        next_seed += 1
        p0 = rng.randrange(num_personas)
        p1 = rng.randrange(num_personas)
        return da, db, seed, p0, p1

    slot_meta: list[tuple[int, int, int, int]] = []
    init_updates: list[tuple[int, int, int, int, int, int]] = []
    for slot_id in range(args.num_envs):
        da, db, seed, p0, p1 = next_assignment()
        slot_meta.append((da, db, p0, p1))
        init_updates.append((slot_id, da, db, seed, p0, p1))
    pool.reset_slots(init_updates)

    per_slot_buf: list[list[dict[str, Any]]] = [[] for _ in range(args.num_envs)]
    ready_rows: list[dict[str, Any]] = []
    shard_paths: list[str] = []
    shard_idx = 0

    completed_games = 0
    natural_wins = [0, 0]
    cap_games = 0
    dropped_error_games = 0
    total_samples = 0
    total_folded = 0
    deck_games = [0] * num_decks
    persona_games = [0] * num_personas

    t0 = time.perf_counter()
    while completed_games < args.num_games:
        pub = pool.observe_public()
        priv = pool.observe_privileged()
        acts = pool.select_tactical_actions(args.temperature, args.epsilon)

        # 仅记录仍未终局且为 Option 决策的样本（同时保留原始多形态推进以维持完整真实轨迹）
        done_before = pub["done"]
        schema_before = pub["choice_schema_kind"]
        for slot_id in range(args.num_envs):
            if bool(done_before[slot_id]):
                continue
            kind, payload = acts[slot_id]
            if int(schema_before[slot_id]) == 0 and kind == "option":
                sample: dict[str, Any] = {k: pub[k][slot_id].copy() for k in PUB_KEYS}
                for pk in PRIV_KEYS:
                    sample[pk] = priv[pk][slot_id].copy()
                sample["teacher_action"] = int(payload)
                sample["seat"] = int(pub["acting_seat"][slot_id])
                per_slot_buf[slot_id].append(sample)

        step_out = pool.step(acts)
        done_after = step_out["done"]
        r0 = step_out["reward_seat_0"]
        r1 = step_out["reward_seat_1"]
        folded = step_out["folded_steps"]
        errors = step_out["errors"]
        total_folded += int(np.asarray(folded, dtype=np.int64).sum())

        reset_queue: list[tuple[int, int, int, int, int, int]] = []
        for slot_id in range(args.num_envs):
            if not bool(done_after[slot_id]):
                continue
            buf = per_slot_buf[slot_id]
            per_slot_buf[slot_id] = []
            da, db, p0, p1 = slot_meta[slot_id]

            if errors[slot_id] is not None:
                dropped_error_games += 1
            else:
                completed_games += 1
                deck_games[da] += 1
                deck_games[db] += 1
                persona_games[p0] += 1
                persona_games[p1] += 1
                if float(r0[slot_id]) > 0.5:
                    natural_wins[0] += 1
                    seat_outcomes = (1.0, -1.0)
                elif float(r1[slot_id]) > 0.5:
                    natural_wins[1] += 1
                    seat_outcomes = (-1.0, 1.0)
                else:
                    cap_games += 1
                    seat_outcomes = (-0.2, -0.2)

                for item in buf:
                    seat = item.pop("seat")
                    item["outcome"] = seat_outcomes[seat]
                    ready_rows.append(item)
                total_samples += len(buf)

                while len(ready_rows) >= args.shard_size:
                    batch = ready_rows[: args.shard_size]
                    ready_rows = ready_rows[args.shard_size :]
                    sp = _flush_shard(args.out_dir, shard_idx, batch)
                    shard_paths.append(sp.name)
                    shard_idx += 1

            nda, ndb, nseed, np0, np1 = next_assignment()
            slot_meta[slot_id] = (nda, ndb, np0, np1)
            reset_queue.append((slot_id, nda, ndb, nseed, np0, np1))

        if reset_queue and completed_games < args.num_games:
            pool.reset_slots(reset_queue)

    if ready_rows:
        sp = _flush_shard(args.out_dir, shard_idx, ready_rows)
        shard_paths.append(sp.name)

    elapsed = time.perf_counter() - t0
    manifest = {
        "pack_path": str(args.pack_path),
        "decks_dir": str(args.decks_dir),
        "personas": persona_names,
        "temperature": args.temperature,
        "epsilon": args.epsilon,
        "completed_games": completed_games,
        "natural_wins": natural_wins,
        "cap_games": cap_games,
        "dropped_error_games": dropped_error_games,
        "total_samples": total_samples,
        "total_folded_steps": total_folded,
        "elapsed_seconds": round(elapsed, 3),
        "games_per_second": round(completed_games / max(elapsed, 1e-6), 2),
        "samples_per_second": round(total_samples / max(elapsed, 1e-6), 1),
        "shards": shard_paths,
        "persona_seat_counts": dict(zip(persona_names, persona_games, strict=True)),
        "min_deck_appearances": min(deck_games),
        "max_deck_appearances": max(deck_games),
    }
    save_json(args.out_dir / "manifest.json", manifest)
    print(
        f"[Stage1 Collect] games={completed_games} "
        f"(wins={natural_wins}, cap={cap_games}, err_drop={dropped_error_games}) "
        f"| samples={total_samples} | {manifest['games_per_second']:.2f} games/s "
        f"({manifest['samples_per_second']:.1f} samp/s) | shards={len(shard_paths)} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
