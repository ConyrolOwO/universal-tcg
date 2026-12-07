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

import _tcg_ai_bridge as bridge
import numpy as np
from _common import (
    ALLOC_KEYS,
    DEFAULT_DECKS_DIR,
    DEFAULT_PACK_PATH,
    DEFAULT_PERSONAS_PATH,
    PRIV_KEYS,
    PUB_KEYS,
    pack_set_traces,
    save_json,
)

from tcg_ai.contracts import ChoiceSchemaKind
from tcg_ai.inference.service import SetActionTrace


class _SampleRows:
    """使用逐列预分配数组记录轨迹或已完成分片"""

    def __init__(self, initial_capacity: int) -> None:
        self.initial_capacity = initial_capacity
        self.count = 0
        self.columns: dict[str, np.ndarray] = {}

    def append(self, source: dict[str, np.ndarray], start: int, end: int) -> None:
        new_count = self.count + end - start
        target = slice(self.count, new_count)
        for key, values in source.items():
            column = self.columns.get(key)
            dims = values.shape[1:]
            if column is not None and len(column) >= new_count and column.shape[1:] == dims:
                column[target] = values[start:end]
                continue
            fill = -1 if key == "teacher_set_indices" else 0
            if (
                column is None
                or len(column) < new_count
                or any(old < new for old, new in zip(column.shape[1:], dims, strict=True))
            ):
                capacity = max(new_count, self.initial_capacity if column is None else 2 * len(column))
                shape = dims if column is None else tuple(map(max, zip(column.shape[1:], dims, strict=True)))
                dtype = np.float16 if values.dtype == np.float32 and key != "outcome" else values.dtype
                grown = np.empty((capacity, *shape), dtype=dtype)
                if column is not None and self.count:
                    grown[: self.count] = fill
                    prior = (slice(0, self.count), *(slice(0, size) for size in column.shape[1:]))
                    grown[prior] = column[: self.count]
                self.columns[key] = column = grown
            if column.shape[1:] != dims:
                column[target] = fill
            dest = (target, *(slice(0, size) for size in dims))
            column[dest] = values[start:end]
        self.count = new_count


def _flush_shard(out_dir: Path, shard_idx: int, rows: _SampleRows) -> Path:
    """将已完赛的整局样本压缩写入单个 `.npz` 分片"""

    shard_path = out_dir / f"shard_{shard_idx:04d}.npz"
    np.savez_compressed(shard_path, **{k: arr[: rows.count] for k, arr in rows.columns.items()})
    rows.count = 0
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

    per_slot_buf = [_SampleRows(32) for _ in range(args.num_envs)]
    ready_rows = _SampleRows(args.shard_size)
    shard_paths: list[str] = []
    shard_idx = 0

    completed_games = 0
    natural_wins = [0, 0]
    cap_games = 0
    dropped_error_games = 0
    total_samples = 0
    set_samples = 0
    total_folded = 0
    deck_games = [0] * num_decks
    persona_games = [0] * num_personas

    t0 = time.perf_counter()
    while completed_games < args.num_games:
        pub = pool.observe_public()
        priv = pool.observe_privileged()
        acts = pool.select_tactical_actions(args.temperature, args.epsilon)

        done_before = pub["done"]
        schema_before = pub["choice_schema_kind"]
        trainable = ~done_before & (
            (schema_before == ChoiceSchemaKind.OPTION) | (schema_before == ChoiceSchemaKind.SET)
        )
        teachers = np.full(args.num_envs, -1, dtype=np.int16)
        traces: list[SetActionTrace | None] = [None] * args.num_envs
        for slot_id in np.flatnonzero(trainable).tolist():
            kind, payload = acts[slot_id]
            if kind == "option":
                teachers[slot_id] = int(payload)
            elif kind == "set":
                picked = tuple(sorted(payload))
                masks = []
                stops = []
                for step in range(len(picked) + 1):
                    mask, can_stop = pool.set_prefix_legality(slot_id, list(picked[:step]))
                    masks.append(tuple(mask))
                    stops.append(can_stop)
                    if step < len(picked) and not mask[picked[step]]:
                        raise RuntimeError("Set 教师选择不在原生前缀掩码中")
                if not stops[-1]:
                    raise RuntimeError("Set 教师在不允许停止的原生前缀结束")
                traces[slot_id] = (picked, tuple(masks), tuple(stops))
            else:
                trainable[slot_id] = False
        sample_columns = {
            **{key: pub[key] for key in (*PUB_KEYS, *ALLOC_KEYS)},
            **{key: priv[key] for key in PRIV_KEYS},
            "teacher_action": teachers,
            **pack_set_traces(traces),
        }
        for slot_id in np.flatnonzero(trainable).tolist():
            per_slot_buf[slot_id].append(sample_columns, slot_id, slot_id + 1)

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
                    seat_outcomes = (0.0, 0.0)

                if buf.count:
                    outcomes = np.asarray(seat_outcomes, dtype=np.float32)[buf.columns["acting_seat"][: buf.count]]
                    ready_rows.append({**buf.columns, "outcome": outcomes}, 0, buf.count)
                    total_samples += buf.count
                    set_samples += int(np.count_nonzero(buf.columns["teacher_action"][: buf.count] < 0))

                # 整局写入同一个分片，让训练/验证按片切分时不会共享一局的前后帧。
                if ready_rows.count >= args.shard_size:
                    sp = _flush_shard(args.out_dir, shard_idx, ready_rows)
                    shard_paths.append(sp.name)
                    shard_idx += 1
                    dt = max(time.perf_counter() - t0, 1e-6)
                    print(
                        f"[Stage1 Collect] shard={shard_idx} games={completed_games}/{args.num_games} "
                        f"samples={total_samples} ({completed_games / dt:.1f} games/s)",
                        flush=True,
                    )

            buf.count = 0
            nda, ndb, nseed, np0, np1 = next_assignment()
            slot_meta[slot_id] = (nda, ndb, np0, np1)
            reset_queue.append((slot_id, nda, ndb, nseed, np0, np1))

        if reset_queue and completed_games < args.num_games:
            pool.reset_slots(reset_queue)

    if ready_rows.count:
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
        "set_samples": set_samples,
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
