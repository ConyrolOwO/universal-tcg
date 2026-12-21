"""Stage 1 通用底层启发式 + 多风格人格并发轨迹采集脚本

通过 Rust Rayon `RiftboundEnvPool` 在全部 36 套赛事构筑上满载并发采样，
采用单槽自动重置（零长尾空转）、4 种正交全局风格人格随机配对以及 Softmax 温度/ε 探索，
为 Stage 1 轻度高熵 BC 生成带精确终局胜负标签的分片训练集。
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from tcg_ai.common.cli.flat import bridge
from tcg_ai.common.cli.sampling import (
    ALLOC_KEYS,
    DEFAULT_DECKS_DIR,
    DEFAULT_PACK_PATH,
    DEFAULT_PERSONAS_PATH,
    PRIV_KEYS,
    PUB_KEYS,
    pack_allocate_actions,
    pack_pointer_traces,
    save_json,
)
from tcg_ai.common.features.contracts import (
    FEAT_ABI_VERSION,
    ChoiceSchemaKind,
    TerminalStatus,
    compute_card_ids_sha256,
    compute_file_sha256,
)
from tcg_ai.common.inference.service import SetActionTrace
from tcg_ai.common.training.learner.tempo import backfill_aux_tempo, classify_terminal, terminal_outcomes

_FULL_PRECISION_KEYS = {"teacher_policy", "outcome", "aux_tempo_target"}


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
                dtype = np.float16 if values.dtype == np.float32 and key not in _FULL_PRECISION_KEYS else values.dtype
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


def _flush_shard(out_dir: Path, shard_idx: int, rows: _SampleRows, abi: dict[str, str]) -> Path:
    """将已完赛的整局样本压缩写入单个 `.npz` 分片"""

    shard_path = out_dir / f"shard_{shard_idx:04d}.npz"
    np.savez_compressed(shard_path, **abi, **{k: arr[: rows.count] for k, arr in rows.columns.items()})
    rows.count = 0
    return shard_path


def parse_args() -> argparse.Namespace:
    """解析 Stage 1 数据采集命令行参数"""
    parser = argparse.ArgumentParser(description="Stage 1 通用底层启发式多风格并发轨迹采集")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH, help="v136 .tcgpak 路径")
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR, help="36 套赛事构筑目录")
    parser.add_argument("--personas", type=Path, default=DEFAULT_PERSONAS_PATH, help="全局风格人格 YAML 路径")
    parser.add_argument("--out-dir", type=Path, required=True, help="分片输出目录")
    parser.add_argument("--num-games", type=int, default=1000, help="目标有效完赛局数")
    parser.add_argument("--num-envs", type=int, default=72, help="Rayon 并发环境槽位数")
    parser.add_argument("--temperature", type=float, default=0.85, help="Softmax 采样温度")
    parser.add_argument("--epsilon", type=float, default=0.10, help="ε 均匀随机探索比例")
    parser.add_argument("--shard-size", type=int, default=16384, help="每个 `.npz` 分片样本条数")
    parser.add_argument("--seed", type=int, default=20261206, help="全局随机种子")
    parser.add_argument("--expose-mulligan", action="store_true", help="启用可记录的开局调度选票")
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
        expose_mulligan=args.expose_mulligan,
    )
    abi = {
        "feat_abi_version": FEAT_ABI_VERSION,
        "pack_sha256": compute_file_sha256(args.pack_path),
        "card_ids_sha256": compute_card_ids_sha256(pool.card_ids()),
    }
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
    draw_games = 0
    cap_games = 0
    dropped_error_games = 0
    total_samples = 0
    schema_counts = np.zeros(len(ChoiceSchemaKind), dtype=np.int64)
    total_folded = 0
    deck_games = [0] * num_decks
    persona_games = [0] * num_personas

    t0 = time.perf_counter()
    while completed_games < args.num_games:
        pub = pool.observe_public()
        priv = pool.observe_privileged()
        acts, teacher_policy, explored = pool.select_tactical_actions_with_policy(args.temperature, args.epsilon)

        done_before = pub["done"]
        schema_before = pub["choice_schema_kind"]
        trainable = ~done_before
        teachers = np.full(args.num_envs, -1, dtype=np.int16)
        traces: list[SetActionTrace | None] = [None] * args.num_envs
        active_slots = np.flatnonzero(trainable).tolist()
        for slot_id in active_slots:
            kind, payload = acts[slot_id]
            if kind == "option":
                teachers[slot_id] = int(payload)
            elif kind in {"set", "ordered"}:
                picked = tuple(sorted(payload) if kind == "set" else payload)
                masks = []
                stops = []
                for step in range(len(picked) + 1):
                    mask, can_stop = pool.set_prefix_legality(slot_id, list(picked[:step]))
                    masks.append(tuple(mask))
                    stops.append(can_stop)
                    if step < len(picked) and not mask[picked[step]]:
                        raise RuntimeError(f"{kind} 教师选择不在原生前缀掩码中")
                if not stops[-1]:
                    raise RuntimeError(f"{kind} 教师在不允许停止的原生前缀结束")
                traces[slot_id] = (picked, tuple(masks), tuple(stops))
            elif kind != "allocate":
                raise RuntimeError(f"未知教师动作类型 {kind!r}")
            if kind != ChoiceSchemaKind(int(schema_before[slot_id])).name.lower():
                raise RuntimeError(f"槽位 {slot_id} 的教师动作 {kind!r} 与原生选票类型不一致")
        sample_columns = {
            **{key: pub[key] for key in (*PUB_KEYS, *ALLOC_KEYS)},
            **{key: priv[key] for key in PRIV_KEYS},
            "teacher_action": teachers,
            "teacher_policy": np.asarray(teacher_policy, dtype=np.float32),
            "is_random_explore": np.asarray(explored, dtype=bool),
            "teacher_alloc_target": pack_allocate_actions(acts),
            **pack_pointer_traces(traces, schema_before == ChoiceSchemaKind.ORDERED),
        }
        for slot_id in active_slots:
            per_slot_buf[slot_id].append(sample_columns, slot_id, slot_id + 1)

        step_out = pool.step(acts)
        done_after = step_out["done"]
        r0 = step_out["reward_seat_0"]
        r1 = step_out["reward_seat_1"]
        folded = step_out["folded_steps"]
        errors = step_out["errors"]
        decisions = step_out["total_decisions"]
        total_folded += int(np.asarray(folded, dtype=np.int64).sum())

        reset_queue: list[tuple[int, int, int, int, int, int]] = []
        for slot_id in range(args.num_envs):
            status, winner = classify_terminal(
                bool(done_after[slot_id]),
                errors[slot_id],
                float(r0[slot_id]),
                float(r1[slot_id]),
                int(decisions[slot_id]),
            )
            if status is None:
                continue
            buf = per_slot_buf[slot_id]
            da, db, p0, p1 = slot_meta[slot_id]

            if status == TerminalStatus.ENGINE_ERROR:
                dropped_error_games += 1
            else:
                completed_games += 1
                deck_games[da] += 1
                deck_games[db] += 1
                persona_games[p0] += 1
                persona_games[p1] += 1
                if winner is not None:
                    natural_wins[winner] += 1
                elif status == TerminalStatus.RULE_DRAW:
                    draw_games += 1
                else:
                    cap_games += 1

                if buf.count:
                    acting_seat = buf.columns["acting_seat"][: buf.count]
                    global_feat = buf.columns["global_feat"][: buf.count]
                    # 折叠动作可能跨过回合边界。直接读终局公开的实际回合。
                    terminal_turn = (
                        int(json.loads(pool.describe_public_slot(slot_id))["turn"])
                        if status in {TerminalStatus.DECISIVE, TerminalStatus.RULE_DRAW}
                        else int(round(float(global_feat[-1, 0]) * 40))
                    )
                    outcomes, outcome_valid = terminal_outcomes(acting_seat, status, winner)
                    tempo_target, tempo_mask = backfill_aux_tempo(
                        global_feat,
                        acting_seat,
                        status,
                        winner,
                        terminal_turn,
                    )
                    ready_rows.append(
                        {
                            **buf.columns,
                            "game_id": np.full(buf.count, completed_games, dtype=np.uint64),
                            "outcome": outcomes,
                            "outcome_valid": outcome_valid,
                            "terminal_status": np.full(buf.count, status, dtype=np.uint8),
                            "aux_tempo_target": tempo_target,
                            "aux_tempo_mask": tempo_mask,
                        },
                        0,
                        buf.count,
                    )
                    total_samples += buf.count
                    schema_counts += np.bincount(
                        buf.columns["choice_schema_kind"][: buf.count], minlength=len(schema_counts)
                    )

                # 整局写入同一个分片，让训练/验证按片切分时不会共享一局的前后帧。
                if ready_rows.count >= args.shard_size:
                    sp = _flush_shard(args.out_dir, shard_idx, ready_rows, abi)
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
        sp = _flush_shard(args.out_dir, shard_idx, ready_rows, abi)
        shard_paths.append(sp.name)

    elapsed = time.perf_counter() - t0
    manifest = {
        **abi,
        "pack_path": str(args.pack_path),
        "decks_dir": str(args.decks_dir),
        "personas": persona_names,
        "temperature": args.temperature,
        "epsilon": args.epsilon,
        "expose_mulligan": args.expose_mulligan,
        "completed_games": completed_games,
        "natural_wins": natural_wins,
        "draw_games": draw_games,
        "cap_games": cap_games,
        "dropped_error_games": dropped_error_games,
        "total_samples": total_samples,
        **{f"{schema.name.lower()}_samples": int(schema_counts[schema]) for schema in ChoiceSchemaKind},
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
        f"(wins={natural_wins}, draw={draw_games}, cap={cap_games}, err_drop={dropped_error_games}) "
        f"| samples={total_samples} | {manifest['games_per_second']:.2f} games/s "
        f"({manifest['samples_per_second']:.1f} samp/s) | shards={len(shard_paths)} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
