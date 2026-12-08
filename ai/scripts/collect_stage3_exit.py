"""用纯公开 MCTS 自博弈采集 Stage 3 ExIt 策略和价值监督"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

import _tcg_ai_bridge as bridge
import numpy as np
from _common import (
    AI_ROOT,
    ALLOC_KEYS,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    DEFAULT_PERSONAS_PATH,
    PUB_KEYS,
    load_card_table,
    load_public_net_from_weights,
    pack_set_traces,
    resolve_device,
    save_json,
)

from tcg_ai.contracts import MAX_CANDIDATES, ChoiceSchemaKind, ModelConfig, PublicObsBatch
from tcg_ai.inference.service import PublicInferenceService
from tcg_ai.search import SEARCH_BUDGETS, MctsSearchEngine

if TYPE_CHECKING:
    from tcg_ai.inference.service import SetActionTrace
    from tcg_ai.search.mcts import BridgeAction, MctsSearchOutput


class _SampleRows:
    """按列预分配样本空间，并按需扩展 Set 前缀的存储宽度"""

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
            shape = dims if column is None else tuple(map(max, zip(column.shape[1:], dims, strict=True)))
            fill = -1 if key == "teacher_set_indices" else 0
            if column is None or len(column) < new_count or column.shape[1:] != shape:
                capacity = max(new_count, self.initial_capacity if column is None else 2 * len(column))
                dtype = (
                    np.float16
                    if values.dtype == np.float32 and key not in {"search_value", "outcome"}
                    else values.dtype
                )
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


@dataclass
class _Game:
    main_seat: int | None
    rows: _SampleRows
    decisions: list[int] = field(default_factory=lambda: [0, 0])


def _flush_shard(out_dir: Path, shard_idx: int, rows: _SampleRows) -> str:
    path = out_dir / f"shard_{shard_idx:04d}.npz"
    with NamedTemporaryFile(dir=out_dir, suffix=".tmp", delete=False) as temporary:
        tmp_path = Path(temporary.name)
    try:
        with tmp_path.open("wb") as output:
            np.savez_compressed(output, **{key: values[: rows.count] for key, values in rows.columns.items()})
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    rows.count = 0
    return path.name


def _select_action(
    result: MctsSearchOutput, game: _Game, seat: int, sample_moves: int, temperature: float, rng: random.Random
) -> BridgeAction:
    policy = result["improved_policy"]
    best = result["best_action"]
    # 唯一 Option 已在搜索前跳过，其余 Option 必须计入开局步数，即使搜索分布退化。
    if best[0] == "option" or len(policy) > 1:
        game.decisions[seat] += 1
        if game.decisions[seat] <= sample_moves:
            positive = [(action, math.log(prob)) for action, prob in policy if prob > 0.0 and math.isfinite(prob)]
            if positive:
                actions, log_probs = zip(*positive, strict=True)
                max_logp = max(log_probs)
                weights = [math.exp((logp - max_logp) / temperature) for logp in log_probs]
                return rng.choices(actions, weights=weights, k=1)[0]
    return best


def _option_policy(result: MctsSearchOutput, cand_mask: np.ndarray, target: np.ndarray) -> int:
    best_kind, best_index = result["best_action"]
    if (
        best_kind != "option"
        or not isinstance(best_index, int)
        or not 0 <= best_index < len(cand_mask)
        or not cand_mask[best_index]
    ):
        raise RuntimeError("MCTS 为 Option 选票返回了非法最优动作")
    for (kind, index), probability in result["improved_policy"]:
        if kind == "option" and isinstance(index, int) and 0 <= index < len(cand_mask) and cand_mask[index]:
            target[index] += probability
    mass = float(target.sum())
    if not math.isfinite(mass) or mass <= 0.0:
        raise RuntimeError("MCTS 的 Option 策略没有合法概率质量")
    target /= mass
    return best_index


def _set_trace(pool: bridge.RiftboundEnvPool, slot_id: int, action: BridgeAction) -> SetActionTrace:
    kind, payload = action
    if kind != "set" or not isinstance(payload, list):
        raise RuntimeError("MCTS 为 Set 选票返回了不匹配的动作")
    picked = tuple(int(index) for index in payload)
    masks: list[tuple[bool, ...]] = []
    stops: list[bool] = []
    for step in range(len(picked) + 1):
        mask, can_stop = pool.set_prefix_legality(slot_id, list(picked[:step]))
        masks.append(tuple(mask))
        stops.append(can_stop)
        if step < len(picked) and not mask[picked[step]]:
            raise RuntimeError("MCTS 的 Set 选择不在原生前缀掩码中")
    if not stops[-1]:
        raise RuntimeError("MCTS 在不允许停止的 Set 原生前缀结束")
    return picked, tuple(masks), tuple(stops)


def parse_args() -> argparse.Namespace:
    """解析纯公开 ExIt 自博弈采集参数"""
    parser = argparse.ArgumentParser(description="Stage 3 ExIt 纯公开 MCTS 自博弈采集")
    parser.add_argument("--weights", type=Path, required=True, help="主战体权重（.safetensors 或 .pt）")
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v2_tiny.yaml")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--personas", type=Path, default=DEFAULT_PERSONAS_PATH)
    parser.add_argument("--device", default="auto", help="auto、cpu 或 CUDA 设备（例如 cuda:1）")
    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 编译公开模型前向")
    parser.add_argument("--search-budget", choices=tuple(SEARCH_BUDGETS), default="ex-it-train", help="主战体搜索档位")
    parser.add_argument("--search-worlds", type=int)
    parser.add_argument("--search-sims", type=int)
    parser.add_argument("--search-deadline-ms", type=int)
    parser.add_argument("--search-risk-lambda", type=float)
    parser.add_argument("--search-vote-mode", choices=("improved", "visits"))
    parser.add_argument("--search-c-scale", type=float)
    parser.add_argument("--search-c-puct", type=float)
    parser.add_argument("--sample-moves", type=int, default=12, help="每席前若干非强迫决策按搜索策略采样")
    parser.add_argument("--sample-temperature", type=float, default=1.0)
    parser.add_argument("--opponent-weights", type=Path, help="历史对手权重，须与主战体具有相同模型配置")
    parser.add_argument("--opponent-prob", type=float, default=0.0, help="每局匹配历史对手的概率")
    parser.add_argument(
        "--opponent-search-budget",
        choices=("none", *SEARCH_BUDGETS),
        default="none",
        help="历史对手搜索档位，沿用该档位自身参数",
    )
    parser.add_argument("--num-games", type=int, default=1000, help="目标无错误完赛局数")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--shard-size", type=int, default=16384, help="分片最小样本条数，末片和整局边界除外")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--worker-id", type=int, help="采集进程编号，指定后写入 worker_<id> 子目录")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if min(args.num_games, args.num_envs, args.shard_size) < 1:
        parser.error("局数、环境槽位数和分片大小必须为正数")
    if args.sample_moves < 0 or not math.isfinite(args.sample_temperature) or args.sample_temperature <= 0.0:
        parser.error("采样步数须非负，采样温度须为有限正数")
    if not 0.0 <= args.opponent_prob <= 1.0:
        parser.error("--opponent-prob 必须在 [0, 1] 内")
    if args.opponent_weights is None and (args.opponent_prob > 0.0 or args.opponent_search_budget != "none"):
        parser.error("混合历史对手或指定其搜索预算时须提供 --opponent-weights")
    if args.worker_id is not None and args.worker_id < 0:
        parser.error("--worker-id 必须为非负整数")
    return args


def main() -> None:
    """执行稳态并发搜索自博弈，并按整局边界写出分片和统计"""
    args = parse_args()
    out_dir = args.out_dir if args.worker_id is None else args.out_dir / f"worker_{args.worker_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "collect_summary.json").exists() or any(out_dir.glob("shard_*.npz")):
        raise FileExistsError(f"采集输出目录已有分片或汇总，请使用新的输出目录：{out_dir}")
    num_envs = min(args.num_envs, args.num_games)
    device = resolve_device(args.device)
    rng = random.Random((args.seed << 32) + (args.worker_id or 0))
    search_rng = random.Random(rng.getrandbits(64))
    move_rng = random.Random(rng.getrandbits(64))
    pool = bridge.RiftboundEnvPool(
        str(args.pack_path),
        str(args.decks_dir),
        num_envs,
        enable_privileged=False,
        fold_forced_single=True,
        record_trace=False,
    )
    persona_names = pool.load_personas_yaml(args.personas.read_text(encoding="utf-8"))
    deck_count = len(pool.deck_ids())
    deck_pairs = [(a, b) for a in range(deck_count) for b in range(deck_count)]
    rng.shuffle(deck_pairs)
    pair_cursor = 0

    card_table = load_card_table(pool.card_ids(), args.emb_path)
    config = ModelConfig.from_yaml(args.model_config)

    def load_service(weights: Path) -> PublicInferenceService:
        net = load_public_net_from_weights(config, card_table, weights, device)
        if args.compile:
            net.enable_compile()
        return PublicInferenceService(net, device=device)

    engine = MctsSearchEngine(load_service(args.weights))
    historical_service = (
        load_service(args.opponent_weights) if args.opponent_prob > 0.0 and args.opponent_weights is not None else None
    )
    historical_engine = (
        MctsSearchEngine(historical_service)
        if historical_service is not None and args.opponent_search_budget != "none"
        else None
    )

    slot_rows = [_SampleRows(32) for _ in range(num_envs)]
    active: dict[int, _Game] = {}
    completed_games = error_games = cap_games = 0
    historical_main_seat_counts = [0, 0]

    def reset_slots(slots: list[int]) -> None:
        nonlocal pair_cursor
        remaining = args.num_games - completed_games - len(active)
        updates = []
        for slot in slots[:remaining]:
            if pair_cursor == len(deck_pairs):
                rng.shuffle(deck_pairs)
                pair_cursor = 0
            da, db = deck_pairs[pair_cursor]
            pair_cursor += 1
            main_seat = (
                rng.randrange(2) if historical_service is not None and rng.random() < args.opponent_prob else None
            )
            active[slot] = _Game(main_seat, slot_rows[slot])
            updates.append(
                (
                    slot,
                    da,
                    db,
                    rng.getrandbits(64),
                    rng.randrange(len(persona_names)),
                    rng.randrange(len(persona_names)),
                )
            )
        if updates:
            pool.reset_slots(updates)

    search_ms = 0.0
    search_sims = search_roots = zero_sim_roots = 0
    main_overrides = {
        "num_worlds": args.search_worlds,
        "sims_per_world": args.search_sims,
        "deadline_ms": args.search_deadline_ms,
        "risk_lambda": args.search_risk_lambda,
        "vote_mode": args.search_vote_mode,
        "c_scale": args.search_c_scale,
        "c_puct": args.search_c_puct,
    }

    def search(
        mcts: MctsSearchEngine, slots: list[int], budget: str, *, apply_overrides: bool = False
    ) -> list[MctsSearchOutput]:
        nonlocal search_ms, search_sims, search_roots, zero_sim_roots
        if not slots:
            return []
        started = time.perf_counter()
        _, results = mcts.select_batch_actions_mcts(
            pool,
            slots,
            budget,
            seed=search_rng.getrandbits(64),
            **(main_overrides if apply_overrides else {}),
        )
        search_ms += (time.perf_counter() - started) * 1000.0 * len(results)
        search_sims += sum(result["simulations_completed"] for result in results)
        zero_sim_roots += sum(result["simulations_completed"] == 0 for result in results)
        search_roots += len(results)
        return results

    ready_rows = _SampleRows(args.shard_size)
    shard_paths: list[str] = []
    total_samples = option_samples = set_samples = 0
    started = time.perf_counter()
    reset_slots(list(range(num_envs)))
    while active:
        pub = pool.observe_public()
        acts: list[BridgeAction] = [("option", 0)] * num_envs
        main_slots: list[int] = []
        historical_slots: list[int] = []
        for slot, game in active.items():
            if pub["done"][slot]:
                continue
            if pub["choice_schema_kind"][slot] == ChoiceSchemaKind.OPTION and pub["choice_candidate_count"][slot] == 1:
                acts[slot] = ("option", int(pub["cand_mask"][slot].argmax()))
            elif game.main_seat is None or game.main_seat == pub["acting_seat"][slot]:
                main_slots.append(slot)
            else:
                historical_slots.append(slot)

        results = search(engine, main_slots, args.search_budget, apply_overrides=True)
        if main_slots:
            policies = np.zeros((num_envs, MAX_CANDIDATES), dtype=np.float32)
            policy_valid = np.zeros(num_envs, dtype=bool)
            best_options = np.full(num_envs, -1, dtype=np.int16)
            search_values = np.zeros(num_envs, dtype=np.float32)
            traces: list[SetActionTrace | None] = [None] * num_envs
            for slot, result in zip(main_slots, results, strict=True):
                action = _select_action(
                    result,
                    active[slot],
                    int(pub["acting_seat"][slot]),
                    args.sample_moves,
                    args.sample_temperature,
                    move_rng,
                )
                acts[slot] = action
                search_values[slot] = np.clip(2.0 * result["search_winrate"] - 1.0, -1.0, 1.0)
                # 回退的先验仍可驱动对局，该步只保留价值样本。
                if result["simulations_completed"] == 0:
                    continue
                schema = pub["choice_schema_kind"][slot]
                if schema == ChoiceSchemaKind.OPTION:
                    best_options[slot] = _option_policy(result, pub["cand_mask"][slot], policies[slot])
                    policy_valid[slot] = True
                elif schema == ChoiceSchemaKind.SET:
                    traces[slot] = _set_trace(pool, slot, result["best_action"])

            sample_columns = {
                **{key: pub[key] for key in (*PUB_KEYS, *ALLOC_KEYS)},
                **pack_set_traces(traces),
                "search_policy": policies,
                "search_policy_valid": policy_valid,
                "search_best_option": best_options,
                "search_value": search_values,
            }
            for slot in main_slots:
                active[slot].rows.append(sample_columns, slot, slot + 1)

        if historical_engine is not None:
            results = search(historical_engine, historical_slots, args.opponent_search_budget)
            for slot, result in zip(historical_slots, results, strict=True):
                acts[slot] = _select_action(
                    result,
                    active[slot],
                    int(pub["acting_seat"][slot]),
                    args.sample_moves,
                    args.sample_temperature,
                    move_rng,
                )
        elif historical_service is not None and historical_slots:
            raw = {key: values[historical_slots] for key, values in pub.items()}
            historical_actions, _, _ = historical_service.select_batch_actions(
                PublicObsBatch.from_bridge_dict(raw, device=device), greedy=True, pool=pool, slot_ids=historical_slots
            )
            for slot, action in zip(historical_slots, historical_actions, strict=True):
                acts[slot] = action

        step_out = pool.step(acts)
        finished = [slot for slot in active if step_out["done"][slot]]
        for slot in finished:
            game = active.pop(slot)
            rows = game.rows
            if step_out["errors"][slot] is not None:
                error_games += 1
                rows.count = 0
                continue

            completed_games += 1
            if game.main_seat is not None:
                historical_main_seat_counts[game.main_seat] += 1
            rewards = np.array([step_out["reward_seat_0"][slot], step_out["reward_seat_1"][slot]], dtype=np.float32)
            cap_games += int(not rewards.any())
            if rows.count:
                outcomes = rewards[rows.columns["acting_seat"][: rows.count]]
                ready_rows.append({**rows.columns, "outcome": outcomes}, 0, rows.count)
                total_samples += rows.count
                option_samples += int(np.count_nonzero(rows.columns["search_policy_valid"][: rows.count]))
                set_samples += int(np.count_nonzero(rows.columns["set_step_can_stop"][: rows.count].any(axis=1)))
            rows.count = 0

            # 先追加整局，再判断大小，训练和验证可以安全地按整片切分。
            if ready_rows.count >= args.shard_size:
                shard_paths.append(_flush_shard(out_dir, len(shard_paths), ready_rows))
                print(
                    f"[Stage3 Collect] shards={len(shard_paths)} games={completed_games}/{args.num_games} "
                    f"samples={total_samples} errors={error_games}",
                    flush=True,
                )
        reset_slots(finished)

    if ready_rows.count:
        shard_paths.append(_flush_shard(out_dir, len(shard_paths), ready_rows))
    elapsed = time.perf_counter() - started
    summary = {
        "completed_games": completed_games,
        "error_games": error_games,
        "cap_games": cap_games,
        "total_samples": total_samples,
        "option_samples": option_samples,
        "set_samples": set_samples,
        "value_only_samples": total_samples - option_samples - set_samples,
        "mean_search_ms": search_ms / max(search_roots, 1),
        "mean_search_sims": search_sims / max(search_roots, 1),
        "zero_sim_roots": zero_sim_roots,
        "elapsed_seconds": elapsed,
        "games_per_second": completed_games / max(elapsed, 1e-6),
        "historical_games": sum(historical_main_seat_counts),
        "historical_main_seat_counts": historical_main_seat_counts,
        "shards": shard_paths,
    }
    save_json(out_dir / "collect_summary.json", summary)
    print(
        f"[Stage3 Collect] games={completed_games} cap={cap_games} errors={error_games} "
        f"samples={total_samples} shards={len(shard_paths)} -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
