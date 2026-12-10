"""真实赛事完整对局，分报纯网、搜索、教师与双分母遥测。"""

import sys
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4 import adapt_batch, enumerate_actions, evaluate_mcts_wave
from tcg_ai.v4.checkpoint import load_v4_inference_safetensors
from tcg_ai.v4.training.runtime import build_model, parser, report, setup


@torch.inference_mode()
def _policy(pool, obs, model, device):
    paths, offsets, masks = enumerate_actions(pool, obs)
    world = model(adapt_batch(obs, device=device))
    logp = model.decoder.score_sequences(world, paths, offsets, masks).log_pi
    # 随机按完整策略采样，避免未训练的确定性策略反复选择同一可逆操作。
    i = int(torch.multinomial(logp.exp(), 1).item())
    start, end = paths["offsets"][i : i + 2]
    return paths["symbols"][start:end].tolist(), len(logp)


def _search(ext, pool, model, options, worlds, seed, timings, elapsed_us):
    started = perf_counter_ns()
    search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=worlds, seed=seed, options=options, elapsed_us=elapsed_us)
    timings["belief_and_root_init_us"] += (perf_counter_ns() - started) // 1000
    while not search.is_done():
        wave = search.observe_leaves()
        start = perf_counter_ns()
        replies = evaluate_mcts_wave(model, search, wave, timings=timings)
        timings["network_us"] += (perf_counter_ns() - start) // 1000
        search.apply_leaf_evaluations(replies)
    (row,) = search.finish()
    for key in ("world_validate_us", "encode_us", "tree_advance_us", "total_us", "quiescence_steps", "completed_sims"):
        timings[key] += row[key]
    if row["best_action"] is None:
        raise RuntimeError("search returned no native action")
    return row


def _series(ext, pool, model, args, mode, teacher, games, worlds, options):
    counts, timings = Counter(), Counter()
    winners, latencies = [], []
    for key in ("pack_h2d_us", "encoder_us", "beam_us", "teacher_forcing_us", "forced_us"):
        timings[key] = 0
    for game in range(games):
        deck = game % len(pool.deck_ids)
        pool.reset([(deck, (deck + 1) % len(pool.deck_ids), args.seed + game)])
        seat = game % 2
        for ply in range(4096):
            start = perf_counter_ns()
            obs = pool.observe()
            if int(obs["frames"][0, 0]) != seat:
                actions = pool.tactical_actions(legacy=teacher == "legacy_tactical")
            else:
                elapsed_us = (perf_counter_ns() - start) // 1000
                timings["public_observe_us"] += elapsed_us
                use_search = mode == "mcts" and ply >= 2
                if use_search:
                    row = _search(ext, pool, model, options, worlds, args.seed + game * 4096 + ply, timings, elapsed_us)
                    path = row["best_action"]
                    forced = row["is_forced_single_action"]
                    counts["searchable"] += int(row["is_searchable_request"])
                    counts["full"] += int(row["is_searchable_request"] and row["reached_target_sims"])
                    counts["search_calls"] += 1
                    timeout = row["timed_out"]
                else:
                    path, width = _policy(pool, obs, model, args.device)
                    forced = width == 1
                    counts["opening"] += int(ply < 2)
                    # 引擎暂不支持换牌搜索。原生多动作开局仍进入全口径分母，绝不报为满模拟。
                    if mode == "mcts" and not forced:
                        counts["searchable"] += 1
                        counts["opening_multi"] += 1
                    timeout = False
                elapsed = (perf_counter_ns() - start) // 1000
                latencies.append(elapsed)
                if forced:
                    timings["forced_us"] += elapsed
                timings["request_us"] += elapsed
                counts["all"] += 1
                counts["forced"] += int(forced)
                counts["timeout"] += int(timeout or elapsed >= options["deadline_ms"] * 1000)
                actions = [(0, path)]
            (winner,) = pool.step(actions)
            if winner is not None:
                winners.append(int(winner == seat))
                break
        else:
            raise RuntimeError("arena game exceeded 4096 requests without an outcome")
    return {
        "mode": mode,
        "teacher": teacher,
        "games": games,
        "wins": sum(winners),
        "win_rate": sum(winners) / games,
        "engine_errors": 0,
        "requests": counts["all"],
        "opening_requests": counts["opening"],
        "timeout_count": counts["timeout"],
        "timeout_rate": counts["timeout"] / counts["all"],
        "forced_count": counts["forced"],
        "forced_rate": counts["forced"] / counts["all"],
        "search_calls": counts["search_calls"],
        "searchable_requests": counts["searchable"],
        "full_sims_count": counts["full"],
        "full_sims_rate": counts["full"] / counts["searchable"] if counts["searchable"] else None,
        "opening_multi_without_search": counts["opening_multi"],
        "p95_us": float(np.percentile(latencies, 95)),
        "p99_us": float(np.percentile(latencies, 99)),
        "timing_totals": dict(timings),
    }


def main():
    """按相同对局种子比较纯网与含静态延伸的搜索，对每种教师分别统计"""
    cli = parser(__doc__)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--games", type=int)
    cli.add_argument("--teacher", choices=("both", "tactical", "legacy_tactical"), default="both")
    cli.add_argument("--worlds", type=int)
    cli.add_argument("--sims", type=int)
    cli.add_argument("--quiescence-depth", type=int, default=2)
    cli.add_argument("--deadline-ms", type=int, default=2000)
    args = cli.parse_args()
    ext, pool = setup(args)
    model, metadata = build_model(pool, args)
    checkpoint = args.checkpoint or args.out_dir / "bc.safetensors"
    load_v4_inference_safetensors(checkpoint, model, **metadata)
    games = args.games if args.games is not None else (1 if args.smoke else 8)
    worlds = args.worlds if args.worlds is not None else (1 if args.smoke else 16)
    sims = args.sims if args.sims is not None else (1 if args.smoke else 64)
    if min(games, worlds, sims, args.deadline_ms) < 1:
        cli.error("games, worlds, sims and deadline must be positive")
    options = dict(
        sims_per_world=sims,
        quiescence_depth=args.quiescence_depth,
        deadline_ms=args.deadline_ms,
        max_depth=2 if args.smoke else 64,
    )
    teachers = ["tactical", "legacy_tactical"] if args.teacher == "both" else [args.teacher]
    results = [
        _series(ext, pool, model, args, mode, teacher, games, worlds, options)
        for teacher in teachers
        for mode in ("policy", "mcts")
    ]
    report(args.out_dir / "arena.json", results=results, options=options, worlds=worlds, checkpoint=str(checkpoint))


if __name__ == "__main__":
    main()
