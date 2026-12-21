"""真实赛事完整对局，分报纯网、搜索、教师与双分母遥测。"""

from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from tcg_ai.common.checkpoint.weights import load_v4_belief_safetensors, load_v4_inference_safetensors
from tcg_ai.common.feat4 import adapt_batch, enumerate_actions, evaluate_mcts_wave
from tcg_ai.common.features.rules import Feat4Rules, add_rule_arguments
from tcg_ai.common.inference.policy import sample_belief_worlds
from tcg_ai.common.training.runtime import (
    DEFAULT_OUT,
    ROOT,
    build_belief_model,
    build_model,
    inference_config,
    parser,
    report,
    setup,
)
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_options import PROFILES
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_options import options as profile_options


@torch.inference_mode()
def _policy(pool, obs, model, device):
    paths, offsets, masks = enumerate_actions(pool, obs)
    world = model(adapt_batch(obs, device=device, config=model.config))
    logp = model.decoder.score_sequences(world, paths, offsets, masks).log_pi
    # 随机按完整策略采样，避免未训练的确定性策略反复选择同一可逆操作。
    i = int(torch.multinomial(logp.exp(), 1).item())
    start, end = paths["offsets"][i : i + 2]
    return paths["symbols"][start:end].tolist(), len(logp)


def _search(ext, pool, model, options, worlds, seed, timings, elapsed_us, belief_net, *, stable_beam=False):
    started = perf_counter_ns()
    assignments = None
    if belief_net is not None:
        assignments = [sample_belief_worlds(belief_net, pool, 0, worlds, seed, timings=timings)]
    # 显式确定化消耗同一个请求时钟。Rust 也会在超时后完成全部显式世界的校验。
    search = ext.Feat4MctsBatchSearch(
        pool,
        [0],
        num_worlds=worlds,
        assignments=assignments,
        seed=seed,
        options=options,
        elapsed_us=elapsed_us + (perf_counter_ns() - started) // 1000,
    )
    timings["belief_and_root_init_us"] += (perf_counter_ns() - started) // 1000
    while not search.is_done():
        wave = search.observe_leaves()
        if not wave["rows"] and search.is_done():
            break
        start = perf_counter_ns()
        try:
            replies = evaluate_mcts_wave(model, search, wave, timings=timings, stable_beam=stable_beam)
        except ValueError as exc:
            if str(exc) != "search deadline reached" or not search.is_done():
                raise
            break
        timings["network_us"] += (perf_counter_ns() - start) // 1000
        search.apply_leaf_evaluations(replies)
    (row,) = search.finish()
    timings["worlds_requested"] += worlds
    timings["worlds_validated"] += row["worlds_validated"]
    if assignments is not None and row["worlds_validated"] != worlds:
        raise RuntimeError("incomplete validation of explicit belief worlds")
    for key in ("world_validate_us", "encode_us", "tree_advance_us", "total_us", "quiescence_steps", "completed_sims"):
        timings[key] += row[key]
    if row["best_action"] is None:
        raise RuntimeError("search returned no native action")
    return row


def _series(ext, pool, model, args, mode, teacher, games, worlds, options, belief_net):
    counts, timings = Counter(), Counter()
    rules = Feat4Rules.from_args(args)
    rules.check_pool(pool)
    replays = []
    winners, latencies, belief_latencies = [], [], []
    for key in (
        "pack_h2d_us",
        "encoder_us",
        "beam_us",
        "teacher_forcing_us",
        "forced_us",
        "belief_plan_us",
        "belief_net_us",
        "belief_materialize_us",
        "worlds_validated",
        "worlds_requested",
    ):
        timings[key] = 0
    for game in range(games):
        deck = game % len(pool.deck_ids)
        pool.reset([(deck, (deck + 1) % len(pool.deck_ids), args.seed + game)])
        history = []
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
                    before = timings["belief_net_us"]
                    row = _search(
                        ext,
                        pool,
                        model,
                        options,
                        worlds,
                        args.seed + game * 4096 + ply,
                        timings,
                        elapsed_us,
                        belief_net,
                        stable_beam=args.stable_beam,
                    )
                    if belief_net is not None:
                        belief_latencies.append(timings["belief_net_us"] - before)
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
            if args.record_replays:
                history.append(np.asarray(actions[0][1]).tolist())
            if winner is not None:
                winners.append(int(winner == seat))
                if args.record_replays:
                    replays.append(
                        {
                            "action_rules": rules.metadata(),
                            "search_options": options,
                            "stable_beam": getattr(args, "stable_beam", False),
                            "decks": [pool.deck_ids[deck], pool.deck_ids[(deck + 1) % len(pool.deck_ids)]],
                            "seed": args.seed + game,
                            "first_seat": None,
                            "history": history,
                            "winner": int(winner),
                        }
                    )
                break
        else:
            raise RuntimeError("arena game exceeded 4096 requests without an outcome")
    return {
        **({"replays": replays} if args.record_replays else {}),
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
        "belief_net_mean_us": float(np.mean(belief_latencies)) if belief_latencies else None,
        "belief_net_p50_us": float(np.median(belief_latencies)) if belief_latencies else None,
        "belief_net_p95_us": float(np.percentile(belief_latencies, 95)) if belief_latencies else None,
        "timing_totals": dict(timings),
    }


def main():
    """按相同对局种子比较纯网与含静态延伸的搜索，对每种教师分别统计"""
    cli = parser(__doc__)
    add_rule_arguments(cli)
    cli.add_argument("--g0-profile", choices=PROFILES, help="显式使用 G0 对照配置，自动启用稳定 Beam")
    cli.add_argument("--stable-beam", action="store_true", help="使用固定批布局重评分")
    cli.add_argument("--record-replays", action="store_true", help="在 arena.json 中逐局保存全部原生提交及动作配置")
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--belief-checkpoint", type=Path, help="独立校准 Belief 权重，启用显式多世界搜索")
    cli.add_argument("--games", type=int)
    cli.add_argument("--teacher", choices=("both", "tactical", "legacy_tactical"), default="both")
    cli.add_argument("--worlds", type=int)
    cli.add_argument("--sims", type=int)
    cli.add_argument("--quiescence-depth", type=int)
    cli.add_argument("--deadline-ms", type=int, default=2000)
    cli.set_defaults(out_dir=None)
    args = cli.parse_args()
    if args.g0_profile:
        if args.g0_profile == "A" and (args.fold_equivalent_runes or args.skip_forced):
            cli.error("A 对照不启用折叠与跳过，需单独配置时请省略 --g0-profile")
        args.fold_equivalent_runes = args.skip_forced = args.g0_profile != "A"
        args.stable_beam = True
    if args.out_dir is None:
        args.out_dir = ROOT / "target/feat43-review/arena" if args.belief_checkpoint else DEFAULT_OUT
    checkpoint = args.checkpoint or args.out_dir / "bc.safetensors"
    cfg = inference_config(checkpoint)
    ext, pool = setup(args, model_config=cfg)
    rules = Feat4Rules.from_args(args)
    model, metadata = build_model(pool, args, model_config=cfg)
    load_v4_inference_safetensors(checkpoint, model, **metadata)
    belief_net = None
    if args.belief_checkpoint is not None:
        # 实例化独立网络不改变纯网与换牌基准的随机序列。
        with torch.random.fork_rng(devices=[]):
            belief_net, hashes = build_belief_model(pool, args)
            load_v4_belief_safetensors(args.belief_checkpoint, belief_net, **hashes)
    games = args.games if args.games is not None else (1 if args.smoke else 8)
    worlds = args.worlds if args.worlds is not None else (1 if args.smoke and belief_net is None else 16)
    sims = args.sims if args.sims is not None else (1 if args.smoke else 64)
    if min(games, worlds, sims, args.deadline_ms) < 1:
        cli.error("games, worlds, sims and deadline must be positive")
    options = dict(
        sims_per_world=sims,
        quiescence_depth=2,
        deadline_ms=args.deadline_ms,
        max_depth=2 if args.smoke else 64,
        **rules.search_options(),
    )
    if args.g0_profile:
        options = profile_options(args.g0_profile, sims, args.deadline_ms)
    if args.quiescence_depth is not None:
        options["quiescence_depth"] = args.quiescence_depth
    teachers = ["tactical", "legacy_tactical"] if args.teacher == "both" else [args.teacher]
    results = [
        _series(ext, pool, model, args, mode, teacher, games, worlds, options, belief_net)
        for teacher in teachers
        for mode in ("policy", "mcts")
    ]
    report(
        args.out_dir / "arena.json",
        results=results,
        action_rules=rules.metadata(),
        stable_beam=args.stable_beam,
        g0_profile=args.g0_profile,
        options=options,
        worlds=worlds,
        checkpoint=str(checkpoint),
        **({"use_deck_summary": True, "own_deck_only": cfg.own_deck_only} if cfg.use_deck_summary else {}),
        belief_checkpoint=str(args.belief_checkpoint) if args.belief_checkpoint is not None else None,
    )


if __name__ == "__main__":
    main()
