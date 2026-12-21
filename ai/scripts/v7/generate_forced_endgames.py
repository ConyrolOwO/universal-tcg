"""高复杂度必胜残局自动生成、对抗验真与无损回放重开管线入口

四阶段流水线（零 LLM、零单卡硬编码、可跨 TCG 复用）：
1. Stage 1：在 `Feat4EnvPool` 上并发挖掘多源高复杂度母体残局（常规强自博弈 + 短步高温扰动 + 逆转回溯），
   并对母体执行规则合法的牌库顺序受控变异（方式 A `WorldPlan` 重采 + 方式 B 纯牌库序置换）。
2. Stage 2：在锁定完整物理世界（含精确牌库顺序与固定 RNG）下运行 L1 极速批初筛 + L2 单固定世界对抗 MCTS，
   并对提取的必胜主线执行独立高预算强搜索防守与关键防守窗反制分支穷举验真。
3. Stage 3：计算窄门反平庸占比、进攻方非强制步数、对手有效对抗次数、通用机制复合度、次序敏感度与
   未揭示牌库重洗敏感度（`deck_order_sensitivity`），按四维硬门禁与多样性去重过滤。
4. Stage 4：输出标准化 `manifest.json`、`puzzles.jsonl`、`snapshots.bin`，并在全新 `Feat4EnvPool` 上执行
   100% 确定性无损回放自检。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "ai") not in sys.path:
    sys.path.insert(0, str(ROOT / "ai"))
if str(ROOT / "ai/scripts/v7") not in sys.path:
    sys.path.insert(0, str(ROOT / "ai/scripts/v7"))

from endgame_common import (  # noqa: E402
    EndgameGenConfig,
    VerifiedPuzzle,
    load_endgame_assets,
    verify_endgame_dataset_replay,
    write_endgame_dataset,
)
from endgame_solver import (  # noqa: E402
    FunnelStats,
    L1CandidateResult,
    SolvedL2Candidate,
    harvest_and_mutate_candidates,
    run_l1_fast_funnel,
    run_stage3_gates_and_probes,
    solve_and_verify_l2_chunk,
)


def build_arg_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器

    Returns:
        覆盖四阶段阈值、强模型资产与验真预算的 `ArgumentParser`。
    """
    cli = argparse.ArgumentParser(
        description="基于强模型与原生对抗搜索的高复杂度必胜残局自动生成、对抗验真与回放重开管线"
    )
    cli.add_argument("--lock", type=Path, default=ROOT / "ai/configs/v7_stage0_lock.json", help="冻结资产锁 JSON 路径")
    cli.add_argument("--weights", type=Path, default=None, help="强模型 .inference.safetensors，缺省为锁内 armB_15gpuh")
    cli.add_argument(
        "--deck-source",
        choices=("tournament", "ood", "mixed"),
        default="tournament",
        help="构筑抽样池：36 套赛事构筑 / 94 套 Batch10 OOD / 混合 130 套",
    )
    cli.add_argument("--synergy-sidecar", type=Path, default=None, help="可选 TCGSYN01 协同侧车路径")
    cli.add_argument("--synergy-search", action="store_true", help="在对抗 MCTS 中启用轨 A 协同续招与组合提议")
    cli.add_argument("--run-id", type=str, default=None, help="运行标识，缺省使用时间戳")
    cli.add_argument("--out-dir", type=Path, default=None, help="输出目录，缺省为 target/endgame_gen/<run_id>")
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="推理设备")
    cli.add_argument("--seed", type=int, default=20261219, help="确定性随机种子")

    cli.add_argument("--target-puzzles", type=int, default=30, help="目标留存残局数量")
    cli.add_argument("--max-games", type=int, default=240, help="Stage 1 最大推进对局总数")
    cli.add_argument("--games-per-wave", type=int, default=48, help="每轮迭代挖掘的对局数")
    cli.add_argument("--num-envs", type=int, default=48, help="并发环境槽位数量")
    cli.add_argument("--mcts-batch-size", type=int, default=16, help="L2/Stage 3 并发精确世界 MCTS 批宽")
    cli.add_argument("--perturb-game-ratio", type=float, default=0.35, help="启用中后盘短步高温扰动的对局比例")

    # Stage 1 通用场面复杂度与变异参数
    cli.add_argument("--min-board-entities", type=int, default=6, help="场上活体实体（单位+装备+暗置+链上项）下限")
    cli.add_argument("--min-total-hand", type=int, default=5, help="双方手牌总数下限")
    cli.add_argument("--max-points-to-win", type=int, default=3, help="任一方距获胜分差上限")
    cli.add_argument("--late-turn-threshold", type=int, default=9, help="中后盘回合数准入门槛")
    cli.add_argument("--min-legal-actions", type=int, default=4, help="根节点折叠后合法选项下限")
    cli.add_argument("--min-total-resources", type=int, default=4, help="双方可用资源总和下限")
    cli.add_argument("--max-roots-per-game", type=int, default=3, help="单局最多截获的母体残局数")
    cli.add_argument("--deck-mutations-per-root", type=int, default=4, help="每个母体生成的合法牌库变异数")
    cli.add_argument("--worldplan-mutation-ratio", type=float, default=0.25, help="方式 A（WorldPlan 全暗区重采）占比")

    # Stage 2 求解与强防守对抗验真参数
    cli.add_argument("--max-solve-turns", type=int, default=3, help="必胜解最大回合跨度")
    cli.add_argument("--max-solve-plies", type=int, default=96, help="单次续演最大安全步数")
    cli.add_argument("--l1-max-root-actions", type=int, default=10, help="L1 批探针单根最多展开首步数")
    cli.add_argument("--l1-zero-win-quota", type=float, default=0.25, help="L1 纯网全输高潜力候选送入 L2 配额比例")
    cli.add_argument("--solver-root-sims", type=int, default=96, help="L2 根节点精确世界 MCTS 模拟数")
    cli.add_argument("--solver-step-sims", type=int, default=40, help="L2 进攻续步精确世界 MCTS 模拟数")
    cli.add_argument("--defender-sims", type=int, default=40, help="L2 主线对抗防守 MCTS 模拟数")
    cli.add_argument("--verify-defender-sims", type=int, default=64, help="L2 独立强防守验真 MCTS 模拟数")
    cli.add_argument("--verify-branch-points", type=int, default=2, help="独立验真展开反制分支的防守节点数上限")
    cli.add_argument("--verify-branch-width", type=int, default=2, help="每防守节点核查的高威胁反制分支数")
    cli.add_argument("--quiescence-depth", type=int, default=2, help="MCTS 静止搜索延伸深度")
    cli.add_argument("--max-root-trials", type=int, default=2, help="L2 每候选最多尝试求解的根首步数")
    cli.add_argument("--sharpness-extra-checks", type=int, default=2, help="窄门审计额外深搜复核的非 L1 首步数")

    # Stage 3 四维硬门禁与多样性参数
    cli.add_argument("--min-winner-steps", type=int, default=4, help="进攻方非强制显式决策步数下限")
    cli.add_argument("--min-defender-decisions", type=int, default=1, help="防守方有效对抗次数下限")
    cli.add_argument("--max-winning-root-ratio", type=float, default=0.30, help="窄门门禁：必胜首步占比上限")
    cli.add_argument("--order-probe-steps", type=int, default=4, help="次序敏感度校验的前 K 个关键步数")
    cli.add_argument("--deck-order-shuffle-trials", type=int, default=8, help="未揭示牌库随机重洗探针次数 R")
    cli.add_argument("--deck-order-sensitivity-threshold", type=float, default=0.25, help="牌库顺序关键题敏感度下限")
    cli.add_argument(
        "--only-strict-forced-win",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="仅保留通过独立强搜索防守验真的 strict_forced_win（默认开启）",
    )
    cli.add_argument("--require-deck-order-sensitive", action="store_true", help="强制仅保留 deck_order_critical 残局")
    cli.add_argument(
        "--min-deck-order-critical-ratio", type=float, default=0.30, help="产出中优先保障的牌库顺序关键题占比"
    )
    cli.add_argument("--max-puzzles-per-game", type=int, default=2, help="同一母局最多留存残局数")
    cli.add_argument("--max-puzzles-per-matchup", type=int, default=6, help="同一构筑对阵最多留存残局数")

    # 独立离线无损回放自检模式
    cli.add_argument("--verify-only", type=Path, default=None, help="仅对已有残局输出目录执行 100% 无损回放自检")
    return cli


def _select_final_puzzles(puzzles: list[VerifiedPuzzle], cfg: EndgameGenConfig) -> list[VerifiedPuzzle]:
    """按综合复杂度、牌库顺序关键配额与纯网盲区优先选取并编号终选残局"""
    ranked = sorted(
        puzzles,
        key=lambda p: (
            float(p.metrics["complexity_score"]),
            int(bool(p.metrics["policy_blunder"])),
            int(bool(p.metrics["deck_order_critical"])),
        ),
        reverse=True,
    )
    if len(ranked) <= cfg.target_puzzles:
        selected = ranked
    else:
        min_deck_crit = (
            math.ceil(cfg.target_puzzles * cfg.min_deck_order_critical_ratio)
            if cfg.min_deck_order_critical_ratio > 0
            else 0
        )
        deck_crit = [p for p in ranked if p.metrics.get("deck_order_critical")]
        others = [p for p in ranked if not p.metrics.get("deck_order_critical")]
        chosen_crit = deck_crit[: min(min_deck_crit, cfg.target_puzzles)]
        chosen_ids = {p.puzzle_id for p in chosen_crit}
        remainder = [p for p in ranked if p.puzzle_id not in chosen_ids]
        selected = chosen_crit + remainder[: max(0, cfg.target_puzzles - len(chosen_crit))]
        selected.sort(key=lambda p: float(p.metrics["complexity_score"]), reverse=True)
        _ = others

    for idx, puzzle in enumerate(selected, start=1):
        puzzle.puzzle_id = f"eg_{cfg.run_id}_{idx:05d}"
    return selected


def run_pipeline(cfg: EndgameGenConfig, *, games_per_wave: int = 48) -> dict[str, Any]:
    """执行端到端四阶段复杂必胜残局生成、对抗验真、落盘与 100% 无损回放自检

    Args:
        cfg: 完整管线配置。
        games_per_wave: 每轮迭代挖掘的对局数。

    Returns:
        写入 `manifest.json` 的完整清单与核验报告字典。

    Raises:
        RuntimeError: 若阶段 4 无损回放自检出现任意失败样本。
    """
    t_all = time.perf_counter()
    assets = load_endgame_assets(cfg)
    try:
        stats = FunnelStats()
        seen_root_fps: set[str] = set()
        accepted_fps: set[str] = set()
        per_game_counts: Counter[str] = Counter()
        per_matchup_counts: Counter[str] = Counter()
        accepted_puzzles: list[VerifiedPuzzle] = []

        l1_pool = assets.make_pool(min(max(cfg.num_envs, 64), 128), enable_privileged=True, known_to_viewer=True)
        solve_pool = assets.make_pool(max(2, cfg.mcts_batch_size), enable_privileged=True, known_to_viewer=True)
        l2_buffer: list[L1CandidateResult] = []
        solved_buffer: list[SolvedL2Candidate] = []
        chunk_size = max(1, cfg.mcts_batch_size)
        stage3_batch = max(3, chunk_size // 6)
        wave_idx = 0
        min_deck_crit_target = (
            math.ceil(cfg.target_puzzles * cfg.min_deck_order_critical_ratio)
            if cfg.min_deck_order_critical_ratio > 0
            else 0
        )

        def goal_reached() -> bool:
            cur_crit = sum(1 for p in accepted_puzzles if p.metrics.get("deck_order_critical"))
            return len(accepted_puzzles) >= cfg.target_puzzles and (
                cur_crit >= min_deck_crit_target or len(accepted_puzzles) >= int(cfg.target_puzzles * 1.5)
            )

        def flush_stage3(tag: str, *, force: bool = False) -> None:
            while solved_buffer and (force or len(solved_buffer) >= stage3_batch):
                if goal_reached():
                    solved_buffer.clear()
                    return
                take = min(len(solved_buffer), max(stage3_batch, chunk_size // 2))
                batch = solved_buffer[:take]
                del solved_buffer[:take]
                verified = run_stage3_gates_and_probes(
                    assets,
                    cfg,
                    batch,
                    solve_pool,
                    accepted_fingerprints=accepted_fps,
                    per_game_counts=per_game_counts,
                    per_matchup_counts=per_matchup_counts,
                    next_puzzle_index=len(accepted_puzzles),
                    stats=stats,
                )
                accepted_puzzles.extend(verified)
                cur_blunder = sum(1 for p in accepted_puzzles if p.metrics.get("policy_blunder"))
                cur_crit = sum(1 for p in accepted_puzzles if p.metrics.get("deck_order_critical"))
                print(
                    f"  [{tag} S3] batch={len(batch)} added={len(verified)} "
                    f"kept={len(accepted_puzzles)}/{cfg.target_puzzles} "
                    f"(blunder={cur_blunder}, deck_crit={cur_crit}) s3={stats.stage3_seconds:.1f}s",
                    flush=True,
                )

        def flush_l2(tag: str, *, force: bool = False) -> None:
            while l2_buffer and (force or len(l2_buffer) >= chunk_size):
                if goal_reached():
                    l2_buffer.clear()
                    return
                batch = l2_buffer[:chunk_size]
                del l2_buffer[:chunk_size]
                solved = solve_and_verify_l2_chunk(assets, cfg, batch, solve_pool, stats)
                if solved:
                    solved_buffer.extend(solved)
                print(
                    f"  [{tag} L2] batch={len(batch)} solved={len(solved)} "
                    f"l2_att={stats.l2_attempted} strict={stats.l2_strict_forced_win} "
                    f"refuted={stats.l2_refuted_by_search_defender} "
                    f"s3_buf={len(solved_buffer)} l2={stats.l2_seconds:.1f}s",
                    flush=True,
                )
                flush_stage3(tag, force=force)

        print(
            f"[EndgameGen] start run_id={cfg.run_id} device={assets.device} bf16={assets.use_bf16} "
            f"deck_source={cfg.deck_source}({len(assets.deck_ids)} decks) "
            f"transition={assets.enable_transition} synergy_search={cfg.synergy_search} "
            f"target={cfg.target_puzzles} max_games={cfg.max_games}",
            flush=True,
        )

        while stats.games_played < cfg.max_games and not goal_reached():
            rem_games = cfg.max_games - stats.games_played
            wave_games = min(games_per_wave, rem_games)
            if wave_games <= 0:
                break

            candidates = harvest_and_mutate_candidates(
                assets,
                cfg,
                wave_index=wave_idx,
                games_budget=wave_games,
                seen_root_fingerprints=seen_root_fps,
                stats=stats,
            )
            print(
                f"[Wave {wave_idx} Stage1] games={stats.games_played}/{cfg.max_games} "
                f"roots={stats.root_candidates_harvested} muts={stats.deck_mutations_generated} "
                f"cands={len(candidates)} harvest={stats.harvest_seconds:.1f}s",
                flush=True,
            )
            candidates.sort(key=lambda c: c.harvest_priority, reverse=True)
            l1_micro_size = max(64, min(128, chunk_size * 4))
            n_micro = max(1, math.ceil(len(candidates) / l1_micro_size))

            for m_idx, m_start in enumerate(range(0, len(candidates), l1_micro_size)):
                if goal_reached():
                    break
                micro_cands = candidates[m_start : m_start + l1_micro_size]
                l1_queue = run_l1_fast_funnel(assets, cfg, micro_cands, stats, pool=l1_pool)
                l2_buffer.extend(l1_queue)
                print(
                    f"[Wave {wave_idx} M{m_idx + 1}/{n_micro} L1] cands={len(micro_cands)} "
                    f"passed={len(l1_queue)} l2_buf={len(l2_buffer)} "
                    f"trivial={stats.l1_pruned_trivial} zero_q={stats.l1_zero_win_deep_queued} "
                    f"l1={stats.l1_seconds:.1f}s",
                    flush=True,
                )
                flush_l2(f"Wave {wave_idx} M{m_idx + 1}", force=False)

            cur_blunder = sum(1 for p in accepted_puzzles if p.metrics.get("policy_blunder"))
            cur_crit = sum(1 for p in accepted_puzzles if p.metrics.get("deck_order_critical"))
            elapsed = time.perf_counter() - t_all
            print(
                f"[Wave {wave_idx}] games={stats.games_played}/{cfg.max_games} "
                f"roots={stats.root_candidates_harvested} muts={stats.deck_mutations_generated} "
                f"l1={stats.l1_passed} l2_strict={stats.l2_strict_forced_win} "
                f"refuted={stats.l2_refuted_by_search_defender} "
                f"kept={len(accepted_puzzles)} (blunder={cur_blunder}, deck_crit={cur_crit}) "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
            wave_idx += 1

        if not goal_reached():
            flush_l2("Drain", force=True)
            flush_stage3("Drain", force=True)

        final_puzzles = _select_final_puzzles(accepted_puzzles, cfg)
        stats.final_exported_count = len(final_puzzles)

        n_final = len(final_puzzles)
        blunder_cnt = sum(1 for p in final_puzzles if p.metrics.get("policy_blunder"))
        deck_crit_cnt = sum(1 for p in final_puzzles if p.metrics.get("deck_order_critical"))
        source_breakdown = dict(Counter(p.source_type for p in final_puzzles))
        mutation_breakdown = dict(Counter(p.mutation_mode for p in final_puzzles))

        t_replay = time.perf_counter()
        wall_before_replay = t_replay - t_all
        manifest: dict[str, Any] = {
            "schema": "forced-endgame-dataset/1",
            "run_id": cfg.run_id,
            "created_at": datetime.now(tz=UTC).isoformat(),
            "device": str(assets.device),
            "bf16": assets.use_bf16,
            "weights_path": str(assets.weights_path),
            "weights_sha256": assets.weights_sha256,
            "pack_path": str(assets.pack_path),
            "pack_sha256": assets.pack_sha256,
            "synergy_sidecar_path": str(assets.synergy_sidecar) if assets.synergy_sidecar else None,
            "synergy_sidecar_sha256": assets.synergy_sidecar_sha256,
            "feature_set": assets.feature_set,
            "deck_source": cfg.deck_source,
            "num_decks": len(assets.deck_ids),
            "config": {
                "min_board_entities": cfg.min_board_entities,
                "min_total_hand": cfg.min_total_hand,
                "max_points_to_win": cfg.max_points_to_win,
                "late_turn_threshold": cfg.late_turn_threshold,
                "min_legal_actions": cfg.min_legal_actions,
                "min_total_resources": cfg.min_total_resources,
                "deck_mutations_per_root": cfg.deck_mutations_per_root,
                "worldplan_mutation_ratio": cfg.worldplan_mutation_ratio,
                "max_solve_turns": cfg.max_solve_turns,
                "min_winner_steps": cfg.min_winner_steps,
                "min_defender_decisions": cfg.min_defender_decisions,
                "max_winning_root_ratio": cfg.max_winning_root_ratio,
                "deck_order_shuffle_trials": cfg.deck_order_shuffle_trials,
                "deck_order_sensitivity_threshold": cfg.deck_order_sensitivity_threshold,
                "only_strict_forced_win": cfg.only_strict_forced_win,
                "require_deck_order_sensitive": cfg.require_deck_order_sensitive,
                "min_deck_order_critical_ratio": cfg.min_deck_order_critical_ratio,
                "solver_root_sims": cfg.solver_root_sims,
                "solver_step_sims": cfg.solver_step_sims,
                "defender_sims": cfg.defender_sims,
                "verify_defender_sims": cfg.verify_defender_sims,
                "verify_branch_points": cfg.verify_branch_points,
                "verify_branch_width": cfg.verify_branch_width,
                "quiescence_depth": cfg.quiescence_depth,
                "synergy_search": cfg.synergy_search,
                "seed": cfg.seed,
            },
            "funnel": {
                **stats.to_dict(),
                "policy_blunder_count": blunder_cnt,
                "policy_blunder_rate": round(blunder_cnt / n_final, 4) if n_final else 0.0,
                "deck_order_critical_count": deck_crit_cnt,
                "deck_order_critical_rate": round(deck_crit_cnt / n_final, 4) if n_final else 0.0,
                "source_breakdown": source_breakdown,
                "mutation_breakdown": mutation_breakdown,
            },
            "timing": {
                "wall_seconds": round(wall_before_replay, 3),
                "puzzles_per_hour": round(n_final * 3600.0 / max(wall_before_replay, 1e-3), 2),
                "stage_seconds": {
                    "harvest": round(stats.harvest_seconds, 3),
                    "l1": round(stats.l1_seconds, 3),
                    "l2": round(stats.l2_seconds, 3),
                    "stage3_probe": round(stats.stage3_seconds, 3),
                    "replay_verify": 0.0,
                },
            },
        }

        manifest_path, _, _ = write_endgame_dataset(cfg.out_dir, manifest, final_puzzles)

        # Stage 4 强制自检：在全新非特权 Feat4EnvPool 上逐条加载快照并 100% 重放 PV。
        replay_report = verify_endgame_dataset_replay(
            cfg.out_dir,
            lambda n: assets.make_pool(n, enable_privileged=False, known_to_viewer=False),
            max_solve_turns=cfg.max_solve_turns,
        )
        replay_sec = time.perf_counter() - t_replay
        total_wall = time.perf_counter() - t_all
        manifest["replay_self_check"] = replay_report
        manifest["timing"]["stage_seconds"]["replay_verify"] = round(replay_sec, 3)
        manifest["timing"]["wall_seconds"] = round(total_wall, 3)
        manifest["timing"]["puzzles_per_hour"] = round(n_final * 3600.0 / max(total_wall, 1e-3), 2)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        print(
            f"[Done] out_dir={cfg.out_dir} exported={n_final} "
            f"blunder={blunder_cnt}/{n_final} deck_crit={deck_crit_cnt}/{n_final} "
            f"replay={replay_report['passed']}/{replay_report['total']} "
            f"wall={total_wall:.1f}s ({manifest['timing']['puzzles_per_hour']:.1f} puzzles/h)",
            flush=True,
        )
        if replay_report["failed"] > 0:
            raise RuntimeError(
                f"无损回放自检失败：{replay_report['failed']}/{replay_report['total']}，详情：{replay_report['failures'][:3]}"
            )
        return manifest
    finally:
        assets.close()


def main(argv: list[str] | None = None) -> int:
    """命令行主入口"""
    args = build_arg_parser().parse_args(argv)
    run_id = args.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    out_dir = args.out_dir or (ROOT / "target/endgame_gen" / run_id)

    cfg = EndgameGenConfig(
        lock_path=args.lock,
        weights_path=args.weights,
        deck_source=args.deck_source,
        synergy_sidecar=args.synergy_sidecar,
        synergy_search=bool(args.synergy_search),
        out_dir=out_dir,
        run_id=run_id,
        device=args.device,
        seed=args.seed,
        target_puzzles=args.target_puzzles,
        max_games=args.max_games,
        num_envs=args.num_envs,
        perturb_game_ratio=args.perturb_game_ratio,
        min_board_entities=args.min_board_entities,
        min_total_hand=args.min_total_hand,
        max_points_to_win=args.max_points_to_win,
        late_turn_threshold=args.late_turn_threshold,
        min_legal_actions=args.min_legal_actions,
        min_total_resources=args.min_total_resources,
        max_roots_per_game=args.max_roots_per_game,
        deck_mutations_per_root=args.deck_mutations_per_root,
        worldplan_mutation_ratio=args.worldplan_mutation_ratio,
        max_solve_turns=args.max_solve_turns,
        max_solve_plies=args.max_solve_plies,
        l1_max_root_actions=args.l1_max_root_actions,
        l1_zero_win_quota=args.l1_zero_win_quota,
        solver_root_sims=args.solver_root_sims,
        solver_step_sims=args.solver_step_sims,
        defender_sims=args.defender_sims,
        verify_defender_sims=args.verify_defender_sims,
        verify_branch_points=args.verify_branch_points,
        verify_branch_width=args.verify_branch_width,
        quiescence_depth=args.quiescence_depth,
        max_root_trials=args.max_root_trials,
        sharpness_extra_checks=args.sharpness_extra_checks,
        min_winner_steps=args.min_winner_steps,
        min_defender_decisions=args.min_defender_decisions,
        max_winning_root_ratio=args.max_winning_root_ratio,
        order_probe_steps=args.order_probe_steps,
        deck_order_shuffle_trials=args.deck_order_shuffle_trials,
        deck_order_sensitivity_threshold=args.deck_order_sensitivity_threshold,
        only_strict_forced_win=bool(args.only_strict_forced_win),
        require_deck_order_sensitive=bool(args.require_deck_order_sensitive),
        min_deck_order_critical_ratio=args.min_deck_order_critical_ratio,
        max_puzzles_per_game=args.max_puzzles_per_game,
        max_puzzles_per_matchup=args.max_puzzles_per_matchup,
        mcts_batch_size=args.mcts_batch_size,
    )

    if args.verify_only is not None:
        verify_dir = args.verify_only
        manifest_path = verify_dir / "manifest.json"
        if manifest_path.is_file():
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            cfg = EndgameGenConfig(
                lock_path=args.lock,
                weights_path=args.weights,
                deck_source=existing.get("deck_source", args.deck_source),
                device="cpu",
            )
        assets = load_endgame_assets(cfg)
        try:
            report = verify_endgame_dataset_replay(
                verify_dir,
                lambda n: assets.make_pool(n, enable_privileged=False, known_to_viewer=False),
            )
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["failed"] == 0 else 1
        finally:
            assets.close()

    run_pipeline(cfg, games_per_wave=args.games_per_wave)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
