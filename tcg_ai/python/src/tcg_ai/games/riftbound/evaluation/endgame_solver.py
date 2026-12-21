"""四阶段高复杂度必胜残局生成、对抗求解、强防守验真与牌库顺序敏感度探针引擎"""

from __future__ import annotations

import hashlib
import random
import time
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.endgame_common import (
    VERB_CHOOSE_ALLOCATE,
    VERB_CHOOSE_ORDER,
    VERB_CHOOSE_SET,
    VERB_END_TURN,
    VERB_PASS,
    CandidateRoot,
    EndgameGenConfig,
    LoadedEndgameAssets,
    PolicySlotEval,
    PvStep,
    VerifiedPuzzle,
    build_exact_search_options,
    compute_complexity_score,
    describe_wire_action,
    evaluate_policy_batch,
    extract_tree_proven_winners,
    run_exact_mcts_batch,
    wire_key,
)


@dataclass
class FunnelStats:
    """四阶段漏斗统计与分段耗时汇总"""

    games_played: int = 0
    frames_scanned: int = 0
    complexity_passed: int = 0
    root_candidates_harvested: int = 0
    deck_mutations_generated: int = 0
    deck_mutations_skipped: int = 0
    total_candidates_evaluated: int = 0
    l1_passed: int = 0
    l1_pruned_trivial: int = 0
    l1_pruned_zero_win: int = 0
    l1_zero_win_deep_queued: int = 0
    l2_attempted: int = 0
    l2_solved_any: int = 0
    l2_refuted_by_search_defender: int = 0
    l2_strict_forced_win: int = 0
    gate_rejected_sharpness: int = 0
    gate_rejected_steps: int = 0
    gate_rejected_defender_decisions: int = 0
    gate_rejected_deck_order: int = 0
    gate_rejected_dedup: int = 0
    final_exported_count: int = 0
    harvest_seconds: float = 0.0
    l1_seconds: float = 0.0
    l2_seconds: float = 0.0
    stage3_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的漏斗统计字典"""
        return {
            "games_played": self.games_played,
            "frames_scanned": self.frames_scanned,
            "complexity_passed": self.complexity_passed,
            "root_candidates_harvested": self.root_candidates_harvested,
            "deck_mutations_generated": self.deck_mutations_generated,
            "deck_mutations_skipped": self.deck_mutations_skipped,
            "total_candidates_evaluated": self.total_candidates_evaluated,
            "l1_passed": self.l1_passed,
            "l1_pruned_trivial": self.l1_pruned_trivial,
            "l1_pruned_zero_win": self.l1_pruned_zero_win,
            "l1_zero_win_deep_queued": self.l1_zero_win_deep_queued,
            "l2_attempted": self.l2_attempted,
            "l2_solved_any": self.l2_solved_any,
            "l2_refuted_by_search_defender": self.l2_refuted_by_search_defender,
            "l2_strict_forced_win": self.l2_strict_forced_win,
            "gate_rejected_sharpness": self.gate_rejected_sharpness,
            "gate_rejected_steps": self.gate_rejected_steps,
            "gate_rejected_defender_decisions": self.gate_rejected_defender_decisions,
            "gate_rejected_deck_order": self.gate_rejected_deck_order,
            "gate_rejected_dedup": self.gate_rejected_dedup,
            "final_exported_count": self.final_exported_count,
        }


# ============================================================================
# Stage 1 · 多源高质量实战母体挖掘 + 合法牌库顺序变异
# ============================================================================


def _passes_stage1_complexity(metrics: dict[str, Any], cfg: EndgameGenConfig) -> bool:
    if metrics["phase_tag"] == "mulligan":
        return False
    in_window = (
        int(metrics["min_points_to_win"]) <= cfg.max_points_to_win or int(metrics["turn"]) >= cfg.late_turn_threshold
    )
    if not in_window:
        return False
    if int(metrics["board_entities"]) < cfg.min_board_entities:
        return False
    if int(metrics["total_hand"]) < cfg.min_total_hand:
        return False
    if int(metrics["legal_action_count"]) < cfg.min_legal_actions:
        return False
    total_avail = int(metrics["actor_available_resources"]) + int(metrics["opp_available_resources"])
    if total_avail < cfg.min_total_resources:
        return False
    if int(metrics["actor_available_resources"]) < 1 and not metrics["is_chain_window"] and not metrics["is_showdown"]:
        return False
    return True


def _harvest_priority(metrics: dict[str, Any], v_pub: float, entropy: float, swing_bonus: float = 0.0) -> float:
    priority = 0.0
    priority += 0.6 * float(metrics["board_entities"])
    priority += 0.35 * float(metrics["total_hand"])
    priority += 1.5 * float(metrics["occupied_battlefields"])
    priority += 2.2 * float(metrics["contested_battlefields"])
    priority += 2.5 * float(metrics["concealed_count"])
    if metrics["is_chain_window"]:
        priority += 5.0
    if metrics["is_showdown"]:
        priority += 4.0
    if 0.05 <= v_pub <= 0.55:
        priority += 6.0
    elif 0.55 < v_pub <= 0.72:
        priority += 2.5
    priority += 3.0 * min(entropy, 2.5)
    ptw = int(metrics["points_to_win_actor"])
    if ptw <= 2:
        priority += 4.0
    elif ptw == 3:
        priority += 2.0
    priority += swing_bonus
    return round(priority, 3)


def harvest_and_mutate_candidates(
    assets: LoadedEndgameAssets,
    cfg: EndgameGenConfig,
    *,
    wave_index: int,
    games_budget: int,
    seen_root_fingerprints: set[str],
    stats: FunnelStats,
) -> list[CandidateRoot]:
    """执行一轮 Stage 1 并发对局挖掘与合法牌库顺序变异

    Args:
        assets: 已校验的模型与规则包资产。
        cfg: 生成配置。
        wave_index: 当前挖掘波次号（用于确定性种子隔离）。
        games_budget: 本波次运行的对局总数。
        seen_root_fingerprints: 全局已见母体公开局面指纹集合（原地更新）。
        stats: 漏斗统计累计对象。

    Returns:
        本波次产出的全部母体 + 合法牌库变异候选残局列表。
    """
    t0 = time.perf_counter()
    num_decks = len(assets.deck_ids)
    n_envs = min(cfg.num_envs, max(1, games_budget))
    pool = assets.make_pool(n_envs, enable_privileged=True, known_to_viewer=True)
    rng = random.Random(cfg.seed ^ (wave_index * 0x9E3779B97F4A7C15))
    np_rng = np.random.default_rng((cfg.seed + wave_index * 10007) & 0xFFFFFFFFFFFFFFFF)

    schedule: list[tuple[int, int, int, bool, str]] = []
    for idx in range(games_budget):
        d0 = (wave_index * games_budget + idx) % num_decks
        d1 = rng.randrange(num_decks)
        if num_decks > 1 and d1 == d0 and idx % 3 != 0:
            d1 = (d1 + 1) % num_decks
        g_seed = ((cfg.seed + wave_index * 100_000 + idx) * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF
        is_perturbed = rng.random() < cfg.perturb_game_ratio
        game_id = f"w{wave_index:02d}_g{idx:04d}_{assets.deck_ids[d0]}_vs_{assets.deck_ids[d1]}"
        schedule.append((d0, d1, g_seed, is_perturbed, game_id))

    @dataclass
    class _SlotTracker:
        game_id: str
        is_perturbed: bool
        perturb_trigger_turn: int
        perturb_steps_left: int
        perturbed_applied: bool = False
        roots_taken: int = 0
        steps: int = 0
        prev_v_pub: dict[int, float] = field(default_factory=dict)
        ring: deque[tuple[bytes, dict[str, Any], float, float, str]] = field(default_factory=lambda: deque(maxlen=5))

    active: dict[int, _SlotTracker] = {}
    cursor = 0
    mother_roots: list[CandidateRoot] = []
    cand_counter = 0

    def enqueue_root(
        snap: bytes,
        metrics: dict[str, Any],
        v_pub: float,
        entropy: float,
        source_type: str,
        game_id: str,
        swing_bonus: float,
    ) -> bool:
        nonlocal cand_counter
        fp = str(metrics["public_board_fingerprint"])
        if not fp or fp in seen_root_fingerprints:
            return False
        seen_root_fingerprints.add(fp)
        cand_counter += 1
        mother_roots.append(
            CandidateRoot(
                candidate_id=f"w{wave_index:02d}_r{cand_counter:05d}",
                source_type=source_type,
                mutation_mode="none",
                source_game_id=game_id,
                snapshot_bytes=snap,
                metrics=metrics,
                v_pub=v_pub,
                policy_entropy=entropy,
                harvest_priority=_harvest_priority(metrics, v_pub, entropy, swing_bonus=swing_bonus),
            )
        )
        stats.root_candidates_harvested += 1
        return True

    max_game_steps = 480
    while active or cursor < len(schedule):
        resets: list[tuple[int, int, int, int]] = []
        for slot in range(n_envs):
            if slot not in active and cursor < len(schedule):
                d0, d1, g_seed, is_pert, game_id = schedule[cursor]
                cursor += 1
                resets.append((slot, d0, d1, g_seed))
                active[slot] = _SlotTracker(
                    game_id=game_id,
                    is_perturbed=is_pert,
                    perturb_trigger_turn=rng.randint(4, 6),
                    perturb_steps_left=rng.randint(2, 4) if is_pert else 0,
                )
        if resets:
            pool.reset_slots(resets)

        info = pool.active_actors()
        live_slots = [int(s) for s in info["slot_ids"].tolist() if int(s) in active]
        if not live_slots:
            active.clear()
            continue

        turns_actors = pool.slot_turns_and_actors(live_slots)
        temps: list[float] = []
        main_slots: list[int] = []
        for slot, (turn, _actor, is_main) in zip(live_slots, turns_actors, strict=True):
            tr = active[slot]
            if not is_main:
                temps.append(0.0)
            else:
                main_slots.append(slot)
                if tr.is_perturbed and tr.perturb_steps_left > 0 and turn >= tr.perturb_trigger_turn:
                    temps.append(rng.uniform(cfg.perturb_temp_min, cfg.perturb_temp_max))
                    tr.perturb_steps_left -= 1
                    tr.perturbed_applied = True
                elif turn <= 3:
                    temps.append(0.35)
                else:
                    temps.append(0.15)

        evals, eval_errors = evaluate_policy_batch(
            pool,
            assets.model,
            live_slots,
            device=assets.device,
            use_bf16=assets.use_bf16,
            greedy=False,
            temperatures=temps,
            rng=np_rng,
            return_all_legal=False,
            need_entropy=True,
        )
        for err_s in eval_errors:
            active.pop(err_s, None)

        # 仅对非强制且处于主对局的槽位提取轻量复杂度指标（跳过昂贵的合法枚举与 SHA-256 指纹）。
        inspect_slots = [s for s in main_slots if s in active and s in evals and not evals[s].is_forced]
        metrics_by_slot: dict[int, dict[str, Any]] = {}
        if inspect_slots:
            fast_metrics = pool.endgame_metrics_for_slots(
                inspect_slots,
                compute_fingerprints=False,
                compute_legal_count=False,
            )
            for m in fast_metrics:
                sid = int(m["slot_id"])
                m["legal_action_count"] = evals[sid].legal_count
                metrics_by_slot[sid] = m

        actions_to_step: list[tuple[int, list[list[int]]]] = []
        for slot in live_slots:
            if slot not in active or slot not in evals:
                continue
            tr = active[slot]
            ev = evals[slot]
            actions_to_step.append((slot, ev.chosen_wire))

            m = metrics_by_slot.get(slot)
            if m is None:
                continue
            stats.frames_scanned += 1
            actor = int(m["actor"])
            prev_v = tr.prev_v_pub.get(actor)
            v_swing = abs(ev.v_pub - prev_v) if prev_v is not None else 0.0
            tr.prev_v_pub[actor] = ev.v_pub

            if not _passes_stage1_complexity(m, cfg):
                continue
            stats.complexity_passed += 1

            src_type = "perturbed" if tr.perturbed_applied else "selfplay"
            try:
                # 仅对通过复杂度硬门禁的极少数帧计算完整指纹与无损快照。
                m_full = pool.endgame_metrics_for_slots([slot], compute_fingerprints=True, compute_legal_count=False)[0]
                m_full["legal_action_count"] = len(ev.legal_wires)
                snap = pool.save_snapshot(slot)
            except Exception:  # noqa: BLE001
                continue

            # 若出现大逆转波动，优先回溯 2-4 步前的缓存状态一并入队。
            if v_swing >= 0.25 and tr.roots_taken < cfg.max_roots_per_game and len(tr.ring) >= 2:
                back_idx = max(0, len(tr.ring) - min(3, len(tr.ring)))
                b_snap, b_m, b_v, b_ent, b_src = tr.ring[back_idx]
                if enqueue_root(b_snap, b_m, b_v, b_ent, b_src, tr.game_id, swing_bonus=6.0):
                    tr.roots_taken += 1

            tr.ring.append((snap, m_full, ev.v_pub, ev.entropy, src_type))

            high_tension = (
                bool(m_full["is_chain_window"])
                or bool(m_full["is_showdown"])
                or (0.05 <= ev.v_pub <= 0.55)
                or ev.entropy >= 0.90
                or v_swing >= 0.22
                or int(m_full["points_to_win_actor"]) <= 2
            )
            if high_tension and tr.roots_taken < cfg.max_roots_per_game:
                bonus = 5.0 if v_swing >= 0.22 else 0.0
                if enqueue_root(snap, m_full, ev.v_pub, ev.entropy, src_type, tr.game_id, swing_bonus=bonus):
                    tr.roots_taken += 1

        if not actions_to_step:
            active.clear()
            continue

        winners, errors = pool.step_resilient(actions_to_step)
        for (slot, _), winner, err in zip(actions_to_step, winners, errors, strict=True):
            tr = active.get(slot)
            if tr is None:
                continue
            tr.steps += 1
            if err is not None:
                active.pop(slot, None)
                stats.games_played += 1
            elif winner is not None:
                # 终局逆转回溯：若胜者在前 2-4 步处于明显逆风，回溯截获逆转起点残局。
                if tr.roots_taken < cfg.max_roots_per_game:
                    for b_snap, b_m, b_v, b_ent, b_src in reversed(tr.ring):
                        if int(b_m["actor"]) == int(winner) and b_v <= 0.45:
                            if enqueue_root(b_snap, b_m, b_v, b_ent, b_src, tr.game_id, swing_bonus=7.0):
                                tr.roots_taken += 1
                            break
                active.pop(slot, None)
                stats.games_played += 1
            elif tr.steps >= max_game_steps:
                active.pop(slot, None)
                stats.games_played += 1

    # 对通过复杂度的母体残局执行受控合法牌库顺序变异（方式 A + 方式 B）。
    all_candidates: list[CandidateRoot] = list(mother_roots)
    if cfg.deck_mutations_per_root > 0 and mother_roots:
        mut_pool = assets.make_pool(2, enable_privileged=True, known_to_viewer=True)
        wp_count = min(
            cfg.deck_mutations_per_root,
            max(0, round(cfg.deck_mutations_per_root * cfg.worldplan_mutation_ratio)),
        )
        for root in mother_roots:
            try:
                mut_pool.load_snapshot_exact(0, root.snapshot_bytes)
            except Exception:  # noqa: BLE001
                stats.deck_mutations_skipped += cfg.deck_mutations_per_root
                continue
            base_hash = int.from_bytes(hashlib.sha256(root.candidate_id.encode("utf-8")).digest()[:8], "little")
            seen_deck_orders: set[str] = {str(root.metrics["deck_orders_sha256"])}
            for k in range(cfg.deck_mutations_per_root):
                use_worldplan = k < wp_count
                perm_seed = (base_hash ^ ((k + 1) * 0x9E3779B97F4A7C15) ^ cfg.seed) & 0xFFFFFFFFFFFFFFFF
                world_seed = (perm_seed ^ 0xD1B54A32D192ED03) & 0xFFFFFFFFFFFFFFFF
                try:
                    if use_worldplan:
                        changed = mut_pool.mutate_slot_worldplan(0, 1, perm_seed, world_seed)
                        mode = "worldplan"
                    else:
                        changed = mut_pool.mutate_slot_deck_order(0, 1, perm_seed, world_seed, include_rune_decks=False)
                        mode = "deck_order"
                    if not changed:
                        stats.deck_mutations_skipped += 1
                        continue
                    m_mut = mut_pool.endgame_metrics_for_slots([1])[0]
                    order_digest = str(m_mut["deck_orders_sha256"])
                    if mode == "deck_order" and order_digest in seen_deck_orders:
                        stats.deck_mutations_skipped += 1
                        continue
                    seen_deck_orders.add(order_digest)
                    mut_blob = mut_pool.save_snapshot(1)
                    all_candidates.append(
                        CandidateRoot(
                            candidate_id=f"{root.candidate_id}_m{k + 1}_{mode[:2]}",
                            source_type="deck_mutated",
                            mutation_mode=mode,
                            source_game_id=root.source_game_id,
                            snapshot_bytes=mut_blob,
                            metrics=m_mut,
                            v_pub=root.v_pub,
                            policy_entropy=root.policy_entropy,
                            harvest_priority=root.harvest_priority + (1.5 if mode == "deck_order" else 0.5),
                        )
                    )
                    stats.deck_mutations_generated += 1
                except Exception:  # noqa: BLE001
                    stats.deck_mutations_skipped += 1

    stats.harvest_seconds += time.perf_counter() - t0
    return all_candidates


# ============================================================================
# Stage 2 · L1 批量极速初筛 + L2 确定化单世界对抗深搜与独立强防守验真
# ============================================================================


@dataclass
class L1CandidateResult:
    """L1 快速纯网漏斗评估结果"""

    candidate: CandidateRoot
    winner_seat: int
    start_turn: int
    policy_greedy_wins: bool
    legal_wires: list[list[list[int]]]
    priors: list[float]
    greedy_idx: int
    l1_win_indices: list[int]
    l1_probed_count: int
    is_zero_win_quota: bool = False


def _load_grouped_snapshots(pool: Any, assignments: Sequence[tuple[int, bytes]]) -> set[int]:
    """按相同快照对象分组加载：每组仅重放一次 `load_snapshot_exact`，其余用 `diagnostic_copy_slots` 零重放克隆"""
    failed: set[int] = set()
    by_blob: dict[int, list[tuple[int, bytes]]] = defaultdict(list)
    for slot, blob in assignments:
        by_blob[id(blob)].append((slot, blob))
    for group in by_blob.values():
        lead_slot, blob = group[0]
        try:
            pool.load_snapshot_exact(lead_slot, blob)
        except Exception:  # noqa: BLE001
            for s, _ in group:
                failed.add(s)
            continue
        if len(group) > 1:
            dests = [s for s, _ in group[1:]]
            pool.diagnostic_copy_slots(lead_slot, dests)
    return failed


def _rollout_pure_policy_batch(
    assets: LoadedEndgameAssets,
    pool: Any,
    tasks: Sequence[tuple[bytes, int, int, list[list[int]] | None]],
    *,
    max_solve_turns: int,
    max_solve_plies: int,
) -> list[tuple[bool, int | None, int]]:
    """在固定物理世界上以持续补槽满批方式并发运行强纯网贪心对弈，消除尾帧长尾空转"""
    if not tasks:
        return []
    n_envs = pool.num_envs
    outcomes: list[tuple[bool, int | None, int]] = [(False, None, 0)] * len(tasks)
    active: dict[int, tuple[int, int, int, int]] = {}  # slot -> (global_idx, winner_seat, max_turn, plies)
    cursor = 0
    total = len(tasks)

    while active or cursor < total:
        # 持续填满所有空闲槽位，相同快照自动走 diagnostic_copy_slots 零重放克隆。
        free_slots = [s for s in range(n_envs) if s not in active]
        if free_slots and cursor < total:
            to_load: list[tuple[int, bytes]] = []
            loaded_meta: list[tuple[int, int, int, int, list[list[int]] | None]] = []
            for slot in free_slots:
                if cursor >= total:
                    break
                blob, winner_seat, start_turn, first_wire = tasks[cursor]
                to_load.append((slot, blob))
                loaded_meta.append((slot, cursor, winner_seat, start_turn, first_wire))
                cursor += 1
            failed = _load_grouped_snapshots(pool, to_load)
            initial_steps: list[tuple[int, list[list[int]]]] = []
            for slot, g_idx, winner_seat, start_turn, first_wire in loaded_meta:
                if slot in failed:
                    outcomes[g_idx] = (False, None, start_turn)
                    continue
                active[slot] = (g_idx, winner_seat, start_turn + max_solve_turns, 0)
                if first_wire is not None:
                    initial_steps.append((slot, first_wire))
            if initial_steps:
                winners, errors, folded = pool.step_resilient_and_fold_forced(initial_steps, max_forced=32)
                for (slot, _), w, err, f_cnt in zip(initial_steps, winners, errors, folded, strict=True):
                    g_idx, winner_seat, max_turn, plies = active[slot]
                    if err is not None:
                        outcomes[g_idx] = (False, None, max_turn)
                        active.pop(slot, None)
                    elif w is not None:
                        outcomes[g_idx] = (int(w) == winner_seat, int(w), max_turn - max_solve_turns)
                        active.pop(slot, None)
                    else:
                        active[slot] = (g_idx, winner_seat, max_turn, plies + 1 + int(f_cnt))

        if not active:
            continue

        slots_now = sorted(active.keys())
        turns_actors = pool.slot_turns_and_actors(slots_now)
        surviving: list[int] = []
        for slot, (cur_turn, _, _) in zip(slots_now, turns_actors, strict=True):
            g_idx, winner_seat, max_turn, plies = active[slot]
            if cur_turn > max_turn or plies >= max_solve_plies:
                outcomes[g_idx] = (False, None, cur_turn)
                active.pop(slot, None)
            else:
                surviving.append(slot)
        if not surviving:
            continue

        evals, eval_errs = evaluate_policy_batch(
            pool,
            assets.model,
            surviving,
            device=assets.device,
            use_bf16=assets.use_bf16,
            greedy=True,
            limit=512,
            beam_width=8,
            return_all_legal=False,
            need_entropy=False,
        )
        for err_s in eval_errs:
            g_idx, _, max_turn, _ = active.pop(err_s)
            outcomes[g_idx] = (False, None, max_turn)

        step_batch = [(s, evals[s].greedy_wire) for s in surviving if s in evals and s in active]
        if not step_batch:
            continue
        winners, errors, folded = pool.step_resilient_and_fold_forced(step_batch, max_forced=32)
        for (slot, _), w, err, f_cnt in zip(step_batch, winners, errors, folded, strict=True):
            g_idx, winner_seat, max_turn, plies = active[slot]
            if err is not None:
                outcomes[g_idx] = (False, None, max_turn)
                active.pop(slot, None)
            elif w is not None:
                outcomes[g_idx] = (int(w) == winner_seat, int(w), max_turn)
                active.pop(slot, None)
            else:
                active[slot] = (g_idx, winner_seat, max_turn, plies + 1 + int(f_cnt))

    return outcomes


def run_l1_fast_funnel(
    assets: LoadedEndgameAssets,
    cfg: EndgameGenConfig,
    candidates: Sequence[CandidateRoot],
    stats: FunnelStats,
    *,
    pool: Any | None = None,
) -> list[L1CandidateResult]:
    """执行 Stage 2 L1 极速批初筛，淘汰平庸全胜局并保留窄门与纯网盲区候选

    Args:
        assets: 已加载的模型与桥接资产。
        cfg: 生成配置。
        candidates: Stage 1 产出的母体与变异候选列表。
        stats: 漏斗统计累计对象。
        pool: 可选复用的 `Feat4EnvPool` 实例，避免微批反复构造。

    Returns:
        按优先级排好序、准入 L2 对抗深搜的 `L1CandidateResult` 列表。
    """
    t0 = time.perf_counter()
    if not candidates:
        return []
    stats.total_candidates_evaluated += len(candidates)

    if pool is None:
        pool = assets.make_pool(min(max(cfg.num_envs, 64), 128), enable_privileged=True, known_to_viewer=True)

    # 第一步：批量提取根节点完整合法动作、先验分布与贪心首步。
    root_evals: list[PolicySlotEval | None] = [None] * len(candidates)
    n_envs = pool.num_envs
    for chunk_start in range(0, len(candidates), n_envs):
        chunk = candidates[chunk_start : chunk_start + n_envs]
        loaded_slots: list[int] = []
        for slot, cand in enumerate(chunk):
            try:
                pool.load_snapshot_exact(slot, cand.snapshot_bytes)
                loaded_slots.append(slot)
            except Exception:  # noqa: BLE001
                continue
        if not loaded_slots:
            continue
        evals, _ = evaluate_policy_batch(
            pool,
            assets.model,
            loaded_slots,
            device=assets.device,
            use_bf16=assets.use_bf16,
            greedy=True,
        )
        for slot, ev in evals.items():
            root_evals[chunk_start + slot] = ev

    # 第二步（两段式漏斗）：
    # 2a. 先仅对全部候选执行 1 次纯网贪心续演；
    # 2b. 对贪心能赢的候选先抽检 4 个分散备选首步（>=3 胜即判定为平庸局提前剪枝），
    #     对其余（含全部贪心落败的潜在 policy_blunder 盲区候选）展开 Top-K 合法首步探针。
    greedy_tasks: list[tuple[bytes, int, int, list[list[int]] | None]] = []
    greedy_c_indices: list[int] = []
    for c_idx, (cand, ev) in enumerate(zip(candidates, root_evals, strict=True)):
        if ev is None or ev.is_forced or len(ev.legal_wires) < 2:
            continue
        winner_seat = int(cand.metrics["actor"])
        start_turn = int(cand.metrics["turn"])
        greedy_tasks.append((cand.snapshot_bytes, winner_seat, start_turn, ev.legal_wires[ev.greedy_idx]))
        greedy_c_indices.append(c_idx)

    greedy_outcomes = _rollout_pure_policy_batch(
        assets,
        pool,
        greedy_tasks,
        max_solve_turns=cfg.max_solve_turns,
        max_solve_plies=cfg.max_solve_plies,
    )

    wins_by_cand: dict[int, list[int]] = defaultdict(list)
    probed_counts: list[int] = [0] * len(candidates)
    greedy_won_set: set[int] = set()
    for c_idx, (won, _, _) in zip(greedy_c_indices, greedy_outcomes, strict=True):
        ev = root_evals[c_idx]
        assert ev is not None
        probed_counts[c_idx] = 1
        if won:
            greedy_won_set.add(c_idx)
            wins_by_cand[c_idx].append(ev.greedy_idx)

    # 2b-1：对贪心能赢的候选做 4 步快速平庸度探测，立刻淘汰大比例都赢的碾压残局。
    trivial_early_pruned: set[int] = set()
    quick_tasks: list[tuple[bytes, int, int, list[list[int]] | None]] = []
    quick_map: list[tuple[int, int]] = []
    quick_probed_by_cand: dict[int, set[int]] = defaultdict(set)

    for c_idx in greedy_won_set:
        cand = candidates[c_idx]
        ev = root_evals[c_idx]
        assert ev is not None
        k_total = len(ev.legal_wires)
        order = [i for i in sorted(range(k_total), key=lambda i: ev.probs[i], reverse=True) if i != ev.greedy_idx]
        if not order:
            continue
        # 选取高先验 + 中先验 + 低先验的 4 个分散动作快速判平庸度。
        if len(order) <= 4:
            probe_list = order
        else:
            probe_list = [order[0], order[1], order[len(order) // 2], order[-1]]
            probe_list = list(dict.fromkeys(probe_list))
        winner_seat = int(cand.metrics["actor"])
        start_turn = int(cand.metrics["turn"])
        for act_idx in probe_list:
            quick_tasks.append((cand.snapshot_bytes, winner_seat, start_turn, ev.legal_wires[act_idx]))
            quick_map.append((c_idx, act_idx))
            quick_probed_by_cand[c_idx].add(act_idx)
        probed_counts[c_idx] += len(probe_list)

    if quick_tasks:
        quick_outcomes = _rollout_pure_policy_batch(
            assets,
            pool,
            quick_tasks,
            max_solve_turns=cfg.max_solve_turns,
            max_solve_plies=cfg.max_solve_plies,
        )
        quick_wins_by_cand: dict[int, int] = defaultdict(int)
        for (c_idx, act_idx), (won, _, _) in zip(quick_map, quick_outcomes, strict=True):
            if won:
                wins_by_cand[c_idx].append(act_idx)
                quick_wins_by_cand[c_idx] += 1
        for c_idx, probed_set in quick_probed_by_cand.items():
            # 贪心已赢 + 抽检备选大多也赢（总计 >= 4/5 胜），直接按平庸局剪枝。
            if len(probed_set) >= 3 and (quick_wins_by_cand[c_idx] + 1) / (len(probed_set) + 1) >= 0.75:
                trivial_early_pruned.add(c_idx)

    # 2b-2：对其余候选（含全部贪心落败的 policy_blunder 候选 + 非平庸贪心胜候选）补全 Top-K 首步探针。
    rollout_tasks: list[tuple[bytes, int, int, list[list[int]] | None]] = []
    task_map: list[tuple[int, int]] = []

    for c_idx in greedy_c_indices:
        if c_idx in trivial_early_pruned:
            continue
        cand = candidates[c_idx]
        ev = root_evals[c_idx]
        assert ev is not None
        winner_seat = int(cand.metrics["actor"])
        start_turn = int(cand.metrics["turn"])
        k_total = len(ev.legal_wires)
        if k_total <= cfg.l1_max_root_actions:
            chosen_indices = list(range(k_total))
        else:
            order = sorted(range(k_total), key=lambda i: ev.probs[i], reverse=True)
            chosen_set = set(order[: cfg.l1_max_root_actions])
            chosen_set.add(ev.greedy_idx)
            chosen_indices = sorted(chosen_set)
        already = {ev.greedy_idx} | quick_probed_by_cand.get(c_idx, set())
        rem = [act_idx for act_idx in chosen_indices if act_idx not in already]
        probed_counts[c_idx] += len(rem)
        for act_idx in rem:
            rollout_tasks.append((cand.snapshot_bytes, winner_seat, start_turn, ev.legal_wires[act_idx]))
            task_map.append((c_idx, act_idx))

    if rollout_tasks:
        outcomes = _rollout_pure_policy_batch(
            assets,
            pool,
            rollout_tasks,
            max_solve_turns=cfg.max_solve_turns,
            max_solve_plies=cfg.max_solve_plies,
        )
        for (c_idx, act_idx), (won, _, _) in zip(task_map, outcomes, strict=True):
            if won:
                wins_by_cand[c_idx].append(act_idx)

    narrow_winners: list[L1CandidateResult] = []
    zero_win_pool: list[L1CandidateResult] = []
    trivial_ratio_cap = max(cfg.max_winning_root_ratio * 1.45, 0.45)

    for c_idx, (cand, ev) in enumerate(zip(candidates, root_evals, strict=True)):
        if ev is None or ev.is_forced or len(ev.legal_wires) < 2:
            continue
        if c_idx in trivial_early_pruned:
            stats.l1_pruned_trivial += 1
            continue
        win_indices = sorted(set(wins_by_cand.get(c_idx, [])))
        probed = max(1, probed_counts[c_idx])
        k_total = max(1, len(ev.legal_wires))
        win_ratio = len(win_indices) / probed
        total_win_ratio = len(win_indices) / k_total
        policy_greedy_wins = ev.greedy_idx in win_indices

        item = L1CandidateResult(
            candidate=cand,
            winner_seat=int(cand.metrics["actor"]),
            start_turn=int(cand.metrics["turn"]),
            policy_greedy_wins=policy_greedy_wins,
            legal_wires=ev.legal_wires,
            priors=ev.probs,
            greedy_idx=ev.greedy_idx,
            l1_win_indices=win_indices,
            l1_probed_count=probed,
        )
        if len(win_indices) == 0:
            zero_win_pool.append(item)
        elif len(win_indices) >= 2 and (
            total_win_ratio > trivial_ratio_cap or (probed >= 4 and win_ratio > trivial_ratio_cap)
        ):
            stats.l1_pruned_trivial += 1
        else:
            narrow_winners.append(item)

    # 窄门候选优先排序：强纯网贪心失误（policy_blunder）> 窄门占比最低 > 牌库变异与场面高优先级。
    narrow_winners.sort(
        key=lambda x: (
            0 if not x.policy_greedy_wins else 1,
            len(x.l1_win_indices) / max(1, len(x.legal_wires)),
            -x.candidate.harvest_priority,
        )
    )

    # 纯网全输高潜力配额：专门送入 L2 深搜挖掘多步纯网盲区必胜题。
    zero_win_pool.sort(
        key=lambda x: (
            0 if int(x.candidate.metrics["points_to_win_actor"]) <= 2 else 1,
            -x.candidate.harvest_priority,
        )
    )
    if cfg.l1_zero_win_quota > 0.0 and zero_win_pool:
        if narrow_winners:
            quota = max(
                2,
                int(len(narrow_winners) * cfg.l1_zero_win_quota / max(1e-6, 1.0 - cfg.l1_zero_win_quota)),
            )
        else:
            quota = min(len(zero_win_pool), max(8, cfg.mcts_batch_size))
        admitted_zero = zero_win_pool[:quota]
        for z in admitted_zero:
            z.is_zero_win_quota = True
        stats.l1_zero_win_deep_queued += len(admitted_zero)
        stats.l1_pruned_zero_win += max(0, len(zero_win_pool) - len(admitted_zero))
    else:
        admitted_zero = []
        stats.l1_pruned_zero_win += len(zero_win_pool)

    # 将盲区高潜力题穿插在窄门题前部，确保有限时间内同时产出纯网盲区题与窄门题。
    selected: list[L1CandidateResult] = []
    n_idx = 0
    z_idx = 0
    while n_idx < len(narrow_winners) or z_idx < len(admitted_zero):
        for _ in range(3):
            if n_idx < len(narrow_winners):
                selected.append(narrow_winners[n_idx])
                n_idx += 1
        if z_idx < len(admitted_zero):
            selected.append(admitted_zero[z_idx])
            z_idx += 1

    stats.l1_passed += len(selected)
    stats.l1_seconds += time.perf_counter() - t0
    return selected


@dataclass
class AdversarialMatchSpec:
    """单场锁定精确世界对抗演练的任务规格"""

    snapshot_bytes: bytes
    winner_seat: int
    start_turn: int
    attacker_mode: str  # "mcts" | "greedy"
    defender_mode: str  # "mcts" | "greedy"
    attacker_sims: int
    defender_sims: int
    seed: int
    forced_first_wire: list[list[int]] | None = None
    record_trace: bool = False
    use_root_budget_on_first: bool = False
    root_sims: int = 0


@dataclass
class RecordedDecisionPoint:
    """对抗演练过程中记录的单步决策轨迹（供 PV 提取与防守反制分支验真）"""

    step: int
    seat: int
    turn: int
    forced: bool
    legal_count: int
    phase_tag: str
    wire: list[list[int]]
    snapshot_before: bytes | None = None
    is_chain_window: bool = False
    is_showdown: bool = False


@dataclass
class AdversarialMatchResult:
    """单场精确世界对抗演练的结果"""

    won: bool
    winner_seat_actual: int | None
    final_turn: int
    plies: int
    timed_out: bool
    errored: bool
    trace: list[RecordedDecisionPoint] = field(default_factory=list)
    winner_nonforced_steps: int = 0
    defender_nonforced_steps: int = 0


def play_exact_adversarial_batch(
    assets: LoadedEndgameAssets,
    cfg: EndgameGenConfig,
    pool: Any,
    specs: Sequence[AdversarialMatchSpec],
) -> list[AdversarialMatchResult]:
    """在锁定精确物理世界上并发执行多场攻守对抗演练（支持 MCTS 对抗强搜索防守）

    Args:
        assets: 已加载的模型与桥接资产。
        cfg: 生成配置。
        pool: 开启特权的 `Feat4EnvPool`。
        specs: 待执行的对抗任务列表。

    Returns:
        与 `specs` 顺序一一对应的 `AdversarialMatchResult` 列表。
    """
    if not specs:
        return []
    batch_width = min(pool.num_envs, max(1, cfg.mcts_batch_size))
    results: list[AdversarialMatchResult] = [
        AdversarialMatchResult(False, None, s.start_turn, 0, False, True) for s in specs
    ]

    # 持续补槽满批调度：任意一场提前结束立刻补入新任务，消除长尾单场导致的 MCTS 批宽坍缩。
    active: dict[int, dict[str, Any]] = {}
    cursor = 0
    total = len(specs)

    while active or cursor < total:
        free_slots = [s for s in range(batch_width) if s not in active]
        if free_slots and cursor < total:
            to_load: list[tuple[int, bytes]] = []
            newly_assigned: list[tuple[int, int, AdversarialMatchSpec]] = []
            for slot in free_slots:
                if cursor >= total:
                    break
                spec = specs[cursor]
                to_load.append((slot, spec.snapshot_bytes))
                newly_assigned.append((slot, cursor, spec))
                cursor += 1

            failed = _load_grouped_snapshots(pool, to_load)
            first_step_trace: list[tuple[int, list[list[int]]]] = []
            first_step_fast: list[tuple[int, list[list[int]]]] = []
            for slot, g_idx, spec in newly_assigned:
                if slot in failed:
                    results[g_idx] = AdversarialMatchResult(False, None, spec.start_turn, 0, False, True)
                    continue
                st = {
                    "g_idx": g_idx,
                    "spec": spec,
                    "max_turn": spec.start_turn + cfg.max_solve_turns,
                    "plies": 0,
                    "trace": [],
                    "w_nonforced": 0,
                    "d_nonforced": 0,
                }
                active[slot] = st
                if spec.forced_first_wire is None:
                    continue
                if spec.record_trace:
                    m0 = pool.endgame_metrics_for_slots([slot], compute_fingerprints=False, compute_legal_count=True)[0]
                    is_forced0 = int(m0["legal_action_count"]) <= 1
                    if not is_forced0:
                        if int(m0["actor"]) == spec.winner_seat:
                            st["w_nonforced"] += 1
                        else:
                            st["d_nonforced"] += 1
                    snap_b = pool.save_snapshot(slot) if int(m0["actor"]) != spec.winner_seat else None
                    st["trace"].append(
                        RecordedDecisionPoint(
                            step=0,
                            seat=int(m0["actor"]),
                            turn=int(m0["turn"]),
                            forced=is_forced0,
                            legal_count=int(m0["legal_action_count"]),
                            phase_tag=str(m0["phase_tag"]),
                            wire=spec.forced_first_wire,
                            snapshot_before=snap_b,
                            is_chain_window=bool(m0["is_chain_window"]),
                            is_showdown=bool(m0["is_showdown"]),
                        )
                    )
                    first_step_trace.append((slot, spec.forced_first_wire))
                else:
                    st["w_nonforced"] += 1
                    first_step_fast.append((slot, spec.forced_first_wire))

            if first_step_trace:
                winners, errors = pool.step_resilient(first_step_trace)
                for (slot, _), w, err in zip(first_step_trace, winners, errors, strict=True):
                    st = active[slot]
                    spec = st["spec"]
                    st["plies"] += 1
                    if err is not None:
                        results[st["g_idx"]] = AdversarialMatchResult(
                            False, None, spec.start_turn, st["plies"], False, True, st["trace"]
                        )
                        active.pop(slot, None)
                    elif w is not None:
                        results[st["g_idx"]] = AdversarialMatchResult(
                            int(w) == spec.winner_seat,
                            int(w),
                            spec.start_turn,
                            st["plies"],
                            False,
                            False,
                            st["trace"],
                        )
                        active.pop(slot, None)

            if first_step_fast:
                winners, errors, folded = pool.step_resilient_and_fold_forced(first_step_fast, max_forced=32)
                for (slot, _), w, err, f_cnt in zip(first_step_fast, winners, errors, folded, strict=True):
                    st = active[slot]
                    spec = st["spec"]
                    st["plies"] += 1 + int(f_cnt)
                    if err is not None:
                        results[st["g_idx"]] = AdversarialMatchResult(
                            False,
                            None,
                            spec.start_turn,
                            st["plies"],
                            False,
                            True,
                            st["trace"],
                            st["w_nonforced"],
                            st["d_nonforced"],
                        )
                        active.pop(slot, None)
                    elif w is not None:
                        results[st["g_idx"]] = AdversarialMatchResult(
                            int(w) == spec.winner_seat,
                            int(w),
                            spec.start_turn,
                            st["plies"],
                            False,
                            False,
                            st["trace"],
                            st["w_nonforced"],
                            st["d_nonforced"],
                        )
                        active.pop(slot, None)

        if not active:
            continue

        slots_now = sorted(active.keys())
        turns_actors = pool.slot_turns_and_actors(slots_now)
        turn_by_slot: dict[int, int] = {}
        actor_by_slot: dict[int, int] = {}
        live: list[int] = []
        for slot, (cur_turn, cur_actor, _) in zip(slots_now, turns_actors, strict=True):
            st = active[slot]
            turn_by_slot[slot] = cur_turn
            actor_by_slot[slot] = cur_actor
            if cur_turn > st["max_turn"] or st["plies"] >= cfg.max_solve_plies:
                results[st["g_idx"]] = AdversarialMatchResult(
                    False, None, cur_turn, st["plies"], True, False, st["trace"]
                )
                active.pop(slot, None)
            else:
                live.append(slot)
        if not live:
            continue

        # 仅对需要记录完整 PV 轨迹的槽位提取无指纹的轻量窗口/合法动作数信息。
        trace_slots = [s for s in live if active[s]["spec"].record_trace]
        metrics_by_slot: dict[int, dict[str, Any]] = {}
        if trace_slots:
            t_metrics = pool.endgame_metrics_for_slots(
                trace_slots, compute_fingerprints=False, compute_legal_count=True
            )
            metrics_by_slot = {int(m["slot_id"]): m for m in t_metrics}

        forced_slots: list[int] = []
        decision_slots: list[int] = []
        chosen_actions: dict[int, list[list[int]]] = {}
        forced_flag: dict[int, bool] = {}

        for slot in live:
            if slot in metrics_by_slot and int(metrics_by_slot[slot]["legal_action_count"]) <= 1:
                forced_slots.append(slot)
            else:
                decision_slots.append(slot)

        if forced_slots:
            f_evals, f_errs = evaluate_policy_batch(
                pool,
                assets.model,
                forced_slots,
                device=assets.device,
                use_bf16=assets.use_bf16,
                greedy=True,
                limit=512,
                beam_width=8,
                return_all_legal=False,
                need_entropy=False,
            )
            for err_s in f_errs:
                st = active.pop(err_s)
                results[st["g_idx"]] = AdversarialMatchResult(
                    False, None, turn_by_slot[err_s], st["plies"], False, True, st["trace"]
                )
            for slot, ev in f_evals.items():
                chosen_actions[slot] = ev.greedy_wire
                forced_flag[slot] = True

        greedy_slots: list[int] = []
        mcts_groups: dict[tuple[int, bool, bool], list[int]] = defaultdict(list)

        for slot in decision_slots:
            if slot not in active:
                continue
            st = active[slot]
            spec = st["spec"]
            is_attacker = actor_by_slot[slot] == spec.winner_seat
            mode = spec.attacker_mode if is_attacker else spec.defender_mode
            if mode == "greedy":
                greedy_slots.append(slot)
            else:
                if is_attacker and st["plies"] == 0 and spec.use_root_budget_on_first and spec.root_sims > 0:
                    sims = spec.root_sims
                    is_root = True
                else:
                    sims = spec.attacker_sims if is_attacker else spec.defender_sims
                    is_root = False
                use_syn = bool(cfg.synergy_search and assets.synergy_sidecar is not None)
                mcts_groups[(sims, is_root, use_syn)].append(slot)

        if greedy_slots:
            g_evals, g_errs = evaluate_policy_batch(
                pool,
                assets.model,
                greedy_slots,
                device=assets.device,
                use_bf16=assets.use_bf16,
                greedy=True,
                limit=512,
                beam_width=8,
                return_all_legal=False,
                need_entropy=False,
            )
            for err_s in g_errs:
                st = active.pop(err_s)
                results[st["g_idx"]] = AdversarialMatchResult(
                    False, None, turn_by_slot[err_s], st["plies"], False, True, st["trace"]
                )
            for slot, ev in g_evals.items():
                chosen_actions[slot] = ev.greedy_wire
                forced_flag[slot] = ev.is_forced

        for (sims, is_root, use_syn), group_slots in mcts_groups.items():
            opts = build_exact_search_options(
                sims=sims,
                quiescence_depth=cfg.quiescence_depth,
                synergy_search=use_syn,
                is_root=is_root,
            )
            group_seed = (
                active[group_slots[0]]["spec"].seed ^ (active[group_slots[0]]["plies"] * 0x517CC1B727220A95)
            ) & 0xFFFFFFFFFFFFFFFF
            try:
                _, mcts_res = run_exact_mcts_batch(
                    assets,
                    pool,
                    group_slots,
                    opts,
                    seed=group_seed,
                    use_synergy_sidecar=use_syn,
                )
            except Exception:  # noqa: BLE001
                for slot in group_slots:
                    if slot in active:
                        st = active.pop(slot)
                        results[st["g_idx"]] = AdversarialMatchResult(
                            False, None, turn_by_slot[slot], st["plies"], False, True, st["trace"]
                        )
                continue
            for slot in group_slots:
                res = mcts_res.get(slot)
                if res is None or res["best_action"] is None:
                    st = active.pop(slot)
                    results[st["g_idx"]] = AdversarialMatchResult(
                        False, None, turn_by_slot[slot], st["plies"], False, True, st["trace"]
                    )
                    continue
                chosen_actions[slot] = [list(r) for r in res["best_action"]]
                forced_flag[slot] = bool(res["is_forced_single_action"])

        step_trace: list[tuple[int, list[list[int]]]] = []
        step_fast: list[tuple[int, list[list[int]]]] = []
        for slot in sorted(chosen_actions.keys()):
            if slot not in active:
                continue
            st = active[slot]
            spec = st["spec"]
            wire = chosen_actions[slot]
            is_f = forced_flag.get(slot, False)
            if not is_f:
                if actor_by_slot[slot] == spec.winner_seat:
                    st["w_nonforced"] += 1
                else:
                    st["d_nonforced"] += 1
            if spec.record_trace:
                m = metrics_by_slot[slot]
                is_def_nontrivial = (int(m["actor"]) != spec.winner_seat) and (not is_f)
                snap_b = pool.save_snapshot(slot) if is_def_nontrivial else None
                st["trace"].append(
                    RecordedDecisionPoint(
                        step=len(st["trace"]),
                        seat=int(m["actor"]),
                        turn=int(m["turn"]),
                        forced=is_f,
                        legal_count=int(m["legal_action_count"]),
                        phase_tag=str(m["phase_tag"]),
                        wire=wire,
                        snapshot_before=snap_b,
                        is_chain_window=bool(m["is_chain_window"]),
                        is_showdown=bool(m["is_showdown"]),
                    )
                )
                step_trace.append((slot, wire))
            else:
                step_fast.append((slot, wire))

        if not step_trace and not step_fast:
            active.clear()
            continue

        if step_trace:
            winners, errors = pool.step_resilient(step_trace)
            for (slot, _), w, err in zip(step_trace, winners, errors, strict=True):
                st = active[slot]
                spec = st["spec"]
                st["plies"] += 1
                cur_turn = turn_by_slot[slot]
                if err is not None:
                    results[st["g_idx"]] = AdversarialMatchResult(
                        False,
                        None,
                        cur_turn,
                        st["plies"],
                        False,
                        True,
                        st["trace"],
                        st["w_nonforced"],
                        st["d_nonforced"],
                    )
                    active.pop(slot, None)
                elif w is not None:
                    results[st["g_idx"]] = AdversarialMatchResult(
                        int(w) == spec.winner_seat,
                        int(w),
                        cur_turn,
                        st["plies"],
                        False,
                        False,
                        st["trace"],
                        st["w_nonforced"],
                        st["d_nonforced"],
                    )
                    active.pop(slot, None)

        if step_fast:
            winners, errors, folded = pool.step_resilient_and_fold_forced(step_fast, max_forced=32)
            for (slot, _), w, err, f_cnt in zip(step_fast, winners, errors, folded, strict=True):
                st = active[slot]
                spec = st["spec"]
                st["plies"] += 1 + int(f_cnt)
                cur_turn = turn_by_slot[slot]
                if err is not None:
                    results[st["g_idx"]] = AdversarialMatchResult(
                        False,
                        None,
                        cur_turn,
                        st["plies"],
                        False,
                        True,
                        st["trace"],
                        st["w_nonforced"],
                        st["d_nonforced"],
                    )
                    active.pop(slot, None)
                elif w is not None:
                    results[st["g_idx"]] = AdversarialMatchResult(
                        int(w) == spec.winner_seat,
                        int(w),
                        cur_turn,
                        st["plies"],
                        False,
                        False,
                        st["trace"],
                        st["w_nonforced"],
                        st["d_nonforced"],
                    )
                    active.pop(slot, None)

    return results


@dataclass
class SolvedL2Candidate:
    """通过 L2 强防守对抗验真与窄门审计的候选结果"""

    l1: L1CandidateResult
    best_root_wire: list[list[int]]
    best_root_idx: int
    verification_tier: str
    pv_trace: list[RecordedDecisionPoint]
    v_priv: float
    mcts_root_q_best: float
    winning_root_actions: int
    total_root_actions: int
    winning_root_ratio: float
    policy_greedy_wins_vs_search: bool


def solve_and_verify_l2_chunk(
    assets: LoadedEndgameAssets,
    cfg: EndgameGenConfig,
    chunk: Sequence[L1CandidateResult],
    solve_pool: Any,
    stats: FunnelStats,
) -> list[SolvedL2Candidate]:
    """对一批 L1 候选执行确定化单世界深搜求解、独立强防守分支验真与窄门反平庸审计

    Args:
        assets: 已加载的模型与桥接资产。
        cfg: 生成配置。
        chunk: L1 筛选后的候选切片。
        solve_pool: 开启特权的求解环境池。
        stats: 漏斗统计累计对象。

    Returns:
        通过强防守验真与窄门门禁的 `SolvedL2Candidate` 列表。
    """
    t0 = time.perf_counter()
    if not chunk:
        return []
    stats.l2_attempted += len(chunk)

    # 1. 根节点单固定世界精确 MCTS（并发批搜）获取 Q 值、最优着法及树内终局胜证据。
    n = len(chunk)
    loaded_indices: list[int] = []
    for slot, item in enumerate(chunk):
        try:
            solve_pool.load_snapshot_exact(slot, item.candidate.snapshot_bytes)
            loaded_indices.append(slot)
        except Exception:  # noqa: BLE001
            continue
    if not loaded_indices:
        stats.l2_seconds += time.perf_counter() - t0
        return []

    use_syn = bool(cfg.synergy_search and assets.synergy_sidecar is not None)
    root_opts = build_exact_search_options(
        sims=cfg.solver_root_sims,
        quiescence_depth=cfg.quiescence_depth,
        synergy_search=use_syn,
        is_root=True,
    )
    root_search, root_results = run_exact_mcts_batch(
        assets,
        solve_pool,
        loaded_indices,
        root_opts,
        seed=cfg.seed ^ 0xA5A5A5A5,
        use_synergy_sidecar=use_syn,
    )
    trees_by_slot = dict(root_search.diagnostic_tree())

    # 2. 为每个候选组织最多 max_root_trials 个高潜力根首步，执行 L2.1 攻守双边 MCTS 求解。
    trial_lists: list[list[list[list[int]]]] = [[] for _ in range(n)]
    root_q_maps: list[dict[tuple[tuple[int, int, int, int], ...], float]] = [{} for _ in range(n)]
    root_q_best: list[float] = [0.0] * n

    for slot in loaded_indices:
        item = chunk[slot]
        res = root_results.get(slot)
        if res is None:
            continue
        act_paths = [p.tolist() for p in split_paths(res["actions"])]
        q_means = [float(x) for x in res["q_means"].tolist()]
        for p, q in zip(act_paths, q_means, strict=True):
            root_q_maps[slot][wire_key(p)] = q
        if q_means:
            root_q_best[slot] = max(q_means)

        ordered_trials: list[list[list[int]]] = []
        seen_keys: set[tuple[tuple[int, int, int, int], ...]] = set()
        candidates_to_push: list[list[list[int]]] = []
        # 优先尝试树内已触达己方终局胜的根首步。
        candidates_to_push.extend(extract_tree_proven_winners(trees_by_slot.get(slot, []), item.winner_seat))
        # 其次尝试 L1 中非贪心的胜出首步（挖掘强纯网盲区）。
        if not item.policy_greedy_wins:
            candidates_to_push.extend(item.legal_wires[idx] for idx in item.l1_win_indices)
        # 再尝试 MCTS 根节点最优动作与高 Q 动作。
        if res["best_action"] is not None:
            candidates_to_push.append([list(r) for r in res["best_action"]])
        for p, q in sorted(zip(act_paths, q_means, strict=True), key=lambda pq: pq[1], reverse=True):
            if q > 0.25:
                candidates_to_push.append(p)
        candidates_to_push.extend(item.legal_wires[idx] for idx in item.l1_win_indices)
        for w in candidates_to_push:
            k = wire_key(w)
            if k not in seen_keys:
                seen_keys.add(k)
                ordered_trials.append(w)

        trial_lists[slot] = ordered_trials[: cfg.max_root_trials]

    # 逐轮并发执行 L2.1 进攻首步初筛（进攻 MCTS vs 强纯网贪心防守，开启强制步折叠加速；
    # 通过者立刻进入 L2.2 独立高预算强搜索防守与 L2.2b 关键反制分支严苛验真）。
    solved_l21: dict[int, tuple[list[list[int]], AdversarialMatchResult]] = {}
    for trial_rank in range(cfg.max_root_trials):
        pending_slots = [s for s in loaded_indices if s not in solved_l21 and trial_rank < len(trial_lists[s])]
        if not pending_slots:
            break
        specs = [
            AdversarialMatchSpec(
                snapshot_bytes=chunk[s].candidate.snapshot_bytes,
                winner_seat=chunk[s].winner_seat,
                start_turn=chunk[s].start_turn,
                attacker_mode="mcts",
                defender_mode="greedy",
                attacker_sims=cfg.solver_step_sims,
                defender_sims=0,
                seed=(cfg.seed ^ (s * 7919) ^ (trial_rank * 131)) & 0xFFFFFFFFFFFFFFFF,
                forced_first_wire=trial_lists[s][trial_rank],
                record_trace=False,
            )
            for s in pending_slots
        ]
        outcomes = play_exact_adversarial_batch(assets, cfg, solve_pool, specs)
        for s, res in zip(pending_slots, outcomes, strict=True):
            if res.won and not res.errored:
                solved_l21[s] = (trial_lists[s][trial_rank], res)

    if not solved_l21:
        stats.l2_seconds += time.perf_counter() - t0
        return []
    stats.l2_solved_any += len(solved_l21)

    # 早剪枝：若对阵贪心防守时步数远不足下限（给强防守加步留 1 步余量），无需消耗高预算强防守验真。
    pre_verify_slots: list[int] = []
    min_w_l21 = max(1, cfg.min_winner_steps - 1)
    for s in sorted(solved_l21.keys()):
        _, res = solved_l21[s]
        if res.winner_nonforced_steps < min_w_l21:
            stats.gate_rejected_steps += 1
            continue
        pre_verify_slots.append(s)

    if not pre_verify_slots:
        stats.l2_seconds += time.perf_counter() - t0
        return []

    # 3. L2.2 独立高预算强搜索防守验真（更换独立随机种子与更高防守预算，同步录制权威完整 PV）。
    verify_slots = pre_verify_slots
    verify_specs: list[AdversarialMatchSpec] = []
    for s in verify_slots:
        best_wire, _ = solved_l21[s]
        item = chunk[s]
        verify_specs.append(
            AdversarialMatchSpec(
                snapshot_bytes=item.candidate.snapshot_bytes,
                winner_seat=item.winner_seat,
                start_turn=item.start_turn,
                attacker_mode="mcts",
                defender_mode="mcts",
                attacker_sims=cfg.solver_step_sims,
                defender_sims=cfg.verify_defender_sims,
                seed=(cfg.seed ^ 0x22222222 ^ (s * 997)) & 0xFFFFFFFFFFFFFFFF,
                forced_first_wire=best_wire,
                record_trace=True,
            )
        )

    verify_outcomes = play_exact_adversarial_batch(assets, cfg, solve_pool, verify_specs)
    passed_main_verify: dict[int, tuple[list[list[int]], AdversarialMatchResult]] = {}
    policy_only_fallback: list[int] = []
    for s, strong_def_res in zip(verify_slots, verify_outcomes, strict=True):
        best_wire, _ = solved_l21[s]
        if strong_def_res.won and not strong_def_res.errored:
            ws = chunk[s].winner_seat
            w_steps = sum(1 for pt in strong_def_res.trace if pt.seat == ws and not pt.forced)
            d_steps = sum(1 for pt in strong_def_res.trace if pt.seat != ws and not pt.forced)
            if w_steps < cfg.min_winner_steps:
                stats.gate_rejected_steps += 1
                continue
            if d_steps < cfg.min_defender_decisions:
                stats.gate_rejected_defender_decisions += 1
                continue
            passed_main_verify[s] = (best_wire, strong_def_res)
        else:
            stats.l2_refuted_by_search_defender += 1
            if not cfg.only_strict_forced_win:
                policy_only_fallback.append(s)

    if policy_only_fallback:
        fb_specs = [
            AdversarialMatchSpec(
                snapshot_bytes=chunk[s].candidate.snapshot_bytes,
                winner_seat=chunk[s].winner_seat,
                start_turn=chunk[s].start_turn,
                attacker_mode="mcts",
                defender_mode="greedy",
                attacker_sims=cfg.solver_step_sims,
                defender_sims=0,
                seed=(cfg.seed ^ 0x11111111 ^ s) & 0xFFFFFFFFFFFFFFFF,
                forced_first_wire=solved_l21[s][0],
                record_trace=True,
            )
            for s in policy_only_fallback
        ]
        fb_outcomes = play_exact_adversarial_batch(assets, cfg, solve_pool, fb_specs)
        for s, fb_res in zip(policy_only_fallback, fb_outcomes, strict=True):
            if fb_res.won and not fb_res.errored:
                passed_main_verify[s] = (solved_l21[s][0], fb_res)

    if not passed_main_verify:
        stats.l2_seconds += time.perf_counter() - t0
        return []

    # 4. L2.3 窄门反平庸精确审计前置：先核对其他可疑根首步与纯网贪心对阵强防守结果，
    #    立即淘汰不满足窄门上限的宽胜局，避免对平庸局浪费昂贵的反制分支穷举验真。
    sharp_specs: list[AdversarialMatchSpec] = []
    sharp_meta: list[tuple[int, str, int]] = []
    best_idx_by_slot: dict[int, int] = {}

    for s, (best_wire, _) in passed_main_verify.items():
        item = chunk[s]
        b_key = wire_key(best_wire)
        b_idx = next((i for i, w in enumerate(item.legal_wires) if wire_key(w) == b_key), -1)
        best_idx_by_slot[s] = b_idx

        # 检查纯网贪心打到底对阵强搜索防守的结果。
        sharp_specs.append(
            AdversarialMatchSpec(
                snapshot_bytes=item.candidate.snapshot_bytes,
                winner_seat=item.winner_seat,
                start_turn=item.start_turn,
                attacker_mode="greedy",
                defender_mode="mcts",
                attacker_sims=0,
                defender_sims=cfg.defender_sims,
                seed=(cfg.seed ^ 0x55555555 ^ s) & 0xFFFFFFFFFFFFFFFF,
                forced_first_wire=None,
                record_trace=False,
            )
        )
        sharp_meta.append((s, "greedy_vs_search", item.greedy_idx))

        # 收集待复核的其他根动作：全部其他 L1 胜出动作 + Top-C 高 Q/高先验非 L1 动作。
        to_check: list[int] = [i for i in item.l1_win_indices if i != b_idx]
        checked_set = set(to_check)
        checked_set.add(b_idx)
        extra_order = sorted(
            [i for i in range(len(item.legal_wires)) if i not in checked_set],
            key=lambda i: (root_q_maps[s].get(wire_key(item.legal_wires[i]), -1.0), item.priors[i]),
            reverse=True,
        )
        to_check.extend(extra_order[: cfg.sharpness_extra_checks])

        for alt_idx in to_check:
            sharp_specs.append(
                AdversarialMatchSpec(
                    snapshot_bytes=item.candidate.snapshot_bytes,
                    winner_seat=item.winner_seat,
                    start_turn=item.start_turn,
                    attacker_mode="mcts",
                    defender_mode="mcts",
                    attacker_sims=cfg.solver_step_sims,
                    defender_sims=cfg.defender_sims,
                    seed=(cfg.seed ^ 0x66666666 ^ (s * 101 + alt_idx)) & 0xFFFFFFFFFFFFFFFF,
                    forced_first_wire=item.legal_wires[alt_idx],
                    record_trace=False,
                )
            )
            sharp_meta.append((s, "alt", alt_idx))

    sharp_outcomes = play_exact_adversarial_batch(assets, cfg, solve_pool, sharp_specs)
    alt_wins_by_slot: Counter[int] = Counter()
    greedy_vs_search_win: dict[int, bool] = {}

    for (s, kind, _), res in zip(sharp_meta, sharp_outcomes, strict=True):
        if kind == "greedy_vs_search":
            greedy_vs_search_win[s] = res.won
        elif res.won:
            alt_wins_by_slot[s] += 1

    narrow_survivors: dict[int, tuple[list[list[int]], AdversarialMatchResult, int, int, float]] = {}
    for s, (best_wire, v_res) in passed_main_verify.items():
        item = chunk[s]
        total_root = max(1, len(item.legal_wires))
        win_root_cnt = 1 + int(alt_wins_by_slot.get(s, 0))
        win_ratio = win_root_cnt / total_root
        if win_ratio > cfg.max_winning_root_ratio:
            stats.gate_rejected_sharpness += 1
            continue
        narrow_survivors[s] = (best_wire, v_res, win_root_cnt, total_root, win_ratio)

    if not narrow_survivors:
        stats.l2_seconds += time.perf_counter() - t0
        return []

    # 5. L2.2b 关键防守节点高威胁反制分支穷举验真（防止单线偶胜、严格核查链/战斗反制窗）。
    branch_refute_specs: list[AdversarialMatchSpec] = []
    branch_owner: list[int] = []
    if cfg.verify_branch_points > 0 and cfg.verify_branch_width > 0:
        def_opts = build_exact_search_options(
            sims=cfg.verify_defender_sims,
            quiescence_depth=cfg.quiescence_depth,
            synergy_search=use_syn,
            is_root=True,
        )
        # 收集所有待探测的关键防守节点快照，批量跑防守 MCTS 提取最强反制分支。
        def_probe_nodes: list[tuple[int, RecordedDecisionPoint]] = []
        for s, (_, verified_res, _, _, _) in narrow_survivors.items():
            def_points = [
                pt
                for pt in verified_res.trace
                if pt.seat != chunk[s].winner_seat and (not pt.forced) and pt.snapshot_before is not None
            ]
            # 优先选取法术链响应窗、战斗窗与较早出现的关键防守点。
            def_points.sort(
                key=lambda pt: (
                    0 if pt.is_chain_window else (1 if pt.is_showdown else 2),
                    pt.step,
                )
            )
            for pt in def_points[: cfg.verify_branch_points]:
                def_probe_nodes.append((s, pt))

        b_width = min(solve_pool.num_envs, max(1, cfg.mcts_batch_size))
        for p_start in range(0, len(def_probe_nodes), b_width):
            p_chunk = def_probe_nodes[p_start : p_start + b_width]
            p_slots: list[int] = []
            for p_slot, (_, pt) in enumerate(p_chunk):
                try:
                    assert pt.snapshot_before is not None
                    solve_pool.load_snapshot_exact(p_slot, pt.snapshot_before)
                    p_slots.append(p_slot)
                except Exception:  # noqa: BLE001
                    continue
            if not p_slots:
                continue
            _, def_mcts = run_exact_mcts_batch(
                assets,
                solve_pool,
                p_slots,
                def_opts,
                seed=(cfg.seed ^ 0x33333333 ^ p_start) & 0xFFFFFFFFFFFFFFFF,
                use_synergy_sidecar=use_syn,
            )
            for p_slot in p_slots:
                owner_slot, pt = p_chunk[p_slot]
                d_res = def_mcts.get(p_slot)
                if d_res is None:
                    continue
                d_paths = [p.tolist() for p in split_paths(d_res["actions"])]
                d_qs = [float(x) for x in d_res["q_means"].tolist()]
                d_priors = [float(x) for x in d_res["prior"].tolist()]
                already = wire_key(pt.wire)
                # 防守方高威胁反制集合：MCTS 最高 Q + 纯网最高先验 + 链窗反应动作。
                ranked = sorted(
                    range(len(d_paths)),
                    key=lambda i: (d_qs[i], d_priors[i]),
                    reverse=True,
                )
                prior_top = sorted(range(len(d_paths)), key=lambda i: d_priors[i], reverse=True)
                counters: list[list[list[int]]] = []
                seen_c: set[tuple[tuple[int, int, int, int], ...]] = {already}
                for idx in ranked[: cfg.verify_branch_width] + prior_top[:1]:
                    w = d_paths[idx]
                    k = wire_key(w)
                    if k not in seen_c:
                        seen_c.add(k)
                        counters.append(w)
                    if len(counters) >= cfg.verify_branch_width:
                        break
                assert pt.snapshot_before is not None
                for c_idx, counter_wire in enumerate(counters):
                    branch_refute_specs.append(
                        AdversarialMatchSpec(
                            snapshot_bytes=pt.snapshot_before,
                            winner_seat=chunk[owner_slot].winner_seat,
                            start_turn=chunk[owner_slot].start_turn,
                            attacker_mode="mcts",
                            defender_mode="mcts",
                            attacker_sims=cfg.solver_step_sims,
                            defender_sims=cfg.verify_defender_sims,
                            seed=(cfg.seed ^ 0x44444444 ^ (owner_slot * 31 + c_idx)) & 0xFFFFFFFFFFFFFFFF,
                            forced_first_wire=counter_wire,
                            record_trace=False,
                        )
                    )
                    branch_owner.append(owner_slot)

    refuted_slots: set[int] = set()
    if branch_refute_specs:
        branch_outcomes = play_exact_adversarial_batch(assets, cfg, solve_pool, branch_refute_specs)
        for owner_slot, b_res in zip(branch_owner, branch_outcomes, strict=True):
            if not b_res.won:
                refuted_slots.add(owner_slot)

    accepted: list[SolvedL2Candidate] = []
    for s in sorted(narrow_survivors.keys()):
        best_wire, v_res, win_root_cnt, total_root, win_ratio = narrow_survivors[s]
        if s in refuted_slots:
            stats.l2_refuted_by_search_defender += 1
            if cfg.only_strict_forced_win:
                continue
            tier = "policy_only_win"
        else:
            stats.l2_strict_forced_win += 1
            tier = "strict_forced_win"
        item = chunk[s]
        q_best = float(root_q_maps[s].get(wire_key(best_wire), root_q_best[s]))
        v_priv = max(0.0, min(1.0, 0.5 * (q_best + 1.0)))
        accepted.append(
            SolvedL2Candidate(
                l1=item,
                best_root_wire=best_wire,
                best_root_idx=best_idx_by_slot[s],
                verification_tier=tier,
                pv_trace=v_res.trace,
                v_priv=round(v_priv, 6),
                mcts_root_q_best=round(q_best, 6),
                winning_root_actions=win_root_cnt,
                total_root_actions=total_root,
                winning_root_ratio=round(win_ratio, 6),
                policy_greedy_wins_vs_search=bool(greedy_vs_search_win.get(s, False)),
            )
        )

    stats.l2_seconds += time.perf_counter() - t0
    return accepted


# ============================================================================
# Stage 3 · 四维复杂度门禁、次序敏感性校验、牌库顺序敏感度探针与去重
# ============================================================================


def run_stage3_gates_and_probes(
    assets: LoadedEndgameAssets,
    cfg: EndgameGenConfig,
    solved_batch: Sequence[SolvedL2Candidate],
    solve_pool: Any,
    *,
    accepted_fingerprints: set[str],
    per_game_counts: Counter[str],
    per_matchup_counts: Counter[str],
    next_puzzle_index: int,
    stats: FunnelStats,
) -> list[VerifiedPuzzle]:
    """对通过 L2 验真的残局执行步骤/机制复杂度统计、次序敏感度校验、牌库顺序探针与去重

    Args:
        assets: 已加载的模型与桥接资产。
        cfg: 生成配置。
        solved_batch: 通过 L2 验真与窄门过滤的候选列表。
        solve_pool: 开启特权的求解环境池。
        accepted_fingerprints: 全局已录用公开局面指纹集（原地更新）。
        per_game_counts: 每母局已录用计数（原地更新）。
        per_matchup_counts: 每构筑对阵已录用计数（原地更新）。
        next_puzzle_index: 起始残局编号偏移。
        stats: 漏斗统计累计对象。

    Returns:
        本批通过全部四维硬门禁并完成指标标定的 `VerifiedPuzzle` 列表。
    """
    t0 = time.perf_counter()
    if not solved_batch:
        return []

    card_ids = list(solve_pool.card_ids)
    replay_pool = assets.make_pool(2, enable_privileged=True, known_to_viewer=True)

    # 1. 在干净精确槽上逐步回放 PV，提取步数、机制复合度标签、盘面摘要与次序敏感度分叉点。
    staged: list[dict[str, Any]] = []
    order_probe_specs: list[AdversarialMatchSpec] = []
    order_probe_owner: list[int] = []

    for item in solved_batch:
        cand = item.l1.candidate
        fp = str(cand.metrics["public_board_fingerprint"])
        matchup = f"{cand.metrics['deck_ids'][0]}__vs__{cand.metrics['deck_ids'][1]}"
        if (
            fp in accepted_fingerprints
            or per_game_counts[cand.source_game_id] >= cfg.max_puzzles_per_game
            or per_matchup_counts[matchup] >= cfg.max_puzzles_per_matchup
        ):
            stats.gate_rejected_dedup += 1
            continue

        try:
            replay_pool.load_snapshot_exact(0, cand.snapshot_bytes)
            board_summary = replay_pool.slot_board_summary(0)
            root_meta = replay_pool.endgame_metrics_for_slots([0])[0]
        except Exception:  # noqa: BLE001
            continue

        winner_seat = item.l1.winner_seat
        start_turn = int(root_meta["turn"])
        prev_deck_actions = int(root_meta["deck_actions_count"])
        prev_deck_total = int(root_meta["actor_deck_left"]) + int(root_meta["opp_deck_left"])
        prev_bf_ctrl = list(root_meta["battlefield_controllers"])
        changed_bfs: set[int] = set()

        pv_steps: list[PvStep] = []
        winner_nonforced = 0
        defender_nontrivial = 0
        has_chain_interaction = bool(root_meta["is_chain_window"])
        has_allocate_or_set = False
        has_quiet_setup_move = False
        has_draw_or_search_deck = False
        order_snapshots: list[tuple[bytes, list[list[int]]]] = []
        replay_ok = True
        final_winner: int | None = None
        last_turn = start_turn

        for step_idx, pt in enumerate(item.pv_trace):
            cur_meta = replay_pool.endgame_metrics_for_slots([0])[0]
            last_turn = int(cur_meta["turn"])
            cur_actor = int(cur_meta["actor"])
            if cur_actor != pt.seat:
                replay_ok = False
                break
            obs_single = replay_pool.observe_for_slots([0])
            desc = describe_wire_action(obs_single, pt.wire, card_ids)
            legal_cnt = int(cur_meta["legal_action_count"])
            is_forced = legal_cnt <= 1
            if cur_actor == winner_seat and not is_forced:
                winner_nonforced += 1
                if len(order_snapshots) < cfg.order_probe_steps:
                    order_snapshots.append((replay_pool.save_snapshot(0), pt.wire))
            elif cur_actor != winner_seat and not is_forced:
                defender_nontrivial += 1

            if bool(cur_meta["is_chain_window"]):
                has_chain_interaction = True
            root_verb = int(pt.wire[0][1]) if pt.wire and pt.wire[0][0] == 0 else -1
            if root_verb in (VERB_CHOOSE_SET, VERB_CHOOSE_ORDER, VERB_CHOOSE_ALLOCATE):
                has_allocate_or_set = True

            scores_before = list(cur_meta["scores"])
            units_before = int(cur_meta["board_units"])

            winners, errors = replay_pool.step_resilient([(0, pt.wire)])
            if errors[0] is not None:
                replay_ok = False
                break

            if winners[0] is not None:
                final_winner = int(winners[0])
                scores_after = list(scores_before)
                scores_after[final_winner] = max(scores_after[final_winner], int(root_meta["win_target"]))
                pv_steps.append(
                    PvStep(
                        step=step_idx,
                        seat=cur_actor,
                        turn=last_turn,
                        forced=is_forced,
                        legal_count=legal_cnt,
                        phase_tag=str(cur_meta["phase_tag"]),
                        wire=pt.wire,
                        desc=desc,
                        scores_after=scores_after,
                        deck_actions_delta=0,
                    )
                )
                break

            post_meta = replay_pool.endgame_metrics_for_slots([0])[0]
            cur_deck_actions = int(post_meta["deck_actions_count"])
            cur_deck_total = int(post_meta["actor_deck_left"]) + int(post_meta["opp_deck_left"])
            deck_delta = max(0, cur_deck_actions - prev_deck_actions)
            if deck_delta > 0 or cur_deck_total < prev_deck_total:
                has_draw_or_search_deck = True
            prev_deck_actions = cur_deck_actions
            prev_deck_total = cur_deck_total

            post_bf_ctrl = list(post_meta["battlefield_controllers"])
            for bf_i, (old_c, new_c) in enumerate(zip(prev_bf_ctrl, post_bf_ctrl, strict=False)):
                if old_c != new_c:
                    changed_bfs.add(bf_i)
            prev_bf_ctrl = post_bf_ctrl

            if bool(post_meta["is_chain_window"]) and int(post_meta["actor"]) != cur_actor:
                has_chain_interaction = True

            scores_after = list(post_meta["scores"])
            units_after = int(post_meta["board_units"])
            if (
                cur_actor == winner_seat
                and not is_forced
                and root_verb not in (VERB_PASS, VERB_END_TURN)
                and scores_after[winner_seat] == scores_before[winner_seat]
                and units_after >= units_before
            ):
                has_quiet_setup_move = True

            pv_steps.append(
                PvStep(
                    step=step_idx,
                    seat=cur_actor,
                    turn=last_turn,
                    forced=is_forced,
                    legal_count=legal_cnt,
                    phase_tag=str(cur_meta["phase_tag"]),
                    wire=pt.wire,
                    desc=desc,
                    scores_after=scores_after,
                    deck_actions_delta=deck_delta,
                )
            )

        if not replay_ok or final_winner != winner_seat:
            continue
        if winner_nonforced < cfg.min_winner_steps:
            stats.gate_rejected_steps += 1
            continue
        if defender_nontrivial < cfg.min_defender_decisions:
            stats.gate_rejected_defender_decisions += 1
            continue

        has_multi_battlefield = (
            len(changed_bfs) >= 2
            or int(root_meta["occupied_battlefields"]) >= 2
            and (len(changed_bfs) >= 1 or int(root_meta["contested_battlefields"]) >= 2)
        )

        # 为次序敏感性校验挑选每个关键步的最强次优合法动作。
        stage_idx = len(staged)
        for snap_step, chosen_wire in order_snapshots:
            try:
                replay_pool.load_snapshot_exact(0, snap_step)
                step_evals, _ = evaluate_policy_batch(
                    replay_pool,
                    assets.model,
                    [0],
                    device=assets.device,
                    use_bf16=assets.use_bf16,
                    greedy=True,
                )
                ev = step_evals.get(0)
                if ev is None or len(ev.legal_wires) < 2:
                    continue
                chosen_k = wire_key(chosen_wire)
                alt_candidates = sorted(
                    [i for i, w in enumerate(ev.legal_wires) if wire_key(w) != chosen_k],
                    key=lambda i: ev.probs[i],
                    reverse=True,
                )
                if not alt_candidates:
                    continue
                alt_wire = ev.legal_wires[alt_candidates[0]]
                order_probe_specs.append(
                    AdversarialMatchSpec(
                        snapshot_bytes=snap_step,
                        winner_seat=winner_seat,
                        start_turn=start_turn,
                        attacker_mode="mcts",
                        defender_mode="mcts",
                        attacker_sims=cfg.solver_step_sims,
                        defender_sims=cfg.defender_sims,
                        seed=(cfg.seed ^ 0x77777777 ^ (stage_idx * 17 + len(order_probe_specs))) & 0xFFFFFFFFFFFFFFFF,
                        forced_first_wire=alt_wire,
                        record_trace=False,
                    )
                )
                order_probe_owner.append(stage_idx)
            except Exception:  # noqa: BLE001
                continue

        staged.append(
            {
                "item": item,
                "fp": fp,
                "matchup": matchup,
                "board_summary": board_summary,
                "root_meta": root_meta,
                "pv_steps": pv_steps,
                "winner_nonforced": winner_nonforced,
                "defender_nontrivial": defender_nontrivial,
                "turns_to_win": max(0, last_turn - start_turn),
                "has_chain_interaction": has_chain_interaction,
                "has_multi_battlefield": has_multi_battlefield,
                "has_draw_or_search_deck": has_draw_or_search_deck,
                "has_allocate_or_set": has_allocate_or_set,
                "has_quiet_setup_move": has_quiet_setup_move,
            }
        )

    if not staged:
        stats.stage3_seconds += time.perf_counter() - t0
        return []

    # 2. 并发运行次序敏感度探针（critical_steps_count）。
    critical_counts: Counter[int] = Counter()
    if order_probe_specs:
        order_outcomes = play_exact_adversarial_batch(assets, cfg, solve_pool, order_probe_specs)
        for owner_idx, o_res in zip(order_probe_owner, order_outcomes, strict=True):
            if not o_res.won:
                critical_counts[owner_idx] += 1

    # 3. 并发运行牌库顺序敏感度探针（固定公开盘面与双方手牌，仅随机重洗未揭示牌库 R 次）。
    deck_probe_specs: list[AdversarialMatchSpec] = []
    deck_probe_owner: list[int] = []
    deck_trials_generated: Counter[int] = Counter()

    if cfg.deck_order_shuffle_trials > 0:
        for stage_idx, row in enumerate(staged):
            item: SolvedL2Candidate = row["item"]
            cand = item.l1.candidate
            try:
                replay_pool.load_snapshot_exact(0, cand.snapshot_bytes)
            except Exception:  # noqa: BLE001
                continue
            base_h = int.from_bytes(hashlib.sha256(cand.candidate_id.encode("utf-8")).digest()[:8], "little")
            for r_idx in range(cfg.deck_order_shuffle_trials):
                p_seed = (base_h ^ ((r_idx + 1) * 0xBF58476D1CE4E5B9) ^ cfg.seed) & 0xFFFFFFFFFFFFFFFF
                w_seed = (base_h ^ 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                try:
                    replay_pool.mutate_slot_deck_order(0, 1, p_seed, w_seed, include_rune_decks=False)
                    shuf_blob = replay_pool.save_snapshot(1)
                except Exception:  # noqa: BLE001
                    continue
                deck_probe_specs.append(
                    AdversarialMatchSpec(
                        snapshot_bytes=shuf_blob,
                        winner_seat=item.l1.winner_seat,
                        start_turn=item.l1.start_turn,
                        attacker_mode="mcts",
                        defender_mode="mcts",
                        attacker_sims=cfg.solver_step_sims,
                        defender_sims=cfg.defender_sims,
                        seed=(cfg.seed ^ 0x88888888 ^ (stage_idx * 37 + r_idx)) & 0xFFFFFFFFFFFFFFFF,
                        forced_first_wire=None,
                        record_trace=False,
                        use_root_budget_on_first=True,
                        root_sims=cfg.solver_root_sims,
                    )
                )
                deck_probe_owner.append(stage_idx)
                deck_trials_generated[stage_idx] += 1

    deck_probe_wins: Counter[int] = Counter()
    if deck_probe_specs:
        d_outcomes = play_exact_adversarial_batch(assets, cfg, solve_pool, deck_probe_specs)
        for owner_idx, d_res in zip(deck_probe_owner, d_outcomes, strict=True):
            if d_res.won:
                deck_probe_wins[owner_idx] += 1

    # 4. 汇总终选指标、执行牌库敏感度/去重终门禁并封装 VerifiedPuzzle。
    exported: list[VerifiedPuzzle] = []
    puzzle_seq = next_puzzle_index
    for stage_idx, row in enumerate(staged):
        fp = row["fp"]
        matchup = row["matchup"]
        item = row["item"]
        cand = item.l1.candidate
        if (
            fp in accepted_fingerprints
            or per_game_counts[cand.source_game_id] >= cfg.max_puzzles_per_game
            or per_matchup_counts[matchup] >= cfg.max_puzzles_per_matchup
        ):
            stats.gate_rejected_dedup += 1
            continue

        trials = int(deck_trials_generated.get(stage_idx, 0))
        shuf_wins = int(deck_probe_wins.get(stage_idx, 0))
        deck_sensitivity = round(1.0 - (shuf_wins / trials), 4) if trials > 0 else 0.0
        deck_critical = bool(
            row["has_draw_or_search_deck"] and deck_sensitivity >= cfg.deck_order_sensitivity_threshold
        )
        if cfg.require_deck_order_sensitive and not deck_critical:
            stats.gate_rejected_deck_order += 1
            continue

        b_idx = item.best_root_idx
        win_prior = float(item.l1.priors[b_idx]) if 0 <= b_idx < len(item.l1.priors) else 0.0
        sorted_priors = sorted(item.l1.priors, reverse=True)
        win_rank = next((r + 1 for r, p in enumerate(sorted_priors) if p <= win_prior + 1e-12), len(sorted_priors))
        policy_greedy_wins = bool(item.l1.policy_greedy_wins)
        policy_blunder = not policy_greedy_wins
        rm = row["root_meta"]

        metrics_out: dict[str, Any] = {
            "board_entities": int(rm["board_entities"]),
            "board_units": int(rm["board_units"]),
            "board_gear": int(rm["board_gear"]),
            "concealed_count": int(rm["concealed_count"]),
            "chain_len": int(rm["chain_len"]),
            "is_chain_window": bool(rm["is_chain_window"]),
            "is_showdown": bool(rm["is_showdown"]),
            "occupied_battlefields": int(rm["occupied_battlefields"]),
            "contested_battlefields": int(rm["contested_battlefields"]),
            "total_hand": int(rm["total_hand"]),
            "actor_hand": int(rm["actor_hand"]),
            "opp_hand": int(rm["opp_hand"]),
            "actor_available_resources": int(rm["actor_available_resources"]),
            "opp_available_resources": int(rm["opp_available_resources"]),
            "actor_total_resources": int(rm["actor_total_resources"]),
            "opp_total_resources": int(rm["opp_total_resources"]),
            "actor_deck_left": int(rm["actor_deck_left"]),
            "opp_deck_left": int(rm["opp_deck_left"]),
            "v_pub": round(float(cand.v_pub), 6),
            "v_priv": item.v_priv,
            "mcts_root_q_best": item.mcts_root_q_best,
            "policy_entropy": round(float(cand.policy_entropy), 6),
            "policy_greedy_wins": policy_greedy_wins,
            "policy_greedy_wins_vs_search": item.policy_greedy_wins_vs_search,
            "policy_blunder": policy_blunder,
            "winning_action_prior": round(win_prior, 6),
            "winning_action_rank": int(win_rank),
            "winning_root_actions": item.winning_root_actions,
            "total_root_actions": item.total_root_actions,
            "winning_root_ratio": item.winning_root_ratio,
            "winner_nonforced_steps": int(row["winner_nonforced"]),
            "defender_nontrivial_decisions": int(row["defender_nontrivial"]),
            "total_pv_steps": len(row["pv_steps"]),
            "turns_to_win": int(row["turns_to_win"]),
            "critical_steps_count": int(critical_counts.get(stage_idx, 0)),
            "deck_order_sensitivity": deck_sensitivity,
            "deck_order_shuffle_trials": trials,
            "deck_order_shuffle_wins": shuf_wins,
            "deck_order_critical": deck_critical,
            "has_chain_interaction": bool(row["has_chain_interaction"]),
            "has_multi_battlefield": bool(row["has_multi_battlefield"]),
            "has_draw_or_search_deck": bool(row["has_draw_or_search_deck"]),
            "has_allocate_or_set": bool(row["has_allocate_or_set"]),
            "has_quiet_setup_move": bool(row["has_quiet_setup_move"]),
        }
        metrics_out["complexity_score"] = compute_complexity_score(metrics_out)

        accepted_fingerprints.add(fp)
        per_game_counts[cand.source_game_id] += 1
        per_matchup_counts[matchup] += 1
        puzzle_seq += 1

        exported.append(
            VerifiedPuzzle(
                puzzle_id=f"eg_{cfg.run_id}_{puzzle_seq:05d}",
                source_type=cand.source_type,
                mutation_mode=cand.mutation_mode,
                source_game_id=cand.source_game_id,
                decks=list(rm["deck_ids"]),
                winner_seat=item.l1.winner_seat,
                turn=int(rm["turn"]),
                scores=list(rm["scores"]),
                win_target=int(rm["win_target"]),
                phase_tag=str(rm["phase_tag"]),
                verification_tier=item.verification_tier,
                public_board_fingerprint=fp,
                deck_orders_sha256=str(rm["deck_orders_sha256"]),
                snapshot_bytes=cand.snapshot_bytes,
                metrics=metrics_out,
                board_summary=row["board_summary"],
                pv=row["pv_steps"],
            )
        )

    stats.stage3_seconds += time.perf_counter() - t0
    return exported
