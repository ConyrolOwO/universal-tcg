"""400 局（可配对数）固定镜像离线评测竞技场（严格纯公开 `enable_privileged=False`）

支持四种零泄露纯公开对手模式：
- `--opponent tactical`：待测模型 vs 升级版 V3 通用 Rust 确定性启发式教师；
- `--opponent legacy_tactical`：待测模型 vs 冻结旧版 V2 1-ply 启发式教师（Gate 2 L1 基准对齐）；
- `--opponent random`：待测模型 vs 均匀随机合法基线；
- `--opponent <path.inference.safetensors|.pt>`：待测模型 A vs 对照模型 B 镜像对打。
输出总胜率、Wilson 95% 单侧置信下界、先后手胜率、规则和局/限步截断分离计数、36 套逐卡组短板榜与搜索诊断指标。
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from tcg_ai.common.cli.flat import bridge
from tcg_ai.common.cli.sampling import (
    AI_ROOT,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    DEFAULT_PERSONAS_PATH,
    load_card_table,
    load_public_net_from_weights,
    make_artifact_metadata,
    resolve_device,
    save_json,
)
from tcg_ai.common.evaluation.matches.arena import build_mirror_schedule, wilson_lower_bound
from tcg_ai.common.features.contracts import ChoiceSchemaKind, ModelConfig, PublicObsBatch, TerminalStatus
from tcg_ai.common.inference.service import PublicInferenceService
from tcg_ai.common.search import (
    FPU_MODES,
    SEARCH_BUDGETS,
    VOTE_MODES,
    MctsSearchEngine,
    is_opening_mulligan_mask,
)
from tcg_ai.common.training.learner.tempo import classify_terminal


def _sample_random_action(
    pub_raw: dict[str, np.ndarray],
    slot_id: int,
    rng: random.Random,
    pool: bridge.RiftboundEnvPool,
) -> tuple[str, Any]:
    """为单个环境槽位生成均匀随机的合法兜底动作"""
    schema = int(pub_raw["choice_schema_kind"][slot_id])
    legal_indices = np.flatnonzero(pub_raw["cand_mask"][slot_id]).tolist()
    cand_cnt = len(legal_indices)
    if cand_cnt <= 0:
        if schema == ChoiceSchemaKind.SET:
            return ("set", [])
        if schema == ChoiceSchemaKind.ORDERED:
            return ("ordered", [])
        if schema == ChoiceSchemaKind.ALLOCATE:
            return ("allocate", [])
        return ("option", 0)
    if schema == ChoiceSchemaKind.OPTION:
        return ("option", rng.choice(legal_indices))
    if schema in (ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED):
        tag = "ordered" if schema == ChoiceSchemaKind.ORDERED else "set"
        picked: list[int] = []
        while True:
            mask, can_stop = pool.set_prefix_legality(slot_id, picked)
            if can_stop:
                return tag, picked
            candidates = [idx for idx, valid in enumerate(mask) if valid]
            if not candidates:
                return tag, []
            picked.append(rng.choice(candidates))
    budget = max(int(pub_raw["choice_budget"][slot_id]), 0)
    min_each = int(pub_raw["choice_alloc_min_each"][slot_id])
    max_each = int(pub_raw["choice_alloc_max_each"][slot_id])
    remaining = budget - min_each * cand_cnt
    amounts: list[tuple[int, int]] = []
    for idx in legal_indices:
        extra = min(max(remaining, 0), max_each - min_each)
        if min_each + extra > 0:
            amounts.append((idx, min_each + extra))
        remaining -= extra
    return "allocate", amounts


def parse_args() -> argparse.Namespace:
    """解析固定镜像评测竞技场命令行参数"""
    parser = argparse.ArgumentParser(description="固定镜像离线评测竞技场（纯公开零泄露）")
    parser.add_argument("--weights", type=Path, required=True, help="待测模型权重（.inference.safetensors 或 .pt）")
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v3_tiny.yaml")
    parser.add_argument(
        "--opponent",
        type=str,
        default="tactical",
        help="对手类型：tactical / legacy_tactical / random / 另一份权重路径（.inference.safetensors 或 .pt）",
    )
    parser.add_argument("--opponent-config", type=Path, default=None, help="当对手为神经网络时的模型配置路径")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--personas", type=Path, default=DEFAULT_PERSONAS_PATH)
    parser.add_argument(
        "--tactical-persona",
        type=str,
        default="balanced_lookahead",
        help="当 --opponent tactical 时使用的确定性教师人格名（默认 balanced_lookahead）",
    )
    parser.add_argument("--num-pairs", type=int, default=200, help="镜像对数（200 对 = 400 局）")
    parser.add_argument("--num-envs", type=int, default=36, help="并发评测环境数")
    parser.add_argument("--greedy", action="store_true", help="是否使用贪心最大概率选招")
    parser.add_argument("--temperature", type=float, default=0.5, help="非贪心采样温度")
    parser.add_argument("--expose-mulligan", action="store_true", help="启用公开策略选招的开局起手调度")
    profiles = ("none", *SEARCH_BUDGETS)
    parser.add_argument("--search-budget", choices=profiles, default="none", help="待测模型的原生搜索预算")
    parser.add_argument("--opponent-search-budget", choices=profiles, default="none", help="对照模型的原生搜索预算")
    parser.add_argument("--search-worlds", type=int, help="覆写开启搜索的世界数量")
    parser.add_argument("--search-sims", type=int, help="覆写开启搜索的逐世界模拟次数")
    parser.add_argument("--search-deadline-ms", type=int, help="覆写开启搜索的原生阶段截止时长")
    parser.add_argument("--search-risk-lambda", type=float, help="覆写开启搜索的风险惩罚系数")
    parser.add_argument(
        "--search-vote-mode",
        choices=VOTE_MODES,
        default=None,
        help="覆写开启搜索的跨世界投票模式（improved=先验正则化改进策略，visits=总访问量）",
    )
    parser.add_argument("--search-c-scale", type=float, default=None, help="覆写开启搜索的 sigma(q) 尺度系数")
    parser.add_argument("--search-c-puct", type=float, default=None, help="覆写开启搜索的 PUCT 探索常数")
    parser.add_argument("--search-fpu-mode", choices=FPU_MODES, default=None, help="覆写未访问子节点 FPU 模式")
    parser.add_argument("--search-root-fpu-reduction", type=float, default=None, help="覆写根层 FPU 折减量")
    parser.add_argument("--search-child-fpu-reduction", type=float, default=None, help="覆写内部层 FPU 折减量")
    parser.add_argument("--search-min-key-visits", type=int, default=None, help="覆写关键根动作每世界最低访问数")
    parser.add_argument("--search-key-coverage-width", type=int, default=None, help="覆写关键动作覆盖宽度")
    parser.add_argument("--search-root-puct", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--search-root-gumbel-scale", type=float, default=None)
    parser.add_argument("--search-beam-width", type=int, default=6, help="根层组合选票束宽")
    parser.add_argument("--search-leaf-beam-width", type=int, default=1, help="深层叶节点组合选票束宽")
    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 编译公开模型前向")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--out-json", type=Path, default=None, help="可选评测报告 JSON 输出路径")
    args = parser.parse_args()
    if args.opponent_search_budget != "none" and args.opponent in ("tactical", "legacy_tactical", "random"):
        parser.error("--opponent-search-budget 需要为 --opponent 指定模型权重")
    if min(args.num_pairs, args.num_envs, args.search_beam_width, args.search_leaf_beam_width) < 1:
        parser.error("--num-pairs、--num-envs 及搜索束宽必须为正整数")
    return args


def main() -> None:
    """运行严格纯公开（`enable_privileged=False`）固定镜像赛并输出汇总报告"""
    args = parse_args()
    device = resolve_device(args.device)
    rng = random.Random(args.seed)
    search_rng = random.Random(args.seed)

    # 强制关闭特权观测，在运行时物理保证评测零泄露。
    pool_kwargs: dict[str, object] = {
        "enable_privileged": False,
        "fold_forced_single": True,
        "record_trace": False,
    }
    if args.expose_mulligan:
        pool_kwargs["expose_mulligan"] = True
    pool = bridge.RiftboundEnvPool(str(args.pack_path), str(args.decks_dir), args.num_envs, **pool_kwargs)
    if args.personas.exists():
        pool.load_personas_yaml(args.personas.read_text(encoding="utf-8"))
    persona_names = pool.persona_names()
    tactical_persona_idx = persona_names.index(args.tactical_persona) if args.tactical_persona in persona_names else 0
    deck_ids = pool.deck_ids()
    num_decks = len(deck_ids)
    card_ids = pool.card_ids()
    struct_features = pool.card_struct_features() if hasattr(pool, "card_struct_features") else None
    card_table = load_card_table(card_ids, args.emb_path, struct_features=struct_features)

    cfg_a = ModelConfig.from_yaml(args.model_config)
    meta_a = make_artifact_metadata(cfg_a, card_table, args.pack_path, card_ids=card_ids)
    net_a = load_public_net_from_weights(
        cfg_a,
        card_table,
        args.weights,
        device,
        pack_path=args.pack_path,
        expected_metadata=meta_a,
    )
    if args.compile:
        net_a.enable_compile()
    svc_a = PublicInferenceService(net_a, device=device)
    search_a = (
        MctsSearchEngine(svc_a, beam_width=args.search_beam_width, leaf_beam_width=args.search_leaf_beam_width)
        if args.search_budget != "none"
        else None
    )

    svc_b: PublicInferenceService | None = None
    search_b: MctsSearchEngine | None = None
    opp_mode = args.opponent
    if opp_mode not in ("tactical", "legacy_tactical", "random"):
        opp_path = Path(opp_mode)
        cfg_b = ModelConfig.from_yaml(args.opponent_config or args.model_config)
        meta_b = make_artifact_metadata(cfg_b, card_table, args.pack_path, card_ids=card_ids)
        net_b = load_public_net_from_weights(
            cfg_b,
            card_table,
            opp_path,
            device,
            pack_path=args.pack_path,
            expected_metadata=meta_b,
        )
        if args.compile:
            net_b.enable_compile()
        svc_b = PublicInferenceService(net_b, device=device)
        if args.opponent_search_budget != "none":
            search_b = MctsSearchEngine(
                svc_b,
                beam_width=args.search_beam_width,
                leaf_beam_width=args.search_leaf_beam_width,
            )
        opp_mode = "model"
    search_enabled = search_a is not None or search_b is not None
    search_times_ms: list[float] = []
    search_simulations: list[int] = []
    top1_world_coverages: list[float] = []
    protected_admitted_roots = 0

    # 生成对称镜像赛程（每对交换 candidate_seat = 0 / 1）
    schedule = build_mirror_schedule(num_decks=num_decks, num_pairs=args.num_pairs, schedule_seed=args.seed)
    total_games = len(schedule)
    queue: list[tuple[int, int, int, int]] = [(m.deck_a, m.deck_b, m.seed, m.candidate_seat) for m in schedule]

    deck_wins = [0] * num_decks
    deck_total = [0] * num_decks
    seat_wins = [0, 0]
    seat_total = [0, 0]
    actual_first_wins = 0
    actual_first_total = 0
    actual_second_wins = 0
    actual_second_total = 0
    model_wins = 0
    model_losses = 0
    draw_games = 0
    cap_games = 0
    error_games = 0
    error_game_details: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    cursor = 0
    # 槽位元数据：[deck_a, deck_b, seed, model_seat, model_is_actual_first]
    active_slots: dict[int, list[Any]] = {}

    def spawn_batch(slot_ids: list[int]) -> None:
        nonlocal cursor
        updates = []
        for sid in slot_ids:
            if cursor >= total_games:
                break
            da, db, seed, m_seat = queue[cursor]
            cursor += 1
            active_slots[sid] = [da, db, seed, m_seat, None]
            updates.append((sid, da, db, seed, tactical_persona_idx, tactical_persona_idx))
        if updates:
            pool.reset_slots(updates)

    spawn_batch(list(range(min(args.num_envs, total_games))))

    def direct_actions(
        service: PublicInferenceService,
        slots: list[int],
        observations: dict[str, np.ndarray],
    ) -> dict[int, tuple[str, Any]]:
        if not slots:
            return {}
        raw = {name: array[slots] if isinstance(array, np.ndarray) else array for name, array in observations.items()}
        actions, _, _ = service.select_batch_actions(
            PublicObsBatch.from_bridge_dict(raw, device=device),
            greedy=args.greedy,
            temperature=args.temperature,
            pool=pool,
            slot_ids=slots,
        )
        return dict(zip(slots, actions, strict=True))

    def model_actions(
        service: PublicInferenceService,
        engine: MctsSearchEngine | None,
        profile: str,
        slots: list[int],
        observations: dict[str, np.ndarray],
        *,
        opening_mask: np.ndarray,
        record_candidate_stats: bool,
    ) -> dict[int, tuple[str, Any]]:
        nonlocal protected_admitted_roots
        if not slots:
            return {}
        if engine is None:
            return direct_actions(service, slots, observations)

        opening_slots = [sid for sid in slots if bool(opening_mask[sid])]
        search_slots = [sid for sid in slots if not bool(opening_mask[sid])]
        out_map = direct_actions(service, opening_slots, observations)
        if search_slots:
            started = time.perf_counter()
            actions, results = engine.select_batch_actions_mcts(
                pool,
                search_slots,
                profile,
                seed=search_rng.getrandbits(64),
                num_worlds=args.search_worlds,
                sims_per_world=args.search_sims,
                deadline_ms=args.search_deadline_ms,
                risk_lambda=args.search_risk_lambda,
                vote_mode=args.search_vote_mode,
                c_scale=args.search_c_scale,
                c_puct=args.search_c_puct,
                fpu_mode=args.search_fpu_mode,
                root_fpu_reduction=args.search_root_fpu_reduction,
                child_fpu_reduction=args.search_child_fpu_reduction,
                min_key_action_visits_per_world=args.search_min_key_visits,
                key_action_coverage_width=args.search_key_coverage_width,
                root_puct=args.search_root_puct,
                root_gumbel_scale=args.search_root_gumbel_scale,
            )
            per_decision_ms = (time.perf_counter() - started) * 1000.0 / max(len(results), 1)
            search_times_ms.extend([per_decision_ms] * len(results))
            search_simulations.extend(result["simulations_completed"] for result in results)
            if record_candidate_stats:
                for result in results:
                    cands = result["top_candidates"]
                    if cands:
                        top1_world_coverages.append(float(cands[0]["world_coverage"]))
                        if any(bool(item["protected_root_admitted"]) for item in cands):
                            protected_admitted_roots += 1
            out_map.update(zip(search_slots, actions, strict=True))
        return out_map

    while active_slots:
        pub_raw = pool.observe_public()
        opening_mask = is_opening_mulligan_mask(pub_raw)
        acting_seat = pub_raw["acting_seat"]
        for sid, meta in active_slots.items():
            if meta[4] is None:
                actor_is_first = bool(float(pub_raw["global_feat"][sid, 3]) > 0.5)
                meta[4] = actor_is_first if int(acting_seat[sid]) == int(meta[3]) else (not actor_is_first)
        own_slots = [sid for sid, meta in active_slots.items() if int(acting_seat[sid]) == int(meta[3])]
        opp_slots = [sid for sid, meta in active_slots.items() if int(acting_seat[sid]) != int(meta[3])]
        if search_enabled:
            acts_a = model_actions(
                svc_a,
                search_a,
                args.search_budget,
                own_slots,
                pub_raw,
                opening_mask=opening_mask,
                record_candidate_stats=True,
            )
        else:
            pub_batch = PublicObsBatch.from_bridge_dict(pub_raw, device=device)
            acts_a_list, _, _ = svc_a.select_batch_actions(
                pub_batch, greedy=args.greedy, temperature=args.temperature, pool=pool
            )
            acts_a = dict(enumerate(acts_a_list))

        if opp_mode == "tactical":
            acts_opp_list = pool.select_tactical_actions(0.0, 0.0)
            acts_opp = dict(enumerate(acts_opp_list))
        elif opp_mode == "legacy_tactical":
            acts_opp_list = pool.select_legacy_tactical_actions(0.0, 0.0)
            acts_opp = dict(enumerate(acts_opp_list))
        elif svc_b is not None:
            if search_enabled:
                acts_opp = model_actions(
                    svc_b,
                    search_b,
                    args.opponent_search_budget,
                    opp_slots,
                    pub_raw,
                    opening_mask=opening_mask,
                    record_candidate_stats=False,
                )
            else:
                acts_opp_list, _, _ = svc_b.select_batch_actions(
                    pub_batch, greedy=args.greedy, temperature=args.temperature, pool=pool
                )
                acts_opp = dict(enumerate(acts_opp_list))
        else:
            slots = opp_slots if search_enabled else list(range(args.num_envs))
            acts_opp = {sid: _sample_random_action(pub_raw, sid, rng, pool) for sid in slots}

        merged_acts: list[tuple[str, Any]] = [("option", 0)] * args.num_envs
        for sid in own_slots:
            merged_acts[sid] = acts_a[sid]
        for sid in opp_slots:
            merged_acts[sid] = acts_opp[sid]

        step_out = pool.step(merged_acts)
        done_arr = np.asarray(step_out["done"], dtype=bool)
        r0 = np.asarray(step_out["reward_seat_0"], dtype=np.float32)
        r1 = np.asarray(step_out["reward_seat_1"], dtype=np.float32)
        decisions_arr = (
            np.asarray(step_out["total_decisions"], dtype=np.int64)
            if "total_decisions" in step_out
            else np.zeros(args.num_envs, dtype=np.int64)
        )
        errors = step_out["errors"]

        finished_sids: list[int] = []
        for sid in list(active_slots.keys()):
            if not bool(done_arr[sid]):
                continue
            da, db, g_seed, m_seat, m_is_first = active_slots.pop(sid)
            finished_sids.append(sid)
            m_deck = da if m_seat == 0 else db

            status, winner = classify_terminal(
                True,
                errors[sid],
                float(r0[sid]),
                float(r1[sid]),
                int(decisions_arr[sid]),
            )
            if status is None or status == TerminalStatus.ENGINE_ERROR:
                error_games += 1
                error_game_details.append(
                    {
                        "deck0": deck_ids[da],
                        "deck1": deck_ids[db],
                        "seed": int(g_seed),
                        "model_seat": int(m_seat),
                        "model_is_first": m_is_first,
                        "decisions": int(decisions_arr[sid]),
                        "error": str(errors[sid]),
                    }
                )
                continue

            seat_total[m_seat] += 1
            deck_total[m_deck] += 1
            if m_is_first is True:
                actual_first_total += 1
            elif m_is_first is False:
                actual_second_total += 1
            if status == TerminalStatus.DECISIVE and winner == m_seat:
                model_wins += 1
                seat_wins[m_seat] += 1
                deck_wins[m_deck] += 1
                if m_is_first is True:
                    actual_first_wins += 1
                elif m_is_first is False:
                    actual_second_wins += 1
            elif status == TerminalStatus.DECISIVE:
                model_losses += 1
            elif status == TerminalStatus.RULE_DRAW:
                draw_games += 1
            else:
                cap_games += 1

        if finished_sids:
            spawn_batch(finished_sids)

    elapsed = time.perf_counter() - t0
    draws_or_cap = draw_games + cap_games
    valid_games = model_wins + model_losses + draws_or_cap
    winrate = model_wins / max(valid_games, 1)
    wilson_lb = wilson_lower_bound(model_wins, max(valid_games, 1), z=1.645)

    per_deck = []
    weak_decks = []
    for idx, did in enumerate(deck_ids):
        if deck_total[idx] == 0:
            continue
        wr = deck_wins[idx] / deck_total[idx]
        per_deck.append({"deck_id": did, "wins": deck_wins[idx], "games": deck_total[idx], "winrate": round(wr, 4)})
        if wr < 0.40:
            weak_decks.append(did)
    per_deck.sort(key=lambda x: x["winrate"])

    report: dict[str, Any] = {
        "feat_abi_version": meta_a.feat_abi_version,
        "weights": str(args.weights),
        "opponent": args.opponent,
        "expose_mulligan": args.expose_mulligan,
        "scheduled_games": total_games,
        "valid_games": valid_games,
        "error_games": error_games,
        "wins": model_wins,
        "losses": model_losses,
        "draws": draw_games,
        "cap_games": cap_games,
        "draws_or_cap": draws_or_cap,
        "winrate": round(winrate, 4),
        "wilson_lb_95": round(wilson_lb, 4),
        "seat0_winrate": round(seat_wins[0] / max(seat_total[0], 1), 4),
        "seat1_winrate": round(seat_wins[1] / max(seat_total[1], 1), 4),
        "actual_first_games": actual_first_total,
        "actual_first_winrate": round(actual_first_wins / max(actual_first_total, 1), 4),
        "actual_second_games": actual_second_total,
        "actual_second_winrate": round(actual_second_wins / max(actual_second_total, 1), 4),
        "weak_deck_count": len(weak_decks),
        "weak_decks": weak_decks,
        "error_game_details": error_game_details,
        "elapsed_seconds": round(elapsed, 2),
        "games_per_second": round(valid_games / max(elapsed, 1e-6), 2),
        "per_deck": per_deck,
    }
    if search_enabled:
        report.update(
            search_budget=args.search_budget,
            opponent_search_budget=args.opponent_search_budget,
            searched_decisions=len(search_times_ms),
            mean_search_ms=round(float(np.mean(search_times_ms)), 4) if search_times_ms else 0.0,
            p95_search_ms=round(float(np.percentile(search_times_ms, 95)), 4) if search_times_ms else 0.0,
            mean_search_simulations=round(float(np.mean(search_simulations)), 2) if search_simulations else 0.0,
            protected_admitted_roots=protected_admitted_roots,
            mean_top1_world_coverage=round(float(np.mean(top1_world_coverages)), 4) if top1_world_coverages else 0.0,
        )
    if args.out_json is not None:
        save_json(args.out_json, report)

    print(
        f"[Arena vs {args.opponent}] valid={valid_games}/{total_games} (err={error_games}) | "
        f"WR={100 * winrate:.1f}% ({model_wins}W-{model_losses}L-{draw_games}D-{cap_games}Cap) | "
        f"Wilson95_LB={100 * wilson_lb:.1f}% | Seat0={100 * report['seat0_winrate']:.1f}% "
        f"Seat1={100 * report['seat1_winrate']:.1f}% | First={100 * report['actual_first_winrate']:.1f}% "
        f"Second={100 * report['actual_second_winrate']:.1f}% | weak(<40%)={len(weak_decks)} | "
        f"{report['games_per_second']:.2f} games/s ({elapsed:.2f}s)"
    )
    if search_enabled:
        print(
            f"[MCTS] decisions={report['searched_decisions']} | mean={report['mean_search_ms']:.2f}ms | "
            f"p95={report['p95_search_ms']:.2f}ms | mean_sims={report['mean_search_simulations']:.2f} | "
            f"top1_cov={report['mean_top1_world_coverage']:.2f}"
        )


if __name__ == "__main__":
    main()
