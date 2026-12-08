"""400 局（可配对数）固定镜像离线评测竞技场（严格纯公开 `enable_privileged=False`）

支持三种零泄露纯公开对手模式：
- `--opponent tactical`：待测模型 vs 通用 Rust 确定性启发式教师；
- `--opponent random`：待测模型 vs 均匀随机合法基线；
- `--opponent <path.safetensors>`：待测模型 A vs 对照模型 B 镜像对打。
输出总胜率、Wilson 95% 单侧置信下界、先后手胜率、36 套逐卡组短板榜与 L1 门禁判定。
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
    AI_ROOT,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    DEFAULT_PERSONAS_PATH,
    load_card_table,
    load_public_net_from_weights,
    resolve_device,
    save_json,
)

from tcg_ai.contracts import ChoiceSchemaKind, ModelConfig, PublicObsBatch
from tcg_ai.eval.arena import build_mirror_schedule, wilson_lower_bound
from tcg_ai.inference.service import PublicInferenceService
from tcg_ai.search import SEARCH_BUDGETS, MctsSearchEngine


def _sample_random_action(
    pub_raw: dict[str, np.ndarray], slot_id: int, rng: random.Random, pool: bridge.RiftboundEnvPool
) -> tuple[str, Any]:
    """为单个环境槽位生成均匀随机的合法兜底动作"""
    schema = int(pub_raw["choice_schema_kind"][slot_id])
    cand_cnt = int(pub_raw["choice_candidate_count"][slot_id])
    if cand_cnt <= 0:
        if schema == ChoiceSchemaKind.SET:
            return ("set", [])
        if schema == ChoiceSchemaKind.ORDERED:
            return ("ordered", [])
        if schema == ChoiceSchemaKind.ALLOCATE:
            return ("allocate", [])
        return ("option", 0)
    if schema == ChoiceSchemaKind.OPTION:
        return ("option", rng.randrange(cand_cnt))
    if schema in (ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED):
        tag = "ordered" if schema == ChoiceSchemaKind.ORDERED else "set"
        picked: list[int] = []
        while True:
            mask, can_stop = pool.set_prefix_legality(slot_id, picked)
            if can_stop:
                return tag, picked
            index = next((idx for idx, valid in enumerate(mask) if valid), None)
            if index is None:
                return tag, []
            picked.append(index)
    budget = max(int(pub_raw["choice_budget"][slot_id]), 0)
    min_each = int(pub_raw["choice_alloc_min_each"][slot_id])
    max_each = int(pub_raw["choice_alloc_max_each"][slot_id])
    remaining = budget - min_each * cand_cnt
    amounts: list[tuple[int, int]] = []
    for idx in range(cand_cnt):
        extra = min(max(remaining, 0), max_each - min_each)
        if min_each + extra > 0:
            amounts.append((idx, min_each + extra))
        remaining -= extra
    return "allocate", amounts


def parse_args() -> argparse.Namespace:
    """解析固定镜像评测竞技场命令行参数"""
    parser = argparse.ArgumentParser(description="固定镜像离线评测竞技场（纯公开零泄露）")
    parser.add_argument("--weights", type=Path, required=True, help="待测模型权重（.safetensors 或 .pt）")
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v2_tiny.yaml")
    parser.add_argument(
        "--opponent",
        type=str,
        default="tactical",
        help="对手类型：tactical / random / 另一份权重路径（.safetensors 或 .pt）",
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
    profiles = ("none", *SEARCH_BUDGETS)
    parser.add_argument("--search-budget", choices=profiles, default="none", help="待测模型的原生搜索预算")
    parser.add_argument("--opponent-search-budget", choices=profiles, default="none", help="对照模型的原生搜索预算")
    parser.add_argument("--search-worlds", type=int, help="覆写开启搜索的世界数量")
    parser.add_argument("--search-sims", type=int, help="覆写开启搜索的逐世界模拟次数")
    parser.add_argument("--search-deadline-ms", type=int, help="覆写开启搜索的原生阶段截止时长")
    parser.add_argument("--search-risk-lambda", type=float, help="覆写开启搜索的风险惩罚系数")
    parser.add_argument(
        "--search-vote-mode",
        choices=("improved", "visits"),
        default=None,
        help="覆写开启搜索的跨世界投票模式（improved=先验正则化改进策略，visits=总访问量）",
    )
    parser.add_argument("--search-c-scale", type=float, default=None, help="覆写开启搜索的 sigma(q) 尺度系数")
    parser.add_argument("--search-c-puct", type=float, default=None, help="覆写开启搜索的 PUCT 探索常数")
    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 编译公开模型前向")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--out-json", type=Path, default=None, help="可选评测报告 JSON 输出路径")
    args = parser.parse_args()
    if args.opponent_search_budget != "none" and args.opponent in ("tactical", "random"):
        parser.error("--opponent-search-budget 需要为 --opponent 指定模型权重")
    return args


def main() -> None:
    """运行严格纯公开（`enable_privileged=False`）固定镜像赛并输出汇总报告"""
    args = parse_args()
    device = resolve_device(args.device)
    rng = random.Random(args.seed)
    search_rng = random.Random(args.seed)

    # 强制关闭特权观测，在运行时物理保证评测零泄露
    pool = bridge.RiftboundEnvPool(
        str(args.pack_path),
        str(args.decks_dir),
        args.num_envs,
        enable_privileged=False,
        fold_forced_single=True,
        record_trace=False,
    )
    if args.personas.exists():
        pool.load_personas_yaml(args.personas.read_text(encoding="utf-8"))
    persona_names = pool.persona_names()
    tactical_persona_idx = persona_names.index(args.tactical_persona) if args.tactical_persona in persona_names else 0
    deck_ids = pool.deck_ids()
    num_decks = len(deck_ids)
    card_table = load_card_table(pool.card_ids(), args.emb_path)

    cfg_a = ModelConfig.from_yaml(args.model_config)
    net_a = load_public_net_from_weights(cfg_a, card_table, args.weights, device)
    if args.compile:
        net_a.enable_compile()
    svc_a = PublicInferenceService(net_a, device=device)
    search_a = MctsSearchEngine(svc_a) if args.search_budget != "none" else None

    svc_b: PublicInferenceService | None = None
    search_b: MctsSearchEngine | None = None
    opp_mode = args.opponent
    if opp_mode not in ("tactical", "random"):
        opp_path = Path(opp_mode)
        cfg_b = ModelConfig.from_yaml(args.opponent_config or args.model_config)
        net_b = load_public_net_from_weights(cfg_b, card_table, opp_path, device)
        if args.compile:
            net_b.enable_compile()
        svc_b = PublicInferenceService(net_b, device=device)
        if args.opponent_search_budget != "none":
            search_b = MctsSearchEngine(svc_b)
        opp_mode = "model"
    search_enabled = search_a is not None or search_b is not None
    search_times_ms: list[float] = []
    search_simulations: list[int] = []

    # 生成对称镜像赛程（每对交换 candidate_seat = 0 / 1）
    schedule = build_mirror_schedule(num_decks=num_decks, num_pairs=args.num_pairs, schedule_seed=args.seed)
    total_games = len(schedule)
    # (deck_a, deck_b, seed, model_seat)
    queue: list[tuple[int, int, int, int]] = [(m.deck_a, m.deck_b, m.seed, m.candidate_seat) for m in schedule]

    deck_wins = [0] * num_decks
    deck_total = [0] * num_decks
    seat_wins = [0, 0]
    seat_total = [0, 0]
    model_wins = 0
    model_losses = 0
    draws_or_cap = 0
    error_games = 0

    t0 = time.perf_counter()
    cursor = 0
    active_slots: dict[int, tuple[int, int, int]] = {}  # slot_id -> (deck_a, deck_b, model_seat)

    def spawn_batch(slot_ids: list[int]) -> None:
        nonlocal cursor
        updates = []
        for sid in slot_ids:
            if cursor >= total_games:
                break
            da, db, seed, m_seat = queue[cursor]
            cursor += 1
            active_slots[sid] = (da, db, m_seat)
            # 使用指定确定性教师人格（默认 balanced_lookahead 1-ply 前瞻）作为可复现基线
            updates.append((sid, da, db, seed, tactical_persona_idx, tactical_persona_idx))
        if updates:
            pool.reset_slots(updates)

    spawn_batch(list(range(min(args.num_envs, total_games))))

    def model_actions(
        service: PublicInferenceService,
        engine: MctsSearchEngine | None,
        profile: str,
        slots: list[int],
        observations: dict[str, np.ndarray],
    ) -> dict[int, tuple[str, Any]]:
        if not slots:
            return {}
        if engine is not None:
            started = time.perf_counter()
            actions, results = engine.select_batch_actions_mcts(
                pool,
                slots,
                profile,
                seed=search_rng.getrandbits(64),
                num_worlds=args.search_worlds,
                sims_per_world=args.search_sims,
                deadline_ms=args.search_deadline_ms,
                risk_lambda=args.search_risk_lambda,
                vote_mode=args.search_vote_mode,
                c_scale=args.search_c_scale,
                c_puct=args.search_c_puct,
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            search_times_ms.extend([latency_ms] * len(results))
            search_simulations.extend(result["simulations_completed"] for result in results)
        else:
            raw = {name: array[slots] for name, array in observations.items()}
            actions, _, _ = service.select_batch_actions(
                PublicObsBatch.from_bridge_dict(raw, device=device),
                greedy=args.greedy,
                temperature=args.temperature,
                pool=pool,
                slot_ids=slots,
            )
        return dict(zip(slots, actions, strict=True))

    while active_slots:
        pub_raw = pool.observe_public()
        acting_seat = pub_raw["acting_seat"]
        own_slots = [sid for sid, (_, _, seat) in active_slots.items() if int(acting_seat[sid]) == seat]
        opp_slots = [sid for sid, (_, _, seat) in active_slots.items() if int(acting_seat[sid]) != seat]
        if search_enabled:
            acts_a = model_actions(svc_a, search_a, args.search_budget, own_slots, pub_raw)
        else:
            pub_batch = PublicObsBatch.from_bridge_dict(pub_raw, device=device)
            acts_a, _, _ = svc_a.select_batch_actions(
                pub_batch, greedy=args.greedy, temperature=args.temperature, pool=pool
            )
        if opp_mode == "tactical":
            acts_opp = pool.select_tactical_actions(0.0, 0.0)
        elif svc_b is not None:
            if search_enabled:
                acts_opp = model_actions(svc_b, search_b, args.opponent_search_budget, opp_slots, pub_raw)
            else:
                acts_opp, _, _ = svc_b.select_batch_actions(
                    pub_batch, greedy=args.greedy, temperature=args.temperature, pool=pool
                )
        else:
            slots = opp_slots if search_enabled else range(args.num_envs)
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
        errors = step_out["errors"]

        finished_sids: list[int] = []
        for sid in list(active_slots.keys()):
            if not bool(done_arr[sid]):
                continue
            da, db, m_seat = active_slots.pop(sid)
            finished_sids.append(sid)
            m_deck = da if m_seat == 0 else db

            if errors[sid] is not None:
                error_games += 1
                continue

            m_rew = float(r0[sid] if m_seat == 0 else r1[sid])
            seat_total[m_seat] += 1
            deck_total[m_deck] += 1
            if m_rew > 0.5:
                model_wins += 1
                seat_wins[m_seat] += 1
                deck_wins[m_deck] += 1
            elif m_rew < -0.5:
                model_losses += 1
            else:
                draws_or_cap += 1

        if finished_sids:
            spawn_batch(finished_sids)

    elapsed = time.perf_counter() - t0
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

    report = {
        "weights": str(args.weights),
        "opponent": args.opponent,
        "scheduled_games": total_games,
        "valid_games": valid_games,
        "error_games": error_games,
        "wins": model_wins,
        "losses": model_losses,
        "draws_or_cap": draws_or_cap,
        "winrate": round(winrate, 4),
        "wilson_lb_95": round(wilson_lb, 4),
        "seat0_winrate": round(seat_wins[0] / max(seat_total[0], 1), 4),
        "seat1_winrate": round(seat_wins[1] / max(seat_total[1], 1), 4),
        "weak_deck_count": len(weak_decks),
        "weak_decks": weak_decks,
        "elapsed_seconds": round(elapsed, 2),
        "games_per_second": round(valid_games / max(elapsed, 1e-6), 2),
        "per_deck": per_deck,
    }
    if search_enabled:
        report.update(
            search_budget=args.search_budget,
            opponent_search_budget=args.opponent_search_budget,
            searched_decisions=len(search_times_ms),
            mean_search_ms=round(float(np.mean(search_times_ms)), 2) if search_times_ms else 0.0,
            p95_search_ms=round(float(np.percentile(search_times_ms, 95)), 2) if search_times_ms else 0.0,
            mean_search_simulations=round(float(np.mean(search_simulations)), 2) if search_simulations else 0.0,
        )
    if args.out_json is not None:
        save_json(args.out_json, report)

    print(
        f"[Arena vs {args.opponent}] valid={valid_games}/{total_games} (err={error_games}) | "
        f"WR={100 * winrate:.1f}% ({model_wins}W-{model_losses}L-{draws_or_cap}D) | "
        f"Wilson95_LB={100 * wilson_lb:.1f}% | Seat0={100 * report['seat0_winrate']:.1f}% "
        f"Seat1={100 * report['seat1_winrate']:.1f}% | weak(<40%)={len(weak_decks)} | "
        f"{report['games_per_second']:.2f} games/s ({elapsed:.2f}s)"
    )
    if search_enabled:
        print(
            f"[MCTS] decisions={report['searched_decisions']} | mean={report['mean_search_ms']:.2f}ms | "
            f"p95={report['p95_search_ms']:.2f}ms | mean_sims={report['mean_search_simulations']:.2f}"
        )


if __name__ == "__main__":
    main()
