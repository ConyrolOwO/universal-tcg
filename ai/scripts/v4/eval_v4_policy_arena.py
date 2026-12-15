"""高速多槽并发 V4 纯策略镜像赛评测脚本（400 局对 tactical / legacy_tactical）

利用 Rust Rayon `active_actors` + `tactical_actions_for_slots` + `observe_and_legal_batch` +
`step_resilient` 跳过全部强制单步并对多动作帧一次批量 GPU 前向，罕见超宽节点自动回退 `beam_search`，
输出与 V3 `arena_400_*.json` 同口径的胜率、Wilson 95% 下界、前后手、逐构筑与短板牌组统计。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.v4.checkpoint import load_v4_inference_safetensors, load_v4_inference_safetensors_compat
from tcg_ai.v4.decoder import beam_search
from tcg_ai.v4.rules import Feat4Rules, add_rule_arguments
from tcg_ai.v4.training.runtime import ROOT, bridge, inference_config


def _wilson_lb_95(wins: int, total: int) -> float:
    if total <= 0:
        return 0.0
    z = 1.959963984540054
    p = wins / total
    denom = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return max(0.0, (center - margin) / denom)


def _build_config(tier: str) -> V4ModelConfig:
    if tier == "tiny":
        return V4ModelConfig.tiny()
    if tier == "base":
        return V4ModelConfig.base()
    if tier == "large":
        return V4ModelConfig.large()
    raise ValueError(f"unknown tier: {tier!r}")


def _make_schedule(num_decks: int, num_pairs: int, seed: int) -> list[tuple[int, int, int, int]]:
    """构造均衡的镜像对局清单 `(deck_a, deck_b, game_seed, model_seat)`"""
    rng = np.random.default_rng(seed)
    games: list[tuple[int, int, int, int]] = []
    for pair_idx in range(num_pairs):
        d0 = pair_idx % num_decks
        d1 = int(rng.integers(0, num_decks))
        g_seed = int(seed + pair_idx * 97 + 1)
        games.append((d0, d1, g_seed, 0))
        games.append((d1, d0, g_seed, 1))
    return games


def _pick_step_greedy(
    path_syms: np.ndarray,
    path_offs: np.ndarray,
    log_p_t: np.ndarray,
    start: int,
    end: int,
) -> int:
    """沿决策树逐符号贪心选取条件概率最高分支，消除多步动作在叶子概率上的长度分流偏置"""
    alive = list(range(start, end))
    step = 0
    while len(alive) > 1:
        best_score = -float("inf")
        best_sym: tuple[int, int, int, int] | None = None
        for p_idx in alive:
            s0 = int(path_offs[p_idx])
            s1 = int(path_offs[p_idx + 1])
            if s0 + step >= s1:
                continue
            score = float(log_p_t[p_idx, step])
            sym = (
                int(path_syms[s0 + step, 0]),
                int(path_syms[s0 + step, 1]),
                int(path_syms[s0 + step, 2]),
                int(path_syms[s0 + step, 3]),
            )
            if score > best_score:
                best_score = score
                best_sym = sym
        if best_sym is None:
            break
        alive = [
            p_idx
            for p_idx in alive
            if int(path_offs[p_idx]) + step < int(path_offs[p_idx + 1])
            and (
                int(path_syms[int(path_offs[p_idx]) + step, 0]),
                int(path_syms[int(path_offs[p_idx]) + step, 1]),
                int(path_syms[int(path_offs[p_idx]) + step, 2]),
                int(path_syms[int(path_offs[p_idx]) + step, 3]),
            )
            == best_sym
        ]
        step += 1
    return alive[0] - start


@torch.inference_mode()
def run_arena(
    pool,
    model: V4Model,
    *,
    opponent: str,
    num_pairs: int,
    num_envs: int,
    greedy: bool,
    decode_mode: str = "step_greedy",
    temperature: float,
    limit: int,
    beam_width: int,
    max_steps: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
) -> dict:
    """运行多槽并发镜像赛并返回完整对局与逐构筑指标"""
    legacy = opponent == "legacy_tactical"
    deck_ids = list(pool.deck_ids)
    schedule = _make_schedule(len(deck_ids), num_pairs, seed)
    total_games = len(schedule)
    next_idx = 0

    active_meta: dict[int, tuple[int, int, int]] = {}  # slot -> (model_deck, model_seat, steps)
    init_games = []
    for slot in range(min(num_envs, total_games)):
        d0, d1, g_seed, m_seat = schedule[next_idx]
        next_idx += 1
        init_games.append((slot, d0, d1, g_seed))
        active_meta[slot] = (d0 if m_seat == 0 else d1, m_seat, 0)
    pool.reset_slots(init_games)

    wins = losses = draws = cap_games = error_games = 0
    seat_wins = [0, 0]
    seat_games = [0, 0]
    deck_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [wins, games]
    forced_decisions = 0
    model_decisions = 0
    beam_fallbacks = 0
    start_time = time.perf_counter()

    while active_meta:
        info = pool.active_actors()
        live_slots = info["slot_ids"].tolist()
        live_actors = info["actors"].tolist()
        model_slots: list[int] = []
        opp_slots: list[int] = []
        for slot, actor in zip(live_slots, live_actors, strict=True):
            if slot not in active_meta:
                continue
            if actor == active_meta[slot][1]:
                model_slots.append(slot)
            else:
                opp_slots.append(slot)

        step_actions: list[tuple[int, list[list[int]]]] = []
        errored_slots: set[int] = set()

        if opp_slots:
            try:
                step_actions.extend(
                    pool.tactical_actions_for_slots(opp_slots, temperature=0.0, epsilon=0.0, legacy=legacy)
                )
            except ValueError:
                for slot in opp_slots:
                    try:
                        step_actions.extend(
                            pool.tactical_actions_for_slots([slot], temperature=0.0, epsilon=0.0, legacy=legacy)
                        )
                    except ValueError:
                        errored_slots.add(int(slot))

        if model_slots:
            batch = pool.observe_and_legal_batch(model_slots, limit=limit)
            for err_slot, _msg in batch["errors"]:
                errored_slots.add(int(err_slot))
            for f_slot, f_path in zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True):
                forced_decisions += 1
                step_actions.append((int(f_slot), f_path))

            m_slots = batch["model_slots"].tolist()
            if m_slots:
                model_decisions += len(m_slots)
                world_batch = adapt_batch(batch["observation"], device=device, config=model.config)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    encoded = model.encode(world_batch)
                exhaustive = batch["exhaustive"].tolist()
                frame_offs = batch["frame_offsets"]
                seqs = batch["sequences"]
                masks = batch["masks"]
                log_pi_all: np.ndarray | None = None
                log_p_t_all: np.ndarray | None = None
                if int(frame_offs[-1]) > 0:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        scores = model.decoder.score_sequences(encoded, seqs, frame_offs, masks)
                    log_pi_all = scores.log_pi.float().cpu().numpy()
                    log_p_t_all = scores.log_p_t.float().cpu().numpy()

                path_offs = seqs["offsets"]
                path_syms = seqs["symbols"]
                for i, slot in enumerate(m_slots):
                    if exhaustive[i]:
                        assert log_pi_all is not None and log_p_t_all is not None
                        a, b = int(frame_offs[i]), int(frame_offs[i + 1])
                        lp = log_pi_all[a:b]
                        if greedy or temperature <= 0.0:
                            if decode_mode == "step_greedy":
                                pick = _pick_step_greedy(path_syms, path_offs, log_p_t_all, a, b)
                            else:
                                pick = int(np.argmax(lp))
                        else:
                            scaled = (lp - lp.max()) / temperature
                            probs = np.exp(scaled)
                            probs /= probs.sum()
                            pick = int(np.random.choice(len(lp), p=probs))
                        p_idx = a + pick
                        s0, s1 = int(path_offs[p_idx]), int(path_offs[p_idx + 1])
                        step_actions.append((int(slot), path_syms[s0:s1].tolist()))
                    else:
                        beam_fallbacks += 1
                        width = 1 if ((greedy or temperature <= 0.0) and decode_mode == "step_greedy") else beam_width
                        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            single = encoded.select(torch.tensor([i], device=device))
                            candidates = beam_search(
                                model.decoder,
                                single,
                                lambda paths, slot=int(slot): pool.prefix_masks([(slot, p) for p in paths]),
                                width,
                            )
                        best_path = max(candidates, key=lambda item: item[1])[0]
                        step_actions.append((int(slot), best_path))

        finished_slots: list[int] = list(errored_slots)
        for slot in errored_slots:
            error_games += 1
            active_meta.pop(slot, None)

        if step_actions:
            winners, errors = pool.step_resilient(step_actions)
            for (slot, _), winner, err in zip(step_actions, winners, errors, strict=True):
                if slot not in active_meta:
                    continue
                m_deck, m_seat, steps = active_meta[slot]
                steps += 1
                if err is not None:
                    error_games += 1
                    active_meta.pop(slot, None)
                    finished_slots.append(slot)
                elif winner is not None:
                    won = int(winner == m_seat)
                    if won:
                        wins += 1
                    else:
                        losses += 1
                    seat_wins[m_seat] += won
                    seat_games[m_seat] += 1
                    d_name = deck_ids[m_deck]
                    deck_stats[d_name][0] += won
                    deck_stats[d_name][1] += 1
                    active_meta.pop(slot, None)
                    finished_slots.append(slot)
                elif steps >= max_steps:
                    cap_games += 1
                    active_meta.pop(slot, None)
                    finished_slots.append(slot)
                else:
                    active_meta[slot] = (m_deck, m_seat, steps)

        if finished_slots and next_idx < total_games:
            repl = []
            for slot in sorted(set(finished_slots)):
                if next_idx >= total_games:
                    break
                d0, d1, g_seed, m_seat = schedule[next_idx]
                next_idx += 1
                repl.append((slot, d0, d1, g_seed))
                active_meta[slot] = (d0 if m_seat == 0 else d1, m_seat, 0)
            if repl:
                pool.reset_slots(repl)

    elapsed = time.perf_counter() - start_time
    valid_games = wins + losses + draws
    winrate = wins / valid_games if valid_games else 0.0
    per_deck = {
        name: {"wins": w, "games": g, "winrate": round(w / g, 4) if g else 0.0}
        for name, (w, g) in sorted(deck_stats.items())
    }
    weak_decks = [name for name, row in per_deck.items() if row["games"] > 0 and row["winrate"] < 0.40]
    return {
        "feat_abi_version": "feat4",
        "opponent": opponent,
        "decode_mode": decode_mode if (greedy or temperature <= 0.0) else f"sample_t{temperature}",
        "scheduled_games": total_games,
        "valid_games": valid_games,
        "error_games": error_games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "cap_games": cap_games,
        "draws_or_cap": draws + cap_games,
        "winrate": round(winrate, 4),
        "wilson_lb_95": round(_wilson_lb_95(wins, valid_games), 4),
        "seat0_winrate": round(seat_wins[0] / max(seat_games[0], 1), 4),
        "seat1_winrate": round(seat_wins[1] / max(seat_games[1], 1), 4),
        "weak_deck_count": len(weak_decks),
        "weak_decks": weak_decks,
        "forced_decisions": forced_decisions,
        "model_decisions": model_decisions,
        "beam_fallbacks": beam_fallbacks,
        "elapsed_seconds": round(elapsed, 2),
        "games_per_second": round(valid_games / max(elapsed, 1e-6), 2),
        "per_deck": per_deck,
    }


def parse_args() -> argparse.Namespace:
    """解析高速并发 V4 镜像赛评测参数"""
    cli = argparse.ArgumentParser(description="高速并发 V4 纯策略镜像赛评测（vs tactical / legacy_tactical）")
    add_rule_arguments(cli, search=False)
    cli.add_argument("--weights", type=Path, required=True, help="V4 公开推理权重 .safetensors")
    cli.add_argument("--pack", type=Path, required=True, help="V136 .tcgpak 路径")
    cli.add_argument("--decks", type=Path, default=ROOT / "decks/reference/tournament", help="赛事构筑目录")
    cli.add_argument("--embeddings", type=Path, help="BGE-M3 外置卡文 .safetensors 路径")
    cli.add_argument("--tier", choices=("tiny", "base", "large"), default="base")
    cli.add_argument("--opponent", choices=("tactical", "legacy_tactical", "both"), default="tactical")
    cli.add_argument("--num-pairs", type=int, default=200, help="镜像对数（200 对 = 400 局）")
    cli.add_argument("--num-envs", type=int, default=72, help="并发环境槽位数")
    cli.add_argument("--greedy", action="store_true", help="贪心解码选取动作")
    cli.add_argument(
        "--decode-mode",
        choices=("step_greedy", "leaf_greedy"),
        default="step_greedy",
        help="贪心解码模式：step_greedy 逐符号条件贪心（推荐），leaf_greedy 叶子联合概率贪心",
    )
    cli.add_argument("--temperature", type=float, default=1.0, help="非贪心采样温度")
    cli.add_argument("--limit", type=int, default=4096, help="每帧穷举叶数上限，超出回退 Beam")
    cli.add_argument("--beam-width", type=int, default=32, help="超宽动作回退 Beam 宽度")
    cli.add_argument("--max-steps", type=int, default=2048, help="单局最大决策步数")
    cli.add_argument("--compat-load", action="store_true", help="允许按卡牌 ID 名称映射加载跨卡包权重")
    cli.add_argument("--bf16", action="store_true")
    cli.add_argument("--compile", action="store_true")
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_argument("--seed", type=int, default=20261210)
    cli.add_argument("--out-json", type=Path, required=True, help="评测结果 JSON 输出路径")
    return cli.parse_args()


def main() -> None:
    """加载 V4 推理权重并执行高并发 400 局镜像赛评测"""
    args = parse_args()
    device = torch.device(
        "cuda:0" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    use_bf16 = bool(args.bf16 and device.type == "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    ext = bridge(training=False)
    rules = Feat4Rules.from_args(args)
    cfg = inference_config(args.weights)
    pool_kwargs = rules.pool_kwargs()
    if cfg.use_deck_summary:
        pool_kwargs["use_deck_summary"] = True
    pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), args.num_envs, known_to_viewer=True, **pool_kwargs)
    rules.check_pool(pool)
    card_ids = list(pool.card_ids)
    table = load_aligned_card_features(
        card_ids, args.embeddings, struct_features=pool.card_struct_features(), fallback_emb_dim=1024
    )
    card_ids_sha256 = compute_card_ids_sha256(card_ids)
    embedding_sha256 = (
        table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    )

    model_config = replace(
        _build_config(args.tier), use_deck_summary=cfg.use_deck_summary, own_deck_only=cfg.own_deck_only
    )
    model = V4Model(model_config, table).to(device)
    compat_stats = None
    if args.compat_load:
        model, compat_stats = load_v4_inference_safetensors_compat(args.weights, model, target_card_ids=card_ids)
    else:
        load_v4_inference_safetensors(
            args.weights, model, card_ids_sha256=card_ids_sha256, embedding_sha256=embedding_sha256
        )
    if args.compile:
        model.enable_compile()

    opponents = ["tactical", "legacy_tactical"] if args.opponent == "both" else [args.opponent]
    results = {}
    for opp in opponents:
        row = run_arena(
            pool,
            model,
            opponent=opp,
            num_pairs=args.num_pairs,
            num_envs=args.num_envs,
            greedy=args.greedy,
            decode_mode=args.decode_mode,
            temperature=args.temperature,
            limit=args.limit,
            beam_width=args.beam_width,
            max_steps=args.max_steps,
            seed=args.seed,
            device=device,
            use_bf16=use_bf16,
        )
        row["weights"] = str(args.weights)
        if compat_stats is not None:
            row["compat_load"] = compat_stats
        results[opp] = row
        print(
            f"[V4-Arena vs {opp}] WR={row['winrate'] * 100:.2f}% ({row['wins']}W-{row['losses']}L-{row['draws']}D, "
            f"err={row['error_games']}, cap={row['cap_games']}) LB95={row['wilson_lb_95'] * 100:.2f}% "
            f"S0={row['seat0_winrate'] * 100:.1f}%/S1={row['seat1_winrate'] * 100:.1f}% "
            f"weak={row['weak_deck_count']}/{len(pool.deck_ids)} {row['elapsed_seconds']}s",
            flush=True,
        )

    payload = results[opponents[0]] if len(opponents) == 1 else {"weights": str(args.weights), "results": results}
    payload["action_rules"] = rules.metadata()
    if cfg.use_deck_summary:
        payload.update(use_deck_summary=True, own_deck_only=cfg.own_deck_only)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
