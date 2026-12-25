"""高速多槽并发 V4 纯策略镜像赛与异构换席评测脚本

支持三类统一评测协议（全流程经 `build_v4_model_from_safetensors` 异构加载并启用 D1 纯评分剪枝）：
1. 规则基线镜像赛（默认）：`--weights <model>` 对阵 `tactical` / `legacy_tactical`；
2. 异构模型全牌表同发牌换席赛（V6 E2+E4）：传入 `--opponent-weights <50k.safetensors>`，在相同发牌下交换双席，
   按发牌簇整簇 Bootstrap 输出总体胜率、95% 区间，并支持 `--exclude-decks` 直接拆算非专精 35 套胜率与区间；
3. V6 单构筑专精主面板四局簇评测（V6 E3）：传入 `--specialist-panel-deck <deck>` 与 `--opponent-weights <50k>`
   （可选 `--baseline-weights <50k>`），同发牌下候选小模型与母本各执目标构筑先/后手对阵第三方控制器执其余 35 套，
   输出候选胜率、母本胜率、同席净差 `net_pp`、败转胜/胜转败与分层整簇 Bootstrap 95% 区间。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tcg_ai.common.assets import asset_path
from tcg_ai.common.checkpoint.weights import (
    build_v4_model_from_safetensors,
    load_v4_inference_safetensors_compat,
    read_v4_config_from_safetensors,
    validate_action_rules_match,
)
from tcg_ai.common.feat4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.card_table import CardFeatureTable, load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules, add_rule_arguments
from tcg_ai.common.inference.policy import transition_inputs
from tcg_ai.common.models.decoder import beam_search
from tcg_ai.common.training.runtime import ROOT, bridge, inference_config


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def resolve_synergy_sidecar(pack_path: Path, explicit: Path | None = None) -> Path:
    """解析与目标卡包配套的 `TCGSYN01` 协同侧车路径

    Args:
        pack_path: 当前评测或训练使用的 `.tcgpak` 路径。
        explicit: 命令行显式指定的侧车文件路径。

    Returns:
        存在的 `.synergy.bin` 侧车路径。

    Raises:
        FileNotFoundError: 显式指定的侧车文件不存在。
        ValueError: 未提供显式路径且默认约定侧车文件不存在。
    """
    key = "synergy_ood" if "batch10-953" in pack_path.name else "synergy"
    return asset_path(key, explicit)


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
    if tier == "s2":
        return V4ModelConfig.s2()
    if tier == "base":
        return V4ModelConfig.base()
    if tier == "large":
        return V4ModelConfig.large()
    raise ValueError(f"unknown tier: {tier!r}")


def resolve_deck_index(raw_key: str, deck_ids: Sequence[str]) -> int:
    """将构筑索引或精确构筑 ID 解析为 0 基下标（严禁按传奇模糊匹配）"""
    key = raw_key.strip()
    if not key:
        raise ValueError("empty deck key")
    if key.isdecimal():
        idx = int(key)
        if not 0 <= idx < len(deck_ids):
            raise ValueError(f"deck index {idx} out of range [0, {len(deck_ids)})")
        return idx
    try:
        return list(deck_ids).index(key)
    except ValueError as exc:
        raise ValueError(f"unknown deck identifier {key!r}") from exc


def _parse_deck_set(specs: Sequence[str] | None, deck_ids: Sequence[str]) -> set[int]:
    out: set[int] = set()
    if not specs:
        return out
    for raw in specs:
        for part in raw.split(","):
            token = part.strip()
            if token:
                out.add(resolve_deck_index(token, deck_ids))
    return out


def _bootstrap_cluster_ci95(values: Sequence[float], *, reps: int = 20000, seed: int = 181213) -> list[float] | None:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 2 or reps == 0:
        return None
    rng = np.random.default_rng(seed)
    means = np.empty(reps, dtype=np.float64)
    block = max(1, min(512, 1_000_000 // len(arr)))
    for lo in range(0, reps, block):
        hi = min(lo + block, reps)
        idx = rng.integers(0, len(arr), size=(hi - lo, len(arr)))
        means[lo:hi] = arr[idx].mean(axis=1)
    return [round(float(x), 6) for x in np.quantile(means, [0.025, 0.975]).tolist()]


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


def _make_balanced_swap_schedule(num_decks: int, num_pairs: int, seed: int) -> list[dict[str, int]]:
    """构造同发牌双席交换对局清单（每整轮洗牌配对覆盖全部构筑，每发牌簇固定 `(d0, d1, seed)` 交换控制器席位）"""
    rng = random.Random(seed)
    pair_specs: list[tuple[int, int]] = []
    if num_decks >= 2 and num_decks % 2 == 0:
        while len(pair_specs) < num_pairs:
            order = list(range(num_decks))
            rng.shuffle(order)
            for j in range(0, num_decks, 2):
                pair_specs.append((order[j], order[j + 1]))
                if len(pair_specs) >= num_pairs:
                    break
    else:
        for pair_idx in range(num_pairs):
            pair_specs.append((pair_idx % num_decks, rng.randrange(num_decks)))

    games: list[dict[str, int]] = []
    for pair_idx, (d0, d1) in enumerate(pair_specs):
        deal_seed = seed + pair_idx * 127 + 1
        for cand_seat in (0, 1):
            games.append(
                {
                    "game": len(games),
                    "pair": pair_idx,
                    "seed": deal_seed,
                    "d0": d0,
                    "d1": d1,
                    "cand_seat": cand_seat,
                }
            )
    return games


def _decode_report(requested: str, **configs: V4ModelConfig) -> dict:
    modes = {
        role: "leaf_greedy" if cfg.transition_dim and requested == "step_greedy" else requested
        for role, cfg in configs.items()
    }
    if len(set(modes.values())) == 1:
        return {"decode_mode": next(iter(modes.values()))}
    return {"decode_mode": "mixed", "decode_modes": modes}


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


def _choose_model_actions(
    pool: Any,
    model: V4Model,
    slots: Sequence[int],
    *,
    greedy: bool,
    decode_mode: str,
    temperature: float,
    limit: int,
    beam_width: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[list[tuple[int, list[list[int]]]], set[int], int, int, int]:
    """对同一控制器负责的槽位执行一次批量观察与 D1 纯评分动作选择"""
    step_actions: list[tuple[int, list[list[int]]]] = []
    errored: set[int] = set()
    forced_cnt = 0
    model_cnt = 0
    beam_cnt = 0
    if not slots:
        return step_actions, errored, forced_cnt, model_cnt, beam_cnt

    obs_kwargs: dict[str, Any] = {}
    if not model.config.transition_dim:
        obs_kwargs["compute_transition"] = False
    if not model.config.num_syn_bits and bool(getattr(pool, "enable_synergy", False)):
        obs_kwargs["compute_synergy"] = False
    batch = pool.observe_and_legal_batch(list(slots), limit=limit, **obs_kwargs)
    for err_slot, _msg in batch["errors"]:
        errored.add(int(err_slot))
    for f_slot, f_path in zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True):
        forced_cnt += 1
        step_actions.append((int(f_slot), f_path))

    m_slots = batch["model_slots"].tolist()
    if not m_slots:
        return step_actions, errored, forced_cnt, model_cnt, beam_cnt

    model_cnt += len(m_slots)
    world_batch = adapt_batch(batch["observation"], device=device, config=model.config)
    exhaustive = batch["exhaustive"].tolist()
    frame_offs = batch["frame_offsets"]
    transition = transition_inputs(model, batch)
    seqs = batch["sequences"]
    masks = batch["masks"]
    log_pi_all: np.ndarray | None = None
    log_p_t_all: np.ndarray | None = None
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        encoded = model.encode(world_batch)
        if int(frame_offs[-1]) > 0:
            if transition:
                lp_gpu = model.decoder.score_log_probs(encoded, seqs, frame_offs, masks, **transition)
            else:
                lp_gpu, lpt_gpu = model.decoder.score_log_probs(encoded, seqs, frame_offs, masks, return_step_logp=True)
                log_p_t_all = lpt_gpu.float().cpu().numpy()
            log_pi_all = lp_gpu.float().cpu().numpy()

    path_offs = seqs["offsets"]
    path_syms = seqs["symbols"]
    for i, slot in enumerate(m_slots):
        if exhaustive[i]:
            assert log_pi_all is not None
            a, b = int(frame_offs[i]), int(frame_offs[i + 1])
            lp = log_pi_all[a:b]
            if greedy or temperature <= 0.0:
                if decode_mode == "step_greedy" and not transition:
                    assert log_p_t_all is not None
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
            beam_cnt += 1
            width = 1 if ((greedy or temperature <= 0.0) and decode_mode == "step_greedy") else beam_width
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                single = encoded.select(torch.tensor([i], device=device))
                candidates = beam_search(
                    model.decoder,
                    single,
                    lambda paths, s=int(slot): pool.prefix_masks([(s, p) for p in paths]),
                    width,
                )
            best_path = max(candidates, key=lambda item: item[1])[0]
            step_actions.append((int(slot), best_path))

    return step_actions, errored, forced_cnt, model_cnt, beam_cnt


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
    """运行多槽并发规则对手镜像赛并返回完整对局与逐构筑指标"""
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
            acts, errs, f_cnt, m_cnt, b_cnt = _choose_model_actions(
                pool,
                model,
                model_slots,
                greedy=greedy,
                decode_mode=decode_mode,
                temperature=temperature,
                limit=limit,
                beam_width=beam_width,
                device=device,
                use_bf16=use_bf16,
            )
            step_actions.extend(acts)
            errored_slots.update(errs)
            forced_decisions += f_cnt
            model_decisions += m_cnt
            beam_fallbacks += b_cnt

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
        "feature_sets": {"candidate": model.config.feature_set},
        "opponent": opponent,
        **_decode_report(
            decode_mode if greedy or temperature <= 0 else f"sample_t{temperature}", candidate=model.config
        ),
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


@torch.inference_mode()
def run_heterogeneous_swap_arena(
    pool: Any,
    candidate_model: V4Model,
    opponent_model: V4Model,
    *,
    num_pairs: int,
    num_envs: int,
    greedy: bool,
    decode_mode: str = "step_greedy",
    temperature: float = 1.0,
    limit: int = 4096,
    beam_width: int = 32,
    max_steps: int = 2048,
    seed: int = 20261216,
    excluded_decks: set[int] | None = None,
    bootstrap_reps: int = 20000,
    bootstrap_seed: int = 181213,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, Any]:
    """执行异构模型同发牌换席评测（支持 `tiny` vs `base`、发牌簇 Bootstrap 95% 区间与非专精 35 套拆算）"""
    candidate_model.eval()
    opponent_model.eval()
    deck_ids = list(pool.deck_ids)
    excluded = excluded_decks or set()
    games = _make_balanced_swap_schedule(len(deck_ids), num_pairs, seed)
    total_games = len(games)

    active: dict[int, dict[str, Any]] = {}
    cursor = 0
    max_slots = min(num_envs, max(1, total_games))
    error_games = cap_games = 0
    forced_decisions = model_decisions = beam_fallbacks = 0
    start_time = time.perf_counter()

    while active or cursor < total_games:
        resets = []
        for slot in range(max_slots):
            if slot in active or cursor >= total_games:
                continue
            g = dict(games[cursor], steps=0, winner=None)
            cursor += 1
            active[slot] = g
            resets.append((slot, g["d0"], g["d1"], g["seed"]))
        if not active:
            break
        if resets:
            pool.reset_slots(resets)

        info = pool.active_actors()
        cand_slots: list[int] = []
        opp_slots: list[int] = []
        for slot, actor in zip(info["slot_ids"].tolist(), info["actors"].tolist(), strict=True):
            if slot not in active:
                continue
            if int(actor) == active[slot]["cand_seat"]:
                cand_slots.append(int(slot))
            else:
                opp_slots.append(int(slot))

        step_actions: list[tuple[int, list[list[int]]]] = []
        errored_slots: set[int] = set()
        for runner, group_slots in ((candidate_model, cand_slots), (opponent_model, opp_slots)):
            if not group_slots:
                continue
            acts, errs, f_cnt, m_cnt, b_cnt = _choose_model_actions(
                pool,
                runner,
                group_slots,
                greedy=greedy,
                decode_mode=decode_mode,
                temperature=temperature,
                limit=limit,
                beam_width=beam_width,
                device=device,
                use_bf16=use_bf16,
            )
            step_actions.extend(acts)
            errored_slots.update(errs)
            forced_decisions += f_cnt
            model_decisions += m_cnt
            beam_fallbacks += b_cnt

        for slot in errored_slots:
            error_games += 1
            g = active.pop(slot, None)
            if g is not None:
                games[g["game"]]["error"] = True

        if step_actions:
            winners, errors = pool.step_resilient(step_actions)
            for (slot, _), winner, err in zip(step_actions, winners, errors, strict=True):
                if slot not in active:
                    continue
                g = active[slot]
                g["steps"] += 1
                if err is not None:
                    error_games += 1
                    games[g["game"]]["error"] = True
                    active.pop(slot, None)
                elif winner is not None:
                    won = int(int(winner) == g["cand_seat"])
                    games[g["game"]]["winner"] = int(winner)
                    games[g["game"]]["won"] = won
                    games[g["game"]]["steps"] = g["steps"]
                    active.pop(slot, None)
                elif g["steps"] >= max_steps:
                    cap_games += 1
                    games[g["game"]]["cap"] = True
                    active.pop(slot, None)

    elapsed = time.perf_counter() - start_time
    wins = losses = 0
    seat_wins = [0, 0]
    seat_games = [0, 0]
    deck_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    non_excl_wins = non_excl_games = 0
    cluster_rates: list[float] = []
    non_excl_cluster_rates: list[float] = []
    pair_0_1_2 = [0, 0, 0]

    for pair_idx in range(num_pairs):
        g0, g1 = games[2 * pair_idx], games[2 * pair_idx + 1]
        for g in (g0, g1):
            if "won" not in g:
                continue
            w = int(g["won"])
            wins += w
            losses += 1 - w
            cs = int(g["cand_seat"])
            seat_wins[cs] += w
            seat_games[cs] += 1
            c_deck = g["d0"] if cs == 0 else g["d1"]
            deck_stats[deck_ids[c_deck]][0] += w
            deck_stats[deck_ids[c_deck]][1] += 1
            if c_deck not in excluded:
                non_excl_wins += w
                non_excl_games += 1
        if "won" in g0 and "won" in g1:
            pair_sum = int(g0["won"]) + int(g1["won"])
            pair_0_1_2[pair_sum] += 1
            cluster_rates.append(pair_sum / 2.0)
            if g0["d0"] not in excluded and g0["d1"] not in excluded:
                non_excl_cluster_rates.append(pair_sum / 2.0)

    valid_games = wins + losses
    winrate = wins / valid_games if valid_games else 0.0
    per_deck = {
        name: {"wins": w, "games": g, "winrate": round(w / g, 4) if g else 0.0}
        for name, (w, g) in sorted(deck_stats.items())
    }
    out: dict[str, Any] = {
        "feat_abi_version": "feat4",
        "feature_sets": {
            "candidate": candidate_model.config.feature_set,
            "opponent": opponent_model.config.feature_set,
        },
        "mode": "heterogeneous_swap_seat",
        **_decode_report(
            decode_mode if greedy or temperature <= 0 else f"sample_t{temperature}",
            candidate=candidate_model.config,
            opponent=opponent_model.config,
        ),
        "scheduled_games": total_games,
        "deal_clusters": len(cluster_rates),
        "valid_games": valid_games,
        "error_games": error_games,
        "cap_games": cap_games,
        "wins": wins,
        "losses": losses,
        "draws": 0,
        "winrate": round(winrate, 4),
        "cluster_ci95": _bootstrap_cluster_ci95(cluster_rates, reps=bootstrap_reps, seed=bootstrap_seed),
        "pair_0_1_2": pair_0_1_2,
        "wilson_lb_95": round(_wilson_lb_95(wins, valid_games), 4),
        "seat0_winrate": round(seat_wins[0] / max(seat_games[0], 1), 4),
        "seat1_winrate": round(seat_wins[1] / max(seat_games[1], 1), 4),
        "forced_decisions": forced_decisions,
        "model_decisions": model_decisions,
        "beam_fallbacks": beam_fallbacks,
        "elapsed_seconds": round(elapsed, 2),
        "games_per_second": round(valid_games / max(elapsed, 1e-6), 2),
        "per_deck": per_deck,
    }
    if excluded:
        out["excluded_decks"] = [deck_ids[i] for i in sorted(excluded)]
        out["non_specialist_seat_games"] = non_excl_games
        out["non_specialist_seat_wins"] = non_excl_wins
        out["non_specialist_seat_winrate"] = (
            round(non_excl_wins / max(non_excl_games, 1), 4) if non_excl_games else None
        )
        out["pure_non_specialist_clusters"] = len(non_excl_cluster_rates)
        out["pure_non_specialist_winrate"] = (
            round(float(np.mean(non_excl_cluster_rates)), 4) if non_excl_cluster_rates else None
        )
        out["pure_non_specialist_ci95"] = _bootstrap_cluster_ci95(
            non_excl_cluster_rates, reps=bootstrap_reps, seed=bootstrap_seed + 17
        )
    return out


def _opening_digest(pool: Any, slot: int) -> str:
    obs = pool.observe_for_slots([slot]) if hasattr(pool, "observe_for_slots") else pool.observe()
    h = hashlib.sha256()
    for k, v in sorted(obs.items()):
        if k != "slot_ids" and isinstance(v, np.ndarray):
            h.update(f"{k}/{v.dtype}/{v.shape}".encode())
            h.update(v.tobytes())
    return h.hexdigest()


@torch.inference_mode()
def _play_panel_games(
    pool: Any,
    *,
    controllers: dict[str, V4Model],
    target_deck: int | Sequence[int],
    panel_pairs: int,
    mirror_pairs: int = 0,
    num_envs: int,
    decode_mode: str,
    limit: int,
    beam_width: int,
    max_steps: int = 4096,
    seed: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[list[dict[str, Any]], int, int, float]:
    """按 E3 赛程执行指定臂，支持单套或多套综合克星，并允许探针缓存同发牌母本臂"""
    for model in controllers.values():
        model.eval()
    arms = [name for name in ("candidate", "baseline") if name in controllers]
    target_decks = (int(target_deck),) if isinstance(target_deck, int) else tuple(int(i) for i in target_deck)
    if not target_decks:
        raise ValueError("specialist panel requires at least 1 target deck")
    target_set = set(target_decks)
    other_decks = [i for i in range(len(pool.deck_ids)) if i not in target_set]
    if not other_decks:
        other_decks = [i for i in range(len(pool.deck_ids)) if i != target_decks[0]]
    if not other_decks:
        raise ValueError("specialist panel requires at least 2 decks")

    games: list[dict[str, Any]] = []
    if mirror_pairs > 0:
        for pair in range(mirror_pairs):
            focal_deck = target_decks[pair % len(target_decks)]
            deal_seed = seed + 127 * pair
            for seat in (0, 1):
                games.append(
                    {
                        "game": len(games),
                        "job": "mirror",
                        "pair": pair,
                        "seed": deal_seed,
                        "d0": focal_deck,
                        "d1": focal_deck,
                        "target_deck": focal_deck,
                        "target_seat": seat,
                        "opponent": focal_deck,
                        "arm": "candidate",
                    }
                )

    rng = random.Random(seed + 1_000_000)
    order: list[int] = []
    for pair in range(panel_pairs):
        if pair % len(other_decks) == 0:
            order = list(other_decks)
            rng.shuffle(order)
        focal_deck = target_decks[pair % len(target_decks)]
        opp_deck = order[pair % len(other_decks)]
        deal_seed = seed + 1_000_000 + 127 * pair
        for seat in (0, 1):
            d0, d1 = (focal_deck, opp_deck) if seat == 0 else (opp_deck, focal_deck)
            for arm in arms:
                games.append(
                    {
                        "game": len(games),
                        "job": "panel",
                        "pair": pair,
                        "seed": deal_seed,
                        "d0": d0,
                        "d1": d1,
                        "target_deck": focal_deck,
                        "target_seat": seat,
                        "opponent": opp_deck,
                        "arm": arm,
                    }
                )

    total_games = len(games)
    max_slots = min(num_envs, max(1, total_games))
    active: dict[int, dict[str, Any]] = {}
    cursor = 0
    error_games = cap_games = 0
    start_time = time.perf_counter()

    while active or cursor < total_games:
        resets = []
        for slot in range(max_slots):
            if slot in active or cursor >= total_games:
                continue
            g = dict(games[cursor], steps=0)
            cursor += 1
            active[slot] = g
            resets.append((slot, g["d0"], g["d1"], g["seed"]))
        if not active:
            break
        if resets:
            pool.reset_slots(resets)
            if max_slots == 1 or hasattr(pool, "observe_for_slots"):
                for slot, *_ in resets:
                    games[active[slot]["game"]]["opening_sha256"] = _opening_digest(pool, slot)

        info = pool.active_actors()
        groups: dict[str, list[int]] = defaultdict(list)
        for slot, actor in zip(info["slot_ids"].tolist(), info["actors"].tolist(), strict=True):
            if slot not in active:
                continue
            g = active[slot]
            if int(actor) == g["target_seat"]:
                ctrl = g["arm"]
            else:
                ctrl = "rival"
            groups[ctrl].append(int(slot))

        step_actions: list[tuple[int, list[list[int]]]] = []
        errored_slots: set[int] = set()
        for ctrl_name, group_slots in groups.items():
            acts, errs, *_ = _choose_model_actions(
                pool,
                controllers[ctrl_name],
                group_slots,
                greedy=True,
                decode_mode=decode_mode,
                temperature=0.0,
                limit=limit,
                beam_width=beam_width,
                device=device,
                use_bf16=use_bf16,
            )
            step_actions.extend(acts)
            errored_slots.update(errs)

        for slot in errored_slots:
            error_games += 1
            active.pop(slot, None)

        if step_actions:
            winners, errors = pool.step_resilient(step_actions)
            for (slot, _), winner, err in zip(step_actions, winners, errors, strict=True):
                if slot not in active:
                    continue
                g = active[slot]
                g["steps"] += 1
                if err is not None:
                    error_games += 1
                    active.pop(slot, None)
                elif winner is not None:
                    games[g["game"]]["winner"] = int(winner)
                    games[g["game"]]["won"] = int(int(winner) == g["target_seat"])
                    games[g["game"]]["steps"] = g["steps"]
                    active.pop(slot, None)
                elif g["steps"] >= max_steps:
                    cap_games += 1
                    active.pop(slot, None)

    elapsed = time.perf_counter() - start_time

    return games, error_games, cap_games, elapsed


def _panel_outcomes(
    games: Sequence[dict[str, Any]],
) -> tuple[list[int], list[int], dict[int, list[tuple[int, int]]], dict[str, int]]:
    """只纳入双臂双席均完赛的发牌簇，按同席核对发牌并统计翻转"""
    panel_clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for g in games:
        if "won" in g and g["job"] == "panel":
            panel_clusters[g["pair"]].append(g)

    cand_cluster_wins: list[int] = []
    base_cluster_wins: list[int] = []
    by_opp: dict[int, list[tuple[int, int]]] = defaultdict(list)
    gain = loss = same = 0

    for _pair_idx, rows in sorted(panel_clusters.items()):
        if len(rows) != 4:
            continue
        for seat in (0, 1):
            seat_rows = {r["arm"]: r for r in rows if r["target_seat"] == seat}
            if "opening_sha256" in seat_rows["candidate"] and "opening_sha256" in seat_rows["baseline"]:
                if seat_rows["candidate"]["opening_sha256"] != seat_rows["baseline"]["opening_sha256"]:
                    raise ValueError(f"opening observation mismatch in panel pair {_pair_idx} seat {seat}")
            cw = int(seat_rows["candidate"]["won"])
            bw = int(seat_rows["baseline"]["won"])
            if cw > bw:
                gain += 1
            elif cw < bw:
                loss += 1
            else:
                same += 1
        c_sum = sum(int(r["won"]) for r in rows if r["arm"] == "candidate")
        b_sum = sum(int(r["won"]) for r in rows if r["arm"] == "baseline")
        cand_cluster_wins.append(c_sum)
        base_cluster_wins.append(b_sum)
        by_opp[rows[0]["opponent"]].append((c_sum, b_sum))

    return cand_cluster_wins, base_cluster_wins, by_opp, {"gain": gain, "loss": loss, "same": same}


@torch.inference_mode()
def run_specialist_panel_eval(
    pool: Any,
    *,
    candidate_model: V4Model,
    baseline_model: V4Model,
    rival_model: V4Model,
    target_deck: int | Sequence[int],
    panel_pairs: int,
    mirror_pairs: int = 0,
    num_envs: int = 144,
    decode_mode: str = "step_greedy",
    limit: int = 4096,
    beam_width: int = 32,
    max_steps: int = 4096,
    seed: int = 2026121601,
    bootstrap_reps: int = 20000,
    bootstrap_seed: int = 181213,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, Any]:
    """按 V6 E3 主面板协议执行异构同发牌四局簇评测（支持单套或多套综合克星）"""
    deck_ids = list(pool.deck_ids)
    target_decks = (int(target_deck),) if isinstance(target_deck, int) else tuple(int(i) for i in target_deck)
    target_set = set(target_decks)
    other_decks = [i for i in range(len(deck_ids)) if i not in target_set]
    if not other_decks:
        other_decks = [i for i in range(len(deck_ids)) if i != target_decks[0]]
    games, error_games, cap_games, elapsed = _play_panel_games(
        pool,
        controllers={"candidate": candidate_model, "baseline": baseline_model, "rival": rival_model},
        target_deck=target_decks,
        panel_pairs=panel_pairs,
        mirror_pairs=mirror_pairs,
        num_envs=num_envs,
        decode_mode=decode_mode,
        limit=limit,
        beam_width=beam_width,
        max_steps=max_steps,
        seed=seed,
        device=device,
        use_bf16=use_bf16,
    )
    cand_cluster_wins, base_cluster_wins, by_opp, flips = _panel_outcomes(games)
    n_clusters = len(cand_cluster_wins)
    cand_arr = np.asarray(cand_cluster_wins, dtype=np.float64) / 2.0
    base_arr = np.asarray(base_cluster_wins, dtype=np.float64) / 2.0
    delta_pp_arr = (cand_arr - base_arr) * 100.0

    # 若完整轮覆盖全部 35 套构筑且每套簇数相等，按对手构筑分层整簇重抽；否则整簇均匀重抽。
    equal_strata = (
        len(by_opp) == len(other_decks)
        and len({len(v) for v in by_opp.values()}) == 1
        and next(iter(by_opp.values()), [])
        and len(next(iter(by_opp.values()))) >= 2
    )
    if equal_strata:
        rng_np = np.random.default_rng(bootstrap_seed)
        cand_draws = np.zeros(bootstrap_reps, dtype=np.float64)
        base_draws = np.zeros(bootstrap_reps, dtype=np.float64)
        for opp_idx in sorted(by_opp):
            cell = np.asarray(by_opp[opp_idx], dtype=np.float64) / 2.0
            m = len(cell)
            idx = rng_np.integers(0, m, size=(bootstrap_reps, m))
            sampled = cell[idx].mean(axis=1)
            cand_draws += sampled[:, 0]
            base_draws += sampled[:, 1]
        cand_draws /= len(other_decks)
        base_draws /= len(other_decks)
        delta_draws = (cand_draws - base_draws) * 100.0
        cand_ci = [round(float(x), 6) for x in np.quantile(cand_draws, [0.025, 0.975]).tolist()]
        base_ci = [round(float(x), 6) for x in np.quantile(base_draws, [0.025, 0.975]).tolist()]
        net_ci = [round(float(x), 4) for x in np.quantile(delta_draws, [0.025, 0.975]).tolist()]
    else:
        cand_ci = _bootstrap_cluster_ci95(cand_arr.tolist(), reps=bootstrap_reps, seed=bootstrap_seed)
        base_ci = _bootstrap_cluster_ci95(base_arr.tolist(), reps=bootstrap_reps, seed=bootstrap_seed + 1)
        net_ci = _bootstrap_cluster_ci95(delta_pp_arr.tolist(), reps=bootstrap_reps, seed=bootstrap_seed + 2)

    per_opp = {
        deck_ids[opp_idx]: {
            "clusters": len(pairs_list),
            "games_per_arm": 2 * len(pairs_list),
            "candidate_wins": sum(x[0] for x in pairs_list),
            "baseline_wins": sum(x[1] for x in pairs_list),
            "candidate_rate": round(sum(x[0] for x in pairs_list) / max(2 * len(pairs_list), 1), 4),
            "baseline_rate": round(sum(x[1] for x in pairs_list) / max(2 * len(pairs_list), 1), 4),
            "net_pp": round(
                (sum(x[0] - x[1] for x in pairs_list) * 100.0) / max(2 * len(pairs_list), 1),
                4,
            ),
        }
        for opp_idx, pairs_list in sorted(by_opp.items())
    }

    by_target: dict[int, list[tuple[int, int]]] = defaultdict(list)
    if len(target_decks) > 1:
        panel_clusters_t: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for g in games:
            if "won" in g and g["job"] == "panel":
                panel_clusters_t[g["pair"]].append(g)
        for _p, rows in sorted(panel_clusters_t.items()):
            if len(rows) != 4:
                continue
            t_idx = int(rows[0].get("target_deck", target_decks[0]))
            c_sum = sum(int(r["won"]) for r in rows if r["arm"] == "candidate")
            b_sum = sum(int(r["won"]) for r in rows if r["arm"] == "baseline")
            by_target[t_idx].append((c_sum, b_sum))

    per_target = {
        deck_ids[t_idx]: {
            "clusters": len(pairs_list),
            "candidate_rate": round(sum(x[0] for x in pairs_list) / max(2 * len(pairs_list), 1), 4),
            "baseline_rate": round(sum(x[1] for x in pairs_list) / max(2 * len(pairs_list), 1), 4),
            "net_pp": round((sum(x[0] - x[1] for x in pairs_list) * 100.0) / max(2 * len(pairs_list), 1), 2),
        }
        for t_idx, pairs_list in sorted(by_target.items())
    }

    result: dict[str, Any] = {
        "feat_abi_version": "feat4",
        "feature_sets": {
            "candidate": candidate_model.config.feature_set,
            "baseline": baseline_model.config.feature_set,
            "rival": rival_model.config.feature_set,
        },
        "mode": "specialist_panel",
        "target_deck_index": target_decks[0],
        "target_deck_id": deck_ids[target_decks[0]],
        **(
            {
                "target_deck_indices": list(target_decks),
                "target_deck_ids": [deck_ids[i] for i in target_decks],
            }
            if len(target_decks) > 1
            else {}
        ),
        **_decode_report(
            decode_mode, candidate=candidate_model.config, baseline=baseline_model.config, rival=rival_model.config
        ),
        "scheduled_games": len(games),
        "error_games": error_games,
        "cap_games": cap_games,
        "elapsed_seconds": round(elapsed, 2),
        "panel": {
            "clusters": n_clusters,
            "games_per_arm": 2 * n_clusters,
            "stratified_bootstrap": equal_strata,
            "candidate_wins": int(sum(cand_cluster_wins)),
            "baseline_wins": int(sum(base_cluster_wins)),
            "candidate_winrate": round(float(cand_arr.mean()), 4) if n_clusters else 0.0,
            "candidate_ci95": cand_ci,
            "baseline_winrate": round(float(base_arr.mean()), 4) if n_clusters else 0.0,
            "baseline_ci95": base_ci,
            "net_pp": round(float(delta_pp_arr.mean()), 4) if n_clusters else 0.0,
            "net_ci95_pp": net_ci,
            "flips": flips,
            "by_opponent_deck": per_opp,
            **({"by_target_deck": per_target} if per_target else {}),
        },
    }

    if mirror_pairs > 0:
        mirror_clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for g in games:
            if "won" in g and g["job"] == "mirror":
                mirror_clusters[g["pair"]].append(g)
        m_rates = [
            sum(int(r["won"]) for r in rows) / 2.0 for _p, rows in sorted(mirror_clusters.items()) if len(rows) == 2
        ]
        m_wins = int(round(sum(m_rates) * 2))
        result["mirror"] = {
            "clusters": len(m_rates),
            "games": 2 * len(m_rates),
            "wins": m_wins,
            "winrate": round(float(np.mean(m_rates)), 4) if m_rates else 0.0,
            "ci95": _bootstrap_cluster_ci95(m_rates, reps=bootstrap_reps, seed=bootstrap_seed + 99),
        }
    return result


def _load_controller(
    weights_path: Path,
    table: CardFeatureTable,
    *,
    card_ids: list[str],
    card_ids_sha256: str,
    embedding_sha256: str,
    device: torch.device,
    compat_load: bool = False,
) -> tuple[V4Model, dict[str, int] | None]:
    if compat_load:
        cfg = read_v4_config_from_safetensors(weights_path)
        with torch.random.fork_rng(devices=[]):
            model = V4Model(cfg, table).to(device)
        model, stats = load_v4_inference_safetensors_compat(weights_path, model, target_card_ids=card_ids)
        return model, stats
    model = build_v4_model_from_safetensors(
        weights_path,
        table,
        card_ids_sha256=card_ids_sha256,
        embedding_sha256=embedding_sha256,
        device=device,
    )
    return model, None


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析高速并发 V4 镜像赛与异构换席评测参数"""
    cli = argparse.ArgumentParser(description="高速并发 V4 纯策略镜像赛与异构换席评测")
    add_rule_arguments(cli, search=False)
    cli.add_argument("--weights", type=Path, required=True, help="候选公开推理权重 .safetensors（如 tiny_route）")
    cli.add_argument("--opponent-weights", type=Path, help="异构对战对手权重 .safetensors（如 V5 50k 母本）")
    cli.add_argument(
        "--baseline-weights", type=Path, help="专精主面板同发牌基线权重 .safetensors（缺省同 --opponent-weights）"
    )
    cli.add_argument("--specialist-panel-deck", help="启用 V6 E3 单构筑专精四局簇评测（如 30 或 manila-kennen）")
    cli.add_argument(
        "--panel-pairs", type=int, default=1050, help="E3 专精主面板发牌簇数（1050 簇 = 30 轮 × 35 套 = 4200 局）"
    )
    cli.add_argument("--mirror-pairs", type=int, default=0, help="E3 可选同牌镜像换席发牌簇数（如 1152 簇 = 2304 局）")
    cli.add_argument("--exclude-decks", action="append", help="E2+E4 换席中额外拆算剔除指定构筑后的非专精胜率（如 30）")
    cli.add_argument("--pack", type=Path, required=True, help="V136 .tcgpak 路径")
    cli.add_argument(
        "--decks", type=Path, default=ROOT / "tcg_database/games/riftbound/decks/tournament", help="赛事构筑目录"
    )
    cli.add_argument("--embeddings", type=Path, help="BGE-M3 外置卡文 .safetensors 路径")
    cli.add_argument("--tier", choices=("auto", "tiny", "s2", "base", "large"), default="auto")
    cli.add_argument("--opponent", choices=("tactical", "legacy_tactical", "both"), default="tactical")
    cli.add_argument(
        "--num-pairs", type=int, default=200, help="发牌簇对数（200 对 = 400 局；正式验收 1152 对 = 2304 局）"
    )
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
    cli.add_argument("--bootstrap-reps", type=int, default=20000, help="发牌簇 Bootstrap 重抽次数")
    cli.add_argument("--bootstrap-seed", type=int, default=181213, help="发牌簇 Bootstrap 随机种子")
    cli.add_argument("--compat-load", action="store_true", help="允许按卡牌 ID 名称映射加载跨卡包权重")
    cli.add_argument(
        "--closed-decklist",
        action="store_true",
        help="开启闭表模式（known_to_viewer=False），隐藏对手未曝光牌表",
    )
    cli.add_argument("--enable-synergy", action="store_true", help="显式开启 feat4.1 动态协同侧车池通道")
    cli.add_argument("--synergy-sidecar", type=Path, help="TCGSYN01 协同侧车 .synergy.bin 路径（缺省按卡包自动匹配）")
    cli.add_argument("--synergy-permute-seed", type=int, help="E3 对照臂卡槽随机重排确定性种子")
    cli.add_argument("--bf16", action="store_true")
    cli.add_argument("--compile", action="store_true")
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_argument("--seed", type=int, default=20261210)
    cli.add_argument("--out-json", type=Path, required=True, help="评测结果 JSON 输出路径")
    args = cli.parse_args(argv)
    if args.specialist_panel_deck is not None and args.opponent_weights is None:
        cli.error("--specialist-panel-deck requires --opponent-weights (and optional --baseline-weights)")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """加载 V4/V6 推理权重并执行规则镜像赛、异构全牌表换席赛或单构筑专精面板评测"""
    args = parse_args(argv)
    device = torch.device(
        "cuda:0" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu"
    )
    use_bf16 = bool(args.bf16 and device.type == "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    ext = bridge(training=False)
    rules = Feat4Rules.from_args(args)

    weight_files = [args.weights]
    if args.opponent_weights is not None:
        weight_files.append(args.opponent_weights)
    if args.baseline_weights is not None:
        weight_files.append(args.baseline_weights)
    for weight_path in weight_files:
        validate_action_rules_match(weight_path, rules)
    configs = [inference_config(p) for p in weight_files]
    any_deck_summary = any(c.use_deck_summary for c in configs)

    pool_kwargs = rules.pool_kwargs()
    if any_deck_summary:
        pool_kwargs["use_deck_summary"] = True
    if any(c.transition_dim for c in configs):
        pool_kwargs["enable_transition"] = True
    any_synergy = bool(args.enable_synergy or any(c.num_syn_bits for c in configs))
    if args.synergy_permute_seed is not None and not any_synergy:
        raise ValueError("--synergy-permute-seed requires a feat4.1 model or --enable-synergy")
    sidecar_path: Path | None = None
    if any_synergy:
        sidecar_path = resolve_synergy_sidecar(args.pack, args.synergy_sidecar)
        pool_kwargs["enable_synergy"] = True
        pool_kwargs["synergy_sidecar"] = str(sidecar_path)
        if args.synergy_permute_seed is not None:
            pool_kwargs["synergy_permute_seed"] = int(args.synergy_permute_seed)
    known_to_viewer = not bool(args.closed_decklist)
    decklist_visibility = "closed" if args.closed_decklist else "open"
    pool = ext.Feat4EnvPool(
        str(args.pack),
        str(args.decks),
        args.num_envs,
        known_to_viewer=known_to_viewer,
        **pool_kwargs,
    )
    rules.check_pool(pool)
    card_ids = list(pool.card_ids)
    table = load_aligned_card_features(
        card_ids, args.embeddings, struct_features=pool.card_struct_features(), fallback_emb_dim=1024
    )
    card_ids_sha256 = compute_card_ids_sha256(card_ids)
    embedding_sha256 = (
        table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    )

    model, compat_stats = _load_controller(
        args.weights,
        table,
        card_ids=card_ids,
        card_ids_sha256=card_ids_sha256,
        embedding_sha256=embedding_sha256,
        device=device,
        compat_load=args.compat_load,
    )
    if args.compile:
        model.enable_compile()

    if args.specialist_panel_deck is not None:
        assert args.opponent_weights is not None
        rival_path = args.opponent_weights
        base_path = args.baseline_weights or rival_path
        rival_model, _ = _load_controller(
            rival_path,
            table,
            card_ids=card_ids,
            card_ids_sha256=card_ids_sha256,
            embedding_sha256=embedding_sha256,
            device=device,
            compat_load=args.compat_load,
        )
        if base_path.resolve() == rival_path.resolve():
            base_model = rival_model
        else:
            base_model, _ = _load_controller(
                base_path,
                table,
                card_ids=card_ids,
                card_ids_sha256=card_ids_sha256,
                embedding_sha256=embedding_sha256,
                device=device,
                compat_load=args.compat_load,
            )
        target_idx = resolve_deck_index(args.specialist_panel_deck, list(pool.deck_ids))
        payload = run_specialist_panel_eval(
            pool,
            candidate_model=model,
            baseline_model=base_model,
            rival_model=rival_model,
            target_deck=target_idx,
            panel_pairs=args.panel_pairs,
            mirror_pairs=args.mirror_pairs,
            num_envs=args.num_envs,
            decode_mode=args.decode_mode,
            limit=args.limit,
            beam_width=args.beam_width,
            max_steps=max(args.max_steps, 4096),
            seed=args.seed,
            bootstrap_reps=args.bootstrap_reps,
            bootstrap_seed=args.bootstrap_seed,
            device=device,
            use_bf16=use_bf16,
        )
        payload["weights"] = {
            "candidate": str(args.weights),
            "baseline": str(base_path),
            "rival": str(rival_path),
        }
        payload["sha256"] = {
            "candidate": _sha256_file(args.weights),
            "baseline": _sha256_file(base_path),
            "rival": _sha256_file(rival_path),
        }
        p_info = payload["panel"]
        print(
            f"[V6-Panel {payload['target_deck_id']}] cand={p_info['candidate_winrate'] * 100:.2f}% "
            f"vs base={p_info['baseline_winrate'] * 100:.2f}% "
            f"net={p_info['net_pp']:+.2f}pp CI95={p_info['net_ci95_pp']} "
            f"err={payload['error_games']} cap={payload['cap_games']} {payload['elapsed_seconds']}s",
            flush=True,
        )
    elif args.opponent_weights is not None:
        opp_model, _ = _load_controller(
            args.opponent_weights,
            table,
            card_ids=card_ids,
            card_ids_sha256=card_ids_sha256,
            embedding_sha256=embedding_sha256,
            device=device,
            compat_load=args.compat_load,
        )
        if args.compile:
            opp_model.enable_compile()
        excluded = _parse_deck_set(args.exclude_decks, list(pool.deck_ids))
        payload = run_heterogeneous_swap_arena(
            pool,
            model,
            opp_model,
            num_pairs=args.num_pairs,
            num_envs=args.num_envs,
            greedy=args.greedy,
            decode_mode=args.decode_mode,
            temperature=args.temperature,
            limit=args.limit,
            beam_width=args.beam_width,
            max_steps=args.max_steps,
            seed=args.seed,
            excluded_decks=excluded,
            bootstrap_reps=args.bootstrap_reps,
            bootstrap_seed=args.bootstrap_seed,
            device=device,
            use_bf16=use_bf16,
        )
        payload["weights"] = str(args.weights)
        payload["opponent_weights"] = str(args.opponent_weights)
        payload["sha256"] = {
            "candidate": _sha256_file(args.weights),
            "opponent": _sha256_file(args.opponent_weights),
        }
        print(
            f"[V4-SwapArena vs {args.opponent_weights.name}] WR={payload['winrate'] * 100:.2f}% "
            f"CI95={payload['cluster_ci95']} ({payload['wins']}W-{payload['losses']}L, "
            f"err={payload['error_games']}, cap={payload['cap_games']}) {payload['elapsed_seconds']}s",
            flush=True,
        )
    else:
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
    payload["decklist_visibility"] = decklist_visibility
    if args.specialist_panel_deck is not None or args.greedy or args.temperature <= 0.0:
        primary_decode = (
            "leaf_greedy" if configs[0].transition_dim and args.decode_mode == "step_greedy" else str(args.decode_mode)
        )
    else:
        primary_decode = f"sample_t{args.temperature:g}"
    payload["primary_decode_metric"] = primary_decode
    if sidecar_path is not None:
        payload["synergy_sidecar"] = str(sidecar_path)
        payload["synergy_sidecar_sha256"] = _sha256_file(sidecar_path)
        if args.synergy_permute_seed is not None:
            payload["synergy_permute_seed"] = int(args.synergy_permute_seed)
    if configs[0].use_deck_summary:
        payload.update(use_deck_summary=True, own_deck_only=configs[0].own_deck_only)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
