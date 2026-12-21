"""同一 DLL 的 feat3/feat4 原生动作锁步评测和按镜像对的推理差值。"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict

import numpy as np
import torch

from tcg_ai.common.evaluation.arena import _make_schedule, _pick_step_greedy
from tcg_ai.common.feat4 import adapt_batch
from tcg_ai.common.features.contracts import PublicObsBatch
from tcg_ai.common.inference.policy import transition_inputs
from tcg_ai.common.models.decoder import beam_search
from tcg_ai.games.riftbound.evaluation.diagnostics.l1_local import (
    DEFAULT_DECKS_DIR,
    DEFAULT_PACK_PATH,
    OUT,
    frozen_model,
    frozen_v3,
    local_bridge,
    save_result,
    world_pool,
)


def _to_wire(action):
    kind, value = action
    if kind in ("amount", "option"):
        return kind, [int(value)]
    if kind == "allocate":
        return kind, [int(n) for pair in value for n in pair]
    return kind, list(value)


def _legacy_action(kind, values):
    if kind in ("amount", "option"):
        return kind, int(values[0])
    if kind == "allocate":
        return kind, list(zip(values[::2], values[1::2], strict=True))
    return kind, values


def _wilson(wins, n):
    z = 1.959963984540054
    p = wins / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(p + z * z / (2 * n) + sign * half) / (1 + z * z / n) for sign in (-1, 1)]


def _strict_pick(pool, slot, paths, lp, stats):
    # 同一原生提交是充分条件。不同物理付款来源无法用同名、同额证明可交换。
    classes = defaultdict(list)
    resource_sources = defaultdict(set)
    for i, path in enumerate(paths):
        verb = int(path[0][1])
        if verb in (18, 19, 20):
            kind, values = pool.decode(slot, path)
            key = (kind, *values)
            classes[key].append(i)
            pointers = tuple(int(s[1]) for s in path if s[0] == 1)
            resource_sources[verb].add(pointers)
        else:
            classes[("leaf", i)].append(i)
    stats["different_resource_source_roots"] += int(any(len(s) > 1 for s in resource_sources.values()))
    stats["same_native_merges"] += sum(len(indices) - 1 for indices in classes.values())
    mass = np.array([np.exp(lp[v].astype(np.float64)).sum() for v in classes.values()])
    err = abs(mass.sum() - 1.0)
    stats["max_mass_error"] = max(stats["max_mass_error"], err)
    if err >= 1e-5:
        raise ValueError(f"类概率质量误差 {err}")
    return list(classes.values())[int(mass.argmax())][0]


@torch.inference_mode()
def _choose_v4(pool, model, slots, mode, device, tally):
    if not slots:
        return {}
    batch = pool.observe_and_legal_batch(slots, limit=4096)
    if batch["errors"]:
        raise ValueError(batch["errors"])
    out = dict(zip(map(int, batch["forced_slots"]), batch["forced_paths"], strict=True))
    active = list(map(int, batch["model_slots"]))
    if not active:
        return out
    obs = adapt_batch(batch["observation"], device=device, config=model.config)
    seq, off = batch["sequences"], batch["frame_offsets"]
    symbols, offsets = seq["symbols"], seq["offsets"]
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        world = model.encode(obs)
        if int(off[-1]):
            scores = model.decoder.score_sequences(world, seq, off, batch["masks"], **transition_inputs(model, batch))
            lp, steps = scores.log_pi.float().cpu().numpy(), scores.log_p_t.float().cpu().numpy()
        for i, slot in enumerate(active):
            tally["multiaction"] += 1
            if not batch["exhaustive"][i]:
                tally["wide"] += 1
                single = world.select(torch.tensor([i], device=device))
                beam = beam_search(
                    model.decoder,
                    single,
                    lambda ps, sid=slot: pool.prefix_masks([(sid, p) for p in ps]),
                    1 if mode == "step" else 32,
                )
                path = max(beam, key=lambda item: item[1])[0]
                tally[f"wide_selected_verb_{path[0][1]}"] += 1
                out[slot] = path
                continue
            a, b = map(int, off[i : i + 2])
            if mode == "step" and not model.config.transition_dim:
                k = _pick_step_greedy(symbols, offsets, steps, a, b)
            elif mode in ("joint", "step"):
                k = int(lp[a:b].argmax())
            else:
                paths = [symbols[offsets[j] : offsets[j + 1]].tolist() for j in range(a, b)]
                k = _strict_pick(pool, slot, paths, lp[a:b], tally)
            j = a + k
            out[slot] = symbols[offsets[j] : offsets[j + 1]].tolist()
    return out


def _games(ext, net4, svc, schedule, base, mode, device, *, choose_v4=_choose_v4):
    n = len(schedule)
    pool4 = world_pool(ext, n)
    pool3 = ext.RiftboundEnvPool(
        str(DEFAULT_PACK_PATH),
        str(DEFAULT_DECKS_DIR),
        n,
        fold_forced_single=False,
        fold_equivalent_runes=False,
        expose_mulligan=True,
    )
    assert list(pool3.deck_ids()) == list(pool4.deck_ids)
    match = [tuple(x[:3]) for x in schedule]
    pool4.reset(match)
    pool3.reset(match)
    rows, tally = [], Counter()
    for step in range(2048):
        state = pool4.active_actors()
        slots = list(map(int, state["slot_ids"]))
        if not slots:
            break
        actors = dict(zip(slots, map(int, state["actors"]), strict=True))
        raw = pool3.observe_public()
        if any(raw["done"][s] or actors[s] != raw["acting_seat"][s] for s in slots):
            raise RuntimeError(f"行动席失步 {step}")
        state4 = pool4.observe()
        for index, slot in enumerate(map(int, state4["slot_ids"])):
            desc = json.loads(pool3.describe_public_slot(slot))
            actor, request = map(int, state4["frames"][index, :2])
            points = state4["global_player"][2 * index : 2 * index + 2, 1].tolist()
            if (
                actor != int(desc["active_seat"])
                or request != int(desc["request_id"]) + ((1 << 32) if desc["phase"] == "Mulligan" else 0)
                or points != [desc["scores"][actor], desc["scores"][1 - actor]]
            ):
                raise RuntimeError(f"原生请求或比分失步 {base + slot} {step}")
        tally["sync"] += len(slots)
        s4 = [s for s in slots if actors[s] == schedule[s][3]]
        s3 = [s for s in slots if actors[s] != schedule[s][3]]
        if step < 2:
            if mode == "learned_open":
                chosen = dict(pool4.tactical_actions_for_slots(s3)) if s3 else {}
                chosen.update(choose_v4(pool4, net4, s4, "strict", device, tally))
            else:
                chosen = dict(pool4.tactical_actions_for_slots(slots))
        else:
            chosen = choose_v4(pool4, net4, s4, mode, device, tally)
            if s3:
                batch3 = PublicObsBatch.from_bridge_dict(pool3.observe_public_slots(s3), device=device)
                acts, _, _ = svc.select_batch_actions(batch3, greedy=True, pool=pool3, slot_ids=s3)
                for s, action in zip(s3, acts, strict=True):
                    kind, values = _to_wire(action)
                    chosen[s] = pool4.encode(s, kind, values)
        legacy = [("option", 0)] * n
        for s in slots:
            kind, values = pool4.decode(s, chosen[s])
            legacy[s] = _legacy_action(kind, values)
        result = pool3.step(legacy)
        win4 = pool4.step([(s, chosen[s]) for s in slots])
        for s, w in zip(slots, win4, strict=True):
            if result["errors"][s] or bool(result["done"][s]) != (w is not None):
                raise RuntimeError(f"终局失步 {base + s} {step} {result['errors'][s]}")
            if w is not None:
                if result["reward_seat_0"][s] != (1 if w == 0 else -1):
                    raise RuntimeError("胜者失步")
                rows.append(
                    dict(
                        game=base + s,
                        pair=(base + s) // 2,
                        seed=schedule[s][2],
                        deck0=schedule[s][0],
                        deck1=schedule[s][1],
                        seat=schedule[s][3],
                        win=int(w == schedule[s][3]),
                        steps=step + 1,
                    )
                )
    if len(rows) != n:
        raise RuntimeError(f"限步或缺局 {len(rows)}/{n}")
    return rows, tally


def main():
    """按共同赛程分别运行三种解码并输出可配对的逐局结果"""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pairs", type=int, default=108)
    cli.add_argument("--envs", type=int, default=18)
    cli.add_argument("--mode", choices=["step", "joint", "strict", "learned_open"], required=True)
    cli.add_argument("--seed", type=int, default=20261211)
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--tag", default="l1_arena")
    args = cli.parse_args()
    torch.set_num_threads(2)
    ext = local_bridge()
    device = torch.device(args.device)
    probe = world_pool(ext, 1)
    net4 = frozen_model(probe, 8000, device)
    svc = frozen_v3(probe, device)
    schedule = _make_schedule(len(probe.deck_ids), args.pairs, args.seed)
    all_rows, stats = [], Counter()
    for start in range(0, len(schedule), args.envs):
        rows, counts = _games(ext, net4, svc, schedule[start : start + args.envs], start, args.mode, device)
        peak = max(stats["max_mass_error"], counts.pop("max_mass_error", 0))
        stats.update(counts)
        stats["max_mass_error"] = peak
        all_rows.extend(rows)
        print(f"{args.mode}: {len(all_rows)}/{len(schedule)}", flush=True)
    all_rows.sort(key=lambda r: r["game"])
    wins = sum(r["win"] for r in all_rows)
    payload = dict(
        mode=args.mode,
        games=all_rows,
        wins=wins,
        wilson=_wilson(wins, len(all_rows)),
        counts=dict(stats),
        seed=args.seed,
    )
    for ref in ("step", "joint", "strict"):
        file = OUT / f"{args.tag}_{ref}.json"
        if args.mode == ref or not file.is_file():
            continue
        rows = json.loads(file.read_text(encoding="utf8"))["games"]
        if [(r["seed"], r["seat"], r["deck0"], r["deck1"]) for r in rows] != [
            (r["seed"], r["seat"], r["deck0"], r["deck1"]) for r in all_rows
        ]:
            raise ValueError("配对赛程不一致")
        delta = np.array([r["win"] - o["win"] for r, o in zip(all_rows, rows, strict=True)]).reshape(-1, 2).mean(axis=1)
        rng = np.random.default_rng(78)
        boots = rng.choice(delta, size=(10000, len(delta))).mean(axis=1)
        payload[f"delta_vs_{ref}"] = [float(delta.mean()), *np.quantile(boots, [0.025, 0.975]).tolist()]
    save_result(f"{args.tag}_{args.mode}.json", payload)


if __name__ == "__main__":
    main()
