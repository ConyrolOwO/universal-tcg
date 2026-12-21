"""续训双席配对评测。每份发牌只交换控制器，两席共享同一规则世界。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from tcg_ai.common.evaluation.arena import _pick_step_greedy
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK, _load_model
from tcg_ai.common.features.batch import FEAT4_COLUMNS, adapt_batch
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.models.decoder import beam_search
from tcg_ai.common.training.runtime import bridge


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _schedule(count, rounds, seed):
    if count % 2 or count < 2 or rounds < 1:
        raise ValueError("每轮需偶数套构筑，轮数至少为一")
    rng = random.Random(seed)
    for r in range(rounds):
        cards = list(range(count))
        rng.shuffle(cards)
        for j in range(count // 2):
            pair = count // 2 * r + j
            for seat in (0, 1):
                yield dict(pair=pair, seed=seed + pair * 127, d0=cards[2 * j], d1=cards[2 * j + 1], new_seat=seat)


def _profile(path):
    with safe_open(str(path), framework="pt") as f:
        return json.loads(f.metadata()["model_config_json"]).get("use_deck_summary", False)


def _choose(pool, model, slots, device, view, batch_limit, *, bf16=True):
    if not slots:
        return []
    batch = pool.observe_and_legal_batch(slots, limit=batch_limit)
    if batch["errors"]:
        raise ValueError(batch["errors"])
    result = [
        (int(slot), path, "forced", False, False)
        for slot, path in zip(batch["forced_slots"], batch["forced_paths"], strict=True)
    ]
    if len(batch["model_slots"]) == 0:
        return result
    obs = batch["observation"]
    tensors = adapt_batch(obs, device=device, config=model.config)
    if model.config.use_deck_summary and view == "own":
        tensors = replace(tensors, opp_pool=tensors.opp_pool[:0])
    seqs = batch["sequences"]
    frames = batch["frame_offsets"]
    syms = seqs["symbols"]
    offsets = seqs["offsets"]
    chains = obs["global"][:, FEAT4_COLUMNS["global"].index("is_chain_window")]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
        world = model.encode(tensors)
        if int(frames[-1]):
            scores = model.decoder.score_sequences(world, seqs, frames, batch["masks"])
            lp = scores.log_p_t.float().cpu().numpy()
        for j, slot in enumerate(batch["model_slots"].tolist()):
            response = False
            if batch["exhaustive"][j]:
                lo, hi = int(frames[j]), int(frames[j + 1])
                k = lo + _pick_step_greedy(syms, offsets, lp, lo, hi)
                path = syms[int(offsets[k]) : int(offsets[k + 1])].tolist()
                mode = "greedy"
                if chains[j]:
                    heads = syms[offsets[lo:hi].astype(np.int64), 1]
                    response = bool((heads == 1).any() and ((5 <= heads) & (heads <= 17)).any())
            else:
                single = world.select(torch.tensor([j], device=device))
                choices = beam_search(
                    model.decoder, single, lambda ps, s=slot: pool.prefix_masks([(s, p) for p in ps]), 1
                )
                path = max(choices, key=lambda x: x[1])[0]
                mode = "wide"
            result.append((slot, path, mode, bool(chains[j]), response))
    return result


def _stats(games):
    if any(
        a["seed"] != b["seed"] or a["new_seat"] != 0 or b["new_seat"] != 1
        for a, b in zip(games[::2], games[1::2], strict=True)
    ):
        raise ValueError("双席配对错位")
    outcome = np.array([g["won"] for g in games]).reshape(-1, 2)
    pairs = outcome.sum(axis=1)
    rates = np.random.default_rng(181213).choice(pairs, (50000, len(pairs))).mean(axis=1) / 2
    return dict(
        wins=int(pairs.sum()),
        n=len(games),
        rate=float(outcome.mean()),
        ci95=np.quantile(rates, [0.025, 0.975]).tolist(),
        pair_0_1_2=np.bincount(pairs, minlength=3).tolist(),
        seat_wins=outcome.sum(axis=0).tolist(),
        total_steps=sum(g["steps"] for g in games),
        roles=[dict(sum((g["roles"][side] for g in games), Counter())) for side in (0, 1)],
    )


@torch.inference_mode()
def _run(args):
    ext = bridge(training=False)
    if Path(ext.__file__).resolve() != Path(os.environ["TCG_FEAT4_EXTENSION"]).resolve(strict=True):
        raise RuntimeError("需要显式隔离扩展")
    device = torch.device(args.device)
    paths = [args.new, args.old]
    summaries = [_profile(path) for path in paths]
    views = [args.new_view, args.old_view]
    if any(view != "both" and not deck for deck, view in zip(summaries, views, strict=True)):
        raise ValueError("构筑消融只适用于带残差门的模型")
    models = [_load_model(ext, args.pack, args.decks, args.embeddings, path, device) for path in paths]
    for model, view in zip(models, views, strict=True):
        if view == "off":
            model.encoder.deck_gate.zero_()
    suppress = [args.projection in ("both", "new"), args.projection in ("both", "old")]
    mixed = suppress[0] != suppress[1]
    rules = Feat4Rules(True, True, args.payment_version, all(suppress))
    pool = ext.Feat4EnvPool(
        str(args.pack),
        str(args.decks),
        args.batch,
        known_to_viewer=not args.closed,
        use_deck_summary=any(summaries),
        **rules.pool_kwargs(),
    )
    rules.check_pool(pool)
    games = list(_schedule(len(pool.deck_ids), args.rounds, args.seed))
    active = {}
    nxt = 0
    start = time.perf_counter()
    while active or nxt < len(games):
        resets = []
        for slot in range(args.batch):
            if nxt == len(games):
                break
            if slot in active:
                continue
            g = games[nxt]
            nxt += 1
            active[slot] = g
            resets.append((slot, g["d0"], g["d1"], g["seed"]))
            g.update(steps=0, roles=[Counter(), Counter()])
            if args.traces:
                g["history"] = []
        if resets:
            pool.reset_slots(resets)
        info = pool.active_actors()
        slots = [[], []]
        acting = {}
        for slot, actor in zip(info["slot_ids"].tolist(), info["actors"].tolist(), strict=True):
            if slot in active:
                acting[slot] = int(actor != active[slot]["new_seat"])
                slots[acting[slot]].append(slot)
        if len(active) != len(acting):
            raise RuntimeError("缺失待决局面")
        actions = []
        for side in (0, 1):
            if mixed:
                pool.diagnostic_rune_projection(suppress[side])
            actions.extend(_choose(pool, models[side], slots[side], device, views[side], args.limit))
        if mixed:
            # 两方动作均已在各自的投影下选定，提交时使用共同的原生选票。
            pool.diagnostic_rune_projection(False)
        if len(actions) != len(active):
            raise RuntimeError("缺失控制器动作")
        winners, errors = pool.step_resilient([(i, p) for i, p, *_ in actions])
        for (i, path, mode, chain, window), winner, err in zip(actions, winners, errors, strict=True):
            g = active[i]
            if err is not None:
                raise ValueError((i, g["seed"], g["steps"], err))
            g["steps"] += 1
            role = g["roles"][acting[i]]
            role[mode] += 1
            verb = int(path[0][1])
            role[str(verb)] += 1
            if chain:
                role["chain"] += 1
            if window:
                role["response_windows"] += 1
                role["responses"] += int(5 <= verb <= 17)
            if args.traces:
                g["history"].append([acting[i], np.asarray(path).tolist()])
            if winner is not None:
                if winner not in (0, 1):
                    raise RuntimeError("胜者异常")
                g["winner"] = int(winner)
                g["won"] = int(winner == g["new_seat"])
                del active[i]
            elif g["steps"] >= 4096:
                raise RuntimeError(("超过单局限制", g["seed"]))
    elapsed = time.perf_counter() - start
    data = dict(
        new=args.new.stem,
        old=args.old.stem,
        weights=list(map(str, paths)),
        sha256=list(map(_hash, paths)),
        views=views,
        seed=args.seed,
        rounds=args.rounds,
        batch=args.batch,
        device=str(device),
        bf16=device.type == "cuda",
        known=not args.closed,
        deck_ids=list(pool.deck_ids),
        payment_version=args.payment_version,
        action_rules=rules.metadata(),
        suppress=suppress,
        pack_sha256=_hash(args.pack),
        emb_sha256=_hash(args.embeddings),
        dll_sha256=_hash(ext.__file__),
        decoder="step_greedy",
        elapsed=elapsed,
        **_stats(games),
        games=games,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(args.out)
    print(args.out.name, data["wins"], len(games), np.round(data["ci95"], 4), round(elapsed, 1), flush=True)


def _main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("new", "old", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    for side in ("new", "old"):
        cli.add_argument("--" + side + "-view", choices=("both", "own", "off"), default="both")
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--seed", type=int, default=45183713)
    cli.add_argument("--rounds", type=int, default=8)
    cli.add_argument("--batch", type=int, default=96)
    cli.add_argument("--limit", type=int, default=4096)
    cli.add_argument("--payment-version", type=int, choices=(0, 1, 2), default=2)
    cli.add_argument("--projection", choices=("new", "old", "none", "both"), default="both")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--closed", action="store_true")
    cli.add_argument("--traces", action="store_true")
    _run(cli.parse_args())


if __name__ == "__main__":
    _main()
