"""在 V2 实包上检查构筑残差的零门等价性、闭表换牌表隔离和开表有效性。"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK, _load_model
from tcg_ai.common.feat4 import V4Model
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_deck import OPP, OWN, _compare, _diff, _end, _score, _world
from tcg_ai.games.riftbound.evaluation.diagnostics.p1 import _capture
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_arena import _hash
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_pairs import RULES


def _frames(ext, pool, opponent, seat, seed, worlds):
    decks = [OWN, opponent] if seat == 0 else [opponent, OWN]
    pool.reset([(pool.deck_ids.index(decks[0]), pool.deck_ids.index(decks[1]), seed)], first_seat=seat)
    opening = _capture(pool)
    # 过滤后中途可能只余 EndTurn。这些原生强制请求无需产生模型批。
    for _ in range(2):
        keep = split_paths(pool.legal_sequences(0, 4096))[0]
        if len(keep) != 2 or pool.step([(0, keep.tolist())]) != [None]:
            raise ValueError("unexpected opening")
    for _ in range(4):
        path = _end((None, pool.legal_sequences(0, 4096), None))
        if pool.step([(0, path)]) != [None]:
            raise ValueError("unexpected terminal")
    main = _capture(pool)
    if main[0]["frames"][0, 0] != seat or main[0]["global"][0, 0] < 5:
        raise ValueError("main frame mismatch")
    return {
        "opening": opening,
        "turn5": main,
        **{f"world_{i}": _world(ext, pool, seed + 4100 + i) for i in range(worlds)},
    }


def _variant(model, table, enabled, own):
    cfg = replace(model.config, use_deck_summary=enabled, own_deck_only=own)
    net = V4Model(cfg, table).requires_grad_(False).eval()
    state = model.state_dict()
    if enabled:
        state["encoder.deck_gate"] = torch.zeros(())
    else:
        state.pop("encoder.deck_gate", None)
    net.load_state_dict(state)
    return net


@torch.inference_mode()
def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--sensitivity", choices=("own", "both"))
    cli.add_argument("--seeds", type=int, nargs="+", default=[100, 119, 182, 361])
    cli.add_argument("--worlds", type=int, default=2)
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    args = cli.parse_args()
    torch.set_num_threads(2)
    ext = bridge(training=False)

    def env(public, enabled):
        return ext.Feat4EnvPool(
            str(args.pack), str(args.decks), 1, known_to_viewer=public, use_deck_summary=enabled, **RULES.pool_kwargs()
        )

    pool = env(False, False)
    table = load_aligned_card_features(pool.card_ids, args.embeddings, struct_features=pool.card_struct_features())
    net = _load_model(ext, args.pack, args.decks, args.embeddings, args.weights, torch.device("cpu"))
    if args.sensitivity:
        if net.config.use_deck_summary:
            raise ValueError("sensitivity test requires legacy weights")
        model = _variant(net, table, True, args.sensitivity == "own")
        gate = 1.0
        legacy = net
    else:
        if not net.config.use_deck_summary:
            raise ValueError("missing trained gate")
        gate = float(net.encoder.deck_gate.item())
        legacy = _variant(net, table, False, False)
        model = net
    rows = []
    for public in (False, True):
        old = env(public, False)
        enabled = env(public, True)
        for seat in (0, 1):
            for seed in args.seeds:
                worlds = 0 if public else args.worlds
                base = _frames(ext, old, OPP[0], seat, seed, worlds)
                a, b = (_frames(ext, enabled, k, seat, seed, worlds) for k in OPP)
                for name, left in a.items():
                    right = b[name]
                    _compare(base[name], left, {"own_pool"})
                    _compare(left, right, {"opp_pool"} if public else ())
                    if public and np.array_equal(left[0]["opp_pool"], right[0]["opp_pool"]):
                        raise ValueError("public inventory failed to change")
                    if not public and len(left[0]["opp_pool"]):
                        raise ValueError("closed opponent inventory leaked")
                    model.encoder.deck_gate.zero_()
                    original = _score(legacy, base[name])
                    hot = _diff(original, _score(model, left))
                    model.encoder.deck_gate.fill_(gate)
                    actual = _score(model, left)
                    swap = _diff(actual, _score(model, right))
                    ablation = _diff(original, actual)
                    if max(hot.values()) != 0:
                        raise ValueError("zero gate changed logits")
                    if (not public or model.config.own_deck_only) and max(swap.values()) != 0:
                        raise ValueError("opponent influence outside permitted scope")
                    rows.append(
                        dict(
                            public=public,
                            seat=seat,
                            seed=seed,
                            stage=name,
                            legal=len(actual) - 1,
                            hot=hot,
                            swap=swap,
                            ablation=ablation,
                            changed=int(actual[1:].argmax() != original[1:].argmax()),
                        )
                    )
    summary = dict(
        total=len(rows),
        legal=sum(r["legal"] for r in rows),
        closed=sum(not r["public"] for r in rows),
        closed_max=max(max(r["swap"].values()) for r in rows if not r["public"]),
        opened_swap=sum(r["public"] and r["swap"]["tv"] > 0 for r in rows),
        zero_max=max(max(r["hot"].values()) for r in rows),
        changed=sum(r["changed"] for r in rows),
        mean_tv=float(np.mean([r["ablation"]["tv"] for r in rows])),
    )
    report = dict(
        summary=summary,
        gate=gate,
        weights=_hash(args.weights),
        own_only=model.config.own_deck_only,
        sensitivity=args.sensitivity,
        action_rules=RULES.metadata(),
        rows=rows,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(summary, gate)


if __name__ == "__main__":
    _main()
