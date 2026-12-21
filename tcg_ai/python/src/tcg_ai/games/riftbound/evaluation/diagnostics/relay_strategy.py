"""V5 构筑摘要的固定决策评测。开表局面上区分重训变化、门控贡献和对手摘要贡献。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from tcg_ai.common.evaluation.arena import _pick_step_greedy
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK, _load_model
from tcg_ai.common.feat4 import FEAT4_ABI_VERSION, FEAT4_COLUMNS, adapt_batch
from tcg_ai.common.training.rollout.trajectory import merge_observations, merge_paths
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_arena import _hash, _schedule
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_pairs import RULES


def _sample(pool, stage, info):
    """仅接纳完整、非强制的同一请求合法集合。"""
    batch = pool.observe_and_legal_batch([0], limit=4096)
    if batch["errors"]:
        raise ValueError(batch["errors"])
    if len(batch["model_slots"]) == 0 or not batch["exhaustive"][0]:
        return None
    paths = split_paths(batch["sequences"])
    if len(paths) < 2:
        raise ValueError("missing action")
    verbs = {int(p[0, 1]) for p in paths}
    if stage == "response":
        if 1 not in verbs or not verbs.intersection(range(5, 18)):
            return None
    elif stage != "opening" and (2 not in verbs or not verbs.intersection(range(5, 18))):
        return None
    sizes = []
    if stage == "opening":
        for p in paths:
            kind, items = pool.decode(0, p.tolist())
            if kind != "set":
                raise ValueError("invalid mulligan")
            sizes.append(len(items))
    obs = batch["observation"]
    meta = {
        **info,
        "stage": stage,
        "request": int(obs["frames"][0, 1]),
        "actor": int(obs["frames"][0, 0]),
        "legal": len(paths),
        "sizes": sizes,
    }
    return meta, batch


def _save(root, batches, rows):
    """逐帧合并观察与合法前缀，保留所有候选分界和支付掩码。"""
    path = root / f"batch_{len(batches):04d}.npz"
    meta, parts = zip(*rows, strict=True)
    obs = merge_observations([v["observation"] for v in parts])
    fields = {k: v for k, v in obs.items() if k != "abi"}
    for group in ("sequences", "masks"):
        fields.update({group + "_" + k: v for k, v in merge_paths([p[group] for p in parts]).items()})
    fields["frame_offsets"] = np.cumsum([0, *[m["legal"] for m in meta]], dtype=np.uint64)
    np.savez_compressed(path, **fields)
    batches.append({"file": path.name, "sha256": _hash(path), "rows": meta})
    rows.clear()


def _collect(ext, args):
    root = args.data
    if args.rounds < 1:
        raise ValueError("invalid rounds")
    pool = ext.Feat4EnvPool(
        str(args.pack), str(args.decks), 1, known_to_viewer=True, use_deck_summary=True, **RULES.pool_kwargs()
    )
    root.mkdir(parents=True, exist_ok=False)
    batches, rows, starts = [], [], []
    entering = FEAT4_COLUMNS["global"]
    selected = Counter()
    for game in _schedule(len(pool.deck_ids), args.rounds, args.seed):
        if game["new_seat"]:
            continue
        start = (game["d0"], game["d1"], game["seed"])
        first = game["pair"] % 2
        pool.reset([start], first_seat=first)
        seen = set()
        starts.append({"pair": game["pair"], "first": first, "setup": start})
        for step in range(768):
            obs = pool.observe()
            raw = obs["global"][0]
            turn = int(raw[entering.index("turn")])
            if turn > 12:
                break
            response = bool(raw[entering.index("is_chain_window")])
            stage = (
                "opening"
                if step < 2
                else "response"
                if response
                else "early"
                if turn <= 4
                else "mid"
                if turn <= 8
                else "late"
            )
            if stage not in seen:
                data = _sample(pool, stage, {"game": game["pair"], "turn": turn, "native": step})
                if data is not None:
                    if stage != "opening":
                        seen.add(stage)
                    selected[stage] += 1
                    rows.append(data)
                    if len(rows) >= 16:
                        _save(root, batches, rows)
            if len(seen) == 4:
                break
            if pool.step(pool.tactical_actions_for_slots([0], temperature=0.7, epsilon=0.05))[0] is not None:
                break
        else:
            raise ValueError("unexpected step limit")
    if rows:
        _save(root, batches, rows)
    if len({s["setup"][2] for s in starts}) != len(starts) or selected["opening"] != 2 * len(starts):
        raise ValueError("missing opening")
    index = {
        "seed": args.seed,
        "rounds": args.rounds,
        "starts": starts,
        "selected": dict(selected),
        "batches": batches,
        "pack": _hash(args.pack),
        "emb": _hash(args.embeddings),
        "dll": _hash(ext.__file__),
        "rules": RULES.metadata(),
        "decks": list(pool.deck_ids),
    }
    (root / "index.json").write_text(json.dumps(index, allow_nan=False), encoding="utf8")
    print("frozen", len(starts), dict(selected))


def _read(path, batch, model, device):
    if _hash(path) != batch["sha256"]:
        raise ValueError("changed frames")
    with np.load(path, allow_pickle=False) as f:
        obs = {k: f[k] for k in f if k in FEAT4_COLUMNS or k == "own_pool"}
        obs["abi"] = FEAT4_ABI_VERSION
        groups = [{k: f[g + "_" + k] for k in ("symbols", "offsets")} for g in ("sequences", "masks")]
        off = f["frame_offsets"]
    for i, m in enumerate(batch["rows"]):
        if list(obs["frames"][i, :2]) != [m["actor"], m["request"]] or off[i + 1] - off[i] != m["legal"]:
            raise ValueError("row mismatch")
    return adapt_batch(obs, config=model.config, device=device), *groups, off


def _actions(model, t, seq, masks, off):
    """采用 FP32 确定性逐符号选招，同时记录完整动作分布。"""
    enc = model.encode(t)
    raw = model.decoder.score_sequences(enc, seq, off, masks)
    prob = raw.log_pi.double().cpu().numpy()
    scores = raw.log_p_t.cpu().numpy()
    values = enc.v_pub_logit.sigmoid().cpu().numpy().reshape(-1)
    result = []
    for i, (lo, hi) in enumerate(zip(off[:-1], off[1:], strict=True)):
        a, b = int(lo), int(hi)
        chosen = _pick_step_greedy(seq["symbols"], seq["offsets"], scores, a, b)
        pi = np.exp(prob[a:b])
        if not np.isfinite(pi).all() or abs(pi.sum() - 1) > 1e-5 or chosen not in range(b - a):
            raise ValueError("bad distribution")
        top = int(seq["symbols"][int(seq["offsets"][a + chosen]), 1])
        result.append({"action": int(chosen), "verb": top, "value": float(values[i]), "pi": pi.tolist()})
    return result


def _metrics(rows, other):
    tv = []
    delta = []
    changed = 0
    for r in rows:
        a, b = r["normal"], r[other]
        tv.append(np.abs(np.subtract(a["pi"], b["pi"])).sum() / 2)
        delta.append(abs(a["value"] - b["value"]))
        changed += int(a["action"] != b["action"])
    return {
        "n": len(rows),
        "changed": changed,
        "mean_tv": float(np.mean(tv)),
        "p95_tv": float(np.quantile(tv, 0.95)),
        "abs_delta": float(np.mean(delta)),
    }


def _describe(rows, refs):
    result = {}
    for key in sorted({r["stage"] for r in rows} | {"all"}):
        part = [r for r in rows if key == "all" or r["stage"] == key]
        stats = {name: _metrics(part, name) for name in refs}
        if key == "opening":
            stats["mulligan"] = {
                name: dict(Counter(r["sizes"][r[name]["action"]] for r in part)) for name in ["normal", *refs]
            }
        stats["verbs"] = dict(Counter(r["normal"]["verb"] for r in part))
        result[key] = stats
    return result


def _run(ext, args):
    root = args.data
    index = root / "index.json"
    data = json.loads(index.read_bytes())
    device = torch.device(args.device)
    pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=True)
    if (
        data["decks"] != list(pool.deck_ids)
        or data["pack"] != _hash(args.pack)
        or data["emb"] != _hash(args.embeddings)
        or data["dll"] != _hash(ext.__file__)
        or data["rules"] != RULES.metadata()
    ):
        raise ValueError("changed input")
    if args.reference:
        ref = json.loads(args.reference.read_bytes())
        if ref["index"] != _hash(index) or ref["gate"] is not None:
            raise ValueError("reference must be the matching no-summary control")
    for path in args.weights:
        model = _load_model(ext, args.pack, args.decks, args.embeddings, path, device)
        gate = float(model.encoder.deck_gate.item()) if model.config.use_deck_summary else None
        if gate is None and args.reference:
            raise ValueError("missing trained gate")
        rows = []
        for b in data["batches"]:
            t, seq, masks, off = _read(root / b["file"], b, model, device)
            normal = _actions(model, t, seq, masks, off)
            if gate is not None:
                own = (
                    normal
                    if model.config.own_deck_only
                    else _actions(model, replace(t, opp_pool=t.opp_pool[:0]), seq, masks, off)
                )
                try:
                    model.encoder.deck_gate.zero_()
                    disabled = _actions(model, t, seq, masks, off)
                finally:
                    model.encoder.deck_gate.fill_(gate)
            for j, (m, r) in enumerate(zip(b["rows"], normal, strict=True)):
                sample = {**m, "normal": r}
                if gate is not None:
                    sample.update(own=own[j], disabled=disabled[j])
                if args.reference:
                    other = ref["rows"][len(rows)]
                    if any(other[k] != v for k, v in m.items()):
                        raise ValueError("different roots")
                    sample["control"] = other["normal"]
                rows.append(sample)
        if len(rows) != sum(data["selected"].values()):
            raise ValueError("incomplete sample")
        refs = [k for k in ("own", "disabled", "control") if k in rows[0]]
        summary = _describe(rows, refs)
        out = args.out / (path.parent.name + "_" + path.stem + ".json")
        args.out.mkdir(exist_ok=True, parents=True)
        report = {
            "weights": _hash(path),
            "index": _hash(index),
            "gate": gate,
            "own_only": model.config.own_deck_only,
            "control": _hash(args.reference) if args.reference else None,
            "summary": summary,
            "rows": rows,
        }
        out.write_text(json.dumps(report, allow_nan=False), encoding="utf8")
        print(
            out.name,
            gate,
            {k: [v["changed"], v["n"], round(v["mean_tv"], 6)] for k, v in summary["all"].items() if k in refs},
            summary["opening"]["mulligan"]["normal"],
        )


@torch.inference_mode()
def main():
    """独立采集一次，再逐个验证同一批局面的不同模型。"""
    cli = argparse.ArgumentParser()
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--embeddings", type=Path, default=DEFAULT_EMB)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--seed", type=int, default=518104991)
    cli.add_argument("--rounds", type=int, default=16)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--weights", type=Path, nargs="+")
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--collect", action="store_true")
    args = cli.parse_args()
    if not args.collect and not args.weights:
        cli.error("choose --collect or --weights")
    if args.weights and not args.out:
        cli.error("--weights requires --out")
    torch.set_num_threads(2)
    ext = bridge(training=False)
    if args.collect:
        _collect(ext, args)
    if args.weights:
        _run(ext, args)


if __name__ == "__main__":
    main()
