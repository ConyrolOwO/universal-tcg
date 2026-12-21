"""用冻结模型执行 V2 自对弈，并在同一批链决策上重算不同探索提议的曝光和截断权重。"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import torch

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK, _load_model
from tcg_ai.common.features.batch import adapt_batch
from tcg_ai.common.training.rollout.exploration import (
    ChainDiagnostics,
    action_family_key,
    non_pass_proposal_logq,
    sample_chain_action,
)
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_arena import _hash, _schedule
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_pairs import CHAIN, RULES

EPS = (0, 0.03, 0.06, 0.10)


def _counterfactual(lp, paths, sweep):
    """记录精确质量。未裁剪 ESS 用一阶、二阶矩之比，只评价采样阶段。"""
    probs = lp.double().softmax(0).tolist()
    family = Counter()
    for p, a in zip(probs, paths, strict=True):
        family[action_family_key(a)] += p
    tactical, rq = non_pass_proposal_logq(paths, proposal_mode="response")
    rare = [t and family[action_family_key(a)] < 0.01 for t, a in zip(tactical, paths, strict=True)]
    old, hq = non_pass_proposal_logq(paths, proposal_mode="hierarchical")
    for mode, active, qlog in (("hierarchical", old, hq), ("response", tactical, rq)):
        proposal = [math.exp(q) for q in qlog]
        if not math.isclose(sum(proposal), float(any(active)), abs_tol=1e-7):
            raise ValueError("incomplete proposal")
        for eps in EPS:
            row = sweep[f"{mode}_{eps}"]
            e = eps if any(active) else 0.0
            row["n_chain"] += 1
            row["n_eligible"] += int(any(active))
            row["n_response"] += int(any(tactical))
            for p, q, t, r in zip(probs, proposal, tactical, rare, strict=True):
                mu = (1 - e) * p + e * q
                clipped = min(p, mu)
                row["mass"] += mu
                row["second_moment"] += p * p / mu if mu else 0.0
                row["clipped"] += clipped
                if not t:
                    row["outside_response_noise"] += e * q
                    continue
                row["active"] += mu
                row["weighted_active"] += clipped
                row["rare"] += mu * r
                row["weighted_rare"] += clipped * r
                row["ratio_below_0.1"] += mu * (p < 0.1 * mu)


def _finalize(sweep):
    for k, row in sweep.items():
        if not math.isclose(row["n_chain"], row["mass"], rel_tol=1e-7):
            raise ValueError("policy lost mass")
        if k.startswith("response"):
            eps = float(k.split("_")[-1])
            expected = (1 - eps) * sweep["response_0"]["active"] + eps * row["n_response"]
            if abs(row["active"] - expected) > 1e-5 or row["outside_response_noise"] > 1e-8:
                raise ValueError("response noise outside eligibility")
        row["ess_fraction"] = row["n_chain"] / row["second_moment"]
        row["retained_rare"] = row["weighted_rare"] / row["rare"] if row["rare"] else None
    return dict(sweep)


@torch.inference_mode()
def _simulate(ext, model, args, eps):
    count = args.rounds * 18
    pool = ext.Feat4EnvPool(
        str(DEFAULT_PACK),
        str(DEFAULT_DECKS),
        count,
        known_to_viewer=True,
        use_deck_summary=model.config.use_deck_summary,
        **RULES.pool_kwargs(),
    )
    schedule = [r for r in _schedule(len(pool.deck_ids), args.rounds, args.seed) if not r["new_seat"]]
    if len(schedule) != count:
        raise ValueError("expected 36 decks")
    pool.reset_slots([(i, r["d0"], r["d1"], r["seed"]) for i, r in enumerate(schedule)])
    active = list(range(count))
    sweep = defaultdict(Counter)
    diag = ChainDiagnostics()
    total = Counter()
    errors = []
    rng = torch.Generator().manual_seed(args.seed)
    for _ in range(4096):
        batch = pool.observe_and_legal_batch(active, limit=8192)
        if batch["errors"] or not all(batch["exhaustive"]):
            raise ValueError("nonexhaustive ballot")
        chosen = dict(zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True))
        total["forced"] += len(chosen)
        obs = batch["observation"]
        frames = batch["frame_offsets"]
        seq = batch["sequences"]
        offs = seq["offsets"]
        if len(batch["model_slots"]):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model.score_actions(
                    adapt_batch(obs, device="cuda", config=model.config), seq, frames, batch["masks"]
                )
                lp = scores.log_pi.float().cpu()
        for j, i in enumerate(batch["model_slots"].tolist()):
            lo, hi = map(int, frames[j : j + 2])
            pi = torch.log_softmax(lp[lo:hi], 0)
            paths = [seq["symbols"][int(offs[k]) : int(offs[k + 1])].tolist() for k in range(lo, hi)]
            total["decisions"] += 1
            if bool(obs["global"][j, CHAIN]):
                _counterfactual(pi, paths, sweep)
                act = sample_chain_action(
                    pi, paths, is_chain_window=True, epsilon_chain=eps, proposal_mode="response", generator=rng
                )
                diag.record(act)
                pick = act.index
            else:
                pick = int(torch.multinomial(pi.exp(), 1, generator=rng).item())
                diag.requests += 1
            chosen[i] = paths[pick]
        if set(chosen) != set(active):
            raise ValueError("missing active slot")
        winners, rejected = pool.step_resilient([(i, chosen[i]) for i in active])
        live = []
        for i, winner, err in zip(active, winners, rejected, strict=True):
            if err:
                errors.append(dict(seed=schedule[i]["seed"], error=str(err)))
            elif winner is None:
                live.append(i)
            else:
                total[f"winner_{winner}"] += 1
        active = live
        if not live:
            break
    if active or diag.requests != total["decisions"] or diag.windows != sweep["response_0"]["n_chain"]:
        raise ValueError("incomplete self-play")
    return dict(epsilon=eps, totals=total, errors=errors, observed=diag.metrics(), sweep=_finalize(sweep))


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--rounds", type=int, default=6)
    cli.add_argument("--seed", type=int, default=47581232)
    cli.add_argument("--eps", type=float, nargs="+", default=(0.03, 0.06, 0.10))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    ext = bridge(training=False)
    model = _load_model(ext, DEFAULT_PACK, DEFAULT_DECKS, DEFAULT_EMB, args.weights, torch.device("cuda"))
    results = []
    for eps in args.eps:
        row = _simulate(ext, model, args, eps)
        print(eps, row["totals"], row["observed"], len(row["errors"]), flush=True)
        results.append(row)
    report = dict(
        seed=args.seed,
        rounds=args.rounds,
        weights=str(args.weights),
        sha256=_hash(args.weights),
        rules=RULES.metadata(),
        pack=_hash(DEFAULT_PACK),
        dll=_hash(ext.__file__),
        precision="bf16",
        results=results,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    _main()
