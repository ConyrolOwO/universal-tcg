"""纯网回归。独立复原历史原生请求，标签只用于评分，比较逐步贪心与联合最大概率。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tcg_ai.common.evaluation.arena import _pick_step_greedy
from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_EMB, DEFAULT_PACK, _load_model
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_data import PREVIOUS, frame
from tcg_ai.games.riftbound.evaluation.diagnostics.g1_eval import REQUESTS, _pairs, _rank, _read, _safety
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import prepare
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_support import frames
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_arena import _hash


def _pool(ext, version, variant="base"):
    decks = DEFAULT_DECKS if variant == "base" else PREVIOUS / "decks" / variant
    return ext.Feat4EnvPool(
        str(DEFAULT_PACK),
        str(decks),
        1,
        known_to_viewer=True,
        use_deck_summary=True,
        fold_equivalent_runes=True,
        payment_version=version,
        suppress_basic_runes=False,
    )


def _lost_root(pool, source):
    """单独重放未经投影的原生动作，每个首招之后双方只让过。"""
    pool.diagnostic_rune_projection(False)
    prepare(pool, [source])
    root = frame(pool)
    outcome = pool.all_pass_outcomes_for_slots([0], 64)
    results = []
    for name, wire in zip(root.names, root.paths, strict=True):
        prepare(pool, [source])
        history = []
        for step in range(32):
            obs = frame(pool)
            who, req = map(int, obs.obs["frames"][0, :2])
            active = [n for n, p in zip(obs.names, obs.paths, strict=True) if p[0][1] not in (1, 18, 19)]
            i = obs.names.index("Pass") if step else obs.paths.index(wire)
            history.append(dict(actor=who, request=req, action=obs.names[i], active=active))
            winner = pool.step([(0, obs.paths[i])])[0]
            if winner is not None:
                break
        else:
            raise ValueError("nonterminal all-pass audit")
        results.append(dict(first=name, wire=wire, winner=winner, steps=history))
    return dict(provably_lost_public=bool(outcome["provably_lost_public"][0]), lines=results)


def _recover(pool, source, version):
    # 历史中可能有人手动产费。固定原生动作重放，到了评分根才切换 AI 投影。
    pool.diagnostic_rune_projection(False)
    prepare(pool, [source])
    pool.diagnostic_rune_projection(version == 2)


def _roots(ext, version):
    variants = {}
    rows = []
    for source in _read("relay_cases"):
        if not source["primary"]:
            continue
        v = source["variant"]
        if v not in variants:
            variants[v] = _pool(ext, version, v)
        pool = variants[v]
        _recover(pool, source, version)
        for step in source["trace"]:
            request = step["req"]
            if request in REQUESTS:
                current = frame(pool)
                if current.obs["frames"][0, :2].tolist() != [0, request]:
                    raise ValueError("wrong relay seat or request")
                rows.append(("relay", f"{source['seed']}-{v}-{request}", source["seed"], v, current, step["targets"]))
            if request == REQUESTS[-1]:
                break
            if pool.step([(0, step["targets"][0])])[0] is not None:
                raise ValueError("early terminal")
    pool = variants["base"]
    s156 = next(x for x in frames() if x["id"] == "R1_G2_S156")
    audit = _lost_root(pool, s156)
    for kind, suite in (("star", _read("task3_star")), ("rescue", _read("task3_rescue")), ("s156", [s156])):
        for item in suite:
            _recover(pool, item, version)
            current = frame(pool)
            if current.obs["frames"][0, :2].tolist() != [item["actor"], item["request"]]:
                raise ValueError("wrong safety seat or request")
            targets = item.get("expected_wire_paths", [])[:1] + [
                a["trace"][0]["wire"] for a in item.get("responses", []) if a["status"] == "quiet"
            ]
            rows.append((kind, item["id"], item["seed"], "base", current, targets))
    if len(rows) != 160:
        raise ValueError("missing original regression frames")
    return rows, audit


def _results(rows):
    return dict(
        relay={str(q): _pairs(rows, q) for q in REQUESTS},
        safety={kind: _safety(rows, kind) for kind in ("star", "rescue", "s156")},
        rows=rows,
    )


@torch.inference_mode()
def _follow_resource_prefix(ext, model, version):
    # 让同一策略走完独立基础资源操作。到首个其他行动或让出行动权为止。
    pool = _pool(ext, version)
    rows = []
    for item in _read("task3_star") + _read("task3_rescue"):
        pool.diagnostic_rune_projection(False)
        prepare(pool, [item])
        history = []
        for _ in range(48):
            cur = frame(pool)
            actor, req = map(int, cur.obs["frames"][0, :2])
            if actor != item["actor"]:
                break
            scores = model.score_actions(*cur.inputs(model))
            i = _pick_step_greedy(
                cur.seqs["symbols"], cur.seqs["offsets"], scores.log_p_t.float().numpy(), 0, len(cur.paths)
            )
            path = cur.paths[i]
            pool.diagnostic_rune_projection(True)
            masked = frame(pool)
            basic = path not in masked.paths
            compact = model.score_actions(*masked.inputs(model))
            j = _pick_step_greedy(
                masked.seqs["symbols"], masked.seqs["offsets"], compact.log_p_t.float().numpy(), 0, len(masked.paths)
            )
            pool.diagnostic_rune_projection(False)
            history.append(
                dict(
                    request=req,
                    raw=cur.names[i],
                    wire=path,
                    basic=basic,
                    filtered=masked.names[j],
                    projected_wire=masked.paths[j],
                )
            )
            if not basic or pool.step([(0, path)])[0] is not None:
                break
        else:
            raise ValueError("resource sequence above bound")
        rows.append(dict(id=item["id"], prefix=history))
    return rows


@torch.inference_mode()
def _score(model, roots):
    joint = []
    greedy = []
    for kind, ident, seed, variant, cur, targets in roots:
        scores = model.score_actions(*cur.inputs(model))
        lp = scores.log_pi.float().numpy()
        if not np.isclose(float(np.exp(lp).sum()), 1.0, atol=1e-5):
            raise ValueError("unfinished ballot")
        best = _pick_step_greedy(cur.seqs["symbols"], cur.seqs["offsets"], scores.log_p_t.float().numpy(), 0, len(lp))
        row = dict(kind=kind, id=ident, seed=seed, variant=variant, forced=len(lp) == 1, **_rank(cur, lp, targets))
        joint.append(row)
        greedy.append(
            dict(
                row,
                top=cur.names[best],
                wire=cur.paths[best],
                top_p=float(np.exp(lp[best])),
                passed=cur.paths[best][0][1] == 1,
                hit=cur.paths[best] in targets if targets else None,
            )
        )
    return dict(step_greedy=_results(greedy), joint=_results(joint))


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--version", type=int, choices=(0, 1, 2), default=2)
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(exist_ok=True, parents=True)
    ext = bridge(training=False)
    roots, audit = _roots(ext, args.version)
    meta = dict(
        payment_version=args.version,
        suppress_basic_runes=args.version == 2,
        fold_equivalent_runes=True,
        pack=_hash(DEFAULT_PACK),
        emb=_hash(DEFAULT_EMB),
        extension=_hash(ext.__file__),
        roots={f: _hash(PREVIOUS / f"{f}.json") for f in ("relay_cases", "task3_star", "task3_rescue")},
    )
    for w in args.weights:
        model = _load_model(ext, DEFAULT_PACK, DEFAULT_DECKS, DEFAULT_EMB, w, torch.device("cpu"))
        result = dict(
            **meta,
            weights=str(w),
            sha256=_hash(w),
            s156_control=audit,
            resource_prefix=_follow_resource_prefix(ext, model, args.version),
            **_score(model, roots),
        )
        path = args.out / f"{w.parent.name}_{w.stem}_v{args.version}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
        d = result["step_greedy"]
        print(
            path.name,
            [d["relay"][str(q)]["base_hits"] for q in REQUESTS],
            [d["relay"][str(q)]["preferred_base"] for q in REQUESTS],
            [(k, v["hits"], v["passed"]) for k, v in d["safety"].items()],
            flush=True,
        )


if __name__ == "__main__":
    _main()
