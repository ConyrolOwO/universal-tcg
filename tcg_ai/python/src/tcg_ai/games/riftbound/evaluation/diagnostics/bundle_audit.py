"""合并 G0 与 G1 已完成的测量。只读实验记录，核查分账、配对与导出。"""

import csv
import hashlib
import json
import math
from collections import Counter
from itertools import product

from tcg_ai.common.assets import REPO_ROOT

OUT = REPO_ROOT / "target/v5-g0-g1-bundle"


def _load(stem):
    return json.loads((OUT / f"{stem}.json").read_text(encoding="utf8"))


def _csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as dst:
        table = csv.DictWriter(dst, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def _groups(stem, expected):
    rows = [json.loads(line) for line in (OUT / f"{stem}.jsonl").read_text(encoding="utf8").splitlines()]
    for name in sorted({r["group"] for r in rows}):
        group = [r for r in rows if r["group"] == name]
        assert len(group) == expected
        for r in group:
            amounts = [sum(x.get(k, 0) for x in r["tally"]) for k in ("visits", "probe", "review")]
            assert sum(amounts) == r["completed_sims"] and min(amounts) >= 0
            r["split"] = amounts
        yield name, group


def search():
    relay = []
    for stem in ("official_fixed_relay", "official_deep_relay", "wall_relay"):
        for group, sub in _groups(stem, 58):
            assert len({(r["seed"], r["variant"]) for r in sub}) == 58
            amounts = list(zip(*(r["split"] for r in sub), strict=True))
            wall = [r["bench"]["wall_ms"] for r in sub] if stem == "wall_relay" else []
            relay.append(
                dict(
                    stem=stem,
                    group=group,
                    n=len(sub),
                    **{
                        k: sum(r[k] for r in sub)
                        for k in ("claimed", "charm_visited", "resolved", "chosen", "completed_sims")
                    },
                    ordinary=sum(amounts[0]),
                    probe=sum(amounts[1]),
                    paired=sum(amounts[2]),
                    verified_roots=sum(r["verified_worlds"] > 0 for r in sub),
                    vote_changes=sum(r["old_vote"] != r["best_name"] for r in sub),
                    filled=sum(r["completed_sims"] == r["worlds"] * r["opts"]["sims_per_world"] for r in sub),
                    over=sum(x > 2000 for x in wall) if wall else None,
                    maximum=max(wall, default=None),
                )
            )
    safety = []
    for stem in ("equal_safety", "clock_safety"):
        for group, sub in _groups(stem, 10):
            assert len({r["id"] for r in sub}) == 10
            (s156,) = [r for r in sub if r["kind"] == "s156"]
            safety.append(
                dict(
                    stem=stem,
                    group=group,
                    passed=sum(r["passed"] for r in sub),
                    star=sum(bool(r["correct_first"]) for r in sub if r["kind"] == "star" and r["positive"]),
                    rescue=sum(bool(r["correct_first"]) for r in sub if r["kind"] == "rescue"),
                    recycle=s156["recycle"],
                    sims=s156["completed_sims"],
                    over=sum(r["bench"]["wall_ms"] > 2000 for r in sub) if stem == "clock_safety" else None,
                )
            )
    reviews = []
    for stem in ("tree_reviews", "tree_reviews_long"):
        for f in _load(stem):
            assert {r["world"] for r in f["reviews"]} == set(range(16))
            counts = Counter(r["verdict"] for r in f["reviews"])
            counters = [r for r in f["reviews"] if r["counter"] is not None]
            verbs = Counter(v for r in counters for p, v, _ in r["path"] if p == r["counter"])
            reviews.append(
                dict(
                    source=stem,
                    id=f["id"],
                    proposed=len(f["reviews"]),
                    counter=len(counters),
                    plays=verbs[5],
                    taps=verbs[18],
                    limited=sum(r["reason"] == "limit" for r in counters),
                    **{k: counts[k] for k in ("plan_hit", "adapted_hit", "interrupted", "unresolved", "non_target")},
                    new_hits=f["new_hits"],
                )
            )
    _csv("relay_summary.csv", relay)
    _csv("response_summary.csv", reviews)
    _csv("safety_summary.csv", safety)
    beam = _load("a_bf16_4x32")["trials"]
    assert (
        len(beam) == 24
        and _load("a_bf16_4x32_control")["trial"]["error"] == "inconsistent joint score for admitted action"
    )
    return dict(
        relay=relay,
        safety=safety,
        reviews=reviews,
        terminal=_load("official_terminal")["summary"],
        beam={
            "trials": len(beam),
            "errors": sum(r["error"] is not None for r in beam),
            "comparisons": sum(r["comparisons"] for r in beam),
            "max": max(r["max_diff"] for r in beam),
            "passes": sum(r["passed"] for r in beam),
        },
    )


def matched_combat():
    """同场同分同人数同修正的异号组合。每次把涉及的整族同时留出，避免跨折分数不可比。"""
    import numpy as np

    from tcg_ai.games.riftbound.evaluation.diagnostics.g1_holdout import _fit

    rows = _load("g1_holdout/manifest")
    z = np.load(OUT / "g1_holdout/stop.npy", allow_pickle=False).astype(np.float64)
    y = np.array([[int(r["labels"]["combat"] == 3)] for r in rows])

    def key(r):
        return (r["battlefield"], r["scores"], r["spec"]["count"], r["spec"]["bonus"])

    results = []
    for i, neg in enumerate(rows):
        for j, pos in enumerate(rows):
            if y[i, 0] or not y[j, 0] or key(neg) != key(pos):
                continue
            held = {neg["family"], pos["family"]}
            train = np.array([r["family"] not in held for r in rows])
            a, b = _fit(z, y, train, [i, j]).ravel()
            results.append(
                dict(
                    negative=i,
                    positive=j,
                    held="+".join(sorted(held)),
                    bonus=neg["spec"]["bonus"],
                    count=neg["spec"]["count"],
                    negative_score=a,
                    positive_score=b,
                    delta=b - a,
                )
            )
    _csv("g1_holdout/matched.csv", results)
    return dict(
        comparisons=len(results),
        unique=len({x[k] for x in results for k in ("negative", "positive")}),
        correct=sum(int(x["delta"] > 1e-9) for x in results),
        ties=sum(int(abs(x["delta"]) <= 1e-9) for x in results),
    )


def training():
    from tcg_ai.games.riftbound.evaluation.diagnostics.g1_train import _interval

    inputs = _load("ablation/inputs")
    assert hashlib.sha256((OUT / "q_pairs.json").read_bytes()).hexdigest() == inputs["q_sha"]
    for r in _load("q_pairs")["cases"]:
        _interval(r)
        for bad in ({"left": r["right"], "right": r["left"]}, {"worlds": r["worlds"][::-1]}):
            try:
                _interval({**r, **bad})
            except ValueError as exc:
                if "sampled outcomes" not in str(exc):
                    raise
            else:
                raise AssertionError("reversed Q action or world order accepted")
    base = _load("pure_baseline")
    table = []
    samples = None
    for mode, scope, deck in product(("none", "F", "Q", "FQ"), ("probe", "decoder", "partial"), (0, 1)):
        key = f"{mode}_{scope}_deck{deck}"
        r = _load("ablation/" + key)
        assert [r["mode"], r["scope"], int(r["deck"])] == [mode, scope, deck]
        assert not r["residual_keys"] and r["seed"] == 4107
        assert len(r["steps"]) == 3 and r["updates"] == (0 if scope == "probe" and mode == "none" else 3)
        assert (
            hashlib.sha256((OUT / "ablation" / (key + ".inference.safetensors")).read_bytes()).hexdigest()
            == r["sha256"]
        )
        s = [(x["f_rows"], x["q_roots"]) for x in r["steps"]]
        if samples is None:
            samples = s
        assert samples == s and all(math.isfinite(v) for x in r["steps"] for v in x["loss"].values())
        gradients = r["steps"][0]["gradient"]
        for head in ("F", "Q"):
            assert (head in gradients) == (head in mode)
            if head in mode:
                expected = set() if scope == "probe" else {"decoder"}
                if scope == "partial":
                    expected.add("encoder")
                    if deck:
                        expected.add("gate")
                assert set(gradients[head]) == expected and all(v > 0 for v in gradients[head].values())
        m = r["metrics"]
        h = m["holdout"]["stop"]
        p = m["pure"]
        relay = p["relay"]
        assert m["mcts"]["sims"] == 4 and h["n"] == 96 and len(p["rows"]) == 160
        if scope == "probe":
            assert p["rows"] == base["rows"]
        (s156,) = [x for x in p["rows"] if x["kind"] == "s156"]
        table.append(
            dict(
                key=key,
                updates=r["updates"],
                gate=r["gate"],
                aux_keys=r["residual_keys"],
                **{
                    f"{k}_{block}": gradients.get(k, {}).get(block)
                    for k in ("F", "Q")
                    for block in ("decoder", "encoder", "gate")
                },
                **{f"{k}_{i}": x["loss"].get(k) for i, x in enumerate(r["steps"]) for k in ("BC", "F", "Q")},
                combat=h["combat"],
                joint=h["joint"],
                pairs=h["pair_rank"],
                star=p["safety"]["star"]["hits"],
                rescue=p["safety"]["rescue"]["hits"],
                s156_pass=s156["pass_p"],
                submit=m["mcts"]["selected"],
                **{
                    f"r{req}_{k}": relay[req][k]
                    for req in ("7", "13", "15")
                    for k in ("base_hits", "waste_hits", "mean_base", "mean_waste")
                },
            )
        )
    _csv("ablation/audit.csv", table)
    return table


def main():
    """对完整 24 组、独立安全集和计时复测生成索引，不混用试跑数据。"""
    stats = search()
    stats["timing"] = {}
    for name in ("", "graphs", "ordered", "ordered/repeat"):
        with (OUT / name / "timing_summary.csv").open(encoding="utf-8-sig") as src:
            rows = list(csv.DictReader(src))
        assert len(rows) == 8
        stats["timing"][name or "eager"] = rows
    stats["ablation"] = training()
    stats["holdout"] = {
        k: {a: v for a, v in row.items() if a != "predictions"}
        for k, row in _load("g1_holdout/baseline").items()
        if "predictions" in row
    }
    stats["collector"] = _load("consequence")["chain"]["summary"]
    stats["matched"] = matched_combat()
    stats["assets"] = _load("g1_holdout/baseline")["assets"]
    (OUT / "summary.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
