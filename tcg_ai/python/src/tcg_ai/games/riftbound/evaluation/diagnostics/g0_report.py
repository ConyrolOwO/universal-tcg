"""从 G0 已结束的独立搜索记录汇总响应、连续步骤和根投票。"""

import csv
import json
from collections import Counter, defaultdict
from statistics import mean, median

from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import OUT
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_matrix import ABLATIONS, MAIN


def _load(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf8"))


def _rows(name):
    return [json.loads(line) for line in (OUT / f"{name}.jsonl").read_text(encoding="utf8").splitlines()]


def _save(name, records):
    with (OUT / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def _check(rows):
    assert len(rows) == len({(r["seed"], r["variant"]) for r in rows}) == 58
    for r in rows:
        assert r["worlds"] == 16 and r["payment_version"] == 0
        assert sum(x["visits"] for x in r["tally"]) == r["completed_sims"]
        if r["track"] != "wall":
            assert r["completed_sims"] == r["opts"]["sims_per_world"] * 16
        else:
            assert r["bench"]["batch"] == 1
        assert r["verified_worlds"] <= r["supported_worlds"] <= r["settled_worlds"]
        assert r["resolved"] == (r["settled_worlds"] > 0)
        assert all(len(r[s]) == 4 for s in ("submitted", "returned"))
        assert not r["reviewed"] or r["review_pairs"] >= 2 * 16


def _group(key, rows):
    _check(rows)
    track, req, group = key
    base = dict(track=track, req=req, group=group, roots=len(rows))
    for k in (
        "visited",
        "claimed",
        "charm_visited",
        "destination",
        "combat",
        "resolved",
        "old_chosen",
        "chosen",
        "reviewed",
    ):
        base[k] = sum(r[k] for r in rows)
    for k in ("supported_worlds", "verified_worlds", "settled_worlds"):
        base[k.replace("worlds", "roots")] = sum(r[k] > 0 for r in rows)
        base[k] = sum(r[k] for r in rows)
    for k in ("submitted", "returned"):
        for i in range(4):
            base[f"{k}_{i + 1}"] = sum(r[k][i] for r in rows)
    a = [r["account"]["evaluations"] for r in rows]
    wall = [r["bench"]["wall_ms"] for r in rows] if track == "wall" else []
    base.update(
        changed_vote=sum(any(v["chosen"] and not v["original"] for v in r["tally"]) for r in rows),
        review_new_hit=sum(r["chosen"] and not r["old_chosen"] for r in rows),
        review_lost_hit=sum(not r["chosen"] and r["old_chosen"] for r in rows),
        review_attempts=sum(len(r["verified"]) for r in rows),
        review_unchanged=sum(int(same) for r in rows for _, _, same in r["verified"]),
        visits_mean=mean(r["completed_sims"] for r in rows),
        visits_full=sum(r["completed_sims"] == 1024 for r in rows),
        rows_mean=mean(a),
        rows_median=median(a),
        rows_per_128=128 * sum(a) / sum(r["completed_sims"] for r in rows),
        pass_steps=sum(r["fast_pass_steps"] for r in rows),
        stage_sims=sum(r["review_sims"] for r in rows),
        paired_sims=sum(r["review_pairs"] for r in rows),
        ms_median=median(wall) if wall else None,
        ms_max=max(wall, default=None),
        late=sum(t > 2000 for t in wall) if wall else None,
    )
    return base


def _pairs(key, rows):
    out = []
    normal = {r["seed"]: r for r in rows if r["primary"] and r["variant"] == "base"}
    waste = {r["seed"]: r for r in rows if r["variant"] != "base"}
    assert len(normal) == 25 and normal.keys() == waste.keys()
    for seed, n in normal.items():
        w = waste[seed]
        assert n["search_seed"] == w["search_seed"]
        row = dict(track=key[0], req=key[1], group=key[2], seed=seed, field=n["field"])
        for side, r in (("normal", n), ("waste", w)):
            for k in (
                "visited",
                "charm_visited",
                "resolved",
                "supported_worlds",
                "verified_worlds",
                "chosen",
                "old_chosen",
                "best_name",
            ):
                row[side + "_" + k] = r[k]
        out.append(row)
    return out


def _safety(rows):
    index = {(r["track"], r["group"], r["id"]): r for r in rows}
    assert len(index) == len(rows)
    output = []
    for r in rows:
        a = index[r["track"], "A" + ("+L1" if r["group"].endswith("+L1") else ""), r["id"]]
        entry = {
            k: r[k]
            for k in (
                "track",
                "kind",
                "id",
                "group",
                "positive",
                "best",
                "passed",
                "correct_first",
                "recycle",
                "completed_sims",
                "fast_pass_steps",
                "review_sims",
                "review_pairs",
            )
        }
        entry.update(
            new_pass=r["passed"] and not a["passed"],
            lost_hit=bool(a["correct_first"] and not r["correct_first"]),
            new_hit=bool(r["correct_first"] and not a["correct_first"]),
            same=r["wire"] == a["wire"],
            wall_ms=r["bench"]["wall_ms"],
        )
        output.append(entry)
    for track in ("deep", "wall"):
        for g in MAIN + (("A+L1", "G0-Full+L1") if track == "wall" else ()):
            block = [r for r in rows if r["group"] == g and r["track"] == track]
            assert Counter(r["kind"] for r in block) == {"star": 5, "rescue": 4, "s156": 1}
            assert sum(r["positive"] for r in block) == 7
    return output


def _main():
    meta = _load("taskC_meta")
    sha = _load("relay_meta")["sha"]
    assert sha == _load("safety_meta")["sha"] == _load("p6_relay_meta")["sha"]
    for a, b in (("model", "model_sha"), ("dll", "dll_sha"), ("pack", "pack_sha"), ("emb", "embedding_sha")):
        assert sha[a] == meta[b]
    assert _load("a_config")["dll_sha256"].lower() == sha["dll"]
    bf = _load("a_bf16_4x32")
    assert bf["meta"]["sha256"]["dll"] == sha["dll"] and len(bf["trials"]) == 24
    assert all(not r["error"] and r["max_diff"] <= 1e-5 for r in bf["trials"])
    by = defaultdict(list)
    for r in _rows("relay") + _rows("p6_relay"):
        by[r["track"], r["req"], r["group"]].append(r)
    groups = []
    pairs = []
    for track, req in (("fixed", 7), ("fixed", 13), ("deep", 7), ("wall", 7)):
        labels = MAIN
        if track == "fixed":
            labels = ("P6", *labels)
        if req == 7 and track != "wall":
            labels = (*labels, *ABLATIONS)
        for label in labels:
            key = (track, req, label)
            groups.append(_group(key, by[key]))
            pairs.extend(_pairs(key, by[key]))
    assert len(groups) == len(by)
    safe = _safety(_rows("safety"))
    _save("relay_groups", groups)
    _save("relay_pairs", pairs)
    _save("safety", safe)
    summary = dict(
        assets=sha,
        relay=groups,
        safety=safe,
        bf16_comparisons=sum(r["comparisons"] for r in bf["trials"]),
        max_drift=max(r["max_diff"] for r in bf["trials"]),
        terminal=_load("terminal")["summary"],
    )
    (OUT / "g0_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(len(groups), "groups", len(pairs), "paired cases", len(safe), "safety rows")


if __name__ == "__main__":
    _main()
