"""G0 单根原始记录的完整性检查和汇总"""

import csv
import json
from collections import defaultdict

import numpy as np

from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import OUT

PRIMARY = ("A", "A+L1", "G0-Full", "G0-Full+L1")
SUPPORT = ("G0-Lite", "G0-FastPass")


def _csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _stats(rows):
    n = len(rows)
    ms = [r["wall_ms"] for r in rows]
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])

    def total(key):
        return sum(r[key] for r in rows)

    def avg(key):
        return total(key) / n

    return {
        "track": rows[0]["track"],
        "group": rows[0]["group"],
        "n": n,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "max": max(ms),
        "wall_mean": avg("wall_ms"),
        "over_2s": total("wall_over_2s"),
        "over_rate": avg("wall_over_2s"),
        "full": total("reached_target_sims"),
        "full_rate": avg("reached_target_sims"),
        "mean_sims": avg("completed_sims"),
        "time_per_sim": total("wall_ms") / total("completed_sims"),
        "guarded": total("guarded"),
        "internal_timeout": total("timed_out"),
        "key_hits": total("previous") + total("same"),
        "rows": total("rows"),
        "hit_rate": (total("previous") + total("same")) / total("rows"),
        "previous": total("previous"),
        "same": total("same"),
        "bypass": total("bypass"),
        "cold": total("cold"),
        "waves": total("waves"),
        "skipped": total("skipped"),
        "forward_rows": total("forward_rows"),
        "beam_rows": total("beam_rows"),
        **{f"{name}_ms": sum(r["stages_ms"][name] for r in rows) / n for name in rows[0]["stages_ms"]},
        **{
            name: avg(name)
            for name in (
                "world_validate_us",
                "tree_advance_us",
                "fast_pass_us",
                "vote_us",
                "encode_us",
                "review_sims",
                "review_pairs",
                "fast_pass_steps",
            )
        },
    }


def _pairs(rows):
    pairs = defaultdict(dict)
    for r in rows:
        if r["group"] in PRIMARY:
            pairs[r["track"], r["group"].removesuffix("+L1"), r["id"]][r["group"].endswith("+L1")] = r
    out = []
    for (track, name, uid), paired in pairs.items():
        plain, cache = paired[False], paired[True]
        assert plain["opts"] == cache["opts"] and plain["root_hash"] == cache["root_hash"]
        out.append(
            {
                "track": track,
                "group": name,
                "id": uid,
                "delta_ms": cache["wall_ms"] - plain["wall_ms"],
                "delta_sims": cache["completed_sims"] - plain["completed_sims"],
                "same_choice": cache["best_wire"] == plain["best_wire"],
                "same_admission": cache["root_wire"] == plain["root_wire"],
                "same_votes": cache["root_wire"] == plain["root_wire"] and cache["visits"] == plain["visits"],
                "max_q_diff": float(max(np.abs(np.subtract(plain["q_means"], cache["q_means"])), default=0))
                if cache["root_wire"] == plain["root_wire"]
                else None,
            }
        )
    return out


def _paired_baselines(rows):
    # 只比较关闭缓存的 A，排除新增冷却策略和两处特意改变补位逻辑的宽根。
    previous = OUT / "timing_v1" / "taskC_runs.jsonl"
    if not previous.exists():
        return
    lines = previous.read_text(encoding="utf8").splitlines()
    out = []
    for i, (current, line) in enumerate(zip(rows, lines, strict=True)):
        before = json.loads(line)
        for key in ("id", "track", "group", "root_hash", "opts"):
            assert current[key] == before[key]
        if current["group"] != "A" or current["kind"] == "wide":
            continue
        out.append(
            {
                "ordinal": i + 1,
                "half": 1 if i < 120 else 2,
                "id": current["id"],
                "track": current["track"],
                "sims_v1": before["completed_sims"],
                "sims": current["completed_sims"],
                "wall_v1": before["wall_ms"],
                "wall": current["wall_ms"],
                "ratio_wall": current["wall_ms"] / before["wall_ms"],
                **{
                    f"ratio_{k}": current["stages_ms"][k] / before["stages_ms"][k]
                    for k in ("observe", "inference", "apply")
                },
            }
        )
    _csv("taskC_drift.csv", out)


def _shortfalls(rows):
    equal = {(r["id"], r["group"]): r for r in rows if r["track"] == "equal"}
    out = []
    for r in rows:
        if r["track"] != "clock" or r["reached_target_sims"]:
            continue
        other = equal[r["id"], r["group"]]
        assert r["root_hash"] == other["root_hash"]
        out.append(
            {
                "group": r["group"],
                "id": r["id"],
                "completed_sims": r["completed_sims"],
                "guarded": r["guarded"],
                "timed_out": r["timed_out"],
                "wall_ms": r["wall_ms"],
                "equal_wall_ms": other["wall_ms"],
                "waves": r["waves"],
                "equal_waves": other["waves"],
                "encode_ms": r["encode_us"] / 1000,
                "advance_ms": r["tree_advance_us"] / 1000,
                "worker_pass_ms": r["fast_pass_us"] / 1000,
                "vote_ms": r["vote_us"] / 1000,
                **{f"{k}_ms": v for k, v in r["stages_ms"].items()},
            }
        )
    if out:
        _csv("taskC_shortfalls.csv", out)


def _main():
    rows = [json.loads(line) for line in (OUT / "taskC_runs.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows) == len({(r["id"], r["group"], r["track"]) for r in rows}) == 216
    assert len({r["root_hash"] for r in rows if r["group"] == "A" and r["track"] == "clock"}) == 24
    stats = []
    for track in ("equal", "clock"):
        for name in PRIMARY + SUPPORT:
            batch = [r for r in rows if r["track"] == track and r["group"] == name]
            assert len(batch) == (24 if name in PRIMARY else 6)
            for r in batch:
                assert abs(sum(r["stages_ms"].values()) - r["wall_ms"]) < 1e-5
                assert r["opts"]["sims_per_world"] == 64 and r["worlds"] == 16
                assert r["completed_sims"] == sum(r["visits"])
                assert r["forward_rows"] + r["previous"] + r["same"] == r["rows"]
                assert r["cold"] + r["bypass"] <= r["forward_rows"]
                assert not r["cold"] or name.endswith("+L1")
                assert track == "clock" or r["completed_sims"] == 1024
            stats.append(_stats(batch))
    _csv("taskC_groups.csv", stats)
    _csv("taskC_pairs.csv", _pairs(rows))
    _paired_baselines(rows)
    _shortfalls(rows)
    _csv(
        "taskC_trials.csv",
        [
            {
                k: r[k]
                for k in (
                    "track",
                    "group",
                    "id",
                    "kind",
                    "seed",
                    "turn",
                    "request",
                    "legal",
                    "tokens",
                    "pages",
                    "completed_sims",
                    "reached_target_sims",
                    "wall_ms",
                    "wall_over_2s",
                    "guarded",
                    "timed_out",
                    "waves",
                    "rows",
                    "same",
                    "previous",
                    "bypass",
                    "cold",
                    "forward_rows",
                    "skipped",
                    "beam_rows",
                    "max_pages",
                    "max_tokens",
                    "fast_pass_steps",
                    "review_sims",
                    "review_pairs",
                    "reviewed",
                    "best",
                )
            }
            for r in rows
        ],
    )
    _csv(
        "taskC_fixtures.csv",
        [
            {
                k: r[k]
                for k in (
                    "track",
                    "group",
                    "id",
                    "seed",
                    "expected_steps",
                    "first_visited_worlds",
                    "first_hit",
                    "submitted",
                    "settled",
                    "settled_clean",
                    "settled_supported",
                    "reference_submitted",
                    "reference_settled",
                    "first_branch_settled",
                    "solved_worlds",
                    "solved_any",
                    "solved_chosen_branch",
                    "solved_exact_steps",
                    "solved_clean",
                    "solved_ordinary_support",
                    "solved_opponent_non_pass",
                    "solved_verified",
                    "verified",
                    "completed_sims",
                    "wall_ms",
                    "wall_over_2s",
                    "best",
                )
            }
            for r in rows
            if r["kind"] == "fixture"
        ],
    )
    (OUT / "taskC_summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    _main()
