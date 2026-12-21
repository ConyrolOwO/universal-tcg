"""校验单根墙钟，分别生成 24 根基准、额外长局与逐波同步诊断表"""

import argparse
import csv
import json

import numpy as np

from tcg_ai.games.riftbound.evaluation.diagnostics.bundle_long import OUT as ROOT

_BASE = "G0-Full"
_L1 = _BASE + "+L1"


def _write(name, data):
    if data:
        with (OUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
            fields = list(dict.fromkeys(k for row in data for k in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)


def _summary(group, track, rows, cohort):
    times = [r["wall_ms"] for r in rows]
    p50, p95, p99 = np.percentile(times, [50, 95, 99])
    n = len(rows)

    def total(k):
        return sum(r[k] for r in rows)

    return {
        "cohort": cohort,
        "group": group,
        "track": track,
        "n": n,
        "p50": p50,
        "p95": p95,
        "p99": p99,
        "max": max(times),
        "mean": np.mean(times),
        "over": total("over_2s"),
        "over_rate": total("over_2s") / n,
        "full": total("reached_target_sims"),
        "full_rate": total("reached_target_sims") / n,
        "mean_sims": total("completed_sims") / n,
        "guarded": total("guarded"),
        "internal_timeout": total("timed_out"),
        "hits": total("previous") + total("same"),
        "hit_rate": (total("previous") + total("same")) / total("rows"),
        **{
            k: total(k)
            for k in (
                "rows",
                "waves",
                "skipped",
                "previous",
                "same",
                "forward_rows",
                "beam_rows",
                "cold",
                "bypass",
                "combined_reads",
                "input_uploads",
                "input_allocations",
            )
        },
        **{f"{k}_ms": sum(r["stages_ms"][k] for r in rows) / n for k in rows[0]["stages_ms"]},
        **{
            k.removesuffix("_us") + "_ms": total(k) / n / 1000
            for k in ("encode_us", "world_validate_us", "tree_advance_us", "fast_pass_us", "vote_us")
        },
    }


def _profile(rows):
    fields = ("pack_h2d_us", "encoder_us", "teacher_forcing_us", "combined_d2h_us", "beam_us", "host_us", "total_us")
    waves, summary = [], []
    for r in rows:
        assert r["completed_sims"] == 1024 and r["track"] == "equal"
        assert abs(sum(w["total_us"] for w in r["profile"]) / 1000 - r["stages_ms"]["inference"]) < 1e-4
        waves.extend(dict(id=r["id"], **w) for w in r["profile"])
        summary.append(
            {
                "id": r["id"],
                "kind": r["kind"],
                "wall_ms": r["wall_ms"],
                "waves": r["waves"],
                "skipped": r["skipped"],
                **{k.replace("_us", "_ms"): sum(w.get(k, 0) for w in r["profile"]) / 1000 for k in fields},
            }
        )
    _write("timing_profile.csv", summary)
    _write("timing_waves.csv", waves)


def _repeat_report(summary, paired, individual, check):
    by = {(r["track"], r["group"]): r for r in summary if r["cohort"] == "base"}
    clock = by["clock", _L1]
    no_slower = all(by[t, _L1][q] <= by[t, _BASE][q] for t in ("equal", "clock") for q in ("p50", "p95"))
    passed = no_slower and clock["over"] == 0 and clock["full"] >= 23
    lines = [
        "# 同配置完整复测",
        "",
        f"**{'PASS' if passed else 'FAIL'}**。Full+L1 硬限超时 {clock['over']}/24，满额 {clock['full']}/24。"
        f"两档 P50 和 P95 均不劣的条件{'成立' if no_slower else '未成立'}。"
        "本次复测保留全部根，独立于首次测量。",
        "",
        "|组别|预算|P50|P95|P99|最大|超 2 秒|满额|完成均值|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (budget, name), r in by.items():
        lines.append(
            f"|{name}|{budget}|{r['p50']:.2f}|{r['p95']:.2f}|{r['p99']:.2f}|{r['max']:.2f}|"
            f"{r['over']}/24|{r['full']}/24|{r['mean_sims']:.2f}|"
        )
    lines.extend(
        [
            "",
            "时间单位 ms。与基础版相同开关等量搜索比较，"
            f"{sum(r['same_action'] for r in check)}/52 首招相同，"
            f"{sum(r['same_votes'] for r in check)}/52 动作与三类访问全等，含长局。",
            f"复测内同根开关 L1 首招一致 {sum(r['same_action'] for r in paired if r['cohort'] == 'base')}/48。",
            "",
            "硬限未满、超时和额外两根长局全部列出。下表按互斥阶段拆账，收尾含投票、提交、同步与调度。",
            "",
            "|根|组别|预算|完成|墙钟|采样|观测|建键|重排|推理|推进|收尾|",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in individual:
        if r["kind"] != "long" and (r["track"] != "clock" or (r["completed_sims"] == 1024 and not r["over_2s"])):
            continue
        finish = r["finish_ms"] + r["submit_ms"] + r["other_ms"]
        lines.append(
            f"|{r['id']}|{r['group']}|{r['track']}|{r['completed_sims']}|{r['wall_ms']:.2f}|{r['init_ms']:.2f}|"
            f"{r['observe_ms']:.2f}|{r['key_ms']:.2f}|{r['compact_ms']:.2f}|{r['inference_ms']:.2f}|"
            f"{r['apply_ms']:.2f}|{finish:.2f}|"
        )
    lines.extend(
        [
            "",
            "另见[汇总](timing_summary.csv)、[配对](timing_pairs.csv)、[逐根](timing_trials.csv)、"
            "[独立同步诊断](timing_profile.csv)及[主报告](../../timing.md)。",
        ]
    )
    (OUT / "repeat.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def _main():
    data = [json.loads(s) for s in (OUT / "timing_runs.jsonl").read_text(encoding="utf8").splitlines()]
    by_key = {(r["id"], r["track"], r["group"]): r for r in data}
    assert len(data) == len(by_key) == 104
    summary, paired, individual = [], [], []
    for cohort, n in (("base", 24), ("long", 2)):
        section = [r for r in data if (r["kind"] == "long") == (cohort == "long")]
        assert len({r["root_hash"] for r in section}) == n
        for track in ("equal", "clock"):
            for group in (_BASE, _L1):
                rows = [r for r in section if r["group"] == group and r["track"] == track]
                assert len(rows) == n
                summary.append(_summary(group, track, rows, cohort))
                for r in rows:
                    assert r["worlds"] == 16 and r["opts"]["sims_per_world"] == 64
                    assert sum(map(sum, r["votes"].values())) == r["completed_sims"]
                    assert track == "clock" or r["completed_sims"] == 1024
                    individual.append(
                        {
                            **{
                                k: v
                                for k, v in r.items()
                                if k not in {"root_hash", "votes", "actions", "opts", "stages_ms", "best"}
                            },
                            **{k: sum(v) for k, v in r["votes"].items()},
                            **{k + "_ms": v for k, v in r["stages_ms"].items()},
                        }
                    )
                    if group == _L1:
                        base = by_key[r["id"], track, _BASE]
                        assert base["opts"] == r["opts"] and base["root_hash"] == r["root_hash"]
                        paired.append(
                            dict(
                                id=r["id"],
                                track=track,
                                cohort=cohort,
                                delta_ms=r["wall_ms"] - base["wall_ms"],
                                delta_sims=r["completed_sims"] - base["completed_sims"],
                                same_admission=r["actions"] == base["actions"],
                                same_action=r["best"] == base["best"],
                                same_votes=r["actions"] == base["actions"] and r["votes"] == base["votes"],
                            )
                        )
    _write("timing_summary.csv", summary)
    _write("timing_pairs.csv", paired)
    _write("timing_trials.csv", individual)
    (OUT / "timing_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    profiles = [json.loads(s) for s in (OUT / "timing_profile.jsonl").read_text(encoding="utf8").splitlines()]
    _profile(profiles)
    if OUT != ROOT:
        before = [json.loads(s) for s in (ROOT / "timing_runs.jsonl").read_text(encoding="utf8").splitlines()]
        check = []
        for a, b in zip(before, data, strict=True):
            assert all(a[k] == b[k] for k in ("id", "group", "track", "opts", "root_hash"))
            if a["track"] != "equal":
                continue
            check.append(
                dict(
                    id=a["id"],
                    group=a["group"],
                    same_action=a["best"] == b["best"],
                    same_votes=a["actions"] == b["actions"] and a["votes"] == b["votes"],
                    delta_ms=b["wall_ms"] - a["wall_ms"],
                    graph_replays=b["graph_replays"],
                    graph_fallback=b["graph_fallback"],
                )
            )
        _write("timing_graph_check.csv", check)
        if OUT.name == "repeat":
            _repeat_report(summary, paired, individual, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", action="store_true")
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    OUT = ROOT / "ordered" if args.ordered else ROOT / "graphs" if args.graphs else ROOT
    if args.repeat:
        OUT = OUT / "repeat"
    _main()
