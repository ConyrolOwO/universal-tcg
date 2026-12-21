"""在硬限未满的根上以等量预算拆分逐波推理成本，独立保留同步诊断结果"""

import argparse
import csv
import json
import os
from collections import Counter
from unittest.mock import patch

import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.g0_cache as cache
import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_bench import _metadata, _run
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import OUT, environment, positions
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import load_model, read_json

_GROUP = "G0-Full+L1"
_FIELDS = ("pack_h2d_us", "encoder_us", "beam_us", "teacher_forcing_us")
_TIMES = (*_FIELDS, "host_sync_us", "forward_us", "key_us", "compact_us")


def _profile(ext, model, case, meta, original):
    pool = environment(ext, case, True)
    waves = []
    evaluate = cache.WaveCache.evaluate
    forward = cache.evaluate_mcts_wave
    timings = {}

    def timed_forward(*args, **kwargs):
        return forward(*args, **kwargs, timings=timings)

    def timed_wave(self, model, search, wave):
        timings.clear()
        before = (self.forward_ns, self.key_ns, self.compact_ns, self.same, self.previous, self.bypass, self.cold)
        replies = evaluate(self, model, search, wave)
        forward_us = (self.forward_ns - before[0]) / 1000
        host_us = forward_us - sum(timings.values())
        assert host_us >= 0 and timings.keys() <= set(_FIELDS)
        counts = Counter(r[2] for r in wave["rows"])
        hits = self.same + self.previous - before[3] - before[4]
        rows = len(wave["rows"])
        waves.append(
            dict(
                id=case["id"],
                wave=self.waves,
                kind=next(iter(counts)) if len(counts) == 1 else "mixed",
                rows=rows,
                enumerate_rows=counts["enumerate"],
                beam_rows=counts["beam"],
                protected_rows=counts["protected"],
                has_protected_offsets=bool(wave["protected_offsets"][-1]),
                forward_rows=rows - hits,
                skipped=hits == rows,
                bypass=self.bypass - before[5],
                cold=self.cold - before[6],
                key_us=(self.key_ns - before[1]) / 1000,
                compact_us=(self.compact_ns - before[2]) / 1000,
                forward_us=forward_us,
                host_sync_us=host_us,
                **{k: timings.get(k, 0) for k in _FIELDS},
            )
        )
        return replies

    with (
        patch.object(cache.WaveCache, "evaluate", timed_wave),
        patch.object(cache, "evaluate_mcts_wave", timed_forward),
    ):
        result = _run(ext, model, pool, case, _GROUP, 200_000, meta)
    assert result["root_hash"] == original["root_hash"] and result["opts"] == original["opts"]
    assert result["worlds"] == 16 and result["completed_sims"] == 1024 and len(waves) == result["waves"]
    for key in ("rows", "forward_rows", "beam_rows", "bypass", "cold", "skipped"):
        assert sum(w[key] for w in waves) == result[key]
    for key, name in (("forward_us", "inference"), ("key_us", "key"), ("compact_us", "compact")):
        assert abs(sum(w[key] for w in waves) / 1000 - result["stages_ms"][name]) < 1e-5
    summary = {
        "id": case["id"],
        "root_hash": result["root_hash"],
        "opts": result["opts"],
        "completed_sims": result["completed_sims"],
        "clock_completed_sims": case["clock_completed_sims"],
        "profile_wall_ms": result["wall_ms"],
        "reference_wall_ms": original["wall_ms"],
        "reference_inference_ms": original["stages_ms"]["inference"],
        "same_action": original["best_wire"] == result["best_wire"],
        "same_visits": original["root_wire"] == result["root_wire"] and original["visits"] == result["visits"],
        "stages_ms": result["stages_ms"],
        "totals": _totals(waves),
    }
    return summary, waves


def _totals(rows):
    out = {k: sum(w[k] for w in rows) for k in (*_TIMES, "rows", "forward_rows", "skipped", "cold", "bypass")}
    out["waves"] = len(rows)
    out["forward_waves"] = len(rows) - out["skipped"]
    out["mean_forward_us"] = out["forward_us"] / max(1, out["forward_waves"])
    return out


def _write(meta, roots, waves):
    kinds = sorted({w["kind"] for w in waves})
    by_kind = {kind: _totals([w for w in waves if w["kind"] == kind]) for kind in kinds}
    report = dict(meta=meta, roots=roots, by_kind=by_kind, totals=_totals(waves), synchronized=True)
    with (OUT / "taskC_profile.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(waves[0]) if waves else ["id", "kind"])
        writer.writeheader()
        writer.writerows(waves)
    (OUT / "taskC_profile.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    lines = [
        "# G0-Full+L1 未满根逐波诊断",
        "",
        f"按[原始记录](taskC_runs.jsonl)选出 2 秒未满的 {len(roots)} 根，另以 16×64 等量、相同资产和 BF16 复跑。"
        "每次分段记录额外同步 CUDA，影响流水重叠，下表不可替代原始墙钟。"
        "原等量和诊断耗时的差额还受机器波动影响，不能直接认作同步开销。",
        "",
        "[逐波 CSV](taskC_profile.csv) 和 [分组 JSON](taskC_profile.json) 以微秒计，下表均为累计毫秒。"
        "波类型按原始请求区分，混合波单列。全命中波保留零推理耗时。"
        "打包含适配与主机到设备拷贝，Beam 含原生前缀掩码查询。"
        "主机余项为完整推理减去四个分项，含未归项同步、回传与计时包装。分项内已有同步等待，余项不等于总同步成本。",
        "",
        "| 起点或波类 | 实推波 / 总波 | 打包 | 编码 | Beam | 教师强制 | 主机余项 | 推理合计 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = [(r["id"], r["totals"]) for r in roots] + list(by_kind.items()) + [("合计", report["totals"])]
    for label, row in groups:
        ms = " | ".join(f"{row[k] / 1000:.2f}" for k in (*_FIELDS, "host_sync_us", "forward_us"))
        lines.append(f"| {label} | {row['forward_waves']} / {row['waves']} | {ms} |")
    lines.extend(
        [
            "",
            "| 根 | 原硬限完成 | 原等量墙钟 | 同步诊断墙钟 | 同首招 | 同访问 |",
            "|---|---:|---:|---:|---|---|",
        ]
    )
    for r in roots:
        lines.append(
            f"| {r['id']} | {r['clock_completed_sims']} | {r['reference_wall_ms']:.2f} | "
            f"{r['profile_wall_ms']:.2f} | {r['same_action']} | {r['same_visits']} |"
        )
    lines.extend(
        [
            "",
            "运行 `& $py -B -m tcg_ai.games.riftbound.evaluation.diagnostics.g0_profile --gpu`。",
        ]
    )
    (OUT / "taskC_profile.md").write_text("\n".join(lines) + "\n", encoding="utf8")


@torch.inference_mode()
def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, action="store_true")
    parser.parse_args()
    recorded = json.loads((OUT / "taskC_meta.json").read_text(encoding="utf8"))
    os.environ["RAYON_NUM_THREADS"] = recorded["rayon"]
    torch.set_num_threads(recorded["threads"])
    ext = local.local_bridge()
    cases = {case["id"]: case for case in positions()}
    meta = _metadata(ext, True, [cases[i] for i in recorded["ids"]])
    assert meta == recorded and torch.cuda.is_bf16_supported()
    data = [json.loads(s) for s in (OUT / "taskC_runs.jsonl").read_text(encoding="utf8").splitlines()]
    rows = [r for r in data if r["group"] == _GROUP]
    missed = [r for r in rows if r["track"] == "clock" and not r["reached_target_sims"]]
    equal = {r["id"]: r for r in rows if r["track"] == "equal"}
    assert len(data) == 216 and len(equal) == 24 and len(missed) == len({r["id"] for r in missed})
    model = load_model(ext, device="cuda")
    warm = dict(read_json("relay_cases.json")[-1], id="warm", kind="warm", req=7)
    _run(ext, model, environment(ext, warm, True), warm, _GROUP, 200_000, meta, sims=8)
    roots, waves = [], []
    for r in missed:
        case = dict(cases[r["id"]], clock_completed_sims=r["completed_sims"])
        root, batch = _profile(ext, model, case, meta, equal[r["id"]])
        roots.append(root)
        waves.extend(batch)
        print(case["id"], len(batch), root["profile_wall_ms"], flush=True)
    _write(meta, roots, waves)


if __name__ == "__main__":
    _main()
