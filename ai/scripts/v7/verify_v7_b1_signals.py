"""从 V5 冻结前缀重放 25 对战场与 R1 G2 S156，无需网络和训练。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4.diagnostics.chain_frames import action_names, split_paths
from tcg_ai.v4.training.runtime import ROOT, bridge, locked_asset_path

FIXTURES = ROOT / "ai/tests/v4/fixtures/v7_transitions.json"
WASTE = "forbidding-waste"


def _replay(pool, case, seed=None):
    a, b, original = case["setup"]
    pool.reset([(a, b, seed if seed is not None else original)], first_seat=case["first"])
    for i, wire in enumerate(case["history"]):
        if pool.step([(0, wire)]) != [None]:
            raise RuntimeError(f"提前终局，前缀第 {i} 步")


def _frame(pool, request):
    batch = pool.observe_and_legal_batch([0], limit=4096)
    assert not batch["errors"] and batch["trans_valid"].tolist() == [True]
    obs, seq = batch["observation"], batch["sequences"]
    assert obs["frames"][0, :2].tolist() == [0, request]
    names = action_names(obs, seq, pool.card_ids)
    feat = batch["transition_feat"]
    assert feat.shape == (len(names), 28) and np.isfinite(feat).all()
    return names, split_paths(seq), feat


def _yi(pool, case, seed, field):
    _replay(pool, case, seed)
    names, paths, features = _frame(pool, 13)
    plays = [i for i, n in enumerate(names) if n.startswith("Play ") and "riftbound:charm" in n]
    play = plays[0]
    for duplicate in plays[1:]:
        np.testing.assert_array_equal(features[play], features[duplicate])
    pool.step([(0, paths[play].tolist())])
    target = pool.observe_and_legal_batch([0], limit=4096)
    assert pool.observe()["frames"][0, 1] == 14 and target["forced_slots"].tolist() == [0]
    pool.step([(0, target["forced_paths"][0])])
    names, _, destinations = _frame(pool, 15)
    (site,) = [i for i, name in enumerate(names) if "riftbound:riven-deserter" in name and name.endswith(field)]
    return {"req13": features[play].tolist(), "req15": destinations[site].tolist()}


def _pairs(ext, pack, decks, cases):
    def make_pool(directory):
        return ext.Feat4EnvPool(str(pack), str(directory), 1, known_to_viewer=True, enable_transition=True)

    base = make_pool(decks)
    rows = []
    for field, seeds in cases["pairs"].items():
        with TemporaryDirectory() as directory:
            alternate = Path(directory)
            for path in decks.glob("*.json"):
                shutil.copyfile(path, alternate / path.name)
            deck = alternate / "manila-riven.json"
            raw = deck.read_text(encoding="utf8")
            assert raw.count(f"riftbound:{field}") == 1
            deck.write_text(raw.replace(f"riftbound:{field}", f"riftbound:{WASTE}"), encoding="utf8")
            waste = make_pool(alternate)
            for seed in seeds:
                normal = _yi(base, cases["yi"], seed, field)
                penalty = _yi(waste, cases["yi"], seed, WASTE)
                row = dict(seed=seed, field=field, normal=normal, waste=penalty)
                print(json.dumps(row))
                for req in ("req13", "req15"):
                    a, b = normal[req], penalty[req]
                    # 至少一路战斗。极值只统计真正发生战斗的分支。
                    assert min(a[14], b[14], a[25], b[25]) > 0
                    np.testing.assert_allclose([a[16] * 12, b[16] * 12], [1, -1], atol=1e-6)
                    assert a[9] < 0 == b[9] and b[6] < 0 == a[6], row
                    # 控区只保留有利极值。req13 有一条不触发战斗的备选分支。
                    assert a[17:19] == [0.0, 0.0], row
                    assert b[17:19] == [0.0 if req == "req13" else -0.5, 0.5], row
                rows.append(row)
    assert len(rows) == len({row["seed"] for row in rows}) == 25

    _replay(base, cases["s156"])
    names, _, features = _frame(base, 170)
    terminal = dict(zip(names, features.tolist(), strict=True))
    print(json.dumps({"R1_G2_S156": terminal}))
    assert base.observe()["global_player"][:, 1].tolist() == [7, 7]
    assert names[0] == "Pass" and len(names) > 1 and all(n.startswith("ResourceRecycle") for n in names[1:])
    assert np.all(features[:, 1] == 1) and np.all(features[:, 24] == 1)
    return {"pairs": rows, "s156": terminal}


def _cpu(ext, pack, decks, repeats, count):
    # 两池锁步，计时只包围原生批接口。对局推进、跨池比对、重置均在计时区间之外。
    pools = [
        ext.Feat4EnvPool(
            str(pack),
            str(decks),
            count,
            known_to_viewer=True,
            fold_equivalent_runes=True,
            payment_version=2,
            suppress_basic_runes=True,
            enable_transition=enabled,
        )
        for enabled in (False, True)
    ]
    slots = list(range(count))
    for pool in pools:
        pool.reset([(i % 36, (i * 7 + 1) % 36, 701000 + i) for i in slots], first_seat=0)
    durations = [[], []]
    eligible = total = paths = 0
    for step in range(4 + repeats):
        batches = [None, None]
        for index in (step % 2, 1 - step % 2):
            start = perf_counter_ns()
            batch = pools[index].observe_and_legal_batch(slots, limit=4096)
            elapsed = perf_counter_ns() - start
            batches[index] = batch
            if step >= 4:
                durations[index].append(elapsed / 1e6)
        off, on = batches
        assert not off["errors"] and not on["errors"], (off["errors"], on["errors"])
        assert "transition_feat" not in off and "trans_valid" not in off
        for key in ("model_slots", "forced_slots", "frame_offsets", "exhaustive"):
            np.testing.assert_array_equal(off[key], on[key])
        assert off["forced_paths"] == on["forced_paths"]
        for key in ("observation", "sequences", "masks"):
            assert off[key].keys() == on[key].keys()
            for name, tensor in off[key].items():
                np.testing.assert_array_equal(tensor, on[key][name])
        if step >= 4:
            eligible += int(on["trans_valid"].sum())
            total += len(on["model_slots"])
            paths += int(np.diff(on["frame_offsets"])[on["trans_valid"]].sum())
        actions = pools[0].tactical_actions(0.6, 0.02)
        winners = [pool.step(actions) for pool in pools]
        assert winners[0] == winners[1]
        resets = [
            (i, i % 36, (i + 1) % 36, 820000 + step * count + i) for i, w in enumerate(winners[0]) if w is not None
        ]
        if resets:
            for pool in pools:
                pool.reset_slots(resets, first_seat=0)
    assert eligible and paths
    off_ms, on_ms = map(median, durations)
    return dict(
        slots=count,
        repeats=repeats,
        rayon_threads=os.getenv("RAYON_NUM_THREADS", "auto"),
        eligible=eligible,
        model_frames=total,
        paths=paths,
        off_median_ms=off_ms,
        on_median_ms=on_ms,
        off_ms=durations[0],
        on_ms=durations[1],
    )


def main():
    """运行规则验真与可选 CPU 批测，输出完整候选向量与计时样本"""
    lock = json.loads((ROOT / "ai/configs/v7_stage0_lock.json").read_text(encoding="utf8"))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", type=Path, default=locked_asset_path(lock, "main_pack"))
    cli.add_argument("--decks", type=Path, default=ROOT / "tcg_database/games/riftbound/decks/tournament")
    cli.add_argument("--cpu-repeats", type=int, default=32)
    cli.add_argument("--cpu-slots", type=int, default=72)
    cli.add_argument("--out-json", type=Path)
    args = cli.parse_args()
    if not __debug__ or args.cpu_repeats < 0 or args.cpu_slots < 1:
        cli.error("验真需要启用断言，计时次数须非负")
    ext = bridge(training=False)
    cases = json.loads(FIXTURES.read_text(encoding="utf8"))
    report = _pairs(ext, args.pack, args.decks, cases)
    if args.cpu_repeats:
        report["cpu"] = _cpu(ext, args.pack, args.decks, args.cpu_repeats, args.cpu_slots)
        print(json.dumps(report["cpu"]))
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
