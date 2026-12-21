"""GPU BF16 下复现宽 Beam 首次失败，再复测四例赛点的 24 组搜索。"""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.common.assets import optional_default
from tcg_ai.common.inference.policy import _root_observation, evaluate_mcts_wave
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import OUT, env, frame, load_model, read_json
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import options, prepare

G0 = lib.ROOT / "target/v5-g0-impl"
MODEL = optional_default("relay_probe")
SEED = 100


def _dump(name, data):
    (G0 / name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")


def _observation(obs, row):
    # 与模型看到的同一帧对齐，消除拼包偏移，保留所有作用域及原始列。
    source = dict(obs, slot_ids=np.arange(len(obs["frames"])))
    view = _root_observation(source, row)
    hash_view = hashlib.sha256(view["abi"].encode())
    for name, table in sorted(view.items()):
        if name not in ("slot_ids", "abi"):
            hash_view.update(str((name, table.shape, table.dtype.str)).encode())
            hash_view.update(table.tobytes())
    return hash_view.hexdigest()


def _audit(search, wave, replies, seen, log):
    for i, (slot, leaf, kind, width, depth, world) in enumerate(wave["rows"]):
        if kind == "enumerate":
            continue
        paths = replies[i][4]
        if kind == "protected":
            a, b = wave["sequence_offsets"][i : i + 2]
            paths = [p.tolist() for p in split_paths(wave["sequences"])[a:b]]
        fingerprint = _observation(wave["observation"], i)
        delta = []
        for path, value in zip(paths, replies[i][3], strict=True):
            masks = search.prefix_masks(slot, leaf, [path[:k] for k in range(len(path))])
            key = fingerprint, slot, world, depth, tuple(map(tuple, path))
            native = masks["symbols"].tobytes(), masks["offsets"].tobytes()
            previous = seen.setdefault(key, (native, value, leaf))
            if previous[0] != native:
                raise ValueError("相同观测及完整路径的原生掩码出现差异，不能归因于数值精度")
            if previous[2] != leaf:
                delta.append(
                    dict(path=path, old_leaf=previous[2], old=previous[1], new=value, diff=abs(previous[1] - value))
                )
        log.append(
            dict(
                row=i,
                batch=len(wave["rows"]),
                world=world,
                depth=depth,
                leaf=leaf,
                width=width,
                kind=kind,
                view=fingerprint,
                paths=paths,
                scores=replies[i][3],
                repeated=delta,
            )
        )


@torch.inference_mode()
def _trial(ext, net, case, group, q, worlds, sims, stable):
    opts = options(group, sims, q=q)
    pool = env(ext, fold=opts["unified_fold"])
    prepare(pool, [case])
    obs, legal, names, _ = frame(pool)
    assert obs["frames"][0, 1] == case["request"]
    row = dict(id=case["id"], group=group, q=q, options=opts, stable_beam=stable, error=None)
    kinds = Counter()
    seen = {}
    log = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=worlds, seed=SEED, options=opts)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        while not search.is_done():
            wave = search.observe_leaves()
            if not wave["rows"] and search.is_done():
                break
            kinds.update(r[2] for r in wave["rows"])
            replies = evaluate_mcts_wave(net, search, wave, stable_beam=stable)
            _audit(search, wave, replies, seen, log)
            try:
                search.apply_leaf_evaluations(replies)
            except ValueError as exc:
                if str(exc) != "inconsistent joint score for admitted action":
                    raise
                row["error"] = str(exc)
                break
    if row["error"] is None:
        result = search.finish()[0]
        wire = result["best_action"]
        assert result["reached_target_sims"] and result["completed_sims"] == worlds * sims
        solved = [r["trace"][0]["wire"] for r in case["responses"] if r["status"] == "quiet"]
        row.update(
            sims=result["completed_sims"],
            best=names[legal.index(wire)],
            wire=wire,
            correct_first=wire in solved or wire == case["expected_wire_paths"][0],
            passed=wire[0][1] == 1,
        )
    torch.cuda.synchronize()
    deltas = [d["diff"] for event in log for d in event["repeated"]]
    row.update(
        kinds=dict(kinds),
        comparisons=len(deltas),
        max_diff=max(deltas, default=0),
        diagnostic_ms=(time.perf_counter() - start) * 1000,
    )
    print(case["id"], group, q, stable, row["error"], row.get("best"), row["comparisons"], row["max_diff"], flush=True)
    return row, log


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--sims", type=int, default=32)
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("需要支持 BF16 的本地 GPU")
    torch.set_num_threads(2)
    G0.mkdir(parents=True, exist_ok=True)
    ext = lib.local_bridge()
    net = load_model(ext, device="cuda")
    cases = read_json("task3_rescue.json")
    stem = f"a_bf16_{args.worlds}x{args.sims}"
    files = {
        "model": MODEL,
        "pack": lib.DEFAULT_PACK_PATH,
        "embeddings": lib.DEFAULT_EMB_PATH,
        "dll": Path(ext.__file__),
        "fixtures": OUT / "task3_rescue.json",
    }
    meta = dict(
        search_seed=SEED,
        worlds=args.worlds,
        sims_per_world=args.sims,
        precision="cuda_bf16_autocast",
        torch=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0),
        sha256={name: hashlib.sha256(file.read_bytes()).hexdigest() for name, file in files.items()},
    )
    assert meta["sha256"]["model"].startswith("b912a25d4a97")
    raw, events = _trial(ext, net, cases[0], "A", 0, args.worlds, args.sims, False)
    _dump(stem + "_control.json", dict(meta=meta, trial=raw, events=events))
    checks = []
    traces = []
    for case in cases:
        for group in ("A", "D2+"):
            for q in (0, 2, -6):
                row, events = _trial(ext, net, case, group, q, args.worlds, args.sims, True)
                checks.append(row)
                traces.append(dict(id=case["id"], group=group, q=q, events=events))
                _dump(stem + ".json", dict(meta=meta, trials=checks))
    _dump(stem + "_traces.json", traces)
    assert len(checks) == 24 and all(not r["error"] and r["max_diff"] <= 1e-5 for r in checks)
    assert sum(r["comparisons"] for r in checks) > 0


if __name__ == "__main__":
    _main()
