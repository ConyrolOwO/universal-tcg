"""在本地固定原生局面上测量冻结模型不同 rollout 路径的 CUDA Events 与同步墙钟。"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from functools import partial

import numpy as np
import torch

from tcg_ai.common.feat4 import adapt_batch
from tcg_ai.common.features.actions import ActionBatch
from tcg_ai.common.models.decoder import beam_search
from tcg_ai.common.training.rollout.trajectory import merge_observations, merge_paths, pack_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.l1_local import frozen_model, local_bridge, save_result, world_pool


def _capture(pool, count, seed, limit):
    decks = len(pool.deck_ids)
    pool.reset_slots([(i, i % decks, (i * 7 + 1) % decks, seed + i) for i in range(count)])
    captured = {}
    terminal, wide = [], []
    pending = set(range(count))
    for step in range(500):
        commands = []
        for slot in sorted(pending):
            teacher = pool.tactical_actions_for_slots([slot], temperature=0.0, epsilon=0.0)
            if step >= (slot % 4) * 20 + 5:
                raw = pool.observe_and_legal_batch([slot], limit=limit)
                if raw["errors"]:
                    raise RuntimeError(raw["errors"])
                if len(raw["model_slots"]) and raw["exhaustive"][0]:
                    path = teacher[0][1]
                    masks = pool.prefix_masks([(slot, path[:i]) for i in range(len(path))])
                    captured[slot] = (raw["observation"], raw["sequences"], raw["masks"], path, masks, slot, step)
                    continue
                if len(raw["model_slots"]):
                    wide.append([slot, step])
            commands.extend(teacher)
        pending.difference_update(captured)
        if not pending:
            break
        winners, errors = pool.step_resilient(commands)
        for (slot, _), winner, err in zip(commands, winners, errors, strict=True):
            if err is not None:
                raise RuntimeError(err)
            if winner is not None:
                terminal.append(slot)
                pending.remove(slot)
        if not pending:
            break
    return [captured[i] for i in sorted(captured)], {
        "finished_before_sample": terminal,
        "over_limit": wide,
        "still_pending": sorted(pending),
    }


def _measure(function, repeats):
    function()
    torch.cuda.synchronize()
    samples, wall = [], []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start = time.perf_counter()
        begin.record()
        function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        wall.append((time.perf_counter() - start) * 1000)
    return {"event_ms": samples, "wall_ms": wall}


def _stats(results):
    event = np.asarray([x["event_ms"] for x in results])
    wall = np.asarray([x["wall_ms"] for x in results])
    return {
        "event_ms_per_sweep": float(np.median(event.sum(axis=0))),
        "wall_ms_per_sweep": float(np.median(wall.sum(axis=0))),
        "event_ms_batch_p50": float(np.median(event)),
        "event_ms_batch_p95": float(np.quantile(event, 0.95)),
    }


def _score(model, encoded, action):
    logits = model.decoder(encoded.h, encoded.valid, None if action.aligned else action.frames, action.targets)
    return model.decoder._scores(logits, action, len(encoded.valid)).log_pi


def _parts(model, pool, rows, repeats, beam_width, do_beam):
    obs, seq, masks, selected, sel_masks, slots, _ = zip(*rows, strict=True)
    world = adapt_batch(merge_observations(list(obs)), device="cuda", config=model.config)
    encoded = model.encode(world)
    lengths = [len(s["offsets"]) - 1 for s in seq]
    counts = np.cumsum([0, *lengths], dtype=np.uint64)
    path_data = merge_paths(seq), counts, merge_paths(masks)
    all_actions = ActionBatch.pack(world, *path_data)
    single = ActionBatch.pack(world, pack_paths(selected), np.arange(len(rows) + 1), merge_paths(sel_masks))
    all_scores = _score(model, encoded, all_actions)
    chosen_scores = _score(model, encoded, single)
    indices = []
    for i, (s, path) in enumerate(zip(seq, selected, strict=True)):
        match = [
            j
            for j, (a, b) in enumerate(zip(s["offsets"][:-1], s["offsets"][1:], strict=True))
            if np.array_equal(s["symbols"][a:b], path)
        ]
        if len(match) != 1:
            raise ValueError("chosen leaf absent or duplicated")
        indices.append(int(counts[i]) + match[0])
    difference = float((chosen_scores - all_scores[indices]).abs().max())
    packed = {
        "encoder": partial(model.encode, world),
        "selected_leaf": partial(_score, model, encoded, single),
        "all_leaves": partial(_score, model, encoded, all_actions),
        "d2h_all_logpi": all_scores.cpu,
        "all_route_native_csr": lambda: model.decoder.score_sequences(model.encode(world), *path_data).log_pi.cpu(),
    }
    if do_beam:

        def run_beam():
            for i, slot in enumerate(slots):
                instance = encoded.select(torch.tensor([i], device="cuda"))
                beam_search(
                    model.decoder,
                    instance,
                    lambda paths, slot=slot: pool.prefix_masks([(slot, p) for p in paths]),
                    beam_width,
                )

        packed["beam_native_masks"] = run_beam
    return {name: _measure(fn, repeats) for name, fn in packed.items()}, difference


@torch.inference_mode()
def main():
    """采集固定局面，输出按真实叶数和批大小划分的 CUDA 测量结果"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--beam", type=int, default=8)
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=245108)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    args = parser.parse_args()
    if min(args.frames, args.beam, args.repeats, *args.batch) < 1 or not torch.cuda.is_available():
        raise ValueError("requires CUDA and positive sample and batch sizes")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    ext = local_bridge()
    pool = world_pool(ext, args.frames)
    rows, coverage = _capture(pool, args.frames, args.seed, args.limit)
    if not rows:
        raise RuntimeError("no exhaustive non-forced native frames captured")
    model = frozen_model(pool, 8000, "cuda")
    data = {
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "seed": args.seed,
        "args": vars(args),
        "scope": "Fixed native tactical trajectory positions. H2D world is pre-staged. Separate alternatives. "
        "CUDA event spans include CPU dispatch/synchronization gaps. Beam includes native prefix masks and D2H. "
        "all_route_native_csr includes CPU CSR packing, H2D of action masks, scoring and CPU readback.",
        "coverage": coverage,
        "frames": [
            {
                "slot": r[5],
                "seed": args.seed + r[5],
                "step": r[6],
                "tokens": len(r[0]["token_header"]),
                "leaves": len(r[1]["offsets"]) - 1,
                "max_path": int(np.diff(r[1]["offsets"]).max()),
            }
            for r in rows
        ],
        "leaf_histogram": dict(sorted(Counter(len(r[1]["offsets"]) - 1 for r in rows).items())),
        "batches": {},
    }
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.dtype == "bf16"):
        for batch in args.batch:
            groups = []
            for i in range(0, len(rows), batch):
                subset = rows[i : i + batch]
                values, err = _parts(model, pool, subset, args.repeats, args.beam, batch == args.batch[0])
                groups.append({"batch": len(subset), "timings": values, "selected_logpi_max_diff": err})
            summary = {k: _stats([g["timings"][k] for g in groups]) for k in groups[0]["timings"]}
            route = ("encoder", "all_leaves", "d2h_all_logpi")
            total = sum(summary[k]["event_ms_per_sweep"] for k in route)
            shares = {k: summary[k]["event_ms_per_sweep"] / total for k in route}
            data["batches"][str(batch)] = {
                "summary": summary,
                "all_route_exclusive_component_shares": shares,
                "raw": groups,
            }
            print("batch", batch, {k: round(v["event_ms_per_sweep"], 3) for k, v in summary.items()}, flush=True)
    save_result("l1_cuda_timing.json", data)


if __name__ == "__main__":
    main()
