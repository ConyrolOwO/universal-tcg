"""用已冻结的 V136 组合技题集评测单根两秒搜索，在采样世界内核对结算。"""

import argparse
import hashlib
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.common.assets import optional_default
from tcg_ai.common.inference.policy import evaluate_mcts_wave
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures import OUT, is_solved
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import env, load_model, read_json, write_json
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import ACTIVE, options, prepare

WORLD_COUNT = 16
SIMULATIONS = 64
WALL_MS = 2000
RESERVE_MS = 50
END_TURN = 2
SEED = 100
MODEL = optional_default("relay_probe")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _wire(action):
    return [list(row) for row in action] if action is not None else None


def _slice(batch, index):
    """只切分验题所需列，保留单帧维和帧内关系。"""
    start, n, _, _, offset = map(int, batch["frames"][index, 3:8])
    return {
        "frames": batch["frames"][index : index + 1],
        "global": batch["global"][index : index + 1],
        "global_player": batch["global_player"][index * 2 : index * 2 + 2],
        "token_header": batch["token_header"][start : start + n],
        "entity_dyn": batch["entity_dyn"][start : start + n],
        "rel_bitmask_u16": batch["rel_bitmask_u16"][offset : offset + n * n],
    }


def _audit(search, fixture, best):
    # 只向前跟踪已有回传的边。换回合后不能将下一回合的连招计入当前题。
    nodes = dict(search.diagnostic_tree())[0]
    actor = fixture["actor"]
    depths = {}
    ends = defaultdict(list)
    solved = []
    submitted = Counter()
    settled = Counter()
    back = {}
    first_used = set()
    counts = Counter(native=0, multi=0, active=0, auto=0, max_native=0)
    for w, i, seat, actions, used, auto in nodes:
        if i == 0:
            depths[w, i] = (0, 0, None)
        if (w, i) not in depths:
            continue
        distance, active, first = depths[w, i]
        main = seat == actor and any(p[0][1] == END_TURN for p in actions)
        if active and main:
            ends[w].append(i)
        for j, child, _, visits in used:
            if not visits:
                continue
            verb = actions[j][0][1]
            if verb == END_TURN:
                continue
            start = int(main and len(actions) > 1 and verb in ACTIVE)
            length = active + start
            move = _wire(actions[j])
            if i == 0 and move in fixture["first_moves"]:
                first_used.add(w)
            head = first if first is not None else move
            counts.update(native=1, multi=int(len(actions) > 1), active=start, auto=int(auto))
            counts["max_native"] = max(counts["max_native"], distance + 1)
            if start:
                submitted[length] += 1
            if child < 0:
                settled[length] += 1
                if is_solved(fixture, {}, winner=-child - 1):
                    solved.append((w, i, length, head, move))
                continue
            depths[w, child] = (distance + 1, length, head)
            back[w, child] = (i, move)

    # 树内采用的牌序可能与实盘不同。只在投票完成后导出根席视角，不用实盘回放猜测叶状态。
    for w, ids in ends.items():
        data = search.diagnostic_positions(0, w, ids)
        assert len(data["frames"]) == len(ids)
        for index, node_id in enumerate(ids):
            obs = _slice(data, index)
            assert int(obs["frames"][0, 0]) == actor
            if obs["global"][0, 0] != fixture["turn"]:
                continue
            _, length, head = depths[w, node_id]
            settled[length] += 1
            if is_solved(fixture, obs):
                solved.append((w, node_id, length, head, None))

    witness = None
    if solved:
        w, node_id, length, head, last = min(solved, key=lambda row: (row[2], row[3] != best))
        path = [] if last is None else [last]
        while node_id:
            node_id, move = back[w, node_id]
            path.append(move)
        witness = {"world": w, "active": length, "wire": path[::-1]}
    steps = fixture["steps"]
    return {
        **counts,
        "first_visited_worlds": len(first_used),
        "max_active_started": max(submitted, default=0),
        "max_active_settled": max(settled, default=0),
        "settled_histogram": dict(settled),
        "solved_any": bool(solved),
        "solved_exact_steps": any(row[2] == steps for row in solved),
        "solved_within_steps": any(row[2] <= steps for row in solved),
        "solved_chosen_branch": any(row[3] == best for row in solved),
        "solved_worlds": len({row[0] for row in solved}),
        "witness": witness,
    }


@torch.inference_mode()
def _trial(ext, model, pool, opts):
    # 从构造搜索开始，包含采样、推理、投票以及真实的原生首手提交。
    torch.cuda.synchronize()
    start = time.perf_counter()
    search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=WORLD_COUNT, seed=SEED, options=opts)
    evaluations = 0
    waves = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        while not search.is_done():
            wave = search.observe_leaves()
            if not wave["rows"] and search.is_done():
                break
            evaluations += len(wave["rows"])
            waves += 1
            search.apply_leaf_evaluations(evaluate_mcts_wave(model, search, wave))
    result = search.finish()[0]
    best = _wire(result["best_action"])
    if best is not None:
        pool.step([(0, best)])
    torch.cuda.synchronize()
    wall_ms = 1000 * (time.perf_counter() - start)
    return search, result, wall_ms, best, evaluations, waves


def _run(ext, model, fixture, group, q):
    opts = options(group, SIMULATIONS, deadline=WALL_MS - RESERVE_MS, q=q)
    pool = env(ext, fold=opts["unified_fold"])
    prepare(
        pool,
        [
            {
                "first": fixture["first_seat"],
                "setup": [*map(pool.deck_ids.index, fixture["decks"]), fixture["seed"]],
                "history": fixture["history"],
            }
        ],
    )
    obs = pool.observe()
    seq = pool.legal_sequences(0, 4096)
    paths = [p.tolist() for p in split_paths(seq)]
    names = action_names(obs, seq, pool.card_ids)
    assert seq["exhaustive"] and all(p in paths for p in fixture["first_moves"])
    assert not is_solved(fixture, obs)
    search, result, wall_ms, best, evaluations, waves = _trial(ext, model, pool, opts)
    audit = _audit(search, fixture, best)
    on_time = wall_ms <= WALL_MS and best is not None
    first_hit = best in fixture["first_moves"]
    return {
        "id": fixture["id"],
        "steps": fixture["steps"],
        "group": group,
        "options": opts,
        "best": None if best is None else names[paths.index(best)],
        "best_wire": best,
        "accepted": [names[paths.index(p)] for p in fixture["first_moves"]],
        "first_hit": first_hit,
        "first_hit_in_time": on_time and first_hit,
        "wall_ms": wall_ms,
        "over_2000": wall_ms > WALL_MS,
        "in_time": on_time,
        "sims": result["completed_sims"],
        "full": result["reached_target_sims"],
        "internal_timeout": result["timed_out"],
        "quiescence_steps": result["quiescence_steps"],
        "evaluations": evaluations,
        "waves": waves,
        "solved_in_time": on_time and audit["solved_any"],
        **audit,
    }


def _summary(rows):
    valid = [r for r in rows if r["in_time"]]
    return {
        "n": len(rows),
        "first_hit": sum(r["first_hit_in_time"] for r in rows),
        "complete": sum(r["solved_in_time"] for r in rows),
        "exact": sum(r["solved_exact_steps"] for r in valid),
        "chosen_complete": sum(r["solved_chosen_branch"] for r in valid),
        "max_active": max((r["max_active_settled"] for r in valid), default=0),
        "full": sum(r["full"] for r in rows),
        "over_2000": sum(r["over_2000"] for r in rows),
        "sims_median": float(np.median([r["sims"] for r in rows])),
        "wall_ms_p50_p95_p99": np.percentile([r["wall_ms"] for r in rows], [50, 95, 99]).tolist(),
    }


def _main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("D1", "D2", "D1+", "D2+"), default="D2+")
    parser.add_argument("--q", type=int, default=-6)
    parser.add_argument(
        "--output", choices=("fixtures_eval.json", "fixtures_eval_q0.json"), default="fixtures_eval.json"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    ext = lib.local_bridge()
    if not hasattr(ext.Feat4MctsBatchSearch, "diagnostic_positions"):
        raise RuntimeError("需要带有诊断投影的实验 DLL")
    model = load_model(ext, device="cuda")
    fixtures = read_json("fixtures.json")
    meta = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "dtype": "bf16",
        "model": str(MODEL),
        "model_sha256": _sha(MODEL),
        "pack_sha256": _sha(lib.DEFAULT_PACK_PATH),
        "fixtures_sha256": _sha(OUT / "fixtures.json"),
        "extension_sha256": _sha(Path(ext.__file__)),
        "search_seed": SEED,
        "worlds": WORLD_COUNT,
        "sims_per_world": SIMULATIONS,
        "wall_ms": WALL_MS,
        "reserve_ms": RESERVE_MS,
    }
    # 非夹具局面预热，避免首个题承担首次 CUDA 调度与算子初始化。
    development = read_json("relay_cases.json")[0]
    groups = [("A", 0), (args.group, args.q)]
    for group, q in groups:
        opts = options(group, 2, deadline=30000, q=q)
        warm = env(ext, fold=opts["unified_fold"])
        prepare(warm, [development], 7)
        _trial(ext, model, warm, opts)
    rows = []
    for i, fixture in enumerate(fixtures):
        for group, q in groups if i % 2 == 0 else groups[::-1]:
            row = _run(ext, model, fixture, group, q)
            rows.append(row)
            print(
                group,
                row["id"],
                row["first_hit"],
                row["solved_any"],
                row["max_active_settled"],
                row["sims"],
                round(row["wall_ms"], 1),
                flush=True,
            )
    summary = {g: _summary([r for r in rows if r["group"] == g]) for g, _ in groups}
    print(summary)
    write_json(args.output, {"meta": meta, "rows": rows, "summary": summary})


if __name__ == "__main__":
    _main()
