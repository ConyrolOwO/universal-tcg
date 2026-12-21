"""在 24 个冻结起点上交错复测 16×64 和 2 秒单根预算"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.assets import optional_default
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.fixtures import is_solved
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_goals import audit_fixture
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_inputs import OUT, PREVIOUS, environment, positions
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_options import options
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_runner import _asset, search
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import load_model, read_json
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import prepare

MODEL = optional_default("relay_probe")
BASE = ("A", "A+L1", "G0-Full", "G0-Full+L1")
EXTRA = ("G0-Lite", "G0-FastPass")
SEED = 100


def _metadata(ext, gpu, roots):
    return {
        "device": torch.cuda.get_device_name(0) if gpu else "cpu",
        "precision": "BF16 autocast" if gpu else "FP32",
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "threads": torch.get_num_threads(),
        "rayon": os.environ.get("RAYON_NUM_THREADS"),
        "payment_version": 0,
        "stable_beam": True,
        "cache_admission": "adaptive_v1_8x40pct_probe4",
        "search_seed": SEED,
        "model_sha": _asset(MODEL),
        "dll_sha": _asset(ext.__file__),
        "pack_sha": _asset(local.DEFAULT_PACK_PATH),
        "embedding_sha": _asset(local.DEFAULT_EMB_PATH),
        "fixtures_sha": _asset(PREVIOUS / "fixtures.json"),
        "extra_sha": _asset(OUT / "taskC_inputs.json"),
        "duels_sha": _asset(PREVIOUS / "relay_cases.json"),
        "ids": [r["id"] for r in roots],
    }


def _restore(pool, case):
    if "fixture" in case:
        f = case["fixture"]
        setup = [*map(pool.deck_ids.index, f["decks"]), f["seed"]]
        prepare(pool, [{"setup": setup, "first": f["first_seat"], "history": f["history"]}])
    else:
        prepare(pool, [case], case.get("req"))
    obs = pool.observe()
    seq = pool.legal_sequences(0, 4096)
    assert seq["exhaustive"]
    paths = [p.tolist() for p in split_paths(seq)]
    names = action_names(obs, seq, pool.card_ids)
    assert len(paths) > 1
    if "fixture" in case:
        assert all(p in paths for p in f["first_moves"]) and not is_solved(f, obs)
    signature = hashlib.sha256()
    for key, value in sorted(obs.items()):
        signature.update(key.encode())
        signature.update(value.tobytes() if isinstance(value, np.ndarray) else str(value).encode())
    return obs, paths, names, signature.hexdigest()


def _run(ext, model, pool, case, group, deadline, meta, *, sims=64, worlds=16):
    opts = options(group.removesuffix("+L1"), sims=sims, deadline=deadline)
    obs, paths, names, signature = _restore(pool, case)
    goal = {}

    def inspect(s, results, trees):
        if "fixture" in case:
            goal.update(audit_fixture(s, trees[0], case["fixture"], results[0]["best_action"], results[0]["verified"]))

    results, _ = search(
        ext,
        model,
        pool,
        1,
        opts,
        worlds=worlds,
        seed=SEED,
        l1=group.endswith("+L1"),
        version=meta["model_sha"],
        submit=True,
        after=inspect,
    )
    r = results[0]
    best = r["best_action"]
    assert best is not None and best in paths
    assert r["worlds_validated"] == worlds
    assert sum(map(sum, r["per_world_visits"])) == r["completed_sims"]
    assert deadline == 2000 or (r["reached_target_sims"] and r["completed_sims"] == sims * worlds)
    record = {
        "id": case["id"],
        "kind": case["kind"],
        "seed": case["seed"],
        "root_hash": signature,
        "turn": int(obs["global"][0, 0]),
        "request": int(obs["frames"][0, 1]),
        "tokens": int(obs["frames"][0, 4]),
        "pages": int(obs["frames"][0, 9]),
        "legal": len(paths),
        "group": group,
        "track": "clock" if deadline == 2000 else "equal",
        "opts": opts,
        "worlds": worlds,
        "best": names[paths.index(best)],
        "best_wire": best,
        "original": r["original_action"],
        "account": r["account"],
        "wall_over_2s": r["bench"]["wall_ms"] > 2000,
        **r["bench"],
        **goal,
        **{
            k: r[k]
            for k in (
                "completed_sims",
                "reached_target_sims",
                "timed_out",
                "guarded",
                "world_validate_us",
                "tree_advance_us",
                "encode_us",
                "fast_pass_us",
                "fast_pass_steps",
                "review_sims",
                "review_pairs",
                "verified",
                "reviewed",
                "vote_us",
                "total_us",
                "widening_count",
                "z_union_mass",
                "quiescence_steps",
            )
        },
        "root_wire": [p.tolist() for p in split_paths(r["actions"])],
        "visits": np.sum(r["per_world_visits"], axis=0).tolist(),
        "q_means": r["q_means"].tolist(),
    }
    return record


def _schedule(roots):
    # 同根交错。组别轮转并在每个周期内反向，预算顺序逐根轮换。
    for i, case in enumerate(roots):
        groups = BASE + EXTRA if "fixture" in case else BASE
        offset = i % len(groups)
        sequence = groups[offset:] + groups[:offset]
        for j, deadline in enumerate((200_000, 2000) if i % 2 == 0 else (2000, 200_000)):
            for name in sequence if (i // len(groups) + j) % 2 == 0 else sequence[::-1]:
                yield case, name, deadline


def _append(path, record):
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


@torch.inference_mode()
def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    ext = local.local_bridge()
    roots = positions()
    roots.sort(key=lambda c: {"fixture": 0, "normal": 1, "waste": 1, "large": 2, "wide": 3}[c["kind"]])
    meta = _metadata(ext, args.gpu, roots)
    assert meta["model_sha"].startswith("b912a25d4a97")
    assert meta["pack_sha"].startswith("8f59d925655f")
    assert meta["embedding_sha"].startswith("5954bcbda616")
    if args.gpu:
        assert torch.cuda.is_bf16_supported() and "4070" in meta["device"]
    model = load_model(ext, device="cuda" if args.gpu else "cpu")
    OUT.mkdir(exist_ok=True, parents=True)
    if not args.gpu:
        for row in (roots[0], roots[4], roots[6], roots[-1]):
            for name in ("A", "G0-Full+L1"):
                pool = environment(ext, row, name != "A")
                sample = _run(ext, model, pool, row, name, 200_000, meta, sims=3, worlds=2)
                print(row["id"], name, sample["max_pages"], sample["wall_ms"], sample.get("settled"))
        return

    meta_file = OUT / "taskC_meta.json"
    path = OUT / "taskC_runs.jsonl"
    seen = set()
    if path.exists():
        if not args.resume or json.loads(meta_file.read_text(encoding="utf8")) != meta:
            raise ValueError("已有计时记录，续跑需显式 --resume 且版本相同")
        for line in path.read_text(encoding="utf8").splitlines():
            old = json.loads(line)
            assert old["opts"] == options(old["group"].removesuffix("+L1"), deadline=old["opts"]["deadline_ms"])
            seen.add((old["id"], old["group"], old["opts"]["deadline_ms"]))
    else:
        meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")

    warm = dict(read_json("relay_cases.json")[-1], id="warm", kind="warm", req=7)
    for name in BASE:
        pool = environment(ext, warm, name.startswith("G0-"))
        _run(ext, model, pool, warm, name, 200_000, meta, sims=8)

    pools = {}
    for case, name, deadline in _schedule(roots):
        key = case["id"], name, deadline
        if key in seen:
            continue
        folded = name.startswith("G0-")
        layout = case.get("variant", "base"), folded
        if layout not in pools:
            pools[layout] = environment(ext, case, folded)
        row = _run(ext, model, pools[layout], case, name, deadline, meta)
        _append(path, row)
        seen.add(key)
        print(
            len(seen),
            *key,
            row["completed_sims"],
            round(row["wall_ms"], 2),
            row.get("settled"),
            row.get("solved_any"),
            flush=True,
        )
    assert len(seen) == 216


if __name__ == "__main__":
    _main()
