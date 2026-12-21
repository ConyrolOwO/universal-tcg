"""在真实决策根核验来源不同的同名符文能否按严格物理转移合并。"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict

import numpy as np
import torch

from tcg_ai.common.cli.train import _extract_single_slot_obs
from tcg_ai.common.features.batch import FEAT4_COLUMNS, adapt_batch
from tcg_ai.games.riftbound.evaluation.diagnostics.l1_local import (
    ROOT,
    frozen_model,
    local_bridge,
    save_result,
    world_pool,
)


def _rust_witness():
    crate = ROOT / "tcg_ai/bridge"
    env = {**os.environ, "CARGO_TARGET_DIR": str(crate / "target-l1"), "PYO3_PYTHON": sys.executable}
    proc = subprocess.run(
        [
            "cargo",
            "test",
            "--offline",
            "--lib",
            "identical_runes_exhaust_distinct_physical_entities",
            "--",
            "--nocapture",
        ],
        cwd=crate,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    record = next(
        line.removeprefix("FORK_EVIDENCE ") for line in proc.stdout.splitlines() if line.startswith("FORK_EVIDENCE ")
    )
    return json.loads(record)


def _paths(legal):
    symbols = legal["symbols"]
    offsets = legal["offsets"]
    return [symbols[a:b].tolist() for a, b in zip(offsets[:-1], offsets[1:], strict=True)]


def _pair(paths, obs, kind):
    rune_column = FEAT4_COLUMNS["entity_dyn"].index("is_resource_card")
    groups = defaultdict(list)
    for index, path in enumerate(paths):
        if len(path) != 3 or path[0][1] != kind or path[1][0] != 1:
            continue
        source = path[1][1]
        if obs["entity_dyn"][source, rune_column]:
            groups[int(obs["token_header"][source, 4])].append(index)
    return next(((card, rows[:2]) for card, rows in groups.items() if len(rows) >= 2), None)


def _compare_forks(pool, paths):
    pool.diagnostic_copy_slots(0, [1, 2])
    pool.step([(1, paths[0]), (2, paths[1])])
    batch = pool.observe()
    indices = {int(slot): row for row, slot in enumerate(batch["slot_ids"])}
    left, right = [_extract_single_slot_obs(batch, indices[slot]) for slot in (1, 2)]
    diffs = [name for name in left if not np.array_equal(left[name], right[name])]
    legal = [pool.legal_sequences(slot, limit=4096) for slot in (1, 2)]
    return {
        "next_public_tables_different": diffs,
        "next_legal_paths_same": all(np.array_equal(legal[0][col], legal[1][col]) for col in ("symbols", "offsets")),
        "both_next_legal_sets_exhaustive": all(bool(x["exhaustive"]) for x in legal),
    }


@torch.inference_mode()
def _measure(pool, model, batch, frames, pairs, game_record):
    paths = _paths(batch["sequences"])
    native = [(kind, tuple(values)) for kind, values in [pool.decode(0, p) for p in paths]]
    world = model.encode(adapt_batch(batch["observation"], device=torch.device("cpu"), config=model.config))
    scores = model.decoder.score_sequences(world, batch["sequences"], batch["frame_offsets"], batch["masks"])
    probs = scores.log_pi.double().exp().cpu().numpy()
    classes = defaultdict(list)
    for leaf, action in enumerate(native):
        classes[action].append(leaf)
    class_probs = [float(sum(probs[rows])) for rows in classes.values()]
    norm_error = abs(float(probs.sum()) - 1)
    conservation = abs(float(sum(class_probs)) - float(probs.sum()))
    if norm_error > 1e-5 or conservation > 1e-5:
        raise AssertionError((norm_error, conservation))
    frames.append(
        {
            **game_record,
            "leaves": len(paths),
            "native_classes": len(classes),
            "nontrivial_identical_command_classes": sum(len(rows) > 1 for rows in classes.values()),
            "raw_probability_sum_error": norm_error,
            "class_conservation_error": conservation,
        }
    )
    result = []
    for verb, (card, leaves) in pairs:
        selected = [paths[k] for k in leaves]
        result.append(
            {
                **game_record,
                "verb": verb,
                "card": pool.card_ids[card],
                "root_source_pointers": [path[1][1] for path in selected],
                "root_native_commands": [native[k] for k in leaves],
                "root_leaf_probs": probs[leaves].tolist(),
                **_compare_forks(pool, selected),
            }
        )
    return result


def main() -> None:
    """汇总冻结策略的类概率守恒、双分支后继观测与物理符文反例。"""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--games", type=int, default=36)
    cli.add_argument("--max-requests", type=int, default=120)
    args = cli.parse_args()
    torch.set_num_threads(2)
    ext = local_bridge()
    pool = world_pool(ext, 3)
    model = frozen_model(pool, 8000, torch.device("cpu"))
    physical = _rust_witness()
    frames, witnesses = [], []
    observed_requests = 0
    for g in range(args.games):
        seed = 46113000 + g
        decks = (g % len(pool.deck_ids), (g + 11) % len(pool.deck_ids))
        pool.reset([(*decks, seed)] * 3, first_seat=g % 2)
        wanted = {18, 19}  # ResourceTap / ResourceRecycle
        for step in range(args.max_requests):
            batch = pool.observe_and_legal_batch([0], limit=4096)
            if batch["errors"]:
                raise RuntimeError(batch["errors"])
            observed_requests += 1
            if len(batch["model_slots"]) and batch["exhaustive"][0]:
                paths = _paths(batch["sequences"])
                pairs = [(v, selected) for v in sorted(wanted) if (selected := _pair(paths, batch["observation"], v))]
                if pairs:
                    root = {
                        "seed": seed,
                        "decks": decks,
                        "step": step,
                        "request": int(batch["observation"]["frames"][0, 1]),
                    }
                    witnesses.extend(_measure(pool, model, batch, frames, pairs, root))
                    wanted.difference_update(v for v, _ in pairs)
            if not wanted:
                break
            actions = pool.tactical_actions_for_slots([0], temperature=0.6, epsilon=0.02)
            if pool.step(actions)[0] is not None:
                break
    if not witnesses:
        raise RuntimeError("未找到同源类别候选")
    save_result(
        "equivalence_audit.json",
        {
            "snapshot": "u008000",
            "games_scanned": args.games,
            "root_requests_scanned": observed_requests,
            "roots_with_examples": len(frames),
            "same_face_pair_count": len(witnesses),
            "next_public_equal_pairs": sum(not w["next_public_tables_different"] for w in witnesses),
            "max_leaf_vs_native_conservation_error": max(f["class_conservation_error"] for f in frames),
            "max_raw_leaf_normalization_error": max(f["raw_probability_sum_error"] for f in frames),
            "nontrivial_native_command_classes": sum(f["nontrivial_identical_command_classes"] for f in frames),
            "physical_source_witness": physical,
            "scope": (
                "每局首个同名符文横置与回收根。相同后继公开表与合法集合仅是有限检查。"
                "完整动作映射至同一原生命令为充分条件；不同来源符文不满足严格物理来源要求。"
            ),
            "roots_scored": frames,
            "counterfactual_pairs": witnesses,
        },
    )
    print(f"games={args.games} requests={observed_requests} scored={len(frames)} witnesses={len(witnesses)}")


if __name__ == "__main__":
    main()
