"""原生规则重放自方反制：记录施放、目标选择与双方 Pass 后的链状态。"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from tcg_ai.common.inference.policy import enumerate_actions
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_forks import _legacy_action
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import greedy_leaf, score_frame, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.l1_local import (
    DEFAULT_DECKS_DIR,
    DEFAULT_PACK_PATH,
    OUT,
    frozen_model,
    local_bridge,
    save_result,
    world_pool,
)


def _step(pool, observer, path):
    native = _legacy_action(pool, 0, path)
    result = observer.step([native])
    if result["errors"][0] is not None:
        raise RuntimeError(result["errors"][0])
    winner = pool.step([(0, path)])[0]
    if bool(result["done"][0]) != (winner is not None):
        raise RuntimeError("公开观察器与 feat4 的终局不一致")


def _trace(root, pool, observer, model):
    a, b, seed = root["setup"]
    pool.reset_slots([(0, a, b, seed)], first_seat=root["first"])
    observer.reset([(a, b, seed)], first_seat=root["first"])
    for path in root["history"]:
        _step(pool, observer, path)
    rows = []
    for i in range(32):
        desc = json.loads(observer.describe_public_slot(0))
        chain = desc.get("chain", [])
        if i and not chain:
            rows.append({"chain": [], "step": i})
            return rows
        obs = pool.observe()
        if not i and list(map(int, obs["frames"][0, :2])) != [root["actor"], root["request"]]:
            raise ValueError("重放作用域不同")
        seqs, _, masks = enumerate_actions(pool, obs)
        paths = split_paths(seqs)
        logp, _ = score_frame(model, obs, seqs, masks)
        greedy = greedy_leaf(np.exp(logp), seqs)
        passed = [j for j, p in enumerate(paths) if p[0, 1] == 1]
        chosen = passed[0] if i and passed else greedy
        path = paths[chosen].tolist()
        native = _legacy_action(pool, 0, path)
        candidate = next(
            (c for c in desc.get("candidates", []) if native[0] == "option" and c.get("idx") == native[1]), None
        )
        rows.append(
            {
                "step": i,
                "actor": desc["active_seat"],
                "chain": chain,
                "path": path,
                "native": native,
                "candidate": candidate,
                "greedy_action_index": greedy,
                "chosen_index": chosen,
                "legal_count": len(paths),
            }
        )
        _step(pool, observer, path)
    raise RuntimeError("32 次原生提交后仍未清栈")


def main():
    """从采集清单还原指定帧并保留可核查的链项控制者、编号和反制目标"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs="*", default=["own_top_4512001_8", "own_top_4512012_12"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    ext = local_bridge()
    pool = world_pool(ext, 1)
    observer = ext.RiftboundEnvPool(
        str(DEFAULT_PACK_PATH),
        str(DEFAULT_DECKS_DIR),
        1,
        fold_forced_single=False,
        fold_equivalent_runes=False,
        expose_mulligan=True,
    )
    model = frozen_model(pool, 8000, "cpu")
    manifest = {r["id"]: r for r in json.loads((OUT / "frame_manifest.json").read_text(encoding="utf8"))}
    result = {key: _trace(manifest[key], pool, observer, model) for key in args.frames}
    save_result(
        "self_counter_trace.json",
        {
            "roots": result,
            "policy": "u8000 step-greedy root and required non-Pass choices, both seats Pass for resolution",
        },
    )


if __name__ == "__main__":
    main()
