"""用旧 V0 原生规则同步两套引擎，和既有 V3 快照做独立双席对照。"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as local
from tcg_ai.common.evaluation.holdout import _load_model
from tcg_ai.common.training.runtime import DATA_ROOT, bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.eval_l1_lockstep import _choose_v4, _games
from tcg_ai.games.riftbound.evaluation.diagnostics.relay_arena import _hash, _schedule, _stats

V3 = DATA_ROOT / "models/riftbound"


def _raw_bridge(ext):
    """复用 learned_open 的逐请求校验，两套环境均禁用折叠，V4 固定原生 V0 支付。"""

    def feat4(*args, **kwargs):
        pool = ext.Feat4EnvPool(*args, fold_equivalent_runes=False, skip_forced=False, payment_version=0, **kwargs)
        assert not pool.fold_equivalent_runes and not pool.skip_forced and pool.payment_version == 0
        return pool

    def feat3(*args, **kwargs):
        assert (
            kwargs["fold_equivalent_runes"] is False and not kwargs["fold_forced_single"] and kwargs["expose_mulligan"]
        )
        return ext.RiftboundEnvPool(*args, **kwargs)

    return SimpleNamespace(Feat4EnvPool=feat4, RiftboundEnvPool=feat3)


def _select(pool, net, slots, mode, device, tally, *, step, suppress):
    """仅在 V4 方选动作时切换投影。双方换牌方式、全部原生请求与 V3 原始选票不变。"""
    if not slots or mode != "learned_open":
        return _choose_v4(pool, net, slots, mode, device, tally)
    selector = "step" if step else mode
    if not suppress:
        return _choose_v4(pool, net, slots, selector, device, tally)
    try:
        pool.diagnostic_rune_projection(True)
        choices = _choose_v4(pool, net, slots, selector, device, tally)
        if choices.keys() != set(slots):
            raise ValueError("incomplete V4 ballot")
        native = {s: pool.decode(s, path) for s, path in choices.items()}
    finally:
        pool.diagnostic_rune_projection(False)
    for slot, path in choices.items():
        if pool.decode(slot, path) != native[slot]:
            raise ValueError("a projected action changed raw native identity")
    tally["verified_projection"] += len(choices)
    return choices


@torch.inference_mode()
def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--opponent", type=Path, default=V3 / "rnad_u040000.inference.safetensors")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=91244621)
    cli.add_argument("--step", action="store_true", help="仅在 V4 换牌后改用逐符号贪心")
    cli.add_argument("--suppress-basic-runes", action="store_true", help="仅过滤 V4 选择，原生执行保持 V0")
    args = cli.parse_args()
    device = torch.device("cuda")
    torch.set_num_threads(2)
    ext = bridge(training=False)
    model = _load_model(
        ext, local.DEFAULT_PACK_PATH, local.DEFAULT_DECKS_DIR, local.DEFAULT_EMB_PATH, args.weights, device
    )
    proxy = _raw_bridge(
        SimpleNamespace(
            Feat4EnvPool=partial(ext.Feat4EnvPool, use_deck_summary=model.config.use_deck_summary),
            RiftboundEnvPool=ext.RiftboundEnvPool,
        )
    )
    plan = [(x["d0"], x["d1"], x["seed"], x["new_seat"]) for x in _schedule(36, 6, args.seed)]
    initial = local.world_pool(proxy, len(plan))
    initial.reset([r[:3] for r in plan])
    actors = initial.active_actors()
    first = dict(zip(map(int, actors["slot_ids"]), map(int, actors["actors"]), strict=True))
    local.V3 = args.opponent
    svc = local.frozen_v3(initial, device)
    t0 = time.perf_counter()
    rows = []
    counters = Counter()
    choose_v4 = partial(_select, step=args.step, suppress=args.suppress_basic_runes)
    for i in range(0, len(plan), 108):
        chunk, stats = _games(proxy, model, svc, plan[i : i + 108], i, "learned_open", device, choose_v4=choose_v4)
        for row in chunk:
            row["starter"] = first[row["game"]]
        peak = max(counters["max_mass_error"], stats.pop("max_mass_error", 0))
        counters.update(stats)
        counters["max_mass_error"] = peak
        rows.extend(chunk)
    rows.sort(key=lambda r: r["game"])
    # 保持两个席位的牌组、先手和发牌不变，仅交换控制器。旧跨代脚本同时交换牌组。
    if len(rows) != len(plan) or {r["seed"] for r in rows} != {g[2] for g in plan}:
        raise ValueError("incomplete schedule")
    for i, row in enumerate(rows):
        if (row["deck0"], row["deck1"], row["seed"], row["seat"]) != plan[i] or row["starter"] != rows[i ^ 1][
            "starter"
        ]:
            raise ValueError("not a paired start")
    score = _stats([dict(**r, new_seat=r["seat"], won=r["win"], roles=[Counter(), Counter()]) for r in rows])
    del score["roles"]
    score["by_deck"] = {
        deck: [r["win"] for r in rows if r["deck" + str(r["seat"])] == idx] for idx, deck in enumerate(initial.deck_ids)
    }
    if any(len(wins) != 6 for wins in score["by_deck"].values()):
        raise ValueError("unbalanced decks")
    result = dict(
        seed=args.seed,
        mode="learned_open",
        payment_version=0,
        fold_equivalent_runes=False,
        suppress_basic_runes=args.suppress_basic_runes,
        selector="step" if args.step else "native_joint",
        v3_suppress_basic_runes=False,
        v4=str(args.weights),
        v3=str(args.opponent),
        v4_sha=_hash(args.weights),
        v3_sha=_hash(args.opponent),
        pack=_hash(local.DEFAULT_PACK_PATH),
        embeddings=_hash(local.DEFAULT_EMB_PATH),
        dll=_hash(ext.__file__),
        seconds=time.perf_counter() - t0,
        summary=score,
        rows=rows,
        counters=counters,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(args.out.name, score["wins"], score["n"], score["ci95"], counters["sync"])


if __name__ == "__main__":
    _main()
