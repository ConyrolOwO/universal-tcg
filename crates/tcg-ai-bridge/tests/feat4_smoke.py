"""V4.1.4 扩展实包冒烟测试。先在 bridge 目录构建带 python 特性的动态库。"""

import importlib.machinery
import importlib.util
import itertools
import math
import os
from pathlib import Path

import numpy as np

BRIDGE = Path(__file__).resolve().parents[1]
PACK = (
    os.environ.get("TCG_RIFTBOUND_V136_PACK")
    or os.environ.get("TCG_PACK_PATH")
    or str(
        Path(os.environ["TCG_DATA_DIR"])
        / "packs/riftbound/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak"
    )
)
DECKS = str(BRIDGE.parents[1] / "tcg_database/games/riftbound/decks/tournament")


def _load():
    path = BRIDGE / "target/debug/_tcg_ai_bridge.dll"
    if not path.is_file():
        import _tcg_ai_bridge

        return _tcg_ai_bridge
    name = "_tcg_ai_bridge"
    loader = importlib.machinery.ExtensionFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _pool(ext, known):
    pool = ext.Feat4EnvPool(PACK, DECKS, 2, known_to_viewer=known)
    pool.reset([(0, 0, 3000), (0, 0, 3001)])
    for _ in range(2):
        pool.step([(i, pool.encode(i, "set", [])) for i in range(2)])
    return pool


def _unpack(batch):
    offsets = batch["offsets"]
    return [batch["symbols"][a:b] for a, b in itertools.pairwise(offsets)]


def _check(ext):
    assert (ext.FEAT_ABI_VERSION, ext.FEAT4_ABI_VERSION) == ("feat3", "feat4")
    small = ext.Feat4Belief([(1, 1), (2, 1), (3, 1)], [[1, 2]], 1)
    assert small.step([], [])["mask"].tolist() == [True, True, False]
    assert small.complete([1], [3], 42)["deck"].tolist() == [2]
    assert abs(math.exp(small.score([1], [3])["log_p_joint"]) - 0.25) < 1e-12

    search = ext.Feat4MctsBatchSearch
    open_pool = _pool(ext, True)
    closed_pool = _pool(ext, False)
    assert closed_pool.observe()["opp_pool"].size == 0
    assert open_pool.observe()["opp_pool"].size > 0
    opts = {"sims_per_world": 2, "deadline_ms": 30000}
    try:
        search(closed_pool, [0], options=opts)
    except ValueError as exc:
        assert "hypothesis" in str(exc)
    else:
        raise AssertionError("closed search accepted an implicit deck")

    closed_spec, _ = search.belief_plan(closed_pool, 0, hypothesis=0)
    closed_step = closed_spec.step([], [])
    assert closed_step["stage"] == "hand" and closed_step["mask"].any()
    assert np.all(closed_step["log_prior"][closed_step["mask"]] == 0.0)
    spec, layout = search.belief_plan(open_pool, 0)
    draw = spec.sample(37)
    world = search.materialize(
        open_pool, 0, draw["concealed"], draw["hand"], draw["deck"], seed=99
    )
    assert set(world) == set(layout)
    assignments = [
        [world, search.sample_world(open_pool, 0, 38)],
        [search.sample_world(open_pool, 1, k) for k in (40, 41)],
    ]
    s = search(
        open_pool,
        [0, 1],
        options=opts,
        assignments=assignments,
        weights=[[1, 3], [2, 1]],
    )
    waves = 0
    while not s.is_done():
        batch = s.observe_leaves()
        rows = batch["rows"]
        assert len(rows) == len(batch["observation"]["frames"])
        assert len(batch["masks"]["offsets"]) == len(batch["sequences"]["symbols"]) + 1
        assert all(row[2] == "enumerate" for row in rows)
        replies = [(k, i, 0.125, [-math.log(n)] * n, []) for k, i, _, n, _, _ in rows]
        if waves == 0:
            assert len(rows) == 2
            invalid = replies.copy()
            invalid[-1] = (*invalid[-1][:3], [1.0] * rows[-1][3], [])
            try:
                s.apply_leaf_evaluations(invalid)
            except ValueError:
                assert s.observe_leaves()["rows"] == rows
            else:
                raise AssertionError("invalid second root changed a batch")
        s.apply_leaf_evaluations(replies)
        waves += 1
        assert waves <= 10
    results = s.finish()
    for out in results:
        assert (
            out["completed_sims"] == 4
            and out["reached_target_sims"]
            and not out["timed_out"]
        )
        assert abs(out["prior"].sum() - 1) < 1e-5
        open_pool.decode(out["slot"], out["best_action"])
    open_pool.step([(row["slot"], row["best_action"]) for row in results])
    print(
        "PY_MULTI_ROOT",
        len(results),
        waves,
        sum(row["completed_sims"] for row in results),
    )

    opts.update(force_beam=True, b0=1, b_max=1, sims_per_world=1)
    s = search(closed_pool, [0], options=opts, hypotheses=[[0]], num_worlds=2)
    kinds = []
    choices = _unpack(closed_pool.legal_sequences(0, 4096))
    while not s.is_done():
        batch = s.observe_leaves()
        assert batch["observation"]["opp_pool"].size == 0
        replies = []
        for slot, leaf_id, kind, width, depth, _ in batch["rows"]:
            kinds.append(kind)
            if kind == "protected":
                replies.append(
                    (slot, leaf_id, 0.0, [-math.log(len(choices))] * width, [])
                )
                continue
            if depth == 0:
                protected = [a.tolist() for a in _unpack(batch["protected"])]
                path = next(a for a in choices if a.tolist() not in protected)
                logp = -math.log(len(choices))
            else:
                path = []
                logp = 0.0
                for _ in range(512):
                    mask = _unpack(s.prefix_masks(slot, leaf_id, [path]))[0]
                    logp -= math.log(len(mask))
                    path.append(mask[0].tolist())
                    if path[-1][:2] == [0, 0]:
                        break
            replies.append((slot, leaf_id, 0.0, [logp], [path]))
        s.apply_leaf_evaluations(replies)
    result = s.finish()[0]
    assert "protected" in kinds and result["protected_rescore_count"] >= 1
    assert result["completed_sims"] == 2 and result["is_searchable_request"]
    assert np.isclose(result["prior"].sum(), 1.0)
    print("PY_CLOSED_BEAM", kinds, result["z_union_mass"], result["completed_sims"])


if __name__ == "__main__":
    _check(_load())
