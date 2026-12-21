"""V5 P1 的离线静止采集实验，默认只使用 target-l1 扩展与 CPU。"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from tcg_ai.common.assets import optional_default
from tcg_ai.common.training.runtime import DATA_ROOT, ROOT, bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_forks import _legacy_action
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_runtime import EMB, PACK

OUT = ROOT / "target/v5-p0-feasibility"
SOURCE = ROOT / "tcg_database/games/riftbound/decks/tournament"
BASELINE = DATA_ROOT / "replays/riftbound/V5_剑圣独守与禁忌荒原_配对诊断_20261212.csv"
MANIFEST = optional_default("frame_manifest.json")
WEIGHT = optional_default("relay_probe")
HEROES = ("riftbound:master-yi-tempered", "riftbound:riven-deserter")
WASTE = "riftbound:forbidding-waste"


def _extension():
    expected = ROOT / "tcg_ai/bridge/target-l1/release/_tcg_ai_bridge.dll"
    if Path(os.environ["TCG_FEAT4_EXTENSION"]).resolve(strict=True) != expected.resolve(strict=True):
        raise RuntimeError("仅允许 target-l1 隔离扩展")
    ext = bridge()
    if Path(ext.__file__).resolve() != expected:
        raise RuntimeError("扩展路径异常")
    return ext


def _save(name, data):
    (OUT / f"task3_{name}.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8"
    )


def _digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _catalog():
    dest = OUT / "task3_decks"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("budapest-master-yi", "manila-riven"):
        (dest / f"{name}.json").write_bytes((SOURCE / f"{name}.json").read_bytes())
    base = json.loads((SOURCE / "manila-riven.json").read_text(encoding="utf8"))
    for index, field in enumerate(base["deck"]["sections"]["battlefields"]):
        variant = json.loads(json.dumps(base))
        variant["deck_id"] = key = f"waste-{field['card_id'].split(':')[1]}"
        variant["deck"]["sections"]["battlefields"][index]["card_id"] = WASTE
        (dest / f"{key}.json").write_text(json.dumps(variant), encoding="utf8")
    return dest


def _pools(ext, catalog):
    pool = ext.Feat4EnvPool(str(PACK), str(catalog), 4, known_to_viewer=True)
    mirror = ext.RiftboundEnvPool(
        str(PACK),
        str(catalog),
        1,
        fold_forced_single=False,
        fold_equivalent_runes=False,
        expose_mulligan=True,
    )
    assert list(pool.deck_ids) == list(mirror.deck_ids())
    return pool, mirror


def _submit(pool, mirror, path, slot):
    result = mirror.step([_legacy_action(pool, slot, path)])
    if result["errors"][0]:
        raise ValueError(result["errors"][0])
    winner = pool.step([(slot, path)])[0]
    assert bool(result["done"][0]) == (winner is not None)
    return winner


def _frame(pool, slot, cards):
    obs = pool.observe_for_slots([slot])
    seq = pool.legal_sequences(slot, 4096)
    if not seq["exhaustive"]:
        raise ValueError("诊断选票不可截断")
    return obs, [p.tolist() for p in split_paths(seq)], action_names(obs, seq, cards)


def _before_cast(pool, mirror, cards, case, waste):
    decks = pool.deck_ids
    setup = (
        decks.index("budapest-master-yi"),
        decks.index(f"waste-{case['field']}" if waste else "manila-riven"),
        int(case["seed"]),
    )
    pool.reset_slots([(0, *setup)], first_seat=0)
    mirror.reset([setup], first_seat=0)
    field = WASTE if waste else f"riftbound:{case['field']}"
    for _ in range(30):
        obs, paths, names = _frame(pool, 0, cards)
        req = int(obs["frames"][0, 1])
        if obs["global"][0, 0] < 5:
            choice = next((i for i, n in enumerate(names) if n.startswith("Play ") and any(h in n for h in HEROES)), 0)
        elif req == 7:
            choice = next(i for i, n in enumerate(names) if n.startswith("Move ") and field in n)
        elif req == 8:
            assert len(paths) == 1 and HEROES[0] in names[0]
            choice = 0
        elif req == 13:
            assert obs["global_player"][:, 1].tolist() == [1, 0]
            return field, paths, names
        else:
            choice = names.index("Pass")
        if _submit(pool, mirror, paths[choice], 0) is not None:
            raise RuntimeError("预期到达下一次决策却提前终局")
    raise ValueError("未恢复 req 13")


def _quiet(obs, verbs):
    # 仅在引擎已重新签发普通主行动选票时结束。选施法目标也可能在 Main 且空链。
    g = obs["global"][0]
    return bool(g[5] == 0 and g[6] == 0 and g[8] == -1 and g[18] == 0 and 2 in verbs)


def _proceed(verbs):
    if 1 in verbs:
        return verbs.index(1)
    if len(verbs) == 1:
        return 0
    return None


def _heroes(desc):
    # 两套牌各只有一张对应英雄。跨席句柄和弃牌句柄会变化，仅在物理副本唯一时跨区对齐。
    zones = [(c, "board") for c in desc["board"]]
    zones += [(c, k) for z in desc["zones"] for k in ("discard", "banish") for c in z[k]]
    out = []
    for seat, card in enumerate(HEROES):
        found = [(c, k) for c, k in zones if c.get("card_id") == card and c["owner"] == seat]
        if len(found) != 1:
            return None
        c, area = found[0]
        out.append([seat, card, c["handle"], area, c["might"], c["zone_id"]])
    return out


def _scores(obs):
    scores = obs["global_player"][:, 1].tolist()
    return scores if obs["frames"][0, 0] == 0 else scores[::-1]


def _evidence(obs):
    # 每行的 own 标志以当前观察席为准。按原席位对齐，避免把换席当成新揭示。
    actor = int(obs["frames"][0, 0])

    def facts(key):
        return frozenset((actor if own else 1 - actor, *tail) for _, own, *tail in obs[key].tolist())

    return facts("known_deck_positions"), facts("revealed_faces")


def _fork(pool, mirror, action, *, track=False, cap=48):
    start = time.perf_counter()
    pool.diagnostic_copy_slots(0, [1])
    root = pool.observe_for_slots([0])
    before = _scores(root)
    turn = int(root["global"][0, 0])
    viewer = int(root["frames"][0, 0])
    desc = json.loads(mirror.describe_public_slot(0))
    assert before == desc["scores"] and viewer == desc["active_seat"]
    trace = []
    status = "cap"
    winner = None
    combat = None
    site = None
    for step in range(cap + 1):
        now = pool.observe_for_slots([1])
        seq = pool.legal_sequences(1, 4096)
        assert seq["exhaustive"]
        paths = split_paths(seq)
        verbs = [int(p[0, 1]) for p in paths]
        g = now["global"][0]
        assert desc["request_id"] == now["frames"][0, 1] and desc["scores"] == _scores(now)
        row = {
            "req": int(now["frames"][0, 1]),
            "seat": int(now["frames"][0, 0]),
            "window": int(g[5]),
            "chain": int(g[6]),
            "showdown": int(g[8]),
            "scores": desc["scores"],
        }
        trace.append(row)
        if track:
            pair = _heroes(desc)
            row["entities"] = pair
            if pair is None:
                status = "entity_ambiguous"
                break
            if g[8] != -1 and pair[0][5] == pair[1][5] and combat is None:
                combat = [p[4] for p in pair]
                site = pair[0][5]
        if step and (
            _evidence(root) != _evidence(now)
            or sorted(root["global_player"][:, 10]) != sorted(now["global_player"][:, 10])
        ):
            status = "reveal_or_deck_change"
            break
        if step > 0 and _quiet(now, verbs):
            status = "quiet"
            break
        if step == cap:
            break
        if int(g[0]) != turn:
            status = "turn_change"
            break
        if step == 0:
            path = action
        else:
            choice = _proceed(verbs)
            if choice is None:
                status = "non_unique"
                break
            path = paths[choice].tolist()
        row["verb"] = int(path[0][1])
        winner = _submit(pool, mirror, path, 1)
        desc = json.loads(mirror.describe_public_slot(0))
        if winner is not None:
            status = "terminal"
            break
    valid = status in {"terminal", "quiet"}
    elapsed = time.perf_counter() - start
    assert np.array_equal(pool.observe_for_slots([0])["frames"], root["frames"])
    out = {
        "viewer": viewer,
        "start": before,
        "status": status,
        "winner": winner,
        "valid": valid,
        "scores": desc["scores"] if valid else None,
        "elapsed_s": elapsed,
        "trace": trace,
    }
    if track and valid:
        entities = _heroes(desc)
        assert entities and combat and site is not None
        out.update(
            might=combat,
            alive=[p[3] == "board" for p in entities],
            controller=next(f["controller"] for f in desc["battlefields"] if f["zone_id"] == site),
        )
    return out


def _q(pool, paths, names, charm):
    # 配对续演复用同一实际世界和克隆 RNG，各方统一调用公开 tactical。
    i = next((i for i, n in enumerate(names) if "elnuk-herd" in n and n.count("riftbound:") == 1), None)
    if i is None:
        i = names.index("EndTurn")
    pool.diagnostic_copy_slots(0, [2, 3])
    actions = [(2, paths[charm]), (3, paths[i])]
    result = {"alternative": names[i], "wins": [None, None]}
    for _ in range(1200):
        winners, errors, _ = pool.step_resilient_and_fold_forced(actions, 64)
        if any(errors):
            raise ValueError(errors)
        pending = []
        for (slot, _), w in zip(actions, winners, strict=True):
            if w is None:
                pending.append(slot)
            else:
                result["wins"][slot - 2] = int(w == 0)
        if not pending:
            return result
        actions = pool.tactical_actions_for_slots(pending, temperature=0.0, epsilon=0.0)
    raise RuntimeError("续演超过上限")


def _capture(pool):
    frame = pool.observe_and_legal_batch([0], limit=4096)
    assert len(frame["model_slots"]) == 1 and frame["exhaustive"][0]
    return frame["observation"], frame["sequences"], frame["masks"]


def _cases(ext, net, encode, subset=None):
    for deck, hero in zip(("budapest-master-yi", "manila-riven"), HEROES, strict=True):
        sections = json.loads((SOURCE / f"{deck}.json").read_text(encoding="utf8"))["deck"]["sections"]
        assert sum(r["count"] for s in ("main", "chosen_champion") for r in sections[s] if r["card_id"] == hero) == 1
    pool, mirror = _pools(ext, _catalog())
    cards = pool.card_ids
    with BASELINE.open(encoding="utf-8-sig") as source:
        cases = list(csv.DictReader(source))
    results = []
    vectors = []
    for case in cases[:subset]:
        for waste in (False, True):
            if waste and case["primary_pair"] != "1":
                continue
            field, paths, names = _before_cast(pool, mirror, cards, case, waste)
            charm = next(i for i, n in enumerate(names) if "riftbound:charm" in n)
            q = _q(pool, paths, names, charm)
            if case["seed"] == "1":
                masked = _fork(pool, mirror, paths[charm])
                assert masked["status"] == "non_unique" and masked["trace"][-1]["req"] == 15
                _save("mask", masked)
                field, paths, names = _before_cast(pool, mirror, cards, case, waste)
            _submit(pool, mirror, paths[charm], 0)
            _, paths, names = _frame(pool, 0, cards)
            assert len(paths) == 1 and HEROES[1] in names[0]
            _submit(pool, mirror, paths[0], 0)
            obs, seqs, masks = _capture(pool)
            idx = next(i for i, n in enumerate(action_names(obs, seqs, cards)) if field in n)
            assert obs["frames"][0, 1] == 15
            feature = encode(net, obs, seqs, masks, idx)
            vectors.append(feature)
            result = _fork(pool, mirror, split_paths(seqs)[idx].tolist(), track=True)
            key = "waste" if waste else "base"
            assert result["scores"] == [int(case[f"{key}_score_{p}"]) for p in ("self", "opp")]
            assert result["alive"] == [not waste, waste] and result["controller"] == int(waste)
            assert result["might"] == [4 if waste else 6, 5]
            results.append(
                dict(seed=int(case["seed"]), field=field, primary=bool(int(case["primary_pair"])), q=q, **result)
            )
    _save("cases", results)
    return results, np.array(vectors)


def _chains(ext, net, encode, subset=None):
    pool, mirror = _pools(ext, SOURCE)
    cards = pool.card_ids
    entries = json.loads(MANIFEST.read_text(encoding="utf8"))
    results = []
    vectors = []
    for f in entries[:subset]:
        pool.reset_slots([(0, *f["setup"])], first_seat=f["first"])
        mirror.reset([tuple(f["setup"])], first_seat=f["first"])
        for p in f["history"]:
            if _submit(pool, mirror, p, 0) is not None:
                raise RuntimeError("预期到达下一次决策却提前终局")
        obs, seqs, masks = _capture(pool)
        names = action_names(obs, seqs, cards)
        if "Pass" not in names or not obs["global"][0, 6]:
            continue
        idx = names.index("Pass")
        result = _fork(pool, mirror, split_paths(seqs)[idx].tolist())
        if result["valid"]:
            vectors.append(encode(net, obs, seqs, masks, idx))
        results.append(dict(frame=f["id"], seed=f["seed"], top=f["top_card"], **result))
    _save("chains", results)
    return results, np.array(vectors)


def _measure():
    from tcg_ai.games.riftbound.evaluation.diagnostics.p1_probe import _encode, _load, _opening, _probe

    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(32026)
    ext = _extension()
    pool = ext.Feat4EnvPool(str(PACK), str(SOURCE), 1, known_to_viewer=True)
    model = _load(pool)
    fixtures = {
        "weights": WEIGHT,
        "pack": PACK,
        "dll": Path(ext.__file__),
        "baseline": BASELINE,
        "manifest": MANIFEST,
        "embeddings": EMB,
    }
    summary = {"sha256": {k: _digest(p) for k, p in fixtures.items()}}
    cases, case_z = _cases(ext, model, _encode)
    chains, chain_z = _chains(ext, model, _encode)
    summary["chain_status"] = dict(Counter(e["status"] for e in chains))
    summary["frames_per_second"] = {
        name: len(rows) / sum(row["elapsed_s"] for row in rows) for name, rows in (("charm", cases), ("chain", chains))
    }
    _save("timing", summary)
    summary["opening"] = _opening(ext, model)
    summary["probes"] = _probe(cases, case_z, chains, chain_z)
    np.savez_compressed(OUT / "task3_features.npz", charm=case_z, chain=chain_z)
    _save("summary", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _audit():
    # 联合动作续演按原局种子重采样，链中多帧保留在同一个抽样簇。
    def read(key):
        return json.loads((OUT / f"task3_{key}.json").read_text(encoding="utf8"))

    cases = read("cases")
    chains = [row for row in read("chains") if row["valid"]]
    prob = read("predictions")["chain"]
    rng = np.random.default_rng(32026)

    def q_stats(rows):
        wins = np.array([row["q"]["wins"] for row in rows])
        delta = wins[:, 0] - wins[:, 1]
        boot = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
        return {
            "n": len(rows),
            "charm_wins": int(wins[:, 0].sum()),
            "other_wins": int(wins[:, 1].sum()),
            "delta": float(delta.mean()),
            "ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        }

    result = {}
    for key, alive in (("normal", True), ("waste", False)):
        rows = [row for row in cases if row["primary"] and row["alive"][0] == alive]
        result[key] = {"all": q_stats(rows)}
        for action in ("EndTurn", "Play"):
            result[key][action] = q_stats([r for r in rows if r["q"]["alternative"].startswith(action)])
    y = np.array([r["start"] != r["scores"] for r in chains])
    z = np.array(prob["z"]["oof"]) > 0.5
    score = np.array(prob["score_only"]["oof"]) > 0.5
    improvement = (z == y).astype(float) - (score == y)
    _, group = np.unique([r["seed"] for r in chains], return_inverse=True)
    sizes = np.bincount(group)
    deltas = np.bincount(group, weights=improvement)
    resampled = rng.integers(len(sizes), size=(10000, len(sizes)))
    boot = deltas[resampled].sum(axis=1) / sizes[resampled].sum(axis=1)
    result["chain"] = {
        "seeds": len(sizes),
        "acc_delta": float(improvement.mean()),
        "ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "tp": int((z & y).sum()),
        "tn": int((~z & ~y).sum()),
    }
    _save("audit", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _measure()
    _audit()
