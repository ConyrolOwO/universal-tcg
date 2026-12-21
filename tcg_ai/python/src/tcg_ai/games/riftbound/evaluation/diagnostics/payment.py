"""V136 自动支付双版本同进程对照与同版原生回放审计"""

import hashlib
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_PACK, ROOT, bridge
from tcg_ai.common.features.rules import Feat4Rules, replay_native
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, split_paths

OUT = ROOT / "target/v5-g0-impl"
DLL = ROOT / "tcg_ai/bridge/target-l1/release/_tcg_ai_bridge.dll"


def _read(pool):
    obs = pool.observe()
    seq = pool.legal_sequences(0, 4096)
    if not seq["exhaustive"]:
        raise RuntimeError("支付局面未完整枚举")
    names = action_names(obs, seq, pool.card_ids)
    return obs, names, [p.tolist() for p in split_paths(seq)]


def _digest(obs, legal):
    h = hashlib.sha256(json.dumps(legal).encode())
    for key, array in sorted(obs.items()):
        a = np.asarray(array)
        h.update(f"{key} {a.shape} {a.dtype}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _run(pool, record, taps, recycled):
    replay_native(pool, record)
    trace = []
    obs, names, legal = _read(pool)
    for match in [
        *taps,
        *([f"ResourceRecycle #{recycled} "] if recycled else []),
        "riftbound:sprite-fountain",
        "Pass",
        "Pass",
    ]:
        # 横置后原生指针重排，始终枚举当前请求中的第 k 种横置。
        if isinstance(match, int):
            idx = [i for i, n in enumerate(names) if n.startswith("ResourceTap ")][match]
        else:
            idx = next(i for i, n in enumerate(names) if match in n)
        trace.append({"frame": _digest(obs, legal), "action": names[idx], "wire": legal[idx]})
        pool.step([(0, legal[idx])])
        obs, names, legal = _read(pool)
    assert "EndTurn" in names and obs["frames"][0, 0] == 1 and obs["global"][0, 0] == 4
    row = [
        (pool.card_ids[int(t[4])].split(":")[1], int(e[10]))
        for t, e in zip(obs["token_header"], obs["entity_dyn"], strict=True)
        if e[8] and e[9]
    ]
    ready = sorted(name for name, tapped in row if not tapped)
    plays = sorted(n.split("riftbound:")[1].split()[0] for n in names if n.startswith("Play "))
    after = {
        "trace": trace,
        "end": _digest(obs, legal),
        "ready": ready,
        "runes": row,
        "janna": "janna-savior" in plays,
        "playable": plays,
        "legal": names,
        "steps_in_turn": int(obs["global"][0, 7]),
        "history_event": obs["history_event"].tolist(),
    }
    if after["janna"]:
        path = legal[next(i for i, n in enumerate(names) if "riftbound:janna-savior" in n)]
        pool.step([(0, path)])
        after["janna_submitted"] = path
    return after, obs


def _probe(pool, record):
    enabled = bool(pool.payment_version)
    paths = [([], None)] + [([i], None) for i in range(5)]
    paths += [(list(pair), r) for pair in itertools.product(range(5), range(4)) for r in (None, 13, 14)]
    records = []
    root_obs = None
    for taps, recycled in paths:
        run, obs = _run(pool, record, taps, recycled)
        replay, _ = _run(pool, record, taps, recycled)
        assert run == replay
        if root_obs is None:
            root_obs = obs
        run["changed_vs_direct"] = [k for k in sorted(obs) if not np.array_equal(obs[k], root_obs[k])]
        records.append(run)
    assert len(records[0]["ready"]) == (3 if enabled else 2)
    assert records[0]["janna"] == enabled
    assert ("janna_submitted" in records[0]) == enabled
    assert records[4]["janna"] and not records[6]["janna"]
    assert len(records) == 66
    return records


def _search_continuation(ext, pool, record, direct):
    # 在单世界探针中沿已验证的原生三步检查抽样和后继克隆是否继承支付版本。
    replay_native(pool, record)
    search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=1, seed=100, options={"sims_per_world": 4})
    for step in direct["trace"]:
        wave = search.observe_leaves()
        slot, leaf, kind, width, _, _ = wave["rows"][0]
        assert kind == "enumerate"
        paths = [p.tolist() for p in split_paths(wave["sequences"])]
        i = paths.index(step["wire"])
        logits = [math.log(1e-8)] * width
        logits[i] = math.log(1 - (width - 1) * 1e-8)
        search.apply_leaf_evaluations([(slot, leaf, 0.0, logits, [])])
    last = search.observe_leaves()
    obs = last["observation"]
    assert action_names(obs, last["sequences"], pool.card_ids) == direct["legal"]
    ready = sum(bool(e[8] and e[9] and not e[10]) for e in obs["entity_dyn"])
    assert ready == len(direct["ready"])
    return ready


def audit_payment(ext, pack, decks, out=None):
    """以同一开局核验 V0、V1 报价、实际提交和回放

    Args:
        ext: 已校验的 feat4 扩展。
        pack: V136 实包路径。
        decks: 赛事牌表目录。
        out: 可选的逐路径回放输出目录。

    Returns:
        双版本对照统计及典型路径。
    """
    pools = [
        ext.Feat4EnvPool(str(pack), str(decks), 1, known_to_viewer=True, **Feat4Rules(payment_version=i).pool_kwargs())
        for i in (0, 1)
    ]
    record = {"decks": ["manila-07", "manila-12"], "seed": 307, "first_seat": 0, "history": []}
    replay_native(pools[0], record)
    for _ in range(20):
        move = pools[0].tactical_actions_for_slots([0], 0.65, 0.05)
        record["history"].append(np.asarray(move[0][1]).tolist())
        pools[0].step(move)
    assert hashlib.sha256(json.dumps(record["history"]).encode()).hexdigest() == (
        "a016889a8df16af39522ec3cc00c28c5b4e42526d72aaad63f5fff37cd7548b4"
    )
    runs = []
    search_ready = []
    for version, pool in enumerate(pools):
        meta = {**record, "action_rules": Feat4Rules(payment_version=version).metadata()}
        records = _probe(pool, meta)
        search_ready.append(_search_continuation(ext, pool, meta, records[0]))
        runs.append(records)
        if out is not None:
            data = {**meta, "records": records, "replay_identical": len(records)}
            (out / f"a_payment_{version}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    old, new = runs
    assert old[0]["trace"][0]["frame"] == new[0]["trace"][0]["frame"]
    assert new[0]["legal"] == new[4]["legal"] and new[0]["runes"] == new[4]["runes"]
    assert "history_event" in new[4]["changed_vs_direct"]
    assert [new[i]["steps_in_turn"] for i in (0, 4, 6)] == [3, 4, 5]
    assert [sum(r["janna"] for r in run) for run in runs] == [32, 36]
    assert all(a["end"] == b["end"] for a, b in zip(old[6:], new[6:], strict=True))
    return {
        "pack_sha256": hashlib.sha256(Path(pack).read_bytes()).hexdigest(),
        "rule_only": True,
        "root_equal": True,
        "search_ready": search_ready,
        "fixed_two_taps_unchanged": len(old) - 6,
        "path_comparisons": [
            {
                "action_rules": Feat4Rules(payment_version=flag).metadata(),
                "replay_exact": len(run),
                "trace_sha256": hashlib.sha256(json.dumps(run, sort_keys=True).encode()).hexdigest(),
                "janna": sum(r["janna"] for r in run),
                "ready_color_groups": sorted({tuple(r["ready"]) for r in run}),
                "playable_groups": sorted({tuple(r["playable"]) for r in run}),
                "direct": run[0],
                "mind_first": run[4],
                "two_calm_first": run[6],
            }
            for flag, run in enumerate(runs)
        ],
    }


def _main():
    if Path(os.environ["TCG_FEAT4_EXTENSION"]).resolve(strict=True) != DLL.resolve(strict=True):
        raise ValueError("仅允许 target-l1 实验扩展")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = audit_payment(bridge(training=False), DEFAULT_PACK, DEFAULT_DECKS, OUT)
    (OUT / "a_payment.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    for row in summary["path_comparisons"]:
        print(row["action_rules"], row["replay_exact"], row["janna"], row["ready_color_groups"], row["playable_groups"])


if __name__ == "__main__":
    _main()
