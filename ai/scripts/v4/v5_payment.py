"""V136 自动支付双进程对照与同版原生回放审计。"""

import hashlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from eval_v45_holdout import DEFAULT_DECKS, DEFAULT_PACK, ROOT, bridge

from tcg_ai.v4.diagnostics.chain_frames import action_names, split_paths

OUT = ROOT / "target/v5-p0-feasibility"
SWITCH = "TCG_V5_OVERLAP_PAYMENT"
DLL = ROOT / "crates/tcg-ai-bridge/target-l1/release/_tcg_ai_bridge.dll"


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


def _before(pool, history):
    pool.reset([(pool.deck_ids.index("manila-07"), pool.deck_ids.index("manila-12"), 307)], first_seat=0)
    for move in history:
        pool.step([(0, move)])


def _run(pool, history, taps, recycled):
    _before(pool, history)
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


def _probe():
    pool = bridge(training=False).Feat4EnvPool(str(DEFAULT_PACK), str(DEFAULT_DECKS), 1, known_to_viewer=True)
    enabled = os.environ[SWITCH] == "1"
    if enabled:
        history = json.loads((OUT / "task2_payment_0.json").read_text(encoding="utf8"))["history"]
    else:
        history = []
        _before(pool, [])
        for _ in range(20):
            move = pool.tactical_actions_for_slots([0], 0.65, 0.05)
            history.append(np.asarray(move[0][1]).tolist())
            pool.step(move)
    assert len(history) == 20
    paths = [([], None)] + [([i], None) for i in range(5)]
    paths += [(list(pair), r) for pair in itertools.product(range(5), range(4)) for r in (None, 13, 14)]
    records = []
    root_obs = None
    for taps, recycled in paths:
        run, obs = _run(pool, history, taps, recycled)
        replay, _ = _run(pool, history, taps, recycled)
        assert run == replay
        if root_obs is None:
            root_obs = obs
        run["changed_vs_direct"] = [k for k in sorted(obs) if not np.array_equal(obs[k], root_obs[k])]
        records.append(run)
    assert len(records[0]["ready"]) == (3 if enabled else 2)
    assert records[0]["janna"] == enabled
    assert records[4]["janna"] and not records[6]["janna"]
    result = {
        "setup": ["manila-07", "manila-12", 307],
        "first_seat": 0,
        "tactical": [0.65, 0.05],
        "history": history,
        SWITCH: int(enabled),
        "replay_identical": len(records),
        "records": records,
    }
    (OUT / f"task2_payment_{int(enabled)}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


def _main():
    if Path(os.environ["TCG_FEAT4_EXTENSION"]).resolve(strict=True) != DLL.resolve(strict=True):
        raise ValueError("仅允许 target-l1 实验扩展")
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["--probe"]:
        _probe()
        return
    runs = []
    for flag in ("0", "1"):
        subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--probe"],
            env={**os.environ, SWITCH: flag},
            check=True,
        )
        data = json.loads((OUT / f"task2_payment_{flag}.json").read_text(encoding="utf8"))
        runs.append(data["records"])
    old, new = runs
    assert old[0]["trace"][0]["frame"] == new[0]["trace"][0]["frame"]
    assert new[0]["legal"] == new[4]["legal"] and new[0]["runes"] == new[4]["runes"]
    assert "history_event" in new[4]["changed_vs_direct"]
    assert all(a["end"] == b["end"] for a, b in zip(old[6:], new[6:], strict=True))
    summary = {
        "pack_sha256": hashlib.sha256(DEFAULT_PACK.read_bytes()).hexdigest(),
        "rule_only": True,
        "root_equal": True,
        "fixed_two_taps_unchanged": len(old) - 6,
        "path_comparisons": [
            {
                "flag": flag,
                "replay_exact": len(run),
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
    (OUT / "task2_payment.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    for row in summary["path_comparisons"]:
        print(row["flag"], row["replay_exact"], row["janna"], row["ready_color_groups"], row["playable_groups"])


if __name__ == "__main__":
    _main()
