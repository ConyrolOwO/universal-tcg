"""复现主训上报的异常局，区分同一动作序列在多种支付版本下的执行结果。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from tcg_ai.common.evaluation.holdout import DEFAULT_DECKS, DEFAULT_PACK
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.training.runtime import bridge
from tcg_ai.games.riftbound.evaluation.diagnostics.payment import _read


def _native(pool, row):
    """逐请求补回自动推进动作，再将同样动作按未投影的合法集执行。"""
    pool.reset_slots([(0, *row["setup"])])
    pool.diagnostic_rune_projection(False)
    index = 0
    forced = 0
    history = []
    error = None
    winner = None
    try:
        for _ in range((len(row["decisions"]) + 1) * (row["max_forced"] + 1)):
            pool.diagnostic_rune_projection(True)
            obs, names, paths = _read(pool)
            automatic = len(paths) == 1 and forced < row["max_forced"]
            if automatic:
                wire = paths[0]
                forced += 1
            else:
                if index == len(row["decisions"]):
                    break
                wire = row["decisions"][index]
                index += 1
                forced = 0
            label = names[paths.index(wire)]
            pool.diagnostic_rune_projection(False)
            _, _, original = _read(pool)
            if wire not in original:
                raise ValueError("missing on native ballot")
            actor, req = map(int, obs["frames"][0, :2])
            history.append(
                dict(
                    req=req, actor=actor, label=label, forced=automatic, raw=len(original), legal=len(paths), wire=wire
                )
            )
            w, e = pool.step_resilient([(0, wire)])
            winner, error = w[0], e[0]
            if error or winner is not None:
                break
    except (ValueError, RuntimeError, AssertionError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        pool.diagnostic_rune_projection(True)
    return dict(
        error=error,
        winner=winner,
        submitted=index,
        requests=len(history),
        tail=history[-10:],
        same_failure=error == row["error"] and index == len(row["decisions"]),
    )


def _replay(pool, row):
    setup = row["setup"]
    limit = row["max_forced"]
    pool.reset_slots([(0, *setup)])
    winners, errors, _ = pool.fold_forced_slots([0], max_forced=limit)
    trace = []
    for i, path in enumerate(row["decisions"]):
        if errors[0] or winners[0] is not None:
            break
        label = "not enumerated"
        try:
            obs, names, paths = _read(pool)
            if path in paths:
                label = names[paths.index(path)]
            trace.append(dict(decision=i, req=int(obs["frames"][0, 1]), actor=int(obs["frames"][0, 0]), label=label))
            winners, errors, _ = pool.step_resilient_and_fold_forced([(0, path)], max_forced=limit)
        except (ValueError, RuntimeError, AssertionError) as exc:
            errors = [f"{type(exc).__name__}: {exc}"]
            break
    error = errors[0]
    return dict(
        submitted=len(trace),
        error=error,
        winner=winners[0],
        tail=trace[-12:],
        same_failure=bool(error and error == row["error"] and len(trace) == len(row["decisions"])),
    )


def _main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--dir", type=Path, required=True)
    output = cli.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", type=Path, help="在输入目录之外新建回放结果文件")
    output.add_argument("--out-dir", type=Path, help="在指定目录中新建 rejected_replay.json")
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    args = cli.parse_args()
    out = args.out or args.out_dir / "rejected_replay.json"
    if not args.dir.is_dir():
        cli.error("--dir 必须是已有的输入目录")
    if out.resolve().is_relative_to(args.dir.resolve()):
        cli.error("输出文件不能位于输入目录内")
    if out.exists():
        cli.error("输出文件已存在，请指定新路径")
    ext = bridge(training=False)
    pools = {}
    cases = []
    totals = Counter()
    for f in sorted(args.dir.glob("rejected_rank*.jsonl")):
        for entry in f.read_text(encoding="utf8").splitlines():
            row = json.loads(entry)
            rules = Feat4Rules.from_replay(row)
            keys = [rules, replace(rules, payment_version=0), replace(rules, payment_version=1)]
            result = {}
            for item in keys:
                if item not in pools:
                    pools[item] = ext.Feat4EnvPool(
                        str(args.pack),
                        str(args.decks),
                        1,
                        known_to_viewer=True,
                        enable_privileged=True,
                        use_deck_summary=True,
                        **item.pool_kwargs(),
                    )
                result[item.payment_version] = _replay(pools[item], row)
                if item.suppress_basic_runes:
                    result[item.payment_version]["native"] = _native(pools[item], row)
            totals["all"] += 1
            totals["exact"] += int(result[rules.payment_version]["same_failure"])
            totals["cross_version"] += int(all(r["same_failure"] for r in result.values()))
            totals["raw_all_versions"] += int(
                all(r.get("native", {}).get("same_failure", False) for r in result.values())
            )
            cases.append(dict(game_id=row["game_id"], original=row["error"], n=len(row["decisions"]), payments=result))
    data = dict(summary=dict(totals), cases=cases)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
    print(dict(totals))


if __name__ == "__main__":
    _main()
