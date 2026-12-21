"""同一隐藏局面、同一槽噪声的实战终局续演。"""

import argparse
import json
from collections import defaultdict

import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.l1_local as lib
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_cases import (
    OUT,
    env,
    frame,
    load_model,
    read_json,
    score_frame,
    write_json,
)
from tcg_ai.games.riftbound.evaluation.diagnostics.p0_search import prepare


def continuation(pool, case, req, forced, reps):
    """固定前缀，双方使用相同的冻结公开教师续演到真实胜负，未完成不记作平局。"""
    history = case["history"] + [t["targets"][0] for t in case["trace"][: req - 7]] + forced
    games = [dict(setup=case["setup"], history=history) for _ in range(reps)]
    prepare(pool, games)
    winners = [None] * reps
    pending = list(range(reps))
    for _ in range(1800):
        actions = pool.tactical_actions_for_slots(pending, temperature=0.65, epsilon=0.025)
        results, errors, _ = pool.step_resilient_and_fold_forced(actions, max_forced=64)
        if any(errors):
            raise ValueError(errors)
        pending = []
        for (i, _), winner in zip(actions, results, strict=True):
            if winner is None:
                pending.append(i)
            else:
                winners[i] = int(winner)
        if not pending:
            return winners
    raise RuntimeError("续演超过上限")


def all_returns(ext, reps):
    """按同一精确首步去重，并保留一步、完整占场和完整拉杀对照。"""
    pools = {}
    jobs = defaultdict(dict)
    for directory in ("p0", "quiet_matrix"):
        for f in sorted((OUT / directory).glob("*.json")):
            for r in json.loads(f.read_text(encoding="utf8")):
                key = (r["variant"], r["seed"], r["req"])
                jobs[key][r["group"] + ":" + str(r["q"])] = [r["best"]]
    output = OUT / "terminal.jsonl"
    done = {}
    if output.exists():
        for line in output.read_text(encoding="utf8").splitlines():
            item = json.loads(line)
            if item["reps"] == reps:
                done[item["id"]] = item["winners"]
    with output.open("a", encoding="utf8") as f:
        for c in read_json("relay_cases.json"):
            var = c["variant"]
            if var not in pools:
                pools[var] = env(ext, reps, var)
            for req in (13, 7):
                key = (var, c["seed"], req)
                arms = jobs[key]
                target = [t["targets"][0] for t in c["trace"][req - 7 :]]
                arms["target_one"] = target[:1]
                arms["target_complete"] = target
                if req == 7:
                    arms["claim_only"] = target[:6]
                else:
                    arms["cast_field"] = target[:3]
                for steps in arms.values():
                    signature = json.dumps([*key, steps], separators=(",", ":"))
                    if signature in done:
                        continue
                    winners = continuation(pools[var], c, req, steps, reps)
                    done[signature] = winners
                    row = dict(
                        id=signature, variant=var, seed=c["seed"], req=req, steps=steps, reps=reps, winners=winners
                    )
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                if c["seed"] % 10 == 1:
                    print(key, len(done), flush=True)
    rows = []
    for (var, seed, req), arms in jobs.items():
        for group, steps in arms.items():
            signature = json.dumps([var, seed, req, steps], separators=(",", ":"))
            w = done[signature]
            rows.append(dict(variant=var, seed=seed, req=req, group=group, winners=w, rate=w.count(0) / len(w)))
    write_json("returns.json", rows)


@torch.inference_mode()
def free_play(ext):
    """从 req 7 开始按双方冻结纯网贪心完整执行 T5，区分指定起点与自行施法。"""
    rows = []
    p = env(ext)
    for anchor in (False, True):
        model = load_model(ext, anchor)
        for c in read_json("relay_cases.json"):
            if c["variant"] != "base":
                continue
            prepare(p, [c], 7)
            steps = []
            for _ in range(150):
                o, ps, names, b = frame(p)
                if o["global"][0, 0] != 5:
                    break
                j = 0
                if len(ps) > 1:
                    lp, _ = score_frame(model, o, b["sequences"], b["masks"])
                    j = int(lp.argmax())
                steps.append((int(o["frames"][0, 0]), names[j]))
                if p.step([(0, ps[j])])[0] is not None:
                    break
            else:
                raise RuntimeError("T5 超出上限")
            rows.append(
                dict(
                    anchor=anchor,
                    seed=c["seed"],
                    steps=steps,
                    charm=any(a == 0 and n.startswith("Play ") and "charm" in n for a, n in steps),
                )
            )
        print("greedy", anchor, len(rows), sum(r["charm"] for r in rows if r["anchor"] == anchor), flush=True)
    write_json("free.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--reps", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ext = lib.local_bridge()
    if args.free:
        free_play(ext)
    else:
        all_returns(ext, args.reps)
