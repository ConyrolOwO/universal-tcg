"""利用原生合法候选复制规则状态，对同一个隐藏世界执行成对续局和目标互换。"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

import tcg_ai.games.riftbound.evaluation.diagnostics.chain_runtime as d
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import (
    contrast,
    greedy_leaf,
    label_paired,
    load_frame,
    score_frame,
    split_paths,
)


def _restore(pool, f):
    a, b, seed = f["setup"]
    pool.reset_slots([(0, a, b, seed)], first_seat=f["first"])
    for p in f["history"]:
        pool.step([(0, p)])


def _legacy_action(pool, slot, path):
    kind, vals = pool.decode(slot, path)
    if kind in ("option", "amount"):
        return kind, vals[0]
    if kind == "allocate":
        return kind, list(zip(vals[::2], vals[1::2], strict=True))
    return kind, vals


def _all_pass(sim, old, f):
    a, b, seed = f["setup"]
    sim.reset_slots([(0, a, b, seed)], first_seat=f["first"])
    old.reset([(a, b, seed)], first_seat=f["first"])
    for path in f["history"]:
        native = _legacy_action(sim, 0, path)
        res = old.step([native])
        if res["errors"][0] is not None:
            raise RuntimeError(f"原生观察器回放失败 {f['id']} {res['errors'][0]}")
        sim.step([(0, path)])
    desc = json.loads(old.describe_public_slot(0))
    if not desc.get("chain"):
        return {"status": "no_chain"}
    if int(desc["active_seat"]) != f["actor"]:
        raise ValueError(f"清栈观察席不同 {f['id']}")
    start = desc["scores"]
    first_item = desc["chain"][-1]
    target_rows = first_item["targets"]
    # 以不变的链项 ID + 原生目标序号为同一实体记录每个观察席自己的句柄。
    seen_alias = {}

    def remember(view):
        seat = view.get("active_seat")
        if seat is None:
            seat = view.get("turn_seat")
        for item in view.get("chain", []):
            if item["id"] != first_item["id"]:
                continue
            for idx, target in enumerate(item["targets"]):
                if (
                    "handle" in target
                    and idx < len(target_rows)
                    and target.get("card_id") == target_rows[idx].get("card_id")
                ):
                    seen_alias[seat, idx] = target["handle"]

    remember(desc)
    # 观察句柄随观察者改变，因此死亡用可见弃牌堆实体核验，并区分移出战场与死亡。
    root_candidates = {c["idx"] for c in desc.get("candidates", []) if c.get("action_kind") == "Pass"}
    status = "depth_cap"
    winner = None
    for step in range(96):
        if not desc.get("chain"):
            status = "cleared"
            break
        available = sim.legal_sequences(0, 8192)
        paths = split_paths(available)
        passes = [p for p in paths if int(p[0, 1]) == 1]
        if passes:
            path = passes[0].tolist()
        elif available["exhaustive"] and len(paths) == 1:
            path = paths[0].tolist()
        else:
            status = "requires_nonpass_choice"
            break
        native = _legacy_action(sim, 0, path)
        if step == 0 and passes and (native[0] != "option" or native[1] not in root_candidates):
            raise RuntimeError("清栈起点两适配器的 Pass 不一致")
        res = old.step([native])
        if res["errors"][0] is not None:
            raise RuntimeError(res["errors"][0])
        [winner] = sim.step([(0, path)])
        if bool(res["done"][0]) != (winner is not None):
            raise RuntimeError("清栈终局锁步不一致")
        if winner is not None:
            status = "terminal"
            try:
                desc = json.loads(old.describe_public_slot(0))
            except (RuntimeError, ValueError):
                desc = {}
            break
        desc = json.loads(old.describe_public_slot(0))
        remember(desc)
    end = desc.get("scores")
    final_seat = desc.get("active_seat")
    if final_seat is None:
        final_seat = desc.get("turn_seat")
    board = {(c.get("handle"), c.get("card_id")) for c in desc.get("board", [])}
    discarded = {(c.get("handle"), c.get("card_id")) for z in desc.get("zones", []) for c in z.get("discard", [])}
    banished = {(c.get("handle"), c.get("card_id")) for z in desc.get("zones", []) for c in z.get("banish", [])}
    targets = []
    for idx, initial in enumerate(target_rows):
        alias = seen_alias.get((final_seat, idx))
        witness = (alias, initial.get("card_id"))
        if alias is None:
            state = "unknown_viewer"
        elif witness in board:
            state = "on_board"
        elif witness in discarded:
            state = "discard"
        elif witness in banished:
            state = "banish"
        else:
            state = "unknown_or_other_zone"
        targets.append(
            {
                "root_handle": initial.get("handle"),
                "card": initial.get("card_id"),
                "final_viewer": final_seat,
                "final_handle": alias,
                "state": state,
            }
        )
    return {
        "status": status,
        "winner": winner,
        "scores_before": start,
        "scores_after": end,
        "score_delta": None if end is None else [b - a for a, b in zip(start, end, strict=True)],
        "targets": targets,
    }


def _paired(pool, ref, paths, rep_start, rep_end):
    # 两个池中同一重复使用同一槽编号。Rust 冻结教师的选择噪声是 request 与 slot id 的确定函数。
    root_rep = list(range(rep_start + 1, rep_end + 1))
    results = []
    for side, env in enumerate((pool, ref)):
        env.diagnostic_copy_slots(0, root_rep)
        chosen = [(s, paths[side]) for s in root_rep]
        winners = {}
        for _ in range(1800):
            value, errors, _forced = env.step_resilient_and_fold_forced(chosen, 64)
            if any(errors):
                raise RuntimeError(f"续局桥接错误 {errors}")
            pending = []
            for (slot, _), w in zip(chosen, value, strict=True):
                if w is None:
                    pending.append(slot)
                else:
                    winners[slot] = int(w)
            if not pending:
                break
            chosen = env.tactical_actions_for_slots(pending, temperature=0.65, epsilon=0.025)
        if len(winners) != len(root_rep):
            raise RuntimeError("续局未达规则终局，不能转为平局")
        results.append([winners[i] for i in root_rep])
    return np.asarray(results, dtype=int)


def _metrics(rows):
    def calculate(items):
        total = neg = pos = rescues = mass = 0.0
        for r in items:
            actions = r["actions"]
            total += 1
            mass += sum(a["p"] for a in actions)
            neg += sum(a["p"] * -a["delta"] for a in actions if a["label"] == "negative")
            pos_actions = [a for a in actions if a["label"] == "positive"]
            if pos_actions:
                pos += 1
                rescues += int(any(a["index"] == r["top_leaf"] for a in pos_actions))
        return [
            neg / total if total else None,
            rescues / pos if pos else None,
            mass / total if total else None,
            int(pos),
        ]

    point = calculate(rows)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["seed"]].append(r)
    seeds = list(grouped)
    intervals = [None] * 2
    if seeds:
        rng = np.random.default_rng(4512)
        boot = [
            calculate([r for seed in rng.choice(seeds, len(seeds)) for r in grouped[seed]])[:2] for _ in range(1000)
        ]
        for k in range(2):
            vals = [r[k] for r in boot if r[k] is not None]
            if vals:
                intervals[k] = np.quantile(vals, [0.025, 0.975]).tolist()
    return {
        "frames": len(rows),
        "negative_regret_tested_lower_bound": point[0],
        "greedy_positive_rescue_rate": point[1],
        "tested_probability_mass": point[2],
        "n_positive_frames": point[3],
        "seed_cluster_intervals": intervals,
    }


def run_forks(ext, out, manifest, net):
    """按配对终局差给每个完整反应叶归类，逐根保存可恢复结果

    Args:
        ext: 已验证的独立 feat4 扩展。
        out: 原始帧和诊断 JSON 所在目录。
        manifest: 以帧标识为键的原局重放记录。
        net: 已冻结并切换到 eval 模式的公开模型。
    """
    active = d._pool(ext, 65)
    ref = d._pool(ext, 65)
    mirror = d._pool(ext)
    old = ext.RiftboundEnvPool(
        str(d.PACK),
        str(d.ROOT / "tcg_database/games/riftbound/decks/tournament"),
        1,
        fold_forced_single=False,
        fold_equivalent_runes=False,
        expose_mulligan=True,
    )
    pending = out / "chain_forks.json"
    done = json.loads(pending.read_text(encoding="utf8")) if pending.exists() else []
    seen = {r["id"] for r in done}
    for f in manifest.values():
        if f["id"] in seen or not (f.get("sample") or f.get("flip_group")):
            continue
        obs, seqs, masks, _ = load_frame(out / f["file"])
        lp, _ = score_frame(net, obs, seqs, masks)
        pr = np.exp(lp)
        c = contrast(lp, seqs, obs)
        paths = split_paths(seqs)
        passed = c["pass_indices"]
        if len(passed) != 1:
            raise ValueError("不唯一 Pass 根")
        truth = _all_pass(mirror, old, f)
        row = {
            "id": f["id"],
            "seed": f["seed"],
            "tags": f["tags"],
            "sample": bool(f.get("sample")),
            "all_pass_outcome": truth,
            "top_leaf": greedy_leaf(pr, seqs),
            "actions": [],
        }
        if c["react_indices"]:
            _restore(active, f)
            _restore(ref, f)
        for i in c["react_indices"]:
            deltas = []
            for start, end in [(0, 8), (8, 32), (32, 64)]:
                res = _paired(active, ref, [paths[i].tolist(), paths[passed[0]].tolist()], start, end)
                deltas.extend(
                    (np.equal(res[0], f["actor"]).astype(int) - np.equal(res[1], f["actor"]).astype(int)).tolist()
                )
                stat = label_paired(deltas)
                if stat["label"] != "uncertain":
                    break
            row["actions"].append({"index": i, "p": float(pr[i]), **stat, "paired_delta": deltas})
        done.append(row)
        d._write(pending, done)
        if len(done) % 10 == 0:
            print("completed roots", len(done), flush=True)


def run_flips(ext, out, manifest, net):
    """从同一规则前缀选择另一个合法目标，重编码响应窗口

    Args:
        ext: 已验证的独立 feat4 扩展。
        out: 原始帧和诊断 JSON 所在目录。
        manifest: 以帧标识为键的原局重放记录。
        net: 已冻结并切换到 eval 模式的公开模型。
    """
    pool = d._pool(ext)
    pairs = []
    for f in list(manifest.values()):
        if not f.get("sample") or f.get("bucket") != "hostile_target":
            continue
        obs, ss, mm, _ = load_frame(out / f["file"])
        orig = (obs, ss, mm)
        h = f["history"]
        for pos in range(len(h) - 1, max(-1, len(h) - 10), -1):
            action = np.asarray(h[pos])
            if int(action[0, 1]) not in (5, 6, 7, 21, 23):
                continue
            _restore(pool, {**f, "history": h[:pos]})
            siblings = split_paths(pool.legal_sequences(0, 8192))
            found = False
            for sibling in siblings:
                if (
                    sibling.shape != action.shape
                    or not np.array_equal(sibling[:, 0], action[:, 0])
                    or int(sibling[0, 1]) != action[0, 1]
                ):
                    continue
                changed = np.flatnonzero(sibling[:, 1] != action[:, 1])
                if len(changed) != 1 or sibling[changed[0], 0] != 1:
                    continue
                if action[0, 1] in (5, 6, 7) and changed[0] == 1:
                    continue
                _restore(pool, {**f, "history": h[:pos]})
                replay = [sibling.tolist(), *h[pos + 1 :]]
                try:
                    for p in replay:
                        if pool.step([(0, p)])[0] is not None:
                            break
                    alt = d._read(pool)
                except ValueError as exc:
                    if "collision" in str(exc):
                        raise
                    continue
                if alt is None:
                    continue
                info = d._classify(*alt[:2], pool.card_ids)
                if (
                    not info
                    or not info["target_tokens"]
                    or info["top_card"] != f["top_card"]
                    or int(alt[0]["frames"][0, 0]) != f["actor"]
                ):
                    continue

                def sel(view, ids):
                    return sorted(
                        (bool(view["entity_dyn"][i, 8]), int(view["token_header"][i, 4]), int(view["entity_dyn"][i, 0]))
                        for i in ids
                    )

                before = sel(obs, f["target_tokens"])
                after = sel(alt[0], info["target_tokens"])
                if (
                    before == after
                    or not any(x[0] for x in before)
                    or not (any(not x[0] for x in after) or sum(x[2] for x in after) < sum(x[2] for x in before))
                ):
                    continue
                key = f["id"] + "_legal_target_swap"
                newf = {
                    **f,
                    **info,
                    "id": key,
                    "history": [*h[:pos], *replay],
                    "sample": False,
                    "flip_group": f["id"],
                    "tags": ["legal_target_swap", *info["tags"]],
                }
                d._persist(out, manifest, key, newf, alt, pool.card_ids)
                # 优先保留根动作/胜率观测；动作最优性由独立配对胜负判号。
                measures = []
                for o, s, m in [orig, alt]:
                    leaf_logp, v = score_frame(net, o, s, m)
                    c = contrast(leaf_logp, s, o)
                    measures.append(
                        {
                            "v_pub": v,
                            "log_odds": c["log_odds"],
                            "top_leaf": c["top_leaf"],
                            "top_is_react": c["top_leaf"] in c["react_indices"],
                        }
                    )
                pairs.append(
                    {
                        "kind": "engine_legal_target",
                        "left": f["id"],
                        "right": key,
                        "from": before,
                        "to": after,
                        "change_at": pos,
                        "results": measures,
                        "variant_path": sibling.tolist(),
                        "original_path": action.tolist(),
                    }
                )
                found = True
                break
            if found:
                break
    d._write(out / "chain_flips.json", pairs)


def _relabel(row):
    deltas = row["paired_delta"]
    for n in (8, 32, 64):
        if len(deltas) >= n:
            stat = label_paired(deltas[:n])
            if stat["label"] != "uncertain":
                return stat
    return label_paired(deltas)


def target_pairs(ext, out, manifest, net, *, holdout=False):
    """核对目标选择者对同意图两个目标的概率与配对终局收益

    Args:
        ext: 已验证的独立 feat4 扩展。
        out: 原始帧和诊断 JSON 所在目录。
        manifest: 以帧标识为键的原局重放记录。
        net: 已冻结并切换到 eval 模式的公开模型。
        holdout: 为真时使用与初筛独立的 64 个续策噪声样本。
    """
    pairs = json.loads((out / "chain_flips.json").read_text(encoding="utf8"))
    pool = d._pool(ext, 129 if holdout else 65)
    ref = d._pool(ext, 129 if holdout else 65)
    path = out / ("chain_target_holdout.json" if holdout else "chain_target_decisions.json")
    done = json.loads(path.read_text(encoding="utf8")) if path.exists() else []
    visited = {r["left"] for r in done}
    for pair in pairs:
        if pair["left"] in visited:
            continue
        f = manifest[pair["left"]]
        parent = {**f, "history": f["history"][: pair["change_at"]]}
        _restore(pool, parent)
        _restore(ref, parent)
        obs, seqs, masks = d._read(pool)
        lp, _ = score_frame(net, obs, seqs, masks)
        choices = [pair["original_path"], pair["variant_path"]]
        rows = split_paths(seqs)
        idx = [next(i for i, r in enumerate(rows) if r.tolist() == p) for p in choices]
        actor = int(obs["frames"][0, 0])
        deltas = []
        for start, end in [(64, 128)] if holdout else [(0, 8), (8, 32), (32, 64)]:
            winners = _paired(pool, ref, choices, start, end)
            deltas.extend((np.equal(winners[0], actor).astype(int) - np.equal(winners[1], actor).astype(int)).tolist())
            stat = label_paired(deltas, fixed_holdout=holdout)
            if stat["label"] != "uncertain":
                break
        predicted = int(lp[idx[0]] < lp[idx[1]])
        picked = greedy_leaf(np.exp(lp), seqs)
        done.append(
            {
                "left": pair["left"],
                "right": pair["right"],
                "seed": f["seed"],
                "actor": actor,
                "indices": idx,
                "n_all_targets": len(rows),
                "p": np.exp(lp[idx]).tolist(),
                "greedy": picked,
                "pair_preferred": predicted,
                "paired_delta": deltas,
                **stat,
                "incorrect_pairwise": None
                if stat["label"] == "uncertain"
                else predicted != int(stat["label"] == "negative"),
                "actual_mistarget": None
                if picked not in idx or stat["label"] == "uncertain"
                else idx.index(picked) != int(stat["label"] == "negative"),
            }
        )
        d._write(path, done)


def finish_summary(ext, out, manifest, net):
    """按固定置信规则汇总响应、目标选择、清栈与语义翻转

    Args:
        ext: 已验证的独立 feat4 扩展。
        out: 原始帧和诊断 JSON 所在目录。
        manifest: 以帧标识为键的原局重放记录。
        net: 已冻结并切换到 eval 模式的公开模型。
    """
    rows = json.loads((out / "chain_forks.json").read_text(encoding="utf8"))
    for r in rows:
        f = manifest[r["id"]]
        obs, se, ma, _ = load_frame(out / f["file"])
        lp, _ = score_frame(net, obs, se, ma)
        r["top_leaf"] = greedy_leaf(np.exp(lp), se)
        for a in r["actions"]:
            a.pop("target_template", None)
            a.update(_relabel(a))
    d._write(out / "chain_forks.json", rows)
    byid = {r["id"]: r for r in rows}
    dp = json.loads((out / "chain_target_decisions.json").read_text(encoding="utf8"))
    flips = json.loads((out / "chain_flips.json").read_text(encoding="utf8"))
    classified = []

    def preference(row):
        if any(a["label"] == "positive" for a in row["actions"]):
            return "react"
        if row["actions"] and all(a["label"] == "negative" for a in row["actions"]):
            return "pass"
        return None

    for pair in flips:
        a, b = (byid[k] for k in (pair["left"], pair["right"]))
        labels = [preference(a), preference(b)]
        if all(labels) and labels[0] != labels[1]:
            correct = all(
                (
                    "react"
                    if any(a["index"] == r["top_leaf"] for a in r["actions"])
                    else "pass"
                    if (r["top_leaf"] in _split_pass(manifest[r["id"]], out))
                    else "other"
                )
                == label
                for label, r in zip(labels, (a, b), strict=True)
            )
        else:
            correct = None
        raw_choices = [any(a["index"] == r["top_leaf"] for a in r["actions"]) for r in (a, b)]
        classified.append(
            {
                "left": pair["left"],
                "right": pair["right"],
                "truth": labels,
                "raw_react_switch": raw_choices[0] != raw_choices[1],
                "correct": correct,
            }
        )
    anchors = []
    mirror = d._pool(ext)
    old = ext.RiftboundEnvPool(
        str(d.PACK),
        str(d.ROOT / "tcg_database/games/riftbound/decks/tournament"),
        1,
        fold_forced_single=False,
        fold_equivalent_runes=False,
        expose_mulligan=True,
    )
    for row in rows:
        row["all_pass_outcome"] = _all_pass(mirror, old, manifest[row["id"]])
    d._write(out / "chain_forks.json", rows)
    for f in manifest.values():
        if "anchor" in f["tags"]:
            anchors.append({"id": f["id"], **_all_pass(mirror, old, f)})
    samples = [r for r in rows if r["sample"]]
    fixed_path = out / "chain_target_holdout.json"
    fixed = json.loads(fixed_path.read_text(encoding="utf8")) if fixed_path.exists() else []
    target_values = [r["actual_mistarget"] for r in dp if r["actual_mistarget"] is not None]
    resp_values = [r["correct"] for r in classified if r["correct"] is not None]

    def mean_ci(values):
        return {"n": len(values), "success": int(sum(values)), "fraction": float(np.mean(values)) if values else None}

    report = {
        "continuation": "frozen tactical (.65, .025), same RNG by request and replicate slot",
        "worlds": "conditional on each original hidden world, distinct independent seeds across original games",
        "anchor_all_pass": anchors,
        "summary": _metrics(samples),
        "by_bucket": {b: _metrics([r for r in samples if r["id"].startswith(b)]) for b in d.BUCKETS},
        "engine_target_pairs": len(dp),
        "raw_token_greedy_react_switch": mean_ci([r["raw_react_switch"] for r in classified]),
        "independent_fixed64_mistarget": mean_ci(
            [r["actual_mistarget"] for r in fixed if r["actual_mistarget"] is not None]
        ),
        "independent_fixed64_pairwise": mean_ci(
            [r["incorrect_pairwise"] for r in fixed if r["incorrect_pairwise"] is not None]
        ),
        "actual_mistarget": mean_ci(target_values),
        "pairwise_mistarget": mean_ci([r["incorrect_pairwise"] for r in dp if r["incorrect_pairwise"] is not None]),
        "decision_flip": mean_ci(resp_values),
        "target_flips": classified,
        "zero_bridge_collisions": True,
    }
    d._write(out / "chain_fork_summary.json", report)


def _split_pass(frame, out):
    """从原始合法叶中读取所有 Pass 索引。"""
    _, s, _, _ = load_frame(out / frame["file"])
    return {i for i, p in enumerate(split_paths(s)) if p[0, 1] == 1}
