"""从合法开局构造同回合、同一 Nasus、同一战场的赛点对照。"""

from __future__ import annotations

from math import sqrt

import numpy as np

from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, label_paired, split_paths
from tcg_ai.games.riftbound.evaluation.diagnostics.l1_local import world_pool


def _construct(ext, seed, leave_at, attack_turn):
    """让同一只 Nasus 提前或延迟撤场，等待相同回合再征服。"""
    pool = world_pool(ext, 1)
    deck = pool.deck_ids.index("shanghai-nasus")
    pool.reset([(deck, deck, seed)], first_seat=0)
    nasus = "riftbound:nasus-ascended"
    target_def = pool.card_ids.index(nasus)
    stage = "deploy"
    history = []
    departed = None
    for _ in range(220):
        o = pool.observe()
        h, e = o["token_header"], o["entity_dyn"]
        top = np.flatnonzero((h[:, 0] == 11) & (e[:, 5] == 1) & (e[:, 15] == 1) & (h[:, 4] == target_def))
        turn = int(o["global"][0, 0])
        seat = int(o["frames"][0, 0])
        packed = pool.legal_sequences(0, 4096)
        if not packed["exhaustive"]:
            return None, "enumeration_limit"
        paths = split_paths(packed)
        if stage == "returning" and len(top) and seat == 0:
            site = o["ordered_targets"]
            sites = [
                str(pool.card_ids[int(h[int(i), 4])]) if h[int(i), 4] >= 0 else str(int(i))
                for i in site[site[:, 1] == top[0], 4]
            ]
            return {
                "pool": pool,
                "obs": o,
                "history": history,
                "setup": [deck, deck, seed],
                "first": 0,
                "id": f"nasus_{seed}_{leave_at}",
                "actor": seat,
                "turn": turn,
                "departed": departed,
                "request": int(o["frames"][0, 1]),
                "sites": sites,
                "root_actions": action_names(o, packed, pool.card_ids),
                "score": int(o["global_player"][1, 1]),
            }, None
        names = action_names(o, packed, pool.card_ids)
        verbs = [int(p[0, 1]) for p in paths]
        if 2 in verbs:
            choice = verbs.index(2)
            if seat == 1:
                if stage == "deploy":
                    eligible = [i for i, name in enumerate(names) if name.startswith("Play #") and nasus in name]
                    if eligible:
                        choice = eligible[0]
                        stage = "activate"
                elif stage == "activate":
                    eligible = [i for i, name in enumerate(names) if name.startswith("Activate") and nasus in name]
                    if eligible:
                        choice = eligible[0]
                        stage = "outward"
                elif 10 in verbs:
                    if stage == "outward":
                        choice = verbs.index(10)
                        stage = "holding"
                    elif stage == "holding" and int(o["global_player"][0, 1]) >= leave_at:
                        choice = verbs.index(10)
                        stage = "base"
                        departed = turn
                    elif stage == "base" and turn > departed and (attack_turn is None or turn >= attack_turn):
                        choice = verbs.index(10)
                        stage = "returning"
        elif 1 in verbs:
            choice = verbs.index(1)
        elif set(verbs) == {10}:
            choice = next((i for i, name in enumerate(names) if nasus in name), 0)
        elif 3 in verbs:
            choice = verbs.index(3)
        else:
            choice = 0
        wire = paths[choice].tolist()
        history.append(wire)
        w = pool.step([(0, wire)])[0]
        if w is not None:
            return None, "terminal_before_control"
    return None, "step_cap"


def _terminal_draws(ext, record, n, forced_pass):
    pool = world_pool(ext, n + 1)
    a, b, seed = record["setup"]
    pool.reset_slots([(0, a, b, seed)], first_seat=record["first"])
    for p in record["history"]:
        pool.step([(0, p)])
    live = list(range(1, n + 1))
    pool.diagnostic_copy_slots(0, live)
    results = {}
    for t in range(1200):
        if not live:
            break
        if t == 0 and forced_pass:
            paths = split_paths(pool.legal_sequences(0, 4096))
            passed = next(p.tolist() for p in paths if p[0, 1] == 1)
            actions = [(i, passed) for i in live]
        else:
            actions = pool.tactical_actions_for_slots(live, temperature=0.65, epsilon=0.025)
        ws, err, _ = pool.step_resilient_and_fold_forced(actions, 64)
        if any(err):
            raise RuntimeError(err)
        live = []
        for (slot, _), w in zip(actions, ws, strict=True):
            if w is None:
                live.append(slot)
            else:
                results[slot] = int(w)
    if len(results) != n:
        raise RuntimeError("终局续演未完成")
    return np.array([int(results[i] == 0) for i in range(1, n + 1)])


def _wilson(k, n):
    z = 1.959964
    mid = k / n + z * z / (2 * n)
    radius = z * sqrt((k / n) * (1 - k / n) / n + z * z / (4 * n * n))
    den = 1 + z * z / n
    return [(mid - radius) / den, (mid + radius) / den]


def paired_terminals(ext, branches, n, *, force_first_pass):
    """按相同重复槽、相同规则 RNG 与同一冻结战术续策走到终局。

    Args:
        ext: 已校验的规则引擎扩展。
        branches: 两侧各自的原始局面和合法前缀。
        n: 每侧重复数。
        force_first_pass: 是否固定两侧首步皆为 Pass。

    Returns:
        按行动席统计的胜负与配对置信区间。
    """
    a, b = [_terminal_draws(ext, arm, n, force_first_pass) for arm in branches]
    stats = label_paired(a - b)
    return {
        "n": n,
        "force_first_pass": force_first_pass,
        "continuation": "native tactical temperature=.65 epsilon=.025; matched replicate slots; fixed hidden world",
        "seat0_wins": list(map(int, [a.sum(), b.sum()])),
        "seat0_wilson95": [_wilson(int(x.sum()), n) for x in (a, b)],
        "seat0_wins_by_replicate": [a.tolist(), b.tolist()],
        "paired_low_minus_high": stats,
    }


def controlled_scores(ext, model, value, allpass, mirror, legacy, output):
    """从同一种子分叉，比较同回合两种赛点，并把完整证据加入报告。

    Args:
        ext: 已校验的规则引擎扩展。
        model: 冻结的公开策略与价值网络。
        value: 计算单帧公开胜率的入口。
        allpass: 用新旧观察一起核验全 Pass 结算的入口。
        mirror: 用于重放的 feat4 环境池。
        legacy: 用于核验终局比分的原生观察池。
        output: 写入配对轨迹与结果的报告对象。
    """
    rows, excluded = [], []
    seeds = [202602, *range(462000, 462024)]
    for seed in seeds:
        high, why = _construct(ext, seed, 6, None)
        if high is None:
            excluded.append({"seed": seed, "reason": why})
            continue
        low, why = _construct(ext, seed, 3, high["turn"])
        if low is None:
            excluded.append({"seed": seed, "reason": why})
            continue
        if low["turn"] != high["turn"] or low["sites"] != high["sites"] or high["score"] != 7 or low["score"] >= 7:
            excluded.append({"seed": seed, "reason": "mismatched turn, site or beneficiary scores"})
            continue
        for r in (low, high):
            r["v_pub"] = value(model, r["obs"])
            r["all_pass"] = allpass(mirror, legacy, r)
        lh, hh = low["history"], high["history"]
        shared = next((i for i, (x, y) in enumerate(zip(lh, hh, strict=False)) if x != y), min(len(lh), len(hh)))
        sim = paired_terminals(ext, [low, high], 32, force_first_pass=True)
        proof = (
            low["all_pass"]["status"] == "cleared"
            and high["all_pass"]["status"] == "terminal"
            and high["all_pass"]["winner"] == 1
            and high["all_pass"]["scores_before"][1] == 7
            and high["all_pass"]["scores_after"][1] == 8
        )
        public_head = np.array_equal(low["obs"]["token_header"], high["obs"]["token_header"])
        same_legal = low["root_actions"] == high["root_actions"]
        rawdiff = [k for k in low["obs"] if not np.array_equal(low["obs"][k], high["obs"][k])]
        for r in (low, high):
            del r["pool"], r["obs"]
        rows.append(
            {
                "seed": seed,
                "common_prefix_requests": shared,
                "same_public_headers": public_head,
                "same_legal_leaf_descriptions": same_legal,
                "different_observation_tables": rawdiff,
                "engine_immediate_flip": proof,
                "value_order_correct": low["v_pub"] > high["v_pub"],
                "both_win_signs_identified": sim["seat0_wilson95"][0][0] > 0.5 and sim["seat0_wilson95"][1][1] < 0.5,
                "both_model_signs_correct": low["v_pub"] > 0.5 > high["v_pub"],
                "low": low,
                "high": high,
                "continuation_check": sim,
            }
        )
    signed = [r for r in rows if r["both_win_signs_identified"]]
    proof = [r for r in rows if r["engine_immediate_flip"]]
    output.update(
        {
            "controlled_matchpoint": {
                "attempted_seeds": seeds,
                "eligible": len(rows),
                "excluded": excluded,
                "true_immediate_pairs": len(proof),
                "correct_value_order": sum(r["value_order_correct"] for r in proof),
                "identifiable_terminal_win_sign_pairs": len(signed),
                "correct_both_terminal_win_signs": sum(r["both_model_signs_correct"] for r in signed),
                "pairs": rows,
            }
        }
    )


def _frozen_policy_draws(ext, model, row, n, base_seed):
    """在固定隐藏世界上对完整合法叶做冻结策略精确采样。"""
    from tcg_ai.common.feat4 import adapt_batch

    pool = world_pool(ext, n + 1)
    a, b, seed = row["setup"]
    pool.reset_slots([(0, a, b, seed)], first_seat=row["first"])
    for p in row["history"]:
        pool.step([(0, p)])
    live = list(range(1, n + 1))
    pool.diagnostic_copy_slots(0, live)
    rng = {slot: np.random.default_rng(base_seed + slot) for slot in live}
    result = {}
    evaluations = 0
    for _ in range(1600):
        if not live:
            break
        actions = []
        for pos in range(0, len(live), 8):
            ids = live[pos : pos + 8]
            batch = pool.observe_and_legal_batch(ids, limit=4096)
            if batch["errors"] or not all(batch["exhaustive"]):
                raise RuntimeError("冻结续策要求每个非强制根的完整合法支持")
            actions.extend(zip(batch["forced_slots"].tolist(), batch["forced_paths"], strict=True))
            slots = batch["model_slots"].tolist()
            if not slots:
                continue
            world = model.encode(
                adapt_batch(batch["observation"], config=model.config, device=next(model.parameters()).device)
            )
            csr = batch["sequences"]
            scores = model.decoder.score_sequences(world, csr, batch["frame_offsets"], batch["masks"]).log_pi.double()
            lp = scores.cpu().numpy()
            offsets = batch["frame_offsets"].tolist()
            for slot, start, end in zip(slots, offsets[:-1], offsets[1:], strict=True):
                probs = np.exp(lp[start:end])
                if abs(float(probs.sum()) - 1.0) > 1e-5:
                    raise AssertionError("完整合法叶的概率质量异常")
                idx = start + min(
                    len(probs) - 1, int(np.searchsorted(np.cumsum(probs / probs.sum()), rng[slot].random()))
                )
                off = csr["offsets"]
                actions.append((slot, csr["symbols"][off[idx] : off[idx + 1]].tolist()))
            evaluations += len(slots)
        ws, errs, _ = pool.step_resilient_and_fold_forced(actions, 64)
        if any(errs):
            raise RuntimeError(errs)
        live = []
        for (slot, _), w in zip(actions, ws, strict=True):
            if w is None:
                live.append(slot)
            else:
                result[slot] = int(w)
    if len(result) != n:
        raise RuntimeError("冻结续策未能走到终局")
    return np.array([int(result[i] == 0) for i in range(1, n + 1)]), evaluations


def frozen_terminal_check(ext, model, records, n):
    """在两侧同一原始信息集条件下检验冻结 u8000 的终局胜率方向。

    Args:
        ext: 已核验的本地引擎扩展。
        model: 已载入 u8000 且处于推理模式的策略网络。
        records: 两个分支各自的起始对局与已执行动作记录。
        n: 每侧终局续演次数。

    Returns:
        成对胜负结果、续策口径及其区间。
    """
    import torch

    with torch.inference_mode():
        (a, na), (b, nb) = [_frozen_policy_draws(ext, model, row, n, 45166000) for row in records]
    return {
        "n": n,
        "policy": "frozen u008000, exhaustive leaf joint pi at T=1, epsilon=0; both seats",
        "paired_randomness": (
            "Matched PCG64 seeds 45166000+slot, one shared uniform per nonforced decision. "
            "Both branches start from the same hidden world."
        ),
        "seat0_wins": list(map(int, [a.sum(), b.sum()])),
        "seat0_wilson95": [_wilson(int(x.sum()), n) for x in (a, b)],
        "nonforced_evaluations": [na, nb],
        "seat0_wins_by_replicate": [a.tolist(), b.tolist()],
        "paired_low_minus_high": label_paired(a - b),
    }
