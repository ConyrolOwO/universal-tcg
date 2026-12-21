"""M1 离线对照用的单槽直接推理、批搜索与配对赛程"""

import random

import torch

from ..backend.agents.m1_search import SEARCH_LEVELS as LEVELS
from ..backend.agents.m1_search import search_main_action


def _policy(pool, slots, model, device):
    from tcg_ai.common.features.batch import adapt_batch
    from tcg_ai.common.inference.policy import transition_inputs
    from tcg_ai.common.models.decoder import beam_search

    batch = pool.observe_and_legal_batch(slots, limit=4096)
    if batch["errors"]:
        raise RuntimeError(batch["errors"])
    actions = dict(zip(map(int, batch["forced_slots"]), batch["forced_paths"], strict=True))
    roots = batch["model_slots"].tolist()
    strategic = set()
    if roots:
        ob = adapt_batch(batch["observation"], device=device, config=model.config)
        enc = model.encode(ob)
        seq, offs = batch["sequences"], batch["frame_offsets"]
        if offs[-1]:
            scores = (
                model.decoder.score_log_probs(enc, seq, offs, batch["masks"], **transition_inputs(model, batch))
                .float()
                .cpu()
                .numpy()
            )
        for i, s in enumerate(roots):
            if batch["exhaustive"][i]:
                a, z = map(int, offs[i : i + 2])
                p = a + int(scores[a:z].argmax())
                actions[s] = seq["symbols"][seq["offsets"][p] : seq["offsets"][p + 1]].tolist()
                if search_main_action(seq, a, z):
                    strategic.add(s)
            else:
                beams = beam_search(
                    model.decoder,
                    enc.select(torch.tensor([i], device=device)),
                    lambda paths, slot=s: pool.prefix_masks([(slot, p) for p in paths]),
                    4,
                )
                actions[s] = max(beams, key=lambda it: it[1])[0]
                strategic.add(s)
    return actions, strategic


def _search(bridge, agent, pool, slots, model, seed, mode):
    from tcg_ai.common.inference.policy import evaluate_mcts_wave

    worlds, sims = LEVELS[mode]
    # 同批各局共享墙钟，离线比较必须让两档都跑足额定模拟。
    options = agent._mcts_options(sims, False, 120000)
    options["skip_forced"] = True
    q = bridge.Feat4MctsBatchSearch(pool, slots, num_worlds=worlds, seed=seed, options=options, enable_transition=True)
    while not q.is_done():
        wave = q.observe_leaves()
        if not wave["rows"]:
            break
        replies = evaluate_mcts_wave(model, q, wave, stable_beam=True)
        q.apply_leaf_evaluations(replies)
    rows = q.finish()
    if {row["slot"] for row in rows} != set(slots):
        raise RuntimeError("搜索返回的槽位不完整")
    for row in rows:
        if row["completed_sims"] != worlds * sims or row["best_action"] is None:
            raise RuntimeError(f"搜索未跑满预算，槽 {row['slot']} 完成 {row['completed_sims']} 次")
    return rows


def _schedule(decks, seed, round_id):
    """每轮改变对手、固定发牌和先手；同一对阵分别只替换一席的策略。"""
    order = list(range(len(decks)))
    random.Random(seed).shuffle(order)
    if len(order) % 2:
        raise ValueError("牌组总数需为偶数")
    k = round_id % (len(order) - 1)
    order = order[:1] + order[1 + k :] + order[1 : 1 + k]
    result = []
    for idx, (left, right) in enumerate(zip(order[: len(order) // 2], reversed(order[len(order) // 2 :]), strict=True)):
        if idx % 2:
            left, right = right, left
        result.append((left, right, seed + round_id * 1000 + idx))
    return result


def _panel(decks, challengers, opponents, seed):
    """使用未参加筛选的开局，每副牌与同一对手分别先后手，对局内固定控制器之外的参数。"""
    if set(challengers) & set(opponents):
        raise ValueError("复核牌组不能与对手重复")
    schedule = []
    for slug in challengers:
        for opponent in opponents:
            a, b = decks.index(slug), decks.index(opponent)
            for left, right in ((a, b), (b, a)):
                schedule.append((left, right, seed + len(schedule)))
    return schedule
