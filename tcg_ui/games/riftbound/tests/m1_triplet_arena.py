"""复核 M1 三档分片的确定性赛程"""

import random

SEED = 202612200
SHARDS = 210


def schedule(decks, shard):
    """固定每个分片的 36 个三档开局，每位对手六次且交换先后手。"""
    if not 0 <= shard < SHARDS or len(decks) != 36 or len(set(decks)) != 36:
        raise ValueError("需要 36 套赛事牌和 0 至 209 的分片编号")
    order = sorted(decks)
    random.Random(SEED).shuffle(order)
    cycle, offset = divmod(shard, 35)
    for i, slug in enumerate(order):
        opp = order[(i + offset + 1) % 36]
        target = (cycle + i + offset) % 2
        group = shard * 36 + i
        yield dict(
            group=group,
            round=shard,
            cycle=cycle,
            seed=SEED + group,
            decks=[opp, slug] if target else [slug, opp],
            first=0,
            target=target,
        )
