"""公开轨迹的两阶段联合监督及单视角揭示事件的边际化。"""

from __future__ import annotations

import math
from collections import Counter
from typing import TYPE_CHECKING

import torch

from tcg_ai.common.feat4 import adapt_batch
from tcg_ai.common.training.rollout.trajectory import merge_observations

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor

    from tcg_ai.common.models.belief_net import BeliefNet
    from tcg_ai.common.training.rollout.belief_data import BeliefExample


def _conditioned(row, draws, seed):
    # 扣掉观测下界后，在剩余库存抽取全部未知量。每份可行的完整多重集有唯一的剩余多重集。
    spec = row.spec
    counts = Counter(dict(spec.inventory))
    counts.subtract(row.revealed)
    remaining = spec.hand_size - len(row.revealed)
    if remaining < 0 or not row.revealed or any(n < 0 for n in counts.values()):
        raise ValueError("impossible positive hand event")
    proposal = type(spec)(
        sorted((c, r) for c, r in counts.items() if r),
        [[c for c in slot if counts[c]] for slot in spec.eligible],
        remaining,
    )
    for i in range(draws):
        sample = proposal.sample((seed + i) % (1 << 64))
        yield (sample["concealed"].tolist(), sorted([*row.revealed, *sample["hand"].tolist()])), sample["log_p_joint"]


def supervision_loss(
    model: BeliefNet, rows: Sequence[BeliefExample], *, event_draws: int = 16, seed: int = 0
) -> Tensor:
    """对完整真值计算联合 NLL，对单视角手牌正例边际化未知槽

    仅当揭示证明该帧手牌至少含给定多重集时，才能使用事件监督。
    以扣除已知副本后的物理分布作重要性提议。概率估计无偏，取对数后的有限样本损失有偏。

    Args:
        model: 独立信念网络。
        rows: 训练分区的帧，公开输入与真值分开。
        event_draws: 每个单视角正例的补全数。
        seed: 事件边际化的随机种子。

    Returns:
        等帧平均监督损失。

    Raises:
        ValueError: 分区、抽样数或可见事件不合法。
    """
    if not rows or event_draws < 1 or any(r.split != "train" for r in rows):
        raise ValueError("training requires nonempty train rows and positive draws")
    device = next(model.parameters()).device
    batch = adapt_batch(merge_observations([r.observation for r in rows]), device=device)
    memory = model.encode(batch, [r.spec for r in rows])
    full = [i for i, r in enumerate(rows) if r.supervision == "full"]
    losses = []
    if full:
        scores = model.score(
            memory.select(torch.tensor(full, device=device)),
            [rows[i].spec for i in full],
            [(rows[i].concealed, rows[i].hand) for i in full],
        )
        losses.append(scores.joint.sum())
    for i, row in enumerate(rows):
        if row.supervision == "full":
            continue
        if row.supervision != "visible" or row.hand or row.concealed:
            raise ValueError("ambiguous supervision")
        labels, log_q = zip(*_conditioned(row, event_draws, seed + i * event_draws), strict=True)
        roots = memory.select(torch.full((event_draws,), i, device=device))
        scores = model.score(roots, [row.spec] * event_draws, labels)
        weights = -scores.joint - scores.joint.new_tensor(log_q)
        losses.append(math.log(event_draws) - weights.logsumexp(0))
    return torch.stack(losses).sum() / len(rows)
