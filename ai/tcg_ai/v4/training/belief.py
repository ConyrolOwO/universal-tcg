"""用 Rust 联合先验约束独立的自回归残差模型。"""

from __future__ import annotations

from collections import Counter

import torch
from torch import nn


class JointBelief(nn.Module):
    """受限槽优先、手牌单调生成的最小自回归网络

    Args:
        vocabulary: 卡包原始定义总数。
        width: 独立循环状态的宽度。
    """

    def __init__(self, vocabulary: int, width: int = 48):
        super().__init__()
        self.cards = nn.Embedding(vocabulary, width)
        self.stage = nn.Embedding(2, width)
        self.initial = nn.Linear(19, width)
        self.transition = nn.GRUCell(width, width)
        self.output = nn.Linear(width, vocabulary)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, spec, public, *, labels=None, seed=0):
        """沿同一前缀转移执行教师强制或无拒绝采样，并交叉核对 Rust 分数

        Args:
            spec: Rust Feat4Belief，与训练标签分离。
            public: 当前行动席的 19 维游戏头。
            labels: 可选的受限槽序列与已排序手牌二元组。
            seed: 用于条件采样及补全未知牌库的种子。

        Returns:
            两阶段的可微负对数似然和 Rust 补全的完整分区。
        """
        device = self.output.weight.device
        ids = torch.tensor(spec.card_ids, device=device)
        x = torch.as_tensor(public, dtype=torch.float32, device=device).clone()
        x[8] = (x[8] >= 0).float()
        state = self.initial(x.asinh()).tanh()
        generator = torch.Generator(device=device).manual_seed(seed)
        if labels is not None and tuple(map(len, labels)) != (len(spec.eligible), spec.hand_size):
            raise ValueError("belief labels do not match the public slot counts")
        con, hand, residuals = [], [], []
        losses = [state.new_zeros((), dtype=torch.double) for _ in range(2)]
        columns = {card: i for i, card in enumerate(spec.card_ids)}
        while True:
            step = spec.step(con, hand)
            if step["stage"] == "complete":
                break
            stage = int(step["stage"] == "hand")
            prefix = hand if stage else con
            context = state + self.stage.weight[stage]
            delta = self.output(context).index_select(0, ids).double()
            prior = torch.as_tensor(step["log_prior"], device=device, dtype=torch.double)
            legal = torch.as_tensor(step["mask"], device=device)
            logp = (prior + delta).masked_fill(~legal, -torch.inf).log_softmax(0)
            residuals.append(delta.detach().tolist())
            if labels is None:
                i = int(torch.multinomial(logp.exp(), 1, generator=generator).item())
            else:
                i = columns[labels[stage][len(prefix)]]
            if not legal[i]:
                raise ValueError("ineligible teacher-forced belief card")
            losses[stage] = losses[stage] - logp[i]
            prefix.append(spec.card_ids[i])
            state = self.transition(self.cards(ids[i]) + self.stage.weight[stage], state)
        checked = spec.score(con, hand, residuals)
        sample = spec.complete(con, hand, seed, residuals)
        for name, loss in zip(("log_p_con", "log_p_hand", "log_p_joint"), [*losses, sum(losses)], strict=True):
            if abs(checked[name] + loss.detach().item()) > 1e-9 or abs(checked[name] - sample[name]) > 1e-9:
                raise ValueError("Rust and PyTorch joint belief likelihoods disagree")
        if Counter(con + hand + sample["deck"].tolist()) != Counter(dict(spec.inventory)):
            raise ValueError("belief completion violated inventory")
        return losses[0], losses[1], sample
