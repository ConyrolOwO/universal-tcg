"""核对批量动作选择的合法性、对数概率和同步行为"""

import math
from dataclasses import fields, replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from test_model_heads import _make_synthetic_batch

from tcg_ai.common.features.contracts import MAX_CANDIDATES, ChoiceSchemaKind, PublicObsBatch
from tcg_ai.common.inference.service import PublicInferenceService, SetActionTrace
from tcg_ai.common.models.graph_policy.network import AllocateHead, AutoregressivePointerHead


class _FixedActionNet(torch.nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("logits", logits)
        self.register_buffer("values", torch.linspace(-0.5, 0.5, logits.shape[0]))
        self.pointer_head = AutoregressivePointerHead(4)
        self.allocate_head = AllocateHead(4)
        with torch.no_grad():
            for param in self.parameters():
                param.zero_()

    def forward(self, obs: PublicObsBatch) -> SimpleNamespace:
        assert obs.batch_size == self.logits.shape[0]
        return SimpleNamespace(
            option_logits=self.logits,
            public_value=self.values,
            h_cls=self.logits.new_zeros((obs.batch_size, 4)),
            cand_h=self.logits.new_zeros((obs.batch_size, MAX_CANDIDATES, 4)),
        )


class _FixedNativePrefixes:
    sets = ((0, 2), (1, 3))
    ordered = ((3, 0),)

    def set_prefix_legality(self, slot_id: int, prefix: list[int]) -> tuple[list[bool], bool]:
        assert slot_id in (2, 4)
        legal = self.sets if slot_id == 2 else self.ordered
        path = tuple(prefix)
        successors = {seq[len(path)] for seq in legal if len(path) < len(seq) and seq[: len(path)] == path}
        return [index in successors for index in range(MAX_CANDIDATES)], path in legal


@pytest.mark.parametrize("greedy", [True, False])
def test_vectorized_sampling_preserves_mixed_actions_and_trace(greedy: bool) -> None:
    """覆盖终局、全掩码、Option、Set、Ordered 和 Allocate 槽位。"""
    device = torch.device("cpu")
    pub, _ = _make_synthetic_batch(6, device)
    schema = ChoiceSchemaKind
    pub.choice_schema_kind[:] = torch.tensor(
        [schema.ALLOCATE, schema.OPTION, schema.SET, schema.ALLOCATE, schema.ORDERED, schema.OPTION]
    )
    pub.done[0] = True
    pub.choice_min_items[2] = pub.choice_max_items[2] = 2
    pub.choice_min_items[4] = pub.choice_max_items[4] = 2
    pub.choice_budget[3] = 4
    pub.choice_alloc_min_each = torch.tensor([0, 0, 0, 1, 0, 0])
    pub.choice_alloc_max_each = torch.tensor([0, 0, 0, 2, 0, 0])
    pub.choice_alloc_allow_unused = torch.zeros(6, dtype=torch.bool)
    pub.cand_mask[:] = False
    pub.cand_mask[1, 1:3] = True
    pub.cand_mask[2, :4] = True
    pub.cand_mask[3, :2] = True
    pub.cand_mask[4, :4] = True

    logits = torch.full((6, MAX_CANDIDATES), float("-inf"))
    logits[1, 1:3] = torch.tensor([-0.3, 1.7])
    net = _FixedActionNet(logits)
    service = PublicInferenceService(net, device)
    native = _FixedNativePrefixes()
    trace: list[SetActionTrace | None] = [None] * 9
    temperature = 0.55
    actions, logps, values = service.select_batch_actions(
        pub, greedy=greedy, temperature=temperature, pool=native, action_trace=trace
    )

    assert actions[0] == actions[5] == ("option", 0)
    option_idx = actions[1][1]
    assert option_idx in (1, 2)
    assert actions[1][0] == "option"
    assert actions[3] == ("allocate", [(0, 2), (1, 2)])
    assert actions[4] == ("ordered", [3, 0])
    set_trace = trace[2]
    assert set_trace is not None
    picks, masks, stops = set_trace
    assert picks in native.sets
    assert actions[2] == ("set", list(picks))
    assert stops == (False, False, True)
    assert masks == tuple(tuple(native.set_prefix_legality(2, list(picks[:i]))[0]) for i in range(3))
    ordered_trace = trace[4]
    assert ordered_trace is not None
    ord_picks, ord_masks, ord_stops = ordered_trace
    assert ord_picks in native.ordered
    assert actions[4] == ("ordered", list(ord_picks))
    assert ord_stops == (False, False, True)
    assert ord_masks == tuple(tuple(native.set_prefix_legality(4, list(ord_picks[:i]))[0]) for i in range(3))
    assert len(trace) == 6 and all(item is None for i, item in enumerate(trace) if i not in (2, 4))

    # 槽位 3 预算 4、两候选上限各 2，唯一合法分配为 (2, 2)，单调游标双射下精确 logp=0.0。
    target_logps = torch.tensor([0.0, 0.0, -math.log(2), 0.0, 0.0, 0.0])
    target_logps[1] = F.log_softmax(logits[1] / temperature, dim=-1)[option_idx]
    torch.testing.assert_close(logps, target_logps)
    torch.testing.assert_close(values, net.values)
    if greedy:
        assert option_idx == 2
        again, logps_again, _ = service.select_batch_actions(pub, greedy=True, temperature=temperature, pool=native)
        assert again == actions
        torch.testing.assert_close(logps, logps_again)


def test_option_rows_use_one_multinomial_and_no_tensor_item(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验常规槽无逐行同步，批量采样符合参考概率。"""
    device = torch.device("cpu")
    pub, _ = _make_synthetic_batch(1, device)
    batch_size = 2048
    pub = replace(
        pub,
        **{
            field.name: value.expand(batch_size, *value.shape[1:])
            for field in fields(pub)
            if (value := getattr(pub, field.name)) is not None
        },
    )
    logits = torch.full((batch_size, MAX_CANDIDATES), float("-inf"))
    logits[:, 1:3] = torch.tensor([0.0, math.log(3)])
    pub.cand_mask = logits.isfinite()
    service = PublicInferenceService(_FixedActionNet(logits), device)
    sample_shapes: list[torch.Size] = []
    multinomial = torch.multinomial

    def record_sample(probs: torch.Tensor, *, num_samples: int) -> torch.Tensor:
        sample_shapes.append(probs.shape)
        return multinomial(probs, num_samples=num_samples)

    def reject_item(*args: object) -> None:
        pytest.fail("常规 Option 批次调用了 Tensor.item()")

    torch.manual_seed(793)
    with monkeypatch.context() as patch:
        patch.setattr(torch, "multinomial", record_sample)
        patch.setattr(torch.Tensor, "item", reject_item)
        actions, chosen_logp, _ = service.select_batch_actions(pub)

    assert sample_shapes == [(batch_size, MAX_CANDIDATES)]
    assert all(action == "option" and idx in (1, 2) for action, idx in actions)
    indices = torch.tensor([idx for _, idx in actions])
    torch.testing.assert_close(chosen_logp, F.log_softmax(logits, dim=-1).gather(-1, indices[:, None]).squeeze(-1))
    assert float((indices == 2).float().mean()) == pytest.approx(0.75, abs=0.04)
