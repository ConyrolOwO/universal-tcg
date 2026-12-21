"""验证公开结构化动作解码的原生前缀与确定性约束"""

import math
from itertools import product

import pytest
import torch
import torch.nn.functional as F
from test_model_heads import _make_synthetic_batch

from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import ChoiceSchemaKind, ModelConfig
from tcg_ai.common.inference.service import PublicInferenceService, SetActionTrace
from tcg_ai.common.models.graph_policy.network import (
    MAX_ALLOCATE_STEPS,
    AllocateHead,
    AutoregressivePointerHead,
    NoLegalActionError,
)


def test_pointer_replays_joint_legality_with_native_stop() -> None:
    """确认原生联合掩码约束采样、贪心、精确回放与梯度"""
    torch.manual_seed(47)
    head = AutoregressivePointerHead(8)
    cls = torch.randn(1, 8)
    candidates = torch.randn(1, 4, 8)
    mask = torch.ones(1, 4, dtype=torch.bool)
    legal = ((0, 2), (1, 3))

    def native_prefix(prefix: list[int]) -> tuple[torch.Tensor, bool]:
        prefixes = [action for action in legal if action[: len(prefix)] == tuple(prefix)]
        next_items = {action[len(prefix)] for action in prefixes if len(action) > len(prefix)}
        return torch.tensor([i in next_items for i in range(4)]), tuple(prefix) in legal

    sampled, behavior, step_masks, step_stop = head.sample_sequence(
        cls, candidates, mask, 1, 2, 1.0, False, native_prefix
    )
    assert tuple(sampled) in legal
    assert step_stop == [False, False, True]
    assert all(
        tuple(selection) in legal
        for selection, _ in head.beam_search(cls, candidates, mask, 1, 2, 4, False, native_prefix)
    )

    # 包含一个填充步，且最后的 STOP 只有一个合法选择。
    padded = torch.tensor([[*sampled, -1]], dtype=torch.int16)
    masks = F.pad(torch.stack(step_masks), (0, 0, 0, 1)).unsqueeze(0)
    stops = torch.tensor([[*step_stop, False]])
    logp, centered, entropy = head.evaluate_sequences(cls, candidates, padded, masks, stops)
    direct = head.evaluate_sequence(cls, candidates, mask, sampled, 1, 2, False, native_prefix)
    assert torch.allclose(logp[0], behavior)
    assert torch.allclose(logp[0], direct)
    assert torch.isfinite(centered).all()
    assert entropy.item() > 0
    logp.sum().backward()
    gradient = head.key_proj.weight.grad
    assert gradient is not None and torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0


def test_set_search_reserves_remaining_cardinality() -> None:
    """确认无原生回调的束搜索也保留能完成最小基数的前缀"""
    head = AutoregressivePointerHead(4)
    with torch.no_grad():
        for name, param in head.named_parameters():
            if name in ("key_proj.weight", "query_proj.weight"):
                param.copy_(torch.eye(4))
            else:
                param.zero_()
    cls = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    candidates = torch.zeros(1, 6, 4)
    candidates[0, :, 0] = torch.arange(1, 7, dtype=torch.float32) * 12
    mask = torch.ones(1, 6, dtype=torch.bool)
    assert head.beam_search(cls, candidates, mask, 6, 6, beam_width=4) == [(list(range(6)), 0.0)]


def test_allocate_greedy_respects_bounds_and_optional_stop() -> None:
    """确认贪心分配满足合法目标上下界、预算和提前结束约束"""
    head = AllocateHead(4)
    cls = torch.zeros(1, 4)
    candidates = torch.zeros(1, 3, 4)
    mask = torch.tensor([[True, True, False]])
    with torch.no_grad():
        for param in head.parameters():
            param.zero_()
        head.stop_scorer[-1].bias.fill_(10.0)

    reference = head.sample_or_evaluate(cls, candidates, mask, 4, 1, 2, allow_unused=False, greedy=True)
    torch.manual_seed(13)
    replayed = head.sample_or_evaluate(cls, candidates, mask, 4, 1, 2, allow_unused=False, greedy=True)
    assert reference[0] == replayed[0] == [2, 2, 0]
    assert torch.equal(reference[1], replayed[1])
    early, _ = head.sample_or_evaluate(cls, candidates, mask, 4, 1, 2, allow_unused=True, greedy=True)
    assert early == [1, 1, 0]
    with pytest.raises(NoLegalActionError):
        head.sample_or_evaluate(cls, candidates, mask, 5, 1, 2, allow_unused=False, greedy=True)


@pytest.mark.parametrize(
    ("valid", "budget", "minimum", "maximum", "allow_unused"),
    [
        ([True, True, True], 4, 0, 3, False),
        ([True, False, True, True], 6, 1, 3, False),
        ([False, True, True], 4, 0, 2, True),
        ([True, True, False], 7, 1, 2, True),
        ([True, True, False], 2, 1, 1, False),
        ([False, False], 3, 0, 2, True),
        ([], 1, 0, 1, True),
    ],
)
def test_allocate_exhaustive_unique_path_and_probability_mass(
    valid: list[bool], budget: int, minimum: int, maximum: int, allow_unused: bool
) -> None:
    """穷举不同掩码的合法分配并核对精确概率

    Args:
        valid: 原始合法候选掩码。
        budget: 总预算。
        minimum: 单个合法目标的分配下界。
        maximum: 单个合法目标的分配上界。
        allow_unused: 是否允许剩余预算。
    """
    torch.manual_seed(43)
    head = AllocateHead(8)
    cls = torch.randn(1, 8)
    candidates = torch.randn(1, len(valid), 8)
    mask = torch.tensor([valid], dtype=torch.bool)
    ranges = [range(minimum, maximum + 1) if active else (0,) for active in valid]
    targets = [row for row in product(*ranges) if sum(row) == budget or (allow_unused and sum(row) < budget)]
    size = len(targets)
    batched_logp, centered, entropy = head.evaluate_allocations(
        cls.expand(size, -1),
        candidates.expand(size, -1, -1),
        mask.expand(size, -1),
        torch.tensor(targets, dtype=torch.long),
        budget,
        minimum,
        maximum,
        allow_unused,
    )
    assert batched_logp.shape == centered.shape == entropy.shape == (size,)
    assert torch.isfinite(centered).all() and torch.isfinite(entropy).all()
    assert math.isclose(batched_logp.detach().double().exp().sum().item(), 1.0, abs_tol=1e-6)
    expected = dict(zip(targets, batched_logp.tolist(), strict=True))
    for row in targets:
        allocation, logp = head.sample_or_evaluate(
            cls, candidates, mask, budget, minimum, maximum, allow_unused, target_allocations=list(row)
        )
        assert tuple(allocation) == row and logp.item() == pytest.approx(expected[row], abs=1e-6)

    for width in (size, 1):
        beam = head.beam_search(cls, candidates, mask, budget, minimum, maximum, allow_unused, beam_width=width)
        assert len(beam) == min(width, size)
        assert len({tuple(row) for row, _ in beam}) == len(beam)
        for row, logp in beam:
            assert logp == pytest.approx(expected[tuple(row)], abs=1e-6)
    for greedy in (True, False):
        row, logp = head.sample_or_evaluate(
            cls, candidates, mask, budget, minimum, maximum, allow_unused, greedy=greedy
        )
        assert logp.item() == pytest.approx(expected[tuple(row)], abs=1e-6)


def test_allocate_batched_metadata_and_gradients() -> None:
    """核对异构分配批次与分配状态、打分器和候选表示的梯度"""
    torch.manual_seed(11)
    head = AllocateHead(8)
    cls = torch.randn(3, 8, requires_grad=True)
    candidates = torch.randn(3, 4, 8, requires_grad=True)
    mask = torch.tensor([[True, False, True, True], [True, True, False, False], [False, True, False, False]])
    targets = torch.tensor([[1, 0, 2, 2], [2, 1, 0, 0], [0, 2, 0, 0]])
    budgets, minima, maxima, unused = (
        torch.tensor([5, 5, 2]),
        torch.tensor([1, 0, 2]),
        torch.tensor([3, 3, 2]),
        torch.tensor([False, True, False]),
    )
    logp, centered, entropy = head.evaluate_allocations(cls, candidates, mask, targets, budgets, minima, maxima, unused)
    assert logp[2].item() == centered[2].item() == entropy[2].item() == 0.0
    for i in range(3):
        single = head.evaluate_allocations(
            cls[i : i + 1],
            candidates[i : i + 1],
            mask[i : i + 1],
            targets[i : i + 1],
            int(budgets[i]),
            int(minima[i]),
            int(maxima[i]),
            bool(unused[i]),
        )
        for batch, reference in zip((logp, centered, entropy), single, strict=True):
            assert batch[i].item() == pytest.approx(reference.item(), abs=1e-6)

    (-logp + 0.02 * centered + 0.03 * entropy).sum().backward()
    for tensor in (cls, candidates, head.alloc_state_proj.weight, head.scorer[0].weight, head.stop_scorer[0].weight):
        gradient = tensor.grad
        assert gradient is not None and torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0


def test_allocate_rejects_invalid_targets_and_limits_residual_steps() -> None:
    """拒绝超限剩余预算、非整数数量、非法候选及欠额目标"""
    head = AllocateHead(4)
    cls = torch.zeros(1, 4)
    candidates = torch.zeros(1, 3, 4)
    mask = torch.tensor([[True, False, True]])
    for target in ([2, 1, 2], [3, 0, 0], [1, 0, 2], [2, 0], [2.5, 0.0, 1.5]):
        with pytest.raises(NoLegalActionError):
            head.sample_or_evaluate(cls, candidates, mask, 4, 1, 2, False, target_allocations=target)
    with pytest.raises(ValueError, match="追加步") as limit:
        head.sample_or_evaluate(cls, candidates, mask, MAX_ALLOCATE_STEPS + 1, 0, MAX_ALLOCATE_STEPS + 1, False)
    assert type(limit.value) is ValueError
    with pytest.raises(ValueError, match="追加步"):
        head.beam_search(cls, candidates, mask, MAX_ALLOCATE_STEPS + 1, 0, MAX_ALLOCATE_STEPS + 1, True)
    with pytest.raises(ValueError, match="追加步"):
        head.evaluate_allocations(cls, candidates, mask, torch.zeros_like(mask, dtype=torch.long), 100, 0, 100, True)
    # 原始预算可大于上限，只限制强制预分配之后的剩余单位步数。
    row, logp = head.sample_or_evaluate(cls, candidates, mask, 100, 50, 60, False, greedy=True)
    assert row == [50, 0, 50] and logp.item() == 0.0


@pytest.mark.parametrize("greedy", [True, False])
def test_inference_records_ordered_prefix_masks_and_exact_allocate_logp(greedy: bool) -> None:
    """同一批次核对 Ordered 轨迹和 Allocate 行为概率

    Args:
        greedy: 是否使用贪心选择。
    """
    from tcg_ai.common.models.graph_policy.network import TcgPolicyValueNet

    device = torch.device("cpu")
    obs, _ = _make_synthetic_batch(2, device)
    obs.choice_schema_kind[:] = torch.tensor([ChoiceSchemaKind.ORDERED, ChoiceSchemaKind.ALLOCATE])
    obs.choice_min_items[0] = 2
    obs.choice_max_items[0] = 2
    obs.choice_budget[1] = 5
    obs.choice_alloc_min_each = torch.zeros(2, dtype=torch.long)
    obs.choice_alloc_max_each = torch.tensor([0, 2])
    obs.choice_alloc_allow_unused = torch.tensor([False, False])
    cfg = ModelConfig(d_model=24, nhead=4, d_ff=48, num_layers=1, card_proj_dim=16, card_delta_dim=8)
    table = load_aligned_card_features([f"card-{i}" for i in range(64)])
    net = TcgPolicyValueNet(cfg, table)
    service = PublicInferenceService(net, device)

    class OrderPool:
        def set_prefix_legality(self, slot_id: int, prefix: list[int]) -> tuple[list[bool], bool]:
            assert slot_id == 9
            order = ([3], [1], [])[len(prefix)]
            return [i in order for i in range(obs.cand_mask.shape[1])], len(prefix) == 2

    trace: list[SetActionTrace | None] = []
    actions, logp, _ = service.select_batch_actions(
        obs, greedy=greedy, pool=OrderPool(), slot_ids=[9, 14], action_trace=trace
    )
    assert actions[0] == ("ordered", [3, 1])
    ordered_trace = trace[0]
    assert ordered_trace is not None
    picked, masks, stops = ordered_trace
    assert picked == (3, 1)
    assert [tuple(i for i, enabled in enumerate(row) if enabled) for row in masks] == [(3,), (1,), ()]
    assert stops == (False, False, True)
    assert trace[1] is None

    kind, pairs = actions[1]
    assert kind == "allocate" and isinstance(pairs, list)
    allocation = torch.zeros((1, obs.cand_mask.shape[1]), dtype=torch.long)
    for index, amount in pairs:
        allocation[0, index] = amount
    assert allocation.sum().item() == 5
    with torch.no_grad():
        out = net(obs)
        replayed, _, _ = net.allocate_head.evaluate_allocations(
            out.h_cls[1:], out.cand_h[1:], obs.cand_mask[1:], allocation, 5, 0, 2, False
        )
    torch.testing.assert_close(logp[1:], replayed, atol=1e-6, rtol=0)
    obs.choice_budget[1] = MAX_ALLOCATE_STEPS + 1
    obs.choice_alloc_max_each[1] = MAX_ALLOCATE_STEPS + 1
    with pytest.raises(ValueError, match="追加步"):
        service.select_batch_actions(obs, greedy=greedy)
