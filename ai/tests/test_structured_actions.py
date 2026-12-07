"""验证公开结构化动作解码的原生前缀与确定性约束"""

import pytest
import torch
import torch.nn.functional as F

from tcg_ai.model.network import AllocateHead, AutoregressivePointerHead, NoLegalActionError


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
