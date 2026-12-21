"""小树严格归一、逐位等价性、联合熵梯度与完整决策 V-trace 门禁。"""

from itertools import combinations, permutations

import numpy as np
import pytest
import torch

from tcg_ai.common.features.batch import adapt_batch
from tcg_ai.common.models.decoder import (
    allocation_context,
    beam_search,
    exact_tree_entropy,
    sample_action,
    vtrace_ratio,
)


def _v(i):
    return (0, i, 0, 0)


def _p(i):
    return (1, i, 0, 71)


def _i(i):
    return (2, i, 0, 0)


_STOP = _v(0)
_POOL = [_p(5), _p(6), _p(7)]
_MIXED = [
    (_v(1), _STOP),
    (_v(5), _p(5), _STOP),
    (_v(5), _p(6), _p(7), _STOP),
    (_v(5), _p(6), _p(8), _STOP),
    (_v(25), _i(1), _STOP),
    (_v(25), _i(3), _STOP),
]


def _pack(paths):
    return {
        "offsets": np.asarray([0, *np.cumsum([len(path) for path in paths])], dtype=np.uint64),
        "symbols": np.asarray([x for path in paths for x in path], dtype=np.uint64),
    }


def _tree(paths):
    legal = {}
    for path in paths:
        for i, item in enumerate(path):
            legal.setdefault(path[:i], set()).add(item)

    def masks(prefixes):
        return _pack([sorted(legal[tuple(map(tuple, p))]) for p in prefixes])

    prefixes = [path[:i] for path in paths for i in range(len(path))]
    return (_pack(paths), np.array([0, len(paths)]), masks(prefixes)), masks


def _allocation():
    # 预算 2 的第二目标只能收 0 或 2，因此第一目标的 1 是死胡同。
    return [(_v(25), _i(a), _i(b), _STOP) for a in (0, 1, 2) for b in (0, 2) if a + b == 2]


@pytest.mark.parametrize(
    "paths",
    [
        [(_v(1), _STOP), (_v(5), _p(6), _STOP), (_v(5), _p(7), _STOP)],
        [(_v(23), *p, _STOP) for k in range(4) for p in combinations(_POOL, k)],
        [(_v(24), *p, _STOP) for p in permutations(_POOL)],
        _allocation(),
        [(_v(25), _i(x // 10), _i(x % 10), _STOP) for x in (0, 2, 15, 16, 20, 27)],
    ],
    ids=["option", "set", "ordered", "allocate-holes", "amount-msb"],
)
@torch.no_grad()
def test_complete_trees_teacher_serial_beam_and_sample(make_model, packed_world, paths):
    """枚举四种文法，逐位核对并行、缓存步进、束搜索和采样的原始概率"""
    model = make_model(16).eval()
    world = model(adapt_batch(packed_world()))
    decoder = model.decoder
    args, masks = _tree(paths)
    calls = []
    handle = decoder.register_forward_hook(lambda *_: calls.append(1))
    scores = decoder.score_sequences(world, *args)
    handle.remove()
    assert calls == [1]
    assert abs(scores.log_pi.exp().sum().item() - 1) < 1e-6
    assert torch.isfinite(scores.z_loss)
    assert not scores.log_p_t[~scores.valid].any() and not scores.entropy[~scores.valid].any()
    serial = decoder.score_serial(world, *args)
    for a, b in [(serial.log_pi, scores.log_pi), (serial.log_p_t, scores.log_p_t), (serial.entropy, scores.entropy)]:
        assert (a - b).abs().max() < 1e-5
    expected = dict(zip(paths, scores.log_pi.tolist(), strict=True))
    for width in (1, len(paths)):
        beam = beam_search(decoder, world, masks, width)
        assert len(beam) == len({tuple(map(tuple, p)) for p, _ in beam}) == width
        for p, logp in beam:
            assert abs(logp - expected[tuple(map(tuple, p))]) < 1e-5
    p, logp = sample_action(decoder, world, masks, generator=torch.Generator().manual_seed(3))
    assert abs(logp - expected[tuple(map(tuple, p))]) < 1e-5


def test_exact_entropy_includes_occupancy_gradients(make_model, packed_world):
    """对比联合熵的全参数梯度，并展示固定前缀占用的偏差"""
    model = make_model(16)
    world = model(adapt_batch(packed_world()))
    args, _ = _tree(_MIXED)
    scores = model.decoder.score_sequences(world, *args)
    chain = exact_tree_entropy(scores).sum()
    brute = -(scores.log_pi.exp() * scores.log_pi).sum()
    # 即使从当前策略精确采样，固定旧前缀也会漏掉占用率自身的导数。
    frozen = (scores.log_pi.exp().detach() * scores.entropy.sum(-1)).sum()
    assert abs((chain - brute).item()) < 1e-6
    params = [p for p in model.parameters() if p.requires_grad]

    def grads(loss):
        return torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)

    def difference(a, b):
        values = []
        for x, y in zip(a, b, strict=True):
            assert (x is None) == (y is None)
            if x is not None:
                assert x.isfinite().all() and y.isfinite().all()
                values.append((x - y).abs().max().item())
        return max(values)

    target = grads(brute)
    exact_error = difference(target, grads(chain))
    fixed_error = difference(target, grads(frozen))
    print(f"ENTROPY exact_max_grad_error={exact_error:.9g} frozen_max_grad_error={fixed_error:.9g}")
    assert exact_error < 1e-5
    assert fixed_error > 1e-4


def test_joint_vtrace_never_clips_individual_steps():
    """验证重要度比率按完整决策截断一次"""
    p = torch.tensor([[0.8, 0.2], [0.6, 0.9]]).log()
    mu = torch.tensor([[0.2, 0.8], [0.5, 0.3]]).log()
    assert torch.equal(vtrace_ratio(p, mu), torch.ones(2))
    assert torch.equal(vtrace_ratio(p.sum(-1), mu.sum(-1)), torch.ones(2))
    assert (p - mu).exp().clamp_max(1).prod(-1)[0] == 0.25
    torch.testing.assert_close(vtrace_ratio(p, mu, rho_bar=2), torch.tensor([1.0, 2.0]))


def test_amount_features_and_mask_validation(make_model, packed_world):
    """验证金额上下文可学习，并拒绝越界、过期或重复的符号"""
    model = make_model(16)
    world = model(adapt_batch(packed_world()))
    args, _ = _tree(_allocation())
    target = world.h[:, 5:6].expand(2, 4, -1)
    remainder = world.h[:, 6:8].expand(2, 4, -1, -1)
    features = torch.tensor([1.0, 0.0, 2.0, 1.0, 0.0, 1.0]).expand(2, 4, 6).clone().requires_grad_()
    valid = torch.tensor([True, False]).expand(2, 4, 2)
    context = allocation_context(target, remainder, valid, features)
    torch.testing.assert_close(context[..., -target.shape[-1] :], remainder[:, :, 0])
    with_ctx = model.decoder.score_sequences(world, *args, alloc_ctx=context)
    serial = model.decoder.score_serial(world, *args, alloc_ctx=context)
    torch.testing.assert_close(with_ctx.log_p_t, serial.log_p_t, rtol=0, atol=1e-5)
    assert abs(with_ctx.log_pi.exp().sum().item() - 1.0) < 1e-6
    assert (with_ctx.log_pi - model.decoder.score_sequences(world, *args).log_pi).abs().max() > 1e-6
    with_ctx.log_pi[0].backward()
    assert features.grad[:, 1].abs().sum() > 0
    with pytest.raises(ValueError, match="outside"):
        args[0]["symbols"][1, 1] = 1
        model.decoder.score_sequences(world, *args)
    args, _ = _tree(_MIXED)
    args[0]["symbols"][3, 3] += 1
    with pytest.raises(ValueError, match="scope"):
        model.decoder.score_sequences(world, *args)
    args, _ = _tree(_MIXED)
    args[2]["symbols"][1] = args[2]["symbols"][0]
    with pytest.raises(ValueError, match="duplicate"):
        model.decoder.score_sequences(world, *args)


@torch.no_grad()
def test_long_allocation_callbacks_and_oversized_beam(make_model, packed_world):
    """多目标分配超过 32 步，金额上下文随前缀变化，超宽束只返回实际完整叶子"""
    model = make_model(16).eval()
    world = model(adapt_batch(packed_world()))
    paths = [(_v(25), *(_i(0) for _ in range(34)), _i(x), _i(2 - x), _STOP) for x in (0, 2)]
    args, masks = _tree(paths)

    def context(prefixes):
        rows = []
        for prefix in prefixes:
            previous = prefix[-1][1] if prefix and prefix[-1][0] == 2 else 0
            rows.append([1 - previous / 2, 0, 2 - previous, 0, 0, float(previous == 2)])
        k = len(prefixes)
        return allocation_context(
            world.h[:, 5:6].expand(k, 1, -1),
            world.h[:, 6:7, None, :].expand(k, 1, 1, -1),
            torch.zeros(k, 1, 1, dtype=torch.bool),
            torch.tensor(rows)[:, None],
        )

    ctx = torch.cat([context([p[:i] for p in paths]) for i in range(len(paths[0]))], 1)
    scores = model.decoder.score_sequences(world, *args, alloc_ctx=ctx)
    serial = model.decoder.score_serial(world, *args, alloc_ctx=ctx)
    torch.testing.assert_close(scores.log_p_t, serial.log_p_t, rtol=0, atol=1e-5)
    beam = beam_search(model.decoder, world, masks, width=8, allocation_fn=context)
    actual = {tuple(map(tuple, p)): logp for p, logp in beam}
    assert len(beam) == len(actual) == len(paths)
    assert max(abs(actual[p] - lp) for p, lp in zip(paths, scores.log_pi.tolist(), strict=True)) < 1e-5


@torch.no_grad()
def test_pointer_scope_checked_in_masks_for_each_frame(make_model, packed_world):
    """Beam 行可以没有教师强制路径，其他帧拒绝绑定到错误请求的候选"""
    model = make_model(16)
    world = model(adapt_batch(packed_world())).select(torch.tensor([0, 0]))
    world.scope[0, 1] = 70
    args, _ = _tree(_MIXED)
    paths, _, masks = args
    offsets = np.array([0, 0, len(_MIXED)])
    scores = model.decoder.score_sequences(world, paths, offsets, masks)
    assert (scores.frames == 1).all()
    assert abs(scores.log_pi.exp().sum().item() - 1) < 1e-6
    symbol = np.flatnonzero(masks["symbols"][:, 0] == 1)[0]
    masks["symbols"][symbol, 3] = 70
    with pytest.raises(ValueError, match="scope"):
        model.decoder.score_sequences(world, paths, offsets, masks)
