"""G1 混长 STOP、逐项屏蔽、配对来源和纯网重新加载。"""

from dataclasses import replace

import numpy as np
import pytest
import torch
from safetensors import safe_open

from tcg_ai.common.checkpoint.weights import load_v4_inference_safetensors
from tcg_ai.common.features.batch import adapt_batch
from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.training.learner.consequence import G1Training, PairedReturns


def _input():
    # 分别在位置 1 和 2 预测 STOP。
    def v(x):
        return [0, x, 0, 0]

    p = [1, 5, 0, 71]

    def pack(items, offsets):
        return {"symbols": np.array(items, np.uint64), "offsets": np.array(offsets, np.uint64)}

    seq = pack([v(1), v(0), v(5), p, v(0)], [0, 2, 5])
    mask = pack([v(1), v(5), v(0), v(1), v(5), p, v(0)], [0, 2, 3, 5, 6, 7])
    return seq, np.array([0, 2]), mask


def test_gradient_export_smoke(make_model, packed_world, tmp_path):
    """不同路径长度取真实 STOP，两个头单独求导到共享层，更新后剥离并严格复读。"""
    net = make_model(16)
    batch = adapt_batch(packed_world())
    args = _input()
    z = []
    train = G1Training(net, mode="FQ", scope="partial")
    hook = net.decoder.norm.register_forward_hook(lambda _m, _x, out: z.append(out))
    baseline = net.score_actions(batch, *args)
    hook.remove()
    result = train(batch, *args)
    assert baseline.z_a is None and torch.equal(result.log_pi, baseline.log_pi)
    assert torch.equal(result.z_a, z[0][[0, 1], [1, 2]])
    labels = dict(
        score=torch.tensor([[1.0, 0.0], [float("nan"), 0.0]]),
        alive=torch.tensor([[1.0, 0.0], [0.0, float("nan")]]),
        control=torch.tensor([1, -4]),
        combat=torch.tensor([0, 3]),
    )
    mask = dict(
        score=torch.tensor([True, False]),
        alive=torch.tensor([[True, True], [True, False]]),
        control=torch.tensor([True, False]),
        combat=torch.tensor([True, True]),
    )
    f = sum(train.consequence.losses(result.z_a, labels, mask).values())
    pairs = torch.tensor([[0, 1]])

    def q(interval):
        return train.continuation.loss(result.z_a, pairs, result.frames, torch.tensor([interval]))

    assert q([0.2, -0.1, 0.5]).item() == q([0.5, 0.0, 1.0]).item() == q([float("nan")] * 3).item() == 0
    with pytest.raises(ValueError, match="sibling"):
        train.continuation.loss(result.z_a, pairs, torch.tensor([0, 1]), torch.zeros(1, 3))
    value = q([0.8, 0.1, 1.0])
    for loss in (f, value):
        for grad in torch.autograd.grad(
            loss, [net.decoder.start, next(net.encoder.layers[-1].parameters())], retain_graph=True
        ):
            assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    opt = torch.optim.SGD(train.parameters(), lr=0.001)
    (f + value).backward()
    opt.step()
    path = tmp_path / "g1.inference.safetensors"
    meta = dict(card_ids_sha256="a" * 64, embedding_sha256="b" * 64)
    train.export(path, **meta)
    with safe_open(path, framework="pt") as archive:
        assert set(archive.keys()) == set(dict(net.named_parameters()))
    fresh = load_v4_inference_safetensors(path, make_model(16), **meta)
    with torch.inference_mode():
        assert torch.equal(fresh.score_actions(batch, *args).log_pi, net.eval().score_actions(batch, *args).log_pi)


@pytest.mark.parametrize("scope", ["probe", "decoder", "partial"])
def test_freeze_boundaries(make_model, scope):
    """共享动词表不可通过另一个别名被打开。"""
    net = G1Training(make_model(16), scope=scope).backbone
    assert not net.encoder.tokens.verb_embedding.weight.requires_grad
    assert net.decoder.start.requires_grad == (scope != "probe")
    assert any(p.requires_grad for p in net.encoder.parameters()) == (scope == "partial")


def test_same_world_and_policy_only():
    """拒绝不同随机流、不同教师和私有续策。"""
    w = tuple(range(32))
    arm = PairedReturns(w, "policy", (1,) * 32)
    assert arm.difference(PairedReturns(w, "policy", (0,) * 32))[1] > 0
    for worlds, policy, public in [(w[::-1], "policy", True), (w, "new", True), (w, "policy", False)]:
        with pytest.raises(ValueError):
            arm.difference(PairedReturns(worlds, policy, (0,) * 32, public))


def test_two_paths_reach_zero_gate(make_model, packed_world):
    """门值初始为零时两个损失仍分别到达门和最后一个图层，未决行保持零梯度。"""
    config = replace(make_model(16).config, use_deck_summary=True)
    net = V4Model(config, torch.randn(128, 16))
    train = G1Training(net, scope="partial", mode="FQ")
    obs = {**packed_world(), "own_pool": np.array([[0, 4, 3]], dtype=np.int64)}
    result = train(adapt_batch(obs, config=config), *_input())
    gate = net.encoder.deck_gate
    assert float(gate.detach()) == 0
    f = train.consequence(result.z_a)["score"].square().mean()
    pair = torch.tensor([[0, 1]])

    def q(bounds):
        return train.continuation.loss(result.z_a, pair, result.frames, torch.tensor([bounds]))

    for loss in (f, q([0.9, 0.1, 1.0])):
        for g in torch.autograd.grad(
            loss, [gate, net.decoder.start, net.encoder.layers[-1].qkv.weight], retain_graph=True
        ):
            assert torch.isfinite(g).all() and g.abs().sum() > 0
    assert torch.autograd.grad(q([0.2, -0.5, 1.0]), gate)[0].item() == 0


def test_offline_world_inputs_require_opt_in(ext, pack_path, decks_dir):
    """线上环境没有构造干预战斗或注入离线配对的权限。"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True)
    with pytest.raises(ValueError, match="privileged"):
        pool.diagnostic_worlds(0, [3])
    with pytest.raises(ValueError, match="privileged"):
        pool.diagnostic_combat(0, 83, 0, "", [""], 0)
