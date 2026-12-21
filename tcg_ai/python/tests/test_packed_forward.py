"""验证 feat3 网络指向性、动态分桶与全图编译"""

from copy import deepcopy
from dataclasses import fields
from itertools import product

import pytest
import torch
from test_model_heads import _make_synthetic_batch

from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import (
    MAX_CANDIDATES,
    MAX_ENTITIES,
    NUM_REL_EDGE_TYPES,
    ModelConfig,
    PublicObsBatch,
)
from tcg_ai.common.models.graph_policy.network import PublicForwardOutput, TcgPolicyValueNetV3
from tcg_ai.common.models.graph_policy.privileged import PrivilegedCriticHeadV3


def _network(cfg: ModelConfig | None = None) -> tuple[TcgPolicyValueNetV3, PrivilegedCriticHeadV3]:
    torch.manual_seed(842)
    cfg = cfg or ModelConfig(
        d_model=32, nhead=4, d_ff=64, num_layers=2, cand_layers=2, card_proj_dim=16, use_aux_search_value_head=True
    )
    table = load_aligned_card_features([f"card-{index}" for index in range(64)])
    net = TcgPolicyValueNetV3(cfg, table)
    fused_dim = cfg.card_proj_dim + table.struct_features.shape[1] + cfg.card_delta_dim
    critic = PrivilegedCriticHeadV3(cfg, fused_dim)
    with torch.no_grad():
        for block in net.blocks:
            block.rel_bias.weight.normal_(std=0.2)
        net.card_delta.weight.normal_(std=0.1)
        critic.value_out[-1].weight.normal_(std=0.2)
    return net, critic


def _observations(entities: list[int], candidates: list[int], pointer: int, batch_size: int = 3) -> PublicObsBatch:
    obs, _ = _make_synthetic_batch(batch_size, torch.device("cpu"))
    obs.entity_mask.zero_()
    obs.entity_mask[0, entities] = True
    obs.entity_mask[1:, :2] = True
    obs.cand_mask.zero_()
    obs.cand_mask[0, candidates] = True
    obs.cand_mask[1, :1] = True
    obs.done[-1] = True
    obs.cand_src_ptr.fill_(-1)
    obs.cand_dst_ptr.fill_(-1)
    obs.prompt_source_ptr.fill_(-1)
    obs.cand_src_ptr[0, candidates[-1]] = pointer
    obs.cand_dst_ptr[0, candidates[-1]] = entities[-1]
    obs.cand_dst_ptr[1, 0] = 1
    return obs


@pytest.mark.parametrize(
    ("entities", "candidates", "pointer", "buckets"),
    [
        (list(range(0, 30, 2)), [0], 31, (32, 16)),
        ([*range(20), *range(40, 60)], [*range(11), 15], 62, (64, 16)),
        (list(range(10)), [*range(27), 31], 95, (96, 32)),
        (list(range(MAX_ENTITIES)), list(range(MAX_CANDIDATES)), 100, (96, 64)),
        ([0, 66], [43], -7, (96, 64)),
    ],
)
def test_packed_outputs_match_full(
    entities: list[int], candidates: list[int], pointer: int, buckets: tuple[int, int]
) -> None:
    """核对稀疏空洞、非零指针、溢出指针和终局空候选行的前向结果"""
    net, _ = _network()
    net.eval()
    obs = _observations(entities, candidates, pointer)
    assert net._bucket_sizes(obs) == buckets

    with torch.no_grad():
        packed, full = net(obs), net(obs, force_full=True)
    for field in fields(PublicForwardOutput):
        torch.testing.assert_close(getattr(packed, field.name), getattr(full, field.name), atol=1e-5, rtol=0)
    assert torch.count_nonzero(packed.cand_h[~obs.cand_mask]) == 0
    assert torch.count_nonzero(packed.ent_h[~obs.entity_mask]) == 0
    assert torch.isneginf(packed.option_logits[-1]).all()


def test_packed_valid_gradients_match_full() -> None:
    """核对缩短注意力矩阵后有效输出对原权重的反向传播"""
    net, _ = _network()
    obs = _observations([0, 5, 25], [1, 11], 29)

    def _loss(out: PublicForwardOutput) -> torch.Tensor:
        assert out.aux_search_value_logit is not None
        return (
            out.cand_h[obs.cand_mask].square().mean()
            + out.option_logits[obs.cand_mask].square().mean()
            + out.h_cls.square().mean()
            + out.ent_h[obs.entity_mask].square().mean()
            + out.public_value.square().mean()
            + out.aux_tempo.square().mean()
            + out.belief_logits.square().mean()
            + out.aux_search_value_logit.square().mean()
        )

    params = tuple(net.parameters())
    reference = torch.autograd.grad(_loss(net(obs, force_full=True)), params, allow_unused=True)
    packed = torch.autograd.grad(_loss(net(obs)), params, allow_unused=True)
    for actual, expected in zip(packed, reference, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)


def test_prompt_pointer_extends_bucket_and_directional_fields_change_logits() -> None:
    """检验独立的选票来源指针、来源卡、历史动作码与有向图关系边进入候选打分"""
    net, _ = _network()
    net.eval()
    obs = _observations([0, 1], [0, 1], 1)
    assert net._bucket_sizes(obs) == (32, 16)
    obs.prompt_source_ptr[0] = 80
    assert net._bucket_sizes(obs) == (MAX_ENTITIES, 16)
    obs.entity_mask[0, 80] = True
    obs.entity_mask[0, 85] = True
    obs.rel_edge_type[0, 85, 0] = 0
    with torch.no_grad():
        original = net(obs).option_logits[0, :2]
        obs.prompt_source_ptr[0] = 85
        new_pointer = net(obs).option_logits[0, :2]
        assert (original - new_pointer).abs().max() > 1e-5
        obs.prompt_source_card_id[0] = 17
        new_card = net(obs).option_logits[0, :2]
        assert (new_pointer - new_card).abs().max() > 1e-5
        obs.history_action_kind[0, 0] ^= 1
        new_history = net(obs).option_logits[0, :2]
        assert (new_card - new_history).abs().max() > 1e-5
        obs.rel_edge_type[0, 85, 0] = NUM_REL_EDGE_TYPES - 1
        new_edge = net(obs).option_logits[0, :2]
        assert (new_history - new_edge).abs().max() > 1e-5


def test_compile_runs_all_buckets_and_preserves_state_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    """用 Dynamo 捕获全图，核对所有分桶与编译前权重键名"""
    public, private = _network()
    public.eval()
    private.eval()
    public_state = public.state_dict()
    private_state = private.state_dict()
    eager_public = deepcopy(public)
    eager_private = deepcopy(private)
    compile_fn = torch.compile

    def _compile_to_eager(fn, **kwargs):
        assert kwargs["fullgraph"] is True
        assert kwargs["dynamic"] is True
        return compile_fn(fn, backend="eager", **kwargs)

    monkeypatch.setattr(torch, "compile", _compile_to_eager)
    public.enable_compile()
    private.enable_compile()

    _, priv_obs = _make_synthetic_batch(3, torch.device("cpu"))
    priv_obs.priv_mask[-1].zero_()
    for ent_len, cand_len in product((32, 64, 96), (16, 32, 64)):
        obs = _observations([0, ent_len - 1], [cand_len - 1], ent_len - 2)
        obs.prompt_source_ptr[0] = ent_len - 1
        obs.entity_mask[-1].zero_()
        with torch.no_grad():
            expected = eager_public(obs, force_full=True)
            actual = public(obs)
            torch.testing.assert_close(actual.option_logits, expected.option_logits)
            torch.testing.assert_close(actual.cand_h[obs.cand_mask], expected.cand_h[obs.cand_mask])
            torch.testing.assert_close(actual.h_cls, expected.h_cls)
            assert actual.aux_search_value_logit is not None
            torch.testing.assert_close(actual.aux_search_value_logit, expected.aux_search_value_logit)
            torch.testing.assert_close(actual.aux_search_value, expected.aux_search_value)
            value = private(actual, priv_obs, public, entity_mask=obs.entity_mask)
            expected_value = eager_private(expected, priv_obs, eager_public, entity_mask=obs.entity_mask)
            assert torch.isfinite(value).all()
            torch.testing.assert_close(value, expected_value)
            torch.testing.assert_close(value[-1], actual.public_value[-1])

    public.train()
    private.train()
    obs = _observations([0, 43], [0, 27], 41, batch_size=4)
    _, priv_obs = _make_synthetic_batch(4, torch.device("cpu"))
    actual = public(obs)
    private_value = private(actual, priv_obs, public, entity_mask=obs.entity_mask)
    total = actual.option_logits[obs.cand_mask].sum() + private_value.sum()
    total.backward()
    for tensor in (public.option_head[0].weight, private.priv_proj.weight):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()

    for net, state in ((public, public_state), (private, private_state)):
        assert net.state_dict().keys() == state.keys()
        assert all("_orig_mod" not in key for key in state)
        net.load_state_dict(state, strict=True)


def test_compile_cache_covers_rollout_anchor_and_learner(monkeypatch: pytest.MonkeyPatch) -> None:
    """交替运行推理、目标网络和训练分桶，并核对调用后恢复宿主缓存上限"""
    from torch._dynamo import config as dynamo_config

    cfg = ModelConfig(d_model=8, nhead=1, d_ff=16, num_layers=1, cand_layers=1, priv_layers=1, card_proj_dim=4)
    policy, critic = _network(cfg)
    anchor = deepcopy(policy).eval()
    compile_fn = torch.compile
    graphs = []

    def _record(graph, _inputs):
        graphs.append(graph)
        return graph.forward

    def _compile_to_eager(fn, **kwargs):
        return compile_fn(fn, backend=_record, **kwargs)

    monkeypatch.setattr(torch, "compile", _compile_to_eager)
    for model in (policy, critic, anchor):
        model.enable_compile()

    key = "recompile_limit" if hasattr(dynamo_config, "recompile_limit") else "cache_size_limit"
    original = getattr(dynamo_config, key)
    with dynamo_config.patch({key: 2}):
        for ent_len, cand_len, batch in ((32, 16, 2), (64, 32, 3)):
            obs = _observations([0, ent_len - 1], [0, cand_len - 1], ent_len - 2, batch_size=batch)
            _, priv = _make_synthetic_batch(batch, torch.device("cpu"))
            policy.eval()
            with torch.no_grad():
                assert torch.isfinite(policy(obs).public_value).all()
            policy.train()
            with torch.no_grad():
                assert torch.isfinite(anchor(obs).public_value).all()
                assert torch.isfinite(critic(policy(obs), priv, policy, entity_mask=obs.entity_mask)).all()

            policy.zero_grad(set_to_none=True)
            critic.zero_grad(set_to_none=True)
            out = policy(obs)
            loss = (
                out.option_logits[obs.cand_mask].mean() + critic(out, priv, policy, entity_mask=obs.entity_mask).mean()
            )
            loss.backward()
            assert torch.isfinite(policy.option_head[0].weight.grad).all()
            assert getattr(dynamo_config, key) == 2
    assert getattr(dynamo_config, key) == original
    assert len(graphs) > 2
