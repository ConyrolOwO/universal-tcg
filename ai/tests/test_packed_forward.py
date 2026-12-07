"""验证公开网络分桶裁剪、原数学定义与编译状态兼容性"""

from copy import deepcopy
from dataclasses import fields
from itertools import product

import pytest
import torch
import torch.nn.functional as F
from test_model_heads import _make_synthetic_batch

from tcg_ai.contracts import MAX_CANDIDATES, MAX_ENTITIES, OPP_BELIEF_SLOTS, ModelConfig, PublicObsBatch
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.model.network import PublicForwardOutput, TcgPolicyValueNet
from tcg_ai.model.privileged import PrivilegedCriticHead


def _network(cfg: ModelConfig | None = None) -> tuple[TcgPolicyValueNet, PrivilegedCriticHead]:
    cfg = cfg or ModelConfig(d_model=32, nhead=4, d_ff=64, num_layers=2, cand_layers=2, card_proj_dim=16)
    table = load_aligned_card_features([f"card-{index}" for index in range(64)])
    net = TcgPolicyValueNet(cfg, table)
    fused_dim = cfg.card_proj_dim + table.struct_features.shape[1] + cfg.card_delta_dim
    critic = PrivilegedCriticHead(cfg, fused_dim)
    with torch.no_grad():
        for block in net.blocks:
            block.rel_bias.weight.normal_(std=0.2)
        net.card_delta.weight.normal_(std=0.1)
        critic.value_out[-1].weight.normal_(std=0.2)
    return net, critic


def _legacy_forward(net: TcgPolicyValueNet, obs: PublicObsBatch) -> PublicForwardOutput:
    bsz, entity_end = obs.batch_size, 1 + MAX_ENTITIES
    segment = net.segment_embed.weight
    cls = net.cls_proj(obs.global_feat).unsqueeze(1) + segment[0]
    ents = net.entity_proj(torch.cat((net.embed_cards(obs.entity_card_id), obs.entity_num_feat), dim=-1)) + segment[1]
    hist = net.history_proj(torch.cat((net.embed_cards(obs.history_card_id), obs.history_feat), dim=-1)) + segment[2]
    deck = net.deck_proj(torch.cat((net.embed_cards(obs.deck_tracker_card_id), obs.deck_tracker_feat), dim=-1))
    seq = torch.cat((cls, ents, hist, deck + segment[3]), dim=1)
    seq_mask = torch.cat(
        (torch.ones_like(obs.entity_mask[:, :1]), obs.entity_mask, obs.history_mask, obs.deck_tracker_mask), dim=1
    )
    for block in net.blocks:
        _, length, dim = seq.shape
        qkv = block.qkv(block.norm1(seq)).view(bsz, length, 3, block.nhead, block.head_dim)
        q, k, v = (item.transpose(1, 2) for item in qkv.unbind(dim=2))
        bias = q.new_zeros((bsz, block.nhead, length, length))
        bias[:, :, 1:entity_end, 1:entity_end] = block.rel_bias(obs.rel_edge_type).to(q.dtype).permute(0, 3, 1, 2)
        bias = bias.masked_fill((~seq_mask)[:, None, None, :], float("-inf"))
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        seq = seq + block.drop(block.out_proj(attention.transpose(1, 2).contiguous().view(bsz, length, dim)))
        seq = seq + block.ffn(block.norm2(seq))
    seq = net.final_norm(seq)
    h_cls = seq[:, 0, :]
    ent_h = seq[:, 1:entity_end, :]
    src, dst = (
        ent_h.gather(1, pointer.clamp(0, MAX_ENTITIES - 1).unsqueeze(-1).expand(-1, -1, ent_h.shape[-1]))
        * (pointer >= 0).unsqueeze(-1).to(ent_h.dtype)
        for pointer in (obs.cand_src_ptr, obs.cand_dst_ptr)
    )
    cand_h = net.cand_proj(torch.cat((net.embed_cards(obs.cand_card_id), obs.cand_feat, src, dst), dim=-1))
    for block in net.cand_blocks:
        kv = block.norm_kv(seq)
        cross, _ = block.cross_attn(block.norm_q(cand_h), kv, kv, key_padding_mask=~seq_mask, need_weights=False)
        cand_h = cand_h + cross
        s = block.norm_self(cand_h)
        mask = obs.cand_mask.clone()
        empty = ~mask.any(dim=1)
        if empty.any():
            mask[empty, 0] = True
        own, _ = block.self_attn(s, s, s, key_padding_mask=~mask, need_weights=False)
        cand_h = cand_h + own * obs.cand_mask.unsqueeze(-1).to(cand_h.dtype)
        cand_h = cand_h + block.ffn(block.norm_ffn(cand_h))
    mask = obs.cand_mask.clone()
    empty = ~mask.any(dim=1)
    if empty.any():
        mask[empty, 0] = True
    logits = net.option_head(cand_h).squeeze(-1).masked_fill(~mask, float("-inf"))
    belief_input = torch.cat(
        (seq[:, -OPP_BELIEF_SLOTS:, :], h_cls[:, None, :].expand(-1, OPP_BELIEF_SLOTS, -1)), dim=-1
    )
    return PublicForwardOutput(
        h_cls=h_cls,
        cand_h=cand_h,
        option_logits=logits,
        public_value=net.public_value_head(h_cls).squeeze(-1).tanh(),
        aux_tempo=net.aux_tempo_head(h_cls).squeeze(-1),
        belief_logits=net.belief_head(belief_input).squeeze(-1),
    )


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
def test_packed_outputs_match_full_and_legacy(
    entities: list[int], candidates: list[int], pointer: int, buckets: tuple[int, int]
) -> None:
    """核对稀疏空洞、非零指针、溢出指针和终局空候选行的前向结果"""
    net, _ = _network()
    net.eval()
    obs = _observations(entities, candidates, pointer)
    assert net._bucket_sizes(obs) == buckets

    with torch.no_grad():
        packed, full, legacy = net(obs), net(obs, force_full=True), _legacy_forward(net, obs)
    for field in fields(PublicForwardOutput):
        torch.testing.assert_close(getattr(packed, field.name), getattr(full, field.name))
        if field.name != "cand_h":
            torch.testing.assert_close(getattr(packed, field.name), getattr(legacy, field.name))
    torch.testing.assert_close(packed.cand_h[obs.cand_mask], legacy.cand_h[obs.cand_mask])
    assert torch.count_nonzero(legacy.cand_h[~obs.cand_mask]) > 0
    assert torch.count_nonzero(packed.cand_h[~obs.cand_mask]) == 0
    assert torch.isfinite(packed.option_logits[-1, 0]) and torch.isneginf(packed.option_logits[-1, 1:]).all()


def test_packed_valid_gradients_match_legacy() -> None:
    """核对缩短注意力矩阵后有效输出对原权重的反向传播"""
    net, _ = _network()
    obs = _observations([0, 5, 25], [1, 11], 29)

    def _loss(out: PublicForwardOutput) -> torch.Tensor:
        return (
            out.cand_h[obs.cand_mask].square().mean()
            + out.option_logits[obs.cand_mask].square().mean()
            + out.h_cls.square().mean()
            + out.public_value.square().mean()
            + out.aux_tempo.square().mean()
            + out.belief_logits.square().mean()
        )

    params = tuple(net.parameters())
    reference = torch.autograd.grad(_loss(_legacy_forward(net, obs)), params, allow_unused=True)
    packed = torch.autograd.grad(_loss(net(obs)), params, allow_unused=True)
    for actual, expected in zip(packed, reference, strict=True):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)


def test_compile_runs_all_buckets_and_preserves_state_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    """用真实 Dynamo fullgraph 捕获验证无断图及严格加载旧键名"""
    public, private = _network()
    public.eval()
    private.eval()
    public_state = public.state_dict()
    private_state = private.state_dict()
    compile_fn = torch.compile

    def _compile_to_eager(fn, **kwargs):
        assert kwargs["fullgraph"] is True
        return compile_fn(fn, backend="eager", **kwargs)

    monkeypatch.setattr(torch, "compile", _compile_to_eager)
    public.enable_compile()
    private.enable_compile()

    _, priv_obs = _make_synthetic_batch(3, torch.device("cpu"))
    priv_obs.priv_mask[-1].zero_()
    for ent_len, cand_len in product((32, 64, 96), (16, 32, 64)):
        obs = _observations([0, ent_len - 1], [cand_len - 1], ent_len - 2)
        with torch.no_grad():
            expected = _legacy_forward(public, obs)
            actual = public(obs)
            torch.testing.assert_close(actual.option_logits, expected.option_logits)
            torch.testing.assert_close(actual.cand_h[obs.cand_mask], expected.cand_h[obs.cand_mask])
            torch.testing.assert_close(actual.h_cls, expected.h_cls)
            value = private(actual.h_cls, priv_obs, public)
            prior = public.public_value_head(actual.h_cls[-1]).squeeze().tanh()
            assert torch.isfinite(value).all()
            torch.testing.assert_close(value[-1], prior)

    public.train()
    private.train()
    obs = _observations([0, 43], [0, 27], 41, batch_size=4)
    _, priv_obs = _make_synthetic_batch(4, torch.device("cpu"))
    actual = public(obs)
    private_value = private(actual.h_cls, priv_obs, public)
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
                assert torch.isfinite(critic(policy(obs).h_cls, priv, policy)).all()

            policy.zero_grad(set_to_none=True)
            critic.zero_grad(set_to_none=True)
            out = policy(obs)
            loss = out.option_logits[obs.cand_mask].mean() + critic(out.h_cls, priv, policy).mean()
            loss.backward()
            assert torch.isfinite(policy.option_head[0].weight.grad).all()
            assert getattr(dynamo_config, key) == 2
    assert getattr(dynamo_config, key) == original
    assert len(graphs) > 2
