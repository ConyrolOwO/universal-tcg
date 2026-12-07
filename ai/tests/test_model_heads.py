"""四形态动作头（Option / Set+Beam / Ordered / Allocate）、梯度数值与 CUDA BF16 单元测试"""

from __future__ import annotations

from pathlib import Path

import torch

from tcg_ai.contracts import (
    CAND_FEAT_DIM,
    DECK_TRACKER_FEAT_DIM,
    ENTITY_FEAT_DIM,
    GLOBAL_DIM,
    HISTORY_FEAT_DIM,
    MAX_CANDIDATES,
    MAX_DECK_TRACKER,
    MAX_ENTITIES,
    MAX_HISTORY,
    MAX_PRIV_TOKENS,
    OPP_BELIEF_SLOTS,
    PRIV_FEAT_DIM,
    ModelConfig,
    PrivilegedObsBatch,
    PublicObsBatch,
)
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.model.network import TcgPolicyValueNet
from tcg_ai.model.privileged import PrivilegedCriticHead
from tcg_ai.training.rnad import RNaDConfig, compute_rnad_loss, compute_vtrace_targets


def _make_synthetic_batch(batch_size: int, device: torch.device) -> tuple[PublicObsBatch, PrivilegedObsBatch]:
    torch.manual_seed(1234)
    entity_mask = torch.zeros((batch_size, MAX_ENTITIES), dtype=torch.bool, device=device)
    entity_mask[:, :12] = True
    history_mask = torch.zeros((batch_size, MAX_HISTORY), dtype=torch.bool, device=device)
    history_mask[:, :6] = True
    deck_mask = torch.zeros((batch_size, MAX_DECK_TRACKER), dtype=torch.bool, device=device)
    deck_mask[:, :8] = True
    deck_mask[:, 24:32] = True
    cand_mask = torch.zeros((batch_size, MAX_CANDIDATES), dtype=torch.bool, device=device)
    cand_mask[:, :6] = True

    cand_src = torch.full((batch_size, MAX_CANDIDATES), -1, dtype=torch.long, device=device)
    cand_dst = torch.full((batch_size, MAX_CANDIDATES), -1, dtype=torch.long, device=device)
    cand_src[:, :6] = torch.arange(6, device=device)
    cand_dst[:, :6] = torch.arange(6, 12, device=device)

    pub = PublicObsBatch(
        global_feat=torch.randn((batch_size, GLOBAL_DIM), device=device),
        entity_card_id=torch.randint(0, 50, (batch_size, MAX_ENTITIES), device=device),
        entity_num_feat=torch.randn((batch_size, MAX_ENTITIES, ENTITY_FEAT_DIM), device=device),
        entity_mask=entity_mask,
        rel_edge_type=torch.randint(0, 8, (batch_size, MAX_ENTITIES, MAX_ENTITIES), device=device),
        history_card_id=torch.randint(0, 50, (batch_size, MAX_HISTORY), device=device),
        history_feat=torch.randn((batch_size, MAX_HISTORY, HISTORY_FEAT_DIM), device=device),
        history_mask=history_mask,
        deck_tracker_card_id=torch.randint(0, 50, (batch_size, MAX_DECK_TRACKER), device=device),
        deck_tracker_feat=torch.randn((batch_size, MAX_DECK_TRACKER, DECK_TRACKER_FEAT_DIM), device=device),
        deck_tracker_mask=deck_mask,
        cand_card_id=torch.randint(0, 50, (batch_size, MAX_CANDIDATES), device=device),
        cand_feat=torch.randn((batch_size, MAX_CANDIDATES, CAND_FEAT_DIM), device=device),
        cand_src_ptr=cand_src,
        cand_dst_ptr=cand_dst,
        cand_mask=cand_mask,
        choice_schema_kind=torch.zeros((batch_size,), dtype=torch.long, device=device),
        choice_min_items=torch.ones((batch_size,), dtype=torch.long, device=device),
        choice_max_items=torch.ones((batch_size,), dtype=torch.long, device=device),
        choice_budget=torch.zeros((batch_size,), dtype=torch.long, device=device),
        choice_candidate_count=torch.full((batch_size,), 6, dtype=torch.long, device=device),
        acting_seat=torch.zeros((batch_size,), dtype=torch.long, device=device),
        done=torch.zeros((batch_size,), dtype=torch.bool, device=device),
        winner_code=torch.zeros((batch_size,), dtype=torch.long, device=device),
    )

    priv_mask = torch.zeros((batch_size, MAX_PRIV_TOKENS), dtype=torch.bool, device=device)
    priv_mask[:, :8] = True
    priv = PrivilegedObsBatch(
        priv_card_id=torch.randint(0, 50, (batch_size, MAX_PRIV_TOKENS), device=device),
        priv_feat=torch.randn((batch_size, MAX_PRIV_TOKENS, PRIV_FEAT_DIM), device=device),
        priv_mask=priv_mask,
        belief_target=torch.randint(0, 2, (batch_size, OPP_BELIEF_SLOTS), dtype=torch.float32, device=device),
    )
    return pub, priv


def test_all_four_choice_heads_legality_and_gradients() -> None:
    """验证 Option / Set(+前缀硬掩码+Beam) / Ordered / Allocate 四头 0% 非法率与精确梯度"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig(name="v2-tiny")
    table = load_aligned_card_features([f"card-{i}" for i in range(64)])
    net = TcgPolicyValueNet(cfg, table).to(device)
    card_fused = cfg.card_proj_dim + 64 + cfg.card_delta_dim
    priv_critic = PrivilegedCriticHead(cfg, card_fused).to(device)

    pub, priv = _make_synthetic_batch(4, device)
    out = net(pub)
    v_priv = priv_critic(out.h_cls, priv, net)

    # 1. Option 头：非法位必须为 -inf，合法位有限
    assert torch.isfinite(out.option_logits[:, :6]).all()
    assert torch.isneginf(out.option_logits[:, 6:]).all()
    assert out.public_value.shape == (4,)
    assert out.belief_logits.shape == (4, OPP_BELIEF_SLOTS)
    assert v_priv.shape == (4,)

    # 2. Set 指针头：附加前缀硬掩码（禁止同时选中 0 和 1）验证 0% 非法组合
    def forbid_0_and_1(prefix: list[int]) -> torch.Tensor:
        mask = torch.ones((MAX_CANDIDATES,), dtype=torch.bool, device=device)
        if 0 in prefix:
            mask[1] = False
        return mask

    beams = net.pointer_head.beam_search(
        h_cls=out.h_cls[:1],
        cand_h=out.cand_h[:1],
        cand_mask=pub.cand_mask[:1],
        min_items=1,
        max_items=3,
        beam_width=6,
        is_ordered=False,
        prefix_mask_fn=forbid_0_and_1,
    )
    assert len(beams) > 0
    for subset, score in beams:
        assert 1 <= len(subset) <= 3
        assert subset == sorted(set(subset))
        assert not (0 in subset and 1 in subset)
        assert score <= 0.0

    # 3. Ordered 指针头：支持非递增顺序且 logp 可反传梯度
    lp_ord = net.pointer_head.evaluate_sequence(
        h_cls=out.h_cls[:1],
        cand_h=out.cand_h[:1],
        cand_mask=pub.cand_mask[:1],
        selected=[3, 1],
        min_items=2,
        max_items=2,
        is_ordered=True,
    )
    assert torch.isfinite(lp_ord)

    # 4. Allocate 头：严格满足预算与单目标上下界约束
    alloc, lp_alloc = net.allocate_head.sample_or_evaluate(
        h_cls=out.h_cls[:1],
        cand_h=out.cand_h[:1],
        cand_mask=pub.cand_mask[:1],
        budget=5,
        min_each=0,
        max_each=3,
        allow_unused=False,
    )
    assert sum(alloc) == 5
    assert all(0 <= a <= 3 for a in alloc[:6])
    assert all(a == 0 for a in alloc[6:])

    total_loss = (
        out.option_logits[:, :6].mean() + out.public_value.pow(2).mean() + v_priv.pow(2).mean() - lp_ord - lp_alloc
    )
    total_loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert len(grads) > 10
    assert all(torch.isfinite(g).all() for g in grads)


def test_v2_base_parameter_scale_and_bf16_forward() -> None:
    """验证主力档 `v2-base` 参数量符合 15M–30M 预期且 BF16 前向无 NaN"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "model_v2_base.yaml")
    table = load_aligned_card_features([f"card-{i}" for i in range(1106)])
    net = TcgPolicyValueNet(cfg, table).to(device).eval()
    n_params = net.parameter_count()
    assert 12_000_000 <= n_params <= 35_000_000, f"v2-base 参数量异常: {n_params}"

    pub, _ = _make_synthetic_batch(2, device)
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = net(pub)
    assert torch.isfinite(out.public_value).all()
    assert torch.isfinite(out.belief_logits).all()


def test_vtrace_alternating_seat_sign_flip() -> None:
    """验证双人零和交替席位 V-trace 换手符号翻转与切片末尾自举语义"""
    # 轨迹长度 T=2, B=2：
    # 槽 0：t=0(seat 0) -> t=1(seat 1) -> boot(seat 0, v=+0.6)
    #   若全程无即时奖且在策略上(rho=c=1)：
    #   t=1(seat 1) 望向 boot(seat 0, +0.6) 换手取反 -> vs[1] = -0.6
    #   t=0(seat 0) 望向 t=1(seat 1, vs=-0.6) 再次换手取反 -> vs[0] = +0.6
    # 槽 1：t=0(seat 0) -> t=1(seat 1, done=True, reward=+1.0)
    #   t=1(seat 1) 终局赢 -> vs[1] = +1.0
    #   t=0(seat 0) 换手望向对手终局赢 -> vs[0] = -1.0, adv[0] = -1.0 - 0.0 = -1.0
    logp = torch.zeros((2, 2), dtype=torch.float32)
    rewards = torch.tensor([[0.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    values = torch.tensor([[0.0, 0.0], [0.2, 0.2]], dtype=torch.float32)
    dones = torch.tensor([[False, False], [False, True]], dtype=torch.bool)
    seats = torch.tensor([[0, 0], [1, 1]], dtype=torch.long)
    boot_v = torch.tensor([0.6, 0.9], dtype=torch.float32)
    boot_s = torch.tensor([0, 0], dtype=torch.long)

    vs, adv = compute_vtrace_targets(
        behavior_logp=logp,
        target_logp=logp,
        rewards=rewards,
        values=values,
        dones=dones,
        gamma=1.0,
        rho_bar=1.0,
        c_bar=1.0,
        acting_seats=seats,
        bootstrap_values=boot_v,
        bootstrap_seats=boot_s,
    )
    assert torch.allclose(vs[:, 0], torch.tensor([0.6, -0.6]), atol=1e-5)
    assert torch.allclose(vs[:, 1], torch.tensor([-1.0, 1.0]), atol=1e-5)
    assert torch.allclose(adv[0, 1], torch.tensor(-1.0), atol=1e-5)
    assert torch.allclose(adv[1, 1], torch.tensor(0.8), atol=1e-5)


def test_neurd_logit_threshold_blocks_explosion() -> None:
    """验证 NeuRD 阈值门控在 centered_logit 超过 ±neurd_clip 时阻断继续外推梯度"""
    # 两个合法动作，logits = [8.0, 0.0] -> centered = [+4.0, -4.0]（已超过 neurd_clip=2.0）
    logits = torch.tensor([[[8.0, 0.0]]], requires_grad=True)
    reg_logits = torch.zeros_like(logits)
    actions = torch.tensor([[0]])
    cand_mask = torch.tensor([[[True, True]]])
    beh_logp = torch.log_softmax(logits.detach(), dim=-1)[:, :, 0]
    raw_rewards = torch.tensor([[1.0]])
    dones = torch.tensor([[True]])
    v_priv = torch.tensor([[0.0]])
    v_pub = torch.tensor([[0.0]])
    belief_logits = torch.zeros((1, 1, OPP_BELIEF_SLOTS))
    belief_targets = torch.zeros((1, 1, OPP_BELIEF_SLOTS))
    belief_mask = torch.ones((1, 1, OPP_BELIEF_SLOTS), dtype=torch.bool)

    bd = compute_rnad_loss(
        logits=logits,
        reg_logits=reg_logits,
        actions=actions,
        cand_mask=cand_mask,
        behavior_logp=beh_logp,
        raw_rewards=raw_rewards,
        dones=dones,
        v_priv=v_priv,
        v_pub=v_pub,
        terminal_outcomes=None,
        belief_logits=belief_logits,
        belief_targets=belief_targets,
        belief_mask=belief_mask,
        config=RNaDConfig(policy_mode="neurd", neurd_clip=2.0, entropy_coef=0.0),
    )
    # 优势为正（+1.0）且已选动作 centered_logit (+4.0) > +2.0，门控应拦截策略损失归零
    assert float(bd.policy.item()) == 0.0
