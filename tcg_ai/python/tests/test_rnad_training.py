"""验证 NeuRD、错误截断与 Set 指针头的实际训练更新"""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch
from test_model_heads import _make_synthetic_batch

from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import MAX_CANDIDATES, ChoiceSchemaKind, ModelConfig, PublicObsBatch
from tcg_ai.common.training.learner.rnad import (
    RNaDConfig,
    compute_rnad_loss,
    compute_vtrace_targets,
    prepare_rnad_targets,
)
from tcg_ai.common.training.rollout.runner import AllocateDecisions, PointerDecisions, SetDecisions, TrainingBundle


def test_vtrace_pg_is_default_exact_and_bounded_on_rare_actions() -> None:
    """验证默认 R-NaD + V-trace 策略梯度在极低概率动作上梯度天然有界且与精确策略梯度一致"""
    logits = torch.tensor([[[0.0, -9.0]]], requires_grad=True)  # action 1 prob ≈ 1.2e-4
    actions = torch.tensor([[1]])
    behavior = torch.log_softmax(logits.detach(), dim=-1)[..., 1]
    result = compute_rnad_loss(
        logits=logits,
        reg_logits=logits.detach(),
        actions=actions,
        cand_mask=torch.ones_like(logits, dtype=torch.bool),
        behavior_logp=behavior,
        raw_rewards=torch.tensor([[1.0]]),
        dones=torch.ones_like(actions, dtype=torch.bool),
        v_priv=torch.tensor([[-1.0]]),
        v_pub=torch.tensor([[-1.0]]),
        terminal_outcomes=None,
        belief_logits=torch.zeros((1, 1, 1)),
        belief_targets=torch.zeros((1, 1, 1)),
        belief_mask=torch.zeros((1, 1, 1), dtype=torch.bool),
        config=RNaDConfig(eta=0.0, entropy_coef=0.0),
    )
    result.policy.backward()
    assert logits.grad is not None
    # 优势为 +2.0，策略梯度为 (pi - e_a) * 2.0，范数严格有界（无 1/mu 20x 放大）
    probs = torch.softmax(logits.detach(), dim=-1)
    expected = (probs - torch.tensor([[[0.0, 1.0]]])) * 2.0
    torch.testing.assert_close(logits.grad, expected)
    assert logits.grad.norm().item() < 3.0


def test_neurd_sample_correction_matches_full_action_gradient() -> None:
    """验证 neurd 消融模式下频率为八比二的样本恢复全动作中心化 NeuRD 梯度，且乘积受裁剪保护"""
    shared_logits = torch.tensor([0.8, 0.2]).log().requires_grad_()
    logits = shared_logits.view(1, 1, 2).expand(1, 10, 2)
    actions = torch.tensor([[0] * 8 + [1] * 2])
    behavior = shared_logits.detach()[actions]
    rewards = torch.where(actions == 0, 1.0, -1.0)
    values = torch.full_like(rewards, 0.6)
    belief = torch.zeros((1, 10, 1))
    result = compute_rnad_loss(
        logits=logits,
        reg_logits=logits.detach(),
        actions=actions,
        cand_mask=torch.ones_like(logits, dtype=torch.bool),
        behavior_logp=behavior,
        raw_rewards=rewards,
        dones=torch.ones_like(actions, dtype=torch.bool),
        v_priv=values,
        v_pub=values,
        terminal_outcomes=None,
        belief_logits=belief,
        belief_targets=belief,
        belief_mask=belief.bool(),
        config=RNaDConfig(policy_mode="neurd", eta=0.0, entropy_coef=0.0, neurd_clip=10.0),
    )
    result.policy.backward()
    full_action_loss = -(shared_logits - shared_logits.mean()).dot(torch.tensor([0.4, -1.6]))
    expected = torch.autograd.grad(full_action_loss, shared_logits)[0]
    torch.testing.assert_close(shared_logits.grad, expected)


def test_invalid_step_cuts_vtrace_before_action_and_masks_all_losses() -> None:
    """验证错误步断链保留错误前状态自举，并剔除所有错误步损失"""
    action = torch.zeros((3, 1), dtype=torch.long)
    logp = torch.zeros((3, 1))
    rewards = torch.tensor([[0.0], [100.0], [1.0]])
    dones = torch.tensor([[False], [True], [True]])
    seats = torch.tensor([[0], [1], [0]])
    values = torch.tensor([[0.1], [0.4], [-0.8]])
    valid = torch.tensor([[True], [False], [True]])
    targets, advantages = compute_vtrace_targets(
        logp, logp, rewards, values, dones, acting_seats=seats, loss_mask=valid
    )
    torch.testing.assert_close(targets[:, 0], torch.tensor([-0.4, 0.4, 1.0]))
    assert advantages[1, 0] == 0.0

    logits = torch.zeros((3, 1, 2), requires_grad=True)
    private = values.clone().requires_grad_()
    public = values.clone().requires_grad_()
    belief = torch.zeros((3, 1, 1), requires_grad=True)
    loss = compute_rnad_loss(
        logits=logits,
        reg_logits=torch.ones_like(logits),
        actions=action,
        cand_mask=torch.ones_like(logits, dtype=torch.bool),
        behavior_logp=torch.full_like(logp, -torch.log(torch.tensor(2.0))),
        raw_rewards=rewards,
        dones=dones,
        v_priv=private,
        v_pub=public,
        terminal_outcomes=None,
        belief_logits=belief,
        belief_targets=torch.ones_like(belief),
        belief_mask=torch.ones_like(belief, dtype=torch.bool),
        config=RNaDConfig(),
        acting_seats=seats,
        loss_mask=valid,
    )
    loss.total.backward()
    for output in (logits, private, public, belief):
        assert output.grad is not None
        assert torch.count_nonzero(output.grad[1]) == 0
        assert torch.isfinite(output.grad).all()


def test_set_pointer_receives_bc_and_rnad_gradients() -> None:
    """验证 Set 指针头在 BC 与开启梯度检查点的 R-NaD 中均有有限参数更新"""
    device = torch.device("cpu")
    pub, priv = _make_synthetic_batch(2, device)
    pub.choice_schema_kind.fill_(ChoiceSchemaKind.SET)
    pub.choice_max_items.fill_(2)
    config = ModelConfig(name="v2-tiny", d_model=32, nhead=4, num_layers=1, d_ff=64)
    table = load_aligned_card_features([f"card-{i}" for i in range(64)])
    bundle = TrainingBundle(config, table, device)
    prefix = torch.zeros((2, 2, MAX_CANDIDATES), dtype=torch.bool)
    prefix[:, 0, :3] = True
    prefix[0, 1, 1:3] = True
    prefix[1, 1, 2] = True
    decisions = SetDecisions(
        rows=torch.arange(2),
        selected=torch.tensor([[0], [1]]),
        next_mask=prefix,
        can_stop=torch.tensor([[False, True], [False, True]]),
    )
    rewards = torch.tensor([1.0, -1.0])
    pointer = bundle.policy_net.pointer_head
    before = pointer.key_proj.weight.detach().clone()
    bc = bundle.stage1_bc_step(pub, priv, torch.tensor([-1, -1]), rewards, set_decisions=decisions)
    assert torch.isfinite(bc.total) and not torch.equal(before, pointer.key_proj.weight)
    before = pointer.key_proj.weight.detach().clone()
    with torch.no_grad():
        out = bundle.policy_net(pub)
        _, behavior, _, _ = bundle.evaluate_set(bundle.policy_net, out, decisions)
    rl = bundle.stage2_rnad_step(
        traj_pub=[pub],
        traj_priv=[priv],
        actions=torch.zeros((1, 2), dtype=torch.long),
        behavior_logp=behavior.unsqueeze(0),
        raw_rewards=rewards.unsqueeze(0),
        dones=torch.ones((1, 2), dtype=torch.bool),
        terminal_outcomes=None,
        reg_net=copy.deepcopy(bundle.policy_net),
        rnad_cfg=RNaDConfig(entropy_coef=0.0, neurd_clip=10.0),
        use_checkpoint=True,
        policy_mask=torch.zeros((1, 2), dtype=torch.bool),
        set_decisions=[decisions],
    )
    assert torch.isfinite(rl.total) and not torch.equal(before, pointer.key_proj.weight)
    assert pointer.key_proj.weight.grad is not None
    assert torch.isfinite(pointer.key_proj.weight.grad).all()


def test_asymmetric_opponent_preserves_credit_without_policy_gradient() -> None:
    """验证对手奖励沿换席传回主战体，但对手策略与参考网络的差异不参与更新"""
    logits = torch.tensor([[[0.0, 0.0]], [[-7.0, 7.0]]], requires_grad=True)
    reg_logits = torch.tensor([[[0.0, 0.0]], [[7.0, -7.0]]])
    actions = torch.zeros((2, 1), dtype=torch.long)
    rows = torch.ones_like(actions, dtype=torch.bool)
    actor = torch.tensor([[True], [False]])
    rewards = torch.tensor([[0.0], [-1.0]])
    dones = torch.tensor([[False], [True]])
    seats = torch.tensor([[0], [1]])
    behavior = torch.tensor([[-torch.log(torch.tensor(2.0))], [-0.3]])
    belief = torch.zeros((2, 1, 1))
    policy_args = dict(
        logits=logits,
        reg_logits=reg_logits,
        actions=actions,
        cand_mask=torch.ones_like(logits, dtype=torch.bool),
        behavior_logp=behavior,
        raw_rewards=rewards,
        dones=dones,
        v_priv=torch.zeros_like(rewards),
        terminal_outcomes=None,
        belief_mask=belief.bool(),
        config=RNaDConfig(eta=0.8, entropy_coef=0.0),
        acting_seats=seats,
        actor_mask=actor,
        loss_mask=rows,
    )
    targets = prepare_rnad_targets(**policy_args)
    assert torch.equal(targets.valid, rows)
    assert torch.equal(targets.policy_active, actor)
    torch.testing.assert_close(targets.priv_value, torch.tensor([[1.0], [-1.0]]))
    torch.testing.assert_close(targets.kl_to_reg, torch.zeros(()))
    loss = compute_rnad_loss(
        **policy_args, v_pub=torch.zeros_like(rewards), belief_logits=belief, belief_targets=belief
    )
    loss.policy.backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad[0], torch.tensor([[-0.5, 0.5]]))
    assert logits.grad[1].count_nonzero() == 0
    assert loss.pub_value.item() == 0.0


def test_stage2_infers_seats_and_preserves_explicit_override() -> None:
    """验证对手获胜时，训练器按公开轨迹换席翻转策略信用"""
    device = torch.device("cpu")
    pub, priv = _make_synthetic_batch(1, device)
    next_pub = replace(pub, acting_seat=torch.ones(1, dtype=torch.int16))
    config = ModelConfig(d_model=16, nhead=2, num_layers=1, d_ff=32)
    table = load_aligned_card_features([f"card-{i}" for i in range(64)])
    initial = TrainingBundle(config, table, device)
    with torch.no_grad():
        initial.policy_net.public_value_head[-1].weight.zero_()
        initial.policy_net.public_value_head[-1].bias.zero_()
        initial.policy_net.option_head[-1].weight.zero_()
        initial.policy_net.option_head[-1].bias.zero_()
        action_logp = initial.policy_net(pub).option_logits.log_softmax(-1)[:, 0]
    ref = copy.deepcopy(initial.policy_net)

    def run(acting_seats: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bundle = copy.deepcopy(initial)
        loss = bundle.stage2_rnad_step(
            traj_pub=[pub, next_pub],
            traj_priv=[priv, priv],
            actions=torch.zeros((2, 1), dtype=torch.long),
            behavior_logp=action_logp.expand(2, -1),
            raw_rewards=torch.tensor([[0.0], [1.0]]),
            dones=torch.tensor([[False], [True]]),
            terminal_outcomes=None,
            reg_net=ref,
            rnad_cfg=RNaDConfig(eta=0.0, entropy_coef=0.0),
            acting_seats=acting_seats,
            actor_mask=torch.tensor([[True], [False]]),
            learner_chunk_steps=1,
        )
        grad = bundle.policy_net.option_head[-1].weight.grad
        assert grad is not None and grad.count_nonzero()
        return loss.policy.detach(), loss.priv_value.detach(), grad

    inferred = run(None)
    explicit = run(torch.tensor([[0], [1]]))
    same_seat = run(torch.zeros((2, 1), dtype=torch.long))
    for actual, expected in zip(inferred, explicit, strict=True):
        torch.testing.assert_close(actual, expected)
    assert inferred[0] < 0 < same_seat[0]


def test_public_vtrace_mix_is_independent_of_regularized_private_value() -> None:
    """验证可选公共自举使用无正则奖励和独立 bootstrap，并屏蔽未完赛终局标签"""
    logits = torch.zeros((1, 1, 2))
    action = torch.zeros((1, 1), dtype=torch.long)
    belief = torch.zeros((1, 1, 1))
    pub_logit = torch.tensor([[1.25]], requires_grad=True)
    loss = compute_rnad_loss(
        logits=logits,
        reg_logits=torch.tensor([[[2.0, -2.0]]]),
        actions=action,
        cand_mask=torch.ones_like(logits, dtype=torch.bool),
        behavior_logp=logits.log_softmax(-1)[..., 0],
        raw_rewards=torch.zeros((1, 1)),
        dones=torch.zeros_like(action, dtype=torch.bool),
        v_priv=torch.tensor([[0.7]]),
        v_pub=pub_logit,
        terminal_outcomes=torch.tensor([[float("nan")]]),
        terminal_outcome_mask=torch.zeros_like(action, dtype=torch.bool),
        belief_logits=belief,
        belief_targets=belief,
        belief_mask=belief.bool(),
        config=RNaDConfig(eta=0.9, pub_vtrace_mix=1.0),
        acting_seats=action,
        bootstrap_seats=torch.ones((1,), dtype=torch.long),
        bootstrap_values=torch.tensor([0.4]),
        public_values=torch.tensor([[0.0]]),
        public_bootstrap_values=torch.tensor([0.8]),
    )
    # 下一状态换席，公开回报 -0.8 换算为 BCE 标签 0.1。
    expected = torch.nn.functional.binary_cross_entropy_with_logits(pub_logit, torch.tensor([[0.1]]))
    torch.testing.assert_close(loss.pub_value, expected)
    loss.pub_value.backward()
    assert pub_logit.grad is not None
    torch.testing.assert_close(pub_logit.grad, pub_logit.detach().sigmoid() - 0.1)


def test_z_loss_and_logit_l2_masked_values_and_gradients() -> None:
    """验证 C4 两种正则的数值、梯度和填充掩码分别正确"""
    logits = torch.tensor([[[1.0, -2.0, -torch.inf]]], requires_grad=True)
    action = torch.zeros((1, 1), dtype=torch.long)
    rewards = torch.zeros((1, 1))
    belief = torch.zeros((1, 1, 1))
    loss = compute_rnad_loss(
        logits=logits,
        reg_logits=logits.detach(),
        actions=action,
        cand_mask=logits.isfinite(),
        behavior_logp=logits.detach().log_softmax(-1)[..., 0],
        raw_rewards=rewards,
        dones=torch.ones_like(action, dtype=torch.bool),
        v_priv=rewards,
        v_pub=rewards,
        terminal_outcomes=None,
        belief_logits=belief,
        belief_targets=belief,
        belief_mask=belief.bool(),
        config=RNaDConfig(z_loss_weight=1.0, logit_l2_weight=1.0),
    )
    assert loss.z_loss is not None and loss.logit_l2 is not None
    real = logits.detach()[0, 0, :2]
    partition = real.logsumexp(0)
    torch.testing.assert_close(loss.z_loss, partition.square())
    torch.testing.assert_close(loss.logit_l2, real.square().mean())
    z_grad = torch.autograd.grad(loss.z_loss, logits, retain_graph=True)[0]
    l2_grad = torch.autograd.grad(loss.logit_l2, logits)[0]
    torch.testing.assert_close(z_grad[0, 0, :2], 2 * partition * real.softmax(0))
    torch.testing.assert_close(l2_grad[0, 0, :2], real)
    assert z_grad[0, 0, 2] == l2_grad[0, 0, 2] == 0.0


@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_stage2_updates_all_four_action_heads_and_completed_supervision(use_checkpoint: bool) -> None:
    """验证四种动作头和完整对局公开标签在分块及检查点路径上均有梯度

    Args:
        use_checkpoint: 是否采用保留梯度检查点的学习路径。
    """
    device = torch.device("cpu")
    pub, priv = _make_synthetic_batch(4, device)
    pub.choice_schema_kind.copy_(
        torch.tensor(
            [ChoiceSchemaKind.OPTION, ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED, ChoiceSchemaKind.ALLOCATE]
        )
    )
    pub.choice_budget = torch.tensor([0, 0, 0, 2])
    pub.choice_alloc_min_each = torch.zeros(4, dtype=torch.long)
    pub.choice_alloc_max_each = torch.full((4,), 2, dtype=torch.long)
    pub.choice_alloc_allow_unused = torch.ones(4, dtype=torch.bool)
    masks = torch.zeros((2, 2, MAX_CANDIDATES), dtype=torch.bool)
    masks[:, 0, :3] = True
    masks[0, 1, 1:3] = True
    masks[1, 1, [0, 2]] = True
    pointer = PointerDecisions(
        rows=torch.tensor([1, 2]),
        selected=torch.tensor([[0], [1]]),
        next_mask=masks,
        can_stop=torch.tensor([[False, True], [False, True]]),
        is_ordered=torch.tensor([False, True]),
    )
    target = torch.zeros((1, MAX_CANDIDATES), dtype=torch.long)
    target[0, :2] = 1
    allocate = AllocateDecisions(
        torch.tensor([3]), target, torch.tensor([2]), torch.tensor([0]), torch.tensor([2]), torch.tensor([True])
    )
    config = ModelConfig(d_model=24, nhead=4, num_layers=1, d_ff=48)
    table = load_aligned_card_features([f"card-{i}" for i in range(64)])
    bundle = TrainingBundle(config, table, device)
    ref = copy.deepcopy(bundle.policy_net)
    with torch.no_grad():
        out = ref(pub)
        active, structured, _, _ = bundle.evaluate_structured(ref, out, pointer, allocate, cand_mask=pub.cand_mask)
        behavior = torch.where(active, structured, out.option_logits.log_softmax(-1)[:, 0])
    loss = bundle.stage2_rnad_step(
        traj_pub=[pub, pub],
        traj_priv=[priv, priv],
        actions=torch.zeros((2, 4), dtype=torch.long),
        behavior_logp=behavior.expand(2, -1),
        raw_rewards=torch.tensor([[0.0] * 4, [1.0, -1.0, 1.0, -1.0]]),
        dones=torch.tensor([[False] * 4, [True] * 4]),
        terminal_outcomes=None,
        reg_net=ref,
        rnad_cfg=RNaDConfig(eta=0.0, entropy_coef=0.0),
        use_checkpoint=use_checkpoint,
        learner_chunk_steps=1,
        pointer_decisions=[pointer, pointer],
        allocate_decisions=[allocate, allocate],
        completed_pub=PublicObsBatch.concat([pub, pub]),
        completed_outcomes=torch.tensor([1.0, 0.0, 0.5, 1.0] * 2),
        completed_outcome_mask=torch.tensor([True, True, True, False] * 2),
        completed_aux_target=torch.tensor([[0.4, 1.0, 0.0]] * 8),
        completed_aux_mask=torch.tensor(([[True, True, True]] * 3 + [[False, False, False]]) * 2),
    )
    assert torch.isfinite(loss.total) and loss.pub_value > 0
    assert loss.aux_tempo is not None and loss.aux_tempo > 0
    ordered_grad = bundle.policy_net.pointer_head.ordered_embed.weight.grad
    assert ordered_grad is not None and ordered_grad.count_nonzero(dim=-1).gt(0).all()
    for param in (
        bundle.policy_net.option_head[-1].weight,
        bundle.policy_net.allocate_head.alloc_state_proj.weight,
        bundle.policy_net.public_value_head[-1].weight,
        bundle.policy_net.aux_tempo_head[-1].weight,
    ):
        assert param.grad is not None and param.grad.count_nonzero() and torch.isfinite(param.grad).all()
