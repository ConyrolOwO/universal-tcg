"""验证 NeuRD、错误截断与 Set 指针头的实际训练更新"""

from __future__ import annotations

import copy

import torch
from test_model_heads import _make_synthetic_batch

from tcg_ai.contracts import MAX_CANDIDATES, ChoiceSchemaKind, ModelConfig
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.training.rnad import RNaDConfig, compute_rnad_loss, compute_vtrace_targets
from tcg_ai.training.runner import SetDecisions, TrainingBundle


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
