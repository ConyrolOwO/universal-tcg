"""验证学习端观测合批、Set 变宽与分块反传等价性"""

from __future__ import annotations

import copy
from dataclasses import fields, replace
from typing import Literal

import numpy as np
import pytest
import torch
from test_model_heads import _make_synthetic_batch

from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import (
    MAX_CANDIDATES,
    ChoiceSchemaKind,
    ModelConfig,
    PrivilegedObsBatch,
    PublicObsBatch,
)
from tcg_ai.common.training.learner.rnad import RNaDConfig
from tcg_ai.common.training.rollout.runner import SetDecisions, TrainingBundle, merge_set_decisions


def test_observation_concat_preserves_all_fields_and_legacy_allocation_defaults() -> None:
    """验证合批顺序、张量形态与混用新旧分配字段时的逐行缺省值"""
    device = torch.device("cpu")
    first, first_priv = _make_synthetic_batch(2, device)
    second, second_priv = _make_synthetic_batch(3, device)
    first.choice_budget.copy_(torch.tensor([-2, 7]))
    second.choice_alloc_min_each = torch.tensor([1, 0, 2])
    second.choice_alloc_allow_unused = torch.tensor([True, False, True])
    first_with_max = replace(first, choice_alloc_max_each=torch.tensor([6, 7]))
    second.choice_budget.copy_(torch.tensor([0, 3, 8]))

    merged = PublicObsBatch.concat([first_with_max, second])
    merged_priv = PrivilegedObsBatch.concat([first_priv, second_priv])
    optional_names = {"choice_alloc_min_each", "choice_alloc_max_each", "choice_alloc_allow_unused"}
    for field in fields(PublicObsBatch):
        if field.name not in optional_names:
            expected = torch.cat([getattr(first, field.name), getattr(second, field.name)], dim=0)
            torch.testing.assert_close(getattr(merged, field.name), expected)
    for field in fields(PrivilegedObsBatch):
        expected = torch.cat([getattr(first_priv, field.name), getattr(second_priv, field.name)], dim=0)
        torch.testing.assert_close(getattr(merged_priv, field.name), expected)
    torch.testing.assert_close(merged.choice_alloc_min_each, torch.tensor([0, 0, 1, 0, 2]))
    torch.testing.assert_close(merged.choice_alloc_max_each, torch.tensor([6, 7, 1, 3, 8]))
    torch.testing.assert_close(merged.choice_alloc_allow_unused, torch.tensor([False, False, True, False, True]))

    with_max = replace(second, choice_alloc_max_each=torch.tensor([2, 4, 9]))
    reverse_defaults = PublicObsBatch.concat([first, with_max])
    torch.testing.assert_close(reverse_defaults.choice_alloc_max_each, torch.tensor([1, 7, 2, 4, 9]))
    no_metadata = PublicObsBatch.concat([first, first])
    assert all(getattr(no_metadata, name) is None for name in optional_names)
    with pytest.raises(ValueError, match="至少"):
        PublicObsBatch.concat([])
    with pytest.raises(ValueError, match="至少"):
        PrivilegedObsBatch.concat([])


@pytest.mark.parametrize(
    "device_name",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_bridge_transfers_keep_signed_indices_full_uint16_values_and_output_dtypes(device_name: str) -> None:
    """验证桥接导入保留有符号指针、完整卡牌编号及输出数据类型"""
    source_pub, source_priv = _make_synthetic_batch(2, torch.device("cpu"))
    source_pub.entity_card_id[0, 0] = 65_535
    source_pub.prompt_source_card_id[0] = 65_535
    source_pub.cand_src_ptr[0, 0] = -1
    source_pub.prompt_source_ptr[0] = -1
    source_pub.choice_alloc_min_each = torch.tensor([0, 1])
    source_pub.choice_alloc_max_each = torch.tensor([2, 3])
    source_pub.choice_alloc_allow_unused = torch.tensor([True, False])
    unsigned16 = {
        "prompt_source_card_id",
        "entity_card_id",
        "history_card_id",
        "history_action_kind",
        "deck_tracker_card_id",
        "cand_card_id",
        "cand_action_kind",
        "choice_min_items",
        "choice_max_items",
        "choice_candidate_count",
        "priv_card_id",
    }
    unsigned8 = {"rel_edge_type", "choice_schema_kind", "acting_seat"}

    def _numpy_bridge_input(original: PublicObsBatch | PrivilegedObsBatch) -> dict[str, np.ndarray]:
        raw = {}
        for field in fields(original):
            value = getattr(original, field.name).numpy()
            if field.name in unsigned16:
                value = value.astype(np.uint16)
            elif field.name in unsigned8:
                value = value.astype(np.uint8)
            elif field.name in {"cand_src_ptr", "cand_dst_ptr", "prompt_source_ptr"}:
                value = value.astype(np.int16)
            elif field.name == "winner_code":
                value = value.astype(np.int8)
            elif field.name in {"choice_budget", "choice_alloc_min_each", "choice_alloc_max_each"}:
                value = value.astype(np.int32)
            raw[field.name] = value
        return raw

    device = torch.device(device_name)
    pub = PublicObsBatch.from_bridge_dict(_numpy_bridge_input(source_pub), device)
    priv = PrivilegedObsBatch.from_bridge_dict(_numpy_bridge_input(source_priv), device)
    for actual, expected in [(pub, source_pub), (priv, source_priv)]:
        for field in fields(actual):
            torch.testing.assert_close(getattr(actual, field.name), getattr(expected, field.name).to(device))


def _decisions(rows_and_picks: list[tuple[int, list[int]]]) -> SetDecisions:
    width = max((len(picks) for _, picks in rows_and_picks), default=0)
    selected = torch.full((len(rows_and_picks), width), -1, dtype=torch.long)
    next_mask = torch.zeros((len(rows_and_picks), width + 1, MAX_CANDIDATES), dtype=torch.bool)
    can_stop = torch.zeros((len(rows_and_picks), width + 1), dtype=torch.bool)
    for index, (_, picks) in enumerate(rows_and_picks):
        if picks:
            selected[index, : len(picks)] = torch.tensor(picks)
        next_mask[index, 0, :6] = True
        for prefix, pick in enumerate(picks, start=1):
            next_mask[index, prefix, pick + 1 : 6] = True
        can_stop[index, len(picks)] = True
    return SetDecisions(
        rows=torch.tensor([row for row, _ in rows_and_picks], dtype=torch.long),
        selected=selected,
        next_mask=next_mask,
        can_stop=can_stop,
    )


def test_merge_set_decisions_preserves_variable_width_and_actual_stop_prefix() -> None:
    """验证空时间步、零选集合和不同序列宽度合批时的索引与掩码"""
    first = _decisions([(0, [0]), (2, [2])])
    absent = _decisions([])
    long = _decisions([(1, [0, 2, 4])])
    stop_only = _decisions([(0, [])])
    combined = merge_set_decisions([first, None, absent, long, stop_only], batch_size=4)
    assert combined is not None
    torch.testing.assert_close(combined.rows, torch.tensor([0, 2, 13, 16]))
    torch.testing.assert_close(combined.selected, torch.tensor([[0, -1, -1], [2, -1, -1], [0, 2, 4], [-1, -1, -1]]))
    expected_mask = torch.zeros_like(combined.next_mask)
    expected_mask[:2, :2] = first.next_mask
    expected_mask[2:3] = long.next_mask
    expected_mask[3:, :1] = stop_only.next_mask
    torch.testing.assert_close(combined.next_mask, expected_mask)
    torch.testing.assert_close(
        combined.can_stop,
        torch.tensor(
            [
                [False, True, False, False],
                [False, True, False, False],
                [False, False, False, True],
                [True, False, False, False],
            ]
        ),
    )
    assert merge_set_decisions([None, absent], batch_size=4) is None


@pytest.mark.parametrize("policy_mode", ["vtrace_pg", "neurd"])
def test_chunked_learner_matches_checkpoint_losses_and_each_parameter_gradient(
    policy_mode: Literal["vtrace_pg", "neurd"],
) -> None:
    """验证变宽 Set、换席、错误掩码和非空自举中的两种策略损失及全参数梯度"""
    device = torch.device("cpu")
    steps, batch_size = 6, 4
    all_pub, all_priv = _make_synthetic_batch((steps + 1) * batch_size, device)
    all_pub.acting_seat.copy_((torch.arange(steps + 1)[:, None] + torch.arange(batch_size)).remainder(2).flatten())
    all_pub.deck_tracker_mask[::3, -3:] = False
    actions = torch.arange(steps * batch_size).remainder(6).reshape(steps, batch_size)
    behavior = torch.linspace(-0.8, -3.0, steps * batch_size).reshape(steps, batch_size)
    rewards = torch.zeros_like(behavior)
    dones = torch.zeros_like(actions, dtype=torch.bool)
    valid = torch.ones_like(dones)
    dones[1, 0] = dones[4, 1] = dones[3, 3] = True
    rewards[1, 0], rewards[4, 1], rewards[3, 3] = 1.0, -1.0, 0.0
    valid[3, 3] = False
    option_rows = torch.ones_like(dones)
    decisions = [
        _decisions([(1, [1])]),
        None,
        _decisions([(0, []), (2, [0, 2])]),
        _decisions([(3, [2, 3, 5])]),
        None,
        _decisions([(0, [1, 3, 5])]),
    ]
    for step, batch in enumerate(decisions):
        if batch is not None:
            all_pub.choice_schema_kind[step * batch_size + batch.rows] = ChoiceSchemaKind.SET
            option_rows[step, batch.rows] = False

    pubs, privs = [], []
    for step in range(steps + 1):
        indices = slice(step * batch_size, (step + 1) * batch_size)
        pubs.append(
            PublicObsBatch(
                **{
                    field.name: getattr(all_pub, field.name)[indices]
                    for field in fields(all_pub)
                    if getattr(all_pub, field.name) is not None
                }
            )
        )
        privs.append(
            PrivilegedObsBatch(**{field.name: getattr(all_priv, field.name)[indices] for field in fields(all_priv)})
        )

    config = ModelConfig(
        d_model=24, nhead=4, num_layers=1, d_ff=48, cand_layers=1, priv_layers=1, card_proj_dim=16, card_delta_dim=8
    )
    table = load_aligned_card_features([f"card-{index}" for index in range(64)])
    checkpoint_bundle = TrainingBundle(config, table, device)
    chunked_bundle = copy.deepcopy(checkpoint_bundle)
    reg_net = TrainingBundle(config, table, device).policy_net
    kwargs = dict(
        traj_pub=pubs[:-1],
        traj_priv=privs[:-1],
        actions=actions,
        behavior_logp=behavior,
        raw_rewards=rewards,
        dones=dones,
        terminal_outcomes=None,
        reg_net=reg_net,
        rnad_cfg=RNaDConfig(policy_mode=policy_mode, eta=0.13, entropy_coef=0.01),
        use_amp=False,
        acting_seats=all_pub.acting_seat[:-batch_size].reshape(steps, batch_size),
        bootstrap_pub=pubs[-1],
        bootstrap_priv=privs[-1],
        policy_mask=option_rows,
        loss_mask=valid,
        set_decisions=decisions,
    )
    checkpoint_loss = checkpoint_bundle.stage2_rnad_step(**kwargs, use_checkpoint=True)
    chunked_loss = chunked_bundle.stage2_rnad_step(**kwargs, use_checkpoint=False, learner_chunk_steps=2)
    for field in fields(checkpoint_loss):
        torch.testing.assert_close(
            getattr(checkpoint_loss, field.name), getattr(chunked_loss, field.name), msg=field.name
        )

    for network_name in ("policy_net", "priv_critic"):
        checkpoint_params = dict(getattr(checkpoint_bundle, network_name).named_parameters())
        chunked_params = dict(getattr(chunked_bundle, network_name).named_parameters())
        assert checkpoint_params.keys() == chunked_params.keys()
        for name, param in checkpoint_params.items():
            reference = chunked_params[name]
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"{network_name}.{name}"
            torch.testing.assert_close(param.grad, reference.grad, msg=f"{network_name}.{name}")

    pointer_grad = chunked_bundle.policy_net.pointer_head.key_proj.weight.grad
    assert pointer_grad is not None and torch.count_nonzero(pointer_grad) > 0
