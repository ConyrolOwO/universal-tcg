"""验证 Stage 3 全四形态公开蒸馏、辅助搜索价值头保护、FP32 分片与双进程梯度等价"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import MISSING, asdict, fields, replace
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors import safe_open
from test_bridge_e2e import DECKS_DIR, EMB_PATH, PACK_PATH
from test_model_heads import _make_synthetic_batch
from torch import nn

from tcg_ai.common.assets import CONFIG_DIR, REPO_ROOT
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import (
    CARD_ID_OFFSET,
    CARD_STRUCT_DIM,
    FEAT_ABI_VERSION,
    MAX_CANDIDATES,
    ArtifactAbiMetadata,
    ChoiceSchemaKind,
    ModelConfig,
    PublicObsBatch,
    TerminalStatus,
    compute_card_ids_sha256,
    compute_file_sha256,
    load_inference_safetensors,
    save_inference_safetensors,
)
from tcg_ai.common.inference.service import PublicInferenceService
from tcg_ai.common.models.graph_policy.network import PublicForwardOutput, TcgPolicyValueNet
from tcg_ai.common.training.distillation.exit_distill import (
    ExitDistillConfig,
    ExitDistiller,
    compute_exit_loss,
    signed_to_prob,
)
from tcg_ai.common.training.rollout.runner import AllocateDecisions, PointerDecisions

if TYPE_CHECKING:
    from tcg_ai.common.search.mcts import BridgeAction

CPU = torch.device("cpu")
MODEL_CONFIG = CONFIG_DIR / "model_v3_tiny.yaml"


def _small_net(*, use_aux_search_value_head: bool = False) -> TcgPolicyValueNet:
    config = ModelConfig(
        d_model=16,
        nhead=2,
        num_layers=1,
        d_ff=32,
        cand_layers=1,
        priv_layers=1,
        card_proj_dim=8,
        card_delta_dim=4,
        use_aux_search_value_head=use_aux_search_value_head,
    )
    return TcgPolicyValueNet(config, load_aligned_card_features([f"fixture-card-{i}" for i in range(64)]))


def _search_targets(pub: PublicObsBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    policy = pub.cand_mask.float() / pub.cand_mask.sum(dim=1, keepdim=True).clamp_min(1)
    valid = pub.choice_schema_kind == ChoiceSchemaKind.OPTION
    outcome = torch.ones(pub.batch_size)
    search_value = torch.full_like(outcome, -0.5)
    return policy, valid, outcome, search_value


def _one_pointer_decision(pub: PublicObsBatch, row: int = 0, *, is_ordered: bool = False) -> PointerDecisions:
    pub.choice_schema_kind[row] = ChoiceSchemaKind.ORDERED if is_ordered else ChoiceSchemaKind.SET
    pub.choice_max_items[row] = 3
    masks = torch.zeros(1, 2, MAX_CANDIDATES, dtype=torch.bool)
    masks[0, 0, [0, 1, 2, 3, 5]] = True
    masks[0, 1, [0, 3, 5] if is_ordered else [3, 5]] = True
    return PointerDecisions(
        rows=torch.tensor([row]),
        selected=torch.tensor([[1]]),
        next_mask=masks,
        can_stop=torch.tensor([[False, True]]),
        is_ordered=torch.tensor([is_ordered]),
    )


def test_option_soft_cross_entropy_and_illegal_slot_gradients() -> None:
    """精确核对软交叉熵、熵正则和无效行及候选的零梯度"""
    pub, _ = _make_synthetic_batch(4, CPU)
    pub.choice_schema_kind[1] = ChoiceSchemaKind.SET
    pub.cand_mask[0] = False
    pub.cand_mask[2] = False
    legal = [1, 4, 5]
    pub.cand_mask[0, legal] = True
    policy, valid, outcome, search_value = _search_targets(pub)
    valid[:] = torch.tensor([True, True, True, False])
    target = torch.tensor([0.1, 0.7, 0.2])
    policy[0, legal] = target
    logits = torch.full_like(policy, 27.0)
    logits[0, legal] = torch.tensor([0.0, math.log(2), math.log(3)])
    logits.requires_grad_()
    net = _small_net()
    anchor = deepcopy(net).eval().requires_grad_(False)
    config = ExitDistillConfig(
        value_coef=0.0,
        aux_search_value_coef=0.0,
        belief_anchor_coef=0.0,
    )

    def supply_logits(
        _module: nn.Module, _inputs: tuple[PublicObsBatch], out: PublicForwardOutput
    ) -> PublicForwardOutput:
        return replace(out, option_logits=logits)

    with net.register_forward_hook(supply_logits):
        loss = compute_exit_loss(net, anchor, pub, policy, valid, outcome, search_value, config=config)

    prediction = torch.tensor([1 / 6, 2 / 6, 3 / 6])
    cross_entropy = -(target * prediction.log()).sum()
    entropy = -(prediction * prediction.log()).sum()
    assert loss.option_count == 1
    torch.testing.assert_close(loss.policy, cross_entropy)
    torch.testing.assert_close(loss.option_ce, cross_entropy)
    torch.testing.assert_close(loss.entropy, entropy)
    torch.testing.assert_close(loss.policy_kl, cross_entropy + (target * target.log()).sum())
    torch.testing.assert_close(loss.total, cross_entropy - config.entropy_coef * entropy)
    loss.total.backward()
    expected = torch.zeros_like(logits)
    expected[0, legal] = prediction - target + config.entropy_coef * prediction * (prediction.log() + entropy)
    torch.testing.assert_close(logits.grad, expected, atol=1e-7, rtol=1e-6)


def test_primary_value_head_protected_by_aux_head_and_mix_primary_bce() -> None:
    """验证默认 aux_head 模式保护主终局头纯真实校准，且 mix_primary 支持对照混合 BCE"""
    pub, _ = _make_synthetic_batch(3, CPU)
    policy, valid, _, _ = _search_targets(pub)
    outcome = torch.tensor([-1.0, 0.0, 1.0])
    outcome_valid = torch.tensor([True, True, False])
    search_value = torch.tensor([0.5, -0.5, -1.0])
    pub_logit = torch.tensor([0.4, -0.8, 1.7], requires_grad=True)
    aux_logit = torch.tensor([-0.3, 0.6, 0.9], requires_grad=True)
    net = _small_net(use_aux_search_value_head=True)
    anchor = deepcopy(net).eval().requires_grad_(False)
    config = ExitDistillConfig(
        policy_coef=0.0,
        entropy_coef=0.0,
        belief_anchor_coef=0.0,
        value_coef=1.0,
        search_value_mode="aux_head",
        aux_search_value_coef=0.25,
    )

    def supply_logits(
        _module: nn.Module, _inputs: tuple[PublicObsBatch], out: PublicForwardOutput
    ) -> PublicForwardOutput:
        return replace(
            out,
            public_value_logit=pub_logit,
            public_value=2.0 * torch.sigmoid(pub_logit) - 1.0,
            aux_search_value_logit=aux_logit,
            aux_search_value=2.0 * torch.sigmoid(aux_logit) - 1.0,
        )

    with net.register_forward_hook(supply_logits):
        loss = compute_exit_loss(
            net,
            anchor,
            pub,
            policy,
            valid,
            outcome,
            search_value,
            outcome_valid=outcome_valid,
            config=config,
        )

    expected_pub = F.binary_cross_entropy_with_logits(pub_logit[:2], torch.tensor([0.0, 0.5]))
    expected_aux = F.binary_cross_entropy_with_logits(aux_logit, torch.tensor([0.75, 0.25, 0.0]))
    assert loss.value_count == 2
    torch.testing.assert_close(loss.value, expected_pub)
    torch.testing.assert_close(loss.aux_search_value, expected_aux)
    torch.testing.assert_close(loss.total, expected_pub + 0.25 * expected_aux)
    loss.total.backward()
    assert pub_logit.grad is not None and aux_logit.grad is not None
    # 第 2 行 outcome_valid=False，主终局头梯度必须严格为 0，且不受 search_value 污染。
    assert pub_logit.grad[2].item() == 0.0
    torch.testing.assert_close(
        pub_logit.grad[:2], (torch.sigmoid(pub_logit.detach()[:2]) - torch.tensor([0.0, 0.5])) / 2
    )
    torch.testing.assert_close(
        aux_logit.grad, 0.25 * (torch.sigmoid(aux_logit.detach()) - torch.tensor([0.75, 0.25, 0.0])) / 3
    )

    # 进一步核对 mix_primary 对照模式
    pub_mix = torch.tensor([0.2, -0.5, 1.1], requires_grad=True)
    mix_cfg = ExitDistillConfig(
        policy_coef=0.0,
        entropy_coef=0.0,
        belief_anchor_coef=0.0,
        search_value_mode="mix_primary",
        search_value_weight=0.25,
    )

    def supply_mix(_m: nn.Module, _i: tuple[PublicObsBatch], out: PublicForwardOutput) -> PublicForwardOutput:
        return replace(out, public_value_logit=pub_mix, public_value=2.0 * torch.sigmoid(pub_mix) - 1.0)

    with net.register_forward_hook(supply_mix):
        mix_loss = compute_exit_loss(net, anchor, pub, policy, valid, outcome, search_value, config=mix_cfg)
    mix_target = torch.lerp(signed_to_prob(outcome), signed_to_prob(search_value), 0.25)
    torch.testing.assert_close(mix_loss.value, F.binary_cross_entropy_with_logits(pub_mix, mix_target))


def test_all_four_schemas_share_unified_policy_denominator_and_flow_gradients() -> None:
    """验证 Option / Set / Ordered / Allocate 共享全局策略分母且全部动作头获得有限梯度"""
    pub, _ = _make_synthetic_batch(4, CPU)
    pub.choice_schema_kind[:] = torch.tensor(
        [ChoiceSchemaKind.OPTION, ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED, ChoiceSchemaKind.ALLOCATE]
    )
    pub.choice_budget = torch.tensor([0, 0, 0, 2])
    pub.choice_alloc_min_each = torch.zeros(4, dtype=torch.long)
    pub.choice_alloc_max_each = torch.full((4,), 2, dtype=torch.long)
    pub.choice_alloc_allow_unused = torch.ones(4, dtype=torch.bool)

    masks = torch.zeros((2, 2, MAX_CANDIDATES), dtype=torch.bool)
    masks[:, 0, :3] = True
    masks[0, 1, 1:3] = True
    masks[1, 1, [0, 2]] = True
    pointers = PointerDecisions(
        rows=torch.tensor([1, 2]),
        selected=torch.tensor([[0], [1]]),
        next_mask=masks,
        can_stop=torch.tensor([[False, True], [False, True]]),
        is_ordered=torch.tensor([False, True]),
    )
    alloc_target = torch.zeros((1, MAX_CANDIDATES), dtype=torch.long)
    alloc_target[0, :2] = 1
    allocates = AllocateDecisions(
        rows=torch.tensor([3]),
        target_allocations=alloc_target,
        budget=torch.tensor([2]),
        min_each=torch.tensor([0]),
        max_each=torch.tensor([2]),
        allow_unused=torch.tensor([True]),
    )

    policy, _, outcome, search_value = _search_targets(pub)
    valid = torch.tensor([True, False, False, False])
    net = _small_net(use_aux_search_value_head=True)
    anchor = deepcopy(net).eval().requires_grad_(False)
    cfg = ExitDistillConfig(
        policy_coef=1.0,
        set_coef=2.0,
        ordered_coef=3.0,
        allocate_coef=4.0,
        value_coef=0.0,
        aux_search_value_coef=0.0,
        belief_anchor_coef=0.0,
        entropy_coef=0.0,
    )
    loss = compute_exit_loss(
        net,
        anchor,
        pub,
        policy,
        valid,
        outcome,
        search_value,
        config=cfg,
        pointer_decisions=pointers,
        allocate_decisions=allocates,
    )
    assert (loss.option_count, loss.set_count, loss.ordered_count, loss.allocate_count) == (1, 1, 1, 1)
    expected_policy = (1.0 * loss.option_ce + 2.0 * loss.set_nll + 3.0 * loss.ordered_nll + 4.0 * loss.allocate_nll) / 4
    torch.testing.assert_close(loss.policy, expected_policy)
    loss.total.backward()
    for param in (
        net.option_head[-1].weight,
        net.pointer_head.key_proj.weight,
        net.pointer_head.ordered_embed.weight,
        net.allocate_head.alloc_state_proj.weight,
    ):
        assert param.grad is not None and param.grad.count_nonzero() and torch.isfinite(param.grad).all()


def test_belief_anchor_mask_and_freeze_guard() -> None:
    """确认有效未知槽的锚定项抑制漂移，并确认冻结模式保留参数与监控"""
    pub, _ = _make_synthetic_batch(2, CPU)
    targets = _search_targets(pub)
    net = _small_net()
    anchor = deepcopy(net)
    before = net.belief_head[-1].bias.detach().clone()
    with torch.no_grad():
        net.belief_head[-1].bias.add_(1.0)

    values: list[torch.Tensor] = []

    def capture_logits(
        _module: nn.Module, _inputs: tuple[PublicObsBatch], out: PublicForwardOutput
    ) -> PublicForwardOutput:
        out.belief_logits.retain_grad()
        values.append(out.belief_logits)
        return out

    cfg = ExitDistillConfig(policy_coef=0.0, value_coef=0.0, aux_search_value_coef=0.0)
    distiller = ExitDistiller(net, anchor, cfg, lr=0.01, weight_decay=0.0)
    with net.register_forward_hook(capture_logits):
        initial = distiller.step(pub, *targets, use_amp=False)
    after = compute_exit_loss(net, anchor, pub, *targets, config=cfg)
    valid_slots = pub.deck_tracker_mask[:, -values[0].shape[-1] :]
    assert 0.0 <= after.belief_kl.item() < initial.belief_kl.item()
    assert not anchor.training and all(not param.requires_grad for param in anchor.parameters())
    torch.testing.assert_close(anchor.belief_head[-1].bias, before, atol=0, rtol=0)
    assert values[0].grad is not None
    assert torch.count_nonzero(values[0].grad[valid_slots])
    assert not torch.count_nonzero(values[0].grad[~valid_slots])

    frozen = _small_net()
    frozen_anchor = deepcopy(frozen)
    with torch.no_grad():
        frozen.belief_head[-1].bias.add_(1.0)
    frozen_before = [param.detach().clone() for param in frozen.belief_head.parameters()]
    freeze_cfg = ExitDistillConfig(belief_mode="freeze", aux_search_value_coef=0.0)
    trainer = ExitDistiller(frozen, frozen_anchor, freeze_cfg, lr=0.01, weight_decay=0.1)
    monitored = trainer.step(pub, *targets, use_amp=False)
    assert monitored.belief_kl.item() > 0.0
    for param, initial_param in zip(frozen.belief_head.parameters(), frozen_before, strict=True):
        assert not param.requires_grad and param.grad is None
        assert param not in trainer.optimizer.state
        assert torch.equal(param, initial_param)


def _build_sparse_exit_slice(start: int, stop: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(2026)
    pub, _ = _make_synthetic_batch(4, CPU)
    pub.choice_schema_kind[:] = torch.tensor(
        [ChoiceSchemaKind.OPTION, ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED, ChoiceSchemaKind.ALLOCATE]
    )
    pub.choice_budget = torch.tensor([0, 0, 0, 2])
    pub.choice_alloc_min_each = torch.zeros(4, dtype=torch.long)
    pub.choice_alloc_max_each = torch.full((4,), 2, dtype=torch.long)
    pub.choice_alloc_allow_unused = torch.ones(4, dtype=torch.bool)
    policy, _, _, _ = _search_targets(pub)
    valid = torch.tensor([True, False, False, False])
    outcome = torch.tensor([1.0, -1.0, 0.0, 1.0])
    outcome_valid = torch.tensor([True, False, True, True])
    search_value = torch.tensor([0.6, -0.4, 0.1, -0.8])

    net = _small_net(use_aux_search_value_head=True)
    anchor = deepcopy(net)
    with torch.no_grad():
        anchor.belief_head[-1].bias.add_(0.3)
    cfg = ExitDistillConfig(
        policy_coef=1.0,
        set_coef=1.2,
        ordered_coef=0.8,
        allocate_coef=1.5,
        value_coef=1.0,
        search_value_mode="aux_head",
        aux_search_value_coef=0.25,
        belief_anchor_coef=0.5,
        entropy_coef=0.01,
    )
    distiller = ExitDistiller(net, anchor, cfg, lr=1e-3, weight_decay=0.1)
    distiller.broadcast_parameters()
    unused = net.aux_tempo_head[0].weight
    initial_unused = unused.detach().clone()

    rows = slice(start, stop)
    sub_pub = PublicObsBatch(
        **{
            f.name: getattr(pub, f.name)[rows] if getattr(pub, f.name) is not None else None
            for f in fields(PublicObsBatch)
        }
    )

    ptr_rows, ptr_sel, ptr_masks, ptr_stops, ptr_ord = [], [], [], [], []
    if start <= 1 < stop:
        ptr_rows.append(1 - start)
        ptr_sel.append([0])
        m = torch.zeros((2, MAX_CANDIDATES), dtype=torch.bool)
        m[0, :3] = True
        m[1, 1:3] = True
        ptr_masks.append(m)
        ptr_stops.append([False, True])
        ptr_ord.append(False)
    if start <= 2 < stop:
        ptr_rows.append(2 - start)
        ptr_sel.append([1])
        m = torch.zeros((2, MAX_CANDIDATES), dtype=torch.bool)
        m[0, :3] = True
        m[1, [0, 2]] = True
        ptr_masks.append(m)
        ptr_stops.append([False, True])
        ptr_ord.append(True)
    pointers = (
        PointerDecisions(
            rows=torch.tensor(ptr_rows, dtype=torch.long),
            selected=torch.tensor(ptr_sel, dtype=torch.long),
            next_mask=torch.stack(ptr_masks),
            can_stop=torch.tensor(ptr_stops, dtype=torch.bool),
            is_ordered=torch.tensor(ptr_ord, dtype=torch.bool),
        )
        if ptr_rows
        else None
    )

    allocates = None
    if start <= 3 < stop:
        target = torch.zeros((1, MAX_CANDIDATES), dtype=torch.long)
        target[0, :2] = 1
        allocates = AllocateDecisions(
            rows=torch.tensor([3 - start], dtype=torch.long),
            target_allocations=target,
            budget=torch.tensor([2]),
            min_each=torch.tensor([0]),
            max_each=torch.tensor([2]),
            allow_unused=torch.tensor([True]),
        )

    distiller.step(
        sub_pub,
        policy[rows],
        valid[rows],
        outcome[rows],
        search_value[rows],
        outcome_valid=outcome_valid[rows],
        pointer_decisions=pointers,
        allocate_decisions=allocates,
        use_amp=False,
    )
    assert unused.grad is None and torch.equal(unused, initial_unused)
    assert unused not in distiller.optimizer.state
    distiller.assert_rank_consistency()
    return {name: param.grad.detach().clone() for name, param in net.named_parameters() if param.grad is not None}


def _gloo_sparse_worker(rank: int, directory: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        store=dist.FileStore(str(directory / "exit_sparse_store"), 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        grads = _build_sparse_exit_slice(rank * 2, (rank + 1) * 2)
        torch.save(grads, directory / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="缺少 Gloo 后端")
def test_exit_gloo_sparse_four_schemas_match_single_global_batch(tmp_path: Path) -> None:
    """两个 rank 各自出现不同动作形态时，同步后全参梯度与单进程全局批次逐位对齐"""
    mp.spawn(_gloo_sparse_worker, args=(tmp_path,), nprocs=2, join=True)
    ref = _build_sparse_exit_slice(0, 4)
    rank0 = torch.load(tmp_path / "rank-0.pt", weights_only=True)
    rank1 = torch.load(tmp_path / "rank-1.pt", weights_only=True)
    assert rank0.keys() == rank1.keys() == ref.keys()
    for name, expected in ref.items():
        assert torch.equal(rank0[name], rank1[name]), name
        torch.testing.assert_close(rank0[name], expected, atol=2e-6, rtol=3e-4)
    for prefix in (
        "option_head",
        "pointer_head",
        "allocate_head",
        "public_value_head",
        "aux_search_value_head",
        "belief_head",
    ):
        assert any(grad.count_nonzero() for name, grad in ref.items() if name.startswith(f"{prefix}."))


def _public_arrays(pub: PublicObsBatch) -> dict[str, np.ndarray]:
    arrays = {field.name: tensor.numpy() for field in fields(pub) if (tensor := getattr(pub, field.name)) is not None}
    arrays["choice_alloc_min_each"] = np.zeros(pub.batch_size, dtype=np.int32)
    arrays["choice_alloc_max_each"] = np.full(pub.batch_size, 2, dtype=np.int32)
    arrays["choice_alloc_allow_unused"] = np.ones(pub.batch_size, dtype=bool)
    return arrays


def test_collection_fp32_policy_four_schemas_terminal_status_and_mulligan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证采集器 FP32 软分布（防 FP16 下溢）、全四形态、开局调度绕行与截断局掩码"""
    pytest.importorskip("_tcg_ai_bridge")
    import tcg_ai.common.cli.flat.collect_stage3_exit as collector

    pub, _ = _make_synthetic_batch(1, CPU)
    pub.global_feat[:, 0] = 4 / 40
    submitted: list[BridgeAction] = []
    calls: list[tuple[str, str, dict[str, object]]] = []
    direct_calls: list[list[int]] = []

    pack_path = tmp_path / "fixture.tcgpak"
    pack_path.write_bytes(b"fixture stage3 pack")
    card_ids = [f"fixture-card-{i}" for i in range(64)]

    # 6 步主战体（开局调度 -> Option -> Set -> Ordered -> Allocate -> 0模拟Allocate）+ 1 步收尾
    phases = [
        ("mulligan", ChoiceSchemaKind.SET),
        ("option", ChoiceSchemaKind.OPTION),
        ("set", ChoiceSchemaKind.SET),
        ("ordered", ChoiceSchemaKind.ORDERED),
        ("allocate", ChoiceSchemaKind.ALLOCATE),
        ("allocate_zero", ChoiceSchemaKind.ALLOCATE),
    ]

    class Pool:
        def __init__(self, *_args: object, **kwargs: object) -> None:
            assert kwargs.get("expose_mulligan") is True
            assert kwargs.get("fold_forced_single") is True
            assert kwargs.get("enable_privileged") is False

        def load_personas_yaml(self, _yaml: str) -> list[str]:
            return ["fixture"]

        def deck_ids(self) -> list[str]:
            return ["fixture"]

        def card_ids(self) -> list[str]:
            return card_ids

        def card_struct_features(self) -> np.ndarray:
            return np.zeros((len(card_ids) + CARD_ID_OFFSET, CARD_STRUCT_DIM), dtype=np.float32)

        def reset_slots(self, _updates: list[tuple[int, ...]]) -> None:
            pass

        def observe_public(self) -> dict[str, np.ndarray]:
            step_idx = len(submitted) % len(phases)
            tag, kind = phases[step_idx]
            pub.acting_seat[0] = 0
            pub.choice_schema_kind[0] = kind
            pub.choice_candidate_count[0] = 2
            pub.choice_min_items[0] = 0 if tag == "mulligan" else 1
            pub.choice_max_items[0] = 2
            pub.choice_budget[0] = 2
            pub.cand_mask[0] = torch.arange(MAX_CANDIDATES) < 2
            pub.cand_action_kind[0, 0] = 1 if tag == "mulligan" else 10
            return _public_arrays(pub)

        def set_prefix_legality(self, slot: int, prefix: list[int]) -> tuple[list[bool], bool]:
            assert slot == 0
            valid = [idx not in prefix for idx in range(2)] + [False] * (MAX_CANDIDATES - 2)
            return valid, len(prefix) >= 1

        def describe_public_slot(self, _slot: int) -> str:
            return '{"turn":5}'

        def step(self, actions: list[BridgeAction]) -> dict[str, object]:
            (action,) = actions
            submitted.append(action)
            game_no, phase_no = divmod(len(submitted), len(phases))
            done = phase_no == 0
            # 第一局正常胜负，第二局触发 1024 步截断。
            is_first_done = len(submitted) == len(phases)
            return {
                "done": np.array([done]),
                "errors": [None],
                "reward_seat_0": np.array([1.0 if is_first_done else 0.0], dtype=np.float32),
                "reward_seat_1": np.array([-1.0 if is_first_done else 0.0], dtype=np.float32),
                "total_decisions": np.array([20 if is_first_done else 1024], dtype=np.uint32),
            }

    class FakeService:
        def __init__(self, name: str) -> None:
            self.name = name
            self.device = CPU

        def select_batch_actions(
            self, obs: PublicObsBatch, *, slot_ids: list[int], **_kwargs: object
        ) -> tuple[list[BridgeAction], torch.Tensor, torch.Tensor]:
            direct_calls.append(list(slot_ids))
            return [("set", [])] * obs.batch_size, torch.zeros(obs.batch_size), torch.zeros(obs.batch_size)

    class Engine:
        def __init__(self, service: FakeService, *, beam_width: int = 6, leaf_beam_width: int = 1) -> None:
            self.weights = service.name
            self.beam_width = beam_width
            self.leaf_beam_width = leaf_beam_width

        def select_batch_actions_mcts(
            self, _pool: Pool, slots: list[int], budget: str, *, seed: int, **kwargs: object
        ) -> tuple[list[BridgeAction], list[dict[str, object]]]:
            assert slots == [0] and seed >= 0
            calls.append((self.weights, budget, kwargs))
            tag, _ = phases[len(submitted) % len(phases)]
            assert tag != "mulligan", "开局调度帧不应送入 MCTS"
            tiny_prob = 4.65e-9
            if tag == "option":
                best: BridgeAction = ("option", 1)
                policy = [(("option", 0), tiny_prob), (("option", 1), 1.0 - tiny_prob)]
                sims = 4
            elif tag == "set":
                best = ("set", [1])
                policy = [(best, 1.0)]
                sims = 4
            elif tag == "ordered":
                best = ("ordered", [1, 0])
                policy = [(best, 1.0)]
                sims = 4
            elif tag == "allocate":
                best = ("allocate", [(0, 1), (1, 1)])
                policy = [(best, 1.0)]
                sims = 4
            else:
                best = ("allocate", [(0, 2)])
                policy = [(best, 1.0)]
                sims = 0
            return [best], [
                {
                    "best_action": best,
                    "improved_policy": policy,
                    "search_winrate": 0.75,
                    "simulations_completed": sims,
                }
            ]

    monkeypatch.setattr(collector, "bridge", type("Bridge", (), {"RiftboundEnvPool": Pool}))
    monkeypatch.setattr(collector, "MctsSearchEngine", Engine)
    monkeypatch.setattr(
        collector,
        "load_public_net_from_weights",
        lambda _cfg, _cards, path, _device, **_kw: path.name,
    )
    monkeypatch.setattr(collector, "PublicInferenceService", lambda net, **_kwargs: FakeService(str(net)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tcg_ai.common.cli.flat.collect_stage3_exit",
            "--weights",
            "main.pt",
            "--pack-path",
            str(pack_path),
            "--emb-path",
            str(tmp_path / "nonexistent_emb.safetensors"),
            "--expose-mulligan",
            "--num-games",
            "2",
            "--num-envs",
            "1",
            "--out-dir",
            str(tmp_path / "out"),
            "--device",
            "cpu",
            "--search-fpu-mode",
            "katago",
            "--search-leaf-beam-width",
            "2",
        ],
    )
    # 离线零向量允许在测试中跳过严格卡文匹配。
    monkeypatch.setattr(
        collector,
        "load_card_table",
        lambda ids, _emb, struct_features=None: load_aligned_card_features(
            ids, struct_features=struct_features, strict_alignment=False
        ),
    )
    collector.main()

    out_dir = tmp_path / "out"
    summary = json.loads((out_dir / "collect_summary.json").read_text(encoding="utf-8"))
    assert summary["feat_abi_version"] == "feat3"
    assert summary["completed_games"] == 2
    assert summary["decisive_games"] == 1 and summary["cap_games"] == 1 and summary["draw_games"] == 0
    assert summary["option_samples"] == 2
    assert summary["set_samples"] == 2
    assert summary["ordered_samples"] == 2
    assert summary["allocate_samples"] == 2
    assert summary["value_only_samples"] == 2
    assert len(direct_calls) == 2

    with np.load(out_dir / "shard_0000.npz", allow_pickle=False) as shard:
        assert shard["feat_abi_version"].item() == "feat3"
        assert shard["search_policy"].dtype == np.float32
        # 验证 4.65e-9 在 FP32 下未下溢为 0！
        assert shard["search_policy"][0, 0] == pytest.approx(4.65e-9, rel=1e-5)
        assert shard["pointer_is_ordered"].tolist() == [False, False, True, False, False] * 2
        assert shard["search_allocate_valid"].tolist() == [False, False, False, True, False] * 2
        assert shard["teacher_alloc_target"][3, :2].tolist() == [1, 1]
        assert shard["outcome_valid"].tolist() == [True] * 5 + [False] * 5
        assert (
            shard["terminal_status"].tolist()
            == [int(TerminalStatus.DECISIVE)] * 5 + [int(TerminalStatus.DECISION_CAP)] * 5
        )


def _make_test_abi(net: TcgPolicyValueNet, pack_path: Path) -> ArtifactAbiMetadata:
    import tcg_ai.common.cli.sampling as common

    card_ids = [f"fixture-card-{i}" for i in range(64)]
    table = load_aligned_card_features(card_ids)
    return common.make_artifact_metadata(net.config, table, pack_path, card_ids=card_ids)


def _write_validation_shard(path: Path, abi: ArtifactAbiMetadata, *, with_best_option: bool) -> None:
    import tcg_ai.common.cli.sampling as common

    pub, _ = _make_synthetic_batch(3, CPU)
    policy = np.zeros((pub.batch_size, MAX_CANDIDATES), dtype=np.float32)
    policy[:2, 0] = 1.0
    arrays = {
        "feat_abi_version": abi.feat_abi_version,
        "pack_sha256": abi.pack_sha256,
        "card_ids_sha256": abi.card_ids_sha256,
        **_public_arrays(pub),
        **common.pack_pointer_traces([None] * pub.batch_size, [False] * pub.batch_size),
        "teacher_alloc_target": np.zeros((pub.batch_size, MAX_CANDIDATES), dtype=np.int16),
        "search_allocate_valid": np.zeros(pub.batch_size, dtype=bool),
        "search_policy": policy,
        "search_policy_valid": np.array([True, True, False]),
        "outcome": np.array([1.0, -1.0, 0.0], dtype=np.float32),
        "outcome_valid": np.array([True, True, False], dtype=bool),
        "search_value": np.zeros(3, dtype=np.float32),
    }
    if with_best_option:
        arrays["search_best_option"] = np.array([1, 1, -1], dtype=np.int16)
    np.savez_compressed(path, **arrays)


def test_validation_score_includes_non_option_nll_and_brier_ece(tmp_path: Path) -> None:
    """验证 _validate 计算 Brier/ECE/Top-1，且 _validation_score 按有效步纳入全部四形态"""
    pytest.importorskip("_tcg_ai_bridge")
    import tcg_ai.common.cli.flat.train_stage3_exit as trainer

    pack_path = tmp_path / "fixture.tcgpak"
    pack_path.write_bytes(b"fixture pack")
    net = _small_net(use_aux_search_value_head=True)
    abi = _make_test_abi(net, pack_path)
    labeled, legacy = tmp_path / "labeled.npz", tmp_path / "legacy.npz"
    _write_validation_shard(labeled, abi, with_best_option=True)
    _write_validation_shard(legacy, abi, with_best_option=False)

    config = ExitDistillConfig(
        policy_coef=2.0,
        set_coef=3.0,
        ordered_coef=4.0,
        allocate_coef=5.0,
        value_coef=4.0,
    )
    distiller = ExitDistiller(net, deepcopy(net), config)

    def controlled_logits(
        _module: nn.Module, _inputs: tuple[PublicObsBatch], out: PublicForwardOutput
    ) -> PublicForwardOutput:
        logits = torch.zeros_like(out.option_logits)
        logits[:, 1] = 2.0
        logits[:, -1] = 10.0
        return replace(out, option_logits=logits)

    with net.register_forward_hook(controlled_logits):
        metrics = trainer._validate(distiller, config, [labeled, legacy], 2, CPU, abi)
        legacy_metrics = trainer._validate(distiller, config, [legacy], 2, CPU, abi)

    assert metrics["val_option_samples"] == 4
    assert metrics["val_outcome_valid_samples"] == 4
    assert metrics["val_top1_agree"] == 1.0 and metrics["val_top1_samples"] == 2
    assert legacy_metrics["val_top1_agree"] is None and legacy_metrics["val_top1_samples"] == 0
    assert 0.0 <= float(metrics["val_v_brier"]) <= 1.0
    assert 0.0 <= float(metrics["val_v_ece"]) <= 1.0
    assert float(metrics["val_v_mse"]) == pytest.approx(4.0 * float(metrics["val_v_brier"]))

    mixed_metrics = {
        **metrics,
        "val_option_samples": 2,
        "val_policy_kl": 0.4,
        "val_set_samples": 1,
        "val_set_nll": 0.6,
        "val_ordered_samples": 1,
        "val_ordered_nll": 0.8,
        "val_allocate_samples": 1,
        "val_allocate_nll": 1.0,
        "val_v_bce": 0.5,
    }
    expected_policy = (2.0 * 0.4 * 2 + 3.0 * 0.6 * 1 + 4.0 * 0.8 * 1 + 5.0 * 1.0 * 1) / 5
    assert trainer._validation_score(mixed_metrics, config) == pytest.approx(expected_policy + 4.0 * 0.5)


def test_inference_export_strips_aux_search_value_head_and_preserves_best_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """从不含辅助头的公开推理权重热启动启用辅助头蒸馏，并验证导出时自动剥离辅助头"""
    pytest.importorskip("_tcg_ai_bridge")
    import tcg_ai.common.cli.flat.train_stage3_exit as trainer
    import tcg_ai.common.cli.sampling as common

    pack_path = tmp_path / "fixture.tcgpak"
    pack_path.write_bytes(b"fixture pack for stage3 export")
    card_ids = [f"fixture-card-{i}" for i in range(64)]
    base_net = _small_net(use_aux_search_value_head=False)
    base_abi = _make_test_abi(base_net, pack_path)
    weights = tmp_path / "stage2.inference.safetensors"
    save_inference_safetensors(weights, base_net, base_abi)

    config_path = tmp_path / "model.yaml"
    config_path.write_text(json.dumps(asdict(base_net.config)), encoding="utf-8")

    aux_net = _small_net(use_aux_search_value_head=True)
    aux_abi = _make_test_abi(aux_net, pack_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_validation_shard(data_dir / "shard_0000.npz", aux_abi, with_best_option=False)
    _write_validation_shard(data_dir / "shard_0001.npz", aux_abi, with_best_option=True)

    out_dir = tmp_path / "train"
    reports = iter([(0.6, 0.1), (0.2, 1.5), (0.2, 1.5)])

    def validate(*_args: object) -> dict[str, float | int | None]:
        policy_kl, bce = next(reports)
        return {
            "val_samples": 3,
            "val_outcome_valid_samples": 2,
            "val_option_samples": 2,
            "val_set_samples": 0,
            "val_ordered_samples": 0,
            "val_allocate_samples": 0,
            "val_policy_kl": policy_kl,
            "val_set_nll": None,
            "val_ordered_nll": None,
            "val_allocate_nll": None,
            "val_v_bce": bce,
            "val_aux_search_bce": 0.4,
            "val_v_brier": 0.2,
            "val_v_ece": 0.05,
            "val_v_mse": 0.8,
            "val_v_corr": 0.0,
            "val_v_sign_acc": 0.5,
            "val_top1_agree": 0.5,
            "val_top1_samples": 2,
        }

    class Pool:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def card_ids(self) -> list[str]:
            return card_ids

        def card_struct_features(self) -> np.ndarray:
            return np.zeros((len(card_ids) + CARD_ID_OFFSET, CARD_STRUCT_DIM), dtype=np.float32)

    monkeypatch.setattr(trainer, "bridge", type("Bridge", (), {"RiftboundEnvPool": Pool}))
    monkeypatch.setattr(
        trainer,
        "load_card_table",
        lambda ids, _emb_path, struct_features=None: load_aligned_card_features(ids, struct_features=struct_features),
    )
    monkeypatch.setattr(trainer, "_validate", validate)
    cli_args = [
        "tcg_ai.common.cli.flat.train_stage3_exit",
        "--init-weights",
        str(weights),
        "--model-config",
        str(config_path),
        "--pack-path",
        str(pack_path),
        "--data-dir",
        str(data_dir),
        "--device",
        "cpu",
        "--epochs",
        "2",
        "--batch-size",
        "3",
    ]
    monkeypatch.setattr(sys, "argv", [*cli_args, "--out-dir", str(out_dir)])
    trainer.main()

    best = torch.load(out_dir / "best.pt", map_location=CPU, weights_only=True)
    latest = torch.load(out_dir / "latest.pt", map_location=CPU, weights_only=True)
    assert best["epoch"] == 1 and latest["epoch"] == 2
    assert any(k.startswith("aux_search_value_head.") for k in best["policy_net"])

    resumed = tmp_path / "resumed"
    monkeypatch.setattr(sys, "argv", [*cli_args, "--out-dir", str(resumed), "--resume", str(out_dir / "latest.pt")])
    trainer.main()
    for directory in (out_dir, resumed):
        export_path = directory / "exit_gen.inference.safetensors"
        exported = load_inference_safetensors(export_path, expected_metadata=base_abi)
        assert not any(k.startswith("aux_search_value_head.") for k in exported)
        loaded_net = common.load_public_net_from_weights(
            base_net.config,
            load_aligned_card_features(card_ids),
            export_path,
            CPU,
            pack_path=pack_path,
            expected_metadata=base_abi,
        )
        for key, value in loaded_net.state_dict().items():
            torch.testing.assert_close(value, best["policy_net"][key])


@pytest.fixture(scope="module")
def real_public_weights(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """加载 V3-Tiny 赛事包与 1024d 卡表并构造带 feat3 ABI 的公开权重与 Stage 2 断点"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists() or not EMB_PATH.exists():
        pytest.skip("缺少本地赛事验证包、1024d 卡文底座或赛事牌表目录")
    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 1, enable_privileged=False)
    card_ids = pool.card_ids()
    table = load_aligned_card_features(
        card_ids,
        safetensors_path=EMB_PATH,
        struct_features=pool.card_struct_features(),
    )
    cfg = ModelConfig.from_yaml(MODEL_CONFIG)
    assert table.embedding_sha256 is not None
    abi = ArtifactAbiMetadata(
        feat_abi_version=FEAT_ABI_VERSION,
        pack_sha256=compute_file_sha256(PACK_PATH),
        card_ids_sha256=compute_card_ids_sha256(card_ids),
        embedding_sha256=table.embedding_sha256,
        model_config_json=cfg.to_canonical_json(),
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(907)
        net = TcgPolicyValueNet(cfg.for_inference(), table)
    directory = tmp_path_factory.mktemp("exit_v3_weights")
    infer = directory / "v3_tiny.inference.safetensors"
    checkpoint = directory / "stage2.pt"
    save_inference_safetensors(infer, net, abi)
    torch.save(
        {
            "abi_metadata": asdict(abi),
            "policy_net": net.state_dict(),
            "priv_critic": {"fixture": torch.ones(1)},
        },
        checkpoint,
    )
    return infer, checkpoint


def _asset_flags(device: str) -> list[str]:
    return [
        "--model-config",
        str(MODEL_CONFIG),
        "--pack-path",
        str(PACK_PATH),
        "--decks-dir",
        str(DECKS_DIR),
        "--emb-path",
        str(EMB_PATH),
        "--device",
        device,
    ]


def _run_script(script: str, args: list[str]) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", script, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2"},
        check=False,
        timeout=180,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _run_collector(weights: Path, output: Path, num_games: int, device: str, args: tuple[str, ...] = ()) -> None:
    _run_script(
        "tcg_ai.common.cli.flat.collect_stage3_exit",
        [
            *_asset_flags(device),
            "--weights",
            str(weights),
            "--out-dir",
            str(output),
            "--seed",
            "7",
            "--num-games",
            str(num_games),
            "--num-envs",
            str(num_games),
            "--shard-size",
            "1",
            "--search-worlds",
            "1",
            "--search-sims",
            "2",
            "--search-deadline-ms",
            "500",
            *args,
        ],
    )


def _check_shard(path: Path) -> tuple[int, int, int]:
    with np.load(path, allow_pickle=False) as shard:
        assert shard["feat_abi_version"].item() == "feat3"
        outcomes = shard["outcome"]
        count = len(outcomes)
        public_keys = {field.name for field in fields(PublicObsBatch) if field.default is MISSING}
        assert public_keys <= set(shard.files)
        assert all(shard[key].shape[0] == count for key in shard.files if shard[key].ndim >= 1)
        assert not {"priv_card_id", "priv_feat", "priv_mask", "belief_target"}.intersection(shard.files)
        for key in (
            "global_feat",
            "choice_meta_feat",
            "entity_num_feat",
            "history_feat",
            "deck_tracker_feat",
            "cand_feat",
        ):
            assert shard[key].dtype == np.float16
        assert outcomes.dtype == shard["search_value"].dtype == shard["search_policy"].dtype == np.float32
        assert shard["outcome_valid"].dtype == np.bool_
        assert count > 0 and np.isin(outcomes, [-1.0, 0.0, 1.0]).all()
        assert (np.abs(shard["search_value"]) <= 1.0).all()

        policy = shard["search_policy"]
        valid = shard["search_policy_valid"]
        cand_mask = shard["cand_mask"]
        schema = shard["choice_schema_kind"]
        assert policy.shape == cand_mask.shape == (count, MAX_CANDIDATES)
        assert valid.dtype == np.bool_ and valid.shape == (count,)
        assert (policy >= 0).all() and (policy[~cand_mask] == 0).all()
        assert (policy[~valid] == 0).all()
        assert (schema[valid] == ChoiceSchemaKind.OPTION).all() and (cand_mask[valid].sum(axis=1) > 1).all()
        np.testing.assert_allclose(policy[valid].sum(axis=1, dtype=np.float64), 1.0, rtol=0, atol=1e-5)

        can_stop = shard["set_step_can_stop"]
        lengths = shard["teacher_set_len"]
        is_ordered = shard["pointer_is_ordered"]
        set_rows = np.flatnonzero(can_stop[np.arange(count), lengths] & ~is_ordered)
        return count, int(valid.sum()), len(set_rows)


def test_real_tournament_collection_distillation_and_export(
    tmp_path: Path, real_public_weights: tuple[Path, Path]
) -> None:
    """真实 V3-Tiny 赛事包采集两局，启用辅助头蒸馏一个 epoch 并校验导出模型"""
    weights, checkpoint = real_public_weights
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = tmp_path / "shards"
    _run_collector(weights, data_dir, 2, device)
    shards = sorted(data_dir.glob("shard_*.npz"))
    assert len(shards) == 2
    counts = np.asarray([_check_shard(path) for path in shards]).sum(axis=0).tolist()
    collect = json.loads((data_dir / "collect_summary.json").read_text(encoding="utf-8"))
    assert collect["feat_abi_version"] == "feat3"
    assert collect["completed_games"] == 2 and collect["error_games"] == 0
    assert [collect[name] for name in ("total_samples", "option_samples", "set_samples")] == counts
    assert counts[1] > 0 and counts[2] > 0

    out_dir = tmp_path / "train"
    _run_script(
        "tcg_ai.common.cli.flat.train_stage3_exit",
        [
            *_asset_flags(device),
            "--init-weights",
            str(checkpoint),
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(out_dir),
            "--epochs",
            "1",
            "--batch-size",
            "64",
            "--checkpoint-every-steps",
            "1",
        ],
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["abi_metadata"]["feat_abi_version"] == "feat3"
    assert summary["use_aux_search_value_head"] is True
    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    validation_fields = (
        "val_policy_kl",
        "val_v_brier",
        "val_v_ece",
        "val_v_mse",
        "val_v_corr",
        "val_v_sign_acc",
        "val_top1_agree",
    )
    assert all(math.isfinite(rows[-1][name]) for name in ("train_total", *validation_fields))
    assert (out_dir / "latest.pt").exists() and (out_dir / "best.pt").exists()
    assert not list(out_dir.glob("*.tmp"))

    export_path = out_dir / "exit_gen.inference.safetensors"
    with safe_open(str(export_path), framework="pt", device="cpu") as handle:
        meta = handle.metadata()
        assert meta is not None and meta.get("feat_abi_version") == "feat3"
        assert not any(key.startswith("aux_search_value_head.") for key in handle.keys())

    bridge = pytest.importorskip("_tcg_ai_bridge")
    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 1, enable_privileged=False)
    pool.reset([(0, 1, 7)])
    table = load_aligned_card_features(
        pool.card_ids(),
        safetensors_path=EMB_PATH,
        struct_features=pool.card_struct_features(),
    )
    cfg = ModelConfig.from_yaml(MODEL_CONFIG).for_inference()
    assert table.embedding_sha256 is not None
    expected_abi = ArtifactAbiMetadata(
        feat_abi_version=FEAT_ABI_VERSION,
        pack_sha256=compute_file_sha256(PACK_PATH),
        card_ids_sha256=compute_card_ids_sha256(pool.card_ids()),
        embedding_sha256=table.embedding_sha256,
        model_config_json=cfg.to_canonical_json(),
    )
    tensors = load_inference_safetensors(export_path, expected_metadata=expected_abi)
    net = TcgPolicyValueNet(cfg, table)
    net.load_state_dict(tensors, strict=True)
    inference = PublicInferenceService(net, CPU)
    public = PublicObsBatch.from_bridge_dict(pool.observe_public(), CPU)
    actions, logp, value = inference.select_batch_actions(public, greedy=True, pool=pool)
    assert torch.isfinite(logp).all() and torch.isfinite(value).all()
    assert pool.step(actions)["errors"] == [None]


def test_historical_match_collects_only_main_seat(tmp_path: Path, real_public_weights: tuple[Path, Path]) -> None:
    """历史对手命中率为 1 时，仅采集分配给主战模型的公开搜索行"""
    weights, opponent = real_public_weights
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _run_collector(
        weights,
        tmp_path,
        1,
        device,
        ("--opponent-weights", str(opponent), "--opponent-prob", "1.0", "--worker-id", "17"),
    )
    worker = tmp_path / "worker_17"
    collect = json.loads((worker / "collect_summary.json").read_text(encoding="utf-8"))
    assert collect["completed_games"] == 1 and collect["historical_games"] == 1 and collect["error_games"] == 0
    main_seats = np.flatnonzero(collect["historical_main_seat_counts"])
    assert main_seats.size == 1
    (shard_path,) = worker.glob("shard_*.npz")
    with np.load(shard_path, allow_pickle=False) as shard:
        assert len(shard["outcome"]) == collect["total_samples"] > 0
        np.testing.assert_array_equal(np.unique(shard["acting_seat"]), main_seats)
