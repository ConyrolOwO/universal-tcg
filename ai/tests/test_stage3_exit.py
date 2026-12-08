"""验证 Stage 3 公开蒸馏、自博弈分片、历史对手与双进程梯度同步"""

from __future__ import annotations

import importlib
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
from safetensors.torch import load_file, save_file
from test_bridge_e2e import AI_DIR, DECKS_DIR, EMB_PATH, PACK_PATH, REPO_ROOT
from test_model_heads import _make_synthetic_batch
from torch import nn

from tcg_ai.contracts import MAX_CANDIDATES, ChoiceSchemaKind, ModelConfig, PublicObsBatch
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.inference.service import PublicInferenceService
from tcg_ai.model.network import PublicForwardOutput, TcgPolicyValueNet
from tcg_ai.training.exit_distill import ExitDistillConfig, ExitDistiller, compute_exit_loss
from tcg_ai.training.runner import SetDecisions

if TYPE_CHECKING:
    from tcg_ai.search.mcts import BridgeAction

CPU = torch.device("cpu")
MODEL_CONFIG = AI_DIR / "configs" / "model_v2_tiny.yaml"


def _small_net() -> TcgPolicyValueNet:
    config = ModelConfig(d_model=16, nhead=2, num_layers=1, d_ff=32, card_proj_dim=8, card_delta_dim=4)
    return TcgPolicyValueNet(config, load_aligned_card_features([f"fixture-card-{i}" for i in range(64)]))


def _search_targets(pub: PublicObsBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    policy = pub.cand_mask.float() / pub.cand_mask.sum(dim=1, keepdim=True).clamp_min(1)
    valid = pub.choice_schema_kind == ChoiceSchemaKind.OPTION
    outcome = torch.ones(pub.batch_size)
    search_value = torch.full_like(outcome, -0.5)
    return policy, valid, outcome, search_value


def _one_set_decision(pub: PublicObsBatch) -> SetDecisions:
    pub.choice_schema_kind[0] = ChoiceSchemaKind.SET
    pub.choice_max_items[0] = 3
    masks = torch.zeros(1, 2, MAX_CANDIDATES, dtype=torch.bool)
    masks[0, 0, [0, 1, 2, 3, 5]] = True
    masks[0, 1, [3, 5]] = True
    return SetDecisions(
        rows=torch.tensor([0]),
        selected=torch.tensor([[1]]),
        next_mask=masks,
        can_stop=torch.tensor([[False, True]]),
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
    config = ExitDistillConfig(value_coef=0.0, belief_anchor_coef=0.0)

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
    torch.testing.assert_close(loss.entropy, entropy)
    torch.testing.assert_close(loss.policy_kl, cross_entropy + (target * target.log()).sum())
    torch.testing.assert_close(loss.total, cross_entropy - config.entropy_coef * entropy)
    loss.total.backward()
    expected = torch.zeros_like(logits)
    expected[0, legal] = prediction - target + config.entropy_coef * prediction * (prediction.log() + entropy)
    torch.testing.assert_close(logits.grad, expected, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("search_value_weight", [0.0, 0.25, 1.0])
def test_public_value_uses_outcome_search_mix_without_kl(search_value_weight: float) -> None:
    """核对 Value 的混合标签、纯终局校准和对应 MSE 梯度"""
    pub, _ = _make_synthetic_batch(3, CPU)
    policy, valid, _, _ = _search_targets(pub)
    outcome = torch.tensor([-1.0, 0.0, 1.0])
    search_value = torch.tensor([0.5, -0.5, -1.0])
    pred = torch.tensor([0.25, 0.5, -0.25], requires_grad=True)
    net = _small_net()
    anchor = deepcopy(net).eval().requires_grad_(False)
    config = ExitDistillConfig(
        search_value_weight=search_value_weight, policy_coef=0.0, entropy_coef=0.0, belief_anchor_coef=0.0
    )

    def supply_values(
        _module: nn.Module, _inputs: tuple[PublicObsBatch], out: PublicForwardOutput
    ) -> PublicForwardOutput:
        return replace(out, public_value=pred)

    with net.register_forward_hook(supply_values):
        loss = compute_exit_loss(net, anchor, pub, policy, valid, outcome, search_value, config=config)

    target = outcome * (1.0 - search_value_weight) + search_value * search_value_weight
    torch.testing.assert_close(loss.value, (pred - target).square().mean())
    torch.testing.assert_close(loss.total, loss.value)
    torch.testing.assert_close(loss.v_pred, pred.detach())
    loss.total.backward()
    torch.testing.assert_close(pred.grad, (pred.detach() - target) * (2.0 / pred.numel()))


def test_set_nll_replays_native_prefix_masks() -> None:
    """用逐条指针头重放核对 Set 监督的联合负对数似然及梯度"""
    pub, _ = _make_synthetic_batch(2, CPU)
    net = _small_net()
    anchor = deepcopy(net).eval().requires_grad_(False)
    decisions = _one_set_decision(pub)
    targets = _search_targets(pub)
    loss = compute_exit_loss(net, anchor, pub, *targets, set_decisions=decisions)
    without_set = compute_exit_loss(net, anchor, pub, *targets)
    assert loss.set_count == 1 and without_set.set_count == 0
    assert without_set.set_nll.item() == 0.0

    def replay_prefix(prefix: list[int]) -> tuple[torch.Tensor, bool]:
        return decisions.next_mask[0, len(prefix)], bool(decisions.can_stop[0, len(prefix)])

    with torch.no_grad():
        out = net(pub)
        expected_logp = net.pointer_head.evaluate_sequence(
            out.h_cls[:1], out.cand_h[:1], pub.cand_mask[:1], [1], 1, 3, prefix_mask_fn=replay_prefix
        )
    torch.testing.assert_close(loss.set_nll, -expected_logp)
    loss.set_nll.backward()
    grad = net.pointer_head.key_proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)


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

    distiller = ExitDistiller(
        net, anchor, ExitDistillConfig(policy_coef=0.0, value_coef=0.0), lr=0.01, weight_decay=0.0
    )
    with net.register_forward_hook(capture_logits):
        initial = distiller.step(pub, *targets, use_amp=False)
    after = compute_exit_loss(net, anchor, pub, *targets)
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
    trainer = ExitDistiller(frozen, frozen_anchor, ExitDistillConfig(belief_mode="freeze"), lr=0.01, weight_decay=0.1)
    monitored = trainer.step(pub, *targets, use_amp=False)
    assert monitored.belief_kl.item() > 0.0
    for param, initial_param in zip(frozen.belief_head.parameters(), frozen_before, strict=True):
        assert not param.requires_grad and param.grad is None
        assert param not in trainer.optimizer.state
        assert torch.equal(param, initial_param)


def _gloo_worker(rank: int, store_path: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        store=dist.FileStore(store_path, 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        torch.manual_seed(343 + rank)
        net = _small_net()
        distiller = ExitDistiller(net, deepcopy(net), lr=0.01, weight_decay=0.1)
        distiller.broadcast_parameters()
        pointer = net.pointer_head.key_proj.weight
        unused = net.aux_tempo_head[0].weight
        initial_unused = unused.detach().clone()

        for update in range(3):
            pub, _ = _make_synthetic_batch(2, CPU)
            decisions = _one_set_decision(pub) if rank == update else None
            previous = pointer.detach().clone()
            loss = distiller.step(pub, *_search_targets(pub), set_decisions=decisions, use_amp=False)
            assert loss.set_count == int(rank == update)
            if update < 2:
                assert pointer.grad is not None and torch.count_nonzero(pointer.grad)
                assert not torch.equal(pointer, previous)
            else:
                assert pointer.grad is None and torch.equal(pointer, previous)
            assert unused.grad is None and torch.equal(unused, initial_unused)
            assert unused not in distiller.optimizer.state
            distiller.assert_rank_consistency()

        local = torch.cat([param.detach().flatten() for param in net.parameters()])
        gathered = [torch.empty_like(local), torch.empty_like(local)]
        dist.all_gather(gathered, local)
        assert torch.equal(gathered[0], gathered[1])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="缺少 Gloo 后端")
def test_exit_gloo_fixed_slots_with_set_on_one_rank(tmp_path: Path) -> None:
    """只在一个 rank 出现 Set 时，两进程更新仍逐位一致且全局空槽不衰减"""
    mp.spawn(_gloo_worker, args=(str(tmp_path / "exit_gloo"),), nprocs=2, join=True)


def _public_arrays(pub: PublicObsBatch) -> dict[str, np.ndarray]:
    arrays = {field.name: tensor.numpy() for field in fields(pub) if (tensor := getattr(pub, field.name)) is not None}
    arrays["choice_alloc_min_each"] = np.zeros(pub.batch_size, dtype=np.uint16)
    arrays["choice_alloc_max_each"] = np.zeros(pub.batch_size, dtype=np.uint16)
    arrays["choice_alloc_allow_unused"] = np.zeros(pub.batch_size, dtype=bool)
    return arrays


def test_collection_separates_exploration_targets_and_historical_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """脚本提交探索招，蒸馏原生最优 Set，并隔离历史搜索预算与零模拟标签"""
    pytest.importorskip("_tcg_ai_bridge")
    monkeypatch.syspath_prepend(str(AI_DIR / "scripts"))
    collector = importlib.import_module("collect_stage3_exit")
    pub, _ = _make_synthetic_batch(1, CPU)
    submitted: list[BridgeAction] = []
    calls: list[tuple[str, str, dict[str, int | float | str]]] = []

    class Pool:
        def __init__(
            self, *_args: object, enable_privileged: bool, fold_forced_single: bool, record_trace: bool
        ) -> None:
            assert fold_forced_single and not enable_privileged and not record_trace

        def load_personas_yaml(self, _yaml: str) -> list[str]:
            return ["fixture"]

        def deck_ids(self) -> list[str]:
            return ["fixture"]

        def card_ids(self) -> list[str]:
            return ["fixture"]

        def reset_slots(self, _updates: list[tuple[int, ...]]) -> None:
            assert not submitted

        def observe_public(self) -> dict[str, np.ndarray]:
            seat, phase = divmod(len(submitted), 5)
            pub.acting_seat[0] = seat
            pub.choice_schema_kind[0] = ChoiceSchemaKind.SET if phase in (1, 4) else ChoiceSchemaKind.OPTION
            count = 1 if phase == 0 else 2
            pub.choice_candidate_count[0] = count
            pub.cand_mask[0] = torch.arange(MAX_CANDIDATES) < count
            return _public_arrays(pub)

        def set_prefix_legality(self, slot: int, prefix: list[int]) -> tuple[list[bool], bool]:
            assert slot == 0 and prefix in ([], [1])
            return [not prefix, not prefix, *([False] * (MAX_CANDIDATES - 2))], bool(prefix)

        def step(self, actions: list[BridgeAction]) -> dict[str, list[bool | float | None]]:
            (action,) = actions
            submitted.append(action)
            return {"done": [len(submitted) == 10], "errors": [None], "reward_seat_0": [1.0], "reward_seat_1": [-1.0]}

    class Engine:
        def __init__(self, weights: str) -> None:
            self.weights = weights

        def select_batch_actions_mcts(
            self, _pool: Pool, slots: list[int], budget: str, *, seed: int, **kwargs: int | float | str
        ) -> tuple[list[BridgeAction], list[dict[str, object]]]:
            assert slots == [0] and seed >= 0
            calls.append((self.weights, budget, kwargs))
            phase = len(submitted) % 5
            best: BridgeAction = ("set", [1]) if phase in (1, 4) else ("option", 1)
            explore: BridgeAction = ("set", [0]) if phase in (1, 4) else ("option", 0)
            return [best], [
                {
                    "best_action": best,
                    "improved_policy": [(explore, 1.0), (best, 0.0)],
                    "search_winrate": 0.75,
                    "simulations_completed": 2 if phase in (1, 2) else 0,
                }
            ]

    monkeypatch.setattr(collector, "bridge", type("Bridge", (), {"RiftboundEnvPool": Pool}))
    monkeypatch.setattr(collector, "MctsSearchEngine", Engine)
    monkeypatch.setattr(collector, "load_card_table", lambda *_args: None)
    monkeypatch.setattr(collector, "load_public_net_from_weights", lambda _cfg, _cards, path, _device: path.name)
    monkeypatch.setattr(collector, "PublicInferenceService", lambda net, **_kwargs: net)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "collect_stage3_exit.py",
            "--weights",
            "main.pt",
            "--opponent-weights",
            "history.pt",
            "--opponent-prob",
            "1",
            "--opponent-search-budget",
            "neural-v2-fast",
            "--num-games",
            "1",
            "--out-dir",
            str(tmp_path),
            "--device",
            "cpu",
            "--search-worlds",
            "3",
            "--search-sims",
            "7",
            "--search-deadline-ms",
            "4",
            "--search-risk-lambda",
            "0.2",
            "--search-vote-mode",
            "visits",
            "--search-c-scale",
            "5",
            "--search-c-puct",
            "1.5",
        ],
    )
    collector.main()

    summary = json.loads((tmp_path / "collect_summary.json").read_text(encoding="utf-8"))
    assert summary["zero_sim_roots"] == 4
    assert [summary[key] for key in ("total_samples", "option_samples", "set_samples", "value_only_samples")] == [
        4,
        1,
        1,
        2,
    ]
    main_seat = summary["historical_main_seat_counts"].index(1)
    assert submitted[main_seat * 5 + 1] == ("set", [0])
    with np.load(tmp_path / "shard_0000.npz") as shard:
        assert shard["teacher_set_indices"][:, 0].tolist() == [1, -1, -1, -1]
        assert shard["set_step_can_stop"][0, 1] and not shard["set_step_can_stop"][3].any()
        assert shard["search_policy_valid"].tolist() == [False, True, False, False]
        assert shard["search_policy"][1, :2].tolist() == [1.0, 0.0]
        assert not shard["search_policy"][[0, 2, 3]].any()
        assert shard["search_best_option"].tolist() == [-1, 1, -1, -1]

    assert len(calls) == 8
    assert all(
        budget == "neural-v2-fast" and not kwargs for weights, budget, kwargs in calls if weights == "history.pt"
    )
    main_overrides = {
        "num_worlds": 3,
        "sims_per_world": 7,
        "deadline_ms": 4,
        "risk_lambda": 0.2,
        "vote_mode": "visits",
        "c_scale": 5.0,
        "c_puct": 1.5,
    }
    assert all(
        budget == "ex-it-train" and kwargs == main_overrides
        for weights, budget, kwargs in calls
        if weights == "main.pt"
    )


def _write_validation_shard(path: Path, *, with_best_option: bool) -> None:
    common = importlib.import_module("_common")
    pub, _ = _make_synthetic_batch(3, CPU)
    policy = np.zeros((pub.batch_size, MAX_CANDIDATES), dtype=np.float16)
    policy[:2, 0] = 1.0
    arrays = {
        **_public_arrays(pub),
        **common.pack_set_traces([None] * pub.batch_size),
        "search_policy": policy,
        "search_policy_valid": np.array([True, True, False]),
        "outcome": np.array([1.0, -1.0, 0.0], dtype=np.float32),
        "search_value": np.zeros(3, dtype=np.float32),
    }
    if with_best_option:
        arrays["search_best_option"] = np.array([1, 1, -1], dtype=np.int16)
    np.savez_compressed(path, **arrays)


def test_validation_top1_compares_true_best_option_and_reports_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """实际 best_action、软分布峰值与非法候选同时不一致时核对 Top-1"""
    pytest.importorskip("_tcg_ai_bridge")
    monkeypatch.syspath_prepend(str(AI_DIR / "scripts"))
    trainer = importlib.import_module("train_stage3_exit")
    labeled, legacy = tmp_path / "labeled.npz", tmp_path / "legacy.npz"
    _write_validation_shard(labeled, with_best_option=True)
    _write_validation_shard(legacy, with_best_option=False)
    net = _small_net()
    config = ExitDistillConfig(policy_coef=2.0, set_coef=3.0, value_coef=4.0)
    distiller = ExitDistiller(net, deepcopy(net), config)

    def controlled_logits(
        _module: nn.Module, _inputs: tuple[PublicObsBatch], out: PublicForwardOutput
    ) -> PublicForwardOutput:
        logits = torch.zeros_like(out.option_logits)
        logits[:, 1] = 2.0
        logits[:, -1] = 10.0
        return replace(out, option_logits=logits)

    with net.register_forward_hook(controlled_logits):
        metrics = trainer._validate(distiller, config, [labeled, legacy], 2, CPU)
        legacy_metrics = trainer._validate(distiller, config, [legacy], 2, CPU)

    assert metrics["val_option_samples"] == 4
    assert metrics["val_top1_agree"] == 1.0 and metrics["val_top1_samples"] == 2
    assert legacy_metrics["val_top1_agree"] is None and legacy_metrics["val_top1_samples"] == 0
    assert trainer._validation_score(metrics, config) == pytest.approx(
        2 * metrics["val_policy_kl"] + 4 * metrics["val_v_mse"]
    )
    set_only = {**metrics, "val_option_samples": 0, "val_set_nll": 0.5}
    assert trainer._validation_score(set_only, config) == pytest.approx(1.5 + 4 * metrics["val_v_mse"])


def test_inference_export_matches_best_epoch_on_training_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """第二轮策略 KL 下降却价值变差时，从首轮最佳断点生成推理权重"""
    pytest.importorskip("_tcg_ai_bridge")
    monkeypatch.syspath_prepend(str(AI_DIR / "scripts"))
    trainer = importlib.import_module("train_stage3_exit")
    net = _small_net()
    weights, config_path = tmp_path / "init.safetensors", tmp_path / "model.yaml"
    save_file(net.state_dict(), str(weights))
    config_path.write_text(json.dumps(asdict(net.config)), encoding="utf-8")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_validation_shard(data_dir / "shard_0000.npz", with_best_option=False)
    _write_validation_shard(data_dir / "shard_0001.npz", with_best_option=True)
    out_dir = tmp_path / "train"
    reports = iter([(0.6, 0.1), (0.2, 1.0)])

    def validate(*_args: object) -> dict[str, float | int]:
        policy_kl, mse = next(reports)
        return {
            "val_option_samples": 2,
            "val_policy_kl": policy_kl,
            "val_set_nll": 0.0,
            "val_v_mse": mse,
            "val_v_corr": 0.0,
            "val_v_sign_acc": 0.0,
            "val_top1_agree": 0.5,
            "val_top1_samples": 2,
        }

    class Pool:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def card_ids(self) -> list[str]:
            return [f"fixture-card-{i}" for i in range(64)]

    monkeypatch.setattr(trainer, "bridge", type("Bridge", (), {"RiftboundEnvPool": Pool}))
    monkeypatch.setattr(trainer, "load_card_table", lambda ids, _emb_path: load_aligned_card_features(ids))
    monkeypatch.setattr(trainer, "_validate", validate)
    args = [
        "train_stage3_exit.py",
        "--init-weights",
        str(weights),
        "--model-config",
        str(config_path),
        "--data-dir",
        str(data_dir),
        "--device",
        "cpu",
        "--epochs",
        "2",
        "--batch-size",
        "3",
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--out-dir", str(out_dir)])
    trainer.main()
    best = torch.load(out_dir / "best.pt", map_location=CPU, weights_only=True)
    latest = torch.load(out_dir / "latest.pt", map_location=CPU, weights_only=True)
    assert best["epoch"] == 1 and latest["epoch"] == 2
    assert any(not torch.equal(value, latest["policy_net"][key]) for key, value in best["policy_net"].items())

    resumed = tmp_path / "resumed"
    monkeypatch.setattr(sys, "argv", [*args, "--out-dir", str(resumed), "--resume", str(out_dir / "latest.pt")])
    trainer.main()
    for directory in (out_dir, resumed):
        exported = load_file(str(directory / "exit_gen.inference.safetensors"))
        assert exported.keys() == best["policy_net"].keys()
        assert all(torch.equal(value, best["policy_net"][key]) for key, value in exported.items())


@pytest.fixture(scope="module")
def real_public_weights(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """加载 V2-Tiny 赛事包卡表并构造可移植的公开权重与 Stage 2 格式断点"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists():
        pytest.skip("缺少本地赛事验证包或赛事牌表目录")
    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 1, enable_privileged=False)
    table = load_aligned_card_features(pool.card_ids(), safetensors_path=EMB_PATH if EMB_PATH.exists() else None)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(907)
        net = TcgPolicyValueNet(ModelConfig.from_yaml(MODEL_CONFIG), table)
    directory = tmp_path_factory.mktemp("exit_weights")
    infer = directory / "v2_tiny.inference.safetensors"
    checkpoint = directory / "stage2.pt"
    save_file(net.state_dict(), str(infer))
    torch.save({"policy_net": net.state_dict(), "priv_critic": {"fixture": torch.ones(1)}}, checkpoint)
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
        [sys.executable, str(AI_DIR / "scripts" / script), *args],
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
        "collect_stage3_exit.py",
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
        outcomes = shard["outcome"]
        count = len(outcomes)
        public_keys = {field.name for field in fields(PublicObsBatch) if field.default is MISSING}
        assert public_keys <= set(shard.files)
        assert all(shard[key].shape[0] == count for key in shard.files)
        assert not {"priv_card_id", "priv_feat", "priv_mask", "belief_target"}.intersection(shard.files)
        for key in ("global_feat", "entity_num_feat", "history_feat", "deck_tracker_feat", "cand_feat"):
            assert shard[key].dtype == np.float16
        assert outcomes.dtype == shard["search_value"].dtype == np.float32
        assert count > 0 and np.isin(outcomes, [-1.0, 0.0, 1.0]).all()
        assert (np.abs(shard["search_value"]) <= 1.0).all()

        schema = shard["choice_schema_kind"]
        seats = shard["acting_seat"]
        assert np.unique(seats).tolist() == [0, 1]
        for seat in (0, 1):
            assert np.unique(outcomes[seats == seat]).size == 1
        assert float(outcomes[seats == 0][0] + outcomes[seats == 1][0]) == 0.0

        policy = shard["search_policy"]
        valid = shard["search_policy_valid"]
        cand_mask = shard["cand_mask"]
        assert policy.shape == cand_mask.shape == (count, MAX_CANDIDATES)
        assert policy.dtype == np.float16 and valid.dtype == np.bool_ and valid.shape == (count,)
        assert (policy >= 0).all() and (policy[~cand_mask] == 0).all()
        assert (policy[~valid] == 0).all()
        assert (schema[valid] == ChoiceSchemaKind.OPTION).all() and (cand_mask[valid].sum(axis=1) > 1).all()
        np.testing.assert_allclose(policy[valid].sum(axis=1, dtype=np.float32), 1.0, rtol=0, atol=5e-4)
        best = shard["search_best_option"]
        assert best.dtype == np.int16 and best.shape == (count,)
        assert (best[~valid] == -1).all() and ((0 <= best[valid]) & (best[valid] < MAX_CANDIDATES)).all()
        assert cand_mask[np.flatnonzero(valid), best[valid]].all()

        selected = shard["teacher_set_indices"]
        lengths = shard["teacher_set_len"]
        step_mask = shard["set_step_valid_mask"]
        can_stop = shard["set_step_can_stop"]
        set_rows = np.flatnonzero(can_stop[np.arange(count), lengths])
        assert step_mask.shape == (count, selected.shape[1] + 1, MAX_CANDIDATES)
        assert can_stop.shape == step_mask.shape[:2]
        assert can_stop.dtype == step_mask.dtype == np.bool_
        assert (schema[set_rows] == ChoiceSchemaKind.SET).all()
        assert not can_stop[schema != ChoiceSchemaKind.SET].any()
        for row in set_rows:
            length = int(lengths[row])
            picks = selected[row, :length]
            assert shard["choice_min_items"][row] <= length <= shard["choice_max_items"][row]
            assert np.all((picks >= 0) & (picks < MAX_CANDIDATES)) and np.all(np.diff(picks) > 0)
            assert (selected[row, length:] == -1).all()
            assert not (step_mask[row, : length + 1] & ~cand_mask[row]).any()
            assert step_mask[row, np.arange(length), picks].all()
            assert can_stop[row, length]
        return count, int(valid.sum()), len(set_rows)


def test_real_tournament_collection_distillation_and_export(
    tmp_path: Path, real_public_weights: tuple[Path, Path]
) -> None:
    """真实 V2-Tiny 赛事包采集两局，蒸馏一个 epoch 并重新加载导出模型"""
    weights, checkpoint = real_public_weights
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_dir = tmp_path / "shards"
    _run_collector(weights, data_dir, 2, device)
    shards = sorted(data_dir.glob("shard_*.npz"))
    assert len(shards) == 2
    counts = np.asarray([_check_shard(path) for path in shards]).sum(axis=0).tolist()
    collect = json.loads((data_dir / "collect_summary.json").read_text(encoding="utf-8"))
    assert collect["completed_games"] == 2 and collect["error_games"] == 0
    assert 0 <= collect["cap_games"] <= 2
    assert 0 <= collect["zero_sim_roots"] <= counts[0]
    assert [collect[name] for name in ("total_samples", "option_samples", "set_samples")] == counts
    assert counts[1] > 0 and counts[2] > 0
    for key in ("mean_search_ms", "mean_search_sims", "elapsed_seconds", "games_per_second"):
        assert math.isfinite(collect[key]) and collect[key] > 0

    out_dir = tmp_path / "train"
    _run_script(
        "train_stage3_exit.py",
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
    rows = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    validation_fields = ("val_policy_kl", "val_v_mse", "val_v_corr", "val_v_sign_acc", "val_top1_agree")
    assert all(math.isfinite(rows[-1][name]) for name in ("train_total", *validation_fields))
    assert all(math.isfinite(summary["final_val"][name]) for name in validation_fields)
    assert rows[-1]["val_top1_samples"] == rows[-1]["val_option_samples"] > 0
    assert (out_dir / "latest.pt").exists() and (out_dir / "best.pt").exists()
    assert not list(out_dir.glob("*.tmp"))

    bridge = pytest.importorskip("_tcg_ai_bridge")
    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 1, enable_privileged=False)
    pool.reset([(0, 1, 7)])
    table = load_aligned_card_features(pool.card_ids(), safetensors_path=EMB_PATH if EMB_PATH.exists() else None)
    net = TcgPolicyValueNet(ModelConfig.from_yaml(MODEL_CONFIG), table)
    tensors = load_file(str(out_dir / "exit_gen.inference.safetensors"))
    assert tensors.keys() == net.state_dict().keys()
    best = torch.load(out_dir / "best.pt", map_location=CPU, weights_only=True)
    assert all(torch.equal(tensor, best["policy_net"][name]) for name, tensor in tensors.items())
    assert any(not torch.equal(value, tensors[name]) for name, value in load_file(str(weights)).items())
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
