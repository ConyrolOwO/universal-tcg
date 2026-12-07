"""验证三进程梯度槽同步与 Stage 2 断点恢复的训练状态"""

import importlib
import json
import random
import sys
from dataclasses import fields
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from test_model_heads import _make_synthetic_batch
from torch import nn

from tcg_ai.contracts import ModelConfig
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.training.runner import TrainingBundle


def _gloo_worker(rank: int, store_path: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        store=dist.FileStore(store_path, 3),
        rank=rank,
        world_size=3,
        timeout=timedelta(seconds=45),
    )
    try:
        torch.manual_seed(730 + rank)
        bundle = TrainingBundle.__new__(TrainingBundle)
        bundle.device = torch.device("cpu")
        bundle.policy_net = nn.Linear(1, 1)
        bundle.priv_critic = nn.Linear(1, 1)
        params = [*bundle.policy_net.parameters(), *bundle.priv_critic.parameters()]
        bundle.optimizer = torch.optim.AdamW(params, lr=0.01, weight_decay=0.1)
        bundle.broadcast_parameters()
        reg_net = nn.Linear(1, 1)

        unused = params[-1]
        initial = unused.detach().clone()
        assert initial.item() != 0.0
        used = params[:-1]
        for update in range(2):
            bundle.optimizer.zero_grad(set_to_none=True)
            local = used[(rank + update) % 3]
            local.grad = torch.full_like(local, 3.0 * (rank + 1))
            bundle._sync_distributed_grads()
            for index, param in enumerate(used):
                assert param.grad is not None
                assert param.grad.item() == (index - update) % 3 + 1
            assert unused.grad is None

            bundle.optimizer.step()
            reg_net.load_state_dict(bundle.policy_net.state_dict())
            bundle.assert_rank_consistency(reg_net)
            assert torch.equal(unused, initial)
            assert unused not in bundle.optimizer.state
            assert len(bundle.optimizer.state) == 3

            optimizer_tensors = [value for param in used for value in bundle.optimizer.state[param].values()]
            local_bytes = torch.cat(
                [tensor.detach().reshape(-1).view(torch.uint8) for tensor in (*params, *optimizer_tensors)]
            )
            gathered = [torch.empty_like(local_bytes) for _ in range(3)]
            dist.all_gather(gathered, local_bytes)
            assert all(torch.equal(gathered[0], data) for data in gathered[1:])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="缺少 Gloo 后端")
def test_fixed_gradient_slots_and_adamw_bitwise_consistency(tmp_path: Path) -> None:
    """验证不同 rank 使用不同参数槽时仍得到逐位相同的权重与 AdamW 状态"""
    mp.spawn(_gloo_worker, args=(str(tmp_path / "gloo_store"),), nprocs=3, join=True)


class _StopAfterCheckpoint(Exception):
    """在断奶阶段完成原子写入后中断测试训练"""


def test_stage2_resume_preserves_phase_counters_and_rng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证生产 CLI 从断奶期恢复更新号、调度、计数和随机种子状态"""
    pytest.importorskip("_tcg_ai_bridge")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    stage2 = importlib.import_module("train_stage2_rnad")
    device = torch.device("cpu")
    public, privileged = _make_synthetic_batch(2, device)
    public_raw = {
        field.name: tensor.numpy() for field in fields(public) if (tensor := getattr(public, field.name)) is not None
    }
    privileged_raw = {field.name: getattr(privileged, field.name).numpy() for field in fields(privileged)}
    card_ids = [f"fixture-card-{index}" for index in range(64)]
    deck_ids = ["a", "b", "c"]
    reset_batches = []
    reset_rng_states = []

    class _Pool:
        def __init__(self, *_args, **_kwargs) -> None:
            reset_batches.append([])
            reset_rng_states.append([])

        def card_ids(self):
            return card_ids

        def deck_ids(self):
            return deck_ids

        def reset_slots(self, updates):
            reset_batches[-1].append(updates)
            reset_rng_states[-1].append(torch.get_rng_state())

        def observe_public(self):
            return public_raw

        def observe_privileged(self):
            return privileged_raw

        def step(self, actions):
            assert len(actions) == 2
            return {
                "reward_seat_0": [1.0, 0.0],
                "reward_seat_1": [-1.0, 0.0],
                "done": [True, True],
                "errors": [None, "fixture engine error"],
            }

    monkeypatch.setattr(stage2.bridge, "RiftboundEnvPool", _Pool)
    config_path = tmp_path / "fixture.yaml"
    config_path.write_text(
        "name: test\nd_model: 16\nnhead: 2\nnum_layers: 1\nd_ff: 32\ncand_layers: 1\npriv_layers: 1\n"
        "card_proj_dim: 8\ncard_delta_dim: 4\n",
        encoding="utf-8",
    )
    config = ModelConfig.from_yaml(config_path)
    bundle = TrainingBundle(config, load_aligned_card_features(card_ids), device=device)
    bc_path = tmp_path / "stage1.pt"
    stage2.save_checkpoint(bc_path, {"policy_net": bundle.policy_net.state_dict()})
    checkpoint = tmp_path / "latest.pt"
    common = [
        "stage2",
        "--out-dir",
        str(tmp_path),
        "--model-config",
        str(config_path),
        "--emb-path",
        str(tmp_path / "no_embeddings.safetensors"),
        "--device",
        "cpu",
        "--num-envs",
        "2",
        "--unroll-steps",
        "1",
        "--snapshot-interval",
        "2",
    ]
    save = stage2.save_checkpoint

    def _interrupt_after_save(path, state):
        save(path, state)
        if state["update"] == 2:
            raise _StopAfterCheckpoint

    with monkeypatch.context() as first_run:
        first_run.setattr(stage2, "save_checkpoint", _interrupt_after_save)
        first_run.setattr(
            sys,
            "argv",
            common
            + [
                "--init-checkpoint",
                str(bc_path),
                "--reset-priv-critic",
                "--critic-warmup-updates",
                "1",
                "--bc-kl-wean-frac",
                "0.75",
                "--total-updates",
                "4",
                "--seed",
                "41",
            ],
        )
        with pytest.raises(_StopAfterCheckpoint):
            stage2.main()
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["has_bc_init"] is True
    assert saved["wean_end"] == 3
    assert saved["critic_warmup_updates"] == 1
    assert saved["global_games"] == saved["global_errors"] == 2
    assert saved["total_transitions"] == 4
    assert saved["next_seed"] == 147

    monkeypatch.setattr(
        sys,
        "argv",
        common
        + [
            "--resume",
            str(checkpoint),
            "--total-updates",
            "5",
            "--bc-kl-wean-frac",
            "0",
            "--rnad-eta",
            "0.7",
            "--seed",
            "17",
        ],
    )
    stage2.main()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["update"] for row in rows] == [1, 2, 3, 4, 5]
    assert [row["phase"] for row in rows] == ["critic_warmup", "wean_bc", "wean_bc", "wean_bc", "rnad"]
    assert [row["eta"] for row in rows] == [0.2, 0.2, 0.1333, 0.0667, 0.2]
    assert [row["completed_games"] for row in rows] == [1, 2, 3, 4, 5]
    assert [row["error_games"] for row in rows] == [1, 2, 3, 4, 5]

    rank_state = saved["ranks"][0]
    assert torch.equal(reset_rng_states[1][0], rank_state["torch_rng"])
    local_rng = random.Random()
    local_rng.setstate(rank_state["python_rng"])
    expected = [(slot, local_rng.randrange(3), local_rng.randrange(3), 147 + slot, 0, 0) for slot in range(2)]
    assert reset_batches[1][0] == expected
    seeds = [entry[3] for run in reset_batches for batch in run for entry in batch]
    assert seeds == list(range(141, 155))

    final = torch.load(checkpoint, weights_only=True)
    assert final["update"] == 5
    assert final["next_seed"] == final["ranks"][0]["next_seed"] == 155
    assert final["local_completed_games"] == final["ranks"][0]["local_completed_games"] == final["global_games"] == 5
    assert final["local_error_games"] == final["ranks"][0]["local_error_games"] == final["global_errors"] == 5
    assert final["total_transitions"] == 10
    assert not list(tmp_path.glob("*.tmp"))
