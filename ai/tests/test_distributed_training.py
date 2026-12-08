"""验证三进程梯度槽同步与 Stage 2 断点恢复的训练状态"""

import importlib
import json
import os
import random
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict, fields, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from test_model_heads import _make_synthetic_batch
from torch import nn

from tcg_ai.contracts import CARD_ID_OFFSET, CARD_STRUCT_DIM, MAX_CANDIDATES, ChoiceSchemaKind, ModelConfig
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.training.rnad import RNaDConfig, compute_vtrace_targets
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


def _run_sparse_rnad_update(start: int, stop: int) -> dict[str, torch.Tensor]:
    from tcg_ai.training.runner import AllocateDecisions, PointerDecisions

    device = torch.device("cpu")
    public, privileged = _make_synthetic_batch(4, device)
    choices = torch.tensor(
        [ChoiceSchemaKind.OPTION, ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED, ChoiceSchemaKind.ALLOCATE]
    )
    public = replace(
        public,
        choice_schema_kind=choices,
        choice_budget=torch.tensor([0, 0, 0, 2]),
        choice_alloc_min_each=torch.zeros(4, dtype=torch.long),
        choice_alloc_max_each=torch.tensor([0, 0, 0, 2]),
        choice_alloc_allow_unused=torch.zeros(4, dtype=torch.bool),
    )
    rows = slice(start, stop)
    public = replace(public, **{column.name: getattr(public, column.name)[rows] for column in fields(public)})
    privileged = replace(
        privileged, **{column.name: getattr(privileged, column.name)[rows] for column in fields(privileged)}
    )

    pointer_rows = ((choices[rows] == ChoiceSchemaKind.SET) | (choices[rows] == ChoiceSchemaKind.ORDERED)).nonzero()[
        :, 0
    ]
    pointer = None
    if pointer_rows.numel():
        candidates = torch.zeros((len(pointer_rows), 2, MAX_CANDIDATES), dtype=torch.bool)
        candidates[:, 0, :6] = True
        pointer = PointerDecisions(
            rows=pointer_rows,
            selected=torch.ones((len(pointer_rows), 1), dtype=torch.long),
            next_mask=candidates,
            can_stop=torch.tensor([[False, True]]).expand(len(pointer_rows), -1),
            is_ordered=choices[rows][pointer_rows] == ChoiceSchemaKind.ORDERED,
        )
    allocate_rows = (choices[rows] == ChoiceSchemaKind.ALLOCATE).nonzero()[:, 0]
    allocate = None
    if allocate_rows.numel():
        target = torch.zeros((len(allocate_rows), MAX_CANDIDATES), dtype=torch.long)
        target[:, :2] = 1
        allocate = AllocateDecisions(
            rows=allocate_rows,
            target_allocations=target,
            budget=public.choice_budget[allocate_rows],
            min_each=public.choice_alloc_min_each[allocate_rows],
            max_each=public.choice_alloc_max_each[allocate_rows],
            allow_unused=public.choice_alloc_allow_unused[allocate_rows],
        )

    config = ModelConfig(d_model=8, nhead=1, num_layers=1, d_ff=16, cand_layers=1, priv_layers=1, card_proj_dim=4)
    torch.manual_seed(410)
    bundle = TrainingBundle(config, load_aligned_card_features([str(i) for i in range(64)]), device=device)
    bundle.broadcast_parameters()
    reg_net = deepcopy(bundle.policy_net)
    loss_mask = torch.tensor([[True, True, True, True], [True, False, True, True]])
    outcome_mask = torch.tensor([[True, False, False, False], [True, False, False, False]])
    aux = torch.zeros((2, 4, 3))
    aux[0, 0] = torch.tensor([0.5, 1.0, 0.0])
    aux[1, 2, 2] = 1
    aux_mask = torch.zeros_like(aux, dtype=torch.bool)
    aux_mask[0, 0] = True
    aux_mask[1, 2, 1:] = True
    completed_labels = {}
    if start <= 3 < stop:
        completed_row = slice(3 - start, 4 - start)
        completed_labels = {
            "completed_pub": replace(
                public, **{column.name: getattr(public, column.name)[completed_row] for column in fields(public)}
            ),
            "completed_outcomes": torch.tensor([0.5]),
            "completed_outcome_mask": torch.tensor([True]),
            "completed_aux_target": torch.tensor([[-0.5, 0.0, 1.0]]),
            "completed_aux_mask": torch.tensor([[True, False, True]]),
        }
    loss = bundle.stage2_rnad_step(
        traj_pub=[public, public],
        traj_priv=[privileged, privileged],
        actions=torch.tensor([[2, 0, 0, 0], [3, 0, 0, 0]])[:, rows],
        behavior_logp=torch.full((2, stop - start), -1.8),
        raw_rewards=torch.tensor([[0.0] * 4, [1.0, -1.0, 1.0, -1.0]])[:, rows],
        dones=torch.tensor([[False] * 4, [True] * 4])[:, rows],
        terminal_outcomes=torch.tensor([[0.0] * 4, [1.0, 0.0, 1.0, 0.0]])[:, rows],
        reg_net=reg_net,
        rnad_cfg=RNaDConfig(z_loss_weight=0.01, logit_l2_weight=0.03),
        use_amp=False,
        acting_seats=torch.tensor([[0] * 4, [1] * 4])[:, rows],
        loss_mask=loss_mask[:, rows],
        actor_mask=torch.tensor([[True, True, False, True], [False, False, True, True]])[:, rows],
        terminal_outcome_mask=outcome_mask[:, rows],
        aux_tempo_target=aux[:, rows],
        aux_tempo_mask=aux_mask[:, rows],
        pointer_decisions=[pointer, pointer],
        allocate_decisions=[allocate, allocate],
        learner_chunk_steps=1,
        **completed_labels,
    )
    assert torch.isfinite(loss.total).all()
    bundle.assert_rank_consistency(reg_net)
    return {
        f"{prefix}.{name}": param.grad.detach().clone()
        for prefix, net in (("policy", bundle.policy_net), ("critic", bundle.priv_critic))
        for name, param in net.named_parameters()
        if param.grad is not None
    }


def _sparse_rnad_worker(rank: int, directory: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo",
        store=dist.FileStore(str(directory / "sparse_store"), 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    try:
        gradients = _run_sparse_rnad_update(rank * 2, (rank + 1) * 2)
        torch.save(gradients, directory / f"rank-{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="缺少 Gloo 后端")
def test_sparse_rnad_gradients_match_single_global_batch(tmp_path: Path) -> None:
    """比较两个 rank 的不均匀监督梯度和等价单进程全局批次"""
    mp.spawn(_sparse_rnad_worker, args=(tmp_path,), nprocs=2, join=True)
    ref = _run_sparse_rnad_update(0, 4)
    rank0 = torch.load(tmp_path / "rank-0.pt", weights_only=True)
    rank1 = torch.load(tmp_path / "rank-1.pt", weights_only=True)
    assert rank0.keys() == rank1.keys() == ref.keys()
    for name, expected in ref.items():
        assert torch.equal(rank0[name], rank1[name]), name
        torch.testing.assert_close(
            rank0[name], expected, atol=2e-6, rtol=3e-4, msg=lambda msg, name=name: f"{name}: {msg}"
        )
    for prefix in (
        "option_head",
        "pointer_head",
        "allocate_head",
        "public_value_head",
        "belief_head",
        "aux_tempo_head",
    ):
        assert any(grad.count_nonzero() for name, grad in ref.items() if name.startswith(f"policy.{prefix}."))


def test_stage2_rollout_uses_pre_step_seats_and_masks_only_frozen_opponents(monkeypatch: pytest.MonkeyPatch) -> None:
    """沿生产采样路径验证行为策略路由、两席自博弈梯度和跨席回报"""
    pytest.importorskip("_tcg_ai_bridge")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    stage2 = importlib.import_module("train_stage2_rnad")
    device = torch.device("cpu")
    public, privileged = _make_synthetic_batch(4, device)
    public.global_feat[:, 0] = 4 / 40
    public.choice_alloc_min_each = torch.zeros(4, dtype=torch.long)
    public.choice_alloc_max_each = torch.zeros(4, dtype=torch.long)
    public.choice_alloc_allow_unused = torch.zeros(4, dtype=torch.bool)
    public_raw = {column.name: getattr(public, column.name).numpy() for column in fields(public)}
    privileged_raw = {column.name: getattr(privileged, column.name).numpy() for column in fields(privileged)}
    seats = ([0, 0, 0, 1], [1, 1, 1, 0], [0, 0, 0, 0])

    class _Pool:
        step_index = 0

        def reset_slots(self, _updates) -> None:
            pass

        def observe_public(self):
            return {**public_raw, "acting_seat": np.asarray(seats[self.step_index], dtype=np.uint8)}

        def observe_privileged(self):
            return privileged_raw

        def describe_public_slot(self, _slot):
            return '{"turn":4}'

        def step(self, actions):
            assert len(actions) == 4
            self.step_index += 1
            done = np.array([False, self.step_index == 2, False, False])
            reward0 = -done.astype(np.float32)
            return {
                "done": done,
                "reward_seat_0": reward0,
                "reward_seat_1": -reward0,
                "total_decisions": np.full(4, self.step_index, dtype=np.uint32),
                "errors": [None] * 4,
            }

    calls = []

    class _Policy:
        def __init__(self, action: int) -> None:
            self.action = action
            self.device = device
            self.net = nn.Identity()

        def select_batch_actions(self, obs, *, slot_ids, action_trace, **_kwargs):
            calls.append((self.action, slot_ids))
            action_trace.extend([None] * obs.batch_size)
            return [("option", self.action)] * obs.batch_size, torch.zeros(obs.batch_size), torch.zeros(obs.batch_size)

    learner = _Policy(0)
    opponents = {"rnad_u000001": _Policy(1), "exploiter_u000001": _Policy(2), "main": _Policy(3)}
    matches = iter(
        stage2._Match(name, main_seat)
        for name, main_seat in [
            ("self", 0),
            ("rnad_u000001", 0),
            ("exploiter_u000001", 1),
            ("main", 0),
            ("self", 0),
        ]
    )
    rollout = stage2._Rollout(_Pool(), 4, 1, random.Random(5), 10, lambda: next(matches))
    batch, results, _ = rollout.collect(2, learner, lambda match: opponents[match.opponent_id], temperature=1.0)
    assert batch["acting_seats"].dtype == torch.long
    assert batch["acting_seats"].tolist() == [seats[0], seats[1]]
    assert batch["actor_mask"].tolist() == [[True, True, False, False], [True, False, True, True]]
    assert calls == [(0, [0, 1]), (2, [2]), (3, [3]), (0, [0, 2, 3]), (1, [1])]
    assert batch["actions"].tolist() == [[0, 0, 2, 3], [0, 1, 0, 0]]
    assert results == [("rnad_u000001", 0.0)]

    logp = batch["behavior_logp"]
    targets, _ = compute_vtrace_targets(
        logp,
        logp,
        batch["raw_rewards"],
        torch.zeros_like(logp),
        batch["dones"],
        acting_seats=batch["acting_seats"],
        loss_mask=batch["loss_mask"],
    )
    assert targets[:, 1].tolist() == [-1.0, 1.0]


class _StopAfterCheckpoint(Exception):
    """在断奶阶段完成原子写入后中断测试训练"""


def test_stage2_resume_preserves_phase_counters_and_rng(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证生产 CLI 从断奶期恢复调度、League 和逐 rank 随机状态"""
    pytest.importorskip("_tcg_ai_bridge")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    stage2 = importlib.import_module("train_stage2_rnad")
    common_module = importlib.import_module("_common")
    device = torch.device("cpu")
    public, privileged = _make_synthetic_batch(2, device)
    public.global_feat.zero_()
    public.global_feat[:, 0] = 7 / 40
    public.choice_alloc_min_each = torch.zeros(2, dtype=torch.long)
    public.choice_alloc_max_each = torch.zeros(2, dtype=torch.long)
    public.choice_alloc_allow_unused = torch.zeros(2, dtype=torch.bool)
    public_raw = {
        field.name: tensor.numpy() for field in fields(public) if (tensor := getattr(public, field.name)) is not None
    }
    privileged_raw = {field.name: getattr(privileged, field.name).numpy() for field in fields(privileged)}
    card_ids = [f"fixture-card-{index}" for index in range(64)]
    structure = np.zeros((len(card_ids) + CARD_ID_OFFSET, CARD_STRUCT_DIM), dtype=np.float32)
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

        def card_struct_features(self):
            return structure

        def reset_slots(self, updates):
            reset_batches[-1].append(updates)
            reset_rng_states[-1].append(torch.get_rng_state())

        def observe_public(self):
            return public_raw

        def observe_public_slots(self, slot_ids):
            return {key: value[slot_ids] for key, value in public_raw.items()}

        def observe_privileged(self):
            return privileged_raw

        def describe_public_slot(self, _slot_id):
            return '{"turn":7}'

        def step(self, actions):
            assert len(actions) == 2
            return {
                "reward_seat_0": np.asarray([1.0, 0.0], dtype=np.float32),
                "reward_seat_1": np.asarray([-1.0, 0.0], dtype=np.float32),
                "done": np.asarray([True, True]),
                "errors": [None, "fixture engine error"],
                "total_decisions": np.asarray([227, 16], dtype=np.uint32),
            }

    monkeypatch.setattr(stage2.bridge, "RiftboundEnvPool", _Pool)
    config_path = tmp_path / "fixture.yaml"
    config_path.write_text(
        "name: test\nd_model: 16\nnhead: 2\nnum_layers: 1\nd_ff: 32\ncand_layers: 1\npriv_layers: 1\n"
        "card_proj_dim: 8\ncard_delta_dim: 4\n",
        encoding="utf-8",
    )
    config = ModelConfig.from_yaml(config_path)
    pack_path = tmp_path / "fixture.tcgpak"
    pack_path.write_bytes(b"fixture pack bytes for ABI check")
    embedding_path = tmp_path / "fixture.safetensors"
    save_file({"embeddings": torch.zeros((len(card_ids), 8))}, str(embedding_path))
    embedding_path.with_suffix(".json").write_text(json.dumps({"rows": card_ids}), encoding="utf-8")
    card_table = common_module.load_card_table(card_ids, embedding_path, struct_features=structure)
    metadata = common_module.make_artifact_metadata(config, card_table, pack_path, card_ids=card_ids)
    bundle = TrainingBundle(config, card_table, device=device)
    bc_path = tmp_path / "stage1.pt"
    stage2.save_checkpoint(bc_path, {"policy_net": bundle.policy_net.state_dict(), "abi_metadata": asdict(metadata)})
    checkpoint = tmp_path / "latest.pt"
    common = [
        "stage2",
        "--out-dir",
        str(tmp_path),
        "--model-config",
        str(config_path),
        "--pack-path",
        str(pack_path),
        "--emb-path",
        str(embedding_path),
        "--device",
        "cpu",
        "--num-envs",
        "2",
        "--unroll-steps",
        "1",
        "--snapshot-interval",
        "2",
        "--enable-league",
        "--exploiter-update-ratio",
        "0",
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
                "--min-lr-ratio",
                "1",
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
    rank_state = saved["ranks"][0]
    assert rank_state["global_games"] == rank_state["global_errors"] == 2
    assert saved["total_transitions"] == 4
    assert "league" in saved and saved["abi_metadata"] == asdict(metadata)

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
            "--lr",
            "0.00042",
            "--seed",
            "17",
        ],
    )
    stage2.main()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["update"] for row in rows] == [1, 2, 3, 4, 5]
    assert [row["phase"] for row in rows] == ["critic_warmup", "wean_bc", "wean_bc", "wean_bc", "rnad"]
    assert rows[0]["eta"] == 0.0
    assert [row["eta"] for row in rows[1:]] == pytest.approx([0.2, 0.1333, 0.0667, 0.2], abs=1e-4)
    assert [row["learning_rate"] for row in rows[2:]] == pytest.approx([0.00042] * 3)
    assert [row["completed_games"] for row in rows] == [1, 2, 3, 4, 5]
    assert [row["error_games"] for row in rows] == [1, 2, 3, 4, 5]
    assert [row["completed_public_rows"] for row in rows] == [1] * 5

    assert torch.equal(reset_rng_states[1][0], rank_state["rng"]["torch_rng"])
    assert [entry[3] for entry in reset_batches[1][0]] == list(
        range(rank_state["next_seed"], rank_state["next_seed"] + 2)
    )
    seeds = [entry[3] for run in reset_batches for batch in run for entry in batch]
    assert seeds == list(range(141, 155))

    final = torch.load(checkpoint, weights_only=True)
    assert final["update"] == 5
    final_rank = final["ranks"][0]
    assert final_rank["next_seed"] == 155
    assert final_rank["local_completed_games"] == final_rank["global_games"] == 5
    assert final_rank["local_error_games"] == final_rank["global_errors"] == 5
    assert final["total_transitions"] == 10
    assert final["base_lr"] == pytest.approx(0.00042)
    initial_snapshots = {snapshot["snapshot_id"] for snapshot in saved["league"]["snapshots"]}
    final_snapshots = {snapshot["snapshot_id"] for snapshot in final["league"]["snapshots"]}
    assert initial_snapshots and initial_snapshots <= final_snapshots
    assert final["scheduler"]["last_epoch"] == saved["scheduler"]["last_epoch"] + 3
    assert not list(tmp_path.glob("*.tmp"))


def test_stage2_real_v136_tiny_checkpoint_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """用真实规则包验证 V3-Tiny 续训、League 恢复与余弦曲线延长"""
    pytest.importorskip("_tcg_ai_bridge")
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    cli = importlib.import_module("_common")
    assets = (cli.DEFAULT_PACK_PATH, cli.DEFAULT_EMB_PATH, cli.DEFAULT_DECKS_DIR)
    if any(not path.exists() for path in assets):
        pytest.skip("缺少 v136 规则包、向量或赛事牌表")
    cmd = [
        sys.executable,
        str(scripts / "train_stage2_rnad.py"),
        "--out-dir",
        str(tmp_path),
        "--device",
        "cpu",
        "--num-envs",
        "2",
        "--unroll-steps",
        "3",
        "--snapshot-interval",
        "1",
        "--expose-mulligan",
    ]
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    checkpoint = tmp_path / "latest.pt"
    initial = ["--enable-league", "--exploiter-update-ratio", "1", "--exploiter-reset-interval", "1"]
    resumed = ["--resume", str(checkpoint), "--lr", "0.0003"]
    extended = ["--resume", str(checkpoint)]
    for update, extra in ((1, initial), (3, resumed), (5, extended)):
        completed = subprocess.run(
            [*cmd, "--total-updates", str(update), *extra],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        saved = torch.load(checkpoint, weights_only=True)
        assert saved["update"] == update
        assert saved["abi_metadata"]["feat_abi_version"] == "feat3"
        assert {snap["role"] for snap in saved["league"]["snapshots"]} == {"main", "exploiter"}
        assert saved["league"]["exploiter_generation"] == update
        scheduler = saved["scheduler"]
        assert scheduler["last_epoch"] == update
        assert scheduler["lr_lambdas"][0]["total_steps"] == update
        if update > 1:
            assert saved["base_lr"] == pytest.approx(0.0003)
            assert scheduler["lr_lambdas"][0]["decay_start"] == 1
            assert scheduler["_last_lr"] == pytest.approx([0.00003])
            assert saved["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.00003)

    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["update"] for row in rows] == [1, 2, 3, 4, 5]
    assert [row["learning_rate"] for row in rows[1:]] == pytest.approx(
        [0.0003, 0.0003 * 0.55, 0.0003 * 0.55, 0.0003 * (0.1 + 0.45 * (1 - 2**-0.5))]
    )
