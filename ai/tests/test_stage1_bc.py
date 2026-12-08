"""验证 feat3 洁净采集、四形态行为克隆与原子续训"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from test_model_heads import _make_synthetic_batch

from tcg_ai.contracts import (
    FEAT_ABI_VERSION,
    MAX_CANDIDATES,
    ArtifactAbiMetadata,
    ChoiceSchemaKind,
    ModelConfig,
    TerminalStatus,
    compute_card_ids_sha256,
    compute_file_sha256,
    load_inference_safetensors,
)
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.training.tempo import backfill_aux_tempo, classify_terminal, terminal_outcomes


def _load_stage1_module(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("train_stage1_bc")


def _synthetic_columns(n_rows: int, *, all_schemas: bool = False) -> dict[str, np.ndarray]:
    common = importlib.import_module("_common")
    pub, priv = _make_synthetic_batch(n_rows, torch.device("cpu"))
    arrays: dict[str, np.ndarray] = {}
    for field in fields(pub):
        val = getattr(pub, field.name)
        if val is not None:
            arrays[field.name] = val.numpy()
    for field in fields(priv):
        arrays[field.name] = getattr(priv, field.name).numpy()
    arrays["teacher_action"] = np.zeros(n_rows, dtype=np.int16)
    arrays["outcome"] = np.ones(n_rows, dtype=np.float32)
    arrays["outcome_valid"] = np.ones(n_rows, dtype=bool)
    arrays["terminal_status"] = np.full(n_rows, TerminalStatus.DECISIVE, dtype=np.uint8)
    arrays["is_random_explore"] = np.zeros(n_rows, dtype=bool)
    arrays["aux_tempo_target"] = np.zeros((n_rows, 3), dtype=np.float32)
    arrays["aux_tempo_mask"] = np.ones((n_rows, 3), dtype=bool)
    for key in ("choice_alloc_min_each", "choice_alloc_max_each"):
        arrays[key] = np.zeros(n_rows, dtype=np.int32)
    arrays["choice_alloc_allow_unused"] = np.zeros(n_rows, dtype=bool)
    teacher_policy = np.zeros((n_rows, MAX_CANDIDATES), dtype=np.float32)
    teacher_policy[:, 0] = 0.75
    teacher_policy[:, 2] = 0.25
    traces = [None] * n_rows
    allocations = [("option", 0)] * n_rows
    if all_schemas:
        assert n_rows == 5
        schema = arrays["choice_schema_kind"]
        schema[1:4] = (ChoiceSchemaKind.SET, ChoiceSchemaKind.ORDERED, ChoiceSchemaKind.ALLOCATE)
        traces[1] = ((0,), (arrays["cand_mask"][1], np.zeros(MAX_CANDIDATES, dtype=bool)), (False, True))
        after_first = arrays["cand_mask"][2].copy()
        after_first[3] = False
        traces[2] = (
            (3, 1),
            (arrays["cand_mask"][2], after_first, np.zeros(MAX_CANDIDATES, dtype=bool)),
            (False, False, True),
        )
        arrays["choice_max_items"][2] = 2
        allocations[3] = ("allocate", [(0, 1), (1, 2)])
        arrays["choice_budget"][3] = arrays["choice_alloc_max_each"][3] = 3
        arrays["teacher_action"][1:4] = -1
        teacher_policy[1:4] = 0.0
        arrays["is_random_explore"][4] = True
        arrays["outcome"][1] = 0.5
        arrays["terminal_status"][1] = TerminalStatus.RULE_DRAW
        arrays["outcome"][4] = 0.0
        arrays["outcome_valid"][4] = False
        arrays["terminal_status"][4] = TerminalStatus.DECISION_CAP
        arrays["aux_tempo_mask"][4] = False
    arrays["teacher_policy"] = teacher_policy
    arrays["teacher_alloc_target"] = common.pack_allocate_actions(allocations)
    arrays.update(common.pack_pointer_traces(traces, arrays["choice_schema_kind"] == ChoiceSchemaKind.ORDERED))
    return arrays


def _write_synthetic_shard(stage1, path: Path, n_rows: int, abi: ArtifactAbiMetadata) -> None:
    arrays = _synthetic_columns(n_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays, **{name: getattr(abi, name) for name in stage1.SHARD_ABI_KEYS})


def test_discover_shards_balances_workers_and_ablation_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """确认多并行 worker 目录按分片号均衡交错采样，且 --ablation 默认 108 片与每 1000 步保存"""
    stage1 = _load_stage1_module(monkeypatch)
    for worker_idx in range(6):
        for shard_idx in range(25):
            shard = tmp_path / f"worker_{worker_idx}" / f"shard_{shard_idx:04d}.npz"
            shard.parent.mkdir(parents=True, exist_ok=True)
            shard.write_bytes(b"")

    selected = stage1._discover_shards(tmp_path, max_shards=stage1.ABLATION_MAX_SHARDS)
    assert len(selected) == 108
    per_worker = {f"worker_{i}": 0 for i in range(6)}
    for path in selected:
        per_worker[path.parent.name] += 1
    assert all(count == 18 for count in per_worker.values())

    monkeypatch.setattr(sys, "argv", ["bc", "--data-dir", str(tmp_path), "--out-dir", str(tmp_path), "--ablation"])
    args = stage1.parse_args()
    assert stage1._resolve_run_options(args) == (108, 1000, True)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bc",
            "--data-dir",
            str(tmp_path),
            "--out-dir",
            str(tmp_path),
            "--ablation",
            "--max-shards",
            "60",
            "--checkpoint-every-steps",
            "0",
            "--no-prefetch",
        ],
    )
    override_args = stage1.parse_args()
    assert stage1._resolve_run_options(override_args) == (60, 0, False)


def test_prefetched_groups_match_sync_loading_and_mid_epoch_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """确认双缓冲后台预取与同步加载权重逐位一致，且中途按步断点原子落盘纯净推理权重"""
    pytest.importorskip("_tcg_ai_bridge")
    stage1 = _load_stage1_module(monkeypatch)

    card_ids = [f"fixture-card-{i}" for i in range(64)]
    pack = tmp_path / "fixture.tcgpak"
    pack.write_bytes(b"stage1")
    emb = tmp_path / "fixture.safetensors"
    save_file({"embeddings": torch.zeros(64, 8)}, str(emb))
    emb.with_suffix(".json").write_text(json.dumps({"rows": card_ids}), encoding="utf-8")
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(
        "name: test\nd_model: 16\nnhead: 2\nnum_layers: 1\nd_ff: 32\ncand_layers: 1\npriv_layers: 1\n"
        "card_proj_dim: 8\ncard_delta_dim: 4\ndropout: 0.1\n",
        encoding="utf-8",
    )
    abi = ArtifactAbiMetadata(
        FEAT_ABI_VERSION,
        compute_file_sha256(pack),
        compute_card_ids_sha256(card_ids),
        compute_file_sha256(emb),
        ModelConfig.from_yaml(cfg_path).to_canonical_json(),
    )
    data_dir = tmp_path / "shards"
    shard_paths: list[Path] = []
    for idx in range(9):
        path = data_dir / f"worker_{idx % 3}" / f"shard_{idx // 3:04d}.npz"
        _write_synthetic_shard(stage1, path, n_rows=2, abi=abi)
        shard_paths.append(path)

    discovered = stage1._discover_shards(data_dir)
    entries = [(path, None) for path in discovered[:8]]
    groups = [np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])]
    sync_out = list(stage1._iter_prefetched_groups(entries, groups, abi, enabled=False))
    pref_out = list(stage1._iter_prefetched_groups(entries, groups, abi, enabled=True))
    assert len(sync_out) == len(pref_out) == 2
    for (_, s_shards, s_sizes), (_, p_shards, p_sizes) in zip(sync_out, pref_out, strict=True):
        assert np.array_equal(s_sizes, p_sizes)
        for sa, pa in zip(s_shards, p_shards, strict=True):
            assert sa.keys() == pa.keys()
            for key in sa:
                assert np.array_equal(sa[key], pa[key])

    class _Pool:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def card_ids(self) -> list[str]:
            return card_ids

        def card_struct_features(self) -> np.ndarray:
            return np.zeros((len(card_ids) + 2, 64), dtype=np.float32)

    monkeypatch.setattr(stage1.bridge, "RiftboundEnvPool", _Pool)

    out_pref = tmp_path / "out_pref"
    out_sync = tmp_path / "out_sync"
    out_resume = tmp_path / "out_resume"
    base_argv = [
        "bc",
        "--data-dir",
        str(data_dir),
        "--model-config",
        str(cfg_path),
        "--pack-path",
        str(pack),
        "--emb-path",
        str(emb),
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--shuffle-shards",
        "4",
        "--checkpoint-every-steps",
        "2",
        "--device",
        "cpu",
        "--seed",
        "77",
    ]

    monkeypatch.setattr(sys, "argv", [*base_argv, "--out-dir", str(out_pref)])
    stage1.main()

    monkeypatch.setattr(sys, "argv", [*base_argv, "--out-dir", str(out_sync), "--no-prefetch"])
    stage1.main()

    mid_ckpt = out_pref / "stage1_bc_step000002.pt"
    mid_infer = out_pref / "stage1_bc_step000002.inference.safetensors"
    assert mid_ckpt.exists() and mid_infer.exists()
    assert not list(out_pref.glob("*.tmp"))

    saved_mid = torch.load(mid_ckpt, map_location="cpu", weights_only=True)
    assert saved_mid["step"] == 2
    assert saved_mid["epoch"] == 1
    assert saved_mid["epoch_step"] == 2 and not saved_mid["epoch_complete"]
    assert saved_mid["shuffle_seed"] == 77
    assert saved_mid["abi_metadata"] == asdict(abi)
    assert saved_mid["scheduler"]["last_epoch"] == 2
    infer_tensors = load_inference_safetensors(mid_infer, expected_metadata=abi)
    assert not any("priv" in name for name in infer_tensors)

    monkeypatch.setattr(
        sys, "argv", [*base_argv, "--out-dir", str(out_resume), "--resume", str(mid_ckpt), "--seed", "121"]
    )
    stage1.main()
    pref_final = load_file(str(out_pref / "stage1_bc.inference.safetensors"))
    sync_final = load_file(str(out_sync / "stage1_bc.inference.safetensors"))
    resume_final = load_file(str(out_resume / "stage1_bc.inference.safetensors"))
    assert pref_final.keys() == sync_final.keys() == resume_final.keys()
    for name in pref_final:
        assert torch.equal(pref_final[name], sync_final[name])
        assert torch.equal(pref_final[name], resume_final[name])

    summary = json.loads((out_pref / "summary.json").read_text(encoding="utf-8"))
    assert summary["prefetch"] is True
    assert summary["checkpoint_every_steps"] == 2
    assert summary["total_steps"] == 4


def test_stage1_four_action_heads_with_soft_exploration_and_masked_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证四形态都有策略梯度且无效终局标签不参加 BCE 或回报回归"""
    stage1 = _load_stage1_module(monkeypatch)
    arrays = _synthetic_columns(5, all_schemas=True)
    device = torch.device("cpu")
    cfg = ModelConfig(d_model=16, nhead=2, num_layers=1, d_ff=32, cand_layers=1, priv_layers=1, card_proj_dim=8)
    cards = load_aligned_card_features([f"card-{i}" for i in range(64)])
    indices = np.arange(5)
    pub, priv, actions, outcomes = stage1.build_batches_from_arrays(arrays, indices, device)
    kwargs = {
        "pointer_decisions": stage1.build_pointer_decisions(arrays, indices, device),
        "allocate_decisions": stage1.build_allocate_decisions(arrays, indices, device),
        **{
            key: torch.from_numpy(arrays[key])
            for key in ("teacher_policy", "is_random_explore", "outcome_valid", "aux_tempo_target", "aux_tempo_mask")
        },
        "skip_random_explore": True,
        "use_amp": False,
    }
    torch.manual_seed(61)
    bundle = stage1.TrainingBundle(cfg, cards, device, lr=3e-4)
    before_pub = bundle.policy_net(pub).public_value_logit.detach()
    loss = bundle.stage1_bc_step(pub, priv, actions, outcomes, **kwargs)
    valid = kwargs["outcome_valid"]
    assert torch.allclose(
        loss.pub_value, torch.nn.functional.binary_cross_entropy_with_logits(before_pub[valid], outcomes[valid])
    )
    net = bundle.policy_net
    assert net.option_head[0].weight.grad.abs().sum() > 0
    assert (net.pointer_head.ordered_embed.weight.grad.abs().sum(-1) > 0).all()
    assert net.allocate_head.scorer[0].weight.grad.abs().sum() > 0
    assert (net.aux_tempo_head[-1].weight.grad.abs().sum(-1) > 0).all()

    torch.manual_seed(61)
    same = stage1.TrainingBundle(cfg, cards, device, lr=3e-4)
    changed = outcomes.clone()
    changed[~valid] = 1.0
    changed_teacher = kwargs["teacher_policy"].clone()
    changed_teacher[-1] = torch.roll(changed_teacher[-1], 1)
    ignored = same.stage1_bc_step(pub, priv, actions, changed, **{**kwargs, "teacher_policy": changed_teacher})
    assert torch.equal(loss.pub_value, ignored.pub_value)
    assert torch.equal(loss.priv_value, ignored.priv_value)
    assert torch.equal(loss.policy, ignored.policy)


def test_stage1_public_tempo_boundaries_and_terminal_status_masks() -> None:
    """由公开回合与比分重建双席位 Hold 净分和终局威胁掩码"""
    turns = np.asarray([0, 1, 1, 2, 2, 3, 4, 4], dtype=np.float32)
    seat = np.asarray([0, 0, 1, 1, 0, 0, 1, 0])
    seat0_points = np.asarray([0, 0, 1, 1, 3, 5, 5, 6])
    seat1_points = np.asarray([0, 0, 0, 2, 2, 2, 3, 3])
    feat = np.zeros((len(seat), 6), dtype=np.float32)
    feat[:, 0] = turns / 40
    feat[:, 4] = np.where(seat == 0, seat0_points, seat1_points) / 8
    feat[:, 5] = np.where(seat == 0, seat1_points, seat0_points) / 8
    target, mask = backfill_aux_tempo(feat, seat, TerminalStatus.DECISIVE, 1, 4)
    np.testing.assert_array_equal(mask[:, 0], [False, True, True, True, True, False, False, False])
    np.testing.assert_allclose(target[:, 0], [0, 0, 0, -1 / 3, 1 / 3, 0, 0, 0])
    np.testing.assert_array_equal(mask[:, 1], turns >= 1)
    np.testing.assert_array_equal(mask[:, 2], turns >= 1)
    np.testing.assert_array_equal(target[:, 1], (turns >= 2) & (seat == 1))
    np.testing.assert_array_equal(target[:, 2], (turns >= 2) & (seat == 0))
    draw_t, draw_m = backfill_aux_tempo(feat, seat, TerminalStatus.RULE_DRAW, None, 4)
    assert not draw_t[:, 1:].any() and np.array_equal(draw_m[:, 1:], mask[:, 1:])
    for error, count, status in (
        (None, 100, TerminalStatus.RULE_DRAW),
        (None, 1024, TerminalStatus.DECISION_CAP),
        ("engine", 1, TerminalStatus.ENGINE_ERROR),
    ):
        assert classify_terminal(True, error, 0.0, 0.0, count) == (status, None)
        outcome, valid = terminal_outcomes(seat, status, None)
        assert (outcome == (0.5 if status == TerminalStatus.RULE_DRAW else 0.0)).all()
        assert (valid == (status == TerminalStatus.RULE_DRAW)).all()
        if not valid.any():
            assert not backfill_aux_tempo(feat, seat, status, None, 4)[1].any()


def test_stage1_rejects_legacy_and_mismatched_shard_abi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """在读取监督列前拒绝 feat2、异包与异卡表元数据"""
    stage1 = _load_stage1_module(monkeypatch)
    cfg = ModelConfig()
    abi = ArtifactAbiMetadata(FEAT_ABI_VERSION, "pack", "ids", "embedding", cfg.to_canonical_json())
    path = tmp_path / "shard_0000.npz"
    _write_synthetic_shard(stage1, path, 2, abi)
    assert stage1._load_single_shard(path, abi)["teacher_policy"].dtype == np.float32
    for fields_changed in (
        {"feat_abi_version": "feat2"},
        {"pack_sha256": "another-pack"},
        {"card_ids_sha256": "other-cards"},
    ):
        np.savez(path, **{**asdict(abi), **fields_changed})
        with pytest.raises(ValueError, match=next(iter(fields_changed))):
            stage1._load_single_shard(path, abi)


def test_stage1_real_v136_collect_train_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """用真实 v136 桥与 V3-Tiny 采集、训练、严格读取部署产物并续训"""
    pytest.importorskip("_tcg_ai_bridge")
    stage1 = _load_stage1_module(monkeypatch)
    if not stage1.DEFAULT_PACK_PATH.is_file() or not stage1.DEFAULT_EMB_PATH.is_file():
        pytest.skip("需要 v136 规则包和 BGE-M3 卡文向量")
    scripts = stage1.AI_ROOT / "scripts"
    data = tmp_path / "collected"
    out = tmp_path / "trained"

    def run(script: str, *arguments: str) -> None:
        env = {
            **os.environ,
            "PYTHONUTF8": "1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "RAYON_NUM_THREADS": "2",
        }
        result = subprocess.run(
            [sys.executable, str(scripts / script), *arguments],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=180,
        )
        assert result.returncode == 0, result.stdout + "\n" + result.stderr

    run(
        "collect_stage1.py",
        "--out-dir",
        str(data),
        "--num-games",
        "2",
        "--num-envs",
        "2",
        "--shard-size",
        "1",
        "--expose-mulligan",
        "--seed",
        "102",
    )
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed_games"] == 2 and manifest["dropped_error_games"] == 0
    assert manifest["option_samples"] > 0 and manifest["set_samples"] > 0
    assert manifest["feat_abi_version"] == FEAT_ABI_VERSION
    assert manifest["pack_sha256"] == compute_file_sha256(stage1.DEFAULT_PACK_PATH)
    for filename in manifest["shards"]:
        with np.load(data / filename, allow_pickle=False) as shard:
            for key in stage1.SHARD_ABI_KEYS:
                assert shard[key].item() == manifest[key]
            option = shard["choice_schema_kind"] == ChoiceSchemaKind.OPTION
            policy = shard["teacher_policy"]
            assert policy.dtype == np.float32
            np.testing.assert_allclose(policy[option].sum(axis=1), 1.0, atol=1e-6)
            assert not np.any(policy[~shard["cand_mask"]])
            assert not shard["aux_tempo_mask"][(shard["global_feat"][:, 0] == 0)].any()

    train_args = (
        "--data-dir",
        str(data),
        "--out-dir",
        str(out),
        "--device",
        "cpu",
        "--batch-size",
        "64",
        "--warmup-frac",
        "0.25",
        "--min-lr-ratio",
        "0.15",
    )
    run("train_stage1_bc.py", *train_args, "--epochs", "1")
    checkpoint = out / "stage1_bc.pt"
    initial = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert initial["step"] > 0 and initial["scheduler"]["last_epoch"] == initial["step"]
    assert initial["epoch"] == 1 and initial["epoch_complete"]
    abi = ArtifactAbiMetadata(**initial["abi_metadata"])
    assert load_inference_safetensors(out / "stage1_bc.inference.safetensors", expected_metadata=abi)
    run("train_stage1_bc.py", *train_args, "--epochs", "2", "--resume", str(checkpoint))
    resumed = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert resumed["step"] == initial["step"] * 2 and resumed["epoch"] == 2
    assert resumed["scheduler"]["last_epoch"] == resumed["step"]
    assert resumed["optimizer"]["param_groups"][0]["lr"] == pytest.approx(3e-4 * 0.15)
