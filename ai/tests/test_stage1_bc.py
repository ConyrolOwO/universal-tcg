"""验证 Stage 1 BC 多 worker 均衡分片裁剪、双缓冲预取与按步中途断点保存"""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file
from test_model_heads import _make_synthetic_batch


def _load_stage1_module(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("train_stage1_bc")


def _write_synthetic_shard(path: Path, n_rows: int, seed: int) -> None:
    torch.manual_seed(seed)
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
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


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

    data_dir = tmp_path / "shards"
    shard_paths: list[Path] = []
    for idx in range(9):
        path = data_dir / f"worker_{idx % 3}" / f"shard_{idx // 3:04d}.npz"
        _write_synthetic_shard(path, n_rows=2, seed=100 + idx)
        shard_paths.append(path)

    discovered = stage1._discover_shards(data_dir)
    entries = [(path, None) for path in discovered[:8]]
    groups = [np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])]
    sync_out = list(stage1._iter_prefetched_groups(entries, groups, enabled=False))
    pref_out = list(stage1._iter_prefetched_groups(entries, groups, enabled=True))
    assert len(sync_out) == len(pref_out) == 2
    for (_, s_shards, s_sizes), (_, p_shards, p_sizes) in zip(sync_out, pref_out, strict=True):
        assert np.array_equal(s_sizes, p_sizes)
        for sa, pa in zip(s_shards, p_shards, strict=True):
            assert sa.keys() == pa.keys()
            for key in sa:
                assert np.array_equal(sa[key], pa[key])

    card_ids = [f"fixture-card-{i}" for i in range(64)]

    class _Pool:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def card_ids(self) -> list[str]:
            return card_ids

    monkeypatch.setattr(stage1.bridge, "RiftboundEnvPool", _Pool)
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(
        "name: test\nd_model: 16\nnhead: 2\nnum_layers: 1\nd_ff: 32\ncand_layers: 1\npriv_layers: 1\n"
        "card_proj_dim: 8\ncard_delta_dim: 4\n",
        encoding="utf-8",
    )

    out_pref = tmp_path / "out_pref"
    out_sync = tmp_path / "out_sync"
    base_argv = [
        "bc",
        "--data-dir",
        str(data_dir),
        "--model-config",
        str(cfg_path),
        "--emb-path",
        str(tmp_path / "missing.safetensors"),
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
    infer_tensors = load_file(str(mid_infer))
    assert not any("priv" in name for name in infer_tensors)

    pref_final = load_file(str(out_pref / "stage1_bc.inference.safetensors"))
    sync_final = load_file(str(out_sync / "stage1_bc.inference.safetensors"))
    assert pref_final.keys() == sync_final.keys()
    for name in pref_final:
        assert torch.equal(pref_final[name], sync_final[name])

    summary = json.loads((out_pref / "summary.json").read_text(encoding="utf-8"))
    assert summary["prefetch"] is True
    assert summary["checkpoint_every_steps"] == 2
    assert summary["total_steps"] == 4
