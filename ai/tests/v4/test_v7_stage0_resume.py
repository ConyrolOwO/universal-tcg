"""V7 阶段 0 的 Stage 2 完整断点与跨进程数续训回归。"""

from __future__ import annotations

import sys
import time
from datetime import timedelta
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _trainer():
    with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts/v4"), *sys.path]):
        return import_module("train_v4_stage2_rnad")


def _check_step(saved, model, reg_net, critic, optimizer, rollout, **kwargs):
    assert kwargs["pub_vtrace_weight"] == 0.5
    assert kwargs["pub_value_smoothing"] == 0.03
    for module, expected in (
        (model, saved["model"]),
        (reg_net, saved["reg_net"]),
        (critic, saved["critic"]),
    ):
        torch.testing.assert_close(module.state_dict(), expected, rtol=0, atol=0)
    # 续训入口先调度 LR 再进入 Learner，逐项核对参数顺序与全部 AdamW 动量。
    expected = saved["optimizer"]
    actual = optimizer.state_dict()
    assert actual["state"]
    assert [g["params"] for g in actual["param_groups"]] == [g["params"] for g in expected["param_groups"]]
    torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0)


def _run_segment(rank, world_size, root, name, pack_path, decks_dir):
    train = _trainer()
    source = root / "initial" / "latest.pt"
    saved = torch.load(source, map_location="cpu", weights_only=True, mmap=True) if name != "initial" else None
    argv = [
        train.__file__,
        "--out-dir",
        str(root / name),
        "--pack",
        pack_path,
        "--decks",
        decks_dir,
        "--device",
        "cpu",
        "--tier",
        "tiny" if saved is None else "auto",
        "--enable-league",
        "--num-envs",
        "2",
        "--unroll-steps",
        "1",
        "--learner-chunk-steps",
        "1",
        "--payment-version",
        "2",
        "--suppress-basic-runes",
        "--fold-equivalent-runes",
    ]
    if saved is None:
        argv += ["--total-updates", "2", "--reset-priv-critic", "--critic-warmup-updates", "1"]
    else:
        argv += ["--total-updates", "3", "--resume", str(source)]

    def _init(device):
        dist.init_process_group(
            backend="gloo",
            store=dist.FileStore(str(root / f"store-{name}"), world_size),
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=120),
        )
        return rank, rank, world_size, torch.device(device)

    collect = train._collect_unroll
    update = train.run_chunked_rnad_update
    first_rollout = True

    def _collect(*args, **kwargs):
        nonlocal first_rollout
        if saved is not None:
            assert kwargs["league"].state_dict() == saved["league"]
            assert saved["policy_version"] == 1
        rollout, stats = collect(*args, **kwargs)
        if saved is None and first_rollout:
            first_rollout = False
            # 补入各 rank 一次已知完局，核对跨进程联赛与计数恢复。
            stats["completed_games"] += 1
            stats["league_results_v2"].append((700 + rank, 0, "main_u000000", 1.0))
        return rollout, stats

    def _update(*args, **kwargs):
        if saved is not None:
            _check_step(saved, *args, **kwargs)
        return update(*args, **kwargs)

    with (
        patch.object(sys, "argv", argv),
        patch.object(train, "init_distributed", _init),
        patch.object(train, "_collect_unroll", _collect),
        patch.object(train, "run_chunked_rnad_update", _update),
    ):
        train.main()

    if rank == 0:
        result = torch.load(root / name / "latest.pt", map_location="cpu", weights_only=True, mmap=True)
        assert result["world_size"] == world_size
        assert "rank_pools" not in result
        assert result["pack_sha256"] == train._sha256_file(Path(pack_path))
        assert result["counters"] == {"completed_games": 3, "error_games": 0, "cap_games": 0}
        assert result["critic_warmup_until"] == 1
        if saved is not None:
            assert result["model_config"] == saved["model_config"]
            assert result["update"] == 3 and result["policy_version"] == 2
            assert result["league"]["snapshots"][:-1] == saved["league"]["snapshots"]
            for key in ("model", "critic"):
                assert any(not torch.equal(v, saved[key][k]) for k, v in result[key].items())
            assert max(s["step"].item() for s in result["optimizer"]["state"].values()) == 3


def _worker(rank, root, pack_path, decks_dir):
    torch.set_num_threads(1)
    _run_segment(rank, 3, root, "initial", pack_path, decks_dir)
    _run_segment(rank, 3, root, "same", pack_path, decks_dir)
    if rank < 2:
        _run_segment(rank, 2, root, "shrink", pack_path, decks_dir)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="缺少 CPU Gloo 后端")
def test_stage2_resume_three_to_three_and_two(tmp_path, pack_path, decks_dir, monkeypatch):
    """用三个 CPU 进程保存完整断点，分别在三进程与双进程下从同一断点推进一步"""
    monkeypatch.setenv("RAYON_NUM_THREADS", "1")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    workers = mp.spawn(_worker, args=(tmp_path, pack_path, decks_dir), nprocs=3, join=False)
    deadline = time.monotonic() + 360
    try:
        while not workers.join(timeout=5):
            if time.monotonic() >= deadline:
                pytest.fail("Stage 2 跨进程数恢复超时")
    finally:
        for process in workers.processes:
            if process.is_alive():
                process.kill()
            process.join(timeout=5)


def test_stage2_same_ids_require_matching_pack_and_embeddings():
    """同序卡号不能替代规则包与卡文校验，兼容未存包摘要的旧断点"""
    train = _trainer()
    assets = {"card_ids_sha256": "1" * 64, "embedding_sha256": "2" * 64}
    saved = {"feat_abi_version": "feat4", **assets}
    train._check_resume_assets(saved, assets, "3" * 64)
    saved["pack_sha256"] = "3" * 64
    with pytest.raises(ValueError, match="pack_sha256"):
        train._check_resume_assets(saved, assets, "4" * 64)
    with pytest.raises(ValueError, match="embedding_sha256"):
        train._check_resume_assets(saved, dict(assets, embedding_sha256="5" * 64), "3" * 64)
