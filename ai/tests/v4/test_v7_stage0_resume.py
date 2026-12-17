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


def _seed_pools(rank, record, reservoir, online_ap_pool):
    # 用真实开局帧构造一局已知结果，首轮即覆盖三层价值抽样与五桶全让过监督。
    game_id = 700 + rank
    reservoir.add_game(
        game_id,
        [record] * 9,
        outcomes=[1.0] * 9,
        predictions=[1.0, 1.0, 0.0] * 3,
        critical=[False, True, False] * 3,
        game_weight=rank + 1,
    )
    obs = _trainer().merge_frame_records_to_obs([record])
    for i in range(5):
        online_ap_pool.add(
            game_id=game_id,
            obs=obs,
            status=int(i < 3),
            opp_lethal=i < 2,
            own_lethal=i == 2,
            provably_lost_public=i == 1,
            score_swing=0.25 if i == 3 else 0.0,
            own_score=3 if i == 1 else 7,
            opp_score=7,
        )


def _check_step(saved, model, reg_net, critic, optimizer, rollout, **kwargs):
    assert kwargs["update"] == saved["update"] + 1
    assert kwargs["value_sample"] is not None and kwargs["all_pass_samples"]
    for module, expected in (
        (model, saved["model"]),
        (reg_net, saved["reg_net"]),
        (critic, saved["critic"]),
        (kwargs["all_pass_head"], saved["all_pass_aux"]["head"]),
    ):
        torch.testing.assert_close(module.state_dict(), expected, rtol=0, atol=0)
    # 续训入口先调度 LR 再进入 Learner，逐项核对参数顺序与全部 AdamW 动量。
    for opt, expected in (
        (optimizer, saved["optimizer"]),
        (kwargs["all_pass_optimizer"], saved["all_pass_aux"]["optimizer"]),
    ):
        actual = opt.state_dict()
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
        "--exploiter-update-ratio",
        "0",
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
        "--pub-value-mode",
        "hybrid",
        "--reservoir-eviction",
        "fifo",
        "--value-batch",
        "3",
        "--online-all-pass",
        "--online-all-pass-min-ready",
        "5",
        "--online-all-pass-neutral-keep",
        "1",
        "--all-pass-aux-weight",
        "0.25",
        "--all-pass-interval",
        "1",
        "--all-pass-batch",
        "5",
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

    def _collect(*args, **kwargs):
        reservoir, online = kwargs["reservoir"], kwargs["online_ap_pool"]
        if saved is not None:
            assert kwargs["league"].state_dict() == saved["league"]
            assert kwargs["policy_version"] == saved["policy_version"] == 1
            assert reservoir.active_mass() == pytest.approx(rank + 1)
            assert reservoir.counts.tolist() == [3, 3, 3]
            assert all(count >= 1 for count in online.counts().values())
            for bucket in online.buckets.values():
                assert any(sample.source_seed == 700 + rank for sample in bucket)
        rollout, stats = collect(*args, **kwargs)
        if saved is None and not reservoir.active_mass():
            _seed_pools(rank, rollout.steps[0][0], reservoir, online)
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
        assert result["world_size"] == len(result["rank_pools"]) == world_size
        assert result["pack_sha256"] == train._sha256_file(Path(pack_path))
        assert result["counters"] == {"completed_games": 3, "error_games": 0, "cap_games": 0}
        assert result["critic_warmup_until"] == 1
        if saved is not None:
            assert result["model_config"] == saved["model_config"]
            assert result["update"] == 3 and result["policy_version"] == 2
            assert result["league"]["snapshots"][:-1] == saved["league"]["snapshots"]
            for key in ("model", "critic"):
                assert any(not torch.equal(v, saved[key][k]) for k, v in result[key].items())
            for state in (result, result["all_pass_aux"]):
                steps = [s["step"].item() for s in state["optimizer"]["state"].values()]
                assert max(steps) == (3 if state is result else 2)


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


def test_stage2_legacy_and_misaligned_rank_pools(capsys):
    """旧断点明示空池恢复，新断点拒绝错步或错位分片"""
    train = _trainer()
    value = train.ValueReservoir()
    online = train.OnlineAllPassPool()
    assert train._restore_rank_pools({}, 0, value, online) == (value, online)
    assert "empty pools" in capsys.readouterr().out
    shards = train._gather_rank_pools(value, online, update=2, rank=0, world_size=1, group=None)
    ckpt = {"rank_pools": shards, "world_size": 1, "update": 3}
    with pytest.raises(ValueError, match="rank or update"):
        train._restore_rank_pools(ckpt, 0, value, online)
    ckpt.update(world_size=2, update=2, rank_pools=shards * 2)
    with pytest.raises(ValueError, match="rank or update"):
        train._restore_rank_pools(ckpt, 1, value, online)
