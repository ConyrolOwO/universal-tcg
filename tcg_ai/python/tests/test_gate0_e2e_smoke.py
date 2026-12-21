"""Gate 0 零训练端到端串联门禁：V3-Tiny 四阶段脚本与跨产物 feat3 ABI 强拦截"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from test_bridge_e2e import DECKS_DIR, EMB_PATH, PACK_PATH

from tcg_ai.common.assets import CONFIG_DIR, REPO_ROOT
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import (
    FEAT_ABI_VERSION,
    ArtifactAbiMetadata,
    ModelConfig,
    compute_card_ids_sha256,
    compute_file_sha256,
    load_inference_safetensors,
    save_inference_safetensors,
)
from tcg_ai.common.models.graph_policy.network import TcgPolicyValueNet

MODEL_V3_TINY = CONFIG_DIR / "model_v3_tiny.yaml"


def _run_cli(script: str, args: list[str], *, timeout: int = 180) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", script, *args],
        cwd=REPO_ROOT,
        capture_output=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2"},
        check=False,
        timeout=timeout,
    )
    assert completed.returncode == 0, f"[{script}] failed:\n{completed.stdout}\n{completed.stderr}"


def test_cross_version_abi_rejection_across_npz_pt_and_inference_safetensors(tmp_path: Path) -> None:
    """验证 .npz / .pt / .inference.safetensors 任一产物跨版本或篡改哈希时均硬报错"""
    pytest.importorskip("_tcg_ai_bridge")
    import tcg_ai.common.cli.flat.train_stage1_bc as stage1
    import tcg_ai.common.cli.flat.train_stage3_exit as stage3
    import tcg_ai.common.cli.sampling as common

    pack_path = tmp_path / "fixture.tcgpak"
    pack_path.write_bytes(b"gate0 abi pack")
    card_ids = [f"card-{i}" for i in range(16)]
    table = load_aligned_card_features(card_ids)
    cfg = ModelConfig(d_model=16, nhead=2, num_layers=1, d_ff=32, card_proj_dim=8, card_delta_dim=4)
    abi = common.make_artifact_metadata(cfg, table, pack_path, card_ids=card_ids)
    net = TcgPolicyValueNet(cfg, table)

    # 1. .npz 分片 ABI 版本或规则包哈希不符 -> Stage 1 / Stage 3 硬报错
    bad_shard = tmp_path / "bad_shard.npz"
    np.savez_compressed(
        bad_shard,
        feat_abi_version="feat2",
        pack_sha256=abi.pack_sha256,
        card_ids_sha256=abi.card_ids_sha256,
        outcome=np.zeros(2, dtype=np.float32),
    )
    with pytest.raises(ValueError, match="feat_abi_version"):
        stage1._load_single_shard(bad_shard, abi)
    with pytest.raises(ValueError, match="feat_abi_version"):
        stage3._load_shard(bad_shard, abi)

    # 2. .pt 断点缺失或版本为 feat2 -> load_public_net_from_weights / load_warmstart_public_net 硬报错
    bad_pt = tmp_path / "feat2.pt"
    torch.save(
        {
            "abi_metadata": {**asdict(abi), "feat_abi_version": "feat2"},
            "policy_net": net.state_dict(),
        },
        bad_pt,
    )
    with pytest.raises(ValueError, match="feat3"):
        common.load_public_net_from_weights(cfg, table, bad_pt, torch.device("cpu"), expected_metadata=abi)
    with pytest.raises(ValueError, match="feat3"):
        common.load_warmstart_public_net(cfg, table, bad_pt, torch.device("cpu"), expected_metadata=abi)

    # 3. .inference.safetensors 无头、错版本或混入特权张量 -> 硬报错
    bare_st = tmp_path / "legacy.inference.safetensors"
    save_file(net.state_dict(), str(bare_st))
    with pytest.raises(ValueError, match="ABI"):
        load_inference_safetensors(bare_st, expected_metadata=abi)

    valid_st = tmp_path / "valid.inference.safetensors"
    save_inference_safetensors(valid_st, net, abi)
    tampered_abi = replace(abi, pack_sha256="0" * 64)
    with pytest.raises(ValueError, match="pack_sha256"):
        load_inference_safetensors(valid_st, expected_metadata=tampered_abi)


def test_v3_tiny_four_scripts_and_eval_arena_end_to_end_smoke(tmp_path: Path) -> None:
    """用真实 v136 规则包 + 1024d 卡文底座串联跑通 Stage 1 -> Stage 2 -> Stage 3 -> Arena"""
    bridge = pytest.importorskip("_tcg_ai_bridge")
    if not PACK_PATH.exists() or not DECKS_DIR.exists() or not EMB_PATH.exists():
        pytest.skip("缺少本地 v136 规则包、1024d 卡文底座或 36 套赛事牌表")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    asset_args = [
        "--pack-path",
        str(PACK_PATH),
        "--decks-dir",
        str(DECKS_DIR),
    ]
    model_args = [
        *asset_args,
        "--emb-path",
        str(EMB_PATH),
        "--model-config",
        str(MODEL_V3_TINY),
        "--device",
        device,
    ]

    # 1. Stage 1 洁净采集 -> 分片校验
    s1_shards = tmp_path / "s1_shards"
    _run_cli(
        "tcg_ai.common.cli.flat.collect_stage1",
        [
            *asset_args,
            "--out-dir",
            str(s1_shards),
            "--num-games",
            "4",
            "--num-envs",
            "2",
            "--shard-size",
            "1",
            "--seed",
            "101",
        ],
    )
    assert len(list(s1_shards.glob("shard_*.npz"))) >= 2

    # 2. Stage 1 BC 预热 -> 导出 stage1_bc.pt 与 stage1_bc.inference.safetensors
    s1_train = tmp_path / "s1_train"
    _run_cli(
        "tcg_ai.common.cli.flat.train_stage1_bc",
        [
            *model_args,
            "--data-dir",
            str(s1_shards),
            "--out-dir",
            str(s1_train),
            "--epochs",
            "1",
            "--batch-size",
            "32",
            "--val-ratio",
            "0.25",
            "--no-prefetch",
        ],
    )
    s1_pt = s1_train / "stage1_bc.pt"
    s1_infer = s1_train / "stage1_bc.inference.safetensors"
    assert s1_pt.is_file() and s1_infer.is_file()

    # 3. Stage 2 R-NaD + 分角色 PFSP League（从 stage1_bc.pt 热启动）
    s2_train = tmp_path / "s2_train"
    _run_cli(
        "tcg_ai.common.cli.flat.train_stage2_rnad",
        [
            *model_args,
            "--init-checkpoint",
            str(s1_pt),
            "--out-dir",
            str(s2_train),
            "--total-updates",
            "2",
            "--num-envs",
            "2",
            "--unroll-steps",
            "3",
            "--snapshot-interval",
            "1",
            "--enable-league",
            "--exploiter-update-ratio",
            "1",
            "--exploiter-reset-interval",
            "1",
            "--z-loss-weight",
            "1e-4",
            "--seed",
            "202",
        ],
    )
    s2_pt = s2_train / "latest.pt"
    s2_infer = s2_train / "stage2_rnad.inference.safetensors"
    assert s2_pt.is_file() and s2_infer.is_file()

    # 4. Stage 3 ExIt 公开 MCTS 采集 -> 辅助搜索价值头保护蒸馏
    s3_shards = tmp_path / "s3_shards"
    _run_cli(
        "tcg_ai.common.cli.flat.collect_stage3_exit",
        [
            *model_args,
            "--weights",
            str(s2_infer),
            "--out-dir",
            str(s3_shards),
            "--num-games",
            "2",
            "--num-envs",
            "2",
            "--shard-size",
            "1",
            "--search-worlds",
            "1",
            "--search-sims",
            "2",
            "--search-deadline-ms",
            "300",
            "--seed",
            "303",
        ],
    )
    assert len(list(s3_shards.glob("shard_*.npz"))) == 2

    s3_train = tmp_path / "s3_train"
    _run_cli(
        "tcg_ai.common.cli.flat.train_stage3_exit",
        [
            *model_args,
            "--init-weights",
            str(s2_pt),
            "--data-dir",
            str(s3_shards),
            "--out-dir",
            str(s3_train),
            "--epochs",
            "1",
            "--batch-size",
            "32",
            "--search-value-mode",
            "aux_head",
            "--no-prefetch",
        ],
    )
    s3_infer = s3_train / "exit_gen.inference.safetensors"
    assert s3_infer.is_file()

    # 校验最终产物 ABI 头严格一致且无任何训练头残余
    pool = bridge.RiftboundEnvPool(str(PACK_PATH), str(DECKS_DIR), 1, enable_privileged=False)
    table = load_aligned_card_features(
        pool.card_ids(),
        safetensors_path=EMB_PATH,
        struct_features=pool.card_struct_features(),
    )
    cfg = ModelConfig.from_yaml(MODEL_V3_TINY).for_inference()
    assert table.embedding_sha256 is not None
    expected_abi = ArtifactAbiMetadata(
        feat_abi_version=FEAT_ABI_VERSION,
        pack_sha256=compute_file_sha256(PACK_PATH),
        card_ids_sha256=compute_card_ids_sha256(pool.card_ids()),
        embedding_sha256=table.embedding_sha256,
        model_config_json=cfg.to_canonical_json(),
    )
    final_tensors = load_inference_safetensors(s3_infer, expected_metadata=expected_abi)
    assert not any(k.startswith(("priv", "aux_search_value_head")) for k in final_tensors)

    # 5. eval_arena.py 镜像评测（纯网 vs tactical，以及 neural-v3-fast 搜索 vs 纯网）
    arena_fast = tmp_path / "arena_fast.json"
    _run_cli(
        "tcg_ai.common.cli.flat.eval_arena",
        [
            *model_args,
            "--weights",
            str(s3_infer),
            "--opponent",
            "tactical",
            "--num-pairs",
            "1",
            "--num-envs",
            "2",
            "--greedy",
            "--out-json",
            str(arena_fast),
        ],
    )
    fast_report = json.loads(arena_fast.read_text(encoding="utf-8"))
    assert fast_report["error_games"] == 0 and fast_report["valid_games"] == 2

    arena_mcts = tmp_path / "arena_mcts.json"
    _run_cli(
        "tcg_ai.common.cli.flat.eval_arena",
        [
            *model_args,
            "--weights",
            str(s3_infer),
            "--opponent",
            str(s2_infer),
            "--search-budget",
            "neural-v3-fast",
            "--opponent-search-budget",
            "none",
            "--search-worlds",
            "1",
            "--search-sims",
            "2",
            "--search-deadline-ms",
            "150",
            "--num-pairs",
            "1",
            "--num-envs",
            "2",
            "--greedy",
            "--out-json",
            str(arena_mcts),
        ],
    )
    mcts_report = json.loads(arena_mcts.read_text(encoding="utf-8"))
    assert mcts_report["error_games"] == 0 and mcts_report["valid_games"] == 2
    assert mcts_report["searched_decisions"] > 0
