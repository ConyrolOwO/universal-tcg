"""Stage 1 生产化并发环境池、整局分片无损往返、跨卡包兼容加载与三脚本端到端验收测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.common.checkpoint.weights import (
    load_v4_inference_safetensors,
    load_v4_inference_safetensors_compat,
    save_v4_inference_safetensors,
)
from tcg_ai.common.feat4 import FEAT4_COLUMNS, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.contracts import CARD_ID_OFFSET, compute_card_ids_sha256
from tcg_ai.common.training import compute_v4_bc_loss, compute_v4_bc_loss_from_actions
from tcg_ai.common.training.rollout.shards import (
    load_v4_shard,
    merge_v4_shards,
    move_action_batch,
    move_world_batch,
    pack_minibatch_cpu,
    slice_v4_shard,
    split_tactical_batch,
    write_v4_shard,
)
from tcg_ai.common.training.rollout.trajectory import merge_observations, merge_paths, pack_paths


def test_feat4_pool_parallel_resilient_and_batch_primitives(ext, pack_path, decks_dir):
    """验证 reset_slots、active_actors、tactical_observe_and_decide、observe_and_legal_batch 与单槽错误隔离"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 10, known_to_viewer=True)
    assert len(pool.persona_names) == 4
    games = [(i, i % len(pool.deck_ids), (i + 1) % len(pool.deck_ids), 7000 + i) for i in range(10)]
    personas = [(i % 4, (i + 1) % 4) for i in range(10)]
    pool.reset_slots(games, slot_personas=personas)

    actors = pool.active_actors()
    assert actors["slot_ids"].tolist() == list(range(10))
    assert actors["winners"].tolist() == [-1] * 10
    assert set(actors["actors"].tolist()).issubset({0, 1})

    # 一遍并行采集 + 掩码，再验证所有动作合法且单槽非法动作不拖垮其他 9 个槽。
    tac = pool.tactical_observe_and_decide(temperature=0.85, epsilon=0.1, legacy=False, use_slot_personas=True)
    assert tac["errors"] == []
    assert tac["slot_ids"].tolist() == list(range(10))
    recs = split_tactical_batch(tac)
    assert len(recs) == 10

    # 故意给 slot 3 塞一条非法动作，其余 9 槽给合法教师动作，验证 step_resilient 只隔离 slot 3。
    bad_actions = [
        (
            slot,
            [[0, 31, 0, 0]]
            if slot == 3
            else (rec.step_path if rec.step_path is not None else rec.path_symbols).tolist(),
        )
        for slot, rec in recs
    ]
    winners, errors = pool.step_resilient(bad_actions)
    assert errors[3] is not None and winners[3] is None
    assert all(errors[i] is None for i in range(10) if i != 3)

    after = pool.active_actors()
    assert after["winners"][3] == -2
    assert 3 not in after["slot_ids"].tolist()

    # 单槽 reset_slots 仅恢复 slot 3，不影响其他槽。
    pool.reset_slots([(3, 2, 5, 9999)], slot_personas=[(1, 2)])
    repaired = pool.active_actors()
    assert repaired["winners"][3] == -1
    assert len(repaired["slot_ids"]) == 10

    # 批量合法动作枚举与强制步剥离。
    legal = pool.observe_and_legal_batch(list(range(10)), limit=4096)
    assert legal["errors"] == []
    seen = set(legal["forced_slots"].tolist()) | set(legal["model_slots"].tolist())
    assert seen == set(range(10))
    assert len(legal["forced_slots"]) + len(legal["model_slots"]) == 10


def test_v4_shard_roundtrip_exact_and_loss_parity(ext, pack_path, decks_dir, tmp_path):
    """验证多槽拆帧 → 软分布分片落盘 → 多分片合并与乱序重复切片严格等价于参考实现"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 4, known_to_viewer=True)
    pool.reset_slots([(i, i, (i + 2) % len(pool.deck_ids), 8100 + i) for i in range(4)])

    collected = []
    single_obs = []
    single_paths = []
    single_probs = []
    single_masks = []
    for _ in range(4):
        tac = pool.tactical_observe_and_decide(
            temperature=0.85, epsilon=0.10, legacy=False, use_slot_personas=True, max_teacher_paths=8
        )
        recs = split_tactical_batch(tac)
        for _slot, rec in recs:
            collected.append(rec)
            # 从同帧 FrameRecord 构造独立单帧字典作真值对照。
            obs1 = {
                "abi": "feat4",
                "frames": rec.frame[None, :].copy(),
                "bucket_counts": np.array([[rec.frame[6], 1]], dtype=np.uint64),
                "global": rec.global_row[None, :].copy(),
                "global_player": rec.global_player.copy(),
                "token_header": rec.token_header.copy(),
                "entity_dyn": rec.entity_dyn.copy(),
                "rel_bitmask_u16": rec.rel_bitmask_u16.copy(),
                "pages": rec.pages.copy(),
                "page_keys": rec.page_keys.copy(),
                **{k: v.copy() for k, v in rec.side_tables.items()},
            }
            single_obs.append(obs1)
            assert rec.path_lengths is not None and rec.teacher_probs is not None
            frame_paths = []
            cursor = 0
            for plen in rec.path_lengths.tolist():
                frame_paths.append(rec.path_symbols[cursor : cursor + int(plen)].tolist())
                cursor += int(plen)
            single_paths.append(frame_paths)
            single_probs.append(rec.teacher_probs.copy())
            m_offs = np.zeros(len(rec.mask_lengths) + 1, dtype=np.uint64)
            np.cumsum(rec.mask_lengths, out=m_offs[1:])
            single_masks.append({"symbols": rec.mask_symbols.copy(), "offsets": m_offs})
        pool.step_resilient(
            [(slot, (rec.step_path if rec.step_path is not None else rec.path_symbols).tolist()) for slot, rec in recs]
        )

    assert any(len(p) > 1 for p in single_paths), "expected multi-path soft teacher frames"
    outcomes = [float(i % 2) for i in range(len(collected))]
    game_ids = [100 + i // 4 for i in range(len(collected))]
    mid = len(collected) // 2
    p0 = write_v4_shard(
        tmp_path / "shard_0000.npz",
        collected[:mid],
        outcomes=outcomes[:mid],
        game_ids=game_ids[:mid],
        pack_sha256="1" * 64,
        card_ids_sha256="2" * 64,
    )
    p1 = write_v4_shard(
        tmp_path / "shard_0001.npz",
        collected[mid:],
        outcomes=outcomes[mid:],
        game_ids=game_ids[mid:],
        pack_sha256="1" * 64,
        card_ids_sha256="2" * 64,
    )
    shard = merge_v4_shards(
        [
            load_v4_shard(p0, pack_sha256="1" * 64, card_ids_sha256="2" * 64),
            load_v4_shard(p1, pack_sha256="1" * 64, card_ids_sha256="2" * 64),
        ]
    )

    order = [13, 2, 11, 0, 2, 9, 5]
    obs_s, seq_s, seq_offs_s, mask_s, out_s, probs_s = slice_v4_shard(shard, order)
    obs_ref = merge_observations([single_obs[i] for i in order])
    flat_paths = [path for i in order for path in single_paths[i]]
    seq_ref = pack_paths(flat_paths)
    seq_offs_ref = np.zeros(len(order) + 1, dtype=np.uint64)
    np.cumsum([len(single_paths[i]) for i in order], out=seq_offs_ref[1:])
    probs_ref = np.concatenate([single_probs[i] for i in order], axis=0)
    mask_ref = merge_paths([single_masks[i] for i in order])

    for col in FEAT4_COLUMNS:
        if col == "symbols":
            continue
        np.testing.assert_array_equal(obs_s[col], obs_ref[col], err_msg=f"mismatch in {col}")
    np.testing.assert_array_equal(seq_s["symbols"], seq_ref["symbols"])
    np.testing.assert_array_equal(seq_s["offsets"], seq_ref["offsets"])
    np.testing.assert_array_equal(seq_offs_s, seq_offs_ref)
    np.testing.assert_allclose(probs_s, probs_ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(mask_s["symbols"], mask_ref["symbols"])
    np.testing.assert_array_equal(mask_s["offsets"], mask_ref["offsets"])
    np.testing.assert_allclose(out_s, [outcomes[i] for i in order])

    # 校验 pre-packed 多路径软标签 Stage 1 BC 损失与 compute_v4_bc_loss 数值严格一致。
    torch.manual_seed(42)
    cfg = V4ModelConfig.tiny(card_id_dropout=0.0)
    card_table = torch.zeros(len(pool.card_ids) + CARD_ID_OFFSET, 1088)
    model = V4Model(cfg, card_table).eval()
    world_cpu, actions_cpu, outcomes_cpu, probs_cpu = pack_minibatch_cpu(shard, order, cfg)
    ref = compute_v4_bc_loss(
        model,
        adapt_batch(obs_ref, device="cpu", config=cfg),
        seq_ref,
        seq_offs_ref,
        mask_ref,
        outcomes=outcomes_cpu,
        teacher_probs=probs_cpu,
        z_weight=1e-4,
    )
    got = compute_v4_bc_loss_from_actions(
        model,
        move_world_batch(world_cpu, "cpu", non_blocking=False),
        move_action_batch(actions_cpu, "cpu", non_blocking=False),
        outcomes=outcomes_cpu,
        teacher_probs=probs_cpu,
        label_smoothing=0.0,
        entropy_coef=0.0,
        value_weight=1.0,
        z_weight=1e-4,
    )
    torch.testing.assert_close(got.loss, ref.loss, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got.loss_policy, ref.loss_policy, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(got.loss_v_pub, ref.loss_v_pub, rtol=1e-6, atol=1e-6)
    assert got.metrics["mean_step_entropy"] == pytest.approx(ref.metrics["mean_step_entropy"], abs=1e-5)

    # 校验防背题价值平滑与子采样掩码可正常前向且 Brier 始终按原始未平滑标签统计。
    vmask = torch.tensor([True, False, True, False, True, False, True])
    reg = compute_v4_bc_loss_from_actions(
        model,
        move_world_batch(world_cpu, "cpu", non_blocking=False),
        move_action_batch(actions_cpu, "cpu", non_blocking=False),
        outcomes=outcomes_cpu,
        teacher_probs=probs_cpu,
        value_weight=0.25,
        value_smoothing=0.04,
        value_mask=vmask,
        z_weight=1e-4,
    )
    assert reg.metrics["v_pub_brier"] == pytest.approx(got.metrics["v_pub_brier"], abs=1e-6)
    assert torch.isfinite(reg.loss_v_pub) and float(reg.loss_v_pub.detach()) > 0.0


def test_compat_checkpoint_cross_pack_card_expansion(tmp_path):
    """验证扩卡与重排卡包下按卡牌 ID 名称精确对齐、新卡零初始化及异常原子回滚"""
    src_ids = ["riftbound:a", "riftbound:b", "riftbound:c"]
    dst_ids = ["riftbound:c", "riftbound:new_1", "riftbound:a", "riftbound:new_2"]
    cfg = V4ModelConfig.tiny()
    torch.manual_seed(11)
    src_model = V4Model(cfg, torch.randn(len(src_ids) + CARD_ID_OFFSET, 64))
    with torch.no_grad():
        src_model.encoder.tokens.card_id_embedding.weight[2].fill_(1.25)
        src_model.encoder.tokens.card_id_embedding.weight[3].fill_(2.50)
        src_model.encoder.tokens.card_id_embedding.weight[4].fill_(3.75)

    path = tmp_path / "src.safetensors"
    src_hash = compute_card_ids_sha256(src_ids)
    emb_hash = "e" * 64
    save_v4_inference_safetensors(
        path, src_model, card_ids_sha256=src_hash, embedding_sha256=emb_hash, card_ids=src_ids
    )

    # 同卡包严格加载继续通过。
    same_model = V4Model(cfg, src_model.encoder.tokens.card_table.clone())
    load_v4_inference_safetensors(path, same_model, card_ids_sha256=src_hash, embedding_sha256=emb_hash)
    torch.testing.assert_close(
        same_model.encoder.tokens.card_id_embedding.weight,
        src_model.encoder.tokens.card_id_embedding.weight,
    )

    # 扩卡 + 重排卡包按名称精确对齐，未见新卡与保留槽 0/1 严格为零。
    dst_model = V4Model(cfg, torch.randn(len(dst_ids) + CARD_ID_OFFSET, 64))
    loaded, stats = load_v4_inference_safetensors_compat(path, dst_model, target_card_ids=dst_ids)
    assert loaded is dst_model
    assert stats == {"matched_cards": 2, "new_cards": 2, "dropped_cards": 1}
    emb = dst_model.encoder.tokens.card_id_embedding.weight
    assert torch.all(emb[:2] == 0)
    assert torch.all(emb[2] == 3.75)  # riftbound:c -> dst idx 0
    assert torch.all(emb[3] == 0)  # riftbound:new_1 -> unseen
    assert torch.all(emb[4] == 1.25)  # riftbound:a -> dst idx 2
    assert torch.all(emb[5] == 0)  # riftbound:new_2 -> unseen

    # 源卡表摘要不匹配时必须拒载且不污染目标模型参数。
    before = dst_model.decoder.start.clone()
    with pytest.raises(ValueError, match="card_ids_sha256"):
        load_v4_inference_safetensors_compat(path, dst_model, target_card_ids=dst_ids, source_card_ids=["wrong"])
    assert torch.equal(dst_model.decoder.start, before)


def test_stage1_three_production_clis_e2e(tmp_path, pack_path, decks_dir):
    """实包端到端联调 采集 → 行为克隆（含续训）→ 策略竞技场"""
    data_dir = tmp_path / "shards"
    bc_dir = tmp_path / "bc"
    arena_json = tmp_path / "arena.json"

    def run(cmd: list[str]) -> None:
        subprocess.run([sys.executable, "-B", "-W", "error::UserWarning", *cmd], check=True, timeout=360)

    run(
        [
            "-m",
            "tcg_ai.common.training.rollout.collect_stage1",
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--out-dir",
            str(data_dir / "worker_0"),
            "--num-games",
            "4",
            "--num-envs",
            "4",
            "--shard-size",
            "16",
            "--seed",
            "2026",
        ]
    )
    manifest = json.loads((data_dir / "worker_0/manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed_games"] == 4 and manifest["error_games"] == 0 and manifest["num_shards"] >= 2

    run(
        [
            "-m",
            "tcg_ai.common.training.learner.train_stage1_bc",
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(bc_dir),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--tier",
            "tiny",
            "--epochs",
            "2",
            "--shuffle-shards",
            "2",
            "--batch-size",
            "8",
            "--val-ratio",
            "0.25",
            "--pack-workers",
            "2",
            "--checkpoint-every-steps",
            "2",
            "--log-interval",
            "2",
            "--device",
            "cpu",
        ]
    )
    summary = json.loads((bc_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["feat_abi_version"] == "feat4" and summary["global_step"] >= 1
    assert summary["epochs"] == 2 and len(summary["epoch_summaries"]) == 2
    assert summary["val_samples"] > 0 and 0.0 <= summary["val_v_pub_brier"] <= 1.0
    inf_path = Path(summary["inference_weights"])
    assert inf_path.is_file()
    assert (bc_dir / "stage1_bc_e1.inference.safetensors").is_file()
    assert (bc_dir / "stage1_bc_best.inference.safetensors").is_file()

    run(
        [
            "-m",
            "tcg_ai.common.evaluation.arena",
            "--weights",
            str(inf_path),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--tier",
            "tiny",
            "--opponent",
            "tactical",
            "--num-pairs",
            "2",
            "--num-envs",
            "4",
            "--greedy",
            "--decode-mode",
            "step_greedy",
            "--compat-load",
            "--device",
            "cpu",
            "--out-json",
            str(arena_json),
        ]
    )
    arena = json.loads(arena_json.read_text(encoding="utf-8"))
    assert arena["valid_games"] == 4 and arena["error_games"] == 0
    assert arena["decode_mode"] == "step_greedy"
    assert arena["compat_load"]["new_cards"] == 0
