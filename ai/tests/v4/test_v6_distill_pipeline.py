"""V6 Stage 0 (D1 纯评分剪枝) 与 Stage 1 (异构加载、多教师精确路由蒸馏、热启动与异构换席评测) 完整回归测试。"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import PrivilegedCritic, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.v4.checkpoint import (
    build_v4_model_from_safetensors,
    read_v4_config_from_safetensors,
    save_v4_inference_safetensors,
)
from tcg_ai.v4.decoder import has_integer_candidates
from tcg_ai.v4.training import compute_v4_bc_loss_from_actions
from tcg_ai.v4.training.aux_heads import AllPassAuxHead
from tcg_ai.v4.training.shards import split_tactical_batch

_SCRIPTS_V4 = str(Path(__file__).resolve().parents[2] / "scripts/v4")
if _SCRIPTS_V4 not in sys.path:
    sys.path.insert(0, _SCRIPTS_V4)

distill_mod = import_module("train_v4_distill")
stage2_mod = import_module("train_v4_stage2_rnad")
arena_mod = import_module("eval_v4_policy_arena")


def _v(i: int) -> tuple[int, int, int, int]:
    return (0, i, 0, 0)


def _p(i: int, viewer: int = 0, req: int = 71) -> tuple[int, int, int, int]:
    return (1, i, viewer, req)


def _i(i: int) -> tuple[int, int, int, int]:
    return (2, i, 0, 0)


_STOP = _v(0)


def _pack_paths(paths: list[tuple[tuple[int, int, int, int], ...]]) -> dict[str, np.ndarray]:
    return {
        "offsets": np.asarray([0, *np.cumsum([len(path) for path in paths])], dtype=np.uint64),
        "symbols": np.asarray([sym for path in paths for sym in path], dtype=np.uint64),
    }


def _build_tree_csr(
    paths: list[tuple[tuple[int, int, int, int], ...]],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    legal: dict[tuple[tuple[int, int, int, int], ...], set[tuple[int, int, int, int]]] = {}
    for path in paths:
        for step_idx, sym in enumerate(path):
            legal.setdefault(path[:step_idx], set()).add(sym)
    prefixes = [path[:step_idx] for path in paths for step_idx in range(len(path))]
    masks = _pack_paths([tuple(sorted(legal[pref])) for pref in prefixes])
    return _pack_paths(paths), np.asarray([0, len(paths)], dtype=np.uint64), masks


@torch.no_grad()
def test_d1_pure_scoring_pruning_bitwise_zero_error(make_model, packed_world):
    """验证 D1 纯评分剪枝在无整数与非 Allocate 整数（如 CounterEnergy）两类树上均与完整打分逐位零误差"""
    model = make_model(16, seed=17).eval()
    world = model.encode(adapt_batch(packed_world()))

    # 1) 无 kind == 2 合法整数：必须跳过 amount 头（调用计数 == 0），且 log_pi / log_p_t 逐位相等。
    no_int_paths = [
        (_v(1), _STOP),
        (_v(5), _p(5), _STOP),
        (_v(5), _p(6), _p(7), _STOP),
        (_v(5), _p(6), _p(8), _STOP),
    ]
    seqs, offs, masks = _build_tree_csr(no_int_paths)
    assert not has_integer_candidates(masks)

    amount_calls: list[int] = []
    hook = model.decoder.amount.register_forward_hook(lambda *_: amount_calls.append(1))
    try:
        lp_d1, lpt_d1 = model.decoder.score_log_probs(world, seqs, offs, masks, return_step_logp=True)
        assert amount_calls == []
        full = model.decoder.score_sequences(world, seqs, offs, masks)
        assert amount_calls == [1]
    finally:
        hook.remove()

    assert torch.equal(lp_d1, full.log_pi)
    assert torch.equal(lpt_d1, full.log_p_t)

    # 2) 非 Allocate 动词（如 Option / CounterEnergy 动词 12）携带 kind == 2 合法整数候选：必须执行 amount 头。
    counter_energy_paths = [
        (_v(1), _STOP),
        (_v(12), _p(5), _i(0), _STOP),
        (_v(12), _p(5), _i(2), _STOP),
        (_v(12), _p(5), _i(3), _STOP),
    ]
    seqs_int, offs_int, masks_int = _build_tree_csr(counter_energy_paths)
    assert has_integer_candidates(masks_int)

    amount_calls.clear()
    hook = model.decoder.amount.register_forward_hook(lambda *_: amount_calls.append(1))
    try:
        lp_int, lpt_int = model.decoder.score_log_probs(world, seqs_int, offs_int, masks_int, return_step_logp=True)
        assert amount_calls == [1]
        full_int = model.decoder.score_sequences(world, seqs_int, offs_int, masks_int)
    finally:
        hook.remove()

    assert torch.equal(lp_int, full_int.log_pi)
    assert torch.equal(lpt_int, full_int.log_p_t)

    # 3) 训练态启用梯度时严禁误调 score_log_probs（防止 amount 头梯度变为 None 污染 AdamW 动量）。
    with torch.enable_grad(), pytest.raises(RuntimeError, match="no-grad"):
        model.decoder.score_log_probs(world, seqs, offs, masks)


def test_heterogeneous_safetensors_loader_and_strict_rejection(packed_world, tmp_path):
    """验证同进程内自动识别并构建 tiny / s2 / base 异构模型，且对任何元数据/SHA 错配立即报错"""
    card_ids = [f"card_{i}" for i in range(16)]
    table = load_aligned_card_features(card_ids, fallback_emb_dim=1024)
    c_sha = compute_card_ids_sha256(card_ids)
    e_sha = hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    meta = {"card_ids_sha256": c_sha, "embedding_sha256": e_sha}

    # 验证 S2 档位容量配置（6L / 384d / 1032 d_ff / 8h）。
    s2_cfg = V4ModelConfig.s2()
    assert (s2_cfg.encoder_layers, s2_cfg.d_model, s2_cfg.d_ff, s2_cfg.nhead) == (6, 384, 1032, 8)

    configs = {
        "tiny": V4ModelConfig.tiny(d_model=64, d_ff=128, nhead=4, encoder_layers=2, decoder_layers=1),
        "s2": V4ModelConfig.s2(d_model=96, d_ff=192, nhead=4, encoder_layers=3, decoder_layers=1),
        "base": V4ModelConfig.base(d_model=128, d_ff=256, nhead=4, encoder_layers=4, decoder_layers=2),
    }
    obs_batch = adapt_batch(packed_world())
    saved_paths: dict[str, Path] = {}
    expected_outputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for idx, (name, cfg) in enumerate(configs.items(), start=1):
        torch.manual_seed(100 + idx)
        net = V4Model(cfg, table).eval()
        path = tmp_path / f"{name}.inference.safetensors"
        save_v4_inference_safetensors(path, net, card_ids=card_ids, **meta)
        saved_paths[name] = path
        with torch.no_grad():
            enc = net.encode(obs_batch)
            expected_outputs[name] = (enc.h.clone(), enc.v_pub_logit.clone())

    # 核验加载过程不消耗全局 PyTorch RNG，且三档异构模型在同进程内共存并逐位还原前向输出。
    torch.manual_seed(777)
    rng_state_before = torch.get_rng_state()
    loaded_models = {
        name: build_v4_model_from_safetensors(path, table, card_ids_sha256=c_sha, embedding_sha256=e_sha)
        for name, path in saved_paths.items()
    }
    assert torch.equal(torch.get_rng_state(), rng_state_before)

    for name, net in loaded_models.items():
        assert net.config == configs[name]
        assert read_v4_config_from_safetensors(saved_paths[name]) == configs[name]
        assert not net.training
        assert net.decoder.verb_embedding is net.encoder.tokens.verb_embedding
        with torch.no_grad():
            enc = net.encode(obs_batch)
        assert torch.equal(enc.h, expected_outputs[name][0])
        assert torch.equal(enc.v_pub_logit, expected_outputs[name][1])

    # 校验任何元数据或 SHA-256 错配均立即硬报错，绝不静默回退。
    with pytest.raises(ValueError, match="card_ids_sha256"):
        build_v4_model_from_safetensors(saved_paths["tiny"], table, card_ids_sha256="0" * 64, embedding_sha256=e_sha)
    with pytest.raises(ValueError, match="embedding_sha256"):
        build_v4_model_from_safetensors(saved_paths["tiny"], table, card_ids_sha256=c_sha, embedding_sha256="f" * 64)

    bad_abi = tmp_path / "bad_abi.safetensors"
    with safe_open(str(saved_paths["tiny"]), framework="pt") as reader:
        orig_meta = dict(reader.metadata() or {})
    save_file(load_file(str(saved_paths["tiny"])), str(bad_abi), metadata={**orig_meta, "feat_abi_version": "feat3"})
    with pytest.raises(ValueError, match="feat4"):
        build_v4_model_from_safetensors(bad_abi, table, card_ids_sha256=c_sha, embedding_sha256=e_sha)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        distill_mod.TeacherRouter.from_safetensors(
            saved_paths["base"],
            {30: (saved_paths["s2"], "a" * 64)},
            table,
            card_ids_sha256=c_sha,
            embedding_sha256=e_sha,
            device="cpu",
        )


def test_exact_deck_routing_mirror_mulligan_and_no_legend_fallback(packed_world):
    """验证按座位与精确构筑 ID 路由（含镜像双席与同传奇异构筑隔离）及多组整帧前向原序还原"""
    card_ids = [f"c_{i}" for i in range(16)]
    table = load_aligned_card_features(card_ids, fallback_emb_dim=1024)
    cfg_base = V4ModelConfig.tiny(d_model=64, d_ff=128, nhead=4, encoder_layers=2, decoder_layers=1)
    cfg_spec = V4ModelConfig.tiny(d_model=64, d_ff=128, nhead=4, encoder_layers=2, decoder_layers=1)

    torch.manual_seed(11)
    base_teacher = V4Model(cfg_base, table).eval()
    torch.manual_seed(29)
    kennen_teacher = V4Model(cfg_spec, table).eval()

    router = distill_mod.TeacherRouter(base_teacher, {30: kennen_teacher})

    # 凯南 (30) vs 非凯南 (12)：凯南席走 30，对手席走 -1 (50k 母本)。
    assert router.route_key(30, 12, actor=0) == 30
    assert router.route_key(30, 12, actor=1) == distill_mod.BASE_TEACHER_KEY
    assert router.route_key(12, 30, actor=0) == distill_mod.BASE_TEACHER_KEY
    assert router.route_key(12, 30, actor=1) == 30
    assert router.is_specialist_game(30, 12) and router.is_specialist_game(12, 30)

    # 镜像双席（含开局换牌双席请求）：双席均走凯南专精 30。
    assert router.route_key(30, 30, actor=0) == 30
    assert router.route_key(30, 30, actor=1) == 30
    assert router.is_specialist_game(30, 30)

    # 同传奇异构筑（例如索引 0 与 13 共享刀锋舞者传奇，仅注册 13 时索引 0 绝不走 13）：
    irelia_router = distill_mod.TeacherRouter(base_teacher, {13: kennen_teacher})
    assert irelia_router.route_key(0, 5, actor=0) == distill_mod.BASE_TEACHER_KEY
    assert irelia_router.route_key(13, 0, actor=1) == distill_mod.BASE_TEACHER_KEY
    assert irelia_router.route_key(13, 0, actor=0) == 13
    assert not router.is_specialist_game(0, 13)

    # 构造 5 帧交错序列 [deck 5, deck 30, deck 31, deck 30, deck 0]，核验分组打标与单帧逐一打标严格一致。
    records = []
    frame_trees = []
    for req_idx in range(5):
        viewer = req_idx % 2
        paths = [(_v(1), _STOP), (_v(5), _p(5, viewer=viewer), _STOP), (_v(5), _p(6, viewer=viewer), _STOP)]
        seqs, offs, masks = _build_tree_csr(paths)
        frame_trees.append((seqs, offs, masks))
        obs = packed_world(n=10 + req_idx, request=71, viewer=viewer)
        dummy_probs = {0: np.full(len(paths), 1.0 / len(paths), dtype=np.float32)}
        rec = distill_mod.split_exhaustive_obs_to_records(obs, seqs, offs, masks, [True], dummy_probs)[0]
        records.append(rec)

    acting_decks = [5, 30, 31, 30, 0]
    probs_list, v_probs, keys = router.label_records(records, acting_decks, device=torch.device("cpu"))
    assert keys == [-1, 30, -1, 30, -1]
    assert len(probs_list) == 5 and len(v_probs) == 5

    for idx, (rec, deck_idx) in enumerate(zip(records, acting_decks, strict=True)):
        seqs_i, offs_i, masks_i = frame_trees[idx]
        expected_teacher = kennen_teacher if deck_idx == 30 else base_teacher
        single_obs = distill_mod.merge_frame_records_to_obs([rec])
        w = adapt_batch(single_obs, device="cpu", config=expected_teacher.config)
        with torch.no_grad():
            enc = expected_teacher.encode(w)
            lp = expected_teacher.decoder.score_sequences(enc, seqs_i, offs_i, masks_i).log_pi
            exp_probs = torch.softmax(lp, dim=0).numpy()
            exp_v = float(enc.v_pub_logit.float().sigmoid().item())
        np.testing.assert_allclose(probs_list[idx], exp_probs, rtol=1e-6, atol=1e-6)
        assert v_probs[idx] == pytest.approx(exp_v, abs=1e-6)


def test_deck_weight_sampling_and_30pct_cap():
    """验证单专精 r=3 抽样概率 3/38 以及多专精超限时的 30% 总占比硬封顶"""
    deck_ids = [f"deck_{i:02d}" for i in range(36)]
    deck_ids[30] = "manila-kennen"

    # 1) 默认单专精 r=3：3 / (35*1 + 3) = 3/38 ≈ 7.8947%。
    probs_r3 = distill_mod.build_distill_deck_weights(deck_ids, [30], None)
    assert sum(probs_r3) == pytest.approx(1.0)
    assert probs_r3[30] == pytest.approx(3.0 / 38.0)
    for i in range(36):
        if i != 30:
            assert probs_r3[i] == pytest.approx(1.0 / 38.0)

    # 2) 标量覆盖 --deck-weight 5.0：5 / 40 = 12.5%。
    probs_r5 = distill_mod.build_distill_deck_weights(deck_ids, [30], ["5.0"])
    assert probs_r5[30] == pytest.approx(5.0 / 40.0)

    # 3) 多专精触发 30% 封顶（6 套专精各设权重 5 & 10，未封顶占比 > 30% -> 封顶至精确 30% 且保留组内 1:2 比例）。
    specs = [0, 1, 2, 3, 4, 30]
    capped = distill_mod.build_distill_deck_weights(
        deck_ids,
        specs,
        ["0=5,1=5,2=5,3=10,4=10,manila-kennen=10"],
        max_specialist_share=0.30,
    )
    assert sum(capped) == pytest.approx(1.0)
    assert sum(capped[i] for i in specs) == pytest.approx(0.30)
    assert capped[30] == pytest.approx(2.0 * capped[0])

    # Stage 2 R-NaD --deck-weights 同口径封顶核验。
    s2_capped = stage2_mod.parse_deck_sampling_weights(
        ["0=10,1=10,manila-kennen=20"],
        deck_ids,
        max_specialist_share=0.30,
    )
    assert s2_capped is not None
    assert sum(s2_capped) == pytest.approx(1.0)
    assert (s2_capped[0] + s2_capped[1] + s2_capped[30]) == pytest.approx(0.30)
    assert s2_capped[30] == pytest.approx(2.0 * s2_capped[0])


def test_value_target_conflict_resolution_fifo_2x_replay_and_grouped_loss(packed_world):
    """验证非专精局 alpha_g=0.5、专精局双席强制 alpha_g=0、FIFO 最多 2 次梯度复用与分组损失数值"""
    # 1) 价值混合规则核验：
    assert distill_mod.compute_distill_value_target(
        0.8, 0.0, is_specialist_game=False, alpha_general=0.5
    ) == pytest.approx(0.4)
    assert distill_mod.compute_distill_value_target(
        0.2, 1.0, is_specialist_game=False, alpha_general=0.5
    ) == pytest.approx(0.6)
    # 专精局中无论专精席还是对手席，is_specialist_game 均为 True，强制 100% 终局 z：
    assert distill_mod.compute_distill_value_target(0.95, 0.0, is_specialist_game=True, alpha_general=0.5) == 0.0
    assert distill_mod.compute_distill_value_target(0.05, 1.0, is_specialist_game=True, alpha_general=0.5) == 1.0

    # 2) OnlineDistillBuffer 完赛回填与最多 2 次复用淘汰（期间零教师调用）：
    paths0 = [(_v(1), _STOP), (_v(5), _p(5, viewer=0), _STOP), (_v(5), _p(6, viewer=0), _STOP)]
    paths1 = [(_v(1), _STOP), (_v(5), _p(5, viewer=1), _STOP), (_v(5), _p(6, viewer=1), _STOP)]
    seqs0, offs0, masks0 = _build_tree_csr(paths0)
    seqs1, offs1, masks1 = _build_tree_csr(paths1)
    probs_a = np.asarray([0.6, 0.3, 0.1], dtype=np.float32)
    probs_b = np.asarray([0.1, 0.2, 0.7], dtype=np.float32)

    rec0 = distill_mod.split_exhaustive_obs_to_records(
        packed_world(n=10, viewer=0), seqs0, offs0, masks0, [True], {0: probs_a}
    )[0]
    rec1 = distill_mod.split_exhaustive_obs_to_records(
        packed_world(n=11, viewer=1), seqs1, offs1, masks1, [True], {0: probs_b}
    )[0]

    buf = distill_mod.OnlineDistillBuffer(capacity=16, max_replay=2)
    # 专精局（席位 0 凯南专精 vs 席位 1 母本，winner=0）：席位 0 目标必为 1.0，席位 1 必为 0.0（忽略 v_T）。
    buf.add_completed_game(
        [
            distill_mod._PendingFrame(rec0, v_teacher_prob=0.1, is_specialist_seat=True),
            distill_mod._PendingFrame(rec1, v_teacher_prob=0.9, is_specialist_seat=False),
        ],
        winner=0,
        is_specialist_game=True,
        alpha_general=0.5,
    )
    # 非专精局（双席母本，winner=1）：席位 0 目标 = 0.5*0.8 + 0.5*0.0 = 0.4；席位 1 目标 = 0.5*0.2 + 0.5*1.0 = 0.6。
    buf.add_completed_game(
        [
            distill_mod._PendingFrame(rec0, v_teacher_prob=0.8, is_specialist_seat=False),
            distill_mod._PendingFrame(rec1, v_teacher_prob=0.2, is_specialist_seat=False),
        ],
        winner=1,
        is_specialist_game=False,
        alpha_general=0.5,
    )
    assert len(buf) == 4
    targets = [it.value_target for it in buf._items]
    assert targets == pytest.approx([1.0, 0.0, 0.4, 0.6])

    rng = random.Random(42)
    b1 = buf.sample_batch(4, rng)
    assert len(b1) == 4 and len(buf) == 4  # 第 1 次使用后仍驻留。
    b2 = buf.sample_batch(4, rng)
    assert len(b2) == 4 and len(buf) == 0 and buf.total_evicted_replay == 4  # 第 2 次使用后立即全部淘汰。

    # 3) 学生损失数值及 base / specialist 分组监控核验：
    card_ids = [f"c_{i}" for i in range(16)]
    table = load_aligned_card_features(card_ids, fallback_emb_dim=1024)
    student = V4Model(
        V4ModelConfig.tiny(d_model=64, d_ff=128, nhead=4, encoder_layers=2, decoder_layers=1, card_id_dropout=0.0),
        table,
    ).train()

    loss_t, metrics, grp = distill_mod.run_student_distill_step(
        student,
        b1,
        device=torch.device("cpu"),
        value_weight=0.25,
        z_weight=1e-4,
    )
    world, actions, outcomes, t_probs, _ = distill_mod.pack_distill_minibatch(
        b1, device=torch.device("cpu"), config=student.config
    )
    ref_loss = compute_v4_bc_loss_from_actions(
        student,
        world,
        actions,
        outcomes=outcomes,
        teacher_probs=t_probs,
        value_weight=0.25,
        z_weight=1e-4,
    )
    assert loss_t.item() == pytest.approx(ref_loss.loss.item(), abs=1e-6)
    assert grp["base_n"] == 3.0 and grp["spec_n"] == 1.0
    weighted_ce = (grp["base_ce_sum"] + grp["spec_ce_sum"]) / 4.0
    weighted_brier = (grp["base_brier_sum"] + grp["spec_brier_sum"]) / 4.0
    assert weighted_ce == pytest.approx(metrics["nll"], abs=1e-5)
    assert weighted_brier == pytest.approx(metrics["v_pub_brier"], abs=1e-5)


def test_distill_cold_resume_stage2_hotstart_and_heterogeneous_eval_e2e(
    ext, pack_path, decks_dir, tmp_path, monkeypatch
):
    """实包端到端验证：异构多教师蒸馏 -> 冷启动恢复 -> Stage 2 热启动 -> 异构换席与专精四局簇评测"""
    monkeypatch.setattr(distill_mod, "bridge", lambda **kw: ext)
    monkeypatch.setattr(stage2_mod, "bridge", lambda **kw: ext)
    monkeypatch.setattr(arena_mod, "bridge", lambda **kw: ext)

    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True)
    card_ids = list(pool.card_ids)
    table = load_aligned_card_features(card_ids, struct_features=pool.card_struct_features(), fallback_emb_dim=1024)
    c_sha = compute_card_ids_sha256(card_ids)
    e_sha = hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    meta = {"card_ids_sha256": c_sha, "embedding_sha256": e_sha}

    # 用两种不同容量的真实模型分别充当 base_teacher (4L/128d) 与凯南专精教师 (3L/96d)，蒸馏进 tiny 学生 (2L/64d)。
    t_base_cfg = V4ModelConfig.tiny(d_model=128, d_ff=256, nhead=4, encoder_layers=4, decoder_layers=2)
    t_spec_cfg = V4ModelConfig.tiny(d_model=96, d_ff=192, nhead=4, encoder_layers=3, decoder_layers=1)
    stu_small_cfg = V4ModelConfig.tiny(d_model=64, d_ff=128, nhead=4, encoder_layers=2, decoder_layers=1)

    torch.manual_seed(101)
    base_path = tmp_path / "teacher_base.inference.safetensors"
    save_v4_inference_safetensors(base_path, V4Model(t_base_cfg, table).eval(), card_ids=card_ids, **meta)
    base_sha = distill_mod.sha256_file(base_path)

    torch.manual_seed(202)
    spec_path = tmp_path / "teacher_kennen.inference.safetensors"
    save_v4_inference_safetensors(spec_path, V4Model(t_spec_cfg, table).eval(), card_ids=card_ids, **meta)
    spec_sha = distill_mod.sha256_file(spec_path)

    monkeypatch.setattr(
        distill_mod,
        "build_student_config",
        lambda tier, *, card_id_dropout=0.1: replace(stu_small_cfg, card_id_dropout=card_id_dropout),
    )

    distill_dir = tmp_path / "distill_run"
    common_distill = [
        "--out-dir",
        str(distill_dir),
        "--pack",
        pack_path,
        "--decks",
        decks_dir,
        "--base-teacher",
        str(base_path),
        "--expected-base-sha256",
        base_sha,
        "--specialist",
        f"30={spec_path}@{spec_sha}",
        "--tier",
        "tiny",
        "--deck-weight",
        "12.0",
        "--num-envs",
        "1",
        "--unroll-steps",
        "16",
        "--batch-size",
        "4",
        "--min-buffer-frames",
        "4",
        "--buffer-capacity",
        "256",
        "--max-replay",
        "2",
        "--eval-every-frames",
        "0",
        "--snapshot-every-steps",
        "2",
        "--checkpoint-every-steps",
        "2",
        "--log-interval",
        "1",
        "--payment-version",
        "2",
        "--suppress-basic-runes",
        "--fold-equivalent-runes",
        "--device",
        "cpu",
    ]

    # 第一段：单槽跑至 320 帧（覆盖 D1 -> D2 切换与整局完赛入池更新），落盘 latest.pt。
    distill_mod.main([*common_distill, "--d1-frames", "64", "--total-frames", "320"])
    summary1 = json.loads((distill_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary1["global_step"] >= 1
    assert summary1["counters"]["error_games"] == 0
    assert (distill_dir / "latest.pt").is_file()
    assert (distill_dir / "tiny_route.inference.safetensors").is_file()

    # 核验冷启动恢复前后的公开网络参数逐位等价，再续训至 680 帧（单槽新增 360 步必完赛入池）。
    ckpt1 = torch.load(distill_dir / "latest.pt", map_location="cpu", weights_only=False)
    restored_stu = V4Model(replace(stu_small_cfg, card_id_dropout=0.1), table)
    restored_opt = distill_mod.build_distill_optimizer(restored_stu, device=torch.device("cpu"))
    r_info = distill_mod.load_distill_checkpoint(
        distill_dir / "latest.pt",
        student=restored_stu,
        optimizer=restored_opt,
        card_ids_sha256=c_sha,
    )
    assert r_info["global_step"] == summary1["global_step"]
    for k, p in restored_stu.state_dict().items():
        assert torch.equal(p, ckpt1["model"][k])

    distill_mod.main(
        [
            *common_distill,
            "--resume",
            str(distill_dir / "latest.pt"),
            "--d1-frames",
            "64",
            "--total-frames",
            "680",
        ]
    )
    summary2 = json.loads((distill_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary2["global_step"] > summary1["global_step"]
    assert summary2["collected_frames"] >= 680
    assert summary2["counters"]["error_games"] == 0
    metric_rows = [
        json.loads(line)
        for line in (distill_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert metric_rows and all("base_soft_ce" in r and "specialist_frames" in r for r in metric_rows)

    # 第二段：从蒸馏产物 tiny_route.inference.safetensors 热启动 Stage 2 R-NaD（空五桶池、零初始化辅助头与上权）。
    student_inf = distill_dir / "tiny_route.inference.safetensors"
    s2_dir = tmp_path / "stage2_from_tiny_route"
    monkeypatch.setattr(stage2_mod, "_build_config", lambda tier: replace(stu_small_cfg, card_id_dropout=0.0))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_v4_stage2_rnad.py",
            "--out-dir",
            str(s2_dir),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--tier",
            "tiny",
            "--init-checkpoint",
            str(student_inf),
            "--deck-weights",
            "manila-kennen=3.0",
            "--reset-priv-critic",
            "--critic-warmup-updates",
            "1",
            "--bc-kl-weight",
            "0.0",
            "--online-all-pass",
            "--all-pass-aux-weight",
            "0.25",
            "--enable-league",
            "--exploiter-update-ratio",
            "0.0",
            "--active-history-opponents",
            "1",
            "--active-opponent-refresh-games",
            "64",
            "--num-envs",
            "2",
            "--unroll-steps",
            "4",
            "--learner-chunk-steps",
            "2",
            "--total-updates",
            "1",
            "--snapshot-interval",
            "1",
            "--checkpoint-interval",
            "1",
            "--log-interval",
            "1",
            "--payment-version",
            "2",
            "--suppress-basic-runes",
            "--fold-equivalent-runes",
            "--device",
            "cpu",
        ],
    )
    stage2_mod.main()
    s2_ckpt = torch.load(s2_dir / "latest.pt", map_location="cpu", weights_only=False)
    # critic_warmup 第 1 步公开网与 reg_net 完整继承 tiny_route，全让过头末层保持零初始化，联赛池仅含小模型快照。
    distilled_loaded = build_v4_model_from_safetensors(
        student_inf, table, card_ids_sha256=c_sha, embedding_sha256=e_sha
    )
    for k, p in distilled_loaded.state_dict().items():
        if k.endswith("card_table"):
            continue
        assert torch.equal(s2_ckpt["model"][k], p)
        assert torch.equal(s2_ckpt["reg_net"][k], p)
    assert torch.count_nonzero(s2_ckpt["all_pass_aux"]["head"]["mlp.2.weight"]) == 0
    assert torch.count_nonzero(s2_ckpt["all_pass_aux"]["head"]["mlp.2.bias"]) == 0
    for snap_entry in s2_ckpt["league"]["snapshots"]:
        snap_cfg = read_v4_config_from_safetensors(snap_entry["checkpoint_path"])
        assert snap_cfg.d_model == stu_small_cfg.d_model

    # 同时验证 PrivilegedCritic 初始残差恒为零、AllPassAuxHead 末层置零后输出全零。
    pool.reset_slots([(0, 0, 1, 9101)])
    tac = pool.tactical_observe_and_decide(temperature=0.5, epsilon=0.0, legacy=False, use_slot_personas=False)
    rec = split_tactical_batch(tac)[0][1]
    w_single = adapt_batch(distill_mod.merge_frame_records_to_obs([rec]), device="cpu", config=distilled_loaded.config)
    with torch.no_grad():
        enc_single = distilled_loaded.encode(w_single)
        critic_zero = PrivilegedCritic(distilled_loaded.config).eval()
        v_priv = critic_zero(
            enc_single, torch.zeros(1, 2, distilled_loaded.config.d_model), torch.ones(1, 2, dtype=torch.bool)
        )
        assert torch.equal(v_priv, enc_single.value)
        ap_zero = AllPassAuxHead(distilled_loaded.config).eval()
        torch.nn.init.zeros_(ap_zero.mlp[-1].weight)
        torch.nn.init.zeros_(ap_zero.mlp[-1].bias)
        ap_pred = ap_zero(enc_single)
        assert (
            ap_pred.opp_lethal_logit.item() == 0.0
            and ap_pred.own_lethal_logit.item() == 0.0
            and ap_pred.score_swing.item() == 0.0
        )

    # 第三段：异构同发牌换席评测（E2+E4：2L/64d 学生 vs 4L/128d 母本 + 剔除凯南 35 套拆算）与 E3 单构筑四局簇面板评测。
    swap_json = tmp_path / "eval_e2_e4.json"
    arena_mod.main(
        [
            "--weights",
            str(student_inf),
            "--opponent-weights",
            str(base_path),
            "--exclude-decks",
            "30",
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--num-pairs",
            "2",
            "--num-envs",
            "4",
            "--greedy",
            "--payment-version",
            "2",
            "--suppress-basic-runes",
            "--fold-equivalent-runes",
            "--device",
            "cpu",
            "--out-json",
            str(swap_json),
        ]
    )
    swap_res = json.loads(swap_json.read_text(encoding="utf-8"))
    assert swap_res["mode"] == "heterogeneous_swap_seat"
    assert swap_res["valid_games"] == 4 and swap_res["deal_clusters"] == 2
    assert swap_res["error_games"] == 0 and swap_res["cap_games"] == 0
    assert swap_res["excluded_decks"] == ["manila-kennen"]

    panel_json = tmp_path / "eval_e3_kennen_panel.json"
    arena_mod.main(
        [
            "--weights",
            str(student_inf),
            "--opponent-weights",
            str(base_path),
            "--baseline-weights",
            str(base_path),
            "--specialist-panel-deck",
            "30",
            "--panel-pairs",
            "1",
            "--mirror-pairs",
            "1",
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--num-envs",
            "6",
            "--payment-version",
            "2",
            "--suppress-basic-runes",
            "--fold-equivalent-runes",
            "--device",
            "cpu",
            "--out-json",
            str(panel_json),
        ]
    )
    panel_res = json.loads(panel_json.read_text(encoding="utf-8"))
    assert panel_res["mode"] == "specialist_panel"
    assert panel_res["target_deck_id"] == "manila-kennen"
    assert panel_res["error_games"] == 0 and panel_res["cap_games"] == 0
    assert panel_res["panel"]["clusters"] == 1 and panel_res["panel"]["games_per_arm"] == 2
    assert panel_res["mirror"]["clusters"] == 1 and panel_res["mirror"]["games"] == 2


def test_v7_p4_trans28_bc_loss_reranked_top1_and_teacher_registry(packed_world, tmp_path):
    """验证 V7 §9.4 教师注册表校验、§9.5 trans28.v1 重排蒸馏损失、delta_l2 梯度与重排后 Top-1 统计"""
    card_ids = [f"c_{i}" for i in range(16)]
    table = load_aligned_card_features(card_ids, fallback_emb_dim=1024)
    cfg = V4ModelConfig.tiny(
        d_model=64,
        d_ff=128,
        nhead=4,
        encoder_layers=2,
        decoder_layers=1,
        card_id_dropout=0.0,
        transition_dim=28,
    )
    torch.manual_seed(31)
    student = V4Model(cfg, table).train()
    # 给 reranker.out 注入显著非零权重，使 delta 真正改写路径排序并验证重排后 CE / Top-1 / delta_l2。
    with torch.no_grad():
        student.decoder.reranker.out.weight.fill_(0.25)

    paths0 = [(_v(1), _STOP), (_v(5), _p(5, viewer=0), _STOP), (_v(5), _p(6, viewer=0), _STOP)]
    paths1 = [(_v(1), _STOP), (_v(5), _p(5, viewer=1), _STOP), (_v(5), _p(6, viewer=1), _STOP)]
    seqs0, offs0, masks0 = _build_tree_csr(paths0)
    seqs1, offs1, masks1 = _build_tree_csr(paths1)
    tf0 = np.asarray([[0.0] * 28, [3.0] * 28, [-2.0] * 28], dtype=np.float16)
    tf1 = np.asarray([[1.0] * 28, [-1.0] * 28, [0.5] * 28], dtype=np.float16)
    probs0 = np.asarray([0.1, 0.8, 0.1], dtype=np.float32)
    probs1 = np.asarray([0.7, 0.2, 0.1], dtype=np.float32)

    rec0 = distill_mod.split_exhaustive_obs_to_records(
        packed_world(n=10, viewer=0),
        seqs0,
        offs0,
        masks0,
        [True],
        {0: probs0},
        transition_feat=tf0,
        trans_valid=np.asarray([True]),
    )[0]
    rec1 = distill_mod.split_exhaustive_obs_to_records(
        packed_world(n=11, viewer=1),
        seqs1,
        offs1,
        masks1,
        [True],
        {0: probs1},
        transition_feat=tf1,
        trans_valid=np.asarray([False]),
    )[0]
    assert rec0.trans_valid is True and rec1.trans_valid is False
    assert rec0.transition_feat is not None and rec0.transition_feat.shape == (3, 28)

    items = [
        distill_mod.DistillItem(record=rec0, value_target=1.0, is_specialist_seat=True),
        distill_mod.DistillItem(record=rec1, value_target=0.4, is_specialist_seat=False),
    ]
    loss_t, metrics, grp = distill_mod.run_student_distill_step(
        student,
        items,
        device=torch.device("cpu"),
        value_weight=0.25,
        z_weight=1e-4,
        delta_l2_weight=1e-4,
    )
    assert "delta_l2" in metrics and metrics["delta_l2"] > 0.0
    assert "delta_abs_mean" in metrics and metrics["delta_abs_mean"] > 0.0
    assert (grp["base_ce_sum"] + grp["spec_ce_sum"]) / 2.0 == pytest.approx(metrics["nll"], abs=1e-5)
    assert (grp["base_top1_sum"] + grp["spec_top1_sum"]) / 2.0 == pytest.approx(metrics["top1_path_acc"], abs=1e-5)

    loss_t.backward()
    assert student.decoder.reranker.out.weight.grad is not None
    assert float(student.decoder.reranker.out.weight.grad.abs().sum().item()) > 0.0

    # 验证 TeacherRouter.label_records 在 trans28.v1 教师下使用 reranker 产出与 score_sequences 一致的软分布。
    teacher = V4Model(cfg, table).eval()
    with torch.no_grad():
        teacher.decoder.reranker.out.weight.fill_(0.3)
    router = distill_mod.TeacherRouter(teacher, {8: teacher})
    probs_out, _v_out, keys = router.label_records([rec0, rec1], [8, 0], device=torch.device("cpu"))
    assert keys == [8, -1]
    w0 = adapt_batch(distill_mod.merge_frame_records_to_obs([rec0]), device="cpu", config=cfg)
    with torch.no_grad():
        enc0 = teacher.encode(w0)
        ref_lp0 = teacher.decoder.score_sequences(
            enc0,
            seqs0,
            offs0,
            masks0,
            transition_feat=torch.from_numpy(tf0),
            trans_valid=torch.tensor([True]),
        ).log_pi
    np.testing.assert_allclose(probs_out[0], torch.softmax(ref_lp0, dim=0).numpy(), rtol=1e-6, atol=1e-6)

    # 验证 V7 §9.4 teachers_g1.json 解析及异常硬拒绝。
    c_sha = compute_card_ids_sha256(card_ids)
    e_sha = hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    meta = {"card_ids_sha256": c_sha, "embedding_sha256": e_sha}
    base_f = tmp_path / "m1star.inference.safetensors"
    b12_f = tmp_path / "b12.inference.safetensors"
    b05_f = tmp_path / "b05.inference.safetensors"
    save_v4_inference_safetensors(base_f, teacher, card_ids=card_ids, **meta)
    save_v4_inference_safetensors(b12_f, teacher, card_ids=card_ids, **meta)
    save_v4_inference_safetensors(b05_f, teacher, card_ids=card_ids, **meta)
    deck_ids = [f"deck-{i}" for i in range(36)]
    deck_ids[3] = "budapest-05"
    deck_ids[8] = "budapest-12"
    reg_path = tmp_path / "teachers_g1.json"
    reg_payload = {
        "schema": "v7-teachers/1",
        "gen": 1,
        "base": {
            "path": base_f.name,
            "sha256": distill_mod.sha256_file(base_f),
            "feature_set": ["feat4", "trans28.v1"],
        },
        "teachers": {
            "budapest-12": {
                "path": b12_f.name,
                "sha256": distill_mod.sha256_file(b12_f),
                "feature_set": ["feat4", "trans28.v1"],
            },
            "budapest-05": {
                "path": b05_f.name,
                "sha256": distill_mod.sha256_file(b05_f),
                "feature_set": ["feat4", "trans28.v1"],
            },
        },
    }
    reg_path.write_text(json.dumps(reg_payload), encoding="utf-8")
    p_base, s_base, s_specs, exp_fs = distill_mod.parse_teacher_registry(reg_path, deck_ids)
    assert p_base == base_f.resolve()
    assert s_base == distill_mod.sha256_file(base_f)
    assert set(s_specs.keys()) == {3, 8}
    assert exp_fs[8] == ["feat4", "trans28.v1"]

    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(json.dumps({**reg_payload, "schema": "v6"}), encoding="utf-8")
    with pytest.raises(ValueError, match="v7-teachers/1"):
        distill_mod.parse_teacher_registry(bad_schema, deck_ids)


def test_v7_p4_trans28_warmstart_registry_distill_e2e(ext, pack_path, decks_dir, tmp_path, monkeypatch):
    """实包端到端验证 V7 Gen-1 P4：teachers_g1.json + trans28.v1 热启动零误差自检 + D1/D2 + 抽测与续训"""
    monkeypatch.setattr(distill_mod, "bridge", lambda **kw: ext)

    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_transition=True)
    card_ids = list(pool.card_ids)
    deck_ids = list(pool.deck_ids)
    table = load_aligned_card_features(card_ids, struct_features=pool.card_struct_features(), fallback_emb_dim=1024)
    c_sha = compute_card_ids_sha256(card_ids)
    e_sha = hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    meta = {"card_ids_sha256": c_sha, "embedding_sha256": e_sha}

    small_b_cfg = V4ModelConfig.tiny(
        d_model=64,
        d_ff=128,
        nhead=4,
        encoder_layers=2,
        decoder_layers=1,
        transition_dim=28,
    )
    torch.manual_seed(301)
    m1_star = V4Model(small_b_cfg, table).eval()
    with torch.no_grad():
        m1_star.decoder.reranker.out.weight.normal_(0.0, 0.05)
    m1_path = tmp_path / "M1_star_pureB.inference.safetensors"
    save_v4_inference_safetensors(m1_path, m1_star, card_ids=card_ids, **meta)

    torch.manual_seed(302)
    b12_spec = V4Model(small_b_cfg, table).eval()
    with torch.no_grad():
        b12_spec.decoder.reranker.out.weight.normal_(0.0, 0.05)
    b12_path = tmp_path / "b12.inference.safetensors"
    save_v4_inference_safetensors(b12_path, b12_spec, card_ids=card_ids, **meta)

    torch.manual_seed(303)
    b05_spec = V4Model(small_b_cfg, table).eval()
    with torch.no_grad():
        b05_spec.decoder.reranker.out.weight.normal_(0.0, 0.05)
    b05_path = tmp_path / "b05.inference.safetensors"
    save_v4_inference_safetensors(b05_path, b05_spec, card_ids=card_ids, **meta)

    reg_path = tmp_path / "teachers_g1.json"
    reg_path.write_text(
        json.dumps(
            {
                "schema": "v7-teachers/1",
                "gen": 1,
                "base": {
                    "path": str(m1_path),
                    "sha256": distill_mod.sha256_file(m1_path),
                    "feature_set": ["feat4", "trans28.v1"],
                },
                "teachers": {
                    "budapest-12": {
                        "path": str(b12_path),
                        "sha256": distill_mod.sha256_file(b12_path),
                        "feature_set": ["feat4", "trans28.v1"],
                    },
                    "budapest-05": {
                        "path": str(b05_path),
                        "sha256": distill_mod.sha256_file(b05_path),
                        "feature_set": ["feat4", "trans28.v1"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        distill_mod,
        "build_student_config",
        lambda tier, *, card_id_dropout=0.1: replace(small_b_cfg, card_id_dropout=card_id_dropout, transition_dim=0),
    )

    out_dir = tmp_path / "p4_run"
    assert "budapest-12" in deck_ids and "budapest-05" in deck_ids
    common_p4 = [
        "--out-dir",
        str(out_dir),
        "--pack",
        pack_path,
        "--decks",
        decks_dir,
        "--teacher-registry",
        str(reg_path),
        "--tier",
        "tiny",
        "--deck-weight",
        "3.0",
        "--d1-frames",
        "64",
        "--num-envs",
        "1",
        "--unroll-steps",
        "16",
        "--batch-size",
        "4",
        "--min-buffer-frames",
        "4",
        "--buffer-capacity",
        "256",
        "--max-replay",
        "2",
        "--eval-every-frames",
        "160",
        "--eval-pairs",
        "2",
        "--eval-envs",
        "2",
        "--early-stop-winrate",
        "0.0",
        "--snapshot-every-steps",
        "2",
        "--checkpoint-every-steps",
        "2",
        "--log-interval",
        "1",
        "--payment-version",
        "2",
        "--suppress-basic-runes",
        "--fold-equivalent-runes",
        "--device",
        "cpu",
    ]
    distill_mod.main([*common_p4, "--init-student", str(m1_path), "--enable-transition", "--total-frames", "360"])
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["global_step"] >= 1
    assert summary["counters"]["error_games"] == 0
    assert summary["last_eval"] is not None
    assert summary["last_eval"]["eval_error_games"] == 0
    assert summary["early_stopped"] is False
    inf_path = out_dir / "tiny_route.inference.safetensors"
    with safe_open(str(inf_path), framework="pt") as reader:
        inf_meta = dict(reader.metadata() or {})
    assert json.loads(inf_meta["feature_set"]) == ["feat4", "trans28.v1"]
    assert inf_meta["parent_sha256"] == distill_mod.sha256_file(m1_path)
    metric_rows = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert metric_rows and all("delta_l2" in r for r in metric_rows)

    # 验证不传 --enable-transition 时从 latest.pt 续训仍自动恢复 trans28.v1 与 parent_sha256。
    distill_mod.main([*common_p4, "--resume", str(out_dir / "latest.pt"), "--total-frames", "520"])
    summary2 = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary2["global_step"] >= summary["global_step"]
    assert summary2["collected_frames"] >= 520
    assert summary2["counters"]["error_games"] == 0
    with safe_open(str(inf_path), framework="pt") as reader:
        inf_meta2 = dict(reader.metadata() or {})
    assert json.loads(inf_meta2["feature_set"]) == ["feat4", "trans28.v1"]
    assert inf_meta2["parent_sha256"] == distill_mod.sha256_file(m1_path)
