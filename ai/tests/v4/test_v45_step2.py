"""V4.5 Step 2 核心机制回归测试：等价符文折叠、分层链探索、全 Pass 辅助头、分叉排序与兼容续训。"""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import PrivilegedCritic, V4Model, V4ModelConfig
from tcg_ai.v4.checkpoint import load_v4_inference_safetensors
from tcg_ai.v4.training import (
    AllPassAuxHead,
    AllPassSample,
    ChainSupervisionDataset,
    ForkRankingSample,
    action_family_key,
    compute_all_pass_aux_loss,
    compute_fork_ranking_loss,
    extract_leaf_with_masks,
    non_pass_proposal_logq,
    sample_chain_action,
)
from tcg_ai.v4.training.shards import split_tactical_batch
from tcg_ai.v4.training.stage2_runner import RolloutBatch, run_chunked_rnad_update


def _extract_nonforced_real_frame(ext, pack_path: str, decks_dir: str, seed: int = 81001):
    """在真实环境池中推进至首个至少包含 2 条完整合法叶的决策帧并采集观测与掩码"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True)
    pool.reset([(0, 1, seed)], first_seat=0)
    for _ in range(120):
        batch = pool.observe_and_legal_batch([0], limit=4096)
        assert not batch["errors"]
        if len(batch["model_slots"]) == 1 and batch["exhaustive"][0]:
            seqs = batch["sequences"]
            if len(seqs["offsets"]) - 1 >= 2:
                return pool, batch["observation"], seqs, batch["masks"]
        if len(batch["forced_slots"]):
            wire = batch["forced_paths"][0]
        else:
            s0, s1 = int(batch["sequences"]["offsets"][0]), int(batch["sequences"]["offsets"][1])
            wire = batch["sequences"]["symbols"][s0:s1].tolist()
        winner = pool.step([(0, wire)])[0]
        if winner is not None:
            pool.reset([(0, 1, seed + 1)], first_seat=0)
    raise AssertionError("未能在限定步数内遇到非强制决策帧")


def test_feat4_fold_equivalent_runes_binding(ext, pack_path, decks_dir):
    """验证 Python 绑定层的等价符文折叠开关有效降低总合法叶数且保持零桥接错误"""
    raw = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True, fold_equivalent_runes=False)
    folded = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True, fold_equivalent_runes=True)
    assert raw.fold_equivalent_runes is False
    assert folded.fold_equivalent_runes is True

    init = [(0, 0, 1, 90201), (1, 2, 3, 90202)]
    raw.reset_slots(init, first_seat=0)
    folded.reset_slots(init, first_seat=0)

    def _run_tactical(pool) -> int:
        live = [0, 1]
        leaves = 0
        for _ in range(600):
            if not live:
                break
            batch = pool.observe_and_legal_batch(live, limit=4096)
            assert not batch["errors"]
            leaves += int(len(batch["sequences"]["offsets"]) - 1)
            actions = pool.tactical_actions_for_slots(live, temperature=0.0, epsilon=0.0)
            winners, errs, _ = pool.step_resilient_and_fold_forced(actions, 64)
            assert all(e is None for e in errs)
            live = [slot for (slot, _), w in zip(actions, winners, strict=True) if w is None]
        assert not live
        return leaves

    raw_leaves = _run_tactical(raw)
    folded_leaves = _run_tactical(folded)
    assert folded_leaves < raw_leaves


def test_hierarchical_chain_proposal_family_balance():
    """验证分层动作家族提议给高组合度家族与单叶救招家族分配相等探索质量且精确归一"""
    pass_path = [[0, 1, 0, 0], [0, 0, 0, 0]]
    # 家族 A：Play #7 绑定 20 个不同目标/费用组合；家族 B：Play #9 仅 1 个救招叶。
    fam_a = [[[0, 5, 0, 0], [1, 7, 0, 10], [1, 20 + k, 0, 10], [0, 0, 0, 0]] for k in range(20)]
    fam_b = [[[0, 5, 0, 0], [1, 9, 0, 10], [0, 0, 0, 0]]]
    paths = [pass_path, *fam_a, *fam_b]

    assert len({action_family_key(p) for p in fam_a}) == 1
    assert action_family_key(fam_a[0]) != action_family_key(fam_b[0])

    alts_u, logq_u = non_pass_proposal_logq(paths, proposal_mode="uniform")
    alts_h, logq_h = non_pass_proposal_logq(paths, proposal_mode="hierarchical")
    assert alts_u == alts_h == [False, *([True] * 21)]
    assert math.isinf(logq_h[0]) and logq_h[0] < 0

    q_u = np.exp(np.asarray(logq_u, dtype=np.float64))
    q_h = np.exp(np.asarray(logq_h, dtype=np.float64))
    assert math.isclose(float(q_u.sum()), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(q_h.sum()), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    # 均匀叶提议下家族 B 仅获 1/21；分层家族提议下家族 A 与家族 B 各获 1/2。
    assert math.isclose(float(q_u[-1]), 1.0 / 21.0, rel_tol=1e-12)
    assert math.isclose(float(q_h[1:21].sum()), 0.5, rel_tol=1e-12)
    assert math.isclose(float(q_h[-1]), 0.5, rel_tol=1e-12)

    raw_logits = torch.linspace(-1.0, 1.0, len(paths), dtype=torch.float64)
    log_pi = torch.log_softmax(raw_logits, dim=0)
    eps = 0.2
    gen = torch.Generator().manual_seed(1234)
    act = sample_chain_action(
        log_pi,
        paths,
        is_chain_window=True,
        epsilon_chain=eps,
        proposal_mode="hierarchical",
        generator=gen,
    )
    expected_mu = (1.0 - eps) * math.exp(float(log_pi[act.index])) + eps * float(q_h[act.index])
    assert math.isclose(math.exp(act.behavior_logp), expected_mu, rel_tol=1e-10, abs_tol=1e-12)
    assert math.isclose(act.ratio, math.exp(float(log_pi[act.index])) / expected_mu, rel_tol=1e-10)

    with pytest.raises(ValueError, match="proposal_mode"):
        non_pass_proposal_logq(paths, proposal_mode="invalid")


def test_all_pass_aux_head_three_way_rule_and_zero_abi_impact(make_model, packed_world):
    """验证全 Pass 辅助头不改动 V4Model 权重契约、梯度可达共享主干，且可救帧不压低公开价值头"""
    model = make_model(32, seed=7)
    base_keys = list(model.state_dict().keys())
    aux_head = AllPassAuxHead(model.config)
    assert list(model.state_dict().keys()) == base_keys

    obs = packed_world(n=12, request=71, viewer=0)
    rescuable = AllPassSample(
        frame_id="rescuable_0",
        source_seed=1,
        category="opp_lethal_rescuable",
        obs=obs,
        opp_lethal_on_pass=1.0,
        own_lethal_on_pass=0.0,
        score_swing=-0.25,
        provably_lost_public=False,
    )
    provably_lost = AllPassSample(
        frame_id="lost_0",
        source_seed=2,
        category="opp_lethal_provably_lost",
        obs=obs,
        opp_lethal_on_pass=1.0,
        own_lethal_on_pass=0.0,
        score_swing=-0.25,
        provably_lost_public=True,
    )

    # 1) 仅可救帧：必须对共享编码器产生有效梯度，但严禁向主公开价值头施加压低梯度。
    model.zero_grad(set_to_none=True)
    aux_head.zero_grad(set_to_none=True)
    loss_r, stats_r = compute_all_pass_aux_loss(
        model,
        aux_head,
        [rescuable],
        device=torch.device("cpu"),
        provably_lost_pub_weight=0.5,
    )
    loss_r.backward()
    assert stats_r["loss_all_pass_aux"] > 0.0
    assert stats_r["loss_all_pass_pub_lost"] == 0.0
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.encoder.layers.parameters())
    assert all(p.grad is None for p in model.encoder.value_head.parameters())

    # 2) 公开不可挽救必败帧：激活主公开价值头的低目标监督。
    model.zero_grad(set_to_none=True)
    aux_head.zero_grad(set_to_none=True)
    loss_l, stats_l = compute_all_pass_aux_loss(
        model,
        aux_head,
        [provably_lost],
        device=torch.device("cpu"),
        provably_lost_pub_weight=0.5,
    )
    loss_l.backward()
    assert stats_l["loss_all_pass_pub_lost"] > 0.0
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in model.encoder.value_head.parameters())


def test_chain_supervision_dataset_roundtrip_and_fork_ranking(ext, pack_path, decks_dir, tmp_path):
    """验证监督数据集无损磁盘往返、按类均衡抽样以及配对分叉排序损失单调拉开首选优势"""
    pool, obs, seqs, masks = _extract_nonforced_real_frame(ext, pack_path, decks_dir, seed=82001)
    p0, m0, l0 = extract_leaf_with_masks(seqs, masks, 0)
    p1, m1, l1 = extract_leaf_with_masks(seqs, masks, 1)

    ap_sample = AllPassSample(
        frame_id="real_frame_0",
        source_seed=82001,
        category="neutral_clear",
        obs=obs,
        opp_lethal_on_pass=0.0,
        own_lethal_on_pass=0.0,
        score_swing=0.0,
        provably_lost_public=False,
    )
    fk_sample = ForkRankingSample(
        frame_id="real_frame_0",
        source_seed=82001,
        category="target_choice",
        obs=obs,
        preferred_path=p0,
        preferred_mask_syms=m0,
        preferred_mask_lens=l0,
        disfavored_path=p1,
        disfavored_mask_syms=m1,
        disfavored_mask_lens=l1,
        weight=1.0,
        margin=2.0,
    )
    ds = ChainSupervisionDataset([ap_sample], [fk_sample])
    out_dir = tmp_path / "sup"
    ds.save(out_dir, extra_meta={"split": "unit_test"})
    loaded = ChainSupervisionDataset.load(out_dir)

    assert len(loaded.all_pass) == 1 and len(loaded.forks) == 1
    np.testing.assert_array_equal(loaded.forks[0].preferred_path, p0)
    np.testing.assert_array_equal(loaded.forks[0].disfavored_mask_syms, m1)
    assert len(loaded.sample_all_pass(4, random.Random(1))) == 4
    assert len(loaded.sample_forks(3, random.Random(2))) == 3

    table = load_aligned_card_features(
        pool.card_ids, fallback_emb_dim=1024, struct_features=pool.card_struct_features()
    )
    torch.manual_seed(11)
    model = V4Model(V4ModelConfig.tiny(), table)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    init_loss, _ = compute_fork_ranking_loss(model, loaded.forks, device=torch.device("cpu"))
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        loss, stats = compute_fork_ranking_loss(model, loaded.forks, device=torch.device("cpu"))
        loss.backward()
        opt.step()
    final_loss, final_stats = compute_fork_ranking_loss(model, loaded.forks, device=torch.device("cpu"))
    assert float(final_loss.item()) < float(init_loss.item())
    assert final_stats["fork_rank_acc"] == 1.0


def test_chunked_rnad_update_with_chain_supervision(ext, pack_path, decks_dir):
    """验证 run_chunked_rnad_update 联合融合全 Pass 辅助头与分叉排序损失并保持参数有限更新"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True, enable_privileged=True)
    pool.reset_slots([(0, 0, 1, 83001), (1, 2, 3, 83002)])
    steps_recs, steps_priv = [], []
    actors = np.zeros((2, 2), dtype=np.int64)
    for t in range(2):
        tac = pool.tactical_observe_and_decide(
            temperature=0.6, epsilon=0.05, legacy=False, use_slot_personas=True, max_teacher_paths=1
        )
        recs = [rec for _, rec in split_tactical_batch(tac)]
        priv_raw = pool.observe_privileged_for_slots([0, 1], top_k=3)
        offs = priv_raw["offsets"]
        p_row = [priv_raw["cards"][int(offs[i]) : int(offs[i + 1])].copy() for i in range(2)]
        steps_recs.append(recs)
        steps_priv.append(p_row)
        actors[t] = [r.actor for r in recs]
        actions = [
            (i, (recs[i].step_path if recs[i].step_path is not None else recs[i].path_symbols).tolist())
            for i in range(2)
        ]
        pool.step_resilient_and_fold_forced(actions, 32)

    boot_tac = pool.tactical_observe_and_decide(
        temperature=0.6, epsilon=0.05, legacy=False, use_slot_personas=True, max_teacher_paths=1
    )
    boot_recs = [rec for _, rec in split_tactical_batch(boot_tac)]
    boot_priv_raw = pool.observe_privileged_for_slots([0, 1], top_k=3)
    b_offs = boot_priv_raw["offsets"]
    boot_priv = [boot_priv_raw["cards"][int(b_offs[i]) : int(b_offs[i + 1])].copy() for i in range(2)]

    rollout = RolloutBatch(
        steps=steps_recs,
        privileged=steps_priv,
        behavior_logp=np.full((2, 2), -0.5, dtype=np.float32),
        rewards=np.zeros((2, 2), dtype=np.float32),
        done=np.zeros((2, 2), dtype=np.bool_),
        actors=actors,
        policy_mask=np.ones((2, 2), dtype=np.bool_),
        valid_mask=np.ones((2, 2), dtype=np.bool_),
        next_records=boot_recs,
        next_privileged=boot_priv,
        next_actors=np.asarray([r.actor for r in boot_recs], dtype=np.int64),
        next_valid=np.ones(2, dtype=np.bool_),
    )

    _, obs, seqs, masks = _extract_nonforced_real_frame(ext, pack_path, decks_dir, seed=83003)
    p0, m0, l0 = extract_leaf_with_masks(seqs, masks, 0)
    p1, m1, l1 = extract_leaf_with_masks(seqs, masks, 1)
    ap = [AllPassSample("ap0", 83003, "opp_lethal_provably_lost", obs, 1.0, 0.0, -0.25, True)]
    fk = [ForkRankingSample("ap0", 83003, "hostile_save", obs, p0, m0, l0, p1, m1, l1, 1.0, 2.0)]

    table = load_aligned_card_features(
        pool.card_ids, fallback_emb_dim=1024, struct_features=pool.card_struct_features()
    )
    cfg = V4ModelConfig.tiny()
    model = V4Model(cfg, table)
    reg_net = V4Model(cfg, table)
    reg_net.load_state_dict(model.state_dict())
    critic = PrivilegedCritic(cfg)
    aux_head = AllPassAuxHead(cfg)
    opt = torch.optim.AdamW([*model.parameters(), *critic.parameters()], lr=1e-3)
    aux_opt = torch.optim.AdamW(aux_head.parameters(), lr=1e-3)
    before = aux_head.q_aux.detach().clone()

    stats = run_chunked_rnad_update(
        model,
        reg_net,
        critic,
        opt,
        rollout,
        device=torch.device("cpu"),
        chunk_steps=1,
        all_pass_head=aux_head,
        all_pass_optimizer=aux_opt,
        all_pass_samples=ap,
        all_pass_weight=0.25,
        provably_lost_pub_weight=0.5,
        fork_samples=fk,
        fork_rank_weight=0.25,
    )
    assert math.isfinite(stats["loss_total"])
    assert stats["loss_all_pass_aux"] > 0.0
    assert stats["loss_all_pass_pub_lost"] > 0.0
    assert stats["loss_fork_rank"] > 0.0
    assert not torch.equal(aux_head.q_aux.detach(), before)


def test_stage2_v45_flags_and_legacy_resume_e2e(ext, pack_path, decks_dir, tmp_path):
    """实包端到端验证从无辅助头旧断点无缝续训到 V4.5 全量特性并导出兼容推理权重"""
    pool, obs, seqs, masks = _extract_nonforced_real_frame(ext, pack_path, decks_dir, seed=84001)
    p0, m0, l0 = extract_leaf_with_masks(seqs, masks, 0)
    p1, m1, l1 = extract_leaf_with_masks(seqs, masks, 1)
    sup_dir = tmp_path / "chain_sup"
    ChainSupervisionDataset(
        all_pass_samples=[
            AllPassSample("f0", 84001, "opp_lethal_rescuable", obs, 1.0, 0.0, -0.25, False),
            AllPassSample("f1", 84002, "opp_lethal_provably_lost", obs, 1.0, 0.0, -0.25, True),
        ],
        fork_samples=[ForkRankingSample("f0", 84001, "hostile_save", obs, p0, m0, l0, p1, m1, l1, 1.0, 2.0)],
    ).save(sup_dir)

    scripts = Path(__file__).resolve().parents[2] / "scripts/v4"
    s2_dir = tmp_path / "stage2_v45"

    def _run(cmd: list[str]) -> None:
        subprocess.run([sys.executable, "-B", "-W", "error::UserWarning", *cmd], check=True, timeout=360)

    # 第一段：模拟 V4.4 旧断点（无 all_pass_aux / 无 exploiter.target_net）。
    _run(
        [
            str(scripts / "train_v4_stage2_rnad.py"),
            "--out-dir",
            str(s2_dir),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--tier",
            "tiny",
            "--enable-league",
            "--exploiter-update-ratio",
            "0.5",
            "--exploiter-reset-interval",
            "1",
            "--num-envs",
            "2",
            "--unroll-steps",
            "2",
            "--learner-chunk-steps",
            "1",
            "--total-updates",
            "2",
            "--reg-update-interval",
            "2",
            "--snapshot-interval",
            "2",
            "--checkpoint-interval",
            "2",
            "--log-interval",
            "1",
            "--value-batch",
            "4",
            "--device",
            "cpu",
        ]
    )
    legacy_ckpt = torch.load(s2_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert "all_pass_aux" not in legacy_ckpt

    # 第二段：从旧断点热切开启全部 V4.5 Step 2 新机制续训至 u4。
    _run(
        [
            str(scripts / "train_v4_stage2_rnad.py"),
            "--out-dir",
            str(s2_dir),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--tier",
            "tiny",
            "--resume",
            str(s2_dir / "latest.pt"),
            "--enable-league",
            "--exploiter-update-ratio",
            "0.5",
            "--exploiter-reset-interval",
            "1",
            "--exploiter-start-update",
            "3",
            "--exploiter-freeze-target",
            "--fold-equivalent-runes",
            "--proposal-mode",
            "hierarchical",
            "--chain-supervision-dir",
            str(sup_dir),
            "--all-pass-aux-weight",
            "0.25",
            "--all-pass-batch",
            "2",
            "--all-pass-interval",
            "1",
            "--fork-rank-weight",
            "0.25",
            "--fork-rank-batch",
            "1",
            "--fork-rank-interval",
            "1",
            "--num-envs",
            "2",
            "--unroll-steps",
            "2",
            "--learner-chunk-steps",
            "1",
            "--total-updates",
            "4",
            "--reg-update-interval",
            "2",
            "--snapshot-interval",
            "2",
            "--checkpoint-interval",
            "2",
            "--log-interval",
            "1",
            "--value-batch",
            "4",
            "--device",
            "cpu",
        ]
    )
    new_ckpt = torch.load(s2_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert "all_pass_aux" in new_ckpt
    assert "target_net" in new_ckpt["exploiter"]

    rows = [
        json.loads(line) for line in (s2_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    u4 = next(r for r in rows if int(r["update"]) == 4)
    assert u4["loss_all_pass_aux"] > 0.0
    assert u4["loss_fork_rank"] > 0.0

    # 校验导出的推理权重严格保持标准 feat4 ABI（不含辅助头参数），可被原版 V4Model 无损加载。
    table = load_aligned_card_features(
        pool.card_ids, fallback_emb_dim=1024, struct_features=pool.card_struct_features()
    )
    emb_sha = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    reloaded = V4Model(V4ModelConfig.tiny(), table)
    load_v4_inference_safetensors(
        s2_dir / "snapshots/rnad_u000004.inference.safetensors",
        reloaded,
        card_ids_sha256=compute_card_ids_sha256(pool.card_ids),
        embedding_sha256=emb_sha,
    )
