"""验证符文折叠、分层链探索、离线数据读写与 Rust 全让过探针。"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tcg_ai.common.training import (
    AllPassSample,
    ChainSupervisionDataset,
    ForkRankingSample,
    action_family_key,
    extract_leaf_with_masks,
    non_pass_proposal_logq,
    sample_chain_action,
)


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


def test_offline_chain_dataset_roundtrip(ext, pack_path, decks_dir, tmp_path):
    """验证离线评测数据集无损往返，保留全让过标签与分叉动作掩码"""
    _, obs, seqs, masks = _extract_nonforced_real_frame(ext, pack_path, decks_dir, seed=82001)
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
    assert loaded.all_pass[0].category == ap_sample.category


def test_rust_all_pass_outcomes_and_observe_for_slots_binding(ext, pack_path, decks_dir):
    """验证 PyO3 侧 observe_for_slots 与 all_pass_outcomes_for_slots 保持调用序且零副作用"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 3, known_to_viewer=True, fold_equivalent_runes=True)
    pool.reset([(0, 1, 95101), (2, 3, 95102), (4, 5, 95103)])
    sub_before = pool.observe_for_slots([2, 0])
    assert sub_before["slot_ids"].tolist() == [2, 0]
    ap0 = pool.all_pass_outcomes_for_slots([2, 0], 64)
    assert ap0["slot_ids"].tolist() == [2, 0]
    sub_after = pool.observe_for_slots([2, 0])
    np.testing.assert_array_equal(sub_before["frames"], sub_after["frames"])

    hits = 0
    live = [0, 1, 2]
    for _ in range(300):
        if not live or hits >= 6:
            break
        ap = pool.all_pass_outcomes_for_slots(live, 64)
        hit_idxs = [i for i, st in enumerate(ap["status"].tolist()) if st in (0, 1)]
        if hit_idxs:
            hit_slots = [live[i] for i in hit_idxs]
            obs_hit = pool.observe_for_slots(hit_slots)
            assert obs_hit["slot_ids"].tolist() == hit_slots
            hits += len(hit_slots)
        acts = pool.tactical_actions_for_slots(live, temperature=0.4, epsilon=0.02)
        ws, errs, _ = pool.step_resilient_and_fold_forced(acts, 64)
        assert all(e is None for e in errs)
        live = [s for (s, _), w in zip(acts, ws, strict=True) if w is None]
    assert hits > 0
