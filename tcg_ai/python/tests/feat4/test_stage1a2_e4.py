"""V7 阶段 1A.2 E4 协同续招首访、错包拦截、暗区零泄漏与置换消融单测"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from tcg_ai.common.assets import CONFIG_DIR
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import action_names, split_paths

CASES = json.loads((Path(__file__).parent / "fixtures/transitions.json").read_text(encoding="utf-8"))
SIDECAR_MAGIC = b"TCGSYN01"


def build_test_sidecar_bytes(pack_sha256_hex: str, card_ids: list[str], pairs: list[tuple[str, str, int]]) -> bytes:
    """构造绑定指定卡包摘要与卡序的内存测试协同侧车字节流

    Args:
        pack_sha256_hex: 目标卡包 64 位十六进制 SHA-256 摘要。
        card_ids: 与卡包严格对齐的有序卡牌 ID 列表。
        pairs: 需要置位的有向边列表，每项为 (源卡 ID, 目标卡 ID, 16 位掩码)。

    Returns:
        符合 TCGSYN01 二进制规范的侧车字节串。
    """
    n = len(card_ids)
    index = {cid: idx for idx, cid in enumerate(card_ids)}
    matrix = np.zeros((n, n), dtype="<u2")
    for src, dst, mask in pairs:
        if src in index and dst in index:
            matrix[index[src], index[dst]] |= np.uint16(mask)
    meta = {
        "game_id": "riftbound",
        "pack_sha256": pack_sha256_hex,
        "card_count": n,
        "card_ids": card_ids,
        "suppressed_rules_mask": [0] * n,
        "has_escape_hatch": [False] * n,
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    raw_sha = bytes.fromhex(pack_sha256_hex)
    header = struct.pack("<8sI32sII", SIDECAR_MAGIC, 1, raw_sha, n, len(meta_bytes))
    return header + meta_bytes + matrix.tobytes()


def _advance_to_yi_req7(ext, pack_path: str, decks_dir: str):
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        1,
        known_to_viewer=True,
        fold_equivalent_runes=True,
        skip_forced=True,
    )
    pool.reset([(14, 31, 1)], first_seat=0)
    for _ in range(20):
        obs = pool.observe()
        req = int(obs["frames"][0, 1])
        if req == 7:
            return pool
        seqs = pool.legal_sequences(0, 4096)
        names = action_names(obs, seqs, pool.card_ids)
        idx = next(
            (
                j
                for j, n in enumerate(names)
                if n.startswith("Play") and ("master-yi-tempered" in n or "riven-deserter" in n)
            ),
            0,
        )
        pool.step([(0, split_paths(seqs)[idx].tolist())])
    raise AssertionError("未能推进至剑圣 req 7 起点")


def _run_synthetic_waves(search, pool, *, prefer_keyword: str = "elnuk-herd", root_value: float = 0.25):
    while not search.is_done():
        wave = search.observe_leaves()
        rows = wave["rows"]
        if not rows and search.is_done():
            break
        offsets = wave["sequence_offsets"]
        all_names = action_names(wave["observation"], wave["sequences"], pool.card_ids) if int(offsets[-1]) > 0 else []
        replies = []
        for row_idx, (slot, leaf_id, kind, width, _, _) in enumerate(rows):
            assert kind == "enumerate"
            start, end = int(offsets[row_idx]), int(offsets[row_idx + 1])
            names = all_names[start:end]
            # 让常规铺场或首项拿高先验，魅惑拿极低先验 1e-7，检验协同续招首访与 Q 零污染。
            hi_idx = next((j for j, n in enumerate(names) if prefer_keyword in n and n.startswith("Play")), 0)
            probs = np.full(width, 1.0e-7, dtype=np.float64)
            for j, name in enumerate(names):
                if "charm" not in name and j != hi_idx:
                    probs[j] = 1.0e-3
            probs[hi_idx] = max(1.0 - float(probs.sum()) + float(probs[hi_idx]), 0.5)
            probs /= probs.sum()
            viewer = int(wave["observation"]["frames"][row_idx, 0])
            val = root_value if viewer == 0 else -root_value
            replies.append((slot, leaf_id, val, np.log(probs).astype(np.float32).tolist(), []))
        search.apply_leaf_evaluations(replies)


def test_e4_off_mode_bit_exact_and_budget_validation(ext, pack_path, decks_dir, tmp_path):
    """验证关闭态有无侧车逐位一致，且错包摘要与非法参数组合立即拒绝"""
    lock = json.loads((CONFIG_DIR / "evaluation_lock.json").read_text(encoding="utf-8"))
    pack_sha = lock["main_pack"]["sha256"]
    pool = _advance_to_yi_req7(ext, pack_path, decks_dir)
    sidecar_file = tmp_path / "valid.synergy.bin"
    sidecar_file.write_bytes(
        build_test_sidecar_bytes(
            pack_sha,
            list(pool.card_ids),
            [("riftbound:charm", "riftbound:riven-deserter", 1 << 8)],
        )
    )

    bad_sha = ("0" if pack_sha[0] != "0" else "f") + pack_sha[1:]
    bad_file = tmp_path / "bad_sha.synergy.bin"
    bad_file.write_bytes(build_test_sidecar_bytes(bad_sha, list(pool.card_ids), []))

    with pytest.raises(ValueError, match="pack_sha256 mismatch"):
        ext.Feat4MctsBatchSearch(pool, [0], num_worlds=1, seed=100, synergy_sidecar=str(bad_file))

    with pytest.raises(ValueError, match="synergy_permute_seed requires synergy_sidecar"):
        ext.Feat4MctsBatchSearch(pool, [0], num_worlds=1, seed=100, synergy_permute_seed=20261218)

    with pytest.raises(ValueError):
        ext.Feat4MctsBatchSearch(pool, [0], num_worlds=1, seed=100, options={"synergy_quota": 65})

    base_opts = {
        "sims_per_world": 16,
        "exploration": "first_visit",
        "first_budget": 10,
        "unified_fold": True,
        "skip_forced": True,
        "local_parameters": True,
        "fast_pass": 8,
        "deadline_ms": 30000,
        "synergy_continuation": False,
    }
    s_none = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=2, seed=100, options=base_opts)
    _run_synthetic_waves(s_none, pool)
    res_none = s_none.finish()[0]
    tree_none = s_none.diagnostic_tree()

    s_off_with_sc = ext.Feat4MctsBatchSearch(
        pool,
        [0],
        num_worlds=2,
        seed=100,
        options=base_opts,
        synergy_sidecar=str(sidecar_file),
    )
    _run_synthetic_waves(s_off_with_sc, pool)
    res_off = s_off_with_sc.finish()[0]
    tree_off = s_off_with_sc.diagnostic_tree()

    assert res_none["best_action"] == res_off["best_action"]
    assert res_none["per_world_visits"] == res_off["per_world_visits"]
    assert res_none["per_world_q"] == res_off["per_world_q"]
    np.testing.assert_array_equal(res_none["log_pi"], res_off["log_pi"])
    np.testing.assert_array_equal(res_none["prior"], res_off["prior"])
    np.testing.assert_array_equal(res_none["improved_policy"], res_off["improved_policy"])
    assert tree_none == tree_off


def test_e4_yi_req13_synergy_quota_hits_low_prior_charm_without_q_pollution(ext, pack_path, decks_dir, tmp_path):
    """在二招主阶段预算紧缩时验证协同保护名额命中低先验魅惑且不污染 log_pi 与 Q"""
    lock = json.loads((CONFIG_DIR / "evaluation_lock.json").read_text(encoding="utf-8"))
    pack_sha = lock["main_pack"]["sha256"]
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        1,
        known_to_viewer=True,
        fold_equivalent_runes=True,
        skip_forced=True,
    )
    pool.reset([(14, 31, 1)], first_seat=0)
    for wire in CASES["yi"]["history"]:
        assert pool.step([(0, wire)]) == [None]
    assert int(pool.observe()["frames"][0, 1]) == 13

    # charm -> riven-deserter 具有 ANSWERS_FWD (bit 8)。
    sidecar_file = tmp_path / "yi.synergy.bin"
    sidecar_file.write_bytes(
        build_test_sidecar_bytes(
            pack_sha,
            list(pool.card_ids),
            [("riftbound:charm", "riftbound:riven-deserter", 1 << 8)],
        )
    )

    # 仅给 first_budget=3、sims_per_world=4（至少保留 1 次常规 PUCT）：
    # 关闭协同续招时前 3 次首访被高先验常规动作占满，极低先验 charm 为 0 访问；
    # 开启协同续招与 synergy_quota=2 时，charm 作为 Tier 1 公开威胁解场进入首位保护名额。
    opts_a0 = {
        "sims_per_world": 4,
        "exploration": "first_visit",
        "first_budget": 3,
        "unified_fold": True,
        "skip_forced": True,
        "local_parameters": True,
        "deadline_ms": 30000,
        "synergy_continuation": False,
    }
    s_a0 = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=1, seed=100, options=opts_a0)
    _run_synthetic_waves(s_a0, pool, root_value=0.375)
    r_a0 = s_a0.finish()[0]
    names = action_names(pool.observe(), r_a0["actions"], pool.card_ids)
    charm_indices = [i for i, n in enumerate(names) if "charm" in n and n.startswith("Play")]
    assert charm_indices
    assert sum(r_a0["per_world_visits"][0][i] for i in charm_indices) == 0

    opts_a1 = dict(opts_a0, synergy_continuation=True, synergy_quota=2)
    s_a1 = ext.Feat4MctsBatchSearch(
        pool,
        [0],
        num_worlds=1,
        seed=100,
        options=opts_a1,
        synergy_sidecar=str(sidecar_file),
    )
    _run_synthetic_waves(s_a1, pool, root_value=0.375)
    r_a1 = s_a1.finish()[0]
    assert sum(r_a1["per_world_visits"][0][i] for i in charm_indices) >= 1

    # 严格零污染断言：原始 log_pi / prior 完全未变，所有已访问边 Q 精确等于回传值 0.375。
    np.testing.assert_array_equal(r_a1["log_pi"], r_a0["log_pi"])
    np.testing.assert_array_equal(r_a1["prior"], r_a0["prior"])
    for visits, q_val in zip(r_a1["per_world_visits"][0], r_a1["per_world_q"][0], strict=True):
        assert math.isclose(q_val, 0.375, rel_tol=0.0, abs_tol=1e-6), (visits, q_val)

    # 置换消融确定性断言：同种子两次运行逐位一致。
    s_perm1 = ext.Feat4MctsBatchSearch(
        pool,
        [0],
        num_worlds=1,
        seed=100,
        options=opts_a1,
        synergy_sidecar=str(sidecar_file),
        synergy_permute_seed=20261218,
    )
    _run_synthetic_waves(s_perm1, pool, root_value=0.375)
    r_perm1 = s_perm1.finish()[0]

    s_perm2 = ext.Feat4MctsBatchSearch(
        pool,
        [0],
        num_worlds=1,
        seed=100,
        options=opts_a1,
        synergy_sidecar=str(sidecar_file),
        synergy_permute_seed=20261218,
    )
    _run_synthetic_waves(s_perm2, pool, root_value=0.375)
    r_perm2 = s_perm2.finish()[0]
    assert r_perm1["per_world_visits"] == r_perm2["per_world_visits"]


def test_e4_hidden_zone_17_worlds_zero_leakage(ext, pack_path, decks_dir, tmp_path):
    """置换对手隐藏手牌、暗置盖牌与双方未知牌库 17 个世界，协同搜索展开与输出差必须为 0"""
    lock = json.loads((CONFIG_DIR / "evaluation_lock.json").read_text(encoding="utf-8"))
    pack_sha = lock["main_pack"]["sha256"]

    deck_dir = tmp_path / "decks"
    deck_dir.mkdir()
    for name in ("budapest-master-yi", "manila-riven"):
        source = Path(decks_dir) / f"{name}.json"
        raw = source.read_text(encoding="utf-8").replace("riftbound:first-mate", "riftbound:block")
        (deck_dir / source.name).write_text(raw, encoding="utf-8")

    pool = ext.Feat4EnvPool(
        pack_path,
        str(deck_dir),
        17,
        known_to_viewer=True,
        enable_privileged=True,
        fold_equivalent_runes=True,
        skip_forced=True,
    )
    pool.reset_slots([(0, 0, 1, 1)], first_seat=0)
    for wire in CASES["yi"]["history"]:
        assert pool.step([(0, wire)]) == [None]
    # 盖伏一张暗置牌并交回合给对手，使当前行动席面临对手暗置牌 + 隐藏手牌 + 未知牌库。
    for verb in ("HideOrSet", "EndTurn"):
        b = pool.observe_and_legal_batch([0], limit=4096)
        names = action_names(b["observation"], b["sequences"], pool.card_ids)
        idx = next(i for i, name in enumerate(names) if name.startswith(verb))
        assert pool.step([(0, split_paths(b["sequences"])[idx].tolist())]) == [None]

    pool.diagnostic_worlds(0, list(range(16)))
    slots = list(range(17))
    priv = pool.observe_privileged_for_slots(slots, 50)
    worlds = np.split(priv["cards"], priv["offsets"][1:-1].astype(int))
    for kind, own in ((0, 0), (1, 0), (2, 0), (2, 1)):
        variants = {w[(w[:, 1] == kind) & (w[:, 2] == own), 0].tobytes() for w in worlds}
        assert len(variants) > 1, (kind, own)

    # 构造覆盖多张卡牌的稠密测试侧车，确保若误读任何隐藏卡号必触发排序差异。
    cids = list(pool.card_ids)
    dense_pairs = [
        (cids[i], cids[(i * 7 + 3) % len(cids)], (1 << 0) | (1 << 8) | (1 << 11)) for i in range(0, len(cids), 3)
    ]
    sc_path = tmp_path / "privacy.synergy.bin"
    sc_path.write_bytes(build_test_sidecar_bytes(pack_sha, cids, dense_pairs))

    opts = {
        "sims_per_world": 8,
        "max_depth": 1,
        "exploration": "first_visit",
        "first_budget": 6,
        "synergy_continuation": True,
        "synergy_quota": 4,
        "synergy_dfs_proposal": True,
        "unified_fold": True,
        "skip_forced": True,
        "deadline_ms": 30000,
    }
    reference = None
    ref_tree = None
    for slot in slots:
        # 固定相同 seed（内部按 seed + slot 偏移，因此传入 5000 - slot 令每槽有效种子恒为 5000）。
        s = ext.Feat4MctsBatchSearch(
            pool,
            [slot],
            num_worlds=2,
            seed=5000 - slot,
            options=opts,
            synergy_sidecar=str(sc_path),
        )
        while not s.is_done():
            wave = s.observe_leaves()
            rows = wave["rows"]
            if not rows and s.is_done():
                break
            replies = []
            for r_slot, leaf_id, kind, width, _, _ in rows:
                assert kind == "enumerate"
                weights = np.exp(-0.25 * np.arange(width, dtype=np.float64))
                weights /= weights.sum()
                replies.append((r_slot, leaf_id, 0.125, np.log(weights).astype(np.float32).tolist(), []))
            s.apply_leaf_evaluations(replies)
        out = s.finish()[0]
        tree = s.diagnostic_tree()[0][1]
        if reference is None:
            reference = out
            ref_tree = tree
        else:
            assert out["best_action"] == reference["best_action"]
            assert out["per_world_visits"] == reference["per_world_visits"]
            np.testing.assert_array_equal(out["improved_policy"], reference["improved_policy"])
            np.testing.assert_array_equal(out["q_means"], reference["q_means"])
            assert tree == ref_tree


def test_e4_eval_script_stratified_sampling_and_ood_guard(monkeypatch):
    """验证评测脚本按边长 3/4/5 分层确定性抽样且未显式确认时拒绝触碰 OOD 留出集"""
    import sys

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    import tcg_ai.games.riftbound.evaluation.evaluate_search as e4_eval

    synthetic_problems = (
        [{"problem_id": f"p3_{i:03d}", "chain_edge_count": 3} for i in range(50)]
        + [{"problem_id": f"p4_{i:02d}", "chain_edge_count": 4} for i in range(6)]
        + [{"problem_id": "p5_00", "chain_edge_count": 5}]
    )
    sampled_a = e4_eval.sample_stratified_tournament_problems(synthetic_problems, target_total=20, seed=20261218)
    sampled_b = e4_eval.sample_stratified_tournament_problems(synthetic_problems, target_total=20, seed=20261218)
    assert sampled_a == sampled_b
    assert len(sampled_a) == 20
    assert sum(p["chain_edge_count"] == 5 for p in sampled_a) == 1
    assert sum(p["chain_edge_count"] == 4 for p in sampled_a) == 6
    assert sum(p["chain_edge_count"] == 3 for p in sampled_a) == 13

    arms = e4_eval.build_arms(4, include_a3=True)
    assert [a.name for a in arms] == ["A0_baseline", "A1_synergy_fv", "A2_synergy_perm", "A3_synergy_dfs"]

    monkeypatch.setattr(sys, "argv", ["tcg_ai.games.riftbound.evaluation.evaluate_search", "--suites", "suite3_ood"])
    with pytest.raises(ValueError, match="confirm-frozen-ood"):
        e4_eval.main()
