"""高复杂度必胜残局快照、牌库变异、隔离热重开、精确世界搜索与回放自检回归测试"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "ai/scripts/v7") not in sys.path:
    sys.path.insert(0, str(ROOT / "ai/scripts/v7"))

from endgame_common import (  # noqa: E402
    ENDGAME_RULES,
    PvStep,
    VerifiedPuzzle,
    describe_wire_action,
    verify_endgame_dataset_replay,
    write_endgame_dataset,
)

from tcg_ai.v4.inference import evaluate_mcts_wave  # noqa: E402


def _assert_obs_bit_exact(obs_a: dict, obs_b: dict) -> None:
    """断言两份 feat4 公开观察字典逐键、逐位完全一致（max_abs_diff == 0.0）"""
    keys_a = {k for k in obs_a if k not in ("slot_ids", "winners")}
    keys_b = {k for k in obs_b if k not in ("slot_ids", "winners")}
    assert keys_a == keys_b
    for key in sorted(keys_a):
        va, vb = obs_a[key], obs_b[key]
        if isinstance(va, np.ndarray):
            assert va.shape == vb.shape, f"shape mismatch on {key}"
            assert va.dtype == vb.dtype, f"dtype mismatch on {key}"
            if va.size > 0 and np.issubdtype(va.dtype, np.number):
                assert float(np.max(np.abs(va.astype(np.float64) - vb.astype(np.float64)))) == 0.0
            assert np.array_equal(va, vb), f"value mismatch on {key}"
        else:
            assert va == vb, f"scalar mismatch on {key}"


def _advance_tactical(pool, slot: int, steps: int) -> None:
    for _ in range(steps):
        info = pool.active_actors()
        if slot not in info["slot_ids"].tolist():
            break
        replies = pool.tactical_actions_for_slots([slot], temperature=0.1, epsilon=0.0)
        if not replies:
            break
        pool.step(replies)


def _priv_partitions(pool, slot: int) -> tuple[list[int], list[int], list[int], list[int]]:
    batch = pool.observe_privileged_for_slots([slot], top_k=64)
    cards = batch["cards"]
    opp_hand = [int(r[0]) for r in cards if int(r[1]) == 0]
    opp_concealed = [int(r[0]) for r in cards if int(r[1]) == 1]
    own_deck = [int(r[0]) for r in cards if int(r[1]) == 2 and int(r[2]) == 1]
    opp_deck = [int(r[0]) for r in cards if int(r[1]) == 2 and int(r[2]) == 0]
    return opp_hand, opp_concealed, own_deck, opp_deck


def test_snapshot_save_load_exact_and_lossless_continuation(ext, pack_path, decks_dir):
    """快照落盘后可跨池无损恢复精确物理状态，并保证后续多步演进完全确定一致"""
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        3,
        known_to_viewer=True,
        enable_privileged=True,
        **ENDGAME_RULES.pool_kwargs(),
    )
    pool.reset([(0, 1, 12345), (0, 1, 12345), (0, 1, 12345)])
    _advance_tactical(pool, 0, 26)
    assert 0 in pool.active_actors()["slot_ids"].tolist()

    blob = pool.save_snapshot(0)
    assert isinstance(blob, bytes) and blob.startswith(b"TCGENDG\0")
    obs_before = pool.observe_for_slots([0])
    meta_before = pool.endgame_metrics_for_slots([0])[0]

    # 篡改任意 1 比特均应被校验和拒绝。
    tampered = bytearray(blob)
    tampered[20] ^= 0x01
    with pytest.raises(ValueError, match="checksum"):
        pool.load_snapshot_exact(1, bytes(tampered))

    pool.load_snapshot_exact(1, blob)
    obs_after = pool.observe_for_slots([1])
    meta_after = pool.endgame_metrics_for_slots([1])[0]
    _assert_obs_bit_exact(obs_before, obs_after)
    assert meta_after["exact_state_fingerprint"] == meta_before["exact_state_fingerprint"]
    assert meta_after["deck_orders_sha256"] == meta_before["deck_orders_sha256"]

    # 多步确定性续演对比。
    for _ in range(10):
        live = set(pool.active_actors()["slot_ids"].tolist())
        if 0 not in live:
            assert 1 not in live
            break
        r0 = pool.tactical_actions_for_slots([0], temperature=0.0, epsilon=0.0)
        r1 = pool.tactical_actions_for_slots([1], temperature=0.0, epsilon=0.0)
        assert r0[0][1] == r1[0][1]
        w, errs = pool.step_resilient([r0[0], r1[0]])
        assert errs == [None, None] and w[0] == w[1]
        if w[0] is None:
            ms = pool.endgame_metrics_for_slots([0, 1])
            assert ms[0]["exact_state_fingerprint"] == ms[1]["exact_state_fingerprint"]


def test_deck_order_mutation_invariants_way_b_and_way_a(ext, pack_path, decks_dir):
    """牌库变异前后公开观察张量逐位一致（max_abs_diff == 0.0），卡表多重集守恒且精确牌库序发生改变"""
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        4,
        known_to_viewer=True,
        enable_privileged=True,
        **ENDGAME_RULES.pool_kwargs(),
    )
    pool.reset([(2, 5, 54321), (2, 5, 54321), (2, 5, 54321), (2, 5, 54321)])
    _advance_tactical(pool, 0, 24)
    assert 0 in pool.active_actors()["slot_ids"].tolist()

    obs_before = pool.observe_for_slots([0])
    meta_before = pool.endgame_metrics_for_slots([0])[0]
    hand_b, conc_b, own_deck_b, opp_deck_b = _priv_partitions(pool, 0)

    # 方式 B：仅重排未揭示牌库内部顺序，手牌与暗置完全不变。
    changed_b = pool.mutate_slot_deck_order(0, 1, 77777, 88888, include_rune_decks=False)
    assert changed_b is True
    obs_b = pool.observe_for_slots([1])
    meta_b = pool.endgame_metrics_for_slots([1])[0]
    _assert_obs_bit_exact(obs_before, obs_b)
    hand_a, conc_a, own_deck_a, opp_deck_a = _priv_partitions(pool, 1)
    assert hand_a == hand_b
    assert conc_a == conc_b
    assert Counter(own_deck_a) == Counter(own_deck_b)
    assert Counter(opp_deck_a) == Counter(opp_deck_b)
    assert own_deck_a != own_deck_b or opp_deck_a != opp_deck_b
    assert meta_b["deck_orders_sha256"] != meta_before["deck_orders_sha256"]

    # 方式 B 变异后的槽位可无损落盘并 100% 精确恢复。
    mut_blob = pool.save_snapshot(1)
    pool.load_snapshot_exact(2, mut_blob)
    meta_b_reload = pool.endgame_metrics_for_slots([2])[0]
    assert meta_b_reload["exact_state_fingerprint"] == meta_b["exact_state_fingerprint"]
    assert meta_b_reload["deck_orders_sha256"] == meta_b["deck_orders_sha256"]

    # 方式 A：WorldPlan 合法暗区全重采同样保持公开观察逐位一致并支持无损恢复。
    changed_a = pool.mutate_slot_worldplan(0, 3, 99991, 11119)
    assert changed_a is True
    obs_a = pool.observe_for_slots([3])
    _assert_obs_bit_exact(obs_before, obs_a)
    wp_blob = pool.save_snapshot(3)
    meta_wp = pool.endgame_metrics_for_slots([3])[0]
    pool.load_snapshot_exact(2, wp_blob)
    assert pool.endgame_metrics_for_slots([2])[0]["exact_state_fingerprint"] == meta_wp["exact_state_fingerprint"]


def test_load_snapshot_resampled_privacy_and_isolation(ext, pack_path, decks_dir):
    """闭表非特权池热加载重采保持公开观察不变并合法置换暗区，且严禁特权变异与精确世界搜索越界"""
    gen_pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        1,
        known_to_viewer=True,
        enable_privileged=True,
        **ENDGAME_RULES.pool_kwargs(),
    )
    gen_pool.reset([(3, 6, 424242)])
    _advance_tactical(gen_pool, 0, 22)
    blob = gen_pool.save_snapshot(0)

    closed_pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        2,
        known_to_viewer=False,
        enable_privileged=False,
        **ENDGAME_RULES.pool_kwargs(),
    )
    closed_pool.load_snapshot_exact(0, blob)
    closed_pool.load_snapshot_resampled(1, blob, 314159, 271828)

    obs_exact = closed_pool.observe_for_slots([0])
    obs_resamp = closed_pool.observe_for_slots([1])
    _assert_obs_bit_exact(obs_exact, obs_resamp)

    m0, m1 = closed_pool.endgame_metrics_for_slots([0, 1])
    assert m0["public_board_fingerprint"] == m1["public_board_fingerprint"]
    assert m0["deck_orders_sha256"] != m1["deck_orders_sha256"]

    # 反作弊隔离：非特权池拒绝变异与 exact_world 搜索。
    with pytest.raises(ValueError, match="enable_privileged"):
        closed_pool.mutate_slot_deck_order(0, 1, 1, 2)
    with pytest.raises(ValueError, match="enable_privileged"):
        closed_pool.mutate_slot_worldplan(0, 1, 1, 2)
    with pytest.raises(ValueError, match="enable_privileged"):
        ext.Feat4MctsBatchSearch(closed_pool, [0], num_worlds=1, exact_world=True)


@torch.inference_mode()
def test_exact_world_mcts_and_optional_transition_wave(ext, pack_path, decks_dir, make_model):
    """验证精确世界搜索可锁定变异牌库并正常完成波次推理，且支持可选 trans28.v1 挂载"""
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        2,
        known_to_viewer=True,
        enable_privileged=True,
        enable_transition=True,
        **ENDGAME_RULES.pool_kwargs(),
    )
    pool.reset([(0, 4, 20261), (0, 4, 20261)])
    _advance_tactical(pool, 0, 20)
    assert pool.mutate_slot_deck_order(0, 1, 4444, 5555) is True

    # exact_world 与外部 assignments 互斥。
    with pytest.raises(ValueError, match="exact_world"):
        ext.Feat4MctsBatchSearch(pool, [1], num_worlds=1, exact_world=True, assignments=[[{}]])

    model = make_model(len(pool.card_ids), seed=7).eval()
    opts = {"sims_per_world": 4, "max_depth": 16, "deadline_ms": 60000, "unified_fold": True, "skip_forced": True}
    search = ext.Feat4MctsBatchSearch(
        pool,
        [1],
        num_worlds=1,
        seed=99,
        options=opts,
        exact_world=True,
        enable_transition=True,
    )
    saw_trans = False
    while not search.is_done():
        wave = search.observe_leaves()
        if "transition_feat" in wave:
            saw_trans = True
            assert wave["transition_feat"].shape[1] == 28
            assert len(wave["trans_valid"]) == len(wave["rows"])
        replies = evaluate_mcts_wave(model, search, wave, columns=ext.FEAT4_COLUMNS, stable_beam=True)
        search.apply_leaf_evaluations(replies)
    res = search.finish()[0]
    assert saw_trans
    assert res["best_action"] is not None
    assert res["worlds_validated"] == 1
    assert res["completed_sims"] == 4


def test_endgame_dataset_write_and_replay_verifier_roundtrip(ext, pack_path, decks_dir, tmp_path):
    """验证标准数据集落盘与全新闭表池 100% 确定性无损回放自检，且能捕获篡改"""
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        1,
        known_to_viewer=True,
        enable_privileged=True,
        **ENDGAME_RULES.pool_kwargs(),
    )
    # 快速推进一局到终局前若干步并记录完整合法 PV。
    pool.reset([(0, 1, 90909)])
    history_snaps: list[tuple[bytes, dict, list[list[int]]]] = []
    winner_seat: int | None = None
    for _ in range(400):
        live = pool.active_actors()["slot_ids"].tolist()
        if not live:
            break
        meta = pool.endgame_metrics_for_slots([0])[0]
        reply = pool.tactical_actions_for_slots([0], temperature=0.0, epsilon=0.0)[0][1]
        if meta["phase_tag"] != "mulligan":
            history_snaps.append((pool.save_snapshot(0), meta, reply))
        winners, errs = pool.step_resilient([(0, reply)])
        assert errs == [None]
        if winners[0] is not None:
            winner_seat = int(winners[0])
            break
    assert winner_seat is not None and len(history_snaps) >= 6

    # 选取终局前 6 步作为必胜残局起点，确保起点行动方正是最终胜者。
    start_idx = max(0, len(history_snaps) - 10)
    while start_idx < len(history_snaps) and int(history_snaps[start_idx][1]["actor"]) != winner_seat:
        start_idx += 1
    assert start_idx < len(history_snaps)

    root_blob, root_meta, _ = history_snaps[start_idx]
    card_ids = list(pool.card_ids)
    pool.load_snapshot_exact(0, root_blob)
    board_summary = pool.slot_board_summary(0)

    pv: list[PvStep] = []
    for offset, (_, m, wire) in enumerate(history_snaps[start_idx:]):
        obs = pool.observe_for_slots([0])
        desc = describe_wire_action(obs, wire, card_ids)
        pv.append(
            PvStep(
                step=offset,
                seat=int(m["actor"]),
                turn=int(m["turn"]),
                forced=int(m["legal_action_count"]) <= 1,
                legal_count=int(m["legal_action_count"]),
                phase_tag=str(m["phase_tag"]),
                wire=wire,
                desc=desc,
                scores_after=list(m["scores"]),
                deck_actions_delta=0,
            )
        )
        pool.step([(0, wire)])

    puzzle = VerifiedPuzzle(
        puzzle_id="eg_unit_00001",
        source_type="selfplay",
        mutation_mode="none",
        source_game_id="unit_game_0",
        decks=list(root_meta["deck_ids"]),
        winner_seat=winner_seat,
        turn=int(root_meta["turn"]),
        scores=list(root_meta["scores"]),
        win_target=int(root_meta["win_target"]),
        phase_tag=str(root_meta["phase_tag"]),
        verification_tier="strict_forced_win",
        public_board_fingerprint=str(root_meta["public_board_fingerprint"]),
        deck_orders_sha256=str(root_meta["deck_orders_sha256"]),
        snapshot_bytes=root_blob,
        metrics={"board_entities": int(root_meta["board_entities"]), "complexity_score": 42.0},
        board_summary=board_summary,
        pv=pv,
    )
    out_dir = tmp_path / "dataset"
    write_endgame_dataset(out_dir, {"schema": "forced-endgame-dataset/1"}, [puzzle])

    def closed_factory(n: int):
        return ext.Feat4EnvPool(
            pack_path,
            decks_dir,
            n,
            known_to_viewer=False,
            enable_privileged=False,
            **ENDGAME_RULES.pool_kwargs(),
        )

    report = verify_endgame_dataset_replay(out_dir, closed_factory)
    assert report == {"total": 1, "passed": 1, "failed": 0, "pass_rate": 1.0, "failures": []}

    # 篡改快照字节后回放自检应立即报错。
    snap_path = out_dir / "snapshots.bin"
    raw = bytearray(snap_path.read_bytes())
    raw[10] ^= 0xFF
    snap_path.write_bytes(bytes(raw))
    bad_report = verify_endgame_dataset_replay(out_dir, closed_factory)
    assert bad_report["failed"] == 1 and bad_report["passed"] == 0
    assert (
        hashlib.sha256(bytes(raw)).hexdigest() != json.loads((out_dir / "puzzles.jsonl").read_text())["snapshot_sha256"]
    )
