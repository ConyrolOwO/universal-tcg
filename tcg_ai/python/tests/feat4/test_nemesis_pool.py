"""V7 对手池 v2（P0 克星改造、外部固定锚点、补洞保底、按强弱淘汰与独立 ME Worker）回归测试。"""

from __future__ import annotations

import hashlib
import json
import math
import random
import threading

import pytest
import torch

import tcg_ai.common.cli.train as s2_mod
import tcg_ai.common.cli.train_exploiter as me_mod
from tcg_ai.common.checkpoint.weights import save_v4_inference_safetensors
from tcg_ai.common.feat4 import V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.training.distributed.async_p0 import RoleDeficitScheduler
from tcg_ai.common.training.league.league import LeagueSnapshot, PFSPLeague, wilson_lower_bound
from tcg_ai.common.training.learner.stage2_runner import CompiledSnapshotCache


def test_wilson_lb_and_quality_gated_sliding_window_graduation():
    """验证滑动窗口按质量毕业（>=58% 且 LB95>50% 提前入池；上限处 LB95<=50% 丢弃）与旧断点向后兼容"""
    assert wilson_lower_bound(0.0, 0) == 0.0
    assert wilson_lower_bound(50.0, 100) < 0.50
    assert wilson_lower_bound(600.0, 1024) > 0.55

    league = PFSPLeague(
        self_play_prob=0.45,
        history_prob=0.20,
        exploiter_prob=0.35,
        exploiter_reset_interval=20,
        exploiter_quality_gate=True,
        exploiter_window_size=100,
        exploiter_min_eval_games=100,
        exploiter_grad_winrate=0.58,
    )
    # 1) 前 100 局 50% 胜率：不提前毕业。
    league.record_exploiter_update([1.0, 0.0] * 50)
    assert league.exploiter_graduation_decision() == "continue"

    # 2) 后续 100 局 65% 胜率冲刷掉早期 50% 窗口：立即触发 graduate_early（即使累计胜率只有 57.5%）。
    league.record_exploiter_update([1.0] * 65 + [0.0] * 35)
    assert league.exploiter_window_games == 100
    assert league.exploiter_window_winrate == pytest.approx(0.65)
    assert league.exploiter_window_lb95 > 0.50
    assert league.exploiter_graduation_decision() == "graduate_early"

    # 3) 达到步数上限时：51%（LB95 <= 50%）必须 discard，绝不污染克星池。
    league.reset_exploiter()
    assert league.exploiter_window_games == 0
    for _ in range(20):
        league.record_exploiter_update([1.0] * 5 + [0.0] * 5)
    assert league.exploiter_graduation_decision() == "discard"

    # 4) 达到步数上限时：57% 在 400 局上 LB95 > 50%，虽低于 58% 提前线但仍触发 graduate_cap。
    league2 = PFSPLeague(
        exploiter_reset_interval=4,
        exploiter_quality_gate=True,
        exploiter_window_size=400,
        exploiter_min_eval_games=400,
        exploiter_grad_winrate=0.58,
    )
    for _ in range(4):
        league2.record_exploiter_update([1.0] * 57 + [0.0] * 43)
    assert league2.exploiter_window_winrate == pytest.approx(0.57)
    assert league2.exploiter_window_lb95 > 0.50
    assert league2.exploiter_graduation_decision() == "graduate_cap"

    # 5) 序列化往返与旧版 V6 state_dict 向后兼容。
    saved = league.state_dict()
    restored = PFSPLeague()
    restored.load_state_dict(saved)
    assert restored.self_play_prob == pytest.approx(0.45)
    assert restored.exploiter_quality_gate is True
    assert restored.exploiter_window_size == 100

    legacy_state = {
        "max_history": 80,
        "self_play_prob": 0.5,
        "history_prob": 0.35,
        "exploiter_prob": 0.15,
        "snapshots": [],
        "max_exploiters": 8,
        "exploiter_reset_interval": 250,
        "exploiter_reset_winrate": 0.65,
        "exploiter_min_games": 20,
        "exploiter_steps": 0,
        "exploiter_wins": 0.0,
        "exploiter_games": 0,
        "exploiter_generation": 0,
    }
    legacy_league = PFSPLeague()
    legacy_league.load_state_dict(legacy_state)
    assert legacy_league.exploiter_eviction_mode == "fifo"
    assert legacy_league.exploiter_quality_gate is False


def test_pinned_anchors_strength_eviction_and_hole_patch_floor():
    """验证外部锚点不可淘汰、按强弱淘汰最弱克星，以及新毕业克星 10% 补洞保底与自动退场"""
    league = PFSPLeague(
        self_play_prob=0.45,
        history_prob=0.20,
        exploiter_prob=0.35,
        max_exploiters=2,
        exploiter_eviction_mode="strength",
        hole_patch_prob=0.10,
        hole_patch_min_games=10.0,
    )
    # 注册 2 个不可淘汰的外部固定锚点（不占用 max_exploiters=2 的非固定克星配额）。
    league.register(LeagueSnapshot("anchor_a", "exploiter", 0, "/tmp/a.st", pinned=True))
    league.register(LeagueSnapshot("anchor_b", "exploiter", 0, "/tmp/b.st", pinned=True))

    # 注册 2 个非固定 ME：me1 很难打（主网胜率 30%），me2 已经被打穿（主网胜率 75%）。
    league.register(
        LeagueSnapshot("me1", "exploiter", 100, "/tmp/m1.st", wins_against_main=3.0, games_against_main=10.0)
    )
    league.register(
        LeagueSnapshot("me2", "exploiter", 200, "/tmp/m2.st", wins_against_main=15.0, games_against_main=20.0)
    )
    assert len([s for s in league.snapshots if s.role == "exploiter"]) == 4

    # 第 3 个非固定 ME 入池时：必须淘汰主网胜率最高（最容易赢）的 me2，保留硬骨头 me1 与两个 pinned 锚点。
    league.register(LeagueSnapshot("me3", "exploiter", 300, "/tmp/m3.st", hole_patch_priority=True, grad_winrate=0.61))
    active_ids = {s.snapshot_id for s in league.snapshots}
    assert active_ids == {"anchor_a", "anchor_b", "me1", "me3"}
    assert [s.snapshot_id for s in league.draining_snapshots] == ["me2"]

    # 补洞高优期：me3 在 RoleDeficitScheduler 中获得显著高于平均的抽样占比，且支持多活跃槽。
    sched = RoleDeficitScheduler(active_history=2, refresh_games=8, active_exploiter=2)
    rng = random.Random(7)
    me3_hits = 0
    exp_total = 0
    for _ in range(400):
        t = sched.next_ticket(league=league, num_decks=36, rng=rng)
        if t.role == "exploiter":
            exp_total += 1
            if t.snapshot_id == "me3":
                me3_hits += 1
    assert exp_total > 100
    assert me3_hits / exp_total >= 0.35

    # 主网连续战胜 me3 使 games >= 10 且 winrate >= 0.50 后，自动退出补洞高优期。
    for gid in range(1, 16):
        league.record_result("me3", 1.0, decay=1.0, game_id=gid, generation=0)
    me3 = league.find_snapshot("me3")
    assert me3 is not None and me3.hole_patch_priority is False
    assert league.active_hole_patch_exploiters() == []


def test_external_anchor_parsing_live_me_polling_and_legacy_snapshot_cache(tmp_path):
    """验证外部锚点 SHA 校验、共享目录热加载 ME（忽略 discard）与异构 dropout 跨特性快照缓存"""
    card_ids = [f"c_{i}" for i in range(16)]
    table = load_aligned_card_features(card_ids, fallback_emb_dim=1024)
    c_sha = compute_card_ids_sha256(card_ids)
    e_sha = hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    meta = {"card_ids_sha256": c_sha, "embedding_sha256": e_sha}

    cfg_b = V4ModelConfig.tiny(
        d_model=64, d_ff=128, nhead=4, encoder_layers=2, decoder_layers=1, card_id_dropout=0.1, transition_dim=28
    )
    cfg_legacy = V4ModelConfig.tiny(
        d_model=64, d_ff=128, nhead=4, encoder_layers=2, decoder_layers=1, card_id_dropout=0.0, transition_dim=0
    )

    legacy_path = tmp_path / "mainlineA.inference.safetensors"
    legacy = V4Model(cfg_legacy, table).eval()
    save_v4_inference_safetensors(legacy_path, legacy, card_ids=card_ids, **meta)
    legacy_sha = s2_mod._sha256_file(legacy_path)

    anchors = s2_mod.parse_external_anchors([f"mainlineA={legacy_path}@{legacy_sha}"])
    assert len(anchors) == 1 and anchors[0][0] == "mainlineA"

    # CompiledSnapshotCache (trans28.v1, dropout=0.1) 必须能加载旧 feat4 (dropout=0.0) 外部锚点且标记零重排。
    cache = CompiledSnapshotCache(cfg_b, table, torch.device("cpu"), gpu_cache_size=2, metadata=meta)
    assert cache.snapshot_uses_reranker("mainlineA", legacy_path) is False
    restored = cache.get_runner("mainlineA", legacy_path)
    assert restored.config.transition_dim == 28
    assert torch.count_nonzero(restored.decoder.reranker.out.weight) == 0
    for name, parameter in legacy.named_parameters():
        torch.testing.assert_close(restored.get_parameter(name), parameter, atol=0, rtol=0)

    # 共享目录热加载：仅收录 admitted=True 且 SHA 匹配的 ME，丢弃项与重复轮询幂等忽略。
    ext_dir = tmp_path / "me_grads"
    ext_dir.mkdir()
    me_path = ext_dir / "me_gen001_t008306.inference.safetensors"
    save_v4_inference_safetensors(me_path, V4Model(cfg_b, table).eval(), card_ids=card_ids, **meta)
    me_sha = s2_mod._sha256_file(me_path)
    (ext_dir / "me_gen001_t008306.meta.json").write_text(
        json.dumps(
            {
                "snapshot_id": "me_gen001_t008306",
                "admitted": True,
                "weights_path": str(me_path),
                "sha256": me_sha,
                "target_update": 8306,
                "grad_winrate": 0.61,
            }
        ),
        encoding="utf-8",
    )
    (ext_dir / "me_gen002_discard.meta.json").write_text(
        json.dumps({"snapshot_id": "me_gen002_discard", "admitted": False, "weights_path": str(me_path)}),
        encoding="utf-8",
    )

    league = PFSPLeague(self_play_prob=0.45, history_prob=0.20, exploiter_prob=0.35, hole_patch_prob=0.10)
    lock = threading.RLock()
    admitted = s2_mod.poll_external_exploiters(
        ext_dir, league, league_lock=lock, rank=0, world_size=1, pool_group=None, update=8320
    )
    assert admitted == ["me_gen001_t008306"]
    snap = league.find_snapshot("me_gen001_t008306")
    assert snap is not None and snap.hole_patch_priority is True and snap.grad_winrate == pytest.approx(0.61)
    assert (
        s2_mod.poll_external_exploiters(
            ext_dir, league, league_lock=lock, rank=0, world_size=1, pool_group=None, update=8340
        )
        == []
    )


@pytest.mark.parametrize("use_lora", [False, True])
def test_dedicated_me_worker_smoke_real_pack(ext, pack_path, decks_dir, tmp_path, monkeypatch, use_lora):
    """实包 CPU 冒烟覆盖全量更新、LoRA、锚点同步与毕业记录"""
    monkeypatch.setattr(me_mod, "bridge", lambda **kw: ext)

    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_transition=True)
    card_ids = list(pool.card_ids)
    table = load_aligned_card_features(card_ids, struct_features=pool.card_struct_features(), fallback_emb_dim=1024)
    c_sha = compute_card_ids_sha256(card_ids)
    e_sha = hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    meta = {"card_ids_sha256": c_sha, "embedding_sha256": e_sha}

    cfg = V4ModelConfig.tiny(
        d_model=64, d_ff=128, nhead=4, encoder_layers=2, decoder_layers=1, card_id_dropout=0.1, transition_dim=28
    )
    torch.manual_seed(77)
    target_path = tmp_path / "M1_star.inference.safetensors"
    save_v4_inference_safetensors(target_path, V4Model(cfg, table).eval(), card_ids=card_ids, **meta)

    out_dir = tmp_path / "me_work"
    grad_dir = tmp_path / "me_grads"
    me_mod.main(
        [
            "--out-dir",
            str(out_dir),
            "--graduates-dir",
            str(grad_dir),
            "--initial-target",
            str(target_path),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--payment-version",
            "2",
            "--suppress-basic-runes",
            "--fold-equivalent-runes",
            "--num-envs",
            "2",
            "--unroll-steps",
            "4",
            "--learner-chunk-steps",
            "2",
            "--lr",
            "1.5e-4",
            "--beta-anc",
            "0.01",
            "--entropy-coef",
            "0.005",
            "--entropy-decay-frac",
            "0.20",
            "--window-games",
            "16",
            "--min-cap-games",
            "16",
            *(["--use-lora", "--reg-sync-interval", "2", "--threaded-prefetch"] if use_lora else []),
            "--max-steps-per-gen",
            "2",
            "--max-generations",
            "1",
            "--log-interval",
            "1",
            "--device",
            "cpu",
        ]
    )
    hist_lines = [
        json.loads(line)
        for line in (out_dir / "me_history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(hist_lines) == 1
    assert hist_lines[0]["generation"] == 1
    assert hist_lines[0]["steps"] == 2
    assert math.isfinite(hist_lines[0]["kl_to_init"])
    assert hist_lines[0]["error_games"] == 0
    assert hist_lines[0]["decision"] == "discard"
    assert list(grad_dir.glob("*.meta.json")) == []


def test_de_forced_deck_locking_and_grad_accum_smoke(ext, pack_path, decks_dir, tmp_path, monkeypatch):
    """验证 *.de.json 构筑克星加载、RoleDeficitScheduler 换席锁构筑，以及 grad_accum_steps=2 实包 DE 冒烟"""
    monkeypatch.setattr(me_mod, "bridge", lambda **kw: ext)

    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, enable_transition=True)
    card_ids = list(pool.card_ids)
    deck_ids = list(pool.deck_ids)
    target_deck = deck_ids[0]
    table = load_aligned_card_features(card_ids, struct_features=pool.card_struct_features(), fallback_emb_dim=1024)
    c_sha = compute_card_ids_sha256(card_ids)
    e_sha = hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    meta = {"card_ids_sha256": c_sha, "embedding_sha256": e_sha}

    cfg = V4ModelConfig.tiny(
        d_model=64, d_ff=128, nhead=4, encoder_layers=2, decoder_layers=1, card_id_dropout=0.1, transition_dim=28
    )
    torch.manual_seed(91)
    target_path = tmp_path / "M1_star.inference.safetensors"
    save_v4_inference_safetensors(target_path, V4Model(cfg, table).eval(), card_ids=card_ids, **meta)
    t_sha = s2_mod._sha256_file(target_path)

    # 1. 验证 poll_external_exploiters 识别 *.de.json 并写入 forced_deck_id，换席均锁定对手构筑。
    grad_dir = tmp_path / "grads"
    grad_dir.mkdir()
    (grad_dir / f"de_seed_{target_deck}.de.json").write_text(
        json.dumps(
            {
                "snapshot_id": f"de_seed_{target_deck}",
                "worker_kind": "DE",
                "forced_deck_id": target_deck,
                "pinned": True,
                "admitted": True,
                "weights_path": str(target_path),
                "sha256": t_sha,
                "target_update": 8306,
                "grad_winrate": 0.6042,
            }
        ),
        encoding="utf-8",
    )
    league = PFSPLeague(self_play_prob=0.0, history_prob=0.0, exploiter_prob=1.0, hole_patch_prob=0.10)
    lock = threading.RLock()
    admitted = s2_mod.poll_external_exploiters(
        grad_dir, league, league_lock=lock, rank=0, world_size=1, pool_group=None, update=8600
    )
    assert admitted == [f"de_seed_{target_deck}"]
    snap = league.find_snapshot(f"de_seed_{target_deck}")
    assert snap is not None and snap.forced_deck_id == target_deck and snap.pinned is True

    sched = RoleDeficitScheduler(active_history=1, active_exploiter=2, refresh_games=8)
    rng = random.Random(42)
    for _ in range(10):
        t = sched.next_ticket(league=league, num_decks=len(deck_ids), rng=rng, league_lock=lock, deck_ids=deck_ids)
        opp_deck_idx = t.d1 if t.learner_seat == 0 else t.d0
        assert deck_ids[opp_deck_idx] == target_deck

    # 2. 验证 DE 模式 + grad_accum_steps=2 实包 CPU 冒烟，正常落盘 de_history.jsonl。
    out_dir = tmp_path / "de_work"
    me_mod.main(
        [
            "--out-dir",
            str(out_dir),
            "--graduates-dir",
            str(grad_dir),
            "--initial-target",
            str(target_path),
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--payment-version",
            "2",
            "--suppress-basic-runes",
            "--fold-equivalent-runes",
            "--num-envs",
            "2",
            "--unroll-steps",
            "4",
            "--learner-chunk-steps",
            "2",
            "--grad-accum-steps",
            "2",
            "--forced-deck",
            target_deck,
            "--min-gain",
            "0.05",
            "--baseline-games",
            "4",
            "--lr",
            "1e-4",
            "--lr-warmup-steps",
            "2",
            "--beta-anc",
            "0.002",
            "--epsilon-chain",
            "0.0",
            "--window-games",
            "16",
            "--min-cap-games",
            "16",
            "--use-lora",
            "--reg-sync-interval",
            "2",
            "--threaded-prefetch",
            "--max-steps-per-gen",
            "2",
            "--max-generations",
            "1",
            "--log-interval",
            "1",
            "--device",
            "cpu",
        ]
    )
    de_rows = [
        json.loads(line)
        for line in (out_dir / "de_history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(de_rows) == 1
    assert de_rows[0]["worker_kind"] == "DE"
    assert de_rows[0]["forced_deck_id"] == target_deck
    assert de_rows[0]["grad_accum_steps"] == 2
    assert de_rows[0]["error_games"] == 0
    assert de_rows[0]["steps"] == 2
    assert math.isfinite(de_rows[0]["kl_to_init"])


def test_external_anchor_forced_decks_dir_and_asymmetric_scheduler(tmp_path):
    """验证外部锚点绑定 36 套限定构筑、续训刷新重置 EMA 与非对称调度（仅锁克星席，主网仍抽大池）"""
    import random

    from tcg_ai.common.training.distributed.async_p0 import RoleDeficitScheduler

    t36_dir = tmp_path / "t36"
    t36_dir.mkdir()
    for idx in range(36):
        (t36_dir / f"tour_{idx:02d}.json").write_text("{}", encoding="utf-8")
    anchor_decks = s2_mod.load_deck_ids_from_dir(t36_dir)
    assert len(anchor_decks) == 36
    assert anchor_decks[0] == "tour_00" and anchor_decks[-1] == "tour_35"

    w_a = tmp_path / "a.safetensors"
    w_b = tmp_path / "b.safetensors"
    w_a.write_bytes(b"a")
    w_b.write_bytes(b"b")
    specs = [("nemesis_v2", w_a, None), ("v6_10427", w_b, None)]

    # 模拟续训前：nemesis_v2 已在池内（无限定构筑，带旧 OOD 高胜率统计），v6_10427 为新锚点。
    league = PFSPLeague(self_play_prob=0.0, history_prob=0.0, exploiter_prob=1.0)
    league.register(
        LeagueSnapshot(
            snapshot_id="nemesis_v2",
            role="exploiter",
            step=0,
            checkpoint_path=str(w_a),
            wins_against_main=35.0,
            games_against_main=50.0,
            pinned=True,
        )
    )
    added, updated = s2_mod.register_external_anchors(league, specs, forced_deck_ids=anchor_decks)
    assert added == ["v6_10427"]
    assert updated == ["nemesis_v2"]

    snap_nem = league.find_snapshot("nemesis_v2")
    snap_v6 = league.find_snapshot("v6_10427")
    assert snap_nem is not None and snap_nem.forced_deck_choices() == anchor_decks
    assert snap_nem.wins_against_main == pytest.approx(1.0)
    assert snap_nem.games_against_main == pytest.approx(2.0)
    assert snap_v6 is not None and snap_v6.forced_deck_choices() == anchor_decks

    # 再次调用应完全幂等且保留新统计量。
    snap_nem.wins_against_main = 8.0
    snap_nem.games_against_main = 20.0
    added2, updated2 = s2_mod.register_external_anchors(league, specs, forced_deck_ids=anchor_decks)
    assert added2 == [] and updated2 == []
    assert snap_nem.games_against_main == pytest.approx(20.0)

    # 非对称调度：500 套大池（464 人类 + 36 赛场），克星席必须始终落在后 36 套，主网席覆盖全池。
    all_decks = [f"ab_{i:04d}" for i in range(464)] + list(anchor_decks)
    t36_indices = set(range(464, 500))
    sched = RoleDeficitScheduler(active_history=1, active_exploiter=2, refresh_games=8)
    rng = random.Random(20261225)
    main_seen: set[int] = set()
    opp_seen: set[int] = set()
    for _ in range(100):
        t1 = sched.next_ticket(league=league, num_decks=len(all_decks), rng=rng, deck_ids=all_decks)
        t2 = sched.next_ticket(league=league, num_decks=len(all_decks), rng=rng, deck_ids=all_decks)
        assert t1.role == "exploiter" and t2.role == "exploiter"
        assert t1.learner_seat == 1 - t2.learner_seat
        opp_d1 = t1.d1 if t1.learner_seat == 0 else t1.d0
        main_d1 = t1.d0 if t1.learner_seat == 0 else t1.d1
        opp_d2 = t2.d1 if t2.learner_seat == 0 else t2.d0
        main_d2 = t2.d0 if t2.learner_seat == 0 else t2.d1
        assert opp_d1 == opp_d2 and opp_d1 in t36_indices
        assert main_d1 == main_d2
        opp_seen.add(opp_d1)
        main_seen.add(main_d1)
    assert any(idx < 464 for idx in main_seen)
    assert len(opp_seen) >= 15
