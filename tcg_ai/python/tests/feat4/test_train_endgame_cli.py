"""Stage 2 train.py 错题残局课表 CLI 接入、零漂移回退与实包重置/断点持久化回归测试。"""

from __future__ import annotations

import base64
import json
import random
from pathlib import Path

import pytest

from tcg_ai.common.cli import train as train_cli
from tcg_ai.common.training.endgame_curriculum import HoldoutLeakageError


def _make_bank_row(
    record_id: str,
    *,
    category: str = "MISSED_LETHAL_DIRECT",
    series_id: str = "ser_train",
    split: str = "train",
    deck0: str = "manila-09",
    deck1: str = "budapest-12",
    seed: int = 20261225,
    actor: int = 0,
    pack_sha256: str = "",
    snapshot_b64: str | None = None,
    action_prefix: list | None = None,
    abstained: bool = False,
) -> dict:
    return {
        "schema_version": "riftbound-endgame-bank/v1",
        "record_id": record_id,
        "pack_sha256": pack_sha256,
        "deck0": deck0,
        "deck1": deck1,
        "seed": seed,
        "first_seat": 0,
        "turn": 4,
        "step": 10,
        "actor": actor,
        "phase_tag": "main",
        "action_prefix": action_prefix or [],
        "mistake_category": category,
        "severity": "blunder",
        "wp_gap": 0.25,
        "abstained": abstained,
        "abstention_verdict": "abstain_close_margin" if abstained else "confident_better",
        "difficulty_bucket": "hard",
        "game_id": f"g_{record_id}",
        "series_id": series_id,
        "split": split,
        "public_board_fingerprint": f"fp_{record_id}",
        "pool_weight": 1.0,
        "eligible_for_rl_reset": True,
        "snapshot_b64": snapshot_b64,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def test_train_endgame_cli_defaults_validation_and_zero_overhead(tmp_path: Path):
    """验证未传残局库参数时零开销返回 None，以及各项 CLI 约束校验"""
    base = ["--out-dir", "out", "--pack", "pack.tcgpak", "--tier", "tiny"]
    defaults = train_cli.parse_args(base)
    assert defaults.endgame_bank_jsonl is None
    assert defaults.endgame_mix_prob == pytest.approx(0.0)
    assert defaults.endgame_warmup_updates == 500
    assert defaults.endgame_holdout_series is None
    assert train_cli.build_endgame_curriculum(defaults) is None

    # 非法组合必须报错。
    for bad in (
        ["--endgame-mix-prob", "0.15"],
        ["--endgame-holdout-series", str(tmp_path / "ho.txt")],
        ["--endgame-bank-jsonl", str(tmp_path / "b.jsonl"), "--endgame-mix-prob", "1.5"],
        ["--endgame-bank-jsonl", str(tmp_path / "b.jsonl"), "--endgame-mix-prob", "-0.1"],
        ["--endgame-bank-jsonl", str(tmp_path / "b.jsonl"), "--endgame-warmup-updates", "-1"],
    ):
        with pytest.raises(SystemExit):
            train_cli.parse_args([*base, *bad])

    # 校验文本与 JSON 两种格式的 --endgame-holdout-series 加载。
    txt_file = tmp_path / "holdout.txt"
    txt_file.write_text("# comment\nser_a\n\nser_b # inline\n", encoding="utf-8")
    assert train_cli.load_holdout_series_file(txt_file) == {"ser_a", "ser_b"}

    json_file = tmp_path / "holdout.json"
    json_file.write_text(json.dumps({"holdout_series": ["ser_c", "ser_d"]}), encoding="utf-8")
    assert train_cli.load_holdout_series_file(json_file) == {"ser_c", "ser_d"}


def test_build_endgame_curriculum_holdout_isolation_and_checkpoint_roundtrip(tmp_path: Path):
    """验证混合 JSONL 自动隔离 holdout、额外 holdout_series 拦阻跨集泄漏及断点状态持久化"""
    bank_path = _write_jsonl(
        tmp_path / "mixed_bank.jsonl",
        [
            _make_bank_row("tr_1", category="MISSED_LETHAL_DIRECT", series_id="s_tr_1"),
            _make_bank_row("tr_2", category="COMBO_ORDER_ERROR", series_id="s_tr_2"),
            _make_bank_row("tr_abs", category="MANA_OR_COUNTER_MISPLAY", series_id="s_tr_3", abstained=True),
            _make_bank_row("ho_1", category="MISSED_LETHAL_COMBO", series_id="s_ho_1", split="holdout"),
        ],
    )
    extra_ho = tmp_path / "extra_ho.txt"
    extra_ho.write_text("s_external_ho\n", encoding="utf-8")
    args = train_cli.parse_args(
        [
            "--out-dir",
            "out",
            "--pack",
            "pack.tcgpak",
            "--tier",
            "tiny",
            "--endgame-bank-jsonl",
            str(bank_path),
            "--endgame-mix-prob",
            "0.15",
            "--endgame-warmup-updates",
            "500",
            "--endgame-holdout-series",
            str(extra_ho),
        ]
    )
    sched = train_cli.build_endgame_curriculum(args)
    assert sched is not None
    assert sched.active_count == 2
    assert {s.record_id for s in sched.samples} == {"tr_1", "tr_2"}
    assert sched.filtered_abstained == 1
    assert sched.mix_prob_at(0) == pytest.approx(0.0)
    assert sched.mix_prob_at(250) == pytest.approx(0.075)
    assert sched.mix_prob_at(500) == pytest.approx(0.15)

    # 若训练行命中 --endgame-holdout-series，必须立刻触发 HoldoutLeakageError。
    bad_ho = tmp_path / "bad_ho.txt"
    bad_ho.write_text("s_tr_1\n", encoding="utf-8")
    bad_args = train_cli.parse_args(
        [
            "--out-dir",
            "out",
            "--pack",
            "pack.tcgpak",
            "--tier",
            "tiny",
            "--endgame-bank-jsonl",
            str(bank_path),
            "--endgame-mix-prob",
            "0.15",
            "--endgame-holdout-series",
            str(bad_ho),
        ]
    )
    with pytest.raises(HoldoutLeakageError, match="holdout_series"):
        train_cli.build_endgame_curriculum(bad_args)

    # 模拟训练中回写结果并通过 checkpoint state_dict 完整恢复。
    sched.record_outcomes([("tr_1", True), ("tr_1", True), ("tr_1", True), ("tr_2", False)])
    saved_state = sched.state_dict()
    rebuilt = train_cli.build_endgame_curriculum(args)
    assert rebuilt is not None
    rebuilt.load_state_dict(saved_state)
    assert rebuilt.summary_metrics(step=500) == sched.summary_metrics(step=500)
    assert rebuilt.is_mastered("tr_1") and not rebuilt.is_mastered("tr_2")


def test_real_pack_endgame_slot_reset_and_unenabled_zero_drift(ext, pack_path, decks_dir, tmp_path: Path):
    """实包验证：从真实对局抓取快照写入错题库 JSONL，经 _reset_and_fold_slots 成功恢复残局且未启用时零漂移"""
    pool = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        2,
        known_to_viewer=True,
        enable_privileged=True,
        enable_transition=True,
        payment_version=2,
        fold_equivalent_runes=True,
        suppress_basic_runes=True,
    )
    deck_ids = list(pool.deck_ids)
    # 先重置全部槽位并跑几步合法动作抓取真实二进制快照，写入错题残局 JSONL。
    pool.reset_slots([(0, 0, 1, 20261225), (1, 0, 1, 20261226)])
    pool.fold_forced_slots([0, 1], max_forced=64)
    for _ in range(3):
        info = pool.active_actors()
        if 0 not in info["slot_ids"].tolist():
            break
        tac = pool.tactical_actions_for_slots([0], 0.0, 0.0, False)
        _, path = tac[0]
        winners, errors, _ = pool.step_resilient_and_fold_forced([(0, path)], max_forced=64)
        assert errors[0] is None
        if winners[0] is not None:
            break
    snap_bytes = pool.save_snapshot(0)
    actor_before = int(pool.active_actors()["actors"].tolist()[0])
    snap_b64 = base64.b64encode(bytes(snap_bytes)).decode("ascii")

    bank_path = _write_jsonl(
        tmp_path / "real_endgame.jsonl",
        [
            _make_bank_row(
                "real_eg_01",
                category="COMBO_ORDER_ERROR",
                series_id="real_s1",
                deck0=deck_ids[0],
                deck1=deck_ids[1],
                actor=actor_before,
                snapshot_b64=snap_b64,
            )
        ],
    )
    args = train_cli.parse_args(
        [
            "--out-dir",
            str(tmp_path),
            "--pack",
            pack_path,
            "--tier",
            "tiny",
            "--endgame-bank-jsonl",
            str(bank_path),
            "--endgame-mix-prob",
            "1.0",
            "--endgame-warmup-updates",
            "0",
        ]
    )
    sched = train_cli.build_endgame_curriculum(args)
    assert sched is not None

    episodes = [train_cli._SlotEpisode(), train_cli._SlotEpisode()]
    opp_mgr = train_cli._ActiveOpponentManager(1, 8)
    errs, dones = train_cli._reset_and_fold_slots(
        pool,
        [0, 1],
        episodes,
        num_decks=len(deck_ids),
        rng=random.Random(99),
        next_game_id=[1],
        league=None,
        opp_mgr=opp_mgr,
        exploiter_mode=False,
        max_forced=64,
        deck_ids=deck_ids,
        endgame_curriculum=sched,
        endgame_step=1,
    )
    assert errs == 0 and dones == 0
    assert episodes[0].endgame_record_id == "real_eg_01"
    assert episodes[1].endgame_record_id == "real_eg_01"
    assert episodes[0].endgame_actor == actor_before
    assert sched.summary_metrics(step=1)["scheduled_endgame_resets"] == 2

    # 校验未传 endgame_curriculum 时与纯随机重置产生逐位相同的 setup（零 RNG 消耗与行为漂移）。
    ep_a = [train_cli._SlotEpisode(), train_cli._SlotEpisode()]
    ep_b = [train_cli._SlotEpisode(), train_cli._SlotEpisode()]
    train_cli._reset_and_fold_slots(
        pool,
        [0, 1],
        ep_a,
        num_decks=len(deck_ids),
        rng=random.Random(1234),
        next_game_id=[1],
        league=None,
        opp_mgr=opp_mgr,
        exploiter_mode=False,
        max_forced=64,
        deck_ids=deck_ids,
    )
    train_cli._reset_and_fold_slots(
        pool,
        [0, 1],
        ep_b,
        num_decks=len(deck_ids),
        rng=random.Random(1234),
        next_game_id=[1],
        league=None,
        opp_mgr=opp_mgr,
        exploiter_mode=False,
        max_forced=64,
        deck_ids=deck_ids,
        endgame_curriculum=None,
    )
    assert [e.setup for e in ep_a] == [e.setup for e in ep_b]
    assert all(e.endgame_record_id is None for e in ep_b)
