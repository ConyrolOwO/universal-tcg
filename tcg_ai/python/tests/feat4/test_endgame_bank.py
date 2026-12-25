"""错题残局库管理器（endgame_bank.py）的去偏采样、零泄漏隔离、导出与 AI Coach 适配测试"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tcg_ai.games.riftbound.evaluation.endgame_bank import (
    BANK_SCHEMA_VERSION,
    CurriculumConfig,
    DifficultyBucket,
    EndgameBankCurriculum,
    EndgameBankRecord,
    SeriesLeakageError,
    adapt_coach_frame,
    assert_zero_series_leakage,
    assign_difficulty_bucket,
    compute_category_balanced_weights,
    export_jsonl,
    import_coach_payload,
    load_jsonl,
    macro_blunder_category,
    record_from_classification,
)
from tcg_ai.games.riftbound.evaluation.error_miner import (
    VERB_ATTACK,
    VERB_PASS,
    VERB_PLAY,
    AbstentionVerdict,
    BlunderCategory,
    BlunderSeverity,
    DecisionFeatureSnapshot,
    PairedWorldComparison,
    classify_strategic_blunder,
    split_series_train_holdout,
)


def _make_record(
    *,
    record_id: str,
    category: str | None = BlunderCategory.BATTLEFIELD_OVERCOMMIT.value,
    series_id: str = "S0001",
    game_id: str | None = None,
    turn: int = 5,
    step: int = 12,
    wp_gap: float = 0.18,
    flip_rate: float = 0.05,
    phase_tag: str = "main",
    v_pub: float | None = 0.52,
    abstained: bool = False,
    verdict: str = AbstentionVerdict.CONFIDENT_BETTER.value,
    pool_weight: float = 1.0,
    fingerprint: str | None = None,
    legend_pair: str = "kennen_vs_riven",
    split: str | None = None,
    source: str = "selfplay",
) -> EndgameBankRecord:
    gid = game_id or f"{series_id}_g0"
    fp = fingerprint if fingerprint is not None else f"fp_{record_id}"
    resolved_split = split if split in ("train", "holdout") else split_series_train_holdout(series_id)
    diff = assign_difficulty_bucket(
        category=category,
        wp_gap=wp_gap,
        flip_rate=flip_rate,
        phase_tag=phase_tag,
        v_pub=v_pub,
    ).value
    return EndgameBankRecord(
        record_id=record_id,
        pack_sha256="8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3",
        deck0="budapest-12",
        deck1="manila-riven",
        seed=123456,
        first_seat=0,
        turn=turn,
        step=step,
        actor=0,
        phase_tag=phase_tag,
        action_prefix=[[[0, VERB_PASS, 0, 0], [0, 0, 0, 0]]],
        mistake_category=category,
        severity=BlunderSeverity.MISTAKE.value if not abstained and category else BlunderSeverity.NONE.value,
        played_action_path=[[0, VERB_ATTACK, 0, 0], [0, 0, 0, 0]],
        best_action_path=[[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
        wp_gap=wp_gap,
        wp_best=0.65,
        wp_played=0.65 - wp_gap,
        abstained=abstained,
        abstention_verdict=verdict,
        difficulty_bucket=diff,
        game_id=gid,
        series_id=series_id,
        split=resolved_split,
        public_board_fingerprint=fp,
        legend_pair=legend_pair,
        source=source,
        pool_weight=0.0 if abstained or category is None else pool_weight,
        eligible_for_rl_reset=(not abstained) and phase_tag != "mulligan",
        played_action_desc="Attack",
        best_action_desc="Pass",
        reason_zh="测试样本",
    )


def _find_series_for_split(target_split: str, count: int, prefix: str = "SER") -> list[str]:
    out: list[str] = []
    idx = 0
    while len(out) < count:
        sid = f"{prefix}_{idx:04d}"
        if split_series_train_holdout(sid) == target_split:
            out.append(sid)
        idx += 1
    return out


def test_category_balanced_weights_prevent_dominant_class_swamping() -> None:
    """验证高频战场过度投入类不会淹没稀缺的错过斩杀与组合技顺序错误类"""
    train_sids = _find_series_for_split("train", 60, prefix="BAL")
    records: list[EndgameBankRecord] = []
    # 构造极端不平衡分布：50 条战场过度投入，仅 2 条错过直斩 + 2 条错过组合斩，2 条组合技顺序错误。
    for i in range(50):
        records.append(
            _make_record(
                record_id=f"over_{i}",
                category=BlunderCategory.BATTLEFIELD_OVERCOMMIT.value,
                series_id=train_sids[i],
                legend_pair=f"lp_{i % 10}",
                turn=4 + (i % 5),
            )
        )
    for i in range(2):
        records.append(
            _make_record(
                record_id=f"lethal_dir_{i}",
                category=BlunderCategory.MISSED_LETHAL_DIRECT.value,
                series_id=train_sids[50 + i],
                wp_gap=0.35,
            )
        )
        records.append(
            _make_record(
                record_id=f"lethal_cmb_{i}",
                category=BlunderCategory.MISSED_LETHAL_COMBO.value,
                series_id=train_sids[52 + i],
                wp_gap=0.28,
            )
        )
        records.append(
            _make_record(
                record_id=f"combo_{i}",
                category=BlunderCategory.COMBO_ORDER_ERROR.value,
                series_id=train_sids[54 + i],
                wp_gap=0.20,
            )
        )

    # 温度 0.0：三个非空宏观大类（战场过度投入 / 错过斩杀 / 组合技顺序）必须严格等权各占 1/3。
    strict_curr = EndgameBankCurriculum(
        records,
        config=CurriculumConfig(balance_temperature=0.0, group_eight_categories=True, max_bucket_share=1.0),
    )
    strict_shares = strict_curr.category_sampling_shares(split="train")
    assert set(strict_shares.keys()) == {"BATTLEFIELD_OVERCOMMIT", "MISSED_LETHAL", "COMBO_ORDER_ERROR"}
    for share in strict_shares.values():
        assert share == pytest.approx(1.0 / 3.0, abs=1e-5)

    # 默认温和温度 0.35：稀缺类占比显著高于其原始样本占比（2/56 ≈ 3.6%），大类不再垄断 > 89%。
    mild_curr = EndgameBankCurriculum(
        records,
        config=CurriculumConfig(balance_temperature=0.35, group_eight_categories=True, max_bucket_share=1.0),
    )
    mild_shares = mild_curr.category_sampling_shares(split="train")
    assert mild_shares["BATTLEFIELD_OVERCOMMIT"] < 0.65
    assert mild_shares["COMBO_ORDER_ERROR"] > 0.15
    assert mild_shares["MISSED_LETHAL"] > 0.20

    # 抽样批次实测频率应贴合理论去偏占比且严禁包含留出集。
    sampled = mild_curr.sample_batch(600, rng=np.random.default_rng(42), split="train")
    counts = Counter(r.macro_category for r in sampled)
    assert all(r.split == "train" for r in sampled)
    assert counts["COMBO_ORDER_ERROR"] >= 70
    assert counts["MISSED_LETHAL"] >= 100


def test_series_level_85_15_isolation_and_leakage_assertion() -> None:
    """验证 series 级 85/15 切分零泄漏校验能放行合规集并捕获跨集泄露"""
    train_sids = _find_series_for_split("train", 8, prefix="ISO")
    holdout_sids = _find_series_for_split("holdout", 3, prefix="ISO")

    records = [
        _make_record(record_id=f"tr_{i}", series_id=sid, game_id=f"{sid}_g0") for i, sid in enumerate(train_sids)
    ] + [_make_record(record_id=f"ho_{i}", series_id=sid, game_id=f"{sid}_g0") for i, sid in enumerate(holdout_sids)]
    curr = EndgameBankCurriculum(records, config=CurriculumConfig(max_bucket_share=1.0))
    tr_recs, ho_recs = curr.split_train_holdout()
    assert len(tr_recs) == 8
    assert len(ho_recs) == 3
    assert {r.series_id for r in tr_recs}.isdisjoint({r.series_id for r in ho_recs})

    # 注入同一 series_id 伪造跨集泄漏 → 必须抛 SeriesLeakageError。
    leaked_ho = [_make_record(record_id="leak_series", series_id=train_sids[0], split="holdout")]
    with pytest.raises(SeriesLeakageError, match="series_id 跨集泄漏"):
        assert_zero_series_leakage(tr_recs, leaked_ho)

    # 注入不同 series_id 但相同公开盘面指纹 → 默认必须抛 SeriesLeakageError。
    leaked_fp = [
        _make_record(
            record_id="leak_fp",
            series_id=holdout_sids[0],
            split="holdout",
            fingerprint=tr_recs[0].public_board_fingerprint,
        )
    ]
    with pytest.raises(SeriesLeakageError, match="公开盘面指纹跨集泄漏"):
        assert_zero_series_leakage(tr_recs, leaked_fp, check_fingerprints=True)

    # 注入错误 split 标记 → 必须抛 SeriesLeakageError。
    with pytest.raises(SeriesLeakageError, match="split 标记越界"):
        assert_zero_series_leakage([ho_recs[0]], [])


def test_deduplication_abstention_filtering_and_regret_feedback() -> None:
    """验证弃权记录被审计保留但排除出训练池，四重去重生效，动态遗憾反馈可抬高难错题权重"""
    train_sids = _find_series_for_split("train", 4, prefix="DEDUP")
    recs = [
        # 弃权记录不得进入 trainable_records，但计入 summary 弃权率。
        _make_record(
            record_id="abstain_1",
            series_id=train_sids[0],
            category=None,
            abstained=True,
            verdict=AbstentionVerdict.ABSTAIN_HIDDEN_SENSITIVE.value,
        ),
        # 同局 4 道错题：turn 5（高 gap）优先入选，turn 6 受 min_turn_gap=2 过滤，
        # turn 8 入选，turn 10 超出 max_per_game=2。
        _make_record(record_id="g0_t5", series_id=train_sids[0], game_id="g0", turn=5, wp_gap=0.25),
        _make_record(record_id="g0_t6", series_id=train_sids[0], game_id="g0", turn=6, wp_gap=0.20),
        _make_record(record_id="g0_t8", series_id=train_sids[0], game_id="g0", turn=8, wp_gap=0.18),
        _make_record(record_id="g0_t10", series_id=train_sids[0], game_id="g0", turn=10, wp_gap=0.15),
        # 不同局但相同指纹：被指纹去重剔除。
        _make_record(
            record_id="dup_fp",
            series_id=train_sids[1],
            game_id="g1",
            turn=5,
            fingerprint="fp_g0_t5",
            wp_gap=0.19,
        ),
        # 另一类别有效样本用于测试动态遗憾反馈。
        _make_record(
            record_id="other_cat",
            series_id=train_sids[2],
            game_id="g2",
            turn=5,
            category=BlunderCategory.MANA_OR_COUNTER_MISPLAY.value,
            phase_tag="chain",
            wp_gap=0.20,
        ),
    ]
    curr = EndgameBankCurriculum(
        recs,
        config=CurriculumConfig(balance_temperature=0.0, max_per_game=2, min_turn_gap=2, max_bucket_share=1.0),
    )
    ids = {r.record_id for r in curr.trainable_records}
    assert ids == {"g0_t5", "g0_t8", "other_cat"}

    summ = curr.summary()
    assert summ["total_evaluated_frames"] == 7
    assert summ["abstained_count"] == 1
    assert summ["abstention_rate"] == pytest.approx(1.0 / 7.0, abs=1e-4)
    assert summ["deduped_trainable_count"] == 3
    assert summ["zero_series_leakage_verified"] is True

    # 反馈 g0_t5 已完全掌握（低误差+高胜率），g0_t8 仍处焦灼高价值误差 → 同类内 g0_t8 权重应显著超过 g0_t5。
    for step_i in range(20):
        curr.update_regret_feedback("g0_t5", outcome=1.0, v_pub=0.98)
        if step_i % 2 == 0:
            curr.update_regret_feedback("g0_t8", outcome=0.0, v_pub=0.92)
        else:
            curr.update_regret_feedback("g0_t8", outcome=1.0, v_pub=0.08)
    pool, probs = curr.sampling_distribution(split="train", use_regret_feedback=True)
    prob_map = {r.record_id: p for r, p in zip(pool, probs.tolist(), strict=True)}
    assert prob_map["g0_t8"] > prob_map["g0_t5"] * 1.8


def test_deterministic_jsonl_export_roundtrip_and_record_from_classification(tmp_path: Path) -> None:
    """验证 error_miner 分类结果封装、难度桶分配与 JSONL 确定性导出/重载逐字段一致"""
    snap = DecisionFeatureSnapshot(
        game_id="m001_g0",
        series_id="m001",
        turn=6,
        step=24,
        actor=0,
        phase_tag="main",
        public_board_fingerprint="abc123def456",
        legend_pair="ahri_vs_yasuo",
        points_to_win_actor=1,
        points_to_win_opp=3,
        played_verb=VERB_PLAY,
        best_verb=VERB_ATTACK,
        all_pass_own_lethal=True,
    )
    comp = PairedWorldComparison(
        q_best_worlds=[1.0] * 12,
        q_played_worlds=[0.35] * 12,
        v_pub=0.88,
    )
    cls_res = classify_strategic_blunder(snap, comp)
    assert cls_res.category == BlunderCategory.MISSED_LETHAL_DIRECT

    rec = record_from_classification(
        cls_res,
        pack_sha256="deadbeef" * 8,
        deck0="ahri-list",
        deck1="yasuo-list",
        seed=987654321,
        first_seat=0,
        action_prefix=[[[0, VERB_PASS, 0, 0], [0, 0, 0, 0]]],
        played_action_path=[[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
        best_action_path=[[0, VERB_ATTACK, 0, 0], [0, 0, 0, 0]],
        v_pub=0.88,
        played_action_desc="Play card(#1)",
        best_action_desc="Attack unit(#2)",
        snapshot_bytes=b"TCGENDG\x00dummy",
        is_human_innovation=True,
    )
    assert rec.difficulty_bucket == DifficultyBucket.EASY.value
    assert rec.pool_weight == pytest.approx(3.0)
    assert rec.macro_category == "MISSED_LETHAL"
    assert rec.schema_version == BANK_SCHEMA_VERSION

    out_file = tmp_path / "bank.jsonl"
    export_jsonl(out_file, [rec])
    reloaded = load_jsonl(out_file)
    assert len(reloaded) == 1
    r0 = reloaded[0]
    assert r0.record_id == rec.record_id
    assert r0.pack_sha256 == rec.pack_sha256
    assert r0.deck0 == "ahri-list" and r0.deck1 == "yasuo-list"
    assert r0.seed == 987654321
    assert r0.action_prefix == rec.action_prefix
    assert r0.best_action_path == rec.best_action_path
    assert r0.mistake_category == BlunderCategory.MISSED_LETHAL_DIRECT.value
    assert r0.wp_gap == pytest.approx(rec.wp_gap, abs=1e-5)
    assert r0.abstained is False
    assert r0.difficulty_bucket == DifficultyBucket.EASY.value
    assert r0.snapshot_b64 == rec.snapshot_b64

    # 校验输出行包含规范必填字段且字典序稳定。
    raw_obj = json.loads(out_file.read_text(encoding="utf-8").strip())
    for key in (
        "pack_sha256",
        "deck0",
        "deck1",
        "seed",
        "turn",
        "action_prefix",
        "mistake_category",
        "best_action_path",
        "wp_gap",
        "abstained",
        "difficulty_bucket",
    ):
        assert key in raw_obj


def test_ai_coach_export_adapter_merges_and_respects_abstention() -> None:
    """验证工作台 AI Coach 单局导出（含 clear_best 与 uncertain_abstain 别名）可无损合并入库"""
    workbench_export: dict[str, Any] = {
        "match_id": "wb_match_009",
        "series_id": "wb_series_009",
        "pack_sha256": "pack_sha_test",
        "deck_slugs": ["budapest-12", "manila-riven"],
        "seed": 424242,
        "blunders": [
            {
                "turn": 5,
                "step": 18,
                "seat": 0,
                "phase": "battle",
                "verdict": "clear_best",
                "delta_wp": 14.5,  # 百分点格式自动转 0.145
                "best_wp": 62.5,
                "played_wp": 48.0,
                "category": "counter_misplay",
                "action_prefix": [[[0, VERB_PASS, 0, 0], [0, 0, 0, 0]]],
                "played_action": [[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
                "best_action": [[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
                "summary_zh": "交锋窗应交反制法术，胜率 62.5% vs 48.0%。",
            },
            {
                "turn": 7,
                "step": 27,
                "seat": 0,
                "phase": "main",
                "verdict": "uncertain_abstain",
                "delta_wp": 0.02,
                "category": "overcommit",
                "summary_zh": "候选胜率在误差带内，AI 不强行下结论。",
            },
        ],
    }

    adapted = import_coach_payload(workbench_export)
    assert len(adapted) == 2
    assert adapted[0].abstained is False
    assert adapted[0].mistake_category == BlunderCategory.MANA_OR_COUNTER_MISPLAY.value
    assert adapted[0].wp_gap == pytest.approx(0.145, abs=1e-6)
    assert adapted[0].difficulty_bucket == DifficultyBucket.HARD.value
    assert adapted[0].source == "ai_coach"
    assert adapted[1].abstained is True
    assert adapted[1].mistake_category is None
    assert adapted[1].pool_weight == 0.0

    # 验证单帧直接适配别名与合并入库回执。
    single = adapt_coach_frame(workbench_export["blunders"][0], default_decks=("d0", "d1"))
    assert single.deck0 == "d0" and single.deck1 == "d1"

    curr = EndgameBankCurriculum(config=CurriculumConfig(max_bucket_share=1.0))
    receipt = curr.import_coach(workbench_export)
    assert receipt["imported_total"] == 2
    assert receipt["abstained_skipped"] == 1
    assert receipt["trainable_added"] == 1
    assert receipt["bank_trainable_size"] == 1

    # 额外校验真实 `tcg_ui/games/riftbound/backend/coach_advisor.py` 的 `riftbound.mistake_bank.v1` JSONL 结构。
    mistake_bank_v1_row = {
        "schema": "riftbound.mistake_bank.v1",
        "game_id": "m_ui_777",
        "series_id": "s_ui_777",
        "pack_sha256": "8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3",
        "decks": ["budapest-12", "manila-riven"],
        "seed": "1844674407370955161",
        "first_seat": 0,
        "step": 21,
        "turn": 6,
        "actor": 0,
        "phase_tag": "chain",
        "mistake_category": "MANA_OR_COUNTER_MISPLAY",
        "severity": "mistake",
        "abstained": False,
        "eligible_for_blunder_bank": True,
        "verdict": "clear_best",
        "abstain_reasons": [],
        "wp_gap": 0.16,
        "best_winrate": 0.68,
        "played_winrate": 0.52,
        "public_winrate": 0.55,
        "best_action": {"kind": "option", "payload": 2},
        "best_label_zh": "打出：纪律",
        "played_action": {"kind": "option", "payload": 0},
        "played_label_zh": "让过",
        "action_prefix": [{"kind": "set", "payload": [1]}, {"kind": "option", "payload": 0}],
        "summary_zh": "「打出：纪律」68.0% / 「让过」52.0%。推荐「打出：纪律」，领先次选 +16.0 pp。",
    }
    v1_rec = adapt_coach_frame(mistake_bank_v1_row)
    assert v1_rec.seed == 1844674407370955161
    assert v1_rec.deck0 == "budapest-12" and v1_rec.deck1 == "manila-riven"
    assert v1_rec.wp_best == pytest.approx(0.68)
    assert v1_rec.wp_played == pytest.approx(0.52)
    assert v1_rec.v_pub == pytest.approx(0.55)
    assert v1_rec.best_action_desc == "打出：纪律"
    assert v1_rec.played_action_desc == "让过"
    assert v1_rec.extra["source_schema"] == "riftbound.mistake_bank.v1"
    assert v1_rec.extra["ui_best_action"] == {"kind": "option", "payload": 2}
    assert len(v1_rec.extra["ui_action_prefix"]) == 2


def test_difficulty_bucket_and_macro_category_helpers() -> None:
    """验证三档难度分桶边界与 8 大错题归并辅助函数"""
    assert macro_blunder_category(BlunderCategory.MISSED_LETHAL_DIRECT) == "MISSED_LETHAL"
    assert macro_blunder_category(BlunderCategory.MISSED_LETHAL_COMBO) == "MISSED_LETHAL"
    assert macro_blunder_category("combo_order_error") == "COMBO_ORDER_ERROR"
    assert macro_blunder_category(None) is None

    assert (
        assign_difficulty_bucket(
            category=BlunderCategory.MISSED_LETHAL_DIRECT,
            wp_gap=0.30,
            flip_rate=0.0,
            phase_tag="main",
        )
        == DifficultyBucket.EASY
    )
    assert (
        assign_difficulty_bucket(
            category=BlunderCategory.BATTLEFIELD_OVERCOMMIT,
            wp_gap=0.18,
            flip_rate=0.04,
            phase_tag="main",
            v_pub=0.75,
        )
        == DifficultyBucket.MEDIUM
    )
    assert (
        assign_difficulty_bucket(
            category=BlunderCategory.COMBO_ORDER_ERROR,
            wp_gap=0.16,
            flip_rate=0.22,
            phase_tag="main",
            v_pub=0.50,
        )
        == DifficultyBucket.HARD
    )

    with pytest.raises(ValueError, match="records 不能为空"):
        compute_category_balanced_weights([])
