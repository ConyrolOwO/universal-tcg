"""两阶段自适应世界配额（W=6 -> W=24）与多源错题挖掘适配器测试"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from tcg_ai.games.riftbound.evaluation.error_miner import (
    VERB_ATTACK,
    VERB_MOVE,
    VERB_PASS,
    VERB_PLAY,
    AbstentionConfig,
    AbstentionVerdict,
    BlunderCategory,
    DecisionFeatureSnapshot,
)
from tcg_ai.games.riftbound.evaluation.human_replay_miner import (
    SOURCE_ARENABAR_HUMAN,
    SOURCE_NOISY_SELFPLAY,
    SOURCE_WORKBENCH_REPLAY,
    AdaptiveCertifierConfig,
    CandidateEvalTask,
    HumanAndNoisySourceAdapter,
    SourceAdaptationStats,
    SourceFilterConfig,
    TwoStageAdaptiveCertifier,
    WorldRolloutSlice,
    run_smoke_benchmark,
)


class _SpyBackend:
    """记录每次世界调用下标以严格验证 Stage 1 -> Stage 2 零重复复用的测试后端"""

    def __init__(
        self,
        primary: dict[str, tuple[list[float], list[float]]],
        secondary: dict[str, tuple[list[float], list[float]]] | None = None,
    ) -> None:
        self.primary = primary
        self.secondary = secondary or {}
        self.calls: list[tuple[str, tuple[int, ...], bool]] = []

    def run_worlds(
        self,
        task: CandidateEvalTask,
        world_indices: list[int] | tuple[int, ...],
        *,
        secondary: bool = False,
    ) -> WorldRolloutSlice | None:
        fp = task.snapshot.public_board_fingerprint
        idxs = tuple(int(i) for i in world_indices)
        self.calls.append((fp, idxs, secondary))
        if secondary:
            if fp not in self.secondary:
                return None
            p_arr, a_arr = self.secondary[fp]
            return WorldRolloutSlice(
                q_played=tuple(p_arr[i] for i in idxs),
                q_alt=tuple(a_arr[i] for i in idxs),
            )
        p_arr, a_arr = self.primary[fp]
        return WorldRolloutSlice(
            q_played=tuple(p_arr[i] for i in idxs),
            q_alt=tuple(a_arr[i] for i in idxs),
        )


def _make_task(
    fp: str,
    *,
    series_id: str = "S_001",
    source: str = SOURCE_ARENABAR_HUMAN,
    phase_tag: str = "chain",
    v_pub: float | None = 0.42,
    ai_prob_human: float | None = None,
) -> CandidateEvalTask:
    snap = DecisionFeatureSnapshot(
        game_id=f"{series_id}_g0",
        series_id=series_id,
        turn=6,
        step=18,
        actor=0,
        phase_tag=phase_tag,
        public_board_fingerprint=fp,
        legend_pair="kennen_vs_riven",
        points_to_win_actor=3,
        points_to_win_opp=3,
        is_chain_window=(phase_tag == "chain"),
        played_verb=VERB_PASS,
        best_verb=VERB_PLAY,
        ai_prob_for_human_action=ai_prob_human,
    )
    return CandidateEvalTask(
        snapshot=snap,
        pack_sha256="pack_sha_smoke",
        deck0="budapest-12",
        deck1="manila-riven",
        seed=12345,
        first_seat=0,
        action_prefix=[[[0, VERB_PASS, 0, 0], [0, 0, 0, 0]]],
        played_action_path=[[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
        best_action_path=[[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
        source=source,
        v_pub=v_pub,
        played_action_desc="Pass",
        best_action_desc="Play discipline",
    )


def test_two_stage_reuses_fast_worlds_and_saves_over_55pct_compute() -> None:
    """验证 Stage 1(W=6) 精准踢除等价招并节省 >=55% 算力，Stage 2(W=24) 严格复用前 6 世界零重跑"""
    w_cert = 24
    tasks: list[CandidateEvalTask] = []
    primary: dict[str, tuple[list[float], list[float]]] = {}
    secondary: dict[str, tuple[list[float], list[float]]] = {}

    # 2 道真漏招（v_pub=0.36 模拟 TD 收缩远低于 wp_best=0.92，验证双检查点 Gate 3 不误杀！）。
    for i in range(2):
        fp = f"fp_real_{i}"
        tasks.append(_make_task(fp, series_id=f"SER_REAL_{i}", v_pub=0.36))
        primary[fp] = ([0.36] * w_cert, [0.92] * w_cert)
        secondary[fp] = ([0.38] * w_cert, [0.88] * w_cert)

    # 8 道 0.00 分差等价招（模拟强强模型常见无损分歧）。
    for i in range(8):
        fp = f"fp_tie_{i}"
        tasks.append(_make_task(fp, series_id=f"SER_TIE_{i}", v_pub=0.50))
        primary[fp] = ([0.50] * w_cert, [0.50] * w_cert)
        secondary[fp] = ([0.50] * w_cert, [0.50] * w_cert)

    backend = _SpyBackend(primary, secondary)
    cert = TwoStageAdaptiveCertifier(
        AdaptiveCertifierConfig(
            w_fast=6,
            w_cert=24,
            abstention_cfg=AbstentionConfig(bootstrap_samples=800, seed=7),
        )
    )
    outcome = cert.certify_batch(tasks, backend)

    # 1. 算力账单验证：8/10 踢除 → stage1=60, stage2=2*18=36 → 总计 96 vs 240（节省 60.0% >= 55%）。
    assert outcome.budget.stage1_worlds == 60
    assert outcome.budget.stage2_worlds == 36
    assert outcome.budget.stage1_pruned_close_gap == 8
    assert outcome.budget.stage2_promoted == 2
    assert outcome.budget.saved_rollout_pct == pytest.approx(60.0, abs=1e-4)
    assert outcome.budget.confirmed_blunders == 2
    assert outcome.budget.vpub_shrinkage_exceeded_25pp == 2
    assert outcome.budget.yield_per_1k_rollouts > 0.0

    # 2. 零重复复用校验：真漏招只调用了 (0..5) 与 (6..23)，绝不重复调用 0..5！
    for i in range(2):
        fp = f"fp_real_{i}"
        pri_calls = [idxs for f, idxs, is_sec in backend.calls if f == fp and not is_sec]
        assert pri_calls == [tuple(range(6)), tuple(range(6, 24))]
    # 等价招只调用了一次 (0..5)，且从未调用次级检查点。
    for i in range(8):
        fp = f"fp_tie_{i}"
        calls_fp = [(idxs, is_sec) for f, idxs, is_sec in backend.calls if f == fp]
        assert calls_fp == [(tuple(range(6)), False)]

    # 3. 确认两道真漏招均未因 v_pub=0.36 收缩被误杀，正确归入 ⑤ 留费与反制失误。
    blunders = [r for r in outcome.records if r.is_trainable_blunder]
    assert len(blunders) == 2
    assert all(r.mistake_category == BlunderCategory.MANA_OR_COUNTER_MISPLAY.value for r in blunders)


def test_secondary_checkpoint_conflict_and_human_innovation_3x_weight() -> None:
    """验证双检查点方向相反触发 ABSTAIN_POLICY_DEPENDENT，且人类创新好棋获 3× 权重"""
    w_cert = 24
    t_conflict = _make_task("fp_conflict", series_id="SER_C1", v_pub=0.50)
    t_innov = _make_task(
        "fp_innov",
        series_id="SER_I1",
        source=SOURCE_ARENABAR_HUMAN,
        phase_tag="main",
        v_pub=0.45,
        ai_prob_human=0.04,
    )
    primary = {
        "fp_conflict": ([0.30] * w_cert, [0.75] * w_cert),
        "fp_innov": ([0.78] * w_cert, [0.42] * w_cert),
    }
    secondary = {
        "fp_conflict": ([0.75] * w_cert, [0.30] * w_cert),  # 相反且显著 → 触发 Gate 3 弃权
        "fp_innov": ([0.74] * w_cert, [0.44] * w_cert),
    }
    cert = TwoStageAdaptiveCertifier(
        AdaptiveCertifierConfig(
            w_fast=6,
            w_cert=24,
            abstention_cfg=AbstentionConfig(bootstrap_samples=800, seed=11),
        )
    )
    outcome = cert.certify_batch([t_conflict, t_innov], _SpyBackend(primary, secondary))
    by_fp = {r.public_board_fingerprint: r for r in outcome.records}

    assert by_fp["fp_conflict"].abstained is True
    assert by_fp["fp_conflict"].abstention_verdict == AbstentionVerdict.ABSTAIN_POLICY_DEPENDENT.value
    assert by_fp["fp_innov"].abstained is False
    assert by_fp["fp_innov"].is_human_innovation is True
    assert by_fp["fp_innov"].pool_weight == pytest.approx(3.0)
    assert outcome.budget.confirmed_good_plays == 1
    assert outcome.budget.human_innovation_hits == 1


def test_human_and_noisy_source_adapter_filters_garbage_time_across_three_sources() -> None:
    """验证母源适配器同时解析 ArenaBar、工作台 full_replay 与高温自博弈并精准过滤垃圾时间与低温帧"""
    adapter = HumanAndNoisySourceAdapter(
        SourceFilterConfig(v_pub_min=0.12, v_pub_max=0.88, min_noisy_temperature=0.80),
        default_pack_sha256="pack_sha_test",
    )
    stats = SourceAdaptationStats()

    # 1. ArenaBar 真实 .kernel_replay.json 字段（series/slot/window + 1 条焦灼 + 1 条垃圾时间 + 1 条缺对照）。
    ab_payload: dict[str, Any] = {
        "series": "M00358",
        "slot": "G01",
        "winner_seat": 0,
        "verification": {"reached_terminal": True},
        "opening": {
            "first": 0,
            "seats": [
                {"legend": "riftbound:kennen", "main": ["a", "b"]},
                {"legend": "riftbound:riven", "main": ["c", "d"]},
            ],
        },
        "decisions": [
            {
                "seat": 0,
                "turn": 5,
                "window": "ShowdownFocus",
                "v_pub": 0.48,
                "played_action_path": [[0, VERB_ATTACK, 0, 0], [0, 0, 0, 0]],
                "alt_action_path": [[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
            },
            {
                "seat": 0,
                "turn": 11,
                "v_pub": 0.96,  # 垃圾时间过滤
                "played_action_path": [[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
                "alt_action_path": [[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
            },
            {
                "seat": 1,
                "turn": 6,
                "v_pub": 0.50,  # 无备选动作对照过滤
                "played_action_path": [[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
            },
        ],
    }
    ab_tasks = adapter.adapt_source(ab_payload, stats=stats)
    assert len(ab_tasks) == 1
    assert ab_tasks[0].source == SOURCE_ARENABAR_HUMAN
    assert ab_tasks[0].snapshot.series_id == "M00358"
    assert ab_tasks[0].snapshot.game_id == "M00358_G01"
    assert ab_tasks[0].snapshot.phase_tag == "battle"
    assert ab_tasks[0].snapshot.legend_pair == "kennen_vs_riven"

    # 2. 工作台 full_replay JSON（1 条有效分析帧 + 1 条 v_pub=0.05 垃圾时间）。
    wb_payload: dict[str, Any] = {
        "scope": "full_replay",
        "match_id": "wb_007",
        "pair_id": "wb_pair_007",
        "decks": ["budapest-12", "manila-riven"],
        "seed": 99999,
        "first_seat": 0,
        "analysis_history": {
            "12": {
                "turn": 5,
                "actor": 0,
                "public_winrate": 0.54,
                "best_action": {"kind": "option", "payload": 2},
                "played_action": {"kind": "option", "payload": 0},
            },
            "25": {
                "turn": 12,
                "actor": 0,
                "public_winrate": 0.05,
                "best_action": {"kind": "option", "payload": 1},
            },
        },
    }
    wb_tasks = adapter.adapt_source(wb_payload, stats=stats)
    assert len(wb_tasks) == 1
    assert wb_tasks[0].source == SOURCE_WORKBENCH_REPLAY
    assert wb_tasks[0].snapshot.series_id == "wb_pair_007"

    # 3. 高温探索自博弈轨迹（1 条 T=1.2 有效 + 1 条 T=0.2 被低温过滤 + 1 条 Turn-0 Mulligan 放行）。
    noisy_payload: dict[str, Any] = {
        "game_id": "ns_001",
        "series_id": "ns_ser_001",
        "deck0": "budapest-12",
        "deck1": "manila-riven",
        "temperature": 1.2,
        "frames": [
            {"turn": 0, "phase_tag": "mulligan", "v_pub": 0.50, "played_verb": VERB_MOVE, "best_verb": VERB_PLAY},
            {"turn": 4, "phase_tag": "main", "v_pub": 0.45, "played_verb": VERB_ATTACK, "best_verb": VERB_PASS},
            {"turn": 5, "phase_tag": "main", "temperature": 0.2, "v_pub": 0.50, "played_verb": VERB_PLAY},
        ],
    }
    ns_tasks = adapter.adapt_source(noisy_payload, stats=stats)
    assert len(ns_tasks) == 2
    assert all(t.source == SOURCE_NOISY_SELFPLAY for t in ns_tasks)

    assert stats.filtered_garbage_time == 2
    assert stats.filtered_low_temperature == 1
    assert stats.filtered_missing_contrast == 1
    assert stats.tasks_emitted == 4


def test_smoke_benchmark_proves_compute_savings_recall_conservation_and_zero_leakage(tmp_path: Path) -> None:
    """验证 --smoke 离线演练满足算力节省 >=55%、确权召回守恒 100%、零重复世界与 85/15 零泄漏"""
    report = run_smoke_benchmark(w_fast=6, w_cert=24, out_dir=tmp_path, seed=20261225)
    comp = report["comparison"]
    budget = report["two_stage_budget"]
    bank_summary = report["bank_summary"]

    assert comp["primary_worlds_saved_pct"] >= 55.0
    assert comp["certification_recall_vs_fixed_w24"] == pytest.approx(1.0)
    assert comp["certification_precision_vs_fixed_w24"] == pytest.approx(1.0)
    assert comp["duplicate_world_runs"] == 0
    assert comp["yield_per_1k_speedup"] > 1.5

    # 8 大战略错题桶全部覆盖，且 train/holdout 严格零泄漏并导出 JSONL。
    eight_dist = bank_summary["deduped_eight_category_distribution"]
    assert all(cnt >= 1 for cnt in eight_dist.values())
    assert bank_summary["zero_series_leakage_verified"] is True
    assert budget["human_innovation_hits"] == 2
    assert report["source_filtering"]["filtered_garbage_time"] == 4
    assert report["source_filtering"]["filtered_low_temperature"] == 2
    assert Path(report["outputs"]["train_jsonl"]).is_file()
    assert Path(report["outputs"]["holdout_jsonl"]).is_file()

    # 确认弃权原因分布含暗手敏感与双检查点冲突。
    verdicts = Counter(bank_summary["verdict_distribution"])
    assert verdicts[AbstentionVerdict.ABSTAIN_CLOSE_MARGIN.value] >= 40
    assert verdicts[AbstentionVerdict.ABSTAIN_HIDDEN_SENSITIVE.value] >= 2
    assert verdicts[AbstentionVerdict.ABSTAIN_POLICY_DEPENDENT.value] >= 2
