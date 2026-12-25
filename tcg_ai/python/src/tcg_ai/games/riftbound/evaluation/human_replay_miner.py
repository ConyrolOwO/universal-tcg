"""两阶段自适应世界配额（W=6 -> W=24）与高错题密度母源挖掘管线

本模块针对实局错题挖掘暴露的两大核心瓶颈提供工程化解决方案：
1. **两阶段自适应多世界配额筛查器（`TwoStageAdaptiveCertifier`）**：
   - Stage 1 快筛（`W_fast=6`）：低成本并行续演快速踢除 `0.00` 分差等价招与明显高反转局，
     实测相对单阶段固定 `W=24` 节省 ≥55% 模拟算力；
   - Stage 2 高置信确权（`W_cert=24`）：仅对通过快筛的候补帧追加补跑 `W_cert - W_fast` 个世界
     （完整复用 Stage 1 已跑世界，零重复计算），并结合双独立检查点 Gate 3 一致性核验
     （免疫单网 `v_pub` TD 收缩失真）完成四重统计弃权裁决与 8 类战略错题入库，输出完整算力账单。
2. **高错题密度母源适配器（`HumanAndNoisySourceAdapter`）**：
   - 统一适配 ArenaBar 人类导出回放（`.kernel_replay.json`）、工作台 `full_replay` JSON 与
     高温探索自博弈轨迹（`temperature >= 0.8`），自动剔除 `v_pub` 垃圾时间（默认 `[0.12, 0.88]`），
     无缝产出可直接入库 `endgame_bank.py` 的标准化 `EndgameBankRecord` 与严格 `series` 85/15 隔离切分。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from tcg_ai.games.riftbound.evaluation.endgame_bank import (
    CurriculumConfig,
    EndgameBankCurriculum,
    EndgameBankRecord,
    assert_zero_series_leakage,
    export_jsonl,
    record_from_classification,
)
from tcg_ai.games.riftbound.evaluation.error_miner import (
    VERB_ATTACK,
    VERB_MOVE,
    VERB_MULLIGAN_SWAP,
    VERB_PASS,
    VERB_PLAY,
    VERB_RESOURCE_RECYCLE,
    VERB_SELECT_TARGET,
    AbstentionConfig,
    AbstentionReport,
    AbstentionVerdict,
    BlunderClassification,
    BlunderSeverity,
    DecisionFeatureSnapshot,
    PairedWorldComparison,
    classify_strategic_blunder,
    evaluate_abstention,
    evaluate_human_innovation_slice,
)

# 合法母源标识常量。
SOURCE_ARENABAR_HUMAN = "human_arenabar"
SOURCE_WORKBENCH_REPLAY = "workbench_replay"
SOURCE_NOISY_SELFPLAY = "noisy_selfplay"
HUMAN_SOURCES = frozenset({SOURCE_ARENABAR_HUMAN, SOURCE_WORKBENCH_REPLAY})


# ============================================================================
# 一、两阶段自适应多世界配额筛查器（W=6 -> W=24，零重复复用）
# ============================================================================


@dataclass(frozen=True)
class AdaptiveCertifierConfig:
    """两阶段自适应多世界配额筛查器的超参数配置

    Attributes:
        w_fast: Stage 1 快筛配对世界数，默认 6。
        w_cert: Stage 2 高置信确权总配对世界数（含复用的 `w_fast` 世界），默认 24。
        fast_screen_min_gap: Stage 1 允许晋级 Stage 2 的最小绝对配对胜率差，默认 0.12。
        fast_screen_max_flip_rate: Stage 1 提前止损的跨世界反转率上限，默认 0.45。
        fast_screen_min_gap_for_high_flip: 高反转局仅在均值差超过该门槛时豁免提前止损，默认 0.30。
        require_secondary_checkpoint: Stage 2 是否启用双独立检查点 Gate 3 一致性复核，默认 True。
        secondary_worlds: 可选限制次级检查点核验的世界数（None 时使用全部 `w_cert`）。
        abstention_cfg: 四重统计弃权门禁配置，缺省使用 `AbstentionConfig()`。
        holdout_ratio: `series_id` 确定性留出比例，默认 0.15。
    """

    w_fast: int = 6
    w_cert: int = 24
    fast_screen_min_gap: float = 0.12
    fast_screen_max_flip_rate: float = 0.45
    fast_screen_min_gap_for_high_flip: float = 0.30
    require_secondary_checkpoint: bool = True
    secondary_worlds: int | None = None
    abstention_cfg: AbstentionConfig = field(default_factory=AbstentionConfig)
    holdout_ratio: float = 0.15

    def __post_init__(self) -> None:
        if self.w_fast < 2:
            raise ValueError(f"w_fast 必须 >= 2，实际为 {self.w_fast}")
        if self.w_cert <= self.w_fast:
            raise ValueError(f"w_cert ({self.w_cert}) 必须严格大于 w_fast ({self.w_fast})")
        if not 0.0 <= self.fast_screen_min_gap <= 1.0:
            raise ValueError("fast_screen_min_gap 必须位于 [0, 1]")
        if not 0.0 <= self.fast_screen_max_flip_rate <= 1.0:
            raise ValueError("fast_screen_max_flip_rate 必须位于 [0, 1]")
        if self.secondary_worlds is not None and self.secondary_worlds < 2:
            raise ValueError("secondary_worlds 若指定必须 >= 2")


@dataclass(frozen=True)
class WorldRolloutSlice:
    """一批指定世界下标上的 CRN 配对分支续演结果切片

    Attributes:
        q_played: 实际动作在对应世界下标上的续演胜率列表。
        q_alt: 备选动作在同批配对世界下标上的续演胜率列表。
        alt_win_within_2_turns_prob: 选备选动作后在 2 回合内终局获胜的概率。
        opp_win_within_1_turn_after_played_prob: 选实际动作后在 1 回合内落败的概率。
    """

    q_played: tuple[float, ...]
    q_alt: tuple[float, ...]
    alt_win_within_2_turns_prob: float = 0.0
    opp_win_within_1_turn_after_played_prob: float = 0.0

    def __post_init__(self) -> None:
        if len(self.q_played) != len(self.q_alt):
            raise ValueError("q_played 与 q_alt 长度必须一致")


@dataclass(frozen=True)
class CandidateEvalTask:
    """统一封装待两阶段多世界确权的单个关键决策候选任务

    Attributes:
        snapshot: `error_miner.DecisionFeatureSnapshot` 盘面与特征快照。
        pack_sha256: 对应规则包 SHA-256。
        deck0: 席位 0 卡组 ID。
        deck1: 席位 1 卡组 ID。
        seed: 对局确定性随机种子。
        action_prefix: 从 Turn 0 到达该帧的规范 feat4 线协议前缀。
        played_action_path: 实际动作线协议。
        best_action_path: 候选对比动作线协议。
        source: 母源标识（`human_arenabar` / `workbench_replay` / `noisy_selfplay`）。
        first_seat: 可选固定先手席位。
        v_pub: 可选当前公开价值头胜率估计（仅用于审计与反确认偏误，不卡 Gate 3）。
        played_action_desc: 可读实际动作描述。
        best_action_desc: 可读对比动作描述。
        snapshot_bytes: 可选 `TCGENDG\\0` 二进制快照字节。
        compatible_hypotheses: 可选闭表兼容对手假设数（闭表 OOD Gate 4）。
        world_weights: 可选世界重要性权重（长度等于 `w_cert`）。
        extra: 扩展审计元信息（如探索温度、UI 原动作、人类段位等）。
    """

    snapshot: DecisionFeatureSnapshot
    pack_sha256: str
    deck0: str
    deck1: str
    seed: int
    action_prefix: list[list[list[int]]]
    played_action_path: list[list[int]]
    best_action_path: list[list[int]]
    source: str
    first_seat: int | None = None
    v_pub: float | None = None
    played_action_desc: str = ""
    best_action_desc: str = ""
    snapshot_bytes: bytes | None = None
    compatible_hypotheses: int | None = None
    world_weights: tuple[float, ...] | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class WorldRolloutBackend(Protocol):
    """两阶段自适应筛查器依赖的配对多世界续演后端协议"""

    def run_worlds(
        self,
        task: CandidateEvalTask,
        world_indices: Sequence[int],
        *,
        secondary: bool = False,
    ) -> WorldRolloutSlice | None:
        """在给定 `world_indices` 上运行 CRN 配对续演并返回切片结果

        Args:
            task: 待验证候选决策任务。
            world_indices: 本次需要运行的配对世界下标序列（如 `0..5` 或 `6..23`）。
            secondary: 为 True 时使用第二独立检查点执行 Gate 3 一致性核验；
                若后端未挂载次级检查点则返回 `None`。

        Returns:
            与 `world_indices` 等长的 `WorldRolloutSlice`；次级检查点不可用时返回 `None`。
        """


@dataclass(frozen=True)
class ComputeBudgetReport:
    """两阶段自适应筛查的详细算力账单与产出效率报告

    Attributes:
        total_candidates: 送检候选总帧数。
        stage1_candidates: 进入 Stage 1 快筛的候选数。
        stage2_promoted: 晋级 Stage 2 高置信确权的候选数。
        stage1_pruned_close_gap: 在 Stage 1 因绝对胜率差过小被提前踢除的候选数。
        stage1_pruned_high_flip: 在 Stage 1 因暗手反转率过高被提前止损的候选数。
        stage1_worlds: Stage 1 实际消耗的主网配对世界数。
        stage2_worlds: Stage 2 实际追加的主网配对世界数（不含 Stage 1 已复用世界）。
        secondary_worlds: Stage 2 双检查点 Gate 3 复核消耗的次级世界数。
        total_primary_worlds: 主网累计消耗配对世界数（`stage1_worlds + stage2_worlds`）。
        baseline_fixed_w_cert_worlds: 单阶段固定全跑 `W_cert` 需消耗的主网配对世界数。
        saved_rollout_pct: 相对单阶段固定 `W_cert` 节省的主网续演算力百分比（0–100）。
        total_branch_rollouts: 全流程总分支续演局数（`= 2 * (total_primary_worlds + secondary_worlds)`）。
        confirmed_blunders: 通过四重门禁并成功归入 8 类错题库的最终错题数。
        confirmed_good_plays: 确认实际动作显著更优的非错题帧数。
        abstained_count: 触发弃权（含 Stage 1 提前弃权与 Stage 2 弃权）的总帧数。
        yield_per_1k_rollouts: 每 1,000 次分支续演产出的有效确权错题数。
        vpub_shrinkage_exceeded_25pp: 监测到 `|max(wp) - v_pub| > 0.25` 的估值收缩帧数。
        human_innovation_hits: 捕获到的反确认偏误人类创新盲区数（3× 权重）。
    """

    total_candidates: int
    stage1_candidates: int
    stage2_promoted: int
    stage1_pruned_close_gap: int
    stage1_pruned_high_flip: int
    stage1_worlds: int
    stage2_worlds: int
    secondary_worlds: int
    total_primary_worlds: int
    baseline_fixed_w_cert_worlds: int
    saved_rollout_pct: float
    total_branch_rollouts: int
    confirmed_blunders: int
    confirmed_good_plays: int
    abstained_count: int
    yield_per_1k_rollouts: float
    vpub_shrinkage_exceeded_25pp: int
    human_innovation_hits: int

    def to_dict(self) -> dict[str, Any]:
        """导出为可 JSON 序列化的算力账单字典"""
        return {
            "total_candidates": self.total_candidates,
            "stage1_candidates": self.stage1_candidates,
            "stage2_promoted": self.stage2_promoted,
            "stage1_pruned_close_gap": self.stage1_pruned_close_gap,
            "stage1_pruned_high_flip": self.stage1_pruned_high_flip,
            "stage1_worlds": self.stage1_worlds,
            "stage2_worlds": self.stage2_worlds,
            "secondary_worlds": self.secondary_worlds,
            "total_primary_worlds": self.total_primary_worlds,
            "baseline_fixed_w_cert_worlds": self.baseline_fixed_w_cert_worlds,
            "saved_rollout_pct": round(self.saved_rollout_pct, 2),
            "total_branch_rollouts": self.total_branch_rollouts,
            "confirmed_blunders": self.confirmed_blunders,
            "confirmed_good_plays": self.confirmed_good_plays,
            "abstained_count": self.abstained_count,
            "yield_per_1k_rollouts": round(self.yield_per_1k_rollouts, 3),
            "vpub_shrinkage_exceeded_25pp": self.vpub_shrinkage_exceeded_25pp,
            "human_innovation_hits": self.human_innovation_hits,
        }


@dataclass(frozen=True)
class CertificationOutcome:
    """两阶段自适应筛查与入库的完整输出

    Attributes:
        records: 全部评估记录（含 Stage 1 踢除与 Stage 2 弃权审计记录）。
        budget: 算力账单与产率报告。
        curriculum: 已完成去重与去偏课程初始化的 `EndgameBankCurriculum`。
        train_records: 严格隔离后的训练集可训练残局列表。
        holdout_records: 严格隔离后的独立留出集可训练残局列表。
    """

    records: list[EndgameBankRecord]
    budget: ComputeBudgetReport
    curriculum: EndgameBankCurriculum
    train_records: list[EndgameBankRecord]
    holdout_records: list[EndgameBankRecord]


def _slice_flip_rate(diffs: np.ndarray, *, tie_eps: float = 1e-6) -> float:
    non_tie = diffs[np.abs(diffs) > tie_eps]
    if len(non_tie) == 0:
        return 0.0
    sign_dir = 1.0 if float(diffs.mean()) >= 0.0 else -1.0
    opposites = int(np.sum((non_tie * sign_dir) < -tie_eps))
    return float(opposites / len(non_tie))


def _fast_abstain_report(
    q_played: Sequence[float],
    q_alt: Sequence[float],
    *,
    verdict: AbstentionVerdict,
    reason_zh: str,
) -> AbstentionReport:
    arr_p = np.asarray(q_played, dtype=np.float64)
    arr_a = np.asarray(q_alt, dtype=np.float64)
    mean_p = float(arr_p.mean())
    mean_a = float(arr_a.mean())
    # 按高均值方向记录差值与统计量，保持报表单调可读。
    best_arr, played_arr = (arr_a, arr_p) if mean_a >= mean_p else (arr_p, arr_a)
    diffs = best_arr - played_arr
    std_b = float(best_arr.std(ddof=1)) if len(best_arr) > 1 else 0.0
    std_p = float(played_arr.std(ddof=1)) if len(played_arr) > 1 else 0.0
    std_d = float(diffs.std(ddof=1)) if len(diffs) > 1 else 0.0
    iqr = float(np.quantile(diffs, 0.75) - np.quantile(diffs, 0.25))
    return AbstentionReport(
        verdict=verdict,
        is_abstained=True,
        is_actionable=False,
        num_worlds=len(best_arr),
        mean_best=float(best_arr.mean()),
        mean_played=float(played_arr.mean()),
        mean_diff=float(diffs.mean()),
        world_std_best=std_b,
        world_std_played=std_p,
        paired_std=std_d,
        ci95_low=float(diffs.mean() - 1.96 * std_d / max(1.0, np.sqrt(len(diffs)))),
        ci95_high=float(diffs.mean() + 1.96 * std_d / max(1.0, np.sqrt(len(diffs)))),
        sign_test_p=1.0,
        wilcoxon_p=1.0,
        flip_rate=_slice_flip_rate(diffs),
        iqr_diff=iqr,
        value_rollout_gap=None,
        secondary_conflict=False,
        world_ess_ratio=1.0,
        training_label_weight=0.0,
        recommend_rl_reset=(verdict == AbstentionVerdict.ABSTAIN_HIDDEN_SENSITIVE),
        reason_zh=reason_zh,
    )


class TwoStageAdaptiveCertifier:
    """两阶段自适应世界配额筛查器（`W_fast=6 -> W_cert=24`，复用快筛世界零重复计算）

    Attributes:
        config: 两阶段配额与门禁配置。
        curriculum_cfg: 错题残局库去重与均衡课程配置。
    """

    def __init__(
        self,
        config: AdaptiveCertifierConfig | None = None,
        *,
        curriculum_cfg: CurriculumConfig | None = None,
    ) -> None:
        """初始化两阶段自适应筛查器

        Args:
            config: 配额与门禁配置。
            curriculum_cfg: 错题残局库去重与去偏课程配置。
        """
        self.config = config or AdaptiveCertifierConfig()
        self.curriculum_cfg = curriculum_cfg or CurriculumConfig(holdout_ratio=self.config.holdout_ratio)

    def certify_batch(
        self,
        tasks: Sequence[CandidateEvalTask],
        backend: WorldRolloutBackend,
    ) -> CertificationOutcome:
        """对一批候选决策执行两阶段自适应世界确权、双检查点复核与 85/15 建库

        Args:
            tasks: 待验证候选决策任务序列。
            backend: 实现 `WorldRolloutBackend` 的续演后端。

        Returns:
            包含全量记录、算力账单、去偏课程与零泄漏 train/holdout 切分的 `CertificationOutcome`。
        """
        cfg = self.config
        fast_indices = tuple(range(cfg.w_fast))
        extra_indices = tuple(range(cfg.w_fast, cfg.w_cert))
        sec_count = cfg.w_cert if cfg.secondary_worlds is None else min(cfg.w_cert, cfg.secondary_worlds)
        sec_indices = tuple(range(sec_count))

        records: list[EndgameBankRecord] = []
        stage1_worlds = 0
        stage2_worlds = 0
        secondary_worlds = 0
        stage2_promoted = 0
        pruned_close = 0
        pruned_flip = 0
        confirmed_blunders = 0
        confirmed_good = 0
        abstained_cnt = 0
        vpub_shrink_cnt = 0
        innov_hits = 0

        for task in tasks:
            # Stage 1：低成本 W_fast=6 快筛。
            s1 = backend.run_worlds(task, fast_indices, secondary=False)
            if s1 is None or not s1.q_played:
                continue
            stage1_worlds += len(s1.q_played)

            arr_p1 = np.asarray(s1.q_played, dtype=np.float64)
            arr_a1 = np.asarray(s1.q_alt, dtype=np.float64)
            diffs1 = arr_a1 - arr_p1
            abs_gap1 = abs(float(diffs1.mean()))
            flip1 = _slice_flip_rate(diffs1, tie_eps=cfg.abstention_cfg.flip_tie_eps)

            # 踢除 Stage 1 等价/微差招。
            if abs_gap1 < cfg.fast_screen_min_gap:
                pruned_close += 1
                abstained_cnt += 1
                rep = _fast_abstain_report(
                    s1.q_played,
                    s1.q_alt,
                    verdict=AbstentionVerdict.ABSTAIN_CLOSE_MARGIN,
                    reason_zh=(
                        f"Stage 1 快筛（W={len(s1.q_played)}）绝对胜率差仅 {abs_gap1:.1%} < "
                        f"{cfg.fast_screen_min_gap:.1%}，提前踢除以节省算力。"
                    ),
                )
                cls_fast = BlunderClassification(
                    snapshot=task.snapshot,
                    abstention=rep,
                    category=None,
                    severity=BlunderSeverity.NONE,
                    eligible_for_blunder_bank=False,
                    eligible_for_rl_reset=False,
                    pool_weight=0.0,
                    diagnostic_note=rep.reason_zh,
                )
                records.append(
                    record_from_classification(
                        cls_fast,
                        pack_sha256=task.pack_sha256,
                        deck0=task.deck0,
                        deck1=task.deck1,
                        seed=task.seed,
                        first_seat=task.first_seat,
                        action_prefix=task.action_prefix,
                        played_action_path=task.played_action_path,
                        best_action_path=task.best_action_path,
                        source=task.source,
                        v_pub=task.v_pub,
                        played_action_desc=task.played_action_desc,
                        best_action_desc=task.best_action_desc,
                        snapshot_bytes=task.snapshot_bytes,
                        holdout_ratio=cfg.holdout_ratio,
                        extra={
                            **task.extra,
                            "stage_reached": 1,
                            "worlds_used": len(s1.q_played),
                            "pruned_reason": "fast_close_gap",
                            "decision_outcome": "abstained",
                        },
                    )
                )
                continue

            # 踢除 Stage 1 明显高暗手反转局（除非绝对胜率差极大）。
            if flip1 > cfg.fast_screen_max_flip_rate and abs_gap1 < cfg.fast_screen_min_gap_for_high_flip:
                pruned_flip += 1
                abstained_cnt += 1
                rep = _fast_abstain_report(
                    s1.q_played,
                    s1.q_alt,
                    verdict=AbstentionVerdict.ABSTAIN_HIDDEN_SENSITIVE,
                    reason_zh=(
                        f"Stage 1 快筛（W={len(s1.q_played)}）跨暗手世界反转率达 {flip1:.0%} > "
                        f"{cfg.fast_screen_max_flip_rate:.0%}，提前止损弃权。"
                    ),
                )
                cls_flip = BlunderClassification(
                    snapshot=task.snapshot,
                    abstention=rep,
                    category=None,
                    severity=BlunderSeverity.NONE,
                    eligible_for_blunder_bank=False,
                    eligible_for_rl_reset=(task.snapshot.phase_tag != "mulligan"),
                    pool_weight=0.0,
                    diagnostic_note=rep.reason_zh,
                )
                records.append(
                    record_from_classification(
                        cls_flip,
                        pack_sha256=task.pack_sha256,
                        deck0=task.deck0,
                        deck1=task.deck1,
                        seed=task.seed,
                        first_seat=task.first_seat,
                        action_prefix=task.action_prefix,
                        played_action_path=task.played_action_path,
                        best_action_path=task.best_action_path,
                        source=task.source,
                        v_pub=task.v_pub,
                        played_action_desc=task.played_action_desc,
                        best_action_desc=task.best_action_desc,
                        snapshot_bytes=task.snapshot_bytes,
                        holdout_ratio=cfg.holdout_ratio,
                        extra={
                            **task.extra,
                            "stage_reached": 1,
                            "worlds_used": len(s1.q_played),
                            "pruned_reason": "fast_high_flip",
                            "decision_outcome": "abstained",
                        },
                    )
                )
                continue

            # Stage 2：晋级高置信确权——严格复用 Stage 1 的 W_fast 世界，仅追加补跑 extra_indices！
            stage2_promoted += 1
            s2 = backend.run_worlds(task, extra_indices, secondary=False)
            if s2 is None:
                continue
            stage2_worlds += len(s2.q_played)

            q_played_all = list(s1.q_played) + list(s2.q_played)
            q_alt_all = list(s1.q_alt) + list(s2.q_alt)
            w_total = len(q_played_all)

            # 合并快筛与追加阶段的短期斩杀/速败概率。
            w1_n = len(s1.q_played)
            w2_n = len(s2.q_played)
            alt_win_2t = (s1.alt_win_within_2_turns_prob * w1_n + s2.alt_win_within_2_turns_prob * w2_n) / max(
                1, w_total
            )
            opp_win_1t = (
                s1.opp_win_within_1_turn_after_played_prob * w1_n + s2.opp_win_within_1_turn_after_played_prob * w2_n
            ) / max(1, w_total)

            # 可选双检查点 Gate 3 一致性复核（避开单网 v_pub TD 收缩误杀）。
            sec_q_played: list[float] | None = None
            sec_q_alt: list[float] | None = None
            if cfg.require_secondary_checkpoint:
                sec_slice = backend.run_worlds(task, sec_indices, secondary=True)
                if sec_slice is not None and sec_slice.q_played:
                    secondary_worlds += len(sec_slice.q_played)
                    sec_q_played = list(sec_slice.q_played)
                    sec_q_alt = list(sec_slice.q_alt)

            mean_played = float(np.mean(q_played_all))
            mean_alt = float(np.mean(q_alt_all))
            if task.v_pub is not None and abs(max(mean_played, mean_alt) - task.v_pub) > 0.25:
                vpub_shrink_cnt += 1

            weights_used = (
                list(task.world_weights[:w_total])
                if task.world_weights is not None and len(task.world_weights) >= w_total
                else None
            )

            # 实际动作均值更高：区分「确认好棋」与「统计弃权」。
            if mean_played >= mean_alt:
                good_comp = PairedWorldComparison(
                    q_best_worlds=q_played_all,
                    q_played_worlds=q_alt_all,
                    world_weights=weights_used,
                    v_pub=None,
                    secondary_q_best_worlds=sec_q_played,
                    secondary_q_played_worlds=sec_q_alt,
                    compatible_hypotheses=task.compatible_hypotheses,
                )
                good_rep = evaluate_abstention(good_comp, cfg=cfg.abstention_cfg)
                if good_rep.is_abstained:
                    abstained_cnt += 1
                    outcome_tag = "abstained"
                else:
                    confirmed_good += 1
                    outcome_tag = "confirmed_good_play"

                # 若人类实战走法先验极低却显著战胜 AI 首选（反确认偏误人类创新盲区），给予 3× 权重入库！
                is_human_innov = False
                innov_weight: float | None = None
                if (
                    task.source in HUMAN_SOURCES
                    and task.snapshot.ai_prob_for_human_action is not None
                    and not good_rep.is_abstained
                ):
                    innov_comp = PairedWorldComparison(
                        q_best_worlds=q_played_all,
                        q_played_worlds=q_alt_all,
                        world_weights=weights_used,
                        v_pub=task.v_pub,
                        secondary_q_best_worlds=sec_q_played,
                        secondary_q_played_worlds=sec_q_alt,
                        compatible_hypotheses=task.compatible_hypotheses,
                    )
                    innov = evaluate_human_innovation_slice(
                        task.snapshot.ai_prob_for_human_action,
                        innov_comp,
                        abstention_cfg=cfg.abstention_cfg,
                    )
                    if innov.is_human_innovation:
                        is_human_innov = True
                        innov_weight = innov.pool_weight
                        innov_hits += 1

                good_cls = BlunderClassification(
                    snapshot=task.snapshot,
                    abstention=good_rep,
                    category=None,
                    severity=BlunderSeverity.NONE,
                    eligible_for_blunder_bank=False,
                    eligible_for_rl_reset=good_rep.recommend_rl_reset and task.snapshot.phase_tag != "mulligan",
                    pool_weight=0.0 if innov_weight is None else innov_weight,
                    diagnostic_note=(
                        "实际动作经 W=24 配对确权显著更优（确认正确决策）。"
                        if not good_rep.is_abstained
                        else good_rep.reason_zh
                    ),
                )
                records.append(
                    record_from_classification(
                        good_cls,
                        pack_sha256=task.pack_sha256,
                        deck0=task.deck0,
                        deck1=task.deck1,
                        seed=task.seed,
                        first_seat=task.first_seat,
                        action_prefix=task.action_prefix,
                        played_action_path=task.played_action_path,
                        best_action_path=task.played_action_path
                        if not good_rep.is_abstained
                        else task.best_action_path,
                        source=task.source,
                        v_pub=task.v_pub,
                        played_action_desc=task.played_action_desc,
                        best_action_desc=task.played_action_desc
                        if not good_rep.is_abstained
                        else task.best_action_desc,
                        snapshot_bytes=task.snapshot_bytes,
                        is_human_innovation=is_human_innov,
                        pool_weight_override=innov_weight,
                        holdout_ratio=cfg.holdout_ratio,
                        extra={
                            **task.extra,
                            "stage_reached": 2,
                            "worlds_used": w_total,
                            "secondary_worlds_used": len(sec_q_played) if sec_q_played else 0,
                            "ai_rejected_action_desc": task.best_action_desc,
                            "decision_outcome": outcome_tag,
                        },
                    )
                )
                continue

            # 备选动作更优：更新短期斩杀统计并运行完整 8 类战略错题分类。
            snap_with_roll = DecisionFeatureSnapshot(
                **{
                    **task.snapshot.__dict__,
                    "best_win_within_2_turns_prob": max(task.snapshot.best_win_within_2_turns_prob, alt_win_2t),
                    "opp_win_within_1_turn_after_played_prob": max(
                        task.snapshot.opp_win_within_1_turn_after_played_prob, opp_win_1t
                    ),
                }
            )
            comp = PairedWorldComparison(
                q_best_worlds=q_alt_all,
                q_played_worlds=q_played_all,
                world_weights=weights_used,
                v_pub=None,
                secondary_q_best_worlds=sec_q_alt,
                secondary_q_played_worlds=sec_q_played,
                compatible_hypotheses=task.compatible_hypotheses,
            )
            cls_res = classify_strategic_blunder(snap_with_roll, comp, abstention_cfg=cfg.abstention_cfg)
            if cls_res.abstention.is_abstained:
                abstained_cnt += 1
                outcome_tag = "abstained"
            elif cls_res.category is not None and cls_res.eligible_for_blunder_bank:
                confirmed_blunders += 1
                outcome_tag = "blunder"
            else:
                outcome_tag = "minor_gap_filtered"

            records.append(
                record_from_classification(
                    cls_res,
                    pack_sha256=task.pack_sha256,
                    deck0=task.deck0,
                    deck1=task.deck1,
                    seed=task.seed,
                    first_seat=task.first_seat,
                    action_prefix=task.action_prefix,
                    played_action_path=task.played_action_path,
                    best_action_path=task.best_action_path,
                    source=task.source,
                    v_pub=task.v_pub,
                    played_action_desc=task.played_action_desc,
                    best_action_desc=task.best_action_desc,
                    snapshot_bytes=task.snapshot_bytes,
                    holdout_ratio=cfg.holdout_ratio,
                    extra={
                        **task.extra,
                        "stage_reached": 2,
                        "worlds_used": w_total,
                        "secondary_worlds_used": len(sec_q_alt) if sec_q_alt else 0,
                        "v_pub_best_gap": None if task.v_pub is None else round(abs(mean_alt - task.v_pub), 4),
                        "decision_outcome": outcome_tag,
                    },
                )
            )

        total_primary = stage1_worlds + stage2_worlds
        baseline_fixed = len(tasks) * cfg.w_cert
        saved_pct = (
            100.0 * max(0.0, float(baseline_fixed - total_primary)) / float(baseline_fixed)
            if baseline_fixed > 0
            else 0.0
        )
        total_rollouts = 2 * (total_primary + secondary_worlds)
        yield_per_1k = (1000.0 * confirmed_blunders / float(total_rollouts)) if total_rollouts > 0 else 0.0

        budget = ComputeBudgetReport(
            total_candidates=len(tasks),
            stage1_candidates=len(tasks),
            stage2_promoted=stage2_promoted,
            stage1_pruned_close_gap=pruned_close,
            stage1_pruned_high_flip=pruned_flip,
            stage1_worlds=stage1_worlds,
            stage2_worlds=stage2_worlds,
            secondary_worlds=secondary_worlds,
            total_primary_worlds=total_primary,
            baseline_fixed_w_cert_worlds=baseline_fixed,
            saved_rollout_pct=saved_pct,
            total_branch_rollouts=total_rollouts,
            confirmed_blunders=confirmed_blunders,
            confirmed_good_plays=confirmed_good,
            abstained_count=abstained_cnt,
            yield_per_1k_rollouts=yield_per_1k,
            vpub_shrinkage_exceeded_25pp=vpub_shrink_cnt,
            human_innovation_hits=innov_hits,
        )

        curriculum = EndgameBankCurriculum(records, config=self.curriculum_cfg)
        train_recs, holdout_recs = curriculum.split_train_holdout(trainable_only=True, check_fingerprints=True)
        assert_zero_series_leakage(train_recs, holdout_recs, check_fingerprints=True)
        return CertificationOutcome(
            records=records,
            budget=budget,
            curriculum=curriculum,
            train_records=train_recs,
            holdout_records=holdout_recs,
        )


# ============================================================================
# 二、高错题密度母源适配器（ArenaBar 人类回放 / 工作台 full_replay / 高温自博弈）
# ============================================================================


@dataclass(frozen=True)
class SourceFilterConfig:
    """高错题密度母源的垃圾时间过滤与最低探索温度配置

    Attributes:
        v_pub_min: 过滤绝境垃圾时间的公开胜率下界，默认 0.12。
        v_pub_max: 过滤必胜垃圾时间的公开胜率上界，默认 0.88。
        lethal_v_pub_bounds: 赛点（`min_points_to_win <= 2`）适度放宽的胜率边界，默认 `(0.06, 0.94)`。
        min_noisy_temperature: 高温探索自博弈母源的最低探索温度门槛，默认 0.80。
        require_terminal_arenabar: ArenaBar 回放是否要求完整终局（False 时也接收已验证前缀局）。
        min_v_swing_for_workbench: 工作台复盘若缺少 `coach_advisor` 显式候选时，筛选关键帧的最小胜率跳变。
    """

    v_pub_min: float = 0.12
    v_pub_max: float = 0.88
    lethal_v_pub_bounds: tuple[float, float] = (0.06, 0.94)
    min_noisy_temperature: float = 0.80
    require_terminal_arenabar: bool = False
    min_v_swing_for_workbench: float = 0.08


def _is_garbage_time(
    v_pub: float | None,
    *,
    phase_tag: str,
    min_points_to_win: int,
    cfg: SourceFilterConfig,
) -> bool:
    if v_pub is None or phase_tag == "mulligan":
        return False
    if min_points_to_win <= 2:
        lo, hi = cfg.lethal_v_pub_bounds
        return not (lo <= v_pub <= hi)
    return not (cfg.v_pub_min <= v_pub <= cfg.v_pub_max)


def _stable_fingerprint(*parts: Any) -> str:
    payload = json.dumps(list(parts), ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def _extract_wire_or_empty(raw: Any) -> list[list[int]]:
    if not isinstance(raw, list):
        return []
    out: list[list[int]] = []
    for row in raw:
        if isinstance(row, (list, tuple)) and len(row) == 4 and all(isinstance(x, int) for x in row):
            out.append([int(row[0]), int(row[1]), int(row[2]), int(row[3])])
        else:
            return []
    return out


def _extract_prefix_wires(raw: Any) -> list[list[list[int]]]:
    if not isinstance(raw, list):
        return []
    out: list[list[list[int]]] = []
    for item in raw:
        wire = _extract_wire_or_empty(item)
        if not wire:
            return []
        out.append(wire)
    return out


def _deck_id_from_arenabar_seat(seat_obj: Mapping[str, Any], seat_idx: int) -> str:
    legend = str(seat_obj.get("legend") or f"seat{seat_idx}").removeprefix("riftbound:")
    main = sorted(str(c) for c in (seat_obj.get("main") or ()))
    digest = hashlib.sha256(json.dumps([legend, main], sort_keys=True).encode("utf-8")).hexdigest()[:8]
    return f"ab_{legend}_{digest}"


@dataclass
class SourceAdaptationStats:
    """母源解析与垃圾时间过滤统计"""

    raw_frames_seen: int = 0
    filtered_garbage_time: int = 0
    filtered_low_temperature: int = 0
    filtered_missing_contrast: int = 0
    tasks_emitted: int = 0


class HumanAndNoisySourceAdapter:
    """统一适配 ArenaBar 人类回放、工作台 `full_replay` 与高温探索自博弈轨迹的母源适配器

    Attributes:
        filter_cfg: 垃圾时间与最低温度过滤配置。
        default_pack_sha256: 原始记录缺失 `pack_sha256` 时使用的默认卡包摘要。
    """

    def __init__(
        self,
        filter_cfg: SourceFilterConfig | None = None,
        *,
        default_pack_sha256: str = "",
    ) -> None:
        """初始化高错题密度母源适配器

        Args:
            filter_cfg: 过滤门槛配置。
            default_pack_sha256: 默认规则包 SHA-256。
        """
        self.filter_cfg = filter_cfg or SourceFilterConfig()
        self.default_pack_sha256 = default_pack_sha256

    def adapt_arenabar_replay(
        self,
        payload: Mapping[str, Any],
        *,
        stats: SourceAdaptationStats | None = None,
    ) -> list[CandidateEvalTask]:
        """解析 ArenaBar `.kernel_replay.json` 人类回放并筛选高张力候选帧

        Args:
            payload: ArenaBar 导出 JSON 字典（含 `opening`、`decisions`、`verification`）。
            stats: 可选累计统计对象。

        Returns:
            通过 `v_pub` 垃圾时间过滤的 `CandidateEvalTask` 列表。
        """
        st = stats if stats is not None else SourceAdaptationStats()
        verification = payload.get("verification") if isinstance(payload.get("verification"), Mapping) else {}
        if self.filter_cfg.require_terminal_arenabar and not bool(verification.get("reached_terminal", False)):
            return []

        opening = payload.get("opening") if isinstance(payload.get("opening"), Mapping) else {}
        seats = opening.get("seats") if isinstance(opening.get("seats"), list) else []
        if len(seats) >= 2 and isinstance(seats[0], Mapping) and isinstance(seats[1], Mapping):
            deck0 = str(payload.get("deck0") or _deck_id_from_arenabar_seat(seats[0], 0))
            deck1 = str(payload.get("deck1") or _deck_id_from_arenabar_seat(seats[1], 1))
            leg0 = str(seats[0].get("legend") or deck0).removeprefix("riftbound:")
            leg1 = str(seats[1].get("legend") or deck1).removeprefix("riftbound:")
            legend_pair = f"{leg0}_vs_{leg1}"
        else:
            deck0 = str(payload.get("deck0") or "arenabar_s0")
            deck1 = str(payload.get("deck1") or "arenabar_s1")
            legend_pair = f"{deck0}_vs_{deck1}"

        series_raw = str(payload.get("series_id") or payload.get("series") or "").strip()
        slot_raw = str(payload.get("slot") or "").strip()
        default_gid = (
            f"{series_raw}_{slot_raw}" if (series_raw and slot_raw) else _stable_fingerprint(deck0, deck1, opening)
        )
        game_id = str(payload.get("game_id") or payload.get("match_id") or default_gid)
        series_id = series_raw or game_id
        pack_sha = str(payload.get("pack_sha256") or self.default_pack_sha256)
        first_seat = int(opening.get("first", payload.get("first_seat", 0)))
        seed = int(payload.get("seed", int(hashlib.sha256(game_id.encode("utf-8")).hexdigest()[:12], 16)))

        decisions = payload.get("decisions") if isinstance(payload.get("decisions"), list) else []
        tasks: list[CandidateEvalTask] = []
        prefix_wires: list[list[list[int]]] = []

        for step_idx, dec in enumerate(decisions):
            if not isinstance(dec, Mapping):
                continue
            st.raw_frames_seen += 1
            turn = int(dec.get("turn", max(0, step_idx // 4)))
            actor = int(dec.get("seat", dec.get("actor", 0)))
            raw_phase = str(dec.get("phase_tag") or "").strip().lower()
            if not raw_phase:
                win_str = str(dec.get("window") or "")
                ph_str = str(dec.get("phase") or "")
                if turn == 0 or "Mulligan" in win_str or ph_str == "Opening":
                    raw_phase = "mulligan"
                elif "Showdown" in win_str or ph_str == "Combat":
                    raw_phase = "battle"
                elif "SpellPriority" in win_str or "Chain" in win_str:
                    raw_phase = "chain"
                elif "Trigger" in win_str:
                    raw_phase = "trigger"
                else:
                    raw_phase = "main"
            phase_tag = raw_phase
            v_pub_raw = dec.get("v_pub")
            v_pub = None if v_pub_raw is None else float(v_pub_raw)
            ptw_actor = int(dec.get("points_to_win_actor", 8))
            ptw_opp = int(dec.get("points_to_win_opp", 8))

            played_wire = _extract_wire_or_empty(dec.get("played_action_path") or dec.get("wire"))
            alt_wire = _extract_wire_or_empty(dec.get("alt_action_path") or dec.get("best_action_path"))
            has_alt = bool(alt_wire or dec.get("alt_action") is not None or dec.get("best_action") is not None)

            if _is_garbage_time(
                v_pub, phase_tag=phase_tag, min_points_to_win=min(ptw_actor, ptw_opp), cfg=self.filter_cfg
            ):
                st.filtered_garbage_time += 1
                if played_wire:
                    prefix_wires.append(played_wire)
                continue

            if not has_alt:
                st.filtered_missing_contrast += 1
                if played_wire:
                    prefix_wires.append(played_wire)
                continue

            fp = str(dec.get("public_board_fingerprint") or _stable_fingerprint("ab", game_id, turn, step_idx, actor))
            snap = DecisionFeatureSnapshot(
                game_id=game_id,
                series_id=series_id,
                turn=turn,
                step=step_idx,
                actor=actor,
                phase_tag=phase_tag,
                public_board_fingerprint=fp,
                legend_pair=legend_pair,
                points_to_win_actor=ptw_actor,
                points_to_win_opp=ptw_opp,
                occupied_battlefields=int(dec.get("occupied_battlefields", 0)),
                contested_battlefields=int(dec.get("contested_battlefields", 0)),
                concealed_count=int(dec.get("concealed_count", 0)),
                is_chain_window=bool(dec.get("is_chain_window", phase_tag == "chain")),
                is_showdown=bool(dec.get("is_showdown", phase_tag == "battle")),
                actor_available_resources=int(dec.get("actor_available_resources", 0)),
                opp_available_resources=int(dec.get("opp_available_resources", 0)),
                played_verb=int(dec.get("played_verb", VERB_PLAY)),
                best_verb=int(dec.get("best_verb", VERB_PASS)),
                played_trans28=dec.get("played_trans28"),
                best_trans28=dec.get("best_trans28"),
                all_pass_own_lethal=bool(dec.get("all_pass_own_lethal", False)),
                all_pass_opp_lethal=bool(dec.get("all_pass_opp_lethal", False)),
                all_pass_provably_lost=bool(dec.get("all_pass_provably_lost", False)),
                played_commits_to_battlefield=int(dec.get("played_commits_to_battlefield", 0)),
                best_commits_to_battlefield=int(dec.get("best_commits_to_battlefield", 0)),
                played_retreats_from_battlefield=bool(dec.get("played_retreats_from_battlefield", False)),
                has_instant_response_in_hand_or_hidden=bool(dec.get("has_instant_response_in_hand_or_hidden", False)),
                min_reaction_cost=int(dec.get("min_reaction_cost", 0)),
                best_keeps_counter_response_next_turn=bool(dec.get("best_keeps_counter_response_next_turn", False)),
                played_action_in_best_pv_same_turn=bool(dec.get("played_action_in_best_pv_same_turn", False)),
                uses_rune_recycle_or_ramp=bool(dec.get("uses_rune_recycle_or_ramp", False)),
                ai_prob_for_human_action=(
                    None if dec.get("ai_prob_for_human_action") is None else float(dec["ai_prob_for_human_action"])
                ),
            )
            tasks.append(
                CandidateEvalTask(
                    snapshot=snap,
                    pack_sha256=pack_sha,
                    deck0=deck0,
                    deck1=deck1,
                    seed=seed,
                    first_seat=first_seat,
                    action_prefix=[list(w) for w in prefix_wires],
                    played_action_path=played_wire,
                    best_action_path=alt_wire,
                    source=SOURCE_ARENABAR_HUMAN,
                    v_pub=v_pub,
                    played_action_desc=str(dec.get("played_action_desc") or ""),
                    best_action_desc=str(dec.get("best_action_desc") or ""),
                    extra={
                        "arenabar_terminal": bool(verification.get("reached_terminal", False)),
                        "banlist_waived": bool(payload.get("banlist_waived", False)),
                        "winner_seat": payload.get("winner_seat"),
                    },
                )
            )
            st.tasks_emitted += 1
            if played_wire:
                prefix_wires.append(played_wire)
        return tasks

    def adapt_workbench_full_replay(
        self,
        payload: Mapping[str, Any],
        *,
        stats: SourceAdaptationStats | None = None,
    ) -> list[CandidateEvalTask]:
        """解析工作台 `scope == "full_replay"` 导出 JSON 并抽取关键待确权帧

        Args:
            payload: 工作台导出的完整复盘 JSON 对象。
            stats: 可选累计统计对象。

        Returns:
            通过垃圾时间过滤的 `CandidateEvalTask` 列表。
        """
        st = stats if stats is not None else SourceAdaptationStats()
        match_id = str(payload.get("match_id") or payload.get("game_id") or "wb_replay")
        series_id = str(payload.get("series_id") or payload.get("pair_id") or match_id)
        pack_sha = str(payload.get("pack_sha256") or self.default_pack_sha256)
        decks = list(payload.get("decks") or payload.get("deck_slugs") or ["wb_s0", "wb_s1"])
        deck0 = str(decks[0]) if len(decks) >= 1 else "wb_s0"
        deck1 = str(decks[1]) if len(decks) >= 2 else "wb_s1"
        legend_pair = f"{deck0}_vs_{deck1}"
        session_info = payload.get("session") if isinstance(payload.get("session"), Mapping) else {}
        seed = int(payload.get("seed", session_info.get("seed", 0)))
        first_seat = int(payload.get("first_seat", session_info.get("first_seat", 0)))

        # 优先消费 analysis_history / frames，兼容按 step 键索引的字典或有序列表。
        raw_frames: list[tuple[int, Mapping[str, Any]]] = []
        hist = payload.get("analysis_history")
        if isinstance(hist, Mapping):
            for k, v in sorted(hist.items(), key=lambda kv: int(kv[0])):
                if isinstance(v, Mapping):
                    raw_frames.append((int(k), v))
        elif isinstance(payload.get("frames"), list):
            for idx, item in enumerate(payload["frames"]):
                if isinstance(item, Mapping):
                    raw_frames.append((int(item.get("step", idx)), item))

        tasks: list[CandidateEvalTask] = []
        prev_vpub: dict[int, float] = {}
        for step_idx, frame in raw_frames:
            st.raw_frames_seen += 1
            turn = int(frame.get("turn", 0))
            actor = int(frame.get("actor", frame.get("seat", 0)))
            phase_tag = str(frame.get("phase_tag") or ("mulligan" if turn == 0 else "main"))
            v_pub_raw = frame.get("public_winrate", frame.get("v_pub"))
            v_pub = None if v_pub_raw is None else float(v_pub_raw)
            ptw_actor = int(frame.get("points_to_win_actor", 8))
            ptw_opp = int(frame.get("points_to_win_opp", 8))

            swing = abs(v_pub - prev_vpub[actor]) if (v_pub is not None and actor in prev_vpub) else 0.0
            if v_pub is not None:
                prev_vpub[actor] = v_pub

            if _is_garbage_time(
                v_pub, phase_tag=phase_tag, min_points_to_win=min(ptw_actor, ptw_opp), cfg=self.filter_cfg
            ):
                st.filtered_garbage_time += 1
                continue

            advisor = frame.get("coach_advisor") if isinstance(frame.get("coach_advisor"), Mapping) else {}
            played_wire = _extract_wire_or_empty(frame.get("played_action_path"))
            alt_wire = _extract_wire_or_empty(frame.get("best_action_path"))
            has_contrast = bool(
                alt_wire
                or frame.get("best_action") is not None
                or advisor.get("candidates")
                or swing >= self.filter_cfg.min_v_swing_for_workbench
            )
            if not has_contrast:
                st.filtered_missing_contrast += 1
                continue

            fp = str(
                frame.get("public_board_fingerprint") or _stable_fingerprint("wb", match_id, turn, step_idx, actor)
            )
            snap = DecisionFeatureSnapshot(
                game_id=match_id,
                series_id=series_id,
                turn=turn,
                step=step_idx,
                actor=actor,
                phase_tag=phase_tag,
                public_board_fingerprint=fp,
                legend_pair=legend_pair,
                points_to_win_actor=ptw_actor,
                points_to_win_opp=ptw_opp,
                occupied_battlefields=int(frame.get("occupied_battlefields", 0)),
                contested_battlefields=int(frame.get("contested_battlefields", 0)),
                concealed_count=int(frame.get("concealed_count", 0)),
                is_chain_window=bool(frame.get("is_chain_window", phase_tag == "chain")),
                is_showdown=bool(frame.get("is_showdown", phase_tag == "battle")),
                actor_available_resources=int(frame.get("actor_available_resources", 0)),
                opp_available_resources=int(frame.get("opp_available_resources", 0)),
                played_verb=int(frame.get("played_verb", VERB_PLAY)),
                best_verb=int(frame.get("best_verb", VERB_PASS)),
                played_trans28=frame.get("played_trans28"),
                best_trans28=frame.get("best_trans28"),
                all_pass_own_lethal=bool(frame.get("all_pass_own_lethal", False)),
                all_pass_opp_lethal=bool(frame.get("all_pass_opp_lethal", False)),
                all_pass_provably_lost=bool(frame.get("all_pass_provably_lost", False)),
                played_commits_to_battlefield=int(frame.get("played_commits_to_battlefield", 0)),
                best_commits_to_battlefield=int(frame.get("best_commits_to_battlefield", 0)),
                played_retreats_from_battlefield=bool(frame.get("played_retreats_from_battlefield", False)),
                has_instant_response_in_hand_or_hidden=bool(frame.get("has_instant_response_in_hand_or_hidden", False)),
                min_reaction_cost=int(frame.get("min_reaction_cost", 0)),
                best_keeps_counter_response_next_turn=bool(frame.get("best_keeps_counter_response_next_turn", False)),
                played_action_in_best_pv_same_turn=bool(frame.get("played_action_in_best_pv_same_turn", False)),
                uses_rune_recycle_or_ramp=bool(frame.get("uses_rune_recycle_or_ramp", False)),
                ai_prob_for_human_action=(
                    None if frame.get("ai_prob_for_human_action") is None else float(frame["ai_prob_for_human_action"])
                ),
            )
            tasks.append(
                CandidateEvalTask(
                    snapshot=snap,
                    pack_sha256=pack_sha,
                    deck0=deck0,
                    deck1=deck1,
                    seed=seed,
                    first_seat=first_seat,
                    action_prefix=_extract_prefix_wires(frame.get("action_prefix")),
                    played_action_path=played_wire,
                    best_action_path=alt_wire,
                    source=SOURCE_WORKBENCH_REPLAY,
                    v_pub=v_pub,
                    played_action_desc=str(frame.get("played_label_zh") or frame.get("played_action_desc") or ""),
                    best_action_desc=str(frame.get("best_label_zh") or frame.get("best_action_desc") or ""),
                    extra={
                        "workbench_scope": str(payload.get("scope", "full_replay")),
                        "v_pub_swing": round(swing, 4),
                        "ui_played_action": frame.get("played_action"),
                        "ui_best_action": frame.get("best_action"),
                    },
                )
            )
            st.tasks_emitted += 1
        return tasks

    def adapt_noisy_selfplay_trajectory(
        self,
        payload: Mapping[str, Any],
        *,
        stats: SourceAdaptationStats | None = None,
    ) -> list[CandidateEvalTask]:
        """解析高温探索自博弈轨迹（`temperature >= 0.8`）并过滤低探索/垃圾时间帧

        Args:
            payload: 高温探索对局轨迹字典（含 `temperature`、`frames` / `steps`）。
            stats: 可选累计统计对象。

        Returns:
            满足高温探索与焦灼张力条件的 `CandidateEvalTask` 列表。
        """
        st = stats if stats is not None else SourceAdaptationStats()
        traj_temp = float(payload.get("temperature", 0.0))
        frames = payload.get("frames") or payload.get("steps") or []
        if not isinstance(frames, list):
            return []

        game_id = str(payload.get("game_id") or "noisy_game")
        series_id = str(payload.get("series_id") or game_id)
        pack_sha = str(payload.get("pack_sha256") or self.default_pack_sha256)
        deck0 = str(payload.get("deck0") or "selfplay_d0")
        deck1 = str(payload.get("deck1") or "selfplay_d1")
        legend_pair = str(payload.get("legend_pair") or f"{deck0}_vs_{deck1}")
        seed = int(payload.get("seed", 0))
        first_seat = None if payload.get("first_seat") is None else int(payload["first_seat"])

        tasks: list[CandidateEvalTask] = []
        for idx, frame in enumerate(frames):
            if not isinstance(frame, Mapping):
                continue
            st.raw_frames_seen += 1
            step_temp = float(frame.get("temperature", traj_temp))
            if step_temp < self.filter_cfg.min_noisy_temperature:
                st.filtered_low_temperature += 1
                continue

            turn = int(frame.get("turn", 0))
            step = int(frame.get("step", idx))
            actor = int(frame.get("actor", 0))
            phase_tag = str(frame.get("phase_tag") or ("mulligan" if turn == 0 else "main"))
            v_pub_raw = frame.get("v_pub")
            v_pub = None if v_pub_raw is None else float(v_pub_raw)
            ptw_actor = int(frame.get("points_to_win_actor", 8))
            ptw_opp = int(frame.get("points_to_win_opp", 8))

            if _is_garbage_time(
                v_pub, phase_tag=phase_tag, min_points_to_win=min(ptw_actor, ptw_opp), cfg=self.filter_cfg
            ):
                st.filtered_garbage_time += 1
                continue

            played_wire = _extract_wire_or_empty(frame.get("played_action_path"))
            alt_wire = _extract_wire_or_empty(frame.get("best_action_path") or frame.get("greedy_action_path"))
            if not played_wire and not alt_wire and frame.get("played_verb") is None:
                st.filtered_missing_contrast += 1
                continue

            fp = str(frame.get("public_board_fingerprint") or _stable_fingerprint("ns", game_id, turn, step, actor))
            snap = DecisionFeatureSnapshot(
                game_id=game_id,
                series_id=series_id,
                turn=turn,
                step=step,
                actor=actor,
                phase_tag=phase_tag,
                public_board_fingerprint=fp,
                legend_pair=legend_pair,
                points_to_win_actor=ptw_actor,
                points_to_win_opp=ptw_opp,
                occupied_battlefields=int(frame.get("occupied_battlefields", 0)),
                contested_battlefields=int(frame.get("contested_battlefields", 0)),
                concealed_count=int(frame.get("concealed_count", 0)),
                is_chain_window=bool(frame.get("is_chain_window", phase_tag == "chain")),
                is_showdown=bool(frame.get("is_showdown", phase_tag == "battle")),
                actor_available_resources=int(frame.get("actor_available_resources", 0)),
                opp_available_resources=int(frame.get("opp_available_resources", 0)),
                played_verb=int(frame.get("played_verb", VERB_PLAY)),
                best_verb=int(frame.get("best_verb", VERB_PASS)),
                played_trans28=frame.get("played_trans28"),
                best_trans28=frame.get("best_trans28"),
                all_pass_own_lethal=bool(frame.get("all_pass_own_lethal", False)),
                all_pass_opp_lethal=bool(frame.get("all_pass_opp_lethal", False)),
                all_pass_provably_lost=bool(frame.get("all_pass_provably_lost", False)),
                played_commits_to_battlefield=int(frame.get("played_commits_to_battlefield", 0)),
                best_commits_to_battlefield=int(frame.get("best_commits_to_battlefield", 0)),
                played_retreats_from_battlefield=bool(frame.get("played_retreats_from_battlefield", False)),
                has_instant_response_in_hand_or_hidden=bool(frame.get("has_instant_response_in_hand_or_hidden", False)),
                min_reaction_cost=int(frame.get("min_reaction_cost", 0)),
                best_keeps_counter_response_next_turn=bool(frame.get("best_keeps_counter_response_next_turn", False)),
                played_action_in_best_pv_same_turn=bool(frame.get("played_action_in_best_pv_same_turn", False)),
                uses_rune_recycle_or_ramp=bool(frame.get("uses_rune_recycle_or_ramp", False)),
                short_term_vpub_gap_1turn=(
                    None
                    if frame.get("short_term_vpub_gap_1turn") is None
                    else float(frame["short_term_vpub_gap_1turn"])
                ),
            )
            tasks.append(
                CandidateEvalTask(
                    snapshot=snap,
                    pack_sha256=pack_sha,
                    deck0=deck0,
                    deck1=deck1,
                    seed=seed,
                    first_seat=first_seat,
                    action_prefix=_extract_prefix_wires(frame.get("action_prefix")),
                    played_action_path=played_wire,
                    best_action_path=alt_wire,
                    source=SOURCE_NOISY_SELFPLAY,
                    v_pub=v_pub,
                    played_action_desc=str(frame.get("played_action_desc") or ""),
                    best_action_desc=str(frame.get("best_action_desc") or ""),
                    extra={"explore_temperature": step_temp},
                )
            )
            st.tasks_emitted += 1
        return tasks

    def adapt_source(
        self,
        payload: Mapping[str, Any],
        *,
        stats: SourceAdaptationStats | None = None,
    ) -> list[CandidateEvalTask]:
        """自动识别母源类型（ArenaBar / 工作台 full_replay / 高温自博弈）并分发解析

        Args:
            payload: 原始 JSON 对象。
            stats: 可选累计统计对象。

        Returns:
            解析且过滤后的 `CandidateEvalTask` 列表。
        """
        if "opening" in payload and "decisions" in payload:
            return self.adapt_arenabar_replay(payload, stats=stats)
        if payload.get("scope") in ("full_replay", "seat") or "analysis_history" in payload:
            return self.adapt_workbench_full_replay(payload, stats=stats)
        return self.adapt_noisy_selfplay_trajectory(payload, stats=stats)


# ============================================================================
# 三、真实 ArenaBar 人类回放实局挖掘后端与实战管线（Feat4EnvPool + 双检查点）
# ============================================================================


@dataclass(frozen=True)
class ArenaBarLiveMiningConfig:
    """真实 ArenaBar `.kernel_replay.json` 人类回放两阶段错题挖掘配置

    Attributes:
        games_dir: ArenaBar 全通回放目录（包含 `*.kernel_replay.json`）。
        pack_path: 与回放匹配的规则包 `.tcgpak` 路径（如 `riftbound_wave6.tcgpak`）。
        decks_dir: 用于初始化环境池拓扑的参考构筑目录。
        embeddings_path: 冻结卡文 BGE-M3 嵌入 `.safetensors` 路径。
        embeddings_meta_path: 嵌入清单 `.json` 路径。
        primary_weights: 主评估/续演模型 `.inference.safetensors` 路径（如 `rnad_u013723`）。
        secondary_weights: 第二独立检查点路径（如 `M1_star_pureB`），用于 Gate 3 一致性复核。
        out_dir: 产物输出目录（建议放入 scratch 目录，严禁污染代码仓库）。
        num_games: 抽样处理的真实人类对局数，默认 24。
        max_slots_per_game: 每局经 `load_human_replay_game` 载入的最大决策槽数，默认 44。
        max_candidates_per_game: 每局送入两阶段配对验证的最大关键分歧帧数，默认 3。
        max_total_candidates: 整轮演练送入两阶段验证的候选帧总数上限，默认 60。
        w_fast: Stage 1 快筛配对世界数，默认 6。
        w_cert: Stage 2 高置信确权总配对世界数，默认 24。
        secondary_worlds: Stage 2 双检查点 Gate 3 复核世界数，默认 12。
        only_standard_legal: 是否仅抽样 `banlist_waived == False` 的标准合法人类局（保证 `WorldPlan` 暗区重采样全通）。
        verify_replay: 是否对最终入库的全部人类错题残局执行 Turn-0 独立重放指纹验真。
        seed: 顶层确定性随机种子。
        device: 推理设备（`auto` / `cuda` / `cpu`）。
    """

    games_dir: Path
    pack_path: Path
    decks_dir: Path
    embeddings_path: Path
    embeddings_meta_path: Path
    primary_weights: Path
    secondary_weights: Path | None = None
    out_dir: Path = Path("human_replay_mining_out")
    num_games: int = 24
    max_slots_per_game: int = 44
    max_candidates_per_game: int = 3
    max_total_candidates: int = 60
    w_fast: int = 6
    w_cert: int = 24
    secondary_worlds: int = 12
    only_standard_legal: bool = True
    verify_replay: bool = True
    seed: int = 20261225
    device: str = "auto"


def _wire_first_verb(wire: Sequence[Sequence[int]]) -> int:
    for row in wire:
        if int(row[0]) == 0:
            return int(row[1])
    return VERB_PASS


class ArenaBarBridgeBackend:
    """对接真实 `Feat4EnvPool` + `mutate_slot_worldplan` + 双检查点的 CRN 续演后端

    单池划分两区：前 `source_cap` 槽缓存当前人类对局的全部决策快照（同局多候选零重载），
    后 `2 * w_cert` 槽并发执行 CRN 暗区重采样与贪心终局续演。
    """

    def __init__(
        self,
        pool: Any,
        primary_model: Any,
        secondary_model: Any | None,
        *,
        device: Any,
        use_bf16: bool,
        source_cap: int,
        w_cert: int,
        base_seed: int,
        max_rollout_steps: int = 220,
    ) -> None:
        """初始化真实桥接多世界续演后端

        Args:
            pool: 槽数至少为 `source_cap + 2 * w_cert` 的特权 `Feat4EnvPool`。
            primary_model: 主评估模型（如 `u13723`）。
            secondary_model: 可选次级检查点模型（如 `M1*`）。
            device: PyTorch 推理设备。
            use_bf16: 是否启用 CUDA BF16 混合精度。
            source_cap: 前段用于加载人类回放局面的槽位容量。
            w_cert: 单次最大确权世界数。
            base_seed: 确定性暗区采样基础种子。
            max_rollout_steps: 单次续演最大步数保护上限。
        """
        self._pool = pool
        self._primary_model = primary_model
        self._secondary_model = secondary_model
        self._device = device
        self._use_bf16 = use_bf16
        self._source_cap = source_cap
        self._w_cert = w_cert
        self._base_seed = base_seed
        self._max_rollout_steps = max_rollout_steps
        self._loaded_replay: str | None = None
        self._slot_by_decision: dict[int, int] = {}
        self.worldplan_errors: int = 0
        self.worldplan_unchanged: int = 0
        self.call_log: list[tuple[str, tuple[int, ...], bool]] = []

    def _ensure_source_slot(self, task: CandidateEvalTask) -> int | None:
        replay_path = str(task.extra.get("arenabar_replay_path") or "")
        dec_idx = task.extra.get("decision_idx")
        if not replay_path or dec_idx is None:
            return None
        if self._loaded_replay != replay_path:
            rows = self._pool.load_human_replay_game(
                replay_path,
                seed=int(task.seed),
                max_slots=self._source_cap,
            )
            self._loaded_replay = replay_path
            self._slot_by_decision = {int(r["decision_idx"]): int(r["slot_id"]) for r in rows}
        return self._slot_by_decision.get(int(dec_idx))

    def run_worlds(
        self,
        task: CandidateEvalTask,
        world_indices: Sequence[int],
        *,
        secondary: bool = False,
    ) -> WorldRolloutSlice | None:
        """在真实 `Feat4EnvPool` 上对 `world_indices` 执行 CRN 暗区重采样与配对续演"""
        from tcg_ai.games.riftbound.evaluation.endgame_common import evaluate_policy_batch

        model = self._secondary_model if secondary else self._primary_model
        if model is None:
            return None
        src_slot = self._ensure_source_slot(task)
        if src_slot is None:
            return None

        idx_tuple = tuple(int(i) for i in world_indices)
        if not idx_tuple:
            return WorldRolloutSlice(q_played=(), q_alt=())
        self.call_log.append((task.snapshot.public_board_fingerprint, idx_tuple, secondary))

        actor = int(task.snapshot.actor)
        root_turn = int(task.snapshot.turn)
        fp_hash = int(hashlib.sha256(task.snapshot.public_board_fingerprint.encode("utf-8")).hexdigest()[:12], 16)
        roll_base = self._source_cap

        slot_meta: dict[int, tuple[int, int]] = {}
        init_steps: list[tuple[int, list[list[int]]]] = []
        valid_positions: list[int] = []

        for k, w_idx in enumerate(idx_tuple):
            s_played = roll_base + 2 * k
            s_alt = roll_base + 2 * k + 1
            sample_seed = (self._base_seed ^ fp_hash ^ (w_idx * 0x9E3779B97F4A7C15 + 1)) & 0xFFFFFFFFFFFFFFFF
            world_seed = (self._base_seed ^ (fp_hash * 3) ^ (w_idx * 0xBF58476D1CE4E5B9 + 7)) & 0xFFFFFFFFFFFFFFFF
            try:
                changed = self._pool.mutate_slot_worldplan(src_slot, s_played, sample_seed, world_seed)
                if not changed:
                    self.worldplan_unchanged += 1
            except ValueError:
                self.worldplan_errors += 1
                continue
            self._pool.diagnostic_copy_slots(s_played, [s_alt])
            slot_meta[s_played] = (k, 0)
            slot_meta[s_alt] = (k, 1)
            init_steps.append((s_played, task.played_action_path))
            init_steps.append((s_alt, task.best_action_path))
            valid_positions.append(k)

        if not init_steps:
            return None

        res_played: dict[int, float] = {}
        res_alt: dict[int, float] = {}
        alt_fast_wins = 0
        alt_runs = 0
        played_fast_losses = 0
        played_runs = 0

        winners, errors, _folded = self._pool.step_resilient_and_fold_forced(init_steps, 32)
        active_slots: set[int] = set()
        for (s_id, _wire), win, err in zip(init_steps, winners, errors, strict=True):
            k, branch = slot_meta[s_id]
            if err is not None:
                continue
            if win is not None:
                won = 1.0 if int(win) == actor else 0.0
                if branch == 0:
                    res_played[k] = won
                    played_runs += 1
                    if won == 0.0:
                        played_fast_losses += 1
                else:
                    res_alt[k] = won
                    alt_runs += 1
                    if won == 1.0:
                        alt_fast_wins += 1
            else:
                active_slots.add(s_id)

        step_cnt = 0
        while active_slots and step_cnt < self._max_rollout_steps:
            step_cnt += 1
            ordered = sorted(active_slots)
            turns_info = self._pool.slot_turns_and_actors(ordered)
            turn_by_slot = {s: int(t) for s, (t, _a, _m) in zip(ordered, turns_info, strict=True)}
            evals, eval_errs = evaluate_policy_batch(
                self._pool,
                model,
                ordered,
                device=self._device,
                use_bf16=self._use_bf16,
                greedy=True,
                return_all_legal=False,
                need_entropy=False,
            )
            for es in eval_errs:
                active_slots.discard(es)
            step_batch = [(s, ev.chosen_wire) for s, ev in evals.items()]
            if not step_batch:
                break
            w_list, e_list, _f = self._pool.step_resilient_and_fold_forced(step_batch, 32)
            for (s_id, _w), win, err in zip(step_batch, w_list, e_list, strict=True):
                if err is not None:
                    active_slots.discard(s_id)
                    continue
                if win is not None:
                    active_slots.discard(s_id)
                    k, branch = slot_meta[s_id]
                    won = 1.0 if int(win) == actor else 0.0
                    t_delta = max(0, turn_by_slot.get(s_id, root_turn) - root_turn)
                    if branch == 0:
                        res_played[k] = won
                        played_runs += 1
                        if won == 0.0 and t_delta <= 1:
                            played_fast_losses += 1
                    else:
                        res_alt[k] = won
                        alt_runs += 1
                        if won == 1.0 and t_delta <= 2:
                            alt_fast_wins += 1

        if active_slots:
            rem = sorted(active_slots)
            turns_info = self._pool.slot_turns_and_actors(rem)
            actor_by_slot = {s: int(a) for s, (_t, a, _m) in zip(rem, turns_info, strict=True)}
            evals, _ = evaluate_policy_batch(
                self._pool,
                model,
                rem,
                device=self._device,
                use_bf16=self._use_bf16,
                greedy=True,
                return_all_legal=False,
                need_entropy=False,
            )
            for s_id, ev in evals.items():
                k, branch = slot_meta[s_id]
                val = ev.v_pub if actor_by_slot.get(s_id, actor) == actor else (1.0 - ev.v_pub)
                if branch == 0:
                    res_played[k] = float(val)
                    played_runs += 1
                else:
                    res_alt[k] = float(val)
                    alt_runs += 1

        q_p_out: list[float] = []
        q_a_out: list[float] = []
        for k in valid_positions:
            if k in res_played and k in res_alt:
                q_p_out.append(res_played[k])
                q_a_out.append(res_alt[k])
        if not q_p_out:
            return None
        return WorldRolloutSlice(
            q_played=tuple(q_p_out),
            q_alt=tuple(q_a_out),
            alt_win_within_2_turns_prob=float(alt_fast_wins / max(1, alt_runs)),
            opp_win_within_1_turn_after_played_prob=float(played_fast_losses / max(1, played_runs)),
        )


def mine_arenabar_human_replays(cfg: ArenaBarLiveMiningConfig) -> dict[str, Any]:
    """对本地真实 ArenaBar `.kernel_replay.json` 人类对局执行两阶段错题挖掘与重放验真

    Args:
        cfg: 真实 ArenaBar 人类回放挖掘配置。

    Returns:
        包含解析率、焦灼保留率、两阶段实测算力节省率、8 类错题分布、人类创新盲区实例、
        85/15 零泄漏校验与 Turn-0 重放验真回执的完整战报字典。
    """
    import torch

    from tcg_ai.common.checkpoint.weights import (
        load_v4_inference_safetensors_compat,
        read_v4_config_from_safetensors,
    )
    from tcg_ai.common.feat4 import V4Model
    from tcg_ai.common.features.card_table import load_aligned_card_features
    from tcg_ai.common.features.contracts import compute_file_sha256
    from tcg_ai.common.features.rules import Feat4Rules
    from tcg_ai.common.training.runtime import bridge
    from tcg_ai.games.riftbound.evaluation.endgame_common import (
        describe_wire_action,
        evaluate_policy_batch,
        wire_key,
    )

    t0 = time.perf_counter()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    use_bf16 = device.type == "cuda"
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    all_paths = sorted(Path(cfg.games_dir).glob("*.kernel_replay.json"))
    selected_files: list[tuple[Path, dict[str, Any]]] = []
    corpus_scanned = 0
    corpus_banlist_waived = 0
    corpus_non_terminal = 0
    seen_series_pick: set[str] = set()

    for path in all_paths:
        corpus_scanned += 1
        meta = json.loads(path.read_text(encoding="utf-8"))
        if not bool((meta.get("verification") or {}).get("reached_terminal", False)):
            corpus_non_terminal += 1
            continue
        if cfg.only_standard_legal and bool(meta.get("banlist_waived", False)):
            corpus_banlist_waived += 1
            continue
        ser = str(meta.get("series") or path.stem)
        if ser in seen_series_pick:
            continue
        seen_series_pick.add(ser)
        selected_files.append((path, meta))
        if len(selected_files) >= cfg.num_games:
            break

    ext = bridge(training=True)
    rules = Feat4Rules(payment_version=2, suppress_basic_runes=True, fold_equivalent_runes=True)
    pool_size = cfg.max_slots_per_game + 2 * cfg.w_cert
    pool = ext.Feat4EnvPool(
        str(cfg.pack_path),
        str(cfg.decks_dir),
        pool_size,
        known_to_viewer=True,
        enable_privileged=True,
        enable_transition=True,
        allow_banned=True,
        **rules.pool_kwargs(),
    )
    card_ids = list(pool.card_ids)
    pack_sha = compute_file_sha256(cfg.pack_path)
    table = load_aligned_card_features(
        card_ids,
        cfg.embeddings_path,
        cfg.embeddings_meta_path,
        struct_features=pool.card_struct_features(),
    )

    def _load_compat_model(wpath: Path) -> tuple[V4Model, dict[str, int]]:
        m_cfg = read_v4_config_from_safetensors(wpath)
        mdl = V4Model(m_cfg, table)
        mdl, load_stats = load_v4_inference_safetensors_compat(wpath, mdl, target_card_ids=card_ids)
        mdl.to(device).eval()
        return mdl, load_stats

    primary_model, primary_compat = _load_compat_model(cfg.primary_weights)
    secondary_model: V4Model | None = None
    secondary_compat: dict[str, int] | None = None
    if cfg.secondary_weights is not None:
        secondary_model, secondary_compat = _load_compat_model(cfg.secondary_weights)

    filter_cfg = SourceFilterConfig()
    games_attempted = len(selected_files)
    games_loaded_ok = 0
    games_load_errors = 0
    total_human_slots_loaded = 0
    non_forced_human_slots = 0
    tension_retained_slots = 0
    disagreement_slots = 0
    unmatched_human_wire = 0

    screened_candidates: list[tuple[float, CandidateEvalTask]] = []
    t_screen = time.perf_counter()

    for g_idx, (replay_path, meta) in enumerate(selected_files):
        game_seed = (cfg.seed + g_idx * 1009) & 0xFFFFFFFFFFFFFFFF
        try:
            rows = pool.load_human_replay_game(
                str(replay_path),
                seed=game_seed,
                max_slots=cfg.max_slots_per_game,
            )
        except ValueError:
            games_load_errors += 1
            continue
        if not rows:
            games_load_errors += 1
            continue

        games_loaded_ok += 1
        total_human_slots_loaded += len(rows)
        slots = [int(r["slot_id"]) for r in rows]

        evals, eval_errs = evaluate_policy_batch(
            pool,
            primary_model,
            slots,
            device=device,
            use_bf16=use_bf16,
            greedy=True,
            return_all_legal=True,
            need_entropy=True,
        )
        valid_rows = [r for r in rows if int(r["slot_id"]) in evals and int(r["slot_id"]) not in eval_errs]
        if not valid_rows:
            continue

        valid_slots = [int(r["slot_id"]) for r in valid_rows]
        metrics_list = pool.endgame_metrics_for_slots(
            valid_slots,
            compute_fingerprints=True,
            compute_legal_count=False,
        )
        metrics_map = {int(m["slot_id"]): m for m in metrics_list}
        main_slots = [s for s in valid_slots if str(metrics_map[s]["phase_tag"]) != "mulligan"]
        all_pass_map: dict[int, dict[str, Any]] = {}
        if main_slots:
            ap = pool.all_pass_outcomes_for_slots(main_slots, 16)
            for idx, sv in enumerate(ap["slot_ids"].tolist()):
                all_pass_map[int(sv)] = {
                    "own_lethal": bool(ap["own_lethal"][idx]),
                    "opp_lethal": bool(ap["opp_lethal"][idx]),
                    "provably_lost_public": bool(ap["provably_lost_public"][idx]),
                }

        trans_batch = pool.observe_and_legal_batch(valid_slots, limit=4096)
        m_slot_to_idx = {int(s): idx for idx, s in enumerate(trans_batch["model_slots"].tolist())}
        frame_offs = trans_batch["frame_offsets"]
        path_syms = trans_batch["sequences"]["symbols"]
        path_offs = trans_batch["sequences"]["offsets"]
        trans_feat = trans_batch.get("transition_feat")
        trans_valid = trans_batch.get("trans_valid")

        opening = meta.get("opening") if isinstance(meta.get("opening"), Mapping) else {}
        seats_meta = opening.get("seats") if isinstance(opening.get("seats"), list) else []
        deck0 = _deck_id_from_arenabar_seat(seats_meta[0], 0) if len(seats_meta) >= 1 else "ab_seat0"
        deck1 = _deck_id_from_arenabar_seat(seats_meta[1], 1) if len(seats_meta) >= 2 else "ab_seat1"
        leg0 = str(seats_meta[0].get("legend", deck0)).removeprefix("riftbound:") if len(seats_meta) >= 1 else deck0
        leg1 = str(seats_meta[1].get("legend", deck1)).removeprefix("riftbound:") if len(seats_meta) >= 2 else deck1
        legend_pair = f"{leg0}_vs_{leg1}"
        series_id = str(meta.get("series") or replay_path.stem.split("_")[0])
        game_id = f"{series_id}_{meta.get('slot', 'G01')}"
        first_seat = int(opening.get("first", 0))

        game_cands: list[tuple[float, CandidateEvalTask]] = []
        for r in valid_rows:
            s_id = int(r["slot_id"])
            ev = evals[s_id]
            if ev.is_forced or len(ev.legal_wires) < 2:
                continue
            non_forced_human_slots += 1

            m = metrics_map[s_id]
            phase_tag = str(m["phase_tag"])
            ptw_actor = int(m["points_to_win_actor"])
            ptw_opp = int(m["points_to_win_opp"])
            if _is_garbage_time(
                ev.v_pub,
                phase_tag=phase_tag,
                min_points_to_win=min(ptw_actor, ptw_opp),
                cfg=filter_cfg,
            ):
                continue
            tension_retained_slots += 1

            human_wire = [[int(x) for x in row] for row in r["human_path"]]
            ai_wire = ev.greedy_wire
            hk = wire_key(human_wire)
            ak = wire_key(ai_wire)
            if hk == ak:
                continue

            # 确认人类实际动作在当前 pv2 合法枚举集合中（排除被基本符文抑制的手动点符文步）。
            legal_prob_map = {wire_key(lw): float(pr) for lw, pr in zip(ev.legal_wires, ev.probs, strict=True)}
            if hk not in legal_prob_map:
                unmatched_human_wire += 1
                continue

            disagreement_slots += 1
            h_prob = legal_prob_map[hk]
            a_prob = legal_prob_map.get(ak, 0.0)
            obs_single = pool.observe_for_slots([s_id])
            h_desc = describe_wire_action(obs_single, human_wire, card_ids)
            a_desc = describe_wire_action(obs_single, ai_wire, card_ids)

            # 跳过几乎不影响胜负的基本符文二选一微调帧。
            if (
                phase_tag == "choice"
                and h_desc.startswith("ChooseSet ")
                and "-rune(" in h_desc
                and a_desc.startswith("ChooseSet ")
                and "-rune(" in a_desc
            ):
                continue

            played_t28: list[float] | None = None
            best_t28: list[float] | None = None
            if s_id in m_slot_to_idx and trans_feat is not None and trans_valid is not None:
                fi = m_slot_to_idx[s_id]
                if bool(trans_valid[fi]):
                    st_i = int(frame_offs[fi])
                    en_i = int(frame_offs[fi + 1])
                    for p_i in range(st_i, en_i):
                        pw = path_syms[int(path_offs[p_i]) : int(path_offs[p_i + 1])].tolist()
                        wk = wire_key(pw)
                        if wk == hk:
                            played_t28 = [float(x) for x in trans_feat[p_i].tolist()]
                        if wk == ak:
                            best_t28 = [float(x) for x in trans_feat[p_i].tolist()]

            played_verb = _wire_first_verb(human_wire)
            best_verb = _wire_first_verb(ai_wire)
            eff_phase = (
                "main" if (phase_tag == "choice" and played_verb == VERB_MOVE and best_verb == VERB_MOVE) else phase_tag
            )
            played_crossed = (played_t28[25] > 0.0) if played_t28 else False
            best_crossed = (best_t28[25] > 0.0) if best_t28 else False
            played_commits = 1 if (played_crossed or played_verb in (VERB_MOVE, VERB_ATTACK)) else 0
            best_commits = 1 if (best_crossed or best_verb in (VERB_MOVE, VERB_ATTACK)) else 0
            ap_info = all_pass_map.get(s_id, {})

            fp = str(m["public_board_fingerprint"])
            snap = DecisionFeatureSnapshot(
                game_id=game_id,
                series_id=series_id,
                turn=int(m["turn"]),
                step=int(r["decision_idx"]),
                actor=int(m["actor"]),
                phase_tag=eff_phase,
                public_board_fingerprint=fp,
                legend_pair=legend_pair,
                points_to_win_actor=ptw_actor,
                points_to_win_opp=ptw_opp,
                occupied_battlefields=int(m["occupied_battlefields"]),
                contested_battlefields=int(m["contested_battlefields"]),
                concealed_count=int(m["concealed_count"]),
                is_chain_window=bool(m["is_chain_window"]),
                is_showdown=bool(m["is_showdown"]),
                actor_available_resources=int(m["actor_available_resources"]),
                opp_available_resources=int(m["opp_available_resources"]),
                played_verb=played_verb,
                best_verb=best_verb,
                played_trans28=played_t28,
                best_trans28=best_t28,
                all_pass_own_lethal=bool(ap_info.get("own_lethal", False)),
                all_pass_opp_lethal=bool(ap_info.get("opp_lethal", False)),
                all_pass_provably_lost=bool(ap_info.get("provably_lost_public", False)),
                played_commits_to_battlefield=played_commits,
                best_commits_to_battlefield=best_commits,
                uses_rune_recycle_or_ramp=(played_verb == VERB_RESOURCE_RECYCLE or best_verb == VERB_RESOURCE_RECYCLE),
                ai_prob_for_human_action=h_prob,
            )

            # 优先级：人类先验极低（高概率漏招或人类神招）+ 关键赛点/交锋/连锁窗 + 焦灼胜率。
            tension = 1.0 - abs(ev.v_pub - 0.5) * 2.0
            prio = (
                3.0 * (1.0 - h_prob)
                + 1.5 * max(0.0, tension)
                + (1.6 if min(ptw_actor, ptw_opp) <= 2 else 0.0)
                + (1.4 if (bool(m["is_chain_window"]) or bool(m["is_showdown"])) else 0.0)
                + (0.8 if bool(r["is_priority_choice"]) else 0.0)
                + (0.5 if a_prob >= 0.60 else 0.0)
            )
            task = CandidateEvalTask(
                snapshot=snap,
                pack_sha256=pack_sha,
                deck0=deck0,
                deck1=deck1,
                seed=game_seed,
                first_seat=first_seat,
                action_prefix=[],
                played_action_path=human_wire,
                best_action_path=ai_wire,
                source=SOURCE_ARENABAR_HUMAN,
                v_pub=ev.v_pub,
                played_action_desc=h_desc,
                best_action_desc=a_desc,
                extra={
                    "arenabar_replay_path": str(replay_path),
                    "arenabar_replay_file": replay_path.name,
                    "decision_idx": int(r["decision_idx"]),
                    "human_winner": int(r["human_winner"]),
                    "raw_phase_tag": phase_tag,
                    "human_prior_prob": round(h_prob, 4),
                    "ai_best_prior_prob": round(a_prob, 4),
                    "policy_entropy": round(ev.entropy, 4),
                    "screening_priority": round(prio, 3),
                },
            )
            game_cands.append((prio, task))

        # 每局选最高优先且回合分散的 Top-K 候选（保持同局任务连续以命中源槽缓存）。
        picked_game: list[tuple[float, CandidateEvalTask]] = []
        for prio, task in sorted(game_cands, key=lambda it: (-it[0], it[1].snapshot.turn, it[1].snapshot.step)):
            if len(picked_game) >= cfg.max_candidates_per_game:
                break
            if any(
                abs(task.snapshot.turn - p_t.snapshot.turn) == 0 and abs(task.snapshot.step - p_t.snapshot.step) < 3
                for _, p_t in picked_game
            ):
                continue
            picked_game.append((prio, task))
        screened_candidates.extend(picked_game)

    screen_sec = time.perf_counter() - t_screen

    # 截断至全局候选上限，按 replay_path 聚簇排序以保证同局只加载一次。
    screened_candidates.sort(key=lambda it: (-it[0], it[1].snapshot.game_id, it[1].snapshot.step))
    kept_tasks = [t for _, t in screened_candidates[: cfg.max_total_candidates]]
    kept_tasks.sort(key=lambda t: (str(t.extra.get("arenabar_replay_path", "")), t.snapshot.step))

    t_cert = time.perf_counter()
    backend = ArenaBarBridgeBackend(
        pool,
        primary_model,
        secondary_model,
        device=device,
        use_bf16=use_bf16,
        source_cap=cfg.max_slots_per_game,
        w_cert=cfg.w_cert,
        base_seed=cfg.seed + 999,
    )
    certifier = TwoStageAdaptiveCertifier(
        AdaptiveCertifierConfig(
            w_fast=cfg.w_fast,
            w_cert=cfg.w_cert,
            secondary_worlds=cfg.secondary_worlds,
            require_secondary_checkpoint=(secondary_model is not None),
            abstention_cfg=AbstentionConfig(bootstrap_samples=2000, seed=cfg.seed),
        ),
        curriculum_cfg=CurriculumConfig(max_bucket_share=0.25),
    )
    outcome = certifier.certify_batch(kept_tasks, backend)
    cert_sec = time.perf_counter() - t_cert

    # 校验零重复世界计算。
    seen_calls: Counter[tuple[str, int, bool]] = Counter()
    for fp, idxs, is_sec in backend.call_log:
        for wi in idxs:
            seen_calls[(fp, wi, is_sec)] += 1
    duplicate_world_runs = sum(1 for c in seen_calls.values() if c > 1)

    # 导出标准 JSONL（全量、可训练错题、train 85%、holdout 15%）。
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_jsonl = export_jsonl(out_dir / "mined_human_all_evaluated.jsonl", outcome.records)
    blunders_jsonl = export_jsonl(out_dir / "mined_human_blunders.jsonl", outcome.curriculum.trainable_records)
    train_jsonl = export_jsonl(out_dir / "mined_human_train.jsonl", outcome.train_records)
    holdout_jsonl = export_jsonl(out_dir / "mined_human_holdout.jsonl", outcome.holdout_records)

    # 对全部入库可训练人类错题 + 人类创新盲区，使用全新环境池从 Turn 0 逐局独立重放验真！
    verify_targets = list(outcome.curriculum.trainable_records)
    innov_records = [r for r in outcome.records if r.is_human_innovation]
    verify_checked = 0
    verify_passed = 0
    if cfg.verify_replay and (verify_targets or innov_records):
        v_pool = ext.Feat4EnvPool(
            str(cfg.pack_path),
            str(cfg.decks_dir),
            cfg.max_slots_per_game,
            known_to_viewer=True,
            enable_privileged=True,
            enable_transition=False,
            allow_banned=True,
            **rules.pool_kwargs(),
        )
        for rec in verify_targets + innov_records:
            r_path = str(rec.extra.get("arenabar_replay_path") or "")
            dec_idx = rec.extra.get("decision_idx")
            if not r_path or dec_idx is None:
                continue
            verify_checked += 1
            v_rows = v_pool.load_human_replay_game(r_path, seed=int(rec.seed), max_slots=cfg.max_slots_per_game)
            hit = next((vr for vr in v_rows if int(vr["decision_idx"]) == int(dec_idx)), None)
            if hit is None:
                continue
            vm = v_pool.endgame_metrics_for_slots(
                [int(hit["slot_id"])], compute_fingerprints=True, compute_legal_count=False
            )[0]
            if (
                str(vm["public_board_fingerprint"]) == rec.public_board_fingerprint
                and int(vm["turn"]) == rec.turn
                and int(vm["actor"]) == rec.actor
            ):
                verify_passed += 1

    total_sec = time.perf_counter() - t0
    blunder_examples = [
        {
            "game_id": r.game_id,
            "series_id": r.series_id,
            "turn": r.turn,
            "phase_tag": r.phase_tag,
            "category": r.mistake_category,
            "severity": r.severity,
            "difficulty": r.difficulty_bucket,
            "wp_human": round(r.wp_played, 4),
            "wp_ai": round(r.wp_best, 4),
            "wp_gap": round(r.wp_gap, 4),
            "ci95": [round(r.ci95_low, 4), round(r.ci95_high, 4)],
            "v_pub": r.v_pub,
            "human_prior": r.extra.get("human_prior_prob"),
            "human_action": r.played_action_desc,
            "ai_action": r.extra.get("ai_rejected_action_desc") or r.best_action_desc,
        }
        for r in outcome.curriculum.trainable_records[:12]
    ]
    innovation_examples = [
        {
            "game_id": r.game_id,
            "series_id": r.series_id,
            "turn": r.turn,
            "phase_tag": r.phase_tag,
            "wp_human": round(r.wp_best, 4),
            "wp_ai": round(r.wp_played, 4),
            "human_gain": round(r.wp_gap, 4),
            "ci95": [round(r.ci95_low, 4), round(r.ci95_high, 4)],
            "v_pub": r.v_pub,
            "ai_prior_for_human": r.extra.get("human_prior_prob"),
            "pool_weight": r.pool_weight,
            "human_action": r.played_action_desc,
            "ai_action": r.extra.get("ai_rejected_action_desc") or r.best_action_desc,
        }
        for r in innov_records[:8]
    ]

    report = {
        "mode": "live_arenabar_human_mining",
        "config": {
            "games_dir": str(cfg.games_dir),
            "pack_path": str(cfg.pack_path),
            "primary_weights": cfg.primary_weights.name,
            "secondary_weights": cfg.secondary_weights.name if cfg.secondary_weights else None,
            "num_games_requested": cfg.num_games,
            "w_fast": cfg.w_fast,
            "w_cert": cfg.w_cert,
            "secondary_worlds": cfg.secondary_worlds,
            "only_standard_legal": cfg.only_standard_legal,
            "seed": cfg.seed,
        },
        "compat_load": {
            "primary": primary_compat,
            "secondary": secondary_compat,
        },
        "parsing_and_screening": {
            "corpus_files_scanned": corpus_scanned,
            "corpus_banlist_waived_skipped": corpus_banlist_waived,
            "corpus_non_terminal_skipped": corpus_non_terminal,
            "games_attempted": games_attempted,
            "games_loaded_ok": games_loaded_ok,
            "games_load_errors": games_load_errors,
            "parse_success_rate": round(games_loaded_ok / max(1, games_attempted), 4),
            "total_human_slots_loaded": total_human_slots_loaded,
            "non_forced_human_slots": non_forced_human_slots,
            "tension_retained_slots": tension_retained_slots,
            "tension_retention_rate": round(tension_retained_slots / max(1, non_forced_human_slots), 4),
            "disagreement_slots": disagreement_slots,
            "unmatched_human_wire_skipped": unmatched_human_wire,
            "candidates_sent_to_certifier": len(kept_tasks),
            "worldplan_errors": backend.worldplan_errors,
            "worldplan_unchanged": backend.worldplan_unchanged,
            "duplicate_world_runs": duplicate_world_runs,
        },
        "timing_seconds": {
            "stage0_parse_and_screen": round(screen_sec, 2),
            "stage1_2_two_stage_certifier": round(cert_sec, 2),
            "total": round(total_sec, 2),
        },
        "two_stage_budget": outcome.budget.to_dict(),
        "bank_summary": outcome.curriculum.summary(),
        "replay_verification": {
            "checked": verify_checked,
            "passed": verify_passed,
            "pass_rate": round(verify_passed / verify_checked, 4) if verify_checked else 1.0,
        },
        "blunder_examples": blunder_examples,
        "human_innovation_examples": innovation_examples,
        "outputs": {
            "all_evaluated_jsonl": str(all_jsonl),
            "blunders_jsonl": str(blunders_jsonl),
            "train_jsonl": str(train_jsonl),
            "holdout_jsonl": str(holdout_jsonl),
        },
    }
    (out_dir / "human_mining_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


# ============================================================================
# 四、纯 CPU 离线 `--smoke` 演练（定量验证两阶段算力节省与确权召回守恒）
# ============================================================================


class _TableRolloutBackend:
    """基于预生成配对世界结果表的确定性纯 CPU 续演后端（供 `--smoke` 与单测）"""

    def __init__(
        self,
        primary_table: Mapping[str, tuple[list[float], list[float], float, float]],
        secondary_table: Mapping[str, tuple[list[float], list[float]]] | None = None,
    ) -> None:
        self._primary = primary_table
        self._secondary = secondary_table or {}
        self.call_log: list[tuple[str, tuple[int, ...], bool]] = []

    def run_worlds(
        self,
        task: CandidateEvalTask,
        world_indices: Sequence[int],
        *,
        secondary: bool = False,
    ) -> WorldRolloutSlice | None:
        fp = task.snapshot.public_board_fingerprint
        idx_tuple = tuple(int(i) for i in world_indices)
        self.call_log.append((fp, idx_tuple, secondary))
        if secondary:
            if fp not in self._secondary:
                return None
            sec_p, sec_a = self._secondary[fp]
            return WorldRolloutSlice(
                q_played=tuple(sec_p[i] for i in idx_tuple),
                q_alt=tuple(sec_a[i] for i in idx_tuple),
            )
        p_all, a_all, win2t, opp1t = self._primary[fp]
        return WorldRolloutSlice(
            q_played=tuple(p_all[i] for i in idx_tuple),
            q_alt=tuple(a_all[i] for i in idx_tuple),
            alt_win_within_2_turns_prob=win2t,
            opp_win_within_1_turn_after_played_prob=opp1t,
        )


def _build_smoke_fixtures(
    *,
    w_cert: int = 24,
    seed: int = 20261225,
) -> tuple[list[CandidateEvalTask], _TableRolloutBackend, SourceAdaptationStats]:
    """构造贴近实局分布的多源合成演练数据（覆盖 8 大错题、58% 等价招、暗手反转与双检查点冲突）"""
    rng = np.random.default_rng(seed)
    adapter = HumanAndNoisySourceAdapter(
        default_pack_sha256="8f59d925655fdef79ba48efbac7a568d3abad360273e3655dff6ab53fd2636d3"
    )
    stats = SourceAdaptationStats()

    # 8 类真实战略错题模板（含 2 条同类别重复分布与 1 条绝境垃圾时间验证过滤）。
    blunder_specs: list[dict[str, Any]] = [
        # ①a 直接斩杀
        dict(
            tag="lethal_dir",
            turn=7,
            phase_tag="main",
            ptw_actor=1,
            ptw_opp=3,
            played_verb=VERB_PLAY,
            best_verb=VERB_ATTACK,
            all_pass_own_lethal=True,
            win2t=0.98,
            opp1t=0.10,
            p_base=0.45,
            a_base=0.95,
        ),
        # ①b 组合斩杀
        dict(
            tag="lethal_cmb",
            turn=8,
            phase_tag="main",
            ptw_actor=2,
            ptw_opp=2,
            played_verb=VERB_PLAY,
            best_verb=VERB_MOVE,
            win2t=0.95,
            opp1t=0.15,
            p_base=0.42,
            a_base=0.88,
        ),
        # ② 未防对手斩杀
        dict(
            tag="undefended",
            turn=8,
            phase_tag="main",
            ptw_actor=4,
            ptw_opp=1,
            played_verb=VERB_PASS,
            best_verb=VERB_PLAY,
            all_pass_opp_lethal=True,
            win2t=0.15,
            opp1t=0.92,
            p_base=0.18,
            a_base=0.62,
        ),
        # ③ 战场过度投入
        dict(
            tag="overcommit",
            turn=5,
            phase_tag="main",
            ptw_actor=5,
            ptw_opp=5,
            played_verb=VERB_ATTACK,
            best_verb=VERB_PASS,
            played_commits=2,
            best_commits=0,
            win2t=0.05,
            opp1t=0.05,
            p_base=0.35,
            a_base=0.68,
        ),
        # ④ 错误撤退放弃占场
        dict(
            tag="bad_retreat",
            turn=6,
            phase_tag="main",
            ptw_actor=3,
            ptw_opp=4,
            occupied_bf=2,
            contested_bf=1,
            played_verb=VERB_PASS,
            best_verb=VERB_MOVE,
            win2t=0.10,
            opp1t=0.10,
            p_base=0.38,
            a_base=0.70,
        ),
        # ⑤ 留费与反制失误
        dict(
            tag="counter_misplay",
            turn=6,
            phase_tag="chain",
            ptw_actor=4,
            ptw_opp=3,
            played_verb=VERB_PASS,
            best_verb=VERB_PLAY,
            win2t=0.12,
            opp1t=0.18,
            p_base=0.34,
            a_base=0.76,
        ),
        # ⑥ 组合技顺序错误
        dict(
            tag="combo_order",
            turn=7,
            phase_tag="choice",
            ptw_actor=3,
            ptw_opp=4,
            played_verb=VERB_SELECT_TARGET,
            best_verb=VERB_SELECT_TARGET,
            win2t=0.20,
            opp1t=0.08,
            p_base=0.40,
            a_base=0.72,
        ),
        # ⑦ 起手调度错误
        dict(
            tag="mulligan",
            turn=0,
            phase_tag="mulligan",
            ptw_actor=8,
            ptw_opp=8,
            played_verb=VERB_MULLIGAN_SWAP,
            best_verb=VERB_MULLIGAN_SWAP,
            win2t=0.0,
            opp1t=0.0,
            p_base=0.42,
            a_base=0.64,
        ),
        # ⑧ 跨回合资源规划错误
        dict(
            tag="cross_turn_res",
            turn=4,
            phase_tag="main",
            ptw_actor=6,
            ptw_opp=6,
            played_verb=VERB_PLAY,
            best_verb=VERB_RESOURCE_RECYCLE,
            uses_ramp=True,
            win2t=0.0,
            opp1t=0.0,
            p_base=0.40,
            a_base=0.66,
        ),
    ]

    primary_table: dict[str, tuple[list[float], list[float], float, float]] = {}
    secondary_table: dict[str, tuple[list[float], list[float]]] = {}
    all_tasks: list[CandidateEvalTask] = []

    # 生成 18 道真实错题（9 类 × 2，横跨 3 类母源 + 不同 series_id）。
    for rep_idx in range(2):
        for s_idx, spec in enumerate(blunder_specs):
            idx_global = rep_idx * len(blunder_specs) + s_idx
            series_id = f"smoke_ser_{idx_global:03d}"
            game_id = f"{series_id}_g0"
            fp = f"fp_blunder_{idx_global:03d}"
            base_w = np.clip(rng.normal(spec["p_base"], 0.08, size=w_cert), 0.0, 1.0)
            lift = np.clip(rng.normal(spec["a_base"] - spec["p_base"], 0.05, size=w_cert), 0.12, 0.70)
            q_p = [round(float(x), 4) for x in base_w]
            q_a = [round(float(min(1.0, p + d)), 4) for p, d in zip(base_w, lift, strict=True)]
            primary_table[fp] = (q_p, q_a, spec["win2t"], spec["opp1t"])
            # 次级检查点方向一致（允许小幅数值差异）。
            secondary_table[fp] = (
                q_p,
                [round(float(min(1.0, p + d * 0.85)), 4) for p, d in zip(base_w, lift, strict=True)],
            )

            frame_dict: dict[str, Any] = {
                "turn": spec["turn"],
                "step": 10 + idx_global,
                "seat": 0,
                "actor": 0,
                "phase_tag": spec["phase_tag"],
                "public_board_fingerprint": fp,
                "v_pub": 0.48 if spec["turn"] > 0 else 0.50,
                "points_to_win_actor": spec["ptw_actor"],
                "points_to_win_opp": spec["ptw_opp"],
                "occupied_battlefields": spec.get("occupied_bf", 1),
                "contested_battlefields": spec.get("contested_bf", 0),
                "played_verb": spec["played_verb"],
                "best_verb": spec["best_verb"],
                "all_pass_own_lethal": spec.get("all_pass_own_lethal", False),
                "all_pass_opp_lethal": spec.get("all_pass_opp_lethal", False),
                "played_commits_to_battlefield": spec.get("played_commits", 0),
                "best_commits_to_battlefield": spec.get("best_commits", 0),
                "uses_rune_recycle_or_ramp": spec.get("uses_ramp", False),
                "played_action_path": [[0, spec["played_verb"], 0, 0], [0, 0, 0, 0]],
                "best_action_path": [[0, spec["best_verb"], 0, 0], [0, 0, 0, 0]],
                "played_action_desc": f"played_{spec['tag']}",
                "best_action_desc": f"best_{spec['tag']}",
            }
            src_kind = idx_global % 3
            if src_kind == 0:
                payload = {
                    "game_id": game_id,
                    "series_id": series_id,
                    "winner_seat": 1,
                    "verification": {"reached_terminal": True},
                    "opening": {
                        "first": 0,
                        "seats": [
                            {"legend": "riftbound:kennen", "main": ["c1", "c2"]},
                            {"legend": "riftbound:riven", "main": ["c3", "c4"]},
                        ],
                    },
                    "decisions": [frame_dict],
                }
            elif src_kind == 1:
                payload = {
                    "scope": "full_replay",
                    "match_id": game_id,
                    "series_id": series_id,
                    "decks": ["budapest-12", "manila-riven"],
                    "seed": 1000 + idx_global,
                    "first_seat": 0,
                    "frames": [frame_dict],
                }
            else:
                payload = {
                    "game_id": game_id,
                    "series_id": series_id,
                    "deck0": "budapest-12",
                    "deck1": "manila-riven",
                    "seed": 2000 + idx_global,
                    "temperature": 1.25,
                    "frames": [frame_dict],
                }
            all_tasks.extend(adapter.adapt_source(payload, stats=stats))

    # 生成 58 道等价/微差招（贴近实局高比例无损分歧分布）+ 4 道垃圾时间帧（应被母源适配器提前过滤）。
    noisy_frames: list[dict[str, Any]] = []
    for j in range(58):
        fp = f"fp_tie_{j:03d}"
        base_w = np.clip(rng.normal(0.52, 0.15, size=w_cert), 0.0, 1.0)
        tiny_noise = rng.normal(0.0, 0.03, size=w_cert)
        q_p = [round(float(x), 4) for x in base_w]
        q_a = [round(float(np.clip(p + n, 0.0, 1.0)), 4) for p, n in zip(base_w, tiny_noise, strict=True)]
        primary_table[fp] = (q_p, q_a, 0.0, 0.0)
        secondary_table[fp] = (q_p, q_a)
        noisy_frames.append(
            {
                "turn": 5 + (j % 6),
                "step": 20 + j,
                "actor": 0,
                "phase_tag": "main",
                "public_board_fingerprint": fp,
                "v_pub": 0.50,
                "played_verb": VERB_PLAY,
                "best_verb": VERB_PASS,
                "played_action_path": [[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
                "best_action_path": [[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
            }
        )
    # 注入 4 道垃圾时间帧（v_pub=0.04 / 0.96）与 2 道低温帧（T=0.2）核验过滤。
    for g_i in range(4):
        noisy_frames.append(
            {
                "turn": 11,
                "step": 90 + g_i,
                "actor": 0,
                "phase_tag": "main",
                "public_board_fingerprint": f"fp_garbage_{g_i}",
                "v_pub": 0.04 if g_i % 2 == 0 else 0.96,
                "played_verb": VERB_PLAY,
                "best_verb": VERB_PASS,
                "played_action_path": [[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
                "best_action_path": [[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
            }
        )
    for l_i in range(2):
        noisy_frames.append(
            {
                "turn": 5,
                "step": 96 + l_i,
                "actor": 0,
                "phase_tag": "main",
                "temperature": 0.2,
                "public_board_fingerprint": f"fp_lowtemp_{l_i}",
                "v_pub": 0.50,
                "played_verb": VERB_PLAY,
                "best_verb": VERB_PASS,
                "played_action_path": [[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
                "best_action_path": [[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
            }
        )
    all_tasks.extend(
        adapter.adapt_source(
            {
                "game_id": "smoke_ties_g0",
                "series_id": "smoke_ties_ser",
                "deck0": "budapest-12",
                "deck1": "manila-riven",
                "seed": 7777,
                "temperature": 1.1,
                "frames": noisy_frames,
            },
            stats=stats,
        )
    )

    # 额外加入 4 道暗手高反转帧 + 2 道双检查点冲突帧 + 2 道人类创新盲区好棋（ai_prob=0.03）。
    special_frames: list[dict[str, Any]] = []
    for k in range(4):
        fp = f"fp_hidden_flip_{k}"
        # 偶世界 +0.55，奇世界 -0.20 → 跨世界反转率 50% 且 IQR 高。
        q_p = [0.35 if w % 2 == 0 else 0.70 for w in range(w_cert)]
        q_a = [0.90 if w % 2 == 0 else 0.50 for w in range(w_cert)]
        primary_table[fp] = (q_p, q_a, 0.0, 0.0)
        secondary_table[fp] = (q_p, q_a)
        special_frames.append(
            {
                "turn": 6,
                "step": 30 + k,
                "seat": 0,
                "phase_tag": "main",
                "public_board_fingerprint": fp,
                "v_pub": 0.52,
                "played_verb": VERB_PLAY,
                "best_verb": VERB_PASS,
                "played_action_path": [[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
                "best_action_path": [[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
            }
        )
    for k in range(2):
        fp = f"fp_sec_conflict_{k}"
        q_p = [0.30] * w_cert
        q_a = [0.72] * w_cert
        primary_table[fp] = (q_p, q_a, 0.0, 0.0)
        # 第二检查点给出相反且显著结论 → Gate 3 ABSTAIN_POLICY_DEPENDENT！
        secondary_table[fp] = ([0.72] * w_cert, [0.30] * w_cert)
        special_frames.append(
            {
                "turn": 7,
                "step": 40 + k,
                "seat": 0,
                "phase_tag": "main",
                "public_board_fingerprint": fp,
                "v_pub": 0.50,
                "played_verb": VERB_PLAY,
                "best_verb": VERB_PASS,
                "played_action_path": [[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
                "best_action_path": [[0, VERB_PASS, 0, 0], [0, 0, 0, 0]],
            }
        )
    for k in range(2):
        fp = f"fp_human_innov_{k}"
        # 人类实战 played (0.78) 远胜 AI 推荐 alt (0.45)，且 AI 对人类招先验仅 0.03！
        q_p = [0.78] * w_cert
        q_a = [0.45] * w_cert
        primary_table[fp] = (q_p, q_a, 0.0, 0.0)
        secondary_table[fp] = (q_p, q_a)
        special_frames.append(
            {
                "turn": 6,
                "step": 50 + k,
                "seat": 0,
                "phase_tag": "main",
                "public_board_fingerprint": fp,
                "v_pub": 0.44,
                "ai_prob_for_human_action": 0.03,
                "played_verb": VERB_MOVE,
                "best_verb": VERB_PLAY,
                "played_action_path": [[0, VERB_MOVE, 0, 0], [0, 0, 0, 0]],
                "best_action_path": [[0, VERB_PLAY, 0, 0], [0, 0, 0, 0]],
            }
        )
    all_tasks.extend(
        adapter.adapt_source(
            {
                "game_id": "smoke_special_ab_g0",
                "series_id": "smoke_special_ab_ser",
                "winner_seat": 0,
                "verification": {"reached_terminal": True},
                "opening": {
                    "first": 0,
                    "seats": [
                        {"legend": "riftbound:ahri", "main": ["m1", "m2"]},
                        {"legend": "riftbound:yasuo", "main": ["m3", "m4"]},
                    ],
                },
                "decisions": special_frames,
            },
            stats=stats,
        )
    )
    return all_tasks, _TableRolloutBackend(primary_table, secondary_table), stats


def run_smoke_benchmark(
    *,
    w_fast: int = 6,
    w_cert: int = 24,
    out_dir: Path | None = None,
    seed: int = 20261225,
) -> dict[str, Any]:
    """运行纯 CPU 离线演练，定量对比两阶段自适应（`W=6 -> 24`）与单阶段固定 `W=24` 的算力节省与召回守恒

    Args:
        w_fast: Stage 1 快筛世界数。
        w_cert: Stage 2 确权总世界数。
        out_dir: 可选导出目录（写入 train/holdout JSONL 与汇总）。
        seed: 确定性随机种子。

    Returns:
        包含算力节省、确权召回率、8 类错题分布与零泄漏验证结果的汇总字典。
    """
    tasks, backend_two_stage, src_stats = _build_smoke_fixtures(w_cert=w_cert, seed=seed)
    two_stage_cfg = AdaptiveCertifierConfig(
        w_fast=w_fast,
        w_cert=w_cert,
        abstention_cfg=AbstentionConfig(bootstrap_samples=1000, seed=seed),
    )
    two_stage_cert = TwoStageAdaptiveCertifier(
        two_stage_cfg,
        curriculum_cfg=CurriculumConfig(max_bucket_share=1.0),
    )
    res_two = two_stage_cert.certify_batch(tasks, backend_two_stage)

    # 对照组：单阶段固定对所有候选跑满 W=24（fast_screen_min_gap=0.0, fast_screen_max_flip_rate=1.0）。
    backend_fixed = _TableRolloutBackend(backend_two_stage._primary, backend_two_stage._secondary)
    fixed_cfg = AdaptiveCertifierConfig(
        w_fast=w_fast,
        w_cert=w_cert,
        fast_screen_min_gap=0.0,
        fast_screen_max_flip_rate=1.0,
        abstention_cfg=AbstentionConfig(bootstrap_samples=1000, seed=seed),
    )
    fixed_cert = TwoStageAdaptiveCertifier(
        fixed_cfg,
        curriculum_cfg=CurriculumConfig(max_bucket_share=1.0),
    )
    res_fixed = fixed_cert.certify_batch(tasks, backend_fixed)

    two_blunder_fps = {r.public_board_fingerprint for r in res_two.records if r.is_trainable_blunder}
    fixed_blunder_fps = {r.public_board_fingerprint for r in res_fixed.records if r.is_trainable_blunder}
    recall = len(two_blunder_fps & fixed_blunder_fps) / float(len(fixed_blunder_fps)) if fixed_blunder_fps else 1.0
    precision = len(two_blunder_fps & fixed_blunder_fps) / float(len(two_blunder_fps)) if two_blunder_fps else 1.0

    # 校验零重复计算：同一候选在同一 (fp, secondary=False) 下绝不重复运行相同 world_idx。
    seen_world_calls: Counter[tuple[str, int, bool]] = Counter()
    for fp, idxs, is_sec in backend_two_stage.call_log:
        for w_idx in idxs:
            seen_world_calls[(fp, w_idx, is_sec)] += 1
    duplicate_world_runs = sum(1 for c in seen_world_calls.values() if c > 1)

    outputs: dict[str, str] = {}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        outputs["train_jsonl"] = str(export_jsonl(out_dir / "smoke_train.jsonl", res_two.train_records))
        outputs["holdout_jsonl"] = str(export_jsonl(out_dir / "smoke_holdout.jsonl", res_two.holdout_records))

    yield_speedup = (
        res_two.budget.yield_per_1k_rollouts / res_fixed.budget.yield_per_1k_rollouts
        if res_fixed.budget.yield_per_1k_rollouts > 0.0
        else 1.0
    )

    total_branch_saved_pct = (
        100.0
        * max(0.0, float(res_fixed.budget.total_branch_rollouts - res_two.budget.total_branch_rollouts))
        / float(res_fixed.budget.total_branch_rollouts)
        if res_fixed.budget.total_branch_rollouts > 0
        else 0.0
    )

    return {
        "mode": "cpu_smoke",
        "source_filtering": {
            "raw_frames_seen": src_stats.raw_frames_seen,
            "filtered_garbage_time": src_stats.filtered_garbage_time,
            "filtered_low_temperature": src_stats.filtered_low_temperature,
            "tasks_emitted": src_stats.tasks_emitted,
        },
        "two_stage_budget": res_two.budget.to_dict(),
        "fixed_w24_budget": res_fixed.budget.to_dict(),
        "comparison": {
            "primary_worlds_saved_pct": round(res_two.budget.saved_rollout_pct, 2),
            "total_branch_rollouts_saved_pct": round(total_branch_saved_pct, 2),
            "yield_per_1k_speedup": round(yield_speedup, 3),
            "certification_recall_vs_fixed_w24": round(recall, 4),
            "certification_precision_vs_fixed_w24": round(precision, 4),
            "duplicate_world_runs": duplicate_world_runs,
        },
        "bank_summary": res_two.curriculum.summary(),
        "outputs": outputs,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="两阶段自适应世界配额与多源错题挖掘管线")
    parser.add_argument("--smoke", action="store_true", help="运行纯 CPU 离线两阶段算力与召回基准演练")
    parser.add_argument(
        "--mine-arenabar", action="store_true", help="对真实 ArenaBar .kernel_replay.json 运行实战错题挖掘"
    )
    parser.add_argument("--games-dir", type=Path, default=None, help="ArenaBar games/ 目录")
    parser.add_argument("--pack-path", type=Path, default=None, help="对应规则包 .tcgpak 路径")
    parser.add_argument("--decks-dir", type=Path, default=None, help="参考构筑目录")
    parser.add_argument("--embeddings-path", type=Path, default=None, help="BGE-M3 嵌入 .safetensors 路径")
    parser.add_argument("--embeddings-meta-path", type=Path, default=None, help="BGE-M3 清单 .json 路径")
    parser.add_argument("--primary-weights", type=Path, default=None, help="主评估模型路径（如 u13723）")
    parser.add_argument("--secondary-weights", type=Path, default=None, help="次级检查点模型路径（如 M1*）")
    parser.add_argument("--num-games", type=int, default=24, help="抽样真实人类对局数")
    parser.add_argument("--max-slots-per-game", type=int, default=44, help="每局最大载入决策槽数")
    parser.add_argument("--max-candidates-per-game", type=int, default=3, help="每局最多送检候选数")
    parser.add_argument("--max-total-candidates", type=int, default=60, help="整轮最多送检候选总数")
    parser.add_argument("--w-fast", type=int, default=6, help="Stage 1 快筛世界数")
    parser.add_argument("--w-cert", type=int, default=24, help="Stage 2 确权总世界数")
    parser.add_argument("--secondary-worlds", type=int, default=12, help="Stage 2 双检查点复核世界数")
    parser.add_argument("--out-dir", type=Path, default=None, help="导出目录（建议放入 scratch）")
    parser.add_argument("--seed", type=int, default=20261225, help="确定性随机种子")
    parser.add_argument("--device", type=str, default="auto", help="推理设备 auto/cuda/cpu")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：支持 `--smoke` 离线演练与 `--mine-arenabar` 真实人类回放挖掘"""
    args = _build_arg_parser().parse_args(argv)
    if args.smoke:
        report = run_smoke_benchmark(
            w_fast=args.w_fast,
            w_cert=args.w_cert,
            out_dir=args.out_dir,
            seed=args.seed,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if args.mine_arenabar:
        required = (
            args.games_dir,
            args.pack_path,
            args.decks_dir,
            args.embeddings_path,
            args.embeddings_meta_path,
            args.primary_weights,
            args.out_dir,
        )
        if any(x is None for x in required):
            raise SystemExit(
                "--mine-arenabar 需要提供 --games-dir/--pack-path/--decks-dir/"
                "--embeddings-path/--embeddings-meta-path/--primary-weights/--out-dir"
            )
        report = mine_arenabar_human_replays(
            ArenaBarLiveMiningConfig(
                games_dir=args.games_dir,
                pack_path=args.pack_path,
                decks_dir=args.decks_dir,
                embeddings_path=args.embeddings_path,
                embeddings_meta_path=args.embeddings_meta_path,
                primary_weights=args.primary_weights,
                secondary_weights=args.secondary_weights,
                out_dir=args.out_dir,
                num_games=args.num_games,
                max_slots_per_game=args.max_slots_per_game,
                max_candidates_per_game=args.max_candidates_per_game,
                max_total_candidates=args.max_total_candidates,
                w_fast=args.w_fast,
                w_cert=args.w_cert,
                secondary_worlds=args.secondary_worlds,
                seed=args.seed,
                device=args.device,
            )
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    print("请传入 --smoke 执行离线演练，或 --mine-arenabar 执行真实 ArenaBar 人类回放挖掘。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
