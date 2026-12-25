"""错题残局库到在线 RL 自博弈重置循环的通用动态课表桥接器

本模块位于 `tcg_ai.common.training` 通用层（零游戏层导入），承接错题挖掘管线或
AI Coach 导出的标准化错题残局 JSONL，提供面向 Stage 2 在线 RL 残局重置循环的：
1. 严格的留出集零泄漏隔离门禁（`assert_zero_holdout_leakage`，按 `split`、`series_id`
   与公开盘面指纹三重拒收任何 `holdout` 样本）；
2. 自动过滤 `abstained == True` 不确定样本与不适合中残局重置的样本；
3. 随训练步数平滑爬坡的残局混合重置比例退火（线性 / 余弦，如 `0.0 -> 0.15`）；
4. 8 类战略错题逆频均衡 + 每道残局在线 EMA 通过率自适应优先采样（Prioritized Endgame
   Replay，高频出错残局高权，已掌握 `>= 90%` 残局自动降权并保留防遗忘保底）；
5. 干净的逐槽重置计划 `SlotResetPlan`、可写入 `summary.json` 的 8 类掌握曲线指标字典，
   以及供断点续训的 `state_dict` / `load_state_dict` 持久化接口。
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

#: 8 大战略错题标准宏观桶（与错题残局库协议对齐，同时允许外部自定义扩展类别）。
DEFAULT_TACTICAL_CATEGORIES: tuple[str, ...] = (
    "MISSED_LETHAL",
    "UNDEFENDED_OPP_LETHAL",
    "BATTLEFIELD_OVERCOMMIT",
    "BAD_RETREAT_OR_CONCEDE",
    "MANA_OR_COUNTER_MISPLAY",
    "COMBO_ORDER_ERROR",
    "MULLIGAN_ERROR",
    "CROSS_TURN_RESOURCE_ERROR",
)

_CATEGORY_TO_MACRO: dict[str, str] = {
    "MISSED_LETHAL": "MISSED_LETHAL",
    "MISSED_LETHAL_DIRECT": "MISSED_LETHAL",
    "MISSED_LETHAL_COMBO": "MISSED_LETHAL",
    "UNDEFENDED_OPP_LETHAL": "UNDEFENDED_OPP_LETHAL",
    "MISSED_DEFENSE": "UNDEFENDED_OPP_LETHAL",
    "BATTLEFIELD_OVERCOMMIT": "BATTLEFIELD_OVERCOMMIT",
    "OVERCOMMIT": "BATTLEFIELD_OVERCOMMIT",
    "BAD_RETREAT_OR_CONCEDE": "BAD_RETREAT_OR_CONCEDE",
    "BAD_RETREAT": "BAD_RETREAT_OR_CONCEDE",
    "MANA_OR_COUNTER_MISPLAY": "MANA_OR_COUNTER_MISPLAY",
    "MANA_MISPLAY": "MANA_OR_COUNTER_MISPLAY",
    "COUNTER_MISPLAY": "MANA_OR_COUNTER_MISPLAY",
    "COMBO_ORDER_ERROR": "COMBO_ORDER_ERROR",
    "SEQUENCING_ERROR": "COMBO_ORDER_ERROR",
    "MULLIGAN_ERROR": "MULLIGAN_ERROR",
    "CROSS_TURN_RESOURCE_ERROR": "CROSS_TURN_RESOURCE_ERROR",
    "RESOURCE_PLANNING_ERROR": "CROSS_TURN_RESOURCE_ERROR",
}

_ABSTAIN_VERDICTS: frozenset[str] = frozenset(
    {
        "uncertain_abstain",
        "abstain_close_margin",
        "abstain_hidden_sensitive",
        "abstain_policy_dependent",
        "abstain_ood_deck",
    }
)


class HoldoutLeakageError(ValueError):
    """训练残局重置池检出 `holdout` 标签、留出 `series_id` 或留出盘面指纹泄漏时抛出的异常"""


def normalize_macro_category(raw_category: str | None) -> str:
    """将细粒度错题类别或常见别名规范化为 8 大宏观类别桶名

    Args:
        raw_category: 原始错题类别字符串（可为空）。

    Returns:
        归并后的宏观类别名；未知非空类别按大写保留，空值归为 `"UNCATEGORIZED"`。
    """
    if raw_category is None:
        return "UNCATEGORIZED"
    token = str(raw_category).strip()
    if not token or token.lower() in ("none", "null"):
        return "UNCATEGORIZED"
    upper = token.upper()
    return _CATEGORY_TO_MACRO.get(upper, upper)


def _coerce_seed(raw_seed: Any) -> int:
    if isinstance(raw_seed, bool):
        raise ValueError("seed cannot be a boolean")
    if isinstance(raw_seed, int):
        return raw_seed
    if isinstance(raw_seed, str) and raw_seed.strip():
        return int(raw_seed.strip())
    return 0


def _coerce_action_prefix(raw_prefix: Any) -> list[list[list[int]]]:
    if not raw_prefix or not isinstance(raw_prefix, list):
        return []
    # 兼容 UI JSON 动作字典列表（非 feat4 线协议四元组列表时返回空前缀，由上层按 snapshot_b64 或重放适配器处理）。
    if isinstance(raw_prefix[0], Mapping):
        return []
    out: list[list[list[int]]] = []
    for step_path in raw_prefix:
        if not isinstance(step_path, (list, tuple)):
            continue
        rows: list[list[int]] = []
        for row in step_path:
            if isinstance(row, (list, tuple)) and len(row) == 4:
                rows.append([int(row[0]), int(row[1]), int(row[2]), int(row[3])])
        out.append(rows)
    return out


@dataclass(frozen=True)
class EndgameSample:
    """标准化错题残局记录的通用层只读视图，兼容 `EndgameBankRecord` 与 AI Coach JSONL 导出

    Attributes:
        record_id: 残局记录全局唯一编号。
        category: 归并后的 8 大战略错题宏观桶名。
        fine_category: 原始细粒度错题类别名。
        series_id: 系列赛隔离标识（用于按 `series_id` 严防留出集泄漏）。
        game_id: 单局标识。
        split: 数据集切分标记（`"train"` 或 `"holdout"`）。
        abstained: 是否触发统计弃权或不确定度弃权。
        eligible_for_rl_reset: 是否允许进入在线 RL 残局重置槽（如起手调度为 `False`）。
        pack_sha256: 对应卡包指纹。
        deck0: 0 号席构筑标识。
        deck1: 1 号席构筑标识。
        seed: 对局确定性随机种子。
        first_seat: 可选固定先手席位（`0` / `1` / `None`）。
        turn: 残局所处回合数。
        step: 残局所处决策步序号。
        actor: 当前行动席位（`0` 或 `1`）。
        phase_tag: 决策窗口标签。
        action_prefix: 从 Turn 0 起到达残局决策点的规范动作线协议前缀。
        snapshot_b64: 可选二进制快照 Base64 编码，用于 O(1) 精确加载。
        wp_gap: 配对胜率损失差值。
        difficulty_bucket: 难度桶标签（`easy` / `medium` / `hard`）。
        pool_weight: 先验采样权重（如人类创新切片可为 `3.0`）。
        public_board_fingerprint: 公开盘面规范指纹（用于跨集零泄漏校验）。
        source: 样本来源（`selfplay` / `human` / `ai_coach` 等）。
    """

    record_id: str
    category: str
    fine_category: str
    series_id: str
    game_id: str
    split: str
    abstained: bool
    eligible_for_rl_reset: bool
    pack_sha256: str = ""
    deck0: str = ""
    deck1: str = ""
    seed: int = 0
    first_seat: int | None = None
    turn: int = 0
    step: int = 0
    actor: int = 0
    phase_tag: str = "main"
    action_prefix: list[list[list[int]]] = field(default_factory=list)
    snapshot_b64: str | None = None
    wp_gap: float = 0.0
    difficulty_bucket: str = "medium"
    pool_weight: float = 1.0
    public_board_fingerprint: str = ""
    source: str = "selfplay"

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> EndgameSample:
        """从错题残局 JSONL 字典解析 `EndgameSample`

        Args:
            raw: 错题残局单行 JSON 反序列化字典。

        Returns:
            规范化后的 `EndgameSample`。

        Raises:
            ValueError: 缺少必要 `record_id` 或权重/字段非法。
        """
        record_id = str(raw.get("record_id") or "").strip()
        if not record_id:
            raise ValueError("endgame sample missing non-empty record_id")
        raw_cat = raw.get("mistake_category") or raw.get("category")
        raw_macro = raw.get("macro_category") or raw_cat
        category = normalize_macro_category(str(raw_macro) if raw_macro is not None else None)
        fine_category = str(raw_cat).strip() if raw_cat is not None and str(raw_cat).strip() else category

        verdict = str(raw.get("abstention_verdict") or raw.get("verdict") or "").strip().lower()
        abstained = bool(raw.get("abstained", False)) or (verdict in _ABSTAIN_VERDICTS)

        split = str(raw.get("split") or "train").strip().lower()
        if split not in ("train", "holdout"):
            raise ValueError(f"unsupported split {split!r} for record_id={record_id!r}; expected 'train' or 'holdout'")

        game_id = str(raw.get("game_id") or record_id).strip()
        series_id = str(raw.get("series_id") or game_id).strip()

        raw_eligible = raw.get("eligible_for_rl_reset")
        if raw_eligible is None:
            raw_eligible = raw.get("eligible_for_blunder_bank", True)
        eligible = bool(raw_eligible) and (category != "MULLIGAN_ERROR")

        pool_weight = float(raw.get("pool_weight", 1.0))
        if not math.isfinite(pool_weight) or pool_weight < 0.0:
            raise ValueError(f"invalid pool_weight={pool_weight!r} for record_id={record_id!r}")

        wp_gap = float(raw.get("wp_gap", 0.0))
        if not math.isfinite(wp_gap):
            wp_gap = 0.0

        raw_first = raw.get("first_seat")
        first_seat = None if raw_first is None else int(raw_first)
        if first_seat is not None and first_seat not in (0, 1):
            raise ValueError(f"invalid first_seat={first_seat!r} for record_id={record_id!r}")

        snap_raw = raw.get("snapshot_b64")
        snapshot_b64 = str(snap_raw) if isinstance(snap_raw, str) and snap_raw.strip() else None

        return cls(
            record_id=record_id,
            category=category,
            fine_category=fine_category,
            series_id=series_id,
            game_id=game_id,
            split=split,
            abstained=abstained,
            eligible_for_rl_reset=eligible,
            pack_sha256=str(raw.get("pack_sha256") or "").strip(),
            deck0=str(raw.get("deck0") or "").strip(),
            deck1=str(raw.get("deck1") or "").strip(),
            seed=_coerce_seed(raw.get("seed", 0)),
            first_seat=first_seat,
            turn=int(raw.get("turn", 0)),
            step=int(raw.get("step", 0)),
            actor=int(raw.get("actor", 0)),
            phase_tag=str(raw.get("phase_tag") or "main").strip(),
            action_prefix=_coerce_action_prefix(raw.get("action_prefix")),
            snapshot_b64=snapshot_b64,
            wp_gap=wp_gap,
            difficulty_bucket=str(raw.get("difficulty_bucket") or "medium").strip().lower(),
            pool_weight=pool_weight,
            public_board_fingerprint=str(raw.get("public_board_fingerprint") or "").strip(),
            source=str(raw.get("source") or "selfplay").strip(),
        )

    def to_reset_spec(self) -> dict[str, Any]:
        """导出可直接交给环境重置槽执行的轻量重置规格字典"""
        return {
            "record_id": self.record_id,
            "category": self.category,
            "fine_category": self.fine_category,
            "series_id": self.series_id,
            "pack_sha256": self.pack_sha256,
            "deck0": self.deck0,
            "deck1": self.deck1,
            "seed": self.seed,
            "first_seat": self.first_seat,
            "turn": self.turn,
            "step": self.step,
            "actor": self.actor,
            "phase_tag": self.phase_tag,
            "action_prefix": self.action_prefix,
            "snapshot_b64": self.snapshot_b64,
            "difficulty_bucket": self.difficulty_bucket,
        }


@dataclass(frozen=True)
class SlotResetPlan:
    """单个并发环境槽的重置决策计划

    Attributes:
        slot_id: 目标环境槽位编号。
        mode: 重置模式，`"standard"` 为常规开局，`"endgame"` 为错题残局重置。
        sample: 命中残局重置时的 `EndgameSample`；常规开局时为 `None`。
        reset_spec: 供环境槽直接消费的重置规格字典；常规开局时为 `None`。
    """

    slot_id: int
    mode: Literal["standard", "endgame"]
    sample: EndgameSample | None = None
    reset_spec: dict[str, Any] | None = None


@dataclass(frozen=True)
class EndgameCurriculumConfig:
    """残局混合重置与在线自适应优先采样配置

    Attributes:
        mix_prob_start: 爬坡起点的残局重置比例（默认 `0.0`）。
        mix_prob_end: 爬坡终点的目标残局重置比例（默认 `0.15`）。
        ramp_start_step: 开始爬坡的训练更新步数（默认 `0`）。
        ramp_steps: 从 `mix_prob_start` 爬坡到 `mix_prob_end` 的总步数（`0` 表示立即取终点值）。
        ramp_schedule: 爬坡退火曲线类型，支持 `"linear"` 与 `"cosine"`。
        category_balance_alpha: 类别逆频均衡指数 `N_c^{-alpha}`；`1.0` 表示激活类别严格等权，
            `0.0` 表示按原始条数抽样。
        ema_decay: 单题在线 EMA 通过率衰减系数 `γ ∈ [0, 1)`（默认 `0.85`）；早期前几次访问采用
            `max(1 - γ, 1 / visits)` 无偏自适应步长消除冷启动偏置。
        initial_pass_rate: 尚未观测过结果的残局初始估计通过率（默认 `0.5`）。
        priority_exponent: 困难度优先级指数 `(1 - pass_rate + priority_eps)^priority_exponent`。
        priority_eps: 困难度优先级正下界偏置，确保任何未掌握残局均有非零概率。
        mastery_threshold: 判定残局已掌握的 EMA 通过率阈值（默认 `0.90`）。
        mastery_min_visits: 触发已掌握降权所需的最低观测次数（默认 `3`，避免单次偶胜误判掌握）。
        mastery_floor_multiplier: 已掌握残局的降权保底倍率（默认 `0.15`，严格大于 `0` 以防遗忘）。
        use_pool_weight: 是否乘以样本先验 `pool_weight`（如人类创新盲区 `3.0`）。
        expected_pack_sha256: 可选卡包 SHA-256 校验，非空时拒绝跨包残局。
        require_eligible_for_rl_reset: 是否自动过滤 `eligible_for_rl_reset == False` 样本（默认 `True`）。
    """

    mix_prob_start: float = 0.0
    mix_prob_end: float = 0.15
    ramp_start_step: int = 0
    ramp_steps: int = 2000
    ramp_schedule: Literal["linear", "cosine"] = "linear"
    category_balance_alpha: float = 1.0
    ema_decay: float = 0.85
    initial_pass_rate: float = 0.50
    priority_exponent: float = 1.0
    priority_eps: float = 0.05
    mastery_threshold: float = 0.90
    mastery_min_visits: int = 3
    mastery_floor_multiplier: float = 0.15
    use_pool_weight: bool = True
    expected_pack_sha256: str | None = None
    require_eligible_for_rl_reset: bool = True

    def __post_init__(self) -> None:
        for name, val in (
            ("mix_prob_start", self.mix_prob_start),
            ("mix_prob_end", self.mix_prob_end),
            ("initial_pass_rate", self.initial_pass_rate),
            ("mastery_threshold", self.mastery_threshold),
        ):
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be finite and in [0, 1], got {val!r}")
        if self.ramp_start_step < 0 or self.ramp_steps < 0:
            raise ValueError("ramp_start_step and ramp_steps must be nonnegative")
        if self.ramp_schedule not in ("linear", "cosine"):
            raise ValueError(f"ramp_schedule must be 'linear' or 'cosine', got {self.ramp_schedule!r}")
        if not math.isfinite(self.category_balance_alpha) or not 0.0 <= self.category_balance_alpha <= 1.0:
            raise ValueError("category_balance_alpha must be finite and in [0, 1]")
        if not math.isfinite(self.ema_decay) or not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be finite and in [0, 1)")
        if not math.isfinite(self.priority_exponent) or self.priority_exponent < 0.0:
            raise ValueError("priority_exponent must be finite and >= 0")
        if not math.isfinite(self.priority_eps) or self.priority_eps <= 0.0:
            raise ValueError("priority_eps must be finite and > 0")
        if self.mastery_min_visits < 1:
            raise ValueError("mastery_min_visits must be >= 1")
        if not math.isfinite(self.mastery_floor_multiplier) or not 0.0 < self.mastery_floor_multiplier <= 1.0:
            raise ValueError("mastery_floor_multiplier must be finite and in (0, 1]")


@dataclass
class _PuzzleStats:
    """单道残局的在线 EMA 通过率与调度统计"""

    ema_pass_rate: float
    visits: int = 0
    total_score: float = 0.0
    scheduled: int = 0


def assert_zero_holdout_leakage(
    samples: Sequence[EndgameSample],
    *,
    holdout_series: AbstractSet[str] = frozenset(),
    holdout_fingerprints: AbstractSet[str] = frozenset(),
) -> None:
    """严格核验训练残局集合不含任何留出集标签、`series_id` 或公开盘面指纹泄漏

    Args:
        samples: 待进入 RL 训练重置池的残局样本序列。
        holdout_series: 留出集系列赛 ID 禁入集合。
        holdout_fingerprints: 留出集公开盘面指纹禁入集合。

    Raises:
        HoldoutLeakageError: 检出任意样本标记为 `split == "holdout"`、命中 `holdout_series`
            或命中 `holdout_fingerprints`。
    """
    bad_split: list[str] = []
    bad_series: list[str] = []
    bad_fp: list[str] = []
    for sample in samples:
        if sample.split == "holdout":
            bad_split.append(sample.record_id)
        if sample.series_id and sample.series_id in holdout_series:
            bad_series.append(f"{sample.record_id}(series={sample.series_id})")
        if sample.public_board_fingerprint and sample.public_board_fingerprint in holdout_fingerprints:
            bad_fp.append(f"{sample.record_id}(fp={sample.public_board_fingerprint[:12]})")
    if bad_split or bad_series or bad_fp:
        parts: list[str] = []
        if bad_split:
            parts.append(f"split=='holdout' ({len(bad_split)}): {bad_split[:5]}")
        if bad_series:
            parts.append(f"holdout_series hit ({len(bad_series)}): {bad_series[:5]}")
        if bad_fp:
            parts.append(f"holdout_fingerprint hit ({len(bad_fp)}): {bad_fp[:5]}")
        raise HoldoutLeakageError("检测到残局训练池留出集泄漏: " + "; ".join(parts))


def load_endgame_samples_jsonl(paths: Path | Sequence[Path]) -> list[EndgameSample]:
    """从单个或多个标准化错题残局 JSONL 文件读取 `EndgameSample` 列表

    Args:
        paths: 单个 JSONL 路径或路径序列。

    Returns:
        按行顺序解析得到的 `EndgameSample` 列表。
    """
    path_list = [paths] if isinstance(paths, (str, Path)) else list(paths)
    loaded: list[EndgameSample] = []
    for raw_path in path_list:
        path = Path(raw_path)
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
                if not isinstance(payload, Mapping):
                    raise ValueError(f"expected JSON object at {path}:{line_no}")
                loaded.append(EndgameSample.from_dict(payload))
    return loaded


class EndgameResetMixScheduler:
    """错题残局库到 Stage 2 RL 重置循环的动态混合与在线优先采样调度器

    在每个环境槽重置时按退火混合比例 `mix_prob(step)` 决定走常规开局或错题残局重置，
    并结合 8 类错题逆频均衡与单题在线 EMA 通过率优先采样，聚焦当前薄弱残局同时防止已掌握
    残局遗忘，严守 `holdout` 零泄漏与 `abstained` 样本零入池。
    """

    def __init__(
        self,
        samples: Sequence[EndgameSample] = (),
        config: EndgameCurriculumConfig | None = None,
        *,
        holdout_series: Iterable[str] = (),
        holdout_fingerprints: Iterable[str] = (),
    ) -> None:
        """初始化残局课表调度器并执行留出集零泄漏校验与弃权样本过滤

        Args:
            samples: 初始训练残局样本序列（绝不可含 `split == "holdout"`）。
            config: 可选课表配置，缺省使用默认 `EndgameCurriculumConfig()`。
            holdout_series: 留出集 `series_id` 黑名单集合。
            holdout_fingerprints: 留出集公开盘面指纹黑名单集合。

        Raises:
            HoldoutLeakageError: 任一样本触发留出集泄漏校验。
            ValueError: 样本 `record_id` 重复或卡包指纹与 `expected_pack_sha256` 冲突。
        """
        self.config = config or EndgameCurriculumConfig()
        self._holdout_series: set[str] = {str(s).strip() for s in holdout_series if str(s).strip()}
        self._holdout_fingerprints: set[str] = {str(fp).strip() for fp in holdout_fingerprints if str(fp).strip()}
        self._samples: list[EndgameSample] = []
        self._by_id: dict[str, EndgameSample] = {}
        self._stats: dict[str, _PuzzleStats] = {}
        self._category_counts: Counter[str] = Counter()
        self.filtered_abstained: int = 0
        self.filtered_ineligible: int = 0
        self.scheduled_standard_resets: int = 0
        self.scheduled_endgame_resets: int = 0
        if samples:
            self.register_samples(samples)

    @classmethod
    def from_jsonl(
        cls,
        paths: Path | Sequence[Path],
        config: EndgameCurriculumConfig | None = None,
        *,
        holdout_series: Iterable[str] = (),
        holdout_fingerprints: Iterable[str] = (),
        allow_partition_mixed_jsonl: bool = False,
    ) -> EndgameResetMixScheduler:
        """从标准化错题残局 JSONL 构建调度器

        默认严格模式（`allow_partition_mixed_jsonl=False`）下，若文件内混入任意
        `split == "holdout"` 行将直接由 `assert_zero_holdout_leakage` 抛出 `HoldoutLeakageError`。
        当显式传入 `allow_partition_mixed_jsonl=True` 时，会先将 `holdout` 行剥离并登记其
        `series_id` 与公开指纹至禁入黑名单，再对剩余训练样本执行零泄漏复核。

        Args:
            paths: 单个或多个错题残局 JSONL 文件路径。
            config: 可选课表配置。
            holdout_series: 外部已知留出集 `series_id` 集合。
            holdout_fingerprints: 外部已知留出集盘面指纹集合。
            allow_partition_mixed_jsonl: 是否允许自动从混合 JSONL 中剥离 `holdout` 行。

        Returns:
            构建完成且通过留出集零泄漏校验的 `EndgameResetMixScheduler`。
        """
        raw_samples = load_endgame_samples_jsonl(paths)
        blocked_series = {str(s).strip() for s in holdout_series if str(s).strip()}
        blocked_fps = {str(fp).strip() for fp in holdout_fingerprints if str(fp).strip()}
        if allow_partition_mixed_jsonl:
            train_samples: list[EndgameSample] = []
            for sample in raw_samples:
                if sample.split == "holdout":
                    if sample.series_id:
                        blocked_series.add(sample.series_id)
                    if sample.public_board_fingerprint:
                        blocked_fps.add(sample.public_board_fingerprint)
                else:
                    train_samples.append(sample)
            samples = train_samples
        else:
            samples = raw_samples
        return cls(
            samples,
            config=config,
            holdout_series=blocked_series,
            holdout_fingerprints=blocked_fps,
        )

    @property
    def active_count(self) -> int:
        """返回当前参与 RL 残局重置的有效残局数量"""
        return len(self._samples)

    @property
    def samples(self) -> tuple[EndgameSample, ...]:
        """返回当前活跃残局池的只读元组"""
        return tuple(self._samples)

    def register_samples(self, samples: Sequence[EndgameSample]) -> int:
        """校验并增量注册一批训练残局样本，返回实际入池条数

        Args:
            samples: 待注册的训练残局样本。

        Returns:
            过滤弃权与不可重置样本后实际新增入池的数量。

        Raises:
            HoldoutLeakageError: 任一样本触犯留出集隔离红线。
            ValueError: 存在重复 `record_id` 或卡包指纹不匹配。
        """
        assert_zero_holdout_leakage(
            samples,
            holdout_series=self._holdout_series,
            holdout_fingerprints=self._holdout_fingerprints,
        )
        added = 0
        for sample in samples:
            if sample.abstained:
                self.filtered_abstained += 1
                continue
            if self.config.require_eligible_for_rl_reset and not sample.eligible_for_rl_reset:
                self.filtered_ineligible += 1
                continue
            if self.config.use_pool_weight and sample.pool_weight <= 0.0:
                self.filtered_ineligible += 1
                continue
            if (
                self.config.expected_pack_sha256
                and sample.pack_sha256
                and sample.pack_sha256 != self.config.expected_pack_sha256
            ):
                raise ValueError(
                    f"endgame sample {sample.record_id!r} pack_sha256={sample.pack_sha256} "
                    f"!= expected {self.config.expected_pack_sha256}"
                )
            if sample.record_id in self._by_id:
                raise ValueError(f"duplicate endgame record_id {sample.record_id!r}")
            self._samples.append(sample)
            self._by_id[sample.record_id] = sample
            self._stats[sample.record_id] = _PuzzleStats(ema_pass_rate=self.config.initial_pass_rate)
            self._category_counts[sample.category] += 1
            added += 1
        return added

    def mix_prob_at(self, step: int) -> float:
        """计算给定训练更新步的残局重置混合比例 `mix_prob(step)`

        Args:
            step: 当前训练更新步数（非负整数）。

        Returns:
            当前步触发错题残局重置的概率；若活跃残局池为空则恒返回 `0.0`。
        """
        if not self._samples:
            return 0.0
        cfg = self.config
        if step <= cfg.ramp_start_step:
            return float(cfg.mix_prob_start)
        if cfg.ramp_steps == 0 or step >= cfg.ramp_start_step + cfg.ramp_steps:
            return float(cfg.mix_prob_end)
        progress = float(step - cfg.ramp_start_step) / float(cfg.ramp_steps)
        if cfg.ramp_schedule == "cosine":
            progress = 0.5 * (1.0 - math.cos(math.pi * progress))
        return float(cfg.mix_prob_start + (cfg.mix_prob_end - cfg.mix_prob_start) * progress)

    def is_mastered(self, record_id: str) -> bool:
        """判断指定残局是否已达到在线掌握阈值（`visits >= mastery_min_visits` 且 `ema >= mastery_threshold`）"""
        st = self._stats[record_id]
        return st.visits >= self.config.mastery_min_visits and st.ema_pass_rate >= self.config.mastery_threshold

    def _raw_sample_weight(self, sample: EndgameSample) -> float:
        cfg = self.config
        st = self._stats[sample.record_id]
        hardness = (max(0.0, 1.0 - st.ema_pass_rate) + cfg.priority_eps) ** cfg.priority_exponent
        if self.is_mastered(sample.record_id):
            hardness *= cfg.mastery_floor_multiplier
        cat_count = max(1, self._category_counts[sample.category])
        cat_balance = float(cat_count) ** (-cfg.category_balance_alpha)
        prior = sample.pool_weight if cfg.use_pool_weight else 1.0
        return max(1e-12, hardness * cat_balance * prior)

    def sampling_distribution(self) -> tuple[list[EndgameSample], list[float]]:
        """返回当前活跃残局池及其归一化的自适应优先抽样概率分布

        Returns:
            `(samples, probabilities)` 二元组，其中 `sum(probabilities) == 1.0`。
        """
        if not self._samples:
            return [], []
        raw_weights = [self._raw_sample_weight(s) for s in self._samples]
        total = sum(raw_weights)
        probs = [w / total for w in raw_weights]
        return list(self._samples), probs

    def sample_endgame(self, rng: random.Random) -> EndgameSample:
        """按 8 类均衡 + 在线困难度自适应分布抽取一道残局

        Args:
            rng: 确定性随机数发生器。

        Returns:
            抽中的 `EndgameSample`。

        Raises:
            RuntimeError: 活跃残局池为空。
        """
        if not self._samples:
            raise RuntimeError("cannot sample endgame from an empty EndgameResetMixScheduler")
        raw_weights = [self._raw_sample_weight(s) for s in self._samples]
        return rng.choices(self._samples, weights=raw_weights, k=1)[0]

    def plan_slot_resets(
        self,
        slot_ids: Sequence[int],
        *,
        step: int,
        rng: random.Random,
    ) -> list[SlotResetPlan]:
        """为一批待重置环境槽生成标准开局与错题残局混合重置计划

        Args:
            slot_ids: 本步需要重置的并发环境槽编号列表。
            step: 当前训练更新步数（用于查询退火混合比例 `mix_prob_at(step)`）。
            rng: 确定性随机数发生器。

        Returns:
            与 `slot_ids` 一一对应的 `SlotResetPlan` 列表。
        """
        p_mix = self.mix_prob_at(step)
        plans: list[SlotResetPlan] = []
        raw_weights = [self._raw_sample_weight(s) for s in self._samples] if (p_mix > 0.0 and self._samples) else None
        for slot_id in slot_ids:
            if raw_weights is not None and rng.random() < p_mix:
                chosen = rng.choices(self._samples, weights=raw_weights, k=1)[0]
                self._stats[chosen.record_id].scheduled += 1
                self.scheduled_endgame_resets += 1
                plans.append(
                    SlotResetPlan(
                        slot_id=int(slot_id),
                        mode="endgame",
                        sample=chosen,
                        reset_spec=chosen.to_reset_spec(),
                    )
                )
            else:
                self.scheduled_standard_resets += 1
                plans.append(SlotResetPlan(slot_id=int(slot_id), mode="standard"))
        return plans

    def record_outcome(self, record_id: str, passed: bool | float) -> float:
        """回写一道残局的在线对局通过结果并更新其 EMA 通过率

        Args:
            record_id: 残局唯一编号。
            passed: 是否通过（`True`/`False` 或 `[0, 1]` 连续胜负分，如和局 `0.5`）。

        Returns:
            更新后的在线 EMA 通过率。

        Raises:
            KeyError: `record_id` 不在活跃残局池中。
            ValueError: `passed` 超出 `[0, 1]` 或非有限值。
        """
        if record_id not in self._stats:
            raise KeyError(f"unknown endgame record_id {record_id!r}")
        score = float(passed)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"passed score must be finite and in [0, 1], got {passed!r}")
        st = self._stats[record_id]
        st.visits += 1
        st.total_score += score
        alpha = max(1.0 - self.config.ema_decay, 1.0 / float(st.visits))
        st.ema_pass_rate = (1.0 - alpha) * st.ema_pass_rate + alpha * score
        return st.ema_pass_rate

    def record_outcomes(self, outcomes: Iterable[tuple[str, bool | float]]) -> None:
        """批量回写多道残局的在线通过结果"""
        for record_id, passed in outcomes:
            self.record_outcome(record_id, passed)

    def summary_metrics(self, *, step: int | None = None) -> dict[str, Any]:
        """导出可直接写入 `summary.json` 的全局与 8 类残局掌握曲线监控指标

        Args:
            step: 可选当前训练步数（传入时同步报告 `current_mix_prob`）。

        Returns:
            结构化 JSON 兼容监控指标字典。
        """
        samples, probs = self.sampling_distribution()
        prob_by_id = {s.record_id: p for s, p in zip(samples, probs, strict=True)}
        all_cats = list(DEFAULT_TACTICAL_CATEGORIES)
        for cat in sorted(self._category_counts):
            if cat not in all_cats:
                all_cats.append(cat)

        by_category: dict[str, dict[str, Any]] = {}
        for cat in all_cats:
            cat_samples = [s for s in self._samples if s.category == cat]
            cnt = len(cat_samples)
            if cnt == 0:
                by_category[cat] = {
                    "count": 0,
                    "visits": 0,
                    "scheduled": 0,
                    "sampling_mass": 0.0,
                    "mean_ema_pass_rate": None,
                    "mastered_count": 0,
                    "mastered_ratio": 0.0,
                }
                continue
            visits = sum(self._stats[s.record_id].visits for s in cat_samples)
            scheduled = sum(self._stats[s.record_id].scheduled for s in cat_samples)
            mass = sum(prob_by_id[s.record_id] for s in cat_samples)
            mean_ema = sum(self._stats[s.record_id].ema_pass_rate for s in cat_samples) / float(cnt)
            mastered = sum(1 for s in cat_samples if self.is_mastered(s.record_id))
            by_category[cat] = {
                "count": cnt,
                "visits": visits,
                "scheduled": scheduled,
                "sampling_mass": round(mass, 6),
                "mean_ema_pass_rate": round(mean_ema, 6),
                "mastered_count": mastered,
                "mastered_ratio": round(mastered / float(cnt), 6),
            }

        total_resets = self.scheduled_standard_resets + self.scheduled_endgame_resets
        total_mastered = sum(1 for s in self._samples if self.is_mastered(s.record_id))
        overall_ema = (
            round(sum(self._stats[s.record_id].ema_pass_rate for s in self._samples) / float(len(self._samples)), 6)
            if self._samples
            else None
        )
        return {
            "active_samples": len(self._samples),
            "filtered_abstained": self.filtered_abstained,
            "filtered_ineligible": self.filtered_ineligible,
            "holdout_series_blocked": len(self._holdout_series),
            "holdout_fingerprints_blocked": len(self._holdout_fingerprints),
            "current_mix_prob": round(self.mix_prob_at(step), 6) if step is not None else None,
            "scheduled_standard_resets": self.scheduled_standard_resets,
            "scheduled_endgame_resets": self.scheduled_endgame_resets,
            "empirical_endgame_mix_ratio": (
                round(self.scheduled_endgame_resets / float(total_resets), 6) if total_resets > 0 else 0.0
            ),
            "overall_ema_pass_rate": overall_ema,
            "overall_mastered_count": total_mastered,
            "overall_mastered_ratio": round(total_mastered / float(len(self._samples)), 6) if self._samples else 0.0,
            "by_category": by_category,
        }

    def state_dict(self) -> dict[str, Any]:
        """导出可随断点持久化的在线通过率与调度计数状态"""
        return {
            "scheduled_standard_resets": self.scheduled_standard_resets,
            "scheduled_endgame_resets": self.scheduled_endgame_resets,
            "stats": {
                rid: {
                    "ema_pass_rate": st.ema_pass_rate,
                    "visits": st.visits,
                    "total_score": st.total_score,
                    "scheduled": st.scheduled,
                }
                for rid, st in self._stats.items()
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """从断点恢复残局在线通过率与调度计数（自动跳过已移除的旧残局 ID）"""
        self.scheduled_standard_resets = int(state.get("scheduled_standard_resets", 0))
        self.scheduled_endgame_resets = int(state.get("scheduled_endgame_resets", 0))
        saved_stats = state.get("stats", {})
        if isinstance(saved_stats, Mapping):
            for rid, row in saved_stats.items():
                if rid in self._stats and isinstance(row, Mapping):
                    self._stats[rid] = _PuzzleStats(
                        ema_pass_rate=float(row.get("ema_pass_rate", self.config.initial_pass_rate)),
                        visits=int(row.get("visits", 0)),
                        total_score=float(row.get("total_score", 0.0)),
                        scheduled=int(row.get("scheduled", 0)),
                    )
