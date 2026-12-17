"""按整局自然分布校正的公开价值蓄水池。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from tcg_ai.v4.batch import FEAT4_COLUMNS

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence

_EMPTY_PATH_U64 = np.empty((0, 4), dtype=np.uint64)
_EMPTY_LENS_U64 = np.empty(0, dtype=np.uint64)


def _own_array(arr: np.ndarray) -> np.ndarray:
    """若数组是底层大块缓冲的视图，则复制为紧凑独立存储，防止单帧钉住整批观测内存"""
    return arr.copy() if arr.base is not None else arr


def compact_public_record(record: Any) -> Any:
    """将进入长期公开价值蓄水池的 `FrameRecord` 压缩为仅含公开观测的独立紧凑切片

    剥离公开价值监督无需使用的完整动作路径、候选掩码与教师分布数组，并解除对外部整批大数组的视图引用。

    Args:
        record: 原始 `FrameRecord` 或任意用户自定义样本句柄。

    Returns:
        解耦且剥离动作负载后的紧凑 `FrameRecord`（非 `FrameRecord` 对象原样返回）。
    """
    if not (hasattr(record, "frame") and hasattr(record, "path_symbols") and hasattr(record, "side_tables")):
        return record
    compact_side = {name: _own_array(arr) for name, arr in record.side_tables.items()}
    return replace(
        record,
        frame=_own_array(record.frame),
        global_row=_own_array(record.global_row),
        global_player=_own_array(record.global_player),
        token_header=_own_array(record.token_header),
        entity_dyn=_own_array(record.entity_dyn),
        rel_bitmask_u16=_own_array(record.rel_bitmask_u16),
        pages=_own_array(record.pages),
        page_keys=_own_array(record.page_keys),
        side_tables=compact_side,
        path_symbols=_EMPTY_PATH_U64,
        mask_symbols=_EMPTY_PATH_U64,
        mask_lengths=_EMPTY_LENS_U64,
        path_lengths=None,
        teacher_probs=None,
        step_path=None,
        transition_feat=None,
        trans_valid=False,
        selected_path_index=0,
        syn_bitmask_u16=_own_array(record.syn_bitmask_u16) if record.syn_bitmask_u16 is not None else None,
        syn_entity_scalars=_own_array(record.syn_entity_scalars) if record.syn_entity_scalars is not None else None,
    )


def critical_frames(observation: dict) -> np.ndarray:
    """从公开头识别任一席赛点、在链或链响应帧

    Args:
        observation: Rust 公开观察，含每帧两行的玩家表。

    Returns:
        与 frames 表同序的布尔向量。
    """
    game, players = observation["global"], observation["global_player"]
    cols = FEAT4_COLUMNS["global"]
    match = players[:, FEAT4_COLUMNS["global_player"].index("is_match_point")].reshape(len(game), 2)
    return (match == 1).any(1) | (game[:, cols.index("chain_len")] > 0) | (game[:, cols.index("is_chain_window")] == 1)


@dataclass(frozen=True)
class ValueSample:
    """互斥分层、无放回样本及其密度

    Attributes:
        records: 原始公开帧或调用方指定的索引。
        targets: 行动席终局胜率标签。
        strata: 0 常规、1 赛点或链、2 高残差。
        p_target: 整局自然目标概率。
        q_sampler: 经过蓄水和无放回抽样的边际纳入概率除以批大小。
        weights: BCE 乘数，等于目标密度除以采样密度。
    """

    records: list[Any]
    targets: np.ndarray
    strata: np.ndarray
    p_target: np.ndarray
    q_sampler: np.ndarray
    weights: np.ndarray

    @property
    def ess(self) -> float:
        """返回样本密度权重的有效样本量"""
        return float(self.weights.sum() ** 2 / np.dot(self.weights, self.weights))

    @property
    def max_weight(self) -> float:
        """返回本次抽样的最大密度比"""
        return float(self.weights.max())


class ValueReservoir:
    """每层独立使用等概率蓄水，再按层配额无放回抽样

    同一帧依次优先归入高残差、赛点或链、常规层。校正以所有已见帧为总体，
    概率涵盖蓄水随机性。重复抽同一有限池的估计存在相关性。

    Args:
        tau: 绝对胜率残差门槛。
        seed: 蓄水替换与抽样种子。
        capacity_per_stratum: 每层最多驻留的帧数。
        mixture: 常规、赛点或链、高残差层的相对采样质量。

    Attributes:
        counts: 各层累计见过的帧数，含已经替换的帧。
        overlap_count: 同时命中高残差和赛点或链的累计帧数。
    """

    def __init__(
        self,
        tau: float = 0.35,
        seed: int = 0,
        *,
        capacity_per_stratum: int = 2048,
        mixture: tuple[float, float, float] = (1.0, 1.0, 1.0),
        eviction: str = "reservoir",
    ):
        self._mixture = np.asarray(mixture, dtype=np.float64)
        if self._mixture.shape != (3,) or not np.isfinite(self._mixture).all() or np.any(self._mixture <= 0):
            raise ValueError("three positive finite stratum masses required")
        if not 0 <= tau <= 1 or capacity_per_stratum < 1:
            raise ValueError("invalid residual threshold or capacity")
        if eviction not in {"reservoir", "fifo"}:
            raise ValueError(f"unsupported eviction policy {eviction!r}")
        self._tau = tau
        self._capacity = capacity_per_stratum
        self._eviction = eviction
        self._rng = np.random.default_rng(seed)
        self._games: set[Hashable] = set()
        self._mass = 0.0
        self._bins: list[list[tuple[Any, float, float]]] = [[], [], []]
        self._cursors = np.zeros(3, dtype=np.int64)
        self._bin_mass = np.zeros(3, dtype=np.float64)
        self.counts = np.zeros(3, dtype=np.int64)
        self.overlap_count = 0

    def active_mass(self) -> float:
        """返回当前池对应的目标分布总驻留质量 `M_a`（供多池合并密度修正使用）"""
        if self._eviction == "fifo":
            return float(self._bin_mass.sum())
        return float(self._mass)

    def add_game(
        self,
        game_id: Hashable,
        records: Sequence[Any],
        *,
        outcomes: Sequence[float],
        predictions: Sequence[float],
        critical: Sequence[bool],
        game_weight: float = 1.0,
        frame_weights: Sequence[float] | None = None,
        compact_records: bool = True,
    ) -> None:
        """整局登记一次，帧按局内序号唯一标识

        Args:
            game_id: 全局唯一局号，用于拒绝重复入池。
            records: 逐帧公开数据或索引。
            outcomes: 各行动席视角的终局胜率标签。
            predictions: 各公开价值 logit 经 sigmoid 后的胜率。
            critical: 是否为赛点或链。
            game_weight: 目标分布中的相对局质量，可含对手权重。
            frame_weights: 局内相对帧质量，默认等帧。

        Raises:
            ValueError: 局号重复、缺帧、标签不合法或权重无效。
        """
        n = len(records)
        if game_id in self._games or not n or not np.isfinite(game_weight) or game_weight <= 0:
            raise ValueError("duplicate game, empty game or invalid game weight")
        y, v = (np.asarray(x, dtype=np.float64) for x in (outcomes, predictions))
        critical = np.asarray(critical, dtype=bool)
        weights = np.ones(n) if frame_weights is None else np.asarray(frame_weights, dtype=np.float64)
        if any(x.shape != (n,) for x in (y, v, critical, weights)):
            raise ValueError("expected one target and prediction per frame")
        if not all(np.all((x >= 0) & (x <= 1)) for x in (y, v)):
            raise ValueError("expected probabilities in [0,1]")
        if not np.isfinite(weights.sum()) or np.any(weights <= 0):
            raise ValueError("frame weights must be finite and positive")
        weights = (weights / weights.sum()) * game_weight
        self._mass += game_weight
        self._games.add(game_id)
        residual = np.abs(v - y) > self._tau
        self.overlap_count += int(np.count_nonzero(critical & residual))
        strata = np.where(residual, 2, critical.astype(np.int64))
        for record, target, mass, s in zip(records, y, weights, strata, strict=True):
            self.counts[s] += 1
            bucket = self._bins[s]
            stored_rec = compact_public_record(record) if compact_records else record
            entry = (stored_rec, target, mass)
            if len(bucket) < self._capacity:
                bucket.append(entry)
                self._bin_mass[s] += mass
            elif self._eviction == "fifo":
                pos = int(self._cursors[s])
                self._bin_mass[s] += mass - bucket[pos][2]
                bucket[pos] = entry
                self._cursors[s] = (pos + 1) % self._capacity
            else:
                j = self._rng.integers(self.counts[s])
                if j < self._capacity:
                    self._bin_mass[s] += mass - bucket[j][2]
                    bucket[j] = entry
        if len(self._games) > max(65536, self._capacity * 16):
            # 限制极长训下局号去重集无界增长，同时保留近期大窗口防重。
            self._games.clear()
            self._games.add(game_id)

    def sample(self, size: int) -> ValueSample:
        """生成不重复的公开价值样本和精确密度比

        Args:
            size: 期望批大小，最多取所有驻留帧。

        Returns:
            支持直接计算 mean(weights * BCE) 的样本。请勿再除以权重之和。

        Raises:
            ValueError: 批大小非正或池为空。
        """
        available = np.array([len(b) for b in self._bins])
        k = min(size, int(available.sum()))
        if k < 1:
            raise ValueError("expected positive sample size and nonempty reservoir")
        # 饱和层全取，剩余质量按混合比例重新分配。随机系统舍入使 E[K_s]=quota_s 且总数恒为 k。
        quota = np.zeros(3)
        active = available > 0
        while active.any():
            proposed = (k - quota.sum()) * self._mixture[active] / self._mixture[active].sum()
            quota[active] = np.minimum(available[active], proposed)
            if not (proposed > available[active]).any():
                break
            active &= quota < available
            quota[active] = 0
        ends = quota.cumsum()
        for s in range(2):
            ends[s] = np.clip(ends[s], k - available[s + 1 :].sum(), available[: s + 1].sum())
        ends[-1] = k
        take = np.diff(np.floor(np.r_[0.0, ends] + self._rng.random()).astype(np.int64))
        entries, strata = [], []
        for s, count in enumerate(take):
            if count:
                indices = self._rng.choice(available[s], count, replace=False)
                entries.extend(self._bins[s][j] for j in indices)
                strata.extend([s] * count)
        records, targets, masses = zip(*entries, strict=True)
        s = np.asarray(strata)
        if self._eviction == "fifo":
            # 滚动环形窗口内以当前驻留帧为近期分布，精确校正分层抽样密度且新帧永不冻结。
            window_mass = max(float(self._bin_mass.sum()), 1e-12)
            p = np.asarray(masses) / window_mass
            q = quota[s] / (k * available[s])
        else:
            p = np.asarray(masses) / self._mass
            # P(驻留) × P(抽中 | 驻留) = available / seen × quota / available。
            q = quota[s] / (k * self.counts[s])
        return ValueSample(list(records), np.asarray(targets), s, p, q, p / q)


def reweight_multi_pool_value_sample(
    sample: ValueSample,
    *,
    local_mass: float,
    total_mass: float,
    local_k: int | None = None,
    total_k: int,
) -> ValueSample:
    """按多池驻留并集质量修正单池抽样的 BCE 密度权重（异步 P0-5 护栏）

    依据公式 `w_i = [(M_a / ΣM) / (k_a / K)] * (p_a(i) / q_a(i))` 修正多池局部抽样平均偏差，
    使得跨池 `mean(w_i * BCE_i)`（或分布式 `world_size` 等大小抽样下的均梯）对全局并集无偏。

    Args:
        sample: 本地池抽出的原始 `ValueSample`。
        local_mass: 本地池当前有效驻留质量 `M_a`（`reservoir.active_mass()`）。
        total_mass: 所有参与本次更新的池质量总和 `Σ M_b`。
        local_k: 本地池本次抽样条数 `k_a`；缺省取 `len(sample.records)`。
        total_k: 所有参与池本次抽样总条数 `K = Σ k_b`。

    Returns:
        修正 `p_target`、`q_sampler` 与 `weights` 后的新 `ValueSample`（请勿再除以权重和）。

    Raises:
        ValueError: 质量或样本条数非正、或本地量超过全局总量。
    """
    k_a = len(sample.records) if local_k is None else int(local_k)
    if k_a < 1 or total_k < k_a:
        raise ValueError(f"invalid sample counts: local_k={k_a}, total_k={total_k}")
    if (
        not (np.isfinite(local_mass) and np.isfinite(total_mass))
        or local_mass <= 0.0
        or total_mass + 1e-12 < local_mass
    ):
        raise ValueError(f"invalid pool masses: local_mass={local_mass}, total_mass={total_mass}")
    eff_total_mass = max(total_mass, local_mass)
    mass_share = local_mass / eff_total_mass
    sample_share = k_a / float(total_k)
    p_global = sample.p_target * mass_share
    q_global = sample.q_sampler * sample_share
    return ValueSample(
        records=sample.records,
        targets=sample.targets,
        strata=sample.strata,
        p_target=p_global,
        q_sampler=q_global,
        weights=p_global / q_global,
    )


def reweight_distributed_rank_value_sample(
    sample: ValueSample,
    *,
    local_mass: float,
    active_total_mass: float,
    world_size: int,
) -> ValueSample:
    """修正分布式多 rank 各自计算局部均值后再经 `1 / world_size` 梯度平均时的公开价值权重

    在 `sync_distributed_grads` 下，每个活跃 rank 内部先对本地 `k_r` 条样本取均值，再按 `1 / world_size`
    跨卡平均梯度；按 `scale_r = world_size * (M_r / Σ_{活跃 rank} M_b)` 缩放后，即使各卡完赛质量 `M_r`、
    局部批大小 `k_r` 不同或部分卡尚未达启抽门槛，全局均梯仍对活跃池并集严格无偏。

    Args:
        sample: 当前 rank 本地池抽出的原始 `ValueSample`。
        local_mass: 当前 rank 本地池的有效驻留质量 `M_r`。
        active_total_mass: 本步所有实际参与抽样的 rank 池有效质量之和 `Σ M_b`。
        world_size: 分布式总进程数（`sync_distributed_grads` 的平均分母）。

    Returns:
        缩放权重后的 `ValueSample`（供单卡 `_public_loss` 直接取 `mean(weights * BCE)`）。

    Raises:
        ValueError: 进程数或池质量参数非法。
    """
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    if (
        not (np.isfinite(local_mass) and np.isfinite(active_total_mass))
        or local_mass <= 0.0
        or active_total_mass + 1e-12 < local_mass
    ):
        raise ValueError(f"invalid distributed pool masses: local_mass={local_mass}, total={active_total_mass}")
    eff_total = max(active_total_mass, local_mass)
    mass_share = local_mass / eff_total
    p_global = sample.p_target * mass_share
    q_global = sample.q_sampler / float(world_size)
    return ValueSample(
        records=sample.records,
        targets=sample.targets,
        strata=sample.strata,
        p_target=p_global,
        q_sampler=q_global,
        weights=p_global / q_global,
    )


def merge_multi_pool_value_samples(samples_with_masses: Sequence[tuple[ValueSample, float]]) -> ValueSample:
    """将多个采样池的 `(ValueSample, active_mass)` 合并为全局密度修正后的单一 `ValueSample`

    Args:
        samples_with_masses: 非空的 `(sample, pool_active_mass)` 序列。

    Returns:
        可直接传入 `mean(weights * BCE)` 的全局无偏 `ValueSample`。

    Raises:
        ValueError: 输入序列为空。
    """
    if not samples_with_masses:
        raise ValueError("expected at least one pool ValueSample")
    total_mass = sum(float(m) for _, m in samples_with_masses)
    total_k = sum(len(s.records) for s, _ in samples_with_masses)
    reweighted = [
        reweight_multi_pool_value_sample(s, local_mass=float(m), total_mass=total_mass, total_k=total_k)
        for s, m in samples_with_masses
    ]
    return ValueSample(
        records=[rec for s in reweighted for rec in s.records],
        targets=np.concatenate([s.targets for s in reweighted]),
        strata=np.concatenate([s.strata for s in reweighted]),
        p_target=np.concatenate([s.p_target for s in reweighted]),
        q_sampler=np.concatenate([s.q_sampler for s in reweighted]),
        weights=np.concatenate([s.weights for s in reweighted]),
    )
