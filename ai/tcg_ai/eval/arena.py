"""400 局固定镜像赛程生成器与统计显著性报告工具（严禁导入任何特权模块）"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class MirrorMatchSpec:
    """单场镜像对局赛程条目（两场构成一对，交换先后手与代理席位）"""

    pair_id: int
    deck_a: int
    deck_b: int
    seed: int
    candidate_seat: int


def build_mirror_schedule(
    num_decks: int = 36,
    num_pairs: int = 200,
    schedule_seed: int = 20261206,
) -> list[MirrorMatchSpec]:
    """生成覆盖全部赛事构筑、严格交换先后手的固定镜像赛程（默认 200 对 = 400 局）

    Args:
        num_decks: 构筑总数（默认 36 套赛事构筑）。
        num_pairs: 镜像配对数（总场数 = `2 * num_pairs`）。
        schedule_seed: 固定随机种子，确保跨版本完全可复现。

    Returns:
        长度为 `2 * num_pairs` 的 `MirrorMatchSpec` 列表。
    """
    rng = random.Random(schedule_seed)
    all_pairs = [(i, j) for i in range(num_decks) for j in range(num_decks) if i != j]
    rng.shuffle(all_pairs)
    chosen = all_pairs[:num_pairs]

    schedule: list[MirrorMatchSpec] = []
    for pair_id, (deck_a, deck_b) in enumerate(chosen):
        seed = schedule_seed + pair_id * 17 + 1
        schedule.append(MirrorMatchSpec(pair_id=pair_id, deck_a=deck_a, deck_b=deck_b, seed=seed, candidate_seat=0))
        schedule.append(MirrorMatchSpec(pair_id=pair_id, deck_a=deck_a, deck_b=deck_b, seed=seed, candidate_seat=1))
    return schedule


def wilson_lower_bound(wins: int, total: int, z: float = 1.96) -> float:
    """计算二项胜率的 Wilson 置信下界（用于 400 局/72 局晋级门禁判定）

    Args:
        wins: 胜场数。
        total: 总场数（平局计入分母）。
        z: 标准正态分位数（95% 双侧取 `1.96`，单侧取 `1.645`）。

    Returns:
        区间 `[0.0, 1.0]` 内的胜率下界。
    """
    if total <= 0:
        return 0.0
    p = wins / total
    denom = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return max(0.0, (center - margin) / denom)
