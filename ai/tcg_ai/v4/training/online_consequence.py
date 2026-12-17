"""从已决策、未提交的真实请求提取分字段确定性后果。采集端只处理 CPU 数据。"""

from __future__ import annotations

import random
from collections import Counter, deque
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist

from tcg_ai.v4 import FEAT4_COLUMNS, adapt_batch
from tcg_ai.v4.training.trajectory import merge_paths

if TYPE_CHECKING:
    from tcg_ai.v4 import V4Model
    from tcg_ai.v4.training.g1 import ConsequenceHead
    from tcg_ai.v4.training.shards import FrameRecord

BUCKETS = ("combat_win", "combat_loss_or_tie", "score_change", "neutral_quiet")

_MOVE, _MULLIGAN_SWAP = 10, 22
_BASE, _FIELD, _CARD = 3, 4, 10
_IN_ZONE = 1 << 0
_SHOWDOWN = FEAT4_COLUMNS["global"].index("showdown_site")
_IS_OWN = FEAT4_COLUMNS["entity_dyn"].index("is_own")
_UNIT_FLAG = FEAT4_COLUMNS["entity_dyn"].index("summoning_sick")
_FACE_DOWN = FEAT4_COLUMNS["entity_dyn"].index("is_face_down_hidden")


@dataclass(frozen=True)
class ConsequenceSample:
    """单帧公开输入、当时的原生动作集合及独立辅助监督

    Attributes:
        record: 只含公开观察和被执行路径的独立帧，不含行为概率或特权牌表。
        paths: 本帧全部完整合法路径，偏移以本帧为起点。
        masks: 每条路径的逐步合法集合。
        chosen: 已执行路径在路径表中的局部下标。
        labels: 以原行动席为己方的规则结算结果。
        mask: 各字段或各席实体的有效性。
    """

    record: FrameRecord
    paths: dict[str, np.ndarray]
    masks: dict[str, np.ndarray]
    chosen: int
    labels: dict
    mask: dict


def _targets(rec: FrameRecord):
    # InZone 的正向边由实体指向所在区域。只跟踪场上能确定身份的公开单位，
    # 不将手牌、墓地、隐藏背面或观察内出现的同名历史对象作为存活目标。
    header = rec.token_header
    dyn = rec.entity_dyn
    kinds = header[:, 0]
    pointers = [int(s[1]) for s in rec.path_symbols if s[0] == 1]
    site = next((i for i in pointers if kinds[i] == _FIELD), None)
    if site is None and rec.global_row[_SHOWDOWN] >= 0:
        site = int(rec.global_row[_SHOWDOWN])
    n = len(header)
    graph = rec.rel_bitmask_u16.reshape(n, n)
    visible = (kinds == _CARD) & (header[:, 4] >= 0) & (dyn[:, _UNIT_FLAG] >= 0) & (dyn[:, _FACE_DOWN] == 0)
    units = np.flatnonzero(visible)
    source, zone = np.nonzero(graph[units] & _IN_ZONE)
    board = {int(units[j]): int(z) for j, z in zip(source, zone, strict=True) if kinds[z] in (_BASE, _FIELD)}
    # 多个同侧单位时优先选动作明确指向的单位。没有明确目标只接受唯一参战单位。
    entities = []
    for own in (1, 0):
        direct = next((i for i in pointers if i in board and dyn[i, _IS_OWN] == own), None)
        if direct is None and site is not None:
            # Move 有时只给目的地，只有一个场外己方单位时才能据此确定移动者。
            moving = own == 1 and rec.path_symbols[0, 1] == _MOVE
            candidates = [
                i for i, z in board.items() if (z != site if moving else z == site) and dyn[i, _IS_OWN] == own
            ]
            if len(candidates) == 1:
                direct = candidates[0]
        entities.append(direct)
    return entities, site


def _slice(csr, start, end):
    offsets = csr["offsets"][start : end + 1]
    return {
        "symbols": csr["symbols"][int(offsets[0]) : int(offsets[-1])].copy(),
        "offsets": offsets - offsets[0],
    }


def _freeze(rec, batch, row, chosen, labels, mask):
    a, b = map(int, batch["frame_offsets"][row : row + 2])
    if not 0 <= chosen < b - a:
        raise ValueError("chosen action outside frame")
    s0, s1 = map(int, batch["sequences"]["offsets"][[a, b]])
    # 原生 CSR 以一组同策略槽位为边界，FIFO 必须独占本帧切片，不能持有整组数组的视图。
    paths = _slice(batch["sequences"], a, b)
    masks = _slice(batch["masks"], s0, s1)
    lo, hi = map(int, paths["offsets"][chosen : chosen + 2])
    ml, mh = map(int, masks["offsets"][[lo, hi]])
    if not (
        np.array_equal(rec.path_symbols, paths["symbols"][lo:hi])
        and np.array_equal(rec.mask_symbols, masks["symbols"][ml:mh])
        and np.array_equal(rec.mask_lengths, np.diff(masks["offsets"][lo : hi + 1]))
    ):
        raise ValueError("chosen path or prefix masks differ from rollout")
    return ConsequenceSample(rec, paths, masks, chosen, labels, mask)


def _category(labels, mask):
    if mask["combat"]:
        combat = labels["combat"]
        if combat == 3:
            return "combat_win"
        if combat in (1, 2):
            return "combat_loss_or_tie"
        if combat != 0:
            raise ValueError("invalid combat class")
    if mask["score"] and any(labels["score"]):
        return "score_change"
    if mask["score"] or mask["combat"] or mask["control"] or any(mask["alive"]):
        return "neutral_quiet"
    return None


class OnlineConsequencePool:
    """对已选动作做受限全过采集，按首战方向、得分及中性局面独立滚动

    Args:
        capacity: 每个 FIFO 桶的样本上限。
        sample_prob: 每个合格槽位被抽到的概率。
        max_per_step: 每次 rollout 请求波的采集上限，所有策略组共用。
        neutral_keep: 无战斗、无得分的有效帧保留率。
        seed: 仅供辅助采集及取样使用的随机流种子。
    """

    def __init__(self, capacity=1024, sample_prob=0.15, max_per_step=8, neutral_keep=0.15, seed=0):
        if capacity < 1 or max_per_step < 1:
            raise ValueError("capacity and max_per_step must be positive")
        if not 0 <= sample_prob <= 1 or not 0 <= neutral_keep <= 1:
            raise ValueError("consequence probabilities must be in [0, 1]")
        self.sample_prob = sample_prob
        self.max_per_step = max_per_step
        self.neutral_keep = neutral_keep
        self.buckets: dict[str, deque[ConsequenceSample]] = {name: deque(maxlen=capacity) for name in BUCKETS}
        self._rng = random.Random(seed)
        self.stats: Counter[str] = Counter()

    def counts(self) -> dict[str, int]:
        """返回四桶当前可采样的帧数"""
        return {key: len(buf) for key, buf in self.buckets.items()}

    def total(self) -> int:
        """返回实际驻留量，恢复时的历史计数不参与就绪判断"""
        return sum(map(len, self.buckets.values()))

    def state_dict(self) -> dict:
        """保存本 rank 的计数和随机流，断点不序列化整池的局面"""
        return {"stats": dict(self.stats), "counts": self.counts(), "rng": self._rng.getstate()}

    def load_state_dict(self, state: dict) -> None:
        """恢复累计统计并重新预热 FIFO

        Args:
            state: 本 rank 的辅助采集断点。
        """
        self._rng.setstate(state["rng"])
        self.stats = Counter(state["stats"])
        for buf in self.buckets.values():
            buf.clear()

    def collect(self, pool, step_decisions, rows) -> None:
        """在原生提交之前采集一波，不改请求、动作或任何 RL 目标

        Args:
            pool: 开启特权采集的规则环境。
            step_decisions: 每槽的决策元组，此处仅读第一个元素公开帧。
            rows: 完整枚举槽位到本策略组原生批、帧号和局部动作下标的映射。
        """
        slots = []
        for slot, (batch, i, _) in rows.items():
            rec = step_decisions[slot][0]
            played = rec.step_path if rec.step_path is not None else rec.path_symbols
            if rec.is_forced or played[0, 1] == _MULLIGAN_SWAP:
                continue
            offsets = batch["frame_offsets"]
            if batch["exhaustive"][i] and offsets[i + 1] - offsets[i] > 1 and self._rng.random() < self.sample_prob:
                slots.append(slot)
        # 先抽再限额，避免低编号槽和先遍历的学习者组长期占满配额。
        if len(slots) > self.max_per_step:
            slots = self._rng.sample(slots, self.max_per_step)
        for slot in slots:
            rec = step_decisions[slot][0]
            batch, i, chosen = rows[slot]
            if batch["model_slots"][i] != slot:
                raise ValueError("consequence row belongs to another slot")
            if rec.transition_feat is not None:
                # 重排帧保留全部合法路径，旧后果头只读取实际执行路径及其前缀。
                lo = int(rec.path_lengths[:chosen].sum())
                hi = lo + len(rec.step_path)
                ml = int(rec.mask_lengths[:lo].sum())
                mh = ml + int(rec.mask_lengths[lo:hi].sum())
                rec = replace(
                    rec,
                    path_symbols=rec.step_path.copy(),
                    mask_symbols=rec.mask_symbols[ml:mh].copy(),
                    mask_lengths=rec.mask_lengths[lo:hi].copy(),
                    path_lengths=None,
                    step_path=None,
                    transition_feat=None,
                    trans_valid=False,
                    selected_path_index=0,
                )
            entities, site = _targets(rec)
            raw = pool.collect_consequence(slot, rec.path_symbols.tolist(), entities=entities, battlefield=site)
            if raw["actor"] != rec.actor:
                raise ValueError("consequence actor differs from rollout")
            # 只保留原生四项标签和掩码，绝不缓存物理 ID、快照、随机流或对手暗牌。
            labels, mask = raw["labels"], raw["mask"]
            cat = _category(labels, mask)
            self.stats["attempted"] += 1
            if cat is None:
                self.stats["invalid"] += 1
                continue
            if cat == "neutral_quiet" and self._rng.random() >= self.neutral_keep:
                self.stats["neutral_skipped"] += 1
                continue
            self.buckets[cat].append(_freeze(rec, batch, i, chosen, labels, mask))
            self.stats[cat] += 1
            for name, valid in mask.items():
                self.stats[f"valid_{name}"] += int(any(valid) if name == "alive" else valid)

    def sample(self, batch: int) -> list[ConsequenceSample]:
        """从每个非空桶轮流取样，余数随机分配；单桶内优先不重复

        Args:
            batch: 所需样本数量。

        Returns:
            非空池返回完整批次。桶中样本不足时切换到下一轮，空池返回空列表。
        """
        if batch < 1:
            raise ValueError("consequence batch must be positive")
        active = [buf for buf in self.buckets.values() if buf]
        if not active:
            return []
        self._rng.shuffle(active)
        out = []
        for i, buf in enumerate(active):
            need = len(range(i, batch, len(active)))
            while need:
                n = min(need, len(buf))
                out.extend(buf[j] for j in self._rng.sample(range(len(buf)), n))
                need -= n
        self._rng.shuffle(out)
        return out


def global_ready(local_ready: bool, device: torch.device | str) -> bool:
    """让所有 rank 在相同更新步决定是否反传 F

    Args:
        local_ready: 本 rank 实际驻留样本是否达到阈值。
        device: 当前进程组的训练设备。

    Returns:
        所有 rank 皆已预热才返回真，单卡直接使用本地判断。
    """
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return local_ready
    ready = torch.tensor(int(local_ready), dtype=torch.int64, device=device)
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    return bool(ready.item())


def consequence_loss(
    model: V4Model, head: ConsequenceHead, samples: list[ConsequenceSample], *, shared_scale: float = 1.0
) -> torch.Tensor:
    """从已执行路径的公开 STOP 表征计算独立的四项后果监督

    Args:
        model: 共享公开编码器与解码器。
        head: 训练专用后果头。
        samples: 同一模型和规则版本的分层小批。
        shared_scale: F 反传至公开主干的梯度倍率，不缩放辅助头自身梯度。

    Returns:
        四项掩码损失的均值，不涉及行为概率或公开价值目标。
    """
    from tcg_ai.v4.training.stage2_runner import merge_frame_records_to_obs

    device = next(model.parameters()).device
    obs = merge_frame_records_to_obs([x.record for x in samples], include_synergy=bool(model.config.num_syn_bits))
    batch = adapt_batch(obs, device=device, config=model.config)
    # STOP 隐状态只依赖当前路径和本帧。完整兄弟动作留作核验，训练无需重复解码未选分支。
    paths = []
    masks = []
    for x in samples:
        lo, hi = map(int, x.paths["offsets"][x.chosen : x.chosen + 2])
        paths.append(_slice(x.paths, x.chosen, x.chosen + 1))
        masks.append(_slice(x.masks, lo, hi))
    offsets = np.arange(len(samples) + 1, dtype=np.uint64)
    if not 0.0 <= shared_scale <= 1.0:
        raise ValueError("shared_scale must be in [0,1]")
    with torch.set_grad_enabled(torch.is_grad_enabled() and shared_scale > 0):
        scores = model.score_actions(batch, merge_paths(paths), offsets, merge_paths(masks), return_stop=True)
        z = scores.z_a
        if 0 < shared_scale < 1:
            z = z.detach() + (z - z.detach()) * shared_scale
    labels = {k: torch.tensor([x.labels[k] for x in samples], device=device) for k in samples[0].labels}
    mask = {k: torch.tensor([x.mask[k] for x in samples], device=device) for k in samples[0].mask}
    fields = head.losses(z, labels, mask)
    return sum(fields.values()) / len(fields)
