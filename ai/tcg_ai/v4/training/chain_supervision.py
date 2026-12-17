"""V4.5 链窗口确定性全 Pass 结算监督与配对分叉排序监督数据管线与损失函数。"""

from __future__ import annotations

import json
import random
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from tcg_ai.v4.batch import FEAT4_ABI_VERSION, FEAT4_COLUMNS, adapt_batch
from tcg_ai.v4.model import V4Model
from tcg_ai.v4.training.aux_heads import AllPassAuxHead
from tcg_ai.v4.training.trajectory import merge_observations

_OBS_KEYS = (
    *[k for k in FEAT4_COLUMNS if k != "symbols"],
    "own_pool",
    "syn_bitmask_u16",
    "syn_entity_scalars",
)


@dataclass(frozen=True)
class AllPassSample:
    """单帧全 Pass 清栈结算监督样本

    Attributes:
        frame_id: 唯一帧标识。
        source_seed: 原局种子，用于训练/留出严格按局隔离。
        category: 链窗类别。
        obs: 单帧脱敏 feat4 观测字典。
        opp_lethal_on_pass: 全 Pass 清栈后对手是否立即获胜（0.0 或 1.0）。
        own_lethal_on_pass: 全 Pass 清栈后我方是否立即获胜（0.0 或 1.0）。
        score_swing: 归一化净分差变化 `clip((own_d - opp_d) / 4, -1, 1)`。
        provably_lost_public: 仅当公开信息下所有合法应对均无法挽救即败局时为真。
    """

    frame_id: str
    source_seed: int
    category: str
    obs: dict[str, np.ndarray]
    opp_lethal_on_pass: float
    own_lethal_on_pass: float
    score_swing: float
    provably_lost_public: bool
    policy_version: int = 0
    behavior_v_pub: float | None = None


@dataclass(frozen=True)
class ForkRankingSample:
    """单帧配对分叉排序监督样本（优选完整动作 vs 劣选完整动作）

    Attributes:
        frame_id: 唯一帧标识。
        source_seed: 原局种子。
        category: 样本类别（如 `hostile_save`、`self_counter_avoid`、`own_chain_benefit`、`target_choice`）。
        obs: 单帧脱敏 feat4 观测字典。
        preferred_path: 优选完整规范路径 `[L1, 4]` `uint64`。
        preferred_mask_syms: 优选路径沿途合法掩码扁平符号 `[M1, 4]` `uint64`。
        preferred_mask_lens: 优选路径每步掩码长度 `[L1]` `uint64`。
        disfavored_path: 劣选完整规范路径 `[L2, 4]` `uint64`。
        disfavored_mask_syms: 劣选路径沿途合法掩码扁平符号 `[M2, 4]` `uint64`。
        disfavored_mask_lens: 劣选路径每步掩码长度 `[L2]` `uint64`。
        weight: 基于胜率差置信度的样本权重。
        margin: 目标对数概率差边际。
    """

    frame_id: str
    source_seed: int
    category: str
    obs: dict[str, np.ndarray]
    preferred_path: np.ndarray
    preferred_mask_syms: np.ndarray
    preferred_mask_lens: np.ndarray
    disfavored_path: np.ndarray
    disfavored_mask_syms: np.ndarray
    disfavored_mask_lens: np.ndarray
    weight: float = 1.0
    margin: float = 2.0


def _normalize_obs(obs: dict[str, Any]) -> dict[str, Any]:
    """确保单帧观测字典带有标准 `feat4` ABI 标记"""
    if obs.get("abi") == FEAT4_ABI_VERSION:
        return obs
    return {**obs, "abi": FEAT4_ABI_VERSION}


def _load_obs_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        out: dict[str, Any] = {k: np.asarray(data[k]) for k in _OBS_KEYS if k in data}
        out["abi"] = FEAT4_ABI_VERSION
        return out


def save_obs_npz(path: Path, obs: dict[str, np.ndarray]) -> None:
    """将单帧 feat4 观测压缩落盘为 `.npz`"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: np.asarray(obs[k]) for k in _OBS_KEYS if k in obs}
    np.savez_compressed(path, **payload)


def extract_leaf_with_masks(
    seqs: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    leaf_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从单帧完整动作 CSR 与逐符号掩码 CSR 中切出单条叶路径及其逐前缀合法掩码

    Args:
        seqs: 单帧 `legal_sequences` 返回的 `{"offsets", "symbols"}`。
        masks: 单帧 `legal_masks` 返回的 `{"offsets", "symbols"}`。
        leaf_index: 目标叶子下标。

    Returns:
        `(path, mask_syms, mask_lens)`，均为 `uint64` 数组。
    """
    seq_offs = np.asarray(seqs["offsets"], dtype=np.int64)
    mask_offs = np.asarray(masks["offsets"], dtype=np.int64)
    s0, s1 = int(seq_offs[leaf_index]), int(seq_offs[leaf_index + 1])
    path = np.asarray(seqs["symbols"][s0:s1], dtype=np.uint64).copy()
    m0, m1 = int(mask_offs[s0]), int(mask_offs[s1])
    mask_syms = np.asarray(masks["symbols"][m0:m1], dtype=np.uint64).copy()
    mask_lens = np.diff(mask_offs[s0 : s1 + 1]).astype(np.uint64, copy=False)
    return path, mask_syms, mask_lens


class ChainSupervisionDataset:
    """管理全 Pass 结算样本与配对分叉排序样本的磁盘读写与类别均衡抽样"""

    def __init__(
        self,
        all_pass_samples: list[AllPassSample] | None = None,
        fork_samples: list[ForkRankingSample] | None = None,
    ) -> None:
        self.all_pass: list[AllPassSample] = list(all_pass_samples or [])
        self.forks: list[ForkRankingSample] = list(fork_samples or [])
        self._ap_by_cat: dict[str, list[AllPassSample]] = {}
        self._fk_by_cat: dict[str, list[ForkRankingSample]] = {}
        for item in self.all_pass:
            self._ap_by_cat.setdefault(item.category, []).append(item)
        for item in self.forks:
            self._fk_by_cat.setdefault(item.category, []).append(item)

    def sample_all_pass(self, batch_size: int, rng: random.Random) -> list[AllPassSample]:
        """按类别均衡有放回抽取全 Pass 结算监督小批"""
        if not self.all_pass or batch_size < 1:
            return []
        cats = sorted(self._ap_by_cat)
        out: list[AllPassSample] = []
        for idx in range(batch_size):
            cat = cats[idx % len(cats)] if idx < len(cats) else rng.choice(cats)
            out.append(rng.choice(self._ap_by_cat[cat]))
        return out

    def sample_forks(self, batch_size: int, rng: random.Random) -> list[ForkRankingSample]:
        """按类别均衡有放回抽取配对分叉排序监督小批"""
        if not self.forks or batch_size < 1:
            return []
        cats = sorted(self._fk_by_cat)
        out: list[ForkRankingSample] = []
        for idx in range(batch_size):
            cat = cats[idx % len(cats)] if idx < len(cats) else rng.choice(cats)
            out.append(rng.choice(self._fk_by_cat[cat]))
        return out

    @classmethod
    def load(cls, root: Path) -> ChainSupervisionDataset:
        """从磁盘目录加载 `manifest.json`、`frames/*.npz` 与 `masks/*.npz`"""
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        obs_cache: dict[str, dict[str, np.ndarray]] = {}

        def _get_obs(rel: str) -> dict[str, np.ndarray]:
            if rel not in obs_cache:
                obs_cache[rel] = _load_obs_npz(root / rel)
            return obs_cache[rel]

        all_pass: list[AllPassSample] = []
        for row in manifest.get("all_pass", []):
            all_pass.append(
                AllPassSample(
                    frame_id=str(row["frame_id"]),
                    source_seed=int(row["source_seed"]),
                    category=str(row["category"]),
                    obs=_get_obs(str(row["obs_file"])),
                    opp_lethal_on_pass=float(row["opp_lethal_on_pass"]),
                    own_lethal_on_pass=float(row["own_lethal_on_pass"]),
                    score_swing=float(row["score_swing"]),
                    provably_lost_public=bool(row.get("provably_lost_public", False)),
                )
            )

        forks: list[ForkRankingSample] = []
        for row in manifest.get("forks", []):
            with np.load(root / str(row["pair_file"]), allow_pickle=False) as pair:
                forks.append(
                    ForkRankingSample(
                        frame_id=str(row["frame_id"]),
                        source_seed=int(row["source_seed"]),
                        category=str(row["category"]),
                        obs=_get_obs(str(row["obs_file"])),
                        preferred_path=np.asarray(pair["preferred_path"], dtype=np.uint64),
                        preferred_mask_syms=np.asarray(pair["preferred_mask_syms"], dtype=np.uint64),
                        preferred_mask_lens=np.asarray(pair["preferred_mask_lens"], dtype=np.uint64),
                        disfavored_path=np.asarray(pair["disfavored_path"], dtype=np.uint64),
                        disfavored_mask_syms=np.asarray(pair["disfavored_mask_syms"], dtype=np.uint64),
                        disfavored_mask_lens=np.asarray(pair["disfavored_mask_lens"], dtype=np.uint64),
                        weight=float(row.get("weight", 1.0)),
                        margin=float(row.get("margin", 2.0)),
                    )
                )
        return cls(all_pass_samples=all_pass, fork_samples=forks)

    def save(self, root: Path, *, extra_meta: dict[str, Any] | None = None) -> None:
        """将监督数据集持久化到指定目录，帧观测按 `frame_id` 去重存储"""
        root.mkdir(parents=True, exist_ok=True)
        frames_dir = root / "frames"
        pairs_dir = root / "pairs"
        frames_dir.mkdir(parents=True, exist_ok=True)
        pairs_dir.mkdir(parents=True, exist_ok=True)
        saved_obs: set[str] = set()

        def _ensure_obs(frame_id: str, obs: dict[str, np.ndarray]) -> str:
            rel = f"frames/{frame_id}.npz"
            if frame_id not in saved_obs:
                save_obs_npz(root / rel, obs)
                saved_obs.add(frame_id)
            return rel

        ap_rows = []
        for item in self.all_pass:
            rel = _ensure_obs(item.frame_id, item.obs)
            ap_rows.append(
                {
                    "frame_id": item.frame_id,
                    "source_seed": item.source_seed,
                    "category": item.category,
                    "obs_file": rel,
                    "opp_lethal_on_pass": item.opp_lethal_on_pass,
                    "own_lethal_on_pass": item.own_lethal_on_pass,
                    "score_swing": item.score_swing,
                    "provably_lost_public": item.provably_lost_public,
                }
            )

        fk_rows = []
        for idx, item in enumerate(self.forks):
            obs_rel = _ensure_obs(item.frame_id, item.obs)
            pair_rel = f"pairs/fork_{idx:05d}.npz"
            np.savez_compressed(
                root / pair_rel,
                preferred_path=np.asarray(item.preferred_path, dtype=np.uint64),
                preferred_mask_syms=np.asarray(item.preferred_mask_syms, dtype=np.uint64),
                preferred_mask_lens=np.asarray(item.preferred_mask_lens, dtype=np.uint64),
                disfavored_path=np.asarray(item.disfavored_path, dtype=np.uint64),
                disfavored_mask_syms=np.asarray(item.disfavored_mask_syms, dtype=np.uint64),
                disfavored_mask_lens=np.asarray(item.disfavored_mask_lens, dtype=np.uint64),
            )
            fk_rows.append(
                {
                    "frame_id": item.frame_id,
                    "source_seed": item.source_seed,
                    "category": item.category,
                    "obs_file": obs_rel,
                    "pair_file": pair_rel,
                    "weight": item.weight,
                    "margin": item.margin,
                }
            )

        manifest = {
            "version": 1,
            "num_all_pass": len(ap_rows),
            "num_forks": len(fk_rows),
            "all_pass_categories": {k: len(v) for k, v in sorted(self._ap_by_cat.items())},
            "fork_categories": {k: len(v) for k, v in sorted(self._fk_by_cat.items())},
            "all_pass": ap_rows,
            "forks": fk_rows,
        }
        if extra_meta:
            manifest["meta"] = extra_meta
        (root / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


ONLINE_ALL_PASS_CATEGORIES: tuple[str, ...] = (
    "opp_lethal_hard",
    "opp_lethal_clear",
    "own_lethal",
    "score_swing_nonzero",
    "neutral_clear",
)


def classify_all_pass_outcome(
    *,
    status: int,
    opp_lethal: bool,
    own_lethal: bool,
    score_swing: float,
    own_score: int,
    opp_score: int,
    v_pub: float | None = None,
) -> str | None:
    """将 Rust 全 Pass 清栈结果归类至五个互斥在线滚动桶

    Args:
        status: Rust 探针状态码（`0=cleared`、`1=terminal`、`2=skipped`）。
        opp_lethal: 全 Pass 清栈后对手是否立即获胜。
        own_lethal: 全 Pass 清栈后我方是否立即获胜。
        score_swing: 归一化净分差变化 `[-1, 1]`。
        own_score: 当前行动方分数。
        opp_score: 当前对手分数。
        v_pub: 模型当前公开胜率预测（若可用，用于捕捉 `>0.35` 的高误判 S156 类必败局）。

    Returns:
        命中桶名；无效或跳过的帧返回 `None`。
    """
    if status not in (0, 1):
        return None
    if opp_lethal:
        looks_close_or_misread = own_score >= opp_score - 1 or (v_pub is not None and v_pub > 0.35)
        return "opp_lethal_hard" if looks_close_or_misread else "opp_lethal_clear"
    if own_lethal:
        return "own_lethal"
    if abs(score_swing) > 1e-6:
        return "score_swing_nonzero"
    return "neutral_clear"


class OnlineAllPassPool:
    """纯规则物理真值的五桶 FIFO 在线自博弈全 Pass 滚动监督池（零弱老师、零过拟合）

    各桶独立维护固定容量 FIFO 环形队列，并对同局同类做上限去重与 `neutral_clear` 降采样，
    保证每次抽样严格覆盖逆风隐蔽必败、常规对手即胜、我方即胜、非终局得分链与无分清栈负例。
    """

    def __init__(
        self,
        *,
        capacity_per_cat: int = 2048,
        neutral_keep_prob: float = 0.10,
        max_per_game_cat: int = 2,
        seed: int = 20261211,
        namespace: str = "onl",
    ) -> None:
        if capacity_per_cat < 1:
            raise ValueError("capacity_per_cat must be positive")
        if not 0.0 <= neutral_keep_prob <= 1.0:
            raise ValueError("neutral_keep_prob must be in [0, 1]")
        if max_per_game_cat < 1:
            raise ValueError("max_per_game_cat must be positive")
        if not namespace or not namespace.strip():
            raise ValueError("namespace must be non-empty")
        self.capacity_per_cat = capacity_per_cat
        self.neutral_keep_prob = neutral_keep_prob
        self.max_per_game_cat = max_per_game_cat
        self.namespace = namespace.strip()
        self._rng = random.Random(seed)
        self.buckets: dict[str, deque[AllPassSample]] = {
            cat: deque(maxlen=capacity_per_cat) for cat in ONLINE_ALL_PASS_CATEGORIES
        }
        self._game_cat_counts: dict[tuple[int, str], int] = {}
        self._seq: int = 0

    def add(
        self,
        *,
        game_id: int,
        obs: dict[str, Any] | Callable[[], dict[str, Any]],
        status: int,
        opp_lethal: bool,
        own_lethal: bool,
        provably_lost_public: bool,
        score_swing: float,
        own_score: int,
        opp_score: int,
        v_pub: float | None = None,
        policy_version: int = 0,
    ) -> str | None:
        """按五桶分层、同局去重与负例降采样规则尝试将单帧在线链样本入池

        Args:
            obs: 单帧观测字典或其惰性构造函数（仅确认入池后才触发构造，零丢弃拷贝开销）。

        Returns:
            成功入池时返回所属桶名，未入池返回 `None`。
        """
        cat = classify_all_pass_outcome(
            status=status,
            opp_lethal=opp_lethal,
            own_lethal=own_lethal,
            score_swing=score_swing,
            own_score=own_score,
            opp_score=opp_score,
            v_pub=v_pub,
        )
        if cat is None:
            return None
        if cat == "neutral_clear" and self._rng.random() >= self.neutral_keep_prob:
            return None
        gk = (game_id, cat)
        prev = self._game_cat_counts.get(gk, 0)
        if prev >= self.max_per_game_cat:
            return None
        if len(self._game_cat_counts) >= 8192:
            self._game_cat_counts.clear()
        self._game_cat_counts[gk] = prev + 1
        self._seq += 1
        obs_dict = obs() if callable(obs) else obs
        self.buckets[cat].append(
            AllPassSample(
                frame_id=f"{self.namespace}_{self._seq}",
                source_seed=game_id,
                category=cat,
                obs=_normalize_obs(obs_dict),
                opp_lethal_on_pass=1.0 if opp_lethal else 0.0,
                own_lethal_on_pass=1.0 if own_lethal else 0.0,
                score_swing=float(score_swing),
                provably_lost_public=bool(provably_lost_public and opp_lethal),
                policy_version=int(policy_version),
                behavior_v_pub=float(v_pub) if v_pub is not None else None,
            )
        )
        return cat

    def purge_below_version(self, min_policy_version: int) -> int:
        """清理早于指定策略版本的过期或被拒绝样本，返回清理条数"""
        removed = 0
        for cat, buf in self.buckets.items():
            kept = [item for item in buf if item.policy_version >= min_policy_version]
            removed += len(buf) - len(kept)
            self.buckets[cat] = deque(kept, maxlen=self.capacity_per_cat)
        return removed

    def counts(self) -> dict[str, int]:
        """返回当前各桶实时样本数"""
        return {cat: len(self.buckets[cat]) for cat in ONLINE_ALL_PASS_CATEGORIES}

    def total(self) -> int:
        """返回全池累计驻留样本总数"""
        return sum(len(q) for q in self.buckets.values())

    def sample(self, batch_size: int, rng: random.Random, *, min_ready: int = 16) -> list[AllPassSample]:
        """跨所有非空桶均衡抽取在线全 Pass 监督小批"""
        if batch_size < 1 or self.total() < min_ready:
            return []
        cats = [cat for cat in ONLINE_ALL_PASS_CATEGORIES if self.buckets[cat]]
        if not cats:
            return []
        out: list[AllPassSample] = []
        for idx in range(batch_size):
            cat = cats[idx % len(cats)] if idx < len(cats) else rng.choice(cats)
            buf = self.buckets[cat]
            out.append(buf[rng.randrange(len(buf))])
        return out


def compute_all_pass_aux_loss(
    model: V4Model,
    aux_head: AllPassAuxHead,
    samples: list[AllPassSample],
    *,
    device: torch.device,
    use_bf16: bool = False,
    provably_lost_pub_weight: float = 0.5,
    label_smoothing: float = 0.02,
) -> tuple[Tensor, dict[str, float]]:
    """计算全 Pass 清栈结算辅助损失（梯度经辅助头直接回传共享编码器）

    对 `provably_lost_public=True` 的不可挽救必败帧，额外对主公开价值头施加低目标 BCE，
    而可救帧严格不压低主公开价值头，避免惩罚模型寻找救招。

    Args:
        model: 公开策略-价值模型。
        aux_head: 全 Pass 结算辅助头。
        samples: 全 Pass 监督小批样本。
        device: 训练设备。
        use_bf16: 是否启用 BF16 自动混合精度。
        provably_lost_pub_weight: 不可挽救公开必败帧对主价值头的附加权重。
        label_smoothing: 二元目标平滑系数。

    Returns:
        `(total_loss, stats)`。
    """
    if not samples:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return zero, {"loss_all_pass_aux": 0.0, "loss_all_pass_pub_lost": 0.0}

    merged = merge_observations([_normalize_obs(s.obs) for s in samples])
    world_batch = adapt_batch(merged, device=device, config=model.config)
    opp_t = torch.tensor([s.opp_lethal_on_pass for s in samples], dtype=torch.float32, device=device)
    own_t = torch.tensor([s.own_lethal_on_pass for s in samples], dtype=torch.float32, device=device)
    swing_t = torch.tensor([s.score_swing for s in samples], dtype=torch.float32, device=device)
    lost_mask = torch.tensor([s.provably_lost_public for s in samples], dtype=torch.bool, device=device)

    if label_smoothing > 0.0:
        opp_t = opp_t * (1.0 - label_smoothing) + 0.5 * label_smoothing
        own_t = own_t * (1.0 - label_smoothing) + 0.5 * label_smoothing

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        encoded = model.encode(world_batch)
        pred = aux_head(encoded)

    loss_opp = F.binary_cross_entropy_with_logits(pred.opp_lethal_logit, opp_t)
    loss_own = F.binary_cross_entropy_with_logits(pred.own_lethal_logit, own_t)
    loss_swing = F.smooth_l1_loss(pred.score_swing, swing_t)
    loss_aux = loss_opp + loss_own + loss_swing

    if bool(lost_mask.any()) and provably_lost_pub_weight > 0.0:
        lost_target = torch.full((int(lost_mask.sum().item()),), max(label_smoothing, 0.02), device=device)
        loss_pub_lost = F.binary_cross_entropy_with_logits(encoded.v_pub_logit.float()[lost_mask], lost_target)
    else:
        loss_pub_lost = torch.zeros((), dtype=torch.float32, device=device)

    total = loss_aux + provably_lost_pub_weight * loss_pub_lost
    return total, {
        "loss_all_pass_aux": float(loss_aux.detach().item()),
        "loss_all_pass_pub_lost": float(loss_pub_lost.detach().item()),
    }


def _pack_fork_pair_inputs(
    samples: list[ForkRankingSample],
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    """将每帧的优选/劣选双路径按 `[pref_0, disf_0, pref_1, disf_1, ...]` 打包为原生 CSR"""
    n_frames = len(samples)
    frame_offsets = np.arange(0, 2 * n_frames + 1, 2, dtype=np.int64)
    path_chunks: list[np.ndarray] = []
    path_offsets: list[int] = [0]
    mask_chunks: list[np.ndarray] = []
    mask_offsets: list[int] = [0]

    for item in samples:
        for path, m_syms, m_lens in (
            (item.preferred_path, item.preferred_mask_syms, item.preferred_mask_lens),
            (item.disfavored_path, item.disfavored_mask_syms, item.disfavored_mask_lens),
        ):
            p = np.asarray(path, dtype=np.uint64).reshape(-1, 4)
            path_chunks.append(p)
            path_offsets.append(path_offsets[-1] + len(p))
            ms = np.asarray(m_syms, dtype=np.uint64).reshape(-1, 4)
            if len(ms):
                mask_chunks.append(ms)
            for ml in np.asarray(m_lens, dtype=np.int64).tolist():
                mask_offsets.append(mask_offsets[-1] + int(ml))

    seqs = {
        "offsets": np.asarray(path_offsets, dtype=np.uint64),
        "symbols": np.concatenate(path_chunks, axis=0) if path_chunks else np.empty((0, 4), dtype=np.uint64),
    }
    masks = {
        "offsets": np.asarray(mask_offsets, dtype=np.uint64),
        "symbols": np.concatenate(mask_chunks, axis=0) if mask_chunks else np.empty((0, 4), dtype=np.uint64),
    }
    return seqs, frame_offsets, masks


def compute_fork_ranking_loss(
    model: V4Model,
    samples: list[ForkRankingSample],
    *,
    device: torch.device,
    use_bf16: bool = False,
) -> tuple[Tensor, dict[str, float]]:
    """计算链响应配对分叉的置信度加权边际排序损失（`log π(preferred) - log π(disfavored) ≥ margin`）

    Args:
        model: 公开策略-价值模型。
        samples: 配对分叉排序小批样本。
        device: 训练设备。
        use_bf16: 是否启用 BF16 自动混合精度。

    Returns:
        `(loss, stats)`，包含排序损失与当前小批的偏好排序准确率。
    """
    if not samples:
        zero = torch.zeros((), dtype=torch.float32, device=device)
        return zero, {"loss_fork_rank": 0.0, "fork_rank_acc": 0.0}

    merged = merge_observations([_normalize_obs(s.obs) for s in samples])
    world_batch = adapt_batch(merged, device=device, config=model.config)
    seqs, frame_offsets, masks = _pack_fork_pair_inputs(samples)
    weights = torch.tensor([s.weight for s in samples], dtype=torch.float32, device=device)
    margins = torch.tensor([s.margin for s in samples], dtype=torch.float32, device=device)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        encoded = model.encode(world_batch)
        scores = model.decoder.score_sequences(encoded, seqs, frame_offsets, masks)

    log_pi = scores.log_pi.float().view(len(samples), 2)
    diff = log_pi[:, 0] - log_pi[:, 1]
    per_sample = F.softplus(margins - diff)
    loss = (per_sample * weights).sum() / weights.sum().clamp_min(1e-6)
    acc = float((diff > 0.0).float().mean().detach().item())
    return loss, {"loss_fork_rank": float(loss.detach().item()), "fork_rank_acc": acc}
