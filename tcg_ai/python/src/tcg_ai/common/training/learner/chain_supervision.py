"""离线链窗口结算与成对候选评测的数据读写"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tcg_ai.common.features.batch import FEAT4_ABI_VERSION, FEAT4_COLUMNS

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
    """管理离线结算样本与配对候选样本的磁盘读写及分类统计"""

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
