"""E5 回归集 `trans28` 覆盖审计与无损补录工具（audit_e5_trans28.py）的纯 CPU 回归测试"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import tcg_ai.games.riftbound.evaluation.audit_e5_trans28 as a5
from tcg_ai.common.feat4 import V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features

_CARDS = [f"card-{i}" for i in range(16)]
_TINY_T28 = replace(
    V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1),
    transition_dim=28,
)


def _write_obs(path: Path, obs: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v for k, v in obs.items() if isinstance(v, np.ndarray)})


def _write_pair(
    path: Path,
    *,
    transition_feat: np.ndarray | None = None,
    trans_valid: np.ndarray | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = [0, 0, 0, 0]
    skip = [0, 1, 0, 0]
    play = [0, 5, 0, 0]
    arrays: dict[str, Any] = {
        "preferred_path": np.asarray([play, stop], dtype=np.uint64),
        "preferred_mask_syms": np.asarray([skip, play, stop], dtype=np.uint64),
        "preferred_mask_lens": np.asarray([2, 1], dtype=np.int64),
        "disfavored_path": np.asarray([skip, stop], dtype=np.uint64),
        "disfavored_mask_syms": np.asarray([skip, play, stop], dtype=np.uint64),
        "disfavored_mask_lens": np.asarray([2, 1], dtype=np.int64),
    }
    if transition_feat is not None:
        arrays["transition_feat"] = np.asarray(transition_feat, dtype=np.float32)
    if trans_valid is not None:
        arrays["trans_valid"] = np.asarray(trans_valid, dtype=bool)
    np.savez(path, **arrays)


def _build_synthetic_e5(root: Path, obs: dict[str, Any]) -> None:
    frames = root / "holdout_frames"
    _write_obs(frames / "ben_w.npz", obs)
    _write_obs(frames / "ben_l.npz", obs)
    _write_obs(frames / "resp_p.npz", obs)
    _write_obs(frames / "resp_n.npz", obs)
    _write_obs(frames / "tgt_0.npz", obs)
    _write_obs(frames / "orphan_extra.npz", obs)
    _write_pair(frames / "resp_p_pair.npz")
    _write_pair(frames / "resp_n_pair.npz")
    _write_pair(frames / "tgt_0_pair.npz")

    spec = {
        "version": 1,
        "seed_range": [510000, 510010],
        "beneficiary_flip_pairs": [
            {
                "pair_id": "ben_000",
                "seed": 510001,
                "decks": ["d0", "d1"],
                "top_card": "card-0",
                "winner_view": {"obs_file": "holdout_frames/ben_w.npz"},
                "loser_view": {"obs_file": "holdout_frames/ben_l.npz", "provably_lost_public": True},
            }
        ],
        "response_direction_flip_pairs": [
            {
                "pair_id": "resp_000",
                "positive": {
                    "seed": 510002,
                    "decks": ["d0", "d1"],
                    "obs_file": "holdout_frames/resp_p.npz",
                    "pair_file": "holdout_frames/resp_p_pair.npz",
                    "react_name": "Play",
                    "top_own": True,
                },
                "negative": {
                    "seed": 510003,
                    "decks": ["d0", "d1"],
                    "obs_file": "holdout_frames/resp_n.npz",
                    "pair_file": "holdout_frames/resp_n_pair.npz",
                    "react_name": "Pass",
                    "top_own": False,
                },
            }
        ],
        "target_choice_flip_pairs": [
            {
                "pair_id": "tgt_000",
                "seed": 510004,
                "decks": ["d0", "d1"],
                "contrast_tag": "sibling",
                "obs_file": "holdout_frames/tgt_0.npz",
                "pair_file": "holdout_frames/tgt_0_pair.npz",
                "preferred_name": "a",
                "disfavored_name": "b",
            }
        ],
    }
    (root / "holdout_flips.json").write_text(json.dumps(spec), encoding="utf-8")


def test_audit_e5_directory_counts_missing_and_orphans(packed_world, tmp_path: Path):
    """核验只读审计准确区分受益人价值对与动作对、精确统计缺失帧与孤儿文件"""
    src = tmp_path / "e5_src"
    _build_synthetic_e5(src, packed_world())

    audit = a5.audit_e5_directory(src)
    cnt = audit["counts"]
    assert cnt["total_certified_pairs"] == 3
    assert cnt["beneficiary_flip_pairs_value_only"] == 1
    assert cnt["action_pairs_requiring_trans28"] == 2
    assert cnt["action_frames_requiring_trans28"] == 3
    assert cnt["transition_evaluated_pairs"] == 0
    assert cnt["transition_zeroed_pairs"] == 2
    assert cnt["transition_zeroed_frames"] == 3
    assert audit["orphan_files"] == ["orphan_extra.npz"]


def test_backfill_non_destructive_and_before_after_comparison(packed_world, tmp_path: Path):
    """核验补录绝不覆写原目录、严格分离可重放与规则分叉样本，并驱动模型前后对比"""
    src = tmp_path / "e5_src"
    dst = tmp_path / "e5_out"
    obs = packed_world()
    _build_synthetic_e5(src, obs)

    # 记录原目录全部文件哈希，断言补录后逐字节不变。
    src_hashes_before = {
        p.relative_to(src).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(src.rglob("*"))
        if p.is_file()
    }

    # 同一目录必须被硬拒绝。
    with pytest.raises(ValueError, match="distinct from source_dir"):
        a5.backfill_e5_trans28(src, src, ext=object())

    stop = [0, 0, 0, 0]
    skip = [0, 1, 0, 0]
    play = [0, 5, 0, 0]
    real_tf = np.zeros((2, 28), dtype=np.float32)
    real_tf[0, 0] = 2.5
    real_tf[1, 0] = -2.5

    class _FakePool:
        deck_ids = ["d0", "d1"]

        def __init__(self, *, enable_transition: bool = False):
            self.enable_transition = enable_transition
            self.seed = 0

        def reset(self, games):
            self.seed = int(games[0][2])

        def observe(self):
            # 让 seed=510004 (tgt_000) 故意模拟规则漂移（frame request 改变）无法逐位复现。
            if self.seed == 510004:
                drifted = dict(obs)
                frames = np.array(obs["frames"], copy=True)
                frames[0, 1] += 99
                drifted["frames"] = frames
                return drifted
            return obs

        def observe_and_legal_batch(self, _slots, limit=4096):
            del limit
            out: dict[str, Any] = {
                "errors": [],
                "forced_slots": np.asarray([], dtype=np.int64),
                "exhaustive": np.asarray([True], dtype=bool),
                "observation": self.observe(),
                "sequences": {
                    "offsets": np.asarray([0, 2, 4], dtype=np.uint64),
                    "symbols": np.asarray([play, stop, skip, stop], dtype=np.uint64),
                },
            }
            if self.enable_transition:
                out["transition_feat"] = real_tf.copy()
                out["trans_valid"] = np.asarray([True], dtype=bool)
            return out

        def tactical_actions_for_slots(self, slots, **_kw):
            return [(int(slots[0]), [skip, stop])]

        def step(self, _actions):
            return [0]

    class _FakeExt:
        def Feat4EnvPool(self, _pack, _decks, _n, *, enable_transition: bool = False, **_kw):
            return _FakePool(enable_transition=enable_transition)

    manifest = a5.backfill_e5_trans28(src, dst, ext=_FakeExt(), pack=tmp_path / "p", decks=tmp_path / "d")
    # 原目录逐字节未变。
    src_hashes_after = {
        p.relative_to(src).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(src.rglob("*"))
        if p.is_file()
    }
    assert src_hashes_before == src_hashes_after

    # resp_000 (2 帧) 补录成功，tgt_000 (1 帧) 归入不可重放规则分叉。
    assert manifest["recovered_frame_count"] == 2
    assert manifest["unreplayable_frame_count"] == 1
    assert manifest["unreplayable_frames"][0]["pair_id"] == "tgt_000"
    assert manifest["after_counts"]["transition_evaluated_pairs"] == 1
    assert manifest["after_counts"]["transition_zeroed_pairs"] == 1

    # 对比补录前后模型 E5 边际偏移。
    table = load_aligned_card_features(_CARDS, fallback_emb_dim=16)
    model = V4Model(_TINY_T28, table).eval()
    with torch.no_grad():
        gen = torch.Generator().manual_seed(11)
        model.decoder.reranker.out.weight.normal_(mean=0.0, std=0.4, generator=gen)

    comp = a5.compare_holdout_before_after(model, src, dst, torch.device("cpu"))
    assert comp["before_summary"]["transition_zeroed_pairs"] == 2
    assert comp["after_summary"]["transition_zeroed_pairs"] == 1
    assert comp["after_summary"]["transition_evaluated_pairs"] == 1
    assert comp["max_abs_margin_shift"] > 1e-4

    md = a5.render_e5_trans28_markdown(
        {"audit": a5.audit_e5_directory(src), "backfill": manifest, "model_comparison": comp, "weights": "tiny"}
    )
    assert "E5 回归集 `trans28.v1` 覆盖审计" in md
    assert "tgt_000" in md
