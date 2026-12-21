"""验证同帧对手观测并发预取的顺序和错误传播。"""

import random
import threading
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import V4Model, V4ModelConfig


def test_threaded_prefetch_preserves_rollout(ext, pack_path, decks_dir, monkeypatch):
    """实包验证线程预取与原预取的动作、掩码、行为概率及推进结果一致"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/v4"))
    train = import_module("train_v4_stage2_rnad")
    device = torch.device("cpu")
    pool = ext.Feat4EnvPool(
        pack_path, decks_dir, 8, known_to_viewer=True, enable_privileged=True, enable_transition=True
    )
    table = load_aligned_card_features(
        list(pool.card_ids), struct_features=pool.card_struct_features(), fallback_emb_dim=1024
    )
    cfg = V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1, transition_dim=28)
    model = V4Model(cfg, table).eval()
    with torch.no_grad():
        model.decoder.reranker.out.weight.fill_(0.01)

    def _sample(executor):
        episodes = [train._SlotEpisode() for _ in range(8)]
        common = {
            "exploiter_mode": True,
            "max_forced": 128,
            "next_game_id": [0],
            "league": None,
            "opp_mgr": train._ActiveOpponentManager(1, 32),
            "rng": random.Random(23),
        }
        train._reset_and_fold_slots(pool, list(range(8)), episodes, num_decks=len(pool.deck_ids), **common)
        return train._collect_unroll(
            pool,
            episodes,
            learner_model=model,
            main_frozen_model=model,
            snapshot_cache=train.CompiledSnapshotCache(cfg, table, device),
            reservoir=None,
            unroll_steps=6,
            temperature=1.0,
            epsilon_chain=0.03,
            limit=4096,
            beam_width=32,
            max_game_steps=1024,
            device=device,
            use_bf16=False,
            torch_rng=torch.Generator().manual_seed(53),
            diagnostics=train.ChainDiagnostics(),
            pipe0_prefetch=True,
            prefetch_executor=executor,
            **common,
        )

    expected, stats = _sample(None)
    with ThreadPoolExecutor(max_workers=1) as executor:
        actual, actual_stats = _sample(executor)
        assert actual_stats == stats
        for key in ("behavior_logp", "actors", "policy_mask", "valid_mask", "rewards", "done"):
            np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key))
        for x, y in zip(actual.steps, expected.steps, strict=True):
            for left, right in zip(x, y, strict=True):
                for key in ("step_path", "mask_symbols", "mask_lengths", "transition_feat", "selected_path_index"):
                    np.testing.assert_array_equal(getattr(left, key), getattr(right, key))

        original = train._prefetch_group_cpu
        caller = threading.get_ident()

        def _fail_in_background(*args, **kwargs):
            if threading.get_ident() != caller:
                raise RuntimeError("预取失败")
            return original(*args, **kwargs)

        monkeypatch.setattr(train, "_prefetch_group_cpu", _fail_in_background)
        with pytest.raises(RuntimeError, match="预取失败"):
            _sample(executor)
