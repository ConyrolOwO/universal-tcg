"""用实际 feat4 桥接验证 Stage 2 与竞技场的超宽动作回退。"""

from importlib import import_module

import numpy as np
import pytest
import torch

from tcg_ai.v4.config import V4ModelConfig
from tcg_ai.v4.model import V4Model
from tcg_ai.v4.training.exploration import ChainDiagnostics
from tcg_ai.v4.training.runtime import ROOT


@pytest.fixture
def beam_model():
    """构建用于真实动作掩码测试的小型 CPU 策略"""
    config = V4ModelConfig.tiny(d_model=32, d_ff=64, nhead=4, encoder_layers=1, decoder_layers=1)

    def build(pool):
        return V4Model(config, torch.zeros((len(pool.card_ids) + 2, 8))).eval()

    return build


def test_train_beam_fallback_uses_native_batched_prefixes(ext, pack_path, decks_dir, beam_model, monkeypatch):
    """超出穷举上限时训练器生成可执行动作及完整原生前缀掩码"""
    monkeypatch.syspath_prepend(str(ROOT / "ai/scripts/v4"))
    train = import_module("train_v4_stage2_rnad")
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True)
    slot = 1
    pool.reset_slots([(slot, 0, 1, 6101)])
    before = pool.observe_and_legal_batch([slot], limit=1)
    assert before["model_slots"].tolist() == [slot]
    assert before["exhaustive"].tolist() == [False]

    records, errors = train._select_group_actions(
        pool,
        beam_model(pool),
        [slot],
        is_learner_group=True,
        temperature=1.0,
        epsilon_chain=0.15,
        limit=1,
        beam_width=4,
        device=torch.device("cpu"),
        use_bf16=False,
        diagnostics=ChainDiagnostics(),
        torch_rng=torch.Generator().manual_seed(31),
    )
    assert not errors
    record, behavior_logp, _, _ = records[slot]
    assert np.isfinite(behavior_logp)
    action = record.path_symbols.tolist()
    masks = pool.prefix_masks([(slot, action[:k]) for k in range(len(action))])
    np.testing.assert_array_equal(record.mask_symbols, masks["symbols"])
    np.testing.assert_array_equal(record.mask_lengths, np.diff(masks["offsets"]))
    _, step_errors = pool.step_resilient([(slot, action)])
    assert step_errors == [None]


def test_arena_beam_fallback_finishes_steps_without_errors(ext, pack_path, decks_dir, beam_model, monkeypatch):
    """竞技场对真实 Rust 超宽节点做批量前缀查询并继续对局"""
    monkeypatch.syspath_prepend(str(ROOT / "ai/scripts/v4"))
    arena = import_module("eval_v4_policy_arena")
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 2, known_to_viewer=True)
    result = arena.run_arena(
        pool,
        beam_model(pool),
        opponent="tactical",
        num_pairs=1,
        num_envs=2,
        greedy=True,
        temperature=0.0,
        limit=1,
        beam_width=4,
        max_steps=3,
        seed=6100,
        device=torch.device("cpu"),
        use_bf16=False,
    )
    assert result["beam_fallbacks"] > 0
    assert result["error_games"] == 0
    assert result["valid_games"] + result["cap_games"] == result["scheduled_games"] == 2
