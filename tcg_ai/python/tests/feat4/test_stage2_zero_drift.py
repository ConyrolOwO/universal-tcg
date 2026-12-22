"""对照改造前的本地 Git 源码，验证默认主训采样、前向与两次更新逐位相同。"""

from __future__ import annotations

import random
import subprocess
import sys
from copy import deepcopy
from types import ModuleType

import pytest
import torch

from tcg_ai.common.cli import train
from tcg_ai.common.feat4 import PrivilegedCritic, V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.training import ChainDiagnostics
from tcg_ai.common.training.learner import stage2_runner

_BASELINE = "5dc2f44ea3fc1ea3d85a1a6aa2e262686f6c7d79"
_CPU = torch.device("cpu")


def _old_module(module, monkeypatch):
    # 固定不可变提交，并禁止 Git 部分克隆自动取回对象。仅替换这两个改动模块，底层算子共用同一环境。
    path = module.__name__.replace(".", "/") + ".py"
    source = subprocess.check_output(
        ["git", "--no-lazy-fetch", "show", f"{_BASELINE}:tcg_ai/python/src/{path}"], cwd=train.ROOT
    )
    old = ModuleType(module.__name__)
    monkeypatch.setitem(sys.modules, module.__name__, old)
    exec(compile(source, f"{_BASELINE}:{path}", "exec"), vars(old))
    return old


def _two_updates(cli, pool, transition_dim):
    torch.manual_seed(7183)
    rng = random.Random(8179)
    generator = torch.Generator().manual_seed(10013)
    table = load_aligned_card_features(
        pool.card_ids, struct_features=pool.card_struct_features(), fallback_emb_dim=1024
    )
    cfg = V4ModelConfig.tiny(
        d_model=32, d_ff=64, nhead=4, encoder_layers=1, decoder_layers=1, transition_dim=transition_dim
    )
    model = V4Model(cfg, table)
    reference = deepcopy(model).requires_grad_(False).eval()
    critic = PrivilegedCritic(cfg)
    params = [*model.parameters(), *critic.parameters()]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    episodes = [cli._SlotEpisode() for _ in range(4)]
    common = dict(
        league=None,
        opp_mgr=cli._ActiveOpponentManager(1, 32),
        rng=rng,
        next_game_id=[1],
        exploiter_mode=False,
        max_forced=64,
    )
    cli._reset_and_fold_slots(pool, list(range(4)), episodes, num_decks=len(pool.deck_ids), **common)
    cache = cli.CompiledSnapshotCache(cfg, table, _CPU)
    forwards = []
    model.encoder.register_forward_hook(
        lambda _, inputs, output: forwards.extend((output.h.detach().clone(), output.v_pub_logit.detach().clone()))
    )
    for _ in range(2):
        forwards.clear()
        rollout, stats = cli._collect_unroll(
            pool,
            episodes,
            learner_model=model,
            main_frozen_model=None,
            snapshot_cache=cache,
            unroll_steps=4,
            temperature=1.0,
            epsilon_chain=0.03,
            limit=4096,
            beam_width=32,
            max_game_steps=3,
            device=_CPU,
            use_bf16=False,
            torch_rng=generator,
            diagnostics=ChainDiagnostics(),
            **common,
        )
        assert stats["error_games"] == 0 and rollout.policy_mask.any()
        metrics = cli.run_chunked_rnad_update(
            model, reference, critic, optimizer, rollout, device=_CPU, chunk_steps=2, keep_k_chunks=1
        )
        assert forwards and metrics["pre_clip_grad_norm"] > 0
        yield (
            [*forwards, torch.from_numpy(rollout.behavior_logp)],
            torch.nn.utils.parameters_to_vector(params).detach(),
            metrics,
        )


@pytest.mark.parametrize("transition_dim", [0, 28])
def test_default_main_matches_pre_v3(ext, pack_path, decks_dir, monkeypatch, transition_dim):
    """真实对局跨重置对比全部编码前向、行为概率、主网和特权网更新及诊断指标"""
    with monkeypatch.context() as patch:
        _old_module(stage2_runner, patch)
        old = _old_module(train, patch)
        assert old.run_chunked_rnad_update is not train.run_chunked_rnad_update

    def _run(cli):
        pool = ext.Feat4EnvPool(
            pack_path,
            decks_dir,
            4,
            known_to_viewer=True,
            enable_privileged=True,
            enable_transition=bool(transition_dim),
        )
        return list(_two_updates(cli, pool, transition_dim))

    with torch.random.fork_rng(devices=[]):
        before, after = _run(old), _run(train)
    for step, ((xs, params, metrics), (ys, updated, actual)) in enumerate(zip(before, after, strict=True), 1):
        forward_diff = max(float((x - y).abs().max()) for x, y in zip(xs, ys, strict=True))
        max_abs_diff = float((params - updated).abs().max())
        print(f"trans={transition_dim} step={step} forward={forward_diff} max_abs_diff={max_abs_diff}")
        assert forward_diff == max_abs_diff == 0.0
        assert metrics == actual
