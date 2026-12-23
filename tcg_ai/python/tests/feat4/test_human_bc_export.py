"""人类回放 BC 分片导出、`value_valid` 掩码、`allow_banned` 规则与新价值头从零训练单测。"""

from __future__ import annotations

import numpy as np
import torch

from tcg_ai.common.feat4 import V4Model, V4ModelConfig
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules
from tcg_ai.common.training import compute_v4_bc_loss_from_actions
from tcg_ai.common.training.rollout.shards import (
    load_v4_shard,
    merge_v4_shards,
    pack_minibatch_cpu,
    split_tactical_batch,
    write_v4_shard,
)


def test_feat4_rules_allow_banned_backward_compat():
    """默认关闭 `allow_banned` 时元数据与环境参数保持逐键不变，开启后可无损往返"""
    default_rules = Feat4Rules(fold_equivalent_runes=True, payment_version=2)
    assert "allow_banned" not in default_rules.pool_kwargs()
    assert "allow_banned" not in default_rules.metadata()
    assert Feat4Rules.from_replay({"action_rules": default_rules.metadata()}) == default_rules

    waived_rules = Feat4Rules(fold_equivalent_runes=True, payment_version=2, allow_banned=True)
    assert waived_rules.pool_kwargs()["allow_banned"] is True
    assert waived_rules.metadata()["allow_banned"] is True
    assert Feat4Rules.from_replay({"action_rules": waived_rules.metadata()}) == waived_rules


def test_value_valid_shard_merge_and_residual_bc_gradients(ext, pack_path, decks_dir, tmp_path):
    """验证混合 `value_valid` 分片合并、无全有效掩码安全计算 Brier 及 128 维残差头从零反传"""
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 4, known_to_viewer=True)
    pool.reset_slots([(i, i, (i + 1) % len(pool.deck_ids), 9100 + i) for i in range(4)])
    tac = pool.tactical_observe_and_decide(temperature=0.9, epsilon=0.0, legacy=False, use_slot_personas=False)
    recs = [rec for _, rec in split_tactical_batch(tac)]

    card_ids = list(pool.card_ids)
    cid_sha = compute_card_ids_sha256(card_ids)
    pack_sha = "0" * 64

    s0 = write_v4_shard(
        tmp_path / "shard_0000.npz",
        recs[:2],
        outcomes=[1.0, 0.0],
        game_ids=[1, 2],
        pack_sha256=pack_sha,
        card_ids_sha256=cid_sha,
    )
    s1 = write_v4_shard(
        tmp_path / "shard_0001.npz",
        recs[2:],
        outcomes=[0.5, 0.5],
        game_ids=[3, 4],
        pack_sha256=pack_sha,
        card_ids_sha256=cid_sha,
        value_valid=[False, False],
    )

    d0 = load_v4_shard(s0, pack_sha256=pack_sha, card_ids_sha256=cid_sha)
    d1 = load_v4_shard(s1, pack_sha256=pack_sha, card_ids_sha256=cid_sha)
    assert "value_valid" not in d0
    assert d1["value_valid"].tolist() == [False, False]

    merged = merge_v4_shards([d0, d1])
    assert merged["value_valid"].tolist() == [True, True, False, False]

    cfg = V4ModelConfig.tiny(value_head_residual_dim=128)
    world, actions, outcomes, probs, valid = pack_minibatch_cpu(
        merged,
        np.arange(4, dtype=np.int64),
        cfg,
        return_value_valid=True,
    )
    assert valid.tolist() == [True, True, False, False]

    table = load_aligned_card_features(card_ids, None, struct_features=pool.card_struct_features(), fallback_emb_dim=16)
    model = V4Model(cfg, table)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # 1. 全无效价值掩码批次不应产生 NaN 且公开价值损失严格为 0。
    all_false = torch.zeros_like(valid)
    out_empty = compute_v4_bc_loss_from_actions(
        model,
        world,
        actions,
        outcomes=outcomes,
        teacher_probs=probs,
        value_weight=0.25,
        value_valid=all_false,
    )
    assert torch.isfinite(out_empty.loss)
    assert float(out_empty.loss_v_pub.item()) == 0.0
    assert out_empty.metrics["value_valid_frames"] == 0.0

    # 2. 两步更新验证零初始化的残差价值头从零开训时全层梯度顺利激活。
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = compute_v4_bc_loss_from_actions(
            model,
            world,
            actions,
            outcomes=outcomes,
            teacher_probs=probs,
            value_weight=0.25,
            value_valid=valid,
        )
        assert out.metrics["value_valid_frames"] == 2.0
        out.loss.backward()
        opt.step()

    res_head = model.encoder.value_head.residual
    assert res_head is not None
    assert res_head.out.weight.grad is not None and float(res_head.out.weight.grad.abs().sum()) > 0.0
    assert res_head.fc1.weight.grad is not None and float(res_head.fc1.weight.grad.abs().sum()) > 0.0
