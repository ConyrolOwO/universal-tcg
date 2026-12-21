"""验证 trans28.v1 在线回放、负优势平滑及旧完整断点增量恢复。"""

from __future__ import annotations

import json
import sys
from copy import deepcopy
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import PrivilegedCritic, V4Model, V4ModelConfig
from tcg_ai.v4.training import stage2_runner as runner

_CPU = torch.device("cpu")
_SMALL = V4ModelConfig.tiny(d_model=32, nhead=4, d_ff=64, encoder_layers=1, decoder_layers=1, card_id_dropout=0.0)


def _record(obs, n, pick):
    # 前缀树有 1+n 条路径，末支先选 2，再从 n 个二级选项中选择一个。
    symbols, masks, lengths, sizes = [], [], [], []
    for p in range(n + 1):
        path = [1, 0] if p == 0 else [2, p, 0]
        sizes.append(len(path))
        symbols.extend(path)
        for step in range(len(path)):
            legal = [1, 2] if not step else list(range(1, n + 1)) if path[step] else [0]
            masks.extend(legal)
            lengths.append(len(legal))

    def _wire(values):
        return np.array([[2 if v else 0, v, 0, 0] for v in values], dtype=np.uint64)

    record = runner.split_obs_to_frame_records(obs, [_wire(symbols)], [(_wire(masks), lengths)])[0]
    return replace(
        record,
        path_lengths=np.array(sizes, dtype=np.uint64),
        transition_feat=np.random.default_rng(n).uniform(-1, 1, (n + 1, 28)).astype(np.float16),
        trans_valid=True,
        selected_path_index=pick,
    )


@pytest.mark.parametrize(("chunk", "keep"), [(1, 1), (2, 0)])
def test_joint_replay_policy_and_regularizers(packed_world, monkeypatch, chunk, keep):
    """逐帧独立核对完整分布、活跃行裁剪、负优势平滑、精确熵和残差 L2"""
    table = load_aligned_card_features([str(i) for i in range(16)], fallback_emb_dim=1024)
    torch.manual_seed(113)
    model = V4Model(replace(_SMALL, transition_dim=28), table).eval()
    reference = deepcopy(model)
    torch.nn.init.normal_(model.decoder.reranker.out.weight, std=0.05)
    torch.nn.init.normal_(reference.decoder.reranker.out.weight, std=0.05)
    critic = PrivilegedCritic(model.config)
    optimizer = torch.optim.SGD([*model.parameters(), *critic.parameters()], lr=0.0)
    steps = [
        [_record(packed_world(), 1, 1), _record(packed_world(), 3, 2)],
        [_record(packed_world(), 2, 1), replace(_record(packed_world(), 3, 0), trans_valid=False)],
    ]
    active = np.array([[False, True], [True, True]])
    rollout = runner.RolloutBatch(
        steps=steps,
        privileged=[[np.empty((0, 4), dtype=np.uint64)] * 2 for _ in steps],
        behavior_logp=np.full((2, 2), -0.75, dtype=np.float32),
        rewards=np.zeros((2, 2), dtype=np.float32),
        done=np.ones((2, 2), dtype=bool),
        actors=np.zeros((2, 2), dtype=np.int64),
        policy_mask=active,
        valid_mask=np.ones((2, 2), dtype=bool),
        next_records=[None, None],
        next_privileged=[None, None],
        next_actors=np.zeros(2, dtype=np.int64),
        next_valid=np.zeros(2, dtype=bool),
    )
    logp, reg, entropies, deltas = [], [], [], []
    with torch.no_grad():
        for t, b in zip(*np.where(active), strict=True):
            record = steps[t][b]
            world, actions = runner.pack_records_world_and_actions([record], device=_CPU, config=model.config)
            for net, values in ((model, logp), (reference, reg)):
                _, scores = net.decoder.score_batch(
                    net.encode(world),
                    actions,
                    np.array([0, len(record.path_lengths)]),
                    transition_feat=record.transition_feat,
                    trans_valid=np.array([record.trans_valid]),
                )
                lp = (scores.log_p_t.sum(-1) + scores.delta).log_softmax(0)
                values.append(lp[record.selected_path_index])
                if net is model:
                    entropies.append(-(lp.exp() * lp).sum())
                    deltas.append(scores.delta)
    chosen, base = torch.stack(logp), torch.stack(reg)

    rewards_seen = []

    def _vtrace(target, behavior, rewards, *args, **kwargs):
        torch.testing.assert_close(target[active], chosen, rtol=0, atol=2e-6)
        assert torch.equal(target[~active], behavior[~active])
        rewards_seen.append(rewards)
        return torch.zeros_like(target), -torch.ones_like(target)

    monkeypatch.setattr(runner, "decision_vtrace_batch", _vtrace)
    metrics = runner.run_chunked_rnad_update(
        model,
        reference,
        critic,
        optimizer,
        rollout,
        device=_CPU,
        chunk_steps=chunk,
        keep_k_chunks=keep,
        entropy_coef=0.07,
        neg_prob_floor=0.2,
        log_ratio_clip=0.0,
    )
    shaped, public = rewards_seen
    torch.testing.assert_close(shaped[active], -0.2 * (chosen - base), rtol=0, atol=2e-6)
    torch.testing.assert_close(public, torch.as_tensor(rollout.rewards), rtol=0, atol=0)
    assert metrics["entropy"] == pytest.approx(torch.stack(entropies).mean().item(), abs=2e-6)
    assert metrics["delta_l2"] == pytest.approx(torch.cat(deltas).square().mean().item(), abs=2e-6)
    assert metrics["loss_policy"] == pytest.approx((0.8 * chosen.exp() + 0.2).log().mean().item(), abs=2e-6)


def test_full_resume_adds_only_reranker(tmp_path, pack_path, decks_dir, monkeypatch):
    """验证增挂重排头、指标覆盖率、AdamW 动量恢复与含退役键的旧断点两步续训"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/v4"))
    train = import_module("train_v4_stage2_rnad")
    monkeypatch.setattr(train, "_build_config", lambda tier: _SMALL)
    collect, update = train._collect_unroll, train.run_chunked_rnad_update
    saved = None
    coverage = []

    def _collect(*args, **kwargs):
        rollout, stats = collect(*args, **kwargs)
        active = rollout.policy_mask & rollout.valid_mask
        valid = np.array([[rec.trans_valid for rec in row] for row in rollout.steps])
        coverage.append(float(valid[active].mean()))
        if saved is not None:
            assert stats["error_games"] == stats["cap_games"] == 0
            for row in rollout.steps:
                for record in row:
                    assert record.transition_feat.dtype == np.float16
                    assert record.transition_feat.shape == (len(record.path_lengths), 28)
                    pick = record.selected_path_index
                    a = int(record.path_lengths[:pick].sum())
                    b = int(record.path_lengths[: pick + 1].sum())
                    np.testing.assert_array_equal(record.step_path, record.path_symbols[a:b])
        return rollout, stats

    def _update(model, reg_net, critic, optimizer, rollout, **kwargs):
        if saved is not None:
            for module, expected in (
                (model, saved["model"]),
                (reg_net, saved["reg_net"]),
                (critic, saved["critic"]),
            ):
                state = module.state_dict()
                torch.testing.assert_close({k: state[k] for k in expected}, expected, atol=0, rtol=0)
            assert saved["optimizer"]["state"]
            torch.testing.assert_close(optimizer.state_dict()["state"], saved["optimizer"]["state"], atol=0, rtol=0)
            new = saved["update"] == 1
            if new:
                assert not torch.count_nonzero(model.decoder.reranker.out.weight)
                torch.testing.assert_close(
                    model.decoder.reranker.state_dict(), reg_net.decoder.reranker.state_dict(), atol=0, rtol=0
                )
            groups = optimizer.param_groups
            assert groups[-1]["name"] == "reranker"
            assert groups[-1]["lr"] == (3 if new else 1) * groups[0]["lr"]
            assert kwargs["detach_z"] == new
        return update(model, reg_net, critic, optimizer, rollout, **kwargs)

    monkeypatch.setattr(train, "_collect_unroll", _collect)
    monkeypatch.setattr(train, "run_chunked_rnad_update", _update)
    base = [
        train.__file__,
        "--device",
        "cpu",
        "--pack",
        pack_path,
        "--decks",
        decks_dir,
        "--num-envs",
        "2",
        "--unroll-steps",
        "4",
        "--learner-chunk-steps",
        "2",
        "--disable-league",
    ]
    for u in range(1, 4):
        out = tmp_path / str(u)
        argv = [
            *base,
            "--out-dir",
            str(out),
            "--tier",
            "auto" if saved else "tiny",
            "--total-updates",
            str(u),
            "--profile-timing",
        ]
        if saved:
            argv.extend(
                [
                    "--resume",
                    str(tmp_path / str(u - 1) / "latest.pt"),
                    "--enable-transition",
                    "--reranker-detach-z-updates",
                    "1",
                    "--reranker-warmup-updates",
                    "1",
                ]
            )
        monkeypatch.setattr(sys, "argv", argv)
        train.main()
        saved = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        timer = json.loads((out / "profile-timing.jsonl").read_text(encoding="utf-8"))
        assert 0 < timer["learner_decoder_ms"] < timer["update_ms"]
        metrics = json.loads((out / "metrics.jsonl").read_text(encoding="utf-8"))
        assert metrics["trans_cov"] == coverage[-1]
        if u > 1:
            assert saved["feature_set"] == ["feat4", "trans28.v1"]
            assert saved["reranker_origin"] == 1
            assert saved["parent_sha256"] == train._sha256_file(tmp_path / "1/latest.pt")
            assert torch.count_nonzero(saved["model"]["decoder.reranker.out.weight"])

    # 模拟 M1* 旧完整断点。旧池字节刻意不可解码，误读退役字段会让测试失败。
    monkeypatch.setattr(train, "_collect_unroll", collect)
    monkeypatch.setattr(train, "run_chunked_rnad_update", update)
    legacy = tmp_path / "legacy.pt"
    saved["all_pass_aux"] = {"head": {"mlp.2.weight": torch.zeros(3, 16)}, "optimizer": {"state": {}}}
    saved["exploiter"] = {k: saved[k] for k in ("model", "reg_net", "critic", "optimizer")}
    saved["rank_pools"] = [b"obsolete pool"]
    torch.save(saved, legacy)

    resumed = tmp_path / "resumed"
    argv = [
        *base,
        "--tier",
        "auto",
        "--resume",
        str(legacy),
        "--enable-transition",
        "--out-dir",
        str(resumed),
        "--total-updates",
        "5",
        "--log-interval",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    train.main()
    summary = json.loads((resumed / "summary.json").read_text(encoding="utf-8"))
    assert summary["pub_vtrace_weight"] == 0.5 and summary["pub_value_smoothing"] == 0.03
    state = torch.load(resumed / "latest.pt", map_location="cpu", weights_only=True)
    assert state["update"] == 5 and {"all_pass_aux", "exploiter", "rank_pools"}.isdisjoint(state)
    for name in ("model", "critic"):
        assert all(t.isfinite().all() for t in state[name].values())
        assert any(not torch.equal(t, saved[name][k]) for k, t in state[name].items())
    rows = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["update"] for row in rows] == [4, 5]
    for row in rows:
        assert row["loss_v_pub"] == row["loss_v_pub_vtrace"] > 0
        assert all(np.isfinite(v) for v in row.values() if isinstance(v, float))
        assert row["error_games"] == row["cap_games"] == 0
