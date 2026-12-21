"""验证 trans28.v1 在线回放、负优势平滑及旧完整断点增量恢复。"""

from __future__ import annotations

import gzip
import json
import pickle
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
from tcg_ai.v4.training.reservoir import compact_public_record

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

    def _vtrace(target, behavior, shaped, *args, **kwargs):
        torch.testing.assert_close(target[active], chosen, rtol=0, atol=2e-6)
        torch.testing.assert_close(shaped[active], -0.2 * (chosen - base), rtol=0, atol=2e-6)
        assert torch.equal(target[~active], behavior[~active])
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
    assert metrics["entropy"] == pytest.approx(torch.stack(entropies).mean().item(), abs=2e-6)
    assert metrics["delta_l2"] == pytest.approx(torch.cat(deltas).square().mean().item(), abs=2e-6)
    assert metrics["loss_policy"] == pytest.approx((0.8 * chosen.exp() + 0.2).log().mean().item(), abs=2e-6)


def test_full_resume_adds_only_reranker(tmp_path, pack_path, decks_dir, monkeypatch):
    """从真实采样的旧完整断点挂载重排头，复核两次恢复时的参数、动量和预热边界"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/v4"))
    train = import_module("train_v4_stage2_rnad")
    monkeypatch.setattr(train, "_build_config", lambda tier: _SMALL)
    collect, update = train._collect_unroll, train.run_chunked_rnad_update
    saved = None

    def _collect(*args, **kwargs):
        rollout, stats = collect(*args, **kwargs)
        if saved is None:
            kwargs["reservoir"].add_game(
                "seed", [rollout.steps[0][0]], outcomes=[1.0], predictions=[1.0], critical=[False]
            )
            # 注入一个已知的全让过样本，确保完整断点有非空的辅助头 AdamW 状态。
            kwargs["online_ap_pool"].add(
                game_id=100,
                obs=runner.merge_frame_records_to_obs([rollout.steps[0][0]]),
                status=1,
                opp_lethal=True,
                own_lethal=False,
                provably_lost_public=False,
                score_swing=0.0,
                own_score=6,
                opp_score=7,
            )
        else:
            assert stats["error_games"] == stats["cap_games"] == 0
            for row in rollout.steps:
                for record in row:
                    assert record.transition_feat.dtype == np.float16
                    assert record.transition_feat.shape == (len(record.path_lengths), 28)
                    pick = record.selected_path_index
                    a = int(record.path_lengths[:pick].sum())
                    b = int(record.path_lengths[: pick + 1].sum())
                    np.testing.assert_array_equal(record.step_path, record.path_symbols[a:b])
                    assert compact_public_record(record).transition_feat is None
        return rollout, stats

    def _update(model, reg_net, critic, optimizer, rollout, **kwargs):
        if saved is not None:
            for module, expected in (
                (model, saved["model"]),
                (reg_net, saved["reg_net"]),
                (critic, saved["critic"]),
                (kwargs["all_pass_head"], saved["all_pass_aux"]["head"]),
            ):
                state = module.state_dict()
                torch.testing.assert_close({k: state[k] for k in expected}, expected, atol=0, rtol=0)
            for opt, state in (
                (optimizer, saved["optimizer"]),
                (kwargs["all_pass_optimizer"], saved["all_pass_aux"]["optimizer"]),
            ):
                assert state["state"]
                torch.testing.assert_close(opt.state_dict()["state"], state["state"], atol=0, rtol=0)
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
            "--online-all-pass",
            "--all-pass-interval",
            "1",
            "--all-pass-aux-weight",
            "0.25",
            "--online-all-pass-min-ready",
            "1",
            "--all-pass-batch",
            "1",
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
        if u > 1:
            assert saved["feature_set"] == ["feat4", "trans28.v1"]
            assert saved["reranker_origin"] == 1
            assert saved["parent_sha256"] == train._sha256_file(tmp_path / "1/latest.pt")
            assert torch.count_nonzero(saved["model"]["decoder.reranker.out.weight"])

    # 同一 V7 断点在关闭监督后默认保留旧头，只有显式丢弃时才移除头与优化器。
    monkeypatch.setattr(train, "_collect_unroll", collect)
    monkeypatch.setattr(train, "run_chunked_rnad_update", update)
    resume = [*base, "--tier", "auto", "--resume", str(tmp_path / "3/latest.pt"), "--enable-transition"]
    _, _, old_reservoir, old_online = pickle.loads(gzip.decompress(saved["rank_pools"][0]))
    assert old_reservoir.active_mass() > 0 and old_online.total() > 0
    for name, flags in (("inherit", []), ("drop", ["--drop-all-pass-aux"])):
        out = tmp_path / name
        monkeypatch.setattr(sys, "argv", [*resume, "--out-dir", str(out), "--total-updates", "4", *flags])
        train.main()
        state = torch.load(out / "latest.pt", map_location="cpu", weights_only=True)
        if name == "inherit":
            torch.testing.assert_close(state["all_pass_aux"]["head"], saved["all_pass_aux"]["head"], atol=0, rtol=0)
            torch.testing.assert_close(
                state["all_pass_aux"]["optimizer"]["state"], saved["all_pass_aux"]["optimizer"]["state"], atol=0, rtol=0
            )
            continue
        assert "all_pass_aux" not in state
        _, _, reservoir, online = pickle.loads(gzip.decompress(state["rank_pools"][0]))
        assert online is None
        assert reservoir.active_mass() == old_reservoir.active_mass()
        np.testing.assert_array_equal(reservoir.counts, old_reservoir.counts)
        row = json.loads((out / "metrics.jsonl").read_text(encoding="utf-8"))
        assert "online_all_pass_counts" not in row
        assert row["loss_all_pass_aux"] == row["loss_all_pass_pub_lost"] == 0.0


@pytest.mark.parametrize("flags", [("--online-all-pass",), ("--all-pass-aux-weight", "0.25"), ("--v5-stage", "test")])
def test_drop_all_pass_conflicts(monkeypatch, capsys, flags):
    """拒绝同时丢弃全让过头与启用冲突的监督或接力选项"""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/v4"))
    train = import_module("train_v4_stage2_rnad")
    argv = [train.__file__, "--pack", "test.tcgpak", "--out-dir", "out", "--resume", "latest.pt"]
    monkeypatch.setattr(sys, "argv", [*argv, "--drop-all-pass-aux", *flags])
    with pytest.raises(SystemExit) as exc:
        train.parse_args()
    assert exc.value.code == 2
    assert "--drop-all-pass-aux" in capsys.readouterr().err.split("error:")[-1]
