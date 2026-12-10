"""Gate 0 训练数学门禁、纯净权重及实包脚本联调。"""

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from tcg_ai.v4 import PrivilegedCritic, adapt_batch
from tcg_ai.v4.checkpoint import load_v4_inference_safetensors, save_v4_inference_safetensors
from tcg_ai.v4.training import (
    ChainDiagnostics,
    ValueReservoir,
    compute_v4_bc_loss,
    compute_v4_rnad_loss,
    critical_frames,
    decision_vtrace,
    sample_chain_action,
)
from tcg_ai.v4.training.trajectory import Decision, merge_observations, pack_paths, private_inputs, replay

_STOP = [0, 0, 0, 0]
_PASS = [0, 1, 0, 0]
_PLAY = [0, 5, 0, 0]
_LEFT, _RIGHT = [1, 5, 0, 71], [1, 6, 0, 71]


def _pool(**kwargs):
    pool = ValueReservoir(tau=0.35, seed=87, **kwargs)
    pool.add_game("a", [0, 1, 2, 3], outcomes=[1, 0, 1, 1], predictions=[0.9, 0.1, 0.9, 0.2], critical=[0, 0, 1, 1])
    pool.add_game("b", [4, 5], outcomes=[0, 1], predictions=[0.2, 0.5], critical=[0, 0], game_weight=3)
    return pool


def test_sampling_density_and_overlap():
    """穷举等概率抽样结果，校正后的 BCE 期望严格等于整局目标分布"""
    pool = _pool()
    assert pool.counts.tolist() == [3, 1, 2] and pool.overlap_count == 1
    p = np.array([1 / 16] * 4 + [3 / 8] * 2)
    q = np.array([1 / 9, 1 / 9, 1 / 3, 1 / 6, 1 / 9, 1 / 6])
    logits = torch.tensor([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float64)
    labels = torch.tensor([1, 0, 1, 1, 0, 1], dtype=torch.float64)
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none").numpy()
    outcomes = {}
    for _ in range(128):
        sample = pool.sample(3)
        indices = sample.records
        assert len(set(indices)) == 3
        assert sample.strata.tolist() == [0, 1, 2]
        np.testing.assert_allclose(sample.p_target, p[indices])
        np.testing.assert_allclose(sample.q_sampler, q[indices])
        np.testing.assert_allclose(sample.weights, p[indices] / q[indices])
        assert 1 <= sample.ess <= 3 and sample.max_weight == sample.weights.max()
        outcomes[tuple(indices)] = np.mean(sample.weights * bce[indices])
    assert len(outcomes) == 6
    assert np.mean(list(outcomes.values())) == pytest.approx(p @ bce, abs=1e-12)
    assert abs(q @ bce - p @ bce) > 0.1
    with pytest.raises(ValueError, match="duplicate"):
        pool.add_game("a", [0], outcomes=[1], predictions=[1], critical=[False])


def test_reservoir_inclusion_quota_and_public_strata(packed_world):
    """同时核对替换概率、非整数配额、饱和层和公开分层触发条件"""
    obs = [packed_world() for _ in range(4)]
    for o in obs:
        o["global_player"][:, 4] = 0
        o["global"][:, 6] = 0
    obs[1]["global_player"][1, 4] = 1
    obs[2]["global"][0, 6] = 1
    obs[3]["global"][0, 18] = 1
    assert critical_frames(merge_observations(obs)).tolist() == [False, True, True, True]
    bounded = _pool(capacity_per_stratum=1)
    for _ in range(12):
        sample = bounded.sample(2)
        assert len(set(sample.records)) == 2
        np.testing.assert_allclose(sample.q_sampler, 1 / (3 * bounded.counts[sample.strata]))
    sample = _pool(mixture=(1, 12, 1)).sample(5)
    assert np.bincount(sample.strata).tolist() == [2, 1, 2]
    np.testing.assert_allclose(sample.q_sampler, np.array([2 / 15, 2 / 15, 1 / 5, 1 / 5, 1 / 5]))


def test_chain_behavior_joint_probability_and_ess():
    """同一 Play 下两个目标分别获得探索质量，校验全路径概率与未截断 ESS"""
    paths = [[_PASS, _STOP], [_PLAY, _LEFT, _STOP], [_PLAY, _RIGHT, _STOP]]
    pi = torch.tensor([0.7, 0.2, 0.1], dtype=torch.float64)
    mu = np.array([0.42, 0.32, 0.26])
    rng = torch.Generator().manual_seed(10)
    diagnostics = ChainDiagnostics()
    ratios = []
    seen = set()
    for _ in range(64):
        choice = sample_chain_action(pi.log(), paths, is_chain_window=True, epsilon_chain=0.4, generator=rng)
        i = choice.index
        assert choice.path == paths[i] and choice.eligible
        assert choice.non_pass == (i != 0)
        assert np.exp(choice.behavior_logp) == pytest.approx(mu[i], abs=1e-12)
        if i:
            assert choice.behavior_logp == pytest.approx(np.log(mu[1:].sum()) + np.log(mu[i] / mu[1:].sum()))
        seen.add(i)
        ratios.append(pi[i].item() / mu[i])
        diagnostics.record(choice)
    assert len(seen) == 3
    plain = sample_chain_action(pi.log(), paths, is_chain_window=False, generator=rng)
    assert plain.behavior_logp == pytest.approx(pi[plain.index].log().item()) and plain.ratio == 1
    diagnostics.record(plain)
    metrics = diagnostics.metrics()
    assert metrics["chain_window_rate"] == 64 / 65 and metrics["chain_eligible_rate"] == 1
    assert metrics["chain_ess"] == pytest.approx(sum(ratios) ** 2 / np.dot(ratios, ratios))
    assert metrics["chain_non_pass_rate"] == sum(x < 1 for x in ratios) / 64
    forced = sample_chain_action(torch.zeros(1), paths[:1], is_chain_window=True)
    assert not forced.eligible and forced.behavior_logp == 0
    with pytest.raises(ValueError, match="exhaustive"):
        sample_chain_action(pi[:2].log(), paths[:2], is_chain_window=True)


def test_vtrace_alternating_same_seat_terminal_and_bootstrap():
    """手算完整决策比率，覆盖同席、换席、终局断开、轨迹尾自举与独立跟踪上界"""
    log_pi = torch.tensor([0.2, 0.5, 0.6, 1.0]).log().requires_grad_()
    vs, adv = decision_vtrace(
        log_pi,
        torch.tensor([0.4, 0.25, 0.6, 1.0]).log(),
        torch.tensor([0.1, 0.2, 1.0, 0.3]),
        torch.tensor([0.2, 0.4, -0.1, 0.1]),
        torch.tensor([False, False, True, False]),
        torch.tensor([0, 0, 1, 0]),
        c_bar=0.5,
        bootstrap=0.4,
    )
    torch.testing.assert_close(vs, torch.tensor([0.025, -0.25, 1.0, 0.7]))
    torch.testing.assert_close(adv, torch.tensor([-0.175, -1.2, 1.1, 0.6]))
    assert not vs.requires_grad and not adv.requires_grad


def test_bc_soft_targets_and_hard_label(make_model, packed_world):
    """单标签与软教师交叉熵均按完整动作求和，拒绝未归一的教师"""
    model = make_model(16)
    batch = adapt_batch(packed_world())
    paths = pack_paths([[_PASS, _STOP], [_PLAY, _LEFT, _STOP]])
    masks = pack_paths([[_PASS, _PLAY], [_STOP], [_PASS, _PLAY], [_LEFT, _RIGHT], [_STOP]])
    args = (paths, np.array([0, 2]), masks)
    probs = torch.tensor([0.3, 0.7])
    soft = compute_v4_bc_loss(model, batch, *args, outcomes=[1.0], teacher_probs=probs)
    scores = model.decoder.score_sequences(model.encode(batch), *args)
    torch.testing.assert_close(soft.loss_policy, -(probs * scores.log_pi).sum())
    hard = compute_v4_bc_loss(
        model,
        batch,
        pack_paths([[_PASS, _STOP]]),
        np.array([0, 1]),
        pack_paths([[_PASS, _PLAY], [_STOP]]),
        outcomes=[1.0],
    )
    torch.testing.assert_close(hard.loss_policy, -scores.log_pi[0])
    with pytest.raises(ValueError, match="normalized"):
        compute_v4_bc_loss(model, batch, *args, outcomes=[1.0], teacher_probs=probs / 2)
    soft.loss.backward()
    assert model.decoder.action_query.weight.grad.abs().max() > 0
    assert model.encoder.value_head.q_val.grad.abs().max() > 0


@pytest.mark.parametrize("mode", ["vtrace_pg", "neurd"])
def test_rnad_policy_and_critic_isolation(mode, make_model, packed_world):
    """两种更新均覆盖冻结对手、独立分层批、可学习策略和特权网络零梯度隔离"""
    model = make_model(16)
    reg = deepcopy(model).eval().requires_grad_(False)
    with torch.no_grad():
        reg.decoder.action_query.weight.mul_(0.5)
    critic = PrivilegedCritic(model.config)
    with torch.no_grad():
        critic.delta[-1].weight.fill_(0.02)
    masks = pack_paths([[_PASS, _PLAY], [_LEFT, _RIGHT], [_STOP]])
    records = [
        Decision(packed_world(), [_PLAY, p, _STOP], masks, np.array([[2, 1, 0, 0], [3, 2, 1, 1]]))
        for p in (_LEFT, _RIGHT, _LEFT)
    ]
    batch, *paths = replay(records, "cpu")
    values = adapt_batch(packed_world())
    own = model.encode(values).v_pub_logit
    expected_bce = F.binary_cross_entropy_with_logits(own, torch.ones_like(own)) * 1.75
    with torch.no_grad():
        behavior = model.decoder.score_sequences(model.encode(batch), *paths).log_pi
        behavior[0] -= 0.25
        behavior[1] -= 10.0  # 对手比率应固定为一，不污染学习席诊断。
    result = compute_v4_rnad_loss(
        model,
        reg,
        critic,
        batch,
        *paths,
        **private_inputs(records, "cpu"),
        behavior_logp=behavior,
        rewards=[0.0, 0.0, 1.0],
        done=[False, False, True],
        policy_mask=[True, False, True],
        value_batch=values,
        value_targets=[1.0],
        value_weights=[1.75],
        policy_mode=mode,
    )
    torch.testing.assert_close(result.loss_v_pub, expected_bce)
    result.loss_v_priv.backward(retain_graph=True)
    assert all(p.grad is None or p.grad.count_nonzero() == 0 for p in model.parameters())
    assert critic.private_proj.weight.grad.abs().max() > 0
    critic.zero_grad(set_to_none=True)
    result.loss.backward()
    assert all(p.grad is None for p in reg.parameters())
    assert critic.delta[-1].weight.grad.abs().max() > 0
    assert model.decoder.action_query.weight.grad.abs().max() > 0
    metrics = result.metrics
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["vtrace_clip_rate"] == pytest.approx(0.5)
    assert 1 < metrics["ess"] <= 2 and metrics["kl_to_reg"] > 0
    assert metrics["policy_grad_norm"] > 0 and metrics["value_grad_norm"] > 0
    assert -1 <= metrics["policy_value_grad_cosine"] <= 1
    fast = compute_v4_rnad_loss(
        model,
        reg,
        critic,
        batch,
        *paths,
        **private_inputs(records, "cpu"),
        behavior_logp=behavior,
        rewards=[0.0, 0.0, 1.0],
        done=[False, False, True],
        policy_mask=[True, False, True],
        value_batch=values,
        value_targets=[1.0],
        value_weights=[1.75],
        policy_mode=mode,
        measure_grad_metrics=False,
    )
    torch.testing.assert_close(fast.loss, result.loss, rtol=0, atol=0)
    assert "policy_grad_norm" not in fast.metrics and "grad_cosine" not in fast.metrics
    print(f"RNAD_GATE {mode} metrics={metrics}")


def test_public_checkpoint_is_strict_and_atomic(make_model, tmp_path):
    """纯净权重只允许完整公开参数，错误 ABI、底座、配置及多余或缺失键均拒载"""
    hashes = dict(card_ids_sha256="a" * 64, embedding_sha256="b" * 64)
    source, target = make_model(16), make_model(16, seed=3)
    source.critic = PrivilegedCritic(source.config)
    path = tmp_path / "public.safetensors"
    save_v4_inference_safetensors(path, source, **hashes)
    with safe_open(str(path), framework="pt") as f:
        metadata = f.metadata()
        keys = set(f.keys())
    assert metadata["feat_abi_version"] == "feat4"
    assert json.loads(metadata["model_config_json"])["d_model"] == 256
    assert not any("critic" in k or "card_table" in k or "private" in k for k in keys)
    assert keys == set(dict(target.named_parameters()))
    assert load_v4_inference_safetensors(path, target, **hashes) is target
    for key, param in target.named_parameters():
        assert torch.equal(param, source.get_parameter(key))
    assert target.encoder.tokens.verb_embedding is target.decoder.verb_embedding
    with pytest.raises(ValueError, match="card_ids_sha256"):
        load_v4_inference_safetensors(path, target, **dict(hashes, card_ids_sha256="c" * 64))
    with pytest.raises(ValueError, match="embedding_sha256"):
        load_v4_inference_safetensors(path, target, **dict(hashes, embedding_sha256="c" * 64))
    target.encoder.tokens.card_table[2, 0] += 1
    with pytest.raises(ValueError, match="card_table_sha256"):
        load_v4_inference_safetensors(path, target, **hashes)
    target.encoder.tokens.card_table[2, 0] -= 1
    tensors = load_file(path)
    with torch.no_grad():
        target.decoder.start.add_(1)
    before = target.decoder.start.clone()
    bad_files = [
        (dict(metadata, feat_abi_version="feat3"), {}),
        ({}, {}),
        (dict(metadata, model_config_json="{}"), {}),
        (metadata, {**tensors, "critic.delta": torch.zeros(1)}),
        (metadata, {k: v for k, v in tensors.items() if k != "decoder.start"}),
        (metadata, {**tensors, "encoder.value_head.q_val": torch.zeros(1)}),
    ]
    for i, (meta, state) in enumerate(bad_files):
        # 新建独立文件，避免覆盖仍由原始映射张量引用的权重文件。
        invalid = tmp_path / f"invalid_{i}.safetensors"
        save_file(state or {"probe": torch.zeros(1)}, invalid, metadata=meta)
        with pytest.raises(ValueError, match="ABI|metadata|parameter"):
            load_v4_inference_safetensors(invalid, target, **hashes)
        assert torch.equal(target.decoder.start, before)


def test_training_helpers_are_opt_in_and_read_only(ext, pack_path, decks_dir):
    """双槽实包检查开局与正式请求的特权隔离、教师可重放性和公开表逐字节一致"""
    closed = ext.Feat4EnvPool(pack_path, decks_dir, 2)
    training = ext.Feat4EnvPool(pack_path, decks_dir, 2, enable_privileged=True)
    games = [(0, 1, 3000), (3, 4, 3001)]
    for pool in (closed, training):
        pool.reset(games)
    with pytest.raises(ValueError, match="disabled"):
        closed.observe_privileged()
    for step in range(8):
        public = closed.observe()
        truth = training.observe_privileged(top_k=2)
        assert truth["slot_ids"].tolist() == public["slot_ids"].tolist() == [0, 1]
        assert truth["offsets"].tolist()[0] == 0 and truth["offsets"][-1] == len(truth["cards"])
        for a, b in zip(truth["offsets"][:-1], truth["offsets"][1:], strict=True):
            cards = truth["cards"][a:b]
            assert np.all(cards[:, 0] < len(closed.card_ids))
            assert np.all(cards[cards[:, 1] < 2, 2] == 0)
            for side in (0, 1):
                assert cards[(cards[:, 1] == 2) & (cards[:, 2] == side), 3].tolist() == [0, 1]
        actions = training.tactical_actions(legacy=bool(step % 2))
        assert (
            actions
            == closed.tactical_actions(legacy=bool(step % 2))
            == training.tactical_actions(legacy=bool(step % 2))
        )
        actual = training.observe()
        assert set(actual) == set(public)
        for key, original in public.items():
            if isinstance(original, np.ndarray):
                assert actual[key].tobytes() == original.tobytes()
            else:
                assert original == actual[key]
        for slot, path in actions:
            kind, values = closed.decode(slot, path)
            assert closed.encode(slot, kind, values) == path
        assert closed.step(actions) == training.step(actions)


def test_real_v136_four_clis(tmp_path, pack_path, decks_dir):
    """以真实进程从实包采集到推理重载、自博弈、联合确定化及两种教师完整对局"""
    scripts = Path(__file__).resolve().parents[2] / "scripts/v4"

    def run(name, output, *extra):
        command = [
            sys.executable,
            "-B",
            "-W",
            "error::UserWarning",
            str(scripts / (name + ".py")),
            "--smoke",
            "--pack",
            pack_path,
            "--decks",
            decks_dir,
            "--out-dir",
            str(tmp_path),
            *extra,
        ]
        subprocess.run(command, check=True, timeout=360)
        return json.loads((tmp_path / output).read_text(encoding="utf-8"))

    bc = run("train_v4_bc", "bc.json")
    assert bc["bitwise_reload"] and bc["frames"] > 2 and bc["steps"] >= 2
    checkpoint = str(tmp_path / "bc.safetensors")
    rnad = run("train_v4_rnad", "rnad_vtrace_pg.json", "--checkpoint", checkpoint)
    assert rnad["snapshots"] >= 2 and rnad["history"][-1]["historical_opponent"]
    assert Path(rnad["checkpoint"]).is_file()
    for key in ("kl_to_reg", "vtrace_clip_rate", "ess", "grad_cosine", "z_loss", "value_ess", "max_weight"):
        assert np.isfinite(rnad["metrics"][key])
    belief = run("train_v4_belief_smoke", "belief.json")
    assert belief["prior"] == pytest.approx([0.25, 0.25, 0.5], abs=1e-12)
    assert belief["worlds_validated"] == belief["sampled_worlds"] == 2 and belief["prior_error"] < 1e-10
    assert np.all(np.array(belief["loss_history"][-1]) < belief["loss_history"][0])
    arena = run("eval_v4_arena", "arena.json", "--checkpoint", checkpoint)
    assert arena["options"]["quiescence_depth"] > 0
    assert {(r["mode"], r["teacher"]) for r in arena["results"]} == {
        (m, t) for m in ("mcts", "policy") for t in ("tactical", "legacy_tactical")
    }
    for row in arena["results"]:
        assert row["engine_errors"] == 0 and row["games"] > 0
        assert row["timeout_rate"] == row["timeout_count"] / row["requests"]
        if row["mode"] == "mcts":
            assert 0 < row["searchable_requests"] == row["requests"] - row["forced_count"]
            assert row["full_sims_count"] <= row["search_calls"]
            assert row["p99_us"] >= row["p95_us"] > 0
            assert row["full_sims_rate"] == row["full_sims_count"] / row["searchable_requests"]
            assert row["timing_totals"]["network_us"] > 0
