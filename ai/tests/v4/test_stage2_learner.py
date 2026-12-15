"""验证 Stage 2 活跃帧裁剪与公开价值监督的数学等价。"""

from copy import deepcopy

import numpy as np
import pytest
import torch

from tcg_ai.v4 import PrivilegedCritic
from tcg_ai.v4.training.reservoir import ValueReservoir, ValueSample
from tcg_ai.v4.training.stage2_runner import (
    RolloutBatch,
    decision_vtrace_batch,
    pack_records_world_and_actions,
    run_chunked_rnad_update,
    split_obs_to_frame_records,
)

_CPU = torch.device("cpu")


@pytest.fixture
def mixed_rollout(packed_world):
    """构造含部分活跃、全禁用和全活跃块的决策轨迹"""
    steps = []
    for t, lengths in enumerate(((269, 291), (15, 71), (69, 18))):
        row = []
        for b, length in enumerate(lengths):
            symbols = np.array([[2, 1 + b, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            legal = np.array([[2, 1, 0, 0], [2, 2, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            obs = packed_world(length, request=t * 2 + b, viewer=b)
            if t == b == 0:
                obs["ordered_targets"] = np.array([[0, 4, 1, 2, 258]], dtype=np.int64)
                matrix = obs["rel_bitmask_u16"].reshape(length, length)
                matrix[4, 258], matrix[258, 4] = 64, 128
            row.extend(split_obs_to_frame_records(obs, [symbols], [(legal, np.array([2, 1], dtype=np.uint64))]))
        steps.append(row)
    no_private_cards = np.empty((0, 4), dtype=np.uint64)
    return RolloutBatch(
        steps=steps,
        privileged=[[no_private_cards, no_private_cards] for _ in steps],
        behavior_logp=np.full((3, 2), -0.69, dtype=np.float32),
        rewards=np.array([[0, 0], [0, 0], [1, -1]], dtype=np.float32),
        done=np.array([[False, False], [False, True], [True, True]]),
        actors=np.tile([0, 1], (3, 1)),
        policy_mask=np.array([[True, False], [False, True], [True, True]]),
        valid_mask=np.array([[True, True], [True, False], [True, True]]),
        next_records=[None, None],
        next_privileged=[None, None],
        next_actors=np.zeros(2, dtype=np.int64),
        next_valid=np.zeros(2, dtype=bool),
    )


def test_stage2_reference_networks_score_only_active_frames(mixed_rollout, make_model, monkeypatch):
    """对比真实更新器中的 reg、BC 逐行得分和完整批次得分"""
    model, reg_net, bc_net = (make_model(16, seed=seed) for seed in (3, 5, 7))
    critic = PrivilegedCritic(model.config)
    optimizer = torch.optim.SGD([*model.parameters(), *critic.parameters()], lr=0.01)
    observed = {}
    for net in (reg_net.eval(), bc_net.eval()):
        full_scores = []
        full_score_fn = net.decoder._scores
        with torch.no_grad():
            for row in mixed_rollout.steps:
                batch, actions = pack_records_world_and_actions(row, device=_CPU, config=model.config)
                world = net.encode(batch)
                logits = net.decoder(world.h, world.valid, None, actions.targets)
                full_scores.append(full_score_fn(logits, actions, len(world.h)).log_pi)
        got = []
        monkeypatch.setattr(net.decoder, "_scores", _capture_scores(full_score_fn, got))
        observed[net] = (torch.stack(full_scores), got)

    run_chunked_rnad_update(
        model,
        reg_net,
        critic,
        optimizer,
        mixed_rollout,
        device=_CPU,
        chunk_steps=1,
        bc_ref_net=bc_net,
        bc_kl_weight=0.05,
    )
    active = mixed_rollout.policy_mask & mixed_rollout.valid_mask
    for full, got in observed.values():
        assert [len(scores) for scores in got] == [1, 2]
        torch.testing.assert_close(torch.cat(got), full[active], atol=1e-6, rtol=1e-6)


def _capture_scores(score_fn, out):
    def capture(*args):
        scores = score_fn(*args)
        out.append(scores.log_pi.detach())
        return scores

    return capture


def test_stage2_public_value_weight_smoothing_and_interval(mixed_rollout, make_model):
    """公开价值的平滑、权重与按绝对步号抽样应与公式一致"""
    initial = make_model(16)
    initial_critic = PrivilegedCritic(initial.config)
    reg_net = deepcopy(initial).requires_grad_(False).eval()
    records = mixed_rollout.steps[0]
    targets = np.array([1.0, 0.0], dtype=np.float32)
    weights = np.array([0.6, 1.2], dtype=np.float32)
    sample = ValueSample(records, targets, np.zeros(2), np.full(2, 0.5), np.full(2, 0.5), weights)

    def run(**options):
        model = deepcopy(initial)
        critic = deepcopy(initial_critic)
        optimizer = torch.optim.SGD([*model.parameters(), *critic.parameters()], lr=0.01)
        # 所有更新从相同参数、种子和 card_id_dropout 实例出发。
        torch.manual_seed(15)
        return run_chunked_rnad_update(
            model, reg_net, critic, optimizer, mixed_rollout, device=_CPU, value_sample=sample, **options
        )

    smoothed_targets = targets * 0.8 + 0.1
    baseline = run(pub_value_weight=0.0)
    skipped = run(pub_value_interval=2, update=1)
    normal = run(pub_value_interval=2, update=2, pub_value_smoothing=0.2, pub_value_weight=1.0)
    weighted = run(pub_value_interval=2, update=2, pub_value_smoothing=0.2, pub_value_weight=0.4)
    np.testing.assert_array_equal(sample.targets, [1.0, 0.0])
    assert skipped == baseline and skipped["loss_v_pub"] == 0.0 and skipped["value_ess"] == 0.0
    assert weighted["loss_total"] == pytest.approx(baseline["loss_total"] + 0.4 * normal["loss_v_pub"], abs=1e-7)
    assert weighted["loss_v_pub"] == normal["loss_v_pub"]

    # 用预先平滑的标签走缺省损失，与运行时平滑给出同一数值。
    sample.targets[:] = smoothed_targets
    preprocessed = run()
    assert normal["loss_v_pub"] == pytest.approx(preprocessed["loss_v_pub"], abs=1e-7)


def test_stage2_onpolicy_vtrace_and_fifo_reservoir(mixed_rollout, make_model):
    """验证同流公开 V-trace 分块等价、critic_warmup 零漂移及 FIFO 蓄水池滚动淘汰无冻结"""
    initial = make_model(16)
    initial_critic = PrivilegedCritic(initial.config)
    reg_net = deepcopy(initial).requires_grad_(False).eval()

    def run_mode(chunk_steps: int, **kwargs):
        model = deepcopy(initial)
        critic = deepcopy(initial_critic)
        opt = torch.optim.SGD([*model.parameters(), *critic.parameters()], lr=0.01)
        torch.manual_seed(23)
        out = run_chunked_rnad_update(
            model, reg_net, critic, opt, mixed_rollout, device=_CPU, chunk_steps=chunk_steps, **kwargs
        )
        return model, out

    m_full, out_full = run_mode(3, pub_value_mode="onpolicy_vtrace", pub_vtrace_weight=0.5, pub_value_smoothing=0.04)
    m_chunk, out_chunk = run_mode(1, pub_value_mode="onpolicy_vtrace", pub_vtrace_weight=0.5, pub_value_smoothing=0.04)
    assert out_full["loss_v_pub_vtrace"] > 0.0 and out_full["loss_v_pub_reservoir"] == 0.0
    assert out_chunk["loss_total"] == pytest.approx(out_full["loss_total"], abs=1e-5)
    for p1, p2 in zip(m_full.parameters(), m_chunk.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)

    # FIFO 环形淘汰：写满后每次新局 100% 淘汰最旧帧，绝不冻死，且抽样权重均值保持无偏。
    fifo = ValueReservoir(tau=0.35, seed=9, capacity_per_stratum=4, eviction="fifo")
    for gid in range(20):
        fifo.add_game(
            gid, [f"g{gid}_0", f"g{gid}_1"], outcomes=[1.0, 0.0], predictions=[0.5, 0.5], critical=[False, True]
        )
    sample = fifo.sample(8)
    assert all(int(rec.split("_")[0][1:]) >= 16 for rec in sample.records)
    assert float(sample.weights.mean()) == pytest.approx(1.0, abs=1e-6)

    # hybrid 模式同时合并同流 V-trace 与 FIFO 蓄水池公开监督。
    records = mixed_rollout.steps[0]
    val_s = ValueSample(
        records, np.array([1.0, 0.0], dtype=np.float32), np.zeros(2), np.full(2, 0.5), np.full(2, 0.5), np.ones(2)
    )
    _, out_hyb = run_mode(1, pub_value_mode="hybrid", pub_vtrace_weight=0.5, pub_value_weight=0.25, value_sample=val_s)
    assert out_hyb["loss_v_pub_vtrace"] > 0.0 and out_hyb["loss_v_pub_reservoir"] > 0.0
    assert out_hyb["loss_v_pub"] == pytest.approx(
        out_hyb["loss_v_pub_vtrace"] + out_hyb["loss_v_pub_reservoir"], abs=1e-6
    )


def test_stage2_rnad_numerical_guardrails_and_entropy_bonus(mixed_rollout, make_model):
    """验证 V-trace 目标截断、log_ratio/优势截断、安全 KL 估计与熵正则的分块等价性"""
    # 1) decision_vtrace_batch 启用 value_clip 时应把极端虚拟奖励冲击严格截断在 [-1.5, 1.5]。
    log_pi = torch.zeros((3, 2), dtype=torch.float32)
    rewards = torch.tensor([[-25.0, 25.0], [0.0, 0.0], [1.0, -1.0]], dtype=torch.float32)
    values = torch.zeros((3, 2), dtype=torch.float32)
    done = torch.tensor([[False, False], [False, False], [True, True]])
    actors = torch.zeros((3, 2), dtype=torch.long)
    boot = torch.zeros(2, dtype=torch.float32)
    boot_actors = torch.zeros(2, dtype=torch.long)

    vs_raw, _ = decision_vtrace_batch(
        log_pi, log_pi, rewards, values, done, actors, bootstrap=boot, bootstrap_actors=boot_actors
    )
    vs_clipped, _ = decision_vtrace_batch(
        log_pi, log_pi, rewards, values, done, actors, bootstrap=boot, bootstrap_actors=boot_actors, value_clip=1.5
    )
    assert float(vs_raw.abs().max()) > 20.0
    assert float(vs_clipped.abs().max()) <= 1.5 + 1e-6

    # 2) 构造极端偏离的 reg_net（模拟 u14000 级 Logit 反转），验证四道护栏截断并压制梯度尖峰。
    # mixed_rollout 首步为整数符号 [2, 1+b]，通过 amount 末层偏置反转制造 >20 的对数概率差。
    initial = make_model(16, seed=31)
    initial_critic = PrivilegedCritic(initial.config)
    with torch.no_grad():
        initial.decoder.amount[-1].bias.zero_()
        initial.decoder.amount[-1].bias[1] = 15.0
        initial.decoder.amount[-1].bias[2] = -15.0
    extreme_reg = deepcopy(initial).requires_grad_(False).eval()
    with torch.no_grad():
        extreme_reg.decoder.amount[-1].bias.neg_()

    def run_variant(reg_model=extreme_reg, **kwargs):
        model = deepcopy(initial)
        critic = deepcopy(initial_critic)
        opt = torch.optim.SGD([*model.parameters(), *critic.parameters()], lr=0.01)
        torch.manual_seed(41)
        out = run_chunked_rnad_update(model, reg_model, critic, opt, mixed_rollout, device=_CPU, **kwargs)
        return model, out

    _, out_unguarded = run_variant(
        chunk_steps=1, log_ratio_clip=0.0, vtrace_value_clip=0.0, adv_clip=0.0, entropy_coef=0.0, grad_clip=100.0
    )
    _, out_guarded = run_variant(
        chunk_steps=1, log_ratio_clip=5.0, vtrace_value_clip=1.5, adv_clip=2.0, entropy_coef=0.0, grad_clip=100.0
    )
    assert out_guarded["log_ratio_clip_rate"] > 0.0
    assert np.isfinite(out_guarded["kl_to_reg"]) and out_guarded["kl_to_reg"] < 200.0
    assert out_guarded["loss_v_priv"] < out_unguarded["loss_v_priv"]
    assert out_guarded["pre_clip_grad_norm"] < out_unguarded["pre_clip_grad_norm"]

    # 3) 熵正则必须满足分块反传与整批反传完全等价，且 critic_warmup 期间公开网参数零漂移。
    healthy_reg = deepcopy(initial).requires_grad_(False).eval()
    m_full, out_full = run_variant(reg_model=healthy_reg, chunk_steps=3, entropy_coef=0.05)
    m_chunk, out_chunk = run_variant(reg_model=healthy_reg, chunk_steps=1, entropy_coef=0.05)
    assert out_chunk["loss_total"] == pytest.approx(out_full["loss_total"], abs=1e-5)
    for p1, p2 in zip(m_full.parameters(), m_chunk.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)

    m_warm = deepcopy(initial)
    c_warm = deepcopy(initial_critic)
    opt_warm = torch.optim.SGD([*m_warm.parameters(), *c_warm.parameters()], lr=0.01)
    before = {k: p.detach().clone() for k, p in m_warm.named_parameters()}
    out_warm = run_chunked_rnad_update(
        m_warm,
        healthy_reg,
        c_warm,
        opt_warm,
        mixed_rollout,
        device=_CPU,
        chunk_steps=1,
        entropy_coef=0.05,
        critic_warmup=True,
    )
    for k, p in m_warm.named_parameters():
        assert torch.equal(p, before[k])
    assert out_warm["loss_total"] == pytest.approx(out_warm["loss_v_priv"], abs=1e-6)


def test_stage2_negative_advantage_floor_and_phase2_card_dropout_consistency(mixed_rollout, make_model):
    """验证负优势平滑概率下界在极端低概率下有界止爆，且 Phase 2 默认关闭 card_id_dropout 与 Phase 1 一致"""
    # 1) 构造极端低概率动作（log_p_t ≈ -25）叠加极端负优势（adv = -2.0）：
    #    未加下界时 loss_policy 深跌至负两位数且梯度继续把 logit 推向 ±cap；
    #    启用 neg_prob_floor=0.01 时 loss_policy 严格有下界且负优势梯度衰减至接近 0。
    initial = make_model(16, seed=53)
    initial_critic = PrivilegedCritic(initial.config)
    with torch.no_grad():
        initial.decoder.amount[-1].bias.zero_()
        initial.decoder.amount[-1].bias[1] = -14.0
        initial.decoder.amount[-1].bias[2] = 14.0
    reg_net = deepcopy(initial).requires_grad_(False).eval()

    # 选动作 b=0 的目标为符号 1（概率 ~exp(-25)），并构造确定性负奖励触发 adv_pg = -2.0。
    neg_rollout = RolloutBatch(
        steps=mixed_rollout.steps,
        privileged=mixed_rollout.privileged,
        behavior_logp=np.full((3, 2), -25.0, dtype=np.float32),
        rewards=np.full((3, 2), -5.0, dtype=np.float32),
        done=np.array([[False, False], [False, True], [True, True]]),
        actors=np.zeros((3, 2), dtype=np.int64),
        policy_mask=np.array([[True, False], [False, False], [True, False]]),
        valid_mask=np.array([[True, True], [True, False], [True, True]]),
        next_records=[None, None],
        next_privileged=[None, None],
        next_actors=np.zeros(2, dtype=np.int64),
        next_valid=np.zeros(2, dtype=bool),
    )

    def run_neg(**kwargs):
        model = deepcopy(initial)
        critic = deepcopy(initial_critic)
        opt = torch.optim.SGD([*model.parameters(), *critic.parameters()], lr=0.01)
        out = run_chunked_rnad_update(
            model,
            reg_net,
            critic,
            opt,
            neg_rollout,
            device=_CPU,
            vtrace_value_clip=0.0,
            adv_clip=2.0,
            z_weight=0.0,
            logit_l2_weight=0.0,
            entropy_coef=0.0,
            pub_value_mode="reservoir",
            pub_vtrace_weight=0.0,
            pub_value_weight=0.0,
            grad_clip=100.0,
            **kwargs,
        )
        return model, out

    m_unbounded, out_unbounded = run_neg(chunk_steps=1, neg_prob_floor=0.0)
    m_floored_c1, out_floored_c1 = run_neg(chunk_steps=1, neg_prob_floor=0.01)
    m_floored_c3, out_floored_c3 = run_neg(chunk_steps=3, neg_prob_floor=0.01)

    # 未加下界时 loss_policy 深跌至 <-30，加下界后严格高于 adv_clip * log(0.01)（约 -9.21）。
    assert out_unbounded["loss_policy"] < -30.0
    assert out_floored_c1["loss_policy"] > 2.0 * float(np.log(0.01)) - 1e-4
    # 极端低概率负优势下，加下界后解码器参数几乎不被继续推向饱和。
    drift_unbounded = float(
        (m_unbounded.decoder.amount[-1].bias - initial.decoder.amount[-1].bias).detach().abs().max()
    )
    drift_floored = float((m_floored_c1.decoder.amount[-1].bias - initial.decoder.amount[-1].bias).detach().abs().max())
    assert drift_unbounded > 1e-3
    assert drift_floored < drift_unbounded * 1e-3
    # 分块反传与整批反传完全等价。
    assert out_floored_c1["loss_policy"] == pytest.approx(out_floored_c3["loss_policy"], abs=1e-6)
    for p1, p2 in zip(m_floored_c1.parameters(), m_floored_c3.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)

    # 2) 验证 Phase 2 默认关闭 card_id_dropout（不改 model.config ABI），跨随机种子完全确定性；
    #    显式开启 policy_card_id_dropout=True 时恢复随机丢弃。
    m_drop = make_model(16, seed=61)
    assert m_drop.config.card_id_dropout > 0.0
    # 模拟训练后非零的卡牌 ID 嵌入（初始值可能接近 0，无法观测 dropout 扰动）。
    with torch.no_grad():
        torch.manual_seed(67)
        m_drop.encoder.tokens.card_id_embedding.weight.normal_(0.0, 1.0)
    c_drop = PrivilegedCritic(m_drop.config)
    r_drop = deepcopy(m_drop).requires_grad_(False).eval()

    def run_seed(seed: int, *, policy_drop: bool):
        model = deepcopy(m_drop)
        critic = deepcopy(c_drop)
        opt = torch.optim.SGD([*model.parameters(), *critic.parameters()], lr=0.01)
        torch.manual_seed(seed)
        out = run_chunked_rnad_update(
            model,
            r_drop,
            critic,
            opt,
            mixed_rollout,
            device=_CPU,
            chunk_steps=1,
            policy_card_id_dropout=policy_drop,
        )
        return model, out

    m_det_a, out_det_a = run_seed(101, policy_drop=False)
    m_det_b, out_det_b = run_seed(202, policy_drop=False)
    assert m_det_a.training and not m_det_a.encoder.tokens.training
    assert m_det_a.config.card_id_dropout == m_drop.config.card_id_dropout
    assert out_det_a["loss_total"] == pytest.approx(out_det_b["loss_total"], abs=1e-7)
    for p1, p2 in zip(m_det_a.parameters(), m_det_b.parameters(), strict=True):
        torch.testing.assert_close(p1, p2, rtol=0.0, atol=0.0)

    _, out_sto_a = run_seed(101, policy_drop=True)
    _, out_sto_b = run_seed(202, policy_drop=True)
    assert out_sto_a["loss_total"] != pytest.approx(out_sto_b["loss_total"], abs=1e-6)
