"""验证 Stage 2 活跃帧裁剪与公开价值监督的数学等价。"""

from copy import deepcopy

import numpy as np
import pytest
import torch

from tcg_ai.v4 import PrivilegedCritic
from tcg_ai.v4.training.reservoir import ValueReservoir, ValueSample
from tcg_ai.v4.training.stage2_runner import (
    RolloutBatch,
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
