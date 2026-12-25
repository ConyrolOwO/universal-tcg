"""公开价值 TD 终局平滑修复、无偏原奖特权头与独立价值残差裁剪回归测试。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from tcg_ai.common.feat4 import PrivilegedCritic, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.training.learner.stage2_runner import (
    RolloutBatch,
    run_chunked_rnad_update,
    split_obs_to_frame_records,
)

_CPU = torch.device("cpu")
_SMALL_RES_CFG = V4ModelConfig.tiny(
    d_model=32,
    d_ff=64,
    nhead=4,
    encoder_layers=1,
    decoder_layers=1,
    card_id_dropout=0.0,
    value_head_residual_dim=16,
)


def _make_record(packed_world, *, request: int, viewer: int = 0, length: int = 16):
    symbols = np.array([[2, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
    legal = np.array([[2, 1, 0, 0], [2, 2, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
    obs = packed_world(length, request=request, viewer=viewer)
    return split_obs_to_frame_records(obs, [symbols], [(legal, np.array([2, 1], dtype=np.uint64))])[0]


def _make_segment_rollout(
    packed_world,
    *,
    t_len: int,
    terminal: bool,
    reward_last: float = 1.0,
    actors_seq: list[int] | None = None,
    next_actor: int = 0,
    behavior_logp: float = 0.0,
) -> RolloutBatch:
    """构造单槽位 `[T, 1]` 轨迹片段，支持终局段与非终局引导段"""
    if actors_seq is None:
        actors_seq = [0] * t_len
    no_priv = np.empty((0, 4), dtype=np.uint64)
    steps = [[_make_record(packed_world, request=t + 1, viewer=actors_seq[t])] for t in range(t_len)]
    rewards = np.zeros((t_len, 1), dtype=np.float32)
    done = np.zeros((t_len, 1), dtype=np.bool_)
    if terminal:
        rewards[-1, 0] = reward_last
        done[-1, 0] = True
    next_rec = None if terminal else _make_record(packed_world, request=t_len + 10, viewer=next_actor)
    return RolloutBatch(
        steps=steps,
        privileged=[[no_priv] for _ in range(t_len)],
        behavior_logp=np.full((t_len, 1), behavior_logp, dtype=np.float32),
        rewards=rewards,
        done=done,
        actors=np.asarray(actors_seq, dtype=np.int64).reshape(t_len, 1),
        policy_mask=np.ones((t_len, 1), dtype=np.bool_),
        valid_mask=np.ones((t_len, 1), dtype=np.bool_),
        next_records=[next_rec],
        next_privileged=[None if terminal else no_priv],
        next_actors=np.asarray([next_actor], dtype=np.int64),
        next_valid=np.asarray([not terminal], dtype=np.bool_),
    )


def _make_multi_slot_rollout(packed_world) -> RolloutBatch:
    """构造含终局、非终局、无效槽与非空暗区卡表的 `[3, 2]` 测试轨迹"""
    steps = []
    for t, lengths in enumerate(((24, 28), (18, 20), (22, 16))):
        row = []
        for b, length in enumerate(lengths):
            symbols = np.array([[2, 1 + b, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            legal = np.array([[2, 1, 0, 0], [2, 2, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            obs = packed_world(length, request=t * 2 + b + 1, viewer=b)
            row.extend(split_obs_to_frame_records(obs, [symbols], [(legal, np.array([2, 1], dtype=np.uint64))]))
        steps.append(row)
    priv_a = np.array([[1, 0, 1, 0], [3, 1, 2, 0]], dtype=np.uint64)
    priv_b = np.array([[2, 0, 1, 1]], dtype=np.uint64)
    next_rec = _make_record(packed_world, request=99, viewer=1, length=18)
    return RolloutBatch(
        steps=steps,
        privileged=[[priv_a, priv_b] for _ in steps],
        behavior_logp=np.full((3, 2), -0.69, dtype=np.float32),
        rewards=np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
        done=np.array([[False, False], [False, False], [True, False]]),
        actors=np.tile([0, 1], (3, 1)),
        policy_mask=np.array([[True, False], [True, True], [True, True]]),
        valid_mask=np.array([[True, True], [True, True], [True, True]]),
        next_records=[None, next_rec],
        next_privileged=[None, priv_b],
        next_actors=np.array([0, 1], dtype=np.int64),
        next_valid=np.array([False, True], dtype=np.bool_),
    )


def _set_constant_v_pub(model: V4Model, prob: float) -> None:
    """将公开价值头置为常值输出 prob，隔离函数拟合噪声以精确校验 TD 不动点"""
    logit = float(np.log(prob / (1.0 - prob)))
    with torch.no_grad():
        model.encoder.value_head.mlp[-1].weight.zero_()
        model.encoder.value_head.mlp[-1].bias.fill_(logit)
        if model.encoder.value_head.residual is not None:
            model.encoder.value_head.residual.out.weight.zero_()
            model.encoder.value_head.residual.out.bias.zero_()


def _set_constant_onpolicy_logp(model: V4Model) -> float:
    """固定动作选择概率，便于构造严格 on-policy（rho = c = 1）的 TD 自举链"""
    with torch.no_grad():
        for module in model.decoder.modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.zero_()
                if module.bias is not None:
                    module.bias.zero_()
    # 在 2 个合法动作等概率时 log_pi = -log(2)，再经首步动词（仅 1 个合法动作）后总计 -log(2)。
    return float(-np.log(2.0))


def test_td_bootstrap_compounding_shrinkage_regression(packed_world, make_model, monkeypatch):
    """验证 100% 必胜多段 TD 自举链：修复前复合收缩至 ~0.76-0.86，修复后不动点精确守恒于 1 - smoothing/2"""
    smoothing = 0.03
    expected_fp = 1.0 - 0.5 * smoothing  # 0.985
    base_model = make_model(16, seed=101)
    beh_logp = _set_constant_onpolicy_logp(base_model)
    reg_net = deepcopy(base_model).requires_grad_(False).eval()
    critic = PrivilegedCritic(base_model.config)

    # 校验实际模型单步 on-policy logp，确保 rho = c = 1。
    probe_seg = _make_segment_rollout(packed_world, t_len=4, terminal=True, reward_last=1.0, behavior_logp=beh_logp)
    term_seg = probe_seg
    nonterm_seg = _make_segment_rollout(packed_world, t_len=4, terminal=False, behavior_logp=beh_logp)

    orig_bce = F.binary_cross_entropy_with_logits

    def propagate_chain(*, smooth_terminal_only: bool, hops: int) -> list[float]:
        """沿终局段向前回溯 hops 段 4 步 TD 自举，逐段记录 run_chunked_rnad_update 生成的公开价值目标"""
        captured: list[torch.Tensor] = []

        def spy_bce(input_t, target_t, *args, **kwargs):
            captured.append(target_t.detach().clone())
            return orig_bce(input_t, target_t, *args, **kwargs)

        monkeypatch.setattr(F, "binary_cross_entropy_with_logits", spy_bce)
        try:
            # 1) 终局段（hop 0）：从任意初值出发，on-policy 多步 V-trace 直接锚定终局奖励。
            m = deepcopy(base_model)
            _set_constant_v_pub(m, 0.5)
            c = deepcopy(critic)
            opt = torch.optim.SGD([*m.parameters(), *c.parameters()], lr=0.0)
            captured.clear()
            run_chunked_rnad_update(
                m,
                reg_net,
                c,
                opt,
                term_seg,
                device=_CPU,
                chunk_steps=4,
                pub_vtrace_weight=0.5,
                pub_value_smoothing=smoothing,
                smooth_terminal_only=smooth_terminal_only,
                step_optimizer=False,
            )
            seg_targets = torch.cat(captured)
            assert torch.allclose(seg_targets, torch.full_like(seg_targets, expected_fp), atol=1e-6)
            p_curr = float(seg_targets[0].item())
            history = [p_curr]

            # 2) 连续 hops 段非终局 TD 自举：每段以前一段首帧收敛后的胜率 p_curr 作为 bootstrap。
            for _ in range(hops):
                _set_constant_v_pub(m, p_curr)
                captured.clear()
                run_chunked_rnad_update(
                    m,
                    reg_net,
                    c,
                    opt,
                    nonterm_seg,
                    device=_CPU,
                    chunk_steps=4,
                    pub_vtrace_weight=0.5,
                    pub_value_smoothing=smoothing,
                    smooth_terminal_only=smooth_terminal_only,
                    step_optimizer=False,
                )
                seg_targets = torch.cat(captured)
                assert float((seg_targets - seg_targets[0]).abs().max()) < 1e-6
                p_curr = float(seg_targets[0].item())
                history.append(p_curr)
            return history
        finally:
            monkeypatch.setattr(F, "binary_cross_entropy_with_logits", orig_bce)

    # 先验证实测 logp 严格为 on-policy（对数比误差为 0），保证测试非近似。
    legacy_hist = propagate_chain(smooth_terminal_only=False, hops=20)
    fixed_hist = propagate_chain(smooth_terminal_only=True, hops=20)

    # 修复前（smooth_terminal_only=False）：每跳重复乘以 (1 - s) = 0.97，胜率向 0.5 指数衰减：
    # 10 跳后胜率收缩至 ~0.858，20 跳后收缩至 ~0.764（[-1, 1] 价值 5~9 跳即跌入 ~0.76-0.86）。
    for hop, prob in enumerate(legacy_hist):
        analytic = 0.5 + 0.5 * ((1.0 - smoothing) ** (hop + 1))
        assert prob == pytest.approx(analytic, abs=1e-5)
    assert 0.85 <= legacy_hist[10] <= 0.865
    assert 0.76 <= legacy_hist[20] <= 0.77
    assert 0.76 <= (2.0 * legacy_hist[8] - 1.0) <= 0.86

    # 修复后（smooth_terminal_only=True，默认行为）：跨 20 跳全程精确锁定于 1 - smoothing/2 = 0.985，零复合衰减。
    for hop, prob in enumerate(fixed_hist):
        assert prob == pytest.approx(expected_fp, abs=1e-6), f"hop {hop} drifted to {prob}"

    # 验证交替行动席（零和翻符号）终局段：胜方固定点为 1 - s/2 = 0.985，败方固定点为 s/2 = 0.015，严格互补。
    alt_seg = _make_segment_rollout(
        packed_world,
        t_len=4,
        terminal=True,
        reward_last=1.0,
        actors_seq=[1, 0, 1, 0],
        behavior_logp=beh_logp,
    )
    captured_alt: list[torch.Tensor] = []

    def spy_bce_alt(input_t, target_t, *args, **kwargs):
        captured_alt.append(target_t.detach().clone())
        return orig_bce(input_t, target_t, *args, **kwargs)

    monkeypatch.setattr(F, "binary_cross_entropy_with_logits", spy_bce_alt)
    try:
        m_alt = deepcopy(base_model)
        _set_constant_v_pub(m_alt, 0.5)
        c_alt = deepcopy(critic)
        opt_alt = torch.optim.SGD([*m_alt.parameters(), *c_alt.parameters()], lr=0.0)
        run_chunked_rnad_update(
            m_alt,
            reg_net,
            c_alt,
            opt_alt,
            alt_seg,
            device=_CPU,
            chunk_steps=4,
            pub_vtrace_weight=0.5,
            pub_value_smoothing=smoothing,
            step_optimizer=False,
        )
    finally:
        monkeypatch.setattr(F, "binary_cross_entropy_with_logits", orig_bce)
    alt_targets = torch.cat(captured_alt)
    expected_alt = torch.tensor([0.5 * smoothing, expected_fp, 0.5 * smoothing, expected_fp])
    torch.testing.assert_close(alt_targets, expected_alt, atol=1e-6, rtol=0.0)

    # 验证真实梯度更新方向：处于不动点 0.985 的非终局段，修复后公开价值头梯度为零无漂移，
    # 修复前则会把 bias 持续向 0.5（logit 减小方向）拉低。
    def step_nonterminal(smooth_terminal_only: bool) -> float:
        m = deepcopy(base_model)
        _set_constant_v_pub(m, expected_fp)
        c = deepcopy(critic)
        opt = torch.optim.SGD([*m.parameters(), *c.parameters()], lr=0.5)
        before = float(m.encoder.value_head.mlp[-1].bias.item())
        run_chunked_rnad_update(
            m,
            reg_net,
            c,
            opt,
            nonterm_seg,
            device=_CPU,
            chunk_steps=4,
            eta=0.0,
            z_weight=0.0,
            logit_l2_weight=0.0,
            entropy_coef=0.0,
            pub_vtrace_weight=1.0,
            pub_value_smoothing=smoothing,
            smooth_terminal_only=smooth_terminal_only,
        )
        return float(m.encoder.value_head.mlp[-1].bias.item()) - before

    assert abs(step_nonterminal(True)) < 1e-6
    assert step_nonterminal(False) < -1e-3


def test_privileged_critic_raw_head_compat_zero_drift_and_e5_isolation(packed_world, make_model):
    """验证 PrivilegedCritic enable_raw_head 兼容性、385 参数增量、步 0 零漂移与 E5 严苛梯度隔离"""
    cfg = V4ModelConfig.tiny()
    critic_legacy = PrivilegedCritic(cfg)
    critic_raw = PrivilegedCritic(cfg, enable_raw_head=True)

    assert not critic_legacy.has_raw_head and critic_legacy.delta_raw is None
    assert critic_raw.has_raw_head and critic_raw.delta_raw is not None
    assert all("delta_raw" not in k for k in critic_legacy.state_dict())
    assert set(critic_raw.state_dict()) - set(critic_legacy.state_dict()) == {"delta_raw.weight", "delta_raw.bias"}

    # tiny 配置 d_model=256, width=128 -> delta_raw 精确增加 384 + 1 = 385 个参数。
    legacy_params = sum(p.numel() for p in critic_legacy.parameters())
    raw_params = sum(p.numel() for p in critic_raw.parameters())
    assert raw_params - legacy_params == 385
    assert tuple(critic_raw.delta_raw.weight.shape) == (1, 384)
    assert tuple(critic_raw.delta_raw.bias.shape) == (1,)

    model = make_model(16, seed=7)
    world_batch = adapt_batch(packed_world(16, request=1, viewer=0), device=_CPU, config=cfg)
    world = model.encode(world_batch)
    private_tokens = torch.randn(1, 3, cfg.d_model, requires_grad=True)
    private_valid = torch.tensor([[True, True, False]])

    # 未启用原奖头时调用 forward_raw / forward_with_raw 必须显式报错。
    with pytest.raises(ValueError, match="enable_raw_head=True"):
        critic_legacy.forward_raw(world, private_tokens, private_valid)
    with pytest.raises(ValueError, match="enable_raw_head=True"):
        critic_legacy.forward_with_raw(world, private_tokens, private_valid)

    # 第 0 步 FP32 / BF16 零漂移：forward_raw 逐位等于 public.value，forward_with_raw 与两路独立前向逐位一致。
    expected_value = world.value.detach()
    for use_bf16 in (False, True):
        with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=use_bf16):
            v_legacy = critic_raw(world, private_tokens, private_valid)
            v_raw = critic_raw.forward_raw(world, private_tokens, private_valid)
            v_both_shaped, v_both_raw = critic_raw.forward_with_raw(world, private_tokens, private_valid)
        assert float((v_raw - expected_value).abs().max()) == 0.0
        assert float((v_both_shaped - v_legacy).abs().max()) == 0.0
        assert float((v_both_raw - v_raw).abs().max()) == 0.0

    # E5 严格 .detach() 隐私隔离：即使给 delta 与 delta_raw 赋非零权重，反传也绝不可向主干或暗区输入回传梯度。
    with torch.no_grad():
        critic_raw.delta[-1].weight.fill_(0.25)
        critic_raw.delta[-1].bias.fill_(0.1)
        critic_raw.delta_raw.weight.fill_(-0.3)
        critic_raw.delta_raw.bias.fill_(0.2)

    model.zero_grad(set_to_none=True)
    critic_raw.zero_grad(set_to_none=True)
    world_grad = model.encode(world_batch)
    world_grad.h.retain_grad()
    world_grad.v_pub_logit.retain_grad()
    priv_in = torch.randn(1, 3, cfg.d_model, requires_grad=True)

    v_s, v_r = critic_raw.forward_with_raw(world_grad, priv_in, private_valid)
    (v_s.square().sum() + v_r.square().sum()).backward()

    assert world_grad.h.grad is None
    assert world_grad.v_pub_logit.grad is None
    assert priv_in.grad is None
    for name, param in model.named_parameters():
        assert param.grad is None, f"unexpected gradient leaked to public model param {name}"
    assert critic_raw.delta_raw.weight.grad is not None and critic_raw.delta_raw.weight.grad.abs().max() > 0.0
    assert critic_raw.delta_raw.bias.grad is not None and critic_raw.delta_raw.bias.grad.abs().max() > 0.0


def test_pub_priv_raw_blend_training_chunk_equivalence_and_zero_leak(packed_world, make_model, monkeypatch):
    """验证 delta_raw 纯原奖训练、pub_priv_raw_blend 混合目标公式、分块/留图等价与 warmup 零泄露"""
    rollout = _make_multi_slot_rollout(packed_world)
    base_model = make_model(16, seed=29)
    reg_net = deepcopy(base_model).requires_grad_(False).eval()
    # 制造极大 R-NaD 策略偏离，确保 shaped 奖励与纯原奖存在显著差异。
    with torch.no_grad():
        reg_net.decoder.amount[-1].bias.zero_()
        reg_net.decoder.amount[-1].bias[1] = 8.0
        reg_net.decoder.amount[-1].bias[2] = -8.0

    # 1) 参数校验：越界比例或未启用 enable_raw_head 的 critic 必须报错。
    legacy_critic = PrivilegedCritic(base_model.config)
    opt_legacy = torch.optim.SGD([*base_model.parameters(), *legacy_critic.parameters()], lr=1e-2)
    for bad_blend in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="pub_priv_raw_blend"):
            run_chunked_rnad_update(
                base_model, reg_net, legacy_critic, opt_legacy, rollout, device=_CPU, pub_priv_raw_blend=bad_blend
            )
    with pytest.raises(ValueError, match="enable_raw_head=True"):
        run_chunked_rnad_update(
            base_model, reg_net, legacy_critic, opt_legacy, rollout, device=_CPU, pub_priv_raw_blend=0.25
        )

    # 2) 给 delta_raw 设定确定性非零偏置（+0.4），验证混合目标精确等于 (1 - α) * y_vtrace + α * (v_priv_raw + 1) / 2。
    base_critic = PrivilegedCritic(base_model.config, enable_raw_head=True)
    with torch.no_grad():
        base_critic.delta_raw.bias.fill_(0.4)

    orig_bce = F.binary_cross_entropy_with_logits

    def capture_targets(blend: float) -> torch.Tensor:
        captured: list[torch.Tensor] = []

        def spy_bce(input_t, target_t, *args, **kwargs):
            captured.append(target_t.detach().clone())
            return orig_bce(input_t, target_t, *args, **kwargs)

        monkeypatch.setattr(F, "binary_cross_entropy_with_logits", spy_bce)
        try:
            m = deepcopy(base_model)
            c = deepcopy(base_critic)
            opt = torch.optim.SGD([*m.parameters(), *c.parameters()], lr=0.0)
            run_chunked_rnad_update(
                m,
                reg_net,
                c,
                opt,
                rollout,
                device=_CPU,
                chunk_steps=3,
                pub_vtrace_weight=0.5,
                pub_priv_raw_blend=blend,
                step_optimizer=False,
            )
            return torch.cat(captured)
        finally:
            monkeypatch.setattr(F, "binary_cross_entropy_with_logits", orig_bce)

    alpha = 0.4
    y_pure_vt = capture_targets(0.0)
    y_pure_raw = capture_targets(1.0)
    y_blended = capture_targets(alpha)
    torch.testing.assert_close(y_blended, (1.0 - alpha) * y_pure_vt + alpha * y_pure_raw, atol=1e-6, rtol=0.0)
    assert not torch.allclose(y_pure_vt, y_pure_raw)

    # 3) 验证 chunk_steps=3 vs chunk_steps=1 与 keep_k_chunks=0 vs keep_k_chunks=1 完全等价，
    #    且 delta_raw 确实拟合纯原奖（delta 与 delta_raw 走出不同梯度更新）。
    def run_variant(*, chunk_steps: int, keep_k_chunks: int):
        m = deepcopy(base_model)
        c = deepcopy(base_critic)
        opt = torch.optim.SGD([*m.parameters(), *c.parameters()], lr=5e-2)
        metrics = run_chunked_rnad_update(
            m,
            reg_net,
            c,
            opt,
            rollout,
            device=_CPU,
            chunk_steps=chunk_steps,
            keep_k_chunks=keep_k_chunks,
            pub_vtrace_weight=0.5,
            pub_priv_raw_blend=alpha,
        )
        return m, c, metrics

    m_full, c_full, out_full = run_variant(chunk_steps=3, keep_k_chunks=0)
    m_c1, c_c1, out_c1 = run_variant(chunk_steps=1, keep_k_chunks=0)
    m_k1, c_k1, out_k1 = run_variant(chunk_steps=1, keep_k_chunks=1)

    assert out_full["loss_v_priv_raw"] > 0.0
    assert out_full["loss_v_priv_raw"] != pytest.approx(out_full["loss_v_priv"], abs=1e-4)
    assert out_c1["loss_total"] == pytest.approx(out_full["loss_total"], abs=1e-5)
    assert out_k1["loss_total"] == pytest.approx(out_full["loss_total"], abs=1e-5)
    for p1, p2, p3 in zip(
        [*m_full.parameters(), *c_full.parameters()],
        [*m_c1.parameters(), *c_c1.parameters()],
        [*m_k1.parameters(), *c_k1.parameters()],
        strict=True,
    ):
        torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p1, p3, atol=1e-5, rtol=1e-5)
    assert not torch.equal(c_full.delta_raw.weight, base_critic.delta_raw.weight)

    # 4) critic_warmup=True 时仅更新特权评论家（含 delta 与 delta_raw），公开网参数逐位不变。
    m_warm = deepcopy(base_model)
    c_warm = deepcopy(base_critic)
    opt_warm = torch.optim.SGD([*m_warm.parameters(), *c_warm.parameters()], lr=5e-2)
    pub_before = {k: p.detach().clone() for k, p in m_warm.named_parameters()}
    raw_before = c_warm.delta_raw.bias.detach().clone()
    out_warm = run_chunked_rnad_update(
        m_warm,
        reg_net,
        c_warm,
        opt_warm,
        rollout,
        device=_CPU,
        chunk_steps=1,
        pub_priv_raw_blend=alpha,
        critic_warmup=True,
    )
    for name, param in m_warm.named_parameters():
        assert torch.equal(param, pub_before[name]), f"public param {name} changed during critic_warmup"
    assert not torch.equal(c_warm.delta_raw.bias, raw_before)
    assert out_warm["loss_total"] == pytest.approx(out_warm["loss_v_priv"] + out_warm["loss_v_priv_raw"], abs=1e-6)


def test_value_residual_independent_grad_clip(packed_world):
    """验证 value_residual_max_grad_norm 将 value_head.residual 从联合梯度裁剪剥离，防止主干尖峰压扁残差更新"""
    rollout = _make_multi_slot_rollout(packed_world)
    table = load_aligned_card_features([str(i) for i in range(16)], fallback_emb_dim=1024)

    # 1) 非法参数校验。
    torch.manual_seed(43)
    res_model = V4Model(_SMALL_RES_CFG, table)
    res_critic = PrivilegedCritic(_SMALL_RES_CFG)
    reg_net = deepcopy(res_model).requires_grad_(False).eval()
    opt_bad = torch.optim.SGD([*res_model.parameters(), *res_critic.parameters()], lr=1e-2)
    for bad_norm in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="value_residual_max_grad_norm"):
            run_chunked_rnad_update(
                res_model,
                reg_net,
                res_critic,
                opt_bad,
                rollout,
                device=_CPU,
                value_residual_max_grad_norm=bad_norm,
            )

    # 2) 无残差旧模型传入 value_residual_max_grad_norm 应平稳回退联合裁剪，不报错亦不写入残差裁剪指标。
    legacy_cfg = replace(_SMALL_RES_CFG, value_head_residual_dim=0)
    legacy_model = V4Model(legacy_cfg, table)
    legacy_reg = deepcopy(legacy_model).requires_grad_(False).eval()
    legacy_critic = PrivilegedCritic(legacy_cfg)
    legacy_opt = torch.optim.SGD([*legacy_model.parameters(), *legacy_critic.parameters()], lr=1e-2)
    out_legacy = run_chunked_rnad_update(
        legacy_model,
        legacy_reg,
        legacy_critic,
        legacy_opt,
        rollout,
        device=_CPU,
        value_residual_max_grad_norm=0.5,
    )
    assert "value_residual_pre_clip_grad_norm" not in out_legacy

    # 3) 构造主干/策略大梯度尖峰（极大 logit 权重惩罚 + 小 grad_clip=0.05）对比联合裁剪与独立残差裁剪：
    #    联合裁剪会把残差旁路梯度按主干巨幅范数同比例压扁；独立裁剪则完整保留残差更新幅度。
    with torch.no_grad():
        res_model.encoder.value_head.residual.out.weight.fill_(0.05)
        res_model.encoder.value_head.residual.out.bias.fill_(0.05)
        res_model.decoder.amount[-1].bias.fill_(5.0)
    reg_spike = deepcopy(res_model).requires_grad_(False).eval()
    lr = 0.1

    def run_clip(res_clip: float | None):
        m = deepcopy(res_model)
        c = deepcopy(res_critic)
        before = [p.detach().clone() for p in m.encoder.value_head.residual.parameters()]
        opt = torch.optim.SGD([*m.parameters(), *c.parameters()], lr=lr)
        metrics = run_chunked_rnad_update(
            m,
            reg_spike,
            c,
            opt,
            rollout,
            device=_CPU,
            chunk_steps=1,
            pub_vtrace_weight=0.5,
            logit_l2_weight=50.0,
            grad_clip=0.05,
            value_residual_max_grad_norm=res_clip,
        )
        delta_norm = float(
            torch.sqrt(
                sum(
                    (p.detach() - b).square().sum()
                    for p, b in zip(m.encoder.value_head.residual.parameters(), before, strict=True)
                )
            )
        )
        return delta_norm, metrics

    joint_delta, out_joint = run_clip(None)
    decoupled_delta, out_decoupled = run_clip(10.0)
    capped_delta, out_capped = run_clip(1e-3)

    assert "value_residual_pre_clip_grad_norm" not in out_joint
    assert out_decoupled["pre_clip_grad_norm"] > 5.0
    assert out_decoupled["value_residual_pre_clip_grad_norm"] > 0.0
    # 主干范数 > 5 且 grad_clip = 0.05，联合裁剪至少压扁 50 倍以上；独立裁剪应完整释放残差更新。
    assert decoupled_delta > joint_delta * 20.0
    assert decoupled_delta == pytest.approx(lr * out_decoupled["value_residual_pre_clip_grad_norm"], rel=1e-4)
    # 残差自身超过 value_residual_max_grad_norm 时必须被独立裁剪到上限。
    assert capped_delta == pytest.approx(lr * 1e-3, rel=1e-4)
    assert out_capped["value_residual_pre_clip_grad_norm"] == pytest.approx(
        out_decoupled["value_residual_pre_clip_grad_norm"], rel=1e-5
    )

    # 4) critic_warmup=True 下残差旁路无梯度，独立裁剪安全报告 0.0。
    m_w = deepcopy(res_model)
    c_w = deepcopy(res_critic)
    opt_w = torch.optim.SGD([*m_w.parameters(), *c_w.parameters()], lr=lr)
    out_w = run_chunked_rnad_update(
        m_w,
        reg_spike,
        c_w,
        opt_w,
        rollout,
        device=_CPU,
        critic_warmup=True,
        value_residual_max_grad_norm=1.0,
    )
    assert out_w["value_residual_pre_clip_grad_norm"] == 0.0


def test_default_args_preserve_stage2_behavior(packed_world, make_model):
    """验证默认参数对存量 stage2_runner 指标结构零破坏，且关闭平滑时两种模式逐位一致"""
    rollout = _make_multi_slot_rollout(packed_world)
    base_model = make_model(16, seed=73)
    reg_net = deepcopy(base_model).requires_grad_(False).eval()
    base_critic = PrivilegedCritic(base_model.config)

    def run_once(**kwargs):
        m = deepcopy(base_model)
        c = deepcopy(base_critic)
        opt = torch.optim.SGD([*m.parameters(), *c.parameters()], lr=1e-2)
        out = run_chunked_rnad_update(m, reg_net, c, opt, rollout, device=_CPU, chunk_steps=1, **kwargs)
        return m, c, out

    m_def, _, out_def = run_once()
    assert "loss_v_priv_raw" not in out_def
    assert "value_residual_pre_clip_grad_norm" not in out_def
    assert np.isfinite(out_def["loss_total"]) and out_def["loss_v_pub"] > 0.0

    # pub_value_smoothing=0.0 时 smooth_terminal_only=True 与 False 必须逐位一致。
    m_a, c_a, out_a = run_once(pub_value_smoothing=0.0, smooth_terminal_only=True)
    m_b, c_b, out_b = run_once(pub_value_smoothing=0.0, smooth_terminal_only=False)
    assert out_a == out_b
    for p1, p2 in zip(
        [*m_a.parameters(), *c_a.parameters()],
        [*m_b.parameters(), *c_b.parameters()],
        strict=True,
    ):
        assert torch.equal(p1, p2)
    assert any(not torch.equal(p1, p2) for p1, p2 in zip(m_def.parameters(), m_a.parameters(), strict=True))
