"""验证复用缓冲打包、按 rank 等权、异步护栏与双流同构 lag=0/1 执行器。"""

from __future__ import annotations

import copy
import queue
import random
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

from tcg_ai.common.checkpoint.weights import save_v4_inference_safetensors
from tcg_ai.common.features.batch import FEAT4_COLUMNS, adapt_batch, set_reusable_cuda_packing
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.models.privileged import PrivilegedCritic
from tcg_ai.common.training.distributed.async_p0 import (
    AsyncFaultChannel,
    AsyncPipelineFaultError,
    DoubleBufferedPublicPolicy,
    HomogeneousDualStreamRunner,
    LagAndRegBoundaryMonitor,
    RejectionLedger,
    RoleDeficitScheduler,
    StaleSegmentRejectedError,
    VersionCreditController,
    apply_rank_cpu_affinity,
    denominator_version_tag,
    parse_cpu_core_list,
    reduce_learner_ess_diagnostics,
)
from tcg_ai.common.training.league.league import LeagueSnapshot, PFSPLeague
from tcg_ai.common.training.learner.stage2_runner import (
    CompiledSnapshotCache,
    RolloutBatch,
    merge_frame_records_to_obs,
    run_chunked_rnad_update,
    split_obs_to_frame_records,
)

_TABLE_META = {"card_ids_sha256": "cd" * 32, "embedding_sha256": "de" * 32}


def _build_synthetic_rollout(packed_world, *, seed_offset: int = 0) -> RolloutBatch:
    steps = []
    for t, lengths in enumerate(((24, 38), (19, 66), (52, 21), (29, 17))):
        row = []
        for b, length in enumerate(lengths):
            val = 1 + ((b + seed_offset + t) % 2)
            symbols = np.array([[2, val, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            legal = np.array([[2, 1, 0, 0], [2, 2, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            obs = packed_world(length, request=100 * seed_offset + t * 2 + b, viewer=b)
            if t % 2 == 0:
                obs["global"][0, FEAT4_COLUMNS["global"].index("is_chain_window")] = 1
            row.extend(split_obs_to_frame_records(obs, [symbols], [(legal, np.array([2, 1], dtype=np.uint64))]))
        steps.append(row)

    no_priv = np.empty((0, 4), dtype=np.uint64)
    rare_mask = np.zeros((4, 2), dtype=bool)
    rare_mask[0, 0] = True
    role_ids = np.array([[0, 1], [1, 2], [0, 1], [0, 2]], dtype=np.int64)
    return RolloutBatch(
        steps=steps,
        privileged=[[no_priv, no_priv] for _ in steps],
        behavior_logp=np.full((4, 2), -0.68, dtype=np.float32),
        rewards=np.array([[0, 0], [0, 0], [0, 1], [1, -1]], dtype=np.float32),
        done=np.array([[False, False], [False, False], [False, True], [True, True]]),
        actors=np.tile([0, 1], (4, 1)),
        policy_mask=np.array([[True, False], [False, True], [True, True], [True, True]]),
        valid_mask=np.ones((4, 2), dtype=bool),
        next_records=[None, None],
        next_privileged=[None, None],
        next_actors=np.zeros(2, dtype=np.int64),
        next_valid=np.zeros(2, dtype=bool),
        rare_mask=rare_mask,
        role_ids=role_ids,
    )


def test_reusable_cuda_packing_bit_exact_parity(packed_world, make_model) -> None:
    """验证复用缓冲型 CUDA 打包在扩容、收缩切片与环形锁页双缓冲回绕下与逐次新建逐位一致"""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = make_model(16, seed=31).to(device).eval()

    batches_obs = []
    for round_idx, sizes in enumerate(((18, 30, 70, 90), (22, 25), (65, 68, 72, 80, 110, 120), (16,))):
        recs = []
        for idx, length in enumerate(sizes):
            sym = np.array([[2, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            leg = np.array([[2, 1, 0, 0], [0, 0, 0, 0]], dtype=np.uint64)
            obs = packed_world(length, request=round_idx * 20 + idx, viewer=idx % 2)
            recs.extend(split_obs_to_frame_records(obs, [sym], [(leg, np.array([1, 1], dtype=np.uint64))]))
        batches_obs.append(merge_frame_records_to_obs(recs))

    try:
        set_reusable_cuda_packing(False)
        ref_outputs = []
        with torch.inference_mode():
            for obs in batches_obs:
                wb = adapt_batch(obs, device=device, config=model.config)
                enc = model.encode(wb)
                ref_outputs.append((enc.h.cpu(), enc.v_pub_logit.cpu(), wb.valid.cpu()))

        set_reusable_cuda_packing(True)
        cand_outputs = []
        with torch.inference_mode():
            for obs in batches_obs:
                wb = adapt_batch(obs, device=device, config=model.config)
                enc = model.encode(wb)
                cand_outputs.append((enc.h.cpu(), enc.v_pub_logit.cpu(), wb.valid.cpu()))
    finally:
        set_reusable_cuda_packing(True)

    for (h0, v0, m0), (h1, v1, m1) in zip(ref_outputs, cand_outputs, strict=True):
        assert torch.equal(m0, m1)
        assert torch.equal(h0, h1)
        assert torch.equal(v0, v1)


def test_p0_1_per_rank_equal_version_tag() -> None:
    """按 rank 等权的版本标签保留进程数和每段采样规模"""
    assert denominator_version_tag(world_size=2, num_envs=512, unroll_steps=16) == "v6_per_rank_equal_w2_e512_u16"


def test_p0_2_version_credit_hard_lock_and_rejection_ledger() -> None:
    """验证 P0-2 `max_lag <= 1` 硬锁、在途列信用上限、非公开更新不递增版本与过期分层记账"""
    with pytest.raises(ValueError, match="hard-locked"):
        VersionCreditController(max_lag=2, columns_per_unroll=64)
    with pytest.raises(ValueError, match="hard-locked"):
        VersionCreditController(max_lag=-1, columns_per_unroll=64)

    ctrl = VersionCreditController(max_lag=1, columns_per_unroll=64, initial_commit=10, initial_policy_version=10)
    t11 = ctrl.issue_credit(11)
    t12 = ctrl.issue_credit(12)
    assert t11.issued_policy_version == 10 and t12.issued_policy_version == 10
    assert ctrl.in_flight_columns == 128
    with pytest.raises(ValueError, match="exceeds credit horizon"):
        ctrl.issue_credit(13)

    # Critic 预热步：消费 11，但 public_policy_updated=False 时 policy_version 严禁递增。
    assert ctrl.verify_and_consume(11, segment_policy_version=10) == 0
    assert ctrl.complete_commit(11, public_policy_updated=False) == 10
    assert ctrl.policy_version == 10

    # 正式公开更新步：消费 12 后递增至 11。
    assert ctrl.verify_and_consume(12, segment_policy_version=10) == 0
    assert ctrl.complete_commit(12, public_policy_updated=True) == 11

    # 模拟过期段（version=9 在 learner version=11 到达，lag=2 > max_lag=1）必须被拒绝并记账。
    ctrl.issue_credit(13)
    with pytest.raises(StaleSegmentRejectedError):
        ctrl.verify_and_consume(13, segment_policy_version=9)

    ledger = RejectionLedger()
    ledger.record(
        reason="stale_lag",
        role="history",
        deck_id="budapest-irelia",
        steps=140,
        snapshot_id="main_u001400",
        lag=2,
    )
    snap = ledger.summary_dict()
    assert snap["total_rejected"] == 1
    assert snap["by_role"]["history"] == 1
    assert snap["by_deck"]["budapest-irelia"] == 1
    assert snap["by_game_len_bucket"]["long_97_256"] == 1
    assert snap["by_snapshot"]["main_u001400"] == 1


def test_p0_3_learner_ess_reduction_and_lag_reg_monitor(packed_world, make_model) -> None:
    """验证 P0-3 Learner 端分层 `w = pi_now / mu` 有效样本比例归约与 100 步 `reg` 同步边界追踪"""
    device = torch.device("cpu")
    rollout = _build_synthetic_rollout(packed_world)
    model = make_model(16, seed=55).to(device)
    critic = PrivilegedCritic(model.config).to(device)
    reg_net = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW([*model.parameters(), *critic.parameters()], lr=1e-4)

    metrics = run_chunked_rnad_update(model, reg_net, critic, opt, rollout, device=device, chunk_steps=2)
    reduced = reduce_learner_ess_diagnostics(metrics, device=device, world_size=1)

    assert reduced["global_learner_all_count"] == 6.0
    assert reduced["global_learner_chain_count"] == 3.0
    assert reduced["global_learner_rare_count"] == 1.0
    assert reduced["global_learner_self_count"] == 3.0
    assert reduced["global_learner_history_count"] == 1.0
    assert reduced["global_learner_exploiter_count"] == 2.0
    for key in ("all", "chain", "rare", "self", "history", "exploiter"):
        assert 0.0 < reduced[f"global_learner_{key}_ess"] <= 1.0

    mon = LagAndRegBoundaryMonitor(reg_update_interval=100)
    mon.record(
        update=100,
        lag=1,
        chain_ess=0.96,
        kl_to_reg=0.042,
        vtrace_adv_mass_lost=0.01,
        p99_abs_log_ratio=0.35,
    )
    mon.record(
        update=101,
        lag=1,
        chain_ess=0.97,
        kl_to_reg=0.003,
        vtrace_adv_mass_lost=0.005,
        p99_abs_log_ratio=0.12,
    )
    summary = mon.summary_dict()
    assert summary["by_lag"]["lag_1"]["steps"] == 2
    assert summary["pre_reg_sync_last_kl"] == pytest.approx(0.042)
    assert summary["post_reg_sync_last_kl"] == pytest.approx(0.003)


def test_p0_4_role_deficit_draining_and_capacity1_snapshot_lease(tmp_path: Path, packed_world) -> None:
    """验证 P0-4 开局欠额原子换席对（偏差 < 1.5 pp）、PFSP `draining` 乱序去重回写与容量 1 快照租约防覆写"""
    league = PFSPLeague(max_history=2, max_exploiters=1)
    league.register(
        LeagueSnapshot("main_u001", "main", 1, "m1.safetensors", wins_against_main=1.8, games_against_main=2.0)
    )
    league.register(
        LeagueSnapshot("main_u002", "main", 2, "m2.safetensors", wins_against_main=1.0, games_against_main=2.0)
    )
    league.register(LeagueSnapshot("exp_u001", "exploiter", 2, "e1.safetensors"))

    sched = RoleDeficitScheduler(active_history=1, refresh_games=64, generation=3)
    rng = random.Random(20261217)
    tickets = [sched.next_ticket(league=league, num_decks=36, rng=rng) for _ in range(400)]

    # 校验所有非 self 原子换席对均严格成对出现且先后手互换、同种子同构筑。
    for i in range(0, len(tickets), 2):
        a, b = tickets[i], tickets[i + 1]
        assert a.role == b.role and a.seed == b.seed
        if a.role != "self":
            assert {a.learner_seat, b.learner_seat} == {0, 1}
            assert a.d0 == b.d0 and a.d1 == b.d1 and a.snapshot_id == b.snapshot_id

    dev_pp = sched.start_share_deviation_pp()
    for role_name, pp in dev_pp.items():
        assert abs(pp) <= 1.0, f"{role_name} start deviation {pp} pp exceeded +/-1.0 pp"

    # 注册第 3 个主线快照触发淘汰：被淘汰快照必须进入 draining_snapshots，停发新票但继续接收在途迟到票。
    league.acquire_ticket("main_u001", game_id=501, generation=3)
    league.register(LeagueSnapshot("main_u003", "main", 3, "m3.safetensors"))
    active_ids = {s.snapshot_id for s in league.snapshots}
    draining_ids = {s.snapshot_id for s in league.draining_snapshots}
    assert "main_u001" not in active_ids and "main_u001" in draining_ids
    for _ in range(30):
        picked = league.sample_role_opponent("main", rng)
        assert picked is not None and picked.snapshot_id != "main_u001"

    # 验证乱序到达 + 重复票经 record_results_ordered 后与正序单次提交逐位一致。
    batch_results = [
        (501, 3, "main_u001", 0.0),
        (502, 3, "main_u002", 1.0),
        (503, 3, "main_u002", 0.0),
        (502, 3, "main_u002", 1.0),  # 重复票必须被拦截
    ]
    league_shuf = copy.deepcopy(league)
    committed_a = league.record_results_ordered(batch_results)
    committed_b = league_shuf.record_results_ordered(reversed(batch_results))
    assert committed_a == 3 and committed_b == 3
    assert league.find_snapshot("main_u001", include_draining=True).main_winrate == pytest.approx(
        league_shuf.find_snapshot("main_u001", include_draining=True).main_winrate
    )
    assert league.find_snapshot("main_u002").main_winrate == pytest.approx(
        league_shuf.find_snapshot("main_u002").main_winrate
    )

    # 验证 CompiledSnapshotCache(gpu_cache_size=1) 在并发租约下绝不原位覆写借用中的执行器。
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    cfg = V4ModelConfig.tiny(card_id_dropout=0.0)
    table = torch.zeros(32, 16)
    m_a = V4Model(cfg, table).eval()
    m_b = V4Model(cfg, table).eval()
    with torch.no_grad():
        for p in m_a.parameters():
            p.fill_(0.125)
        for p in m_b.parameters():
            p.fill_(-0.25)
    p_a = tmp_path / "snap_a.safetensors"
    p_b = tmp_path / "snap_b.safetensors"
    save_v4_inference_safetensors(p_a, m_a, **_TABLE_META)
    save_v4_inference_safetensors(p_b, m_b, **_TABLE_META)

    cache = CompiledSnapshotCache(cfg, table, device, gpu_cache_size=1)
    obs = packed_world(20, request=1, viewer=0)
    wb = adapt_batch(obs, device=device, config=cfg)

    with torch.inference_mode(), cache.lease_runner("snap_a", p_a) as runner_a:
        ref_v_a = runner_a.encode(wb).v_pub_logit.clone()
        with cache.lease_runner("snap_b", p_b) as runner_b:
            assert runner_a is not runner_b
            assert cache.active_lease_count == 2
            assert cache.resident_gpu_count == 2
            v_b = runner_b.encode(wb).v_pub_logit.clone()
            v_a_during_b = runner_a.encode(wb).v_pub_logit.clone()
            assert torch.equal(ref_v_a, v_a_during_b)
            assert not torch.equal(ref_v_a, v_b)
    assert cache.active_lease_count == 0
    assert cache.resident_gpu_count == 1


@pytest.fixture
def _deterministic_updates() -> Iterator[None]:
    """仅在双流等价性测试中消除 CUDA 反向归约次序引起的 AdamW 差异。"""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_pending_slot_republication_is_atomic(monkeypatch: pytest.MonkeyPatch) -> None:
    """未领取的旧槽再次发布时，采样端不能在拷贝中途借到该槽。"""
    table = torch.zeros(32, 16)
    with torch.random.fork_rng(devices=[]):
        model = V4Model(V4ModelConfig.tiny(), table)
    buffer = DoubleBufferedPublicPolicy(model.config, table, torch.device("cpu"), model)
    buffer.publish_from_learner(model, 1)
    copy_weights = buffer._copy_public_weights

    def _check_exclusive_copy(source: V4Model, target: V4Model) -> None:
        assert buffer._lock.locked()
        copy_weights(source, target)

    monkeypatch.setattr(buffer, "_copy_public_weights", _check_exclusive_copy)
    slot = buffer.publish_from_learner(model, 2)
    idx, _, version = buffer.acquire_for_unroll()
    assert (idx, version) == (slot, 2)
    buffer.release_after_unroll(idx)


@pytest.mark.usefixtures("_deterministic_updates")
def test_p0_6_double_buffer_fault_wakeup_and_dual_stream_lag0_lag1(packed_world, make_model) -> None:
    """验证 P0-6 本地公开双缓冲隐私隔离/边界原子切换、故障毫秒级唤醒及双流 `lag=0` 等价性与 `lag=1` 排空"""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    table = torch.zeros(32, 16)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(91)
        init_model = V4Model(V4ModelConfig.tiny(card_id_dropout=0.0), table).to(device)
        init_critic = PrivilegedCritic(init_model.config).to(device)

    # 1) 验证独立故障通道对阻塞空队列与满队列的毫秒级唤醒。
    fault = AsyncFaultChannel()
    empty_q: queue.Queue[int] = queue.Queue(maxsize=1)
    full_q: queue.Queue[int] = queue.Queue(maxsize=1)
    full_q.put_nowait(1)
    caught: list[BaseException] = []

    def _blocked_reader() -> None:
        try:
            fault.get_with_fault_wakeup(empty_q, poll_seconds=0.01)
        except BaseException as exc:  # noqa: BLE001
            caught.append(exc)

    def _blocked_writer() -> None:
        try:
            fault.put_with_fault_wakeup(full_q, 2, poll_seconds=0.01)
        except BaseException as exc:  # noqa: BLE001
            caught.append(exc)

    th_r = threading.Thread(target=_blocked_reader)
    th_w = threading.Thread(target=_blocked_writer)
    th_r.start()
    th_w.start()
    time.sleep(0.03)
    fault.trigger(RuntimeError("synthetic_rejected_game"), source="unit_test")
    th_r.join(timeout=1.0)
    th_w.join(timeout=1.0)
    assert not th_r.is_alive() and not th_w.is_alive()
    assert len(caught) == 2 and all(isinstance(e, AsyncPipelineFaultError) for e in caught)

    # 2) 验证 DoubleBufferedPublicPolicy 零特权张量且段内绝不中途切槽。
    dbuf = DoubleBufferedPublicPolicy(init_model.config, table, device, init_model, initial_version=0)
    assert dbuf.public_tensor_count == len(dict(init_model.named_parameters()))
    obs = packed_world(22, request=3, viewer=0)
    wb = adapt_batch(obs, device=device, config=init_model.config)

    s_idx0, slot_m0, ver0 = dbuf.acquire_for_unroll()
    assert ver0 == 0
    with torch.inference_mode():
        v_before_publish = slot_m0.encode(wb).v_pub_logit.clone()
    mutated = copy.deepcopy(init_model)
    with torch.no_grad():
        for p in mutated.parameters():
            p.add_(0.05)
    write_idx = dbuf.publish_from_learner(mutated, policy_version=1)
    assert write_idx != s_idx0
    with torch.inference_mode():
        v_mid_unroll = slot_m0.encode(wb).v_pub_logit.clone()
    # 段内读取值必须与发布前逐位一致，仅在归还并开启下一段 unroll 时原子切换至版本 1！
    assert torch.equal(v_before_publish, v_mid_unroll)
    dbuf.release_after_unroll(s_idx0)

    s_idx1, slot_m1, ver1 = dbuf.acquire_for_unroll()
    assert ver1 == 1 and s_idx1 == write_idx
    with torch.inference_mode():
        v_next_unroll = slot_m1.encode(wb).v_pub_logit.clone()
    assert not torch.equal(v_before_publish, v_next_unroll)
    dbuf.release_after_unroll(s_idx1)

    # 3) 验证 HomogeneousDualStreamRunner 在 max_lag=0 下与同步 4 步逐位一致，且在 max_lag=1 下正确重叠排空。
    rollouts = [_build_synthetic_rollout(packed_world, seed_offset=step_i) for step_i in range(4)]

    def _behavior_from_policy(policy_net: V4Model, base_rb: RolloutBatch) -> RolloutBatch:
        # 用当前采样槽公开模型真实前向生成 behavior_logp，以严格检验双缓冲权重切换一致性。
        policy_net.eval()
        flat_recs = [r for row in base_rb.steps for r in row]
        w_b = adapt_batch(merge_frame_records_to_obs(flat_recs), device=device, config=policy_net.config)
        with torch.inference_mode():
            enc = policy_net.encode(w_b)
            # 构造确定性依赖当前公开模型输出的模拟行为 logp
            beh = -enc.v_pub_logit.float().sigmoid().view(4, 2).detach().cpu().numpy() - 0.3
        return dataclasses_replace_beh(base_rb, beh.astype(np.float32))

    # 同步参考跑 4 步（第 1 步为 critic_warmup）。
    m_sync = copy.deepcopy(init_model)
    c_sync = copy.deepcopy(init_critic)
    reg_sync = copy.deepcopy(init_model).requires_grad_(False).eval()
    opt_sync = torch.optim.AdamW([*m_sync.parameters(), *c_sync.parameters()], lr=3e-4)
    sync_losses = []
    sync_behaviors = []
    for u in range(1, 5):
        rb_u = _behavior_from_policy(m_sync, rollouts[u - 1])
        sync_behaviors.append(rb_u.behavior_logp.copy())
        met_u = run_chunked_rnad_update(
            m_sync,
            reg_sync,
            c_sync,
            opt_sync,
            rb_u,
            device=device,
            chunk_steps=2,
            critic_warmup=(u == 1),
            keep_k_chunks=-1,
        )
        sync_losses.append(met_u["loss_total"])

    # 双流 max_lag=0 跑 4 步：必须与同步逐位一致！
    m_lag0 = copy.deepcopy(init_model)
    c_lag0 = copy.deepcopy(init_critic)
    reg_lag0 = copy.deepcopy(init_model).requires_grad_(False).eval()
    opt_lag0 = torch.optim.AdamW([*m_lag0.parameters(), *c_lag0.parameters()], lr=3e-4)
    call_idx0 = [0]

    def _collect_lag0(pol: V4Model, ver: int, _stream):
        idx = call_idx0[0]
        call_idx0[0] += 1
        return _behavior_from_policy(pol, rollouts[idx]), {"ver": ver}

    runner0 = HomogeneousDualStreamRunner(
        device=device,
        double_buffer=DoubleBufferedPublicPolicy(m_lag0.config, table, device, m_lag0, initial_version=0),
        credit_controller=VersionCreditController(max_lag=0, columns_per_unroll=2),
        collect_fn=_collect_lag0,
    )
    lag0_losses = []
    lag0_versions = []
    try:
        for u in range(1, 5):
            seg, lag = runner0.consume_for_commit(u)
            assert lag == 0
            np.testing.assert_array_equal(seg.rollout.behavior_logp, sync_behaviors[u - 1])
            met_u = run_chunked_rnad_update(
                m_lag0,
                reg_lag0,
                c_lag0,
                opt_lag0,
                seg.rollout,
                device=device,
                chunk_steps=2,
                critic_warmup=(u == 1),
                keep_k_chunks=-1,
            )
            lag0_losses.append(met_u["loss_total"])
            ver_now = runner0.complete_step(u, learner_model=m_lag0, public_policy_updated=(u > 1))
            lag0_versions.append(ver_now)
        assert runner0.in_flight_count == 0
    finally:
        runner0.close()

    assert lag0_versions == [0, 1, 2, 3]
    for l_ref, l_0 in zip(sync_losses, lag0_losses, strict=True):
        assert l_0 == pytest.approx(l_ref, rel=1e-5, abs=1e-6)
    for p_ref, p_0 in zip(m_sync.parameters(), m_lag0.parameters(), strict=True):
        assert torch.allclose(p_ref, p_0, rtol=1e-5, atol=1e-6)

    # 双流 max_lag=1 跑 4 步（第 1 步 critic_warmup 不递增版本，故第 2 步 lag=0；第 3 步起 lag=1；末步干净排空）。
    m_lag1 = copy.deepcopy(init_model)
    c_lag1 = copy.deepcopy(init_critic)
    reg_lag1 = copy.deepcopy(init_model).requires_grad_(False).eval()
    opt_lag1 = torch.optim.AdamW([*m_lag1.parameters(), *c_lag1.parameters()], lr=3e-4)
    call_idx1 = [0]

    def _collect_lag1(pol: V4Model, ver: int, _stream):
        idx = call_idx1[0]
        call_idx1[0] += 1
        return _behavior_from_policy(pol, rollouts[idx]), {"ver": ver}

    runner1 = HomogeneousDualStreamRunner(
        device=device,
        double_buffer=DoubleBufferedPublicPolicy(m_lag1.config, table, device, m_lag1, initial_version=0),
        credit_controller=VersionCreditController(max_lag=1, columns_per_unroll=2),
        collect_fn=_collect_lag1,
    )
    observed_lags = []
    try:
        for u in range(1, 5):
            seg, lag = runner1.consume_for_commit(u)
            observed_lags.append(lag)
            if u < 4:
                runner1.prefetch_for_commit(u + 1)
            run_chunked_rnad_update(
                m_lag1,
                reg_lag1,
                c_lag1,
                opt_lag1,
                seg.rollout,
                device=device,
                chunk_steps=2,
                critic_warmup=(u == 1),
                keep_k_chunks=-1,
            )
            runner1.complete_step(u, learner_model=m_lag1, public_policy_updated=(u > 1))
        assert runner1.in_flight_count == 0
    finally:
        runner1.close()

    # u=1: bootstrap lag=0 (warmup -> ver stays 0)
    # u=2: prefetched during u=1 at ver=0, learner at ver=0 -> lag=0! (public updates -> ver=1)
    # u=3: prefetched during u=2 at ver=0, learner at ver=1 -> lag=1! (public updates -> ver=2)
    # u=4: prefetched during u=3 at ver=1, learner at ver=2 -> lag=1! (drained at u=4 -> in_flight=0)
    assert observed_lags == [0, 0, 1, 1]


def dataclasses_replace_beh(rb: RolloutBatch, new_beh: np.ndarray) -> RolloutBatch:
    """保留采样段其他字段，仅替换行为策略的对数概率。"""
    from dataclasses import replace

    return replace(rb, behavior_logp=new_beh)


def test_cpu_affinity_parser() -> None:
    """验证多进程物理核组解析器（测试完毕恢复当前进程原核亲和掩码）"""
    import os

    orig = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    try:
        assert parse_cpu_core_list("4-7, 10, 12-13") == [4, 5, 6, 7, 10, 12, 13]
        assert apply_rank_cpu_affinity("4-6;13-15", 0) == [4, 5, 6]
        assert apply_rank_cpu_affinity("4-6;13-15", 1) == [13, 14, 15]
        with pytest.raises(ValueError):
            apply_rank_cpu_affinity("4-6;13-15", 2)
    finally:
        if orig is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, orig)
