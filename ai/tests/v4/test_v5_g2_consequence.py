"""在线后果监督只读采集、分桶、跨进程就绪及共享主干反传。"""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.distributed as dist

from tcg_ai.v4 import V4Model, V4ModelConfig, adapt_batch
from tcg_ai.v4.training.g1 import ConsequenceHead
from tcg_ai.v4.training.online_consequence import BUCKETS, OnlineConsequencePool, consequence_loss, global_ready
from tcg_ai.v4.training.stage2_runner import split_obs_to_frame_records
from tcg_ai.v4.training.trajectory import merge_paths


def _choices(batch, indices):
    paths, masks = batch["sequences"], batch["masks"]
    selected, legal, refs = [], [], {}
    for i, (slot, idx) in enumerate(zip(batch["model_slots"], indices, strict=True)):
        k = int(batch["frame_offsets"][i]) + idx
        a, b = map(int, paths["offsets"][k : k + 2])
        lo, hi = map(int, masks["offsets"][[a, b]])
        selected.append(paths["symbols"][a:b])
        legal.append((masks["symbols"][lo:hi], np.diff(masks["offsets"][a : b + 1])))
        refs[int(slot)] = (batch, i, idx)
    records = split_obs_to_frame_records(batch["observation"], selected, legal)
    return {k: (r, -1.25, 0.5, False) for k, r in zip(refs, records, strict=True)}, refs


def _batch(packed_world, n=1):
    from tcg_ai.v4.training.trajectory import merge_observations

    path = np.array([[0, 1, 0, 0], [0, 0, 0, 0], [0, 5, 0, 0], [1, 5, 0, 71], [0, 0, 0, 0]], dtype=np.uint64)
    seq = {"symbols": path, "offsets": np.array([0, 2, 5], dtype=np.uint64)}
    mask = {"symbols": path[[0, 2, 1, 0, 2, 3, 4]], "offsets": np.array([0, 2, 3, 5, 6, 7], dtype=np.uint64)}
    return dict(
        observation=merge_observations([packed_world() for _ in range(n)]),
        exhaustive=[True] * n,
        sequences=merge_paths([seq] * n),
        masks=merge_paths([mask] * n),
        frame_offsets=np.arange(0, 2 * n + 1, 2, dtype=np.uint64),
        model_slots=list(range(n)),
    )


class _Probe:
    def __init__(self):
        self.slots = []

    def collect_consequence(self, slot, wire, **kwargs):
        self.slots.append(slot)
        combat = [3, 1, 0, 0, 2][slot % 5]
        return dict(
            actor=0,
            labels=dict(score=[int(slot % 5 in (0, 2)), 0], alive=[0, 1], control=0, combat=combat),
            mask=dict(score=True, alive=[False, False], control=False, combat=True),
            tracked=["private"],
            snapshot="private",
        )


def test_fifo_categories_and_rng_resume(packed_world):
    """独立容量、战斗优先、中性降采及均衡重采，恢复先验统计但不虚报已就绪"""
    batch = _batch(packed_world, 10)
    choices, rows = _choices(batch, [0, 1] * 5)
    fifo = OnlineConsequencePool(capacity=2, sample_prob=1, max_per_step=10, neutral_keep=1, seed=77)
    probe = _Probe()
    fifo.collect(probe, choices, rows)
    assert fifo.counts() == dict.fromkeys(BUCKETS, 2)
    # 负/平都入第二桶，旧的 1、4 号被 6、9 号挤出。
    assert [x.labels["combat"] for x in fifo.buckets[BUCKETS[1]]] == [1, 2]
    assert [x.chosen for x in fifo.buckets[BUCKETS[1]]] == [0, 1]
    items = fifo.sample(16)
    by_item = {id(s): k for k, buf in fifo.buckets.items() for s in buf}
    assert Counter(by_item[id(x)] for x in items) == dict.fromkeys(BUCKETS, 4)
    assert len({id(x) for x in fifo.sample(8)}) == 8
    for x in items:
        assert not np.shares_memory(x.paths["symbols"], batch["sequences"]["symbols"])
        assert not np.shares_memory(x.masks["symbols"], batch["masks"]["symbols"])
        assert not hasattr(x, "tracked") and not hasattr(x, "snapshot")
    state = fifo.state_dict()
    prev = dict(fifo.stats)
    fifo.collect(probe, choices, rows)
    fifo.load_state_dict(state)
    assert fifo.stats == prev and fifo.total() == 0 and not fifo.sample(2)
    neuter = OnlineConsequencePool(sample_prob=1, max_per_step=10, neutral_keep=0)
    neuter.collect(probe, choices, rows)
    assert neuter.stats["neutral_skipped"] == 2
    assert neuter.total() == 8 and neuter.counts()["neutral_quiet"] == 0


def test_capture_only_supported_actions_and_joint_cap(packed_world):
    """跳过换牌、强制、宽 Beam，限额覆盖同一步内全部策略组且不消费 RL 随机流"""
    import random

    b = _batch(packed_world, 8)
    choices, rows = _choices(b, [1] * 8)
    choices[0][0].path_symbols[0, 1] = 22
    choices[1] = (replace(choices[1][0], is_forced=True),)
    b["exhaustive"][2] = False
    probe = _Probe()
    fifo = OnlineConsequencePool(sample_prob=1, max_per_step=2, neutral_keep=1)
    state = random.getstate()
    th = torch.get_rng_state()
    for _ in range(10):
        fifo.collect(probe, choices, rows)
    assert len(probe.slots) == 20 and set(probe.slots) == set(range(3, 8))
    assert random.getstate() == state and torch.equal(th, torch.get_rng_state())
    OnlineConsequencePool(sample_prob=0).collect(probe, choices, rows)
    assert len(probe.slots) == 20
    with pytest.raises(ValueError, match="path"):
        fifo.collect(probe, choices, {4: (b, 4, 0)})
    with pytest.raises(ValueError, match="slot"):
        fifo.collect(probe, choices, {4: (b, 5, 1)})


def test_partial_and_unknown_labels(packed_world, make_model):
    """未决分数和存活的 NaN、越界场权被屏蔽，只有确定战力分量接收梯度"""

    class Probe:
        def collect_consequence(self, slot, wire, **kwargs):
            return dict(
                actor=0,
                labels=dict(score=[float("nan")] * 2, alive=[float("nan")] * 2, control=-3, combat=3),
                mask=dict(score=False, alive=[False, False], control=False, combat=slot == 1),
            )

    b = _batch(packed_world, 2)
    choices, rows = _choices(b, [0, 1])
    fifo = OnlineConsequencePool(sample_prob=1, neutral_keep=1)
    fifo.collect(Probe(), choices, rows)
    assert fifo.total() == 1 and fifo.stats["invalid"] == 1 and fifo.counts()["combat_win"] == 1
    net = make_model(16)
    head = ConsequenceHead(net.config.d_model)
    loss = consequence_loss(net, head, fifo.sample(1))
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    grad = head.projection.weight.grad
    assert grad[:7].count_nonzero() == 0 and grad[7:].norm() > 0
    assert net.decoder.start.grad.norm() > 0
    assert all(p.grad is None for p in net.encoder.value_head.parameters())


def test_real_action_replays_without_privileged_data(ext, pack_path, decks_dir):
    """用公开移动指针自动定位战场及双方参战者，复读 STOP 与整帧枚举结果一致"""
    env = ext.Feat4EnvPool(
        pack_path,
        decks_dir,
        1,
        known_to_viewer=False,
        enable_privileged=True,
        fold_equivalent_runes=True,
        payment_version=1,
        use_deck_summary=True,
    )
    env.diagnostic_combat(
        env.deck_ids.index("budapest-ornn"), 83, 0, "riftbound:veteran-poro", ["riftbound:pouty-poro"], 1
    )
    batch = env.observe_and_legal_batch([0], limit=256)
    seq = batch["sequences"]
    obs = batch["observation"]
    site = int(np.flatnonzero(obs["token_header"][:, 0] == 4)[0])
    (chosen,) = [
        i
        for i, pos in enumerate(seq["offsets"][:-1].tolist())
        if seq["symbols"][pos, 1] == 10 and seq["symbols"][pos + 1, 1] == site
    ]
    choices, rows = _choices(batch, [chosen])
    fifo = OnlineConsequencePool(sample_prob=1, neutral_keep=1)
    before = env.observe()
    fifo.collect(env, choices, rows)
    after = env.observe()
    assert all(np.array_equal(v, after[k]) for k, v in before.items())
    (sample,) = fifo.sample(1)
    assert sample.chosen == chosen
    assert sample.mask == dict(score=True, alive=[True, True], control=True, combat=True)
    assert sample.labels == dict(score=[1, 0], alive=[1, 0], control=1, combat=3)
    assert "own_pool" in sample.record.side_tables and len(sample.record.side_tables["opp_pool"]) == 0
    cfg = V4ModelConfig.tiny(d_model=32, d_ff=64, nhead=2, encoder_layers=1, decoder_layers=1, use_deck_summary=True)
    net = V4Model(cfg, torch.randn(len(env.card_ids) + 2, 16)).eval()
    head = ConsequenceHead(cfg.d_model)
    with torch.no_grad():
        z = net.score_actions(
            adapt_batch(obs, config=cfg), seq, batch["frame_offsets"], batch["masks"], return_stop=True
        ).z_a
    recorded = []
    hook = head.register_forward_pre_hook(lambda _m, args: recorded.append(args[0].detach()))
    loss = consequence_loss(net, head, [sample])
    hook.remove()
    torch.testing.assert_close(recorded[0], z[chosen : chosen + 1], atol=1e-5, rtol=1e-5)
    loss.backward()
    assert net.encoder.deck_gate.grad.isfinite() and net.encoder.deck_gate.grad.abs() > 0


def test_all_ranks_must_be_ready(monkeypatch):
    """各卡无条件参与同次最小值约简，任一卡未预热都跳过 F"""
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    assert global_ready(True, "cpu")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 3)
    seen = []

    def reduce(tensor, op):
        assert op == dist.ReduceOp.MIN
        seen.append(tensor.item())
        tensor.fill_(min(tensor.item(), int(len(seen) > 1)))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    assert not global_ready(True, "cpu")
    assert not global_ready(False, "cpu")
    assert global_ready(True, "cpu")
    assert seen == [1, 0, 1]
