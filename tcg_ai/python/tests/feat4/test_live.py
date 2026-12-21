"""支付投影、链响应探索、独立分叉证据与交叉对战回归。"""

import math
from collections import Counter

import numpy as np
import pytest
import torch

import tcg_ai.games.riftbound.evaluation.diagnostics.g0_config as g0
import tcg_ai.games.riftbound.evaluation.diagnostics.payment as payment
import tcg_ai.games.riftbound.evaluation.diagnostics.relay_pairs as pairs
import tcg_ai.games.riftbound.evaluation.diagnostics.relay_v3 as crossplay
from tcg_ai.common.features.rules import Feat4Rules, replay_native
from tcg_ai.common.training.rollout.exploration import ChainDiagnostics, non_pass_proposal_logq, sample_chain_action
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import split_paths


def _path(verb, subject=5, option=1):
    stop = [0, 0, 0, 0]
    if verb == 1:
        return [[0, 1, 0, 0], stop]
    return [[0, verb, 0, 0], [1, subject, 0, 7], [2, option, 0, 0], stop]


def test_response_policy_only_explores_real_families():
    """无让过、无主动或纯资源请求不加噪声，完整动作概率保留真实混合分布。"""
    paths = [_path(1), _path(18), _path(19), _path(5, 3), _path(5, 3, 2), _path(15, 4)]
    for group in (paths[:1], paths[:3], paths[1:], [_path(1), _path(3), _path(4)]):
        pi = torch.full((len(group),), 1 / len(group), dtype=torch.float64)
        choice = sample_chain_action(pi.log(), group, is_chain_window=True, epsilon_chain=0.1, proposal_mode="response")
        assert not choice.eligible and choice.ratio == pytest.approx(1.0)
    supported, logq = non_pass_proposal_logq(paths, proposal_mode="response")
    assert supported == [False, False, False, True, True, True]
    q = np.exp(logq)
    np.testing.assert_allclose(q, [0, 0, 0, 0.25, 0.25, 0.5])
    pi = torch.tensor([0.59, 0.1, 0.1, 0.1, 0.105, 0.005], dtype=torch.float64)
    rng = torch.Generator().manual_seed(4231)
    d = ChainDiagnostics()
    for _ in range(300):
        choice = sample_chain_action(
            pi.log(), paths, is_chain_window=True, epsilon_chain=0.1, proposal_mode="response", generator=rng
        )
        d.record(choice)
        expected = 0.9 * pi[choice.index].item() + 0.1 * q[choice.index]
        assert math.exp(choice.behavior_logp) == pytest.approx(expected, abs=1e-12)
        assert choice.ratio == pytest.approx(pi[choice.index].item() / expected)
        assert choice.rare == (choice.index == 5)
    assert d.response_windows == 300 and d.rare > 0 and d.rare_weight < d.rare
    plain = sample_chain_action(pi.log(), paths, is_chain_window=False, epsilon_chain=0.1, proposal_mode="response")
    assert not plain.eligible and plain.ratio == 1.0


def test_payment_projection_metadata():
    """V0、V1 原始记录继续可读，V2 要求显式记录 AI 过滤。"""
    for v in (0, 1, 2):
        rules = Feat4Rules(True, True, v)
        assert rules.suppress_basic_runes is (v == 2)
        assert Feat4Rules.from_replay({"action_rules": rules.metadata()}) == rules
        old = rules.metadata()
        del old["suppress_basic_runes"]
        if v < 2:
            assert Feat4Rules.from_replay({"action_rules": old}) == rules
        else:
            with pytest.raises(ValueError, match="action_rules"):
                Feat4Rules.from_replay({"action_rules": old})


def _prefix(ext, pack_path, decks_dir):
    pools = [g0._pool(ext, pack_path, decks_dir, rules) for rules in (Feat4Rules(), g0._FOLDED)]
    record, _ = g0._line(ext, pools, 6, "forge-of-the-fluft", "base")
    return {**record, "history": record["history"][:14]}


def test_v2_prefloat_and_native_ballot(ext, pack_path, decks_dir):
    """V2 保留暗置前产生的浮费。AI 投影不改原生下标、公开状态、回放和反制。"""
    prefix = _prefix(ext, pack_path, decks_dir)
    for v, suppress in ((0, False), (1, False), (2, False), (2, True)):
        rules = Feat4Rules(True, True, v, suppress)
        pool = g0._pool(ext, pack_path, decks_dir, rules)
        record = {**prefix, "action_rules": rules.metadata()}
        replay_native(pool, record)
        obs, names, paths = payment._read(pool)
        hide = paths[next(i for i, name in enumerate(names) if name.startswith("HideOrSet"))]
        if suppress:
            pool.diagnostic_rune_projection(False)
            raw, _, full = payment._read(pool)
            assert all(np.array_equal(obs[k], raw[k]) for k in obs)
            native = pool.decode(0, hide)
            rune = next(p for p in full if p not in paths)
            assert len(full) == 19 and len(paths) == 13
            pool.diagnostic_rune_projection(True)
            assert pool.decode(0, hide) == native
            assert pool.encode(0, *native) == hide
            assert rune[0] not in pool.prefix_mask(0, [])
            with pytest.raises(ValueError):
                pool.decode(0, rune)
            with pytest.raises(ValueError):
                pool.step([(0, rune)])
            replay_native(pool, record)
            for path in paths:
                for j, symbol in enumerate(path):
                    assert symbol in pool.prefix_mask(0, path[:j])
            search = ext.Feat4MctsBatchSearch(pool, [0], num_worlds=1, seed=57, options={"sims_per_world": 2})
            roots = search.observe_leaves()
            assert [x.tolist() for x in split_paths(roots["sequences"])] == paths
        g0._send(pool, hide)
        obs, names, legal = payment._read(pool)
        assert int(obs["global_player"][0, 7]) == (6 if v == 2 else 5)
        plays = [p for n, p in zip(names, legal, strict=True) if n.startswith("Play ") and "riftbound:ruin-runner" in n]
        assert len(plays) == (2 if v == 2 else 0)
        if plays:
            g0._send(pool, plays[0])
            after = payment._read(pool)
            replay_native(pool, {**record, "history": [*record["history"], hide, plays[0]]})
            rerun = payment._read(pool)
            assert payment._digest(after[0], after[2]) == payment._digest(rerun[0], rerun[2])


def test_v2_fountain_includes_manual_prefix(ext, pack_path, decks_dir):
    """历史前缀含独立资源操作，V2 原生对局可恢复并在同一状态切换 AI 投影。"""
    raw = g0._pool(ext, pack_path, decks_dir, Feat4Rules())
    record = dict(decks=["manila-07", "manila-12"], seed=307, first_seat=0, history=[])
    replay_native(raw, record)
    for _ in range(20):
        moves = raw.tactical_actions_for_slots([0], 0.65, 0.05)
        record["history"].append(np.asarray(moves[0][1]).tolist())
        raw.step(moves)
    rules = Feat4Rules(True, True, 2, False)
    pool = g0._pool(ext, pack_path, decks_dir, rules)
    row, _ = payment._run(pool, {**record, "action_rules": rules.metadata()}, [], None)
    assert len(row["ready"]) == 3 and row["janna"] and "janna_submitted" in row
    replay_native(pool, {**record, "action_rules": rules.metadata()})
    pool.diagnostic_rune_projection(True)
    for step in row["trace"]:
        assert step["wire"] in payment._read(pool)[2]
        g0._send(pool, step["wire"])
    assert any("janna-savior" in n for n in payment._read(pool)[1])


def test_independent_fork_evidence_is_reproducible():
    """标签同时绑定首招、独立世界、公开根与逐局结果"""
    stats = dict(seed=100, games=1, screen=6, screen_min=2, confirm=32)
    row = dict(
        accepted=True,
        seed=100,
        actor=0,
        root_sha256="root",
        arms=[_path(5), _path(1)],
        own_chain=False,
        kind="response",
        preferred=0,
        category="hostile_save",
    )
    for k, start in (("screen", 1), ("confirm", 10)):
        seeds = list(range(start, start + stats[k]))
        outcomes = [[dict(winner=w, steps=1, error=None) for _ in seeds] for w in (0, 1)]
        hashes = [
            pairs.arm_digest("root", seeds, p, pairs.TACTICAL, r) for p, r in zip(row["arms"], outcomes, strict=True)
        ]
        row[k] = dict(seeds=seeds, results=outcomes, checksums=hashes, **pairs._difference(outcomes, 0))
    pairs._audit(row, stats)
    with pytest.raises(ValueError, match="reversed"):
        pairs._audit({**row, "preferred": 1}, stats)
    with pytest.raises(ValueError, match="digest"):
        pairs._audit({**row, "root_sha256": "other"}, stats)
    row["confirm"]["seeds"][0] = 1
    with pytest.raises(ValueError, match="duplicate"):
        pairs._audit(row, stats)


def test_crossplay_projection_checks_native_identity_and_restores_ballot(monkeypatch):
    class Pool:
        enabled = False
        mismatch = False

        def diagnostic_rune_projection(self, enabled):
            self.enabled = enabled

        def decode(self, slot, path):
            return ("option", [slot + int(self.mismatch and self.enabled)])

    pool, tally, calls = Pool(), Counter(), []

    def pick(pool, net, slots, mode, device, stats):
        calls.append((mode, pool.enabled))
        return {slot: [[0, 1]] for slot in slots}

    def choose(mode="learned_open", step=True, suppress=True):
        return crossplay._select(pool, None, [3], mode, None, tally, step=step, suppress=suppress)

    monkeypatch.setattr(crossplay, "_choose_v4", pick)
    choose("strict")
    choose(step=False, suppress=False)
    choose(suppress=False)
    assert choose() == {3: [[0, 1]]}
    assert calls == [("strict", False), ("learned_open", False), ("step", False), ("step", True)]
    assert not pool.enabled and tally["verified_projection"] == 1
    pool.mismatch = True
    with pytest.raises(ValueError, match="native identity"):
        choose()
    assert not pool.enabled
    monkeypatch.setattr(crossplay, "_choose_v4", lambda *args: {})
    with pytest.raises(ValueError, match="incomplete"):
        choose()
    assert not pool.enabled and tally["verified_projection"] == 1
