"""仅依赖 V136、赛事构筑和 feat4 扩展的 G0 实包动作回归"""

import argparse
import json

import pytest

from tcg_ai.common.features.rules import Feat4Rules, add_rule_arguments, replay_native
from tcg_ai.games.riftbound.evaluation import heuristic_arena
from tcg_ai.games.riftbound.evaluation.diagnostics.g0_config import audit_lines, audit_split
from tcg_ai.games.riftbound.evaluation.diagnostics.payment import audit_payment


def test_g0_arena_rules_and_recording(ext, pack_path, decks_dir, monkeypatch):
    """完整对局逐步录制和重放，拒绝错版本、缺字段及冲突配置"""
    cli = argparse.ArgumentParser()
    add_rule_arguments(cli)
    assert Feat4Rules.from_args(cli.parse_args([])) == Feat4Rules()
    for alias in ("--fold-equivalent-runes", "--unified-fold"):
        args = cli.parse_args([alias, "--skip-forced", "--payment-version", "1"])
        rules = Feat4Rules.from_args(args)
        assert rules == Feat4Rules(True, True, 1)
    args.seed, args.record_replays, args.device = 3000, True, "cpu"
    options = {"deadline_ms": 2000, **rules.search_options()}
    pool = ext.Feat4EnvPool(pack_path, decks_dir, 1, known_to_viewer=True, **rules.pool_kwargs())
    # 以现有无权重的原生策略代替网络，验证 arena 记录的双方请求可独立重放。
    monkeypatch.setattr(heuristic_arena, "_policy", lambda p, *_: (p.tactical_actions()[0][1], 2))
    row = heuristic_arena._series(ext, pool, None, args, "policy", "tactical", 1, 1, options, None)
    record = json.loads(json.dumps(row["replays"][0]))
    assert Feat4Rules.from_replay(record) == rules
    assert len(record["history"]) > row["requests"] > 0
    assert replay_native(pool, record) == record["winner"]
    with pytest.raises(ValueError, match="mismatch"):
        replay_native(pool, {**record, "action_rules": Feat4Rules(True, True, 0).metadata()})
    with pytest.raises(ValueError, match="invalid action_rules"):
        Feat4Rules.from_replay({"action_rules": {"skip_forced": True}})
    with pytest.raises(ValueError, match="inconsistent unified_fold"):
        Feat4Rules.from_replay({"action_rules": {**rules.metadata(), "unified_fold": False}})
    with pytest.raises(ValueError, match="payment_version"):
        ext.Feat4EnvPool(pack_path, decks_dir, 1, payment_version=3)
    with pytest.raises(ValueError, match="payment_version"):
        Feat4Rules.from_replay({"action_rules": {**rules.metadata(), "payment_version": 3}})


def test_g0_budapest_6001(ext, pack_path, decks_dir):
    """根、显式配置和默认继承采用相同折叠，后继也按环境重编码"""
    audit_split(ext, pack_path, decks_dir)


def test_g0_native_lines_and_response_windows(ext, pack_path, decks_dir):
    """58 条线路的 754 个原生观察一致，348 次响应窗口全部重开"""
    audit_lines(ext, pack_path, decks_dir)


def test_g0_versioned_payment(ext, pack_path, decks_dir, monkeypatch):
    """旧环境变量无效，同进程两版各 66 路保留手动分支和跨路径历史差异"""
    monkeypatch.setenv("TCG_V5_OVERLAP_PAYMENT", "1")
    summary = audit_payment(ext, pack_path, decks_dir)
    assert [row["trace_sha256"] for row in summary["path_comparisons"]] == [
        "8087f1dfce62c5deb9db664a81a19d381e0ae7f5d0ded883671794bf235d52d6",
        "a97fd6cbe09e971213f7e1a154d88c189b279604d470389e0ec540d8a8d11290",
    ]
