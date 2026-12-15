"""以小型 CPU 快照核对监考、纯策略和搜索评测入口的规则与模型配置。"""

import json
import sys
from collections import defaultdict
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import pytest

from tcg_ai.v4 import V4ModelConfig
from tcg_ai.v4.checkpoint import save_v4_inference_safetensors
from tcg_ai.v4.rules import Feat4Rules
from tcg_ai.v4.training.runtime import ROOT, build_model


@pytest.mark.parametrize(
    ("options", "rules", "summary", "own", "compat"),
    [
        ([], Feat4Rules(), False, False, False),
        (["--payment-version", "1", "--fold-equivalent-runes"], Feat4Rules(True, False, 1), True, False, False),
        (["--payment-version", "2"], Feat4Rules(payment_version=2), True, True, False),
        (
            ["--payment-version", "2", "--no-suppress-basic-runes"],
            Feat4Rules(payment_version=2, suppress_basic_runes=False),
            True,
            True,
            True,
        ),
        (["--suppress-basic-runes"], Feat4Rules(suppress_basic_runes=True), False, False, False),
    ],
)
def test_arena_snapshot_and_rules(monkeypatch, tmp_path, options, rules, summary, own, compat):
    """实际读写小型公开快照和监考 JSON，替换环境、对局和子进程，核对两种加载器"""
    monkeypatch.syspath_prepend(str(ROOT / "ai/scripts/v4"))
    watch = import_module("watch_v4_arena_every_1000")
    policy = import_module("eval_v4_policy_arena")
    arena = import_module("eval_v4_arena")
    small = V4ModelConfig.tiny(d_model=32, d_ff=64, nhead=2, encoder_layers=1, decoder_layers=1)
    cfg = replace(small, use_deck_summary=summary, own_deck_only=own)
    pool = SimpleNamespace(card_ids=["a", "b"], card_struct_features=lambda: None, deck_ids=["d"], **rules.metadata())
    model, meta = build_model(pool, SimpleNamespace(device="cpu", embeddings=None), model_config=cfg)
    snapshot = tmp_path / "snapshots/rnad_u001000.inference.safetensors"
    save_v4_inference_safetensors(snapshot, model, card_ids=pool.card_ids, **meta)

    def make_pool(*args, **kwargs):
        assert kwargs == {
            "known_to_viewer": True,
            **rules.pool_kwargs(),
            **({"use_deck_summary": True} if summary else {}),
        }
        return pool

    def evaluate(cmd, *, env, check):
        assert check and cmd[-2:] == ["--device", "cpu"]
        with monkeypatch.context() as patch:
            patch.setattr(sys, "argv", [*cmd[1:], *(["--compat-load"] if compat else [])])
            policy.main()

    monkeypatch.setattr(policy, "bridge", lambda **kw: SimpleNamespace(Feat4EnvPool=make_pool))
    monkeypatch.setattr(policy, "_build_config", lambda tier: small)
    monkeypatch.setattr(policy, "run_arena", lambda *args, **kw: defaultdict(int))
    monkeypatch.setattr(watch.subprocess, "run", evaluate)
    common = ["--pack", "p", "--decks", "d", "--device", "cpu", *options]
    monkeypatch.setattr(sys, "argv", ["watch", "--stage2-dir", str(tmp_path), "--once", *common])
    watch.main()
    row = json.loads((tmp_path / "evals/arena_every_1000.jsonl").read_text(encoding="utf8"))
    assert ("action_rules" in row) == (summary or rules != Feat4Rules())
    assert Feat4Rules.from_replay(row) == rules
    assert row.get("use_deck_summary", False) is summary and row.get("own_deck_only", False) is own
    with pytest.raises(ValueError, match="action_rules mismatch"):
        watch._pending_snapshots(tmp_path / "snapshots", tmp_path / "evals", 1000, replace(rules, skip_forced=True))

    monkeypatch.setattr(arena, "setup", lambda *a, **kw: (None, pool))
    monkeypatch.setattr(arena, "_series", lambda *a: {})
    monkeypatch.setattr(sys, "argv", ["arena", "--checkpoint", str(snapshot), "--out-dir", str(tmp_path), *common])
    arena.main()
    report = json.loads((tmp_path / "arena.json").read_text(encoding="utf8"))
    assert Feat4Rules.from_replay(report) == rules
    assert report.get("use_deck_summary", False) is summary and report.get("own_deck_only", False) is own


def test_watcher_limits_device_query(monkeypatch):
    """用模拟查询验证只请求明确允许的物理卡，缺失卡不作为候选"""
    monkeypatch.syspath_prepend(str(ROOT / "ai/scripts/v4"))
    watch = import_module("watch_v4_arena_every_1000")

    def query(cmd, *, text):
        assert text and "--id=1,2,3" in cmd
        return "1, 4096\n3, 8192\n"

    monkeypatch.setattr(watch.subprocess, "check_output", query)
    assert watch._pick_eval_gpu([1, 2, 3], 3500) == 3
    assert watch._pick_eval_gpu([1, 2, 3], 9000) is None
    with pytest.raises(ValueError):
        watch._pick_eval_gpu([], 3500)
