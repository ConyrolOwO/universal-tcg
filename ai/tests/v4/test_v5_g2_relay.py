"""G2 在线接力从真实 V4.5 权重到归档、恢复和自动监考的 CPU 集成测试。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tcg_ai.v4.training.runtime import inference_config

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "ai/scripts/v4"
WEIGHT = ROOT / "runs/v4_base_feat4_3x4090/stage2_v45_relay_u12k/snapshots/rnad_u005000.inference.safetensors"
EMBED = (
    ROOT.parent
    / "tcg_database_v2/embeddings/riftbound_2026-11-29_standard_v136_tournament-validation_bge-m3-1024d.safetensors"
)


@pytest.mark.parametrize("flag", [True, False, "true"])
def test_gate_metadata_mismatch_rejected(tmp_path, flag):
    """拒绝元数据和实际门参数不一致的快照"""
    path = tmp_path / "bad.safetensors"
    tensors = {"encoder.deck_gate": torch.zeros(())} if not flag else {}
    save_file(
        tensors,
        path,
        metadata={"feat_abi_version": "feat4", "model_config_json": json.dumps({"use_deck_summary": flag})},
    )
    with pytest.raises(ValueError, match="deck summary"):
        inference_config(path)


def _run(script, args, out, *, mismatch=False):
    proc = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS / script), *map(str, args)],
        cwd=ROOT,
        env=dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", RAYON_NUM_THREADS="2", PYTHONUTF8="1"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf8",
        errors="replace",
        timeout=900,
    )
    out.write_text(proc.stdout, encoding="utf8")
    if mismatch:
        assert proc.returncode and "use_deck_summary mismatch" in proc.stdout, proc.stdout[-1600:]
    else:
        assert proc.returncode == 0, proc.stdout[-2400:]


def _check(path, update):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    assert state["update"] == update
    assert state["model_config"]["use_deck_summary"] is state["use_deck_summary"] is True
    assert state["action_rules"]["payment_version"] == 1 and state["action_rules"]["fold_equivalent_runes"]
    assert "encoder.deck_gate" in state["model"] and "encoder.deck_gate" in state["exploiter"]["model"]
    assert state["model"]["encoder.deck_gate"].abs().item() > 0
    assert state["all_pass_aux"]["head"]
    aux = state["consequence_aux"]
    assert len(aux["pools"]) == 1 and len(aux["pools"][0]["counts"]) == 4
    attempts = aux["pools"][0]["stats"]["attempted"]
    assert aux["head"] and aux["optimizer"]["state"]
    steps = max(int(x["step"]) for x in aux["optimizer"]["state"].values())
    return attempts, steps


def test_u5k_g2_train_resume_export_watcher(pack_path, decks_dir, tmp_path):
    """使用本机实包和 u5000 跑主训、对抗体、在线双头、存档、断点及监考"""
    if not WEIGHT.is_file() or not EMBED.is_file():
        pytest.skip("需要本地 relay u005000 和 V136 卡文向量")
    assert not inference_config(WEIGHT).use_deck_summary
    stage = tmp_path / "relay"
    cuda = os.environ.get("TCG_G2_TEST_CUDA") == "1"
    common = [
        "--pack",
        pack_path,
        "--decks",
        decks_dir,
        "--embeddings",
        EMBED,
        "--device",
        "cuda" if cuda else "cpu",
        "--fold-equivalent-runes",
        "--payment-version",
        "1",
    ]
    opts = [
        *common,
        "--tier",
        "base",
        "--out-dir",
        stage,
        "--num-envs",
        "4",
        "--unroll-steps",
        "6",
        "--learner-chunk-steps",
        "2",
        "--enable-league",
        "--exploiter-update-ratio",
        "0.5",
        "--exploiter-reset-interval",
        "1",
        "--exploiter-freeze-target",
        "--snapshot-interval",
        "2",
        "--checkpoint-interval",
        "2",
        "--archive-checkpoint-interval",
        "2",
        "--snapshot-gpu-cache",
        "1",
        "--log-interval",
        "1",
        "--bc-kl-weight",
        "0",
        "--value-batch",
        "4",
        "--pub-value-mode",
        "hybrid",
        "--use-deck-summary",
        "--deck-gate-lr-mult",
        "5",
        "--online-consequence",
        "--consequence-aux-weight",
        "0.2",
        "--consequence-sample-prob",
        "1",
        "--consequence-neutral-keep",
        "1",
        "--consequence-min-ready",
        "1",
        "--consequence-interval",
        "1",
        "--consequence-batch",
        "4",
        "--consequence-lr-mult",
        "1.5",
        "--online-all-pass",
        "--all-pass-aux-weight",
        "0.25",
        "--online-all-pass-min-ready",
        "1",
        "--all-pass-interval",
        "1",
        "--all-pass-batch",
        "4",
        "--online-all-pass-neutral-keep",
        "1",
    ]
    script = "train_v4_stage2_rnad.py"
    if cuda:
        opts.append("--bf16")
    _run(script, [*opts, "--total-updates", "2", "--init-checkpoint", WEIGHT], tmp_path / "first.log")
    latest = stage / "latest.pt"
    previous = _check(latest, 2)
    assert previous == _check(stage / "checkpoints/ckpt_u000002.pt", 2)
    resume = [*opts, "--resume", latest, "--total-updates", "4"]
    bad = [x for x in resume if x != "--use-deck-summary"]
    bad[bad.index("--deck-gate-lr-mult") + 1] = "1"
    _run(script, bad, tmp_path / "mismatch.log", mismatch=True)
    _run(script, resume, tmp_path / "resume.log")
    current = _check(latest, 4)
    assert current == _check(stage / "checkpoints/ckpt_u000004.pt", 4)
    assert all(x > y for x, y in zip(current, previous, strict=True))
    rows = [json.loads(line) for line in (stage / "metrics.jsonl").read_text(encoding="utf8").splitlines()]
    assert [r["update"] for r in rows] == [1, 2, 3, 4]
    assert all(r["error_games"] == 0 and len(r["online_consequence_counts"]) == 4 for r in rows)
    assert any(r["loss_consequence_aux"] > 0 for r in rows)
    exports = list((stage / "snapshots").glob("*.inference.safetensors"))
    assert any(p.name.startswith("exploiter_") for p in exports)
    with safe_open(WEIGHT, framework="pt") as base:
        keys = set(base.keys()) | {"encoder.deck_gate"}
    for path in [*exports, stage / "stage2_rnad.inference.safetensors"]:
        assert inference_config(path).use_deck_summary
        with safe_open(path, framework="pt") as f:
            assert set(f.keys()) == keys
            if path.name == "rnad_u000000.inference.safetensors":
                assert f.get_tensor("encoder.deck_gate").item() == 0
    _run(
        "watch_v4_arena_every_1000.py",
        [
            *common,
            "--stage2-dir",
            stage,
            "--every",
            "4",
            "--num-pairs",
            "1",
            "--num-envs",
            "2",
            "--once",
            *(["--gpu-pool", "0", "--min-free-mib", "1024"] if cuda else []),
        ],
        tmp_path / "watch.log",
    )
    entry = json.loads((stage / "evals/arena_every_1000.jsonl").read_text(encoding="utf8"))
    assert entry["use_deck_summary"] and entry["update"] == 4 and not entry["errors"]
    assert entry["action_rules"]["payment_version"] == 1 and entry["action_rules"]["fold_equivalent_runes"]


def test_u5k_deck_privacy(ext, pack_path, decks_dir, monkeypatch, tmp_path):
    """核验旧权重升档和闭表换构筑，覆盖双方视角及确定化子节点"""
    if not WEIGHT.is_file() or not EMBED.is_file():
        pytest.skip("需要本地 relay u005000 和 V136 卡文向量")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import v5_g1_deck

    def make_pool(ext, public, enabled):
        return ext.Feat4EnvPool(
            pack_path,
            decks_dir,
            1,
            known_to_viewer=public,
            use_deck_summary=enabled,
            payment_version=1,
            fold_equivalent_runes=True,
        )

    monkeypatch.setattr(v5_g1_deck, "WEIGHT", WEIGHT)
    monkeypatch.setattr(v5_g1_deck, "_env", make_pool)
    result = v5_g1_deck.audit_decks(ext, seeds=(100, 101, 102, 103))
    rows = result["rows"]
    assert len(rows) == 48 and all(max(r["hot"].values()) == 0 for r in rows)
    assert all(max(r["swap"].values()) == 0 for r in rows if not r["public"])
    assert all(min(r["swap"].values()) > 0 for r in rows if r["public"])
    (tmp_path / "privacy.json").write_text(json.dumps(result, indent=2), encoding="utf8")
