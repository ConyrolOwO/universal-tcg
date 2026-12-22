"""三份配方走正式入口校验，使用微型本地资产，不要求下载权重"""

import hashlib
import json
import os
import sys

import pytest
import yaml

from tcg_ai.common.assets import asset_path
from tcg_ai.common.cli import recipes, train, train_exploiter

MAIN = "main_p0_v7_pureB"
DE = "de_lora_pmd"
ME = "me_lora_pmd"


@pytest.fixture
def release(tmp_path, monkeypatch):
    for key in list(os.environ):
        if key.startswith("TCG_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("TCG_DATA_DIR", str(tmp_path))
    manifest = tmp_path / "manifests/riftbound/current.json"
    manifest.parent.mkdir(parents=True)
    anchors = ["M1_star_pureB", "M1_15h", "mainlineA_u10427", "armB_15gpuh"]

    def file(name):
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        return {"path": name, "sha256": hashlib.sha256(data).hexdigest()}

    sample = {
        "game_id": "riftbound",
        "pack": file("production.tcgpak"),
        "embeddings": file("bge.safetensors"),
        "models": [dict(file(key + ".safetensors"), model_id=key, pinned=True) for key in anchors],
        "league_anchors": anchors,
    }
    manifest.write_text(json.dumps(sample))
    return sample


@pytest.mark.parametrize("name", [MAIN, DE, ME])
def test_recipe_dry_run(release, tmp_path, capsys, monkeypatch, name):
    """复用真正的 CLI，校验覆盖顺序和 dry-run 不创建输出"""
    out = tmp_path / "no-run"
    monkeypatch.setattr(sys, "argv", ["train", "--recipe", name, "--dry-run", "--num-envs=4", "--out-dir", str(out)])
    (train if name == MAIN else train_exploiter).main()
    args = json.loads(capsys.readouterr().out)
    assert not out.exists()
    assert args["num_envs"] == 4 and args["payment_version"] == 2
    if name == MAIN:
        assert args["async_dual_stream"] and args["role_deficit_scheduler"]
        assert args["pub_vtrace_weight"] == 0.5 and args["pub_value_smoothing"] == 0.03
        assert (args["self_play_prob"], args["history_prob"], args["exploiter_prob"]) == (0.45, 0.2, 0.35)
        assert args["exploiter_eviction"] == "strength" and args["exploiter_hole_patch_prob"] == 0.1
        assert [p.split("=")[0] for p in args["external_anchor"]] == release["league_anchors"]
    else:
        assert args["use_lora"] and args["lora_rank"] == 16
        assert (args["beta_anc"], args["reg_sync_interval"], args["lr"]) == (0.02, 50, 1e-4)
        assert args["entropy_coef"] == args["entropy_floor"] == 0.005
        assert args["min_steps_before_grad"] == (350 if name == DE else 0)
        assert args["forced_deck"] == (["manila-09"] if name == DE else None)


@pytest.mark.parametrize(
    "name,overrides",
    [
        (DE, ["--min-steps-before-grad", "349"]),
        (DE, ["--entropy-floor", "0"]),
        (ME, ["--entropy-coef", "0.01"]),
        (ME, ["--no-use-lora"]),
        (ME, ["--forced-deck", "abc"]),
    ],
)
def test_recipe_rejects_shortcuts(name, overrides, release):
    with pytest.raises(SystemExit):
        train_exploiter.parse_args(["--recipe", name, *overrides])


@pytest.mark.parametrize("name", ["me_v3_stable", "de_v3_stable"])
def test_stable_recipe_defaults_and_overrides(name, release):
    """新配方仅启用 V3，保留显式命令行参数和 ME / DE 的构筑约束"""
    args = train_exploiter.parse_args(["--recipe", name])
    de = name.startswith("de")
    assert args.exploiter_v3 and args.use_lora and args.critic_full_finetune
    assert args.forced_deck == (["manila-09"] if de else None)
    assert args.kl_mode == "analytic_loss" and args.slot_schedule == "paired_stratified"
    assert args.entropy_coef == args.entropy_floor == 0.001
    assert args.online_probe_pairs == (72 if de else 128)
    assert args.online_probe_interval == 40 and args.holdout_pairs == 256
    assert (args.opponent_greedy_prob, args.opponent_temperature) == (0.7, 0.5)
    overridden = train_exploiter.parse_args(
        ["--no-use-lora", "--recipe", name, "--ema-tau=0", "--entropy-floor", "0", "--kl-mode", "reward_mc"]
    )
    assert not overridden.use_lora and overridden.ema_tau == overridden.entropy_floor == 0
    assert overridden.kl_mode == "reward_mc"
    if de:
        assert train_exploiter.parse_args(["--recipe", name, "--min-steps-before-grad=1"]).min_steps_before_grad == 1
    with pytest.raises(SystemExit):
        train_exploiter.parse_args(["--recipe", name, "--forced-deck", "one", "--forced-deck", "two"])


@pytest.mark.parametrize("name", [MAIN, DE, ME, "me_v3_stable", "de_v3_stable"])
def test_recipe_schema(name, release):
    spec = yaml.safe_load((recipes.RECIPES / (name + ".yaml")).read_text(encoding="utf-8"))
    worker = name != MAIN
    assert recipes._schema(spec, worker) == spec["options"]
    for bad in (
        dict(spec, version=True),
        dict(spec, game_id="ptcg"),
        dict(spec, options=dict(spec["options"], bad=True)),
        dict(spec, options=dict(spec["options"], payment_version="2")),
    ):
        with pytest.raises(ValueError):
            recipes._schema(bad, worker)


def test_recipe_resume_keeps_league_and_allows_explicit_override(release, tmp_path):
    source = tmp_path / "latest.pt"
    source.touch()
    args = train.parse_args(["--recipe", MAIN, "--resume", str(source), "--exploiter-hole-patch-prob=0"])
    assert args.init_checkpoint is None and args.exploiter_eviction is None and args.self_play_prob is None
    assert args.exploiter_hole_patch_prob == 0.0


def test_asset_priority_and_missing_diagnostics(release, tmp_path, monkeypatch):
    explicit = tmp_path / "current"
    explicit.touch()
    fallback = tmp_path / "env"
    fallback.touch()
    monkeypatch.setenv("TCG_PACK_PATH", str(fallback))
    assert asset_path("main_pack", explicit) == explicit and asset_path("main_pack") == fallback
    monkeypatch.delenv("TCG_PACK_PATH")
    assert asset_path("main_pack") == tmp_path / "production.tcgpak"
    with pytest.raises(FileNotFoundError) as caught:
        asset_path("main_pack", tmp_path / "missing")
    assert all(s in str(caught.value) for s in ("main_pack", release["pack"]["sha256"], str(tmp_path)))
