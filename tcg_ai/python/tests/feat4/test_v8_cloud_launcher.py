"""V8 云端训练一键编排与硬安全门禁启动器（v8_cloud_launcher.py）回归测试。"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from tcg_ai.games.riftbound.recipes import v8_cloud_launcher as launcher


def _mock_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    for key in list(os.environ):
        if key.startswith("TCG_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("TCG_DATA_DIR", str(tmp_path))
    manifest = tmp_path / "manifests/riftbound/current.json"
    manifest.parent.mkdir(parents=True)
    anchors = ["M1_star_pureB", "M1_15h", "mainlineA_u10427", "armB_15gpuh"]

    def make_file(name: str) -> dict[str, str]:
        data = name.encode()
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return {"path": name, "sha256": hashlib.sha256(data).hexdigest()}

    sample = {
        "game_id": "riftbound",
        "pack": make_file("production.tcgpak"),
        "embeddings": make_file("bge.safetensors"),
        "models": [dict(make_file(key + ".safetensors"), model_id=key, pinned=True) for key in anchors],
        "league_anchors": anchors,
        "regression": {"e5_holdout": make_file("replays/e5/holdout_flips.json")},
    }
    manifest.write_text(json.dumps(sample), encoding="utf-8")
    decks = tmp_path / "decks"
    decks.mkdir()
    latest = tmp_path / "latest.pt"
    latest.write_bytes(b"ckpt")
    return {
        "pack": tmp_path / "production.tcgpak",
        "embeddings": tmp_path / "bge.safetensors",
        "decks": decks,
        "initial_target": tmp_path / "M1_star_pureB.safetensors",
        "resume": latest,
    }


def test_default_4090_bundle_all_plans_pass_real_parse_args_and_isolation():
    """验证标准 4090-2 Plan A–E（含 R-Elo 守护与 V8.5 CoT）全量通过真实 parse_args、内存 env 与卡核零冲突校验"""
    jobs, report = launcher.build_default_4090_bundle()
    assert report["status"] == "PASS"
    assert report["job_count"] == 7
    assert report["allocated_gpus"] == [2, 3, 4, 5, 6]
    assert report["host_occupied_gpus"] == [0, 1, 7]

    by_id = {j.plan_id: j for j in jobs}
    assert set(by_id) == {
        "plan_a_main",
        "plan_a_watcher",
        "plan_b_exploiter",
        "plan_c_distill",
        "plan_d_scorecard",
        "plan_d_audit",
        "plan_e_v85_cot",
    }

    # 校验全部作业强制包含内存防碎片与 CUDA_VISIBLE_DEVICES 环境变量。
    for job in jobs:
        assert job.env["MALLOC_MMAP_THRESHOLD_"] == "268435456"
        assert job.env["MALLOC_TRIM_THRESHOLD_"] == "-1"
        assert "CUDA_VISIBLE_DEVICES" in job.env
        cmd = job.shell_command()
        assert "MALLOC_MMAP_THRESHOLD_=268435456" in cmd
        assert "MALLOC_TRIM_THRESHOLD_=-1" in cmd
        assert "CUDA_VISIBLE_DEVICES=" in cmd
        assert "taskset -c " in cmd

    # 核对四大核心计划关键超参完整存在。
    a_argv = by_id["plan_a_main"].argv
    assert "--smooth-terminal-only" in a_argv
    assert "--enable-raw-head" in a_argv
    assert "--pub-priv-raw-blend" in a_argv and "--value-residual-max-grad-norm" in a_argv
    assert "--endgame-bank-jsonl" in a_argv and "--endgame-mix-prob" in a_argv

    b_argv = by_id["plan_b_exploiter"].argv
    assert "--hotstart-latest-main" in b_argv and "--focus-decks" in b_argv
    assert "--microbatch-accumulate" in b_argv and "--overlap-accumulation" in b_argv

    c_argv = by_id["plan_c_distill"].argv
    assert "--value-head-residual-dim" in c_argv and "--value-residual-lr-scale" in c_argv
    assert "--warm-early-stop-spec-acc" in c_argv

    d_sc_argv = by_id["plan_d_scorecard"].argv
    d_au_argv = by_id["plan_d_audit"].argv
    assert "--weights" in d_sc_argv and "--out-json" in d_sc_argv
    assert "--relo-jsonl" in d_au_argv and "--scorecard-json" in d_au_argv

    e_job = by_id["plan_e_v85_cot"]
    assert "--disable-window-residual" in e_job.argv
    assert "--nontrivial-eval-filter" in e_job.argv
    assert "--adapter-filename" in e_job.argv and "cot_v8_adapter.safetensors" in e_job.argv
    assert any("TCG_COT_ADAPTER_PATH=" in note for note in e_job.notes)


def test_hard_safety_gates_reject_gpu_cpu_env_watcher_and_cli_violations():
    """验证硬安全门禁对 GPU 冲突、他人卡冲突、CPU 核重叠、缺内存 env、守护漏锁与非法 CLI 参数逐项拒收"""
    jobs, _ = launcher.build_default_4090_bundle()
    by_id = {j.plan_id: j for j in jobs}

    # 1) 两作业争抢同一物理 GPU -> ValueError。
    dup_gpu_b = replace(
        by_id["plan_b_exploiter"],
        resources=replace(by_id["plan_b_exploiter"].resources, gpus=(3,)),
        env={**by_id["plan_b_exploiter"].env, "CUDA_VISIBLE_DEVICES": "3"},
    )
    with pytest.raises(ValueError, match="GPU overlap on GPU 3"):
        launcher.validate_launch_bundle([by_id["plan_a_main"], dup_gpu_b], host_occupied_gpus=(0, 1, 7))

    # 2) 触碰宿主机他人占用卡 -> ValueError。
    with pytest.raises(ValueError, match="host_occupied_gpus"):
        launcher.validate_launch_bundle([by_id["plan_b_exploiter"]], host_occupied_gpus=(4,))

    # 3) 多任务物理 CPU 核范围重叠 -> ValueError。
    overlap_cpu_b = replace(
        by_id["plan_b_exploiter"],
        resources=replace(by_id["plan_b_exploiter"].resources, cpu_cores="28-43"),
    )
    with pytest.raises(ValueError, match="CPU core overlap"):
        launcher.validate_launch_bundle([by_id["plan_a_main"], overlap_cpu_b], host_occupied_gpus=(0, 1, 7))

    # 4) 缺失强制 MALLOC_MMAP_THRESHOLD_ / CUDA_VISIBLE_DEVICES -> ValueError。
    bad_env = dict(by_id["plan_b_exploiter"].env)
    bad_env.pop("MALLOC_MMAP_THRESHOLD_")
    with pytest.raises(ValueError, match="MALLOC_MMAP_THRESHOLD_"):
        launcher.validate_launch_bundle([replace(by_id["plan_b_exploiter"], env=bad_env)])

    # 5) R-Elo 守护漏锁主网 GPU -> ValueError。
    bad_watcher = replace(
        by_id["plan_a_watcher"],
        resources=replace(by_id["plan_a_watcher"].resources, forbid_gpus=(0, 1, 7)),
    )
    with pytest.raises(ValueError, match="plan_a_watcher --forbid-gpus"):
        launcher.validate_launch_bundle([by_id["plan_a_main"], bad_watcher], host_occupied_gpus=(0, 1, 7))

    # 6) 注入非法 CLI 参数（含 Plan A 与 Plan E）-> 真实 parse_args 拒收。
    bad_cli = replace(by_id["plan_a_main"], argv=(*by_id["plan_a_main"].argv, "--unknown-bogus-flag"))
    with pytest.raises(ValueError, match="CLI parse_args failed"):
        launcher.validate_launch_bundle([bad_cli], host_occupied_gpus=(0, 1, 7))

    bad_plan_e_cli = replace(by_id["plan_e_v85_cot"], argv=(*by_id["plan_e_v85_cot"].argv, "--nonexistent-cot-flag"))
    with pytest.raises(ValueError, match="CLI parse_args failed"):
        launcher.validate_launch_bundle([bad_plan_e_cli], host_occupied_gpus=(0, 1, 7))

    # 7) Plan E 与并发的 Plan B 争抢 GPU 4 或物理 CPU 核 -> ValueError。
    clash_e_gpu = replace(
        by_id["plan_e_v85_cot"],
        resources=replace(by_id["plan_e_v85_cot"].resources, gpus=(4,)),
        env={**by_id["plan_e_v85_cot"].env, "CUDA_VISIBLE_DEVICES": "4"},
    )
    with pytest.raises(ValueError, match="GPU overlap on GPU 4"):
        launcher.validate_launch_bundle([by_id["plan_b_exploiter"], clash_e_gpu], host_occupied_gpus=(0, 1, 7))

    clash_e_cpu = replace(
        by_id["plan_e_v85_cot"],
        resources=replace(by_id["plan_e_v85_cot"].resources, cpu_cores="50-65"),
    )
    with pytest.raises(ValueError, match="CPU core overlap"):
        launcher.validate_launch_bundle([by_id["plan_b_exploiter"], clash_e_cpu], host_occupied_gpus=(0, 1, 7))


def test_bundle_paths_follow_remote_data_root():
    """默认资产跟随远端数据根，显式指定的路径和关闭选项优先"""
    jobs, _ = launcher.build_default_4090_bundle(tcg_data_dir="external/data/")
    commands = "\n".join(job.shell_command() for job in jobs)
    for folder in ("packs", "embeddings", "models", "runs", "endgame"):
        assert f"external/data/{folder}/" in commands
    assert "../data/" not in commands
    jobs, _ = launcher.build_default_4090_bundle(pack="custom.tcgpak", endgame_bank_jsonl=None)
    assert "custom.tcgpak" in jobs[0].argv
    assert "--endgame-bank-jsonl" not in jobs[0].argv


def test_full_recipe_asset_validation_and_smoke_cli_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """验证带真实资产的 --recipe 端到端 parse_args 校验与 --smoke Markdown/JSON 导出"""
    assets = _mock_release(tmp_path, monkeypatch)
    plan_a_main, plan_a_watcher = launcher.build_plan_a_human_bc_v2(
        run_dir=str(tmp_path / "run"),
        pack=str(assets["pack"]),
        decks=str(assets["decks"]),
        embeddings=str(assets["embeddings"]),
        tcg_data_dir=str(tmp_path),
        resume_ckpt=str(assets["resume"]),
        use_recipe=True,
    )
    plan_b = launcher.build_plan_b_exploiter_worst5(
        run_dir=str(tmp_path / "run"),
        pack=str(assets["pack"]),
        decks=str(assets["decks"]),
        embeddings=str(assets["embeddings"]),
        initial_target=str(assets["initial_target"]),
        scorecard_json=str(tmp_path / "scorecard.json"),
        tcg_data_dir=str(tmp_path),
        use_recipe=True,
    )
    # 带 validate_recipe_assets=True 时，--recipe v8_value_fixed_rl 与 exploiter_fast_worst5 直接过完整 parse_args！
    report = launcher.validate_launch_bundle(
        [plan_a_main, plan_a_watcher, plan_b],
        host_occupied_gpus=(0, 1, 7),
        validate_recipe_assets=True,
    )
    assert report["status"] == "PASS" and report["job_count"] == 3

    out_md = tmp_path / "handbook.md"
    out_json = tmp_path / "handbook.json"
    launcher.main(["--smoke", "--out-md", str(out_md), "--out-json", str(out_json)])
    stdout = capsys.readouterr().out
    assert "# V8 云端训练一键编排与安全门禁启动手册" in stdout
    assert "plan_a_main" in stdout and "plan_d_audit" in stdout and "plan_e_v85_cot" in stdout
    assert "TCG_COT_ADAPTER_PATH=" in stdout
    assert out_md.is_file() and out_json.is_file()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["report"]["status"] == "PASS" and len(saved["jobs"]) == 7
