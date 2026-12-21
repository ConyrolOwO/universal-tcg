"""通过正式 CLI 在 CPU 验收两种克星配方和异构模型同发牌换席"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

from tcg_ai.common.assets import CONFIG_DIR, REPO_ROOT, asset_path, decks_dir, load_release, release_entry
from tcg_ai.common.features.contracts import compute_file_sha256


def _run(module: str, args: list, log: Path) -> str:
    command = [sys.executable, "-B", "-m", f"tcg_ai.common.{module}", *map(str, args)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
    with log.open("x", encoding="utf-8") as stream:
        print(json.dumps(command, ensure_ascii=False), file=stream, flush=True)
        process = subprocess.run(command, cwd=REPO_ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    text = log.read_text(encoding="utf-8")
    if process.returncode:
        raise RuntimeError(f"{module} 退出码 {process.returncode}，详见 {log}\n{text[-2000:]}")
    return text


def _steps(text: str) -> list[dict]:
    if not all(value in text for value in ("device=cpu", "lora=r16", "beta_anc=0.02(sync=50)", "warmup=0 ")):
        raise AssertionError("未确认 CPU、LoRA r16、PMD 或关闭 Critic 预热")
    steps = []
    for line in text.splitlines():
        if match := re.search(r"\bs(\d+)/2\]", line):
            values = dict(re.findall(r"\b(\w+)=([^\s]+)", line))
            metrics = {key: float(values[key]) for key in ("lr", "kl_init", "z", "pol", "priv", "ent", "ess")}
            if not all(map(math.isfinite, metrics.values())) or metrics["lr"] <= 0 or metrics["ent"] != 0.005:
                raise AssertionError(f"更新指标异常 {line}")
            if int(values["err"]) or int(values["cap"]):
                raise AssertionError(f"更新中有异常或超限 {line}")
            steps.append({"step": int(match[1]), **metrics})
    if [step["step"] for step in steps] != [1, 2]:
        raise AssertionError("未记录连续两次训练更新")
    return steps


def _weights(target: Path, final: Path, parent_sha: str) -> int:
    # 文件元数据和序列化顺序也可能改变摘要，必须检查实际公开网络参数。
    changed = 0
    with safe_open(str(target), framework="np") as origin, safe_open(str(final), framework="np") as export:
        if export.metadata().get("parent_sha256") != parent_sha or origin.keys() != export.keys():
            raise AssertionError(f"母本摘要或公开网络参数名不一致 {final}")
        for key in origin.keys():
            before, after = origin.get_tensor(key), export.get_tensor(key)
            if before.shape != after.shape or before.dtype != after.dtype or not np.isfinite(after).all():
                raise AssertionError(f"导出参数 {key} 维度、类型或数值异常")
            changed += int(not np.array_equal(before, after))
    if not changed:
        raise AssertionError(f"两步后没有公开策略参数发生变化 {final}")
    return changed


def _worker(kind: str, output: Path, common: list, target: Path, parent_sha: str) -> dict:
    recipe = (CONFIG_DIR.parent / "recipes" / f"{kind}_lora_pmd.yaml").resolve(strict=True)
    directory = output / kind
    final = directory / "final.inference.safetensors"
    args = [
        "--recipe",
        recipe,
        "--out-dir",
        directory,
        "--graduates-dir",
        directory / "graduates",
        "--initial-target",
        target,
        "--export-final-path",
        final,
        *common,
        *"""--num-envs 8 --unroll-steps 4 --learner-chunk-steps 2 --grad-accum-steps 1
        --critic-warmup-steps 0 --max-generations 1 --max-steps-per-gen 2 --log-interval 1""".split(),
    ]
    log = output / f"{kind}.log"
    steps = _steps(_run("cli.train_exploiter", args, log))
    history = directory / f"{kind}_history.jsonl"
    (row,) = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines() if line.strip()]
    if (
        row["worker_kind"] != kind.upper()
        or row["generation"] != 1
        or row["steps"] != 2
        or row["target_name"] != target.name
        or row["error_games"] != 0
        or row["cap_games"] != 0
        or not math.isfinite(row["kl_to_init"])
        or bool(row["forced_deck_id"]) != (kind == "de")
        or row["admitted"]
    ):
        raise AssertionError(f"克星历史不符合两步冒烟条件 {row}")
    return {
        "recipe": recipe.relative_to(REPO_ROOT).as_posix(),
        "recipe_sha256": compute_file_sha256(recipe),
        "log": log.name,
        "updates": steps,
        "history": row,
        "changed_tensors": _weights(target, final, parent_sha),
        "final_sha256": compute_file_sha256(final),
    }


def _arena(output: Path, common: list, target: Path, opponent: Path, hashes: dict) -> dict:
    path = output / "arena.json"
    args = [
        "--weights",
        target,
        "--opponent-weights",
        opponent,
        "--out-json",
        path,
        *common,
        *"--num-envs 2 --num-pairs 1 --greedy --max-steps 4096 --seed 20261210".split(),
        *"--payment-version 2 --suppress-basic-runes --fold-equivalent-runes".split(),
    ]
    _run("evaluation.arena", args, output / "arena.log")
    row = json.loads(path.read_bytes())
    if (
        row["mode"] != "heterogeneous_swap_seat"
        or row["sha256"] != {"candidate": hashes["M1_star_pureB"], "opponent": hashes["armB_15gpuh"]}
        or row["scheduled_games"] != 2
        or row["valid_games"] != 2
        or row["deal_clusters"] != 1
        or row["wins"] + row["losses"] != 2
        or row["pair_0_1_2"] != [int(wins == row["wins"]) for wins in range(3)]
        or row["seat0_winrate"] + row["seat1_winrate"] != row["wins"]
        or row["error_games"] != 0
        or row["cap_games"] != 0
        or row["model_decisions"] <= 0
    ):
        raise AssertionError(f"换席验收未通过，详见 {path}")
    return {key: value for key, value in row.items() if key != "per_deck"}


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="新建的本次验收输出目录")
    output = parser.parse_args().out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    release = load_release()
    files = {}
    hashes = {}
    for key in ("main_pack", "embeddings", "M1_star_pureB", "armB_15gpuh"):
        files[key] = asset_path(key, release=release).resolve()
        hashes[key] = compute_file_sha256(files[key])
        if hashes[key] != release_entry(release, key)["sha256"]:
            raise ValueError(f"发行摘要不符 {key} {files[key]}")
    common = [
        "--device",
        "cpu",
        "--pack",
        files["main_pack"],
        "--embeddings",
        files["embeddings"],
        "--decks",
        decks_dir().resolve(),
    ]
    target = files["M1_star_pureB"]
    report = {"device": "cpu", "git_sha": release["git_sha"], "inputs": hashes}
    for kind in ("me", "de"):
        report[kind] = _worker(kind, output, common, target, hashes["M1_star_pureB"])
        print(f"{kind.upper()} 完成两步，0 err / 0 cap", flush=True)
    report["arena"] = _arena(output, common, target, files["armB_15gpuh"], hashes)
    result = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (output / "smoke.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    _main()
