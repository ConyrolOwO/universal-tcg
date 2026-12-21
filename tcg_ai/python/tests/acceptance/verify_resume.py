"""用真实生产断点核对恢复时的逐位一致性，并完成两步 CPU 双流更新。

每次只验一个输入。用独立输出目录重建测试联赛，避免访问断点中原机器的历史快照路径。
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from tcg_ai.common.assets import asset_path, decks_dir, load_release, release_entry
from tcg_ai.common.cli import train

ANCHORS = ("mainlineA_u10427", "M1_star_pureB", "M1_15h", "armB_15gpuh")
MOMENTS = ("exp_avg", "exp_avg_sq")
PRODUCTION = {"M1_star_pureB_resume": 8306, "nemesis_p0_u8700": 8700}


def _identical(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{name} 的形状或类型不一致")
    left = actual.detach().contiguous().reshape(-1).view(torch.uint8)
    right = expected.detach().contiguous().reshape(-1).view(torch.uint8)
    if not torch.equal(left, right):
        delta = (actual.double() - expected.double()).abs().max().item()
        raise AssertionError(f"{name} 恢复后字节不一致，max_abs_diff={delta}")


def _check_restore(saved, model, reg_net, critic, optimizer) -> dict:
    for key, module in (("model", model), ("reg_net", reg_net), ("critic", critic)):
        values = module.state_dict()
        if values.keys() != saved[key].keys():
            raise AssertionError(f"{key} 参数名不一致")
        for name, value in values.items():
            _identical(f"{key}.{name}", value, saved[key][name])

    before = saved["optimizer"]
    actual = optimizer.state_dict()
    # 参数 ID 会被 AdamW 按位置重新编号。额外从保存的网络键序核对每一槽真正绑定的参数。
    trunk, head = [], []
    for key, module in (("model", model), ("critic", critic)):
        params = dict(module.named_parameters())
        for name in saved[key]:
            if name in params:
                group = head if key == "model" and name.startswith("decoder.reranker.") else trunk
                group.append(id(params[name]))
    if [[id(p) for p in g["params"]] for g in optimizer.param_groups] != [trunk, head]:
        raise AssertionError("AdamW 动量未绑定到断点记录的参数顺序")
    for a, b in zip(actual["param_groups"], before["param_groups"], strict=True):
        if a["params"] != b["params"] or a.get("name") != b.get("name"):
            raise AssertionError("AdamW 参数分组或顺序不一致")
    if actual["state"].keys() != before["state"].keys() or len(actual["state"]) != 160:
        raise AssertionError(f"AdamW 应有 160 组状态，实际恢复 {len(actual['state'])} 组")
    for idx, state in actual["state"].items():
        expected = before["state"][idx]
        for key in (*MOMENTS, "step"):
            _identical(f"optimizer.state[{idx}].{key}", state[key], expected[key])
    return {
        "model_critic_reg_net_bitwise_equal": True,
        "adamw_states_equal": len(actual["state"]),
        "moment_tensors_equal": len(actual["state"]) * len(MOMENTS),
        "moment_max_abs_diff": 0.0,
        "step_counters_equal": len(actual["state"]),
    }


def _check_league(league: dict) -> dict:
    # 此处只核对反序列化后的配置，不对旧快照解引用。
    restored = train._league_from_dict(league).state_dict()
    keys = ("self_play_prob", "history_prob", "exploiter_prob", "exploiter_eviction_mode", "hole_patch_prob")
    for key in keys:
        if key in league and restored[key] != league[key]:
            raise AssertionError(f"联赛恢复改变了 {key}")
    return {key: restored[key] for key in keys}


def _check_finite(model, reg_net, critic, optimizer) -> None:
    for module in (model, reg_net, critic):
        for name, value in module.state_dict().items():
            if not torch.isfinite(value).all():
                raise AssertionError(f"更新后 {name} 不是有限值")
    for state in optimizer.state.values():
        for key in (*MOMENTS, "step"):
            if not torch.isfinite(state[key]).all():
                raise AssertionError(f"更新后 AdamW {key} 不是有限值")


def _train_args(source: Path, output: Path, start: int, release: dict) -> list[str]:
    argv = [
        train.__file__,
        "--out-dir",
        str(output),
        "--resume",
        str(source),
        "--total-updates",
        str(start + 2),
        "--pack",
        str(asset_path("main_pack", release=release)),
        "--embeddings",
        str(asset_path("embeddings", release=release)),
        "--decks",
        str(decks_dir()),
        *"""--device cpu --tier auto --enable-transition
        --payment-version 2 --suppress-basic-runes --fold-equivalent-runes
        --num-envs 8 --unroll-steps 4 --learner-chunk-steps 2
        --async-dual-stream --async-max-lag 1 --threaded-prefetch
        --log-interval 1 --checkpoint-interval 1000000 --snapshot-interval 1000000
        --lr 3e-5 --min-lr-ratio 1 --warmup-frac 0 --proposal-mode response --epsilon-chain 0.03
        --pub-vtrace-weight 0.5 --pub-value-smoothing 0.03
        --enable-league --reset-league --self-play-prob 0.45 --history-prob 0.20 --exploiter-prob 0.35
        --exploiter-eviction strength --exploiter-hole-patch-prob 0.10""".split(),
    ]
    for key in ANCHORS:
        digest = release_entry(release, key)["sha256"]
        argv.extend(["--external-anchor", f"{key}={asset_path(key, release=release)}@{digest}"])
    return argv


def _verify(model_id: str, output: Path) -> None:
    manifest = load_release()
    entry = release_entry(manifest, model_id)
    if entry["kind"] != "full_checkpoint" or entry["step"] != PRODUCTION[model_id]:
        raise ValueError(f"生产断点登记信息不符 {model_id}")
    source = asset_path(model_id, release=manifest)
    with source.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != entry["sha256"] or source.stat().st_size != entry["bytes"]:
        raise ValueError(f"生产断点 SHA-256 不符 {source}，实际 {digest}")
    # 只从已核验的生产断点独立映射基线，优化器和训练器使用另一份载入的数据。
    saved = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    # 释放已退役的辅助状态和重放池，避免两份压缩记录同时占用内存。
    saved = {
        key: saved[key]
        for key in ("update", "model_config", "model", "critic", "reg_net", "optimizer", "league", "counters")
    }
    start = int(saved["update"])
    if start != entry["step"] or saved["model_config"]["transition_dim"] != 28:
        raise ValueError(f"生产断点版本不符 {source}，update={start}")
    output.mkdir(parents=True, exist_ok=False)
    report = {"checkpoint": source.name, "sha256": digest, "start": start, "league": "isolated", "anchors": ANCHORS}
    report["source_league_config"] = _check_league(saved["league"])
    original_update = train.run_chunked_rnad_update
    updates = []

    def observed_update(model, reg_net, critic, optimizer, rollout, **kwargs):
        if not updates:
            report.update(_check_restore(saved, model, reg_net, critic, optimizer))
            print(json.dumps(report), flush=True)
        previous = max(s["step"].item() for s in optimizer.state.values())
        metrics = original_update(model, reg_net, critic, optimizer, rollout, **kwargs)
        _check_finite(model, reg_net, critic, optimizer)
        current = max(s["step"].item() for s in optimizer.state.values())
        if current != previous + 1 or not math.isfinite(metrics["loss_total"]):
            raise AssertionError(f"更新未生效或损失异常，AdamW step {previous} -> {current}")
        updates.append(current)
        return metrics

    with (
        patch.object(sys, "argv", _train_args(source, output, start, manifest)),
        patch.object(train, "run_chunked_rnad_update", observed_update),
    ):
        train.main()

    rows = [json.loads(line) for line in (output / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(updates) != 2 or [row["update"] for row in rows] != [start + 1, start + 2]:
        raise AssertionError("没有完成两次连续的真实 learner 更新")
    if [row["lag"] for row in rows] != [0, 1]:
        raise AssertionError("双流版本滞后不符合首步 0、次步 1")
    for row in rows:
        if not row["async_dual_stream"] or "role_scheduler" not in row or row["phase"] != "rnad":
            raise AssertionError("双流、角色调度或主策略更新未生效")
        if not all(math.isfinite(x) for x in row.values() if isinstance(x, float)):
            raise AssertionError(f"非有限训练指标 {row['update']}")
        if not 0 <= row["trans_cov"] <= 1 or row["loss_v_pub"] != row["loss_v_pub_vtrace"]:
            raise AssertionError("重排覆盖率或同流公开价值指标异常")
        for counter in ("error_games", "cap_games"):
            if row[counter] != saved["counters"][counter]:
                raise AssertionError(f"{counter} 相较原断点有新增")
    final = torch.load(output / "latest.pt", map_location="cpu", mmap=True, weights_only=True)
    pinned = {snap["snapshot_id"] for snap in final["league"]["snapshots"] if snap["pinned"]}
    if pinned != set(ANCHORS):
        raise AssertionError("隔离联赛的固定锚点不符")
    if final["update"] != start + 2 or not any(
        not torch.equal(value, saved["model"][key]) for key, value in final["model"].items()
    ):
        raise AssertionError("两步续训未保存更新后的主网")
    report.update(
        end=final["update"],
        adamw_steps=updates,
        new_errors=0,
        new_caps=0,
        initial_counters=saved["counters"],
        metrics=[{k: r[k] for k in ("update", "loss_total", "loss_v_pub", "lag", "trans_cov")} for r in rows],
    )
    result = json.dumps(report, indent=2, allow_nan=False)
    (output / "resume_audit.json").write_text(result + "\n", encoding="utf-8")
    print(result)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=tuple(PRODUCTION), required=True, help="清单中的真实生产断点 ID")
    parser.add_argument("--out-dir", type=Path, required=True, help="尚不存在的本次验收输出目录")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    _verify(args.checkpoint, args.out_dir)


if __name__ == "__main__":
    _main()
