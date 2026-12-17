"""V7 阶段 3A.2 · 纯 CPU 512 槽 4 模式交错吞吐测绘（off / A_only / B_only / A_plus_B，零占 GPU）。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.contracts import compute_file_sha256  # noqa: E402
from tcg_ai.v4.training.runtime import ROOT, bridge  # noqa: E402

MODES = ("off", "A_only", "B_only", "A_plus_B")
NOW_BIT = 1 << 10
DEFAULT_SIDECAR = ROOT / "target/v7-1a/riftbound_v136_tournament-validation.synergy.bin"
DEFAULT_MAINLINE_DLL = Path(r"E:\notes\universal-tcg-v2-v4\crates\tcg-ai-bridge\target\release\_tcg_ai_bridge.dll")

# 阶段 1B 单卡 tiny 512×16 实测单步基线（来自 TCG AI 实现进度 V7.md 第 4.0.1 节）：
# t=6 (362902b): off 36 步总耗时 431.45s (11,984.72 ms/update, rollout_rust 3,776 ms = 31.51%),
#                B_only 36 步总耗时 644.25s (17,895.83 ms/update, rollout_rust 7,881 ms = 44.04%).
# t=12 (60d7ddf): off 36 步总耗时 404.95s (11,248.61 ms/update, rollout_rust 2,985 ms = 26.54%),
#                 B_only 36 步总耗时 498.33s (13,842.50 ms/update, rollout_rust 4,578 ms = 33.07%).
STAGE1B_TINY_REF: dict[int, dict[str, float]] = {
    6: {
        "unroll_steps": 16.0,
        "off_update_ms": 431_450.0 / 36.0,
        "off_rollout_rust_ms": 3776.0,
        "b_only_update_ms": 644_250.0 / 36.0,
        "b_only_rollout_rust_ms": 7881.0,
    },
    12: {
        "unroll_steps": 16.0,
        "off_update_ms": 404_950.0 / 36.0,
        "off_rollout_rust_ms": 2985.0,
        "b_only_update_ms": 498_330.0 / 36.0,
        "b_only_rollout_rust_ms": 4578.0,
    },
}


def _batch_digest(batch: dict[str, Any]) -> str:
    """对关态 `observe_and_legal_batch` 全部张量计算确定性 SHA-256 摘要

    Args:
        batch: `observe_and_legal_batch` 返回的批次字典。

    Returns:
        十六进制 SHA-256 摘要字符串。
    """
    h = hashlib.sha256()
    for top_key in ("model_slots", "forced_slots", "frame_offsets", "exhaustive"):
        arr = np.ascontiguousarray(batch[top_key])
        h.update(f"{top_key}:{arr.dtype}:{arr.shape}".encode())
        h.update(arr.tobytes())
    h.update(json.dumps(batch["forced_paths"], separators=(",", ":")).encode("utf-8"))
    for sub_key in ("observation", "sequences", "masks"):
        sub = batch[sub_key]
        for k in sorted(sub.keys()):
            val = sub[k]
            if isinstance(val, np.ndarray):
                arr = np.ascontiguousarray(val)
                h.update(f"{sub_key}.{k}:{arr.dtype}:{arr.shape}".encode())
                h.update(arr.tobytes())
            else:
                h.update(f"{sub_key}.{k}:{val}".encode())
    return h.hexdigest()


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _estimate_rust_share_delta_pp(delta_batch_ms: float, rayon_threads: int) -> dict[str, Any]:
    """按阶段 1B 实测 tiny 512×16 单步耗时折算动态建边带来的 Rust 占比增量（pp）

    Args:
        delta_batch_ms: 每批 512 槽动态建边中位增量耗时（毫秒）。
        rayon_threads: 当前测量的 Rayon 线程数。

    Returns:
        在单开 A（相对 off）与 A+B（相对 B_only）两种基线下的单步增量与占比增量（pp）。
    """
    ref = STAGE1B_TINY_REF.get(rayon_threads, STAGE1B_TINY_REF[12])
    # 保守上界：假设每步 16 个 unroll 批全部触发完整 512 槽协同建边（实际冻结历史对手跳过 compute_synergy=False）。
    added_per_update_ms = max(0.0, delta_batch_ms) * ref["unroll_steps"]

    off_base_pct = 100.0 * ref["off_rollout_rust_ms"] / ref["off_update_ms"]
    a_new_pct = (
        100.0 * (ref["off_rollout_rust_ms"] + added_per_update_ms) / (ref["off_update_ms"] + added_per_update_ms)
    )
    delta_vs_off_pp = a_new_pct - off_base_pct

    b_base_pct = 100.0 * ref["b_only_rollout_rust_ms"] / ref["b_only_update_ms"]
    ab_new_pct = (
        100.0 * (ref["b_only_rollout_rust_ms"] + added_per_update_ms) / (ref["b_only_update_ms"] + added_per_update_ms)
    )
    delta_vs_b_pp = ab_new_pct - b_base_pct

    return {
        "reference_threads": rayon_threads if rayon_threads in STAGE1B_TINY_REF else 12,
        "assumed_batches_per_update_upper_bound": int(ref["unroll_steps"]),
        "added_rust_ms_per_update_upper_bound": round(added_per_update_ms, 3),
        "vs_off_base_rust_pct": round(off_base_pct, 3),
        "vs_off_projected_rust_pct": round(a_new_pct, 3),
        "vs_off_rust_share_delta_pp": round(delta_vs_off_pp, 4),
        "vs_b_only_base_rust_pct": round(b_base_pct, 3),
        "vs_b_only_projected_rust_pct": round(ab_new_pct, 3),
        "vs_b_only_rust_share_delta_pp": round(delta_vs_b_pp, 4),
        "gate_max_pp": 5.0,
        "gate_passed": bool(delta_vs_off_pp <= 5.0 and delta_vs_b_pp <= 5.0),
    }


def _collect_off_digests_only(pack: Path, decks: Path, slots_count: int, warmup: int, repeats: int) -> list[str]:
    """以确定性温度 0.0 规则动作推进 `off` 模式并返回每批 SHA-256 摘要列表（供跨主线 DLL 逐批核对）"""
    ext = bridge(training=False)
    pool = ext.Feat4EnvPool(
        str(pack),
        str(decks),
        slots_count,
        known_to_viewer=True,
        fold_equivalent_runes=True,
        payment_version=2,
        suppress_basic_runes=True,
    )
    slots = list(range(slots_count))
    pool.reset([(i % 36, (i * 7 + 1) % 36, 701000 + i) for i in slots], first_seat=0)
    digests: list[str] = []
    for step in range(warmup + repeats):
        batch = pool.observe_and_legal_batch(slots, limit=4096)
        assert not batch["errors"]
        assert "syn_bitmask_u16" not in batch["observation"]
        assert "transition_feat" not in batch
        digests.append(_batch_digest(batch))
        actions = pool.tactical_actions(0.0, 0.0)
        winners = pool.step(actions)
        resets = [
            (i, i % 36, (i + 1) % 36, 820000 + step * slots_count + i) for i, w in enumerate(winners) if w is not None
        ]
        if resets:
            pool.reset_slots(resets, first_seat=0)
    return digests


def verify_mainline_off_parity(
    mainline_dll: Path,
    pack: Path,
    decks: Path,
    *,
    slots_count: int,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    """在独立子进程加载主线 `d49896e` DLL，逐批核对本分支 `off` 模式输出摘要 100% 一致

    Args:
        mainline_dll: 主线 `d49896e` 编译的 `_tcg_ai_bridge.dll` 路径。
        pack: 冻结 V6 生产包路径。
        decks: 36 套赛事构筑目录。
        slots_count: 并发槽位数。
        warmup: 预热批数。
        repeats: 正式测量批数。

    Returns:
        包含双端 DLL SHA-256、核对批数与是否逐批 100% 一致的审计字典。
    """
    local_digests = _collect_off_digests_only(pack, decks, slots_count, warmup, repeats)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["TCG_FEAT4_EXTENSION"] = str(mainline_dll.resolve())
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--dump-off-digests",
        "--pack",
        str(pack),
        "--decks",
        str(decks),
        "--slots",
        str(slots_count),
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
    ]
    completed = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    mainline_digests = json.loads(completed.stdout)
    matches = local_digests == mainline_digests
    if not matches:
        raise AssertionError("off-mode batch digests diverged from mainline d49896e DLL")
    combined = hashlib.sha256("\n".join(local_digests).encode("utf-8")).hexdigest()
    return {
        "mainline_dll": str(mainline_dll.resolve()),
        "mainline_dll_sha256": compute_file_sha256(mainline_dll),
        "batches_verified": len(local_digests),
        "combined_sequence_sha256": combined,
        "exact_match": True,
    }


def run_interleaved_benchmark(
    pack: Path,
    decks: Path,
    sidecar: Path,
    *,
    slots_count: int = 512,
    warmup: int = 4,
    repeats: int = 48,
    mainline_dll: Path | None = DEFAULT_MAINLINE_DLL,
) -> dict[str, Any]:
    """参照阶段 1B `b1-final.json` 口径执行 512 槽 4 模式纯 CPU 轮转交错吞吐测绘

    Args:
        pack: 冻结 V6 生产包路径。
        decks: 36 套赛事构筑目录。
        sidecar: V6 `TCGSYN01` 协同侧车路径。
        slots_count: 并发槽位数（默认 512）。
        warmup: 预热批数（默认 4）。
        repeats: 正式计时批数（默认 48）。
        mainline_dll: 可选主线 `d49896e` DLL 路径，存在时执行逐批关态零漂移摘要校验。

    Returns:
        包含 4 模式中位/P95 耗时、纯动态建边增量、tiny 训练占比折算与边命中率的完整报告字典。
    """
    import torch

    if torch.cuda.is_available():
        raise RuntimeError("CUDA must be disabled via CUDA_VISIBLE_DEVICES=-1")

    ext = bridge(training=False)
    common_kw = {
        "known_to_viewer": True,
        "fold_equivalent_runes": True,
        "payment_version": 2,
        "suppress_basic_runes": True,
    }
    pools = {
        "off": ext.Feat4EnvPool(str(pack), str(decks), slots_count, **common_kw),
        "A_only": ext.Feat4EnvPool(
            str(pack),
            str(decks),
            slots_count,
            enable_synergy=True,
            synergy_sidecar=str(sidecar),
            **common_kw,
        ),
        "B_only": ext.Feat4EnvPool(
            str(pack),
            str(decks),
            slots_count,
            enable_transition=True,
            **common_kw,
        ),
        "A_plus_B": ext.Feat4EnvPool(
            str(pack),
            str(decks),
            slots_count,
            enable_synergy=True,
            synergy_sidecar=str(sidecar),
            enable_transition=True,
            **common_kw,
        ),
    }

    slots = list(range(slots_count))
    init_plan = [(i % 36, (i * 7 + 1) % 36, 701000 + i) for i in slots]
    for pool in pools.values():
        pool.reset(init_plan, first_seat=0)

    durations: dict[str, list[float]] = {m: [] for m in MODES}
    model_frames = 0
    trans_eligible_frames = 0
    trans_paths = 0
    total_syn_cells = 0
    nonzero_syn_cells = 0
    now_hit_cells = 0
    frames_with_now_hit = 0
    card_pair_cells = 0

    for step in range(warmup + repeats):
        batches: dict[str, dict[str, Any]] = {}
        order = [MODES[(step + k) % len(MODES)] for k in range(len(MODES))]
        for mode in order:
            t0 = perf_counter_ns()
            batch = pools[mode].observe_and_legal_batch(slots, limit=4096)
            dt_ms = (perf_counter_ns() - t0) / 1e6
            batches[mode] = batch
            if step >= warmup:
                durations[mode].append(dt_ms)

        b_off = batches["off"]
        b_a = batches["A_only"]
        b_b = batches["B_only"]
        b_ab = batches["A_plus_B"]
        for mode, b in batches.items():
            assert not b["errors"], (mode, b["errors"])

        assert "syn_bitmask_u16" not in b_off["observation"] and "transition_feat" not in b_off
        assert "syn_bitmask_u16" in b_a["observation"] and "transition_feat" not in b_a
        assert "syn_bitmask_u16" not in b_b["observation"] and "transition_feat" in b_b
        assert "syn_bitmask_u16" in b_ab["observation"] and "transition_feat" in b_ab

        for other in (b_a, b_b, b_ab):
            for key in ("model_slots", "forced_slots", "frame_offsets", "exhaustive"):
                np.testing.assert_array_equal(b_off[key], other[key])
            assert b_off["forced_paths"] == other["forced_paths"]
            for sub in ("sequences", "masks"):
                for name, arr in b_off[sub].items():
                    np.testing.assert_array_equal(arr, other[sub][name])
            for name, arr in b_off["observation"].items():
                np.testing.assert_array_equal(arr, other["observation"][name])

        np.testing.assert_array_equal(b_a["observation"]["syn_bitmask_u16"], b_ab["observation"]["syn_bitmask_u16"])
        np.testing.assert_array_equal(
            b_a["observation"]["syn_entity_scalars"], b_ab["observation"]["syn_entity_scalars"]
        )
        np.testing.assert_array_equal(b_b["transition_feat"], b_ab["transition_feat"])
        np.testing.assert_array_equal(b_b["trans_valid"], b_ab["trans_valid"])

        if step >= warmup:
            obs_a = b_a["observation"]
            syn_u16 = obs_a["syn_bitmask_u16"]
            frames = obs_a["frames"]
            hdr = obs_a["token_header"]
            model_frames += len(b_a["model_slots"])
            trans_eligible_frames += int(b_b["trans_valid"].sum())
            trans_paths += int(np.diff(b_b["frame_offsets"])[b_b["trans_valid"]].sum())
            total_syn_cells += int(syn_u16.size)
            nonzero_syn_cells += int(np.count_nonzero(syn_u16))
            now_mask = (syn_u16 & NOW_BIT) != 0
            now_hit_cells += int(np.count_nonzero(now_mask))

            cursor = 0
            for row in frames:
                t_off = int(row[3])
                t_len = int(row[4])
                sq = t_len * t_len
                if np.any(now_mask[cursor : cursor + sq]):
                    frames_with_now_hit += 1
                kinds = hdr[t_off : t_off + t_len, 0]
                cids = hdr[t_off : t_off + t_len, 4]
                pub_cards = int(np.count_nonzero(((kinds == 10) | (kinds == 11) | (kinds == 12)) & (cids >= 0)))
                card_pair_cells += max(0, pub_cards * (pub_cards - 1))
                cursor += sq

        actions = pools["off"].tactical_actions(0.6, 0.02)
        winners_by_mode = {m: p.step(actions) for m, p in pools.items()}
        base_winners = winners_by_mode["off"]
        for m in ("A_only", "B_only", "A_plus_B"):
            assert winners_by_mode[m] == base_winners

        resets = [
            (i, i % 36, (i + 1) % 36, 820000 + step * slots_count + i)
            for i, w in enumerate(base_winners)
            if w is not None
        ]
        if resets:
            for pool in pools.values():
                pool.reset_slots(resets, first_seat=0)

    rayon_raw = os.getenv("RAYON_NUM_THREADS", "auto")
    rayon_threads = int(rayon_raw) if rayon_raw.isdigit() else (os.cpu_count() or 12)

    stats_by_mode = {
        m: {
            "median_ms": round(float(median(durations[m])), 4),
            "p95_ms": round(_percentile(durations[m], 95), 4),
            "mean_ms": round(float(np.mean(durations[m])), 4),
            "min_ms": round(float(min(durations[m])), 4),
            "max_ms": round(float(max(durations[m])), 4),
        }
        for m in MODES
    }
    paired_a_minus_off = [a - o for a, o in zip(durations["A_only"], durations["off"], strict=True)]
    paired_ab_minus_b = [ab - b for ab, b in zip(durations["A_plus_B"], durations["B_only"], strict=True)]
    delta_a_median = float(median(paired_a_minus_off))
    delta_ab_median = float(median(paired_ab_minus_b))
    worst_delta_ms = max(delta_a_median, delta_ab_median)
    rust_share_est = _estimate_rust_share_delta_pp(worst_delta_ms, rayon_threads)

    mainline_parity: dict[str, Any] | None = None
    if mainline_dll is not None and mainline_dll.is_file():
        mainline_parity = verify_mainline_off_parity(
            mainline_dll,
            pack,
            decks,
            slots_count=slots_count,
            warmup=warmup,
            repeats=repeats,
        )

    return {
        "schema": "v7-stage3a-cpu-bench/1",
        "cuda_available": False,
        "rayon_threads": rayon_threads,
        "rayon_env": rayon_raw,
        "slots": slots_count,
        "warmup_batches": warmup,
        "measured_batches": repeats,
        "assets": {
            "pack": str(pack),
            "pack_sha256": compute_file_sha256(pack),
            "synergy_sidecar": str(sidecar),
            "synergy_sidecar_sha256": compute_file_sha256(sidecar),
            "bridge_dll": str(Path(ext.__file__).resolve()),
            "bridge_sha256": compute_file_sha256(Path(ext.__file__)),
        },
        "workload": {
            "model_frames": model_frames,
            "trans_eligible_frames": trans_eligible_frames,
            "trans_eligible_paths": trans_paths,
        },
        "modes": stats_by_mode,
        "dynamic_synergy_overhead": {
            "a_minus_off_median_of_diffs_ms": round(delta_a_median, 4),
            "a_minus_off_diff_of_medians_ms": round(
                stats_by_mode["A_only"]["median_ms"] - stats_by_mode["off"]["median_ms"], 4
            ),
            "a_minus_off_p95_diff_ms": round(_percentile(paired_a_minus_off, 95), 4),
            "ab_minus_b_median_of_diffs_ms": round(delta_ab_median, 4),
            "ab_minus_b_diff_of_medians_ms": round(
                stats_by_mode["A_plus_B"]["median_ms"] - stats_by_mode["B_only"]["median_ms"], 4
            ),
            "ab_minus_b_p95_diff_ms": round(_percentile(paired_ab_minus_b, 95), 4),
        },
        "tiny_training_rust_share_estimate": rust_share_est,
        "synergy_density": {
            "total_matrix_cells": total_syn_cells,
            "public_card_ordered_pairs": card_pair_cells,
            "nonzero_cells": nonzero_syn_cells,
            "nonzero_rate_over_all_tokens": round(nonzero_syn_cells / max(1, total_syn_cells), 6),
            "nonzero_rate_over_public_card_pairs": round(nonzero_syn_cells / max(1, card_pair_cells), 6),
            "now_bit_cells": now_hit_cells,
            "now_rate_over_nonzero_edges": round(now_hit_cells / max(1, nonzero_syn_cells), 6),
            "frames_with_now_hit": frames_with_now_hit,
            "frame_now_hit_rate": round(frames_with_now_hit / max(1, model_frames), 6),
        },
        "mainline_d49896e_off_parity": mainline_parity,
        "raw_samples_ms": {m: [round(x, 4) for x in durations[m]] for m in MODES},
    }


def main(argv: list[str] | None = None) -> None:
    """运行阶段 3A.2 纯 CPU 512 槽 4 模式交错吞吐测绘并输出 JSON"""
    lock = json.loads((ROOT / "ai/configs/v7_stage0_lock.json").read_text(encoding="utf-8"))
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", type=Path, default=ROOT / lock["main_pack"]["path"])
    cli.add_argument("--decks", type=Path, default=ROOT / "decks/reference/tournament")
    cli.add_argument("--synergy-sidecar", type=Path, default=DEFAULT_SIDECAR)
    cli.add_argument("--mainline-dll", type=Path, default=DEFAULT_MAINLINE_DLL)
    cli.add_argument("--slots", type=int, default=512)
    cli.add_argument("--warmup", type=int, default=4)
    cli.add_argument("--repeats", type=int, default=48)
    cli.add_argument("--dump-off-digests", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--out-json", type=Path)
    args = cli.parse_args(argv)

    if args.dump_off_digests:
        digests = _collect_off_digests_only(args.pack, args.decks, args.slots, args.warmup, args.repeats)
        print(json.dumps(digests))
        return

    report = run_interleaved_benchmark(
        args.pack,
        args.decks,
        args.synergy_sidecar,
        slots_count=args.slots,
        warmup=args.warmup,
        repeats=args.repeats,
        mainline_dll=args.mainline_dll,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    summary = {k: v for k, v in report.items() if k != "raw_samples_ms"}
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if not report["tiny_training_rust_share_estimate"]["gate_passed"]:
        raise RuntimeError("CPU Rust share delta exceeded 5 pp gate")


if __name__ == "__main__":
    main()
