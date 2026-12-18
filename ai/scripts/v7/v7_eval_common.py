"""V7 固定评测资产、历史种子隔离与事前登记。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4"))

import eval_v4_policy_arena as arena

from tcg_ai.contracts import compute_file_sha256
from tcg_ai.embeddings import CardFeatureTable, load_aligned_card_features
from tcg_ai.v4.rules import Feat4Rules
from tcg_ai.v4.training.runtime import ROOT, bridge

DECKS = ROOT / "decks/reference/tournament"
RULES = Feat4Rules(payment_version=2, suppress_basic_runes=True, fold_equivalent_runes=True)
# 正式与开发分区。V6 凯南三份锁位于 96121561… 到 96121566…，Stage C 另用低位种子。
SEED_BASE = 7_061_217_000_000_000
ANCHOR_BASE = SEED_BASE + 100_000_000
DEV_OFFSET = 1_000_000_000_000
REPS = 20_000
BOOT_SEED = 181213


def _parser(description: str) -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--lock", type=Path, default=ROOT / "ai/configs/v7_stage0_lock.json")
    cli.add_argument("--weights", type=Path, help="候选推理权重，缺省为锁定的 armB_15gpuh")
    cli.add_argument("--out-json", type=Path, required=True)
    cli.add_argument("--num-envs", type=int, default=144)
    cli.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    cli.add_argument("--smoke", action="store_true", help="每个面板仅跑一个开发簇")
    cli.add_argument("--enable-synergy", action="store_true", help="显式开启 feat4.1 动态协同侧车池通道")
    cli.add_argument("--synergy-sidecar", type=Path, help="TCGSYN01 协同侧车路径（缺省按卡包自动匹配）")
    cli.add_argument("--synergy-permute-seed", type=int, help="E3 对照臂卡槽随机重排确定性种子")
    return cli


def _asset(lock: dict, key: str, *, optional: bool = False) -> Path | None:
    spec = lock.get(key)
    if not spec and optional:
        return None
    if not spec:
        raise ValueError(f"missing locked asset: {key}")
    for value in (spec.get("path"), spec.get("remote_path")):
        if value and (path := ROOT / value).is_file():
            if compute_file_sha256(path) != spec["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {key} {path}")
            return path
    if optional:
        return None
    raise FileNotFoundError(f"missing locked asset: {key} {spec.get('path')}")


def _setup(args: argparse.Namespace, *, ood: bool):
    if args.num_envs < 1:
        raise ValueError("--num-envs must be positive")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if lock.get("seeds") != {"ood": SEED_BASE, "anchors": ANCHOR_BASE, "smoke_offset": DEV_OFFSET}:
        raise ValueError("V7 protocol seed mismatch")
    pack = "ood_pack" if ood else "main_pack"
    files = {k: _asset(lock, k) for k in (pack, "embeddings", "embeddings_meta", "armB_15gpuh")}
    files["candidate"] = args.weights or files["armB_15gpuh"]
    if ood:
        files["baseline"] = args.baseline_weights or files["armB_15gpuh"]
        files["rival"] = args.opponent_weights or files["armB_15gpuh"]
    else:
        for key in ("v5_50k", "v3_u40000"):
            path = _asset(lock, key, optional=key == "v3_u40000" or args.smoke)
            if path:
                files[key] = path
    ext = bridge(training=False)
    record = {
        "schema": "v7-ood/1" if ood else "v7-anchors/1",
        "smoke": args.smoke,
        "device": str(device),
        "bf16": device.type == "cuda",
        "num_envs": args.num_envs,
        "threads": {key: os.environ[key] for key in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS")},
        "action_rules": RULES.metadata(),
        "decode_mode": "step_greedy",
        "bootstrap": {"unit": "deal_cluster", "reps": REPS, "seed": BOOT_SEED},
        "paths": {key: str(path) for key, path in files.items()},
        "sha256": {key: compute_file_sha256(path) for key, path in files.items()},
        "bridge_sha256": compute_file_sha256(Path(ext.__file__)),
        "lock_sha256": compute_file_sha256(args.lock),
        "card_ids_sha256": lock["card_ids_sha256"],
        "card_table_sha256": lock[pack]["card_table_sha256"],
        "cards": lock["card_count"],
    }
    return device, files, ext, record


def _synergy_pool_kwargs(
    pack_path: Path,
    configs: dict[str, Any],
    args: argparse.Namespace,
    record: dict[str, Any],
) -> dict[str, Any]:
    needs_synergy = bool(args.enable_synergy or any(c.num_syn_bits for c in configs.values()))
    if args.synergy_permute_seed is not None and not needs_synergy:
        raise ValueError("--synergy-permute-seed requires a feat4.1 model or --enable-synergy")
    if not needs_synergy:
        return {}
    sidecar = arena.resolve_synergy_sidecar(pack_path, args.synergy_sidecar)
    record["paths"]["synergy_sidecar"] = str(sidecar)
    record["sha256"]["synergy_sidecar"] = compute_file_sha256(sidecar)
    out: dict[str, Any] = {
        "enable_synergy": True,
        "synergy_sidecar": str(sidecar),
    }
    if args.synergy_permute_seed is not None:
        record["synergy_permute_seed"] = int(args.synergy_permute_seed)
        out["synergy_permute_seed"] = int(args.synergy_permute_seed)
    return out


def _table(pool, files: dict[str, Path], record: dict) -> CardFeatureTable:
    table = load_aligned_card_features(
        list(pool.card_ids),
        files["embeddings"],
        files["embeddings_meta"],
        struct_features=pool.card_struct_features(),
    )
    if table.card_ids_sha256 != record["card_ids_sha256"] or table.total_cards != record["cards"]:
        raise ValueError("ordered card IDs mismatch")
    raw = torch.cat((table.frozen_embeddings, table.struct_features), dim=1)
    if hashlib.sha256(raw.contiguous().numpy()).hexdigest() != record["card_table_sha256"]:
        raise ValueError("locked card_table_sha256 mismatch")
    return table


def _controller(key, pool, files, table, device, record, *, cross_pack=False):
    path = files[key]
    with safe_open(str(path), framework="pt") as reader:
        metadata = reader.metadata() or {}
        if metadata.get("embedding_sha256") != table.embedding_sha256:
            raise ValueError(f"embedding_sha256 mismatch: {key}")
        if metadata.get("card_ids_sha256") != table.card_ids_sha256:
            raise ValueError(f"card_ids_sha256 mismatch: {key}")
    # OOD 卡表的结构槽可与生产包不同，跨包时只准按权重内嵌 ID 清单重映射。
    model, stats = arena._load_controller(
        path,
        table,
        card_ids=list(pool.card_ids),
        card_ids_sha256=table.card_ids_sha256,
        embedding_sha256=table.embedding_sha256,
        device=device,
        compat_load=cross_pack,
    )
    record.setdefault("feature_sets", {})[key] = json.loads(metadata.get("feature_set", '["feat4"]'))
    if stats:
        record.setdefault("compat_load", {})[key] = stats
    return model.eval()


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _check_seeds(seeds: list[int], history: Path = ROOT / "target") -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("empty or duplicate deal seeds")
    # 即使远端没有历史日志，也拒绝 V6 已用的整个低位区间。
    if min(seeds) < SEED_BASE or max(seeds) >= SEED_BASE + 2 * DEV_OFFSET:
        raise ValueError("outside V7 seed namespace")
    checked = []
    audits = {}
    for path in sorted(history.glob("v6-*/lock.json")):
        lock = json.loads(path.read_text(encoding="utf-8"))
        audit = path.with_name("seeds.json")
        if audit.is_file():
            report = json.loads(audit.read_text(encoding="utf-8"))
            if (
                report.get("ok") is not True
                or report.get("overlap") != 0
                or report.get("lock_sha256") != compute_file_sha256(path)
            ):
                raise ValueError(f"invalid historical seed audit: {audit}")
            audits[path.parent.name] = compute_file_sha256(audit)
        for stage in lock["stages"].values():
            for job in stage["jobs"].values():
                lo = job["seed_base"]
                if any(lo <= seed <= lo + 127 * job["pairs"] for seed in seeds):
                    raise ValueError(f"historical seed overlap: {path}")
        checked.append(path.parent.name)
    return {"unique_seeds": len(seeds), "overlap": 0, "history_locks": checked, "history_audits_sha256": audits}


def _register(out: Path, record: dict, deals: list[dict]) -> None:
    seeds = [deal["seed"] for deal in deals]
    record["seed_audit"] = _check_seeds(seeds)
    folder = out.parent / f"{out.stem}.prereg"
    _write(folder / "seeds.json", deals)
    record["seeds_sha256"] = compute_file_sha256(folder / "seeds.json")
    _write(folder / "lock.json", record)
    (folder / "protocol.md").write_text(
        f"# {record['schema']}\n\n{len(deals)} 个发牌簇，{record['scheduled_games']} 局。"
        "同发牌双席，OOD 两臂各执目标牌。整簇重抽 20,000 次，取 2.5% 与 97.5% 分位。"
        "出错或限步时判定整份报告无效，禁止丢局后计分。\n",
        encoding="utf-8",
    )
