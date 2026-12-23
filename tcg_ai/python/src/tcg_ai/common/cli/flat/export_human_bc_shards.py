"""将 ArenaBar 原生内核回放（含全通局与已验证前缀局）导出为 V4 feat4 BC 分片。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from tcg_ai.common.features.batch import FEAT4_ABI_VERSION
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.training.rollout.shards import TOKEN_TABLES, frame_tables
from tcg_ai.common.training.runtime import ROOT, bridge


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _build_side_offsets(obs: dict[str, Any], n_frames: int) -> dict[str, np.ndarray]:
    """根据批内帧下标与 token 区间直接生成 10 张稀疏侧表的分片级 CSR 偏移"""
    frames = np.asarray(obs["frames"], dtype=np.uint64)
    tok_starts = frames[:, 3].astype(np.int64)
    tok_ends = (frames[:, 3] + frames[:, 4]).astype(np.int64)
    out: dict[str, np.ndarray] = {}

    for name in frame_tables(obs):
        arr = np.asarray(obs[name], dtype=np.int64).copy()
        col = arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64)
        starts = np.searchsorted(col, np.arange(n_frames, dtype=np.int64), side="left")
        ends = np.searchsorted(col, np.arange(n_frames, dtype=np.int64), side="right")
        lens = (ends - starts).astype(np.uint64)
        offs = np.zeros(n_frames + 1, dtype=np.uint64)
        np.cumsum(lens, out=offs[1:])
        if len(arr):
            arr[:, 0] = 0
        out[name] = arr
        out[f"{name}_offsets"] = offs

    for name in TOKEN_TABLES:
        arr = np.asarray(obs[name], dtype=np.int64).copy()
        col = arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64)
        starts = np.searchsorted(col, tok_starts, side="left")
        ends = np.searchsorted(col, tok_ends, side="left")
        lens = (ends - starts).astype(np.uint64)
        offs = np.zeros(n_frames + 1, dtype=np.uint64)
        np.cumsum(lens, out=offs[1:])
        if len(arr):
            arr[:, 0] -= np.repeat(tok_starts, lens.astype(np.int64))
        out[name] = arr
        out[f"{name}_offsets"] = offs

    return out


def _write_encoded_batch_shard(
    path: Path,
    encoded: dict[str, Any],
    *,
    pack_sha256: str,
    card_ids_sha256: str,
) -> Path:
    """将 Rust 端打包的 `encode_human_replays_feat4` 字典原子写成标准 `shard_*.npz`"""
    obs = encoded["observation"]
    outcomes = np.asarray(encoded["outcomes"], dtype=np.float32)
    value_valid = np.asarray(encoded["value_valid"], dtype=np.bool_)
    n_frames = len(outcomes)
    path_syms = np.asarray(encoded["paths"]["symbols"], dtype=np.uint64)
    path_offs = np.asarray(encoded["paths"]["offsets"], dtype=np.uint64)
    mask_syms = np.asarray(encoded["masks"]["symbols"], dtype=np.uint64)
    mask_offs = np.asarray(encoded["masks"]["offsets"], dtype=np.uint64)

    payload: dict[str, Any] = {
        "feat_abi_version": np.asarray(FEAT4_ABI_VERSION),
        "pack_sha256": np.asarray(pack_sha256),
        "card_ids_sha256": np.asarray(card_ids_sha256),
        "frames": np.asarray(obs["frames"], dtype=np.uint64),
        "global": np.asarray(obs["global"], dtype=np.int64),
        "global_player": np.asarray(obs["global_player"], dtype=np.int64),
        "token_header": np.asarray(obs["token_header"], dtype=np.int64),
        "entity_dyn": np.asarray(obs["entity_dyn"], dtype=np.int64),
        "rel_bitmask_u16": np.asarray(obs["rel_bitmask_u16"], dtype=np.uint16),
        "pages": np.asarray(obs["pages"], dtype=np.uint64),
        "page_keys": np.asarray(obs["page_keys"], dtype=np.uint64),
        "outcomes": outcomes,
        "actors": np.asarray(encoded["actors"], dtype=np.uint8),
        "game_ids": np.asarray(encoded["game_ids"], dtype=np.uint64),
        "is_forced": np.asarray(encoded["is_forced"], dtype=np.bool_),
        "is_random_explore": np.zeros(n_frames, dtype=np.bool_),
        "persona_ids": np.zeros(n_frames, dtype=np.uint8),
        "frame_path_offsets": np.arange(n_frames + 1, dtype=np.uint64),
        "path_symbols": path_syms,
        "path_offsets": path_offs,
        "teacher_probs": np.ones(n_frames, dtype=np.float32),
        "mask_symbols": mask_syms,
        "mask_offsets": mask_offs,
    }
    if not bool(value_valid.all()):
        payload["value_valid"] = value_valid
    payload.update(_build_side_offsets(obs, n_frames))

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".tmp.npz", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        np.savez_compressed(tmp, **payload)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def parse_args() -> argparse.Namespace:
    """解析人类回放导出 BC 分片参数"""
    cli = argparse.ArgumentParser(description="将 ArenaBar 内核回放批量编码为 V4 feat4 BC 分片")
    cli.add_argument("--full-dir", type=Path, required=True, help="全通回放 games/ 目录")
    cli.add_argument("--prefix-dir", type=Path, default=None, help="可选的已验证前缀回放 prefixes/ 目录")
    cli.add_argument("--pack", type=Path, required=True, help="与回放一致的 .tcgpak 路径")
    cli.add_argument(
        "--decks",
        type=Path,
        default=ROOT / "tcg_database/games/riftbound/decks/tournament",
        help="用于加载参考拓扑的构筑目录",
    )
    cli.add_argument("--out-dir", type=Path, required=True, help="shard_*.npz 输出目录")
    cli.add_argument("--games-per-shard", type=int, default=200, help="每个分片打包的局数")
    cli.add_argument("--seed", type=int, default=20261224, help="跨分片混洗对局顺序的随机种子")
    cli.add_argument(
        "--known-to-viewer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否按公开构筑表填充 opp_pool（与 Stage 2 RL 默认一致）",
    )
    cli.add_argument(
        "--fold-equivalent-runes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否按 Stage 2 V2 策略口径折叠等价基本符文",
    )
    cli.add_argument(
        "--suppress-basic-runes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否在 Priority(Choice) 中过滤基本符文动作并跳过对应手动点符文帧",
    )
    cli.add_argument(
        "--allow-banned",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否包含禁卡放行局",
    )
    cli.add_argument("--skip-forced", action="store_true", help="是否过滤唯一合法动作帧")
    return cli.parse_args()


def main() -> None:
    """批量调用原生编码器将全通与前缀人类回放写入 V4 BC 分片"""
    args = parse_args()
    t0 = time.perf_counter()

    full_paths = sorted(args.full_dir.glob("*.kernel_replay.json"))
    prefix_paths = sorted(args.prefix_dir.glob("*.kernel_replay.json")) if args.prefix_dir else []
    all_paths = [*full_paths, *prefix_paths]
    if not all_paths:
        raise FileNotFoundError(f"未在 {args.full_dir} / {args.prefix_dir} 找到任何 .kernel_replay.json")

    random.Random(args.seed).shuffle(all_paths)

    ext = bridge(training=False)
    pool = ext.Feat4EnvPool(str(args.pack), str(args.decks), 1, known_to_viewer=args.known_to_viewer)
    card_ids = list(pool.card_ids)
    pack_sha256 = _sha256_file(args.pack)
    card_ids_sha256 = compute_card_ids_sha256(card_ids)
    del pool

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stale in args.out_dir.glob("shard_*.npz"):
        stale.unlink()

    totals: dict[str, Any] = {
        "input_full_files": len(full_paths),
        "input_prefix_files": len(prefix_paths),
        "games_ok": 0,
        "games_full": 0,
        "games_prefix": 0,
        "games_err": 0,
        "emitted_frames": 0,
        "v2_rewound_frames": 0,
        "skipped_v2_unmatched": 0,
        "value_valid_frames": 0,
        "non_forced_frames": 0,
        "skipped_basic_rune": 0,
        "skipped_bridge_decline": 0,
        "skipped_forced": 0,
        "shards_written": 0,
        "sample_errors": [],
    }

    shard_idx = 0
    base_game_id = 0
    for start in range(0, len(all_paths), args.games_per_shard):
        chunk = [str(p) for p in all_paths[start : start + args.games_per_shard]]
        encoded = ext.encode_human_replays_feat4(
            str(args.pack),
            str(args.decks),
            chunk,
            base_game_id=base_game_id,
            known_to_viewer=args.known_to_viewer,
            fold_equivalent_runes=args.fold_equivalent_runes,
            suppress_basic_runes=args.suppress_basic_runes,
            allow_banned=args.allow_banned,
            skip_forced=args.skip_forced,
        )
        base_game_id += len(chunk)
        st = encoded["stats"]
        for key in (
            "games_ok",
            "games_full",
            "games_prefix",
            "games_err",
            "emitted_frames",
            "v2_rewound_frames",
            "skipped_v2_unmatched",
            "skipped_basic_rune",
            "skipped_bridge_decline",
            "skipped_forced",
        ):
            totals[key] += int(st[key])
        if st["sample_errors"] and len(totals["sample_errors"]) < 32:
            totals["sample_errors"].extend(st["sample_errors"][: 32 - len(totals["sample_errors"])])
        if encoded["empty"]:
            continue

        vv = np.asarray(encoded["value_valid"], dtype=np.bool_)
        nf = ~np.asarray(encoded["is_forced"], dtype=np.bool_)
        totals["value_valid_frames"] += int(vv.sum())
        totals["non_forced_frames"] += int(nf.sum())

        shard_path = args.out_dir / f"shard_{shard_idx:04d}.npz"
        _write_encoded_batch_shard(
            shard_path,
            encoded,
            pack_sha256=pack_sha256,
            card_ids_sha256=card_ids_sha256,
        )
        shard_idx += 1
        totals["shards_written"] = shard_idx
        if shard_idx % 10 == 0 or start + args.games_per_shard >= len(all_paths):
            elapsed = time.perf_counter() - t0
            print(
                f"[HumanBC-Export] shard={shard_idx:04d} games={totals['games_ok']}/{len(all_paths)} "
                f"(err={totals['games_err']}) frames={totals['emitted_frames']:,} "
                f"(v2_rewound={totals['v2_rewound_frames']:,}, v2_unmatched={totals['skipped_v2_unmatched']:,}, "
                f"val_valid={totals['value_valid_frames']:,}, nf={totals['non_forced_frames']:,}) "
                f"skip_rune={totals['skipped_basic_rune']:,} elapsed={elapsed:.1f}s",
                flush=True,
            )

    totals["pack_sha256"] = pack_sha256
    totals["card_ids_sha256"] = card_ids_sha256
    totals["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    (args.out_dir / "export_summary.json").write_text(
        json.dumps(totals, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(totals, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
