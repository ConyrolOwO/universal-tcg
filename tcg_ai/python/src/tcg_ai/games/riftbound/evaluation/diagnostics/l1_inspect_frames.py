"""从真实离线帧导出冻结 V4 的 FP32 白盒 HTML 与节点干预摘要。"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import torch

from tcg_ai.common.evaluation.inspect import export_inspector_html, inspect_v4_frame
from tcg_ai.common.feat4 import adapt_batch
from tcg_ai.common.training.runtime import DATA_ROOT
from tcg_ai.games.riftbound.evaluation.diagnostics.chain_frames import load_frame
from tcg_ai.games.riftbound.evaluation.diagnostics.l1_local import (
    DEFAULT_PACK_PATH,
    OUT,
    frozen_model,
    local_bridge,
    save_result,
    world_pool,
)


def _card_names(pool):
    from tcg_ai.common.cli.flat.export_card_embeddings import _pack_identity

    database = Path(os.environ.get("TCG_CATALOG_PATH", DATA_ROOT / "database/tcg_catalog.sqlite3")).resolve()
    _, snapshot = _pack_identity(Path(DEFAULT_PACK_PATH))
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as con:
        lookup = dict(con.execute("SELECT card_id,name FROM v_snapshot_card_context WHERE snapshot_id=?", (snapshot,)))
    return {i: lookup.get(cid, cid) for i, cid in enumerate(pool.card_ids)}


def _summary(data):
    attrs = data["attribution"]
    rows = {}
    for k in ("value_loo", "contrast_loo"):
        vec = attrs[k]
        if vec is not None:
            rows[k] = [
                {"token": i, "label": data["nodes"][i]["label"], "delta": vec[i]}
                for i in sorted(range(len(vec)), key=lambda i: -abs(vec[i]))[:5]
            ]
    return {
        "v_pub": data["v_pub"],
        "n": len(data["nodes"]),
        "actions": data["count"],
        "h_max_error": data["h_max_error"],
        "v_max_error": data["value_logit_error"],
        "pair_indices": data["contrast_pair"],
        "top5": [{k: act[k] for k in ("index", "name", "log_pi")} for act in data["actions"]],
        **rows,
    }


def main():
    """按命令行清单和帧名加载原始观测并生成自包含审查文件"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", nargs="+", type=Path)
    parser.add_argument("--manifest", type=Path, default=OUT / "frame_manifest.json")
    parser.add_argument("--out", type=Path, default=OUT / "brain_inspector_u8000.html")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    manifest = {m["id"]: m for m in json.loads(args.manifest.read_text(encoding="utf-8"))}
    ext = local_bridge()
    pool = world_pool(ext, 1)
    names = _card_names(pool)
    model = frozen_model(pool, 8000, "cpu")
    previous = frozen_model(pool, 4750, "cpu")
    frames, brief = {}, {}
    for path in args.frames:
        obs, seqs, masks, actions = load_frame(path)
        meta = manifest.get(path.stem, {})
        data = inspect_v4_frame(
            model,
            adapt_batch(obs, config=model.config),
            sequences=seqs,
            masks=masks,
            card_names=names,
            exhaustive=meta.get("exhaustive", True),
            action_names=actions,
            response_indices=meta.get("response_indices"),
        )
        data["source"] = {"file": path.name, "metadata": meta}
        frames[path.stem] = data
        brief[path.stem] = _summary(data)
        print(path.stem, data["v_pub"], data["h_max_error"], flush=True)
    export_inspector_html(args.out, frames, model=model, previous_model=previous)
    save_result(
        "brain_inspector_summary.json",
        {
            "frames": brief,
            "html": args.out.name,
            "checkpoint": "u008000",
            "comparison": "u004750",
            "precision": "CPU FP32",
        },
    )
    print(args.out, args.out.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
