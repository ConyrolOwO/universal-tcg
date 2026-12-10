"""独立树的动态库、实包、随机种子和公开模型入口。"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.v4 import FEAT4_COLUMNS, V4Model, V4ModelConfig

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT = ROOT / "target/feat423-review"


def bridge(*, training: bool = True):
    """加载本工作树的 PyO3 扩展，拒绝旧版 ABI 和缺少训练接口的安装"""
    name = "_tcg_ai_bridge"
    directory = ROOT / "crates/tcg-ai-bridge/target/release"
    path = directory / (f"{name}.dll" if sys.platform == "win32" else f"lib{name}.so")
    if "TCG_FEAT4_EXTENSION" in os.environ:
        path = Path(os.environ["TCG_FEAT4_EXTENSION"]).resolve(strict=True)
    if path.is_file():
        loader = importlib.machinery.ExtensionFileLoader(name, str(path))
        spec = importlib.util.spec_from_loader(name, loader)
        ext = importlib.util.module_from_spec(spec)
        loader.exec_module(ext)
    else:
        ext = importlib.import_module(name)
    if (
        getattr(ext, "FEAT4_ABI_VERSION", None) != "feat4"
        or {k: tuple(v) for k, v in ext.FEAT4_COLUMNS.items()} != FEAT4_COLUMNS
    ):
        raise ValueError("incompatible feat4 extension")
    if training and not hasattr(ext.Feat4EnvPool, "observe_privileged"):
        raise ValueError("build tcg-ai-bridge --release --features python with feat4 training support")
    return ext


def parser(description: str) -> argparse.ArgumentParser:
    """构造四个入口共用的实包和产物参数"""
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument(
        "--pack",
        default=os.environ.get("TCG_RIFTBOUND_V136_PACK"),
        required="TCG_RIFTBOUND_V136_PACK" not in os.environ,
    )
    cli.add_argument("--decks", default=str(ROOT / "decks/reference/tournament"))
    cli.add_argument("--embeddings", type=Path, help="显式提供与卡包严格对齐的外置卡文，缺省使用零底座")
    cli.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    cli.add_argument("--seed", type=int, default=3000)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return cli


def setup(args, *, privileged=False):
    """初始化单槽公开牌表赛事环境，只有训练入口显式开启特权导出"""
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ext = bridge()
    pool = ext.Feat4EnvPool(args.pack, args.decks, 1, known_to_viewer=True, enable_privileged=privileged)
    return ext, pool


def build_model(pool, args):
    """返回 Tiny 模型及与实际有序卡包和向量绑定的两项摘要"""
    ids = pool.card_ids
    struct = pool.card_struct_features() if hasattr(pool, "card_struct_features") else None
    table = load_aligned_card_features(ids, args.embeddings, struct_features=struct, fallback_emb_dim=1024)
    digest = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    model = V4Model(V4ModelConfig.tiny(), table).to(args.device)
    return model, {"card_ids_sha256": compute_card_ids_sha256(ids), "embedding_sha256": digest}


def report(path: Path, **metrics):
    """将有限数值指标同时写入 JSON 和标准输出"""
    data = json.dumps(metrics, ensure_ascii=False, sort_keys=True, allow_nan=False)
    path.write_text(data + "\n", encoding="utf-8")
    print(data)
