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
from tcg_ai.v4.belief_net import BeliefNet
from tcg_ai.v4.checkpoint import read_v4_config_from_safetensors
from tcg_ai.v4.rules import Feat4Rules

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT = ROOT / "target/feat423-review"
DATA_ROOT = Path(os.environ.get("TCG_DATA_DIR", ROOT / "assets"))
_PACK_NAME = "riftbound_2026-11-29_standard_v136_tournament-validation"
DEFAULT_PACK = Path(os.environ.get("TCG_PACK_PATH", DATA_ROOT / "packs/riftbound" / f"{_PACK_NAME}.tcgpak"))
DEFAULT_EMB = Path(
    os.environ.get("TCG_EMB_PATH", DATA_ROOT / "embeddings/riftbound" / f"{_PACK_NAME}_bge-m3-1024d.safetensors")
)


def locked_asset_path(lock: dict, key: str, *, env=os.environ) -> Path:
    """按当前数据目录定位历史锁中的资产，保留锁文件及其摘要

    Args:
        lock: 既有资产锁。
        key: 资产名称。
        env: 本次调用的环境变量。

    Returns:
        显式指定的路径或迁移后与原锁同名的资产路径。
    """
    path = Path(lock[key]["path"])
    if path.is_absolute() or path.parts[0] not in {"..", "target"}:
        return ROOT / path
    folder, var = {
        "main_pack": ("packs", "TCG_PACK_PATH"),
        "ood_pack": ("packs", "TCG_B10_PACK_PATH"),
        "embeddings": ("embeddings", "TCG_EMB_PATH"),
        "embeddings_meta": ("embeddings", "TCG_EMB_PATH"),
        "armB_15gpuh": ("models", "TCG_V7_ARMB"),
        "v3_u40000": ("models", None),
        "v5_50k": ("models", None),
    }[key]
    if var and (explicit := env.get(var)):
        return Path(explicit).with_suffix(".json") if key == "embeddings_meta" else Path(explicit)
    return Path(env.get("TCG_DATA_DIR", ROOT / "assets")) / folder / "riftbound" / path.name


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
        sys.modules[name] = ext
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
        default=os.environ.get("TCG_RIFTBOUND_V136_PACK", str(DEFAULT_PACK)),
        required=not any(os.environ.get(key) for key in ("TCG_RIFTBOUND_V136_PACK", "TCG_PACK_PATH", "TCG_DATA_DIR")),
    )
    cli.add_argument("--decks", default=str(ROOT / "tcg_database/games/riftbound/decks/tournament"))
    cli.add_argument("--embeddings", type=Path, help="显式提供与卡包严格对齐的外置卡文，缺省使用零底座")
    cli.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    cli.add_argument("--seed", type=int, default=3000)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return cli


def inference_config(path: Path) -> V4ModelConfig:
    """从公开快照预读网络配置，供环境分配构筑侧表

    Args:
        path: 仍需用严格加载器校验的 feat4 推理文件。

    Returns:
        与快照匹配的网络配置。旧快照不启用构筑输入。

    Raises:
        ValueError: ABI、特征版本、配置、摘要或构筑门控与元数据不符。
    """
    return read_v4_config_from_safetensors(path)


def setup(args, *, privileged=False, model_config=None):
    """初始化单槽公开牌表赛事环境，只有训练入口显式开启特权导出"""
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ext = bridge()
    pool = ext.Feat4EnvPool(
        args.pack,
        args.decks,
        1,
        known_to_viewer=True,
        enable_privileged=privileged,
        **({"use_deck_summary": True} if model_config and model_config.use_deck_summary else {}),
        **Feat4Rules.from_args(args).pool_kwargs(),
    )
    return ext, pool


def _aligned_table(pool, args):
    ids = pool.card_ids
    struct = pool.card_struct_features() if hasattr(pool, "card_struct_features") else None
    table = load_aligned_card_features(ids, args.embeddings, struct_features=struct, fallback_emb_dim=1024)
    digest = table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
    return table, {"card_ids_sha256": compute_card_ids_sha256(ids), "embedding_sha256": digest}


def build_model(pool, args, *, model_config=None):
    """构造指定架构的公开模型及卡表、向量摘要，默认沿用 Tiny"""
    table, metadata = _aligned_table(pool, args)
    return V4Model(model_config or V4ModelConfig.tiny(), table).to(args.device), metadata


def build_belief_model(pool, args):
    """从公开卡表构造独立信念网络

    Args:
        pool: 只需公开卡牌目录及静态结构视图的环境。
        args: 含外置卡文路径和设备的命令行参数。

    Returns:
        独立信念模型与严格加载权重所需的两个摘要。
    """
    table, metadata = _aligned_table(pool, args)
    return BeliefNet(table).to(args.device), metadata


def report(path: Path, **metrics):
    """将有限数值指标同时写入 JSON 和标准输出"""
    data = json.dumps(metrics, ensure_ascii=False, sort_keys=True, allow_nan=False)
    path.write_text(data + "\n", encoding="utf-8")
    print(data)
