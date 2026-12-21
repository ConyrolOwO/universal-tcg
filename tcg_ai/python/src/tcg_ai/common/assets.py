"""从当前发行清单解析数据文件与 Git 管理的卡组目录"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_GAME = "riftbound"
CONFIG_DIR = Path(__file__).resolve().parents[1] / "games" / DEFAULT_GAME / "configs"
_ENV = {
    "catalog": ("TCG_CATALOG_PATH",),
    "main_pack": ("TCG_PACK_PATH", "TCG_RIFTBOUND_V136_PACK"),
    "ood_pack": ("TCG_B10_PACK_PATH",),
    "embeddings": ("TCG_EMB_PATH",),
    "embeddings_meta": ("TCG_EMB_PATH",),
    "armB_15gpuh": ("TCG_V7_ARMB",),
    "synergy": ("TCG_V7_SIDECAR",),
    "e5_holdout": ("TCG_E5_HOLDOUT_DIR",),
    "relay": ("TCG_RELAY_WEIGHTS",),
}


def data_root(env: Mapping[str, str] = os.environ) -> Path:
    """返回当前进程显式选用的数据根目录

    Args:
        env: 要解析的环境变量。

    Returns:
        数据根的绝对路径。

    Raises:
        ValueError: 数据根未配置或不是目录。
    """
    value = env.get("TCG_DATA_DIR")
    if not value or not Path(value).is_dir():
        raise ValueError(f"请配置有效的 TCG_DATA_DIR，当前值 {value!r}")
    return Path(value).resolve()


def load_release(game: str = DEFAULT_GAME, manifest: Path | None = None, *, env=os.environ) -> dict:
    """读取指定发行，拒绝混用其他游戏的清单

    Args:
        game: 游戏标识。
        manifest: 显式指定的清单路径。
        env: 本次调用的环境变量。

    Returns:
        发行清单内容。

    Raises:
        ValueError: 无法加载清单或游戏标识不符。
    """
    root = data_root(env)
    path = manifest or Path(env.get("TCG_MANIFEST") or root / "manifests" / game / "current.json")
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError) as err:
        raise ValueError(f"TCG_DATA_DIR={root}，发行清单 {path} 无法读取，{err}") from err
    if not isinstance(data, dict) or data.get("game_id") != game:
        raise ValueError(f"期望 {game} 发行清单，实际文件 {path}")
    return data


def release_entry(release: dict, key: str) -> dict:
    """按用途检索已登记资产

    Args:
        release: 游戏发行清单。
        key: 资产用途或模型标识。

    Returns:
        包含相对路径与摘要的登记项。

    Raises:
        KeyError: 发行未登记所需资产。
    """
    if key == "catalog":
        return release["database"]["catalog"]
    if key == "main_pack":
        return release["pack"]
    if key == "ood_pack":
        for pack in release["evaluation_packs"]:
            if pack["usage"] == "holdout_evaluation_only":
                return pack
    if key == "embeddings":
        return release["embeddings"]
    if key == "embeddings_meta":
        return release["embeddings"]["index"]
    for model in release["models"]:
        if model["model_id"] == key:
            return model
    if key in release.get("regression", {}):
        return release["regression"][key]
    raise KeyError(f"发行清单未登记 {key}")


def contained(root: Path, name: str) -> Path:
    """限制清单中的文件名只能指向根目录内的普通相对路径

    Args:
        root: 许可的目录。
        name: 相对文件名。

    Returns:
        位于许可目录下的路径。

    Raises:
        ValueError: 路径无效或越界。
    """
    path = root / name
    if (
        not name
        or ":" in name
        or "\\" in name
        or ".." in Path(name).parts
        or Path(name).is_absolute()
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError(f"发行清单路径越界 {name}")
    return path


def asset_path(
    key: str, explicit: str | Path | None = None, *, env=os.environ, release: dict | None = None, required: bool = True
) -> Path:
    """按显式参数、兼容变量、发行清单的优先级定位资产

    Args:
        key: 资产标识。
        explicit: 本次任务的显式文件。
        env: 进程环境。
        release: 已固定的发行。
        required: 是否要求文件立即可读。

    Returns:
        解析后的文件路径。

    Raises:
        FileNotFoundError: 资产缺失。
    """
    override = next((env[k] for k in _ENV.get(key, ()) if env.get(k)), None)
    if explicit or override:
        path = Path(explicit or override)
        if not explicit and key == "e5_holdout":
            path /= "holdout_flips.json"
        if not explicit and key == "embeddings_meta":
            path = path.with_suffix(".json")
    else:
        release = release or load_release(env=env)
        path = contained(data_root(env), release_entry(release, key)["path"])
    if required and not path.is_file():
        try:
            sha = release_entry(release or load_release(env=env), key)["sha256"]
        except (ValueError, KeyError):
            sha = "未登记"
        raise FileNotFoundError(f"缺少 {key} {path}，预期 SHA-256={sha}，TCG_DATA_DIR={env.get('TCG_DATA_DIR')}")
    return path


def decks_dir(split: str = "train", explicit: str | Path | None = None, *, game: str = DEFAULT_GAME) -> Path:
    """读取 Git 管理的权威卡组目录

    Args:
        split: 训练或留出分区。
        explicit: 本次任务的目录覆盖。
        game: 游戏标识。

    Returns:
        对应卡组目录。
    """
    override = explicit or (os.environ.get("TCG_DECKS_DIR") if split == "train" else None)
    group = {"train": "tournament", "holdout": "tournament-ood"}[split]
    return Path(override) if override else REPO_ROOT / "tcg_database" / "games" / game / "decks" / group


def optional_default(key: str) -> Path:
    """在仅导入模型、打印帮助或无数据 CI 中延迟检查外部资产

    Args:
        key: 默认资产标识。

    Returns:
        已登记路径，或明确不可加载的未配置占位路径。
    """
    if not os.environ.get("TCG_DATA_DIR") and not any(os.environ.get(k) for k in _ENV.get(key, ())):
        return REPO_ROOT / "target" / "TCG_DATA_DIR-unset" / key
    return asset_path(key, required=False)
