"""为仍要求显式构建产物和冻结权重的真实回归补齐当前发行配置。"""

from __future__ import annotations

import os
from collections.abc import Iterator
from importlib.machinery import EXTENSION_SUFFIXES, PathFinder
from importlib.util import find_spec
from pathlib import Path

import pytest

from tcg_ai.common.assets import asset_path


def _installed_extension() -> Path:
    # maturin wheel 的包入口是 __init__.py，隔离加载器需要实际的 .pyd 或 .so。
    name = "_tcg_ai_bridge"
    spec = find_spec(name)
    if spec is not None and spec.submodule_search_locations is not None:
        spec = PathFinder.find_spec(f"{name}.{name}", spec.submodule_search_locations)
    if spec is None or not spec.origin or not spec.origin.endswith(tuple(EXTENSION_SUFFIXES)):
        raise RuntimeError("请先在当前 Python 环境安装 tcg_ai/bridge 的原生扩展")
    return Path(spec.origin).resolve(strict=True)


@pytest.fixture(scope="session", autouse=True)
def _release_environment() -> Iterator[None]:
    """有数据根时为真实回归补齐兼容变量，并在会话结束后恢复环境"""
    if not os.environ.get("TCG_DATA_DIR"):
        yield
        return

    with pytest.MonkeyPatch.context() as patch:
        if not os.environ.get("TCG_FEAT4_EXTENSION"):
            patch.setenv("TCG_FEAT4_EXTENSION", str(_installed_extension()))
        if not os.environ.get("TCG_V5_TEST_WEIGHTS"):
            patch.setenv("TCG_V5_TEST_WEIGHTS", str(asset_path("V5_50k")))
        if not os.environ.get("TCG_EMB_PATH"):
            patch.setenv("TCG_EMB_PATH", str(asset_path("embeddings")))
        yield
