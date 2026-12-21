"""解析本次回放核验目录"""

import os
from pathlib import Path

from tcg_ai.common.assets import REPO_ROOT


def review_root() -> Path:
    """读取显式复演根或本机独立数据根下的默认目录

    Returns:
        本地证据目录，无数据的测试环境使用仓内忽略目录。
    """
    if selected := os.environ.get("RIFTATLAS_REVIEW_ROOT"):
        return Path(selected).resolve()
    if root := os.environ.get("TCG_DATA_DIR"):
        return Path(root).resolve() / "replays/riftbound/review"
    return REPO_ROOT / "target/riftatlas-review"
