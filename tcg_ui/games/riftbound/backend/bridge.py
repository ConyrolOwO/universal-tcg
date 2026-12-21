"""仅使用本环境已安装的原生扩展并验证席位投影契约"""

from __future__ import annotations

import hashlib
import sys
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from types import ModuleType

from tcg_ai.common.bridge import bridge_path, validate_capabilities

from .config import WorkbenchConfig


def load_bridge(cfg: WorkbenchConfig) -> ModuleType:
    """核验当前环境的权威会话桥与原生卡序

    Args:
        cfg: 已通过资产核验的发行配置。

    Returns:
        支持当前运行模式的原生模块。

    Raises:
        RuntimeError: 扩展来源、编译提交、能力或卡序与本发行不匹配。
    """
    import _tcg_ai_bridge as bridge

    path = bridge_path(bridge).resolve(strict=True)
    if not path.is_relative_to(Path(sys.prefix).resolve()) or not path.name.endswith(tuple(EXTENSION_SUFFIXES)):
        raise RuntimeError(f"请在当前 Python 环境安装原生桥，实际加载 {path}")
    if getattr(bridge, "BRIDGE_GIT_SHA", None) != cfg.release_sha:
        raise RuntimeError(f"原生桥编译提交与发行不一致，预期 {cfg.release_sha}")
    required = ["viewer_public_projection"]
    if cfg.ai_enabled:
        required.extend(("feat4", "trans28.v1"))
    if errors := validate_capabilities(bridge, required):
        raise RuntimeError("原生桥能力不完整，" + "，".join(errors))
    meta = bridge.RiftboundEnvPool(str(cfg.pack_path), str(cfg.tournament_decks_dir), 1, enable_privileged=False)
    if hashlib.sha256(("\n".join(meta.card_ids()) + "\n").encode()).hexdigest() != cfg.card_ids_sha256:
        raise RuntimeError("原生卡序与发行不一致")
    return bridge


def kernel_info(cfg: WorkbenchConfig) -> dict[str, object]:
    """提供不含本机路径的运行能力摘要

    Args:
        cfg: 已通过核验的配置。

    Returns:
        可公开的内核版本和功能开关。
    """
    bridge = load_bridge(cfg)
    return {
        "bridge_git_sha": bridge.BRIDGE_GIT_SHA,
        "viewer_public_projection": True,
        "feat4_abi_version": getattr(bridge, "FEAT4_ABI_VERSION", ""),
        "has_v4_engine": cfg.ai_enabled,
        "has_v4_mcts": cfg.ai_enabled and hasattr(bridge, "Feat4MctsBatchSearch"),
        "has_v4_belief": cfg.ai_enabled and cfg.belief_path is not None,
        "ai_enabled": cfg.ai_enabled,
    }
