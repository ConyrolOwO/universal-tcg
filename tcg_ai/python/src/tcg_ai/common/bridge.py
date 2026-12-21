"""校验原生桥的能力声明和实际 Python 调用签名"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import inspect
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from types import ModuleType

REQUIRED_CAPABILITIES = ("feat4", "trans28.v1", "endgame_snapshot", "exact_mcts", "viewer_public_projection")

# 每项指定实际调用的目标、顺序参数和关键字参数，防止旧扩展只有同名接口。
_PROBES = {
    "feat4": (("Feat4EnvPool.observe_and_legal_batch", ("self", "slots"), ()),),
    "trans28.v1": (
        ("Feat4EnvPool", ("pack_path", "decks_dir", "num_envs"), ("enable_transition",)),
        ("Feat4EnvPool.observe_and_legal_batch", ("self", "slots"), ("compute_transition",)),
        ("Feat4MctsBatchSearch", ("pool", "slots"), ("enable_transition",)),
    ),
    "endgame_snapshot": (
        ("Feat4EnvPool.save_snapshot", ("self", "slot"), ()),
        ("Feat4EnvPool.load_snapshot_exact", ("self", "slot", "blob"), ()),
        (
            "Feat4EnvPool.load_snapshot_resampled",
            ("self", "slot", "blob", "sample_seed", "world_seed"),
            (),
        ),
        ("Feat4EnvPool.mutate_slot_worldplan", ("self", "source", "dest", "sample_seed", "world_seed"), ()),
        (
            "Feat4EnvPool.mutate_slot_deck_order",
            ("self", "source", "dest", "permute_seed", "world_seed"),
            ("include_rune_decks",),
        ),
        ("Feat4EnvPool.slot_turns_and_actors", ("self", "slots"), ()),
        (
            "Feat4EnvPool.endgame_metrics_for_slots",
            ("self", "slots"),
            ("compute_fingerprints", "compute_legal_count"),
        ),
        ("Feat4EnvPool.slot_board_summary", ("self", "slot"), ()),
    ),
    "exact_mcts": (("Feat4MctsBatchSearch", ("pool", "slots"), ("exact_world",)),),
    "viewer_public_projection": (("RiftboundEnvPool.describe_public_slot", ("self", "slot_id"), ("viewer_seat",)),),
}


def _probe(ext: object, target: str, positional: tuple[str, ...], keywords: tuple[str, ...]) -> None:
    obj = ext
    for name in target.split("."):
        obj = getattr(obj, name)
    signature = inspect.signature(obj)
    if tuple(signature.parameters)[: len(positional)] != positional:
        raise TypeError(f"需要顺序参数 {positional}，实际签名 {signature}")
    for key in keywords:
        if key not in signature.parameters:
            raise TypeError(f"缺少关键字参数 {key}，实际签名 {signature}")
    signature.bind(*([None] * len(positional)), **dict.fromkeys(keywords))


def probe_names(required: Iterable[str]) -> list[str]:
    """列出自检实际覆盖的原生方法与关键字

    Args:
        required: 本次验证的能力。

    Returns:
        已按能力去重的接口名称。
    """
    return [
        target + ("(" + ", ".join(keywords) + ")" if keywords else "")
        for capability in dict.fromkeys(required)
        for target, _, keywords in _PROBES.get(capability, ())
    ]


def validate_capabilities(ext: object, required: Iterable[str]) -> list[str]:
    """核查当前扩展声明的能力及其原生接口

    Args:
        ext: 已导入的原生桥模块。
        required: 此次调用要求的能力名称，可传入逗号分隔的字符串。

    Returns:
        缺失能力、协议不匹配和具体接口错误的列表。空列表表示全部通过。
    """
    errors = []
    declared = getattr(ext, "BRIDGE_CAPABILITIES", None)
    if not isinstance(declared, (list, tuple)) or not all(isinstance(name, str) for name in declared):
        errors.append("原生桥缺少有效的 BRIDGE_CAPABILITIES 字符串列表，请重编并安装当前提交的扩展")
        declared = ()
    if isinstance(required, str):
        required = (name.strip() for name in required.split(",") if name.strip())
    for capability in dict.fromkeys(required):
        if capability not in declared:
            errors.append(f"原生桥未声明能力 {capability}")
        if capability == "feat4" and getattr(ext, "FEAT4_ABI_VERSION", None) != "feat4":
            errors.append("原生桥 FEAT4_ABI_VERSION 与 feat4 不匹配")
        for target, positional, keywords in _PROBES.get(capability, ()):
            try:
                _probe(ext, target, positional, keywords)
            except (AttributeError, TypeError, ValueError) as exc:
                errors.append(f"{capability} 所需接口 {target} 不兼容，{exc}")
    return errors


def bridge_path(ext: ModuleType) -> Path:
    """获取加载的原生动态库路径

    Args:
        ext: 原生模块或 maturin 安装的 Python 包。

    Returns:
        实际扩展文件的绝对路径。
    """
    native = getattr(ext, "_tcg_ai_bridge", ext)
    return Path(native.__file__).resolve()


def load_bridge() -> ModuleType:
    """按显式路径或当前 Python 环境导入原生桥，供自检逐项收集错误

    Returns:
        已加载的原生桥模块。

    Raises:
        FileNotFoundError: 显式指定的扩展文件不存在。
        ImportError: 当前环境无法加载扩展。
    """
    name = "_tcg_ai_bridge"
    if "TCG_FEAT4_EXTENSION" not in os.environ:
        return importlib.import_module(name)

    path = Path(os.environ["TCG_FEAT4_EXTENSION"]).resolve(strict=True)
    existing = sys.modules.get(name)
    if existing is not None and bridge_path(existing) == path:
        return getattr(existing, name, existing)

    loader = importlib.machinery.ExtensionFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    if spec is None:
        raise ImportError(f"无法加载原生桥 {path}")
    ext = importlib.util.module_from_spec(spec)
    loader.exec_module(ext)
    sys.modules[name] = ext
    return ext


def require_bridge(required: Iterable[str] = REQUIRED_CAPABILITIES) -> ModuleType:
    """加载并校验当前任务需要的原生桥能力

    Args:
        required: 任务必需的能力列表。

    Returns:
        已验证的原生桥模块。

    Raises:
        FileNotFoundError: 显式指定的扩展文件不存在。
        ImportError: 当前环境无法加载扩展。
        ValueError: 扩展声明或调用签名不兼容。
    """
    ext = load_bridge()
    errors = validate_capabilities(ext, required)
    if errors:
        raise ValueError(f"原生桥 {bridge_path(ext)} 校验失败\n" + "\n".join(errors))
    return ext
