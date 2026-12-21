"""TCG AI 入口，非推理程序读取发行配置时无需加载模型依赖"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tcg_ai.common.features.contracts import ChoiceSchemaKind, ModelConfig, PublicObsBatch

__all__ = ["ChoiceSchemaKind", "ModelConfig", "PublicObsBatch"]


def __getattr__(name: str):
    """仅在调用方请求原入口导出的张量契约时加载依赖"""
    if name not in __all__:
        raise AttributeError(name)
    from tcg_ai.common.features import contracts

    value = getattr(contracts, name)
    globals()[name] = value
    return value
