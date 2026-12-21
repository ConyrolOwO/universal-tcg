"""保留平面动作训练与评测的模块接口，在首次建池时校验原生桥"""

from types import SimpleNamespace

from tcg_ai.common.bridge import require_bridge


def _env_pool(*args, **kwargs):
    return require_bridge().RiftboundEnvPool(*args, **kwargs)


bridge = SimpleNamespace(RiftboundEnvPool=_env_pool)
