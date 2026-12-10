"""仅保存 feat4 公开推理权重，严格绑定模型配置、卡牌顺序与外置卡表。"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tcg_ai.v4.config import FEAT4_ABI_VERSION
from tcg_ai.v4.model import V4Model


def _metadata(model: V4Model, card_ids_sha256: str, embedding_sha256: str) -> dict[str, str]:
    if not isinstance(model, V4Model) or model.feat_abi_version != FEAT4_ABI_VERSION:
        raise ValueError("expected a feat4 public V4Model")
    for digest in (card_ids_sha256, embedding_sha256):
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("expected lowercase SHA-256 digest")
    # 加验实际加载的结构槽和向量，避免仅凭同名元数据接受不同底座。
    table = model.encoder.tokens.card_table.detach().cpu().contiguous().view(torch.uint8).numpy()
    return {
        "feat_abi_version": FEAT4_ABI_VERSION,
        "model_config_json": json.dumps(asdict(model.config), sort_keys=True, separators=(",", ":")),
        "card_ids_sha256": card_ids_sha256,
        "embedding_sha256": embedding_sha256,
        "card_table_sha256": hashlib.sha256(table).hexdigest(),
    }


def _public(model: V4Model) -> dict[str, torch.Tensor]:
    # 仅从两个公开子树取参数。named_parameters 自动去重共享动词，不导出任何 buffer。
    if model.decoder.verb_embedding is not model.encoder.tokens.verb_embedding:
        raise ValueError("feat4 requires shared verb prototypes")
    public = torch.nn.ModuleDict({"encoder": model.encoder, "decoder": model.decoder})
    return dict(public.named_parameters())


def save_v4_inference_safetensors(
    path: str | Path, model: V4Model, *, card_ids_sha256: str, embedding_sha256: str
) -> None:
    """导出公开网络和可核验的 feat4 元数据

    Args:
        path: 目标 safetensors 文件。
        model: 公开策略和价值网。
        card_ids_sha256: 有序卡牌标识摘要。
        embedding_sha256: 外置卡文文件摘要，零底座采用向量内容摘要。

    Raises:
        ValueError: 模型、哈希或参数无效。
    """
    metadata = _metadata(model, card_ids_sha256, embedding_sha256)
    tensors = {key: p.detach().cpu().contiguous() for key, p in _public(model).items()}
    if any(not torch.isfinite(x).all() for x in tensors.values()):
        raise ValueError("non-finite feat4 parameter")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path), metadata=metadata)


@torch.no_grad()
def load_v4_inference_safetensors(
    path: str | Path, model: V4Model, *, card_ids_sha256: str, embedding_sha256: str
) -> V4Model:
    """核完整个文件后原位加载，失败时保持原参数不变

    Args:
        path: 输入 safetensors 文件。
        model: 已按正确卡表和配置构造的公开模型。
        card_ids_sha256: 当前卡牌顺序的摘要。
        embedding_sha256: 当前卡文文件或零底座摘要。

    Returns:
        已切换到推理模式的模型，动词原型保持共享。

    Raises:
        ValueError: ABI、配置、卡表、键集合、形状、精度或参数有限性不一致。
    """
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        meta = reader.metadata() or {}
        if meta.get("feat_abi_version") != FEAT4_ABI_VERSION:
            raise ValueError("expected feat4 ABI")
        for key, value in _metadata(model, card_ids_sha256, embedding_sha256).items():
            if meta.get(key) != value:
                raise ValueError(f"feat4 metadata mismatch: {key}")
        params = _public(model)
        if set(reader.keys()) != set(params):
            raise ValueError("unexpected or missing feat4 parameter keys")
        tensors = {key: reader.get_tensor(key) for key in params}
        for key, p in params.items():
            t = tensors[key]
            if t.shape != p.shape or t.dtype != p.dtype or not torch.isfinite(t).all():
                raise ValueError(f"invalid feat4 parameter: {key}")
        for key, p in params.items():
            p.copy_(tensors[key])
    return model.eval()
