"""离线外置卡文语义向量（`.safetensors` + manifest）加载与 `.tcgpak` 索引对齐"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file

from tcg_ai.contracts import CARD_ID_OFFSET


@dataclass
class CardFeatureTable:
    """按 `.tcgpak` 词表顺序对齐的冻结卡文嵌入与结构化特征表

    Attributes:
        frozen_embeddings: 形状为 `[V, D_emb]` 的只读卡文向量矩阵（含 0=PAD、1=HIDDEN_BACK 预留槽）。
        struct_features: 形状为 `[V, D_struct]` 的结构化机制特征矩阵。
        matched_count: 成功与 `.safetensors` 匹配对齐的卡牌数。
        total_cards: `.tcgpak` 内总卡牌定义数。
    """

    frozen_embeddings: torch.Tensor
    struct_features: torch.Tensor
    matched_count: int
    total_cards: int

    @property
    def vocab_size(self) -> int:
        """返回包含预留槽位的总词表大小"""
        return int(self.frozen_embeddings.shape[0])

    @property
    def emb_dim(self) -> int:
        """返回冻结卡文嵌入原始维度"""
        return int(self.frozen_embeddings.shape[1])


def load_aligned_card_features(
    pack_card_ids: list[str],
    safetensors_path: Path | None = None,
    manifest_path: Path | None = None,
    struct_dim: int = 64,
    fallback_emb_dim: int = 384,
) -> CardFeatureTable:
    """加载外置 `.safetensors` 卡文向量并按 `.tcgpak` `card_ids` 精确对齐

    Args:
        pack_card_ids: 由 `RiftboundEnvPool.card_ids()` 导出的 `.tcgpak` 卡牌 ID 列表。
        safetensors_path: 外置 `.safetensors` 文件路径；缺省时构造确定性零底座供离线单测。
        manifest_path: 同目录对齐清单 `.json` 路径；若省略则自动替换 `.safetensors` 后缀。
        struct_dim: 结构化机制特征维度（默认 64）。
        fallback_emb_dim: 未提供 `.safetensors` 时的默认嵌入维度。

    Returns:
        与 `CARD_ID_OFFSET`（`0=PAD`, `1=HIDDEN_BACK`, `2..=pack_cards`）对齐的 `CardFeatureTable`。
    """
    vocab_size = len(pack_card_ids) + CARD_ID_OFFSET
    struct_features = torch.zeros((vocab_size, struct_dim), dtype=torch.float32)

    if safetensors_path is None or not safetensors_path.exists():
        frozen = torch.zeros((vocab_size, fallback_emb_dim), dtype=torch.float32)
        return CardFeatureTable(
            frozen_embeddings=frozen,
            struct_features=struct_features,
            matched_count=0,
            total_cards=len(pack_card_ids),
        )

    tensors = load_file(str(safetensors_path))
    if not tensors:
        raise ValueError(f"向量文件不包含任何张量：{safetensors_path}")
    emb_matrix = next(iter(tensors.values())).to(dtype=torch.float32)
    emb_dim = int(emb_matrix.shape[1])

    if manifest_path is None:
        manifest_path = safetensors_path.with_suffix(".json")

    id_to_row: dict[str, int] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = (
            manifest.get("rows") or manifest.get("cards") or manifest.get("items") or manifest.get("entries") or []
        )
        if isinstance(entries, list):
            for idx, entry in enumerate(entries):
                if isinstance(entry, str):
                    id_to_row[entry] = idx
                elif isinstance(entry, dict):
                    cid = entry.get("card_id") or entry.get("id") or entry.get("slug")
                    row = entry.get("card_def_id", entry.get("row", entry.get("index", idx)))
                    if cid is not None and isinstance(row, int):
                        id_to_row[str(cid)] = row
        elif isinstance(manifest.get("card_id_to_row"), dict):
            id_to_row = {str(k): int(v) for k, v in manifest["card_id_to_row"].items()}

    frozen = torch.zeros((vocab_size, emb_dim), dtype=torch.float32)
    matched = 0
    for pack_idx, cid in enumerate(pack_card_ids):
        row_idx = id_to_row.get(cid)
        if row_idx is None and ":" in cid:
            row_idx = id_to_row.get(cid.split(":", 1)[1])
        if row_idx is not None and 0 <= row_idx < emb_matrix.shape[0]:
            frozen[pack_idx + CARD_ID_OFFSET] = emb_matrix[row_idx]
            matched += 1

    return CardFeatureTable(
        frozen_embeddings=frozen,
        struct_features=struct_features,
        matched_count=matched,
        total_cards=len(pack_card_ids),
    )
