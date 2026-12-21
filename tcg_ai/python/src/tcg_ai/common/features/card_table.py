"""离线卡文语义向量与规则包静态结构特征的对齐加载"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors.torch import load_file

from tcg_ai.common.features.contracts import (
    CARD_ID_OFFSET,
    CARD_STRUCT_DIM,
    DEFAULT_CARD_EMB_DIM,
    compute_card_ids_sha256,
    compute_file_sha256,
)

if TYPE_CHECKING:
    import numpy as np


@dataclass
class CardFeatureTable:
    """按规则包词表顺序对齐的冻结卡文嵌入与结构特征

    Attributes:
        frozen_embeddings: 形状为 [V, D_emb] 的卡文向量矩阵，含 PAD 与 HIDDEN_BACK 零行。
        struct_features: 同序的公开结构化机制特征。
        matched_count: 从外置向量表对齐到的卡牌数。
        total_cards: 规则包内卡牌定义数。
        card_ids_sha256: 有序卡牌 ID 的 SHA-256，离线零底座时为空。
        embedding_sha256: 原始嵌入文件的 SHA-256，离线零底座时为空。
    """

    frozen_embeddings: torch.Tensor
    struct_features: torch.Tensor
    matched_count: int
    total_cards: int
    card_ids_sha256: str | None = None
    embedding_sha256: str | None = None

    @property
    def vocab_size(self) -> int:
        """返回包含预留槽位的总词表大小"""
        return int(self.frozen_embeddings.shape[0])

    @property
    def emb_dim(self) -> int:
        """返回冻结卡文嵌入的原始维度"""
        return int(self.frozen_embeddings.shape[1])


def load_aligned_card_features(
    pack_card_ids: list[str],
    safetensors_path: Path | None = None,
    manifest_path: Path | None = None,
    struct_dim: int = CARD_STRUCT_DIM,
    fallback_emb_dim: int = DEFAULT_CARD_EMB_DIM,
    *,
    struct_features: np.ndarray | torch.Tensor | None = None,
    strict_alignment: bool = True,
) -> CardFeatureTable:
    """按规则包卡牌顺序对齐冻结卡文向量和 Rust 静态结构特征

    Args:
        pack_card_ids: RiftboundEnvPool.card_ids() 导出的卡牌 ID 顺序。
        safetensors_path: 外置卡文向量路径，缺省时返回确定性零向量。
        manifest_path: 逐行对齐清单，缺省时使用同名 JSON 文件。
        struct_dim: 无结构特征输入时使用的结构维度，真实 feat3 固定为 64。
        fallback_emb_dim: 离线零底座的嵌入维度，默认 1024。
        struct_features: RiftboundEnvPool.card_struct_features() 导出的结构矩阵。
        strict_alignment: 是否要求规则包每个 ID 唯一匹配一条向量，默认开启。

    Returns:
        包含 PAD 和 HIDDEN_BACK 两行的对齐卡表。

    Raises:
        FileNotFoundError: 显式指定的嵌入文件不存在。
        ValueError: 结构、向量、清单或对齐结果不满足约定。
    """
    total_cards = len(pack_card_ids)
    vocab_size = total_cards + CARD_ID_OFFSET
    structural = _structure_table(struct_features, vocab_size, struct_dim)
    if safetensors_path is None:
        return CardFeatureTable(
            frozen_embeddings=torch.zeros((vocab_size, fallback_emb_dim), dtype=torch.float32),
            struct_features=structural,
            matched_count=0,
            total_cards=total_cards,
        )

    embedding_sha256 = compute_file_sha256(safetensors_path)
    matrix = _embedding_matrix(safetensors_path)
    manifest_path = manifest_path or Path(safetensors_path).with_suffix(".json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if not isinstance(manifest, dict):
        raise ValueError(f"卡文向量清单须为 JSON 对象：{manifest_path}")

    card_ids_sha256 = compute_card_ids_sha256(pack_card_ids)
    _validate_embedding_manifest(
        manifest,
        embedding_sha256,
        int(matrix.shape[1]),
        card_ids_sha256 if strict_alignment else None,
    )
    id_to_row = _manifest_rows(manifest, strict_alignment)
    pack_rows: list[int] = []
    embedding_rows: list[int] = []
    for pack_index, card_id in enumerate(pack_card_ids, CARD_ID_OFFSET):
        row = id_to_row.get(card_id)
        if row is None and not strict_alignment:
            row = id_to_row.get(card_id.partition(":")[2])
        if row is not None and 0 <= row < matrix.shape[0]:
            pack_rows.append(pack_index)
            embedding_rows.append(row)

    matched = len(embedding_rows)
    if strict_alignment and (matched != total_cards or len(set(embedding_rows)) != total_cards):
        unmatched = next((card for card in pack_card_ids if not 0 <= id_to_row.get(card, -1) < matrix.shape[0]), None)
        detail = f"，首个未对齐卡牌 {unmatched}" if unmatched is not None else "，存在重复映射"
        raise ValueError(f"卡文向量严格对齐失败：匹配 {matched}/{total_cards}{detail}")

    frozen = matrix.new_zeros((vocab_size, matrix.shape[1]))
    frozen[pack_rows] = matrix[embedding_rows]
    return CardFeatureTable(frozen, structural, matched, total_cards, card_ids_sha256, embedding_sha256)


def _structure_table(
    values: np.ndarray | torch.Tensor | None,
    vocab_size: int,
    struct_dim: int,
) -> torch.Tensor:
    if values is None:
        return torch.zeros((vocab_size, struct_dim), dtype=torch.float32)
    structural = torch.as_tensor(values, device="cpu").detach()
    if struct_dim != CARD_STRUCT_DIM or structural.shape != (vocab_size, CARD_STRUCT_DIM):
        raise ValueError(f"feat3 卡牌结构表应为 ({vocab_size}, {CARD_STRUCT_DIM})，实际为 {tuple(structural.shape)}")
    if structural.is_complex() or (structural[:CARD_ID_OFFSET] != 0).any():
        raise ValueError("feat3 卡牌结构表须为实数，且 PAD 与 HIDDEN_BACK 行全零")
    structural = structural.to(torch.float32)
    if not torch.isfinite(structural).all():
        raise ValueError("feat3 卡牌结构表必须全部有限，且 PAD 与 HIDDEN_BACK 行全零")
    return structural.clone(memory_format=torch.contiguous_format)


def _embedding_matrix(path: Path) -> torch.Tensor:
    tensors = load_file(str(path))
    if "embeddings" in tensors:
        matrix = tensors["embeddings"]
    elif len(tensors) == 1:
        matrix = next(iter(tensors.values()))
    else:
        raise ValueError(f"向量文件必须提供唯一的卡文矩阵：{path}")
    matrix = matrix.to(dtype=torch.float32)
    if matrix.ndim != 2 or not matrix.shape[1] or not torch.isfinite(matrix).all():
        raise ValueError(f"卡文向量须为有限的二维矩阵：{path}")
    return matrix


def _validate_embedding_manifest(
    manifest: dict[str, Any],
    embedding_sha256: str,
    embedding_dim: int,
    card_ids_sha256: str | None,
) -> None:
    for hash_key in ("sha256", "matrix_sha256"):
        if hash_key in manifest and manifest[hash_key] != embedding_sha256:
            raise ValueError(f"卡文清单字段 {hash_key} 与嵌入文件不一致")
    model = manifest.get("model") or {}
    if not isinstance(model, dict):
        raise ValueError("卡文清单字段 model 须为对象")
    for descriptor, key in ((manifest, "embedding_dim"), (model, "dimensions")):
        if key in descriptor and descriptor[key] != embedding_dim:
            raise ValueError(f"卡文清单字段 {key} 与嵌入维度不一致")

    scope = manifest.get("scope") or {}
    if not isinstance(scope, dict):
        raise ValueError("卡文清单字段 scope 须为对象")
    if (
        card_ids_sha256 is not None
        and "ordered_card_ids_sha256" in scope
        and scope["ordered_card_ids_sha256"] != card_ids_sha256
    ):
        raise ValueError("卡文清单字段 ordered_card_ids_sha256 与规则包卡表不一致")


def _manifest_rows(manifest: dict[str, Any], strict: bool) -> dict[str, int]:
    entries = next((manifest[key] for key in ("rows", "cards", "items", "entries") if key in manifest), None)
    if isinstance(entries, list):
        raw_rows = []
        for index, entry in enumerate(entries):
            if isinstance(entry, str):
                raw_rows.append((entry, index))
            elif isinstance(entry, dict):
                card_id = entry.get("card_id") or entry.get("id") or entry.get("slug")
                row = entry.get("card_def_id", entry.get("row", entry.get("index", index)))
                raw_rows.append((card_id, row))
            elif strict:
                raise ValueError(f"卡文清单第 {index} 行缺少卡牌 ID 与向量行号")
    elif isinstance(id_to_row := manifest.get("card_id_to_row"), dict):
        raw_rows = list(id_to_row.items())
    else:
        raw_rows = []

    rows: dict[str, int] = {}
    for card_id, row in raw_rows:
        if not isinstance(card_id, str) or not card_id or type(row) is not int or row < 0:
            if strict:
                raise ValueError("卡文清单的卡牌 ID 或向量行号无效")
            continue
        if strict and card_id in rows:
            raise ValueError(f"卡文清单包含重复卡牌 ID：{card_id}")
        rows[card_id] = row
    return rows
