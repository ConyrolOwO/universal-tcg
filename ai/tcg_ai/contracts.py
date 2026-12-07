"""与 Rust `tcg-ai-bridge` 对齐的张量契约、选票形态枚举与分析协议模型"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, fields
from enum import IntEnum
from pathlib import Path
from typing import Any, Self

import torch
import yaml

GLOBAL_DIM = 96
MAX_ENTITIES = 96
ENTITY_FEAT_DIM = 48
NUM_REL_EDGE_TYPES = 8
MAX_HISTORY = 32
HISTORY_FEAT_DIM = 24
MAX_DECK_TRACKER = 48
OPP_BELIEF_SLOTS = 24
DECK_TRACKER_FEAT_DIM = 16
MAX_CANDIDATES = 64
CAND_FEAT_DIM = 40
MAX_PRIV_TOKENS = 32
PRIV_FEAT_DIM = 20

PAD_CARD_ID = 0
HIDDEN_BACK_CARD_ID = 1
CARD_ID_OFFSET = 2


def _bridge_tensor(raw: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if device.type == "cuda":
        # Keep the bridge's compact dtype on the transfer, then widen on device.
        return torch.as_tensor(raw).to(device, non_blocking=True).to(dtype=dtype)
    return torch.as_tensor(raw, dtype=dtype, device=device)


class ChoiceSchemaKind(IntEnum):
    """与 `tcg_core::choice::ChoiceSchema` 一一对应的选票形态枚举"""

    OPTION = 0
    """ 单选动作选票 """
    SET = 1
    """ 无序子集组合选票（如换牌、出兵编组、多目标） """
    ORDERED = 2
    """ 有序排列选票（如顺次打击、多触发排序） """
    ALLOCATE = 3
    """ 预算分配选票（如战斗分伤、资源分配） """


@dataclass(frozen=True)
class ModelConfig:
    """V2 策略-价值-信念网络规格配置

    Attributes:
        name: 模型档位名称（如 `v2-tiny`、`v2-base`、`v2-large`）。
        d_model: Transformer 隐层维度。
        nhead: 多头注意力头数。
        num_layers: 图偏置主干层数。
        d_ff: SwiGLU 前馈隐层维度。
        cand_layers: 候选交叉与自注意力层数。
        priv_layers: 训练期特权 Critic 交叉注意力层数。
        card_proj_dim: 冻结卡文向量线性投影维度。
        card_struct_dim: 结构化机制特征维度。
        card_delta_dim: 可训练单卡残差嵌入维度。
        dropout: 注意力与前馈丢弃率。
    """

    name: str = "v2-tiny"
    d_model: int = 192
    nhead: int = 4
    num_layers: int = 3
    d_ff: int = 512
    cand_layers: int = 2
    priv_layers: int = 2
    card_proj_dim: int = 96
    card_struct_dim: int = 64
    card_delta_dim: int = 32
    dropout: float = 0.0

    @classmethod
    def from_yaml(cls, path: Path) -> ModelConfig:
        """从 YAML 配置文件加载模型规格

        Args:
            path: YAML 配置文件路径。

        Returns:
            解析后的 `ModelConfig` 实例。
        """
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(**raw)


@dataclass
class PublicObsBatch:
    """严格脱敏后的公开批量观测张量容器（禁止包含任何隐藏真值）"""

    global_feat: torch.Tensor
    entity_card_id: torch.Tensor
    entity_num_feat: torch.Tensor
    entity_mask: torch.Tensor
    rel_edge_type: torch.Tensor
    history_card_id: torch.Tensor
    history_feat: torch.Tensor
    history_mask: torch.Tensor
    deck_tracker_card_id: torch.Tensor
    deck_tracker_feat: torch.Tensor
    deck_tracker_mask: torch.Tensor
    cand_card_id: torch.Tensor
    cand_feat: torch.Tensor
    cand_src_ptr: torch.Tensor
    cand_dst_ptr: torch.Tensor
    cand_mask: torch.Tensor
    choice_schema_kind: torch.Tensor
    choice_min_items: torch.Tensor
    choice_max_items: torch.Tensor
    choice_budget: torch.Tensor
    choice_candidate_count: torch.Tensor
    acting_seat: torch.Tensor
    done: torch.Tensor
    winner_code: torch.Tensor
    choice_alloc_min_each: torch.Tensor | None = None
    choice_alloc_max_each: torch.Tensor | None = None
    choice_alloc_allow_unused: torch.Tensor | None = None

    @classmethod
    def concat(cls, batches: Sequence[Self]) -> Self:
        """沿批量维度合并公开观测，保留可选分配约束的缺省语义

        Args:
            batches: 非空的公开观测批次序列。
        Returns:
            合并后的公开观测批次。
        Raises:
            ValueError: 批次序列为空。
        """
        if not batches:
            raise ValueError("至少需要一个公开观测批次")
        allocation_fields = {"choice_alloc_min_each", "choice_alloc_max_each", "choice_alloc_allow_unused"}
        merged: dict[str, torch.Tensor | None] = {}
        for descriptor in fields(cls):
            name = descriptor.name
            parts = [getattr(batch, name) for batch in batches]
            if name in allocation_fields:
                if all(part is None for part in parts):
                    merged[name] = None
                    continue
                for index, batch in enumerate(batches):
                    if parts[index] is not None:
                        continue
                    if name == "choice_alloc_max_each":
                        parts[index] = batch.choice_budget.clamp_min(1)
                    else:
                        dtype = torch.bool if name == "choice_alloc_allow_unused" else torch.long
                        parts[index] = torch.zeros_like(batch.choice_budget, dtype=dtype)
            merged[name] = torch.cat(parts, dim=0)
        return cls(**merged)

    @classmethod
    def from_bridge_dict(cls, raw: dict[str, Any], device: torch.device) -> PublicObsBatch:
        """将 Rust `observe_public()` 返回的 NumPy 字典转为目标设备上的 Torch 张量

        Args:
            raw: `_tcg_ai_bridge.RiftboundEnvPool.observe_public()` 返回的数组字典。
            device: 目标计算设备（CPU 或 CUDA）。

        Returns:
            对齐契约形状与数据类型的 `PublicObsBatch`。
        """
        alloc_min_each = raw.get("choice_alloc_min_each")
        alloc_max_each = raw.get("choice_alloc_max_each")
        alloc_allow_unused = raw.get("choice_alloc_allow_unused")
        return cls(
            global_feat=_bridge_tensor(raw["global_feat"], torch.float32, device),
            entity_card_id=_bridge_tensor(raw["entity_card_id"], torch.long, device),
            entity_num_feat=_bridge_tensor(raw["entity_num_feat"], torch.float32, device),
            entity_mask=_bridge_tensor(raw["entity_mask"], torch.bool, device),
            rel_edge_type=_bridge_tensor(raw["rel_edge_type"], torch.long, device),
            history_card_id=_bridge_tensor(raw["history_card_id"], torch.long, device),
            history_feat=_bridge_tensor(raw["history_feat"], torch.float32, device),
            history_mask=_bridge_tensor(raw["history_mask"], torch.bool, device),
            deck_tracker_card_id=_bridge_tensor(raw["deck_tracker_card_id"], torch.long, device),
            deck_tracker_feat=_bridge_tensor(raw["deck_tracker_feat"], torch.float32, device),
            deck_tracker_mask=_bridge_tensor(raw["deck_tracker_mask"], torch.bool, device),
            cand_card_id=_bridge_tensor(raw["cand_card_id"], torch.long, device),
            cand_feat=_bridge_tensor(raw["cand_feat"], torch.float32, device),
            cand_src_ptr=_bridge_tensor(raw["cand_src_ptr"], torch.long, device),
            cand_dst_ptr=_bridge_tensor(raw["cand_dst_ptr"], torch.long, device),
            cand_mask=_bridge_tensor(raw["cand_mask"], torch.bool, device),
            choice_schema_kind=_bridge_tensor(raw["choice_schema_kind"], torch.long, device),
            choice_min_items=_bridge_tensor(raw["choice_min_items"], torch.long, device),
            choice_max_items=_bridge_tensor(raw["choice_max_items"], torch.long, device),
            choice_budget=_bridge_tensor(raw["choice_budget"], torch.long, device),
            choice_candidate_count=_bridge_tensor(raw["choice_candidate_count"], torch.long, device),
            acting_seat=_bridge_tensor(raw["acting_seat"], torch.long, device),
            done=_bridge_tensor(raw["done"], torch.bool, device),
            winner_code=_bridge_tensor(raw["winner_code"], torch.long, device),
            choice_alloc_min_each=(
                _bridge_tensor(alloc_min_each, torch.long, device) if alloc_min_each is not None else None
            ),
            choice_alloc_max_each=(
                _bridge_tensor(alloc_max_each, torch.long, device) if alloc_max_each is not None else None
            ),
            choice_alloc_allow_unused=(
                _bridge_tensor(alloc_allow_unused, torch.bool, device) if alloc_allow_unused is not None else None
            ),
        )

    @property
    def batch_size(self) -> int:
        """返回当前批量大小"""
        return int(self.global_feat.shape[0])


@dataclass
class PrivilegedObsBatch:
    """仅训练期使用的特权真值张量批次（供 `PrivilegedCriticHead` 与 `BeliefHead` 监督）"""

    priv_card_id: torch.Tensor
    priv_feat: torch.Tensor
    priv_mask: torch.Tensor
    belief_target: torch.Tensor

    @classmethod
    def concat(cls, batches: Sequence[Self]) -> Self:
        """沿批量维度合并训练期特权观测

        Args:
            batches: 非空的特权观测批次序列。
        Returns:
            合并后的特权观测批次。
        Raises:
            ValueError: 批次序列为空。
        """
        if not batches:
            raise ValueError("至少需要一个特权观测批次")
        return cls(
            priv_card_id=torch.cat([batch.priv_card_id for batch in batches], dim=0),
            priv_feat=torch.cat([batch.priv_feat for batch in batches], dim=0),
            priv_mask=torch.cat([batch.priv_mask for batch in batches], dim=0),
            belief_target=torch.cat([batch.belief_target for batch in batches], dim=0),
        )

    @classmethod
    def from_bridge_dict(cls, raw: dict[str, Any], device: torch.device) -> PrivilegedObsBatch:
        """将 Rust `observe_privileged()` 返回的 NumPy 字典转为 Torch 张量

        Args:
            raw: `_tcg_ai_bridge.RiftboundEnvPool.observe_privileged()` 返回的数组字典。
            device: 目标计算设备。

        Returns:
            训练期专用的 `PrivilegedObsBatch`。
        """
        return cls(
            priv_card_id=_bridge_tensor(raw["priv_card_id"], torch.long, device),
            priv_feat=_bridge_tensor(raw["priv_feat"], torch.float32, device),
            priv_mask=_bridge_tensor(raw["priv_mask"], torch.bool, device),
            belief_target=_bridge_tensor(raw["belief_target"], torch.float32, device),
        )


@dataclass
class CandidateAnalysis:
    """单个根候选动作的 Stockfish 风格分析条目"""

    candidate_index: int
    label: str
    prior_prob: float
    visit_share: float
    q_mean: float
    q_std: float
    risk_adjusted_score: float
    principal_variation: list[str] = field(default_factory=list)


@dataclass
class CardBelief:
    """对手未知池单卡在手概率条目"""

    card_slug: str
    prob_in_hand: float
    affordable_now: bool


@dataclass
class AnalyzePositionResponse:
    """对接 `tcg-ui` 回放与查验台的 Stockfish 风格局势分析契约"""

    request_id: str
    viewer_seat: int
    budget_profile: str
    simulations_completed: int
    worlds_sampled: int
    elapsed_ms: int
    public_winrate: float
    search_winrate: float
    winrate_std_across_worlds: float
    played_action_delta: float | None = None
    blunder_grade: str | None = None
    top_candidates: list[CandidateAnalysis] = field(default_factory=list)
    opponent_hand_belief: list[CardBelief] = field(default_factory=list)
