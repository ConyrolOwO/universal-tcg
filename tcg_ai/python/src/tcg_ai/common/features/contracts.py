"""与 Rust `tcg-ai-bridge` 对齐的张量契约、产物 ABI 与分析协议模型"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from enum import IntEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file

if TYPE_CHECKING:
    from torch import nn

FEAT_ABI_VERSION = "feat3"
GLOBAL_DIM = 136
CHOICE_META_DIM = 16
MAX_ENTITIES = 96
ENTITY_FEAT_DIM = 80
NUM_REL_EDGE_TYPES = 11
MAX_HISTORY = 32
HISTORY_FEAT_DIM = 16
MAX_DECK_TRACKER = 48
OPP_BELIEF_SLOTS = 24
DECK_TRACKER_FEAT_DIM = 16
MAX_CANDIDATES = 64
CAND_FEAT_DIM = 32
MAX_PRIV_TOKENS = 32
PRIV_FEAT_DIM = 20
CARD_STRUCT_DIM = 64
NUM_ACTION_KINDS = 1024
AUX_TEMPO_DIM = 3
DEFAULT_CARD_EMB_DIM = 1024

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


class TerminalStatus(IntEnum):
    """终局原因及其监督有效性编码"""

    DECISIVE = 0
    """ 正常结束且有胜负，可用于价值监督 """
    RULE_DRAW = 1
    """ 规则和局，可按半分用于价值监督 """
    DECISION_CAP = 2
    """ 达到决策步数上限，屏蔽终局监督 """
    ENGINE_ERROR = 3
    """ 引擎异常中止，屏蔽终局监督 """


@dataclass(frozen=True)
class ModelConfig:
    """V3 策略价值信念网络规格配置

    Attributes:
        name: 模型档位名称（如 `v3-tiny`、`v3-base`、`v3-large`）。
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
        option_logit_cap: 单选 logit 的软上限，为 None 时使用原始 logit。
        embed_init_std: 五个序列和动作嵌入的初始化标准差，为 None 时沿用 PyTorch 初始化。
        concat_choice_meta_to_cls: 是否为 CLS 拼入选票元信息与公开来源牌。
        value_use_cand_summary: 是否为公开价值头加入合法候选摘要。
        detach_backbone_for_priv: 是否阻止特权价值损失回传至公开主干。
        use_aux_search_value_head: 是否启用训练期搜索价值辅助头。
    """

    name: str = "v3-tiny"
    d_model: int = 192
    nhead: int = 4
    num_layers: int = 3
    d_ff: int = 512
    cand_layers: int = 2
    priv_layers: int = 2
    card_proj_dim: int = 96
    card_struct_dim: int = CARD_STRUCT_DIM
    card_delta_dim: int = 32
    dropout: float = 0.0
    option_logit_cap: float | None = None
    embed_init_std: float | None = 0.02
    concat_choice_meta_to_cls: bool = False
    value_use_cand_summary: bool = False
    detach_backbone_for_priv: bool = False
    use_aux_search_value_head: bool = False

    def __post_init__(self) -> None:
        cap = self.option_logit_cap
        if cap is not None and (not math.isfinite(cap) or cap <= 0):
            raise ValueError("option_logit_cap 必须为有限正数")
        std = self.embed_init_std
        if std is not None and (not math.isfinite(std) or std < 0):
            raise ValueError("embed_init_std 必须为有限非负数")

    @classmethod
    def from_yaml(cls, path: Path) -> ModelConfig:
        """从 YAML 配置文件加载模型规格

        Args:
            path: YAML 配置文件路径。

        Returns:
            解析后的 `ModelConfig` 实例。

        Raises:
            ValueError: YAML 顶层不是模型配置映射。
        """
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"模型配置须为 YAML 映射：{path}")
        return cls(**raw)

    def to_canonical_json(self) -> str:
        """按稳定键序序列化完整模型配置

        Returns:
            包含所有字段及默认值的紧凑 JSON。
        """
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

    def for_inference(self) -> ModelConfig:
        """生成关闭特权梯度开关和搜索价值辅助头的部署配置

        Returns:
            保留公开网络参数的部署模型配置。
        """
        return replace(self, use_aux_search_value_head=False, detach_backbone_for_priv=False)


def compute_file_sha256(path: Path) -> str:
    """计算文件字节的 SHA-256

    Args:
        path: 待校验文件的路径。

    Returns:
        小写十六进制 SHA-256 摘要。
    """
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compute_card_ids_sha256(card_ids: Sequence[str]) -> str:
    """按 V3 卡文清单格式计算有序卡牌 ID 的 SHA-256

    Args:
        card_ids: 按规则包顺序排列、不含预留槽的卡牌 ID。

    Returns:
        逐行编码为 UTF-8 并包含末尾换行的 SHA-256 摘要。
    """
    return hashlib.sha256(("\n".join(card_ids) + "\n").encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ArtifactAbiMetadata:
    """跨分片、训练断点与公开推理权重共享的产物标识

    Attributes:
        feat_abi_version: Rust 与 Python 约定的特征版本。
        pack_sha256: 原始规则包文件的 SHA-256。
        card_ids_sha256: 规则包有序卡牌 ID 的 SHA-256。
        embedding_sha256: 冻结卡文嵌入文件的 SHA-256。
        model_config_json: 模型配置规范 JSON。推理产物保存部署配置。
    """

    feat_abi_version: str
    pack_sha256: str
    card_ids_sha256: str
    embedding_sha256: str
    model_config_json: str


def _metadata_text(value: Any, name: str) -> str:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"产物 ABI 字段 {name} 缺失或不是非空字符串")
    return value


def _require_feat3(value: Any) -> None:
    version = _metadata_text(value, "feat_abi_version")
    if version != FEAT_ABI_VERSION:
        raise ValueError(f"feat_abi_version 应为 {FEAT_ABI_VERSION}，实际为 {version}")


def _abi_values(metadata: ArtifactAbiMetadata | Mapping[str, Any]) -> dict[str, str]:
    raw = asdict(metadata) if isinstance(metadata, ArtifactAbiMetadata) else metadata
    if not isinstance(raw, Mapping):
        raise ValueError("产物 ABI 元数据必须为映射")
    values = {
        descriptor.name: _metadata_text(raw.get(descriptor.name), descriptor.name)
        for descriptor in fields(ArtifactAbiMetadata)
    }
    _require_feat3(values["feat_abi_version"])
    return values


def validate_abi_metadata(
    metadata: ArtifactAbiMetadata | Mapping[str, Any],
    expected_metadata: ArtifactAbiMetadata | Mapping[str, Any],
) -> ArtifactAbiMetadata:
    """强校验分片、训练断点或公开权重头的产物标识

    Args:
        metadata: 实际元数据，可传入载有字符串标量的 NumPy 分片或训练断点元数据映射。
        expected_metadata: 当前规则包、卡表、嵌入与网络配置的完整元数据。

    Returns:
        校验通过的 feat3 元数据。

    Raises:
        ValueError: 字段缺失、版本不兼容，或规则包、卡表、嵌入与配置任一字段不匹配。
    """
    actual = _abi_values(metadata)
    expected = _abi_values(expected_metadata)
    for name, value in expected.items():
        if actual[name] != value:
            raise ValueError(f"产物 ABI 字段 {name} 与当前配置不匹配")
    return ArtifactAbiMetadata(**actual)


def _is_training_weight(name: str) -> bool:
    return any(
        part in {"priv", "aux_search_value_head"} or part.startswith(("priv_", "privileged"))
        for part in name.lower().split(".")
    )


def _inference_abi_values(metadata: ArtifactAbiMetadata | Mapping[str, Any]) -> dict[str, str]:
    values = _abi_values(metadata)
    config_json = values["model_config_json"]
    try:
        config = ModelConfig(**json.loads(config_json))
        canonical = config.to_canonical_json()
    except (TypeError, ValueError) as error:
        raise ValueError("产物 ABI 字段 model_config_json 必须是完整的规范模型配置 JSON") from error
    if canonical != config_json or not (
        isinstance(config.use_aux_search_value_head, bool) and isinstance(config.detach_backbone_for_priv, bool)
    ):
        raise ValueError("产物 ABI 字段 model_config_json 必须是完整的规范模型配置 JSON")
    values["model_config_json"] = config.for_inference().to_canonical_json()
    return values


def save_inference_safetensors(path: Path, net: nn.Module, metadata: ArtifactAbiMetadata) -> None:
    """保存带 ABI 头的公开推理权重

    Args:
        path: 推理 safetensors 产物路径。
        net: 提供公开模型参数的 PyTorch 模块。
        metadata: 当前规则包、卡表、嵌入与网络配置的完整元数据，写入时转换为部署配置。

    Raises:
        ValueError: 产物元数据无效、与网络配置不匹配，或没有可导出的公开张量。
    """
    header = _inference_abi_values(metadata)
    config = getattr(net, "config", None)
    if isinstance(config, ModelConfig) and header["model_config_json"] != config.for_inference().to_canonical_json():
        raise ValueError("产物 ABI 字段 model_config_json 与导出的网络配置不匹配")
    weights = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in net.state_dict().items()
        if not _is_training_weight(name)
    }
    if not weights:
        raise ValueError("模型没有可导出的公开权重")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        save_file(weights, str(staged), metadata=header)
        staged.replace(path)


def load_inference_safetensors(
    path: Path,
    *,
    expected_metadata: ArtifactAbiMetadata | Mapping[str, Any],
) -> dict[str, torch.Tensor]:
    """校验推理产物 ABI 后加载 CPU 上的公开权重

    Args:
        path: 推理 safetensors 产物路径。
        expected_metadata: 当前规则包、卡表、嵌入与网络配置的完整元数据，按部署配置比较。

    Returns:
        经过 ABI 校验的公开模型权重字典。

    Raises:
        ValueError: 元数据缺失或不匹配，或产物包含训练专用权重。

    Notes:
        用 `ModelConfig.for_inference()` 构建部署模型，再用返回的字典严格加载公开权重。
    """
    with safe_open(str(path), framework="pt", device="cpu") as artifact:
        validate_abi_metadata(
            _inference_abi_values(artifact.metadata() or {}), _inference_abi_values(expected_metadata)
        )
        keys = artifact.keys()
        if not keys or any(_is_training_weight(key) for key in keys):
            raise ValueError("推理产物必须包含公开权重且不可含训练专用权重")
        return {key: artifact.get_tensor(key) for key in keys}


@dataclass
class PublicObsBatch:
    """严格脱敏后的 feat3 公开批量观测

    Attributes:
        global_feat: 公开局势特征。
        choice_meta_feat: 归一化选票元信息。
        prompt_source_card_id: 可见选票来源的卡牌索引。
        prompt_source_ptr: 选票来源实体的槽位，无指向时为 -1。
        entity_card_id: 公开实体的卡牌索引。
        entity_num_feat: 公开实体状态特征。
        entity_mask: 有效实体槽位掩码。
        rel_edge_type: 公开实体之间的有向边类型。
        history_card_id: 行动历史记录的可见卡牌索引。
        history_action_kind: 行动历史记录的离散动作码。
        history_feat: 公开行动历史特征。
        history_mask: 有效历史槽位掩码。
        deck_tracker_card_id: 记牌器中的卡牌索引。
        deck_tracker_feat: 记牌器公开特征。
        deck_tracker_mask: 有效记牌槽位掩码。
        cand_card_id: 合法候选的可见卡牌索引。
        cand_action_kind: 合法候选的离散动作码。
        cand_feat: 公开动作候选特征。
        cand_src_ptr: 候选动作的源实体槽位。
        cand_dst_ptr: 候选动作的目标实体槽位。
        cand_mask: 有效候选槽位掩码。
        choice_schema_kind: 当前选票的形态。
        choice_min_items: 原生选票允许选择的最少目标数量。
        choice_max_items: 原生选票允许选择的最多目标数量。
        choice_budget: 原生分配总预算。
        choice_candidate_count: 公开合法候选数量。
        acting_seat: 当前行动席位。
        done: 对局是否结束。
        winner_code: 桥接层胜者编码。
        choice_alloc_min_each: 原生单目标分配下限。
        choice_alloc_max_each: 原生单目标分配上限。
        choice_alloc_allow_unused: 原生选票是否允许剩余预算。
    """

    global_feat: torch.Tensor
    choice_meta_feat: torch.Tensor
    prompt_source_card_id: torch.Tensor
    prompt_source_ptr: torch.Tensor
    entity_card_id: torch.Tensor
    entity_num_feat: torch.Tensor
    entity_mask: torch.Tensor
    rel_edge_type: torch.Tensor
    history_card_id: torch.Tensor
    history_action_kind: torch.Tensor
    history_feat: torch.Tensor
    history_mask: torch.Tensor
    deck_tracker_card_id: torch.Tensor
    deck_tracker_feat: torch.Tensor
    deck_tracker_mask: torch.Tensor
    cand_card_id: torch.Tensor
    cand_action_kind: torch.Tensor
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
        """沿批量维度合并公开观测，保留原生分配约束

        Args:
            batches: 非空的公开观测批次序列。

        Returns:
            合并后的公开观测批次。

        Raises:
            ValueError: 批次序列为空，或活动分配选票缺少原生分配约束。
        """
        if not batches:
            raise ValueError("至少需要一个公开观测批次")
        allocation_fields = {"choice_alloc_min_each", "choice_alloc_max_each", "choice_alloc_allow_unused"}
        merged: dict[str, torch.Tensor | None] = {}
        for descriptor in fields(cls):
            name = descriptor.name
            parts = [getattr(batch, name) for batch in batches]
            if name in allocation_fields:
                for batch, part in zip(batches, parts, strict=True):
                    if part is None and ((batch.choice_schema_kind == ChoiceSchemaKind.ALLOCATE) & ~batch.done).any():
                        raise ValueError(f"活动 Allocate 选票缺少原生字段 {name}")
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
    def from_bridge_dict(cls, raw: Mapping[str, Any], device: torch.device) -> PublicObsBatch:
        """将 feat3 公开观测数组转为目标设备上的 Torch 张量

        Args:
            raw: `RiftboundEnvPool.observe_public()` 返回的字典或同布局公开观测数组。
            device: 目标计算设备（CPU 或 CUDA）。

        Returns:
            对齐契约形状与数据类型的 `PublicObsBatch`。

        Raises:
            ValueError: 版本、观测形状或分配约束不符合 feat3。
        """
        if "feat_abi_version" in raw:
            _require_feat3(raw["feat_abi_version"])

        global_shape = getattr(raw.get("global_feat"), "shape", ())
        if len(global_shape) != 2 or global_shape[1] != GLOBAL_DIM:
            raise ValueError(f"feat3 global_feat 应为 [B, {GLOBAL_DIM}]，实际为 {global_shape}")
        batch = global_shape[0]
        expected_shapes = {
            "choice_meta_feat": (batch, CHOICE_META_DIM),
            "prompt_source_card_id": (batch,),
            "prompt_source_ptr": (batch,),
            "entity_num_feat": (batch, MAX_ENTITIES, ENTITY_FEAT_DIM),
            "history_feat": (batch, MAX_HISTORY, HISTORY_FEAT_DIM),
            "history_action_kind": (batch, MAX_HISTORY),
            "cand_feat": (batch, MAX_CANDIDATES, CAND_FEAT_DIM),
            "cand_action_kind": (batch, MAX_CANDIDATES),
        }
        for name, shape in expected_shapes.items():
            actual = getattr(raw.get(name), "shape", None)
            if actual != shape:
                raise ValueError(f"feat3 {name} 应为 {shape}，实际为 {actual}")

        choice_schema_kind = _bridge_tensor(raw["choice_schema_kind"], torch.long, device)
        done = _bridge_tensor(raw["done"], torch.bool, device)
        alloc_min_each = raw.get("choice_alloc_min_each")
        alloc_max_each = raw.get("choice_alloc_max_each")
        alloc_allow_unused = raw.get("choice_alloc_allow_unused")
        if (alloc_min_each is None or alloc_max_each is None or alloc_allow_unused is None) and (
            (choice_schema_kind == ChoiceSchemaKind.ALLOCATE) & ~done
        ).any():
            raise ValueError("活动 Allocate 选票缺少原生 min_each、max_each 或 allow_unused 字段")
        return cls(
            global_feat=_bridge_tensor(raw["global_feat"], torch.float32, device),
            choice_meta_feat=_bridge_tensor(raw["choice_meta_feat"], torch.float32, device),
            prompt_source_card_id=_bridge_tensor(raw["prompt_source_card_id"], torch.long, device),
            prompt_source_ptr=_bridge_tensor(raw["prompt_source_ptr"], torch.long, device),
            entity_card_id=_bridge_tensor(raw["entity_card_id"], torch.long, device),
            entity_num_feat=_bridge_tensor(raw["entity_num_feat"], torch.float32, device),
            entity_mask=_bridge_tensor(raw["entity_mask"], torch.bool, device),
            rel_edge_type=_bridge_tensor(raw["rel_edge_type"], torch.long, device),
            history_card_id=_bridge_tensor(raw["history_card_id"], torch.long, device),
            history_action_kind=_bridge_tensor(raw["history_action_kind"], torch.long, device),
            history_feat=_bridge_tensor(raw["history_feat"], torch.float32, device),
            history_mask=_bridge_tensor(raw["history_mask"], torch.bool, device),
            deck_tracker_card_id=_bridge_tensor(raw["deck_tracker_card_id"], torch.long, device),
            deck_tracker_feat=_bridge_tensor(raw["deck_tracker_feat"], torch.float32, device),
            deck_tracker_mask=_bridge_tensor(raw["deck_tracker_mask"], torch.bool, device),
            cand_card_id=_bridge_tensor(raw["cand_card_id"], torch.long, device),
            cand_action_kind=_bridge_tensor(raw["cand_action_kind"], torch.long, device),
            cand_feat=_bridge_tensor(raw["cand_feat"], torch.float32, device),
            cand_src_ptr=_bridge_tensor(raw["cand_src_ptr"], torch.long, device),
            cand_dst_ptr=_bridge_tensor(raw["cand_dst_ptr"], torch.long, device),
            cand_mask=_bridge_tensor(raw["cand_mask"], torch.bool, device),
            choice_schema_kind=choice_schema_kind,
            choice_min_items=_bridge_tensor(raw["choice_min_items"], torch.long, device),
            choice_max_items=_bridge_tensor(raw["choice_max_items"], torch.long, device),
            choice_budget=_bridge_tensor(raw["choice_budget"], torch.long, device),
            choice_candidate_count=_bridge_tensor(raw["choice_candidate_count"], torch.long, device),
            acting_seat=_bridge_tensor(raw["acting_seat"], torch.long, device),
            done=done,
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
    """训练期的特权观测与监督信号

    Attributes:
        priv_card_id: 特权视图中的卡牌索引。
        priv_feat: 特权卡牌的结构与位置特征。
        priv_mask: 有效特权卡牌槽位掩码。
        belief_target: 对手手牌中是否存在指定牌种的监督标签。
    """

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
        """将 Rust 特权观测数组转为目标设备上的 Torch 张量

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
    """单个根候选动作的搜索分析条目

    Attributes:
        candidate_index: 公开候选索引。
        label: 用于界面展示的动作名称。
        prior_prob: 网络先验概率。
        visit_share: 搜索访问占比。
        q_mean: 按确定化世界聚合的价值均值。
        q_std: 跨世界的价值标准差。
        risk_adjusted_score: 风险调整后的价值。
        principal_variation: 搜索主变化的动作名称序列。
    """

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
    """对手未知池的单牌在手概率

    Attributes:
        card_slug: 牌种的公开标识。
        prob_in_hand: 对手至少持有一张该牌的估计概率。
        affordable_now: 公开资源是否足以支付该牌。
    """

    card_slug: str
    prob_in_hand: float
    affordable_now: bool


@dataclass
class AnalyzePositionResponse:
    """用于回放与查验界面的公开局势分析结果

    Attributes:
        request_id: 分析请求标识。
        viewer_seat: 公开观测所属席位。
        budget_profile: 采用的搜索预算预设。
        simulations_completed: 已完成的模拟数。
        worlds_sampled: 已采样的确定化世界数。
        elapsed_ms: 分析耗时（毫秒）。
        public_winrate: 公开模型估计胜率。
        search_winrate: 搜索估计胜率。
        winrate_std_across_worlds: 搜索胜率的跨世界标准差。
        played_action_delta: 已执行动作相对推荐动作的估计收益差。
        blunder_grade: 已执行动作的失误评级。
        top_candidates: 排名靠前的候选动作。
        opponent_hand_belief: 对手手牌的牌种概率。
    """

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
