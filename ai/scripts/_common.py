"""训练与评测 CLI 共享路径解析、张量切片与指标统计辅助模块"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass, replace
from operator import index as integer_index
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file

from tcg_ai.contracts import (
    FEAT_ABI_VERSION,
    MAX_CANDIDATES,
    ArtifactAbiMetadata,
    ChoiceSchemaKind,
    ModelConfig,
    PrivilegedObsBatch,
    PublicObsBatch,
    compute_card_ids_sha256,
    compute_file_sha256,
    load_inference_safetensors,
    validate_abi_metadata,
)
from tcg_ai.embeddings import CardFeatureTable, load_aligned_card_features
from tcg_ai.model.network import TcgPolicyValueNet

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tcg_ai.inference.service import SetActionTrace
    from tcg_ai.training.runner import AllocateDecisions, PointerDecisions, SetDecisions

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_ROOT = Path(__file__).resolve().parents[1]

_DEFAULT_PACK_REL = Path("packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak")
_DEFAULT_EMB_REL = Path("embeddings/riftbound_2026-11-29_standard_v136_tournament-validation_bge-m3-1024d.safetensors")


def _resolve_external_asset(env_var: str, rel_path: Path) -> Path:
    """按环境变量 -> `TCG_DATA_DIR` -> 仓内 `assets/` -> 同级 `tcg_database_v2/` 顺序解析外部二进制资产"""
    if explicit := os.environ.get(env_var):
        return Path(explicit)
    if data_dir := os.environ.get("TCG_DATA_DIR"):
        return Path(data_dir) / rel_path
    for root in (REPO_ROOT / "assets", REPO_ROOT.parent / "tcg_database_v2"):
        candidate = root / rel_path
        if candidate.exists():
            return candidate
    return REPO_ROOT / "assets" / rel_path


DEFAULT_PACK_PATH = _resolve_external_asset("TCG_PACK_PATH", _DEFAULT_PACK_REL)
DEFAULT_EMB_PATH = _resolve_external_asset("TCG_EMB_PATH", _DEFAULT_EMB_REL)
DEFAULT_DECKS_DIR = Path(
    os.environ.get(
        "TCG_DECKS_DIR",
        str(REPO_ROOT / "decks" / "reference" / "tournament"),
    )
)
DEFAULT_PERSONAS_PATH = AI_ROOT / "configs" / "stage1_personas.yaml"

PUB_KEYS: tuple[str, ...] = (
    "global_feat",
    "choice_meta_feat",
    "prompt_source_card_id",
    "prompt_source_ptr",
    "entity_card_id",
    "entity_num_feat",
    "entity_mask",
    "rel_edge_type",
    "history_card_id",
    "history_action_kind",
    "history_feat",
    "history_mask",
    "deck_tracker_card_id",
    "deck_tracker_feat",
    "deck_tracker_mask",
    "cand_card_id",
    "cand_action_kind",
    "cand_feat",
    "cand_src_ptr",
    "cand_dst_ptr",
    "cand_mask",
    "choice_schema_kind",
    "choice_min_items",
    "choice_max_items",
    "choice_budget",
    "choice_candidate_count",
    "acting_seat",
    "done",
    "winner_code",
)

ALLOC_KEYS = ("choice_alloc_min_each", "choice_alloc_max_each", "choice_alloc_allow_unused")
SET_KEYS = ("teacher_set_indices", "teacher_set_len", "set_step_valid_mask", "set_step_can_stop")
SET_DEFAULT_WIDTH = 8

PRIV_KEYS: tuple[str, ...] = (
    "priv_card_id",
    "priv_feat",
    "priv_mask",
    "belief_target",
)


def resolve_device(device_arg: str) -> torch.device:
    """解析目标计算设备

    Args:
        device_arg: `auto`、`cuda` 或 `cpu`。

    Returns:
        可用 `torch.device`。
    """
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def init_distributed(device_arg: str) -> tuple[torch.device, int, int, int]:
    """初始化单机单卡或 `torchrun` 多卡分布式通信组

    Args:
        device_arg: `auto`、`cuda` 或 `cpu`。

    Returns:
        `(device, rank, local_rank, world_size)` 四元组。
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        use_cuda = device_arg != "cpu" and torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        if not dist.is_initialized():
            if use_cuda:
                dist.init_process_group(backend=backend, device_id=device)
            else:
                dist.init_process_group(backend=backend)
        return device, rank, local_rank, world_size
    return resolve_device(device_arg), 0, 0, 1


def cleanup_distributed() -> None:
    """安全销毁分布式通信组"""
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


@dataclass
class _WarmupCosine:
    total_steps: int
    warmup_steps: int
    min_lr_ratio: float
    decay_start: int | None = None

    def __call__(self, step: int) -> float:
        if step >= self.total_steps:
            return self.min_lr_ratio
        if self.decay_start is None and step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        start = self.warmup_steps if self.decay_start is None else self.decay_start
        if step <= start:
            return 1.0
        progress = (step - start) / (self.total_steps - start)
        return self.min_lr_ratio + (1 - self.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2


def make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    """构建以优化器更新数计时的线性预热与余弦衰减

    Args:
        optimizer: 要调度的优化器。
        total_steps: 本轮调度的总更新数。
        warmup_frac: 线性预热占比。
        min_lr_ratio: 终点学习率相对峰值学习率的比例。

    Returns:
        可同优化器一起保存和恢复的学习率调度器。
    """
    if total_steps < 1 or not 0 <= warmup_frac < 1 or not 0 <= min_lr_ratio <= 1:
        raise ValueError("学习率调度需要正更新数、[0, 1) 的预热占比和 [0, 1] 的最低比例")
    # LambdaLR 会保存 callable 对象的状态，恢复时能一并还原调度曲线参数。
    phase = _WarmupCosine(total_steps, int(total_steps * warmup_frac), min_lr_ratio)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, phase)


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    """保存本进程使用的随机数生成器状态

    Args:
        device: 本进程的训练设备。

    Returns:
        可以通过 `torch.load(weights_only=True)` 读取的状态字典。
    """
    name, keys, pos, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "global_python_rng": random.getstate(),
        "numpy_rng": (name, keys.tolist(), pos, has_gauss, cached_gaussian),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng_state(state: dict[str, Any], device: torch.device) -> None:
    """恢复本进程的 Python、NumPy 和 PyTorch 随机状态

    Args:
        state: `capture_rng_state` 保存的生成器状态。
        device: 本进程的训练设备。
    """
    random.setstate(state["global_python_rng"])
    name, keys, pos, has_gauss, cached_gaussian = state["numpy_rng"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached_gaussian))
    torch.set_rng_state(state["torch_rng"].cpu())
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"].cpu(), device)


def load_card_table(
    card_ids: list[str],
    emb_path: Path | None,
    *,
    struct_features: np.ndarray | torch.Tensor | None = None,
    strict_alignment: bool = True,
) -> CardFeatureTable:
    """加载并与 `.tcgpak` 卡池对齐外部语义向量表

    Args:
        card_ids: 桥接层返回的卡牌 slug 列表。
        emb_path: 可选外部 `.safetensors` 路径。
        struct_features: 桥接层导出的结构特征表。
        strict_alignment: 是否强制要求每张规则包卡牌具有唯一向量。

    Returns:
        对齐后的 `CardFeatureTable`。
    """
    return load_aligned_card_features(
        card_ids, safetensors_path=emb_path, struct_features=struct_features, strict_alignment=strict_alignment
    )


def make_artifact_metadata(
    config: ModelConfig,
    card_table: CardFeatureTable,
    pack_path: Path,
    *,
    card_ids: Sequence[str] | None = None,
) -> ArtifactAbiMetadata:
    """由当前训练资产构造完整 feat3 断点与推理产物标识

    Args:
        config: 当前模型配置。
        card_table: 已与规则包对齐的卡牌特征。
        pack_path: 实际加载的规则包路径。
        card_ids: 有序卡牌 ID，离线零底座没有清单哈希时须提供。

    Returns:
        规则包、卡表、卡文向量及配置的 ABI 标识。
    Raises:
        ValueError: 卡表缺少 ID 哈希，或提供的有序 ID 与底座不一致。
    """
    ids_sha = card_table.card_ids_sha256
    if card_ids is not None:
        ordered_sha = compute_card_ids_sha256(card_ids)
        if len(card_ids) != card_table.total_cards or (ids_sha is not None and ids_sha != ordered_sha):
            raise ValueError("有序卡牌 ID 与加载的卡表不匹配")
        ids_sha = ordered_sha
    if ids_sha is None:
        raise ValueError("离线卡表需要有序卡牌 ID 以计算 card_ids_sha256")

    embedding_sha = card_table.embedding_sha256
    if embedding_sha is None:
        # 无外部向量文件的离线卡表以实际 FP32 张量标识零底座。
        matrix = card_table.frozen_embeddings.detach().cpu().numpy().astype("<f4", copy=False)
        embedding_sha = hashlib.sha256(matrix.tobytes()).hexdigest()
    return ArtifactAbiMetadata(
        FEAT_ABI_VERSION, compute_file_sha256(pack_path), ids_sha, embedding_sha, config.to_canonical_json()
    )


def _is_training_only_public_key(name: str) -> bool:
    return any(
        part in {"priv", "aux_search_value_head"} or part.startswith(("priv_", "privileged"))
        for part in name.lower().split(".")
    )


def _validate_inference_compatible_abi(
    actual_metadata: dict[str, Any] | ArtifactAbiMetadata,
    expected_metadata: ArtifactAbiMetadata,
) -> None:
    raw = actual_metadata if isinstance(actual_metadata, dict) else actual_metadata.__dict__
    if not isinstance(raw, dict) or "model_config_json" not in raw:
        validate_abi_metadata(raw if isinstance(raw, dict) else {}, expected_metadata)
        return
    try:
        actual_cfg = ModelConfig(**json.loads(str(raw["model_config_json"])))
        actual_canonical = actual_cfg.to_canonical_json()
        expected_cfg = ModelConfig(**json.loads(expected_metadata.model_config_json))
    except (TypeError, ValueError) as error:
        raise ValueError("产物 ABI 字段 model_config_json 必须是完整的规范模型配置 JSON") from error
    if actual_canonical != str(raw["model_config_json"]):
        raise ValueError("产物 ABI 字段 model_config_json 必须是完整的规范模型配置 JSON")
    normalized_actual = {**raw, "model_config_json": actual_cfg.for_inference().to_canonical_json()}
    normalized_expected = replace(expected_metadata, model_config_json=expected_cfg.for_inference().to_canonical_json())
    validate_abi_metadata(normalized_actual, normalized_expected)


def load_public_net_from_weights(
    config: ModelConfig,
    card_table: CardFeatureTable,
    weights_path: Path,
    device: torch.device,
    *,
    pack_path: Path = DEFAULT_PACK_PATH,
    expected_metadata: ArtifactAbiMetadata | None = None,
) -> TcgPolicyValueNet:
    """从 `.safetensors` 或训练 `.pt` 断点加载纯公开推理网络

    Args:
        config: 模型架构配置。
        card_table: 对齐后的卡牌特征表。
        weights_path: 权重文件路径（`.safetensors` 或 `.pt`）。
        device: 目标运行设备。
        pack_path: 实际规则包路径，用于推理产物 ABI 校验。
        expected_metadata: 已计算的完整 ABI 标识。提供时强制校验 `.safetensors` 与 `.pt` 的 feat3 ABI。

    Returns:
        已加载权重并设为 `eval()` 的公开网络。
    """
    inference_config = (
        config.for_inference()
        if (expected_metadata is not None or weights_path.name.endswith(".inference.safetensors"))
        else config
    )
    if weights_path.name.endswith(".inference.safetensors") or (
        weights_path.suffix == ".safetensors" and expected_metadata is not None
    ):
        metadata = expected_metadata or make_artifact_metadata(config, card_table, pack_path)
        _validate_inference_compatible_abi(
            metadata, replace(metadata, model_config_json=inference_config.to_canonical_json())
        )
        state = load_inference_safetensors(
            weights_path,
            expected_metadata=replace(metadata, model_config_json=inference_config.to_canonical_json()),
        )
    elif weights_path.suffix == ".safetensors":
        state = load_file(str(weights_path), device=str(device))
    else:
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        if expected_metadata is not None:
            if not isinstance(ckpt, dict):
                raise ValueError("训练断点必须为包含 abi_metadata 与 policy_net 的字典")
            _validate_inference_compatible_abi(ckpt.get("abi_metadata", {}), expected_metadata)
        state = ckpt["policy_net"] if isinstance(ckpt, dict) and "policy_net" in ckpt else ckpt
    if not inference_config.use_aux_search_value_head:
        state = {name: tensor for name, tensor in state.items() if not _is_training_only_public_key(name)}
    net = TcgPolicyValueNet(inference_config, card_table).to(device)
    net.load_state_dict(state, strict=True)
    return net.eval()


def load_warmstart_public_net(
    config: ModelConfig,
    card_table: CardFeatureTable,
    weights_path: Path,
    device: torch.device,
    *,
    expected_metadata: ArtifactAbiMetadata,
) -> TcgPolicyValueNet:
    """加载 Stage 3 ExIt 热启动网络，支持为纯公开权重按需挂载新初始化的 `aux_search_value_head`

    Args:
        config: Stage 3 训练使用的模型配置（可启用 `use_aux_search_value_head=True`）。
        card_table: 已与规则包对齐的卡牌特征表。
        weights_path: 热启动权重路径（`.inference.safetensors` 或 `.pt`）。
        device: 目标训练设备。
        expected_metadata: 当前训练资产对应的完整 `feat3` ABI 标识。

    Returns:
        已完成 ABI 强校验并载入主干及公开头参数的 `TcgPolicyValueNet`。

    Raises:
        ValueError: 热启动产物缺失/不匹配 `feat3` ABI，或存在意外键及非辅助头缺失键。
    """
    if weights_path.suffix == ".safetensors":
        state = load_inference_safetensors(
            weights_path,
            expected_metadata=replace(expected_metadata, model_config_json=config.for_inference().to_canonical_json()),
        )
    else:
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        if not isinstance(ckpt, dict) or "policy_net" not in ckpt:
            raise ValueError("Stage 3 热启动 .pt 断点必须包含 abi_metadata 与 policy_net")
        _validate_inference_compatible_abi(ckpt.get("abi_metadata", {}), expected_metadata)
        state = ckpt["policy_net"]

    filtered = {
        name: tensor
        for name, tensor in state.items()
        if not name.lower().startswith(("priv_", "privileged"))
        and (config.use_aux_search_value_head or not name.startswith("aux_search_value_head."))
    }
    net = TcgPolicyValueNet(config, card_table).to(device)
    if config.use_aux_search_value_head and not any(k.startswith("aux_search_value_head.") for k in filtered):
        incompatible = net.load_state_dict(filtered, strict=False)
        if incompatible.unexpected_keys or any(
            not key.startswith("aux_search_value_head.") for key in incompatible.missing_keys
        ):
            raise ValueError(
                f"Stage 3 热启动权重键不匹配：missing={incompatible.missing_keys}, "
                f"unexpected={incompatible.unexpected_keys}"
            )
    else:
        net.load_state_dict(filtered, strict=True)
    return net


def build_batches_from_arrays(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
) -> tuple[PublicObsBatch, PrivilegedObsBatch, torch.Tensor, torch.Tensor]:
    """从分片 NumPy 数组按索引抽取训练微批并搬运到目标设备

    Args:
        arrays: 内存中的分片字典。
        indices: 本微批样本下标数组。
        device: 目标 PyTorch 设备。

    Returns:
        `(pub_batch, priv_batch, teacher_actions, outcomes)` 四元组。
    """
    pub_raw = {k: arrays[k][indices] for k in (*PUB_KEYS, *ALLOC_KEYS) if k in arrays}
    priv_raw = {k: arrays[k][indices] for k in PRIV_KEYS}
    pub = PublicObsBatch.from_bridge_dict(pub_raw, device=device)
    priv = PrivilegedObsBatch.from_bridge_dict(priv_raw, device=device)
    actions = torch.as_tensor(arrays["teacher_action"][indices], dtype=torch.long, device=device)
    outcomes = torch.as_tensor(arrays["outcome"][indices], dtype=torch.float32, device=device)
    return pub, priv, actions, outcomes


def pack_set_traces(
    traces: Sequence[SetActionTrace | None],
    width: int = SET_DEFAULT_WIDTH,
) -> dict[str, np.ndarray]:
    """把原生前缀轨迹压入定宽列，较长请求自动扩展存储宽度

    Args:
        traces: 各行的选中索引、各前缀候选掩码与停止掩码。
        width: 索引列的最小宽度。

    Returns:
        四列数组。未记录 Set 的行没有可停止标记。
    """
    width = max(width, max((len(trace[0]) for trace in traces if trace is not None), default=0))
    n_rows = len(traces)
    selected = np.full((n_rows, width), -1, dtype=np.int16)
    lengths = np.zeros(n_rows, dtype=np.uint8)
    next_mask = np.zeros((n_rows, width + 1, MAX_CANDIDATES), dtype=bool)
    can_stop = np.zeros((n_rows, width + 1), dtype=bool)
    for row, trace in enumerate(traces):
        if trace is not None:
            choices, masks, stops = trace
            length = len(choices)
            selected[row, :length] = choices
            lengths[row] = length
            next_mask[row, : length + 1] = masks
            can_stop[row, : length + 1] = stops
    return dict(zip(SET_KEYS, (selected, lengths, next_mask, can_stop), strict=True))


def pack_pointer_traces(
    traces: Sequence[SetActionTrace | None],
    is_ordered: Sequence[bool] | np.ndarray,
    width: int = SET_DEFAULT_WIDTH,
) -> dict[str, np.ndarray]:
    """打包可在同一批次重放的 Set 与 Ordered 原生前缀

    Args:
        traces: 逐行的候选序列、前缀合法掩码与可停止标记。
        is_ordered: 逐行标记是否需要保留选中顺序。
        width: 序列列的最小预留宽度。

    Returns:
        前缀轨迹列和 `pointer_is_ordered` 列。
    """
    ordered = np.asarray(is_ordered, dtype=bool)
    if ordered.shape != (len(traces),):
        raise ValueError("pointer_is_ordered 必须与前缀轨迹逐行对齐")
    return {**pack_set_traces(traces, width), "pointer_is_ordered": ordered}


def build_pointer_decisions(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
) -> PointerDecisions | None:
    """抽取微批中带完整原生前缀的 Set 和 Ordered 行

    Args:
        arrays: 分片或 rollout 的数组列。
        indices: 按微批位置排列的行号。
        device: PyTorch 设备。

    Returns:
        稀疏的指针序列批次，无标签时返回 None。
    """
    from tcg_ai.training.runner import PointerDecisions

    selected, lengths, next_masks, can_stop = SET_KEYS
    if selected not in arrays:
        return None
    rows = np.flatnonzero(arrays[can_stop][indices, arrays[lengths][indices]])
    if not len(rows):
        return None
    source = indices[rows]
    width = int(arrays[lengths][source].max())
    ordered = arrays.get("pointer_is_ordered")
    return PointerDecisions(
        rows=torch.as_tensor(rows, device=device),
        selected=torch.as_tensor(arrays[selected][source, :width], dtype=torch.long, device=device),
        next_mask=torch.as_tensor(arrays[next_masks][source, : width + 1], device=device),
        can_stop=torch.as_tensor(arrays[can_stop][source, : width + 1], device=device),
        is_ordered=torch.as_tensor(ordered[source], dtype=torch.bool, device=device) if ordered is not None else None,
    )


def build_set_decisions(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
) -> SetDecisions | None:
    """通过旧接口名称抽取带原生前缀的指针决策

    Args:
        arrays: 逐行的分片或 rollout 数据列。
        indices: 微批样本的源行号。
        device: 目标计算设备。

    Returns:
        稀疏指针决策，无标签时返回 None。
    """
    return build_pointer_decisions(arrays, indices, device)


def pack_allocate_actions(actions: Sequence[tuple[str, Any]]) -> np.ndarray:
    """将桥接层稀疏 Allocate 动作展开为可落盘的整数矩阵

    Args:
        actions: 批次动作。Allocate 载荷为候选索引与分配量对。

    Returns:
        逐行对齐的 int16 分配矩阵，其他动作行填零。
    Raises:
        ValueError: 索引重复或分配超出落盘整数表示。
    """
    packed = np.zeros((len(actions), MAX_CANDIDATES), dtype=np.int16)
    max_amount = np.iinfo(np.int16).max
    for row, (kind, payload) in enumerate(actions):
        if kind == "allocate":
            seen: set[int] = set()
            for slot, amount in payload:
                slot, amount = integer_index(slot), integer_index(amount)
                if not 0 <= slot < MAX_CANDIDATES or slot in seen or not 0 <= amount <= max_amount:
                    raise ValueError(f"无效 Allocate 载荷：行 {row}、候选 {slot}、分配量 {amount}")
                packed[row, slot] = amount
                seen.add(slot)
    return packed


def build_allocate_decisions(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
) -> AllocateDecisions | None:
    """抽取有效的 Allocate 决策以及原始整数约束

    Args:
        arrays: 含分配目标、选票类型与原始约束的数据列。
        indices: 微批样本的源行号。
        device: 目标计算设备。

    Returns:
        稀疏分配决策。微批没有分配标注时返回 None。
    """
    from tcg_ai.training.runner import AllocateDecisions

    if "teacher_alloc_target" not in arrays:
        return None
    selected = arrays["choice_schema_kind"][indices] == ChoiceSchemaKind.ALLOCATE
    if "done" in arrays:
        selected &= ~arrays["done"][indices].astype(bool)
    if "search_allocate_valid" in arrays:
        selected &= arrays["search_allocate_valid"][indices].astype(bool)
    rows = np.flatnonzero(selected)
    if not len(rows):
        return None
    source = indices[rows]
    return AllocateDecisions(
        rows=torch.as_tensor(rows, device=device),
        target_allocations=torch.as_tensor(arrays["teacher_alloc_target"][source], dtype=torch.long, device=device),
        budget=torch.as_tensor(arrays["choice_budget"][source], dtype=torch.long, device=device),
        min_each=torch.as_tensor(arrays["choice_alloc_min_each"][source], dtype=torch.long, device=device),
        max_each=torch.as_tensor(arrays["choice_alloc_max_each"][source], dtype=torch.long, device=device),
        allow_unused=torch.as_tensor(arrays["choice_alloc_allow_unused"][source], dtype=torch.bool, device=device),
    )


def compute_binary_roc_auc(probs: np.ndarray, targets: np.ndarray) -> float:
    """基于秩统计计算精确二分类 ROC-AUC（零外部依赖）

    Args:
        probs: 预测正类概率一维数组。
        targets: 真实标签（`0` 或 `1`）一维数组。

    Returns:
        ROC-AUC 标量；若全为单一类别则返回 `0.5`。
    """
    y = (targets > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(probs, kind="mergesort")
    sorted_probs = probs[order]
    sorted_y = y[order]

    # 处理并列概率赋予平均秩（1-based）
    ranks = np.empty(len(probs), dtype=np.float64)
    i = 0
    n = len(sorted_probs)
    while i < n:
        j = i + 1
        while j < n and sorted_probs[j] == sorted_probs[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(ranks[sorted_y == 1].sum())
    auc = (pos_rank_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    """将字典以 UTF-8 JSON 格式落盘"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """向 JSONL 日志文件追加一行记录"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """先在同目录写入完整断点，再原子替换正式文件

    Args:
        path: 目标断点路径。
        state: 可由 torch 序列化的断点状态。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
        tmp_path = Path(temporary.name)
    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
