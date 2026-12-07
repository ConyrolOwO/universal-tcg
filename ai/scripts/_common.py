"""训练与评测 CLI 共享路径解析、张量切片与指标统计辅助模块"""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file

from tcg_ai.contracts import MAX_CANDIDATES, ModelConfig, PrivilegedObsBatch, PublicObsBatch
from tcg_ai.embeddings import CardFeatureTable, load_aligned_card_features
from tcg_ai.model.network import TcgPolicyValueNet

if TYPE_CHECKING:
    from tcg_ai.training.runner import SetDecisions

REPO_ROOT = Path(__file__).resolve().parents[2]
AI_ROOT = Path(__file__).resolve().parents[1]

_DEFAULT_PACK_REL = Path("packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak")
_DEFAULT_EMB_REL = Path(
    "embeddings/"
    "riftbound_95638c1a5025103f7a1cbf5510bcb6b4253d933c0ae87973fc9dc02afb23afba_"
    "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f.safetensors"
)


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
    "entity_card_id",
    "entity_num_feat",
    "entity_mask",
    "rel_edge_type",
    "history_card_id",
    "history_feat",
    "history_mask",
    "deck_tracker_card_id",
    "deck_tracker_feat",
    "deck_tracker_mask",
    "cand_card_id",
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


def load_card_table(card_ids: list[str], emb_path: Path | None) -> CardFeatureTable:
    """加载并与 `.tcgpak` 卡池对齐外部语义向量表

    Args:
        card_ids: 桥接层返回的卡牌 slug 列表。
        emb_path: 可选外部 `.safetensors` 路径。

    Returns:
        对齐后的 `CardFeatureTable`。
    """
    resolved = emb_path if (emb_path is not None and emb_path.exists()) else None
    return load_aligned_card_features(card_ids, safetensors_path=resolved)


def load_public_net_from_weights(
    config: ModelConfig,
    card_table: CardFeatureTable,
    weights_path: Path,
    device: torch.device,
) -> TcgPolicyValueNet:
    """从 `.safetensors` 或训练 `.pt` 断点加载纯公开推理网络

    Args:
        config: 模型架构配置。
        card_table: 对齐后的卡牌特征表。
        weights_path: 权重文件路径（`.safetensors` 或 `.pt`）。
        device: 目标运行设备。

    Returns:
        已加载权重并设为 `eval()` 的公开网络。
    """
    net = TcgPolicyValueNet(config, card_table).to(device)
    if weights_path.suffix == ".safetensors":
        state = load_file(str(weights_path), device=str(device))
        net.load_state_dict(state, strict=True)
    else:
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        state = ckpt["policy_net"] if isinstance(ckpt, dict) and "policy_net" in ckpt else ckpt
        net.load_state_dict(state, strict=True)
    return net.eval()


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
    traces: list[tuple[tuple[int, ...], tuple[tuple[bool, ...], ...], tuple[bool, ...]] | None],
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


def build_set_decisions(
    arrays: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
) -> SetDecisions | None:
    """抽取微批中带完整原生前缀的 Set 行

    Args:
        arrays: 分片或 rollout 的数组列。旧分片可省略 Set 列。
        indices: 按微批位置排列的行号。
        device: PyTorch 设备。

    Returns:
        稀疏的 Set 序列批次，无标签时返回 None。
    """
    from tcg_ai.training.runner import SetDecisions

    selected, lengths, next_masks, can_stop = SET_KEYS
    if selected not in arrays:
        return None
    rows = np.flatnonzero(arrays[can_stop][indices, arrays[lengths][indices]])
    if not len(rows):
        return None
    source = indices[rows]
    width = int(arrays[lengths][source].max())
    return SetDecisions(
        rows=torch.as_tensor(rows, device=device),
        selected=torch.as_tensor(arrays[selected][source, :width], dtype=torch.long, device=device),
        next_mask=torch.as_tensor(arrays[next_masks][source, : width + 1], device=device),
        can_stop=torch.as_tensor(arrays[can_stop][source, : width + 1], device=device),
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
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as temporary:
        tmp_path = Path(temporary.name)
    try:
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
