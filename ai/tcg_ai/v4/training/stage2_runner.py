"""V4 Stage 2 并发向量化双人零和 V-trace、分块反传更新器与编译态热切快照缓存。"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor
from torch.nn import functional as F

from tcg_ai.contracts import CARD_ID_OFFSET
from tcg_ai.embeddings import CardFeatureTable
from tcg_ai.v4 import FEAT4_ABI_VERSION, FEAT4_COLUMNS, PrivilegedCritic, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.v4.actions import ActionBatch
from tcg_ai.v4.batch import WorldBatch, _prepare_batch
from tcg_ai.v4.checkpoint import _config_json
from tcg_ai.v4.decoder import vtrace_ratio
from tcg_ai.v4.training.aux_heads import AllPassAuxHead
from tcg_ai.v4.training.chain_supervision import (
    AllPassSample,
    ForkRankingSample,
    compute_all_pass_aux_loss,
    compute_fork_ranking_loss,
)
from tcg_ai.v4.training.distributed import sync_distributed_grads
from tcg_ai.v4.training.losses import _private_tokens, _public_loss
from tcg_ai.v4.training.online_consequence import ConsequenceSample, consequence_loss
from tcg_ai.v4.training.reservoir import ValueSample
from tcg_ai.v4.training.shards import TOKEN_TABLES, FrameRecord, frame_tables, shared_frame_tables

if TYPE_CHECKING:
    from tcg_ai.v4.training.g1 import ConsequenceHead
    from tcg_ai.v4.training.stage2_compile import Stage2Compiler
    from tcg_ai.v4.training.stage2_timing import Stage2Timing


@dataclass(frozen=True)
class RolloutBatch:
    """单个 `[T, B]` 并发自博弈片段的全部公开/特权观测与行为轨迹

    Attributes:
        steps: 长度为 `T` 的列表，每步含 `B` 个 `FrameRecord`（与时间/槽位严格对齐）。
        privileged: 长度为 `T` 的列表，每步含 `B` 个原始 `[K, 4]` 特权卡表。
        behavior_logp: `[T, B]` 采集时的完整联合动作对数概率。
        rewards: `[T, B]` 行动席视角的即时终局奖励（`+1 / -1 / 0`）。
        done: `[T, B]` 本步之后该对局是否结束（或异常中止）。
        actors: `[T, B]` 每帧行动席（0 或 1）。
        policy_mask: `[T, B]` 是否由当前学习者控制（对手步为 False，保留零和状态转移）。
        valid_mask: `[T, B]` 有效转移掩码（若某槽异常中止则置 False，不进入任何损失）。
        next_records: 长度为 `B` 的后继引导状态 `FrameRecord`（供 `done[-1, b] == False` 的槽引导）。
        next_privileged: 长度为 `B` 的后继状态特权卡表。
        next_actors: `[B]` 后继状态行动席。
        next_valid: `[B]` 后继状态是否存活可引导（等价于 `~done[-1] & valid_mask[-1]`）。
    """

    steps: list[list[FrameRecord]]
    privileged: list[list[np.ndarray]]
    behavior_logp: np.ndarray
    rewards: np.ndarray
    done: np.ndarray
    actors: np.ndarray
    policy_mask: np.ndarray
    valid_mask: np.ndarray
    next_records: list[FrameRecord | None]
    next_privileged: list[np.ndarray | None]
    next_actors: np.ndarray
    next_valid: np.ndarray


def split_obs_to_frame_records(
    obs: dict[str, Any],
    paths: Sequence[np.ndarray],
    masks: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    is_forced: Sequence[bool] | None = None,
    persona_ids: Sequence[int] | None = None,
) -> list[FrameRecord]:
    """将多帧 `feat4` 观察及逐帧已选路径/掩码拆为独立的 `FrameRecord` 列表

    Args:
        obs: 包含 `N` 帧的 Rust `feat4` 打包观察字典。
        paths: 长度为 `N` 的路径符号数组列表，每项形状 `[S_i, 4]`。
        masks: 长度为 `N` 的 `(mask_symbols, mask_lengths)` 元组列表。
        is_forced: 可选的强制步标记列表。
        persona_ids: 可选的人格编号列表。

    Returns:
        长度为 `N` 的 `FrameRecord` 列表，各表内部偏移均已归一至帧内局部坐标。
    """
    frames = np.asarray(obs["frames"], dtype=np.uint64)
    n_frames = len(frames)
    if n_frames == 0:
        return []

    glob = np.asarray(obs["global"], dtype=np.int64)
    players = np.asarray(obs["global_player"], dtype=np.int64).reshape(n_frames, 2, -1)
    token_header = np.asarray(obs["token_header"], dtype=np.int64)
    entity_dyn = np.asarray(obs["entity_dyn"], dtype=np.int64)
    rel = np.asarray(obs["rel_bitmask_u16"], dtype=np.uint16)
    pages = np.asarray(obs["pages"], dtype=np.uint64)
    page_keys = np.asarray(obs["page_keys"], dtype=np.uint64)

    token_ends = (frames[:, 3] + frames[:, 4]).astype(np.int64)
    side_bounds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    frame_edges = np.arange(n_frames + 1, dtype=np.int64)
    token_starts = frames[:, 3].astype(np.int64)
    for name in frame_tables(obs):
        arr = np.asarray(obs[name], dtype=np.int64)
        edges = np.searchsorted(arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64), frame_edges)
        side_bounds[name] = (arr, edges[:-1], edges[1:])
    for name in TOKEN_TABLES:
        arr = np.asarray(obs[name], dtype=np.int64)
        col = arr[:, 0] if len(arr) else np.empty(0, dtype=np.int64)
        starts = np.searchsorted(col, token_starts)
        ends = np.searchsorted(col, token_ends)
        side_bounds[name] = (arr, starts, ends)

    records: list[FrameRecord] = []
    for i in range(n_frames):
        f_row = frames[i].copy()
        t_start = int(f_row[3])
        t_len = int(f_row[4])
        r_start = int(f_row[7])
        p_start = int(f_row[8])
        p_count = int(f_row[9])

        p_slice = pages[p_start : p_start + p_count].copy()
        if len(p_slice):
            k_start = int(p_slice[0, 1])
            k_end = int(p_slice[-1, 1] + p_slice[-1, 2])
            p_slice[:, 0] = 0
            p_slice[:, 1] -= k_start
            pk_slice = page_keys[k_start:k_end].copy()
        else:
            pk_slice = np.empty((0, 4), dtype=np.uint64)

        f_row[3] = 0
        f_row[7] = 0
        f_row[8] = 0

        side: dict[str, np.ndarray] = {}
        for name in frame_tables(obs):
            arr, a, b = side_bounds[name]
            sub = arr[a[i] : b[i]].copy()
            if len(sub):
                sub[:, 0] = 0
            side[name] = sub
        for name in TOKEN_TABLES:
            arr, a, b = side_bounds[name]
            sub = arr[a[i] : b[i]].copy()
            if len(sub):
                sub[:, 0] -= t_start
            side[name] = sub

        m_syms, m_lens = masks[i]
        records.append(
            FrameRecord(
                frame=f_row,
                global_row=glob[i].copy(),
                global_player=players[i].copy(),
                token_header=token_header[t_start : t_start + t_len].copy(),
                entity_dyn=entity_dyn[t_start : t_start + t_len].copy(),
                rel_bitmask_u16=rel[r_start : r_start + t_len * t_len].copy(),
                pages=p_slice,
                page_keys=pk_slice,
                side_tables=side,
                path_symbols=np.asarray(paths[i], dtype=np.uint64).reshape(-1, 4).copy(),
                mask_symbols=np.asarray(m_syms, dtype=np.uint64).reshape(-1, 4).copy(),
                mask_lengths=np.asarray(m_lens, dtype=np.uint64).copy(),
                actor=int(f_row[0]),
                is_forced=bool(is_forced[i]) if is_forced is not None else False,
                persona_id=int(persona_ids[i]) if persona_ids is not None else 0,
            )
        )
    return records


def _concat_rows(arrays: list[np.ndarray], cols: int, dtype: np.dtype) -> np.ndarray:
    non_empty = [arr for arr in arrays if len(arr)]
    if not non_empty:
        return np.empty((0, cols), dtype=dtype)
    return np.concatenate(non_empty, axis=0)


def merge_frame_records_to_obs(records: Sequence[FrameRecord]) -> dict[str, Any]:
    """将若干 `FrameRecord` 直接拼接为标准 `feat4` 观察字典（零磁盘开销）"""
    n_frames = len(records)
    if n_frames == 0:
        raise ValueError("expected at least one FrameRecord")

    frames = np.stack([r.frame for r in records], axis=0).astype(np.uint64, copy=True)
    tok_lens = frames[:, 4].astype(np.uint64)
    rel_lens = tok_lens * tok_lens
    page_counts = frames[:, 9].astype(np.int64)

    tok_starts = np.cumsum(tok_lens, dtype=np.uint64) - tok_lens
    rel_starts = np.cumsum(rel_lens, dtype=np.uint64) - rel_lens
    page_starts = np.cumsum(page_counts.astype(np.uint64), dtype=np.uint64) - page_counts.astype(np.uint64)

    frames[:, 3] = tok_starts
    frames[:, 7] = rel_starts
    frames[:, 8] = page_starts

    pages = _concat_rows([r.pages for r in records], 4, np.dtype(np.uint64))
    if len(pages):
        pages[:, 0] = np.repeat(np.arange(n_frames, dtype=np.uint64), page_counts)
        p_key_lens = pages[:, 2].astype(np.uint64)
        pages[:, 1] = np.cumsum(p_key_lens) - p_key_lens
    page_keys = _concat_rows([r.page_keys for r in records], 4, np.dtype(np.uint64))
    buckets, counts = np.unique(frames[:, 6], return_counts=True)

    obs: dict[str, Any] = {
        "abi": FEAT4_ABI_VERSION,
        "frames": frames,
        "bucket_counts": np.column_stack((buckets, counts)).astype(np.uint64),
        "global": np.stack([r.global_row for r in records], axis=0).astype(np.int64, copy=False),
        "global_player": np.concatenate([r.global_player for r in records], axis=0).astype(np.int64, copy=False),
        "token_header": _concat_rows([r.token_header for r in records], 5, np.dtype(np.int64)),
        "entity_dyn": _concat_rows([r.entity_dyn for r in records], 40, np.dtype(np.int64)),
        "rel_bitmask_u16": np.concatenate([r.rel_bitmask_u16 for r in records], axis=0).astype(np.uint16, copy=False),
        "pages": pages,
        "page_keys": page_keys,
    }
    for name in shared_frame_tables(r.side_tables for r in records):
        cols = 3 if name == "own_pool" else len(FEAT4_COLUMNS[name])
        lens = np.asarray([len(r.side_tables[name]) for r in records], dtype=np.int64)
        arr = _concat_rows([r.side_tables[name] for r in records], cols, np.dtype(np.int64))
        if len(arr):
            arr[:, 0] = np.repeat(np.arange(n_frames, dtype=np.int64), lens)
        obs[name] = arr
    tok_starts_i64 = tok_starts.astype(np.int64)
    for name in TOKEN_TABLES:
        cols = len(FEAT4_COLUMNS[name])
        lens = np.asarray([len(r.side_tables[name]) for r in records], dtype=np.int64)
        arr = _concat_rows([r.side_tables[name] for r in records], cols, np.dtype(np.int64))
        if len(arr):
            arr[:, 0] += np.repeat(tok_starts_i64, lens)
        obs[name] = arr
    return obs


def pack_records_world_and_actions(
    records: Sequence[FrameRecord],
    *,
    device: torch.device | str,
    config: V4ModelConfig,
) -> tuple[WorldBatch, ActionBatch]:
    """将 `FrameRecord` 列表打包为可直接送入 V4 Encoder/Decoder 的 `(WorldBatch, ActionBatch)`"""
    obs = merge_frame_records_to_obs(records)
    world = adapt_batch(obs, device=device, config=config)
    return world, _pack_record_actions(records, world)


def _pack_record_actions(records: Sequence[FrameRecord], world: WorldBatch) -> ActionBatch:
    n_frames = len(records)
    path_lens = np.asarray([len(r.path_symbols) for r in records], dtype=np.uint64)
    path_offs = np.zeros(n_frames + 1, dtype=np.uint64)
    np.cumsum(path_lens, out=path_offs[1:])
    sequences = {
        "symbols": _concat_rows([r.path_symbols for r in records], 4, np.dtype(np.uint64)),
        "offsets": path_offs,
    }
    mask_lens = np.concatenate([r.mask_lengths for r in records], axis=0).astype(np.uint64, copy=False)
    mask_offs = np.zeros(len(mask_lens) + 1, dtype=np.uint64)
    np.cumsum(mask_lens, out=mask_offs[1:])
    masks = {
        "symbols": _concat_rows([r.mask_symbols for r in records], 4, np.dtype(np.uint64)),
        "offsets": mask_offs,
    }
    return ActionBatch.pack(world, sequences, np.arange(n_frames + 1, dtype=np.uint64), masks)


def pack_privileged_batch(
    priv_list: Sequence[np.ndarray],
    device: torch.device | str,
) -> tuple[Tensor, Tensor, Tensor]:
    """将 `N` 帧特权原始 `[K_i, 4]` 数组对齐为 `(private_ids, private_valid, private_roles)`"""
    n = len(priv_list)
    max_len = max((len(arr) for arr in priv_list), default=0)
    data = np.zeros((n, max_len, 4), dtype=np.int64)
    for i, arr in enumerate(priv_list):
        if len(arr):
            data[i, : len(arr)] = arr
            data[i, : len(arr), 0] += CARD_ID_OFFSET
    cards = torch.as_tensor(data, device=device)
    return cards[..., 0], cards[..., 0] >= CARD_ID_OFFSET, cards[..., 1:]


@torch.no_grad()
def decision_vtrace_batch(
    log_pi: Tensor,
    behavior_logp: Tensor,
    rewards: Tensor,
    values: Tensor,
    done: Tensor,
    actors: Tensor,
    *,
    bootstrap: Tensor,
    bootstrap_actors: Tensor,
    gamma: float = 1.0,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    value_clip: float | None = None,
) -> tuple[Tensor, Tensor]:
    """沿 `[T, B]` 并发决策时间轴回算双人零和 V-trace 目标价值与优势

    Args:
        log_pi: `[T, B]` 完整动作的目标联合对数概率（对手步已设为与 `behavior_logp` 相等）。
        behavior_logp: `[T, B]` 采集时的完整动作联合对数概率。
        rewards: `[T, B]` 每帧行动席视角的即时奖励。
        values: `[T, B]` 当前特权 Critic 基线估计。
        done: `[T, B]` 本步后对局是否终局或中止。
        actors: `[T, B]` 每帧行动席（0 或 1），换席时翻转后续价值符号。
        bootstrap: `[B]` 截断边界后继状态的价值（`next_actors` 视角）。
        bootstrap_actors: `[B]` 后继状态的行动席。
        gamma: 折扣系数。
        rho_bar: 价值误差与策略优势的重要度截断上界。
        c_bar: 递推跟踪的重要度截断上界。
        value_clip: 可选目标价值对称截断上限，用于隔离 R-NaD 正则奖励极端尖峰。

    Returns:
        `(vs, advantages)`，形状均为 `[T, B]`，与梯度图分离。
    """
    if log_pi.ndim != 2 or not 0.0 <= gamma <= 1.0:
        raise ValueError("expected [T, B] tensors and gamma in [0, 1]")
    if value_clip is not None and (not math.isfinite(value_clip) or value_clip <= 0.0):
        raise ValueError("value_clip must be positive and finite")
    t_len, batch = log_pi.shape
    flat_lp = log_pi.float().reshape(-1)
    flat_beh = behavior_logp.float().reshape(-1)
    rho = vtrace_ratio(flat_lp, flat_beh, rho_bar).view(t_len, batch)
    c = rho if rho_bar == c_bar else vtrace_ratio(flat_lp, flat_beh, c_bar).view(t_len, batch)

    values_f = values.float()
    rewards_f = rewards.float()
    boot_f = bootstrap.float()
    done_b = done.bool()

    discount = (~done_b).float() * gamma
    if t_len > 1:
        discount[:-1] *= torch.where(actors[1:] == actors[:-1], 1.0, -1.0)
    discount[-1] *= torch.where(bootstrap_actors == actors[-1], 1.0, -1.0)

    v_next = torch.cat((values_f[1:], boot_f.unsqueeze(0)), dim=0)
    delta = rho * (rewards_f + discount * v_next - values_f)

    correction = torch.zeros_like(values_f)
    acc = torch.zeros(batch, dtype=torch.float32, device=values_f.device)
    for t in reversed(range(t_len)):
        acc = delta[t] + discount[t] * c[t] * acc
        correction[t] = acc

    vs = values_f + correction
    if value_clip is not None:
        vs = vs.clamp(-value_clip, value_clip)
    next_vs = torch.cat((vs[1:], boot_f.unsqueeze(0)), dim=0)
    advantages = rho * (rewards_f + discount * next_vs - values_f)
    return vs, advantages


class CompiledSnapshotCache:
    """按快照 ID 缓存只读推理执行器，分别限制设备和主机驻留数量

    执行器被设备 LRU 淘汰时原位复用。CUDA 调用方须在同一流取用执行器和前向，
    并在下一次可能淘汰执行器的调用前提交前向。

    Args:
        config: 公开网络配置。
        card_table: 与快照训练时对齐的卡表。
        device: 执行器所在设备。
        compile_net: 是否单独编译各执行器，碎批 Rollout 默认使用 eager。
        cpu_cache_size: 主机上保留的快照数。
        gpu_cache_size: 设备上保留的执行器数，按需分配。
        dtype: 推理执行器精度，缺省保留模型的默认精度。
        pin_memory: CUDA 未命中时是否使用页锁定暂存和流内异步传输。
        metadata: 使用构筑摘要时需要与主训一致的卡表和嵌入摘要。

    Raises:
        ValueError: 设备缓存容量非正或精度不受支持。
    """

    def __init__(
        self,
        config: V4ModelConfig,
        card_table: CardFeatureTable,
        device: torch.device,
        *,
        compile_net: bool = False,
        cpu_cache_size: int = 64,
        gpu_cache_size: int = 4,
        dtype: torch.dtype | None = None,
        pin_memory: bool = True,
        metadata: dict[str, str] | None = None,
    ) -> None:
        if gpu_cache_size < 1:
            raise ValueError("gpu_cache_size must be positive")
        if dtype not in (None, torch.float32, torch.bfloat16):
            raise ValueError("snapshot runner dtype must be float32 or bfloat16")
        self.device = device
        self.cpu_cache_size = max(1, cpu_cache_size)
        self.gpu_cache_size = gpu_cache_size
        self._config = config
        self._card_table = card_table
        self._compile_net = compile_net
        self._dtype = dtype
        self._pin_memory = pin_memory and device.type == "cuda"
        self._cpu_states: OrderedDict[str, dict[str, Tensor]] = OrderedDict()
        self._gpu_runners: OrderedDict[str, V4Model] = OrderedDict()
        self._initial_runner: V4Model | None = self._new_runner()
        self._param_shapes = {key: param.shape for key, param in self._initial_runner.named_parameters()}
        if config.use_deck_summary:
            self._deck_config = _config_json(self._initial_runner)
            self._legacy_config = _config_json(self._initial_runner, legacy=True)
            self._metadata = {"feat_abi_version": FEAT4_ABI_VERSION, **(metadata or {})}

    def _read_snapshot(self, path: str | Path) -> dict[str, Tensor]:
        if not self._config.use_deck_summary:
            return load_file(str(path), device="cpu")
        with safe_open(str(path), framework="pt", device="cpu") as src:
            meta = src.metadata() or {}
            if any(meta.get(k) != v for k, v in self._metadata.items()):
                raise ValueError("snapshot ABI or assets mismatch")
            config = meta.get("model_config_json")
            if config not in (self._legacy_config, self._deck_config):
                raise ValueError("snapshot model config mismatch")
            state = {key: src.get_tensor(key) for key in src.keys()}
        if config == self._legacy_config:
            if "encoder.deck_gate" in state:
                raise ValueError("legacy snapshot contains unexpected deck gate")
            # 旧快照在复用已有的热槽时也必须把上一位对手的非零门值清掉。
            state["encoder.deck_gate"] = torch.zeros(())
        return state

    def _new_runner(self) -> V4Model:
        # 缓存何时扩容不应改变训练后续抽样或 dropout 的 CPU 随机数序列。
        with torch.random.fork_rng(devices=[]):
            runner = V4Model(self._config, self._card_table)
        runner.to(device=self.device, dtype=self._dtype).requires_grad_(False).eval()
        if self._compile_net:
            runner.enable_compile()
        return runner

    @torch.no_grad()
    def get_runner(self, snapshot_id: str, checkpoint_path: str | Path) -> V4Model:
        """获取指定快照的驻留推理模型，设备未命中时补载

        Args:
            snapshot_id: 不可变公开快照的唯一标识。
            checkpoint_path: 快照首次进入主机缓存时读取的文件。

        Returns:
            当前快照对应的推理模型，可借用至该设备槽被淘汰。

        Raises:
            ValueError: 快照参数键或形状与模型不匹配。
        """
        runner = self._gpu_runners.get(snapshot_id)
        if runner is not None:
            self._gpu_runners.move_to_end(snapshot_id)
            return runner

        state = self._cpu_states.get(snapshot_id)
        if state is None:
            state = self._read_snapshot(checkpoint_path)
            # named_parameters 与推理快照一样去重了共享动词权重。
            if state.keys() != self._param_shapes.keys():
                raise ValueError(f"snapshot {snapshot_id!r} parameter keys mismatch")
            for key, shape in self._param_shapes.items():
                if state[key].shape != shape:
                    raise ValueError(f"snapshot {snapshot_id!r} parameter {key!r} shape mismatch")
            self._cpu_states[snapshot_id] = state
            while len(self._cpu_states) > self.cpu_cache_size:
                self._cpu_states.popitem(last=False)
        else:
            self._cpu_states.move_to_end(snapshot_id)

        if len(self._gpu_runners) == self.gpu_cache_size:
            _, runner = self._gpu_runners.popitem(last=False)
        elif self._initial_runner is not None:
            runner, self._initial_runner = self._initial_runner, None
        else:
            runner = self._new_runner()

        for key, param in runner.named_parameters():
            source = state[key]
            if self._pin_memory:
                # 主机 LRU 常驻普通内存。PyTorch 的页锁定分配器在本次流拷贝完成前保留暂存。
                source = source.to(dtype=param.dtype).pin_memory()
            param.copy_(source, non_blocking=self._pin_memory)
        self._gpu_runners[snapshot_id] = runner
        return runner


def run_chunked_rnad_update(
    model: V4Model,
    reg_net: V4Model,
    critic: PrivilegedCritic,
    optimizer: torch.optim.Optimizer,
    rollout: RolloutBatch,
    *,
    device: torch.device,
    chunk_steps: int = 4,
    use_bf16: bool = False,
    policy_mode: str = "vtrace_pg",
    eta: float = 0.2,
    rho_bar: float = 1.0,
    c_bar: float = 1.0,
    gamma: float = 1.0,
    neurd_clip: float = 2.0,
    neurd_p_min: float = 0.05,
    log_ratio_clip: float = 5.0,
    vtrace_value_clip: float = 1.5,
    adv_clip: float = 2.0,
    neg_prob_floor: float = 0.01,
    policy_card_id_dropout: bool = False,
    entropy_coef: float = 0.0,
    z_weight: float = 1e-4,
    logit_l2_weight: float = 1e-4,
    bc_ref_net: V4Model | None = None,
    bc_kl_weight: float = 0.0,
    value_sample: ValueSample | None = None,
    pub_value_mode: str = "reservoir",
    pub_vtrace_weight: float = 0.5,
    pub_value_weight: float = 1.0,
    pub_value_smoothing: float = 0.0,
    pub_value_interval: int = 1,
    update: int = 1,
    critic_warmup: bool = False,
    grad_clip: float = 1.0,
    stage2_compiler: Stage2Compiler | None = None,
    timing: Stage2Timing | None = None,
    all_pass_head: AllPassAuxHead | None = None,
    all_pass_optimizer: torch.optim.Optimizer | None = None,
    all_pass_samples: list[AllPassSample] | None = None,
    all_pass_weight: float = 0.0,
    consequence_head: ConsequenceHead | None = None,
    consequence_optimizer: torch.optim.Optimizer | None = None,
    consequence_samples: list[ConsequenceSample] | None = None,
    consequence_weight: float = 0.0,
    consequence_shared_scale: float = 1.0,
    provably_lost_pub_weight: float = 0.5,
    fork_samples: list[ForkRankingSample] | None = None,
    fork_rank_weight: float = 0.0,
) -> dict[str, float]:
    """执行完整 `[T, B]` 目标回算 + 按时间分块反传的分布式 V4 R-NaD 更新

    全轨迹共享 V-trace 目标、优势与归一化分母，分块反传后做一次跨卡扁平梯度 `all_reduce`
    与优化器更新，数学等价于整批反传而峰值激活显存降低为 `chunk_steps / T`。

    Args:
        log_ratio_clip: R-NaD 对数概率比对称截断上限，为零时关闭截断。
        vtrace_value_clip: 特权 V-trace 目标价值对称截断上限，为零时关闭截断。
        adv_clip: `vtrace_pg` 策略优势对称截断上限，为零时关闭截断。
        neg_prob_floor: `vtrace_pg` 负优势逐步平滑概率下界，防止极低概率动作无限压低 logit 饱和；为零时关闭。
        policy_card_id_dropout: Phase 2 是否保留 `TokenEmbedder` 的 `card_id_dropout`（默认关闭）。
        entropy_coef: 逐步策略熵奖励系数，防止低熵塌缩与 Logit 膨胀。
        pub_value_weight: 公开价值损失系数，为零时跳过此项。
        pub_value_smoothing: 将公开胜率标签向 0.5 平滑的比例。
        pub_value_interval: 仅在全局更新步为该间隔整数倍时执行公开监督。
        update: 从 1 起计的更新步号，续训时延续旧步号。
        stage2_compiler: 主策略 Phase 2 的可选编译器。
        timing: 可选的本步分段墙钟记录器。
        consequence_head: 只在训练期间挂载的确定性后果预测头。
        consequence_optimizer: 仅更新后果预测头的独立优化器。
        consequence_samples: 所有进程确认就绪后抽取的公开动作与掩码标签。
        consequence_weight: 四项后果损失均值的权重，零时保持关闭。
        consequence_shared_scale: 后果损失回传到公开主干的梯度比例。

    Returns:
        已脱离计算图与 GPU 的标量训练指标字典。

    Raises:
        ValueError: 分块、公开监督参数或策略模式无效。
    """
    t_len, batch = rollout.behavior_logp.shape
    if not t_len or not batch:
        raise ValueError("expected a nonempty rollout")
    if chunk_steps < 1:
        raise ValueError("chunk_steps must be positive")
    if policy_mode not in {"vtrace_pg", "neurd"}:
        raise ValueError(f"unsupported policy_mode {policy_mode!r}")
    if pub_value_mode not in {"reservoir", "onpolicy_vtrace", "hybrid"}:
        raise ValueError(f"unsupported pub_value_mode {pub_value_mode!r}")
    if not math.isfinite(pub_vtrace_weight) or pub_vtrace_weight < 0:
        raise ValueError("invalid pub_vtrace_weight")
    if not math.isfinite(pub_value_weight) or pub_value_weight < 0 or not 0 <= pub_value_smoothing <= 1:
        raise ValueError("invalid public value weight or smoothing")
    if pub_value_interval < 1 or update < 1:
        raise ValueError("public value interval and update must be positive")
    if not math.isfinite(consequence_weight) or consequence_weight < 0:
        raise ValueError("consequence_weight must be finite and nonnegative")
    if consequence_samples and consequence_weight and (consequence_head is None or consequence_optimizer is None):
        raise ValueError("consequence supervision requires a head and its optimizer")
    if (
        not math.isfinite(log_ratio_clip)
        or log_ratio_clip < 0.0
        or not math.isfinite(vtrace_value_clip)
        or vtrace_value_clip < 0.0
        or not math.isfinite(adv_clip)
        or adv_clip < 0.0
        or not math.isfinite(neg_prob_floor)
        or not 0.0 <= neg_prob_floor < 1.0
        or not math.isfinite(entropy_coef)
        or entropy_coef < 0.0
    ):
        raise ValueError("invalid R-NaD numerical guardrail or entropy parameters")
    if pub_value_mode == "onpolicy_vtrace" or not pub_value_weight or update % pub_value_interval or critic_warmup:
        value_sample = None
    use_onpolicy_pub = pub_value_mode in {"onpolicy_vtrace", "hybrid"} and pub_vtrace_weight > 0.0 and not critic_warmup

    if timing is not None:
        timing.start()
    behavior_t = torch.as_tensor(rollout.behavior_logp, dtype=torch.float32, device=device)
    rewards_t = torch.as_tensor(rollout.rewards, dtype=torch.float32, device=device)
    done_t = torch.as_tensor(rollout.done, dtype=torch.bool, device=device)
    actors_t = torch.as_tensor(rollout.actors, dtype=torch.long, device=device)
    active_mask = rollout.policy_mask & rollout.valid_mask
    valid_mask_t = torch.as_tensor(rollout.valid_mask, dtype=torch.bool, device=device)
    active_mask_t = torch.as_tensor(active_mask, dtype=torch.bool, device=device)

    # 预先按分块打包一次，Phase 1 无梯度回算与 Phase 2 反传直接复用同一份张量。
    chunks: list[tuple[int, int, WorldBatch, ActionBatch, tuple[Tensor, Tensor, Tensor]]] = []
    reference_inputs = []
    for t0 in range(0, t_len, chunk_steps):
        t1 = min(t_len, t0 + chunk_steps)
        flat_recs = [rec for t in range(t0, t1) for rec in rollout.steps[t]]
        flat_priv = [p for t in range(t0, t1) for p in rollout.privileged[t]]
        prepared = _prepare_batch(merge_frame_records_to_obs(flat_recs), None, model.config, True)
        w_batch = prepared.world(device)
        a_batch = _pack_record_actions(flat_recs, w_batch)
        priv_pack = pack_privileged_batch(flat_priv, device=device)
        chunks.append((t0, t1, w_batch, a_batch, priv_pack))
        indices = np.flatnonzero(active_mask[t0:t1].reshape(-1))
        reference_inputs.append((indices, prepared if 0 < len(indices) < len(flat_recs) else None))
    del prepared
    if timing is not None:
        timing.stop("learner_merge_pack")

    # Phase 1：全轨迹无梯度前向，构建精确 V-trace 目标与 R-NaD 正则化奖励。
    model.eval()
    critic.eval()
    reg_net.eval()
    curr_logp = torch.zeros((t_len, batch), dtype=torch.float32, device=device)
    curr_v_priv = torch.zeros((t_len, batch), dtype=torch.float32, device=device)
    curr_v_pub = torch.zeros((t_len, batch), dtype=torch.float32, device=device) if use_onpolicy_pub else None
    reg_logp = torch.zeros((t_len, batch), dtype=torch.float32, device=device)
    bc_logp = (
        torch.zeros((t_len, batch), dtype=torch.float32, device=device)
        if (bc_ref_net is not None and bc_kl_weight > 0.0)
        else None
    )

    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        if timing is not None:
            timing.start()
        for t0, t1, w_batch, a_batch, (p_ids, p_valid, p_roles) in chunks:
            span = t1 - t0
            world = model.encode(w_batch)
            logits = model.decoder(world.h, world.valid, None, a_batch.targets)
            scores = model.decoder._scores(logits, a_batch, len(world.h))
            curr_logp[t0:t1] = scores.log_pi.float().view(span, batch)
            if curr_v_pub is not None:
                curr_v_pub[t0:t1] = (2.0 * world.v_pub_logit.float().sigmoid() - 1.0).view(span, batch)

            p_tok, p_mask = _private_tokens(model, p_ids, p_valid, p_roles, world)
            curr_v_priv[t0:t1] = critic(world, p_tok, p_mask).float().view(span, batch)

        bootstrap = torch.zeros(batch, dtype=torch.float32, device=device)
        boot_v_pub = torch.zeros(batch, dtype=torch.float32, device=device) if use_onpolicy_pub else None
        boot_indices = [b for b in range(batch) if rollout.next_valid[b] and rollout.next_records[b] is not None]
        if boot_indices:
            boot_recs = [rollout.next_records[b] for b in boot_indices]
            boot_privs = [rollout.next_privileged[b] for b in boot_indices]
            assert all(r is not None for r in boot_recs) and all(p is not None for p in boot_privs)
            boot_world = adapt_batch(merge_frame_records_to_obs(boot_recs), device=device, config=model.config)  # type: ignore[arg-type]
            b_enc = model.encode(boot_world)
            bp_ids, bp_valid, bp_roles = pack_privileged_batch(boot_privs, device=device)  # type: ignore[arg-type]
            bp_tok, bp_mask = _private_tokens(model, bp_ids, bp_valid, bp_roles, b_enc)
            b_vals = critic(b_enc, bp_tok, bp_mask).float()
            boot_idx_t = torch.as_tensor(boot_indices, dtype=torch.long, device=device)
            bootstrap[boot_idx_t] = b_vals
            if boot_v_pub is not None:
                boot_v_pub[boot_idx_t] = 2.0 * b_enc.v_pub_logit.float().sigmoid() - 1.0
        if timing is not None:
            timing.stop("learner_phase1_model")

        for (t0, t1, w_batch, a_batch, _), (indices, prepared) in zip(chunks, reference_inputs, strict=True):
            if not len(indices):
                continue
            if prepared is not None:
                if timing is not None:
                    timing.start()
                active_rows = torch.as_tensor(indices, device=device)
                w_batch = prepared.world(device, rows=indices)
                a_batch = ActionBatch(
                    torch.arange(len(indices), device=device),
                    *(
                        tensor.index_select(0, active_rows)
                        for tensor in (a_batch.targets, a_batch.valid, a_batch.legal)
                    ),
                    aligned=True,
                )
                if timing is not None:
                    timing.stop("learner_merge_pack")
            else:
                active_rows = slice(None)

            if timing is not None:
                timing.start()
            reg_w = reg_net.encode(w_batch)
            reg_logits = reg_net.decoder(reg_w.h, reg_w.valid, None, a_batch.targets)
            reg_scores = reg_net.decoder._scores(reg_logits, a_batch, len(reg_w.h))
            reg_logp[t0:t1].view(-1)[active_rows] = reg_scores.log_pi.float()

            if bc_logp is not None and bc_ref_net is not None:
                bc_w = bc_ref_net.encode(w_batch)
                bc_logits = bc_ref_net.decoder(bc_w.h, bc_w.valid, None, a_batch.targets)
                bc_scores = bc_ref_net.decoder._scores(bc_logits, a_batch, len(bc_w.h))
                bc_logp[t0:t1].view(-1)[active_rows] = bc_scores.log_pi.float()
            if timing is not None:
                timing.stop("learner_phase1_reg")
        reference_inputs.clear()
        del prepared

        if timing is not None:
            timing.start()
        raw_log_ratio = torch.where(active_mask_t, curr_logp - reg_logp, 0.0)
        log_ratio = raw_log_ratio.clamp(-log_ratio_clip, log_ratio_clip) if log_ratio_clip > 0.0 else raw_log_ratio
        target_logp = torch.where(active_mask_t, curr_logp, behavior_t)
        shaped = rewards_t - eta * log_ratio
        boot_actors_t = torch.as_tensor(rollout.next_actors, dtype=torch.long, device=device)
        vs, advantages = decision_vtrace_batch(
            target_logp,
            behavior_t,
            shaped,
            curr_v_priv,
            done_t | ~valid_mask_t,
            actors_t,
            bootstrap=bootstrap,
            bootstrap_actors=boot_actors_t,
            gamma=gamma,
            rho_bar=rho_bar,
            c_bar=c_bar,
            value_clip=vtrace_value_clip if vtrace_value_clip > 0.0 else None,
        )
        pub_vtrace_targets: Tensor | None = None
        if use_onpolicy_pub:
            assert curr_v_pub is not None and boot_v_pub is not None
            # 同流公开 V-trace 使用未施加 R-NaD 策略惩罚的纯胜负终局奖励，直接监督真实胜率。
            pub_vs, _ = decision_vtrace_batch(
                target_logp,
                behavior_t,
                rewards_t,
                curr_v_pub,
                done_t | ~valid_mask_t,
                actors_t,
                bootstrap=boot_v_pub,
                bootstrap_actors=boot_actors_t,
                gamma=gamma,
                rho_bar=rho_bar,
                c_bar=c_bar,
            )
            pub_vtrace_targets = (pub_vs.clamp(-1.0, 1.0) + 1.0) * 0.5
            if pub_value_smoothing:
                pub_vtrace_targets = pub_vtrace_targets * (1.0 - pub_value_smoothing) + 0.5 * pub_value_smoothing

        # 诊断统计：KL(pi || pi_reg)、未截断 ESS、V-trace 截断率与 log_ratio 截断率。
        if active_mask.any():
            log_rho = (target_logp - behavior_t)[active_mask_t].double()
            rel = (log_rho - log_rho.max()).exp()
            ess = float((rel.sum().square() / rel.square().sum()).item())
            d_val = log_ratio[active_mask_t].double()
            rho_w = log_rho.clamp(-10.0, 10.0).exp().clamp(max=1.0)
            kl_to_reg = float((rho_w * (torch.expm1(-d_val) + d_val)).mean().clamp_min(0.0).item())
            vtrace_clip = float((log_rho > math.log(rho_bar) + 1e-6).float().mean().item())
            # advantages 已乘截断后的 rho。固定同一批下一步价值，反推单步因截断丢失的绝对优势质量。
            kept = advantages[active_mask_t].double().abs()
            lost = kept * (log_rho - math.log(rho_bar)).clamp(0, 50).expm1()
            vtrace_mass_lost = float((lost.sum() / (kept + lost).sum().clamp_min(1e-12)).item())
            log_ratio_clip_rate = (
                float((raw_log_ratio[active_mask_t].abs() > log_ratio_clip + 1e-6).float().mean().item())
                if log_ratio_clip > 0.0
                else 0.0
            )
        else:
            ess, kl_to_reg, vtrace_clip, log_ratio_clip_rate = 0.0, 0.0, 0.0, 0.0
            vtrace_mass_lost = 0.0
        if timing is not None:
            timing.stop("learner_phase1_model")

    # Phase 2：按分块反传（全轨迹统一分母），梯度精确累积。
    if timing is not None:
        timing.start()
    model.train()
    critic.train()
    if not policy_card_id_dropout:
        # 采集与 Phase 1 均在 eval() 下禁用 card_id_dropout；Phase 2 同步关闭卡表子模块 dropout，
        # 防止丢卡 ID 引发 p2 - p1 ≈ -50 的离分布尖峰，同时不改 model.config 以保持 feat4 权重 ABI。
        model.encoder.tokens.eval()
    params = [*model.parameters(), *critic.parameters()]
    optimizer.zero_grad(set_to_none=True)
    if all_pass_optimizer is not None:
        all_pass_optimizer.zero_grad(set_to_none=True)
    if consequence_optimizer is not None:
        consequence_optimizer.zero_grad(set_to_none=True)

    total_active = max(int(active_mask.sum()), 1)
    total_valid = max(int(rollout.valid_mask.sum()), 1)
    total_active_steps_t = sum(
        (active_mask_t[t0:t1].reshape(-1)[:, None] & a_batch.valid).float().sum() for t0, t1, _, a_batch, _ in chunks
    )
    total_active_steps = (
        total_active_steps_t.clamp_min(1.0)
        if isinstance(total_active_steps_t, Tensor)
        else torch.tensor(1.0, device=device)
    )
    chunk_metrics = []
    zero = torch.zeros((), device=device, dtype=torch.float32)
    loss_pub_value = zero

    for idx, (t0, t1, w_batch, a_batch, (p_ids, p_valid, p_roles)) in enumerate(chunks):
        act_flat = active_mask_t[t0:t1].reshape(-1)
        val_flat = valid_mask_t[t0:t1].reshape(-1)
        adv_flat = advantages[t0:t1].reshape(-1)
        vs_flat = vs[t0:t1].reshape(-1)
        beh_flat = behavior_t[t0:t1].reshape(-1)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if stage2_compiler is None:
                world = model.encode(w_batch)
                logits = model.decoder(world.h, world.valid, None, a_batch.targets)
            else:
                world, logits = stage2_compiler.forward(w_batch, a_batch.targets)
            scores = model.decoder._scores(logits, a_batch, len(world.h))

            # 特权 Critic 始终独立更新（H.detach() + project_cards.detach() 保证公开网零梯度）。
            p_tok, p_mask = _private_tokens(model, p_ids, p_valid, p_roles, world)
            v_priv = critic(world, p_tok, p_mask).float()
            priv_terms = F.smooth_l1_loss(v_priv, vs_flat, reduction="none") * val_flat.float()
            loss_priv_chunk = priv_terms.sum() / total_valid

            legal = a_batch.legal
            steps_mask = act_flat[:, None] & a_batch.valid
            logits_f = logits.float()
            loss_pol_chunk = loss_z_chunk = loss_l2_chunk = loss_bc_chunk = loss_pub_vt_chunk = gates = zero
            chunk_loss = loss_priv_chunk

            if pub_vtrace_targets is not None:
                pub_vt_flat = pub_vtrace_targets[t0:t1].reshape(-1)
                pub_vt_terms = (
                    F.binary_cross_entropy_with_logits(world.v_pub_logit.float(), pub_vt_flat, reduction="none")
                    * val_flat.float()
                )
                loss_pub_vt_chunk = pub_vt_terms.sum() / total_valid
                chunk_loss = chunk_loss + pub_vtrace_weight * loss_pub_vt_chunk

            if not critic_warmup and active_mask[t0:t1].any():
                if policy_mode == "neurd":
                    centered = logits_f.gather(-1, a_batch.targets[..., None]).squeeze(-1)
                    centered = centered - logits_f.masked_fill(~legal, 0.0).sum(-1) / legal.sum(-1).clamp_min(1)
                    score = centered.masked_fill(~steps_mask, 0.0).sum(-1)
                    adv_scaled = (adv_flat / beh_flat.exp().clamp_min(neurd_p_min)).clamp(-neurd_clip, neurd_clip)
                    gate = act_flat & (
                        ((adv_scaled > 0) & (score.detach() < neurd_clip))
                        | ((adv_scaled < 0) & (score.detach() > -neurd_clip))
                    )
                    loss_pol_chunk = -(score * adv_scaled * gate.float()).sum() / total_active
                    gates = gate.sum()
                else:
                    adv_pg = adv_flat.clamp(-adv_clip, adv_clip) if adv_clip > 0.0 else adv_flat
                    if neg_prob_floor > 0.0:
                        # 负优势逐步平滑概率下界 log((1 - eps) * p_t + eps)：中高概率区近无偏，
                        # 当 p_t << eps 时梯度随 p_t 平滑衰减至 0，消除 -log_pi * adv 无下界饱和 logit。
                        log_keep = math.log(1.0 - neg_prob_floor)
                        log_floor = math.log(neg_prob_floor)
                        floored_step = torch.logaddexp(
                            scores.log_p_t + log_keep,
                            scores.log_p_t.new_full(scores.log_p_t.shape, log_floor),
                        )
                        floored_log_pi = floored_step.masked_fill(~a_batch.valid, 0.0).sum(-1)
                        eff_log_pi = torch.where(adv_pg < 0.0, floored_log_pi, scores.log_pi)
                    else:
                        eff_log_pi = scores.log_pi
                    loss_pol_chunk = -(eff_log_pi * adv_pg * act_flat.float()).sum() / total_active
                    gates = act_flat.sum()

                z_terms = logits_f.masked_fill(~legal, -torch.inf).logsumexp(-1).square()
                loss_z_chunk = z_terms.masked_fill(~steps_mask, 0).sum() / total_active_steps
                l2_terms = logits_f.masked_fill(~legal, 0.0).square().sum(-1) / legal.sum(-1).clamp_min(1)
                loss_l2_chunk = l2_terms.masked_fill(~steps_mask, 0).sum() / total_active_steps
                loss_ent_chunk = (
                    scores.entropy.masked_fill(~steps_mask, 0.0).sum() / total_active_steps
                    if entropy_coef > 0.0
                    else zero
                )

                if bc_logp is not None and bc_kl_weight > 0.0:
                    bc_ref_flat = bc_logp[t0:t1].reshape(-1)
                    diff = scores.log_pi - bc_ref_flat
                    loss_bc_chunk = (diff.square() * act_flat.float()).sum() / total_active

                chunk_loss = (
                    chunk_loss
                    + loss_pol_chunk
                    + z_weight * loss_z_chunk
                    + logit_l2_weight * loss_l2_chunk
                    + bc_kl_weight * loss_bc_chunk
                    - entropy_coef * loss_ent_chunk
                )
            chunk_metrics.append(
                torch.stack(
                    (
                        loss_pol_chunk.detach(),
                        loss_priv_chunk.detach(),
                        loss_pub_vt_chunk.detach(),
                        loss_z_chunk.detach(),
                        loss_l2_chunk.detach(),
                        loss_bc_chunk.detach(),
                        scores.entropy.detach().masked_fill(~steps_mask, 0).sum(),
                        steps_mask.sum(),
                        gates,
                    )
                )
            )

            # 末块顺带执行一次分层蓄水池密度校正公开价值监督（梯度回传编码器）。
            if idx == len(chunks) - 1 and value_sample is not None:
                if timing is not None:
                    timing.stop("learner_phase2_fwd_bwd")
                    timing.start()
                val_obs = merge_frame_records_to_obs(value_sample.records)
                val_world = adapt_batch(val_obs, device=device, config=model.config)
                pub_logits = model.encode(val_world).v_pub_logit
                loss_pub_value = _public_loss(
                    pub_logits, value_sample.targets, value_sample.weights, smoothing=pub_value_smoothing
                )
                chunk_loss = chunk_loss + pub_value_weight * loss_pub_value
                if timing is not None:
                    timing.stop("learner_pub_value")
                    timing.start()

        chunk_loss.backward()

    ap_stats = {"loss_all_pass_aux": 0.0, "loss_all_pass_pub_lost": 0.0}
    ran_all_pass = bool(not critic_warmup and all_pass_head is not None and all_pass_samples and all_pass_weight > 0.0)
    if ran_all_pass:
        assert all_pass_head is not None and all_pass_samples is not None
        all_pass_head.train()
        ap_loss, ap_stats = compute_all_pass_aux_loss(
            model,
            all_pass_head,
            all_pass_samples,
            device=device,
            use_bf16=use_bf16,
            provably_lost_pub_weight=provably_lost_pub_weight,
        )
        (all_pass_weight * ap_loss).backward()

    f_loss = zero
    ran_consequence = not critic_warmup and bool(consequence_samples) and consequence_weight > 0.0
    if ran_consequence:
        assert consequence_head is not None and consequence_samples is not None
        if timing is not None:
            timing.stop("learner_phase2_fwd_bwd")
            timing.start()
        # 此处行为概率与 V-trace 目标已经固定，F 只向共享的公开主干和独立辅助头反传。
        consequence_head.train()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            f_loss = consequence_loss(
                model, consequence_head, consequence_samples, shared_scale=consequence_shared_scale
            )
        (consequence_weight * f_loss).backward()
        if timing is not None:
            timing.stop("learner_consequence")
            timing.start()

    fk_stats = {"loss_fork_rank": 0.0, "fork_rank_acc": 0.0}
    if not critic_warmup and fork_samples and fork_rank_weight > 0.0:
        fk_loss, fk_stats = compute_fork_ranking_loss(
            model,
            fork_samples,
            device=device,
            use_bf16=use_bf16,
        )
        (fork_rank_weight * fk_loss).backward()

    if timing is not None:
        timing.stop("learner_phase2_fwd_bwd")
        timing.start()
    sync_distributed_grads(params)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True))
    if ran_consequence:
        assert consequence_head is not None
        f_params = [p for p in consequence_head.parameters() if p.requires_grad]
        sync_distributed_grads(f_params)
        torch.nn.utils.clip_grad_norm_(f_params, grad_clip, error_if_nonfinite=True)
    optimizer.step()
    if ran_consequence:
        assert consequence_optimizer is not None
        consequence_optimizer.step()
    if ran_all_pass and all_pass_head is not None and all_pass_optimizer is not None:
        aux_params = [p for p in all_pass_head.parameters() if p.requires_grad]
        sync_distributed_grads(aux_params)
        torch.nn.utils.clip_grad_norm_(aux_params, grad_clip, error_if_nonfinite=True)
        all_pass_optimizer.step()
    if timing is not None:
        timing.stop("grad_sync_optim")

    acc_policy, acc_priv, acc_pub_vt, acc_z, acc_logit_l2, acc_bc_kl, acc_entropy, total_steps_valid, acc_gate = (
        torch.stack(chunk_metrics).double().sum(0).tolist()
    )
    loss_pub_res = float(loss_pub_value.detach().item()) if value_sample is not None else 0.0
    if pub_value_mode == "reservoir":
        loss_pub_val = loss_pub_res
    elif pub_value_mode == "onpolicy_vtrace":
        loss_pub_val = acc_pub_vt
    else:
        loss_pub_val = acc_pub_vt + loss_pub_res
    mean_entropy = acc_entropy / max(total_steps_valid, 1.0)
    ent_bonus = entropy_coef * mean_entropy if (not critic_warmup and active_mask.any()) else 0.0
    loss_consequence = float(f_loss.detach()) if ran_consequence else 0.0
    total_loss = (
        acc_policy
        + acc_priv
        + pub_vtrace_weight * acc_pub_vt
        + pub_value_weight * loss_pub_res
        + z_weight * acc_z
        + logit_l2_weight * acc_logit_l2
        + bc_kl_weight * acc_bc_kl
        - ent_bonus
        + all_pass_weight
        * (ap_stats["loss_all_pass_aux"] + provably_lost_pub_weight * ap_stats["loss_all_pass_pub_lost"])
        + fork_rank_weight * fk_stats["loss_fork_rank"]
        + consequence_weight * loss_consequence
    )
    return {
        "loss_total": total_loss,
        "loss_policy": acc_policy,
        "loss_v_priv": acc_priv,
        "loss_v_pub": loss_pub_val,
        "loss_v_pub_vtrace": acc_pub_vt,
        "loss_v_pub_reservoir": loss_pub_res,
        "loss_all_pass_aux": ap_stats["loss_all_pass_aux"],
        **({"loss_consequence_aux": loss_consequence} if consequence_head is not None else {}),
        "loss_all_pass_pub_lost": ap_stats["loss_all_pass_pub_lost"],
        "loss_fork_rank": fk_stats["loss_fork_rank"],
        "fork_rank_acc": fk_stats["fork_rank_acc"],
        "z_loss": acc_z,
        "logit_l2": acc_logit_l2,
        "bc_kl": acc_bc_kl,
        "entropy": mean_entropy,
        "kl_to_reg": kl_to_reg,
        "ess": ess,
        "vtrace_clip_rate": vtrace_clip,
        "vtrace_adv_mass_lost": vtrace_mass_lost,
        "log_ratio_clip_rate": log_ratio_clip_rate,
        "neurd_gate_rate": acc_gate / total_active,
        "pre_clip_grad_norm": grad_norm,
        "value_ess": float(value_sample.ess) if value_sample is not None else 0.0,
        "value_max_weight": float(value_sample.max_weight) if value_sample is not None else 0.0,
    }
