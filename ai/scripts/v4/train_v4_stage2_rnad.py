"""Stage 2 V4 生产级多卡非对称 R-NaD、分层蓄水池与分角色 PFSP 联赛训练入口

集成 V4 全部 5 项核心升级：
1. 三层互斥 `ValueReservoir`（常规 / 赛点或链 / 高残差）+ 精确 `p_target/q_sampler` 密度校正；
2. 链响应窗口定向探索（`epsilon_chain`）+ 完整决策级联合概率与双人零和 V-trace；
3. 零梯度隔离 `PrivilegedCritic`（支持从 Stage 1 BC 预热特权残差）；
4. 分块反传 + 跨卡扁平梯度 `all_reduce`（兼容 `BF16 --compile` 与条件激活层）；
5. 分角色 `PFSPLeague`（50% self / 35% history / 15% exploiter）+ 在线 Exploiter + 编译态原地热切低滞后槽位缓存。
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import pickle
import random
import shutil
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.contracts import compute_card_ids_sha256
from tcg_ai.embeddings import load_aligned_card_features
from tcg_ai.training.league import LeagueSnapshot, PFSPLeague
from tcg_ai.v4 import FEAT4_COLUMNS, PrivilegedCritic, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.v4.batch import _prepare_batch
from tcg_ai.v4.checkpoint import (
    build_v4_model_from_safetensors,
    load_v4_inference_safetensors,
    read_v4_config_from_safetensors,
    save_v4_inference_safetensors,
    warm_start_with_new_modules,
)
from tcg_ai.v4.decoder import beam_search
from tcg_ai.v4.rules import Feat4Rules, add_rule_arguments
from tcg_ai.v4.training import ChainAction, ChainDiagnostics, ValueReservoir, critical_frames, sample_chain_action
from tcg_ai.v4.training.async_p0 import (
    ROLE_NAME_TO_ID,
    AsyncFaultChannel,
    DoubleBufferedPublicPolicy,
    HomogeneousDualStreamRunner,
    LagAndRegBoundaryMonitor,
    RejectionLedger,
    RoleDeficitScheduler,
    VersionCreditController,
    apply_rank_cpu_affinity,
    denominator_version_tag,
    reduce_learner_ess_diagnostics,
)
from tcg_ai.v4.training.aux_heads import AllPassAuxHead
from tcg_ai.v4.training.chain_supervision import ChainSupervisionDataset, OnlineAllPassPool
from tcg_ai.v4.training.distributed import (
    broadcast_modules,
    cleanup_distributed,
    cosine_lr,
    init_distributed,
)
from tcg_ai.v4.training.g1 import ConsequenceHead
from tcg_ai.v4.training.online_consequence import OnlineConsequencePool, global_ready
from tcg_ai.v4.training.reservoir import compact_public_record, reweight_distributed_rank_value_sample
from tcg_ai.v4.training.runtime import ROOT, bridge
from tcg_ai.v4.training.shards import FrameRecord
from tcg_ai.v4.training.stage2_compile import Stage2Compiler
from tcg_ai.v4.training.stage2_runner import (
    CompiledSnapshotCache,
    RolloutBatch,
    merge_frame_records_to_obs,
    run_chunked_rnad_update,
    split_obs_to_frame_records,
)
from tcg_ai.v4.training.stage2_timing import Stage2Timing
from tcg_ai.v4.training.v5_relay import prepare_relay

_CHAIN_COL = FEAT4_COLUMNS["global"].index("is_chain_window")
_CHAIN_DEPTH_COL = FEAT4_COLUMNS["global"].index("chain_len")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _build_config(tier: str) -> V4ModelConfig:
    if tier == "tiny":
        return V4ModelConfig.tiny()
    if tier == "s2":
        return V4ModelConfig.s2()
    if tier == "base":
        return V4ModelConfig.base()
    if tier == "large":
        return V4ModelConfig.large()
    raise ValueError(f"unknown tier: {tier!r}")


def _infer_tier_name(config: V4ModelConfig) -> str:
    shape = (config.encoder_layers, config.d_model, config.d_ff, config.nhead)
    for name, ref in (
        ("tiny", V4ModelConfig.tiny()),
        ("s2", V4ModelConfig.s2()),
        ("base", V4ModelConfig.base()),
        ("large", V4ModelConfig.large()),
    ):
        if shape == (ref.encoder_layers, ref.d_model, ref.d_ff, ref.nhead):
            return name
    return "custom"


def resolve_deck_index(raw_key: str, deck_ids: Sequence[str]) -> int:
    """将构筑索引或精确构筑 ID 解析为 `0..N-1` 座位下标（严禁按传奇模糊匹配）

    Args:
        raw_key: 整数构筑下标字符串（如 `'30'`）或精确构筑标识（如 `'manila-kennen'`）。
        deck_ids: 环境加载的有序构筑标识列表。

    Returns:
        精确匹配的 0 基构筑下标。

    Raises:
        ValueError: 构筑键为空、索引越界或未精确命中任何构筑标识。
    """
    key = raw_key.strip()
    if not key:
        raise ValueError("empty deck identifier")
    if key.isdecimal():
        idx = int(key)
        if not 0 <= idx < len(deck_ids):
            raise ValueError(f"deck index {idx} out of range [0, {len(deck_ids)})")
        return idx
    try:
        return list(deck_ids).index(key)
    except ValueError as exc:
        raise ValueError(f"unknown deck_id {key!r}; must match exact deck index or deck_id") from exc


def parse_deck_sampling_weights(
    specs: Sequence[str] | None,
    deck_ids: Sequence[str],
    *,
    max_specialist_share: float = 0.30,
) -> list[float] | None:
    """解析可选 `--deck-weights` 构筑抽样权重并执行总专精座位占比封顶

    Args:
        specs: 形如 `['30=3.0']` 或 `['manila-kennen=3.0,13=2.0']` 的列表；为空或 `None` 时返回 `None`。
        deck_ids: 环境有序构筑标识列表。
        max_specialist_share: 上权专精构筑（`weight > 1.0`）的合计抽样概率上限，默认 `0.30`。

    Returns:
        归一化的逐构筑座位抽样概率列表；未传入任何条目时返回 `None`（保持原均匀抽样与 RNG 序列）。

    Raises:
        ValueError: 条目语法非法、构筑重复或未知、权重非正或封顶比例越界。
    """
    if not specs:
        return None
    if not math.isfinite(max_specialist_share) or not 0.0 < max_specialist_share <= 1.0:
        raise ValueError("max_specialist_share must be in (0, 1]")
    num_decks = len(deck_ids)
    if num_decks < 1:
        raise ValueError("deck_ids must be non-empty")

    weights = [1.0] * num_decks
    seen: set[int] = set()
    for raw_spec in specs:
        for item in raw_spec.split(","):
            token = item.strip()
            if not token:
                continue
            if "=" not in token:
                raise ValueError(f"invalid deck weight entry {token!r}; expected <deck_id>=<weight>")
            raw_deck, raw_weight = token.split("=", 1)
            idx = resolve_deck_index(raw_deck, deck_ids)
            if idx in seen:
                raise ValueError(f"duplicate deck weight specification for deck index {idx} ({deck_ids[idx]})")
            seen.add(idx)
            weight = float(raw_weight)
            if not math.isfinite(weight) or weight <= 0.0:
                raise ValueError(f"deck weight for {deck_ids[idx]} must be finite and positive, got {raw_weight!r}")
            weights[idx] = weight

    if not seen:
        return None

    upweighted = [i for i in seen if weights[i] > 1.0]
    if upweighted and max_specialist_share < 1.0 and len(upweighted) < num_decks:
        spec_mass = sum(weights[i] for i in upweighted)
        other_mass = sum(weights[i] for i in range(num_decks) if i not in upweighted)
        if other_mass > 0.0 and spec_mass / (spec_mass + other_mass) > max_specialist_share:
            scale = (max_specialist_share / (1.0 - max_specialist_share)) * (other_mass / spec_mass)
            for i in upweighted:
                weights[i] *= scale

    total = sum(weights)
    return [w / total for w in weights]


def _league_to_dict(league: PFSPLeague) -> dict[str, Any]:
    return league.state_dict()


def _league_from_dict(data: dict[str, Any]) -> PFSPLeague:
    league = PFSPLeague()
    league.load_state_dict(data)
    return league


@dataclass
class _SlotEpisode:
    """单环境槽当前在途对局状态与公开轨迹缓冲（绝不含特权信息）"""

    role: str = "self"
    snapshot_id: str = "self"
    snapshot_path: str | None = None
    learner_seat: int = -1  # -1 表示双方均由学习者控制（纯自博弈）
    game_id: int = 0
    generation: int = 0
    steps: int = 0
    setup: tuple[int, int, int] | None = None
    records: list[FrameRecord] = field(default_factory=list)
    predictions: list[float] = field(default_factory=list)
    critical: list[bool] = field(default_factory=list)


class _ActiveOpponentManager:
    """管理每个角色驻留的少量低滞后活跃对手槽位，消除多快照碎片并缩短 PFSP 滞后"""

    def __init__(self, active_history: int, refresh_games: int, active_exploiter: int = 1) -> None:
        self.active_history = max(0, active_history)
        self.active_exploiter = max(1, active_exploiter)
        self.refresh_games = max(1, refresh_games)
        self._history_slots: list[LeagueSnapshot] = []
        self._history_games = 0
        self._history_cursor = 0
        self._exploiter_slots: list[LeagueSnapshot] = []
        self._exploiter_games = 0
        self._exploiter_cursor = 0

    def _prune(self, league: PFSPLeague) -> None:
        valid_ids = {s.snapshot_id for s in league.snapshots}
        self._history_slots = [s for s in self._history_slots if s.snapshot_id in valid_ids]
        self._exploiter_slots = [s for s in self._exploiter_slots if s.snapshot_id in valid_ids]

    def sample_match(self, league: PFSPLeague, rng: random.Random) -> tuple[str, LeagueSnapshot | None]:
        """按配置角色占比（含新克星补洞保底）抽样角色及对应冻结对手快照"""
        self._prune(league)
        has_hist = any(s.role == "main" for s in league.snapshots)
        has_exp = any(s.role == "exploiter" for s in league.snapshots)
        p_self = league.self_play_prob
        p_hist = league.history_prob if has_hist else 0.0
        p_exp = league.exploiter_prob if has_exp else 0.0
        total = p_self + p_hist + p_exp
        draw = rng.random() * total
        if draw < p_self:
            return "self", None
        if draw < p_self + p_hist:
            if self.active_history == 0:
                return "history", league.sample_role_opponent("main", rng)
            while len(self._history_slots) < self.active_history:
                picked = league.sample_role_opponent("main", rng)
                if picked is None:
                    break
                self._history_slots.append(picked)
            if not self._history_slots:
                return "self", None
            self._history_games += 1
            if self._history_games >= self.refresh_games:
                self._history_games = 0
                replacement = league.sample_role_opponent("main", rng)
                if replacement is not None:
                    self._history_slots[self._history_cursor % len(self._history_slots)] = replacement
                    self._history_cursor += 1
            return "history", rng.choice(self._history_slots)
        if league.hole_patch_prob > 0.0 and league.exploiter_prob > 0.0:
            hp_pool = league.active_hole_patch_exploiters()
            if hp_pool:
                hp_share = min(1.0, league.hole_patch_prob / league.exploiter_prob)
                if rng.random() < hp_share:
                    hp_weights = [(1.0 - s.main_winrate) ** 2 + 0.05 for s in hp_pool]
                    return "exploiter", rng.choices(hp_pool, weights=hp_weights, k=1)[0]
        while len(self._exploiter_slots) < self.active_exploiter:
            picked = league.sample_role_opponent("exploiter", rng)
            if picked is None:
                break
            self._exploiter_slots.append(picked)
        if not self._exploiter_slots:
            return "self", None
        self._exploiter_games += 1
        if self._exploiter_games >= self.refresh_games:
            self._exploiter_games = 0
            replacement = league.sample_role_opponent("exploiter", rng)
            if replacement is not None:
                self._exploiter_slots[self._exploiter_cursor % len(self._exploiter_slots)] = replacement
                self._exploiter_cursor += 1
        return "exploiter", rng.choice(self._exploiter_slots)


def parse_external_anchors(raw_specs: Sequence[str] | None) -> list[tuple[str, Path, str | None]]:
    """解析 `--external-anchor [<id>=]<path>[@<sha256>]` 外部固定锚点参数

    Args:
        raw_specs: 命令行传入的锚点规格序列。

    Returns:
        `(snapshot_id, path, expected_sha256)` 列表。

    Raises:
        FileNotFoundError: 锚点权重文件不存在。
        ValueError: 语法错误、ID 重复或期望 SHA-256 格式非法。
    """
    parsed: list[tuple[str, Path, str | None]] = []
    if not raw_specs:
        return parsed
    seen: set[str] = set()
    for spec in raw_specs:
        token = spec.strip()
        if not token:
            continue
        if "=" in token:
            raw_id, rhs = token.split("=", 1)
            snap_id = raw_id.strip()
        else:
            rhs = token
            snap_id = ""
        exp_sha: str | None = None
        if "@" in rhs:
            raw_path, raw_sha = rhs.rsplit("@", 1)
            sha_clean = raw_sha.strip().lower()
            if len(sha_clean) != 64 or any(c not in "0123456789abcdef" for c in sha_clean):
                raise ValueError(f"invalid anchor SHA-256 {raw_sha!r} in {spec!r}")
            exp_sha = sha_clean
        else:
            raw_path = rhs
        path = Path(raw_path.strip())
        if not path.is_file():
            raise FileNotFoundError(f"external anchor weights not found: {path}")
        if not snap_id:
            snap_id = f"anchor_{path.stem}"
        if snap_id == "self" or snap_id in seen:
            raise ValueError(f"duplicate or reserved external anchor id: {snap_id!r}")
        if exp_sha is not None and _sha256_file(path) != exp_sha:
            raise ValueError(f"external anchor {snap_id!r} SHA-256 mismatch")
        seen.add(snap_id)
        parsed.append((snap_id, path.resolve(), exp_sha))
    return parsed


def poll_external_exploiters(
    ext_dir: Path,
    league: PFSPLeague,
    *,
    league_lock: threading.RLock,
    rank: int,
    world_size: int,
    pool_group: Any,
    update: int,
) -> list[str]:
    """扫描独立克星进程毕业落盘的 `*.meta.json`（ME）与 `*.de.json`（DE）并跨 rank 一致注册进联赛池"""
    new_entries: list[tuple[str, int, str, float | None, str | None, bool]] = []
    if rank == 0 and ext_dir.is_dir():
        with league_lock:
            known = {s.snapshot_id for s in (*league.snapshots, *league.draining_snapshots)}
        meta_files = sorted([*ext_dir.glob("*.meta.json"), *ext_dir.glob("*.de.json")])
        for meta_file in meta_files:
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(meta, dict) or not meta.get("admitted", True):
                continue
            sid = str(meta.get("snapshot_id", "")).strip()
            w_raw = str(meta.get("weights_path", "")).strip()
            if not sid or sid in known or not w_raw:
                continue
            w_path = Path(w_raw)
            if not w_path.is_absolute():
                w_path = (meta_file.parent / w_path).resolve()
            if not w_path.is_file():
                continue
            exp_sha = meta.get("sha256")
            if exp_sha is not None and _sha256_file(w_path) != str(exp_sha).strip().lower():
                continue
            grad_wr = float(meta["grad_winrate"]) if meta.get("grad_winrate") is not None else None
            step = int(meta.get("target_update", update))
            raw_deck = meta.get("forced_deck_id")
            forced_deck = str(raw_deck).strip() if raw_deck else None
            pinned = bool(meta.get("pinned", False))
            new_entries.append((sid, step, str(w_path), grad_wr, forced_deck, pinned))
            known.add(sid)

    if world_size > 1:
        box: list[Any] = [new_entries if rank == 0 else None]
        dist.broadcast_object_list(box, src=0, group=pool_group)
        new_entries = list(box[0] or [])

    admitted_ids: list[str] = []
    if new_entries:
        with league_lock:
            known = {s.snapshot_id for s in (*league.snapshots, *league.draining_snapshots)}
            for sid, step, w_path, grad_wr, forced_deck, pinned in new_entries:
                if sid in known:
                    continue
                league.register(
                    LeagueSnapshot(
                        snapshot_id=sid,
                        role="exploiter",
                        step=step,
                        checkpoint_path=w_path,
                        pinned=pinned,
                        hole_patch_priority=True,
                        grad_winrate=grad_wr,
                        forced_deck_id=forced_deck,
                    )
                )
                admitted_ids.append(sid)
                known.add(sid)
        if rank == 0 and admitted_ids:
            for sid, _step, _wp, grad_wr, forced_deck, pinned in new_entries:
                if sid in admitted_ids:
                    wr_str = f"{grad_wr * 100:.2f}%" if grad_wr is not None else "n/a"
                    kind = "DE" if forced_deck else "ME"
                    deck_tag = f" forced_deck={forced_deck}" if forced_deck else ""
                    print(
                        f"[V7-League u{update:05d}] Admitted external {kind} {sid} "
                        f"(grad_wr={wr_str}{deck_tag}, pinned={pinned}, hole_patch_priority=True)",
                        flush=True,
                    )
    return admitted_ids


def _episode_deck_label(ep: _SlotEpisode, deck_ids: Sequence[str] | None) -> str:
    if ep.setup is None or not deck_ids:
        return "unknown"
    idx = ep.setup[ep.learner_seat] if ep.learner_seat in (0, 1) else ep.setup[0]
    return str(deck_ids[idx]) if 0 <= idx < len(deck_ids) else f"deck_{idx}"


def _reset_and_fold_slots(
    pool,
    slots: list[int],
    episodes: list[_SlotEpisode],
    *,
    num_decks: int,
    rng: random.Random,
    next_game_id: list[int],
    league: PFSPLeague | None,
    opp_mgr: Any,
    exploiter_mode: bool,
    max_forced: int,
    deck_weights: Sequence[float] | None = None,
    league_lock: threading.RLock | None = None,
    rejection_ledger: RejectionLedger | None = None,
    deck_ids: Sequence[str] | None = None,
    forced_learner_deck_idx: int | None = None,
) -> tuple[int, int]:
    """并行重置指定槽位并自动折叠开局可能存在的强制单步，返回 `(err_cnt, done_cnt)`"""
    err_cnt = 0
    done_cnt = 0
    pending = list(slots)
    specialist_pool = hasattr(opp_mgr, "draw_many")
    role_scheduler = hasattr(opp_mgr, "next_ticket")
    if specialist_pool and (exploiter_mode or league is not None):
        raise ValueError("specialist OpponentPool cannot be combined with general PFSPLeague or exploiter_mode")
    deck_indices = list(range(num_decks)) if deck_weights is not None else None
    while pending:
        games = []
        if specialist_pool:
            for s, match in zip(pending, opp_mgr.draw_many(len(pending)), strict=True):
                d0, d1 = int(match.d0), int(match.d1)
                seed = rng.getrandbits(63) or 1
                gid = next_game_id[0]
                next_game_id[0] += 1
                games.append((s, d0, d1, seed))
                episodes[s] = _SlotEpisode(
                    role=match.role,
                    snapshot_id=match.snapshot_id,
                    snapshot_path=str(match.snapshot_path),
                    learner_seat=int(match.learner_seat),
                    game_id=gid,
                    setup=(d0, d1, seed),
                )
        elif role_scheduler and not exploiter_mode:
            for s in pending:
                ticket = opp_mgr.next_ticket(
                    league=league,
                    num_decks=num_decks,
                    rng=rng,
                    deck_weights=deck_weights,
                    league_lock=league_lock,
                    deck_ids=deck_ids,
                )
                gid = next_game_id[0]
                next_game_id[0] += 1
                games.append((s, ticket.d0, ticket.d1, ticket.seed))
                episodes[s] = _SlotEpisode(
                    role=ticket.role,
                    snapshot_id=ticket.snapshot_id,
                    snapshot_path=ticket.snapshot_path,
                    learner_seat=ticket.learner_seat,
                    game_id=gid,
                    generation=ticket.generation,
                    setup=(ticket.d0, ticket.d1, ticket.seed),
                )
                if league is not None and ticket.snapshot_id != "self":
                    if league_lock is not None:
                        with league_lock:
                            league.acquire_ticket(ticket.snapshot_id, gid, ticket.generation)
                    else:
                        league.acquire_ticket(ticket.snapshot_id, gid, ticket.generation)
        else:
            for s in pending:
                if deck_weights is None:
                    d0 = rng.randrange(num_decks)
                    d1 = rng.randrange(num_decks)
                else:
                    assert deck_indices is not None
                    d0, d1 = rng.choices(deck_indices, weights=deck_weights, k=2)
                seed = rng.getrandbits(63) or 1
                gid = next_game_id[0]
                next_game_id[0] += 1
                if exploiter_mode:
                    l_seat = rng.randrange(2)
                    if forced_learner_deck_idx is not None:
                        if l_seat == 0:
                            d0 = forced_learner_deck_idx
                        else:
                            d1 = forced_learner_deck_idx
                    episodes[s] = _SlotEpisode(
                        role="exploiter_train",
                        snapshot_id="main_frozen",
                        snapshot_path=None,
                        learner_seat=l_seat,
                        game_id=gid,
                    )
                elif league is None:
                    episodes[s] = _SlotEpisode(role="self", snapshot_id="self", learner_seat=-1, game_id=gid)
                else:
                    if league_lock is not None:
                        with league_lock:
                            role, snap = opp_mgr.sample_match(league, rng)
                            if snap is not None:
                                league.acquire_ticket(snap.snapshot_id, gid, 0)
                    else:
                        role, snap = opp_mgr.sample_match(league, rng)
                        if snap is not None:
                            league.acquire_ticket(snap.snapshot_id, gid, 0)
                    if snap is None:
                        episodes[s] = _SlotEpisode(role="self", snapshot_id="self", learner_seat=-1, game_id=gid)
                    else:
                        l_seat = rng.randrange(2)
                        if snap.forced_deck_id and deck_ids is not None:
                            try:
                                f_idx = list(deck_ids).index(snap.forced_deck_id)
                                if l_seat == 0:
                                    d1 = f_idx
                                else:
                                    d0 = f_idx
                            except ValueError:
                                pass
                        episodes[s] = _SlotEpisode(
                            role=role,
                            snapshot_id=snap.snapshot_id,
                            snapshot_path=snap.checkpoint_path,
                            learner_seat=l_seat,
                            game_id=gid,
                        )
                games.append((s, d0, d1, seed))
                episodes[s].setup = (d0, d1, seed)
        pool.reset_slots(games)
        winners, errors, _ = pool.fold_forced_slots(pending, max_forced=max_forced)
        retry = []
        for s, w, e in zip(pending, winners, errors, strict=True):
            if e is not None:
                err_cnt += 1
                if role_scheduler and not exploiter_mode:
                    opp_mgr.record_rejection(episodes[s].role)
                if rejection_ledger is not None:
                    rejection_ledger.record(
                        reason="reset_fold_error",
                        role=episodes[s].role,
                        deck_id=_episode_deck_label(episodes[s], deck_ids),
                        steps=0,
                        snapshot_id=episodes[s].snapshot_id,
                    )
                retry.append(s)
            elif w is not None:
                done_cnt += 1
                if role_scheduler and not exploiter_mode:
                    opp_mgr.record_completion(episodes[s].role)
                retry.append(s)
        pending = retry
    return err_cnt, done_cnt


def _model_has_active_reranker(model: V4Model) -> bool:
    reranker = model.decoder.reranker
    if not model.config.transition_dim or reranker is None:
        return False
    return bool(reranker.out.weight.count_nonzero().item())


def _model_has_active_synergy(model: V4Model) -> bool:
    if not model.config.num_syn_bits:
        return False
    syn_film = model.encoder.tokens.syn_film
    if syn_film is not None and bool(syn_film.weight.count_nonzero().item()):
        return True
    return any(
        layer.syn_bias is not None and bool(layer.syn_bias.weight.count_nonzero().item())
        for layer in model.encoder.layers
    )


def _call_observe_and_legal_batch(
    pool,
    slots: list[int],
    *,
    limit: int,
    compute_transition: bool = True,
    compute_synergy: bool = True,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if not compute_transition:
        kwargs["compute_transition"] = False
    if not compute_synergy and bool(getattr(pool, "enable_synergy", False)):
        kwargs["compute_synergy"] = False
    return pool.observe_and_legal_batch(slots, limit=limit, **kwargs)


def _prefetch_group_cpu(
    pool,
    slots: list[int],
    *,
    limit: int,
    config: V4ModelConfig,
    compute_transition: bool = True,
    compute_synergy: bool = True,
    timing: Stage2Timing | None = None,
) -> tuple[dict[str, Any], Any, np.ndarray | None]:
    """为指定槽位组预执行 Rust 公开观察枚举与 CPU `PreparedBatch` 分桶（供 `pipe0` 重叠使用）"""
    if timing is not None:
        timing.start()
    batch = _call_observe_and_legal_batch(
        pool,
        slots,
        limit=limit,
        compute_transition=compute_transition,
        compute_synergy=compute_synergy,
    )
    if timing is not None:
        timing.stop("rollout_rust")
    if len(batch["model_slots"]) == 0:
        return batch, None, None
    obs = batch["observation"]
    if timing is not None:
        timing.start()
    crit_flags = critical_frames(obs)
    prepared = _prepare_batch(obs, None, config, True, require_synergy=compute_synergy)
    if timing is not None:
        timing.stop("rollout_adapt_h2d")
    return batch, prepared, crit_flags


def _select_group_actions(
    pool,
    runner: V4Model,
    slots: list[int],
    *,
    is_learner_group: bool,
    temperature: float,
    epsilon_chain: float,
    proposal_mode: str = "uniform",
    limit: int,
    beam_width: int,
    device: torch.device,
    use_bf16: bool,
    diagnostics: ChainDiagnostics,
    torch_rng: torch.Generator,
    timing: Stage2Timing | None = None,
    consequence_rows: dict[int, tuple[dict[str, Any], int, int]] | None = None,
    prefetched_cpu: tuple[dict[str, Any], Any, np.ndarray | None] | None = None,
    next_group_prefetch_fn: Callable[[], tuple[dict[str, Any], Any, np.ndarray | None]] | None = None,
    next_prefetch_box: list[tuple[dict[str, Any], Any, np.ndarray | None]] | None = None,
    rare_slots: set[int] | None = None,
    response_slots: set[int] | None = None,
    compute_transition: bool = True,
    compute_synergy: bool = True,
) -> tuple[dict[int, tuple[FrameRecord, float, float, bool]], list[int]]:
    """对同策略槽位组执行一次 Rust 批量观察枚举与 GPU 前向，返回逐槽决策记录与异常槽"""
    out: dict[int, tuple[FrameRecord, float, float, bool]] = {}
    errored: list[int] = []
    if not slots:
        if next_group_prefetch_fn is not None and next_prefetch_box is not None:
            next_prefetch_box.append(next_group_prefetch_fn())
        return out, errored

    need_transition = bool(runner.config.transition_dim) and (is_learner_group or compute_transition)
    need_synergy = bool(runner.config.num_syn_bits) and (is_learner_group or compute_synergy)
    if prefetched_cpu is not None:
        batch, prepared_world, crit_flags = prefetched_cpu
    else:
        if timing is not None:
            timing.start()
        batch = _call_observe_and_legal_batch(
            pool,
            slots,
            limit=limit,
            compute_transition=need_transition,
            compute_synergy=need_synergy,
        )
        if timing is not None:
            timing.stop("rollout_rust")
        prepared_world = None
        crit_flags = None

    for err_slot, _msg in batch["errors"]:
        errored.append(int(err_slot))

    # 正常经 fold_forced 后极少出现 forced_slots，若触达 max_forced 仍平滑兼容。
    forced_slots = batch["forced_slots"].tolist()
    if forced_slots:
        if timing is not None:
            timing.start()
        if hasattr(pool, "observe_for_slots"):
            forced_obs = (
                pool.observe_for_slots(forced_slots, compute_synergy=False)
                if (not need_synergy and bool(getattr(pool, "enable_synergy", False)))
                else pool.observe_for_slots(forced_slots)
            )
        else:
            forced_obs = pool.observe()
        if timing is not None:
            timing.stop("rollout_rust")
            timing.start()
        obs_idx_by_slot = {int(s): idx for idx, s in enumerate(forced_obs["slot_ids"].tolist())}
        for f_slot, f_path in zip(forced_slots, batch["forced_paths"], strict=True):
            if f_slot not in obs_idx_by_slot:
                errored.append(int(f_slot))
                continue
            p_arr = np.asarray(f_path, dtype=np.uint64).reshape(-1, 4)
            m_syms = p_arr.copy()
            m_lens = np.ones(len(p_arr), dtype=np.uint64)
            sub_obs = _extract_single_slot_obs(forced_obs, obs_idx_by_slot[f_slot])
            rec = split_obs_to_frame_records(sub_obs, [p_arr], [(m_syms, m_lens)], is_forced=[True])[0]
            out[int(f_slot)] = (rec, 0.0, 0.5, bool(critical_frames(sub_obs)[0]))
        if timing is not None:
            timing.stop("rollout_split_records")

    m_slots = batch["model_slots"].tolist()
    if not m_slots:
        if next_group_prefetch_fn is not None and next_prefetch_box is not None:
            next_prefetch_box.append(next_group_prefetch_fn())
        return out, errored

    obs = batch["observation"]
    if timing is not None:
        timing.start()
    if crit_flags is None:
        crit_flags = critical_frames(obs)
    if prepared_world is not None:
        world_batch = prepared_world.world(device)
    elif not need_synergy and runner.config.num_syn_bits:
        world_batch = _prepare_batch(obs, None, runner.config, True, require_synergy=False).world(device)
    else:
        world_batch = adapt_batch(obs, device=device, config=runner.config)
    if timing is not None:
        timing.stop("rollout_adapt_h2d")
        timing.start()

    dec_ev_start: torch.cuda.Event | None = None
    dec_ev_end: torch.cuda.Event | None = None
    use_transition = need_transition and ("transition_feat" in batch)
    with torch.inference_mode(), torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        encoded = runner.encode(world_batch)
        v_probs_gpu = encoded.v_pub_logit.float().sigmoid()
        frame_offs = batch["frame_offsets"]
        seqs = batch["sequences"]
        masks = batch["masks"]
        exhaustive = batch["exhaustive"].tolist()
        log_pi_gpu: torch.Tensor | None = None
        if int(frame_offs[-1]) > 0:
            if timing is not None and device.type == "cuda":
                cur_s = torch.cuda.current_stream(device)
                dec_ev_start = torch.cuda.Event(enable_timing=True)
                dec_ev_end = torch.cuda.Event(enable_timing=True)
                dec_ev_start.record(cur_s)
            if use_transition:
                log_pi_gpu = runner.decoder.score_log_probs(
                    encoded,
                    seqs,
                    frame_offs,
                    masks,
                    transition_feat=batch["transition_feat"],
                    trans_valid=batch["trans_valid"],
                )
            else:
                log_pi_gpu = runner.decoder.score_log_probs(encoded, seqs, frame_offs, masks)
            if dec_ev_end is not None:
                dec_ev_end.record(torch.cuda.current_stream(device))

        # pipe0：当前组 GPU Encoder+Decoder 已入队执行，在 `.cpu()` 同步阻塞前重叠下一组 CPU 枚举与分桶。
        if next_group_prefetch_fn is not None and next_prefetch_box is not None:
            if timing is not None:
                timing.stop("rollout_gpu_fwd")
            next_prefetch_box.append(next_group_prefetch_fn())
            if timing is not None:
                timing.start()

        log_pi_all = log_pi_gpu.float().cpu() if log_pi_gpu is not None else None
        v_probs = v_probs_gpu.cpu().numpy()
    if timing is not None:
        timing.stop("rollout_gpu_fwd")
        if dec_ev_start is not None and dec_ev_end is not None:
            timing.add_extra_ms("rollout_decoder_ms", dec_ev_start.elapsed_time(dec_ev_end))

    path_offs = seqs["offsets"]
    path_syms = seqs["symbols"]
    mask_offs = masks["offsets"]
    mask_syms = masks["symbols"]
    chain_flags = obs["global"][:, _CHAIN_COL].astype(bool)

    chosen_paths: list[np.ndarray] = []
    chosen_masks: list[tuple[np.ndarray, np.ndarray]] = []
    chosen_logp: list[float] = []
    replay_picks: dict[int, int] = {}

    for i, slot in enumerate(m_slots):
        if exhaustive[i]:
            assert log_pi_all is not None
            a, b = int(frame_offs[i]), int(frame_offs[i + 1])
            lp = log_pi_all[a:b]
            if temperature != 1.0 and temperature > 0.0:
                lp_scaled = torch.log_softmax(lp / temperature, dim=0)
            else:
                lp_scaled = torch.log_softmax(lp, dim=0)

            if is_learner_group and bool(chain_flags[i]):
                cands = [path_syms[int(path_offs[p]) : int(path_offs[p + 1])].tolist() for p in range(a, b)]
                choice = sample_chain_action(
                    lp_scaled,
                    cands,
                    is_chain_window=True,
                    epsilon_chain=epsilon_chain,
                    proposal_mode=proposal_mode,
                    generator=torch_rng,
                )
                diagnostics.record(choice)
                pick = choice.index
                beh_lp = choice.behavior_logp
                if choice.rare and rare_slots is not None:
                    rare_slots.add(int(slot))
                if choice.non_pass and response_slots is not None:
                    response_slots.add(int(slot))
            else:
                probs = lp_scaled.exp()
                pick = int(torch.multinomial(probs, 1, generator=torch_rng).item())
                beh_lp = float(lp_scaled[pick].item())
                if is_learner_group:
                    diagnostics.record(ChainAction(pick, [], beh_lp, False, False, False, 1.0))

            p_idx = a + pick
            # 沿用本步现成的完整公开枚举。强制步和 Beam 子集均不进入后果监督。
            if consequence_rows is not None:
                consequence_rows[int(slot)] = (batch, i, pick)
            if use_transition and is_learner_group:
                # 仅学习者帧参与策略损失与参考网重算，对手帧无需保存多路径与过渡摘要。
                replay_picks[i] = pick
                s0, s1 = int(path_offs[a]), int(path_offs[b])
            else:
                s0, s1 = int(path_offs[p_idx]), int(path_offs[p_idx + 1])
            m0, m1 = int(mask_offs[s0]), int(mask_offs[s1])
            chosen_paths.append(path_syms[s0:s1])
            chosen_masks.append((mask_syms[m0:m1], np.diff(mask_offs[s0 : s1 + 1]).astype(np.uint64)))
            chosen_logp.append(beh_lp)
        else:
            # 罕见超宽动作节点回退至 Beam Search 并单次查询该路径的原生掩码。
            if timing is not None:
                timing.start()
            with (
                torch.inference_mode(),
                torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16),
            ):
                single = encoded.select(torch.tensor([i], device=device))
                candidates = beam_search(
                    runner.decoder,
                    single,
                    lambda paths, slot=int(slot): pool.prefix_masks([(slot, p) for p in paths]),
                    beam_width,
                )
            if timing is not None:
                timing.stop("rollout_gpu_fwd")
            beam_lp = torch.tensor([sc for _, sc in candidates], dtype=torch.float32)
            beam_dist = torch.log_softmax(beam_lp / max(temperature, 1e-4), dim=0)
            pick = int(torch.multinomial(beam_dist.exp(), 1, generator=torch_rng).item())
            path_list = candidates[pick][0]
            if timing is not None:
                timing.start()
            native_masks = pool.prefix_masks([(int(slot), path_list[:k]) for k in range(len(path_list))])
            if timing is not None:
                timing.stop("rollout_rust")
            chosen_paths.append(np.asarray(path_list, dtype=np.uint64).reshape(-1, 4))
            chosen_masks.append(
                (
                    np.asarray(native_masks["symbols"], dtype=np.uint64),
                    np.diff(np.asarray(native_masks["offsets"], dtype=np.uint64)),
                )
            )
            chosen_logp.append(float(beam_dist[pick].item()))

    if timing is not None:
        timing.start()
    records = split_obs_to_frame_records(obs, chosen_paths, chosen_masks)
    for i, pick in replay_picks.items():
        a, b = int(frame_offs[i]), int(frame_offs[i + 1])
        start = int(path_offs[a + pick] - path_offs[a])
        end = int(path_offs[a + pick + 1] - path_offs[a])
        records[i] = replace(
            records[i],
            path_lengths=np.diff(path_offs[a : b + 1]),
            step_path=records[i].path_symbols[start:end],
            transition_feat=batch["transition_feat"][a:b].astype(np.float16),
            trans_valid=bool(batch["trans_valid"][i]),
            selected_path_index=pick,
        )
    if timing is not None:
        timing.stop("rollout_split_records")
    for i, slot in enumerate(m_slots):
        out[int(slot)] = (records[i], chosen_logp[i], float(v_probs[i]), bool(crit_flags[i]))
    return out, errored


def _extract_single_slot_obs(obs: dict[str, Any], index: int) -> dict[str, Any]:
    """从多帧观察字典抽取单帧观察（仅在罕见 forced 回退路径调用）"""
    from tcg_ai.v4.training.shards import TOKEN_TABLES, frame_tables

    f_row = obs["frames"][index].copy()
    t0, t_len = int(f_row[3]), int(f_row[4])
    r0 = int(f_row[7])
    p0, p_cnt = int(f_row[8]), int(f_row[9])
    p_slice = obs["pages"][p0 : p0 + p_cnt].copy()
    if len(p_slice):
        k0 = int(p_slice[0, 1])
        k1 = int(p_slice[-1, 1] + p_slice[-1, 2])
        p_slice[:, 0] = 0
        p_slice[:, 1] -= k0
        pk_slice = obs["page_keys"][k0:k1].copy()
    else:
        pk_slice = np.empty((0, 4), dtype=np.uint64)
    f_row[3] = 0
    f_row[7] = 0
    f_row[8] = 0
    out: dict[str, Any] = {
        "abi": "feat4",
        "frames": f_row[None, :],
        "bucket_counts": np.array([[f_row[6], 1]], dtype=np.uint64),
        "global": obs["global"][index : index + 1].copy(),
        "global_player": obs["global_player"][2 * index : 2 * index + 2].copy(),
        "token_header": obs["token_header"][t0 : t0 + t_len].copy(),
        "entity_dyn": obs["entity_dyn"][t0 : t0 + t_len].copy(),
        "rel_bitmask_u16": obs["rel_bitmask_u16"][r0 : r0 + t_len * t_len].copy(),
        "pages": p_slice,
        "page_keys": pk_slice,
    }
    if "syn_bitmask_u16" in obs:
        out["syn_bitmask_u16"] = obs["syn_bitmask_u16"][r0 : r0 + t_len * t_len].copy()
        out["syn_entity_scalars"] = obs["syn_entity_scalars"][t0 : t0 + t_len].copy()
    for name in frame_tables(obs):
        arr = obs[name]
        sub = arr[arr[:, 0] == index].copy() if len(arr) else arr[:0].copy()
        if len(sub):
            sub[:, 0] = 0
        out[name] = sub
    for name in TOKEN_TABLES:
        arr = obs[name]
        sub = arr[(arr[:, 0] >= t0) & (arr[:, 0] < t0 + t_len)].copy() if len(arr) else arr[:0].copy()
        if len(sub):
            sub[:, 0] -= t0
        out[name] = sub
    return out


def _record_rejected_episode(
    log: Path | None, episode: _SlotEpisode, error: str, max_forced: int, rules: Feat4Rules | None
) -> None:
    # 只保留可重放的起点和已提交的动作。全程不写特权张量或真实暗区。
    if log is None:
        return
    row = dict(
        game_id=episode.game_id,
        setup=episode.setup,
        role=episode.role,
        max_forced=max_forced,
        error=error,
        action_rules=rules.metadata() if rules else None,
        decisions=[rec.path_symbols.tolist() for rec in episode.records],
    )
    with log.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def _merge_chain_diagnostics(dst: ChainDiagnostics, src: ChainDiagnostics) -> None:
    """将采样段局部 `ChainDiagnostics` 原子合并入主线程累计诊断器"""
    dst.requests += src.requests
    dst.windows += src.windows
    dst.eligible += src.eligible
    dst.non_pass += src.non_pass
    dst.sum_ratio += src.sum_ratio
    dst.sum_square += src.sum_square
    dst.response_windows += src.response_windows
    dst.tactical += src.tactical
    dst.rare += src.rare
    dst.rare_weight += src.rare_weight


def _commit_staged_rollout_side_effects(
    stats: dict[str, Any],
    *,
    reservoir: ValueReservoir | None,
    online_ap_pool: OnlineAllPassPool | None,
    diagnostics: ChainDiagnostics,
) -> None:
    """在采样段通过版本信用核验后，将暂存的完赛局、在线全让过样本与采样诊断提交入主池"""
    seg_diag: ChainDiagnostics | None = stats.get("staged_diagnostics")
    if seg_diag is not None:
        _merge_chain_diagnostics(diagnostics, seg_diag)
    if reservoir is not None:
        for gid, recs, outs, preds, crits in stats.get("staged_reservoir_games", ()):
            reservoir.add_game(
                gid,
                recs,
                outcomes=outs,
                predictions=preds,
                critical=crits,
                compact_records=False,
            )
    if online_ap_pool is not None:
        for ap_item in stats.get("staged_all_pass_items", ()):
            online_ap_pool.add(**ap_item)


def _collect_unroll(
    pool,
    episodes: list[_SlotEpisode],
    *,
    learner_model: V4Model,
    main_frozen_model: V4Model | None,
    snapshot_cache: CompiledSnapshotCache,
    reservoir: ValueReservoir | None,
    league: PFSPLeague | None,
    opp_mgr: Any,
    exploiter_mode: bool,
    unroll_steps: int,
    temperature: float,
    epsilon_chain: float,
    proposal_mode: str = "uniform",
    limit: int,
    beam_width: int,
    max_game_steps: int,
    max_forced: int,
    device: torch.device,
    use_bf16: bool,
    rng: random.Random,
    torch_rng: torch.Generator,
    next_game_id: list[int],
    diagnostics: ChainDiagnostics,
    online_ap_pool: OnlineAllPassPool | None = None,
    online_consequence_pool: OnlineConsequencePool | None = None,
    timing: Stage2Timing | None = None,
    error_log: Path | None = None,
    error_rules: Feat4Rules | None = None,
    deck_weights: Sequence[float] | None = None,
    pipe0_prefetch: bool = False,
    prefetch_executor: ThreadPoolExecutor | None = None,
    stage_side_effects: bool = False,
    policy_version: int = 0,
    league_lock: threading.RLock | None = None,
    consequence_lock: threading.Lock | None = None,
    rejection_ledger: RejectionLedger | None = None,
    forced_learner_deck_idx: int | None = None,
) -> tuple[RolloutBatch, dict[str, Any]]:
    """执行 `unroll_steps × num_envs` 并发自博弈采样并维护蓄水池与联赛结果"""
    import contextlib

    num_envs = len(episodes)
    deck_ids_list = list(pool.deck_ids)
    num_decks = len(deck_ids_list)
    role_scheduler = hasattr(opp_mgr, "record_step_observations") and not exploiter_mode
    eff_diag = ChainDiagnostics() if stage_side_effects else diagnostics

    steps_recs: list[list[FrameRecord]] = []
    steps_priv: list[list[np.ndarray]] = []
    behavior_logp = np.zeros((unroll_steps, num_envs), dtype=np.float32)
    rewards = np.zeros((unroll_steps, num_envs), dtype=np.float32)
    done = np.zeros((unroll_steps, num_envs), dtype=np.bool_)
    actors = np.zeros((unroll_steps, num_envs), dtype=np.int64)
    policy_mask = np.zeros((unroll_steps, num_envs), dtype=np.bool_)
    valid_mask = np.ones((unroll_steps, num_envs), dtype=np.bool_)
    rare_mask = np.zeros((unroll_steps, num_envs), dtype=np.bool_)
    role_ids = np.zeros((unroll_steps, num_envs), dtype=np.int64)

    completed_games = 0
    error_games = 0
    cap_games = 0
    history_games = 0
    exploiter_games = 0
    exp_train_wins = 0.0
    exp_train_games = 0
    exp_train_scores: list[float] = []
    league_results: list[tuple[str, float]] = []
    league_results_v2: list[tuple[int, int, str, float]] = []
    staged_reservoir_games: list[tuple[int, list[FrameRecord], list[float], list[float], list[bool]]] = []
    staged_all_pass_items: list[dict[str, Any]] = []

    learner_model.eval()
    if main_frozen_model is not None:
        main_frozen_model.eval()
    # 冻结旧基线（无重排头或输出投影权重全零）的前向与关闭 BFS 逐位一致，跳过无用前向模拟。
    main_frozen_uses_reranker = (
        _model_has_active_reranker(main_frozen_model) if main_frozen_model is not None else False
    )
    main_frozen_uses_synergy = _model_has_active_synergy(main_frozen_model) if main_frozen_model is not None else False

    def _group_needs_transition(is_l: bool, s_id: str | None, s_path: str | None) -> bool:
        if not learner_model.config.transition_dim:
            return False
        if is_l:
            return True
        if s_id == "main_frozen":
            return main_frozen_uses_reranker
        assert s_id is not None and s_path is not None
        return snapshot_cache.snapshot_uses_reranker(s_id, s_path)

    def _group_needs_synergy(is_l: bool, s_id: str | None, s_path: str | None) -> bool:
        if not learner_model.config.num_syn_bits:
            return False
        if is_l:
            return True
        if s_id == "main_frozen":
            return main_frozen_uses_synergy
        assert s_id is not None and s_path is not None
        return snapshot_cache.snapshot_uses_synergy(s_id, s_path)

    for t in range(unroll_steps):
        if timing is not None:
            timing.start()
        info = pool.active_actors()
        if timing is not None:
            timing.stop("rollout_rust")
        live_slots = info["slot_ids"].tolist()
        live_actors = info["actors"].tolist()
        actor_by_slot = dict(zip(live_slots, live_actors, strict=True))

        learner_slots: list[int] = []
        opp_groups: dict[tuple[str, str | None], list[int]] = defaultdict(list)
        missing_slots: list[int] = []

        for s in range(num_envs):
            ep = episodes[s]
            role_ids[t, s] = ROLE_NAME_TO_ID.get(ep.role, 0)
            if s not in actor_by_slot:
                missing_slots.append(s)
                continue
            act = int(actor_by_slot[s])
            actors[t, s] = act
            is_learner = ep.learner_seat == -1 or act == ep.learner_seat
            policy_mask[t, s] = is_learner
            if is_learner:
                learner_slots.append(s)
            else:
                opp_groups[(ep.snapshot_id, ep.snapshot_path)].append(s)

        step_decisions: dict[int, tuple[FrameRecord, float, float, bool]] = {}
        consequence_rows = {} if not exploiter_mode and online_consequence_pool is not None else None
        err_slots: set[int] = set(missing_slots)
        step_rare_slots: set[int] = set()
        step_resp_slots: set[int] = set()

        # 组序列严格保持先学习者组、后各活跃对手组的原确定性顺序；pipe0 仅提前准备下一组 CPU 分桶。
        group_plan: list[tuple[bool, str | None, str | None, list[int]]] = []
        if learner_slots:
            group_plan.append((True, None, None, learner_slots))
        for (snap_id, snap_path), group_slots in opp_groups.items():
            if group_slots:
                group_plan.append((False, snap_id, snap_path, group_slots))

        prefetched_next: tuple[dict[str, Any], Any, np.ndarray | None] | None = None
        if pipe0_prefetch and len(group_plan) > 1:
            g0_is_l, g0_sid, g0_spath, g0_slots = group_plan[0]
            prefetched_next = _prefetch_group_cpu(
                pool,
                g0_slots,
                limit=limit,
                config=learner_model.config,
                compute_transition=_group_needs_transition(g0_is_l, g0_sid, g0_spath),
                compute_synergy=_group_needs_synergy(g0_is_l, g0_sid, g0_spath),
                timing=timing,
            )

        for g_idx, (is_l_grp, snap_id, snap_path, grp_slots) in enumerate(group_plan):
            cur_prefetch = prefetched_next
            prefetched_next = None
            pending_group = None
            next_fn: Callable[[], tuple[dict[str, Any], Any, np.ndarray | None]] | None = None
            next_box: list[tuple[dict[str, Any], Any, np.ndarray | None]] | None = None
            if pipe0_prefetch and g_idx + 1 < len(group_plan):
                n_is_l, n_sid, n_spath, next_slots = group_plan[g_idx + 1]
                next_need_trans = _group_needs_transition(n_is_l, n_sid, n_spath)
                next_need_syn = _group_needs_synergy(n_is_l, n_sid, n_spath)
                next_box = []

                def _run_next_prefetch(
                    ns: list[int] = next_slots,
                    need_t: bool = next_need_trans,
                    need_s: bool = next_need_syn,
                ) -> tuple[dict[str, Any], Any, np.ndarray | None]:
                    return _prefetch_group_cpu(
                        pool,
                        ns,
                        limit=limit,
                        config=learner_model.config,
                        compute_transition=need_t,
                        compute_synergy=need_s,
                        timing=timing,
                    )

                # 同一帧内各组的槽位互斥。后台只做下一组公开观测和 CPU 分桶，
                # 当前线程仍按原顺序执行 GPU 前向、随机抽样和对局推进。
                if prefetch_executor is None:
                    next_fn = _run_next_prefetch
                else:
                    pending_group = prefetch_executor.submit(_run_next_prefetch)

            if is_l_grp:
                dec_g, err_g = _select_group_actions(
                    pool,
                    learner_model,
                    grp_slots,
                    is_learner_group=True,
                    consequence_rows=consequence_rows,
                    temperature=temperature,
                    epsilon_chain=epsilon_chain,
                    proposal_mode=proposal_mode,
                    limit=limit,
                    beam_width=beam_width,
                    device=device,
                    use_bf16=use_bf16,
                    diagnostics=eff_diag,
                    torch_rng=torch_rng,
                    timing=timing,
                    prefetched_cpu=cur_prefetch,
                    next_group_prefetch_fn=next_fn,
                    next_prefetch_box=next_box,
                    rare_slots=step_rare_slots,
                    response_slots=step_resp_slots,
                    compute_transition=True,
                    compute_synergy=True,
                )
            elif snap_id == "main_frozen":
                assert main_frozen_model is not None
                dec_g, err_g = _select_group_actions(
                    pool,
                    main_frozen_model,
                    grp_slots,
                    is_learner_group=False,
                    consequence_rows=consequence_rows,
                    temperature=temperature,
                    epsilon_chain=0.0,
                    limit=limit,
                    beam_width=beam_width,
                    device=device,
                    use_bf16=use_bf16,
                    diagnostics=eff_diag,
                    torch_rng=torch_rng,
                    timing=timing,
                    prefetched_cpu=cur_prefetch,
                    next_group_prefetch_fn=next_fn,
                    next_prefetch_box=next_box,
                    compute_transition=main_frozen_uses_reranker,
                    compute_synergy=main_frozen_uses_synergy,
                )
            else:
                assert snap_id is not None and snap_path is not None
                opp_need_trans = _group_needs_transition(False, snap_id, snap_path)
                opp_need_syn = _group_needs_synergy(False, snap_id, snap_path)
                if timing is not None:
                    timing.start()
                lease_cm = snapshot_cache.lease_runner(snap_id, snap_path)
                opp_runner = lease_cm.__enter__()
                if timing is not None:
                    timing.stop("rollout_snapshot_copy")
                try:
                    dec_g, err_g = _select_group_actions(
                        pool,
                        opp_runner,
                        grp_slots,
                        is_learner_group=False,
                        consequence_rows=consequence_rows,
                        temperature=temperature,
                        epsilon_chain=0.0,
                        limit=limit,
                        beam_width=beam_width,
                        device=device,
                        use_bf16=use_bf16,
                        diagnostics=eff_diag,
                        torch_rng=torch_rng,
                        timing=timing,
                        prefetched_cpu=cur_prefetch,
                        next_group_prefetch_fn=next_fn,
                        next_prefetch_box=next_box,
                        compute_transition=opp_need_trans,
                        compute_synergy=opp_need_syn,
                    )
                finally:
                    lease_cm.__exit__(None, None, None)

            if pending_group is not None:
                prefetched_next = pending_group.result()
            elif next_box:
                prefetched_next = next_box[0]
            step_decisions.update(dec_g)
            err_slots.update(err_g)

        for rs in step_rare_slots:
            rare_mask[t, rs] = True

        # 严格在公开动作决策完成后，批量抓取训练期特权输入与在线全 Pass 规则真值。
        valid_slots = sorted(step_decisions)
        priv_by_slot: dict[int, np.ndarray] = {}
        if valid_slots:
            if timing is not None:
                timing.start()
            priv_raw = pool.observe_privileged_for_slots(valid_slots, top_k=3)
            if timing is not None:
                timing.stop("rollout_rust")
            p_offs = priv_raw["offsets"]
            p_cards = priv_raw["cards"]
            for idx, s in enumerate(priv_raw["slot_ids"].tolist()):
                priv_by_slot[int(s)] = p_cards[int(p_offs[idx]) : int(p_offs[idx + 1])].copy()

            if consequence_rows is not None and online_consequence_pool is not None:
                if timing is not None:
                    timing.start()
                lock_cm = consequence_lock if consequence_lock is not None else contextlib.nullcontext()
                with lock_cm:
                    online_consequence_pool.collect(pool, step_decisions, consequence_rows)
                consequence_rows.clear()
                if timing is not None:
                    timing.stop("rollout_consequence")

            if not exploiter_mode and online_ap_pool is not None:
                chain_slots = [s for s in valid_slots if int(step_decisions[s][0].global_row[_CHAIN_DEPTH_COL]) >= 1]
                if chain_slots:
                    if timing is not None:
                        timing.start()
                    ap_raw = pool.all_pass_outcomes_for_slots(chain_slots, 64)
                    if timing is not None:
                        timing.stop("rollout_rust")
                    statuses = ap_raw["status"].tolist()
                    opp_ls = ap_raw["opp_lethal"].tolist()
                    own_ls = ap_raw["own_lethal"].tolist()
                    lost_ls = ap_raw["provably_lost_public"].tolist()
                    swings = ap_raw["score_swing"].tolist()
                    own_sc = ap_raw["own_score"].tolist()
                    opp_sc = ap_raw["opp_score"].tolist()
                    for idx, s in enumerate(chain_slots):
                        rec_s, _, vp_s, _ = step_decisions[s]
                        ap_kwargs = dict(
                            game_id=episodes[s].game_id,
                            obs=lambda r=rec_s, syn=bool(learner_model.config.num_syn_bits): merge_frame_records_to_obs(
                                [r], include_synergy=syn
                            ),
                            status=int(statuses[idx]),
                            opp_lethal=bool(opp_ls[idx]),
                            own_lethal=bool(own_ls[idx]),
                            provably_lost_public=bool(lost_ls[idx]),
                            score_swing=float(swings[idx]),
                            own_score=int(own_sc[idx]),
                            opp_score=int(opp_sc[idx]),
                            v_pub=float(vp_s),
                            policy_version=int(policy_version),
                        )
                        if stage_side_effects:
                            staged_all_pass_items.append(ap_kwargs)
                        else:
                            online_ap_pool.add(**ap_kwargs)

        fallback_rec = next(iter(step_decisions.values()))[0] if step_decisions else None
        if fallback_rec is None:
            raise RuntimeError("all slots failed to produce a valid feat4 observation")

        row_recs: list[FrameRecord] = []
        row_priv: list[np.ndarray] = []
        step_actions: list[tuple[int, list[list[int]]]] = []

        for s in range(num_envs):
            ep = episodes[s]
            if s in step_decisions:
                rec, beh_lp, v_prob, is_crit = step_decisions[s]
                row_recs.append(rec)
                row_priv.append(priv_by_slot.get(s, np.empty((0, 4), dtype=np.uint64)))
                behavior_logp[t, s] = beh_lp
                step_actions.append((s, (rec.step_path if rec.step_path is not None else rec.path_symbols).tolist()))
                if role_scheduler:
                    opp_mgr.record_step_observations(
                        role=ep.role,
                        valid_frames=1,
                        active_response=(s in step_resp_slots),
                    )
                if not exploiter_mode:
                    # 长期蓄水池仅需公开观测字段，提前在入队时剥离路径/掩码负载避免整局持有冗余数组。
                    ep.records.append(
                        compact_public_record(rec) if stage_side_effects or rec.transition_feat is not None else rec
                    )
                    ep.predictions.append(v_prob)
                    ep.critical.append(is_crit)
            else:
                _record_rejected_episode(error_log, ep, "observation", max_forced, error_rules)
                if role_scheduler:
                    opp_mgr.record_rejection(ep.role)
                if rejection_ledger is not None:
                    rejection_ledger.record(
                        reason="observation",
                        role=ep.role,
                        deck_id=_episode_deck_label(ep, deck_ids_list),
                        steps=ep.steps,
                        snapshot_id=ep.snapshot_id,
                    )
                row_recs.append(fallback_rec)
                row_priv.append(np.empty((0, 4), dtype=np.uint64))
                valid_mask[t, s] = False
                policy_mask[t, s] = False
                done[t, s] = True
                error_games += 1

        steps_recs.append(row_recs)
        steps_priv.append(row_priv)

        reset_needed: list[int] = list(err_slots)
        if step_actions:
            if timing is not None:
                timing.start()
            winners, errors, _ = pool.step_resilient_and_fold_forced(step_actions, max_forced=max_forced)
            if timing is not None:
                timing.stop("rollout_rust")
            for (s, _), winner, err in zip(step_actions, winners, errors, strict=True):
                ep = episodes[s]
                ep.steps += 1
                if err is not None:
                    _record_rejected_episode(error_log, ep, str(err), max_forced, error_rules)
                    if role_scheduler:
                        opp_mgr.record_rejection(ep.role)
                    if rejection_ledger is not None:
                        rejection_ledger.record(
                            reason="step_error",
                            role=ep.role,
                            deck_id=_episode_deck_label(ep, deck_ids_list),
                            steps=ep.steps,
                            snapshot_id=ep.snapshot_id,
                        )
                    error_games += 1
                    valid_mask[t, s] = False
                    policy_mask[t, s] = False
                    done[t, s] = True
                    reset_needed.append(s)
                elif winner is not None:
                    done[t, s] = True
                    rewards[t, s] = 1.0 if int(actors[t, s]) == int(winner) else -1.0
                    completed_games += 1
                    if role_scheduler:
                        opp_mgr.record_completion(ep.role)
                    if exploiter_mode:
                        exp_score = float(int(winner) == ep.learner_seat)
                        exp_train_wins += exp_score
                        exp_train_games += 1
                        exp_train_scores.append(exp_score)
                    else:
                        if reservoir is not None and ep.records:
                            outcomes = [1.0 if r.actor == int(winner) else 0.0 for r in ep.records]
                            if stage_side_effects:
                                staged_reservoir_games.append(
                                    (ep.game_id, list(ep.records), outcomes, list(ep.predictions), list(ep.critical))
                                )
                            else:
                                reservoir.add_game(
                                    ep.game_id,
                                    ep.records,
                                    outcomes=outcomes,
                                    predictions=ep.predictions,
                                    critical=ep.critical,
                                )
                        if ep.role == "history":
                            history_games += 1
                            won_f = float(int(winner) == ep.learner_seat)
                            league_results.append((ep.snapshot_id, won_f))
                            league_results_v2.append((ep.game_id, ep.generation, ep.snapshot_id, won_f))
                        elif ep.role == "exploiter":
                            exploiter_games += 1
                            won_f = float(int(winner) == ep.learner_seat)
                            league_results.append((ep.snapshot_id, won_f))
                            league_results_v2.append((ep.game_id, ep.generation, ep.snapshot_id, won_f))
                        elif ep.role in ("parent", "mirror", "legacy"):
                            league_results.append((ep.role, float(int(winner) == ep.learner_seat)))
                    reset_needed.append(s)
                elif ep.steps >= max_game_steps:
                    _record_rejected_episode(error_log, ep, "step_cap", max_forced, error_rules)
                    if role_scheduler:
                        opp_mgr.record_rejection(ep.role)
                    if rejection_ledger is not None:
                        rejection_ledger.record(
                            reason="step_cap",
                            role=ep.role,
                            deck_id=_episode_deck_label(ep, deck_ids_list),
                            steps=ep.steps,
                            snapshot_id=ep.snapshot_id,
                        )
                    cap_games += 1
                    done[t, s] = True
                    rewards[t, s] = 0.0
                    reset_needed.append(s)

        if reset_needed:
            if timing is not None:
                timing.start()
            e_r, d_r = _reset_and_fold_slots(
                pool,
                sorted(set(reset_needed)),
                episodes,
                num_decks=num_decks,
                rng=rng,
                next_game_id=next_game_id,
                league=league,
                opp_mgr=opp_mgr,
                exploiter_mode=exploiter_mode,
                max_forced=max_forced,
                deck_weights=deck_weights,
                league_lock=league_lock,
                rejection_ledger=rejection_ledger,
                deck_ids=deck_ids_list,
                forced_learner_deck_idx=forced_learner_deck_idx,
            )
            if timing is not None:
                timing.stop("rollout_rust")
            error_games += e_r
            completed_games += d_r

    # 采集截断末步的后继状态用于精确双人零和 V-trace bootstrap。
    next_records: list[FrameRecord | None] = [None] * num_envs
    next_priv: list[np.ndarray | None] = [None] * num_envs
    next_actors = np.zeros(num_envs, dtype=np.int64)
    next_valid = (~done[-1]) & valid_mask[-1]
    boot_slots = [s for s in range(num_envs) if bool(next_valid[s])]
    if boot_slots:
        if timing is not None:
            timing.start()
        obs_end = pool.observe()
        if timing is not None:
            timing.stop("rollout_rust")
        obs_slots = obs_end["slot_ids"].tolist()
        dummy_paths = [np.empty((0, 4), dtype=np.uint64)] * len(obs_slots)
        dummy_masks = [(np.empty((0, 4), dtype=np.uint64), np.empty(0, dtype=np.uint64))] * len(obs_slots)
        if timing is not None:
            timing.start()
        end_recs = split_obs_to_frame_records(obs_end, dummy_paths, dummy_masks)
        if timing is not None:
            timing.stop("rollout_split_records")
        rec_by_slot = dict(zip(obs_slots, end_recs, strict=True))
        live_boot = [s for s in boot_slots if s in rec_by_slot]
        priv_end = None
        if live_boot:
            if timing is not None:
                timing.start()
            priv_end = pool.observe_privileged_for_slots(live_boot, top_k=3)
            if timing is not None:
                timing.stop("rollout_rust")
        p_by_slot: dict[int, np.ndarray] = {}
        if priv_end is not None:
            p_offs = priv_end["offsets"]
            p_cards = priv_end["cards"]
            for idx, s in enumerate(priv_end["slot_ids"].tolist()):
                p_by_slot[int(s)] = p_cards[int(p_offs[idx]) : int(p_offs[idx + 1])].copy()
        for s in boot_slots:
            if s in rec_by_slot:
                rec = rec_by_slot[s]
                next_records[s] = rec
                next_priv[s] = p_by_slot.get(s, np.empty((0, 4), dtype=np.uint64))
                next_actors[s] = rec.actor
            else:
                next_valid[s] = False

    rollout = RolloutBatch(
        steps=steps_recs,
        privileged=steps_priv,
        behavior_logp=behavior_logp,
        rewards=rewards,
        done=done,
        actors=actors,
        policy_mask=policy_mask,
        valid_mask=valid_mask,
        next_records=next_records,
        next_privileged=next_priv,
        next_actors=next_actors,
        next_valid=next_valid,
        rare_mask=rare_mask,
        role_ids=role_ids,
    )
    stats: dict[str, Any] = {
        "completed_games": completed_games,
        "error_games": error_games,
        "cap_games": cap_games,
        "history_games": history_games,
        "exploiter_games": exploiter_games,
        "exp_train_wins": exp_train_wins,
        "exp_train_games": exp_train_games,
        "exp_train_scores": exp_train_scores,
        "league_results": league_results,
        "league_results_v2": league_results_v2,
    }
    if stage_side_effects:
        stats["staged_diagnostics"] = eff_diag
        stats["staged_reservoir_games"] = staged_reservoir_games
        stats["staged_all_pass_items"] = staged_all_pass_items
        stats["episode_audit_rows"] = [
            {
                "role": ep.role,
                "deck_id": _episode_deck_label(ep, deck_ids_list),
                "steps": ep.steps,
                "snapshot_id": ep.snapshot_id,
            }
            for ep in episodes
        ]
    if timing is not None and stage_side_effects:
        stats["sampling_timing"] = timing.metrics()
    return rollout, stats


def _save_stage2_checkpoint(
    path: Path,
    *,
    update: int,
    tier: str,
    model: V4Model,
    critic: PrivilegedCritic,
    reg_net: V4Model,
    optimizer: torch.optim.Optimizer,
    exploiter_model: V4Model | None,
    exploiter_critic: PrivilegedCritic | None,
    exploiter_reg_net: V4Model | None,
    exploiter_optimizer: torch.optim.Optimizer | None,
    exploiter_target_net: V4Model | None,
    all_pass_head: AllPassAuxHead | None,
    all_pass_optimizer: torch.optim.Optimizer | None,
    consequence_aux: dict[str, Any] | None,
    league: PFSPLeague | None,
    counters: dict[str, int],
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload: dict[str, Any] = {
        "feat_abi_version": "feat4",
        "tier": tier,
        "model_config": asdict(model.config),
        **metadata,
        "update": update,
        "counters": counters,
        "model": model.state_dict(),
        "critic": critic.state_dict(),
        "reg_net": reg_net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "league": _league_to_dict(league) if league is not None else None,
    }
    if (
        exploiter_model is not None
        and exploiter_critic is not None
        and exploiter_reg_net is not None
        and exploiter_optimizer is not None
    ):
        payload["exploiter"] = {
            "model": exploiter_model.state_dict(),
            "critic": exploiter_critic.state_dict(),
            "reg_net": exploiter_reg_net.state_dict(),
            "optimizer": exploiter_optimizer.state_dict(),
        }
        if exploiter_target_net is not None:
            payload["exploiter"]["target_net"] = exploiter_target_net.state_dict()
    if all_pass_head is not None and all_pass_optimizer is not None:
        payload["all_pass_aux"] = {
            "head": all_pass_head.state_dict(),
            "optimizer": all_pass_optimizer.state_dict(),
        }
    if consequence_aux is not None:
        payload["consequence_aux"] = consequence_aux
    torch.save(payload, tmp)
    os.replace(tmp, path)


def parse_args() -> argparse.Namespace:
    """解析 Stage 2 V4 生产级 R-NaD + PFSP 训练参数"""
    cli = argparse.ArgumentParser(description="Stage 2 V4 多卡非对称 R-NaD + PFSP League 自博弈训练")
    cli.add_argument("--out-dir", type=Path, required=True)
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--decks", type=Path, default=ROOT / "decks/reference/tournament")
    cli.add_argument("--embeddings", type=Path, help="BGE-M3 外置卡文 .safetensors 路径")
    cli.add_argument("--tier", choices=("auto", "tiny", "s2", "base", "large"), default="base")
    cli.add_argument("--init-checkpoint", type=Path, help="Stage 1 BC 或蒸馏起点（.pt 或 .safetensors）")
    cli.add_argument(
        "--deck-weights",
        action="append",
        help="可选构筑抽样权重（如 30=3.0 或 manila-kennen=3.0，支持重复传入或逗号分隔）",
    )
    cli.add_argument(
        "--max-specialist-share",
        type=float,
        default=0.30,
        help="上权构筑合计座位抽样占比封顶上限（默认 0.30）",
    )
    cli.add_argument("--reset-priv-critic", action="store_true", help="初始化特权 Critic 并执行预热")
    cli.add_argument("--critic-warmup-updates", type=int, default=80)
    cli.add_argument("--resume", type=Path, help="Stage 2 完整断点 latest.pt")
    cli.add_argument("--v5-stage", help="显式从完整断点进入指定实验阶段。同名恢复保留爬坡进度")
    cli.add_argument("--relay-ramp-steps", type=int, default=0, help="从父断点学习率线性过渡到 --lr 的步数")
    cli.add_argument("--consequence-head-only", type=int, default=0, help="仅阻断后果损失回传主干的步数")
    cli.add_argument("--consequence-ramp", type=int, default=0, help="后果主干梯度由零开放到目标值的步数")
    cli.add_argument("--num-envs", type=int, default=64, help="每卡并发环境槽位数")
    cli.add_argument("--unroll-steps", type=int, default=16)
    cli.add_argument("--learner-chunk-steps", type=int, default=4)
    cli.add_argument(
        "--keep-k-chunks",
        type=int,
        default=0,
        help="Phase 1 主网单遍保留计算图的分块数（0 关闭保持双遍，>0 保留前 k 块，-1 保留全部块）",
    )
    cli.add_argument("--total-updates", type=int, default=40000)
    cli.add_argument(
        "--max-wall-seconds",
        type=float,
        default=0.0,
        help="本轮运行的最大墙钟秒数上限（>0 时在步尾全 rank 同步落盘退出，用于等 GPUh 分段对照）",
    )
    cli.add_argument("--lr", type=float, default=1.5e-4)
    cli.add_argument("--weight-decay", type=float, default=1e-4)
    cli.add_argument("--warmup-frac", type=float, default=0.03)
    cli.add_argument("--min-lr-ratio", type=float, default=0.1)
    cli.add_argument("--rnad-eta", type=float, default=0.20)
    cli.add_argument("--policy-mode", choices=("vtrace_pg", "neurd"), default="vtrace_pg")
    cli.add_argument("--neurd-p-min", type=float, default=0.05)
    cli.add_argument("--log-ratio-clip", type=float, default=5.0, help="R-NaD 对数概率比对称截断上限（0 表示关闭）")
    cli.add_argument("--vtrace-value-clip", type=float, default=1.5, help="特权 V-trace 目标价值截断上限（0 表示关闭）")
    cli.add_argument("--adv-clip", type=float, default=2.0, help="vtrace_pg 策略优势对称截断上限（0 表示关闭）")
    cli.add_argument(
        "--neg-prob-floor",
        type=float,
        default=0.01,
        help="vtrace_pg 负优势逐步平滑概率下界，防止极低概率动作被无限压低导致 logit 饱和（0 表示关闭）",
    )
    cli.add_argument(
        "--policy-card-id-dropout",
        action="store_true",
        help="是否在 Phase 2 保留 card_id_dropout（默认关闭以与采集及 Phase 1 分布一致）",
    )
    cli.add_argument("--entropy-coef", type=float, default=0.0, help="逐步策略熵正则系数，防止低熵塌缩与 Logit 膨胀")
    cli.add_argument("--bc-kl-wean-frac", type=float, default=0.05)
    cli.add_argument("--bc-kl-weight", type=float, default=0.05)
    cli.add_argument("--reg-update-interval", type=int, default=100)
    cli.add_argument(
        "--reg-sync-max-kl",
        type=float,
        default=0.25,
        help="允许覆盖 reg_net 的最大 kl_to_reg 门控，超限时保留健康锚点（0 表示不门控）",
    )
    cli.add_argument(
        "--reg-sync-max-z-loss",
        type=float,
        default=10.0,
        help="允许覆盖 reg_net 的最大 z_loss 门控，超限时保留健康锚点（0 表示不门控）",
    )
    cli.add_argument("--snapshot-interval", type=int, default=250)
    cli.add_argument("--checkpoint-interval", type=int, default=250)
    cli.add_argument(
        "--archive-checkpoint-interval",
        type=int,
        default=0,
        help="额外归档不可覆写完整断点 checkpoints/ckpt_uXXXXXX.pt 的间隔步数（0 表示关闭）",
    )
    cli.add_argument("--log-interval", type=int, default=20)
    cli.add_argument("--temperature", type=float, default=1.0)
    cli.add_argument("--epsilon-chain", type=float, default=0.15)
    cli.add_argument(
        "--proposal-mode",
        choices=("uniform", "hierarchical", "response"),
        default="uniform",
        help="uniform 叶均匀，hierarchical 家族均匀，response 仅在有 Pass 时按主动响应家族探索",
    )
    add_rule_arguments(cli, search=False)
    cli.add_argument("--use-deck-summary", action="store_true", help="注入双方可见的剩余构筑摘要")
    cli.add_argument("--own-deck-only", action="store_true", help="仅向己方节点注入构筑摘要")
    cli.add_argument("--deck-gate-lr-mult", type=float, default=1.0, help="构筑门学习率相对主干的倍率")
    cli.add_argument("--enable-transition", action="store_true", help="启用 trans28.v1 公开摘要和全路径重排回放")
    cli.add_argument("--reranker-lr-mult", type=float, default=3.0, help="新重排头预热期相对主干的学习率倍率")
    cli.add_argument("--reranker-warmup-updates", type=int, default=100, help="自挂载起保留倍率的策略更新数")
    cli.add_argument("--reranker-detach-z-updates", type=int, default=50, help="自挂载起隔离 STOP 表征的策略更新数")
    cli.add_argument("--enable-synergy", action="store_true", help="启用 feat4.1 公开动态协同矩阵与 5 维实体聚合标量")
    cli.add_argument("--synergy-sidecar", type=Path, help="与 --pack 严格绑定的 TCGSYN01 .synergy.bin 文件路径")
    cli.add_argument(
        "--synergy-permute-seed", type=int, default=None, help="E3 对照臂：对协同图卡位施加同构随机置换种子"
    )
    cli.add_argument("--syn-lr-mult", type=float, default=3.0, help="新协同偏置与 FiLM 预热期相对主干的学习率倍率")
    cli.add_argument("--syn-warmup-updates", type=int, default=100, help="自挂载起保留协同模块学习率倍率的策略更新数")
    cli.add_argument("--online-consequence", action="store_true", help="从本轮公开选择采集确定性后果监督")
    cli.add_argument("--consequence-aux-weight", type=float, default=0.0)
    cli.add_argument("--consequence-batch", type=int, default=16)
    cli.add_argument("--consequence-interval", type=int, default=2)
    cli.add_argument("--consequence-capacity", type=int, default=1024, help="每个后果桶的容量")
    cli.add_argument("--consequence-min-ready", type=int, default=64)
    cli.add_argument("--consequence-sample-prob", type=float, default=0.15)
    cli.add_argument("--consequence-max-per-step", type=int, default=8)
    cli.add_argument("--consequence-neutral-keep", type=float, default=0.15)
    cli.add_argument("--consequence-lr-mult", type=float, default=1.0)
    cli.add_argument("--chain-supervision-dir", type=Path, help="V4.5 全 Pass 清栈结算与配对分叉监督目录")
    cli.add_argument(
        "--online-all-pass",
        action="store_true",
        help="在自博弈 rollout 中实时采集纯规则全 Pass 清栈结果并维护五桶 FIFO 滚动监督池（零弱老师、零过拟合）",
    )
    cli.add_argument("--online-all-pass-capacity", type=int, default=2048, help="在线全 Pass 滚动池单桶 FIFO 容量")
    cli.add_argument("--online-all-pass-neutral-keep", type=float, default=0.10, help="无分清栈负例入池降采样率")
    cli.add_argument("--online-all-pass-min-ready", type=int, default=16, help="在线全 Pass 池启抽最低样本数")
    cli.add_argument("--all-pass-aux-weight", type=float, default=0.0, help="全 Pass 结算辅助头权重（0 表示关闭）")
    cli.add_argument(
        "--drop-all-pass-aux",
        action="store_true",
        help="续训时丢弃旧断点的全 Pass 辅助头、优化器和在线池，保留普通公开价值监督",
    )
    cli.add_argument("--all-pass-batch", type=int, default=32)
    cli.add_argument("--all-pass-interval", type=int, default=4)
    cli.add_argument("--provably-lost-pub-weight", type=float, default=0.5)
    cli.add_argument("--fork-rank-weight", type=float, default=0.0, help="链响应配对分叉排序损失权重（0 表示关闭）")
    cli.add_argument("--fork-rank-batch", type=int, default=16)
    cli.add_argument("--fork-rank-interval", type=int, default=4)
    cli.add_argument("--value-batch", type=int, default=128)
    cli.add_argument("--reservoir-capacity", type=int, default=2048)
    cli.add_argument("--reservoir-tau", type=float, default=0.35)
    cli.add_argument(
        "--reservoir-eviction",
        choices=("reservoir", "fifo"),
        default="reservoir",
        help="蓄水池淘汰策略：reservoir 为 Algorithm R，fifo 为近期滚动环形窗口",
    )
    cli.add_argument(
        "--pub-value-mode",
        choices=("reservoir", "onpolicy_vtrace", "hybrid"),
        default="reservoir",
        help="公开价值监督方式：reservoir 仅蓄水池，onpolicy_vtrace 同流无偏 V-trace，hybrid 两者混合",
    )
    cli.add_argument("--pub-vtrace-weight", type=float, default=0.5)
    cli.add_argument("--pub-value-weight", type=float, default=1.0)
    cli.add_argument("--pub-value-smoothing", type=float, default=0.0)
    cli.add_argument("--pub-value-interval", type=int, default=1)
    league_grp = cli.add_mutually_exclusive_group()
    league_grp.add_argument("--enable-league", dest="enable_league", action="store_true", default=True)
    league_grp.add_argument("--disable-league", dest="enable_league", action="store_false")
    cli.add_argument("--reset-league", action="store_true", help="续训时清空历史对手，只从本臂起点快照建立联赛")
    cli.add_argument(
        "--reset-exploiters",
        action="store_true",
        help="续训时仅清空旧非固定克星快照（保留历史主线快照与外部锚点）",
    )
    cli.add_argument("--self-play-prob", type=float, default=None, help="覆写 PFSP 自博弈角色概率（缺省 0.50）")
    cli.add_argument("--history-prob", type=float, default=None, help="覆写 PFSP 历史主线角色概率（缺省 0.35）")
    cli.add_argument("--exploiter-prob", type=float, default=None, help="覆写 PFSP 克星/强对手角色概率（缺省 0.15）")
    cli.add_argument(
        "--exploiter-eviction",
        choices=("fifo", "strength"),
        default="fifo",
        help="冻结克星池满容淘汰策略：fifo 先进先出，strength 优先淘汰主网胜率最高者",
    )
    cli.add_argument(
        "--exploiter-hole-patch-prob",
        type=float,
        default=0.0,
        help="新毕业克星的补洞保底对局占比（如 0.10，主网胜率回升至 >=0.5 自动退出保底）",
    )
    cli.add_argument(
        "--external-anchor",
        action="append",
        help="注册不可淘汰的外部固定锚点 [<id>=]<path>[@<sha256>]（可重复传入）",
    )
    cli.add_argument(
        "--external-exploiter-dir",
        type=Path,
        default=None,
        help="监听独立克星 GPU 毕业落盘 *.meta.json 的共享目录（自动热加载入池）",
    )
    cli.add_argument(
        "--external-exploiter-poll-interval",
        type=int,
        default=20,
        help="轮询 --external-exploiter-dir 的主网更新间隔",
    )
    cli.add_argument("--exploiter-update-ratio", type=float, default=0.10)
    cli.add_argument("--exploiter-reset-interval", type=int, default=250)
    cli.add_argument("--exploiter-start-update", type=int, default=0, help="延迟至指定全局更新步后才启用在线 Exploiter")
    cli.add_argument(
        "--exploiter-freeze-target",
        action="store_true",
        help="锁定每个 Exploiter 周期开始时的主战体为静止靶，避免追逐高速移动靶",
    )
    cli.add_argument(
        "--exploiter-eta",
        type=float,
        default=None,
        help="在线克星独立 KL 系数（缺省沿用 --rnad-eta；Nemesis P0 推荐 0.01 配 --exploiter-fixed-anchor）",
    )
    cli.add_argument(
        "--exploiter-lr",
        type=float,
        default=None,
        help="在线克星独立学习率（缺省沿用主网 lr；Nemesis P0 推荐主网的 3-5 倍）",
    )
    cli.add_argument(
        "--exploiter-fixed-anchor",
        action="store_true",
        help="克星周期内不随自身同步 exploiter_reg_net，始终锁定于初始化锚点 pi_init",
    )
    cli.add_argument(
        "--exploiter-entropy-coef",
        type=float,
        default=None,
        help="在线克星独立熵正则初值（缺省沿用 --entropy-coef）",
    )
    cli.add_argument(
        "--exploiter-entropy-decay-frac",
        type=float,
        default=0.0,
        help="在线克星熵正则线性衰减至 0 所占周期步数比例（Nemesis P0 推荐 0.20）",
    )
    cli.add_argument(
        "--exploiter-quality-gate",
        action="store_true",
        help="启用克星按质量毕业门禁（滑动窗口达标提前毕业；到上限未 LB95>0.5 则丢弃）",
    )
    cli.add_argument("--exploiter-min-eval-games", type=int, default=1024, help="质量门禁滑动窗口对局数")
    cli.add_argument("--exploiter-grad-winrate", type=float, default=0.58, help="质量门禁提前毕业胜率阈值")
    cli.add_argument(
        "--exploiter-alt-init-milestone",
        action="store_true",
        help="克星奇数周期改从历史主线里程碑快照初始化以提升风格多样性",
    )
    cli.add_argument("--active-history-opponents", type=int, default=2)
    cli.add_argument("--active-exploiter-opponents", type=int, default=1)
    cli.add_argument("--active-opponent-refresh-games", type=int, default=8)
    cli.add_argument("--snapshot-gpu-cache", type=int, default=4, help="每卡驻留的联赛推理快照数")
    cli.add_argument("--z-loss-weight", type=float, default=1e-4)
    cli.add_argument("--logit-l2-weight", type=float, default=1e-4)
    cli.add_argument("--grad-clip", type=float, default=1.0)
    cli.add_argument("--limit", type=int, default=4096)
    cli.add_argument("--beam-width", type=int, default=32)
    cli.add_argument("--max-game-steps", type=int, default=1024)
    cli.add_argument("--max-forced", type=int, default=64)
    cli.add_argument("--bf16", action="store_true")
    cli.add_argument("--compile", action="store_true", help="兼容旧用法，等价于 --compile-scope learner")
    cli.add_argument("--compile-scope", choices=("none", "encoder", "learner", "all"), help="主策略编译范围")
    cli.add_argument("--profile-timing", action="store_true", help="同步记录每步分段墙钟和显存峰值")
    cli.add_argument(
        "--async-dual-stream",
        action="store_true",
        help="启用每卡单进程双流同构执行器（Sampling Stream + Training Stream + 本地 HBM 双缓冲 + 6 条 P0 护栏）",
    )
    cli.add_argument(
        "--async-max-lag",
        type=int,
        choices=(0, 1),
        default=0,
        help="双流异步版本信用滞后硬上限（硬锁 0 或 1；设为 1 时自动启用 --async-dual-stream）",
    )
    cli.add_argument(
        "--denominator-mode",
        choices=("per_rank_equal", "compat_3shard", "global_token_mean"),
        default="per_rank_equal",
        help="分布式损失分母显式治理模式（P0-1）",
    )
    cli.add_argument("--logical-shards", type=int, default=3, help="compat_3shard 模式下的基准逻辑分片数")
    cli.add_argument(
        "--role-deficit-scheduler",
        action="store_true",
        help="启用按原子换席对偿还角色开局欠额的 RoleDeficitScheduler（双流模式下默认自动启用）",
    )
    cli.add_argument(
        "--pipe0-prefetch",
        action="store_true",
        help="启用同帧下一策略组 CPU 观察分桶预取重叠（pipe0）",
    )
    cli.add_argument(
        "--threaded-prefetch",
        action="store_true",
        help="启用 pipe0，在当前组推理前由单个后台线程开始下一组 CPU 观测和分桶",
    )
    cli.add_argument(
        "--cpu-affinity-per-rank",
        type=str,
        default=None,
        help="按 local_rank 硬绑物理核组（如 '4-12;13-21'）",
    )
    cli.add_argument(
        "--min-learner-chain-ess",
        type=float,
        default=0.90,
        help="Learner 端全局链窗口 w=pi_now/mu 有效样本比例告警红线（P0-3）",
    )
    cli.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    cli.add_argument("--seed", type=int, default=20261210)
    args = cli.parse_args()
    if args.drop_all_pass_aux and (args.online_all_pass or args.all_pass_aux_weight > 0 or args.v5_stage is not None):
        cli.error("--drop-all-pass-aux conflicts with --online-all-pass, positive --all-pass-aux-weight or --v5-stage")
    if args.threaded_prefetch:
        if args.profile_timing:
            cli.error("--threaded-prefetch cannot share the synchronous --profile-timing timer across threads")
        args.pipe0_prefetch = True
    if args.async_max_lag == 1:
        args.async_dual_stream = True
    if args.async_dual_stream:
        args.role_deficit_scheduler = True
    if args.logical_shards < 1:
        cli.error("--logical-shards must be positive")
    if not math.isfinite(args.min_learner_chain_ess) or not 0.0 <= args.min_learner_chain_ess <= 1.0:
        cli.error("--min-learner-chain-ess must be in [0, 1]")
    if args.v5_stage is not None and (not args.v5_stage.strip() or not args.resume or args.init_checkpoint):
        cli.error("--v5-stage requires a nonempty name and --resume only")
    if args.own_deck_only and not args.use_deck_summary:
        cli.error("--own-deck-only requires --use-deck-summary")
    prob_args = (args.self_play_prob, args.history_prob, args.exploiter_prob)
    if any(p is not None for p in prob_args):
        if any(p is None for p in prob_args):
            cli.error("--self-play-prob, --history-prob and --exploiter-prob must be supplied together")
        assert args.self_play_prob is not None and args.history_prob is not None and args.exploiter_prob is not None
        if any(p < 0.0 or p > 1.0 for p in prob_args) or not math.isclose(
            args.self_play_prob + args.history_prob + args.exploiter_prob, 1.0, abs_tol=1e-6
        ):
            cli.error("league role probabilities must lie in [0, 1] and sum to 1.0")
    if not 0.0 <= args.exploiter_hole_patch_prob <= 1.0:
        cli.error("--exploiter-hole-patch-prob must lie in [0, 1]")
    if args.active_exploiter_opponents < 1 or args.external_exploiter_poll_interval < 1:
        cli.error("--active-exploiter-opponents and --external-exploiter-poll-interval must be positive")
    if args.exploiter_eta is not None and args.exploiter_eta < 0.0:
        cli.error("--exploiter-eta must be nonnegative")
    if args.exploiter_lr is not None and args.exploiter_lr <= 0.0:
        cli.error("--exploiter-lr must be positive")
    if not 0.0 <= args.exploiter_entropy_decay_frac <= 1.0:
        cli.error("--exploiter-entropy-decay-frac must lie in [0, 1]")
    if not math.isfinite(args.reranker_lr_mult) or args.reranker_lr_mult <= 0:
        cli.error("--reranker-lr-mult must be finite and positive")
    if min(args.reranker_warmup_updates, args.reranker_detach_z_updates) < 0:
        cli.error("reranker warmup and detach updates must be nonnegative")
    if not math.isfinite(args.syn_lr_mult) or args.syn_lr_mult <= 0:
        cli.error("--syn-lr-mult must be finite and positive")
    if args.syn_warmup_updates < 0:
        cli.error("--syn-warmup-updates must be nonnegative")
    if not args.enable_synergy and (args.synergy_sidecar is not None or args.synergy_permute_seed is not None):
        cli.error("--synergy-sidecar and --synergy-permute-seed require --enable-synergy")
    if args.enable_synergy and args.synergy_sidecar is None:
        cli.error("--enable-synergy requires --synergy-sidecar")
    ramps = (args.relay_ramp_steps, args.consequence_head_only, args.consequence_ramp)
    if min(ramps) < 0 or (not args.v5_stage and any(ramps)):
        cli.error("relay ramps require a named V5 stage and nonnegative steps")
    if args.v5_stage and (not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.epsilon_chain < 1):
        cli.error("invalid V5 learning rate or chain exploration")
    if args.v5_stage and args.fork_rank_weight > 0 and not args.chain_supervision_dir:
        cli.error("ranking requires --chain-supervision-dir")
    if (
        min(
            args.num_envs,
            args.unroll_steps,
            args.learner_chunk_steps,
            args.total_updates,
            args.reg_update_interval,
            args.snapshot_interval,
            args.checkpoint_interval,
            args.log_interval,
            args.value_batch,
            args.reservoir_capacity,
            args.exploiter_reset_interval,
            args.active_opponent_refresh_games,
            args.snapshot_gpu_cache,
            args.pub_value_interval,
            args.all_pass_batch,
            args.all_pass_interval,
            args.online_all_pass_capacity,
            args.online_all_pass_min_ready,
            args.consequence_batch,
            args.consequence_interval,
            args.consequence_capacity,
            args.consequence_min_ready,
            args.consequence_max_per_step,
            args.fork_rank_batch,
            args.fork_rank_interval,
        )
        < 1
    ):
        cli.error("environment, step, interval and capacity arguments must be positive")
    if not 0.0 <= args.online_all_pass_neutral_keep <= 1.0:
        cli.error("online-all-pass-neutral-keep must be in [0, 1]")
    if not 0 <= args.consequence_sample_prob <= 1 or not 0 <= args.consequence_neutral_keep <= 1:
        cli.error("consequence-sample-prob and consequence-neutral-keep must be in [0, 1]")
    if not math.isfinite(args.consequence_aux_weight) or args.consequence_aux_weight < 0:
        cli.error("consequence-aux-weight must be finite and nonnegative")
    if any(not math.isfinite(m) or m <= 0 for m in (args.consequence_lr_mult, args.deck_gate_lr_mult)):
        cli.error("consequence and deck gate LR multipliers must be finite and positive")
    if args.consequence_aux_weight > 0 and not args.online_consequence:
        cli.error("--consequence-aux-weight requires --online-consequence")
    if args.online_consequence and args.consequence_min_ready > 4 * args.consequence_capacity:
        cli.error("consequence-min-ready exceeds total FIFO capacity")
    if args.exploiter_start_update < 0:
        cli.error("exploiter-start-update must be nonnegative")
    if args.archive_checkpoint_interval < 0:
        cli.error("archive-checkpoint-interval must be nonnegative")
    if any(
        not math.isfinite(v) or v < 0.0
        for v in (
            args.log_ratio_clip,
            args.vtrace_value_clip,
            args.adv_clip,
            args.entropy_coef,
            args.reg_sync_max_kl,
            args.reg_sync_max_z_loss,
        )
    ):
        cli.error("R-NaD guardrail, entropy and reg-sync gate arguments must be nonnegative and finite")
    if not math.isfinite(args.neg_prob_floor) or not 0.0 <= args.neg_prob_floor < 1.0:
        cli.error("neg-prob-floor must be finite and in [0, 1)")
    if not 0.0 <= args.exploiter_update_ratio <= 0.5:
        cli.error("exploiter-update-ratio must be in [0, 0.5]")
    if (
        not math.isfinite(args.all_pass_aux_weight)
        or args.all_pass_aux_weight < 0.0
        or not math.isfinite(args.fork_rank_weight)
        or args.fork_rank_weight < 0.0
        or not math.isfinite(args.provably_lost_pub_weight)
        or args.provably_lost_pub_weight < 0.0
    ):
        cli.error("chain supervision weights must be nonnegative and finite")
    if not math.isfinite(args.pub_vtrace_weight) or args.pub_vtrace_weight < 0.0:
        cli.error("pub-vtrace-weight must be nonnegative and finite")
    if not math.isfinite(args.pub_value_weight) or args.pub_value_weight < 0.0:
        cli.error("pub-value-weight must be nonnegative and finite")
    if not 0.0 <= args.pub_value_smoothing <= 1.0:
        cli.error("pub-value-smoothing must be in [0, 1]")
    if args.compile_scope is None:
        args.compile_scope = "learner" if args.compile else "none"
    if args.tier == "auto" and args.init_checkpoint is None and args.resume is None:
        cli.error("--tier auto requires --init-checkpoint or --resume")
    if not math.isfinite(args.max_specialist_share) or not 0.0 < args.max_specialist_share <= 1.0:
        cli.error("--max-specialist-share must be in (0, 1]")
    if not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds < 0.0:
        cli.error("--max-wall-seconds must be finite and nonnegative")
    return args


def _should_sync_reg_net(
    metrics: dict[str, float],
    *,
    max_kl: float,
    max_z_loss: float,
    device: torch.device,
    world_size: int,
) -> bool:
    """在所有 rank 一致判定当前策略是否健康，异常飙升时阻止覆盖 `reg_net` 锚点"""
    blocked = int(
        (max_kl > 0.0 and metrics["kl_to_reg"] > max_kl) or (max_z_loss > 0.0 and metrics["z_loss"] > max_z_loss)
    )
    if world_size > 1:
        flag = torch.tensor([blocked], dtype=torch.int64, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        blocked = int(flag.item())
    return blocked == 0


def _load_init_weights(path: Path, model: V4Model, metadata: dict[str, str]) -> None:
    if path.suffix == ".safetensors":
        load_v4_inference_safetensors(path, model, **metadata)
        return
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("feat_abi_version") != "feat4" or ckpt.get("card_ids_sha256") != metadata["card_ids_sha256"]:
        raise ValueError("init checkpoint ABI or card_ids_sha256 mismatch")
    state = ckpt["model"]
    if model.config.transition_dim and not ckpt["model_config"].get("transition_dim"):
        state = _with_reranker(state, model)
    if model.config.num_syn_bits and not ckpt["model_config"].get("num_syn_bits"):
        state = _with_synergy(state, model)
    if model.config.use_deck_summary and not ckpt.get("model_config", {}).get("use_deck_summary", False):
        if "encoder.deck_gate" in state:
            raise ValueError("init checkpoint deck gate contradicts model_config")
        state = {**state, "encoder.deck_gate": torch.zeros_like(model.encoder.deck_gate)}
    model.load_state_dict(state)


def _synergy_param_list(model: V4Model) -> list[torch.nn.Parameter]:
    if not model.config.num_syn_bits:
        return []
    params = [layer.syn_bias.weight for layer in model.encoder.layers if layer.syn_bias is not None]
    if model.encoder.tokens.syn_film is not None:
        params.append(model.encoder.tokens.syn_film.weight)
    return params


def _learner_optimizer(
    model: V4Model, critic: PrivilegedCritic, args: argparse.Namespace, device: torch.device
) -> torch.optim.AdamW:
    # 原训练配置保留单组和旧参数顺序，使已有 AdamW 动量仍按原索引恢复。
    params = [*model.parameters(), *critic.parameters()]
    reranker = model.decoder.reranker
    reranker_params = list(reranker.parameters()) if reranker is not None else []
    synergy_params = _synergy_param_list(model)
    if reranker_params or synergy_params:
        excluded = {id(p) for p in (*reranker_params, *synergy_params)}
        params = [p for p in params if id(p) not in excluded]
    groups = [{"params": params}]
    if model.config.use_deck_summary:
        gate = model.encoder.deck_gate
        groups = [
            {"params": [p for p in params if p is not gate]},
            {"params": [gate], "name": "deck_gate", "lr": args.lr * args.deck_gate_lr_mult},
        ]
    if reranker_params:
        groups.append({"params": reranker_params, "name": "reranker", "lr": args.lr * args.reranker_lr_mult})
    if synergy_params:
        groups.append({"params": synergy_params, "name": "synergy", "lr": args.lr * args.syn_lr_mult})
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay, fused=device.type == "cuda")


def _schedule_learner(
    optimizer: torch.optim.Optimizer,
    lr: float,
    gate_multiplier: float,
    reranker_multiplier: float = 1.0,
    synergy_multiplier: float = 1.0,
) -> None:
    multipliers = {"deck_gate": gate_multiplier, "reranker": reranker_multiplier, "synergy": synergy_multiplier}
    for group in optimizer.param_groups:
        group["lr"] = lr * multipliers.get(group.get("name"), 1.0)


def _with_reranker(state: dict[str, torch.Tensor], model: V4Model) -> dict[str, torch.Tensor]:
    # 同一份新参数用于主网、参考网和利用者。除白名单外，load_state_dict 仍严格核对所有旧键。
    prefix = "decoder.reranker."
    if any(k.startswith(prefix) for k in state):
        raise ValueError("legacy checkpoint contains undeclared reranker parameters")
    head = model.decoder.reranker
    if head is None or torch.count_nonzero(head.out.weight):
        raise ValueError("transition warm start requires an exactly zero output projection")
    return {**state, **{prefix + k: v for k, v in head.state_dict().items()}}


def _with_synergy(state: dict[str, torch.Tensor], model: V4Model) -> dict[str, torch.Tensor]:
    syn_dict: dict[str, torch.Tensor] = {
        f"encoder.layers.{i}.syn_bias.weight": layer.syn_bias.weight.detach().clone()
        for i, layer in enumerate(model.encoder.layers)
        if layer.syn_bias is not None
    }
    if model.encoder.tokens.syn_film is not None:
        syn_dict["encoder.tokens.syn_film.weight"] = model.encoder.tokens.syn_film.weight.detach().clone()
    if not syn_dict or any(k in state for k in syn_dict):
        raise ValueError("legacy checkpoint contains undeclared synergy parameters")
    if any(torch.count_nonzero(v) for v in syn_dict.values()):
        raise ValueError("synergy warm start requires strictly zero-initialized syn_bias and syn_film")
    return {**state, **syn_dict}


def _append_optimizer_group(saved: dict[str, Any], opt: torch.optim.AdamW, group_name: str) -> None:
    old = saved["param_groups"]
    if any(g.get("name") == group_name for g in old):
        raise ValueError(f"optimizer already contains {group_name} parameter group")
    new = opt.state_dict()["param_groups"]
    matches = [idx for idx, g in enumerate(new[: len(old) + 1]) if g.get("name") == group_name]
    if len(matches) != 1:
        raise ValueError(f"unexpected optimizer groups for {group_name} warm start")
    insert_idx = matches[0]
    target_existing = [*new[:insert_idx], *new[insert_idx + 1 : len(old) + 1]]
    actual_existing = [*opt.param_groups[:insert_idx], *opt.param_groups[insert_idx + 1 : len(old) + 1]]
    if len(target_existing) != len(old):
        raise ValueError(f"unexpected optimizer group count for {group_name} warm start")

    existing_old_ids: set[int] = set()
    id_remap: dict[int, int] = {}
    updated_old: list[dict[str, Any]] = []
    for source, target, actual in zip(old, target_existing, actual_existing, strict=True):
        if source.get("name") != target.get("name") or len(source["params"]) != len(target["params"]):
            raise ValueError("optimizer parameter order mismatch")
        existing_old_ids.update(source["params"])
        for old_i, new_i, param in zip(source["params"], target["params"], actual["params"], strict=True):
            id_remap[old_i] = new_i
            moments = saved["state"].get(old_i, {})
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key in moments and moments[key].shape != param.shape:
                    raise ValueError(f"optimizer moment shape mismatch at {old_i}")
        updated_old.append({**source, "params": list(target["params"])})
    if set(saved["state"]) - existing_old_ids:
        raise ValueError(f"unexpected optimizer state for {group_name} warm start")
    saved["state"] = {id_remap[old_i]: moments for old_i, moments in saved["state"].items()}
    saved["param_groups"] = [*updated_old[:insert_idx], new[insert_idx], *updated_old[insert_idx:]]


def _upgrade_transition(
    ckpt: dict[str, Any],
    model: V4Model,
    optimizer: torch.optim.AdamW,
    exploiter_optimizer: torch.optim.AdamW | None,
) -> None:
    # 旧参数仍按原组和原次序保存，新增组必须紧接已有组之后且尚无任何动量。
    for state, opt in ((ckpt, optimizer), (ckpt.get("exploiter"), exploiter_optimizer)):
        if state is None or opt is None:
            continue
        for key in ("model", "reg_net", "target_net"):
            if key in state:
                state[key] = _with_reranker(state[key], model)
        _append_optimizer_group(state["optimizer"], opt, "reranker")


def _upgrade_synergy(
    ckpt: dict[str, Any],
    model: V4Model,
    optimizer: torch.optim.AdamW,
    exploiter_optimizer: torch.optim.AdamW | None,
) -> None:
    for state, opt in ((ckpt, optimizer), (ckpt.get("exploiter"), exploiter_optimizer)):
        if state is None or opt is None:
            continue
        for key in ("model", "reg_net", "target_net"):
            if key in state:
                state[key] = _with_synergy(state[key], model)
        _append_optimizer_group(state["optimizer"], opt, "synergy")


def _consequence_state(
    pool: OnlineConsequencePool, head: ConsequenceHead, optimizer: torch.optim.Optimizer, world_size: int
) -> dict[str, Any]:
    # 在线样本与在途自博弈一样需要重新采鲜，只保存每个 rank 的统计和私有采样随机流。
    pools = [pool.state_dict()]
    if world_size > 1:
        states = [None] * world_size
        dist.all_gather_object(states, pools[0])
        pools = states
    return {"head": head.state_dict(), "optimizer": optimizer.state_dict(), "pools": pools}


def _check_resume_assets(ckpt: dict[str, Any], metadata: dict[str, str], pack_sha256: str) -> None:
    # V6 生产包与 Phase I OOD 包的有序卡号相同，不能据此认定池内观测可复用。
    # 旧版常规断点未记录规则包指纹，仍须由启动方对照资产锁核验。
    if ckpt.get("feat_abi_version") != "feat4":
        raise ValueError("resume checkpoint ABI mismatch")
    for name, digest in metadata.items():
        if ckpt.get(name) != digest:
            raise ValueError(f"resume checkpoint {name} mismatch")
    if "pack_sha256" in ckpt and ckpt["pack_sha256"] != pack_sha256:
        raise ValueError("resume checkpoint pack_sha256 mismatch")


def _gather_rank_pools(
    reservoir: ValueReservoir,
    online_ap_pool: OnlineAllPassPool | None,
    *,
    update: int,
    rank: int,
    world_size: int,
    group: dist.ProcessGroup | None,
) -> list[bytes] | None:
    # 样本含大量零填充的 NumPy 观测，逐 rank 流式压缩后只在 CPU 汇总到主进程。
    # 只在采样流排空后调用，连同蓄水替换随机流、FIFO 游标与同局去重状态一起冻结。
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", compresslevel=1, mtime=0) as stream:
        pickle.dump((rank, update, reservoir, online_ap_pool), stream, protocol=5)
    if world_size == 1:
        return [buffer.getvalue()]
    shards = [b""] * world_size if rank == 0 else None
    dist.gather_object(buffer.getvalue(), shards, dst=0, group=group)
    return shards


def _restore_rank_pools(
    ckpt: dict[str, Any],
    rank: int,
    reservoir: ValueReservoir,
    online_ap_pool: OnlineAllPassPool | None,
) -> tuple[ValueReservoir, OnlineAllPassPool | None]:
    # 缩容只接管同号分片，避免将退出 rank 的样本重复计权。扩容新增 rank 从空池起步。
    if "rank_pools" not in ckpt:
        if rank == 0:
            print("[V4-Stage2] legacy checkpoint without rank_pools, starting with empty pools", flush=True)
        return reservoir, online_ap_pool
    shards = ckpt["rank_pools"]
    if not shards or len(shards) != ckpt.get("world_size"):
        raise ValueError("resume checkpoint rank_pools count mismatch")
    if rank >= len(shards):
        return reservoir, online_ap_pool
    with gzip.GzipFile(fileobj=io.BytesIO(shards[rank]), mode="rb") as stream:
        source_rank, update, saved, saved_ap = pickle.load(stream)
    if source_rank != rank or update != ckpt["update"]:
        raise ValueError("resume checkpoint rank_pools rank or update mismatch")
    if not isinstance(saved, ValueReservoir) or (
        saved._capacity != reservoir._capacity or saved._tau != reservoir._tau or saved._eviction != reservoir._eviction
    ):
        raise ValueError("resume checkpoint ValueReservoir configuration mismatch")
    if online_ap_pool is not None and saved_ap is not None:
        if not isinstance(saved_ap, OnlineAllPassPool) or (
            saved_ap.capacity_per_cat != online_ap_pool.capacity_per_cat
            or saved_ap.neutral_keep_prob != online_ap_pool.neutral_keep_prob
        ):
            raise ValueError("resume checkpoint OnlineAllPassPool configuration mismatch")
        online_ap_pool = saved_ap
    return saved, online_ap_pool


def _load_optimizer_state(optimizer: torch.optim.AdamW, state: dict[str, Any]) -> None:
    # AdamW 使用载入的 param_groups 决定 step 张量设备，须在恢复之前选定融合路径。
    fused = optimizer.defaults["fused"]
    param_groups = [
        dict(group, fused=fused, foreach=None if fused else group.get("foreach")) for group in state["param_groups"]
    ]
    optimizer.load_state_dict({**state, "param_groups": param_groups})


def main() -> None:
    """运行多卡 Stage 2 V4 R-NaD + PFSP League + Exploiter 主训闭环"""
    import contextlib

    args = parse_args()
    rank, local_rank, world_size, device = init_distributed(args.device)
    dual_runner: HomogeneousDualStreamRunner | None = None
    prefetch_executor = None
    try:
        bound_cores: list[int] | None = None
        if args.cpu_affinity_per_rank:
            bound_cores = apply_rank_cpu_affinity(args.cpu_affinity_per_rank, local_rank)
        if args.threaded_prefetch:
            prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="group-prefetch")
        use_bf16 = bool(args.bf16 and device.type == "cuda")
        torch.manual_seed(args.seed + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed + rank)
            torch.set_float32_matmul_precision("high")
        if rank == 0:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
        if world_size > 1:
            dist.barrier()

        # NCCL 的对象集合通信会临时在显卡上拼出全部分片，样本池改走 CPU 进程组。
        pool_group = dist.new_group(backend="gloo") if world_size > 1 and device.type == "cuda" else None
        ext = bridge(training=True)
        rules = Feat4Rules.from_args(args)
        pool_kwargs = rules.pool_kwargs()
        if args.use_deck_summary:
            pool_kwargs["use_deck_summary"] = True
        if args.enable_transition:
            pool_kwargs["enable_transition"] = True
        if args.enable_synergy:
            assert args.synergy_sidecar is not None
            pool_kwargs["enable_synergy"] = True
            pool_kwargs["synergy_sidecar"] = str(args.synergy_sidecar)
            if args.synergy_permute_seed is not None:
                pool_kwargs["synergy_permute_seed"] = int(args.synergy_permute_seed)
        pool = ext.Feat4EnvPool(
            str(args.pack),
            str(args.decks),
            args.num_envs,
            known_to_viewer=True,
            enable_privileged=True,
            **pool_kwargs,
        )
        card_ids = list(pool.card_ids)
        table = load_aligned_card_features(
            card_ids, args.embeddings, struct_features=pool.card_struct_features(), fallback_emb_dim=1024
        )
        pack_sha256 = _sha256_file(args.pack)
        card_ids_sha256 = compute_card_ids_sha256(card_ids)
        embedding_sha256 = (
            table.embedding_sha256 or hashlib.sha256(table.frozen_embeddings.contiguous().numpy()).hexdigest()
        )
        metadata = {"card_ids_sha256": card_ids_sha256, "embedding_sha256": embedding_sha256}

        deck_weights = parse_deck_sampling_weights(
            args.deck_weights,
            pool.deck_ids,
            max_specialist_share=args.max_specialist_share,
        )
        resolved_tier = args.tier
        # 轨 A / 轨 B 仅追加白名单新模块，沿用旧网的 dropout 和辅助头。完整断点含分进程样本池，只读一次。
        resume_payload = (
            torch.load(args.resume, map_location="cpu", weights_only=False)
            if (args.enable_transition or args.enable_synergy) and args.resume is not None
            else None
        )
        if resolved_tier == "auto" or resume_payload is not None:
            if args.resume is not None:
                ckpt_meta = resume_payload or torch.load(args.resume, map_location="cpu", weights_only=False)
                raw_cfg = dict(ckpt_meta["model_config"])
                if "buckets" in raw_cfg and isinstance(raw_cfg["buckets"], list):
                    raw_cfg["buckets"] = tuple(raw_cfg["buckets"])
                base_cfg = V4ModelConfig(**raw_cfg)
                del ckpt_meta
            elif args.init_checkpoint is not None and args.init_checkpoint.suffix == ".safetensors":
                base_cfg = read_v4_config_from_safetensors(args.init_checkpoint)
            else:
                assert args.init_checkpoint is not None
                ckpt_meta = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
                raw_cfg = dict(ckpt_meta["model_config"])
                if "buckets" in raw_cfg and isinstance(raw_cfg["buckets"], list):
                    raw_cfg["buckets"] = tuple(raw_cfg["buckets"])
                base_cfg = V4ModelConfig(**raw_cfg)
                del ckpt_meta
            resolved_tier = _infer_tier_name(base_cfg)
            if args.tier not in ("auto", resolved_tier):
                raise ValueError(f"--tier {args.tier!r} does not match resume checkpoint tier {resolved_tier!r}")
            cfg = replace(
                base_cfg,
                card_id_dropout=base_cfg.card_id_dropout if args.resume is not None else 0.0,
                use_deck_summary=args.use_deck_summary,
                own_deck_only=args.own_deck_only,
            )
        else:
            cfg = replace(
                _build_config(resolved_tier),
                use_deck_summary=args.use_deck_summary,
                own_deck_only=args.own_deck_only,
            )
        if args.enable_transition:
            cfg = replace(cfg, transition_dim=28)
        elif cfg.transition_dim:
            raise ValueError("trans28.v1 checkpoint requires --enable-transition")
        if args.enable_synergy:
            cfg = replace(cfg, num_syn_bits=16, syn_entity_scalars=5)
        elif cfg.num_syn_bits:
            raise ValueError("feat4.1 checkpoint requires --enable-synergy")
        args.tier = resolved_tier

        model = V4Model(cfg, table).to(device)
        critic = PrivilegedCritic(cfg).to(device)
        reg_net = V4Model(cfg, table).to(device).requires_grad_(False).eval()
        bc_ref_net: V4Model | None = None

        hotstart_from_safetensors = (
            args.init_checkpoint is not None and args.resume is None and args.init_checkpoint.suffix == ".safetensors"
        )
        if args.init_checkpoint is not None and args.resume is None:
            if hotstart_from_safetensors and (cfg.transition_dim or cfg.num_syn_bits):
                parent_cfg = read_v4_config_from_safetensors(args.init_checkpoint)
                target = replace(cfg, card_id_dropout=parent_cfg.card_id_dropout)
                loaded_public = warm_start_with_new_modules(args.init_checkpoint, target, table)
                model.load_state_dict(loaded_public.state_dict())
                del loaded_public
            elif hotstart_from_safetensors and not args.use_deck_summary:
                loaded_public = build_v4_model_from_safetensors(
                    args.init_checkpoint,
                    table,
                    card_ids_sha256=card_ids_sha256,
                    embedding_sha256=embedding_sha256,
                    device="cpu",
                )
                if replace(loaded_public.config, card_id_dropout=model.config.card_id_dropout) != model.config:
                    raise ValueError(
                        f"--tier {resolved_tier!r} does not match safetensors config: {loaded_public.config}"
                    )
                model.load_state_dict(loaded_public.state_dict())
                del loaded_public
            else:
                _load_init_weights(args.init_checkpoint, model, metadata)
            if args.bc_kl_wean_frac > 0.0 and args.bc_kl_weight > 0.0:
                bc_ref_net = deepcopy(model).requires_grad_(False).eval()

        reg_net.load_state_dict(model.state_dict())
        optimizer = _learner_optimizer(model, critic, args, device)

        use_exploiter = bool(args.enable_league and args.exploiter_update_ratio > 0.0)
        exploiter_model = V4Model(cfg, table).to(device) if use_exploiter else None
        exploiter_critic = PrivilegedCritic(cfg).to(device) if use_exploiter else None
        exploiter_reg_net = V4Model(cfg, table).to(device).requires_grad_(False).eval() if use_exploiter else None
        exploiter_target_net = (
            V4Model(cfg, table).to(device).requires_grad_(False).eval()
            if (use_exploiter and args.exploiter_freeze_target)
            else None
        )
        exploiter_optimizer = (
            _learner_optimizer(exploiter_model, exploiter_critic, args, device)
            if exploiter_model is not None and exploiter_critic is not None
            else None
        )
        if use_exploiter and exploiter_model is not None and exploiter_reg_net is not None:
            exploiter_model.load_state_dict(model.state_dict())
            exploiter_reg_net.load_state_dict(model.state_dict())
            if exploiter_target_net is not None:
                exploiter_target_net.load_state_dict(model.state_dict())

        chain_sup_ds: ChainSupervisionDataset | None = None
        if args.chain_supervision_dir is not None and (args.all_pass_aux_weight > 0.0 or args.fork_rank_weight > 0.0):
            chain_sup_ds = ChainSupervisionDataset.load(args.chain_supervision_dir)
            if args.v5_stage and args.fork_rank_weight and not chain_sup_ds.forks:
                raise ValueError("empty V5 fork ranking set")
            if args.use_deck_summary and any(
                "own_pool" not in sample.obs
                for group in (chain_sup_ds.all_pass, chain_sup_ds.forks)
                for sample in group
            ):
                raise ValueError("static chain supervision lacks own_pool; regenerate with deck summaries enabled")
        online_ap_pool: OnlineAllPassPool | None = (
            OnlineAllPassPool(
                capacity_per_cat=args.online_all_pass_capacity,
                neutral_keep_prob=args.online_all_pass_neutral_keep,
                seed=args.seed + rank * 7919,
            )
            if (args.online_all_pass and args.all_pass_aux_weight > 0.0)
            else None
        )
        inherit_all_pass = (
            not args.drop_all_pass_aux and resume_payload is not None and resume_payload.get("all_pass_aux") is not None
        )
        train_all_pass = (online_ap_pool is not None or chain_sup_ds is not None) and args.all_pass_aux_weight > 0.0
        all_pass_head = AllPassAuxHead(cfg).to(device) if train_all_pass or inherit_all_pass else None
        if all_pass_head is not None and hotstart_from_safetensors:
            # 从小模型纯推理权重热启动时，将新建的全让过辅助头末层置零，防止首步随机预测冲击共享主干。
            torch.nn.init.zeros_(all_pass_head.mlp[-1].weight)
            torch.nn.init.zeros_(all_pass_head.mlp[-1].bias)
        all_pass_optimizer = (
            torch.optim.AdamW(
                all_pass_head.parameters(),
                lr=args.lr,
                weight_decay=args.weight_decay,
                fused=device.type == "cuda",
            )
            if all_pass_head is not None
            else None
        )

        online_consequence_pool = None
        consequence_head = None
        consequence_optimizer = None
        if args.online_consequence:
            online_consequence_pool = OnlineConsequencePool(
                capacity=args.consequence_capacity,
                sample_prob=args.consequence_sample_prob,
                max_per_step=args.consequence_max_per_step,
                neutral_keep=args.consequence_neutral_keep,
                seed=args.seed + rank * 7919 + 5351,
            )
            # 保持主干与旧辅助头的随机流不受新头初始化影响。
            with torch.random.fork_rng(devices=[]):
                consequence_head = ConsequenceHead(cfg.d_model).to(device)
            consequence_optimizer = torch.optim.AdamW(
                consequence_head.parameters(),
                lr=args.lr * args.consequence_lr_mult,
                weight_decay=args.weight_decay,
                fused=device.type == "cuda",
            )

        league: PFSPLeague | None = (
            PFSPLeague(
                self_play_prob=args.self_play_prob if args.self_play_prob is not None else 0.50,
                history_prob=args.history_prob if args.history_prob is not None else 0.35,
                exploiter_prob=args.exploiter_prob if args.exploiter_prob is not None else 0.15,
                exploiter_reset_interval=args.exploiter_reset_interval,
                exploiter_eviction_mode=args.exploiter_eviction,
                exploiter_quality_gate=args.exploiter_quality_gate,
                exploiter_window_size=args.exploiter_min_eval_games,
                exploiter_min_eval_games=args.exploiter_min_eval_games,
                exploiter_grad_winrate=args.exploiter_grad_winrate,
                hole_patch_prob=args.exploiter_hole_patch_prob,
            )
            if args.enable_league
            else None
        )
        reservoir = ValueReservoir(
            tau=args.reservoir_tau,
            seed=args.seed + rank * 1337,
            capacity_per_stratum=args.reservoir_capacity,
            eviction=args.reservoir_eviction,
        )
        start_update = 0
        policy_version = 0
        reranker_origin = 0
        syn_origin = 0
        synergy_sidecar_sha256 = (
            _sha256_file(args.synergy_sidecar) if args.enable_synergy and args.synergy_sidecar is not None else None
        )
        parent_sha256 = (
            _sha256_file(args.init_checkpoint)
            if (cfg.transition_dim or cfg.num_syn_bits) and args.init_checkpoint
            else None
        )
        critic_warmup_until = args.critic_warmup_updates if args.reset_priv_critic else 0
        exp_budget = 0.0
        g2_enabled = args.use_deck_summary or args.online_consequence
        relay = None
        counters = {"completed_games": 0, "error_games": 0, "cap_games": 0}

        if args.resume is not None:
            ckpt = resume_payload or torch.load(args.resume, map_location="cpu", weights_only=False)
            del resume_payload
            if args.v5_stage:
                relay = prepare_relay(
                    ckpt, args, cfg, rules, {**metadata, "pack_sha256": pack_sha256}, optimizer, exploiter_optimizer
                )
            elif ckpt.get("v5_relay"):
                raise ValueError("V5 relay checkpoint requires --v5-stage")
            saved_deck = ckpt.get("model_config", {}).get("use_deck_summary", False)
            if relay is None and (
                saved_deck is not args.use_deck_summary
                or ckpt.get("use_deck_summary", saved_deck) is not saved_deck
                or ckpt.get("model_config", {}).get("own_deck_only", False) is not args.own_deck_only
            ):
                raise ValueError("resume checkpoint use_deck_summary mismatch")
            if relay is None and (ckpt.get("consequence_aux") is not None) != args.online_consequence:
                raise ValueError("resume checkpoint online_consequence mismatch")
            saved_rules = Feat4Rules.from_replay(ckpt)
            if relay is None and saved_rules.payment_version != rules.payment_version:
                raise ValueError("resume checkpoint payment_version mismatch")
            if relay is None and saved_rules.suppress_basic_runes != rules.suppress_basic_runes:
                raise ValueError("resume checkpoint suppress_basic_runes mismatch")
            if relay is None and g2_enabled and saved_rules.fold_equivalent_runes != rules.fold_equivalent_runes:
                raise ValueError("resume checkpoint fold_equivalent_runes mismatch")
            _check_resume_assets(ckpt, metadata, pack_sha256)
            saved_syn_bits = int(ckpt.get("model_config", {}).get("num_syn_bits", 0))
            saved_trans_dim = int(ckpt.get("model_config", {}).get("transition_dim", 0))
            if saved_trans_dim and not cfg.transition_dim:
                raise ValueError("trans28.v1 checkpoint requires --enable-transition")
            if saved_syn_bits and not cfg.num_syn_bits:
                raise ValueError("feat4.1 checkpoint requires --enable-synergy")
            if cfg.transition_dim or cfg.num_syn_bits:
                expected_base = replace(
                    cfg,
                    transition_dim=base_cfg.transition_dim,
                    num_syn_bits=base_cfg.num_syn_bits,
                    syn_entity_scalars=base_cfg.syn_entity_scalars,
                )
                if expected_base != base_cfg:
                    raise ValueError("additive resume may only enable feat4.1 and/or trans28.v1 on previous config")
                if ckpt.get("feature_set", ["feat4"]) != base_cfg.feature_set:
                    raise ValueError("resume checkpoint feature_set mismatch")
                upgraded_here = False
                if cfg.transition_dim:
                    if not base_cfg.transition_dim:
                        _upgrade_transition(ckpt, model, optimizer, exploiter_optimizer)
                        reranker_origin = int(ckpt.get("policy_version", ckpt["update"]))
                        upgraded_here = True
                    else:
                        reranker_origin = int(ckpt["reranker_origin"])
                if cfg.num_syn_bits:
                    if not base_cfg.num_syn_bits:
                        _upgrade_synergy(ckpt, model, optimizer, exploiter_optimizer)
                        syn_origin = int(ckpt.get("policy_version", ckpt["update"]))
                        upgraded_here = True
                    else:
                        if ckpt.get("synergy_sidecar_sha256") not in (None, synergy_sidecar_sha256):
                            raise ValueError("resume checkpoint synergy_sidecar_sha256 mismatch")
                        if ckpt.get("synergy_permute_seed") != args.synergy_permute_seed:
                            raise ValueError("resume checkpoint synergy_permute_seed mismatch")
                        syn_origin = int(ckpt.get("syn_origin", 0))
                parent_sha256 = _sha256_file(args.resume) if upgraded_here else ckpt.get("parent_sha256")
            model.load_state_dict(ckpt["model"])
            critic.load_state_dict(ckpt["critic"])
            reg_net.load_state_dict(ckpt["reg_net"])
            _load_optimizer_state(optimizer, ckpt["optimizer"])
            start_update = int(ckpt.get("update", 0))
            policy_version = int(ckpt.get("policy_version", start_update))
            if (
                saved_rules == rules
                and saved_deck == args.use_deck_summary
                and bool(saved_syn_bits) == bool(cfg.num_syn_bits)
            ):
                reservoir, online_ap_pool = _restore_rank_pools(ckpt, rank, reservoir, online_ap_pool)
            elif rank == 0:
                print("[V4-Stage2] observation or action rules changed, starting with empty pools", flush=True)
            # torchrun 从 latest.pt 重启时不会重复传初始参数，提前中断也要先跑完 Critic 预热。
            critic_warmup_until = int(ckpt.get("critic_warmup_until", critic_warmup_until))
            exp_budget = float(ckpt.get("exploiter_budget", 0.0))
            counters.update({k: int(v) for k, v in ckpt.get("counters", {}).items()})
            if league is not None and ckpt.get("league") is not None and not args.reset_league:
                league = _league_from_dict(ckpt["league"])
                if (
                    args.self_play_prob is not None
                    and args.history_prob is not None
                    and args.exploiter_prob is not None
                ):
                    league.self_play_prob = float(args.self_play_prob)
                    league.history_prob = float(args.history_prob)
                    league.exploiter_prob = float(args.exploiter_prob)
                league.exploiter_reset_interval = int(args.exploiter_reset_interval)
                league.exploiter_eviction_mode = args.exploiter_eviction
                league.exploiter_quality_gate = bool(args.exploiter_quality_gate)
                league.exploiter_window_size = int(args.exploiter_min_eval_games)
                league.exploiter_min_eval_games = int(args.exploiter_min_eval_games)
                league.exploiter_grad_winrate = float(args.exploiter_grad_winrate)
                league.hole_patch_prob = float(args.exploiter_hole_patch_prob)
                if args.reset_exploiters:
                    league.snapshots = [s for s in league.snapshots if not (s.role == "exploiter" and not s.pinned)]
                    league.exploiter_steps = 0
                    league.exploiter_wins = 0.0
                    league.exploiter_games = 0
                    league.exploiter_recent_scores.clear()
            if use_exploiter and ckpt.get("exploiter") is not None:
                exp_state = ckpt["exploiter"]
                assert exploiter_model is not None and exploiter_critic is not None
                assert exploiter_reg_net is not None and exploiter_optimizer is not None
                exploiter_model.load_state_dict(exp_state["model"])
                exploiter_critic.load_state_dict(exp_state["critic"])
                exploiter_reg_net.load_state_dict(exp_state["reg_net"])
                _load_optimizer_state(exploiter_optimizer, exp_state["optimizer"])
                if exploiter_target_net is not None:
                    exploiter_target_net.load_state_dict(exp_state.get("target_net", ckpt["model"]))
            if all_pass_head is not None and all_pass_optimizer is not None and ckpt.get("all_pass_aux") is not None:
                ap_state = ckpt["all_pass_aux"]
                all_pass_head.load_state_dict(ap_state["head"])
                _load_optimizer_state(all_pass_optimizer, ap_state["optimizer"])
            if online_consequence_pool is not None and ckpt.get("consequence_aux") is not None:
                assert consequence_head is not None and consequence_optimizer is not None
                f_state = ckpt["consequence_aux"]
                consequence_head.load_state_dict(f_state["head"])
                _load_optimizer_state(consequence_optimizer, f_state["optimizer"])
                if rank < len(f_state["pools"]):
                    online_consequence_pool.load_state_dict(f_state["pools"][rank])
            del ckpt

        broadcast_modules(model, critic, reg_net)
        if (
            use_exploiter
            and exploiter_model is not None
            and exploiter_critic is not None
            and exploiter_reg_net is not None
        ):
            broadcast_modules(exploiter_model, exploiter_critic, exploiter_reg_net)
            if exploiter_target_net is not None:
                broadcast_modules(exploiter_target_net)
        if all_pass_head is not None:
            broadcast_modules(all_pass_head)
        if consequence_head is not None:
            broadcast_modules(consequence_head)
        if bc_ref_net is not None:
            broadcast_modules(bc_ref_net)

        stage2_compiler = Stage2Compiler(model, args.compile_scope) if args.compile_scope != "none" else None
        export_metadata = {**metadata, "parent_sha256": parent_sha256} if parent_sha256 else metadata
        transition_metadata: dict[str, Any] = {}
        if cfg.transition_dim or cfg.num_syn_bits:
            transition_metadata["feature_set"] = cfg.feature_set
            transition_metadata["parent_sha256"] = parent_sha256
        if cfg.transition_dim:
            transition_metadata.update(
                reranker_origin=reranker_origin,
                reranker_lr_mult=args.reranker_lr_mult,
                reranker_warmup_updates=args.reranker_warmup_updates,
                reranker_detach_z_updates=args.reranker_detach_z_updates,
            )
        if cfg.num_syn_bits:
            transition_metadata.update(
                syn_origin=syn_origin,
                syn_lr_mult=args.syn_lr_mult,
                syn_warmup_updates=args.syn_warmup_updates,
                synergy_sidecar_sha256=synergy_sidecar_sha256,
                synergy_permute_seed=args.synergy_permute_seed,
            )
        snapshot_cache = CompiledSnapshotCache(
            cfg, table, device, gpu_cache_size=args.snapshot_gpu_cache, metadata=metadata
        )
        league_lock = threading.RLock()
        consequence_lock = threading.Lock()
        rejection_ledger = RejectionLedger()
        opp_mgr: Any = (
            RoleDeficitScheduler(
                active_history=max(1, args.active_history_opponents),
                refresh_games=args.active_opponent_refresh_games,
                generation=0,
                active_exploiter=max(1, args.active_exploiter_opponents),
            )
            if args.role_deficit_scheduler
            else _ActiveOpponentManager(
                args.active_history_opponents,
                args.active_opponent_refresh_games,
                active_exploiter=args.active_exploiter_opponents,
            )
        )
        rng = random.Random(args.seed + rank * 100_003 + start_update)
        torch_rng = torch.Generator(device="cpu").manual_seed(args.seed + rank * 100_003 + start_update)
        exp_rng = random.Random(args.seed + rank * 100_003 + start_update + 777_777)
        exp_torch_rng = torch.Generator(device="cpu").manual_seed(args.seed + rank * 100_003 + start_update + 777_777)
        next_game_id = [rank * 100_000_000_000 + start_update * 10_000]
        exp_next_game_id = [rank * 100_000_000_000 + 50_000_000_000 + start_update * 10_000]
        diagnostics = ChainDiagnostics()
        exp_diagnostics = ChainDiagnostics() if (relay is not None or args.async_dual_stream) else diagnostics

        # 若为全新联赛起点，立即落盘 u000000 种子快照入池，确保早期 PFSP 与首轮开局即有历史参照。
        if league is not None and not league.snapshots:
            snap0 = args.out_dir / "snapshots" / f"rnad_u{start_update:06d}.inference.safetensors"
            if rank == 0:
                save_v4_inference_safetensors(snap0, model, card_ids=card_ids, **export_metadata)
            if world_size > 1:
                dist.barrier()
            league.register(LeagueSnapshot(f"main_u{start_update:06d}", "main", start_update, str(snap0)))

        # 注册不可淘汰的外部固定锚点（如 mainlineA_u10427 / M1_star_pureB / M1_15h / armB_15gpuh）。
        if league is not None and args.external_anchor:
            external_anchors = parse_external_anchors(args.external_anchor)
            known_ids = {s.snapshot_id for s in (*league.snapshots, *league.draining_snapshots)}
            added_anchors: list[str] = []
            for anchor_id, anchor_path, _anchor_sha in external_anchors:
                if anchor_id in known_ids:
                    continue
                league.register(
                    LeagueSnapshot(
                        snapshot_id=anchor_id,
                        role="exploiter",
                        step=0,
                        checkpoint_path=str(anchor_path),
                        pinned=True,
                        hole_patch_priority=False,
                    )
                )
                added_anchors.append(anchor_id)
                known_ids.add(anchor_id)
            if rank == 0 and added_anchors:
                print(
                    f"[V7-League] Registered {len(added_anchors)} pinned external anchors: {added_anchors} "
                    f"(probs self={league.self_play_prob:.2f} hist={league.history_prob:.2f} "
                    f"exp={league.exploiter_prob:.2f} hole_patch={league.hole_patch_prob:.2f} "
                    f"evict={league.exploiter_eviction_mode})",
                    flush=True,
                )

        if league is not None and args.external_exploiter_dir is not None:
            if rank == 0:
                args.external_exploiter_dir.mkdir(parents=True, exist_ok=True)
            if world_size > 1:
                dist.barrier()
            poll_external_exploiters(
                args.external_exploiter_dir,
                league,
                league_lock=league_lock,
                rank=rank,
                world_size=world_size,
                pool_group=pool_group,
                update=start_update,
            )

        # 初始化主线环境池；若启用 Exploiter 则维护独立槽位池，避免切换时中断主线在途对局。
        main_episodes = [_SlotEpisode() for _ in range(args.num_envs)]
        _reset_and_fold_slots(
            pool,
            list(range(args.num_envs)),
            main_episodes,
            num_decks=len(pool.deck_ids),
            rng=rng,
            next_game_id=next_game_id,
            league=league,
            opp_mgr=opp_mgr,
            exploiter_mode=False,
            max_forced=args.max_forced,
            deck_weights=deck_weights,
            league_lock=league_lock,
            rejection_ledger=rejection_ledger,
            deck_ids=list(pool.deck_ids),
        )
        exp_pool = None
        exp_episodes: list[_SlotEpisode] = []
        if use_exploiter:
            exp_pool = ext.Feat4EnvPool(
                str(args.pack),
                str(args.decks),
                args.num_envs,
                known_to_viewer=True,
                enable_privileged=True,
                **pool_kwargs,
            )
            exp_episodes = [_SlotEpisode() for _ in range(args.num_envs)]
            _reset_and_fold_slots(
                exp_pool,
                list(range(args.num_envs)),
                exp_episodes,
                num_decks=len(exp_pool.deck_ids),
                rng=exp_rng if args.async_dual_stream else rng,
                next_game_id=exp_next_game_id if args.async_dual_stream else next_game_id,
                league=None,
                opp_mgr=opp_mgr,
                exploiter_mode=True,
                max_forced=args.max_forced,
                deck_weights=deck_weights,
            )

        denom_version = denominator_version_tag(
            args.denominator_mode,
            world_size=world_size,
            num_envs=args.num_envs,
            unroll_steps=args.unroll_steps,
            logical_shards=args.logical_shards,
        )
        lag_reg_monitor = LagAndRegBoundaryMonitor(reg_update_interval=args.reg_update_interval)

        if args.async_dual_stream:
            double_buffer = DoubleBufferedPublicPolicy(
                cfg,
                table,
                device,
                model,
                initial_version=policy_version,
            )
            credit_ctrl = VersionCreditController(
                max_lag=args.async_max_lag,
                columns_per_unroll=args.num_envs,
                initial_commit=start_update,
                initial_policy_version=policy_version,
            )
            fault_channel = AsyncFaultChannel()
            err_log_path = args.out_dir / f"rejected_rank{rank}.jsonl"

            def _async_collect_callback(
                frozen_policy: V4Model,
                seg_policy_ver: int,
                samp_stream: torch.cuda.Stream | None,
            ) -> tuple[RolloutBatch, dict[str, Any]]:
                s_timing = Stage2Timing(device, stream=samp_stream) if args.profile_timing else None
                return _collect_unroll(
                    pool,
                    main_episodes,
                    learner_model=frozen_policy,
                    main_frozen_model=None,
                    snapshot_cache=snapshot_cache,
                    reservoir=reservoir,
                    league=league,
                    opp_mgr=opp_mgr,
                    exploiter_mode=False,
                    unroll_steps=args.unroll_steps,
                    temperature=args.temperature,
                    epsilon_chain=args.epsilon_chain,
                    proposal_mode=args.proposal_mode,
                    limit=args.limit,
                    beam_width=args.beam_width,
                    max_game_steps=args.max_game_steps,
                    max_forced=args.max_forced,
                    device=device,
                    use_bf16=use_bf16,
                    rng=rng,
                    torch_rng=torch_rng,
                    next_game_id=next_game_id,
                    diagnostics=diagnostics,
                    online_ap_pool=online_ap_pool,
                    online_consequence_pool=online_consequence_pool,
                    timing=s_timing,
                    error_log=err_log_path,
                    error_rules=rules,
                    deck_weights=deck_weights,
                    pipe0_prefetch=args.pipe0_prefetch,
                    prefetch_executor=prefetch_executor,
                    stage_side_effects=True,
                    policy_version=seg_policy_ver,
                    league_lock=league_lock,
                    consequence_lock=consequence_lock,
                    rejection_ledger=rejection_ledger,
                )

            dual_runner = HomogeneousDualStreamRunner(
                device=device,
                double_buffer=double_buffer,
                credit_controller=credit_ctrl,
                collect_fn=_async_collect_callback,
                fault_channel=fault_channel,
                rejection_ledger=rejection_ledger,
            )

        num_params = sum(p.numel() for p in model.parameters())
        if rank == 0:
            extra = (
                f"online_consequence={online_consequence_pool is not None} "
                f"deck_summary={cfg.use_deck_summary} payment_version={rules.payment_version} "
                f"critic_warmup_until={critic_warmup_until} "
                if g2_enabled
                else ""
            )
            print(
                f"[V4-Stage2] tier={args.tier} params={num_params:,} world_size={world_size} "
                f"envs={args.num_envs}/gpu unroll={args.unroll_steps} chunk={args.learner_chunk_steps} "
                f"keep_k={args.keep_k_chunks} async={args.async_dual_stream}(max_lag={args.async_max_lag}) "
                f"pipe0={args.pipe0_prefetch} denom={denom_version} "
                f"role_sched={isinstance(opp_mgr, RoleDeficitScheduler)} cores={bound_cores} "
                f"league={args.enable_league} exploiter={use_exploiter} bf16={use_bf16} "
                f"compile_scope={args.compile_scope} snapshot_gpu_cache={args.snapshot_gpu_cache} "
                f"fold_runes={args.fold_equivalent_runes} proposal={args.proposal_mode} "
                f"online_ap={online_ap_pool is not None} all_pass_head={all_pass_head is not None} "
                f"threaded_prefetch={args.threaded_prefetch} {extra}"
                f"exp_freeze={args.exploiter_freeze_target} exp_start={args.exploiter_start_update} "
                f"guards=(lr_clip={args.log_ratio_clip},v_clip={args.vtrace_value_clip},"
                f"adv_clip={args.adv_clip},neg_floor={args.neg_prob_floor},"
                f"p2_drop={args.policy_card_id_dropout},ent={args.entropy_coef},"
                f"z={args.z_loss_weight},l2={args.logit_l2_weight}) "
                f"reg_gate=(kl<={args.reg_sync_max_kl},z<={args.reg_sync_max_z_loss}) "
                f"archive_ckpt={args.archive_checkpoint_interval} "
                f"start={start_update} target={args.total_updates}",
                flush=True,
            )

        metrics_path = args.out_dir / "metrics.jsonl"
        if args.profile_timing:
            profile_name = "profile-timing.jsonl" if world_size == 1 else f"profile-timing-rank{rank}.jsonl"
            profile_path = args.out_dir / profile_name
        latest_ckpt = args.out_dir / "latest.pt"
        latest_inf = args.out_dir / "stage2_rnad.inference.safetensors"
        t_window = time.perf_counter()
        window_samples = 0
        t_start = t_window
        reg_sync_skip_streak = 0
        final_update = start_update

        for update in range(start_update + 1, args.total_updates + 1):
            final_update = update
            train_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
            timing = (
                Stage2Timing(device, stream=train_stream if dual_runner is not None else None)
                if args.profile_timing
                else None
            )
            if args.profile_timing and dual_runner is not None and device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            step_wall_t0 = time.perf_counter()

            # 在启动下一步后台预采前先行同步墙钟预算信号，确保完赛或写断点前双流零在途干净排空（P0-6）。
            wall_budget_reached = False
            if args.max_wall_seconds > 0.0:
                stop_t = torch.tensor(
                    [int((time.perf_counter() - t_start) >= args.max_wall_seconds) if rank == 0 else 0],
                    dtype=torch.int64,
                    device=device,
                )
                if world_size > 1:
                    dist.broadcast(stop_t, src=0)
                wall_budget_reached = bool(stop_t.item())
            is_final_update = update == args.total_updates or wall_budget_reached

            lr = (
                relay.lr(update)
                if relay
                else cosine_lr(update - 1, args.total_updates, args.lr, args.warmup_frac, args.min_lr_ratio)
            )
            shared_scale = relay.shared(update) if relay else 1.0
            # 策略版本只在公开网实际更新后递增，避免把父网训练和 Critic 预热计入新头预热。
            age = policy_version - reranker_origin
            reranker_mult = args.reranker_lr_mult if cfg.transition_dim and age < args.reranker_warmup_updates else 1.0
            detach_z = bool(cfg.transition_dim and age < args.reranker_detach_z_updates)
            syn_age = policy_version - syn_origin
            syn_mult = args.syn_lr_mult if cfg.num_syn_bits and syn_age < args.syn_warmup_updates else 1.0
            _schedule_learner(optimizer, lr, args.deck_gate_lr_mult, reranker_mult, syn_mult)
            if all_pass_optimizer is not None:
                for grp in all_pass_optimizer.param_groups:
                    grp["lr"] = lr
            if consequence_optimizer is not None:
                for grp in consequence_optimizer.param_groups:
                    grp["lr"] = lr * args.consequence_lr_mult

            # 决定本步（及下一步）是否穿插同步在线 Exploiter 训练更新（安全边界插入，P0-5）。
            run_exp = False
            exp_ready_step = max(args.exploiter_start_update, critic_warmup_until)
            if use_exploiter and update > exp_ready_step:
                exp_budget += args.exploiter_update_ratio
                if exp_budget >= 1.0:
                    exp_budget -= 1.0
                    run_exp = True
            next_step_runs_exp = (
                not is_final_update
                and use_exploiter
                and (update + 1) > exp_ready_step
                and (exp_budget + args.exploiter_update_ratio) >= 1.0
            )

            if (
                league is not None
                and args.external_exploiter_dir is not None
                and update % args.external_exploiter_poll_interval == 0
            ):
                poll_external_exploiters(
                    args.external_exploiter_dir,
                    league,
                    league_lock=league_lock,
                    rank=rank,
                    world_size=world_size,
                    pool_group=pool_group,
                    update=update,
                )

            if run_exp:
                if timing is not None:
                    timing.start()
                assert exp_pool is not None and exploiter_model is not None and exploiter_critic is not None
                assert exploiter_reg_net is not None and exploiter_optimizer is not None and league is not None
                exp_lr_now = float(args.exploiter_lr) if args.exploiter_lr is not None else lr
                _schedule_learner(exploiter_optimizer, exp_lr_now, args.deck_gate_lr_mult, reranker_mult, syn_mult)
                exp_eta_now = float(args.exploiter_eta) if args.exploiter_eta is not None else args.rnad_eta
                exp_ent_base = (
                    float(args.exploiter_entropy_coef) if args.exploiter_entropy_coef is not None else args.entropy_coef
                )
                if args.exploiter_entropy_decay_frac > 0.0:
                    decay_steps = max(1.0, float(league.exploiter_reset_interval) * args.exploiter_entropy_decay_frac)
                    exp_ent_now = exp_ent_base * max(0.0, 1.0 - float(league.exploiter_steps) / decay_steps)
                else:
                    exp_ent_now = exp_ent_base
                rollout_exp, r_stats_exp = _collect_unroll(
                    exp_pool,
                    exp_episodes,
                    learner_model=exploiter_model,
                    main_frozen_model=exploiter_target_net if exploiter_target_net is not None else model,
                    snapshot_cache=snapshot_cache,
                    reservoir=None,
                    league=None,
                    opp_mgr=opp_mgr,
                    exploiter_mode=True,
                    unroll_steps=args.unroll_steps,
                    temperature=args.temperature,
                    epsilon_chain=args.epsilon_chain,
                    proposal_mode=args.proposal_mode,
                    limit=args.limit,
                    beam_width=args.beam_width,
                    max_game_steps=args.max_game_steps,
                    max_forced=args.max_forced,
                    device=device,
                    use_bf16=use_bf16,
                    rng=exp_rng if dual_runner is not None else rng,
                    torch_rng=exp_torch_rng if dual_runner is not None else torch_rng,
                    next_game_id=exp_next_game_id if dual_runner is not None else next_game_id,
                    diagnostics=exp_diagnostics,
                    deck_weights=deck_weights,
                    pipe0_prefetch=args.pipe0_prefetch,
                    prefetch_executor=prefetch_executor,
                )
                exp_metrics = run_chunked_rnad_update(
                    exploiter_model,
                    exploiter_reg_net,
                    exploiter_critic,
                    exploiter_optimizer,
                    rollout_exp,
                    device=device,
                    chunk_steps=args.learner_chunk_steps,
                    use_bf16=use_bf16,
                    policy_mode=args.policy_mode,
                    eta=exp_eta_now,
                    neurd_p_min=args.neurd_p_min,
                    log_ratio_clip=args.log_ratio_clip,
                    vtrace_value_clip=args.vtrace_value_clip,
                    adv_clip=args.adv_clip,
                    neg_prob_floor=args.neg_prob_floor,
                    detach_z=detach_z,
                    policy_card_id_dropout=args.policy_card_id_dropout,
                    entropy_coef=exp_ent_now,
                    z_weight=args.z_loss_weight,
                    logit_l2_weight=args.logit_l2_weight,
                    critic_warmup=False,
                    grad_clip=args.grad_clip,
                    keep_k_chunks=args.keep_k_chunks,
                    denominator_mode=args.denominator_mode,
                    logical_shards=args.logical_shards,
                )
                local_exp_scores: list[float] = list(r_stats_exp.get("exp_train_scores", ()))
                if world_size > 1:
                    gathered_scores: list[Any] = [None] * world_size
                    dist.all_gather_object(gathered_scores, local_exp_scores, group=pool_group)
                    all_exp_scores = [float(x) for sub in gathered_scores for x in (sub or ())]
                else:
                    all_exp_scores = local_exp_scores
                with league_lock:
                    league.record_exploiter_update(all_exp_scores)
                    exp_steps_now = league.exploiter_steps
                    grad_decision = league.exploiter_graduation_decision()
                    exp_win_wr = (
                        league.exploiter_window_winrate if league.exploiter_quality_gate else league.exploiter_winrate
                    )
                    exp_win_lb = league.exploiter_window_lb95
                    exp_win_n = (
                        league.exploiter_window_games if league.exploiter_quality_gate else league.exploiter_games
                    )
                if not args.exploiter_fixed_anchor and exp_steps_now % max(1, args.reg_update_interval // 2) == 0:
                    if _should_sync_reg_net(
                        exp_metrics,
                        max_kl=args.reg_sync_max_kl,
                        max_z_loss=args.reg_sync_max_z_loss,
                        device=device,
                        world_size=world_size,
                    ):
                        exploiter_reg_net.load_state_dict(exploiter_model.state_dict())
                    elif rank == 0:
                        print(
                            f"[V4-S2 WARN u{update:05d}] Skipped exploiter_reg_net sync "
                            f"(kl={exp_metrics['kl_to_reg']:.4f}, z={exp_metrics['z_loss']:.2f})",
                            flush=True,
                        )

                if grad_decision != "continue":
                    with league_lock:
                        league.exploiter_generation += 1
                        gen = league.exploiter_generation
                    if grad_decision in ("graduate_early", "graduate_cap"):
                        exp_path = (
                            args.out_dir / "snapshots" / f"exploiter_gen{gen:03d}_u{update:06d}.inference.safetensors"
                        )
                        if rank == 0:
                            save_v4_inference_safetensors(
                                exp_path, exploiter_model, card_ids=card_ids, **export_metadata
                            )
                            print(
                                f"[V7-Exploiter Graduate u{update:05d}] gen={gen} reason={grad_decision} "
                                f"steps={exp_steps_now} n={exp_win_n} wr={exp_win_wr * 100:.2f}% "
                                f"lb95={exp_win_lb * 100:.2f}% kl={exp_metrics['kl_to_reg']:.4f}",
                                flush=True,
                            )
                        if world_size > 1:
                            dist.barrier()
                        with league_lock:
                            league.register(
                                LeagueSnapshot(
                                    f"exploiter_gen{gen:03d}_u{update:06d}",
                                    "exploiter",
                                    update,
                                    str(exp_path),
                                    pinned=False,
                                    hole_patch_priority=league.hole_patch_prob > 0.0,
                                    grad_winrate=exp_win_wr,
                                )
                            )
                    elif rank == 0:
                        print(
                            f"[V7-Exploiter Discard u{update:05d}] gen={gen} reason={grad_decision} "
                            f"steps={exp_steps_now} n={exp_win_n} wr={exp_win_wr * 100:.2f}% "
                            f"lb95={exp_win_lb * 100:.2f}% (below quality gate, not added to pool)",
                            flush=True,
                        )
                    with league_lock:
                        league.exploiter_steps = 0
                        league.exploiter_wins = 0.0
                        league.exploiter_games = 0
                        league.exploiter_recent_scores.clear()
                        hist_snaps = [s for s in league.snapshots if s.role == "main"]
                    init_from_milestone = False
                    if args.exploiter_alt_init_milestone and gen % 2 == 1 and len(hist_snaps) >= 2:
                        milestone_snap = hist_snaps[len(hist_snaps) // 2]
                        if Path(milestone_snap.checkpoint_path).is_file():
                            m_loaded = build_v4_model_from_safetensors(
                                milestone_snap.checkpoint_path,
                                table,
                                card_ids_sha256=card_ids_sha256,
                                embedding_sha256=embedding_sha256,
                                device=device,
                            )
                            if m_loaded.config.transition_dim == cfg.transition_dim:
                                exploiter_model.load_state_dict(m_loaded.state_dict())
                                exploiter_reg_net.load_state_dict(m_loaded.state_dict())
                                init_from_milestone = True
                            del m_loaded
                    if not init_from_milestone:
                        exploiter_model.load_state_dict(model.state_dict())
                        exploiter_reg_net.load_state_dict(model.state_dict())
                    exploiter_critic.load_state_dict(critic.state_dict())
                    if exploiter_target_net is not None:
                        exploiter_target_net.load_state_dict(model.state_dict())
                    exploiter_optimizer.state.clear()
                if timing is not None:
                    timing.stop("exploiter")

            # 主策略更新步。
            in_critic_warmup = update <= critic_warmup_until
            saved_latest_here = update % args.checkpoint_interval == 0 or is_final_update
            save_archive_here = args.archive_checkpoint_interval > 0 and (
                update % args.archive_checkpoint_interval == 0 or is_final_update
            )
            drain_after_step = is_final_update or saved_latest_here or save_archive_here or next_step_runs_exp

            segment_lag = 0
            sampling_wall_ms = 0.0
            if dual_runner is not None:
                seg, segment_lag = dual_runner.consume_for_commit(update)
                rollout = seg.rollout
                r_stats = seg.stats
                sampling_wall_ms = seg.sampling_wall_ms
                if args.async_max_lag == 1 and not drain_after_step:
                    dual_runner.prefetch_for_commit(update + 1)
                _commit_staged_rollout_side_effects(
                    r_stats,
                    reservoir=reservoir,
                    online_ap_pool=online_ap_pool,
                    diagnostics=diagnostics,
                )
            else:
                rollout, r_stats = _collect_unroll(
                    pool,
                    main_episodes,
                    learner_model=model,
                    main_frozen_model=None,
                    snapshot_cache=snapshot_cache,
                    reservoir=reservoir,
                    league=league,
                    opp_mgr=opp_mgr,
                    exploiter_mode=False,
                    unroll_steps=args.unroll_steps,
                    temperature=args.temperature,
                    epsilon_chain=args.epsilon_chain,
                    proposal_mode=args.proposal_mode,
                    limit=args.limit,
                    beam_width=args.beam_width,
                    max_game_steps=args.max_game_steps,
                    max_forced=args.max_forced,
                    device=device,
                    use_bf16=use_bf16,
                    rng=rng,
                    torch_rng=torch_rng,
                    next_game_id=next_game_id,
                    diagnostics=diagnostics,
                    online_ap_pool=online_ap_pool,
                    online_consequence_pool=online_consequence_pool,
                    timing=timing,
                    error_log=args.out_dir / f"rejected_rank{rank}.jsonl" if relay is not None else None,
                    error_rules=rules,
                    deck_weights=deck_weights,
                    pipe0_prefetch=args.pipe0_prefetch,
                    prefetch_executor=prefetch_executor,
                    policy_version=policy_version,
                    league_lock=league_lock,
                    consequence_lock=consequence_lock,
                    rejection_ledger=rejection_ledger,
                )

            # 跨卡同步游戏统计与 PFSP 联赛胜负记录（按确定发局序去重回写，支持 draining，P0-4）。
            g_vec = torch.tensor(
                [
                    r_stats["completed_games"],
                    r_stats["error_games"],
                    r_stats["cap_games"],
                    r_stats["history_games"],
                    r_stats["exploiter_games"],
                ],
                dtype=torch.int64,
                device=device,
            )
            if world_size > 1:
                dist.all_reduce(g_vec, op=dist.ReduceOp.SUM)
            counters["completed_games"] += int(g_vec[0].item())
            counters["error_games"] += int(g_vec[1].item())
            counters["cap_games"] += int(g_vec[2].item())
            step_hist_games = int(g_vec[3].item())
            step_exp_games = int(g_vec[4].item())

            if league is not None:
                local_v2: list[tuple[int, int, str, float]] = r_stats.get("league_results_v2", [])
                if world_size > 1:
                    gathered_v2: list[list[tuple[int, int, str, float]]] = [None] * world_size  # type: ignore[list-item]
                    dist.all_gather_object(gathered_v2, local_v2)
                    all_v2 = [item for sub in gathered_v2 for item in sub]
                else:
                    all_v2 = local_v2
                if all_v2:
                    with league_lock:
                        league.record_results_ordered(all_v2)

            # 按需从三层互斥蓄水池抽样公开价值批次，并在多池分布式下执行并集质量密度修正（P0-5）。
            val_sample = None
            want_pub_res = (
                not in_critic_warmup
                and args.pub_value_mode != "onpolicy_vtrace"
                and args.pub_value_weight
                and update % args.pub_value_interval == 0
            )
            if want_pub_res:
                local_ready_res = int(reservoir.counts.sum()) >= 8
                local_mass = reservoir.active_mass() if local_ready_res else 0.0
                if local_ready_res:
                    val_sample = reservoir.sample(min(args.value_batch, int(reservoir.counts.sum())))
                if world_size > 1:
                    mass_t = torch.tensor([local_mass], dtype=torch.float64, device=device)
                    dist.all_reduce(mass_t, op=dist.ReduceOp.SUM)
                    active_total_mass = float(mass_t.item())
                    if val_sample is not None and active_total_mass > 0.0:
                        val_sample = reweight_distributed_rank_value_sample(
                            val_sample,
                            local_mass=local_mass,
                            active_total_mass=active_total_mass,
                            world_size=world_size,
                        )

            wean_steps = max(1, int(args.total_updates * args.bc_kl_wean_frac))
            bc_w = (
                args.bc_kl_weight * max(0.0, 1.0 - (update - 1) / wean_steps)
                if (bc_ref_net is not None and update <= wean_steps)
                else 0.0
            )
            if bc_ref_net is not None and update > wean_steps:
                bc_ref_net = None

            ap_batch = None
            if (
                all_pass_head is not None
                and args.all_pass_aux_weight > 0.0
                and not in_critic_warmup
                and update % args.all_pass_interval == 0
            ):
                if online_ap_pool is not None:
                    local_ready = 1 if online_ap_pool.total() >= args.online_all_pass_min_ready else 0
                    if world_size > 1:
                        ready_t = torch.tensor([local_ready], dtype=torch.int64, device=device)
                        dist.all_reduce(ready_t, op=dist.ReduceOp.MIN)
                        local_ready = int(ready_t.item())
                    if local_ready:
                        ap_batch = online_ap_pool.sample(
                            args.all_pass_batch, rng, min_ready=args.online_all_pass_min_ready
                        )
                    elif chain_sup_ds is not None:
                        ap_batch = chain_sup_ds.sample_all_pass(args.all_pass_batch, rng)
                elif chain_sup_ds is not None:
                    ap_batch = chain_sup_ds.sample_all_pass(args.all_pass_batch, rng)
            f_batch = None
            if (
                online_consequence_pool is not None
                and args.consequence_aux_weight > 0.0
                and not in_critic_warmup
                and update % args.consequence_interval == 0
            ):
                with consequence_lock if dual_runner is not None else contextlib.nullcontext():
                    local_ready = online_consequence_pool.total() >= args.consequence_min_ready
                if global_ready(local_ready, device):
                    with consequence_lock if dual_runner is not None else contextlib.nullcontext():
                        f_batch = online_consequence_pool.sample(args.consequence_batch)
            fk_batch = (
                chain_sup_ds.sample_forks(
                    args.fork_rank_batch,
                    random.Random((args.seed + update * 1_000_003) * world_size + rank) if relay is not None else rng,
                )
                if (
                    chain_sup_ds is not None
                    and args.fork_rank_weight > 0.0
                    and not in_critic_warmup
                    and update % args.fork_rank_interval == 0
                )
                else None
            )

            metrics = run_chunked_rnad_update(
                model,
                reg_net,
                critic,
                optimizer,
                rollout,
                device=device,
                chunk_steps=args.learner_chunk_steps,
                use_bf16=use_bf16,
                policy_mode=args.policy_mode,
                eta=args.rnad_eta,
                neurd_p_min=args.neurd_p_min,
                log_ratio_clip=args.log_ratio_clip,
                vtrace_value_clip=args.vtrace_value_clip,
                adv_clip=args.adv_clip,
                neg_prob_floor=args.neg_prob_floor,
                detach_z=detach_z,
                policy_card_id_dropout=args.policy_card_id_dropout,
                entropy_coef=args.entropy_coef,
                z_weight=args.z_loss_weight,
                logit_l2_weight=args.logit_l2_weight,
                bc_ref_net=bc_ref_net,
                bc_kl_weight=bc_w,
                value_sample=val_sample,
                pub_value_mode=args.pub_value_mode,
                pub_vtrace_weight=args.pub_vtrace_weight,
                pub_value_weight=args.pub_value_weight,
                pub_value_smoothing=args.pub_value_smoothing,
                pub_value_interval=args.pub_value_interval,
                update=update,
                critic_warmup=in_critic_warmup,
                grad_clip=args.grad_clip,
                stage2_compiler=stage2_compiler,
                timing=timing,
                all_pass_head=all_pass_head,
                all_pass_optimizer=all_pass_optimizer,
                all_pass_samples=ap_batch,
                all_pass_weight=args.all_pass_aux_weight,
                consequence_head=consequence_head,
                consequence_optimizer=consequence_optimizer,
                consequence_samples=f_batch,
                consequence_weight=args.consequence_aux_weight,
                consequence_shared_scale=shared_scale,
                provably_lost_pub_weight=args.provably_lost_pub_weight,
                fork_samples=fk_batch,
                fork_rank_weight=args.fork_rank_weight,
                keep_k_chunks=args.keep_k_chunks,
                denominator_mode=args.denominator_mode,
                logical_shards=args.logical_shards,
            )

            public_updated = not in_critic_warmup
            if dual_runner is not None:
                policy_version = dual_runner.complete_step(
                    update,
                    learner_model=model,
                    public_policy_updated=public_updated,
                    training_stream=train_stream,
                )
            elif public_updated:
                policy_version += 1

            ess_reduced = reduce_learner_ess_diagnostics(metrics, device=device, world_size=world_size)
            metrics.update(ess_reduced)
            lag_reg_monitor.record(
                update=update,
                lag=segment_lag,
                chain_ess=metrics["global_learner_chain_ess"],
                kl_to_reg=metrics["kl_to_reg"],
                vtrace_adv_mass_lost=metrics["vtrace_adv_mass_lost"],
                p99_abs_log_ratio=metrics["p99_abs_log_ratio"],
            )
            if (
                rank == 0
                and metrics["global_learner_chain_count"] >= 32.0
                and metrics["global_learner_chain_ess"] < args.min_learner_chain_ess
            ):
                print(
                    f"[V4-S2 P0-3 WARN u{update:05d}] global_learner_chain_ess="
                    f"{metrics['global_learner_chain_ess']:.4f} < {args.min_learner_chain_ess:.2f} "
                    f"(lag={segment_lag}, n={int(metrics['global_learner_chain_count'])})",
                    flush=True,
                )

            if timing is not None:
                l_t = timing.metrics()
                s_t = r_stats.get("sampling_timing")
                if s_t is not None:
                    for ph in (
                        "rollout_rust",
                        "rollout_adapt_h2d",
                        "rollout_gpu_fwd",
                        "rollout_snapshot_copy",
                        "rollout_split_records",
                        "rollout_decoder_ms",
                    ):
                        if ph in s_t:
                            l_t[ph] = float(s_t[ph])
                    l_t["sampling_stream_wall_ms"] = round(sampling_wall_ms, 3)
                    l_t["step_overlapped_wall_ms"] = round((time.perf_counter() - step_wall_t0) * 1000.0, 3)
                dec_ms = float(l_t.get("rollout_decoder_ms", 0.0))
                denom_wall = float(l_t.get("step_overlapped_wall_ms", l_t["update_ms"]))
                l_t["rollout_decoder_share_pct"] = round(100.0 * dec_ms / max(denom_wall, 1e-6), 3)
                if "learner_decoder_ms" in l_t:
                    l_t["learner_decoder_share_pct"] = round(
                        100.0 * l_t["learner_decoder_ms"] / max(denom_wall, 1e-6), 3
                    )
                timing_row = {"update": update, "lag": segment_lag, **l_t}
                if stage2_compiler is not None:
                    from torch._dynamo.utils import counters as dynamo_counters

                    timing_row["dynamo_unique_graphs"] = dynamo_counters["stats"]["unique_graphs"]
                with profile_path.open("a", encoding="utf-8") as profile_file:
                    profile_file.write(json.dumps(timing_row) + "\n")

            if update % args.reg_update_interval == 0:
                if _should_sync_reg_net(
                    metrics,
                    max_kl=args.reg_sync_max_kl,
                    max_z_loss=args.reg_sync_max_z_loss,
                    device=device,
                    world_size=world_size,
                ):
                    reg_net.load_state_dict(model.state_dict())
                    reg_sync_skip_streak = 0
                else:
                    reg_sync_skip_streak += 1
                    if rank == 0:
                        print(
                            f"[V4-S2 WARN u{update:05d}] Skipped reg_net sync to keep healthy anchor "
                            f"(streak={reg_sync_skip_streak}, "
                            f"kl={metrics['kl_to_reg']:.4f}, z={metrics['z_loss']:.2f})",
                            flush=True,
                        )

            if update % args.snapshot_interval == 0 or is_final_update:
                snap_path = args.out_dir / "snapshots" / f"rnad_u{update:06d}.inference.safetensors"
                if rank == 0:
                    save_v4_inference_safetensors(snap_path, model, card_ids=card_ids, **export_metadata)
                    save_v4_inference_safetensors(latest_inf, model, card_ids=card_ids, **export_metadata)
                if world_size > 1:
                    dist.barrier()
                if league is not None:
                    with league_lock:
                        league.register(LeagueSnapshot(f"main_u{update:06d}", "main", update, str(snap_path)))

            if saved_latest_here or save_archive_here:
                if dual_runner is not None and dual_runner.in_flight_count != 0:
                    raise RuntimeError("P0-6 violation: checkpoint triggered with non-drained in-flight rollout")
                f_state = None
                if online_consequence_pool is not None:
                    assert consequence_head is not None and consequence_optimizer is not None
                    f_state = _consequence_state(
                        online_consequence_pool, consequence_head, consequence_optimizer, world_size
                    )
                rank_pools = _gather_rank_pools(
                    reservoir,
                    online_ap_pool,
                    update=update,
                    rank=rank,
                    world_size=world_size,
                    group=pool_group,
                )
                if rank == 0:
                    checkpoint_meta: dict[str, Any] = {
                        **metadata,
                        **transition_metadata,
                        "pack_sha256": pack_sha256,
                        "world_size": world_size,
                        "rank_pools": rank_pools,
                        "critic_warmup_until": critic_warmup_until,
                        "exploiter_budget": exp_budget,
                        "action_rules": rules.metadata(),
                        "denominator_mode": args.denominator_mode,
                        "denominator_version": denom_version,
                        "async_dual_stream": bool(args.async_dual_stream),
                        "async_max_lag": int(args.async_max_lag),
                        "policy_version": int(policy_version),
                        "rejection_ledger": rejection_ledger.summary_dict(),
                    }
                    if isinstance(opp_mgr, RoleDeficitScheduler):
                        checkpoint_meta["role_scheduler"] = opp_mgr.metrics()
                    if relay is not None:
                        checkpoint_meta["v5_relay"] = asdict(relay)
                    if g2_enabled or relay is not None:
                        checkpoint_meta["use_deck_summary"] = cfg.use_deck_summary
                    ckpt_kwargs = dict(
                        update=update,
                        tier=args.tier,
                        model=model,
                        critic=critic,
                        reg_net=reg_net,
                        optimizer=optimizer,
                        exploiter_model=exploiter_model,
                        exploiter_critic=exploiter_critic,
                        exploiter_reg_net=exploiter_reg_net,
                        exploiter_optimizer=exploiter_optimizer,
                        exploiter_target_net=exploiter_target_net,
                        all_pass_head=all_pass_head,
                        all_pass_optimizer=all_pass_optimizer,
                        consequence_aux=f_state,
                        league=league,
                        counters=counters,
                        metadata=checkpoint_meta,
                    )
                    if saved_latest_here:
                        _save_stage2_checkpoint(latest_ckpt, **ckpt_kwargs)
                    if save_archive_here:
                        archive_path = args.out_dir / "checkpoints" / f"ckpt_u{update:06d}.pt"
                        archive_path.parent.mkdir(parents=True, exist_ok=True)
                        if saved_latest_here:
                            archive_tmp = archive_path.with_suffix(".pt.tmp")
                            shutil.copy2(latest_ckpt, archive_tmp)
                            os.replace(archive_tmp, archive_path)
                        else:
                            _save_stage2_checkpoint(archive_path, **ckpt_kwargs)
                    del ckpt_kwargs, checkpoint_meta
                del rank_pools
                if world_size > 1:
                    dist.barrier()

            window_samples += args.num_envs * args.unroll_steps * world_size
            if update % args.log_interval == 0 or is_final_update:
                now = time.perf_counter()
                sps = window_samples / max(now - t_window, 1e-6)
                t_window = now
                window_samples = 0
                # 接力统计只计学习者。先跨进程求和，再算比例和 ESS，避免平均分卡比例。
                log_diag = diagnostics
                if (relay is not None or args.async_dual_stream) and world_size > 1:
                    totals = torch.tensor(list(asdict(diagnostics).values()), dtype=torch.float64, device=device)
                    dist.all_reduce(totals)
                    log_diag = ChainDiagnostics(*totals.tolist())
                if rank == 0:
                    peak_vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                    c_diag = log_diag.metrics()
                    row = {
                        "update": update,
                        "phase": "critic_warmup" if in_critic_warmup else "rnad",
                        "world_size": world_size,
                        "denominator_version": denom_version,
                        "async_dual_stream": bool(args.async_dual_stream),
                        "lag": segment_lag,
                        "policy_version": policy_version,
                        "lr": lr,
                        **({"reranker_lr": lr * reranker_mult, "detach_z": detach_z} if cfg.transition_dim else {}),
                        "eta": args.rnad_eta,
                        "samples_per_sec": round(sps, 1),
                        "peak_vram_gb": round(peak_vram, 2),
                        "completed_games": counters["completed_games"],
                        "error_games": counters["error_games"],
                        "cap_games": counters["cap_games"],
                        "history_games": step_hist_games,
                        "exploiter_games": step_exp_games,
                        "league_snapshots": len(league.snapshots) if league is not None else 0,
                        "league_draining": len(league.draining_snapshots) if league is not None else 0,
                        "exploiter_generation": league.exploiter_generation if league is not None else 0,
                        "reservoir_counts": reservoir.counts.tolist(),
                        **({"online_all_pass_counts": online_ap_pool.counts()} if online_ap_pool is not None else {}),
                        **({"role_scheduler": opp_mgr.metrics()} if isinstance(opp_mgr, RoleDeficitScheduler) else {}),
                        **{k: round(v, 5) for k, v in metrics.items()},
                        **{k: round(v, 4) for k, v in c_diag.items()},
                    }
                    f_log = ""
                    if relay is not None:
                        row.update(
                            v5_stage=relay.name,
                            stage_update=update - relay.origin,
                            consequence_shared_scale=shared_scale,
                        )
                    if online_consequence_pool is not None:
                        row["online_consequence_counts"] = online_consequence_pool.counts()
                        row["online_consequence_stats"] = dict(online_consequence_pool.stats)
                        row["consequence_batch"] = len(f_batch) if f_batch else 0
                        f_log = (
                            f" loss_consequence_aux={row['loss_consequence_aux']:.5f}"
                            f" F={row['online_consequence_counts']}"
                        )
                    if cfg.use_deck_summary:
                        row["deck_gate"] = float(model.encoder.deck_gate.detach())
                        f_log += f" gate={row['deck_gate']:.6g}"
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(
                        f"[V4-S2 u{update:05d}/{args.total_updates} {row['phase']} lag={segment_lag}] "
                        f"sps={row['samples_per_sec']:.0f} games={counters['completed_games']} "
                        f"err={counters['error_games']} cap={counters['cap_games']} "
                        f"loss={row['loss_total']:.3f} (pol={row['loss_policy']:.3f} "
                        f"priv={row['loss_v_priv']:.3f} pub={row['loss_v_pub']:.3f}) "
                        f"ent={row['entropy']:.3f} kl={row['kl_to_reg']:.4f} "
                        f"z={row['z_loss']:.2f} l_ess={row['global_learner_chain_ess']:.4f} "
                        f"ess={row['ess']:.1f} expG={row['exploiter_generation']} vram={peak_vram:.2f}G{f_log}",
                        flush=True,
                    )
            if wall_budget_reached:
                break

        if rank == 0:
            elapsed = time.perf_counter() - t_start
            summary = {
                "feat_abi_version": "feat4",
                "tier": args.tier,
                "parameters": num_params,
                "world_size": world_size,
                "denominator_mode": args.denominator_mode,
                "denominator_version": denom_version,
                "async_dual_stream": bool(args.async_dual_stream),
                "async_max_lag": int(args.async_max_lag),
                "pipe0_prefetch": bool(args.pipe0_prefetch),
                "threaded_prefetch": args.threaded_prefetch,
                "all_pass_head": all_pass_head is not None,
                "keep_k_chunks": int(args.keep_k_chunks),
                "policy_version": int(policy_version),
                "total_updates": final_update,
                "target_total_updates": args.total_updates,
                "wall_budget_reached": args.max_wall_seconds > 0.0 and final_update < args.total_updates,
                "gpu_hours": round(elapsed * world_size / 3600.0, 4),
                "completed_games": counters["completed_games"],
                "error_games": counters["error_games"],
                "cap_games": counters["cap_games"],
                "league_snapshots": len(league.snapshots) if league is not None else 0,
                "league_draining": len(league.draining_snapshots) if league is not None else 0,
                "exploiter_generation": league.exploiter_generation if league is not None else 0,
                "lag_reg_monitor": lag_reg_monitor.summary_dict(),
                "rejection_ledger": rejection_ledger.summary_dict(),
                **({"role_scheduler": opp_mgr.metrics()} if isinstance(opp_mgr, RoleDeficitScheduler) else {}),
                "elapsed_seconds": round(elapsed, 2),
                "latest_checkpoint": str(latest_ckpt),
                "inference_weights": str(latest_inf),
                "pack_sha256": pack_sha256,
                "action_rules": rules.metadata(),
                **metadata,
                **transition_metadata,
            }
            if relay is not None:
                summary["v5_relay"] = asdict(relay)
            if g2_enabled:
                summary.update(
                    use_deck_summary=cfg.use_deck_summary,
                    online_consequence=args.online_consequence,
                    critic_warmup_until=critic_warmup_until,
                )
            (args.out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"[V4-Stage2 Complete] u{final_update} elapsed={elapsed:.1f}s", flush=True)
    except BaseException as exc:
        if dual_runner is not None:
            dual_runner.fault_channel.trigger(exc, source="training_stream")
        raise
    finally:
        if dual_runner is not None:
            dual_runner.close()
        if prefetch_executor is not None:
            prefetch_executor.shutdown(wait=True, cancel_futures=True)
        cleanup_distributed()


if __name__ == "__main__":
    main()
