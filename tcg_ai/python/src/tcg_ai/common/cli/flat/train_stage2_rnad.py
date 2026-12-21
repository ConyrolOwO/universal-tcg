"""Stage 2 非对称 R-NaD、完整对局监督与分角色 PFSP 联赛训练入口"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist

from tcg_ai.common.cli.flat import bridge
from tcg_ai.common.cli.sampling import (
    AI_ROOT,
    ALLOC_KEYS,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    PUB_KEYS,
    append_jsonl,
    build_allocate_decisions,
    build_pointer_decisions,
    capture_rng_state,
    cleanup_distributed,
    init_distributed,
    load_card_table,
    load_public_net_from_weights,
    make_artifact_metadata,
    make_lr_scheduler,
    pack_allocate_actions,
    pack_pointer_traces,
    restore_rng_state,
    save_checkpoint,
    save_json,
)
from tcg_ai.common.features.contracts import (
    ChoiceSchemaKind,
    ModelConfig,
    PrivilegedObsBatch,
    PublicObsBatch,
    TerminalStatus,
    validate_abi_metadata,
)
from tcg_ai.common.inference.service import PublicInferenceService
from tcg_ai.common.models.graph_policy.network import TcgPolicyValueNet
from tcg_ai.common.training.league.league import LeagueSnapshot, PFSPLeague
from tcg_ai.common.training.learner.rnad import RNaDConfig
from tcg_ai.common.training.learner.tempo import backfill_aux_tempo, classify_terminal, terminal_outcomes
from tcg_ai.common.training.rollout.runner import TrainingBundle

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from tcg_ai.common.features.card_table import CardFeatureTable
    from tcg_ai.common.features.contracts import ArtifactAbiMetadata
    from tcg_ai.common.inference.service import SetActionTrace

_DEFAULT_LR = 1.5e-4
_COMPLETED_SAMPLES_PER_GAME = 16
_SNAPSHOT_CACHE_SIZE = 32
_SNAPSHOT_CPU_CACHE_SIZE = 96


def parse_args() -> argparse.Namespace:
    """解析 Stage 2 R-NaD 训练参数

    Returns:
        完成范围校验的命令行参数。
    """
    parser = argparse.ArgumentParser(description="Stage 2 非对称 R-NaD + PFSP League 自博弈训练")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v3_tiny.yaml")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--init-checkpoint", type=Path, help="Stage 1 BC 初始断点")
    parser.add_argument("--reset-priv-critic", action="store_true", help="初始化特权 Critic 并执行预热")
    parser.add_argument("--critic-warmup-updates", type=int, default=40)
    parser.add_argument("--resume", type=Path, help="Stage 2 续训断点")
    parser.add_argument("--num-envs", type=int, default=36, help="每卡并发环境数")
    parser.add_argument("--unroll-steps", type=int, default=16)
    parser.add_argument("--total-updates", type=int, default=50)
    parser.add_argument("--lr", type=float, help="显式指定时覆盖断点学习率，默认 1.5e-4")
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--rnad-eta", type=float, default=0.20)
    parser.add_argument("--policy-mode", default="vtrace_pg", choices=["vtrace_pg", "neurd"])
    parser.add_argument("--neurd-p-min", type=float, default=0.05)
    parser.add_argument("--bc-kl-wean-frac", type=float, default=0.05)
    parser.add_argument("--reg-update-interval", type=int, default=100)
    parser.add_argument("--snapshot-interval", type=int, default=25)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=1.0)
    league_mode = parser.add_mutually_exclusive_group()
    league_mode.add_argument("--enable-league", dest="enable_league", action="store_true", default=None)
    league_mode.add_argument("--disable-league", dest="enable_league", action="store_false")
    parser.add_argument("--exploiter-update-ratio", type=float)
    parser.add_argument("--exploiter-reset-interval", type=int, default=100)
    parser.add_argument(
        "--active-history-opponents",
        type=int,
        default=2,
        help="每卡同时驻留的活跃历史对手槽位数（0 表示不限每槽独立抽样，默认 2 以消除多快照微批碎片）",
    )
    parser.add_argument(
        "--active-opponent-refresh-games",
        type=int,
        default=16,
        help="每个角色累计开局多少场后按 PFSP 分布轮换一个活跃对手槽位",
    )
    parser.add_argument("--pub-vtrace-mix", type=float)
    parser.add_argument("--z-loss-weight", type=float)
    parser.add_argument("--logit-l2-weight", type=float)
    parser.add_argument("--expose-mulligan", action="store_true")
    parser.add_argument("--use-checkpoint", action="store_true", help="开启 Learner 前向梯度检查点")
    parser.add_argument("--learner-chunk-steps", type=int, default=2)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()
    if (
        min(
            args.num_envs,
            args.unroll_steps,
            args.total_updates,
            args.reg_update_interval,
            args.snapshot_interval,
            args.log_interval,
            args.learner_chunk_steps,
            args.exploiter_reset_interval,
            args.active_opponent_refresh_games,
        )
        < 1
        or args.active_history_opponents < 0
    ):
        parser.error("环境数、步数与更新间隔必须为正数")
    if not all(
        ratio is None or 0.0 <= ratio <= 1.0
        for ratio in (args.warmup_frac, args.min_lr_ratio, args.exploiter_update_ratio, args.pub_vtrace_mix)
    ):
        parser.error("调度比例、公开 V-trace 混合和克星更新比例必须在 [0, 1] 内")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("--lr 必须为有限正数")
    for value in (args.z_loss_weight, args.logit_l2_weight):
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error("z-loss 和 logit L2 权重必须为有限非负数")
    return args


def _gather_rank_state(local: dict[str, Any], rank: int, world_size: int) -> list[dict[str, Any]] | None:
    if world_size == 1:
        return [local]
    states = [{} for _ in range(world_size)] if rank == 0 else None
    dist.gather_object(local, states, dst=0)
    return states


def _all_results(local: list[tuple[str, float]], world_size: int) -> list[tuple[str, float]]:
    if world_size == 1:
        return local
    gathered: list[list[tuple[str, float]]] = [[] for _ in range(world_size)]
    dist.all_gather_object(gathered, local)
    return [result for results in gathered for result in results]


@dataclass(frozen=True)
class _Match:
    opponent_id: str
    main_seat: int
    checkpoint: str | None = None


@dataclass
class _GameBuffer:
    public_score_features: list[np.ndarray] = field(default_factory=list)
    viewers: list[int] = field(default_factory=list)
    rows: list[tuple[int, dict[str, np.ndarray]]] = field(default_factory=list)

    def append(self, raw: dict[str, Any], slot: int, rng: random.Random) -> None:
        index = len(self.viewers)
        # 完整公开观测按固定容量蓄水池抽样，时序只保存回合和比分。
        self.public_score_features.append(raw["global_feat"][slot, :6].copy())
        self.viewers.append(int(raw["acting_seat"][slot]))
        replace_index = index if index < _COMPLETED_SAMPLES_PER_GAME else rng.randrange(index + 1)
        if replace_index >= _COMPLETED_SAMPLES_PER_GAME:
            return
        row = {name: raw[name][slot].copy() for name in (*PUB_KEYS, *ALLOC_KEYS)}
        if replace_index == len(self.rows):
            self.rows.append((index, row))
        else:
            self.rows[replace_index] = (index, row)


@dataclass
class _CompletedPublic:
    rows: list[dict[str, np.ndarray]] = field(default_factory=list)
    outcomes: list[np.ndarray] = field(default_factory=list)
    outcome_masks: list[np.ndarray] = field(default_factory=list)
    aux_targets: list[np.ndarray] = field(default_factory=list)
    aux_masks: list[np.ndarray] = field(default_factory=list)

    def finish(self, game: _GameBuffer, status: TerminalStatus, winner: int | None, terminal_turn: int) -> None:
        indices = [index for index, _ in game.rows]
        viewers = np.asarray(game.viewers, dtype=np.int64)
        scores, valid = terminal_outcomes(viewers[indices], status, winner)
        aux, aux_mask = backfill_aux_tempo(np.stack(game.public_score_features), viewers, status, winner, terminal_turn)
        self.rows.extend(row for _, row in game.rows)
        self.outcomes.append(scores)
        self.outcome_masks.append(valid)
        self.aux_targets.append(aux[indices])
        self.aux_masks.append(aux_mask[indices])

    def learner_inputs(self, device: torch.device) -> dict[str, Any]:
        if not self.rows:
            return {}
        raw = {name: np.stack([row[name] for row in self.rows]) for name in self.rows[0]}
        return {
            "completed_pub": PublicObsBatch.from_bridge_dict(raw, device=device),
            "completed_outcomes": torch.as_tensor(np.concatenate(self.outcomes), device=device),
            "completed_outcome_mask": torch.as_tensor(np.concatenate(self.outcome_masks), device=device),
            "completed_aux_target": torch.as_tensor(np.concatenate(self.aux_targets), device=device),
            "completed_aux_mask": torch.as_tensor(np.concatenate(self.aux_masks), device=device),
        }


class _SnapshotCache:
    """单编译推理槽位 + 双层 GPU/CPU 权重张量缓存（0.08ms 级热切快照，全冻结对手复用同一编译图）"""

    def __init__(
        self,
        config: ModelConfig,
        card_table: CardFeatureTable,
        metadata: ArtifactAbiMetadata,
        device: torch.device,
        *,
        compile_net: bool = False,
    ) -> None:
        self.config = config
        self.card_table = card_table
        self.metadata = metadata
        self.device = device
        self.runner_net = TcgPolicyValueNet(config.for_inference(), card_table).to(device).eval()
        if compile_net:
            self.runner_net.enable_compile()
        self.runner_service = PublicInferenceService(self.runner_net, device)
        state = self.runner_net.state_dict()
        self._state_keys = tuple(state.keys())
        self._dst_tensors = tuple(state.values())
        self._loaded_path: str | None = None
        self.gpu_states: OrderedDict[str, tuple[torch.Tensor, ...]] = OrderedDict()
        self.cpu_states: OrderedDict[str, tuple[torch.Tensor, ...]] = OrderedDict()

    def _apply_tensors(self, src: tuple[torch.Tensor, ...]) -> None:
        with torch.no_grad():
            if self.device.type == "cuda":
                torch._foreach_copy_(self._dst_tensors, src)
            else:
                for dst_t, src_t in zip(self._dst_tensors, src, strict=True):
                    dst_t.copy_(src_t)

    def get(self, path: str) -> PublicInferenceService:
        if path == self._loaded_path:
            if path in self.gpu_states:
                self.gpu_states.move_to_end(path)
            return self.runner_service

        if path in self.gpu_states:
            self.gpu_states.move_to_end(path)
            self._apply_tensors(self.gpu_states[path])
            self._loaded_path = path
            return self.runner_service

        if path in self.cpu_states:
            self.cpu_states.move_to_end(path)
            gpu_tensors = tuple(t.to(self.device, non_blocking=True) for t in self.cpu_states[path])
        else:
            loaded = load_public_net_from_weights(
                self.config, self.card_table, Path(path), self.device, expected_metadata=self.metadata
            )
            loaded_state = loaded.state_dict()
            if tuple(loaded_state.keys()) != self._state_keys:
                raise RuntimeError(f"冻结快照状态字典键集合与推理槽位不一致: {path}")
            gpu_tensors = tuple(t.detach().to(self.device) for t in loaded_state.values())
            cpu_tensors = tuple(t.detach().cpu() for t in gpu_tensors)
            if len(self.cpu_states) >= _SNAPSHOT_CPU_CACHE_SIZE:
                self.cpu_states.popitem(last=False)
            self.cpu_states[path] = cpu_tensors

        if len(self.gpu_states) >= _SNAPSHOT_CACHE_SIZE:
            self.gpu_states.popitem(last=False)
        self.gpu_states[path] = gpu_tensors
        self._apply_tensors(gpu_tensors)
        self._loaded_path = path
        return self.runner_service


class _ActiveOpponentPool:
    """按 rank 池化活跃冻结对手槽位：严格保持 PFSP 边际概率的同时避免每步数十路微型前向"""

    def __init__(self, max_history: int, refresh_games: int) -> None:
        self.max_history = max_history
        self.refresh_games = max(1, refresh_games)
        self.history_slots: list[LeagueSnapshot] = []
        self.exploiter_slot: LeagueSnapshot | None = None
        self._history_matches = 0
        self._exploiter_matches = 0
        self._history_cursor = 0

    def sample_match(self, league: PFSPLeague, rng: random.Random) -> _Match:
        main_seat = rng.randrange(2)
        if self.max_history <= 0:
            opponent_id = league.sample_opponent(rng)
            if opponent_id == "self":
                return _Match("self", main_seat)
            snap = next(s for s in league.snapshots if s.snapshot_id == opponent_id)
            return _Match(opponent_id, main_seat, snap.checkpoint_path)

        u = rng.random()
        if u < league.self_play_prob:
            return _Match("self", main_seat)

        live_by_id = {s.snapshot_id: s for s in league.snapshots}
        if u >= league.self_play_prob + league.history_prob:
            snap = self._pick_exploiter(league, live_by_id, rng)
            if snap is not None:
                return _Match(snap.snapshot_id, main_seat, snap.checkpoint_path)

        snap = self._pick_history(league, live_by_id, rng)
        if snap is None:
            return _Match("self", main_seat)
        return _Match(snap.snapshot_id, main_seat, snap.checkpoint_path)

    def _pick_history(
        self,
        league: PFSPLeague,
        live_by_id: dict[str, LeagueSnapshot],
        rng: random.Random,
    ) -> LeagueSnapshot | None:
        self.history_slots = [live_by_id[s.snapshot_id] for s in self.history_slots if s.snapshot_id in live_by_id]
        while len(self.history_slots) < self.max_history:
            drawn = league.sample_role_opponent("main", rng)
            if drawn is None:
                return None
            self.history_slots.append(drawn)
        self._history_matches += 1
        if self._history_matches % self.refresh_games == 0:
            drawn = league.sample_role_opponent("main", rng)
            if drawn is not None:
                slot = self._history_cursor % len(self.history_slots)
                self.history_slots[slot] = drawn
                self._history_cursor += 1
        return rng.choice(self.history_slots)

    def _pick_exploiter(
        self,
        league: PFSPLeague,
        live_by_id: dict[str, LeagueSnapshot],
        rng: random.Random,
    ) -> LeagueSnapshot | None:
        if self.exploiter_slot is not None and self.exploiter_slot.snapshot_id not in live_by_id:
            self.exploiter_slot = None
        if self.exploiter_slot is None:
            self.exploiter_slot = league.sample_role_opponent("exploiter", rng)
            if self.exploiter_slot is None:
                return None
        self._exploiter_matches += 1
        if self._exploiter_matches % self.refresh_games == 0:
            drawn = league.sample_role_opponent("exploiter", rng)
            if drawn is not None:
                self.exploiter_slot = drawn
        return self.exploiter_slot


def _choose_opponents(
    obs: PublicObsBatch,
    pool: Any,
    matches: list[_Match],
    learner: PublicInferenceService,
    opponent_for: Callable[[_Match], PublicInferenceService],
    temperature: float,
) -> tuple[list[tuple[str, object]], torch.Tensor, list[SetActionTrace | None], np.ndarray]:
    groups: dict[str, list[int]] = {}
    actor_mask = np.asarray(
        [
            match.opponent_id == "self" or seat == match.main_seat
            for seat, match in zip(obs.acting_seat.tolist(), matches, strict=True)
        ],
        dtype=bool,
    )
    for slot, match in enumerate(matches):
        key = "self" if actor_mask[slot] else match.opponent_id
        groups.setdefault(key, []).append(slot)
    actions: list[tuple[str, object]] = [("option", 0)] * len(matches)
    traces: list[SetActionTrace | None] = [None] * len(matches)
    logp = torch.zeros(len(matches), device=learner.device, dtype=torch.float32)
    for opponent_id, slots in groups.items():
        service = learner if opponent_id == "self" else opponent_for(matches[slots[0]])
        indices = torch.as_tensor(slots, device=learner.device)
        subgroup = obs
        if len(slots) != len(matches):
            subset = {
                desc.name: value.index_select(0, indices) if (value := getattr(obs, desc.name)) is not None else None
                for desc in fields(obs)
            }
            subgroup = PublicObsBatch(**subset)
        group_traces: list[SetActionTrace | None] = []
        group_actions, group_logp, _ = service.select_batch_actions(
            subgroup, temperature=temperature, pool=pool, slot_ids=slots, action_trace=group_traces
        )
        logp.index_copy_(0, indices, group_logp)
        for slot, action, trace in zip(slots, group_actions, group_traces, strict=True):
            actions[slot] = action
            traces[slot] = trace
    return actions, logp, traces, actor_mask


class _Rollout:
    def __init__(
        self,
        pool: Any,
        n_slots: int,
        num_decks: int,
        rng: random.Random,
        next_seed: int,
        pick_match: Callable[[], _Match],
    ) -> None:
        self.pool = pool
        self.num_decks = num_decks
        self.rng = rng
        self.next_seed = next_seed
        self.pick_match = pick_match
        self.matches = [_Match("self", 0)] * n_slots
        self.games = [_GameBuffer() for _ in range(n_slots)]
        self.completed = 0
        self.errors = 0
        self.caps = 0
        self.reset(range(n_slots))

    def reset(self, slots: Iterable[int]) -> None:
        reset_queue = []
        for slot in slots:
            self.matches[slot] = self.pick_match()
            self.games[slot] = _GameBuffer()
            deck_a = self.rng.randrange(self.num_decks)
            deck_b = self.rng.randrange(self.num_decks)
            reset_queue.append((slot, deck_a, deck_b, self.next_seed, 0, 0))
            self.next_seed += 1
        if reset_queue:
            self.pool.reset_slots(reset_queue)

    def collect(
        self,
        steps: int,
        learner: PublicInferenceService,
        opponent_for: Callable[[_Match], PublicInferenceService],
        temperature: float,
    ) -> tuple[dict[str, Any], list[tuple[str, float]], tuple[int, int, int, int]]:
        device = learner.device
        n_slots = len(self.matches)
        indices = np.arange(n_slots)
        trajectory = {name: [] for name in ("traj_pub", "traj_priv", "pointer_decisions", "allocate_decisions")}
        tensors = {
            name: []
            for name in (
                "actions",
                "behavior_logp",
                "raw_rewards",
                "dones",
                "acting_seats",
                "actor_mask",
                "policy_mask",
                "loss_mask",
            )
        }
        completed = _CompletedPublic()
        results: list[tuple[str, float]] = []
        set_steps = ordered_steps = allocate_steps = 0

        learner.net.eval()
        for _ in range(steps):
            raw = self.pool.observe_public()
            obs = PublicObsBatch.from_bridge_dict(raw, device)
            priv = PrivilegedObsBatch.from_bridge_dict(self.pool.observe_privileged(), device)
            actions, logp, traces, actor_mask = _choose_opponents(
                obs, self.pool, self.matches, learner, opponent_for, temperature
            )
            for slot in range(n_slots):
                if not raw["done"][slot]:
                    self.games[slot].append(raw, slot, self.rng)
            step = self.pool.step(actions)
            r0, r1 = step["reward_seat_0"], step["reward_seat_1"]
            errors = np.asarray([error is not None for error in step["errors"]])
            dones = step["done"] | errors
            valid = ~raw["done"] & ~errors
            schema = raw["choice_schema_kind"]
            pointers = build_pointer_decisions(
                pack_pointer_traces(
                    [trace if ok else None for trace, ok in zip(traces, valid, strict=True)],
                    schema == ChoiceSchemaKind.ORDERED,
                    width=0,
                ),
                indices,
                device,
            )
            allocations = build_allocate_decisions(
                {
                    **raw,
                    "choice_schema_kind": np.where(valid, schema, ChoiceSchemaKind.OPTION),
                    "teacher_alloc_target": pack_allocate_actions(
                        [action if ok else ("option", 0) for action, ok in zip(actions, valid, strict=True)]
                    ),
                },
                indices,
                device,
            )
            set_steps += int(((schema == ChoiceSchemaKind.SET) & valid).sum())
            ordered_steps += int(((schema == ChoiceSchemaKind.ORDERED) & valid).sum())
            allocate_steps += int(((schema == ChoiceSchemaKind.ALLOCATE) & valid).sum())
            trajectory["traj_pub"].append(obs)
            trajectory["traj_priv"].append(priv)
            trajectory["pointer_decisions"].append(pointers)
            trajectory["allocate_decisions"].append(allocations)
            for name, values in (
                ("actions", [int(payload) if kind == "option" else 0 for kind, payload in actions]),
                ("behavior_logp", logp),
                ("raw_rewards", np.where(raw["acting_seat"] == 0, r0, r1)),
                ("dones", dones),
                ("acting_seats", obs.acting_seat),
                ("actor_mask", actor_mask),
                ("policy_mask", schema == ChoiceSchemaKind.OPTION),
                ("loss_mask", valid),
            ):
                tensors[name].append(torch.as_tensor(values, device=device))

            reset_slots = np.flatnonzero(dones).tolist()
            for slot in reset_slots:
                status, winner = classify_terminal(
                    bool(dones[slot]),
                    step["errors"][slot],
                    float(r0[slot]),
                    float(r1[slot]),
                    int(step["total_decisions"][slot]),
                )
                if status is TerminalStatus.ENGINE_ERROR:
                    self.errors += 1
                elif status is TerminalStatus.DECISION_CAP:
                    self.caps += 1
                elif status is not None:
                    self.completed += 1
                    game = self.games[slot]
                    if game.rows:
                        # 终局帧缓存最后一张选票，公开文本可给出折叠动作后的实际回合。
                        terminal_turn = int(json.loads(self.pool.describe_public_slot(slot))["turn"])
                        completed.finish(game, status, winner, terminal_turn)
                    match = self.matches[slot]
                    score = 0.5 if winner is None else float(winner == match.main_seat)
                    results.append((match.opponent_id, score))
            self.reset(reset_slots)

        return (
            {
                **trajectory,
                **{name: torch.stack(values) for name, values in tensors.items()},
                **completed.learner_inputs(device),
                "terminal_outcomes": None,
                "bootstrap_pub": PublicObsBatch.from_bridge_dict(self.pool.observe_public(), device),
                "bootstrap_priv": PrivilegedObsBatch.from_bridge_dict(self.pool.observe_privileged(), device),
            },
            results,
            (set_steps, ordered_steps, allocate_steps, len(completed.rows)),
        )


def _training_phase(
    update: int, warmup_updates: int, has_bc_init: bool, wean_end: int, update_interval: int, eta: float
) -> tuple[str, float, bool]:
    if update <= warmup_updates:
        return "critic_warmup", 0.0, False
    wean_anchor = warmup_updates + wean_end
    if has_bc_init and wean_end > 0 and update <= wean_anchor:
        wean_step = update - warmup_updates
        fraction = 1.0 - max(wean_step - 1, 0) / wean_end
        return "wean_bc", eta * fraction, False
    refresh = (has_bc_init and update == wean_anchor + 1) or (
        update > 1 and (update - wean_anchor) % update_interval == 0
    )
    return "rnad", eta, refresh


def _restore_optimizer(
    bundle: TrainingBundle,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    checkpoint: dict[str, Any],
    override_lr: float | None,
    total_updates: int,
) -> None:
    bundle.optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    horizon_extended = False
    for curve in scheduler.lr_lambdas:
        horizon_extended |= curve.total_steps < total_updates
        curve.total_steps = max(curve.total_steps, total_updates)
        if override_lr is not None:
            # 显式学习率作为续训首步的学习率和余下余弦段的峰值。
            curve.decay_start = scheduler.last_epoch
    if override_lr is None and not horizon_extended:
        return

    if override_lr is not None:
        scheduler.base_lrs = [override_lr] * len(bundle.optimizer.param_groups)
    for group, base_lr, curve in zip(
        bundle.optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas, strict=True
    ):
        if override_lr is not None:
            group["initial_lr"] = override_lr
        group["lr"] = override_lr if override_lr is not None else base_lr * curve(scheduler.last_epoch)
    scheduler._last_lr = [group["lr"] for group in bundle.optimizer.param_groups]


def _restore_batch_counters(rank_state: dict[str, Any], rollout: _Rollout) -> None:
    rollout.completed = int(rank_state.get("local_completed_games", 0))
    rollout.errors = int(rank_state.get("local_error_games", 0))
    rollout.caps = int(rank_state.get("local_cap_games", 0))


def _train(args: argparse.Namespace, device: torch.device, rank: int, world_size: int) -> None:
    is_main = rank == 0
    snap_dir = args.out_dir.resolve() / "snapshots"
    if is_main:
        snap_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    process_seed = args.seed + rank * 1009
    random.seed(process_seed)
    np.random.seed(process_seed)
    torch.manual_seed(process_seed)
    rng = random.Random(args.seed + rank * 100_003)
    exploiter_rng = random.Random(args.seed + rank * 200_003 + 1)

    def make_pool(slots: int) -> Any:
        return bridge.RiftboundEnvPool(
            str(args.pack_path),
            str(args.decks_dir),
            slots,
            enable_privileged=True,
            fold_forced_single=True,
            record_trace=False,
            expose_mulligan=args.expose_mulligan,
        )

    pool = make_pool(args.num_envs)
    num_decks = len(pool.deck_ids())
    card_ids = pool.card_ids()
    card_table = load_card_table(card_ids, args.emb_path, struct_features=pool.card_struct_features())
    cfg = ModelConfig.from_yaml(args.model_config)
    metadata = make_artifact_metadata(cfg, card_table, args.pack_path, card_ids=card_ids)
    checkpoint = None
    if checkpoint_path := args.resume or args.init_checkpoint:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        validate_abi_metadata(checkpoint.get("abi_metadata", {}), metadata)

    resume_settings = checkpoint if args.resume and checkpoint is not None else {}
    league_enabled = args.enable_league
    if league_enabled is None:
        league_enabled = bool(resume_settings.get("league_enabled", True))
    exploiter_ratio = args.exploiter_update_ratio
    if exploiter_ratio is None:
        exploiter_ratio = float(resume_settings.get("exploiter_update_ratio", 0.10))
    saved_base_lr = float(resume_settings.get("base_lr", _DEFAULT_LR))
    base_lr = saved_base_lr if args.lr is None else args.lr
    override_lr = base_lr if args.lr is not None and base_lr != saved_base_lr else None
    bundle = TrainingBundle(cfg, card_table, device=device, lr=base_lr, abi_metadata=metadata)
    reg_net = bundle.policy_net.__class__(cfg, card_table).to(device).eval()
    warmup_frac = args.warmup_frac
    min_lr_ratio = args.min_lr_ratio
    warmup_frac = float(resume_settings.get("warmup_frac", warmup_frac))
    min_lr_ratio = float(resume_settings.get("min_lr_ratio", min_lr_ratio))
    scheduler = make_lr_scheduler(bundle.optimizer, args.total_updates, warmup_frac, min_lr_ratio)
    league = PFSPLeague(exploiter_reset_interval=args.exploiter_reset_interval)
    exploiter = None
    if league_enabled and exploiter_ratio > 0:
        exploiter = TrainingBundle(cfg, card_table, device=device, lr=base_lr, abi_metadata=metadata)

    start_update = 1
    has_bc_init = args.init_checkpoint is not None
    warmup_updates = args.critic_warmup_updates if args.reset_priv_critic else 0
    wean_end = int(args.total_updates * args.bc_kl_wean_frac) if has_bc_init else 0
    eta = args.rnad_eta
    policy_mode = args.policy_mode
    neurd_p_min = args.neurd_p_min
    reg_update_interval = args.reg_update_interval
    temperature = args.temperature
    pub_vtrace_mix = args.pub_vtrace_mix
    if pub_vtrace_mix is None:
        pub_vtrace_mix = float(resume_settings.get("pub_vtrace_mix", 0.0))
    z_loss_weight = args.z_loss_weight
    if z_loss_weight is None:
        z_loss_weight = float(resume_settings.get("z_loss_weight", 0.0))
    logit_l2_weight = args.logit_l2_weight
    if logit_l2_weight is None:
        logit_l2_weight = float(resume_settings.get("logit_l2_weight", 0.0))
    total_transitions = 0
    rank_state: dict[str, Any] = {}
    next_seed = args.seed + rank * 10_000_000 + 100
    next_exploiter_seed = args.seed + rank * 10_000_000 + 5_000_000
    exploiter_state = None
    if checkpoint is not None:
        bundle.policy_net.load_state_dict(checkpoint["policy_net"])
        if (args.resume or not args.reset_priv_critic) and "priv_critic" in checkpoint:
            bundle.priv_critic.load_state_dict(checkpoint["priv_critic"])
        reg_net.load_state_dict(checkpoint.get("reg_net", checkpoint["policy_net"]))
        if args.resume:
            _restore_optimizer(bundle, scheduler, checkpoint, override_lr, args.total_updates)
            league.load_state_dict(checkpoint["league"])
            start_update = int(checkpoint["update"]) + 1
            has_bc_init = bool(checkpoint["has_bc_init"])
            warmup_updates = int(checkpoint["critic_warmup_updates"])
            wean_end = int(checkpoint["wean_end"])
            eta = float(checkpoint["rnad_eta"])
            policy_mode = str(checkpoint["policy_mode"])
            neurd_p_min = float(checkpoint["neurd_p_min"])
            reg_update_interval = int(checkpoint["reg_update_interval"])
            temperature = float(checkpoint["temperature"])
            total_transitions = int(checkpoint["total_transitions"])
            rank_states = checkpoint["ranks"]
            if len(rank_states) != world_size:
                raise ValueError("续训卡数与断点内保存的逐 rank 状态不一致")
            rank_state = rank_states[rank]
            next_seed = int(rank_state["next_seed"])
            next_exploiter_seed = int(rank_state.get("next_exploiter_seed", next_exploiter_seed))
            exploiter_state = checkpoint.get("exploiter")
    else:
        reg_net.load_state_dict(bundle.policy_net.state_dict())
    if exploiter is not None:
        if exploiter_state is None:
            exploiter.policy_net.load_state_dict(bundle.policy_net.state_dict())
            exploiter.priv_critic.load_state_dict(bundle.priv_critic.state_dict())
        else:
            exploiter.policy_net.load_state_dict(exploiter_state["policy_net"])
            exploiter.priv_critic.load_state_dict(exploiter_state["priv_critic"])
            exploiter.optimizer.load_state_dict(exploiter_state["optimizer"])
            if override_lr is not None:
                for group in exploiter.optimizer.param_groups:
                    group["lr"] = override_lr
    inactive_exploiter_state = exploiter_state if exploiter is None else None
    del checkpoint, resume_settings, exploiter_state
    bundle.broadcast_parameters(src=0)
    if exploiter is not None:
        exploiter.broadcast_parameters(src=0)
    if world_size > 1:
        with torch.no_grad():
            for param in reg_net.parameters():
                dist.broadcast(param.data, src=0)

    if args.compile:
        bundle.policy_net.enable_compile()
        bundle.priv_critic.enable_compile()
        reg_net.enable_compile()

    infer = PublicInferenceService(bundle.policy_net, device)
    cache = _SnapshotCache(cfg, card_table, metadata, device, compile_net=args.compile)
    exploit_opponent = (
        PublicInferenceService(bundle.policy_net.__class__(cfg, card_table), device) if exploiter is not None else None
    )
    if rank_state:
        restore_rng_state(rank_state["rng"], device)
        rng.setstate(rank_state["match_rng"])
        exploiter_rng.setstate(rank_state["exploiter_rng"])
    if is_main:
        print(f"[Stage2 RNaD] 学习率 {bundle.optimizer.param_groups[0]['lr']:.8g} (base={base_lr:.8g})", flush=True)

    active_opponents = _ActiveOpponentPool(
        max_history=args.active_history_opponents,
        refresh_games=args.active_opponent_refresh_games,
    )

    def pick_match() -> _Match:
        if not league_enabled:
            return _Match("self", rng.randrange(2))
        return active_opponents.sample_match(league, rng)

    def frozen_opponent(match: _Match) -> PublicInferenceService:
        if match.checkpoint is None:
            raise RuntimeError("冻结对手缺少锁定的快照路径")
        return cache.get(match.checkpoint)

    rollout = _Rollout(pool, args.num_envs, num_decks, rng, next_seed, pick_match)
    _restore_batch_counters(rank_state, rollout)
    exploiter_rollout = None
    exploiter_infer = None
    if exploiter is not None and exploit_opponent is not None:

        def pick_exploiter_match() -> _Match:
            # 克星每局对手固定在该局开局时的主战体参数。
            exploit_opponent.net.load_state_dict(bundle.policy_net.state_dict())
            return _Match("main", exploiter_rng.randrange(2))

        exploiter_rollout = _Rollout(
            make_pool(1),
            1,
            num_decks,
            exploiter_rng,
            next_exploiter_seed,
            pick_exploiter_match,
        )
        exploiter_infer = PublicInferenceService(exploiter.policy_net, device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    session_transitions = 0
    log_window_started = t_all
    log_window_transitions = 0
    global_games = int(rank_state.get("global_games", 0))
    global_errors = int(rank_state.get("global_errors", 0))
    global_caps = int(rank_state.get("global_caps", 0))
    metrics_path = args.out_dir / "metrics.jsonl"

    for update in range(start_update, args.total_updates + 1):
        started = time.perf_counter()
        phase, cur_eta, refresh = _training_phase(
            update, warmup_updates, has_bc_init, wean_end, reg_update_interval, eta
        )
        if refresh:
            reg_net.load_state_dict(bundle.policy_net.state_dict())
        lr_used = bundle.optimizer.param_groups[0]["lr"]
        batch, results, shape_counts = rollout.collect(args.unroll_steps, infer, frozen_opponent, temperature)
        all_results = _all_results(results, world_size)
        for opponent_id, score in all_results:
            league.record_result(opponent_id, score)
        warmup = phase == "critic_warmup"
        rnad_cfg = RNaDConfig(
            eta=cur_eta,
            policy_mode=policy_mode,
            neurd_p_min=neurd_p_min,
            policy_coef=0.0 if warmup else 1.0,
            entropy_coef=0.0 if warmup else 0.01,
            pub_vtrace_mix=pub_vtrace_mix,
            z_loss_weight=0.0 if warmup else z_loss_weight,
            logit_l2_weight=0.0 if warmup else logit_l2_weight,
        )
        loss = bundle.stage2_rnad_step(
            **batch,
            reg_net=reg_net,
            rnad_cfg=rnad_cfg,
            use_amp=True,
            use_checkpoint=args.use_checkpoint,
            learner_chunk_steps=args.learner_chunk_steps,
        )
        scheduler.step()
        del batch

        train_exploiter = math.floor(update * exploiter_ratio) > math.floor((update - 1) * exploiter_ratio)
        if (
            train_exploiter
            and exploiter is not None
            and exploiter_rollout is not None
            and exploiter_infer is not None
            and exploit_opponent is not None
        ):
            exploit_batch, exploit_results, _ = exploiter_rollout.collect(
                args.unroll_steps, exploiter_infer, lambda _match: exploit_opponent, temperature
            )
            exploiter.stage2_rnad_step(
                **exploit_batch,
                reg_net=reg_net,
                rnad_cfg=RNaDConfig(eta=0.0),
                use_amp=True,
                learner_chunk_steps=args.learner_chunk_steps,
            )
            del exploit_batch
            league.record_exploiter_update([score for _, score in _all_results(exploit_results, world_size)])
            if league.should_reset_exploiter():
                snap_id = f"exploiter_u{update:06d}"
                path = snap_dir / f"{snap_id}.inference.safetensors"
                if is_main:
                    exploiter.export_inference_weights(path)
                if world_size > 1:
                    dist.barrier()
                league.register(LeagueSnapshot(snap_id, "exploiter", update, str(path)))
                exploiter.policy_net.load_state_dict(bundle.policy_net.state_dict())
                exploiter.priv_critic.load_state_dict(bundle.priv_critic.state_dict())
                exploiter.optimizer.state.clear()
                exploiter_rollout.reset([0])
                league.reset_exploiter()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        transitions = args.unroll_steps * args.num_envs * world_size
        total_transitions += transitions
        session_transitions += transitions
        log_window_transitions += transitions
        losses = {
            "loss_total": loss.total,
            "loss_policy": loss.policy,
            "loss_v_priv": loss.priv_value,
            "loss_v_pub": loss.pub_value,
            "loss_belief": loss.belief,
            "loss_aux_tempo": loss.aux_tempo,
            "z_loss": loss.z_loss,
            "logit_l2": loss.logit_l2,
            "entropy": loss.entropy,
            "pre_clip_grad_norm": loss.pre_clip_grad_norm,
            "kl_to_reg": loss.kl_to_reg,
            "neurd_gate_rate": loss.neurd_gate_rate,
            "vtrace_clip_rate": loss.vtrace_clip_rate,
        }
        stats = torch.tensor(
            [
                rollout.completed,
                rollout.errors,
                rollout.caps,
                *shape_counts,
                *[float(value) for value in losses.values()],
            ],
            dtype=torch.float64,
            device=device,
        )
        if world_size > 1:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        global_games, global_errors, global_caps, set_steps, ordered_steps, allocate_steps, completed_rows = map(
            int, stats[:7].tolist()
        )
        peak_vram = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0

        save_snapshot = update % args.snapshot_interval == 0 or update == args.total_updates
        rank_states = None
        if save_snapshot:
            bundle.assert_rank_consistency(reg_net)
            if exploiter is not None:
                exploiter.assert_rank_consistency(reg_net)
            if league_enabled:
                snap_id = f"rnad_u{update:06d}"
                path = snap_dir / f"{snap_id}.inference.safetensors"
                if is_main:
                    bundle.export_inference_weights(path)
                if world_size > 1:
                    dist.barrier()
                league.register(LeagueSnapshot(snap_id, "main", update, str(path)))
            rank_states = _gather_rank_state(
                {
                    "next_seed": rollout.next_seed,
                    "next_exploiter_seed": exploiter_rollout.next_seed if exploiter_rollout else next_exploiter_seed,
                    "local_completed_games": rollout.completed,
                    "local_error_games": rollout.errors,
                    "local_cap_games": rollout.caps,
                    "global_games": global_games,
                    "global_errors": global_errors,
                    "global_caps": global_caps,
                    "rng": capture_rng_state(device),
                    "match_rng": rng.getstate(),
                    "exploiter_rng": exploiter_rng.getstate(),
                },
                rank,
                world_size,
            )

        if is_main:
            row = {name: float(stat) / world_size for name, stat in zip(losses, stats[7:].tolist(), strict=True)}
            row.update(
                update=update,
                world_size=world_size,
                phase=phase,
                eta=cur_eta,
                learning_rate=lr_used,
                set_steps=set_steps,
                ordered_steps=ordered_steps,
                allocate_steps=allocate_steps,
                completed_public_rows=completed_rows,
                completed_games=global_games,
                error_games=global_errors,
                cap_games=global_caps,
                peak_vram_gb=peak_vram,
                samples_per_sec=transitions / max(time.perf_counter() - started, 1e-6),
                league_snapshots=len(league.snapshots),
                exploiter_generation=league.exploiter_generation,
                history_games=sum(opponent_id.startswith("rnad_") for opponent_id, _ in all_results),
                exploiter_games=sum(opponent_id.startswith("exploiter_") for opponent_id, _ in all_results),
            )
            append_jsonl(metrics_path, row)
            if update in {start_update, args.total_updates} or update % args.log_interval == 0:
                now = time.perf_counter()
                interval_sps = log_window_transitions / max(now - log_window_started, 1e-6)
                avg_sps = session_transitions / max(now - t_all, 1e-6)
                print(
                    f"[Stage2 RNaD][{update}/{args.total_updates}][{phase}] "
                    f"loss={row['loss_total']:.4f} eta={cur_eta:.3f} lr={lr_used:.8g} "
                    f"games={global_games} public={completed_rows} league={len(league.snapshots)} "
                    f"sps={interval_sps:.1f} avg_sps={avg_sps:.1f}",
                    flush=True,
                )
                log_window_transitions = 0
                log_window_started = now
            if save_snapshot:
                save_checkpoint(
                    args.out_dir / "latest.pt",
                    {
                        "abi_metadata": asdict(metadata),
                        "update": update,
                        "policy_net": bundle.policy_net.state_dict(),
                        "priv_critic": bundle.priv_critic.state_dict(),
                        "reg_net": reg_net.state_dict(),
                        "optimizer": bundle.optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "base_lr": base_lr,
                        "warmup_frac": warmup_frac,
                        "min_lr_ratio": min_lr_ratio,
                        "league": league.state_dict(),
                        "league_enabled": league_enabled,
                        "exploiter_update_ratio": exploiter_ratio,
                        "exploiter": {
                            "policy_net": exploiter.policy_net.state_dict(),
                            "priv_critic": exploiter.priv_critic.state_dict(),
                            "optimizer": exploiter.optimizer.state_dict(),
                        }
                        if exploiter is not None
                        else inactive_exploiter_state,
                        "stage": "stage2_rnad",
                        "has_bc_init": has_bc_init,
                        "wean_end": wean_end,
                        "critic_warmup_updates": warmup_updates,
                        "rnad_eta": eta,
                        "policy_mode": policy_mode,
                        "reg_update_interval": reg_update_interval,
                        "neurd_p_min": neurd_p_min,
                        "temperature": temperature,
                        "pub_vtrace_mix": pub_vtrace_mix,
                        "z_loss_weight": z_loss_weight,
                        "logit_l2_weight": logit_l2_weight,
                        "total_transitions": total_transitions,
                        "ranks": rank_states,
                    },
                )

    if world_size > 1:
        dist.barrier()
    if is_main:
        final_infer = bundle.export_inference_weights(args.out_dir / "stage2_rnad.inference.safetensors")
        save_json(
            args.out_dir / "summary.json",
            {
                "world_size": world_size,
                "total_updates": args.total_updates,
                "total_transitions": total_transitions,
                "completed_games": global_games,
                "error_games": global_errors,
                "cap_games": global_caps,
                "elapsed_seconds": time.perf_counter() - t_all,
                "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0,
                "league_snapshots": len(league.snapshots),
                "exploiter_generation": league.exploiter_generation,
                "inference_weights": final_infer,
            },
        )


def main() -> None:
    """运行 Stage 2 自博弈训练及 ABI 校验的断点与推理权重导出"""
    args = parse_args()
    device, rank, _local_rank, world_size = init_distributed(args.device)
    try:
        _train(args, device, rank, world_size)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
