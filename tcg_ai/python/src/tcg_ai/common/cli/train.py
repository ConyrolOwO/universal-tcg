"""Stage 2 多卡同流 V-trace 与 R-NaD 自博弈，使用分角色 PFSP 联赛和外部冻结对手"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import shutil
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
import yaml

from tcg_ai.common.assets import asset_path, data_root, load_release
from tcg_ai.common.checkpoint.weights import (
    build_v4_model_from_safetensors,
    read_v4_config_from_safetensors,
    save_v4_inference_safetensors,
    warm_start_with_new_modules,
)
from tcg_ai.common.cli import recipes as recipes_mod
from tcg_ai.common.cli.recipes import dry_run, parse_recipe
from tcg_ai.common.feat4 import FEAT4_COLUMNS, PrivilegedCritic, V4Model, V4ModelConfig, adapt_batch
from tcg_ai.common.features.batch import _prepare_batch
from tcg_ai.common.features.card_table import load_aligned_card_features
from tcg_ai.common.features.contracts import compute_card_ids_sha256
from tcg_ai.common.features.rules import Feat4Rules, add_rule_arguments
from tcg_ai.common.models.decoder import beam_search
from tcg_ai.common.training import ChainAction, ChainDiagnostics, sample_chain_action
from tcg_ai.common.training.distributed.async_p0 import (
    ROLE_NAME_TO_ID,
    AsyncFaultChannel,
    DoubleBufferedPublicPolicy,
    HomogeneousDualStreamRunner,
    LagAndRegBoundaryMonitor,
    RejectionLedger,
    RoleDeficitScheduler,
    Stage2ValueUpdateConfig,
    VersionCreditController,
    apply_rank_cpu_affinity,
    denominator_version_tag,
    reduce_learner_ess_diagnostics,
)
from tcg_ai.common.training.distributed.collectives import (
    broadcast_modules,
    cleanup_distributed,
    cosine_lr,
    init_distributed,
)
from tcg_ai.common.training.endgame_curriculum import EndgameCurriculumConfig, EndgameResetMixScheduler
from tcg_ai.common.training.league.league import LeagueSnapshot, PFSPLeague
from tcg_ai.common.training.learner.stage2_runner import (
    CompiledSnapshotCache,
    RolloutBatch,
    run_chunked_rnad_update,
    split_obs_to_frame_records,
)
from tcg_ai.common.training.learner.stage2_timing import Stage2Timing
from tcg_ai.common.training.rollout.shards import FrameRecord
from tcg_ai.common.training.runtime import ROOT, bridge

if TYPE_CHECKING:
    from tcg_ai.common.cli.exploiter_slots import _ExploiterSlotScheduler

_CHAIN_COL = FEAT4_COLUMNS["global"].index("is_chain_window")
_V8_MAIN_RECIPE_EXT: dict[str, type] = {
    "smooth_terminal_only": bool,
    "value_head_residual_dim": int,
    "value_residual_max_grad_norm": float,
    "enable_raw_head": bool,
    "pub_priv_raw_blend": float,
    "num_envs": int,
    "unroll_steps": int,
    "learner_chunk_steps": int,
    "keep_k_chunks": int,
    "bf16": bool,
}
_V8_MAIN_BOOL_OPTIONAL: frozenset[str] = frozenset({"smooth_terminal_only", "enable_raw_head"})


def _parse_main_recipe(cli: argparse.ArgumentParser, argv: Sequence[str] | None) -> argparse.Namespace:
    """解析主训配方，兼容原有固定 schema 配方及含 V8 价值修复扩展字段的新配方"""
    tokens = list(sys.argv[1:] if argv is None else argv)
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--recipe", type=Path)
    known, _ = probe.parse_known_args(tokens)
    if known.recipe is None or "--help" in tokens or "-h" in tokens:
        return parse_recipe(cli, argv, worker=False)
    recipe_path = known.recipe
    if recipe_path.parent == Path(".") and not recipe_path.is_file():
        recipe_path = recipes_mod.RECIPES / recipe_path.with_suffix(".yaml").name
    try:
        raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return parse_recipe(cli, argv, worker=False)
    raw_opts = raw.get("options") if isinstance(raw, dict) else None
    ext_keys = set(raw_opts) & set(_V8_MAIN_RECIPE_EXT) if isinstance(raw_opts, dict) else set()
    if not ext_keys:
        return parse_recipe(cli, argv, worker=False)

    cli.add_argument("--recipe", type=Path, help="内置配方名或显式 YAML 路径")
    cli.add_argument("--dry-run", action="store_true", help="验证并输出实际参数，不启动训练")
    try:
        assert isinstance(raw_opts, dict)
        ext_opts: dict[str, Any] = {}
        for key in sorted(ext_keys):
            typ = _V8_MAIN_RECIPE_EXT[key]
            val = raw_opts[key]
            if type(val) is not typ or (typ is float and not math.isfinite(val)):
                raise ValueError(f"invalid extended recipe value {key}={val!r}")
            ext_opts[key] = val
        base_raw = {**raw, "options": {k: v for k, v in raw_opts.items() if k not in ext_keys}}
        provided = {t.split("=", 1)[0] for t in tokens if t.startswith("--")}
        release = load_release()
        flags = recipes_mod._expand(base_raw, False, provided, release)
        for key, value in ext_opts.items():
            flag = "--" + key.replace("_", "-")
            if flag in provided or "--no-" + flag[2:] in provided:
                continue
            if isinstance(value, bool):
                if value:
                    flags.append(flag)
                elif key in _V8_MAIN_BOOL_OPTIONAL:
                    flags.append("--no-" + flag[2:])
            else:
                flags += [flag, str(value)]
    except (ValueError, KeyError, OSError, TypeError, yaml.YAMLError) as err:
        cli.error(f"{recipe_path}: {err}")
    args = cli.parse_args([*flags, *tokens])
    args.recipe = recipe_path
    args.recipe_kind = raw["kind"]
    try:
        asset_path("main_pack", args.pack, release=release)
        asset_path("embeddings", args.embeddings, release=release)
        if not args.resume:
            asset_path(raw["initial_model"], args.init_checkpoint, release=release)
        elif not args.resume.is_file():
            raise FileNotFoundError(f"missing --resume {args.resume}, TCG_DATA_DIR={data_root()}")
        if not args.decks.is_dir():
            raise FileNotFoundError(f"missing --decks {args.decks}, TCG_DATA_DIR={data_root()}")
    except (ValueError, KeyError, OSError) as err:
        cli.error(str(err))
    return args


def build_value_update_config(
    args: argparse.Namespace,
    *,
    enable_raw_head: bool | None = None,
) -> Stage2ValueUpdateConfig:
    """将解析后的 CLI 参数封装为透传至 `async_p0` 与 `stage2_runner` 的价值更新配置

    Args:
        args: `parse_args` 返回的参数命名空间。
        enable_raw_head: 可选覆写值（例如续训自动检测到断点已含 `delta_raw` 时强制开启）。

    Returns:
        完成边界校验的 `Stage2ValueUpdateConfig`。
    """
    eff_raw = bool(args.enable_raw_head) if enable_raw_head is None else bool(enable_raw_head)
    return Stage2ValueUpdateConfig(
        smooth_terminal_only=bool(args.smooth_terminal_only),
        value_residual_max_grad_norm=float(args.value_residual_max_grad_norm),
        pub_priv_raw_blend=float(args.pub_priv_raw_blend),
        enable_raw_head=eff_raw,
    )


def load_holdout_series_file(path: Path | None) -> set[str]:
    """读取可选 `--endgame-holdout-series` 额外禁入 `series_id` 清单文件

    支持逐行文本（忽略空行与 `#` 注释）、JSON 字符串数组或含 `holdout_series` 键的 JSON 对象。

    Args:
        path: 禁入清单文件路径；为 `None` 时返回空集合。

    Returns:
        去空白后的禁入 `series_id` 字符串集合。

    Raises:
        FileNotFoundError: 指定路径不存在。
        ValueError: JSON 格式不符合数组或 `holdout_series` 字段约定。
    """
    if path is None:
        return set()
    if not path.is_file():
        raise FileNotFoundError(f"missing --endgame-holdout-series file: {path}")
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        payload = json.loads(raw_text)
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict) and isinstance(payload.get("holdout_series"), list):
            items = payload["holdout_series"]
        else:
            raise ValueError(f"invalid holdout series JSON {path}: expected list or dict with 'holdout_series'")
        return {str(x).strip() for x in items if str(x).strip()}
    out: set[str] = set()
    for line in raw_text.splitlines():
        token = line.split("#", 1)[0].strip()
        if token:
            out.add(token)
    return out


def build_endgame_curriculum(
    args: argparse.Namespace,
    *,
    pack_sha256: str | None = None,
) -> EndgameResetMixScheduler | None:
    """按 CLI 参数初始化可选的错题残局课表调度器（未传 `--endgame-bank-jsonl` 时零开销返回 `None`）

    Args:
        args: `parse_args` 返回的训练参数命名空间。
        pack_sha256: 可选当前规则包 SHA-256，用于阻止跨包错位残局进入训练池。

    Returns:
        通过留出集零泄漏校验的 `EndgameResetMixScheduler`；未启用残局库时返回 `None`。
    """
    if args.endgame_bank_jsonl is None:
        return None
    extra_holdout = load_holdout_series_file(args.endgame_holdout_series)
    cfg = EndgameCurriculumConfig(
        mix_prob_start=0.0,
        mix_prob_end=float(args.endgame_mix_prob),
        ramp_start_step=0,
        ramp_steps=int(args.endgame_warmup_updates),
        expected_pack_sha256=pack_sha256,
    )
    return EndgameResetMixScheduler.from_jsonl(
        args.endgame_bank_jsonl,
        config=cfg,
        holdout_series=extra_holdout,
        allow_partition_mixed_jsonl=True,
    )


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
    """单槽对局身份、配对与可选的拒绝回放动作"""

    role: str = "self"
    snapshot_id: str = "self"
    snapshot_path: str | None = None
    learner_seat: int = -1  # -1 表示双方均由学习者控制（纯自博弈）
    game_id: int = 0
    generation: int = 0
    steps: int = 0
    setup: tuple[int, int, int] | None = None
    decisions: list[list[list[int]]] = field(default_factory=list)
    opponent_greedy: bool | None = None
    opponent_temperature: float | None = None
    endgame_record_id: str | None = None
    endgame_actor: int = 0

    def _bind_opponent(self, rng: random.Random, temperature: float | None, greedy_prob: float) -> None:
        if self.opponent_greedy is None and (temperature is not None or greedy_prob > 0):
            self.opponent_greedy = greedy_prob > 0 and rng.random() < greedy_prob
            self.opponent_temperature = temperature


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


def load_deck_ids_from_dir(decks_dir: Path) -> tuple[str, ...]:
    """从构筑目录读取全部规范排序的构筑 ID 列表

    Args:
        decks_dir: 存放构筑 JSON 文件的目录路径。

    Returns:
        按字典序排列、去重后的构筑 ID 元组（取 JSON 文件名去后缀）。

    Raises:
        FileNotFoundError: 目录不存在。
        ValueError: 目录中未找到任何 `.json` 构筑文件。
    """
    if not decks_dir.is_dir():
        raise FileNotFoundError(f"external anchor decks directory not found: {decks_dir}")
    deck_ids = tuple(sorted({p.stem for p in decks_dir.glob("*.json") if p.is_file()}))
    if not deck_ids:
        raise ValueError(f"no deck JSON files found in external anchor decks directory: {decks_dir}")
    return deck_ids


def register_external_anchors(
    league: PFSPLeague,
    external_anchors: Sequence[tuple[str, Path, str | None]],
    *,
    forced_deck_ids: tuple[str, ...] | None = None,
) -> tuple[list[str], list[str]]:
    """注册不可淘汰外部锚点，并按需为已有锚点绑定或刷新限定构筑池

    Args:
        league: 目标 PFSP 联赛对象。
        external_anchors: `parse_external_anchors` 返回的锚点规格列表。
        forced_deck_ids: 可选限定构筑清单；非空时仅锁定锚点对手席从此清单抽牌，
            主网席仍从完整卡池抽牌。若已有锚点构筑清单发生变化，会同步重置其旧统计量以重新标定真实胜率。

    Returns:
        `(added_ids, updated_ids)` 二元组，分别表示新注册与更新构筑池的锚点 ID 列表。
    """
    fd_single = forced_deck_ids[0] if forced_deck_ids else None
    fd_multi = forced_deck_ids if (forced_deck_ids and len(forced_deck_ids) > 1) else None
    active_by_id = {s.snapshot_id: s for s in league.snapshots}
    draining_ids = {s.snapshot_id for s in league.draining_snapshots}
    added_ids: list[str] = []
    updated_ids: list[str] = []

    for anchor_id, anchor_path, _anchor_sha in external_anchors:
        existing = active_by_id.get(anchor_id)
        if existing is not None:
            if forced_deck_ids is not None and existing.forced_deck_choices() != forced_deck_ids:
                existing.forced_deck_id = fd_single
                existing.forced_deck_ids = fd_multi
                existing.wins_against_main = 1.0
                existing.games_against_main = 2.0
                updated_ids.append(anchor_id)
            continue
        if anchor_id in draining_ids:
            continue
        snap = LeagueSnapshot(
            snapshot_id=anchor_id,
            role="exploiter",
            step=0,
            checkpoint_path=str(anchor_path),
            pinned=True,
            hole_patch_priority=False,
            forced_deck_id=fd_single,
            forced_deck_ids=fd_multi,
        )
        league.register(snap)
        active_by_id[anchor_id] = snap
        added_ids.append(anchor_id)
    return added_ids, updated_ids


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
            raw_decks = meta.get("forced_deck_ids")
            forced_deck_ids: tuple[str, ...] | None = None
            if isinstance(raw_decks, list):
                norm_decks = tuple(dict.fromkeys(str(x).strip() for x in raw_decks if str(x).strip()))
                if norm_decks:
                    forced_deck_ids = norm_decks
            raw_deck = meta.get("forced_deck_id")
            forced_deck = str(raw_deck).strip() if raw_deck else (forced_deck_ids[0] if forced_deck_ids else None)
            if forced_deck_ids is not None and len(forced_deck_ids) == 1:
                forced_deck_ids = None
            pinned = bool(meta.get("pinned", False))
            new_entries.append((sid, step, str(w_path), grad_wr, forced_deck, forced_deck_ids, pinned))
            known.add(sid)

    if world_size > 1:
        box: list[Any] = [new_entries if rank == 0 else None]
        dist.broadcast_object_list(box, src=0, group=pool_group)
        new_entries = list(box[0] or [])

    admitted_ids: list[str] = []
    if new_entries:
        with league_lock:
            known = {s.snapshot_id for s in (*league.snapshots, *league.draining_snapshots)}
            for sid, step, w_path, grad_wr, forced_deck, forced_deck_ids, pinned in new_entries:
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
                        forced_deck_ids=forced_deck_ids,
                    )
                )
                admitted_ids.append(sid)
                known.add(sid)
        if rank == 0 and admitted_ids:
            for sid, _step, _wp, grad_wr, forced_deck, forced_deck_ids, pinned in new_entries:
                if sid in admitted_ids:
                    wr_str = f"{grad_wr * 100:.2f}%" if grad_wr is not None else "n/a"
                    kind = "DE" if (forced_deck or forced_deck_ids) else "ME"
                    if forced_deck_ids:
                        deck_tag = f" forced_decks={list(forced_deck_ids)}"
                    elif forced_deck:
                        deck_tag = f" forced_deck={forced_deck}"
                    else:
                        deck_tag = ""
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


def _try_reset_slot_to_endgame(
    pool: Any,
    slot: int,
    sample: Any,
    *,
    deck_index_map: dict[str, int] | None,
    rng: random.Random,
    max_forced: int,
) -> tuple[bool, tuple[int, int, int] | None]:
    """尝试将单个并发槽重置到指定错题残局（优先快照暗区重采样，回退 Turn-0 前缀重放）"""
    d0_idx = deck_index_map.get(sample.deck0, 0) if deck_index_map is not None else 0
    d1_idx = deck_index_map.get(sample.deck1, 0) if deck_index_map is not None else 0
    if sample.snapshot_b64 and hasattr(pool, "load_snapshot_resampled"):
        try:
            blob = base64.b64decode(sample.snapshot_b64)
            try:
                pool.load_snapshot_resampled(
                    slot,
                    blob,
                    rng.getrandbits(63) or 1,
                    rng.getrandbits(63) or 1,
                )
            except Exception:  # noqa: BLE001
                pool.load_snapshot_exact(slot, blob)
            winners, errors, _ = pool.fold_forced_slots([slot], max_forced=max_forced)
            if errors[0] is None and winners[0] is None:
                return True, (d0_idx, d1_idx, int(sample.seed))
        except Exception:  # noqa: BLE001
            pass

    if deck_index_map is None or sample.deck0 not in deck_index_map or sample.deck1 not in deck_index_map:
        return False, None
    try:
        reset_kwargs: dict[str, Any] = {}
        if sample.first_seat is not None:
            reset_kwargs["first_seat"] = int(sample.first_seat)
        pool.reset_slots([(slot, d0_idx, d1_idx, int(sample.seed))], **reset_kwargs)
        winners, errors, _ = pool.fold_forced_slots([slot], max_forced=max_forced)
        if errors[0] is not None or winners[0] is not None:
            return False, None
        for step_wire in sample.action_prefix:
            winners, errors, _ = pool.step_resilient_and_fold_forced([(slot, step_wire)], max_forced=max_forced)
            if errors[0] is not None or winners[0] is not None:
                return False, None
        return True, (d0_idx, d1_idx, int(sample.seed))
    except Exception:  # noqa: BLE001
        return False, None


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
    forced_learner_deck_idx: int | Sequence[int] | None = None,
    slot_scheduler: _ExploiterSlotScheduler | None = None,
    opponent_temperature: float | None = None,
    opponent_greedy_prob: float = 0.0,
    endgame_curriculum: EndgameResetMixScheduler | None = None,
    endgame_step: int = 0,
    endgame_lock: threading.RLock | None = None,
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
    deck_index_map = {dk: idx for idx, dk in enumerate(deck_ids)} if deck_ids is not None else None
    if endgame_curriculum is not None and not exploiter_mode and not specialist_pool and pending:
        if endgame_lock is not None:
            with endgame_lock:
                eg_plans = endgame_curriculum.plan_slot_resets(pending, step=endgame_step, rng=rng)
        else:
            eg_plans = endgame_curriculum.plan_slot_resets(pending, step=endgame_step, rng=rng)
        remaining: list[int] = []
        for plan in eg_plans:
            if plan.mode == "endgame" and plan.sample is not None:
                ok, eg_setup = _try_reset_slot_to_endgame(
                    pool,
                    plan.slot_id,
                    plan.sample,
                    deck_index_map=deck_index_map,
                    rng=rng,
                    max_forced=max_forced,
                )
                if ok:
                    gid = next_game_id[0]
                    next_game_id[0] += 1
                    episodes[plan.slot_id] = _SlotEpisode(
                        role="self",
                        snapshot_id="self",
                        learner_seat=-1,
                        game_id=gid,
                        setup=eg_setup,
                        endgame_record_id=plan.sample.record_id,
                        endgame_actor=int(plan.sample.actor),
                    )
                    continue
            remaining.append(plan.slot_id)
        pending = remaining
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
                if exploiter_mode and slot_scheduler is not None:
                    d0, d1, seed, l_seat = slot_scheduler.draw()
                else:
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
                    if slot_scheduler is None:
                        l_seat = rng.randrange(2)
                        if forced_learner_deck_idx is not None:
                            chosen_l_deck = (
                                forced_learner_deck_idx
                                if isinstance(forced_learner_deck_idx, int)
                                else rng.choice(tuple(forced_learner_deck_idx))
                            )
                            if l_seat == 0:
                                d0 = chosen_l_deck
                            else:
                                d1 = chosen_l_deck
                    episodes[s] = _SlotEpisode(
                        role="exploiter_train",
                        snapshot_id="main_frozen",
                        snapshot_path=None,
                        learner_seat=l_seat,
                        game_id=gid,
                    )
                    episodes[s]._bind_opponent(rng, opponent_temperature, opponent_greedy_prob)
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
                        forced_choices = snap.forced_deck_choices()
                        if forced_choices and deck_index_map is not None:
                            valid_indices = [deck_index_map[dk] for dk in forced_choices if dk in deck_index_map]
                            if valid_indices:
                                f_idx = rng.choice(valid_indices)
                                if l_seat == 0:
                                    d1 = f_idx
                                else:
                                    d0 = f_idx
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


def _call_observe_and_legal_batch(
    pool,
    slots: list[int],
    *,
    limit: int,
    compute_transition: bool = True,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if not compute_transition:
        kwargs["compute_transition"] = False
    return pool.observe_and_legal_batch(slots, limit=limit, **kwargs)


def _prefetch_group_cpu(
    pool,
    slots: list[int],
    *,
    limit: int,
    config: V4ModelConfig,
    compute_transition: bool = True,
    timing: Stage2Timing | None = None,
) -> tuple[dict[str, Any], Any]:
    """为指定槽位组预执行 Rust 公开观察枚举与 CPU `PreparedBatch` 分桶（供 `pipe0` 重叠使用）"""
    if timing is not None:
        timing.start()
    batch = _call_observe_and_legal_batch(
        pool,
        slots,
        limit=limit,
        compute_transition=compute_transition,
    )
    if timing is not None:
        timing.stop("rollout_rust")
    if len(batch["model_slots"]) == 0:
        return batch, None
    obs = batch["observation"]
    if timing is not None:
        timing.start()
    prepared = _prepare_batch(obs, None, config, True)
    if timing is not None:
        timing.stop("rollout_adapt_h2d")
    return batch, prepared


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
    prefetched_cpu: tuple[dict[str, Any], Any] | None = None,
    next_group_prefetch_fn: Callable[[], tuple[dict[str, Any], Any]] | None = None,
    next_prefetch_box: list[tuple[dict[str, Any], Any]] | None = None,
    rare_slots: set[int] | None = None,
    response_slots: set[int] | None = None,
    compute_transition: bool = True,
    opponent_episodes: Sequence[_SlotEpisode] | None = None,
    record_all_paths: bool = False,
) -> tuple[dict[int, tuple[FrameRecord, float]], list[int]]:
    """对同策略槽位组执行一次 Rust 批量观察枚举与 GPU 前向，返回逐槽决策记录与异常槽"""
    out: dict[int, tuple[FrameRecord, float]] = {}
    errored: list[int] = []
    if not slots:
        if next_group_prefetch_fn is not None and next_prefetch_box is not None:
            next_prefetch_box.append(next_group_prefetch_fn())
        return out, errored

    need_transition = bool(runner.config.transition_dim) and (is_learner_group or compute_transition)
    if prefetched_cpu is not None:
        batch, prepared_world = prefetched_cpu
    else:
        if timing is not None:
            timing.start()
        batch = _call_observe_and_legal_batch(
            pool,
            slots,
            limit=limit,
            compute_transition=need_transition,
        )
        if timing is not None:
            timing.stop("rollout_rust")
        prepared_world = None

    for err_slot, _msg in batch["errors"]:
        errored.append(int(err_slot))

    # 正常经 fold_forced 后极少出现 forced_slots，若触达 max_forced 仍平滑兼容。
    forced_slots = batch["forced_slots"].tolist()
    if forced_slots:
        if timing is not None:
            timing.start()
        if hasattr(pool, "observe_for_slots"):
            forced_obs = pool.observe_for_slots(forced_slots)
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
            out[int(f_slot)] = (rec, 0.0)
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
    if prepared_world is not None:
        world_batch = prepared_world.world(device)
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
        # 同一冻结靶只前向一次，按局切换贪心/采样，不拆分推理批次。
        episode = opponent_episodes[slot] if opponent_episodes is not None and not is_learner_group else None
        greedy = episode is not None and episode.opponent_greedy
        temp = temperature
        if episode is not None and episode.opponent_temperature is not None:
            temp = episode.opponent_temperature
        if exhaustive[i]:
            assert log_pi_all is not None
            a, b = int(frame_offs[i]), int(frame_offs[i + 1])
            lp = log_pi_all[a:b]
            lp_scaled = lp if greedy else torch.log_softmax(lp / temp if temp != 1.0 and temp > 0.0 else lp, dim=0)
            if greedy:
                # 与 Arena 的 leaf_greedy 一致，取完整路径联合对数概率的首个最大值。
                pick = int(lp.argmax().item())
                beh_lp = 0.0
            elif is_learner_group and bool(chain_flags[i]):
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
            if (use_transition or record_all_paths) and is_learner_group:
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
            if greedy:
                path_list = max(candidates, key=lambda item: item[1])[0]
                beh_lp = 0.0
            else:
                beam_lp = torch.tensor([sc for _, sc in candidates], dtype=torch.float32)
                beam_dist = torch.log_softmax(beam_lp / max(temp, 1e-4), dim=0)
                pick = int(torch.multinomial(beam_dist.exp(), 1, generator=torch_rng).item())
                path_list = candidates[pick][0]
                beh_lp = float(beam_dist[pick].item())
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
            chosen_logp.append(beh_lp)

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
            transition_feat=batch["transition_feat"][a:b].astype(np.float16) if use_transition else None,
            trans_valid=use_transition and bool(batch["trans_valid"][i]),
            selected_path_index=pick,
        )
    if timing is not None:
        timing.stop("rollout_split_records")
    for i, slot in enumerate(m_slots):
        out[int(slot)] = (records[i], chosen_logp[i])
    return out, errored


def _extract_single_slot_obs(obs: dict[str, Any], index: int) -> dict[str, Any]:
    """从多帧观察字典抽取单帧观察（仅在罕见 forced 回退路径调用）"""
    from tcg_ai.common.training.rollout.shards import TOKEN_TABLES, frame_tables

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
        decisions=episode.decisions,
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
    diagnostics: ChainDiagnostics,
) -> None:
    """在采样段通过版本信用核验后合并本段诊断"""
    seg_diag: ChainDiagnostics | None = stats.get("staged_diagnostics")
    if seg_diag is not None:
        _merge_chain_diagnostics(diagnostics, seg_diag)


def _collect_unroll(
    pool,
    episodes: list[_SlotEpisode],
    *,
    learner_model: V4Model,
    main_frozen_model: V4Model | None,
    snapshot_cache: CompiledSnapshotCache,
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
    timing: Stage2Timing | None = None,
    error_log: Path | None = None,
    error_rules: Feat4Rules | None = None,
    deck_weights: Sequence[float] | None = None,
    pipe0_prefetch: bool = False,
    prefetch_executor: ThreadPoolExecutor | None = None,
    stage_side_effects: bool = False,
    league_lock: threading.RLock | None = None,
    rejection_ledger: RejectionLedger | None = None,
    forced_learner_deck_idx: int | Sequence[int] | None = None,
    slot_scheduler: _ExploiterSlotScheduler | None = None,
    opponent_temperature: float | None = None,
    opponent_greedy_prob: float = 0.0,
    record_all_paths: bool = False,
    endgame_curriculum: EndgameResetMixScheduler | None = None,
    endgame_step_ref: Sequence[int] | None = None,
    endgame_lock: threading.RLock | None = None,
) -> tuple[RolloutBatch, dict[str, Any]]:
    """并发采样一段自博弈，记录学习帧与联赛结果"""

    num_envs = len(episodes)
    deck_ids_list = list(pool.deck_ids)
    num_decks = len(deck_ids_list)
    role_scheduler = hasattr(opp_mgr, "record_step_observations") and not exploiter_mode
    eff_diag = ChainDiagnostics() if stage_side_effects else diagnostics

    if exploiter_mode and (opponent_temperature is not None or opponent_greedy_prob > 0):
        # 兼容由调用方按旧接口完成初次重置的槽，跨 unroll 保持已绑定的采样模式。
        for ep in episodes:
            ep._bind_opponent(rng, opponent_temperature, opponent_greedy_prob)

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
    endgame_outcomes: list[tuple[str, float]] = []

    learner_model.eval()
    if main_frozen_model is not None:
        main_frozen_model.eval()
    # 冻结旧基线（无重排头或输出投影权重全零）的前向与关闭 BFS 逐位一致，跳过无用前向模拟。
    main_frozen_uses_reranker = (
        _model_has_active_reranker(main_frozen_model) if main_frozen_model is not None else False
    )

    def _group_needs_transition(is_l: bool, s_id: str | None, s_path: str | None) -> bool:
        if not learner_model.config.transition_dim:
            return False
        if is_l:
            return True
        if s_id == "main_frozen":
            return main_frozen_uses_reranker
        assert s_id is not None and s_path is not None
        return snapshot_cache.snapshot_uses_reranker(s_id, s_path)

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

        step_decisions: dict[int, tuple[FrameRecord, float]] = {}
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

        prefetched_next: tuple[dict[str, Any], Any] | None = None
        if pipe0_prefetch and len(group_plan) > 1:
            g0_is_l, g0_sid, g0_spath, g0_slots = group_plan[0]
            prefetched_next = _prefetch_group_cpu(
                pool,
                g0_slots,
                limit=limit,
                config=learner_model.config,
                compute_transition=_group_needs_transition(g0_is_l, g0_sid, g0_spath),
                timing=timing,
            )

        for g_idx, (is_l_grp, snap_id, snap_path, grp_slots) in enumerate(group_plan):
            cur_prefetch = prefetched_next
            prefetched_next = None
            pending_group = None
            next_fn: Callable[[], tuple[dict[str, Any], Any]] | None = None
            next_box: list[tuple[dict[str, Any], Any]] | None = None
            if pipe0_prefetch and g_idx + 1 < len(group_plan):
                n_is_l, n_sid, n_spath, next_slots = group_plan[g_idx + 1]
                next_need_trans = _group_needs_transition(n_is_l, n_sid, n_spath)
                next_box = []

                def _run_next_prefetch(
                    ns: list[int] = next_slots,
                    need_t: bool = next_need_trans,
                ) -> tuple[dict[str, Any], Any]:
                    return _prefetch_group_cpu(
                        pool,
                        ns,
                        limit=limit,
                        config=learner_model.config,
                        compute_transition=need_t,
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
                    record_all_paths=record_all_paths,
                )
            elif snap_id == "main_frozen":
                assert main_frozen_model is not None
                dec_g, err_g = _select_group_actions(
                    pool,
                    main_frozen_model,
                    grp_slots,
                    is_learner_group=False,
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
                    opponent_episodes=episodes if exploiter_mode else None,
                )
            else:
                assert snap_id is not None and snap_path is not None
                opp_need_trans = _group_needs_transition(False, snap_id, snap_path)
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

        # 公开决策完成后再批量读取特权输入，避免暗区信息进入策略。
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

        fallback_rec = next(iter(step_decisions.values()))[0] if step_decisions else None
        if fallback_rec is None:
            raise RuntimeError("all slots failed to produce a valid feat4 observation")

        row_recs: list[FrameRecord] = []
        row_priv: list[np.ndarray] = []
        step_actions: list[tuple[int, list[list[int]]]] = []

        for s in range(num_envs):
            ep = episodes[s]
            if s in step_decisions:
                rec, beh_lp = step_decisions[s]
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
                if error_log is not None:
                    ep.decisions.append(step_actions[-1][1])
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
                        if ep.endgame_record_id is not None:
                            endgame_outcomes.append((ep.endgame_record_id, float(int(winner) == ep.endgame_actor)))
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
                slot_scheduler=slot_scheduler,
                opponent_temperature=opponent_temperature,
                opponent_greedy_prob=opponent_greedy_prob,
                endgame_curriculum=endgame_curriculum,
                endgame_step=(int(endgame_step_ref[0]) if endgame_step_ref else 0),
                endgame_lock=endgame_lock,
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
        **({"endgame_outcomes": endgame_outcomes} if endgame_curriculum is not None else {}),
    }
    if stage_side_effects:
        stats["staged_diagnostics"] = eff_diag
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
    torch.save(payload, tmp)
    os.replace(tmp, path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 Stage 2 V4 生产级 R-NaD + PFSP 训练参数"""
    cli = argparse.ArgumentParser(description="Stage 2 V4 多卡非对称 R-NaD + PFSP League 自博弈训练")
    cli.add_argument("--out-dir", type=Path, required=True)
    cli.add_argument("--pack", type=Path, required=True)
    cli.add_argument("--decks", type=Path, default=ROOT / "tcg_database/games/riftbound/decks/tournament")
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
    cli.add_argument("--enable-transition", action="store_true", help="启用 trans28.v1 公开摘要和全路径重排回放")
    cli.add_argument(
        "--reheat-reranker",
        action="store_true",
        help="仅对带成熟重排头的 --init-checkpoint 重新执行倍率预热与 STOP 表征隔离，默认跳过",
    )
    cli.add_argument("--reranker-lr-mult", type=float, default=3.0, help="新重排头预热期相对主干的学习率倍率")
    cli.add_argument("--reranker-warmup-updates", type=int, default=100, help="自挂载起保留倍率的策略更新数")
    cli.add_argument("--reranker-detach-z-updates", type=int, default=50, help="自挂载起隔离 STOP 表征的策略更新数")
    cli.add_argument(
        "--value-head-residual-dim",
        type=int,
        default=0,
        help="启用公开价值头规范化宽残差旁路的隐层宽度（如 tiny 推荐 128；0 表示禁用）",
    )
    cli.add_argument(
        "--reheat-value-residual",
        action="store_true",
        help="对已挂载公开价值残差旁路的 --resume 或 --init-checkpoint 重置预热起点，重新执行残差倍率预热",
    )
    cli.add_argument(
        "--value-residual-lr-mult",
        type=float,
        default=1.0,
        help="公开价值残差旁路预热期相对主干的学习率倍率（默认 1.0 关闭倍率预热）",
    )
    cli.add_argument(
        "--value-residual-warmup-updates",
        type=int,
        default=0,
        help="自挂载公开价值残差旁路起保留学习率倍率的策略更新数（默认 0）",
    )
    cli.add_argument(
        "--freeze-base-value-mlp",
        action="store_true",
        help="启用公开价值残差旁路时冻结旧 mlp 参数（纯 Plasticity Injection 模式）",
    )
    cli.add_argument("--pub-vtrace-weight", type=float, default=0.5)
    cli.add_argument("--pub-value-smoothing", type=float, default=0.03)
    cli.add_argument(
        "--smooth-terminal-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="仅对真实终局有效帧施加公开胜率标签平滑（默认开启），传 --no-smooth-terminal-only 用于旧版 A/B 消融",
    )
    cli.add_argument(
        "--value-residual-max-grad-norm",
        type=float,
        default=1.0,
        help="公开价值宽残差旁路独立梯度裁剪上限（默认 1.0；设为 0 则沿用主网联合梯度裁剪）",
    )
    cli.add_argument(
        "--pub-priv-raw-blend",
        type=float,
        default=0.0,
        help="将无偏原奖特权价值混合入公开价值目标的比例 α ∈ [0, 1]（默认 0.0 关闭；>0 需开启 --enable-raw-head）",
    )
    cli.add_argument(
        "--enable-raw-head",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="为特权评论家挂载零初始化 385 参数无偏原奖线性头 delta_raw（默认关闭以保持存量断点 100% 兼容）",
    )
    cli.add_argument(
        "--endgame-bank-jsonl",
        type=Path,
        default=None,
        help="可选错题残局库 JSONL 路径（自动隔离 holdout 并按 8 类均衡 + 在线 EMA 优先注入残局重置）",
    )
    cli.add_argument(
        "--endgame-mix-prob",
        type=float,
        default=0.0,
        help="稳态错题残局重置混合比例（默认 0.0 关闭；配合 --endgame-bank-jsonl 可设如 0.15）",
    )
    cli.add_argument(
        "--endgame-warmup-updates",
        type=int,
        default=500,
        help="错题残局混合比例从 0.0 爬坡至 --endgame-mix-prob 的更新步数（默认 500）",
    )
    cli.add_argument(
        "--endgame-holdout-series",
        type=Path,
        default=None,
        help="可选额外禁入留出集 series_id 清单文件（文本逐行或 JSON 数组，强化零泄漏隔离）",
    )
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
        default=None,
        help="冻结克星池满容淘汰策略：fifo 先进先出，strength 优先淘汰主网胜率最高者",
    )
    cli.add_argument(
        "--exploiter-hole-patch-prob",
        type=float,
        default=None,
        help="新毕业克星的补洞保底对局占比（如 0.10，主网胜率回升至 >=0.5 自动退出保底）",
    )
    cli.add_argument(
        "--external-anchor",
        action="append",
        help="注册不可淘汰的外部固定锚点 [<id>=]<path>[@<sha256>]（可重复传入）",
    )
    cli.add_argument(
        "--external-anchor-decks-dir",
        type=Path,
        default=None,
        help="可选构筑目录：将目录内全部构筑绑定为外部锚点的 forced_deck_ids（仅锁定克星席，主网席仍抽全卡池）",
    )
    cli.add_argument(
        "--external-exploiter-dir",
        type=Path,
        default=None,
        help="监听独立克星 GPU 毕业落盘 *.meta.json 与 *.de.json 的共享目录（自动热加载入池）",
    )
    cli.add_argument(
        "--external-exploiter-poll-interval",
        type=int,
        default=20,
        help="轮询 --external-exploiter-dir 的主网更新间隔",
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
    args = _parse_main_recipe(cli, argv)
    if args.threaded_prefetch:
        if args.profile_timing:
            cli.error("--threaded-prefetch cannot share the synchronous --profile-timing timer across threads")
        args.pipe0_prefetch = True
    if args.async_max_lag == 1:
        args.async_dual_stream = True
    if args.async_dual_stream:
        args.role_deficit_scheduler = True
    if not math.isfinite(args.min_learner_chain_ess) or not 0.0 <= args.min_learner_chain_ess <= 1.0:
        cli.error("--min-learner-chain-ess must be in [0, 1]")
    prob_args = (args.self_play_prob, args.history_prob, args.exploiter_prob)
    if any(p is not None for p in prob_args):
        if any(p is None for p in prob_args):
            cli.error("--self-play-prob, --history-prob and --exploiter-prob must be supplied together")
        assert args.self_play_prob is not None and args.history_prob is not None and args.exploiter_prob is not None
        if any(p < 0.0 or p > 1.0 for p in prob_args) or not math.isclose(
            args.self_play_prob + args.history_prob + args.exploiter_prob, 1.0, abs_tol=1e-6
        ):
            cli.error("league role probabilities must lie in [0, 1] and sum to 1.0")
    if args.exploiter_hole_patch_prob is not None and not 0.0 <= args.exploiter_hole_patch_prob <= 1.0:
        cli.error("--exploiter-hole-patch-prob must lie in [0, 1]")
    if args.active_exploiter_opponents < 1 or args.external_exploiter_poll_interval < 1:
        cli.error("--active-exploiter-opponents and --external-exploiter-poll-interval must be positive")
    if not math.isfinite(args.reranker_lr_mult) or args.reranker_lr_mult <= 0:
        cli.error("--reranker-lr-mult must be finite and positive")
    if min(args.reranker_warmup_updates, args.reranker_detach_z_updates) < 0:
        cli.error("reranker warmup and detach updates must be nonnegative")
    if args.value_head_residual_dim < 0:
        cli.error("--value-head-residual-dim must be nonnegative")
    if not math.isfinite(args.value_residual_lr_mult) or args.value_residual_lr_mult <= 0:
        cli.error("--value-residual-lr-mult must be finite and positive")
    if args.value_residual_warmup_updates < 0:
        cli.error("--value-residual-warmup-updates must be nonnegative")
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
            args.active_opponent_refresh_games,
            args.snapshot_gpu_cache,
        )
        < 1
    ):
        cli.error("environment, step, interval and capacity arguments must be positive")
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
    if not math.isfinite(args.pub_vtrace_weight) or args.pub_vtrace_weight < 0.0:
        cli.error("pub-vtrace-weight must be nonnegative and finite")
    if not 0.0 <= args.pub_value_smoothing <= 1.0:
        cli.error("pub-value-smoothing must be in [0, 1]")
    if not math.isfinite(args.value_residual_max_grad_norm) or args.value_residual_max_grad_norm < 0.0:
        cli.error("--value-residual-max-grad-norm must be finite and >= 0")
    if not math.isfinite(args.pub_priv_raw_blend) or not 0.0 <= args.pub_priv_raw_blend <= 1.0:
        cli.error("--pub-priv-raw-blend must be finite and in [0, 1]")
    if args.pub_priv_raw_blend > 0.0 and not args.enable_raw_head:
        cli.error("--pub-priv-raw-blend > 0 requires --enable-raw-head")
    if not math.isfinite(args.endgame_mix_prob) or not 0.0 <= args.endgame_mix_prob <= 1.0:
        cli.error("--endgame-mix-prob must be finite and in [0, 1]")
    if args.endgame_warmup_updates < 0:
        cli.error("--endgame-warmup-updates must be nonnegative")
    if args.endgame_mix_prob > 0.0 and args.endgame_bank_jsonl is None:
        cli.error("--endgame-mix-prob > 0 requires --endgame-bank-jsonl")
    if args.endgame_holdout_series is not None and args.endgame_bank_jsonl is None:
        cli.error("--endgame-holdout-series requires --endgame-bank-jsonl")
    if args.resume and args.init_checkpoint:
        cli.error("--resume and --init-checkpoint are mutually exclusive")
    if args.reheat_reranker and (not args.init_checkpoint or not args.enable_transition):
        cli.error("--reheat-reranker requires --init-checkpoint and --enable-transition")
    if args.reheat_value_residual:
        if args.resume is None and args.init_checkpoint is None:
            cli.error("--reheat-value-residual requires --resume or --init-checkpoint")
        if args.value_residual_warmup_updates < 1 or args.value_residual_lr_mult <= 1.0:
            cli.error(
                "--reheat-value-residual requires --value-residual-warmup-updates >= 1 "
                "and --value-residual-lr-mult > 1.0"
            )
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


def _check_backbone(saved_cfg: dict, metadata: dict[str, str], saved: dict) -> None:
    if saved_cfg.get("num_syn_bits") or saved_cfg.get("use_deck_summary"):
        raise ValueError("retired backbone: num_syn_bits and use_deck_summary must be disabled")
    if saved.get("embedding_sha256") != metadata["embedding_sha256"]:
        raise ValueError("checkpoint embedding_sha256 mismatch")


def _warmup_origin(args: argparse.Namespace, source_dim: int) -> int:
    # 更新年龄 = policy_version - origin，负起点能让后续续训保留已完成的预热。
    if args.reheat_reranker and source_dim != 28:
        raise ValueError("--reheat-reranker requires a mature trans28.v1 checkpoint")
    if source_dim == 28 and not args.reheat_reranker:
        return -max(args.reranker_warmup_updates, args.reranker_detach_z_updates)
    return 0


def _value_residual_origin(
    args: argparse.Namespace,
    *,
    target_dim: int,
    source_dim: int,
    policy_version: int = 0,
    saved_origin: int | None = None,
) -> int:
    """计算公开价值残差旁路的学习率预热起点

    Args:
        args: 解析后的训练 CLI 参数。
        target_dim: 目标模型的公开价值残差隐层维度。
        source_dim: 源断点或初始化权重的公开价值残差隐层维度。
        policy_version: 续训断点的当前策略版本；新建或热启动时为 0。
        saved_origin: 续训断点记录的历史预热起点；无断点或首次升级时为 None。

    Returns:
        供 `policy_version - origin < value_residual_warmup_updates` 判定的整数起点。

    Raises:
        ValueError: 对不含公开价值残差旁路的源权重启用 `--reheat-value-residual`。
    """
    if args.reheat_value_residual:
        if not target_dim or not source_dim:
            raise ValueError("--reheat-value-residual requires a checkpoint with value_head_residual_dim > 0")
        return int(policy_version)
    if not target_dim:
        return -args.value_residual_warmup_updates
    if not source_dim:
        return int(policy_version)
    if saved_origin is not None:
        return int(saved_origin)
    return -args.value_residual_warmup_updates


def _init_from_pt(ckpt: dict, model: V4Model, metadata: dict[str, str]) -> None:
    _check_backbone(ckpt["model_config"], metadata, ckpt)
    if ckpt.get("feat_abi_version") != "feat4" or ckpt.get("card_ids_sha256") != metadata["card_ids_sha256"]:
        raise ValueError("init checkpoint ABI or card_ids_sha256 mismatch")
    state = ckpt["model"]
    if model.config.transition_dim and not ckpt["model_config"].get("transition_dim"):
        state = _with_reranker(state, model)
    if getattr(model.config, "value_head_residual_dim", 0) and not ckpt["model_config"].get("value_head_residual_dim"):
        state = _with_value_residual(state, model)
    model.load_state_dict(state)


def _league_config(args: argparse.Namespace, saved: dict | None = None) -> PFSPLeague:
    league = (
        _league_from_dict(saved)
        if saved is not None
        else PFSPLeague(
            exploiter_eviction_mode="fifo",
            hole_patch_prob=0.0,
        )
    )
    if args.self_play_prob is not None:
        league.self_play_prob = float(args.self_play_prob)
        league.history_prob = float(args.history_prob)
        league.exploiter_prob = float(args.exploiter_prob)
    if args.exploiter_eviction is not None:
        league.exploiter_eviction_mode = args.exploiter_eviction
    if args.exploiter_hole_patch_prob is not None:
        league.hole_patch_prob = args.exploiter_hole_patch_prob
    return league


def _learner_optimizer(
    model: V4Model, critic: PrivilegedCritic, args: argparse.Namespace, device: torch.device
) -> torch.optim.AdamW:
    # 原训练配置保留单组和旧参数顺序，使已有 AdamW 动量仍按原索引恢复。
    params = [*model.parameters(), *critic.parameters()]
    reranker = model.decoder.reranker
    reranker_params = list(reranker.parameters()) if reranker is not None else []
    val_res = model.encoder.value_head.residual
    val_res_params = list(val_res.parameters()) if val_res is not None else []
    raw_head = getattr(critic, "delta_raw", None)
    raw_head_params = list(raw_head.parameters()) if raw_head is not None else []
    excluded = {id(p) for p in (*reranker_params, *val_res_params, *raw_head_params)}
    if excluded:
        params = [p for p in params if id(p) not in excluded]
    groups = [{"params": params}]
    if reranker_params:
        groups.append({"params": reranker_params, "name": "reranker", "lr": args.lr * args.reranker_lr_mult})
    if val_res_params:
        groups.append({"params": val_res_params, "name": "value_residual", "lr": args.lr * args.value_residual_lr_mult})
    if raw_head_params:
        groups.append({"params": raw_head_params, "name": "critic_raw_head", "lr": args.lr})
    return torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay, fused=device.type == "cuda")


def _schedule_learner(
    optimizer: torch.optim.Optimizer,
    lr: float,
    reranker_multiplier: float = 1.0,
    value_residual_multiplier: float = 1.0,
) -> None:
    for group in optimizer.param_groups:
        name = group.get("name")
        mult = (
            reranker_multiplier
            if name == "reranker"
            else value_residual_multiplier
            if name == "value_residual"
            else 1.0
        )
        group["lr"] = lr * mult


def _with_reranker(state: dict[str, torch.Tensor], model: V4Model) -> dict[str, torch.Tensor]:
    # 主网和参考网共用零输出的新头，其他旧键仍由 load_state_dict 严格核验。
    prefix = "decoder.reranker."
    if any(k.startswith(prefix) for k in state):
        raise ValueError("legacy checkpoint contains undeclared reranker parameters")
    head = model.decoder.reranker
    if head is None or torch.count_nonzero(head.out.weight):
        raise ValueError("transition warm start requires an exactly zero output projection")
    return {**state, **{prefix + k: v for k, v in head.state_dict().items()}}


def _with_value_residual(state: dict[str, torch.Tensor], model: V4Model) -> dict[str, torch.Tensor]:
    # 增量挂载公开价值残差旁路时，确保输出层权重与偏置均严格为零。
    prefix = "encoder.value_head.residual."
    if any(k.startswith(prefix) for k in state):
        raise ValueError("legacy checkpoint contains undeclared value residual parameters")
    head = model.encoder.value_head.residual
    if head is None or torch.count_nonzero(head.out.weight) or torch.count_nonzero(head.out.bias):
        raise ValueError("value residual warm start requires strictly zero output projection")
    return {**state, **{prefix + k: v for k, v in head.state_dict().items()}}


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
) -> None:
    # 旧参数仍按原组和原次序保存，新增组必须紧接已有组之后且尚无任何动量。
    for key in ("model", "reg_net"):
        ckpt[key] = _with_reranker(ckpt[key], model)
    _append_optimizer_group(ckpt["optimizer"], optimizer, "reranker")


def _with_critic_raw_head(state: dict[str, torch.Tensor], critic: PrivilegedCritic) -> dict[str, torch.Tensor]:
    """向未含无偏原奖头的旧特权评论家断点补入严格零初始化的 `delta_raw` 参数"""
    prefix = "delta_raw."
    if any(k.startswith(prefix) for k in state):
        raise ValueError("legacy critic checkpoint contains undeclared delta_raw parameters")
    head = critic.delta_raw
    if head is None or torch.count_nonzero(head.weight) or torch.count_nonzero(head.bias):
        raise ValueError("critic raw head warm start requires strictly zero delta_raw weights and bias")
    return {**state, **{prefix + k: v for k, v in head.state_dict().items()}}


def _upgrade_critic_raw_head(
    ckpt: dict[str, Any],
    critic: PrivilegedCritic,
    optimizer: torch.optim.AdamW,
) -> None:
    """续训时原地为特权评论家挂接零初始化 `delta_raw` 并完整保留所有既有 AdamW 动量"""
    ckpt["critic"] = _with_critic_raw_head(ckpt["critic"], critic)
    _append_optimizer_group(ckpt["optimizer"], optimizer, "critic_raw_head")


def _upgrade_value_residual(
    ckpt: dict[str, Any],
    model: V4Model,
    optimizer: torch.optim.AdamW,
) -> None:
    # 续训时原地挂接零初始化的公开价值残差旁路，保留全部既有主干与重排头 AdamW 动量。
    for key in ("model", "reg_net"):
        ckpt[key] = _with_value_residual(ckpt[key], model)
    _append_optimizer_group(ckpt["optimizer"], optimizer, "value_residual")


def _check_resume_assets(ckpt: dict[str, Any], metadata: dict[str, str], pack_sha256: str) -> None:
    # 同一组卡号可能对应不同规则包，仍需核验包指纹。
    # 旧版常规断点未记录规则包指纹，仍须由启动方对照资产锁核验。
    if ckpt.get("feat_abi_version") != "feat4":
        raise ValueError("resume checkpoint ABI mismatch")
    for name, digest in metadata.items():
        if ckpt.get(name) != digest:
            raise ValueError(f"resume checkpoint {name} mismatch")
    if "pack_sha256" in ckpt and ckpt["pack_sha256"] != pack_sha256:
        raise ValueError("resume checkpoint pack_sha256 mismatch")


def _load_optimizer_state(optimizer: torch.optim.AdamW, state: dict[str, Any]) -> None:
    # AdamW 使用载入的 param_groups 决定 step 张量设备，须在恢复之前选定融合路径。
    fused = optimizer.defaults["fused"]
    param_groups = [
        dict(group, fused=fused, foreach=None if fused else group.get("foreach")) for group in state["param_groups"]
    ]
    optimizer.load_state_dict({**state, "param_groups": param_groups})


def main() -> None:
    """运行多卡 R-NaD 与分角色 PFSP 主训练循环"""

    args = parse_args()
    if dry_run(args):
        return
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

        # 外部毕业清单在 CPU 上广播，避免使用显存传递 Python 对象。
        pool_group = (
            dist.new_group(backend="gloo")
            if args.external_exploiter_dir and world_size > 1 and device.type == "cuda"
            else None
        )
        ext = bridge(training=True)
        rules = Feat4Rules.from_args(args)
        pool_kwargs = rules.pool_kwargs()
        if args.enable_transition:
            pool_kwargs["enable_transition"] = True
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
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
        if ckpt is not None:
            # 只恢复活跃组件。旧断点的压缩样本分片无需反序列化。
            for obsolete in ("all_pass_aux", "exploiter", "rank_pools", "consequence_aux"):
                ckpt.pop(obsolete, None)

        init_pt = None
        if args.init_checkpoint and args.init_checkpoint.suffix != ".safetensors":
            init_pt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        if ckpt is not None or init_pt is not None:
            saved = ckpt if ckpt is not None else init_pt
            raw_cfg = dict(saved["model_config"])
            _check_backbone(raw_cfg, metadata, saved)
            del saved
            if "buckets" in raw_cfg:
                raw_cfg["buckets"] = tuple(raw_cfg["buckets"])
            base_cfg = V4ModelConfig(**raw_cfg)
        elif args.init_checkpoint:
            base_cfg = read_v4_config_from_safetensors(args.init_checkpoint)
        else:
            base_cfg = _build_config(resolved_tier)
        if base_cfg.num_syn_bits or base_cfg.use_deck_summary:
            raise ValueError("Stage 2 requires a plain feat4 or trans28.v1 backbone")
        if base_cfg.transition_dim and not args.enable_transition:
            raise ValueError("trans28.v1 checkpoint requires --enable-transition")
        if resolved_tier == "auto" or (args.enable_transition and ckpt is not None):
            resolved_tier = _infer_tier_name(base_cfg)
            if args.tier not in ("auto", resolved_tier):
                raise ValueError(f"--tier {args.tier!r} does not match resume checkpoint tier {resolved_tier!r}")
            cfg = base_cfg if ckpt is not None else replace(base_cfg, card_id_dropout=0.0)
        else:
            cfg = _build_config(resolved_tier)
        if args.enable_transition:
            cfg = replace(cfg, transition_dim=28)
        elif cfg.transition_dim:
            raise ValueError("trans28.v1 checkpoint requires --enable-transition")
        if args.value_head_residual_dim:
            if base_cfg.value_head_residual_dim and base_cfg.value_head_residual_dim != args.value_head_residual_dim:
                raise ValueError(
                    f"--value-head-residual-dim {args.value_head_residual_dim} conflicts with checkpoint "
                    f"value_head_residual_dim {base_cfg.value_head_residual_dim}"
                )
            cfg = replace(cfg, value_head_residual_dim=args.value_head_residual_dim)
        elif base_cfg.value_head_residual_dim:
            cfg = replace(cfg, value_head_residual_dim=base_cfg.value_head_residual_dim)
        if args.freeze_base_value_mlp and not cfg.value_head_residual_dim:
            raise ValueError("--freeze-base-value-mlp requires --value-head-residual-dim > 0")
        if cfg.num_syn_bits or cfg.use_deck_summary:
            raise ValueError("Stage 2 requires a plain feat4 or trans28.v1 backbone")
        args.tier = resolved_tier

        saved_has_raw_head = bool(ckpt is not None and "delta_raw.weight" in ckpt.get("critic", {}))
        value_cfg = build_value_update_config(args, enable_raw_head=(args.enable_raw_head or saved_has_raw_head))
        endgame_curriculum = build_endgame_curriculum(args, pack_sha256=pack_sha256)
        endgame_lock = threading.RLock() if endgame_curriculum is not None else None

        model = V4Model(cfg, table).to(device)
        critic = PrivilegedCritic(cfg, enable_raw_head=value_cfg.enable_raw_head).to(device)
        reg_net = V4Model(cfg, table).to(device).requires_grad_(False).eval()

        hotstart_from_safetensors = (
            args.init_checkpoint is not None and args.resume is None and args.init_checkpoint.suffix == ".safetensors"
        )
        if args.init_checkpoint is not None and args.resume is None:
            if hotstart_from_safetensors and (cfg.transition_dim or cfg.value_head_residual_dim):
                parent_cfg = read_v4_config_from_safetensors(args.init_checkpoint)
                target = replace(cfg, card_id_dropout=parent_cfg.card_id_dropout)
                loaded_public = warm_start_with_new_modules(args.init_checkpoint, target, table)
                model.load_state_dict(loaded_public.state_dict())
                del loaded_public
            elif hotstart_from_safetensors:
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
                _init_from_pt(init_pt, model, metadata)
                del init_pt

        reg_net.load_state_dict(model.state_dict())
        optimizer = _learner_optimizer(model, critic, args, device)
        if args.freeze_base_value_mlp:
            model.encoder.value_head.mlp.requires_grad_(False)

        league: PFSPLeague | None = _league_config(args) if args.enable_league else None
        start_update = 0
        policy_version = 0
        reranker_origin = _warmup_origin(args, base_cfg.transition_dim) if args.init_checkpoint else 0
        value_residual_origin = (
            _value_residual_origin(
                args,
                target_dim=cfg.value_head_residual_dim,
                source_dim=base_cfg.value_head_residual_dim,
            )
            if ckpt is None
            else -args.value_residual_warmup_updates
        )
        parent_sha256 = (
            _sha256_file(args.init_checkpoint)
            if (cfg.transition_dim or cfg.value_head_residual_dim) and args.init_checkpoint
            else None
        )
        critic_warmup_until = args.critic_warmup_updates if args.reset_priv_critic else 0
        counters = {"completed_games": 0, "error_games": 0, "cap_games": 0}

        if ckpt is not None:
            saved_rules = Feat4Rules.from_replay(ckpt)
            if saved_rules.payment_version != rules.payment_version:
                raise ValueError("resume checkpoint payment_version mismatch")
            if saved_rules.suppress_basic_runes != rules.suppress_basic_runes:
                raise ValueError("resume checkpoint suppress_basic_runes mismatch")
            _check_resume_assets(ckpt, metadata, pack_sha256)
            saved_trans_dim = int(ckpt.get("model_config", {}).get("transition_dim", 0))
            if saved_trans_dim and not cfg.transition_dim:
                raise ValueError("trans28.v1 checkpoint requires --enable-transition")
            if cfg.transition_dim:
                if ckpt.get("feature_set", ["feat4"]) != base_cfg.feature_set:
                    raise ValueError("resume checkpoint feature_set mismatch")
                if not base_cfg.transition_dim:
                    _upgrade_transition(ckpt, model, optimizer)
                    reranker_origin = int(ckpt.get("policy_version", ckpt["update"]))
                    parent_sha256 = _sha256_file(args.resume)
                else:
                    reranker_origin = int(ckpt["reranker_origin"])
                    parent_sha256 = ckpt.get("parent_sha256")
            ckpt_policy_version = int(ckpt.get("policy_version", ckpt["update"]))
            value_residual_origin = _value_residual_origin(
                args,
                target_dim=cfg.value_head_residual_dim,
                source_dim=base_cfg.value_head_residual_dim,
                policy_version=ckpt_policy_version,
                saved_origin=ckpt.get("value_residual_origin") if base_cfg.value_head_residual_dim else None,
            )
            if cfg.value_head_residual_dim and not base_cfg.value_head_residual_dim:
                _upgrade_value_residual(ckpt, model, optimizer)
                if parent_sha256 is None:
                    parent_sha256 = _sha256_file(args.resume)
            if value_cfg.enable_raw_head and not saved_has_raw_head:
                _upgrade_critic_raw_head(ckpt, critic, optimizer)
            model.load_state_dict(ckpt["model"])
            critic.load_state_dict(ckpt["critic"])
            reg_net.load_state_dict(ckpt["reg_net"])
            _load_optimizer_state(optimizer, ckpt["optimizer"])
            start_update = int(ckpt.get("update", 0))
            policy_version = int(ckpt.get("policy_version", start_update))
            # torchrun 从 latest.pt 重启时不会重复传初始参数，提前中断也要先跑完 Critic 预热。
            critic_warmup_until = int(ckpt.get("critic_warmup_until", critic_warmup_until))
            counters.update({k: int(v) for k, v in ckpt.get("counters", {}).items()})
            if league is not None and ckpt.get("league") is not None and not args.reset_league:
                league = _league_config(args, ckpt["league"])
                if args.reset_exploiters:
                    league.snapshots = [s for s in league.snapshots if not (s.role == "exploiter" and not s.pinned)]
            if endgame_curriculum is not None and ckpt.get("endgame_curriculum_state") is not None:
                endgame_curriculum.load_state_dict(ckpt["endgame_curriculum_state"])
            del ckpt

        broadcast_modules(model, critic, reg_net)
        export_metadata = {**metadata, "parent_sha256": parent_sha256} if parent_sha256 else metadata
        transition_metadata: dict[str, Any] = {}
        if cfg.transition_dim:
            transition_metadata.update(
                feature_set=cfg.feature_set,
                parent_sha256=parent_sha256,
                reranker_origin=reranker_origin,
                reranker_lr_mult=args.reranker_lr_mult,
                reranker_warmup_updates=args.reranker_warmup_updates,
                reranker_detach_z_updates=args.reranker_detach_z_updates,
            )
        if cfg.value_head_residual_dim:
            transition_metadata.update(
                value_residual_origin=value_residual_origin,
                value_residual_lr_mult=args.value_residual_lr_mult,
                value_residual_warmup_updates=args.value_residual_warmup_updates,
                freeze_base_value_mlp=bool(args.freeze_base_value_mlp),
            )
            if rank == 0 and args.reheat_value_residual:
                print(
                    f"[V7-ValueHead] Reheated value residual warmup origin -> {value_residual_origin} "
                    f"(mult={args.value_residual_lr_mult:.2f}, warmup={args.value_residual_warmup_updates})",
                    flush=True,
                )
        snapshot_cache = CompiledSnapshotCache(
            cfg, table, device, gpu_cache_size=args.snapshot_gpu_cache, metadata=metadata
        )
        league_lock = threading.RLock()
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
        next_game_id = [rank * 100_000_000_000 + start_update * 10_000]
        diagnostics = ChainDiagnostics()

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
            anchor_forced_decks: tuple[str, ...] | None = None
            if args.external_anchor_decks_dir is not None:
                anchor_forced_decks = load_deck_ids_from_dir(args.external_anchor_decks_dir)
                pool_deck_set = set(pool.deck_ids)
                missing_decks = [dk for dk in anchor_forced_decks if dk not in pool_deck_set]
                if missing_decks:
                    raise ValueError(
                        f"external anchor decks missing from training pool ({len(missing_decks)}): {missing_decks[:5]}"
                    )
            added_anchors, updated_anchors = register_external_anchors(
                league,
                external_anchors,
                forced_deck_ids=anchor_forced_decks,
            )
            deck_note = f" forced_decks={len(anchor_forced_decks)}" if anchor_forced_decks else ""
            if rank == 0 and added_anchors:
                print(
                    f"[V7-League] Registered {len(added_anchors)} pinned external anchors: {added_anchors}"
                    f"{deck_note} (probs self={league.self_play_prob:.2f} hist={league.history_prob:.2f} "
                    f"exp={league.exploiter_prob:.2f} hole_patch={league.hole_patch_prob:.2f} "
                    f"evict={league.exploiter_eviction_mode})",
                    flush=True,
                )
            if rank == 0 and updated_anchors:
                print(
                    f"[V7-League] Updated pinned external anchors{deck_note} (EMA reset): {updated_anchors}",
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

        endgame_step_ref = [start_update]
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
            endgame_curriculum=endgame_curriculum,
            endgame_step=start_update,
            endgame_lock=endgame_lock,
        )

        denom_version = denominator_version_tag(
            world_size=world_size,
            num_envs=args.num_envs,
            unroll_steps=args.unroll_steps,
        )
        lag_reg_monitor = LagAndRegBoundaryMonitor(reg_update_interval=args.reg_update_interval)

        collect_main = partial(
            _collect_unroll,
            pool,
            main_episodes,
            main_frozen_model=None,
            snapshot_cache=snapshot_cache,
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
            error_log=args.out_dir / f"rejected_rank{rank}.jsonl",
            error_rules=rules,
            deck_weights=deck_weights,
            pipe0_prefetch=args.pipe0_prefetch,
            prefetch_executor=prefetch_executor,
            league_lock=league_lock,
            rejection_ledger=rejection_ledger,
            endgame_curriculum=endgame_curriculum,
            endgame_step_ref=endgame_step_ref,
            endgame_lock=endgame_lock,
        )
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

            def _async_collect_callback(
                frozen_policy: V4Model,
                _seg_policy_ver: int,
                samp_stream: torch.cuda.Stream | None,
            ) -> tuple[RolloutBatch, dict[str, Any]]:
                s_timing = Stage2Timing(device, stream=samp_stream) if args.profile_timing else None
                return collect_main(learner_model=frozen_policy, timing=s_timing, stage_side_effects=True)

            dual_runner = HomogeneousDualStreamRunner(
                device=device,
                double_buffer=double_buffer,
                credit_controller=credit_ctrl,
                collect_fn=_async_collect_callback,
                fault_channel=fault_channel,
                rejection_ledger=rejection_ledger,
                value_update_config=value_cfg,
            )

        num_params = sum(p.numel() for p in model.parameters())
        if rank == 0:
            print(
                f"[V4-Stage2] tier={args.tier} params={num_params:,} world_size={world_size} "
                f"envs={args.num_envs}/gpu unroll={args.unroll_steps} chunk={args.learner_chunk_steps} "
                f"keep_k={args.keep_k_chunks} async={args.async_dual_stream}(max_lag={args.async_max_lag}) "
                f"pipe0={args.pipe0_prefetch} denom={denom_version} "
                f"role_sched={isinstance(opp_mgr, RoleDeficitScheduler)} cores={bound_cores} "
                f"league={args.enable_league} bf16={use_bf16} "
                f"snapshot_gpu_cache={args.snapshot_gpu_cache} "
                f"fold_runes={args.fold_equivalent_runes} proposal={args.proposal_mode} "
                f"threaded_prefetch={args.threaded_prefetch} pub_vtrace_weight={args.pub_vtrace_weight} "
                f"value_fix=(term_only={value_cfg.smooth_terminal_only},"
                f"res_clip={value_cfg.effective_residual_grad_norm()},"
                f"raw_head={value_cfg.enable_raw_head},raw_blend={value_cfg.pub_priv_raw_blend}) "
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
            endgame_step_ref[0] = update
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

            lr = cosine_lr(update - 1, args.total_updates, args.lr, args.warmup_frac, args.min_lr_ratio)
            # 策略版本只在公开网实际更新后递增，避免把父网训练和 Critic 预热计入新头预热。
            age = policy_version - reranker_origin
            reranker_mult = args.reranker_lr_mult if cfg.transition_dim and age < args.reranker_warmup_updates else 1.0
            val_res_age = policy_version - value_residual_origin
            val_res_mult = (
                args.value_residual_lr_mult
                if cfg.value_head_residual_dim and val_res_age < args.value_residual_warmup_updates
                else 1.0
            )
            detach_z = bool(cfg.transition_dim and age < args.reranker_detach_z_updates)
            _schedule_learner(optimizer, lr, reranker_mult, val_res_mult)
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

            # 主策略更新步。
            in_critic_warmup = update <= critic_warmup_until
            saved_latest_here = update % args.checkpoint_interval == 0 or is_final_update
            save_archive_here = args.archive_checkpoint_interval > 0 and (
                update % args.archive_checkpoint_interval == 0 or is_final_update
            )
            drain_after_step = is_final_update or saved_latest_here or save_archive_here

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
                    diagnostics=diagnostics,
                )
            else:
                rollout, r_stats = collect_main(learner_model=model, timing=timing)

            # 跨卡同步游戏统计与 PFSP 联赛胜负记录（按确定发局序去重回写，支持 draining，P0-4）。
            active = rollout.policy_mask & rollout.valid_mask
            covered = sum(
                rec.trans_valid
                for row, mask in zip(rollout.steps, active, strict=True)
                for rec, use in zip(row, mask, strict=True)
                if use
            )
            g_vec = torch.tensor(
                [
                    r_stats["completed_games"],
                    r_stats["error_games"],
                    r_stats["cap_games"],
                    r_stats["history_games"],
                    r_stats["exploiter_games"],
                    int(active.sum()),
                    covered,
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

            if endgame_curriculum is not None:
                local_eg: list[tuple[str, float]] = r_stats.get("endgame_outcomes", [])
                if world_size > 1:
                    gathered_eg: list[list[tuple[str, float]]] = [None] * world_size  # type: ignore[list-item]
                    dist.all_gather_object(gathered_eg, local_eg)
                    all_eg = [item for sub in gathered_eg for item in sub]
                else:
                    all_eg = local_eg
                if all_eg:
                    assert endgame_lock is not None
                    with endgame_lock:
                        endgame_curriculum.record_outcomes(all_eg)

            value_runner_kwargs = (
                dual_runner.runner_update_kwargs() if dual_runner is not None else value_cfg.runner_kwargs()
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
                eta=args.rnad_eta,
                log_ratio_clip=args.log_ratio_clip,
                vtrace_value_clip=args.vtrace_value_clip,
                adv_clip=args.adv_clip,
                neg_prob_floor=args.neg_prob_floor,
                detach_z=detach_z,
                policy_card_id_dropout=args.policy_card_id_dropout,
                entropy_coef=args.entropy_coef,
                z_weight=args.z_loss_weight,
                logit_l2_weight=args.logit_l2_weight,
                pub_vtrace_weight=args.pub_vtrace_weight,
                pub_value_smoothing=args.pub_value_smoothing,
                critic_warmup=in_critic_warmup,
                grad_clip=args.grad_clip,
                timing=timing,
                keep_k_chunks=args.keep_k_chunks,
                **value_runner_kwargs,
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
                if rank == 0:
                    checkpoint_meta: dict[str, Any] = {
                        **metadata,
                        **transition_metadata,
                        "pack_sha256": pack_sha256,
                        "world_size": world_size,
                        "critic_warmup_until": critic_warmup_until,
                        "action_rules": rules.metadata(),
                        "denominator_mode": "per_rank_equal",
                        "denominator_version": denom_version,
                        "async_dual_stream": bool(args.async_dual_stream),
                        "async_max_lag": int(args.async_max_lag),
                        "policy_version": int(policy_version),
                        "value_update_config": value_cfg.metadata_dict(),
                        "rejection_ledger": rejection_ledger.summary_dict(),
                    }
                    if isinstance(opp_mgr, RoleDeficitScheduler):
                        checkpoint_meta["role_scheduler"] = opp_mgr.metrics()
                    if endgame_curriculum is not None:
                        checkpoint_meta["endgame_curriculum_state"] = endgame_curriculum.state_dict()
                        checkpoint_meta["endgame_curriculum"] = endgame_curriculum.summary_metrics(step=update)
                    ckpt_kwargs = dict(
                        update=update,
                        tier=args.tier,
                        model=model,
                        critic=critic,
                        reg_net=reg_net,
                        optimizer=optimizer,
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
                if world_size > 1:
                    dist.barrier()

            window_samples += args.num_envs * args.unroll_steps * world_size
            if update % args.log_interval == 0 or is_final_update:
                now = time.perf_counter()
                sps = window_samples / max(now - t_window, 1e-6)
                t_window = now
                window_samples = 0
                # 双流模式先跨进程求和，再算学习者的比例和 ESS。
                log_diag = diagnostics
                if args.async_dual_stream and world_size > 1:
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
                        "trans_cov": int(g_vec[6].item()) / max(1, int(g_vec[5].item())),
                        **(
                            {"endgame_mix_prob": round(endgame_curriculum.mix_prob_at(update), 6)}
                            if endgame_curriculum is not None
                            else {}
                        ),
                        **({"role_scheduler": opp_mgr.metrics()} if isinstance(opp_mgr, RoleDeficitScheduler) else {}),
                        **{k: round(v, 5) for k, v in metrics.items()},
                        **{k: round(v, 4) for k, v in c_diag.items()},
                    }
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
                        f"ess={row['ess']:.1f} trans_cov={row['trans_cov']:.3f} vram={peak_vram:.2f}G",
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
                "denominator_mode": "per_rank_equal",
                "denominator_version": denom_version,
                "async_dual_stream": bool(args.async_dual_stream),
                "async_max_lag": int(args.async_max_lag),
                "pipe0_prefetch": bool(args.pipe0_prefetch),
                "threaded_prefetch": args.threaded_prefetch,
                "pub_vtrace_weight": args.pub_vtrace_weight,
                "pub_value_smoothing": args.pub_value_smoothing,
                "smooth_terminal_only": value_cfg.smooth_terminal_only,
                "value_residual_max_grad_norm": value_cfg.effective_residual_grad_norm(),
                "pub_priv_raw_blend": value_cfg.pub_priv_raw_blend,
                "enable_raw_head": value_cfg.enable_raw_head,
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
                "lag_reg_monitor": lag_reg_monitor.summary_dict(),
                "rejection_ledger": rejection_ledger.summary_dict(),
                **({"role_scheduler": opp_mgr.metrics()} if isinstance(opp_mgr, RoleDeficitScheduler) else {}),
                **(
                    {"endgame_curriculum": endgame_curriculum.summary_metrics(step=final_update)}
                    if endgame_curriculum is not None
                    else {}
                ),
                "elapsed_seconds": round(elapsed, 2),
                "latest_checkpoint": str(latest_ckpt),
                "inference_weights": str(latest_inf),
                "pack_sha256": pack_sha256,
                "action_rules": rules.metadata(),
                **metadata,
                **transition_metadata,
            }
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
