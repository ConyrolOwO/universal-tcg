"""生成严格按原局种子隔离的 V4.5 链监督训练集与 ≥40 对认证双向翻转留出评测集。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tcg_ai.v4.batch import FEAT4_ABI_VERSION, FEAT4_COLUMNS
from tcg_ai.v4.diagnostics.chain_frames import action_names, label_paired, split_paths
from tcg_ai.v4.training import (
    AllPassSample,
    ChainSupervisionDataset,
    ForkRankingSample,
    action_family_key,
    extract_leaf_with_masks,
)
from tcg_ai.v4.training.chain_supervision import save_obs_npz
from tcg_ai.v4.training.runtime import ROOT, bridge

DEFAULT_PACK = (
    ROOT.parent
    / "tcg_database_v2/packs/stage4-validation/riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak"
)
DEFAULT_DECKS = ROOT / "decks/reference/tournament"
DEFAULT_OUT = ROOT / "target/v45-step2-review"

_REACT_VERBS = frozenset({5, 6, 7, 9, 15, 16, 17})
_RESOURCE_VERBS = frozenset({18, 19})
_GP_SCORE_COL = FEAT4_COLUMNS["global_player"].index("score")
_GP_TARGET_COL = FEAT4_COLUMNS["global_player"].index("win_target")


def _seat_scores(obs: dict[str, Any]) -> tuple[int, list[int], int]:
    """提取 `(viewer_seat, [seat0_score, seat1_score], win_target)`"""
    seat = int(obs["frames"][0, 0])
    gp = obs["global_player"]
    s_viewer = int(gp[0, _GP_SCORE_COL])
    s_opp = int(gp[1, _GP_SCORE_COL])
    win_target = int(gp[0, _GP_TARGET_COL])
    scores = [s_viewer, s_opp] if seat == 0 else [s_opp, s_viewer]
    return seat, scores, win_target


def _chain_top_info(obs: dict[str, Any], card_ids: list[str]) -> dict[str, Any]:
    """读取链顶节点卡名、是否己方控制以及是否带得分事件标记"""
    head = obs["token_header"]
    dyn = obs["entity_dyn"]
    top = np.flatnonzero((head[:, 0] == 11) & (dyn[:, 5] == 1))
    if not len(top):
        return {"top_card": None, "top_own": None, "scoring_event": False}
    ix = int(top[0])
    cid = int(head[ix, 4])
    return {
        "top_card": card_ids[cid] if cid >= 0 else None,
        "top_own": bool(dyn[ix, 8]),
        "scoring_event": bool(dyn[ix, 15]),
    }


def _replay_single_obs(obs_pool: Any, setup: tuple[int, int, int], history: list[list[list[int]]]) -> dict[str, Any]:
    """在单槽观测池中精确重放至当前步并返回含强制步的完整 `feat4` 单帧观测"""
    obs_pool.reset([setup])
    for path in history:
        w = obs_pool.step([(0, path)])[0]
        if w is not None:
            raise RuntimeError("重放单帧历史时提前终局")
    obs = obs_pool.observe()
    obs["abi"] = FEAT4_ABI_VERSION
    return obs


def _eval_all_pass_scratch(
    pool: Any,
    root_actor: int,
    scores_before: list[int],
    win_target: int,
    *,
    src_slot: int = 0,
    scratch_slot: int = 65,
) -> dict[str, Any]:
    """将源槽复制到临时槽 65，连续执行 Pass/唯一强制步直至清栈或终局"""
    pool.diagnostic_copy_slots(src_slot, [scratch_slot])
    for step in range(64):
        seqs = pool.legal_sequences(scratch_slot, 4096)
        paths = split_paths(seqs)
        passes = [p for p in paths if int(p[0, 1]) == 1]
        if passes:
            wire = passes[0].tolist()
        elif seqs["exhaustive"] and len(paths) == 1:
            wire = paths[0].tolist()
        else:
            return {"status": "requires_nonpass_choice", "steps": step}
        winner = pool.step([(scratch_slot, wire)])[0]
        if winner is not None:
            w = int(winner)
            opp_lethal = 1.0 if w != root_actor else 0.0
            own_lethal = 1.0 if w == root_actor else 0.0
            own_d = max(1, win_target - scores_before[root_actor]) if own_lethal > 0.5 else 0
            opp_d = max(1, win_target - scores_before[1 - root_actor]) if opp_lethal > 0.5 else 0
            swing = float(np.clip((own_d - opp_d) / 4.0, -1.0, 1.0))
            return {
                "status": "terminal",
                "winner": w,
                "opp_lethal": opp_lethal,
                "own_lethal": own_lethal,
                "score_swing": swing,
                "steps": step + 1,
            }
        batch = pool.observe_and_legal_batch([scratch_slot], limit=2)
        if len(batch["model_slots"]) == 1:
            obs_after = batch["observation"]
            if int(obs_after["global"][0, 6]) == 0:
                _, scores_after, _ = _seat_scores(obs_after)
                own_d = scores_after[root_actor] - scores_before[root_actor]
                opp_d = scores_after[1 - root_actor] - scores_before[1 - root_actor]
                swing = float(np.clip((own_d - opp_d) / 4.0, -1.0, 1.0))
                return {
                    "status": "cleared",
                    "winner": None,
                    "opp_lethal": 0.0,
                    "own_lethal": 0.0,
                    "score_swing": swing,
                    "scores_after": scores_after,
                    "steps": step + 1,
                }
    return {"status": "depth_cap", "steps": 64}


def _check_provably_lost_public(
    pool: Any,
    root_actor: int,
    *,
    src_slot: int = 0,
    scratch_slot: int = 65,
) -> bool:
    """保守判定当前对局在行动方信息集下是否公开不可挽救必败

    规则：若即使横置/回收所有可用基本符文，行动方在当前链窗口中始终不存在任何可施放/可启动反应，
    则从行动方公开+自有手牌视角出发 100% 不可挽救（对手只需 Pass 即获胜），返回 `True`；
    只要存在任意可施放/启动反应，立即返回 `False`，严防误惩罚存在救招的局面。
    """
    pool.diagnostic_copy_slots(src_slot, [scratch_slot])
    for _ in range(16):
        seqs = pool.legal_sequences(scratch_slot, 4096)
        paths = split_paths(seqs)
        verbs = [int(p[0, 1]) for p in paths]
        if any(v in _REACT_VERBS for v in verbs):
            return False
        res_idx = next((i for i, v in enumerate(verbs) if v in _RESOURCE_VERBS), None)
        if res_idx is None:
            return True
        w = pool.step([(scratch_slot, paths[res_idx].tolist())])[0]
        if w is not None:
            return int(w) != root_actor
        actors = pool.active_actors()
        pos = next((i for i, s in enumerate(actors["slot_ids"].tolist()) if int(s) == scratch_slot), None)
        if pos is None or int(actors["actors"][pos]) != root_actor:
            return True
    return False


def _paired_rollout_diff(
    pool: Any,
    path_a: list[list[int]],
    path_b: list[list[int]],
    root_actor: int,
    *,
    schedule: tuple[tuple[int, int], ...] = ((0, 8), (8, 32), (32, 64)),
    src_slot: int = 0,
) -> dict[str, Any]:
    """在完全相同的隐藏世界与匹配副本槽 RNG 下执行自适应配对终局续演（`path_a - path_b`）"""
    deltas: list[int] = []
    stat: dict[str, Any] = {"n": 0, "delta": 0.0, "lo": -1.0, "hi": 1.0, "label": "uncertain"}
    for start, end in schedule:
        reps = list(range(start + 1, end + 1))
        wins: list[np.ndarray] = []
        for chosen_path in (path_a, path_b):
            pool.diagnostic_copy_slots(src_slot, reps)
            actions: list[tuple[int, list[list[int]]]] = [(r, chosen_path) for r in reps]
            finished: dict[int, int] = {}
            for _ in range(1600):
                winners, errors, _ = pool.step_resilient_and_fold_forced(actions, 64)
                if any(e is not None for e in errors):
                    return {"n": len(deltas), "delta": 0.0, "lo": -1.0, "hi": 1.0, "label": "error"}
                pending = []
                for (slot, _), w in zip(actions, winners, strict=True):
                    if w is None:
                        pending.append(slot)
                    else:
                        finished[slot] = int(w)
                if not pending:
                    break
                actions = pool.tactical_actions_for_slots(pending, temperature=0.65, epsilon=0.025)
            if len(finished) != len(reps):
                return {"n": len(deltas), "delta": 0.0, "lo": -1.0, "hi": 1.0, "label": "timeout"}
            wins.append(np.asarray([int(finished[r] == root_actor) for r in reps], dtype=np.int64))
        deltas.extend((wins[0] - wins[1]).tolist())
        stat = label_paired(deltas)
        if stat["label"] != "uncertain":
            break
        # 早期无效应剪枝：初筛 8 次净胜差不足 2 局或 32 次净胜差不足 7 局时停止扩样，
        # 不放宽置信门槛（反而更保守），避免在中性动作上空耗 128 局续演。
        net = abs(sum(deltas))
        if len(deltas) == 8 and net < 2:
            break
        if len(deltas) == 32 and net < 7:
            break
    return {**stat, "paired_deltas": deltas}


def _find_contrasting_target_pair(obs: dict[str, Any], seqs: dict[str, Any]) -> tuple[int, int, str] | None:
    """在同动作家族中寻找语义差异最大的两个同构目标叶索引（含 SelectTarget/ChooseSet）"""
    paths = split_paths(seqs)
    groups: dict[Any, list[int]] = defaultdict(list)
    for idx, p in enumerate(paths):
        v = int(p[0, 1])
        if v in (21, 23, 24):
            # SelectTarget / ChooseSet / ChooseOrder 的整帧均服务于同一施放主体，p[1] 即为目标指针。
            if len(p) >= 2:
                groups[(0, v)].append(idx)
        elif v in (5, 6, 7, 15, 16, 17):
            if len(p) >= 3:
                groups[action_family_key(p.tolist())].append(idx)

    head = obs["token_header"]
    dyn = obs["entity_dyn"]
    best_pair: tuple[int, int, str] | None = None
    best_priority = -1

    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        # 仅保留长度相同且仅 1 个指针位置不同的同模板叶对。
        by_len: dict[int, list[int]] = defaultdict(list)
        for i in idxs:
            by_len[len(paths[i])].append(i)
        for members in by_len.values():
            if len(members) < 2:
                continue
            sample = members[:16]
            for a_pos in range(len(sample)):
                ia = sample[a_pos]
                pa = paths[ia]
                for ib in sample[a_pos + 1 :]:
                    pb = paths[ib]
                    if not np.array_equal(pa[:, 0], pb[:, 0]):
                        continue
                    diff = np.flatnonzero(pa[:, 1] != pb[:, 1])
                    if len(diff) != 1:
                        continue
                    pos = int(diff[0])
                    if int(pa[pos, 0]) != 1:
                        continue
                    if int(pa[0, 1]) in (5, 6, 7, 15, 16, 17) and pos == 1:
                        continue
                    ta, tb = int(pa[pos, 1]), int(pb[pos, 1])
                    if int(head[ta, 0]) not in (10, 11) or int(head[tb, 0]) not in (10, 11):
                        continue
                    own_a, own_b = bool(dyn[ta, 8]), bool(dyn[tb, 8])
                    might_a, might_b = int(dyn[ta, 0]), int(dyn[tb, 0])
                    if int(head[ta, 0]) == 11 and int(head[tb, 0]) == 11 and own_a != own_b:
                        prio = 200
                        tag = "own_vs_enemy_chain_target"
                    elif own_a != own_b:
                        prio = 100 + abs(might_a - might_b)
                        tag = "own_vs_enemy_target"
                    elif int(head[ta, 4]) != int(head[tb, 4]):
                        prio = 20 + abs(might_a - might_b)
                        tag = "distinct_card_target"
                    else:
                        continue
                    if prio > best_priority:
                        best_priority = prio
                        best_pair = (ia, ib, tag)
    return best_pair


def _collect_holdout(
    ext: Any,
    pack_path: Path,
    decks_dir: Path,
    out_dir: Path,
    *,
    seed_start: int,
    max_games: int,
    target_beneficiary: int,
    target_response: int,
    target_choice: int,
) -> dict[str, Any]:
    """在独立留出种子池构建 ≥40 对跨类别认证双向翻转留出评测集"""
    pool = ext.Feat4EnvPool(str(pack_path), str(decks_dir), 66, known_to_viewer=True, fold_equivalent_runes=False)
    pool.reset([(0, 1, seed_start)] * 66)
    obs_pool = ext.Feat4EnvPool(str(pack_path), str(decks_dir), 1, known_to_viewer=True, fold_equivalent_runes=False)
    card_ids = list(pool.card_ids)
    deck_ids = list(pool.deck_ids)
    n_decks = len(deck_ids)

    frames_dir = out_dir / "holdout_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    saved_frames: set[str] = set()

    def _save_holdout_frame(fid: str, obs: dict[str, Any]) -> str:
        rel = f"holdout_frames/{fid}.npz"
        if fid not in saved_frames:
            save_obs_npz(out_dir / rel, obs)
            saved_frames.add(fid)
        return rel

    beneficiary_pairs: list[dict[str, Any]] = []
    pos_responses: list[dict[str, Any]] = []
    neg_responses: list[dict[str, Any]] = []
    target_pairs: list[dict[str, Any]] = []

    used_beneficiary_seeds: set[int] = set()
    used_pos_resp_seeds: set[int] = set()
    used_neg_resp_seeds: set[int] = set()
    used_target_seeds: set[int] = set()
    all_holdout_seeds: set[int] = set()

    rng = np.random.default_rng(seed_start)
    t0 = time.perf_counter()

    for g in range(max_games):
        if (
            len(beneficiary_pairs) >= target_beneficiary
            and len(pos_responses) >= target_response
            and len(neg_responses) >= target_response
            and len(target_pairs) >= target_choice
        ):
            break
        seed = seed_start + g
        d0, d1 = int(rng.integers(n_decks)), int(rng.integers(n_decks))
        setup = (d0, d1, seed)
        pool.reset_slots([(0, d0, d1, seed)])
        history: list[list[list[int]]] = []
        pending_winner_view: dict[str, Any] | None = None
        pending_loser_view: dict[str, Any] | None = None
        tested_resp_this_game = 0
        tested_target_this_game = 0

        for step in range(900):
            batch = pool.observe_and_legal_batch([0], limit=4096)
            if batch["errors"]:
                break
            is_forced = len(batch["forced_slots"]) == 1
            obs: dict[str, Any] | None = None
            seqs: dict[str, Any] | None = None
            masks: dict[str, Any] | None = None
            forced_wire: list[list[int]] | None = None

            if is_forced:
                forced_wire = batch["forced_paths"][0]
                is_pass_forced = int(forced_wire[0][1]) == 1
                if (
                    is_pass_forced
                    and len(beneficiary_pairs) < target_beneficiary
                    and seed not in used_beneficiary_seeds
                ):
                    # 情况 1：上拍刚记录 winner_view，本拍强制 Pass 即为对手视角 loser_view。
                    if pending_winner_view is not None:
                        obs = _replay_single_obs(obs_pool, setup, history)
                        seat, scores, win_target = _seat_scores(obs)
                        if seat == 1 - pending_winner_view["viewer"] and int(obs["global"][0, 6]) >= 1:
                            ap = _eval_all_pass_scratch(pool, seat, scores, win_target)
                            if ap["status"] == "terminal" and ap["opp_lethal"] > 0.5:
                                provably_lost = _check_provably_lost_public(pool, seat)
                                w_fid = f"ben_s{seed}_w"
                                l_fid = f"ben_s{seed}_l"
                                beneficiary_pairs.append(
                                    {
                                        "pair_id": f"ben_{len(beneficiary_pairs):03d}",
                                        "seed": seed,
                                        "decks": [deck_ids[d0], deck_ids[d1]],
                                        "top_card": pending_winner_view["top_card"],
                                        "winner_view": {
                                            "frame_id": w_fid,
                                            "obs_file": _save_holdout_frame(w_fid, pending_winner_view["obs"]),
                                            "viewer": pending_winner_view["viewer"],
                                            "scores": pending_winner_view["scores"],
                                        },
                                        "loser_view": {
                                            "frame_id": l_fid,
                                            "obs_file": _save_holdout_frame(l_fid, obs),
                                            "viewer": seat,
                                            "scores": scores,
                                            "provably_lost_public": provably_lost,
                                            "forced_pass": True,
                                        },
                                    }
                                )
                                used_beneficiary_seeds.add(seed)
                                all_holdout_seeds.add(seed)
                        pending_winner_view = None
                        pending_loser_view = None
                    # 情况 2：上拍刚记录 loser_view，本拍强制 Pass 即为胜方视角 winner_view。
                    elif pending_loser_view is not None:
                        obs = _replay_single_obs(obs_pool, setup, history)
                        seat, scores, win_target = _seat_scores(obs)
                        if seat == 1 - pending_loser_view["viewer"] and int(obs["global"][0, 6]) >= 1:
                            ap = _eval_all_pass_scratch(pool, seat, scores, win_target)
                            if ap["status"] == "terminal" and ap["own_lethal"] > 0.5:
                                w_fid = f"ben_s{seed}_w"
                                l_fid = f"ben_s{seed}_l"
                                beneficiary_pairs.append(
                                    {
                                        "pair_id": f"ben_{len(beneficiary_pairs):03d}",
                                        "seed": seed,
                                        "decks": [deck_ids[d0], deck_ids[d1]],
                                        "top_card": pending_loser_view["top_card"],
                                        "winner_view": {
                                            "frame_id": w_fid,
                                            "obs_file": _save_holdout_frame(w_fid, obs),
                                            "viewer": seat,
                                            "scores": scores,
                                        },
                                        "loser_view": {
                                            "frame_id": l_fid,
                                            "obs_file": _save_holdout_frame(l_fid, pending_loser_view["obs"]),
                                            "viewer": pending_loser_view["viewer"],
                                            "scores": pending_loser_view["scores"],
                                            "provably_lost_public": pending_loser_view["provably_lost_public"],
                                            "forced_pass": pending_loser_view["forced_pass"],
                                        },
                                    }
                                )
                                used_beneficiary_seeds.add(seed)
                                all_holdout_seeds.add(seed)
                        pending_loser_view = None
                    # 情况 3：当前本身就是强制 Pass 的致死链顶，快速探针检查能否作为 pending_winner/loser 起点。
                    else:
                        actors = pool.active_actors()
                        pos0 = next((i for i, s in enumerate(actors["slot_ids"].tolist()) if int(s) == 0), None)
                        if pos0 is not None:
                            root_actor = int(actors["actors"][pos0])
                            ap_fast = _eval_all_pass_scratch(pool, root_actor, [0, 0], 8)
                            if ap_fast["status"] == "terminal" and ap_fast["steps"] >= 2:
                                obs = _replay_single_obs(obs_pool, setup, history)
                                seat, scores, win_target = _seat_scores(obs)
                                top_info = _chain_top_info(obs, card_ids)
                                if ap_fast["own_lethal"] > 0.5:
                                    pending_winner_view = {
                                        "viewer": seat,
                                        "scores": scores,
                                        "top_card": top_info["top_card"],
                                        "obs": obs,
                                    }
                                elif ap_fast["opp_lethal"] > 0.5:
                                    pending_loser_view = {
                                        "viewer": seat,
                                        "scores": scores,
                                        "top_card": top_info["top_card"],
                                        "obs": obs,
                                        "provably_lost_public": True,
                                        "forced_pass": True,
                                    }
                else:
                    pending_winner_view = None
                    pending_loser_view = None
                wire = forced_wire
            else:
                if not bool(batch["exhaustive"][0]):
                    pending_winner_view = None
                    pending_loser_view = None
                    [(_, wire)] = pool.tactical_actions_for_slots([0], temperature=0.65, epsilon=0.05)
                else:
                    obs = batch["observation"]
                    obs["abi"] = FEAT4_ABI_VERSION
                    seqs = batch["sequences"]
                    masks = batch["masks"]
                    seat, scores, win_target = _seat_scores(obs)
                    chain_depth = int(obs["global"][0, 6])
                    paths = split_paths(seqs)
                    pass_idx = next((i for i, p in enumerate(paths) if int(p[0, 1]) == 1), None)

                    # 1) 类别 A：同链项正反席位受益人翻转（双向：winner->loser 或 loser->winner）。
                    if pending_winner_view is not None or pending_loser_view is not None:
                        if (
                            chain_depth >= 1
                            and pass_idx is not None
                            and len(beneficiary_pairs) < target_beneficiary
                            and seed not in used_beneficiary_seeds
                        ):
                            ap = _eval_all_pass_scratch(pool, seat, scores, win_target)
                            if (
                                pending_winner_view is not None
                                and seat == 1 - pending_winner_view["viewer"]
                                and ap["status"] == "terminal"
                                and ap["opp_lethal"] > 0.5
                            ):
                                provably_lost = _check_provably_lost_public(pool, seat)
                                w_fid = f"ben_s{seed}_w"
                                l_fid = f"ben_s{seed}_l"
                                beneficiary_pairs.append(
                                    {
                                        "pair_id": f"ben_{len(beneficiary_pairs):03d}",
                                        "seed": seed,
                                        "decks": [deck_ids[d0], deck_ids[d1]],
                                        "top_card": pending_winner_view["top_card"],
                                        "winner_view": {
                                            "frame_id": w_fid,
                                            "obs_file": _save_holdout_frame(w_fid, pending_winner_view["obs"]),
                                            "viewer": pending_winner_view["viewer"],
                                            "scores": pending_winner_view["scores"],
                                        },
                                        "loser_view": {
                                            "frame_id": l_fid,
                                            "obs_file": _save_holdout_frame(l_fid, obs),
                                            "viewer": seat,
                                            "scores": scores,
                                            "provably_lost_public": provably_lost,
                                            "forced_pass": False,
                                        },
                                    }
                                )
                                used_beneficiary_seeds.add(seed)
                                all_holdout_seeds.add(seed)
                            elif (
                                pending_loser_view is not None
                                and seat == 1 - pending_loser_view["viewer"]
                                and ap["status"] == "terminal"
                                and ap["own_lethal"] > 0.5
                            ):
                                w_fid = f"ben_s{seed}_w"
                                l_fid = f"ben_s{seed}_l"
                                beneficiary_pairs.append(
                                    {
                                        "pair_id": f"ben_{len(beneficiary_pairs):03d}",
                                        "seed": seed,
                                        "decks": [deck_ids[d0], deck_ids[d1]],
                                        "top_card": pending_loser_view["top_card"],
                                        "winner_view": {
                                            "frame_id": w_fid,
                                            "obs_file": _save_holdout_frame(w_fid, obs),
                                            "viewer": seat,
                                            "scores": scores,
                                        },
                                        "loser_view": {
                                            "frame_id": l_fid,
                                            "obs_file": _save_holdout_frame(l_fid, pending_loser_view["obs"]),
                                            "viewer": pending_loser_view["viewer"],
                                            "scores": pending_loser_view["scores"],
                                            "provably_lost_public": pending_loser_view["provably_lost_public"],
                                            "forced_pass": pending_loser_view["forced_pass"],
                                        },
                                    }
                                )
                                used_beneficiary_seeds.add(seed)
                                all_holdout_seeds.add(seed)
                        pending_winner_view = None
                        pending_loser_view = None

                    if (
                        chain_depth >= 1
                        and pass_idx is not None
                        and len(beneficiary_pairs) < target_beneficiary
                        and seed not in used_beneficiary_seeds
                        and max(scores) >= win_target - 2
                    ):
                        ap = _eval_all_pass_scratch(pool, seat, scores, win_target)
                        if ap["status"] == "terminal" and ap["steps"] >= 2:
                            top_info = _chain_top_info(obs, card_ids)
                            if ap["own_lethal"] > 0.5:
                                pending_winner_view = {
                                    "viewer": seat,
                                    "scores": scores,
                                    "top_card": top_info["top_card"],
                                    "obs": obs,
                                }
                            elif ap["opp_lethal"] > 0.5:
                                pending_loser_view = {
                                    "viewer": seat,
                                    "scores": scores,
                                    "top_card": top_info["top_card"],
                                    "obs": obs,
                                    "provably_lost_public": _check_provably_lost_public(pool, seat),
                                    "forced_pass": False,
                                }

                    # 2) 类别 B：认证正/负链响应（react vs Pass）。
                    need_pos = len(pos_responses) < target_response and seed not in used_pos_resp_seeds
                    need_neg = len(neg_responses) < target_response and seed not in used_neg_resp_seeds
                    if (
                        chain_depth >= 1
                        and pass_idx is not None
                        and (need_pos or need_neg)
                        and tested_resp_this_game < 4
                    ):
                        react_idxs = [i for i, p in enumerate(paths) if int(p[0, 1]) in _REACT_VERBS]
                        if react_idxs:
                            # 每个动作家族最多测 1 条代表叶，优先高辨识度家族，每帧最多测 2 条控制耗时。
                            seen_fam: set[Any] = set()
                            chosen_reacts: list[int] = []
                            for r_i in react_idxs:
                                fk = action_family_key(paths[r_i].tolist())
                                if fk not in seen_fam:
                                    seen_fam.add(fk)
                                    chosen_reacts.append(r_i)
                                if len(chosen_reacts) >= 2:
                                    break
                            names = action_names(obs, seqs, card_ids)
                            top_info = _chain_top_info(obs, card_ids)
                            for r_i in chosen_reacts:
                                tested_resp_this_game += 1
                                stat = _paired_rollout_diff(pool, paths[r_i].tolist(), paths[pass_idx].tolist(), seat)
                                if stat["label"] == "positive" and need_pos:
                                    fid = f"resp_pos_s{seed}_t{step}"
                                    p_r, m_r, l_r = extract_leaf_with_masks(seqs, masks, r_i)
                                    p_p, m_p, l_p = extract_leaf_with_masks(seqs, masks, pass_idx)
                                    pair_rel = f"holdout_frames/{fid}_pair.npz"
                                    np.savez_compressed(
                                        out_dir / pair_rel,
                                        preferred_path=p_r,
                                        preferred_mask_syms=m_r,
                                        preferred_mask_lens=l_r,
                                        disfavored_path=p_p,
                                        disfavored_mask_syms=m_p,
                                        disfavored_mask_lens=l_p,
                                    )
                                    pos_responses.append(
                                        {
                                            "frame_id": fid,
                                            "seed": seed,
                                            "decks": [deck_ids[d0], deck_ids[d1]],
                                            "obs_file": _save_holdout_frame(fid, obs),
                                            "pair_file": pair_rel,
                                            "top_own": top_info["top_own"],
                                            "top_card": top_info["top_card"],
                                            "react_name": names[r_i],
                                            "pass_name": names[pass_idx],
                                            "delta": stat["delta"],
                                            "lo": stat["lo"],
                                            "hi": stat["hi"],
                                            "n": stat["n"],
                                        }
                                    )
                                    used_pos_resp_seeds.add(seed)
                                    all_holdout_seeds.add(seed)
                                    need_pos = False
                                elif stat["label"] == "negative" and need_neg:
                                    fid = f"resp_neg_s{seed}_t{step}"
                                    p_p, m_p, l_p = extract_leaf_with_masks(seqs, masks, pass_idx)
                                    p_r, m_r, l_r = extract_leaf_with_masks(seqs, masks, r_i)
                                    pair_rel = f"holdout_frames/{fid}_pair.npz"
                                    np.savez_compressed(
                                        out_dir / pair_rel,
                                        preferred_path=p_p,
                                        preferred_mask_syms=m_p,
                                        preferred_mask_lens=l_p,
                                        disfavored_path=p_r,
                                        disfavored_mask_syms=m_r,
                                        disfavored_mask_lens=l_r,
                                    )
                                    neg_responses.append(
                                        {
                                            "frame_id": fid,
                                            "seed": seed,
                                            "decks": [deck_ids[d0], deck_ids[d1]],
                                            "obs_file": _save_holdout_frame(fid, obs),
                                            "pair_file": pair_rel,
                                            "top_own": top_info["top_own"],
                                            "top_card": top_info["top_card"],
                                            "react_name": names[r_i],
                                            "pass_name": names[pass_idx],
                                            "delta": stat["delta"],
                                            "lo": stat["lo"],
                                            "hi": stat["hi"],
                                            "n": stat["n"],
                                        }
                                    )
                                    used_neg_resp_seeds.add(seed)
                                    all_holdout_seeds.add(seed)
                                    need_neg = False

                    # 3) 类别 C：同家族兄弟目标辨别（target A vs target B）。
                    if (
                        len(target_pairs) < target_choice
                        and seed not in used_target_seeds
                        and tested_target_this_game < 6
                    ):
                        cand = _find_contrasting_target_pair(obs, seqs)
                        if cand is not None:
                            ia, ib, contrast_tag = cand
                            tested_target_this_game += 1
                            stat = _paired_rollout_diff(pool, paths[ia].tolist(), paths[ib].tolist(), seat)
                            if stat["label"] in ("positive", "negative"):
                                pref_i, disf_i = (ia, ib) if stat["label"] == "positive" else (ib, ia)
                                signed_delta = abs(float(stat["delta"]))
                                fid = f"tgt_s{seed}_t{step}"
                                names = action_names(obs, seqs, card_ids)
                                p_pref, m_pref, l_pref = extract_leaf_with_masks(seqs, masks, pref_i)
                                p_disf, m_disf, l_disf = extract_leaf_with_masks(seqs, masks, disf_i)
                                pair_rel = f"holdout_frames/{fid}_pair.npz"
                                np.savez_compressed(
                                    out_dir / pair_rel,
                                    preferred_path=p_pref,
                                    preferred_mask_syms=m_pref,
                                    preferred_mask_lens=l_pref,
                                    disfavored_path=p_disf,
                                    disfavored_mask_syms=m_disf,
                                    disfavored_mask_lens=l_disf,
                                )
                                target_pairs.append(
                                    {
                                        "pair_id": f"tgt_{len(target_pairs):03d}",
                                        "frame_id": fid,
                                        "seed": seed,
                                        "decks": [deck_ids[d0], deck_ids[d1]],
                                        "contrast_tag": contrast_tag,
                                        "in_chain": bool(chain_depth >= 1),
                                        "obs_file": _save_holdout_frame(fid, obs),
                                        "pair_file": pair_rel,
                                        "preferred_name": names[pref_i],
                                        "disfavored_name": names[disf_i],
                                        "delta_pref_minus_disf": signed_delta,
                                        "lo": stat["lo"] if stat["label"] == "positive" else -stat["hi"],
                                        "hi": stat["hi"] if stat["label"] == "positive" else -stat["lo"],
                                        "n": stat["n"],
                                    }
                                )
                                used_target_seeds.add(seed)
                                all_holdout_seeds.add(seed)

                    [(_, wire)] = pool.tactical_actions_for_slots([0], temperature=0.65, epsilon=0.05)

            # 若刚记录了 winner/loser 视图起点，下一步强制走 Pass 以触发对手优先权视图（完全合法）。
            if (
                (pending_winner_view is not None or pending_loser_view is not None)
                and not is_forced
                and seqs is not None
            ):
                paths_now = split_paths(seqs)
                p_idx = next((i for i, p in enumerate(paths_now) if int(p[0, 1]) == 1), None)
                if p_idx is not None:
                    wire = paths_now[p_idx].tolist()

            history.append(wire)
            winner = pool.step([(0, wire)])[0]
            if winner is not None:
                break

        if (g + 1) % 10 == 0:
            print(
                f"[Holdout] games={g + 1}/{max_games} ben={len(beneficiary_pairs)}/{target_beneficiary} "
                f"pos={len(pos_responses)}/{target_response} neg={len(neg_responses)}/{target_response} "
                f"tgt={len(target_pairs)}/{target_choice} elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    # 将认证正响应与认证负响应配对为双向响应翻转对（优先同卡名）。
    n_resp_pairs = min(len(pos_responses), len(neg_responses))
    remaining_neg = list(neg_responses)
    response_pairs: list[dict[str, Any]] = []
    for pos in pos_responses[:n_resp_pairs]:
        pos_card = pos["react_name"].split(" ", 2)[2] if len(pos["react_name"].split(" ", 2)) >= 3 else ""
        match_i = next(
            (i for i, neg in enumerate(remaining_neg) if pos_card and pos_card in neg["react_name"]),
            0,
        )
        neg = remaining_neg.pop(match_i)
        response_pairs.append(
            {
                "pair_id": f"resp_{len(response_pairs):03d}",
                "positive": pos,
                "negative": neg,
            }
        )

    payload = {
        "version": 1,
        "seed_range": [seed_start, seed_start + max_games - 1],
        "used_seeds": sorted(all_holdout_seeds),
        "counts": {
            "beneficiary_flip_pairs": len(beneficiary_pairs),
            "response_direction_flip_pairs": len(response_pairs),
            "target_choice_flip_pairs": len(target_pairs),
            "total_certified_pairs": len(beneficiary_pairs) + len(response_pairs) + len(target_pairs),
        },
        "beneficiary_flip_pairs": beneficiary_pairs,
        "response_direction_flip_pairs": response_pairs,
        "target_choice_flip_pairs": target_pairs,
    }
    (out_dir / "holdout_flips.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def _collect_train_supervision(
    ext: Any,
    pack_path: Path,
    decks_dir: Path,
    out_dir: Path,
    *,
    seed_start: int,
    max_games: int,
    ap_quotas: dict[str, int],
    fk_quotas: dict[str, int],
) -> tuple[ChainSupervisionDataset, set[int]]:
    """在完全独立于留出集的训练种子池构造 `ChainSupervisionDataset`"""
    pool = ext.Feat4EnvPool(str(pack_path), str(decks_dir), 66, known_to_viewer=True, fold_equivalent_runes=False)
    pool.reset([(0, 1, seed_start)] * 66)
    obs_pool = ext.Feat4EnvPool(str(pack_path), str(decks_dir), 1, known_to_viewer=True, fold_equivalent_runes=False)
    n_decks = len(pool.deck_ids)

    ap_samples: list[AllPassSample] = []
    fk_samples: list[ForkRankingSample] = []
    ap_counts: dict[str, int] = defaultdict(int)
    fk_counts: dict[str, int] = defaultdict(int)
    used_train_seeds: set[int] = set()

    def _ap_done() -> bool:
        return all(ap_counts[k] >= v for k, v in ap_quotas.items())

    def _fk_done() -> bool:
        return all(fk_counts[k] >= v for k, v in fk_quotas.items())

    rng = np.random.default_rng(seed_start)
    t0 = time.perf_counter()

    for g in range(max_games):
        if _ap_done() and _fk_done():
            break
        seed = seed_start + g
        d0, d1 = int(rng.integers(n_decks)), int(rng.integers(n_decks))
        setup = (d0, d1, seed)
        pool.reset_slots([(0, d0, d1, seed)])
        history: list[list[list[int]]] = []
        ap_game_cats: set[str] = set()
        fk_game_cats: set[str] = set()
        tested_resp = 0
        tested_tgt = 0

        for step in range(900):
            batch = pool.observe_and_legal_batch([0], limit=4096)
            if batch["errors"]:
                break
            is_forced = len(batch["forced_slots"]) == 1

            if is_forced:
                wire = batch["forced_paths"][0]
                # 捕获“公开不可挽救且仅剩强制 Pass”的赛点致死帧（如 S156 类场景）。
                if (
                    int(wire[0][1]) == 1
                    and ap_counts["opp_lethal_provably_lost"] < ap_quotas["opp_lethal_provably_lost"]
                    and "opp_lethal_provably_lost" not in ap_game_cats
                ):
                    # 快速探针：克隆到 65，仅在 1~8 步内立即终局时才做轻量重放获取完整观测。
                    pool.diagnostic_copy_slots(0, [65])
                    actors = pool.active_actors()
                    pos0 = next((i for i, s in enumerate(actors["slot_ids"].tolist()) if int(s) == 0), None)
                    if pos0 is not None:
                        root_actor = int(actors["actors"][pos0])
                        ap = _eval_all_pass_scratch(pool, root_actor, [0, 0], 8)
                        if ap["status"] == "terminal" and ap["opp_lethal"] > 0.5:
                            obs = _replay_single_obs(obs_pool, setup, history)
                            seat, scores, win_target = _seat_scores(obs)
                            ap_exact = _eval_all_pass_scratch(pool, seat, scores, win_target)
                            if ap_exact["status"] == "terminal" and ap_exact["opp_lethal"] > 0.5:
                                ap_samples.append(
                                    AllPassSample(
                                        frame_id=f"tr_ap_lost_s{seed}_t{step}",
                                        source_seed=seed,
                                        category="opp_lethal_provably_lost",
                                        obs=obs,
                                        opp_lethal_on_pass=1.0,
                                        own_lethal_on_pass=0.0,
                                        score_swing=float(ap_exact["score_swing"]),
                                        provably_lost_public=True,
                                    )
                                )
                                ap_counts["opp_lethal_provably_lost"] += 1
                                ap_game_cats.add("opp_lethal_provably_lost")
                                used_train_seeds.add(seed)
            else:
                if not bool(batch["exhaustive"][0]):
                    [(_, wire)] = pool.tactical_actions_for_slots([0], temperature=0.65, epsilon=0.05)
                else:
                    obs = batch["observation"]
                    obs["abi"] = FEAT4_ABI_VERSION
                    seqs = batch["sequences"]
                    masks = batch["masks"]
                    seat, scores, win_target = _seat_scores(obs)
                    chain_depth = int(obs["global"][0, 6])
                    paths = split_paths(seqs)
                    pass_idx = next((i for i, p in enumerate(paths) if int(p[0, 1]) == 1), None)

                    # 1) 全 Pass 清栈结算样本（五类均衡收集）。
                    if chain_depth >= 1 and pass_idx is not None and not _ap_done():
                        ap = _eval_all_pass_scratch(pool, seat, scores, win_target)
                        if ap["status"] in ("terminal", "cleared"):
                            if ap["opp_lethal"] > 0.5:
                                is_lost = _check_provably_lost_public(pool, seat)
                                cat = "opp_lethal_provably_lost" if is_lost else "opp_lethal_rescuable"
                            elif ap["own_lethal"] > 0.5:
                                is_lost = False
                                cat = "own_lethal"
                            elif abs(float(ap["score_swing"])) > 1e-6:
                                is_lost = False
                                cat = "score_swing_nonzero"
                            else:
                                is_lost = False
                                cat = "neutral_clear"

                            if ap_counts[cat] < ap_quotas[cat] and cat not in ap_game_cats:
                                ap_samples.append(
                                    AllPassSample(
                                        frame_id=f"tr_ap_{cat}_s{seed}_t{step}",
                                        source_seed=seed,
                                        category=cat,
                                        obs=obs,
                                        opp_lethal_on_pass=float(ap["opp_lethal"]),
                                        own_lethal_on_pass=float(ap["own_lethal"]),
                                        score_swing=float(ap["score_swing"]),
                                        provably_lost_public=is_lost,
                                    )
                                )
                                ap_counts[cat] += 1
                                ap_game_cats.add(cat)
                                used_train_seeds.add(seed)

                    # 2) 配对分叉排序样本：链响应（4 细类）。
                    need_resp_cats = {
                        c
                        for c in ("hostile_save", "own_chain_benefit", "self_counter_avoid", "hostile_avoid")
                        if fk_counts[c] < fk_quotas[c] and c not in fk_game_cats
                    }
                    if chain_depth >= 1 and pass_idx is not None and need_resp_cats and tested_resp < 4:
                        react_idxs = [i for i, p in enumerate(paths) if int(p[0, 1]) in _REACT_VERBS]
                        if react_idxs:
                            top_info = _chain_top_info(obs, list(pool.card_ids))
                            top_own = bool(top_info["top_own"])
                            # 过滤无需继续收集的方向。
                            want_pos = ("own_chain_benefit" if top_own else "hostile_save") in need_resp_cats
                            want_neg = ("self_counter_avoid" if top_own else "hostile_avoid") in need_resp_cats
                            if want_pos or want_neg:
                                # 优先测试法术响应（Play=5/6/7），再测异能启动（Activate=15/16/17）。
                                ordered_reacts = sorted(
                                    react_idxs, key=lambda idx: (0 if int(paths[idx][0, 1]) in (5, 6, 7) else 1, idx)
                                )
                                seen_fam: set[Any] = set()
                                chosen_r: list[int] = []
                                for ri in ordered_reacts:
                                    fk = action_family_key(paths[ri].tolist())
                                    if fk not in seen_fam:
                                        seen_fam.add(fk)
                                        chosen_r.append(ri)
                                    if len(chosen_r) >= 3:
                                        break
                                for ri in chosen_r:
                                    tested_resp += 1
                                    stat = _paired_rollout_diff(
                                        pool,
                                        paths[ri].tolist(),
                                        paths[pass_idx].tolist(),
                                        seat,
                                        schedule=((0, 8), (8, 32), (32, 64)),
                                    )
                                    if stat["label"] == "positive" and want_pos:
                                        cat = "own_chain_benefit" if top_own else "hostile_save"
                                        p_pref, m_pref, l_pref = extract_leaf_with_masks(seqs, masks, ri)
                                        p_disf, m_disf, l_disf = extract_leaf_with_masks(seqs, masks, pass_idx)
                                        weight = float(np.clip(abs(stat["delta"]) * 2.0, 0.5, 2.0))
                                        fk_samples.append(
                                            ForkRankingSample(
                                                frame_id=f"tr_fk_{cat}_s{seed}_t{step}",
                                                source_seed=seed,
                                                category=cat,
                                                obs=obs,
                                                preferred_path=p_pref,
                                                preferred_mask_syms=m_pref,
                                                preferred_mask_lens=l_pref,
                                                disfavored_path=p_disf,
                                                disfavored_mask_syms=m_disf,
                                                disfavored_mask_lens=l_disf,
                                                weight=weight,
                                                margin=2.0,
                                            )
                                        )
                                        fk_counts[cat] += 1
                                        fk_game_cats.add(cat)
                                        used_train_seeds.add(seed)
                                        want_pos = False
                                    elif stat["label"] == "negative" and want_neg:
                                        cat = "self_counter_avoid" if top_own else "hostile_avoid"
                                        p_pref, m_pref, l_pref = extract_leaf_with_masks(seqs, masks, pass_idx)
                                        p_disf, m_disf, l_disf = extract_leaf_with_masks(seqs, masks, ri)
                                        weight = float(np.clip(abs(stat["delta"]) * 2.0, 0.5, 2.0))
                                        fk_samples.append(
                                            ForkRankingSample(
                                                frame_id=f"tr_fk_{cat}_s{seed}_t{step}",
                                                source_seed=seed,
                                                category=cat,
                                                obs=obs,
                                                preferred_path=p_pref,
                                                preferred_mask_syms=m_pref,
                                                preferred_mask_lens=l_pref,
                                                disfavored_path=p_disf,
                                                disfavored_mask_syms=m_disf,
                                                disfavored_mask_lens=l_disf,
                                                weight=weight,
                                                margin=2.0,
                                            )
                                        )
                                        fk_counts[cat] += 1
                                        fk_game_cats.add(cat)
                                        used_train_seeds.add(seed)
                                        want_neg = False

                    # 3) 配对分叉排序样本：同家族目标辨别。
                    if (
                        fk_counts["target_choice"] < fk_quotas["target_choice"]
                        and "target_choice" not in fk_game_cats
                        and tested_tgt < 6
                    ):
                        cand = _find_contrasting_target_pair(obs, seqs)
                        if cand is not None:
                            ia, ib, _ = cand
                            tested_tgt += 1
                            stat = _paired_rollout_diff(
                                pool,
                                paths[ia].tolist(),
                                paths[ib].tolist(),
                                seat,
                                schedule=((0, 8), (8, 32), (32, 64)),
                            )
                            if stat["label"] in ("positive", "negative"):
                                pref_i, disf_i = (ia, ib) if stat["label"] == "positive" else (ib, ia)
                                p_pref, m_pref, l_pref = extract_leaf_with_masks(seqs, masks, pref_i)
                                p_disf, m_disf, l_disf = extract_leaf_with_masks(seqs, masks, disf_i)
                                weight = float(np.clip(abs(stat["delta"]) * 2.0, 0.5, 2.0))
                                fk_samples.append(
                                    ForkRankingSample(
                                        frame_id=f"tr_fk_target_s{seed}_t{step}",
                                        source_seed=seed,
                                        category="target_choice",
                                        obs=obs,
                                        preferred_path=p_pref,
                                        preferred_mask_syms=m_pref,
                                        preferred_mask_lens=l_pref,
                                        disfavored_path=p_disf,
                                        disfavored_mask_syms=m_disf,
                                        disfavored_mask_lens=l_disf,
                                        weight=weight,
                                        margin=2.0,
                                    )
                                )
                                fk_counts["target_choice"] += 1
                                fk_game_cats.add("target_choice")
                                used_train_seeds.add(seed)

                    [(_, wire)] = pool.tactical_actions_for_slots([0], temperature=0.65, epsilon=0.05)

            history.append(wire)
            winner = pool.step([(0, wire)])[0]
            if winner is not None:
                break

        if (g + 1) % 15 == 0:
            print(
                f"[TrainSup] games={g + 1}/{max_games} ap={dict(ap_counts)} fk={dict(fk_counts)} "
                f"elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    ds = ChainSupervisionDataset(ap_samples, fk_samples)
    ds.save(
        out_dir / "train_supervision",
        extra_meta={
            "seed_range": [seed_start, seed_start + max_games - 1],
            "num_unique_seeds": len(used_train_seeds),
        },
    )
    return ds, used_train_seeds


def main() -> None:
    """构建按局严格隔离的 V4.5 翻转留出评测集与训练监督数据集"""
    cli = argparse.ArgumentParser(description="构建 V4.5 认证双向翻转留出集与链监督训练集")
    cli.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    cli.add_argument("--decks", type=Path, default=DEFAULT_DECKS)
    cli.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    cli.add_argument("--holdout-seed-start", type=int, default=510000)
    cli.add_argument("--holdout-max-games", type=int, default=200)
    cli.add_argument("--target-beneficiary", type=int, default=24)
    cli.add_argument("--target-response", type=int, default=12)
    cli.add_argument("--target-choice", type=int, default=16)
    cli.add_argument("--train-seed-start", type=int, default=610000)
    cli.add_argument("--train-max-games", type=int, default=220)
    cli.add_argument("--skip-holdout", action="store_true")
    cli.add_argument("--skip-train", action="store_true")
    args = cli.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ext = bridge(training=False)
    dll_path = Path(os.environ.get("TCG_FEAT4_EXTENSION", getattr(ext, "__file__", ""))).resolve()
    dll_sha = hashlib.sha256(dll_path.read_bytes()).hexdigest() if dll_path.is_file() else ""

    holdout_seeds: set[int] = set()
    holdout_counts: dict[str, int] = {}
    if not args.skip_holdout:
        holdout = _collect_holdout(
            ext,
            args.pack,
            args.decks,
            args.out_dir,
            seed_start=args.holdout_seed_start,
            max_games=args.holdout_max_games,
            target_beneficiary=args.target_beneficiary,
            target_response=args.target_response,
            target_choice=args.target_choice,
        )
        holdout_seeds = set(holdout["used_seeds"])
        holdout_counts = holdout["counts"]
    elif (args.out_dir / "holdout_flips.json").is_file():
        holdout = json.loads((args.out_dir / "holdout_flips.json").read_text(encoding="utf-8"))
        holdout_seeds = set(holdout["used_seeds"])
        holdout_counts = holdout["counts"]

    train_seeds: set[int] = set()
    train_summary: dict[str, Any] = {}
    if not args.skip_train:
        ap_quotas = {
            "opp_lethal_provably_lost": 45,
            "opp_lethal_rescuable": 35,
            "own_lethal": 45,
            "score_swing_nonzero": 60,
            "neutral_clear": 60,
        }
        fk_quotas = {
            "hostile_save": 25,
            "own_chain_benefit": 15,
            "self_counter_avoid": 25,
            "hostile_avoid": 25,
            "target_choice": 45,
        }
        ds, train_seeds = _collect_train_supervision(
            ext,
            args.pack,
            args.decks,
            args.out_dir,
            seed_start=args.train_seed_start,
            max_games=args.train_max_games,
            ap_quotas=ap_quotas,
            fk_quotas=fk_quotas,
        )
        train_summary = {
            "num_all_pass": len(ds.all_pass),
            "num_forks": len(ds.forks),
            "all_pass_categories": {k: len(v) for k, v in sorted(ds._ap_by_cat.items())},
            "fork_categories": {k: len(v) for k, v in sorted(ds._fk_by_cat.items())},
        }

    overlap = holdout_seeds & train_seeds
    if overlap:
        raise AssertionError(f"训练与留出种子发生重叠: {sorted(overlap)[:5]}")

    summary = {
        "dll": str(dll_path),
        "dll_sha256": dll_sha,
        "seed_overlap_count": 0,
        "holdout": holdout_counts,
        "train_supervision": train_summary,
    }
    (args.out_dir / "dataset_build_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
