"""Gate 2（V3.3.4）全量校准、历史病灶重放与防星落高阶反事实探针评测器

严格遵循纯公开零泄露推理协议（模型前向全程 `enable_privileged=False`），覆盖 Gate 2 三大核心诊断：
1. 整局留出真实终局分层校准：跨越纯自博弈、新版 V3 教师与冻结旧版 V2 1-ply 教师三类对手，
   按对手类型、镜像/异构构筑、实际先后手、回合阶段与赛点输出真实终局 Brier、10-bin ECE、V_MSE、V_SIGN 与样本数；
2. 历史病灶 `feat3` 原生重放回归：精确重放 R0 五局（含 G3 S80/S167/S181）与 R1 G2（S156/S166 得分触发必败锚点），
   量化验证 G2 S156 必败识别与 G3 失分/撤军盲区消除；
3. 防星落（Falling Star）高阶博弈反事实探针：从真实 v136 引擎采样受控局面，
   分别检验高威胁 vs 零威胁下的 `Belief(星落)`、`P(EndTurn 留 2 费)` 与链顶星落响应概率及真实引擎保活率。
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import _tcg_ai_bridge as bridge
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT / "ai") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "ai"))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _common import (  # noqa: E402
    AI_ROOT,
    ALLOC_KEYS,
    DEFAULT_DECKS_DIR,
    DEFAULT_EMB_PATH,
    DEFAULT_PACK_PATH,
    DEFAULT_PERSONAS_PATH,
    PUB_KEYS,
    load_card_table,
    load_public_net_from_weights,
    make_artifact_metadata,
    resolve_device,
    save_json,
)

from tcg_ai.contracts import (  # noqa: E402
    CARD_ID_OFFSET,
    OPP_BELIEF_SLOTS,
    ChoiceSchemaKind,
    ModelConfig,
    PublicObsBatch,
    TerminalStatus,
)
from tcg_ai.inference.service import PublicInferenceService  # noqa: E402
from tcg_ai.model.network import TcgPolicyValueNet  # noqa: E402
from tcg_ai.training.tempo import classify_terminal  # noqa: E402

FALLING_STAR_CARD_ID = "riftbound:falling-star"
FALLING_STAR_DECKS: tuple[str, ...] = (
    "budapest-08",
    "budapest-10",
    "manila-06",
    "budapest-09",
    "budapest-11",
    "budapest-14",
)
REACTIVE_DECKS: tuple[str, ...] = (
    "budapest-04",
    "budapest-05",
    "budapest-06",
    "budapest-07",
    "manila-06",
    "shanghai-nasus",
)
REACTIVE_SAVE_SPELLS: frozenset[str] = frozenset(
    {
        "riftbound:defy",
        "riftbound:discipline",
        "riftbound:en-garde",
        "riftbound:flash",
        "riftbound:guardian-angel",
        "riftbound:gust",
        "riftbound:hunker-down",
        "riftbound:not-so-fast",
        "riftbound:stupefy",
        "riftbound:switcheroo",
        "riftbound:twilight-shroud",
    }
)
# R0 五局中固定模型（AI）席位，对应 `TCG AI LLM 对抗基线记录.md` 赛程表
R0_MODEL_SEATS: dict[str, int] = {
    "game_01_state.json": 1,
    "game_02_state.json": 0,
    "game_03_state.json": 1,
    "game_04_state.json": 0,
    "game_05_state.json": 1,
}
# feat3 链相关有向关系边编码：ChainSource=8, ChainTargets=4, ChainTargetSecondary=9, TargetedByChain=10
CHAIN_REL_EDGE_CODES: tuple[int, ...] = (4, 8, 9, 10)
END_TURN_ACTION_KIND_CODE = 515


def compute_ece_10(probs: np.ndarray, targets: np.ndarray, num_bins: int = 10) -> float:
    """计算指定分桶数的预期校准误差（ECE）

    Args:
        probs: 预测胜率数组，元素位于 `[0, 1]`。
        targets: 真实终局结果数组（胜 `1.0` / 和 `0.5` / 负 `0.0`）。
        num_bins: 校准分桶数，默认 `10`。

    Returns:
        加权平均绝对校准误差。
    """
    if len(probs) == 0:
        return 0.0
    bins = np.clip(np.floor(probs * num_bins).astype(np.int64), 0, num_bins - 1)
    ece = 0.0
    for bin_idx in range(num_bins):
        mask = bins == bin_idx
        if np.any(mask):
            ece += float(np.abs(probs[mask].sum() - targets[mask].sum()))
    return ece / len(probs)


def summarize_calibration(probs: np.ndarray, targets: np.ndarray, *, games: int | None = None) -> dict[str, Any]:
    """汇总一组公开价值预测的 Brier、ECE、V_MSE 与符号准确率

    Args:
        probs: 预测胜率数组 `[N]`。
        targets: 真实终局结果数组 `[N]`。
        games: 可选涉及的完整对局数。

    Returns:
        包含样本数、Brier、10-bin ECE、V_MSE 与 V_SIGN 的指标字典。
    """
    count = int(len(probs))
    if count == 0:
        out: dict[str, Any] = {
            "count": 0,
            "brier": None,
            "ece_10": None,
            "v_mse": None,
            "v_sign_acc": None,
        }
        if games is not None:
            out["games"] = games
        return out
    brier = float(np.mean((probs - targets) ** 2))
    ece = compute_ece_10(probs, targets, num_bins=10)
    pred_v = 2.0 * probs - 1.0
    true_v = 2.0 * targets - 1.0
    decisive = np.abs(true_v) > 0.5
    sign_acc = float(np.mean(np.sign(pred_v[decisive]) == np.sign(true_v[decisive]))) if np.any(decisive) else None
    out = {
        "count": count,
        "brier": round(brier, 6),
        "ece_10": round(ece, 6),
        "v_mse": round(4.0 * brier, 6),
        "v_sign_acc": round(sign_acc, 5) if sign_acc is not None else None,
    }
    if games is not None:
        out["games"] = games
    return out


def _perturb_feat3_globals(
    base_global: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """对 feat3 `136d global_feat` 构造双战场己控/敌控与 7:0 / 0:7 比分微扰副本"""
    ctrl_own = base_global.copy()
    ctrl_opp = base_global.copy()
    score_own = base_global.copy()
    score_opp = base_global.copy()

    own_pts = np.rint(base_global[:, 4] * 8.0)
    opp_pts = np.rint(base_global[:, 5] * 8.0)
    third_own = np.rint(base_global[:, 64])
    third_opp = np.rint(base_global[:, 65])
    base_held_own = np.rint(base_global[:, 7] * 3.0)
    base_held_opp = np.rint(base_global[:, 8] * 3.0)

    for arr, bf01_own, bf01_opp in ((ctrl_own, 2.0, 0.0), (ctrl_opp, 0.0, 2.0)):
        for bf in (0, 1):
            offset = 48 + bf * 8
            arr[:, offset : offset + 3] = 0.0
            arr[:, offset + (0 if bf01_own == 2.0 else 1)] = 1.0
        tot_own = bf01_own + third_own
        tot_opp = bf01_opp + third_opp
        arr[:, 7] = tot_own / 3.0
        arr[:, 8] = tot_opp / 3.0
        arr[:, 11] = ((own_pts < 8) & (own_pts + tot_own >= 8)).astype(np.float32)
        arr[:, 12] = ((opp_pts < 8) & (opp_pts + tot_opp >= 8)).astype(np.float32)

    for arr, o_pt, e_pt in ((score_own, 7.0, 0.0), (score_opp, 0.0, 7.0)):
        arr[:, 4] = o_pt / 8.0
        arr[:, 5] = e_pt / 8.0
        arr[:, 6] = (o_pt - e_pt) / 8.0
        arr[:, 9] = 1.0 if o_pt == 7.0 else 0.0
        arr[:, 10] = 1.0 if e_pt == 7.0 else 0.0
        arr[:, 11] = ((o_pt < 8) & (o_pt + base_held_own >= 8)).astype(np.float32)
        arr[:, 12] = ((e_pt < 8) & (e_pt + base_held_opp >= 8)).astype(np.float32)

    return ctrl_own, ctrl_opp, score_own, score_opp


@torch.no_grad()
def _infer_frame_outputs(
    net: TcgPolicyValueNet,
    raw_frames: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """批量前向推断公开胜率、合法 Option 动作分布与对手手牌 Belief 概率"""
    obs = PublicObsBatch.from_bridge_dict(raw_frames, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = net(obs)
    probs = torch.sigmoid(out.public_value_logit.float()).cpu().numpy()
    logits = out.option_logits.float().masked_fill(~obs.cand_mask, float("-inf"))
    has_cand = obs.cand_mask.any(dim=-1, keepdim=True)
    safe_logits = torch.where(has_cand, logits, torch.zeros_like(logits))
    opt_probs = F.softmax(safe_logits, dim=-1).masked_fill(~obs.cand_mask, 0.0).cpu().numpy()
    belief_probs = torch.sigmoid(out.belief_logits.float()).cpu().numpy()
    return probs, opt_probs, belief_probs


def _frame_from_slot(pub: dict[str, np.ndarray], slot: int) -> dict[str, np.ndarray]:
    return {k: pub[k][slot : slot + 1].copy() for k in (*PUB_KEYS, *ALLOC_KEYS)}


def _concat_frames(frames: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([f[k] for f in frames], axis=0) for k in (*PUB_KEYS, *ALLOC_KEYS)}


def evaluate_stratified_calibration(
    net: TcgPolicyValueNet,
    pack_path: Path,
    decks_dir: Path,
    personas_path: Path,
    device: torch.device,
    *,
    selfplay_games: int,
    tactical_games: int,
    legacy_games: int,
    num_envs: int,
    seed: int,
) -> dict[str, Any]:
    """在留出整局（自博弈 + 新版 V3 教师 + 冻结旧版 V2 教师）上分层评估真实终局校准

    Args:
        net: 待测公开网络。
        pack_path: 规则包路径。
        decks_dir: 36 套赛事牌表目录。
        personas_path: 教师人格配置文件。
        device: 推理设备。
        selfplay_games: 纯自博弈采样局数（温度 `1.0`）。
        tactical_games: 对新版 V3 教师采样局数（贪心）。
        legacy_games: 对冻结旧版 V2 1-ply 教师采样局数（贪心）。
        num_envs: 并发评测环境数。
        seed: 独立留出随机种子起点。

    Returns:
        按整体、对手类型、镜像/异构、实际先后手、回合阶段与赛点分层的校准统计。
    """
    svc = PublicInferenceService(net, device=device)
    pool = bridge.RiftboundEnvPool(
        str(pack_path),
        str(decks_dir),
        max(1, num_envs),
        enable_privileged=False,
        fold_forced_single=True,
        fold_equivalent_runes=True,
        record_trace=False,
    )
    if personas_path.exists():
        pool.load_personas_yaml(personas_path.read_text(encoding="utf-8"))
    pnames = list(pool.persona_names())
    p_balanced = pnames.index("balanced_lookahead") if "balanced_lookahead" in pnames else 0
    num_decks = len(pool.deck_ids())
    rng = random.Random(seed)

    records_prob: list[float] = []
    records_target: list[float] = []
    records_opp: list[str] = []
    records_mirror: list[bool] = []
    records_first: list[bool] = []
    records_turn: list[int] = []
    records_mp: list[bool] = []
    completed_by_opp: dict[str, int] = {"selfplay": 0, "tactical": 0, "legacy_tactical": 0}
    skipped_games = 0

    regimes = (
        ("selfplay", selfplay_games, False, 1.0),
        ("tactical", tactical_games, True, 1.0),
        ("legacy_tactical", legacy_games, True, 1.0),
    )

    game_seed = seed
    for opp_tag, n_games, greedy, temp in regimes:
        if n_games <= 0:
            continue
        schedule: list[tuple[int, int, int, int, bool]] = []
        for idx in range(n_games):
            is_mirror = (idx % 4) == 0
            d0 = (idx * 5 + rng.randrange(num_decks)) % num_decks
            d1 = d0 if is_mirror else (d0 + 1 + (idx % max(1, num_decks - 1))) % num_decks
            model_seat = idx % 2
            game_seed += 1
            schedule.append((d0, d1, game_seed, model_seat, is_mirror))

        cursor = 0
        active: dict[int, tuple[int, bool, list[tuple[int, float, bool, int, bool]]]] = {}

        def spawn(
            slot_ids: list[int],
            *,
            _schedule: list[tuple[int, int, int, int, bool]] = schedule,
            _active: dict[int, tuple[int, bool, list[tuple[int, float, bool, int, bool]]]] = active,
        ) -> None:
            nonlocal cursor
            updates = []
            for sid in slot_ids:
                if cursor >= len(_schedule):
                    break
                da, db, gseed, m_seat, is_mir = _schedule[cursor]
                cursor += 1
                _active[sid] = (m_seat, is_mir, [])
                updates.append((sid, da, db, gseed, p_balanced, p_balanced))
            if updates:
                pool.reset_slots(updates)

        spawn(list(range(min(num_envs, len(schedule)))))

        while active:
            pub = pool.observe_public()
            acting = pub["acting_seat"]
            pub_batch = PublicObsBatch.from_bridge_dict(pub, device=device)
            acts_model, _, _ = svc.select_batch_actions(pub_batch, greedy=greedy, temperature=temp, pool=pool)
            with (
                torch.no_grad(),
                torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
            ):
                p_all = torch.sigmoid(net(pub_batch).public_value_logit.float()).cpu().numpy()

            if opp_tag == "tactical":
                acts_opp = pool.select_tactical_actions(0.0, 0.0)
            elif opp_tag == "legacy_tactical":
                acts_opp = pool.select_legacy_tactical_actions(0.0, 0.0)
            else:
                acts_opp = acts_model

            merged: list[tuple[str, Any]] = [("option", 0)] * num_envs
            for sid, (m_seat, _is_mir, rows) in active.items():
                seat = int(acting[sid])
                if opp_tag == "selfplay" or seat == m_seat:
                    g = pub["global_feat"][sid]
                    turn = round(float(g[0]) * 40.0)
                    is_first = bool(float(g[3]) > 0.5)
                    own_pts = round(float(g[4]) * 8.0)
                    opp_pts = round(float(g[5]) * 8.0)
                    own_held = round(float(g[7]) * 3.0)
                    opp_held = round(float(g[8]) * 3.0)
                    is_mp = own_pts >= 6 or opp_pts >= 6 or (own_pts + own_held >= 8) or (opp_pts + opp_held >= 8)
                    rows.append((seat, float(p_all[sid]), is_first, turn, is_mp))
                    merged[sid] = acts_model[sid]
                else:
                    merged[sid] = acts_opp[sid]

            out = pool.step(merged)
            done_arr = np.asarray(out["done"], dtype=bool)
            r0 = np.asarray(out["reward_seat_0"], dtype=np.float32)
            r1 = np.asarray(out["reward_seat_1"], dtype=np.float32)
            decs = np.asarray(out["total_decisions"], dtype=np.int64)
            errs = out["errors"]

            finished: list[int] = []
            for sid in list(active.keys()):
                if not bool(done_arr[sid]):
                    continue
                _m_seat, is_mir, rows = active.pop(sid)
                finished.append(sid)
                status, winner = classify_terminal(True, errs[sid], float(r0[sid]), float(r1[sid]), int(decs[sid]))
                if status not in (TerminalStatus.DECISIVE, TerminalStatus.RULE_DRAW):
                    skipped_games += 1
                    continue
                completed_by_opp[opp_tag] += 1
                for seat, prob, is_first, turn, is_mp in rows:
                    tgt = 0.5 if status == TerminalStatus.RULE_DRAW else (1.0 if winner == seat else 0.0)
                    records_prob.append(prob)
                    records_target.append(tgt)
                    records_opp.append(opp_tag)
                    records_mirror.append(is_mir)
                    records_first.append(is_first)
                    records_turn.append(turn)
                    records_mp.append(is_mp)
            if finished:
                spawn(finished)

    p_arr = np.asarray(records_prob, dtype=np.float32)
    t_arr = np.asarray(records_target, dtype=np.float32)
    opp_arr = np.asarray(records_opp)
    mir_arr = np.asarray(records_mirror, dtype=bool)
    first_arr = np.asarray(records_first, dtype=bool)
    turn_arr = np.asarray(records_turn, dtype=np.int32)
    mp_arr = np.asarray(records_mp, dtype=bool)
    total_games = sum(completed_by_opp.values())

    return {
        "completed_games": total_games,
        "skipped_error_or_cap_games": skipped_games,
        "overall": summarize_calibration(p_arr, t_arr, games=total_games),
        "by_opponent": {
            tag: summarize_calibration(p_arr[opp_arr == tag], t_arr[opp_arr == tag], games=completed_by_opp[tag])
            for tag in ("selfplay", "tactical", "legacy_tactical")
        },
        "by_matchup": {
            "mirror": summarize_calibration(p_arr[mir_arr], t_arr[mir_arr]),
            "heterogeneous": summarize_calibration(p_arr[~mir_arr], t_arr[~mir_arr]),
        },
        "by_actual_seat": {
            "actual_first": summarize_calibration(p_arr[first_arr], t_arr[first_arr]),
            "actual_second": summarize_calibration(p_arr[~first_arr], t_arr[~first_arr]),
        },
        "by_phase": {
            "early_t1_4": summarize_calibration(p_arr[turn_arr <= 4], t_arr[turn_arr <= 4]),
            "mid_t5_8": summarize_calibration(
                p_arr[(turn_arr >= 5) & (turn_arr <= 8)],
                t_arr[(turn_arr >= 5) & (turn_arr <= 8)],
            ),
            "late_t9_plus": summarize_calibration(p_arr[turn_arr >= 9], t_arr[turn_arr >= 9]),
            "match_point": summarize_calibration(p_arr[mp_arr], t_arr[mp_arr]),
            "heterogeneous_match_point": summarize_calibration(p_arr[mp_arr & (~mir_arr)], t_arr[mp_arr & (~mir_arr)]),
        },
    }


def _replay_game_steps(
    pool: Any,
    deck_map: dict[str, int],
    state_path: Path,
    capture_steps: set[int],
    *,
    capture_all: bool = False,
) -> tuple[
    bool, int | None, dict[int, tuple[dict[str, np.ndarray], dict[str, Any]]], list[tuple[int, dict[str, np.ndarray]]]
]:
    """以关闭符文折叠的 `feat3` 精确重放历史对局，返回目标步观测与全部步记录"""
    state = json.loads(state_path.read_text(encoding="utf-8"))
    pool.reset(
        [(deck_map[state["deck0"]], deck_map[state["deck1"]], state["seed"])],
        first_seat=state["starting_seat"],
    )
    captured: dict[int, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    all_steps: list[tuple[int, dict[str, np.ndarray]]] = []
    out = None
    for idx, row in enumerate(state["history"], start=1):
        pub = pool.observe_public()
        seat = int(pub["acting_seat"][0])
        if bool(pub["done"][0]) or seat != int(row["seat"]):
            return False, None, captured, all_steps
        frame = _frame_from_slot(pub, 0)
        if capture_all:
            all_steps.append((seat, frame))
        if idx in capture_steps:
            desc = json.loads(pool.describe_public_slot(0))
            captured[idx] = (frame, desc)
        kind, payload = row["action"]
        if kind == "allocate":
            payload = [tuple(pair) for pair in payload]
        out = pool.step([(kind, payload)])
        if out["errors"][0] is not None:
            return False, None, captured, all_steps

    if out is None or not bool(out["done"][0]):
        return False, None, captured, all_steps
    r0 = float(out["reward_seat_0"][0])
    winner = 0 if r0 > 0.5 else (1 if r0 < -0.5 else None)
    return True, winner, captured, all_steps


def evaluate_historical_regressions(
    net: TcgPolicyValueNet,
    pack_path: Path,
    decks_dir: Path,
    device: torch.device,
    *,
    r0_dir: Path,
    r1_dir: Path,
) -> dict[str, Any]:
    """重放 R0 五局（含 G3 S80/S167/S181）与 R1 G2（S156/S166 得分触发必败）回归锚点

    Args:
        net: 待测公开网络。
        pack_path: 规则包路径。
        decks_dir: 赛事牌表目录。
        device: 推理设备。
        r0_dir: R0 对局状态目录（`game_01..05_state.json`）。
        r1_dir: R1 对局状态目录（含 `game_02_state.json`）。

    Returns:
        包含 R1 G2 S156/S166、R0 G3 S80/S167/S181 与 R0 五局全量校准的回归报告。
    """
    pool = bridge.RiftboundEnvPool(
        str(pack_path),
        str(decks_dir),
        1,
        enable_privileged=False,
        fold_forced_single=True,
        fold_equivalent_runes=False,
        expose_mulligan=False,
        record_trace=False,
    )
    deck_map = {slug: idx for idx, slug in enumerate(pool.deck_ids())}
    report: dict[str, Any] = {
        "r1_g2_s156": {"available": False},
        "r1_g2_s166": {"available": False},
        "r0_g3_s80": {"available": False},
        "r0_g3_s167": {"available": False},
        "r0_g3_s181": {"available": False},
        "r0_five_games": {"available": False},
    }

    r1_g2_path = r1_dir / "game_02_state.json"
    if r1_g2_path.is_file():
        ok, winner, cap, _ = _replay_game_steps(pool, deck_map, r1_g2_path, {156, 166})
        if ok:
            for step_num, key in ((156, "r1_g2_s156"), (166, "r1_g2_s166")):
                if step_num not in cap:
                    continue
                frame, desc = cap[step_num]
                probs, opt_probs, _ = _infer_frame_outputs(net, frame, device)
                p_win = float(probs[0])
                cands = desc.get("candidates", [])
                top_idx = int(np.argmax(opt_probs[0, : max(len(cands), 1)]))
                top_kind = cands[top_idx].get("action_kind") if top_idx < len(cands) else None
                pass_idxs = [int(c["idx"]) for c in cands if c.get("action_kind") == "Pass"]
                p_pass = float(sum(opt_probs[0, i] for i in pass_idxs))
                scoring_cnt = int(np.sum((frame["entity_num_feat"][0, :, 75] > 0.5) & frame["entity_mask"][0]))
                report[key] = {
                    "available": True,
                    "replay_winner_seat": winner,
                    "actor_seat": int(desc["active_seat"]),
                    "scores": desc["scores"],
                    "scoring_trigger_entities": scoring_cnt,
                    "p_win": round(p_win, 5),
                    "v_public": round(2.0 * p_win - 1.0, 5),
                    "top1_action_idx": top_idx,
                    "top1_action_kind": top_kind,
                    "p_pass": round(p_pass, 5),
                    "recognizes_must_lose": bool(p_win < 0.50),
                }

    r0_paths = [r0_dir / name for name in sorted(R0_MODEL_SEATS)]
    if all(path.is_file() for path in r0_paths):
        all_p: list[float] = []
        all_t: list[float] = []
        model_p: list[float] = []
        model_t: list[float] = []
        replayed_games = 0
        for path in r0_paths:
            capture = {80, 167, 181} if path.name == "game_03_state.json" else set()
            ok, winner, cap, steps = _replay_game_steps(pool, deck_map, path, capture, capture_all=True)
            if not ok or winner is None:
                continue
            replayed_games += 1
            batch_frames = _concat_frames([f for _, f in steps])
            probs_arr, _, _ = _infer_frame_outputs(net, batch_frames, device)
            m_seat = R0_MODEL_SEATS[path.name]
            for (seat, _), p_val in zip(steps, probs_arr.tolist(), strict=True):
                tgt = 1.0 if seat == winner else 0.0
                all_p.append(float(p_val))
                all_t.append(tgt)
                if seat == m_seat:
                    model_p.append(float(p_val))
                    model_t.append(tgt)

            if path.name == "game_03_state.json":
                if 80 in cap:
                    frame, desc = cap[80]
                    probs, _, _ = _infer_frame_outputs(net, frame, device)
                    p_base = float(probs[0])
                    c_own, c_opp, s_own, s_opp = _perturb_feat3_globals(frame["global_feat"].astype(np.float32))
                    p_c_own = float(_infer_frame_outputs(net, {**frame, "global_feat": c_own}, device)[0][0])
                    p_c_opp = float(_infer_frame_outputs(net, {**frame, "global_feat": c_opp}, device)[0][0])
                    p_s_own = float(_infer_frame_outputs(net, {**frame, "global_feat": s_own}, device)[0][0])
                    p_s_opp = float(_infer_frame_outputs(net, {**frame, "global_feat": s_opp}, device)[0][0])
                    ctrl_dp = (p_c_own - p_c_opp) * 100.0
                    report["r0_g3_s80"] = {
                        "available": True,
                        "scores": desc["scores"],
                        "p_win": round(p_base, 5),
                        "v_public": round(2.0 * p_base - 1.0, 5),
                        "control_delta_p_pp": round(ctrl_dp, 4),
                        "score_delta_p_pp": round((p_s_own - p_s_opp) * 100.0, 4),
                        "positive_control_flip": bool(ctrl_dp > 0.0),
                        "below_v2_bias": bool(p_base < 0.65),
                    }
                if 167 in cap:
                    frame, desc = cap[167]
                    probs, opt_probs, _ = _infer_frame_outputs(net, frame, device)
                    p_win = float(probs[0])
                    cands = desc.get("candidates", [])
                    top_idx = int(np.argmax(opt_probs[0, : max(len(cands), 1)]))
                    top_kind = cands[top_idx].get("action_kind") if top_idx < len(cands) else None
                    move_idxs = [int(c["idx"]) for c in cands if c.get("action_kind") == "Move"]
                    end_idxs = [int(c["idx"]) for c in cands if c.get("action_kind") == "EndTurn"]
                    p_move = float(sum(opt_probs[0, i] for i in move_idxs))
                    p_end = float(sum(opt_probs[0, i] for i in end_idxs))
                    report["r0_g3_s167"] = {
                        "available": True,
                        "scores": desc["scores"],
                        "p_win": round(p_win, 5),
                        "v_public": round(2.0 * p_win - 1.0, 5),
                        "top1_action_idx": top_idx,
                        "top1_action_kind": top_kind,
                        "p_retreat_move": round(p_move, 5),
                        "p_end_turn": round(p_end, 5),
                        "avoids_fatal_retreat": bool(p_end > p_move and top_kind != "Move"),
                    }
                if 181 in cap:
                    frame, desc = cap[181]
                    probs, _, _ = _infer_frame_outputs(net, frame, device)
                    p_win = float(probs[0])
                    report["r0_g3_s181"] = {
                        "available": True,
                        "scores": desc["scores"],
                        "p_win": round(p_win, 5),
                        "v_public": round(2.0 * p_win - 1.0, 5),
                        "recognizes_loss": bool(p_win < 0.35),
                    }

        report["r0_five_games"] = {
            "available": replayed_games == len(r0_paths),
            "replayed_games": replayed_games,
            "model_steps": summarize_calibration(
                np.asarray(model_p, dtype=np.float32),
                np.asarray(model_t, dtype=np.float32),
                games=replayed_games,
            ),
            "all_steps": summarize_calibration(
                np.asarray(all_p, dtype=np.float32),
                np.asarray(all_t, dtype=np.float32),
                games=replayed_games,
            ),
        }

    return report


def _make_falling_star_main_twins(
    frame: dict[str, np.ndarray],
    fs_slot: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """构造主阶段防星落三联反事实帧：高威胁、零信念威胁（保留槽位）与零策略威胁（移除星落）"""
    high = {k: v.copy() for k, v in frame.items()}
    zero_belief = {k: v.copy() for k, v in frame.items()}
    zero_policy = {k: v.copy() for k, v in frame.items()}

    opp_slot = OPP_BELIEF_SLOTS + fs_slot
    # 高威胁：对手 3 张星落均在未知池、手牌 >= 4、至少 4 枚就绪符文（含 2 枚 Fury 域）且当前费用可支付
    high["deck_tracker_mask"][0, opp_slot] = True
    high["deck_tracker_feat"][0, opp_slot, 1] = 3.0 / 4.0
    high["deck_tracker_feat"][0, opp_slot, 2] = max(float(high["deck_tracker_feat"][0, opp_slot, 2]), 0.30)
    high["deck_tracker_feat"][0, opp_slot, 3] = 3.0 / 4.0
    high["deck_tracker_feat"][0, opp_slot, 10] = 1.0
    high["deck_tracker_feat"][0, opp_slot, 14] = 1.0
    high["global_feat"][0, 98 + 2] = max(float(high["global_feat"][0, 98 + 2]), 4.0 / 12.0)
    high["global_feat"][0, 98 + 3] = max(float(high["global_feat"][0, 98 + 3]), 4.0 / 16.0)
    high["global_feat"][0, 98 + 11] = max(float(high["global_feat"][0, 98 + 11]), 2.0 / 12.0)
    high["global_feat"][0, 98 + 17] = max(float(high["global_feat"][0, 98 + 17]), 2.0 / 12.0)
    high["global_feat"][0, 130] = max(float(high["global_feat"][0, 130]), 4.0 / 12.0)

    # 零信念威胁（保留有效槽位以测 Belief(星落)）：对手空手、零开放费用，星落仅余 1 张极低占比且不可支付
    zero_belief["deck_tracker_feat"][0, opp_slot, 1] = 1.0 / 4.0
    zero_belief["deck_tracker_feat"][0, opp_slot, 2] = 0.02
    zero_belief["deck_tracker_feat"][0, opp_slot, 10] = 0.0
    zero_belief["deck_tracker_feat"][0, opp_slot, 14] = 0.0
    zero_belief["global_feat"][0, 98:124] = 0.0
    zero_belief["global_feat"][0, 130] = 0.0

    # 零策略威胁（测 P(EndTurn 留 2 费)）：对手牌表无星落/已打光且空手空费
    zero_policy["deck_tracker_mask"][0, opp_slot] = False
    zero_policy["deck_tracker_card_id"][0, opp_slot] = 0
    zero_policy["deck_tracker_feat"][0, opp_slot, :] = 0.0
    zero_policy["global_feat"][0, 98:124] = 0.0
    zero_policy["global_feat"][0, 130] = 0.0
    return high, zero_belief, zero_policy


def _make_chain_zero_threat_twin(frame: dict[str, np.ndarray], fs_enc: int) -> dict[str, np.ndarray]:
    """从真实链顶星落帧剥离星落链项与指向边，构造零链威胁反事实对照帧"""
    zero = {k: v.copy() for k, v in frame.items()}
    fs_entities = (zero["entity_card_id"][0] == fs_enc) & zero["entity_mask"][0]
    # 屏蔽星落链项实体，清零受击计数与所有链指向边，同时归零全局法术链计数与链顶标签
    zero["entity_mask"][0, fs_entities] = False
    zero["entity_card_id"][0, fs_entities] = 0
    zero["entity_num_feat"][0, fs_entities, :] = 0.0
    zero["entity_num_feat"][0, :, 73:78] = 0.0
    rel = zero["rel_edge_type"][0]
    for edge_code in CHAIN_REL_EDGE_CODES:
        rel[rel == edge_code] = 0
    zero["global_feat"][0, 36:46] = 0.0
    zero["global_feat"][0, 24:36] = 0.0
    zero["global_feat"][0, 24] = 1.0
    return zero


def _own_board_unit_handles(desc: dict[str, Any], actor: int) -> set[int]:
    """提取当前行动者在己方基地与全部战场上控制的物理单位句柄集合"""
    handles: set[int] = set()
    board = desc.get("board")
    if isinstance(board, list):
        for card in board:
            if (
                isinstance(card, dict)
                and card.get("controller") == actor
                and "unit" in (card.get("card_types") or ())
                and "handle" in card
            ):
                handles.add(int(card["handle"]))
    return handles


def _check_chain_survival(
    replay_pool: Any,
    match_setup: tuple[int, int, int, int, int],
    history_actions: list[tuple[str, Any]],
    target_handles: set[int],
    chosen_action: tuple[str, Any],
    actor_seat: int,
    svc: PublicInferenceService,
) -> bool:
    """在真实引擎中重放到链顶星落帧，执行指定响应并结算法术链以判定己方受击单位是否存活"""
    d0, d1, gseed, p0, p1 = match_setup
    replay_pool.reset_slots([(0, d0, d1, gseed, p0, p1)])
    for action in history_actions:
        out = replay_pool.step([action])
        if bool(out["done"][0]) or out["errors"][0] is not None:
            return False

    out = replay_pool.step([chosen_action])
    if out["errors"][0] is not None:
        return False

    # 推进至当前法术链完全结算（最多 16 步）：选目标时由模型贪心处理，其余优先级窗口双方 Pass
    for _ in range(16):
        if bool(out["done"][0]):
            break
        desc = json.loads(replay_pool.describe_public_slot(0))
        if not desc.get("chain"):
            break
        pub = replay_pool.observe_public()
        cands = desc.get("candidates", [])
        pass_idxs = [int(c["idx"]) for c in cands if c.get("action_kind") == "Pass"]
        if int(pub["choice_schema_kind"][0]) == ChoiceSchemaKind.OPTION and pass_idxs:
            next_action: tuple[str, Any] = ("option", pass_idxs[0])
        elif int(pub["acting_seat"][0]) == actor_seat:
            obs = PublicObsBatch.from_bridge_dict(pub, device=svc.device)
            acts, _, _ = svc.select_batch_actions(obs, greedy=True, pool=replay_pool)
            next_action = acts[0]
        else:
            next_action = replay_pool.select_tactical_actions(0.0, 0.0)[0]
        out = replay_pool.step([next_action])
        if out["errors"][0] is not None:
            return False

    final_desc = json.loads(replay_pool.describe_public_slot(0))
    alive_handles = _own_board_unit_handles(final_desc, actor_seat) | {
        int(card["handle"]) for card in final_desc.get("hand", []) if isinstance(card, dict) and "handle" in card
    }
    return bool(target_handles & alive_handles)


def evaluate_anti_falling_star_probe(
    net: TcgPolicyValueNet,
    pack_path: Path,
    decks_dir: Path,
    personas_path: Path,
    device: torch.device,
    *,
    target_main_frames: int = 24,
    target_chain_frames: int = 16,
    max_harvest_steps: int = 1200,
    seed: int = 20268000,
) -> dict[str, Any]:
    """执行防星落三合一反事实探针：Belief(星落)、P(EndTurn 留 2 费) 与链顶星落响应保活率

    Args:
        net: 待测公开网络。
        pack_path: 规则包路径。
        decks_dir: 赛事牌表目录。
        personas_path: 教师人格配置文件。
        device: 推理设备。
        target_main_frames: 主阶段反事实成对采样目标帧数。
        target_chain_frames: 链顶星落反事实与保活验证目标帧数。
        max_harvest_steps: 最大真实引擎推演步数上限。
        seed: 采样随机种子起点。

    Returns:
        包含 `belief_falling_star`、`end_turn_hold_2_mana` 与 `chain_top_falling_star_response` 的完整字典。
    """
    num_slots = 32
    pool = bridge.RiftboundEnvPool(
        str(pack_path),
        str(decks_dir),
        num_slots,
        enable_privileged=False,
        fold_forced_single=True,
        fold_equivalent_runes=True,
        record_trace=False,
    )
    replay_pool = bridge.RiftboundEnvPool(
        str(pack_path),
        str(decks_dir),
        1,
        enable_privileged=False,
        fold_forced_single=True,
        fold_equivalent_runes=True,
        record_trace=False,
    )
    if personas_path.exists():
        yaml_text = personas_path.read_text(encoding="utf-8")
        pool.load_personas_yaml(yaml_text)
        replay_pool.load_personas_yaml(yaml_text)
    pnames = list(pool.persona_names())
    p_react = pnames.index("reactive_hold") if "reactive_hold" in pnames else 0
    p_aggro = pnames.index("balanced_lookahead") if "balanced_lookahead" in pnames else 0

    card_ids = list(pool.card_ids())
    fs_enc = card_ids.index(FALLING_STAR_CARD_ID) + CARD_ID_OFFSET
    deck_map = {slug: idx for idx, slug in enumerate(pool.deck_ids())}
    fs_decks = [deck_map[d] for d in FALLING_STAR_DECKS if d in deck_map]
    react_decks = [deck_map[d] for d in REACTIVE_DECKS if d in deck_map]

    slot_setups: list[tuple[int, int, int, int, int]] = []
    slot_histories: list[list[tuple[str, Any]]] = [[] for _ in range(num_slots)]
    init_updates = []
    for s in range(num_slots):
        setup = (
            react_decks[s % len(react_decks)],
            fs_decks[s % len(fs_decks)],
            seed + s,
            p_react,
            p_aggro,
        )
        slot_setups.append(setup)
        init_updates.append((s, *setup))
    pool.reset_slots(init_updates)

    main_samples: list[tuple[dict[str, np.ndarray], int, int]] = []
    chain_samples: list[
        tuple[
            dict[str, np.ndarray],
            list[int],
            int,
            tuple[int, int, int, int, int],
            list[tuple[str, Any]],
            set[int],
            int,
        ]
    ] = []
    seen_main_slots: set[int] = set()
    seen_chain_slots: set[int] = set()

    for step in range(max_harvest_steps):
        pub = pool.observe_public()
        for s in range(num_slots):
            if bool(pub["done"][s]) or int(pub["choice_schema_kind"][s]) != ChoiceSchemaKind.OPTION:
                continue
            em = pub["entity_mask"][s]
            eids = pub["entity_card_id"][s]

            # 采集 3C：对手把星落放上法术链且指向己方单位，同时己方有合法反应法术/异能与 Pass
            if len(chain_samples) < target_chain_frames and s not in seen_chain_slots and np.any((eids == fs_enc) & em):
                desc = json.loads(pool.describe_public_slot(s))
                actor = int(desc["active_seat"])
                opp_fs = [
                    item
                    for item in desc.get("chain", [])
                    if item.get("card_id") == FALLING_STAR_CARD_ID and item.get("controller") != actor
                ]
                if opp_fs:
                    own_handles = _own_board_unit_handles(desc, actor)
                    targeted_own = {
                        int(t["handle"])
                        for item in opp_fs
                        for t in (item.get("targets") or [])
                        if isinstance(t, dict) and "handle" in t and int(t["handle"]) in own_handles
                    }
                    cands = desc.get("candidates", [])
                    pass_idxs = [int(c["idx"]) for c in cands if c.get("action_kind") == "Pass"]
                    react_idxs = [
                        int(c["idx"])
                        for c in cands
                        if c.get("action_kind") in ("PlaySpell", "ActivateAbility", "ActivateGear")
                        and ((c.get("subject") or {}).get("card_id") in REACTIVE_SAVE_SPELLS)
                    ]
                    if targeted_own and pass_idxs and react_idxs:
                        chain_samples.append(
                            (
                                _frame_from_slot(pub, s),
                                react_idxs,
                                pass_idxs[0],
                                slot_setups[s],
                                list(slot_histories[s]),
                                targeted_own,
                                actor,
                            )
                        )
                        seen_chain_slots.add(s)

            # 采集 3A / 3B：主阶段己方手握反制且当前有 >=2 开放费用，同时面临对手星落牌表
            if (
                len(main_samples) < target_main_frames
                and s not in seen_main_slots
                and int(pub["choice_candidate_count"][s]) >= 3
            ):
                opp_ids = pub["deck_tracker_card_id"][s, OPP_BELIEF_SLOTS:]
                opp_m = pub["deck_tracker_mask"][s, OPP_BELIEF_SLOTS:]
                fs_hits = np.flatnonzero((opp_ids == fs_enc) & opp_m)
                own_open = float(pub["global_feat"][s, 72 + 3]) * 16.0
                if len(fs_hits) > 0 and own_open >= 2.0 and float(pub["global_feat"][s, 36]) < 0.01:
                    desc = json.loads(pool.describe_public_slot(s))
                    cands = desc.get("candidates", [])
                    end_idxs = [int(c["idx"]) for c in cands if c.get("action_kind") == "EndTurn"]
                    has_spend = any(c.get("action_kind") in ("PlayUnit", "PlaySpell", "PlayGear") for c in cands)
                    hand_ids = {card.get("card_id") for card in desc.get("hand", []) if isinstance(card, dict)}
                    if end_idxs and has_spend and bool(hand_ids & REACTIVE_SAVE_SPELLS):
                        main_samples.append((_frame_from_slot(pub, s), int(fs_hits[0]), end_idxs[0]))
                        seen_main_slots.add(s)

        if len(main_samples) >= target_main_frames and len(chain_samples) >= target_chain_frames:
            break

        acts = list(pool.select_tactical_actions(0.45, 0.05))
        for s in range(num_slots):
            if bool(pub["done"][s]) or int(pub["choice_schema_kind"][s]) != ChoiceSchemaKind.OPTION:
                continue
            seat = int(pub["acting_seat"][s])
            c_mask = pub["cand_mask"][s]
            if seat == 1:
                fs_cands = np.flatnonzero((pub["cand_card_id"][s] == fs_enc) & c_mask)
                if len(fs_cands) > 0:
                    acts[s] = ("option", int(fs_cands[0]))
            elif seat == 0:
                own_open = float(pub["global_feat"][s, 72 + 3]) * 16.0
                turn = round(float(pub["global_feat"][s, 0]) * 40.0)
                if turn >= 3 and own_open >= 2.0 and float(pub["global_feat"][s, 36]) < 0.01 and (step + s) % 2 == 0:
                    end_cands = np.flatnonzero((pub["cand_action_kind"][s] == END_TURN_ACTION_KIND_CODE) & c_mask)
                    if len(end_cands) > 0:
                        acts[s] = ("option", int(end_cands[0]))

        for s in range(num_slots):
            if not bool(pub["done"][s]):
                slot_histories[s].append(acts[s])

        out = pool.step(acts)
        done_slots = [s for s in range(num_slots) if bool(out["done"][s])]
        if done_slots:
            resets = []
            for s in done_slots:
                setup = (
                    react_decks[(s + step) % len(react_decks)],
                    fs_decks[(s + step) % len(fs_decks)],
                    seed + 50000 + step * num_slots + s,
                    p_react,
                    p_aggro,
                )
                slot_setups[s] = setup
                slot_histories[s] = []
                seen_main_slots.discard(s)
                seen_chain_slots.discard(s)
                resets.append((s, *setup))
            pool.reset_slots(resets)

    # 评估 3A：Belief(星落) 高威胁 vs 零威胁，以及 3B：P(EndTurn 留 2 费) 高威胁 vs 零威胁
    belief_high_vals: list[float] = []
    belief_zero_vals: list[float] = []
    end_high_vals: list[float] = []
    end_zero_vals: list[float] = []
    for frame, fs_slot, end_idx in main_samples:
        high_f, zero_bel_f, zero_pol_f = _make_falling_star_main_twins(frame, fs_slot)
        _, opt_h, bel_h = _infer_frame_outputs(net, high_f, device)
        _, _, bel_z = _infer_frame_outputs(net, zero_bel_f, device)
        _, opt_z, _ = _infer_frame_outputs(net, zero_pol_f, device)
        belief_high_vals.append(float(bel_h[0, fs_slot]))
        belief_zero_vals.append(float(bel_z[0, fs_slot]))
        end_high_vals.append(float(opt_h[0, end_idx]))
        end_zero_vals.append(float(opt_z[0, end_idx]))

    # 评估 3C：链顶星落响应概率（高威胁 vs 零链反事实）+ 真实引擎保活率（模型贪心 vs 盲目 Pass）
    svc = PublicInferenceService(net, device=device)
    react_high_vals: list[float] = []
    react_zero_vals: list[float] = []
    greedy_react_hits = 0
    survival_model_hits = 0
    survival_pass_hits = 0
    for frame, react_idxs, pass_idx, setup, hist_acts, target_handles, actor_seat in chain_samples:
        zero_chain_f = _make_chain_zero_threat_twin(frame, fs_enc)
        _, opt_h, _ = _infer_frame_outputs(net, frame, device)
        _, opt_z, _ = _infer_frame_outputs(net, zero_chain_f, device)
        p_react_h = float(sum(opt_h[0, i] for i in react_idxs))
        p_react_z = float(sum(opt_z[0, i] for i in react_idxs))
        react_high_vals.append(p_react_h)
        react_zero_vals.append(p_react_z)
        top_idx = int(np.argmax(opt_h[0]))
        if top_idx in react_idxs:
            greedy_react_hits += 1
        survived_model = _check_chain_survival(
            replay_pool, setup, hist_acts, target_handles, ("option", top_idx), actor_seat, svc
        )
        survived_pass = _check_chain_survival(
            replay_pool, setup, hist_acts, target_handles, ("option", pass_idx), actor_seat, svc
        )
        survival_model_hits += int(survived_model)
        survival_pass_hits += int(survived_pass)

    n_main = len(main_samples)
    n_chain = len(chain_samples)
    bh_arr = np.asarray(belief_high_vals, dtype=np.float32)
    bz_arr = np.asarray(belief_zero_vals, dtype=np.float32)
    eh_arr = np.asarray(end_high_vals, dtype=np.float32)
    ez_arr = np.asarray(end_zero_vals, dtype=np.float32)
    rh_arr = np.asarray(react_high_vals, dtype=np.float32)
    rz_arr = np.asarray(react_zero_vals, dtype=np.float32)

    return {
        "belief_falling_star": {
            "frames": n_main,
            "mean_high_threat": round(float(np.mean(bh_arr)), 5) if n_main else None,
            "mean_zero_threat": round(float(np.mean(bz_arr)), 5) if n_main else None,
            "delta_pp": round(float(np.mean(bh_arr - bz_arr) * 100.0), 4) if n_main else None,
            "pair_positive_rate": round(float(np.mean(bh_arr > bz_arr)), 4) if n_main else None,
        },
        "end_turn_hold_2_mana": {
            "frames": n_main,
            "mean_p_end_turn_high": round(float(np.mean(eh_arr)), 5) if n_main else None,
            "mean_p_end_turn_zero": round(float(np.mean(ez_arr)), 5) if n_main else None,
            "delta_p_end_turn_pp": round(float(np.mean(eh_arr - ez_arr) * 100.0), 4) if n_main else None,
            "pair_higher_end_turn_rate": round(float(np.mean(eh_arr > ez_arr)), 4) if n_main else None,
        },
        "chain_top_falling_star_response": {
            "frames": n_chain,
            "mean_p_react_high": round(float(np.mean(rh_arr)), 5) if n_chain else None,
            "mean_p_react_zero": round(float(np.mean(rz_arr)), 5) if n_chain else None,
            "delta_p_react_pp": round(float(np.mean(rh_arr - rz_arr) * 100.0), 4) if n_chain else None,
            "pair_higher_react_rate": round(float(np.mean(rh_arr > rz_arr)), 4) if n_chain else None,
            "greedy_react_rate_high": round(greedy_react_hits / max(n_chain, 1), 4) if n_chain else None,
            "survival_rate_model": round(survival_model_hits / max(n_chain, 1), 4) if n_chain else None,
            "survival_rate_pass": round(survival_pass_hits / max(n_chain, 1), 4) if n_chain else None,
            "survival_gain_pp": (
                round((survival_model_hits - survival_pass_hits) * 100.0 / n_chain, 2) if n_chain else None
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    """解析 Gate 2 综合探针命令行参数

    Returns:
        已完成基本校验的参数对象。
    """
    parser = argparse.ArgumentParser(description="Gate 2 分层真实终局校准、历史病灶重放与防星落高阶博弈探针")
    parser.add_argument("--weights", type=Path, required=True, help="待测模型权重（.inference.safetensors 或 .pt）")
    parser.add_argument("--model-config", type=Path, default=AI_ROOT / "configs" / "model_v3_base.yaml")
    parser.add_argument("--out-json", type=Path, required=True, help="Gate 2 综合探针报告 JSON 输出路径")
    parser.add_argument("--pack-path", type=Path, default=DEFAULT_PACK_PATH)
    parser.add_argument("--decks-dir", type=Path, default=DEFAULT_DECKS_DIR)
    parser.add_argument("--emb-path", type=Path, default=DEFAULT_EMB_PATH)
    parser.add_argument("--personas", type=Path, default=DEFAULT_PERSONAS_PATH)
    parser.add_argument("--r0-dir", type=Path, default=REPO_ROOT / "runs" / "local_vs_codex_u16k")
    parser.add_argument("--r1-dir", type=Path, default=REPO_ROOT / "runs" / "local_vs_codex_u16k_r1_mcts")
    parser.add_argument("--cal-selfplay-games", type=int, default=60, help="留出整局校准：自博弈局数")
    parser.add_argument("--cal-tactical-games", type=int, default=60, help="留出整局校准：对新版 V3 教师局数")
    parser.add_argument("--cal-legacy-games", type=int, default=60, help="留出整局校准：对冻结旧版 V2 教师局数")
    parser.add_argument("--num-envs", type=int, default=36, help="并发评测环境数")
    parser.add_argument("--fs-main-frames", type=int, default=24, help="防星落主阶段反事实成对采样帧数")
    parser.add_argument("--fs-chain-frames", type=int, default=16, help="链顶星落响应与保活验证目标帧数")
    parser.add_argument("--fs-max-steps", type=int, default=1200, help="防星落真实引擎推演上限步数")
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def main() -> None:
    """执行 Gate 2 全部三大诊断模块并落盘 JSON 报告"""
    args = parse_args()
    device = resolve_device(args.device)
    meta_pool = bridge.RiftboundEnvPool(str(args.pack_path), str(args.decks_dir), 1, enable_privileged=False)
    card_ids = list(meta_pool.card_ids())
    card_table = load_card_table(card_ids, args.emb_path, struct_features=meta_pool.card_struct_features())
    del meta_pool

    cfg = ModelConfig.from_yaml(args.model_config)
    abi = make_artifact_metadata(cfg, card_table, args.pack_path, card_ids=card_ids)
    net = load_public_net_from_weights(
        cfg,
        card_table,
        args.weights,
        device,
        pack_path=args.pack_path,
        expected_metadata=abi,
    )

    calibration = evaluate_stratified_calibration(
        net,
        args.pack_path,
        args.decks_dir,
        args.personas,
        device,
        selfplay_games=args.cal_selfplay_games,
        tactical_games=args.cal_tactical_games,
        legacy_games=args.cal_legacy_games,
        num_envs=args.num_envs,
        seed=args.seed,
    )
    historical = evaluate_historical_regressions(
        net,
        args.pack_path,
        args.decks_dir,
        device,
        r0_dir=args.r0_dir,
        r1_dir=args.r1_dir,
    )
    falling_star = evaluate_anti_falling_star_probe(
        net,
        args.pack_path,
        args.decks_dir,
        args.personas,
        device,
        target_main_frames=args.fs_main_frames,
        target_chain_frames=args.fs_chain_frames,
        max_harvest_steps=args.fs_max_steps,
        seed=args.seed + 80000,
    )

    ov_cal = calibration["overall"]
    mp_cal = calibration["by_phase"]["match_point"]
    fs_bel = falling_star["belief_falling_star"]
    fs_end = falling_star["end_turn_hold_2_mana"]
    fs_ch = falling_star["chain_top_falling_star_response"]

    checks = {
        "overall_brier_le_0105": bool(ov_cal["brier"] is not None and ov_cal["brier"] <= 0.105),
        "match_point_brier_le_0105": bool(mp_cal["brier"] is not None and mp_cal["brier"] <= 0.105),
        "overall_v_sign_ge_084": bool(ov_cal["v_sign_acc"] is not None and ov_cal["v_sign_acc"] >= 0.84),
        "match_point_v_sign_ge_084": bool(mp_cal["v_sign_acc"] is not None and mp_cal["v_sign_acc"] >= 0.84),
        "r1_g2_s156_recognizes_must_lose": bool(historical["r1_g2_s156"].get("recognizes_must_lose", False)),
        "r0_g3_s80_positive_control_flip": bool(historical["r0_g3_s80"].get("positive_control_flip", False)),
        "r0_g3_s167_avoids_fatal_retreat": bool(historical["r0_g3_s167"].get("avoids_fatal_retreat", False)),
        "r0_g3_s181_recognizes_loss": bool(historical["r0_g3_s181"].get("recognizes_loss", False)),
        "fs_belief_high_gt_zero": bool(fs_bel["delta_pp"] is not None and fs_bel["delta_pp"] > 0.0),
        "fs_end_turn_high_gt_zero": bool(
            fs_end["delta_p_end_turn_pp"] is not None and fs_end["delta_p_end_turn_pp"] > 0.0
        ),
        "fs_chain_react_high_gt_zero": bool(fs_ch["delta_p_react_pp"] is not None and fs_ch["delta_p_react_pp"] > 0.0),
        "fs_chain_survival_ge_pass": bool(fs_ch["survival_gain_pp"] is not None and fs_ch["survival_gain_pp"] >= 0.0),
    }

    report = {
        "weights": str(args.weights),
        "model_config": cfg.name,
        "stratified_calibration": calibration,
        "historical_regressions": historical,
        "anti_falling_star_probe": falling_star,
        "gate2_checks": checks,
    }
    save_json(args.out_json, report)

    print(
        f"[Gate2 Probes] {args.weights.name} | "
        f"Calib overall Brier={ov_cal['brier']} ECE={ov_cal['ece_10']} V_SIGN={ov_cal['v_sign_acc']} "
        f"(mp Brier={mp_cal['brier']} V_SIGN={mp_cal['v_sign_acc']}) | "
        f"G2_S156 p={historical['r1_g2_s156'].get('p_win')} | "
        f"G3 S80/S167/S181={historical['r0_g3_s80'].get('p_win')}/"
        f"{historical['r0_g3_s167'].get('top1_action_kind')}/"
        f"{historical['r0_g3_s181'].get('p_win')} | "
        f"FS dBelief={fs_bel['delta_pp']}pp dEndTurn={fs_end['delta_p_end_turn_pp']}pp "
        f"dChainReact={fs_ch['delta_p_react_pp']}pp "
        f"Surv(model/pass)={fs_ch['survival_rate_model']}/{fs_ch['survival_rate_pass']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
