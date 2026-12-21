"""Stage 1 与 Stage 2 共用的公开终局和节奏标签"""

from __future__ import annotations

import numpy as np

from tcg_ai.common.features.contracts import AUX_TEMPO_DIM, TerminalStatus

DECISION_CAP = 1024


def classify_terminal(
    done: bool,
    error: str | None,
    reward_seat_0: float,
    reward_seat_1: float,
    total_decisions: int,
) -> tuple[TerminalStatus | None, int | None]:
    """依据桥接层步进结果识别终局来源

    Args:
        done: 本局是否结束。
        error: 引擎错误消息。
        reward_seat_0: 0 席收到的终局奖励。
        reward_seat_1: 1 席收到的终局奖励。
        total_decisions: 累计原生决策数，含折叠动作。

    Returns:
        终局原因与胜方席位。未完赛时两项均为空。
    """
    if error is not None:
        return TerminalStatus.ENGINE_ERROR, None
    if not done:
        return None, None
    if reward_seat_0 > 0.5:
        return TerminalStatus.DECISIVE, 0
    if reward_seat_1 > 0.5:
        return TerminalStatus.DECISIVE, 1
    if total_decisions >= DECISION_CAP:
        return TerminalStatus.DECISION_CAP, None
    if reward_seat_0 == 0.0 and reward_seat_1 == 0.0:
        return TerminalStatus.RULE_DRAW, None
    return TerminalStatus.ENGINE_ERROR, None


def terminal_outcomes(
    acting_seat: np.ndarray,
    terminal_status: TerminalStatus | None,
    winner_seat: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """按每步观察席位生成真实终局 BCE 目标

    Args:
        acting_seat: 每条公开观测的行动席位。
        terminal_status: 终局原因，未完赛时为空。
        winner_seat: 有胜负终局的获胜席位。

    Returns:
        float32 得分与 bool 有效位。未完赛、截断和异常行使用屏蔽的零占位。
    """
    valid = terminal_status in (TerminalStatus.DECISIVE, TerminalStatus.RULE_DRAW)
    if terminal_status == TerminalStatus.DECISIVE:
        outcome = (acting_seat == winner_seat).astype(np.float32)
    else:
        outcome = np.full(acting_seat.shape, 0.5 if valid else 0.0, dtype=np.float32)
    return outcome, np.full(acting_seat.shape, valid, dtype=bool)


def backfill_aux_tempo(
    global_feat: np.ndarray,
    acting_seat: np.ndarray,
    terminal_status: TerminalStatus | None,
    winner_seat: int | None,
    terminal_turn: int,
) -> tuple[np.ndarray, np.ndarray]:
    """从单局公开轨迹回填 Hold 与双方两回合内的致死目标

    Args:
        global_feat: 按时间排序的公开局势特征矩阵，仅使用列 0、4、5。
        acting_seat: 与公开观测逐行对齐的行动席位。
        terminal_status: 终局原因，未完赛时为空。
        winner_seat: 有胜负终局的获胜席位。
        terminal_turn: 引擎在终局时的实际回合号。

    Returns:
        float32 目标和 bool 掩码，列顺序为下轮 Hold 净分、己方致死、对手致死。
    """
    target = np.zeros((len(acting_seat), AUX_TEMPO_DIM), dtype=np.float32)
    mask = np.zeros_like(target, dtype=bool)
    if terminal_status not in (TerminalStatus.DECISIVE, TerminalStatus.RULE_DRAW):
        return target, mask

    turns = np.rint(global_feat[:, 0] * 40).astype(np.int64)
    own, opp = np.rint(global_feat[:, [4, 5]] * 8).astype(np.int64).T
    seat0 = acting_seat == 0
    score_diff = np.where(seat0, own - opp, opp - own)
    crossing = np.flatnonzero(turns[1:] == turns[:-1] + 1) + 1
    # 边界两帧可属于不同席位，统一到 0 席净分后再做差。
    hold_diff = dict(zip(turns[crossing], score_diff[crossing] - score_diff[crossing - 1], strict=True))
    for turn in np.unique(turns[turns >= 1]):
        if turn + 1 in hold_diff and turn + 2 in hold_diff:
            rows = turns == turn
            delta = np.clip((hold_diff[turn + 1] + hold_diff[turn + 2]) / 3, -1.0, 1.0)
            target[rows, 0] = np.where(seat0[rows], delta, -delta)
            mask[rows, 0] = True

    mask[:, 1:] = (turns >= 1)[:, None]
    if terminal_status == TerminalStatus.DECISIVE and winner_seat is not None:
        lethal = (turns >= 1) & (terminal_turn <= turns + 2)
        target[:, 1] = lethal & (acting_seat == winner_seat)
        target[:, 2] = lethal & (acting_seat != winner_seat)
    return target, mask
