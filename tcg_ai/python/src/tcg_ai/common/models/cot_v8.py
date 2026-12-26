"""V8.5 结构化博弈思维链与双分支条件规划模块（零初始化热启、严守公开零泄露）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tcg_ai.common.features.actions import VERBS, ActionBatch, PackedPaths, _offsets
from tcg_ai.common.features.batch import FEAT4_COLUMNS, WorldBatch
from tcg_ai.common.models.config import V4ModelConfig
from tcg_ai.common.models.decoder import SequenceScores
from tcg_ai.common.models.encoder import EncodedWorld
from tcg_ai.common.models.policy import V4Model
from tcg_ai.common.models.reranker import segment_log_softmax

if TYPE_CHECKING:
    from collections.abc import Mapping

# 全局与玩家头冻结列索引，严格对齐 common.features.batch.FEAT4_COLUMNS。
_G_TURN = FEAT4_COLUMNS["global"].index("turn")
_G_IS_MY_TURN = FEAT4_COLUMNS["global"].index("is_my_turn")
_G_HAS_PRIORITY = FEAT4_COLUMNS["global"].index("has_priority")
_G_PHASE_ID = FEAT4_COLUMNS["global"].index("phase_id")
_G_WINDOW_TYPE = FEAT4_COLUMNS["global"].index("window_type")
_G_CHAIN_LEN = FEAT4_COLUMNS["global"].index("chain_len")
_G_SHOWDOWN_SITE = FEAT4_COLUMNS["global"].index("showdown_site")
_G_IS_CHAIN_WINDOW = FEAT4_COLUMNS["global"].index("is_chain_window")

_P_WIN_TARGET = FEAT4_COLUMNS["global_player"].index("win_target")
_P_DIST_TO_WIN = FEAT4_COLUMNS["global_player"].index("distance_to_win")
_P_TOTAL_RES = FEAT4_COLUMNS["global_player"].index("total_resources")
_P_AVAIL_RES = FEAT4_COLUMNS["global_player"].index("available_resources")
_P_HIDDEN_HAND = FEAT4_COLUMNS["global_player"].index("hidden_hand_count")
_P_CONCEALED = FEAT4_COLUMNS["global_player"].index("concealed_count")

# Window 离散编号（与 feat3.rs::window_index 一致）：
# 0=Main, 1=ShowdownFocus, 2=ShowdownPriority, 3=SpellPriority, 4..11=结算/过渡窗口。
_NUM_WINDOW_TYPES = 12
_NUM_PHASE_IDS = 8
_SHOWDOWN_OR_CHAIN_WINDOWS = (1, 2, 3)

# 关键候选筛选与响应动作族常量（对齐 feat4 稳定规范动词编号）。
_WIRE_PASS_VERB = 1
_WIRE_END_TURN_VERB = 2
_WIRE_REVEAL_VERB = 9
_WIRE_REACTION_VERBS = frozenset({5, 6, 7, 13, 15, 16, 17})


class _SafeRMSNorm(nn.RMSNorm):
    """在参数精度执行归一化，避免 BF16 输入与 FP32 权重触发未融合告警。"""

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.to(self.weight.dtype))


# 10 维零 .synergy.bin 对手威胁读牌槽位名。
OPP_THREAT_NAMES: tuple[str, ...] = (
    "OPP_PLAYABLE_REACTION_NOW",
    "OPP_PLAYABLE_ACTION_SHOWDOWN",
    "OPP_CONCEALED_READY_THREAT",
    "OPP_CAN_DISRUPT_NOW",
    "OPP_COMBAT_SWING_THREAT",
    "OPP_HIGH_COST_FINISHER",
    "OPP_WILL_RESPOND_WINDOW",
    "OPP_WILL_FLIP_CONCEALED",
    "OPP_WILL_FLIP_SITE_OR_KILL",
    "OPP_NEXT_TURN_SCORE_THREAT",
)
NUM_OPP_THREAT_DIMS = len(OPP_THREAT_NAMES)
CORE_OPP_THREAT_INDICES: tuple[int, ...] = (0, 2, 6, 8)

PUBLIC_SCALAR_NAMES: tuple[str, ...] = (
    "turn_norm",
    "is_my_turn",
    "is_showdown",
    "is_chain_window",
    "chain_len_norm",
    "own_dist_to_win_norm",
    "opp_dist_to_win_norm",
    "opp_avail_res_norm",
    "opp_total_res_norm",
    "opp_hidden_hand_norm",
    "opp_concealed_norm",
    "own_avail_res_norm",
)
NUM_PUBLIC_SCALARS = len(PUBLIC_SCALAR_NAMES)

RESERVE_BUCKETS: tuple[str, ...] = ("0", "1", "2", "3+")
NUM_RESERVE_BUCKETS = len(RESERVE_BUCKETS)

PLAN_SLOTS = 4

# 6 臂消融架构模式：
# - full_tree: Arm E/F 完整共享根树形双分支 CoT
# - read_rerank: Arm C 读牌 + FiLM 重排（跳过姿态与浅树）
# - read_stance_rerank: Arm D 读牌 + 姿态留费 + 重排（跳过浅树）
# - plain_residual: Arm B 等参数量普通公开残差控制组（无显式读牌/姿态/规划瓶颈）
ABLATION_MODES: tuple[str, ...] = (
    "full_tree",
    "read_rerank",
    "read_stance_rerank",
    "plain_residual",
)

# 严格 4x4 共享根树形因果注意力掩码：
# 槽 0 (ROOT_STEP):       仅 attend [0]
# 槽 1 (IF_OPP_PASS_1):   attend [0, 1]
# 槽 2 (IF_OPP_PASS_2):   attend [0, 1, 2]
# 槽 3 (IF_OPP_DISRUPTS): 仅 attend [0, 3]（严禁 attend [1, 2]）
_TREE_SELF_MASK: tuple[tuple[bool, bool, bool, bool], ...] = (
    (True, False, False, False),
    (True, True, False, False),
    (True, True, True, False),
    (True, False, False, True),
)


class GateMode(IntEnum):
    """关键帧思考门控模式"""

    SKIP = 0
    """常规低风险帧，跳过思维链推理"""

    MODE_A_SHOWDOWN_CHAIN = 1
    """交锋或连锁响应窗口模式"""

    MODE_B_MAIN = 2
    """主动主阶段高危条件规划模式"""


class GateReason(IntFlag):
    """关键帧门控触发原因位掩码（供三层算力路由与搜索对接）"""

    NONE = 0
    """未触发任何门控条件"""

    MODE_A_SHOWDOWN_CHAIN = 1 << 0
    """处于交锋或连锁窗口"""

    MODE_A_HAS_RESPONSE_WITH_PASS = 1 << 1
    """交锋或连锁窗口同时含让过与主动响应候选"""

    MODE_A_CONCEALED_PRESENT = 1 << 2
    """交锋或连锁窗口场上存在盖伏牌"""

    MODE_A_MATCH_POINT = 1 << 3
    """交锋或连锁窗口任一方赛点距离不超过阈值"""

    MODE_B_MAIN_PHASE = 1 << 4
    """处于主动主阶段"""

    MODE_B_MATCH_POINT = 1 << 5
    """主阶段任一方赛点距离不超过阈值"""

    MODE_B_OPP_OPEN_RES_HAND = 1 << 6
    """主阶段对手留费且握有暗手"""

    MODE_B_OPP_CONCEALED = 1 << 7
    """主阶段对手存在盖伏牌威胁"""

    MODE_B_MULTI_FAMILY_OR_TRANS_DIV = 1 << 8
    """主阶段存在多动作族或前向摘要显著分叉"""

    MODE_B_ENTROPY_OR_RISK = 1 << 9
    """策略高熵或低熵悬念局高危防漏检"""


class StanceKind(IntEnum):
    """跨回合战略姿态分类"""

    PUSH_LETHAL = 0
    """本回合强攻冲赛点或斩杀"""

    TEMPO_CONTEST = 1
    """积极抢占战场并施加场面压力"""

    BAIT_THEN_COMMIT = 2
    """先交低费试探骗解，视对手响应再投入核心"""

    HOLD_AND_PROTECT = 3
    """保护核心单位并留费防御，为下回合双占铺路"""

    CONCEDE_SITE_SAVE_RES = 4
    """战略让出当前战场止损，保留手牌与资源"""

    DEFEND_MATCH_POINT = 5
    """赛点防守，阻止对手本回合或下回合坚守致胜"""


class PlanVerb(IntEnum):
    """条件规划浅树通用动作动词"""

    END_PLAN = 0
    """提前结束分支规划"""

    PLAY = 1
    """打出牌或释放法术"""

    MOVE = 2
    """移动单位进出战场或基地"""

    ACTIVATE = 3
    """启动实体异能或传奇技能"""

    REVEAL_FLIP = 4
    """翻开盖伏牌反制"""

    HIDE_SET = 5
    """盖伏隐藏牌布设陷阱"""

    PASS_BAIT = 6
    """让过试探或保留优先权"""

    HOLD_DEFEND = 7
    """停止投入并留费转守"""


#: 全仓唯一的 `feat4` 底层动词 → `PlanVerb` 映射表（仅 `1=Pass` 允许映射为 `PlanVerb.PASS_BAIT`）。
WIRE_VERB_TO_PLAN_VERB: dict[int, PlanVerb] = {
    0: PlanVerb.END_PLAN,
    1: PlanVerb.PASS_BAIT,
    2: PlanVerb.HOLD_DEFEND,
    5: PlanVerb.PLAY,
    6: PlanVerb.PLAY,
    7: PlanVerb.PLAY,
    8: PlanVerb.HIDE_SET,
    9: PlanVerb.REVEAL_FLIP,
    10: PlanVerb.MOVE,
    11: PlanVerb.MOVE,
    12: PlanVerb.MOVE,
    13: PlanVerb.ACTIVATE,
    15: PlanVerb.ACTIVATE,
    16: PlanVerb.ACTIVATE,
    17: PlanVerb.ACTIVATE,
}


def map_wire_verb_to_plan_verb(wire_verb: int) -> PlanVerb | None:
    """将 `feat4` 底层规范动词编号映射为条件浅树 `PlanVerb`（未映射动词返回 `None`，绝不回退 `PASS_BAIT`）

    Args:
        wire_verb: `feat4` 规范路径底层动词编号（仅 `1` 允许映射为 `PlanVerb.PASS_BAIT`）。

    Returns:
        对应的 `PlanVerb` 枚举成员；未在规划词表中的动词（如 `ResourceTap=18`、`AcceptOrPay=3`、
        `DeclineOrSkip=4`、`ResourceRecycle=19` 等）严格返回 `None`。
    """
    return WIRE_VERB_TO_PLAN_VERB.get(int(wire_verb))


def _coerce_i64_array(raw: Any) -> np.ndarray:
    """将张量、NumPy 数组或含 `None` 占位的嵌套序列安全转为 `int64` 数组（`None` 记 `-1`）"""
    if isinstance(raw, Tensor):
        return raw.detach().cpu().numpy().astype(np.int64, copy=False)
    if isinstance(raw, np.ndarray) and raw.dtype != object:
        return raw.astype(np.int64, copy=False)

    def _replace_none(obj: Any) -> Any:
        if obj is None:
            return -1
        if isinstance(obj, (list, tuple)):
            return [_replace_none(x) for x in obj]
        return int(obj)

    return np.asarray(_replace_none(raw), dtype=np.int64)


def count_false_pass_plan_labels(
    wire_verbs: Any,
    plan_verbs: Any,
    plan_step_mask: Any,
) -> int:
    """统计所有已激活监督槽中误标为 `PlanVerb.PASS_BAIT` 但底层动词并非 `Pass(1)` 的槽位数

    Args:
        wire_verbs: 底层 `feat4` 动词编号数组（支持 1D/2D `Tensor`/`ndarray`/嵌套序列，`None` 视为 `-1`）。
        plan_verbs: 对应槽位的规划动词标签数组（同形状）。
        plan_step_mask: 对应槽位的有效监督掩码数组（`> 0.5` 视为参与监督）。

    Returns:
        满足 `plan_step_mask > 0.5`、`plan_verb == PlanVerb.PASS_BAIT` 且 `wire_verb != 1` 的槽位总数。

    Raises:
        ValueError: 三者数组形状不一致。
    """
    w = _coerce_i64_array(wire_verbs)
    p = _coerce_i64_array(plan_verbs)
    m = np.asarray(
        plan_step_mask.detach().cpu().numpy() if isinstance(plan_step_mask, Tensor) else plan_step_mask,
        dtype=np.float32,
    )
    if w.shape != p.shape or w.shape != m.shape:
        raise ValueError(f"shape mismatch: wire_verbs={w.shape}, plan_verbs={p.shape}, plan_step_mask={m.shape}")
    false_pass = (m > 0.5) & (p == int(PlanVerb.PASS_BAIT)) & (w != 1)
    return int(np.count_nonzero(false_pass))


class PlanBranchSlot(IntEnum):
    """条件浅树的四个固定分支槽位"""

    ROOT_STEP = 0
    """当步根意图"""

    IF_OPP_PASS_1 = 1
    """对手不响应时的无干扰主线第一步"""

    IF_OPP_PASS_2 = 2
    """对手不响应时的无干扰主线第二步"""

    IF_OPP_DISRUPTS = 3
    """对手响应或反制时的条件应对步"""


@dataclass(frozen=True)
class GateConfig:
    """双模式纯公开规则与风险门控阈值配置

    Attributes:
        match_point_dist: 触发赛点风险的最大距胜分差。
        opp_open_res_threshold: 判定对手有效留费威胁的最小可用资源数。
        min_action_families: 主阶段触发多动作族思考的最小非资源动作家族数。
        trans_divergence_threshold: 触发前向摘要分叉判定的最小跨候选极差。
        entropy_threshold: 触发高熵思考的策略联合熵下界。
        value_tension_low: 低熵防漏检悬念局公开胜率下界。
        value_tension_high: 低熵防漏检悬念局公开胜率上界。
    """

    match_point_dist: int = 2
    opp_open_res_threshold: int = 2
    min_action_families: int = 3
    trans_divergence_threshold: float = 0.15
    entropy_threshold: float = 0.65
    value_tension_low: float = 0.15
    value_tension_high: float = 0.85


@dataclass(frozen=True)
class CoTConfig:
    """V8.5 结构化思维链超参数配置

    Attributes:
        plan_layers: 条件浅树解码器层数。
        rerank_hidden_dim: 思维链重排适配器隐层宽度。
        value_hidden_dim: 思维链公开价值残差适配器隐层宽度。
        rerank_cap: 重排残差软限幅尺度。
        gate: 关键帧门控阈值配置。
        dropout: 无参数特征 Dropout 概率（默认 `0.0`，不改变任何参数键名）。
        ablation_mode: 消融构型（`full_tree` / `read_rerank` / `read_stance_rerank` / `plain_residual`）。
        use_branch_q_in_rerank: 是否将候选条件化双分支期望估值 `(p_disrupt, v_pass, v_disrupt, Q_branch)`
            显式注入 `CoTRerankAdapter`（外加零初始化 `alpha_q * logit(Q_branch)` 残差）；设为 `False` 时
            分支估值仅作辅助监督损失，供独立 A/B 消融验证。
        cand_branch_top_k: 每帧候选条件化双分支推演的基础 Top-K 策略候选数（外加强制保留合法
            `Pass`、`EndTurn`、`RevealOrFlip` 与交锋/连锁关键响应候选）。
    """

    plan_layers: int = 2
    rerank_hidden_dim: int = 128
    value_hidden_dim: int = 128
    rerank_cap: float = 8.0
    gate: GateConfig = GateConfig()
    dropout: float = 0.0
    ablation_mode: str = "full_tree"
    use_branch_q_in_rerank: bool = True
    cand_branch_top_k: int = 4

    def __post_init__(self) -> None:
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if self.ablation_mode not in ABLATION_MODES:
            raise ValueError(f"unsupported ablation_mode {self.ablation_mode!r}; expected one of {ABLATION_MODES}")
        if self.cand_branch_top_k < 1:
            raise ValueError("cand_branch_top_k must be >= 1")


@dataclass(frozen=True)
class GateDecision:
    """单批次双模式关键帧门控结果

    Attributes:
        active: 各帧是否展开思维链推理 `[B]`。
        mode: 门控模式编号 `[B]`（对应 `GateMode`）。
        reason_mask: 各帧触发原因位掩码 `[B]`（对应 `GateReason`）。
        public_risk_score: 归一化公开局面风险分 `[B]`，范围 `[0, 1]`，供三层算力路由消费。
        global_rows: 按原帧序还原的公开全局头 `[B, 19]`。
        player_rows: 按原帧序还原的双方公开玩家头 `[B, 2, 33]`。
    """

    active: Tensor
    mode: Tensor
    reason_mask: Tensor
    public_risk_score: Tensor
    global_rows: Tensor
    player_rows: Tensor


@dataclass(frozen=True)
class BranchPlanOutput:
    """共享根树形双分支条件浅树解码器的原始预测、分支价值与隐状态输出

    Attributes:
        verb_logits: 4 个分支槽位的 8 类动词 logits `[B, 4, 8]`。
        ptr_logits: 4 个分支槽位的公开实体指针 logits `[B, 4, N + 1]`，末位 `N` 表示无指针。
        pred_verbs: 解码得到的分支动词下标 `[B, 4]`。
        pred_ptrs: 解码得到的分支指针下标 `[B, 4]`（`N` 表示 `NONE`）。
        slot_hidden: 4 个槽位的归一化解码隐状态 `[B, 4, D]`。
        branch_divergence: `IF_OPP_PASS_1` 与 `IF_OPP_DISRUPTS` 之间的条件分叉度 `[B]`，范围 `[0, 1]`。
        v_pass_logit: 对手不响应主线期望价值 logit `[B]`。
        v_disrupt_logit: 对手反制后应对期望价值 logit `[B]`（与 `PASS1/PASS2` 严格零串扰）。
    """

    verb_logits: Tensor
    ptr_logits: Tensor
    pred_verbs: Tensor
    pred_ptrs: Tensor
    slot_hidden: Tensor
    branch_divergence: Tensor
    v_pass_logit: Tensor
    v_disrupt_logit: Tensor


@dataclass(frozen=True)
class CandidateBranchOutput:
    """候选行动条件化的双分支期望估值输出（仅针对筛选出的关键候选子集执行推演）

    Attributes:
        eval_mask: 各候选路径是否纳入本帧关键候选子集 `C(s)` 的布尔掩码 `[K]`。
        p_disrupt_logit: 执行候选 `a` 后对手实际交出反制的条件概率 logit `[K]`。
        p_disrupt: 执行候选 `a` 后对手实际反制概率 `sigmoid(p_disrupt_logit)` `[K]`（未评估位为 `0.0`）。
        v_pass_logit: 候选 `a` 不被反制时的期望公开胜率 logit `[K]`。
        v_disrupt_logit: 候选 `a` 被反制时的期望公开胜率 logit `[K]`（严格零 `PASS1/2` 串扰）。
        q_branch: 显式组合期望估值 `(1 - p_disrupt) * sigmoid(v_pass) + p_disrupt * sigmoid(v_disrupt)` `[K]`
            （未评估位设为中性 `0.5`）。
    """

    eval_mask: Tensor
    p_disrupt_logit: Tensor
    p_disrupt: Tensor
    v_pass_logit: Tensor
    v_disrupt_logit: Tensor
    q_branch: Tensor


@dataclass(frozen=True)
class CoTForwardOutput:
    """V8.5 思维链完整前向输出（兼容策略落地、价值校准与教练复盘）

    Attributes:
        gate: 双模式关键帧门控判定。
        base_world: 底层未修改的公开编码世界。
        base_scores: 底层解码器（含可选 `trans28`）输出的动作评分。
        log_pi_final: 注入思维链残差并重归一化后的最终动作联合对数概率 `[K]`。
        delta_cot: 思维链动作重排残差 `[K]`，非门控帧严格为零。
        v_pub_logit_final: 注入思维链价值残差后的最终公开胜率 logit `[B]`。
        v_cot_delta: 思维链公开价值残差 `[B]`，非门控帧严格为零。
        opp_threat_logits: 10 维对手威胁读牌 logits `[B, 10]`。
        opp_threat_probs: 实际注入规划段的 10 维威胁概率 `[B, 10]`（含反事实覆写值）。
        stance_logits: 6 类跨回合战略姿态 logits `[B, 6]`。
        reserve_logits: 4 档计划留费桶 logits `[B, 4]`。
        plan: 双分支条件浅树解码输出。
        cand_branch: 可选候选条件化双分支期望估值输出（`full_tree` 且传入动作候选时填充）。
    """

    gate: GateDecision
    base_world: EncodedWorld
    base_scores: SequenceScores | None
    log_pi_final: Tensor | None
    delta_cot: Tensor | None
    v_pub_logit_final: Tensor
    v_cot_delta: Tensor
    opp_threat_logits: Tensor
    opp_threat_probs: Tensor
    stance_logits: Tensor
    reserve_logits: Tensor
    plan: BranchPlanOutput
    cand_branch: CandidateBranchOutput | None = None


def extract_frame_headers(batch: WorldBatch) -> tuple[Tensor, Tensor]:
    """从分桶 `WorldBatch` 无损还原按原帧顺序排列的全局头与双方玩家头

    Args:
        batch: 经 `adapt_batch` 校验后的公开批次。

    Returns:
        `(global_rows, player_rows)`，形状分别为 `[B, 19]` 与 `[B, 2, 33]`。
    """
    b, n = batch.valid.shape
    device = batch.valid.device
    game = torch.zeros((b, 19), dtype=torch.long, device=device)
    players = torch.zeros((b, 2, 33), dtype=torch.long, device=device)
    if b == 0 or not batch.groups:
        return game, players
    for group in batch.groups:
        local, original = group.owners.unbind(1)
        page = local // group.valid.size(1)
        frame = original // n
        # 索引 0（GameState 头）在每帧有且仅有第 0 页拥有，确保每帧恰写入一次。
        is_root = (original % n) == 0
        if is_root.any():
            p0 = page[is_root]
            f0 = frame[is_root]
            game.index_copy_(0, f0, group.game.index_select(0, p0))
            players.index_copy_(0, f0, group.players.index_select(0, p0))
    return game, players


def extract_public_read_scalars(global_rows: Tensor, player_rows: Tensor) -> Tensor:
    """提取用于 V8.0 简单公开标量基线的 12 维纯公开数值特征

    Args:
        global_rows: 原帧序公开全局头 `[B, 19]`。
        player_rows: 原帧序公开双方玩家头 `[B, 2, 33]`（0 为己方，1 为对手）。

    Returns:
        归一化的 12 维纯公开特征 `[B, 12]`。
    """
    g = global_rows.float()
    own = player_rows[:, 0].float()
    opp = player_rows[:, 1].float()
    win_target = own[:, _P_WIN_TARGET].clamp_min(1.0)
    is_showdown = ((g[:, _G_SHOWDOWN_SITE] >= 0) | (g[:, _G_WINDOW_TYPE] == 1) | (g[:, _G_WINDOW_TYPE] == 2)).float()
    is_chain = ((g[:, _G_IS_CHAIN_WINDOW] > 0) | (g[:, _G_CHAIN_LEN] > 0) | (g[:, _G_WINDOW_TYPE] == 3)).float()
    return torch.stack(
        (
            (g[:, _G_TURN] / 40.0).clamp(0.0, 2.0),
            (g[:, _G_IS_MY_TURN] > 0).float(),
            is_showdown,
            is_chain,
            (g[:, _G_CHAIN_LEN] / 8.0).clamp(0.0, 2.0),
            (own[:, _P_DIST_TO_WIN] / win_target).clamp(0.0, 1.0),
            (opp[:, _P_DIST_TO_WIN] / win_target).clamp(0.0, 1.0),
            (opp[:, _P_AVAIL_RES] / 12.0).clamp(0.0, 2.0),
            (opp[:, _P_TOTAL_RES] / 12.0).clamp(0.0, 2.0),
            (opp[:, _P_HIDDEN_HAND] / 12.0).clamp(0.0, 2.0),
            (opp[:, _P_CONCEALED] / 4.0).clamp(0.0, 2.0),
            (own[:, _P_AVAIL_RES] / 12.0).clamp(0.0, 2.0),
        ),
        dim=-1,
    )


def _scan_action_signals(
    sequences: PackedPaths,
    frame_offsets: np.ndarray,
    num_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在 CPU 端快速扫描每帧候选路径数、是否含 Pass+响应及非资源动作族数量"""
    symbols = np.asarray(sequences["symbols"])
    path_offsets = _offsets(sequences["offsets"], len(symbols))
    f_offsets = _offsets(frame_offsets, len(path_offsets) - 1, num_frames)
    counts = np.diff(f_offsets)
    has_pass_and_response = np.zeros(num_frames, dtype=np.bool_)
    non_res_families = np.zeros(num_frames, dtype=np.int64)
    # 排除 Stop(0)、Pass(1)、EndTurn(2)、ResourceTap(18)、ResourceRecycle(19)。
    passive_or_res = {0, 1, 2, 18, 19}
    for i in range(num_frames):
        a, b = int(f_offsets[i]), int(f_offsets[i + 1])
        if b - a <= 1:
            continue
        has_pass = False
        has_active_resp = False
        families: set[tuple[int, int, int]] = set()
        for p_idx in range(a, b):
            s0 = int(path_offsets[p_idx])
            s1 = int(path_offsets[p_idx + 1])
            if s0 >= s1:
                continue
            first_kind = int(symbols[s0, 0])
            first_val = int(symbols[s0, 1])
            if first_kind == 0 and first_val == 1:
                has_pass = True
            if first_kind == 0 and 5 <= first_val <= 17:
                has_active_resp = True
            if not (first_kind == 0 and first_val in passive_or_res):
                if s0 + 1 < s1:
                    sec = (int(symbols[s0 + 1, 0]), int(symbols[s0 + 1, 1]))
                else:
                    sec = (0, 0)
                families.add((first_val, sec[0], sec[1]))
        has_pass_and_response[i] = has_pass and has_active_resp
        non_res_families[i] = len(families)
    return counts, has_pass_and_response, non_res_families


def _transition_divergence(
    transition_feat: Tensor | np.ndarray,
    trans_valid: Tensor | np.ndarray,
    frame_offsets: np.ndarray,
    num_frames: int,
    device: torch.device,
) -> Tensor:
    """计算每帧 `trans28.v1` 关键后果维度的跨候选最大极差，衡量单步规则分叉程度"""
    # 聚焦终局、得分、单位数、首次战斗差与控区变化等核心博弈列。
    key_cols = (0, 1, 2, 4, 6, 8, 14, 15, 16, 17, 18)
    feat = torch.as_tensor(transition_feat, dtype=torch.float32, device=device)
    valid = torch.as_tensor(trans_valid, dtype=torch.bool, device=device)
    f_offsets = _offsets(frame_offsets, len(feat), num_frames)
    div = torch.zeros(num_frames, dtype=torch.float32, device=device)
    if feat.ndim != 2 or feat.shape[1] < 19:
        return div
    sub = feat[:, key_cols]
    for i in range(num_frames):
        if not bool(valid[i].item()):
            continue
        a, b = int(f_offsets[i]), int(f_offsets[i + 1])
        if b - a >= 2:
            seg = sub[a:b]
            div[i] = (seg.max(dim=0).values - seg.min(dim=0).values).max()
    return div


class CriticalFrameGate(nn.Module):
    """双模式纯公开规则与风险门控（覆盖交锋响应 Mode A 与高危主阶段 Mode B）

    100% 仅读取公开世界张量、枚举路径与公开过渡摘要，输出门控开关、模式、原因位掩码
    与归一化风险分，直接预留对接搜索侧三层算力路由。

    Args:
        config: 门控阈值配置。
    """

    def __init__(self, config: GateConfig | None = None):
        super().__init__()
        self.config = config or GateConfig()

    @torch.no_grad()
    def forward(
        self,
        batch: WorldBatch,
        *,
        sequences: PackedPaths | None = None,
        frame_offsets: np.ndarray | None = None,
        transition_feat: Tensor | np.ndarray | None = None,
        trans_valid: Tensor | np.ndarray | None = None,
        policy_entropy: Tensor | None = None,
        v_pub_prob: Tensor | None = None,
        force_active: bool = False,
    ) -> GateDecision:
        """批量计算各帧是否触发 V8.5 思维链及详细触发原因位掩码

        Args:
            batch: 公开世界批次。
            sequences: 可选规范候选路径 CSR，用于判定强迫单步、含 Pass 响应与动作族数。
            frame_offsets: 可选帧到路径偏移 `[B + 1]`。
            transition_feat: 可选 `trans28.v1` 特征 `[K, 28]`。
            trans_valid: 可选 `trans28.v1` 有效掩码 `[B]`。
            policy_entropy: 可选基础策略联合熵 `[B]`。
            v_pub_prob: 可选基础公开胜率 `[B]`，用于低熵悬念局防漏检。
            force_active: 诊断或反事实测试时强制对全部非空帧开启门控。

        Returns:
            包含开关、模式、原因位掩码、风险分与还原头节点的 `GateDecision`。
        """
        global_rows, player_rows = extract_frame_headers(batch)
        b = global_rows.size(0)
        device = global_rows.device
        cfg = self.config

        if b == 0:
            empty_bool = torch.empty(0, dtype=torch.bool, device=device)
            empty_long = torch.empty(0, dtype=torch.long, device=device)
            empty_float = torch.empty(0, dtype=torch.float32, device=device)
            return GateDecision(empty_bool, empty_long, empty_long, empty_float, global_rows, player_rows)

        window = global_rows[:, _G_WINDOW_TYPE]
        phase = global_rows[:, _G_PHASE_ID]
        turn = global_rows[:, _G_TURN]
        is_my_turn = global_rows[:, _G_IS_MY_TURN] > 0
        has_priority = global_rows[:, _G_HAS_PRIORITY] > 0
        chain_len = global_rows[:, _G_CHAIN_LEN]
        is_chain_flag = global_rows[:, _G_IS_CHAIN_WINDOW] > 0
        showdown_site = global_rows[:, _G_SHOWDOWN_SITE]

        own = player_rows[:, 0]
        opp = player_rows[:, 1]
        has_score_track = own[:, _P_WIN_TARGET] > 0
        min_dist = torch.minimum(own[:, _P_DIST_TO_WIN], opp[:, _P_DIST_TO_WIN])
        is_match_point = has_score_track & (min_dist <= cfg.match_point_dist)
        opp_avail = opp[:, _P_AVAIL_RES]
        opp_hidden_hand = opp[:, _P_HIDDEN_HAND]
        own_concealed = own[:, _P_CONCEALED]
        opp_concealed = opp[:, _P_CONCEALED]
        any_concealed = (own_concealed > 0) | (opp_concealed > 0)

        is_showdown_win = (window == 1) | (window == 2) | (showdown_site >= 0)
        is_chain_win = (window == 3) | is_chain_flag | (chain_len > 0)
        is_mode_a_window = is_showdown_win | is_chain_win
        # 排除 turn == 0 且非主阶段的起手调度帧。
        is_mulligan = (turn == 0) & (phase == 0) & (~is_my_turn)
        is_mode_b_window = (~is_mode_a_window) & (~is_mulligan) & (window == 0) & ((phase == 5) | is_my_turn)

        non_forced = torch.ones(b, dtype=torch.bool, device=device)
        has_pass_resp = torch.zeros(b, dtype=torch.bool, device=device)
        multi_family = torch.zeros(b, dtype=torch.bool, device=device)
        has_action_info = sequences is not None and frame_offsets is not None
        if has_action_info:
            assert sequences is not None and frame_offsets is not None
            counts, pass_resp_np, fam_np = _scan_action_signals(sequences, frame_offsets, b)
            non_forced = torch.as_tensor(counts >= 2, dtype=torch.bool, device=device)
            has_pass_resp = torch.as_tensor(pass_resp_np, dtype=torch.bool, device=device)
            multi_family = torch.as_tensor(fam_np >= cfg.min_action_families, dtype=torch.bool, device=device)

        trans_div_flag = torch.zeros(b, dtype=torch.bool, device=device)
        if transition_feat is not None and trans_valid is not None and frame_offsets is not None:
            div = _transition_divergence(transition_feat, trans_valid, frame_offsets, b, device)
            trans_div_flag = div >= cfg.trans_divergence_threshold

        # Mode A（交锋/连锁窗口全覆盖：含 Pass+响应、盖伏牌、赛点，或无路径信息且持优先权）。
        mode_a_trigger = (
            is_mode_a_window
            & non_forced
            & (has_pass_resp | any_concealed | is_match_point | ((not has_action_info) & has_priority))
        )

        # Mode B（主动主阶段风险触发：赛点 / 对手留费暗手 / 对手盖伏 / 多族或分叉 / 高熵或低熵悬念局）。
        opp_open_res_hand = (opp_avail >= cfg.opp_open_res_threshold) & (opp_hidden_hand >= 1)
        opp_has_concealed = opp_concealed >= 1
        multi_or_div = multi_family | trans_div_flag

        high_entropy = (
            torch.as_tensor(policy_entropy, dtype=torch.float32, device=device) >= cfg.entropy_threshold
            if policy_entropy is not None
            else torch.zeros(b, dtype=torch.bool, device=device)
        )
        tense_low_entropy_risk = torch.zeros(b, dtype=torch.bool, device=device)
        if v_pub_prob is not None:
            vp = torch.as_tensor(v_pub_prob, dtype=torch.float32, device=device)
            tense = (vp >= cfg.value_tension_low) & (vp <= cfg.value_tension_high)
            tense_low_entropy_risk = tense & (opp_avail >= 1) & (opp_hidden_hand >= 1)
        entropy_or_risk = high_entropy | tense_low_entropy_risk

        mode_b_trigger = (
            is_mode_b_window
            & non_forced
            & (is_match_point | opp_open_res_hand | opp_has_concealed | multi_or_div | entropy_or_risk)
        )

        reason = torch.zeros(b, dtype=torch.long, device=device)
        reason |= torch.where(mode_a_trigger, int(GateReason.MODE_A_SHOWDOWN_CHAIN), 0)
        reason |= torch.where(mode_a_trigger & has_pass_resp, int(GateReason.MODE_A_HAS_RESPONSE_WITH_PASS), 0)
        reason |= torch.where(mode_a_trigger & any_concealed, int(GateReason.MODE_A_CONCEALED_PRESENT), 0)
        reason |= torch.where(mode_a_trigger & is_match_point, int(GateReason.MODE_A_MATCH_POINT), 0)

        reason |= torch.where(mode_b_trigger, int(GateReason.MODE_B_MAIN_PHASE), 0)
        reason |= torch.where(mode_b_trigger & is_match_point, int(GateReason.MODE_B_MATCH_POINT), 0)
        reason |= torch.where(mode_b_trigger & opp_open_res_hand, int(GateReason.MODE_B_OPP_OPEN_RES_HAND), 0)
        reason |= torch.where(mode_b_trigger & opp_has_concealed, int(GateReason.MODE_B_OPP_CONCEALED), 0)
        reason |= torch.where(mode_b_trigger & multi_or_div, int(GateReason.MODE_B_MULTI_FAMILY_OR_TRANS_DIV), 0)
        reason |= torch.where(mode_b_trigger & entropy_or_risk, int(GateReason.MODE_B_ENTROPY_OR_RISK), 0)

        mode = torch.full((b,), int(GateMode.SKIP), dtype=torch.long, device=device)
        mode = torch.where(mode_b_trigger, int(GateMode.MODE_B_MAIN), mode)
        mode = torch.where(mode_a_trigger, int(GateMode.MODE_A_SHOWDOWN_CHAIN), mode)
        active = mode != int(GateMode.SKIP)

        if force_active:
            active = torch.ones(b, dtype=torch.bool, device=device)
            fallback_mode = torch.where(
                is_mode_a_window,
                int(GateMode.MODE_A_SHOWDOWN_CHAIN),
                int(GateMode.MODE_B_MAIN),
            )
            mode = torch.where(mode == int(GateMode.SKIP), fallback_mode, mode)

        # 归一化公开局面风险分，供搜索预算路由使用。
        risk = (
            0.30 * is_mode_a_window.float()
            + 0.25 * is_match_point.float()
            + 0.20 * opp_open_res_hand.float()
            + 0.15 * opp_has_concealed.float()
            + 0.10 * (multi_or_div | entropy_or_risk).float()
        ).clamp(0.0, 1.0)
        return GateDecision(active, mode, reason, risk, global_rows, player_rows)


class DiscreteWindowResidual(nn.Module):
    """Tier 1 零 ABI 离散窗口残差补盲模块

    将 `window_type(12)`、`phase_id(8)` 及交锋/连锁布尔标志嵌入为离散向量，
    通过末层严格全零初始化的线性层叠加到 `[GAME_STATE]` 节点上，缓解
    `embeddings.py` 将离散枚举当作连续实数 `log1p` 压缩的辨识损失。

    Args:
        d_model: 世界表征通道宽度。
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.window_emb = nn.Embedding(_NUM_WINDOW_TYPES, d_model)
        self.phase_emb = nn.Embedding(_NUM_PHASE_IDS, d_model)
        self.showdown_emb = nn.Embedding(2, d_model)
        self.chain_emb = nn.Embedding(2, d_model)
        self.norm = _SafeRMSNorm(d_model, eps=1e-6)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.window_emb.weight, std=0.02)
        nn.init.normal_(self.phase_emb.weight, std=0.02)
        nn.init.normal_(self.showdown_emb.weight, std=0.02)
        nn.init.normal_(self.chain_emb.weight, std=0.02)
        nn.init.zeros_(self.proj.weight)

    def forward(self, h: Tensor, global_rows: Tensor) -> Tensor:
        """向全局头节点 `[GAME_STATE]` 注入零初始化离散窗口残差

        Args:
            h: 编码器输出的公开世界表征 `[B, N, D]`。
            global_rows: 按帧对齐的公开全局头 `[B, 19]`。

        Returns:
            仅更新索引 0 槽位后的公开表征 `[B, N, D]`，第 0 步与输入逐位相等。
        """
        if h.size(0) == 0 or h.size(1) == 0:
            return h
        win = global_rows[:, _G_WINDOW_TYPE].clamp(0, _NUM_WINDOW_TYPES - 1)
        phase = global_rows[:, _G_PHASE_ID].clamp(0, _NUM_PHASE_IDS - 1)
        is_sd = ((global_rows[:, _G_SHOWDOWN_SITE] >= 0) | (win == 1) | (win == 2)).long()
        is_ch = ((global_rows[:, _G_IS_CHAIN_WINDOW] > 0) | (global_rows[:, _G_CHAIN_LEN] > 0) | (win == 3)).long()
        raw = self.window_emb(win) + self.phase_emb(phase) + self.showdown_emb(is_sd) + self.chain_emb(is_ch)
        delta = self.proj(self.norm(raw)).to(h.dtype)
        # 避免原位修改影响上游计算图，仅拼接首槽残差。
        first = h[:, :1] + delta.unsqueeze(1)
        return torch.cat((first, h[:, 1:]), dim=1)


class OppReadHead(nn.Module):
    """10 维零 `.synergy.bin` 对手威胁与跨回合意图读牌头

    仅读取公开 `EncodedWorld` 的三全局头及实体/历史多头注意力池化，输出 10 维独立伯努利
    威胁 logits、公开上下文向量与供规划段消费的读牌嵌入。

    Args:
        config: 与主网一致的 `V4ModelConfig`。
        num_threats: 威胁读牌维度，默认 10 维。
    """

    def __init__(
        self,
        config: V4ModelConfig,
        num_threats: int = NUM_OPP_THREAT_DIMS,
        *,
        dropout: float = 0.0,
    ):
        super().__init__()
        d = config.d_model
        self.d_model = d
        self.nhead = config.nhead
        self.num_threats = num_threats
        # 双查询池化：分别聚合场面/资源态势与历史/交锋线索。
        self.queries = nn.Parameter(torch.randn(1, config.nhead, 2, d // config.nhead) * 0.08)
        self.in_norm = _SafeRMSNorm(5 * d, eps=1e-6)
        self.ctx_proj = nn.Sequential(
            nn.Linear(5 * d, d, bias=False),
            _SafeRMSNorm(d, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(d, num_threats)
        self.prob_embed = nn.Sequential(
            nn.Linear(num_threats, d),
            nn.SiLU(),
            nn.Linear(d, d, bias=False),
            _SafeRMSNorm(d, eps=1e-6),
        )

    def forward(self, h: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        """由公开世界表征预测 10 维对手威胁 logits 并输出读牌上下文

        Args:
            h: 公开世界表征 `[B, N, D]`。
            valid: 有效节点掩码 `[B, N]`。

        Returns:
            `(threat_logits [B, 10], read_ctx [B, D])`。
        """
        b, n, d = h.shape
        kv = h.view(b, n, self.nhead, d // self.nhead).transpose(1, 2)
        q = self.queries.to(h.dtype).expand(b, -1, -1, -1)
        pooled = F.scaled_dot_product_attention(q, kv, kv, attn_mask=valid[:, None, None, :])
        # [B, H, 2, d_h] -> [B, 2 * D]
        pooled_flat = pooled.transpose(1, 2).reshape(b, 2 * d)
        heads = h[:, :3].reshape(b, 3 * d)
        fused = self.in_norm(torch.cat((heads, pooled_flat), dim=-1))
        ctx = self.ctx_proj(fused)
        logits = self.out(ctx).float()
        return logits, ctx

    def embed_probs(self, probs: Tensor) -> Tensor:
        """将 10 维威胁概率（自预测或反事实覆写）映射为规划条件嵌入

        Args:
            probs: 威胁概率向量 `[B, 10]`，取值在 `[0, 1]`。

        Returns:
            读牌条件嵌入 `[B, D]`。
        """
        return self.prob_embed(probs.to(self.prob_embed[0].weight.dtype))


class StanceBudgetHead(nn.Module):
    """跨回合战略姿态（6 类）与资源保留桶（4 档）预测头

    Args:
        d_model: 模型隐藏宽度。
        num_stances: 战略姿态类别数，默认 6。
        num_reserve_buckets: 计划留费档位数，默认 4。
    """

    def __init__(
        self,
        d_model: int,
        num_stances: int = len(StanceKind),
        num_reserve_buckets: int = NUM_RESERVE_BUCKETS,
        *,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_stances = num_stances
        self.num_reserve_buckets = num_reserve_buckets
        self.in_norm = _SafeRMSNorm(3 * d_model, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(3 * d_model, d_model, bias=False),
            _SafeRMSNorm(d_model, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.stance_out = nn.Linear(d_model, num_stances)
        self.reserve_out = nn.Linear(d_model, num_reserve_buckets)
        self.stance_emb = nn.Embedding(num_stances, d_model)
        self.reserve_emb = nn.Embedding(num_reserve_buckets, d_model)
        self.out_norm = _SafeRMSNorm(d_model, eps=1e-6)

    def forward(
        self,
        read_ctx: Tensor,
        opp_read_emb: Tensor,
        mode_emb: Tensor,
        *,
        teacher_stance: Tensor | None = None,
        teacher_reserve: Tensor | None = None,
        teacher_forcing_prob: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """预测战略姿态与留费桶，并输出条件嵌入供分支规划段消费

        Args:
            read_ctx: 公开读牌上下文 `[B, D]`。
            opp_read_emb: 10 维威胁概率嵌入 `[B, D]`。
            mode_emb: 门控模式嵌入 `[B, D]`。
            teacher_stance: 可选训练期姿态真值 `[B]`。
            teacher_reserve: 可选训练期留费桶真值 `[B]`。
            teacher_forcing_prob: Scheduled Sampling 教师强制概率。

        Returns:
            `(stance_logits [B, 6], reserve_logits [B, 4], stance_cond_emb [B, D])`。
        """
        x = self.mlp(
            self.in_norm(torch.cat((read_ctx, opp_read_emb.to(read_ctx.dtype), mode_emb.to(read_ctx.dtype)), -1))
        )
        stance_logits = self.stance_out(x).float()
        reserve_logits = self.reserve_out(x).float()

        stance_probs = F.softmax(stance_logits, dim=-1).to(self.stance_emb.weight.dtype)
        reserve_probs = F.softmax(reserve_logits, dim=-1).to(self.reserve_emb.weight.dtype)
        soft_s = stance_probs @ self.stance_emb.weight
        soft_r = reserve_probs @ self.reserve_emb.weight

        if teacher_stance is not None and teacher_forcing_prob > 0.0:
            use_tf = torch.rand(read_ctx.size(0), device=read_ctx.device) < teacher_forcing_prob
            tf_s = self.stance_emb(teacher_stance.clamp(0, self.num_stances - 1))
            soft_s = torch.where(use_tf.unsqueeze(-1), tf_s, soft_s)
        if teacher_reserve is not None and teacher_forcing_prob > 0.0:
            use_tf = torch.rand(read_ctx.size(0), device=read_ctx.device) < teacher_forcing_prob
            tf_r = self.reserve_emb(teacher_reserve.clamp(0, self.num_reserve_buckets - 1))
            soft_r = torch.where(use_tf.unsqueeze(-1), tf_r, soft_r)

        cond = self.out_norm(soft_s + soft_r)
        return stance_logits, reserve_logits, cond


class _TreeDecoderLayer(nn.Module):
    """支持显式 4x4 树形自注意力掩码与分支 KV-cache 复制的解码层"""

    def __init__(self, config: V4ModelConfig):
        super().__init__()
        d = config.d_model
        self.heads = config.nhead
        self.self_norm = _SafeRMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.self_out = nn.Linear(d, d, bias=False)
        self.cross_norm = _SafeRMSNorm(d)
        self.query = nn.Linear(d, d, bias=False)
        self.memory_kv = nn.Linear(d, 2 * d, bias=False)
        self.cross_out = nn.Linear(d, d, bias=False)
        self.ff_norm = _SafeRMSNorm(d)
        self.gate_up = nn.Linear(d, 2 * d, bias=False)
        self.down = nn.Linear(d, d, bias=False)

    def split_heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def memory(self, h: Tensor) -> tuple[Tensor, Tensor]:
        k, v = self.memory_kv(h).chunk(2, -1)
        return self.split_heads(k), self.split_heads(v)

    def forward(
        self,
        x: Tensor,
        memory: tuple[Tensor, Tensor],
        key_mask: Tensor,
        self_mask: Tensor | None,
        past: tuple[Tensor, Tensor] | None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        q, k, v = (self.split_heads(z) for z in self.qkv(self.self_norm(x)).chunk(3, -1))
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        if self_mask is not None:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=self_mask, is_causal=False)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.self_out(a.transpose(1, 2).flatten(2))
        q_cross = self.split_heads(self.query(self.cross_norm(x)))
        mk, mv = memory
        a_cross = F.scaled_dot_product_attention(q_cross, mk, mv, attn_mask=key_mask)
        x = x + self.cross_out(a_cross.transpose(1, 2).flatten(2))
        gate, up = self.gate_up(self.ff_norm(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up), (k, v)


class BranchPlanDecoder(nn.Module):
    """2 层共享根树形双分支条件浅树解码器（`ROOT_STEP` -> `{IF_OPP_PASS(2), IF_OPP_DISRUPTS(1)}`）

    严格采用共享根节点树形拓扑，彻底杜绝反制分支被未发生的让过分支串扰：
    - 槽 0 `ROOT_STEP`：仅 attend `[0]`；
    - 槽 1 `IF_OPP_PASS_1`：前序输入 `root_tok`，attend `[0, 1]`；
    - 槽 2 `IF_OPP_PASS_2`：前序输入 `pass1_tok`，attend `[0, 1, 2]`；
    - 槽 3 `IF_OPP_DISRUPTS`：前序输入 `root_tok`（绝不接 `pass2_tok`），仅 attend `[0, 3]`（绝不 attend `[1, 2]`）。

    同时内置独立双分支价值头 `v_pass_head` 与 `v_disrupt_head`，分别估计对手让过主线与
    对手反制后应对路线的期望公开胜率 logit。

    Args:
        config: 主网容量配置。
        num_layers: 解码层数，默认 2 层。
    """

    def __init__(self, config: V4ModelConfig, num_layers: int = 2):
        super().__init__()
        d = config.d_model
        self.d_model = d
        self.scale = d**-0.5
        self.layers = nn.ModuleList(_TreeDecoderLayer(config) for _ in range(num_layers))
        self.slot_emb = nn.Embedding(PLAN_SLOTS, d)
        self.verb_emb = nn.Embedding(len(PlanVerb), d)
        self.none_ptr = nn.Parameter(torch.randn(d) * 0.02)
        self.step_norm = _SafeRMSNorm(d, eps=1e-6)
        self.out_norm = _SafeRMSNorm(d, eps=1e-6)
        self.verb_head = nn.Linear(d, len(PlanVerb))
        self.ptr_query = nn.Linear(d, d, bias=False)
        self.v_pass_head = nn.Linear(d, 1)
        self.v_disrupt_head = nn.Linear(d, 1)
        self.register_buffer(
            "tree_mask",
            torch.tensor(_TREE_SELF_MASK, dtype=torch.bool).view(1, 1, PLAN_SLOTS, PLAN_SLOTS),
            persistent=False,
        )

    def _gather_ptr(self, h: Tensor, ptrs: Tensor) -> Tensor:
        """按指针下标收集公开实体表征，越界末位 `N` 映射至可学习 `none_ptr`"""
        b, n, d = h.shape
        none_tok = self.none_ptr.to(h.dtype).view(1, 1, d).expand(b, 1, d)
        extended = torch.cat((h, none_tok), dim=1)
        idx = ptrs.clamp(0, n).unsqueeze(-1).expand(-1, -1, d)
        return extended.gather(1, idx)

    def _predict_heads(self, z: Tensor, h: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        b, n, d = h.shape
        verbs = self.verb_head(z).float()
        q = self.ptr_query(z * self.scale)
        none_tok = self.none_ptr.to(h.dtype).view(1, 1, d).expand(b, 1, d)
        keys = torch.cat((h, none_tok), dim=1).to(q.dtype)
        ptrs = torch.bmm(q, keys.transpose(1, 2)).float()
        ptr_valid = torch.cat((valid, torch.ones((b, 1), dtype=torch.bool, device=valid.device)), dim=1)
        ptrs = ptrs.masked_fill(~ptr_valid[:, None, :], -torch.inf)
        return verbs, ptrs

    def _predict_branch_values(self, z_all: Tensor) -> tuple[Tensor, Tensor]:
        """从各自独立分支隐状态预测 `v_pass_logit` 与 `v_disrupt_logit`（两者互不串扰）"""
        z_pass = 0.5 * (z_all[:, int(PlanBranchSlot.IF_OPP_PASS_1)] + z_all[:, int(PlanBranchSlot.IF_OPP_PASS_2)])
        z_disrupt = z_all[:, int(PlanBranchSlot.IF_OPP_DISRUPTS)]
        v_pass = self.v_pass_head(z_pass.to(self.v_pass_head.weight.dtype)).squeeze(-1).float()
        v_disrupt = self.v_disrupt_head(z_disrupt.to(self.v_disrupt_head.weight.dtype)).squeeze(-1).float()
        return v_pass, v_disrupt

    @staticmethod
    def _divergence(verb_logits: Tensor, ptr_logits: Tensor) -> Tensor:
        """计算 `IF_OPP_PASS_1`（槽 1）与 `IF_OPP_DISRUPTS`（槽 3）的总变差条件分叉度"""
        p_v_pass = F.softmax(verb_logits[:, int(PlanBranchSlot.IF_OPP_PASS_1)], dim=-1)
        p_v_disr = F.softmax(verb_logits[:, int(PlanBranchSlot.IF_OPP_DISRUPTS)], dim=-1)
        tv_verb = 0.5 * (p_v_pass - p_v_disr).abs().sum(dim=-1)
        p_p_pass = F.softmax(ptr_logits[:, int(PlanBranchSlot.IF_OPP_PASS_1)], dim=-1)
        p_p_disr = F.softmax(ptr_logits[:, int(PlanBranchSlot.IF_OPP_DISRUPTS)], dim=-1)
        tv_ptr = 0.5 * (p_p_pass - p_p_disr).abs().sum(dim=-1)
        return (0.6 * tv_verb + 0.4 * tv_ptr).clamp(0.0, 1.0)

    def _run_step(
        self,
        step_embed: Tensor,
        cond: Tensor,
        slot_id: Tensor,
        memory: list[tuple[Tensor, Tensor]],
        key_mask: Tensor,
        past: list[tuple[Tensor, Tensor]] | None,
    ) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
        """执行单槽增量树形前向并返回归一化隐状态与更新后的 KV-cache"""
        slot_vec = self.slot_emb(slot_id).view(1, 1, self.d_model).to(step_embed.dtype)
        x = self.step_norm(step_embed + cond.unsqueeze(1) + slot_vec)
        next_past: list[tuple[Tensor, Tensor]] = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, memory[i], key_mask, None, None if past is None else past[i])
            next_past.append(kv)
        return self.out_norm(x), next_past

    def forward(
        self,
        h: Tensor,
        valid: Tensor,
        cond_emb: Tensor,
        *,
        teacher_verbs: Tensor | None = None,
        teacher_ptrs: Tensor | None = None,
        teacher_forcing_prob: float = 0.0,
    ) -> BranchPlanOutput:
        """执行共享根树形双分支并行教师强制或增量 KV-cache 拷贝解码

        Args:
            h: 公开世界表征 `[B, N, D]`。
            valid: 有效节点掩码 `[B, N]`。
            cond_emb: 由读牌、姿态、留费与模式融合而成的条件向量 `[B, D]`。
            teacher_verbs: 可选训练期规划动词真值 `[B, 4]`。
            teacher_ptrs: 可选训练期规划指针真值 `[B, 4]`（`-1` 或 `N` 均解释为 `NONE`）。
            teacher_forcing_prob: Scheduled Sampling 教师强制概率，设为 `1.0` 时走 4x4 树掩码并行快路径。

        Returns:
            含 4 槽动词/指针 logits、独立双分支价值头与条件分叉度的 `BranchPlanOutput`。
        """
        b, n, _ = h.shape
        device = h.device
        slot_ids = torch.arange(PLAN_SLOTS, device=device)
        memory = [layer.memory(h) for layer in self.layers]
        key_mask = valid[:, None, None, :]
        cond = cond_emb.to(h.dtype)

        use_full_tf = teacher_verbs is not None and teacher_ptrs is not None and teacher_forcing_prob >= 1.0
        if use_full_tf:
            assert teacher_verbs is not None and teacher_ptrs is not None
            # 树形父节点映射：slot 0 <- zeros, slot 1 <- root(0), slot 2 <- pass1(1), slot 3 <- root(0)。
            root_v = teacher_verbs[:, int(PlanBranchSlot.ROOT_STEP)].clamp(0, len(PlanVerb) - 1)
            pass1_v = teacher_verbs[:, int(PlanBranchSlot.IF_OPP_PASS_1)].clamp(0, len(PlanVerb) - 1)
            raw_root_p = teacher_ptrs[:, int(PlanBranchSlot.ROOT_STEP)]
            raw_pass1_p = teacher_ptrs[:, int(PlanBranchSlot.IF_OPP_PASS_1)]
            root_p = torch.where(raw_root_p < 0, n, raw_root_p.clamp(0, n))
            pass1_p = torch.where(raw_pass1_p < 0, n, raw_pass1_p.clamp(0, n))

            root_tok = (self.verb_emb(root_v) + self._gather_ptr(h, root_p.unsqueeze(1)).squeeze(1)).unsqueeze(1)
            pass1_tok = (self.verb_emb(pass1_v) + self._gather_ptr(h, pass1_p.unsqueeze(1)).squeeze(1)).unsqueeze(1)
            zeros_first = torch.zeros((b, 1, self.d_model), dtype=h.dtype, device=device)

            prev_seq = torch.cat((zeros_first, root_tok, pass1_tok, root_tok), dim=1)
            seq = self.step_norm(prev_seq + cond.unsqueeze(1) + self.slot_emb(slot_ids).unsqueeze(0).to(h.dtype))
            tree_mask = self.tree_mask.to(device=device)
            x = seq
            for i, layer in enumerate(self.layers):
                x, _ = layer(x, memory[i], key_mask, tree_mask, None)
            z = self.out_norm(x)
            verb_logits, ptr_logits = self._predict_heads(z, h, valid)
            v_pass, v_disrupt = self._predict_branch_values(z)
            pred_verbs = verb_logits.argmax(dim=-1)
            pred_ptrs = ptr_logits.argmax(dim=-1)
            div = self._divergence(verb_logits, ptr_logits)
            return BranchPlanOutput(verb_logits, ptr_logits, pred_verbs, pred_ptrs, z, div, v_pass, v_disrupt)

        # 增量树形解码（推理与 0 < p < 1 的 Scheduled Sampling）：
        # 在 ROOT_STEP 结束后冻结并拷贝 `root_past` KV-cache 与 `root_embed`，供 PASS 与 DISRUPT 两条分支独立共享。
        def _select_token_embed(step_idx: int, v_pred: Tensor, p_pred: Tensor) -> Tensor:
            feed_v = v_pred
            feed_p = p_pred
            if teacher_verbs is not None and teacher_ptrs is not None and teacher_forcing_prob > 0.0:
                use_tf = torch.rand(b, device=device) < teacher_forcing_prob
                tf_v = teacher_verbs[:, step_idx].clamp(0, len(PlanVerb) - 1)
                raw_p = teacher_ptrs[:, step_idx]
                tf_p = torch.where(raw_p < 0, n, raw_p.clamp(0, n))
                feed_v = torch.where(use_tf, tf_v, feed_v)
                feed_p = torch.where(use_tf, tf_p, feed_p)
            return (self.verb_emb(feed_v) + self._gather_ptr(h, feed_p.unsqueeze(1)).squeeze(1)).unsqueeze(1)

        zeros_first = torch.zeros((b, 1, self.d_model), dtype=h.dtype, device=device)
        z0, root_past = self._run_step(zeros_first, cond, slot_ids[0], memory, key_mask, None)
        v0_l, p0_l = self._predict_heads(z0, h, valid)
        v0_p, p0_p = v0_l[:, 0].argmax(dim=-1), p0_l[:, 0].argmax(dim=-1)
        root_embed = _select_token_embed(int(PlanBranchSlot.ROOT_STEP), v0_p, p0_p)

        # 分支 A（对手不响应主线）：[0] -> [0, 1] -> [0, 1, 2]。
        root_past_for_pass = [(k.clone(), v.clone()) for k, v in root_past]
        z1, pass1_past = self._run_step(root_embed, cond, slot_ids[1], memory, key_mask, root_past_for_pass)
        v1_l, p1_l = self._predict_heads(z1, h, valid)
        v1_p, p1_p = v1_l[:, 0].argmax(dim=-1), p1_l[:, 0].argmax(dim=-1)
        pass1_embed = _select_token_embed(int(PlanBranchSlot.IF_OPP_PASS_1), v1_p, p1_p)

        z2, _ = self._run_step(pass1_embed, cond, slot_ids[2], memory, key_mask, pass1_past)
        v2_l, p2_l = self._predict_heads(z2, h, valid)
        v2_p, p2_p = v2_l[:, 0].argmax(dim=-1), p2_l[:, 0].argmax(dim=-1)

        # 分支 B（对手反制应对线）：严格从 `root_past` + `root_embed` 分叉，绝不接触 `z1/z2` 与 `pass1_past`！
        root_past_for_disrupt = [(k.clone(), v.clone()) for k, v in root_past]
        z3, _ = self._run_step(root_embed, cond, slot_ids[3], memory, key_mask, root_past_for_disrupt)
        v3_l, p3_l = self._predict_heads(z3, h, valid)
        v3_p, p3_p = v3_l[:, 0].argmax(dim=-1), p3_l[:, 0].argmax(dim=-1)

        z_all = torch.cat((z0, z1, z2, z3), dim=1)
        verb_logits = torch.cat((v0_l, v1_l, v2_l, v3_l), dim=1)
        ptr_logits = torch.cat((p0_l, p1_l, p2_l, p3_l), dim=1)
        pred_verbs = torch.stack((v0_p, v1_p, v2_p, v3_p), dim=1)
        pred_ptrs = torch.stack((p0_p, p1_p, p2_p, p3_p), dim=1)
        v_pass, v_disrupt = self._predict_branch_values(z_all)
        div = self._divergence(verb_logits, ptr_logits)
        return BranchPlanOutput(verb_logits, ptr_logits, pred_verbs, pred_ptrs, z_all, div, v_pass, v_disrupt)


def select_key_candidates(
    base_log_pi: Tensor,
    sequences: PackedPaths,
    frame_offsets: np.ndarray,
    num_frames: int,
    *,
    is_showdown_or_chain: Tensor | np.ndarray | None = None,
    top_k: int = 4,
) -> Tensor:
    """按纯公开信息为每帧筛选候选条件化双分支推演的关键候选子集 `C(s)`

    每帧保留策略 `Top-K`（默认 Top-4）候选，并强制并入当前帧所有合法的 `Pass`、`EndTurn`、
    `RevealOrFlip` 以及交锋/连锁窗口内的前 2 个关键 `Reaction/Play/Activate` 响应候选，
    防止底座策略低估克制让过或关键反制动作。

    Args:
        base_log_pi: 底座策略候选对数概率 `[K]`。
        sequences: 合法完整规范路径 CSR。
        frame_offsets: 帧到路径偏移 `[B + 1]`。
        num_frames: 批内帧数 `B`。
        is_showdown_or_chain: 可选交锋或连锁窗口布尔标志 `[B]`。
        top_k: 底座策略 Top-K 保留数，默认 `4`。

    Returns:
        与 `base_log_pi` 同设备的布尔掩码 `[K]`。
    """
    k_total = int(base_log_pi.numel())
    device = base_log_pi.device
    if k_total == 0 or num_frames == 0:
        return torch.zeros(k_total, dtype=torch.bool, device=device)

    symbols = np.asarray(sequences["symbols"], dtype=np.int64)
    path_offsets = _offsets(sequences["offsets"], len(symbols))
    f_offsets = _offsets(frame_offsets, len(path_offsets) - 1, num_frames)
    scores_np = base_log_pi.detach().float().cpu().numpy()
    if is_showdown_or_chain is not None:
        sd_np = (
            is_showdown_or_chain.detach().bool().cpu().numpy()
            if isinstance(is_showdown_or_chain, Tensor)
            else np.asarray(is_showdown_or_chain, dtype=np.bool_)
        )
    else:
        sd_np = np.zeros(num_frames, dtype=np.bool_)

    selected = np.zeros(k_total, dtype=np.bool_)
    k_eff = max(1, int(top_k))
    for i in range(num_frames):
        a, z = int(f_offsets[i]), int(f_offsets[i + 1])
        n_c = z - a
        if n_c <= 0:
            continue
        if n_c <= k_eff:
            selected[a:z] = True
            continue
        # 1) 策略 Top-K 候选（稳定排序确保确定性）。
        order = np.argsort(-scores_np[a:z], kind="mergesort")
        for idx in order[:k_eff]:
            selected[a + int(idx)] = True
        # 2) 强制并入 Pass / EndTurn / RevealOrFlip 与交锋/连锁关键 Reaction 候选。
        reaction_cands: list[int] = []
        is_sd = bool(sd_np[i])
        for p_idx in range(a, z):
            s0 = int(path_offsets[p_idx])
            s1 = int(path_offsets[p_idx + 1])
            if s0 >= s1:
                continue
            kind, val = int(symbols[s0, 0]), int(symbols[s0, 1])
            if kind != 0:
                continue
            if val in (_WIRE_PASS_VERB, _WIRE_END_TURN_VERB, _WIRE_REVEAL_VERB):
                selected[p_idx] = True
            elif is_sd and val in _WIRE_REACTION_VERBS:
                reaction_cands.append(p_idx)
        if reaction_cands:
            reaction_cands.sort(key=lambda idx: -float(scores_np[idx]))
            for idx in reaction_cands[:2]:
                selected[idx] = True
    return torch.from_numpy(selected).to(device=device)


class CandidateBranchEvaluator(nn.Module):
    """候选行动条件化双分支推演头（预测 `p_disrupt(s, a)`、`v_pass(s, a)`、`v_disrupt(s, a)` 与 `Q_branch(s, a)`）

    仅对每帧选中的关键候选子集 `C(s)` 执行轻量推演，并将 `v_pass_head` 与 `v_disrupt_head`
    分别严格绑定至 `BranchPlanDecoder` 的独立 `PASS` 分支与 `DISRUPT` 分支隐态，确保
    `cand_v_disrupt(s, a)` 与未发生的让过分支 `IF_OPP_PASS_1/2` 同样保持逐位零串扰。

    Args:
        d_model: 世界与解码器表征通道宽度。
        transition_dim: `trans28.v1` 公开前向摘要维度。
        hidden_dim: 候选条件化推演隐层宽度。
        dropout: 无参数特征 Dropout 概率。
    """

    def __init__(
        self,
        d_model: int,
        transition_dim: int = 28,
        hidden_dim: int = 128,
        *,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.transition_dim = max(transition_dim, 28)
        self.hidden_dim = hidden_dim
        self.cand_enc = nn.Sequential(
            _SafeRMSNorm(d_model + self.transition_dim, eps=1e-6),
            nn.Linear(d_model + self.transition_dim, hidden_dim, bias=False),
            _SafeRMSNorm(hidden_dim, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.p_disrupt_head = nn.Sequential(
            _SafeRMSNorm(hidden_dim + 2 * d_model, eps=1e-6),
            nn.Linear(hidden_dim + 2 * d_model, hidden_dim, bias=False),
            _SafeRMSNorm(hidden_dim, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.v_pass_head = nn.Sequential(
            _SafeRMSNorm(hidden_dim + 3 * d_model, eps=1e-6),
            nn.Linear(hidden_dim + 3 * d_model, hidden_dim, bias=False),
            _SafeRMSNorm(hidden_dim, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.v_disrupt_head = nn.Sequential(
            _SafeRMSNorm(hidden_dim + 3 * d_model, eps=1e-6),
            nn.Linear(hidden_dim + 3 * d_model, hidden_dim, bias=False),
            _SafeRMSNorm(hidden_dim, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        z_a: Tensor,
        opp_read_emb: Tensor,
        stance_emb: Tensor,
        plan_pass_h: Tensor,
        plan_disrupt_h: Tensor,
        frames: Tensor,
        eval_mask: Tensor,
        *,
        transition_feat: Tensor | np.ndarray | None = None,
        detach_base_z: bool = False,
    ) -> CandidateBranchOutput:
        """仅在 `eval_mask=True` 的关键候选子集上执行动作条件化双分支估值

        Args:
            z_a: 基础解码器 STOP 隐藏向量 `[K, D]`。
            opp_read_emb: 帧级读牌嵌入 `[B, D]`。
            stance_emb: 帧级姿态与留费嵌入 `[B, D]`。
            plan_pass_h: `IF_OPP_PASS` 独立分支隐态 `[B, D]`。
            plan_disrupt_h: `IF_OPP_DISRUPTS` 独立分支隐态 `[B, D]`。
            frames: 每条候选所属帧下标 `[K]`。
            eval_mask: 关键候选布尔掩码 `[K]`。
            transition_feat: 可选 `trans28.v1` 公开前向摘要 `[K, 28]`。
            detach_base_z: 预热阶段是否阻断回传底座解码器的梯度。

        Returns:
            包含 `p_disrupt`、`v_pass_logit`、`v_disrupt_logit` 与组合 `q_branch` 的 `CandidateBranchOutput`。
        """
        k = z_a.size(0)
        device = z_a.device
        eval_b = eval_mask.to(device=device, dtype=torch.bool)
        zero_k = torch.zeros(k, dtype=torch.float32, device=device)
        neutral_q = torch.full((k,), 0.5, dtype=torch.float32, device=device)
        if k == 0 or not bool(eval_b.any().item()):
            return CandidateBranchOutput(eval_b, zero_k, zero_k, zero_k, zero_k, neutral_q)

        sel_idx = eval_b.nonzero(as_tuple=False).squeeze(-1)
        za = z_a.detach() if detach_base_z else z_a
        za_sel = za.index_select(0, sel_idx)
        if transition_feat is not None:
            t_all = torch.as_tensor(transition_feat, dtype=za_sel.dtype, device=device)
            if t_all.shape != (k, self.transition_dim):
                raise ValueError(f"transition_feat shape {tuple(t_all.shape)} != ({k}, {self.transition_dim})")
            t_sel = t_all.index_select(0, sel_idx)
        else:
            t_sel = za_sel.new_zeros((sel_idx.numel(), self.transition_dim))

        f_sel = frames.index_select(0, sel_idx)
        cand_h = self.cand_enc(torch.cat((za_sel, t_sel), dim=-1))
        read_sel = opp_read_emb.index_select(0, f_sel).to(cand_h.dtype)
        stance_sel = stance_emb.index_select(0, f_sel).to(cand_h.dtype)
        pass_sel = plan_pass_h.index_select(0, f_sel).to(cand_h.dtype)
        disr_sel = plan_disrupt_h.index_select(0, f_sel).to(cand_h.dtype)

        p_disr_l_sel = self.p_disrupt_head(torch.cat((cand_h, read_sel, stance_sel), dim=-1)).squeeze(-1).float()
        v_pass_l_sel = self.v_pass_head(torch.cat((cand_h, read_sel, stance_sel, pass_sel), dim=-1)).squeeze(-1).float()
        v_disr_l_sel = (
            self.v_disrupt_head(torch.cat((cand_h, read_sel, stance_sel, disr_sel), dim=-1)).squeeze(-1).float()
        )
        p_disr_sel = p_disr_l_sel.sigmoid()
        q_sel = (1.0 - p_disr_sel) * v_pass_l_sel.sigmoid() + p_disr_sel * v_disr_l_sel.sigmoid()

        p_disr_logit = zero_k.index_copy(0, sel_idx, p_disr_l_sel)
        p_disr = zero_k.index_copy(0, sel_idx, p_disr_sel)
        v_pass_logit = zero_k.index_copy(0, sel_idx, v_pass_l_sel)
        v_disrupt_logit = zero_k.index_copy(0, sel_idx, v_disr_l_sel)
        q_branch = neutral_q.index_copy(0, sel_idx, q_sel)
        return CandidateBranchOutput(eval_b, p_disr_logit, p_disr, v_pass_logit, v_disrupt_logit, q_branch)


class PlainPublicResidualBackbone(nn.Module):
    """Arm B/G 等参数量纯公开残差控制组主干（无显式读牌/姿态/双分支瓶颈，供严格科学消融对照）

    复用与 `BranchPlanDecoder` 等宽的跨注意力池化与 SwiGLU 残差块直接从公开编码世界提取
    `z_cot [B, D]`，并根据 `(d_model, rerank_hidden_dim, transition_dim)` 自动对齐融合隐宽，
    保证整包可训练参数量与 `full_tree` 严格控制在 `<= 3%` 误差内，再送入相同的零初始化
    `CoTRerankAdapter` 与 `CoTValueAdapter` 保持第 0 步零漂移。

    Args:
        config: 主网容量配置。
        num_layers: 公开残差解码层数（对齐 `plan_layers` 以保证参数量对等）。
        rerank_hidden_dim: 对标 `full_tree` 中 `CandidateBranchEvaluator` 的隐层宽度。
        transition_dim: 对标 `trans28.v1` 维度，用于精确对齐参数量。
        dropout: 特征 Dropout 概率。
    """

    def __init__(
        self,
        config: V4ModelConfig,
        num_layers: int = 2,
        *,
        rerank_hidden_dim: int = 128,
        transition_dim: int = 28,
        dropout: float = 0.0,
    ):
        super().__init__()
        d = config.d_model
        h = rerank_hidden_dim
        t = max(transition_dim, 28)
        self.d_model = d
        self.nhead = config.nhead
        self.queries = nn.Parameter(torch.randn(1, config.nhead, 2, d // config.nhead) * 0.08)
        self.in_norm = _SafeRMSNorm(6 * d, eps=1e-6)
        self.in_proj = nn.Sequential(
            nn.Linear(6 * d, d, bias=False),
            _SafeRMSNorm(d, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.slot_emb = nn.Embedding(PLAN_SLOTS, d)
        self.layers = nn.ModuleList(_TreeDecoderLayer(config) for _ in range(num_layers))
        self.out_norm = _SafeRMSNorm(d, eps=1e-6)
        # 精确补齐 `full_tree` 独有子模块（opp_read + stance_budget + ptr_query + cot_summary + cand_branch_eval）
        # 的参数量差额（按 8 的倍数对齐），保证 Arm B/G 与 Arm E/F 参数量误差严格 <= 3%。
        target_fuse_params = 7 * d * d + (9 * d + 3 * h + t) * h
        fuse_hidden = max(d, int(round(target_fuse_params / float(3 * d) / 8.0)) * 8)
        self.fuse = nn.Sequential(
            _SafeRMSNorm(2 * d, eps=1e-6),
            nn.Linear(2 * d, fuse_hidden, bias=False),
            _SafeRMSNorm(fuse_hidden, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(fuse_hidden, d, bias=False),
            _SafeRMSNorm(d, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, h: Tensor, valid: Tensor, mode_emb: Tensor) -> Tensor:
        """从公开世界表征直接提取等容量隐态 `z_cot [B, D]`"""
        b, n, d = h.shape
        kv = h.view(b, n, self.nhead, d // self.nhead).transpose(1, 2)
        q = self.queries.to(h.dtype).expand(b, -1, -1, -1)
        pooled = F.scaled_dot_product_attention(q, kv, kv, attn_mask=valid[:, None, None, :])
        pooled_flat = pooled.transpose(1, 2).reshape(b, 2 * d)
        heads = h[:, :3].reshape(b, 3 * d)
        seed = self.in_proj(self.in_norm(torch.cat((heads, pooled_flat, mode_emb.to(h.dtype)), dim=-1)))

        slot_ids = torch.arange(PLAN_SLOTS, device=h.device)
        x = seed.unsqueeze(1) + self.slot_emb(slot_ids).unsqueeze(0).to(h.dtype)
        key_mask = valid[:, None, None, :]
        for layer in self.layers:
            mem = layer.memory(h)
            x, _ = layer(x, mem, key_mask, None, None)
        x = self.out_norm(x).mean(dim=1)
        return self.fuse(torch.cat((seed, x), dim=-1))


class CoTRerankAdapter(nn.Module):
    """思维链条件化动作重排适配器（FiLM 乘性调制候选特征 + 显式双分支 `Q_branch` 零初始化注入）

    通过 `z_cot` 对候选动作特征 `(z_a, trans28, align, cand_branch_q)` 施加乘性 FiLM 调制，
    并在开启 `use_branch_q` 时叠加零初始化缩放残差 `alpha_q * logit(Q_branch)`，避免纯加性偏移
    被帧内 `softmax` 抵消，使读牌与候选双分支期望估值真实改变候选相对排序，且第 0 步逐位零漂移。

    Args:
        d_model: 解码器 STOP 向量与思维链隐态宽度。
        transition_dim: `trans28.v1` 维度（默认 28）。
        hidden_dim: 融合隐层宽度。
        cap: 软限幅尺度。
    """

    def __init__(
        self,
        d_model: int,
        transition_dim: int = 28,
        hidden_dim: int = 128,
        cap: float = 8.0,
        *,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.transition_dim = max(transition_dim, 28)
        self.cap = cap
        # 附加 5 维候选双分支期望估值特征：(p_disrupt, v_pass_prob, v_disrupt_prob, q_branch, eval_mask)。
        cand_in_dim = d_model + self.transition_dim + 2 + 5
        self.cand_proj = nn.Sequential(
            _SafeRMSNorm(cand_in_dim, eps=1e-6),
            nn.Linear(cand_in_dim, hidden_dim, bias=False),
            _SafeRMSNorm(hidden_dim, eps=1e-6),
        )
        self.cot_film = nn.Sequential(
            _SafeRMSNorm(d_model, eps=1e-6),
            nn.Linear(d_model, 2 * hidden_dim),
        )
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            _SafeRMSNorm(hidden_dim, eps=1e-6),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.zeros_(self.out.weight)
        # 零初始化显式分支价值残差系数，确保第 0 步逐位零漂移。
        self.alpha_q = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        z_a: Tensor,
        z_cot: Tensor,
        plan_root_hidden: Tensor,
        plan_root_ptr_probs: Tensor,
        action_batch: ActionBatch,
        gate_active: Tensor,
        *,
        transition_feat: Tensor | np.ndarray | None = None,
        cand_branch: CandidateBranchOutput | None = None,
        use_branch_q: bool = True,
        detach_base_z: bool = False,
    ) -> Tensor:
        """输出每条候选路径的思维链重排残差，非门控帧严格为零

        Args:
            z_a: 基础解码器 STOP 隐藏向量 `[K, D]`。
            z_cot: 各帧思维链汇总表征 `[B, D]`。
            plan_root_hidden: 各帧 `ROOT_STEP` 解码隐态 `[B, D]`。
            plan_root_ptr_probs: 各帧 `ROOT_STEP` 指针概率 `[B, N + 1]`。
            action_batch: 打包动作批次。
            gate_active: 帧门控激活掩码 `[B]`。
            transition_feat: 可选 `trans28.v1` 特征 `[K, 28]`。
            cand_branch: 可选候选条件化双分支估值输出。
            use_branch_q: 是否启用分支期望估值参与重排（`False` 时屏蔽输入特征与 `alpha_q` 残差）。
            detach_base_z: 预热阶段可选阻断回传至基础解码器的梯度。

        Returns:
            FP32 路径重排残差 `[K]`。
        """
        k, d = z_a.shape
        device = z_a.device
        if k == 0:
            return z_a.new_zeros(0, dtype=torch.float32)

        frames = action_batch.frames
        za = z_a.detach() if detach_base_z else z_a
        cot_per_cand = z_cot.index_select(0, frames).to(za.dtype)

        # 语义对齐分与首指针匹配概率。
        root_h = plan_root_hidden.index_select(0, frames).to(za.dtype)
        sem_align = (za * root_h).sum(dim=-1, keepdim=True) / math.sqrt(d)

        n_tokens = plan_root_ptr_probs.size(1) - 1
        targets = action_batch.targets
        is_ptr = action_batch.valid & (targets >= VERBS) & (targets < VERBS + n_tokens)
        has_ptr = is_ptr.any(dim=1)
        first_pos = is_ptr.long().argmax(dim=1)
        cand_ptr = targets.gather(1, first_pos.unsqueeze(1)).squeeze(1) - VERBS
        cand_ptr = torch.where(has_ptr, cand_ptr.clamp(0, n_tokens - 1), n_tokens)
        ptr_probs = plan_root_ptr_probs.index_select(0, frames)
        ptr_align = ptr_probs.gather(1, cand_ptr.unsqueeze(1)).to(za.dtype)

        if transition_feat is not None:
            t_feat = torch.as_tensor(transition_feat, dtype=za.dtype, device=device)
            if t_feat.shape != (k, self.transition_dim):
                raise ValueError(f"transition_feat shape {tuple(t_feat.shape)} != ({k}, {self.transition_dim})")
        else:
            t_feat = za.new_zeros((k, self.transition_dim))

        if use_branch_q and cand_branch is not None:
            ev_f = cand_branch.eval_mask.float()
            q_feats = torch.stack(
                (
                    cand_branch.p_disrupt.float() * ev_f,
                    cand_branch.v_pass_logit.float().sigmoid() * ev_f,
                    cand_branch.v_disrupt_logit.float().sigmoid() * ev_f,
                    cand_branch.q_branch.float() * ev_f,
                    ev_f,
                ),
                dim=-1,
            ).to(za.dtype)
            q_logit = torch.logit(cand_branch.q_branch.float().clamp(1e-4, 1.0 - 1e-4))
            q_direct_delta = self.alpha_q.float() * q_logit.masked_fill(~cand_branch.eval_mask, 0.0)
        else:
            q_feats = za.new_zeros((k, 5))
            q_direct_delta = z_a.new_zeros(k, dtype=torch.float32)

        cand_raw = torch.cat((za, t_feat, sem_align, ptr_align, q_feats), dim=-1)
        cand_h = self.cand_proj(cand_raw)
        gamma, beta = self.cot_film(cot_per_cand).chunk(2, dim=-1)
        modulated = (1.0 + gamma.to(cand_h.dtype)) * cand_h + beta.to(cand_h.dtype)
        raw = self.out(self.mlp(modulated)).squeeze(-1).float() + q_direct_delta
        delta = self.cap * torch.tanh(raw / self.cap)
        active_cand = gate_active.index_select(0, frames)
        return delta.masked_fill(~active_cand, 0.0)


class CoTValueAdapter(nn.Module):
    """思维链跨回合公开价值残差适配器（FP32 规范化、汇入双分支期望价值、末层严格零初始化）

    Args:
        d_model: 模型通道宽度。
        hidden_dim: 规范化隐层宽度。
    """

    def __init__(self, d_model: int, hidden_dim: int = 128):
        super().__init__()
        in_dim = 3 * d_model + 4
        self.in_norm = nn.RMSNorm(in_dim, eps=1e-6)
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.hid_norm = nn.RMSNorm(hidden_dim, eps=1e-6)
        self.out = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        z_cot: Tensor,
        opp_read_emb: Tensor,
        stance_emb: Tensor,
        gate_active: Tensor,
        *,
        branch_value_scalars: Tensor | None = None,
    ) -> Tensor:
        """在 FP32 下计算思维链公开价值残差，非门控帧严格为零

        Args:
            z_cot: 思维链汇总向量 `[B, D]`。
            opp_read_emb: 对手读牌嵌入 `[B, D]`。
            stance_emb: 战略姿态与留费嵌入 `[B, D]`。
            gate_active: 帧门控激活掩码 `[B]`。
            branch_value_scalars: 可选 4 维双分支价值期望特征 `[B, 4]`
                （`v_pass_prob, v_disrupt_prob, v_expected_prob, p_resp`）。

        Returns:
            公开胜率 logit 残差 `[B]`。
        """
        with torch.amp.autocast(z_cot.device.type, enabled=False):
            if branch_value_scalars is None:
                bv = z_cot.new_zeros((z_cot.size(0), 4), dtype=torch.float32)
            else:
                bv = branch_value_scalars.float()
            feat = torch.cat((z_cot.float(), opp_read_emb.float(), stance_emb.float(), bv), dim=-1)
            hid = F.silu(self.hid_norm(self.fc1(self.in_norm(feat))))
            delta = self.out(hid).squeeze(-1)
        return delta.masked_fill(~gate_active, 0.0)


class BeliefPlanCoTWrapper(nn.Module):
    """V8.5 结构化思维链无侵入封装器（零漂移热启任意现役 `V4Model`，支持 6 臂科学消融）

    包裹现行 `V4Model`（支持 `transition_dim=28` 与 `value_head_residual_dim=128`），
    不改动底座参数键名与前向行为。第 0 步无论门控开关与消融模式均满足 `log_pi` 与 `v_pub_logit`
    逐位零漂移（`max_abs_diff == 0.0`），并支持训练期 Scheduled Sampling、推理期反事实
    读牌覆写（`override_opp_read`）与 AI Coach 结构化复盘导出。

    Args:
        base_model: 待包裹的现役 `V4Model`。
        cot_config: V8.5 思维链超参数与消融模式配置。
    """

    def __init__(self, base_model: V4Model, cot_config: CoTConfig | None = None):
        super().__init__()
        self.base_model = base_model
        self.cot_config = cot_config or CoTConfig()
        cfg = base_model.config
        d = cfg.d_model
        mode = self.cot_config.ablation_mode

        self.gate = CriticalFrameGate(self.cot_config.gate)
        self.window_residual = DiscreteWindowResidual(d)
        self.mode_emb = nn.Embedding(len(GateMode), d)
        self.plain_residual: PlainPublicResidualBackbone | None = None
        self.opp_read: OppReadHead | None = None
        self.stance_budget: StanceBudgetHead | None = None
        self.branch_plan: BranchPlanDecoder | None = None
        self.cot_summary: nn.Sequential | None = None
        self.branch_val_proj: nn.Linear | None = None
        self.cand_branch_eval: CandidateBranchEvaluator | None = None

        t_dim = cfg.transition_dim or 28
        if mode == "plain_residual":
            self.plain_residual = PlainPublicResidualBackbone(
                cfg,
                num_layers=self.cot_config.plan_layers,
                rerank_hidden_dim=self.cot_config.rerank_hidden_dim,
                transition_dim=t_dim,
                dropout=self.cot_config.dropout,
            )
        else:
            self.opp_read = OppReadHead(cfg, NUM_OPP_THREAT_DIMS, dropout=self.cot_config.dropout)
            self.cot_summary = nn.Sequential(
                _SafeRMSNorm(3 * d, eps=1e-6),
                nn.Linear(3 * d, d, bias=False),
                _SafeRMSNorm(d, eps=1e-6),
            )
            if mode in ("read_stance_rerank", "full_tree"):
                self.stance_budget = StanceBudgetHead(d, dropout=self.cot_config.dropout)
            if mode == "full_tree":
                self.branch_plan = BranchPlanDecoder(cfg, num_layers=self.cot_config.plan_layers)
                self.branch_val_proj = nn.Linear(4, d, bias=False)
                nn.init.zeros_(self.branch_val_proj.weight)
                self.cand_branch_eval = CandidateBranchEvaluator(
                    d,
                    transition_dim=t_dim,
                    hidden_dim=self.cot_config.rerank_hidden_dim,
                    dropout=self.cot_config.dropout,
                )

        self.cot_rerank = CoTRerankAdapter(
            d,
            transition_dim=t_dim,
            hidden_dim=self.cot_config.rerank_hidden_dim,
            cap=self.cot_config.rerank_cap,
            dropout=self.cot_config.dropout,
        )
        self.cot_value = CoTValueAdapter(d, hidden_dim=self.cot_config.value_hidden_dim)

    def cot_parameters(self) -> list[nn.Parameter]:
        """返回除底层 `base_model` 外的全部 V8.5 新增参数列表"""
        return [p for name, p in self.named_parameters() if not name.startswith("base_model.")]

    def forward(
        self,
        batch: WorldBatch,
        *,
        sequences: PackedPaths | None = None,
        frame_offsets: np.ndarray | None = None,
        masks: PackedPaths | None = None,
        transition_feat: Tensor | np.ndarray | None = None,
        trans_valid: Tensor | np.ndarray | None = None,
        override_opp_read: Tensor | None = None,
        force_gate: bool = False,
        disable_gate: bool = False,
        teacher_stance: Tensor | None = None,
        teacher_reserve: Tensor | None = None,
        teacher_plan_verbs: Tensor | None = None,
        teacher_plan_ptrs: Tensor | None = None,
        teacher_forcing_prob: float = 0.0,
        detach_base_for_cot: bool = False,
        extra_cand_eval_mask: Tensor | None = None,
    ) -> CoTForwardOutput:
        """执行完整 V8.5 前向：基础编码/解码 -> 门控 -> 读牌 -> 姿态留费 -> 条件浅树 -> 零初始化双路注入

        Args:
            batch: 公开世界批次。
            sequences: 可选全部合法规范路径 CSR。
            frame_offsets: 可选帧到路径偏移 `[B + 1]`。
            masks: 可选逐符号合法掩码 CSR。
            transition_feat: 可选 `trans28.v1` 特征 `[K, 28]`。
            trans_valid: 可选 `trans28.v1` 有效掩码 `[B]`。
            override_opp_read: 可选反事实干预张量 `[B, 10]`（概率值），覆写模型自预测读牌输入规划段。
            force_gate: 是否强制对所有帧启用思维链注入（用于反事实干预测试或全帧分析）。
            disable_gate: 是否强制关闭思维链注入（全部帧回退底座）。
            teacher_stance: 可选训练期姿态真值 `[B]`。
            teacher_reserve: 可选训练期留费桶真值 `[B]`。
            teacher_plan_verbs: 可选训练期分支规划动词真值 `[B, 4]`。
            teacher_plan_ptrs: 可选训练期分支规划指针真值 `[B, 4]`。
            teacher_forcing_prob: Scheduled Sampling 教师强制概率。
            detach_base_for_cot: 是否在预热阶段阻断思维链支路回传到底座主干的梯度。

        Returns:
            包含最终策略/价值、门控原因与全部思维链中间结果的 `CoTForwardOutput`。

        Raises:
            ValueError: 动作输入三元组不完整或反事实读牌张量形状不合法。
        """
        if force_gate and disable_gate:
            raise ValueError("force_gate and disable_gate cannot both be True")

        base_world = self.base_model.encode(batch)
        b = base_world.h.size(0)
        device = base_world.h.device

        has_actions = any(x is not None for x in (sequences, frame_offsets, masks))
        action_batch: ActionBatch | None = None
        base_scores: SequenceScores | None = None
        policy_entropy: Tensor | None = None
        if has_actions:
            if sequences is None or frame_offsets is None or masks is None:
                raise ValueError("sequences, frame_offsets and masks must be supplied together")
            action_batch = ActionBatch.pack(base_world, sequences, frame_offsets, masks)
            rerank_kwargs: dict[str, Any] = {}
            if self.base_model.decoder.reranker is not None and (
                transition_feat is not None or trans_valid is not None
            ):
                rerank_kwargs["transition_feat"] = transition_feat
                rerank_kwargs["trans_valid"] = trans_valid
            _, base_scores = self.base_model.decoder.score_batch(
                base_world,
                action_batch,
                frame_offsets,
                return_stop=True,
                **rerank_kwargs,
            )
            with torch.no_grad():
                lp = base_scores.log_pi.float()
                policy_entropy = lp.new_zeros(b).index_add(0, base_scores.frames, -lp.exp() * lp)

        v_pub_prob = base_world.v_pub_logit.detach().float().sigmoid()
        gate = self.gate(
            batch,
            sequences=sequences,
            frame_offsets=frame_offsets,
            transition_feat=transition_feat,
            trans_valid=trans_valid,
            policy_entropy=policy_entropy,
            v_pub_prob=v_pub_prob,
            force_active=force_gate,
        )
        if disable_gate:
            gate = GateDecision(
                torch.zeros(b, dtype=torch.bool, device=device),
                torch.full((b,), int(GateMode.SKIP), dtype=torch.long, device=device),
                torch.zeros(b, dtype=torch.long, device=device),
                gate.public_risk_score,
                gate.global_rows,
                gate.player_rows,
            )

        h_in = base_world.h.detach() if detach_base_for_cot else base_world.h
        n_tokens = base_world.valid.size(1)
        d = h_in.size(-1)
        if not self.training and override_opp_read is None and not bool(gate.active.any().item()):
            # 推理期全批门控均未激活：短路跳过全部思维链子模块，零额外开销逐位返回底座策略与公开价值。
            zero_opp_logits = torch.zeros((b, NUM_OPP_THREAT_DIMS), dtype=torch.float32, device=device)
            neutral_opp_probs = torch.full((b, NUM_OPP_THREAT_DIMS), 0.5, dtype=torch.float32, device=device)
            zero_stance = torch.zeros((b, len(StanceKind)), dtype=torch.float32, device=device)
            zero_reserve = torch.zeros((b, NUM_RESERVE_BUCKETS), dtype=torch.float32, device=device)
            zero_b = torch.zeros((b,), dtype=torch.float32, device=device)
            plan = BranchPlanOutput(
                verb_logits=torch.zeros((b, PLAN_SLOTS, len(PlanVerb)), dtype=torch.float32, device=device),
                ptr_logits=torch.zeros((b, PLAN_SLOTS, n_tokens + 1), dtype=torch.float32, device=device),
                pred_verbs=torch.zeros((b, PLAN_SLOTS), dtype=torch.long, device=device),
                pred_ptrs=torch.full((b, PLAN_SLOTS), n_tokens, dtype=torch.long, device=device),
                slot_hidden=torch.zeros((b, PLAN_SLOTS, d), dtype=h_in.dtype, device=device),
                branch_divergence=zero_b,
                v_pass_logit=zero_b,
                v_disrupt_logit=zero_b,
            )
            v_cot_delta = torch.zeros((b,), dtype=torch.float32, device=device)
            v_pub_logit_final = base_world.v_pub_logit + v_cot_delta
            log_pi_final_fast: Tensor | None = None
            delta_cot_fast: Tensor | None = None
            if base_scores is not None:
                delta_cot_fast = torch.zeros_like(base_scores.log_pi, dtype=torch.float32)
                log_pi_final_fast = base_scores.log_pi + delta_cot_fast
            return CoTForwardOutput(
                gate=gate,
                base_world=base_world,
                base_scores=base_scores,
                log_pi_final=log_pi_final_fast,
                delta_cot=delta_cot_fast,
                v_pub_logit_final=v_pub_logit_final,
                v_cot_delta=v_cot_delta,
                opp_threat_logits=zero_opp_logits,
                opp_threat_probs=neutral_opp_probs,
                stance_logits=zero_stance,
                reserve_logits=zero_reserve,
                plan=plan,
                cand_branch=None,
            )

        h_cot = self.window_residual(h_in, gate.global_rows)
        mode_emb = self.mode_emb(gate.mode)
        ablation = self.cot_config.ablation_mode

        if ablation == "plain_residual":
            assert self.plain_residual is not None
            z_cot = self.plain_residual(h_cot, base_world.valid, mode_emb)
            opp_threat_logits = h_cot.new_zeros((b, NUM_OPP_THREAT_DIMS), dtype=torch.float32)
            opp_probs = torch.full((b, NUM_OPP_THREAT_DIMS), 0.5, dtype=torch.float32, device=device)
            opp_read_emb = h_cot.new_zeros((b, d))
            stance_logits = h_cot.new_zeros((b, len(StanceKind)), dtype=torch.float32)
            reserve_logits = h_cot.new_zeros((b, NUM_RESERVE_BUCKETS), dtype=torch.float32)
            stance_emb = h_cot.new_zeros((b, d))
            zero_plan_v = h_cot.new_zeros((b, PLAN_SLOTS, len(PlanVerb)), dtype=torch.float32)
            zero_plan_p = h_cot.new_zeros((b, PLAN_SLOTS, n_tokens + 1), dtype=torch.float32)
            zero_hid = h_cot.new_zeros((b, PLAN_SLOTS, d))
            zero_b = h_cot.new_zeros((b,), dtype=torch.float32)
            plan = BranchPlanOutput(
                verb_logits=zero_plan_v,
                ptr_logits=zero_plan_p,
                pred_verbs=torch.zeros((b, PLAN_SLOTS), dtype=torch.long, device=device),
                pred_ptrs=torch.full((b, PLAN_SLOTS), n_tokens, dtype=torch.long, device=device),
                slot_hidden=zero_hid,
                branch_divergence=zero_b,
                v_pass_logit=zero_b,
                v_disrupt_logit=zero_b,
            )
            branch_val_scalars = h_cot.new_zeros((b, 4), dtype=torch.float32)
            root_hidden_for_rerank = h_cot.new_zeros((b, d))
            root_ptr_probs = h_cot.new_zeros((b, n_tokens + 1), dtype=torch.float32)
        else:
            assert self.opp_read is not None and self.cot_summary is not None
            opp_threat_logits, read_ctx = self.opp_read(h_cot, base_world.valid)
            if override_opp_read is not None:
                opp_probs = torch.as_tensor(override_opp_read, dtype=torch.float32, device=device)
                if opp_probs.shape != (b, NUM_OPP_THREAT_DIMS):
                    raise ValueError(
                        f"override_opp_read shape {tuple(opp_probs.shape)} != ({b}, {NUM_OPP_THREAT_DIMS})"
                    )
                opp_probs = opp_probs.clamp(0.0, 1.0)
            else:
                opp_probs = opp_threat_logits.sigmoid()

            opp_read_emb = self.opp_read.embed_probs(opp_probs)
            if self.stance_budget is not None:
                stance_logits, reserve_logits, stance_emb = self.stance_budget(
                    read_ctx,
                    opp_read_emb,
                    mode_emb,
                    teacher_stance=teacher_stance,
                    teacher_reserve=teacher_reserve,
                    teacher_forcing_prob=teacher_forcing_prob,
                )
                summary_slot2 = stance_emb
            else:
                stance_logits = h_cot.new_zeros((b, len(StanceKind)), dtype=torch.float32)
                reserve_logits = h_cot.new_zeros((b, NUM_RESERVE_BUCKETS), dtype=torch.float32)
                stance_emb = h_cot.new_zeros((b, d))
                # Arm C (`read_rerank`) 无姿态头时将门控模式向量并入摘要槽，确保 Mode A/B 信息进入重排器。
                summary_slot2 = mode_emb

            if self.branch_plan is not None and self.branch_val_proj is not None:
                plan_cond = opp_read_emb + stance_emb + mode_emb
                plan = self.branch_plan(
                    h_cot,
                    base_world.valid,
                    plan_cond,
                    teacher_verbs=teacher_plan_verbs,
                    teacher_ptrs=teacher_plan_ptrs,
                    teacher_forcing_prob=teacher_forcing_prob,
                )
                plan_pool = plan.slot_hidden.mean(dim=1)
                # 按 p_resp = OPP_WILL_RESPOND_WINDOW(6) 加权双分支价值期望，零初始化投影汇入 z_cot 与价值适配层。
                p_resp = opp_probs[:, 6].float().clamp(0.0, 1.0)
                v_pass_p = plan.v_pass_logit.float().sigmoid()
                v_disr_p = plan.v_disrupt_logit.float().sigmoid()
                v_exp_p = (1.0 - p_resp) * v_pass_p + p_resp * v_disr_p
                branch_val_scalars = torch.stack((v_pass_p, v_disr_p, v_exp_p, p_resp), dim=-1)
                root_hidden_for_rerank = plan.slot_hidden[:, int(PlanBranchSlot.ROOT_STEP)]
                root_ptr_probs = F.softmax(plan.ptr_logits[:, int(PlanBranchSlot.ROOT_STEP)], dim=-1)
                z_cot = self.cot_summary(
                    torch.cat(
                        (opp_read_emb.to(plan_pool.dtype), summary_slot2.to(plan_pool.dtype), plan_pool),
                        dim=-1,
                    )
                ) + self.branch_val_proj(branch_val_scalars.to(self.branch_val_proj.weight.dtype)).to(plan_pool.dtype)
            else:
                zero_plan_v = h_cot.new_zeros((b, PLAN_SLOTS, len(PlanVerb)), dtype=torch.float32)
                zero_plan_p = h_cot.new_zeros((b, PLAN_SLOTS, n_tokens + 1), dtype=torch.float32)
                zero_hid = h_cot.new_zeros((b, PLAN_SLOTS, d))
                zero_b = h_cot.new_zeros((b,), dtype=torch.float32)
                plan = BranchPlanOutput(
                    verb_logits=zero_plan_v,
                    ptr_logits=zero_plan_p,
                    pred_verbs=torch.zeros((b, PLAN_SLOTS), dtype=torch.long, device=device),
                    pred_ptrs=torch.full((b, PLAN_SLOTS), n_tokens, dtype=torch.long, device=device),
                    slot_hidden=zero_hid,
                    branch_divergence=zero_b,
                    v_pass_logit=zero_b,
                    v_disrupt_logit=zero_b,
                )
                plan_pool = h_cot.new_zeros((b, d))
                branch_val_scalars = h_cot.new_zeros((b, 4), dtype=torch.float32)
                root_hidden_for_rerank = h_cot.new_zeros((b, d))
                root_ptr_probs = h_cot.new_zeros((b, n_tokens + 1), dtype=torch.float32)
                z_cot = self.cot_summary(
                    torch.cat(
                        (opp_read_emb.to(plan_pool.dtype), summary_slot2.to(plan_pool.dtype), plan_pool),
                        dim=-1,
                    )
                )

        v_cot_delta = self.cot_value(
            z_cot,
            opp_read_emb,
            stance_emb,
            gate.active,
            branch_value_scalars=branch_val_scalars,
        )
        v_pub_logit_final = base_world.v_pub_logit + v_cot_delta

        log_pi_final: Tensor | None = None
        delta_cot: Tensor | None = None
        cand_branch: CandidateBranchOutput | None = None
        if base_scores is not None and action_batch is not None and frame_offsets is not None:
            assert base_scores.z_a is not None
            if self.cand_branch_eval is not None and sequences is not None:
                is_sd = gate.mode == int(GateMode.MODE_A_SHOWDOWN_CHAIN)
                key_mask = select_key_candidates(
                    base_scores.log_pi.detach(),
                    sequences,
                    frame_offsets,
                    b,
                    is_showdown_or_chain=is_sd,
                    top_k=self.cot_config.cand_branch_top_k,
                )
                if extra_cand_eval_mask is not None:
                    eval_mask = key_mask | torch.as_tensor(extra_cand_eval_mask, dtype=torch.bool, device=device)
                else:
                    eval_mask = key_mask
                plan_pass_h = 0.5 * (
                    plan.slot_hidden[:, int(PlanBranchSlot.IF_OPP_PASS_1)]
                    + plan.slot_hidden[:, int(PlanBranchSlot.IF_OPP_PASS_2)]
                )
                plan_disrupt_h = plan.slot_hidden[:, int(PlanBranchSlot.IF_OPP_DISRUPTS)]
                cand_branch = self.cand_branch_eval(
                    base_scores.z_a,
                    opp_read_emb,
                    stance_emb,
                    plan_pass_h,
                    plan_disrupt_h,
                    base_scores.frames,
                    eval_mask,
                    transition_feat=transition_feat,
                    detach_base_z=detach_base_for_cot,
                )
            delta_cot = self.cot_rerank(
                base_scores.z_a,
                z_cot,
                root_hidden_for_rerank,
                root_ptr_probs,
                action_batch,
                gate.active,
                transition_feat=transition_feat,
                cand_branch=cand_branch,
                use_branch_q=self.cot_config.use_branch_q_in_rerank,
                detach_base_z=detach_base_for_cot,
            )
            log_pi_final = segment_log_softmax(
                base_scores.log_pi,
                delta_cot,
                frame_offsets,
                base_scores.frames,
                gate.active,
            )

        return CoTForwardOutput(
            gate=gate,
            base_world=base_world,
            base_scores=base_scores,
            log_pi_final=log_pi_final,
            delta_cot=delta_cot,
            v_pub_logit_final=v_pub_logit_final,
            v_cot_delta=v_cot_delta,
            opp_threat_logits=opp_threat_logits,
            opp_threat_probs=opp_probs,
            stance_logits=stance_logits,
            reserve_logits=reserve_logits,
            plan=plan,
            cand_branch=cand_branch,
        )

    @torch.no_grad()
    def export_coach_trace(self, output: CoTForwardOutput) -> list[dict[str, Any]]:
        """导出可供 AI Coach 复盘与三层搜索路由消费的结构化可解释字典列表

        Args:
            output: `BeliefPlanCoTWrapper.forward` 返回的思维链前向输出。

        Returns:
            按批次帧序排列的可序列化解释字典列表。
        """
        b = output.v_pub_logit_final.size(0)
        n_tokens = output.base_world.valid.size(1)
        active = output.gate.active.cpu().tolist()
        modes = output.gate.mode.cpu().tolist()
        reasons = output.gate.reason_mask.cpu().tolist()
        risks = output.gate.public_risk_score.cpu().tolist()
        opp_probs = output.opp_threat_probs.float().cpu().tolist()
        stance_probs = F.softmax(output.stance_logits.float(), dim=-1).cpu().tolist()
        stance_ids = output.stance_logits.argmax(dim=-1).cpu().tolist()
        reserve_ids = output.reserve_logits.argmax(dim=-1).cpu().tolist()
        verbs = output.plan.pred_verbs.cpu().tolist()
        ptrs = output.plan.pred_ptrs.cpu().tolist()
        divs = output.plan.branch_divergence.float().cpu().tolist()
        v_base = output.base_world.v_pub_logit.float().sigmoid().cpu().tolist()
        v_cot = output.v_pub_logit_final.float().sigmoid().cpu().tolist()
        v_pass = output.plan.v_pass_logit.float().sigmoid().cpu().tolist()
        v_disrupt = output.plan.v_disrupt_logit.float().sigmoid().cpu().tolist()

        mode_names = {
            int(GateMode.SKIP): "skip",
            int(GateMode.MODE_A_SHOWDOWN_CHAIN): "showdown_chain",
            int(GateMode.MODE_B_MAIN): "main",
        }

        def _step_dict(v_id: int, p_id: int) -> dict[str, Any]:
            return {
                "verb": PlanVerb(v_id).name,
                "ptr": None if p_id >= n_tokens else int(p_id),
            }

        traces: list[dict[str, Any]] = []
        for i in range(b):
            traces.append(
                {
                    "gate_active": bool(active[i]),
                    "gate_mode": mode_names.get(modes[i], "skip"),
                    "gate_reason_mask": int(reasons[i]),
                    "public_risk_score": float(risks[i]),
                    "opp_threat_probs": {
                        name: float(val) for name, val in zip(OPP_THREAT_NAMES, opp_probs[i], strict=True)
                    },
                    "stance": StanceKind(stance_ids[i]).name,
                    "stance_probs": {StanceKind(k).name: float(val) for k, val in enumerate(stance_probs[i])},
                    "reserve_bucket": RESERVE_BUCKETS[reserve_ids[i]],
                    "plan_root": _step_dict(verbs[i][0], ptrs[i][0]),
                    "plan_if_pass": [
                        _step_dict(verbs[i][1], ptrs[i][1]),
                        _step_dict(verbs[i][2], ptrs[i][2]),
                    ],
                    "plan_if_disrupt": _step_dict(verbs[i][3], ptrs[i][3]),
                    "cot_branch_divergence": float(divs[i]),
                    "v_pub_base_prob": float(v_base[i]),
                    "v_pub_cot_prob": float(v_cot[i]),
                    "v_pass_prob": float(v_pass[i]),
                    "v_disrupt_prob": float(v_disrupt[i]),
                }
            )
        return traces


def compute_cot_losses(
    output: CoTForwardOutput,
    *,
    opp_threat_targets: Tensor | None = None,
    opp_read_mask: Tensor | None = None,
    stance_targets: Tensor | None = None,
    reserve_targets: Tensor | None = None,
    plan_verb_targets: Tensor | None = None,
    plan_ptr_targets: Tensor | None = None,
    plan_step_mask: Tensor | None = None,
    plan_ptr_mask: Tensor | None = None,
    v_pass_targets: Tensor | None = None,
    v_disrupt_targets: Tensor | None = None,
    v_branch_mask: Tensor | None = None,
    cand_p_disrupt_targets: Tensor | None = None,
    cand_v_pass_targets: Tensor | None = None,
    cand_v_disrupt_targets: Tensor | None = None,
    cand_branch_masks: Tensor | None = None,
    act_teacher_probs: Tensor | None = None,
    value_targets: Tensor | None = None,
    value_mask: Tensor | None = None,
    weights: Mapping[str, float] | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """计算 V8.5 四段式思维链多任务监督损失（支持读牌逐维掩码、分离动词/指针掩码与双分支价值监督）

    Args:
        output: `BeliefPlanCoTWrapper.forward` 输出。
        opp_threat_targets: 10 维对手威胁二值真值 `[B, 10]`。
        opp_read_mask: 可选 10 维读牌有效监督掩码 `[B, 10]`（缺失特权观测维度置 `0.0` 防假负例，
            全 `0` 返回 `0.0` 无 NaN）。
        stance_targets: 6 类姿态真值 `[B]`。
        reserve_targets: 4 档留费桶真值 `[B]`。
        plan_verb_targets: 4 槽位动词真值 `[B, 4]`。
        plan_ptr_targets: 4 槽位实体指针真值 `[B, 4]`（`-1` 或 `N` 表示无指针）。
        plan_step_mask: 4 槽位动词有效监督掩码 `[B, 4]`。
        plan_ptr_mask: 可选 4 槽位指针独立监督掩码 `[B, 4]`；为 `0` 时完全屏蔽指针 CE 而不强推 `NONE_PTR`，
            缺省回退至 `plan_step_mask`。
        v_pass_targets: 可选对手不响应主线期望胜率目标 `[B]`（范围 `[0, 1]`）。
        v_disrupt_targets: 可选对手反制应对线期望胜率目标 `[B]`（范围 `[0, 1]`）。
        v_branch_mask: 可选双分支价值有效监督掩码 `[B, 2]`（列 0 对应 `v_pass`，列 1 对应 `v_disrupt`）。
        cand_p_disrupt_targets: 可选候选条件化反制概率真值 `[K]`（范围 `[0, 1]`）。
        cand_v_pass_targets: 可选候选不被反制时的期望胜率真值 `[K]`（范围 `[0, 1]`）。
        cand_v_disrupt_targets: 可选候选被反制时的期望胜率真值 `[K]`（范围 `[0, 1]`）。
        cand_branch_masks: 可选候选级分支掩码 `[K, 3]`（列 0/1/2 对应 `p_disrupt`/`v_pass`/`v_disrupt`）
            或 `[K, 2]`（列 0/1 对应 `v_pass`/`v_disrupt`），对无合法反制世界的分支严格屏蔽损失。
        act_teacher_probs: 与候选路径对齐的归一教师概率 `[K]`。
        value_targets: 公开胜率监督目标 `[B]`，范围 `[0, 1]`。
        value_mask: 可选公开胜率有效帧掩码 `[B]`（为 `0` 时跳过该帧价值损失，全 `0` 返回 `0.0` 无 NaN）。
        weights: 各项损失权重覆写字典。

    Returns:
        `(total_loss, metrics_dict)`。
    """
    w = {
        "opp_read": 1.0,
        "stance": 0.5,
        "plan": 1.0,
        "branch_value": 0.4,
        "cand_branch": 0.5,
        "act": 1.0,
        "value": 0.5,
        "delta_l2": 1e-4,
    }
    if weights is not None:
        w.update(weights)

    device = output.v_pub_logit_final.device
    zero = torch.zeros((), dtype=torch.float32, device=device)
    loss_read = zero
    loss_stance = zero
    loss_plan = zero
    loss_plan_verb = zero
    loss_plan_ptr = zero
    loss_branch_val = zero
    loss_cand_branch = zero
    loss_cand_p = zero
    loss_cand_vp = zero
    loss_cand_vd = zero
    loss_act = zero
    loss_val = zero
    loss_l2 = zero

    if opp_threat_targets is not None and w["opp_read"] > 0.0:
        tgt = torch.as_tensor(opp_threat_targets, dtype=torch.float32, device=device)
        if opp_read_mask is not None:
            rm = torch.as_tensor(opp_read_mask, dtype=torch.float32, device=device)
            if rm.ndim == 1:
                if rm.shape[0] == tgt.shape[0]:
                    rm = rm.unsqueeze(-1).expand_as(tgt)
                elif rm.shape[0] == tgt.shape[-1]:
                    rm = rm.unsqueeze(0).expand_as(tgt)
                else:
                    raise ValueError(f"opp_read_mask shape {tuple(rm.shape)} incompatible with {tuple(tgt.shape)}")
            elif rm.shape != tgt.shape:
                raise ValueError(f"opp_read_mask shape {tuple(rm.shape)} != {tuple(tgt.shape)}")
            if float(rm.sum().item()) > 0.0:
                safe_t = torch.where(rm > 0.5, tgt.nan_to_num(0.0).clamp(0.0, 1.0), 0.0)
                bce = F.binary_cross_entropy_with_logits(output.opp_threat_logits.float(), safe_t, reduction="none")
                loss_read = (bce * rm).sum() / rm.sum().clamp_min(1.0)
        else:
            loss_read = F.binary_cross_entropy_with_logits(output.opp_threat_logits.float(), tgt)

    if w["stance"] > 0.0:
        if stance_targets is not None:
            s_tgt = torch.as_tensor(stance_targets, dtype=torch.long, device=device)
            if bool((s_tgt != -100).any().item()):
                loss_stance = loss_stance + F.cross_entropy(
                    output.stance_logits.float(),
                    s_tgt,
                    ignore_index=-100,
                )
        if reserve_targets is not None:
            r_tgt = torch.as_tensor(reserve_targets, dtype=torch.long, device=device)
            if bool((r_tgt != -100).any().item()):
                loss_stance = loss_stance + F.cross_entropy(
                    output.reserve_logits.float(),
                    r_tgt,
                    ignore_index=-100,
                )

    if plan_verb_targets is not None and plan_ptr_targets is not None and w["plan"] > 0.0:
        v_tgt = torch.as_tensor(plan_verb_targets, dtype=torch.long, device=device)
        p_raw = torch.as_tensor(plan_ptr_targets, dtype=torch.long, device=device)
        n_tokens = output.plan.ptr_logits.size(-1) - 1
        p_tgt = torch.where(p_raw < 0, n_tokens, p_raw.clamp(0, n_tokens))
        v_ce = F.cross_entropy(output.plan.verb_logits.float().transpose(1, 2), v_tgt, reduction="none")
        p_ce = F.cross_entropy(output.plan.ptr_logits.float().transpose(1, 2), p_tgt, reduction="none")
        if plan_step_mask is not None:
            v_mask = torch.as_tensor(plan_step_mask, dtype=torch.float32, device=device)
            v_denom = v_mask.sum()
            loss_plan_verb = (v_ce * v_mask).sum() / v_denom.clamp_min(1.0) if float(v_denom.item()) > 0.0 else zero
        else:
            v_mask = None
            loss_plan_verb = v_ce.mean()

        if plan_ptr_mask is not None:
            p_mask = torch.as_tensor(plan_ptr_mask, dtype=torch.float32, device=device)
            if v_mask is not None:
                p_mask = p_mask * v_mask
            p_denom = p_mask.sum()
            loss_plan_ptr = (p_ce * p_mask).sum() / p_denom.clamp_min(1.0) if float(p_denom.item()) > 0.0 else zero
        elif v_mask is not None:
            v_denom = v_mask.sum()
            loss_plan_ptr = (p_ce * v_mask).sum() / v_denom.clamp_min(1.0) if float(v_denom.item()) > 0.0 else zero
        else:
            loss_plan_ptr = p_ce.mean()
        loss_plan = loss_plan_verb + loss_plan_ptr

    if (v_pass_targets is not None or v_disrupt_targets is not None) and w["branch_value"] > 0.0:
        bm = torch.as_tensor(v_branch_mask, dtype=torch.float32, device=device) if v_branch_mask is not None else None
        bv_terms: list[Tensor] = []
        if v_pass_targets is not None:
            vp_t = torch.as_tensor(v_pass_targets, dtype=torch.float32, device=device).clamp(0.0, 1.0)
            vp_bce = F.binary_cross_entropy_with_logits(output.plan.v_pass_logit.float(), vp_t, reduction="none")
            if bm is not None:
                m0 = bm[:, 0]
                if float(m0.sum().item()) > 0.0:
                    bv_terms.append((vp_bce * m0).sum() / m0.sum().clamp_min(1.0))
            else:
                bv_terms.append(vp_bce.mean())
        if v_disrupt_targets is not None:
            vd_t = torch.as_tensor(v_disrupt_targets, dtype=torch.float32, device=device).clamp(0.0, 1.0)
            vd_bce = F.binary_cross_entropy_with_logits(output.plan.v_disrupt_logit.float(), vd_t, reduction="none")
            if bm is not None:
                m1 = bm[:, 1]
                if float(m1.sum().item()) > 0.0:
                    bv_terms.append((vd_bce * m1).sum() / m1.sum().clamp_min(1.0))
            else:
                bv_terms.append(vd_bce.mean())
        if bv_terms:
            loss_branch_val = sum(bv_terms[1:], bv_terms[0]) / float(len(bv_terms))

    if (
        output.cand_branch is not None
        and w["cand_branch"] > 0.0
        and any(x is not None for x in (cand_p_disrupt_targets, cand_v_pass_targets, cand_v_disrupt_targets))
    ):
        cb = output.cand_branch
        ev_f = cb.eval_mask.float()
        if cand_branch_masks is not None:
            cm = torch.as_tensor(cand_branch_masks, dtype=torch.float32, device=device)
            if cm.ndim == 2 and cm.shape[1] == 3:
                m_p, m_vp, m_vd = cm[:, 0] * ev_f, cm[:, 1] * ev_f, cm[:, 2] * ev_f
            elif cm.ndim == 2 and cm.shape[1] == 2:
                m_vp, m_vd = cm[:, 0] * ev_f, cm[:, 1] * ev_f
                m_p = (m_vp + m_vd).clamp(0.0, 1.0)
            else:
                m_flat = cm.reshape(-1) * ev_f
                m_p, m_vp, m_vd = m_flat, m_flat, m_flat
        else:
            m_p, m_vp, m_vd = ev_f, ev_f, ev_f

        def _masked_bce(logits: Tensor, targets: Tensor, mask: Tensor) -> Tensor | None:
            if float(mask.sum().item()) <= 0.0:
                return None
            # 对掩码屏蔽项做 NaN 防护，绝不让无合法反制世界的占位值污染梯度。
            safe_t = torch.where(
                mask > 0.5,
                torch.as_tensor(targets, dtype=torch.float32, device=device).nan_to_num(0.0).clamp(0.0, 1.0),
                0.0,
            )
            bce = F.binary_cross_entropy_with_logits(logits.float(), safe_t, reduction="none")
            return (bce * mask).sum() / mask.sum().clamp_min(1.0)

        cb_terms: list[Tensor] = []
        if cand_p_disrupt_targets is not None:
            term = _masked_bce(cb.p_disrupt_logit, cand_p_disrupt_targets, m_p)
            if term is not None:
                loss_cand_p = term
                cb_terms.append(term)
        if cand_v_pass_targets is not None:
            term = _masked_bce(cb.v_pass_logit, cand_v_pass_targets, m_vp)
            if term is not None:
                loss_cand_vp = term
                cb_terms.append(term)
        if cand_v_disrupt_targets is not None:
            term = _masked_bce(cb.v_disrupt_logit, cand_v_disrupt_targets, m_vd)
            if term is not None:
                loss_cand_vd = term
                cb_terms.append(term)
        if cb_terms:
            loss_cand_branch = sum(cb_terms[1:], cb_terms[0]) / float(len(cb_terms))

    if act_teacher_probs is not None and output.log_pi_final is not None and output.base_scores is not None:
        probs = torch.as_tensor(act_teacher_probs, dtype=torch.float32, device=device)
        frame_prob_sum = probs.new_zeros(output.base_scores.num_frames).index_add(0, output.base_scores.frames, probs)
        valid_act_frames = (frame_prob_sum > 1e-6).sum()
        if int(valid_act_frames.item()) > 0:
            loss_act = -(probs * output.log_pi_final.float()).sum() / valid_act_frames.float()
    if output.delta_cot is not None:
        loss_l2 = output.delta_cot.float().square().mean()

    if value_targets is not None and w["value"] > 0.0:
        if value_mask is not None:
            vm = torch.as_tensor(value_mask, dtype=torch.float32, device=device).reshape(-1)
            if float(vm.sum().item()) > 0.0:
                safe_v = torch.where(
                    vm > 0.5,
                    torch.as_tensor(value_targets, dtype=torch.float32, device=device).nan_to_num(0.0).clamp(0.0, 1.0),
                    0.0,
                )
                v_bce = F.binary_cross_entropy_with_logits(output.v_pub_logit_final.float(), safe_v, reduction="none")
                loss_val = (v_bce * vm).sum() / vm.sum().clamp_min(1.0)
        else:
            v_tgt = torch.as_tensor(value_targets, dtype=torch.float32, device=device)
            loss_val = F.binary_cross_entropy_with_logits(output.v_pub_logit_final.float(), v_tgt)

    total = (
        w["opp_read"] * loss_read
        + w["stance"] * loss_stance
        + w["plan"] * loss_plan
        + w["branch_value"] * loss_branch_val
        + w["cand_branch"] * loss_cand_branch
        + w["act"] * loss_act
        + w["value"] * loss_val
        + w["delta_l2"] * loss_l2
    )
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_opp_read": float(loss_read.detach().item()),
        "loss_stance": float(loss_stance.detach().item()),
        "loss_plan": float(loss_plan.detach().item()),
        "loss_plan_verb": float(loss_plan_verb.detach().item()),
        "loss_plan_ptr": float(loss_plan_ptr.detach().item()),
        "loss_branch_value": float(loss_branch_val.detach().item()),
        "loss_cand_branch": float(loss_cand_branch.detach().item()),
        "loss_cand_p_disrupt": float(loss_cand_p.detach().item()),
        "loss_cand_v_pass": float(loss_cand_vp.detach().item()),
        "loss_cand_v_disrupt": float(loss_cand_vd.detach().item()),
        "loss_act": float(loss_act.detach().item()),
        "loss_value": float(loss_val.detach().item()),
        "cot_delta_l2": float(loss_l2.detach().item()),
    }
    return total, metrics
