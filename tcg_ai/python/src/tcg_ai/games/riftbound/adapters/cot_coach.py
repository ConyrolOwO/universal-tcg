"""V8.5 结构化博弈思维链 → AI Coach 中文战略解说适配器。

将 `BeliefPlanCoTWrapper` 的公开读牌、跨回合战略姿态、留费规划与双分支条件浅树输出
翻译为通俗直白、可直接渲染于工作台复盘面板的中文解说卡片，并内置不确定度主动弃权提示
（当读牌熵过高，或门控未激活且条件分叉度极低时，诚实告知暗区信息不足、不强行编造读牌结论）。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tcg_ai.common.models.cot_v8 import (
    OPP_THREAT_NAMES,
    RESERVE_BUCKETS,
    GateMode,
    GateReason,
    PlanVerb,
    StanceKind,
)

if TYPE_CHECKING:
    from tcg_ai.common.models.cot_v8 import BeliefPlanCoTWrapper, CoTForwardOutput

COT_COACH_CARD_SCHEMA_VERSION = "riftbound.cot_coach_card.v1"

#: 思维链解说卡片裁决标识：高危对手威胁触发双分支条件预警。
VERDICT_HIGH_ALERT_BRANCH = "high_alert_branch"
#: 思维链解说卡片裁决标识：常规战术规划解说。
VERDICT_TACTICAL_PLAN = "tactical_plan"
#: 思维链解说卡片裁决标识：暗区不确定度过高或非关键帧，主动弃权读牌。
VERDICT_UNCERTAIN_ABSTAIN = "uncertain_abstain"

#: 10 维零卡名对手威胁槽的中文展示描述与风险类别。
OPP_THREAT_ZH: dict[str, tuple[str, str]] = {
    "OPP_PLAYABLE_REACTION_NOW": ("对手握有即时反应牌（Reaction）", "即时反制"),
    "OPP_PLAYABLE_ACTION_SHOWDOWN": ("对手握有交锋战斗戏法（Action）", "交锋戏法"),
    "OPP_CONCEALED_READY_THREAT": ("对手盖伏牌已满足翻开反制条件", "盖伏威胁"),
    "OPP_CAN_DISRUPT_NOW": ("对手当前窗口可直接打断或解场", "打断解场"),
    "OPP_COMBAT_SWING_THREAT": ("对手具备交锋战力翻盘手段", "战力反转"),
    "OPP_HIGH_COST_FINISHER": ("对手手牌潜藏高费终结大招", "高费终结"),
    "OPP_WILL_RESPOND_WINDOW": ("对手在本窗口主动出手响应", "窗口响应"),
    "OPP_WILL_FLIP_CONCEALED": ("对手即将翻开盖伏牌干扰", "翻盖干扰"),
    "OPP_WILL_FLIP_SITE_OR_KILL": ("对手本窗口可翻转战场归属或击杀核心", "翻场击杀"),
    "OPP_NEXT_TURN_SCORE_THREAT": ("对手下回合具备抢分或逼近赛点威胁", "下回合抢分"),
}

#: 6 类跨回合战略姿态的中文短标题与操作建议。
STANCE_ZH: dict[str, tuple[str, str]] = {
    "PUSH_LETHAL": (
        "冲锋斩杀",
        "当前局面具备冲刺赛点或直接致胜窗口，优先全力兑现得分与终结伤害。",
    ),
    "TEMPO_CONTEST": (
        "强攻抢场",
        "积极争夺战场主动权并持续施压，迫使对手在低效时机交出资源。",
    ),
    "BAIT_THEN_COMMIT": (
        "试探防反制",
        "先交低成本动作试探骗出对手解牌或反应，确认安全后再投入核心战力。",
    ),
    "HOLD_AND_PROTECT": (
        "保核留费",
        "保护场上核心单位并保留防御资源，避免盲目梭哈，为下回合双占铺路。",
    ),
    "CONCEDE_SITE_SAVE_RES": (
        "弃场止损",
        "当前战场交换性价比偏低，建议战略让出该战场以保全手牌与后续节奏。",
    ),
    "DEFEND_MATCH_POINT": (
        "赛点防守",
        "对手逼近赛点，本回合须以阻断对手坚守得分路线为最高优先级。",
    ),
}

#: 4 档计划留费桶的中文解释。
RESERVE_BUCKET_ZH: dict[str, str] = {
    "0": "建议留 0 费：无需刻意留费，可充分利用当回合费用推进节奏。",
    "1": "建议留 1 费：保留轻型即时反应空间，并维持交锋窗口威慑。",
    "2": "建议留 2 费：为关键交锋戏法或反制手段预留操作余量。",
    "3+": "建议留 3+ 费：保持高额防御资源，随时应对对手爆发或守住赛点。",
}

#: 8 类条件浅树通用动词的中文表达。
PLAN_VERB_ZH: dict[str, str] = {
    "END_PLAN": "结束后续投入",
    "PLAY": "打出",
    "MOVE": "移动",
    "ACTIVATE": "启动异能",
    "REVEAL_FLIP": "翻开盖伏牌",
    "HIDE_SET": "盖伏布阵",
    "PASS_BAIT": "让过试探",
    "HOLD_DEFEND": "留费转守",
}

#: 思考门控模式中文名称。
GATE_MODE_ZH: dict[str, str] = {
    "skip": "常规低风险局面",
    "showdown_chain": "交锋/连锁响应窗",
    "main": "主动主阶段",
}

#: 门控触发原因中文说明。
GATE_REASON_ZH: dict[str, str] = {
    "MODE_A_SHOWDOWN_CHAIN": "处于交锋或连锁响应窗口",
    "MODE_A_HAS_RESPONSE_WITH_PASS": "窗口内同时包含让过与主动响应分支",
    "MODE_A_CONCEALED_PRESENT": "交锋或连锁窗口场上存在盖伏牌",
    "MODE_A_MATCH_POINT": "交锋窗口涉及赛点归属",
    "MODE_B_MAIN_PHASE": "处于主动主阶段",
    "MODE_B_MATCH_POINT": "主阶段临近赛点胜负手",
    "MODE_B_OPP_OPEN_RES_HAND": "对手留有可用费用且握有暗手",
    "MODE_B_OPP_CONCEALED": "对手场上存在盖伏牌威胁",
    "MODE_B_MULTI_FAMILY_OR_TRANS_DIV": "多动作路线或前向状态显著分叉",
    "MODE_B_ENTROPY_OR_RISK": "策略高熵或悬念局防漏检触发",
}


@dataclass(frozen=True)
class CoTCoachConfig:
    """V8.5 思维链中文复盘卡片生成与不确定度弃权阈值配置

    Attributes:
        threat_alert_threshold: 读牌威胁写入 `opp_read_alerts_zh` 的最低概率门槛。
        high_threat_threshold: 触发“高危”标题前缀与高危告警级别的概率门槛。
        max_alerts: 单张卡片最多列出的 Top 对手威胁条数。
        read_entropy_abstain_threshold: 归一化读牌熵超过该阈值时触发不确定度主动弃权。
        low_divergence_threshold: 门控未激活时判定分支分叉极低的阈值。
        abstain_when_gate_skipped_and_low_div: 门控未激活且分叉度极低时是否触发主动弃权提示。
        min_value_delta_note_pp: 思维链相对底座公开胜率修正超过该百分点时附带说明。
    """

    threat_alert_threshold: float = 0.50
    high_threat_threshold: float = 0.65
    max_alerts: int = 4
    read_entropy_abstain_threshold: float = 0.85
    low_divergence_threshold: float = 0.08
    abstain_when_gate_skipped_and_low_div: bool = True
    min_value_delta_note_pp: float = 2.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.threat_alert_threshold <= 1.0:
            raise ValueError("threat_alert_threshold must lie in [0, 1]")
        if not 0.0 <= self.high_threat_threshold <= 1.0:
            raise ValueError("high_threat_threshold must lie in [0, 1]")
        if self.max_alerts < 1:
            raise ValueError("max_alerts must be >= 1")
        if not 0.0 <= self.read_entropy_abstain_threshold <= 1.0:
            raise ValueError("read_entropy_abstain_threshold must lie in [0, 1]")
        if not 0.0 <= self.low_divergence_threshold <= 1.0:
            raise ValueError("low_divergence_threshold must lie in [0, 1]")


def _safe_prob(value: Any, *, default: float = 0.0) -> float:
    """将任意标量安全转换为 `[0, 1]` 内的有限浮点数，彻底消除 NaN/Inf"""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return min(1.0, max(0.0, num))


def _safe_optional_prob(value: Any) -> float | None:
    """将可选概率标量转换为 `[0, 1]` 有限浮点，缺失或非法时返回 `None`"""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return min(1.0, max(0.0, num))


def compute_normalized_read_entropy(opp_threat_probs: Mapping[str, float] | Sequence[float]) -> float:
    """计算对手读牌概率向量的归一化二元香农熵（范围 `[0, 1]`）

    Args:
        opp_threat_probs: 10 维对手威胁概率映射或序列。

    Returns:
        归一化平均二元熵，`1.0` 表示全 0.50 最大不确定度。
    """
    vals: list[float]
    if isinstance(opp_threat_probs, Mapping):
        vals = [_safe_prob(v, default=0.5) for v in opp_threat_probs.values()]
    else:
        vals = [_safe_prob(v, default=0.5) for v in opp_threat_probs]
    if not vals:
        return 1.0
    total = 0.0
    for raw in vals:
        p = min(1.0 - 1e-6, max(1e-6, raw))
        total += -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
    return float(min(1.0, max(0.0, total / len(vals))))


def decode_gate_reasons(raw_reasons: Any) -> list[str]:
    """将 `GateReason` 位掩码或字符串列表统一解码为规范原因名称列表

    Args:
        raw_reasons: `int`/`GateReason` 位掩码，或已解码的原因名称序列。

    Returns:
        规范 `GateReason` 成员名称列表。
    """
    if raw_reasons is None:
        return []
    if isinstance(raw_reasons, (int, GateReason)) and not isinstance(raw_reasons, bool):
        mask = int(raw_reasons)
        return [flag.name for flag in GateReason if flag is not GateReason.NONE and (mask & int(flag)) != 0]
    if isinstance(raw_reasons, str):
        return [raw_reasons] if raw_reasons.strip() else []
    if isinstance(raw_reasons, Sequence):
        names: list[str] = []
        for item in raw_reasons:
            if isinstance(item, GateReason):
                if item.name and item is not GateReason.NONE:
                    names.append(item.name)
            elif isinstance(item, int) and not isinstance(item, bool):
                names.extend(decode_gate_reasons(item))
            else:
                text = str(item).strip()
                if text:
                    names.append(text)
        return names
    return []


def _normalize_threat_probs(raw: Any) -> dict[str, float]:
    """将字典或长度为 10 的序列统一规整为 10 维威胁概率映射"""
    result: dict[str, float] = {}
    if isinstance(raw, Mapping):
        for name in OPP_THREAT_NAMES:
            if name in raw:
                result[name] = _safe_prob(raw[name], default=0.5)
        for key, val in raw.items():
            key_str = str(key)
            if key_str not in result:
                result[key_str] = _safe_prob(val, default=0.5)
        return result
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for idx, val in enumerate(raw):
            name = OPP_THREAT_NAMES[idx] if idx < len(OPP_THREAT_NAMES) else f"OPP_THREAT_{idx}"
            result[name] = _safe_prob(val, default=0.5)
    return result


def _normalize_gate_mode(raw_mode: Any, gate_active: bool | None) -> tuple[str, bool]:
    """规整门控模式标识及激活布尔值"""
    mode_map = {
        int(GateMode.SKIP): "skip",
        int(GateMode.MODE_A_SHOWDOWN_CHAIN): "showdown_chain",
        int(GateMode.MODE_B_MAIN): "main",
        "SKIP": "skip",
        "MODE_A_SHOWDOWN_CHAIN": "showdown_chain",
        "MODE_B_MAIN": "main",
        "skip": "skip",
        "showdown_chain": "showdown_chain",
        "main": "main",
    }
    if isinstance(raw_mode, GateMode):
        mode = mode_map.get(int(raw_mode), "skip")
    elif isinstance(raw_mode, int) and not isinstance(raw_mode, bool):
        mode = mode_map.get(raw_mode, "skip")
    elif isinstance(raw_mode, str):
        cleaned = raw_mode.strip()
        mode = mode_map.get(cleaned, mode_map.get(cleaned.upper(), cleaned.lower() or "skip"))
    else:
        mode = "skip"
    active = bool(gate_active) if gate_active is not None else (mode != "skip")
    return mode, active


def _normalize_stance(raw_stance: Any) -> str:
    """将 `StanceKind` 编号或名称规整为标准枚举名"""
    if isinstance(raw_stance, StanceKind):
        return raw_stance.name
    if isinstance(raw_stance, int) and not isinstance(raw_stance, bool):
        try:
            return StanceKind(raw_stance).name
        except ValueError:
            return StanceKind.TEMPO_CONTEST.name
    if isinstance(raw_stance, str) and raw_stance.strip():
        key = raw_stance.strip().upper()
        if key in STANCE_ZH:
            return key
    return StanceKind.TEMPO_CONTEST.name


def _normalize_reserve_bucket(raw_reserve: Any) -> str:
    """将留费桶索引或文本规整为 `'0' / '1' / '2' / '3+'`"""
    if isinstance(raw_reserve, int) and not isinstance(raw_reserve, bool):
        idx = min(max(raw_reserve, 0), len(RESERVE_BUCKETS) - 1)
        return RESERVE_BUCKETS[idx]
    if isinstance(raw_reserve, str):
        text = raw_reserve.strip()
        if text in RESERVE_BUCKET_ZH:
            return text
        if text.isdigit():
            val = int(text)
            return "3+" if val >= 3 else str(val)
    return "0"


def _normalize_step(raw_step: Any) -> dict[str, Any]:
    """将单步浅树规划字典规整为 `{'verb': str, 'ptr': int | None}`"""
    if not isinstance(raw_step, Mapping):
        return {"verb": PlanVerb.END_PLAN.name, "ptr": None}
    raw_verb = raw_step.get("verb", PlanVerb.END_PLAN.name)
    if isinstance(raw_verb, PlanVerb):
        verb = raw_verb.name
    elif isinstance(raw_verb, int) and not isinstance(raw_verb, bool):
        try:
            verb = PlanVerb(raw_verb).name
        except ValueError:
            verb = PlanVerb.END_PLAN.name
    else:
        verb = str(raw_verb).strip().upper() or PlanVerb.END_PLAN.name

    raw_ptr = raw_step.get("ptr")
    ptr: int | None
    if raw_ptr is None or isinstance(raw_ptr, bool):
        ptr = None
    else:
        try:
            ptr_int = int(raw_ptr)
            ptr = ptr_int if ptr_int >= 0 else None
        except (TypeError, ValueError):
            ptr = None
    return {"verb": verb, "ptr": ptr}


def _resolve_entity_label(
    ptr: int | None,
    entity_labels: Mapping[int | str, str] | None,
) -> str | None:
    """根据实体槽位索引解析人类可读中文卡牌/单位名称"""
    if ptr is None:
        return None
    if entity_labels is not None:
        for candidate_key in (ptr, str(ptr), f"entity_{ptr}", f"#{ptr}"):
            if candidate_key in entity_labels:
                label = str(entity_labels[candidate_key]).strip()
                if label:
                    return label
    return f"目标实体 #{ptr}"


def _format_plan_step_zh(
    step: Mapping[str, Any],
    *,
    entity_labels: Mapping[int | str, str] | None = None,
    action_labels: Mapping[str, str] | None = None,
) -> str:
    """将单步 `(verb, ptr)` 条件规划翻译为自然中文短语"""
    norm = _normalize_step(step)
    verb = norm["verb"]
    ptr = norm["ptr"]

    if action_labels is not None:
        if ptr is not None:
            for exact_key in (f"{verb}:{ptr}", f"{verb}#{ptr}"):
                if exact_key in action_labels:
                    custom = str(action_labels[exact_key]).strip()
                    if custom:
                        return custom
        verb_zh = str(action_labels.get(verb, PLAN_VERB_ZH.get(verb, verb))).strip()
    else:
        verb_zh = PLAN_VERB_ZH.get(verb, verb)

    if verb in ("END_PLAN", "PASS_BAIT", "HOLD_DEFEND"):
        if ptr is not None and entity_labels is not None:
            ent = _resolve_entity_label(ptr, entity_labels)
            if ent is not None and not ent.startswith("目标实体 #"):
                return f"{verb_zh}（关注「{ent}」）"
        return verb_zh

    entity_zh = _resolve_entity_label(ptr, entity_labels)
    if entity_zh is None:
        return verb_zh
    if entity_zh.startswith("目标实体 #"):
        return f"{verb_zh}{entity_zh}"
    return f"{verb_zh}「{entity_zh}」"


def extract_cot_explanations(
    wrapper: BeliefPlanCoTWrapper,
    output: CoTForwardOutput,
) -> list[dict[str, Any]]:
    """从 `BeliefPlanCoTWrapper` 前向结果提取标准化解释字典列表（兼容 `explain()` 与 `export_coach_trace()`）

    Args:
        wrapper: V8.5 思维链包装模型实例。
        output: `wrapper(...)` 返回的 `CoTForwardOutput`。

    Returns:
        逐帧对齐的标准化解释字典列表，包含 `read_entropy`、`branch_divergence` 与 `gate_reasons`。
    """
    explain_fn = getattr(wrapper, "explain", None)
    raw_traces: list[dict[str, Any]]
    if callable(explain_fn):
        raw_out = explain_fn(output)
        raw_traces = list(raw_out) if isinstance(raw_out, Sequence) else [dict(raw_out)]
    else:
        raw_traces = wrapper.export_coach_trace(output)

    enriched: list[dict[str, Any]] = []
    for item in raw_traces:
        trace = dict(item)
        threat_map = _normalize_threat_probs(trace.get("opp_threat_probs", {}))
        trace["opp_threat_probs"] = threat_map
        if "read_entropy" not in trace or trace["read_entropy"] is None:
            trace["read_entropy"] = compute_normalized_read_entropy(threat_map)
        else:
            trace["read_entropy"] = _safe_prob(trace["read_entropy"], default=1.0)
        div = trace.get("branch_divergence", trace.get("cot_branch_divergence", 0.0))
        div_safe = _safe_prob(div, default=0.0)
        trace["branch_divergence"] = div_safe
        trace["cot_branch_divergence"] = div_safe
        if "gate_reasons" not in trace or trace["gate_reasons"] is None:
            trace["gate_reasons"] = decode_gate_reasons(trace.get("gate_reason_mask", 0))
        enriched.append(trace)
    return enriched


def format_cot_coach_card(
    trace: Mapping[str, Any],
    *,
    entity_labels: Mapping[int | str, str] | None = None,
    action_labels: Mapping[str, str] | None = None,
    config: CoTCoachConfig | None = None,
) -> dict[str, Any]:
    """将单帧 V8.5 思维链解释字典翻译为 AI Coach 中文复盘卡片

    支持直接消费 `BeliefPlanCoTWrapper.export_coach_trace()` 或 `explain()` 字典，
    并内置读牌熵过高或非门控低分叉时的不确定度主动弃权提示，保证输出可无 NaN JSON 序列化。

    Args:
        trace: 单帧思维链解释字典（含 `opp_threat_probs`、`stance`、`reserve_bucket`、
            `plan_root`、`plan_if_pass`、`plan_if_disrupt`、`branch_divergence`/
            `cot_branch_divergence`、`gate_mode`、`gate_reasons`/`gate_reason_mask`、
            可选 `read_entropy` 等键）。
        entity_labels: 可选公开实体槽位编号到中文卡名/单位名的映射表。
        action_labels: 可选动作动词或 `"VERB:ptr"` 到中文动作描述的覆写映射表。
        config: 可选复盘卡片生成与弃权门槛配置。

    Returns:
        结构化、可直接 JSON 序列化的中文战略解说卡片字典。
    """
    cfg = config if config is not None else CoTCoachConfig()

    threat_probs = _normalize_threat_probs(trace.get("opp_threat_probs", {}))
    raw_entropy = trace.get("read_entropy")
    if raw_entropy is None:
        read_entropy = compute_normalized_read_entropy(threat_probs)
    else:
        read_entropy = _safe_prob(raw_entropy, default=compute_normalized_read_entropy(threat_probs))

    gate_mode, gate_active = _normalize_gate_mode(trace.get("gate_mode"), trace.get("gate_active"))
    gate_mode_zh = GATE_MODE_ZH.get(gate_mode, gate_mode)
    raw_reasons = trace.get("gate_reasons")
    if raw_reasons is None:
        raw_reasons = trace.get("gate_reason_mask", 0)
    gate_reasons = decode_gate_reasons(raw_reasons)
    gate_reasons_zh = [GATE_REASON_ZH.get(name, name) for name in gate_reasons]

    branch_div = _safe_prob(
        trace.get("branch_divergence", trace.get("cot_branch_divergence", 0.0)),
        default=0.0,
    )
    public_risk = _safe_prob(trace.get("public_risk_score", 0.0), default=0.0)
    v_base = _safe_optional_prob(trace.get("v_pub_base_prob"))
    v_cot = _safe_optional_prob(trace.get("v_pub_cot_prob"))

    stance_key = _normalize_stance(trace.get("stance"))
    stance_short_zh, stance_desc_zh = STANCE_ZH[stance_key]
    reserve_bucket = _normalize_reserve_bucket(trace.get("reserve_bucket"))
    reserve_desc_zh = RESERVE_BUCKET_ZH[reserve_bucket]
    stance_and_reserve_zh = f"战略姿态「{stance_short_zh}」：{stance_desc_zh}{reserve_desc_zh}"

    # 1) 不确定度主动弃权判定：高读牌熵，或门控未激活且条件分叉度极低。
    abstention_reasons: list[str] = []
    if read_entropy >= cfg.read_entropy_abstain_threshold:
        abstention_reasons.append("high_read_entropy")
    if cfg.abstain_when_gate_skipped_and_low_div and (not gate_active) and branch_div <= cfg.low_divergence_threshold:
        abstention_reasons.append("gate_skipped_low_divergence")
    uncertainty_abstained = len(abstention_reasons) > 0

    # 2) 按概率降序筛出 Top 超过阈值的具体对手威胁告警。
    sorted_threats = sorted(threat_probs.items(), key=lambda kv: (-kv[1], kv[0]))
    max_threat_prob = sorted_threats[0][1] if sorted_threats else 0.0

    opp_read_alerts: list[dict[str, Any]] = []
    opp_read_alerts_zh: list[str] = []
    if not uncertainty_abstained:
        for name, prob in sorted_threats:
            if prob < cfg.threat_alert_threshold:
                break
            if len(opp_read_alerts) >= cfg.max_alerts:
                break
            desc_zh, tag_zh = OPP_THREAT_ZH.get(name, (name, "未知威胁"))
            pct = int(round(prob * 100.0))
            severity = "high" if prob >= cfg.high_threat_threshold else "medium"
            text_zh = f"{desc_zh}概率 {pct}%"
            opp_read_alerts.append(
                {
                    "key": name,
                    "tag_zh": tag_zh,
                    "label_zh": desc_zh,
                    "prob": round(prob, 4),
                    "pct": pct,
                    "severity": severity,
                }
            )
            opp_read_alerts_zh.append(text_zh)

    # 3) 双分支条件浅树解说。
    root_step = _normalize_step(trace.get("plan_root"))
    raw_pass = trace.get("plan_if_pass")
    if isinstance(raw_pass, Mapping):
        pass_steps = [_normalize_step(raw_pass)]
    elif isinstance(raw_pass, Sequence) and not isinstance(raw_pass, (str, bytes)):
        pass_steps = [_normalize_step(s) for s in raw_pass]
    else:
        pass_steps = []

    raw_disrupt = trace.get("plan_if_disrupt")
    if isinstance(raw_disrupt, Sequence) and not isinstance(raw_disrupt, (str, bytes)):
        disrupt_steps = [_normalize_step(s) for s in raw_disrupt]
    else:
        disrupt_steps = [_normalize_step(raw_disrupt)]

    root_action_zh = _format_plan_step_zh(root_step, entity_labels=entity_labels, action_labels=action_labels)
    active_pass_phrases = [
        _format_plan_step_zh(s, entity_labels=entity_labels, action_labels=action_labels)
        for s in pass_steps
        if s["verb"] != PlanVerb.END_PLAN.name
    ]
    active_disrupt_phrases = [
        _format_plan_step_zh(s, entity_labels=entity_labels, action_labels=action_labels)
        for s in disrupt_steps
        if s["verb"] != PlanVerb.END_PLAN.name
    ]

    pass_line_zh = "，随后".join(active_pass_phrases) if active_pass_phrases else "保持当前阵型并结束本轮投入"
    disrupt_line_zh = (
        "，随后".join(active_disrupt_phrases) if active_disrupt_phrases else "停止追加投入，留费转入稳健防守"
    )

    if branch_div >= 0.45:
        div_level = "high"
    elif branch_div >= 0.15:
        div_level = "medium"
    else:
        div_level = "low"

    if uncertainty_abstained:
        uncertainty_note_zh: str | None
        if "high_read_entropy" in abstention_reasons:
            ent_pct = int(round(read_entropy * 100.0))
            uncertainty_note_zh = (
                f"暗区信息不足（读牌不确定度 {ent_pct}%），AI 不强行猜测对手手牌，建议按公开盘面稳健应对。"
            )
        else:
            uncertainty_note_zh = (
                "当前非高危交锋或分叉节点且条件分支差异极小，暗区信息不足，"
                "AI 不强行猜测对手手牌，建议按公开盘面稳健应对。"
            )
        root_zh = f"公开盘面参考起手：{root_action_zh}"
        if_pass_zh = f"常规推进参考：{pass_line_zh}"
        if_disrupt_zh = "若遭遇意外反制：按公开盘面止损保核，避免盲目赌暗手"
        branch_summary_zh = f"{uncertainty_note_zh} 公开推进可先「{root_action_zh}」。"
    else:
        uncertainty_note_zh = None
        root_zh = f"当步起手意图：{root_action_zh}"
        if_pass_zh = f"若对手不响应 → {pass_line_zh}"
        if_disrupt_zh = f"若对手强行反制 → {disrupt_line_zh}"
        branch_summary_zh = f"{if_pass_zh}；{if_disrupt_zh}。"

    # 4) 裁决与直白中文标题。
    has_high_threat = max_threat_prob >= cfg.high_threat_threshold
    if uncertainty_abstained:
        verdict = VERDICT_UNCERTAIN_ABSTAIN
        if "high_read_entropy" in abstention_reasons:
            headline_zh = f"{gate_mode_zh} · 暗区信息不足（AI 主动弃权读牌）"
        else:
            headline_zh = f"{gate_mode_zh} · 按公开盘面稳健推进"
    elif has_high_threat:
        verdict = VERDICT_HIGH_ALERT_BRANCH
        window_prefix = "高危交锋窗" if gate_mode == "showdown_chain" else "高危主阶段"
        headline_zh = f"{window_prefix} · {stance_short_zh}"
    else:
        verdict = VERDICT_TACTICAL_PLAN
        headline_zh = f"{gate_mode_zh} · {stance_short_zh}"

    # 5) 公开胜率修正说明（仅有限值且超过展示阈值时附注）。
    value_summary_zh: str | None = None
    if v_base is not None and v_cot is not None:
        delta_pp = (v_cot - v_base) * 100.0
        if abs(delta_pp) >= cfg.min_value_delta_note_pp:
            direction = "上调" if delta_pp > 0 else "下调"
            value_summary_zh = (
                f"结合条件规划后公开胜率由 {v_base * 100.0:.1f}% {direction}至 "
                f"{v_cot * 100.0:.1f}%（{delta_pp:+.1f} pp）。"
            )
        else:
            value_summary_zh = f"公开盘面评估胜率约 {v_cot * 100.0:.1f}%（与底座判断一致）。"

    # 6) 拼接完整中文解说段落，供复盘抽屉或 CLI 一步展示。
    parts = [f"【{headline_zh}】"]
    if uncertainty_note_zh is not None:
        parts.append(uncertainty_note_zh)
    elif opp_read_alerts_zh:
        parts.append("读牌警示：" + "；".join(opp_read_alerts_zh) + "。")
    else:
        parts.append("读牌判断：当前未检测到高置信对手即时反制威胁。")
    parts.append(stance_and_reserve_zh)
    if not uncertainty_abstained:
        parts.append(f"条件分支：{root_zh}；{branch_summary_zh}")
    else:
        parts.append(f"参考路线：{root_zh}。")
    if value_summary_zh is not None:
        parts.append(value_summary_zh)

    card: dict[str, Any] = {
        "schema_version": COT_COACH_CARD_SCHEMA_VERSION,
        "verdict": verdict,
        "uncertainty_abstained": uncertainty_abstained,
        "abstention_reasons": abstention_reasons,
        "uncertainty_note_zh": uncertainty_note_zh,
        "headline_zh": headline_zh,
        "gate_active": gate_active,
        "gate_mode": gate_mode,
        "gate_mode_zh": gate_mode_zh,
        "gate_reasons": gate_reasons,
        "gate_reasons_zh": gate_reasons_zh,
        "read_entropy": round(read_entropy, 6),
        "public_risk_score": round(public_risk, 6),
        "max_threat_prob": round(max_threat_prob, 6),
        "opp_read_alerts_zh": opp_read_alerts_zh,
        "opp_read_alerts": opp_read_alerts,
        "stance": stance_key,
        "stance_zh": stance_short_zh,
        "reserve_bucket": reserve_bucket,
        "stance_and_reserve_zh": stance_and_reserve_zh,
        "conditional_branches_zh": {
            "root_zh": root_zh,
            "if_opp_pass_zh": if_pass_zh,
            "if_opp_disrupts_zh": if_disrupt_zh,
            "summary_zh": branch_summary_zh,
            "branch_divergence": round(branch_div, 6),
            "divergence_level": div_level,
        },
        "value_summary_zh": value_summary_zh,
        "v_pub_base_prob": round(v_base, 6) if v_base is not None else None,
        "v_pub_cot_prob": round(v_cot, 6) if v_cot is not None else None,
        "full_commentary_zh": " ".join(parts),
    }
    # 启动期严格断言输出不含 NaN/Inf，避免前端 JSON 解析崩溃。
    json.dumps(card, ensure_ascii=False, allow_nan=False)
    return card


def format_cot_coach_cards_from_output(
    wrapper: BeliefPlanCoTWrapper,
    output: CoTForwardOutput,
    *,
    entity_labels_by_frame: Sequence[Mapping[int | str, str] | None] | None = None,
    action_labels: Mapping[str, str] | None = None,
    config: CoTCoachConfig | None = None,
) -> list[dict[str, Any]]:
    """一步将 `BeliefPlanCoTWrapper` 批次前向输出转换为中文复盘卡片列表

    Args:
        wrapper: V8.5 思维链包装模型实例。
        output: `wrapper(...)` 返回的批次前向结果。
        entity_labels_by_frame: 可选逐帧实体槽位中文名映射序列。
        action_labels: 可选动作中文覆写表。
        config: 可选复盘卡片生成配置。

    Returns:
        按批次帧序排列的中文战略复盘卡片字典列表。
    """
    traces = extract_cot_explanations(wrapper, output)
    cards: list[dict[str, Any]] = []
    for idx, trace in enumerate(traces):
        ent_map = None
        if entity_labels_by_frame is not None and idx < len(entity_labels_by_frame):
            ent_map = entity_labels_by_frame[idx]
        cards.append(
            format_cot_coach_card(
                trace,
                entity_labels=ent_map,
                action_labels=action_labels,
                config=config,
            )
        )
    return cards
