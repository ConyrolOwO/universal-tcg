"""视图投影：把引擎状态裁剪成某个席位可见的视图模型。

零泄露铁律由本模块在服务端强制执行：

- 手牌、盖伏牌面、牌库位置和展示记录只取自观看席位的引擎观察；
- 展示快照独立于当前牌面，不能用来推断手牌或牌库现状；
- 轮到 AI 行动时，AI 的手牌与选票不下发给人类席位；
- 分析结果只下发观看席位自己的。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import labels
from .catalog import CardCatalog

#: 席位视图（默认）：只看得到自己的隐藏信息。
VIEW_SEAT = "seat"
#: 上帝视角（观战 / 复盘 / 显式开启）：可看当前行动方的手牌与全部分析。

#: 获胜所需分数。
SCORE_GOAL = 8

CardNamer = Callable[[str | None, str], str]


#: 目标选择类候选（引擎用它们收集法术 / 异能的目标）。
_TARGET_KINDS = frozenset({"SelectSpellTarget", "SelectTarget", "Target", "SelectChainSpell"})

#: 使用 aux 存放落点区域编号的动作码（用于兼容旧版桥接未填充 destination 的选票）。
ZONE_DEST_ACTION_KINDS: dict[int, str] = {
    0x2C0: "ChooseSpellZone",
    0x274: "ChooseTriggerZone",
    0x2B1: "SelectOrderedDestination",
    0x27F: "ChooseReplayDestination",
    261: "ChooseTokenDestination",
}

#: 区域落点选择类动作名。
_ZONE_CHOICE_KINDS = frozenset({*ZONE_DEST_ACTION_KINDS.values(), "SelectInstructedUnitDestination"})

#: 纯资源转换动作（横置 / 回收符文），不算「有意义的行动」。
RESOURCE_KINDS = frozenset({"ExhaustRune", "RecycleRune", "TapRune"})


def _acting_resources(desc: dict[str, Any]) -> dict[str, Any]:
    """返回当前行动方的资源摘要。"""
    seat = int(desc.get("active_seat") or 0)
    for res in desc.get("resources") or []:
        if int(res.get("seat", -1)) == seat:
            return res
    return {}


def candidate_affordable(cand: dict[str, Any], res: dict[str, Any]) -> bool:
    """判断引擎候选是否可支付。

    V136 权威 Rust 引擎在生成 `candidates` 时已完整校验可支付性（包括回收已横置符文、
    传奇产费、费用减免与交锋能量等）。旧版按 `need_e + need_p <= ready_runes` 的近似估算
    会误杀「1 就绪符文 + 回收已横置符文」打出的 `蔑视` / `距破之舞` / `盖伏待命`，进而触发
    错误的自动让过，因此此处直接采信权威引擎给出的合法候选集合。

    Args:
        cand: 引擎候选。
        res: 行动方资源摘要（保留签名兼容调用方）。

    Returns:
        始终为 True。
    """
    _ = (cand, res)
    return True


def human_has_option(desc: dict[str, Any]) -> bool:
    """判断行动方是否有「有意义的可用行动」（用于自动让过）。

    Args:
        desc: 引擎公开状态。

    Returns:
        是否存在付得起、且不是纯资源转换 / 让过 / 结束回合的候选。
    """
    res = _acting_resources(desc)
    for cand in desc.get("candidates") or []:
        kind = str(cand.get("action_kind") or "")
        if kind in RESOURCE_KINDS or kind in ("Pass", "EndTurn"):
            continue
        if candidate_affordable(cand, res):
            return True
    return False


def _guidance_title(
    desc: dict[str, Any],
    kind: str,
    name: str,
    already: list[str],
    candidates: list[dict[str, Any]],
) -> str:
    """生成一句「现在要做什么」的中文指引。

    Args:
        desc: 引擎公开状态。
        kind: 选票种类。
        name: 来源卡的展示名（已本地化）。
        already: 已选目标名。
        candidates: 候选列表。

    Returns:
        中文指引。
    """
    label = f"「{name}」" if name else ""
    kinds = {str(c.get("action_kind") or "") for c in candidates}
    window = str(desc.get("window") or "")
    if kind == "RevealedHand" or window.startswith("RevealedHand") or kinds & {"PickRevealedHand", "RevealedHand"}:
        return "从对手展示的手牌中选择一张" + (f"，结算{label}" if label else "")
    if kinds & {"PredictKeep", "PredictRecycle"}:
        return "洞察牌库顶，选择保留或回收到牌库底"
    if kind == "Option":
        if kinds & _TARGET_KINDS:
            return f"为{label}选择第 {len(already) + 1} 个目标" if label else f"选择第 {len(already) + 1} 个目标"
        if kinds & _ZONE_CHOICE_KINDS:
            return f"为{label}选择目标区域" if label else "选择目标区域"
        if window.startswith("Mulligan"):
            return "起手调度：点选要换掉的手牌，再确认提交"
        if (desc.get("chain") or []) and "Pass" in kinds:
            top = (desc.get("chain") or [])[-1]
            top_name = str(top.get("_zh_name") or top.get("name") or "")
            if top_name:
                return f"连锁响应（链顶「{top_name}」待结算）：可响应，或点「让过」结算"
            return "连锁响应：可施放法术 / 发动异能响应，或点「让过」结算"
        if "PayTriggerFee" in kinds:
            return (
                f"是否支付触发费用以发动{label}？（系统会自动扣费并入链，无需手动点符文）"
                if label
                else "是否支付触发费用？"
            )
        if window.startswith("Showdown"):
            return "交锋：选择行动，或让过"
        if "EndTurn" in kinds:
            return "你的行动窗口：打出牌、移动单位、横置符文产费，或结束回合"
        return f"为{label}选择行动" if label else "选择行动"
    prefix = f"为{label}" if label else ""
    if kind in ("Set", "Ordered"):
        schema = desc.get("choice_schema") or {}
        total = schema.get("max")
        minimum = schema.get("min") or 0
        order = "按顺序" if kind == "Ordered" else ""
        limit = "最多" if minimum == 0 else ""
        count = f"{minimum}–{total}" if minimum and minimum != total else str(total)
        total_text = f" {count} 项" if total else ""
        return f"{prefix}{order}{limit}选择{total_text}"
    if kind == "Allocate":
        return f"{prefix}分配数值"
    if kind == "Amount":
        return f"{prefix}选择数值"
    return "选择行动"


def card_view(card: dict[str, Any], catalog: CardCatalog, *, hidden: bool = False) -> dict[str, Any]:
    """把引擎卡牌字典投影成前端卡牌对象。

    Args:
        card: 引擎返回的卡牌字典。
        catalog: 卡表。
        hidden: 是否隐藏牌面（盖伏 / 未知牌）。

    Returns:
        前端卡牌对象。
    """
    handle = card.get("handle")
    if hidden or not card.get("card_id"):
        return {"handle": handle, "back": True}
    card_id = str(card["card_id"])
    info = catalog.get(card_id) or {}
    return {
        "handle": handle,
        "card_id": card_id,
        "name": info.get("zh_name") or info.get("en_name") or card.get("name") or card_id,
        "en_name": info.get("en_name") or "",
        "controller": card.get("controller"),
        "owner": card.get("owner"),
        "zone": card.get("zone"),
        "zone_id": card.get("zone_id"),
        "exhausted": bool(card.get("exhausted")),
        "ready": bool(card.get("ready", not card.get("exhausted"))),
        "damage": int(card.get("damage") or 0),
        "might": int(card.get("might") or 0),
        "base_might": int(card.get("base_might") or 0),
        "combat_might": int(card.get("might") or 0) - int(card.get("damage") or 0),
        "statuses": dict(card.get("statuses") or {}),
        "energy": int(card.get("energy") or 0),
        "power": int(card.get("power") or 0),
        "power_domains": int(card.get("power_domains") or 0),
        "card_types": list(card.get("card_types") or []),
        "keywords": list(card.get("keywords") or []),
        "attached_to": list(card.get("attached_to") or []),
    }


def ref_view(ref: Any, catalog: CardCatalog) -> dict[str, Any] | None:
    """把候选 / 连锁里的卡牌引用投影成轻量引用。

    Args:
        ref: 引擎返回的引用字典。
        catalog: 卡表。

    Returns:
        `{card_id, handle, name, zone, zone_id}`；不是字典时返回 None。
    """
    if not isinstance(ref, dict):
        return None
    card_id = ref.get("card_id")
    return {
        "card_id": card_id,
        "handle": ref.get("handle"),
        "name": catalog.name(card_id, ref.get("name") or ""),
        "zone": ref.get("zone"),
        "zone_id": ref.get("zone_id"),
    }


def candidate_label_zh(
    cand: dict[str, Any],
    name_of: CardNamer,
    viewer_seat: int,
    *,
    prompt_source_name: str = "",
) -> str:
    """把候选动作渲染成中文标签。

    Args:
        cand: 引擎候选字典。
        name_of: 卡牌取名函数 `(card_id, fallback) -> str`。
        viewer_seat: 观看席位（决定区域文案的相对视角）。
        prompt_source_name: 可选的提示来源卡中文名（用于补齐触发费用等无主体按钮的来源卡名）。

    Returns:
        中文标签。
    """
    action_kind = str(cand.get("action_kind") or "")
    parts = [labels.action_kind_zh(action_kind)]
    subj = cand.get("subject")
    if isinstance(subj, dict) and (subj.get("card_id") or subj.get("name")):
        parts.append(name_of(subj.get("card_id"), subj.get("name") or ""))
    elif action_kind == "PlaySpell":
        parts.append("牌名未公开")
    elif prompt_source_name and action_kind in (
        "PayTriggerFee",
        "SkipTriggerFee",
        "AcceptTrigger",
        "DeclineTrigger",
    ):
        suffix = f"{prompt_source_name}（自动扣费）" if action_kind == "PayTriggerFee" else prompt_source_name
        parts.append(suffix)
    tgt = cand.get("target")
    if isinstance(tgt, dict) and (tgt.get("card_id") or tgt.get("name")):
        parts.append("→ 目标:" + name_of(tgt.get("card_id"), tgt.get("name") or ""))
    dest = cand.get("destination")
    if isinstance(dest, dict) and dest.get("zone"):
        raw_zone = str(dest["zone"])
        zone_text = labels.zone_zh(raw_zone, viewer_seat)
        if zone_text == raw_zone:
            localized = name_of(None, raw_zone)
            if localized:
                zone_text = localized
        parts.append("→ " + zone_text)
    if cand.get("mode") is not None:
        parts.append(f"[模式 {cand['mode']}]")
    if cand.get("amount") is not None:
        parts.append(f"[{cand['amount']}]")
    cost = cand.get("cost")
    if isinstance(cost, dict):
        energy = int(cost.get("energy") or 0)
        power = int(cost.get("power") or 0)
        if energy or power:
            parts.append(f"({energy}费/{power}力)" if power else f"({energy}费)")
    return " · ".join(parts)


def candidate_view(
    cand: dict[str, Any],
    catalog: CardCatalog,
    viewer_seat: int,
    *,
    affordable: bool = True,
    prompt_source_name: str = "",
) -> dict[str, Any]:
    """投影单个候选动作。

    Args:
        cand: 引擎候选字典。
        catalog: 卡表。
        viewer_seat: 观看席位。
        affordable: 按当前资源估算是否付得起。
        prompt_source_name: 可选的提示来源卡中文名。

    Returns:
        前端候选对象。
    """
    dest = cand.get("destination")
    dest_view = None
    if isinstance(dest, dict):
        zone = str(dest.get("zone") or "")
        zone_zh = labels.zone_zh(zone, viewer_seat)
        if zone and zone_zh == zone:
            zone_zh = catalog.zh_name_by_en(zone) or zone_zh
        dest_view = {
            "zone": zone,
            "zone_id": dest.get("zone_id"),
            "zone_zh": zone_zh,
        }
    return {
        "idx": int(cand["idx"]),
        "kind": cand.get("action_kind"),
        "kind_zh": labels.action_kind_zh(str(cand.get("action_kind") or "")),
        "label_zh": candidate_label_zh(cand, catalog.name, viewer_seat, prompt_source_name=prompt_source_name),
        "subject": ref_view(cand.get("subject"), catalog),
        "target": ref_view(cand.get("target"), catalog),
        "destination": dest_view,
        "cost": cand.get("cost"),
        "mode": cand.get("mode"),
        "amount": cand.get("amount"),
        "affordable": bool(affordable),
    }


#: 引擎里基地区域编号的兜底值（S0 / S1），仅在场上与候选都推不出来时使用。
_BASE_ZONE_FALLBACK = {0: 7, 1: 19}


def _base_zone_id(desc: dict[str, Any], seat: int) -> int:
    """返回某席位基地的区域编号。

    引擎的公开状态里没有直接的区域表，这里优先从场上单位与候选落点里推断。

    Args:
        desc: 引擎公开状态。
        seat: 席位。

    Returns:
        基地区域编号。
    """
    label = f"S{seat} base"
    for card in desc.get("board") or []:
        if card.get("zone") == label and card.get("zone_id") is not None:
            return int(card["zone_id"])
    for cand in desc.get("candidates") or []:
        dest = cand.get("destination")
        if isinstance(dest, dict) and dest.get("zone") == label and dest.get("zone_id") is not None:
            return int(dest["zone_id"])
    return _BASE_ZONE_FALLBACK.get(seat, 0)


def _zone_label_map(desc: dict[str, Any]) -> dict[int, str]:
    """从公开状态收集区域编号到引擎区域名的映射。"""
    zones: dict[int, str] = {
        _base_zone_id(desc, 0): "S0 base",
        _base_zone_id(desc, 1): "S1 base",
    }
    for bf in desc.get("battlefields") or []:
        if bf.get("zone_id") is not None:
            zid = int(bf["zone_id"])
            zones[zid] = str(bf.get("name") or f"battlefield {zid}")
    for card in desc.get("board") or []:
        if card.get("zone_id") is not None and card.get("zone"):
            zones.setdefault(int(card["zone_id"]), str(card["zone"]))
    for cand in desc.get("candidates") or []:
        dest = cand.get("destination")
        if isinstance(dest, dict) and dest.get("zone_id") is not None and dest.get("zone"):
            zones.setdefault(int(dest["zone_id"]), str(dest["zone"]))
    return zones


def enrich_public_desc(desc: dict[str, Any]) -> dict[str, Any]:
    """补齐选区域类候选的正式动作名与落点区域（兼容未重编桥接动态库）。

    Args:
        desc: 引擎 `describe_public_slot` 解析后的公开状态字典。

    Returns:
        就地补齐后的同一公开状态字典。
    """
    candidates = desc.get("candidates")
    if not candidates:
        return desc
    zone_labels: dict[int, str] | None = None
    for cand in candidates:
        if not isinstance(cand, dict):
            continue
        code = cand.get("kind_code")
        if code not in ZONE_DEST_ACTION_KINDS:
            continue
        if cand.get("action_kind") in (None, "", "RuleChoice"):
            cand["action_kind"] = ZONE_DEST_ACTION_KINDS[int(code)]
        if cand.get("destination") is None and cand.get("aux") is not None:
            if zone_labels is None:
                zone_labels = _zone_label_map(desc)
            zid = int(cand["aux"])
            zname = zone_labels.get(zid)
            if zname:
                cand["destination"] = {"zone_id": zid, "zone": zname}
    return desc


def _seat_view(
    zone: dict[str, Any],
    res: dict[str, Any],
    board: list[dict[str, Any]],
    battlefield_zone_ids: set[int],
    observer: int,
    catalog: CardCatalog,
    meta: dict[str, Any],
    desc: dict[str, Any],
) -> dict[str, Any]:
    """投影单个席位的公开信息。"""
    seat = int(zone["seat"])
    base = [
        card_view(c, catalog)
        for c in board
        if int(c.get("zone_id", -1)) not in battlefield_zone_ids and int(c.get("controller", -1)) == seat
    ]
    hand: dict[str, Any] = {"count": int(zone.get("hand_count") or 0)}
    if seat == observer and desc.get("hand"):
        hand["cards"] = [card_view(c, catalog) for c in desc["hand"]]
    elif seat != observer and zone.get("visible_hand"):
        hand["revealed_cards"] = [card_view(c, catalog) for c in zone["visible_hand"]]
    power = {labels.domain_zh(i): int(v) for i, v in enumerate(res.get("power") or []) if int(v) > 0}
    return {
        "seat": seat,
        "name": meta.get("name"),
        "agent": meta.get("agent"),
        "deck": meta.get("deck"),
        "legend": [card_view(c, catalog) for c in zone.get("legend") or []],
        "champion": [card_view(c, catalog) for c in zone.get("champion") or []],
        "runes": {
            "cards": [card_view(r, catalog) for r in zone.get("runes") or []],
            "energy": int(res.get("energy") or 0),
            "energy_showdown": int(res.get("energy_showdown") or 0),
            "power": power,
            "wild": int(res.get("wild_power") or 0),
            "rune_deck_count": int(zone.get("rune_deck_count") or 0),
            "ready": int(sum(int(x) for x in res.get("ready_runes") or [])),
            "total": int(sum(int(x) for x in res.get("rune_totals") or [])),
        },
        "base": base,
        "base_zone_id": _base_zone_id(desc, seat),
        "hand": hand,
        "deck_count": int(zone.get("deck_count") or 0),
        "discard": [card_view(c, catalog) for c in zone.get("discard") or []],
        "banish": [card_view(c, catalog) for c in zone.get("banish") or []],
    }


def _facedown_view(card: dict[str, Any], catalog: CardCatalog) -> dict[str, Any]:
    """盖伏是牌的摆放状态，能否查看牌面由当前观察决定。"""
    revealed = bool(card.get("card_id"))
    return dict(
        card_view(card, catalog, hidden=not revealed),
        facedown=True,
        revealed_to_viewer=revealed,
        controller=card.get("controller"),
    )


def _battlefield_views(desc: dict[str, Any], catalog: CardCatalog) -> list[dict[str, Any]]:
    """投影战场区。"""
    board = desc.get("board") or []
    out: list[dict[str, Any]] = []
    for bf in desc.get("battlefields") or []:
        zone_id = int(bf["zone_id"])
        here = [c for c in board if int(c.get("zone_id", -1)) == zone_id]
        out.append(
            {
                "zone_id": zone_id,
                "handle": bf.get("handle"),
                "card": card_view(bf, catalog),
                "controller": bf.get("controller"),
                "scored": list(bf.get("scored") or []),
                "units": [card_view(c, catalog) for c in here if not c.get("hidden_back")],
                "hidden": [_facedown_view(c, catalog) for c in here if c.get("hidden_back")],
            }
        )
    return out


def information_event_view(
    event: dict[str, Any], catalog: CardCatalog, observer: int, turn: int, step: int
) -> dict[str, Any]:
    """把本席位的引擎信息事件投影为带中文摘要的记录

    Args:
        event: 引擎已按观看席位筛选的单条事件。
        catalog: 牌名和卡面目录。
        observer: 观看席位。
        turn: 首次观察到事件的回合。
        step: 首次观察到事件的决策步。

    Returns:
        含展示时刻、卡面列表和日志摘要的事件。
    """
    kind, player = event["kind"], event["player"]
    raw_cards = [event["card"]] if event.get("card") else event.get("cards") or []
    cards = [card_view(card, catalog) for card in raw_cards]
    names = "、".join(card["name"] for card in cards)
    who = labels.seat_zh(player, observer)
    summaries = {
        "hand_revealed": f"{who}展示手牌（共 {len(cards)} 张）{names}",
        "hand_reveal_ended": f"{who}结束展示手牌",
        "facedown_viewing_granted": "本回合可查看对手正面朝下的卡牌",
        "deck_top_revealed": f"{who}揭示牌库顶的「{names}」",
        "inspected_deck_card_revealed": f"{who}揭示检视的牌库牌「{names}」",
    }
    return {
        **{key: event[key] for key in ("seq", "kind", "player", "item_id", "viewer") if key in event},
        "turn": event.get("turn", turn),
        "step": step,
        "cards": cards,
        "summary_zh": summaries.get(kind, "展示卡牌"),
    }


def _disclosures(desc: dict[str, Any], catalog: CardCatalog, observer: int, meta: dict[str, Any]) -> dict[str, Any]:
    """从当前观察重建展示历史和实时授权，历史快照不会延长牌面可见期。"""
    turn = int(desc.get("turn") or 0)
    times = meta.get("event_times") or {}
    events = []
    latest = None
    granted = False
    for raw in desc.get("information_events") or []:
        if raw.get("viewer", observer) != observer:
            continue
        when = times.get(raw["seq"], (turn, meta.get("step", 0)))
        event = information_event_view(raw, catalog, observer, *when)
        events.append(event)
        if event["kind"] == "hand_revealed" and event["player"] != observer:
            latest = {key: event[key] for key in ("seq", "turn", "step", "player", "cards")}
        if event["kind"] == "facedown_viewing_granted" and event["turn"] == turn and event.get("viewer") == observer:
            granted = True
    return {
        "viewer_seat": observer,
        "events": events,
        "active_facedown_view": granted and not desc.get("done"),
        "latest_opp_hand_reveal": latest,
        "known_deck_positions": [
            dict(card_view(c, catalog), seat=c["seat"], slot=c["slot"]) for c in desc.get("known_deck_positions") or []
        ],
    }


def _chain_views(desc: dict[str, Any], catalog: CardCatalog) -> list[dict[str, Any]]:
    """投影连锁栈（引擎顺序为链底到链顶）。"""
    out: list[dict[str, Any]] = []
    for item in desc.get("chain") or []:
        out.append(
            {
                "id": item.get("id"),
                "kind": item.get("kind"),
                "controller": item.get("controller"),
                "card": card_view(item, catalog),
                "source": ref_view(item.get("source"), catalog),
                "targets": [ref_view(t, catalog) for t in item.get("targets") or []],
                "target_chain_ids": list(item.get("target_chain_ids") or []),
                "target_player": item.get("target_player"),
                "target_zone": item.get("target_zone"),
                "is_reflexive": bool(item.get("is_reflexive")),
                "is_scoring_trigger": bool(item.get("is_scoring_trigger")),
            }
        )
    return out


def _ballot_view(
    desc: dict[str, Any],
    viewer_seat: int,
    view_mode: str,
    catalog: CardCatalog,
    ballot_meta: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """投影当前选票；不该让观看席位看到时返回 None。"""
    if desc.get("done"):
        return None
    acting = int(desc.get("active_seat") or 0)
    if acting != viewer_seat:
        return None
    schema = desc.get("choice_schema") or {}
    kind = str(schema.get("kind") or "Option")
    meta = ballot_meta or {}
    res = _acting_resources(desc)
    prompt = desc.get("prompt_context") or {}
    source = prompt.get("source") or {}
    already = [
        catalog.name(t.get("card_id"), str(t.get("name") or ""))
        for t in prompt.get("already_selected_targets") or []
        if t.get("name") or t.get("card_id")
    ]
    raw_candidates = desc.get("candidates") or []
    source_card_id = prompt.get("card_id") or source.get("card_id")
    # 引擎给的提示名是英文原名，优先用卡表里的中文名
    display_name = catalog.name(source_card_id, prompt.get("name") or source.get("name") or "")
    chain_items = desc.get("chain") or []
    if chain_items:
        top = chain_items[-1]
        if isinstance(top, dict):
            top["_zh_name"] = catalog.name(top.get("card_id"), str(top.get("name") or ""))
    amount_meta = None
    if kind == "Amount":
        amount_meta = {
            "min": schema.get("min"),
            "max": schema.get("max"),
            "allowed": list(schema.get("allowed_amounts") or []),
        }
    return {
        "request_id": desc.get("request_id"),
        "kind": kind,
        "schema": schema,
        "window": desc.get("window"),
        "window_zh": labels.window_zh(str(desc.get("window") or "")),
        "prompt": prompt,
        "guidance": {
            "title": _guidance_title(desc, kind, display_name, already, raw_candidates),
            "source_card_id": source_card_id,
            "selected": already,
        },
        "candidates": [
            candidate_view(
                c,
                catalog,
                viewer_seat,
                affordable=candidate_affordable(c, res),
                prompt_source_name=display_name,
            )
            for c in raw_candidates
        ],
        "set_meta": meta.get("set_meta"),
        "alloc_meta": meta.get("alloc_meta"),
        "amount_meta": amount_meta,
    }


def build_view(
    desc: dict[str, Any],
    *,
    viewer_seat: int,
    view_mode: str,
    catalog: CardCatalog,
    match_meta: dict[str, Any],
    ballot_meta: dict[str, Any] | None = None,
    statuses: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """构造完整视图模型。

    Args:
        desc: 引擎 `describe_public_slot` 的解析结果。
        viewer_seat: 观看席位。
        view_mode: 仅允许 `seat`。
        catalog: 卡表。
        match_meta: 对局级元数据，键为 `match_id / mode / step / seats / log /
            winrate / xray / can / thinking / priority_mode`。
        ballot_meta: 选票附加元数据（`set_meta` / `alloc_meta`）。
        statuses: 场上单位 handle 到运行时状态的映射（见 `statuses.py`）。

    Returns:
        可直接 JSON 序列化的视图模型。
    """
    acting = int(desc.get("active_seat") or 0)
    if view_mode != VIEW_SEAT:
        raise ValueError("仅允许席位投影")
    observer = viewer_seat
    if (
        type(observer) is not int
        or observer not in (0, 1)
        or type(desc.get("viewer_seat")) is not int
        or desc["viewer_seat"] != observer
    ):
        raise ValueError("原生描述与授权席位不一致")
    desc = enrich_public_desc(desc)
    board = [dict(card) for card in desc.get("board") or []]
    if statuses:
        for card in board:
            handle = card.get("handle")
            # 盖伏牌的 handle 是字符串（如 back:placed:1），不能当整数用
            status = statuses.get(handle) if isinstance(handle, int) else None
            if status:
                card["statuses"] = status
    battlefield_zone_ids = {int(b["zone_id"]) for b in desc.get("battlefields") or []}
    res_by_seat = {int(r["seat"]): r for r in desc.get("resources") or []}
    seat_metas = match_meta.get("seats") or [{}, {}]
    seats = [
        _seat_view(
            zone,
            res_by_seat.get(int(zone["seat"]), {}),
            board,
            battlefield_zone_ids,
            observer,
            catalog,
            seat_metas[int(zone["seat"])] if int(zone["seat"]) < len(seat_metas) else {},
            desc,
        )
        for zone in desc.get("zones") or []
    ]
    seats.sort(key=lambda s: s["seat"])
    xray = match_meta.get("xray")
    if xray and int(xray.get("viewer_seat", -1)) != viewer_seat:
        xray = None
    window = str(desc.get("window") or "")
    return {
        "match_id": match_meta.get("match_id"),
        "revision": match_meta.get("revision", 0),
        "xray_enabled": match_meta.get("xray_enabled", False),
        "coach_agent": match_meta.get("coach_agent", ""),
        "mode": match_meta.get("mode"),
        "step": match_meta.get("step", 0),
        "turn": int(desc.get("turn") or 0),
        "phase": desc.get("phase"),
        "phase_zh": labels.phase_zh(str(desc.get("phase") or "")),
        "window": window,
        "window_zh": labels.window_zh(window),
        "active_seat": acting,
        "priority_seat": desc.get("priority_seat"),
        "viewer_seat": viewer_seat,
        "view_mode": view_mode,
        "priority_mode": match_meta.get("priority_mode", "full"),
        "scores": list(desc.get("scores") or []),
        "goal": SCORE_GOAL,
        "done": bool(desc.get("done")),
        "winner_seat": desc.get("winner_seat"),
        "seats": seats,
        "battlefields": _battlefield_views(dict(desc, board=board), catalog),
        "disclosures": _disclosures(desc, catalog, observer, match_meta),
        "chain": _chain_views(desc, catalog),
        "showdown": desc.get("showdown"),
        "ballot": _ballot_view(desc, viewer_seat, view_mode, catalog, ballot_meta),
        "log": match_meta.get("log") or [],
        "winrate": match_meta.get("winrate") or [],
        "xray": xray,
        "can": match_meta.get("can") or {},
        "thinking": match_meta.get("thinking"),
    }
