//! 只在原生投票已经拒绝之后标注来源违规，绝不构造动作。
use super::{triggers::Evidence, *};
use crate::CardMap;

const WEAPONMASTER_HOSTS: &[&str] = &[
    "riftbound:armed-assailant",
    "riftbound:combat-chef",
    "riftbound:jax-unrelenting",
    "riftbound:lucian-merciless",
    "riftbound:master-bingwen",
    "riftbound:ornn-forge-god",
    "riftbound:riven-shattered",
    "riftbound:sand-soldier",
    "riftbound:sentinel-adept",
    "riftbound:veteran-poro",
    "riftbound:yone-blademaster",
];

const DOMAIN_EQUIP_GEAR: &[&str] = &[
    "riftbound:b-f-sword",
    "riftbound:blade-of-the-ruined-king",
    "riftbound:blighted-battleaxe",
    "riftbound:boneshiver",
    "riftbound:boots-of-swiftness",
    "riftbound:brutalizer",
    "riftbound:cloth-armor",
    "riftbound:cull",
    "riftbound:doran-s-blade",
    "riftbound:doran-s-ring",
    "riftbound:doran-s-shield",
    "riftbound:experimental-hexplate",
    "riftbound:eye-of-the-herald",
    "riftbound:guardian-angel",
    "riftbound:hand-hammer",
    "riftbound:hexdrinker",
    "riftbound:hunter-s-machete",
    "riftbound:last-rites",
    "riftbound:long-sword",
    "riftbound:pendulum-blade",
    "riftbound:recurve-bow",
    "riftbound:sacred-shears",
    "riftbound:serrated-dirk",
    "riftbound:shady-spectacles",
    "riftbound:skyfall-of-areion",
    "riftbound:soul-sword",
    "riftbound:sterak-s-gage",
    "riftbound:svellsongur",
    "riftbound:the-zero-drive",
    "riftbound:trinity-force",
    "riftbound:warmog-s-armor",
    "riftbound:world-atlas",
];

// CR 821.1.c.3、821.1.c.5。百炼仅减免含 [A] 的装配费，不能免除特定领域符能。
// 只接受本次清池后没有任何产符能、翻回或锁定符文的完整区间。
pub(super) fn unpaid_attachment(
    session: &RiftboundSession<'_, TapeRng>,
    past: &[Intent],
    r: &Value,
    t: &Value,
) -> Option<()> {
    let (accept, select, first, last) = match past {
        [.., accept, select, first, last]
            if accept.kind() == "confirmOptional" && accept.i() + 1 == select.i() =>
        {
            (accept, select, first, last)
        }
        [.., accept, p1, p2, select, first, last]
            if accept.kind() == "confirmOptional"
                && p1.pass()
                && p2.pass()
                && p1.seat != p2.seat
                && accept.i() + 1 == p1.i()
                && p1.i() + 1 == p2.i()
                && p2.i() + 1 == select.i() =>
        {
            (accept, select, first, last)
        }
        _ => return None,
    };
    if !last.pass()
        || !first.pass()
        || select.kind() != "chooseTargets"
        || accept.kind() != "confirmOptional"
        || accept.accepted != Some(true)
        || accept.seat != select.seat
        || first.seat == last.seat
        || select.i() + 1 != first.i()
        || first.i() + 1 != last.i()
    {
        return None;
    }
    let [Some(gear)] = select.targets[..] else {
        return None;
    };
    let host_entity = accept.card?;
    if !DOMAIN_EQUIP_GEAR
        .iter()
        .any(|slug| prompts::card_is(session, gear, slug))
        || !WEAPONMASTER_HOSTS
            .iter()
            .any(|slug| prompts::card_is(session, host_entity, slug))
    {
        return None;
    }
    let finish = Evidence::new(last, r, t)?;
    let attachment = finish.event("equipmentAttached")?;
    let choice = Evidence::new(select, r, t)?;
    let lock = choice.event("resolutionItemConfirmed")?;
    let confirm = Evidence::new(accept, r, t)?;
    let actor = confirm.command["issuedBy"].as_str()?;
    let host = confirm.command["payload"]["cardInstanceId"].as_str()?;
    let equipment = attachment["equipmentCardId"].as_str()?;
    let start = finish
        .before
        .iter()
        .rposition(|e| e["type"] == "runePoolReset")?;
    let settled_ok = if lock["targetIds"] == json!([equipment]) {
        finish.events.iter().any(|e| {
            let s = &e["payload"];
            e["type"] == "resolutionItemSettled"
                && s["sourceCardId"] == host
                && s["sourcePlayer"] == actor
                && s["outcome"] == "resolved"
                && s["chainId"] == lock["chainId"]
                && s["itemId"] == lock["itemId"]
        })
    } else if lock["targetIds"] == json!([host]) {
        finish.events.iter().any(|e| {
            let s = &e["payload"];
            e["type"] == "resolutionItemSettled"
                && s["sourceCardId"] == equipment
                && s["sourcePlayer"] == actor
                && s["outcome"] == "resolved"
                && s["chainId"] == lock["chainId"]
                && s["itemId"] == lock["itemId"]
        }) && finish.events.iter().any(|e| {
            let s = &e["payload"];
            e["type"] == "resolutionItemSettled"
                && s["sourceCardId"] == host
                && s["sourcePlayer"] == actor
                && s["outcome"] == "resolved"
                && s["chainId"] == lock["chainId"]
        })
    } else {
        false
    };
    (attachment["targetUnitId"] == host
        && attachment["playerId"] == actor
        && lock["chainId"].is_string()
        && lock["itemId"].is_string()
        && settled_ok
        && finish.before[start..]
            .iter()
            .chain(finish.events)
            .all(|event| match event["type"].as_str() {
                Some("costPaid") => ["autoFlip", "flipToLock"].iter().all(|k| {
                    event["payload"][k]
                        .as_object()
                        .is_some_and(|m| m.is_empty())
                }),
                Some(
                    "energyGained"
                    | "flippedRunesRecycled"
                    | "runeFlipped"
                    | "runeReclaimed"
                    | "runeFlipToggled",
                ) => false,
                _ => true,
            }))
    .then_some(())
}

// 对方在标签选择前认输也不能抹去定案前已经开放的反应窗口。
pub(super) fn tag_pending_at_concession(
    session: &RiftboundSession<'_, TapeRng>,
    past: &[Intent],
    r: &Value,
    t: &Value,
) -> Option<()> {
    let [.., play, first, last] = past else {
        return None;
    };
    if play.kind() != "playCard"
        || first.kind() != "passReactionFocus"
        || last.kind() != "passReactionFocus"
        || first.seat == last.seat
        || play.i() + 1 != first.i()
        || first.i() + 1 != last.i()
        || !prompts::card_is(session, play.card?, "riftbound:the-list")
    {
        return None;
    }
    let origin = Evidence::new(play, r, t)?;
    let actor = origin.command["issuedBy"].as_str()?;
    let card = origin.command["payload"]["cardInstanceId"].as_str()?;
    let entry = origin.event("reactionWindowEntryAdded")?;
    let window = entry["frameId"].as_str()?;
    let initial = Evidence::new(first, r, t)?;
    let pass = initial.event("reactionWindowFocusPassed")?;
    let reply = Evidence::new(last, r, t)?;
    let second = reply.event("reactionWindowFocusPassed")?;
    let frame = &reply.event("pausedFramePushed")?["frame"];
    let resolving = reply.event("resolutionItemResolving")?;
    let resume = &frame["data"]["resume"];
    (entry["sourceCardId"] == card
        && entry["sourcePlayer"] == actor
        && pass["frameId"] == window
        && pass["passCount"] == 1
        && second["frameId"] == window
        && second["passCount"] == 2
        && frame["promptKind"] == "tagSelect"
        && frame["data"]["cardInstanceId"] == card
        && frame["data"]["playerId"] == actor
        && resolving["itemId"].is_string()
        && resolving["chainId"].is_string()
        && resume["chainId"] == resolving["chainId"]
        && resume["resolutionScope"]["lifecycle"]["item"]["itemId"] == resolving["itemId"])
        .then_some(())
}

pub(super) fn classify(
    cards: &CardMap,
    detail: &Value,
    offer: &Offer,
    c: &Intent,
    next: Option<&Intent>,
    r: &Value,
    t: &Value,
) -> Option<&'static str> {
    if let Some(code) = triggers::violations::classify(cards, detail, offer, c, next, r, t) {
        return Some(code);
    }
    let ev = Evidence::new(c, r, t)?;
    if c.seat != offer.actor
        || ev
            .events
            .iter()
            .any(|e| e["commandId"] != ev.command["commandId"])
    {
        return None;
    }
    match (offer.phase, c.kind()) {
        (
            SessionPhase::Priority(PriorityPrompt::TokenProducer { paying: false, .. }),
            "confirmPromptChoice",
        ) if detail["subject_card_id"] == "riftbound:reckless-innovator"
            && triggers::early_draw_cost(c, r, t) =>
        {
            Some("RB-THEIRS-013")
        }
        (SessionPhase::Priority(PriorityPrompt::InstructedUnit { .. }), "chooseTargets") => {
            let frame = ev.target_frame()?;
            let actor = ev.command["issuedBy"].as_str()?;
            let source = &frame["resume"]["sourceCard"];
            let [target] = ev.command["payload"]["targetIds"].as_array()?.as_slice() else {
                return None;
            };
            let moved = ev.event("cardMoved")?;
            let added = ev.event("resolutionItemAdded")?;
            // CR 428.2 和勘误 192。只标记有直接跨区移动和同一实物入链双证据的局。
            (cards.slug(cards.resolve(source)?.0) == "riftbound:void-burrower"
                && frame["resume"]["sourcePlayer"] == actor
                && frame["displaySet"].as_array()?.contains(target)
                && moved["cardInstanceId"] == *target
                && moved["playerId"] == actor
                && moved["fromZone"] == "mainDeck"
                && moved["toZone"] == "resolveArea"
                && added["sourcePlayer"] == actor
                && added["itemKind"] == "card"
                && added["sourceAbilityRef"]["cardInstanceId"] == *target
                && added["parentItemId"]
                    == frame["resume"]["resolutionScope"]["lifecycle"]["item"]["itemId"]
                && added["chainId"] == frame["resume"]["chainId"]
                && added["chainId"].is_string()
                && added["parentItemId"].is_string())
            .then_some("RB-THEIRS-005")
        }
        (SessionPhase::Effect, "confirmTagSelect")
            if detail["subject_card_id"] == "riftbound:the-list"
                && detail["window"].as_str()?.starts_with("ReadyToResolve")
                && cards::late_tag(c, r, t) =>
        {
            Some("RB-THEIRS-008")
        }
        (
            SessionPhase::Priority(
                PriorityPrompt::TriggerTarget(_) | PriorityPrompt::TriggerFee { .. },
            ),
            "confirmOptional",
        ) if detail["subject_card_id"] == "riftbound:curator-of-the-sands"
            && triggers::early_cost(c, r, t) =>
        {
            Some("RB-THEIRS-009")
        }
        (SessionPhase::Priority(PriorityPrompt::TriggerOpponent { .. }), "confirmPromptChoice")
            if offer.options.len() == 2 =>
        {
            let id = ev.command["payload"]["frameId"].as_str()?;
            let at = ev.before.iter().rposition(|e| {
                e["type"] == "pausedFramePushed" && e["payload"]["frame"]["frameId"] == id
            })?;
            let frame = &ev.before[at]["payload"]["frame"];
            let data = &frame["data"];
            let u = &data["resume"];
            let source = u["sourceCardId"].as_str()?;
            let actor = ev.command["issuedBy"].as_str()?;
            let answer = ev.event("promptChoiceConfirmed")?;
            (frame["promptKind"] == "promptChoice"
                && data["choiceType"] == "yesNo"
                && data["playerId"] == actor
                && data["cardInstanceId"] == source
                && ev.command["payload"]["cardInstanceId"] == source
                && answer["playerId"] == actor
                && answer["cardInstanceId"] == source
                && answer["accepted"].is_boolean()
                && answer["accepted"] == ev.command["payload"]["accepted"]
                && cards.slug(cards.resolve(&u["sourceCard"])?.0) == "riftbound:bewitching-spirit"
                && delayed_choice(&ev.before[..at], u, actor, source).is_some())
            .then_some("RB-THEIRS-003")
        }
        (SessionPhase::Priority(PriorityPrompt::TriggerObjectFee { .. }), "chooseTargets")
            if offer.kind(0x2d2).is_some() =>
        {
            let frame = ev.target_frame()?;
            let u = &frame["resume"];
            let next = next?;
            if cards.slug(cards.resolve(&u["sourceCard"])?.0) != "riftbound:deceiver"
                || next.i() != c.i() + 1
                || next.kind() != "chooseTargets"
                || next.seat != c.seat
            {
                return None;
            }
            locked_target(&ev, &Evidence::new(next, r, t)?, u)?;
            Some("RB-THEIRS-002")
        }
        (SessionPhase::Priority(PriorityPrompt::TriggerTarget(_)), "chooseTargets")
            if offer.kind(0x279).is_some() =>
        {
            declined_shield(&ev)?;
            Some("RB-THEIRS-001")
        }
        (SessionPhase::TriggerOrder, "confirmPromptChoice")
            if detail["subject_card_id"] == "riftbound:jayce-hammer-in-hand" =>
        {
            let id = ev.command["payload"]["frameId"].as_str()?;
            let at = ev.before.iter().rposition(|e| {
                e["type"] == "pausedFramePushed" && e["payload"]["frame"]["frameId"] == id
            })?;
            let frame = &ev.before[at]["payload"]["frame"];
            let data = &frame["data"];
            let u = &data["resume"];
            let source = u["sourceCardId"].as_str()?;
            let actor = ev.command["issuedBy"].as_str()?;
            let answer = ev.event("promptChoiceConfirmed")?;
            let opt = ev.command["payload"]["selectedOptionId"].as_str()?;
            (frame["promptKind"] == "promptChoice"
                && data["choiceType"] == "options"
                && data["playerId"] == actor
                && data["cardInstanceId"] == source
                && ev.command["payload"]["cardInstanceId"] == source
                && matches!(opt, "assault2" | "spellShield2" | "ganking")
                && answer["playerId"] == actor
                && answer["cardInstanceId"] == source
                && answer["selectedOptionId"] == opt
                && cards.slug(cards.resolve(&u["sourceCard"])?.0)
                    == "riftbound:jayce-hammer-in-hand"
                && delayed_choice(&ev.before[..at], u, actor, source).is_some())
            .then_some("RB-THEIRS-023")
        }
        (SessionPhase::Priority(PriorityPrompt::EquipmentCost { .. }), "chooseTargets")
            if deferred_equipment_recycle(cards, offer, c, r, t) =>
        {
            Some("RB-THEIRS-024")
        }
        _ => None,
    }
}

// CR 376、404.1.a、405.1、407.2–407.5。拾荒小能手宣告启动时必须立即支付回收 3 张墓地牌费用，不得延迟到反应后结算。
pub(super) fn deferred_equipment_recycle(
    cards: &CardMap,
    offer: &Offer,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    let check = || -> Option<()> {
        if !matches!(
            offer.phase,
            SessionPhase::Priority(PriorityPrompt::EquipmentCost { .. })
        ) || c.kind() != "chooseTargets"
            || c.seat != offer.actor
            || offer.kind(0x28b).is_none()
        {
            return None;
        }
        let ev = Evidence::new(c, r, t)?;
        if ev
            .events
            .iter()
            .any(|e| e["commandId"] != ev.command["commandId"])
        {
            return None;
        }
        let frame = ev.target_frame()?;
        let u = &frame["resume"];
        let actor = ev.command["issuedBy"].as_str()?;
        let source = u["sourceCardId"].as_str()?;
        let targets = ev.command["payload"]["targetIds"].as_array()?;
        let paid = ev.event("costPaid")?;
        let tapped = ev.event("cardTapped")?;
        let confirmed = ev.event("resolutionItemConfirmed")?;
        (targets.len() == 3
            && cards.slug(cards.resolve(&u["sourceCard"])?.0) == "riftbound:garbage-grabber"
            && u["sourcePlayer"] == actor
            && paid["playerId"] == actor
            && paid["cardInstanceId"] == source
            && tapped["playerId"] == actor
            && tapped["cardInstanceId"] == source
            && confirmed["targetIds"].as_array()? == targets
            && ev
                .events
                .iter()
                .any(|e| opened(e, source, actor) && same(&e["payload"], confirmed))
            && !ev.events.iter().any(|e| e["type"] == "cardsReclaimed"))
        .then_some(())
    };
    check().is_some()
}

fn same(p: &Value, item: &Value) -> bool {
    item["chainId"].is_string()
        && item["itemId"].is_string()
        && p["chainId"] == item["chainId"]
        && p["itemId"] == item["itemId"]
}

fn opened(event: &Value, source: &str, actor: &str) -> bool {
    let p = &event["payload"];
    matches!(
        event["type"].as_str(),
        Some("resolutionChainOpened" | "resolutionItemAdded")
    ) && p["itemKind"] == "skill"
        && p["sourcePlayer"] == actor
        && p["sourceAbilityRef"]["cardInstanceId"] == source
}

// CR 355.8、407.2。只有同一技能已经空目标确认且开始结算才算迟选。
fn delayed_choice(events: &[Value], u: &Value, actor: &str, source: &str) -> Option<()> {
    let item = &u["resolutionScope"]["lifecycle"]["item"];
    let mut it = events.iter().filter(|e| same(&e["payload"], item));
    let start = it.find(|e| opened(e, source, actor))?;
    let confirm = it.find(|e| e["type"] == "resolutionItemConfirmed")?;
    it.find(|e| e["type"] == "resolutionItemResolving")?;
    (start["payload"]["chainId"] == u["chainId"]
        && u["sourcePlayer"] == actor
        && u["sourceCard"]["id"] == source
        && confirm["payload"]["targetIds"].as_array()?.is_empty()
        && !it.any(|e| e["type"] == "resolutionItemSettled"))
    .then_some(())
}

// CR 388–389。弃牌是母项费用，复制对象属于后续反身技能。
fn locked_target(ev: &Evidence<'_>, next: &Evidence<'_>, u: &Value) -> Option<()> {
    let item = &u["resolutionScope"]["lifecycle"]["item"];
    let source = u["sourceCardId"].as_str()?;
    let actor = ev.command["issuedBy"].as_str()?;
    let targets = &ev.command["payload"]["targetIds"];
    let fee = &next.command["payload"]["targetIds"];
    let second = &next.target_frame()?["resume"];
    let mut matches = next
        .events
        .iter()
        .filter(|e| e["type"] == "resolutionItemConfirmed" && same(&e["payload"], item));
    let confirmed = &matches.next()?["payload"];
    if matches.next().is_some() {
        return None;
    }
    let discard = next.event("cardsDiscarded")?;
    let tap = next.event("cardTapped")?;
    (u["sourceCard"]["id"] == source
        && u["sourcePlayer"] == actor
        && u["chainId"] == item["chainId"]
        && ev
            .before
            .iter()
            .any(|e| opened(e, source, actor) && same(&e["payload"], item))
        && next
            .events
            .iter()
            .all(|e| e["commandId"] == next.command["commandId"])
        && next.command["issuedBy"] == actor
        && second["sourceCardId"] == source
        && same(&second["resolutionScope"]["lifecycle"]["item"], item)
        && targets.as_array()?.len() == 1
        && fee.as_array()?.len() == 1
        && fee != targets
        && discard["playerId"] == actor
        && discard["cardInstanceIds"] == *fee
        && tap["playerId"] == actor
        && tap["cardInstanceId"] == source
        && same(confirmed, item)
        && confirmed["targetIds"] == *targets)
        .then_some(())
}

// CR 405.2。放弃法盾支付应移除待定项。
fn declined_shield(ev: &Evidence<'_>) -> Option<()> {
    let f = ev.target_frame()?;
    let pending = &f["pendingCommandPayload"];
    let actor = ev.command["issuedBy"].as_str()?;
    let source = f["resume"]["sourceCardId"].as_str()?;
    let target = pending["shieldTargetId"].as_str()?;
    let confirmed = ev.event("resolutionItemConfirmed")?;
    let entry = ev.event("reactionWindowEntryAdded")?;
    (f["purpose"] == "runeCost"
        && f["pendingCommandType"] == "spellShield"
        && pending["shieldCost"].as_u64()? > 0
        && pending["priorTargetIds"]
            .as_array()?
            .iter()
            .any(|v| v == target)
        && ev.command["payload"]["declined"] == true
        && ev.command["payload"]["targetIds"].as_array()?.is_empty()
        && !ev
            .events
            .iter()
            .any(|e| matches!(e["type"].as_str(), Some("costPaid" | "runeReclaimed")))
        && ev
            .events
            .iter()
            .any(|e| opened(e, source, actor) && same(&e["payload"], confirmed))
        && confirmed["targetIds"].as_array()?.is_empty()
        && entry["sourceCardId"] == source
        && entry["sourcePlayer"] == actor
        && entry["targetIds"].as_array()?.is_empty())
    .then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn late_prompt_needs_empty_confirmation_before_resolution_of_same_item() {
        let u = json!({"sourcePlayer":"a","sourceCard":{"id":"s"},"chainId":"c","resolutionScope":{"lifecycle":{"item":{"chainId":"c","itemId":"i"}}}});
        let mut events = [
            json!({"type":"resolutionChainOpened","payload":{"chainId":"c","itemId":"i","itemKind":"skill","sourcePlayer":"a","sourceAbilityRef":{"cardInstanceId":"s"}}}),
            json!({"type":"resolutionItemConfirmed","payload":{"chainId":"c","itemId":"i","targetIds":[]}}),
            json!({"type":"resolutionItemResolving","payload":{"chainId":"c","itemId":"i"}}),
        ];
        let valid = |e: &[Value]| delayed_choice(e, &u, "a", "s").is_some();
        assert!(valid(&events));
        assert!(!valid(&events[..2]));
        events[1]["payload"]["targetIds"] = json!(["a"]);
        assert!(!valid(&events));
        events[1]["payload"]["targetIds"] = json!([]);
        events[2]["payload"]["itemId"] = json!("other");
        assert!(!valid(&events));
    }
}
