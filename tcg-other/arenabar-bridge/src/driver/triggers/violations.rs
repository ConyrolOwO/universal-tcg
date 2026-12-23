//! 仅在当前投票无法匹配时复核同一阶段、链项、来源及其处理顺序。
use super::*;
use crate::CardMap;

pub(in crate::driver) fn classify(
    cards: &CardMap,
    detail: &Value,
    offer: &Offer,
    c: &Intent,
    next: Option<&Intent>,
    r: &Value,
    t: &Value,
) -> Option<&'static str> {
    if detail["window"] != "PlacingTriggers" {
        return None;
    }
    let ev = Evidence::new(c, r, t)?;
    if !ev
        .events
        .iter()
        .all(|e| e["commandId"] == ev.command["commandId"])
    {
        return None;
    }
    match (offer.phase, c.kind()) {
        (SessionPhase::TriggerOrder, "passReactionFocus") if c.seat != offer.actor => {
            skipped_cannon(cards, detail, offer, &ev, r)?;
            Some("RB-THEIRS-010")
        }
        (SessionPhase::TriggerOrder, "confirmOrder") if c.seat == offer.actor => {
            beginning(cards, detail, offer, c, &ev, r)
        }
        (SessionPhase::Priority(PriorityPrompt::TriggerFee { .. }), "passReactionFocus") => {
            single_clockwork(cards, offer, &ev, r)
        }
        (SessionPhase::Priority(PriorityPrompt::TriggerTarget(_)), "passReactionFocus")
            if offer.schema == (ChoiceSchema::Set { min: 0, max: 2 }) =>
        {
            ending(cards, &ev).then_some("RB-THEIRS-018")
        }
        (
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_)),
            "confirmOptional" | "chooseTargets",
        ) if c.seat == offer.actor && offer.kind(0x272).is_some() => {
            let (answer, pick) = if c.kind() == "confirmOptional" {
                let n = next?;
                (n.i() == c.i() + 1 && n.seat == c.seat && n.kind() == "chooseTargets")
                    .then_some(())?;
                (ev, Evidence::new(n, r, t)?)
            } else {
                let cmd = t["commands"].get(c.i().checked_sub(1)?)?;
                let start = cmd["cursorBefore"].as_u64()? as usize;
                let (before, events) = ev.before.split_at_checked(start)?;
                (
                    Evidence {
                        command: cmd,
                        before,
                        events,
                    },
                    ev,
                )
            };
            empty(cards, &answer, &pick)?;
            Some("RB-THEIRS-012")
        }
        (SessionPhase::Priority(PriorityPrompt::TriggerTarget(_)), "chooseTargets")
            if c.seat == offer.actor && offer.kind(0x279).is_some() =>
        {
            let n = next?;
            (n.i() == c.i() + 1 && n.seat == c.seat && n.kind() == "chooseTargets").then_some(())?;
            double_decline(&ev, &Evidence::new(n, r, t)?)?;
            Some("RB-THEIRS-001")
        }
        _ => None,
    }
}

fn single_clockwork(
    cards: &CardMap,
    offer: &Offer,
    ev: &Evidence<'_>,
    r: &Value,
) -> Option<&'static str> {
    let actor = r["initialSnapshot"]["playerOrder"]
        .get(offer.actor as usize)?
        .as_str()?;
    let setup = &ev
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "setupSnapshotApplied")?["payload"]["snapshot"];
    let legend = legend_card(setup, r, actor);
    if cards.slug(cards.resolve(legend)?.0) != "riftbound:lady-of-clockwork" {
        return None;
    }
    let id = legend["id"].as_str()?;
    let start = ev
        .before
        .iter()
        .rposition(|e| e["type"] == "startPhaseBegin")?;
    let span = r["events"].as_array()?.get(start..)?;
    let end = span.iter().position(|e| e["type"] == "startPhaseEnd")?;
    let phase = &span[..end];
    if start + end <= ev.before.len()
        || phase[0]["payload"]["playerId"] != actor
        || span[end]["payload"]["playerId"] != actor
        || phase.iter().any(|e| e["type"] == "triggerOrderingOpened")
    {
        return None;
    }
    let mut it = phase.iter();
    let item = &it.find(|e| added(e, id, actor))?["payload"];
    it.find(|e| e["type"] == "resolutionItemConfirmed" && same(&e["payload"], item))?;
    it.find(|e| e["type"] == "resolutionItemResolving" && same(&e["payload"], item))?;
    let deferred = &it.find(|e| e["type"] == "abilityDeferred")?["payload"];
    it.find(|e| e["type"] == "resolutionItemSettled" && same(&e["payload"], item))?;
    (deferred["sourcePlayer"] == actor
        && deferred["sourceCardId"] == id
        && deferred["timing"] == "nextMainPhaseStart")
        .then_some("RB-THEIRS-011")
}

fn legend_card<'a>(setup: &'a Value, r: &'a Value, actor: &str) -> &'a Value {
    let initial = &r["initialSnapshot"]["players"][actor]["legendCard"];
    if initial.is_object() {
        initial
    } else {
        &setup["players"][actor]["legendCard"]
    }
}

// 只有一座冰霜要塞时，漏掉暴走萝莉后源端没有排序命令。
// 必须实际经过同一要塞的定案、响应、结算，且本次开始阶段已完整结束。
fn skipped_cannon(
    cards: &CardMap,
    detail: &Value,
    offer: &Offer,
    ev: &Evidence<'_>,
    r: &Value,
) -> Option<()> {
    let [a, b] = offer.options.as_slice() else {
        return None;
    };
    if a.kind != 0x341 || b.kind != 0x341 || a.aux != b.aux {
        return None;
    }
    let mut names = [
        detail["card_ids"][a.subject?.to_string()].as_str()?,
        detail["card_ids"][b.subject?.to_string()].as_str()?,
    ];
    names.sort_unstable();
    if names != ["riftbound:frozen-fortress", "riftbound:loose-cannon"] {
        return None;
    }
    let actor = r["initialSnapshot"]["playerOrder"]
        .get(offer.actor as usize)?
        .as_str()?;
    let setup = &ev
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "setupSnapshotApplied")?["payload"]["snapshot"];
    let legend = legend_card(setup, r, actor);
    if cards.slug(cards.resolve(legend)?.0) != "riftbound:loose-cannon" {
        return None;
    }
    let start = ev
        .before
        .iter()
        .rposition(|e| e["type"] == "startPhaseBegin")?;
    let end = ev
        .events
        .iter()
        .position(|e| e["type"] == "startPhaseEnd")?;
    let prior = &ev.before[start..];
    let phase = prior.iter().chain(ev.events[..end].iter());
    let open = prior
        .iter()
        .find(|e| e["type"] == "resolutionChainOpened")?;
    let item = &open["payload"];
    let id = item["sourceAbilityRef"]["cardInstanceId"].as_str()?;
    let field = setup["battlefields"]
        .as_array()?
        .iter()
        .find(|v| v["card"]["id"] == id)?;
    let settled = ev.event("resolutionItemSettled")?;
    let passed = ev.event("reactionWindowFocusPassed")?;
    (ev.events[end]["payload"]["playerId"] == actor
        && prior[0]["payload"]["playerId"] == actor
        && cards.slug(cards.resolve(&field["card"])?.0) == "riftbound:frozen-fortress"
        && item["provenance"]["code"] == "trigger:onTurnStart"
        && added(open, id, actor)
        && prior
            .iter()
            .any(|e| e["type"] == "resolutionItemConfirmed" && same(&e["payload"], item))
        && passed["passCount"] == 2
        && passed["by"] == ev.command["issuedBy"]
        && same(ev.event("resolutionItemResolving")?, item)
        && same(settled, item)
        && settled["sourceCardId"] == id
        && settled["outcome"] == "resolved"
        && settled["sourcePlayer"] == actor
        && phase
            .clone()
            .filter(|e| {
                matches!(
                    e["type"].as_str(),
                    Some("resolutionChainOpened" | "resolutionItemAdded")
                )
            })
            .count()
            == 1
        && no_other_start(phase, legend["id"].as_str()?))
    .then_some(())
}

fn no_other_start<'a>(mut events: impl Iterator<Item = &'a Value>, legend: &str) -> bool {
    !events.any(|e| {
        matches!(
            e["type"].as_str(),
            Some("startPhaseEnd" | "triggerOrderingOpened")
        ) || e["payload"]["sourceCardId"] == legend
            || e["payload"]["sourceAbilityRef"]["cardInstanceId"] == legend
    })
}

fn same(p: &Value, item: &Value) -> bool {
    item["chainId"].is_string()
        && item["itemId"].is_string()
        && p["chainId"] == item["chainId"]
        && p["itemId"] == item["itemId"]
}

fn added(e: &Value, source: &str, actor: &str) -> bool {
    let p = &e["payload"];
    matches!(
        e["type"].as_str(),
        Some("resolutionChainOpened" | "resolutionItemAdded")
    ) && p["itemKind"] == "skill"
        && p["sourcePlayer"] == actor
        && p["sourceAbilityRef"]["cardInstanceId"] == source
}

// CR 383.2.a.1 的暴走萝莉示例。只有控制者的本次开始阶段完整结束后才可确认漏项。
// CR 315.2.a.1、316.4。发条魔灵在主阶段开始前不得另立可响应技能。
fn beginning(
    cards: &CardMap,
    detail: &Value,
    offer: &Offer,
    c: &Intent,
    ev: &Evidence<'_>,
    r: &Value,
) -> Option<&'static str> {
    ev.confirmed_order(c.order.len())?;
    let actor = ev.command["issuedBy"].as_str()?;
    let start = ev
        .before
        .iter()
        .rposition(|e| e["type"] == "startPhaseBegin")?;
    let span = r["events"].as_array()?.get(start..)?;
    let end = span.iter().position(|e| e["type"] == "startPhaseEnd")?;
    let phase = &span[..end];
    if start + end <= ev.before.len()
        || phase[0]["payload"]["playerId"] != actor
        || span[end]["payload"]["playerId"] != actor
    {
        return None;
    }
    let setup = &ev
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "setupSnapshotApplied")?["payload"]["snapshot"];
    let opening = phase
        .iter()
        .find(|e| e["type"] == "triggerOrderingOpened")?;
    let group = opening["payload"]["triggers"].as_array()?;
    let legend = legend_card(setup, r, actor);
    let id = legend["id"].as_str()?;
    let slug = cards.slug(cards.resolve(legend)?.0);
    match slug {
        "riftbound:loose-cannon" if group.len() == 2 && offer.options.len() == 3 => {
            let names = offer
                .options
                .iter()
                .map(|x| detail["card_ids"][x.subject?.to_string()].as_str())
                .collect::<Option<Vec<_>>>()?;
            (names.iter().filter(|&&s| s == slug).count() == 1
                && names
                    .iter()
                    .filter(|&&s| s == "riftbound:frozen-fortress")
                    .count()
                    == 2
                && group.iter().all(|q| {
                    q["ownerId"] == actor
                        && q["triggerContext"]["matchedTriggerType"] == "trigger:onTurnStart"
                        && q["sourceCardId"] != id
                        && phase.iter().any(|e| {
                            e["type"] == "resolutionItemSettled"
                                && e["payload"]["sourceCardId"] == q["sourceCardId"]
                        })
                })
                && !phase.iter().any(|e| added(e, id, actor)))
            .then_some("RB-THEIRS-010")
        }
        "riftbound:lady-of-clockwork" => {
            let trigger = group.iter().find(|t| {
                t["sourceCardId"] == id
                    && t["ownerId"] == actor
                    && t["triggerContext"]["matchedTriggerType"] == "trigger:onTurnStart"
            })?;
            let mut it = phase.iter();
            let item = &it.find(|e| added(e, id, actor))?["payload"];
            it.find(|e| e["type"] == "resolutionItemConfirmed" && same(&e["payload"], item))?;
            it.find(|e| {
                e["type"] == "reactionWindowEntryAdded"
                    && e["payload"]["sourceCardId"] == id
                    && e["payload"]["sourcePlayer"] == actor
            })?;
            it.find(|e| e["type"] == "resolutionItemResolving" && same(&e["payload"], item))?;
            let deferred = &it.find(|e| e["type"] == "abilityDeferred")?["payload"];
            it.find(|e| e["type"] == "resolutionItemSettled" && same(&e["payload"], item))?;
            (trigger["abilityIndex"].is_u64()
                && item["sourceAbilityRef"]["abilityIndex"] == trigger["abilityIndex"]
                && deferred["sourcePlayer"] == actor
                && deferred["sourceCardId"] == id
                && deferred["timing"] == "nextMainPhaseStart")
                .then_some("RB-THEIRS-011")
        }
        _ => None,
    }
}

fn empty(cards: &CardMap, answer: &Evidence<'_>, pick: &Evidence<'_>) -> Option<()> {
    optional::optional_source(answer, pick)?;
    let f = pick.target_frame()?;
    let u = &f["resume"];
    let actor = u["sourcePlayer"].as_str()?;
    let source = u["sourceCardId"].as_str()?;
    let item = &u["resolutionScope"]["lifecycle"]["item"];
    let effect = pick.event("effectResolved")?;
    let locked = pick.event("resolutionItemConfirmed")?;
    let ids = &pick.command["payload"]["targetIds"];
    (answer.command["type"] == "confirmOptional"
        && matches!(
            cards.slug(cards.resolve(&u["sourceCard"])?.0),
            "riftbound:akali-deadly-weapon" | "riftbound:tornado-warrior"
        )
        && u["sourceCard"]["id"] == source
        && f["maxSelections"] == 1
        && !f["candidateSet"].as_array()?.is_empty()
        && ids.as_array()?.is_empty()
        && [answer, pick].iter().all(|x| {
            x.events
                .iter()
                .all(|e| e["commandId"] == x.command["commandId"])
        })
        && answer
            .events
            .iter()
            .any(|e| added(e, source, actor) && same(&e["payload"], item))
        && same(locked, item)
        && same(effect, item)
        && effect["sourceAbilityRef"] == u["sourceAbilityRef"]
        && effect["targetIds"] == *ids
        && locked["targetIds"] == *ids
        && pick.events.iter().any(|e| {
            let p = &e["payload"];
            let frame = &p["frame"];
            (e["type"] == "reactionWindowEntryAdded"
                && p["sourceCardId"] == source
                && p["sourcePlayer"] == actor
                && p["targetIds"] == *ids)
                || (e["type"] == "pausedFramePushed"
                    && frame["kind"] == "reactionWindow"
                    && frame["pausedPipeline"]["sourceCardId"] == source
                    && frame["pausedPipeline"]["chainId"] == item["chainId"])
        }))
    .then_some(())
}

// Origins 勘误 135、183。空目标已定案且开放反应，不能在结算时实际竖置未选符文。
fn ending(cards: &CardMap, ev: &Evidence<'_>) -> bool {
    let check = || -> Option<()> {
        let start = ev.event("resolutionItemResolving")?;
        let end = ev.event("resolutionItemSettled")?;
        let source = end["sourceCardId"].as_str()?;
        let actor = end["sourcePlayer"].as_str()?;
        let mut it = ev.before.iter().rev();
        let frame = &it.find(|e| {
            e["type"] == "pausedFramePushed" && e["payload"]["frame"]["kind"] == "reactionWindow"
        })?["payload"]["frame"];
        let u = &frame["pausedPipeline"];
        let lock = &it
            .find(|e| e["type"] == "resolutionItemConfirmed" && same(&e["payload"], start))?["payload"];
        let add = &it.find(|e| added(e, source, actor) && same(&e["payload"], start))?["payload"];
        (same(end, start)
            && end["outcome"] == "resolved"
            && u["sourceCardId"] == source
            && u["sourcePlayer"] == actor
            && u["sourceAbilityRef"] == add["sourceAbilityRef"]
            && u["sourceCard"]["id"] == source
            && matches!(
                cards.slug(cards.resolve(&u["sourceCard"])?.0),
                "riftbound:targon-s-peak" | "riftbound:dark-child-starter"
            )
            && lock["targetIds"].as_array()?.is_empty()
            && ev.event("reactionWindowFocusPassed")?["frameId"] == frame["frameId"]
            && unlocked(ev.events, start, actor, &u["sourceAbilityRef"]))
        .then_some(())
    };
    check().is_some()
}

fn unlocked(events: &[Value], item: &Value, actor: &str, ability: &Value) -> bool {
    let it = events
        .iter()
        .skip_while(|e| e["type"] != "resolutionItemResolving")
        .skip(1);
    for (count, e) in it.enumerate() {
        let p = &e["payload"];
        if e["type"] == "effectResolved" {
            return (1..=2).contains(&count)
                && same(p, item)
                && p["sourceAbilityRef"] == *ability
                && p["targetIds"].as_array().is_some_and(Vec::is_empty);
        }
        if e["type"] != "runeTapToggled"
            || p["playerId"] != actor
            || p["tapped"] != false
            || !p["cardInstanceId"].is_string()
        {
            return false;
        }
    }
    false
}

// 两次连续法盾分别拒付，同一个技能仍以空目标确认。
fn double_decline(a: &Evidence<'_>, b: &Evidence<'_>) -> Option<()> {
    let first = a.target_frame()?;
    let last = b.target_frame()?;
    let actor = a.command["issuedBy"].as_str()?;
    let source = first["resume"]["sourceCardId"].as_str()?;
    let p = &first["pendingCommandPayload"];
    let q = &last["pendingCommandPayload"];
    let ids = p["priorTargetIds"].as_array()?;
    let lock = b.event("resolutionItemConfirmed")?;
    let entry = b.event("reactionWindowEntryAdded")?;
    ([a, b].iter().all(|ev| {
        ev.command["issuedBy"] == actor
            && ev.command["payload"]["declined"] == true
            && ev.command["payload"]["targetIds"]
                .as_array()
                .is_some_and(Vec::is_empty)
            && ev.events.iter().all(|e| {
                e["commandId"] == ev.command["commandId"]
                    && !matches!(e["type"].as_str(), Some("costPaid" | "runeReclaimed"))
            })
    }) && [first, last].iter().all(|f| {
        f["purpose"] == "runeCost"
            && f["pendingCommandType"] == "spellShield"
            && f["resume"]["sourceCardId"] == source
            && f["pendingCommandPayload"]["shieldCost"]
                .as_u64()
                .is_some_and(|n| n > 0)
    }) && a.event("pausedFramePushed")?["frame"] == *last
        && ids.len() == 2
        && ids.contains(&p["shieldTargetId"])
        && ids.contains(&q["shieldTargetId"])
        && p["shieldTargetId"] != q["shieldTargetId"]
        && b.events
            .iter()
            .any(|e| added(e, source, actor) && same(&e["payload"], lock))
        && lock["targetIds"].as_array()?.is_empty()
        && entry["sourceCardId"] == source
        && entry["sourcePlayer"] == actor
        && entry["targetIds"] == lock["targetIds"])
        .then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unmatched_start_requires_no_legend_or_earlier_boundary() {
        let mut events = [
            json!({"type":"resolutionChainOpened","payload":{"sourceAbilityRef":{"cardInstanceId":"field"}}}),
            json!({"type":"resolutionItemSettled","payload":{"sourceCardId":"field"}}),
        ];
        assert!(no_other_start(events.iter(), "legend"));
        events[1]["payload"]["sourceCardId"] = json!("legend");
        assert!(!no_other_start(events.iter(), "legend"));
        events[1] = json!({"type":"startPhaseEnd"});
        assert!(!no_other_start(events.iter(), "legend"));
    }
    #[test]
    fn ending_needs_actual_ready_between_resolution_and_empty_effect() {
        let mut e = [
            json!({"type":"resolutionItemResolving"}),
            json!({"type":"runeTapToggled","payload":{"playerId":"p","cardInstanceId":"r","tapped":false}}),
            json!({"type":"effectResolved","payload":{"chainId":"a","itemId":"b","targetIds":[],"sourceAbilityRef":{"cardInstanceId":"s"}}}),
        ];
        let ok = |e: &[Value]| {
            unlocked(
                e,
                &json!({"chainId":"a","itemId":"b"}),
                "p",
                &json!({"cardInstanceId":"s"}),
            )
        };
        assert!(ok(&e));
        assert!(!ok(&e[1..]));
        e[2]["payload"]["targetIds"] = json!(["r"]);
        assert!(!ok(&e));
    }
}
