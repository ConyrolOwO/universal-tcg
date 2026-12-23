//! 比尔吉沃特追踪者分别询问两目标的法盾，原生整组只接受一次付款。
//! 仅支持双目标各一枚符文且均有实付凭证的分支（CR 403.2、405、809.1.c）。
use super::*;

pub(in crate::driver) fn payment(
    session: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    offer: &Offer,
    steps: &[Intent],
    pos: usize,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    let [target, a, b] = steps.get(pos.checked_sub(1)?..=pos + 1)? else {
        return None;
    };
    if !matches!(
        q.phase,
        SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
    ) || offer.kind(0x278).is_none()
        || ![target, a, b].iter().all(|s| {
            s.kind() == "chooseTargets"
                && s.seat == offer.actor
                && s.frame_card == target.frame_card
                && s.gains.is_empty()
        })
        || a.i() != target.i() + 1
        || b.i() != a.i() + 1
        || !prompts::card_is(session, target.frame_card?, "riftbound:bilgewater-tracker")
    {
        return None;
    }
    let [Some(x), Some(y)] = target.targets.as_slice() else {
        return None;
    };
    let ([Some(first)], [Some(last)]) = (a.targets.as_slice(), b.targets.as_slice()) else {
        return None;
    };
    let context = session.public_prompt_context(q.actor)?;
    let resolve = |h| {
        session
            .duel()
            .visible_choice_entity(q.actor, h)
            .map(|entity| entity.entity.0)
    };
    if x == y
        || first == last
        || a.frame_target != Some(*x)
        || b.frame_target != Some(*y)
        || resolve(context.source_handle?) != target.frame_card
        || !context
            .already_selected_handles
            .into_iter()
            .map(resolve)
            .eq(target.targets.iter().copied())
        || session
            .observe(q.actor)?
            .candidates()?
            .iter()
            .find(|c| c.kind == 0x278)?
            .cost_ref
            != 2
    {
        return None;
    }
    let ev = Evidence::new(target, r, t)?;
    let left = Evidence::new(a, r, t)?;
    let right = Evidence::new(b, r, t)?;
    let base = ev.target_frame()?;
    let actor = ev.command["issuedBy"].as_str()?;
    let source = base["resume"]["sourceCardId"].as_str()?;
    let ids = &ev.command["payload"]["targetIds"];
    let one = left.target_frame()?;
    let two = right.target_frame()?;
    for (i, (bill, frame)) in [(&left, one), (&right, two)].into_iter().enumerate() {
        let data = &frame["pendingCommandPayload"];
        if bill.command["issuedBy"] != actor
            || !bill.command["payload"]["declined"].is_null()
            || frame["parentFrameId"] != base["parentFrameId"]
            || frame["resume"]["sourceCardId"] != source
            || frame["purpose"] != "runeCost"
            || frame["pendingCommandType"] != "spellShield"
            || data["priorTargetIds"] != *ids
            || data["shieldTargetId"] != ids[i]
            || data["shieldCost"] != 1
        {
            return None;
        }
    }
    let locked = right.event("resolutionItemConfirmed")?;
    let entry = right.event("reactionWindowEntryAdded")?;
    let original = right.event("resolutionChainOpened")?;
    if ![&ev, &left, &right].iter().all(|span| {
        span.events
            .iter()
            .all(|e| e["commandId"] == span.command["commandId"])
    }) || base["purpose"] != "effect"
        || !base["parentFrameId"].is_string()
        || ids[0] == ids[1]
        || ev.event("pausedFramePushed")?["frame"] != *one
        || left.event("pausedFramePushed")?["frame"] != *two
        || [ev.events, left.events].iter().any(|span| {
            span.iter().any(|e| {
                !matches!(
                    e["type"].as_str(),
                    Some(
                        "targetsChosen"
                            | "pausedFramePushed"
                            | "pausedFramePopped"
                            | "actionLoopObserved"
                    )
                )
            })
        })
        || original["sourcePlayer"] != actor
        || original["sourceAbilityRef"]["cardInstanceId"] != source
        || original["itemKind"] != "skill"
        || !locked["itemId"].is_string()
        || !locked["chainId"].is_string()
        || locked["chainId"] != original["chainId"]
        || locked["itemId"] != original["itemId"]
        || locked["targetIds"] != *ids
        || entry["sourceCardId"] != source
        || entry["sourcePlayer"] != actor
        || entry["targetIds"] != *ids
    {
        return None;
    }
    let runes = [
        left.command["payload"]["targetIds"][0].as_str()?,
        right.command["payload"]["targetIds"][0].as_str()?,
    ];
    let taps = receipts(right.events, actor, ids, runes)?;
    let pay = offer.pick(|c| {
        c.kind == 0x2d8 && c.flags == taps && c.subject == Some(*first) && c.target == Some(*last)
    })?;
    let deck = session.duel().zones().owned(q.actor, SeatZone::RuneDeck)?;
    let before = session.duel().world().members(deck)?;
    let mut probe = session.clone();
    probe.submit(q.actor, q.request, &pay).ok()?;
    let after = probe.duel().world().members(deck)?;
    (after.starts_with(before)
        && after[before.len()..]
            .iter()
            .map(|v| v.0)
            .eq([*first, *last]))
    .then_some(pay)
}

fn receipts(events: &[Value], actor: &str, targets: &Value, runes: [&str; 2]) -> Option<u16> {
    if runes[0] == runes[1] {
        return None;
    }
    let mut it = events.iter().filter(|e| {
        matches!(
            e["type"].as_str(),
            Some(
                "runeTapToggled"
                    | "runeFlipToggled"
                    | "runeReclaimed"
                    | "costPaid"
                    | "energyGained"
                    | "resolutionChainOpened"
                    | "resolutionItemConfirmed"
                    | "reactionWindowEntryAdded"
            )
        )
    });
    let mut taps = 0;
    for (i, rune) in runes.iter().enumerate() {
        let mut flip = it.next()?;
        if flip["type"] == "runeTapToggled" {
            let p = &flip["payload"];
            (p["playerId"] == actor
                && p["tapped"] == true
                && p["genericDelta"] == 1
                && p["cardInstanceId"] == *rune)
                .then_some(())?;
            taps |= 1 << i;
            flip = it.next()?;
        }
        let p = &flip["payload"];
        let reclaim = it.next()?;
        let paid = it.next()?;
        let q = &paid["payload"];
        (flip["type"] == "runeFlipToggled"
            && p["playerId"] == actor
            && p["flipped"] == true
            && p["coloredDelta"] == 1
            && p["cardInstanceId"] == *rune
            && reclaim["type"] == "runeReclaimed"
            && reclaim["payload"]["playerId"] == actor
            && reclaim["payload"]["cardInstanceIds"] == json!([rune])
            && paid["type"] == "costPaid"
            && q["purpose"] == "spellShield"
            && q["cardInstanceId"] == targets[i]
            && q["playerId"] == actor
            && q["autoGainCards"].is_null()
            && q["flipToLock"][p["color"].as_str()?] == 1
            && q["flipToLock"].as_object()?.len() == 1)
            .then_some(())?;
    }
    it.map(|e| e["type"].as_str())
        .eq([
            Some("resolutionChainOpened"),
            Some("resolutionItemConfirmed"),
            Some("reactionWindowEntryAdded"),
        ])
        .then_some(taps)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_deflect_bills_require_ordered_physical_receipts_before_finalization() {
        let mut events = Vec::new();
        for (rune, target) in [("x", "a"), ("y", "b")] {
            events.extend([
                json!({"type":"runeFlipToggled","payload":{"playerId":"p","flipped":true,"coloredDelta":1,"cardInstanceId":rune,"color":"red"}}),
                json!({"type":"runeReclaimed","payload":{"playerId":"p","cardInstanceIds":[rune]}}),
                json!({"type":"costPaid","payload":{"playerId":"p","purpose":"spellShield","cardInstanceId":target,"flipToLock":{"red":1}}})
            ]);
        }
        events.extend(
            [
                "resolutionChainOpened",
                "resolutionItemConfirmed",
                "reactionWindowEntryAdded",
            ]
            .map(|kind| json!({"type":kind})),
        );
        let check = |ev: &[Value]| receipts(ev, "p", &json!(["a", "b"]), ["x", "y"]);
        assert_eq!(check(&events), Some(0));
        events.swap(1, 4);
        assert_eq!(check(&events), None);
        events.swap(1, 4);
        events.swap(5, 6);
        assert_eq!(check(&events), None);
        events.swap(5, 6);
        events[5]["payload"]["cardInstanceId"] = json!("a");
        assert_eq!(check(&events), None);
    }
}
