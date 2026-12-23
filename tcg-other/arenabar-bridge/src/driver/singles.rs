//! 迅捷蟹已执行的强制展示。CR 425.1.a.2、425.3.a 要求全手牌留在原区域。
use super::*;
use tcg_riftbound::{duel::InformationEvent, setup::SeatZone};

fn same_hand(display: &[u16], hand: &[tcg_core::EntityId]) -> bool {
    !display.is_empty()
        && display.len() == hand.len()
        && hand.iter().all(|id| display.contains(&id.0))
}

fn complete(frame: &Value, command: &Value, events: &[Value]) -> Option<()> {
    let who = command["issuedBy"].as_str()?;
    let id = command["payload"]["frameId"].as_str()?;
    let resume = &frame["resume"];
    let source = resume["sourceCardId"].as_str()?;
    let item = resume["resolutionScope"]["lifecycle"]["item"]["itemId"].as_str()?;
    let mut events = events
        .iter()
        .filter(|e| e["commandId"] == command["commandId"]);
    let mut take = |kind: &str| events.find(|e| e["type"] == kind).map(|e| &e["payload"]);
    let answer = take("targetsChosen")?;
    let popped = take("pausedFramePopped")?;
    let aura = take("playerAuraRegistered")?;
    let xp = take("experienceGained")?;
    let settled = take("resolutionItemSettled")?;
    (frame["frameId"] == id
        && frame["kind"] == "targeting"
        && frame["purpose"] == "effect"
        && frame["minSelections"] == 0
        && frame["maxSelections"] == 0
        && frame["displayVisibility"] == "reveal"
        && frame["candidateSet"] == frame["displaySet"]
        && frame["operatingPlayerId"] == who
        && resume["sourcePlayer"] == who
        && resume["sourceCard"]["id"] == source
        && resume["sourceCard"]["templateId"] == "UNL-053/219"
        && command["payload"]["targetIds"].as_array()?.is_empty()
        && answer["frameId"] == id
        && answer["by"] == who
        && answer["targetIds"].as_array()?.is_empty()
        && popped["frameId"] == id
        && aura["playerId"] == who
        && aura["aura"]["auraType"] == "faceDownView"
        && aura["aura"]["sourceCardId"] == source
        && aura["aura"]["createdTurn"].is_number()
        && aura["aura"]["createdTurn"] == aura["aura"]["expiresOnTurn"]
        && xp["playerId"] == who
        && xp["sourceCardId"] == source
        && xp["amount"] == 1
        && settled["sourcePlayer"] == who
        && settled["sourceCardId"] == source
        && settled["itemId"] == item
        && settled["outcome"] == "resolved")
        .then_some(())
}

pub(super) fn folded(
    s: &RiftboundSession<'_, TapeRng>,
    o: &Offer,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    // CR 468.2、468.5。亡语展示关闭后可能立即等待征服触发定案。
    // 这里仅核销已经完成的展示，所有待定触发仍由下一命令逐项处理。
    let placing = s.duel().turn().priority().window() == Window::PlacingTriggers;
    let focus = matches!(
        s.duel().turn().priority().window(),
        Window::ShowdownFocus(_) | Window::SpellPriority(_)
    ) && matches!(
        o.phase,
        SessionPhase::Priority(PriorityPrompt::Choice { .. })
    );
    if !(o.main || placing || focus)
        || prev.kind() != "passReactionFocus"
        || c.kind() != "chooseTargets"
        || c.i() != prev.i() + 1
        || !c.targets.is_empty()
        || c.dest.is_some()
        || c.tap != 0
        || !c.recycle.is_empty()
        || !c.reclaimed.is_empty()
    {
        return false;
    }
    if placing && !triggers::Evidence::new(c, r, t).is_some_and(|ev| pending_conquest(ev.events)) {
        return false;
    }
    let Some(display) = &prev.reveal else {
        return false;
    };
    let actor = SeatId::new(c.seat).unwrap();
    let other = SeatId::new(c.seat ^ 1).unwrap();
    let duel = s.duel();
    let Some(hand) = duel
        .zones()
        .owned(other, SeatZone::Hand)
        .and_then(|z| duel.world().members(z))
    else {
        return false;
    };
    if !same_hand(display, hand) {
        return false;
    }

    let events = r["events"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let span = |step: &Intent| {
        let [start, end] = step.source.source_event_seq_range;
        events.get(start..=end).unwrap_or_default()
    };
    let before = span(prev);
    let cmd = &t["commands"][c.i()];
    let Some(pushed) = before.iter().find(|e| {
        e["type"] == "pausedFramePushed"
            && e["payload"]["frame"]["frameId"] == cmd["payload"]["frameId"]
    }) else {
        return false;
    };
    let frame = &pushed["payload"]["frame"];
    if !before.iter().any(|e| {
        e["type"] == "cardsRevealed"
            && e["commandId"] == t["commands"][prev.i()]["commandId"]
            && e["payload"]["cardInstanceIds"] == frame["displaySet"]
    }) || complete(frame, cmd, span(c)).is_none()
    {
        return false;
    }

    // 需在原生观察中看到这次展示和查看权限都已生效，不能仅凭手牌数相同折叠。
    let Some(view) = s.observe(actor) else {
        return false;
    };
    let info = view.information_events().collect::<Vec<_>>();
    let [
        ..,
        InformationEvent::HandRevealed(shown),
        InformationEvent::FacedownViewingGranted(grant),
        InformationEvent::HandRevealEnded(end),
    ] = info.as_slice()
    else {
        return false;
    };
    shown.player == other
        && shown.cards.len() == hand.len()
        && grant.viewer == actor
        && grant.player == other
        && grant.turn == duel.turn().turn()
        && end.item == shown.item
        && end.player == other
}

// CR 468.2、468.5。亡语结算确认和征服可以同属一条源命令，核对实际获分席位和战场。
pub(super) fn conquest(
    prev: &Intent,
    current: &Intent,
    r: &Value,
    t: &Value,
    diff: &Value,
) -> bool {
    let Some(ev) = triggers::Evidence::new(current, r, t) else {
        return false;
    };
    let Some((conquest, grant)) = ev
        .event("battlefieldConquered")
        .zip(ev.event("scoreGranted"))
    else {
        return false;
    };
    let Some(actor) = r["initialSnapshot"]["playerOrder"]
        .as_array()
        .and_then(|players| players.iter().position(|p| p == &grant["playerId"]))
    else {
        return false;
    };
    let Some(site) = conquest["battlefieldId"].as_str() else {
        return false;
    };
    current.i() == prev.i() + 1
        && grant["battlefieldId"] == site
        && ev.event("combatSettled").map_or_else(
            || pending_conquest(ev.events),
            |end| end["battlefieldId"] == site && end["newControllerId"] == grant["playerId"],
        )
        && conquest["playerId"] == grant["playerId"]
        && grant["reason"] == "conquest"
        && grant["points"] == 1
        && ev
            .events
            .iter()
            .all(|e| e["commandId"] == ev.command["commandId"] && e["type"] != "costPaid")
        && single_conquest(diff, actor)
}

fn pending_conquest(events: &[Value]) -> bool {
    let Some(end_pos) = events
        .iter()
        .position(|e| e["type"] == "resolutionItemSettled")
    else {
        return false;
    };
    let Some(control_offset) = events[end_pos + 1..]
        .iter()
        .position(|e| e["type"] == "battlefieldControlEstablished")
    else {
        return false;
    };
    let control_pos = end_pos + 1 + control_offset;
    let Some(conquer_offset) = events[control_pos + 1..]
        .iter()
        .position(|e| e["type"] == "battlefieldConquered")
    else {
        return false;
    };
    let conquer_pos = control_pos + 1 + conquer_offset;
    let Some(grant_offset) = events[conquer_pos + 1..]
        .iter()
        .position(|e| e["type"] == "scoreGranted")
    else {
        return false;
    };
    let grant_pos = conquer_pos + 1 + grant_offset;
    let end = &events[end_pos];
    let control = &events[control_pos];
    let conquer = &events[conquer_pos];
    let grant = &events[grant_pos];
    let field = &grant["payload"]["battlefieldId"];
    let who = &grant["payload"]["playerId"];
    field.is_string()
        && who.is_string()
        && grant["payload"]["points"] == 1
        && grant["payload"]["reason"] == "conquest"
        && control["payload"]["battlefieldId"] == *field
        && conquer["payload"]["battlefieldId"] == *field
        && control["payload"]["controllerId"] == *who
        && conquer["payload"]["playerId"] == *who
        && end["payload"]["outcome"] == "resolved"
        && events
            .iter()
            .filter(|e| e["type"] == "scoreGranted")
            .count()
            == 1
        && !events[..=grant_pos]
            .iter()
            .any(|e| e["type"] == "resolutionItemConfirmed")
        && !events
            .iter()
            .any(|e| matches!(e["type"].as_str(), Some("combatSettled" | "costPaid")))
}

fn single_conquest(diff: &Value, actor: usize) -> bool {
    let scores = &diff["scores"];
    diff.as_object().is_some_and(|d| d.len() == 1)
        && actor < 2
        && scores["source"].as_array().is_some_and(|s| s.len() == 2)
        && scores["kernel"].as_array().is_some_and(|s| s.len() == 2)
        && scores["source"][1 - actor] == scores["kernel"][1 - actor]
        && scores["source"][actor]
            .as_u64()
            .and_then(|n| n.checked_add(1))
            .is_some_and(|after| scores["kernel"][actor] == after)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_core::EntityId;

    #[test]
    fn rb_bridge_045_conquest_waits_for_trigger_after_death_receipt() {
        let mut e = [
            json!({"type":"resolutionItemSettled","payload":{"outcome":"resolved"}}),
            json!({"type":"battlefieldControlEstablished","payload":{"controllerId":"p","battlefieldId":"f"}}),
            json!({"type":"battlefieldConquered","payload":{"playerId":"p","battlefieldId":"f"}}),
            json!({"type":"scoreGranted","payload":{"playerId":"p","battlefieldId":"f","reason":"conquest","points":1}}),
        ];
        assert!(pending_conquest(&e));
        assert!(!pending_conquest(&e[1..]));
        e[2]["payload"]["battlefieldId"] = json!("g");
        assert!(!pending_conquest(&e));
        e[2]["payload"]["battlefieldId"] = json!("f");
        e[1]["payload"]["controllerId"] = json!("q");
        assert!(!pending_conquest(&e));
    }

    #[test]
    fn rb_bridge_027_conquest_receipt_rejects_other_seat_and_extra_changes() {
        let mut delta = json!({"scores":{"kernel":[1,2],"source":[1,1]}});
        assert!(single_conquest(&delta, 1));
        assert!(!single_conquest(&delta, 0));
        delta["scores"]["kernel"][1] = json!(3);
        assert!(!single_conquest(&delta, 1));
        delta["scores"]["kernel"][1] = json!(2);
        delta["hands"] = json!({"source":[0,1],"kernel":[1,1]});
        assert!(!single_conquest(&delta, 1));
    }

    #[test]
    fn rb_bridge_016_requires_every_physical_opposing_hand_card_once() {
        let hand = [EntityId(1), EntityId(2), EntityId(3)];
        assert!(same_hand(&[3, 1, 2], &hand));
        assert!(!same_hand(&[3, 3, 1], &hand));
        assert!(!same_hand(&[3, 1], &hand));
        assert!(!same_hand(&[3, 1, 2, 4], &hand));
        assert!(!same_hand(&[], &[]));
    }
}
