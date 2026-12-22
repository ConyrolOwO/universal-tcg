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
    if !o.main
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

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_core::EntityId;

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
