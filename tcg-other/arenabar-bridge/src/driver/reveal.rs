//! CR 425.1、425.3 和条目 42010、42011。展示全手牌后没有可选牌时只核销空回执。
use super::{triggers::Evidence, *};
use tcg_riftbound::{duel::InformationEvent, setup::SeatZone};

fn receipt(ev: &Evidence<'_>, prior: &Evidence<'_>) -> Option<()> {
    let f = ev.target_frame()?;
    let u = &f["resume"];
    let source = u["sourceCardId"].as_str()?;
    let actor = ev.command["issuedBy"].as_str()?;
    let item = &u["resolutionScope"]["lifecycle"]["item"];
    let resolving = prior.event("resolutionItemResolving")?;
    let reveal = prior.event("cardsRevealed")?;
    let same_item = |p: &Value| p["itemId"] == item["itemId"] && p["chainId"] == item["chainId"];
    let mut matching_end = ev
        .events
        .iter()
        .filter(|e| e["type"] == "resolutionItemSettled" && same_item(&e["payload"]));
    let end = &matching_end.next()?["payload"];
    if matching_end.next().is_some() {
        return None;
    }
    (f["purpose"] == "effect"
        && f["displayVisibility"] == "reveal"
        && f["minSelections"] == 0
        && f["maxSelections"] == 0
        && f["candidateSet"].as_array()?.is_empty()
        && ev.command["payload"]["targetIds"].as_array()?.is_empty()
        && u["sourcePlayer"] == actor
        && u["sourceCard"]["id"] == source
        && u["sourceAbilityRef"]["cardInstanceId"] == source
        && item["itemId"].is_string()
        && item["itemKind"] == "spell"
        && item["chainId"].is_string()
        && same_item(resolving)
        && end["sourceCardId"] == source
        && end["sourcePlayer"] == actor
        && end["outcome"] == "resolved"
        && prior.events.iter().any(|e| {
            e["type"] == "pausedFramePushed"
                && e["payload"]["frame"] == *f
                && e["commandId"] == prior.command["commandId"]
        })
        && reveal["cardInstanceIds"].as_array()? == f["displaySet"].as_array()?
        && ev
            .events
            .iter()
            .filter(|e| e["type"] == "pausedFramePopped" && e["payload"]["frameId"] == f["frameId"])
            .count()
            == 1
        && ev.events.iter().all(|e| {
            e["commandId"] == ev.command["commandId"]
                && match e["type"].as_str() {
                    Some(
                        "targetsChosen"
                        | "pausedFramePopped"
                        | "resolutionChainClosed"
                        | "actionLoopObserved",
                    ) => true,
                    Some("resolutionItemAdded") => {
                        e["payload"]["chainId"] == item["chainId"]
                            && e["payload"]["itemKind"] == "skill"
                    }
                    Some("resolutionItemSettled") => {
                        same_item(&e["payload"])
                            || (e["payload"]["chainId"] == item["chainId"]
                                && e["payload"]["itemKind"] == "skill"
                                && e["payload"]["outcome"] == "fizzled")
                    }
                    _ => false,
                }
        }))
    .then_some(())
}

pub(super) fn empty_choice(
    session: &RiftboundSession<'_, TapeRng>,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> Option<()> {
    if prev.kind() != "passReactionFocus"
        || c.kind() != "chooseTargets"
        || prev.i() + 1 != c.i()
        || !c.targets.is_empty()
        || c.dest.is_some()
        || c.tap != 0
        || !c.recycle.is_empty()
        || !c.reclaimed.is_empty()
    {
        return None;
    }
    let display = prev.reveal.as_ref()?;
    let duel = session.duel();
    let pack = duel.pack();
    let source = duel.world().entity(tcg_core::EntityId(c.frame_card?))?;
    if !matches!(
        pack.strings[pack.cards[source.definition.0 as usize].card_id.to_native() as usize]
            .as_str(),
        "riftbound:decree-of-strength" | "riftbound:sabotage"
    ) {
        return None;
    }
    receipt(&Evidence::new(c, r, t)?, &Evidence::new(prev, r, t)?)?;
    let actor = SeatId::new(c.seat)?;
    let other = SeatId::new(c.seat ^ 1)?;
    let hand = duel
        .world()
        .members(duel.zones().owned(other, SeatZone::Hand)?)?;
    if hand.is_empty()
        || hand.len() != display.len()
        || !hand.iter().all(|id| display.contains(&id.0))
    {
        return None;
    }
    let view = session.observe(actor)?;
    let info = view.information_events().collect::<Vec<_>>();
    let [
        ..,
        InformationEvent::HandRevealed(shown),
        InformationEvent::HandRevealEnded(end),
    ] = info.as_slice()
    else {
        return None;
    };
    let mut cards = hand
        .iter()
        .map(|id| duel.world().entity(*id).map(|v| v.definition))
        .collect::<Option<Vec<_>>>()?;
    cards.sort_unstable();
    (shown.player == other
        && end.player == other
        && end.item == shown.item
        && shown.cards == cards
        && shown.audience == end.audience)
        .then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rb_bridge_023_empty_reveal_rejects_live_choices_and_unrelated_items() {
        let f = json!({"kind":"targeting","frameId":"f","purpose":"effect","displayVisibility":"reveal","operatingPlayerId":"p",
            "minSelections":0,"maxSelections":0,"candidateSet":[],"displaySet":["x"],
            "resume":{"sourceCardId":"s","sourceCard":{"id":"s"},"sourcePlayer":"p","sourceAbilityRef":{"cardInstanceId":"s"},
            "resolutionScope":{"lifecycle":{"item":{"chainId":"a","itemId":"b","itemKind":"spell"}}}}});
        let a = json!({"commandId":"a"});
        let b = json!({"commandId":"b","issuedBy":"p","payload":{"frameId":"f","targetIds":[]}});
        let before = [
            json!({"type":"resolutionItemResolving","payload":{"chainId":"a","itemId":"b"}}),
            json!({"type":"cardsRevealed","payload":{"cardInstanceIds":["x"]}}),
            json!({"type":"pausedFramePushed","commandId":"a","payload":{"frame":f}}),
        ];
        let after = [
            json!({"type":"targetsChosen","commandId":"b","payload":{"frameId":"f","by":"p","targetIds":[]}}),
            json!({"type":"pausedFramePopped","commandId":"b","payload":{"frameId":"f"}}),
            json!({"type":"resolutionItemSettled","commandId":"b","payload":{"chainId":"a","itemId":"b","sourceCardId":"s","sourcePlayer":"p","outcome":"resolved"}}),
        ];
        let valid = |prior: &[Value], events: &[Value]| {
            receipt(
                &Evidence {
                    command: &b,
                    before: prior,
                    events,
                },
                &Evidence {
                    command: &a,
                    before: &[],
                    events: prior,
                },
            )
            .is_some()
        };
        assert!(valid(&before, &after));
        let mut wrong = after.clone();
        wrong[2]["payload"]["itemId"] = json!("x");
        assert!(!valid(&before, &wrong));
        let mut live = before;
        live[2]["payload"]["frame"]["candidateSet"] = json!(["x"]);
        assert!(!valid(&live, &after));
    }
}
