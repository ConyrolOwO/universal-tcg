//! CR 417.5、428.2。闪耀极光的回收顺序另由后续独立抽揭证明。
//! 此处只核查展示前缀和唯一强制打出，绝不按展示顺序猜牌底。
use super::{triggers::Evidence, *};
use tcg_riftbound::setup::SeatZone;

pub(super) fn prefix<'a>(
    s: &RiftboundSession<'_, TapeRng>,
    prev: &'a Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> Option<&'a [u16]> {
    if !prev.pass()
        || c.kind() != "chooseTargets"
        || c.i() != prev.i() + 1
        || !prompts::card_is(s, c.frame_card?, "riftbound:dazzling-aurora")
        || c.tap != 0
        || !c.recycle.is_empty()
    {
        return None;
    }
    let [Some(unit)] = c.targets.as_slice() else {
        return None;
    };
    let (last, rest) = prev.reveal.as_ref()?.split_last()?;
    if unit != last
        || rest.len() < 2
        || rest.len() != c.reclaimed.len()
        || !rest.iter().all(|id| c.reclaimed.contains(id))
    {
        return None;
    }
    let before = Evidence::new(prev, r, t)?;
    let after = Evidence::new(c, r, t)?;
    let cmd = &after.command["payload"];
    let actor = after.command["issuedBy"].as_str()?;
    let f = after.target_frame()?;
    let shown = before.event("cardsRevealed")?;
    let display = f["displaySet"].as_array()?;
    let hit = display.last()?.as_str()?;
    let chosen = after.event("targetsChosen")?;
    let exiled = after.event("cardExiled")?;
    let played = after.event("cardPlayed")?;
    let returned = after.event("cardsReclaimed")?;
    let source = f["resume"]["sourceCardId"].as_str()?;
    let item = before.event("resolutionItemResolving")?;
    let base = s
        .duel()
        .zones()
        .owned(SeatId::new(c.seat)?, SeatZone::Base)?;
    (c.dest == Some(u16::from(base.0))
        && cmd["targetLocation"]["zone"] == "base"
        && shown["playerId"] == actor
        && shown["cardInstanceIds"] == f["displaySet"]
        && before.events.iter().any(|e| {
            e["type"] == "pausedFramePushed"
                && e["payload"]["frame"] == *f
                && e["commandId"] == before.command["commandId"]
        })
        && f["displayVisibility"] == "reveal"
        && f["resume"]["sourcePlayer"] == actor
        && f["resume"]["sourceCard"]["id"] == source
        && f["resume"]["sourceAbilityRef"]["cardInstanceId"] == source
        && f["minSelections"] == 1
        && f["maxSelections"] == 1
        && f["candidateSet"] == json!([hit])
        && chosen["frameId"] == f["frameId"]
        && chosen["by"] == actor
        && chosen["targetIds"] == cmd["targetIds"]
        && cmd["targetIds"] == f["candidateSet"]
        && exiled["ownerId"] == actor
        && exiled["cardInstanceId"] == hit
        && exiled["fromZone"] == "mainDeck"
        && returned["playerId"] == actor
        && returned["fromZone"] == "mainDeck"
        && played["playerId"] == actor
        && played["cardInstanceId"] == hit
        && played["fromZone"] == "exile"
        && played["targetLocation"] == cmd["targetLocation"]
        && played["paidCost"]["total"] == 0
        && played["paidExtraCosts"] == json!([])
        && after
            .events
            .iter()
            .all(|e| e["commandId"] == after.command["commandId"] && e["type"] != "costPaid")
        && after.events.iter().any(|e| {
            e["type"] == "resolutionItemSettled"
                && e["payload"]["sourceCardId"] == source
                && e["payload"]["outcome"] == "resolved"
                && e["payload"]["itemId"] == item["itemId"].as_str().unwrap_or_default()
                && e["payload"]["chainId"] == item["chainId"].as_str().unwrap_or_default()
        }))
    .then_some(rest)
}

pub(super) fn top(s: &RiftboundSession<'_, TapeRng>, prev: &Intent, c: &Intent) -> bool {
    let Some(actor) = SeatId::new(c.seat) else {
        return false;
    };
    let g = s.duel();
    g.zones()
        .owned(actor, SeatZone::Deck)
        .and_then(|z| g.world().members(z))
        .zip(prev.reveal.as_ref())
        .is_some_and(|(pile, shown)| {
            pile.iter()
                .take(shown.len())
                .map(|id| id.0)
                .eq(shown.iter().copied())
        })
}

pub(super) fn destination(o: &Offer, c: &Intent) -> Option<SessionInput> {
    use tcg_riftbound::duel::{InstructedUnitStep, SELECT_INSTRUCTED_UNIT_DESTINATION};
    if o.actor != c.seat
        || !matches!(
            o.phase,
            SessionPhase::Priority(PriorityPrompt::InstructedUnit {
                step: InstructedUnitStep::Destination,
                ..
            })
        )
    {
        return None;
    }
    let [Some(unit)] = c.targets.as_slice() else {
        return None;
    };
    let zone = c.dest?;
    o.pick(|a| {
        a.kind == SELECT_INSTRUCTED_UNIT_DESTINATION
            && a.subject == Some(*unit)
            && a.aux == zone
            && a.target.is_none()
            && a.flags == 0
    })
}

pub(super) fn arrived(s: &RiftboundSession<'_, TapeRng>, c: &Intent) -> bool {
    let [Some(unit)] = c.targets.as_slice() else {
        return false;
    };
    s.duel()
        .world()
        .locate(tcg_core::EntityId(*unit))
        .is_some_and(|at| Some(u16::from(at.zone.0)) == c.dest)
}
