//! Wave 5 universal bridge state closures and strict external violation checks.
use super::{
    prompts::{Prompt, card_is},
    triggers::Evidence,
    *,
};
use tcg_core::EntityId;
use tcg_riftbound::{
    duel::{Item, SELECT_EMPOWER_COST, ShowOffStep},
    setup::{READY, SeatZone},
};

fn paid_amounts(cost: &Value) -> Option<(u32, u32)> {
    let energy = cost["autoTap"]
        .as_u64()
        .unwrap_or(0)
        .checked_add(cost["tapToLock"].as_u64().unwrap_or(0))?;
    let mut power = 0u64;
    for key in ["autoFlip", "flipToLock"] {
        if let Some(map) = cost[key].as_object() {
            for val in map.values() {
                power = power.checked_add(val.as_u64()?)?;
            }
        }
    }
    Some((u32::try_from(energy).ok()?, u32::try_from(power).ok()?))
}

fn verify_active_ability_receipt<'a>(
    prev: &Intent,
    c: &Intent,
    r: &'a Value,
    t: &'a Value,
) -> Option<(&'a Value, &'a Value, u32, u32)> {
    if prev.kind() != "activateAbility"
        || c.kind() != "confirmOptional"
        || c.accepted != Some(true)
        || prev.seat != c.seat
        || prev.card.is_none()
        || prev.card != c.card
        || prev.i() + 1 != c.source.command_index
    {
        return None;
    }
    let decl = Evidence::new(prev, r, t)?;
    let p = Prompt::read(c, r, t)?;
    let actor = decl.command["issuedBy"].as_str()?;
    let ability_ref = &decl.command["payload"]["abilityRef"];
    let source = ability_ref["cardInstanceId"].as_str()?;
    let activation = decl.event("abilityActivationDeclared")?;
    let answer = p.event("optionalConfirmed")?;
    let cost = p.event("costPaid")?;
    let (energy, power) = paid_amounts(cost)?;
    let mut added = p.span.iter().filter(|e| {
        matches!(
            e["type"].as_str(),
            Some("resolutionChainOpened" | "resolutionItemAdded")
        )
    });
    let open = &added.next()?["payload"];
    if added.next().is_some() {
        return None;
    }
    let confirmed = p.event("resolutionItemConfirmed")?;
    (p.command["issuedBy"] == actor
        && activation["by"] == actor
        && activation["abilityRef"] == *ability_ref
        && decl.event("pausedFramePushed")?["frame"] == *p.frame
        && p.frame["kind"] == "prompt"
        && p.frame["promptKind"] == "optional"
        && p.frame["data"]["source"] == "activeAbility"
        && p.frame["data"]["playerId"] == actor
        && p.frame["data"]["cardInstanceId"] == source
        && p.frame["data"]["abilityIndex"] == ability_ref["abilityIndex"]
        && answer["playerId"] == actor
        && answer["cardInstanceId"] == source
        && answer["accepted"] == true
        && cost["playerId"] == actor
        && cost["cardInstanceId"] == source
        && open["sourcePlayer"] == actor
        && open["itemKind"] == "skill"
        && open["sourceAbilityRef"] == *ability_ref
        && open["chainId"].is_string()
        && open["itemId"].is_string()
        && confirmed["chainId"] == open["chainId"]
        && confirmed["itemId"] == open["itemId"]
        && decl.events.iter().all(|e| {
            !matches!(
                e["type"].as_str(),
                Some("costPaid" | "resolutionChainOpened" | "resolutionItemAdded")
            )
        })
        && p.span
            .iter()
            .all(|e| e["commandId"] == p.command["commandId"]))
    .then_some((ability_ref, open, energy, power))
}

/// Disambiguate multiple `0x208` activated ability slots on the same permanent
/// by matching the exact energy and power receipt paid in the companion confirmation.
pub(super) fn activation_slot(
    session: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    offer: &Offer,
    c: &Intent,
    next: Option<&Intent>,
    r: &Value,
    t: &Value,
) -> Option<u16> {
    if c.kind() != "activateAbility" || c.card.is_none() || offer.actor != c.seat {
        return None;
    }
    let matching = offer
        .options
        .iter()
        .filter(|cand| cand.kind == 0x208 && cand.subject == c.card)
        .count();
    if matching < 2 {
        return None;
    }
    let (ability_idx, energy, power) = if let Some(next) = next
        && let Some((ability_ref, _, e, p)) = verify_active_ability_receipt(c, next, r, t)
    {
        (ability_ref["abilityIndex"].as_u64(), e, p)
    } else {
        let decl = Evidence::new(c, r, t)?;
        let actor = decl.command["issuedBy"].as_str()?;
        let ability_ref = &decl.command["payload"]["abilityRef"];
        let source = ability_ref["cardInstanceId"].as_str()?;
        let activation = decl.event("abilityActivationDeclared")?;
        if activation["by"] != actor || activation["abilityRef"] != *ability_ref {
            return None;
        }
        let next_ev;
        let cost = if let Some(paid) = decl.event("costPaid") {
            paid
        } else {
            let next = next?;
            if next.kind() != "chooseTargets" || next.seat != c.seat || next.frame_card != c.card {
                return None;
            }
            next_ev = Evidence::new(next, r, t)?;
            next_ev.event("costPaid")?
        };
        if cost["playerId"] != actor || cost["cardInstanceId"] != source {
            return None;
        }
        let (e, p) = paid_amounts(cost)?;
        (ability_ref["abilityIndex"].as_u64(), e, p)
    };
    let view = session.observe(q.actor)?;
    let cands = view.candidates()?;
    let priced: Vec<u16> = offer
        .options
        .iter()
        .zip(cands.iter())
        .filter(|(opt, _)| opt.kind == 0x208 && opt.subject == c.card)
        .filter_map(|(opt, raw)| {
            let price = view.priority_cost(raw.cost_ref)?;
            (price.energy == energy && price.power == power).then_some(opt.aux)
        })
        .collect();
    if let [only] = priced.as_slice() {
        return Some(*only);
    }
    let idx = usize::try_from(ability_idx?).ok()?;
    let mut all_slots: Vec<u16> = offer
        .options
        .iter()
        .filter(|opt| opt.kind == 0x208 && opt.subject == c.card)
        .map(|opt| opt.aux)
        .collect();
    all_slots.sort_unstable();
    all_slots.dedup();
    let chosen = *all_slots.get(idx)?;
    priced.contains(&chosen).then_some(chosen)
}

/// Match `SessionPhase::Priority(PriorityPrompt::EmpowerCost)` (`0x28a`) against
/// the exact energy and power receipt recorded on `confirmOptional(accepted=true)`.
pub(super) fn empower_cost(
    session: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    offer: &Offer,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    if !matches!(
        q.phase,
        SessionPhase::Priority(PriorityPrompt::EmpowerCost { .. })
    ) || offer.actor != c.seat
    {
        return None;
    }
    let (_, _, energy, power) = verify_active_ability_receipt(prev, c, r, t)?;
    let view = session.observe(q.actor)?;
    let cands = view.candidates()?;
    let mut picks = offer
        .options
        .iter()
        .zip(cands.iter())
        .enumerate()
        .filter_map(|(idx, (opt, raw))| {
            (opt.kind == SELECT_EMPOWER_COST
                && opt.subject == c.card
                && u32::from(opt.aux) == energy
                && u32::from(raw.cost_ref) == power)
                .then_some(u16::try_from(idx).ok()?)
        });
    let pick = picks.next()?;
    picks.next().is_none().then_some(SessionInput::Option(pick))
}

/// Fold `confirmOptional(accepted=true, data.source="activeAbility")` when the
/// preceding single-price `activateAbility` already placed `Item::Activation` on the chain.
pub(super) fn active_ability_confirmed(
    session: &RiftboundSession<'_, TapeRng>,
    offer: &Offer,
    prev: &Intent,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    if matches!(
        offer.phase,
        SessionPhase::Priority(PriorityPrompt::EmpowerCost { .. })
    ) {
        return false;
    }
    if verify_active_ability_receipt(prev, c, r, t).is_none() {
        return false;
    }
    let Some(top) = session.duel().turn().priority().chain().last() else {
        return false;
    };
    matches!(
        &top.payload,
        Item::Activation(act)
            if act.paid.actor.index() == c.seat && Some(act.paid.source.entity.0) == c.card
    )
}

/// Fold cancelled `activateAbility` + `confirmOptional(accepted=false, data.source="activeAbility")`
/// when zero costs or chain items were emitted.
pub(super) fn active_ability_cancelled(
    offer: &Offer,
    c: &Intent,
    next: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    if !offer.main
        || offer.actor != c.seat
        || c.kind() != "activateAbility"
        || next.kind() != "confirmOptional"
        || next.accepted != Some(false)
        || c.seat != next.seat
        || c.card.is_none()
        || c.card != next.card
        || c.i() + 1 != next.source.command_index
    {
        return false;
    }
    let (Some(decl), Some(p)) = (Evidence::new(c, r, t), Prompt::read(next, r, t)) else {
        return false;
    };
    let Some(actor) = decl.command["issuedBy"].as_str() else {
        return false;
    };
    let ability_ref = &decl.command["payload"]["abilityRef"];
    let Some(source) = ability_ref["cardInstanceId"].as_str() else {
        return false;
    };
    decl.event("abilityActivationDeclared")
        .is_some_and(|a| a["by"] == actor && a["abilityRef"] == *ability_ref)
        && decl
            .event("pausedFramePushed")
            .is_some_and(|f| f["frame"] == *p.frame)
        && p.frame["kind"] == "prompt"
        && p.frame["promptKind"] == "optional"
        && p.frame["data"]["source"] == "activeAbility"
        && p.frame["data"]["cardInstanceId"] == source
        && p.event("optionalConfirmed").is_some_and(|a| {
            a["playerId"] == actor && a["cardInstanceId"] == source && a["accepted"] == false
        })
        && [decl.events, p.span].iter().all(|span| {
            span.iter().all(|e| {
                !matches!(
                    e["type"].as_str(),
                    Some(
                        "costPaid"
                            | "resolutionChainOpened"
                            | "resolutionItemAdded"
                            | "cardDestroyed"
                            | "cardExiled"
                    )
                )
            })
        })
}

/// Fold cancelled `placeStandby` + `cancelTargeting` when zero costs or placements occurred.
pub(super) fn cancelled_standby(
    offer: &Offer,
    c: &Intent,
    next: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    if !offer.main
        || offer.actor != c.seat
        || c.kind() != "placeStandby"
        || next.kind() != "cancelTargeting"
        || c.seat != next.seat
        || c.card.is_none()
        || c.i() + 1 != next.source.command_index
    {
        return false;
    }
    let (Some(decl), Some(cancel)) = (Evidence::new(c, r, t), Evidence::new(next, r, t)) else {
        return false;
    };
    let Some(actor) = decl.command["issuedBy"].as_str() else {
        return false;
    };
    decl.event("standbyPlacementDeclared")
        .is_some_and(|d| d["playerId"] == actor)
        && cancel.command["issuedBy"] == actor
        && [decl.events, cancel.events].iter().all(|span| {
            span.iter().all(|e| {
                !matches!(
                    e["type"].as_str(),
                    Some("costPaid" | "standbyPlaced" | "runeFlipToggled" | "runeReclaimed")
                )
            })
        })
}

/// CR 832.1.c.2: Fold the zero-selection reveal confirmation (`chooseTargets([])`)
/// emitted between revealing a `ShowOff` spell's donor in hand (`ShowOffStep::Donor`)
/// and selecting the spell's board target (`ShowOffStep::Target`).
pub(super) fn show_off_spell_reveal(
    offer: &Offer,
    steps: &[Intent],
    pos: usize,
    r: &Value,
    t: &Value,
) -> bool {
    if !matches!(
        offer.phase,
        SessionPhase::Priority(PriorityPrompt::ShowOff {
            step: ShowOffStep::Target,
            ..
        })
    ) || pos < 2
    {
        return false;
    }
    let (play, donor, ack) = (&steps[pos - 2], &steps[pos - 1], &steps[pos]);
    if play.kind() != "playCard"
        || donor.kind() != "chooseTargets"
        || ack.kind() != "chooseTargets"
        || play.seat != offer.actor
        || donor.seat != offer.actor
        || ack.seat != offer.actor
        || donor.targets.len() != 1
        || !ack.targets.is_empty()
        || play.i() + 1 != donor.i()
        || donor.i() + 1 != ack.source.command_index
    {
        return false;
    }
    let (Some(ev_play), Some(ev_donor), Some(ev_ack)) = (
        Evidence::new(play, r, t),
        Evidence::new(donor, r, t),
        Prompt::read(ack, r, t),
    ) else {
        return false;
    };
    let Some(actor) = ev_play.command["issuedBy"].as_str() else {
        return false;
    };
    let Some(spell) = ev_play.command["payload"]["cardInstanceId"].as_str() else {
        return false;
    };
    let (Some(cost), Some(played), Some(chosen)) = (
        ev_ack.event("costPaid"),
        ev_ack.event("cardPlayed"),
        ev_ack.event("targetsChosen"),
    ) else {
        return false;
    };
    ev_donor.command["issuedBy"] == actor
        && ev_ack.command["issuedBy"] == actor
        && ev_ack.frame["kind"] == "targeting"
        && ev_ack.frame["purpose"] == "effect"
        && ev_ack.frame["displayVisibility"] == "reveal"
        && ev_ack.frame["minSelections"] == 0
        && ev_ack.frame["maxSelections"] == 0
        && ev_ack.frame["resume"]["sourceCardId"] == spell
        && ev_donor.events.iter().any(|e| {
            e["type"] == "cardsRevealed"
                && e["payload"]["cardInstanceIds"] == ev_donor.command["payload"]["targetIds"]
                && e["payload"]["cardInstanceIds"] == ev_ack.frame["displaySet"]
        })
        && chosen["by"] == actor
        && chosen["frameId"] == ev_ack.frame["frameId"]
        && chosen["targetIds"] == json!([])
        && cost["playerId"] == actor
        && cost["cardInstanceId"] == spell
        && played["playerId"] == actor
        && played["cardInstanceId"] == spell
        && played["fromZone"] == "hand"
        && played["toZone"] == "resolveArea"
        && ev_ack.span.iter().any(|e| {
            matches!(
                e["type"].as_str(),
                Some("resolutionChainOpened" | "resolutionItemAdded")
            ) && e["payload"]["itemKind"] == "spell"
                && e["payload"]["sourcePlayer"] == actor
        })
        && ev_ack.span.iter().any(|e| {
            e["type"] == "pausedFramePushed"
                && e["payload"]["frame"]["kind"] == "targeting"
                && e["payload"]["frame"]["purpose"] == "effect"
                && e["payload"]["frame"]["operatingPlayerId"] == actor
        })
}

/// CR 370.1.b.1: Fold `confirmOrder` of 2 triggers when one trigger is an immediate
/// `[Add]` resource trigger (already resolved immediately by native without using the
/// chain) and the sole remaining trigger matches native's single chain or pending trigger.
pub(super) fn add_trigger_order(
    session: &RiftboundSession<'_, TapeRng>,
    q: Option<SessionRequest>,
    offer: Option<&Offer>,
    steps: &[Intent],
    pos: usize,
    r: &Value,
    t: &Value,
) -> bool {
    let c = &steps[pos];
    if c.kind() != "confirmOrder"
        || c.order.len() != 2
        || offer.is_some_and(|o| matches!(o.phase, SessionPhase::TriggerOrder))
    {
        return false;
    }
    let Some(ev) = Evidence::new(c, r, t) else {
        return false;
    };
    let Some(actor) = ev.command["issuedBy"].as_str() else {
        return false;
    };
    let Some(opened) = ev
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "triggerOrderingOpened")
        .map(|e| &e["payload"])
    else {
        return false;
    };
    let Some(group) = opened["triggers"].as_array() else {
        return false;
    };
    let Some(ordered) = c.source_ordered_ids(t) else {
        return false;
    };
    if group.len() != 2
        || ordered.len() != 2
        || opened["playerId"] != actor
        || ev.event("triggerOrderingConfirmed").is_none_or(|ack| {
            ack["playerId"] != actor || ack["orderedTriggerIds"].as_array() != Some(ordered)
        })
    {
        return false;
    }
    // Either `c` itself immediately settled one `[Add]` trigger with `energyGained`, or
    // `c` pushed the sibling trigger's prompt and `steps[pos + 1]` settled the `[Add]` trigger
    // without opening any reaction window for it.
    let settled_add_source = |span: &[Value]| -> Option<String> {
        let gain = span
            .iter()
            .find(|e| e["type"] == "energyGained" && e["payload"]["playerId"] == actor)?;
        let _ = gain;
        let settled = span.iter().find(|e| {
            e["type"] == "resolutionItemSettled"
                && e["payload"]["itemKind"] == "skill"
                && e["payload"]["outcome"] == "resolved"
                && e["payload"]["sourcePlayer"] == actor
        })?;
        let src = settled["payload"]["sourceCardId"].as_str()?;
        (!span.iter().any(|e| {
            e["type"] == "reactionWindowEntryAdded" && e["payload"]["sourceCardId"] == src
        }))
        .then(|| src.to_string())
    };
    let add_src = settled_add_source(ev.events).or_else(|| {
        let next = steps.get(pos + 1)?;
        if next.seat != c.seat || next.source.command_index != c.i() + 1 {
            return None;
        }
        let next_ev = Evidence::new(next, r, t)?;
        settled_add_source(next_ev.events)
    });
    let Some(add_src) = add_src else {
        return false;
    };
    let Some(add_idx) = group
        .iter()
        .position(|tr| tr["sourceCardId"].as_str() == Some(add_src.as_str()))
    else {
        return false;
    };
    if group[1 - add_idx]["sourceCardId"].as_str() == Some(add_src.as_str()) {
        return false;
    }
    let add_order_pos = match ordered.iter().position(|id| *id == group[add_idx]["id"]) {
        Some(idx) => idx,
        None => return false,
    };
    let Some(other_entity) = c.order[1 - add_order_pos] else {
        return false;
    };
    let duel = session.duel();
    if duel.turn().priority().window() == Window::PlacingTriggers {
        let Some(req) = q else {
            return false;
        };
        if req.actor.index() != c.seat || duel.trigger_placement_options().count() != 1 {
            return false;
        }
        let idx = duel.trigger_placement_options().next().unwrap();
        duel.pending_triggers()
            .get(idx)
            .is_some_and(|cap| cap.donor.entity.0 == other_entity && cap.chooser.index() == c.seat)
    } else {
        let chain = duel.turn().priority().chain();
        chain.len() == 1
            && matches!(
                &chain[0].payload,
                Item::Trigger { prepared, .. }
                    if prepared.capture.donor.entity.0 == other_entity
                        && prepared.capture.chooser.index() == c.seat
            )
    }
}

/// RB-THEIRS-022 (CR 383.2, 383.3.a–d, 403.1, 405.2, 416.1.c):
/// `blade-dancer` (*"When you conquer, you may pay [1] to ready me"*) has no
/// orientation condition in its trigger event; ArenaBar omits the trigger whenever
/// `blade-dancer` is currently `READY` at conquest time.
pub(super) fn ready_conquer_omitted(
    session: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    offer: &Offer,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    let duel = session.duel();
    if duel.turn().priority().window() != Window::PlacingTriggers {
        return false;
    }
    let actor = q.actor;
    let Some(legend_zone) = duel.zones().owned(actor, SeatZone::Legend) else {
        return false;
    };
    let Some([legend_id]) = duel.world().members(legend_zone) else {
        return false;
    };
    let Some(legend_state) = duel.world().entity(*legend_id) else {
        return false;
    };
    if legend_state.orientation != READY || !card_is(session, legend_id.0, "riftbound:blade-dancer")
    {
        return false;
    }
    let waiting_on_blade_dancer = match q.phase {
        SessionPhase::Priority(PriorityPrompt::TriggerFee { .. }) => {
            offer.kind(0x281).is_some()
                && session
                    .public_prompt_context(actor)
                    .and_then(|ctx| ctx.source_card_def)
                    == Some(legend_state.definition)
        }
        SessionPhase::TriggerOrder => offer
            .options
            .iter()
            .any(|opt| opt.kind == 0x341 && opt.subject == Some(legend_id.0)),
        _ => false,
    };
    if !waiting_on_blade_dancer || c.card == Some(legend_id.0) {
        return false;
    }
    let Some(ev) = Evidence::new(c, r, t) else {
        return false;
    };
    let Some(actor_str) = r["initialSnapshot"]["playerOrder"]
        .get(actor.index() as usize)
        .and_then(Value::as_str)
    else {
        return false;
    };
    let Some(setup) = ev
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "setupSnapshotApplied")
        .map(|e| &e["payload"]["snapshot"])
    else {
        return false;
    };
    let raw_legend = r["initialSnapshot"]["players"][actor_str]["legendCard"]["id"]
        .as_str()
        .or_else(|| setup["players"][actor_str]["legendCard"]["id"].as_str());
    let Some(raw_legend) = raw_legend else {
        return false;
    };
    let Some(conq_pos) = ev.before.iter().rposition(|e| {
        e["type"] == "battlefieldConquered" && e["payload"]["playerId"] == actor_str
    }) else {
        return false;
    };
    let since_conquest = &ev.before[conq_pos..];
    // Must be the current conquest batch (no turn advancement or later conquest/main play settled after it).
    if since_conquest.iter().any(|e| {
        matches!(
            e["type"].as_str(),
            Some("turnAdvanced" | "cardPlayed" | "standbyPlaced" | "unitMoved")
        )
    }) || !since_conquest.iter().any(|e| {
        e["type"] == "scoreGranted"
            && e["payload"]["playerId"] == actor_str
            && e["payload"]["reason"] == "conquest"
    }) {
        return false;
    }
    let mentioned = |e: &Value| {
        let p = &e["payload"];
        p["cardInstanceId"] == raw_legend
            || p["sourceCardId"] == raw_legend
            || p["sourceAbilityRef"]["cardInstanceId"] == raw_legend
            || p["frame"]["data"]["cardInstanceId"] == raw_legend
            || p["triggers"]
                .as_array()
                .is_some_and(|arr| arr.iter().any(|tr| tr["sourceCardId"] == raw_legend))
    };
    !since_conquest.iter().chain(ev.events.iter()).any(mentioned)
        && EntityId(legend_id.0) == *legend_id
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rb_bridge_078_active_ability_confirmation_requires_matching_frame_and_paid_cost() {
        let mut prev = Intent::default();
        prev.source.command_type = "activateAbility".into();
        prev.source.command_index = 4;
        prev.end_index = 4;
        prev.seat = 0;
        prev.card = Some(12);

        let mut curr = Intent::default();
        curr.source.command_type = "confirmOptional".into();
        curr.source.command_index = 5;
        curr.end_index = 5;
        curr.seat = 0;
        curr.card = Some(12);
        curr.accepted = Some(true);
        prev.source.source_event_seq_range = [0, 1];
        curr.source.source_event_seq_range = [2, 5];

        let frame = json!({
            "frameId": "f1",
            "kind": "prompt",
            "promptKind": "optional",
            "data": {
                "source": "activeAbility",
                "playerId": "p0",
                "cardInstanceId": "c12",
                "abilityIndex": 0
            }
        });
        let r = json!({
            "events": [
                {"commandId": "cmd4", "type": "abilityActivationDeclared", "payload": {"by": "p0", "abilityRef": {"cardInstanceId": "c12", "abilityIndex": 0}}},
                {"commandId": "cmd4", "type": "pausedFramePushed", "payload": {"frame": frame}},
                {"commandId": "cmd5", "type": "optionalConfirmed", "payload": {"playerId": "p0", "cardInstanceId": "c12", "accepted": true}},
                {"commandId": "cmd5", "type": "costPaid", "payload": {"playerId": "p0", "cardInstanceId": "c12", "autoTap": 2, "tapToLock": 0, "autoFlip": {"red": 1}, "flipToLock": {}}},
                {"commandId": "cmd5", "type": "resolutionChainOpened", "payload": {"chainId": "ch1", "itemId": "it1", "itemKind": "skill", "sourcePlayer": "p0", "sourceAbilityRef": {"cardInstanceId": "c12", "abilityIndex": 0}}},
                {"commandId": "cmd5", "type": "resolutionItemConfirmed", "payload": {"chainId": "ch1", "itemId": "it1"}}
            ]
        });
        let t = json!({
            "commands": [
                {}, {}, {}, {},
                {"commandId": "cmd4", "type": "activateAbility", "issuedBy": "p0", "payload": {"abilityRef": {"cardInstanceId": "c12", "abilityIndex": 0}}},
                {"commandId": "cmd5", "type": "confirmOptional", "issuedBy": "p0", "payload": {"frameId": "f1", "cardInstanceId": "c12", "accepted": true}}
            ]
        });
        let (_, _, energy, power) = verify_active_ability_receipt(&prev, &curr, &r, &t).unwrap();
        assert_eq!((energy, power), (2, 1));

        let mut wrong_src = r.clone();
        wrong_src["events"][1]["payload"]["frame"]["data"]["source"] = json!("abilityFlow");
        assert!(verify_active_ability_receipt(&prev, &curr, &wrong_src, &t).is_none());

        let mut wrong_idx = r;
        wrong_idx["events"][4]["payload"]["sourceAbilityRef"]["abilityIndex"] = json!(1);
        assert!(verify_active_ability_receipt(&prev, &curr, &wrong_idx, &t).is_none());
    }
}
