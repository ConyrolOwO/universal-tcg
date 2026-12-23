//! Wave 6 universal bridge state closures and strict external violation checks.
use super::{
    prompts::{Prompt, card_is},
    triggers::Evidence,
    *,
};
use crate::CardMap;
use tcg_core::EntityId;
use tcg_riftbound::{
    setup::{READY, SeatZone},
    spells::{SPELL_MODE_ACTION, SPELL_MODE_FEE_ACTION, SPELL_MODE_TARGET_ACTION, SpellModalStage},
    triggers::target_ballot::TriggerTargetStage,
};

fn card_slug<'a>(session: &'a RiftboundSession<'_, TapeRng>, id: u16) -> Option<&'a str> {
    let duel = session.duel();
    let pack = duel.pack();
    let def = duel.world().entity(EntityId(id))?.definition;
    Some(pack.strings[pack.cards[def.0 as usize].card_id.to_native() as usize].as_str())
}

fn modal_mode_index(slug: &str, choice_type: Option<&str>, payload: &Value) -> Option<u16> {
    if choice_type == Some("yesNo") {
        let accepted = payload["accepted"].as_bool()?;
        return match slug {
            "riftbound:disposal-order"
            | "riftbound:flurry-of-feathers"
            | "riftbound:mesmerize"
            | "riftbound:sanction" => Some(u16::from(!accepted)),
            _ => None,
        };
    }
    let opt = payload["selectedOptionId"].as_str()?;
    match (slug, opt) {
        ("riftbound:lost-to-the-sands", "damage") => Some(0),
        ("riftbound:lost-to-the-sands", "destroy") => Some(1),
        ("riftbound:command-attack", "move") => Some(0),
        ("riftbound:command-attack", "peek") => Some(1),
        ("riftbound:encore", "damage") => Some(0),
        ("riftbound:encore", "recruits") => Some(1),
        ("riftbound:encore", "power") => Some(2),
        ("riftbound:encore", "draw") => Some(3),
        ("riftbound:curtain-call", "draw") => Some(0),
        ("riftbound:curtain-call", "damage-field-2") => Some(1),
        ("riftbound:curtain-call", "damage-base-3") => Some(2),
        ("riftbound:curtain-call", "power-minus-4") => Some(3),
        _ => None,
    }
}

fn premature_spell_effect(span: &[Value]) -> bool {
    let limit = span
        .iter()
        .position(|e| e["type"] == "resolutionItemResolving")
        .unwrap_or(span.len());
    span[..limit].iter().any(|e| {
        matches!(
            e["type"].as_str(),
            Some(
                "cardsDrawn"
                    | "cardsReclaimed"
                    | "cardDestroyed"
                    | "cardExiled"
                    | "unitDamaged"
                    | "unitMoved"
                    | "indicatorSpawned"
            )
        )
    })
}

/// CR 355.3, 355.4, 356.1.a: Map `PriorityPrompt::SpellModal` (`Fees` `0x27b`,
/// `Mode` `0x27c`, `Target` `0x27d`) from verified modal spell declarations.
/// Premature resolution effects executed before opening the reaction window are rejected.
pub(super) fn spell_modal(
    session: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    offer: &Offer,
    steps: &[Intent],
    pos: usize,
    r: &Value,
    t: &Value,
) -> Option<(SessionInput, usize)> {
    let SessionPhase::Priority(PriorityPrompt::SpellModal { stage, .. }) = q.phase else {
        return None;
    };
    let c = steps.get(pos)?;
    if c.seat != offer.actor {
        return None;
    }
    match stage {
        SpellModalStage::Fees => {
            if c.kind() != "confirmExtraCost" {
                return None;
            }
            let p = Prompt::read(c, r, t)?;
            let actor = p.command["issuedBy"].as_str()?;
            let card = p.command["payload"]["cardInstanceId"].as_str()?;
            let keys = p.command["payload"]["acceptedKeys"].as_array()?;
            let answer = p.event("extraCostConfirmed")?;
            if p.frame["kind"] != "prompt"
                || p.frame["promptKind"] != "extraCost"
                || p.frame["data"]["playerId"] != actor
                || p.frame["data"]["cardInstanceId"] != card
                || answer["playerId"] != actor
                || answer["cardInstanceId"] != card
                || answer["acceptedKeys"] != p.command["payload"]["acceptedKeys"]
                || premature_spell_effect(p.span)
            {
                return None;
            }
            let mut indices = Vec::with_capacity(keys.len());
            for key in keys {
                let fee_aux = match key.as_str()? {
                    "echo_0" => 0u16,
                    "echo_1" => 1u16,
                    "echo_2" => 2u16,
                    _ => return None,
                };
                let idx = offer
                    .options
                    .iter()
                    .position(|opt| opt.kind == SPELL_MODE_FEE_ACTION && opt.aux == fee_aux)?;
                let idx = u16::try_from(idx).ok()?;
                if indices.contains(&idx) {
                    return None;
                }
                indices.push(idx);
            }
            indices.sort_unstable();
            Some((SessionInput::Set(indices), 1))
        }
        SpellModalStage::Mode => {
            if c.kind() != "confirmPromptChoice" {
                return None;
            }
            let spell_id = c.card?;
            let slug = card_slug(session, spell_id)?;
            let p = Prompt::read(c, r, t)?;
            let actor = p.command["issuedBy"].as_str()?;
            let card = p.command["payload"]["cardInstanceId"].as_str()?;
            let data = &p.frame["data"];
            let answer = p.event("promptChoiceConfirmed")?;
            if p.frame["kind"] != "prompt"
                || p.frame["promptKind"] != "promptChoice"
                || data["playerId"] != actor
                || data["cardInstanceId"] != card
                || answer["playerId"] != actor
                || answer["cardInstanceId"] != card
                || premature_spell_effect(p.span)
            {
                return None;
            }
            let mode_aux = if let Some(idx) =
                modal_mode_index(slug, data["choiceType"].as_str(), &p.command["payload"])
            {
                idx
            } else if data["choiceType"] == "yesNo"
                && p.command["payload"]["accepted"] == true
                && offer.options.len() == 1
                && offer.options[0].kind == SPELL_MODE_ACTION
            {
                offer.options[0].aux
            } else {
                return None;
            };
            let input = offer.pick(|opt| opt.kind == SPELL_MODE_ACTION && opt.aux == mode_aux)?;
            Some((input, 1))
        }
        SpellModalStage::Target => {
            if c.kind() != "chooseTargets" {
                return None;
            }
            let ev = Evidence::new(c, r, t)?;
            let frame = ev.target_frame()?;
            if frame["purpose"] != "effect" || premature_spell_effect(ev.events) {
                return None;
            }
            if offer
                .options
                .iter()
                .any(|opt| opt.kind == SPELL_MODE_TARGET_ACTION && opt.flags != 0)
            {
                let [Some(gear)] = c.targets.as_slice() else {
                    return None;
                };
                if let Some(zone) = c.dest.or(c.target_zone) {
                    let input = offer.pick(|opt| {
                        opt.kind == SPELL_MODE_TARGET_ACTION
                            && opt.subject == Some(*gear)
                            && opt.flags == zone
                    })?;
                    return Some((input, 1));
                }
                let next = steps.get(pos + 1)?;
                let zone = next.dest.or(next.target_zone)?;
                if next.kind() != "chooseTargets"
                    || next.seat != c.seat
                    || next.i() != c.i() + 1
                    || !next.targets.is_empty()
                {
                    return None;
                }
                let next_ev = Evidence::new(next, r, t)?;
                if premature_spell_effect(next_ev.events) {
                    return None;
                }
                let input = offer.pick(|opt| {
                    opt.kind == SPELL_MODE_TARGET_ACTION
                        && opt.subject == Some(*gear)
                        && opt.flags == zone
                })?;
                return Some((input, 2));
            }
            Some((offer.targets(&c.targets)?, 1))
        }
    }
}

/// CR 467.2: Fold an explicit zero-damage `assignDamage(assignments: [])` command
/// emitted for the non-damaging combatant while native `SessionPhase::Combat`
/// requests damage assignment only from the opposing seat with positive Might.
pub(super) fn zero_damage_assigned(
    q: Option<SessionRequest>,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> bool {
    let Some(req) = q else {
        return false;
    };
    if !matches!(req.phase, SessionPhase::Combat)
        || req.actor.index() == c.seat
        || c.kind() != "assignDamage"
        || !c.damage.is_empty()
        || !c.assigned[c.seat as usize].is_empty()
    {
        return false;
    }
    let Some(ev) = Evidence::new(c, r, t) else {
        return false;
    };
    let Some(actor) = ev.command["issuedBy"].as_str() else {
        return false;
    };
    let Some(assigned) = ev.event("damageAssigned") else {
        return false;
    };
    assigned["by"] == actor
        && assigned["totalDamage"].as_u64().unwrap_or(0) == 0
        && assigned["assignments"]
            .as_array()
            .is_some_and(Vec::is_empty)
        && ev.events.iter().all(|e| {
            e["commandId"] == ev.command["commandId"]
                && matches!(
                    e["type"].as_str(),
                    Some("damageAssigned" | "combatPhaseAdvanced" | "actionLoopObserved")
                )
        })
}

/// CR 419 / `zhonya-s-hourglass`: Map `confirmOrder` on
/// `PriorityPrompt::CombatDeathReplacement` (`0x34b`, `aux == 0` `Hourglass`)
/// when the replacement receipt destroys the unattached Hourglass and recalls
/// the exact ordered combat casualty.
pub(super) fn combat_death_order(
    offer: &Offer,
    c: &Intent,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    if !matches!(
        offer.phase,
        SessionPhase::Priority(PriorityPrompt::CombatDeathReplacement { .. })
    ) || offer.actor != c.seat
        || offer.schema != ChoiceSchema::Option
        || c.kind() != "confirmOrder"
        || c.order.is_empty()
    {
        return None;
    }
    let saved = c.order[0]?;
    let ev = Evidence::new(c, r, t)?;
    let actor = ev.command["issuedBy"].as_str()?;
    let replaced = ev.event("replacementUsageRecorded")?;
    let recalled = ev.event("unitsRecalled")?;
    let [recalled_id] = recalled["cardInstanceIds"].as_array()?.as_slice() else {
        return None;
    };
    let [affected] = replaced["operation"]["affected"].as_array()?.as_slice() else {
        return None;
    };
    if replaced["operation"]["type"] != "destroy"
        || replaced["operation"]["continuesOriginal"] != false
        || affected["controllerId"] != actor
        || affected["objectId"] != *recalled_id
        || recalled["playerId"] != actor
        || !ev.events.iter().any(|e| {
            e["type"] == "cardDestroyed"
                && e["payload"]["controllerIdAtDestroy"] == actor
                && e["payload"]["cardInstanceId"] != *recalled_id
        })
    {
        return None;
    }
    let mut matches = offer
        .options
        .iter()
        .enumerate()
        .filter(|(_, opt)| opt.kind == 0x34b && opt.aux == 0 && opt.target == Some(saved));
    let (idx, _) = matches.next()?;
    matches
        .next()
        .is_none()
        .then_some(SessionInput::Option(u16::try_from(idx).ok()?))
}

/// CR 403.4: When native prompts `TriggerTargetStage::Optional` (`0x270` / `0x271`)
/// for an optional targeted trigger that has zero legal targets (so accepting `0x270`
/// on a cloned session immediately removes the trigger without opening any `Target`
/// ballot or adding any chain item), and the source replay emitted no prompt/chain
/// for that trigger, submit `0x271` without advancing the source cursor.
pub(super) fn zero_target_optional_trigger(
    session: &RiftboundSession<'_, TapeRng>,
    q: SessionRequest,
    offer: &Offer,
    c: Option<&Intent>,
) -> Option<SessionInput> {
    let SessionPhase::Priority(PriorityPrompt::TriggerTarget(prompt)) = q.phase else {
        return None;
    };
    if prompt.stage != TriggerTargetStage::Optional || offer.schema != ChoiceSchema::Option {
        return None;
    }
    let accept = offer.kind(0x270)?;
    let decline = offer.kind(0x271)?;
    let source = session
        .public_prompt_context(q.actor)
        .and_then(|ctx| ctx.source_handle)
        .and_then(|h| session.duel().visible_choice_entity(q.actor, h))
        .map(|e| e.entity.0)?;
    if c.is_some_and(|cmd| {
        matches!(cmd.kind(), "confirmOptional" | "chooseTargets")
            && cmd.seat == offer.actor
            && (cmd.card == Some(source) || cmd.frame_card == Some(source))
    }) {
        return None;
    }
    let before_chain = session.duel().turn().priority().chain().len();
    let before_pending = session.duel().pending_triggers().len();
    let mut probe = session.clone();
    probe.submit(q.actor, q.request, &accept).ok()?;
    let next = probe.advance().ok()?;
    if probe.duel().turn().priority().chain().len() != before_chain
        || probe.duel().pending_triggers().len() + 1 != before_pending
    {
        return None;
    }
    if let SessionProgress::Choice(next_req) = next
        && matches!(
            next_req.phase,
            SessionPhase::Priority(
                PriorityPrompt::TriggerTarget(_)
                    | PriorityPrompt::TriggerFee { .. }
                    | PriorityPrompt::TriggerObjectFee { .. }
                    | PriorityPrompt::TriggerZone(_)
            )
        )
        && probe
            .public_prompt_context(next_req.actor)
            .and_then(|ctx| ctx.source_handle)
            .and_then(|h| probe.duel().visible_choice_entity(next_req.actor, h))
            .is_some_and(|e| e.entity.0 == source)
    {
        return None;
    }
    Some(decline)
}

/// CR 359 / `OptionalZoneMove` (`0x2c1` / `0x2c2` in `Window::Resolving`):
/// When ArenaBar pre-locked or resolved the optional zone move inside the preceding
/// resolution command (`prev`) without emitting a separate prompt command, select
/// `0x2c1` (move) or `0x2c2` (stay) from `prev`'s verified `unitMoved` +
/// `resolutionItemSettled` receipt without advancing the cursor.
pub(super) fn optional_zone_move(
    session: &RiftboundSession<'_, TapeRng>,
    offer: &Offer,
    prev: &Intent,
    c: Option<&Intent>,
    r: &Value,
    t: &Value,
) -> Option<SessionInput> {
    if !matches!(
        offer.phase,
        SessionPhase::Priority(PriorityPrompt::OptionalZoneMove { .. })
    ) || !matches!(
        session.duel().turn().priority().window(),
        Window::Resolving(_)
    ) {
        return None;
    }
    if c.is_some_and(|cmd| {
        cmd.seat == offer.actor
            && matches!(cmd.kind(), "confirmOptional" | "confirmPromptChoice")
            && cmd.accepted.is_some()
    }) {
        return None;
    }
    let yes = offer.kind(0x2c1)?;
    let no = offer.kind(0x2c2)?;
    let ev = Evidence::new(prev, r, t)?;
    if !ev
        .events
        .iter()
        .any(|e| e["type"] == "resolutionItemResolving")
        || !ev
            .events
            .iter()
            .any(|e| e["type"] == "resolutionItemSettled" && e["payload"]["outcome"] == "resolved")
    {
        return None;
    }
    let moved = ev.events.iter().any(|e| e["type"] == "unitMoved");
    Some(if moved { yes } else { no })
}

fn effect_origin_template(v: &Value) -> Option<&str> {
    match v {
        Value::Object(map) => {
            if let Some(tmpl) = map
                .get("__effectOrigin")
                .and_then(|o| o.get("templateId"))
                .and_then(Value::as_str)
            {
                return Some(tmpl);
            }
            let mut found = None;
            for child in map.values() {
                if let Some(t) = effect_origin_template(child) {
                    if let Some(prev) = found
                        && prev != t
                    {
                        return None;
                    }
                    found = Some(t);
                }
            }
            found
        }
        Value::Array(items) => {
            let mut found = None;
            for child in items {
                if let Some(t) = effect_origin_template(child) {
                    if let Some(prev) = found
                        && prev != t
                    {
                        return None;
                    }
                    found = Some(t);
                }
            }
            found
        }
        _ => None,
    }
}

/// CR 383.3.d: Disambiguate `confirmOrder` triggers that share the same recipient
/// `sourceCardId` in ArenaBar when one trigger was granted by a static aura donor
/// (e.g. `forecaster` granting `[Vision]` to `bubble-bot`), using each ability's
/// `__effectOrigin.templateId` to map onto native's distinct `0x341` donor subjects.
pub(super) fn aura_granted_trigger_order(
    session: &RiftboundSession<'_, TapeRng>,
    cards: &CardMap,
    offer: &Offer,
    _cmd: &Intent,
    ev: &Evidence<'_>,
) -> Option<Vec<u16>> {
    let ids = ev.command["payload"]["orderedIds"].as_array()?;
    let opened = ev
        .before
        .iter()
        .rev()
        .find(|e| e["type"] == "triggerOrderingOpened")?;
    let triggers = opened["payload"]["triggers"].as_array()?;
    if ids.len() < 2 || ids.len() != offer.options.len() || triggers.len() != ids.len() {
        return None;
    }
    let duel = session.duel();
    let mut resolved = Vec::with_capacity(ids.len());
    for id in ids {
        let tr = triggers.iter().find(|item| item["id"] == *id)?;
        let ab_idx = usize::try_from(tr["abilityIndex"].as_u64()?).ok()?;
        let ab = tr["triggerContext"]["lastKnownCard"]["abilities"].get(ab_idx)?;
        let tmpl = effect_origin_template(ab)?;
        let (def, _) = cards.resolve(&json!({ "templateId": tmpl }))?;
        let mut cands = offer.options.iter().filter_map(|opt| {
            if opt.kind != 0x341 {
                return None;
            }
            let subj = opt.subject?;
            (duel.world().entity(EntityId(subj))?.definition == def).then_some(subj)
        });
        let subj = cands.next()?;
        if cands.next().is_some() || resolved.contains(&subj) {
            return None;
        }
        resolved.push(subj);
    }
    Some(resolved)
}

/// CR 383.3.d: When ArenaBar omitted `triggerOrderingOpened` / `confirmOrder` for
/// simultaneous triggers controlled by `offer.actor` (e.g. a unit's `[Deathknell]`
/// plus a battlefield's `onUnitDestroyed` trigger) yet explicitly recorded all
/// `offer.options.len()` triggers being placed and confirmed onto the chain in
/// `prev` (`resolutionChainOpened` followed by `resolutionItemAdded`), pick the
/// `0x341` candidate matching `resolutionChainOpened` without advancing `cursor`.
pub(super) fn implicit_chain_trigger_order(
    session: &RiftboundSession<'_, TapeRng>,
    cards: &CardMap,
    offer: &Offer,
    steps: &[Intent],
    from: usize,
    (r, t): (&Value, &Value),
) -> Option<(SessionInput, usize)> {
    let c = steps.get(from)?;
    if offer.phase != SessionPhase::TriggerOrder
        || offer.schema != ChoiceSchema::Option
        || offer.options.len() != 2
        || c.kind() == "confirmOrder"
        || from == 0
    {
        return None;
    }
    let actor_str = r["initialSnapshot"]["playerOrder"]
        .get(offer.actor as usize)?
        .as_str()?;
    let (src_idx, ev) = (0..from)
        .rev()
        .take_while(|&idx| steps[idx].pass())
        .find_map(|idx| {
            let ev = Evidence::new(&steps[idx], r, t)?;
            if ev.events.iter().any(|e| {
                matches!(
                    e["type"].as_str(),
                    Some("triggerOrderingOpened" | "resolutionChainClosed")
                )
            }) {
                return None;
            }
            ev.events
                .iter()
                .any(|e| {
                    e["type"] == "resolutionChainOpened"
                        && e["payload"]["itemKind"] == "skill"
                        && e["payload"]["sourcePlayer"] == actor_str
                })
                .then_some((idx, ev))
        })?;
    let opened = ev.events.iter().find(|e| {
        e["type"] == "resolutionChainOpened"
            && e["payload"]["itemKind"] == "skill"
            && e["payload"]["sourcePlayer"] == actor_str
    })?;
    let chain_id = opened["payload"]["chainId"].as_str()?;
    let added: Vec<_> = ev
        .events
        .iter()
        .filter(|e| {
            e["type"] == "resolutionItemAdded"
                && e["payload"]["chainId"] == chain_id
                && e["payload"]["itemKind"] == "skill"
                && e["payload"]["sourcePlayer"] == actor_str
        })
        .collect();
    if added.len() != 1 {
        return None;
    }
    for item_ev in [opened, added[0]] {
        let item_id = item_ev["payload"]["itemId"].as_str()?;
        if !ev.events.iter().any(|e| {
            e["type"] == "resolutionItemConfirmed"
                && e["payload"]["chainId"] == chain_id
                && e["payload"]["itemId"] == item_id
        }) {
            return None;
        }
    }
    let first_raw = opened["payload"]["sourceAbilityRef"]["cardInstanceId"].as_str()?;
    let second_raw = added[0]["payload"]["sourceAbilityRef"]["cardInstanceId"].as_str()?;
    if first_raw == second_raw {
        return None;
    }
    let def_from_raw = |raw: &str| -> Option<tcg_pack::CardDefId> {
        let prefix = raw.split("_seed_").next()?;
        let normalized = prefix.replace('·', "-");
        cards
            .resolve(&json!({ "templateId": normalized }))
            .map(|(d, _)| d)
    };
    let first_def = def_from_raw(first_raw)?;
    let second_def = def_from_raw(second_raw)?;
    if first_def == second_def {
        return None;
    }
    let duel = session.duel();
    let indices: Vec<_> = duel.trigger_placement_options().collect();
    if indices.len() != 2 {
        return None;
    }
    let defs = [
        duel.pending_triggers().get(indices[0])?.donor_definition,
        duel.pending_triggers().get(indices[1])?.donor_definition,
    ];
    if !((defs[0] == first_def && defs[1] == second_def)
        || (defs[0] == second_def && defs[1] == first_def))
    {
        return None;
    }
    let pick = usize::from(defs[0] != first_def);
    Some((SessionInput::Option(u16::try_from(pick).ok()?), src_idx))
}

/// RB-THEIRS-025 (CR 383.2):
/// `green-father` (*"When you hold or conquer, you may exhaust me to channel 1 rune
/// exhausted"*) triggers on any hold or conquer by its controller; ArenaBar omits the
/// trigger when the conquered or held battlefield is a `Brush` (`UNL-T03`) token
/// battlefield.
pub(super) fn green_father_brush_omitted(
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
    if legend_state.orientation != READY || !card_is(session, legend_id.0, "riftbound:green-father")
    {
        return false;
    }
    let waiting_on_green_father = match q.phase {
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
    if !waiting_on_green_father || c.card == Some(legend_id.0) {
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
    let Some(raw_legend) = r["initialSnapshot"]["players"][actor_str]["legendCard"]["id"]
        .as_str()
        .or_else(|| setup["players"][actor_str]["legendCard"]["id"].as_str())
    else {
        return false;
    };
    let Some(score_pos) = ev.before.iter().rposition(|e| {
        e["type"] == "scoreGranted"
            && e["payload"]["playerId"] == actor_str
            && matches!(
                e["payload"]["reason"].as_str(),
                Some("conquest" | "holdout")
            )
    }) else {
        return false;
    };
    let bf_id = ev.before[score_pos]["payload"]["battlefieldId"]
        .as_str()
        .unwrap_or_default();
    let since_score = &ev.before[score_pos..];
    let has_brush = bf_id.contains("UNL·T03")
        || bf_id.contains("UNL-T03")
        || offer.options.iter().any(|opt| {
            opt.subject
                .is_some_and(|id| card_is(session, id, "riftbound:brush"))
        })
        || since_score.iter().chain(ev.events.iter()).any(|e| {
            let p = &e["payload"];
            p["cardInstanceId"]
                .as_str()
                .is_some_and(|s| s.contains("UNL·T03") || s.contains("UNL-T03"))
                || p["frame"]["data"]["cardInstanceId"]
                    .as_str()
                    .is_some_and(|s| s.contains("UNL·T03") || s.contains("UNL-T03"))
        });
    if !has_brush {
        return false;
    }
    if since_score.iter().any(|e| {
        matches!(
            e["type"].as_str(),
            Some("turnAdvanced" | "cardPlayed" | "standbyPlaced" | "unitMoved")
        )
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
    !since_score.iter().chain(ev.events.iter()).any(mentioned)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modal_mode_table_maps_exact_yaml_indices_and_rejects_unknown_options() {
        assert_eq!(
            modal_mode_index(
                "riftbound:lost-to-the-sands",
                Some("options"),
                &json!({"selectedOptionId": "damage"})
            ),
            Some(0)
        );
        assert_eq!(
            modal_mode_index(
                "riftbound:lost-to-the-sands",
                Some("options"),
                &json!({"selectedOptionId": "destroy"})
            ),
            Some(1)
        );
        assert_eq!(
            modal_mode_index(
                "riftbound:curtain-call",
                Some("options"),
                &json!({"selectedOptionId": "power-minus-4"})
            ),
            Some(3)
        );
        assert_eq!(
            modal_mode_index(
                "riftbound:mesmerize",
                Some("yesNo"),
                &json!({"accepted": true})
            ),
            Some(0)
        );
        assert_eq!(
            modal_mode_index(
                "riftbound:mesmerize",
                Some("yesNo"),
                &json!({"accepted": false})
            ),
            Some(1)
        );
        assert_eq!(
            modal_mode_index(
                "riftbound:lost-to-the-sands",
                Some("options"),
                &json!({"selectedOptionId": "unknown"})
            ),
            None
        );
    }

    #[test]
    fn premature_spell_effect_detects_early_draw_before_resolving() {
        let clean = [
            json!({"type": "promptChoiceConfirmed"}),
            json!({"type": "resolutionItemConfirmed"}),
            json!({"type": "pausedFramePushed"}),
        ];
        assert!(!premature_spell_effect(&clean));
        let early_draw = [
            json!({"type": "promptChoiceConfirmed"}),
            json!({"type": "cardsDrawn"}),
            json!({"type": "resolutionItemConfirmed"}),
        ];
        assert!(premature_spell_effect(&early_draw));
    }

    #[test]
    fn effect_origin_template_extracts_nested_aura_donor_uniquely() {
        let granted = json!({
            "effects": {
                "items": [{
                    "effects": [
                        {"__effectOrigin": {"templateId": "SFD·065/221"}},
                        {"__effectOrigin": {"templateId": "SFD·065/221"}}
                    ]
                }]
            }
        });
        assert_eq!(effect_origin_template(&granted), Some("SFD·065/221"));
        let mixed = json!({
            "effects": [
                {"__effectOrigin": {"templateId": "SFD·065/221"}},
                {"__effectOrigin": {"templateId": "SFD·062/221"}}
            ]
        });
        assert_eq!(effect_origin_template(&mixed), None);
    }
}
