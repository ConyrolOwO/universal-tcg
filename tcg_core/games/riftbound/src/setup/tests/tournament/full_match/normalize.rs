//! Translate the two engines' private choices into physical, typed comparisons.

use serde_json::{Value, json};
use tcg_core::{ZoneId, choice::ChoiceSchema, observation::CandidateAction, random::RngSource};
use tcg_ir::{trigger_spec::read_trigger_spec, vm::VmValue};

use crate::{
    deployment::DEPLOYMENT_OBJECT_COST_ACTION,
    duel::{
        ADD_COUNTER_ENERGY, CHOOSE_DRAW, CHOOSE_SHOW_OFF, CHOOSE_SHOW_OFF_SECONDARY, CHOOSE_TOKEN,
        CONTINUE_DEPLOYMENT_PAYMENT, DECLINE_COUNTER_ENERGY, DESTROY_TRIGGER_FEE,
        DISCARD_TRIGGER_FEE, DuelObservation, INSPECT_DECK_CARD, InstructedUnitStep,
        ORDER_SHOWN_DECK_CARD, PAY_COUNTER_ENERGY, PAY_OPTIONAL_SPELL_COST, PAY_TRIGGER_FEE,
        PERFORM_OPTIONAL_MOVE, PriorityPrompt, RECYCLE_SHOWN_DECK_CARD, REMOVE_BUFF_TRIGGER_FEE,
        RiftboundSession, SELECT_ACTIVATION_EXHAUST_COST, SELECT_ACTIVATION_TARGET,
        SELECT_INSTRUCTED_SPELL, SELECT_INSTRUCTED_UNIT, SELECT_INSTRUCTED_UNIT_DESTINATION,
        SKIP_OPTIONAL_MOVE, SKIP_OPTIONAL_SPELL_COST, SKIP_SHOW_OFF, SKIP_TRIGGER_FEE,
        SessionPhase, SessionRequest, ShowOffStep, ZoneTriggerStep,
    },
    legend_resources::LEGEND_RESOURCE_ACTION,
    predict::PredictActionKind,
    spells::{
        CONTINUE_SPELL_PAYMENT, ChainSpellStage, SELECT_CHAIN_SPELL, SELECT_ORDERED_DESTINATION,
        SKIP_ORDERED_TARGET, SPELL_OBJECT_COST_ACTION, SPELL_REPEAT_PAY_ACTION,
        SPELL_REPEAT_SKIP_ACTION, SpellObjectAction,
    },
    triggers::{
        target_ballot::{TriggerActionKind, TriggerTargetStage},
        zone_ballot::{
            deflect::{DECLINE_LOCAL_DEFLECT, PAY_LOCAL_DEFLECT},
            return_choice::{DECLINE_LOCAL_RETURN, RETURN_LOCAL_UNIT},
        },
    },
};

use super::{TokenIdentities, object};

const MOVE_UNIT: u16 = 0x340;
const ORDER_TRIGGER: u16 = 0x341;
const ACCEPT_TRIGGER: u16 = 0x342;
const DECLINE_TRIGGER: u16 = 0x343;
const COMBAT_ALLOCATE: u16 = 0x346;
const COMBAT_OVERFLOW_TARGET: u16 = 0x347;
const COMBAT_OVERFLOW_AMOUNT: u16 = 0x348;
const PAY_OPTIONAL_DEPLOYMENT: u16 = 0x349;
const SKIP_OPTIONAL_DEPLOYMENT: u16 = 0x34a;
const SELECT_DEATH_REPLACEMENT: u16 = 0x34b;

/// Unknown semantics remain a diagnostic; an option's ordinal never serves as identity.
pub(super) fn native_window(
    phase: SessionPhase,
    candidates: &[CandidateAction],
) -> Option<&'static str> {
    use PriorityPrompt as P;
    let first = candidates.first().map(|action| action.kind);
    Some(match phase {
        SessionPhase::Move => "move_units",
        SessionPhase::TriggerOrder => "trigger_order",
        SessionPhase::TriggerOptional => "optional_trigger",
        SessionPhase::Combat => match first? {
            COMBAT_ALLOCATE => "combat_assignment",
            COMBAT_OVERFLOW_TARGET => "combat_overflow_target",
            COMBAT_OVERFLOW_AMOUNT => "combat_overflow_amount",
            _ => return None,
        },
        SessionPhase::Effect => return None,
        SessionPhase::Priority(prompt) => match prompt {
            P::SpellBuff { .. } => "buff_play_cost",
            P::TokenProducer { paying: false, .. } => "token_producer_mode",
            P::SpellZoneFirst {
                selected_zone: None,
                ..
            } => "declare_battlefield",
            P::CounterEnergy { .. } => "counter_unless_energy",
            P::ChainSpell {
                stage: ChainSpellStage::Repeat,
                ..
            } => "repeat_cost",
            P::ChainSpell {
                stage: ChainSpellStage::Target { .. },
                ..
            } => "counter_spell_target",
            P::ChainSpell {
                stage: ChainSpellStage::PrecedingTarget,
                ..
            } => "declare_targets",
            P::ShowOff {
                step: ShowOffStep::Donor,
                ..
            } => "show_off",
            P::ShowOff {
                step: ShowOffStep::Secondary,
                ..
            } => "show_off_runes",
            P::ShownPrediction { .. } if first == Some(RECYCLE_SHOWN_DECK_CARD) => {
                "predict_recycle"
            }
            P::ShownPrediction { .. } if first == Some(ORDER_SHOWN_DECK_CARD) => "predict_order",
            P::OptionalZoneMove { .. } => "resolve_optional_move",
            P::DeploymentResources { .. } | P::SpellResources { .. } => "resource_payment",
            P::DeploymentPayment { .. } | P::OptionalSpellCost { .. } => "optional_play_cost",
            P::DeploymentObject { .. } | P::SpellObject { .. } => "unit_play_cost",
            P::EquipmentHost { .. } if first == Some(SELECT_ACTIVATION_TARGET) => {
                "activation_target"
            }
            P::EquipmentCost { .. } if first == Some(SELECT_ACTIVATION_EXHAUST_COST) => {
                "activation_object_cost"
            }
            P::SpellTarget { .. }
            | P::SpellTargetRepair { .. }
            | P::SpellZoneFirst {
                selected_zone: Some(_),
                ..
            }
            | P::SpellRepeatTarget { .. }
            | P::InstructedSpellTarget { .. }
            | P::ReadyRunes { .. }
            | P::ShowOff {
                step: ShowOffStep::Target,
                ..
            } => "declare_targets",
            P::SpellOpponent { .. } | P::TriggerOpponent { .. } => "player_effect_target",
            P::RevealedHand { .. } => "hand_reveal_choice",
            P::HandSelection { .. } => "trigger_discard",
            P::TriggerTarget(target) => match target.stage {
                TriggerTargetStage::Optional => "optional_trigger",
                TriggerTargetStage::Target => "declare_targets",
                TriggerTargetStage::Deflect => "pay_deflect",
            },
            P::TriggerZone(zone) => match zone.step {
                ZoneTriggerStep::Field => "declare_battlefield",
                ZoneTriggerStep::Unit => "declare_targets",
                ZoneTriggerStep::Deflect => "pay_deflect",
                ZoneTriggerStep::Return => "battlefield_unit_action",
            },
            P::TriggerFee { .. }
                if matches!(first, Some(LEGEND_RESOURCE_ACTION | CONTINUE_SPELL_PAYMENT)) =>
            {
                "resource_payment"
            }
            P::TriggerFee { .. } => "trigger_fee",
            P::TriggerObjectFee { .. }
                if first == Some(DISCARD_TRIGGER_FEE)
                    && candidates
                        .iter()
                        .any(|action| action.kind == SKIP_TRIGGER_FEE) =>
            {
                "deceiver_trigger_discard"
            }
            P::TriggerObjectFee { .. } if first == Some(DISCARD_TRIGGER_FEE) => {
                "trigger_discard_cost"
            }
            P::TriggerObjectFee { .. } if first == Some(DESTROY_TRIGGER_FEE) => "trigger_kill_cost",
            P::TriggerObjectFee { .. } if first == Some(REMOVE_BUFF_TRIGGER_FEE) => {
                "buff_trigger_fee"
            }
            P::InstructedUnit {
                step: InstructedUnitStep::Card,
                ..
            } => "instructed_play_card",
            P::InstructedUnit {
                step: InstructedUnitStep::Destination,
                ..
            }
            | P::TokenDestination { .. } => "instructed_play_destination",
            P::InstructedSpellPlay { .. } => "instructed_play_card",
            P::ControlledUnit { .. } => "choose_controlled_unit_to_kill",
            P::RuneRecycle { .. } => "recycle_required_cards",
            P::OrderedStrike { .. } if first == Some(SELECT_ORDERED_DESTINATION) => {
                "declare_move_destination"
            }
            P::OrderedStrike { .. } => "declare_targets",
            P::SpellRepeat { .. } => "repeat_cost",
            P::DeathReplacement { .. }
            | P::TriggerCostReplacement { .. }
            | P::CombatDeathReplacement { .. }
            | P::SpellCostReplacement { .. }
            | P::DeploymentCostReplacement { .. }
                if candidates.iter().any(|action| action.aux == 5) =>
            {
                "the_boss_replacement_choice"
            }
            P::DeckInspection { .. } => "deck_prefix_choice",
            P::Predict { .. } => "trigger_predict",
            _ => return None,
        },
    })
}

pub(super) fn native<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
    zones: &[(String, ZoneId)],
    view: &DuelObservation<'_>,
    index: usize,
    candidate: &CandidateAction,
    tokens: &TokenIdentities,
) -> Option<Value> {
    let window = native_window(request.phase, view.candidates()?)?;
    let kind = candidate.kind;
    let subject = || object(session, request.actor, candidate.subject?);
    let physical = || {
        subject()
            .map(|(entity, card)| json!([tokens.physical(session.duel().world(), entity), card]))
    };
    let card = || subject().map(|(_, card)| card);
    let zone = || {
        zones
            .iter()
            .find(|(_, zone)| u16::from(zone.0) == candidate.aux)
            .map(|(name, _)| name)
    };
    let position = || {
        session
            .duel()
            .world()
            .locate(subject()?.0.entity)
            .map(|location| location.slot)
    };
    let seat = || ["A", "B"].get(usize::from(candidate.aux));
    let from_hand = || {
        let duel = session.duel();
        let origin = duel.world().locate(subject()?.0.entity)?.zone;
        Some(
            duel.zones()
                .owned(request.actor, crate::setup::SeatZone::Hand)
                == Some(origin),
        )
    };

    Some(match window {
        "move_units" if kind == MOVE_UNIT => json!(["move_unit", physical()?]),
        "buff_play_cost" => json!(["choose_buff", physical()?]),
        "combat_assignment" => json!(["assign_damage", physical()?, candidate.aux]),
        "combat_overflow_target" => json!(["assign_damage", physical()?]),
        "combat_overflow_amount" => json!(["assign_damage", candidate.aux]),
        "counter_spell_target" if kind == SELECT_CHAIN_SPELL => {
            json!(["choose_spell", physical()?])
        }
        "counter_unless_energy" => match kind {
            PAY_COUNTER_ENERGY => json!(["pay_counter_energy", candidate.cost_ref]),
            DECLINE_COUNTER_ENERGY => json!(["decline_counter_energy", candidate.cost_ref]),
            ADD_COUNTER_ENERGY => json!(["activate_resource", physical()?]),
            _ => return None,
        },
        "resource_payment" => match kind {
            CONTINUE_DEPLOYMENT_PAYMENT | CONTINUE_SPELL_PAYMENT => json!(["continue_payment"]),
            LEGEND_RESOURCE_ACTION => json!(["activate_resource", physical()?]),
            _ => return None,
        },
        "activation_target" if kind == SELECT_ACTIVATION_TARGET => {
            json!(["choose_target", physical()?, candidate.cost_ref])
        }
        "activation_object_cost" if kind == SELECT_ACTIVATION_EXHAUST_COST => {
            json!(["choose_exhaust_cost", physical()?])
        }
        "choose_controlled_unit_to_kill" => json!(["kill_controlled_unit", physical()?]),
        "deck_prefix_choice" if kind == INSPECT_DECK_CARD => {
            json!(["draw_selected", physical()?, position()?])
        }
        "declare_battlefield" => json!(["choose_battlefield", zone()?, card()?]),
        "declare_move_destination" => json!(["choose_move_destination", zone()?]),
        "declare_targets" if kind == SKIP_ORDERED_TARGET => json!(["skip_optional_target"]),
        "declare_targets" if kind == TriggerActionKind::Decline as u16 => {
            if session.duel().has_per_location_trigger_targets() {
                json!(["skip_location", zone()?])
            } else {
                json!(["decline_move_ability"])
            }
        }
        "declare_targets" => json!(["choose_target", physical()?]),
        "deceiver_trigger_discard" if kind == SKIP_TRIGGER_FEE => json!(["decline_deceiver"]),
        "deceiver_trigger_discard" => json!(["discard_for_deceiver", physical()?]),
        "trigger_discard_cost" => json!(["choose_trigger_discard_cost", physical()?]),
        "trigger_discard" => json!(["discard", physical()?]),
        "trigger_kill_cost" => json!(["choose_kill_cost", physical()?]),
        "buff_trigger_fee" if kind == REMOVE_BUFF_TRIGGER_FEE => json!(["spend_buff", physical()?]),
        "buff_trigger_fee" if kind == SKIP_TRIGGER_FEE => json!(["skip_buff_fee"]),
        "hand_reveal_choice" => json!(["choose_revealed_card", physical()?]),
        "instructed_play_card" if kind == SELECT_INSTRUCTED_UNIT && from_hand()? => {
            json!(["choose_instructed_card", physical()?, candidate.cost_ref])
        }
        "instructed_play_card"
            if matches!(kind, SELECT_INSTRUCTED_UNIT | SELECT_INSTRUCTED_SPELL) =>
        {
            json!(["choose_instructed_card", physical()?])
        }
        "instructed_play_destination" if kind == SELECT_INSTRUCTED_UNIT_DESTINATION => {
            let acceleration =
                crate::deployment::DeploymentAcceleration::from_flags(candidate.flags)?;
            json!([
                "choose_instructed_destination",
                zone()?,
                physical()?,
                acceleration.elected(),
                acceleration.rebated_price()
            ])
        }
        "optional_play_cost" => match kind {
            PAY_OPTIONAL_DEPLOYMENT => json!(["pay_optional_cost", 0, candidate.aux]),
            PAY_OPTIONAL_SPELL_COST => {
                json!(["pay_optional_cost", candidate.aux, candidate.cost_ref])
            }
            SKIP_OPTIONAL_DEPLOYMENT | SKIP_OPTIONAL_SPELL_COST => json!(["skip_optional_cost"]),
            _ => return None,
        },
        "optional_trigger" => match kind {
            ACCEPT_TRIGGER => json!(["accept_trigger"]),
            DECLINE_TRIGGER => json!(["decline_trigger"]),
            n if n == TriggerActionKind::Accept as u16 => json!(["accept_trigger"]),
            n if n == TriggerActionKind::Decline as u16 => json!(["decline_trigger"]),
            _ => return None,
        },
        "trigger_order" if kind == ORDER_TRIGGER => {
            // The choice refers to a captured trigger even after its donor leaves play.
            let duel = session.duel();
            let trigger = duel.trigger_placement_options().nth(index)?;
            let capture = duel.pending_triggers().get(trigger)?;
            let pack = duel.pack();
            let event = pack.schema.symbols.iter().find_map(|symbol| {
                let kind = pack.strings.get(symbol.kind.to_native() as usize)?;
                let event = pack.strings.get(symbol.name.to_native() as usize)?;
                (kind.as_str() == "event" && symbol.id.to_native() == u32::from(capture.event.0))
                    .then(|| event.as_str())
            })?;
            let event = match event {
                _ if capture.hunt().is_some() => "hunt",
                "beginning_phase_start" => {
                    let spec =
                        read_trigger_spec(pack, capture.donor_definition, capture.slot).ok()??;
                    if spec
                        .keyword
                        .is_some_and(|keyword| keyword.name == "Temporary")
                    {
                        "temporary"
                    } else {
                        "beginning_step"
                    }
                }
                "battlefield_conquer" | "local_battlefield_conquer" => "conquer",
                "battlefield_hold" | "local_battlefield_hold" => "hold",
                "completed_play" | "completed_play_before_observers" => "play_card",
                "combat_role_alone" => {
                    let attacker = duel.turn().priority().showdown()?.attacker;
                    if capture.origin.actor == attacker {
                        "attack"
                    } else {
                        "defend"
                    }
                }
                event => event,
            };
            let physical =
                tokens.captured_physical(duel.world(), capture.donor, capture.donor_definition);
            let definition = super::card_id(pack, capture.donor_definition);
            let mut normalized = vec![
                json!("place_trigger"),
                json!([physical, definition]),
                json!(event),
            ];
            if event == "target_declared" {
                let subject = capture
                    .captures
                    .iter()
                    .find_map(|value| match value {
                        VmValue::Entity(subject) => Some(*subject),
                        _ => None,
                    })
                    .unwrap_or(capture.donor);
                normalized.push(json!(tokens.physical(duel.world(), subject)));
            }
            if event == "unit_dies" && capture.total > 1 {
                normalized.push(json!([capture.ordinal, capture.total]));
            }
            if matches!(event, "hold" | "conquer")
                && crate::has_type(
                    pack.cards.get(capture.donor_definition.0 as usize)?,
                    crate::pack_symbol(pack, "card_type", "legend")?,
                )
            {
                let site = capture.scoring_site()?;
                let name = zones
                    .iter()
                    .find_map(|(name, id)| (*id == site).then_some(name))?;
                normalized.push(json!(name));
            }
            json!(normalized)
        }
        "pay_deflect" => match kind {
            PAY_LOCAL_DEFLECT => json!(["pay_deflect", candidate.cost_ref]),
            DECLINE_LOCAL_DEFLECT => json!(["decline_deflect", candidate.cost_ref]),
            _ => return None,
        },
        "player_effect_target" => json!(["choose_effect_player", seat()?]),
        "predict_order" => json!(["keep_on_top", physical()?]),
        "predict_recycle" => json!(["recycle", physical()?]),
        "trigger_predict" => match kind {
            n if n == PredictActionKind::Keep as u16 => json!(["keep"]),
            n if n == PredictActionKind::Recycle as u16 => json!(["recycle"]),
            _ => return None,
        },
        "recycle_required_cards" => json!(["choose_recycle_card", physical()?]),
        "repeat_cost" => match kind {
            SPELL_REPEAT_PAY_ACTION => json!(["pay_repeat"]),
            SPELL_REPEAT_SKIP_ACTION => json!(["skip_repeat"]),
            _ => return None,
        },
        "resolve_optional_move" => match kind {
            PERFORM_OPTIONAL_MOVE => json!(["perform_move", zone()?]),
            SKIP_OPTIONAL_MOVE => json!(["skip_move", zone()?]),
            _ => return None,
        },
        "show_off" => match kind {
            CHOOSE_SHOW_OFF => json!(["choose_show_off", physical()?]),
            SKIP_SHOW_OFF => json!(["skip_show_off"]),
            _ => return None,
        },
        "show_off_runes" if kind == CHOOSE_SHOW_OFF_SECONDARY => {
            json!(["choose_show_off_rune", physical()?])
        }
        "the_boss_replacement_choice" if kind == SELECT_DEATH_REPLACEMENT => match candidate.aux {
            4 => json!(["pay_death_replacement", card()?, 1]),
            5 => json!(["decline_death_replacement", card()?]),
            _ => return None,
        },
        "token_producer_mode" => match kind {
            CHOOSE_TOKEN => json!(["choose_token_producer_mode", "gold"]),
            CHOOSE_DRAW => json!(["choose_token_producer_mode", "draw"]),
            _ => return None,
        },
        "trigger_fee" => match kind {
            PAY_TRIGGER_FEE => json!(["pay_trigger_fee"]),
            SKIP_TRIGGER_FEE => json!(["skip_trigger_fee"]),
            _ => return None,
        },
        "unit_play_cost"
            if matches!(
                kind,
                DEPLOYMENT_OBJECT_COST_ACTION | SPELL_OBJECT_COST_ACTION
            ) =>
        {
            let operation = match candidate.aux {
                action if action == SpellObjectAction::Destroy as u16 => "kill",
                action if action == SpellObjectAction::Exhaust as u16 => "exhaust",
                _ => return None,
            };
            json!(["choose_cost_unit", operation, physical()?])
        }
        "battlefield_unit_action" => match kind {
            RETURN_LOCAL_UNIT => json!(["return_unit", zone()?, card()?]),
            DECLINE_LOCAL_RETURN => json!(["decline_return_unit", zone()?]),
            _ => return None,
        },
        _ => return None,
    })
}

pub(super) fn legacy_window(window: &str) -> &str {
    match window {
        "quick_draw_target"
        | "kennen_trash_spell"
        | "elder_dragon_location_target"
        | "chain_counter_unit_target" => "declare_targets",
        "chain_counter_item_target" => "counter_spell_target",
        "choose_death_hand_unit" => "instructed_play_card",
        _ => window,
    }
}

/// Translate an unpaid native target set into the frozen protocol's incremental ballot.
pub(super) fn free_target_steps(
    phase: SessionPhase,
    schema: Option<ChoiceSchema>,
    candidates: &[CandidateAction],
    frame: &Value,
    selected: &[u16],
) -> Option<Vec<u16>> {
    let Some(ChoiceSchema::Set { min: 0, max }) = schema else {
        return None;
    };
    if max == 0
        || !matches!(
            phase,
            SessionPhase::Priority(PriorityPrompt::TriggerTarget(_))
        )
        || frame["window"] != "declare_targets"
        || frame["schema"] != json!(["option", 1, 1])
        || candidates.iter().any(|candidate| {
            candidate.kind != TriggerActionKind::Target as u16
                || candidate.cost_ref != 0
                || candidate.subject.is_none()
        })
    {
        return None;
    }
    let mut finishes = 0;
    for option in frame["options"].as_array()? {
        let public = option.get("public")?;
        match public.get("action")?.as_str()? {
            "choose_target" if public["deflect"] == 0 && public["payable"] == true => {}
            "finish_targets"
                if public["deflect"] == 0
                    && public["count"] == selected.len()
                    && option["value"].is_null() =>
            {
                finishes += 1;
            }
            _ => return None,
        }
    }
    if finishes != 1 || selected.len() > usize::from(max) {
        return None;
    }
    if selected.len() == usize::from(max) {
        return Some(Vec::new());
    }
    let count = u16::try_from(candidates.len()).ok()?;
    Some(
        (0..count)
            .filter(|index| !selected.contains(index))
            .collect(),
    )
}

pub(super) fn legacy(window: &str, option: &Value, frame: &Value) -> Option<Value> {
    let public = option.get("public")?;
    let value = option.get("value")?;
    let action = public.get("action").and_then(Value::as_str).unwrap_or("");
    let card = || public.get("card_id").and_then(Value::as_str);
    let physical = |id: &Value| Some(json!([id.as_u64()?, card()?]));
    let object = || physical(value);

    Some(match (window, action) {
        ("move_units", "") => json!(["move_unit", object()?]),
        ("activation_target", "choose_target") => {
            json!([action, object()?, public.get("deflect")?])
        }
        ("activation_object_cost", "choose_exhaust_cost") => json!([action, object()?]),
        ("trigger_discard", "") => json!(["discard", object()?]),
        ("combat_assignment", "assign_damage") => {
            json!([action, physical(value.get(0)?)?, value.get(1)?])
        }
        ("combat_overflow_target", "assign_damage") => json!([action, object()?]),
        ("combat_overflow_amount", "assign_damage") => json!([action, value.as_u64()?]),
        ("counter_spell_target", "choose_spell") if public.get("item_id")? == value => {
            let zone = public.get("zone")?.as_str()?;
            let slot = usize::try_from(public.get("position")?.as_u64()?).ok()?;
            let entity = frame.get("world")?.get(zone)?.get(slot)?;
            json!([action, physical(entity)?])
        }
        ("counter_spell_target", "choose_chain_item")
            if public.get("item_id")? == value && public.get("event")?.is_null() =>
        {
            let zone = format!("{}.chain", public.get("player")?.as_str()?);
            let definition = card()?;
            let mut entities = frame["world"][zone].as_array()?.iter().filter(|value| {
                value
                    .as_u64()
                    .is_some_and(|entity| frame["objects"][entity.to_string()][0] == definition)
            });
            let entity = entities.next()?;
            if entities.next().is_some() {
                return None;
            }
            json!(["choose_spell", physical(entity)?])
        }
        ("counter_unless_energy", "pay_counter_energy" | "decline_counter_energy") => {
            json!([action, public.get("energy")?])
        }
        ("resource_payment" | "counter_unless_energy", "activate_resource") => {
            json!([action, physical(value.get("card")?)?])
        }
        ("deck_prefix_choice", "draw_selected") => {
            json!([action, object()?, public.get("position")?])
        }
        ("declare_targets", "choose_trash_spell") => json!(["choose_target", object()?]),
        ("declare_targets", "skip_location") => json!([action, public.get("location")?]),
        ("declare_targets", "finish_targets") => {
            json!([action, public.get("count")?, public.get("deflect")?])
        }
        ("declare_battlefield", "choose_battlefield") => {
            let zone = value.as_str()?;
            let definition = if let Some(definition) = card() {
                definition
            } else {
                let index = zone.strip_prefix("battlefield.")?.parse::<usize>().ok()?;
                let entity = frame["world"]["battlefields"].get(index.checked_sub(1)?)?;
                let object = frame["objects"].get(entity.as_u64()?.to_string())?;
                object.get(0)?.as_str()?
            };
            json!([action, zone, definition])
        }
        ("declare_move_destination", "choose_move_destination") => json!([action, value.as_str()?]),
        ("instructed_play_destination", "choose_instructed_destination") => {
            let entity = value.get("card")?.as_u64()?;
            let object = frame.get("objects")?.get(entity.to_string())?;
            let definition = object.get(0)?.as_str()?;
            let acceleration = value["accelerate"].as_bool().unwrap_or(false);
            let rebate = value
                .get("accelerate_quote")
                .and_then(|price| Some([price["energy"].as_u64()?, price["power"].as_u64()?]));
            json!([
                action,
                value.get("destination")?,
                [entity, definition],
                acceleration,
                rebate
            ])
        }
        ("instructed_play_card", "play_hand_unit") => {
            json!(["choose_instructed_card", object()?, public.get("power")?])
        }
        ("optional_play_cost", "pay_optional_cost") => {
            json!([action, public.get("energy")?, public.get("power")?])
        }
        ("trigger_order", "place_trigger") => {
            let event = public.get("event")?;
            let mut normalized = vec![
                json!(action),
                physical(option.get("trigger_source")?)?,
                event.clone(),
            ];
            if event == "target_declared" {
                normalized.push(option.get("trigger_subject")?.clone());
            }
            if event == "unit_dies"
                && public["deathknell_total"]
                    .as_u64()
                    .is_some_and(|total| total > 1)
            {
                normalized.push(json!([
                    public.get("deathknell_instance")?,
                    public.get("deathknell_total")?
                ]));
            }
            if (event == "hold" || event == "conquer")
                && let Some(battlefield) = public.get("battlefield")
            {
                normalized.push(battlefield.clone());
            }
            json!(normalized)
        }
        ("unit_play_cost", "choose_cost_unit") => {
            json!([action, public.get("operation")?, object()?])
        }
        ("pay_deflect", "pay_deflect" | "decline_deflect") => json!([action, public.get("power")?]),
        ("player_effect_target", "choose_effect_player") => json!([action, value.as_str()?]),
        ("resolve_optional_move", "perform_move" | "skip_move") => {
            json!([action, public.get("destination")?])
        }
        ("the_boss_replacement_choice", "pay_death_replacement") => {
            json!([action, public.get("source_card_id")?, public.get("power")?])
        }
        ("the_boss_replacement_choice", "decline_death_replacement") => {
            json!([action, public.get("source_card_id")?])
        }
        ("token_producer_mode", "choose_token_producer_mode") => json!([action, value.as_str()?]),
        ("battlefield_unit_action", "return_unit") => {
            json!([action, public.get("battlefield")?, card()?])
        }
        ("battlefield_unit_action", "decline_return_unit") => {
            json!([action, public.get("battlefield")?])
        }
        (
            _,
            "choose_target"
            | "choose_buff"
            | "kill_controlled_unit"
            | "discard_for_deceiver"
            | "choose_trigger_discard_cost"
            | "choose_kill_cost"
            | "choose_revealed_card"
            | "choose_instructed_card"
            | "choose_trash_spell"
            | "keep_on_top"
            | "choose_recycle_card"
            | "choose_show_off"
            | "choose_show_off_rune",
        ) => json!([action, object()?]),
        ("predict_recycle", "recycle") => json!([action, object()?]),
        ("buff_trigger_fee", "spend_buff") => json!([action, object()?]),
        ("buff_trigger_fee", "skip_buff_fee") => json!([action]),
        (
            _,
            "continue_payment"
            | "decline_deceiver"
            | "decline_prefix_draw"
            | "decline_move_ability"
            | "skip_optional_target"
            | "skip_optional_cost"
            | "accept_trigger"
            | "decline_trigger"
            | "keep"
            | "pay_repeat"
            | "skip_repeat"
            | "skip_show_off"
            | "pay_trigger_fee"
            | "skip_trigger_fee",
        )
        | ("trigger_predict", "recycle") => json!([action]),
        _ => return None,
    })
}
