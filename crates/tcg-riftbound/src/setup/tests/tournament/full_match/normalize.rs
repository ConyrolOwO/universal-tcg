//! Translate the two engines' private choices into physical, typed comparisons.

use serde_json::{Value, json};
use tcg_core::{ZoneId, observation::CandidateAction, random::RngSource};

use crate::{
    duel::{
        ADD_COUNTER_ENERGY, CHOOSE_DRAW, CHOOSE_SHOW_OFF, CHOOSE_SHOW_OFF_SECONDARY, CHOOSE_TOKEN,
        CONTINUE_DEPLOYMENT_PAYMENT, DECLINE_COUNTER_ENERGY, DESTROY_TRIGGER_FEE,
        DISCARD_TRIGGER_FEE, DuelObservation, INSPECT_DECK_CARD, InstructedUnitStep,
        ORDER_SHOWN_DECK_CARD, PAY_COUNTER_ENERGY, PAY_OPTIONAL_SPELL_COST, PAY_TRIGGER_FEE,
        PERFORM_OPTIONAL_MOVE, PriorityPrompt, RECYCLE_SHOWN_DECK_CARD, RiftboundSession,
        SELECT_INSTRUCTED_SPELL, SELECT_INSTRUCTED_UNIT, SELECT_INSTRUCTED_UNIT_DESTINATION,
        SKIP_OPTIONAL_MOVE, SKIP_OPTIONAL_SPELL_COST, SKIP_SHOW_OFF, SKIP_TRIGGER_FEE,
        SessionPhase, SessionRequest, ShowOffStep, ZoneTriggerStep,
    },
    legend_resources::LEGEND_RESOURCE_ACTION,
    predict::PredictActionKind,
    spells::{
        CONTINUE_SPELL_PAYMENT, ChainSpellStage, SELECT_ORDERED_DESTINATION, SKIP_ORDERED_TARGET,
        SPELL_REPEAT_PAY_ACTION, SPELL_REPEAT_SKIP_ACTION,
    },
    triggers::{
        target_ballot::{TriggerActionKind, TriggerTargetStage},
        zone_ballot::{
            deflect::{DECLINE_LOCAL_DEFLECT, PAY_LOCAL_DEFLECT},
            return_choice::{DECLINE_LOCAL_RETURN, RETURN_LOCAL_UNIT},
        },
    },
};

use super::object;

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
            P::DeploymentObject { .. } => "unit_play_cost",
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
    candidate: &CandidateAction,
) -> Option<Value> {
    let window = native_window(request.phase, view.candidates()?)?;
    let kind = candidate.kind;
    let subject = || object(session, request.actor, candidate.subject?);
    let physical = || subject().map(|(entity, card)| json!([u32::from(entity.entity.0) + 1, card]));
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

    Some(match window {
        "move_units" if kind == MOVE_UNIT => json!(["move_unit", physical()?]),
        "buff_play_cost" => json!(["choose_buff", physical()?]),
        "combat_assignment" => json!(["assign_damage", physical()?, candidate.aux]),
        "combat_overflow_target" => json!(["assign_damage", physical()?]),
        "combat_overflow_amount" => json!(["assign_damage", candidate.aux]),
        "counter_spell_target" if kind != SELECT_ORDERED_DESTINATION => {
            json!(["choose_spell", candidate.aux, card()?])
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
        "choose_controlled_unit_to_kill" => json!(["kill_controlled_unit", physical()?]),
        "deck_prefix_choice" if kind == INSPECT_DECK_CARD => {
            json!(["draw_selected", physical()?, position()?])
        }
        "declare_battlefield" => json!(["choose_battlefield", zone()?, card()?]),
        "declare_move_destination" => json!(["choose_move_destination", zone()?]),
        "declare_targets" if kind == SKIP_ORDERED_TARGET => json!(["skip_optional_target"]),
        "declare_targets" => json!(["choose_target", physical()?]),
        "deceiver_trigger_discard" if kind == SKIP_TRIGGER_FEE => json!(["decline_deceiver"]),
        "deceiver_trigger_discard" => json!(["discard_for_deceiver", physical()?]),
        "trigger_discard_cost" => json!(["choose_trigger_discard_cost", physical()?]),
        "trigger_discard" => json!(["discard", physical()?]),
        "trigger_kill_cost" => json!(["choose_kill_cost", physical()?]),
        "hand_reveal_choice" => json!(["choose_revealed_card", physical()?]),
        "instructed_play_card"
            if matches!(kind, SELECT_INSTRUCTED_UNIT | SELECT_INSTRUCTED_SPELL) =>
        {
            json!(["choose_instructed_card", physical()?])
        }
        "instructed_play_destination" if kind == SELECT_INSTRUCTED_UNIT_DESTINATION => {
            json!(["choose_instructed_destination", zone()?, physical()?])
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
        "trigger_order" if kind == ORDER_TRIGGER => json!(["place_trigger", card()?]),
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
        "unit_play_cost" => json!(["choose_cost_unit", physical()?]),
        "battlefield_unit_action" => match kind {
            RETURN_LOCAL_UNIT => json!(["return_unit", zone()?, card()?]),
            DECLINE_LOCAL_RETURN => json!(["decline_return_unit", zone()?]),
            _ => return None,
        },
        _ => return None,
    })
}

pub(super) fn legacy(window: &str, option: &Value) -> Option<Value> {
    let public = option.get("public")?;
    let value = option.get("value")?;
    let action = public.get("action").and_then(Value::as_str).unwrap_or("");
    let card = || public.get("card_id").and_then(Value::as_str);
    let physical = |id: &Value| Some(json!([id.as_u64()?, card()?]));
    let object = || physical(value);

    Some(match (window, action) {
        ("move_units", "") => json!(["move_unit", object()?]),
        ("trigger_discard", "") => json!(["discard", object()?]),
        ("combat_assignment", "assign_damage") => {
            json!([action, physical(value.get(0)?)?, value.get(1)?])
        }
        ("combat_overflow_target", "assign_damage") => json!([action, object()?]),
        ("combat_overflow_amount", "assign_damage") => json!([action, value.as_u64()?]),
        ("counter_spell_target", "choose_spell") => {
            json!([action, public.get("item_id")?, card()?])
        }
        ("chain_counter_item_target", "choose_chain_item") => {
            json!([action, public.get("item_id")?, card()?])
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
        ("declare_battlefield", "choose_battlefield") => json!([action, value.as_str()?, card()?]),
        ("declare_move_destination", "choose_move_destination") => json!([action, value.as_str()?]),
        ("instructed_play_destination", "choose_instructed_destination") => {
            json!([action, value.get("destination")?, value.get("card")?])
        }
        ("optional_play_cost", "pay_optional_cost") => {
            json!([action, public.get("energy")?, public.get("power")?])
        }
        ("trigger_order", "place_trigger") => json!([action, card()?]),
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
            | "play_hand_unit"
            | "discard_for_deceiver"
            | "choose_trigger_discard_cost"
            | "choose_kill_cost"
            | "choose_revealed_card"
            | "choose_instructed_card"
            | "choose_trash_spell"
            | "keep_on_top"
            | "choose_recycle_card"
            | "choose_show_off"
            | "choose_show_off_rune"
            | "choose_cost_unit",
        ) => json!([action, object()?]),
        ("predict_recycle", "recycle") => json!([action, object()?]),
        (
            _,
            "continue_payment"
            | "decline_deceiver"
            | "decline_prefix_draw"
            | "decline_move_ability"
            | "finish_targets"
            | "skip_location"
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
