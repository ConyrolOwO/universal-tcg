use tcg_core::{EntityRef, SeatId, choice::ChoiceSchema, random::RngSource};

use crate::{
    duel::{DuelObservation, InformationEvent, PriorityPrompt},
    hidden::{HiddenBack, HiddenBackHandle},
    predict::PredictEventKind,
    spells::ChainSpellStage,
};

use super::{
    super::{RiftboundSession, SessionPhase, SessionRequest, choices::prompt_identity},
    CheckpointError, Result,
    codec::Writer,
};

/// Canonical bytes for the authorized seat view and its ordered candidates.
/// This contains only seat-visible state. Trusted world state has its own codec.
pub fn observation_bytes<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    seat: SeatId,
) -> Result<Vec<u8>> {
    let view = session
        .observe(seat)
        .ok_or(CheckpointError::Format("observer seat"))?;
    let mut out = Writer::default();
    out.seat(Some(seat));
    out.seat(Some(view.active));
    out.seat(view.priority);
    out.u8(view.phase as u8);
    out.u32(view.turn);
    for score in view.points {
        out.u32(score);
    }
    let zones: Vec<_> = view
        .board
        .zones
        .iter()
        .filter_map(|zone| Some((zone, view.zone_total(zone.zone)?, view.cards_in(zone.zone)?)))
        .collect();
    out.list(&zones, |out, (zone, total, cards)| {
        out.u8(zone.zone.0);
        out.u8(zone.kind);
        out.seat(zone.owner);
        out.u16(*total);
        out.list(cards, |out, card| {
            out.u32(card.handle.get());
            out.u32(card.definition.0);
            out.u8(card.anchor.zone.0);
            out.u16(card.anchor.slot.unwrap_or(u16::MAX));
            out.seat(Some(card.owner));
            out.seat(Some(card.controller));
            out.u8(card.orientation);
            for word in card.keywords.words() {
                out.u64(word);
            }
            Ok(())
        })
    })?;
    out.u8(u8::from(view.candidates().is_some()));
    if let Some(actions) = view.candidates() {
        out.list(actions, |out, action| {
            out.raw(&action.to_le_bytes());
            out.u8(u8::from(view.priority_cost(action.cost_ref).is_some()));
            if let Some(cost) = view.priority_cost(action.cost_ref) {
                out.u32(cost.energy);
                out.u32(cost.power);
            }
            Ok(())
        })?;
    }
    encode_schema(&mut out, view.choice_schema());
    encode_private_choices(&mut out, &view)?;
    encode_visible_information(&mut out, &view)?;
    encode_request(&mut out, session.request(seat))?;
    Ok(out.finish())
}

fn optional_amount(out: &mut Writer, value: Option<u32>) {
    out.u8(u8::from(value.is_some()));
    if let Some(amount) = value {
        out.u32(amount);
    }
}

fn encode_schema(out: &mut Writer, schema: Option<ChoiceSchema>) {
    match schema {
        None => out.u8(0),
        Some(ChoiceSchema::Option) => out.u8(1),
        Some(ChoiceSchema::Set { min, max }) => {
            out.u8(2);
            out.u16(min);
            out.u16(max);
        }
        Some(ChoiceSchema::Ordered { min, max }) => {
            out.u8(3);
            out.u16(min);
            out.u16(max);
        }
        Some(ChoiceSchema::Allocate {
            budget,
            min_each,
            max_each,
            allow_unused,
        }) => {
            out.u8(4);
            out.i32(budget);
            out.i32(min_each);
            out.i32(max_each);
            out.u8(u8::from(allow_unused));
        }
    }
}

fn visible_handle(view: &DuelObservation<'_>, reference: EntityRef) -> u32 {
    view.board
        .cards
        .iter()
        .find_map(|card| {
            (view.observer.resolve_handle(view.world, card.handle) == Some(reference))
                .then(|| card.handle.get())
        })
        .unwrap_or(0)
}

fn encode_private_choices(out: &mut Writer, view: &DuelObservation<'_>) -> Result<()> {
    optional_amount(out, view.spell_target_deflect_cap());
    optional_amount(out, view.spell_target_repair().map(|(_, max)| max));
    out.u8(u8::from(view.spell_target_budget().is_some()));
    if let Some(budget) = view.spell_target_budget() {
        out.u32(budget.max_total_stat);
        optional_amount(out, budget.max_total_deflect);
    }
    out.list(
        view.deployment_payment()
            .map_or(&[], |(_, options)| options),
        |out, option| {
            out.u8(option.answer as u8);
            optional_amount(out, option.calm);
            Ok(())
        },
    )?;
    out.list(
        view.death_replacement().map_or(&[], |(_, options)| options),
        |out, option| {
            out.u8(option.kind as u8);
            out.u32(visible_handle(view, option.target));
            out.u32(visible_handle(view, option.source));
            out.u32(option.source_card.0);
            Ok(())
        },
    )?;
    out.list(
        view.spell_modal().map_or(&[], |(_, _, names)| names),
        |out, name| out.bytes(name.as_bytes()),
    )?;
    Ok(())
}

fn encode_back(out: &mut Writer, back: HiddenBack) {
    out.seat(Some(back.actor));
    out.u8(back.site.0);
    out.u8(back.private_zone.0);
    match back.handle {
        HiddenBackHandle::Prior(handle) => {
            out.u8(0);
            out.u32(handle.get());
        }
        HiddenBackHandle::Placed(index) => {
            out.u8(1);
            out.u32(index.get());
        }
    }
}

fn encode_visible_information(out: &mut Writer, view: &DuelObservation<'_>) -> Result<()> {
    out.list(&view.hidden_backs().collect::<Vec<_>>(), |out, &back| {
        encode_back(out, back);
        Ok(())
    })?;
    out.list(
        &view.hidden_cards_with_faces().collect::<Vec<_>>(),
        |out, card| {
            encode_back(out, card.back);
            optional_amount(out, card.face.map(|definition| definition.0));
            Ok(())
        },
    )?;
    out.list(&view.known_deck_positions(), |out, position| {
        out.u32(position.handle.get());
        out.u8(position.zone.0);
        out.u16(position.slot);
        Ok(())
    })?;
    out.list(view.declared_chain_players(), |out, &(item, player)| {
        out.u32(item.get());
        out.seat(Some(player));
        Ok(())
    })?;
    out.list(
        &view.declared_chain_fields().collect::<Vec<_>>(),
        |out, &(item, zone)| {
            out.u32(item.get());
            out.u8(zone.0);
            Ok(())
        },
    )?;
    out.list(&view.predict_events().collect::<Vec<_>>(), |out, event| {
        match event.kind {
            PredictEventKind::Looked => out.u8(0),
            PredictEventKind::Resolved(answer) => {
                out.u8(1);
                out.u8(answer as u8);
            }
            PredictEventKind::Recycled => out.u8(2),
        }
        out.seat(Some(event.player));
        out.u8(event.deck.0);
        out.u32(event.definition.0);
        Ok(())
    })?;
    out.list(
        &view.information_events().collect::<Vec<_>>(),
        |out, event| {
            match event {
                InformationEvent::HandRevealed(event) => {
                    out.u8(0);
                    out.u32(event.item.get());
                    out.seat(Some(event.player));
                    out.u8(event.audience.bits());
                    out.list(&event.cards, |out, card| {
                        out.u32(card.0);
                        Ok(())
                    })?;
                }
                InformationEvent::HandRevealEnded(event) => {
                    out.u8(1);
                    out.u32(event.item.get());
                    out.seat(Some(event.player));
                    out.u8(event.audience.bits());
                }
                InformationEvent::FacedownViewingGranted(event) => {
                    out.u8(2);
                    out.seat(Some(event.viewer));
                    out.seat(Some(event.player));
                    out.u32(event.turn);
                }
                InformationEvent::DeckTopRevealed { item, player, card } => {
                    out.u8(3);
                    out.u32(item.get());
                    out.seat(Some(*player));
                    out.u32(card.0);
                }
                InformationEvent::InspectedDeckCardRevealed { item, player, card } => {
                    out.u8(4);
                    out.u32(item.get());
                    out.seat(Some(*player));
                    out.u32(card.0);
                }
            }
            Ok(())
        },
    )
}

fn encode_request(out: &mut Writer, request: Option<SessionRequest>) -> Result<()> {
    out.u8(u8::from(request.is_some()));
    let Some(request) = request else {
        return Ok(());
    };
    out.seat(Some(request.actor));
    out.u32(request.request.get());
    match request.phase {
        SessionPhase::Priority(prompt) => {
            out.u8(0);
            encode_priority(out, prompt)?;
        }
        SessionPhase::Move => out.u8(1),
        SessionPhase::TriggerOrder => out.u8(2),
        SessionPhase::TriggerOptional => out.u8(3),
        SessionPhase::Combat => out.u8(4),
        SessionPhase::Effect => out.u8(5),
    }
    Ok(())
}

fn encode_priority(out: &mut Writer, prompt: PriorityPrompt) -> Result<()> {
    let (actor, request) =
        prompt_identity(&prompt).ok_or(CheckpointError::Format("inactive priority request"))?;
    out.seat(Some(actor));
    out.u32(request.get());
    use PriorityPrompt::*;
    let tag = match prompt {
        Wait(_) => return Err(CheckpointError::Format("inactive priority request")),
        Weaponmaster { .. } => 0,
        DamagePrevention { .. } => 1,
        SpellBuff { .. } => 2,
        TokenProducer { .. } => 3,
        SpellZoneFirst { .. } => 4,
        CounterEnergy { .. } => 5,
        ChainSpell { .. } => 6,
        ShowOff { .. } => 7,
        ShownPrediction { .. } => 8,
        OptionalZoneMove { .. } => 9,
        GrantedAttachment { .. } => 10,
        Choice { .. } => 11,
        DeploymentResources { .. } => 12,
        DeploymentPayment { .. } => 13,
        DeploymentObject { .. } => 14,
        DeploymentCostReplacement { .. } => 15,
        SpellResources { .. } => 16,
        SpellTarget { .. } => 17,
        SpellTargetRepair { .. } => 18,
        SpellModal { .. } => 19,
        SpellOpponent { .. } => 20,
        RevealedHand { .. } => 21,
        HandSelection { .. } => 22,
        SpellObject { .. } => 23,
        SpellCostReplacement { .. } => 24,
        BattlefieldExchangeElection { .. } => 25,
        BattlefieldExchangeRestore { .. } => 26,
        TriggerTarget(_) => 27,
        TriggerOpponent { .. } => 28,
        TriggerZone(_) => 29,
        TriggerFee { .. } => 30,
        TriggerObjectFee { .. } => 31,
        EquipmentDetach { .. } => 32,
        EquipmentHost { .. } => 33,
        EquipmentCost { .. } => 34,
        EmpowerCost { .. } => 35,
        InstructedUnit { .. } => 36,
        InstructedSpellPlay { .. } => 37,
        SplitDamage { .. } => 38,
        ControlledUnit { .. } => 39,
        RuneRecycle { .. } => 40,
        ReadyRunes { .. } => 41,
        InstructedSpellTarget { .. } => 42,
        LinkedReplay { .. } => 43,
        TokenDestination { .. } => 44,
        OrderedStrike { .. } => 45,
        SpellRepeat { .. } => 46,
        OptionalSpellCost { .. } => 47,
        SpellRepeatTarget { .. } => 48,
        DeathReplacement { .. } => 49,
        CombatDeathReplacement { .. } => 50,
        DeckInspection { .. } => 51,
        Predict { .. } => 52,
        TriggerCostReplacement { .. } => 53,
    };
    out.u8(tag);
    match prompt {
        TokenProducer { paying, .. } => out.u8(u8::from(paying)),
        SpellZoneFirst { selected_zone, .. } => {
            out.u8(selected_zone.map_or(u8::MAX, |zone| zone.0))
        }
        ChainSpell { stage, .. } => match stage {
            ChainSpellStage::Repeat => out.u8(0),
            ChainSpellStage::Target { execution } => {
                out.u8(1);
                out.u16(execution);
            }
            ChainSpellStage::PrecedingTarget => out.u8(2),
        },
        ShowOff { step, .. } => out.u8(step as u8),
        GrantedAttachment {
            choosing_equipment, ..
        } => out.u8(u8::from(choosing_equipment)),
        SpellModal { stage, .. } => out.u8(stage as u8),
        TriggerTarget(prompt) => out.u8(prompt.stage as u8),
        TriggerZone(prompt) => out.u8(prompt.step as u8),
        InstructedUnit { step, .. } => out.u8(step as u8),
        LinkedReplay { step, .. } => out.u8(step as u8),
        _ => {}
    }
    Ok(())
}
