//! Route a session's private ballot replies to the native typed continuations.

use tcg_core::observation::{ActionSpec, entity_visible_to};

use crate::{
    battlefield_effects::ReplacementKind,
    deployment::OptionalDeploymentAnswer,
    spells::{
        OrderedStrikeGroupResponse, SpellModalResponse, SpellObjectResponse, SpellOpponentResponse,
        SpellRepeatResponse, SpellResourceResponse, SpellTargetResponse,
    },
    triggers::{opponent_ballot::OpponentResponse, target_ballot::TriggerTargetResponse},
};

use super::super::{
    ASSIGN_SPLIT_AMOUNT, BallotError, ChoiceSchema, DeckInspectionResponse, Duel, NonZeroU32,
    PriorityPrompt, PriorityResponse, PrioritySubmission, ProjectionBallot, Result,
    RevealedHandResponse, RngSource, SeatId, ShowOffResponse, TokenDestinationResponse,
    TriggerTargetGroupResponse, ZoneTriggerPrompt, ZoneTriggerStep,
};
use super::{SessionInput, standard_route};

pub(crate) const PAY_OPTIONAL_DEPLOYMENT: u16 = 0x349;
pub(crate) const SKIP_OPTIONAL_DEPLOYMENT: u16 = 0x34a;
pub(crate) const SELECT_DEATH_REPLACEMENT: u16 = 0x34b;

pub(super) fn prompt_identity(prompt: &PriorityPrompt) -> Option<(SeatId, NonZeroU32)> {
    match prompt {
        PriorityPrompt::Weaponmaster { request, actor }
        | PriorityPrompt::DamagePrevention { request, actor }
        | PriorityPrompt::SpellBuff { request, actor }
        | PriorityPrompt::TokenProducer { request, actor, .. }
        | PriorityPrompt::SpellZoneFirst { request, actor, .. }
        | PriorityPrompt::CounterEnergy { request, actor }
        | PriorityPrompt::ChainSpell { request, actor, .. }
        | PriorityPrompt::ShowOff { request, actor, .. }
        | PriorityPrompt::ShownPrediction { request, actor }
        | PriorityPrompt::OptionalZoneMove { request, actor }
        | PriorityPrompt::GrantedAttachment { request, actor, .. }
        | PriorityPrompt::Choice { request, actor }
        | PriorityPrompt::DeploymentResources { request, actor }
        | PriorityPrompt::DeploymentPayment { request, actor }
        | PriorityPrompt::DeploymentObject { request, actor }
        | PriorityPrompt::DeploymentCostReplacement { request, actor }
        | PriorityPrompt::SpellResources { request, actor }
        | PriorityPrompt::SpellTarget { request, actor }
        | PriorityPrompt::SpellTargetRepair { request, actor }
        | PriorityPrompt::SpellModal { request, actor, .. }
        | PriorityPrompt::SpellOpponent { request, actor }
        | PriorityPrompt::RevealedHand { request, actor }
        | PriorityPrompt::HandSelection { request, actor }
        | PriorityPrompt::SpellObject { request, actor }
        | PriorityPrompt::SpellCostReplacement { request, actor }
        | PriorityPrompt::BattlefieldExchangeElection { request, actor }
        | PriorityPrompt::BattlefieldExchangeRestore { request, actor }
        | PriorityPrompt::TriggerOpponent { request, actor }
        | PriorityPrompt::TriggerFee { request, actor }
        | PriorityPrompt::TriggerObjectFee { request, actor }
        | PriorityPrompt::EquipmentDetach { request, actor }
        | PriorityPrompt::EquipmentHost { request, actor }
        | PriorityPrompt::EquipmentCost { request, actor }
        | PriorityPrompt::EmpowerCost { request, actor }
        | PriorityPrompt::InstructedUnit { request, actor, .. }
        | PriorityPrompt::InstructedSpellPlay { request, actor }
        | PriorityPrompt::SplitDamage { request, actor }
        | PriorityPrompt::ControlledUnit { request, actor }
        | PriorityPrompt::RuneRecycle { request, actor }
        | PriorityPrompt::ReadyRunes { request, actor }
        | PriorityPrompt::InstructedSpellTarget { request, actor }
        | PriorityPrompt::LinkedReplay { request, actor, .. }
        | PriorityPrompt::TokenDestination { request, actor }
        | PriorityPrompt::OrderedStrike { request, actor }
        | PriorityPrompt::SpellRepeat { request, actor }
        | PriorityPrompt::OptionalSpellCost { request, actor }
        | PriorityPrompt::SpellRepeatTarget { request, actor }
        | PriorityPrompt::DeathReplacement { request, actor }
        | PriorityPrompt::TriggerCostReplacement { request, actor }
        | PriorityPrompt::CombatDeathReplacement { request, actor }
        | PriorityPrompt::DeckInspection { request, actor }
        | PriorityPrompt::Predict { request, actor } => Some((*actor, *request)),
        PriorityPrompt::TriggerTarget(prompt) => Some((prompt.actor, prompt.request)),
        PriorityPrompt::TriggerZone(prompt) => Some((prompt.actor, prompt.request)),
        PriorityPrompt::Wait(_) => None,
    }
}

/// The low-level callers of these continuations read typed options directly.
/// A session publishes the same choices to its ordinary seat-local projection.
pub(super) fn project_special<R: RngSource + Clone>(
    duel: &mut Duel<'_, R>,
    actor: SeatId,
    prompt: PriorityPrompt,
) -> Result<()> {
    let actions = match prompt {
        _ if super::deflect::enabled(duel, prompt) => super::deflect::actions(duel)?,
        PriorityPrompt::DeploymentPayment { request, .. } => {
            let (_, pending) = duel
                .deployment_payment()
                .filter(|(current, pending)| *current == request && pending.actor() == actor)
                .ok_or(BallotError::StaleRequest)?;
            pending
                .options_for(actor)
                .iter()
                .map(|option| {
                    Ok(ActionSpec {
                        kind: match option.answer {
                            OptionalDeploymentAnswer::Pay => PAY_OPTIONAL_DEPLOYMENT,
                            OptionalDeploymentAnswer::Skip => SKIP_OPTIONAL_DEPLOYMENT,
                        },
                        subject: Some(pending.choice().source),
                        aux: u16::try_from(option.calm.unwrap_or_default())?,
                        ..ActionSpec::default()
                    })
                })
                .collect::<Result<Vec<_>>>()?
        }
        PriorityPrompt::DeploymentCostReplacement { request, .. }
        | PriorityPrompt::SpellCostReplacement { request, .. }
        | PriorityPrompt::DeathReplacement { request, .. }
        | PriorityPrompt::TriggerCostReplacement { request, .. }
        | PriorityPrompt::CombatDeathReplacement { request, .. } => {
            let (_, pending) = duel
                .death_prompt()
                .filter(|(current, pending)| *current == request && pending.chooser() == actor)
                .ok_or(BallotError::StaleRequest)?;
            let visible = |card| {
                entity_visible_to(duel.world(), actor, card, |seat, card, location, zone| {
                    duel.private_visibility(seat, card, location, zone)
                })
                .then_some(card)
            };
            pending
                .options_for(actor)
                .iter()
                .map(|choice| ActionSpec {
                    kind: SELECT_DEATH_REPLACEMENT,
                    subject: visible(choice.sacrifice.unwrap_or(choice.source)),
                    target: visible(choice.target),
                    aux: match choice.kind {
                        ReplacementKind::Hourglass => 0,
                        ReplacementKind::AttachedRecall => 1,
                        ReplacementKind::Banish => 2,
                        ReplacementKind::OrderLegendRecall => 3,
                        ReplacementKind::LegendRecall => 4,
                        ReplacementKind::DeclineLegendRecall => 5,
                        ReplacementKind::RegisteredRecall => 6,
                        ReplacementKind::SacrificeRecall => 7,
                        ReplacementKind::DeclineSacrificeRecall => 8,
                        ReplacementKind::LocalRecall => 9,
                        ReplacementKind::PaidRecall => 10,
                        ReplacementKind::DeclinePaidRecall => 11,
                    },
                    ..ActionSpec::default()
                })
                .collect::<Vec<_>>()
        }
        _ => return Ok(()),
    };
    if actions.is_empty() {
        return Err(BallotError::StaleProjection.into());
    }
    duel.rebuild_observers(Some(ProjectionBallot {
        active: actor,
        schema: ChoiceSchema::Option,
        actions: &actions,
    }))
}

pub(super) fn selection_prefix_legality(
    schema: ChoiceSchema,
    candidates: &[u16],
    prefix: &[u16],
    mask_len: usize,
    permits_prefix: impl Fn(&[u16]) -> bool,
    accepts: impl Fn(&[u16]) -> bool,
) -> (Vec<bool>, bool) {
    let mut mask = vec![false; mask_len];
    let (min, max, ordered) = match schema {
        ChoiceSchema::Set { min, max } => (usize::from(min), usize::from(max), false),
        ChoiceSchema::Ordered { min, max } => (usize::from(min), usize::from(max), true),
        _ => return (mask, false),
    };
    if prefix.len() > max
        || (!ordered && prefix.windows(2).any(|pair| pair[0] >= pair[1]))
        || prefix
            .iter()
            .enumerate()
            .any(|(i, item)| !candidates.contains(item) || prefix[..i].contains(item))
        || !permits_prefix(prefix)
    {
        return (mask, false);
    }

    let can_stop = prefix.len() >= min && accepts(prefix);
    let mut selected = prefix.to_vec();
    if selected.len() < max {
        for &candidate in candidates {
            if can_extend(&selected, candidate, ordered) {
                selected.push(candidate);
                mask[usize::from(candidate)] = has_completion(
                    candidates,
                    &mut selected,
                    min,
                    max,
                    ordered,
                    &permits_prefix,
                    &accepts,
                );
                selected.pop();
            }
        }
    }
    (mask, can_stop)
}

fn can_extend(selected: &[u16], candidate: u16, ordered: bool) -> bool {
    if ordered {
        !selected.contains(&candidate)
    } else {
        selected.last().is_none_or(|&previous| candidate > previous)
    }
}

fn has_completion(
    candidates: &[u16],
    selected: &mut Vec<u16>,
    min: usize,
    max: usize,
    ordered: bool,
    permits_prefix: &impl Fn(&[u16]) -> bool,
    accepts: &impl Fn(&[u16]) -> bool,
) -> bool {
    if !permits_prefix(selected) {
        return false;
    }
    if selected.len() >= min && accepts(selected) {
        return true;
    }
    let needed = min.saturating_sub(selected.len());
    if selected.len() == max
        || candidates
            .iter()
            .filter(|&&candidate| can_extend(selected, candidate, ordered))
            .count()
            < needed
    {
        return false;
    }
    for &candidate in candidates {
        if can_extend(selected, candidate, ordered) {
            selected.push(candidate);
            let found = has_completion(
                candidates,
                selected,
                min,
                max,
                ordered,
                permits_prefix,
                accepts,
            );
            selected.pop();
            if found {
                return true;
            }
        }
    }
    false
}

pub(super) fn submit<R: RngSource + Clone>(
    duel: &mut Duel<'_, R>,
    prompt: PriorityPrompt,
    actor: SeatId,
    request: NonZeroU32,
    input: &SessionInput,
) -> Result<Option<PrioritySubmission>> {
    if matches!(prompt, PriorityPrompt::SpellBuff { .. }) && duel.has_target_discount_ballot() {
        let mut next = duel.clone();
        if let Some((original, old, response)) =
            next.target_discount_reply(actor, request, input)?
        {
            let result = submit_bound(&mut next, original, actor, old, &response)?;
            next.facts.target_discount = None;
            *duel = next;
            return Ok(result);
        }
    }
    match submit_bound(duel, prompt, actor, request, input) {
        Err(err) => match err.downcast_ref::<crate::spells::SpellError>() {
            Some(crate::spells::SpellError::ChooseDiscount {
                source,
                alternatives,
            }) => duel
                .offer_target_discount(actor, *source, alternatives, prompt, request, input)
                .map(Some),
            _ => Err(err),
        },
        result => result,
    }
}

fn submit_bound<R: RngSource + Clone>(
    duel: &mut Duel<'_, R>,
    prompt: PriorityPrompt,
    actor: SeatId,
    request: NonZeroU32,
    input: &SessionInput,
) -> Result<Option<PrioritySubmission>> {
    let (expected_actor, expected_request) =
        prompt_identity(&prompt).ok_or(BallotError::StaleRequest)?;
    if actor != expected_actor {
        return Err(BallotError::WrongSeat.into());
    }
    if request != expected_request {
        return Err(BallotError::StaleRequest.into());
    }
    let cache = duel.observer_cache(actor).ok_or(BallotError::WrongSeat)?;
    let board = cache.observe_view();
    if matches!(prompt, PriorityPrompt::Choice { .. }) {
        let has_ballot = duel.priority_ballot().is_some_and(|ballot| {
            ballot.actor() == actor
                && !board.cards.is_empty()
                && cache.is_current(duel.world())
        });
        if !has_ballot || board.choice_schema != Some(ChoiceSchema::Option) {
            return Err(BallotError::StaleProjection.into());
        }
        let SessionInput::Option(option) = input else {
            return Err(BallotError::InvalidOption.into());
        };
        return duel
            .submit_priority(
                actor,
                PriorityResponse {
                    request,
                    option: *option,
                },
                standard_route,
            )
            .map(Some);
    }
    let schema = match prompt {
        PriorityPrompt::DeploymentPayment { .. } => duel
            .deployment_payment()
            .filter(|(pending, payment)| *pending == request && payment.actor() == actor)
            .map(|_| ChoiceSchema::Option),
        PriorityPrompt::DeploymentCostReplacement { .. }
        | PriorityPrompt::SpellCostReplacement { .. }
        | PriorityPrompt::DeathReplacement { .. }
        | PriorityPrompt::TriggerCostReplacement { .. }
        | PriorityPrompt::CombatDeathReplacement { .. } => duel
            .death_prompt()
            .filter(|(pending, choice)| *pending == request && choice.chooser() == actor)
            .map(|_| ChoiceSchema::Option),
        _ => cache
            .is_current(duel.world())
            .then_some(board.choice_schema)
            .flatten(),
    }
    .ok_or(BallotError::StaleProjection)?;
    let amount_index;
    let options = match (schema, input) {
        (ChoiceSchema::Option, SessionInput::Option(index)) => std::slice::from_ref(index),
        (ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. }, SessionInput::Set(indices)) => {
            indices.as_slice()
        }
        (ChoiceSchema::Option, SessionInput::Amount(amount))
            if matches!(prompt, PriorityPrompt::SplitDamage { .. }) =>
        {
            // The split damage ballot encodes each legal amount as an indexed option.
            let amount = u16::try_from(*amount).map_err(|_| BallotError::InvalidOption)?;
            let index = board
                .candidates
                .ok_or(BallotError::StaleProjection)?
                .iter()
                .position(|candidate| {
                    candidate.kind == ASSIGN_SPLIT_AMOUNT && candidate.aux == amount
                })
                .ok_or(BallotError::InvalidOption)?;
            amount_index = u16::try_from(index)?;
            std::slice::from_ref(&amount_index)
        }
        _ => return Err(BallotError::InvalidOption.into()),
    };
    let only = || match options {
        [option] => Ok(*option),
        _ => Err(BallotError::InvalidOption),
    };
    let single = || {
        Ok::<_, BallotError>(PriorityResponse {
            request,
            option: only()?,
        })
    };
    let target = SpellTargetResponse { request, options };

    match prompt {
        _ if super::deflect::enabled(duel, prompt) => {
            super::deflect::submit(duel, actor, request, only()?)?;
            Ok(None)
        }
        PriorityPrompt::Weaponmaster { .. } => {
            duel.submit_weaponmaster(actor, target).map(|_| None)
        }
        PriorityPrompt::DamagePrevention { .. } => duel
            .submit_damage_prevention(actor, single()?)
            .map(|_| None),
        PriorityPrompt::SpellBuff { .. } => duel.submit_spell_buff(actor, target).map(Some),
        PriorityPrompt::TokenProducer { paying: true, .. } => duel
            .submit_token_producer_fee(actor, single()?)
            .map(|_| None),
        PriorityPrompt::TokenProducer { paying: false, .. } => duel
            .submit_token_producer_mode(actor, single()?)
            .map(|_| None),
        PriorityPrompt::SpellZoneFirst { .. } => {
            duel.submit_spell_zone_first(actor, target).map(Some)
        }
        PriorityPrompt::CounterEnergy { .. } => {
            duel.submit_counter_energy(actor, single()?).map(|_| None)
        }
        PriorityPrompt::ChainSpell { .. } => duel.submit_chain_spell(actor, single()?).map(Some),
        PriorityPrompt::Wait(_) => Err(BallotError::StaleRequest.into()),
        PriorityPrompt::ShowOff { .. } => duel
            .submit_show_off(actor, ShowOffResponse { request, options })
            .map(Some),
        PriorityPrompt::ShownPrediction { .. } => duel
            .submit_shown_prediction(actor, ShowOffResponse { request, options })
            .map(|_| None),
        PriorityPrompt::OptionalZoneMove { .. } => duel
            .submit_optional_zone_move(actor, single()?)
            .map(|_| None),
        PriorityPrompt::GrantedAttachment { .. } => {
            duel.submit_granted_attachment(actor, single()?).map(Some)
        }
        PriorityPrompt::Choice { .. } => duel
            .submit_priority(actor, single()?, standard_route)
            .map(Some),
        PriorityPrompt::DeploymentResources { .. } => {
            duel.submit_deployment_resources(actor, single()?).map(Some)
        }
        PriorityPrompt::DeploymentPayment { .. } => duel
            .submit_deployment_payment(actor, single()?)
            .map(|_| None),
        PriorityPrompt::DeploymentObject { .. } => duel
            .submit_deployment_objects(actor, request, options)
            .map(Some),
        PriorityPrompt::DeploymentCostReplacement { .. } => duel
            .submit_deployment_cost_replacement(actor, single()?)
            .map(Some),
        PriorityPrompt::SpellResources { .. } => duel
            .submit_spell_resources(
                actor,
                SpellResourceResponse {
                    request,
                    option: only()?,
                },
            )
            .map(Some),
        PriorityPrompt::SpellTarget { .. } => duel.submit_spell_target(actor, target).map(|_| None),
        PriorityPrompt::SpellTargetRepair { .. } => {
            duel.submit_spell_target_repair(actor, target).map(|_| None)
        }
        PriorityPrompt::SpellModal { .. } => duel
            .submit_spell_modal(actor, SpellModalResponse { request, options })
            .map(Some),
        PriorityPrompt::SpellOpponent { .. } => duel
            .submit_spell_opponent(
                actor,
                SpellOpponentResponse {
                    request,
                    option: only()?,
                },
            )
            .map(|_| None),
        PriorityPrompt::RevealedHand { .. } => duel
            .submit_revealed_hand(
                actor,
                RevealedHandResponse {
                    request,
                    option: only()?,
                },
            )
            .map(|_| None),
        PriorityPrompt::HandSelection { .. } => {
            duel.submit_hand_selection(actor, target).map(|_| None)
        }
        PriorityPrompt::SpellObject { .. } => duel
            .submit_spell_object(
                actor,
                SpellObjectResponse {
                    request,
                    option: only()?,
                },
            )
            .map(Some),
        PriorityPrompt::SpellCostReplacement { .. } => duel
            .submit_spell_cost_replacement(actor, single()?)
            .map(Some),
        PriorityPrompt::BattlefieldExchangeElection { .. } => {
            duel.submit_exchange_trigger(actor, single()?).map(|_| None)
        }
        PriorityPrompt::BattlefieldExchangeRestore { .. } => {
            duel.submit_exchange_restore(actor, single()?).map(|_| None)
        }
        PriorityPrompt::TriggerTarget(_) if duel.targeted_trigger_group().is_some() => duel
            .submit_trigger_target_group(actor, TriggerTargetGroupResponse { request, options })
            .map(|_| None),
        PriorityPrompt::TriggerTarget(_) => duel
            .submit_trigger_target(
                actor,
                TriggerTargetResponse {
                    request,
                    option: only()?,
                },
            )
            .map(|_| None),
        PriorityPrompt::TriggerOpponent { .. } => duel
            .submit_opponent_trigger(
                actor,
                OpponentResponse {
                    request,
                    option: only()?,
                },
            )
            .map(|_| None),
        PriorityPrompt::TriggerZone(ZoneTriggerPrompt {
            step: ZoneTriggerStep::Return,
            ..
        }) => duel
            .submit_zone_return(
                actor,
                TriggerTargetResponse {
                    request,
                    option: only()?,
                },
            )
            .map(|_| None),
        PriorityPrompt::TriggerZone(_) => duel
            .submit_zone_trigger(
                actor,
                TriggerTargetResponse {
                    request,
                    option: only()?,
                },
            )
            .map(|_| None),
        PriorityPrompt::TriggerFee { .. } => {
            duel.submit_trigger_fee(actor, single()?).map(|_| None)
        }
        PriorityPrompt::TriggerObjectFee { .. } if matches!(schema, ChoiceSchema::Set { .. }) => {
            duel.submit_trigger_object_fees(actor, request, options)
                .map(|_| None)
        }
        PriorityPrompt::TriggerObjectFee { .. } => duel
            .submit_trigger_object_fee(actor, single()?)
            .map(|_| None),
        PriorityPrompt::EquipmentDetach { .. } => {
            duel.submit_equipment_detach(actor, single()?).map(|_| None)
        }
        PriorityPrompt::EquipmentHost { .. } if matches!(schema, ChoiceSchema::Set { .. }) => {
            duel.submit_equipment_target_pair(actor, target).map(Some)
        }
        PriorityPrompt::EquipmentHost { .. } => duel
            .submit_equipment_host_choice(actor, single()?)
            .map(Some),
        PriorityPrompt::EquipmentCost { .. } => {
            duel.submit_equipment_cost_choice(actor, target).map(Some)
        }
        PriorityPrompt::EmpowerCost { .. } => {
            duel.submit_empower_cost(actor, single()?).map(|_| None)
        }
        PriorityPrompt::InstructedUnit { .. } => {
            duel.submit_instructed_unit(actor, single()?).map(|_| None)
        }
        PriorityPrompt::InstructedSpellPlay { .. } => duel
            .submit_instructed_spell_play(actor, single()?)
            .map(|_| None),
        PriorityPrompt::SplitDamage { .. } => duel.submit_split_damage(actor, target).map(|_| None),
        PriorityPrompt::ControlledUnit { .. } => {
            duel.submit_controlled_unit(actor, single()?).map(|_| None)
        }
        PriorityPrompt::RuneRecycle { .. } => {
            duel.submit_rune_recycle(actor, single()?).map(|_| None)
        }
        PriorityPrompt::ReadyRunes { .. } => duel.submit_ready_runes(actor, target).map(|_| None),
        PriorityPrompt::InstructedSpellTarget { .. } => duel
            .submit_optional_instructed_spell_target(actor, single()?)
            .map(|_| None),
        PriorityPrompt::LinkedReplay { .. } => {
            duel.submit_linked_replay(actor, single()?).map(|_| None)
        }
        PriorityPrompt::TokenDestination { .. } => duel
            .submit_token_destination(
                actor,
                TokenDestinationResponse {
                    request,
                    option: only()?,
                },
            )
            .map(|_| None),
        PriorityPrompt::OrderedStrike { .. } => duel
            .submit_ordered_strike_group(actor, OrderedStrikeGroupResponse { request, options })
            .map(Some),
        PriorityPrompt::SpellRepeat { .. } => duel
            .submit_spell_repeat(
                actor,
                SpellRepeatResponse {
                    request,
                    option: only()?,
                },
            )
            .map(Some),
        PriorityPrompt::OptionalSpellCost { .. } => {
            duel.submit_optional_spell_cost(actor, single()?).map(Some)
        }
        PriorityPrompt::SpellRepeatTarget { .. } => {
            duel.submit_spell_repeat_target(actor, target).map(|_| None)
        }
        PriorityPrompt::DeathReplacement { .. } => duel
            .submit_death_replacement(actor, single()?)
            .map(|_| None),
        PriorityPrompt::TriggerCostReplacement { .. } => duel
            .submit_trigger_cost_replacement(actor, single()?)
            .map(|_| None),
        PriorityPrompt::CombatDeathReplacement { .. } => duel
            .submit_combat_death_replacement(actor, single()?)
            .map(|_| None),
        PriorityPrompt::DeckInspection { .. } => duel
            .submit_deck_inspection(actor, DeckInspectionResponse { request, options })
            .map(|_| None),
        PriorityPrompt::Predict { .. } => duel.submit_predict(actor, single()?).map(|_| None),
    }
}

#[cfg(test)]
mod prefix_tests {
    use super::selection_prefix_legality;
    use tcg_core::choice::ChoiceSchema;

    #[test]
    fn prefix_mask_filters_jointly_illegal_and_dead_end_choices() {
        let schema = ChoiceSchema::Set { min: 1, max: 2 };
        let candidates = [0, 1, 2, 3];
        let accepts = |prefix: &[u16]| matches!(prefix, [0, 2] | [1, 3]);
        let mask = |prefix: &[u16]| {
            selection_prefix_legality(schema, &candidates, prefix, 6, |_| true, accepts)
        };

        assert_eq!(
            mask(&[]),
            (vec![true, true, false, false, false, false], false)
        );
        assert_eq!(
            mask(&[0]),
            (vec![false, false, true, false, false, false], false)
        );
        assert_eq!(mask(&[0, 2]), (vec![false; 6], true));
        assert_eq!(mask(&[0, 3]), (vec![false; 6], false));
        assert_eq!(mask(&[2, 0]), (vec![false; 6], false));
        assert_eq!(mask(&[1, 1]), (vec![false; 6], false));
    }

    #[test]
    fn ordered_prefix_keeps_native_sequence() {
        let schema = ChoiceSchema::Ordered { min: 2, max: 2 };
        let candidates = [0, 1, 2];
        let accepts = |prefix: &[u16]| matches!(prefix, [2, 0]);
        let mask = |prefix: &[u16]| {
            selection_prefix_legality(schema, &candidates, prefix, 3, |_| true, accepts)
        };

        assert_eq!(mask(&[]), (vec![false, false, true], false));
        assert_eq!(mask(&[2]), (vec![true, false, false], false));
        assert_eq!(mask(&[2, 0]), (vec![false; 3], true));
    }
}
