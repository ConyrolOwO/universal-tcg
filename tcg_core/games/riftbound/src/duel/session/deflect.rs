//! RB-OURS-004. CR 400, 357.1.a and 405.1 permit Add during finalization.
//! Keep automatic payment and refusal at indices 0 and 1. The opt-in session
//! extends only the projected fee ballot, leaving the underlying trigger and
//! its original request intact until the whole payment commits.
use super::*;
use crate::{
    duel::zone_trigger_actions::ZoneTriggerChoice,
    legend_resources::{ActivationCredit, LegendResourceAction},
    resources::{RuneAction, RuneActionKind, RuneDomain},
    triggers::target_ballot::{TriggerTargetRequest, TriggerTargetResponse, TriggerTargetStage},
};
use tcg_core::play::CostBundle;

const RUNES: u16 = 0x2d8;
const ADD_POWER: u16 = 0x2d9;

pub(super) fn enabled<R: RngSource + Clone>(duel: &Duel<'_, R>, prompt: PriorityPrompt) -> bool {
    duel.rules.explicit_deflect
        && match prompt {
            PriorityPrompt::TriggerTarget(p) => {
                p.stage == TriggerTargetStage::Deflect && duel.targeted_trigger().is_some()
            }
            PriorityPrompt::TriggerZone(p) => p.step == ZoneTriggerStep::Deflect,
            _ => false,
        }
}

fn base<'a, R: RngSource + Clone>(
    duel: &'a Duel<'_, R>,
) -> Result<(TriggerTargetRequest, ProjectionBallot<'a>)> {
    if let Some(ballot) = duel.targeted_trigger()
        && ballot.stage() == TriggerTargetStage::Deflect
    {
        return Ok((ballot.request(), ballot.projection()));
    }
    if let Some(ZoneTriggerChoice::Deflect(ballot)) = duel.zone_trigger_choice() {
        return Ok((ballot.request(), ballot.projection()));
    }
    Err(BallotError::StaleRequest.into())
}

#[derive(Clone, Copy)]
struct Plan {
    action: ActionSpec,
    add: Option<LegendResourceAction>,
}

fn rune_plans(plans: &mut Vec<Plan>, runes: &[(EntityRef, bool)], amount: u16) -> Result<()> {
    // Ordered pairs retain the physical recycle order. Exhaust an available
    // rune before recycling it only when that version of the plan was chosen.
    for &(first, ready) in runes {
        let mut append = |second: Option<EntityRef>, ready2: bool| -> Result<()> {
            let available = u16::from(ready) | (u16::from(ready2) << 1);
            for flags in 0..=available {
                if flags & !available != 0 {
                    continue;
                }
                if plans.len() >= usize::from(u16::MAX) {
                    return Err(BallotError::TooManyChoices.into());
                }
                plans.push(Plan {
                    action: ActionSpec {
                        kind: RUNES,
                        subject: Some(first),
                        target: second,
                        flags,
                        cost_ref: amount,
                        ..ActionSpec::default()
                    },
                    add: None,
                });
            }
            Ok(())
        };
        if amount == 1 {
            append(None, false)?;
        } else if amount == 2 {
            for &(second, ready2) in runes {
                if first != second {
                    append(Some(second), ready2)?;
                }
            }
        }
    }
    Ok(())
}

fn plans<R: RngSource + Clone>(duel: &Duel<'_, R>) -> Result<Vec<Plan>> {
    let (request, ballot) = base(duel)?;
    let [pay, _] = ballot.actions else {
        return Err(BallotError::StaleProjection.into());
    };
    let mut plans: Vec<_> = ballot
        .actions
        .iter()
        .map(|&action| Plan { action, add: None })
        .collect();
    let capture = duel
        .pending_triggers()
        .get(request.index)
        .ok_or(BallotError::StaleRequest)?;
    let actor = request.chooser;
    let rules = &duel.rules.runes;
    // A pre-funded pool or additional printed resource fee needs its own allocation.
    // Never replace an existing credit with an unevidenced extra activation.
    if capture.origin.actor != actor
        || (capture.payment_required && !duel.has_only_object_trigger_cost(capture)?)
        || !matches!(pay.cost_ref, 1 | 2)
        || RuneDomain::ALL
            .into_iter()
            .map(|d| rules.power(d))
            .chain([rules.wild()])
            .any(|id| duel.resources.amount(actor, id) != Some(0))
    {
        return Ok(plans);
    }
    let mut runes = vec![];
    for action in rules.available_actions(duel.world(), actor) {
        if action.kind == RuneActionKind::Recycle {
            let ready = duel
                .world()
                .resolve_entity(action.source)
                .is_some_and(|card| card.orientation == crate::setup::READY);
            runes.push((action.source, ready));
        }
    }
    rune_plans(&mut plans, &runes, pay.cost_ref)?;
    if pay.cost_ref == 1 && !capture.payment_required {
        for add in duel.deflect_resources(capture)? {
            let resource = duel
                .rules
                .deployment
                .legend_resources()
                .action_resource(duel.world(), add);
            let provides_power = resource == Some(rules.wild())
                || (!duel.rules.compat.prior_wave_six()
                    && RuneDomain::ALL
                        .into_iter()
                        .any(|domain| resource == Some(rules.power(domain))));
            if add.value() == ActivationCredit::Fixed(1) && add.banish.is_none() && provides_power {
                plans.push(Plan {
                    action: ActionSpec {
                        kind: ADD_POWER,
                        subject: Some(add.source),
                        cost_ref: 1,
                        ..ActionSpec::default()
                    },
                    add: Some(add),
                });
            }
        }
    }
    u16::try_from(plans.len()).map_err(|_| BallotError::TooManyChoices)?;
    Ok(plans)
}

pub(super) fn actions<R: RngSource + Clone>(duel: &Duel<'_, R>) -> Result<Vec<ActionSpec>> {
    Ok(plans(duel)?.into_iter().map(|plan| plan.action).collect())
}

pub(super) fn submit<R: RngSource + Clone>(
    duel: &mut Duel<'_, R>,
    actor: SeatId,
    request: NonZeroU32,
    option: u16,
) -> Result<()> {
    let (original, ballot) = base(duel)?;
    if actor != original.chooser || request != original.request {
        return Err(BallotError::StaleRequest.into());
    }
    let plans = plans(duel)?;
    let cache = &duel.entry.observers[usize::from(actor.index())];
    let view = cache.observe_view();
    let choices = view.candidates.ok_or(BallotError::StaleProjection)?;
    if !cache.is_current(duel.world())
        || view.viewer != actor
        || view.choice_schema != Some(ChoiceSchema::Option)
        || choices.len() != plans.len()
        || !choices.iter().zip(&plans).all(|(c, p)| {
            let expected = p.action;
            c.kind == expected.kind
                && c.cost_ref == expected.cost_ref
                && c.flags == expected.flags
                && c.aux == expected.aux
                && c.subject.is_some() == expected.subject.is_some()
                && c.target.is_some() == expected.target.is_some()
                && c.subject
                    .and_then(|h| cache.resolve_handle(duel.world(), h))
                    == expected.subject
                && c.target.and_then(|h| cache.resolve_handle(duel.world(), h)) == expected.target
        })
    {
        return Err(BallotError::StaleProjection.into());
    }
    let plan = plans
        .get(usize::from(option))
        .ok_or(BallotError::InvalidOption)?;
    let mut next = duel.clone();
    if let Some(add) = plan.add {
        next.add_trigger_resource(actor, add)?;
    } else if plan.action.kind == RUNES {
        let mut payments = vec![];
        for (i, source) in [plan.action.subject, plan.action.target]
            .into_iter()
            .flatten()
            .enumerate()
        {
            if plan.action.flags & (1 << i) != 0 {
                payments.push(
                    RuneAction {
                        source,
                        kind: RuneActionKind::Exhaust,
                    }
                    .as_payment(),
                );
            }
            payments.push(
                RuneAction {
                    source,
                    kind: RuneActionKind::Recycle,
                }
                .as_payment(),
            );
        }
        next.rules.runes.pay_trigger_cost(
            &mut next.entry.world,
            &mut next.resources,
            actor,
            duel.pending_triggers()[original.index].origin.source,
            &CostBundle {
                stages: vec![payments],
            },
        )?;
    }
    // Recheck the declaration, target and charge using the ordinary ballot.
    // Failed activations and failed finalizations leave the original view live.
    next.rebuild_observers(Some(ballot))?;
    let answer = TriggerTargetResponse {
        request,
        option: if option == 1 { 1 } else { 0 },
    };
    if next.targeted_trigger().is_some() {
        next.submit_trigger_target(actor, answer)?;
    } else {
        next.submit_zone_trigger(actor, answer)?;
    }
    *duel = next;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tcg_core::{EntityId, Incarnation};

    // RB-OURS-004 · CR 357.1.a, 405.1. Retain order, disallow double spending
    // and offer exhaust only for currently ready runes.
    #[test]
    fn rb_ours_004_distinct_runes_are_ordered_and_exhaustion_is_bound_to_each_source() {
        let object = |id| EntityRef {
            entity: EntityId(id),
            incarnation: Incarnation(1),
        };
        let (a, b) = (object(1), object(2));
        let mut result = vec![];
        rune_plans(&mut result, &[(a, true), (b, false)], 2).unwrap();
        let choices: Vec<_> = result
            .iter()
            .map(|p| {
                (
                    p.action.subject.unwrap(),
                    p.action.target.unwrap(),
                    p.action.flags,
                )
            })
            .collect();
        assert_eq!(choices, [(a, b, 0), (a, b, 1), (b, a, 0), (b, a, 2)]);
        result.clear();
        rune_plans(&mut result, &[(a, false)], 2).unwrap();
        assert!(result.is_empty());
    }
}
