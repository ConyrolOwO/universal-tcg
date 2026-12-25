use crate::triggers::target_ballot::{
    TriggerPlacementWindow, TriggerTargetChoice, TriggerTargetContext, TriggerTargetError,
    TriggerTargetRequest, TriggerTargetResponse,
};
use crate::triggers::zone_ballot::deflect::{DeflectFunds, ZoneDeflectError};

use super::*;

#[cfg(test)]
#[path = "tests/features/trigger_actions_tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TriggerTargetPrompt {
    pub request: NonZeroU32,
    pub actor: SeatId,
    pub stage: TriggerTargetStage,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TriggerTargetSubmission {
    Choice(PriorityPrompt),
    Finished {
        chain: Option<ChainId>,
        window: Window,
    },
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn open_paid_trigger_target(
        &mut self,
        chooser: SeatId,
        index: usize,
    ) -> Result<TriggerTargetSubmission> {
        let request = TriggerTargetRequest {
            request: self.next_priority_request()?,
            index,
            chooser,
        };
        let view = self.view();
        let ballot = TriggerTargetBallot::offer_paid(
            &self.rules.triggers,
            &self.trigger_target_context(&view),
            request,
            |seat, card, location, zone| self.private_visibility(seat, card, location, zone),
        )?;
        if let Some(ballot) = ballot {
            return Ok(TriggerTargetSubmission::Choice(
                self.publish_trigger_targets(ballot)?,
            ));
        }
        self.remove_unavailable_trigger(index)
    }

    /// Start a protected declaration for an APNAP-eligible capture chosen by
    /// its authenticated chooser. Return no request when no target survives.
    pub fn open_trigger_targets(
        &mut self,
        chooser: SeatId,
        index: usize,
    ) -> Result<Option<PriorityPrompt>> {
        if self
            .pending_triggers
            .get(index)
            .is_some_and(CapturedTrigger::has_declaration)
            && let Some(prompt) = self.open_token_producer(chooser, index)?
        {
            return Ok(Some(prompt));
        }
        if self.zone_trigger_choice().is_some() {
            return Err(TriggerTargetError::StaleRequest.into());
        }
        if let Some(ballot) = self.targeted_trigger() {
            let request = ballot.request();
            if request.chooser != chooser {
                return Err(TriggerTargetError::WrongSeat.into());
            }
            if request.index != index {
                return Err(TriggerTargetError::StaleRequest.into());
            }
            return Ok(Some(trigger_prompt(ballot)));
        }
        if let Some(submission) = self.open_trigger_group(chooser, index)? {
            return Ok(match submission {
                TriggerTargetSubmission::Choice(prompt) => Some(prompt),
                TriggerTargetSubmission::Finished { .. } => None,
            });
        }
        let request = TriggerTargetRequest {
            request: self.next_priority_request()?,
            index,
            chooser,
        };
        let view = self.view();
        let context = self.trigger_target_context(&view);
        let ballot = TriggerTargetBallot::offer(
            &self.rules.triggers,
            &context,
            request,
            |seat, card, location, zone| self.private_visibility(seat, card, location, zone),
        )?;
        if let Some(ballot) = ballot {
            return Ok(Some(self.publish_trigger_targets(ballot)?));
        }
        self.remove_unavailable_trigger(index)?;
        Ok(None)
    }

    pub fn submit_trigger_target(
        &mut self,
        chooser: SeatId,
        response: TriggerTargetResponse,
    ) -> Result<TriggerTargetSubmission> {
        let ballot = self
            .targeted_trigger()
            .ok_or(TriggerTargetError::StaleRequest)?;
        let request = ballot.request();
        let observer = self
            .entry
            .observers
            .get(usize::from(chooser.index()))
            .ok_or(TriggerTargetError::WrongSeat)?;
        let view = self.view();
        let context = self.trigger_target_context(&view);
        let deflect = self.rules.symbols.kw_deflect;
        let funds = DeflectFunds {
            runes: &self.rules.runes,
            pools: &self.resources,
            effective_amount: &|_, target| view.effective_deflect(target, deflect?),
        };
        let destination = ballot.destination(response.option);
        let (choice, pre_prepared) =
            ballot.bind_prepared(&self.rules.triggers, &context, observer, chooser, response)?;
        match choice {
            TriggerTargetChoice::Accepted(accepted) => {
                let next = accepted.target_ballot(
                    &self.rules.triggers,
                    &context,
                    self.next_priority_request()?,
                    |seat, card, location, zone| {
                        self.private_visibility(seat, card, location, zone)
                    },
                )?;
                if let Some(ballot) = next {
                    return Ok(TriggerTargetSubmission::Choice(
                        self.publish_trigger_targets(ballot)?,
                    ));
                }
                self.remove_unavailable_trigger(request.index)
            }
            TriggerTargetChoice::NextTarget(next_role) => {
                let next = next_role.target_ballot(
                    &self.rules.triggers,
                    &context,
                    self.next_priority_request()?,
                    |seat, card, location, zone| {
                        self.private_visibility(seat, card, location, zone)
                    },
                )?;
                if let Some(ballot) = next {
                    return Ok(TriggerTargetSubmission::Choice(
                        self.publish_trigger_targets(ballot)?,
                    ));
                }
                self.remove_unavailable_trigger(request.index)
            }
            TriggerTargetChoice::Announce(announcement) => {
                if let Some(&target) = announcement.targets.values().flatten().next() {
                    let capture = &self.pending_triggers[request.index];
                    let source = capture.origin;
                    if destination.is_none()
                        && capture.has_declaration()
                        && let [role] = self.rules.triggers.declaration(capture)?.targets.as_slice()
                        && matches!(role.bind.value, "move_to_location" | "move_to_battlefield")
                    {
                        // CR 355.4. A zone is chosen after the mover and before
                        // finalization. Its physical anchor signs this ballot.
                        let origin = self.entity_zone(target).ok_or(BallotError::StaleRequest)?;
                        let mut options: Vec<_> = self
                            .battlefield_sources()
                            .filter(|field| field.site != origin)
                            .map(|field| (field.card, field.site))
                            .collect();
                        if role.bind.value == "move_to_location"
                            && let Some(controller) = self.controller(target)
                            && let Some(base) = self.zones().owned(controller, SeatZone::Base)
                            && base != origin
                        {
                            // CR 359.3.e.6. Movement bans negate the instruction
                            // on resolution. They do not make this choice illegal.
                            options.push((target, base));
                        }
                        if options.is_empty() {
                            return self.remove_unavailable_trigger(request.index);
                        }
                        let ballot = ballot.with_destinations(
                            self.next_priority_request()?,
                            announcement,
                            options,
                        );
                        return Ok(TriggerTargetSubmission::Choice(
                            self.publish_trigger_targets(ballot)?,
                        ));
                    }
                    let mut charge = 0_u16;
                    for &bound_target in announcement.targets.values().flatten() {
                        charge = charge
                            .checked_add(funds.amount(
                                &self.rules.triggers,
                                &view,
                                source.actor,
                                bound_target,
                            )?)
                            .ok_or(TriggerTargetError::StaleRequest)?;
                    }
                    if charge > 0 {
                        if funds.quote(self.world(), source.actor, charge).is_none() {
                            return self.remove_unavailable_trigger(request.index);
                        }
                        let ballot = TriggerTargetBallot::deflect(
                            TriggerTargetRequest {
                                request: self.next_priority_request()?,
                                ..request
                            },
                            capture.clone(),
                            announcement,
                            charge,
                            destination,
                        );
                        return Ok(TriggerTargetSubmission::Choice(
                            self.publish_trigger_targets(ballot)?,
                        ));
                    }
                }
                if announcement.accepted && self.pending_triggers[request.index].payment_required {
                    return self.continue_trigger_fee(request.index, announcement, 0);
                }
                let chain = if let Some(zone) = destination {
                    let mut prepared = match pre_prepared {
                        Some(prepared) => prepared,
                        None => self
                            .rules
                            .triggers
                            .prepare(
                                self.pending_triggers[request.index].clone(),
                                &view,
                                announcement,
                            )?
                            .ok_or(TriggerTargetError::StaleRequest)?,
                    };
                    prepared.move_destination = Some(zone);
                    self.finish_prepared_trigger(request.index, Some(prepared))?
                } else if let Some(prepared) = pre_prepared {
                    self.finish_prepared_trigger(request.index, Some(prepared))?
                } else if !announcement.accepted {
                    self.finish_prepared_trigger(request.index, None)?
                } else {
                    self.place_trigger(chooser, request.index, announcement)?
                };
                self.finish_targeted_trigger(chain)
            }
            TriggerTargetChoice::DeclineDeflect => self.remove_unavailable_trigger(request.index),
            TriggerTargetChoice::PayDeflect {
                announcement,
                amount,
            } => {
                let capture = self.pending_triggers[request.index].clone();
                let actor = capture.origin.actor;
                let source = capture.origin.source;
                // CR 356.2.a.2、405.1。法盾属于定案费用，按整组目标复核，不能只读取首项。
                let mut total = 0_u16;
                for &target in announcement.targets.values().flatten() {
                    total = total
                        .checked_add(funds.amount(&self.rules.triggers, &view, actor, target)?)
                        .ok_or(TriggerTargetError::StaleRequest)?;
                }
                if total != amount {
                    return Err(TriggerTargetError::StaleRequest.into());
                }
                if capture.payment_required {
                    return self.continue_trigger_fee(request.index, announcement, amount);
                }
                let costs = funds
                    .quote(self.world(), actor, amount)
                    .ok_or(ZoneDeflectError::Unaffordable)?;
                let mut prepared = self
                    .rules
                    .triggers
                    .prepare(capture, &view, announcement)?
                    .ok_or(TriggerTargetError::StaleRequest)?;
                prepared.move_destination = destination;
                self.turn.priority().check_trigger_placement(actor)?;
                self.rules.runes.pay_trigger_cost(
                    &mut self.entry.world,
                    &mut self.resources,
                    actor,
                    source,
                    &costs,
                )?;
                let chain = self.finish_prepared_trigger(request.index, Some(prepared))?;
                self.finish_targeted_trigger(chain)
            }
        }
    }

    pub(super) fn targeted_trigger(&self) -> Option<&TriggerTargetBallot> {
        if self.turn.priority().window() != Window::PlacingTriggers {
            return None;
        }
        match &self.projected_choice {
            ProjectedChoice::TriggerTarget(ballot) => Some(ballot),
            _ => None,
        }
    }

    pub(super) fn open_sole_trigger_target(&mut self) -> Result<Option<PriorityPrompt>> {
        let (index, chooser) = {
            let mut options = self.trigger_placement_options();
            let Some(index) = options.next() else {
                return Ok(None);
            };
            if options.next().is_some() {
                return Ok(None);
            }
            (index, self.pending_triggers[index].chooser)
        };
        match self.open_trigger_targets(chooser, index) {
            Err(error)
                if matches!(
                    error.downcast_ref::<TriggerTargetError>(),
                    Some(TriggerTargetError::Unsupported)
                ) =>
            {
                Ok(None)
            }
            result => result,
        }
    }

    pub(super) fn private_visibility(
        &self,
        seat: SeatId,
        entity: EntityRef,
        location: Location,
        zone: ZoneSpec,
    ) -> Option<bool> {
        ObserverVisibility {
            show_off: &self.show_off,
            inspection: self.deck_inspection.as_ref(),
            information: self.information_view(),
            predict: &self.predict,
        }
        .for_entity(seat, entity, location, zone)
    }

    pub(super) fn trigger_target_context<'a, H>(
        &'a self,
        view: &'a H,
    ) -> TriggerTargetContext<'a, H> {
        TriggerTargetContext {
            world: &self.entry.world,
            host: view,
            placement: TriggerPlacementWindow {
                pending: &self.pending_triggers,
                active: self.trigger_placement_first(),
                window: self.turn.priority().window(),
            },
        }
    }

    pub(super) fn publish_trigger_targets(
        &mut self,
        ballot: TriggerTargetBallot,
    ) -> Result<PriorityPrompt> {
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = ballot.request().request.get();
        let prompt = trigger_prompt(&ballot);
        self.projected_choice = ProjectedChoice::TriggerTarget(ballot);
        Ok(prompt)
    }

    pub(super) fn remove_unavailable_trigger(
        &mut self,
        index: usize,
    ) -> Result<TriggerTargetSubmission> {
        self.pending_triggers.remove(index);
        self.finish_targeted_trigger(None)
    }

    pub(super) fn finish_targeted_trigger(
        &mut self,
        chain: Option<ChainId>,
    ) -> Result<TriggerTargetSubmission> {
        self.invalidate_priority_ballot();
        let window = if self.pending_triggers.is_empty() {
            self.finish_trigger_placement()?
        } else {
            Window::PlacingTriggers
        };
        self.rebuild_observers(None)?;
        Ok(TriggerTargetSubmission::Finished { chain, window })
    }
}

pub(super) fn trigger_prompt(ballot: &TriggerTargetBallot) -> PriorityPrompt {
    PriorityPrompt::TriggerTarget(TriggerTargetPrompt {
        request: ballot.request().request,
        actor: ballot.request().chooser,
        stage: ballot.stage(),
    })
}
