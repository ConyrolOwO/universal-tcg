use tcg_core::{ZoneSpec, observation::entity_visible_to};
use tcg_ir::vm::TargetBindings;

use crate::triggers::target_ballot::{
    TriggerPlacementWindow, TriggerTargetChoice, TriggerTargetContext, TriggerTargetError,
    TriggerTargetRequest, TriggerTargetResponse,
};

use super::*;

#[cfg(test)]
#[path = "trigger_actions_tests.rs"]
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
    /// Start a protected declaration for an APNAP-eligible capture chosen by
    /// its authenticated chooser. Return no request when no target survives.
    pub fn open_trigger_targets(
        &mut self,
        chooser: SeatId,
        index: usize,
    ) -> Result<Option<PriorityPrompt>> {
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
            self.require_ordinary_trigger_targets(index)?;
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
        match ballot.bind(&self.rules.triggers, &context, observer, chooser, response)? {
            TriggerTargetChoice::Accepted(accepted) => {
                self.require_ordinary_trigger_targets(request.index)?;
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
            TriggerTargetChoice::Announce(announcement) => {
                if announcement.accepted {
                    self.require_ordinary_trigger_targets(request.index)?;
                }
                let chain = self.place_trigger(chooser, request.index, announcement)?;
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
        self.deck_inspection
            .as_ref()
            .and_then(|inspection| inspection.visibility(seat, entity, location.zone))
            .or_else(|| {
                self.information_view()
                    .visibility(seat, entity, location, zone)
            })
            .or_else(|| self.predict.visibility(seat, entity, location, zone))
    }

    fn trigger_target_context<'a, H>(&'a self, view: &'a H) -> TriggerTargetContext<'a, H> {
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

    fn require_ordinary_trigger_targets(&self, index: usize) -> Result<()> {
        let capture = self
            .pending_triggers
            .get(index)
            .ok_or(TriggerTargetError::StaleRequest)?;
        let deflect = pack_symbol(self.pack, "keyword", "Deflect")
            .ok_or(MatchError::MissingSymbol("Deflect"))?;
        let view = self.view();
        let offers = self
            .rules
            .triggers
            .target_offers(capture, &view, &TargetBindings::new())?;
        for &target in offers.iter().flat_map(|offer| &offer.candidates) {
            if entity_visible_to(
                &self.entry.world,
                capture.chooser,
                target,
                |seat, entity, location, zone| {
                    self.private_visibility(seat, entity, location, zone)
                },
            ) && view.controlled_by(target, capture.origin.actor) != Some(true)
                && view.has_keyword(target, deflect) != Some(false)
            {
                // A taxed target opens a separate payment decision in V136.
                return Err(TriggerTargetError::Unsupported.into());
            }
        }
        Ok(())
    }

    fn publish_trigger_targets(&mut self, ballot: TriggerTargetBallot) -> Result<PriorityPrompt> {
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
