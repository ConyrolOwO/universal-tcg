//! Match-owned priority continuation for immediate scoped Legend resources.

use crate::{
    deployment::{DeploymentAcceleration, DeploymentResourceOption, PendingDeploymentResources},
    hidden::HideChoice,
    legend_resources::{AddedLegendResource, LegendResourceAction},
};

use super::*;

#[cfg(test)]
mod tests;

pub const CONTINUE_DEPLOYMENT_PAYMENT: u16 = 0x261;

#[derive(Clone, Copy)]
enum PendingPermanentResources {
    Deploy(PendingDeploymentResources),
    Hide(HideChoice),
}

impl PendingPermanentResources {
    fn actor(self) -> SeatId {
        match self {
            Self::Deploy(pending) => pending.actor(),
            Self::Hide(choice) => choice.actor,
        }
    }
}

#[derive(Clone)]
pub(super) struct DeploymentResourceBallot {
    request: NonZeroU32,
    window: Window,
    pending: PendingPermanentResources,
    options: Vec<DeploymentResourceOption>,
    actions: Vec<tcg_core::observation::ActionSpec>,
}

impl DeploymentResourceBallot {
    pub(super) fn source_and_destination(&self) -> (EntityRef, ZoneId) {
        match self.pending {
            PendingPermanentResources::Deploy(pending) => {
                let choice = pending.choice();
                (choice.source, choice.destination)
            }
            PendingPermanentResources::Hide(choice) => (choice.source, choice.site),
        }
    }

    pub(super) fn actor(&self) -> SeatId {
        self.pending.actor()
    }

    pub(super) const fn request(&self) -> NonZeroU32 {
        self.request
    }

    fn projection(&self) -> ProjectionBallot<'_> {
        ProjectionBallot {
            active: self.actor(),
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        actor: SeatId,
        response: PriorityResponse,
    ) -> std::result::Result<DeploymentResourceOption, BallotError> {
        if response.request != self.request {
            return Err(BallotError::StaleRequest);
        }
        let view = cache.observe_view();
        if actor != self.actor() || actor != view.viewer {
            return Err(BallotError::WrongSeat);
        }
        let index = usize::from(response.option);
        let action = self.actions.get(index).ok_or(BallotError::InvalidOption)?;
        let candidate = view
            .candidates
            .filter(|candidates| {
                candidates.len() == self.actions.len()
                    && view.choice_schema == Some(ChoiceSchema::Option)
            })
            .and_then(|candidates| candidates.get(index))
            .ok_or(BallotError::StaleProjection)?;
        let subject = candidate
            .subject
            .and_then(|handle| cache.resolve_handle(world, handle));
        let target = candidate
            .target
            .and_then(|handle| cache.resolve_handle(world, handle));
        let current = view
            .cards
            .first()
            .is_some_and(|card| cache.resolve_handle(world, card.handle).is_some());
        if !current
            || candidate.kind != action.kind
            || candidate.aux != action.aux
            || subject != action.subject
            || candidate.subject.is_some() != action.subject.is_some()
            || target != action.target
            || candidate.target.is_some() != action.target.is_some()
        {
            return Err(BallotError::StaleProjection);
        }
        Ok(self.options[index])
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn activate_legend_resource(
        &mut self,
        actor: SeatId,
        action: LegendResourceAction,
    ) -> Result<AddedLegendResource> {
        self.require_no_pending_triggers()?;
        let (history, priority) = self.turn.history_and_priority();
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history,
                resources: None,
                facts: &self.facts,
            },
        };
        let added = self.rules.deployment.legend_resources().commit(
            &mut self.entry.world,
            &mut self.resources,
            priority,
            actor,
            action,
            &board,
        )?;
        self.capture_resource_activation(&added)?;
        Ok(added)
    }

    pub(super) fn capture_resource_activation(
        &mut self,
        added: &AddedLegendResource,
    ) -> Result<()> {
        let Some((mut state, location)) = added.consumed else {
            return self.capture_orientation_change(added.actor, added.source);
        };
        state.orientation = crate::turn::EXHAUSTED;
        let before = LkiSnapshot {
            entity: added.source,
            state,
            location,
            derived: None,
        };
        let trash = self
            .zones()
            .owned(state.owner, SeatZone::Trash)
            .ok_or(BallotError::WrongSeat)?;
        self.observe_board_departure(location.zone, trash, None)?;
        self.capture_board_exit(added.actor, before, trash)?;
        if let Some(kind) = self.event_kind("gear_dies") {
            let event = Event {
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: added.source,
                        controller: state.controller,
                    }),
                    from: Some(location.zone),
                    to: Some(trash),
                    ..Committed::default()
                },
                lki: vec![before],
                ..board_event(kind, state.controller, None)
            };
            self.capture_death_event(
                &event,
                crate::combat_apply::UnitBeforeCombatEvent {
                    lki: before,
                    marked: 0,
                    traits: 0,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn capture_orientation_change(
        &mut self,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<()> {
        if let Some(kind) = self.event_kind("orientation_changed")
            && let Some(controller) = self.controller(source)
        {
            let mut event = board_event(kind, actor, None);
            event.payload.subject = Some(TriggerSubject {
                object: source,
                controller,
            });
            self.capture_event(&event, |_, _| 0)?;
        }
        Ok(())
    }

    pub(super) fn clear_legend_resources(&mut self) -> Result<()> {
        self.rules
            .deployment
            .legend_resources()
            .clear_turn(&mut self.resources)?;
        Ok(())
    }

    pub(super) fn deployment_resources(&self) -> Option<&DeploymentResourceBallot> {
        match &self.projected_choice {
            ProjectedChoice::DeploymentResources(ballot)
                if ballot.window == self.turn.priority().window()
                    && self.pending_triggers.is_empty() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn select_deployment(
        &mut self,
        choice: DeploymentChoice,
        acceleration: Option<DeploymentAcceleration>,
    ) -> Result<PrioritySubmission> {
        if let Some(request) = self.prepare_deployment_resources(choice, acceleration)? {
            return Ok(PrioritySubmission::DeploymentResources(request));
        }
        self.complete_deployment_selection(choice, acceleration)
    }

    fn prepare_deployment_resources(
        &mut self,
        choice: DeploymentChoice,
        acceleration: Option<DeploymentAcceleration>,
    ) -> Result<Option<NonZeroU32>> {
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let context = DeploymentContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            runes: &self.rules.runes,
            board: &board,
        };
        let Some(pending) = self.rules.deployment.selected_resource_payment(
            &context,
            self.turn.priority(),
            choice,
            acceleration,
        )?
        else {
            return Ok(None);
        };
        let request = self.next_priority_request()?;
        self.project_deployment_resources(PendingPermanentResources::Deploy(pending), request)?;
        Ok(Some(request))
    }

    pub(super) fn select_hide(&mut self, choice: HideChoice) -> Result<PrioritySubmission> {
        if self.hide_resource_activations(choice.actor)?.is_empty() {
            let receipt = self.hide(choice)?;
            self.invalidate_priority_ballot();
            return Ok(PrioritySubmission::Hide(receipt));
        }
        let request = self.next_priority_request()?;
        self.project_deployment_resources(PendingPermanentResources::Hide(choice), request)?;
        Ok(PrioritySubmission::DeploymentResources(request))
    }

    fn project_deployment_resources(
        &mut self,
        pending: PendingPermanentResources,
        request: NonZeroU32,
    ) -> Result<()> {
        let options = self.deployment_resource_options(pending, pending.actor())?;
        let actions = options
            .iter()
            .map(|choice| match choice {
                DeploymentResourceOption::Activate(action) => action.projection(),
                DeploymentResourceOption::Continue => tcg_core::observation::ActionSpec {
                    kind: CONTINUE_DEPLOYMENT_PAYMENT,
                    ..Default::default()
                },
            })
            .collect();
        let ballot = DeploymentResourceBallot {
            request,
            window: self.turn.priority().window(),
            pending,
            options,
            actions,
        };
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::DeploymentResources(ballot);
        Ok(())
    }

    fn deployment_resource_options(
        &mut self,
        pending: PendingPermanentResources,
        actor: SeatId,
    ) -> Result<Vec<DeploymentResourceOption>> {
        let pending = match pending {
            PendingPermanentResources::Deploy(pending) => pending,
            PendingPermanentResources::Hide(choice) => {
                let activations = self.hide_resource_activations(actor)?;
                let mut options: Vec<_> = activations
                    .into_iter()
                    .map(DeploymentResourceOption::Activate)
                    .collect();
                if self.can_hide(choice) {
                    options.push(DeploymentResourceOption::Continue);
                }
                return Ok(options);
            }
        };
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        Ok(self.rules.deployment.resource_payment_options(
            &DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            &pending,
            actor,
        )?)
    }

    fn complete_deployment_selection(
        &mut self,
        choice: DeploymentChoice,
        acceleration: Option<DeploymentAcceleration>,
    ) -> Result<PrioritySubmission> {
        // Offer only object payments affordable with the resources now held.
        // A unit killed to pay this price cannot fund its own deployment (357).
        if !choice.accelerate
            && let Some(request) = self.offer_deployment_object(choice)?
        {
            return Ok(PrioritySubmission::DeploymentObject(request));
        }
        if let Some(pending) = self.quote_deployment_payment(choice, acceleration)? {
            let request = self.next_priority_request()?;
            self.rebuild_observers(None)?;
            self.priority_sequence = request.get();
            self.projected_choice = ProjectedChoice::DeploymentPayment { request, pending };
            Ok(PrioritySubmission::DeploymentPayment(request))
        } else {
            Ok(PrioritySubmission::Deployment(
                self.deploy_selected(choice, acceleration)?,
            ))
        }
    }

    pub fn submit_deployment_resources(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<PrioritySubmission> {
        let ballot = self
            .deployment_resources()
            .ok_or(BallotError::StaleRequest)?;
        let observer = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let option = ballot.bind(&self.entry.world, observer, actor, response)?;
        let pending = ballot.pending;
        if !self
            .deployment_resource_options(pending, actor)?
            .contains(&option)
        {
            return Err(BallotError::InvalidOption.into());
        }
        match option {
            DeploymentResourceOption::Activate(action) => {
                let request = self.next_priority_request()?;
                let receipt = self.activate_legend_resource(actor, action)?;
                self.project_deployment_resources(pending, request)?;
                Ok(PrioritySubmission::LegendResource(receipt))
            }
            DeploymentResourceOption::Continue => match pending {
                PendingPermanentResources::Deploy(pending) => {
                    self.complete_deployment_selection(pending.choice(), pending.acceleration())
                }
                PendingPermanentResources::Hide(choice) => {
                    let receipt = self.hide(choice)?;
                    self.invalidate_priority_ballot();
                    Ok(PrioritySubmission::Hide(receipt))
                }
            },
        }
    }
}
