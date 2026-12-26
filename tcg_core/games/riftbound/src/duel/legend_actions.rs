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
    Hide(HideChoice, bool),
}

impl PendingPermanentResources {
    fn actor(self) -> SeatId {
        match self {
            Self::Deploy(pending) => pending.actor(),
            Self::Hide(choice, _) => choice.actor,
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
            PendingPermanentResources::Hide(choice, _) => (choice.source, choice.site),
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
            || candidate.flags != action.flags
            || candidate.cost_ref != action.cost_ref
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
    // Digits are local to each new authenticated ballot. Each subdivision
    // covers its entire parent interval and holds priority without committing.
    pub(super) fn select_resource_amount(
        &mut self,
        actor: SeatId,
        action: LegendResourceAction,
        first: u32,
        last: u32,
    ) -> Result<PrioritySubmission> {
        use crate::legend_resources::{ActivationCredit, DIRECT_AMOUNTS};
        let request = self.next_priority_request()?;
        let mut ballot = PriorityBallot::new(
            request,
            actor,
            self.turn.priority().window(),
            std::mem::take(&mut self.priority_buffers),
        );
        let step = (last - first + 1).div_ceil(DIRECT_AMOUNTS);
        for (index, start) in (first..=last).step_by(step as usize).enumerate() {
            let end = last.min(start + step - 1);
            let credit = if step == 1 {
                ActivationCredit::Exchange(start)
            } else {
                ActivationCredit::AmountRange {
                    first: start,
                    last: end,
                    index: u16::try_from(index)?,
                }
            };
            ballot.push(PriorityAction::LegendResource(action.with_value(credit)))?;
        }
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = request.get();
        self.replace_priority_projection(ProjectedChoice::Priority {
            turn: self.turn.turn(),
            ballot,
            spell_gaps: Vec::new(),
            standard: false,
        });
        Ok(PrioritySubmission::ResourceAmount(request))
    }
}

#[derive(Clone, Copy)]
pub(super) struct PreResourceSnapshot {
    derived: Option<tcg_core::derived::DerivedEntity>,
    buffs: i32,
    traits: u128,
    token: bool,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn pre_resource_snapshot(&self, source: EntityRef) -> PreResourceSnapshot {
        let view = self.view();
        PreResourceSnapshot {
            derived: view.effective(source),
            buffs: self
                .rules
                .symbols
                .ctr_buff
                .and_then(|counter| view.counter(source, counter))
                .unwrap_or(0),
            traits: view.active_traits(source).unwrap_or(0),
            token: view.is_token(source) == Some(true),
        }
    }

    pub(super) fn activate_legend_resource(
        &mut self,
        actor: SeatId,
        action: LegendResourceAction,
    ) -> Result<AddedLegendResource> {
        self.require_no_pending_triggers()?;
        let prior = self.pre_resource_snapshot(action.source);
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
        self.capture_resource_activation(&added, prior)?;
        Ok(added)
    }

    pub(super) fn capture_resource_activation(
        &mut self,
        added: &AddedLegendResource,
        prior: PreResourceSnapshot,
    ) -> Result<()> {
        let during_payment = matches!(
            self.projected_choice,
            ProjectedChoice::DeploymentResources(_) | ProjectedChoice::SpellResources { .. }
        );
        let start = self.pending_triggers.len();
        self.capture_immediate_events(added, prior)?;
        // CR 430.2a: the interrupted declaration resumes before triggered
        // abilities may be placed. Retain their capture-time facts and LKI.
        if during_payment {
            self.payment_triggers
                .extend(self.pending_triggers.drain(start..));
        }
        Ok(())
    }

    fn capture_immediate_events(
        &mut self,
        added: &AddedLegendResource,
        prior: PreResourceSnapshot,
    ) -> Result<()> {
        let Some((mut state, location)) = added.consumed else {
            self.capture_gear_activation(added.actor, added.source)?;
            return self.capture_orientation_change(added.actor, added.source);
        };
        state.orientation = crate::turn::EXHAUSTED;
        let before = LkiSnapshot {
            entity: added.source,
            state,
            location,
            derived: prior.derived,
        };
        self.capture_gear_use(added.actor, added.source, Some(before))?;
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
                ..self.caused_board_event(kind, state.controller, None, Some(added.source))
            };
            self.capture_death_event(
                &event,
                crate::combat_apply::UnitBeforeCombatEvent {
                    lki: before,
                    marked: 0,
                    buffs: prior.buffs,
                    traits: prior.traits,
                    token: prior.token,
                },
            )?;
        }
        Ok(())
    }

    // Activation is observed at finalization, even if a cost consumed the
    // source or the resulting ability will later be countered.
    pub(super) fn capture_gear_activation(
        &mut self,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<()> {
        self.capture_gear_use(actor, source, None)
    }

    fn capture_gear_use(
        &mut self,
        actor: SeatId,
        source: EntityRef,
        before: Option<LkiSnapshot>,
    ) -> Result<()> {
        if let Some(kind) = self.event_kind("gear_activated")
            && let Some(gear) = self.rules.symbols.card_type_gear
            && let Some(state) = before
                .as_ref()
                .map(|s| &s.state)
                .or_else(|| self.world().entity(source.entity))
            && crate::has_type(&self.pack.cards[state.definition.0 as usize], gear)
        {
            self.facts.activated_gear[usize::from(actor.index())] = true;
            let mut event = self.caused_board_event(kind, actor, None, Some(source));
            event.lki.extend(before);
            event.payload.subject = Some(TriggerSubject {
                object: source,
                controller: actor,
            });
            self.capture_event(&event, |_, _| 0)?;
        }
        Ok(())
    }

    // Observe a single committed batch. Three separate exhaustions are not a batch.
    pub(super) fn capture_exhaust_batch(
        &mut self,
        actor: SeatId,
        targets: impl IntoIterator<Item = EntityRef>,
    ) -> Result<()> {
        let Some(kind) = self.event_kind("exhaust_three_allies") else {
            return Ok(());
        };
        let Some(unit) = self.rules.symbols.card_type_unit else {
            return Ok(());
        };
        let mut seen = Vec::new();
        for target in targets {
            if self.controller(target) == Some(actor)
                && self.has_card_type(target, unit) == Some(true)
                && !seen.contains(&target)
            {
                seen.push(target);
                if seen.len() == 3 {
                    self.capture_event(
                        &self.caused_board_event(kind, actor, None, seen.first().copied()),
                        |_, _| 0,
                    )?;
                    break;
                }
            }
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
            let mut event = self.caused_board_event(kind, actor, None, Some(source));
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
        let selected = {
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
            self.rules.deployment.begin_selected_deployment(
                &context,
                self.turn.priority(),
                choice,
                acceleration,
            )?
        };
        match selected {
            crate::deployment::SelectedDeployment::Resources(pending) => {
                let request = self.next_priority_request()?;
                self.project_deployment_resources(
                    PendingPermanentResources::Deploy(pending),
                    request,
                )?;
                Ok(PrioritySubmission::DeploymentResources(request))
            }
            crate::deployment::SelectedDeployment::ObjectCost => {
                self.complete_deployment_selection(choice, acceleration)
            }
            crate::deployment::SelectedDeployment::OptionalPayment(pending) => {
                let request = self.next_priority_request()?;
                self.rebuild_observers(None)?;
                self.priority_sequence = request.get();
                self.projected_choice = ProjectedChoice::DeploymentPayment { request, pending };
                Ok(PrioritySubmission::DeploymentPayment(request))
            }
            crate::deployment::SelectedDeployment::Ready(plan) => {
                self.require_no_pending_triggers()?;
                let actor = choice.actor;
                let ordinal = self.next_ordinal(actor)?;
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
                let id = self.rules.deployment.commit_prepared(
                    &mut DeploymentContext {
                        world: &mut self.entry.world,
                        pools: &mut self.resources,
                        runes: &self.rules.runes,
                        board: &board,
                    },
                    priority,
                    choice,
                    *plan,
                )?;
                self.record_announced(actor, id, ordinal)?;
                self.invalidate_priority_ballot();
                Ok(PrioritySubmission::Deployment(id))
            }
        }
    }

    pub(super) fn select_hide(
        &mut self,
        choice: HideChoice,
        energy: bool,
    ) -> Result<PrioritySubmission> {
        if self
            .hide_resource_activations(choice.actor, energy)?
            .is_empty()
        {
            let receipt = self.hide_priced(choice, energy)?;
            self.invalidate_priority_ballot();
            return Ok(PrioritySubmission::Hide(receipt));
        }
        let request = self.next_priority_request()?;
        self.project_deployment_resources(
            PendingPermanentResources::Hide(choice, energy),
            request,
        )?;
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
            PendingPermanentResources::Hide(choice, energy) => {
                let activations = self.hide_resource_activations(actor, energy)?;
                let mut options: Vec<_> = activations
                    .into_iter()
                    .map(DeploymentResourceOption::Activate)
                    .collect();
                if self.can_hide(choice, energy) {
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
        if let Some(request) = self.offer_deployment_object(choice, acceleration)? {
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
                PendingPermanentResources::Hide(choice, energy) => {
                    let receipt = self.hide_priced(choice, energy)?;
                    self.invalidate_priority_ballot();
                    Ok(PrioritySubmission::Hide(receipt))
                }
            },
        }
    }
}
