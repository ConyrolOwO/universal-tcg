use tcg_ir::{
    replacement_spec::TurnReplacement,
    vm::{ChoiceKind, ChoiceRequest},
};

use crate::{
    battlefield_effects::{
        BoardDeparture, DeathBatch, DeathProgress, DeathReceipt, DeathTurn,
        OrdinaryBattlefieldEffects, PendingDeaths,
    },
    deployment::PendingDeploymentDestroy,
    history::MovedUnitCandidate,
    spells::PendingSpellDestroy,
};

use super::*;

const DEATH_PAYLOAD: ResumePayload = {
    let mut bytes = [0; 64];
    bytes[0] = b'D';
    ResumePayload(bytes)
};

#[derive(Clone, Copy)]
enum RequestSource {
    Effect(u64),
    Cleanup(ChainId),
    CardCost,
}

#[derive(Clone)]
pub(super) enum PaidCardDestroy {
    Spell(PendingSpellDestroy),
    Deployment(PendingDeploymentDestroy),
}

impl PaidCardDestroy {
    fn source_and_target(&self) -> (SeatId, EntityRef, EntityRef) {
        match self {
            Self::Spell(paid) => {
                let option = paid.option();
                (option.actor, option.source, paid.target())
            }
            Self::Deployment(paid) => {
                let choice = paid.choice();
                (choice.actor, choice.source, paid.target())
            }
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct Resolution {
    registrations: Vec<TurnReplacement>,
    hourglass_order: Vec<EntityRef>,
    pending: Option<PendingDeaths>,
    request: Option<(NonZeroU32, RequestSource)>,
    card_cost: Option<PaidCardDestroy>,
    needs_sweep: Option<SeatId>,
}

impl Resolution {
    pub(super) fn clear_turn_registrations(&mut self) {
        self.registrations.clear();
    }

    pub(super) fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn waiting_spell_cost(&self) -> bool {
        matches!(self.card_cost, Some(PaidCardDestroy::Spell(_)))
    }

    pub(super) fn waiting_deployment_cost(&self) -> bool {
        matches!(self.card_cost, Some(PaidCardDestroy::Deployment(_)))
    }

    pub(super) fn waiting_card_cost(&self) -> bool {
        self.card_cost.is_some()
    }

    pub(super) fn affects_lethality(&mut self, actor: SeatId) {
        self.needs_sweep = Some(actor);
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn register_entry_for_board_effects(&mut self, entry: EnteredDeployment) {
        let definition = &self.pack.cards[entry.definition.0 as usize];
        let card = &self.pack.strings[definition.card_id.to_native() as usize];
        if card.as_str() == "riftbound:zhonya-s-hourglass" {
            let order = &mut self.board_resolution.hourglass_order;
            order.retain(|source| self.entry.world.resolve_entity(*source).is_some());
            order.push(entry.object);
        }
    }

    pub(super) fn death_prompt(&self) -> Option<(NonZeroU32, &PendingDeaths)> {
        let (request, _) = self.board_resolution.request?;
        Some((request, self.board_resolution.pending.as_ref()?))
    }

    pub(super) fn sync_vm_death_prompt(&mut self, progress: &Progress) -> Result<()> {
        let Progress::NeedChoice(ballot) = progress else {
            return Ok(());
        };
        if self.board_resolution.pending.is_none() {
            return Ok(());
        }
        if self
            .board_resolution
            .request
            .is_some_and(|(_, source)| matches!(source, RequestSource::Effect(ticket) if ticket == ballot.ticket))
        {
            return Ok(());
        }
        self.issue_death_request(RequestSource::Effect(ballot.ticket))
    }

    /// Only the controller selected by the rules may answer the current choice.
    pub fn submit_death_replacement(
        &mut self,
        actor: SeatId,
        answer: PriorityResponse,
    ) -> Result<ChainProgress> {
        let source = self.check_death_response(actor, answer)?;
        let index = usize::from(answer.option);
        match source {
            RequestSource::Effect(ticket) => {
                self.resume_effect(ticket, actor, &ChoiceAnswer::Mode(u32::from(answer.option)))
            }
            RequestSource::Cleanup(id) => {
                if self.turn.priority().window() != Window::CleaningUp(id) {
                    return Err(BallotError::StaleRequest.into());
                }
                match self.continue_deaths(index)? {
                    DeathProgress::Applied(receipt) => self.commit_death_receipt(&receipt)?,
                    DeathProgress::Awaiting(next) => {
                        self.board_resolution.pending = Some(next);
                        self.issue_death_request(RequestSource::Cleanup(id))?;
                    }
                }
                Ok(ChainProgress::CleaningUp { id, entered: None })
            }
            RequestSource::CardCost => Err(BallotError::StaleRequest.into()),
        }
    }

    pub fn submit_spell_cost_replacement(
        &mut self,
        actor: SeatId,
        answer: PriorityResponse,
    ) -> Result<PrioritySubmission> {
        if !self.board_resolution.waiting_spell_cost() {
            return Err(BallotError::StaleRequest.into());
        }
        self.submit_card_cost_replacement(actor, answer)
    }

    pub fn submit_deployment_cost_replacement(
        &mut self,
        actor: SeatId,
        answer: PriorityResponse,
    ) -> Result<PrioritySubmission> {
        if !self.board_resolution.waiting_deployment_cost() {
            return Err(BallotError::StaleRequest.into());
        }
        self.submit_card_cost_replacement(actor, answer)
    }

    fn submit_card_cost_replacement(
        &mut self,
        actor: SeatId,
        answer: PriorityResponse,
    ) -> Result<PrioritySubmission> {
        if !matches!(
            self.check_death_response(actor, answer)?,
            RequestSource::CardCost
        ) {
            return Err(BallotError::StaleRequest.into());
        }
        let next = self.continue_deaths(usize::from(answer.option))?;
        let paid = self
            .board_resolution
            .card_cost
            .take()
            .expect("active card cost");
        self.continue_card_cost_death(paid, next)
    }

    fn check_death_response(
        &self,
        actor: SeatId,
        answer: PriorityResponse,
    ) -> Result<RequestSource> {
        let (request, pending) = self.death_prompt().ok_or(BallotError::StaleRequest)?;
        if request != answer.request {
            return Err(BallotError::StaleRequest.into());
        }
        if actor != pending.chooser() {
            return Err(BallotError::WrongSeat.into());
        }
        Ok(self.board_resolution.request.expect("active request").1)
    }

    pub(super) fn begin_card_cost_death(
        &mut self,
        paid: PaidCardDestroy,
        pools_before: ResourcePools,
    ) -> Result<PrioritySubmission> {
        let (actor, source, target) = paid.source_and_target();
        let next = self
            .begin_deaths(DeathBatch::Destroy {
                actor,
                source: Some(source),
                cards: &[target],
            })
            .inspect_err(|_| self.resources = pools_before)?;
        self.invalidate_priority_ballot();
        self.continue_card_cost_death(paid, next)
    }

    fn continue_card_cost_death(
        &mut self,
        paid: PaidCardDestroy,
        next: DeathProgress,
    ) -> Result<PrioritySubmission> {
        match next {
            DeathProgress::Applied(receipt) => {
                self.commit_death_receipt(&receipt)?;
                let submission = match paid {
                    PaidCardDestroy::Spell(cost) => PrioritySubmission::Spell(
                        self.announce_paid_spell_destroy(&cost, &receipt)?,
                    ),
                    PaidCardDestroy::Deployment(cost) => PrioritySubmission::Deployment(
                        self.announce_paid_deployment_destroy(&cost, &receipt)?,
                    ),
                };
                self.rebuild_observers(None)?;
                Ok(submission)
            }
            DeathProgress::Awaiting(pending) => {
                self.issue_death_request(RequestSource::CardCost)?;
                self.board_resolution.pending = Some(pending);
                self.board_resolution.card_cost = Some(paid);
                let (request, _) = self
                    .board_resolution
                    .request
                    .expect("issued card cost request");
                self.rebuild_observers(None)?;
                Ok(if self.board_resolution.waiting_deployment_cost() {
                    PrioritySubmission::DeploymentCostReplacement(request)
                } else {
                    PrioritySubmission::SpellCostReplacement(request)
                })
            }
        }
    }

    pub(super) fn resolve_board_intent(
        &mut self,
        origin: Origin,
        intent: &VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        if let VmIntent::Destroy { cards } = intent {
            let next = self
                .begin_deaths(DeathBatch::Destroy {
                    actor: origin.actor,
                    source: Some(origin.source),
                    cards,
                })
                .map_err(host_error)?;
            return self.resolve_death_effect(next);
        }
        if let VmIntent::RegisterTurnReplacement(registration) = intent {
            let count = if self.is_live(registration.subject) {
                self.board_resolution
                    .registrations
                    .push(registration.bind(origin, u64::from(self.turn.turn())));
                1
            } else {
                0
            };
            return Ok(HostStep::Complete(applied(count, None)));
        }
        let receipt = self
            .rules
            .battlefield_effects
            .apply(
                &mut CombatState {
                    world: &mut self.entry.world,
                    facts: &mut self.facts,
                    model: &self.board,
                    history: self.turn.history(),
                    pools: Some(&self.resources),
                },
                origin.actor,
                intent,
                &OrdinaryBattlefieldEffects,
            )
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        if !receipt.marks.is_empty() || !receipt.departures.is_empty() {
            self.board_resolution.needs_sweep = Some(origin.actor);
        }
        for exit in &receipt.departures {
            self.observe_board_departure(
                exit.draft.before.lki.location.zone,
                exit.draft.destination,
                exit.arrived,
            )
            .map_err(host_error)?;
            self.capture_board_exit(
                exit.draft.actor,
                exit.draft.before.lki,
                exit.draft.destination,
            )
            .map_err(host_error)?;
        }
        Ok(HostStep::Complete(receipt.vm_outcome()))
    }

    pub(super) fn resume_board_intent(
        &mut self,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        if payload != DEATH_PAYLOAD {
            return Err(VmError::InvalidChoice);
        }
        let ChoiceAnswer::Mode(index) = answer else {
            return Err(VmError::InvalidChoice);
        };
        let next = self.continue_deaths(*index as usize).map_err(host_error)?;
        self.resolve_death_effect(next)
    }

    fn resolve_death_effect(
        &mut self,
        result: DeathProgress,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        match result {
            DeathProgress::Applied(receipt) => {
                let outcome = receipt.vm_outcome();
                if !receipt.original.departures.is_empty() || !receipt.replacements.is_empty() {
                    self.board_resolution.needs_sweep = Some(self.turn.active());
                }
                self.commit_death_receipt(&receipt).map_err(host_error)?;
                Ok(HostStep::Complete(outcome))
            }
            DeathProgress::Awaiting(pending) => {
                let player = pending.chooser();
                let count = pending.options_for(player).len();
                self.board_resolution.pending = Some(pending);
                Ok(HostStep::NeedChoice {
                    request: ChoiceRequest {
                        player,
                        kind: ChoiceKind::Modes {
                            candidates: (0..count as u32).collect(),
                        },
                    },
                    payload: DEATH_PAYLOAD,
                })
            }
        }
    }

    pub(super) fn sweep_board_lethal(&mut self) -> Result<bool> {
        if self.board_resolution.pending.is_some() {
            return Ok(false);
        }
        let Some(actor) = self.board_resolution.needs_sweep else {
            return Ok(true);
        };
        loop {
            match self.begin_deaths(DeathBatch::Cleanup { actor })? {
                DeathProgress::Awaiting(pending) => {
                    let Window::CleaningUp(id) = self.turn.priority().window() else {
                        return Err(MatchError::Window(self.turn.priority().window()).into());
                    };
                    self.board_resolution.pending = Some(pending);
                    self.issue_death_request(RequestSource::Cleanup(id))?;
                    return Ok(false);
                }
                DeathProgress::Applied(receipt) => {
                    if receipt.original.departures.is_empty() && receipt.replacements.is_empty() {
                        self.board_resolution.needs_sweep = None;
                        return Ok(true);
                    }
                    self.commit_death_receipt(&receipt)?;
                }
            }
        }
    }

    fn begin_deaths(&mut self, batch: DeathBatch<'_>) -> Result<DeathProgress> {
        let context = DeathTurn {
            active: self.turn.active(),
            turn: u64::from(self.turn.turn()),
            registrations: &self.board_resolution.registrations,
            hourglass_order: &self.board_resolution.hourglass_order,
        };
        Ok(self.rules.battlefield_effects.begin_deaths(
            &mut CombatState {
                world: &mut self.entry.world,
                facts: &mut self.facts,
                model: &self.board,
                history: self.turn.history(),
                pools: Some(&self.resources),
            },
            batch,
            context,
            &OrdinaryBattlefieldEffects,
        )?)
    }

    fn continue_deaths(&mut self, index: usize) -> Result<DeathProgress> {
        let pending = self
            .board_resolution
            .pending
            .as_ref()
            .ok_or(MatchError::PendingDeathReplacement)?;
        let actor = pending.chooser();
        let choice = *pending
            .options_for(actor)
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let context = DeathTurn {
            active: self.turn.active(),
            turn: u64::from(self.turn.turn()),
            registrations: &self.board_resolution.registrations,
            hourglass_order: &self.board_resolution.hourglass_order,
        };
        Ok(self.rules.battlefield_effects.resume_deaths(
            &mut CombatState {
                world: &mut self.entry.world,
                facts: &mut self.facts,
                model: &self.board,
                history: self.turn.history(),
                pools: Some(&self.resources),
            },
            context,
            &OrdinaryBattlefieldEffects,
            pending,
            actor,
            choice,
        )?)
    }

    fn issue_death_request(&mut self, source: RequestSource) -> Result<()> {
        let request = self.next_priority_request()?;
        self.priority_sequence = request.get();
        self.board_resolution.request = Some((request, source));
        Ok(())
    }

    fn commit_death_receipt(&mut self, receipt: &DeathReceipt) -> Result<()> {
        self.board_resolution.pending = None;
        self.board_resolution.request = None;
        self.board_resolution
            .registrations
            .retain(|registration| !receipt.consumed_registrations.contains(registration));
        for exit in &receipt.original.departures {
            self.observe_board_departure(
                exit.draft.before.lki.location.zone,
                exit.draft.destination,
                exit.arrived,
            )?;
            self.capture_board_exit(
                exit.draft.actor,
                exit.draft.before.lki,
                exit.draft.destination,
            )?;
        }
        for replaced in &receipt.replacements {
            self.observe_board_departure(
                replaced.before.lki.location.zone,
                replaced.destination,
                replaced.arrived,
            )?;
            if let Some(gear) = replaced.gear_death {
                self.capture_board_exit(
                    gear.draft.actor,
                    gear.draft.before.lki,
                    gear.draft.destination,
                )?;
            }
        }
        for event in receipt.original.death_events() {
            self.record_death_move(event.payload)?;
            let before = event.payload.draft.before;
            let captured = Event {
                kind: event.kind,
                intent_kind: event.intent_kind,
                actor: event.actor,
                audience: event.audience,
                timing: event.timing,
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: before.lki.entity,
                        controller: before.controller(),
                    }),
                    from: Some(before.lki.location.zone),
                    to: Some(event.payload.draft.destination),
                    completed: None,
                },
                lki: event.lki,
            };
            self.capture_death_event(&captured, before)?;
        }
        Ok(())
    }

    fn record_death_move(&mut self, departure: BoardDeparture) -> Result<()> {
        let before = departure.draft.before;
        self.turn.history_mut().record_move(
            self.pack,
            &self.entry.world,
            MovedUnitCandidate {
                before: tcg_core::EntityState {
                    controller: before.controller(),
                    ..before.lki.state
                },
                from: before.lki.location.zone,
                to: departure.draft.destination,
            },
        )?;
        Ok(())
    }
}

fn host_error(error: Box<dyn Error + Send + Sync>) -> VmError {
    VmError::HostFailure(error.to_string())
}
