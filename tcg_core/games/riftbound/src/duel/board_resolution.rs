use tcg_ir::{
    replacement_spec::TurnReplacement,
    vm::{ChoiceKind, ChoiceRequest},
};

use crate::{
    battlefield_effects::{
        BoardDeparture, BoardEffectReceipt, DeathBatch, DeathProgress, DeathReceipt, DeathTurn,
        PendingDeaths,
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
    AnnouncedBuff(ChainId),
    CardCost,
    TriggerCost,
    Combat,
}

#[derive(Clone)]
struct CombatChoice {
    showdown: ShowdownStart,
    roster: Vec<crate::combat::CombatUnit>,
    outcome: crate::combat::CombatOutcome,
    rules: crate::combat::AssignmentRules,
    selected: Vec<DeathChoice>,
}

impl CombatChoice {
    fn matches(&self, input: CombatInput<'_>) -> bool {
        self.showdown == input.showdown
            && self.roster == input.roster
            && &self.outcome == input.outcome
            && self.rules == input.rules
    }
}

#[derive(Clone)]
pub(super) enum PaidCardDestroy {
    Resource(AddedLegendResource, EntityRef),
    Equipment(Box<ActivatedGear>, crate::priority::Timing, EntityRef),
    Spell(PendingSpellDestroy),
    Deployment(Box<PendingDeploymentDestroy>),
}

impl PaidCardDestroy {
    fn source_and_target(&self) -> (SeatId, EntityRef, EntityRef) {
        match self {
            Self::Resource(added, object) => (added.actor, added.source, *object),
            Self::Equipment(item, _, victim) => (item.paid.actor, item.paid.source, *victim),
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

    fn source_and_targets(&self) -> (SeatId, EntityRef, Vec<EntityRef>) {
        match self {
            Self::Deployment(paid) => {
                let choice = paid.choice();
                (choice.actor, choice.source, paid.targets())
            }
            _ => {
                let (actor, source, target) = self.source_and_target();
                (actor, source, vec![target])
            }
        }
    }
}

#[derive(Clone)]
struct PaidTriggerDestroy {
    index: usize,
    prepared: PreparedTrigger,
}

#[derive(Clone, Default)]
pub(super) struct Resolution {
    registrations: Vec<TurnReplacement>,
    hourglass_order: Vec<EntityRef>,
    pending: Option<PendingDeaths>,
    request: Option<(NonZeroU32, RequestSource)>,
    card_cost: Option<PaidCardDestroy>,
    trigger_cost: Option<Box<PaidTriggerDestroy>>,
    needs_sweep: Option<SeatId>,
    // CR 429.5.c: damage must belong to the resolution immediately
    // preceding cleanup, not merely to an earlier effect this turn.
    spell_damage: Vec<(EntityRef, EventCause)>,
    effect_damage: Vec<(EntityRef, EventCause)>,
    combat_choice: Option<Box<CombatChoice>>,
}

impl Resolution {
    pub(super) fn pending_card_cost(&self) -> Option<(EntityRef, EntityRef)> {
        self.card_cost.as_ref().map(|paid| {
            let (_, source, target) = paid.source_and_target();
            (source, target)
        })
    }

    pub(super) fn pending_trigger_cost(&self) -> Option<&PreparedTrigger> {
        self.trigger_cost.as_ref().map(|cost| &cost.prepared)
    }

    pub(super) fn combat_turn(&self, active: SeatId, turn: u32) -> DeathTurn<'_> {
        DeathTurn {
            active,
            turn: u64::from(turn),
            registrations: &self.registrations,
            hourglass_order: &self.hourglass_order,
        }
    }

    pub(super) fn combat_choices(&self, input: CombatInput<'_>) -> Result<&[DeathChoice]> {
        if self.pending.is_some() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        let Some(choice) = &self.combat_choice else {
            return Ok(&[]);
        };
        if !choice.matches(input) {
            return Err(BallotError::StaleRequest.into());
        }
        Ok(&choice.selected)
    }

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
        matches!(
            self.card_cost,
            Some(
                PaidCardDestroy::Deployment(_)
                    | PaidCardDestroy::Resource(_, _)
                    | PaidCardDestroy::Equipment(..)
            )
        )
    }

    pub(super) fn waiting_card_cost(&self) -> bool {
        self.card_cost.is_some()
    }

    pub(super) fn waiting_trigger_cost(&self) -> bool {
        self.trigger_cost.is_some()
    }

    pub(super) fn affects_lethality(&mut self, actor: SeatId) {
        self.needs_sweep = Some(actor);
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn combat_can_replace_deaths(&self, roster: &[crate::combat::CombatUnit]) -> bool {
        !self.board_resolution.hourglass_order.is_empty()
            || !self.board_resolution.registrations.is_empty()
            || self
                .world()
                .members(self.zones().battlefield_cards)
                .unwrap_or_default()
                .iter()
                .any(|&id| {
                    self.world().entity(id).is_some_and(|state| {
                        self.rules
                            .battlefield_effects
                            .has_local_recall(state.definition)
                    })
                })
            || roster.iter().any(|unit| {
                self.world().resolve_entity(unit.unit).is_some_and(|state| {
                    self.rules
                        .battlefield_effects
                        .has_sacrifice_recall(state.definition)
                        || self
                            .rules
                            .battlefield_effects
                            .has_local_recall(state.definition)
                })
            })
            || (0..self.world().seat_count())
                .filter_map(SeatId::new)
                .any(|seat| {
                    self.zones()
                        .owned(seat, SeatZone::Legend)
                        .and_then(|legend| self.world().members(legend))
                        .is_some_and(|legends| {
                            legends.iter().any(|&id| {
                                self.world().entity(id).is_some_and(|state| {
                                    self.rules
                                        .battlefield_effects
                                        .has_legend_recall(state.definition)
                                })
                            })
                        })
                })
    }

    pub(super) fn suspend_combat_death(
        &mut self,
        input: CombatInput<'_>,
        pending: PendingDeaths,
    ) -> Result<()> {
        self.board_resolution.combat_choice.get_or_insert_with(|| {
            Box::new(CombatChoice {
                showdown: input.showdown,
                roster: input.roster.to_vec(),
                outcome: input.outcome.clone(),
                rules: input.rules,
                selected: Vec::new(),
            })
        });
        self.board_resolution.pending = Some(pending);
        self.issue_death_request(RequestSource::Combat)
    }

    pub(super) fn has_combat_death_choice(&self) -> bool {
        self.board_resolution.combat_choice.is_some()
    }

    pub(super) fn complete_combat_death_choices(&mut self) {
        self.board_resolution.combat_choice = None;
    }

    /// Record the selected replacement before retrying the same combat assignment.
    pub fn submit_combat_death_replacement(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<()> {
        if !matches!(
            self.check_death_response(actor, response)?,
            RequestSource::Combat
        ) || self.turn.priority().window() != Window::FinishShowdown
        {
            return Err(BallotError::StaleRequest.into());
        }
        let pending = self
            .board_resolution
            .pending
            .as_ref()
            .ok_or(BallotError::StaleRequest)?;
        let selected = *pending
            .options_for(actor)
            .get(usize::from(response.option))
            .ok_or(BallotError::InvalidOption)?;
        self.board_resolution
            .combat_choice
            .as_mut()
            .ok_or(BallotError::StaleRequest)?
            .selected
            .push(selected);
        self.board_resolution.pending = None;
        self.board_resolution.request = None;
        Ok(())
    }

    pub(super) fn register_entry_for_board_effects(&mut self, entry: EnteredDeployment) {
        if self.rules.damage.has_rule(entry.definition) && !self.damage_effects.credits.is_empty() {
            self.board_resolution.affects_lethality(entry.actor);
        }
        if self
            .rules
            .battlefield_effects
            .has_gear_recall(entry.definition)
        {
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
                    DeathProgress::Applied(receipt) => {
                        let sweep = self.causal.sweep_cause;
                        self.with_active_cause(sweep, |this| this.commit_death_receipt(&receipt))?;
                    }
                    DeathProgress::Awaiting(next) => {
                        self.board_resolution.pending = Some(next);
                        self.issue_death_request(RequestSource::Cleanup(id))?;
                    }
                }
                Ok(ChainProgress::CleaningUp { id, entered: None })
            }
            RequestSource::AnnouncedBuff(id) => {
                if self
                    .turn
                    .priority()
                    .chain()
                    .last()
                    .is_none_or(|entry| entry.id != id)
                {
                    return Err(BallotError::StaleRequest.into());
                }
                match self.continue_deaths(index)? {
                    DeathProgress::Applied(receipt) => {
                        self.commit_death_receipt(&receipt)?;
                        self.sweep_board_lethal_with(Some(source))?;
                    }
                    DeathProgress::Awaiting(next) => {
                        self.board_resolution.pending = Some(next);
                        self.issue_death_request(source)?;
                    }
                }
                self.rebuild_observers(None)?;
                Ok(ChainProgress::Announced(id))
            }
            RequestSource::CardCost | RequestSource::TriggerCost | RequestSource::Combat => {
                Err(BallotError::StaleRequest.into())
            }
        }
    }

    pub fn submit_trigger_cost_replacement(
        &mut self,
        actor: SeatId,
        answer: PriorityResponse,
    ) -> Result<TriggerTargetSubmission> {
        if !matches!(
            self.check_death_response(actor, answer)?,
            RequestSource::TriggerCost
        ) {
            return Err(BallotError::StaleRequest.into());
        }
        let mut next = self.clone();
        let deaths = next.continue_deaths(usize::from(answer.option))?;
        let paid = next
            .board_resolution
            .trigger_cost
            .take()
            .ok_or(BallotError::StaleRequest)?;
        let result = next.continue_trigger_cost_death(*paid, deaths)?;
        *self = next;
        Ok(result)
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
        let submission = self.continue_card_cost_death(paid, next)?;
        if let PrioritySubmission::Activation(id) = submission {
            let actor = self
                .turn
                .priority()
                .chain()
                .last()
                .ok_or(BallotError::StaleRequest)?
                .controller;
            self.capture_announced_targets(id, actor)?;
        }
        Ok(submission)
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
        let (actor, source, targets) = paid.source_and_targets();
        let next = self
            .begin_deaths(DeathBatch::Destroy {
                actor,
                source: Some(source),
                cards: &targets,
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
                let (cost_actor, cost_source, _) = paid.source_and_target();
                let cost_cause = self.make_entity_cause(cost_actor, cost_source, None);
                self.with_active_cause(Some(cost_cause), |this| {
                    this.commit_death_receipt(&receipt)
                })?;
                let submission = match paid {
                    PaidCardDestroy::Equipment(item, timing, _) => {
                        let actor = item.paid.actor;
                        let source = item.paid.source;
                        let id = self.turn.priority_mut().announce(
                            actor,
                            timing,
                            Item::Activation(*item),
                        )?;
                        self.capture_gear_activation(actor, source)?;
                        PrioritySubmission::Activation(id)
                    }
                    PaidCardDestroy::Resource(mut added, object) => {
                        added
                            .receipt
                            .stages
                            .push(vec![tcg_core::play::PaymentFact::Objects {
                                action: crate::spells::SpellObjectAction::Destroy as u16,
                                selected: vec![object],
                            }]);
                        PrioritySubmission::LegendResource(added)
                    }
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

    pub(super) fn begin_trigger_cost_death(
        &mut self,
        index: usize,
        prepared: PreparedTrigger,
        targets: &[EntityRef],
    ) -> Result<TriggerTargetSubmission> {
        let origin = prepared.capture.origin;
        let deaths = self.begin_deaths(DeathBatch::Destroy {
            actor: origin.actor,
            source: Some(origin.source),
            cards: targets,
        })?;
        self.replace_priority_projection(ProjectedChoice::None);
        self.continue_trigger_cost_death(PaidTriggerDestroy { index, prepared }, deaths)
    }

    fn continue_trigger_cost_death(
        &mut self,
        paid: PaidTriggerDestroy,
        deaths: DeathProgress,
    ) -> Result<TriggerTargetSubmission> {
        match deaths {
            DeathProgress::Applied(receipt) => {
                if !receipt.original.departures.is_empty() || !receipt.replacements.is_empty() {
                    self.board_resolution.affects_lethality(self.turn.active());
                }
                let trig_cause = self.make_active_cause(paid.prepared.capture.origin, None);
                self.with_active_cause(Some(trig_cause), |this| {
                    this.commit_death_receipt(&receipt)
                })?;
                let chain = self.finish_prepared_trigger(paid.index, Some(paid.prepared))?;
                self.finish_targeted_trigger(chain)
            }
            DeathProgress::Awaiting(pending) => {
                let actor = pending.chooser();
                self.issue_death_request(RequestSource::TriggerCost)?;
                self.board_resolution.pending = Some(pending);
                self.board_resolution.trigger_cost = Some(Box::new(paid));
                let (request, _) = self
                    .board_resolution
                    .request
                    .expect("issued trigger cost request");
                self.rebuild_observers(None)?;
                Ok(TriggerTargetSubmission::Choice(
                    PriorityPrompt::TriggerCostReplacement { request, actor },
                ))
            }
        }
    }

    pub(super) fn resolve_board_intent(
        &mut self,
        origin: Origin,
        intent: &VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let destruction = match intent {
            VmIntent::Destroy { cards } => Some((origin.actor, cards)),
            VmIntent::DestroyBy { player, cards } => Some((*player, cards)),
            _ => None,
        };
        if let Some((actor, cards)) = destruction {
            let next = self
                .begin_deaths(DeathBatch::Destroy {
                    actor,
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
        self.resolve_damage_or_board_intent(origin, intent, Vec::new())
    }

    pub(super) fn apply_board_intent(
        &mut self,
        origin: Origin,
        intent: &VmIntent,
    ) -> std::result::Result<BoardEffectReceipt, VmError> {
        self.apply_board_intent_with_prevention(origin, intent, &[])?
            .map_err(|_| VmError::InvalidChoice)
    }

    pub(super) fn apply_board_intent_with_prevention(
        &mut self,
        origin: Origin,
        intent: &VmIntent,
        answers: &[super::damage_rules::PreventionAnswer],
    ) -> std::result::Result<
        std::result::Result<BoardEffectReceipt, super::damage_rules::PreventionElection>,
        VmError,
    > {
        let effect_source = (!matches!(intent, VmIntent::DealDamageBatch { .. })
            && self.turn.priority().chain().last().is_some_and(|entry| {
                origin.chain_item == Some(entry.id.get())
                    && matches!(
                        entry.payload,
                        Item::Spell(_) | Item::Trigger { .. } | Item::Activation(_)
                    )
            }))
        .then_some(origin.source);
        // An allocated split retains the normal prevention/replacement path,
        // but the total has already included its bonus (CR 715.3).
        let bonus_already_allocated = matches!(intent, VmIntent::DealAllocatedDamage { .. })
            && self.turn.priority().chain().last().is_some_and(|entry| {
                origin.chain_item == Some(entry.id.get())
                    && match &entry.payload {
                        Item::Trigger { prepared, .. } => self
                            .rules
                            .triggers
                            .local_split_bonus(&prepared.capture)
                            .is_some(),
                        Item::Spell(spell) => {
                            crate::spells::uses_allocation(self.pack, spell.resolve_slot)
                        }
                        _ => false,
                    }
            });
        // Use the signed source definition on the chain. In particular, a
        // Deathknell ability may outlive the gear whose text it executes.
        let gear_ability = effect_source.is_some()
            && self.turn.priority().chain().last().is_some_and(|entry| {
                let definition = match &entry.payload {
                    Item::Activation(ability) => ability.definition,
                    Item::Trigger { prepared, .. } if prepared.capture.donor == origin.source => {
                        prepared.capture.donor_definition
                    }
                    Item::Trigger { .. } => {
                        let Some(actual) = self.card_definition(origin.source) else {
                            return false;
                        };
                        actual
                    }
                    _ => return false,
                };
                pack_symbol(self.pack, "card_type", "gear").is_some_and(|gear| {
                    crate::has_type(&self.pack.cards[definition.0 as usize], gear)
                })
            });
        let gear_ability_bonus = if gear_ability {
            let board = self.view();
            self.friendly_permanents(origin.actor)
                .filter(|&source| {
                    self.rules.damage.self_trait(
                        &board,
                        source,
                        self.rules.damage.gear_ability_bonus,
                    )
                })
                .count() as u32
        } else {
            0
        };
        let damage = super::damage_rules::SpellDamagePolicy {
            bonus_already_allocated,
            gear_ability_bonus,
            rules: &self.rules.damage,
            fields: self.damage_fields(),
            effect_source,
            shields: self.damage_effects.shields.clone().into(),
            global: &self.damage_effects.global,
            answers,
            awaiting: None.into(),
        };
        let attempted = self.rules.battlefield_effects.apply(
            &mut CombatState {
                world: &mut self.entry.world,
                facts: &mut self.facts,
                model: &self.board,
                history: self.turn.history(),
                pools: Some(&self.resources),
            },
            origin.actor,
            intent,
            &damage,
        );
        let receipt = match attempted {
            Ok(receipt) => receipt,
            Err(error) => {
                if let Some(choice) = damage.awaiting.into_inner() {
                    return Ok(Err(choice));
                }
                return Err(VmError::HostFailure(error.to_string()));
            }
        };
        self.damage_effects.shields = damage.shields.into_inner();
        self.damage_effects
            .shields
            .retain(|shield| shield.has_remaining());
        if receipt.marks.iter().any(|mark| mark.placed > 0)
            && let Some(cause) = self.spell_kill_cause()
        {
            *self
                .facts
                .spell_damage_counts
                .entry(cause.source.entity)
                .or_default() += 1;
        }
        for mark in &receipt.marks {
            if mark.placed > 0 {
                if let Some(cause) = self.spell_kill_cause()
                    && mark.draft.source.is_none_or(|unit| unit == cause.source)
                {
                    self.board_resolution
                        .spell_damage
                        .push((mark.draft.target.lki.entity, cause));
                }
                if let Some(cause) = self.current_event_cause() {
                    self.board_resolution
                        .effect_damage
                        .push((mark.draft.target.lki.entity, cause));
                }
                self.observe_causal_answer(
                    "deal_damage",
                    None,
                    mark.draft.target.lki.entity,
                    mark.draft.target.lki.card_definition(),
                    mark.draft.target.controller(),
                );
            }
            self.capture_unit_damage(mark.draft.target, mark.placed)
                .map_err(host_error)?;
            self.damage_effects
                .credits
                .record(mark.draft.target.lki.entity, mark.draft.actor);
        }
        if !receipt.marks.is_empty() || !receipt.departures.is_empty() {
            self.board_resolution.needs_sweep = Some(origin.actor);
            self.record_sweep_cause();
        }
        for exit in &receipt.departures {
            if exit.draft.cause == crate::battlefield_effects::DepartureKind::Return {
                self.observe_causal_answer(
                    "return_from_board",
                    None,
                    exit.draft.before.lki.entity,
                    exit.draft.before.lki.card_definition(),
                    exit.draft.before.controller(),
                );
            }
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
        Ok(Ok(receipt))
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
        self.sweep_board_lethal_with(None)
    }

    pub(super) fn settle_buff_payment(&mut self, item: ChainId, actor: SeatId) -> Result<()> {
        self.board_resolution.affects_lethality(actor);
        self.sweep_board_lethal_with(Some(RequestSource::AnnouncedBuff(item)))?;
        Ok(())
    }

    fn sweep_board_lethal_with(&mut self, source: Option<RequestSource>) -> Result<bool> {
        if self.board_resolution.pending.is_some() {
            return Ok(false);
        }
        let Some(actor) = self.board_resolution.needs_sweep else {
            return Ok(true);
        };
        loop {
            match self.begin_deaths(DeathBatch::Cleanup { actor })? {
                DeathProgress::Awaiting(pending) => {
                    let source = match (source, self.turn.priority().window()) {
                        (Some(source), _) => source,
                        (None, Window::CleaningUp(id)) => RequestSource::Cleanup(id),
                        (None, window) => return Err(MatchError::Window(window).into()),
                    };
                    self.board_resolution.pending = Some(pending);
                    self.issue_death_request(source)?;
                    return Ok(false);
                }
                DeathProgress::Applied(receipt) => {
                    if receipt.original.departures.is_empty() && receipt.replacements.is_empty() {
                        self.board_resolution.needs_sweep = None;
                        self.board_resolution.spell_damage.clear();
                        self.board_resolution.effect_damage.clear();
                        self.causal.sweep_cause = None;
                        return Ok(true);
                    }
                    let sweep = self.causal.sweep_cause;
                    self.with_active_cause(sweep, |this| this.commit_death_receipt(&receipt))?;
                }
            }
        }
    }

    fn begin_deaths(&mut self, batch: DeathBatch<'_>) -> Result<DeathProgress> {
        let lethal = super::damage_rules::LethalDamagePolicy {
            controllers: self
                .rules
                .damage
                .lethal_controllers(&self.view(), self.zones()),
            credits: &self.damage_effects.credits,
        };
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
            &lethal,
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
        let lethal = super::damage_rules::LethalDamagePolicy {
            controllers: self
                .rules
                .damage
                .lethal_controllers(&self.view(), self.zones()),
            credits: &self.damage_effects.credits,
        };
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
            &lethal,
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
        self.commit_paid_death_replacements(&receipt.replacements, receipt.pools_after.as_deref())?;
        self.board_resolution
            .registrations
            .retain(|registration| !receipt.consumed_registrations.contains(registration));
        self.capture_death_exits(&receipt.original)?;
        self.capture_death_replacements(&receipt.replacements)?;
        self.capture_death_events(&receipt.original)
    }

    fn capture_death_exits(&mut self, receipt: &BoardEffectReceipt) -> Result<()> {
        for exit in &receipt.departures {
            self.damage_effects
                .credits
                .forget(exit.draft.before.lki.entity);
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
        Ok(())
    }

    fn spell_kill_cause(&self) -> Option<EventCause> {
        let active = self.causal.active?;
        let card = active
            .cause_card
            .or_else(|| self.entity_card_def(active.cause.source))?;
        let spell = pack_symbol(self.pack, "card_type", "spell")?;
        crate::has_type(&self.pack.cards[card.0 as usize], spell).then_some(active.cause)
    }

    fn capture_death_events(&mut self, receipt: &BoardEffectReceipt) -> Result<()> {
        let mut casualties = tcg_core::SeatMask::EMPTY;
        for event in receipt.death_events() {
            self.record_split_damage_death(event.payload);
            self.record_death_move(event.payload)?;
            let before = event.payload.draft.before;
            if event.payload.draft.cause == crate::battlefield_effects::DepartureKind::Destroy {
                self.observe_causal_answer(
                    "destroy",
                    None,
                    before.lki.entity,
                    before.lki.card_definition(),
                    before.controller(),
                );
            }
            let effect_cause = self.current_event_cause();
            let death_cause = effect_cause.or(Some(EventCause {
                actor: before.controller(),
                source: before.lki.entity,
                chain_item: None,
            }));
            let captured = Event {
                kind: event.kind,
                intent_kind: event.intent_kind,
                actor: event.actor,
                cause: death_cause,
                audience: event.audience,
                timing: event.timing,
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: before.lki.entity,
                        controller: before.controller(),
                    }),
                    from: Some(before.lki.location.zone),
                    to: Some(event.payload.draft.destination),
                    ..Committed::default()
                },
                lki: event.lki,
            };
            self.capture_death_event(&captured, before)?;
            if event.payload.draft.kind == crate::battlefield_effects::PermanentKind::Unit {
                casualties = casualties.union(tcg_core::SeatMask::one(before.controller()));
                use crate::battlefield_effects::DepartureKind;
                let cause = match event.payload.draft.cause {
                    DepartureKind::Destroy => self.spell_kill_cause(),
                    DepartureKind::LethalDamage => self
                        .board_resolution
                        .spell_damage
                        .iter()
                        .rev()
                        .find(|(object, _)| *object == before.lki.entity)
                        .map(|(_, cause)| *cause),
                    DepartureKind::Return => None,
                };
                if let Some(cause) = cause
                    && let Some(kind) = self.event_kind("unit_killed_by_spell")
                {
                    // CR 383.2.c.1 observes the post-death world, including
                    // the new trash incarnation of the killed unit itself.
                    let killed = Event {
                        kind,
                        intent_kind: IntentKind(kind.0),
                        actor: Some(cause.actor),
                        cause: Some(cause),
                        ..captured.clone()
                    };
                    self.capture_event(&killed, |_, _| 0)?;
                    // A linked follow-up requires the exact resolving spell.
                    if self.reflexive_play.queue.delayed_len() != 0
                        && let Some(kind) = self.event_kind("source_spell_kill")
                    {
                        let linked = Event {
                            kind,
                            intent_kind: IntentKind(kind.0),
                            ..killed
                        };
                        let start = self.pending_triggers.len();
                        self.capture_delayed_with_snapshot(&linked, Some(before))?;
                        self.observe_causal_from_pending(&linked, start);
                    }
                }
            }
            // A death belongs to the last controller, while a deliberate kill
            // belongs to the player resolving the instruction (including a
            // delayed ability). Do not credit state-based lethal cleanup.
            let kill_credit =
                if event.payload.draft.kind == crate::battlefield_effects::PermanentKind::Unit {
                    match event.payload.draft.cause {
                        crate::battlefield_effects::DepartureKind::Destroy => {
                            Some((event.payload.draft.actor, effect_cause))
                        }
                        crate::battlefield_effects::DepartureKind::LethalDamage => self
                            .board_resolution
                            .effect_damage
                            .iter()
                            .rev()
                            .find(|(object, _)| *object == before.lki.entity)
                            .map(|(_, cause)| (cause.actor, Some(*cause))),
                        crate::battlefield_effects::DepartureKind::Return => None,
                    }
                } else {
                    None
                };
            if let Some((killer, kill_cause)) = kill_credit
                && let Some(kind) = self.event_kind("unit_killed")
            {
                let killed = Event {
                    kind,
                    intent_kind: IntentKind(kind.0),
                    actor: Some(killer),
                    cause: kill_cause,
                    ..captured
                };
                let pending_start = self.pending_triggers.len();
                let observers = self.rules.triggers.capture_death(
                    &self.entry.world,
                    self,
                    &killed,
                    before,
                    self.turn.active(),
                )?;
                self.append_trigger_captures(observers)?;
                self.capture_delayed_with_snapshot(&killed, Some(before))?;
                self.observe_causal_from_pending(&killed, pending_start);
            }
        }
        self.capture_unit_deaths(casualties)
    }

    /// One event per affected controller and simultaneous death window.
    /// Only surviving sources see this event. Own-death abilities use the
    /// individual last-known snapshot captured above.
    pub(super) fn capture_unit_deaths(&mut self, casualties: tcg_core::SeatMask) -> Result<()> {
        if casualties != tcg_core::SeatMask::EMPTY
            && let Some(kind) = self.event_kind("unit_deaths")
        {
            for seat in (0..self.entry.world.seat_count()).filter_map(SeatId::new) {
                if casualties.contains(seat) {
                    self.capture_event(&self.caused_board_event(kind, seat, None, None), |_, _| 0)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn capture_combat_death_replacements(
        &mut self,
        replacements: &crate::battlefield_effects::CombatReplacements,
    ) -> Result<()> {
        self.board_resolution
            .registrations
            .retain(|registration| !replacements.consumed_registrations.contains(registration));
        self.capture_death_replacements(&replacements.applied)
    }

    pub(super) fn commit_paid_death_replacements(
        &mut self,
        replacements: &[crate::battlefield_effects::AppliedDeathReplacement],
        pools: Option<&ResourcePools>,
    ) -> Result<()> {
        let Some(pools) = pools else {
            return Ok(());
        };
        self.resources = pools.clone();
        for replacement in replacements.iter().filter(|replacement| {
            replacement.choice.kind == crate::battlefield_effects::ReplacementKind::LegendRecall
        }) {
            let controller = replacement.before.controller();
            let rep_cause = self.make_entity_cause(controller, replacement.choice.source, None);
            self.with_active_cause(Some(rep_cause), |this| -> Result<()> {
                this.spend_unit_buff(replacement.choice.target)?;
                this.capture_orientation_change(controller, replacement.choice.source)?;
                if replacement.exhausted {
                    this.capture_orientation_change(controller, replacement.choice.target)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn capture_death_replacements(
        &mut self,
        replacements: &[crate::battlefield_effects::AppliedDeathReplacement],
    ) -> Result<()> {
        for replaced in replacements {
            let rep_controller = replaced.choice.replacement_controller();
            self.observe_causal_modify_explicit(
                false,
                rep_controller,
                replaced.choice.source,
                None,
                replaced.choice.target,
            );
            let rep_cause = self.make_entity_cause(rep_controller, replaced.choice.source, None);
            if let Some(receipt) = &replaced.sacrifice {
                self.with_active_cause(Some(rep_cause), |this| -> Result<()> {
                    this.capture_death_exits(receipt)?;
                    this.capture_death_events(receipt)
                })?;
            }
            self.damage_effects
                .credits
                .forget(replaced.before.lki.entity);
            self.observe_board_departure(
                replaced.before.lki.location.zone,
                replaced.destination,
                replaced.arrived,
            )?;
            if replaced.choice.kind == crate::battlefield_effects::ReplacementKind::Banish
                && let Some(arrived) = replaced.arrived
            {
                self.capture_owned_banish(
                    replaced.choice.replacement_controller(),
                    arrived,
                    replaced.destination,
                )?;
            }
            if replaced.exhausted
                && replaced.choice.kind != crate::battlefield_effects::ReplacementKind::LegendRecall
            {
                self.capture_orientation_change(
                    replaced.choice.replacement_controller(),
                    replaced.choice.target,
                )?;
            }
            if let Some(gear) = replaced.gear_death {
                // Replacement gear leaves in a separate batch, outside the
                // death events for the unit that was saved.
                self.capture_board_exit(
                    gear.draft.actor,
                    gear.draft.before.lki,
                    gear.draft.destination,
                )?;
                if let Some(kind) = self.event_kind("gear_dies") {
                    let before = gear.draft.before;
                    self.with_active_cause(Some(rep_cause), |this| -> Result<()> {
                        let captured = Event {
                            kind,
                            intent_kind: IntentKind(kind.0),
                            actor: Some(before.controller()),
                            cause: this.current_event_cause(),
                            audience: tcg_core::SeatMask::from_bits(
                                (1u8 << this.entry.world.seat_count()) - 1,
                            ),
                            timing: tcg_core::events::TimingFlag::Last,
                            payload: Committed {
                                subject: Some(TriggerSubject {
                                    object: before.lki.entity,
                                    controller: before.controller(),
                                }),
                                from: Some(before.lki.location.zone),
                                to: Some(gear.draft.destination),
                                ..Committed::default()
                            },
                            lki: vec![before.lki],
                        };
                        this.capture_death_event(&captured, before)?;
                        Ok(())
                    })?;
                } else {
                    self.turn
                        .history_mut()
                        .record_death(gear.draft.before.controller())?;
                }
            }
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
