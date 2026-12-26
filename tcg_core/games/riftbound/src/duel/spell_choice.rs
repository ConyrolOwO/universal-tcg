use tcg_core::concealed::ConcealedRecord;

use crate::spells::{
    PendingSpellDestroy, PreparedObjectSpell, PreparedRepeatedSpell, SpellDeclaration,
    SpellDiscovery, SpellError, SpellObjectAction, SpellObjectBallot, SpellObjectPayment,
    SpellObjectResponse, SpellOption, SpellOrigin, SpellRepeatProgress, SpellRepeatResponse,
    SpellRepeatStep, SpellResourceResponse, SpellResourceSelection, SpellTargetResponse,
};

use super::{board_resolution::PaidCardDestroy, *};

#[derive(Clone, Copy)]
pub(super) struct SpellExecution {
    pub id: ChainId,
    pub next: u16,
    pub fizzle: FizzlePolicy,
}

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    pub(super) fn discover_spells(&mut self, actor: SeatId) -> Result<SpellDiscovery> {
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        let has_concealed = self.hidden.has_placements(actor);
        let records = if has_concealed {
            self.concealed_records(actor)
        } else {
            Vec::new()
        };
        let context = SpellContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            rune_rules: &self.rules.runes,
            board: &board,
        };
        let priority = self.turn.priority();
        let mut discovery = self.rules.spells.discover(&context, priority, actor)?;
        if !records.is_empty() {
            self.rules.spells.discover_concealed(
                &context,
                priority,
                records.into_iter(),
                &mut discovery,
            )?;
        }
        Ok(discovery)
    }

    /// Source gaps require additional rules before they can be quoted.
    /// Only the authoritative host may inspect these private physical objects.
    pub fn priority_spell_gaps(&self) -> &[SpellGap] {
        match &self.projected_choice {
            ProjectedChoice::Priority { spell_gaps, .. } if self.priority_ballot().is_some() => {
                spell_gaps
            }
            _ => &[],
        }
    }

    pub(super) fn spell_target(&self) -> Option<&SpellTargetBallot> {
        match &self.projected_choice {
            ProjectedChoice::SpellTarget { window, ballot }
                if *window == self.turn.priority().window() && self.pending_triggers.is_empty() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn spell_object(&self) -> Option<&SpellObjectBallot> {
        match &self.projected_choice {
            ProjectedChoice::SpellObject { window, ballot }
                if *window == self.turn.priority().window() && self.pending_triggers.is_empty() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn spell_repeat(&self) -> Option<&SpellRepeatBallot> {
        match &self.projected_choice {
            ProjectedChoice::SpellRepeat { window, ballot }
                if *window == self.turn.priority().window() && self.pending_triggers.is_empty() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn spell_resources(&self) -> Option<&SpellResourceBallot> {
        match &self.projected_choice {
            ProjectedChoice::SpellResources { window, ballot }
                if *window == self.turn.priority().window() && self.pending_triggers.is_empty() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn spell_repeat_target(&self) -> Option<&SpellRepeatTargets> {
        match &self.projected_choice {
            ProjectedChoice::SpellRepeatTargets { window, pending }
                if *window == self.turn.priority().window() && self.pending_triggers.is_empty() =>
            {
                Some(pending)
            }
            _ => None,
        }
    }

    fn signed_concealed_origin(&self, option: SpellOption) -> Result<Option<ConcealedRecord>> {
        let SpellOrigin::Concealed { site, private_zone } = option.origin else {
            return Ok(None);
        };
        let record = self
            .concealed_records(option.actor)
            .into_iter()
            .find(|record| {
                record.source == option.source
                    && record.private_zone == private_zone
                    && record.placement.locked_zone == site
            })
            .ok_or(SpellError::StaleDeclaration)?;
        Ok(Some(record))
    }

    pub(super) fn cast_prepared_spell(
        &mut self,
        prepared: &crate::spells::PreparedSpell,
    ) -> Result<ChainId> {
        let record = self.signed_concealed_origin(prepared.option())?;
        self.cast_from(prepared.choice(), record)
    }

    pub(super) fn select_spell(&mut self, option: SpellOption) -> Result<PrioritySubmission> {
        if self.facts.spell_exhaustion.is_none()
            && !matches!(option.origin, SpellOrigin::Concealed { .. })
            && let Some((donor, _, _, _)) =
                self.view().spell_exhaust_offer(option.actor, option.source)
        {
            self.facts.spell_exhaustion = Some((option.source, vec![]));
            let ordinary = self.fresh_spell_option(option);
            self.facts.spell_exhaustion = None;
            return self.offer_exhaustion(
                option,
                vec![donor],
                ChoiceSchema::Set {
                    min: u16::from(ordinary?.is_none()),
                    max: 1,
                },
                false,
            );
        }
        if matches!(option.origin, SpellOrigin::Hand | SpellOrigin::Banish)
            && let Some(result) = self.open_spell_buff(option)?
        {
            return Ok(result);
        }
        let granted = self.facts.next_spell_repeats[usize::from(option.actor.index())];
        let additional = self
            .view()
            .repeat_fees(option.actor, option.source, &self.rules.runes);
        let election = self
            .facts
            .repeat_election
            .unwrap_or(crate::board_view::RepeatElection {
                source: option.source,
                offered: 0,
                paid: 0,
                fixed: None,
            });
        if election.source != option.source {
            return Err(SpellError::StaleDeclaration.into());
        }
        let fixed = election
            .offered
            .checked_sub(granted)
            .and_then(|index| additional.get(usize::from(index)).copied());
        if election.offered < granted || fixed.is_some() {
            let definition = self
                .world()
                .resolve_entity(option.source)
                .ok_or(SpellError::InvalidSource)?
                .definition;
            let printed = if let Some(fee) = fixed {
                fee.price()
            } else {
                crate::resources::printed_box(self.pack, definition)?
            };
            // Probe the same route and target legality as the real payment without spending anything.
            let prior = self
                .facts
                .repeat_election
                .replace(crate::board_view::RepeatElection {
                    paid: election.paid + 1,
                    fixed: match fixed {
                        Some(fee) => Some(
                            fee.combine(election.fixed)
                                .ok_or(SpellError::Unaffordable)?,
                        ),
                        None => election.fixed,
                    },
                    ..election
                });
            let fresh = self.fresh_spell_option(option);
            self.facts.repeat_election = prior;
            let ballot = SpellRepeatBallot::granted(
                self.next_priority_request()?,
                option,
                self.turn.priority().window(),
                printed,
                fresh?.is_some(),
            );
            return self.publish_spell_declaration(SpellDeclaration::Repeat(ballot));
        }
        let record = self.signed_concealed_origin(option)?;
        let request = self.next_priority_request()?;
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        let context = SpellContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            rune_rules: &self.rules.runes,
            board: &board,
        };
        let priority = self.turn.priority();
        let declaration = if let Some(record) = record {
            self.rules
                .spells
                .begin_concealed(&context, priority, option, request, record)?
        } else {
            self.rules
                .spells
                .begin_declaration(&context, priority, option, request)?
        };
        drop(board);
        self.publish_spell_declaration(declaration)
    }

    pub(super) fn fresh_spell_option(
        &mut self,
        option: SpellOption,
    ) -> Result<Option<SpellOption>> {
        // An instructed spell is already on the chain, outside normal priority discovery.
        if option.origin.instructed() {
            return self.quote_staged_spell(option.actor, option.source);
        }
        Ok(self
            .discover_spells(option.actor)?
            .options
            .into_iter()
            .find(|candidate| {
                (candidate.source, candidate.origin) == (option.source, option.origin)
            }))
    }

    pub(super) fn publish_spell_declaration(
        &mut self,
        declaration: SpellDeclaration,
    ) -> Result<PrioritySubmission> {
        match declaration {
            SpellDeclaration::Chain(ballot) => self.publish_chain_spell(*ballot),
            SpellDeclaration::ZoneFirst(ballot) => self.publish_spell_zone_first(ballot),
            SpellDeclaration::Ready(prepared) => Ok(PrioritySubmission::Spell(
                self.cast_prepared_spell(&prepared)?,
            )),
            SpellDeclaration::Opponent(ballot) => self.publish_spell_opponent(ballot),
            SpellDeclaration::Modal(ballot) => self.publish_spell_modal(ballot),
            SpellDeclaration::Resources(ballot) => {
                let request = ballot.request();
                self.publish_spell_resources(ballot)?;
                Ok(PrioritySubmission::SpellResources(request))
            }
            SpellDeclaration::Target(ballot)
                if self
                    .facts
                    .repeat_election
                    .is_some_and(|e| e.source == ballot.option().source && e.paid > 0) =>
            {
                let record = self.signed_concealed_origin(ballot.option())?;
                let board =
                    self.board
                        .spells_for_play(self.turn.history(), &self.facts, &self.resources);
                let pending = self.rules.spells.begin_granted_targets(
                    &SpellContext {
                        world: &mut self.entry.world,
                        pools: &mut self.resources,
                        rune_rules: &self.rules.runes,
                        board: &board,
                    },
                    self.turn.priority(),
                    &ballot,
                    record,
                )?;
                drop(board);
                self.publish_repeat_target(pending)?;
                Ok(PrioritySubmission::SpellTarget(ballot.request()))
            }
            SpellDeclaration::Target(ballot) => self.keep_show_off_target(ballot),
            SpellDeclaration::ObjectTargets(pending) => {
                let request = pending.request();
                self.publish_repeat_target(*pending)?;
                Ok(PrioritySubmission::SpellTarget(request))
            }
            SpellDeclaration::ObjectCost(ballot) => {
                let request = ballot.request();
                self.rebuild_observers(Some(ballot.projection()))?;
                self.priority_sequence = request.get();
                self.projected_choice = ProjectedChoice::SpellObject {
                    window: self.turn.priority().window(),
                    ballot,
                };
                Ok(PrioritySubmission::SpellObject(request))
            }
            SpellDeclaration::ObjectReady(prepared) => self.commit_object_spell(prepared),
            SpellDeclaration::Ordered(ballot) => self.publish_initial_ordered_strike(ballot),
            SpellDeclaration::Repeat(ballot) => {
                let request = ballot.request();
                self.rebuild_observers(Some(ballot.projection()))?;
                self.priority_sequence = request.get();
                self.projected_choice = ProjectedChoice::SpellRepeat {
                    window: self.turn.priority().window(),
                    ballot,
                };
                Ok(PrioritySubmission::SpellRepeat(request))
            }
        }
    }

    fn publish_spell_resources(&mut self, ballot: SpellResourceBallot) -> Result<()> {
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = ballot.request().get();
        self.projected_choice = ProjectedChoice::SpellResources {
            window: self.turn.priority().window(),
            ballot,
        };
        Ok(())
    }

    pub fn submit_spell_resources(
        &mut self,
        actor: SeatId,
        response: SpellResourceResponse,
    ) -> Result<PrioritySubmission> {
        self.require_no_pending_triggers()?;
        let ProjectedChoice::SpellResources { window, ballot } = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        if *window != self.turn.priority().window() {
            return Err(BallotError::StaleRequest.into());
        }
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let request = self.next_priority_request()?;
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        let context = SpellContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            rune_rules: &self.rules.runes,
            board: &board,
        };
        let selection = self.rules.spells.submit_spell_resource_choice(
            &context,
            self.turn.priority(),
            ballot,
            cache,
            response,
            request,
        )?;
        drop(board);
        match selection {
            SpellResourceSelection::Continue(declaration) => {
                self.publish_spell_declaration(*declaration)
            }
            SpellResourceSelection::Activate(action) => {
                let mut next = self.clone();
                let prior = next.pre_resource_snapshot(action.source);
                let (history, priority) = next.turn.history_and_priority();
                let board = next
                    .board
                    .spells_for_play(history, &next.facts, &next.resources);
                let mut context = SpellContext {
                    world: &mut next.entry.world,
                    pools: &mut next.resources,
                    rune_rules: &next.rules.runes,
                    board: &board,
                };
                let added = next.rules.spells.commit_spell_resource(
                    &mut context,
                    priority,
                    ballot,
                    action,
                )?;
                let refreshed = next
                    .rules
                    .spells
                    .refresh_spell_resources(&context, priority, ballot, request)?;
                drop(board);
                next.capture_resource_activation(&added, prior)?;
                next.publish_spell_resources(refreshed)?;
                *self = next;
                Ok(PrioritySubmission::LegendResource(added))
            }
        }
    }

    pub fn submit_spell_object(
        &mut self,
        actor: SeatId,
        response: SpellObjectResponse,
    ) -> Result<PrioritySubmission> {
        self.require_no_pending_triggers()?;
        let ProjectedChoice::SpellObject { window, ballot } = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        if *window != self.turn.priority().window() {
            return Err(BallotError::StaleRequest.into());
        }
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let request = self.next_priority_request()?;
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        let declaration = self.rules.spells.declare_spell_object(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            ballot,
            cache,
            response,
            request,
        )?;
        drop(board);
        self.publish_spell_declaration(declaration)
    }

    fn commit_object_spell(&mut self, prepared: PreparedObjectSpell) -> Result<PrioritySubmission> {
        let actor = prepared.option().actor;
        let object = prepared.chosen_object();
        let ordinal = self.next_ordinal(actor)?;
        let pools_before =
            (object.action == SpellObjectAction::Destroy).then(|| self.resources.clone());
        let (history, priority) = self.turn.history_and_priority();
        let board = self
            .board
            .spells_for_play(history, &self.facts, &self.resources);
        let payment = self.rules.spells.commit_object_spell(
            &mut SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            priority,
            prepared,
        )?;
        drop(board);
        match payment {
            SpellObjectPayment::Spell(id) => {
                self.invalidate_priority_ballot();
                self.capture_orientation_change(actor, object.object)?;
                self.record_announced(actor, id, ordinal)?;
                Ok(PrioritySubmission::Spell(id))
            }
            SpellObjectPayment::Destroy(paid) => self.begin_card_cost_death(
                PaidCardDestroy::Spell(paid),
                pools_before.expect("Destroy can restore the prior pools"),
            ),
        }
    }

    pub(super) fn announce_paid_spell_destroy(
        &mut self,
        pending: &PendingSpellDestroy,
        receipt: &crate::battlefield_effects::DeathReceipt,
    ) -> Result<ChainId> {
        let actor = pending.option().actor;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self
            .board
            .spells_for_play(history, &self.facts, &self.resources);
        let id = self.rules.spells.complete_spell_destroy(
            &mut SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            priority,
            pending,
            receipt,
        )?;
        drop(board);
        self.record_announced(actor, id, ordinal)?;
        Ok(id)
    }

    pub(super) fn publish_spell_target(&mut self, ballot: SpellTargetBallot) -> Result<()> {
        self.rebuild_observers(Some(ballot.projection()))?;
        self.priority_sequence = ballot.request().get();
        self.projected_choice = ProjectedChoice::SpellTarget {
            window: self.turn.priority().window(),
            ballot,
        };
        Ok(())
    }

    fn publish_repeat_target(&mut self, pending: SpellRepeatTargets) -> Result<()> {
        self.rebuild_observers(Some(pending.projection()))?;
        self.priority_sequence = pending.request().get();
        self.projected_choice = ProjectedChoice::SpellRepeatTargets {
            window: self.turn.priority().window(),
            pending,
        };
        Ok(())
    }

    /// Bind the actor's private continuation before paying and opening the Chain.
    pub fn submit_spell_target(
        &mut self,
        actor: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<ChainId> {
        self.require_no_pending_triggers()?;
        let ProjectedChoice::SpellTarget { window, ballot } = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        if *window != self.turn.priority().window() {
            return Err(BallotError::StaleRequest.into());
        }
        let ballot = ballot.clone();
        let prepared = self.prepare_spell_target(&ballot, actor, response)?;
        self.cast_prepared_spell(&prepared)
    }

    pub(super) fn prepare_spell_target(
        &mut self,
        ballot: &SpellTargetBallot,
        actor: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<crate::spells::PreparedSpell> {
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        if actor != ballot.option().actor {
            return Err(BallotError::WrongSeat.into());
        }
        let record = self.signed_concealed_origin(ballot.option())?;
        let context = SpellContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            rune_rules: &self.rules.runes,
            board: &board,
        };
        let priority = self.turn.priority();
        let prepared = if let Some(record) = record {
            self.rules
                .spells
                .declare_concealed_target(&context, priority, ballot, cache, response, record)?
        } else {
            self.rules
                .spells
                .declare_target(&context, priority, ballot, cache, actor, response)?
        };
        drop(board);
        Ok(prepared)
    }

    /// Record the seat's choice of whether to Repeat, without paying yet.
    pub fn submit_spell_repeat(
        &mut self,
        actor: SeatId,
        response: SpellRepeatResponse,
    ) -> Result<PrioritySubmission> {
        self.require_no_pending_triggers()?;
        let request = self.next_priority_request()?;
        let ProjectedChoice::SpellRepeat { window, ballot } = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        if *window != self.turn.priority().window() {
            return Err(BallotError::StaleRequest.into());
        }
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        if ballot.granted {
            let pay = matches!(
                ballot.bind(&self.entry.world, cache, response)?,
                RepeatDecision::Pay { .. }
            );
            let option = ballot.option();
            drop(board);
            let prior = self.facts.repeat_election;
            let mut election = prior.unwrap_or(crate::board_view::RepeatElection {
                source: option.source,
                offered: 0,
                paid: 0,
                fixed: None,
            });
            if election.source != option.source {
                return Err(SpellError::StaleDeclaration.into());
            }
            let granted = self.facts.next_spell_repeats[usize::from(actor.index())];
            if let Some(index) = election.offered.checked_sub(granted) {
                let fees = self
                    .view()
                    .repeat_fees(actor, option.source, &self.rules.runes);
                let fee = fees
                    .get(usize::from(index))
                    .ok_or(SpellError::StaleDeclaration)?;
                if pay {
                    election.fixed = Some(
                        fee.combine(election.fixed)
                            .ok_or(SpellError::Unaffordable)?,
                    );
                }
            }
            election.offered += 1;
            election.paid += u16::from(pay);
            self.facts.repeat_election = Some(election);
            let result = (|| {
                let fresh = self
                    .fresh_spell_option(option)?
                    .ok_or(SpellError::StaleDeclaration)?;
                self.select_spell(fresh)
            })();
            if result.is_err() {
                self.facts.repeat_election = prior;
            }
            return result;
        }
        let next = self.rules.spells.declare_repeat(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            ballot,
            cache,
            response,
            request,
        )?;
        drop(board);
        match next {
            SpellRepeatStep::Skip(ballot) => self.publish_spell_target(ballot)?,
            SpellRepeatStep::Pay(pending) => self.publish_repeat_target(pending)?,
        }
        Ok(PrioritySubmission::SpellTarget(request))
    }

    /// Bind one ordered Repeat target group and pay only after the last group.
    pub fn submit_spell_repeat_target(
        &mut self,
        actor: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<SpellRepeatSubmission> {
        self.require_no_pending_triggers()?;
        let request = self.next_priority_request()?;
        let ProjectedChoice::SpellRepeatTargets { window, pending } = &self.projected_choice else {
            return Err(BallotError::StaleRequest.into());
        };
        if *window != self.turn.priority().window() {
            return Err(BallotError::StaleRequest.into());
        }
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        let next = self.rules.spells.declare_repeat_targets(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            pending,
            cache,
            response,
            request,
        )?;
        drop(board);
        match next {
            SpellRepeatProgress::Targets(pending) => {
                self.publish_repeat_target(pending)?;
                Ok(SpellRepeatSubmission::Target(request))
            }
            SpellRepeatProgress::Ready(prepared) => self.finish_repeated_targets(prepared),
        }
    }

    pub(super) fn cast_repeated_spell(
        &mut self,
        repeated: &PreparedRepeatedSpell,
    ) -> Result<ChainId> {
        if repeated.object_cost().is_some_and(|paid| {
            matches!(
                paid.action,
                SpellObjectAction::Return | SpellObjectAction::Discard
            )
        }) {
            // A zone change also publishes departure/discard observations.
            // Roll those back with the resource payment on any failure.
            let mut next = self.clone();
            let id = next.commit_repeated_spell(repeated)?;
            *self = next;
            return Ok(id);
        }
        self.commit_repeated_spell(repeated)
    }

    fn commit_repeated_spell(&mut self, repeated: &PreparedRepeatedSpell) -> Result<ChainId> {
        let actor = repeated.option().actor;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self
            .board
            .spells_for_play(history, &self.facts, &self.resources);
        let id = self.rules.spells.cast_repeated(
            &mut SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            priority,
            repeated,
        )?;
        drop(board);
        if let Some(cost) = repeated.object_cost() {
            match cost.action {
                SpellObjectAction::Exhaust => {
                    self.capture_orientation_change(actor, cost.object)?
                }
                SpellObjectAction::Discard => {
                    let trash = self
                        .zones()
                        .owned(actor, SeatZone::Trash)
                        .ok_or(SpellError::StaleDeclaration)?;
                    self.discard_hand_cards(actor, &[cost.object], trash)?;
                }
                SpellObjectAction::Return => {
                    let hand = self
                        .rules
                        .symbols
                        .zone_hand
                        .ok_or(MatchError::MissingSymbol("hand"))?;
                    self.apply_board_intent(
                        Origin {
                            actor,
                            source: repeated.option().source,
                            chain_item: None,
                        },
                        &VmIntent::ReturnToOwner {
                            cards: vec![cost.object],
                            zone_kind: hand,
                        },
                    )?;
                }
                SpellObjectAction::Destroy => return Err(SpellError::StaleDeclaration.into()),
            }
        }
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        if matches!(repeated.option().origin, SpellOrigin::Concealed { .. }) {
            self.hidden.prune_moved(&self.entry.world);
            self.rebuild_observers(None)?;
        }
        Ok(id)
    }

    pub(super) fn continue_spell(&mut self, id: ChainId) -> Result<ChainProgress> {
        let Some(execution) = self.repeat_execution else {
            return self.finish_spell(id);
        };
        let priority = self.turn.priority();
        let item = priority
            .chain()
            .last()
            .filter(|item| item.id == id && execution.id == id)
            .ok_or(MatchError::NoResolution)?;
        let Item::Spell(spell) = &item.payload else {
            return Err(MatchError::NoResolution.into());
        };
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        let context = SpellContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            rune_rules: &self.rules.runes,
            board: &board,
        };
        for index in execution.next..spell.execution_count() {
            let next = self.rules.spells.prepare_execution(
                &context,
                priority,
                id,
                spell,
                index,
                execution.fizzle,
            )?;
            let next_execution = Some(SpellExecution {
                next: index + 1,
                ..execution
            });
            let progress = match next {
                crate::spells::SpellExecutionStart::Fizzled => continue,
                crate::spells::SpellExecutionStart::Ready(prepared) => {
                    let vm = self
                        .rules
                        .spells
                        .start_prepared_execution(&context, priority, id, spell, prepared)?;
                    drop(board);
                    self.resolving = Some((id, vm));
                    ChainProgress::Effect(Progress::Running)
                }
                crate::spells::SpellExecutionStart::Repair(repair) => {
                    drop(board);
                    self.publish_spell_target_repair(repair)?
                }
            };
            self.repeat_execution = next_execution;
            return Ok(progress);
        }
        drop(board);
        self.repeat_execution = None;
        self.finish_spell(id)
    }
}
