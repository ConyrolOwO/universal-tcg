//! 施放法术、部署永久物、锁链结算、效果步进与清理流程。

use super::*;

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    pub fn cast(&mut self, choice: SpellChoice<'_>) -> Result<ChainId> {
        self.cast_from(choice, None)
    }

    pub(super) fn cast_from(
        &mut self,
        choice: SpellChoice<'_>,
        record: Option<tcg_core::concealed::ConcealedRecord>,
    ) -> Result<ChainId> {
        self.require_no_pending_triggers()?;
        let actor = choice.actor;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        let board = self
            .board
            .spells_for_play(history, &self.facts, &self.resources);
        let mut context = SpellContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            rune_rules: &self.rules.runes,
            board: &board,
        };
        let id = if let Some(record) = record {
            self.rules
                .spells
                .cast_concealed(&mut context, priority, choice, record)?
        } else {
            self.rules.spells.cast(&mut context, priority, choice)?
        };
        drop(board);
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        if record.is_some() {
            self.hidden.prune_moved(&self.entry.world);
            self.rebuild_observers(None)?;
        }
        Ok(id)
    }

    pub fn deploy(&mut self, choice: DeploymentChoice) -> Result<ChainId> {
        self.deploy_selected(choice, None)
    }

    pub(super) fn deploy_selected(
        &mut self,
        choice: DeploymentChoice,
        acceleration: Option<crate::deployment::DeploymentAcceleration>,
    ) -> Result<ChainId> {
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
        let id = self.rules.deployment.announce_selected(
            &mut DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            priority,
            choice,
            acceleration,
        )?;
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        Ok(id)
    }

    pub(super) fn quote_deployment_payment(
        &mut self,
        choice: DeploymentChoice,
        acceleration: Option<crate::deployment::DeploymentAcceleration>,
    ) -> Result<Option<PendingDeploymentPayment>> {
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        Ok(self.rules.deployment.selected_optional_payment(
            &DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            choice,
            acceleration,
        )?)
    }

    /// Commit the actor's quoted option once, after checking the live price.
    pub fn submit_deployment_payment(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainId> {
        let (request, pending) = self.deployment_payment().ok_or(BallotError::StaleRequest)?;
        if request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        if actor != pending.actor() {
            return Err(BallotError::WrongSeat.into());
        }
        let answer = pending
            .options_for(actor)
            .get(usize::from(response.option))
            .ok_or(BallotError::InvalidOption)?
            .answer;
        let pending = pending.clone();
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
        let id = self.rules.deployment.submit_optional_payment(
            &mut DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            priority,
            &pending,
            actor,
            answer,
        )?;
        self.record_announced(actor, id, ordinal)?;
        self.invalidate_priority_ballot();
        Ok(id)
    }

    pub fn begin_chain_resolution(&mut self, fizzle: FizzlePolicy) -> Result<ChainProgress> {
        if self.resolving.is_some() {
            return Err(MatchError::PendingResolution.into());
        }
        let priority = self.turn.priority();
        let Window::ReadyToResolve(id) = priority.window() else {
            return Err(MatchError::Window(priority.window()).into());
        };
        let payload = priority
            .chain()
            .last()
            .expect("ready item exists")
            .payload
            .clone();
        if let Some(card) = self.live_chain_item_card_def(id.get()) {
            self.causal.record_chain_card(id.get(), card);
        }
        match payload {
            Item::Token(token) => self.resolve_fixed_token_entry(id, token),
            Item::Activation(mut activation) => {
                let standard_profile = self.is_standard_activation_slot(activation.slot);
                if !self.retain_orientation_targets(&mut activation)?
                    || (!standard_profile
                        && !activation.declared.is_empty()
                        && (self.entity_zone(activation.paid.source).is_none_or(|zone| {
                            !self.is_board_zone(zone)
                                && self.zones().owned(activation.paid.actor, SeatZone::Legend)
                                    != Some(zone)
                        }) || activation.declared.iter().any(|&target| {
                            self.entity_zone(target).is_none_or(|zone| {
                                !self.is_board_zone(zone)
                                    && !self.battlefield_sources().any(|field| field.card == target)
                                    && !(activation.allows_concealed_targets
                                        && (self.zones().is_concealed(self.world(), zone)
                                            || self
                                                .zones()
                                                .owned(activation.paid.actor, SeatZone::Champion)
                                                == Some(zone)))
                            })
                        }) || !self.valid_declared_mover(&activation)?))
                {
                    self.turn.priority_mut().begin_resolution(id)?;
                    return self.finish_spell(id);
                }
                let vm = activation.start(self.pack, id)?;
                self.turn.priority_mut().begin_resolution(id)?;
                self.resolving = Some((id, vm));
                Ok(ChainProgress::Effect(Progress::Running))
            }
            Item::Spell(spell) => {
                let follow_up =
                    (spell.execution_count() > 1).then_some(spell_choice::SpellExecution {
                        id,
                        next: 1,
                        fizzle,
                    });
                let (history, priority) = self.turn.history_and_priority();
                let board = self
                    .board
                    .spells_for_play(history, &self.facts, &self.resources);
                let context = SpellContext {
                    world: &mut self.entry.world,
                    pools: &mut self.resources,
                    rune_rules: &self.rules.runes,
                    board: &board,
                };
                let vm = match self
                    .rules
                    .spells
                    .prepare_execution(&context, priority, id, &spell, 0, fizzle)?
                {
                    crate::spells::SpellExecutionStart::Fizzled => None,
                    crate::spells::SpellExecutionStart::Ready(prepared) => Some(
                        self.rules
                            .spells
                            .start_prepared_execution(&context, priority, id, &spell, prepared)?,
                    ),
                    crate::spells::SpellExecutionStart::Repair(repair) => {
                        drop(board);
                        let progress = self.publish_spell_target_repair(repair)?;
                        self.repeat_execution = follow_up;
                        return Ok(progress);
                    }
                };
                priority.begin_resolution(id)?;
                drop(board);
                self.repeat_execution = follow_up;
                if let Some(vm) = vm {
                    self.resolving = Some((id, vm));
                    Ok(ChainProgress::Effect(Progress::Running))
                } else {
                    self.continue_spell(id)
                }
            }
            Item::Deployment(item) => {
                self.turn.priority_mut().begin_resolution(id)?;
                let named = self.facts.named_tags.get(&item.paid.source).cloned();
                let entered = self.resolve_permanent_entry(id, &item)?;
                if let Some(name) = named
                    && let Some(tag) = pack_symbol(self.pack, "trait", &name)
                {
                    self.facts.set_trait(entered.object, tag, Some(true));
                    self.facts.named_tags.insert(entered.object, name);
                }
                self.turn.priority_mut().finish_resolution(id)?;
                self.register_entry_for_board_effects(entered);
                if !self.rules.compat.prior_wave_five() {
                    self.refresh_witness_layers()?;
                }
                self.observe_showdown_move(entered.from, entered.destination)?;
                if entered.kind == crate::deployment::DeploymentKind::Unit {
                    self.queue_move_contest(entered.actor, entered.destination);
                }
                self.capture_completed_deployment(id, &item, entered)?;
                self.recall_entered_hidden_gear(&item, entered)?;
                let entered_cause =
                    self.make_entity_cause(entered.actor, entered.object, Some(id.get()));
                self.with_active_cause(Some(entered_cause), |this| {
                    this.capture_mighty_crossings()
                })?;
                self.observe_live_static_modifiers();
                Ok(ChainProgress::CleaningUp {
                    id,
                    entered: Some(entered),
                })
            }
            Item::Trigger { prepared, .. } => {
                if let Some(site) = prepared.capture.conquer_activation() {
                    self.turn.priority_mut().begin_resolution(id)?;
                    self.activate_local_conquer(site)?;
                    return self.finish_spell(id);
                }
                if let Some(hunt) = prepared.capture.hunt() {
                    self.turn.priority_mut().begin_resolution(id)?;
                    let origin = Origin {
                        chain_item: Some(id.get()),
                        ..hunt.origin
                    };
                    let HostStep::Complete(_) =
                        tcg_ir::vm::VmHost::emit(self, origin, hunt.into_intent())?
                    else {
                        return Err(VmError::Malformed("Hunt must resolve without a choice").into());
                    };
                    return self.finish_spell(id);
                }
                if let Some(selection) = &prepared.capture.scheduled_selection {
                    let bind = selection.bind;
                    let mut prepared = prepared;
                    let chosen = prepared
                        .targets
                        .remove(&bind)
                        .ok_or(VmError::InvalidChoice)?;
                    let actor = prepared.capture.origin.actor;
                    let mut vm = prepared.start(self.pack, id.get())?;
                    self.turn.priority_mut().begin_resolution(id)?;
                    let Progress::NeedChoice(ballot) = vm.step(self)? else {
                        return Err(VmError::InvalidChoice.into());
                    };
                    let answer = ChoiceAnswer::Entities(chosen);
                    // Rebuild the actual VM filter after responses and never
                    // replace an illegal or departed target with another one.
                    if !vm.accepts_pending_choice(actor, &answer) {
                        let empty = ChoiceAnswer::Entities(Vec::new());
                        if vm.accepts_pending_choice(actor, &empty) {
                            vm.resume(self, ballot.ticket, actor, &empty)?;
                            self.resolving = Some((id, vm));
                            return Ok(ChainProgress::Effect(Progress::Running));
                        }
                        return self.finish_spell(id);
                    }
                    vm.resume(self, ballot.ticket, actor, &answer)?;
                    self.resolving = Some((id, vm));
                    return Ok(ChainProgress::Effect(Progress::Running));
                }
                let vm = self
                    .rules
                    .triggers
                    .revalidate(prepared, &self.view(), fizzle)?
                    .map(|trigger| trigger.start(self.pack, id.get()))
                    .transpose()?;
                self.turn.priority_mut().begin_resolution(id)?;
                if let Some(vm) = vm {
                    self.resolving = Some((id, vm));
                    Ok(ChainProgress::Effect(Progress::Running))
                } else {
                    self.finish_spell(id)
                }
            }
        }
    }

    pub fn advance_effect(&mut self, steps: usize) -> Result<ChainProgress> {
        if let Some(ballot) = self.spell_target_repair() {
            return Ok(ballot.progress());
        }
        if self.resolving.is_none()
            && let Some(execution) = self.repeat_execution
        {
            let progress = self.continue_spell(execution.id)?;
            if self.resolving.is_none() {
                return Ok(progress);
            }
        }
        self.run_effect(|vm, host| {
            for _ in 0..steps {
                let next = vm.step(host)?;
                if next != Progress::Running || host.terminal_after_effect.is_some() {
                    return Ok(next);
                }
            }
            Ok(Progress::Running)
        })
    }

    pub fn resume_effect(
        &mut self,
        ticket: u64,
        actor: SeatId,
        answer: &ChoiceAnswer,
    ) -> Result<ChainProgress> {
        if self.damage_effects.pending.is_some() || self.equipment_followups.choice.is_some() {
            return Err(BallotError::StaleRequest.into());
        }
        if self.revealed_hand_choice.is_some()
            || self.controlled_unit_choice().is_some()
            || self.hand_selection().is_some()
            || self.exchange_restore().is_some()
            || self.equipment_detach.is_some()
            || self.split_damage.waiting()
            || self.counter_energy.is_some()
            || self.producer_fee.is_some()
            || self.shown_prediction_prompt().is_some()
            || self.optional_move.is_some()
            || self.instructed_units.choosing_source()
            || self.instructed_spells.choosing_source()
        {
            return Err(BallotError::StaleRequest.into());
        }
        self.run_effect(|vm, host| vm.resume(host, ticket, actor, answer))
    }

    pub fn finish_chain_cleanup(&mut self, id: ChainId) -> Result<Window> {
        if self.turn.priority().window() != Window::CleaningUp(id) {
            return Err(MatchError::Window(self.turn.priority().window()).into());
        }
        self.show_off.cleanup(self.turn.priority().chain());
        if self.token_destination().is_some()
            || self.deployment_object().is_some()
            || self.board_resolution.waiting_deployment_cost()
        {
            return Ok(Window::CleaningUp(id));
        }
        if !self.sweep_board_lethal()? {
            return Ok(Window::CleaningUp(id));
        }
        self.recall_unattached_equipment()?;
        self.capture_recycled_runes()?;
        let stat_cause = self
            .causal
            .last_chain_stat_cause
            .filter(|&(item, _)| item == id.get())
            .map(|(_, cause)| cause);
        self.with_active_cause(stat_cause, |this| this.capture_mighty_crossings())?;
        if self
            .causal
            .last_chain_stat_cause
            .is_some_and(|(item, _)| item == id.get())
        {
            self.causal.last_chain_stat_cause = None;
        }
        self.observe_live_static_modifiers();
        self.finish_split_damage_cleanup(id);
        if self.open_token_destination()? {
            return Ok(Window::CleaningUp(id));
        }
        if let Some(window) = self.promote_token_after_cleanup(id)? {
            return Ok(window);
        }
        if let Some(winner) = self.turn.scores().winner(self.threshold) {
            self.drop_unannouncable_triggers()?;
            if self.pending_triggers.is_empty() {
                self.turn.finish(winner);
                self.clear_finished_information()?;
                return Ok(Window::Ended);
            }
        }
        // A staged play still belongs to this item. Trigger placement leaves
        // the cleanup window, so complete that play before yielding to triggers.
        loop {
            if self.open_pending_play(id)? {
                return Ok(Window::CleaningUp(id));
            }
            let Some(window) = self.open_scoped_spell_after_cleanup(id)? else {
                break;
            };
            if window != Window::CleaningUp(id) || self.facts.instructed_spell.is_some() {
                return Ok(window);
            }
            // A no-choice spell was finalized immediately. Continue the batch
            // before opening responses to any of its spells.
        }
        if self.open_replay_after_cleanup(id)?
            || self.open_linked_replay(id)?
            || self.open_instructed_unit_destination(id)?
        {
            return Ok(Window::CleaningUp(id));
        }
        self.drop_unannouncable_triggers()?;
        self.require_no_pending_triggers()?;
        if self.capture_showdown_role_gains()? {
            return Ok(Window::CleaningUp(id));
        }
        self.turn.priority_mut().finish_cleanup(id)?;
        if self.turn.priority().chain().is_empty() {
            self.clear_field_control_after_chain()?;
        }
        self.open_queued_move_contest()?;
        Ok(self.turn.priority().window())
    }

    pub(super) fn clear_field_control_after_chain(&mut self) -> Result<()> {
        let unit =
            pack_symbol(self.pack, "card_type", "unit").ok_or(MatchError::MissingSymbol("unit"))?;
        let showdown = self.turn.priority().showdown().map(|open| open.battlefield);
        let mut changed = false;
        for (index, field) in self.fields.into_iter().take(self.field_count()).enumerate() {
            let Some(controller) = field.controller else {
                continue;
            };
            if showdown == Some(field.site)
                || self
                    .world()
                    .members(field.site)
                    .ok_or(WorldError::NoZone(field.site))?
                    .iter()
                    .filter_map(|&id| self.world().bind_entity(id))
                    .any(|card| {
                        self.controller(card) == Some(controller)
                            && self.has_card_type(card, unit) == Some(true)
                    })
            {
                continue;
            }
            self.trash_displaced_hidden(field.site, None)?;
            self.fields[index].controller = None;
            changed = true;
        }
        if changed {
            self.sync_site_controllers();
            self.refresh_witness_layers()?;
        }
        Ok(())
    }

    pub(super) fn drop_unannouncable_triggers(&mut self) -> Result<()> {
        use tcg_ir::trigger_spec::read_trigger_spec;

        // Order a simultaneous wave before announcing its targets. An earlier
        // declaration can change what is legal for the next capture.
        let multiple = self.trigger_placement_options().nth(1).is_some();
        if multiple
            && self
                .pending_triggers
                .iter()
                .all(|pending| pending.modal_wave.is_none())
        {
            return Ok(());
        }
        let mut unavailable = Vec::new();
        for (index, pending) in self.pending_triggers.iter().enumerate() {
            if !pending.has_declaration() || (multiple && pending.modal_wave.is_none()) {
                continue;
            }
            let spec = read_trigger_spec(self.pack, pending.donor_definition, pending.slot)?;
            let Some(spec) = spec.filter(|spec| spec.targets.len() == 1) else {
                continue;
            };
            if spec.zone_target.is_some() {
                if !self.zone_trigger_has_targets(pending)? {
                    unavailable.push(index);
                }
                continue;
            }
            // A paid optional trigger still offers its decline when its target
            // cannot be declared.
            if !(pending.optional && pending.payment_required)
                && !self.has_minimum_trigger_targets(pending)?
            {
                unavailable.push(index);
            }
        }
        for index in unavailable.into_iter().rev() {
            self.pending_triggers.remove(index);
        }
        Ok(())
    }

    pub(super) fn has_minimum_trigger_targets(&self, capture: &CapturedTrigger) -> Result<bool> {
        let offers = self.rules.triggers.target_offers(
            capture,
            &self.view(),
            &tcg_ir::vm::TargetBindings::new(),
        )?;
        Ok(offers
            .iter()
            .all(|target| target.candidates.len() >= usize::from(target.count[0])))
    }

    pub(super) fn run_effect(
        &mut self,
        execute: impl FnOnce(&mut Vm<'p>, &mut Self) -> std::result::Result<Progress, VmError>,
    ) -> Result<ChainProgress> {
        let (id, mut vm) = self.resolving.take().ok_or(MatchError::NoResolution)?;
        let progress = execute(&mut vm, self);
        if let Some(winner) = self.terminal_after_effect.take() {
            self.turn.finish(winner);
            self.clear_zone_return()?;
            self.clear_controlled_unit_choice()?;
            self.clear_hand_selection()?;
            self.clear_exchange_restore()?;
            self.clear_finished_information()?;
            self.repeat_execution = None;
            return Ok(ChainProgress::Finished(winner));
        }
        match progress {
            Ok(Progress::Complete(_)) => {
                self.clear_predict_request()?;
                self.clear_zone_return()?;
                self.clear_controlled_unit_choice()?;
                self.clear_hand_selection()?;
                self.clear_exchange_restore()?;
                match self.continue_spell(id) {
                    Ok(progress) => {
                        if matches!(progress, ChainProgress::CleaningUp { .. }) {
                            let stat_cause = self
                                .causal
                                .last_chain_stat_cause
                                .filter(|&(item, _)| item == id.get())
                                .map(|(_, cause)| cause);
                            self.with_active_cause(stat_cause, |this| {
                                this.capture_mighty_crossings()
                            })?;
                            self.observe_live_static_modifiers();
                        }
                        Ok(progress)
                    }
                    Err(error) => {
                        self.resolving = Some((id, vm));
                        Err(error)
                    }
                }
            }
            outcome => {
                self.resolving = Some((id, vm));
                let progress = outcome?;
                self.sync_vm_death_prompt(&progress)?;
                self.sync_predict_request(&progress)?;
                self.sync_deck_inspection(&progress)?;
                self.sync_zone_return(&progress)?;
                self.sync_revealed_hand_choice(id, &progress)?;
                self.sync_controlled_unit_choice(&progress)?;
                self.sync_hand_selection(&progress)?;
                self.sync_exchange_restore(&progress)?;
                self.sync_equipment_detach(&progress)?;
                self.sync_weaponmaster(&progress)?;
                self.sync_split_damage(&progress)?;
                self.sync_counter_energy(&progress)?;
                self.sync_damage_prevention(&progress)?;
                self.sync_producer_fee(&progress)?;
                self.sync_shown_prediction(&progress)?;
                self.sync_optional_zone_move(&progress)?;
                self.sync_instructed_unit(&progress)?;
                self.sync_scoped_spell(&progress)?;
                Ok(ChainProgress::Effect(progress))
            }
        }
    }

    pub(super) fn finish_spell(&mut self, id: ChainId) -> Result<ChainProgress> {
        let item = self
            .turn
            .priority()
            .chain()
            .last()
            .expect("resolving item exists");
        let arrived = if let Item::Spell(spell) = &item.payload {
            self.rules
                .spells
                .discard_resolved(&mut self.entry.world, spell)?
        } else {
            None
        };
        let finished = self.turn.priority_mut().finish_resolution(id)?;
        self.facts.fury_spell_targets.remove(&id.get());
        self.close_resolving_information()?;
        match finished.payload {
            Item::Spell(spell) => {
                self.finish_reflexive_source(id, &spell, arrived);
                if let Some(arrived) = arrived {
                    if let Some(zone) = self.entity_zone(arrived) {
                        self.capture_owned_banish(spell.paid.actor, arrived, zone)?;
                    }
                    self.capture_chain_recycle(arrived)?;
                    self.capture_completed_spell(&spell, arrived)?;
                }
            }
            Item::Activation(activation) => self.capture_completed_activation(&activation)?,
            _ => {}
        }
        Ok(ChainProgress::CleaningUp { id, entered: None })
    }

    pub(super) fn next_ordinal(&self, actor: SeatId) -> Result<NonZeroU16> {
        let previous = self
            .ordinals
            .get(usize::from(actor.index()))
            .copied()
            .ok_or(MatchError::OrdinalOverflow)?;
        previous
            .checked_add(1)
            .and_then(NonZeroU16::new)
            .ok_or_else(|| MatchError::OrdinalOverflow.into())
    }

    pub(super) fn record_announced(
        &mut self,
        actor: SeatId,
        id: ChainId,
        ordinal: NonZeroU16,
    ) -> Result<()> {
        if let Some(Item::Deployment(item)) = self
            .turn
            .priority()
            .chain()
            .last()
            .map(|entry| &entry.payload)
        {
            let source = item.paid.source;
            let tags = self.view().tag_choices(source);
            if !tags.is_empty() {
                self.pending_tag = Some(named_tag::TagAnnouncement {
                    actor,
                    id,
                    ordinal,
                    source,
                    tags,
                });
                return Ok(());
            }
        }
        self.finish_announced(actor, id, ordinal)
    }

    pub(super) fn finish_announced(
        &mut self,
        actor: SeatId,
        id: ChainId,
        ordinal: NonZeroU16,
    ) -> Result<()> {
        let active = self.turn.active();
        let (history, priority) = self.turn.history_and_priority();
        let item = priority
            .chain()
            .last()
            .filter(|entry| entry.id == id)
            .expect("new announcement exists");
        let (played, deployment) = match &item.payload {
            Item::Spell(spell) => (
                CompletedPlay {
                    actor,
                    object: spell.paid.source,
                    definition: spell.definition,
                    kind: CompletedPlayKind::Card {
                        ordinal,
                        payment: &spell.paid.receipt,
                    },
                },
                None,
            ),
            Item::Deployment(deployment) => (
                deployment.completed_play(ordinal),
                Some((deployment.destination, deployment.kind)),
            ),
            Item::Trigger { .. } | Item::Token(_) | Item::Activation(_) => {
                unreachable!("only cards use the paid announcement path")
            }
        };
        self.show_off
            .attach_paid(&self.entry.world, id, played.object, actor);
        if let Some((destination, kind)) = deployment {
            let board = self
                .board
                .view(
                    &self.entry.world,
                    BoardServices {
                        history,
                        resources: None,
                        facts: &self.facts,
                    },
                )
                .with_play_card_type(played.object, self.rules.deployment.play_card_type(kind));
            let sources = self
                .rules
                .deployment
                .local_play_costs()
                .matching_first_play_sources(
                    &board,
                    PlayCostDestination {
                        actor,
                        active,
                        object: played.object,
                        destination,
                    },
                )
                .map_err(DeploymentError::from)?;
            for source in sources {
                history.record_permanent_at(actor, source)?;
            }
        }
        let announcement_facts = history.record_play(
            self.pack,
            &self.entry.world,
            &played,
            deployment.map(|(destination, _)| destination),
        )?;
        let source = played.object;
        match priority
            .last_payload_mut(id)
            .expect("new announcement exists")
        {
            Item::Spell(spell) => {
                spell.announcement_facts = announcement_facts;
                if self.show_off.disclosed_on(id)
                    && let Some(counter) = pack_symbol(self.pack, "counter", "object_disclosed")
                {
                    self.facts.set_counter(source, counter, 1);
                }
                if let Some(might) = self.show_off.disclosed_might(id)
                    && let Some(counter) = pack_symbol(self.pack, "counter", "disclosed_might")
                {
                    self.facts.set_counter(source, counter, might);
                }
                // Count a single finalized spell's actual payment, even if later countered.
                let spent = self
                    .rules
                    .deployment
                    .legend_resources()
                    .spent_energy(&spell.paid.receipt, actor);
                let prior = &mut self.facts.max_spell_energy[usize::from(actor.index())];
                *prior = (*prior).max(spent);
                if matches!(spell.origin(), crate::spells::SpellOrigin::Concealed { .. })
                    && let Some(counter) = pack_symbol(self.pack, "counter", "played_face_down")
                {
                    self.facts.set_counter(source, counter, 1);
                }
                self.facts.next_spell_repeats[usize::from(actor.index())] = 0;
                self.facts.spell_waivers[usize::from(actor.index())].clear();
                let damage =
                    std::mem::take(&mut self.facts.next_spell_damage[usize::from(actor.index())]);
                if damage != 0 {
                    self.facts.spell_damage.insert(source, damage);
                }
                self.facts.repeat_election = None;
            }
            Item::Deployment(deployment) => {
                deployment.announcement_facts = announcement_facts;
                let index = usize::from(actor.index());
                if deployment.kind == DeploymentKind::Unit {
                    self.facts.next_unit_accelerate[index] = false;
                    self.facts.next_unit_any_site[index] = false;
                    self.turn_effects.discounted_plays.extend(
                        self.facts.next_unit_discounts[index]
                            .drain(..)
                            .map(|(donor, _, _)| (id, donor)),
                    );
                    // Reserve a one-shot grant on the paid play. Reactions can
                    // enter first without taking it from the earlier announcement.
                    if std::mem::take(&mut self.facts.next_unit_ready[index]) {
                        deployment.grant_ready_entry();
                    }
                } else {
                    self.facts
                        .used_gear_discounts
                        .extend(self.facts.selected_gear_discounts.drain(..));
                    if deployment.waived_gear_energy {
                        self.facts.gear_waivers[index].pop();
                    }
                }
            }
            _ => unreachable!("only cards use the paid announcement path"),
        }
        self.facts
            .temporary_flow
            .retain(|&(seat, granted)| seat != actor || granted.entity != source.entity);
        self.ordinals[usize::from(actor.index())] = ordinal.get();
        self.finish_scoped_spell_announcement(actor, source);
        self.consume_next_card_discount(actor);
        if let Some((_, donors)) = self.facts.spell_exhaustion.take() {
            self.capture_exhaust_batch(actor, donors.iter().copied())?;
            for donor in donors {
                self.capture_orientation_change(actor, donor)?;
            }
        }
        let donor = self.take_announced_buff_donor(actor, source);
        if let Some(donor) = donor {
            self.spend_unit_buff(donor)?;
        }
        self.capture_announced_targets(id, actor)?;
        if donor.is_some() {
            self.settle_buff_payment(id, actor)?;
        }
        Ok(())
    }

    pub(super) fn was_combat_member(&self, snapshot: &LkiSnapshot) -> bool {
        self.showdown_ledger.as_ref().is_some_and(|ledger| {
            ledger.has_designation_at(snapshot.entity, snapshot.location.zone)
        })
    }
}
