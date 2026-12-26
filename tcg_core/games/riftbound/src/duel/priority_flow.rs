//! 优先级窗口投影、行动选票构造、提交分派与视角观测。

use super::*;

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    pub fn project(&mut self, ballot: Option<ProjectionBallot<'_>>) -> Result<()> {
        if self.spell_target_repair().is_some()
            || self.exchange_election().is_some()
            || self.exchange_restore().is_some()
            || self.deployment_payment().is_some()
            || self.deployment_resources().is_some()
            || self.deployment_object().is_some()
            || self.spell_resources().is_some()
            || self.spell_buff_ballot().is_some()
            || self.spell_target().is_some()
            || self.spell_zone_first().is_some()
            || self.spell_modal().is_some()
            || self.spell_object().is_some()
            || self.targeted_trigger().is_some()
            || self.targeted_trigger_group().is_some()
            || self.opponent_trigger().is_some()
            || self.zone_trigger_choice().is_some()
            || self.trigger_fee_ballot().is_some()
            || self.trigger_object_fee_ballot().is_some()
            || self.spell_opponent().is_some()
            || self.revealed_hand_choice.is_some()
            || self.controlled_unit_choice().is_some()
            || self.replay_ballot().is_some()
            || self.linked_replay_ballot().is_some()
            || self.token_destination().is_some()
            || self.ordered_strike().is_some()
            || self.spell_repeat().is_some()
            || self.spell_repeat_target().is_some()
            || self.board_resolution.has_pending()
            || self.predict.pending_player().is_some()
            || self.shown_prediction_prompt().is_some()
            || self.optional_move.is_some()
            || self.granted_attachment_ballot().is_some()
            || self.equipment_detach.is_some()
            || self.instructed_units.prompt().is_some()
            || self.instructed_spells.prompt().is_some()
            || self.deck_inspection.is_some()
        {
            return Err(BallotError::StaleRequest.into());
        }
        self.rebuild_observers(ballot)?;
        self.replace_priority_projection(if ballot.is_some() {
            ProjectedChoice::External
        } else {
            ProjectedChoice::None
        });
        Ok(())
    }

    /// Fast path for `RiftboundSession` (`standard_route`, empty `deferred`).
    pub(super) fn open_priority_standard(&mut self) -> Result<PriorityPrompt> {
        if matches!(
            self.projected_choice,
            ProjectedChoice::ExhaustedPriority { .. }
        ) && self.pending_tag.is_none()
            && self.pending_triggers.is_empty()
            && self.payment_triggers.is_empty()
            && self.move_contests.is_empty()
            && !self.board_resolution.has_pending()
        {
            let window = self.turn.priority().window();
            let matches_current = matches!(
                &self.projected_choice,
                ProjectedChoice::ExhaustedPriority { turn, ballot, .. }
                    if *turn == self.turn.turn()
                        && ballot.window() == window
                        && Some(ballot.actor()) == window.seat()
            );
            if matches_current
                && let ProjectedChoice::ExhaustedPriority {
                    turn,
                    mut ballot,
                    spell_gaps,
                } = std::mem::replace(&mut self.projected_choice, ProjectedChoice::None)
            {
                let request = self.next_priority_request()?;
                ballot.set_request(request);
                self.rebuild_observers(Some(ballot.projection()))?;
                let actor = ballot.actor();
                self.priority_sequence = request.get();
                self.projected_choice = ProjectedChoice::Priority {
                    turn,
                    ballot,
                    spell_gaps,
                    standard: true,
                };
                return Ok(PriorityPrompt::Choice { request, actor });
            }
        }
        self.open_priority_inner(session::standard_route, &[], true)
    }

    /// Publish the next native seat choice or clear choices at an automatic window.
    /// `deferred` contains declarations already verified by the enclosing rules.
    pub fn open_priority(
        &mut self,
        routes: impl Fn(&WorldState, MoveRoute) -> RouteRule,
        deferred: &[DeferredAction],
    ) -> Result<PriorityPrompt> {
        self.open_priority_inner(routes, deferred, false)
    }

    fn open_priority_inner(
        &mut self,
        routes: impl Fn(&WorldState, MoveRoute) -> RouteRule,
        deferred: &[DeferredAction],
        standard: bool,
    ) -> Result<PriorityPrompt> {
        if self.pending_tag.is_some() {
            return Err(MatchError::PendingResolution.into());
        }
        if let Some(ballot) = self.priority_ballot().filter(|b| b.amount_page()) {
            return Ok(PriorityPrompt::Choice {
                request: ballot.request(),
                actor: ballot.actor(),
            });
        }
        if let Some((request, actor)) = self
            .equipment_followups
            .choice
            .as_ref()
            .and_then(|choice| choice.prompt())
        {
            return Ok(PriorityPrompt::Weaponmaster { request, actor });
        }
        if let Some((request, actor)) = self
            .damage_effects
            .pending
            .as_ref()
            .and_then(|pending| pending.prompt())
        {
            return Ok(PriorityPrompt::DamagePrevention { request, actor });
        }
        if let Some(ballot) = self.spell_buff_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some((request, actor)) = self
            .producer_fee
            .as_ref()
            .and_then(token_producer::ProducerFee::prompt)
        {
            return Ok(PriorityPrompt::TokenProducer {
                request,
                actor,
                paying: true,
            });
        }
        if let Some(ballot) = self.producer_election() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.spell_zone_first() {
            return Ok(PriorityPrompt::SpellZoneFirst {
                request: ballot.request(),
                actor: ballot.option().actor,
                selected_zone: ballot.selected_zone(),
            });
        }
        if let Some((request, actor)) = self
            .counter_energy
            .as_ref()
            .and_then(counter_energy::CounterEnergy::prompt)
        {
            return Ok(PriorityPrompt::CounterEnergy { request, actor });
        }
        if let Some(ballot) = self.chain_spell_choice() {
            return Ok(PriorityPrompt::ChainSpell {
                request: ballot.request(),
                actor: ballot.option().actor,
                stage: ballot.stage(),
            });
        }
        if let Some(ballot) = self.show_off_ballot() {
            let (request, actor, step) = ballot.prompt();
            return Ok(PriorityPrompt::ShowOff {
                request,
                actor,
                step,
            });
        }
        if let Some((request, actor)) = self.shown_prediction_prompt() {
            return Ok(PriorityPrompt::ShownPrediction { request, actor });
        }
        if let Some((request, actor)) = self
            .optional_move
            .and_then(optional_move::OptionalMove::prompt)
        {
            return Ok(PriorityPrompt::OptionalZoneMove { request, actor });
        }
        if let Some(ballot) = self.spell_target_repair() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.exchange_restore() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.exchange_election() {
            return Ok(ballot.prompt());
        }
        if let Some((request, actor)) = self.revealed_hand_prompt() {
            return Ok(PriorityPrompt::RevealedHand { request, actor });
        }
        if let Some(ballot) = self.hand_selection() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.equipment_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.granted_attachment_ballot() {
            return Ok(PriorityPrompt::GrantedAttachment {
                request: ballot.request,
                actor: ballot.choice.actor,
                choosing_equipment: ballot.choosing_equipment(),
            });
        }
        if let Some(ballot) = self.empower_cost_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.spell_opponent() {
            return Ok(PriorityPrompt::SpellOpponent {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some((request, actor)) = self
            .deck_inspection
            .as_ref()
            .and_then(DeckInspection::prompt)
        {
            return Ok(PriorityPrompt::DeckInspection { request, actor });
        }
        if let Some(pending) = self.prediction_request {
            return Ok(PriorityPrompt::Predict {
                request: pending.request,
                actor: pending.actor,
            });
        }
        if let Some((request, actor)) = self
            .equipment_detach
            .and_then(action_observers::EquipmentDetach::prompt)
        {
            return Ok(PriorityPrompt::EquipmentDetach { request, actor });
        }
        if let Some((request, actor)) = self.split_damage.prompt() {
            return Ok(PriorityPrompt::SplitDamage { request, actor });
        }
        if let Some((request, actor, step)) = self.instructed_units.prompt() {
            return Ok(PriorityPrompt::InstructedUnit {
                request,
                actor,
                step,
            });
        }
        if let Some((request, actor)) = self.instructed_spells.prompt() {
            return Ok(PriorityPrompt::InstructedSpellPlay { request, actor });
        }
        if let Some((request, pending)) = self.death_prompt() {
            if self.has_combat_death_choice() {
                return Ok(PriorityPrompt::CombatDeathReplacement {
                    request,
                    actor: pending.chooser(),
                });
            }
            if self.board_resolution.waiting_deployment_cost() {
                return Ok(PriorityPrompt::DeploymentCostReplacement {
                    request,
                    actor: pending.chooser(),
                });
            }
            if self.board_resolution.waiting_spell_cost() {
                return Ok(PriorityPrompt::SpellCostReplacement {
                    request,
                    actor: pending.chooser(),
                });
            }
            if self.board_resolution.waiting_trigger_cost() {
                return Ok(PriorityPrompt::TriggerCostReplacement {
                    request,
                    actor: pending.chooser(),
                });
            }
            return Ok(PriorityPrompt::DeathReplacement {
                request,
                actor: pending.chooser(),
            });
        }
        if let Some(ballot) = self.targeted_trigger() {
            return Ok(trigger_actions::trigger_prompt(ballot));
        }
        if let Some(ballot) = self.targeted_trigger_group() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.opponent_trigger() {
            let request = ballot.request();
            return Ok(PriorityPrompt::TriggerOpponent {
                request: request.request,
                actor: request.chooser,
            });
        }
        if let Some(choice) = self.zone_trigger_choice() {
            return Ok(PriorityPrompt::TriggerZone(choice.prompt()));
        }
        if let Some(ballot) = self.trigger_fee_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.trigger_object_fee_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(choice) = self.controlled_unit_choice() {
            return Ok(choice.prompt());
        }
        if let Some(ballot) = self.replay_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.linked_replay_ballot() {
            return Ok(ballot.prompt());
        }
        if let Some(ballot) = self.token_destination() {
            return Ok(PriorityPrompt::TokenDestination {
                request: ballot.request(),
                actor: ballot.actor(),
            });
        }
        if let Some(ballot) = self.deployment_resources() {
            return Ok(PriorityPrompt::DeploymentResources {
                request: ballot.request(),
                actor: ballot.actor(),
            });
        }
        if let Some((request, pending)) = self.deployment_payment() {
            return Ok(PriorityPrompt::DeploymentPayment {
                request,
                actor: pending.actor(),
            });
        }
        if let Some(ballot) = self.deployment_object() {
            return Ok(PriorityPrompt::DeploymentObject {
                request: ballot.request(),
                actor: ballot.choice().actor,
            });
        }
        if let Some(ballot) = self.spell_resources() {
            return Ok(PriorityPrompt::SpellResources {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(ballot) = self.spell_target() {
            return Ok(PriorityPrompt::SpellTarget {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(ballot) = self.spell_modal() {
            return Ok(PriorityPrompt::SpellModal {
                request: ballot.request(),
                actor: ballot.actor(),
                stage: ballot.stage(),
            });
        }
        if let Some(ballot) = self.spell_object() {
            return Ok(PriorityPrompt::SpellObject {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(ballot) = self.ordered_strike() {
            return Ok(PriorityPrompt::OrderedStrike {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(ballot) = self.spell_repeat() {
            return Ok(PriorityPrompt::SpellRepeat {
                request: ballot.request(),
                actor: ballot.option().actor,
            });
        }
        if let Some(cost) = self.optional_spell_cost() {
            return Ok(cost.prompt());
        }
        if let Some(pending) = self.spell_repeat_target() {
            return Ok(PriorityPrompt::SpellRepeatTarget {
                request: pending.request(),
                actor: pending.option().actor,
            });
        }
        let pre_existing_unplaced = !self.pending_triggers.is_empty()
            && self.turn.priority().window() != Window::PlacingTriggers;
        self.pending_triggers.append(&mut self.payment_triggers);
        let recycled = self.capture_recycled_runes()? > 0;
        self.open_queued_move_contest()?;
        let mighty_captured = self.capture_mighty_crossings()? > 0;
        let mut can_begin_placement = !pre_existing_unplaced || mighty_captured || recycled;
        loop {
            if can_begin_placement
                && !self.pending_triggers.is_empty()
                && self.turn.priority().window().seat().is_some()
            {
                self.begin_trigger_placement()?;
            }
            if self.turn.priority().window() != Window::PlacingTriggers {
                break;
            }
            can_begin_placement = true;
            let reflexive = {
                let mut options = self.trigger_placement_options();
                match (options.next(), options.next()) {
                    (Some(index), None) if !self.pending_triggers[index].has_declaration() => {
                        Some(index)
                    }
                    _ => None,
                }
            };
            let pending_before = self.pending_triggers.len();
            if let Some(index) = reflexive {
                let capture = &self.pending_triggers[index];
                let chooser = capture.chooser;
                if capture.payment_required {
                    if let Some(prompt) = self.open_trigger_fee(chooser, index)? {
                        return Ok(prompt);
                    }
                    if self.turn.priority().window() != Window::PlacingTriggers
                        || self.pending_triggers.len() != pending_before
                    {
                        continue;
                    }
                } else if capture.optional || capture.scheduled_selection.is_some() {
                    if let Some(prompt) = self.open_trigger_targets(chooser, index)? {
                        return Ok(prompt);
                    }
                    if self.turn.priority().window() != Window::PlacingTriggers
                        || self.pending_triggers.len() != pending_before
                    {
                        continue;
                    }
                } else {
                    let chain = self.place_trigger(
                        chooser,
                        index,
                        Announcement {
                            accepted: true,
                            targets: tcg_ir::vm::TargetBindings::new(),
                            payment: None,
                        },
                    )?;
                    self.finish_targeted_trigger(chain)?;
                    // Placing this trigger can make another player's reflexive
                    // ability the next sole choice. Dispatch it before looking
                    // up declarations on the remaining ordinary triggers.
                    continue;
                }
            }
            if self.turn.priority().window() == Window::PlacingTriggers {
                // Any sole-trigger helper may drop an unpayable/unavailable trigger
                // and expose a different player's reflexive or ordinary trigger.
                // Restart the loop whenever the pending wave or window changes.
                if let Some(prompt) = self.open_sole_exchange_trigger()? {
                    return Ok(prompt);
                }
                if self.turn.priority().window() != Window::PlacingTriggers
                    || self.pending_triggers.len() != pending_before
                {
                    continue;
                }
                if let Some(prompt) = self.open_sole_zone_trigger()? {
                    return Ok(prompt);
                }
                if self.turn.priority().window() != Window::PlacingTriggers
                    || self.pending_triggers.len() != pending_before
                {
                    continue;
                }
                if let Some(prompt) = self.open_sole_trigger_fee()? {
                    return Ok(prompt);
                }
                if self.turn.priority().window() != Window::PlacingTriggers
                    || self.pending_triggers.len() != pending_before
                {
                    continue;
                }
                if let Some(prompt) = self.open_sole_token_producer()? {
                    return Ok(prompt);
                }
                if self.turn.priority().window() != Window::PlacingTriggers
                    || self.pending_triggers.len() != pending_before
                {
                    continue;
                }
                if let Some(prompt) = self.open_sole_opponent_trigger()? {
                    return Ok(prompt);
                }
                if self.turn.priority().window() != Window::PlacingTriggers
                    || self.pending_triggers.len() != pending_before
                {
                    continue;
                }
                if let Some(prompt) = self.open_sole_trigger_target()? {
                    return Ok(prompt);
                }
                if self.turn.priority().window() != Window::PlacingTriggers
                    || self.pending_triggers.len() != pending_before
                {
                    continue;
                }
            }
            if self.turn.priority().window() == Window::PlacingTriggers {
                break;
            }
        }
        let window = self.turn.priority().window();
        let Some(actor) = window.seat() else {
            self.project(None)?;
            return Ok(PriorityPrompt::Wait(window));
        };
        self.require_no_pending_triggers()?;
        let request = self.next_priority_request()?;
        let spells = self.discover_spells(actor)?;
        let mut gear_activations = self.discover_gear_activations(actor)?;
        gear_activations.extend(self.discover_granted_equipment(actor)?);
        let hides = self.discover_hide_placements(actor, false)?;
        let energy_hides = self.discover_hide_placements(actor, true)?;
        let revealed_units = self.discover_revealed_units(actor);
        let revealed_gear = self.discover_revealed_gear(actor);
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let choices = PriorityChoices {
            deployments: &self.rules.deployment,
            movement: &self.movement(),
            fields: &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
        };
        let (open_site, extra_gankers, base_routes) = if matches!(window, Window::Main(_)) {
            (
                self.open_route_site(),
                self.extra_gankers(),
                self.base_move_routes(actor)?,
            )
        } else {
            (None, Vec::new(), layers::MoveLimits::default())
        };
        let mut ballot = choices.populate_ballot(
            &DeploymentContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                runes: &self.rules.runes,
                board: &board,
            },
            &self.turn,
            PriorityBallot::new(
                request,
                actor,
                window,
                std::mem::take(&mut self.priority_buffers),
            ),
            layers::move_rules(
                &self.board,
                self.rules.move_restriction,
                open_site,
                &self.turn_effects.movement_locks,
                &extra_gankers,
                base_routes,
                routes,
            ),
            PriorityPrivateOptions {
                spells: &spells.options,
                gear_activations: &gear_activations,
                hides: &hides,
                revealed_units: &revealed_units,
                revealed_gear: &revealed_gear,
            },
            deferred,
        )?;
        self.append_discounted_gear(actor, &mut ballot)?;
        for option in energy_hides {
            ballot.push(PriorityAction::HideForEnergy(option))?;
        }
        self.rebuild_observers(Some(ballot.projection()))?;
        let actor = ballot.actor();
        self.priority_sequence = request.get();
        self.replace_priority_projection(ProjectedChoice::Priority {
            turn: self.turn.turn(),
            ballot,
            spell_gaps: spells.gaps,
            standard,
        });
        Ok(PriorityPrompt::Choice { request, actor })
    }

    /// Bind a seat's option against its last projection before running the command.
    /// A Move returns the group selection continuation before units are exhausted.
    pub fn submit_priority(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
        routes: impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<PrioritySubmission> {
        let ballot = self.priority_ballot().ok_or(BallotError::StaleRequest)?;
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let action = ballot.bind(
            &self.entry.world,
            self.turn.priority().window(),
            cache,
            actor,
            response,
        )?;
        let action = match action {
            PriorityAction::DiscountedGear(option, mask) => {
                self.select_gear_discounts(actor, mask)?;
                PriorityAction::Deploy(option)
            }
            PriorityAction::DiscountedReveal(option, mask) => {
                self.select_gear_discounts(actor, mask)?;
                PriorityAction::RevealGear(option)
            }
            other => other,
        };
        if let Some(submission) = self.offer_show_off(action)? {
            return Ok(submission);
        }
        let result = match action {
            PriorityAction::DiscountedGear(..) | PriorityAction::DiscountedReveal(..) => {
                unreachable!()
            }
            PriorityAction::Deploy(option) => {
                return self.select_deployment(option.choice, Some(option.acceleration));
            }
            PriorityAction::ActivateGear(option) => {
                return self.select_gear_activation(option);
            }
            PriorityAction::Move(command) => {
                PrioritySubmission::Move(self.prepare_move(command, routes)?)
            }
            PriorityAction::Rune(action) => {
                if action.kind == crate::resources::RuneActionKind::Exhaust
                    && self.pending_triggers.is_empty()
                    && self.payment_triggers.is_empty()
                    && !self.board.has_copy_layer()
                    && matches!(
                        self.projected_choice,
                        ProjectedChoice::Priority { standard: true, .. }
                    )
                    && self.rune_exhaust_ballot_is_safe(actor)
                {
                    let receipt = self.rules.runes.commit(
                        &mut self.entry.world,
                        &mut self.resources,
                        self.turn.priority_mut(),
                        actor,
                        action,
                    )?;
                    if self.pending_triggers.is_empty() && self.payment_triggers.is_empty() {
                        if let ProjectedChoice::Priority {
                            turn,
                            mut ballot,
                            spell_gaps,
                            ..
                        } = std::mem::replace(&mut self.projected_choice, ProjectedChoice::None)
                        {
                            if ballot.remove_exhaust_rune(action.source) {
                                self.projected_choice = ProjectedChoice::ExhaustedPriority {
                                    turn,
                                    ballot,
                                    spell_gaps,
                                };
                            } else {
                                self.priority_buffers = ballot.into_empty_buffers();
                            }
                        }
                    } else {
                        self.invalidate_priority_ballot();
                    }
                    return Ok(PrioritySubmission::Rune(receipt));
                }
                PrioritySubmission::Rune(self.rune(actor, action)?)
            }
            PriorityAction::LegendResource(action) => {
                if let crate::legend_resources::ActivationCredit::AmountRange {
                    first, last, ..
                } = action.value()
                {
                    return self.select_resource_amount(actor, action, first, last);
                }
                if let Some(target) = self
                    .rules
                    .deployment
                    .legend_resources()
                    .destroy_cost(self.world(), action)
                {
                    let mut next = self.clone();
                    let added = next.activate_legend_resource(actor, action)?;
                    let submission = next.begin_card_cost_death(
                        board_resolution::PaidCardDestroy::Resource(added, target),
                        self.resources.clone(),
                    )?;
                    *self = next;
                    submission
                } else {
                    PrioritySubmission::LegendResource(
                        self.activate_legend_resource(actor, action)?,
                    )
                }
            }
            PriorityAction::Hide(option) => {
                return self.select_hide(option.choice, false);
            }
            PriorityAction::HideForEnergy(option) => {
                return self.select_hide(option.choice, true);
            }
            PriorityAction::RevealUnit(option) => {
                PrioritySubmission::RevealUnit(self.reveal_unit(option)?)
            }
            PriorityAction::RevealGear(option) => {
                PrioritySubmission::RevealGear(self.reveal_gear(option.choice)?)
            }
            PriorityAction::Spell(option) => {
                return self.select_spell(option);
            }
            PriorityAction::EndTurn => {
                self.begin_ending(actor)?;
                PrioritySubmission::EndTurn
            }
            PriorityAction::Pass => PrioritySubmission::Passed(self.pass(actor)?),
            PriorityAction::Unsupported(action) => PrioritySubmission::Unsupported(action),
        };
        self.invalidate_priority_ballot();
        Ok(result)
    }

    pub fn observe(&self, seat: SeatId) -> Option<DuelObservation<'_>> {
        let cache = self.entry.observers.get(usize::from(seat.index()))?;
        let enemy = SeatId::new(1 - seat.index())?;
        let is_current = cache.is_current(&self.entry.world);
        let board = cache.observe_view();
        let chain = self.turn.priority().chain();
        let declared_chain_players = if chain.is_empty() {
            Vec::new()
        } else {
            chain
                .iter()
                .filter_map(|entry| match &entry.payload {
                    Item::Trigger { prepared, .. } => {
                        prepared.player_target().map(|player| (entry.id, player))
                    }
                    Item::Spell(spell) => spell.declared_player().map(|player| (entry.id, player)),
                    _ => None,
                })
                .collect()
        };
        // Fast path: standard Priority ballot with no side-prompt fields active.
        if matches!(self.projected_choice, ProjectedChoice::Priority { .. })
            && self.producer_fee.is_none()
            && self.counter_energy.is_none()
            && self.damage_effects.pending.is_none()
            && self.equipment_followups.choice.is_none()
            && self.equipment_detach.is_none()
            && !self.split_damage.waiting()
            && self.optional_move.is_none()
            && self.revealed_hand_choice.is_none()
            && self.prediction_request.is_none()
            && self.deck_inspection.is_none()
            && self.inspection_pause.is_none()
            && self.death_prompt().is_none()
            && self.instructed_units.prompt().is_none()
            && self.instructed_spells.prompt().is_none()
            && self.shown_prediction_prompt().is_none()
        {
            let ballot = self
                .priority_ballot()
                .filter(|ballot| ballot.actor() == seat && !board.cards.is_empty() && is_current);
            let candidates = ballot.is_some().then_some(board.candidates).flatten();
            return Some(DuelObservation {
                token_producer_request: None,
                counter_energy_request: None,
                chain_spell: None,
                board,
                visibility: ObserverVisibility {
                    show_off: &self.show_off,
                    inspection: None,
                    information: self.information_view(),
                    predict: &self.predict,
                },
                information_events: &self.information_events,
                exchange_election_request: None,
                exchange_restore_request: None,
                opponent_request: None,
                zone_trigger: None,
                trigger_fee_request: None,
                detach_equipment_request: None,
                split_damage_request: None,
                show_off_request: None,
                shown_prediction_request: None,
                optional_zone_move_request: None,
                instructed_unit_request: None,
                instructed_spell_play_request: None,
                spell_opponent_request: None,
                spell_buff_request: None,
                damage_prevention_request: None,
                spell_zone_first_request: None,
                revealed_hand_request: None,
                hand_selection_request: None,
                equipment_host_request: None,
                weaponmaster_request: None,
                granted_attachment_request: None,
                equipment_cost_request: None,
                empower_cost_request: None,
                controlled_unit_request: None,
                instructed_spell_request: None,
                linked_replay: None,
                token_destination: None,
                declared_chain_players,
                chain,
                ballot,
                candidates,
                deployment_resources: None,
                deployment_object: None,
                spell_resources: None,
                spell_target: None,
                spell_target_budget: None,
                spell_target_deflect_cap: None,
                spell_target_repair: None,
                spell_modal: None,
                spell_object: None,
                trigger_target: None,
                ordered_strike: None,
                spell_repeat: None,
                spell_repeat_target: None,
                optional_spell_cost_request: None,
                prediction: None,
                deck_inspection: None,
                inspection_choice: None,
                world: &self.entry.world,
                observer: cache,
                facts: &self.facts,
                hidden: &self.hidden,
                death_replacement: None,
                deployment_payment: None,
                hidden_reserve: self
                    .entry
                    .zones
                    .owned(enemy, SeatZone::BattlefieldReserve)?,
                turn: self.turn.turn(),
                phase: self.turn.phase(),
                active: self.turn.active(),
                priority: self.turn.priority().window().seat(),
                points: [
                    self.turn.scores().points(SeatId::new(0)?).ok()?,
                    self.turn.scores().points(SeatId::new(1)?).ok()?,
                ],
            });
        }
        let token_producer_request = self
            .producer_fee
            .as_ref()
            .and_then(token_producer::ProducerFee::prompt)
            .filter(|&(_, actor)| actor == seat && is_current)
            .map(|(request, _)| (request, true))
            .or_else(|| {
                self.producer_election()
                    .filter(|_| is_current)
                    .and_then(|election| election.request_for(seat))
                    .map(|request| (request, false))
            });
        let counter_energy_request = self
            .counter_energy
            .as_ref()
            .and_then(counter_energy::CounterEnergy::prompt)
            .filter(|&(_, actor)| seat == actor && is_current)
            .map(|(request, _)| request);
        let chain_spell = self
            .chain_spell_choice()
            .filter(|ballot| ballot.option().actor == seat && is_current);
        let ballot = self
            .priority_ballot()
            .filter(|ballot| ballot.actor() == seat && !board.cards.is_empty() && is_current);
        let spell_modal = self.spell_modal().filter(|ballot| ballot.actor() == seat);
        let target_ballot = self
            .spell_target()
            .filter(|ballot| ballot.option().actor == seat);
        let spell_target = target_ballot.map(SpellTargetBallot::request);
        let spell_target_budget = target_ballot
            .and_then(SpellTargetBallot::budget)
            .or_else(|| {
                self.spell_zone_first()
                    .filter(|b| b.option().actor == seat)
                    .and_then(|b| b.budget)
            })
            .or_else(|| {
                self.spell_repeat_target()
                    .filter(|r| r.option().actor == seat)
                    .and_then(SpellRepeatTargets::budget)
            });
        let spell_target_repair = self
            .spell_target_repair()
            .and_then(|ballot| ballot.visible(seat, cache, &self.entry.world));
        let spell_resources = self
            .spell_resources()
            .filter(|ballot| ballot.option().actor == seat)
            .map(SpellResourceBallot::request);
        let spell_object = self
            .spell_object()
            .filter(|ballot| ballot.option().actor == seat)
            .map(crate::spells::SpellObjectBallot::request);
        let trigger_target = self
            .targeted_trigger()
            .filter(|ballot| ballot.request().chooser == seat && is_current)
            .map(|ballot| (ballot.request().request, ballot.stage()))
            .or_else(|| {
                self.targeted_trigger_group()
                    .filter(|ballot| ballot.request.chooser == seat && is_current)
                    .map(|ballot| (ballot.request.request, TriggerTargetStage::Target))
            });
        let exchange_election_request = self
            .exchange_election()
            .and_then(|ballot| ballot.visible_request(seat, cache, &self.entry.world));
        let exchange_restore_request = self
            .exchange_restore()
            .and_then(|ballot| ballot.visible_request(seat, cache, &self.entry.world));
        let opponent_request = self
            .opponent_trigger()
            .filter(|ballot| ballot.request().chooser == seat && is_current)
            .map(|ballot| ballot.request().request);
        let zone_trigger = self
            .zone_trigger_choice()
            .map(|choice| choice.prompt())
            .filter(|prompt| prompt.actor == seat && is_current);
        let spell_opponent_request = self
            .spell_opponent()
            .filter(|ballot| ballot.option().actor == seat && is_current)
            .map(crate::spells::SpellOpponentBallot::request);
        let spell_buff_request = self
            .spell_buff_ballot()
            .and_then(|ballot| ballot.visible_request(seat, is_current));
        let damage_prevention_request = self
            .damage_effects
            .pending
            .as_ref()
            .and_then(|pending| pending.prompt())
            .filter(|&(_, actor)| seat == actor && is_current)
            .map(|(request, _)| request);
        let spell_zone_first_request = self
            .spell_zone_first()
            .filter(|ballot| ballot.option().actor == seat && is_current)
            .map(|ballot| (ballot.request(), ballot.selected_zone()));
        let revealed_hand_request = self
            .revealed_hand_prompt()
            .filter(|(_, actor)| *actor == seat && is_current)
            .map(|(request, _)| request);
        let hand_selection_request = self
            .hand_selection()
            .and_then(|ballot| ballot.visible_request(seat, is_current));
        let equipment_host_request = self
            .equipment_ballot()
            .and_then(|ballot| ballot.visible_request(seat, is_current));
        let weaponmaster_request = self
            .equipment_followups
            .choice
            .as_ref()
            .and_then(|choice| choice.prompt())
            .filter(|&(_, actor)| actor == seat && is_current)
            .map(|(request, _)| request);
        let granted_attachment_request = self
            .granted_attachment_ballot()
            .filter(|ballot| ballot.choice.actor == seat && is_current)
            .map(|ballot| (ballot.request, ballot.choosing_equipment()));
        let equipment_cost_request = self
            .equipment_ballot()
            .and_then(|ballot| ballot.visible_cost_request(seat, is_current));
        let empower_cost_request = self
            .empower_cost_ballot()
            .and_then(|ballot| ballot.visible_request(seat, is_current));
        let controlled_unit_request = self
            .controlled_unit_choice()
            .and_then(|choice| choice.visible_request(seat, cache, &self.entry.world));
        let instructed_spell_request = self.instructed_spell_request(seat, is_current);
        let trigger_fee_request = self
            .trigger_fee_ballot()
            .and_then(|ballot| ballot.visible_request(seat, is_current))
            .or_else(|| {
                self.trigger_object_fee_ballot()
                    .and_then(|ballot| ballot.visible_request(seat, is_current))
            });
        let detach_equipment_request = self
            .equipment_detach
            .and_then(action_observers::EquipmentDetach::prompt)
            .filter(|&(_, actor)| actor == seat && is_current)
            .map(|(request, _)| request);
        let split_damage_request = self
            .split_damage
            .prompt()
            .filter(|&(_, actor)| actor == seat && is_current)
            .map(|(request, _)| request);
        let show_off_request = self
            .show_off_ballot()
            .map(show_off::ShowOffBallot::prompt)
            .filter(|&(_, actor, _)| actor == seat && is_current)
            .map(|(request, _, step)| (request, step));
        let shown_prediction_request = self
            .shown_prediction_prompt()
            .filter(|&(_, actor)| actor == seat && is_current)
            .map(|(request, _)| request);
        let optional_zone_move_request = self
            .optional_move
            .and_then(optional_move::OptionalMove::prompt)
            .filter(|&(_, actor)| actor == seat && is_current)
            .map(|(request, _)| request);
        let instructed_unit_request = self
            .instructed_units
            .prompt()
            .filter(|&(_, actor, _)| actor == seat && is_current)
            .map(|(request, _, step)| (request, step));
        let instructed_spell_play_request = self
            .instructed_spells
            .prompt()
            .filter(|&(_, actor)| actor == seat && is_current)
            .map(|(request, _)| request);
        let linked_replay = self.visible_linked_replay(seat, is_current);
        let token_destination = self
            .token_destination()
            .filter(|ballot| ballot.actor() == seat && is_current)
            .map(|ballot| (ballot.request(), ballot.options_for(seat)));
        let ordered_strike = self
            .ordered_strike()
            .filter(|ballot| ballot.option().actor == seat);
        let spell_repeat = self
            .spell_repeat()
            .filter(|ballot| ballot.option().actor == seat)
            .map(|ballot| (ballot.request(), ballot.options_for(seat)));
        let repeat_target_ballot = self
            .spell_repeat_target()
            .filter(|pending| pending.option().actor == seat);
        let spell_repeat_target = repeat_target_ballot.map(SpellRepeatTargets::request);
        let optional_spell_cost_request = self
            .optional_spell_cost()
            .and_then(|cost| cost.visible_request(seat, is_current));
        let spell_target_deflect_cap = target_ballot
            .and_then(SpellTargetBallot::deflect_cap)
            .or_else(|| spell_target_budget.and_then(|b| b.max_total_deflect))
            .or_else(|| repeat_target_ballot.and_then(SpellRepeatTargets::deflect_cap));
        let deployment_resources = self
            .deployment_resources()
            .filter(|ballot| ballot.actor() == seat)
            .map(DeploymentResourceBallot::request);
        let deployment_object = self
            .deployment_object()
            .filter(|ballot| ballot.choice().actor == seat)
            .map(crate::deployment::DeploymentObjectBallot::request);
        let prediction = self
            .prediction_request
            .filter(|pending| pending.actor == seat)
            .map(|pending| pending.request);
        let deck_inspection = self
            .deck_inspection
            .as_ref()
            .and_then(DeckInspection::prompt)
            .filter(|&(_, actor)| actor == seat)
            .map(|(request, _)| request);
        let death_replacement = self
            .death_prompt()
            .filter(|(_, pending)| pending.chooser() == seat)
            .map(|(request, pending)| (request, pending.options_for(seat)));
        let deployment_payment = self
            .deployment_payment()
            .filter(|(_, pending)| pending.actor() == seat)
            .map(|(request, pending)| (request, pending.options_for(seat)));
        let session_special = is_current
            && board
                .candidates
                .and_then(|choices| choices.first())
                .is_some_and(|choice| match choice.kind {
                    session::PAY_OPTIONAL_DEPLOYMENT | session::SKIP_OPTIONAL_DEPLOYMENT => {
                        deployment_payment.is_some()
                    }
                    session::SELECT_DEATH_REPLACEMENT => death_replacement.is_some(),
                    _ => false,
                });
        let candidates = (ballot.is_some()
            || deployment_resources.is_some()
            || deployment_object.is_some()
            || spell_resources.is_some()
            || spell_target.is_some()
            || spell_target_repair.is_some()
            || spell_modal.is_some()
            || spell_object.is_some()
            || trigger_target.is_some()
            || exchange_election_request.is_some()
            || exchange_restore_request.is_some()
            || opponent_request.is_some()
            || zone_trigger.is_some()
            || trigger_fee_request.is_some()
            || detach_equipment_request.is_some()
            || split_damage_request.is_some()
            || show_off_request.is_some()
            || shown_prediction_request.is_some()
            || optional_zone_move_request.is_some()
            || instructed_unit_request.is_some()
            || instructed_spell_play_request.is_some()
            || spell_opponent_request.is_some()
            || spell_buff_request.is_some()
            || damage_prevention_request.is_some()
            || spell_zone_first_request.is_some()
            || revealed_hand_request.is_some()
            || hand_selection_request.is_some()
            || equipment_host_request.is_some()
            || weaponmaster_request.is_some()
            || granted_attachment_request.is_some()
            || equipment_cost_request.is_some()
            || empower_cost_request.is_some()
            || controlled_unit_request.is_some()
            || chain_spell.is_some()
            || counter_energy_request.is_some()
            || token_producer_request.is_some()
            || instructed_spell_request.is_some()
            || linked_replay.is_some()
            || token_destination.is_some()
            || ordered_strike.is_some()
            || spell_repeat.is_some()
            || spell_repeat_target.is_some()
            || optional_spell_cost_request.is_some()
            || prediction.is_some()
            || deck_inspection.is_some()
            || session_special
            || matches!(self.projected_choice, ProjectedChoice::External))
        .then_some(board.candidates)
        .flatten();
        Some(DuelObservation {
            token_producer_request,
            counter_energy_request,
            chain_spell,
            board,
            visibility: ObserverVisibility {
                show_off: &self.show_off,
                inspection: self.deck_inspection.as_ref(),
                information: self.information_view(),
                predict: &self.predict,
            },
            information_events: &self.information_events,
            exchange_election_request,
            exchange_restore_request,
            opponent_request,
            zone_trigger,
            trigger_fee_request,
            detach_equipment_request,
            split_damage_request,
            show_off_request,
            shown_prediction_request,
            optional_zone_move_request,
            instructed_unit_request,
            instructed_spell_play_request,
            spell_opponent_request,
            spell_buff_request,
            damage_prevention_request,
            spell_zone_first_request,
            revealed_hand_request,
            hand_selection_request,
            equipment_host_request,
            weaponmaster_request,
            granted_attachment_request,
            equipment_cost_request,
            empower_cost_request,
            controlled_unit_request,
            instructed_spell_request,
            linked_replay,
            token_destination,
            declared_chain_players,
            chain,
            ballot,
            candidates,
            deployment_resources,
            deployment_object,
            spell_resources,
            spell_target,
            spell_target_budget,
            spell_target_deflect_cap,
            spell_target_repair,
            spell_modal,
            spell_object,
            trigger_target,
            ordered_strike,
            spell_repeat,
            spell_repeat_target,
            optional_spell_cost_request,
            prediction,
            deck_inspection,
            inspection_choice: self
                .inspection_pause
                .as_ref()
                .and_then(|plan| plan.choice_for(seat)),
            world: &self.entry.world,
            observer: cache,
            facts: &self.facts,
            hidden: &self.hidden,
            death_replacement,
            deployment_payment,
            hidden_reserve: self
                .entry
                .zones
                .owned(enemy, SeatZone::BattlefieldReserve)?,
            turn: self.turn.turn(),
            phase: self.turn.phase(),
            active: self.turn.active(),
            priority: self.turn.priority().window().seat(),
            points: [
                self.turn.scores().points(SeatId::new(0)?).ok()?,
                self.turn.scores().points(SeatId::new(1)?).ok()?,
            ],
        })
    }

    pub(super) fn priority_ballot(&self) -> Option<&PriorityBallot> {
        match &self.projected_choice {
            ProjectedChoice::Priority { turn, ballot, .. }
                if *turn == self.turn.turn()
                    && ballot.window() == self.turn.priority().window()
                    && self.pending_triggers.is_empty() =>
            {
                Some(ballot)
            }
            _ => None,
        }
    }

    pub(super) fn next_priority_request(&self) -> Result<NonZeroU32> {
        self.priority_sequence
            .checked_add(1)
            .and_then(NonZeroU32::new)
            .ok_or_else(|| MatchError::PrioritySequenceExhausted.into())
    }

    pub(super) fn deployment_payment(&self) -> Option<(NonZeroU32, &PendingDeploymentPayment)> {
        match &self.projected_choice {
            ProjectedChoice::DeploymentPayment { request, pending }
                if self.turn.priority().window().seat() == Some(pending.actor())
                    && self.pending_triggers.is_empty() =>
            {
                Some((*request, pending))
            }
            _ => None,
        }
    }

    pub(super) fn invalidate_priority_ballot(&mut self) {
        if !matches!(
            self.projected_choice,
            ProjectedChoice::None | ProjectedChoice::External
        ) {
            self.replace_priority_projection(ProjectedChoice::None);
        }
    }

    pub(super) fn replace_priority_projection(&mut self, next: ProjectedChoice) {
        if let ProjectedChoice::Priority { ballot, .. }
        | ProjectedChoice::ExhaustedPriority { ballot, .. } =
            std::mem::replace(&mut self.projected_choice, next)
        {
            self.priority_buffers = ballot.into_empty_buffers();
        }
    }
}
