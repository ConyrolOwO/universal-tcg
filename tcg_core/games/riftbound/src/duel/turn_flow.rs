//! 回合阶段推进、得分区计分、符文导引、抓牌与移动流程。

use super::*;

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    pub fn set_point_prevention(&mut self, seat: SeatId, prevents: bool) -> Result<()> {
        let Some(value) = self.point_prevention.get_mut(usize::from(seat.index())) else {
            return Err(MatchError::Window(self.turn.priority().window()).into());
        };
        *value = prevents;
        Ok(())
    }

    pub fn set_protected_chain(&mut self, protected: Vec<ChainId>) {
        self.protected_chain = protected;
    }

    pub fn rune(&mut self, actor: SeatId, action: RuneAction) -> Result<PaymentReceipt> {
        self.capture_recycled_runes()?;
        let receipt = self.rules.runes.commit(
            &mut self.entry.world,
            &mut self.resources,
            self.turn.priority_mut(),
            actor,
            action,
        )?;
        self.capture_recycled_runes()?;
        self.invalidate_priority_ballot();
        Ok(receipt)
    }

    pub fn pass(&mut self, actor: SeatId) -> Result<Window> {
        if self.spell_modal().is_some() {
            return Err(BallotError::StaleRequest.into());
        }
        self.require_no_pending_triggers()?;
        let window = self.turn.priority_mut().pass(actor)?;
        self.invalidate_priority_ballot();
        Ok(window)
    }

    pub fn begin_ending(&mut self, actor: SeatId) -> Result<()> {
        self.require_no_pending_triggers()?;
        self.turn.begin_ending(actor)?;
        self.facts.play_permissions.retain(|&(owner, object)| {
            owner != actor && self.entry.world.resolve_entity(object).is_some()
        });
        // Ordinary ending effects have no subject. Equipment with an attached
        // subject must still capture its own host in the dedicated pass below.
        if let Some(kind) = self.event_kind("ending_step") {
            self.capture_event(&board_event(kind, actor, None), |_, _| 0)?;
        }
        self.capture_attached_ending(actor)?;
        self.capture_ending_units()?;
        self.recall_borrowed_units()?;
        self.invalidate_priority_ballot();
        for field in self.fields.into_iter().take(self.field_count()) {
            if field.controller == Some(actor) {
                self.capture_local_field("local_battlefield_ending_step", actor, field.site)?;
            }
        }
        let scheduled = std::mem::take(&mut self.turn_effects.ending);
        self.append_trigger_captures(scheduled)?;
        Ok(())
    }

    pub fn finish_ending(&mut self) -> Result<SeatId> {
        self.require_no_pending_triggers()?;
        self.finish_delayed_turn()?;
        let next = self.turn.finish_ending(&mut self.resources)?;
        self.facts
            .play_permissions
            .retain(|&(_, object)| self.entry.world.resolve_entity(object).is_some());
        self.facts.max_spell_energy = [0; 2];
        self.facts.spell_locks = [false; 2];
        self.facts.unit_locks = [false; 2];
        self.facts.gear_locks = [false; 2];
        self.facts.used_gear_discounts.clear();
        self.facts.selected_gear_discounts.clear();
        self.facts.attached_this_turn.clear();
        self.facts.sacrifice_recalls_this_turn.clear();
        self.facts.unit_events_this_turn.clear();
        self.facts.next_unit_ready = [false; 2];
        self.facts.enter_ready_this_turn = [false; 2];
        self.facts.site_events_this_turn.clear();
        self.show_off.begin_turn();
        self.turn_effects.movement_locks.clear();
        self.turn_effects.discounted_plays.clear();
        self.turn_effects.ending_units.clear();
        self.turn_effects.death_watchers.clear();
        self.expire_information()?;
        self.clear_legend_resources()?;
        self.ordinals = [0; 2];
        self.completed_ordinals = [0; 2];
        self.successful_draws = [0; 2];
        self.board_resolution.clear_turn_registrations();
        self.facts.expire_next_card_discounts();
        self.facts.next_spell_repeats = [0; 2];
        self.resources.reset_spending();
        self.facts.next_unit_accelerate = [false; 2];
        self.facts.next_unit_any_site = [false; 2];
        self.facts.next_spell_damage = [0; 2];
        self.facts.spell_damage.clear();
        self.facts.spell_damage_counts.clear();
        self.facts.gear_waivers = Default::default();
        self.facts.spell_waivers = Default::default();
        self.facts.used_token_duplicators.clear();
        self.facts.buff_bonus = [0; 2];
        self.facts.free_hiding = [false; 2];
        if let Some(counter) = self.rules.symbols.ctr_double_damage {
            self.facts.clear_counter(counter);
        }
        self.facts.repeat_election = None;
        self.facts.temporary_flow.clear();
        self.damage_effects.shields.clear();
        self.damage_effects.global.clear();
        self.damage_effects.credits.clear();
        self.beginning_dispatched = false;
        if let Some(damage) = self.rules.symbols.ctr_damage {
            self.facts.clear_counter(damage);
        }
        self.board.set_time(u64::from(self.turn.turn()));
        self.expire_board_layers()?;
        Ok(next.seat)
    }

    pub fn awaken(&mut self, skip_units: bool) -> Result<Vec<EntityRef>> {
        let active = self.turn.active();
        let skip_units = skip_units || self.view().restricts_entry_rule(active, "awaken_unit");
        let skip_entities: Vec<EntityRef> = if skip_units
            || (self.board.rule_flags(self.world(), &self.facts)
                & crate::board_view::RULE_BOARD_TARGET_RESTRICTIONS)
                == 0
        {
            Vec::new()
        } else {
            let unit = self.rules.symbols.card_type_unit;
            let view = self.view();
            self.friendly_permanents(active)
                .filter(|&object| {
                    unit.is_some_and(|kind| view.has_card_type(object, kind) == Some(true))
                        && view.prevents_unit_awaken(object)
                })
                .collect()
        };
        let changed = self.turn.awaken_filtered(
            self.pack,
            &mut self.entry.world,
            skip_units,
            &skip_entities,
        )?;
        let actor = self.turn.active();
        self.facts.beginning_player = Some(actor);
        for &object in &changed {
            self.capture_orientation_change(actor, object)?;
        }
        Ok(changed)
    }

    pub(super) fn refresh_victory_target(&mut self) {
        let bonus = if (self.board.rule_flags(self.world(), &self.facts)
            & crate::board_view::RULE_SCORING_RULES)
            == 0
        {
            0
        } else {
            self.battlefield_sources()
                .filter(|site| {
                    self.view().scoring_rule(
                        self.turn.active(),
                        site.card,
                        "increased_victory_score",
                    )
                })
                .count() as u32
        };
        self.threshold = THRESHOLD.saturating_add(bonus);
        self.turn.scores_mut().set_victory_target(self.threshold);
    }

    pub(super) fn prevents_point_gain(&self, player: SeatId) -> bool {
        self.point_prevention[usize::from(player.index())]
            || ((self.board.rule_flags(self.world(), &self.facts)
                & crate::board_view::RULE_SCORING_RULES)
                != 0
                && self
                    .zones()
                    .active_battlefields(self.world())
                    .flat_map(|site| self.world().members(site).unwrap_or_default())
                    .filter_map(|&id| self.world().bind_entity(id))
                    .any(|object| {
                        self.view()
                            .scoring_rule(player, object, "prevent_point_gain")
                    }))
    }

    pub fn score(
        &mut self,
        score: BattlefieldScore,
        mut policy: ScorePolicy,
    ) -> Result<BattlefieldOutcome> {
        policy.threshold = self.threshold;
        if policy.replace_point_with_draw.is_none()
            && (self.view().board_rule_flags() & crate::board_view::RULE_SCORING_RULES) != 0
        {
            policy.replace_point_with_draw = self.world().entities().find_map(|(entity, state)| {
                let source = EntityRef {
                    entity,
                    incarnation: state.incarnation,
                };
                self.view()
                    .scoring_rule(score.actor, source, "replace_site_point_with_draw")
                    .then_some(source)
            });
        }
        policy.point_gain_prevented |= self.prevents_point_gain(score.actor);
        policy.battlefield_prevented |=
            self.view()
                .restricts_site_action(score.actor, score.site, "score");
        let controller = self
            .fields
            .iter()
            .find(|field| field.site == score.site)
            .and_then(|field| field.controller);
        let result = self.turn.score_site(score, controller, policy)?;
        if let BattlefieldOutcome::Scored { award, .. } = result {
            if matches!(
                award,
                BattlefieldAward::ConquerDraw | BattlefieldAward::ReplacementDraw { .. }
            ) {
                self.take_cards(score.actor, DeckAction::Draw, 1)?;
                if let Some(winner) = self.terminal_after_effect.take() {
                    self.turn.finish(winner);
                    self.clear_finished_information()?;
                    return Ok(result);
                }
            }
            self.capture_score(score)?;
        }
        Ok(result)
    }

    /// Dispatch the first Beginning window before Hold and Channel. The printed
    /// battlefield remains the effect source while the active player is its actor.
    pub fn capture_beginning(&mut self) -> Result<usize> {
        if self.turn.phase() != TurnPhase::Beginning || self.beginning_dispatched {
            return Err(MatchError::Window(self.turn.priority().window()).into());
        }
        let actor = self.turn.active();
        let Some(kind) = self.event_kind("beginning_phase_start") else {
            return Ok(0);
        };
        let mut pending = Vec::new();
        let sites = self.battlefield_sources();
        let global = board_event(kind, actor, None);
        let view = self.view();
        pending.extend(self.rules.triggers.capture_board_filtered(
            &self.entry.world,
            &view,
            &global,
            actor,
            |_, _| 0,
            |candidate| !sites.clone().any(|site| site.card == candidate),
        )?);
        for site in sites {
            let event = board_event(kind, actor, Some(site.card));
            pending.extend(self.rules.triggers.capture_board_donor(
                &self.entry.world,
                &view,
                &event,
                actor,
                |_, _| 0,
                site.card,
            )?);
        }
        self.beginning_dispatched = true;
        self.capture_copied_temporary(actor, &mut pending);
        pending.retain(|trigger| {
            let temporary = self.rules.triggers.declaration(trigger).is_ok_and(|spec| {
                spec.keyword
                    .is_some_and(|keyword| keyword.name == "Temporary")
            });
            !temporary
                || self.entity_zone(trigger.origin.source).is_none_or(|site| {
                    !self
                        .view()
                        .restricts_local_unit_site_action(actor, site, "capture_temporary")
                })
        });
        let count = pending.len();
        self.pending_triggers.extend(pending);
        Ok(count)
    }

    pub(super) fn capture_score(&mut self, score: BattlefieldScore) -> Result<()> {
        let first = self.pending_triggers.len();
        let (site_event, unit_event) = match score.kind {
            UnitScoringKind::Hold => ("battlefield_hold", "hold"),
            UnitScoringKind::Conquer => ("battlefield_conquer", "conquer"),
        };
        // Keep the scoring site independent of the units that happened to
        // participate. A hold and a conquest are distinct receipts.
        if let Some(kind) = self.event_kind(site_event) {
            self.facts
                .site_events_this_turn
                .insert((score.actor, score.site, u32::from(kind.0)));
        }
        if let Some(kind) = self.event_kind(site_event)
            && let Some(site) = self
                .battlefield_sources()
                .find(|site| site.site == score.site)
        {
            let mut event = self.caused_board_event(kind, score.actor, Some(site.card), None);
            event.payload.to = Some(score.site);
            let source = site.card;
            let legends = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()]
                .map(|seat| self.zones().owned(seat, SeatZone::Legend));
            let pending_start = self.pending_triggers.len();
            let captured = self.rules.triggers.capture_board_filtered(
                &self.entry.world,
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
                |candidate| {
                    candidate == source
                        || self
                            .entity_zone(candidate)
                            .is_some_and(|zone| legends.contains(&Some(zone)))
                },
            )?;
            self.pending_triggers.extend(captured);
            self.observe_causal_from_pending(&event, pending_start);
            self.capture_delayed_event(&event)?;
        }
        let uncontrolled = matches!(score.kind, UnitScoringKind::Conquer)
            && self.uncontrolled_conquest == Some(score.site);
        let arena = self.battlefield_sources().find(|site| {
            score.kind == UnitScoringKind::Hold
                && site.site == score.site
                && self
                    .view()
                    .scoring_rule(score.actor, site.card, "hold_activates_conquer")
        });
        if !self.rules.compat.legacy_scoring()
            && let Some(site) = arena
            && let Some(kind) = self.event_kind(site_event)
        {
            self.pending_triggers
                .push(CapturedTrigger::from_conquer_activation(
                    kind,
                    site,
                    score.actor,
                ));
        }
        if let Some(kind) = self.event_kind(unit_event) {
            let unit = self
                .rules
                .symbols
                .card_type_unit
                .ok_or(MatchError::MissingSymbol("unit"))?;
            let objects = self.zone_members(score.site).unwrap_or_default();
            for object in objects {
                if self.controller(object) == Some(score.actor)
                    && self.has_card_type(object, unit) == Some(true)
                {
                    self.facts
                        .unit_events_this_turn
                        .insert((object, u32::from(kind.0)));
                    let mut event =
                        self.caused_board_event(kind, score.actor, Some(object), Some(object));
                    event.payload.to = Some(score.site);
                    self.capture_event(&event, |_, _| 0)?;
                    // Mirror only this unit's ability declarations. This does not
                    // score again, publish a second event or revisit the mirror.
                    let opposite = match score.kind {
                        UnitScoringKind::Conquer => "hold",
                        UnitScoringKind::Hold => "conquer",
                    };
                    if (self.rules.compat.legacy_scoring() && arena.is_some())
                        || self.rules.triggers.mirrors_score(&self.view(), object)?
                    {
                        let hidden = (score.kind == UnitScoringKind::Conquer
                            && self
                                .hidden
                                .controls_at(self.world(), score.actor, score.site))
                        .then_some("hold_with_hidden");
                        for name in std::iter::once(opposite).chain(hidden) {
                            let Some(alias) = self.event_kind(name) else {
                                continue;
                            };
                            let mut mirrored = self.caused_board_event(
                                alias,
                                score.actor,
                                Some(object),
                                Some(object),
                            );
                            mirrored.payload.to = Some(score.site);
                            let pending_start = self.pending_triggers.len();
                            let captures = self.rules.triggers.capture_filtered(
                                &self.entry.world,
                                &self.view(),
                                &mirrored,
                                self.turn.active(),
                                |_, _| 0,
                                |source| source == object || self.attachment_live(source, object),
                            )?;
                            self.append_trigger_captures(captures)?;
                            self.observe_causal_from_pending(&mirrored, pending_start);
                        }
                    }
                    self.capture_hunt(kind, score, object)?;
                    if matches!(score.kind, UnitScoringKind::Hold)
                        && self
                            .hidden
                            .controls_at(self.world(), score.actor, score.site)
                        && let Some(alias) = self.event_kind("hold_with_hidden")
                    {
                        self.capture_event(
                            &self.caused_board_event(
                                alias,
                                score.actor,
                                Some(object),
                                Some(object),
                            ),
                            |_, _| 0,
                        )?;
                    }
                    if uncontrolled && let Some(alias) = self.event_kind("uncontrolled_conquer") {
                        self.capture_event(
                            &self.caused_board_event(
                                alias,
                                score.actor,
                                Some(object),
                                Some(object),
                            ),
                            |_, _| 0,
                        )?;
                    }
                }
            }
        }
        let local = match score.kind {
            UnitScoringKind::Hold => "local_battlefield_hold",
            UnitScoringKind::Conquer => "local_battlefield_conquer",
        };
        self.capture_attacking_conquer(score)?;
        self.capture_local_field(local, score.actor, score.site)?;
        let copies = if matches!(score.kind, UnitScoringKind::Conquer) {
            self.rules
                .triggers
                .additional_conquests(&self.view(), score.site, score.actor)?
        } else {
            self.zone_members(score.site)
                .unwrap_or_default()
                .into_iter()
                .filter(|&unit| {
                    self.controller(unit) == Some(score.actor)
                        && self
                            .view()
                            .scoring_rule(score.actor, unit, "additional_hold")
                })
                .count()
        };
        if copies > 0 {
            let original = self.pending_triggers[first..]
                .iter()
                .filter(|trigger| trigger.origin.actor == score.actor)
                .cloned()
                .collect::<Vec<_>>();
            for _ in 0..copies {
                self.pending_triggers.extend_from_slice(&original);
            }
        }
        self.capture_local_field("battlefield_score", score.actor, score.site)?;
        self.resolve_immediate_score_adds(first)?;
        for capture in &mut self.pending_triggers[first..] {
            capture.group_score(score.kind, score.site);
        }
        Ok(())
    }

    // Resource abilities resolve once for each captured copy before priority.
    pub(super) fn resolve_immediate_score_adds(&mut self, first: usize) -> Result<()> {
        let mut adds = Vec::new();
        let mut at = first;
        while at < self.pending_triggers.len() {
            let capture = &self.pending_triggers[at];
            if capture.has_declaration()
                && self
                    .rules
                    .triggers
                    .declaration(capture)?
                    .keyword
                    .is_some_and(|keyword| keyword.name == "Add")
            {
                adds.push(self.pending_triggers.remove(at));
            } else {
                at += 1;
            }
        }
        self.apply_immediate_adds(adds)
    }

    // CR 383.4.g.1–2. At resolution, activate the conquer effects of units
    // still here. The named condition alone is satisfied. No score, actual
    // conquest, battlefield trigger or additional-conquest multiplier occurs.
    pub(super) fn activate_local_conquer(&mut self, site: ZoneId) -> Result<()> {
        let Some(kind) = self.event_kind("conquer") else {
            return Ok(());
        };
        let unit = self
            .rules
            .symbols
            .card_type_unit
            .ok_or(MatchError::MissingSymbol("unit"))?;
        let first = self.pending_triggers.len();
        for object in self.zone_members(site).unwrap_or_default() {
            let Some(actor) = self.controller(object) else {
                continue;
            };
            if self.has_card_type(object, unit) != Some(true) {
                continue;
            }
            let mut event = self.caused_board_event(kind, actor, Some(object), Some(object));
            event.payload.to = Some(site);
            let captures = self.rules.triggers.capture_filtered(
                &self.entry.world,
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
                |source| source == object || self.attachment_live(source, object),
            )?;
            self.append_trigger_captures(captures)?;
            // Hunt is itself both a Conquer and a Hold effect (CR 823.1.b).
            self.capture_hunt(
                kind,
                BattlefieldScore {
                    actor,
                    site,
                    kind: UnitScoringKind::Conquer,
                },
                object,
            )?;
        }
        self.resolve_immediate_score_adds(first)?;
        for capture in &mut self.pending_triggers[first..] {
            capture.group_score(UnitScoringKind::Conquer, site);
        }
        Ok(())
    }

    pub(super) fn capture_hunt(
        &mut self,
        event: EventKind,
        score: BattlefieldScore,
        unit: EntityRef,
    ) -> Result<()> {
        let Some(rules) = self.rules.hunt else {
            return Ok(());
        };
        let keyword = rules.keyword();
        let view = self.view();
        if view.has_keyword(unit, keyword) != Some(true) {
            return Ok(());
        }
        let actual = self
            .board
            .derived(self.world(), unit)
            .ok_or(HuntError::MissingUnitState)?;
        let printed = if actual.keywords.contains(u8::try_from(keyword)?) {
            rules.printed_amount(self.pack, actual.definition)?
        } else {
            0
        };
        let extra = view
            .extra_keyword_amount(unit, keyword)
            .ok_or(HuntError::MissingUnitState)?;
        let amount = printed
            .checked_add(u16::try_from(extra)?)
            .ok_or(HuntError::InvalidPrintedKeyword)?;
        let dispatch = UnitScoringDispatch {
            kind: score.kind,
            source: unit,
            site: score.site,
        };
        if let Some(hunt) = rules.capture(self.world(), &view, dispatch, |_, _| Some(amount))? {
            self.pending_triggers
                .push(CapturedTrigger::from_hunt(event, actual.definition, hunt));
        }
        Ok(())
    }

    pub(super) fn capture_local_field(
        &mut self,
        name: &str,
        actor: SeatId,
        site: ZoneId,
    ) -> Result<()> {
        let Some(kind) = self.event_kind(name) else {
            return Ok(());
        };
        let event = Event {
            payload: Committed {
                to: Some(site),
                ..Committed::default()
            },
            ..self.caused_board_event(kind, actor, None, None)
        };
        self.capture_event(&event, |_, _| 0)?;
        Ok(())
    }

    pub(super) fn event_kind(&self, name: &str) -> Option<EventKind> {
        self.rules.events.get(name).copied()
    }

    pub fn finish_beginning(&mut self) -> Result<()> {
        if !self.beginning_dispatched {
            self.capture_beginning()?;
        }
        self.require_no_pending_triggers()?;
        self.turn.finish_beginning(self.threshold)?;
        self.facts.beginning_player = None;
        Ok(())
    }

    pub fn channel(&mut self, ready_count: u16, exhausted_bonus: u16) -> Result<RuneChannel> {
        let active = self.turn.active();
        let ready_count = if ready_count > 1 && self.view().single_phase_channel(active) {
            1
        } else {
            ready_count
        };
        let bonus = self.view().extra_exhausted_runes(active);
        let exhausted_bonus = exhausted_bonus.saturating_add(bonus);
        Ok(self
            .turn
            .channel(&mut self.entry.world, ready_count, exhausted_bonus)?)
    }

    pub fn draw_for_turn(&mut self) -> Result<&DeckOutcome> {
        let receiver = SeatId::new(self.turn.active().index() ^ 1).unwrap();
        if self
            .view()
            .controls_trait(self.turn.active(), "skip_draw_phase")
        {
            self.turn.skip_draw()?;
            self.deck_actions.push(DeckOutcome {
                player: self.turn.active(),
                count: 0,
                winner: None,
                events: Vec::new(),
            });
            return Ok(self.deck_actions.last().expect("skipped draw"));
        }
        let prevented = self.prevents_point_gain(receiver);
        let outcome = self.turn.draw(
            &mut self.entry.world,
            &mut self.entry.rng,
            self.threshold,
            prevented,
        )?;
        self.record_deck_outcome(outcome)?;
        Ok(self.deck_actions.last().expect("action recorded"))
    }

    pub fn finish_draw(&mut self) -> Result<()> {
        self.require_no_pending_triggers()?;
        self.turn.finish_draw()?;
        // Both pools empty before any main-phase-start abilities add resources.
        if !self.rules.compat.prior_merge() {
            self.turn.empty_rune_pools(&mut self.resources)?;
            self.clear_legend_resources()?;
        }
        if let Some(kind) = self.event_kind("immediate_main_phase_start") {
            self.capture_delayed_event(&board_event(kind, self.turn.active(), None))?;
        }
        if let Some(kind) = self.event_kind("main_phase_start") {
            self.capture_event(&board_event(kind, self.turn.active(), None), |_, _| 0)?;
        }
        Ok(())
    }

    pub fn prepare_move(
        &self,
        command: MoveCommand,
        rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<PreparedMove> {
        let extra_gankers = self.extra_gankers();
        let rules = layers::move_rules(
            &self.board,
            self.rules.move_restriction,
            self.open_route_site(),
            &self.turn_effects.movement_locks,
            &extra_gankers,
            self.base_move_routes(command.actor)?,
            rules,
        );
        let mut movement = self.movement().prepare(
            &self.entry.world,
            &self.turn,
            self.battlefield_control(),
            command,
            rules,
        )?;
        let fees = self
            .view()
            .charges_for_move(command.actor, command.destination)?;
        if fees[1] != (0, 0) {
            for count in 2..=movement.candidates().len() {
                let mut charge = layers::MoveCharge::default();
                charge.accumulate(fees, count);
                if self.quote_move_charge(command.actor, charge).is_none() {
                    movement.limit((count - 1) as u16);
                    break;
                }
            }
        }
        Ok(movement)
    }

    pub fn commit_move<'m>(
        &mut self,
        request: &'m mut PreparedMove,
        picks: &[u16],
        rules: impl Fn(&WorldState, MoveRoute) -> RouteRule,
    ) -> Result<MoveCommit<'m>> {
        let extra_gankers = self.extra_gankers();
        let rules = layers::move_rules(
            &self.board,
            self.rules.move_restriction,
            self.open_route_site(),
            &self.turn_effects.movement_locks,
            &extra_gankers,
            self.base_move_routes(self.turn.active())?,
            rules,
        );
        if request.needs_price() {
            let command = request.command();
            let mut charge = layers::MoveCharge::default();
            charge.accumulate(
                self.view()
                    .charges_for_move(command.actor, command.destination)?,
                picks.len(),
            );
            let cost = if charge.free() {
                None
            } else {
                Some(
                    self.quote_move_charge(command.actor, charge)
                        .ok_or(crate::movement::MoveError::InvalidSelection)?,
                )
            };
            request.quote(&self.rules.runes, cost);
        }
        let field_count = self.field_count();
        let movement_rules = self.movement();
        let mut state = MoveState {
            world: &mut self.entry.world,
            turn: &mut self.turn,
            resources: &mut self.resources,
            fields: &mut self.fields[..field_count],
        };
        let result = movement_rules.commit(&mut state, request, picks, rules)?;
        if let MoveCommit::Applied(receipt) = &result {
            for field in &receipt.abandoned {
                self.trash_displaced_hidden(field.site, None)?;
            }
        }
        self.sync_site_controllers();
        if matches!(result, MoveCommit::Applied(_)) && !self.rules.compat.prior_wave_five() {
            self.refresh_witness_layers()?;
        }
        Ok(result)
    }
}
