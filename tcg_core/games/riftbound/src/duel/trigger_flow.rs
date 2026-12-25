//! 事件触发捕获、延迟触发入队与触发上链安置流程。

use super::*;

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    /// Capture a committed event once, after its state mutation is visible.
    pub fn capture_event(
        &mut self,
        event: &Event<Committed<'_>>,
        additional_instances: impl Fn(u32, &LkiSnapshot) -> u16,
    ) -> Result<usize> {
        let pending_start = self.pending_triggers.len();
        let captures = self.rules.triggers.capture_board(
            &self.entry.world,
            &self.view(),
            event,
            self.turn.active(),
            additional_instances,
        )?;
        let count = self.append_trigger_captures(captures)?;
        let delayed = self.capture_delayed_event(event)?;
        self.observe_causal_from_pending(event, pending_start);
        Ok(count + delayed)
    }

    pub(super) fn capture_death_event(
        &mut self,
        event: &Event<Committed<'_>>,
        before: crate::combat_apply::UnitBeforeCombatEvent,
    ) -> Result<usize> {
        let pending_start = self.pending_triggers.len();
        self.release_borrowed_gear(before.lki.entity)?;
        self.turn.history_mut().record_death(before.controller())?;
        if self.event_kind("unit_dies") == Some(event.kind) {
            self.turn
                .history_mut()
                .record_unit_death(before.controller(), self.facts.beginning_player)?;
        }
        let mut captures = self.rules.triggers.capture_death_board(
            &self.entry.world,
            &self
                .view()
                .with_death_snapshot(before.lki.entity, self.was_combat_member(&before.lki)),
            event,
            before,
            self.turn.active(),
        )?;
        if !self.turn_effects.death_watchers.is_empty() {
            captures.extend(self.capture_death_watchers(before.lki));
        }
        let count = self.append_trigger_captures(captures)?;
        let delayed = self.capture_delayed_with_snapshot(event, Some(before))?;
        self.observe_causal_from_pending(event, pending_start);
        Ok(count + delayed)
    }

    pub(super) fn append_trigger_captures(
        &mut self,
        mut captures: Vec<CapturedTrigger>,
    ) -> Result<usize> {
        if captures.iter().any(|capture| capture.modal_wave.is_some()) {
            let wave = self
                .pending_triggers
                .iter()
                .filter_map(|capture| capture.modal_wave)
                .max()
                .map_or(0, |n| n + 1);
            for modal in captures
                .iter_mut()
                .filter_map(|capture| capture.modal_wave.as_mut())
            {
                *modal = wave;
            }
        }
        if !self.facts.text_copies.is_empty() {
            // Work on the original declarations only. The host keeps each
            // copy's controller, choices and independent usage identity.
            for index in 0..captures.len() {
                let capture = &captures[index];
                if capture.text_instance != 0 || capture.is_reflexive() {
                    continue;
                }
                // A grant can project its event subject as the source. The
                // copied text still belongs to the donor (CR 817.2, 831.2).
                // Redundant Quick-Draw grants stay singular under CR 819.2.
                if capture.donor != capture.origin.source {
                    if !capture.has_declaration() {
                        continue;
                    }
                    let spec = self.rules.triggers.declaration(capture)?;
                    if spec.capture != tcg_ir::trigger_spec::TriggerCapture::SubjectAsSource
                        || spec.keyword.is_some_and(|key| key.name == "Quick-Draw")
                    {
                        continue;
                    }
                }
                let host = capture.donor;
                let view = if capture.last_known.is_some() {
                    self.view().with_link_snapshot(host)
                } else {
                    self.view()
                };
                let copies = view
                    .text_copies(host)
                    .filter(|copy| copy.definition == capture.donor_definition)
                    .map(|copy| {
                        let mut extra = capture.clone();
                        extra.text_instance = copy.instance;
                        extra
                    })
                    .collect::<Vec<_>>();
                captures.extend(copies);
            }
        }
        if captures.len() > 1 && self.event_kind("attack") == Some(captures[0].event) {
            self.combine_disarm(&mut captures)?;
        }
        if captures.iter().all(|capture| capture.usage.is_none()) {
            let count = captures.len();
            self.pending_triggers.extend(captures);
            return Ok(count);
        }
        let mut queued = Vec::with_capacity(captures.len());
        let mut updated_usage = None;
        for mut capture in captures {
            if let Some(limit) = capture.usage {
                let attempt = trigger_usage_attempt(&capture, self.turn.turn());
                let usage = updated_usage.as_ref().unwrap_or(&self.usage);
                if usage.remaining(&self.entry.world, limit, attempt)? == 0 {
                    continue;
                }
                if capture.has_declaration()
                    && self.rules.triggers.declaration(&capture)?.usage_on_capture
                {
                    let usage = updated_usage.get_or_insert_with(|| self.usage.clone());
                    usage.record(&self.entry.world, limit, attempt)?;
                    capture.usage = None;
                }
            }
            queued.push(capture);
        }
        if let Some(usage) = updated_usage {
            self.usage = usage;
        }
        let count = queued.len();
        self.pending_triggers.extend(queued);
        Ok(count)
    }

    /// Dispatch the receipt from an Applied standard move before entering the Showdown.
    pub fn capture_moved(&mut self, moved: &MoveReceipt) -> Result<()> {
        let first_mover = moved.units.first().map(|u| u.before.entity);
        if let Some(source) = first_mover {
            let cause = self.make_entity_cause(moved.command.actor, source, None);
            self.with_active_cause(Some(cause), |this| {
                this.capture_exhaust_batch(
                    moved.command.actor,
                    moved.units.iter().map(|u| u.before.entity),
                )
            })?;
        } else {
            self.capture_exhaust_batch(
                moved.command.actor,
                moved.units.iter().map(|u| u.before.entity),
            )?;
        }
        for unit in &moved.units {
            let cause = self.make_entity_cause(moved.command.actor, unit.before.entity, None);
            self.with_active_cause(Some(cause), |this| {
                this.capture_orientation_change(moved.command.actor, unit.before.entity)
            })?;
        }
        for event in moved.unit_events() {
            let unit = event.payload;
            self.move_host_attachments(unit.before.entity, unit.destination)?;
            self.observe_showdown_move(unit.before.location.zone, unit.destination)?;
            let captured = Event {
                kind: event.kind,
                intent_kind: event.intent_kind,
                actor: event.actor,
                cause: event.cause,
                audience: event.audience,
                timing: event.timing,
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: unit.before.entity,
                        controller: unit
                            .before
                            .derived
                            .map_or(unit.before.state.controller, |state| state.controller),
                    }),
                    from: Some(unit.before.location.zone),
                    to: Some(unit.destination),
                    ..Committed::default()
                },
                lki: event.lki,
            };
            self.capture_move_receipt(captured)?;
            self.capture_battlefield_origin_move(&unit)?;
        }
        self.capture_battlefield_move_groups(moved.command.actor, &moved.units)?;
        self.observe_live_static_modifiers();
        Ok(())
    }

    pub fn begin_trigger_placement(&mut self) -> Result<()> {
        if self.board_resolution.has_pending() {
            return Err(MatchError::PendingDeathReplacement.into());
        }
        if self.token_plays.has_pending() {
            return Err(MatchError::PendingTokenPlay.into());
        }
        if self.pending_triggers.is_empty() {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        Ok(self.turn.priority_mut().begin_trigger_placement()?)
    }

    pub fn trigger_placement_options(&self) -> impl Iterator<Item = usize> + '_ {
        placement_options(&self.pending_triggers, self.trigger_placement_first())
    }

    pub(super) fn trigger_placement_first(&self) -> SeatId {
        self.combat_role_order.unwrap_or_else(|| self.turn.active())
    }

    /// The caller submits a finalized and paid announcement. An optional
    /// declined trigger is removed without producing a Chain entry.
    pub fn place_trigger(
        &mut self,
        chooser: SeatId,
        index: usize,
        announcement: Announcement,
    ) -> Result<Option<ChainId>> {
        self.place_trigger_with_player(chooser, index, announcement, None)
    }

    pub(super) fn place_trigger_with_player(
        &mut self,
        chooser: SeatId,
        index: usize,
        announcement: Announcement,
        player: Option<SeatId>,
    ) -> Result<Option<ChainId>> {
        let window = self.turn.priority().window();
        if window != Window::PlacingTriggers {
            return Err(MatchError::Window(window).into());
        }
        if !self
            .trigger_placement_options()
            .any(|candidate| candidate == index)
            || self.pending_triggers[index].chooser != chooser
        {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        let captured = self.pending_triggers[index].clone();
        if self.is_token_producer(&captured)? {
            return Err(BallotError::StaleRequest.into());
        }
        if captured.has_declaration()
            && let Some(op) = self.rules.battlefield_exchange_op
            && battlefield_exchange::is_exchange_trigger(
                op,
                self.rules.triggers.declaration(&captured)?,
            )?
        {
            return Err(BallotError::StaleRequest.into());
        }
        let prepared = self.rules.triggers.prepare_with_player(
            captured,
            &self.view(),
            announcement,
            player,
        )?;
        self.finish_prepared_trigger(index, prepared)
    }

    pub(super) fn finish_prepared_trigger(
        &mut self,
        index: usize,
        prepared: Option<PreparedTrigger>,
    ) -> Result<Option<ChainId>> {
        let (placed, usage) = if let Some(prepared) = prepared {
            let capture = &prepared.capture;
            let actor = capture.origin.actor;
            let usage = if let Some(limit) = capture.usage {
                let mut usage = self.usage.clone();
                usage.record(
                    &self.entry.world,
                    limit,
                    trigger_usage_attempt(capture, self.turn.turn()),
                )?;
                Some(usage)
            } else {
                None
            };
            let declared = prepared.targets.values().flatten().copied().collect();
            let id = self
                .turn
                .priority_mut()
                .place_trigger(actor, Item::Trigger { prepared, declared })?;
            (Some(id), usage)
        } else {
            (None, None)
        };
        let chosen = self.pending_triggers.remove(index);
        if placed.is_some() && chosen.modal_wave.is_some() {
            // Only a successful declaration consumes sibling alternatives.
            // Copies and repeated instances choose their own modes.
            self.pending_triggers.retain(|other| {
                other.modal_wave != chosen.modal_wave
                    || other.event != chosen.event
                    || other.donor != chosen.donor
                    || other.donor_definition != chosen.donor_definition
                    || other.text_instance != chosen.text_instance
                    || other.ordinal != chosen.ordinal
            });
        }
        if let Some(usage) = usage {
            let turn = self.turn.turn();
            self.pending_triggers.retain(|capture| {
                !capture.usage.is_some_and(|limit| {
                    usage.remaining(
                        &self.entry.world,
                        limit,
                        trigger_usage_attempt(capture, turn),
                    ) == Ok(0)
                })
            });
            self.usage = usage;
        }
        if let Some(id) = placed {
            let actor = self
                .turn
                .priority()
                .chain()
                .last()
                .expect("the placed trigger is the last Chain item")
                .controller;
            self.capture_announced_targets(id, actor)?;
        }
        if self.pending_triggers.is_empty() {
            self.combat_role_order = None;
        }
        if matches!(
            self.projected_choice,
            ProjectedChoice::TriggerTarget(_)
                | ProjectedChoice::ProducerElection(_)
                | ProjectedChoice::TriggerGroup(_)
                | ProjectedChoice::TriggerOpponent(_)
                | ProjectedChoice::TriggerZone(_)
                | ProjectedChoice::TriggerFee(_)
        ) {
            self.invalidate_priority_ballot();
        }
        Ok(placed)
    }

    pub fn finish_trigger_placement(&mut self) -> Result<Window> {
        self.require_no_pending_triggers()?;
        self.turn.priority_mut().finish_trigger_placement()?;
        self.open_queued_move_contest()?;
        Ok(self.turn.priority().window())
    }
}

fn trigger_usage_attempt(capture: &CapturedTrigger, turn: u32) -> UsageAttempt {
    let turn = u64::from(turn);
    UsageAttempt {
        actor: capture.origin.actor,
        source: capture.origin.source,
        ability: (u32::from(capture.text_instance) << 16) | capture.slot,
        clock: UsageClock {
            turn,
            round: turn.div_ceil(2),
        },
    }
}
