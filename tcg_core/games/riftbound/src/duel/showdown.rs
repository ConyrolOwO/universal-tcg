use tcg_ir::vm::VmMoveRoute;

use crate::movement::{ShowdownStart, UnitMove};

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    /// A single attack produces one Disarm announcement per attacker.
    /// Keep the first declaration's locks and snapshot all other values now.
    pub(super) fn combine_disarm(&self, captures: &mut Vec<CapturedTrigger>) -> Result<()> {
        let mut first = std::collections::BTreeMap::<EntityRef, usize>::new();
        let mut index = 0;
        while index < captures.len() {
            let capture = &captures[index];
            if capture.has_declaration() {
                let spec = self.rules.triggers.declaration(capture)?;
                if spec.keyword.is_some_and(|key| key.name == "Disarm") {
                    let at = *first.entry(capture.origin.source).or_insert(index);
                    if at != index {
                        let penalty = activation_receipts::disarm_penalty(spec)
                            .ok_or(VmError::Malformed("missing Disarm modifier"))?;
                        captures[at].extra_disarm = captures[at]
                            .extra_disarm
                            .checked_add(penalty)
                            .ok_or(VmError::Malformed("Disarm total overflow"))?;
                        captures.remove(index);
                        continue;
                    }
                }
            }
            index += 1;
        }
        Ok(())
    }

    fn capture_combat_site_event(
        &mut self,
        name: &str,
        actor: SeatId,
        field: ZoneId,
    ) -> Result<usize> {
        let Some(kind) = self.event_kind(name) else {
            return Ok(0);
        };
        let Some(source) = self
            .battlefield_sources()
            .find(|source| source.site == field)
        else {
            return Ok(0);
        };
        let mut event = self.caused_board_event(kind, actor, Some(source.card), None);
        event.payload.to = Some(field);
        self.capture_event(&event, |_, _| 0)
    }

    pub(super) fn capture_attacking_conquer(&mut self, score: BattlefieldScore) -> Result<()> {
        let Some(kind) = self.event_kind("attacking_combat_conquer") else {
            return Ok(());
        };
        if score.kind != UnitScoringKind::Conquer {
            return Ok(());
        }
        let Some((excess, units)) = self
            .showdown_ledger
            .as_ref()
            .and_then(|ledger| ledger.attacking_conquer(score.actor, score.site))
        else {
            return Ok(());
        };
        let participants = units
            .iter()
            .copied()
            .filter(|&unit| {
                self.entity_zone(unit) == Some(score.site)
                    && self.controller(unit) == Some(score.actor)
            })
            .collect::<Vec<_>>();
        self.facts.set_attacking_excess(excess);
        let result = (|| {
            // One player conquest even if several participants remain.
            self.capture_combat_site_event("attacker_conquer", score.actor, score.site)?;
            for unit in participants {
                let mut event = self.caused_board_event(kind, score.actor, Some(unit), Some(unit));
                event.payload.to = Some(score.site);
                event.payload.amount = Some(i32::try_from(excess)?);
                self.capture_event(&event, |_, _| 0)?;
            }
            Ok(())
        })();
        self.facts.set_attacking_excess(0);
        result
    }

    /// Upgrade an open Showdown when an opposing force actually joins combat.
    pub fn begin_showdown_combat(&mut self, opened: ShowdownStart) -> Result<()> {
        let priority = self.turn.priority();
        if !opened.combat
            || !priority.showdown().is_some_and(|showdown| {
                showdown.attacker == opened.attacker && showdown.battlefield == opened.battlefield
            })
        {
            return Err(MatchError::Window(priority.window()).into());
        }
        let mut ledger = self
            .showdown_ledger
            .take()
            .ok_or(MatchError::Window(priority.window()))?;
        let result = self
            .rules
            .showdown_members
            .begin_combat(&mut ledger, &self.view());
        self.showdown_ledger = Some(ledger);
        result?;
        self.capture_showdown_role_gains()?;
        self.capture_mighty_crossings()?;
        Ok(())
    }

    pub(super) fn capture_showdown_role_gains(&mut self) -> Result<bool> {
        let Some(mut ledger) = self.showdown_ledger.take() else {
            return Ok(false);
        };
        let field = ledger.field();
        let attacker = ledger.attacker();
        let opening = !ledger.has_role_designations();
        let gains = self
            .rules
            .showdown_members
            .capture_role_gains(&mut ledger, &self.view());
        let combat = ledger.is_combat();
        self.facts
            .set_combat_site(combat.then_some((field, attacker)));
        self.showdown_ledger = Some(ledger);
        let was_empty = self.pending_triggers.is_empty();
        let gains = gains?;
        let mut count = 0;
        if opening && combat {
            count += self.capture_combat_site_event("combat_started_here", attacker, field)?;
            // A player defends once, even when several units become defenders.
            if let Some(defender) = gains.iter().find(|gain| !gain.attacking) {
                count += self.capture_combat_site_event(
                    "battlefield_defend",
                    defender.subject.controller,
                    field,
                )?;
            }
        }
        // Count a simultaneous attack once, and keep later arrivals distinct
        // from the previous group even at the same battlefield.
        if gains.iter().any(|gain| gain.attacking) {
            let start = self.pending_triggers.len();
            count += self.capture_combat_site_event("local_attack_group", attacker, field)?;
            for trigger in &mut self.pending_triggers[start..] {
                trigger.event_group = gains
                    .iter()
                    .filter(|gain| gain.attacking)
                    .map(|gain| gain.subject.object)
                    .collect();
            }
        }
        for gain in gains {
            // Check control on designation. The ability follows this attacker,
            // even if the battlefield or its controller changes in response.
            if gain.attacking
                && let Some(defender) = self
                    .battlefield_control()
                    .iter()
                    .find(|site| site.site == field)
                    .and_then(|site| site.controller)
                && defender != gain.subject.controller
                && let Some(kind) = self.event_kind("attack_controlled_site")
            {
                let mut event =
                    self.caused_board_event(kind, defender, None, Some(gain.subject.object));
                event.payload.subject = Some(gain.subject);
                event.payload.to = Some(field);
                count += self.capture_event(&event, |_, _| 0)?;
            }
            let role = if gain.attacking { "attack" } else { "defend" };
            let events = [Some(role), gain.alone.then_some("combat_role_alone")];
            for name in events.into_iter().flatten() {
                if let Some(kind) = self.event_kind(name) {
                    let subject = gain.subject;
                    let mut event = self.caused_board_event(
                        kind,
                        subject.controller,
                        Some(subject.object),
                        Some(subject.object),
                    );
                    event.payload.to = Some(field);
                    count += self.capture_event(&event, |_, _| 0)?;
                }
            }
        }
        if opening && was_empty && count != 0 {
            self.combat_role_order = Some(attacker);
        }
        Ok(count != 0)
    }

    pub(super) fn observe_showdown_move(&mut self, from: ZoneId, to: ZoneId) -> Result<()> {
        if let Some(mut ledger) = self.showdown_ledger.take() {
            let result =
                self.rules
                    .showdown_members
                    .after_zone_move(&mut ledger, &self.view(), from, to);
            self.showdown_ledger = Some(ledger);
            result?;
        }
        let zones = self.zones();
        let field_aura_changed = self.battlefield_exchange.has_exchanged()
            && [from, to]
                .iter()
                .any(|zone| zones.is_battlefield(self.world(), *zone));
        if field_aura_changed
            || (self.rules.gear_activations.has_auras() || self.additional_battlefield.is_some())
                && [from, to].into_iter().any(|zone| {
                    zones.is_battlefield(self.world(), zone)
                        || (0..self.entry.world.seat_count()).any(|seat| {
                            SeatId::new(seat).and_then(|seat| zones.owned(seat, SeatZone::Base))
                                == Some(zone)
                        })
                })
        {
            self.refresh_witness_layers()?;
        }
        Ok(())
    }

    pub(super) fn capture_ending_combat_members(&mut self) -> Result<()> {
        self.facts.set_combat_site(None);
        self.facts.showdown_site = None;
        self.facts.set_attacking_excess(0);
        let Some(ledger) = self.showdown_ledger.take() else {
            return Ok(());
        };
        for event in self.rules.showdown_members.end_events(ledger, &self.view()) {
            self.capture_event(&event, |_, _| 0)?;
        }
        Ok(())
    }

    pub(super) fn set_board_counter(
        &mut self,
        actor: SeatId,
        target: EntityRef,
        counter: u32,
        amount: i32,
    ) -> Result<VmOutcome> {
        if !self.is_live(target) {
            return Ok(applied(0, None));
        }
        if counter != self.rules.showdown_members.empowered_counter() {
            if Some(counter) == self.rules.symbols.ctr_buff && amount == 0 {
                if self.view().counter(target, counter).unwrap_or_default() <= 0 {
                    return Ok(applied(0, None));
                }
                self.spend_unit_buff(target)?;
                self.board_resolution.affects_lethality(actor);
                return Ok(applied(1, None));
            }
            self.facts.set_counter(target, counter, amount);
            if amount <= 0 && counter == self.rules.combat.damage_counter() {
                self.damage_effects.credits.forget(target);
            }
            return Ok(applied(1, None));
        }
        let view = self.view();
        let stack_limit = self
            .rules
            .symbols
            .stat_empower_limit
            .and_then(|stat| view.derived_stat(target, stat))
            .filter(|limit| *limit > 1 && matches!(amount, 0 | 1));
        let stack = stack_limit.map(|limit| {
            let before = view.counter(target, counter).unwrap_or_default();
            let after = if amount == 1 {
                before.saturating_add(1).min(limit)
            } else {
                before.saturating_sub(1).max(0)
            };
            (before, after)
        });
        if stack.is_some_and(|(before, after)| before == after) {
            return Ok(applied(0, None));
        }
        let marker = stack.map_or(amount, |(_, after)| i32::from(after > 0));
        let changed = self.rules.showdown_members.set_empowered(
            &mut self.entry.world,
            &mut self.facts,
            actor,
            target,
            marker,
        )?;
        if let Some((_, after)) = stack {
            self.facts.set_counter(target, counter, after);
        }
        let changed = changed.is_some() || stack.is_some();
        if changed {
            self.refresh_witness_layers()?;
            if amount > 0 {
                self.record_stat_change_cause();
                self.observe_causal_modify_targets(&[target]);
            }
            if amount == 1
                && let Some(kind) = self.event_kind("became_empowered")
            {
                let controller = self.controller(target).unwrap_or(actor);
                let event = Event {
                    payload: Committed {
                        subject: Some(TriggerSubject {
                            object: target,
                            controller,
                        }),
                        ..Committed::default()
                    },
                    ..self.caused_board_event(kind, actor, None, Some(target))
                };
                self.capture_event(&event, |_, _| 0)?;
            }
        }
        Ok(applied(i32::from(changed), None))
    }

    pub(super) fn observe_board_departure(
        &mut self,
        from: ZoneId,
        to: ZoneId,
        arrived: Option<EntityRef>,
    ) -> Result<()> {
        self.release_stale_legends()?;
        if let Some(object) = arrived {
            self.move_host_attachments(object, to)?;
        }
        self.observe_showdown_move(from, to)?;
        if let Some(object) = arrived
            && self.rules.showdown_members.clear_empower_after_move(
                &mut self.entry.world,
                &mut self.facts,
                from,
                object,
            )?
        {
            self.refresh_witness_layers()?;
        }
        Ok(())
    }

    /// Apply instructed moves as a group before movement observers inspect the Board.
    pub(super) fn relocate_units(
        &mut self,
        actor: SeatId,
        routes: impl IntoIterator<Item = VmMoveRoute>,
    ) -> Result<VmOutcome> {
        let (moves, charge) = self.relocation_plan(actor, routes)?;
        self.commit_relocations(actor, moves, charge)
    }

    pub(super) fn relocation_plan(
        &self,
        actor: SeatId,
        routes: impl IntoIterator<Item = VmMoveRoute>,
    ) -> Result<(Vec<UnitMove>, layers::MoveCharge)> {
        let zones = self.zones();
        let unit_type = self
            .rules
            .symbols
            .card_type_unit
            .ok_or(MatchError::MissingSymbol("unit"))?;
        let mut moves = Vec::<UnitMove>::new();
        for VmMoveRoute {
            entity: unit,
            destination,
        } in routes
        {
            let Some(state) = self.entry.world.resolve_entity(unit).copied() else {
                continue;
            };
            let location = self
                .entry
                .world
                .locate(unit.entity)
                .ok_or(WorldError::NoEntity(unit.entity))?;
            // CR 830.1.b.2. Deploy gear may be moved by an effect. It
            // does not gain the unit's standard move or contest permission.
            let deployed = self
                .rules
                .symbols
                .card_type_gear
                .is_some_and(|gear| self.has_card_type(unit, gear) == Some(true))
                && self
                    .rules
                    .symbols
                    .kw_deploy
                    .is_some_and(|deploy| self.has_keyword(unit, deploy) == Some(true));
            if (!deployed && self.has_card_type(unit, unit_type) != Some(true))
                || location.zone == destination
                || moves.iter().any(|route| route.before.entity == unit)
            {
                continue;
            }
            let derived = self.view().effective(unit);
            let controller = derived.map_or(state.controller, |value| value.controller);
            let base = zones.owned(controller, SeatZone::Base);
            let origin_field = self.fields.iter().find(|site| site.site == location.zone);
            if (origin_field.is_none() && base != Some(location.zone))
                || (!zones.is_battlefield(self.world(), destination) && base != Some(destination))
                || (base == Some(destination)
                    && (self
                        .view()
                        .restricts_site_action(actor, location.zone, "move_to_base")
                        || self.view().blocks_retreat(actor, unit)))
                || self.turn_effects.movement_locks.contains(&(actor, unit))
                || (actor != controller
                    && self.view().attachments_for(unit).any(|gear| {
                        self.view()
                            .restricts_action_on(actor, gear, unit, "move_by_opponent")
                    }))
                || derived
                    .is_some_and(|stats| stats.restrictions & self.rules.move_restriction != 0)
            {
                continue;
            }
            moves.push(UnitMove {
                before: LkiSnapshot {
                    entity: unit,
                    state,
                    location,
                    derived,
                },
                destination,
                origin_controller: origin_field.and_then(|site| site.controller),
            });
        }
        // CR 204.4. Charge each destination once for its complete simultaneous
        // group. A swap can have two different sets of affected sites.
        let mut charge = layers::MoveCharge::default();
        for field in self.battlefield_control() {
            let count = moves
                .iter()
                .filter(|m| {
                    m.destination == field.site
                        && self.has_card_type(m.before.entity, unit_type) == Some(true)
                })
                .count();
            if count > 0 {
                charge.accumulate(self.view().charges_for_move(actor, field.site)?, count);
            }
        }
        Ok((moves, charge))
    }

    pub(super) fn commit_relocations(
        &mut self,
        actor: SeatId,
        moves: Vec<UnitMove>,
        charge: layers::MoveCharge,
    ) -> Result<VmOutcome> {
        if moves.is_empty() {
            return Ok(applied(0, None));
        }
        let unit_type = self
            .rules
            .symbols
            .card_type_unit
            .ok_or(MatchError::MissingSymbol("unit"))?;
        let price = if charge.free() {
            None
        } else {
            let Some(costs) = self.quote_move_charge(actor, charge) else {
                return Ok(applied(0, None));
            };
            Some(costs)
        };

        let world = &mut self.entry.world;
        let mark = world.begin()?;
        let pools = if let Some(costs) = price {
            match self.rules.runes.stage_trigger_cost(
                world,
                &self.resources,
                actor,
                moves[0].before.entity,
                &costs,
            ) {
                Ok(pools) => Some(pools),
                Err(error) => {
                    world.rollback(mark)?;
                    return Err(error.into());
                }
            }
        } else {
            None
        };
        for route in &moves {
            let destination = route.destination;
            let moved = world
                .members(destination)
                .ok_or(WorldError::NoZone(destination))
                .and_then(|members| {
                    u16::try_from(members.len()).map_err(|_| WorldError::ZoneCapacity)
                })
                .and_then(|slot| {
                    world.move_entity(
                        route.before.entity.entity,
                        Location {
                            zone: destination,
                            slot,
                        },
                        IncarnationChange::Preserve,
                    )
                });
            if let Err(error) = moved {
                world.rollback(mark)?;
                return Err(error.into());
            }
        }
        world.commit(mark)?;
        if let Some(pools) = pools {
            self.resources = pools;
        }

        for route in &moves {
            self.observe_board_departure(
                route.before.location.zone,
                route.destination,
                Some(route.before.entity),
            )?;
        }
        let resolving = matches!(self.turn.priority().window(), Window::Resolving(_));
        for (index, field) in self.fields.into_iter().enumerate() {
            if !resolving
                && field.controller.is_some()
                && moves
                    .iter()
                    .any(|route| route.before.location.zone == field.site)
                && !self
                    .entry
                    .world
                    .members(field.site)
                    .unwrap_or_default()
                    .iter()
                    .any(|&id| {
                        self.entry
                            .world
                            .bind_entity(id)
                            .is_some_and(|unit| self.has_card_type(unit, unit_type) == Some(true))
                    })
            {
                self.trash_displaced_hidden(field.site, None)?;
                self.fields[index].controller = None;
            }
        }
        self.sync_site_controllers();
        self.refresh_witness_layers()?;
        self.board_resolution.affects_lethality(actor);

        for route in &moves {
            let before = &route.before;
            if self.has_card_type(before.entity, unit_type) != Some(true) {
                continue;
            }
            let controller = before
                .derived
                .map_or(before.state.controller, |state| state.controller);
            self.observe_causal_answer(
                "move_board_unit",
                None,
                before.entity,
                before.card_definition(),
                controller,
            );
        }

        if let Some(kind) = self.event_kind("move") {
            for route in &moves {
                let before = &route.before;
                let controller = before
                    .derived
                    .map_or(before.state.controller, |state| state.controller);
                if self.has_card_type(before.entity, unit_type) == Some(true) {
                    self.queue_move_contest(controller, route.destination);
                }
                let event = Event {
                    payload: Committed {
                        subject: Some(TriggerSubject {
                            object: before.entity,
                            controller,
                        }),
                        from: Some(before.location.zone),
                        to: Some(route.destination),
                        ..Committed::default()
                    },
                    lki: vec![*before],
                    ..self.caused_board_event(kind, actor, None, Some(before.entity))
                };
                self.capture_move_receipt(event)?;
                self.capture_battlefield_origin_move(route)?;
            }
        }
        self.capture_battlefield_move_groups(actor, &moves)?;
        let destination = moves
            .first()
            .map(|route| route.destination)
            .filter(|&site| moves.iter().all(|route| route.destination == site));
        Ok(applied(i32::try_from(moves.len())?, destination))
    }

    /// A simultaneous move has one observer event per battlefield destination.
    /// The player causing the move need not control any of the movers.
    pub(super) fn capture_battlefield_move_groups(
        &mut self,
        actor: SeatId,
        moves: &[UnitMove],
    ) -> Result<()> {
        let Some(kind) = self.event_kind("battlefield_move_group") else {
            return Ok(());
        };
        for (index, movement) in moves.iter().enumerate() {
            let site = movement.destination;
            if !self.zones().is_battlefield(self.world(), site)
                || moves[..index]
                    .iter()
                    .any(|earlier| earlier.destination == site)
            {
                continue;
            }
            let object = movement.before.entity;
            let mut event = self.caused_board_event(kind, actor, None, Some(object));
            event.payload.subject = Some(TriggerSubject {
                object,
                controller: self.controller(object).ok_or(VmError::InvalidChoice)?,
            });
            event.payload.to = Some(site);
            self.capture_event(&event, |_, _| 0)?;
        }
        Ok(())
    }

    pub(super) fn queue_move_contest(&mut self, actor: SeatId, site: ZoneId) {
        if self
            .turn
            .priority()
            .showdown()
            .is_some_and(|active| active.battlefield == site)
        {
            return;
        }
        let candidate = (actor, site);
        if !self.move_contests.contains(&candidate)
            && self
                .movement()
                .showdown_at(
                    &self.entry.world,
                    &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
                    actor,
                    site,
                )
                .is_some()
        {
            self.move_contests.push_back(candidate);
        }
    }

    pub(super) fn open_queued_move_contest(&mut self) -> Result<()> {
        if !matches!(
            self.turn.priority().window(),
            Window::Main(_) | Window::BetweenTurns
        ) || !self.pending_triggers.is_empty()
        {
            return Ok(());
        }
        while let Some((actor, site)) = self.move_contests.front().copied() {
            if let Some(showdown) = self.movement().showdown_at(
                &self.entry.world,
                &self.fields[..2 + usize::from(self.additional_battlefield.is_some())],
                actor,
                site,
            ) {
                self.open_showdown_members(showdown, false)?;
                self.move_contests.retain(|&(_, queued)| queued != site);
                break;
            }
            self.move_contests.pop_front();
        }
        Ok(())
    }
}
