use tcg_ir::vm::VmMoveRoute;

use crate::movement::{ShowdownStart, UnitMove};

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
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
        self.showdown_ledger = Some(ledger);
        let was_empty = self.pending_triggers.is_empty();
        let mut count = 0;
        for gain in gains? {
            let role = if gain.attacking { "attack" } else { "defend" };
            let events = [Some(role), gain.alone.then_some("combat_role_alone")];
            for name in events.into_iter().flatten() {
                if let Some(kind) = self.event_kind(name) {
                    let subject = gain.subject;
                    let mut event = board_event(kind, subject.controller, Some(subject.object));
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
            && [from, to].iter().any(|zone| zones.fields.contains(zone));
        if field_aura_changed
            || self.rules.gear_activations.has_auras()
                && [from, to].into_iter().any(|zone| {
                    zones.fields.contains(&zone)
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
            self.facts.set_counter(target, counter, amount);
            return Ok(applied(1, None));
        }
        let changed = self.rules.showdown_members.set_empowered(
            &mut self.entry.world,
            &mut self.facts,
            actor,
            target,
            amount,
        )?;
        if changed.is_some() {
            self.refresh_witness_layers()?;
        }
        Ok(applied(i32::from(changed.is_some()), None))
    }

    pub(super) fn observe_board_departure(
        &mut self,
        from: ZoneId,
        to: ZoneId,
        arrived: Option<EntityRef>,
    ) -> Result<()> {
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
        let zones = self.zones();
        let unit_type =
            pack_symbol(self.pack, "card_type", "unit").ok_or(MatchError::MissingSymbol("unit"))?;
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
            if self.has_card_type(unit, unit_type) != Some(true)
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
                || (!zones.fields.contains(&destination) && base != Some(destination))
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
        if moves.is_empty() {
            return Ok(applied(0, None));
        }

        let world = &mut self.entry.world;
        let mark = world.begin()?;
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

        for route in &moves {
            self.observe_board_departure(
                route.before.location.zone,
                route.destination,
                Some(route.before.entity),
            )?;
        }
        for (index, field) in self.fields.into_iter().enumerate() {
            if field.controller.is_some()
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
                self.fields[index].controller = None;
            }
        }
        self.sync_site_controllers();
        self.refresh_witness_layers()?;
        self.board_resolution.affects_lethality(actor);

        if let Some(kind) = self.event_kind("move") {
            for route in &moves {
                let before = &route.before;
                let controller = before
                    .derived
                    .map_or(before.state.controller, |state| state.controller);
                self.queue_move_contest(controller, route.destination);
                let event = Event {
                    payload: Committed {
                        subject: Some(TriggerSubject {
                            object: before.entity,
                            controller,
                        }),
                        from: Some(before.location.zone),
                        to: Some(route.destination),
                        completed: None,
                    },
                    lki: vec![*before],
                    ..board_event(kind, actor, None)
                };
                self.capture_event(&event, |_, _| 0)?;
            }
        }
        let destination = moves
            .first()
            .map(|route| route.destination)
            .filter(|&site| moves.iter().all(|route| route.destination == site));
        Ok(applied(i32::try_from(moves.len())?, destination))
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
                .rules
                .movement
                .showdown_at(&self.entry.world, &self.fields, actor, site)
                .is_some()
        {
            self.move_contests.push_back(candidate);
        }
    }

    pub(super) fn open_queued_move_contest(&mut self) -> Result<()> {
        if !matches!(self.turn.priority().window(), Window::Main(_))
            || !self.pending_triggers.is_empty()
        {
            return Ok(());
        }
        while let Some((actor, site)) = self.move_contests.front().copied() {
            if let Some(showdown) =
                self.rules
                    .movement
                    .showdown_at(&self.entry.world, &self.fields, actor, site)
            {
                self.open_showdown_members(showdown, false)?;
                self.move_contests.pop_front();
                break;
            }
            self.move_contests.pop_front();
        }
        Ok(())
    }
}
