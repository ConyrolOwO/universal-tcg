use crate::movement::ShowdownStart;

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
            .showdown_members
            .begin_combat(&mut ledger, &self.view());
        self.showdown_ledger = Some(ledger);
        Ok(result?)
    }

    pub(super) fn observe_showdown_move(&mut self, from: ZoneId, to: ZoneId) -> Result<()> {
        if let Some(mut ledger) = self.showdown_ledger.take() {
            let result = self
                .showdown_members
                .after_zone_move(&mut ledger, &self.view(), from, to);
            self.showdown_ledger = Some(ledger);
            result?;
        }
        Ok(())
    }

    pub(super) fn capture_ending_combat_members(&mut self) -> Result<()> {
        let Some(ledger) = self.showdown_ledger.take() else {
            return Ok(());
        };
        for event in self.showdown_members.end_events(ledger, &self.view()) {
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
        if counter != self.showdown_members.empowered_counter() {
            self.facts.set_counter(target, counter, amount);
            return Ok(applied(1, None));
        }
        let changed = self.showdown_members.set_empowered(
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
            && self.showdown_members.clear_empower_after_move(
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

    /// Apply all returns to Base before movement observers inspect the Board.
    pub(super) fn relocate_to_controller_base(
        &mut self,
        actor: SeatId,
        cards: &[EntityRef],
        destination: ZoneId,
    ) -> Result<VmOutcome> {
        let zones = self.zones();
        let unit_type =
            pack_symbol(self.pack, "card_type", "unit").ok_or(MatchError::MissingSymbol("unit"))?;
        let mut snapshots = Vec::<LkiSnapshot>::with_capacity(cards.len());
        for &unit in cards {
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
                || snapshots.iter().any(|before| before.entity == unit)
            {
                continue;
            }
            let derived = self.view().effective(unit);
            let controller = derived.map_or(state.controller, |value| value.controller);
            if !zones.fields.contains(&location.zone)
                || zones.owned(controller, SeatZone::Base) != Some(destination)
            {
                return Err(VmError::HostFailure(
                    "relocation requires its battlefield route rules".into(),
                )
                .into());
            }
            snapshots.push(LkiSnapshot {
                entity: unit,
                state,
                location,
                derived,
            });
        }
        if snapshots.is_empty() {
            return Ok(applied(0, None));
        }

        let place = self
            .entry
            .world
            .members(destination)
            .ok_or(WorldError::NoZone(destination))?
            .len();
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        for (offset, before) in snapshots.iter().enumerate() {
            let moved = u16::try_from(place + offset)
                .map_err(|_| WorldError::ZoneCapacity)
                .and_then(|slot| {
                    world.move_entity(
                        before.entity.entity,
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

        for before in &snapshots {
            self.observe_board_departure(before.location.zone, destination, Some(before.entity))?;
        }
        for (index, field) in self.fields.into_iter().enumerate() {
            if field.controller.is_some()
                && snapshots
                    .iter()
                    .any(|before| before.location.zone == field.site)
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

        if let Some(kind) = self.event_kind("unit_moved") {
            for before in &snapshots {
                let event = Event {
                    payload: Committed {
                        subject: Some(TriggerSubject {
                            object: before.entity,
                            controller: before
                                .derived
                                .map_or(before.state.controller, |state| state.controller),
                        }),
                        from: Some(before.location.zone),
                        to: Some(destination),
                        completed: None,
                    },
                    lki: vec![*before],
                    ..board_event(kind, actor, None)
                };
                self.capture_event(&event, |_, _| 0)?;
            }
        }
        Ok(applied(snapshots.len() as i32, Some(destination)))
    }
}
