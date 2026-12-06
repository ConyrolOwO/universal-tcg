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

    fn refresh_witness_layers(&self) -> Result<()> {
        let rules = self.showdown_members.witness_might_layers(&self.view())?;
        Ok(self.board.replace_rules(rules)?)
    }

    /// Relocation to the controller's Base retains the same board object.
    pub(super) fn relocate_to_controller_base(
        &mut self,
        actor: SeatId,
        cards: &[EntityRef],
        destination: ZoneId,
    ) -> Result<VmOutcome> {
        let [unit] = cards else {
            return Err(VmError::HostFailure("relocation expects one board Unit".into()).into());
        };
        let Some(controller) = self.controller(*unit) else {
            return Ok(applied(0, None));
        };
        let Some(location) = self.entry.world.locate(unit.entity) else {
            return Ok(applied(0, None));
        };
        let from = location.zone;
        if !self.zones().fields.contains(&from)
            || self.zones().owned(controller, SeatZone::Base) != Some(destination)
        {
            return Err(VmError::HostFailure(
                "relocation requires its battlefield route rules".into(),
            )
            .into());
        }
        let unit_type =
            pack_symbol(self.pack, "card_type", "unit").ok_or(MatchError::MissingSymbol("unit"))?;
        if self.has_card_type(*unit, unit_type) != Some(true) {
            return Ok(applied(0, None));
        }
        let snapshot = LkiSnapshot {
            entity: *unit,
            state: *self
                .entry
                .world
                .resolve_entity(*unit)
                .ok_or(WorldError::NoEntity(unit.entity))?,
            location,
            derived: self.view().effective(*unit),
        };
        let place = self
            .entry
            .world
            .members(destination)
            .ok_or(WorldError::NoZone(destination))?
            .len() as u16;
        self.entry.world.move_entity(
            unit.entity,
            Location {
                zone: destination,
                slot: place,
            },
            IncarnationChange::Preserve,
        )?;
        self.observe_showdown_move(from, destination)?;
        if let Some(kind) = self.event_kind("unit_moved") {
            let event = Event {
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: *unit,
                        controller,
                    }),
                    from: Some(from),
                    to: Some(destination),
                    completed: None,
                },
                lki: vec![snapshot],
                ..board_event(kind, actor, None)
            };
            self.capture_event(&event, |_, _| 0)?;
        }
        Ok(applied(1, Some(destination)))
    }
}
