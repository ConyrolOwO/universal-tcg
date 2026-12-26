use tcg_ir::vm::Immediate;

use super::*;

pub(super) const OPERATION: &str = "borrow_unit_until_ending";

#[derive(Clone, Copy)]
pub(super) struct BorrowedUnit {
    object: EntityRef,
    previous_controller: SeatId,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn borrow_declared_unit(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [] = arguments else {
            return Err(VmError::InvalidChoice);
        };
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        if origin.chain_item != Some(id.get()) {
            return Err(VmError::InvalidChoice);
        }
        let Some(Item::Spell(spell)) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|item| item.id == id)
            .map(|item| &item.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        if spell.paid.actor != origin.actor
            || spell.paid.source != origin.source
            || !spell.paid.modes.is_empty()
        {
            return Err(VmError::InvalidChoice);
        }
        let [selection] = spell.paid.targets.as_slice() else {
            return Err(VmError::InvalidChoice);
        };
        let [object] = selection.objects.as_slice() else {
            return Err(VmError::InvalidChoice);
        };
        self.borrow_unit(origin.actor, *object)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        Ok(HostStep::Complete(()))
    }

    fn borrow_unit(&mut self, actor: SeatId, object: EntityRef) -> Result<()> {
        let Some(state) = self.world().resolve_entity(object).copied() else {
            return Ok(());
        };
        let location = self
            .world()
            .locate(object.entity)
            .ok_or(WorldError::NoEntity(object.entity))?;
        let unit = self
            .rules
            .symbols
            .card_type_unit
            .ok_or(MatchError::MissingSymbol("unit"))?;
        if state.controller == actor
            || !self.zones().is_battlefield(self.world(), location.zone)
            || self.has_card_type(object, unit) != Some(true)
        {
            return Ok(());
        }
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        let changed = world
            .set_controller(object.entity, actor)
            .and_then(|_| world.set_orientation(object.entity, crate::setup::READY));
        if let Err(error) = changed {
            world.rollback(mark)?;
            return Err(error.into());
        }
        world.commit(mark)?;
        self.observe_causal_answer(
            "borrow_unit",
            None,
            object,
            state.definition,
            state.controller,
        );
        self.borrowed_units.push(BorrowedUnit {
            object,
            previous_controller: state.controller,
        });
        self.refresh_witness_layers()?;
        self.board_resolution.affects_lethality(actor);
        self.queue_move_contest(actor, location.zone);
        Ok(())
    }

    pub(super) fn recall_borrowed_units(&mut self) -> Result<()> {
        if self.borrowed_units.is_empty() {
            return Ok(());
        }
        let links = std::mem::take(&mut self.borrowed_units);
        if let Err(error) = self.recall_units(&links) {
            self.borrowed_units = links;
            return Err(error);
        }
        Ok(())
    }

    /// A recall keeps the object, attachments and orientation, and does not
    /// generate the ordinary unit-move event.
    pub(super) fn recall_controlled_units(
        &mut self,
        actor: SeatId,
        cards: &[EntityRef],
        home: ZoneId,
    ) -> Result<VmOutcome> {
        // The effect can name another player as the new controller. Only
        // recall objects already controlled by the recipient to that base.
        let actor = [Some(actor), self.opponent(actor)]
            .into_iter()
            .flatten()
            .find(|&seat| self.zones().owned(seat, SeatZone::Base) == Some(home))
            .ok_or(VmError::InvalidChoice)?;
        let links: Vec<_> = cards
            .iter()
            .copied()
            .filter(|&object| self.controller(object) == Some(actor))
            .map(|object| BorrowedUnit {
                object,
                previous_controller: actor,
            })
            .collect();
        self.recall_units(&links)
    }

    fn recall_units(&mut self, links: &[BorrowedUnit]) -> Result<VmOutcome> {
        let zones = self.zones();
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        let recalled = (|| -> Result<Vec<(EntityRef, ZoneId, ZoneId)>> {
            let mut recalled = Vec::new();
            for link in links {
                if world.resolve_entity(link.object).is_none() {
                    continue;
                }
                let origin = world
                    .locate(link.object.entity)
                    .ok_or(WorldError::NoEntity(link.object.entity))?;
                let at_base = (0..world.seat_count())
                    .filter_map(SeatId::new)
                    .any(|seat| zones.owned(seat, SeatZone::Base) == Some(origin.zone));
                if !at_base && !zones.is_battlefield(world, origin.zone) {
                    continue;
                }
                let home = zones
                    .owned(link.previous_controller, SeatZone::Base)
                    .ok_or(MatchError::MissingSymbol("base"))?;
                world.set_controller(link.object.entity, link.previous_controller)?;
                if origin.zone != home {
                    let slot = world.members(home).ok_or(WorldError::NoZone(home))?.len() as u16;
                    world.move_entity(
                        link.object.entity,
                        Location { zone: home, slot },
                        IncarnationChange::Preserve,
                    )?;
                    recalled.push((link.object, origin.zone, home));
                }
            }
            Ok(recalled)
        })();
        let recalled = match recalled {
            Ok(recalled) => recalled,
            Err(error) => {
                world.rollback(mark)?;
                return Err(error);
            }
        };
        world.commit(mark)?;
        for &(object, from, to) in &recalled {
            self.observe_board_departure(from, to, Some(object))?;
        }
        self.clear_abandoned_fields(&recalled)?;
        self.refresh_witness_layers()?;
        Ok(applied(i32::try_from(recalled.len())?, None))
    }

    fn clear_abandoned_fields(&mut self, recalled: &[(EntityRef, ZoneId, ZoneId)]) -> Result<()> {
        let unit = self
            .rules
            .symbols
            .card_type_unit
            .ok_or(MatchError::MissingSymbol("unit"))?;
        for (index, field) in self.fields.into_iter().enumerate() {
            if field.controller.is_some()
                && recalled.iter().any(|&(_, from, _)| field.site == from)
                && self
                    .world()
                    .members(field.site)
                    .ok_or(WorldError::NoZone(field.site))?
                    .iter()
                    .filter_map(|&card| self.world().bind_entity(card))
                    .all(|card| self.has_card_type(card, unit) != Some(true))
            {
                self.trash_displaced_hidden(field.site, None)?;
                self.fields[index].controller = None;
            }
        }
        self.sync_site_controllers();
        Ok(())
    }
}
