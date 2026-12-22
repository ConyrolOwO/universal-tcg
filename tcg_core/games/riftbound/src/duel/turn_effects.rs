use tcg_ir::vm::{Immediate, VmValue};

use super::*;

pub(super) const NEXT_UNIT_DISCOUNT: &str = "grant_next_unit_ending_discount";
const SCHEDULE_ENDING: &str = "schedule_ending_ability";
const RESTRICT_MOVEMENT: &str = "restrict_observed_unit_movement";
const EMPOWER_UNTIL_ENDING: &str = "empower_target_until_ending";
const ENDING_EMPOWER: &str = "scheduled_ending_empower";

pub(super) struct TurnOperations {
    schedule_ending: Option<u16>,
    unit_discount: Option<u16>,
    restrict_movement: Option<u16>,
    empower_until_ending: Option<u16>,
}

impl TurnOperations {
    pub(super) fn read(pack: &ArchivedGamePack) -> Result<Self> {
        let read = |name| {
            pack_symbol(pack, "dialect_op", name)
                .map(u16::try_from)
                .transpose()
        };
        Ok(Self {
            schedule_ending: read(SCHEDULE_ENDING)?,
            unit_discount: read(NEXT_UNIT_DISCOUNT)?,
            restrict_movement: read(RESTRICT_MOVEMENT)?,
            empower_until_ending: read(EMPOWER_UNTIL_ENDING)?,
        })
    }

    pub(super) fn handles(&self, op: u16) -> bool {
        self.schedule_ending == Some(op)
            || self.unit_discount == Some(op)
            || self.restrict_movement == Some(op)
            || self.empower_until_ending == Some(op)
    }
}

#[derive(Clone, Default)]
pub(super) struct TurnEffects {
    pub(super) ending: Vec<CapturedTrigger>,
    pub(super) discounted_plays: Vec<(ChainId, EntityRef)>,
    pub(super) ending_units: Vec<(EntityRef, EntityRef)>,
    pub(super) movement_locks: Vec<(SeatId, EntityRef)>,
    pub(super) death_watchers: Vec<super::death_watch::DeathWatch>,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn apply_turn_operation(
        &mut self,
        origin: Origin,
        op: u16,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        if self.rules.turn_operations.unit_discount == Some(op) {
            let [Immediate::Int(energy), Immediate::Int(power)] = arguments else {
                return Err(VmError::Malformed("next unit discount arguments"));
            };
            let Window::Resolving(id) = self.turn.priority().window() else {
                return Err(VmError::InvalidChoice);
            };
            if !self.turn.priority().chain().last().is_some_and(|entry| entry.id == id && origin.chain_item == Some(id.get())
                && matches!(&entry.payload,Item::Activation(a) if a.paid.source == origin.source && a.paid.actor == origin.actor)) {
                return Err(VmError::InvalidChoice);
            }
            let amount =
                |v| u32::try_from(v).map_err(|_| VmError::Malformed("negative unit discount"));
            self.facts.next_unit_discounts[usize::from(origin.actor.index())].push((
                origin.source,
                amount(*energy)?,
                amount(*power)?,
            ));
            return Ok(HostStep::Complete(()));
        }
        if self.rules.turn_operations.empower_until_ending == Some(op) {
            return self.empower_target_until_ending(origin, arguments);
        }
        let (event, schedule) = if self.rules.turn_operations.schedule_ending == Some(op) {
            ("battlefield_conquer", true)
        } else {
            ("completed_play", false)
        };
        let failure = || VmError::HostFailure(format!("invalid {event} turn effect"));
        if !arguments.is_empty() {
            return Err(failure());
        }
        let event = self.event_kind(event).ok_or_else(&failure)?;
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(failure());
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(failure());
        };
        let capture = &prepared.capture;
        if capture.event != event
            || capture.donor != origin.source
            || capture.origin.actor != origin.actor
        {
            return Err(failure());
        }
        if schedule {
            self.schedule_ending(origin)?;
        } else {
            let [VmValue::Entity(unit)] = capture.captures.as_slice() else {
                return Err(failure());
            };
            let source_zone = self.entity_zone(*unit);
            if source_zone.is_some_and(|zone| self.is_board_zone(zone)) {
                let player = SeatId::new(1 - origin.actor.index()).ok_or_else(failure)?;
                let lock = (player, *unit);
                if !self.turn_effects.movement_locks.contains(&lock) {
                    self.turn_effects.movement_locks.push(lock);
                }
            }
        }
        Ok(HostStep::Complete(()))
    }

    fn empower_target_until_ending(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let invalid = || VmError::HostFailure("invalid temporary empowerment".into());
        let [Immediate::Text(role)] = arguments else {
            return Err(invalid());
        };
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(invalid());
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(invalid());
        };
        let capture = &prepared.capture;
        if Some(capture.event) != self.event_kind("play_card")
            || capture.origin.source != origin.source
            || capture.origin.actor != origin.actor
        {
            return Err(invalid());
        }
        let [VmValue::Zone(site)] = capture.captures.as_slice() else {
            return Err(invalid());
        };
        let [target] = prepared.targets.get(role).map_or(&[][..], Vec::as_slice) else {
            return Ok(HostStep::Complete(()));
        };
        let target = *target;
        if self.entity_zone(origin.source) != Some(*site) || self.entity_zone(target) != Some(*site)
        {
            return Ok(HostStep::Complete(()));
        }
        let Some(event) = self.event_kind(ENDING_EMPOWER) else {
            return Err(invalid());
        };
        let event = self.caused_board_event(event, origin.actor, Some(target), Some(origin.source));
        let captures = self
            .rules
            .triggers
            .capture_filtered(
                self.world(),
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
                |source| source == origin.source,
            )
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        self.set_board_counter(
            origin.actor,
            target,
            self.rules.showdown_members.empowered_counter(),
            1,
        )
        .map_err(|error| VmError::HostFailure(error.to_string()))?;
        if self.turn.phase() != TurnPhase::Ending {
            self.turn_effects.ending.extend(captures);
        }
        Ok(HostStep::Complete(()))
    }

    // Bind at finalization, then rebind exactly once to the entering incarnation.
    // A later departure (including a bounce and replay) removes the granted text.
    pub(super) fn bind_ending_unit(&mut self, id: ChainId, unit: EntityRef) {
        self.turn_effects
            .discounted_plays
            .retain(|&(chain, donor)| {
                if chain == id {
                    self.turn_effects.ending_units.push((donor, unit));
                }
                chain != id
            });
    }

    pub(super) fn capture_ending_units(&mut self) -> Result<()> {
        for (donor, unit) in std::mem::take(&mut self.turn_effects.ending_units) {
            if !self
                .entity_zone(unit)
                .is_some_and(|zone| self.is_board_zone(zone))
            {
                continue;
            }
            let Some(controller) = self.controller(unit) else {
                continue;
            };
            let kind = self
                .event_kind("scheduled_ending_ability")
                .ok_or(MatchError::MissingSymbol("scheduled_ending_ability"))?;
            let event = self.caused_board_event(kind, controller, Some(unit), Some(donor));
            let captures = self.rules.triggers.capture_filtered(
                self.world(),
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
                |source| source == donor,
            )?;
            self.append_trigger_captures(captures)?;
        }
        Ok(())
    }

    fn schedule_ending(&mut self, origin: Origin) -> std::result::Result<(), VmError> {
        if self.turn.phase() == TurnPhase::Ending {
            return Ok(());
        }
        let kind = self
            .event_kind("scheduled_ending_ability")
            .ok_or_else(|| VmError::HostFailure("missing scheduled ending event".into()))?;
        let event =
            self.caused_board_event(kind, origin.actor, Some(origin.source), Some(origin.source));
        let captures = self
            .rules
            .triggers
            .capture_filtered(
                self.world(),
                &self.view(),
                &event,
                self.turn.active(),
                |_, _| 0,
                |source| source == origin.source,
            )
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        self.turn_effects.ending.extend(captures);
        Ok(())
    }
}
