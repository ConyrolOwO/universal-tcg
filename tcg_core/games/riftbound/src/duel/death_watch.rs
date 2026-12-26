//! Observe the exact board incarnation named by a resolving spell until turn end.

use tcg_ir::{schedule::ReadyTrigger, vm::Immediate};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus};

use super::*;

pub(super) const OPERATION: &str = "watch_declared_death";

#[derive(Clone)]
pub(super) struct DeathWatch {
    target: EntityRef,
    definition: CardDefId,
    body: u32,
    origin: Origin,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn watch_declared_death(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [Immediate::Text(role), Immediate::Text(subroutine)] = arguments else {
            return Err(VmError::Malformed(
                "expected death-watch role and subroutine",
            ));
        };
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let Some(Item::Spell(spell)) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        if (spell.paid.actor, spell.paid.source) != (origin.actor, origin.source) {
            return Err(VmError::InvalidChoice);
        }
        let definition = spell.definition;
        let spec = tcg_ir::play_spec::read_play_spec(self.pack, definition)
            .map_err(|error| VmError::HostFailure(error.to_string()))?
            .ok_or(VmError::InvalidChoice)?;
        let targets = spec
            .targets
            .iter()
            .zip(&spell.paid.targets)
            .find_map(|(target, selection)| {
                (target.bind.index == *role).then_some(selection.objects.as_slice())
            })
            .ok_or(VmError::InvalidChoice)?;
        let [target] = *targets else {
            return Ok(HostStep::Complete(()));
        };
        let unit = self
            .rules
            .symbols
            .card_type_unit
            .ok_or(VmError::InvalidChoice)?;
        if self.has_card_type(target, unit) != Some(true)
            || self
                .controller(target)
                .is_none_or(|controller| controller == origin.actor)
            || !self
                .entity_zone(target)
                .is_some_and(|zone| self.is_board_zone(zone))
        {
            return Ok(HostStep::Complete(()));
        }
        let card = &self.pack.cards[definition.0 as usize];
        let first = card.slots.start.to_native();
        let body = (first..first + card.slots.len.to_native())
            .find(|&index| {
                let slot = &self.pack.bytecode.slots[index as usize];
                matches!(slot.kind, ArchivedSlotKind::Subroutine)
                    && matches!(slot.status, ArchivedSlotStatus::Executable)
                    && slot
                        .binding
                        .as_ref()
                        .is_some_and(|name| name.to_native() == *subroutine)
            })
            .ok_or(VmError::UnknownSubroutine(*subroutine))?;
        self.turn_effects.death_watchers.push(DeathWatch {
            target,
            definition,
            body,
            origin,
        });
        Ok(HostStep::Complete(()))
    }

    pub(super) fn capture_death_watchers(&mut self, before: LkiSnapshot) -> Vec<CapturedTrigger> {
        self.turn_effects
            .death_watchers
            .extract_if(.., |watch| watch.target == before.entity)
            .map(|watch| {
                let mut captured = CapturedTrigger::from_reflexive(
                    before.entity,
                    watch.definition,
                    ReadyTrigger {
                        origin: watch.origin,
                        body_slot: watch.body,
                        captures: Vec::new(),
                        optional: false,
                        optional_fee: None,
                    },
                );
                captured.last_known = Some(Box::new(before));
                captured
            })
            .collect()
    }
}
