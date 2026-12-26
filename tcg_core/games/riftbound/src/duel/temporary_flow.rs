//! Grant a signed alternate origin to one physical Spell for the current turn.

use tcg_ir::vm::{HostStep, Immediate};

use super::*;

pub(super) const GRANT_TEMPORARY_FLOW: &str = "grant_temporary_flow";

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn grant_temporary_flow(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [Immediate::Text(binding)] = arguments else {
            return Err(VmError::Malformed("temporary Flow target binding"));
        };
        let Some(entry) = self.turn.priority().chain().last() else {
            return Err(VmError::InvalidChoice);
        };
        if origin.chain_item != Some(entry.id.get())
            || entry.controller != origin.actor
            || self.turn.priority().window() != Window::Resolving(entry.id)
        {
            return Err(VmError::InvalidChoice);
        }
        let Item::Trigger { prepared, .. } = &entry.payload else {
            return Err(VmError::InvalidChoice);
        };
        let Some([spell]) = prepared.targets.get(binding).map(Vec::as_slice) else {
            return Err(VmError::InvalidChoice);
        };
        let spell = *spell;
        let trash = self.zones().owned(origin.actor, SeatZone::Trash);
        let spell_type = self
            .rules
            .symbols
            .card_type_spell
            .ok_or(VmError::Malformed("temporary Flow card type"))?;
        if self.entity_zone(spell) == trash
            && self.view().has_card_type(spell, spell_type) == Some(true)
        {
            self.facts.temporary_flow.insert((origin.actor, spell));
        }
        Ok(HostStep::Complete(()))
    }
}
