//! Counter a declared spell and lock the declared controller for the turn.

use tcg_ir::vm::Immediate;

use super::*;

pub(super) const OPERATION: &str = "counter_and_lock_spell_player";

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn counter_and_lock_spell_player(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> Result<HostStep<()>> {
        let [Immediate::Zone(destination)] = arguments else {
            return Err(VmError::Malformed("counter and restrict destination").into());
        };
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice.into());
        };
        let chain = self.turn.priority().chain();
        let Some(Item::Spell(spell)) = chain
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice.into());
        };
        if spell.paid.actor != origin.actor || spell.paid.source != origin.source {
            return Err(VmError::InvalidChoice.into());
        }
        let Some(target) = spell.chain_target(0) else {
            return Err(VmError::InvalidChoice.into());
        };
        let Some(entry) = chain
            .iter()
            .find(|entry| entry.id < id && entry.id.get() == target.item())
        else {
            return Ok(HostStep::Complete(()));
        };
        if !matches!(entry.payload, Item::Spell(_)) {
            return Err(VmError::InvalidChoice.into());
        }
        let controller = entry.controller;
        if self.friendly_chain_protected(controller) {
            return Ok(HostStep::Complete(()));
        }
        let item = entry.id.get();
        let outcome = self.counter_chain_intent(&VmIntent::CounterChainItem {
            item,
            owner_zone: *destination,
            control_instead: None,
        })?;
        if matches!(
            outcome,
            Some(CounterResult::Removed { .. } | CounterResult::Prevented)
        ) {
            self.facts.spell_locks[usize::from(controller.index())] = true;
        }
        Ok(HostStep::Complete(()))
    }
}
