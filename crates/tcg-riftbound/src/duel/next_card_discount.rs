use tcg_ir::vm::Immediate;

use super::*;

pub(super) const OPERATION: &str = "grant_next_card_discount";

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn grant_next_card_discount(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [Immediate::Int(energy), Immediate::Int(power)] = arguments else {
            return Err(VmError::Malformed("next card discount arguments"));
        };
        let pricing = || VmError::Malformed("invalid next card discount");
        let energy = u32::try_from(*energy).map_err(|_| pricing())?;
        let power = u32::try_from(*power).map_err(|_| pricing())?;
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        let captured = prepared.capture.origin;
        if (captured.actor, captured.source) != (origin.actor, origin.source) {
            return Err(VmError::InvalidChoice);
        }
        self.facts
            .grant_next_card_discount(origin.actor, energy, power);
        Ok(HostStep::Complete(()))
    }

    pub(super) fn consume_next_card_discount(&mut self, actor: SeatId) {
        self.facts.consume_next_card_discount(actor);
    }
}
