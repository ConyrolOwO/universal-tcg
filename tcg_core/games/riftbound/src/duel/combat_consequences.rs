//! Commit a live Might sample for the duration of the triggering combat.

use tcg_ir::vm::{Immediate, VmValue};

use super::*;

pub(super) const MIGHT_BONUS: &str = "add_combat_might_snapshot";

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn add_combat_might_bonus(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> Result<HostStep<()>> {
        let [Immediate::Int(scale)] = arguments else {
            return Err(VmError::Malformed("combat Might multiplier").into());
        };
        let chain = self.turn.priority().chain();
        let entry = chain
            .last()
            .filter(|entry| origin.chain_item == Some(entry.id.get()))
            .ok_or(VmError::InvalidChoice)?;
        let Item::Trigger { prepared, .. } = &entry.payload else {
            return Err(VmError::InvalidChoice.into());
        };
        let [VmValue::Zone(field)] = prepared.capture.captures.as_slice() else {
            return Err(VmError::Malformed("combat Might needs the captured battlefield").into());
        };
        if prepared.capture.origin.source != origin.source
            || prepared.capture.origin.actor != origin.actor
        {
            return Err(VmError::InvalidChoice.into());
        }
        if !self
            .turn
            .priority()
            .showdown()
            .is_some_and(|showdown| showdown.battlefield == *field)
            || !self
                .showdown_ledger
                .as_ref()
                .is_some_and(ShowdownMembers::is_combat)
            || !self
                .entity_zone(origin.source)
                .is_some_and(|zone| self.is_board_zone(zone))
        {
            return Ok(HostStep::Complete(()));
        }
        let might = self
            .rules
            .symbols
            .stat_might
            .ok_or(MatchError::MissingSymbol("might"))?;
        let sampled = self
            .view()
            .combat_or_derived_might(origin.source, might)
            .unwrap_or_default();
        let bonus = i32::try_from(sampled)?
            .checked_mul(i32::try_from(*scale)?)
            .ok_or(VmError::Malformed("combat Might bonus overflow"))?;
        if bonus != 0 {
            self.facts.grant_combat_might(origin.source, bonus);
            self.board_resolution.affects_lethality(origin.actor);
        }
        Ok(HostStep::Complete(()))
    }
}
