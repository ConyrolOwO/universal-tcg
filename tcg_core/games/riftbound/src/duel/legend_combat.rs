//! Resolve a paid Legend's recall against the live Showdown.

use tcg_ir::vm::{Immediate, Orientation, VmMoveRoute};

use super::*;

pub(super) const RECALL_OPERATION: &str = "resolve_showdown_recall";

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn resolve_showdown_recall(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> Result<HostStep<()>> {
        let [Immediate::Text(bind)] = arguments else {
            return Err(
                VmError::HostFailure("showdown recall requires a target binding".into()).into(),
            );
        };
        let Some(entry) = self.turn.priority().chain().last() else {
            return Err(
                VmError::HostFailure("showdown recall requires a paid activation".into()).into(),
            );
        };
        let Item::Activation(ability) = &entry.payload else {
            return Err(
                VmError::HostFailure("showdown recall requires a paid activation".into()).into(),
            );
        };
        if origin.chain_item != Some(entry.id.get())
            || origin.source != ability.paid.source
            || origin.actor != ability.paid.actor
        {
            return Err(VmError::HostFailure(
                "showdown recall has the wrong activation origin".into(),
            )
            .into());
        }
        let Some(&[target]) = ability.targets.get(bind).map(Vec::as_slice) else {
            return Ok(HostStep::Complete(()));
        };
        let actor = origin.actor;
        if self.turn.active() != actor
            || self.controller(target) != Some(actor)
            || !self
                .turn
                .priority()
                .showdown()
                .is_some_and(|showdown| self.entity_zone(target) == Some(showdown.battlefield))
        {
            return Ok(HostStep::Complete(()));
        }
        let destination = self
            .zones()
            .owned(actor, SeatZone::Base)
            .ok_or(MatchError::MissingSymbol("base"))?;
        self.relocate_units(
            actor,
            [VmMoveRoute {
                entity: target,
                destination,
            }],
        )?;
        if self.entity_zone(target) == Some(destination)
            && self
                .view()
                .counter(
                    origin.source,
                    self.rules.showdown_members.empowered_counter(),
                )
                .unwrap_or_default()
                > 0
        {
            self.set_orientations(actor, &[target], Orientation::Ready)?;
        }
        Ok(HostStep::Complete(()))
    }
}
