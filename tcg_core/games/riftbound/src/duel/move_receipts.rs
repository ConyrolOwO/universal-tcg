//! Dispatch movement observers and immediate resource awards from one receipt.

use tcg_ir::vm::{TargetBindings, VmHost};

use super::*;

struct ImmediateAwards {
    entry: Option<EntityRef>,
    restriction: Option<(Origin, VmIntent)>,
    pools: ResourcePools,
    energy: ResourceId,
    power: ResourceId,
}

impl ExprHost for ImmediateAwards {
    fn entities(&self) -> Vec<EntityRef> {
        Vec::new()
    }
}

impl VmHost for ImmediateAwards {
    fn emit(
        &mut self,
        origin: Origin,
        intent: VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        // Entry choices take effect before the next priority window. Only a
        // restriction on the entering object can accompany these resource adds.
        if let VmIntent::AddModifier {
            target,
            modifier: tcg_ir::vm::VmModifier::Restriction(_),
            duration: tcg_ir::vm::Duration::UntilEndOfTurn,
            ..
        } = &intent
            && self.entry == Some(*target)
            && origin.source == *target
            && self.restriction.is_none()
        {
            self.restriction = Some((origin, intent));
            return Ok(HostStep::Complete(applied(1, None)));
        }
        let VmIntent::AddResource {
            player,
            resource,
            count,
        } = intent
        else {
            return Err(VmError::Malformed(
                "immediate Add must produce only resources",
            ));
        };
        let resource = u8::try_from(resource)
            .map(ResourceId)
            .map_err(|_| VmError::Malformed("immediate Add has invalid resource"))?;
        if origin.actor != player || ![self.energy, self.power].contains(&resource) || count <= 0 {
            return Err(VmError::Malformed(
                "immediate Add must produce Energy or flexible Power for its controller",
            ));
        }
        let total = self
            .pools
            .amount(player, resource)
            .and_then(|amount| amount.checked_add_signed(count))
            .ok_or(VmError::Malformed("immediate Add balance overflow"))?;
        self.pools
            .set(player, resource, total)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        Ok(HostStep::Complete(applied(count, None)))
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn capture_move_receipt(&mut self, event: Event<Committed<'_>>) -> Result<()> {
        if let Some(subject) = event.payload.subject {
            self.turn.history_mut().record_unit_move(subject.object);
        }
        self.apply_move_adds(&event)?;
        self.capture_event(&event, |_, _| 0)?;
        Ok(())
    }

    fn apply_move_adds(&mut self, event: &Event<Committed<'_>>) -> Result<()> {
        let Some(kind) = self.event_kind("immediate_move") else {
            return Ok(());
        };
        let Some(unit) = event.payload.subject.map(|subject| subject.object) else {
            return Ok(());
        };
        let Some(card) = self.card_definition(unit) else {
            return Ok(());
        };
        if !self.rules.triggers.card_observes(card, kind) {
            return Ok(());
        }
        let mut receipt = self.caused_board_event(
            kind,
            event.actor.unwrap_or(self.turn.active()),
            None,
            event.cause.map(|c| c.source),
        );
        receipt.cause = event.cause.or(receipt.cause);
        receipt.payload.subject = event.payload.subject;
        receipt.payload.from = event.payload.from;
        receipt.payload.to = event.payload.to;
        let captures = self.rules.triggers.capture_filtered(
            self.world(),
            &self.view(),
            &receipt,
            self.turn.active(),
            |_, _| 0,
            |donor| donor == unit,
        )?;
        self.apply_immediate_adds(captures)
    }

    pub(super) fn apply_immediate_adds(&mut self, captures: Vec<CapturedTrigger>) -> Result<()> {
        self.apply_immediate(captures, None)
    }

    pub(super) fn apply_immediate_entry(
        &mut self,
        captures: Vec<CapturedTrigger>,
        entry: EntityRef,
    ) -> Result<()> {
        self.apply_immediate(captures, Some(entry))
    }

    fn apply_immediate(
        &mut self,
        captures: Vec<CapturedTrigger>,
        entry: Option<EntityRef>,
    ) -> Result<()> {
        if captures.is_empty() {
            return Ok(());
        }
        let mut host = ImmediateAwards {
            entry,
            restriction: None,
            pools: self.resources.clone(),
            energy: self.rules.runes.energy(),
            power: self.rules.runes.wild(),
        };
        for capture in captures {
            if capture.has_declaration() {
                let spec = self.rules.triggers.declaration(&capture)?;
                if spec.optional
                    || spec.finalization_cost.is_some()
                    || spec.usage_limit.is_some()
                    || !spec.targets.is_empty()
                    || spec.player_target.is_some()
                    || spec.zone_target.is_some()
                {
                    return Err(VmError::Malformed(
                        "immediate Add cannot declare or pay an ordinary ability",
                    )
                    .into());
                }
            }
            let mut vm = Vm::new(
                self.pack,
                capture.donor_definition,
                capture.slot,
                capture.origin,
                TargetBindings::new(),
                capture.captures,
            )?;
            if !matches!(vm.advance(&mut host, 32)?, Progress::Complete(_)) {
                return Err(VmError::Malformed("immediate Add must complete synchronously").into());
            }
        }
        if let Some((origin, intent)) = host.restriction {
            VmHost::emit(self, origin, intent)?;
        }
        self.resources = host.pools;
        Ok(())
    }
}
