//! Deliver signed delayed declarations after their committed event.

use tcg_ir::{
    RuleProgram,
    eval::EvalContext,
    play_spec::read_event_filter,
    vm::{TargetBindings, TriggerRequest, TriggerSchedule, VmValue, delayed_event_bindings},
};
use tcg_pack::ArchivedSlotKind;

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn register_delayed(
        &mut self,
        request: TriggerRequest,
    ) -> std::result::Result<(), VmError> {
        let Some(entry) = self.turn.priority().chain().last() else {
            return Err(VmError::InvalidChoice);
        };
        if self.turn.priority().window() != Window::Resolving(entry.id)
            || request.origin.chain_item != Some(entry.id.get())
            || request.origin.actor != entry.controller
        {
            return Err(VmError::InvalidChoice);
        }
        let (source, definition) = match &entry.payload {
            Item::Spell(spell) => (spell.paid.source, spell.definition),
            Item::Trigger { prepared, .. } => (
                prepared.capture.origin.source,
                prepared.capture.donor_definition,
            ),
            Item::Activation(ability) => (ability.paid.source, ability.definition),
            _ => return Err(VmError::InvalidChoice),
        };
        let card = &self.pack.cards[definition.0 as usize];
        let start = card.slots.start.to_native();
        if source != request.origin.source
            || !(start..start + card.slots.len.to_native()).contains(&request.body_slot)
            || !matches!(
                RuleProgram::new(self.pack, request.body_slot)?.slot().kind,
                ArchivedSlotKind::Subroutine
            )
        {
            return Err(VmError::InvalidChoice);
        }
        let event = match request.schedule {
            TriggerSchedule::Delayed { event, .. }
            | TriggerSchedule::DelayedWithSubject { event, .. } => event,
            _ => return Err(VmError::InvalidChoice),
        };
        read_event_filter(self.pack, event)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        self.reflexive_play.queue.register(request);
        Ok(())
    }

    pub(super) fn capture_delayed_event(&mut self, event: &Event<Committed<'_>>) -> Result<usize> {
        self.capture_delayed_with_snapshot(event, None)
    }

    /// Use actual marks after prevention. No changes to lethal thresholds or
    /// assignment rules. A delayed ability retains its original controller.
    pub(super) fn capture_unit_damage(
        &mut self,
        before: crate::combat_apply::UnitBeforeCombatEvent,
        placed: u32,
    ) -> Result<()> {
        if placed > 0
            && let Some(kind) = self.event_kind("unit_damaged")
        {
            // Mark the damaged incarnation, even when cleanup later heals it.
            self.facts
                .unit_events_this_turn
                .insert((before.lki.entity, u32::from(kind.0)));
            self.observe_intent_event_kind(kind);
            if self.reflexive_play.queue.delayed_len() != 0 {
                let event = self.caused_board_event(
                    kind,
                    before.controller(),
                    Some(before.lki.entity),
                    Some(before.lki.entity),
                );
                let pending_start = self.pending_triggers.len();
                self.capture_delayed_with_snapshot(&event, Some(before))?;
                self.observe_causal_triggers_only(&event, pending_start);
            }
        }
        Ok(())
    }

    pub(super) fn capture_delayed_with_snapshot(
        &mut self,
        event: &Event<Committed<'_>>,
        casualty: Option<crate::combat_apply::UnitBeforeCombatEvent>,
    ) -> Result<usize> {
        if self.reflexive_play.queue.delayed_len() == 0 {
            return Ok(0);
        }
        let mut queue = std::mem::take(&mut self.reflexive_play.queue);
        // A departure has already advanced the object's incarnation. Compare the
        // saved binding to the event snapshot, never to a later copy on the board.
        let live = self.view();
        let host = crate::triggers::SnapshotView::for_event(
            &live,
            event,
            casualty,
            pack_symbol(self.pack, "counter", "buff"),
        );
        let captured = queue.observe_with_captures(
            event,
            event.payload.subject.map(|subject| subject.object),
            |declaration, invocation, event| -> Result<bool> {
                let filter = read_event_filter(self.pack, declaration)
                    .map_err(|error| VmError::HostFailure(error.to_string()))?;
                if filter.event.name == "source_spell_kill"
                    && event.cause != Some(invocation.origin.to_event_cause())
                {
                    return Ok(false);
                }
                let (registers, inputs) =
                    delayed_event_bindings(self.pack, declaration, &invocation.captures)?;
                let context = EvalContext {
                    pack: self.pack,
                    program: RuleProgram::new(self.pack, declaration.slot)?,
                    host: &host,
                    actor: invocation.origin.actor,
                    source: invocation.origin.source,
                    registers: &registers,
                    inputs: &inputs,
                    targets: &TargetBindings::new(),
                };
                Ok(crate::triggers::matches_event_filter(
                    self.world(),
                    &filter,
                    &context,
                    event,
                    false,
                )?)
            },
        );
        self.reflexive_play.queue = queue;
        let count = captured?;
        while let Some(ready) = self.reflexive_play.queue.pop_ready() {
            let (index, _) = self
                .pack
                .cards
                .iter()
                .enumerate()
                .find(|(_, card)| {
                    let start = card.slots.start.to_native();
                    (start..start + card.slots.len.to_native()).contains(&ready.body_slot)
                })
                .ok_or(VmError::InvalidChoice)?;
            let donor = ready.origin.source;
            let mut capture =
                CapturedTrigger::from_reflexive(donor, CardDefId(u32::try_from(index)?), ready);
            capture.event = event.kind;
            // CR 355.5.b. A delayed relocation declares its public mover when
            // the delayed item is finalized, not on the original hold.
            if Some(event.kind) == self.event_kind("main_phase_start")
                && matches!(capture.captures.as_slice(), [VmValue::Zone(_)])
                && let Some(bind) = delayed_selection_bind(self.pack, capture.slot)
            {
                let mut vm = Vm::new(
                    self.pack,
                    capture.donor_definition,
                    capture.slot,
                    capture.origin,
                    TargetBindings::new(),
                    capture.captures.clone(),
                )?;
                let Progress::NeedChoice(ballot) = vm.step(self)? else {
                    return Err(VmError::InvalidChoice.into());
                };
                let tcg_ir::vm::ChoiceKind::Entities {
                    candidates,
                    min: 0,
                    max: 1,
                    visibility: tcg_ir::vm::SelectionVisibility::Public,
                } = ballot.request.kind
                else {
                    return Err(VmError::InvalidChoice.into());
                };
                if candidates.is_empty() {
                    continue;
                }
                capture.optional = true;
                capture.scheduled_selection = Some(Box::new(crate::triggers::TriggerTargetOffer {
                    bind,
                    count: [0, 1],
                    candidates,
                    group_constraint: None,
                }));
            }
            if Some(event.kind) == self.event_kind("immediate_main_phase_start") {
                self.apply_immediate_adds(vec![capture])?;
                continue;
            }
            self.pending_triggers.push(capture);
        }
        Ok(count)
    }

    pub(super) fn finish_delayed_turn(&mut self) -> Result<()> {
        if self.reflexive_play.queue.delayed_len() == 0 {
            return Ok(());
        }
        if let Some(kind) = self.event_kind("turn_ended") {
            self.capture_delayed_event(&board_event(kind, self.turn.active(), None))?;
        }
        self.reflexive_play.queue.end_turn();
        self.require_no_pending_triggers()
    }
}

pub(super) fn delayed_selection_bind(pack: &ArchivedGamePack, slot: u32) -> Option<u32> {
    use tcg_ir::ArchivedCellValue;
    use tcg_pack::{Opcode, symbol_tag};
    let program = RuleProgram::new(pack, slot).ok()?;
    let fields = program.operands_in(&program.root()?.fields).ok()?;
    let ArchivedCellValue::List(body) = &fields
        .iter()
        .find(|field| field.key.to_native() == symbol_tag("body"))?
        .value
    else {
        return None;
    };
    let ArchivedCellValue::Instruction(first) = &program.operands_in(body).ok()?.first()?.value
    else {
        return None;
    };
    let first = first.to_native();
    if program.opcode(first).ok()? != Opcode::SelectCards {
        return None;
    }
    let ArchivedCellValue::String(bind) = &program
        .instruction_fields(first)
        .ok()?
        .iter()
        .find(|field| field.key.to_native() == symbol_tag("bind"))?
        .value
    else {
        return None;
    };
    Some(bind.to_native())
}
