//! Publish completed activation costs separately from the resources paid.

use tcg_ir::{
    ArchivedCellValue, RuleProgram, activation_spec::ActivationSpecRef, play_spec::PaymentRef,
};
use tcg_pack::symbol_tag;

use super::*;

pub(super) fn printed_activation_energy(spec: &ActivationSpecRef<'_>, energy: u32) -> Option<i32> {
    let [stage] = spec.cost.stages.as_slice() else {
        return None;
    };
    let expression = stage.payments.iter().find_map(|payment| {
        let PaymentRef::Resource {
            resource, amount, ..
        } = payment
        else {
            return None;
        };
        (resource.id == energy).then_some(amount.index)
    });
    let Some(expression) = expression else {
        return Some(0);
    };
    let program = spec.program();
    if let Some(amount) = constant(program, expression) {
        return Some(amount);
    }
    // A live discount can lower the quote with `max(0, printed - discount)`.
    if kind(program, expression)? != symbol_tag("max")
        || constant(program, child(program, expression, "left")?)? != 0
    {
        return None;
    }
    let reduction = child(program, expression, "right")?;
    if kind(program, reduction)? != symbol_tag("subtract") {
        return None;
    }
    constant(program, child(program, reduction, "left")?)
}

/// CR 831.1.d.1 sums the authored penalties when multiple copies trigger.
/// Read the archived modifier, including grants whose printed keyword is masked.
pub(super) fn disarm_penalty(spec: &tcg_ir::trigger_spec::TriggerSpecRef<'_>) -> Option<i32> {
    let [index] = spec.body.as_slice() else {
        return None;
    };
    let program = spec.program();
    let intent = program
        .instruction_fields(*index)
        .ok()?
        .iter()
        .find(|cell| cell.key.to_native() == symbol_tag("intent"))?;
    let ArchivedCellValue::Node(node) = &intent.value else {
        return None;
    };
    let node = node.to_native();
    if kind(program, node)? != symbol_tag("add_group_modifier") {
        return None;
    }
    let modifier = child(program, node, "modifier")?;
    constant(program, child(program, modifier, "amount")?)
}

fn kind(program: RuleProgram<'_>, expression: u32) -> Option<u32> {
    Some(program.node(expression).ok()?.tag.to_native())
}

fn child(program: RuleProgram<'_>, expression: u32, key: &str) -> Option<u32> {
    match field(program, expression, key)? {
        ArchivedCellValue::Node(index) => Some(index.to_native()),
        _ => None,
    }
}

fn constant(program: RuleProgram<'_>, expression: u32) -> Option<i32> {
    if kind(program, expression)? != symbol_tag("constant") {
        return None;
    }
    match field(program, expression, "value")? {
        ArchivedCellValue::Int(value) => i32::try_from(value.to_native()).ok(),
        ArchivedCellValue::Unsigned(value) => i32::try_from(value.to_native()).ok(),
        _ => None,
    }
}

fn field<'p>(
    program: RuleProgram<'p>,
    expression: u32,
    key: &str,
) -> Option<&'p ArchivedCellValue> {
    let key = symbol_tag(key);
    program
        .node_fields(expression)
        .ok()?
        .iter()
        .find(|cell| cell.key.to_native() == key)
        .map(|cell| &cell.value)
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn capture_completed_activation(
        &mut self,
        activation: &gear_activations::ActivatedGear,
    ) -> Result<()> {
        let Some(kind) = self.event_kind("completed_activation") else {
            return Ok(());
        };
        let mut event = self.caused_board_event(
            kind,
            activation.paid.actor,
            Some(activation.paid.source),
            Some(activation.paid.source),
        );
        event.payload.amount = activation.base_energy;
        self.capture_event(&event, |_, _| 0)?;
        Ok(())
    }
}
