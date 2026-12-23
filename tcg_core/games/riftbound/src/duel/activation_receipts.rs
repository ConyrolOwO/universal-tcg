//! Publish completed activation costs separately from the resources paid.

use tcg_ir::{activation_spec::ActivationSpecRef, play_spec::PaymentRef};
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
    if let Some(amount) = program.expr_constant_i32(expression) {
        return Some(amount);
    }
    // A live discount can lower the quote with `max(0, printed - discount)`.
    if program.node_tag(expression)? != symbol_tag("max")
        || program.expr_constant_i32(program.node_field_node(expression, "left")?)? != 0
    {
        return None;
    }
    let reduction = program.node_field_node(expression, "right")?;
    if program.node_tag(reduction)? != symbol_tag("subtract") {
        return None;
    }
    program.expr_constant_i32(program.node_field_node(reduction, "left")?)
}

/// CR 831.1.d.1 sums the authored penalties when multiple copies trigger.
/// Read the archived modifier, including grants whose printed keyword is masked.
pub(super) fn disarm_penalty(spec: &tcg_ir::trigger_spec::TriggerSpecRef<'_>) -> Option<i32> {
    let [index] = spec.body.as_slice() else {
        return None;
    };
    let program = spec.program();
    let node = program.intent_node(*index)?;
    if program.node_tag(node)? != symbol_tag("add_group_modifier") {
        return None;
    }
    let modifier = program.node_field_node(node, "modifier")?;
    program.expr_constant_i32(program.node_field_node(modifier, "amount")?)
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
