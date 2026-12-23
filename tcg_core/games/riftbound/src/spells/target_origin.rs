//! Fixed public target zones declared by signed spell filters.

use tcg_core::ZoneId;
use tcg_ir::{
    RuleProgram,
    eval::{EvalContext, ExprHost},
};
use tcg_pack::symbol_tag;

/// Recognize a fixed actor or opponent roster by itself or as a direct
/// conjunct. A choice, negation, or target-dependent zone cannot open a roster.
pub(super) fn requires_owned_zone(
    eval: &EvalContext<'_, '_, impl ExprHost + ?Sized>,
    filter: u32,
    destination: ZoneId,
) -> bool {
    let program = eval.program;
    let exact = |filter| {
        required_actor_zone(program, filter)
            .is_some_and(|zone| eval.zone(zone).ok() == Some(destination))
    };
    if program.node_tag(filter) != Some(symbol_tag("all")) {
        return exact(filter);
    }
    program
        .node_field_list_nodes(filter, "filters")
        .is_some_and(|mut children| children.any(|child| child.is_some_and(exact)))
}

fn required_actor_zone(program: RuleProgram<'_>, filter: u32) -> Option<u32> {
    if program.node_tag(filter)? != symbol_tag("in_zone") {
        return None;
    }
    let zone = program.node_field_node(filter, "zone")?;
    if program.node_tag(zone)? != symbol_tag("owned") {
        return None;
    }
    let owner = program.node_field_node(zone, "owner")?;
    if program.node_tag(owner)? == symbol_tag("opponent") {
        let player = program.node_field_node(owner, "player")?;
        return (program.node_tag(player)? == symbol_tag("actor")).then_some(zone);
    }
    (program.node_tag(owner)? == symbol_tag("actor")).then_some(zone)
}
