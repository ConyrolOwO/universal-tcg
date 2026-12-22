//! Fixed public target zones declared by signed spell filters.

use tcg_core::ZoneId;
use tcg_ir::{
    ArchivedCellValue, RuleProgram,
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
    if tag(program, filter) != Some(symbol_tag("all")) {
        return exact(filter);
    }
    let Some(ArchivedCellValue::List(filters)) = field(program, filter, "filters") else {
        return false;
    };
    program.operands_in(filters).is_ok_and(|children| {
        children.iter().any(|child| {
            let ArchivedCellValue::Node(filter) = &child.value else {
                return false;
            };
            exact(filter.to_native())
        })
    })
}

fn required_actor_zone(program: RuleProgram<'_>, filter: u32) -> Option<u32> {
    if tag(program, filter)? != symbol_tag("in_zone") {
        return None;
    }
    let ArchivedCellValue::Node(zone) = field(program, filter, "zone")? else {
        return None;
    };
    let zone = zone.to_native();
    if tag(program, zone)? != symbol_tag("owned") {
        return None;
    }
    let ArchivedCellValue::Node(owner) = field(program, zone, "owner")? else {
        return None;
    };
    let owner = owner.to_native();
    if tag(program, owner)? == symbol_tag("opponent") {
        let ArchivedCellValue::Node(player) = field(program, owner, "player")? else {
            return None;
        };
        return (tag(program, player.to_native())? == symbol_tag("actor")).then_some(zone);
    }
    (tag(program, owner)? == symbol_tag("actor")).then_some(zone)
}

fn tag(program: RuleProgram<'_>, index: u32) -> Option<u32> {
    Some(program.node(index).ok()?.tag.to_native())
}

fn field<'p>(program: RuleProgram<'p>, index: u32, key: &str) -> Option<&'p ArchivedCellValue> {
    let key = symbol_tag(key);
    program
        .node_fields(index)
        .ok()?
        .iter()
        .find_map(|field| (field.key.to_native() == key).then_some(&field.value))
}
