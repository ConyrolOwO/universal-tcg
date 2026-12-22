//! Preserve ordered-set provenance across a replaceable reveal without
//! extending the archive or the serialized continuation. The lexical bind
//! instruction already contains the zone, limit and inclusive stopping rule.
use super::*;

#[derive(Clone, Debug)]
pub struct RevealPrefix {
    pub register: u32,
    pub zone: ZoneId,
    pub limit: usize,
    pub revealer: Option<SeatId>,
    pub stop_after: Vec<EntityRef>,
}

fn binding(frame: &Frame<'_>, set: u32) -> Result<Option<(u32, u32)>, VmError> {
    let program = frame.program;
    if program.node(set)?.tag.to_native() != symbol_tag("register") {
        return Ok(None);
    }
    let name = Fields::node(program, set)?.string("name")?;
    for block in frame.blocks.iter().rev() {
        for cell in block.body[..block.pc].iter().rev() {
            let ArchivedCellValue::Instruction(id) = &cell.value else {
                continue;
            };
            let id = id.to_native();
            if program.opcode(id)? != Opcode::Bind {
                continue;
            }
            let bind = Fields::new(program, program.instruction_fields(id)?);
            if bind.string("bind")? != name {
                continue;
            }
            let operand = Fields::node(program, bind.node_id("value")?)?;
            let source = operand.node_id("value")?;
            return Ok(
                (program.node(source)?.tag.to_native() == symbol_tag("zone_prefix"))
                    .then_some((name, source)),
            );
        }
    }
    Ok(None)
}

pub(super) fn empty_prefix(
    context: &EvalContext<'_, '_, impl ExprHost>,
    frame: &Frame<'_>,
    filter: u32,
) -> Result<bool, VmError> {
    if frame.program.node(filter)?.tag.to_native() != symbol_tag("in_set") {
        return Ok(false);
    }
    let set = Fields::node(frame.program, filter)?.node_id("entities")?;
    Ok(binding(frame, set)?.is_some() && context.set(set)?.is_empty())
}

pub(super) fn prefix(
    context: &EvalContext<'_, '_, impl ExprHost>,
    frame: &Frame<'_>,
    intent: u32,
) -> Result<Option<RevealPrefix>, VmError> {
    let fields = Fields::node(frame.program, intent)?;
    let Some((register, source)) = binding(frame, fields.node_id("cards")?)? else {
        return Ok(None);
    };
    let prefix = Fields::node(frame.program, source)?;
    let limit = usize::try_from(unsigned(prefix.value("count")?)?)
        .map_err(|_| VmError::Malformed("prefix count"))?;
    let zone = context.zone(prefix.node_id("zone")?)?;
    let revealer = fields
        .optional_node("revealer")?
        .map(|node| context.player(node))
        .transpose()?;
    let mut stop_after = Vec::new();
    if let Some(filter) = prefix.optional_node("stop_after")? {
        for member in context.host.zone_members(zone).unwrap_or_default() {
            if context.filter(filter, member)? {
                stop_after.push(member)
            }
        }
    }
    Ok(Some(RevealPrefix {
        register,
        zone,
        limit,
        revealer,
        stop_after,
    }))
}
