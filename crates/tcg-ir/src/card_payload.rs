//! Shared checked reads of the immutable card payload.

use tcg_pack::game_pack::{ArchivedCardDef, PayloadTag};

use crate::{ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell};

pub(crate) fn printed_list_contains(
    pack: &ArchivedGamePack,
    card: &ArchivedCardDef,
    field: &str,
    value: &str,
) -> Result<bool, &'static str> {
    let root = card
        .payload
        .nodes
        .get(card.payload_root.to_native() as usize)
        .filter(|node| node.tag.to_native() == PayloadTag::Object as u32)
        .ok_or("invalid printed card payload root")?;
    let fields = operands(
        card,
        root.fields.start.to_native(),
        root.fields.len.to_native(),
    )?;
    let Some(field) = fields.iter().find(|cell| {
        pack.strings
            .get(cell.key.to_native() as usize)
            .is_some_and(|name| name.as_str() == field)
    }) else {
        return Ok(false);
    };
    let ArchivedCellValue::List(span) = &field.value else {
        return Err("invalid printed list");
    };
    for item in operands(card, span.start.to_native(), span.len.to_native())? {
        let ArchivedCellValue::String(index) = &item.value else {
            return Err("printed list contains a non-text item");
        };
        let name = pack
            .strings
            .get(index.to_native() as usize)
            .ok_or("invalid printed list string")?;
        if name.as_str() == value {
            return Ok(true);
        }
    }
    Ok(false)
}

fn operands(
    card: &ArchivedCardDef,
    start: u32,
    len: u32,
) -> Result<&[ArchivedOperandCell], &'static str> {
    start
        .checked_add(len)
        .and_then(|end| card.payload.operands.get(start as usize..end as usize))
        .ok_or("invalid printed card payload range")
}
