//! Shared checked reads of the immutable card payload.

use tcg_pack::game_pack::{ArchivedBaseStatValue, ArchivedCardDef, PayloadTag};

use crate::{ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell};

pub(crate) fn printed_stat(card: &ArchivedCardDef, stat: u32) -> Option<i32> {
    let amount = card
        .base_stats
        .iter()
        .find(|entry| entry.stat_id.to_native() == stat);
    match amount.map(|entry| &entry.value) {
        None => Some(0),
        Some(ArchivedBaseStatValue::Int(value)) => value.to_native().try_into().ok(),
        Some(ArchivedBaseStatValue::Unsigned(value)) => value.to_native().try_into().ok(),
        _ => None,
    }
}

pub(crate) fn printed_list_contains(
    pack: &ArchivedGamePack,
    card: &ArchivedCardDef,
    field: &str,
    item_field: Option<&str>,
    value: &str,
) -> Result<bool, &'static str> {
    let Some(field) = object_field(pack, card, card.payload_root.to_native(), field)? else {
        return Ok(false);
    };
    let ArchivedCellValue::List(span) = field else {
        return Err("invalid printed list");
    };
    for item in operands(card, span.start.to_native(), span.len.to_native())? {
        let item = match item_field {
            Some(field) => {
                let ArchivedCellValue::Node(index) = &item.value else {
                    return Err("printed list contains a non-object item");
                };
                object_field(pack, card, index.to_native(), field)?
                    .ok_or("missing printed list item field")?
            }
            None => &item.value,
        };
        let ArchivedCellValue::String(index) = item else {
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

fn object_field<'a>(
    pack: &ArchivedGamePack,
    card: &'a ArchivedCardDef,
    index: u32,
    field: &str,
) -> Result<Option<&'a ArchivedCellValue>, &'static str> {
    let node = card
        .payload
        .nodes
        .get(index as usize)
        .filter(|node| node.tag.to_native() == PayloadTag::Object as u32)
        .ok_or("invalid printed card payload object")?;
    let fields = operands(
        card,
        node.fields.start.to_native(),
        node.fields.len.to_native(),
    )?;
    Ok(fields.iter().find_map(|cell| {
        let name = pack.strings.get(cell.key.to_native() as usize)?;
        (name.as_str() == field).then_some(&cell.value)
    }))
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
