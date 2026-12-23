//! Shared checked reads of the immutable card payload.

use tcg_pack::game_pack::{ArchivedBaseStatValue, ArchivedCardDef, PayloadTag};

use crate::{ArchivedCellValue, ArchivedGamePack, ArchivedOperandCell};

/// 不可变卡牌载荷的零拷贝只读视图，供各游戏规则宿主读取印制字段与标签，避免直接解包 `ArchivedCellValue`。
#[derive(Clone, Copy)]
pub struct CardPayload<'a> {
    pack: &'a ArchivedGamePack,
    card: &'a ArchivedCardDef,
}

/// 指向卡牌载荷内单个值的只读句柄。
#[derive(Clone, Copy)]
pub struct PayloadValue<'a> {
    payload: CardPayload<'a>,
    value: &'a ArchivedCellValue,
}

impl<'a> CardPayload<'a> {
    #[inline]
    pub const fn new(pack: &'a ArchivedGamePack, card: &'a ArchivedCardDef) -> Self {
        Self { pack, card }
    }

    #[inline]
    pub fn root(self) -> u32 {
        self.card.payload_root.to_native()
    }

    /// 读取指定对象节点上的字段值；若节点非法或边界越界则返回错误。
    pub fn field(self, object: u32, name: &str) -> Result<Option<PayloadValue<'a>>, &'static str> {
        Ok(
            object_field(self.pack, self.card, object, name)?.map(|value| PayloadValue {
                payload: self,
                value,
            }),
        )
    }

    /// 直接从已解析的对象节点读取字段值（适用于外部约束节点）。
    pub fn node_field(
        self,
        node: &'a tcg_pack::ArchivedExprNode,
        name: &str,
    ) -> Result<Option<PayloadValue<'a>>, &'static str> {
        if node.tag.to_native() != PayloadTag::Object as u32 {
            return Err("invalid printed card payload object");
        }
        let fields = operands(
            self.card,
            node.fields.start.to_native(),
            node.fields.len.to_native(),
        )?;
        Ok(fields
            .iter()
            .find_map(|cell| {
                let key = self.pack.strings.get(cell.key.to_native() as usize)?;
                (key.as_str() == name).then_some(&cell.value)
            })
            .map(|value| PayloadValue {
                payload: self,
                value,
            }))
    }

    /// 便捷读取指定对象节点上的字段值，忽略格式错误返回 `None`。
    #[inline]
    pub fn field_opt(self, object: u32, name: &str) -> Option<PayloadValue<'a>> {
        self.field(object, name).ok().flatten()
    }
}

impl<'a> PayloadValue<'a> {
    #[inline]
    pub const fn is_null(self) -> bool {
        matches!(self.value, ArchivedCellValue::Null)
    }

    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        match self.value {
            ArchivedCellValue::Bool(value) => Some(*value),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(self) -> Option<&'a str> {
        let ArchivedCellValue::String(index) = self.value else {
            return None;
        };
        self.payload
            .pack
            .strings
            .get(index.to_native() as usize)
            .map(|text| text.as_str())
    }

    #[inline]
    pub fn as_i64(self) -> Option<i64> {
        match self.value {
            ArchivedCellValue::Int(value) => Some(value.to_native()),
            ArchivedCellValue::Unsigned(value) => i64::try_from(value.to_native()).ok(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u32(self) -> Option<u32> {
        match self.value {
            ArchivedCellValue::Int(value) => u32::try_from(value.to_native()).ok(),
            ArchivedCellValue::Unsigned(value) => u32::try_from(value.to_native()).ok(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_u16(self) -> Option<u16> {
        match self.value {
            ArchivedCellValue::Int(value) => u16::try_from(value.to_native()).ok(),
            ArchivedCellValue::Unsigned(value) => u16::try_from(value.to_native()).ok(),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object(self) -> Option<u32> {
        let ArchivedCellValue::Node(index) = self.value else {
            return None;
        };
        Some(index.to_native())
    }

    /// 若当前值为列表，返回零拷贝元素迭代器；边界非法或非列表返回 `Err`。
    pub fn list_items(self) -> Result<impl Iterator<Item = PayloadValue<'a>> + 'a, &'static str> {
        let ArchivedCellValue::List(span) = self.value else {
            return Err("invalid printed list");
        };
        let cells = operands(
            self.payload.card,
            span.start.to_native(),
            span.len.to_native(),
        )?;
        let payload = self.payload;
        Ok(cells.iter().map(move |cell| PayloadValue {
            payload,
            value: &cell.value,
        }))
    }
}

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
