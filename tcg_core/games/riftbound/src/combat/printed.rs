use tcg_core::{CardDefId, EntityRef, SeatId};
use tcg_pack::{
    ArchivedGamePack,
    game_pack::{
        ArchivedBaseStatValue, ArchivedCardDef, ArchivedCellValue, ArchivedOperandCell,
        ArchivedSpan, PayloadTag,
    },
};

use super::{CombatError, CombatUnit};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CombatPrint {
    /// Some card objects obtain base Might from the state that created them.
    pub might: Option<u32>,
    pub assault: u32,
    pub shield: u32,
    pub tank: bool,
    pub backline: bool,
}

impl CombatPrint {
    /// Applies the printed role bonus. The caller adds any later continuous
    /// modifications to the returned effective battlefield unit.
    pub fn unit(
        self,
        unit: EntityRef,
        controller: SeatId,
        attacker: SeatId,
        marked: u32,
    ) -> Result<CombatUnit, CombatError> {
        self.unit_with_base(
            unit,
            controller,
            attacker,
            marked,
            self.might
                .ok_or(CombatError::EffectiveMightRequired(unit))?,
        )
    }

    /// Builds a Unit after the host has supplied a non-printed base Might.
    pub fn unit_with_base(
        self,
        unit: EntityRef,
        controller: SeatId,
        attacker: SeatId,
        marked: u32,
        base: u32,
    ) -> Result<CombatUnit, CombatError> {
        let bonus = if controller == attacker {
            self.assault
        } else {
            self.shield
        };
        Ok(CombatUnit {
            unit,
            controller,
            might: base.checked_add(bonus).ok_or(CombatError::AmountOverflow)?,
            marked,
            tank: self.tank,
            backline: self.backline,
            contributes: true,
        })
    }
}

/// Resolves schema IDs once. All card data comes from the verified pack view.
pub struct CombatCatalog<'a> {
    pack: &'a ArchivedGamePack,
    unit: u32,
    might: u32,
    assault: u32,
    shield: u32,
    tank: u32,
    backline: u32,
}

impl<'a> CombatCatalog<'a> {
    pub fn from_archive(pack: &'a ArchivedGamePack) -> Result<Self, CombatError> {
        let symbol = |kind, name| {
            crate::pack_symbol(pack, kind, name).ok_or(CombatError::MissingSymbol(name))
        };
        Ok(Self {
            pack,
            unit: symbol("card_type", "unit")?,
            might: symbol("stat", "might")?,
            assault: symbol("keyword", "Assault")?,
            shield: symbol("keyword", "Shield")?,
            tank: symbol("keyword", "Tank")?,
            backline: symbol("keyword", "Backline")?,
        })
    }

    pub fn read(&self, id: CardDefId) -> Result<CombatPrint, CombatError> {
        if !self
            .pack
            .cards
            .get(id.0 as usize)
            .is_some_and(|card| crate::has_type(card, self.unit))
        {
            return Err(CombatError::InvalidUnitPrint(id));
        }
        self.read_characteristics(id)
    }

    /// For the live board the unit type can come from a continuous effect.
    /// Read only printed characteristics here, leaving type and Might to layers.
    pub(crate) fn read_characteristics(&self, id: CardDefId) -> Result<CombatPrint, CombatError> {
        let invalid = || CombatError::InvalidUnitPrint(id);
        let card = self.pack.cards.get(id.0 as usize).ok_or_else(invalid)?;
        let might = card
            .base_stats
            .iter()
            .find(|stat| stat.stat_id.to_native() == self.might)
            .map(|stat| match &stat.value {
                ArchivedBaseStatValue::Unsigned(value) => u32::try_from(value.to_native())
                    .map(Some)
                    .map_err(|_| invalid()),
                ArchivedBaseStatValue::Int(value) => u32::try_from(value.to_native())
                    .map(Some)
                    .map_err(|_| invalid()),
                ArchivedBaseStatValue::Dynamic(_) => Ok(None),
                ArchivedBaseStatValue::FloatBits(_) => Err(invalid()),
            })
            .transpose()?
            .flatten();
        let payload = Payload {
            pack: self.pack,
            card,
        };
        let amount = |id, name| {
            if has_keyword(card, id) {
                payload.keyword_amount(name).ok_or_else(invalid)
            } else {
                Ok(0)
            }
        };
        Ok(CombatPrint {
            might,
            assault: amount(self.assault, "Assault")?,
            shield: amount(self.shield, "Shield")?,
            tank: has_keyword(card, self.tank),
            backline: has_keyword(card, self.backline),
        })
    }
}

fn has_keyword(card: &ArchivedCardDef, id: u32) -> bool {
    card.keyword_mask
        .get((id / 64) as usize)
        .is_some_and(|word| word.to_native() & (1 << (id % 64)) != 0)
}

struct Payload<'a> {
    pack: &'a ArchivedGamePack,
    card: &'a ArchivedCardDef,
}

impl<'a> Payload<'a> {
    fn keyword_amount(&self, name: &str) -> Option<u32> {
        let root = self.card.payload_root.to_native();
        let keywords = self.list(self.field(root, "keywords")?)?;
        let keyword = keywords.iter().find_map(|entry| {
            let keyword = self.node(&entry.value)?;
            (self.text(self.field(keyword, "name")?)? == name).then_some(keyword)
        })?;
        let occurrences = self.list(self.field(keyword, "occurrences")?)?;
        // A bare keyword following its numbered declaration can be a reference
        // to that value in rules text. Count declarations, not references.
        let numbered = occurrences.iter().any(|entry| {
            matches!(
                self.node(&entry.value)
                    .and_then(|node| self.field(node, "parameters")),
                Some(ArchivedCellValue::Node(_))
            )
        });
        occurrences.iter().try_fold(0u32, |total, entry| {
            let occurrence = self.node(&entry.value)?;
            let parameters = self.field(occurrence, "parameters")?;
            let amount = match parameters {
                ArchivedCellValue::Null => u32::from(!numbered),
                ArchivedCellValue::Node(_) => {
                    let parameter = self.node(parameters)?;
                    match self.field(parameter, "value")? {
                        ArchivedCellValue::Unsigned(value) => {
                            u32::try_from(value.to_native()).ok()?
                        }
                        ArchivedCellValue::Int(value) => u32::try_from(value.to_native()).ok()?,
                        _ => return None,
                    }
                }
                _ => return None,
            };
            total.checked_add(amount)
        })
    }

    fn node(&self, value: &ArchivedCellValue) -> Option<u32> {
        let ArchivedCellValue::Node(index) = value else {
            return None;
        };
        Some(index.to_native())
    }

    fn text(&self, value: &ArchivedCellValue) -> Option<&'a str> {
        let ArchivedCellValue::String(index) = value else {
            return None;
        };
        self.pack
            .strings
            .get(index.to_native() as usize)
            .map(|text| text.as_str())
    }

    fn field(&self, object: u32, name: &str) -> Option<&'a ArchivedCellValue> {
        let node = self.card.payload.nodes.get(object as usize)?;
        if node.tag.to_native() != PayloadTag::Object as u32 {
            return None;
        }
        self.values(&node.fields)?.iter().find_map(|cell| {
            let key = self.pack.strings.get(cell.key.to_native() as usize)?;
            (key.as_str() == name).then_some(&cell.value)
        })
    }

    fn list(&self, value: &ArchivedCellValue) -> Option<&'a [ArchivedOperandCell]> {
        let ArchivedCellValue::List(span) = value else {
            return None;
        };
        self.values(span)
    }

    fn values(&self, span: &ArchivedSpan) -> Option<&'a [ArchivedOperandCell]> {
        let start = span.start.to_native();
        let end = start.checked_add(span.len.to_native())?;
        self.card.payload.operands.get(start as usize..end as usize)
    }
}
