use tcg_core::{CardDefId, EntityRef, SeatId};
use tcg_ir::card_payload::CardPayload;
use tcg_pack::{
    ArchivedGamePack,
    game_pack::{ArchivedBaseStatValue, ArchivedCardDef},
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
        let payload = CardPayload::new(self.pack, self.card);
        let keyword = payload
            .field_opt(payload.root(), "keywords")?
            .list_items()
            .ok()?
            .find_map(|entry| {
                let node = entry.as_object()?;
                (payload.field_opt(node, "name")?.as_str()? == name).then_some(node)
            })?;
        let occurrences: Vec<_> = payload
            .field_opt(keyword, "occurrences")?
            .list_items()
            .ok()?
            .collect();
        // A bare keyword following its numbered declaration can be a reference
        // to that value in rules text. Count declarations, not references.
        let numbered = occurrences.iter().any(|entry| {
            entry
                .as_object()
                .and_then(|node| payload.field_opt(node, "parameters"))
                .and_then(|params| params.as_object())
                .is_some()
        });
        occurrences.into_iter().try_fold(0u32, |total, entry| {
            let occurrence = entry.as_object()?;
            let parameters = payload.field_opt(occurrence, "parameters")?;
            let amount = if parameters.is_null() {
                u32::from(!numbered)
            } else {
                let parameter = parameters.as_object()?;
                payload.field_opt(parameter, "value")?.as_u32()?
            };
            total.checked_add(amount)
        })
    }
}
