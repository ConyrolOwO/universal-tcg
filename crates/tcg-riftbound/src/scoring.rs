//! Scoring-trigger rules that act once per dispatched unit, including keyword grants.

use std::fmt;

use tcg_core::{CardDefId, EntityRef, WorldState, ZoneId};
use tcg_ir::{
    ArchivedGamePack,
    eval::ExprHost,
    vm::{Origin, VmIntent},
};
use tcg_pack::game_pack::{ArchivedCardDef, ArchivedCellValue, ArchivedSpan, PayloadTag};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnitScoringKind {
    Hold,
    Conquer,
}

/// The adjudicated dispatch for a participating unit. For example, a Conquer
/// that draws in place of scoring still dispatches if the game continues.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnitScoringDispatch {
    pub kind: UnitScoringKind,
    pub source: EntityRef,
    pub site: ZoneId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HuntTrigger {
    pub origin: Origin,
    pub dispatch: UnitScoringDispatch,
    pub quantity: u16,
    experience: u32,
}

impl HuntTrigger {
    /// Use the stored recipient and quantity even if the unit has left play.
    pub fn into_intent(self) -> VmIntent {
        VmIntent::AddResource {
            player: self.origin.actor,
            resource: self.experience,
            count: i32::from(self.quantity),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HuntError {
    MissingSymbol(&'static str),
    MissingDefinition(CardDefId),
    InvalidPrintedKeyword,
    MissingUnitState,
}

impl fmt::Display for HuntError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing Riftbound symbol {name}"),
            Self::MissingDefinition(definition) => {
                write!(f, "missing card definition {}", definition.0)
            }
            Self::InvalidPrintedKeyword => f.write_str("invalid printed Hunt keyword"),
            Self::MissingUnitState => f.write_str("missing live scoring-unit state"),
        }
    }
}

impl std::error::Error for HuntError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HuntRules {
    battlefield: u32,
    unit: u32,
    keyword: u32,
    experience: u32,
}

impl HuntRules {
    pub fn from_pack(pack: &ArchivedGamePack) -> Result<Self, HuntError> {
        Ok(Self {
            battlefield: symbol(pack, "zone", "battlefield")?,
            unit: symbol(pack, "card_type", "unit")?,
            keyword: symbol(pack, "keyword", "Hunt")?,
            experience: symbol(pack, "resource", "experience")?,
        })
    }

    pub fn keyword(self) -> u32 {
        self.keyword
    }

    /// Read the printed contribution of the current logical definition. The
    /// keyword projection omits rule-text references and attached grants.
    pub fn printed_amount(
        self,
        pack: &ArchivedGamePack,
        definition: CardDefId,
    ) -> Result<u16, HuntError> {
        let card = pack
            .cards
            .get(definition.0 as usize)
            .ok_or(HuntError::MissingDefinition(definition))?;
        if card
            .keyword_mask
            .get((self.keyword / 64) as usize)
            .is_none_or(|mask| mask.to_native() & (1 << (self.keyword % 64)) == 0)
        {
            return Ok(0);
        }
        let payload = PrintedPayload { pack, card };
        let keywords = payload.field(card.payload_root.to_native(), "keywords")?;
        for keyword in payload.list(keywords)? {
            let keyword = payload.object(keyword)?;
            if string(pack, payload.field(keyword, "name")?) != Some("Hunt") {
                continue;
            }
            let occurrences = payload.list(payload.field(keyword, "occurrences")?)?;
            let mut total = 0u16;
            for occurrence in occurrences {
                let occurrence = payload.object(occurrence)?;
                let amount = match payload.field(occurrence, "parameters")? {
                    ArchivedCellValue::Null => 1,
                    parameters => {
                        let parameters = payload.object(parameters)?;
                        if string(pack, payload.field(parameters, "kind")?) != Some("amount") {
                            return Err(HuntError::InvalidPrintedKeyword);
                        }
                        let ArchivedCellValue::Int(value) = payload.field(parameters, "value")?
                        else {
                            return Err(HuntError::InvalidPrintedKeyword);
                        };
                        u16::try_from(value.to_native())
                            .map_err(|_| HuntError::InvalidPrintedKeyword)?
                    }
                };
                total = total
                    .checked_add(amount)
                    .ok_or(HuntError::InvalidPrintedKeyword)?;
            }
            return Ok(total);
        }
        Err(HuntError::InvalidPrintedKeyword)
    }

    /// Sample the final keyword amount once, after applying removals and all
    /// grants. Multiple contributions share one chain placement. If scoring
    /// grants an extra placement, the host copies the captured trigger.
    pub fn capture(
        self,
        world: &WorldState,
        host: &impl ExprHost,
        dispatch: UnitScoringDispatch,
        active_amount: impl FnOnce(EntityRef, u32) -> Option<u16>,
    ) -> Result<Option<HuntTrigger>, HuntError> {
        let source = dispatch.source;
        if world.resolve_entity(source).is_none()
            || world
                .locate(source.entity)
                .is_none_or(|location| location.zone != dispatch.site)
            || world
                .zone(dispatch.site)
                .is_none_or(|zone| u32::from(zone.kind) != self.battlefield)
        {
            return Ok(None);
        }
        if !host
            .has_card_type(source, self.unit)
            .ok_or(HuntError::MissingUnitState)?
        {
            return Ok(None);
        }
        let quantity = active_amount(source, self.keyword).ok_or(HuntError::MissingUnitState)?;
        if quantity == 0 {
            return Ok(None);
        }
        let actor = host.controller(source).ok_or(HuntError::MissingUnitState)?;
        Ok(Some(HuntTrigger {
            origin: Origin {
                actor,
                source,
                chain_item: None,
            },
            dispatch,
            quantity,
            experience: self.experience,
        }))
    }
}

fn symbol(pack: &ArchivedGamePack, namespace: &str, name: &'static str) -> Result<u32, HuntError> {
    pack.schema
        .symbols
        .iter()
        .find_map(|symbol| {
            let kind = pack.strings.get(symbol.kind.to_native() as usize)?;
            let text = pack.strings.get(symbol.name.to_native() as usize)?;
            (kind.as_str() == namespace && text.as_str() == name).then(|| symbol.id.to_native())
        })
        .ok_or(HuntError::MissingSymbol(name))
}

fn string<'a>(pack: &'a ArchivedGamePack, value: &ArchivedCellValue) -> Option<&'a str> {
    let ArchivedCellValue::String(index) = value else {
        return None;
    };
    pack.strings
        .get(index.to_native() as usize)
        .map(|text| text.as_str())
}

struct PrintedPayload<'a> {
    pack: &'a ArchivedGamePack,
    card: &'a ArchivedCardDef,
}

impl<'a> PrintedPayload<'a> {
    fn object(&self, value: &ArchivedCellValue) -> Result<u32, HuntError> {
        let ArchivedCellValue::Node(index) = value else {
            return Err(HuntError::InvalidPrintedKeyword);
        };
        Ok(index.to_native())
    }

    fn field(&self, object: u32, name: &str) -> Result<&'a ArchivedCellValue, HuntError> {
        let node = self
            .card
            .payload
            .nodes
            .get(object as usize)
            .filter(|node| node.tag.to_native() == PayloadTag::Object as u32)
            .ok_or(HuntError::InvalidPrintedKeyword)?;
        self.values(&node.fields)?
            .iter()
            .find_map(|cell| {
                self.pack
                    .strings
                    .get(cell.key.to_native() as usize)
                    .filter(|key| key.as_str() == name)
                    .map(|_| &cell.value)
            })
            .ok_or(HuntError::InvalidPrintedKeyword)
    }

    fn list(
        &self,
        value: &ArchivedCellValue,
    ) -> Result<impl Iterator<Item = &'a ArchivedCellValue>, HuntError> {
        let ArchivedCellValue::List(span) = value else {
            return Err(HuntError::InvalidPrintedKeyword);
        };
        Ok(self.values(span)?.iter().map(|cell| &cell.value))
    }

    fn values(&self, span: &ArchivedSpan) -> Result<&'a [tcg_ir::ArchivedOperandCell], HuntError> {
        let start = span.start.to_native();
        let end = start
            .checked_add(span.len.to_native())
            .ok_or(HuntError::InvalidPrintedKeyword)?;
        self.card
            .payload
            .operands
            .get(start as usize..end as usize)
            .ok_or(HuntError::InvalidPrintedKeyword)
    }
}
