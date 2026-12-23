//! Scoring-trigger rules that act once per dispatched unit, including keyword grants.

use std::fmt;

use tcg_core::{CardDefId, EntityRef, WorldState, ZoneId};
use tcg_ir::{
    ArchivedGamePack,
    card_payload::CardPayload,
    eval::ExprHost,
    vm::{Origin, VmIntent},
};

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
        let payload = CardPayload::new(pack, card);
        let invalid = || HuntError::InvalidPrintedKeyword;
        let keywords = payload
            .field_opt(payload.root(), "keywords")
            .ok_or_else(invalid)?
            .list_items()
            .map_err(|_| invalid())?;
        for keyword in keywords {
            let keyword = keyword.as_object().ok_or_else(invalid)?;
            if payload.field_opt(keyword, "name").and_then(|v| v.as_str()) != Some("Hunt") {
                continue;
            }
            let occurrences = payload
                .field_opt(keyword, "occurrences")
                .ok_or_else(invalid)?
                .list_items()
                .map_err(|_| invalid())?;
            let mut total = 0u16;
            for occurrence in occurrences {
                let occurrence = occurrence.as_object().ok_or_else(invalid)?;
                let parameters = payload
                    .field_opt(occurrence, "parameters")
                    .ok_or_else(invalid)?;
                let amount = if parameters.is_null() {
                    1
                } else {
                    let parameters = parameters.as_object().ok_or_else(invalid)?;
                    if payload
                        .field_opt(parameters, "kind")
                        .and_then(|v| v.as_str())
                        != Some("amount")
                    {
                        return Err(invalid());
                    }
                    payload
                        .field_opt(parameters, "value")
                        .and_then(|v| v.as_u16())
                        .ok_or_else(invalid)?
                };
                total = total.checked_add(amount).ok_or_else(invalid)?;
            }
            return Ok(total);
        }
        Err(invalid())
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
    super::pack_symbol(pack, namespace, name).ok_or(HuntError::MissingSymbol(name))
}
