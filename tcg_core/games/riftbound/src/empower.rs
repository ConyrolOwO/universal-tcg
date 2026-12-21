//! Single Empower status for live Riftbound board objects.

use std::fmt;

use tcg_core::{
    CardDefId, EntityRef, KeywordBitset, SeatId, WorldError, WorldState, ZoneId,
    play::{PaymentContext, PlayError},
};
use tcg_pack::ArchivedGamePack;

use super::{has_type, pack_symbol};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EmpowerRules {
    counter: u32,
    marker: u8,
    board: [u32; 2],
    legend_zone: u32,
    board_types: [u32; 2],
    legend_type: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EmpowerChange {
    pub actor: SeatId,
    pub object: EntityRef,
    pub empowered: bool,
}

#[derive(Debug)]
pub enum EmpowerError {
    MissingSymbol(&'static str),
    InvalidMarker(u32),
    MissingDefinition(CardDefId),
    InvalidAmount(i32),
    World(WorldError),
    Payment(PlayError),
}

impl fmt::Display for EmpowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing Riftbound symbol {name}"),
            Self::InvalidMarker(id) => write!(f, "Empowered mark {id} exceeds the keyword bitset"),
            Self::MissingDefinition(id) => write!(f, "missing card definition {}", id.0),
            Self::InvalidAmount(amount) => write!(f, "invalid Empower change of {amount}"),
            Self::World(error) => error.fmt(f),
            Self::Payment(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for EmpowerError {}

impl EmpowerRules {
    pub fn from_pack(pack: &ArchivedGamePack) -> Result<Self, EmpowerError> {
        let symbol = |namespace, name| {
            pack_symbol(pack, namespace, name).ok_or(EmpowerError::MissingSymbol(name))
        };
        let marker = symbol("keyword", "Empowered")?;
        if marker >= 128 {
            return Err(EmpowerError::InvalidMarker(marker));
        }
        Ok(Self {
            counter: symbol("counter", "empowered")?,
            marker: marker as u8,
            board: [symbol("zone", "base")?, symbol("zone", "battlefield")?],
            legend_zone: symbol("zone", "legend")?,
            board_types: [symbol("card_type", "unit")?, symbol("card_type", "gear")?],
            legend_type: symbol("card_type", "legend")?,
        })
    }

    /// Return the status for this counter only, using zero for live objects
    /// outside an eligible zone and no value for a stale reference.
    pub fn counter(
        self,
        pack: &ArchivedGamePack,
        world: &WorldState,
        target: EntityRef,
        symbol: u32,
    ) -> Result<Option<i32>, EmpowerError> {
        if symbol != self.counter || world.resolve_entity(target).is_none() {
            return Ok(None);
        }
        let empowered = self
            .board_keywords(pack, world, target)?
            .is_some_and(|keywords| keywords.contains(self.marker));
        Ok(Some(i32::from(empowered)))
    }

    /// Apply a single status transition. The host dispatches triggers from the
    /// returned receipt once the enclosing intent commits.
    pub fn change(
        self,
        pack: &ArchivedGamePack,
        world: &mut WorldState,
        actor: SeatId,
        target: EntityRef,
        amount: i32,
    ) -> Result<Option<EmpowerChange>, EmpowerError> {
        let empowered = match amount {
            -1 => false,
            0 => return Ok(None),
            1 => true,
            _ => return Err(EmpowerError::InvalidAmount(amount)),
        };
        let Some(keywords) = self.updated_keywords(pack, world, actor, target, empowered)? else {
            return Ok(None);
        };
        world
            .set_keywords(target.entity, keywords)
            .map_err(EmpowerError::World)?;
        Ok(Some(EmpowerChange {
            actor,
            object: target,
            empowered,
        }))
    }

    /// Pay for Disempower inside the ordinary cost trial. A successful quote
    /// restores the status, and a failed later payment does the same.
    pub fn pay_disempower(
        self,
        pack: &ArchivedGamePack,
        payment: &mut PaymentContext<'_>,
        actor: SeatId,
        target: EntityRef,
    ) -> Result<Option<EmpowerChange>, EmpowerError> {
        let Some(keywords) = self.updated_keywords(pack, payment.world(), actor, target, false)?
        else {
            return Ok(None);
        };
        payment
            .set_keywords(target, keywords)
            .map_err(EmpowerError::Payment)?;
        Ok(Some(EmpowerChange {
            actor,
            object: target,
            empowered: false,
        }))
    }

    /// Clear the status silently after a committed move off the Board.
    /// The caller runs this before publishing the move, under its savepoint.
    pub fn clear_after_move(
        self,
        pack: &ArchivedGamePack,
        world: &mut WorldState,
        target: EntityRef,
        from: ZoneId,
    ) -> Result<bool, EmpowerError> {
        let source = world
            .zone(from)
            .ok_or(EmpowerError::World(WorldError::NoZone(from)))?;
        let kind = u32::from(source.kind);
        let Some(entity) = world.resolve_entity(target) else {
            return Ok(false);
        };
        if !(self.board.contains(&kind) || kind == self.legend_zone)
            || !entity.keywords.contains(self.marker)
            || self.board_keywords(pack, world, target)?.is_some()
        {
            return Ok(false);
        }
        let keywords = entity
            .keywords
            .with(self.marker, false)
            .expect("checked keyword id");
        world
            .set_keywords(target.entity, keywords)
            .map_err(EmpowerError::World)?;
        Ok(true)
    }

    fn updated_keywords(
        self,
        pack: &ArchivedGamePack,
        world: &WorldState,
        actor: SeatId,
        target: EntityRef,
        empowered: bool,
    ) -> Result<Option<KeywordBitset>, EmpowerError> {
        if actor.index() >= world.seat_count() {
            return Err(EmpowerError::World(WorldError::SeatUnavailable(actor)));
        }
        let Some(keywords) = self.board_keywords(pack, world, target)? else {
            return Ok(None);
        };
        Ok((keywords.contains(self.marker) != empowered).then(|| {
            keywords
                .with(self.marker, empowered)
                .expect("checked keyword id")
        }))
    }

    fn board_keywords(
        self,
        pack: &ArchivedGamePack,
        world: &WorldState,
        target: EntityRef,
    ) -> Result<Option<KeywordBitset>, EmpowerError> {
        let Some(entity) = world.resolve_entity(target) else {
            return Ok(None);
        };
        let Some(zone) = world
            .locate(target.entity)
            .and_then(|location| world.zone(location.zone))
        else {
            return Ok(None);
        };
        let kind = u32::from(zone.kind);
        if !self.board.contains(&kind) && kind != self.legend_zone {
            return Ok(None);
        }
        let card = pack
            .cards
            .get(entity.definition.0 as usize)
            .ok_or(EmpowerError::MissingDefinition(entity.definition))?;
        let eligible = if kind == self.legend_zone {
            zone.owner.is_some() && has_type(card, self.legend_type)
        } else {
            self.board_types.iter().any(|&id| has_type(card, id))
        };
        Ok(eligible.then_some(entity.keywords))
    }
}
