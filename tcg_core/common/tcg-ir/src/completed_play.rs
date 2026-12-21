//! Predicates evaluated against a successful play's immutable receipt.

use std::num::NonZeroU16;

use tcg_core::{
    EntityRef, SeatId, WorldState, ZoneId,
    play::{PaymentReceipt, ResourceId},
};
use tcg_pack::{ArchivedGamePack, CardDefId, game_pack::ArchivedBaseStatValue};

use super::{PlaySpecError, Reader, SymbolRef, TextRef, invalid, unique, unsigned};
use crate::ArchivedCellValue;

#[derive(Clone, Copy, Debug)]
pub struct CompletedPlay<'a> {
    pub actor: SeatId,
    pub object: EntityRef,
    pub definition: CardDefId,
    pub kind: CompletedPlayKind<'a>,
}

#[derive(Clone, Copy, Debug)]
pub enum CompletedPlayKind<'a> {
    /// The ordinal counts the player's completed card plays in the current turn.
    Card {
        ordinal: NonZeroU16,
        payment: &'a PaymentReceipt,
    },
    /// A successful token play participates in type filters and carries no card ordinal.
    Token,
}

/// Placement and turn facts captured for the completed play.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReceiptPlacement {
    pub origin: ZoneId,
    pub turn_player: SeatId,
}

/// Game-defined boolean facts captured when play payment commits.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PlayFacts(u64);

impl PlayFacts {
    pub const fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u64 {
        self.0
    }

    pub fn with(self, fact: u32) -> Option<Self> {
        Some(Self(self.0 | 1u64.checked_shl(fact)?))
    }

    pub fn contains(self, fact: u32) -> bool {
        1u64.checked_shl(fact)
            .is_some_and(|mask| self.0 & mask != 0)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PlayTurnRelation {
    Own,
    Other,
}

#[derive(Debug, Clone)]
pub struct CompletedPlayFilterRef<'a> {
    pub card_type: Option<SymbolRef<'a>>,
    pub card_only: bool,
    pub exclude_source: bool,
    pub minimum_printed: Vec<PrintedThresholdRef<'a>>,
    pub minimum_paid: Vec<PaidResourceThresholdRef<'a>>,
    pub ordinal: Option<NonZeroU16>,
    pub origin_zone: Option<SymbolRef<'a>>,
    pub excluded_origin_zone: Option<SymbolRef<'a>>,
    pub turn_player: Option<PlayTurnRelation>,
    pub paid_components: Vec<TextRef<'a>>,
    pub required_facts: Vec<SymbolRef<'a>>,
}

#[derive(Debug, Clone)]
pub struct PrintedThresholdRef<'a> {
    pub stat: SymbolRef<'a>,
    pub minimum: u32,
}

#[derive(Debug, Clone)]
pub struct PaidResourceThresholdRef<'a> {
    pub resource: SymbolRef<'a>,
    pub minimum: u32,
}

impl CompletedPlayFilterRef<'_> {
    /// Evaluate receipt fields without relying on the played object's current zone.
    /// The caller uses the enclosing event filter for actor and source-zone checks.
    pub fn matches(
        &self,
        pack: &ArchivedGamePack,
        world: &WorldState,
        source: EntityRef,
        played: &CompletedPlay<'_>,
    ) -> Result<bool, PlaySpecError> {
        self.matches_with_facts(pack, world, source, played, None, PlayFacts::default())
    }

    pub fn matches_with_receipt(
        &self,
        pack: &ArchivedGamePack,
        world: &WorldState,
        source: EntityRef,
        played: &CompletedPlay<'_>,
        placement: ReceiptPlacement,
    ) -> Result<bool, PlaySpecError> {
        self.matches_with_facts(
            pack,
            world,
            source,
            played,
            Some(placement),
            PlayFacts::default(),
        )
    }

    pub fn matches_with_facts(
        &self,
        pack: &ArchivedGamePack,
        world: &WorldState,
        source: EntityRef,
        played: &CompletedPlay<'_>,
        placement: Option<ReceiptPlacement>,
        facts: PlayFacts,
    ) -> Result<bool, PlaySpecError> {
        if !self
            .required_facts
            .iter()
            .all(|fact| facts.contains(fact.id))
        {
            return Ok(false);
        }
        let card = pack
            .cards
            .get(played.definition.0 as usize)
            .ok_or(PlaySpecError::UnknownCard(played.definition))?;
        if self.exclude_source && world.same_object(source, played.object) {
            return Ok(false);
        }
        let origin_kind = placement
            .and_then(|placement| world.zone(placement.origin))
            .map(|origin| u32::from(origin.kind));
        if self
            .origin_zone
            .is_some_and(|expected| origin_kind != Some(expected.id))
            || self
                .excluded_origin_zone
                .is_some_and(|excluded| origin_kind.is_none_or(|kind| kind == excluded.id))
            || self.turn_player.is_some_and(|relation| {
                placement.is_none_or(|placement| {
                    (played.actor == placement.turn_player) != (relation == PlayTurnRelation::Own)
                })
            })
        {
            return Ok(false);
        }
        if let Some(kind) = self.card_type
            && !card
                .card_type_mask
                .get(kind.id as usize / 64)
                .is_some_and(|word| word.to_native() & (1 << (kind.id % 64)) != 0)
        {
            return Ok(false);
        }
        let CompletedPlayKind::Card { ordinal, payment } = played.kind else {
            return Ok(!self.card_only
                && self.ordinal.is_none()
                && self.minimum_printed.is_empty()
                && self.minimum_paid.is_empty()
                && self.paid_components.is_empty());
        };
        if self.ordinal.is_some_and(|expected| expected != ordinal) {
            return Ok(false);
        }
        if !self
            .paid_components
            .iter()
            .all(|component| payment.paid_component(component.index))
        {
            return Ok(false);
        }
        let printed = self.minimum_printed.iter().all(|threshold| {
            card.base_stats
                .iter()
                .find(|stat| stat.stat_id.to_native() == threshold.stat.id)
                .is_some_and(|stat| {
                    let minimum = threshold.minimum;
                    match &stat.value {
                        ArchivedBaseStatValue::Int(value) => {
                            value.to_native() >= i64::from(minimum)
                        }
                        ArchivedBaseStatValue::Unsigned(value) => {
                            value.to_native() >= u64::from(minimum)
                        }
                        _ => false,
                    }
                })
        });
        if !printed {
            return Ok(false);
        }
        for threshold in &self.minimum_paid {
            let resource = resource_id(threshold.resource)?;
            if payment.spent_amount(played.actor, resource) < threshold.minimum {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

impl<'a> Reader<'a> {
    pub(super) fn completed_play(
        self,
        value: &ArchivedCellValue,
    ) -> Result<CompletedPlayFilterRef<'a>, PlaySpecError> {
        let fields = self
            .node(value, "completed_play")?
            .expect_tag("completed_play")?
            .shape(&[
                "card_type",
                "card_only",
                "exclude_source",
                "minimum_printed",
                "minimum_paid",
                "ordinal",
                "origin_zone",
                "excluded_origin_zone",
                "turn_player",
                "paid_components",
                "required_facts",
            ])?;
        let ordinal = fields.optional("ordinal", |value| {
            NonZeroU16::new(unsigned(value, "ordinal")?).ok_or_else(|| invalid("ordinal"))
        })?;
        let turn_player = fields.optional_extension("turn_player", |value| {
            match self.text(value, "turn_player")?.value {
                "own" => Ok(PlayTurnRelation::Own),
                "other" => Ok(PlayTurnRelation::Other),
                _ => Err(invalid("turn_player")),
            }
        })?;
        let paid_components = match fields.value("paid_components") {
            Ok(_) => fields.list("paid_components", |value| {
                self.text(value, "paid_components")
            })?,
            Err(PlaySpecError::MissingField(_)) => Vec::new(),
            Err(error) => return Err(error),
        };
        unique(paid_components.iter().copied(), "paid_components")?;
        let required_facts = match fields.value("required_facts") {
            Ok(_) => fields.list("required_facts", |value| {
                let fact = self.symbol(value, "play_fact")?;
                (fact.id < u64::BITS)
                    .then_some(fact)
                    .ok_or_else(|| invalid("required_facts"))
            })?,
            Err(PlaySpecError::MissingField(_)) => Vec::new(),
            Err(error) => return Err(error),
        };
        let unique_fact_ids: std::collections::BTreeSet<_> =
            required_facts.iter().map(|fact| fact.id).collect();
        if unique_fact_ids.len() != required_facts.len() {
            return Err(invalid("required_facts"));
        }
        Ok(CompletedPlayFilterRef {
            card_type: fields.optional("card_type", |value| self.symbol(value, "card_type"))?,
            card_only: fields.boolean("card_only")?,
            exclude_source: fields.boolean("exclude_source")?,
            minimum_printed: fields.list("minimum_printed", |value| {
                let threshold = self
                    .node(value, "minimum_printed")?
                    .expect_tag("minimum_printed")?
                    .shape(&["stat", "minimum"])?;
                Ok(PrintedThresholdRef {
                    stat: threshold.symbol("stat", "stat")?,
                    minimum: minimum(threshold.value("minimum")?)?,
                })
            })?,
            minimum_paid: fields.list("minimum_paid", |value| {
                let threshold = self
                    .node(value, "minimum_paid")?
                    .expect_tag("minimum_paid")?
                    .shape(&["resource", "minimum"])?;
                let resource = threshold.symbol("resource", "resource")?;
                resource_id(resource)?;
                Ok(PaidResourceThresholdRef {
                    resource,
                    minimum: minimum(threshold.value("minimum")?)?,
                })
            })?,
            ordinal,
            origin_zone: fields
                .optional_extension("origin_zone", |value| self.symbol(value, "zone"))?,
            excluded_origin_zone: fields
                .optional_extension("excluded_origin_zone", |value| self.symbol(value, "zone"))?,
            turn_player,
            paid_components,
            required_facts,
        })
    }
}

fn minimum(value: &ArchivedCellValue) -> Result<u32, PlaySpecError> {
    let ArchivedCellValue::Unsigned(value) = value else {
        return Err(invalid("minimum"));
    };
    u32::try_from(value.to_native()).map_err(|_| invalid("minimum"))
}

fn resource_id(resource: SymbolRef<'_>) -> Result<ResourceId, PlaySpecError> {
    u8::try_from(resource.id)
        .map(ResourceId)
        .map_err(|_| invalid("resource"))
}
