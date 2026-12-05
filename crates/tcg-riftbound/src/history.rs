//! Current-turn facts used by Riftbound play prices.

use std::fmt;

use tcg_core::{CardDefId, EntityState, SeatId, WorldState, ZoneId};
use tcg_ir::{
    ArchivedGamePack,
    play_spec::{
        EvaluatedDiscount,
        completed_play::{CompletedPlay, CompletedPlayKind},
    },
};
use tcg_pack::game_pack::ArchivedCardDef;

use super::{pack_symbol, scoring::UnitScoringKind};

/// Pre-move state for a committed zone change, available even for tokens which
/// cease to exist after reaching the destination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MovedUnitCandidate {
    pub before: EntityState,
    pub from: ZoneId,
    pub to: ZoneId,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TurnHistory {
    counts: [[i32; 4]; SeatId::MAX_SEATS as usize],
    metrics: [u32; 4],
    seat_count: u8,
    base: u32,
    battlefield: u32,
    trash: u32,
    unit: u32,
    gear: u32,
    spell: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HistoryError {
    MissingSymbol(&'static str),
    MissingDefinition(CardDefId),
    MissingZone(ZoneId),
    InvalidSeatCount(u8),
    InvalidSeat(SeatId),
}

impl fmt::Display for HistoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing Riftbound symbol {name}"),
            Self::MissingDefinition(id) => write!(f, "missing card definition {}", id.0),
            Self::MissingZone(id) => write!(f, "missing zone {}", id.0),
            Self::InvalidSeatCount(count) => write!(f, "invalid seat count {count}"),
            Self::InvalidSeat(seat) => write!(f, "invalid seat {}", seat.index()),
        }
    }
}

impl std::error::Error for HistoryError {}

const PLAYED_TYPE_ENTRIES: usize = 0;
const CONQUERED_BATTLEFIELDS: usize = 1;
const PLAYED_TO_BATTLEFIELD: usize = 2;
const OPPOSING_UNITS_TO_TRASH: usize = 3;

impl TurnHistory {
    pub fn from_pack(pack: &ArchivedGamePack, seat_count: u8) -> Result<Self, HistoryError> {
        if !(1..=SeatId::MAX_SEATS).contains(&seat_count) {
            return Err(HistoryError::InvalidSeatCount(seat_count));
        }
        let symbol = |namespace, name| {
            pack_symbol(pack, namespace, name).ok_or(HistoryError::MissingSymbol(name))
        };
        Ok(Self {
            counts: [[0; 4]; SeatId::MAX_SEATS as usize],
            metrics: [
                symbol("metric", "turn_played_card_type_entries")?,
                symbol("metric", "turn_conquered_battlefields")?,
                symbol("metric", "turn_played_to_battlefield")?,
                symbol("metric", "turn_opposing_units_to_trash")?,
            ],
            seat_count,
            base: symbol("zone", "base")?,
            battlefield: symbol("zone", "battlefield")?,
            trash: symbol("zone", "trash")?,
            unit: symbol("card_type", "unit")?,
            gear: symbol("card_type", "gear")?,
            spell: symbol("card_type", "spell")?,
        })
    }

    /// Reset the shared turn window when the game begins its next turn.
    pub fn start_turn(&mut self) {
        self.counts.fill([0; 4]);
    }

    pub fn player_metric(&self, player: SeatId, metric: u32) -> Option<i32> {
        let index = self.metrics.iter().position(|&known| known == metric)?;
        let seat = self.seat_index(player).ok()?;
        Some(self.counts[seat][index])
    }

    /// Record a regular card once its play and payment finalize, ahead of
    /// responses. Record a token only after its queued placement completes.
    pub fn record_play(
        &mut self,
        pack: &ArchivedGamePack,
        world: &WorldState,
        played: &CompletedPlay<'_>,
        declared_destination: Option<ZoneId>,
    ) -> Result<(), HistoryError> {
        let actor = self.seat_index(played.actor)?;
        let card = card(pack, played.definition)?;
        let [unit, gear, spell] =
            [self.unit, self.gear, self.spell].map(|kind| has_type(card, kind));
        let played_to_battlefield = if let Some(destination) = declared_destination {
            let zone = world
                .zone(destination)
                .ok_or(HistoryError::MissingZone(destination))?;
            (unit || gear) && u32::from(zone.kind) == self.battlefield
        } else {
            false
        };

        let counts = &mut self.counts[actor];
        if matches!(played.kind, CompletedPlayKind::Card { .. }) {
            let entries = i32::from(unit) + i32::from(gear) + i32::from(spell);
            counts[PLAYED_TYPE_ENTRIES] = counts[PLAYED_TYPE_ENTRIES].saturating_add(entries);
        }
        if played_to_battlefield {
            counts[PLAYED_TO_BATTLEFIELD] = counts[PLAYED_TO_BATTLEFIELD].saturating_add(1);
        }
        Ok(())
    }

    /// Feed the adjudicated battlefield score event once per site. A draw
    /// replacing the point can still emit this event.
    pub fn record_score(
        &mut self,
        actor: SeatId,
        kind: UnitScoringKind,
    ) -> Result<(), HistoryError> {
        let seat = self.seat_index(actor)?;
        if kind == UnitScoringKind::Conquer {
            let count = &mut self.counts[seat][CONQUERED_BATTLEFIELDS];
            *count = count.saturating_add(1);
        }
        Ok(())
    }

    pub fn record_move(
        &mut self,
        pack: &ArchivedGamePack,
        world: &WorldState,
        moved: MovedUnitCandidate,
    ) -> Result<(), HistoryError> {
        let controller = self.seat_index(moved.before.controller)?;
        let source = world
            .zone(moved.from)
            .ok_or(HistoryError::MissingZone(moved.from))?;
        let target = world
            .zone(moved.to)
            .ok_or(HistoryError::MissingZone(moved.to))?;
        let left_board = [self.base, self.battlefield].contains(&u32::from(source.kind));
        if !left_board
            || u32::from(target.kind) != self.trash
            || target.owner != Some(moved.before.owner)
            || !has_type(card(pack, moved.before.definition)?, self.unit)
        {
            return Ok(());
        }

        for (seat, counts) in self.counts[..usize::from(self.seat_count)]
            .iter_mut()
            .enumerate()
        {
            if seat != controller {
                let count = &mut counts[OPPOSING_UNITS_TO_TRASH];
                *count = count.saturating_add(1);
            }
        }
        Ok(())
    }

    fn seat_index(&self, seat: SeatId) -> Result<usize, HistoryError> {
        if seat.index() >= self.seat_count {
            return Err(HistoryError::InvalidSeat(seat));
        }
        Ok(usize::from(seat.index()))
    }
}

/// For one resource, apply the legal ordering with the lowest price after
/// increases. A higher-floor reduction can only retain or gain room by moving
/// earlier. The lower-floor reduction then uses whatever room remains.
pub fn apply_play_discounts(base_with_increases: u32, discounts: &mut [EvaluatedDiscount]) -> u32 {
    discounts.sort_unstable_by_key(|discount| std::cmp::Reverse(discount.floor));
    discounts
        .iter()
        .fold(base_with_increases, |price, discount| discount.apply(price))
}

fn card(pack: &ArchivedGamePack, definition: CardDefId) -> Result<&ArchivedCardDef, HistoryError> {
    pack.cards
        .get(definition.0 as usize)
        .ok_or(HistoryError::MissingDefinition(definition))
}

fn has_type(card: &ArchivedCardDef, card_type: u32) -> bool {
    card.card_type_mask
        .get((card_type / 64) as usize)
        .is_some_and(|word| word.to_native() & (1 << (card_type % 64)) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacked_discounts_choose_the_lowest_price_and_preserve_existing_lower_values() {
        let unrestricted = EvaluatedDiscount {
            amount: 1,
            floor: 0,
        };
        let minimum_one = EvaluatedDiscount {
            amount: 5,
            floor: 1,
        };
        let minimum_four = EvaluatedDiscount {
            amount: 3,
            floor: 4,
        };

        assert_eq!(minimum_one.apply(0), 0);
        assert_eq!(minimum_one.apply(6), 1);
        assert_eq!(apply_play_discounts(6, &mut [unrestricted, minimum_one]), 0);
        assert_eq!(apply_play_discounts(8, &mut [minimum_one, minimum_four]), 1);

        let orders = [
            [unrestricted, minimum_one, minimum_four],
            [unrestricted, minimum_four, minimum_one],
            [minimum_one, unrestricted, minimum_four],
            [minimum_one, minimum_four, unrestricted],
            [minimum_four, unrestricted, minimum_one],
            [minimum_four, minimum_one, unrestricted],
        ];
        for base in 0..=12 {
            let expected = orders
                .iter()
                .map(|order| {
                    order
                        .iter()
                        .fold(base, |price, discount| discount.apply(price))
                })
                .min();
            let mut discounts = orders[0];
            assert_eq!(Some(apply_play_discounts(base, &mut discounts)), expected);
        }
    }
}
