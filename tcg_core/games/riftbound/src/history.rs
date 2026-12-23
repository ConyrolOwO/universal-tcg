//! Current-turn facts used by Riftbound play prices.

use std::fmt;

use tcg_core::{CardDefId, EntityRef, EntityState, SeatId, WorldState, ZoneId};
use tcg_ir::{
    ArchivedGamePack,
    play_spec::{
        EvaluatedDiscount,
        completed_play::{CompletedPlay, CompletedPlayKind, PlayFacts},
    },
};
use tcg_pack::game_pack::ArchivedCardDef;

use super::{has_type, pack_symbol, scoring::UnitScoringKind};
use crate::points::ScoreTrack;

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
    counts: [[i32; METRIC_COUNT]; SeatId::MAX_SEATS as usize],
    metrics: [Option<u32>; METRIC_COUNT],
    started_metric: Option<u32>,
    points_metric: Option<u32>,
    victory_gap_metric: Option<u32>,
    own_victory_gap_metric: Option<u32>,
    turns_started: [u32; 2],
    active_player: Option<SeatId>,
    scores: Option<ScoreTrack>,
    physical_plays: [PhysicalPlays; SeatId::MAX_SEATS as usize],
    permanent_sites: Vec<(SeatId, EntityRef)>,
    moved_units: Vec<EntityRef>,
    physical_play_symbols: Option<PhysicalPlaySymbols>,
    seat_count: u8,
    base: u32,
    battlefield: u32,
    trash: u32,
    unit: u32,
    gear: u32,
    spell: u32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum PhysicalPlays {
    #[default]
    None,
    One(EntityRef),
    Several,
}

impl PhysicalPlays {
    fn has_other(self, world: &WorldState, excluded: EntityRef) -> bool {
        match self {
            Self::None => false,
            Self::Several => true,
            Self::One(prior) => {
                let same = prior == excluded
                    || world.bind_entity(excluded.entity).is_some_and(|current| {
                        world.same_object(current, excluded) && world.same_object(current, prior)
                    });
                !same
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PhysicalPlaySymbols {
    history: u32,
    another_play_fact: PlayFacts,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HistoryError {
    MissingSymbol(&'static str),
    InvalidReceiptFact(u32),
    MissingDefinition(CardDefId),
    MissingZone(ZoneId),
    InvalidSeatCount(u8),
    InvalidSeat(SeatId),
}

impl fmt::Display for HistoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingSymbol(name) => write!(f, "missing Riftbound symbol {name}"),
            Self::InvalidReceiptFact(id) => write!(f, "invalid play receipt fact {id}"),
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
const HOLD_POINTS: usize = 4;
const FINALIZED_NON_TOKEN_SPELLS: usize = 5;
const FINALIZED_NON_TOKEN_GEARS: usize = 6;
const PLAYED_EQUIPMENT: usize = 7;
const FRIENDLY_DEATHS: usize = PLAYED_EQUIPMENT + 1;
const ENEMY_SPELL_UNIT_TARGETS: usize = FRIENDLY_DEATHS + 1;
const BEGINNING_UNIT_DEATHS: usize = ENEMY_SPELL_UNIT_TARGETS + 1;
const UNIT_DEATHS: usize = BEGINNING_UNIT_DEATHS + 1;
const FINALIZED_NON_TOKEN_UNITS: usize = UNIT_DEATHS + 1;
const EXPERIENCE_GAINED: usize = FINALIZED_NON_TOKEN_UNITS + 1;
const ENEMY_UNITS_CHOSEN: usize = EXPERIENCE_GAINED + 1;
const FRIENDLY_UNIT_DEATHS: usize = ENEMY_UNITS_CHOSEN + 1;
const CARDS_DISCARDED: usize = FRIENDLY_UNIT_DEATHS + 1;
const METRIC_COUNT: usize = CARDS_DISCARDED + 1;

#[derive(Clone, Copy)]
pub(crate) struct TurnHistoryTemplate {
    metrics: [Option<u32>; METRIC_COUNT],
    started_metric: Option<u32>,
    points_metric: Option<u32>,
    victory_gap_metric: Option<u32>,
    own_victory_gap_metric: Option<u32>,
    physical_play_symbols: Option<PhysicalPlaySymbols>,
    base: u32,
    battlefield: u32,
    trash: u32,
    unit: u32,
    gear: u32,
    spell: u32,
}

impl TurnHistoryTemplate {
    pub(crate) fn from_pack(pack: &ArchivedGamePack) -> Result<Self, HistoryError> {
        let symbol = |namespace, name| {
            pack_symbol(pack, namespace, name).ok_or(HistoryError::MissingSymbol(name))
        };
        let history = pack_symbol(pack, "history", "turn_finalized_physical_plays");
        let fact = pack_symbol(pack, "play_fact", "another_card_played_this_turn");
        let physical_play_symbols = match (history, fact) {
            (None, None) => None,
            (Some(history), Some(id)) => Some(PhysicalPlaySymbols {
                history,
                another_play_fact: PlayFacts::default()
                    .with(id)
                    .ok_or(HistoryError::InvalidReceiptFact(id))?,
            }),
            (None, _) => return Err(HistoryError::MissingSymbol("turn_finalized_physical_plays")),
            (_, None) => return Err(HistoryError::MissingSymbol("another_card_played_this_turn")),
        };
        Ok(Self {
            metrics: [
                Some(symbol("metric", "turn_played_card_type_entries")?),
                Some(symbol("metric", "turn_conquered_battlefields")?),
                Some(symbol("metric", "turn_played_to_battlefield")?),
                Some(symbol("metric", "turn_opposing_units_to_trash")?),
                pack_symbol(pack, "metric", "turn_hold_points"),
                pack_symbol(pack, "metric", "turn_finalized_non_token_spells"),
                pack_symbol(pack, "metric", "turn_finalized_non_token_gears"),
                pack_symbol(pack, "metric", "turn_played_equipment"),
                pack_symbol(pack, "metric", "turn_friendly_deaths"),
                pack_symbol(pack, "metric", "turn_enemy_spell_unit_targets"),
                pack_symbol(pack, "metric", "turn_friendly_unit_deaths_beginning"),
                pack_symbol(pack, "metric", "turn_unit_deaths"),
                pack_symbol(pack, "metric", "turn_finalized_non_token_units"),
                pack_symbol(pack, "metric", "turn_gained_experience"),
                pack_symbol(pack, "metric", "turn_enemy_unit_targets"),
                pack_symbol(pack, "metric", "turn_friendly_unit_deaths"),
                pack_symbol(pack, "metric", "turn_cards_discarded"),
            ],
            started_metric: pack_symbol(pack, "metric", "turns_started"),
            points_metric: pack_symbol(pack, "metric", "points"),
            victory_gap_metric: pack_symbol(pack, "metric", "nearest_opponent_victory_gap"),
            own_victory_gap_metric: pack_symbol(pack, "metric", "victory_gap"),
            physical_play_symbols,
            base: symbol("zone", "base")?,
            battlefield: symbol("zone", "battlefield")?,
            trash: symbol("zone", "trash")?,
            unit: symbol("card_type", "unit")?,
            gear: symbol("card_type", "gear")?,
            spell: symbol("card_type", "spell")?,
        })
    }
}

impl TurnHistory {
    pub(crate) fn from_template(
        template: &TurnHistoryTemplate,
        seat_count: u8,
    ) -> Result<Self, HistoryError> {
        if !(1..=SeatId::MAX_SEATS).contains(&seat_count) {
            return Err(HistoryError::InvalidSeatCount(seat_count));
        }
        Ok(Self {
            counts: [[0; METRIC_COUNT]; SeatId::MAX_SEATS as usize],
            metrics: template.metrics,
            started_metric: template.started_metric,
            points_metric: template.points_metric,
            victory_gap_metric: template.victory_gap_metric,
            own_victory_gap_metric: template.own_victory_gap_metric,
            turns_started: [0; 2],
            active_player: None,
            scores: None,
            physical_plays: [PhysicalPlays::None; SeatId::MAX_SEATS as usize],
            permanent_sites: Vec::new(),
            moved_units: Vec::new(),
            physical_play_symbols: template.physical_play_symbols,
            seat_count,
            base: template.base,
            battlefield: template.battlefield,
            trash: template.trash,
            unit: template.unit,
            gear: template.gear,
            spell: template.spell,
        })
    }

    pub fn from_pack(pack: &ArchivedGamePack, seat_count: u8) -> Result<Self, HistoryError> {
        if !(1..=SeatId::MAX_SEATS).contains(&seat_count) {
            return Err(HistoryError::InvalidSeatCount(seat_count));
        }
        let template = TurnHistoryTemplate::from_pack(pack)?;
        Self::from_template(&template, seat_count)
    }

    pub(crate) fn with_match(
        mut self,
        scores: ScoreTrack,
        turns_started: [u32; 2],
        active_player: SeatId,
    ) -> Self {
        self.scores = Some(scores);
        self.turns_started = turns_started;
        self.active_player = Some(active_player);
        self
    }

    pub(crate) const fn active_player(&self) -> Option<SeatId> {
        self.active_player
    }

    pub(crate) fn set_active_player(&mut self, seat: SeatId) {
        self.active_player = Some(seat);
    }

    pub(crate) const fn scores(&self) -> &ScoreTrack {
        self.scores.as_ref().expect("match history is initialized")
    }

    pub(crate) fn scores_mut(&mut self) -> &mut ScoreTrack {
        self.scores.as_mut().expect("match history is initialized")
    }

    pub(crate) const fn turns_started(&self) -> [u32; 2] {
        self.turns_started
    }

    pub(crate) fn set_turns_started(&mut self, seat: usize, started: u32) {
        self.turns_started[seat] = started;
    }

    /// Reset the shared turn window when the game begins its next turn.
    pub fn start_turn(&mut self) {
        self.counts.fill([0; METRIC_COUNT]);
        self.physical_plays.fill(PhysicalPlays::None);
        self.permanent_sites.clear();
        self.moved_units.clear();
    }

    pub(crate) fn has_moved_unit(&self, unit: EntityRef) -> bool {
        self.moved_units.contains(&unit)
    }

    pub(crate) fn record_unit_move(&mut self, unit: EntityRef) {
        self.moved_units.push(unit);
    }

    pub(crate) fn move_count(&self, unit: EntityRef) -> i32 {
        i32::try_from(
            self.moved_units
                .iter()
                .filter(|&&moved| moved == unit)
                .count(),
        )
        .unwrap_or(i32::MAX)
    }

    pub fn has_played_permanent_at(&self, actor: SeatId, source: EntityRef) -> bool {
        self.permanent_sites.contains(&(actor, source))
    }

    pub fn record_permanent_at(
        &mut self,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<(), HistoryError> {
        self.seat_index(actor)?;
        if !self.has_played_permanent_at(actor, source) {
            self.permanent_sites.push((actor, source));
        }
        Ok(())
    }

    pub fn player_metric(&self, player: SeatId, metric: u32) -> Option<i32> {
        let seat = self.seat_index(player).ok()?;
        if self.points_metric == Some(metric) {
            return i32::try_from(self.scores.as_ref()?.points(player).ok()?).ok();
        }
        if self.started_metric == Some(metric) {
            return self
                .turns_started
                .get(seat)
                .map(|&started| i32::try_from(started).unwrap_or(i32::MAX));
        }
        if self.own_victory_gap_metric == Some(metric) {
            let score = self.scores.as_ref()?.points(player).ok()?;
            return i32::try_from(self.scores.as_ref()?.victory_target().abs_diff(score)).ok();
        }
        if self.victory_gap_metric == Some(metric) {
            let scores = self.scores.as_ref()?;
            let gap = (0..self.seat_count)
                .filter_map(SeatId::new)
                .filter(|&other| other != player)
                .filter_map(|other| scores.points(other).ok())
                .map(|score| scores.victory_target().abs_diff(score))
                .min()?;
            return i32::try_from(gap).ok();
        }
        let index = self
            .metrics
            .iter()
            .position(|&known| known == Some(metric))?;
        Some(self.counts[seat][index])
    }

    pub fn has_player_history(
        &self,
        world: &WorldState,
        player: SeatId,
        history: u32,
        excluding: EntityRef,
    ) -> Option<bool> {
        self.physical_play_symbols
            .filter(|symbols| symbols.history == history)?;
        let seat = self.seat_index(player).ok()?;
        Some(self.physical_plays[seat].has_other(world, excluding))
    }

    /// Record a regular card once its play and payment finalize, ahead of
    /// responses. Record a token only after its queued placement completes.
    pub fn record_play(
        &mut self,
        pack: &ArchivedGamePack,
        world: &WorldState,
        played: &CompletedPlay<'_>,
        declared_destination: Option<ZoneId>,
    ) -> Result<PlayFacts, HistoryError> {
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
        let mut facts = PlayFacts::default();
        // Equip and Attach do not produce a play receipt. The tag is what
        // identifies an Equipment, even when its Equip ability is inactive.
        if self.metrics[PLAYED_EQUIPMENT].is_some()
            && crate::board_view::printed_list(pack, card, "tags")
                .is_some_and(|tags| tags.contains(&"Equipment"))
        {
            counts[PLAYED_EQUIPMENT] = counts[PLAYED_EQUIPMENT].saturating_add(1);
        }
        if matches!(played.kind, CompletedPlayKind::Card { .. }) {
            let entries = i32::from(unit) + i32::from(gear) + i32::from(spell);
            counts[PLAYED_TYPE_ENTRIES] = counts[PLAYED_TYPE_ENTRIES].saturating_add(entries);
            if unit {
                counts[FINALIZED_NON_TOKEN_UNITS] =
                    counts[FINALIZED_NON_TOKEN_UNITS].saturating_add(1);
            }
            if spell {
                counts[FINALIZED_NON_TOKEN_SPELLS] =
                    counts[FINALIZED_NON_TOKEN_SPELLS].saturating_add(1);
            }
            if gear {
                counts[FINALIZED_NON_TOKEN_GEARS] =
                    counts[FINALIZED_NON_TOKEN_GEARS].saturating_add(1);
            }
            if let Some(symbols) = self.physical_play_symbols
                && entries > 0
            {
                let physical = &mut self.physical_plays[actor];
                if physical.has_other(world, played.object) {
                    facts = symbols.another_play_fact;
                    *physical = PhysicalPlays::Several;
                } else if *physical == PhysicalPlays::None {
                    *physical = PhysicalPlays::One(played.object);
                }
            }
        }
        if played_to_battlefield {
            counts[PLAYED_TO_BATTLEFIELD] = counts[PLAYED_TO_BATTLEFIELD].saturating_add(1);
        }
        Ok(facts)
    }

    /// Record the amount of a committed Hold point event after prevention.
    pub fn record_hold_points(&mut self, actor: SeatId, amount: u32) -> Result<(), HistoryError> {
        let seat = self.seat_index(actor)?;
        let count = &mut self.counts[seat][HOLD_POINTS];
        *count = count.saturating_add(i32::try_from(amount).unwrap_or(i32::MAX));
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

    /// Only committed Unit/Gear deaths count, under the last controller.
    pub(crate) fn record_death(&mut self, controller: SeatId) -> Result<(), HistoryError> {
        let seat = self.seat_index(controller)?;
        let count = &mut self.counts[seat][FRIENDLY_DEATHS];
        *count = count.saturating_add(1);
        Ok(())
    }

    pub(crate) fn record_experience(
        &mut self,
        actor: SeatId,
        gained: i32,
    ) -> Result<(), HistoryError> {
        let seat = self.seat_index(actor)?;
        let count = &mut self.counts[seat][EXPERIENCE_GAINED];
        *count = count.saturating_add(gained);
        Ok(())
    }

    pub(crate) fn record_enemy_unit_choice(&mut self, actor: SeatId) -> Result<(), HistoryError> {
        let seat = self.seat_index(actor)?;
        let count = &mut self.counts[seat][ENEMY_UNITS_CHOSEN];
        *count = count.saturating_add(1);
        Ok(())
    }

    pub(crate) fn record_enemy_target(&mut self, actor: SeatId) -> Result<(), HistoryError> {
        let seat = self.seat_index(actor)?;
        let count = &mut self.counts[seat][ENEMY_SPELL_UNIT_TARGETS];
        *count = count.saturating_add(1);
        Ok(())
    }

    pub(crate) fn record_unit_death(
        &mut self,
        controller: SeatId,
        beginning: Option<SeatId>,
    ) -> Result<(), HistoryError> {
        let seat = self.seat_index(controller)?;
        self.counts[seat][FRIENDLY_UNIT_DEATHS] =
            self.counts[seat][FRIENDLY_UNIT_DEATHS].saturating_add(1);
        for counts in &mut self.counts[..usize::from(self.seat_count)] {
            counts[UNIT_DEATHS] = counts[UNIT_DEATHS].saturating_add(1);
        }
        if beginning == Some(controller) {
            let deaths = &mut self.counts[seat][BEGINNING_UNIT_DEATHS];
            *deaths = deaths.saturating_add(1);
        }
        Ok(())
    }

    pub(crate) fn record_discards(
        &mut self,
        actor: SeatId,
        discarded: usize,
    ) -> Result<(), HistoryError> {
        let seat = self.seat_index(actor)?;
        let count = &mut self.counts[seat][CARDS_DISCARDED];
        *count = count.saturating_add(i32::try_from(discarded).unwrap_or(i32::MAX));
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
