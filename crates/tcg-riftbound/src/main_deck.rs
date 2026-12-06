//! Main-deck actions share V136 Burn Out handling and an atomic RNG boundary.

use std::{fmt, num::NonZeroU32};

use tcg_core::{
    CardDefId, EntityRef, IncarnationChange, Location, SeatId, WorldError, WorldState, ZoneId,
    random::{RngError, RngSource, shuffle},
};
use tcg_ir::vm::VmIntent;

use crate::{
    points::{PointAward, PointOutcome, PointReason, ScoreError, ScoreTrack},
    setup::{SeatZone, Zones},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeckAction {
    Draw,
    Burn,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeckRequest {
    pub player: SeatId,
    pub action: DeckAction,
    pub count: u32,
    pub check_victory_after: bool,
    pub victory_threshold: NonZeroU32,
    pub prevent_burn_out_points: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeckResolution {
    pub check_victory_after: bool,
    pub victory_threshold: NonZeroU32,
    pub prevent_burn_out_points: bool,
}

/// Execute the archived discard-from-deck intent as a native Burn. The match
/// host still decides which score replacements and victory boundary apply.
pub fn burn_intent(
    world: &mut WorldState,
    scores: &mut ScoreTrack,
    rng: &mut (impl RngSource + Clone),
    zones: Zones,
    intent: &VmIntent,
    resolution: DeckResolution,
) -> Result<Option<DeckOutcome>, DeckActionError> {
    let VmIntent::DiscardDeckTop { player, count } = *intent else {
        return Ok(None);
    };
    take(
        world,
        scores,
        rng,
        zones,
        DeckRequest {
            player,
            action: DeckAction::Burn,
            count: count.get(),
            check_victory_after: resolution.check_victory_after,
            victory_threshold: resolution.victory_threshold,
            prevent_burn_out_points: resolution.prevent_burn_out_points,
        },
    )
    .map(Some)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeckCard {
    pub object: EntityRef,
    pub definition: CardDefId,
}

/// Ordered facts held by the match host. Call `visible_to` before projecting them.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DeckEvent {
    Taken {
        action: DeckAction,
        cards: Vec<DeckCard>,
    },
    Trashed(Vec<DeckCard>),
    Recycled(Vec<DeckCard>),
    Shuffled,
    BurnOut {
        recycled: u16,
    },
    Points(PointOutcome),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VisibleDeckEvent {
    Taken {
        action: DeckAction,
        count: u16,
        cards: Vec<CardDefId>,
    },
    Trashed(Vec<CardDefId>),
    Recycled(u16),
    Shuffled,
    BurnOut {
        recycled: u16,
    },
    Points(PointOutcome),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DeckOutcome {
    pub player: SeatId,
    pub count: u32,
    pub winner: Option<SeatId>,
    pub events: Vec<DeckEvent>,
}

impl DeckOutcome {
    pub fn visible_to(&self, viewer: SeatId) -> impl Iterator<Item = VisibleDeckEvent> + '_ {
        self.events.iter().map(move |event| match event {
            DeckEvent::Taken { action, cards } => VisibleDeckEvent::Taken {
                action: *action,
                count: cards.len() as u16,
                cards: if viewer == self.player || *action == DeckAction::Burn {
                    cards.iter().map(|card| card.definition).collect()
                } else {
                    Vec::new()
                },
            },
            DeckEvent::Trashed(cards) => {
                VisibleDeckEvent::Trashed(cards.iter().map(|card| card.definition).collect())
            }
            DeckEvent::Recycled(cards) => VisibleDeckEvent::Recycled(cards.len() as u16),
            DeckEvent::Shuffled => VisibleDeckEvent::Shuffled,
            DeckEvent::BurnOut { recycled } => VisibleDeckEvent::BurnOut {
                recycled: *recycled,
            },
            DeckEvent::Points(outcome) => VisibleDeckEvent::Points(*outcome),
        })
    }
}

#[derive(Debug)]
pub enum DeckActionError {
    InvalidSeat(SeatId),
    EmptyBurn,
    World(WorldError),
    Score(ScoreError),
    Random(RngError),
}

impl fmt::Display for DeckActionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSeat(seat) => write!(f, "invalid main-deck seat {}", seat.index()),
            Self::EmptyBurn => f.write_str("Burn requires a positive card count"),
            Self::World(error) => error.fmt(f),
            Self::Score(error) => error.fmt(f),
            Self::Random(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for DeckActionError {}

impl From<WorldError> for DeckActionError {
    fn from(error: WorldError) -> Self {
        Self::World(error)
    }
}

impl From<ScoreError> for DeckActionError {
    fn from(error: ScoreError) -> Self {
        Self::Score(error)
    }
}

impl From<RngError> for DeckActionError {
    fn from(error: RngError) -> Self {
        Self::Random(error)
    }
}

/// Take from the Main Deck, recycling Trash if needed. The first Burn Out's
/// point defers victory to the action's ending boundary. Every later Burn Out
/// ignores prevention and checks victory before trying to take again.
pub fn take(
    world: &mut WorldState,
    scores: &mut ScoreTrack,
    rng: &mut (impl RngSource + Clone),
    zones: Zones,
    request: DeckRequest,
) -> Result<DeckOutcome, DeckActionError> {
    if request.action == DeckAction::Burn && request.count == 0 {
        return Err(DeckActionError::EmptyBurn);
    }
    let owned = |role| {
        zones
            .owned(request.player, role)
            .ok_or(DeckActionError::InvalidSeat(request.player))
    };
    let [deck, trash, hand] = [
        owned(SeatZone::Deck)?,
        owned(SeatZone::Trash)?,
        owned(SeatZone::Hand)?,
    ];
    let opponent = SeatId::new(1 - request.player.index()).expect("validated 1v1 seat");
    let destination = match request.action {
        DeckAction::Draw => hand,
        DeckAction::Burn => trash,
    };
    let savepoint = world.begin()?;
    let mut next_scores = *scores;
    let mut next_rng = rng.clone();
    let apply = (|| {
        let mut outcome = DeckOutcome {
            player: request.player,
            count: 0,
            winner: None,
            events: Vec::new(),
        };
        let mut burned_out = false;
        while outcome.count < request.count {
            let remaining = request.count - outcome.count;
            let cards = move_top(world, deck, destination, remaining as usize)?;
            if !cards.is_empty() {
                outcome.count += cards.len() as u32;
                outcome.events.push(DeckEvent::Taken {
                    action: request.action,
                    cards,
                });
                continue;
            }
            let recycled = move_top(world, trash, deck, usize::MAX)?;
            if recycled.len() > 1 {
                let mut new_order = world
                    .members(deck)
                    .ok_or(WorldError::NoZone(deck))?
                    .to_vec();
                shuffle(&mut new_order, &mut next_rng)?;
                for (slot, entity) in new_order.into_iter().enumerate() {
                    world.move_entity(
                        entity,
                        Location {
                            zone: deck,
                            slot: slot as u16,
                        },
                        IncarnationChange::Preserve,
                    )?;
                }
                outcome.events.push(DeckEvent::Shuffled);
            }
            outcome.events.push(DeckEvent::BurnOut {
                recycled: recycled.len() as u16,
            });
            if !recycled.is_empty() {
                outcome.events.push(DeckEvent::Recycled(recycled));
            }
            let point = next_scores.gain_points(
                PointAward {
                    actor: opponent,
                    amount: 1,
                    reason: PointReason::BurnOut,
                    site: None,
                },
                request.prevent_burn_out_points,
                burned_out,
            )?;
            outcome.events.push(DeckEvent::Points(point));
            if burned_out {
                outcome.winner = next_scores.winner(request.victory_threshold);
                if outcome.winner.is_some() {
                    break;
                }
            }
            burned_out = true;
        }
        if request.check_victory_after && outcome.winner.is_none() {
            outcome.winner = next_scores.winner(request.victory_threshold);
        }
        Ok::<_, DeckActionError>(outcome)
    })();
    match apply {
        Ok(outcome) => {
            world.commit(savepoint)?;
            *scores = next_scores;
            *rng = next_rng;
            Ok(outcome)
        }
        Err(error) => {
            world.rollback(savepoint)?;
            Err(error)
        }
    }
}

fn move_top(
    world: &mut WorldState,
    from: ZoneId,
    to: ZoneId,
    count: usize,
) -> Result<Vec<DeckCard>, WorldError> {
    let members = world.members(from).ok_or(WorldError::NoZone(from))?;
    let selected = members[..count.min(members.len())].to_vec();
    let next_slot = world.members(to).ok_or(WorldError::NoZone(to))?.len();
    let mut cards = Vec::with_capacity(selected.len());
    for (offset, entity) in selected.into_iter().enumerate() {
        world.move_entity(
            entity,
            Location {
                zone: to,
                slot: (next_slot + offset) as u16,
            },
            IncarnationChange::Advance,
        )?;
        let object = world
            .bind_entity(entity)
            .ok_or(WorldError::NoEntity(entity))?;
        let definition = world
            .resolve_entity(object)
            .ok_or(WorldError::NoEntity(entity))?
            .definition;
        cards.push(DeckCard { object, definition });
    }
    Ok(cards)
}
