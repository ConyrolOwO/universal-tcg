use std::{fmt, num::NonZeroU16};

use tcg_core::{
    CardDefId, EntityId, EntityState, IncarnationChange, Location, SeatId, SeatMask, WorldError,
    WorldState, ZoneId, ZoneSpec,
    choice::ChoiceSchema,
    observation::{
        ActionSpec, Ballot, CandidateAction, ObservationCache, ObservationError, ObservationView,
        OpaqueHandle,
    },
    random::{RngError, RngSource, uniform_below},
};

use crate::{DeckError, ReproductionPool};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SEATS: [SeatId; 2] = [A, B];
const OPENING_HAND: u16 = 7;
const PRIZES: u16 = 6;
const BENCH: u16 = 5;
const FACE_UP: u8 = 0;
const FACE_DOWN: u8 = 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ZoneKind {
    Deck,
    Hand,
    Active,
    Bench,
    Prize,
    Discard,
    Attached,
    Resolving,
    Stadium,
}

const ZONE_KINDS: [ZoneKind; 9] = [
    ZoneKind::Deck,
    ZoneKind::Hand,
    ZoneKind::Active,
    ZoneKind::Bench,
    ZoneKind::Prize,
    ZoneKind::Discard,
    ZoneKind::Attached,
    ZoneKind::Resolving,
    ZoneKind::Stadium,
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Zones([[ZoneId; ZONE_KINDS.len()]; SEATS.len()]);

impl Zones {
    pub fn get(self, seat: SeatId, kind: ZoneKind) -> Option<ZoneId> {
        self.0.get(index(seat)).map(|zones| zones[kind as usize])
    }

    fn at(self, seat: SeatId, kind: ZoneKind) -> ZoneId {
        self.0[index(seat)][kind as usize]
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RandomAction {
    CoinFlip,
    Shuffle(SeatId),
    ShuffleAfterSearch(SeatId),
}

/// Each pick is bounded by the outstanding Fisher–Yates prefix. A scripted
/// replay can validate the action and bound before returning its recorded pick.
pub trait SetupRandom: Clone {
    fn choose(&mut self, action: RandomAction, upper: NonZeroU16) -> Result<u16, RngError>;
}

/// Adapt any core integer RNG to the setup's bounded choices.
#[derive(Clone, Debug)]
pub struct RandomSource<R>(pub R);

impl<R: Clone + RngSource> SetupRandom for RandomSource<R> {
    fn choose(&mut self, _: RandomAction, upper: NonZeroU16) -> Result<u16, RngError> {
        uniform_below(&mut self.0, u64::from(upper.get())).map(|choice| choice as u16)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum SetupChoiceKind {
    FirstPlayer,
    Active,
    Bench,
    MulliganBonus,
    BonusBench,
    KeepOpeningItem,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SetupAnswer {
    FirstPlayer(SeatId),
    Active(OpaqueHandle),
    Bench(Vec<OpaqueHandle>),
    MulliganBonus(u16),
    KeepOpeningItem(bool),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SetupProgress {
    AwaitingChoice {
        seat: SeatId,
        id: u32,
        kind: SetupChoiceKind,
    },
    FirstMain {
        seat: SeatId,
    },
    DeckOut {
        winner: SeatId,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SetupChoice<'a> {
    pub id: u32,
    pub kind: SetupChoiceKind,
    pub schema: ChoiceSchema,
    /// Card options identify a visible card by its seat-local subject handle.
    /// First-player and mulligan-count options encode their value in `aux`.
    pub options: &'a [CandidateAction],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SetupEvent {
    CoinFlipWon(SeatId),
    FirstPlayerChosen(SeatId),
    ZoneShuffled(SeatId),
    ZoneMoved {
        seat: SeatId,
        from: ZoneKind,
        to: ZoneKind,
        count: u16,
        cards: Vec<CardDefId>,
    },
    MulliganAnnounced(SeatId),
    CardsRevealed {
        seat: SeatId,
        cards: Vec<CardDefId>,
    },
    MulliganTaken(SeatId),
    SetupPlaced {
        seat: SeatId,
        zone: ZoneKind,
        count: u16,
        cards: Vec<CardDefId>,
    },
    SetupRevealed {
        seat: SeatId,
        cards: Vec<CardDefId>,
    },
    TurnStarted {
        seat: SeatId,
        turn: u16,
    },
    DeckOut {
        winner: SeatId,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SetupObservation<'a> {
    pub board: ObservationView<'a>,
    pub choice: Option<SetupChoice<'a>>,
    /// Anonymous card backs in physical order. Every prize slot is concealed
    /// from both seats, including its owner.
    pub backs: Vec<(ZoneId, u16)>,
    pub events: Vec<SetupEvent>,
    pub first_player: Option<SeatId>,
    pub active_player: Option<SeatId>,
    pub turn: u16,
}

#[derive(Debug)]
pub enum SetupError {
    InvalidSeat(SeatId),
    InvalidChoice,
    Deck {
        seat: SeatId,
        error: DeckError,
    },
    World(WorldError),
    Observation(ObservationError),
    Random(RngError),
    RandomOutOfRange {
        action: RandomAction,
        upper: u16,
        value: u16,
    },
    CounterExhausted,
}

impl fmt::Display for SetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSeat(seat) => write!(f, "no Pokémon setup seat {}", seat.index()),
            Self::InvalidChoice => f.write_str("choice is invalid for this setup request"),
            Self::Deck { seat, error } => write!(f, "seat {}: {error}", seat.index()),
            Self::World(error) => error.fmt(f),
            Self::Observation(error) => error.fmt(f),
            Self::Random(error) => error.fmt(f),
            Self::RandomOutOfRange {
                action,
                upper,
                value,
            } => {
                write!(f, "{action:?} selected {value} outside 0..{upper}")
            }
            Self::CounterExhausted => f.write_str("setup choice or mulligan counter exhausted"),
        }
    }
}

impl std::error::Error for SetupError {}

impl From<WorldError> for SetupError {
    fn from(value: WorldError) -> Self {
        Self::World(value)
    }
}

impl From<ObservationError> for SetupError {
    fn from(value: ObservationError) -> Self {
        Self::Observation(value)
    }
}

impl From<RngError> for SetupError {
    fn from(value: RngError) -> Self {
        Self::Random(value)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Stage {
    FirstPlayer,
    Opening,
    Assess,
    Active(SeatId),
    Bench(SeatId),
    Redraw(SeatId),
    Bonus(SeatId),
    BonusBench(SeatId),
    Reveal,
    TurnDraw,
    FirstMain,
    DeckOut,
}

#[derive(Clone)]
struct Pending {
    seat: SeatId,
    id: u32,
    kind: SetupChoiceKind,
    schema: ChoiceSchema,
    actions: Vec<ActionSpec>,
}

#[derive(Clone)]
struct State {
    stage: Stage,
    first: Option<SeatId>,
    pending: Option<Pending>,
    next_choice: u32,
    mulligans: [u16; 2],
    keep_opening_item: [Option<bool>; 2],
    opening_benches: Option<[Option<Vec<EntityId>>; 2]>,
    finished: [bool; 2],
    bonus_cards: Vec<EntityId>,
}

impl State {
    fn first(&self) -> SeatId {
        self.first
            .expect("the first player is chosen before placing cards")
    }
}

pub struct Setup<'p, R> {
    pool: ReproductionPool<'p>,
    random: R,
    world: WorldState,
    zones: Zones,
    views: [ObservationCache; 2],
    state: State,
    /// The audience is private for a hidden placement or a move to hand.
    /// Authoritative physical IDs live solely in the world.
    events: Vec<(SetupEvent, Option<SeatId>)>,
}

/// Ownership transfer to the trusted next rules phase. The observation caches
/// retain seat-local aliases across the handoff.
pub struct FirstMain<'p, R> {
    pub pool: ReproductionPool<'p>,
    pub world: WorldState,
    pub zones: Zones,
    pub random: R,
    pub player: SeatId,
    pub observations: [ObservationCache; 2],
    pub(crate) setup_events: Vec<(SetupEvent, Option<SeatId>)>,
}

impl<'p, R: SetupRandom> Setup<'p, R> {
    pub fn new(
        pool: ReproductionPool<'p>,
        decks: [&[CardDefId]; 2],
        first: Option<SeatId>,
        random: R,
    ) -> Result<Self, SetupError> {
        if let Some(seat) = first.filter(|&seat| index(seat) >= SEATS.len()) {
            return Err(SetupError::InvalidSeat(seat));
        }
        let mut world = WorldState::new(SEATS.len() as u8)?;
        let mut zone_ids = [[ZoneId(0); ZONE_KINDS.len()]; SEATS.len()];
        for (seat, deck) in SEATS.into_iter().zip(decks) {
            pool.validate_deck(deck)
                .map_err(|error| SetupError::Deck { seat, error })?;
            for kind in ZONE_KINDS {
                let visible_to = match kind {
                    ZoneKind::Deck | ZoneKind::Prize => SeatMask::EMPTY,
                    ZoneKind::Hand => SeatMask::one(seat),
                    _ => SeatMask::one(A).union(SeatMask::one(B)),
                };
                zone_ids[index(seat)][kind as usize] = world.add_zone(ZoneSpec {
                    kind: kind as u8,
                    owner: Some(seat),
                    visible_to,
                })?;
            }
            let zone = zone_ids[index(seat)][ZoneKind::Deck as usize];
            for (slot, &definition) in deck.iter().enumerate() {
                world.add_entity(
                    EntityState {
                        definition,
                        owner: seat,
                        controller: seat,
                        ..EntityState::default()
                    },
                    Location {
                        zone,
                        slot: slot as u16,
                    },
                )?;
            }
        }
        let mut setup = Self {
            pool,
            random,
            world,
            zones: Zones(zone_ids),
            views: SEATS.map(ObservationCache::new),
            state: State {
                stage: if first.is_some() {
                    Stage::Opening
                } else {
                    Stage::FirstPlayer
                },
                first,
                pending: None,
                next_choice: 0,
                mulligans: [0; 2],
                keep_opening_item: [None; 2],
                opening_benches: None,
                finished: [false; 2],
                bonus_cards: Vec::new(),
            },
            events: Vec::new(),
        };
        setup.refresh_observations()?;
        Ok(setup)
    }

    pub const fn zones(&self) -> Zones {
        self.zones
    }

    pub fn observe(&self, seat: SeatId) -> Result<SetupObservation<'_>, SetupError> {
        let cache = self
            .views
            .get(index(seat))
            .ok_or(SetupError::InvalidSeat(seat))?;
        let board = cache.observe_view();
        let choice = self
            .state
            .pending
            .as_ref()
            .filter(|pending| pending.seat == seat)
            .zip(board.candidates)
            .map(|(pending, options)| SetupChoice {
                id: pending.id,
                kind: pending.kind,
                schema: pending.schema,
                options,
            });
        let backs = board
            .zones
            .iter()
            .filter(|zone| {
                [ZoneKind::Prize, ZoneKind::Active, ZoneKind::Bench]
                    .iter()
                    .any(|&kind| zone.kind == kind as u8)
            })
            .flat_map(|zone| {
                (0..zone.total - zone.visible_count()).map(move |slot| (zone.zone, slot))
            })
            .collect();
        let events = self
            .events
            .iter()
            .map(|(event, audience)| match (event, audience) {
                (
                    SetupEvent::ZoneMoved {
                        seat,
                        from,
                        to,
                        count,
                        ..
                    },
                    Some(owner),
                ) if *owner != board.viewer => SetupEvent::ZoneMoved {
                    seat: *seat,
                    from: *from,
                    to: *to,
                    count: *count,
                    cards: Vec::new(),
                },
                (
                    SetupEvent::SetupPlaced {
                        seat, zone, count, ..
                    },
                    Some(owner),
                ) if *owner != board.viewer => SetupEvent::SetupPlaced {
                    seat: *seat,
                    zone: *zone,
                    count: *count,
                    cards: Vec::new(),
                },
                _ => event.clone(),
            })
            .collect();
        let started = matches!(self.state.stage, Stage::FirstMain | Stage::DeckOut);
        Ok(SetupObservation {
            board,
            choice,
            backs,
            events,
            first_player: self.state.first,
            active_player: started.then(|| self.state.first()),
            turn: u16::from(started),
        })
    }

    pub fn advance(&mut self) -> Result<SetupProgress, SetupError> {
        if let Some(progress) = self.progress() {
            return Ok(progress);
        }
        self.transact(|setup| {
            loop {
                setup.advance_stage()?;
                if let Some(progress) = setup.progress() {
                    return Ok(progress);
                }
            }
        })
    }

    pub fn submit(&mut self, seat: SeatId, id: u32, answer: SetupAnswer) -> Result<(), SetupError> {
        let pending = self
            .state
            .pending
            .as_ref()
            .filter(|pending| pending.seat == seat && pending.id == id)
            .ok_or(SetupError::InvalidChoice)?;
        let answer = match (pending.kind, answer) {
            (SetupChoiceKind::FirstPlayer, SetupAnswer::FirstPlayer(first))
                if SEATS.contains(&first) =>
            {
                Accepted::FirstPlayer(first)
            }
            (SetupChoiceKind::Active, SetupAnswer::Active(card)) => {
                Accepted::Active(self.selected_cards(pending, &[card])?[0])
            }
            (SetupChoiceKind::KeepOpeningItem, SetupAnswer::KeepOpeningItem(keep)) => {
                Accepted::KeepOpeningItem(keep)
            }
            (SetupChoiceKind::Bench | SetupChoiceKind::BonusBench, SetupAnswer::Bench(cards)) => {
                Accepted::Bench(self.selected_cards(pending, &cards)?)
            }
            (SetupChoiceKind::MulliganBonus, SetupAnswer::MulliganBonus(count))
                if pending.actions.iter().any(|action| action.aux == count) =>
            {
                Accepted::MulliganBonus(count)
            }
            _ => return Err(SetupError::InvalidChoice),
        };
        self.transact(|setup| {
            setup.state.pending = None;
            setup.accept(seat, answer)
        })
    }

    pub fn into_first_main(self) -> Option<FirstMain<'p, R>> {
        (self.state.stage == Stage::FirstMain).then(|| FirstMain {
            pool: self.pool,
            world: self.world,
            zones: self.zones,
            random: self.random,
            player: self.state.first(),
            observations: self.views,
            setup_events: self.events,
        })
    }

    fn transact<T>(
        &mut self,
        step: impl FnOnce(&mut Self) -> Result<T, SetupError>,
    ) -> Result<T, SetupError> {
        let state = self.state.clone();
        let random = self.random.clone();
        let events = self.events.len();
        let mark = self.world.begin()?;
        let result = step(self);
        if result.is_ok() {
            self.world.commit(mark)?;
        } else {
            self.world.rollback(mark)?;
            self.state = state;
            self.random = random;
            self.events.truncate(events);
        }
        self.refresh_observations()?;
        result
    }

    fn refresh_observations(&mut self) -> Result<(), SetupError> {
        let ballot = self.state.pending.as_ref().map(|pending| Ballot {
            active: pending.seat,
            schema: pending.schema,
            actions: &pending.actions,
        });
        for view in &mut self.views {
            view.rebuild(&self.world, ballot, |seat, card, _, zone| {
                let placement =
                    zone.kind == ZoneKind::Active as u8 || zone.kind == ZoneKind::Bench as u8;
                placement.then(|| {
                    zone.owner == Some(seat)
                        || self
                            .world
                            .resolve_entity(card)
                            .is_some_and(|state| state.orientation == FACE_UP)
                })
            })?;
        }
        Ok(())
    }

    fn progress(&self) -> Option<SetupProgress> {
        match self.state.stage {
            Stage::FirstMain => Some(SetupProgress::FirstMain {
                seat: self.state.first(),
            }),
            Stage::DeckOut => Some(SetupProgress::DeckOut {
                winner: opponent(self.state.first()),
            }),
            _ => self
                .state
                .pending
                .as_ref()
                .map(|pending| SetupProgress::AwaitingChoice {
                    seat: pending.seat,
                    id: pending.id,
                    kind: pending.kind,
                }),
        }
    }

    fn advance_stage(&mut self) -> Result<(), SetupError> {
        match self.state.stage {
            Stage::FirstPlayer => {
                let winner = SEATS[usize::from(self.sample(RandomAction::CoinFlip, 2)?)];
                self.emit(SetupEvent::CoinFlipWon(winner));
                self.offer_numbers(winner, SetupChoiceKind::FirstPlayer, 1)?;
            }
            Stage::Opening => {
                self.emit(SetupEvent::FirstPlayerChosen(self.state.first()));
                for seat in SEATS {
                    self.shuffle(seat)?;
                    self.deal(seat, OPENING_HAND, ZoneKind::Hand)?;
                }
                self.state.stage = Stage::Assess;
            }
            Stage::Assess => self.assess_openings()?,
            Stage::Active(seat) => {
                self.offer_cards(
                    seat,
                    SetupChoiceKind::Active,
                    ChoiceSchema::Option,
                    self.basics(seat),
                )?;
            }
            Stage::Bench(seat) | Stage::BonusBench(seat) => self.offer_bench(seat)?,
            Stage::Redraw(seat) => {
                self.reveal_hand(seat);
                self.redraw(seat)?;
                if self.can_choose_mulligan(seat) {
                    self.offer_numbers(seat, SetupChoiceKind::KeepOpeningItem, 1)?;
                } else if !self.basics(seat).is_empty() {
                    self.state.stage = Stage::Active(seat);
                }
            }
            Stage::Bonus(seat) => {
                let difference =
                    self.state.mulligans[index(opponent(seat))] - self.state.mulligans[index(seat)];
                let max = difference.min(self.members(seat, ZoneKind::Deck).len() as u16);
                self.offer_numbers(seat, SetupChoiceKind::MulliganBonus, max)?;
            }
            Stage::Reveal => self.reveal_placements()?,
            Stage::TurnDraw => self.first_turn()?,
            Stage::FirstMain | Stage::DeckOut => unreachable!("finished setup is always returned"),
        }
        Ok(())
    }

    fn assess_openings(&mut self) -> Result<(), SetupError> {
        // Only genuine Basic Pokémon are mandatory. An opening Item may
        // satisfy setup without satisfying the deck's Basic requirement.
        for seat in SEATS {
            if self.can_choose_mulligan(seat) {
                return self.offer_numbers(seat, SetupChoiceKind::KeepOpeningItem, 1);
            }
        }
        let missing = SEATS.map(|seat| self.basics(seat).is_empty());
        let seat = match missing {
            [true, true] => {
                for seat in SEATS {
                    self.reveal_hand(seat);
                }
                for seat in SEATS {
                    self.redraw(seat)?;
                }
                return Ok(());
            }
            [true, false] => {
                self.emit(SetupEvent::MulliganAnnounced(A));
                B
            }
            [false, true] => {
                self.emit(SetupEvent::MulliganAnnounced(B));
                A
            }
            [false, false] => {
                self.state.opening_benches = Some([None, None]);
                self.state.first()
            }
        };
        self.state.stage = Stage::Active(seat);
        Ok(())
    }

    fn offer_bench(&mut self, seat: SeatId) -> Result<(), SetupError> {
        let is_bonus = self.state.stage == Stage::BonusBench(seat);
        let mut basics = self.basics(seat);
        if is_bonus {
            basics.retain(|card| self.state.bonus_cards.contains(card));
        }
        let room = BENCH - self.members(seat, ZoneKind::Bench).len() as u16;
        if basics.is_empty() || room == 0 {
            return self.accept(seat, Accepted::Bench(Vec::new()));
        }
        let kind = if is_bonus {
            SetupChoiceKind::BonusBench
        } else {
            SetupChoiceKind::Bench
        };
        let schema = ChoiceSchema::Set {
            min: 0,
            max: room.min(basics.len() as u16),
        };
        self.offer_cards(seat, kind, schema, basics)
    }

    fn offer_cards(
        &mut self,
        seat: SeatId,
        kind: SetupChoiceKind,
        schema: ChoiceSchema,
        cards: Vec<EntityId>,
    ) -> Result<(), SetupError> {
        let actions = cards
            .into_iter()
            .map(|card| ActionSpec {
                kind: kind as u16,
                subject: self.world.bind_entity(card),
                ..ActionSpec::default()
            })
            .collect();
        self.offer(seat, kind, schema, actions)
    }

    fn offer_numbers(
        &mut self,
        seat: SeatId,
        kind: SetupChoiceKind,
        max: u16,
    ) -> Result<(), SetupError> {
        let actions = (0..=max)
            .map(|aux| ActionSpec {
                kind: kind as u16,
                aux,
                ..ActionSpec::default()
            })
            .collect();
        self.offer(seat, kind, ChoiceSchema::Option, actions)
    }

    fn offer(
        &mut self,
        seat: SeatId,
        kind: SetupChoiceKind,
        schema: ChoiceSchema,
        actions: Vec<ActionSpec>,
    ) -> Result<(), SetupError> {
        let id = self
            .state
            .next_choice
            .checked_add(1)
            .ok_or(SetupError::CounterExhausted)?;
        self.state.next_choice = id;
        self.state.pending = Some(Pending {
            seat,
            id,
            kind,
            schema,
            actions,
        });
        Ok(())
    }

    fn selected_cards(
        &self,
        pending: &Pending,
        handles: &[OpaqueHandle],
    ) -> Result<Vec<EntityId>, SetupError> {
        let cache = &self.views[index(pending.seat)];
        let chosen = handles
            .iter()
            .map(|&handle| {
                cache
                    .resolve_handle(&self.world, handle)
                    .ok_or(SetupError::InvalidChoice)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let offered = pending
            .actions
            .iter()
            .filter_map(|action| action.subject)
            .collect::<Vec<_>>();
        if !pending.schema.accepts_selection(&offered, &chosen) {
            return Err(SetupError::InvalidChoice);
        }
        // Set ballots preserve the published candidate order, including when
        // the viewer submits the same chosen cards in reverse order.
        Ok(offered
            .into_iter()
            .filter(|item| chosen.contains(item))
            .map(|item| item.entity)
            .collect())
    }

    fn accept(&mut self, seat: SeatId, answer: Accepted) -> Result<(), SetupError> {
        match answer {
            Accepted::FirstPlayer(first) => {
                self.state.first = Some(first);
                self.state.stage = Stage::Opening;
            }
            Accepted::KeepOpeningItem(keep) => {
                self.state.keep_opening_item[index(seat)] = Some(keep);
                if keep && self.state.stage == Stage::Redraw(seat) {
                    self.state.stage = Stage::Active(seat);
                }
            }
            Accepted::Active(card) => {
                self.place(seat, ZoneKind::Active, &[card])?;
                self.state.stage = if self.state.opening_benches.is_none() {
                    Stage::Bench(seat)
                } else if self.members(opponent(seat), ZoneKind::Active).is_empty() {
                    Stage::Active(opponent(seat))
                } else {
                    Stage::Bench(self.state.first())
                };
            }
            Accepted::Bench(cards) if self.state.stage == Stage::BonusBench(seat) => {
                self.place(seat, ZoneKind::Bench, &cards)?;
                self.state.stage = Stage::Reveal;
            }
            Accepted::Bench(cards) => self.commit_bench(seat, cards)?,
            Accepted::MulliganBonus(count) => {
                self.state.bonus_cards = self.deal(seat, count, ZoneKind::Hand)?;
                self.state.stage = Stage::BonusBench(seat);
            }
        }
        Ok(())
    }

    fn commit_bench(&mut self, seat: SeatId, cards: Vec<EntityId>) -> Result<(), SetupError> {
        if let Some(choices) = &mut self.state.opening_benches {
            choices[index(seat)] = Some(cards);
            if choices[index(opponent(seat))].is_none() {
                self.state.stage = Stage::Bench(opponent(seat));
                return Ok(());
            }
            let first = self.state.first();
            let order = [first, opponent(first)];
            let mut choices = self
                .state
                .opening_benches
                .take()
                .expect("both choices are ready");
            for seat in order {
                self.place(seat, ZoneKind::Bench, &choices[index(seat)].take().unwrap())?;
            }
            for seat in order {
                self.deal(seat, PRIZES, ZoneKind::Prize)?;
            }
            self.state.stage = Stage::Reveal;
        } else {
            self.place(seat, ZoneKind::Bench, &cards)?;
            self.deal(seat, PRIZES, ZoneKind::Prize)?;
            self.state.finished[index(seat)] = true;
            let other = opponent(seat);
            self.state.stage = if !self.state.finished[index(other)] {
                if self.basics(other).is_empty() {
                    Stage::Redraw(other)
                } else {
                    Stage::Active(other)
                }
            } else {
                match self.state.mulligans[index(seat)].cmp(&self.state.mulligans[index(other)]) {
                    std::cmp::Ordering::Less => Stage::Bonus(seat),
                    std::cmp::Ordering::Greater => Stage::Bonus(other),
                    std::cmp::Ordering::Equal => Stage::Reveal,
                }
            };
        }
        Ok(())
    }

    fn reveal_placements(&mut self) -> Result<(), SetupError> {
        for seat in SEATS {
            let mut cards = self.members(seat, ZoneKind::Active).to_vec();
            cards.extend_from_slice(self.members(seat, ZoneKind::Bench));
            for &card in &cards {
                self.world.set_orientation(card, FACE_UP)?;
            }
            self.emit(SetupEvent::SetupRevealed {
                seat,
                cards: self.definitions(&cards),
            });
        }
        self.state.bonus_cards.clear();
        self.state.stage = Stage::TurnDraw;
        Ok(())
    }

    fn first_turn(&mut self) -> Result<(), SetupError> {
        let seat = self.state.first();
        self.emit(SetupEvent::TurnStarted { seat, turn: 1 });
        if self.members(seat, ZoneKind::Deck).is_empty() {
            self.emit(SetupEvent::DeckOut {
                winner: opponent(seat),
            });
            self.state.stage = Stage::DeckOut;
        } else {
            self.deal(seat, 1, ZoneKind::Hand)?;
            self.state.stage = Stage::FirstMain;
        }
        Ok(())
    }

    fn sample(&mut self, action: RandomAction, upper: u16) -> Result<u16, SetupError> {
        let value = self.random.choose(
            action,
            NonZeroU16::new(upper).expect("bounded pick is nonempty"),
        )?;
        if value >= upper {
            return Err(SetupError::RandomOutOfRange {
                action,
                upper,
                value,
            });
        }
        Ok(value)
    }

    fn shuffle(&mut self, seat: SeatId) -> Result<(), SetupError> {
        let mut cards = self.members(seat, ZoneKind::Deck).to_vec();
        for end in (1..cards.len()).rev() {
            let other = self.sample(RandomAction::Shuffle(seat), end as u16 + 1)?;
            cards.swap(end, usize::from(other));
        }
        let zone = self.zones.at(seat, ZoneKind::Deck);
        for (slot, card) in cards.into_iter().enumerate() {
            self.world.move_entity(
                card,
                Location {
                    zone,
                    slot: slot as u16,
                },
                IncarnationChange::Preserve,
            )?;
        }
        self.emit(SetupEvent::ZoneShuffled(seat));
        Ok(())
    }

    fn reveal_hand(&mut self, seat: SeatId) {
        let mut cards = self.definitions(self.members(seat, ZoneKind::Hand));
        cards.sort_by_key(|&card| self.pool.key(card).unwrap());
        self.emit(SetupEvent::CardsRevealed { seat, cards });
    }

    fn redraw(&mut self, seat: SeatId) -> Result<(), SetupError> {
        self.state.keep_opening_item[index(seat)] = None;
        let hand = self.members(seat, ZoneKind::Hand).to_vec();
        self.move_batch(seat, ZoneKind::Hand, ZoneKind::Deck, &hand)?;
        self.shuffle(seat)?;
        self.deal(seat, OPENING_HAND, ZoneKind::Hand)?;
        let count = &mut self.state.mulligans[index(seat)];
        *count = count.checked_add(1).ok_or(SetupError::CounterExhausted)?;
        self.emit(SetupEvent::MulliganTaken(seat));
        Ok(())
    }

    fn deal(
        &mut self,
        seat: SeatId,
        count: u16,
        to: ZoneKind,
    ) -> Result<Vec<EntityId>, SetupError> {
        let deck = self.members(seat, ZoneKind::Deck);
        let cards = deck[..usize::from(count).min(deck.len())].to_vec();
        self.move_batch(seat, ZoneKind::Deck, to, &cards)?;
        Ok(cards)
    }

    fn move_batch(
        &mut self,
        seat: SeatId,
        from: ZoneKind,
        to: ZoneKind,
        cards: &[EntityId],
    ) -> Result<(), SetupError> {
        if cards.is_empty() {
            return Ok(());
        }
        self.place_in_zone(seat, to, cards)?;
        let (definitions, audience) = if to == ZoneKind::Hand {
            (self.definitions(cards), Some(seat))
        } else {
            (Vec::new(), None)
        };
        self.events.push((
            SetupEvent::ZoneMoved {
                seat,
                from,
                to,
                count: cards.len() as u16,
                cards: definitions,
            },
            audience,
        ));
        Ok(())
    }

    fn place(&mut self, seat: SeatId, to: ZoneKind, cards: &[EntityId]) -> Result<(), SetupError> {
        if cards.is_empty() {
            return Ok(());
        }
        self.place_in_zone(seat, to, cards)?;
        for &card in cards {
            self.world.set_orientation(card, FACE_DOWN)?;
        }
        self.events.push((
            SetupEvent::SetupPlaced {
                seat,
                zone: to,
                count: cards.len() as u16,
                cards: self.definitions(cards),
            },
            Some(seat),
        ));
        Ok(())
    }

    fn place_in_zone(
        &mut self,
        seat: SeatId,
        to: ZoneKind,
        cards: &[EntityId],
    ) -> Result<(), SetupError> {
        let zone = self.zones.at(seat, to);
        let before = self.members(seat, to).len();
        // A mulligan puts known hand cards back into a shuffled hidden zone.
        // Invalidate their old aliases even if the whole redraw commits at once.
        let change = if to == ZoneKind::Deck {
            IncarnationChange::Advance
        } else {
            IncarnationChange::Preserve
        };
        for (index, &card) in cards.iter().enumerate() {
            self.world.move_entity(
                card,
                Location {
                    zone,
                    slot: (before + index) as u16,
                },
                change,
            )?;
        }
        Ok(())
    }

    fn members(&self, seat: SeatId, kind: ZoneKind) -> &[EntityId] {
        self.world
            .members(self.zones.at(seat, kind))
            .expect("every seat has its setup zones")
    }

    fn can_choose_mulligan(&self, seat: SeatId) -> bool {
        if self.state.keep_opening_item[index(seat)].is_some() {
            return false;
        }
        let options = self.basics(seat);
        !options.is_empty()
            && options.iter().all(|&card| {
                !self
                    .pool
                    .is_basic_pokemon(self.world.entity(card).unwrap().definition)
            })
    }

    fn basics(&self, seat: SeatId) -> Vec<EntityId> {
        if self.state.keep_opening_item[index(seat)] == Some(false) {
            return Vec::new();
        }
        self.members(seat, ZoneKind::Hand)
            .iter()
            .copied()
            .filter(|&card| {
                self.pool
                    .can_start(self.world.entity(card).unwrap().definition)
            })
            .collect()
    }

    fn definitions(&self, cards: &[EntityId]) -> Vec<CardDefId> {
        cards
            .iter()
            .map(|&card| self.world.entity(card).unwrap().definition)
            .collect()
    }

    fn emit(&mut self, event: SetupEvent) {
        self.events.push((event, None));
    }
}

enum Accepted {
    KeepOpeningItem(bool),
    FirstPlayer(SeatId),
    Active(EntityId),
    Bench(Vec<EntityId>),
    MulliganBonus(u16),
}

fn index(seat: SeatId) -> usize {
    usize::from(seat.index())
}

fn opponent(seat: SeatId) -> SeatId {
    SEATS[1 - index(seat)]
}

#[cfg(test)]
pub(crate) mod tests;
