//! Ordinary turn steps and their boundaries for the Riftbound match host.

use std::{fmt, num::NonZeroU32};

use tcg_core::{
    EntityRef, IncarnationChange, Location, SeatId, WorldError, WorldState,
    play::{PlayError, ResourceId, ResourcePools},
    random::RngSource,
    turn_order::{TurnOrder, TurnOrderError, TurnStart},
};
use tcg_pack::ArchivedGamePack;

use crate::{
    has_type,
    history::{HistoryError, TurnHistory},
    main_deck::{self, DeckAction, DeckActionError, DeckOutcome, DeckRequest},
    pack_symbol,
    points::{
        BattlefieldAward, BattlefieldOutcome, BattlefieldScore, PointOutcome, ScoreError,
        ScorePolicy, ScoreTrack,
    },
    priority::{Priority, PriorityError, Window},
    scoring::UnitScoringKind,
    setup::{DuelEntry, READY, SeatZone, Zones},
};

const SEATS: [SeatId; 2] = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()];
pub const EXHAUSTED: u8 = 1;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TurnPhase {
    Awaken,
    Beginning,
    Channel,
    Draw,
    AfterDraw,
    Main,
    Ending,
    Finished,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RuneChannel {
    pub ready: Vec<EntityRef>,
    pub exhausted: Vec<EntityRef>,
}

#[derive(Debug)]
pub enum TurnError {
    WrongPhase(TurnPhase),
    MissingSymbol(&'static str),
    InvalidOpening,
    TurnOverflow,
    World(WorldError),
    Score(ScoreError),
    History(HistoryError),
    Priority(PriorityError),
    Order(TurnOrderError),
    Play(PlayError),
    Deck(DeckActionError),
}

impl fmt::Display for TurnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongPhase(phase) => write!(f, "action is unavailable in {phase:?}"),
            Self::MissingSymbol(symbol) => write!(f, "missing archived symbol {symbol}"),
            Self::InvalidOpening => f.write_str("invalid Riftbound opening handoff"),
            Self::TurnOverflow => f.write_str("turn number exhausted"),
            Self::World(error) => error.fmt(f),
            Self::Score(error) => error.fmt(f),
            Self::History(error) => error.fmt(f),
            Self::Priority(error) => error.fmt(f),
            Self::Order(error) => error.fmt(f),
            Self::Play(error) => error.fmt(f),
            Self::Deck(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for TurnError {}

impl From<WorldError> for TurnError {
    fn from(error: WorldError) -> Self {
        Self::World(error)
    }
}
impl From<ScoreError> for TurnError {
    fn from(error: ScoreError) -> Self {
        Self::Score(error)
    }
}
impl From<HistoryError> for TurnError {
    fn from(error: HistoryError) -> Self {
        Self::History(error)
    }
}
impl From<PriorityError> for TurnError {
    fn from(error: PriorityError) -> Self {
        Self::Priority(error)
    }
}
impl From<TurnOrderError> for TurnError {
    fn from(error: TurnOrderError) -> Self {
        Self::Order(error)
    }
}
impl From<PlayError> for TurnError {
    fn from(error: PlayError) -> Self {
        Self::Play(error)
    }
}
impl From<DeckActionError> for TurnError {
    fn from(error: DeckActionError) -> Self {
        Self::Deck(error)
    }
}

#[derive(Clone)]
pub struct TurnFlow<C> {
    zones: Zones,
    order: TurnOrder,
    priority: Priority<C>,
    history: TurnHistory,
    phase: TurnPhase,
    turn: u32,
    winner: Option<SeatId>,
    temporary_resources: [ResourceId; 8],
    unit_type: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct TurnFlowTemplate {
    temporary_resources: [ResourceId; 8],
    unit_type: u32,
    history: crate::history::TurnHistoryTemplate,
}

impl TurnFlowTemplate {
    pub(crate) fn from_pack(pack: &ArchivedGamePack) -> Result<Self, TurnError> {
        let temporary_resources = [
            "energy",
            "power_body",
            "power_calm",
            "power_chaos",
            "power_fury",
            "power_mind",
            "power_order",
            "power_wild",
        ]
        .into_iter()
        .map(|name| {
            pack_symbol(pack, "resource", name)
                .and_then(|id| u8::try_from(id).ok())
                .map(ResourceId)
                .ok_or(TurnError::MissingSymbol(name))
        })
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .expect("8 temporary resources");
        Ok(Self {
            temporary_resources,
            unit_type: pack_symbol(pack, "card_type", "unit")
                .ok_or(TurnError::MissingSymbol("unit"))?,
            history: crate::history::TurnHistoryTemplate::from_pack(pack)?,
        })
    }
}

impl<C> TurnFlow<C> {
    pub(crate) fn from_opening_with_template(
        template: &TurnFlowTemplate,
        entry: &DuelEntry<impl Sized>,
    ) -> Result<Self, TurnError> {
        let first = entry.first;
        if !SEATS.contains(&first)
            || entry.priority.is_some_and(|seat| seat != first)
            || entry.turns_started[usize::from(first.index())] != 1
            || entry.turns_started[usize::from(1 - first.index())] != 0
        {
            return Err(TurnError::InvalidOpening);
        }
        let other = SEATS[usize::from(1 - first.index())];
        let phase = if entry.priority.is_some() {
            TurnPhase::Main
        } else {
            TurnPhase::Beginning
        };
        let mut priority = Priority::new(first)?;
        if phase == TurnPhase::Beginning {
            priority.finish_main(first)?;
        }
        Ok(Self {
            zones: entry.zones,
            order: TurnOrder::new(2, first, other)?,
            priority,
            history: TurnHistory::from_template(&template.history, 2)?.with_match(
                ScoreTrack::new(2, &entry.zones.fields)?,
                entry.turns_started,
                first,
            ),
            phase,
            turn: 1,
            winner: None,
            temporary_resources: template.temporary_resources,
            unit_type: template.unit_type,
        })
    }

    /// Resume the opening's Beginning or first Main. World, aliases and RNG
    /// remain with the trusted caller after the handoff.
    pub fn from_opening(
        pack: &ArchivedGamePack,
        entry: &DuelEntry<impl Sized>,
    ) -> Result<Self, TurnError> {
        let template = TurnFlowTemplate::from_pack(pack)?;
        Self::from_opening_with_template(&template, entry)
    }

    pub const fn phase(&self) -> TurnPhase {
        self.phase
    }
    pub const fn turn(&self) -> u32 {
        self.turn
    }
    pub fn active(&self) -> SeatId {
        self.order.active()
    }
    pub const fn turns_started(&self) -> [u32; 2] {
        self.history.turns_started()
    }
    pub const fn winner(&self) -> Option<SeatId> {
        self.winner
    }

    pub fn priority(&self) -> &Priority<C> {
        &self.priority
    }
    pub fn priority_mut(&mut self) -> &mut Priority<C> {
        &mut self.priority
    }

    pub(crate) fn history_and_priority(&mut self) -> (&mut TurnHistory, &mut Priority<C>) {
        (&mut self.history, &mut self.priority)
    }
    pub fn scores(&self) -> &ScoreTrack {
        self.history.scores()
    }
    pub fn scores_mut(&mut self) -> &mut ScoreTrack {
        self.history.scores_mut()
    }
    pub fn history(&self) -> &TurnHistory {
        &self.history
    }
    pub fn history_mut(&mut self) -> &mut TurnHistory {
        &mut self.history
    }

    pub fn queue_extra_turn(&mut self, player: SeatId) -> Result<(), TurnError> {
        self.order.queue_extra_turn(player)?;
        Ok(())
    }

    /// Apply the effective Awaken restriction after sampling continuous effects.
    /// The caller can publish the returned changed entities at this boundary.
    pub fn awaken(
        &mut self,
        pack: &ArchivedGamePack,
        world: &mut WorldState,
        skip_units: bool,
    ) -> Result<Vec<EntityRef>, TurnError> {
        self.awaken_filtered(pack, world, skip_units, &[])
    }

    pub(crate) fn awaken_filtered(
        &mut self,
        pack: &ArchivedGamePack,
        world: &mut WorldState,
        skip_units: bool,
        skip_entities: &[EntityRef],
    ) -> Result<Vec<EntityRef>, TurnError> {
        self.require(TurnPhase::Awaken)?;
        self.quiet()?;
        let active = self.active();
        let [base, runes, legend] = [SeatZone::Base, SeatZone::Runes, SeatZone::Legend]
            .map(|role| self.zones.owned(active, role).expect("tracked seat"));
        let changed = atomic(world, |world| {
            let mut readied = Vec::new();
            for zone in [base, runes, legend]
                .into_iter()
                .chain(self.zones.active_battlefields(world))
            {
                let members = world
                    .members(zone)
                    .ok_or(WorldError::NoZone(zone))?
                    .to_vec();
                for id in members {
                    let bound = world.bind_entity(id).ok_or(WorldError::NoEntity(id))?;
                    if skip_entities.contains(&bound) {
                        continue;
                    }
                    let entity = world.entity(id).ok_or(WorldError::NoEntity(id))?;
                    let definition = pack
                        .cards
                        .get(entity.definition.0 as usize)
                        .ok_or(TurnError::InvalidOpening)?;
                    if entity.controller == active
                        && entity.orientation != READY
                        && !(skip_units && has_type(definition, self.unit_type))
                    {
                        world.set_orientation(id, READY)?;
                        readied.push(bound);
                    }
                }
            }
            Ok(readied)
        })?;
        self.history.scores_mut().start_turn();
        self.history.start_turn();
        self.phase = TurnPhase::Beginning;
        Ok(changed)
    }

    /// Score one adjudicated site. The caller resolves any replacement draw and
    /// captures scoring observers before continuing to the next site.
    pub fn score_site(
        &mut self,
        score: BattlefieldScore,
        controller: Option<SeatId>,
        policy: ScorePolicy,
    ) -> Result<BattlefieldOutcome, TurnError> {
        match (self.phase, score.kind) {
            (TurnPhase::Beginning, UnitScoringKind::Hold) if score.actor == self.active() => {}
            (TurnPhase::Main, UnitScoringKind::Conquer) => {}
            (_, UnitScoringKind::Conquer) if self.priority.window() == Window::FinishShowdown => {}
            _ => return Err(TurnError::WrongPhase(self.phase)),
        }
        let result = self.history.scores_mut().score(score, controller, policy)?;
        if let BattlefieldOutcome::Scored { award, .. } = result {
            self.history.record_score(score.actor, score.kind)?;
            if let BattlefieldAward::Point(PointOutcome::Gained { gain, .. }) = award
                && score.kind == UnitScoringKind::Hold
            {
                self.history.record_hold_points(gain.actor, gain.amount)?;
            }
        }
        Ok(result)
    }

    /// Beginning is complete after the Hold batch and its triggered chains.
    pub fn finish_beginning(&mut self, threshold: NonZeroU32) -> Result<(), TurnError> {
        self.require(TurnPhase::Beginning)?;
        self.quiet()?;
        if let Some(winner) = self.history.scores().winner(threshold) {
            self.finish(winner);
        } else {
            self.phase = TurnPhase::Channel;
        }
        Ok(())
    }

    pub fn base_channel_limit(&self) -> u16 {
        if self.turn == 2 { 3 } else { 2 }
    }

    /// The caller supplies the effective ready limit and additional exhausted
    /// runes after sampling live effects. A zero ready limit grants no bonus.
    pub fn channel(
        &mut self,
        world: &mut WorldState,
        ready_limit: u16,
        exhausted_bonus: u16,
    ) -> Result<RuneChannel, TurnError> {
        self.require(TurnPhase::Channel)?;
        self.quiet()?;
        let active = self.active();
        let from = self
            .zones
            .owned(active, SeatZone::RuneDeck)
            .expect("tracked seat");
        let to = self
            .zones
            .owned(active, SeatZone::Runes)
            .expect("tracked seat");
        let ready_limit = usize::from(ready_limit.min(self.base_channel_limit()));
        let bonus = if ready_limit > 0 {
            usize::from(exhausted_bonus)
        } else {
            0
        };
        let result = atomic(world, |world| {
            let available = world.members(from).ok_or(WorldError::NoZone(from))?;
            let cards = available[..available.len().min(ready_limit + bonus)].to_vec();
            let start = world.members(to).ok_or(WorldError::NoZone(to))?.len();
            let mut result = RuneChannel {
                ready: Vec::new(),
                exhausted: Vec::new(),
            };
            for (position, id) in cards.into_iter().enumerate() {
                let ready = position < ready_limit;
                let (mode, bucket) = if ready {
                    (READY, &mut result.ready)
                } else {
                    (EXHAUSTED, &mut result.exhausted)
                };
                world.set_orientation(id, mode)?;
                world.move_entity(
                    id,
                    Location {
                        zone: to,
                        slot: (start + position) as u16,
                    },
                    IncarnationChange::Advance,
                )?;
                bucket.push(world.bind_entity(id).ok_or(WorldError::NoEntity(id))?);
            }
            Ok(result)
        })?;
        self.phase = TurnPhase::Draw;
        Ok(result)
    }

    pub(crate) fn skip_draw(&mut self) -> Result<(), TurnError> {
        self.require(TurnPhase::Draw)?;
        self.quiet()?;
        self.phase = TurnPhase::AfterDraw;
        Ok(())
    }

    pub fn draw(
        &mut self,
        world: &mut WorldState,
        rng: &mut (impl RngSource + Clone),
        threshold: NonZeroU32,
        prevent_burn_out_points: bool,
    ) -> Result<DeckOutcome, TurnError> {
        self.require(TurnPhase::Draw)?;
        self.quiet()?;
        let request = DeckRequest {
            player: self.active(),
            action: DeckAction::Draw,
            count: 1,
            check_victory_after: true,
            victory_threshold: threshold,
            prevent_burn_out_points,
        };
        let outcome = main_deck::take(world, self.history.scores_mut(), rng, self.zones, request)?;
        if let Some(winner) = outcome.winner {
            self.finish(winner);
        } else {
            self.phase = TurnPhase::AfterDraw;
        }
        Ok(outcome)
    }

    pub(crate) fn empty_rune_pools(&self, pools: &mut ResourcePools) -> Result<(), TurnError> {
        for seat in SEATS {
            for &resource in &self.temporary_resources {
                pools.set(seat, resource, 0)?;
            }
        }
        Ok(())
    }

    /// Draw observers may fill the chain before the Main window is rebuilt.
    pub fn finish_draw(&mut self) -> Result<(), TurnError> {
        self.require(TurnPhase::AfterDraw)?;
        self.priority.enter_main()?;
        self.phase = TurnPhase::Main;
        Ok(())
    }

    pub fn begin_ending(&mut self, seat: SeatId) -> Result<(), TurnError> {
        self.require(TurnPhase::Main)?;
        self.priority.finish_main(seat)?;
        self.phase = TurnPhase::Ending;
        Ok(())
    }

    /// Finalize after Ending triggers and the host's turn-duration expiry.
    /// Both seats' temporary Energy and Power pools end here. Experience persists.
    pub fn finish_ending(&mut self, pools: &mut ResourcePools) -> Result<TurnStart, TurnError> {
        self.require(TurnPhase::Ending)?;
        self.quiet()?;
        let next_turn = self.turn.checked_add(1).ok_or(TurnError::TurnOverflow)?;
        let mut order = self.order.clone();
        let next = order.advance();
        let index = usize::from(next.seat.index());
        let count = self.history.turns_started()[index]
            .checked_add(1)
            .ok_or(TurnError::TurnOverflow)?;
        let mut next_pools = pools.clone();
        self.empty_rune_pools(&mut next_pools)?;
        self.priority.begin_turn(next.seat)?;
        self.order = order;
        self.turn = next_turn;
        self.history.set_turns_started(index, count);
        self.history.set_active_player(next.seat);
        self.phase = TurnPhase::Awaken;
        *pools = next_pools;
        Ok(next)
    }

    pub fn finish(&mut self, winner: SeatId) {
        self.winner = Some(winner);
        self.phase = TurnPhase::Finished;
        self.priority.end_match();
    }

    fn require(&self, phase: TurnPhase) -> Result<(), TurnError> {
        if self.phase == phase {
            Ok(())
        } else {
            Err(TurnError::WrongPhase(self.phase))
        }
    }

    fn quiet(&self) -> Result<(), TurnError> {
        let window = self.priority.window();
        if window == Window::BetweenTurns {
            Ok(())
        } else {
            Err(PriorityError::WrongWindow(window).into())
        }
    }
}

fn atomic<T>(
    world: &mut WorldState,
    apply: impl FnOnce(&mut WorldState) -> Result<T, TurnError>,
) -> Result<T, TurnError> {
    let mark = world.begin()?;
    match apply(world) {
        Ok(result) => {
            world.commit(mark)?;
            Ok(result)
        }
        Err(error) => {
            world.rollback(mark)?;
            Err(error)
        }
    }
}
