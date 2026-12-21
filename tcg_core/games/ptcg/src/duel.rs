//! Two-seat native reproduction match after the opening deal.

pub(crate) mod abilities;
mod battle;
pub(crate) use battle::counters::CounterPlay;
pub(crate) use battle::energy::{EnergyPlan, EnergyRule};
pub(crate) mod equipment;
mod evolution;
mod flow;
mod item;
pub(crate) mod special;
pub(crate) mod stadium;
#[cfg(test)]
mod standard_tests;
#[cfg(test)]
mod tests;

use std::{collections::BTreeMap, fmt};

use tcg_core::play::PlayError;
use tcg_core::{
    CardDefId, EntityId, EntityRef, IncarnationChange, Location, SeatId, SeatMask, WorldError,
    WorldState, ZoneId,
    choice::ChoiceSchema,
    observation::{
        ActionSpec, Ballot, CandidateAction, ObservationCache, ObservationError, ObservationView,
    },
    random::RngError,
};
use tcg_ir::vm::{Vm, VmError};
use tcg_pack::{ArchivedGamePack, PackView};

use super::printed::{CardRules, Pokemon};
use crate::{FirstMain, ReproductionPool, SetupEvent, SetupRandom, ZoneKind, Zones};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SEATS: [SeatId; 2] = [A, B];
const ALL: SeatMask = SeatMask::from_bits(3);
const CARDS: usize = 120;
const BENCH_LIMIT: usize = 5;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum DuelAction {
    Bench,
    Attach,
    PlayItem,
    Retreat,
    Attack,
    EndTurn,
    PayRetreatEnergy,
    TakePrize,
    Promote,
    PayItem,
    SearchPokemon,
    Evolve,
    AttackChoice,
    Ability,
    Equip,
    PlayStadium,
    DiscardFossil,
    UseStadium,
    TrainerAnswer,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DuelWindow {
    Main,
    RetreatCost,
    Prizes,
    Promote,
    ItemCost,
    ItemSearch,
    AttackChoice,
}

/// An answer addresses indices in the bound request. Card-backed options
/// remain opaque, and a prize option discloses only its position in that row.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DuelAnswer {
    Option(u16),
    Set(Vec<u16>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WinReason {
    AttackEffect,
    Prizes,
    NoPokemon,
    DeckOut,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DuelResult {
    pub winner: SeatId,
    pub reason: WinReason,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DuelProgress {
    AwaitingChoice {
        seat: SeatId,
        id: u32,
        window: DuelWindow,
    },
    Finished(DuelResult),
    TiebreakRequired,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DuelChoice<'a> {
    pub id: u32,
    pub window: DuelWindow,
    pub schema: ChoiceSchema,
    pub options: &'a [CandidateAction],
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DuelEvent<'a> {
    Setup(SetupEvent),
    ZoneMoved {
        seat: SeatId,
        from: ZoneKind,
        to: ZoneKind,
        count: u16,
        cards: Vec<CardDefId>,
    },
    EnergyAttached {
        seat: SeatId,
        energy: CardDefId,
        target: CardDefId,
    },
    PokemonEvolved {
        seat: SeatId,
        from: CardDefId,
        to: CardDefId,
    },
    PokemonRetreated {
        seat: SeatId,
        card: CardDefId,
    },
    Flip {
        seat: SeatId,
        heads: bool,
    },
    AttackDeclared {
        seat: SeatId,
        card: CardDefId,
        attack: &'a str,
    },
    AbilityUsed {
        seat: SeatId,
        card: CardDefId,
        ability: &'a str,
    },
    DamageDealt {
        target: CardDefId,
        damage: u16,
    },
    Healed {
        target: CardDefId,
        amount: u16,
    },
    PokemonKnockedOut {
        seat: SeatId,
        card: CardDefId,
    },
    PrizesTaken {
        seat: SeatId,
        count: u16,
        cards: Vec<CardDefId>,
    },
    PokemonPromoted {
        seat: SeatId,
        card: CardDefId,
    },
    PokemonCheckup {
        after: SeatId,
    },
    TurnStarted {
        seat: SeatId,
        turn: u16,
    },
    CardsRevealed {
        cards: Vec<CardDefId>,
    },
    DeckShuffled(SeatId),
    HandShuffled(SeatId),
    Finished(DuelResult),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DuelObservation<'a, 'p> {
    pub board: ObservationView<'a>,
    pub first_player: SeatId,
    pub active_player: SeatId,
    pub turn: u16,
    pub attached: bool,
    pub retreated: bool,
    pub supported: bool,
    pub trainer_labels: Vec<String>,
    pub shown_prizes: Vec<(SeatId, u16, CardDefId)>,
    pub status: Vec<(tcg_core::observation::OpaqueHandle, Vec<&'static str>)>,
    pub choice: Option<DuelChoice<'a>>,
    pub backs: Vec<(ZoneId, u16)>,
    pub damage: Vec<(tcg_core::observation::OpaqueHandle, u16)>,
    /// Current public stats and the tool on each top card in play.
    pub field_stats: Vec<equipment::FieldStats>,
    pub bench_limits: [usize; 2],
    /// Both endpoints are public handles local to the receiver.
    pub attached_energy: Vec<(
        tcg_core::observation::OpaqueHandle,
        tcg_core::observation::OpaqueHandle,
    )>,
    /// Public top card, followed by the cards underneath from newest to oldest.
    pub evolution_stacks: Vec<(
        tcg_core::observation::OpaqueHandle,
        Vec<tcg_core::observation::OpaqueHandle>,
    )>,
    pub events: Vec<DuelEvent<'p>>,
}

#[derive(Debug)]
pub enum DuelError {
    InvalidSeat(SeatId),
    InvalidChoice,
    IncorrectPack,
    InvalidCard(CardDefId),
    InvalidWorld,
    World(WorldError),
    Observation(ObservationError),
    Random(RngError),
    Payment(PlayError),
    Effect(VmError),
    CounterExhausted,
}

impl fmt::Display for DuelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSeat(seat) => write!(f, "no Pokémon duel seat {}", seat.index()),
            Self::InvalidChoice => f.write_str("choice is invalid for this Pokémon duel request"),
            Self::IncorrectPack => {
                f.write_str("the opening and duel must use the same Expanded pack")
            }
            Self::InvalidCard(card) => {
                write!(f, "invalid Pokemon rules data for definition {}", card.0)
            }
            Self::InvalidWorld => f.write_str("the trusted duel world is inconsistent"),
            Self::World(error) => error.fmt(f),
            Self::Observation(error) => error.fmt(f),
            Self::Random(error) => error.fmt(f),
            Self::Payment(error) => error.fmt(f),
            Self::Effect(error) => error.fmt(f),
            Self::CounterExhausted => f.write_str("duel counter exhausted"),
        }
    }
}

impl std::error::Error for DuelError {}

impl From<WorldError> for DuelError {
    fn from(value: WorldError) -> Self {
        Self::World(value)
    }
}

impl From<ObservationError> for DuelError {
    fn from(value: ObservationError) -> Self {
        Self::Observation(value)
    }
}

impl From<RngError> for DuelError {
    fn from(value: RngError) -> Self {
        Self::Random(value)
    }
}

impl From<PlayError> for DuelError {
    fn from(value: PlayError) -> Self {
        Self::Payment(value)
    }
}

impl From<VmError> for DuelError {
    fn from(value: VmError) -> Self {
        Self::Effect(value)
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Main,
    ItemCost(EntityRef),
    ResolveItem,
    ItemSearch(u64),
    RetreatEnergy {
        active: EntityId,
        target: EntityId,
        cost: u8,
    },
    Prizes(SeatId, u8),
    Promote(SeatId),
    AfterAttack(crate::combat::Technique),
    AbilityChoice(EntityId, abilities::Ability),
    StadiumChoice(stadium::Stadium),
    BenchCut(bool),
    EquipmentChoice(equipment::EquipmentChoice),
    Checkup,
    NextTurn,
    Tiebreak,
    Draw,
    Finished(DuelResult),
}

#[derive(Clone, Copy)]
struct Turn {
    actor: SeatId,
    number: u16,
    phase: Phase,
    attached: bool,
    retreated: bool,
    supported: bool,
    stadium_played: bool,
    stadium_used: bool,
    cavern_owner: SeatId,
    rocket_supporter: bool,
    hourglass_used: bool,
    trainer_heads: Option<u16>,
    trainer: item::TrainerEffects,
    last_knockout: [u16; 2],
    last_rocket_knockout: [u16; 2],
    next_choice: u32,
}

#[derive(Clone, Copy, Debug)]
enum Decision {
    Bench(EntityId),
    Evolve {
        card: EntityId,
        target: EntityId,
    },
    Attach {
        card: EntityId,
        target: EntityId,
    },
    Equip {
        card: EntityId,
        target: EntityId,
    },
    Retreat {
        source: EntityId,
        target: EntityId,
    },
    Attack {
        source: EntityId,
        index: u16,
    },
    Ability {
        source: EntityId,
        target: EntityId,
    },
    PlayItem(EntityId),
    PlayStadium(EntityId),
    UseStadium(EntityId),
    DiscardFossil {
        card: EntityId,
        replacement: Option<EntityId>,
    },
    ItemPayment(EntityRef),
    Search(EntityRef),
    TrainerAnswer(u16),
    EndTurn,
    Energy(EntityId),
    Prize {
        card: EntityId,
        position: u16,
    },
    Promote(EntityId),
    AttackChoice(EntityId),
    Mode(Option<EntityId>, u16),
    Cut(EntityId),
    BlindCard(EntityId, u16),
}

#[derive(Clone)]
struct Pending {
    seat: SeatId,
    id: u32,
    window: DuelWindow,
    schema: ChoiceSchema,
    decisions: Vec<Decision>,
    actions: Vec<ActionSpec>,
}

#[derive(Clone, Copy, Default)]
struct EnergyEdge(u16);

impl EnergyEdge {
    fn new(host: EntityId, order: usize) -> Self {
        debug_assert!(usize::from(host.0) < CARDS && order < CARDS);
        Self((host.0 + 1) | ((order as u16) << 8))
    }

    fn host(self) -> Option<EntityId> {
        (self.0 & 255).checked_sub(1).map(EntityId)
    }

    fn order(self) -> u16 {
        self.0 >> 8
    }
}

#[derive(Clone)]
struct Notice<'a> {
    event: DuelEvent<'a>,
    viewers: SeatMask,
}

pub struct Duel<'p, R> {
    pack: &'p ArchivedGamePack,
    pool: ReproductionPool<'p>,
    rules: BTreeMap<CardDefId, CardRules<'p>>,
    without_abilities: BTreeMap<CardDefId, Pokemon<'p>>,
    world: WorldState,
    zones: Zones,
    random: R,
    first: SeatId,
    turn: Turn,
    pending: Option<Pending>,
    energy: [EnergyEdge; CARDS],
    tools: [Option<EntityId>; CARDS],
    extra_tools: [[Option<EntityId>; 3]; CARDS],
    evolution: evolution::EvolutionState,
    combat: battle::Combat,
    ability_turn: [u16; CARDS],
    damage: [u16; CARDS],
    known: [SeatMask; CARDS],
    item: Option<Vm<'p>>,
    item_programs: BTreeMap<CardDefId, item::ItemProgram<'p>>,
    zone_symbols: item::ZoneSymbols,
    views: [Box<ObservationCache>; 2],
    events: Vec<Notice<'p>>,
}

impl<'p, R: SetupRandom> Duel<'p, R> {
    pub fn from_first_main(
        first: FirstMain<'p, R>,
        view: &PackView<'p>,
    ) -> Result<Self, DuelError> {
        if first.pool.content_sha256() != view.header.content_sha256 {
            return Err(DuelError::IncorrectPack);
        }
        if first.world.seat_count() != 2
            || !SEATS.contains(&first.player)
            || first.world.entities().count() != CARDS
            || first
                .world
                .entities()
                .any(|(id, _)| entity_index(id) >= CARDS)
        {
            return Err(DuelError::InvalidWorld);
        }
        let mut rules = BTreeMap::new();
        for (_, object) in first.world.entities() {
            if let std::collections::btree_map::Entry::Vacant(entry) =
                rules.entry(object.definition)
            {
                let id = object.definition;
                let card = view
                    .body
                    .cards
                    .get(id.0 as usize)
                    .ok_or(DuelError::InvalidCard(id))?;
                let name = first.pool.name(id).ok_or(DuelError::InvalidCard(id))?;
                entry.insert(
                    CardRules::from_archive(view.body, card, name)
                        .ok_or(DuelError::InvalidCard(id))?,
                );
            }
        }
        let zone_symbols = item::ZoneSymbols::from_archive(view.body)?;
        let without_abilities = rules
            .iter()
            .filter_map(|(&id, rule)| {
                let CardRules::Pokemon(p) = rule else {
                    return None;
                };
                if p.ability == abilities::Ability::None {
                    return None;
                }
                let mut copy = p.clone();
                copy.ability = abilities::Ability::None;
                Some((id, copy))
            })
            .collect();
        let item_programs = rules
            .iter()
            .filter(|(_, rule)| {
                matches!(
                    rule,
                    CardRules::Item | CardRules::Fossil(_) | CardRules::Supporter
                )
            })
            .map(|(&id, _)| Ok((id, item::ItemProgram::load(view.body, id)?)))
            .collect::<Result<_, DuelError>>()?;
        let FirstMain {
            pool,
            world,
            zones,
            random,
            player,
            observations,
            setup_events,
        } = first;
        Ok(Self {
            pack: view.body,
            without_abilities,
            pool,
            rules,
            world,
            zones,
            random,
            first: player,
            turn: Turn {
                actor: player,
                number: 1,
                phase: Phase::Main,
                attached: false,
                retreated: false,
                supported: false,
                stadium_played: false,
                stadium_used: false,
                cavern_owner: A,
                rocket_supporter: false,
                hourglass_used: false,
                trainer_heads: None,
                trainer: item::TrainerEffects::default(),
                last_knockout: [0; 2],
                last_rocket_knockout: [0; 2],
                next_choice: 0,
            },
            pending: None,
            energy: [EnergyEdge::default(); CARDS],
            tools: [None; CARDS],
            extra_tools: [[None; 3]; CARDS],
            evolution: evolution::EvolutionState::default(),
            combat: battle::Combat::default(),
            ability_turn: [0; CARDS],
            damage: [0; CARDS],
            known: [SeatMask::EMPTY; CARDS],
            item: None,
            item_programs,
            zone_symbols,
            views: observations.map(Box::new),
            events: setup_events
                .into_iter()
                .map(|(event, private_seat)| Notice {
                    event: DuelEvent::Setup(event),
                    viewers: private_seat.map_or(ALL, SeatMask::one),
                })
                .collect(),
        })
    }

    pub fn card_key(&self, definition: CardDefId) -> Option<&'p str> {
        self.pool.key(definition)
    }

    pub fn attack_name(&self, definition: CardDefId, index: u16) -> Option<&'p str> {
        let CardRules::Pokemon(card) = self.rules.get(&definition)? else {
            return None;
        };
        card.attacks
            .get(usize::from(index))
            .map(|attack| attack.name)
    }

    pub const fn zones(&self) -> Zones {
        self.zones
    }

    pub fn ability_name(&self, definition: CardDefId) -> Option<&'p str> {
        match self.rules.get(&definition)? {
            CardRules::Pokemon(card) | CardRules::Fossil(card) => card.ability_name,
            _ => None,
        }
    }

    pub fn observe(&self, viewer: SeatId) -> Result<DuelObservation<'_, 'p>, DuelError> {
        let cache = self
            .views
            .get(index(viewer))
            .ok_or(DuelError::InvalidSeat(viewer))?;
        let board = cache.observe_view();
        let choice = self
            .pending
            .as_ref()
            .filter(|pending| pending.seat == viewer)
            .zip(board.candidates)
            .map(|(pending, options)| DuelChoice {
                id: pending.id,
                window: pending.window,
                schema: pending.schema,
                options,
            });
        let checked_cards: Vec<_> = board
            .cards
            .iter()
            .filter_map(|card| {
                cache
                    .resolve_handle(&self.world, card.handle)
                    .map(|reference| (reference, card.handle))
            })
            .collect();
        let damage = checked_cards
            .iter()
            .filter_map(|&(reference, handle)| {
                let amount = self.damage[entity_index(reference.entity)];
                (amount > 0).then_some((handle, amount))
            })
            .collect();
        let attached_energy = checked_cards
            .iter()
            .filter_map(|&(reference, handle)| {
                let host = self.energy[entity_index(reference.entity)].host()?;
                let target = checked_cards
                    .iter()
                    .find(|(reference, _)| reference.entity == host)?;
                Some((handle, target.1))
            })
            .collect();
        let shown_prizes = self.shown_prizes()?;
        let backs = board
            .zones
            .iter()
            .filter(|zone| zone.kind == ZoneKind::Prize as u8)
            .flat_map(|zone| (0..zone.total).map(move |slot| (zone.zone, slot)))
            .filter(|&(zone, slot)| {
                !shown_prizes.iter().any(|&(owner, pos, _)| {
                    pos == slot && self.zones.get(owner, ZoneKind::Prize) == Some(zone)
                })
            })
            .collect();
        Ok(DuelObservation {
            board,
            field_stats: self.field_stats(&checked_cards)?,
            bench_limits: SEATS.map(|seat| self.bench_limit(seat)),
            first_player: self.first,
            active_player: self.turn.actor,
            turn: self.turn.number,
            attached: self.turn.attached,
            retreated: self.turn.retreated,
            supported: self.turn.supported,
            trainer_labels: self.trainer_labels(viewer)?,
            shown_prizes,
            status: checked_cards
                .iter()
                .filter_map(|(reference, h)| {
                    let states = self.combat.conditions[entity_index(reference.entity)]
                        .labels(self.turn.number);
                    (!states.is_empty()).then_some((*h, states))
                })
                .collect(),
            choice,
            backs,
            damage,
            attached_energy,
            evolution_stacks: self.evolution.visible_stacks(&checked_cards),
            events: self
                .events
                .iter()
                .filter_map(|notice| notice.project(viewer))
                .collect(),
        })
    }

    pub fn advance(&mut self) -> Result<DuelProgress, DuelError> {
        if let Some(progress) = self.progress() {
            return Ok(progress);
        }
        self.transact(|duel| {
            loop {
                duel.advance_phase()?;
                if let Some(progress) = duel.progress() {
                    return Ok(progress);
                }
            }
        })
    }

    pub fn submit(&mut self, seat: SeatId, id: u32, answer: DuelAnswer) -> Result<(), DuelError> {
        let pending = self
            .pending
            .as_ref()
            .filter(|pending| pending.seat == seat && pending.id == id)
            .ok_or(DuelError::InvalidChoice)?;
        let decisions = match (pending.schema, answer) {
            (ChoiceSchema::Option, DuelAnswer::Option(index)) => vec![
                *pending
                    .decisions
                    .get(usize::from(index))
                    .ok_or(DuelError::InvalidChoice)?,
            ],
            (ChoiceSchema::Set { min, max }, DuelAnswer::Set(mut indices)) => {
                if !(usize::from(min)..=usize::from(max)).contains(&indices.len()) {
                    return Err(DuelError::InvalidChoice);
                }
                indices.sort_unstable();
                if indices.windows(2).any(|pair| pair[0] == pair[1]) {
                    return Err(DuelError::InvalidChoice);
                }
                indices
                    .into_iter()
                    .map(|index| {
                        pending
                            .decisions
                            .get(usize::from(index))
                            .copied()
                            .ok_or(DuelError::InvalidChoice)
                    })
                    .collect::<Result<_, _>>()?
            }
            _ => return Err(DuelError::InvalidChoice),
        };
        if let Phase::ItemCost(source) = self.turn.phase {
            return self.pay_item(seat, source, &decisions);
        }
        // Vibrating Fist checks the declaration exactly once, before any
        // discard cost, per-turn limit or equipment placement takes effect.
        if self.combat.history.shaken == self.turn.number
            && let (
                Phase::Main,
                [
                    Decision::PlayItem(id)
                    | Decision::PlayStadium(id)
                    | Decision::Equip { card: id, .. },
                ],
            ) = (self.turn.phase, decisions.as_slice())
            && !self.transact(|duel| {
                if duel.flip(seat)? {
                    return Ok(true);
                }
                duel.pending = None;
                duel.known[entity_index(*id)] = SeatMask::EMPTY;
                duel.move_cards(seat, ZoneKind::Hand, ZoneKind::Discard, &[*id])?;
                Ok(false)
            })?
        {
            return Ok(());
        }
        // The play lane owns its payment savepoint, even for zero-cost plays.
        if let (Phase::Main, [Decision::PlayItem(card)]) = (self.turn.phase, decisions.as_slice())
            && !self.item_requires_payment(*card)?
        {
            let source = self
                .world
                .bind_entity(*card)
                .ok_or(DuelError::InvalidWorld)?;
            return self.pay_item(seat, source, &[]);
        }
        self.transact(|duel| {
            duel.pending = None;
            duel.accept(seat, &decisions)
        })
    }

    fn transact<T>(
        &mut self,
        step: impl FnOnce(&mut Self) -> Result<T, DuelError>,
    ) -> Result<T, DuelError> {
        let mark = self.world.begin()?;
        let turn = self.turn;
        let pending = self.pending.clone();
        let energy = self.energy;
        let tools = self.tools;
        let extra_tools = self.extra_tools;
        let evolution = self.evolution.clone();
        let combat = self.combat;
        let ability_turn = self.ability_turn;
        let damage = self.damage;
        let known = self.known;
        let item = self.item.clone();
        let random = self.random.clone();
        let events = self.events.len();
        let result = step(self);
        if result.is_ok() {
            self.world.commit(mark)?;
        } else {
            self.world.rollback(mark)?;
            self.turn = turn;
            self.pending = pending;
            self.energy = energy;
            self.tools = tools;
            self.extra_tools = extra_tools;
            self.evolution = evolution;
            self.combat = combat;
            self.ability_turn = ability_turn;
            self.damage = damage;
            self.known = known;
            self.item = item;
            self.random = random;
            self.events.truncate(events);
        }
        self.refresh()?;
        result
    }

    fn progress(&self) -> Option<DuelProgress> {
        if matches!(self.turn.phase, Phase::Tiebreak) {
            return Some(DuelProgress::TiebreakRequired);
        }
        if let Phase::Finished(result) = self.turn.phase {
            Some(DuelProgress::Finished(result))
        } else {
            self.pending
                .as_ref()
                .map(|pending| DuelProgress::AwaitingChoice {
                    seat: pending.seat,
                    id: pending.id,
                    window: pending.window,
                })
        }
    }

    fn offer(
        &mut self,
        seat: SeatId,
        window: DuelWindow,
        schema: ChoiceSchema,
        decisions: Vec<Decision>,
    ) -> Result<(), DuelError> {
        let id = self
            .turn
            .next_choice
            .checked_add(1)
            .ok_or(DuelError::CounterExhausted)?;
        self.turn.next_choice = id;
        let actions = decisions
            .iter()
            .map(|&decision| decision.project(&self.world))
            .collect::<Result<_, _>>()?;
        self.pending = Some(Pending {
            seat,
            id,
            window,
            schema,
            decisions,
            actions,
        });
        Ok(())
    }

    fn refresh(&mut self) -> Result<(), DuelError> {
        let ballot = self.pending.as_ref().map(|pending| Ballot {
            active: pending.seat,
            schema: pending.schema,
            actions: &pending.actions,
        });
        let search = matches!(
            self.turn.phase,
            Phase::ItemSearch(_)
                | Phase::EquipmentChoice(
                    equipment::EquipmentChoice::Evolution { .. } | equipment::EquipmentChoice::Hope
                )
                | Phase::AbilityChoice(_, abilities::Ability::Search(..))
                | Phase::AbilityChoice(_, abilities::Ability::AfterDamage(1 | 3))
                | Phase::StadiumChoice(
                    stadium::Stadium::Mesagoza
                        | stadium::Stadium::Artazon
                        | stadium::Stadium::Store
                        | stadium::Stadium::Spikemuth
                )
                | Phase::AfterAttack(crate::combat::Technique::EnergyPick(_))
                | Phase::AfterAttack(
                    crate::combat::Technique::Call(_)
                        | crate::combat::Technique::Modes(_)
                        | crate::combat::Technique::SelectEffect(
                            crate::combat::Effect::Transform,
                            _
                        )
                        | crate::combat::Technique::Growing(..)
                        | crate::combat::Technique::OrderTop(..)
                        | crate::combat::Technique::StackCards
                        | crate::combat::Technique::SearchEffect(..)
                        | crate::combat::Technique::Find(..)
                        | crate::combat::Technique::Charge(..)
                        | crate::combat::Technique::Evolve
                        | crate::combat::Technique::CallSteven(_)
                        | crate::combat::Technique::AllocateEnergy(crate::combat::Distribution {
                            from: ZoneKind::Deck,
                            ..
                        })
                )
        );
        for view in &mut self.views {
            view.rebuild(&self.world, ballot, |seat, target, _, zone| {
                let known = self.known[entity_index(target.entity)].contains(seat);
                let visible = match zone.kind {
                    kind if kind == ZoneKind::Deck as u8 => search && known,
                    kind if kind == ZoneKind::Hand as u8 => known,
                    _ => false,
                };
                visible.then_some(true)
            })?;
        }
        Ok(())
    }

    fn emit(&mut self, event: DuelEvent<'p>) {
        // This history includes effect knockouts, unlike attack-damage bonuses.
        if let DuelEvent::PokemonKnockedOut { seat, card } = event
            && seat != self.turn.actor
            && !matches!(self.turn.phase, Phase::Checkup)
        {
            self.turn.last_knockout[index(seat)] = self.turn.number;
            if self
                .pool
                .name(card)
                .is_some_and(|name| name.starts_with("火箭队的"))
            {
                self.turn.last_rocket_knockout[index(seat)] = self.turn.number;
            }
        }
        self.events.push(Notice {
            event,
            viewers: ALL,
        });
    }

    fn move_cards(
        &mut self,
        seat: SeatId,
        from: ZoneKind,
        to: ZoneKind,
        cards: &[EntityId],
    ) -> Result<(), DuelError> {
        if from == ZoneKind::Deck
            && to == ZoneKind::Discard
            && seat != self.turn.actor
            && self.blocks_enemy_mill(seat)?
        {
            return Ok(());
        }
        if from == ZoneKind::Discard
            && matches!(to, ZoneKind::Deck | ZoneKind::Hand)
            && cards.iter().any(|&id| {
                matches!(
                    self.card_rule(id),
                    Ok(CardRules::Stadium(stadium::Stadium::Neutral))
                )
            })
        {
            let allowed = cards
                .iter()
                .copied()
                .filter(|&id| {
                    !matches!(
                        self.card_rule(id),
                        Ok(CardRules::Stadium(stadium::Stadium::Neutral))
                    )
                })
                .collect::<Vec<_>>();
            return self.move_cards(seat, from, to, &allowed);
        }
        if cards.is_empty() {
            return Ok(());
        }
        let source = self.zones.get(seat, from).ok_or(DuelError::InvalidWorld)?;
        let zone = self.zones.get(seat, to).ok_or(DuelError::InvalidWorld)?;
        let first_slot = self
            .world
            .members(zone)
            .ok_or(DuelError::InvalidWorld)?
            .len();
        for (next, &card) in (first_slot..).zip(cards) {
            if self.world.locate(card).map(|location| location.zone) != Some(source) {
                return Err(DuelError::InvalidWorld);
            }
            self.world.move_entity(
                card,
                Location {
                    zone,
                    slot: next as u16,
                },
                IncarnationChange::Preserve,
            )?;
            self.evolution.moved(card, from, to, self.turn.number);
            if from == ZoneKind::Prize || to == ZoneKind::Prize {
                self.known[entity_index(card)] = SeatMask::EMPTY;
            }
            if !matches!(from, ZoneKind::Active | ZoneKind::Bench)
                && matches!(to, ZoneKind::Active | ZoneKind::Bench)
            {
                self.ability_turn[entity_index(card)] = 0;
                self.combat.promoted[entity_index(card)] = 0;
                self.combat.healed[entity_index(card)] = 0;
            }
            if from == ZoneKind::Bench && to == ZoneKind::Active {
                self.combat.promoted[entity_index(card)] = self.turn.number;
                if self.turn.actor == seat {
                    self.promotion_ability(seat, card)?;
                }
            }
            if from == ZoneKind::Active && to != ZoneKind::Active {
                let hero = to == ZoneKind::Bench
                    && seat == self.turn.actor
                    && self.pokemon(card)?.ability == abilities::Ability::Search(1, 40);
                self.combat.conditions[entity_index(card)] = Default::default();
                self.combat.conditions[entity_index(card)].arrival = hero;
            }
        }
        let (definitions, viewers) = match to {
            ZoneKind::Deck | ZoneKind::Prize => (Vec::new(), ALL),
            ZoneKind::Hand => (
                self.definitions(cards)?,
                cards.iter().fold(ALL, |audience, &card| {
                    SeatMask::from_bits(
                        audience.bits()
                            & self.known[entity_index(card)]
                                .union(SeatMask::one(seat))
                                .bits(),
                    )
                }),
            ),
            _ => (self.definitions(cards)?, ALL),
        };
        self.events.push(Notice {
            event: DuelEvent::ZoneMoved {
                seat,
                from,
                to,
                count: cards.len() as u16,
                cards: definitions,
            },
            viewers,
        });
        Ok(())
    }

    fn members(&self, seat: SeatId, kind: ZoneKind) -> &[EntityId] {
        self.world
            .members(self.zones.get(seat, kind).expect("duel seats fixed"))
            .expect("validated duel zone")
    }

    fn definition(&self, card: EntityId) -> Result<CardDefId, DuelError> {
        Ok(self
            .world
            .entity(card)
            .ok_or(DuelError::InvalidWorld)?
            .definition)
    }

    fn definitions(&self, cards: &[EntityId]) -> Result<Vec<CardDefId>, DuelError> {
        cards.iter().map(|&card| self.definition(card)).collect()
    }

    fn card_rule(&self, card: EntityId) -> Result<&CardRules<'p>, DuelError> {
        let id = self.definition(card)?;
        self.rules.get(&id).ok_or(DuelError::InvalidCard(id))
    }

    fn is_fossil(&self, card: EntityId) -> bool {
        matches!(self.card_rule(card), Ok(CardRules::Fossil(_)))
    }

    fn pokemon(&self, card: EntityId) -> Result<&Pokemon<'p>, DuelError> {
        if let Some(suppressed) = self.without_abilities.get(&self.definition(card)?)
            && self.ability_suppressed(card)?
        {
            return Ok(suppressed);
        }
        self.pokemon_raw(card)
    }
    fn pokemon_raw(&self, card: EntityId) -> Result<&Pokemon<'p>, DuelError> {
        match self.card_rule(card)? {
            CardRules::Pokemon(p) => Ok(p),
            CardRules::Fossil(p)
                if SEATS
                    .into_iter()
                    .any(|seat| self.field_cards(seat).any(|id| id == card)) =>
            {
                Ok(p)
            }
            _ => Err(DuelError::InvalidWorld),
        }
    }

    fn active(&self, seat: SeatId) -> Result<EntityId, DuelError> {
        let [card] = self.members(seat, ZoneKind::Active) else {
            return Err(DuelError::InvalidWorld);
        };
        Ok(*card)
    }

    fn attached(&self, seat: SeatId, host: EntityId) -> Vec<EntityId> {
        let mut attached: Vec<_> = self
            .members(seat, ZoneKind::Attached)
            .iter()
            .copied()
            .filter(|&card| self.energy[entity_index(card)].host() == Some(host))
            .collect();
        attached.sort_by_key(|&card| self.energy[entity_index(card)].order());
        attached
    }
}

impl<'p> Notice<'p> {
    fn project(&self, viewer: SeatId) -> Option<DuelEvent<'p>> {
        if matches!(self.event, DuelEvent::CardsRevealed { .. }) && !self.viewers.contains(viewer) {
            return None;
        }
        let mut event = self.event.clone();
        if !self.viewers.contains(viewer) {
            match &mut event {
                DuelEvent::Setup(
                    SetupEvent::ZoneMoved { cards, .. } | SetupEvent::SetupPlaced { cards, .. },
                )
                | DuelEvent::ZoneMoved { cards, .. }
                | DuelEvent::PrizesTaken { cards, .. } => cards.clear(),
                _ => {}
            }
        }
        Some(event)
    }
}

impl Decision {
    fn project(self, world: &WorldState) -> Result<ActionSpec, DuelError> {
        let entity = |card| {
            world
                .bind_entity(card)
                .map(Some)
                .ok_or(DuelError::InvalidWorld)
        };
        let (kind, subject, target, aux) = match self {
            Self::Bench(card) => (DuelAction::Bench, entity(card)?, None, 0),
            Self::PlayStadium(card) => (DuelAction::PlayStadium, entity(card)?, None, 0),
            Self::UseStadium(card) => (DuelAction::UseStadium, entity(card)?, None, 0),
            Self::DiscardFossil { card, replacement } => {
                let last = replacement.is_none()
                    && world
                        .locate(card)
                        .and_then(|loc| world.zone(loc.zone))
                        .is_some_and(|zone| zone.kind == ZoneKind::Active as u8);
                (
                    DuelAction::DiscardFossil,
                    entity(card)?,
                    replacement.map(entity).transpose()?.flatten(),
                    u16::from(last),
                )
            }
            Self::Equip { card, target } => (DuelAction::Equip, entity(card)?, entity(target)?, 0),
            Self::Evolve { card, target } => {
                (DuelAction::Evolve, entity(card)?, entity(target)?, 0)
            }
            Self::Attach { card, target } => {
                (DuelAction::Attach, entity(card)?, entity(target)?, 0)
            }
            Self::Retreat { source, target } => {
                (DuelAction::Retreat, entity(source)?, entity(target)?, 0)
            }
            Self::Attack { source, index } => (DuelAction::Attack, entity(source)?, None, index),
            Self::Ability { source, target } => {
                (DuelAction::Ability, entity(source)?, entity(target)?, 0)
            }
            Self::PlayItem(card) => (DuelAction::PlayItem, entity(card)?, None, 0),
            Self::ItemPayment(card) => (DuelAction::PayItem, Some(card), None, 0),
            Self::Search(card) => (DuelAction::SearchPokemon, Some(card), None, 0),
            Self::TrainerAnswer(value) => (DuelAction::TrainerAnswer, None, None, value),
            Self::EndTurn => (DuelAction::EndTurn, None, None, 0),
            Self::Energy(card) => (DuelAction::PayRetreatEnergy, entity(card)?, None, 0),
            Self::Prize { position, .. } => (DuelAction::TakePrize, None, None, position),
            Self::AttackChoice(card) => (DuelAction::AttackChoice, entity(card)?, None, 0),
            Self::Mode(card, aux) => (
                DuelAction::AttackChoice,
                card.map(entity).transpose()?.flatten(),
                None,
                aux,
            ),
            Self::Cut(card) => (DuelAction::AttackChoice, entity(card)?, None, u16::MAX),
            Self::BlindCard(_, slot) => (DuelAction::AttackChoice, None, None, slot + 1),
            Self::Promote(card) => (DuelAction::Promote, entity(card)?, None, 0),
        };
        Ok(ActionSpec {
            kind: kind as u16,
            subject,
            target,
            aux,
            ..ActionSpec::default()
        })
    }
}

fn index(seat: SeatId) -> usize {
    usize::from(seat.index())
}
fn opponent(seat: SeatId) -> SeatId {
    SEATS[1 - index(seat)]
}
fn entity_index(entity: EntityId) -> usize {
    usize::from(entity.0)
}
