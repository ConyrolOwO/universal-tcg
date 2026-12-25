//! Constructed duel setup and the opening turn's handoff to the match host.

use std::{collections::BTreeMap, fmt};

use tcg_core::{
    CardDefId, EntityId, EntityRef, EntityState, IncarnationChange, Location, SeatId, SeatMask,
    WorldError, WorldState, ZoneId, ZoneSpec,
    choice::ChoiceSchema,
    deck_validator::{DeckViolation, LegalityPolicy, ResolvedDeck},
    observation::{
        ActionSpec, Ballot, CandidateAction, ObservationCache, ObservationError, ObservationView,
        ObservedCard, OpaqueHandle,
    },
    random::{RngError, RngSource, shuffle, uniform_below},
};
use tcg_pack::{ArchivedGamePack, DeckSpec, PackView};

use crate::{
    deck::{constructed_validator_with_policy, validate_constructed_with},
    pack_symbol,
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SEATS: [SeatId; 2] = [A, B];
const EVERYONE: SeatMask = SeatMask::from_bits(3);
const OPENING_DRAW: usize = 4;
const MULLIGAN_SCHEMA: ChoiceSchema = ChoiceSchema::Set { min: 0, max: 2 };
const MULLIGAN_REQUEST: u32 = 1;
pub const MULLIGAN_ACTION: u16 = 1;
pub const READY: u8 = 0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum SeatZone {
    Deck,
    RuneDeck,
    Hand,
    Mulligan,
    Base,
    Runes,
    Trash,
    Banish,
    Legend,
    Champion,
    BattlefieldReserve,
    Chain,
}

impl SeatZone {
    const ALL: [Self; 12] = [
        Self::Deck,
        Self::RuneDeck,
        Self::Hand,
        Self::Mulligan,
        Self::Base,
        Self::Runes,
        Self::Trash,
        Self::Banish,
        Self::Legend,
        Self::Champion,
        Self::BattlefieldReserve,
        Self::Chain,
    ];

    const fn kind(self) -> &'static str {
        match self {
            Self::Deck => "deck",
            Self::RuneDeck => "rune_deck",
            Self::Hand => "hand",
            Self::Mulligan => "mulligan",
            Self::Base => "base",
            Self::Runes => "runes",
            Self::Trash => "trash",
            Self::Banish => "banish",
            Self::Legend => "legend",
            Self::Champion => "champion",
            Self::BattlefieldReserve => "battlefield_reserve",
            Self::Chain => "chain",
        }
    }

    const fn visibility(self, owner: SeatId) -> SeatMask {
        match self {
            Self::Deck | Self::RuneDeck => SeatMask::EMPTY,
            Self::Hand | Self::Mulligan | Self::BattlefieldReserve => SeatMask::one(owner),
            _ => EVERYONE,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Zones {
    /// Unit locations in the order battlefield.1, battlefield.2.
    pub fields: [ZoneId; 2],
    /// Public zone containing the two printed battlefield objects.
    pub battlefield_cards: ZoneId,
    /// Facedown locations paired by index with the unit locations.
    pub concealed: [ZoneId; 2],
    seats: [[ZoneId; SeatZone::ALL.len()]; 2],
}

impl Zones {
    pub fn owned(self, seat: SeatId, zone: SeatZone) -> Option<ZoneId> {
        self.seats
            .get(usize::from(seat.index()))
            .map(|zones| zones[zone as usize])
    }

    pub fn additional_battlefield(self, world: &WorldState) -> Option<ZoneId> {
        let first_extra = self.concealed[1].0.checked_add(1)?;
        if world.zone_count() <= first_extra {
            return None;
        }
        let kind = world.zone(self.fields[0])?.kind;
        (first_extra..world.zone_count()).map(ZoneId).find(|&site| {
            world
                .zone(site)
                .is_some_and(|spec| spec.kind == kind && spec.owner.is_none())
        })
    }

    pub fn active_battlefields(self, world: &WorldState) -> impl Iterator<Item = ZoneId> + use<> {
        self.fields
            .into_iter()
            .chain(self.additional_battlefield(world))
    }

    pub fn is_battlefield(self, world: &WorldState, site: ZoneId) -> bool {
        self.fields.contains(&site) || self.additional_battlefield(world) == Some(site)
    }

    pub(crate) fn concealed_at(self, world: &WorldState, site: ZoneId) -> Option<ZoneId> {
        if let Some(index) = self.fields.iter().position(|&field| field == site) {
            return Some(self.concealed[index]);
        }
        let extra = self.additional_battlefield(world)?;
        let concealed = ZoneId(extra.0.checked_add(1)?);
        (extra == site && world.zone(concealed)?.kind == world.zone(self.concealed[0])?.kind)
            .then_some(concealed)
    }

    pub(crate) fn is_concealed(self, world: &WorldState, zone: ZoneId) -> bool {
        self.concealed.contains(&zone)
            || self
                .additional_battlefield(world)
                .and_then(|site| self.concealed_at(world, site))
                == Some(zone)
    }

    fn get(self, seat: SeatId, zone: SeatZone) -> ZoneId {
        self.seats[usize::from(seat.index())][zone as usize]
    }

    fn count_visible(self, viewer: SeatId, zone: ZoneId) -> bool {
        zone != self.get(other(viewer), SeatZone::BattlefieldReserve)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SelectedBattlefield {
    pub site: ZoneId,
    pub card: EntityRef,
    pub definition: CardDefId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpeningProgress {
    Mulligan { actor: SeatId, request_id: u32 },
    Beginning { active: SeatId },
    FirstMain { active: SeatId },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpeningPhase {
    Mulligan,
    Beginning,
    Main,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VisibleFaces {
    definitions: [CardDefId; OPENING_DRAW],
    count: usize,
}

impl Default for VisibleFaces {
    fn default() -> Self {
        Self {
            definitions: [CardDefId(0); OPENING_DRAW],
            count: 0,
        }
    }
}

impl VisibleFaces {
    pub fn as_slice(&self) -> &[CardDefId] {
        &self.definitions[..self.count]
    }
}

#[cfg(test)]
pub(crate) mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OpeningEvent {
    ZoneShuffled(ZoneId),
    ZoneMoved {
        from: ZoneId,
        to: ZoneId,
        count: u8,
        faces: VisibleFaces,
    },
    BattlefieldsSelected([CardDefId; 2]),
    FirstPlayerDetermined(SeatId),
    CardsRecycled {
        seat: SeatId,
        destination: ZoneId,
        count: u8,
    },
    MulliganCompleted {
        seat: SeatId,
        count: u8,
    },
    TurnStarted(SeatId),
    BeginningStepStarted(SeatId),
    RunesChanneled {
        seat: SeatId,
        count: u8,
    },
}

/// Seat-local view. The opponent's reserve count and unannounced ballot are absent.
pub struct OpeningView<'a> {
    board: ObservationView<'a>,
    zones: Zones,
    pub phase: OpeningPhase,
    pub first: SeatId,
    pub active: Option<SeatId>,
    pub priority: Option<SeatId>,
    pub turn: u32,
    pub request_id: Option<u32>,
    pub events: &'a [OpeningEvent],
}

impl<'a> OpeningView<'a> {
    pub fn zone_total(&self, zone: ZoneId) -> Option<u16> {
        if !self.zones.count_visible(self.board.viewer, zone) {
            return None;
        }
        self.board
            .zones
            .get(usize::from(zone.0))
            .map(|projection| projection.total)
    }

    pub fn cards_in(&self, zone: ZoneId) -> Option<&'a [ObservedCard]> {
        self.board.cards_in(zone)
    }

    pub const fn choice_schema(&self) -> Option<ChoiceSchema> {
        self.board.choice_schema
    }

    pub const fn candidates(&self) -> Option<&'a [CandidateAction]> {
        self.board.candidates
    }
}

#[derive(Debug)]
pub enum OpeningError {
    IllegalDeck {
        seat: SeatId,
        violations: Vec<DeckViolation>,
    },
    InvalidFirstSeat(SeatId),
    InvalidChoice,
    WrongPhase,
    InvalidPack(&'static str),
    World(WorldError),
    Rng(RngError),
    Observation(ObservationError),
}

impl fmt::Display for OpeningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IllegalDeck { seat, violations } => {
                write!(f, "invalid deck at seat {}: {violations:?}", seat.index())
            }
            Self::InvalidFirstSeat(seat) => write!(f, "invalid first seat {}", seat.index()),
            Self::InvalidChoice => f.write_str("invalid mulligan choice"),
            Self::WrongPhase => f.write_str("opening is in the wrong phase for this action"),
            Self::InvalidPack(field) => write!(f, "invalid Riftbound pack field {field}"),
            Self::World(error) => error.fmt(f),
            Self::Rng(error) => error.fmt(f),
            Self::Observation(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for OpeningError {}

impl From<WorldError> for OpeningError {
    fn from(error: WorldError) -> Self {
        Self::World(error)
    }
}

impl From<RngError> for OpeningError {
    fn from(error: RngError) -> Self {
        Self::Rng(error)
    }
}

impl From<ObservationError> for OpeningError {
    fn from(error: ObservationError) -> Self {
        Self::Observation(error)
    }
}

/// Opening state and aliases are handed over to the trusted match host at Beginning or Main.
pub struct DuelEntry<R> {
    pub world: WorldState,
    pub rng: R,
    pub zones: Zones,
    pub battlefields: [SelectedBattlefield; 2],
    pub extra_legends: [Vec<CardDefId>; 2],
    pub first: SeatId,
    pub turns_started: [u32; 2],
    pub priority: Option<SeatId>,
    pub observers: [ObservationCache; 2],
    pub events: [Vec<OpeningEvent>; 2],
}

impl<R> DuelEntry<R> {
    /// Replace the random source while keeping all physical world state and observers intact.
    pub fn with_rng<R2>(self, rng: R2) -> DuelEntry<R2> {
        DuelEntry {
            world: self.world,
            rng,
            zones: self.zones,
            battlefields: self.battlefields,
            extra_legends: self.extra_legends,
            first: self.first,
            turns_started: self.turns_started,
            priority: self.priority,
            observers: self.observers,
            events: self.events,
        }
    }
}

impl<R: Clone> Clone for DuelEntry<R> {
    fn clone(&self) -> Self {
        let (world, observers) = ObservationCache::clone_with_world(&self.world, &self.observers);
        Self {
            world,
            rng: self.rng.clone(),
            zones: self.zones,
            battlefields: self.battlefields,
            extra_legends: self.extra_legends.clone(),
            first: self.first,
            turns_started: self.turns_started,
            priority: self.priority,
            observers,
            events: self.events.clone(),
        }
    }
}

/// A validated pair of physical deck lists tied to the archive used to prepare them.
/// Each start creates an independent world and both observers from the supplied RNG.
pub struct PreparedOpening<'pack> {
    pack: &'pack ArchivedGamePack,
    decks: [PreparedDeck; 2],
}

impl<'pack> PreparedOpening<'pack> {
    /// Preserve the incoming order of entries and copies in each dealt section.
    pub fn new(pack: &PackView<'pack>, decks: [&DeckSpec; 2]) -> Result<Self, OpeningError> {
        Self::new_with_policy(pack, decks, LegalityPolicy::Standard)
    }

    /// Apply the same explicit construction policy to both seats before dealing.
    pub fn new_with_policy(
        pack: &PackView<'pack>,
        decks: [&DeckSpec; 2],
        policy: LegalityPolicy,
    ) -> Result<Self, OpeningError> {
        let validator = constructed_validator_with_policy(pack, policy).map_err(|error| {
            OpeningError::IllegalDeck {
                seat: A,
                violations: vec![error],
            }
        })?;
        let validate = |seat, deck| {
            validate_constructed_with(&validator, deck)
                .map_err(|violations| OpeningError::IllegalDeck { seat, violations })
        };
        let validated = [validate(A, decks[0])?, validate(B, decks[1])?];
        let index = card_index(pack.body, &validated)?;
        Ok(Self {
            pack: pack.body,
            decks: [
                PreparedDeck::new(A, decks[0], &index)?,
                PreparedDeck::new(B, decks[1], &index)?,
            ],
        })
    }

    pub fn start<R: RngSource + Clone>(
        &self,
        first: Option<SeatId>,
        rng: R,
    ) -> Result<Opening<R>, OpeningError> {
        check_first(first)?;
        Opening::start(self, first, rng)
    }
}

#[derive(Clone)]
pub struct Opening<R> {
    victory_target: u32,
    entry: DuelEntry<R>,
    progress: OpeningProgress,
}

impl<R: RngSource + Clone> Opening<R> {
    /// Set up the two decks in `DeckSpec` entry order. Validation can normalize
    /// equivalent lists, but physical replay uses the supplied order of the copies.
    pub fn new(
        pack: &PackView<'_>,
        decks: [&DeckSpec; 2],
        first: Option<SeatId>,
        rng: R,
    ) -> Result<Self, OpeningError> {
        check_first(first)?;
        Self::start(&PreparedOpening::new(pack, decks)?, first, rng)
    }

    fn start(
        prepared: &PreparedOpening<'_>,
        first: Option<SeatId>,
        mut rng: R,
    ) -> Result<Self, OpeningError> {
        let mut world = WorldState::new(2)?;
        let zones = create_zones(&mut world, prepared.pack)?;
        let extra_legends = [
            prepared.decks[0].deal(&mut world, zones)?,
            prepared.decks[1].deal(&mut world, zones)?,
        ];
        let mut events = Events::default();
        for seat in SEATS {
            for role in [SeatZone::Deck, SeatZone::RuneDeck] {
                let zone = zones.get(seat, role);
                shuffle_zone(&mut world, &mut rng, zone)?;
                events.public(OpeningEvent::ZoneShuffled(zone));
            }
        }
        let first = match first {
            Some(seat) => seat,
            None => SEATS[uniform_below(&mut rng, 2)? as usize],
        };
        let battlefields = [
            select_field(&mut world, zones, &mut events, &mut rng, A)?,
            select_field(&mut world, zones, &mut events, &mut rng, B)?,
        ];
        events.public(OpeningEvent::BattlefieldsSelected(
            battlefields.map(|selected| selected.definition),
        ));
        events.public(OpeningEvent::FirstPlayerDetermined(first));
        for seat in SEATS {
            draw(&mut world, zones, &mut events, seat, OPENING_DRAW)?;
        }
        let mut opening = Self {
            victory_target: opening_victory_target(prepared.pack, &world, &battlefields)?,
            entry: DuelEntry {
                world,
                rng,
                zones,
                battlefields,
                extra_legends,
                first,
                turns_started: [0; 2],
                priority: None,
                observers: SEATS.map(ObservationCache::new),
                events: events.0,
            },
            progress: OpeningProgress::Mulligan {
                actor: first,
                request_id: MULLIGAN_REQUEST,
            },
        };
        opening.rebuild()?;
        Ok(opening)
    }

    pub const fn advance(&self) -> OpeningProgress {
        self.progress
    }

    pub const fn zones(&self) -> Zones {
        self.entry.zones
    }

    pub const fn first(&self) -> SeatId {
        self.entry.first
    }

    /// Score threshold implied by the selected sites, before the first turn.
    pub const fn victory_target(&self) -> u32 {
        self.victory_target
    }

    pub const fn battlefields(&self) -> &[SelectedBattlefield; 2] {
        &self.entry.battlefields
    }

    pub const fn world(&self) -> &WorldState {
        &self.entry.world
    }

    #[doc(hidden)]
    pub fn privacy_test_fork_with_definitions(
        &self,
        replacements: &[(tcg_core::EntityId, CardDefId)],
    ) -> Result<Self, OpeningError> {
        let mut fork = self.clone();
        for &(entity, definition) in replacements {
            fork.entry.world.set_definition(entity, definition)?;
        }
        fork.rebuild()?;
        Ok(fork)
    }

    pub fn observe(&self, viewer: SeatId) -> Option<OpeningView<'_>> {
        let index = usize::from(viewer.index());
        let board = self.entry.observers.get(index)?.observe_view();
        let (phase, active) = match self.progress {
            OpeningProgress::Mulligan { .. } => (OpeningPhase::Mulligan, None),
            OpeningProgress::Beginning { active } => (OpeningPhase::Beginning, Some(active)),
            OpeningProgress::FirstMain { active } => (OpeningPhase::Main, Some(active)),
        };
        Some(OpeningView {
            board,
            zones: self.entry.zones,
            phase,
            first: self.entry.first,
            active,
            priority: self.entry.priority,
            turn: u32::from(active.is_some()),
            request_id: board.choice_schema.map(|_| MULLIGAN_REQUEST),
            events: &self.entry.events[index],
        })
    }

    pub fn submit_mulligan(
        &mut self,
        actor: SeatId,
        request_id: u32,
        handles: &[OpaqueHandle],
    ) -> Result<(), OpeningError> {
        if self.progress != (OpeningProgress::Mulligan { actor, request_id }) {
            return Err(OpeningError::InvalidChoice);
        }
        let observer = &self.entry.observers[usize::from(actor.index())];
        let candidates: Vec<_> = observer
            .observe_view()
            .candidates
            .unwrap_or_default()
            .iter()
            .filter_map(|action| action.subject)
            .collect();
        if !MULLIGAN_SCHEMA.accepts_selection(&candidates, handles) {
            return Err(OpeningError::InvalidChoice);
        }
        // This Set resolves in ballot order. The private coin alone can reverse a pair.
        let selected: Vec<_> = candidates
            .into_iter()
            .filter(|handle| handles.contains(handle))
            .map(|handle| {
                observer
                    .resolve_handle(&self.entry.world, handle)
                    .map(|reference| reference.entity)
                    .ok_or(OpeningError::InvalidChoice)
            })
            .collect::<Result<_, _>>()?;
        let first = self.entry.first;
        self.transaction(|world, zones, events, rng| {
            apply_mulligan(world, zones, events, rng, actor, &selected)?;
            if actor != first {
                events.public(OpeningEvent::TurnStarted(first));
                events.public(OpeningEvent::BeginningStepStarted(first));
            }
            Ok(())
        })?;
        self.progress = if actor == first {
            OpeningProgress::Mulligan {
                actor: other(actor),
                request_id: MULLIGAN_REQUEST,
            }
        } else {
            self.entry.turns_started[usize::from(first.index())] = 1;
            OpeningProgress::Beginning { active: first }
        };
        self.rebuild()
    }

    /// Channel two and draw one after the host has determined that this opening
    /// Beginning step has no rules work. A beginning with triggers hands off via
    /// `into_beginning` so the match host can advance it with normal turn rules.
    pub fn finish_empty_beginning(&mut self) -> Result<(), OpeningError> {
        let OpeningProgress::Beginning { active } = self.progress else {
            return Err(OpeningError::WrongPhase);
        };
        self.transaction(|world, zones, events, _| {
            move_top(
                world,
                zones,
                events,
                zones.get(active, SeatZone::RuneDeck),
                zones.get(active, SeatZone::Runes),
                2,
            )?;
            events.public(OpeningEvent::RunesChanneled {
                seat: active,
                count: 2,
            });
            draw(world, zones, events, active, 1)
        })?;
        self.entry.priority = Some(active);
        self.progress = OpeningProgress::FirstMain { active };
        self.rebuild()
    }

    pub fn into_beginning(self) -> Option<DuelEntry<R>> {
        matches!(self.progress, OpeningProgress::Beginning { .. }).then_some(self.entry)
    }

    pub fn into_first_main(self) -> Option<DuelEntry<R>> {
        matches!(self.progress, OpeningProgress::FirstMain { .. }).then_some(self.entry)
    }

    fn rebuild(&mut self) -> Result<(), OpeningError> {
        let ballot_cards = match self.progress {
            OpeningProgress::Mulligan { actor, .. } => {
                Some((actor, self.entry.zones.get(actor, SeatZone::Hand)))
            }
            _ => None,
        };
        let actions = ballot_cards.map(|(_, zone)| {
            members(&self.entry.world, zone)
                .iter()
                .map(|&entity| ActionSpec {
                    kind: MULLIGAN_ACTION,
                    subject: self.entry.world.bind_entity(entity),
                    ..ActionSpec::default()
                })
                .collect::<Vec<_>>()
        });
        let ballot = ballot_cards
            .zip(actions.as_deref())
            .map(|((active, _), actions)| Ballot {
                active,
                schema: MULLIGAN_SCHEMA,
                actions,
            });
        for cache in &mut self.entry.observers {
            cache.rebuild(&self.entry.world, ballot, |_, _, _, _| None)?;
        }
        Ok(())
    }

    fn transaction(
        &mut self,
        apply: impl FnOnce(&mut WorldState, Zones, &mut Events, &mut R) -> Result<(), OpeningError>,
    ) -> Result<(), OpeningError> {
        let mut events = Events::default();
        let savepoint = self.entry.world.begin()?;
        let mut rng = self.entry.rng.clone();
        if let Err(error) = apply(
            &mut self.entry.world,
            self.entry.zones,
            &mut events,
            &mut rng,
        ) {
            self.entry.world.rollback(savepoint)?;
            self.rebuild()?;
            return Err(error);
        }
        self.entry.world.commit(savepoint)?;
        self.entry.rng = rng;
        for (committed, pending) in self.entry.events.iter_mut().zip(events.0) {
            committed.extend(pending);
        }
        Ok(())
    }
}

type CardIndex<'a> = BTreeMap<&'a str, (CardDefId, tcg_core::KeywordBitset)>;

fn card_index<'a>(
    pack: &'a ArchivedGamePack,
    decks: &[ResolvedDeck; 2],
) -> Result<CardIndex<'a>, OpeningError> {
    decks
        .iter()
        .flat_map(|deck| deck.sections.values().flatten())
        .map(|entry| {
            let definition = entry.card;
            let card = pack
                .cards
                .get(definition.0 as usize)
                .ok_or(OpeningError::InvalidPack("cards"))?;
            let id = pack
                .strings
                .get(card.card_id.to_native() as usize)
                .ok_or(OpeningError::InvalidPack("card_id"))?;
            let keywords = std::array::from_fn(|bit| {
                card.keyword_mask
                    .get(bit)
                    .map_or(0, |word| word.to_native())
            });
            Ok((
                id.as_str(),
                (definition, tcg_core::KeywordBitset::from_words(keywords)),
            ))
        })
        .collect()
}

fn create_zones(world: &mut WorldState, pack: &ArchivedGamePack) -> Result<Zones, OpeningError> {
    let mut zone_ids: [Option<u8>; 15] = [None; 15];
    let zone_slot = |name: &str| -> Option<usize> {
        match name {
            "battlefield" => Some(0),
            "battlefields" => Some(1),
            "concealed" => Some(2),
            "deck" => Some(3),
            "hand" => Some(4),
            "base" => Some(5),
            "trash" => Some(6),
            "banish" => Some(7),
            "legend" => Some(8),
            "chosen_champion" => Some(9),
            "runes" => Some(10),
            "rune_deck" => Some(11),
            "sideboard" => Some(12),
            "battlefield_reserve" => Some(13),
            "extra_legends" => Some(14),
            _ => None,
        }
    };
    for symbol in pack.schema.symbols.iter() {
        let Some(kind) = pack.strings.get(symbol.kind.to_native() as usize) else {
            continue;
        };
        if kind.as_str() != "zone" {
            continue;
        }
        let Some(name) = pack.strings.get(symbol.name.to_native() as usize) else {
            continue;
        };
        if let Some(slot) = zone_slot(name.as_str())
            && zone_ids[slot].is_none()
        {
            zone_ids[slot] = u8::try_from(symbol.id.to_native()).ok();
        }
    }
    let mut add = |name, owner, visible_to| {
        let kind = zone_slot(name)
            .and_then(|slot| zone_ids[slot])
            .or_else(|| pack_symbol(pack, "zone", name).and_then(|id| u8::try_from(id).ok()))
            .ok_or(OpeningError::InvalidPack(name))?;
        Ok::<_, OpeningError>(world.add_zone(ZoneSpec {
            kind,
            owner,
            visible_to,
        })?)
    };
    let fields = [
        add("battlefield", None, EVERYONE)?,
        add("battlefield", None, EVERYONE)?,
    ];
    let battlefield_cards = add("battlefields", None, EVERYONE)?;
    let mut seats = [[ZoneId::default(); SeatZone::ALL.len()]; 2];
    for seat in SEATS {
        for role in SeatZone::ALL {
            seats[usize::from(seat.index())][role as usize] =
                add(role.kind(), Some(seat), role.visibility(seat))?;
        }
    }
    let concealed = [
        add("concealed", None, SeatMask::EMPTY)?,
        add("concealed", None, SeatMask::EMPTY)?,
    ];
    Ok(Zones {
        fields,
        battlefield_cards,
        concealed,
        seats,
    })
}

struct PreparedDeck {
    cards: Vec<(SeatZone, EntityState)>,
    extra_legends: Vec<CardDefId>,
}

impl PreparedDeck {
    fn new(seat: SeatId, deck: &DeckSpec, index: &CardIndex<'_>) -> Result<Self, OpeningError> {
        let resolve = |id: &str| {
            index
                .get(id)
                .copied()
                .ok_or(OpeningError::InvalidPack("cards"))
        };
        let mut cards = Vec::new();
        for (section, role) in [
            ("legend", SeatZone::Legend),
            ("chosen_champion", SeatZone::Champion),
            ("main", SeatZone::Deck),
            ("runes", SeatZone::RuneDeck),
            ("battlefields", SeatZone::BattlefieldReserve),
        ] {
            for entry in deck.sections.get(section).into_iter().flatten() {
                let (definition, keywords) = resolve(&entry.card_id)?;
                let state = EntityState {
                    definition,
                    owner: seat,
                    controller: seat,
                    orientation: READY,
                    keywords,
                    ..EntityState::default()
                };
                cards.extend(std::iter::repeat_n((role, state), usize::from(entry.count)));
            }
        }
        let mut extra_legends = Vec::new();
        for entry in deck.sections.get("extra_legends").into_iter().flatten() {
            let (definition, _) = resolve(&entry.card_id)?;
            extra_legends.extend(std::iter::repeat_n(definition, usize::from(entry.count)));
        }
        Ok(Self {
            cards,
            extra_legends,
        })
    }

    fn deal(&self, world: &mut WorldState, zones: Zones) -> Result<Vec<CardDefId>, OpeningError> {
        for &(role, state) in &self.cards {
            let zone = zones.get(state.owner, role);
            world.add_entity(state, bottom(world, zone))?;
        }
        Ok(self.extra_legends.clone())
    }
}

fn opening_victory_target(
    pack: &ArchivedGamePack,
    world: &WorldState,
    fields: &[SelectedBattlefield],
) -> Result<u32, OpeningError> {
    use tcg_ir::{eval::ExprHost, static_spec::read_static_spec, vm::VmModifier};
    use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus};
    // No turn history exists during a mulligan. Only public, unconditional
    // static grants on the selected battlefield objects are visible here.
    struct Selected<'w>(&'w WorldState);
    impl ExprHost for Selected<'_> {
        fn entities(&self) -> Vec<EntityRef> {
            self.0
                .entities()
                .filter_map(|(id, _)| self.0.bind_entity(id))
                .collect()
        }
        fn is_live(&self, object: EntityRef) -> bool {
            self.0.resolve_entity(object).is_some()
        }
        fn entity_zone(&self, object: EntityRef) -> Option<ZoneId> {
            Some(self.0.locate(object.entity)?.zone)
        }
        fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
            Some(u32::from(self.0.zone(zone)?.kind))
        }
    }
    let mut target = crate::points::VICTORY_SCORE.get();
    let Some(increase) = pack_symbol(pack, "trait", "increased_victory_score") else {
        return Ok(target);
    };
    for field in fields {
        let card = &pack.cards[field.definition.0 as usize];
        let start = card.slots.start.to_native();
        for slot in start..start + card.slots.len.to_native() {
            let effect = &pack.bytecode.slots[slot as usize];
            if matches!(effect.kind, ArchivedSlotKind::StaticAbility)
                && matches!(effect.status, ArchivedSlotStatus::Executable)
            {
                let spec = read_static_spec(pack, field.definition, slot)
                    .map_err(|_| OpeningError::InvalidPack("site modifier"))?;
                if spec.layer.name == "scoring_policy"
                    && spec
                        .modifiers_for_actor(&Selected(world), field.card, field.card, A)
                        .is_ok_and(|changes| changes.contains(&VmModifier::AddTrait(increase)))
                {
                    target += 1;
                    break;
                }
            }
        }
    }
    Ok(target)
}

fn check_first(first: Option<SeatId>) -> Result<(), OpeningError> {
    if let Some(seat) = first.filter(|seat| !SEATS.contains(seat)) {
        return Err(OpeningError::InvalidFirstSeat(seat));
    }
    Ok(())
}

fn other(seat: SeatId) -> SeatId {
    if seat == A { B } else { A }
}

fn members(world: &WorldState, zone: ZoneId) -> &[EntityId] {
    world.members(zone).expect("opening owns every zone")
}

fn bottom(world: &WorldState, zone: ZoneId) -> Location {
    Location {
        zone,
        slot: members(world, zone).len() as u16,
    }
}

fn shuffle_zone(
    world: &mut WorldState,
    rng: &mut impl RngSource,
    zone: ZoneId,
) -> Result<(), OpeningError> {
    let mut shuffled = members(world, zone).to_vec();
    shuffle(&mut shuffled, rng)?;
    for (slot, entity) in shuffled.into_iter().enumerate() {
        world.move_entity(
            entity,
            Location {
                zone,
                slot: slot as u16,
            },
            IncarnationChange::Preserve,
        )?;
    }
    Ok(())
}

#[derive(Default)]
struct Events([Vec<OpeningEvent>; 2]);

impl Events {
    fn public(&mut self, event: OpeningEvent) {
        for audience in &mut self.0 {
            audience.push(event);
        }
    }
}

fn move_batch(
    world: &mut WorldState,
    zones: Zones,
    events: &mut Events,
    cards: &[EntityId],
    from: ZoneId,
    to: ZoneId,
) -> Result<(), OpeningError> {
    if cards.is_empty() {
        return Ok(());
    }
    let to_visibility = world
        .zone(to)
        .expect("opening owns the destination")
        .visible_to;
    let mut faces = VisibleFaces::default();
    for &card in cards {
        world.move_entity(card, bottom(world, to), IncarnationChange::Advance)?;
        faces.definitions[faces.count] = world
            .entity(card)
            .expect("movement retains physical identity")
            .definition;
        faces.count += 1;
    }
    for viewer in SEATS {
        if zones.count_visible(viewer, from) && zones.count_visible(viewer, to) {
            events.0[usize::from(viewer.index())].push(OpeningEvent::ZoneMoved {
                from,
                to,
                count: cards.len() as u8,
                faces: if to_visibility.contains(viewer) {
                    faces
                } else {
                    VisibleFaces::default()
                },
            });
        }
    }
    Ok(())
}

fn move_top(
    world: &mut WorldState,
    zones: Zones,
    events: &mut Events,
    from: ZoneId,
    to: ZoneId,
    count: usize,
) -> Result<(), OpeningError> {
    let cards = members(world, from)
        .get(..count)
        .ok_or(OpeningError::WrongPhase)?
        .to_vec();
    move_batch(world, zones, events, &cards, from, to)
}

fn draw(
    world: &mut WorldState,
    zones: Zones,
    events: &mut Events,
    seat: SeatId,
    count: usize,
) -> Result<(), OpeningError> {
    move_top(
        world,
        zones,
        events,
        zones.get(seat, SeatZone::Deck),
        zones.get(seat, SeatZone::Hand),
        count,
    )
}

fn select_field(
    world: &mut WorldState,
    zones: Zones,
    events: &mut Events,
    rng: &mut impl RngSource,
    seat: SeatId,
) -> Result<SelectedBattlefield, OpeningError> {
    let reserve = zones.get(seat, SeatZone::BattlefieldReserve);
    let cards = members(world, reserve);
    let selected = cards[uniform_below(rng, cards.len() as u64)? as usize];
    move_batch(
        world,
        zones,
        events,
        &[selected],
        reserve,
        zones.battlefield_cards,
    )?;
    Ok(SelectedBattlefield {
        site: zones.fields[usize::from(seat.index())],
        card: world
            .bind_entity(selected)
            .expect("selection retains physical identity"),
        definition: world
            .entity(selected)
            .expect("selection retains physical identity")
            .definition,
    })
}

fn apply_mulligan(
    world: &mut WorldState,
    zones: Zones,
    events: &mut Events,
    rng: &mut impl RngSource,
    seat: SeatId,
    selected: &[EntityId],
) -> Result<(), OpeningError> {
    let hand = zones.get(seat, SeatZone::Hand);
    let mulligan = zones.get(seat, SeatZone::Mulligan);
    let deck = zones.get(seat, SeatZone::Deck);
    let count = selected.len() as u8;
    if count > 0 {
        move_batch(world, zones, events, selected, hand, mulligan)?;
        draw(world, zones, events, seat, selected.len())?;
        let mut recycled = selected.to_vec();
        if count == 2 && uniform_below(rng, 2)? == 1 {
            recycled.reverse();
        }
        move_batch(world, zones, events, &recycled, mulligan, deck)?;
        events.0[usize::from(seat.index())].push(OpeningEvent::CardsRecycled {
            seat,
            destination: deck,
            count,
        });
    }
    events.public(OpeningEvent::MulliganCompleted { seat, count });
    Ok(())
}
