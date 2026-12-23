//! Seat-local projections shared by the numeric view and the display DTO.

use std::{fmt, num::NonZeroU32, sync::Arc};

use sha2::{Digest, Sha256};
use tcg_pack::game_pack::ArchivedGamePack;

use crate::{
    CardDefId, ENTITY_CAPACITY, EntityId, EntityRef, KeywordBitset, Location, SeatId, WorldState,
    ZoneId, ZoneSpec, choice::ChoiceSchema,
};

const ALIAS_MAGIC: &[u8; 8] = b"TCGOBS\0\0";
const ALIAS_VERSION: u16 = 1;
const ALIAS_HEADER_BYTES: usize = 50;
const ALIAS_RECORD_BYTES: usize = 10;
type VisibilityOverride<'a> = dyn Fn(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool> + 'a;

/// A trusted visibility policy may override the zone's default for one object.
/// The same query is usable when constructing an information-set sample.
pub fn entity_visible_to(
    world: &WorldState,
    viewer: SeatId,
    entity: EntityRef,
    override_visibility: impl FnOnce(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
) -> bool {
    if viewer.index() >= world.seat_count() || world.resolve_entity(entity).is_none() {
        return false;
    }
    world.locate(entity.entity).is_some_and(|location| {
        world.zone(location.zone).is_some_and(|zone| {
            override_visibility(viewer, entity, location, zone)
                .unwrap_or_else(|| zone.visible_to.contains(viewer))
        })
    })
}

/// Seat-local handle. Zero is reserved for an absent action parameter.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct OpaqueHandle(NonZeroU32);

impl OpaqueHandle {
    pub fn new(value: u32) -> Option<Self> {
        NonZeroU32::new(value).map(Self)
    }

    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

impl fmt::Display for OpaqueHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "o{}", self.get())
    }
}

/// Trusted game-side action before seat-local projection. Numeric metadata and
/// candidate order must already be safe to publish to the active seat.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ActionSpec {
    pub kind: u16,
    pub subject: Option<EntityRef>,
    pub target: Option<EntityRef>,
    pub aux: u16,
    pub flags: u16,
    pub cost_ref: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct CandidateAction {
    pub subject: Option<OpaqueHandle>,
    pub target: Option<OpaqueHandle>,
    pub kind: u16,
    pub aux: u16,
    pub flags: u16,
    pub cost_ref: u16,
}

const _: () = assert!(size_of::<CandidateAction>() == 16);

impl CandidateAction {
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut bytes = [0; 16];
        bytes[..4].copy_from_slice(&self.subject.map_or(0, OpaqueHandle::get).to_le_bytes());
        bytes[4..8].copy_from_slice(&self.target.map_or(0, OpaqueHandle::get).to_le_bytes());
        bytes[8..10].copy_from_slice(&self.kind.to_le_bytes());
        bytes[10..12].copy_from_slice(&self.aux.to_le_bytes());
        bytes[12..14].copy_from_slice(&self.flags.to_le_bytes());
        bytes[14..].copy_from_slice(&self.cost_ref.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ballot<'a> {
    pub active: SeatId,
    pub schema: ChoiceSchema,
    pub actions: &'a [ActionSpec],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpatialAnchor {
    pub zone: ZoneId,
    /// Partial or concealed zones expose no physical slot numbers.
    pub slot: Option<u16>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObservedCard {
    pub handle: OpaqueHandle,
    pub definition: CardDefId,
    pub anchor: SpatialAnchor,
    pub owner: SeatId,
    pub controller: SeatId,
    pub orientation: u8,
    pub keywords: KeywordBitset,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObservedZone {
    pub zone: ZoneId,
    pub kind: u8,
    pub owner: Option<SeatId>,
    pub total: u16,
    start: u16,
    visible: u16,
}

impl ObservedZone {
    pub const fn visible_count(self) -> u16 {
        self.visible
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObservationView<'a> {
    pub viewer: SeatId,
    pub zones: &'a [ObservedZone],
    pub cards: &'a [ObservedCard],
    /// `None` means this seat has no active ballot.
    pub candidates: Option<&'a [CandidateAction]>,
    pub choice_schema: Option<ChoiceSchema>,
}

impl<'a> ObservationView<'a> {
    pub fn cards_in(self, zone: ZoneId) -> Option<&'a [ObservedCard]> {
        let zone = self.zones.get(usize::from(zone.0))?;
        let start = usize::from(zone.start);
        self.cards.get(start..start + usize::from(zone.visible))
    }

    pub fn to_dto<'n>(
        self,
        mut names: impl FnMut(CardDefId) -> Option<CardLabel<'n>>,
    ) -> Result<ObservationDto, ObservationError> {
        let cards = self
            .cards
            .iter()
            .map(|&card| {
                let label = names(card.definition)
                    .ok_or(ObservationError::MissingDefinition(card.definition))?;
                Ok(ObservedCardDto {
                    card,
                    card_id: label.card_id.to_owned(),
                    name: label.name.to_owned(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(ObservationDto {
            viewer: self.viewer,
            zones: self.zones.to_vec(),
            cards,
            candidates: self.candidates.map(<[CandidateAction]>::to_vec),
            choice_schema: self.choice_schema,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CardLabel<'a> {
    pub card_id: &'a str,
    pub name: &'a str,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObservedCardDto {
    pub card: ObservedCard,
    pub card_id: String,
    pub name: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObservationDto {
    pub viewer: SeatId,
    pub zones: Vec<ObservedZone>,
    pub cards: Vec<ObservedCardDto>,
    pub candidates: Option<Vec<CandidateAction>>,
    pub choice_schema: Option<ChoiceSchema>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ObservationError {
    UnavailableSeat(SeatId),
    UncommittedWorld,
    StaleCandidate(usize),
    HiddenCandidate(usize),
    HandleExhausted,
    MissingDefinition(CardDefId),
    StaleCache,
    TruncatedAliases,
    InvalidAliases,
    AliasWorldMismatch,
}

impl fmt::Display for ObservationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnavailableSeat(seat) => write!(f, "seat {} is unavailable", seat.index()),
            Self::UncommittedWorld => write!(f, "cannot publish a world with an open savepoint"),
            Self::StaleCandidate(index) => {
                write!(f, "candidate {index} contains a stale reference")
            }
            Self::HiddenCandidate(index) => {
                write!(f, "candidate {index} contains a hidden reference")
            }
            Self::HandleExhausted => write!(f, "observation handle space exhausted"),
            Self::MissingDefinition(id) => write!(f, "no display definition for card {}", id.0),
            Self::StaleCache => write!(
                f,
                "observation has not been rebuilt for this world revision"
            ),
            Self::TruncatedAliases => write!(f, "truncated observation aliases"),
            Self::InvalidAliases => write!(f, "invalid observation aliases"),
            Self::AliasWorldMismatch => {
                write!(f, "observation aliases disagree with visible world state")
            }
        }
    }
}

impl std::error::Error for ObservationError {}

#[derive(Clone, Copy)]
struct Tracked {
    reference: EntityRef,
    handle: OpaqueHandle,
}

/// One cache per seat and session. Rebuild at each committed visibility
/// transition, including transitions that occur between client requests.
pub struct ObservationCache {
    viewer: SeatId,
    last_handle: u32,
    projection: Arc<ProjectedObservation>,
    visible_members: Vec<EntityId>,
    spare_cards: Vec<ObservedCard>,
    spare_zones: Vec<ObservedZone>,
    candidates: Arc<Vec<CandidateAction>>,
    choice_schema: Option<ChoiceSchema>,
    world_key: Option<(u64, u64)>,
    membership_key: Option<(u64, u64)>,
    override_zones: Option<u128>,
}

#[derive(Clone)]
struct ProjectedObservation {
    tracked: [Option<Tracked>; ENTITY_CAPACITY],
    visible: VisibleEntities,
    zones: Vec<ObservedZone>,
    cards: Vec<ObservedCard>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct VisibleEntities([u64; ENTITY_CAPACITY.div_ceil(64)]);

impl VisibleEntities {
    fn insert(&mut self, entity: EntityId) {
        let index = usize::from(entity.0);
        self.0[index / 64] |= 1 << (index % 64);
    }

    fn remove(&mut self, entity: EntityId) {
        let index = usize::from(entity.0);
        self.0[index / 64] &= !(1 << (index % 64));
    }

    fn contains(&self, entity: EntityId) -> bool {
        let index = usize::from(entity.0);
        self.0[index / 64] & (1 << (index % 64)) != 0
    }

    fn differing_entities(
        self,
        other: Self,
        difference: impl Fn(u64, u64) -> u64,
    ) -> impl Iterator<Item = EntityId> {
        self.0
            .into_iter()
            .zip(other.0)
            .enumerate()
            .flat_map(move |(word, (left, right))| {
                let mut bits = difference(left, right);
                std::iter::from_fn(move || {
                    (bits != 0).then(|| {
                        let id = EntityId((word * 64 + bits.trailing_zeros() as usize) as u16);
                        bits &= bits - 1;
                        id
                    })
                })
            })
    }

    fn changed_zones(self, prior: Self, world: &WorldState) -> u128 {
        self.differing_entities(prior, |after, before| after ^ before)
            .filter_map(|id| world.locate(id))
            .fold(0, |zones, location| zones | (1 << location.zone.0))
    }
}

impl Clone for ObservationCache {
    fn clone(&self) -> Self {
        Self {
            viewer: self.viewer,
            last_handle: self.last_handle,
            projection: Arc::clone(&self.projection),
            visible_members: Vec::new(),
            spare_cards: Vec::new(),
            spare_zones: Vec::new(),
            candidates: Arc::clone(&self.candidates),
            choice_schema: self.choice_schema,
            world_key: self.world_key,
            membership_key: self.membership_key,
            override_zones: self.override_zones,
        }
    }
}

impl ObservationCache {
    pub fn new(viewer: SeatId) -> Self {
        Self {
            viewer,
            last_handle: 0,
            projection: Arc::new(ProjectedObservation {
                tracked: [None; ENTITY_CAPACITY],
                visible: VisibleEntities::default(),
                zones: Vec::new(),
                cards: Vec::new(),
            }),
            visible_members: Vec::new(),
            spare_cards: Vec::new(),
            spare_zones: Vec::new(),
            candidates: Arc::default(),
            choice_schema: None,
            world_key: None,
            membership_key: None,
            override_zones: None,
        }
    }

    pub fn rebuild(
        &mut self,
        world: &WorldState,
        ballot: Option<Ballot<'_>>,
        mut visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<(), ObservationError> {
        if world.has_savepoint() {
            return Err(ObservationError::UncommittedWorld);
        }
        self.choice_schema = None;
        self.world_key = None;
        self.membership_key = None;
        self.override_zones = None;
        for seat in [Some(self.viewer), ballot.map(|ballot| ballot.active)]
            .into_iter()
            .flatten()
        {
            if seat.index() >= world.seat_count() {
                let projection = Self::reset_board(&mut self.projection);
                projection.tracked.fill(None);
                return Err(ObservationError::UnavailableSeat(seat));
            }
        }

        let mut visible = VisibleEntities::default();
        for (id, state) in world.entities() {
            let reference = EntityRef {
                entity: id,
                incarnation: state.incarnation,
            };
            if world.locate(id).is_some_and(|location| {
                world.zone(location.zone).is_some_and(|zone| {
                    visibility(self.viewer, reference, location, zone)
                        .unwrap_or_else(|| zone.visible_to.contains(self.viewer))
                })
            }) {
                visible.insert(id);
            }
        }
        self.rebuild_board(world, visible, u128::MAX)?;
        self.publish_ballot(world, ballot)
    }

    /// Atomically refresh a group of observers. Reuse a viewer's board and
    /// aliases when its world revision and effective visibility are unchanged.
    /// The callback supplies the current visibility policy for each viewer.
    pub fn rebuild_all<const N: usize>(
        observers: &mut [Self; N],
        world: &WorldState,
        ballot: Option<Ballot<'_>>,
        visibility: impl Fn(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<(), ObservationError> {
        Self::rebuild_group(observers, world, ballot, Some(&visibility), u128::MAX)
    }

    /// Atomically refresh a group of observers where `visibility` can only
    /// override zones whose bit is set in `override_zones`.
    pub fn rebuild_all_masked<const N: usize>(
        observers: &mut [Self; N],
        world: &WorldState,
        ballot: Option<Ballot<'_>>,
        override_zones: u128,
        visibility: impl Fn(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<(), ObservationError> {
        if override_zones == 0 {
            Self::rebuild_group(observers, world, ballot, None, 0)
        } else {
            Self::rebuild_group(observers, world, ballot, Some(&visibility), override_zones)
        }
    }

    /// Refresh using only each zone's default visibility.
    pub fn rebuild_all_default<const N: usize>(
        observers: &mut [Self; N],
        world: &WorldState,
        ballot: Option<Ballot<'_>>,
    ) -> Result<(), ObservationError> {
        Self::rebuild_group(observers, world, ballot, None, 0)
    }

    fn rebuild_group<const N: usize>(
        observers: &mut [Self; N],
        world: &WorldState,
        ballot: Option<Ballot<'_>>,
        visibility: Option<&VisibilityOverride<'_>>,
        override_zones: u128,
    ) -> Result<(), ObservationError> {
        if world.has_savepoint() {
            return Err(ObservationError::UncommittedWorld);
        }
        let viewers = observers.each_ref().map(|cache| cache.viewer);
        if let Some(seat) = viewers
            .iter()
            .copied()
            .chain(ballot.map(|ballot| ballot.active))
            .find(|seat| seat.index() >= world.seat_count())
        {
            return Err(ObservationError::UnavailableSeat(seat));
        }

        let effective_override_zones = if visibility.is_some() {
            override_zones
        } else {
            0
        };
        // Fast path: every observer is already current on this world revision
        // and carries the same override zone mask.
        if observers.iter().all(|cache| {
            cache.is_current(world) && cache.override_zones == Some(effective_override_zones)
        }) {
            let mut overrides_match = true;
            if effective_override_zones != 0
                && let Some(visibility) = visibility
            {
                let mut rem = effective_override_zones;
                'check: while rem != 0 {
                    let raw = rem.trailing_zeros() as u8;
                    rem &= rem - 1;
                    let zone_id = ZoneId(raw);
                    let Some(zone) = world.zone(zone_id) else {
                        continue;
                    };
                    let Some(members) = world.members(zone_id) else {
                        continue;
                    };
                    for (slot, &id) in members.iter().enumerate() {
                        let reference = world.bind_entity(id).expect("member is in the world");
                        let location = Location {
                            zone: zone_id,
                            slot: slot as u16,
                        };
                        for (cache, viewer) in observers.iter().zip(viewers) {
                            let expected = visibility(viewer, reference, location, zone)
                                .unwrap_or_else(|| zone.visible_to.contains(viewer));
                            if cache.projection.visible.contains(id) != expected {
                                overrides_match = false;
                                break 'check;
                            }
                        }
                    }
                }
            }
            if overrides_match {
                if let Some(ballot) = ballot {
                    for cache in observers.iter() {
                        if ballot.active == cache.viewer {
                            let tracked = &cache.projection.tracked;
                            for (index, action) in ballot.actions.iter().enumerate() {
                                for reference in action.subject.into_iter().chain(action.target) {
                                    let valid = tracked
                                        .get(usize::from(reference.entity.0))
                                        .and_then(|slot| *slot)
                                        .is_some_and(|t| t.reference == reference);
                                    if !valid {
                                        if world.resolve_entity(reference).is_none() {
                                            return Err(ObservationError::StaleCandidate(index));
                                        }
                                        return Err(ObservationError::HiddenCandidate(index));
                                    }
                                }
                            }
                        }
                    }
                }
                for cache in observers.iter_mut() {
                    cache.publish_ballot_checked(ballot);
                }
                return Ok(());
            }
        }
        let mem_key = world.membership_key();
        let visibility_unchanged = effective_override_zones == 0
            && observers.iter().all(|cache| {
                cache.membership_key == Some(mem_key) && cache.override_zones == Some(0)
            });
        let visible = if visibility_unchanged {
            observers.each_ref().map(|cache| cache.projection.visible)
        } else if observers.iter().all(|cache| {
            cache.membership_key == Some(mem_key)
                && cache.override_zones == Some(effective_override_zones)
        }) {
            let mut reused = observers.each_ref().map(|cache| cache.projection.visible);
            if effective_override_zones != 0
                && let Some(visibility) = visibility
            {
                let mut rem = effective_override_zones;
                while rem != 0 {
                    let raw = rem.trailing_zeros() as u8;
                    rem &= rem - 1;
                    let zone_id = ZoneId(raw);
                    let Some(zone) = world.zone(zone_id) else {
                        continue;
                    };
                    let Some(members) = world.members(zone_id) else {
                        continue;
                    };
                    for (slot, &id) in members.iter().enumerate() {
                        let reference = world.bind_entity(id).expect("member is in the world");
                        let location = Location {
                            zone: zone_id,
                            slot: slot as u16,
                        };
                        for (vis, viewer) in reused.iter_mut().zip(viewers) {
                            if visibility(viewer, reference, location, zone)
                                .unwrap_or_else(|| zone.visible_to.contains(viewer))
                            {
                                vis.insert(id);
                            } else {
                                vis.remove(id);
                            }
                        }
                    }
                }
            }
            reused
        } else {
            Self::visible_entities(world, viewers, visibility, override_zones)
        };
        let refresh: [bool; N] = std::array::from_fn(|index| {
            !observers[index].is_current(world)
                || (!visibility_unchanged && observers[index].projection.visible != visible[index])
        });
        // Check every fallible part before replacing either viewer's snapshot.
        for ((cache, visible), refresh) in observers.iter().zip(visible).zip(refresh) {
            if refresh && cache.last_handle > u32::MAX - ENTITY_CAPACITY as u32 {
                let needed = world
                    .entities()
                    .filter(|&(id, state)| {
                        visible.contains(id)
                            && cache.projection.tracked[usize::from(id.0)].is_none_or(|tracked| {
                                tracked.reference.incarnation != state.incarnation
                            })
                    })
                    .count();
                if cache.last_handle.checked_add(needed as u32).is_none() {
                    return Err(ObservationError::HandleExhausted);
                }
            }
            if let Some(ballot) = ballot.filter(|ballot| ballot.active == cache.viewer) {
                for (index, action) in ballot.actions.iter().enumerate() {
                    for reference in action.subject.into_iter().chain(action.target) {
                        if world.resolve_entity(reference).is_none() {
                            return Err(ObservationError::StaleCandidate(index));
                        }
                        if !visible.contains(reference.entity) {
                            return Err(ObservationError::HiddenCandidate(index));
                        }
                    }
                }
            }
        }

        for ((cache, visible), refresh) in observers.iter_mut().zip(visible).zip(refresh) {
            if refresh {
                let dirty = if visibility_unchanged {
                    world.changed_zones_since(cache.world_key)
                } else {
                    world.changed_zones_since(cache.world_key)
                        | visible.changed_zones(cache.projection.visible, world)
                };
                cache
                    .rebuild_board(world, visible, dirty)
                    .expect("observer alias capacity was checked");
            }
            cache.override_zones = Some(effective_override_zones);
            cache.publish_ballot_checked(ballot);
        }
        Ok(())
    }

    fn visible_entities<const N: usize>(
        world: &WorldState,
        viewers: [SeatId; N],
        visibility: Option<&VisibilityOverride<'_>>,
        override_zones: u128,
    ) -> [VisibleEntities; N] {
        let mut visible = [VisibleEntities::default(); N];
        for zone_id in (0..world.zone_count()).map(ZoneId) {
            let zone = world.zone(zone_id).expect("zone is in the world");
            let has_override =
                visibility.is_some() && (override_zones & (1u128 << zone_id.0)) != 0;
            if !has_override && !viewers.iter().any(|&seat| zone.visible_to.contains(seat)) {
                continue;
            }
            let members = world.members(zone_id).expect("zone is in the world");
            if members.is_empty() {
                continue;
            }
            if has_override && let Some(visibility) = visibility {
                for (slot, &id) in members.iter().enumerate() {
                    let reference = world.bind_entity(id).expect("member is in the world");
                    let location = Location {
                        zone: zone_id,
                        slot: slot as u16,
                    };
                    for (visible, viewer) in visible.iter_mut().zip(viewers) {
                        if visibility(viewer, reference, location, zone)
                            .unwrap_or_else(|| zone.visible_to.contains(viewer))
                        {
                            visible.insert(id);
                        }
                    }
                }
            } else {
                for (visible, viewer) in visible.iter_mut().zip(viewers) {
                    if zone.visible_to.contains(viewer) {
                        for &id in members {
                            visible.insert(id);
                        }
                    }
                }
            }
        }

        visible
    }

    fn reset_board(board: &mut Arc<ProjectedObservation>) -> &mut ProjectedObservation {
        if Arc::get_mut(board).is_none() {
            let prior = &*board;
            *board = Arc::new(ProjectedObservation {
                tracked: prior.tracked,
                visible: prior.visible,
                zones: Vec::with_capacity(prior.zones.len()),
                cards: Vec::with_capacity(prior.cards.len()),
            });
        }
        let board = Arc::get_mut(board).expect("rebuild owns its projection");
        board.zones.clear();
        board.cards.clear();
        board
    }

    fn rebuild_board(
        &mut self,
        world: &WorldState,
        visible: VisibleEntities,
        dirty: u128,
    ) -> Result<(), ObservationError> {
        // Fast in-place update when visibility is unchanged and every dirty zone
        // either has 0 visible cards or is a public zone with unchanged card count.
        if dirty != u128::MAX
            && dirty != 0
            && visible == self.projection.visible
            && self.projection.zones.len() == usize::from(world.zone_count())
            && let Some(projection) = Arc::get_mut(&mut self.projection)
        {
            let mut can_update_in_place = true;
            let mut rem = dirty;
            while rem != 0 {
                let raw_zone = rem.trailing_zeros() as u8;
                rem &= rem - 1;
                let Some(old) = projection.zones.get(usize::from(raw_zone)) else {
                    can_update_in_place = false;
                    break;
                };
                let zone = ZoneId(raw_zone);
                let Some(spec) = world.zone(zone) else {
                    can_update_in_place = false;
                    break;
                };
                let Some(members) = world.members(zone) else {
                    can_update_in_place = false;
                    break;
                };
                if old.visible == 0 {
                    if members.iter().any(|&id| visible.contains(id)) {
                        can_update_in_place = false;
                        break;
                    }
                } else if members.len() != usize::from(old.total)
                    || !spec.visible_to.contains(self.viewer)
                    || members.len() != usize::from(old.visible)
                {
                    can_update_in_place = false;
                    break;
                }
            }
            if can_update_in_place {
                let mut rem = dirty;
                while rem != 0 {
                    let raw_zone = rem.trailing_zeros() as u8;
                    rem &= rem - 1;
                    let zone = ZoneId(raw_zone);
                    let members = world.members(zone).expect("zone is in the world");
                    let old = projection.zones[usize::from(raw_zone)];
                    if old.visible == 0 {
                        projection.zones[usize::from(raw_zone)].total = members.len() as u16;
                        continue;
                    }
                    let start = usize::from(old.start);
                    for (position, &entity) in members.iter().enumerate() {
                        let state = world.entity(entity).expect("member is in the world");
                        let reference = EntityRef {
                            entity,
                            incarnation: state.incarnation,
                        };
                        let handle = Self::track(
                            &mut projection.tracked,
                            &mut self.last_handle,
                            reference,
                        )?;
                        projection.cards[start + position] = ObservedCard {
                            handle,
                            definition: state.definition,
                            anchor: SpatialAnchor {
                                zone,
                                slot: Some(position as u16),
                            },
                            owner: state.owner,
                            controller: state.controller,
                            orientation: state.orientation,
                            keywords: state.keywords,
                        };
                    }
                }
                self.world_key = Some(world.cache_key());
                self.membership_key = Some(world.membership_key());
                return Ok(());
            }
        }
        // Keep the preceding flat slices until the new projection is complete.
        // A shared projection remains owned by the fork.
        let mut shared_prior = None;
        if dirty != u128::MAX {
            if let Some(prior) = Arc::get_mut(&mut self.projection) {
                std::mem::swap(&mut self.spare_cards, &mut prior.cards);
                std::mem::swap(&mut self.spare_zones, &mut prior.zones);
            } else {
                shared_prior = Some(Arc::clone(&self.projection));
            }
        }
        let (prior_zones, prior_cards) = shared_prior.as_ref().map_or(
            (self.spare_zones.as_slice(), self.spare_cards.as_slice()),
            |prior| (prior.zones.as_slice(), prior.cards.as_slice()),
        );
        let projection = Self::reset_board(&mut self.projection);
        if dirty == u128::MAX {
            for (index, tracked) in projection.tracked.iter_mut().enumerate() {
                if !visible.contains(EntityId(index as u16)) {
                    *tracked = None;
                }
            }
        } else {
            for id in projection
                .visible
                .differing_entities(visible, |before, after| before & !after)
            {
                projection.tracked[usize::from(id.0)] = None;
            }
        }

        for raw_zone in 0..world.zone_count() {
            let start = projection.cards.len() as u16;
            if dirty & (1 << raw_zone) == 0
                && let Some(old) = prior_zones.get(usize::from(raw_zone))
            {
                let first = usize::from(old.start);
                projection
                    .cards
                    .extend_from_slice(&prior_cards[first..first + usize::from(old.visible)]);
                projection.zones.push(ObservedZone { start, ..*old });
                continue;
            }
            let zone = ZoneId(raw_zone);
            let spec = world.zone(zone).expect("zone is in the world");
            let members = world.members(zone).expect("zone is in the world");
            self.visible_members.clear();
            self.visible_members
                .extend(members.iter().copied().filter(|&id| visible.contains(id)));
            let public_order = spec.visible_to.contains(self.viewer)
                && self.visible_members.len() == members.len();
            if !public_order {
                // Order known cards using prior handles and public properties. Hidden
                // positions never decide the order or newly allocated handles.
                self.visible_members.sort_unstable_by_key(|id| {
                    let state = world.entity(*id).expect("member is in the world");
                    let tracked = projection.tracked[usize::from(id.0)]
                        .filter(|tracked| tracked.reference.incarnation == state.incarnation);
                    (
                        tracked.is_none(),
                        tracked.map(|tracked| tracked.handle),
                        state.definition.0,
                        state.owner,
                        state.controller,
                        state.orientation,
                        state.keywords.words(),
                        id.0,
                    )
                });
            }

            for position in 0..self.visible_members.len() {
                let entity = self.visible_members[position];
                let state = world.entity(entity).expect("member is in the world");
                let reference = EntityRef {
                    entity,
                    incarnation: state.incarnation,
                };
                let handle =
                    match Self::track(&mut projection.tracked, &mut self.last_handle, reference) {
                        Ok(handle) => handle,
                        Err(error) => {
                            projection.cards.clear();
                            projection.zones.clear();
                            projection.tracked.fill(None);
                            return Err(error);
                        }
                    };
                projection.cards.push(ObservedCard {
                    handle,
                    definition: state.definition,
                    anchor: SpatialAnchor {
                        zone,
                        slot: public_order.then_some(position as u16),
                    },
                    owner: state.owner,
                    controller: state.controller,
                    orientation: state.orientation,
                    keywords: state.keywords,
                });
            }
            projection.zones.push(ObservedZone {
                zone,
                kind: spec.kind,
                owner: spec.owner,
                total: members.len() as u16,
                start,
                visible: self.visible_members.len() as u16,
            });
        }
        projection.visible = visible;
        self.world_key = Some(world.cache_key());
        self.membership_key = Some(world.membership_key());
        Ok(())
    }

    fn publish_ballot_checked(&mut self, ballot: Option<Ballot<'_>>) {
        self.choice_schema = None;
        if let Some(ballot) = ballot.filter(|ballot| ballot.active == self.viewer) {
            if Arc::get_mut(&mut self.candidates).is_none() {
                self.candidates = Arc::new(Vec::with_capacity(ballot.actions.len()));
            }
            let candidates =
                Arc::get_mut(&mut self.candidates).expect("ballot owns its candidates");
            candidates.clear();
            let tracked = &self.projection.tracked;
            for action in ballot.actions {
                let project = |entity: EntityRef| {
                    tracked[usize::from(entity.entity.0)]
                        .filter(|entry| entry.reference == entity)
                        .expect("ballot was checked")
                        .handle
                };
                candidates.push(CandidateAction {
                    subject: action.subject.map(project),
                    target: action.target.map(project),
                    kind: action.kind,
                    aux: action.aux,
                    flags: action.flags,
                    cost_ref: action.cost_ref,
                });
            }
            self.choice_schema = Some(ballot.schema);
        }
    }

    fn publish_ballot(
        &mut self,
        world: &WorldState,
        ballot: Option<Ballot<'_>>,
    ) -> Result<(), ObservationError> {
        self.choice_schema = None;
        if let Some(ballot) = ballot.filter(|ballot| ballot.active == self.viewer) {
            if Arc::get_mut(&mut self.candidates).is_none() {
                self.candidates = Arc::new(Vec::with_capacity(ballot.actions.len()));
            }
            let candidates =
                Arc::get_mut(&mut self.candidates).expect("ballot owns its candidates");
            candidates.clear();
            for (index, action) in ballot.actions.iter().enumerate() {
                match Self::project_action(&self.projection.tracked, world, action, index) {
                    Ok(candidate) => candidates.push(candidate),
                    Err(error) => {
                        candidates.clear();
                        return Err(error);
                    }
                }
            }
            self.choice_schema = Some(ballot.schema);
        }
        Ok(())
    }

    pub fn observe_view(&self) -> ObservationView<'_> {
        ObservationView {
            viewer: self.viewer,
            zones: &self.projection.zones,
            cards: &self.projection.cards,
            candidates: self.choice_schema.map(|_| self.candidates.as_slice()),
            choice_schema: self.choice_schema,
        }
    }

    pub fn observe_dto(&self, pack: &ArchivedGamePack) -> Result<ObservationDto, ObservationError> {
        self.observe_view().to_dto(|definition| {
            let card = pack.cards.get(definition.0 as usize)?;
            Some(CardLabel {
                card_id: pack
                    .strings
                    .get(card.card_id.to_native() as usize)?
                    .as_str(),
                name: pack.strings.get(card.name.to_native() as usize)?.as_str(),
            })
        })
    }

    /// Fork the world with its seat projections and alias history. A cache
    /// can bind responses to the clone only if it was current on the source.
    pub fn clone_with_world<const N: usize>(
        world: &WorldState,
        caches: &[Self; N],
    ) -> (WorldState, [Self; N]) {
        let fork = world.clone();
        let observers = caches.each_ref().map(|cache| {
            let mut copy = cache.clone();
            let current = cache.is_current(world);
            copy.world_key = current.then(|| fork.cache_key());
            copy.membership_key = current.then(|| fork.membership_key());
            copy
        });
        (fork, observers)
    }

    /// Verify that the cache describes this committed world revision.
    #[inline]
    pub fn is_current(&self, world: &WorldState) -> bool {
        !world.has_savepoint() && self.world_key == Some(world.cache_key())
    }

    /// Look up the existing seat-local handle for an exact, currently projected object.
    #[inline]
    pub fn projected_handle(
        &self,
        world: &WorldState,
        reference: EntityRef,
    ) -> Option<OpaqueHandle> {
        if !self.is_current(world) {
            return None;
        }
        self.projection
            .tracked
            .get(usize::from(reference.entity.0))?
            .filter(|tracked| tracked.reference == reference)
            .map(|tracked| tracked.handle)
    }

    /// Project the face of an already visible card without changing its physical identity or handle.
    pub fn set_visible_face(
        &mut self,
        world: &WorldState,
        reference: EntityRef,
        definition: CardDefId,
        keywords: KeywordBitset,
    ) {
        let Some(handle) = self.projected_handle(world, reference) else {
            return;
        };
        let Some(index) = self
            .projection
            .cards
            .iter()
            .position(|entry| entry.handle == handle)
        else {
            return;
        };
        let entry = self.projection.cards[index];
        if (entry.definition, entry.keywords) != (definition, keywords) {
            let entry = &mut Arc::make_mut(&mut self.projection).cards[index];
            entry.definition = definition;
            entry.keywords = keywords;
        }
    }

    /// Resolve a response's handle only against the world revision observed.
    pub fn resolve_handle(&self, world: &WorldState, handle: OpaqueHandle) -> Option<EntityRef> {
        if !self.is_current(world) {
            return None;
        }
        let bound = world.entity_index_bound().min(self.projection.tracked.len());
        self.projection.tracked[..bound]
            .iter()
            .flatten()
            .find(|tracked| tracked.handle == handle)
            .map(|tracked| tracked.reference)
    }

    /// Checkpoint the alias history for a trusted session restore. Records only
    /// cover currently visible cards; the counter retains retired handle values.
    pub fn snapshot_aliases(&self, world: &WorldState) -> Result<Vec<u8>, ObservationError> {
        if world.has_savepoint() {
            return Err(ObservationError::UncommittedWorld);
        }
        if self.world_key != Some(world.cache_key()) {
            return Err(ObservationError::StaleCache);
        }
        let mut bytes = Vec::with_capacity(
            ALIAS_HEADER_BYTES + self.projection.cards.len() * ALIAS_RECORD_BYTES,
        );
        bytes.extend(ALIAS_MAGIC);
        bytes.extend(ALIAS_VERSION.to_le_bytes());
        bytes.extend([self.viewer.index(), 0]);
        bytes.extend(self.last_handle.to_le_bytes());
        bytes.extend((self.projection.cards.len() as u16).to_le_bytes());
        bytes.extend(self.alias_digest(world.seat_count()));
        for tracked in self.projection.tracked.iter().flatten() {
            bytes.extend(tracked.encode());
        }
        Ok(bytes)
    }

    /// Pair the private records with a restored world and rebuild its view.
    /// The caller restores any active ballot separately with its original order.
    pub fn restore_aliases(
        world: &WorldState,
        viewer: SeatId,
        bytes: &[u8],
        ballot: Option<Ballot<'_>>,
        visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<Self, ObservationError> {
        let (header, records) = bytes
            .split_at_checked(ALIAS_HEADER_BYTES)
            .ok_or(ObservationError::TruncatedAliases)?;
        if &header[..8] != ALIAS_MAGIC
            || u16::from_le_bytes([header[8], header[9]]) != ALIAS_VERSION
            || header[10] != viewer.index()
            || header[11] != 0
        {
            return Err(ObservationError::InvalidAliases);
        }
        let last = u32::from_le_bytes([header[12], header[13], header[14], header[15]]);
        let count = usize::from(u16::from_le_bytes([header[16], header[17]]));
        if count > ENTITY_CAPACITY {
            return Err(ObservationError::InvalidAliases);
        }
        let expected = count * ALIAS_RECORD_BYTES;
        if records.len() < expected {
            return Err(ObservationError::TruncatedAliases);
        }
        if records.len() != expected {
            return Err(ObservationError::InvalidAliases);
        }

        let mut cache = Self::new(viewer);
        cache.last_handle = last;
        let tracked = &mut Arc::get_mut(&mut cache.projection)
            .expect("a new cache owns its projection")
            .tracked;
        let mut handles = Vec::with_capacity(count);
        let mut previous = None;
        for record in records.as_chunks::<ALIAS_RECORD_BYTES>().0 {
            let record = Tracked::decode(record)?;
            let entity = record.reference.entity;
            if previous.is_some_and(|previous| previous >= entity) || record.handle.get() > last {
                return Err(ObservationError::InvalidAliases);
            }
            if world.resolve_entity(record.reference).is_none() {
                return Err(ObservationError::AliasWorldMismatch);
            }
            tracked[usize::from(entity.0)] = Some(record);
            handles.push(record.handle);
            previous = Some(entity);
        }
        handles.sort_unstable();
        if handles.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(ObservationError::InvalidAliases);
        }
        cache.rebuild(world, ballot, visibility)?;
        if cache.last_handle != last
            || cache.projection.cards.len() != count
            || cache.alias_digest(world.seat_count()) != header[18..]
        {
            return Err(ObservationError::AliasWorldMismatch);
        }
        Ok(cache)
    }

    fn alias_digest(&self, seats: u8) -> [u8; 32] {
        let mut digest = Sha256::new();
        digest.update(ALIAS_MAGIC);
        digest.update(ALIAS_VERSION.to_le_bytes());
        digest.update([self.viewer.index(), seats]);
        digest.update(self.last_handle.to_le_bytes());
        digest.update((self.projection.zones.len() as u16).to_le_bytes());
        digest.update((self.projection.cards.len() as u16).to_le_bytes());
        for zone in &self.projection.zones {
            digest.update([
                zone.zone.0,
                zone.kind,
                zone.owner.map_or(u8::MAX, SeatId::index),
            ]);
            digest.update(zone.total.to_le_bytes());
            digest.update(zone.visible.to_le_bytes());
        }
        for card in &self.projection.cards {
            digest.update(card.handle.get().to_le_bytes());
            digest.update(card.definition.0.to_le_bytes());
            digest.update([
                card.anchor.zone.0,
                card.owner.index(),
                card.controller.index(),
                card.orientation,
            ]);
            digest.update(card.anchor.slot.unwrap_or(u16::MAX).to_le_bytes());
            for word in card.keywords.words() {
                digest.update(word.to_le_bytes());
            }
        }
        for tracked in self.projection.tracked.iter().flatten() {
            digest.update(tracked.encode());
        }
        digest.finalize().into()
    }

    fn track(
        tracked: &mut [Option<Tracked>; ENTITY_CAPACITY],
        last_handle: &mut u32,
        reference: EntityRef,
    ) -> Result<OpaqueHandle, ObservationError> {
        let slot = &mut tracked[usize::from(reference.entity.0)];
        if let Some(tracked) = slot.filter(|tracked| tracked.reference == reference) {
            return Ok(tracked.handle);
        }
        let handle = last_handle
            .checked_add(1)
            .and_then(OpaqueHandle::new)
            .ok_or(ObservationError::HandleExhausted)?;
        *last_handle = handle.get();
        *slot = Some(Tracked { reference, handle });
        Ok(handle)
    }

    fn project_action(
        tracked: &[Option<Tracked>; ENTITY_CAPACITY],
        world: &WorldState,
        action: &ActionSpec,
        index: usize,
    ) -> Result<CandidateAction, ObservationError> {
        let project = |entity: EntityRef| {
            world
                .resolve_entity(entity)
                .ok_or(ObservationError::StaleCandidate(index))?;
            tracked[usize::from(entity.entity.0)]
                .filter(|tracked| tracked.reference == entity)
                .map(|tracked| tracked.handle)
                .ok_or(ObservationError::HiddenCandidate(index))
        };
        Ok(CandidateAction {
            subject: action.subject.map(project).transpose()?,
            target: action.target.map(project).transpose()?,
            kind: action.kind,
            aux: action.aux,
            flags: action.flags,
            cost_ref: action.cost_ref,
        })
    }
}

impl Tracked {
    fn encode(self) -> [u8; ALIAS_RECORD_BYTES] {
        let mut bytes = [0; ALIAS_RECORD_BYTES];
        bytes[..2].copy_from_slice(&self.reference.entity.0.to_le_bytes());
        bytes[2..6].copy_from_slice(&self.reference.incarnation.0.to_le_bytes());
        bytes[6..].copy_from_slice(&self.handle.get().to_le_bytes());
        bytes
    }

    fn decode(bytes: &[u8; ALIAS_RECORD_BYTES]) -> Result<Self, ObservationError> {
        let [e0, e1, i0, i1, i2, i3, h0, h1, h2, h3] = *bytes;
        let entity = EntityId(u16::from_le_bytes([e0, e1]));
        let incarnation = crate::Incarnation(u32::from_le_bytes([i0, i1, i2, i3]));
        let handle = OpaqueHandle::new(u32::from_le_bytes([h0, h1, h2, h3]))
            .ok_or(ObservationError::InvalidAliases)?;
        Ok(Self {
            reference: EntityRef {
                entity,
                incarnation,
            },
            handle,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use tcg_pack::game_pack::{CardDef, GamePack, PackIdentity, Span, encode_pack, read_pack};

    use crate::random::Xoshiro256PlusPlus;
    use crate::{EntityState, HiddenCard, Incarnation, IncarnationChange, SeatMask, determinize};

    use super::*;

    fn insert(
        world: &mut WorldState,
        zone: ZoneId,
        slot: u16,
        definition: u32,
        owner: SeatId,
    ) -> EntityRef {
        let id = world
            .add_entity(
                EntityState {
                    definition: CardDefId(definition),
                    incarnation: Incarnation(3 + definition),
                    owner,
                    controller: owner,
                    orientation: definition as u8,
                    keywords: KeywordBitset::from_words([u64::from(definition) + 1, 0]),
                },
                Location { zone, slot },
            )
            .unwrap();
        world.bind_entity(id).unwrap()
    }

    fn fixture(permutation: [usize; 3], secret: u32) -> (WorldState, [EntityRef; 3]) {
        let viewer = SeatId::default();
        let opponent = SeatId::new(7).unwrap();
        let mut world = WorldState::new(8).unwrap();
        let public = world
            .add_zone(ZoneSpec {
                kind: 20,
                owner: None,
                visible_to: SeatMask::from_bits(u8::MAX),
            })
            .unwrap();
        let concealed = world
            .add_zone(ZoneSpec {
                kind: 21,
                owner: Some(opponent),
                visible_to: SeatMask::one(opponent),
            })
            .unwrap();
        let board = insert(&mut world, public, 0, 0, viewer);
        let known_right = insert(&mut world, concealed, 0, 2, opponent);
        let known_left = insert(&mut world, concealed, 0, 1, opponent);
        for (index, id) in permutation.into_iter().enumerate() {
            insert(
                &mut world,
                concealed,
                (index + id) as u16,
                secret + id as u32,
                opponent,
            );
        }
        (world, [board, known_left, known_right])
    }

    fn rebuild_fixture(cache: &mut ObservationCache, world: &WorldState, named: [EntityRef; 3]) {
        let viewer = cache.observe_view().viewer;
        let ballot = [
            ActionSpec {
                kind: 12,
                subject: Some(named[0]),
                target: Some(named[1]),
                aux: 7,
                flags: 3,
                cost_ref: 5,
            },
            ActionSpec {
                kind: 99,
                ..ActionSpec::default()
            },
        ];
        cache
            .rebuild(
                world,
                Some(Ballot {
                    active: viewer,
                    schema: ChoiceSchema::Option,
                    actions: &ballot,
                }),
                |_, entity, _, _| named[1..].contains(&entity).then_some(true),
            )
            .unwrap();
    }

    #[test]
    fn group_refresh_reuses_boards_and_applies_private_visibility_atomically() {
        let (mut world, [public, private, _]) = fixture([2, 0, 1], 100);
        let left = SeatId::default();
        let right = SeatId::new(7).unwrap();
        let mut observers = [ObservationCache::new(left), ObservationCache::new(right)];
        let defaults = |_, _, _, _| None;
        ObservationCache::rebuild_all(&mut observers, &world, None, defaults).unwrap();
        let boards = observers
            .each_ref()
            .map(|cache| Arc::clone(&cache.projection));
        let actions = [ActionSpec {
            subject: Some(public),
            ..ActionSpec::default()
        }];
        let ballot = Ballot {
            active: left,
            schema: ChoiceSchema::Option,
            actions: &actions,
        };
        ObservationCache::rebuild_all(&mut observers, &world, Some(ballot), defaults).unwrap();
        assert!(Arc::ptr_eq(&observers[0].projection, &boards[0]));
        assert!(Arc::ptr_eq(&observers[1].projection, &boards[1]));
        assert_eq!(observers[0].observe_view().candidates.unwrap().len(), 1);

        let reveal = |viewer, object, _, _| (viewer == left && object == private).then_some(true);
        let private_actions = [ActionSpec {
            subject: Some(private),
            ..ActionSpec::default()
        }];
        let private_ballot = Ballot {
            actions: &private_actions,
            ..ballot
        };
        ObservationCache::rebuild_all(&mut observers, &world, Some(private_ballot), reveal)
            .unwrap();
        assert!(!Arc::ptr_eq(&observers[0].projection, &boards[0]));
        assert!(Arc::ptr_eq(&observers[1].projection, &boards[1]));
        assert!(observers[1].observe_view().candidates.is_none());
        let disclosed = observers[0].observe_view().candidates.unwrap()[0]
            .subject
            .unwrap();

        ObservationCache::rebuild_all(&mut observers, &world, None, defaults).unwrap();
        assert!(observers[0].resolve_handle(&world, disclosed).is_none());
        assert!(Arc::ptr_eq(&observers[1].projection, &boards[1]));
        ObservationCache::rebuild_all(&mut observers, &world, Some(private_ballot), reveal)
            .unwrap();
        assert_ne!(
            observers[0].observe_view().candidates.unwrap()[0].subject,
            Some(disclosed)
        );

        let prior = observers
            .each_ref()
            .map(|cache| view_bytes(cache.observe_view()));
        world.set_orientation(public.entity, 42).unwrap();

        assert_eq!(
            ObservationCache::rebuild_all(&mut observers, &world, Some(private_ballot), defaults),
            Err(ObservationError::HiddenCandidate(0))
        );
        assert_eq!(
            observers
                .each_ref()
                .map(|cache| view_bytes(cache.observe_view())),
            prior
        );
        assert!(observers.iter().all(|cache| !cache.is_current(&world)));

        let mut rebuilt = observers.clone();
        for cache in &mut rebuilt {
            cache.rebuild(&world, None, defaults).unwrap();
        }
        ObservationCache::rebuild_all_default(&mut observers, &world, None).unwrap();
        for (incremental, full) in observers.iter().zip(&rebuilt) {
            assert_eq!(
                view_bytes(incremental.observe_view()),
                view_bytes(full.observe_view())
            );
            assert_eq!(
                incremental.snapshot_aliases(&world),
                full.snapshot_aliases(&world)
            );
        }
        assert_eq!(observers[0].observe_view().cards.len(), 1);
        assert!(observers.iter().all(|cache| cache.is_current(&world)));
        assert!(
            observers
                .iter()
                .all(|cache| cache.observe_view().candidates.is_none())
        );
    }

    fn fixture_pack() -> GamePack {
        GamePack {
            strings: [
                "fixture:board",
                "Board",
                "fixture:left",
                "Revealed left",
                "fixture:right",
                "Revealed right",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
            cards: (0..3)
                .map(|definition| CardDef {
                    card_id: definition * 2,
                    name: definition * 2 + 1,
                    name_key: definition * 2 + 1,
                    layout: 0,
                    gameplay_sha256: [0; 32],
                    payload_schema: 0,
                    payload_root: 0,
                    payload: Default::default(),
                    base_stats: Vec::new(),
                    keyword_mask: Vec::new(),
                    card_type_mask: Vec::new(),
                    play_slot: None,
                    slots: Span::default(),
                })
                .collect(),
            ..GamePack::default()
        }
    }

    fn view_bytes(view: ObservationView<'_>) -> Vec<u8> {
        let mut bytes = vec![view.viewer.index(), view.zones.len() as u8];
        for zone in view.zones {
            bytes.extend([
                zone.zone.0,
                zone.kind,
                zone.owner.map_or(u8::MAX, SeatId::index),
            ]);
            bytes.extend(zone.total.to_le_bytes());
            bytes.extend(zone.start.to_le_bytes());
            bytes.extend(zone.visible_count().to_le_bytes());
        }
        for entity in view.cards {
            bytes.extend(entity.handle.get().to_le_bytes());
            bytes.extend(entity.definition.0.to_le_bytes());
            bytes.push(entity.anchor.zone.0);
            bytes.extend(entity.anchor.slot.unwrap_or(u16::MAX).to_le_bytes());
            bytes.extend([
                entity.owner.index(),
                entity.controller.index(),
                entity.orientation,
            ]);
            for word in entity.keywords.words() {
                bytes.extend(word.to_le_bytes());
            }
        }
        if let Some(candidates) = view.candidates {
            match view.choice_schema.unwrap() {
                ChoiceSchema::Option => bytes.push(1),
                ChoiceSchema::Set { min, max } | ChoiceSchema::Ordered { min, max } => {
                    bytes.push(
                        if matches!(view.choice_schema, Some(ChoiceSchema::Set { .. })) {
                            2
                        } else {
                            3
                        },
                    );
                    bytes.extend(min.to_le_bytes());
                    bytes.extend(max.to_le_bytes());
                }
                ChoiceSchema::Allocate {
                    budget,
                    min_each,
                    max_each,
                    allow_unused,
                } => {
                    bytes.push(4);
                    bytes.extend(budget.to_le_bytes());
                    bytes.extend(min_each.to_le_bytes());
                    bytes.extend(max_each.to_le_bytes());
                    bytes.push(u8::from(allow_unused));
                }
            }
            for candidate in candidates {
                bytes.extend(candidate.to_le_bytes());
            }
        } else {
            assert!(view.choice_schema.is_none());
            bytes.push(0);
        }
        bytes
    }

    fn dto_bytes(dto: &ObservationDto) -> Vec<u8> {
        let cards: Vec<_> = dto.cards.iter().map(|entity| entity.card).collect();
        let mut bytes = view_bytes(ObservationView {
            viewer: dto.viewer,
            zones: &dto.zones,
            cards: &cards,
            candidates: dto.candidates.as_deref(),
            choice_schema: dto.choice_schema,
        });
        for card in &dto.cards {
            for text in [&card.card_id, &card.name] {
                bytes.extend((text.len() as u32).to_le_bytes());
                bytes.extend(text.as_bytes());
            }
        }
        bytes
    }

    #[test]
    fn hidden_permutations_leave_both_outputs_and_every_candidate_byte_identical() {
        let bytes = encode_pack(
            &PackIdentity {
                game_id: "fixture".into(),
                snapshot_id: "observation".into(),
                ir_abi_version: 1,
                dialect_abi_version: 1,
            },
            &fixture_pack(),
        )
        .unwrap();
        let pack = read_pack(&bytes).unwrap().body;
        let (world, named) = fixture([0, 1, 2], 100);
        let mut cache = ObservationCache::new(SeatId::default());
        rebuild_fixture(&mut cache, &world, named);
        let baseline = cache.observe_view();
        let baseline_dto = cache.observe_dto(pack).unwrap();
        assert!(std::ptr::eq(baseline.cards, cache.observe_view().cards));
        assert_eq!(
            baseline.cards_in(ZoneId(0)).unwrap()[0].anchor.slot,
            Some(0)
        );
        assert_eq!(baseline.zones[1].total, 5);
        assert_eq!(baseline.zones[1].visible_count(), 2);
        assert!(
            baseline
                .cards_in(ZoneId(1))
                .unwrap()
                .iter()
                .all(|card| card.anchor.slot.is_none())
        );
        assert_eq!(baseline_dto.cards[1].name, "Revealed left");
        assert_eq!(baseline_dto.cards[2].card_id, "fixture:right");
        assert_eq!(
            baseline.candidates.unwrap()[0].to_le_bytes(),
            [1, 0, 0, 0, 2, 0, 0, 0, 12, 0, 7, 0, 3, 0, 5, 0]
        );

        for (index, permutation) in [[2, 1, 0], [1, 0, 2], [0, 2, 1], [2, 0, 1], [1, 2, 0]]
            .into_iter()
            .enumerate()
        {
            let (changed, changed_named) = fixture(permutation, 301 + index as u32 * 11);
            assert_ne!(world.members(ZoneId(1)), changed.members(ZoneId(1)));
            let mut fresh = ObservationCache::new(baseline.viewer);
            rebuild_fixture(&mut fresh, &changed, changed_named);
            assert_eq!(view_bytes(fresh.observe_view()), view_bytes(baseline));
            assert_eq!(
                dto_bytes(&fresh.observe_dto(pack).unwrap()),
                dto_bytes(&baseline_dto)
            );
            assert_eq!(
                fresh.snapshot_aliases(&changed),
                cache.snapshot_aliases(&world)
            );
        }

        for seed in 0..8 {
            let fork = determinize(
                &world,
                baseline.viewer,
                1000,
                &mut Xoshiro256PlusPlus::from_seed(seed),
                |_, entity, _, _| named[1..].contains(&entity).then_some(true),
                |frame, _| {
                    assert_eq!(frame.known, &[CardDefId(1), CardDefId(2)]);
                    assert_eq!(frame.unknown_count, 3);
                    Ok::<_, Infallible>(
                        (400..403)
                            .map(|definition| HiddenCard {
                                definition: CardDefId(definition),
                                ..HiddenCard::default()
                            })
                            .collect(),
                    )
                },
                |_| true,
            )
            .unwrap();
            let mut projected = cache.clone();
            rebuild_fixture(&mut projected, &fork, named);
            assert_eq!(view_bytes(projected.observe_view()), view_bytes(baseline));
            assert_eq!(
                dto_bytes(&projected.observe_dto(pack).unwrap()),
                dto_bytes(&baseline_dto)
            );
        }
    }

    #[test]
    fn hidden_and_stale_actions_never_publish_a_partial_ballot() {
        let (world, [visible, known, _]) = fixture([0, 1, 2], 100);
        let hidden = world.bind_entity(EntityId(3)).unwrap();
        let active = SeatId::default();
        let other = SeatId::new(7).unwrap();
        let actions = [
            ActionSpec {
                subject: Some(visible),
                ..ActionSpec::default()
            },
            ActionSpec {
                target: Some(hidden),
                ..ActionSpec::default()
            },
        ];
        let ballot = Some(Ballot {
            active,
            schema: ChoiceSchema::Option,
            actions: &actions,
        });
        let mut first = ObservationCache::new(active);
        assert_eq!(
            first.rebuild(&world, ballot, |_, _, _, _| None),
            Err(ObservationError::HiddenCandidate(1))
        );
        assert!(first.observe_view().candidates.is_none());
        assert_eq!(first.observe_view().choice_schema, None);
        let mut second = ObservationCache::new(other);
        second.rebuild(&world, ballot, |_, _, _, _| None).unwrap();
        assert!(second.observe_view().candidates.is_none());
        assert_eq!(second.observe_view().choice_schema, None);
        let stale = EntityRef {
            incarnation: Incarnation(0),
            ..known
        };
        let actions = [ActionSpec {
            subject: Some(stale),
            ..actions[0]
        }];
        assert_eq!(
            first.rebuild(
                &world,
                Some(Ballot {
                    active,
                    schema: ChoiceSchema::Option,
                    actions: &actions
                }),
                |_, _, _, _| Some(true)
            ),
            Err(ObservationError::StaleCandidate(0))
        );
        assert!(first.observe_view().candidates.is_none());

        first
            .rebuild(
                &world,
                Some(Ballot {
                    active,
                    schema: ChoiceSchema::Set { min: 0, max: 1 },
                    actions: &[],
                }),
                |_, entity, _, _| (entity == visible).then_some(false),
            )
            .unwrap();
        assert!(first.observe_view().cards.is_empty());
        assert_eq!(first.observe_view().zones[0].total, 1);
        assert_eq!(first.observe_view().candidates, Some(&[][..]));
        assert_eq!(
            first.observe_view().choice_schema,
            Some(ChoiceSchema::Set { min: 0, max: 1 })
        );
    }

    #[test]
    fn visibility_gap_rotates_the_handle_without_an_incarnation_change() {
        let (mut world, [entity, _, _]) = fixture([0, 1, 2], 100);
        let viewer = SeatId::default();
        let mut cache = ObservationCache::new(viewer);
        cache.rebuild(&world, None, |_, _, _, _| None).unwrap();
        let old = cache.observe_view().cards[0].handle;
        assert_eq!(cache.resolve_handle(&world, old), Some(entity));
        assert_eq!(cache.projected_handle(&world, entity), Some(old));
        let stale_entity = EntityRef {
            incarnation: Incarnation(entity.incarnation.0 + 1),
            ..entity
        };
        assert_eq!(cache.projected_handle(&world, stale_entity), None);
        world
            .move_entity(
                entity.entity,
                Location {
                    zone: ZoneId(1),
                    slot: 0,
                },
                IncarnationChange::Preserve,
            )
            .unwrap();
        assert_eq!(cache.resolve_handle(&world, old), None);
        assert_eq!(cache.projected_handle(&world, entity), None);
        cache.rebuild(&world, None, |_, _, _, _| None).unwrap();
        assert!(cache.observe_view().cards.is_empty());
        assert_eq!(cache.projected_handle(&world, entity), None);

        world
            .move_entity(
                entity.entity,
                Location {
                    zone: ZoneId(0),
                    slot: 0,
                },
                IncarnationChange::Preserve,
            )
            .unwrap();
        cache.rebuild(&world, None, |_, _, _, _| None).unwrap();
        let new = cache.observe_view().cards[0].handle;
        assert_ne!(old, new);
        assert_eq!(cache.resolve_handle(&world, old), None);
        assert_eq!(cache.resolve_handle(&world, new), Some(entity));
        assert_eq!(cache.projected_handle(&world, entity), Some(new));

        let trial = world.begin().unwrap();
        assert_eq!(cache.resolve_handle(&world, new), None);
        assert_eq!(cache.projected_handle(&world, entity), None);
        assert_eq!(
            cache.rebuild(&world, None, |_, _, _, _| Some(true)),
            Err(ObservationError::UncommittedWorld)
        );
        assert_eq!(cache.observe_view().cards.len(), 1);
        world.rollback(trial).unwrap();
    }

    #[test]
    fn world_fork_binds_current_projections_and_keeps_stale_aliases_inactive() {
        let (mut world, named @ [board, _, _]) = fixture([0, 1, 2], 100);
        let mut stale = ObservationCache::new(SeatId::default());
        rebuild_fixture(&mut stale, &world, named);
        let handle = stale.observe_view().cards[0].handle;
        assert_eq!(stale.resolve_handle(&world, handle), Some(board));

        world.set_orientation(board.entity, 7).unwrap();
        let mut current = stale.clone();
        rebuild_fixture(&mut current, &world, named);
        let expected = view_bytes(current.observe_view());
        let (mut fork, [copied_stale, mut copied_current]) =
            ObservationCache::clone_with_world(&world, &[stale, current]);
        assert_eq!(view_bytes(copied_current.observe_view()), expected);
        assert_eq!(copied_current.resolve_handle(&fork, handle), Some(board));
        assert_eq!(copied_current.resolve_handle(&world, handle), None);
        assert_eq!(copied_stale.resolve_handle(&fork, handle), None);

        let shared_projection = copied_current.clone();
        fork.set_orientation(board.entity, 8).unwrap();
        assert_eq!(copied_current.resolve_handle(&fork, handle), None);
        rebuild_fixture(&mut copied_current, &fork, named);
        assert_ne!(view_bytes(copied_current.observe_view()), expected);
        assert_eq!(view_bytes(shared_projection.observe_view()), expected);
        assert_eq!(world.resolve_entity(board).unwrap().orientation, 7);
    }

    #[test]
    fn alias_checkpoint_keeps_retired_handles_and_resumes_on_the_restored_world() {
        let (world, named @ [board, left, right]) = fixture([0, 1, 2], 100);
        let viewer = SeatId::default();
        let mut cache = ObservationCache::new(viewer);
        rebuild_fixture(&mut cache, &world, named);
        let retired = cache.observe_view().cards[2].handle;
        let only_left = |_, entity, _, _| (entity == left).then_some(true);
        let actions = [ActionSpec {
            subject: Some(board),
            target: Some(left),
            ..ActionSpec::default()
        }];
        let ballot = Some(Ballot {
            active: viewer,
            schema: ChoiceSchema::Ordered { min: 0, max: 1 },
            actions: &actions,
        });
        cache.rebuild(&world, ballot, only_left).unwrap();
        let aliases = cache.snapshot_aliases(&world).unwrap();
        assert_eq!(aliases.len(), ALIAS_HEADER_BYTES + 2 * ALIAS_RECORD_BYTES);
        assert_eq!(cache.resolve_handle(&world, retired), None);

        let identity = crate::SnapshotIdentity {
            pack_sha256: [3; 32],
            ir_abi_version: 1,
            dialect_abi_version: 1,
        };
        let checkpoint = world.snapshot(identity).unwrap();
        let mut restored_world = WorldState::restore_snapshot(&checkpoint, identity).unwrap();
        assert_eq!(
            cache.snapshot_aliases(&restored_world),
            Err(ObservationError::StaleCache)
        );
        let mut restored =
            ObservationCache::restore_aliases(&restored_world, viewer, &aliases, ballot, only_left)
                .unwrap();
        assert_eq!(
            view_bytes(cache.observe_view()),
            view_bytes(restored.observe_view())
        );
        assert_eq!(aliases, restored.snapshot_aliases(&restored_world).unwrap());
        for end in 0..aliases.len() {
            assert!(matches!(
                ObservationCache::restore_aliases(
                    &restored_world,
                    viewer,
                    &aliases[..end],
                    ballot,
                    only_left
                ),
                Err(ObservationError::TruncatedAliases)
            ));
        }
        let mut extra = aliases.clone();
        extra.push(0);
        assert!(matches!(
            ObservationCache::restore_aliases(&restored_world, viewer, &extra, ballot, only_left),
            Err(ObservationError::InvalidAliases)
        ));
        restored_world.set_orientation(board.entity, 77).unwrap();
        assert!(matches!(
            ObservationCache::restore_aliases(&restored_world, viewer, &aliases, ballot, only_left),
            Err(ObservationError::AliasWorldMismatch)
        ));
        restored_world.set_orientation(board.entity, 0).unwrap();

        rebuild_fixture(&mut cache, &world, named);
        rebuild_fixture(&mut restored, &restored_world, named);
        assert_eq!(
            view_bytes(cache.observe_view()),
            view_bytes(restored.observe_view())
        );
        assert_eq!(restored.resolve_handle(&restored_world, retired), None);
        let replacement = restored
            .observe_view()
            .cards
            .iter()
            .find(|card| card.definition == CardDefId(2))
            .unwrap()
            .handle;
        assert_ne!(replacement, retired);
        assert_eq!(
            restored.resolve_handle(&restored_world, replacement),
            Some(right)
        );
    }
}
