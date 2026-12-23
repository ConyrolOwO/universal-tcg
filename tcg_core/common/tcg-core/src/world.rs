//! 紧凑的可变对局数据与原地回滚边界。

mod determinize;
mod snapshot;
mod storage;
mod undo;

use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use crate::{CardDefId, EntityId, EntityRef, Incarnation, SeatId, SeatMask, ZoneId};

pub use self::determinize::{
    HiddenCard, HiddenZone, SamplingError, assign_hidden, determinize, mix_belief_with_floor,
};
pub use self::{
    snapshot::{SnapshotError, SnapshotIdentity},
    undo::Savepoint,
};
use self::{
    storage::Storage,
    undo::{UndoEntry, UndoTrail},
};

pub const ENTITY_CAPACITY: usize = 512;
pub const ZONE_CAPACITY: usize = 128;
const PROJECTION_HISTORY: usize = 32;
const _: () = assert!(ZONE_CAPACITY <= u128::BITS as usize);

static NEXT_WORLD: AtomicU64 = AtomicU64::new(1);

fn world_identity() -> u64 {
    NEXT_WORLD
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |identity| {
            identity.checked_add(1)
        })
        .expect("world identity space exhausted")
}

/// 可存储 128 个游戏字典关键词的位集。
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(transparent)]
pub struct KeywordBitset([u64; 2]);

impl KeywordBitset {
    #[inline]
    pub const fn from_words(words: [u64; 2]) -> Self {
        Self(words)
    }

    #[inline]
    pub const fn words(self) -> [u64; 2] {
        self.0
    }

    #[inline]
    pub fn contains(self, keyword: u8) -> bool {
        let word = usize::from(keyword / 64);
        self.0
            .get(word)
            .is_some_and(|value| value & (1 << (keyword % 64)) != 0)
    }

    #[inline]
    pub fn with(mut self, keyword: u8, present: bool) -> Option<Self> {
        let word = self.0.get_mut(usize::from(keyword / 64))?;
        let bit = 1 << (keyword % 64);
        if present {
            *word |= bit;
        } else {
            *word &= !bit;
        }
        Some(self)
    }
}

/// 区域的整数类型、所有席位与揭示范围。
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ZoneSpec {
    pub kind: u8,
    pub owner: Option<SeatId>,
    pub visible_to: SeatMask,
}

/// 区内下标相对该区起点，供实体直接反向定位。
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Location {
    pub zone: ZoneId,
    pub slot: u16,
}

/// 绑定冻结包牌定义的局内实体记录。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EntityState {
    pub definition: CardDefId,
    pub incarnation: Incarnation,
    pub owner: SeatId,
    pub controller: SeatId,
    /// 游戏字典定义的对象朝向。
    pub orientation: u8,
    pub keywords: KeywordBitset,
}

impl Default for EntityState {
    fn default() -> Self {
        Self {
            definition: CardDefId(0),
            incarnation: Incarnation(0),
            owner: SeatId::default(),
            controller: SeatId::default(),
            orientation: 0,
            keywords: KeywordBitset::default(),
        }
    }
}

/// 区域变更是否使旧对象引用失效，由游戏调度器选择。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IncarnationChange {
    Preserve,
    Advance,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WorldError {
    SeatCount(u8),
    SeatUnavailable(SeatId),
    VisibilityOutsideSession(SeatMask),
    ZoneCapacity,
    EntityCapacity,
    NoZone(ZoneId),
    NoEntity(EntityId),
    StaleEntity(EntityRef),
    PositionOutOfRange(Location),
    IncarnationOverflow(EntityId),
    InvalidSavepoint,
    SavepointExhausted,
}

impl fmt::Display for WorldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SeatCount(count) => write!(f, "invalid seat count {count}; expected 2 through 8"),
            Self::SeatUnavailable(seat) => write!(f, "no seat {} in this session", seat.index()),
            Self::VisibilityOutsideSession(mask) => {
                write!(f, "visibility mask {} includes a missing seat", mask.bits())
            }
            Self::ZoneCapacity => f.write_str("zone capacity exhausted"),
            Self::EntityCapacity => f.write_str("entity capacity exhausted"),
            Self::NoZone(zone) => write!(f, "unknown zone {}", zone.0),
            Self::NoEntity(entity) => write!(f, "unknown entity {}", entity.0),
            Self::StaleEntity(reference) => write!(
                f,
                "entity {} no longer has incarnation {}",
                reference.entity.0, reference.incarnation.0
            ),
            Self::PositionOutOfRange(location) => {
                write!(f, "slot {} outside zone {}", location.slot, location.zone.0)
            }
            Self::IncarnationOverflow(entity) => {
                write!(f, "incarnation exhausted for entity {}", entity.0)
            }
            Self::InvalidSavepoint => f.write_str("savepoint is stale, foreign, or out of order"),
            Self::SavepointExhausted => f.write_str("savepoint identifiers exhausted"),
        }
    }
}

impl std::error::Error for WorldError {}

/// 按接收区域的所有者和在场来源匹配移区替代。配置取自规则包，不保存对局实体引用。
#[derive(Clone, Debug)]
pub struct ZoneRedirect {
    pub provider: CardDefId,
    pub active_kinds: Vec<u8>,
    pub destination: ZoneId,
    pub except_from: ZoneId,
    pub redirect_to: ZoneId,
}

/// 区位、实体和有序成员位于一个连续数据块内。
pub struct WorldState {
    redirects: Arc<[ZoneRedirect]>,
    storage: Arc<Storage>,
    trail: UndoTrail,
    seats: u8,
    identity: u64,
    revision: u64,
    characteristics_revision: u64,
    membership_revision: u64,
    projection_changes: [u128; PROJECTION_HISTORY],
}

impl Clone for WorldState {
    /// 为当前事实创建独立分支，首次写入时复制存储。源会话的试算保存点仍属于源会话。
    fn clone(&self) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            redirects: Arc::clone(&self.redirects),
            trail: UndoTrail::default(),
            seats: self.seats,
            identity: world_identity(),
            revision: 0,
            characteristics_revision: 0,
            membership_revision: 0,
            projection_changes: [0; PROJECTION_HISTORY],
        }
    }
}

impl WorldState {
    pub fn new(seats: u8) -> Result<Self, WorldError> {
        if !(2..=SeatId::MAX_SEATS).contains(&seats) {
            return Err(WorldError::SeatCount(seats));
        }
        Ok(Self {
            storage: Arc::default(),
            redirects: Arc::default(),
            trail: UndoTrail::default(),
            seats,
            identity: world_identity(),
            revision: 0,
            characteristics_revision: 0,
            membership_revision: 0,
            projection_changes: [0; PROJECTION_HISTORY],
        })
    }

    #[inline]
    pub const fn seat_count(&self) -> u8 {
        self.seats
    }

    pub const fn storage_bytes() -> usize {
        size_of::<Storage>()
    }

    #[inline]
    pub fn entity_count(&self) -> u16 {
        self.storage.entity_count
    }

    #[inline]
    pub fn zone_count(&self) -> u8 {
        self.storage.zone_count
    }

    #[inline]
    pub fn entity(&self, id: EntityId) -> Option<&EntityState> {
        self.storage.location(id)?;
        Some(&self.storage.entities[usize::from(id.0)])
    }

    /// Iterates over live entities in ascending ID order.
    #[inline]
    pub fn entities(&self) -> impl ExactSizeIterator<Item = (EntityId, &EntityState)> {
        self.storage.entities()
    }

    #[inline]
    pub(crate) fn entity_index_bound(&self) -> usize {
        usize::from(self.storage.entity_bound)
    }

    #[inline]
    pub(crate) const fn cache_key(&self) -> (u64, u64) {
        (self.identity, self.revision)
    }

    #[inline]
    pub(crate) const fn membership_key(&self) -> (u64, u64) {
        (self.identity, self.membership_revision)
    }

    #[inline]
    pub const fn characteristics_key(&self) -> (u64, u64) {
        (self.identity, self.characteristics_revision)
    }

    /// Zones that may differ from a recent projection of this world.
    #[inline]
    pub(crate) fn changed_zones_since(&self, key: Option<(u64, u64)>) -> u128 {
        let Some((identity, revision)) = key else {
            return u128::MAX;
        };
        if identity != self.identity
            || self.revision.wrapping_sub(revision) > PROJECTION_HISTORY as u64
        {
            return u128::MAX;
        }
        (revision..self.revision).fold(0, |dirty, prior| {
            dirty | self.projection_changes[(prior + 1) as usize % PROJECTION_HISTORY]
        })
    }

    /// Whether additional game-owned state would need to join a world transaction.
    #[inline]
    pub fn has_savepoint(&self) -> bool {
        self.trail.is_open()
    }

    #[inline]
    pub fn zone(&self, id: ZoneId) -> Option<ZoneSpec> {
        self.storage.zone(id)
    }

    #[inline]
    pub fn members(&self, id: ZoneId) -> Option<&[EntityId]> {
        self.storage.members(id)
    }

    #[inline]
    pub fn locate(&self, entity: EntityId) -> Option<Location> {
        self.storage.location(entity)
    }

    #[inline]
    pub fn bind_entity(&self, entity: EntityId) -> Option<EntityRef> {
        let incarnation = self.entity(entity)?.incarnation;
        Some(EntityRef {
            entity,
            incarnation,
        })
    }

    #[inline]
    pub fn resolve_entity(&self, reference: EntityRef) -> Option<&EntityState> {
        self.entity(reference.entity)
            .filter(|entity| entity.incarnation == reference.incarnation)
    }

    /// Compare a current object with a reference captured before it moved.
    /// The captured incarnation must belong to this allocation of the ID.
    #[inline]
    pub fn same_object(&self, active: EntityRef, prior: EntityRef) -> bool {
        active.entity == prior.entity
            && prior.incarnation <= active.incarnation
            && self.resolve_entity(active).is_some()
            && prior.incarnation >= self.storage.allocation_starts[usize::from(active.entity.0)]
    }

    pub fn add_zone(&mut self, zone: ZoneSpec) -> Result<ZoneId, WorldError> {
        if usize::from(self.storage.zone_count) == ZONE_CAPACITY {
            return Err(WorldError::ZoneCapacity);
        }
        if let Some(owner) = zone.owner {
            self.check_seat(owner)?;
        }
        let all_seats = (1u16 << self.seats) - 1;
        if u16::from(zone.visible_to.bits()) & !all_seats != 0 {
            return Err(WorldError::VisibilityOutsideSession(zone.visible_to));
        }
        let id = self.storage_mut().add_zone(zone);
        self.trail.record(UndoEntry::AddZone);
        self.changed_membership_in_zones(1 << id.0);
        Ok(id)
    }

    pub fn add_entity(
        &mut self,
        mut entity: EntityState,
        to: Location,
    ) -> Result<EntityId, WorldError> {
        self.check_seat(entity.owner)?;
        self.check_seat(entity.controller)?;
        let zone_len = self.zone_len(to.zone)?;
        if usize::from(to.slot) > zone_len {
            return Err(WorldError::PositionOutOfRange(to));
        }
        let (id, vacant_incarnation) = self
            .storage
            .available_entity()
            .ok_or(WorldError::EntityCapacity)?;
        let index = usize::from(id.0);
        let storage = self.storage_mut();
        let prior_start = storage.allocation_starts[index];
        if let Some(vacant) = vacant_incarnation {
            entity.incarnation = entity.incarnation.max(Incarnation(vacant.0 + 1));
            storage.allocation_starts[index] = entity.incarnation;
        } else {
            storage.entity_bound += 1;
        }
        storage.entities[index] = entity;
        storage.insert(id, to);
        storage.entity_count += 1;
        self.trail.record(UndoEntry::AddEntity {
            entity: id,
            vacant_incarnation,
            prior_start,
        });
        self.changed_membership_in_zones(1 << to.zone.0);
        Ok(id)
    }

    /// Remove the current incarnation from its zone and release its ID for
    /// reuse. Existing references cannot resolve to the replacement.
    pub fn retire_entity(&mut self, reference: EntityRef) -> Result<(), WorldError> {
        let prior = self
            .resolve_entity(reference)
            .copied()
            .ok_or(WorldError::StaleEntity(reference))?;
        let entity = reference.entity;
        let storage = self.storage_mut();
        let location = storage.locations[usize::from(entity.0)];
        storage.remove(entity);
        storage.entity_count -= 1;
        storage.entities[usize::from(entity.0)] = EntityState {
            incarnation: prior.incarnation,
            ..EntityState::default()
        };
        self.trail.record(UndoEntry::RetireEntity {
            entity,
            location,
            prior,
        });
        self.changed_membership_in_zones(1 << location.zone.0);
        Ok(())
    }

    /// 安装规则包的不可变路由表。调用方在创建对局时提供，分支共享配置。
    pub fn with_zone_redirects(mut self, rules: Arc<[ZoneRedirect]>) -> Self {
        self.redirects = rules;
        self
    }

    /// 在推进化身之前求出实际目的地。同区重排和豁免来源保持原位。
    pub fn move_destination(&self, from: ZoneId, to: ZoneId) -> ZoneId {
        if from == to {
            return to;
        }
        for rule in self
            .redirects
            .iter()
            .filter(|r| r.destination == to && r.except_from != from)
        {
            let Some(owner) = self.zone(to).and_then(|zone| zone.owner) else {
                continue;
            };
            if (0..self.zone_count()).map(ZoneId).any(|zone| {
                self.zone(zone)
                    .is_some_and(|z| rule.active_kinds.contains(&z.kind))
                    && self.members(zone).unwrap_or_default().iter().any(|&id| {
                        self.entity(id).is_some_and(|card| {
                            card.definition == rule.provider && card.controller == owner
                        })
                    })
            }) {
                return rule.redirect_to;
            }
        }
        to
    }

    /// 移动实体，`to.slot` 为移除原位置后的最终区内下标。
    pub fn move_entity(
        &mut self,
        entity: EntityId,
        to: Location,
        incarnation_change: IncarnationChange,
    ) -> Result<(), WorldError> {
        let from = self.locate(entity).ok_or(WorldError::NoEntity(entity))?;
        let destination = self.move_destination(from.zone, to.zone);
        let to = if destination != to.zone {
            Location {
                zone: destination,
                slot: self.zone_len(destination)? as u16,
            }
        } else {
            to
        };
        let same_zone = from.zone == to.zone;
        let available = self.zone_len(to.zone)? - usize::from(same_zone);
        if usize::from(to.slot) > available {
            return Err(WorldError::PositionOutOfRange(to));
        }
        if from == to {
            return Ok(());
        }
        let index = usize::from(entity.0);
        let prior = self.storage.entities[index].incarnation;
        let next = if !same_zone && incarnation_change == IncarnationChange::Advance {
            Incarnation(
                prior
                    .0
                    .checked_add(1)
                    .ok_or(WorldError::IncarnationOverflow(entity))?,
            )
        } else {
            prior
        };
        let storage = self.storage_mut();
        storage.move_to(entity, to);
        storage.entities[index].incarnation = next;
        self.trail.record(UndoEntry::Move {
            entity,
            location: from,
            incarnation: prior,
        });
        let zones = (1 << from.zone.0) | (1 << to.zone.0);
        if same_zone {
            self.changed_projection(zones);
        } else {
            self.changed_membership_in_zones(zones);
        }
        Ok(())
    }

    pub fn set_controller(
        &mut self,
        entity: EntityId,
        controller: SeatId,
    ) -> Result<(), WorldError> {
        self.check_seat(controller)?;
        let prior = self
            .entity(entity)
            .ok_or(WorldError::NoEntity(entity))?
            .controller;
        if controller != prior {
            self.storage_mut().entities[usize::from(entity.0)].controller = controller;
            self.trail.record(UndoEntry::Controller { entity, prior });
            self.changed_in_zones(self.entity_zone_bit(entity));
        }
        Ok(())
    }

    /// Replace an object's definition without leaving its current zone or changing its identity.
    pub fn set_definition(
        &mut self,
        entity: EntityId,
        definition: CardDefId,
    ) -> Result<(), WorldError> {
        let prior = self
            .entity(entity)
            .ok_or(WorldError::NoEntity(entity))?
            .definition;
        if definition != prior {
            self.storage_mut().entities[usize::from(entity.0)].definition = definition;
            self.trail.record(UndoEntry::Definition { entity, prior });
            self.changed_in_zones(self.entity_zone_bit(entity));
        }
        Ok(())
    }

    pub fn set_keywords(
        &mut self,
        entity: EntityId,
        keywords: KeywordBitset,
    ) -> Result<(), WorldError> {
        let prior = self
            .entity(entity)
            .ok_or(WorldError::NoEntity(entity))?
            .keywords;
        if keywords != prior {
            self.storage_mut().entities[usize::from(entity.0)].keywords = keywords;
            self.trail.record(UndoEntry::Keywords { entity, prior });
            self.changed_in_zones(self.entity_zone_bit(entity));
        }
        Ok(())
    }

    pub fn set_orientation(&mut self, entity: EntityId, orientation: u8) -> Result<(), WorldError> {
        let prior = self
            .entity(entity)
            .ok_or(WorldError::NoEntity(entity))?
            .orientation;
        if orientation != prior {
            self.storage_mut().entities[usize::from(entity.0)].orientation = orientation;
            self.trail.record(UndoEntry::Orientation { entity, prior });
            self.changed_projection(self.entity_zone_bit(entity));
        }
        Ok(())
    }

    pub fn begin(&mut self) -> Result<Savepoint, WorldError> {
        self.trail.begin().ok_or(WorldError::SavepointExhausted)
    }

    /// 提交最内层试算。外层试算仍能撤销这段修改。
    pub fn commit(&mut self, mark: Savepoint) -> Result<(), WorldError> {
        if self.trail.commit(mark) {
            Ok(())
        } else {
            Err(WorldError::InvalidSavepoint)
        }
    }

    pub fn rollback(&mut self, mark: Savepoint) -> Result<(), WorldError> {
        let mut entries = self
            .trail
            .rollback_entries(mark)
            .ok_or(WorldError::InvalidSavepoint)?;
        let Some(first) = entries.next() else {
            return Ok(());
        };
        let storage = Arc::make_mut(&mut self.storage);
        for entry in std::iter::once(first).chain(entries) {
            match entry {
                UndoEntry::AddZone => storage.remove_last_zone(),
                UndoEntry::AddEntity {
                    entity,
                    vacant_incarnation,
                    prior_start,
                } => {
                    storage.remove(entity);
                    storage.entity_count -= 1;
                    if vacant_incarnation.is_none() {
                        storage.entity_bound -= 1;
                    }
                    let index = usize::from(entity.0);
                    storage.allocation_starts[index] = prior_start;
                    storage.entities[index] = EntityState {
                        incarnation: vacant_incarnation.unwrap_or_default(),
                        ..EntityState::default()
                    };
                }
                UndoEntry::RetireEntity {
                    entity,
                    location,
                    prior,
                } => {
                    storage.entities[usize::from(entity.0)] = prior;
                    storage.insert(entity, location);
                    storage.entity_count += 1;
                }
                UndoEntry::Move {
                    entity,
                    location,
                    incarnation,
                } => {
                    storage.move_to(entity, location);
                    storage.entities[usize::from(entity.0)].incarnation = incarnation;
                }
                UndoEntry::Controller { entity, prior } => {
                    storage.entities[usize::from(entity.0)].controller = prior;
                }
                UndoEntry::Definition { entity, prior } => {
                    storage.entities[usize::from(entity.0)].definition = prior;
                }
                UndoEntry::Keywords { entity, prior } => {
                    storage.entities[usize::from(entity.0)].keywords = prior;
                }
                UndoEntry::Orientation { entity, prior } => {
                    storage.entities[usize::from(entity.0)].orientation = prior;
                }
            }
        }
        self.changed();
        Ok(())
    }

    fn storage_mut(&mut self) -> &mut Storage {
        Arc::make_mut(&mut self.storage)
    }

    fn changed(&mut self) {
        self.changed_membership_in_zones(u128::MAX);
    }

    fn changed_membership_in_zones(&mut self, zones: u128) {
        self.membership_revision = self.membership_revision.wrapping_add(1);
        self.changed_in_zones(zones);
    }

    fn changed_in_zones(&mut self, zones: u128) {
        self.characteristics_revision = self.characteristics_revision.wrapping_add(1);
        self.changed_projection(zones);
    }

    fn changed_projection(&mut self, zones: u128) {
        self.revision = self.revision.wrapping_add(1);
        self.projection_changes[self.revision as usize % PROJECTION_HISTORY] = zones;
        if self.revision == 0 {
            self.identity = world_identity();
            self.characteristics_revision = 0;
            self.membership_revision = 0;
        }
    }

    fn entity_zone_bit(&self, entity: EntityId) -> u128 {
        1 << self
            .locate(entity)
            .expect("a changed entity is live")
            .zone
            .0
    }

    fn zone_len(&self, zone: ZoneId) -> Result<usize, WorldError> {
        self.members(zone)
            .map(<[EntityId]>::len)
            .ok_or(WorldError::NoZone(zone))
    }

    fn check_seat(&self, seat: SeatId) -> Result<(), WorldError> {
        if seat.index() < self.seats {
            Ok(())
        } else {
            Err(WorldError::SeatUnavailable(seat))
        }
    }
}

#[cfg(test)]
mod tests;
