//! 绑定规则包的版本化世界快照，供受信任的恢复和回放路径使用。

use std::fmt;

use sha2::{Digest, Sha256};

use super::{
    CardDefId, ENTITY_CAPACITY, EntityId, EntityState, Incarnation, KeywordBitset, Location,
    SeatId, SeatMask, WorldError, WorldState, ZONE_CAPACITY, ZoneId, ZoneSpec,
};

const MAGIC: &[u8; 8] = b"TCGWLD\0\0";
const DENSE_VERSION: u16 = 1;
const SLOT_VERSION: u16 = 2;
const HASH_OFFSET: usize = 52;
const HEAD_LEN: usize = HASH_OFFSET + 32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SnapshotIdentity {
    pub pack_sha256: [u8; 32],
    pub ir_abi_version: u16,
    pub dialect_abi_version: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SnapshotError {
    OpenSavepoint,
    InvalidHeader,
    IdentityMismatch,
    ChecksumMismatch,
    Truncated,
    TrailingBytes,
    Capacity,
    InvalidSlotTag(u8),
    InvalidAllocationStart(EntityId),
    InvalidEntityIndex(u16),
    DuplicateEntity(EntityId),
    MissingEntity,
    InvalidSeat(u8),
    World(WorldError),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OpenSavepoint => f.write_str("world snapshot requires a committed state"),
            Self::InvalidHeader => f.write_str("invalid world snapshot header"),
            Self::IdentityMismatch => {
                f.write_str("world snapshot belongs to another rules pack or ABI")
            }
            Self::ChecksumMismatch => f.write_str("world snapshot checksum mismatch"),
            Self::Truncated => f.write_str("truncated world snapshot"),
            Self::TrailingBytes => f.write_str("trailing bytes in world snapshot"),
            Self::Capacity => f.write_str("world snapshot exceeds storage capacity"),
            Self::InvalidSlotTag(tag) => write!(f, "invalid snapshot entity slot tag {tag}"),
            Self::InvalidAllocationStart(id) => {
                write!(f, "invalid snapshot allocation start for entity {}", id.0)
            }
            Self::InvalidEntityIndex(index) => write!(f, "invalid snapshot entity index {index}"),
            Self::DuplicateEntity(id) => {
                write!(f, "snapshot entity {} occurs more than once", id.0)
            }
            Self::MissingEntity => f.write_str("snapshot entity is missing from all zones"),
            Self::InvalidSeat(seat) => write!(f, "invalid snapshot seat {seat}"),
            Self::World(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for SnapshotError {}

impl From<WorldError> for SnapshotError {
    fn from(error: WorldError) -> Self {
        Self::World(error)
    }
}

impl WorldState {
    /// 保存所有生效的世界事实。活动试算结束后可保存挂起决策。
    pub fn snapshot(&self, identity: SnapshotIdentity) -> Result<Vec<u8>, SnapshotError> {
        if self.has_savepoint() {
            return Err(SnapshotError::OpenSavepoint);
        }
        check_identity(identity)?;
        let bound = self.storage.entity_bound;
        let slot_records = bound != self.entity_count()
            || self.storage.allocation_starts[..usize::from(bound)]
                .iter()
                .any(|start| start.0 != 0);
        let version = if slot_records {
            SLOT_VERSION
        } else {
            DENSE_VERSION
        };
        let mut output = Vec::with_capacity(
            HEAD_LEN + usize::from(bound) * 34 + usize::from(self.zone_count()) * 5,
        );
        output.extend(MAGIC);
        output.extend(version.to_le_bytes());
        output.extend(identity.ir_abi_version.to_le_bytes());
        output.extend(identity.dialect_abi_version.to_le_bytes());
        output.extend([self.seat_count(), 0]);
        output.extend(u16::from(self.zone_count()).to_le_bytes());
        output.extend(bound.to_le_bytes());
        output.extend(identity.pack_sha256);
        output.extend([0; 32]);
        for index in 0..bound {
            let offset = usize::from(index);
            let entity = &self.storage.entities[offset];
            if slot_records {
                let live = self.locate(EntityId(index)).is_some();
                output.push(u8::from(live));
                output.extend(self.storage.allocation_starts[offset].0.to_le_bytes());
                if !live {
                    output.extend(entity.incarnation.0.to_le_bytes());
                    continue;
                }
            }
            output.extend(entity.definition.0.to_le_bytes());
            output.extend(entity.incarnation.0.to_le_bytes());
            output.extend([
                entity.owner.index(),
                entity.controller.index(),
                entity.orientation,
            ]);
            for word in entity.keywords.words() {
                output.extend(word.to_le_bytes());
            }
        }
        for zone in (0..self.zone_count()).map(ZoneId) {
            let spec = self.zone(zone).expect("live zone");
            let occupants = self.members(zone).expect("live zone");
            output.extend([
                spec.kind,
                spec.owner.map_or(u8::MAX, SeatId::index),
                spec.visible_to.bits(),
            ]);
            output.extend((occupants.len() as u16).to_le_bytes());
            for occupant in occupants {
                output.extend(occupant.0.to_le_bytes());
            }
        }
        let digest = checksum(&output);
        output[HASH_OFFSET..HEAD_LEN].copy_from_slice(&digest);
        Ok(output)
    }

    /// 在相同包身份下恢复有序区域与实体索引。恢复分支使用独立的内部缓存身份。
    pub fn restore_snapshot(
        bytes: &[u8],
        expected: SnapshotIdentity,
    ) -> Result<Self, SnapshotError> {
        check_identity(expected)?;
        if bytes.len() < HEAD_LEN {
            return Err(SnapshotError::Truncated);
        }
        let mut input = Input(bytes);
        if &input.take::<8>()? != MAGIC {
            return Err(SnapshotError::InvalidHeader);
        }
        let version = input.u16()?;
        if !matches!(version, DENSE_VERSION | SLOT_VERSION) {
            return Err(SnapshotError::InvalidHeader);
        }
        let ir_abi_version = input.u16()?;
        let dialect_abi_version = input.u16()?;
        let [seats, padding] = input.take()?;
        if padding != 0 {
            return Err(SnapshotError::InvalidHeader);
        }
        let zones = input.u16()?;
        let bound = input.u16()?;
        let pack_sha256 = input.take()?;
        let actual = SnapshotIdentity {
            pack_sha256,
            ir_abi_version,
            dialect_abi_version,
        };
        if actual != expected {
            return Err(SnapshotError::IdentityMismatch);
        }
        let hash = input.take::<32>()?;
        if hash != checksum(bytes) {
            return Err(SnapshotError::ChecksumMismatch);
        }
        if usize::from(zones) > ZONE_CAPACITY || usize::from(bound) > ENTITY_CAPACITY {
            return Err(SnapshotError::Capacity);
        }

        let mut world = Self::new(seats)?;
        let mut live = [false; ENTITY_CAPACITY];
        let mut count = 0;
        let storage = world.storage_mut();
        for (index, ((entity, start), live)) in storage
            .entities
            .iter_mut()
            .zip(&mut storage.allocation_starts)
            .zip(&mut live)
            .take(usize::from(bound))
            .enumerate()
        {
            *live = if version == SLOT_VERSION {
                let [tag] = input.take()?;
                if tag > 1 {
                    return Err(SnapshotError::InvalidSlotTag(tag));
                }
                *start = Incarnation(input.u32()?);
                tag == 1
            } else {
                true
            };
            if *live {
                *entity = input.entity(seats)?;
                count += 1;
            } else {
                entity.incarnation = Incarnation(input.u32()?);
            }
            if *start > entity.incarnation {
                return Err(SnapshotError::InvalidAllocationStart(EntityId(
                    index as u16,
                )));
            }
        }
        let mut seen = [false; ENTITY_CAPACITY];
        for _ in 0..zones {
            let [kind, owner, mask] = input.take()?;
            let owner = (owner != u8::MAX).then(|| seat(owner, seats)).transpose()?;
            let zone = world.add_zone(ZoneSpec {
                kind,
                owner,
                visible_to: SeatMask::from_bits(mask),
            })?;
            let len = input.u16()?;
            if len > count {
                return Err(SnapshotError::Capacity);
            }
            for slot in 0..len {
                let index = input.u16()?;
                if index >= bound || !live[usize::from(index)] {
                    return Err(SnapshotError::InvalidEntityIndex(index));
                }
                let id = EntityId(index);
                if std::mem::replace(&mut seen[usize::from(index)], true) {
                    return Err(SnapshotError::DuplicateEntity(id));
                }
                world.storage_mut().insert(id, Location { zone, slot });
            }
        }
        if !input.0.is_empty() {
            return Err(SnapshotError::TrailingBytes);
        }
        if seen != live {
            return Err(SnapshotError::MissingEntity);
        }
        let storage = world.storage_mut();
        storage.entity_count = count;
        storage.entity_bound = bound;
        Ok(world)
    }
}

fn check_identity(identity: SnapshotIdentity) -> Result<(), SnapshotError> {
    if identity.pack_sha256 == [0; 32]
        || identity.ir_abi_version == 0
        || identity.dialect_abi_version == 0
    {
        return Err(SnapshotError::InvalidHeader);
    }
    Ok(())
}

fn seat(value: u8, seats: u8) -> Result<SeatId, SnapshotError> {
    SeatId::new(value)
        .filter(|_| value < seats)
        .ok_or(SnapshotError::InvalidSeat(value))
}

fn checksum(bytes: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(&bytes[..HASH_OFFSET]);
    hash.update(&bytes[HEAD_LEN..]);
    hash.finalize().into()
}

struct Input<'a>(&'a [u8]);

impl Input<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], SnapshotError> {
        let (head, remaining) = self.0.split_at_checked(N).ok_or(SnapshotError::Truncated)?;
        self.0 = remaining;
        Ok(head.try_into().expect("fixed number of bytes"))
    }

    fn u16(&mut self) -> Result<u16, SnapshotError> {
        Ok(u16::from_le_bytes(self.take()?))
    }
    fn u32(&mut self) -> Result<u32, SnapshotError> {
        Ok(u32::from_le_bytes(self.take()?))
    }
    fn u64(&mut self) -> Result<u64, SnapshotError> {
        Ok(u64::from_le_bytes(self.take()?))
    }

    fn entity(&mut self, seats: u8) -> Result<EntityState, SnapshotError> {
        let definition = CardDefId(self.u32()?);
        let incarnation = Incarnation(self.u32()?);
        let [owner, controller, orientation] = self.take()?;
        Ok(EntityState {
            definition,
            incarnation,
            owner: seat(owner, seats)?,
            controller: seat(controller, seats)?,
            orientation,
            keywords: KeywordBitset::from_words([self.u64()?, self.u64()?]),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::IncarnationChange;

    const PACK: SnapshotIdentity = SnapshotIdentity {
        pack_sha256: [7; 32],
        ir_abi_version: 1,
        dialect_abi_version: 2,
    };

    #[test]
    fn old_dense_bytes_restore_and_reserialize_without_changes() {
        let legacy = b"TCGWLD\0\0\x01\x00\x01\x00\x02\x00\x02\x00\
            \x01\x00\x01\x00\x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\
            \x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\x07\
            \x07\x07\x07\x07\x79\x73\x31\x6c\x41\x2c\x58\xaa\xa3\x39\x09\x15\
            \xe1\x59\x22\x3f\x15\xc2\x90\x60\xb9\x4a\x94\xfc\xd1\x03\x88\xd0\
            \x43\x28\xbb\xae\x2a\x00\x00\x00\x06\x00\x00\x00\x00\x01\x02\x08\
            \x00\x00\x00\x00\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00\x09\
            \xff\x03\x01\x00\x00\x00";
        let world = WorldState::restore_snapshot(legacy, PACK).unwrap();
        let (id, entity) = world.entities().next().unwrap();
        assert_eq!(id, EntityId(0));
        assert_eq!(entity.definition, CardDefId(42));
        assert_eq!(entity.incarnation, Incarnation(6));
        assert_eq!(entity.controller, SeatId::new(1).unwrap());
        assert_eq!(world.members(ZoneId(0)), Some([EntityId(0)].as_slice()));
        assert_eq!(world.snapshot(PACK).unwrap(), legacy);
    }

    #[test]
    fn restores_order_locations_and_changed_entities_byte_for_byte() {
        let mut world = WorldState::new(4).unwrap();
        let from = world.add_zone(ZoneSpec::default()).unwrap();
        let to = world
            .add_zone(ZoneSpec {
                kind: 7,
                owner: SeatId::new(3),
                visible_to: SeatMask::from_bits(12),
            })
            .unwrap();
        let first = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: from,
                    slot: 0,
                },
            )
            .unwrap();
        let second = world
            .add_entity(EntityState::default(), Location { zone: to, slot: 0 })
            .unwrap();
        world
            .move_entity(
                first,
                Location { zone: to, slot: 0 },
                IncarnationChange::Advance,
            )
            .unwrap();
        world.set_orientation(second, 2).unwrap();
        let bytes = world.snapshot(PACK).unwrap();
        assert_eq!(&bytes[8..10], &DENSE_VERSION.to_le_bytes());
        let mut restored = WorldState::restore_snapshot(&bytes, PACK).unwrap();
        assert_eq!(restored.snapshot(PACK).unwrap(), bytes);
        assert_eq!(restored.members(to), Some([first, second].as_slice()));
        assert_eq!(
            restored.locate(second),
            Some(Location { zone: to, slot: 1 })
        );
        assert_eq!(restored.entity(second).unwrap().orientation, 2);
        restored.set_orientation(second, 3).unwrap();
        assert_eq!(world.entity(second).unwrap().orientation, 2);
    }

    #[test]
    fn rejects_corruption_including_duplicate_membership() {
        let mut world = WorldState::new(2).unwrap();
        let zone = world.add_zone(ZoneSpec::default()).unwrap();
        world
            .add_entity(EntityState::default(), Location { zone, slot: 0 })
            .unwrap();
        world
            .add_entity(EntityState::default(), Location { zone, slot: 1 })
            .unwrap();
        let mut bytes = world.snapshot(PACK).unwrap();
        assert!(matches!(
            WorldState::restore_snapshot(&bytes[..12], PACK),
            Err(SnapshotError::Truncated)
        ));
        assert!(matches!(
            WorldState::restore_snapshot(
                &bytes,
                SnapshotIdentity {
                    pack_sha256: [8; 32],
                    ..PACK
                }
            ),
            Err(SnapshotError::IdentityMismatch)
        ));
        let len = bytes.len();
        bytes[len - 2..].copy_from_slice(&[0, 0]);
        assert!(matches!(
            WorldState::restore_snapshot(&bytes, PACK),
            Err(SnapshotError::ChecksumMismatch)
        ));
        let digest = checksum(&bytes);
        bytes[HASH_OFFSET..HEAD_LEN].copy_from_slice(&digest);
        assert!(matches!(
            WorldState::restore_snapshot(&bytes, PACK),
            Err(SnapshotError::DuplicateEntity(EntityId(0)))
        ));
        let mark = world.begin().unwrap();
        assert_eq!(world.snapshot(PACK), Err(SnapshotError::OpenSavepoint));
        world.rollback(mark).unwrap();
    }

    #[test]
    fn sparse_snapshot_preserves_retired_ids_including_trailing_slots() {
        let mut world = WorldState::new(2).unwrap();
        let zone = world.add_zone(ZoneSpec::default()).unwrap();
        let mut add = |slot, generation| {
            let id = world
                .add_entity(
                    EntityState {
                        incarnation: Incarnation(generation),
                        ..EntityState::default()
                    },
                    Location { zone, slot },
                )
                .unwrap();
            world.bind_entity(id).unwrap()
        };
        let kept = add(0, 2);
        let retired = add(1, 7);
        let trailing = add(2, 20);
        world.retire_entity(retired).unwrap();
        world.retire_entity(trailing).unwrap();

        let bytes = world.snapshot(PACK).unwrap();
        assert_eq!(&bytes[8..10], &SLOT_VERSION.to_le_bytes());
        let mut restored = WorldState::restore_snapshot(&bytes, PACK).unwrap();
        assert_eq!(restored.entity_count(), 1);
        assert_eq!(restored.members(zone), Some([kept.entity].as_slice()));
        assert_eq!(restored.snapshot(PACK).unwrap(), bytes);
        for (index, old) in [retired, trailing].into_iter().enumerate() {
            let new_id = restored
                .add_entity(
                    EntityState::default(),
                    Location {
                        zone,
                        slot: (index + 1) as u16,
                    },
                )
                .unwrap();
            assert_eq!(new_id, old.entity);
            assert_eq!(
                restored.bind_entity(new_id).unwrap().incarnation,
                Incarnation(old.incarnation.0 + 1)
            );
            assert_eq!(restored.resolve_entity(old), None);
        }
        let allocation = restored.bind_entity(retired.entity).unwrap();
        let other_zone = restored.add_zone(ZoneSpec::default()).unwrap();
        restored
            .move_entity(
                retired.entity,
                Location {
                    zone: other_zone,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        let history = restored.snapshot(PACK).unwrap();
        assert_eq!(&history[8..10], &SLOT_VERSION.to_le_bytes());
        let with_history = WorldState::restore_snapshot(&history, PACK).unwrap();
        let moved = with_history.bind_entity(retired.entity).unwrap();
        assert!(with_history.same_object(moved, allocation));
        assert!(!with_history.same_object(moved, retired));
        assert_eq!(with_history.snapshot(PACK).unwrap(), history);

        let mut invalid = bytes.clone();
        let member = invalid.len() - 2;
        invalid[member..].copy_from_slice(&retired.entity.0.to_le_bytes());
        let digest = checksum(&invalid);
        invalid[HASH_OFFSET..HEAD_LEN].copy_from_slice(&digest);
        assert!(matches!(
            WorldState::restore_snapshot(&invalid, PACK),
            Err(SnapshotError::InvalidEntityIndex(1))
        ));

        let mut invalid = bytes.clone();
        invalid[HEAD_LEN] = 2;
        let digest = checksum(&invalid);
        invalid[HASH_OFFSET..HEAD_LEN].copy_from_slice(&digest);
        assert!(matches!(
            WorldState::restore_snapshot(&invalid, PACK),
            Err(SnapshotError::InvalidSlotTag(2))
        ));

        let mut invalid = bytes;
        invalid[HEAD_LEN + 1..HEAD_LEN + 5].copy_from_slice(&3u32.to_le_bytes());
        let digest = checksum(&invalid);
        invalid[HASH_OFFSET..HEAD_LEN].copy_from_slice(&digest);
        assert!(matches!(
            WorldState::restore_snapshot(&invalid, PACK),
            Err(SnapshotError::InvalidAllocationStart(EntityId(0)))
        ));
    }
}
