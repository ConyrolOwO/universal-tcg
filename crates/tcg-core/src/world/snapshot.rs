//! 绑定规则包的版本化世界快照，供受信任的恢复和回放路径使用。

use std::fmt;

use sha2::{Digest, Sha256};

use super::{
    CardDefId, ENTITY_CAPACITY, EntityId, EntityState, Incarnation, KeywordBitset, Location,
    SeatId, SeatMask, WorldError, WorldState, ZONE_CAPACITY, ZoneId, ZoneSpec,
};

const MAGIC: &[u8; 8] = b"TCGWLD\0\0";
const VERSION: u16 = 1;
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
        let mut output = Vec::with_capacity(
            HEAD_LEN + usize::from(self.entity_count()) * 29 + usize::from(self.zone_count()) * 5,
        );
        output.extend(MAGIC);
        output.extend(VERSION.to_le_bytes());
        output.extend(identity.ir_abi_version.to_le_bytes());
        output.extend(identity.dialect_abi_version.to_le_bytes());
        output.extend([self.seat_count(), 0]);
        output.extend(u16::from(self.zone_count()).to_le_bytes());
        output.extend(self.entity_count().to_le_bytes());
        output.extend(identity.pack_sha256);
        output.extend([0; 32]);
        for (_, entity) in self.entities() {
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
        if &input.take::<8>()? != MAGIC || input.u16()? != VERSION {
            return Err(SnapshotError::InvalidHeader);
        }
        let ir_abi_version = input.u16()?;
        let dialect_abi_version = input.u16()?;
        let [seats, padding] = input.take()?;
        if padding != 0 {
            return Err(SnapshotError::InvalidHeader);
        }
        let zones = input.u16()?;
        let count = input.u16()?;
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
        if usize::from(zones) > ZONE_CAPACITY || usize::from(count) > ENTITY_CAPACITY {
            return Err(SnapshotError::Capacity);
        }

        let mut world = Self::new(seats)?;
        for entity in world.storage.entities.iter_mut().take(usize::from(count)) {
            let definition = CardDefId(input.u32()?);
            let incarnation = Incarnation(input.u32()?);
            let [owner, controller, orientation] = input.take()?;
            let owner = seat(owner, seats)?;
            let controller = seat(controller, seats)?;
            let keywords = KeywordBitset::from_words([input.u64()?, input.u64()?]);
            *entity = EntityState {
                definition,
                incarnation,
                owner,
                controller,
                orientation,
                keywords,
            };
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
                if index >= count {
                    return Err(SnapshotError::InvalidEntityIndex(index));
                }
                let id = EntityId(index);
                if std::mem::replace(&mut seen[usize::from(index)], true) {
                    return Err(SnapshotError::DuplicateEntity(id));
                }
                world.storage.insert(id, Location { zone, slot });
            }
        }
        if !input.0.is_empty() {
            return Err(SnapshotError::TrailingBytes);
        }
        if seen[..usize::from(count)].contains(&false) {
            return Err(SnapshotError::MissingEntity);
        }
        world.storage.entity_count = count;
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
}
