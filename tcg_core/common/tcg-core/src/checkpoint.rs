//! 绑定同一规则包的世界、随机序列、资源余额及外部组件快照。

use std::fmt;

use sha2::{Digest, Sha256};

use crate::{
    SeatId, SnapshotError, SnapshotIdentity, WorldState,
    play::{ResourceId, ResourcePools},
    random::{RngError, Xoshiro256PlusPlus},
};

const MAGIC: [u8; 8] = *b"TCGCKPT\0";
const VERSION: u16 = 1;
const HASH_OFFSET: usize = 60;
const HEADER_LEN: usize = HASH_OFFSET + 32;
const MAX_WORLD_BYTES: usize = 64 * 1024;
const MAX_COMPONENT_BYTES: usize = 8 * 1024 * 1024;
const MAX_TOTAL_BYTES: usize = 16 * 1024 * 1024;
const MAX_COMPONENTS: usize = 256;

/// 组件编号由调用方约定。载荷的版本及其他语义由对应组件校验。
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CheckpointExtension<'a> {
    pub id: u32,
    pub bytes: &'a [u8],
}

pub struct CoreCheckpoint<'a> {
    pub identity: SnapshotIdentity,
    pub world: WorldState,
    pub rng: Xoshiro256PlusPlus,
    pub resources: ResourcePools,
    extensions: Vec<CheckpointExtension<'a>>,
}

impl<'a> CoreCheckpoint<'a> {
    pub fn extensions(&self) -> &[CheckpointExtension<'a>] {
        &self.extensions
    }

    pub fn extension(&self, id: u32) -> Option<&'a [u8]> {
        let index = self
            .extensions
            .binary_search_by_key(&id, |extension| extension.id)
            .ok()?;
        Some(self.extensions[index].bytes)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CheckpointError {
    InvalidHeader,
    UnsupportedVersion(u16),
    IdentityMismatch,
    ChecksumMismatch,
    Truncated,
    TrailingBytes,
    SizeLimit,
    ResourceLayout,
    DuplicateExtension(u32),
    ExtensionOrder { previous: u32, next: u32 },
    World(SnapshotError),
    Random(RngError),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidHeader => f.write_str("invalid core checkpoint header"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported core checkpoint version {version}")
            }
            Self::IdentityMismatch => {
                f.write_str("core checkpoint belongs to another rules pack or ABI")
            }
            Self::ChecksumMismatch => f.write_str("core checkpoint checksum mismatch"),
            Self::Truncated => f.write_str("truncated core checkpoint"),
            Self::TrailingBytes => f.write_str("trailing bytes in core checkpoint"),
            Self::SizeLimit => f.write_str("core checkpoint exceeds the supported size"),
            Self::ResourceLayout => f.write_str("invalid core checkpoint resource layout"),
            Self::DuplicateExtension(id) => write!(f, "duplicate checkpoint component {id}"),
            Self::ExtensionOrder { previous, next } => {
                write!(f, "checkpoint component {next} occurs after {previous}")
            }
            Self::World(error) => error.fmt(f),
            Self::Random(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for CheckpointError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::World(error) => Some(error),
            Self::Random(error) => Some(error),
            _ => None,
        }
    }
}

/// 保存已经提交的世界及资源。扩展按编号写入，未提供的组件保持缺席。
pub fn encode_checkpoint(
    world: &WorldState,
    rng: &Xoshiro256PlusPlus,
    resources: &ResourcePools,
    identity: SnapshotIdentity,
    extensions: &[CheckpointExtension<'_>],
) -> Result<Vec<u8>, CheckpointError> {
    if extensions.len() > MAX_COMPONENTS {
        return Err(CheckpointError::SizeLimit);
    }
    let mut extensions = extensions.to_vec();
    extensions.sort_unstable_by_key(|extension| extension.id);
    for pair in extensions.windows(2) {
        if pair[0].id == pair[1].id {
            return Err(CheckpointError::DuplicateExtension(pair[0].id));
        }
    }
    let world = world.snapshot(identity).map_err(CheckpointError::World)?;
    if world.len() > MAX_WORLD_BYTES {
        return Err(CheckpointError::SizeLimit);
    }
    let width = resource_width(resources);
    let mut total =
        HEADER_LEN + world.len() + 32 + usize::from(SeatId::MAX_SEATS) * usize::from(width) * 4;
    for extension in &extensions {
        if extension.bytes.len() > MAX_COMPONENT_BYTES {
            return Err(CheckpointError::SizeLimit);
        }
        total = total
            .checked_add(8 + extension.bytes.len())
            .filter(|&size| size <= MAX_TOTAL_BYTES)
            .ok_or(CheckpointError::SizeLimit)?;
    }

    // All integers in the header and body have a fixed little-endian encoding.
    let mut output = Vec::with_capacity(total);
    output.extend(MAGIC);
    output.extend(VERSION.to_le_bytes());
    output.extend(identity.ir_abi_version.to_le_bytes());
    output.extend(identity.dialect_abi_version.to_le_bytes());
    output.extend([SeatId::MAX_SEATS, 0]);
    output.extend(identity.pack_sha256);
    output.extend((world.len() as u32).to_le_bytes());
    output.extend(width.to_le_bytes());
    output.extend((extensions.len() as u16).to_le_bytes());
    output.extend(((total - HEADER_LEN) as u32).to_le_bytes());
    output.extend([0; 32]);

    output.extend(world);
    output.extend(rng.to_le_bytes());
    for seat in (0..SeatId::MAX_SEATS).filter_map(SeatId::new) {
        for resource in 0..width {
            let amount = resources
                .amount(seat, ResourceId(resource as u8))
                .ok_or(CheckpointError::ResourceLayout)?;
            output.extend(amount.to_le_bytes());
        }
    }
    for extension in extensions {
        output.extend(extension.id.to_le_bytes());
        output.extend((extension.bytes.len() as u32).to_le_bytes());
        output.extend(extension.bytes);
    }
    let hash = checksum(&output);
    output[HASH_OFFSET..HEADER_LEN].copy_from_slice(&hash);
    Ok(output)
}

/// 恢复独立的世界和随机源。扩展只借用原字节，调用方负责验证与恢复所需组件。
pub fn restore_checkpoint(
    bytes: &[u8],
    expected: SnapshotIdentity,
) -> Result<CoreCheckpoint<'_>, CheckpointError> {
    if bytes.len() > MAX_TOTAL_BYTES {
        return Err(CheckpointError::SizeLimit);
    }
    let mut input = Input(bytes);
    if input.fixed::<8>()? != MAGIC {
        return Err(CheckpointError::InvalidHeader);
    }
    let version = input.u16()?;
    if version != VERSION {
        return Err(CheckpointError::UnsupportedVersion(version));
    }
    let ir_abi_version = input.u16()?;
    let dialect_abi_version = input.u16()?;
    let [resource_seats, reserved] = input.fixed()?;
    if reserved != 0 {
        return Err(CheckpointError::InvalidHeader);
    }
    let identity = SnapshotIdentity {
        pack_sha256: input.fixed()?,
        ir_abi_version,
        dialect_abi_version,
    };
    if identity != expected {
        return Err(CheckpointError::IdentityMismatch);
    }
    let world_len = input.u32()? as usize;
    let width = input.u16()?;
    let extension_count = usize::from(input.u16()?);
    let body_len = input.u32()? as usize;
    let hash = input.fixed::<32>()?;
    if world_len > MAX_WORLD_BYTES
        || extension_count > MAX_COMPONENTS
        || body_len > MAX_TOTAL_BYTES - HEADER_LEN
    {
        return Err(CheckpointError::SizeLimit);
    }
    if input.0.len() < body_len {
        return Err(CheckpointError::Truncated);
    }
    if input.0.len() > body_len {
        return Err(CheckpointError::TrailingBytes);
    }
    if hash != checksum(bytes) {
        return Err(CheckpointError::ChecksumMismatch);
    }

    let world_bytes = input.take(world_len)?;
    let rng = Xoshiro256PlusPlus::from_le_bytes(input.fixed()?).map_err(CheckpointError::Random)?;
    let mut resources = ResourcePools::default();
    if resource_seats != SeatId::MAX_SEATS || width != resource_width(&resources) {
        return Err(CheckpointError::ResourceLayout);
    }
    for seat in (0..resource_seats).filter_map(SeatId::new) {
        for resource in 0..width {
            resources
                .set(seat, ResourceId(resource as u8), input.u32()?)
                .map_err(|_| CheckpointError::ResourceLayout)?;
        }
    }
    let mut extensions = Vec::with_capacity(extension_count);
    let mut previous = None;
    for _ in 0..extension_count {
        let id = input.u32()?;
        if let Some(previous) = previous {
            if id == previous {
                return Err(CheckpointError::DuplicateExtension(id));
            }
            if id < previous {
                return Err(CheckpointError::ExtensionOrder { previous, next: id });
            }
        }
        let len = input.u32()? as usize;
        if len > MAX_COMPONENT_BYTES {
            return Err(CheckpointError::SizeLimit);
        }
        extensions.push(CheckpointExtension {
            id,
            bytes: input.take(len)?,
        });
        previous = Some(id);
    }
    if !input.0.is_empty() {
        return Err(CheckpointError::TrailingBytes);
    }
    let world =
        WorldState::restore_snapshot(world_bytes, expected).map_err(CheckpointError::World)?;
    Ok(CoreCheckpoint {
        identity,
        world,
        rng,
        resources,
        extensions,
    })
}

fn resource_width(resources: &ResourcePools) -> u16 {
    let seat = SeatId::default();
    (0..=u8::MAX)
        .take_while(|&resource| resources.amount(seat, ResourceId(resource)).is_some())
        .count() as u16
}

fn checksum(bytes: &[u8]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(&bytes[..HASH_OFFSET]);
    digest.update(&bytes[HEADER_LEN..]);
    digest.finalize().into()
}

struct Input<'a>(&'a [u8]);

impl<'a> Input<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], CheckpointError> {
        let (selected, rest) = self
            .0
            .split_at_checked(len)
            .ok_or(CheckpointError::Truncated)?;
        self.0 = rest;
        Ok(selected)
    }

    fn fixed<const N: usize>(&mut self) -> Result<[u8; N], CheckpointError> {
        self.take(N)?
            .try_into()
            .map_err(|_| CheckpointError::Truncated)
    }

    fn u16(&mut self) -> Result<u16, CheckpointError> {
        Ok(u16::from_le_bytes(self.fixed()?))
    }

    fn u32(&mut self) -> Result<u32, CheckpointError> {
        Ok(u32::from_le_bytes(self.fixed()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CardDefId, EntityState, IncarnationChange, Location, SeatMask, ZoneSpec,
        random::{RngSource, shuffle},
    };

    fn identity() -> SnapshotIdentity {
        SnapshotIdentity {
            pack_sha256: [14; 32],
            ir_abi_version: 3,
            dialect_abi_version: 5,
        }
    }

    fn fixture() -> (WorldState, Xoshiro256PlusPlus, ResourcePools) {
        let mut world = WorldState::new(2).unwrap();
        let source = world
            .add_zone(ZoneSpec {
                kind: 1,
                owner: SeatId::new(0),
                visible_to: SeatMask::from_bits(1),
            })
            .unwrap();
        let destination = world
            .add_zone(ZoneSpec {
                kind: 2,
                owner: None,
                visible_to: SeatMask::from_bits(3),
            })
            .unwrap();
        let entity = world
            .add_entity(
                EntityState {
                    definition: CardDefId(8),
                    orientation: 4,
                    ..EntityState::default()
                },
                Location {
                    zone: source,
                    slot: 0,
                },
            )
            .unwrap();
        world
            .move_entity(
                entity,
                Location {
                    zone: destination,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        world
            .set_controller(entity, SeatId::new(1).unwrap())
            .unwrap();
        let mut rng = Xoshiro256PlusPlus::from_seed(81);
        rng.next_u64().unwrap();
        let mut resources = ResourcePools::default();
        resources
            .set(SeatId::new(0).unwrap(), ResourceId(2), 0x0102_0304)
            .unwrap();
        resources
            .set(SeatId::new(1).unwrap(), ResourceId(8), 17)
            .unwrap();
        resources
            .set(SeatId::new(7).unwrap(), ResourceId(63), u32::MAX)
            .unwrap();
        (world, rng, resources)
    }

    fn bytes_start_of_extensions(bytes: &[u8]) -> usize {
        let world_len = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
        let resources = usize::from(bytes[14])
            * usize::from(u16::from_le_bytes(bytes[52..54].try_into().unwrap()))
            * 4;
        HEADER_LEN + world_len + 32 + resources
    }

    fn refresh_digest(bytes: &mut [u8]) {
        let hash = checksum(bytes);
        bytes[HASH_OFFSET..HEADER_LEN].copy_from_slice(&hash);
    }

    #[test]
    fn restores_world_resources_rng_and_borrows_canonical_extensions() {
        let (world, mut rng, resources) = fixture();
        let extensions = [
            CheckpointExtension {
                id: 19,
                bytes: b"continuation",
            },
            CheckpointExtension {
                id: 2,
                bytes: &[0, 2, 255],
            },
            CheckpointExtension { id: 8, bytes: &[] },
        ];
        let encoded = encode_checkpoint(&world, &rng, &resources, identity(), &extensions).unwrap();
        let reordered = [extensions[1], extensions[2], extensions[0]];
        assert_eq!(
            encode_checkpoint(&world, &rng, &resources, identity(), &reordered).unwrap(),
            encoded
        );
        let mut restored = restore_checkpoint(&encoded, identity()).unwrap();
        assert_eq!(restored.identity, identity());
        assert_eq!(
            restored.world.snapshot(identity()).unwrap(),
            world.snapshot(identity()).unwrap()
        );
        assert_eq!(restored.resources, resources);
        assert_eq!(restored.rng.to_le_bytes(), rng.to_le_bytes());
        assert_eq!(restored.extensions(), reordered);
        assert_eq!(restored.extension(8), Some([].as_slice()));
        assert_eq!(restored.extension(99), None);
        let start = bytes_start_of_extensions(&encoded) + 8;
        let component = restored.extension(2).unwrap();
        assert!(std::ptr::eq(
            component,
            &encoded[start..start + component.len()]
        ));
        assert_eq!(
            encode_checkpoint(
                &restored.world,
                &restored.rng,
                &restored.resources,
                restored.identity,
                restored.extensions()
            )
            .unwrap(),
            encoded
        );

        let mut original = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut resumed = original;
        shuffle(&mut original, &mut rng).unwrap();
        shuffle(&mut resumed, &mut restored.rng).unwrap();
        assert_eq!(original, resumed);
        for _ in 0..16 {
            assert_eq!(rng.next_u64(), restored.rng.next_u64());
        }
    }

    #[test]
    fn rejects_foreign_versions_wrong_lengths_tampering_and_unsafe_open_states() {
        let (mut world, rng, resources) = fixture();
        let encoded = encode_checkpoint(&world, &rng, &resources, identity(), &[]).unwrap();
        let differing_pack = SnapshotIdentity {
            pack_sha256: [41; 32],
            ..identity()
        };
        let differing_abi = SnapshotIdentity {
            dialect_abi_version: 6,
            ..identity()
        };
        for expected in [differing_pack, differing_abi] {
            assert!(matches!(
                restore_checkpoint(&encoded, expected),
                Err(CheckpointError::IdentityMismatch)
            ));
        }
        for len in [0, HEADER_LEN - 1, encoded.len() - 1] {
            assert!(matches!(
                restore_checkpoint(&encoded[..len], identity()),
                Err(CheckpointError::Truncated)
            ));
        }
        let mut changed = encoded.clone();
        changed.push(0);
        assert!(matches!(
            restore_checkpoint(&changed, identity()),
            Err(CheckpointError::TrailingBytes)
        ));
        let mut changed = encoded.clone();
        changed[8..10].copy_from_slice(&2_u16.to_le_bytes());
        assert!(matches!(
            restore_checkpoint(&changed, identity()),
            Err(CheckpointError::UnsupportedVersion(2))
        ));
        let mut changed = encoded.clone();
        *changed.last_mut().unwrap() ^= 1;
        assert!(matches!(
            restore_checkpoint(&changed, identity()),
            Err(CheckpointError::ChecksumMismatch)
        ));

        let foreign_world = world.snapshot(differing_pack).unwrap();
        let mut changed = encoded.clone();
        changed[HEADER_LEN..HEADER_LEN + foreign_world.len()].copy_from_slice(&foreign_world);
        refresh_digest(&mut changed);
        assert!(matches!(
            restore_checkpoint(&changed, identity()),
            Err(CheckpointError::World(SnapshotError::IdentityMismatch))
        ));

        let mark = world.begin().unwrap();
        assert_eq!(
            encode_checkpoint(&world, &rng, &resources, identity(), &[]),
            Err(CheckpointError::World(SnapshotError::OpenSavepoint))
        );
        world.rollback(mark).unwrap();
    }

    #[test]
    fn rejects_bad_component_records_and_unusable_random_state_after_checksum() {
        let (world, rng, resources) = fixture();
        let extension = CheckpointExtension { id: 4, bytes: &[1] };
        assert_eq!(
            encode_checkpoint(
                &world,
                &rng,
                &resources,
                identity(),
                &[extension, extension]
            ),
            Err(CheckpointError::DuplicateExtension(4))
        );
        let extensions = [extension, CheckpointExtension { id: 9, bytes: &[5] }];
        let encoded = encode_checkpoint(&world, &rng, &resources, identity(), &extensions).unwrap();
        let start = bytes_start_of_extensions(&encoded);
        let second = start + 9;
        let mut changed = encoded.clone();
        changed[second..second + 4].copy_from_slice(&4_u32.to_le_bytes());
        refresh_digest(&mut changed);
        assert!(matches!(
            restore_checkpoint(&changed, identity()),
            Err(CheckpointError::DuplicateExtension(4))
        ));
        let mut changed = encoded.clone();
        changed[second..second + 4].copy_from_slice(&3_u32.to_le_bytes());
        refresh_digest(&mut changed);
        assert!(matches!(
            restore_checkpoint(&changed, identity()),
            Err(CheckpointError::ExtensionOrder {
                previous: 4,
                next: 3
            })
        ));
        let mut changed = encoded.clone();
        changed[start + 4..start + 8]
            .copy_from_slice(&(MAX_COMPONENT_BYTES as u32 + 1).to_le_bytes());
        refresh_digest(&mut changed);
        assert!(matches!(
            restore_checkpoint(&changed, identity()),
            Err(CheckpointError::SizeLimit)
        ));

        let world_len = world.snapshot(identity()).unwrap().len();
        let mut changed = encoded.clone();
        changed[HEADER_LEN + world_len..HEADER_LEN + world_len + 32].fill(0);
        refresh_digest(&mut changed);
        assert!(matches!(
            restore_checkpoint(&changed, identity()),
            Err(CheckpointError::Random(RngError::AllZeroState))
        ));
        let mut changed = encoded;
        changed[52..54].copy_from_slice(&0_u16.to_le_bytes());
        refresh_digest(&mut changed);
        assert!(matches!(
            restore_checkpoint(&changed, identity()),
            Err(CheckpointError::ResourceLayout)
        ));
    }
}
