use std::{fmt, str::Utf8Error};

use rkyv::{rancor::Error as ArchiveError, util::AlignedVec};
use sha2::{Digest, Sha256};

use super::{ArchivedGamePack, GamePack};

pub const PACK_ALIGNMENT: usize = 16;
pub const PACK_HEADER_LEN: usize = 256;
pub const PACK_FORMAT_VERSION: u16 = 2;

const MAGIC: &[u8; 8] = b"TCGPAK\0\0";
const SHA_START: usize = 32;
const SHA_END: usize = 64;
const GAME_START: usize = SHA_END;
const SNAPSHOT_START: usize = 128;
const MAX_BODY_LEN: usize = i32::MAX as usize;

/// 归档编码所用的对齐缓冲区，可直接作为文件字节写出。
pub type PackBytes = AlignedVec<PACK_ALIGNMENT>;

/// 调用方选择的规则包身份和运行时 ABI。
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PackIdentity {
    pub game_id: String,
    pub snapshot_id: String,
    pub ir_abi_version: u16,
    pub dialect_abi_version: u16,
}

/// 从没有运行时分配的固定头借用的身份及内容指纹。
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct PackHeader<'a> {
    pub format_version: u16,
    pub game_id: &'a str,
    pub snapshot_id: &'a str,
    pub ir_abi_version: u16,
    pub dialect_abi_version: u16,
    pub body_len: usize,
    pub content_sha256: [u8; 32],
}

impl PackHeader<'_> {
    /// 使用外部身份确认归档适用于调用方选定的游戏、快照和 ABI。
    pub fn verify_identity(&self, expected: &PackIdentity) -> Result<(), PackError> {
        if self.game_id != expected.game_id {
            return Err(PackError::IdentityMismatch("game_id"));
        }
        if self.snapshot_id != expected.snapshot_id {
            return Err(PackError::IdentityMismatch("snapshot_id"));
        }
        if self.ir_abi_version != expected.ir_abi_version {
            return Err(PackError::IdentityMismatch("ir_abi_version"));
        }
        if self.dialect_abi_version != expected.dialect_abi_version {
            return Err(PackError::IdentityMismatch("dialect_abi_version"));
        }
        Ok(())
    }
}

/// 通过完整性和归档结构校验的只读视图。
pub struct PackView<'a> {
    pub header: PackHeader<'a>,
    pub body: &'a ArchivedGamePack,
}

impl fmt::Debug for PackView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackView")
            .field("header", &self.header)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub enum PackError {
    TruncatedHeader(usize),
    InvalidMagic,
    UnsupportedFormat(u16),
    InvalidHeaderLength(u16),
    HeaderPadding,
    InvalidAbi {
        ir: u16,
        dialect: u16,
    },
    IdentityLength {
        field: &'static str,
        length: usize,
        max: usize,
    },
    IdentityUtf8 {
        field: &'static str,
        source: Utf8Error,
    },
    IdentityMismatch(&'static str),
    InvalidBodyLength {
        declared: u64,
        actual: usize,
    },
    MissingChecksum,
    ChecksumMismatch {
        declared: [u8; 32],
        computed: [u8; 32],
    },
    Encode(ArchiveError),
    Archive(ArchiveError),
}

impl fmt::Display for PackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader(size) => {
                write!(
                    f,
                    "pack header needs {PACK_HEADER_LEN} bytes, received {size}"
                )
            }
            Self::InvalidMagic => f.write_str("invalid pack signature"),
            Self::UnsupportedFormat(version) => write!(f, "unsupported pack version {version}"),
            Self::InvalidHeaderLength(length) => write!(f, "invalid pack header length {length}"),
            Self::HeaderPadding => f.write_str("nonzero padding in pack header"),
            Self::InvalidAbi { ir, dialect } => {
                write!(f, "invalid pack ABI versions (IR {ir}, dialect {dialect})")
            }
            Self::IdentityLength { field, length, max } => {
                write!(f, "pack {field} length {length} is outside 1..={max}")
            }
            Self::IdentityUtf8 { field, source } => write!(f, "invalid UTF-8 in {field}: {source}"),
            Self::IdentityMismatch(field) => {
                write!(f, "pack {field} differs from the expected identity")
            }
            Self::InvalidBodyLength { declared, actual } => write!(
                f,
                "invalid pack body length {declared} with {actual} bytes available"
            ),
            Self::MissingChecksum => f.write_str("pack checksum is missing"),
            Self::ChecksumMismatch { declared, computed } => write!(
                f,
                "pack checksum mismatch (declared {declared:02x?}, computed {computed:02x?})"
            ),
            Self::Encode(error) => write!(f, "pack serialization failed: {error}"),
            Self::Archive(error) => write!(f, "invalid pack archive: {error}"),
        }
    }
}

impl std::error::Error for PackError {}

/// 按固定的字节序、指针宽度和布局写出完整规则包。
pub fn encode_pack(identity: &PackIdentity, pack: &GamePack) -> Result<PackBytes, PackError> {
    let ir = identity.ir_abi_version;
    let dialect = identity.dialect_abi_version;
    check_abi(ir, dialect)?;
    let game_id = identity.game_id.as_bytes();
    let snapshot_id = identity.snapshot_id.as_bytes();
    check_id_length("game_id", game_id.len(), SNAPSHOT_START - GAME_START)?;
    check_id_length(
        "snapshot_id",
        snapshot_id.len(),
        PACK_HEADER_LEN - SNAPSHOT_START,
    )?;

    let mut header = [0; PACK_HEADER_LEN];
    header[..8].copy_from_slice(MAGIC);
    header[8..10].copy_from_slice(&PACK_FORMAT_VERSION.to_le_bytes());
    header[10..12].copy_from_slice(&(PACK_HEADER_LEN as u16).to_le_bytes());
    header[12..14].copy_from_slice(&ir.to_le_bytes());
    header[14..16].copy_from_slice(&dialect.to_le_bytes());
    header[24..26].copy_from_slice(&(game_id.len() as u16).to_le_bytes());
    header[26..28].copy_from_slice(&(snapshot_id.len() as u16).to_le_bytes());
    header[GAME_START..GAME_START + game_id.len()].copy_from_slice(game_id);
    header[SNAPSHOT_START..SNAPSHOT_START + snapshot_id.len()].copy_from_slice(snapshot_id);

    let mut bytes = PackBytes::new();
    bytes.extend_from_slice(&header);
    let mut bytes =
        rkyv::api::high::to_bytes_in::<_, ArchiveError>(pack, bytes).map_err(PackError::Encode)?;
    let body_len = bytes.len() - PACK_HEADER_LEN;
    check_body_len(body_len as u64, body_len)?;
    bytes[16..24].copy_from_slice(&(body_len as u64).to_le_bytes());
    let digest = content_digest(&bytes);
    bytes[SHA_START..SHA_END].copy_from_slice(&digest);
    Ok(bytes)
}

/// 读取固定头并校验格式、ABI 字段、精确文件长度和摘要的存在性。
pub fn read_header(bytes: &[u8]) -> Result<PackHeader<'_>, PackError> {
    let header = bytes
        .get(..PACK_HEADER_LEN)
        .ok_or(PackError::TruncatedHeader(bytes.len()))?;
    if &header[..8] != MAGIC {
        return Err(PackError::InvalidMagic);
    }
    let format_version = read_u16(header, 8);
    if format_version != PACK_FORMAT_VERSION {
        return Err(PackError::UnsupportedFormat(format_version));
    }
    let header_len = read_u16(header, 10);
    if usize::from(header_len) != PACK_HEADER_LEN {
        return Err(PackError::InvalidHeaderLength(header_len));
    }
    let ir_abi_version = read_u16(header, 12);
    let dialect_abi_version = read_u16(header, 14);
    check_abi(ir_abi_version, dialect_abi_version)?;
    let declared_len = u64::from_le_bytes(header[16..24].try_into().expect("fixed length field"));
    let body_len = bytes.len() - PACK_HEADER_LEN;
    check_body_len(declared_len, body_len)?;

    let content_sha256 = header[SHA_START..SHA_END]
        .try_into()
        .expect("fixed checksum field");
    if content_sha256 == [0; 32] {
        return Err(PackError::MissingChecksum);
    }
    if header[28..32] != [0; 4] {
        return Err(PackError::HeaderPadding);
    }
    let game_id = read_id(
        "game_id",
        &header[GAME_START..SNAPSHOT_START],
        usize::from(read_u16(header, 24)),
    )?;
    let snapshot_id = read_id(
        "snapshot_id",
        &header[SNAPSHOT_START..],
        usize::from(read_u16(header, 26)),
    )?;
    Ok(PackHeader {
        format_version,
        game_id,
        snapshot_id,
        ir_abi_version,
        dialect_abi_version,
        body_len,
        content_sha256,
    })
}

/// 校验含身份元数据的内容摘要，再用 rkyv 安全借用归档主体。
pub fn read_pack(bytes: &[u8]) -> Result<PackView<'_>, PackError> {
    let header = read_header(bytes)?;
    let computed = content_digest(bytes);
    if header.content_sha256 != computed {
        return Err(PackError::ChecksumMismatch {
            declared: header.content_sha256,
            computed,
        });
    }
    let body = rkyv::access::<ArchivedGamePack, ArchiveError>(&bytes[PACK_HEADER_LEN..])
        .map_err(PackError::Archive)?;
    Ok(PackView { header, body })
}

/// 面向已验证摘要的运行期快速加载路径：校验固定头与预期 SHA-256 后，直接用 rkyv 安全借用归档主体。
pub fn read_verified_pack<'a>(
    bytes: &'a [u8],
    expected_sha256: &[u8; 32],
) -> Result<PackView<'a>, PackError> {
    let header = read_header(bytes)?;
    if header.content_sha256 != *expected_sha256 {
        return Err(PackError::ChecksumMismatch {
            declared: header.content_sha256,
            computed: *expected_sha256,
        });
    }
    let body = rkyv::access::<ArchivedGamePack, ArchiveError>(&bytes[PACK_HEADER_LEN..])
        .map_err(PackError::Archive)?;
    Ok(PackView { header, body })
}

fn check_abi(ir: u16, dialect: u16) -> Result<(), PackError> {
    if ir == 0 || dialect == 0 {
        return Err(PackError::InvalidAbi { ir, dialect });
    }
    Ok(())
}

fn check_body_len(declared: u64, actual: usize) -> Result<(), PackError> {
    if actual == 0 || actual > MAX_BODY_LEN || declared != actual as u64 {
        return Err(PackError::InvalidBodyLength { declared, actual });
    }
    Ok(())
}

fn check_id_length(field: &'static str, length: usize, max: usize) -> Result<(), PackError> {
    if length == 0 || length > max {
        return Err(PackError::IdentityLength { field, length, max });
    }
    Ok(())
}

fn read_id<'a>(field: &'static str, padded: &'a [u8], length: usize) -> Result<&'a str, PackError> {
    check_id_length(field, length, padded.len())?;
    let (value, padding) = padded.split_at(length);
    if padding.iter().any(|&byte| byte != 0) {
        return Err(PackError::HeaderPadding);
    }
    std::str::from_utf8(value).map_err(|source| PackError::IdentityUtf8 { field, source })
}

fn read_u16(header: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([header[offset], header[offset + 1]])
}

fn content_digest(bytes: &[u8]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(&bytes[..SHA_START]);
    digest.update(&bytes[SHA_END..]);
    digest.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity() -> PackIdentity {
        PackIdentity {
            game_id: "example".into(),
            snapshot_id: "2026-12-05/standard".into(),
            ir_abi_version: 1,
            dialect_abi_version: 2,
        }
    }

    #[test]
    fn fixed_header_and_borrowed_archive_are_deterministic() {
        let identity = identity();
        let pack = GamePack {
            strings: vec!["an interned name longer than an inline string".into()],
            ..GamePack::default()
        };
        let first = encode_pack(&identity, &pack).unwrap();
        let second = encode_pack(&identity, &pack).unwrap();
        assert_eq!(&first[..], &second[..]);

        let view = read_pack(&first).unwrap();
        view.header.verify_identity(&identity).unwrap();
        assert_eq!(view.header.game_id.as_ptr(), first[GAME_START..].as_ptr());
        assert_eq!(view.header.body_len, first.len() - PACK_HEADER_LEN);
        assert_eq!(view.body.strings[0].as_str(), pack.strings[0]);

        let mut expected = identity;
        expected.dialect_abi_version += 1;
        assert!(matches!(
            view.header.verify_identity(&expected),
            Err(PackError::IdentityMismatch("dialect_abi_version"))
        ));
    }

    #[test]
    fn verifies_identity_metadata_and_body_with_the_same_digest() {
        for change_offset in [GAME_START, PACK_HEADER_LEN] {
            let mut bytes = encode_pack(&identity(), &GamePack::default()).unwrap();
            bytes[change_offset] ^= 1;
            assert!(read_header(&bytes).is_ok());
            assert!(matches!(
                read_pack(&bytes),
                Err(PackError::ChecksumMismatch { .. })
            ));
        }
    }

    #[test]
    fn rejects_invalid_archive_even_with_a_matching_digest() {
        let mut bytes = encode_pack(&identity(), &GamePack::default()).unwrap();
        bytes[PACK_HEADER_LEN..].fill(0xff);
        let digest = content_digest(&bytes);
        bytes[SHA_START..SHA_END].copy_from_slice(&digest);
        assert!(matches!(read_pack(&bytes), Err(PackError::Archive(_))));
    }

    #[test]
    fn header_rejects_missing_digest_and_incorrect_length() {
        let mut bytes = encode_pack(&identity(), &GamePack::default()).unwrap();
        assert!(matches!(
            read_header(&bytes[..bytes.len() - 1]),
            Err(PackError::InvalidBodyLength { .. })
        ));
        bytes[SHA_START..SHA_END].fill(0);
        assert!(matches!(
            read_header(&bytes),
            Err(PackError::MissingChecksum)
        ));
    }

    #[test]
    fn verified_pack_accepts_expected_digest_and_rejects_mismatch_or_corrupt_body() {
        let identity = identity();
        let pack = GamePack {
            strings: vec!["verified load string".into()],
            ..GamePack::default()
        };
        let bytes = encode_pack(&identity, &pack).unwrap();
        let full = read_pack(&bytes).unwrap();
        let expected = full.header.content_sha256;

        let fast = read_verified_pack(&bytes, &expected).unwrap();
        assert_eq!(fast.header, full.header);
        assert_eq!(fast.body.strings[0].as_str(), "verified load string");

        let mut wrong = expected;
        wrong[0] ^= 0xff;
        assert!(matches!(
            read_verified_pack(&bytes, &wrong),
            Err(PackError::ChecksumMismatch { .. })
        ));

        let mut corrupt = bytes;
        corrupt[PACK_HEADER_LEN..].fill(0xff);
        assert!(matches!(
            read_verified_pack(&corrupt, &expected),
            Err(PackError::Archive(_))
        ));
    }
}
