//! 内容寻址的牌效发行与运行包发布事务。

use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
};

use rusqlite::{Transaction, TransactionBehavior, params};
use serde::Serialize;
use sha2::{Digest, Sha256};
use tcg_pack::game_pack::{PackIdentity, SlotStatus};
use thiserror::Error;

use crate::{
    catalog::{CatalogError, open_catalog_read_write},
    pack_compiler::{CompileError, CompiledSlot, compile_pack_files, write_pack},
};

#[derive(Debug, Error)]
pub enum ReleaseError {
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    Compile(#[from] CompileError),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error("{0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PublishedRelease {
    pub release_id: String,
    pub pack_sha256: String,
    pub pack_path: PathBuf,
    pub inserted_release: bool,
    pub slot_count: usize,
    pub new_blobs: usize,
}

/// 编译并发布指定 V2 目录库下的快照。包路径按其完整文件摘要命名。
pub fn publish_release(
    catalog: &Path,
    snapshot_id: &str,
    dictionary: &Path,
    pack_directory: &Path,
    compiler_commit: &str,
    ruleset_commit: &str,
    sources: &[&Path],
) -> Result<PublishedRelease, ReleaseError> {
    check_commit("compiler", compiler_commit)?;
    check_commit("ruleset", ruleset_commit)?;
    let mut database = open_catalog_read_write(catalog)?;
    let tx = database.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let compiled = compile_pack_files(&tx, snapshot_id, dictionary, sources)?;
    let mut slots: Vec<_> = compiled
        .slots
        .iter()
        .map(|slot| PreparedSlot::new(slot, &compiled.identity))
        .collect();
    slots.sort_unstable_by_key(|slot| (&slot.compiled.card_id, &slot.compiled.name));

    let manifest = Manifest {
        version: 1,
        game_id: &compiled.identity.game_id,
        snapshot_id: &compiled.identity.snapshot_id,
        ir_abi_version: compiled.identity.ir_abi_version,
        dialect_abi_version: compiled.identity.dialect_abi_version,
        compiler_git_commit: compiler_commit,
        ruleset_git_commit: ruleset_commit,
        pack_sha256: &compiled.sha256,
        schema_sha256: &compiled.schema_sha256,
        slots: slots.iter().map(PreparedSlot::entry).collect(),
    };
    let manifest_json = serde_json::to_string(&manifest)?;
    let release_id = format!("{:x}", Sha256::digest(manifest_json.as_bytes()));
    let new_blobs = persist_blobs(&tx, &compiled.identity, &slots)?;
    let inserted_release = persist_release(&tx, &release_id, &manifest, &manifest_json)?;
    if inserted_release {
        insert_slots(&tx, &release_id, &manifest.slots)?;
    } else {
        verify_slots(&tx, &release_id, &manifest.slots)?;
    }

    fs::create_dir_all(pack_directory)?;
    let pack_path = pack_directory.join(format!("{}.tcgpak", compiled.sha256));
    // Publish the immutable artifact before a committed catalog can reference it.
    // A retry can reuse the same file if the database commit was interrupted.
    write_pack(&pack_path, &compiled.bytes)?;
    tx.commit()?;
    Ok(PublishedRelease {
        release_id,
        pack_sha256: compiled.sha256,
        pack_path,
        inserted_release,
        slot_count: slots.len(),
        new_blobs,
    })
}

fn check_commit(label: &str, commit: &str) -> Result<(), ReleaseError> {
    if !matches!(commit.len(), 40 | 64)
        || !commit
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    {
        return Err(ReleaseError::Invalid(format!(
            "{label} Git commit must be a full lowercase SHA-1 or SHA-256"
        )));
    }
    Ok(())
}

struct PreparedSlot<'a> {
    compiled: &'a CompiledSlot,
    status: &'static str,
    source_yaml_sha256: String,
    blob_sha256: String,
}

impl<'a> PreparedSlot<'a> {
    fn new(compiled: &'a CompiledSlot, identity: &PackIdentity) -> Self {
        let status = match compiled.status {
            SlotStatus::BaseRules => "base_rules",
            SlotStatus::Executable => "executable",
            SlotStatus::Unimplemented => "unimplemented",
        };
        let source_digest = Sha256::digest(compiled.ast_json.as_bytes());
        let mut hash = Sha256::new();
        hash.update(b"tcg-db/effect-blob/v1\0");
        hash.update(identity.ir_abi_version.to_le_bytes());
        hash.update(identity.dialect_abi_version.to_le_bytes());
        hash.update(status.as_bytes());
        hash.update([0]);
        hash.update(source_digest);
        hash.update(&compiled.bytecode);
        Self {
            compiled,
            status,
            source_yaml_sha256: format!("{source_digest:x}"),
            blob_sha256: format!("{:x}", hash.finalize()),
        }
    }

    fn entry(&self) -> ManifestSlot<'_> {
        ManifestSlot {
            card_id: &self.compiled.card_id,
            gameplay_sha256: &self.compiled.gameplay_sha256,
            slot: &self.compiled.name,
            blob_sha256: &self.blob_sha256,
        }
    }
}

#[derive(Serialize)]
struct Manifest<'a> {
    version: u16,
    game_id: &'a str,
    snapshot_id: &'a str,
    ir_abi_version: u16,
    dialect_abi_version: u16,
    compiler_git_commit: &'a str,
    ruleset_git_commit: &'a str,
    pack_sha256: &'a str,
    schema_sha256: &'a str,
    slots: Vec<ManifestSlot<'a>>,
}

#[derive(Serialize)]
struct ManifestSlot<'a> {
    card_id: &'a str,
    gameplay_sha256: &'a str,
    slot: &'a str,
    blob_sha256: &'a str,
}

fn persist_blobs(
    tx: &Transaction<'_>,
    identity: &PackIdentity,
    slots: &[PreparedSlot<'_>],
) -> Result<usize, ReleaseError> {
    let mut known = BTreeMap::<_, &PreparedSlot<'_>>::new();
    let mut insert = tx.prepare(
        "INSERT INTO effect_blobs (
             blob_sha256, ir_abi_version, dialect_abi_version, status,
             source_yaml_sha256, ast_json, bytecode_blob
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7) ON CONFLICT(blob_sha256) DO NOTHING",
    )?;
    let mut verify = tx.prepare(
        "SELECT EXISTS (
             SELECT 1 FROM effect_blobs WHERE blob_sha256 = ?1
               AND ir_abi_version = ?2 AND dialect_abi_version = ?3 AND status = ?4
               AND source_yaml_sha256 = ?5 AND ast_json = ?6 AND bytecode_blob = ?7
         )",
    )?;
    let mut added = 0;
    for slot in slots {
        if let Some(existing) = known.insert(slot.blob_sha256.as_str(), slot) {
            if existing.status != slot.status
                || existing.compiled.ast_json != slot.compiled.ast_json
                || existing.compiled.bytecode != slot.compiled.bytecode
            {
                return Err(blob_mismatch(&slot.blob_sha256));
            }
            continue;
        }
        let values = params![
            slot.blob_sha256,
            identity.ir_abi_version,
            identity.dialect_abi_version,
            slot.status,
            slot.source_yaml_sha256,
            slot.compiled.ast_json,
            slot.compiled.bytecode,
        ];
        let changes = insert.execute(values)?;
        if changes == 0 && !verify.query_row(values, |row| row.get::<_, bool>(0))? {
            return Err(blob_mismatch(&slot.blob_sha256));
        }
        added += changes;
    }
    Ok(added)
}

fn blob_mismatch(hash: &str) -> ReleaseError {
    ReleaseError::Invalid(format!("effect blob {hash} has conflicting content"))
}

fn persist_release(
    tx: &Transaction<'_>,
    id: &str,
    manifest: &Manifest<'_>,
    json: &str,
) -> Result<bool, ReleaseError> {
    let values = params![
        id,
        manifest.game_id,
        manifest.snapshot_id,
        manifest.ir_abi_version,
        manifest.dialect_abi_version,
        manifest.compiler_git_commit,
        manifest.ruleset_git_commit,
        manifest.pack_sha256,
        json,
    ];
    let added = tx.execute(
        "INSERT INTO effect_releases (
             release_id, game_id, snapshot_id, ir_abi_version, dialect_abi_version,
             compiler_git_commit, ruleset_git_commit, created_at, pack_sha256, manifest_json
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'), ?8, ?9)
         ON CONFLICT(release_id) DO NOTHING",
        values,
    )?;
    if added == 1 {
        return Ok(true);
    }
    let matches = tx.query_row(
        "SELECT EXISTS (
             SELECT 1 FROM effect_releases WHERE release_id = ?1 AND game_id = ?2
               AND snapshot_id = ?3 AND ir_abi_version = ?4 AND dialect_abi_version = ?5
               AND compiler_git_commit = ?6 AND ruleset_git_commit = ?7
               AND pack_sha256 = ?8 AND manifest_json = ?9
         )",
        values,
        |row| row.get::<_, bool>(0),
    )?;
    if !matches {
        return Err(ReleaseError::Invalid(format!(
            "effect release {id} has a conflicting manifest"
        )));
    }
    Ok(false)
}

fn insert_slots(
    tx: &Transaction<'_>,
    release: &str,
    slots: &[ManifestSlot<'_>],
) -> Result<(), ReleaseError> {
    let mut insert = tx.prepare(
        "INSERT INTO effect_release_slots (release_id, card_id, gameplay_sha256, slot, blob_sha256)
         VALUES (?1, ?2, ?3, ?4, ?5)",
    )?;
    for slot in slots {
        insert.execute((
            release,
            slot.card_id,
            slot.gameplay_sha256,
            slot.slot,
            slot.blob_sha256,
        ))?;
    }
    Ok(())
}

fn verify_slots(
    tx: &Transaction<'_>,
    release: &str,
    slots: &[ManifestSlot<'_>],
) -> Result<(), ReleaseError> {
    let mut statement = tx.prepare(
        "SELECT card_id, slot, gameplay_sha256, blob_sha256 FROM effect_release_slots
         WHERE release_id = ?1 ORDER BY card_id COLLATE BINARY, slot COLLATE BINARY",
    )?;
    let mut actual = statement.query([release])?;
    for slot in slots {
        let Some(row) = actual.next()? else {
            return Err(slot_mismatch(release));
        };
        if row.get_ref(0)?.as_str().ok() != Some(slot.card_id)
            || row.get_ref(1)?.as_str().ok() != Some(slot.slot)
            || row.get_ref(2)?.as_str().ok() != Some(slot.gameplay_sha256)
            || row.get_ref(3)?.as_str().ok() != Some(slot.blob_sha256)
        {
            return Err(slot_mismatch(release));
        }
    }
    if actual.next()?.is_some() {
        return Err(slot_mismatch(release));
    }
    Ok(())
}

fn slot_mismatch(release: &str) -> ReleaseError {
    ReleaseError::Invalid(format!("effect release {release} has conflicting slots"))
}
