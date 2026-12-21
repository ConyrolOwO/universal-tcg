//! Build reproducible, game-scoped format snapshots in a staged catalog.

mod cards;
mod manifest;
mod sources;
mod upgrade;

use std::{collections::BTreeMap, fs, io, path::Path};

use rusqlite::{Connection, params};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::{
    catalog::{CatalogError, clone_catalog, publish_catalog},
    migration::MigrationError,
    rule_blobs::RuleBlobError,
};

use self::{
    cards::{Assignment, build_catalog_cards, update_legacy_cards},
    manifest::{Selection, SnapshotSpec},
    sources::resolve_sources,
};

#[derive(Debug, Error)]
pub enum SnapshotError {
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    LegacySource(#[from] MigrationError),
    #[error(transparent)]
    RuleBlob(#[from] RuleBlobError),
    #[error("规则快照 SQLite 操作失败: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("规则快照文件操作失败: {0}")]
    Io(#[from] io::Error),
    #[error("规则快照 JSON 解析失败: {0}")]
    Json(#[from] serde_json::Error),
    #[error("规则快照清单无效: {0}")]
    Invalid(String),
}

#[derive(Debug)]
pub struct SnapshotReport {
    pub game_id: String,
    pub snapshot_id: String,
    pub cards: usize,
    pub source_editions: i64,
    pub counts: BTreeMap<&'static str, usize>,
}

/// Build snapshots in a new catalog while opening the source catalog read-only.
pub fn build_snapshots(
    source: &Path,
    destination: &Path,
    rule_blobs: &Path,
    manifests: &[&Path],
) -> Result<Vec<SnapshotReport>, SnapshotError> {
    if manifests.is_empty() {
        return Err(SnapshotError::Invalid("至少需要一个快照清单".into()));
    }
    let mut specs = Vec::with_capacity(manifests.len());
    for path in manifests {
        let spec = serde_json::from_slice(&fs::read(path)?)
            .map_err(|error| SnapshotError::Invalid(format!("{}: {error}", path.display())))?;
        specs.push(spec);
    }

    let (mut database, staged) = clone_catalog(source, destination)?;
    upgrade::enable_not_legal(&mut database)?;
    let tx = database.transaction()?;
    let reports = specs
        .iter()
        .map(|spec| build_one(&tx, rule_blobs, spec))
        .collect::<Result<Vec<_>, _>>()?;
    let integrity: String = tx.query_row("PRAGMA integrity_check", [], |row| row.get(0))?;
    let violations: i64 =
        tx.query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |row| {
            row.get(0)
        })?;
    if integrity != "ok" || violations != 0 {
        return Err(SnapshotError::Invalid(format!(
            "integrity_check={integrity}, foreign_key_check={violations}"
        )));
    }
    tx.commit()?;
    database.execute_batch("VACUUM main;")?;
    publish_catalog(database, staged, destination)?;
    Ok(reports)
}

fn build_one(
    db: &Connection,
    rule_blobs: &Path,
    spec: &SnapshotSpec,
) -> Result<SnapshotReport, SnapshotError> {
    let valid_date: bool = db.query_row(
        "SELECT coalesce(date(?1) = ?1, false)",
        [&spec.as_of],
        |row| row.get(0),
    )?;
    if !valid_date || spec.as_of.len() != 10 || spec.region.is_empty() || spec.format_id.is_empty()
    {
        return Err(SnapshotError::Invalid(format!(
            "快照日期、区域或赛制为空或无效: {} / {} / {}",
            spec.as_of, spec.region, spec.format_id
        )));
    }
    if spec
        .rules
        .iter()
        .any(|rule| rule.evidence.is_empty() || rule.all.is_empty() || !rule.outcome.valid())
    {
        return Err(SnapshotError::Invalid(
            "合法性规则缺少条件、出处或有效上限".into(),
        ));
    }

    let (snapshot_id, cards) = match spec.selection {
        Selection::LegacyCurrent => {
            let id: String = db.query_row(
                "SELECT snapshot_id FROM rule_snapshots
                 WHERE game_id = ?1 AND as_of = ?2 AND region = ?3
                   AND format_id = ?4 AND event IS ?5 AND is_current = 1",
                params![
                    spec.game_id,
                    spec.as_of,
                    spec.region,
                    spec.format_id,
                    spec.event
                ],
                |row| row.get(0),
            )?;
            let assignments = update_legacy_cards(db, spec, &id)?;
            (id, assignments)
        }
        Selection::Catalog => {
            if spec.sources.is_empty() {
                return Err(SnapshotError::Invalid(
                    "目录快照需要明确的赛制和规则来源".into(),
                ));
            }
            let assignments = build_catalog_cards(db, spec)?;
            let id = snapshot_hash(spec, &assignments)?;
            db.execute(
                "UPDATE rule_snapshots SET is_current = 0 WHERE game_id = ?1 AND region = ?2
                 AND format_id = ?3 AND event IS ?4 AND is_current = 1 AND snapshot_id <> ?5",
                params![spec.game_id, spec.region, spec.format_id, spec.event, id],
            )?;
            db.execute(
                "INSERT INTO rule_snapshots (
                    snapshot_id, game_id, as_of, region, format_id, event, is_current,
                    manifest_json, format_selection_json, source_manifest_json
                 ) VALUES (?1,?2,?3,?4,?5,?6,1,?7,?8,'[]')
                 ON CONFLICT(snapshot_id) DO UPDATE SET is_current = 1,
                    manifest_json = excluded.manifest_json,
                    format_selection_json = excluded.format_selection_json",
                params![
                    id,
                    spec.game_id,
                    spec.as_of,
                    spec.region,
                    spec.format_id,
                    spec.event,
                    serde_json::to_string(spec)?,
                    serde_json::to_string(&spec.deck_constraints)?
                ],
            )?;
            insert_assignments(db, &id, &spec.game_id, &assignments)?;
            (id, assignments)
        }
    };
    if cards.is_empty() {
        return Err(SnapshotError::Invalid(format!("{} 卡池为空", spec.game_id)));
    }

    resolve_sources(db, rule_blobs, spec, &snapshot_id)?;
    let source_editions = db.query_row(
        "SELECT count(*) FROM rule_snapshot_sources WHERE snapshot_id = ?1",
        [&snapshot_id],
        |row| row.get(0),
    )?;
    if source_editions == 0 {
        return Err(SnapshotError::Invalid(format!(
            "{} 缺少规则来源",
            spec.game_id
        )));
    }
    db.execute(
        "INSERT INTO database_metadata (key, value_json) VALUES (?1, ?2)
         ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
        (
            format!("snapshot.manifest.{snapshot_id}"),
            serde_json::to_string(spec)?,
        ),
    )?;

    let mut counts = BTreeMap::new();
    for card in &cards {
        *counts.entry(card.outcome.status.as_str()).or_insert(0) += 1;
    }
    Ok(SnapshotReport {
        game_id: spec.game_id.clone(),
        snapshot_id,
        cards: cards.len(),
        source_editions,
        counts,
    })
}

fn insert_assignments(
    db: &Connection,
    snapshot: &str,
    game: &str,
    rows: &[Assignment],
) -> rusqlite::Result<()> {
    let mut insert = db.prepare(
        "INSERT INTO snapshot_cards
           (snapshot_id, card_id, game_id, gameplay_sha256, editorial_sha256, legality_status, copy_limit)
         VALUES (?1,?2,?3,?4,?5,?6,?7)
         ON CONFLICT(snapshot_id, card_id) DO UPDATE SET
           editorial_sha256 = excluded.editorial_sha256",
    )?;
    for row in rows {
        insert.execute(params![
            snapshot,
            row.card_id,
            game,
            row.gameplay_sha256,
            row.editorial_sha256,
            row.outcome.status.as_str(),
            row.outcome.copy_limit
        ])?;
    }
    Ok(())
}

fn snapshot_hash(spec: &SnapshotSpec, rows: &[Assignment]) -> Result<String, serde_json::Error> {
    let mut hash = Sha256::new();
    serde_json::to_writer(
        &mut hash,
        &(
            "tcg.snapshot.v2",
            &spec.game_id,
            &spec.as_of,
            &spec.region,
            &spec.format_id,
            &spec.event,
            &spec.deck_constraints,
            &spec.sources,
        ),
    )?;
    for row in rows {
        serde_json::to_writer(
            &mut hash,
            &(&row.card_id, &row.gameplay_sha256, row.outcome),
        )?;
    }
    Ok(format!("{:x}", hash.finalize()))
}
