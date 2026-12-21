use std::{collections::BTreeSet, path::Path};

use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};

use crate::rule_blobs::read_rule_blob;

use super::{
    SnapshotError,
    manifest::{Selection, SnapshotSpec, Source},
};

pub(super) fn resolve_sources(
    db: &Connection,
    root: &Path,
    spec: &SnapshotSpec,
    snapshot_id: &str,
) -> Result<(), SnapshotError> {
    if matches!(spec.selection, Selection::LegacyCurrent) {
        if !spec.sources.is_empty() {
            return Err(SnapshotError::Invalid(
                "承袭旧快照时沿用已固定的规则来源".into(),
            ));
        }
        return Ok(());
    }
    let editions = spec
        .sources
        .iter()
        .map(|source| resolve_edition(db, root, &spec.game_id, &spec.as_of, source))
        .collect::<Result<Vec<_>, _>>()?;
    if editions.iter().collect::<BTreeSet<_>>().len() != editions.len() {
        return Err(SnapshotError::Invalid(
            "同一快照重复引用规则来源版本".into(),
        ));
    }
    let mut pinned = db.prepare(
        "SELECT edition_id FROM rule_snapshot_sources WHERE snapshot_id=?1 ORDER BY position",
    )?;
    let pinned = pinned
        .query_map([snapshot_id], |row| row.get(0))?
        .collect::<rusqlite::Result<Vec<i64>>>()?;
    if !pinned.is_empty() {
        if pinned != editions {
            return Err(SnapshotError::Invalid(format!(
                "快照 {snapshot_id} 的固定来源发生变化"
            )));
        }
        return Ok(());
    }

    for (position, edition_id) in editions.into_iter().enumerate() {
        db.execute(
            "INSERT INTO rule_snapshot_sources (snapshot_id, edition_id, position, game_id)
             VALUES (?1,?2,?3,?4)",
            params![snapshot_id, edition_id, position as i64, spec.game_id],
        )?;
    }
    db.execute(
        "UPDATE rule_snapshots SET source_manifest_json = ?2 WHERE snapshot_id = ?1",
        (snapshot_id, serde_json::to_string(&spec.sources)?),
    )?;
    db.execute(
        "INSERT INTO rule_snapshot_entries (snapshot_id, rule_revision_id, position, game_id)
         SELECT ?1, r.rule_revision_id, row_number() OVER (
             ORDER BY r.entry_type, r.rule_id, r.revision_sha256
         ) - 1, r.game_id
         FROM rule_entries r
         WHERE r.game_id = ?2 AND r.is_registry = 1
           AND coalesce(r.published_on, '') <= ?3 AND coalesce(r.effective_on, '') <= ?3
           AND coalesce(r.applicable_from, '') <= ?3
           AND (r.effective_through IS NULL OR r.effective_through >= ?3)
           AND (r.format_id IS NULL OR r.format_id = ?4)
           AND NOT EXISTS (
               SELECT 1 FROM rule_scopes scope
               WHERE scope.rule_revision_id = r.rule_revision_id
                 AND NOT EXISTS (
                     SELECT 1 FROM rule_scopes applicable
                     WHERE applicable.rule_revision_id = r.rule_revision_id
                       AND applicable.dimension = scope.dimension
                       AND applicable.scope_value = CASE scope.dimension
                           WHEN 'formats' THEN ?4 WHEN 'regions' THEN ?5 WHEN 'events' THEN ?6 END
                 )
           )
           AND EXISTS (
               SELECT 1 FROM rule_snapshot_sources ss JOIN rule_source_editions e USING (edition_id)
               WHERE ss.snapshot_id = ?1 AND e.source_id = r.source_id
           )",
        params![
            snapshot_id,
            spec.game_id,
            spec.as_of,
            spec.format_id,
            spec.region,
            spec.event
        ],
    )?;
    Ok(())
}

fn resolve_edition(
    db: &Connection,
    root: &Path,
    game_id: &str,
    as_of: &str,
    source: &Source,
) -> Result<i64, SnapshotError> {
    let Source::Document {
        source_key,
        source_kind,
        title,
        url,
        effective_on,
        file,
    } = source
    else {
        let Source::Registry {
            source_key,
            revision_sha256,
        } = source
        else {
            unreachable!()
        };
        let (edition_id, digest, byte_count): (i64, Option<String>, Option<i64>) = db
            .query_row(
                "SELECT e.edition_id,e.document_sha256,e.byte_count
             FROM rule_sources s JOIN rule_source_editions e USING (source_id)
             WHERE s.game_id = ?1 AND s.source_key = ?2 AND e.revision_sha256 = ?3
               AND coalesce(e.effective_on, '') <= ?4 AND coalesce(e.published_on, '') <= ?4",
                params![game_id, source_key, revision_sha256, as_of],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?
            .ok_or_else(|| {
                SnapshotError::Invalid(format!(
                    "找不到 {game_id} 截至 {as_of} 的固定来源版本 {source_key}/{revision_sha256}"
                ))
            })?;
        if let Some(digest) = digest {
            let count = byte_count
                .and_then(|count| u64::try_from(count).ok())
                .ok_or_else(|| SnapshotError::Invalid(format!("来源文件长度无效: {source_key}")))?;
            read_rule_blob(root, &digest, count)?;
        }
        return Ok(edition_id);
    };
    let valid_date: bool = db.query_row(
        "SELECT coalesce(date(?1) = ?1, false)",
        [effective_on],
        |row| row.get(0),
    )?;
    if !url.starts_with("https://")
        || !valid_date
        || effective_on.len() != 10
        || effective_on.as_str() > as_of
    {
        return Err(SnapshotError::Invalid(format!(
            "来源超出快照范围: {source_key}"
        )));
    }
    let (sha, media_type, byte_count) = match file {
        Some(file) => {
            read_rule_blob(root, &file.sha256, file.byte_count)?;
            let count = i64::try_from(file.byte_count)
                .map_err(|_| SnapshotError::Invalid(format!("来源文件太大: {source_key}")))?;
            (
                Some(file.sha256.as_str()),
                Some(file.media_type.as_str()),
                Some(count),
            )
        }
        None => (None, None, None),
    };
    let revision = format!("{:x}", Sha256::digest(serde_json::to_vec(source)?));
    db.execute(
        "INSERT INTO rule_sources (game_id, source_key, source_kind)
         VALUES (?1,?2,?3) ON CONFLICT(game_id, source_key) DO NOTHING",
        params![game_id, source_key, source_kind],
    )?;
    let source_id: i64 = db.query_row(
        "SELECT source_id FROM rule_sources WHERE game_id = ?1 AND source_key = ?2 AND source_kind = ?3",
        params![game_id, source_key, source_kind], |row| row.get(0),
    )?;
    db.execute(
        "INSERT INTO rule_source_editions
            (source_id,revision_sha256,title,url,effective_on,authority,archive_status,
             document_sha256,extensions_json,is_registry,media_type,byte_count,game_id)
         VALUES (?1,?2,?3,?4,?5,'publisher',?6,?7,'{}',0,?8,?9,?10)
         ON CONFLICT (source_id,revision_sha256) DO NOTHING",
        params![
            source_id,
            revision,
            title,
            url,
            effective_on,
            if file.is_some() {
                "archived"
            } else {
                "link_only"
            },
            sha,
            media_type,
            byte_count,
            game_id
        ],
    )?;
    Ok(db.query_row(
        "SELECT edition_id FROM rule_source_editions WHERE source_id = ?1 AND revision_sha256 = ?2",
        params![source_id, revision],
        |row| row.get(0),
    )?)
}
