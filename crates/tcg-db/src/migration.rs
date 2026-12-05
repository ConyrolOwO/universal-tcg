//! 由 V1 只读源构建并校验新的 V2 核心目录。

mod cards;
mod revisions;

use std::{fmt::Write, io, path::Path};

use rusqlite::Connection;
use thiserror::Error;

use crate::{
    catalog::{CatalogError, publish_catalog, stage_catalog},
    legacy::{LegacyError, verify_legacy_version},
    payload::{PayloadError, validate_payload},
};

pub(super) use self::cards::LegacySources;
pub use self::cards::{LegacyCardSource, read_legacy_card_source};

const COPY_GAMES: &str = include_str!("../schema/migrate_legacy_games.sql");
const COPY_RELATIONS: &str = include_str!("../schema/migrate_legacy_relations.sql");

#[derive(Debug, Error)]
pub enum MigrationError {
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    Legacy(#[from] LegacyError),
    #[error("迁移 SQLite 操作失败: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("迁移文件操作失败: {0}")]
    Io(#[from] io::Error),
    #[error("迁移 JSON 操作失败: {0}")]
    Json(#[from] serde_json::Error),
    #[error("卡牌 {card_id} 的玩法数据迁移失败: {source}")]
    Payload {
        card_id: String,
        #[source]
        source: PayloadError,
    },
    #[error("V1 目录来源资料无法解码: {0}")]
    Compression(String),
    #[error("迁移验收失败: {0}")]
    Verification(String),
}

#[derive(Debug)]
pub struct CatalogStats {
    pub cards: i64,
    pub logical_faces: i64,
    pub printings: i64,
    pub printing_faces: i64,
    pub printing_images: i64,
    pub rule_entries: i64,
    pub legacy_revisions: i64,
    pub gameplay_revisions: i64,
    pub editorial_revisions: i64,
}

/// 从只读 V1 文件构建 V2 目录，验收通过后发布到尚不存在的目标路径。
pub fn migrate_catalog(source: &Path, destination: &Path) -> Result<CatalogStats, MigrationError> {
    if destination.try_exists()? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            destination.display().to_string(),
        )
        .into());
    }
    let (mut database, staged) = stage_catalog(destination)?;
    attach_legacy(&database, source)?;
    let tx = database.transaction()?;
    tx.execute_batch(COPY_GAMES)?;
    cards::copy_cards(&tx)?;
    revisions::copy_revisions(&tx)?;
    tx.execute_batch(COPY_RELATIONS)?;
    tx.execute_batch(
        "INSERT INTO database_metadata VALUES ('schema_version', '2');
         INSERT INTO database_metadata (key, value_json)
         SELECT 'legacy.v1.' || key, value_json FROM legacy.database_metadata;",
    )?;
    let stats = validate_counts(&tx)?;
    validate_typed_cards(&tx)?;
    verify_database(&tx)?;
    tx.commit()?;

    database.execute_batch("DETACH DATABASE legacy; VACUUM main;")?;
    verify_database(&database)?;
    publish_catalog(database, staged, destination)?;
    Ok(stats)
}

fn attach_legacy(database: &Connection, source: &Path) -> Result<(), MigrationError> {
    let absolute = std::path::absolute(source)?;
    let filename = absolute.to_str().ok_or_else(|| {
        MigrationError::Verification(format!(
            "SQLite 源路径无法表示为 UTF-8: {}",
            source.display()
        ))
    })?;
    let mut uri = String::from("file:");
    if cfg!(windows) && filename.as_bytes().get(1) == Some(&b':') {
        uri.push('/');
    }
    for byte in filename.bytes() {
        match byte {
            b'\\' if cfg!(windows) => uri.push('/'),
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' | b':' => {
                uri.push(char::from(byte));
            }
            _ => write!(uri, "%{byte:02X}").expect("formatting into String cannot fail"),
        }
    }
    uri.push_str("?mode=ro");
    database.execute("ATTACH DATABASE ?1 AS legacy", [uri])?;
    if !database.is_readonly("legacy")? {
        return Err(MigrationError::Verification("V1 连接未进入只读模式".into()));
    }
    verify_legacy_version(database, Some("legacy"))?;
    Ok(())
}

fn validate_counts(database: &Connection) -> Result<CatalogStats, MigrationError> {
    const COPIED: &[&str] = &[
        "games",
        "cards",
        "card_sets",
        "set_releases",
        "card_set_memberships",
        "card_traits",
        "keywords",
        "card_keywords",
        "printings",
        "printing_faces",
        "printing_images",
        "rule_sources",
        "rule_source_editions",
        "rule_entries",
        "rule_entry_cards",
        "rule_clause_refs",
        "rule_scopes",
        "rule_format_card_statuses",
        "rule_keyword_references",
        "rule_snapshots",
        "rule_snapshot_entries",
        "rule_snapshot_sources",
        "snapshot_cards",
    ];
    for table in COPIED {
        verify_count(database, table, table)?;
    }
    verify_count(database, "card_rule_revisions", "legacy_card_revision_map")?;
    let missing_faces: i64 = database.query_row(
        "SELECT count(*) FROM cards c WHERE NOT EXISTS
         (SELECT 1 FROM card_faces f WHERE f.card_key = c.card_key)",
        [],
        |row| row.get(0),
    )?;
    if missing_faces != 0 {
        return Err(MigrationError::Verification(format!(
            "{missing_faces} 张卡缺少逻辑面"
        )));
    }

    Ok(CatalogStats {
        cards: count_rows(database, "main", "cards")?,
        logical_faces: count_rows(database, "main", "card_faces")?,
        printings: count_rows(database, "main", "printings")?,
        printing_faces: count_rows(database, "main", "printing_faces")?,
        printing_images: count_rows(database, "main", "printing_images")?,
        rule_entries: count_rows(database, "main", "rule_entries")?,
        legacy_revisions: count_rows(database, "main", "legacy_card_revision_map")?,
        gameplay_revisions: count_rows(database, "main", "card_gameplay_revisions")?,
        editorial_revisions: count_rows(database, "main", "card_editorial_revisions")?,
    })
}

fn verify_count(database: &Connection, source: &str, target: &str) -> Result<(), MigrationError> {
    let expected = count_rows(database, "legacy", source)?;
    let observed = count_rows(database, "main", target)?;
    if expected != observed {
        return Err(MigrationError::Verification(format!(
            "{target} 预期 {expected} 行，实际 {observed} 行"
        )));
    }
    Ok(())
}

fn count_rows(database: &Connection, schema: &str, table: &str) -> rusqlite::Result<i64> {
    // Both names are internal schema constants.
    database.query_row(
        &format!("SELECT count(*) FROM {schema}.{table}"),
        [],
        |row| row.get(0),
    )
}

fn validate_typed_cards(database: &Connection) -> Result<(), MigrationError> {
    let mut statement = database.prepare(
        "SELECT card_id, game_id, gameplay_schema_ver, gameplay_payload_json FROM cards
         UNION ALL
         SELECT r.card_id, c.game_id, r.gameplay_schema_ver, r.gameplay_payload_json
         FROM card_gameplay_revisions r JOIN cards c USING (card_id)",
    )?;
    let mut rows = statement.query([])?;
    while let Some(row) = rows.next()? {
        let card_id: String = row.get(0)?;
        let game: String = row.get(1)?;
        let schema: String = row.get(2)?;
        let payload: String = row.get(3)?;
        validate_payload(&game, &schema, &payload)
            .map_err(|source| MigrationError::Payload { card_id, source })?;
    }
    Ok(())
}

fn verify_database(database: &Connection) -> Result<(), MigrationError> {
    let integrity: String =
        database.query_row("PRAGMA main.integrity_check", [], |row| row.get(0))?;
    if integrity != "ok" {
        return Err(MigrationError::Verification(integrity));
    }
    let violations: i64 =
        database.query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |row| {
            row.get(0)
        })?;
    if violations != 0 {
        return Err(MigrationError::Verification(format!(
            "发现 {violations} 条外键违规"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rusqlite::ErrorCode;

    use super::*;

    #[test]
    fn attaches_an_encoded_legacy_path_as_read_only() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("旧目录 #copy%25.sqlite3");
        let raw = Connection::open(&source).unwrap();
        raw.execute_batch(
            "PRAGMA application_id = 1413695281;
             PRAGMA user_version = 1;
             CREATE TABLE fixture (value INTEGER) STRICT;
             INSERT INTO fixture VALUES (42);",
        )
        .unwrap();
        drop(raw);

        let (catalog, _staged) = stage_catalog(&temp.path().join("catalog.sqlite3")).unwrap();
        attach_legacy(&catalog, &source).unwrap();
        let value: i64 = catalog
            .query_row("SELECT value FROM legacy.fixture", [], |row| row.get(0))
            .unwrap();
        assert_eq!(value, 42);
        let write = catalog
            .execute("INSERT INTO legacy.fixture VALUES (1)", [])
            .unwrap_err();
        assert_eq!(write.sqlite_error_code(), Some(ErrorCode::ReadOnly));
    }
}
