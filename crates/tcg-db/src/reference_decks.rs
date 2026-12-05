//! 从版本化卡组清单构建独立的权威目录。

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

use rusqlite::{Connection, OptionalExtension, params};
use serde::Deserialize;
use tcg_pack::{DeckError, DeckSpec};
use thiserror::Error;

use crate::catalog::{CatalogError, clone_catalog, publish_catalog};

#[derive(Debug, Error)]
pub enum ReferenceDeckError {
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error("参考卡组 SQLite 操作失败: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("读取参考卡组路径 {path} 失败: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("参考卡组 {path} 的 JSON 无效: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("参考卡组 {path} 无法计算玩法指纹: {source}")]
    Deck {
        path: PathBuf,
        #[source]
        source: DeckError,
    },
    #[error("参考卡组 {path} 无效: {message}")]
    Invalid { path: PathBuf, message: String },
    #[error("没有找到参考卡组清单")]
    NoFiles,
    #[error("参考卡组 {deck_id} 在 {first} 和 {second} 的定义不同")]
    ConflictingInput {
        deck_id: String,
        first: PathBuf,
        second: PathBuf,
    },
    #[error("参考卡组 {deck_id} 已属于 {stored_game}，不能重设为 {incoming_game}")]
    GameMismatch {
        deck_id: String,
        stored_game: String,
        incoming_game: String,
    },
    #[error("录入参考卡组 {deck_id} 失败: {source}")]
    Header {
        deck_id: String,
        #[source]
        source: rusqlite::Error,
    },
    #[error("录入参考卡组 {deck_id} 的 {section} 分区卡牌 {card_id} 失败: {source}")]
    Entry {
        deck_id: String,
        section: String,
        card_id: String,
        #[source]
        source: Box<rusqlite::Error>,
    },
    #[error("参考卡组目录校验失败: integrity_check={integrity}, foreign_key_check={foreign_keys}")]
    Verification {
        integrity: String,
        foreign_keys: i64,
    },
}

#[derive(Debug, Eq, PartialEq)]
pub struct ReferenceDeckReport {
    pub decks: usize,
    pub entries: usize,
    pub by_origin: BTreeMap<String, usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeckFile {
    deck_id: String,
    deck: DeckSpec,
}

struct PreparedDeck {
    path: PathBuf,
    deck: DeckSpec,
    gameplay_sha256: String,
    metadata_json: String,
}

/// 从 JSON 文件或目录递归收录卡组，生成一个新目录库。
///
/// 卡组标识相同且所属游戏一致时，以清单更新候选库中的完整记录。
/// 已有源目录库和其它卡组保持原样。
pub fn build_reference_decks(
    source: &Path,
    destination: &Path,
    inputs: &[&Path],
) -> Result<ReferenceDeckReport, ReferenceDeckError> {
    let decks = prepare_decks(inputs)?;
    let (mut database, staged) = clone_catalog(source, destination)?;
    let tx = database.transaction()?;
    let mut report = ReferenceDeckReport {
        decks: decks.len(),
        entries: 0,
        by_origin: BTreeMap::new(),
    };
    for (id, prepared) in &decks {
        import_deck(&tx, id, prepared)?;
        report.entries += prepared.deck.sections.values().map(Vec::len).sum::<usize>();
        *report
            .by_origin
            .entry(prepared.deck.metadata.origin_kind.clone())
            .or_default() += 1;
    }
    let integrity: String = tx.query_row("PRAGMA integrity_check", [], |row| row.get(0))?;
    let foreign_keys: i64 =
        tx.query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |row| {
            row.get(0)
        })?;
    if integrity != "ok" || foreign_keys != 0 {
        return Err(ReferenceDeckError::Verification {
            integrity,
            foreign_keys,
        });
    }
    tx.commit()?;
    publish_catalog(database, staged, destination)?;
    Ok(report)
}

fn prepare_decks(inputs: &[&Path]) -> Result<BTreeMap<String, PreparedDeck>, ReferenceDeckError> {
    let mut files = BTreeSet::new();
    for &path in inputs {
        let metadata = fs::metadata(path).map_err(|source| io_at(path, source))?;
        if metadata.is_dir() {
            collect_json(path, &mut files)?;
        } else if metadata.is_file() {
            files.insert(path.to_path_buf());
        } else {
            return Err(invalid(path, "路径需为文件或目录".to_owned()));
        }
    }
    if files.is_empty() {
        return Err(ReferenceDeckError::NoFiles);
    }
    let mut decks = BTreeMap::<String, PreparedDeck>::new();
    for path in files {
        let bytes = fs::read(&path).map_err(|source| io_at(&path, source))?;
        let DeckFile { deck_id, deck } =
            serde_json::from_slice(&bytes).map_err(|source| json_at(&path, source))?;
        if deck_id.trim().is_empty()
            || deck.name.trim().is_empty()
            || deck.metadata.origin_kind.trim().is_empty()
        {
            return Err(invalid(
                &path,
                "卡组标识、名称和来源类型不能为空".to_owned(),
            ));
        }
        if let Some(existing) = decks.get(&deck_id) {
            if existing.deck != deck {
                return Err(ReferenceDeckError::ConflictingInput {
                    deck_id,
                    first: existing.path.clone(),
                    second: path,
                });
            }
            continue;
        }
        for (section, entries) in &deck.sections {
            let mut cards = BTreeSet::new();
            for entry in entries {
                if !cards.insert(&entry.card_id) {
                    return Err(invalid(
                        &path,
                        format!(
                            "分区 {section} 重复列出卡牌 {}，需要合并张数",
                            entry.card_id
                        ),
                    ));
                }
            }
        }
        let gameplay_sha256 = deck
            .deck_sha256()
            .map_err(|source| ReferenceDeckError::Deck {
                path: path.clone(),
                source,
            })?;
        let metadata_json =
            serde_json::to_string(&deck.metadata).map_err(|source| json_at(&path, source))?;
        decks.insert(
            deck_id,
            PreparedDeck {
                path,
                deck,
                gameplay_sha256,
                metadata_json,
            },
        );
    }
    Ok(decks)
}

fn collect_json(directory: &Path, files: &mut BTreeSet<PathBuf>) -> Result<(), ReferenceDeckError> {
    for entry in fs::read_dir(directory).map_err(|source| io_at(directory, source))? {
        let entry = entry.map_err(|source| io_at(directory, source))?;
        let path = entry.path();
        let kind = entry.file_type().map_err(|source| io_at(&path, source))?;
        if kind.is_dir() {
            collect_json(&path, files)?;
        } else if kind.is_file()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            files.insert(path);
        }
    }
    Ok(())
}

fn import_deck(
    database: &Connection,
    deck_id: &str,
    prepared: &PreparedDeck,
) -> Result<(), ReferenceDeckError> {
    let deck = &prepared.deck;
    let stored = database
        .query_row(
            "SELECT game_id,name,target_format,deck_sha256,metadata_json
             FROM reference_decks WHERE deck_id=?1",
            [deck_id],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, String>(4)?,
                ))
            },
        )
        .optional()?;
    if let Some((game_id, name, target_format, sha256, metadata_json)) = stored {
        if game_id != deck.game_id {
            return Err(ReferenceDeckError::GameMismatch {
                deck_id: deck_id.to_owned(),
                stored_game: game_id,
                incoming_game: deck.game_id.clone(),
            });
        }
        if name == deck.name
            && target_format == deck.target_format
            && sha256 == prepared.gameplay_sha256
            && metadata_json == prepared.metadata_json
            && entries_match(database, deck_id, deck)?
        {
            return Ok(());
        }
        database.execute(
            "DELETE FROM reference_deck_entries WHERE deck_id=?1",
            [deck_id],
        )?;
    }

    database
        .execute(
            "INSERT INTO reference_decks (deck_id,game_id,name,target_format,deck_sha256,metadata_json)
             VALUES (?1,?2,?3,?4,?5,?6)
             ON CONFLICT(deck_id) DO UPDATE SET name=excluded.name,target_format=excluded.target_format,
                 deck_sha256=excluded.deck_sha256,metadata_json=excluded.metadata_json",
            params![deck_id, deck.game_id, deck.name, deck.target_format, prepared.gameplay_sha256, prepared.metadata_json],
        )
        .map_err(|source| ReferenceDeckError::Header { deck_id: deck_id.to_owned(), source })?;
    let mut insert = database.prepare_cached(
        "INSERT INTO reference_deck_entries (deck_id,section,card_id,game_id,count,preferred_printing_id,position)
         VALUES (?1,?2,?3,?4,?5,?6,?7)",
    )?;
    for (section, entries) in &deck.sections {
        for (position, entry) in entries.iter().enumerate() {
            let position = i64::try_from(position).map_err(|_| {
                invalid(
                    &prepared.path,
                    format!("分区 {section} 的卡牌位置超出 SQLite 整数范围"),
                )
            })?;
            insert
                .execute(params![
                    deck_id,
                    section,
                    entry.card_id,
                    deck.game_id,
                    entry.count,
                    entry.preferred_printing_id,
                    position,
                ])
                .map_err(|source| ReferenceDeckError::Entry {
                    deck_id: deck_id.to_owned(),
                    section: section.clone(),
                    card_id: entry.card_id.clone(),
                    source: Box::new(source),
                })?;
        }
    }
    Ok(())
}

fn entries_match(database: &Connection, deck_id: &str, deck: &DeckSpec) -> rusqlite::Result<bool> {
    let mut query = database.prepare_cached(
        "SELECT section,position,card_id,count,preferred_printing_id
         FROM reference_deck_entries WHERE deck_id=?1 ORDER BY section COLLATE BINARY, position",
    )?;
    let mut rows = query.query([deck_id])?;
    for (section, entries) in &deck.sections {
        for (position, entry) in entries.iter().enumerate() {
            let Some(row) = rows.next()? else {
                return Ok(false);
            };
            if row.get::<_, String>(0)? != *section
                || usize::try_from(row.get::<_, i64>(1)?).ok() != Some(position)
                || row.get::<_, String>(2)? != entry.card_id
                || row.get::<_, u8>(3)? != entry.count
                || row.get::<_, Option<String>>(4)? != entry.preferred_printing_id
            {
                return Ok(false);
            }
        }
    }
    Ok(rows.next()?.is_none())
}

fn io_at(path: &Path, source: io::Error) -> ReferenceDeckError {
    ReferenceDeckError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn json_at(path: &Path, source: serde_json::Error) -> ReferenceDeckError {
    ReferenceDeckError::Json {
        path: path.to_path_buf(),
        source,
    }
}

fn invalid(path: &Path, message: String) -> ReferenceDeckError {
    ReferenceDeckError::Invalid {
        path: path.to_path_buf(),
        message,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tcg_pack::{DeckEntry, DeckMeta};

    use crate::catalog::{create_catalog, open_catalog_read_only};

    use super::*;

    fn catalog_fixture(path: &Path) {
        create_catalog(path).unwrap();
        let db = Connection::open(path).unwrap();
        db.pragma_update(None, "foreign_keys", true).unwrap();
        db.execute_batch(
            "INSERT INTO games VALUES ('example', 'Example', '{}');
             INSERT INTO cards (card_id,game_id,name,name_key,layout,gameplay_schema_ver,gameplay_payload_json)
             VALUES ('example:a','example','A','a','single','example.card.v2','{}'),
                    ('example:b','example','B','b','single','example.card.v2','{}');
             INSERT INTO printings (printing_id,game_id,source_printing_id,extension_json)
             VALUES ('example:a-1','example','a-1','{}'), ('example:a-2','example','a-2','{}'),
                    ('example:b-1','example','b-1','{}');
             INSERT INTO printing_faces (printing_id,face,card_key,position,card_position,extension_json,game_id)
             SELECT p.printing_id,'front',c.card_key,0,0,'{}',p.game_id
             FROM printings p JOIN cards c ON c.card_id=substr(p.printing_id,1,9);",
        )
        .unwrap();
    }

    fn deck(preferred: &str) -> DeckSpec {
        DeckSpec {
            game_id: "example".into(),
            name: "示例历史卡组".into(),
            target_format: Some("historic-format".into()),
            sections: BTreeMap::from([(
                "flex".into(),
                vec![
                    DeckEntry {
                        card_id: "example:b".into(),
                        count: 2,
                        preferred_printing_id: None,
                    },
                    DeckEntry {
                        card_id: "example:a".into(),
                        count: 1,
                        preferred_printing_id: Some(preferred.into()),
                    },
                ],
            )]),
            metadata: DeckMeta {
                origin_kind: "historic".into(),
                ..Default::default()
            },
        }
    }

    fn write_deck(path: &Path, deck: &DeckSpec) {
        let bytes =
            serde_json::to_vec(&json!({ "deck_id": "historic-reference", "deck": deck })).unwrap();
        fs::write(path, bytes).unwrap();
    }

    fn read_printing(path: &Path) -> (String, Option<String>) {
        let view = open_catalog_read_only(path).unwrap();
        view.query_row(
            "SELECT d.deck_sha256,e.preferred_printing_id FROM reference_decks d
             JOIN reference_deck_entries e USING(deck_id,game_id)
             WHERE d.deck_id='historic-reference' AND e.section='flex' AND e.position=1 AND e.card_id='example:a'",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        ).unwrap()
    }

    #[test]
    fn import_is_idempotent_and_printing_updates_keep_the_gameplay_hash() {
        let scratch = tempfile::tempdir().unwrap();
        let source = scratch.path().join("source.sqlite3");
        catalog_fixture(&source);
        let directory = scratch.path().join("decks");
        let nested = directory.join("nested");
        fs::create_dir_all(&nested).unwrap();
        fs::write(directory.join("README.txt"), "说明文件").unwrap();
        let file = nested.join("reference.json");
        let original = deck("example:a-1");
        write_deck(&file, &original);

        let first = scratch.path().join("first.sqlite3");
        let report = build_reference_decks(&source, &first, &[&directory, &file]).unwrap();
        assert_eq!(
            report,
            ReferenceDeckReport {
                decks: 1,
                entries: 2,
                by_origin: BTreeMap::from([("historic".into(), 1)]),
            }
        );
        let expected = (original.deck_sha256().unwrap(), Some("example:a-1".into()));
        assert_eq!(read_printing(&first), expected);
        let source_count: i64 = open_catalog_read_only(&source)
            .unwrap()
            .query_row("SELECT count(*) FROM reference_decks", [], |row| row.get(0))
            .unwrap();
        assert_eq!(source_count, 0);

        let repeated = scratch.path().join("repeated.sqlite3");
        assert_eq!(
            build_reference_decks(&first, &repeated, &[&directory]).unwrap(),
            report
        );
        assert_eq!(read_printing(&repeated), expected);
        let counts: (i64,i64) = open_catalog_read_only(&repeated).unwrap().query_row(
            "SELECT (SELECT count(*) FROM reference_decks), (SELECT count(*) FROM reference_deck_entries)",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        ).unwrap();
        assert_eq!(counts, (1, 2));

        write_deck(&file, &deck("example:a-2"));
        let updated = scratch.path().join("updated.sqlite3");
        assert_eq!(
            build_reference_decks(&first, &updated, &[&file]).unwrap(),
            report
        );
        assert_eq!(
            read_printing(&updated),
            (expected.0.clone(), Some("example:a-2".into()))
        );
        assert_eq!(read_printing(&first), expected);
    }

    #[test]
    fn invalid_replacement_cannot_publish_or_change_the_source() {
        let scratch = tempfile::tempdir().unwrap();
        let source = scratch.path().join("source.sqlite3");
        catalog_fixture(&source);
        let file = scratch.path().join("deck.json");
        let first = scratch.path().join("first.sqlite3");
        write_deck(&file, &deck("example:a-1"));
        build_reference_decks(&source, &first, &[&file]).unwrap();
        let expected = read_printing(&first);

        let rejected_path = scratch.path().join("rejected.sqlite3");
        write_deck(&file, &deck("example:b-1"));
        assert!(matches!(
            build_reference_decks(&first, &rejected_path, &[&file]),
            Err(ReferenceDeckError::Entry { card_id, .. }) if card_id == "example:a"
        ));
        assert!(!rejected_path.exists());
        assert_eq!(read_printing(&first), expected);

        let mut duplicate = deck("example:a-1");
        let entries = duplicate.sections.get_mut("flex").unwrap();
        entries.push(entries[0].clone());
        write_deck(&file, &duplicate);
        assert!(matches!(
            build_reference_decks(&first, &rejected_path, &[&file]),
            Err(ReferenceDeckError::Invalid { .. })
        ));
        assert!(!rejected_path.exists());
    }
}
