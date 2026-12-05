use std::ops::Range;

use miniz_oxide::{deflate::compress_to_vec_zlib, inflate::decompress_to_vec_zlib_with_limit};
use rusqlite::{Connection, OptionalExtension, Row, Statement, params};
use serde::{Deserialize, Serialize};

use crate::payload::{CardInput, NormalizedCard, migrate_card};

use super::MigrationError;

const MAX_CARDS_PER_SOURCE_BLOCK: usize = 256;

/// 迁移时保留的原始供应方数据。
#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LegacyCardSource {
    pub energy: Option<i64>,
    pub power: Option<i64>,
    pub might: Option<i64>,
    pub might_bonus: Option<i64>,
    pub stats_json: String,
    pub effects_json: String,
    pub extension_json: String,
}

/// 读取迁移时保留的供应方数据，用于原始资料核对。
pub fn read_legacy_card_source(
    database: &Connection,
    card_id: &str,
) -> Result<Option<LegacyCardSource>, MigrationError> {
    LegacySources::new(database).read(card_id)
}

pub(crate) struct LegacySources<'a> {
    database: &'a Connection,
    cached_block: Option<(i64, Vec<u8>)>,
}

impl<'a> LegacySources<'a> {
    pub(crate) fn new(database: &'a Connection) -> Self {
        Self {
            database,
            cached_block: None,
        }
    }

    pub(crate) fn read(
        &mut self,
        card_id: &str,
    ) -> Result<Option<LegacyCardSource>, MigrationError> {
        let archived = self
            .database
            .prepare_cached(
                "SELECT legacy_source_block_id, legacy_source_offset, legacy_source_size
             FROM cards WHERE card_id = ?1",
            )?
            .query_row([card_id], |row| {
                Ok((
                    row.get::<_, Option<i64>>(0)?,
                    row.get::<_, Option<i64>>(1)?,
                    row.get::<_, Option<i64>>(2)?,
                ))
            })
            .optional()?;
        let (block_id, offset, size) = match archived {
            None | Some((None, None, None)) => return Ok(None),
            Some((Some(block_id), Some(offset), Some(size))) => (block_id, offset, size),
            _ => {
                return Err(MigrationError::Compression(format!(
                    "卡牌 {card_id} 的原始资料索引不完整"
                )));
            }
        };
        let decoded = self.block(block_id)?;
        let (Ok(offset), Ok(size)) = (usize::try_from(offset), usize::try_from(size)) else {
            return Err(MigrationError::Compression(format!(
                "卡牌 {card_id} 的分块 {block_id} 存在无效的偏移或长度"
            )));
        };
        let end = offset
            .checked_add(size)
            .filter(|&end| size > 0 && end <= decoded.len())
            .ok_or_else(|| {
                MigrationError::Compression(format!(
                    "卡牌 {card_id} 的资料偏移 {offset} 和长度 {size} 超出分块 {block_id}"
                ))
            })?;
        Ok(Some(serde_json::from_slice(&decoded[offset..end])?))
    }

    fn block(&mut self, block_id: i64) -> Result<&[u8], MigrationError> {
        if self
            .cached_block
            .as_ref()
            .is_none_or(|(id, _)| *id != block_id)
        {
            let (byte_count, compressed): (i64, Vec<u8>) = self.database.prepare_cached(
                "SELECT byte_count, content_zlib FROM legacy_card_source_blocks WHERE block_id = ?1",
            )?.query_row([block_id], |row| Ok((row.get(0)?, row.get(1)?)))?;
            let byte_count = usize::try_from(byte_count)
                .map_err(|_| MigrationError::Compression(format!("分块 {block_id} 长度无效")))?;
            let decoded =
                decompress_to_vec_zlib_with_limit(&compressed, byte_count).map_err(|error| {
                    MigrationError::Compression(format!("分块 {block_id}：{error}"))
                })?;
            if decoded.len() != byte_count {
                return Err(MigrationError::Compression(format!(
                    "分块 {block_id} 预期 {byte_count} 字节，实际 {} 字节",
                    decoded.len()
                )));
            }
            self.cached_block = Some((block_id, decoded));
        }
        Ok(&self.cached_block.as_ref().expect("block was loaded").1)
    }
}

struct LegacyCard {
    card_id: String,
    game_id: String,
    name: String,
    name_key: String,
    source_card_id: Option<String>,
    slug: Option<String>,
    rules_language: Option<String>,
    reference_printing_id: Option<String>,
    reference_face: Option<String>,
    rules_text: Option<String>,
    effect_text: Option<String>,
    source: LegacyCardSource,
}

impl LegacyCard {
    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            card_id: row.get("card_id")?,
            game_id: row.get("game_id")?,
            name: row.get("name")?,
            name_key: row.get("name_key")?,
            source_card_id: row.get("source_card_id")?,
            slug: row.get("slug")?,
            rules_language: row.get("rules_language")?,
            reference_printing_id: row.get("rules_reference_printing_id")?,
            reference_face: row.get("rules_reference_face")?,
            rules_text: row.get("rules_text")?,
            effect_text: row.get("effect_text")?,
            source: LegacyCardSource {
                energy: row.get("energy")?,
                power: row.get("power")?,
                might: row.get("might")?,
                might_bonus: row.get("might_bonus")?,
                stats_json: row.get("stats_json")?,
                effects_json: row.get("effects_json")?,
                extension_json: row.get("extension_json")?,
            },
        })
    }

    fn normalize(&self) -> Result<NormalizedCard, MigrationError> {
        let input = CardInput {
            name: &self.name,
            rules_text: self.rules_text.as_deref(),
            stats_json: &self.source.stats_json,
            effects_json: &self.source.effects_json,
            extension_json: &self.source.extension_json,
        };
        migrate_card(&self.game_id, input).map_err(|source| MigrationError::Payload {
            card_id: self.card_id.clone(),
            source,
        })
    }
}

pub(super) fn copy_cards(database: &Connection) -> Result<(), MigrationError> {
    let mut input = database.prepare(
        "SELECT * FROM legacy.cards ORDER BY game_id COLLATE BINARY, card_id COLLATE BINARY",
    )?;
    let mut insert_block = database.prepare(
        "INSERT INTO main.legacy_card_source_blocks (byte_count, content_zlib) VALUES (?1, ?2)",
    )?;
    let mut insert_card = database.prepare(
        "INSERT INTO main.cards (
            card_id, game_id, name, name_key, source_card_id, slug, layout, rules_language,
            rules_reference_printing_id, rules_reference_face, base_rules_text, base_effect_text,
            gameplay_schema_ver, gameplay_payload_json, legacy_source_block_id,
            legacy_source_offset, legacy_source_size
         ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17)",
    )?;
    let mut insert_face = database.prepare(
        "INSERT INTO main.card_faces
            (card_key, face_index, face_kind, name, rules_text, inherits_base_rules)
         VALUES (?1,?2,?3,?4,?5,?6)",
    )?;

    let mut batch: Vec<LegacyCard> = Vec::with_capacity(MAX_CARDS_PER_SOURCE_BLOCK);
    for card in input.query_map([], LegacyCard::read)? {
        let card = card?;
        if batch.len() == MAX_CARDS_PER_SOURCE_BLOCK
            || batch
                .last()
                .is_some_and(|previous| previous.game_id != card.game_id)
        {
            store_block(
                &mut batch,
                &mut insert_block,
                &mut insert_card,
                &mut insert_face,
            )?;
        }
        batch.push(card);
    }
    if !batch.is_empty() {
        store_block(
            &mut batch,
            &mut insert_block,
            &mut insert_card,
            &mut insert_face,
        )?;
    }
    Ok(())
}

fn store_block(
    cards: &mut Vec<LegacyCard>,
    insert_block: &mut Statement<'_>,
    insert_card: &mut Statement<'_>,
    insert_face: &mut Statement<'_>,
) -> Result<(), MigrationError> {
    let mut raw = Vec::new();
    let slices = cards
        .iter()
        .map(|card| append_source(&mut raw, &card.source))
        .collect::<Result<Vec<_>, _>>()?;
    let compressed = compress_to_vec_zlib(&raw, 6);
    let block_id = insert_block.insert(params![raw.len() as i64, compressed])?;

    for (card, slice) in cards.drain(..).zip(slices) {
        let normalized = card.normalize()?;
        let card_key = insert_card.insert(params![
            card.card_id,
            card.game_id,
            card.name,
            card.name_key,
            card.source_card_id,
            card.slug,
            normalized.layout,
            card.rules_language,
            card.reference_printing_id,
            card.reference_face,
            card.rules_text,
            card.effect_text,
            format!("{}.card.v2", card.game_id),
            normalized.payload,
            block_id,
            slice.start as i64,
            slice.len() as i64,
        ])?;
        if normalized.faces.is_empty() {
            insert_face.execute(params![card_key, 0, "front", card.name, None::<&str>, true])?;
            continue;
        }
        for (index, face) in normalized.faces.into_iter().enumerate() {
            let inherited = face.rules_text == card.rules_text;
            let rules = if inherited {
                None
            } else {
                face.rules_text.as_deref()
            };
            insert_face.execute(params![
                card_key,
                index as i64,
                face.kind,
                face.name,
                rules,
                inherited
            ])?;
        }
    }
    Ok(())
}

fn append_source(
    buffer: &mut Vec<u8>,
    source: &LegacyCardSource,
) -> Result<Range<usize>, serde_json::Error> {
    let start = buffer.len();
    serde_json::to_writer(&mut *buffer, source)?;
    Ok(start..buffer.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_source_block_preserves_exact_json_and_checks_the_index() {
        let database = Connection::open_in_memory().unwrap();
        database
            .execute_batch(
                "CREATE TABLE legacy_card_source_blocks (
                     block_id INTEGER PRIMARY KEY, byte_count INTEGER, content_zlib BLOB
                 );
                 CREATE TABLE cards (
                     card_id TEXT PRIMARY KEY, legacy_source_block_id INTEGER,
                     legacy_source_offset INTEGER, legacy_source_size INTEGER
                 );",
            )
            .unwrap();
        let first = LegacyCardSource {
            energy: Some(2),
            power: None,
            might: None,
            might_bonus: None,
            stats_json: r#"{ "energy": 2 }"#.into(),
            effects_json: r#"[{"text":"样例"}]"#.into(),
            extension_json: "{}".into(),
        };
        let second = LegacyCardSource {
            energy: None,
            power: Some(1),
            might: Some(4),
            might_bonus: Some(2),
            stats_json: r#"{"power":1, "might":4, "might_bonus":2}"#.into(),
            effects_json: "[]".into(),
            extension_json: r#"{ "rules": ["示例\n说明"] }"#.into(),
        };
        let mut raw = Vec::new();
        let first_slice = append_source(&mut raw, &first).unwrap();
        let second_slice = append_source(&mut raw, &second).unwrap();
        database
            .execute(
                "INSERT INTO legacy_card_source_blocks VALUES (1, ?1, ?2)",
                params![raw.len() as i64, compress_to_vec_zlib(&raw, 6)],
            )
            .unwrap();

        for (id, slice) in [("first", first_slice), ("second", second_slice)] {
            database
                .execute(
                    "INSERT INTO cards VALUES (?1, 1, ?2, ?3)",
                    params![id, slice.start as i64, slice.len() as i64],
                )
                .unwrap();
        }
        database
            .execute("INSERT INTO cards (card_id) VALUES ('new')", [])
            .unwrap();
        assert_eq!(
            read_legacy_card_source(&database, "first").unwrap(),
            Some(first)
        );
        assert_eq!(
            read_legacy_card_source(&database, "second").unwrap(),
            Some(second)
        );
        assert_eq!(read_legacy_card_source(&database, "new").unwrap(), None);

        database
            .execute(
                "UPDATE legacy_card_source_blocks SET byte_count = byte_count + 1",
                [],
            )
            .unwrap();
        assert!(matches!(
            read_legacy_card_source(&database, "first"),
            Err(MigrationError::Compression(_))
        ));
        database
            .execute(
                "UPDATE cards SET legacy_source_size = ?1 WHERE card_id = 'second'",
                [raw.len() as i64],
            )
            .unwrap();
        assert!(matches!(
            read_legacy_card_source(&database, "second"),
            Err(MigrationError::Compression(_))
        ));
    }
}
