use miniz_oxide::deflate::compress_to_vec_zlib;
use rusqlite::{Connection, Row, params};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::payload::migrate_riftbound_revision;

use super::MigrationError;

struct LegacyRevision {
    revision_id: String,
    card_id: String,
    name: String,
    name_key: String,
    layout: String,
    game_id: String,
    rules_language: Option<String>,
    numbered_sets_json: String,
    rules_text: String,
    effect_text: String,
    old_gameplay_sha256: String,
    fields_json: String,
    rulings_json: String,
    analysis_json: String,
    applied_errata_json: String,
    pending_errata_json: String,
    embedding_text: String,
}

impl LegacyRevision {
    fn read(row: &Row<'_>) -> rusqlite::Result<Self> {
        Ok(Self {
            revision_id: row.get("revision_id")?,
            card_id: row.get("card_id")?,
            name: row.get("name")?,
            name_key: row.get("name_key")?,
            layout: row.get("layout")?,
            game_id: row.get("game_id")?,
            rules_language: row.get("rules_language")?,
            numbered_sets_json: row.get("numbered_sets_json")?,
            rules_text: row.get("rules_text")?,
            effect_text: row.get("effect_text")?,
            old_gameplay_sha256: row.get("gameplay_sha256")?,
            fields_json: row.get("fields_json")?,
            rulings_json: row.get("rulings_json")?,
            analysis_json: row.get("effect_analysis_json")?,
            applied_errata_json: row.get("applied_errata_json")?,
            pending_errata_json: row.get("pending_errata_json")?,
            embedding_text: row.get("embedding_text")?,
        })
    }
}

pub(super) fn copy_revisions(database: &Connection) -> Result<(), MigrationError> {
    let mut input = database.prepare(
        "SELECT r.*, c.layout, c.game_id FROM legacy.card_rule_revisions r
         JOIN main.cards c USING (card_id) ORDER BY r.card_id, r.revision_id",
    )?;
    let mut insert_gameplay = database.prepare(
        "INSERT INTO main.card_gameplay_revisions (
            gameplay_sha256, card_id, name, name_key, layout, rules_language, rules_text,
            effect_text, gameplay_schema_ver, gameplay_payload_json, applied_errata_json
         ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,'[]')
         ON CONFLICT (gameplay_sha256, card_id) DO NOTHING",
    )?;
    let mut insert_editorial = database.prepare(
        "INSERT INTO main.card_editorial_revisions (
            editorial_sha256, card_id, rulings_json, pending_errata_json, effect_analysis_json, embedding_text
         ) VALUES (?1,?2,?3,?4,?5,?6)
         ON CONFLICT (editorial_sha256, card_id) DO NOTHING",
    )?;
    let mut insert_map = database.prepare(
        "INSERT INTO main.legacy_card_revision_map (
            legacy_revision_id, card_id, legacy_gameplay_sha256, gameplay_sha256,
            editorial_sha256, numbered_sets_json, source_fields_zlib, source_applied_errata_json
         ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
    )?;
    for revision in input.query_map([], LegacyRevision::read)? {
        let revision = revision?;
        if revision.game_id != "riftbound" {
            return Err(MigrationError::Verification(format!(
                "缺少游戏 {} 的 V1 历史修订转换",
                revision.game_id
            )));
        }
        let payload = migrate_riftbound_revision(&revision.fields_json).map_err(|source| {
            MigrationError::Payload {
                card_id: revision.card_id.clone(),
                source,
            }
        })?;
        let schema = format!("{}.card.v2", revision.game_id);

        // V1 applied-errata objects describe provenance; the resulting rules and payload
        // already include the applied changes.
        let gameplay = fingerprint(&(
            "tcg.gameplay.v2",
            &revision.name,
            &revision.name_key,
            &revision.layout,
            &revision.rules_language,
            &revision.rules_text,
            &revision.effect_text,
            &schema,
            serde_json::from_str::<Value>(&payload)?,
        ))?;
        let editorial = fingerprint(&(
            "tcg.editorial.v2",
            serde_json::from_str::<Value>(&revision.rulings_json)?,
            serde_json::from_str::<Value>(&revision.pending_errata_json)?,
            serde_json::from_str::<Value>(&revision.analysis_json)?,
            &revision.embedding_text,
        ))?;

        insert_gameplay.execute(params![
            gameplay,
            revision.card_id,
            revision.name,
            revision.name_key,
            revision.layout,
            revision.rules_language,
            revision.rules_text,
            revision.effect_text,
            schema,
            payload,
        ])?;
        insert_editorial.execute(params![
            editorial,
            revision.card_id,
            revision.rulings_json,
            revision.pending_errata_json,
            revision.analysis_json,
            revision.embedding_text,
        ])?;
        insert_map.execute(params![
            revision.revision_id,
            revision.card_id,
            revision.old_gameplay_sha256,
            gameplay,
            editorial,
            revision.numbered_sets_json,
            compress_to_vec_zlib(revision.fields_json.as_bytes(), 6),
            revision.applied_errata_json,
        ])?;
    }
    Ok(())
}

fn fingerprint(content: &impl Serialize) -> Result<String, serde_json::Error> {
    Ok(format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(content)?)
    ))
}
