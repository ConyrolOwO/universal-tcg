//! Canonical gameplay and editorial fingerprints.

use rusqlite::{Connection, params};
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

/// 影响规则结算的规范化卡牌修订内容。
pub struct GameplayContent<'a> {
    pub name: &'a str,
    pub name_key: &'a str,
    pub layout: &'a str,
    pub language: Option<&'a str>,
    pub rules_text: &'a str,
    pub effect_text: &'a str,
    pub schema: &'a str,
    pub payload: &'a Value,
}

/// 计算已规范化的玩法修订指纹。
pub fn gameplay_fingerprint(content: &GameplayContent<'_>) -> Result<String, serde_json::Error> {
    fingerprint(&(
        "tcg.gameplay.v2",
        content.name,
        content.name_key,
        content.layout,
        content.language,
        content.rules_text,
        content.effect_text,
        content.schema,
        content.payload,
    ))
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EditorialContent {
    pub rulings_json: String,
    pub pending_errata_json: String,
    pub effect_analysis_json: String,
    pub embedding_text: String,
}

impl EditorialContent {
    /// Compute the editorial fingerprint independently of gameplay or snapshot identity.
    pub fn editorial_sha256(&self) -> Result<String, serde_json::Error> {
        editorial_fingerprint(
            &self.rulings_json,
            &self.pending_errata_json,
            &self.effect_analysis_json,
            &self.embedding_text,
        )
    }
}

pub(crate) fn editorial_fingerprint(
    rulings_json: &str,
    pending_errata_json: &str,
    effect_analysis_json: &str,
    embedding_text: &str,
) -> Result<String, serde_json::Error> {
    fingerprint(&(
        "tcg.editorial.v2",
        serde_json::from_str::<Value>(rulings_json)?,
        serde_json::from_str::<Value>(pending_errata_json)?,
        serde_json::from_str::<Value>(effect_analysis_json)?,
        embedding_text,
    ))
}

fn fingerprint(value: &impl Serialize) -> Result<String, serde_json::Error> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}

#[derive(Debug, Error)]
pub enum RevisionError {
    #[error("编审修订 JSON 解析失败: {0}")]
    Json(#[from] serde_json::Error),
    #[error("编审修订 SQLite 操作失败: {0}")]
    Sqlite(#[from] rusqlite::Error),
}

/// Append editorial content and select it for a card in a writable staging catalog.
pub fn revise_editorial(
    database: &Connection,
    snapshot_id: &str,
    card_id: &str,
    content: &EditorialContent,
) -> Result<String, RevisionError> {
    let sha = content.editorial_sha256()?;
    let tx = database.unchecked_transaction()?;
    let current: String = tx.query_row(
        "SELECT editorial_sha256 FROM snapshot_cards WHERE snapshot_id=?1 AND card_id=?2",
        (snapshot_id, card_id),
        |row| row.get(0),
    )?;
    if current != sha {
        tx.execute(
            "INSERT INTO card_editorial_revisions (
                editorial_sha256,card_id,rulings_json,pending_errata_json,effect_analysis_json,embedding_text
             ) VALUES (?1,?2,?3,?4,?5,?6)
             ON CONFLICT(editorial_sha256,card_id) DO NOTHING",
            params![sha, card_id, content.rulings_json, content.pending_errata_json,
                content.effect_analysis_json, content.embedding_text],
        )?;
        tx.execute(
            "UPDATE snapshot_cards SET editorial_sha256=?3 WHERE snapshot_id=?1 AND card_id=?2",
            (snapshot_id, card_id, &sha),
        )?;
    }
    tx.commit()?;
    Ok(sha)
}
