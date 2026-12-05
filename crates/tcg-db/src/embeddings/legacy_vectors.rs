use rusqlite::Connection;
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::EmbeddingError;

#[derive(Serialize)]
pub(super) struct Model {
    pub(super) model_id: String,
    pub(super) name: String,
    pub(super) model_revision: Option<String>,
    pub(super) dimensions: usize,
    pub(super) dtype: String,
    pub(super) normalized: bool,
    pub(super) max_seq_length: Option<i64>,
}

#[derive(Serialize)]
pub(super) struct Scope {
    pub(super) game_id: String,
    pub(super) snapshot_id: Option<String>,
}

#[derive(Serialize)]
pub(super) struct Row {
    pub(super) card_id: String,
    pub(super) source: Option<SourceVector>,
}

#[derive(Serialize)]
pub(super) struct SourceVector {
    pub(super) embedding_id: i64,
    pub(super) input_sha256: String,
    pub(super) vector_sha256: String,
    pub(super) phase1_row: Option<i64>,
}

pub(super) struct VectorSet {
    pub(super) rows: Vec<Row>,
    pub(super) matrix: Vec<u8>,
    pub(super) present: Vec<u8>,
}

pub(super) fn load_models(connection: &Connection) -> Result<Vec<Model>, EmbeddingError> {
    let mut statement = connection.prepare(
        "SELECT model_id, name, model_revision, dimensions, dtype, normalized, max_seq_length
         FROM embedding_models ORDER BY model_id COLLATE BINARY",
    )?;
    let mut result = Vec::new();
    let mut rows = statement.query([])?;

    while let Some(row) = rows.next()? {
        let model_id: String = row.get("model_id")?;
        let dimensions: i64 = row.get("dimensions")?;
        let dtype: String = row.get("dtype")?;
        let dimensions = usize::try_from(dimensions)
            .ok()
            .filter(|count| *count > 0 && count.checked_mul(2).is_some())
            .ok_or_else(|| {
                EmbeddingError::Invalid(format!("模型 {model_id} 的向量维数无效：{dimensions}"))
            })?;
        if dtype != "float16" {
            return Err(EmbeddingError::Invalid(format!(
                "模型 {model_id} 的向量类型无效：{dtype}"
            )));
        }

        result.push(Model {
            model_id,
            name: row.get("name")?,
            model_revision: row.get("model_revision")?,
            dimensions,
            dtype,
            normalized: row.get("normalized")?,
            max_seq_length: row.get("max_seq_length")?,
        });
    }

    Ok(result)
}

pub(super) fn load_scopes(
    connection: &Connection,
    model: &Model,
) -> Result<Vec<Scope>, EmbeddingError> {
    let mut statement = connection.prepare(
        "WITH scopes AS (
             SELECT c.game_id, NULL AS snapshot_id
             FROM card_embeddings AS e
             JOIN cards AS c USING (card_id)
             WHERE e.model_id = ?1 AND e.phase1_row IS NOT NULL
             UNION
             SELECT s.game_id, s.snapshot_id
             FROM rule_snapshots AS s
             JOIN snapshot_cards AS sc USING (snapshot_id)
             JOIN card_embeddings AS e USING (embedding_id)
             WHERE e.model_id = ?1
         )
         SELECT game_id, snapshot_id
         FROM scopes
         ORDER BY game_id COLLATE BINARY, snapshot_id COLLATE BINARY",
    )?;
    let result = statement
        .query_map([&model.model_id], |row| {
            Ok(Scope {
                game_id: row.get(0)?,
                snapshot_id: row.get(1)?,
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(result)
}

pub(super) fn load_scope(
    connection: &Connection,
    scope: &Scope,
    model: &Model,
) -> Result<VectorSet, EmbeddingError> {
    let (query, selector) = match &scope.snapshot_id {
        Some(snapshot_id) => (SNAPSHOT_ROWS, snapshot_id.as_str()),
        None => (CATALOG_ROWS, model.model_id.as_str()),
    };
    let mut statement = connection.prepare(query)?;
    let mut records = statement.query([scope.game_id.as_str(), selector])?;
    let mut result = VectorSet {
        rows: Vec::new(),
        matrix: Vec::new(),
        present: Vec::new(),
    };
    let row_bytes = model.dimensions * 2;
    let missing = vec![0; row_bytes];

    while let Some(record) = records.next()? {
        let card_id: String = record.get("card_id")?;
        let game_id: Option<String> = record.get("card_game_id")?;
        if game_id.as_deref() != Some(scope.game_id.as_str()) {
            return Err(EmbeddingError::Invalid(format!(
                "向量范围 {selector} 中的卡牌 {card_id} 不属于游戏 {}",
                scope.game_id
            )));
        }
        if result.rows.last().is_some_and(|row| row.card_id >= card_id) {
            return Err(EmbeddingError::Invalid(format!(
                "向量范围 {selector} 中的卡牌重复或顺序无效：{card_id}"
            )));
        }

        let source_id: Option<i64> = record.get("source_id")?;
        if scope.snapshot_id.is_some() {
            let expected_id: Option<i64> = record.get("snapshot_embedding_id")?;
            let old_row: Option<i64> = record.get("snapshot_vector_row")?;
            if expected_id != source_id
                || old_row.is_some() != source_id.is_some()
                || old_row.is_some_and(|row| usize::try_from(row).ok() != Some(result.rows.len()))
            {
                return Err(EmbeddingError::Invalid(format!(
                    "快照 {selector} 中卡牌 {card_id} 的向量引用或行号无效"
                )));
            }
        }

        let source = match source_id {
            Some(embedding_id) => {
                let source_card: String = record.get("source_card_id")?;
                let source_model: String = record.get("source_model_id")?;
                if source_card != card_id {
                    return Err(EmbeddingError::Invalid(format!(
                        "向量 {embedding_id} 属于 {source_card}，范围 {selector} 引用了 {card_id}"
                    )));
                }
                if source_model == model.model_id {
                    let vector_sha256: String = record.get("source_vector_sha256")?;
                    let bytes = record.get_ref("source_vector")?.as_blob().map_err(|_| {
                        EmbeddingError::Invalid(format!("向量 {embedding_id} 的数据类型无效"))
                    })?;
                    verify_vector(bytes, row_bytes, embedding_id, &vector_sha256)?;
                    result.matrix.extend_from_slice(bytes);
                    Some(SourceVector {
                        embedding_id,
                        input_sha256: record.get("source_input_sha256")?,
                        vector_sha256,
                        phase1_row: record.get("source_phase1_row")?,
                    })
                } else {
                    None
                }
            }
            None => None,
        };

        if source.is_none() {
            result.matrix.extend_from_slice(&missing);
        }
        result.present.push(u8::from(source.is_some()));
        result.rows.push(Row { card_id, source });
    }

    Ok(result)
}

const CATALOG_ROWS: &str =
    "SELECT c.card_id, c.game_id AS card_game_id, e.embedding_id AS source_id,
            e.card_id AS source_card_id, e.model_id AS source_model_id,
            e.input_sha256 AS source_input_sha256, e.vector_sha256 AS source_vector_sha256,
            e.phase1_row AS source_phase1_row, e.vector AS source_vector
     FROM cards AS c
     LEFT JOIN card_embeddings AS e
       ON e.card_id = c.card_id AND e.model_id = ?2 AND e.phase1_row IS NOT NULL
     WHERE c.game_id = ?1
     ORDER BY c.card_id COLLATE BINARY";

const SNAPSHOT_ROWS: &str =
    "SELECT sc.card_id, c.game_id AS card_game_id, e.embedding_id AS source_id,
            sc.embedding_id AS snapshot_embedding_id, sc.vector_row AS snapshot_vector_row,
            e.card_id AS source_card_id, e.model_id AS source_model_id,
            e.input_sha256 AS source_input_sha256, e.vector_sha256 AS source_vector_sha256,
            e.phase1_row AS source_phase1_row, e.vector AS source_vector
     FROM snapshot_cards AS sc
     JOIN rule_snapshots AS s USING (snapshot_id)
     LEFT JOIN cards AS c ON c.card_id = sc.card_id
     LEFT JOIN card_embeddings AS e ON e.embedding_id = sc.embedding_id
     WHERE s.game_id = ?1 AND s.snapshot_id = ?2
     ORDER BY sc.card_id COLLATE BINARY";

fn verify_vector(
    bytes: &[u8],
    expected_len: usize,
    embedding_id: i64,
    expected_sha256: &str,
) -> Result<(), EmbeddingError> {
    if bytes.len() != expected_len {
        return Err(EmbeddingError::Invalid(format!(
            "向量 {embedding_id} 预期 {expected_len} 字节，实际 {} 字节",
            bytes.len()
        )));
    }
    let actual = format!("{:x}", Sha256::digest(bytes));
    if !actual.eq_ignore_ascii_case(expected_sha256) {
        return Err(EmbeddingError::Invalid(format!(
            "向量 {embedding_id} 的 SHA-256 不符（预期 {expected_sha256}，实际 {actual}）"
        )));
    }
    Ok(())
}
