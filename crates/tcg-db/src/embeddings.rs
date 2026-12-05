//! 迁移旧目录的语义向量并提供卡定义下标映射。

mod artifact;
mod legacy_vectors;

use std::{
    collections::HashSet,
    fs, io,
    path::{Path, PathBuf},
};

use serde::Serialize;
use tcg_pack::CardDefId;
use thiserror::Error;

use crate::legacy::{LegacyError, open_legacy_read_only};

use self::{
    artifact::{publish_bytes, write_tensors},
    legacy_vectors::{Model, Row, Scope, load_models, load_scope, load_scopes},
};

#[derive(Debug, Error)]
pub enum EmbeddingError {
    #[error(transparent)]
    Legacy(#[from] LegacyError),
    #[error("读取源向量失败: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("向量文件操作失败: {0}")]
    Io(#[from] io::Error),
    #[error("向量清单编码失败: {0}")]
    Json(#[from] serde_json::Error),
    #[error("SafeTensors 打包失败: {0}")]
    Tensor(#[from] safetensors::SafeTensorError),
    #[error("向量文件已存在且内容不同: {0}")]
    Conflict(PathBuf),
    #[error("源向量数据无效: {0}")]
    Invalid(String),
}

#[derive(Debug, Default, Eq, PartialEq)]
pub struct EmbeddingStats {
    /// 源数据库中唯一的向量记录数。
    pub source_vectors: usize,
    /// 各目录或快照矩阵中的有效行，包含跨快照复用的向量。
    pub aligned_vectors: usize,
    /// 目录中存在卡牌但源数据缺少对应向量的行数。
    pub missing_vectors: usize,
    pub scopes: usize,
}

/// 将旧库中的 FP16 向量写成按游戏、模型、目录基线或快照分组的文件。
pub fn migrate_embeddings(
    source: &Path,
    destination: &Path,
) -> Result<EmbeddingStats, EmbeddingError> {
    let mut connection = open_legacy_read_only(source)?;
    let tx = connection.transaction()?;
    let expected: i64 =
        tx.query_row("SELECT count(*) FROM card_embeddings", [], |row| row.get(0))?;
    let expected = usize::try_from(expected)
        .map_err(|_| EmbeddingError::Invalid("源向量行数超出支持范围".into()))?;
    let mut seen = HashSet::with_capacity(expected);
    let mut stats = EmbeddingStats::default();
    fs::create_dir_all(destination)?;

    for model in load_models(&tx)? {
        for scope in load_scopes(&tx, &model)? {
            let vectors = load_scope(&tx, &scope, &model)?;
            let rows = vectors
                .rows
                .iter()
                .enumerate()
                .map(|(index, row)| {
                    let index = u32::try_from(index).map_err(|_| {
                        EmbeddingError::Invalid("卡池行数超出 CardDefId 范围".into())
                    })?;
                    let id = CardDefId(index);
                    Ok(AlignedRow {
                        card_def_id: id.0,
                        data: row,
                    })
                })
                .collect::<Result<Vec<_>, EmbeddingError>>()?;
            let mut aligned_count = 0;
            for source in rows.iter().filter_map(|row| row.data.source.as_ref()) {
                seen.insert(source.embedding_id);
                aligned_count += 1;
            }

            let stem = artifact_stem(&scope, &model)?;
            let matrix_filename = format!("{stem}.safetensors");
            let matrix_sha256 = write_tensors(
                &destination.join(&matrix_filename),
                model.dimensions,
                rows.len(),
                &vectors.matrix,
                &vectors.present,
            )?;
            let manifest = Manifest {
                format_version: 1,
                scope: &scope,
                model: &model,
                matrix_filename: &matrix_filename,
                matrix_sha256: &matrix_sha256,
                rows,
            };
            let bytes = serde_json::to_vec(&manifest)?;
            publish_bytes(&destination.join(format!("{stem}.json")), &bytes)?;

            stats.aligned_vectors += aligned_count;
            stats.missing_vectors += vectors.rows.len() - aligned_count;
            stats.scopes += 1;
        }
    }

    if seen.len() != expected {
        return Err(EmbeddingError::Invalid(format!(
            "只覆盖了 {} / {expected} 条源向量",
            seen.len()
        )));
    }
    stats.source_vectors = seen.len();
    tx.commit()?;
    Ok(stats)
}

#[derive(Serialize)]
struct Manifest<'a> {
    format_version: u32,
    scope: &'a Scope,
    model: &'a Model,
    matrix_filename: &'a str,
    matrix_sha256: &'a str,
    rows: Vec<AlignedRow<'a>>,
}

#[derive(Serialize)]
struct AlignedRow<'a> {
    card_def_id: u32,
    #[serde(flatten)]
    data: &'a Row,
}

fn artifact_stem(scope: &Scope, model: &Model) -> Result<String, EmbeddingError> {
    let snapshot = scope.snapshot_id.as_deref().unwrap_or("legacy-catalog");
    for value in [scope.game_id.as_str(), model.model_id.as_str(), snapshot] {
        if value.is_empty()
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        {
            return Err(EmbeddingError::Invalid(format!(
                "游戏、模型或快照标识不能用于文件名: {value:?}"
            )));
        }
    }
    Ok(format!("{}_{}_{snapshot}", scope.game_id, model.model_id))
}
