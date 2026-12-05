//! 迁出按内容寻址的规则原件并校验读取。

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use rusqlite::MAIN_DB;
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;
use thiserror::Error;

use crate::legacy::{LegacyError, open_legacy_read_only};

/// 本次迁移校验的原件数量、字节数和写入结果。
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RuleBlobStats {
    pub documents: u64,
    pub bytes: u64,
    pub written: u64,
    pub reused: u64,
}

#[derive(Debug, Error)]
pub enum RuleBlobError {
    #[error(transparent)]
    Legacy(#[from] LegacyError),
    #[error("无法读取 V1 规则原件：{0}")]
    Database(#[from] rusqlite::Error),
    #[error("无效的小写 SHA-256 摘要：{0:?}")]
    InvalidDigest(String),
    #[error("规则原件 {sha256} 的字节数无效：{byte_count}")]
    InvalidByteCount { sha256: String, byte_count: i64 },
    #[error("{operation}失败（{path}）：{source}")]
    Io {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("{path} 上原件 {sha256} 的长度不符，预期 {expected} 字节，读到 {actual} 字节")]
    LengthMismatch {
        path: PathBuf,
        sha256: String,
        expected: u64,
        actual: u64,
    },
    #[error("{path} 上原件的 SHA-256 不符，预期 {expected}，实测 {actual}")]
    HashMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
}

/// 校验 V1 规则原件后按 SHA-256 迁出，复用前复核同名原件。
pub fn migrate_rule_blobs(
    source: &Path,
    destination: &Path,
) -> Result<RuleBlobStats, RuleBlobError> {
    let mut connection = open_legacy_read_only(source)?;
    let transaction = connection.transaction()?;
    let mut stats = RuleBlobStats::default();

    {
        let mut statement = transaction
            .prepare("SELECT rowid, sha256, byte_count FROM rule_document_blobs ORDER BY sha256")?;
        let rows = statement.query_map([], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })?;

        for row in rows {
            let (row_id, digest, byte_count) = row?;
            let byte_count =
                u64::try_from(byte_count).map_err(|_| RuleBlobError::InvalidByteCount {
                    sha256: digest.clone(),
                    byte_count,
                })?;
            let document = Document::new(&digest, byte_count)?;
            let blob =
                transaction.blob_open(MAIN_DB, "rule_document_blobs", "content", row_id, true)?;
            document.verify_length(source, blob.len() as u64)?;

            if document.migrate(blob, source, destination)? {
                stats.written += 1;
            } else {
                stats.reused += 1;
            }
            stats.documents += 1;
            stats.bytes += byte_count;
        }
    }

    transaction.commit()?;
    Ok(stats)
}

/// 按 SHA-256 读取单份规则原件，校验长度和摘要后返回。
pub fn read_rule_blob(
    root: &Path,
    sha256: &str,
    expected_bytes: u64,
) -> Result<Vec<u8>, RuleBlobError> {
    let document = Document::new(sha256, expected_bytes)?;
    let path = document.directory(root).join(sha256);
    let input = File::open(&path).map_err(|error| io_error("打开原件", &path, error))?;
    let mut result = Vec::new();
    document.verify_copy(input, &path, &mut result, &path)?;
    Ok(result)
}

struct Document<'a> {
    digest: &'a str,
    byte_count: u64,
}

impl<'a> Document<'a> {
    fn new(digest: &'a str, byte_count: u64) -> Result<Self, RuleBlobError> {
        if digest.len() != 64
            || !digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return Err(RuleBlobError::InvalidDigest(digest.to_owned()));
        }
        Ok(Self { digest, byte_count })
    }

    fn directory(&self, root: &Path) -> PathBuf {
        root.join(&self.digest[..2])
    }

    fn migrate(
        &self,
        blob: impl Read,
        source: &Path,
        destination: &Path,
    ) -> Result<bool, RuleBlobError> {
        let directory = self.directory(destination);
        let path = directory.join(self.digest);
        match File::open(&path) {
            Ok(existing) => {
                self.verify_copy(existing, &path, io::sink(), &path)?;
                self.verify_copy(blob, source, io::sink(), source)?;
                return Ok(false);
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(io_error("打开原件", &path, error)),
        }

        fs::create_dir_all(&directory)
            .map_err(|error| io_error("建立归档目录", &directory, error))?;
        let mut temporary = NamedTempFile::new_in(&directory)
            .map_err(|error| io_error("建立暂存文件", &directory, error))?;
        let temporary_path = temporary.path().to_owned();
        self.verify_copy(blob, source, &mut temporary, &temporary_path)?;
        temporary
            .as_file()
            .sync_all()
            .map_err(|error| io_error("同步暂存文件", &temporary_path, error))?;

        match temporary.persist_noclobber(&path) {
            Ok(_) => Ok(true),
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
                let existing =
                    File::open(&path).map_err(|error| io_error("打开原件", &path, error))?;
                self.verify_copy(existing, &path, io::sink(), &path)?;
                Ok(false)
            }
            Err(error) => Err(io_error("发布原件", &path, error.error)),
        }
    }

    fn verify_copy(
        &self,
        mut input: impl Read,
        input_path: &Path,
        mut output: impl Write,
        output_path: &Path,
    ) -> Result<(), RuleBlobError> {
        let mut buffer = [0; 64 * 1024];
        let mut hasher = Sha256::new();
        let mut actual = 0;

        loop {
            let count = match input.read(&mut buffer) {
                Ok(0) => break,
                Ok(count) => count,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(io_error("读取原件", input_path, error)),
            };
            actual += count as u64;
            if actual > self.byte_count {
                self.verify_length(input_path, actual)?;
            }
            let chunk = &buffer[..count];
            hasher.update(chunk);
            output
                .write_all(chunk)
                .map_err(|error| io_error("写入原件", output_path, error))?;
        }

        self.verify_length(input_path, actual)?;
        let actual = format!("{:x}", hasher.finalize());
        if actual != self.digest {
            return Err(RuleBlobError::HashMismatch {
                path: input_path.to_owned(),
                expected: self.digest.to_owned(),
                actual,
            });
        }
        Ok(())
    }

    fn verify_length(&self, path: &Path, actual: u64) -> Result<(), RuleBlobError> {
        if actual != self.byte_count {
            return Err(RuleBlobError::LengthMismatch {
                path: path.to_owned(),
                sha256: self.digest.to_owned(),
                expected: self.byte_count,
                actual,
            });
        }
        Ok(())
    }
}

fn io_error(operation: &'static str, path: &Path, source: io::Error) -> RuleBlobError {
    RuleBlobError::Io {
        operation,
        path: path.to_owned(),
        source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::{Connection, params};

    #[test]
    fn publishes_valid_documents_and_reuses_only_verified_files() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("v1.sqlite3");
        let destination = temp.path().join("rule_blobs");
        let content = b"one archived rule document";
        let digest = format!("{:x}", Sha256::digest(content));
        let connection = Connection::open(&source).unwrap();
        connection
            .execute_batch(
                "PRAGMA application_id = 1413695281;
                 PRAGMA user_version = 1;
                 CREATE TABLE rule_document_blobs (
                    sha256 TEXT PRIMARY KEY,
                    media_type TEXT NOT NULL,
                    byte_count INTEGER NOT NULL,
                    content BLOB NOT NULL
                 ) STRICT;",
            )
            .unwrap();
        connection
            .execute(
                "INSERT INTO rule_document_blobs VALUES (?1, 'text/plain', ?2, ?3)",
                params![&digest, content.len() as i64, content.as_slice()],
            )
            .unwrap();
        drop(connection);

        let stats = migrate_rule_blobs(&source, &destination).unwrap();
        assert_eq!((stats.documents, stats.bytes), (1, content.len() as u64));
        assert_eq!((stats.written, stats.reused), (1, 0));
        assert_eq!(
            read_rule_blob(&destination, &digest, content.len() as u64).unwrap(),
            content
        );
        let stats = migrate_rule_blobs(&source, &destination).unwrap();
        assert_eq!((stats.written, stats.reused), (0, 1));

        let corrupted = vec![b'x'; content.len()];
        let path = destination.join(&digest[..2]).join(&digest);
        fs::write(&path, &corrupted).unwrap();
        assert!(matches!(
            read_rule_blob(&destination, &digest, content.len() as u64),
            Err(RuleBlobError::HashMismatch { .. })
        ));
        assert!(matches!(
            migrate_rule_blobs(&source, &destination),
            Err(RuleBlobError::HashMismatch { .. })
        ));
        assert_eq!(fs::read(path).unwrap(), corrupted);
    }

    #[test]
    fn rejects_noncanonical_digests_before_opening_files() {
        let traversal = format!("../{}", "a".repeat(61));
        for invalid in [traversal, "A".repeat(64), "雪".repeat(22)] {
            assert!(matches!(
                read_rule_blob(Path::new("unused"), &invalid, 0),
                Err(RuleBlobError::InvalidDigest(_))
            ));
        }
    }
}
