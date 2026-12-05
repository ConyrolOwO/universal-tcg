use std::{io, path::Path};

use rusqlite::{Connection, OpenFlags, backup::Backup};
use tempfile::NamedTempFile;
use thiserror::Error;

const SCHEMA: &str = include_str!("../schema/catalog.sql");
const APPLICATION_ID: i32 = 0x5443_4732;
const SCHEMA_VERSION: i32 = 2;

#[derive(Debug, Error)]
pub enum CatalogError {
    #[error("目录库文件操作失败: {0}")]
    Io(#[from] io::Error),
    #[error("目录库 SQLite 操作失败: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("目录库格式不兼容: application_id={application_id:#x}, user_version={user_version}")]
    Incompatible {
        application_id: i32,
        user_version: i32,
    },
}

/// 创建 V2 目录库。目标已存在时保留现有文件。
pub fn create_catalog(path: &Path) -> Result<(), CatalogError> {
    let (database, staged) = stage_catalog(path)?;
    publish_catalog(database, staged, path)
}

pub(super) fn stage_catalog(path: &Path) -> Result<(Connection, NamedTempFile), CatalogError> {
    let (mut database, staged) = staging_connection(path)?;
    database.pragma_update(None, "page_size", 16384)?;

    let tx = database.transaction()?;
    tx.execute_batch(SCHEMA)?;
    tx.pragma_update(None, "application_id", APPLICATION_ID)?;
    tx.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    tx.commit()?;
    Ok((database, staged))
}

pub(super) fn clone_catalog(
    source: &Path,
    destination: &Path,
) -> Result<(Connection, NamedTempFile), CatalogError> {
    if destination.try_exists()? {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            destination.display().to_string(),
        )
        .into());
    }
    let source = open_catalog_read_only(source)?;
    let (mut staged, file) = staging_connection(destination)?;
    {
        let backup = Backup::new(&source, &mut staged)?;
        backup.run_to_completion(128, std::time::Duration::from_millis(10), None)?;
    }
    Ok((staged, file))
}

fn staging_connection(path: &Path) -> Result<(Connection, NamedTempFile), CatalogError> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let staged = NamedTempFile::new_in(parent)?;
    let database = Connection::open_with_flags(
        staged.path(),
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_URI,
    )?;
    database.pragma_update(None, "foreign_keys", true)?;
    Ok((database, staged))
}

pub(super) fn publish_catalog(
    database: Connection,
    staged: NamedTempFile,
    path: &Path,
) -> Result<(), CatalogError> {
    database.close().map_err(|(_, error)| error)?;

    staged.as_file().sync_all()?;
    staged
        .persist_noclobber(path)
        .map_err(|error| error.error)?;
    Ok(())
}

/// 以 SQLite 只读模式打开 V2 目录库，并验证所支持的格式版本。
pub fn open_catalog_read_only(path: &Path) -> Result<Connection, CatalogError> {
    let database = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let application_id = database.pragma_query_value(None, "application_id", |row| row.get(0))?;
    let user_version = database.pragma_query_value(None, "user_version", |row| row.get(0))?;
    if application_id != APPLICATION_ID || user_version != SCHEMA_VERSION {
        return Err(CatalogError::Incompatible {
            application_id,
            user_version,
        });
    }
    Ok(database)
}
