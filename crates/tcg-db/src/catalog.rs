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
    verify_catalog_version(&database)?;
    Ok(database)
}

/// 发行时只允许写入已存在且已通过只读身份检查的 V2 目录库。
pub(crate) fn open_catalog_read_write(path: &Path) -> Result<Connection, CatalogError> {
    let validated = open_catalog_read_only(path)?;
    let database = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
    verify_catalog_version(&database)?;
    if database.is_readonly("main")? {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("目录库不可写：{}", path.display()),
        )
        .into());
    }
    database.pragma_update(None, "foreign_keys", true)?;
    drop(validated);
    Ok(database)
}

fn verify_catalog_version(database: &Connection) -> Result<(), CatalogError> {
    let application_id = database.pragma_query_value(None, "application_id", |row| row.get(0))?;
    let user_version = database.pragma_query_value(None, "user_version", |row| row.get(0))?;
    if application_id != APPLICATION_ID || user_version != SCHEMA_VERSION {
        return Err(CatalogError::Incompatible {
            application_id,
            user_version,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn write_open_preserves_incompatible_catalog_and_does_not_create_missing_file() {
        let directory = tempfile::tempdir().unwrap();
        let legacy = directory.path().join("v1.sqlite3");
        let database = Connection::open(&legacy).unwrap();
        database
            .execute_batch("PRAGMA application_id = 1413695281; PRAGMA user_version = 1;")
            .unwrap();
        database.close().unwrap();
        let before = fs::read(&legacy).unwrap();
        assert!(matches!(
            open_catalog_read_write(&legacy),
            Err(CatalogError::Incompatible { .. })
        ));
        assert_eq!(fs::read(&legacy).unwrap(), before);

        let missing = directory.path().join("missing.sqlite3");
        assert!(open_catalog_read_write(&missing).is_err());
        assert!(!missing.exists());
    }

    #[test]
    fn write_open_enables_foreign_keys_on_existing_v2_catalog() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("v2.sqlite3");
        create_catalog(&path).unwrap();
        let database = open_catalog_read_write(&path).unwrap();
        assert!(!database.is_readonly("main").unwrap());
        assert!(
            database
                .pragma_query_value(None, "foreign_keys", |row| row.get::<_, bool>(0))
                .unwrap()
        );
    }
}
