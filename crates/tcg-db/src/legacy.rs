use std::path::Path;

use rusqlite::{Connection, OpenFlags};
use thiserror::Error;

const LEGACY_APPLICATION_ID: i32 = 0x5443_4731;
const LEGACY_SCHEMA_VERSION: i32 = 1;

#[derive(Debug, Error)]
pub enum LegacyError {
    #[error("旧目录库 SQLite 读取失败: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("旧目录库格式不兼容: application_id={application_id:#x}, user_version={user_version}")]
    Incompatible {
        application_id: i32,
        user_version: i32,
    },
}

pub fn open_legacy_read_only(path: &Path) -> Result<Connection, LegacyError> {
    let database = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    database.pragma_update(None, "query_only", true)?;
    verify_legacy_version(&database, None)?;
    Ok(database)
}

pub(super) fn verify_legacy_version(
    database: &Connection,
    schema: Option<&str>,
) -> Result<(), LegacyError> {
    let application_id = database.pragma_query_value(schema, "application_id", |row| row.get(0))?;
    let user_version = database.pragma_query_value(schema, "user_version", |row| row.get(0))?;
    if application_id != LEGACY_APPLICATION_ID || user_version != LEGACY_SCHEMA_VERSION {
        return Err(LegacyError::Incompatible {
            application_id,
            user_version,
        });
    }
    Ok(())
}
