//! 从快照和牌效发行读取确定性的运行包构建输入。

use std::io;

use rusqlite::{Connection, Transaction, TransactionBehavior, params, types::Type};

/// 编译新发行时使用的有效快照输入。
#[derive(Debug, Eq, PartialEq)]
pub struct SnapshotInputs {
    pub game_id: String,
    pub snapshot_id: String,
    pub as_of: String,
    pub region: Option<String>,
    pub format_id: Option<String>,
    pub event: Option<String>,
    /// 构筑投影可按指针读取赛制数据。
    pub format_selection_json: String,
    pub cards: Vec<PackCard>,
}

/// 一个已选快照和发行的玩法数据。
#[derive(Debug, Eq, PartialEq)]
pub struct PackInputs {
    pub game_id: String,
    pub snapshot_id: String,
    pub ir_abi_version: u16,
    pub dialect_abi_version: u16,
    pub cards: Vec<PackCard>,
    pub slots: Vec<PackSlot>,
}

/// 快照选定的玩法修订与构筑合法性。
#[derive(Debug, Eq, PartialEq)]
pub struct PackCard {
    pub card_id: String,
    pub gameplay_sha256: String,
    pub name: String,
    pub name_key: String,
    pub layout: String,
    pub rules_text: String,
    pub effect_text: String,
    pub gameplay_schema_ver: String,
    pub gameplay_payload_json: String,
    pub legality_status: String,
    pub copy_limit: Option<u16>,
}

/// 一个已发布槽位的内容寻址字节码。
#[derive(Debug, Eq, PartialEq)]
pub struct PackSlot {
    pub card_id: String,
    pub slot: String,
    pub gameplay_sha256: String,
    pub blob_sha256: String,
    pub bytecode: Vec<u8>,
}

/// 在同一读事务中取得快照身份和按二进制卡号排序的生效玩法修订。
pub fn read_snapshot_inputs(
    db: &Connection,
    snapshot_id: &str,
) -> rusqlite::Result<SnapshotInputs> {
    let transaction = db
        .is_autocommit()
        .then(|| Transaction::new_unchecked(db, TransactionBehavior::Deferred))
        .transpose()?;
    let db = transaction.as_deref().unwrap_or(db);
    let mut inputs = db.query_row(
        "SELECT game_id, snapshot_id, as_of, region, format_id, event, format_selection_json
         FROM rule_snapshots WHERE snapshot_id = ?1",
        [snapshot_id],
        |row| {
            Ok(SnapshotInputs {
                game_id: row.get(0)?,
                snapshot_id: row.get(1)?,
                as_of: row.get(2)?,
                region: row.get(3)?,
                format_id: row.get(4)?,
                event: row.get(5)?,
                format_selection_json: row.get(6)?,
                cards: Vec::new(),
            })
        },
    )?;
    inputs.cards = read_cards(db, &inputs.snapshot_id, &inputs.game_id)?;
    if let Some(transaction) = transaction {
        transaction.commit()?;
    }
    Ok(inputs)
}

/// 以固定顺序读取指定快照和发行中的玩法输入，并校验槽位绑定。
pub fn read_pack_inputs(
    db: &Connection,
    snapshot_id: &str,
    release_id: &str,
) -> rusqlite::Result<PackInputs> {
    let transaction = db
        .is_autocommit()
        .then(|| Transaction::new_unchecked(db, TransactionBehavior::Deferred))
        .transpose()?;
    let db = transaction.as_deref().unwrap_or(db);
    let (game_id, ir_abi_version, dialect_abi_version): (String, u16, u16) = db.query_row(
        "SELECT s.game_id, r.ir_abi_version, r.dialect_abi_version
         FROM rule_snapshots AS s
         JOIN effect_releases AS r USING (snapshot_id, game_id)
         WHERE s.snapshot_id = ?1 AND r.release_id = ?2",
        params![snapshot_id, release_id],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;

    let cards = read_cards(db, snapshot_id, &game_id)?;
    let slots = read_slots(
        db,
        snapshot_id,
        release_id,
        &game_id,
        (ir_abi_version, dialect_abi_version),
    )?;

    if let Some(transaction) = transaction {
        transaction.commit()?;
    }
    Ok(PackInputs {
        game_id,
        snapshot_id: snapshot_id.into(),
        ir_abi_version,
        dialect_abi_version,
        cards,
        slots,
    })
}

fn read_cards(
    db: &Connection,
    snapshot_id: &str,
    game_id: &str,
) -> rusqlite::Result<Vec<PackCard>> {
    let mut statement = db.prepare(
        "SELECT s.card_id, s.gameplay_sha256, r.name, r.layout, r.rules_text, r.effect_text,
                r.gameplay_schema_ver, r.gameplay_payload_json, s.legality_status, s.copy_limit,
                r.name_key
         FROM snapshot_cards AS s
         LEFT JOIN card_gameplay_revisions AS r USING (gameplay_sha256, card_id)
         WHERE s.snapshot_id = ?1 AND s.game_id = ?2
         ORDER BY s.card_id COLLATE BINARY",
    )?;
    statement
        .query_map(params![snapshot_id, game_id], |row| {
            Ok(PackCard {
                card_id: row.get(0)?,
                gameplay_sha256: row.get(1)?,
                name: row.get(2)?,
                name_key: row.get(10)?,
                layout: row.get(3)?,
                rules_text: row.get(4)?,
                effect_text: row.get(5)?,
                gameplay_schema_ver: row.get(6)?,
                gameplay_payload_json: row.get(7)?,
                legality_status: row.get(8)?,
                copy_limit: row.get(9)?,
            })
        })?
        .collect()
}

fn read_slots(
    db: &Connection,
    snapshot_id: &str,
    release_id: &str,
    game_id: &str,
    abi: (u16, u16),
) -> rusqlite::Result<Vec<PackSlot>> {
    let mut statement = db.prepare(
        "SELECT e.card_id, e.slot, e.gameplay_sha256, e.blob_sha256, b.bytecode_blob,
                s.gameplay_sha256, b.ir_abi_version, b.dialect_abi_version
         FROM effect_release_slots AS e
         LEFT JOIN snapshot_cards AS s
           ON s.snapshot_id = ?1 AND s.game_id = ?2 AND s.card_id = e.card_id
         LEFT JOIN effect_blobs AS b USING (blob_sha256)
         WHERE e.release_id = ?3
         ORDER BY e.card_id COLLATE BINARY, e.slot COLLATE BINARY",
    )?;
    statement
        .query_map(params![snapshot_id, game_id, release_id], |row| {
            let card_id: String = row.get(0)?;
            let slot: String = row.get(1)?;
            let gameplay_sha256: String = row.get(2)?;
            let selected_gameplay: Option<String> = row.get(5)?;
            let blob_abi: (Option<u16>, Option<u16>) = (row.get(6)?, row.get(7)?);
            if selected_gameplay.as_deref() != Some(gameplay_sha256.as_str())
                || blob_abi != (Some(abi.0), Some(abi.1))
            {
                return Err(rusqlite::Error::FromSqlConversionFailure(
                    5,
                    Type::Text,
                    Box::new(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("发行 {release_id} 的卡牌 {card_id} 槽位 {slot} 与快照玩法修订或 ABI 不一致"),
                    )),
                ));
            }
            Ok(PackSlot {
                card_id,
                slot,
                gameplay_sha256,
                blob_sha256: row.get(3)?,
                bytecode: row.get(4)?,
            })
        })?
        .collect()
}
