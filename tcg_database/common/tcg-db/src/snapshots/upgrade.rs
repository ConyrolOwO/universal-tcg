use rusqlite::{Connection, Error, Result, TransactionBehavior, ffi};

const STATUS_V1: &str =
    "legality_status IN ('legal', 'limited_1', 'limited_2', 'banned', 'unreleased', 'unknown')";
const STATUS_V2: &str = "legality_status IN ('legal', 'limited_1', 'limited_2', 'banned', 'unreleased', 'not_legal', 'unknown')";
const ZERO_V1: &str = "legality_status IN ('banned', 'unreleased') AND copy_limit IS 0";
const ZERO_V2: &str =
    "legality_status IN ('banned', 'unreleased', 'not_legal') AND copy_limit IS 0";

// Remove external dependents in dependency order and recreate them in reverse order.
const DEPENDENTS: [(&str, &str); 4] = [
    ("trigger", "effect_release_slots_validate_insert"),
    ("trigger", "effect_release_slots_validate_update"),
    ("view", "v_snapshot_card_context"),
    ("view", "v_effect_release_slot_context"),
];

/// 扩充阶段一候选副本的合法性取值，保留已有快照和发行。
pub(super) fn enable_not_legal(db: &mut Connection) -> Result<()> {
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let schema_sql: String = tx.query_row(
        "SELECT sql FROM main.sqlite_schema WHERE type = 'table' AND name = 'snapshot_cards'",
        [],
        |row| row.get(0),
    )?;
    if schema_sql.contains(STATUS_V2) && schema_sql.contains(ZERO_V2) {
        return tx.commit();
    }
    let definition = schema_sql
        .strip_prefix("CREATE TABLE snapshot_cards (")
        .filter(|sql| sql.matches(STATUS_V1).count() == 1 && sql.matches(ZERO_V1).count() == 1)
        .ok_or_else(|| schema_error("无法识别阶段一的 snapshot_cards 建表语句"))?;
    let replacement = definition
        .replacen(STATUS_V1, STATUS_V2, 1)
        .replacen(ZERO_V1, ZERO_V2, 1);

    let table_objects = {
        let mut stmt = tx.prepare(
            "SELECT sql FROM main.sqlite_schema
             WHERE tbl_name = 'snapshot_cards' AND type IN ('index', 'trigger') AND sql IS NOT NULL
             ORDER BY type, name",
        )?;
        stmt.query_map([], |row| row.get::<_, String>(0))?
            .collect::<Result<Vec<_>>>()?
    };
    let dependents = DEPENDENTS
        .iter()
        .map(|&(kind, name)| {
            tx.query_row(
                "SELECT sql FROM main.sqlite_schema WHERE type = ?1 AND name = ?2",
                [kind, name],
                |row| row.get::<_, String>(0),
            )
        })
        .collect::<Result<Vec<_>>>()?;

    tx.execute_batch(&format!(
        "CREATE TABLE main.snapshot_cards_upgrade ({replacement}"
    ))?;
    tx.execute_batch(
        "INSERT INTO main.snapshot_cards_upgrade (
             snapshot_id, card_id, game_id, gameplay_sha256, editorial_sha256, legality_status,
             copy_limit, legacy_ban_status, legacy_release_status
         )
         SELECT snapshot_id, card_id, game_id, gameplay_sha256, editorial_sha256, legality_status,
                copy_limit, legacy_ban_status, legacy_release_status
         FROM main.snapshot_cards;",
    )?;
    for (kind, name) in DEPENDENTS {
        tx.execute_batch(&format!("DROP {kind} main.{name}"))?;
    }
    tx.execute_batch(
        "DROP TABLE main.snapshot_cards;
         ALTER TABLE main.snapshot_cards_upgrade RENAME TO snapshot_cards;",
    )?;
    for sql in table_objects.iter().chain(dependents.iter().rev()) {
        tx.execute_batch(sql)?;
    }

    let broken_reference = tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM pragma_foreign_key_check('snapshot_cards', 'main'))
         OR EXISTS (
             SELECT 1 FROM main.effect_release_slots r
             WHERE NOT EXISTS (
                 SELECT 1 FROM main.v_effect_release_slot_context s
                 JOIN main.effect_blobs b USING (ir_abi_version, dialect_abi_version)
                 WHERE s.release_id = r.release_id AND s.card_id = r.card_id
                   AND s.gameplay_sha256 = r.gameplay_sha256 AND b.blob_sha256 = r.blob_sha256
             )
         )",
        [],
        |row| row.get::<_, bool>(0),
    )?;
    if broken_reference {
        return Err(schema_error("合法性升级导致快照或牌效发行引用无效"));
    }
    tx.commit()
}

fn schema_error(message: &str) -> Error {
    Error::SqliteFailure(ffi::Error::new(ffi::SQLITE_ERROR), Some(message.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn related_objects(db: &Connection) -> Result<Vec<(String, String)>> {
        db.prepare(
            "SELECT name, sql FROM main.sqlite_schema
             WHERE sql IS NOT NULL AND (tbl_name = 'snapshot_cards' AND type != 'table'
                OR type IN ('trigger', 'view')) ORDER BY name",
        )?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect()
    }

    #[test]
    fn upgrades_stage_one_and_keeps_published_artifact_guards() -> Result<()> {
        let mut db = Connection::open_in_memory()?;
        db.pragma_update(None, "foreign_keys", true)?;
        let stage_one = include_str!("../../schema/catalog.sql")
            .replacen(STATUS_V2, STATUS_V1, 1)
            .replacen(ZERO_V2, ZERO_V1, 1);
        db.execute_batch(&stage_one)?;
        db.execute_batch(
            "INSERT INTO games VALUES ('demo', 'Demo', '{}');
             INSERT INTO cards (
                 card_id, game_id, name, name_key, layout, gameplay_schema_ver, gameplay_payload_json
             ) VALUES ('demo:card', 'demo', 'Test Card', 'test-card', 'single', 'demo.card.v2', '{}');
             INSERT INTO card_gameplay_revisions VALUES (
                 printf('%064x', 1), 'demo:card', 'Test Card', 'test-card', 'single', NULL,
                 'text', 'effect', 'demo.card.v2', '{}', '[]'
             );
             INSERT INTO card_editorial_revisions VALUES (
                 printf('%064x', 2), 'demo:card', '[]', '[]', '{}', 'embedding'
             );
             INSERT INTO rule_snapshots VALUES (
                 'demo:snapshot', 'demo', '2026-12-05', NULL, NULL, NULL, 1, '{}', '{}', '{}'
             );
             INSERT INTO snapshot_cards VALUES (
                 'demo:snapshot', 'demo:card', 'demo', printf('%064x', 1), printf('%064x', 2),
                 'legal', 3, 'not_listed', 'numbered_set_released'
             );
             INSERT INTO effect_blobs VALUES (
                 printf('%064x', 3), 1, 2, 'base_rules', printf('%064x', 4), '{}', X'01'
             );
             INSERT INTO effect_releases VALUES (
                 printf('%064x', 5), 'demo', 'demo:snapshot', 1, 2, 'commit', 'commit',
                 '2026-12-05', NULL, '{}'
             );
             INSERT INTO effect_release_slots VALUES (
                 printf('%064x', 5), 'demo:card', printf('%064x', 1), 'rule', printf('%064x', 3)
             );",
        )?;
        let expected_objects = related_objects(&db)?;
        let classify = "UPDATE snapshot_cards SET legality_status = 'not_legal', copy_limit = ?1";
        assert!(db.execute(classify, [0]).is_err());

        enable_not_legal(&mut db)?;
        assert_eq!(related_objects(&db)?, expected_objects);
        let original = db.query_row(
            "SELECT legality_status, copy_limit, legacy_ban_status, legacy_release_status
             FROM v_snapshot_card_context",
            [],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                ))
            },
        )?;
        assert_eq!(
            original,
            (
                "legal".into(),
                3,
                "not_listed".into(),
                "numbered_set_released".into(),
            )
        );
        assert!(db.execute(classify, [1]).is_err());
        assert_eq!(db.execute(classify, [0])?, 1);
        assert!(db.execute("DELETE FROM snapshot_cards", []).is_err());
        assert!(
            db.execute(
                "UPDATE effect_release_slots SET blob_sha256 = printf('%064x', 8)",
                []
            )
            .is_err()
        );

        enable_not_legal(&mut db)?;
        assert_eq!(related_objects(&db)?, expected_objects);
        let remaining = db.query_row(
            "SELECT count(*) FROM effect_release_slots e
             JOIN v_effect_release_slot_context c USING (release_id, card_id, gameplay_sha256)",
            [],
            |row| row.get::<_, i64>(0),
        )?;
        assert_eq!(remaining, 1);
        Ok(())
    }
}
