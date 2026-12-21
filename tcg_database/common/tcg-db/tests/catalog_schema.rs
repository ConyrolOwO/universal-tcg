use std::fs;

use rusqlite::{Connection, ErrorCode, MAIN_DB};
use tcg_db::catalog::{CatalogError, create_catalog, open_catalog_read_only};
use tempfile::tempdir;

#[test]
fn creates_a_strict_catalog_for_read_only_clients() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("catalog.sqlite3");
    create_catalog(&path).unwrap();
    let catalog = open_catalog_read_only(&path).unwrap();

    assert!(catalog.is_readonly(MAIN_DB).unwrap());
    let integrity: String = catalog
        .query_row("PRAGMA integrity_check", [], |row| row.get(0))
        .unwrap();
    assert_eq!(integrity, "ok");
    let foreign_key_violations: i64 = catalog
        .query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(foreign_key_violations, 0);

    let tables = catalog
        .prepare(
            "SELECT name, strict FROM pragma_table_list
             WHERE schema = 'main' AND type = 'table' AND name NOT LIKE 'sqlite_%'",
        )
        .unwrap()
        .query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, bool>(1)?))
        })
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert!(tables.iter().all(|(_, strict)| *strict));
    for required in [
        "card_faces",
        "card_gameplay_revisions",
        "card_editorial_revisions",
        "rule_snapshots",
        "snapshot_cards",
        "rule_snapshot_sources",
        "effect_blobs",
        "effect_releases",
        "effect_release_slots",
        "reference_decks",
        "reference_deck_entries",
    ] {
        assert!(
            tables.iter().any(|(name, _)| name == required),
            "{required}"
        );
    }
    for external_or_legacy in [
        "rule_document_blobs",
        "card_embeddings",
        "effect_programs",
        "effect_program_releases",
    ] {
        assert!(
            tables.iter().all(|(name, _)| name != external_or_legacy),
            "{external_or_legacy}"
        );
    }
    let legacy_columns: i64 = catalog
        .query_row(
            "SELECT
               (SELECT count(*) FROM pragma_table_info('cards')
                WHERE name IN ('energy', 'power', 'might', 'might_bonus'))
             + (SELECT count(*) FROM pragma_table_info('games') WHERE name = 'data_kind')",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(legacy_columns, 0);
}

#[test]
fn refuses_to_replace_an_existing_file() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("existing.sqlite3");
    fs::write(&path, b"existing content").unwrap();

    let error = create_catalog(&path).unwrap_err();
    assert!(
        matches!(error, CatalogError::Io(ref source) if source.kind() == std::io::ErrorKind::AlreadyExists),
        "{error}"
    );
    assert_eq!(fs::read(path).unwrap(), b"existing content");
}

#[test]
fn rejects_a_database_from_another_application() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("foreign.sqlite3");
    let foreign = Connection::open(&path).unwrap();
    foreign
        .pragma_update(None, "application_id", 0x5443_4731)
        .unwrap();
    foreign.pragma_update(None, "user_version", 1).unwrap();
    drop(foreign);

    assert!(matches!(
        open_catalog_read_only(&path),
        Err(CatalogError::Incompatible {
            application_id: 0x5443_4731,
            user_version: 1,
        })
    ));
}

#[test]
fn effect_slots_bind_the_snapshot_gameplay_and_blob_abi() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("catalog.sqlite3");
    create_catalog(&path).unwrap();
    let catalog = Connection::open(&path).unwrap();
    catalog.pragma_update(None, "foreign_keys", true).unwrap();
    catalog
        .execute_batch(
            "INSERT INTO games VALUES ('example', 'Example', '{}');
             INSERT INTO cards
               (card_id, game_id, name, name_key, layout, gameplay_schema_ver,
                gameplay_payload_json)
             VALUES ('example:card', 'example', 'Card', 'card', 'normal',
                     'example.card.v2', '{}');
             INSERT INTO card_gameplay_revisions
             VALUES (printf('%064x', 1), 'example:card', 'Card', 'card', 'normal', 'en',
                     'original', '', 'example.card.v2', '{}', '[]'),
                    (printf('%064x', 2), 'example:card', 'Card', 'card', 'normal', 'en',
                     'different', '', 'example.card.v2', '{}', '[]');
             INSERT INTO card_editorial_revisions
             VALUES (printf('%064x', 3), 'example:card', '[]', '[]', '{}', '');
             INSERT INTO rule_snapshots
             VALUES ('test-snapshot', 'example', '2026-01-01', NULL, 'test', NULL,
                     1, '{}', '{}', '{}');
             INSERT INTO snapshot_cards
               (snapshot_id, card_id, game_id, gameplay_sha256, editorial_sha256, legality_status)
             VALUES ('test-snapshot', 'example:card', 'example',
                     printf('%064x', 1), printf('%064x', 3), 'legal');
             INSERT INTO effect_blobs
             VALUES (printf('%064x', 4), 1, 1, 'base_rules', printf('%064x', 7), '{}', X''),
                    (printf('%064x', 5), 1, 2, 'base_rules', printf('%064x', 7), '{}', X'');
             INSERT INTO effect_releases
             VALUES (printf('%064x', 6), 'example', 'test-snapshot', 1, 1, 'compiler',
                     'ruleset', '2026-01-01', NULL, '{}');",
        )
        .unwrap();

    for (gameplay, blob) in [(2, 4), (1, 5)] {
        let error = catalog
            .execute(
                "INSERT INTO effect_release_slots
                 VALUES (printf('%064x', 6), 'example:card', printf('%064x', ?1),
                         'base', printf('%064x', ?2))",
                (gameplay, blob),
            )
            .unwrap_err();
        assert_eq!(
            error.sqlite_error_code(),
            Some(ErrorCode::ConstraintViolation)
        );
    }
    catalog
        .execute(
            "INSERT INTO effect_release_slots
             VALUES (printf('%064x', 6), 'example:card', printf('%064x', 1),
                     'base', printf('%064x', 4))",
            [],
        )
        .unwrap();

    let error = catalog
        .execute(
            "UPDATE snapshot_cards SET gameplay_sha256 = printf('%064x', 2)
             WHERE snapshot_id = 'test-snapshot'",
            [],
        )
        .unwrap_err();
    assert_eq!(
        error.sqlite_error_code(),
        Some(ErrorCode::ConstraintViolation)
    );
}
