//! Regression fixture for the editorial/play boundary. The production pack ABI belongs to stage 3.

use std::{collections::BTreeSet, fs, path::Path};

use rkyv::{Archive, Deserialize, Serialize, rancor::Error, util::AlignedVec};
use rusqlite::{Connection, params};
use sha2::{Digest, Sha256};
use tcg_db::{
    catalog::create_catalog,
    pack_inputs::read_pack_inputs,
    revisions::{EditorialContent, GameplayContent, gameplay_fingerprint, revise_editorial},
};

const CARD: &str = "example:card";
const SNAPSHOT: &str = "fixture-snapshot";
const BYTECODE: &[u8] = &[2, 7, 0, 4];
const FIXTURE_MAGIC: [u8; 8] = *b"TCGFXT23";
const FIXTURE_VERSION: u16 = 1;

#[derive(Archive, Serialize, Deserialize, Debug, Eq, PartialEq)]
struct FixtureHeader {
    magic: [u8; 8],
    format_version: u16,
    game_id: String,
    snapshot_id: String,
    ir_abi_version: u16,
    dialect_abi_version: u16,
}

#[derive(Archive, Serialize, Deserialize, Debug, Eq, PartialEq)]
struct FixtureCard {
    card_id: String,
    gameplay_sha256: String,
    name: String,
    layout: String,
    rules_text: String,
    effect_text: String,
    gameplay_schema_ver: String,
    rank: u16,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct FixtureGameplay {
    rank: u16,
}

#[derive(Archive, Serialize, Deserialize, Debug, Eq, PartialEq)]
struct FixtureLegality {
    card_id: String,
    status: String,
    copy_limit: Option<u16>,
}

#[derive(Archive, Serialize, Deserialize, Debug, Eq, PartialEq)]
struct FixtureSlot {
    card_id: String,
    slot: String,
    gameplay_sha256: String,
    blob_sha256: String,
    bytecode_offset: u32,
    bytecode_len: u32,
}

#[derive(Archive, Serialize, Deserialize, Debug, Eq, PartialEq)]
struct FixturePack {
    header: FixtureHeader,
    cards: Vec<FixtureCard>,
    legality: Vec<FixtureLegality>,
    slots: Vec<FixtureSlot>,
    bytecode_pool: Vec<u8>,
    strings: Vec<String>,
}

struct FixtureArtifact {
    bytes: Vec<u8>,
    sha256: String,
    decoded: FixturePack,
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn seed_catalog(path: &Path, payload: &str, editorial: &EditorialContent) -> (Connection, String) {
    create_catalog(path).unwrap();
    let db = Connection::open(path).unwrap();
    db.pragma_update(None, "foreign_keys", true).unwrap();
    db.execute("INSERT INTO games VALUES ('example', 'Example', '{}')", [])
        .unwrap();
    db.execute(
        "INSERT INTO cards (
             card_id, game_id, name, name_key, layout, gameplay_schema_ver, gameplay_payload_json
         ) VALUES (?1, 'example', 'Reference', 'reference', 'single', 'example.card.v2', ?2)",
        (CARD, payload),
    )
    .unwrap();
    let gameplay = gameplay_fingerprint(&GameplayContent {
        name: "Reference",
        name_key: "reference",
        layout: "single",
        language: Some("en"),
        rules_text: "Fixture rules",
        effect_text: "Fixture effect",
        schema: "example.card.v2",
        payload: &serde_json::from_str(payload).unwrap(),
    })
    .unwrap();
    db.execute(
        "INSERT INTO card_gameplay_revisions (
             gameplay_sha256, card_id, name, name_key, layout, rules_language, rules_text,
             effect_text, gameplay_schema_ver, gameplay_payload_json, applied_errata_json
         ) VALUES (?1, ?2, 'Reference', 'reference', 'single', 'en', 'Fixture rules',
                   'Fixture effect', 'example.card.v2', ?3, '[]')",
        (&gameplay, CARD, payload),
    )
    .unwrap();
    let editorial_sha256 = editorial.editorial_sha256().unwrap();
    db.execute(
        "INSERT INTO card_editorial_revisions VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            editorial_sha256,
            CARD,
            editorial.rulings_json,
            editorial.pending_errata_json,
            editorial.effect_analysis_json,
            editorial.embedding_text,
        ],
    )
    .unwrap();
    db.execute(
        "INSERT INTO rule_snapshots VALUES (
             ?1, 'example', '2026-01-01', 'global', 'test', NULL, 1, '{}', '{}', '{}'
         )",
        [SNAPSHOT],
    )
    .unwrap();
    db.execute(
        "INSERT INTO snapshot_cards (
             snapshot_id, card_id, game_id, gameplay_sha256, editorial_sha256, legality_status, copy_limit
         ) VALUES (?1, ?2, 'example', ?3, ?4, 'limited_2', 2)",
        (SNAPSHOT, CARD, &gameplay, &editorial_sha256),
    )
    .unwrap();
    (db, gameplay)
}

fn seed_release(db: &Connection, release: &str, gameplay: &str, blob: &str) {
    db.execute(
        "INSERT INTO effect_blobs VALUES (?1, 2, 3, 'executable', ?2, '{}', ?3)",
        (blob, sha256(b"fixture IR"), BYTECODE),
    )
    .unwrap();
    db.execute(
        "INSERT INTO effect_releases VALUES (
             ?1, 'example', ?2, 2, 3, 'compiler-fixture', 'ruleset-fixture', '2026-01-01', NULL, '{}'
         )",
        (release, SNAPSHOT),
    )
    .unwrap();
    db.execute(
        "INSERT INTO effect_release_slots VALUES (?1, ?2, ?3, 'rule', ?4)",
        (release, CARD, gameplay, blob),
    )
    .unwrap();
}

fn build_fixture_pack(db: &Connection, release: &str, path: &Path) -> FixtureArtifact {
    let inputs = read_pack_inputs(db, SNAPSHOT, release).unwrap();
    let header = FixtureHeader {
        magic: FIXTURE_MAGIC,
        format_version: FIXTURE_VERSION,
        game_id: inputs.game_id,
        snapshot_id: inputs.snapshot_id,
        ir_abi_version: inputs.ir_abi_version,
        dialect_abi_version: inputs.dialect_abi_version,
    };
    let mut cards = Vec::new();
    let mut legality = Vec::new();
    let mut strings = BTreeSet::new();
    for card in inputs.cards {
        let FixtureGameplay { rank } = serde_json::from_str(&card.gameplay_payload_json).unwrap();
        strings.insert(card.name.clone());
        legality.push(FixtureLegality {
            card_id: card.card_id.clone(),
            status: card.legality_status,
            copy_limit: card.copy_limit,
        });
        cards.push(FixtureCard {
            card_id: card.card_id,
            gameplay_sha256: card.gameplay_sha256,
            name: card.name,
            layout: card.layout,
            rules_text: card.rules_text,
            effect_text: card.effect_text,
            gameplay_schema_ver: card.gameplay_schema_ver,
            rank,
        });
    }
    let mut slots = Vec::new();
    let mut bytecode_pool = Vec::new();
    for slot in inputs.slots {
        strings.insert(slot.slot.clone());
        slots.push(FixtureSlot {
            card_id: slot.card_id,
            slot: slot.slot,
            gameplay_sha256: slot.gameplay_sha256,
            blob_sha256: slot.blob_sha256,
            bytecode_offset: u32::try_from(bytecode_pool.len()).unwrap(),
            bytecode_len: u32::try_from(slot.bytecode.len()).unwrap(),
        });
        bytecode_pool.extend(slot.bytecode);
    }
    let fixture = FixturePack {
        header,
        cards,
        legality,
        slots,
        bytecode_pool,
        strings: strings.into_iter().collect(),
    };
    fs::write(path, rkyv::to_bytes::<Error>(&fixture).unwrap()).unwrap();
    let bytes = fs::read(path).unwrap();
    let mut aligned = AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let decoded = rkyv::from_bytes::<FixturePack, Error>(&aligned).unwrap();
    assert_eq!(decoded, fixture);
    FixtureArtifact {
        sha256: sha256(&bytes),
        bytes,
        decoded,
    }
}

fn assert_current_release(db: &Connection, release: &str, gameplay: &str, blob: &str, pack: &str) {
    let invalid_refs: i64 = db
        .query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(invalid_refs, 0);
    let row = db.query_row(
        "SELECT sc.gameplay_sha256, sl.gameplay_sha256, sl.blob_sha256, b.bytecode_blob, r.pack_sha256
         FROM effect_releases r JOIN effect_release_slots sl USING (release_id)
         JOIN snapshot_cards sc USING (snapshot_id, card_id) JOIN effect_blobs b USING (blob_sha256)
         WHERE r.release_id=?1 AND sc.snapshot_id=?2 AND sc.card_id=?3 AND sl.slot='rule'",
        (release, SNAPSHOT, CARD),
        |row| Ok((
            row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?,
            row.get::<_, Vec<u8>>(3)?, row.get::<_, String>(4)?,
        )),
    ).unwrap();
    assert_eq!(
        (
            row.0.as_str(),
            row.1.as_str(),
            row.2.as_str(),
            row.3.as_slice(),
            row.4.as_str()
        ),
        (gameplay, gameplay, blob, BYTECODE, pack)
    );
}

fn assert_editorial(db: &Connection, expected_hash: &str, expected: &EditorialContent) {
    let content = db
        .query_row(
            "SELECT r.rulings_json, r.pending_errata_json, r.effect_analysis_json, r.embedding_text
         FROM snapshot_cards s JOIN card_editorial_revisions r USING (card_id, editorial_sha256)
         WHERE s.snapshot_id=?1 AND s.card_id=?2 AND r.editorial_sha256=?3",
            (SNAPSHOT, CARD, expected_hash),
            |row| {
                Ok(EditorialContent {
                    rulings_json: row.get(0)?,
                    pending_errata_json: row.get(1)?,
                    effect_analysis_json: row.get(2)?,
                    embedding_text: row.get(3)?,
                })
            },
        )
        .unwrap();
    assert_eq!(&content, expected);
}

#[test]
fn editorial_and_vector_revisions_preserve_release_and_tcgpak_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let mut editorial = EditorialContent {
        rulings_json: r#"[{"summary":"Initial FAQ"}]"#.into(),
        pending_errata_json: "[]".into(),
        effect_analysis_json: "{}".into(),
        embedding_text: "Initial embedding input".into(),
    };
    let initial_editorial = editorial.editorial_sha256().unwrap();
    let gameplay_payload = r#"{"rank":1}"#;
    let release = sha256(b"fixture release");
    let blob = sha256(BYTECODE);
    let (db, gameplay) = seed_catalog(
        &temp.path().join("original.sqlite3"),
        gameplay_payload,
        &editorial,
    );
    seed_release(&db, &release, &gameplay, &blob);

    let before = build_fixture_pack(&db, &release, &temp.path().join("before.tcgpak"));
    db.execute(
        "UPDATE effect_releases SET pack_sha256=?1 WHERE release_id=?2",
        (&before.sha256, &release),
    )
    .unwrap();
    assert_editorial(&db, &initial_editorial, &editorial);
    assert_current_release(&db, &release, &gameplay, &blob, &before.sha256);

    editorial.rulings_json = r#"[{"summary":"Clarified FAQ"}]"#.into();
    let faq_revision = revise_editorial(&db, SNAPSHOT, CARD, &editorial).unwrap();
    assert_ne!(faq_revision, initial_editorial);
    assert_editorial(&db, &faq_revision, &editorial);
    let after_faq = build_fixture_pack(&db, &release, &temp.path().join("after-faq.tcgpak"));
    assert_eq!(after_faq.bytes, before.bytes);
    assert_eq!(after_faq.sha256, before.sha256);
    assert_current_release(&db, &release, &gameplay, &blob, &before.sha256);

    editorial.embedding_text = "Updated embedding input".into();
    let vector_revision = revise_editorial(&db, SNAPSHOT, CARD, &editorial).unwrap();
    assert_ne!(vector_revision, faq_revision);
    assert_ne!(vector_revision, initial_editorial);
    assert_editorial(&db, &vector_revision, &editorial);
    let after_vector = build_fixture_pack(&db, &release, &temp.path().join("after-vector.tcgpak"));
    assert_eq!(after_vector.bytes, before.bytes);
    assert_eq!(after_vector.sha256, before.sha256);
    assert_current_release(&db, &release, &gameplay, &blob, &before.sha256);

    let changed_payload = r#"{"rank":2}"#;
    let (control, changed_gameplay) = seed_catalog(
        &temp.path().join("control.sqlite3"),
        changed_payload,
        &editorial,
    );
    seed_release(&control, &release, &changed_gameplay, &blob);
    let after_gameplay = build_fixture_pack(
        &control,
        &release,
        &temp.path().join("after-gameplay.tcgpak"),
    );
    assert_eq!(after_gameplay.decoded.header, before.decoded.header);
    assert_eq!(after_gameplay.decoded.legality, before.decoded.legality);
    assert_eq!(
        after_gameplay.decoded.bytecode_pool,
        before.decoded.bytecode_pool
    );
    assert_eq!(after_gameplay.decoded.strings, before.decoded.strings);
    assert_eq!(before.decoded.cards[0].rank, 1);
    assert_eq!(after_gameplay.decoded.cards[0].rank, 2);
    assert_ne!(after_gameplay.bytes, before.bytes);
    assert_ne!(after_gameplay.sha256, before.sha256);
}
