//! End-to-end coverage for the content-addressed publication CLI.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use rusqlite::Connection;
use sha2::{Digest, Sha256};
use tcg_db::{
    catalog::{create_catalog, open_catalog_read_only},
    pack_compiler::build_pack,
    revisions::{EditorialContent, GameplayContent, gameplay_fingerprint},
};
use tcg_pack::game_pack::{ArchivedCellValue, Opcode, PackBytes, read_pack, symbol_tag};

const SNAPSHOT: &str = "fixture-snapshot";
const COMPILER: &str = "0123456789abcdef0123456789abcdef01234567";
const RULESET: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";
const CARDS: [(&str, &str); 3] = [
    ("example:a", "alpha"),
    ("example:b", "beta"),
    ("example:c", "gamma"),
];

struct Fixture {
    _directory: tempfile::TempDir,
    catalog: PathBuf,
    dictionary: PathBuf,
    sources: PathBuf,
    packs: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        let catalog = directory.path().join("catalog.sqlite3");
        let dictionary = directory.path().join("schema.yaml");
        let sources = directory.path().join("rules");
        let packs = directory.path().join("packs");
        fs::create_dir(&sources).unwrap();
        fs::create_dir(&packs).unwrap();
        seed_catalog(&catalog);
        fs::write(
            &dictionary,
            "game_id: example\nir_abi_version: 2\ndialect_abi_version: 3\n\
             stats: {rank: {payload_pointer: /rank}}\n",
        )
        .unwrap();
        fs::write(
            sources.join("b.yaml"),
            "card: example:b\neffects:\n- kind: resolve\n  id: other\n  body: []\n",
        )
        .unwrap();
        fs::write(sources.join("c.yaml"), "card: example:c\n").unwrap();
        let fixture = Self {
            _directory: directory,
            catalog,
            dictionary,
            sources,
            packs,
        };
        fixture.write_rule(1);
        fixture
    }

    fn write_rule(&self, amount: i32) {
        fs::write(
            self.sources.join("a.yaml"),
            format!(
                r#"card: example:a
effects:
- kind: resolve
  id: changing
  body:
  - op: emit_intent
    intent:
      kind: gain_life
      player: {{kind: actor}}
      amount: {{kind: constant, value: {amount}}}
- kind: resolve
  id: stable
  body:
  - op: emit_intent
    intent:
      kind: gain_life
      player: {{kind: actor}}
      amount: {{kind: constant, value: 3}}
"#,
            ),
        )
        .unwrap();
    }

    fn publish(&self) -> Output {
        Command::new(env!("CARGO_BIN_EXE_tcg-db"))
            .arg("publish-release")
            .arg(&self.catalog)
            .arg(SNAPSHOT)
            .arg(&self.dictionary)
            .arg(&self.packs)
            .arg(COMPILER)
            .arg(RULESET)
            .arg(&self.sources)
            .output()
            .unwrap()
    }

    fn publish_success(&self) {
        let output = self.publish();
        assert!(
            output.status.success(),
            "publish-release failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn pack_path(&self, sha256: &str) -> PathBuf {
        self.packs.join(format!("{sha256}.tcgpak"))
    }

    fn pack_names(&self) -> BTreeSet<String> {
        fs::read_dir(&self.packs)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "tcgpak")
            })
            .map(|path| path.file_name().unwrap().to_str().unwrap().to_owned())
            .collect()
    }

    fn verify_pack(&self, sha256: &str) -> Vec<u8> {
        let file = fs::read(self.pack_path(sha256)).unwrap();
        assert_eq!(sha256, format!("{:x}", Sha256::digest(&file)));
        let mut bytes = PackBytes::new();
        bytes.extend_from_slice(&file);
        let archive = read_pack(bytes.as_slice()).unwrap();
        assert_eq!(archive.header.game_id, "example");
        assert_eq!(archive.header.snapshot_id, SNAPSHOT);
        assert_eq!(archive.header.ir_abi_version, 2);
        assert_eq!(archive.header.dialect_abi_version, 3);
        assert_eq!(archive.body.cards.len(), CARDS.len());
        assert_eq!(archive.body.bytecode.slots.len(), 4);
        let slot = &archive.body.bytecode.slots[1];
        let operands = slot.operands.start.to_native() as usize;
        let root = &archive.body.expressions.nodes
            [(slot.nodes.start.to_native() + slot.root.as_ref().unwrap().to_native()) as usize];
        let fields = operands + root.fields.start.to_native() as usize;
        let body = archive.body.expressions.operands
            [fields..fields + root.fields.len.to_native() as usize]
            .iter()
            .find(|field| field.key.to_native() == symbol_tag("body"))
            .unwrap();
        let ArchivedCellValue::List(list) = &body.value else {
            panic!("expected the slot body list");
        };
        let ArchivedCellValue::Instruction(instruction) =
            &archive.body.expressions.operands[operands + list.start.to_native() as usize].value
        else {
            panic!("expected the slot body instruction");
        };
        let word = &archive.body.bytecode.instructions
            [(slot.instructions.start.to_native() + instruction.to_native()) as usize];
        assert_eq!(word.opcode.to_native(), Opcode::EmitIntent as u16);
        file
    }

    fn db(&self) -> Connection {
        open_catalog_read_only(&self.catalog).unwrap()
    }
}

fn seed_catalog(path: &Path) {
    create_catalog(path).unwrap();
    let mut db = Connection::open(path).unwrap();
    db.pragma_update(None, "foreign_keys", true).unwrap();
    let tx = db.transaction().unwrap();
    tx.execute("INSERT INTO games VALUES ('example', 'Example', '{}')", [])
        .unwrap();
    tx.execute(
        "INSERT INTO rule_snapshots VALUES (
            ?1, 'example', '2026-01-01', 'global', 'test', NULL, 1, '{}', '{}', '{}'
         )",
        [SNAPSHOT],
    )
    .unwrap();
    let editorial_sha256 = EditorialContent {
        rulings_json: "[]".into(),
        pending_errata_json: "[]".into(),
        effect_analysis_json: "{}".into(),
        embedding_text: String::new(),
    }
    .editorial_sha256()
    .unwrap();

    for (index, (card, name)) in CARDS.into_iter().enumerate() {
        let payload = serde_json::json!({"rank": index + 1});
        let gameplay = gameplay_fingerprint(&GameplayContent {
            name,
            name_key: name,
            layout: "single",
            language: Some("en"),
            rules_text: "Fixture rules",
            effect_text: "Fixture effect",
            schema: "example.card.v2",
            payload: &payload,
        })
        .unwrap();
        let payload = payload.to_string();
        tx.execute(
            "INSERT INTO cards (
                card_id, game_id, name, name_key, layout, gameplay_schema_ver, gameplay_payload_json
             ) VALUES (?1, 'example', ?2, ?2, 'single', 'example.card.v2', ?3)",
            (card, name, &payload),
        )
        .unwrap();
        tx.execute(
            "INSERT INTO card_gameplay_revisions (
                gameplay_sha256, card_id, name, name_key, layout, rules_language, rules_text,
                effect_text, gameplay_schema_ver, gameplay_payload_json, applied_errata_json
             ) VALUES (
                ?1, ?2, ?3, ?3, 'single', 'en', 'Fixture rules', 'Fixture effect',
                'example.card.v2', ?4, '[]'
             )",
            (&gameplay, card, name, &payload),
        )
        .unwrap();
        tx.execute(
            "INSERT INTO card_editorial_revisions VALUES (?1, ?2, '[]', '[]', '{}', '')",
            (&editorial_sha256, card),
        )
        .unwrap();
        tx.execute(
            "INSERT INTO snapshot_cards (
                snapshot_id, card_id, game_id, gameplay_sha256, editorial_sha256,
                legality_status, copy_limit
             ) VALUES (?1, ?2, 'example', ?3, ?4, 'legal', 3)",
            (SNAPSHOT, card, &gameplay, &editorial_sha256),
        )
        .unwrap();
    }
    tx.commit().unwrap();
}

#[derive(Debug, Eq, PartialEq)]
struct Release {
    id: String,
    pack_sha256: String,
    compiler_commit: String,
    ruleset_commit: String,
    created_at: String,
    manifest_json: String,
}

fn releases(db: &Connection) -> Vec<Release> {
    db.prepare(
        "SELECT release_id, pack_sha256, compiler_git_commit, ruleset_git_commit,
                created_at, manifest_json
         FROM effect_releases ORDER BY release_id",
    )
    .unwrap()
    .query_map([], |row| {
        Ok(Release {
            id: row.get(0)?,
            pack_sha256: row.get(1)?,
            compiler_commit: row.get(2)?,
            ruleset_commit: row.get(3)?,
            created_at: row.get(4)?,
            manifest_json: row.get(5)?,
        })
    })
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap()
}

#[derive(Debug, Eq, PartialEq)]
struct Slot {
    gameplay_sha256: String,
    blob_sha256: String,
    source_sha256: String,
    status: String,
    ast_json: String,
    bytecode: Vec<u8>,
}

fn slots(db: &Connection, release_id: &str) -> BTreeMap<(String, String), Slot> {
    db.prepare(
        "SELECT card_id, slot, gameplay_sha256, blob_sha256, source_yaml_sha256,
                status, ast_json, bytecode_blob
         FROM effect_release_slots JOIN effect_blobs USING (blob_sha256)
         WHERE release_id = ?1",
    )
    .unwrap()
    .query_map([release_id], |row| {
        Ok((
            (row.get(0)?, row.get(1)?),
            Slot {
                gameplay_sha256: row.get(2)?,
                blob_sha256: row.get(3)?,
                source_sha256: row.get(4)?,
                status: row.get(5)?,
                ast_json: row.get(6)?,
                bytecode: row.get(7)?,
            },
        ))
    })
    .unwrap()
    .collect::<Result<_, _>>()
    .unwrap()
}

fn counts(db: &Connection) -> (u32, u32, u32) {
    db.query_row(
        "SELECT (SELECT count(*) FROM effect_releases),
                (SELECT count(*) FROM effect_blobs),
                (SELECT count(*) FROM effect_release_slots)",
        [],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )
    .unwrap()
}

fn verify_sqlite(db: &Connection) {
    let integrity_check: String = db
        .query_row("PRAGMA integrity_check", [], |row| row.get(0))
        .unwrap();
    assert_eq!(integrity_check, "ok");
    let foreign_key_violations: u32 = db
        .query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(foreign_key_violations, 0);
}

#[test]
fn publication_is_idempotent_and_a_yaml_change_reuses_unchanged_slots() {
    let fixture = Fixture::new();
    fixture.publish_success();
    let (initial_release, initial_slots) = {
        let db = fixture.db();
        verify_sqlite(&db);
        assert_eq!(counts(&db), (1, 4, 4));
        let release = releases(&db).pop().unwrap();
        assert_eq!(release.compiler_commit, COMPILER);
        assert_eq!(release.ruleset_commit, RULESET);
        let slots = slots(&db, &release.id);
        assert_eq!(
            slots[&("example:c".into(), "base".into())].status,
            "base_rules"
        );
        (release, slots)
    };
    let initial_pack = fixture.verify_pack(&initial_release.pack_sha256);
    let initial_names = fixture.pack_names();
    assert_eq!(
        initial_names,
        BTreeSet::from([format!("{}.tcgpak", initial_release.pack_sha256)])
    );

    fixture.publish_success();
    {
        let db = fixture.db();
        verify_sqlite(&db);
        assert_eq!(counts(&db), (1, 4, 4));
        assert_eq!(
            releases(&db).as_slice(),
            std::slice::from_ref(&initial_release)
        );
        assert_eq!(slots(&db, &initial_release.id), initial_slots);
    }
    assert_eq!(
        fixture.verify_pack(&initial_release.pack_sha256),
        initial_pack
    );
    assert_eq!(fixture.pack_names(), initial_names);

    fixture.write_rule(2);
    fixture.publish_success();
    let db = fixture.db();
    verify_sqlite(&db);
    assert_eq!(counts(&db), (2, 5, 8));
    let published = releases(&db);
    assert!(published.contains(&initial_release));
    let edited_release = published
        .iter()
        .find(|release| release.id != initial_release.id)
        .unwrap();
    assert_ne!(edited_release.pack_sha256, initial_release.pack_sha256);
    assert_ne!(
        fixture.verify_pack(&edited_release.pack_sha256),
        initial_pack
    );
    assert_eq!(
        fixture.verify_pack(&initial_release.pack_sha256),
        initial_pack
    );
    assert_eq!(
        fixture.pack_names(),
        BTreeSet::from([
            format!("{}.tcgpak", initial_release.pack_sha256),
            format!("{}.tcgpak", edited_release.pack_sha256),
        ])
    );

    assert_eq!(slots(&db, &initial_release.id), initial_slots);
    let edited_slots = slots(&db, &edited_release.id);
    assert!(initial_slots.keys().eq(edited_slots.keys()));
    let changed_key = ("example:a".into(), "effect:changing".into());
    let changed = initial_slots
        .iter()
        .filter_map(|(key, slot)| (edited_slots[key] != *slot).then_some(key))
        .collect::<Vec<_>>();
    assert_eq!(changed, [&changed_key]);
    assert_eq!(
        edited_slots[&changed_key].gameplay_sha256,
        initial_slots[&changed_key].gameplay_sha256
    );
    assert_ne!(
        edited_slots[&changed_key].blob_sha256,
        initial_slots[&changed_key].blob_sha256
    );
    assert_ne!(
        edited_slots[&changed_key].bytecode,
        initial_slots[&changed_key].bytecode
    );
}

#[test]
fn a_conflicting_pack_file_rolls_back_publication() {
    let fixture = Fixture::new();
    fixture.publish_success();
    let (initial_release, initial_slots) = {
        let db = fixture.db();
        let release = releases(&db).pop().unwrap();
        let slots = slots(&db, &release.id);
        (release, slots)
    };
    let initial_pack = fixture.verify_pack(&initial_release.pack_sha256);
    fixture.write_rule(2);
    let candidate = build_pack(
        &fixture.catalog,
        SNAPSHOT,
        &fixture.dictionary,
        &[&fixture.sources],
    )
    .unwrap();
    assert_ne!(candidate.sha256, initial_release.pack_sha256);
    let blocked = fixture.pack_path(&candidate.sha256);
    let occupied = b"existing content at candidate digest path";
    fs::write(&blocked, occupied).unwrap();

    let failure = fixture.publish();
    assert!(
        !failure.status.success(),
        "publish-release unexpectedly replaced a conflicting pack file"
    );
    assert_eq!(fs::read(&blocked).unwrap(), occupied);
    assert_eq!(
        fixture.verify_pack(&initial_release.pack_sha256),
        initial_pack
    );
    {
        let db = fixture.db();
        verify_sqlite(&db);
        assert_eq!(counts(&db), (1, 4, 4));
        assert_eq!(
            releases(&db).as_slice(),
            std::slice::from_ref(&initial_release)
        );
        assert_eq!(slots(&db, &initial_release.id), initial_slots);
    }

    fs::remove_file(blocked).unwrap();
    fixture.publish_success();
    let db = fixture.db();
    verify_sqlite(&db);
    assert_eq!(counts(&db), (2, 5, 8));
    assert!(
        releases(&db)
            .iter()
            .any(|release| release.pack_sha256 == candidate.sha256)
    );
    fixture.verify_pack(&candidate.sha256);
}
