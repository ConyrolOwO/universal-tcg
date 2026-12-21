use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use tcg_pack::game_pack::SlotStatus;

use super::{
    ComponentEvidence, CoverageCounts, Declarations, HistoricalLedger, MigrationError, SlotState,
    SourceClaim, compiled_declarations, dialect, dialect_ops, invalid, reconcile, sha256,
};
use crate::{
    catalog::open_catalog_read_only,
    pack_compiler::{build_pack, compile_pack_files},
    v136::read_legacy_release,
};

/// Evidence digests come from the reviewed Git revision or a trusted historical export.
pub struct EditorialAuditInputs<'a> {
    pub legacy_db: &'a Path,
    pub legacy_release: &'a str,
    pub catalog: &'a Path,
    pub snapshot: &'a str,
    pub dictionary: &'a Path,
    pub cards: &'a Path,
    pub manifest: &'a Path,
    pub reviewed_manifest_sha256: &'a str,
    pub witness_root: &'a Path,
    pub historical_ledger: Option<(&'a Path, &'a str)>,
    pub dialect_capabilities: Option<(&'a Path, &'a str)>,
}

/// Coverage of the reviewed source mappings. Witness content is pinned for the separate replay gate.
#[derive(Serialize)]
pub struct EditorialAuditReport {
    source_release: String,
    snapshot: String,
    reviewed_manifest_sha256: String,
    historical_ledger_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    native_capability_ledger_sha256: Option<String>,
    pack_sha256: String,
    schema_sha256: String,
    reviewed_generic_source_slots: usize,
    #[serde(skip_serializing_if = "is_zero")]
    reviewed_dialect_source_slots: usize,
    inherited_source_slots: usize,
    #[serde(flatten)]
    counts: CoverageCounts,
    pub meets_coverage_gate: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    source_release: String,
    snapshot: String,
    schema_sha256: String,
    claims: Vec<EditorialClaim>,
}

#[derive(Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ClaimKind {
    #[default]
    GenericIr,
    DialectIr,
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EditorialClaim {
    card: String,
    slot: String,
    revision: String,
    program_sha256: String,
    declarations: Vec<ComponentEvidence>,
    witnesses: ReplayWitnesses,
    #[serde(default)]
    kind: ClaimKind,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ReplayWitnesses {
    pub(super) legacy: Witness,
    pub(super) native: Witness,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Witness {
    path: PathBuf,
    sha256: String,
    case: String,
}

pub fn audit_v136_editorial(
    inputs: &EditorialAuditInputs<'_>,
) -> Result<EditorialAuditReport, MigrationError> {
    let manifest_bytes = read_attested(
        inputs.manifest,
        inputs.reviewed_manifest_sha256,
        "reviewed manifest",
    )?;
    let manifest: Manifest = serde_saphyr::from_str(
        std::str::from_utf8(&manifest_bytes)
            .map_err(|err| invalid(format!("reviewed manifest must be UTF-8: {err}")))?,
    )?;
    let release = read_legacy_release(inputs.legacy_db, inputs.legacy_release)?;
    if manifest.version != 1
        || manifest.source_release != release.release_id
        || manifest.snapshot != release.snapshot_id
        || inputs.snapshot != release.snapshot_id
    {
        return Err(invalid(
            "editorial manifest, legacy release, and selected snapshot identities differ",
        ));
    }
    let catalog = open_catalog_read_only(inputs.catalog)?;
    let catalog = catalog.unchecked_transaction()?;
    let pack = compile_pack_files(
        &catalog,
        inputs.snapshot,
        inputs.dictionary,
        &[inputs.cards],
    )?;
    if manifest.schema_sha256 != pack.schema_sha256 {
        return Err(invalid(
            "reviewed manifest schema differs from the editorial pack",
        ));
    }
    let declarations = compiled_declarations(&pack);
    let approved_dialect = inputs
        .dialect_capabilities
        .map(|(path, digest)| {
            dialect::audit(
                path,
                digest,
                inputs.witness_root,
                inputs.dictionary,
                &release,
                &pack,
                &declarations,
            )
        })
        .transpose()?;
    let history = if let Some((path, digest)) = inputs.historical_ledger {
        let ledger: HistoricalLedger =
            serde_json::from_slice(&read_attested(path, digest, "historical ledger")?)?;
        let schema_agrees = ledger.schema_sha256 == pack.schema_sha256
            || approved_dialect
                .as_ref()
                .and_then(|dialect| dialect.historical_schema_sha256.as_deref())
                == Some(ledger.schema_sha256.as_str());
        if ledger.version != 1
            || ledger.source_release != release.release_id
            || ledger.snapshot != release.snapshot_id
            || !schema_agrees
        {
            return Err(invalid(
                "historical ledger identity or schema differs from the editorial pack",
            ));
        }
        ledger.claims
    } else {
        Vec::new()
    };
    let reviewed_dialect_source_slots = manifest
        .claims
        .iter()
        .filter(|claim| claim.kind == ClaimKind::DialectIr)
        .count();
    let reviewed_generic_source_slots = manifest.claims.len() - reviewed_dialect_source_slots;
    let (claims, inherited_source_slots) =
        merge_claims(history, manifest.claims, inputs.witness_root)?;
    let counts = reconcile(
        &catalog,
        &release,
        &claims,
        &pack,
        declarations,
        approved_dialect.as_ref(),
    )?;
    Ok(EditorialAuditReport {
        source_release: release.release_id,
        snapshot: release.snapshot_id,
        reviewed_manifest_sha256: inputs.reviewed_manifest_sha256.into(),
        historical_ledger_sha256: inputs.historical_ledger.map(|(_, digest)| digest.into()),
        native_capability_ledger_sha256: inputs
            .dialect_capabilities
            .map(|(_, digest)| digest.into()),
        pack_sha256: pack.sha256,
        schema_sha256: pack.schema_sha256,
        reviewed_generic_source_slots,
        reviewed_dialect_source_slots,
        inherited_source_slots,
        meets_coverage_gate: counts.meets_gate(),
        counts,
    })
}

fn merge_claims(
    history: Vec<SourceClaim>,
    editorial: Vec<EditorialClaim>,
    witness_root: &Path,
) -> Result<(Vec<SourceClaim>, usize), MigrationError> {
    let mut claims = BTreeMap::new();
    for row in history {
        if row.state == SlotState::Blocked
            || claims
                .insert((row.card.clone(), row.slot.clone()), row)
                .is_some()
        {
            return Err(invalid(
                "historical ledger contains a pending or duplicate source claim",
            ));
        }
    }
    let mut inherited = claims.len();
    let root = fs::canonicalize(witness_root)?;
    if !root.is_dir() {
        return Err(invalid("witness root must be a directory"));
    }
    let mut seen = BTreeSet::new();
    let mut files = BTreeMap::new();
    for row in editorial {
        let key = (row.card.clone(), row.slot.clone());
        if !seen.insert(key.clone()) {
            return Err(invalid(format!(
                "duplicate editorial source {}/{}",
                row.card, row.slot
            )));
        }
        if let Some(original) = claims.get(&key) {
            if original.state != SlotState::GenericIr {
                return Err(invalid(format!(
                    "editorial evidence cannot replace historical {:?} claim {}/{}",
                    original.state, row.card, row.slot
                )));
            }
            inherited -= 1;
        }
        for witness in [&row.witnesses.legacy, &row.witnesses.native] {
            verify_witness(&root, witness, &mut files)?;
        }
        claims.insert(
            key,
            SourceClaim {
                card: row.card,
                slot: row.slot,
                revision: row.revision,
                program_sha256: Some(row.program_sha256),
                state: match row.kind {
                    ClaimKind::GenericIr => SlotState::GenericIr,
                    ClaimKind::DialectIr => SlotState::DialectIr,
                },
                declarations: row.declarations,
            },
        );
    }
    Ok((claims.into_values().collect(), inherited))
}

pub(super) fn verify_witness(
    root: &Path,
    witness: &Witness,
    files: &mut BTreeMap<PathBuf, String>,
) -> Result<(), MigrationError> {
    if witness.case.trim().is_empty()
        || witness
            .path
            .to_str()
            .is_none_or(|path| path.is_empty() || path.contains(['\\', ':']))
        || !witness
            .path
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        return Err(invalid(
            "witness requires a case and a repository-relative file path",
        ));
    }
    let path = witness_path(root, &witness.path)?;
    if !path.starts_with(root) || !path.is_file() {
        return Err(invalid(format!(
            "witness is outside the evidence root or is not a file: {}",
            witness.path.display()
        )));
    }
    let digest = match files.entry(path) {
        std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::btree_map::Entry::Vacant(entry) => {
            let digest = sha256(&fs::read(entry.key())?);
            entry.insert(digest)
        }
    };
    if *digest != witness.sha256 {
        return Err(invalid(format!(
            "witness SHA-256 differs for {} ({})",
            witness.path.display(),
            witness.case
        )));
    }
    Ok(())
}

// Reviewed manifests pin the original paths as well as the witness bytes.
// A historical export must be checked in place, even when it contains a stale file.
fn witness_path(root: &Path, relative: &Path) -> std::io::Result<PathBuf> {
    for (original, relocated) in [
        ("crates/tcg-riftbound", "tcg_core/games/riftbound"),
        (
            "rulesets/riftbound",
            "tcg_database/games/riftbound/rulesets",
        ),
    ] {
        if let Ok(suffix) = relative.strip_prefix(original)
            && !root.join(original).try_exists()?
        {
            return fs::canonicalize(root.join(relocated).join(suffix));
        }
    }
    fs::canonicalize(root.join(relative))
}

pub(super) fn read_attested(
    path: &Path,
    expected: &str,
    label: &str,
) -> Result<Vec<u8>, MigrationError> {
    let bytes = fs::read(path)?;
    if sha256(&bytes) != expected {
        return Err(invalid(format!(
            "{label} SHA-256 does not match the attestation"
        )));
    }
    Ok(bytes)
}

/// List exact digests for an author's review manifest. This produces no attestation.
pub fn describe_v136_yaml(
    catalog: &Path,
    snapshot: &str,
    dictionary: &Path,
    cards: &Path,
    card: &str,
) -> Result<String, MigrationError> {
    describe_v136_yaml_cards(catalog, snapshot, dictionary, cards, &[card])
}

/// Produce declaration digests for a mechanism batch using one compiled pack.
pub fn describe_v136_yaml_cards(
    catalog: &Path,
    snapshot: &str,
    dictionary: &Path,
    cards: &Path,
    card_ids: &[&str],
) -> Result<String, MigrationError> {
    #[derive(Serialize)]
    struct Description<'a> {
        card: &'a str,
        gameplay_sha256: &'a str,
        schema_sha256: &'a str,
        declarations: Vec<ComponentEvidence>,
        dialect_ops: BTreeSet<String>,
    }
    let pack = build_pack(catalog, snapshot, dictionary, &[cards])?;
    let compiled = compiled_declarations(&pack);
    let descriptions = card_ids
        .iter()
        .map(|&card| {
            let first = pack
                .slots
                .iter()
                .find(|slot| slot.card_id == card)
                .ok_or_else(|| invalid(format!("unknown compiled card {card}")))?;
            let selected: Declarations<'_> = compiled
                .range((card, "")..)
                .take_while(|((id, _), _)| *id == card)
                .map(|(&key, &value)| (key, value))
                .collect();
            let declarations = selected
                .values()
                .filter(|slot| slot.status == SlotStatus::Executable)
                .map(|slot| ComponentEvidence {
                    slot: slot.name.clone(),
                    ast_sha256: sha256(slot.ast_json.as_bytes()),
                })
                .collect();
            Ok(Description {
                card,
                gameplay_sha256: &first.gameplay_sha256,
                schema_sha256: &pack.schema_sha256,
                declarations,
                dialect_ops: dialect_ops(&selected)?,
            })
        })
        .collect::<Result<Vec<_>, MigrationError>>()?;
    if let [only] = descriptions.as_slice() {
        Ok(serde_json::to_string_pretty(only)?)
    } else {
        Ok(serde_json::to_string_pretty(&descriptions)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn witness_digest_binds_reviewed_file_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        let bytes = b"frozen legacy and native replay result";
        fs::write(root.join("fixture.json"), bytes).unwrap();
        let mut witness = Witness {
            path: PathBuf::from("fixture.json"),
            sha256: sha256(bytes),
            case: "test_setup".into(),
        };
        let mut files = BTreeMap::new();
        verify_witness(&root, &witness, &mut files).unwrap();
        witness.sha256 = sha256(b"unrelated result");
        let error = verify_witness(&root, &witness, &mut files).unwrap_err();
        assert!(error.to_string().contains("witness SHA-256 differs"));
    }

    #[test]
    fn reviewed_paths_resolve_in_both_layouts_without_bypassing_digests() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        for (original, relocated) in [
            (
                "crates/tcg-riftbound/src/duel.rs",
                "tcg_core/games/riftbound/src/duel.rs",
            ),
            (
                "rulesets/riftbound/v136-candidate/evidence/replay.json",
                "tcg_database/games/riftbound/rulesets/v136-candidate/evidence/replay.json",
            ),
        ] {
            let witness = Witness {
                path: original.into(),
                sha256: sha256(b"reviewed"),
                case: "frozen".into(),
            };
            for path in [root.join(relocated), root.join(original)] {
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(&path, b"changed").unwrap();
                let error = verify_witness(&root, &witness, &mut BTreeMap::new()).unwrap_err();
                assert!(error.to_string().contains("witness SHA-256 differs"));
                fs::write(&path, b"reviewed").unwrap();
                verify_witness(&root, &witness, &mut BTreeMap::new()).unwrap();
            }
        }
    }

    #[test]
    fn witnesses_reject_path_traversal_and_blank_cases() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().canonicalize().unwrap();
        for (path, case) in [
            ("../elsewhere.json", "case"),
            ("rulesets/riftbound/../elsewhere.json", "case"),
            ("crates/tcg-riftbound/../../outside.rs", "case"),
            ("fixture.json:stream", "case"),
            ("fixture.json", " "),
        ] {
            let witness = Witness {
                path: PathBuf::from(path),
                sha256: sha256(b"contents"),
                case: case.into(),
            };
            let error = verify_witness(&root, &witness, &mut BTreeMap::new()).unwrap_err();
            assert!(error.to_string().contains("repository-relative file path"));
        }
    }
}
