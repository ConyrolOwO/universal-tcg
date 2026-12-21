mod dialect;
mod editorial;

pub use editorial::{
    EditorialAuditInputs, EditorialAuditReport, audit_v136_editorial, describe_v136_yaml,
    describe_v136_yaml_cards,
};

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tcg_pack::game_pack::SlotStatus;

use super::{MigrationError, SlotState, collect_dialect_ops, group_slots, source::LegacyRelease};
use crate::{
    catalog::open_catalog_read_only,
    pack_compiler::{CompiledPack, CompiledSlot, compile_pack_files},
};

/// Inputs for replaying a coverage attestation against authoritative Git YAML.
pub struct YamlAuditInputs<'a> {
    pub legacy_db: &'a Path,
    pub legacy_release: &'a str,
    pub catalog: &'a Path,
    pub snapshot: &'a str,
    pub dictionary: &'a Path,
    pub cards: &'a Path,
    pub coverage: &'a Path,
    /// Obtain these digests independently from the historical evidence being checked.
    pub attested_coverage_sha256: &'a str,
    pub attested_pack_sha256: &'a str,
}

/// Structural reconciliation of a historical attestation. Does not publish a release.
#[derive(Debug, Serialize)]
pub struct YamlAuditReport {
    pub source_release: String,
    pub source_snapshot: String,
    pub source_generator: String,
    pub destination_snapshot: String,
    pub coverage_sha256: String,
    pub pack_sha256: String,
    pub schema_sha256: String,
    #[serde(flatten)]
    counts: CoverageCounts,
    pub meets_coverage_gate: bool,
}

#[derive(Debug, Deserialize)]
struct CoverageEvidence {
    source_release: String,
    source_snapshot: String,
    source_generator: String,
    destination_snapshot: String,
    #[serde(flatten)]
    counts: CoverageCounts,
    meets_coverage_gate: bool,
    slot_results: Vec<SlotEvidence>,
}

#[derive(Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
struct CoverageCounts {
    cards: usize,
    slots: usize,
    legacy_executable_slots: usize,
    exported_cards: usize,
    exported_slots: usize,
    exported_executable_slots: usize,
    exported_intrinsic_slots: usize,
    exported_dialect_slots: usize,
    archived_candidate_slots: usize,
    exported_dialect_ops: usize,
}

impl CoverageCounts {
    fn meets_gate(&self) -> bool {
        self.exported_cards * 100 >= self.cards * 80
            && self.exported_slots * 100 >= self.slots * 80
            && self.exported_executable_slots * 100 >= self.legacy_executable_slots * 80
            && self.exported_dialect_ops <= 40
    }
}

#[derive(Debug, Deserialize)]
struct SlotEvidence {
    card: String,
    slot: String,
    revision: String,
    source_program_sha256: Option<String>,
    exported: bool,
    #[serde(default)]
    archive_slots: Vec<String>,
    state: SlotState,
}

pub fn audit_v136_yaml(inputs: &YamlAuditInputs<'_>) -> Result<YamlAuditReport, MigrationError> {
    Ok(verify_history(inputs)?.0)
}

/// Export reusable provenance only after the historical coverage and pack are verified.
pub fn export_v136_yaml_ledger(inputs: &YamlAuditInputs<'_>) -> Result<String, MigrationError> {
    let (report, claims) = verify_history(inputs)?;
    let ledger = HistoricalLedger {
        version: 1,
        source_release: report.source_release,
        snapshot: report.destination_snapshot,
        coverage_sha256: report.coverage_sha256,
        pack_sha256: report.pack_sha256,
        schema_sha256: report.schema_sha256,
        claims: claims
            .into_iter()
            .filter(|row| row.state != SlotState::Blocked)
            .collect(),
    };
    Ok(serde_json::to_string_pretty(&ledger)?)
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct HistoricalLedger {
    version: u32,
    source_release: String,
    snapshot: String,
    coverage_sha256: String,
    pack_sha256: String,
    schema_sha256: String,
    claims: Vec<SourceClaim>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SourceClaim {
    card: String,
    slot: String,
    revision: String,
    program_sha256: Option<String>,
    state: SlotState,
    declarations: Vec<ComponentEvidence>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ComponentEvidence {
    slot: String,
    ast_sha256: String,
}

fn verify_history(
    inputs: &YamlAuditInputs<'_>,
) -> Result<(YamlAuditReport, Vec<SourceClaim>), MigrationError> {
    let coverage = fs::read(inputs.coverage)?;
    let coverage_sha256 = sha256(&coverage);
    if coverage_sha256 != inputs.attested_coverage_sha256 {
        return Err(invalid(
            "historic coverage SHA-256 does not match the attestation",
        ));
    }
    let evidence: CoverageEvidence = serde_json::from_slice(&coverage)?;
    let release = super::read_legacy_release(inputs.legacy_db, inputs.legacy_release)?;
    if evidence.source_release != release.release_id
        || evidence.source_snapshot != release.snapshot_id
        || evidence.source_generator != release.generator_version
        || evidence.destination_snapshot != inputs.snapshot
        || release.snapshot_id != inputs.snapshot
    {
        return Err(invalid(
            "V136 coverage, legacy release, and selected snapshot identities differ",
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
    if pack.sha256 != inputs.attested_pack_sha256 {
        return Err(invalid(
            "compiled Git YAML pack SHA-256 does not match the attestation",
        ));
    }
    let declarations = compiled_declarations(&pack);
    if evidence.slot_results.len() != release.slots.len() {
        return Err(invalid(
            "historic coverage must enumerate every frozen source slot",
        ));
    }
    let claims = historical_claims(evidence.slot_results, &declarations)?;
    let counts = reconcile(&catalog, &release, &claims, &pack, declarations, None)?;
    let meets_coverage_gate = counts.meets_gate();
    if counts != evidence.counts || meets_coverage_gate != evidence.meets_coverage_gate {
        return Err(invalid(format!(
            "historic coverage totals disagree with reconciled counts: {counts:?}"
        )));
    }
    let report = YamlAuditReport {
        source_release: release.release_id,
        source_snapshot: release.snapshot_id,
        source_generator: release.generator_version,
        destination_snapshot: pack.identity.snapshot_id,
        coverage_sha256,
        pack_sha256: pack.sha256,
        schema_sha256: pack.schema_sha256,
        counts,
        meets_coverage_gate,
    };
    Ok((report, claims))
}

type Declarations<'a> = BTreeMap<(&'a str, &'a str), &'a CompiledSlot>;

fn compiled_declarations(pack: &CompiledPack) -> Declarations<'_> {
    pack.slots
        .iter()
        .filter_map(|slot| {
            (slot.status != SlotStatus::Unimplemented)
                .then_some(((slot.card_id.as_str(), slot.name.as_str()), slot))
        })
        .collect()
}

fn historical_claims(
    rows: Vec<SlotEvidence>,
    declarations: &Declarations<'_>,
) -> Result<Vec<SourceClaim>, MigrationError> {
    rows.into_iter()
        .map(|row| {
            if !row.exported && !row.archive_slots.is_empty() {
                return Err(invalid(format!(
                    "unexported source claims an archive slot for {}/{}",
                    row.card, row.slot
                )));
            }
            if row.exported && row.state == SlotState::Blocked {
                return Err(invalid(format!(
                    "historic source {}/{} is exported and blocked",
                    row.card, row.slot
                )));
            }
            let components = row
                .archive_slots
                .into_iter()
                .map(|slot| {
                    let compiled = declarations
                        .get(&(row.card.as_str(), slot.as_str()))
                        .ok_or_else(|| {
                            invalid(format!(
                                "historic source {}/{} references missing archive slot {slot}",
                                row.card, row.slot
                            ))
                        })?;
                    let ast_sha256 = sha256(compiled.ast_json.as_bytes());
                    Ok(ComponentEvidence { slot, ast_sha256 })
                })
                .collect::<Result<_, MigrationError>>()?;
            Ok(SourceClaim {
                card: row.card,
                slot: row.slot,
                revision: row.revision,
                program_sha256: row.source_program_sha256,
                state: if row.exported {
                    row.state
                } else {
                    SlotState::Blocked
                },
                declarations: components,
            })
        })
        .collect()
}

fn dialect_ops(declarations: &Declarations<'_>) -> Result<BTreeSet<String>, MigrationError> {
    let mut dialect_ops = BTreeSet::new();
    for slot in declarations.values() {
        collect_dialect_ops(&serde_json::from_str(&slot.ast_json)?, &mut dialect_ops);
    }
    Ok(dialect_ops)
}

fn reconcile<'a>(
    catalog: &Connection,
    release: &'a LegacyRelease,
    claims: &'a [SourceClaim],
    pack: &CompiledPack,
    mut declared: Declarations<'a>,
    approved_dialect: Option<&dialect::DialectCoverage>,
) -> Result<CoverageCounts, MigrationError> {
    let sources = group_slots(&release.slots);
    let gameplay: BTreeMap<_, _> = pack
        .slots
        .iter()
        .map(|slot| (slot.card_id.as_str(), slot.gameplay_sha256.as_str()))
        .collect();
    if approved_dialect.is_none() {
        let ops = dialect_ops(&declared)?;
        if !ops.is_empty() {
            return Err(invalid(format!(
                "unattested DialectOps in compiled archive ({} distinct, maximum 40): {ops:?}",
                ops.len(),
            )));
        }
    }
    if pack.identity.game_id != "riftbound"
        || !gameplay.keys().eq(sources.keys())
        || pack.card_count != sources.len()
    {
        return Err(invalid("V136 and compiled Riftbound card sets differ"));
    }
    let mut slots_by_source = BTreeMap::new();
    for row in claims {
        if slots_by_source
            .insert((row.card.as_str(), row.slot.as_str()), row)
            .is_some()
        {
            return Err(invalid(format!(
                "duplicate coverage source {}/{}",
                row.card, row.slot
            )));
        }
    }
    let mut counts = CoverageCounts {
        cards: sources.len(),
        slots: release.slots.len(),
        archived_candidate_slots: declared.len(),
        exported_dialect_ops: approved_dialect.map_or(0, |dialect| dialect.op_count),
        ..CoverageCounts::default()
    };
    let mut revision = catalog.prepare(
        "SELECT EXISTS (SELECT 1 FROM legacy_card_revision_map
         WHERE legacy_revision_id = ?1 AND card_id = ?2 AND gameplay_sha256 = ?3)",
    )?;
    for (card, slots) in sources {
        let mut covered = 0;
        for slot in &slots {
            let name = slot.slot.as_str();
            let row = slots_by_source.remove(&(card, name));
            if row.is_some_and(|row| {
                row.revision != slot.revision_id || row.program_sha256 != slot.program_sha256
            }) || !revision.query_row((&slot.revision_id, card, gameplay[card]), |row| {
                row.get::<_, bool>(0)
            })? {
                return Err(invalid(format!(
                    "V136 source provenance differs for {card}/{name}"
                )));
            }
            let executable = slot.status == "executable";
            counts.legacy_executable_slots += usize::from(executable);
            let Some(row) = row.filter(|row| row.state != SlotState::Blocked) else {
                continue;
            };
            covered += 1;
            counts.exported_slots += 1;
            let expected_status = match row.state {
                SlotState::BaseRules
                    if slot.status == "base_rules" && slot.instructions.is_empty() =>
                {
                    SlotStatus::BaseRules
                }
                SlotState::IntrinsicRules if executable => {
                    counts.exported_intrinsic_slots += 1;
                    SlotStatus::BaseRules
                }
                SlotState::GenericIr if executable => {
                    counts.exported_executable_slots += 1;
                    SlotStatus::Executable
                }
                SlotState::DialectIr if executable && approved_dialect.is_some() => {
                    counts.exported_dialect_slots += 1;
                    SlotStatus::Executable
                }
                _ => {
                    return Err(invalid(format!(
                        "unsupported coverage claim {:?} for {card}/{name}",
                        row.state
                    )));
                }
            };
            if row.declarations.is_empty() {
                return Err(invalid(format!(
                    "exported source has no archive slot for {card}/{name}"
                )));
            }
            let mut reaches_dialect = false;
            for reference in &row.declarations {
                let target = reference.slot.as_str();
                let Some(compiled) = declared
                    .remove(&(card, target))
                    .filter(|slot| slot.status == expected_status)
                else {
                    return Err(invalid(format!(
                        "missing, duplicated, or wrong-status archive slot {card}/{target} for {name}"
                    )));
                };
                if sha256(compiled.ast_json.as_bytes()) != reference.ast_sha256 {
                    return Err(invalid(format!(
                        "canonical AST SHA-256 differs for {card}/{target} mapped from {name}"
                    )));
                }
                reaches_dialect |=
                    approved_dialect.is_some_and(|dialect| dialect.reaches_operator(card, target));
            }
            if reaches_dialect != (row.state == SlotState::DialectIr) {
                return Err(invalid(format!(
                    "coverage kind {:?} disagrees with reachable native operators for {card}/{name}",
                    row.state
                )));
            }
        }
        if covered != 0 && covered != slots.len() {
            return Err(invalid(format!("partial card coverage for {card}")));
        }
        counts.exported_cards += usize::from(covered != 0);
    }
    if let Some(((card, slot), _)) = slots_by_source.first_key_value() {
        return Err(invalid(format!("unknown coverage source {card}/{slot}")));
    }
    if let Some(((card, slot), _)) = declared.first_key_value() {
        return Err(invalid(format!(
            "archive slot has no reviewed source {card}/{slot}"
        )));
    }
    Ok(counts)
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn invalid(message: impl Into<String>) -> MigrationError {
    MigrationError::Invalid(message.into())
}
