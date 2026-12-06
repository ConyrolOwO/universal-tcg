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
    pack_compiler::{CompiledPack, compile_pack_files},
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
    let coverage = fs::read(inputs.coverage)?;
    let coverage_sha256 = format!("{:x}", Sha256::digest(&coverage));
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
    let counts = reconcile(&catalog, &release, &evidence, &pack)?;
    let meets_coverage_gate = counts.meets_gate();
    if counts != evidence.counts || meets_coverage_gate != evidence.meets_coverage_gate {
        return Err(invalid(format!(
            "historic coverage totals disagree with reconciled counts: {counts:?}"
        )));
    }
    Ok(YamlAuditReport {
        source_release: release.release_id,
        source_snapshot: release.snapshot_id,
        source_generator: release.generator_version,
        destination_snapshot: pack.identity.snapshot_id,
        coverage_sha256,
        pack_sha256: pack.sha256,
        schema_sha256: pack.schema_sha256,
        counts,
        meets_coverage_gate,
    })
}

fn reconcile(
    catalog: &Connection,
    release: &LegacyRelease,
    evidence: &CoverageEvidence,
    pack: &CompiledPack,
) -> Result<CoverageCounts, MigrationError> {
    let sources = group_slots(&release.slots);
    let mut gameplay = BTreeMap::new();
    let mut declared = BTreeMap::new();
    let mut dialect_ops = BTreeSet::new();
    for slot in &pack.slots {
        gameplay.insert(slot.card_id.as_str(), slot.gameplay_sha256.as_str());
        if slot.status != SlotStatus::Unimplemented {
            declared.insert((slot.card_id.as_str(), slot.name.as_str()), slot.status);
            collect_dialect_ops(&serde_json::from_str(&slot.ast_json)?, &mut dialect_ops);
        }
    }
    if !dialect_ops.is_empty() {
        return Err(invalid(format!(
            "historic attestation does not support DialectOps: {dialect_ops:?}"
        )));
    }
    if pack.identity.game_id != "riftbound"
        || !gameplay.keys().eq(sources.keys())
        || pack.card_count != sources.len()
    {
        return Err(invalid("V136 and compiled Riftbound card sets differ"));
    }
    let mut slots_by_source = BTreeMap::new();
    for row in &evidence.slot_results {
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
            let row = slots_by_source
                .remove(&(card, name))
                .ok_or_else(|| invalid(format!("coverage source is missing for {card}/{name}")))?;
            if row.revision != slot.revision_id
                || row.source_program_sha256 != slot.program_sha256
                || !revision.query_row((&slot.revision_id, card, gameplay[card]), |row| {
                    row.get::<_, bool>(0)
                })?
            {
                return Err(invalid(format!(
                    "V136 source provenance differs for {card}/{name}"
                )));
            }
            let executable = slot.status == "executable";
            counts.legacy_executable_slots += usize::from(executable);
            if !row.exported {
                if !row.archive_slots.is_empty() {
                    return Err(invalid(format!(
                        "unexported source claims an archive slot for {card}/{name}"
                    )));
                }
                continue;
            }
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
                _ => {
                    return Err(invalid(format!(
                        "unsupported coverage claim {:?} for {card}/{name}",
                        row.state
                    )));
                }
            };
            if row.archive_slots.is_empty() {
                return Err(invalid(format!(
                    "exported source has no archive slot for {card}/{name}"
                )));
            }
            for target in &row.archive_slots {
                if declared.remove(&(card, target.as_str())) != Some(expected_status) {
                    return Err(invalid(format!(
                        "missing, duplicated, or wrong-status archive slot {card}/{target} for {name}"
                    )));
                }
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
            "archive slot has no historical source {card}/{slot}"
        )));
    }
    Ok(counts)
}

fn invalid(message: impl Into<String>) -> MigrationError {
    MigrationError::Invalid(message.into())
}
