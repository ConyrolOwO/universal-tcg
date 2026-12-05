//! 从冻结的旧发行提取可验证的强类型牌效，并报告未转译的槽位。

mod abilities;
mod counters;
mod flow;
mod hand;
mod instructions;
mod intrinsics;
mod keywords;
mod predict;
mod prefix;
mod source;
mod spells;
mod tokens;

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

use serde::Serialize;
use serde_json::Value;
use thiserror::Error;

use crate::{
    catalog::{CatalogError, open_catalog_read_only},
    ir::{
        CardBehaviorIR, parse_card_behavior,
        validation::{parse_schema_dict, validate_card_with_dictionary, validate_schema_dict},
    },
    legacy::LegacyError,
    pack_inputs::read_snapshot_inputs,
};

use self::source::{DeclarationAudit, LegacySlot, read_declarations, read_legacy_release};

#[derive(Debug, Error)]
pub enum MigrationError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Legacy(#[from] LegacyError),
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    Yaml(#[from] serde_saphyr::Error),
    #[error("{0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Serialize)]
struct Unsupported {
    mechanism: String,
    detail: String,
}

impl Unsupported {
    fn new(mechanism: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            mechanism: mechanism.into(),
            detail: detail.into(),
        }
    }
}

/// 批量转译路径与外部锁定的源发行及目标快照标识。
pub struct MigrationInputs<'a> {
    pub legacy_db: &'a Path,
    pub legacy_release: &'a str,
    pub legacy_project: &'a Path,
    pub catalog: &'a Path,
    pub snapshot: &'a str,
    pub dictionary: &'a Path,
    pub output: &'a Path,
}

#[derive(Debug, Serialize)]
pub struct MigrationReport {
    pub source_release: String,
    pub source_snapshot: String,
    pub source_generator: String,
    pub destination_snapshot: String,
    pub cards: usize,
    pub slots: usize,
    pub legacy_executable_slots: usize,
    pub lowered_slots: usize,
    pub exported_slots: usize,
    pub exported_executable_slots: usize,
    pub exported_cards: usize,
    pub exported_base_only_cards: usize,
    pub exported_executable_cards: usize,
    pub exported_dialect_ops: usize,
    pub meets_coverage_gate: bool,
    declaration_audit: DeclarationAudit,
    source_opcode_slots: BTreeMap<String, usize>,
    source_rule_slots: BTreeMap<String, usize>,
    blocked_by: BTreeMap<String, usize>,
    slot_results: Vec<SlotResult>,
}

#[derive(Debug, Serialize)]
struct SlotResult {
    card: String,
    slot: String,
    revision: String,
    source_program_sha256: Option<String>,
    state: SlotState,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<Unsupported>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum SlotState {
    BaseRules,
    GenericIr,
    Blocked,
}

/// 输出可整体转译的卡牌。覆盖率和未覆盖槽位写入同一批次的报告。
pub fn migrate_v136(inputs: &MigrationInputs<'_>) -> Result<MigrationReport, MigrationError> {
    let release = read_legacy_release(inputs.legacy_db, inputs.legacy_release)?;
    let declaration_audit = read_declarations(inputs.legacy_project, &release)?;
    let catalog = open_catalog_read_only(inputs.catalog)?;
    let snapshot = read_snapshot_inputs(&catalog, inputs.snapshot)?;
    let mut dict = parse_schema_dict(&fs::read_to_string(inputs.dictionary)?)?;
    if snapshot.game_id != "riftbound" || dict.game_id != snapshot.game_id {
        return Err(MigrationError::Invalid(
            "V136 requires a Riftbound snapshot and dictionary".into(),
        ));
    }
    if release.snapshot_id != snapshot.snapshot_id {
        return Err(MigrationError::Invalid(format!(
            "V136 source snapshot {} differs from the V2 target {}",
            release.snapshot_id, snapshot.snapshot_id
        )));
    }
    let by_card = group_slots(&release.slots);
    let source_cards: BTreeSet<_> = by_card.keys().map(|id| (*id).to_owned()).collect();
    let gameplay: BTreeMap<_, _> = snapshot
        .cards
        .into_iter()
        .map(|card| (card.card_id.clone(), card))
        .collect();
    let snapshot_cards: BTreeSet<_> = gameplay.keys().cloned().collect();
    if source_cards != snapshot_cards {
        return Err(MigrationError::Invalid(format!(
            "snapshot card IDs differ (example source-only {:?}, target-only {:?})",
            source_cards.difference(&snapshot_cards).next(),
            snapshot_cards.difference(&source_cards).next(),
        )));
    }
    if dict.cards.iter().any(|card| !snapshot_cards.contains(card)) {
        return Err(MigrationError::Invalid(
            "dictionary names a card outside the snapshot".into(),
        ));
    }
    let recruit_template = match (gameplay.get(tokens::RECRUIT), by_card.get(tokens::RECRUIT)) {
        (Some(card), Some(slots)) if matches!(slots.as_slice(), [slot] if slot.status == "base_rules" && slot.instructions.is_empty()) => {
            tokens::check_recruit_base(&serde_json::from_str(&card.gameplay_payload_json)?)
        }
        _ => Err(Unsupported::new(
            "unit_token_templates",
            "Recruit must have one base-rules-only source slot",
        )),
    };
    dict.cards = snapshot_cards;
    validate_schema_dict(&dict).map_err(|error| MigrationError::Invalid(error.to_string()))?;
    let mut pin = catalog.prepare(
        "SELECT EXISTS (SELECT 1 FROM legacy_card_revision_map
         WHERE legacy_revision_id = ?1 AND card_id = ?2 AND gameplay_sha256 = ?3)",
    )?;
    for slot in &release.slots {
        let selected = &gameplay[&slot.card_id].gameplay_sha256;
        if !pin.query_row((&slot.revision_id, &slot.card_id, selected), |row| {
            row.get::<_, bool>(0)
        })? {
            return Err(MigrationError::Invalid(format!(
                "V136 slot {:?}/{:?} revision {} does not map to the effective V2 gameplay hash {}",
                slot.card_id, slot.slot, slot.revision_id, selected,
            )));
        }
    }

    let mut report = MigrationReport {
        source_release: release.release_id,
        source_snapshot: release.snapshot_id,
        source_generator: release.generator_version,
        destination_snapshot: snapshot.snapshot_id,
        cards: by_card.len(),
        slots: release.slots.len(),
        legacy_executable_slots: 0,
        lowered_slots: 0,
        exported_slots: 0,
        exported_executable_slots: 0,
        exported_cards: 0,
        exported_base_only_cards: 0,
        exported_executable_cards: 0,
        exported_dialect_ops: 0,
        meets_coverage_gate: false,
        declaration_audit,
        source_opcode_slots: BTreeMap::new(),
        source_rule_slots: BTreeMap::new(),
        blocked_by: BTreeMap::new(),
        slot_results: Vec::with_capacity(release.slots.len()),
    };
    let mut files = BTreeMap::new();
    for (id, slots) in by_card {
        let payload = serde_json::from_str(&gameplay[id].gameplay_payload_json)?;
        let mut card = CardBehaviorIR {
            card: id.to_owned(),
            play: None,
            static_abilities: Vec::new(),
            replacements: Vec::new(),
            effects: Vec::new(),
            subroutines: Vec::new(),
        };
        let start = report.slot_results.len();
        let mut complete = true;
        let mut executable = false;
        for slot in &slots {
            if slot.status == "executable" {
                executable = true;
                report.legacy_executable_slots += 1;
            }
            let (mut opcodes, mut rules) = (BTreeSet::new(), BTreeSet::new());
            for instruction in &slot.instructions {
                inventory(instruction, &mut opcodes, &mut rules);
            }
            tally(&mut report.source_opcode_slots, opcodes);
            tally(&mut report.source_rule_slots, rules);
            let state = lower_slot(slot, &payload, &recruit_template, &mut card);
            let (state, reason) = match state {
                Ok(state) => (state, None),
                Err(reason) => {
                    complete = false;
                    (SlotState::Blocked, Some(reason))
                }
            };
            report.slot_results.push(SlotResult {
                card: slot.card_id.clone(),
                slot: slot.slot.clone(),
                revision: slot.revision_id.clone(),
                source_program_sha256: slot.program_sha256.clone(),
                state,
                reason,
            });
        }
        if !complete {
            continue;
        }
        let yaml = serde_saphyr::to_string(&card)
            .map_err(|error| MigrationError::Invalid(error.to_string()))?;
        let parsed = parse_card_behavior(&yaml)?;
        let has_flow_route = card.play.as_ref().is_some_and(|play| {
            play.alt_routes
                .iter()
                .any(|route| route.id.as_deref() == Some(flow::FLOW_ROUTE_ID))
        });
        let keyword_projection = dict
            .pack_projection
            .as_ref()
            .and_then(|projection| projection.keyword_mask.as_ref());
        let validation = intrinsics::check(&payload, &slots, has_flow_route, keyword_projection)
            .and_then(|()| {
                validate_card_with_dictionary(&dict, &parsed)
                    .map_err(|error| Unsupported::new("typed_ir_validation", error.to_string()))
            });
        if let Err(reason) = validation {
            for result in &mut report.slot_results[start..] {
                result.state = SlotState::Blocked;
                result.reason = Some(reason.clone());
            }
            continue;
        }
        report.exported_cards += 1;
        report.exported_slots += report.slot_results.len() - start;
        report.exported_executable_slots += report.slot_results[start..]
            .iter()
            .filter(|result| matches!(result.state, SlotState::GenericIr))
            .count();
        if executable {
            report.exported_executable_cards += 1;
        } else {
            report.exported_base_only_cards += 1;
        }
        files.insert(card_file(id)?, yaml.into_bytes());
    }
    for slot in &report.slot_results {
        if let Some(reason) = &slot.reason {
            *report
                .blocked_by
                .entry(reason.mechanism.clone())
                .or_default() += 1;
        } else {
            report.lowered_slots += 1;
        }
    }
    report.meets_coverage_gate = report.exported_cards * 100 >= report.cards * 80
        && report.exported_slots * 100 >= report.slots * 80
        && report.exported_executable_slots * 100 >= report.legacy_executable_slots * 80
        && report.exported_dialect_ops <= 40;
    let mut coverage = serde_json::to_vec_pretty(&report)?;
    coverage.push(b'\n');
    files.insert(PathBuf::from("coverage.json"), coverage);
    write_candidate(inputs.output, files)?;
    Ok(report)
}

fn group_slots(slots: &[LegacySlot]) -> BTreeMap<&str, Vec<&LegacySlot>> {
    let mut cards = BTreeMap::<_, Vec<_>>::new();
    for slot in slots {
        cards.entry(slot.card_id.as_str()).or_default().push(slot);
    }
    cards
}

fn lower_slot(
    slot: &LegacySlot,
    gameplay: &Value,
    recruit_template: &Result<(), Unsupported>,
    card: &mut CardBehaviorIR,
) -> Result<SlotState, Unsupported> {
    if slot.status == "base_rules" && slot.instructions.is_empty() {
        return Ok(SlotState::BaseRules);
    }
    if slot.status != "executable" {
        return Err(Unsupported::new("source_status", &slot.status));
    }
    let (registrations, resolution): (Vec<_>, Vec<_>) =
        slot.instructions.iter().cloned().partition(|instruction| {
            matches!(
                instruction.get("op").and_then(Value::as_str),
                Some("RegisterAbility" | "RegisterInterceptor")
            )
        });
    if !registrations.is_empty() && !resolution.is_empty() {
        return Err(Unsupported::new(
            "mixed_registration_and_resolution",
            "the source slot contains both declarations and instructions in its execution sequence",
        ));
    }
    if !registrations.is_empty() {
        let prefix_metadata = prefix::check_prefix_slot(slot)?
            .then(|| without_metadata(slot, "reviewed_effect_requirements"));
        let metadata = prefix_metadata.as_ref().unwrap_or(&slot.metadata);
        if let Some(effect) = abilities::lower_verified_registration(
            metadata,
            &registrations,
            format!("{}-0", slot.slot),
        )? {
            card.effects.push(effect);
            return Ok(SlotState::GenericIr);
        }
        let mut registration_target = abilities::legacy_metadata_target(metadata, &registrations)?;
        spells::check_metadata(metadata, registration_target.is_some())?;
        for (index, instruction) in registrations.iter().enumerate() {
            abilities::lower_registration(
                metadata,
                gameplay,
                instruction,
                registration_target.take(),
                format!("{}-{index}", slot.slot),
                card,
            )?;
        }
    } else {
        let consumed = if slot.metadata.get("unit_token_templates").is_some() {
            tokens::check_recruit_producer(&slot.metadata, &resolution)?;
            recruit_template.clone()?;
            Some("unit_token_templates")
        } else if keywords::check_perfect_execution(&slot.metadata, &resolution).is_ok() {
            Some("reviewed_effect_requirements")
        } else {
            None
        };
        let verified_metadata = consumed.map(|field| without_metadata(slot, field));
        spells::lower_resolution(
            verified_metadata.as_ref().unwrap_or(&slot.metadata),
            &resolution,
            &slot.slot,
            card,
        )?;
    }
    Ok(SlotState::GenericIr)
}

fn without_metadata(slot: &LegacySlot, field: &str) -> Value {
    let mut fields = slot
        .metadata
        .as_object()
        .expect("audited source metadata")
        .clone();
    fields.remove(field);
    Value::Object(fields)
}

fn inventory(value: &Value, opcodes: &mut BTreeSet<String>, rules: &mut BTreeSet<String>) {
    match value {
        Value::Object(object) => {
            if let Some(opcode) = object.get("op").and_then(Value::as_str) {
                opcodes.insert(opcode.to_owned());
                if let Some(rule) = value.pointer("/args/rule").and_then(Value::as_str) {
                    rules.insert(rule.to_owned());
                }
            }
            for field in object.values() {
                inventory(field, opcodes, rules);
            }
        }
        Value::Array(values) => {
            for value in values {
                inventory(value, opcodes, rules);
            }
        }
        _ => {}
    }
}

fn tally(counts: &mut BTreeMap<String, usize>, keys: BTreeSet<String>) {
    for key in keys {
        *counts.entry(key).or_default() += 1;
    }
}

fn card_file(card: &str) -> Result<PathBuf, MigrationError> {
    let Some(slug) = card.strip_prefix("riftbound:") else {
        return Err(MigrationError::Invalid(format!(
            "invalid Riftbound card ID {card:?}"
        )));
    };
    if slug.is_empty()
        || !slug
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-' || c == b'_')
    {
        return Err(MigrationError::Invalid(format!(
            "invalid file slug for {card:?}"
        )));
    }
    Ok(PathBuf::from("cards").join(format!("{slug}.yaml")))
}

fn write_candidate(output: &Path, files: BTreeMap<PathBuf, Vec<u8>>) -> Result<(), MigrationError> {
    if output.try_exists()? {
        verify_candidate(output, &files)?;
        return Ok(());
    }
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let candidate = tempfile::tempdir_in(parent)?;
    fs::create_dir(candidate.path().join("cards"))?;
    for (path, bytes) in &files {
        fs::write(candidate.path().join(path), bytes)?;
    }
    fs::rename(candidate.path(), output)?;
    Ok(())
}

fn verify_candidate(
    output: &Path,
    files: &BTreeMap<PathBuf, Vec<u8>>,
) -> Result<(), MigrationError> {
    let root_files = fs::read_dir(output)?.count();
    let card_files = fs::read_dir(output.join("cards"))?.count();
    if root_files == 2 && card_files + 1 == files.len() {
        for (path, bytes) in files {
            if fs::read(output.join(path))? != *bytes {
                return Err(MigrationError::Invalid(format!(
                    "candidate differs: {}",
                    output.join(path).display()
                )));
            }
        }
        return Ok(());
    }
    Err(MigrationError::Invalid(format!(
        "candidate contains different files: {}",
        output.display()
    )))
}
