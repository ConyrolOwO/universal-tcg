//! 从冻结的旧发行提取可验证的强类型牌效，并报告未转译的槽位。

mod abilities;
mod accelerate;
mod accelerate_composition;
mod area_damage;
mod attachments;
mod battlefield_static;
mod board_activations;
mod board_activations_extra;
mod budget_spells;
mod combat_keywords;
mod combat_observers;
mod completed_play;
mod continuous;
mod counter_targets;
mod counters;
mod cull;
mod death_replacements;
mod delayed_observers;
mod delayed_subject_observers;
mod empower;
mod entry_discounts;
mod experience;
mod extra_turn;
mod flow;
mod gear_tokens;
mod hand;
mod hidden;
mod hidden_extra;
mod hidden_followups;
mod hidden_receipt;
mod hidden_spells;
mod hidden_units;
mod history_discounts;
mod hunt_batch;
mod instructions;
mod intrinsics;
mod keywords;
mod legion;
mod linked_exits;
mod modal_spells;
mod movement_extra;
mod mutual_damage;
mod ordered_pairs;
mod permanents;
mod phase_predicates;
mod player_targets_extra;
mod predict;
mod prefix;
mod ready_entry;
mod recycle_activations;
mod repeat;
mod repeat_extra;
mod resource_gear;
mod resource_permanents;
mod reviewed_ambush;
mod reviewed_bashful;
mod reviewed_board_abilities;
mod reviewed_board_effects;
mod reviewed_board_operations;
mod reviewed_burn;
mod reviewed_checked_costs;
mod reviewed_combat_support;
mod reviewed_control;
mod reviewed_death_sites;
mod reviewed_deploy_gear;
mod reviewed_gear_receipts;
mod reviewed_hand_recycle;
mod reviewed_hand_visibility;
mod reviewed_legend_resources;
mod reviewed_local_quote;
mod reviewed_play_phase;
mod reviewed_prefix_observations;
mod reviewed_score_and_entry;
mod reviewed_source_routes;
mod reviewed_strikes_and_runes;
mod reviewed_stun;
mod reviewed_trigger_composition;
mod reviewed_unit_destinations;
mod reviewed_zone_declaration;
mod score_observers;
mod source;
mod spell_observers;
mod spells;
mod temporary_tokens;
mod token_composition;
mod tokens;
mod trash_replay;
mod trigger_fees;
mod yaml_audit;

pub use yaml_audit::{
    EditorialAuditInputs, EditorialAuditReport, YamlAuditInputs, YamlAuditReport,
    audit_v136_editorial, audit_v136_yaml, describe_v136_yaml, describe_v136_yaml_cards,
    export_v136_yaml_ledger,
};

use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::{
    catalog::{CatalogError, open_catalog_read_only},
    ir::{
        CardBehaviorIR,
        declarations::Modifier,
        parse_card_behavior,
        validation::{parse_schema_dict, validate_card_with_dictionary, validate_schema_dict},
    },
    legacy::LegacyError,
    pack_compiler::{CompileError, SlotInspector},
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
    Compile(#[from] CompileError),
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
    pub exported_intrinsic_slots: usize,
    pub exported_dialect_slots: usize,
    pub archived_candidate_slots: usize,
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
    exported: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    archive_slots: Vec<String>,
    state: SlotState,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<Unsupported>,
}

#[derive(Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum SlotState {
    BaseRules,
    IntrinsicRules,
    GenericIr,
    DialectIr,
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
    let mut token_templates = [tokens::RECRUIT, tokens::MECH, tokens::TENTACLE]
        .into_iter()
        .map(|id| {
            let proof = match (gameplay.get(id), by_card.get(id)) {
                (Some(card), Some(slots))
                    if matches!(slots.as_slice(), [slot] if slot.status == "base_rules" && slot.instructions.is_empty()) =>
                {
                    tokens::check_plain_token_base(id, &serde_json::from_str(&card.gameplay_payload_json)?)
                }
                _ => Err(Unsupported::new("unit_token_templates", format!("{id} must have one base-rules-only source slot"))),
            };
            Ok::<_, MigrationError>((id, proof))
        })
        .collect::<Result<BTreeMap<_, _>, _>>()?;
    dict.cards = snapshot_cards;
    validate_schema_dict(&dict).map_err(|error| MigrationError::Invalid(error.to_string()))?;
    let inspector =
        SlotInspector::new(&dict).map_err(|error| MigrationError::Invalid(error.to_string()))?;
    let gold = resource_gear::GOLD;
    let gold_template = match (gameplay.get(gold), by_card.get(gold).map(Vec::as_slice)) {
        (Some(source), Some([slot])) => {
            let payload = serde_json::from_str(&source.gameplay_payload_json)?;
            verify_gold_template(&dict, &inspector, slot, &payload)
        }
        _ => Err(Unsupported::new(
            "gear_token_templates",
            "the resource token requires one frozen source slot",
        )),
    };
    token_templates.insert(gold, gold_template);
    let sand_soldier = repeat::SAND_SOLDIER;
    let sand_template = match (
        gameplay.get(sand_soldier),
        by_card.get(sand_soldier).map(Vec::as_slice),
    ) {
        (Some(source), Some([slot])) => {
            let payload = serde_json::from_str(&source.gameplay_payload_json)?;
            repeat::check_sand_soldier_base(slot, &payload)
        }
        _ => Err(Unsupported::new(
            "unit_token_templates",
            "the two-unit producer requires a frozen token source slot",
        )),
    };
    token_templates.insert(sand_soldier, sand_template);
    let bird = token_composition::BIRD;
    let bird_template = match (gameplay.get(bird), by_card.get(bird).map(Vec::as_slice)) {
        (Some(source), Some([slot])) => {
            let payload = serde_json::from_str(&source.gameplay_payload_json)?;
            token_composition::verify_bird_template(slot, &payload)
        }
        _ => Err(Unsupported::new(
            "unit_token_templates",
            "a Bird producer requires the exact frozen token slot",
        )),
    };
    token_templates.insert(bird, bird_template);
    let sprite = temporary_tokens::SPRITE;
    let sprite_template = match (gameplay.get(sprite), by_card.get(sprite).map(Vec::as_slice)) {
        (Some(source), Some([slot])) => {
            let payload = serde_json::from_str(&source.gameplay_payload_json)?;
            temporary_tokens::verify_sprite_template(slot, &payload)
        }
        _ => Err(Unsupported::new(
            "unit_token_templates",
            "a Sprite producer requires the exact frozen token slot",
        )),
    };
    token_templates.insert(sprite, sprite_template);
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
        exported_intrinsic_slots: 0,
        exported_dialect_slots: 0,
        archived_candidate_slots: 0,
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
    let mut used_dialect_ops = BTreeSet::new();
    for (id, slots) in by_card {
        let payload = serde_json::from_str(&gameplay[id].gameplay_payload_json)?;
        let attachment = match hunt_batch::lower_machete(&slots, &payload) {
            Ok(None) => attachments::lower(&slots, &payload),
            result => result,
        }
        .and_then(|attachment| {
            if attachment.is_some() {
                for dependency in attachments::dependencies(id) {
                    require_token_template(&token_templates, dependency)?;
                }
            }
            Ok(attachment)
        });
        let attachment_keywords = match &attachment {
            Ok(Some(attachment)) => attachment
                .static_abilities
                .iter()
                .flat_map(|ability| &ability.modifiers)
                .filter_map(|modifier| match modifier {
                    Modifier::AddKeyword { keyword, .. } => Some(keyword.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        };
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
        let mut declarations = BTreeMap::new();
        let mut card_dialect_ops = BTreeSet::new();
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
            let translated = match &attachment {
                Ok(Some(attachment))
                    if slot.slot == "rules" || slot.slot == attachment.static_source_slot =>
                {
                    if slot.slot == "rules" {
                        card.play.clone_from(&attachment.play);
                        card.effects.push(attachment.activation.clone());
                        card.effects.extend(attachment.on_play.iter().cloned());
                    }
                    if slot.slot == attachment.static_source_slot {
                        card.static_abilities
                            .extend(attachment.static_abilities.iter().cloned());
                        card.effects
                            .extend(attachment.granted_effects.iter().cloned());
                    }
                    Ok(SlotState::GenericIr)
                }
                Ok(Some(_)) => Err(Unsupported::new(
                    "attachment_slot",
                    "unknown slot within verified attachment",
                )),
                Ok(None) => lower_slot(slot, &payload, &token_templates, &mut card),
                Err(reason) => Err(reason.clone()),
            };
            let state = translated.and_then(|state| {
                let next = inspector
                    .executable(&card)
                    .map_err(|error| Unsupported::new("archive_lowering", error.to_string()))?;
                let emitted = trace_emitted(&declarations, &next)
                    .map_err(|error| Unsupported::new("archive_lowering", error.to_string()))?;
                declarations = next;
                let state = match (state, emitted.0.is_empty(), emitted.1.is_empty()) {
                    (SlotState::GenericIr, true, _) => SlotState::IntrinsicRules,
                    (SlotState::GenericIr, false, false) => SlotState::DialectIr,
                    (state, _, _) => state,
                };
                card_dialect_ops.extend(emitted.1);
                Ok((state, emitted.0))
            });
            let (state, archive_slots, reason) = match state {
                Ok((state, archive_slots)) => (state, archive_slots, None),
                Err(reason) => {
                    complete = false;
                    (SlotState::Blocked, Vec::new(), Some(reason))
                }
            };
            report.slot_results.push(SlotResult {
                card: slot.card_id.clone(),
                slot: slot.slot.clone(),
                revision: slot.revision_id.clone(),
                source_program_sha256: slot.program_sha256.clone(),
                exported: false,
                archive_slots,
                state,
                reason,
            });
        }
        if !complete {
            for result in &mut report.slot_results[start..] {
                result.archive_slots.clear();
            }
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
        let has_hidden_route = card
            .play
            .as_ref()
            .is_some_and(|play| play.concealed.is_some());
        let keyword_projection = dict
            .pack_projection
            .as_ref()
            .and_then(|projection| projection.keyword_mask.as_ref());
        let validation = intrinsics::check(
            &payload,
            &slots,
            has_flow_route,
            has_hidden_route,
            keyword_projection,
            &attachment_keywords,
        )
        .and_then(|()| {
            validate_card_with_dictionary(&dict, &parsed)
                .map_err(|error| Unsupported::new("typed_ir_validation", error.to_string()))
        })
        .and_then(|()| {
            let archived = inspector
                .executable(&parsed)
                .map_err(|error| Unsupported::new("archive_lowering", error.to_string()))?;
            if archived != declarations {
                return Err(Unsupported::new(
                    "archive_round_trip",
                    "declarations differ after reloading candidate YAML",
                ));
            }
            Ok(())
        });
        if let Err(reason) = validation {
            for result in &mut report.slot_results[start..] {
                result.state = SlotState::Blocked;
                result.reason = Some(reason.clone());
                result.archive_slots.clear();
            }
            continue;
        }
        report.exported_cards += 1;
        report.exported_slots += report.slot_results.len() - start;
        report.archived_candidate_slots += declarations.len().max(1);
        used_dialect_ops.extend(card_dialect_ops);
        for result in &mut report.slot_results[start..] {
            result.exported = true;
            if declarations.is_empty() {
                result.archive_slots.push("base".into());
            }
            match result.state {
                SlotState::GenericIr => report.exported_executable_slots += 1,
                SlotState::IntrinsicRules => report.exported_intrinsic_slots += 1,
                SlotState::DialectIr => report.exported_dialect_slots += 1,
                SlotState::BaseRules | SlotState::Blocked => {}
            }
        }
        if executable {
            report.exported_executable_cards += 1;
        } else {
            report.exported_base_only_cards += 1;
        }
        files.insert(card_file(id)?, yaml.into_bytes());
    }
    report.exported_dialect_ops = used_dialect_ops.len();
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

fn trace_emitted(
    prior: &BTreeMap<String, String>,
    current: &BTreeMap<String, String>,
) -> Result<(Vec<String>, BTreeSet<String>), serde_json::Error> {
    let mut slots = Vec::new();
    let mut dialect_ops = BTreeSet::new();
    for (name, ast) in current {
        if prior.get(name) != Some(ast) {
            slots.push(name.clone());
            collect_dialect_ops(&serde_json::from_str(ast)?, &mut dialect_ops);
        }
    }
    Ok((slots, dialect_ops))
}

fn collect_dialect_ops(value: &Value, ids: &mut BTreeSet<String>) {
    match value {
        Value::Object(object) => {
            if value["op"] == "dialect_op"
                && let Some(id) = value["op_id"].as_str()
            {
                ids.insert(id.to_owned());
            }
            for field in object.values() {
                collect_dialect_ops(field, ids);
            }
        }
        Value::Array(values) => {
            for field in values {
                collect_dialect_ops(field, ids);
            }
        }
        _ => {}
    }
}

fn lower_slot(
    slot: &LegacySlot,
    gameplay: &Value,
    token_templates: &BTreeMap<&str, Result<(), Unsupported>>,
    card: &mut CardBehaviorIR,
) -> Result<SlotState, Unsupported> {
    if slot.status == "base_rules" && slot.instructions.is_empty() {
        return Ok(SlotState::BaseRules);
    }
    if slot.status != "executable" {
        return Err(Unsupported::new("source_status", &slot.status));
    }
    if slot.card_id == token_composition::BIRD {
        require_token_template(token_templates, token_composition::BIRD)?;
        return Ok(SlotState::IntrinsicRules);
    }
    if token_composition::lower(slot, gameplay, token_templates, card)? {
        return Ok(SlotState::GenericIr);
    }
    if temporary_tokens::lower(slot, gameplay, token_templates, card)?
        || budget_spells::lower(slot, gameplay, card)?
        || cull::lower(slot, gameplay, card)?
        || accelerate_composition::lower(slot, gameplay, token_templates, card)?
    {
        return Ok(SlotState::GenericIr);
    }
    if let Some(effects) = phase_predicates::lower(slot, gameplay)? {
        card.effects.extend(effects);
        return Ok(SlotState::GenericIr);
    }
    if let Some(effect) = player_targets_extra::lower(slot, gameplay)? {
        card.effects.push(effect);
        return Ok(SlotState::GenericIr);
    }
    if let Some(effect) = score_observers::lower(slot, gameplay)? {
        if score_observers::requires_recruit(slot) {
            require_token_template(token_templates, tokens::RECRUIT)?;
        }
        card.effects.push(effect);
        return Ok(SlotState::GenericIr);
    }
    if let Some(state) = hunt_batch::lower(slot, gameplay, card)? {
        return Ok(match state {
            hunt_batch::LoweredHunt::Generic => SlotState::GenericIr,
            hunt_batch::LoweredHunt::Intrinsic => SlotState::IntrinsicRules,
        });
    }
    if board_activations_extra::lower(slot, gameplay, card)? {
        for token in board_activations_extra::dependencies(slot) {
            require_token_template(token_templates, token)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if recycle_activations::lower(slot, gameplay, card)? {
        for token in recycle_activations::dependencies(slot) {
            require_token_template(token_templates, token)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if let Some(ability) = battlefield_static::lower(slot, gameplay)? {
        card.static_abilities.push(ability);
        return Ok(SlotState::GenericIr);
    }
    if let Some(effect) = resource_gear::lower_gold(slot, gameplay)? {
        card.effects.push(effect);
        return Ok(SlotState::GenericIr);
    }
    if let Some(effect) = gear_tokens::lower(slot, gameplay)? {
        require_token_template(token_templates, resource_gear::GOLD)?;
        card.effects.push(effect);
        return Ok(SlotState::GenericIr);
    }
    if hidden_spells::lower(slot, gameplay, card)? || hidden_units::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if movement_extra::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if reviewed_trigger_composition::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if reviewed_board_effects::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if reviewed_board_operations::lower(slot, gameplay, card)? {
        if let Some(token) = reviewed_board_operations::token(slot) {
            require_token_template(token_templates, token)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if reviewed_burn::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if reviewed_checked_costs::lower(slot, gameplay, card)?
        || reviewed_control::lower(slot, gameplay, card)?
        || reviewed_legend_resources::lower(slot, gameplay, card)?
        || reviewed_local_quote::lower(slot, gameplay, card)?
        || reviewed_prefix_observations::lower(slot, gameplay, card)?
        || reviewed_source_routes::lower(slot, gameplay, card)?
        || reviewed_strikes_and_runes::lower(slot, gameplay, card)?
        || reviewed_stun::lower(slot, gameplay, card)?
        || reviewed_zone_declaration::lower(slot, gameplay, card)?
        || reviewed_combat_support::lower(slot, gameplay, card)?
        || reviewed_death_sites::lower(slot, gameplay, token_templates, card)?
        || reviewed_gear_receipts::lower(slot, gameplay, card)?
        || reviewed_hand_visibility::lower(slot, gameplay, token_templates, card)?
        || reviewed_unit_destinations::lower(slot, gameplay, card)?
        || reviewed_hand_recycle::lower(slot, gameplay, card)?
        || reviewed_ambush::lower(slot, gameplay, card)?
    {
        return Ok(SlotState::GenericIr);
    }
    if reviewed_board_abilities::lower(slot, gameplay, card)? {
        if slot.card_id == "riftbound:noxian-drummer" {
            require_token_template(token_templates, tokens::RECRUIT)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if reviewed_deploy_gear::lower(slot, gameplay, card)? {
        if let Some(token) = reviewed_deploy_gear::required_token(slot) {
            require_token_template(token_templates, token)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if reviewed_bashful::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if let Some(effect) = reviewed_score_and_entry::lower(slot, gameplay)? {
        card.effects.push(effect);
        return Ok(SlotState::GenericIr);
    }
    if let Some(effects) = reviewed_play_phase::lower(slot, gameplay)? {
        if reviewed_play_phase::requires_gold(slot) {
            require_token_template(token_templates, resource_gear::GOLD)?;
        }
        card.effects.extend(effects);
        return Ok(SlotState::GenericIr);
    }
    if counter_targets::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if ordered_pairs::lower(slot, gameplay, card)? || mutual_damage::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if history_discounts::lower(slot, gameplay, card)?
        || resource_permanents::lower(slot, gameplay, card)?
    {
        return Ok(SlotState::GenericIr);
    }
    if legion::lower(slot, gameplay, card)? {
        if legion::requires_recruit(slot) {
            require_token_template(token_templates, tokens::RECRUIT)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if empower::lower(slot, gameplay, card)? {
        for token in empower::dependencies(slot) {
            require_token_template(token_templates, token)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if entry_discounts::lower(slot, gameplay, card)? {
        for token in entry_discounts::dependencies(slot) {
            require_token_template(token_templates, token)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if hidden_extra::lower(slot, gameplay, card)? {
        if hidden_extra::requires_gold(slot) {
            require_token_template(token_templates, resource_gear::GOLD)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if hidden_followups::lower(slot, gameplay, card)? {
        if hidden_followups::requires_gold(slot) {
            require_token_template(token_templates, resource_gear::GOLD)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if hidden_receipt::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if death_replacements::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if extra_turn::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if delayed_observers::lower(slot, gameplay, card)?
        || delayed_subject_observers::lower(slot, gameplay, card)?
    {
        return Ok(SlotState::GenericIr);
    }
    if trash_replay::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if modal_spells::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if repeat_extra::lower(slot, gameplay, card)?
        || repeat::lower_verified(slot, gameplay, token_templates, card)?
    {
        return Ok(SlotState::GenericIr);
    }
    if experience::level::lower_slot(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if let Some(effects) = experience::activations::lower(slot, gameplay)? {
        card.effects.extend(effects);
        return Ok(SlotState::GenericIr);
    }
    if board_activations::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if spell_observers::lower(slot, gameplay, card)? {
        return Ok(SlotState::GenericIr);
    }
    if let Some(effects) = combat_observers::lower(slot, gameplay)? {
        card.effects.extend(effects);
        return Ok(SlotState::GenericIr);
    }
    if let Some(effects) = trigger_fees::lower(slot, gameplay)? {
        if trigger_fees::requires_gold(slot) {
            require_token_template(token_templates, resource_gear::GOLD)?;
        }
        card.effects.extend(effects);
        return Ok(SlotState::GenericIr);
    }
    if linked_exits::lower(slot, gameplay, card)? {
        if linked_exits::requires_gold(slot) {
            require_token_template(token_templates, resource_gear::GOLD)?;
        }
        return Ok(SlotState::GenericIr);
    }
    if let Some(effect) = abilities::lower_bloodharbor(slot, gameplay)? {
        require_token_template(token_templates, resource_gear::GOLD)?;
        card.effects.push(effect);
        return Ok(SlotState::GenericIr);
    }
    if let Some(abilities) = continuous::lower_continuous(slot, gameplay)? {
        card.static_abilities.extend(abilities);
        return Ok(SlotState::GenericIr);
    }
    if let Some(play) = ready_entry::lower_ready_entry(slot, gameplay)? {
        if card.play.is_some() {
            return Err(Unsupported::new(
                "play_spec",
                "a preceding source slot already declared play",
            ));
        }
        card.play = Some(play);
        return Ok(SlotState::GenericIr);
    }
    let area_metadata = area_damage::verified_metadata(slot)?;
    let combat_tape = combat_keywords::lower_combat_keywords(slot, gameplay)?;
    if combat_tape.as_ref().is_some_and(Vec::is_empty) {
        return Ok(SlotState::IntrinsicRules);
    }
    if let Some((play, effect)) = experience::lower(slot, gameplay)? {
        if let Some(play) = play {
            if card.play.is_some() {
                return Err(Unsupported::new(
                    "play_spec",
                    "a preceding source slot already declared play",
                ));
            }
            card.play = Some(play);
        }
        card.effects.push(effect);
        return Ok(SlotState::GenericIr);
    }
    let accelerated = accelerate::lower_accelerate(slot)?;
    let (metadata, instructions) = match accelerated {
        Some(accelerated) => {
            if card.play.is_some() {
                return Err(Unsupported::new(
                    "play_spec",
                    "a preceding source slot already declared play",
                ));
            }
            card.play = Some(accelerated.play);
            if accelerated.instructions.is_empty() {
                return Ok(SlotState::GenericIr);
            }
            (Some(accelerated.metadata), accelerated.instructions)
        }
        None => (
            None,
            combat_tape.unwrap_or_else(|| slot.instructions.clone()),
        ),
    };
    let (registrations, resolution): (Vec<_>, Vec<_>) =
        instructions.into_iter().partition(|instruction| {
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
        let verified_metadata = if metadata.is_some() {
            metadata
        } else if prefix::check_prefix_slot(slot)? {
            Some(without_metadata(slot, "reviewed_effect_requirements"))
        } else {
            permanents::verified_metadata(slot)?
        };
        let metadata = verified_metadata.as_ref().unwrap_or(&slot.metadata);
        if let Some((token, effect)) =
            tokens::lower_fixed_deathknell(metadata, &registrations, format!("{}-0", slot.slot))?
        {
            require_token_template(token_templates, token)?;
            card.effects.push(effect);
            return Ok(SlotState::GenericIr);
        }
        if let Some(effect) = completed_play::lower(
            slot,
            metadata,
            &registrations,
            &format!("{}-{}", slot.slot, registrations.len() - 1),
        )? {
            for (index, instruction) in registrations[..registrations.len() - 1].iter().enumerate()
            {
                abilities::lower_registration(
                    metadata,
                    gameplay,
                    instruction,
                    None,
                    format!("{}-{index}", slot.slot),
                    card,
                )?;
            }
            card.effects.push(effect);
            return Ok(SlotState::GenericIr);
        }
        if let Some(effect) = abilities::lower_verified_registration(
            slot,
            metadata,
            &registrations,
            format!("{}-0", slot.slot),
        )? {
            if let Some(token) = abilities::verified_activation_token(metadata, &registrations) {
                require_token_template(token_templates, token)?;
            }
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
            let token = tokens::check_token_spell(&slot.metadata, &resolution)?;
            require_token_template(token_templates, token)?;
            Some("unit_token_templates")
        } else if keywords::check_perfect_execution(&slot.metadata, &resolution).is_ok() {
            Some("reviewed_effect_requirements")
        } else {
            None
        };
        let verified_metadata = consumed
            .map(|field| without_metadata(slot, field))
            .or(area_metadata);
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

fn require_token_template(
    templates: &BTreeMap<&str, Result<(), Unsupported>>,
    token: &str,
) -> Result<(), Unsupported> {
    templates.get(token).cloned().unwrap_or_else(|| {
        Err(Unsupported::new(
            "unit_token_templates",
            format!("missing verified token definition {token:?}"),
        ))
    })
}

fn verify_gold_template(
    dict: &crate::ir::validation::SchemaDict,
    inspector: &SlotInspector<'_>,
    slot: &LegacySlot,
    payload: &Value,
) -> Result<(), Unsupported> {
    let effect = resource_gear::lower_gold(slot, payload)?.ok_or_else(|| {
        Unsupported::new(
            "gear_token_templates",
            "missing the resource token activation",
        )
    })?;
    let card = CardBehaviorIR {
        card: slot.card_id.clone(),
        play: None,
        static_abilities: Vec::new(),
        replacements: Vec::new(),
        effects: vec![effect],
        subroutines: Vec::new(),
    };
    let projection = dict
        .pack_projection
        .as_ref()
        .and_then(|projection| projection.keyword_mask.as_ref());
    intrinsics::check(payload, &[slot], false, false, projection, &[])?;
    validate_card_with_dictionary(dict, &card)
        .map_err(|error| Unsupported::new("gear_token_templates", error.to_string()))?;
    let declarations = inspector
        .executable(&card)
        .map_err(|error| Unsupported::new("gear_token_templates", error.to_string()))?;
    if declarations.len() != 1 {
        return Err(Unsupported::new(
            "gear_token_templates",
            "expected one executable token declaration",
        ));
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_attributes_changed_declarations_and_nested_dialect_ops_to_the_source_slot() {
        let prior = BTreeMap::from([("effect:first".into(), "{}".into())]);
        let mut current = prior.clone();
        current.insert(
            "effect:second".into(),
            r#"{"body":[{"op":"branch","then":[{"op":"dialect_op","op_id":"custom"}]}]}"#.into(),
        );
        current.insert("static:third".into(), "{}".into());
        let (slots, dialect_ops) = trace_emitted(&prior, &current).unwrap();
        assert_eq!(slots, ["effect:second", "static:third"]);
        assert_eq!(dialect_ops, BTreeSet::from(["custom".into()]));
        assert!(trace_emitted(&current, &current).unwrap().0.is_empty());
    }
}
