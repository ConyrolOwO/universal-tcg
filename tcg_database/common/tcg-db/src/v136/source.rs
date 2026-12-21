use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::MigrationError;
use crate::legacy::open_legacy_read_only;

const GENERATOR: &str = "riftbound-effects-v136";
const STATUSES: [&str; 4] = ["base_rules", "compiled", "executable", "review_required"];

#[derive(Debug)]
pub(super) struct LegacyRelease {
    pub release_id: String,
    pub snapshot_id: String,
    pub generator_version: String,
    pub slots: Vec<LegacySlot>,
}

// The field order matches V1's sorted-key canonical catalog encoding.
#[derive(Debug, Serialize)]
pub(super) struct LegacySlot {
    pub card_id: String,
    pub instructions: Vec<Value>,
    pub metadata: Value,
    pub program_sha256: Option<String>,
    pub revision_id: String,
    pub slot: String,
    pub source_text: String,
    pub status: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReleaseManifest {
    manifest_version: u32,
    dsl_version: u32,
    snapshot_id: String,
    generator_version: String,
    catalog_sha256: String,
    cards: usize,
    slots: usize,
    status_counts: BTreeMap<String, usize>,
    cards_by_status: BTreeMap<String, usize>,
}

/// Read and verify the precise V1 release and its pinned gameplay revisions.
pub(super) fn read_legacy_release(
    path: &Path,
    release_id: &str,
) -> Result<LegacyRelease, MigrationError> {
    let mut db = open_legacy_read_only(path)?;
    let tx = db.transaction()?;
    let (game_id, snapshot_id, generator_version, manifest_json): (String, String, String, String) =
        tx.query_row(
            "SELECT s.game_id, r.snapshot_id, r.generator_version, r.manifest_json
             FROM effect_program_releases AS r JOIN rule_snapshots AS s USING(snapshot_id)
             WHERE r.release_id = ?1",
            [release_id],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )?;
    let manifest: ReleaseManifest = serde_json::from_str(&manifest_json)?;
    if game_id != "riftbound"
        || generator_version != GENERATOR
        || manifest.generator_version != generator_version
        || manifest.snapshot_id != snapshot_id
        || manifest.manifest_version != 1
        || manifest.dsl_version != 1
        || sha256(manifest_json.as_bytes()) != release_id
    {
        return Err(invalid(format!("旧牌效发行身份或清单无效 {release_id}")));
    }

    let mut slots = Vec::new();
    let mut statuses: BTreeMap<_, (usize, BTreeSet<String>)> = STATUSES
        .map(|status| (status, (0, BTreeSet::new())))
        .into_iter()
        .collect();
    let mut cards = BTreeSet::new();
    {
        let mut stmt = tx.prepare(
            "SELECT p.card_id, p.revision_id, p.slot, p.status, p.source_text,
                    p.instructions_json, p.metadata_json, p.program_sha256,
                    p.snapshot_id, s.revision_id
             FROM effect_programs AS p
             LEFT JOIN snapshot_cards AS s ON s.snapshot_id = p.snapshot_id AND s.card_id = p.card_id
             WHERE p.release_id = ?1
             ORDER BY p.card_id COLLATE BINARY, p.slot COLLATE BINARY",
        )?;
        let mut rows = stmt.query([release_id])?;
        while let Some(row) = rows.next()? {
            let instructions_json: String = row.get(5)?;
            let metadata_json: String = row.get(6)?;
            let slot = LegacySlot {
                card_id: row.get(0)?,
                revision_id: row.get(1)?,
                slot: row.get(2)?,
                status: row.get(3)?,
                source_text: row.get(4)?,
                instructions: serde_json::from_str(&instructions_json)?,
                metadata: serde_json::from_str(&metadata_json)?,
                program_sha256: row.get(7)?,
            };
            let row_snapshot: String = row.get(8)?;
            let pinned_revision: Option<String> = row.get(9)?;
            let expected_sha256 = (!slot.instructions.is_empty())
                .then(|| serde_json::to_vec(&slot.instructions).map(|encoded| sha256(&encoded)))
                .transpose()?;
            if row_snapshot != snapshot_id
                || pinned_revision.as_deref() != Some(slot.revision_id.as_str())
                || slot.slot.is_empty()
                || !slot.metadata.is_object()
                || expected_sha256 != slot.program_sha256
                || (slot.status == "executable" && expected_sha256.is_none())
            {
                return Err(invalid(format!(
                    "旧牌效槽位的快照、修订、结构或程序摘要无效 {}/{}",
                    slot.card_id, slot.slot
                )));
            }
            let (count, status_cards) = statuses
                .get_mut(slot.status.as_str())
                .ok_or_else(|| invalid(format!("旧牌效槽位状态无效 {}", slot.status)))?;
            *count += 1;
            status_cards.insert(slot.card_id.clone());
            cards.insert(slot.card_id.clone());
            slots.push(slot);
        }
    }
    let pinned_count: i64 = tx.query_row(
        "SELECT COUNT(*) FROM snapshot_cards WHERE snapshot_id = ?1",
        params![snapshot_id],
        |row| row.get(0),
    )?;
    if slots.is_empty()
        || slots.len() != manifest.slots
        || cards.len() != manifest.cards
        || usize::try_from(pinned_count).ok() != Some(cards.len())
        || statuses
            .iter()
            .map(|(&status, (count, _))| (status, *count))
            .collect::<BTreeMap<_, _>>()
            != manifest
                .status_counts
                .iter()
                .map(|(status, &count)| (status.as_str(), count))
                .collect()
        || statuses
            .iter()
            .map(|(&status, (_, cards))| (status, cards.len()))
            .collect::<BTreeMap<_, _>>()
            != manifest
                .cards_by_status
                .iter()
                .map(|(status, &count)| (status.as_str(), count))
                .collect()
        || sha256(&serde_json::to_vec(&slots)?) != manifest.catalog_sha256
    {
        return Err(invalid(format!("旧牌效槽位与发行清单不一致 {release_id}")));
    }
    tx.commit()?;
    Ok(LegacyRelease {
        release_id: release_id.to_owned(),
        snapshot_id,
        generator_version,
        slots,
    })
}

#[derive(Debug, Serialize)]
pub struct DeclarationAudit {
    pub reviewed: DeclarationFileAudit,
    pub shared: DeclarationFileAudit,
}

#[derive(Debug, Serialize)]
pub struct DeclarationFileAudit {
    pub file: &'static str,
    pub sha256: String,
    pub entries: usize,
    pub matched_entries: usize,
    pub used_entries: usize,
    pub embedded_exact: usize,
    pub unused: Vec<DeclarationPin>,
    pub unmatched: Vec<DeclarationPin>,
}

#[derive(Debug, Eq, Ord, PartialEq, PartialOrd, Serialize)]
pub struct DeclarationPin {
    pub card_id: String,
    pub slot: String,
    pub revision_id: String,
    pub introduced: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DeclarationDocument {
    schema: u32,
    effects: Vec<Value>,
}

#[derive(Clone, Copy)]
enum DeclarationKind {
    Reviewed,
    Shared,
}

/// Audit the legacy declaration files against the existing compiled release.
pub(super) fn read_declarations(
    project: &Path,
    release: &LegacyRelease,
) -> Result<DeclarationAudit, MigrationError> {
    let slots: BTreeMap<_, _> = release
        .slots
        .iter()
        .map(|slot| {
            (
                (
                    slot.card_id.as_str(),
                    slot.slot.as_str(),
                    slot.revision_id.as_str(),
                ),
                slot,
            )
        })
        .collect();
    let reviewed = audit_file(
        project,
        "tcg_data/effects/riftbound_effect_declarations.json",
        DeclarationKind::Reviewed,
        &slots,
    )?;
    let shared = audit_file(
        project,
        "tcg_data/effects/riftbound_shared_declarations.json",
        DeclarationKind::Shared,
        &slots,
    )?;
    Ok(DeclarationAudit { reviewed, shared })
}

fn audit_file(
    project: &Path,
    file: &'static str,
    kind: DeclarationKind,
    slots: &BTreeMap<(&str, &str, &str), &LegacySlot>,
) -> Result<DeclarationFileAudit, MigrationError> {
    let bytes = fs::read(project.join(file))?;
    let document: DeclarationDocument = serde_json::from_slice(&bytes)?;
    if document.schema != 1 || document.effects.is_empty() {
        return Err(invalid(format!("旧声明文件版本或内容无效 {file}")));
    }
    let mut audit = DeclarationFileAudit {
        file,
        sha256: sha256(&bytes),
        entries: document.effects.len(),
        matched_entries: 0,
        used_entries: 0,
        embedded_exact: 0,
        unused: Vec::new(),
        unmatched: Vec::new(),
    };
    let mut entries = BTreeMap::new();
    for (index, entry) in document.effects.iter().enumerate() {
        let pin = declaration_pin(entry, kind)
            .ok_or_else(|| invalid(format!("旧声明定位字段无效 {file} effects[{index}]")))?;
        if entries.insert(pin, entry).is_some() {
            return Err(invalid(format!("旧声明重复 {file} effects[{index}]")));
        }
    }

    let mut verified = BTreeSet::new();
    for slot in slots.values() {
        let compiler = slot.metadata.get("compiler").and_then(Value::as_str);
        let (selected, introduced) = match kind {
            DeclarationKind::Reviewed => {
                let selected = compiler == Some("reviewed_effects")
                    || slot.metadata.get("reviewed_effect_introduced").is_some();
                let introduced = slot.metadata["reviewed_effect_introduced"].as_u64();
                (selected, introduced)
            }
            DeclarationKind::Shared => {
                let embedded = slot.metadata.get("shared_declaration");
                let selected = compiler == Some("shared_declaration") || embedded.is_some();
                let introduced = embedded.and_then(|entry| entry["introduced"].as_u64());
                (selected, introduced)
            }
        };
        if !selected {
            continue;
        }
        let pin = DeclarationPin {
            card_id: slot.card_id.clone(),
            slot: slot.slot.clone(),
            revision_id: slot.revision_id.clone(),
            introduced,
        };
        let entry = entries.get(&pin).ok_or_else(|| {
            invalid(format!(
                "已用旧声明缺少匹配文件条目 {file} {}/{}",
                pin.card_id, pin.slot
            ))
        })?;
        let exact = match kind {
            // The reviewed compiler retained the selected version and projected identity.
            DeclarationKind::Reviewed => entry["identity"].as_object().is_some_and(|identity| {
                identity
                    .iter()
                    .all(|(key, value)| slot.metadata.get(key) == Some(value))
            }),
            DeclarationKind::Shared => slot.metadata.get("shared_declaration") == Some(*entry),
        };
        if !exact || entry["source_sha256"].as_str() != Some(&sha256(slot.source_text.as_bytes())) {
            return Err(invalid(format!(
                "已用旧声明的源码摘要或编译元数据不一致 {file} {}/{}",
                pin.card_id, pin.slot
            )));
        }
        verified.insert(pin);
        audit.embedded_exact += usize::from(matches!(kind, DeclarationKind::Shared));
    }

    audit.used_entries = verified.len();
    for (pin, _) in entries {
        let key = (
            pin.card_id.as_str(),
            pin.slot.as_str(),
            pin.revision_id.as_str(),
        );
        if slots.contains_key(&key) {
            audit.matched_entries += 1;
            if !verified.contains(&pin) {
                audit.unused.push(pin);
            }
        } else {
            audit.unmatched.push(pin);
        }
    }
    Ok(audit)
}

fn declaration_pin(entry: &Value, kind: DeclarationKind) -> Option<DeclarationPin> {
    let introduced = entry.get("introduced").map(Value::as_u64);
    Some(DeclarationPin {
        card_id: entry["card_id"].as_str()?.to_owned(),
        slot: match kind {
            DeclarationKind::Reviewed => "rules",
            DeclarationKind::Shared => entry["slot"].as_str()?,
        }
        .to_owned(),
        revision_id: entry["revision_id"].as_str()?.to_owned(),
        introduced: match (kind, introduced) {
            (_, Some(Some(version))) => Some(version),
            (DeclarationKind::Shared, None) => None,
            _ => return None,
        },
    })
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn invalid(message: String) -> MigrationError {
    MigrationError::Invalid(message)
}
