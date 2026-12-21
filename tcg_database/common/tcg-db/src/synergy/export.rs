//! 绑定冻结 `.tcgpak`（`pack_sha256`、`card_count`、同序 `card_ids`）的确定性 sidecar 导出与反序列化。

use std::{collections::BTreeMap, fs, path::Path};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tcg_pack::game_pack::{PackBytes, read_pack};

use super::{
    extract::{build_vocab, extract_all_signatures},
    matrix::{SynergyMatrixSummary, build_pairwise_matrix},
    model::{CardSignature, SynergyVocab},
    tables::{DialectOpSignaturesTable, IntentEventsTable},
};
use crate::{
    ir::{CardBehaviorIR, parse_card_behavior, validation::parse_schema_dict},
    pack_compiler::source_paths,
};

pub const SYNERGY_SIDECAR_MAGIC: &[u8; 8] = b"TCGSYN01";
pub const SYNERGY_SIDECAR_VERSION: u32 = 1;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SynergySidecarMeta {
    pub game_id: String,
    pub pack_sha256: String,
    pub card_count: u32,
    pub card_ids: Vec<String>,
    pub suppressed_rules_mask: Vec<u8>,
    pub has_escape_hatch: Vec<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SynergySummaryReport {
    pub summary: SynergyMatrixSummary,
    pub allowed_intent_events: BTreeMap<String, Vec<String>>,
}

#[derive(Clone, Debug)]
pub struct SynergyExportBundle {
    pub meta: SynergySidecarMeta,
    pub vocab: SynergyVocab,
    pub signatures: Vec<CardSignature>,
    pub matrix: Vec<u16>,
    pub report: SynergySummaryReport,
    pub sidecar_bytes: Vec<u8>,
}

fn hex_sha256(bytes: &[u8]) -> ([u8; 32], String) {
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    (digest, hex)
}

pub fn encode_sidecar_bytes(
    raw_sha256: [u8; 32],
    meta: &SynergySidecarMeta,
    matrix: &[u16],
) -> Result<Vec<u8>, String> {
    let n = meta.card_count as usize;
    if matrix.len() != n * n {
        return Err(format!(
            "matrix length {} != card_count^2 ({})",
            matrix.len(),
            n * n
        ));
    }
    let meta_json =
        serde_json::to_vec(meta).map_err(|e| format!("serialize sidecar header failed: {e}"))?;
    let meta_len =
        u32::try_from(meta_json.len()).map_err(|_| "sidecar header JSON too large".to_owned())?;

    let total_len = 8 + 4 + 32 + 4 + 4 + meta_json.len() + matrix.len() * 2;
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(SYNERGY_SIDECAR_MAGIC);
    out.extend_from_slice(&SYNERGY_SIDECAR_VERSION.to_le_bytes());
    out.extend_from_slice(&raw_sha256);
    out.extend_from_slice(&meta.card_count.to_le_bytes());
    out.extend_from_slice(&meta_len.to_le_bytes());
    out.extend_from_slice(&meta_json);
    for &cell in matrix {
        out.extend_from_slice(&cell.to_le_bytes());
    }
    Ok(out)
}

pub fn decode_sidecar_bytes(
    bytes: &[u8],
) -> Result<(SynergySidecarMeta, [u8; 32], Vec<u16>), String> {
    if bytes.len() < 52 {
        return Err("sidecar file too short".to_owned());
    }
    if &bytes[0..8] != SYNERGY_SIDECAR_MAGIC {
        return Err("invalid synergy sidecar magic".to_owned());
    }
    let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    if version != SYNERGY_SIDECAR_VERSION {
        return Err(format!("unsupported synergy sidecar version {version}"));
    }
    let raw_sha256: [u8; 32] = bytes[12..44].try_into().unwrap();
    let card_count = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    let meta_len = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
    let matrix_offset = 52usize
        .checked_add(meta_len)
        .ok_or_else(|| "sidecar header length overflow".to_owned())?;
    let expected_matrix_bytes = (card_count as usize)
        .checked_mul(card_count as usize)
        .and_then(|cells| cells.checked_mul(2))
        .ok_or_else(|| "sidecar matrix size overflow".to_owned())?;
    if bytes.len() != matrix_offset + expected_matrix_bytes {
        return Err(format!(
            "sidecar byte length {} != expected {}",
            bytes.len(),
            matrix_offset + expected_matrix_bytes
        ));
    }
    let meta: SynergySidecarMeta = serde_json::from_slice(&bytes[52..matrix_offset])
        .map_err(|e| format!("invalid sidecar meta JSON: {e}"))?;
    if meta.card_count != card_count || meta.card_ids.len() != card_count as usize {
        return Err("sidecar card_count mismatch in header JSON".to_owned());
    }
    let mut matrix = Vec::with_capacity((card_count as usize) * (card_count as usize));
    for &chunk in bytes[matrix_offset..].as_chunks::<2>().0 {
        matrix.push(u16::from_le_bytes(chunk));
    }
    Ok((meta, raw_sha256, matrix))
}

pub fn load_card_behaviors_dir(
    cards_input: &Path,
) -> Result<BTreeMap<String, CardBehaviorIR>, String> {
    let inputs = [cards_input];
    let paths = source_paths(&inputs).map_err(|e| format!("scan YAML directory failed: {e}"))?;
    if paths.is_empty() {
        return Err(format!(
            "no card YAML files found under {}",
            cards_input.display()
        ));
    }
    let mut map = BTreeMap::new();
    for path in paths {
        let raw = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let ir = parse_card_behavior(&raw).map_err(|e| format!("parse {}: {e}", path.display()))?;
        if map.insert(ir.card.clone(), ir).is_some() {
            return Err(format!(
                "duplicate card behavior definition in {}",
                path.display()
            ));
        }
    }
    Ok(map)
}

/// 从磁盘冻结 `.tcgpak` 与三份声明式规则文件导出完整协同 sidecar 与审计摘要。
pub fn export_synergy_from_files(
    pack_path: &Path,
    schema_dict_path: &Path,
    intent_events_path: &Path,
    dialect_ops_path: &Path,
    cards_dir: &Path,
) -> Result<SynergyExportBundle, String> {
    let raw_pack =
        fs::read(pack_path).map_err(|e| format!("read pack {}: {e}", pack_path.display()))?;
    let (raw_sha256, pack_sha256_hex) = hex_sha256(&raw_pack);
    let mut aligned = PackBytes::with_capacity(raw_pack.len());
    aligned.extend_from_slice(&raw_pack);
    let view =
        read_pack(&aligned).map_err(|e| format!("validate pack {}: {e}", pack_path.display()))?;

    let schema_raw = fs::read_to_string(schema_dict_path)
        .map_err(|e| format!("read {}: {e}", schema_dict_path.display()))?;
    let dict = parse_schema_dict(&schema_raw)
        .map_err(|e| format!("parse {}: {e}", schema_dict_path.display()))?;

    if view.header.game_id != dict.game_id {
        return Err(format!(
            "pack game_id '{}' != schema-dict game_id '{}'",
            view.header.game_id, dict.game_id
        ));
    }

    let ie_raw = fs::read_to_string(intent_events_path)
        .map_err(|e| format!("read {}: {e}", intent_events_path.display()))?;
    let intent_events = IntentEventsTable::parse_and_validate(&ie_raw, &dict)?;

    let dop_raw = fs::read_to_string(dialect_ops_path)
        .map_err(|e| format!("read {}: {e}", dialect_ops_path.display()))?;
    let dialect_ops =
        DialectOpSignaturesTable::parse_and_validate(&dop_raw, &dict, &intent_events)?;

    let behaviors = load_card_behaviors_dir(cards_dir)?;
    let vocab = build_vocab(&dict, Some(view.body));

    // 硬规则：任何 YAML 中的卡牌都不得含有未知 intent_kind 或未知 dialect_op（包括本快照全量 919 张卡审计）
    for (cid, ir) in &behaviors {
        if !vocab.card_ids.contains_key(cid) {
            return Err(format!(
                "card YAML '{cid}' does not match any CardDef in frozen pack {}",
                pack_path.display()
            ));
        }
        audit_ir_known_ops_and_intents(ir, &intent_events, &dialect_ops)?;
    }

    let signatures = extract_all_signatures(
        Some(view.body),
        &vocab,
        &intent_events,
        &dialect_ops,
        &behaviors,
        true,
    )?;

    let (matrix, summary) = build_pairwise_matrix(&signatures, &vocab, &pack_sha256_hex);

    let meta = SynergySidecarMeta {
        game_id: dict.game_id.clone(),
        pack_sha256: pack_sha256_hex,
        card_count: u32::try_from(signatures.len()).map_err(|_| "too many cards".to_owned())?,
        card_ids: signatures.iter().map(|s| s.card_id.clone()).collect(),
        suppressed_rules_mask: signatures.iter().map(|s| s.suppressed_rules_mask).collect(),
        has_escape_hatch: signatures.iter().map(|s| s.has_escape_hatch).collect(),
    };

    let sidecar_bytes = encode_sidecar_bytes(raw_sha256, &meta, &matrix)?;

    let mut allowed_intent_events = BTreeMap::new();
    for (intent, spec) in &intent_events.intents {
        let mut evs: Vec<String> = spec.all_events().map(str::to_owned).collect();
        evs.sort();
        evs.dedup();
        allowed_intent_events.insert(intent.clone(), evs);
    }

    Ok(SynergyExportBundle {
        meta,
        vocab,
        signatures,
        matrix,
        report: SynergySummaryReport {
            summary,
            allowed_intent_events,
        },
        sidecar_bytes,
    })
}

fn audit_ir_known_ops_and_intents(
    ir: &CardBehaviorIR,
    intent_events: &IntentEventsTable,
    dialect_ops: &DialectOpSignaturesTable,
) -> Result<(), String> {
    use crate::ir::{declarations::Effect, instructions::Instruction};

    fn walk(
        card_id: &str,
        body: &[Instruction],
        ie: &IntentEventsTable,
        dops: &DialectOpSignaturesTable,
    ) -> Result<(), String> {
        for inst in body {
            match inst {
                Instruction::EmitIntent { intent, .. } => {
                    let kind = serde_json::to_value(intent.as_ref())
                        .ok()
                        .and_then(|v| v.get("kind").and_then(|k| k.as_str()).map(str::to_owned))
                        .unwrap_or_default();
                    if !ie.intents.contains_key(&kind) {
                        return Err(format!(
                            "card '{card_id}' uses unregistered intent_kind '{kind}'"
                        ));
                    }
                }
                Instruction::DialectOp { op_id, .. } => {
                    if !dops.dialect_ops.contains_key(op_id) {
                        return Err(format!(
                            "card '{card_id}' uses unregistered dialect_op '{op_id}'"
                        ));
                    }
                }
                Instruction::ChooseMode { modes, .. } => {
                    for m in modes {
                        walk(card_id, &m.body, ie, dops)?;
                    }
                }
                Instruction::Branch {
                    then, otherwise, ..
                } => {
                    walk(card_id, then, ie, dops)?;
                    walk(card_id, otherwise, ie, dops)?;
                }
                Instruction::ForEach { body: sub, .. } => {
                    walk(card_id, sub, ie, dops)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    if let Some(play) = &ir.play
        && let Some(modes) = &play.modes
    {
        for opt in &modes.options {
            walk(&ir.card, &opt.body, intent_events, dialect_ops)?;
        }
    }
    for rep in &ir.replacements {
        walk(&ir.card, &rep.body, intent_events, dialect_ops)?;
    }
    for eff in &ir.effects {
        let body = match eff {
            Effect::ResolveWithPlayerTarget { body, .. }
            | Effect::Resolve { body, .. }
            | Effect::Triggered { body, .. }
            | Effect::Activated { body, .. } => body,
        };
        walk(&ir.card, body, intent_events, dialect_ops)?;
    }
    for sub in &ir.subroutines {
        walk(&ir.card, &sub.body, intent_events, dialect_ops)?;
    }
    Ok(())
}

/// 将导出结果落盘：写入二进制 sidecar、统计摘要 JSON 及可选签名明细 JSON。
pub fn write_synergy_outputs(
    bundle: &SynergyExportBundle,
    sidecar_path: &Path,
    summary_path: Option<&Path>,
    signatures_path: Option<&Path>,
) -> Result<(), String> {
    if let Some(parent) = sidecar_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    fs::write(sidecar_path, &bundle.sidecar_bytes)
        .map_err(|e| format!("write sidecar {}: {e}", sidecar_path.display()))?;

    if let Some(sum_path) = summary_path {
        if let Some(parent) = sum_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
        let mut json = serde_json::to_vec_pretty(&bundle.report)
            .map_err(|e| format!("serialize summary JSON: {e}"))?;
        json.push(b'\n');
        fs::write(sum_path, json)
            .map_err(|e| format!("write summary {}: {e}", sum_path.display()))?;
    }

    if let Some(sig_path) = signatures_path {
        if let Some(parent) = sig_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
        }
        let mut json = serde_json::to_vec_pretty(&bundle.signatures)
            .map_err(|e| format!("serialize signatures JSON: {e}"))?;
        json.push(b'\n');
        fs::write(sig_path, json)
            .map_err(|e| format!("write signatures {}: {e}", sig_path.display()))?;
    }
    Ok(())
}
