//! Serialize checkpoint-anchored validation decisions and their audit evidence.

use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    path::Path,
};

use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::driver::AnchoredProof;

const DECISIONS_NAME: &str = "decisions.jsonl";
const EVIDENCE_NAME: &str = "evidence.json";

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Evidence {
    game: usize,
    segment: usize,
    decision: usize,
    actor: u8,
    raw_from: usize,
    source_raw: usize,
    checkpoint_raw: usize,
    ir_sha256: String,
    wire_path: Vec<[u64; 4]>,
}

struct Row {
    decision: Value,
    evidence: Evidence,
}

pub(crate) struct SegmentExport {
    rows: BTreeMap<(usize, usize, usize), Row>,
}

impl SegmentExport {
    pub(crate) fn new() -> Self {
        Self {
            rows: BTreeMap::new(),
        }
    }

    pub(crate) fn add(
        &mut self,
        ordinal: usize,
        segment: usize,
        anchored: &AnchoredProof,
        source_raw: usize,
    ) -> Result<(), String> {
        let checkpoint_raw = anchored
            .checkpoint_raw
            .ok_or("missing segment checkpoint")?;
        if !(anchored.raw_from < source_raw && source_raw <= checkpoint_raw) {
            return Err("segment decision source lies outside the anchored frame interval".into());
        }

        let decision = anchored.decision;
        let Entry::Vacant(entry) = self.rows.entry((ordinal, segment, decision)) else {
            return Err(format!(
                "duplicate segment decision ({ordinal}, {segment}, {decision})"
            ));
        };
        if anchored.error.is_some() {
            return Err("segment decision has a native proof error".into());
        }
        let proof = anchored
            .proof
            .as_ref()
            .ok_or("missing segment decision proof")?;
        let mut row = serde_json::to_value(proof.dataset_row(ordinal, decision)?)
            .map_err(|error| error.to_string())?;
        let fields = row
            .as_object_mut()
            .ok_or("segment decision row is not an object")?;
        if fields.len() != 4
            || !["game", "decision", "ir", "wirePath"]
                .iter()
                .all(|key| fields.contains_key(*key))
        {
            return Err("segment decision row has unexpected fields".into());
        }
        fields.insert("segment".into(), json!(segment));

        entry.insert(Row {
            decision: row,
            evidence: Evidence {
                game: ordinal,
                segment,
                decision,
                actor: proof.request_actor.ok_or("segment proof has no actor")?,
                raw_from: anchored.raw_from,
                source_raw,
                checkpoint_raw,
                ir_sha256: proof.ir_sha256.clone(),
                wire_path: proof.wire_path.clone(),
            },
        });
        Ok(())
    }

    pub(crate) fn finish(self, dir: &Path) -> Result<Value, String> {
        let decision_count = self.rows.len();
        let segment_count = self
            .rows
            .keys()
            .map(|&(game, segment, _)| (game, segment))
            .collect::<BTreeSet<_>>()
            .len();
        let mut decisions = Vec::new();
        let mut evidence = Vec::with_capacity(decision_count);
        for row in self.rows.into_values() {
            serde_json::to_writer(&mut decisions, &row.decision)
                .map_err(|error| error.to_string())?;
            decisions.push(b'\n');
            evidence.push(row.evidence);
        }
        let evidence = serde_json::to_vec(&evidence).map_err(|error| error.to_string())?;
        let manifest = json!({
            "path": DECISIONS_NAME,
            "evidencePath": EVIDENCE_NAME,
            "sha256": format!("{:x}", Sha256::digest(&decisions)),
            "evidenceSha256": format!("{:x}", Sha256::digest(&evidence)),
            "decisionCount": decision_count,
            "segmentCount": segment_count,
        });

        std::fs::create_dir_all(dir)
            .map_err(|error| format!("create {}: {error}", dir.display()))?;
        for (name, bytes) in [(DECISIONS_NAME, decisions), (EVIDENCE_NAME, evidence)] {
            let path = dir.join(name);
            crate::write_new(&path, bytes)
                .map_err(|error| format!("write {}: {error}", path.display()))?;
        }
        Ok(manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anchored() -> AnchoredProof {
        AnchoredProof {
            decision: 3,
            raw_from: 10,
            raw_target: 12,
            human_source_raw: Some(11),
            checkpoint_raw: Some(14),
            proof: None,
            error: None,
        }
    }

    #[test]
    fn only_a_source_after_the_start_and_through_the_checkpoint_is_eligible() {
        let mut exporter = SegmentExport::new();
        let proof = anchored();
        for source in [9, 10, 15] {
            let error = exporter.add(0, 1, &proof, source).unwrap_err();
            assert!(error.contains("outside the anchored frame interval"));
        }
        assert_eq!(
            exporter.add(0, 1, &proof, 14).unwrap_err(),
            "missing segment decision proof"
        );
        let mut proof = proof;
        proof.checkpoint_raw = None;
        assert_eq!(
            exporter.add(0, 1, &proof, 12).unwrap_err(),
            "missing segment checkpoint"
        );
        assert!(exporter.rows.is_empty());
    }

    #[test]
    fn duplicate_key_is_rejected_and_evidence_is_allowlisted() {
        let mut exporter = SegmentExport::new();
        let evidence = Evidence {
            game: 0,
            segment: 1,
            decision: 3,
            actor: 0,
            raw_from: 10,
            source_raw: 12,
            checkpoint_raw: 14,
            ir_sha256: "0".repeat(64),
            wire_path: vec![[0, 0, 0, 0]],
        };
        assert_eq!(
            serde_json::to_value(&evidence).unwrap(),
            json!({
                "game": 0,
                "segment": 1,
                "decision": 3,
                "actor": 0,
                "rawFrom": 10,
                "sourceRaw": 12,
                "checkpointRaw": 14,
                "irSha256": "0".repeat(64),
                "wirePath": [[0, 0, 0, 0]],
            }),
        );
        exporter.rows.insert(
            (0, 1, 3),
            Row {
                decision: Value::Null,
                evidence,
            },
        );
        assert_eq!(
            exporter.add(0, 1, &anchored(), 12).unwrap_err(),
            "duplicate segment decision (0, 1, 3)"
        );
        assert_eq!(exporter.rows.len(), 1);
    }
}
