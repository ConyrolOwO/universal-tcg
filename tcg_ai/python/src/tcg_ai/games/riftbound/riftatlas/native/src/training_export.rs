//! Publish closed-viewer proof rows once every checkpoint and input is verified.

use sha2::{Digest, Sha256};

use crate::driver::AnchoredProof;
use crate::review_dir;

const EXPORT_NAME: &str = "feat4-validation.jsonl";

#[derive(Default)]
pub(crate) struct TrainingExport {
    bytes: Vec<u8>,
    games: usize,
    decisions: usize,
}

impl TrainingExport {
    pub(crate) fn add(&mut self, ordinal: usize, proofs: &[AnchoredProof]) -> Result<(), String> {
        for item in proofs {
            let proof = item.proof.as_ref().ok_or("missing anchored proof")?;
            let row = proof.dataset_row(ordinal, item.decision)?;
            serde_json::to_writer(&mut self.bytes, &row).map_err(|error| error.to_string())?;
            self.bytes.push(b'\n');
        }
        self.games += 1;
        self.decisions += proofs.len();
        Ok(())
    }

    pub(crate) fn finish(self) -> Result<serde_json::Value, String> {
        let path = review_dir().join(EXPORT_NAME);
        if path.exists() {
            return Err(format!(
                "refusing to overwrite previous export {}",
                path.display()
            ));
        }
        if self.games == 0 {
            return Ok(serde_json::Value::Null);
        }
        let sha256 = format!("{:x}", Sha256::digest(&self.bytes));
        crate::write_new(&path, self.bytes)
            .map_err(|error| format!("write {}: {error}", path.display()))?;
        Ok(serde_json::json!({
            "path": EXPORT_NAME,
            "gameCount": self.games,
            "decisionCount": self.decisions,
            "sha256": sha256,
        }))
    }
}
