//! Resolve native CLI and test assets without probing a developer checkout.
//! The Python extension takes explicit paths from the Python asset resolver.

use std::{
    env, fs,
    path::{Component, Path, PathBuf},
};

use serde::Deserialize;
use sha2::{Digest, Sha256};

#[derive(Deserialize)]
struct Release {
    game_id: String,
    pack: Entry,
    #[serde(default)]
    evaluation_packs: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    path: PathBuf,
    sha256: String,
    usage: String,
}

#[derive(Clone, Copy)]
pub enum Pack {
    Tournament,
    Batch10,
}

impl Pack {
    fn variable(self) -> &'static str {
        match self {
            Self::Tournament => "TCG_PACK_PATH",
            Self::Batch10 => "TCG_B10_PACK_PATH",
        }
    }

    /// Explicit native inputs may be experimental packs outside the release.
    pub fn resolve(self, explicit: Option<PathBuf>) -> Result<PathBuf, String> {
        let root = env::var_os("TCG_DATA_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        if let Some(path) = explicit.or_else(|| env::var_os(self.variable()).map(PathBuf::from)) {
            if !path.is_file() {
                return Err(format!(
                    "missing explicit pack {} (TCG_DATA_DIR={root:?}, no release SHA-256 for override)",
                    path.display()
                ));
            }
            return Ok(path);
        }
        let root = root.ok_or_else(|| {
            format!(
                "set {} or TCG_DATA_DIR (currently unset) for manifests/riftbound/current.json",
                self.variable()
            )
        })?;
        self.resolve_release(&root)
            .map_err(|error| format!("{error} (TCG_DATA_DIR={})", root.display()))
    }

    fn resolve_release(self, root: &Path) -> Result<PathBuf, String> {
        let manifest = root.join("manifests/riftbound/current.json");
        let bytes =
            fs::read(&manifest).map_err(|error| format!("{}: {error}", manifest.display()))?;
        let release: Release = serde_json::from_slice(&bytes)
            .map_err(|error| format!("{}: {error}", manifest.display()))?;
        if release.game_id != "riftbound" {
            return Err(format!(
                "{}: expected game_id riftbound",
                manifest.display()
            ));
        }
        let entry = match self {
            Self::Tournament => release.pack,
            Self::Batch10 => {
                let mut entries = release
                    .evaluation_packs
                    .into_iter()
                    .filter(|e| e.usage == "holdout_evaluation_only");
                let entry = entries
                    .next()
                    .ok_or("missing holdout_evaluation_only pack")?;
                if entries.next().is_some() {
                    return Err("ambiguous evaluation pack, specify TCG_B10_PACK_PATH".to_owned());
                }
                entry
            }
        };
        if !entry
            .path
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
        {
            return Err(format!("invalid release path {}", entry.path.display()));
        }
        let path = root.join(entry.path);
        let expected = entry.sha256;
        let bytes = fs::read(&path)
            .map_err(|error| format!("{}: {error}, expected SHA-256 {expected}", path.display()))?;
        let actual = format!("{:x}", Sha256::digest(&bytes));
        if actual != expected {
            return Err(format!(
                "{}: expected SHA-256 {expected}, got {actual}",
                path.display()
            ));
        }
        Ok(path)
    }

    #[cfg(test)]
    pub(crate) fn fixture(self) -> Option<PathBuf> {
        use std::sync::OnceLock;
        // No local assets are required by the default source-only CI job.
        if env::var_os(self.variable()).is_none() && env::var_os("TCG_DATA_DIR").is_none() {
            return None;
        }
        static TRAIN: OnceLock<PathBuf> = OnceLock::new();
        static OOD: OnceLock<PathBuf> = OnceLock::new();
        let slot = match self {
            Self::Tournament => &TRAIN,
            Self::Batch10 => &OOD,
        };
        Some(
            slot.get_or_init(|| self.resolve(None).unwrap_or_else(|err| panic!("{err}")))
                .clone(),
        )
    }
}
