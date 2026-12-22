//! 只读归档。索引常驻内存，完整 JSON 仅保留当前工作线程正在处理的一局。
use anyhow::{Context, Result, bail, ensure};
use serde::{
    Deserialize,
    de::{self, MapAccess, Visitor},
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::BufReader,
    path::{Path, PathBuf},
};

pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Deserialize, Debug)]
pub struct Row {
    pub series: String,
    pub slot: String,
    pub outcome: String,
    pub format: String,
    duplicate_replay: u8,
    directory: String,
    pub replay_sha256: String,
    pub summary_sha256: String,
    event_count: usize,
}
impl Row {
    pub fn key(&self) -> String {
        format!("{}_{}", self.series, self.slot)
    }
    pub fn skip(&self, outcomes: &[String]) -> Option<&'static str> {
        if self.duplicate_replay != 0 {
            Some("skipped_duplicate")
        } else if !self.slot.starts_with('G') {
            Some("skipped_extra")
        } else if self.outcome == "walkover" {
            Some("skipped_walkover")
        } else if !matches!(self.outcome.as_str(), "played" | "concession") {
            Some("skipped_no_outcome")
        } else if !outcomes.contains(&self.outcome) {
            Some("skipped_outcome")
        } else {
            None
        }
    }
    pub fn initial(&self, root: &Path) -> Result<Value> {
        // 读到 initialSnapshot 右括号就停止，不分配 events。完整哈希在 convert 校验。
        struct Prefix<'a>(&'a mut Option<Value>);
        impl<'de> Visitor<'de> for Prefix<'_> {
            type Value = Value;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("replay object")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Value, M::Error> {
                while let Some(k) = map.next_key::<String>()? {
                    if k == "initialSnapshot" {
                        *self.0 = Some(map.next_value()?);
                        return Err(de::Error::custom("snapshot complete"));
                    }
                    map.next_value::<de::IgnoredAny>()?;
                }
                Err(de::Error::missing_field("initialSnapshot"))
            }
        }
        let file = fs::File::open(root.join(&self.directory).join("replay.json"))?;
        let mut de = serde_json::Deserializer::from_reader(BufReader::with_capacity(65536, file));
        use serde::Deserializer;
        let mut snapshot = None;
        let result = de.deserialize_map(Prefix(&mut snapshot));
        match snapshot {
            Some(value) => Ok(value),
            None => Ok(result?),
        }
    }
    pub fn read(&self, root: &Path) -> Result<(Value, Value)> {
        let dir = root.join(&self.directory);
        let read = |file: &str, sha: &str| -> Result<Value> {
            let data = fs::read(dir.join(file))?;
            ensure!(digest(&data) == sha, "{file} sha256 mismatch");
            Ok(serde_json::from_slice(&data)?)
        };
        let r = read("replay.json", &self.replay_sha256)?;
        let t = read("summary.json", &self.summary_sha256)?;
        let m = &t["meta"];
        ensure!(
            r["replaySchemaVersion"] == 2
                && r["format"] == "classic"
                && m["recordScope"] == "full"
                && m["replaySchemaVersion"] == 2
                && !r["matchSeed"].is_null()
                && r["matchSeed"] == m["matchSeed"],
            "unsupported schema, scope, format or seed"
        );
        let events = r["events"].as_array().context("events missing")?;
        ensure!(
            self.event_count == events.len()
                && events.iter().enumerate().all(|(n, e)| e["sequence"] == n),
            "event sequence/count mismatch"
        );
        ensure!(t["commands"].is_array(), "commands missing");
        Ok((r, t))
    }
}
pub fn index(root: &Path) -> Result<Vec<Row>> {
    let mut unique = HashSet::new();
    let mut result = vec![];
    for row in csv::Reader::from_path(root.join("index.csv"))?.deserialize::<Row>() {
        let row = row?;
        let valid = |s: &str, ch: char| {
            s.len() > 1 && s.starts_with(ch) && s[1..].bytes().all(|b| b.is_ascii_digit())
        };
        let hash = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        ensure!(
            valid(&row.series, 'M')
                && (valid(&row.slot, 'G') || row.slot == "extra")
                && row.directory.trim_end_matches('/')
                    == format!("records/{}/{}", row.series, row.slot)
                && matches!(
                    row.outcome.as_str(),
                    "played" | "concession" | "walkover" | "no_outcome" | ""
                )
                && matches!(row.format.as_str(), "bo1" | "bo3" | "")
                && hash(&row.replay_sha256)
                && hash(&row.summary_sha256)
                && unique.insert(row.key()),
            "unsafe or duplicate index key"
        );
        result.push(row);
    }
    Ok(result)
}

/// 拒绝仓库、原始归档及其目录联接，创建前先检查最近的既有祖先。
pub fn output(path: &Path, archive: &Path) -> Result<PathBuf> {
    let root = archive.canonicalize()?;
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap();
    let path = std::path::absolute(path)?;
    let check = |p: &Path| -> Result<()> {
        let p = p.canonicalize()?;
        if p.starts_with(&root)
            || repo.canonicalize().is_ok_and(|r| p.starts_with(r))
            || p.ancestors().any(|a| {
                a.join(".git").exists()
                    || a.join("index.csv").is_file() && a.join("records").is_dir()
            })
        {
            bail!("output must be outside any repository and archive");
        }
        Ok(())
    };
    check(
        path.ancestors()
            .find(|a| a.exists())
            .context("output parent")?,
    )?;
    fs::create_dir_all(&path)?;
    check(&path)?;
    path.canonicalize().map_err(Into::into)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn skipped_slots_do_not_consume_conversion_quota() {
        let mut row = Row {
            series: "M12345".into(),
            slot: "extra".into(),
            outcome: "played".into(),
            format: "bo1".into(),
            duplicate_replay: 0,
            directory: String::new(),
            replay_sha256: String::new(),
            summary_sha256: String::new(),
            event_count: 0,
        };
        let outcomes = vec!["played".into()];
        assert_eq!(row.skip(&outcomes), Some("skipped_extra"));
        row.slot = "G01".into();
        row.duplicate_replay = 1;
        assert_eq!(row.skip(&outcomes), Some("skipped_duplicate"));
        row.duplicate_replay = 0;
        assert_eq!(row.skip(&outcomes), None);
        for (outcome, reason) in [
            ("walkover", "skipped_walkover"),
            ("", "skipped_no_outcome"),
            ("concession", "skipped_outcome"),
        ] {
            row.outcome = outcome.into();
            assert_eq!(row.skip(&outcomes), Some(reason));
        }
    }
    #[test]
    fn refuses_repository_and_archive_even_before_creating_output() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let temp = std::env::temp_dir();
        assert!(output(&root.join("should-not-exist"), &temp).is_err());
        assert!(output(&temp.join("should-not-exist"), &temp).is_err());
    }
}
