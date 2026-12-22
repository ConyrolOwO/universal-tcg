//! 先持久化可独立校验的成功产物，最后写入内核记录。失败不生成伪回放。
use crate::{
    Assets, Input,
    archive::{self, Row, digest},
    driver::{self, Diagnostic, Replay},
};
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};
use tcg_riftbound::duel::checkpoint;

pub struct Batch {
    pub root: PathBuf,
    pub resume: bool,
    pub snapshots: bool,
    pub ui: bool,
}

fn atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut f = fs::File::create_new(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(())
}

pub fn inspect(
    pack: &tcg_pack::PackView<'_>,
    sha: &str,
    path: &Path,
    step: Option<usize>,
) -> Result<()> {
    let one = |file: &Path| -> Result<Value> {
        let bytes = fs::read(file)?;
        if file.extension().is_some_and(|s| s == "rbck") {
            ensure!(step.is_none(), "--step requires a kernel replay");
            let s = checkpoint::restore(pack, &bytes)?;
            return Ok(
                json!({"restored":true,"turn":s.duel().turn().turn(),"active":s.duel().turn().active().index(),"sha256":digest(&bytes)}),
            );
        }
        let game: Replay = serde_json::from_slice(&bytes)?;
        driver::verify(pack, sha, &game, step)
    };
    if !path.is_dir() {
        println!("{}", one(path)?);
        return Ok(());
    }
    let mut files = vec![];
    for entry in path.read_dir()? {
        let p = entry?.path();
        if p.file_name().is_some_and(|s| {
            s.to_string_lossy().ends_with(".kernel_replay.json")
                || s.to_string_lossy().ends_with(".rbck")
        }) {
            files.push(p)
        }
    }
    files.sort();
    ensure!(!files.is_empty(), "no replay or checkpoint files");
    let failed: Vec<_> = files
        .par_iter()
        .filter_map(|p| {
            one(p).err().map(
                |e| json!({"file":p.file_name().unwrap().to_string_lossy(),"error":e.to_string()}),
            )
        })
        .collect();
    println!(
        "{}",
        json!({"files":files.len(),"passed":files.len()-failed.len(),"failed":failed})
    );
    ensure!(failed.is_empty(), "verification failed");
    Ok(())
}

impl Batch {
    fn completed(&self, row: &Row, assets: &Assets) -> bool {
        let key = row.key();
        let valid = || -> Result<bool> {
            let bytes = fs::read(self.root.join(format!("games/{key}.kernel_replay.json")))?;
            let game: Replay = serde_json::from_slice(&bytes)?;
            if game.source_replay_sha256 != row.replay_sha256
                || game.source_summary_sha256 != row.summary_sha256
                || game.series != row.series
                || game.slot != row.slot
                || row.outcome != game.outcome
            {
                return Ok(false);
            }
            driver::verify(&assets.pack, &assets.sha, &game, None)?;
            if self.ui {
                let ui: Value =
                    serde_json::from_slice(&fs::read(self.root.join(format!("ui/{key}.json")))?)?;
                if let Some((expected, files)) = crate::ui::seeded(&game, &assets.pack)? {
                    if ui != expected {
                        return Ok(false);
                    }
                    for (name, bytes) in files {
                        if fs::read(self.root.join("ui/decks").join(name))? != bytes {
                            return Ok(false);
                        }
                    }
                } else if ui != crate::ui::export(&game) {
                    return Ok(false);
                }
            }
            if self.snapshots {
                let index: Vec<Value> = serde_json::from_slice(&fs::read(
                    self.root.join(format!("snapshots/{key}.json")),
                )?)?;
                if index.last().is_none_or(|f| {
                    f["step"] != game.decisions.len()
                        || f["sha256"] != game.verification.checkpoint_sha256
                }) || game.verification.snapshot_index_sha256.as_deref()
                    != Some(&digest(&serde_json::to_vec(&index)?))
                {
                    return Ok(false);
                }
                for f in index {
                    let step = f["step"].as_u64().context("snapshot step")?;
                    let bytes = fs::read(self.root.join(format!("snapshots/{key}_{step}.rbck")))?;
                    if f["file"] != format!("{key}_{step}.rbck") || digest(&bytes) != f["sha256"] {
                        return Ok(false);
                    }
                    checkpoint::restore(&assets.pack, &bytes)?;
                }
            }
            Ok(true)
        };
        valid().unwrap_or(false)
    }

    fn game(&self, assets: &Assets, row: &Row, input: &Input) -> Result<Value> {
        let key = row.key();
        if self.resume && self.completed(row, assets) {
            return Ok(json!({"status":"skipped_resume"}));
        }
        let (r, t) = match row.read(&input.archive_dir) {
            Ok(pair) => pair,
            Err(e) => {
                return Ok(
                    json!({"status":"failed_setup","reason":"archive_validation","error":e.to_string()}),
                );
            }
        };
        let audit = assets.cards.audit(&r["initialSnapshot"]);
        if !audit.unmapped.is_empty() {
            return Ok(
                json!({"status":"failed_unmapped_card","reason":"unmapped_card","unmapped":audit.unmapped}),
            );
        }
        let mut diag = Diagnostic::default();
        let (mut game, frames) = match driver::run(assets, row, &r, &t, self.snapshots, &mut diag) {
            Ok(g) => g,
            Err(e) => {
                let error = e.to_string();
                let reason = if diag.reason.is_empty() {
                    error.clone()
                } else {
                    diag.reason
                };
                return Ok(
                    json!({"status":diag.status,"reason":reason,"verified_steps":diag.verified,
                    "error":if reason=="banned_card"{None}else{Some(error)},"diagnostic":diag.detail}),
                );
            }
        };
        let entries:Vec<_>=frames.iter().map(|f|json!({"file":format!("{key}_{}.rbck",f.step),"step":f.step,"turn":f.turn,"seat":f.seat,"sha256":digest(&f.bytes)})).collect();
        let index = serde_json::to_vec(&entries)?;
        if self.snapshots {
            game.verification.snapshot_index_sha256 = Some(digest(&index));
        }
        let bytes = serde_json::to_vec(&game)?;
        // 重新反序列化，排除仅在内存中存在、未被记录的开局条件。
        if let Err(e) = driver::verify(
            &assets.pack,
            &assets.sha,
            &serde_json::from_slice(&bytes)?,
            None,
        ) {
            return Ok(
                json!({"status":"failed_state_divergence","reason":"independent_replay","error":e.to_string()}),
            );
        }
        if self.snapshots {
            for f in frames {
                checkpoint::restore(&assets.pack, &f.bytes)?;
                let file = format!("{key}_{}.rbck", f.step);
                atomic(&self.root.join("snapshots").join(&file), &f.bytes)?;
            }
            atomic(&self.root.join(format!("snapshots/{key}.json")), &index)?;
        }
        if self.ui {
            let ui = if let Some((value, files)) = crate::ui::seeded(&game, &assets.pack)? {
                for (name, bytes) in files {
                    atomic(&self.root.join("ui/decks").join(name), &bytes)?
                }
                value
            } else {
                crate::ui::export(&game)
            };
            atomic(
                &self.root.join(format!("ui/{key}.json")),
                &serde_json::to_vec(&ui)?,
            )?;
        }
        atomic(
            &self.root.join(format!("games/{key}.kernel_replay.json")),
            &bytes,
        )?;
        Ok(
            json!({"status":if row.outcome=="played"{"converted_played_exact"}else{"converted_conceded_exact"},
            "bridge_terminal_decline_steps":game.terminal_declines(),"verified_steps":game.decisions.len(),"scores":game.verification.final_scores,"winner":game.winner_seat,"sha256":digest(&bytes)}),
        )
    }

    pub fn run(&self, input: &Input, assets: &Assets) -> Result<Value> {
        let start = Instant::now();
        let pin = self.root.join("source.json");
        let source = json!({"index_sha256":digest(&fs::read(input.archive_dir.join("index.csv"))?),"pack_sha256":assets.sha});
        if pin.exists() {
            ensure!(
                serde_json::from_slice::<Value>(&fs::read(pin)?)? == source,
                "output directory belongs to another archive or pack"
            );
        } else {
            ensure!(
                !self.root.join("games").exists()
                    || self.root.join("games").read_dir()?.next().is_none(),
                "unbound games directory; select a new --out-dir"
            );
            atomic(&pin, &serde_json::to_vec(&source)?)?;
        }
        for dir in ["games", "snapshots", "ui", "ui/decks"] {
            if (dir == "snapshots" && !self.snapshots) || (dir.starts_with("ui") && !self.ui) {
                continue;
            }
            let child = self.root.join(dir);
            ensure!(
                archive::output(&child, &input.archive_dir)? == child,
                "unexpected output junction"
            );
        }
        let mut rows = vec![];
        let mut selected = 0;
        let defaults = vec!["played".to_string(), "concession".to_string()];
        let outcomes = if input.outcomes.is_empty() {
            &defaults
        } else {
            &input.outcomes
        };
        for row in archive::index(&input.archive_dir)? {
            if input.limit.is_some_and(|n| selected >= n) {
                break;
            }
            if input.series.as_ref().is_some_and(|s| s != &row.series) {
                continue;
            }
            let skip = row.skip(outcomes);
            if skip.is_none() {
                selected += 1
            }
            rows.push((row, skip));
        }
        if rows.is_empty() {
            bail!("no archive entries matched")
        }
        let mut totals = BTreeMap::<String, usize>::new();
        let mut terminal_declines = 0;
        let mut reasons = BTreeMap::<String, usize>::new();
        let mut bans = BTreeMap::<String, usize>::new();
        let mut outcomes = BTreeMap::<String, BTreeMap<String, usize>>::new();
        let tmp = self.root.join(format!("report.{}.tmp", std::process::id()));
        let mut report = std::io::BufWriter::new(fs::File::create_new(&tmp)?);
        for chunk in rows.chunks(128) {
            let result = chunk
                .par_iter()
                .map(|(row, skip)| {
                    let mut entry = if let Some(s) = skip {
                        json!({"status":s})
                    } else {
                        self.game(assets, row, input).with_context(|| row.key())?
                    };
                    if entry["status"].as_str().is_some_and(|s|s.starts_with("failed_")) && self.root.join(format!("games/{}.kernel_replay.json",row.key())).exists(){
                        bail!("{} no longer verifies; previous result preserved, select a fresh --out-dir",row.key())
                    }
                    entry["series"] = json!(row.series);
                    entry["slot"] = json!(row.slot);
                    entry["source_replay_sha256"] = json!(row.replay_sha256);
                    entry["outcome"] = json!(row.outcome);
                    Ok(entry)
                })
                .collect::<Result<Vec<_>>>()?;
            for entry in result {
                terminal_declines += entry["bridge_terminal_decline_steps"]
                    .as_array()
                    .map_or(0, Vec::len);
                let status = entry["status"].as_str().unwrap();
                *totals.entry(status.into()).or_default() += 1;
                *outcomes
                    .entry(entry["outcome"].as_str().unwrap().into())
                    .or_default()
                    .entry(status.into())
                    .or_default() += 1;
                if let Some(reason) = entry["reason"].as_str() {
                    *reasons.entry(reason.into()).or_default() += 1
                }
                if let Some(cards) = entry["diagnostic"]["banned"].as_array() {
                    for card in cards {
                        *bans.entry(card.as_str().unwrap().into()).or_default() += 1
                    }
                }
                serde_json::to_writer(&mut report, &entry)?;
                writeln!(report)?;
            }
            report.flush()?;
        }
        drop(report);
        fs::rename(tmp, self.root.join("report.jsonl"))?;
        let mut reasons: Vec<_> = reasons.into_iter().collect();
        reasons.sort_by_key(|x| std::cmp::Reverse(x.1));
        reasons.truncate(10);
        let elapsed = start.elapsed().as_secs_f64();
        let processed = selected - totals.get("skipped_resume").copied().unwrap_or(0);
        for k in [
            "converted_played_exact",
            "converted_conceded_exact",
            "failed_setup",
            "failed_unmapped_card",
            "failed_action_mismatch",
            "failed_state_divergence",
        ] {
            totals.entry(k.into()).or_default();
        }
        let manifest = json!({"schema_version":1,"pack_sha256":assets.sha,"entries":rows.len(),"selected":selected,
            "bridge_terminal_declines":terminal_declines,"processed":processed,"elapsed_seconds":elapsed,"games_per_second":processed as f64/elapsed,
            "counts":totals,"by_outcome":outcomes,"top_failures":reasons,"banned_games_by_card":bans});
        atomic(
            &self.root.join("manifest.json"),
            &serde_json::to_vec_pretty(&manifest)?,
        )?;
        Ok(manifest)
    }
}
