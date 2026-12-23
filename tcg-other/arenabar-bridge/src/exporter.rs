//! 先持久化可独立校验的成功产物，最后写入内核记录。失败不生成伪回放。
use crate::{
    Assets, Input,
    archive::{self, Row, digest},
    diagnostics::Diagnostics,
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
use tcg_pack::{ArchivedLegalityStatus, CardDefId, PackView};
use tcg_riftbound::duel::checkpoint;

pub struct Batch {
    pub root: PathBuf,
    pub resume: bool,
    pub snapshots: bool,
    pub ui: bool,
    pub allow_banned: bool,
    pub export_prefixes: bool,
    pub export_decks_dir: Option<PathBuf>,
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

/// 只用目录项或已校验的索引键定位文件，绝不跟随回放 JSON 中提供的路径。
fn verify_snapshots(
    dir: &Path,
    key: &str,
    game: &Replay,
    pack: &PackView<'_>,
    projection: checkpoint::ReplayProjection,
) -> Result<()> {
    let bytes = fs::read(dir.join(format!("{key}.json")))?;
    let index: Vec<Value> = serde_json::from_slice(&bytes)?;
    ensure!(
        game.verification.snapshot_index_sha256.as_deref() == Some(&digest(&bytes))
            && index.last().is_some_and(|f| {
                f["step"] == game.decisions.len()
                    && f["sha256"] == game.verification.checkpoint_sha256
            }),
        "snapshot index mismatch"
    );
    let mut last = 1;
    for frame in index {
        let step = frame["step"].as_u64().context("snapshot step")?;
        let file = format!("{key}_{step}.rbck");
        ensure!(
            step > last && frame["file"] == file,
            "invalid snapshot sequence"
        );
        last = step;
        let bytes = fs::read(dir.join(file))?;
        ensure!(
            digest(&bytes) == frame["sha256"],
            "snapshot digest mismatch"
        );
        checkpoint::restore_with_projection(pack, &bytes, projection)?;
    }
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
        let game = Replay::read(&bytes)?;
        let (result, projection) = driver::inspect_replay(pack, sha, &game, step)?;
        if step.is_none()
            && game.verification.snapshot_index_sha256.is_some()
            && let Some(games) = file.parent()
            && games.file_name().is_some_and(|s| s == "games")
        {
            let key = file
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.strip_suffix(".kernel_replay.json"))
                .context("invalid game file")?;
            ensure!(
                key == format!("{}_{}", game.series, game.slot),
                "game key mismatch"
            );
            verify_snapshots(
                &games.with_file_name("snapshots"),
                key,
                &game,
                pack,
                projection,
            )?;
        }
        Ok(result)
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
    fn completed(&self, row: &Row, assets: &Assets) -> Result<Replay> {
        let key = row.key();
        let bytes = fs::read(self.root.join(format!("games/{key}.kernel_replay.json")))?;
        let game = Replay::read(&bytes)?;
        if game.source_replay_sha256 != row.replay_sha256
            || game.source_summary_sha256 != row.summary_sha256
            || game.series != row.series
            || game.slot != row.slot
            || row.outcome != game.outcome
            || game.banlist_waived && !self.allow_banned
        {
            bail!("resume source or policy mismatch");
        }
        driver::verify(&assets.pack, &assets.sha, &game, None)?;
        if self.ui {
            let ui: Value =
                serde_json::from_slice(&fs::read(self.root.join(format!("ui/{key}.json")))?)?;
            if let Some((expected, files)) = crate::ui::seeded(&game, &assets.pack)? {
                ensure!(ui == expected, "resume UI mismatch");
                for (name, bytes) in files {
                    ensure!(
                        fs::read(self.root.join("ui/decks").join(name))? == bytes,
                        "resume UI deck mismatch"
                    );
                }
            } else if ui != crate::ui::export(&game) {
                bail!("resume UI mismatch");
            }
        }
        if self.snapshots {
            verify_snapshots(
                &self.root.join("snapshots"),
                &key,
                &game,
                &assets.pack,
                checkpoint::ReplayProjection::Explicit,
            )?;
        }
        Ok(game)
    }

    fn game(
        &self,
        assets: &Assets,
        row: &Row,
        input: &Input,
        physical: &mut Vec<CardDefId>,
        decks_out: &mut Option<[tcg_pack::DeckSpec; 2]>,
    ) -> Result<Value> {
        let key = row.key();
        let (r, t) = match row.read(&input.archive_dir) {
            Ok(pair) => pair,
            Err(e) => {
                return Ok(
                    json!({"status":"failed_setup","reason":"archive_validation","error":e.to_string()}),
                );
            }
        };
        let audit = assets.cards.audit(&r["initialSnapshot"]);
        *physical = audit.physical;
        if !audit.unmapped.is_empty() {
            return Ok(
                json!({"status":"failed_unmapped_card","reason":"unmapped_card","unmapped":audit.unmapped}),
            );
        }
        if self.resume
            && let Ok(game) = self.completed(row, assets)
        {
            if self.export_decks_dir.is_some() {
                *decks_out = Some(game.opening.canonical_decks());
            }
            return Ok(
                json!({"status":"skipped_resume","verified_steps":game.decisions.len(),
                "banlist_waived":game.banlist_waived, "banned_cards_present":game.banned_cards_present}),
            );
        }
        let mut diag = Diagnostic {
            capture_prefix: self.export_prefixes,
            capture_decks: self.export_decks_dir.is_some(),
            ..Diagnostic::default()
        };
        let (mut game, frames) = match driver::run(
            assets,
            row,
            &r,
            &t,
            self.snapshots,
            self.allow_banned,
            &mut diag,
        ) {
            Ok(g) => {
                *decks_out = diag.opening_decks.take();
                g
            }
            Err(e) => {
                *decks_out = diag.opening_decks.take();
                let mut prefix_steps = 0usize;
                if let Some(prefix) = diag.prefix_replay.take() {
                    prefix_steps = prefix.decisions.len();
                    let pbytes = serde_json::to_vec(&prefix)?;
                    atomic(
                        &self.root.join(format!("prefixes/{key}.kernel_replay.json")),
                        &pbytes,
                    )?;
                }
                let error = e.to_string();
                let reason = if diag.reason.is_empty() {
                    error.clone()
                } else {
                    diag.reason
                };
                return Ok(
                    json!({"status":diag.status,"reason":reason,"verified_steps":diag.verified,
                    "prefix_steps":prefix_steps,
                    "error":if reason=="banned_card"{None}else{Some(error)},"diagnostic":diag.detail}),
                );
            }
        };
        let entries: Vec<_> = frames
            .iter()
            .map(|f| driver::snapshot_entry(&key, f.step, f.turn, f.seat, &digest(&f.bytes)))
            .collect();
        let index = serde_json::to_vec(&entries)?;
        if self.snapshots {
            game.verification.snapshot_index_sha256 = Some(digest(&index));
        }
        let bytes = serde_json::to_vec(&game)?;
        // 重新反序列化，排除仅在内存中存在、未被记录的开局条件。
        if let Err(e) = driver::verify(&assets.pack, &assets.sha, &Replay::read(&bytes)?, None) {
            return Ok(
                json!({"status":"failed_state_divergence","reason":"independent_replay","error":e.to_string(),
                       "verified_steps":diag.verified,"diagnostic":diag.detail}),
            );
        }
        if self.snapshots {
            for f in frames {
                checkpoint::restore_with_projection(
                    &assets.pack,
                    &f.bytes,
                    checkpoint::ReplayProjection::Explicit,
                )?;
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
            "banlist_waived":game.banlist_waived,"banned_cards_present":game.banned_cards_present,
            "bridge_terminal_decline_steps":game.terminal_declines(),"verified_steps":game.decisions.len(),"scores":game.verification.final_scores,"winner":game.winner_seat,"sha256":digest(&bytes)}),
        )
    }

    pub fn run(&self, input: &Input, assets: &Assets) -> Result<Value> {
        let start = Instant::now();
        let pin = self.root.join("source.json");
        let mut source = json!({"index_sha256":digest(&fs::read(input.archive_dir.join("index.csv"))?),
            "pack_sha256":assets.sha, "allow_banned": self.allow_banned});
        if pin.exists() {
            let previous: Value = serde_json::from_slice(&fs::read(&pin)?)?;
            ensure!(
                previous["index_sha256"] == source["index_sha256"]
                    && previous["pack_sha256"] == source["pack_sha256"]
                    && previous["allow_banned"] == self.allow_banned,
                "output directory belongs to another archive, pack or banlist policy"
            );
        } else {
            ensure!(
                !self.root.join("games").exists()
                    || self.root.join("games").read_dir()?.next().is_none(),
                "unbound games directory; select a new --out-dir"
            );
            atomic(&pin, &serde_json::to_vec(&source)?)?;
        }
        for dir in ["games", "prefixes", "snapshots", "ui", "ui/decks"] {
            if (dir == "prefixes" && !self.export_prefixes)
                || (dir == "snapshots" && !self.snapshots)
                || (dir.starts_with("ui") && !self.ui)
            {
                continue;
            }
            let child = self.root.join(dir);
            ensure!(
                archive::output(&child, &input.archive_dir)? == child,
                "unexpected output junction"
            );
        }
        if let Some(decks_dir) = &self.export_decks_dir {
            archive::output(decks_dir, &input.archive_dir)?;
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
        let mut diagnostics = Diagnostics::new(assets)?;
        let mut standard_clean = 0usize;
        let mut with_banned_cards = 0usize;
        let mut verified_steps = 0usize;
        let mut prefix_games = 0usize;
        let mut prefix_steps_total = 0usize;
        let mut seen_decks = std::collections::BTreeSet::<String>::new();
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
                    let mut physical = Vec::new();
                    let mut decks_out = None;
                    let mut entry = if let Some(s) = skip {
                        json!({"status":s})
                    } else {
                        self.game(assets, row, input, &mut physical, &mut decks_out)
                            .with_context(|| row.key())?
                    };
                    if entry["status"].as_str().is_some_and(|s|s.starts_with("failed_")) && self.root.join(format!("games/{}.kernel_replay.json",row.key())).exists(){
                        bail!("{} no longer verifies; previous result preserved, select a fresh --out-dir",row.key())
                    }
                    entry["series"] = json!(row.series);
                    entry["slot"] = json!(row.slot);
                    entry["source_replay_sha256"] = json!(row.replay_sha256);
                    entry["outcome"] = json!(row.outcome);
                    Ok((entry, physical, decks_out, skip.is_none()))
                })
                .collect::<Result<Vec<_>>>()?;
            for (entry, physical, decks_out, included) in result {
                if let (Some(decks_dir), Some(pair)) = (&self.export_decks_dir, decks_out) {
                    for deck in pair {
                        let key_bytes = serde_json::to_vec(&deck.sections)?;
                        let hash = digest(&key_bytes);
                        let deck_id = format!("ab_{}", &hash[..12]);
                        if seen_decks.insert(deck_id.clone()) {
                            let target = decks_dir.join(format!("{deck_id}.json"));
                            if !target.exists() {
                                let payload = json!({"deck_id": deck_id, "deck": deck});
                                atomic(&target, &serde_json::to_vec_pretty(&payload)?)?;
                            }
                        }
                    }
                }
                if let Some(psteps) = entry["prefix_steps"].as_u64()
                    && psteps > 0
                {
                    prefix_games += 1;
                    prefix_steps_total += psteps as usize;
                }
                if included {
                    diagnostics.observe(&entry, &physical);
                    let present: std::collections::BTreeSet<_> = physical
                        .iter()
                        .filter(|id| {
                            matches!(
                                assets.pack.body.legality.cards[id.0 as usize].status,
                                ArchivedLegalityStatus::Banned
                            )
                        })
                        .map(|&id| assets.cards.slug(id))
                        .collect();
                    for card in present {
                        *bans.entry(card.to_owned()).or_default() += 1;
                    }
                }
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
                if status.starts_with("converted_") || status == "skipped_resume" {
                    if entry["banlist_waived"] == true {
                        with_banned_cards += 1;
                    } else {
                        standard_clean += 1;
                    }
                    verified_steps += entry["verified_steps"]
                        .as_u64()
                        .context("missing verified steps")?
                        as usize;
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
        atomic(
            &self.root.join("unimplemented_cards.json"),
            &serde_json::to_vec_pretty(&diagnostics.unimplemented_cards())?,
        )?;
        atomic(
            &self.root.join("divergence_summary.json"),
            &serde_json::to_vec_pretty(&diagnostics.divergence_summary())?,
        )?;
        source["standard_clean"] = json!(standard_clean);
        source["with_banned_cards"] = json!(with_banned_cards);
        atomic(&pin, &serde_json::to_vec_pretty(&source)?)?;
        let mut manifest = json!({"schema_version":2,"pack_sha256":assets.sha,"entries":rows.len(),"selected":selected,
            "allow_banned": self.allow_banned, "standard_clean":standard_clean,"with_banned_cards":with_banned_cards,
            "verified_steps":verified_steps,
            "bridge_terminal_declines":terminal_declines,"processed":processed,
            "counts":totals,"by_outcome":outcomes,"top_failures":reasons,"banned_games_by_card":bans});
        if self.export_prefixes {
            manifest["prefix_games"] = json!(prefix_games);
            manifest["prefix_steps"] = json!(prefix_steps_total);
        }
        if self.export_decks_dir.is_some() {
            manifest["exported_unique_decks"] = json!(seen_decks.len());
        }
        atomic(
            &self.root.join("manifest.json"),
            &serde_json::to_vec_pretty(&manifest)?,
        )?;
        // 计时仅随本次命令返回，确保两次完整导出可逐字节核验（含清单）。
        manifest["elapsed_seconds"] = json!(elapsed);
        manifest["games_per_second"] = json!(processed as f64 / elapsed);
        Ok(manifest)
    }
}
