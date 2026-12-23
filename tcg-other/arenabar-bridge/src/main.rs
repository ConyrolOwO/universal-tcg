//! ArenaBar v2 → 冻结版 Riftbound 权威内核。
#![forbid(unsafe_code)]
mod archive;
mod card_map;
mod diagnostics;
mod driver;
mod exporter;
mod intent;
mod kernel_setup;
mod state;
mod ui;

use anyhow::{Context, Result, ensure};
use card_map::CardMap;
use clap::{Args, Parser, Subcommand};
use rayon::prelude::*;
use serde_json::json;
use std::{collections::BTreeMap, fs, path::PathBuf, time::Instant};
use tcg_pack::{PackBytes, PackView};

#[derive(Parser)]
#[command(version, about = "Offline ArenaBar v2 replay verification")]
struct Cli {
    #[command(subcommand)]
    command: Command,
    #[arg(long, global = true, env = "ARENABAR_PACK")]
    pack: Option<PathBuf>,
    #[arg(long, global = true, env = "ARENABAR_PACK_SHA256")]
    pack_sha256: Option<String>,
    #[arg(long, global = true, env = "ARENABAR_UI_CATALOG")]
    ui_catalog: Option<PathBuf>,
    #[arg(long,global=true,default_value_t=6,value_parser=clap::value_parser!(u16).range(1..=128))]
    threads: u16,
}
#[derive(Subcommand)]
enum Command {
    /// Scan deck lists only, including extra slots and duplicates unless filtered.
    AuditCards(Input),
    /// Convert full games and emit a per-game audit report.
    Convert {
        #[command(flatten)]
        input: Input,
        #[arg(long, env = "ARENABAR_OUT_DIR")]
        out_dir: PathBuf,
        #[arg(long)]
        resume: bool,
        #[arg(long)]
        export_snapshots: bool,
        #[arg(long)]
        export_ui_replay: bool,
        /// Offline replay only. Waive Banned cards, preserving every other deck rule.
        #[arg(long)]
        allow_banned: bool,
        /// Also export state-diff-verified prefix replays for games that diverge mid-way.
        #[arg(long)]
        export_prefixes: bool,
        /// Export deduplicated canonical BO1 human deck JSONs for all setup-passing games.
        #[arg(long)]
        export_decks_dir: Option<PathBuf>,
    },
    /// Verify one kernel replay, a games directory, or a native .rbck checkpoint.
    Inspect {
        path: PathBuf,
        #[arg(long)]
        step: Option<usize>,
    },
}
#[derive(Args)]
struct Input {
    #[arg(long, env = "ARENABAR_ARCHIVE_DIR")]
    archive_dir: PathBuf,
    #[arg(long)]
    series: Option<String>,
    #[arg(long,value_delimiter=',',value_parser=["played","concession","walkover","no_outcome"])]
    outcomes: Vec<String>,
    #[arg(long)]
    limit: Option<usize>,
}
struct Assets<'a> {
    pack: PackView<'a>,
    sha: String,
    cards: CardMap,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    rayon::ThreadPoolBuilder::new()
        .num_threads(cli.threads.into())
        .stack_size(16 << 20)
        .build_global()?;
    let mut bytes = PackBytes::new();
    bytes.extend_from_slice(&fs::read(
        cli.pack.context("provide --pack or ARENABAR_PACK")?,
    )?);
    let pack = tcg_pack::read_pack(&bytes)?;
    ensure!(
        pack.header.game_id == "riftbound",
        "expected Riftbound pack"
    );
    let sha = archive::digest(&bytes);
    if let Some(pin) = cli.pack_sha256 {
        ensure!(pin.eq_ignore_ascii_case(&sha), "pack SHA-256 mismatch")
    }
    if let Command::Inspect { path, step } = cli.command {
        return exporter::inspect(&pack, &sha, &path, step);
    }
    if let Some(path) = &cli.ui_catalog {
        #[derive(serde::Deserialize)]
        struct Catalog {
            snapshot_id: String,
        }
        let catalog: Catalog = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            catalog.snapshot_id == pack.header.snapshot_id,
            "UI catalog snapshot mismatch"
        );
    }
    let cards = CardMap::new(pack.body, cli.ui_catalog.as_deref())?;
    let assets = Assets { pack, sha, cards };
    let result = match cli.command {
        Command::AuditCards(input) => audit(&input, &assets)?,
        Command::Convert {
            input,
            out_dir,
            resume,
            export_snapshots,
            export_ui_replay,
            allow_banned,
            export_prefixes,
            export_decks_dir,
        } => {
            let root = archive::output(&out_dir, &input.archive_dir)?;
            exporter::Batch {
                root,
                resume,
                snapshots: export_snapshots,
                ui: export_ui_replay,
                allow_banned,
                export_prefixes,
                export_decks_dir,
            }
            .run(&input, &assets)?
        }
        Command::Inspect { .. } => unreachable!(),
    };
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
fn audit(input: &Input, assets: &Assets) -> Result<serde_json::Value> {
    let start = Instant::now();
    let rows: Vec<_> = archive::index(&input.archive_dir)?
        .into_iter()
        .filter(|r| input.series.as_ref().is_none_or(|s| *s == r.series))
        .filter(|r| {
            input.outcomes.is_empty()
                || input
                    .outcomes
                    .iter()
                    .any(|o| o == &r.outcome || o == "no_outcome" && r.outcome.is_empty())
        })
        .take(input.limit.unwrap_or(usize::MAX))
        .collect();
    let mut sources = BTreeMap::<String, usize>::new();
    let mut unmapped = BTreeMap::<String, usize>::new();
    let mut incomplete = 0;
    for chunk in rows.chunks(256) {
        let audits = chunk
            .par_iter()
            .map(|r| {
                let initial = r.initial(&input.archive_dir).with_context(|| r.key())?;
                Ok(assets.cards.audit(&initial))
            })
            .collect::<Result<Vec<_>>>()?;
        for audit in audits {
            incomplete += usize::from(!audit.unmapped.is_empty());
            for (s, n) in audit.sources {
                *sources.entry(s).or_default() += n;
            }
            for (k, n) in audit.unmapped {
                *unmapped.entry(k).or_default() += n;
            }
        }
    }
    let mapped = sources.values().sum::<usize>();
    let total = mapped + unmapped.values().sum::<usize>();
    Ok(
        json!({"games":rows.len(),"pack_sha256":assets.sha,"sources":sources,"mapped":mapped,"total":total,
        "coverage":(total>0).then(||mapped as f64/total as f64),"unmapped":unmapped,
        "games_with_unmapped":incomplete,"elapsed_seconds":start.elapsed().as_secs_f64()}),
    )
}
