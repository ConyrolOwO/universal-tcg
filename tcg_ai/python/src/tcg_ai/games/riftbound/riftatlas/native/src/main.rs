//! RiftAtlas replay reconstruction and differential kernel replay.
//!
//! Subcommands never mutate the rules crates, the frozen packs, or the raw
//! RiftAtlas corpus. Keep private evidence separate from anonymous decision exports.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use bridge::riftbound::pack_store::load_pack_and_decks;
use tcg_pack::game_pack::{ArchivedGamePack, read_pack};
use tcg_riftbound::setup::PreparedOpening;

use riftatlas_adapter::{kernel_setup, snapshot};
use riftatlas_import::{fold, intent, model, pack_index, recon, replay};

mod driver;
mod feat4_proof;
mod salvage;
mod segment_export;
mod training_export;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(error) = run(&args) {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mode = args.first().map(String::as_str);
    if matches!(
        mode,
        Some("extract" | "setup-check" | "drive" | "feat4-proof" | "audit" | "salvage")
    ) {
        for variable in [
            "RIFTATLAS_PACK",
            "RIFTATLAS_REPLAYS",
            "RIFTATLAS_DECKS",
            "RIFTATLAS_REVIEW_ROOT",
        ] {
            if std::env::var(variable).map_or(true, |value| value.trim().is_empty()) {
                return Err(format!("missing {variable}"));
            }
        }
        if matches!(mode, Some("audit" | "salvage"))
            && std::env::var("RIFTATLAS_KERNEL_REV").map_or(true, |value| value.trim().is_empty())
        {
            return Err("missing RIFTATLAS_KERNEL_REV".into());
        }
        let root = review_dir();
        std::fs::create_dir_all(&root).map_err(|e| format!("create {}: {e}", root.display()))?;
    }
    match mode {
        Some("dump-pack") => dump_pack(&args.get(1).cloned().or_else(|| std::env::var("RIFTATLAS_PACK").ok()).ok_or("missing RIFTATLAS_PACK or pack path")?),
        Some("dag-info") => dag_info(&args.get(1).cloned().or_else(|| std::env::var("RIFTATLAS_REPLAYS").ok()).ok_or("missing RIFTATLAS_REPLAYS or replay path")?),
        Some("extract") => match args.get(1) {
            Some(game) => extract(game, args.get(2).map(String::as_str)),
            None => Err("usage: riftatlas-replay extract <gameId|path> [outJson]".into()),
        },
        Some("setup-check") => match args.get(1) {
            Some(game) => setup_check(game, args.get(2).map(String::as_str)).map(|_| ()),
            None => Err("usage: riftatlas-replay setup-check <gameId|path> [outJson]".into()),
        },
        Some("feat4-proof") => match args.get(1) {
            Some(game) => feat4_cli(game, args.get(2).map(String::as_str)),
            None => Err("usage: riftatlas-replay feat4-proof <gameId|path> [outJson]".into()),
        },
        Some("audit") => audit(&args[1..]),
        Some("salvage") => salvage::run(&args[1..], &TRACK_A_GAMES),
        Some("drive") => match args.get(1) {
            Some(game) => drive(game, &args[2..]),
            None => Err(
                "usage: riftatlas-replay drive <gameId|path> [--verbose] [--limit N] [outJson]"
                    .into(),
            ),
        },
        Some(other) => Err(format!(
            "unknown subcommand {other:?}; expected dump-pack|dag-info|extract|setup-check|drive|feat4-proof|audit|salvage"
        )),
        None => Err("usage: riftatlas-replay <dump-pack|dag-info|extract|setup-check|drive|feat4-proof|audit|salvage> [arg]".into()),
    }
}

fn pack_path() -> String {
    std::env::var("RIFTATLAS_PACK").expect("set RIFTATLAS_PACK")
}

fn replay_path(game: &str) -> PathBuf {
    let direct = PathBuf::from(game);
    if direct.is_file() {
        return direct;
    }
    let replays = std::env::var("RIFTATLAS_REPLAYS").expect("set RIFTATLAS_REPLAYS");
    Path::new(&replays).join(format!("{game}.replay.json"))
}

fn game_id_from_path(path: &Path) -> String {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(|name| name.trim_end_matches(".replay.json").to_owned())
        .unwrap_or_else(|| "unknown".to_owned())
}

fn review_dir() -> PathBuf {
    std::env::var_os("RIFTATLAS_REVIEW_ROOT")
        .expect("set RIFTATLAS_REVIEW_ROOT")
        .into()
}

fn bootstrap_decks_dir() -> PathBuf {
    std::env::var_os("RIFTATLAS_DECKS")
        .expect("set RIFTATLAS_DECKS")
        .into()
}

fn write_new(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> std::io::Result<()> {
    use std::io::Write;
    std::fs::File::create_new(path)?.write_all(bytes.as_ref())
}

fn load_pack() -> Result<&'static bridge::riftbound::pack_store::LoadedPack, String> {
    let pack = pack_path();
    let (loaded, _decks) = load_pack_and_decks(Path::new(&pack), &bootstrap_decks_dir())?;
    Ok(loaded)
}

fn extract(game: &str, out: Option<&str>) -> Result<(), String> {
    let path = replay_path(game);
    let id = game_id_from_path(&path);
    let (replay, _document) = recon::decode_replay_file(&path)?;
    let closed = replay
        .frames
        .iter()
        .filter(|frame| frame.state.phase.as_deref() == Some("in_game"))
        .count();
    let folded = fold::fold(&replay);
    let mut summary = serde_json::json!({
        "game": id,
        "path": path.display().to_string(),
        "frameCount": replay.frames.len(),
        "inGameFrames": closed,
        "canSwitchPerspective": replay.can_switch_perspective,
        "effectiveSteps": folded.steps.len(),
        "effectiveLogEntries": folded.effective_log.len(),
        "rewinds": folded.rewinds.iter().map(|rewind| serde_json::json!({
            "rawIndex": rewind.raw_index,
            "targetRaw": rewind.target_raw,
            "discardedSteps": rewind.discarded_steps,
            "discardedFrames": rewind.discarded_frames,
        })).collect::<Vec<_>>(),
        "unresolvedRewinds": folded.unresolved,
    });
    if !replay.can_switch_perspective {
        return finish(summary, out, None);
    }
    let pack = load_pack()?;
    let index = pack_index::CardIndex::new(pack.view.body);
    let reconstruction = recon::reconstruct(&id, &replay, &index)?;
    let specs = reconstruction.deck_specs();
    let validation = PreparedOpening::new(&pack.view, specs)
        .map(|_| serde_json::json!({"ok": true}))
        .unwrap_or_else(|error| serde_json::json!({"ok": false, "error": error.to_string()}));
    let decks = recon::write_deck_fixtures(&reconstruction, &review_dir())?;
    summary["firstSeat"] = serde_json::json!(reconstruction.first_seat);
    summary["openingRaw"] = serde_json::json!(reconstruction.opening_raw);
    summary["inGameRaw"] = serde_json::json!(reconstruction.in_game_raw);
    summary["mulliganOrder"] = serde_json::json!(reconstruction.mulligan_order);
    summary["rngTapeLen"] = serde_json::json!(reconstruction.rng_tape.len());
    summary["deckValidation"] = validation;
    summary["deckFixtures"] = serde_json::json!(decks.display().to_string());
    summary["notes"] = serde_json::json!(reconstruction.notes);
    let mut seats = Vec::new();
    for (seat, opening) in reconstruction.seats.iter().enumerate() {
        seats.push(serde_json::json!({
            "seat": seat,
            "hand": opening.hand.iter().map(|card| card.name.clone()).collect::<Vec<_>>(),
            "deckSize": opening.deck.len(),
            "runeDeckSize": opening.rune_deck.len(),
            "mainSize": opening.deck_size_main,
            "runeSize": opening.rune_size,
            "chosenBattlefield": opening.chosen_battlefield,
            "battlefields": opening.battlefields.iter().map(|(definition, name)| serde_json::json!({
                "name": name,
                "slug": index.card_slug(*definition),
            })).collect::<Vec<_>>(),
            "mulligan": {
                "count": opening.mulligan.count,
                "selected": opening.mulligan.selected_ids,
                "refills": opening.mulligan.refill_ids,
                "recycleBottomOrder": opening.mulligan.recycle_bottom_order,
                "reverse": opening.mulligan.reverse,
                "playbackRedrawCount": opening.mulligan.playback_redraw_count,
                "notes": opening.mulligan.notes,
            },
            "specCounts": opening.spec.sections.iter().map(|(section, entries)| {
                (section.clone(), serde_json::json!(entries.iter().map(|entry| usize::from(entry.count)).sum::<usize>()))
            }).collect::<serde_json::Map<_, _>>(),
        }));
    }
    summary["seats"] = serde_json::Value::Array(seats);
    summary["unmatchedCards"] = serde_json::json!(index.unmatched.borrow().clone());
    finish(summary, out, Some(("extraction.json", &index)))
}

fn finish(
    summary: serde_json::Value,
    out: Option<&str>,
    _extra: Option<(&str, &pack_index::CardIndex<'_>)>,
) -> Result<(), String> {
    let text = serde_json::to_string_pretty(&summary).map_err(|error| error.to_string())?;
    println!("{text}");
    if let Some(out) = out {
        write_new(out, &text).map_err(|error| format!("write {out}: {error}"))?;
        return Ok(());
    }
    if let Some(game) = summary.get("game").and_then(|game| game.as_str()) {
        let path = review_dir()
            .join("extractions")
            .join(format!("{game}.json"));
        std::fs::create_dir_all(path.parent().expect("parent"))
            .map_err(|error| format!("create extraction dir: {error}"))?;
        write_new(&path, &text).map_err(|error| format!("write {}: {error}", path.display()))?;
    }
    Ok(())
}

fn setup_check(game: &str, out: Option<&str>) -> Result<serde_json::Value, String> {
    use tcg_core::CardDefId;

    let path = replay_path(game);
    let id = game_id_from_path(&path);
    let (replay, _document) = recon::decode_replay_file(&path)?;
    let (pack, _decks) = load_pack_and_decks(Path::new(&pack_path()), &bootstrap_decks_dir())?;
    let index = pack_index::CardIndex::new(pack.view.body);
    let reconstruction = recon::reconstruct(&id, &replay, &index)?;
    let symbols = snapshot::Symbols::from_pack(pack.view.body);
    let mut report = serde_json::json!({
        "game": id,
        "packSha256": pack.sha256.iter().map(|byte| format!("{byte:02x}")).collect::<String>(),
        "firstSeat": reconstruction.first_seat,
        "openingRaw": reconstruction.opening_raw,
        "inGameRaw": reconstruction.in_game_raw,
        "postMulliganRaw": reconstruction.post_mulligan_raw,
        "mulliganOrder": reconstruction.mulligan_order,
        "rewinds": replay_rewind_count(&replay),
        "notes": reconstruction.notes,
    });

    // ---- after both mulligans -------------------------------------------------
    let post_mulligan_frame = &replay.frames[reconstruction.post_mulligan_raw];
    let post_mulligan_observable = post_mulligan_frame.state.seats().iter().all(|seat| {
        seat.is_some_and(|player| {
            player.board.hand.len() == 4
                && player.board.deck.len() == 35
                && player.board.rune_deck.len() == 12
                && player.board.rune_area.is_empty()
        })
    });
    let (mut opening, rng_calls) =
        kernel_setup::start_opening_tracked(&pack.view, &reconstruction)?;
    let calls_after_start = rng_calls.load(std::sync::atomic::Ordering::Relaxed);
    let pre_snapshot = snapshot::Snapshot::from_kernel::<kernel_setup::TapeRng>(
        opening.world(),
        opening.zones(),
        &index,
        None,
        None,
    );
    let receipts = kernel_setup::submit_mulligans(&reconstruction, &index, &mut opening)?;
    let calls_after_mulligans = rng_calls.load(std::sync::atomic::Ordering::Relaxed);
    let expected = snapshot::Snapshot::from_replay(&post_mulligan_frame.state, &index)?;
    let actual = snapshot::Snapshot::from_kernel::<kernel_setup::TapeRng>(
        opening.world(),
        opening.zones(),
        &index,
        None,
        None,
    );
    let mulligan_diffs = if post_mulligan_observable {
        snapshot::diff_seats(&expected, &actual, 40)
    } else {
        Vec::new()
    };
    let expected_battlefields: [CardDefId; 2] = [
        reconstruction.seats[0]
            .battlefields
            .last()
            .map(|(definition, _)| *definition)
            .unwrap_or(CardDefId(0)),
        reconstruction.seats[1]
            .battlefields
            .last()
            .map(|(definition, _)| *definition)
            .unwrap_or(CardDefId(0)),
    ];
    let actual_battlefields: Vec<CardDefId> = opening
        .battlefields()
        .iter()
        .map(|battlefield| battlefield.definition)
        .collect();
    let battlefield_diffs: Vec<serde_json::Value> = (0..2)
        .filter(|&seat| actual_battlefields.get(seat) != Some(&expected_battlefields[seat]))
        .map(|seat| {
            serde_json::json!({
                "seat": seat,
                "expected": index.card_slug(expected_battlefields[seat]),
                "actual": actual_battlefields.get(seat).map(|definition| index.card_slug(*definition)),
            })
        })
        .collect();
    let cursor_after_mulligans = {
        let probe = opening.clone();
        probe
            .into_beginning()
            .map(|entry| entry.rng.cursor())
            .unwrap_or(usize::MAX)
    };
    let tail = |snapshot: &snapshot::Snapshot| -> Vec<String> {
        let deck = &snapshot.seats[0].deck;
        deck[deck.len().saturating_sub(4)..].to_vec()
    };
    report["debug"] = serde_json::json!({
        "cursorAfterMulligans": cursor_after_mulligans,
        "rngCallsAfterStart": calls_after_start,
        "preHandOrder": pre_snapshot.seats.each_ref().map(|seat| seat.hand.iter().map(|unit| unit.card.clone()).collect::<Vec<_>>()),
        "preDeckHead": pre_snapshot.seats.each_ref().map(|seat| seat.deck.iter().take(4).cloned().collect::<Vec<_>>()),
        "rngCallsAfterMulligans": calls_after_mulligans,
        "tapeCoins": reconstruction.rng_tape.get(98..106).unwrap_or(&[]),
        "expectedDeckTail": tail(&expected),
        "kernelDeckTail": tail(&actual),
        "expectedHandOrder": expected.seats[0].hand.iter().map(|unit| unit.card.clone()).collect::<Vec<_>>(),
        "kernelHandOrder": actual.seats[0].hand.iter().map(|unit| unit.card.clone()).collect::<Vec<_>>(),
        "reversalFlags": [reconstruction.seats[0].mulligan.reverse, reconstruction.seats[1].mulligan.reverse],
        "selected": [reconstruction.seats[0].mulligan.selected_ids, reconstruction.seats[1].mulligan.selected_ids],
        "recycleBottomOrder": [reconstruction.seats[0].mulligan.recycle_bottom_order, reconstruction.seats[1].mulligan.recycle_bottom_order],
    });
    report["mulligans"] = serde_json::json!(
        receipts
            .iter()
            .map(|receipt| serde_json::json!({
                "seat": receipt.seat,
                "requestId": receipt.request_id,
                "planned": receipt.planned_count,
                "submittedHandles": receipt.selected_handles,
                "kernelDeckTail": receipt.kernel_deck_tail,
            }))
            .collect::<Vec<_>>()
    );
    report["afterMulligans"] = serde_json::json!({
        "observable": post_mulligan_observable,
        "ok": post_mulligan_observable && mulligan_diffs.is_empty() && battlefield_diffs.is_empty(),
        "stateDiffs": mulligan_diffs,
        "battlefieldDiffs": battlefield_diffs,
    });

    // ---- first main phase after the recorded beginning step -------------------
    let duel = kernel_setup::finish_beginning(&pack.view, opening)?;
    let main_expected_raw = (reconstruction.in_game_raw..replay.frames.len())
        .find(|&raw| replay.frames[raw].state.active_turn_step.as_deref() == Some("main"))
        .ok_or_else(|| "replay never reaches the main step".to_string())?;
    let main_expected =
        snapshot::Snapshot::from_replay(&replay.frames[main_expected_raw].state, &index)?;
    let main_actual = snapshot::Snapshot::from_kernel(
        duel.world(),
        duel.zones(),
        &index,
        Some(&duel),
        Some(&symbols),
    );
    let main_diffs = snapshot::diff(&main_expected, &main_actual, 40);
    report["firstMain"] = serde_json::json!({
        "expectedRaw": main_expected_raw,
        "rngCursor": duel.rng().cursor(),
        "ok": main_diffs.is_empty(),
        "stateDiffs": main_diffs,
    });
    report["ok"] = serde_json::json!(
        (!post_mulligan_observable || report["afterMulligans"]["ok"].as_bool().unwrap_or(false))
            && report["firstMain"]["ok"].as_bool().unwrap_or(false)
    );

    let text = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    let report_path = out
        .map(PathBuf::from)
        .unwrap_or_else(|| review_dir().join("setup").join(format!("{id}.json")));
    if let Some(parent) = report_path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    write_new(&report_path, &text)
        .map_err(|error| format!("write {}: {error}", report_path.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "game": id,
            "ok": report["ok"],
            "afterMulligans": report["afterMulligans"]["ok"],
            "firstMain": report["firstMain"]["ok"],
            "report": report_path.display().to_string(),
            "diffCount": mulligan_diffs.len() + main_diffs.len() + battlefield_diffs.len(),
        })
    );
    Ok(report)
}

fn drive(game: &str, args: &[String]) -> Result<(), String> {
    let mut verbose = false;
    let mut limit = 900usize;
    let mut out: Option<&str> = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--verbose" | "-v" => verbose = true,
            "--limit" => {
                index += 1;
                limit = args
                    .get(index)
                    .and_then(|value| value.parse().ok())
                    .ok_or_else(|| "--limit needs a number".to_string())?;
            }
            other if !other.starts_with('-') => out = Some(other),
            other => return Err(format!("unknown drive flag {other}")),
        }
        index += 1;
    }
    let options = driver::DriverOptions {
        max_decisions: limit,
        verbose,
    };
    let report = driver::run_game(game, &options)?;
    let text = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    let path = out.map(PathBuf::from).unwrap_or_else(|| {
        let game = report.game.clone();
        review_dir().join("driver").join(format!("{game}.json"))
    });
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    write_new(&path, &text).map_err(|error| format!("write {}: {error}", path.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "game": report.game,
            "classification": report.classification,
            "ok": report.ok,
            "decisions": report.decisions,
            "checkpointsPassed": report.checkpoints_passed,
            "totalReplaySteps": report.total_replay_steps,
            "alignedSteps": report.aligned_steps,
            "turnReached": report.turn_reached,
            "score": report.score,
            "winner": report.winner,
            "battlefieldMapping": report.battlefield_mapping,
            "divergence": report.divergence.as_ref().map(|divergence| serde_json::json!({
                "decision": divergence.decision,
                "targetRaw": divergence.target_raw,
                "classification": divergence.classification,
                "reason": divergence.reason,
                "stateDiffCount": divergence.state_diffs.len(),
            })),
            "report": path.display().to_string(),
        })
    );
    Ok(())
}

const TRACK_A_GAMES: [&str; 25] = [
    "ZYSVS7BZCLLF",
    "6UPF9XYBPZ8A",
    "NCW6TX364YGN",
    "TNBJR78FZ8S2",
    "U49RLSSQKZPQ",
    "DVC3DDLTPV4V",
    "QL8T5JBZM5HM",
    "TT8HG3HWEFKX",
    "GHMVRSG5L4CJ",
    "QJS5PFB2XUJ3",
    "SBXJ8VUS8DXQ",
    "6BGB8ZYFRYRU",
    "6TSTR47DD2T7",
    "7Y4VDR5QKZ2F",
    "923KZZ4TXFHP",
    "9CC7NKFC9JSX",
    "CD6YT6YFFZXP",
    "CHAGVBKT37QL",
    "F77XMT7387YU",
    "G3S4KNNZUU9N",
    "G7MZ6VLMCVE2",
    "MXXT6XPGASPL",
    "QL3N7YM52EV4",
    "SHMA6JS6PJUN",
    "U6X6CNN8WD45",
];

fn feat4_cli(game: &str, out: Option<&str>) -> Result<(), String> {
    let driver = driver::run_game(game, &driver::DriverOptions::default())?;
    let report = aligned_feat4(game, &driver.proofs)?;
    let text = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    let path = out.map(PathBuf::from).unwrap_or_else(|| {
        review_dir()
            .join("feat4")
            .join(format!("{}.json", driver.game))
    });
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    write_new(&path, &text).map_err(|error| format!("write {}: {error}", path.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "game": driver.game,
            "ok": report["ok"],
            "openingProofs": report["openingProofs"],
            "driverProofs": report["driverProofs"],
            "driverProofFailures": report["driverProofFailures"],
            "report": path.display().to_string(),
        })
    );
    Ok(())
}

fn aligned_feat4(
    game: &str,
    driver: &[driver::AnchoredProof],
) -> Result<serde_json::Value, String> {
    let opening = feat4_proof::run_opening_proof(game)?;
    let proven = driver.iter().filter(|entry| entry.proof.is_some()).count();
    let failed = driver.len() - proven;
    Ok(serde_json::json!({
        "game": opening.game,
        "ok": opening.ok && failed == 0,
        "openingProofs": opening.opening.len(),
        "alignedDriverDecisions": driver.len(),
        "driverProofs": proven,
        "driverProofFailures": failed,
        "opening": opening.opening,
        "driver": driver,
        "notes": opening.notes,
    }))
}

fn audit(args: &[String]) -> Result<(), String> {
    let mut out: Option<&str> = None;
    let mut games: Vec<String> = TRACK_A_GAMES
        .iter()
        .map(|game| (*game).to_owned())
        .collect();
    let mut max_decisions = driver::DriverOptions::default().max_decisions;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--games" => {
                index += 1;
                games = args
                    .get(index)
                    .ok_or_else(|| "--games needs a comma list".to_string())?
                    .split(',')
                    .map(|game| game.trim().to_owned())
                    .filter(|game| !game.is_empty())
                    .collect();
            }
            "--max-decisions" => {
                index += 1;
                max_decisions = args
                    .get(index)
                    .and_then(|value| value.parse().ok())
                    .ok_or_else(|| "--max-decisions needs a number".to_string())?;
            }
            other if !other.starts_with('-') => out = Some(other),
            other => return Err(format!("unknown audit flag {other}")),
        }
        index += 1;
    }
    let options = driver::DriverOptions {
        max_decisions,
        verbose: false,
    };
    if games.is_empty()
        || games
            .iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            != games.len()
    {
        return Err("audit requires distinct replay IDs".into());
    }
    let mut entries = Vec::new();
    let mut classifications: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    let mut setup_ok = 0usize;
    let mut feat4_ok = 0usize;
    let mut total_decisions = 0usize;
    let mut total_checkpoints = 0usize;
    let mut total_steps = 0usize;
    let mut training = training_export::TrainingExport::default();
    for (ordinal, game) in games.iter().enumerate() {
        let mut entry = serde_json::json!({ "game": game, "trainingEligible": false });
        let mut selected_proofs = Vec::new();
        // Replay-level statistics (decode + rewind folding + intent counts).
        let replay_path = replay_path(game);
        let game_id = game_id_from_path(&replay_path);
        if let Ok((replay, _document)) = recon::decode_replay_file(&replay_path) {
            let folded = fold::fold(&replay);
            let normalization = intent::normalize(&replay, &folded);
            let intent_summary = intent::summarize(&replay, &folded, &normalization);
            entry["replay"] = serde_json::json!({
                "path": replay_path.display().to_string(),
                "canSwitchPerspective": replay.can_switch_perspective,
                "frameCount": replay.frames.len(),
                "effectiveSteps": folded.steps.len(),
                "rewinds": folded.rewinds.len(),
                "rewindDetails": folded.rewinds.iter().map(|rewind| serde_json::json!({
                    "raw": rewind.raw_index,
                    "target": rewind.target_raw,
                    "discardedSteps": rewind.discarded_steps,
                    "discardedFrames": rewind.discarded_frames,
                })).collect::<Vec<_>>(),
                "unresolvedRewinds": folded.unresolved,
                "effectiveLogEntries": folded.effective_log.len(),
            });
            entry["intents"] = intent_summary;
        } else if let Err(error) = recon::decode_replay_file(&replay_path) {
            entry["replay"] = serde_json::json!({ "error": error });
        }
        // Phase 1: exact kernel opening alignment.
        match setup_check(
            &game_id,
            Some(
                &review_dir()
                    .join("setup")
                    .join(format!("{game_id}.json"))
                    .display()
                    .to_string(),
            ),
        ) {
            Ok(report) => {
                let ok = report["ok"].as_bool().unwrap_or(false);
                if ok {
                    setup_ok += 1;
                }
                entry["setupAlignment"] = serde_json::json!({
                    "ok": ok,
                    "firstSeat": report["firstSeat"],
                    "mulliganOrder": report["mulliganOrder"],
                    "afterMulligans": report["afterMulligans"],
                    "firstMain": report["firstMain"],
                    "notes": report["notes"],
                    "report": format!("setup/{game_id}.json"),
                });
            }
            Err(error) => {
                entry["setupAlignment"] = serde_json::json!({ "ok": false, "error": error })
            }
        }
        // Phase 3: forward-guided differential replay.
        match driver::run_game(game, &options) {
            Ok(report) => {
                let report_text =
                    serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
                let driver_path = review_dir().join("driver").join(format!("{game_id}.json"));
                if let Some(parent) = driver_path.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|error| format!("create {}: {error}", parent.display()))?;
                }
                write_new(&driver_path, &report_text)
                    .map_err(|error| format!("write {}: {error}", driver_path.display()))?;
                *classifications
                    .entry(report.classification.clone())
                    .or_default() += 1;
                total_decisions += report.decisions;
                total_checkpoints += report.checkpoints_passed;
                total_steps += report.total_replay_steps;
                let macro_total = report.macro_checkpoints.len();
                let macro_passed = report
                    .macro_checkpoints
                    .iter()
                    .filter(|checkpoint| checkpoint.distance == Some(0))
                    .count();
                let macro_compared = report
                    .macro_checkpoints
                    .iter()
                    .filter(|checkpoint| checkpoint.distance.is_some())
                    .count();
                selected_proofs = report.proofs.clone();
                entry["driver"] = serde_json::json!({
                    "ok": report.ok,
                    "classification": report.classification,
                    "decisions": report.decisions,
                    "submittedDecisions": report.submitted_decisions,
                    "checkpointsPassed": report.checkpoints_passed,
                    "matchedFrames": report.matched_frames,
                    "firstMainRaw": report.first_main_raw,
                    "macroCheckpoints": {"total": macro_total, "passed": macro_passed, "compared": macro_compared},
                    "terminal": report.terminal,
                    "totalReplaySteps": report.total_replay_steps,
                    "alignedSteps": report.aligned_steps,
                    "turnReached": report.turn_reached,
                    "score": report.score,
                    "winner": report.winner,
                    "battlefieldMapping": report.battlefield_mapping,
                    "divergence": report.divergence,
                    "notes": report.notes,
                    "report": format!("driver/{game_id}.json"),
                });
            }
            Err(error) => {
                entry["driver"] = serde_json::json!({ "error": error });
                *classifications
                    .entry("DRIVER_ERROR".to_owned())
                    .or_default() += 1;
            }
        }
        // Phase 4: feat4 lossless conversion proof.
        match aligned_feat4(game, &selected_proofs) {
            Ok(proof) => {
                if proof["ok"] == true {
                    feat4_ok += 1;
                }
                let proof_text =
                    serde_json::to_string_pretty(&proof).map_err(|error| error.to_string())?;
                let proof_path = review_dir().join("feat4").join(format!("{game_id}.json"));
                if let Some(parent) = proof_path.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|error| format!("create {}: {error}", parent.display()))?;
                }
                write_new(&proof_path, &proof_text)
                    .map_err(|error| format!("write {}: {error}", proof_path.display()))?;
                let exportable = entry["driver"]["ok"] == true
                    && entry["driver"]["terminal"]["verified"] == true
                    && entry["setupAlignment"]["ok"] == true
                    && proof["ok"] == true
                    && !selected_proofs.is_empty()
                    && proof["driverProofs"] == entry["driver"]["submittedDecisions"];
                if exportable {
                    training.add(ordinal, &selected_proofs)?;
                    entry["trainingEligible"] = serde_json::Value::Bool(true);
                }
                entry["feat4"] = serde_json::json!({
                    "ok": proof["ok"],
                    "openingProofs": proof["openingProofs"],
                    "alignedDriverDecisions": proof["alignedDriverDecisions"],
                    "driverProofs": proof["driverProofs"],
                    "driverProofFailures": proof["driverProofFailures"],
                    "notes": proof["notes"],
                    "report": format!("feat4/{game_id}.json"),
                });
            }
            Err(error) => entry["feat4"] = serde_json::json!({ "ok": false, "error": error }),
        }
        entries.push(entry);
    }
    let training_export = training.finish()?;
    let pack_path = pack_path();
    let pack_bytes = std::fs::read(&pack_path)
        .map_err(|error| format!("read pack for audit fingerprint: {error}"))?;
    let report = serde_json::json!({
        "schemaVersion": 2,
        "generatedAtUnixSeconds": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e| e.to_string())?.as_secs(),
        "track": "A",
        "pack": {
            "path": pack_path,
            "fileSha256": format!("{:x}", Sha256::digest(&pack_bytes)),
            "contentSha256": hex(&load_pack()?.view.header.content_sha256),
        },
        "games": games,
        "kernelBaseline": std::env::var("RIFTATLAS_KERNEL_REV").ok(),
        "trainingExport": training_export,
        "summary": {
            "gameCount": games.len(),
            "setupAligned": setup_ok,
            "feat4Proven": feat4_ok,
            "driverClassifications": classifications,
            "totalDecisions": total_decisions,
            "totalCheckpointsPassed": total_checkpoints,
            "totalReplaySteps": total_steps,
        },
        "results": entries,
    });
    let text = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
    let path = out
        .map(PathBuf::from)
        .unwrap_or_else(|| review_dir().join("audit_report.json"));
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    write_new(&path, &text).map_err(|error| format!("write {}: {error}", path.display()))?;
    println!(
        "{}",
        serde_json::json!({
            "auditReport": path.display().to_string(),
            "games": games.len(),
            "setupAligned": setup_ok,
            "feat4Proven": feat4_ok,
            "driverClassifications": report["summary"]["driverClassifications"],
        })
    );
    Ok(())
}

fn replay_rewind_count(replay: &model::Replay) -> usize {
    replay
        .frames
        .iter()
        .filter(|frame| frame.action_type.as_deref() == Some("rewind_last_action"))
        .count()
}

fn text(pack: &ArchivedGamePack, id: u32) -> &str {
    pack.strings
        .get(id as usize)
        .map(|value| value.as_str())
        .unwrap_or("<missing>")
}

fn dump_pack(path: &str) -> Result<(), String> {
    let bytes = std::fs::read(path).map_err(|error| format!("read pack {path}: {error}"))?;
    let view = read_pack(&bytes).map_err(|error| format!("parse pack: {error}"))?;
    let pack = view.body;
    println!(
        "{}",
        serde_json::json!({
            "game_id": view.header.game_id,
            "snapshot_id": view.header.snapshot_id,
            "ir_abi": view.header.ir_abi_version,
            "dialect_abi": view.header.dialect_abi_version,
            "pack_sha256": hex(&view.header.content_sha256),
            "cards": pack.cards.len(),
            "strings": pack.strings.len(),
            "symbols": pack.schema.symbols.len(),
        })
    );
    for (index, card) in pack.cards.iter().enumerate() {
        let card_id = text(pack, card.card_id.to_native());
        let name = text(pack, card.name.to_native());
        let name_key = text(pack, card.name_key.to_native());
        println!(
            "{}",
            serde_json::json!({
                "def": index,
                "card_id": card_id,
                "name": name,
                "name_key": name_key,
                "layout": card.layout.to_native(),
            })
        );
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn dag_info(path: &str) -> Result<(), String> {
    let path = Path::new(path);
    let files: Vec<PathBuf> = if path.is_dir() {
        let mut files: Vec<_> = std::fs::read_dir(path)
            .map_err(|error| format!("read dir {}: {error}", path.display()))?
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .collect();
        files.sort();
        files
    } else {
        vec![path.to_path_buf()]
    };
    for file in &files {
        let document = replay::load_document(file)?;
        let nodes = document
            .get("nodes")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        let decoded = replay::decode_document(&document)?;
        println!(
            "{}",
            serde_json::json!({
                "file": file.file_name().map(|name| name.to_string_lossy().into_owned()),
                "nodes": nodes,
                "top_keys": decoded.keys().cloned().collect::<Vec<_>>(),
                "frames": decoded.get("frames").and_then(|frames| frames.as_array()).map(Vec::len),
                "canSwitchPerspective": decoded.get("canSwitchPerspective"),
            })
        );
    }
    Ok(())
}
