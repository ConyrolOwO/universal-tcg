//! CLI runner for V7 Stage 1A.1 E0 `100,000`-game causal recall gate & length `>= 3` combo auto-mining.

use std::{
    collections::HashSet,
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

use _tcg_ai_bridge::synergy::{
    LoadedSynergySidecar,
    e0_verifier::{
        AllowedIntentEvents, FullE0RecallReport, evaluate_spot_checks, finalize_mined_dataset,
        load_pack_and_decks_recursive, run_e0_cohort_parallel, tournament_36_non_sideboard_cards,
    },
};

struct CliArgs {
    v6_pack: PathBuf,
    v6_sidecar: PathBuf,
    tournament_decks_dir: PathBuf,
    b10_pack: PathBuf,
    b10_sidecar: PathBuf,
    ood_decks_dir: PathBuf,
    intent_events_yaml: PathBuf,
    out_dir: PathBuf,
    tournament_games: usize,
    ood_games: usize,
    max_exported_combos: usize,
    replay_samples: usize,
    seed: u64,
}

impl CliArgs {
    fn parse() -> Result<Self, String> {
        let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .ok_or_else(|| "unable to resolve workspace root".to_owned())?
            .to_path_buf();
        let db_root = env::var_os("TCG_DATA_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| repo_root.join("assets"));
        let packs = db_root.join("packs/riftbound");
        let out_dir = repo_root.join("target/v7-1a");

        let mut cfg = Self {
            v6_pack: env::var_os("TCG_PACK_PATH")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    packs.join("riftbound_2026-11-29_standard_v136_tournament-validation.tcgpak")
                }),
            v6_sidecar: out_dir.join("riftbound_v136_tournament-validation.synergy.bin"),
            tournament_decks_dir: repo_root.join("tcg_database/games/riftbound/decks/tournament"),
            b10_pack: env::var_os("TCG_B10_PACK_PATH")
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    packs.join("riftbound_2026-11-29_standard_v136_cards-batch10-953.tcgpak")
                }),
            b10_sidecar: out_dir.join("riftbound_v136_cards-batch10-953.synergy.bin"),
            ood_decks_dir: repo_root.join("tcg_database/games/riftbound/decks/tournament-ood"),
            intent_events_yaml: repo_root
                .join("tcg_database/games/riftbound/rulesets/intent-events.yaml"),
            out_dir,
            tournament_games: 80_000,
            ood_games: 20_000,
            max_exported_combos: 256,
            replay_samples: 256,
            seed: 2026_1217_0701,
        };

        let mut args = env::args().skip(1);
        while let Some(flag) = args.next() {
            let mut val = || {
                args.next()
                    .ok_or_else(|| format!("missing argument for {flag}"))
            };
            match flag.as_str() {
                "--v6-pack" => cfg.v6_pack = PathBuf::from(val()?),
                "--v6-sidecar" => cfg.v6_sidecar = PathBuf::from(val()?),
                "--tournament-decks" => cfg.tournament_decks_dir = PathBuf::from(val()?),
                "--b10-pack" => cfg.b10_pack = PathBuf::from(val()?),
                "--b10-sidecar" => cfg.b10_sidecar = PathBuf::from(val()?),
                "--ood-decks" => cfg.ood_decks_dir = PathBuf::from(val()?),
                "--intent-events" => cfg.intent_events_yaml = PathBuf::from(val()?),
                "--out-dir" => cfg.out_dir = PathBuf::from(val()?),
                "--tournament-games" => {
                    cfg.tournament_games = val()?
                        .parse()
                        .map_err(|e| format!("invalid --tournament-games: {e}"))?;
                }
                "--ood-games" => {
                    cfg.ood_games = val()?
                        .parse()
                        .map_err(|e| format!("invalid --ood-games: {e}"))?;
                }
                "--max-exported-combos" => {
                    cfg.max_exported_combos = val()?
                        .parse()
                        .map_err(|e| format!("invalid --max-exported-combos: {e}"))?;
                }
                "--replay-samples" => {
                    cfg.replay_samples = val()?
                        .parse()
                        .map_err(|e| format!("invalid --replay-samples: {e}"))?;
                }
                "--seed" => {
                    cfg.seed = val()?.parse().map_err(|e| format!("invalid --seed: {e}"))?;
                }
                other => return Err(format!("unknown flag '{other}'")),
            }
        }
        Ok(cfg)
    }
}

fn run() -> Result<bool, String> {
    let cfg = CliArgs::parse()?;
    let overall_start = Instant::now();
    fs::create_dir_all(&cfg.out_dir)
        .map_err(|e| format!("failed to create {}: {e}", cfg.out_dir.display()))?;

    let allowed_ie = AllowedIntentEvents::from_yaml_path(&cfg.intent_events_yaml)?;
    let (v6_pack, tour_decks) =
        load_pack_and_decks_recursive(&cfg.v6_pack, &cfg.tournament_decks_dir)?;
    let v6_sidecar = LoadedSynergySidecar::load_for_pack(&cfg.v6_sidecar, v6_pack)?;

    let (b10_pack, ood_decks) = load_pack_and_decks_recursive(&cfg.b10_pack, &cfg.ood_decks_dir)?;
    let b10_sidecar = LoadedSynergySidecar::load_for_pack(&cfg.b10_sidecar, b10_pack)?;

    println!(
        "[V7 E0] Loaded V6 pack ({} cards, {} tournament decks) & Batch 10 OOD pack ({} cards, {} OOD decks) on {} Rayon threads",
        v6_pack.card_ids.len(),
        tour_decks.len(),
        b10_pack.card_ids.len(),
        ood_decks.len(),
        rayon::current_num_threads()
    );

    let spot_checks_v6 = evaluate_spot_checks(v6_pack, &v6_sidecar, &tour_decks)?;
    let spot_checks_batch10 = evaluate_spot_checks(b10_pack, &b10_sidecar, &tour_decks)?;

    // Cohort 1: Tournament 36 decks × V6 frozen pack
    println!(
        "[V7 E0] Running {} tournament games (36 decks × V6 pack)...",
        cfg.tournament_games
    );
    let (tour_report, tour_qualifying, tour_mined, tour_observed_cards) = run_e0_cohort_parallel(
        "tournament_36_v6",
        cfg.tournament_games,
        cfg.seed,
        v6_pack,
        &tour_decks,
        &v6_sidecar,
        &allowed_ie,
    );
    println!(
        "[V7 E0] Tournament cohort done in {:.2}s ({:.0} games/s): errors={}, records={}, out_of_table={}, missed_trig={}, missed_ans={}, missed_mod={}, qualifying_chains={}",
        tour_report.elapsed_secs,
        tour_report.games_per_sec,
        tour_report.error_games,
        tour_report.total_causal_records,
        tour_report.out_of_table_intent_event_count,
        tour_report.relations["TRIGGERS"].missed_unique_card_pairs,
        tour_report.relations["ANSWERS"].missed_unique_card_pairs,
        tour_report.relations["MODIFIES"].missed_unique_card_pairs,
        tour_qualifying,
    );

    // Cohort 2: OOD 94 decks × Batch 10 OOD pack
    println!(
        "[V7 E0] Running {} OOD games (94 OOD decks × Batch 10 pack)...",
        cfg.ood_games
    );
    let (ood_report, _ood_raw_qualifying, ood_mined_raw, _ood_observed_cards) =
        run_e0_cohort_parallel(
            "ood_94_batch10",
            cfg.ood_games,
            cfg.seed ^ 0x55AA_AA55_1234_5678,
            b10_pack,
            &ood_decks,
            &b10_sidecar,
            &allowed_ie,
        );
    println!(
        "[V7 E0] OOD cohort done in {:.2}s ({:.0} games/s): errors={}, records={}, out_of_table={}, missed_trig={}, missed_ans={}, missed_mod={}",
        ood_report.elapsed_secs,
        ood_report.games_per_sec,
        ood_report.error_games,
        ood_report.total_causal_records,
        ood_report.out_of_table_intent_event_count,
        ood_report.relations["TRIGGERS"].missed_unique_card_pairs,
        ood_report.relations["ANSWERS"].missed_unique_card_pairs,
        ood_report.relations["MODIFIES"].missed_unique_card_pairs,
    );

    // Strict card-pool partition for mined combos:
    // - `tournament_36`: strictly cards & tokens from the 36 tournament decks (`tour_deck_pool ∪ tour_observed_cards`)
    // - `ood_holdout_94`: strictly involves >= 1 OOD holdout card outside `tournament_36_all_cards` in `chain_cards`!
    let mut tournament_36_all_cards: HashSet<String> =
        tournament_36_non_sideboard_cards(&tour_decks);
    tournament_36_all_cards.extend(tour_observed_cards);

    let tour_filtered: Vec<_> = tour_mined
        .into_iter()
        .filter(|(_, _, p)| {
            p.chain_cards
                .iter()
                .all(|cid| tournament_36_all_cards.contains(cid))
        })
        .collect();

    let ood_filtered: Vec<_> = ood_mined_raw
        .into_iter()
        .filter(|(_, _, p)| {
            p.chain_cards
                .iter()
                .any(|cid| !tournament_36_all_cards.contains(cid))
        })
        .collect();
    let ood_filtered_count = ood_filtered.len();

    let tour_dataset = finalize_mined_dataset(
        "tournament_36",
        "v7_e0_tour",
        v6_pack,
        &tour_decks,
        cfg.tournament_games,
        tour_qualifying,
        tour_filtered,
        cfg.max_exported_combos,
        cfg.replay_samples,
    )?;

    let ood_dataset = finalize_mined_dataset(
        "ood_holdout_94",
        "v7_e0_ood",
        b10_pack,
        &ood_decks,
        cfg.ood_games,
        ood_filtered_count,
        ood_filtered,
        cfg.max_exported_combos,
        cfg.replay_samples,
    )?;

    println!(
        "[V7 E0] Auto-mined combos: tournament_36={} unique (replay {}/{}), ood_holdout_94={} unique (replay {}/{})",
        tour_dataset.exported_unique_problems,
        tour_dataset.replay_self_check_passed,
        tour_dataset.replay_self_check_sampled,
        ood_dataset.exported_unique_problems,
        ood_dataset.replay_self_check_passed,
        ood_dataset.replay_self_check_sampled,
    );

    let total_out_of_table =
        tour_report.out_of_table_intent_event_count + ood_report.out_of_table_intent_event_count;
    let total_missed: usize = ["TRIGGERS", "ANSWERS", "MODIFIES"]
        .into_iter()
        .map(|rel| {
            tour_report.relations[rel].missed_unique_card_pairs
                + ood_report.relations[rel].missed_unique_card_pairs
        })
        .sum();
    let all_hard_gates_passed = total_out_of_table == 0
        && total_missed == 0
        && tour_dataset.replay_self_check_passed == tour_dataset.replay_self_check_sampled
        && ood_dataset.replay_self_check_passed == ood_dataset.replay_self_check_sampled;

    let full_report = FullE0RecallReport {
        total_games: cfg.tournament_games + cfg.ood_games,
        total_error_games: tour_report.error_games + ood_report.error_games,
        total_elapsed_secs: overall_start.elapsed().as_secs_f64(),
        total_causal_records: tour_report.total_causal_records + ood_report.total_causal_records,
        total_intent_event_records: tour_report.total_intent_event_records
            + ood_report.total_intent_event_records,
        total_out_of_table_intent_events: total_out_of_table,
        all_hard_gates_passed,
        tournament_80k: tour_report,
        ood_20k: ood_report,
        spot_checks_v6,
        spot_checks_batch10,
    };

    let report_path = cfg.out_dir.join("e0_recall_report.json");
    let tour_combo_path = cfg.out_dir.join("auto_mined_combos_tournament.json");
    let ood_combo_path = cfg.out_dir.join("auto_mined_combos_ood.json");

    fs::write(
        &report_path,
        serde_json::to_vec_pretty(&full_report).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write {}: {e}", report_path.display()))?;
    fs::write(
        &tour_combo_path,
        serde_json::to_vec_pretty(&tour_dataset).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write {}: {e}", tour_combo_path.display()))?;
    fs::write(
        &ood_combo_path,
        serde_json::to_vec_pretty(&ood_dataset).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write {}: {e}", ood_combo_path.display()))?;

    if !all_hard_gates_passed {
        eprintln!(
            "[V7 E0 FAILED] out_of_table={}, total_missed_causal_pairs={} (inspect {})",
            total_out_of_table,
            total_missed,
            report_path.display()
        );
    } else {
        println!(
            "[V7 E0 PASSED] 100.00% causal recall across {} games in {:.2}s! Report: {}",
            full_report.total_games,
            full_report.total_elapsed_secs,
            report_path.display()
        );
    }

    Ok(all_hard_gates_passed)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
