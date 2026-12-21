//! Rayon multi-core pure-CPU E0 `10^5`-game causal recall verifier & precision/spot-check reporter (V7 Stage 1A.1 Module D).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tcg_core::{CardDefId, EntityId, choice::ChoiceSchema, random::Xoshiro256PlusPlus};
use tcg_riftbound::{
    duel::{CausalLedger, CausalRecord, Duel, RiftboundSession, SessionProgress},
    setup::{OpeningProgress, PreparedOpening, SeatZone},
};

use super::{
    combo_miner::{
        ActiveTurnWindow, MinedComboDataset, MinedComboProblem, MinedTargetFrame,
        TurnBoardSnapshot, extract_turn_combo_candidate, verify_mined_combo_replay,
    },
    sidecar::{LoadedSynergySidecar, StaticRelationMetrics, hex_lower, syn_bits},
};
use crate::{
    common::{folding::FoldingConfig, schema::BridgeAction},
    riftbound::{
        adapter::{candidate_native_indices, extract_choice_info, to_session_input},
        pack_store::{LoadedDeck, LoadedPack, load_pack_and_decks},
    },
    tactical_bot::{
        PersonaSuite, TacticalPersona, select_mulligan_handles, select_tactical_action_with_policy,
    },
};

#[derive(Clone, Debug, Default, Deserialize)]
struct IntentEmissionYaml {
    #[serde(default)]
    events: Vec<String>,
    #[serde(default)]
    derived_events: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct IntentEventsYamlFile {
    pub game_id: String,
    pub intents: BTreeMap<String, IntentEmissionYaml>,
}

/// Parsed allowlist of `(intent_kind -> allowed dialect event names)` from `tcg_database/games/riftbound/rulesets/intent-events.yaml`.
#[derive(Clone, Debug)]
pub struct AllowedIntentEvents {
    pub game_id: String,
    pub by_intent: HashMap<String, HashSet<String>>,
}

impl AllowedIntentEvents {
    pub fn from_yaml_path(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_yaml_str(&text)
    }

    pub fn from_yaml_str(text: &str) -> Result<Self, String> {
        let parsed: IntentEventsYamlFile = serde_saphyr::from_str(text)
            .map_err(|e| format!("failed to parse intent-events.yaml: {e}"))?;
        let mut by_intent = HashMap::with_capacity(parsed.intents.len());
        for (intent, spec) in parsed.intents {
            let mut set = HashSet::with_capacity(spec.events.len() + spec.derived_events.len());
            set.extend(spec.events);
            set.extend(spec.derived_events);
            by_intent.insert(intent, set);
        }
        Ok(Self {
            game_id: parsed.game_id,
            by_intent,
        })
    }

    #[inline]
    pub fn is_allowed(&self, intent_kind: &str, event_name: &str) -> bool {
        self.by_intent
            .get(intent_kind)
            .is_some_and(|events| events.contains(event_name))
    }
}

/// Recursively load all `.json` deck directories under `decks_root` against `pack_path`.
pub fn load_pack_and_decks_recursive(
    pack_path: &Path,
    decks_root: &Path,
) -> Result<(&'static LoadedPack, Vec<LoadedDeck>), String> {
    let mut dirs_with_json = Vec::new();
    collect_json_dirs(decks_root, &mut dirs_with_json)?;
    dirs_with_json.sort_unstable();
    if dirs_with_json.is_empty() {
        return Err(format!(
            "no deck JSON files found under {}",
            decks_root.display()
        ));
    }
    let mut pack_ref: Option<&'static LoadedPack> = None;
    let mut all_decks = Vec::new();
    for dir in dirs_with_json {
        let (pack, mut decks) = load_pack_and_decks(pack_path, &dir)?;
        pack_ref = Some(pack);
        all_decks.append(&mut decks);
    }
    all_decks.sort_by(|a, b| a.deck_id.cmp(&b.deck_id));
    Ok((pack_ref.unwrap(), all_decks))
}

fn collect_json_dirs(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("failed to read {}: {e}", dir.display()))?;
    let mut has_json = false;
    let mut subdirs = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry error in {}: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            subdirs.push(path);
        } else if path.extension().is_some_and(|ext| ext == "json") {
            has_json = true;
        }
    }
    if has_json {
        out.push(dir.to_path_buf());
    }
    for sub in subdirs {
        collect_json_dirs(&sub, out)?;
    }
    Ok(())
}

/// Diagnostic sample recorded whenever an observed causal edge is missing from the static sidecar.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct MissedCausalEdgeSample {
    pub relation: String,
    pub cause_card: String,
    pub target_card: String,
    pub same_seat: bool,
    pub detail: String,
    pub deck_0_id: String,
    pub deck_1_id: String,
    pub seed: u64,
    pub turn: u32,
}

/// Per-relation causal recall + static density + observed precision summary.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct RelationRecallSummary {
    pub total_observed_events: u64,
    pub same_seat_observed_events: u64,
    pub cross_seat_observed_events: u64,
    pub observed_unique_card_pairs: usize,
    pub covered_unique_card_pairs: usize,
    pub missed_unique_card_pairs: usize,
    pub recall: f64,
    pub static_directed_edges: usize,
    pub static_density: f64,
    /// Proportion of static directed edges actually exercised at least once in this game cohort.
    pub observed_precision: f64,
    pub static_specific_edges: usize,
    pub static_specific_ratio: f64,
    pub observed_specific_unique_pairs: usize,
    pub observed_specific_ratio: f64,
}

/// E0 verification report for one pack/deck cohort (e.g. 80k tournament or 20k OOD).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct E0CohortReport {
    pub cohort_name: String,
    pub pack_sha256: String,
    pub card_count: usize,
    pub deck_count: usize,
    pub games_run: usize,
    pub finished_games: usize,
    pub decision_capped_games: usize,
    pub error_games: usize,
    pub sample_game_errors: Vec<String>,
    pub elapsed_secs: f64,
    pub games_per_sec: f64,
    pub total_decisions: u64,
    pub total_causal_records: u64,
    pub total_intent_event_records: u64,
    pub distinct_observed_intent_event_pairs: usize,
    pub out_of_table_intent_event_count: usize,
    pub out_of_table_intent_events: BTreeMap<String, u64>,
    pub static_non_zero_cells: usize,
    pub static_overall_density: f64,
    pub static_loop_directed_edges: usize,
    pub relations: BTreeMap<String, RelationRecallSummary>,
    pub missed_edge_samples: Vec<MissedCausalEdgeSample>,
}

/// Spot-check verification entry written into `e0_recall_report.json` and asserted in unit tests.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SpotCheckDeckSummary {
    pub deck_id: String,
    pub unique_non_sideboard_cards: usize,
    pub ordered_distinct_pairs: usize,
    pub constructive_directed_edges: usize,
    pub constructive_density: f64,
    pub specific_constructive_edges: usize,
    pub loop_constructive_edges: usize,
    pub top_specific_edges: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SpotCheckReport {
    pub adaptatron_answers_gears_count: usize,
    pub adaptatron_triggers_gear_dies_targets: Vec<String>,
    pub adaptatron_enables_buff_consumers_sample: Vec<String>,
    pub spells_triggering_abandoned_hall_count: usize,
    pub abandoned_hall_spell_triggers_marked_specific: usize,
    pub abandoned_hall_triggers_might_threshold_targets: Vec<String>,
    pub manila_kennen: SpotCheckDeckSummary,
    pub budapest_master_yi: SpotCheckDeckSummary,
}

/// Top-level `target/v7-1a/e0_recall_report.json` structure.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FullE0RecallReport {
    pub total_games: usize,
    pub total_error_games: usize,
    pub total_elapsed_secs: f64,
    pub total_causal_records: u64,
    pub total_intent_event_records: u64,
    pub total_out_of_table_intent_events: usize,
    pub all_hard_gates_passed: bool,
    pub tournament_80k: E0CohortReport,
    pub ood_20k: E0CohortReport,
    pub spot_checks_v6: SpotCheckReport,
    pub spot_checks_batch10: SpotCheckReport,
}

#[derive(Default)]
struct ThreadAccumulator {
    finished_games: usize,
    capped_games: usize,
    error_games: usize,
    sample_errors: Vec<String>,
    total_decisions: u64,
    total_causal_records: u64,
    total_intent_event_records: u64,
    observed_intent_events: HashMap<(&'static str, String), u64>,
    out_of_table_intent_events: HashMap<String, u64>,

    trig_total: u64,
    trig_same: u64,
    trig_cross: u64,
    trig_pairs: HashSet<(u32, u32)>,

    ans_total: u64,
    ans_pairs: HashSet<(u32, u32)>,

    mod_total: u64,
    mod_same: u64,
    mod_cross: u64,
    mod_pairs: HashSet<(u32, u32)>,

    missed_samples: BTreeMap<(String, String, String), MissedCausalEdgeSample>,
    qualifying_turn_chains: usize,
    best_combos_by_sig: HashMap<String, (f32, MinedComboProblem)>,
    observed_cards: HashSet<u32>,
}

impl ThreadAccumulator {
    fn merge(mut self, other: Self) -> Self {
        self.finished_games += other.finished_games;
        self.capped_games += other.capped_games;
        self.error_games += other.error_games;
        for err in other.sample_errors {
            if self.sample_errors.len() < 32 {
                self.sample_errors.push(err);
            }
        }
        self.total_decisions += other.total_decisions;
        self.total_causal_records += other.total_causal_records;
        self.total_intent_event_records += other.total_intent_event_records;
        for (k, v) in other.observed_intent_events {
            *self.observed_intent_events.entry(k).or_insert(0) += v;
        }
        for (k, v) in other.out_of_table_intent_events {
            *self.out_of_table_intent_events.entry(k).or_insert(0) += v;
        }
        self.trig_total += other.trig_total;
        self.trig_same += other.trig_same;
        self.trig_cross += other.trig_cross;
        self.trig_pairs.extend(other.trig_pairs);

        self.ans_total += other.ans_total;
        self.ans_pairs.extend(other.ans_pairs);

        self.mod_total += other.mod_total;
        self.mod_same += other.mod_same;
        self.mod_cross += other.mod_cross;
        self.mod_pairs.extend(other.mod_pairs);

        for (k, sample) in other.missed_samples {
            if self.missed_samples.len() < 256 {
                self.missed_samples.entry(k).or_insert(sample);
            }
        }
        self.qualifying_turn_chains += other.qualifying_turn_chains;
        for (sig, (score, prob)) in other.best_combos_by_sig {
            match self.best_combos_by_sig.get(&sig) {
                Some((prev_score, _)) if *prev_score >= score => {}
                _ => {
                    self.best_combos_by_sig.insert(sig, (score, prob));
                }
            }
        }
        self.observed_cards.extend(other.observed_cards);
        self
    }
}

fn current_static_pairs(ledger: Option<&CausalLedger>) -> HashSet<(EntityId, EntityId)> {
    let mut set = HashSet::new();
    let Some(ledger) = ledger else {
        return set;
    };
    for &rec in ledger.records() {
        if let CausalRecord::Modify(m) = rec
            && m.is_static
        {
            set.insert((m.cause_entity.entity, m.target_entity.entity));
        }
    }
    set
}

#[allow(clippy::too_many_arguments)]
fn play_one_game_and_audit(
    game_idx: usize,
    base_seed: u64,
    pack: &'static LoadedPack,
    pack_sha256_hex: &str,
    decks: &[LoadedDeck],
    sidecar: &LoadedSynergySidecar,
    allowed_ie: &AllowedIntentEvents,
    personas: &[TacticalPersona],
    acc: &mut ThreadAccumulator,
) {
    let n_decks = decks.len();
    let da = game_idx % n_decks;
    let db = if n_decks <= 1 || game_idx.is_multiple_of(20) {
        da
    } else {
        (da + 1 + ((game_idx / n_decks) % (n_decks - 1))) % n_decks
    };
    let seed = base_seed.wrapping_add((game_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((da as u64) << 16)
        ^ (db as u64);

    let deck_0 = &decks[da];
    let deck_1 = &decks[db];

    // Assign diverse personas; include lookahead persona on 1/25 games to exercise CoW cloning in tactical_bot,
    // and fast 0-clone diverse personas on 24/25 games for high throughput & broad mechanic exploration.
    let fast_count = personas.len().saturating_sub(1).max(1);
    let p0_idx = if game_idx.is_multiple_of(25) {
        personas.len() - 1
    } else {
        (game_idx * 7) % fast_count
    };
    let p1_idx = if (game_idx + 11).is_multiple_of(25) {
        personas.len() - 1
    } else {
        (game_idx * 13 + 1) % fast_count
    };
    let seat_personas = [&personas[p0_idx], &personas[p1_idx]];
    let temperature = 0.65 + ((game_idx % 5) as f32) * 0.18;
    let epsilon = 0.12 + ((game_idx % 4) as f32) * 0.06;

    let prepared = match PreparedOpening::new(&pack.view, [&deck_0.spec, &deck_1.spec]) {
        Ok(p) => p,
        Err(e) => {
            acc.error_games += 1;
            if acc.sample_errors.len() < 32 {
                acc.sample_errors.push(format!(
                    "PreparedOpening({}, {}, seed={seed}): {e}",
                    deck_0.deck_id, deck_1.deck_id
                ));
            }
            return;
        }
    };
    let mut opening = match prepared.start(None, Xoshiro256PlusPlus::from_seed(seed)) {
        Ok(o) => o,
        Err(e) => {
            acc.error_games += 1;
            if acc.sample_errors.len() < 32 {
                acc.sample_errors
                    .push(format!("opening.start(seed={seed}): {e}"));
            }
            return;
        }
    };

    let mut mulligan_actions: [Vec<u16>; 2] = [Vec::new(), Vec::new()];
    for slot_mull in &mut mulligan_actions {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            acc.error_games += 1;
            if acc.sample_errors.len() < 32 {
                acc.sample_errors
                    .push(format!("missing mulligan request (seed={seed})"));
            }
            return;
        };
        let max_cost = seat_personas[usize::from(actor.index()).min(1)].mulligan_max_cost;
        let hand_zone = opening.zones().owned(actor, SeatZone::Hand);
        let (handles, indices) = match (opening.observe(actor), hand_zone) {
            (Some(view), Some(hz)) => {
                let picked = select_mulligan_handles(&view, pack, hz, max_cost);
                let cands = view.candidates().unwrap_or_default();
                let mut idxs = Vec::with_capacity(picked.len());
                let mut resolved_handles = Vec::with_capacity(picked.len());
                for h in picked {
                    if let Some(pos) = cands.iter().position(|c| c.subject == Some(h))
                        && let Ok(pos_u16) = u16::try_from(pos)
                    {
                        idxs.push(pos_u16);
                        resolved_handles.push(h);
                    }
                }
                idxs.sort_unstable();
                // Rebuild handles in sorted index order for deterministic replay
                let sorted_handles: Vec<_> = idxs
                    .iter()
                    .filter_map(|&idx| cands.get(usize::from(idx)).and_then(|c| c.subject))
                    .collect();
                let _ = resolved_handles;
                (sorted_handles, idxs)
            }
            _ => (Vec::new(), Vec::new()),
        };
        if let Err(e) = opening.submit_mulligan(actor, request_id, &handles) {
            acc.error_games += 1;
            if acc.sample_errors.len() < 32 {
                acc.sample_errors
                    .push(format!("submit_mulligan(seed={seed}): {e}"));
            }
            return;
        }
        *slot_mull = indices;
    }

    let Some(entry) = opening.into_beginning() else {
        acc.error_games += 1;
        if acc.sample_errors.len() < 32 {
            acc.sample_errors
                .push(format!("into_beginning None (seed={seed})"));
        }
        return;
    };
    let starting_seat = entry.first.index();

    let mut duel = match Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules)) {
        Ok(d) => d,
        Err(e) => {
            acc.error_games += 1;
            if acc.sample_errors.len() < 32 {
                acc.sample_errors
                    .push(format!("Duel::from_prepared(seed={seed}): {e}"));
            }
            return;
        }
    };
    duel.enable_causal_ledger();
    let mut session = RiftboundSession::new(duel);
    let mut bot_rng = Xoshiro256PlusPlus::from_seed(seed ^ 0xA5A5_5A5A_F0F0_0F0F);

    let folding = FoldingConfig::default();
    let max_decisions = 1024usize;
    let mut recorded_actions: Vec<BridgeAction> = Vec::with_capacity(192);
    let mut active_window: Option<ActiveTurnWindow> = None;
    let mut had_error = false;
    let mut finished_normally = false;

    for _step in 0..max_decisions {
        match session.advance() {
            Ok(SessionProgress::Finished { .. }) => {
                finished_normally = true;
                break;
            }
            Ok(SessionProgress::Choice(req)) => {
                let duel_turn = session.duel().turn().turn();
                let active_turn_seat = session.duel().turn().active();

                // Close completed turn window when turn counter advances
                if let Some(prev_win) = active_window.as_ref()
                    && prev_win.turn != duel_turn
                {
                    if let Some((sig, score, prob)) = extract_turn_combo_candidate(
                        prev_win,
                        session.duel(),
                        pack,
                        pack_sha256_hex,
                        &deck_0.deck_id,
                        &deck_1.deck_id,
                        seed,
                        starting_seat,
                        &mulligan_actions,
                        &recorded_actions,
                    ) {
                        acc.qualifying_turn_chains += 1;
                        match acc.best_combos_by_sig.get(&sig) {
                            Some((prev_score, _)) if *prev_score >= score => {}
                            _ => {
                                acc.best_combos_by_sig.insert(sig, (score, prob));
                            }
                        }
                    }
                    active_window = None;
                }

                let indices = candidate_native_indices(&session, pack, req, folding);
                let legal_count = session
                    .observe(req.actor)
                    .map_or(0, |view| extract_choice_info(&view, Some(req)).1);

                // Open turn window on the active turn owner's first non-trivial decision frame of `duel_turn`
                if active_window.is_none() && req.actor == active_turn_seat && legal_count > 1 {
                    let pre_static = current_static_pairs(session.duel().causal_ledger());
                    let start_ledger_len =
                        session.duel().causal_ledger().map_or(0, CausalLedger::len);
                    active_window = Some(ActiveTurnWindow {
                        turn: duel_turn,
                        actor: active_turn_seat,
                        target_frame: MinedTargetFrame {
                            decision_index: recorded_actions.len(),
                            turn: duel_turn,
                            actor_seat: req.actor.index(),
                            request_id: req.request.get(),
                            phase_debug: format!("{:?}", req.phase),
                            legal_candidate_count: legal_count,
                        },
                        start_action_len: recorded_actions.len(),
                        start_ledger_len,
                        before: TurnBoardSnapshot::capture(session.duel(), pack, active_turn_seat),
                        pre_existing_static_pairs: pre_static,
                    });
                }

                // Choose action via tactical_bot (with equivalent-rune folding + Pass/EndTurn protection)
                let persona = seat_personas[usize::from(req.actor.index()).min(1)];
                let public_action = select_tactical_action_with_policy(
                    &session,
                    pack,
                    req,
                    persona,
                    temperature,
                    epsilon,
                    &mut bot_rng,
                    &indices,
                )
                .action;

                let native_action = match public_action {
                    BridgeAction::Option(pub_idx) => {
                        let native = indices.get(usize::from(pub_idx)).copied().unwrap_or(0);
                        BridgeAction::Option(native)
                    }
                    other => other,
                };

                // Fallback guard if an emptyOption ever occurred on a 1-option schema
                let final_action = if let BridgeAction::Option(idx) = &native_action
                    && session.observe(req.actor).and_then(|v| v.choice_schema())
                        == Some(ChoiceSchema::Option)
                    && usize::from(*idx) >= legal_count
                    && legal_count > 0
                {
                    BridgeAction::Option(0)
                } else {
                    native_action
                };

                let input = to_session_input(&session, req, &final_action);
                if let Err(e) = session.submit(req.actor, req.request, &input) {
                    had_error = true;
                    acc.error_games += 1;
                    if acc.sample_errors.len() < 32 {
                        acc.sample_errors.push(format!(
                            "submit error ({} vs {}, seed={seed}, step={}, req={:?}, act={final_action:?}): {e}",
                            deck_0.deck_id,
                            deck_1.deck_id,
                            recorded_actions.len(),
                            req.phase
                        ));
                    }
                    break;
                }
                recorded_actions.push(final_action);
            }
            Err(e) => {
                had_error = true;
                acc.error_games += 1;
                if acc.sample_errors.len() < 32 {
                    acc.sample_errors.push(format!(
                        "advance error ({} vs {}, seed={seed}, step={}): {e}",
                        deck_0.deck_id,
                        deck_1.deck_id,
                        recorded_actions.len()
                    ));
                }
                break;
            }
        }
    }

    if !had_error {
        if finished_normally {
            acc.finished_games += 1;
        } else {
            acc.capped_games += 1;
        }
        // Check final turn window (e.g. game-winning combo turn!)
        if let Some(prev_win) = active_window.as_ref()
            && let Some((sig, score, prob)) = extract_turn_combo_candidate(
                prev_win,
                session.duel(),
                pack,
                pack_sha256_hex,
                &deck_0.deck_id,
                &deck_1.deck_id,
                seed,
                starting_seat,
                &mulligan_actions,
                &recorded_actions,
            )
        {
            acc.qualifying_turn_chains += 1;
            match acc.best_combos_by_sig.get(&sig) {
                Some((prev_score, _)) if *prev_score >= score => {}
                _ => {
                    acc.best_combos_by_sig.insert(sig, (score, prob));
                }
            }
        }
    }

    acc.total_decisions += recorded_actions.len() as u64;

    // Audit every causal fact recorded in this match against `intent-events.yaml` and `sidecar`!
    let duel = session.duel();
    let Some(ledger) = duel.causal_ledger() else {
        return;
    };
    let records = ledger.records();
    acc.total_causal_records += records.len() as u64;

    for &rec in records {
        match rec {
            CausalRecord::IntentEvent(ie) => {
                acc.total_intent_event_records += 1;
                let ev_name = duel
                    .event_name(ie.event_kind)
                    .unwrap_or("<unknown_event_kind>");
                *acc.observed_intent_events
                    .entry((ie.intent_kind, ev_name.to_owned()))
                    .or_insert(0) += 1;
                if !allowed_ie.is_allowed(ie.intent_kind, ev_name) {
                    let key = format!("{} -> {}", ie.intent_kind, ev_name);
                    *acc.out_of_table_intent_events.entry(key).or_insert(0) += 1;
                }
            }
            CausalRecord::Trigger(t) => {
                acc.trig_total += 1;
                let same_seat = t.cause.actor == t.triggered_controller;
                if same_seat {
                    acc.trig_same += 1;
                } else {
                    acc.trig_cross += 1;
                }
                acc.observed_cards.insert(t.cause_card.0);
                acc.observed_cards.insert(t.triggered_card.0);
                let is_new = acc.trig_pairs.insert((t.cause_card.0, t.triggered_card.0));
                if is_new
                    && !sidecar.triggers(t.cause_card, t.triggered_card)
                    && acc.missed_samples.len() < 256
                {
                    let ev_name = duel.event_name(t.event_kind).unwrap_or("unknown");
                    let cause_slug = pack.card_ids[t.cause_card.0 as usize].clone();
                    let target_slug = pack.card_ids[t.triggered_card.0 as usize].clone();
                    acc.missed_samples
                        .entry((
                            "TRIGGERS".to_owned(),
                            cause_slug.clone(),
                            target_slug.clone(),
                        ))
                        .or_insert(MissedCausalEdgeSample {
                            relation: "TRIGGERS".to_owned(),
                            cause_card: cause_slug,
                            target_card: target_slug,
                            same_seat,
                            detail: format!("event={ev_name}"),
                            deck_0_id: deck_0.deck_id.clone(),
                            deck_1_id: deck_1.deck_id.clone(),
                            seed,
                            turn: t.turn,
                        });
                }
            }
            CausalRecord::Answer(a) => {
                acc.ans_total += 1;
                acc.observed_cards.insert(a.cause_card.0);
                acc.observed_cards.insert(a.target_card.0);
                let is_new = acc.ans_pairs.insert((a.cause_card.0, a.target_card.0));
                if is_new
                    && !sidecar.answers(a.cause_card, a.target_card)
                    && acc.missed_samples.len() < 256
                {
                    let cause_slug = pack.card_ids[a.cause_card.0 as usize].clone();
                    let target_slug = pack.card_ids[a.target_card.0 as usize].clone();
                    acc.missed_samples
                        .entry((
                            "ANSWERS".to_owned(),
                            cause_slug.clone(),
                            target_slug.clone(),
                        ))
                        .or_insert(MissedCausalEdgeSample {
                            relation: "ANSWERS".to_owned(),
                            cause_card: cause_slug,
                            target_card: target_slug,
                            same_seat: false,
                            detail: format!("kind={}", a.kind),
                            deck_0_id: deck_0.deck_id.clone(),
                            deck_1_id: deck_1.deck_id.clone(),
                            seed,
                            turn: a.turn,
                        });
                }
            }
            CausalRecord::Modify(m) => {
                acc.mod_total += 1;
                let same_seat = m.cause_actor == m.target_controller;
                if same_seat {
                    acc.mod_same += 1;
                } else {
                    acc.mod_cross += 1;
                }
                acc.observed_cards.insert(m.cause_card.0);
                acc.observed_cards.insert(m.target_card.0);
                let is_new = acc.mod_pairs.insert((m.cause_card.0, m.target_card.0));
                if is_new
                    && !sidecar.modifies(m.cause_card, m.target_card)
                    && acc.missed_samples.len() < 256
                {
                    let cause_slug = pack.card_ids[m.cause_card.0 as usize].clone();
                    let target_slug = pack.card_ids[m.target_card.0 as usize].clone();
                    acc.missed_samples
                        .entry((
                            "MODIFIES".to_owned(),
                            cause_slug.clone(),
                            target_slug.clone(),
                        ))
                        .or_insert(MissedCausalEdgeSample {
                            relation: "MODIFIES".to_owned(),
                            cause_card: cause_slug,
                            target_card: target_slug,
                            same_seat,
                            detail: format!("is_static={}", m.is_static),
                            deck_0_id: deck_0.deck_id.clone(),
                            deck_1_id: deck_1.deck_id.clone(),
                            seed,
                            turn: m.turn,
                        });
                }
            }
        }
    }
}

fn summarize_relation(
    total_obs: u64,
    same_obs: u64,
    cross_obs: u64,
    pairs: &HashSet<(u32, u32)>,
    sidecar: &LoadedSynergySidecar,
    fwd_bit: u16,
    static_metrics: StaticRelationMetrics,
) -> RelationRecallSummary {
    let obs_unique = pairs.len();
    let mut covered = 0usize;
    let mut obs_spec = 0usize;
    for &(a, b) in pairs {
        let cell = sidecar.bits(CardDefId(a), CardDefId(b));
        if cell & fwd_bit != 0 {
            covered += 1;
            if cell & syn_bits::SPECIFIC != 0 {
                obs_spec += 1;
            }
        }
    }
    let missed = obs_unique.saturating_sub(covered);
    let recall = if obs_unique == 0 {
        1.0
    } else {
        covered as f64 / obs_unique as f64
    };
    let observed_precision = if static_metrics.static_directed_edges == 0 {
        0.0
    } else {
        covered as f64 / static_metrics.static_directed_edges as f64
    };
    RelationRecallSummary {
        total_observed_events: total_obs,
        same_seat_observed_events: same_obs,
        cross_seat_observed_events: cross_obs,
        observed_unique_card_pairs: obs_unique,
        covered_unique_card_pairs: covered,
        missed_unique_card_pairs: missed,
        recall,
        static_directed_edges: static_metrics.static_directed_edges,
        static_density: static_metrics.static_density,
        observed_precision,
        static_specific_edges: static_metrics.static_specific_edges,
        static_specific_ratio: static_metrics.static_specific_ratio,
        observed_specific_unique_pairs: obs_spec,
        observed_specific_ratio: if obs_unique == 0 {
            0.0
        } else {
            obs_spec as f64 / obs_unique as f64
        },
    }
}

pub type RawMinedCandidate = (String, f32, MinedComboProblem);
pub type E0CohortRunOutput = (
    E0CohortReport,
    usize,
    Vec<RawMinedCandidate>,
    HashSet<String>,
);

/// Run a parallel Rayon cohort of `num_games` matches, returning `(E0CohortReport, qualifying_chains, mined_candidates, observed_card_ids)`.
#[allow(clippy::too_many_arguments)]
pub fn run_e0_cohort_parallel(
    cohort_name: &str,
    num_games: usize,
    base_seed: u64,
    pack: &'static LoadedPack,
    decks: &[LoadedDeck],
    sidecar: &LoadedSynergySidecar,
    allowed_ie: &AllowedIntentEvents,
) -> E0CohortRunOutput {
    let started = Instant::now();
    let pack_sha256_hex = hex_lower(&pack.sha256);
    let personas = PersonaSuite::default_suite().personas;

    let acc = (0..num_games)
        .into_par_iter()
        .fold(ThreadAccumulator::default, |mut local, game_idx| {
            play_one_game_and_audit(
                game_idx,
                base_seed,
                pack,
                &pack_sha256_hex,
                decks,
                sidecar,
                allowed_ie,
                &personas,
                &mut local,
            );
            local
        })
        .reduce(ThreadAccumulator::default, ThreadAccumulator::merge);

    let elapsed_secs = started.elapsed().as_secs_f64();
    let (static_map, non_zero_cells, loop_edges) = sidecar.compute_static_summary();

    let mut relations = BTreeMap::new();
    relations.insert(
        "TRIGGERS".to_owned(),
        summarize_relation(
            acc.trig_total,
            acc.trig_same,
            acc.trig_cross,
            &acc.trig_pairs,
            sidecar,
            syn_bits::TRIGGERS_FWD,
            static_map.get("TRIGGERS").copied().unwrap_or_default(),
        ),
    );
    relations.insert(
        "ANSWERS".to_owned(),
        summarize_relation(
            acc.ans_total,
            0,
            acc.ans_total,
            &acc.ans_pairs,
            sidecar,
            syn_bits::ANSWERS_FWD,
            static_map.get("ANSWERS").copied().unwrap_or_default(),
        ),
    );
    relations.insert(
        "MODIFIES".to_owned(),
        summarize_relation(
            acc.mod_total,
            acc.mod_same,
            acc.mod_cross,
            &acc.mod_pairs,
            sidecar,
            syn_bits::MODIFIES_FWD,
            static_map.get("MODIFIES").copied().unwrap_or_default(),
        ),
    );
    for static_only in ["ENABLES", "FETCHES", "SUPPRESSES"] {
        let sm = static_map.get(static_only).copied().unwrap_or_default();
        relations.insert(
            static_only.to_owned(),
            RelationRecallSummary {
                static_directed_edges: sm.static_directed_edges,
                static_density: sm.static_density,
                static_specific_edges: sm.static_specific_edges,
                static_specific_ratio: sm.static_specific_ratio,
                recall: 1.0,
                ..RelationRecallSummary::default()
            },
        );
    }

    let mut out_of_table_sorted = BTreeMap::new();
    for (k, v) in acc.out_of_table_intent_events {
        out_of_table_sorted.insert(k, v);
    }

    let total_cells = (sidecar.card_count * sidecar.card_count).max(1) as f64;
    let report = E0CohortReport {
        cohort_name: cohort_name.to_owned(),
        pack_sha256: pack_sha256_hex,
        card_count: sidecar.card_count,
        deck_count: decks.len(),
        games_run: num_games,
        finished_games: acc.finished_games,
        decision_capped_games: acc.capped_games,
        error_games: acc.error_games,
        sample_game_errors: acc.sample_errors,
        elapsed_secs,
        games_per_sec: if elapsed_secs > 0.0 {
            num_games as f64 / elapsed_secs
        } else {
            0.0
        },
        total_decisions: acc.total_decisions,
        total_causal_records: acc.total_causal_records,
        total_intent_event_records: acc.total_intent_event_records,
        distinct_observed_intent_event_pairs: acc.observed_intent_events.len(),
        out_of_table_intent_event_count: out_of_table_sorted.len(),
        out_of_table_intent_events: out_of_table_sorted,
        static_non_zero_cells: non_zero_cells,
        static_overall_density: non_zero_cells as f64 / total_cells,
        static_loop_directed_edges: loop_edges,
        relations,
        missed_edge_samples: acc.missed_samples.into_values().collect(),
    };

    let mined: Vec<(String, f32, MinedComboProblem)> = acc
        .best_combos_by_sig
        .into_iter()
        .map(|(sig, (score, prob))| (sig, score, prob))
        .collect();
    let observed_card_ids: HashSet<String> = acc
        .observed_cards
        .into_iter()
        .filter_map(|id| pack.card_ids.get(id as usize).cloned())
        .collect();

    (report, acc.qualifying_turn_chains, mined, observed_card_ids)
}

/// Build the finalized, deterministically ordered [`MinedComboDataset`] and run replay self-checks.
#[allow(clippy::too_many_arguments)]
pub fn finalize_mined_dataset(
    split_name: &str,
    id_prefix: &str,
    pack: &LoadedPack,
    decks: &[LoadedDeck],
    games_scanned: usize,
    total_qualifying_turn_chains: usize,
    mut candidates: Vec<(String, f32, MinedComboProblem)>,
    max_exported: usize,
    replay_sample_limit: usize,
) -> Result<MinedComboDataset, String> {
    candidates.sort_by(|a, b| {
        b.2.chain_edge_count
            .cmp(&a.2.chain_edge_count)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });
    candidates.truncate(max_exported);

    let mut edge_length_distribution: BTreeMap<String, usize> = BTreeMap::new();
    let mut node_length_distribution: BTreeMap<String, usize> = BTreeMap::new();
    let mut problems = Vec::with_capacity(candidates.len());

    for (idx, (_sig, _score, mut prob)) in candidates.into_iter().enumerate() {
        prob.problem_id = format!("{id_prefix}_{:04}", idx + 1);
        prob.split = split_name.to_owned();
        *edge_length_distribution
            .entry(prob.chain_edge_count.to_string())
            .or_insert(0) += 1;
        *node_length_distribution
            .entry(prob.chain_node_count.to_string())
            .or_insert(0) += 1;
        problems.push(prob);
    }

    let decks_by_id: HashMap<String, &LoadedDeck> =
        decks.iter().map(|d| (d.deck_id.clone(), d)).collect();
    let sample_count = problems.len().min(replay_sample_limit);
    let mut passed = 0usize;
    for prob in problems.iter().take(sample_count) {
        verify_mined_combo_replay(pack, &decks_by_id, prob)?;
        passed += 1;
    }
    let pass_rate = if sample_count == 0 {
        1.0
    } else {
        passed as f64 / sample_count as f64
    };

    Ok(MinedComboDataset {
        split: split_name.to_owned(),
        pack_sha256: hex_lower(&pack.sha256),
        games_scanned,
        total_qualifying_turn_chains_observed: total_qualifying_turn_chains,
        exported_unique_problems: problems.len(),
        edge_length_distribution,
        node_length_distribution,
        replay_self_check_sampled: sample_count,
        replay_self_check_passed: passed,
        replay_self_check_pass_rate: pass_rate,
        problems,
    })
}

/// Collect all non-sideboard card IDs appearing in the 36 tournament reference decks.
pub fn tournament_36_non_sideboard_cards(tournament_decks: &[LoadedDeck]) -> HashSet<String> {
    let mut set = HashSet::new();
    for deck in tournament_decks {
        for (sec_name, entries) in &deck.spec.sections {
            if sec_name == "sideboard" {
                continue;
            }
            for entry in entries {
                set.insert(entry.card_id.clone());
            }
        }
    }
    set
}

/// Run the spot-check audit on `adaptatron`, `abandoned-hall`, `manila-kennen`, and `budapest-master-yi`.
pub fn evaluate_spot_checks(
    pack: &LoadedPack,
    sidecar: &LoadedSynergySidecar,
    tournament_decks: &[LoadedDeck],
) -> Result<SpotCheckReport, String> {
    let def_of = |slug: &str| -> Result<CardDefId, String> {
        pack.id_to_def
            .get(slug)
            .copied()
            .ok_or_else(|| format!("missing card '{slug}' in pack"))
    };

    let adaptatron = def_of("riftbound:adaptatron")?;
    let abandoned_hall = def_of("riftbound:abandoned-hall")?;

    let mut adaptatron_answers_gears_count = 0usize;
    let mut adaptatron_enables_buff_consumers_sample = Vec::new();
    let mut spells_triggering_abandoned_hall_count = 0usize;
    let mut abandoned_hall_spell_triggers_marked_specific = 0usize;

    for (idx, cid) in pack.card_ids.iter().enumerate() {
        let def = CardDefId(idx as u32);
        let meta = pack.quick_meta(def);
        if meta.is_gear && sidecar.answers(adaptatron, def) {
            adaptatron_answers_gears_count += 1;
        }
        if sidecar.enables(adaptatron, def) && adaptatron_enables_buff_consumers_sample.len() < 16 {
            adaptatron_enables_buff_consumers_sample.push(cid.clone());
        }
        if meta.is_spell && sidecar.triggers(def, abandoned_hall) {
            spells_triggering_abandoned_hall_count += 1;
            let cell = sidecar.bits(def, abandoned_hall);
            if (cell & !syn_bits::SPECIFIC) == syn_bits::TRIGGERS_FWD
                && (cell & syn_bits::SPECIFIC != 0)
            {
                abandoned_hall_spell_triggers_marked_specific += 1;
            }
        }
    }

    let gear_dies_candidates = [
        "riftbound:battlefield-armorer",
        "riftbound:bomb",
        "riftbound:gravity-field",
        "riftbound:sprite-fountain",
        "riftbound:treasure-trove",
    ];
    let mut adaptatron_triggers_gear_dies_targets = Vec::new();
    for slug in gear_dies_candidates {
        if let Some(&def) = pack.id_to_def.get(slug)
            && sidecar.triggers(adaptatron, def)
        {
            adaptatron_triggers_gear_dies_targets.push(slug.to_owned());
        }
    }

    let might_up_candidates = ["riftbound:fiora-worthy", "riftbound:grand-duelist"];
    let mut abandoned_hall_triggers_might_threshold_targets = Vec::new();
    for slug in might_up_candidates {
        if let Some(&def) = pack.id_to_def.get(slug)
            && sidecar.triggers(abandoned_hall, def)
        {
            abandoned_hall_triggers_might_threshold_targets.push(slug.to_owned());
        }
    }

    let manila_kennen = summarize_deck_graph(pack, sidecar, tournament_decks, "manila-kennen")?;
    let budapest_master_yi =
        summarize_deck_graph(pack, sidecar, tournament_decks, "budapest-master-yi")?;

    Ok(SpotCheckReport {
        adaptatron_answers_gears_count,
        adaptatron_triggers_gear_dies_targets,
        adaptatron_enables_buff_consumers_sample,
        spells_triggering_abandoned_hall_count,
        abandoned_hall_spell_triggers_marked_specific,
        abandoned_hall_triggers_might_threshold_targets,
        manila_kennen,
        budapest_master_yi,
    })
}

fn summarize_deck_graph(
    pack: &LoadedPack,
    sidecar: &LoadedSynergySidecar,
    decks: &[LoadedDeck],
    deck_id: &str,
) -> Result<SpotCheckDeckSummary, String> {
    let deck = decks
        .iter()
        .find(|d| d.deck_id == deck_id)
        .ok_or_else(|| format!("missing deck '{deck_id}'"))?;
    let mut unique_slugs = BTreeSet::new();
    for (sec, entries) in &deck.spec.sections {
        if sec == "sideboard" {
            continue;
        }
        for e in entries {
            unique_slugs.insert(e.card_id.clone());
        }
    }
    let cards: Vec<(String, CardDefId)> = unique_slugs
        .into_iter()
        .filter_map(|slug| pack.id_to_def.get(&slug).copied().map(|def| (slug, def)))
        .collect();
    let k = cards.len();
    let ordered_pairs = k * k.saturating_sub(1);
    let mut constructive = 0usize;
    let mut specific_count = 0usize;
    let mut loop_count = 0usize;
    let mut top_specific_edges = Vec::new();

    for (slug_a, def_a) in &cards {
        for (slug_b, def_b) in &cards {
            if def_a == def_b {
                continue;
            }
            let bits = sidecar.bits(*def_a, *def_b);
            let own_fwd = bits & syn_bits::CONTINUATION_FWD;
            if own_fwd != 0 {
                constructive += 1;
                if bits & syn_bits::LOOP != 0 {
                    loop_count += 1;
                }
                if bits & syn_bits::SPECIFIC != 0 {
                    specific_count += 1;
                    let mut labels = Vec::new();
                    if own_fwd & syn_bits::TRIGGERS_FWD != 0 {
                        labels.push("TRIGGERS");
                    }
                    if own_fwd & syn_bits::ENABLES_FWD != 0 {
                        labels.push("ENABLES");
                    }
                    if own_fwd & syn_bits::MODIFIES_FWD != 0 {
                        labels.push("MODIFIES");
                    }
                    if own_fwd & syn_bits::FETCHES_FWD != 0 {
                        labels.push("FETCHES");
                    }
                    if bits & syn_bits::LOOP != 0 {
                        labels.push("LOOP");
                    }
                    top_specific_edges.push(format!(
                        "{} -> {} [{}]",
                        slug_a.strip_prefix("riftbound:").unwrap_or(slug_a),
                        slug_b.strip_prefix("riftbound:").unwrap_or(slug_b),
                        labels.join("|")
                    ));
                }
            }
        }
    }

    Ok(SpotCheckDeckSummary {
        deck_id: deck_id.to_owned(),
        unique_non_sideboard_cards: k,
        ordered_distinct_pairs: ordered_pairs,
        constructive_directed_edges: constructive,
        constructive_density: if ordered_pairs == 0 {
            0.0
        } else {
            constructive as f64 / ordered_pairs as f64
        },
        specific_constructive_edges: specific_count,
        loop_constructive_edges: loop_count,
        top_specific_edges,
    })
}
