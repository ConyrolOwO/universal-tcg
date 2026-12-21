//! Phase 3: forward-guided differential replay driver.
//!
//! The driver owns the authoritative `RiftboundSession`, walks the rewind-folded
//! replay target states in order, maps each kernel decision onto the next replay
//! macro delta, submits the native action, and diffs kernel state against the
//! replay at every checkpoint. Divergences are sliced for the four-way audit.

mod probe;
mod segments;

pub use segments::{RecoverySite, RecoveryTrial, Rejoin};
mod selection;

use selection::choose_submission;

use serde::Serialize;
use serde_json::json;
use tcg_core::{SeatId, choice::ChoiceSchema, observation::OpaqueHandle, random::RngSource};
use tcg_riftbound::duel::{
    Duel, RiftboundSession, SessionInput, SessionPhase, SessionProgress, SessionRequest,
};
use tcg_riftbound::setup::{PreparedOpening, SeatZone};

use crate::kernel_setup::TapeRng;
use crate::snapshot::{self, Difference, Snapshot, Symbols};
use riftatlas_import::fold::Step;
use riftatlas_import::intent::MacroIntent;
use riftatlas_import::model::Replay;
use riftatlas_import::pack_index::CardIndex;

const PRIORITY_PLAY_UNIT: u16 = 0x200;
const PRIORITY_PLAY_GEAR: u16 = 0x201;
const PRIORITY_MOVE: u16 = 0x202;
const PRIORITY_END_TURN: u16 = 0x203;
const PRIORITY_PASS: u16 = 0x204;
const PRIORITY_DEFERRED: u16 = 0x205;
const PRIORITY_PLAY_SPELL: u16 = 0x206;
const PRIORITY_HIDE: u16 = 0x207;
const PRIORITY_ACTIVATE_GEAR: u16 = 0x208;
const MOVE_UNIT_ACTION: u16 = 0x340;
const SPELL_TARGET_ACTION: u16 = 0x220;
const PREDICT_KEEP: u16 = 0x240;
const PREDICT_RECYCLE: u16 = 0x241;
const RUNE_EXHAUST: u16 = 0x100;
const RUNE_RECYCLE: u16 = 0x101;

pub fn kind_name(kind: u16) -> String {
    match kind {
        PRIORITY_PLAY_UNIT => "play_unit".into(),
        PRIORITY_PLAY_GEAR => "play_gear".into(),
        PRIORITY_MOVE => "move".into(),
        PRIORITY_END_TURN => "end_turn".into(),
        PRIORITY_PASS => "pass".into(),
        PRIORITY_DEFERRED => "deferred".into(),
        PRIORITY_PLAY_SPELL => "play_spell".into(),
        PRIORITY_HIDE => "hide".into(),
        PRIORITY_ACTIVATE_GEAR => "activate_gear".into(),
        RUNE_EXHAUST => "tap_rune".into(),
        RUNE_RECYCLE => "recycle_rune".into(),
        other => format!("kind_0x{other:03x}"),
    }
}

#[derive(Clone, Debug)]
pub struct DriverOptions {
    pub max_decisions: usize,
    pub verbose: bool,
}

impl Default for DriverOptions {
    fn default() -> Self {
        Self {
            max_decisions: 900,
            verbose: false,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct CandidateView {
    pub index: usize,
    pub kind: String,
    pub kind_code: u16,
    pub subject: Option<String>,
    pub subject_zone: Option<u8>,
    pub target: Option<String>,
    pub aux: u16,
    pub flags: u16,
}

#[derive(Clone, Debug, Serialize)]
pub struct DecisionRecord {
    pub decision: usize,
    pub raw_cursor: usize,
    pub target_raw: Option<usize>,
    pub actor: Option<u8>,
    pub phase: String,
    pub request: u32,
    pub candidates: Vec<CandidateView>,
    pub chosen: Option<String>,
    pub chosen_input: Option<String>,
    pub distance_before: usize,
    pub distance_after: Option<usize>,
    pub matched_raw: Option<usize>,
    pub note: Option<String>,
    pub replay_intent: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Checkpoint {
    pub raw_frame: usize,
    pub kind: &'static str,
    pub decision: Option<usize>,
    pub distance: Option<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AnchoredProof<P> {
    pub decision: usize,
    pub raw_from: usize,
    pub raw_target: usize,
    pub checkpoint_raw: Option<usize>,
    #[serde(skip)]
    pub human_source_raw: Option<usize>,
    pub proof: Option<P>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DivergenceSlice {
    pub decision: usize,
    pub raw_cursor: usize,
    pub target_raw: Option<usize>,
    pub turn: Option<u32>,
    pub classification: String,
    pub reason: String,
    pub actor: Option<u8>,
    pub phase: String,
    pub request: u32,
    pub replay_window: Vec<serde_json::Value>,
    pub kernel_state: serde_json::Value,
    pub replay_target_state: serde_json::Value,
    pub state_diffs: Vec<Difference>,
    pub candidates: Vec<CandidateView>,
    pub legal_candidate_count: usize,
    pub rule_evidence: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DriverReport<P> {
    #[serde(skip)]
    pub recovery_site: Option<RecoverySite>,
    #[serde(skip)]
    pub rejoin: Option<Rejoin>,
    pub game: String,
    pub ok: bool,
    pub classification: String,
    pub decisions: usize,
    pub submitted_decisions: usize,
    pub checkpoints_passed: usize,
    pub matched_frames: usize,
    pub macro_checkpoints: Vec<Checkpoint>,
    #[serde(rename = "feat4_proofs")]
    pub proofs: Vec<AnchoredProof<P>>,
    pub terminal: serde_json::Value,
    pub total_replay_steps: usize,
    pub aligned_steps: usize,
    pub first_main_raw: usize,
    pub final_replay_raw: usize,
    pub turn_reached: Option<u32>,
    pub score: [u32; 2],
    pub winner: Option<u8>,
    pub battlefield_mapping: Option<usize>,
    pub divergence: Option<DivergenceSlice>,
    pub decisions_log: Vec<DecisionRecord>,
    pub notes: Vec<String>,
}

fn seat(seat: u8) -> SeatId {
    SeatId::new(seat).expect("duel seats are 0..2")
}

/// Immutable per-step replay target.
struct TargetState {
    step: Step,
    snapshot: Snapshot,
    intent: Option<usize>,
    targets_declared: Vec<(u8, String)>,
    causal_raw: Option<usize>,
}

/// Attach caller-owned evidence to a native decision. On failure the driver
/// submits to a private kernel fork and records the gap without a proof.
pub trait DecisionJournal {
    type Proof;

    fn rejoin(&mut self);
    fn submit(
        &mut self,
        session: &mut RiftboundSession<'_, TapeRng>,
        request: SessionRequest,
        input: &SessionInput,
        first: SeatId,
    ) -> Result<(Self::Proof, SessionProgress), String>;
}

pub fn run_branch<J: DecisionJournal>(
    id: String,
    replay: Replay,
    pack: &'static tcg_pack::PackView<'static>,
    options: &DriverOptions,
    trial: Option<&RecoveryTrial>,
    mut journal: J,
) -> Result<DriverReport<J::Proof>, String> {
    let folded = riftatlas_import::fold::fold(&replay);
    if !folded.unresolved.is_empty() {
        return Err(
            "the effective replay cannot be reconstructed after an unresolved rewind".into(),
        );
    }
    let normalization = riftatlas_import::intent::normalize(&replay, &folded);
    let frame_intents: std::collections::BTreeMap<usize, usize> = normalization
        .intents
        .iter()
        .enumerate()
        .flat_map(|(index, intent)| intent.frames.iter().map(move |&raw| (raw, index)))
        .collect();
    let index = CardIndex::new(pack.body);
    let reconstruction = riftatlas_import::recon::reconstruct(&id, &replay, &index)?;
    let symbols = Symbols::from_pack(pack.body);

    // ---- authoritative opening -------------------------------------------------
    let opening = PreparedOpening::new(pack, reconstruction.deck_specs())
        .map_err(|error| format!("prepared opening: {error}"))?;
    let first = seat(reconstruction.first_seat);
    let mut opening = opening
        .start(Some(first), TapeRng::new(reconstruction.rng_tape.clone()))
        .map_err(|error| format!("opening start: {error}"))?;
    crate::kernel_setup::submit_mulligans(&reconstruction, &index, &mut opening)?;
    opening
        .finish_empty_beginning()
        .map_err(|error| format!("finish beginning: {error}"))?;
    let entry = opening
        .into_first_main()
        .ok_or_else(|| "opening did not reach the first main phase".to_string())?;
    let duel = Duel::from_opening(pack, entry).map_err(|error| format!("duel: {error}"))?;
    let mut session = RiftboundSession::new(duel);

    // ---- replay target sequence (in-game, after the merged beginning frame) ----
    let first_main = folded
        .steps
        .iter()
        .find(|step| {
            step.raw_index >= reconstruction.in_game_raw
                && replay.frames[step.raw_index]
                    .state
                    .active_turn_step
                    .as_deref()
                    == Some("main")
        })
        .ok_or("replay never reaches the first folded main step")?
        .raw_index;
    let mut targets: Vec<TargetState> = Vec::new();
    for (offset, step) in folded.steps.iter().enumerate() {
        if step.raw_index < first_main {
            continue;
        }
        let snapshot = Snapshot::from_replay(&replay.frames[step.raw_index].state, &index)?;
        targets.push(TargetState {
            step: step.clone(),
            snapshot,
            intent: frame_intents.get(&step.raw_index).copied(),
            targets_declared: arrow_targets(&replay, &index, &folded.steps, offset),
            causal_raw: riftatlas_import::intent::causal_end(&replay, &folded.steps, offset)
                .map(|end| folded.steps[end].raw_index),
        });
    }
    if targets.is_empty() {
        return Err("no in-game replay steps after the opening".into());
    }
    let final_replay_raw = targets
        .last()
        .map(|target| target.step.raw_index)
        .unwrap_or(0);
    let total_steps = targets.len();

    let mut report = DriverReport {
        recovery_site: None,
        rejoin: None,
        game: id.clone(),
        ok: false,
        classification: "IN_PROGRESS".into(),
        decisions: 0,
        submitted_decisions: 0,
        checkpoints_passed: 0,
        matched_frames: 0,
        macro_checkpoints: collect_checkpoints(&replay, &targets),
        proofs: Vec::new(),
        terminal: serde_json::Value::Null,
        total_replay_steps: total_steps,
        aligned_steps: 0,
        first_main_raw: targets[0].step.raw_index,
        final_replay_raw,
        turn_reached: None,
        score: [0, 0],
        winner: None,
        battlefield_mapping: None,
        divergence: None,
        decisions_log: Vec::new(),
        notes: Vec::new(),
    };

    // An equal first-main snapshot anchors the replay before any native action.
    let (initial, mapping) = kernel_snapshot(&session, &index, &symbols, None);
    let mut progress = session
        .advance()
        .map_err(|error| format!("advance: {error}"))?;
    let mut cursor = 0;
    let mut kernel_raw = Some(first_main);
    let mut history_complete = true;
    let mut trial_submitted = false;
    if we_match(&targets[0].snapshot, &initial, mapping, None) != 0 {
        report.classification = "CONVERTER_GAP".into();
        report.divergence = Some(build_divergence(
            &replay,
            &session,
            &index,
            &symbols,
            mapping,
            0,
            first_main,
            &targets[0],
            &initial,
            &[replay_step_summary(&replay, &targets[0].step)],
            &[],
            "CONVERTER_GAP",
            "the reconstructed first-main checkpoint differs",
            Vec::new(),
        ));
        return Ok(report);
    }
    record_anchor(&mut report, &targets[0], 0, 0);

    for decision in 0..options.max_decisions {
        let (request, phase_label) = match progress {
            SessionProgress::Choice(request) => {
                let phase = format!("{:?}", request.phase);
                (request, phase)
            }
            SessionProgress::Finished { winner } => {
                let (snapshot, _) = kernel_snapshot(&session, &index, &symbols, mapping);
                let last = &targets[total_steps - 1];
                report.classification = terminal_classification(
                    &replay.frames[last.step.raw_index].state,
                    &last.snapshot,
                    Some(winner.index()),
                    cursor + 1 == total_steps
                        && we_match(&last.snapshot, &snapshot, mapping, None) == 0,
                )
                .into();
                report.winner = Some(winner.index());
                report.aligned_steps = cursor + 1;
                report.ok = report.classification == "CLEAN_FULL"
                    || report.classification == "CLEAN_CONCEDED";
                if !report.ok {
                    report.notes.push(
                        "kernel reached a terminal before the replay endpoint was authenticated"
                            .into(),
                    );
                }
                break;
            }
        };
        let actor = request.actor.index();
        let view = session
            .observe(request.actor)
            .ok_or_else(|| format!("no observation for actor {actor}"))?;
        let schema = view.choice_schema();
        let candidates: Vec<_> = view.candidates().unwrap_or(&[]).to_vec();
        let candidate_views = describe_candidates(&session, &index, &candidates, actor);

        let (snapshot, _) = kernel_snapshot(&session, &index, &symbols, mapping);
        report.battlefield_mapping = mapping;
        report.turn_reached = snapshot.turn;
        // Consume contiguous observations of the same state before proposing a new action.
        // A later reappearance of that state cannot bridge an unmatched decision.
        while cursor + 1 < targets.len()
            && we_match(&targets[cursor + 1].snapshot, &snapshot, mapping, None) == 0
        {
            cursor += 1;
            kernel_raw = Some(targets[cursor].step.raw_index);
            record_anchor(&mut report, &targets[cursor], cursor, decision);
        }
        while let Some(end) = causal_endpoint(&targets, cursor + 1, &report.macro_checkpoints) {
            if we_match(&targets[end].snapshot, &snapshot, mapping, None) != 0 {
                break;
            }
            report.notes.push(format!(
                "raw {}..{} reconciled as a net desktop operation",
                targets[cursor + 1].step.raw_index,
                targets[end].step.raw_index
            ));
            cursor = end;
            kernel_raw = Some(targets[end].step.raw_index);
            record_anchor(&mut report, &targets[end], end, decision);
        }
        if let Some(trial) = trial
            && trial_submitted
            && report.rejoin.is_none()
            && targets[cursor].step.raw_index >= trial.site.window_end_raw
            && we_match(&targets[cursor].snapshot, &snapshot, mapping, None) == 0
            && let Some(rejoin) = segments::rejoin(&session, pack, targets[cursor].step.raw_index)
        {
            report.rejoin = Some(rejoin);
            // The public API can attach to a verified mid-game state. Earlier
            // branch-dependent events and counts are deliberately unknown.
            journal.rejoin();
            history_complete = true;
        }
        let next = (cursor + 1 < targets.len()).then_some(cursor + 1);
        let Some(next) = next else {
            let last = &targets[total_steps - 1];
            report.classification = terminal_classification(
                &replay.frames[last.step.raw_index].state,
                &last.snapshot,
                snapshot.winner,
                we_match(&last.snapshot, &snapshot, mapping, None) == 0,
            )
            .into();
            report.ok =
                report.classification == "CLEAN_FULL" || report.classification == "CLEAN_CONCEDED";
            report.aligned_steps = total_steps;
            if !report.ok {
                report
                    .notes
                    .push("observed prefix ended without an authenticated terminal".into());
                report.divergence = Some(build_divergence(
                    &replay,
                    &session,
                    &index,
                    &symbols,
                    mapping,
                    decision,
                    last.step.raw_index,
                    last,
                    &snapshot,
                    &[replay_step_summary(&replay, &last.step)],
                    &candidate_views,
                    "CONVERTER_GAP",
                    "no recorded terminal after the last aligned state",
                    Vec::new(),
                ));
            }
            break;
        };
        let target = &targets[next];
        let distance_before = we_match(&target.snapshot, &snapshot, mapping, None);
        let intent = target
            .intent
            .and_then(|index| normalization.intents.get(index));
        let replay_window: Vec<serde_json::Value> = targets[cursor..=next]
            .iter()
            .map(|target| replay_step_summary(&replay, &target.step))
            .collect();

        let decision_record = DecisionRecord {
            decision,
            raw_cursor: kernel_raw.unwrap_or(0),
            target_raw: Some(target.step.raw_index),
            actor: Some(actor),
            phase: phase_label.clone(),
            request: request.request.get(),
            candidates: candidate_views.clone(),
            chosen: None,
            chosen_input: None,
            distance_before,
            distance_after: None,
            matched_raw: None,
            note: None,
            replay_intent: intent.map(MacroIntent::label),
        };
        let mut decision_record = decision_record;

        let causal_end = causal_endpoint(&targets, next, &report.macro_checkpoints);
        let grouped = group_end(&targets, &normalization.intents, next);
        let lookahead_end = bounded_by_checkpoint(
            &targets,
            next,
            causal_end.map_or(grouped, |end| end.max(grouped)),
            &report.macro_checkpoints,
        );
        let observed_goal = causal_end
            .filter(|&end| end <= lookahead_end)
            .unwrap_or(next);
        let next_action = &target.step.action_type;
        let choice = choose_submission(
            &session,
            &index,
            request,
            schema,
            &candidates,
            &snapshot,
            &targets[observed_goal].snapshot,
            next_action,
            &targets[cursor..=lookahead_end],
            mapping,
            intent,
            &replay_window,
        );
        let mut reason =
            "no legal native submission matched the next replay macro delta".to_owned();
        let choice = choice.or_else(|| {
            // A turn/chain boundary further in the same window may expose the
            // effect of a fee, target, trigger order, or combat ballot.
            match probe::resolve(
                &session, request, schema, candidates.len(), &index, &symbols,
                probe::ProbeWindow {
                    replay: &replay,
                    targets: &targets[next..=lookahead_end],
                    intents: &normalization.intents,
                    logs: &replay_window,
                    mapping,
                },
            ) {
                probe::Probe::Unique(choice) => {
                    decision_record.note = Some("unique legal first choice reaches this window's state anchor".into());
                    Some(choice)
                }
                probe::Probe::Ambiguous(options) => {
                    reason = format!("same recorded state is reachable from multiple legal first choices {options:?}");
                    let site = segments::eligible_recovery(
                        request.phase, schema, candidates.len(), &options, target, &targets[lookahead_end],
                    )?;
                    report.recovery_site = Some(site.clone());
                    let trial = trial.filter(|trial| trial.site == site && options.contains(&trial.candidate))?;
                    let input = selection::single_selection(schema?, candidates.len(), trial.candidate)?;
                    decision_record.note = Some("native continuation trial, excluded from human labels".into());
                    Some(selection::Choice {
                        input_label: format!("{input:?}"),
                        input,
                        label: "segment_recovery_trial".into(),
                    })
                }
                probe::Probe::Incomplete => {
                    reason = "legal-choice probe cannot exhaustively resolve the recorded operation within its bounds".into();
                    None
                }
                probe::Probe::NoMatch => None,
            }
        });
        let Some(choice) = choice else {
            report.divergence = Some(build_divergence(
                &replay,
                &session,
                &index,
                &symbols,
                mapping,
                decision,
                kernel_raw.unwrap_or(0),
                target,
                &snapshot,
                &replay_window,
                &candidate_views,
                "CONVERTER_GAP",
                &reason,
                Vec::new(),
            ));
            report.classification = "CONVERTER_GAP".into();
            report.decisions_log.push(decision_record);
            report.decisions = decision + 1;
            break;
        };
        decision_record.chosen = Some(choice.label.clone());
        decision_record.chosen_input = Some(choice.input_label.clone());
        if options.verbose {
            eprintln!(
                "[decision {decision}] cursor={:?} target={} actor={actor} phase={phase_label} -> {} ({})",
                kernel_raw, target.step.raw_index, choice.label, choice.input_label
            );
            eprintln!("  kernel  : {}", summarize_snapshot(&snapshot));
            eprintln!(
                "  engine  : pendingTriggers={} window={:?} phase={:?}",
                session.duel().pending_triggers().len(),
                session.duel().turn().priority().window(),
                session.duel().turn().phase(),
            );
            eprintln!("  target  : {}", summarize_snapshot(&target.snapshot));
            eprintln!(
                "  window  : {:?}",
                replay_window
                    .iter()
                    .map(|value| (
                        value.get("raw").and_then(|raw| raw.as_u64()),
                        value.get("actionType").and_then(|action| action.as_str()),
                        value.get("turnNumber").and_then(|turn| turn.as_u64()),
                        value.get("active").and_then(|active| active.as_str()),
                        value.get("step").and_then(|step| step.as_str()),
                    ))
                    .collect::<Vec<_>>()
            );
        }
        let human_source_raw = if we_match(&targets[cursor].snapshot, &snapshot, mapping, None) == 0
        {
            intent.and_then(|intent| {
                segments::human_source_raw(
                    &replay,
                    actor,
                    intent,
                    &choice,
                    targets[cursor].step.raw_index,
                )
            })
        } else {
            None
        };
        let mut evidence = AnchoredProof {
            decision,
            raw_from: kernel_raw.unwrap_or(first_main),
            raw_target: target.step.raw_index,
            checkpoint_raw: None,
            human_source_raw: None,
            proof: None,
            error: None,
        };
        let guided_progress = if history_complete {
            match journal.submit(&mut session, request, &choice.input, first) {
                Ok((proof, progress)) => {
                    evidence.proof = Some(proof);
                    Some(progress)
                }
                Err(error) => {
                    evidence.error = Some(error);
                    None
                }
            }
        } else {
            evidence.error =
                Some("public history is incomplete after an earlier native-only submission".into());
            None
        };
        progress = if let Some(progress) = guided_progress {
            progress
        } else {
            let mut fork = session.clone();
            match fork
                .submit(request.actor, request.request, &choice.input)
                .and_then(|()| fork.advance())
            {
                Ok(progress) => {
                    session = fork;
                    history_complete = false;
                    progress
                }
                Err(error) => {
                    report.divergence = Some(build_divergence(
                        &replay,
                        &session,
                        &index,
                        &symbols,
                        mapping,
                        decision,
                        kernel_raw.unwrap_or(first_main),
                        target,
                        &snapshot,
                        &replay_window,
                        &candidate_views,
                        "CONVERTER_GAP",
                        &format!("native fork rejected {}: {error}", choice.input_label),
                        Vec::new(),
                    ));
                    report.classification = "CONVERTER_GAP".into();
                    report.decisions_log.push(decision_record);
                    report.decisions = decision + 1;
                    break;
                }
            }
        };
        trial_submitted |= choice.label == "segment_recovery_trial";
        report.submitted_decisions += 1;
        report.proofs.push(evidence);
        let (after, _) = kernel_snapshot(&session, &index, &symbols, mapping);
        decision_record.distance_after = Some(we_match(&target.snapshot, &after, mapping, None));
        // Limit reconciliation to the current recorded operation and its maintenance frames.
        let matched = (next..=lookahead_end)
            .find(|&position| we_match(&targets[position].snapshot, &after, mapping, None) == 0);
        if let Some(position) = matched {
            decision_record.matched_raw = Some(targets[position].step.raw_index);
            if let Some(source) = human_source_raw
                && source <= targets[position].step.raw_index
                && let Some(submitted) = report.proofs.last_mut()
            {
                submitted.human_source_raw = Some(source);
            }
            cursor = position;
            kernel_raw = decision_record.matched_raw;
            record_anchor(&mut report, &targets[position], position, decision);
        } else {
            let distance = decision_record.distance_after.unwrap();
            mark_checkpoint(&mut report, target.step.raw_index, decision, distance);
        }
        if options.verbose {
            eprintln!(
                "  after: distance={:?} cursor={}",
                decision_record.distance_after, cursor
            );
        }
        report.decisions = decision + 1;
        report.decisions_log.push(decision_record);
        if report.decisions_log.len() >= options.max_decisions {
            break;
        }
    }

    if report.classification == "IN_PROGRESS" {
        report.classification = "CONVERTER_GAP".into();
        report.notes.push("native decision budget exhausted".into());
    }
    let last = &targets[total_steps - 1];
    let last_state = &replay.frames[last.step.raw_index].state;
    let (observed, _) = kernel_snapshot(&session, &index, &symbols, mapping);
    let unresolved_checkpoint = report
        .macro_checkpoints
        .iter()
        .any(|checkpoint| checkpoint.distance != Some(0));
    if report.ok && unresolved_checkpoint {
        report.ok = false;
        report.classification = "CONVERTER_GAP".into();
        report
            .notes
            .push("a mandatory checkpoint lacks a matching native snapshot".into());
    }
    report.terminal = json!({
        "verified": report.ok,
        "replayWinner": recorded_winner(last_state),
        "kernelWinner": observed.winner,
        "expectedScore": last.snapshot.seats.each_ref().map(|seat| seat.score),
        "observedScore": observed.seats.each_ref().map(|seat| seat.score),
        "reason": last_state.game_outcome.as_ref().and_then(|outcome| outcome.reason.as_deref()),
        "finalSnapshotMatched": report.aligned_steps == total_steps
            && we_match(&last.snapshot, &observed, mapping, None) == 0,
    });
    report.proofs.retain(|proof| proof.checkpoint_raw.is_some());
    if !report.ok && report.divergence.is_none() {
        let target = &targets[(cursor + 1).min(total_steps - 1)];
        let pending = (0..2).find_map(|seat_index| session.request(seat(seat_index)));
        let candidates = pending
            .and_then(|request| {
                let view = session.observe(request.actor)?;
                Some(describe_candidates(
                    &session,
                    &index,
                    view.candidates()?,
                    request.actor.index(),
                ))
            })
            .unwrap_or_default();
        report.divergence = Some(build_divergence(
            &replay,
            &session,
            &index,
            &symbols,
            mapping,
            report.decisions,
            kernel_raw.unwrap_or(first_main),
            target,
            &observed,
            &[replay_step_summary(&replay, &target.step)],
            &candidates,
            "CONVERTER_GAP",
            report
                .notes
                .last()
                .map(String::as_str)
                .unwrap_or("no authenticated final state"),
            Vec::new(),
        ));
    }
    if let Some(winner) = session.duel().turn().winner() {
        report.winner = Some(winner.index());
    }
    report.score = [
        session.duel().turn().scores().points(seat(0)).unwrap_or(0),
        session.duel().turn().scores().points(seat(1)).unwrap_or(0),
    ];
    Ok(report)
}

fn arrow_targets(
    replay: &Replay,
    cards: &CardIndex<'_>,
    steps: &[Step],
    offset: usize,
) -> Vec<(u8, String)> {
    let step = &steps[offset];
    if step.action_type != "target_arrow_add" {
        return Vec::new();
    }
    let after = &replay.frames[step.raw_index].state;
    let Some(arrows) = after
        .target_arrows_by_player
        .as_ref()
        .and_then(serde_json::Value::as_object)
    else {
        return Vec::new();
    };
    let before = offset.checked_sub(1).and_then(|at| {
        replay.frames[steps[at].raw_index]
            .state
            .target_arrows_by_player
            .as_ref()
    });
    arrows
        .iter()
        .flat_map(|(player_id, entries)| {
            let actor = replay.seat_of(player_id);
            let existing = before
                .and_then(|arrows| arrows.get(player_id))
                .and_then(serde_json::Value::as_array);
            entries
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(move |entry| {
                    if entry.get("targetAnchor")?.as_str()? != "board"
                        || existing.is_some_and(|previous| previous.contains(entry))
                    {
                        return None;
                    }
                    let id = entry.get("targetCardId")?.as_str()?;
                    let card = after
                        .players
                        .iter()
                        .find_map(|player| player.card_by_id(id))?;
                    let definition = cards.resolve(card).ok()?;
                    Some((actor?, cards.card_slug(definition).to_owned()))
                })
        })
        .collect()
}

fn group_end(targets: &[TargetState], intents: &[MacroIntent], first: usize) -> usize {
    let head = targets[first].intent;
    let turn_handoff = targets[first].step.action_type == "end_turn"
        && targets[first].snapshot.phase == "beginning";
    let xp_before_equip = targets[first].step.action_type == "adjust_legend_xp"
        && targets.get(first + 1).is_some_and(|next| {
            next.step.action_type == "equip_card"
                && next.snapshot.turn == targets[first].snapshot.turn
                && next.snapshot.active_seat == targets[first].snapshot.active_seat
                && targets[first]
                    .snapshot
                    .seats
                    .iter()
                    .zip(&next.snapshot.seats)
                    .all(|(before, after)| before.legend_xp == after.legend_xp)
        });
    let last = (first + 12).min(targets.len() - 1);
    (first + 1..=last)
        .find(|&at| {
            targets[at].intent != head
                && !targets[at].intent.is_some_and(|index| intents[index].noise)
                && !(turn_handoff && targets[at].step.action_type == "end_beginning_phase"
                    || xp_before_equip && at == first + 1)
        })
        .map_or(last, |at| at - 1)
}

fn bounded_by_checkpoint(
    targets: &[TargetState],
    first: usize,
    end: usize,
    checkpoints: &[Checkpoint],
) -> usize {
    let first_raw = targets[first].step.raw_index;
    let last_raw = targets[end].step.raw_index;
    checkpoints
        .iter()
        .find(|check| (first_raw..last_raw).contains(&check.raw_frame))
        .and_then(|check| {
            targets[first..end]
                .binary_search_by_key(&check.raw_frame, |target| target.step.raw_index)
                .ok()
        })
        .map_or(end, |offset| first + offset)
}

fn causal_endpoint(
    targets: &[TargetState],
    first: usize,
    checkpoints: &[Checkpoint],
) -> Option<usize> {
    let raw = targets.get(first)?.causal_raw?;
    let end = targets
        .binary_search_by_key(&raw, |target| target.step.raw_index)
        .ok()?;
    (end > first && bounded_by_checkpoint(targets, first, end, checkpoints) == end).then_some(end)
}

fn collect_checkpoints(replay: &Replay, targets: &[TargetState]) -> Vec<Checkpoint> {
    let chain_count = |state: &riftatlas_import::model::State| {
        state
            .chain_entries
            .as_ref()
            .and_then(serde_json::Value::as_array)
            .map_or(0, Vec::len)
    };
    targets
        .windows(2)
        .enumerate()
        .filter_map(|(at, pair)| {
            let previous = &replay.frames[pair[0].step.raw_index].state;
            let current = &replay.frames[pair[1].step.raw_index].state;
            let deferred_beginning = targets.get(at + 2).is_some_and(|next| {
                next.step.action_type == "end_beginning_phase"
                    && next.snapshot.turn == pair[1].snapshot.turn
            }) && current.active_turn_step.as_deref() == Some("beginning");
            let kind = if previous.turn_number != current.turn_number && deferred_beginning {
                return None;
            } else if previous.turn_number != current.turn_number {
                "end_turn"
            } else if pair[0].step.action_type == "end_turn"
                && pair[1].step.action_type == "end_beginning_phase"
                && previous.active_turn_step.as_deref() == Some("beginning")
            {
                "end_turn_and_beginning"
            } else if chain_count(previous) > 0 && chain_count(current) == 0 {
                "chain_empty"
            } else if matches!(
                pair[1].step.action_type.as_str(),
                "battlefield_conquer_confirm" | "combat_assign_damage" | "combat_resolve"
            ) {
                "combat_or_conquest"
            } else if at + 2 == targets.len() {
                "endpoint"
            } else {
                return None;
            };
            Some(Checkpoint {
                raw_frame: pair[1].step.raw_index,
                kind,
                decision: None,
                distance: None,
            })
        })
        .collect()
}

fn mark_checkpoint<P>(report: &mut DriverReport<P>, raw: usize, decision: usize, distance: usize) {
    if let Some(checkpoint) = report
        .macro_checkpoints
        .iter_mut()
        .find(|check| check.raw_frame == raw)
        && checkpoint.distance.is_none_or(|best| distance < best)
    {
        checkpoint.decision = Some(decision);
        checkpoint.distance = Some(distance);
    }
}

fn record_anchor<P>(
    report: &mut DriverReport<P>,
    target: &TargetState,
    offset: usize,
    decision: usize,
) {
    report.checkpoints_passed += 1;
    report.matched_frames += 1;
    report.aligned_steps = offset + 1;
    let raw = target.step.raw_index;
    mark_checkpoint(report, raw, decision, 0);
    for proof in report
        .proofs
        .iter_mut()
        .rev()
        .take_while(|item| item.checkpoint_raw.is_none())
    {
        proof.checkpoint_raw = Some(raw);
    }
}

fn recorded_winner(state: &riftatlas_import::model::State) -> Option<u8> {
    let [winner] = state.game_outcome.as_ref()?.winner_player_ids.as_slice() else {
        return None;
    };
    state
        .players
        .iter()
        .find(|player| player.id == *winner)
        .map(|player| player.seat)
}

fn terminal_classification(
    state: &riftatlas_import::model::State,
    expected: &Snapshot,
    native_winner: Option<u8>,
    final_match: bool,
) -> &'static str {
    if !final_match {
        return "CONVERTER_GAP";
    }
    let replay_winner = state.game_outcome.as_ref().and_then(|outcome| {
        let [winner] = outcome.winner_player_ids.as_slice() else {
            return None;
        };
        state
            .players
            .iter()
            .find(|player| player.id == *winner)
            .map(|player| player.seat)
    });
    if state
        .game_outcome
        .as_ref()
        .is_some_and(|outcome| matches!(outcome.reason.as_deref(), Some("concession" | "concede")))
        && replay_winner.is_some()
        && native_winner.is_none_or(|winner| Some(winner) == replay_winner)
    {
        return "CLEAN_CONCEDED";
    }
    if let Some(winner @ 0..=1) = native_winner
        && replay_winner.is_none_or(|seat| seat == winner)
        && expected.seats[usize::from(winner)].score >= 8
        && expected.seats[usize::from(winner ^ 1)].score < 8
    {
        return "CLEAN_FULL";
    }
    "CONVERTER_GAP"
}
fn kernel_snapshot<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    index: &CardIndex<'_>,
    symbols: &Symbols,
    mapping: Option<usize>,
) -> (Snapshot, Option<usize>) {
    let snapshot = Snapshot::from_kernel(
        session.duel().world(),
        session.duel().zones(),
        index,
        Some(session.duel()),
        Some(symbols),
    );
    match mapping {
        Some(mapping)
            if !snapshot.global_fields[0].is_empty() || !snapshot.global_fields[1].is_empty() =>
        {
            (snapshot.with_field_projection(mapping), Some(mapping))
        }
        Some(mapping) => (snapshot.with_field_projection(mapping), Some(mapping)),
        None => {
            // Pick the projection (A = field 0 or field 1) that matches the unit
            // owner semantics; field 0 is the canonical assumption.
            (snapshot.with_field_projection(0), Some(0))
        }
    }
}

fn we_match(
    expected: &Snapshot,
    actual: &Snapshot,
    mapping: Option<usize>,
    _extra: Option<()>,
) -> usize {
    let mapping = mapping.unwrap_or(0);
    let expected = expected.normalized();
    let actual = actual.with_field_projection(mapping).normalized();
    distance(&expected, &actual)
}

fn distance(expected: &Snapshot, actual: &Snapshot) -> usize {
    let mut distance = 0;
    if expected.turn != actual.turn && expected.turn.is_some() && actual.turn.is_some() {
        distance += 1;
    }
    if expected.active_seat != actual.active_seat
        && expected.active_seat.is_some()
        && actual.active_seat.is_some()
    {
        distance += 1;
    }
    for seat in 0..2 {
        let left = &expected.seats[seat];
        let right = &actual.seats[seat];
        distance += multiset_diff(&left.hand, &right.hand);
        distance += ordered_diff(&left.deck, &right.deck);
        distance += ordered_diff(&left.rune_deck, &right.rune_deck);
        distance += multiset_diff(&left.runes, &right.runes);
        distance += multiset_diff(&left.base, &right.base);
        distance += multiset_diff(&left.battlefield_a, &right.battlefield_a);
        distance += multiset_diff(&left.battlefield_b, &right.battlefield_b);
        distance += multiset_diff(&left.battlefield_token, &right.battlefield_token);
        distance += multiset_diff(&left.battlefield_c, &right.battlefield_c);
        for (expected, actual) in [
            (&left.base, &right.base),
            (&left.battlefield_a, &right.battlefield_a),
            (&left.battlefield_b, &right.battlefield_b),
            (&left.battlefield_c, &right.battlefield_c),
            (&left.battlefield_token, &right.battlefield_token),
        ] {
            distance += snapshot::observed_might_diff(expected, actual);
            distance += snapshot::attachment_diff(expected, actual);
        }
        distance += usize::from(left.legend_xp != right.legend_xp);
        distance += ordered_diff(&left.trash, &right.trash);
        distance += ordered_diff(&left.banished, &right.banished);
        if left.legend != right.legend {
            distance += 1;
        }
        if left.champion != right.champion {
            distance += 1;
        }
        if left.score != right.score {
            distance += 1;
        }
    }
    distance
}

fn multiset_diff<T: PartialEq + Ord>(left: &[T], right: &[T]) -> usize {
    use std::collections::BTreeMap;
    let mut counts: BTreeMap<&T, isize> = BTreeMap::new();
    for value in left {
        *counts.entry(value).or_default() += 1;
    }
    for value in right {
        *counts.entry(value).or_default() -= 1;
    }
    counts.values().map(|value| value.unsigned_abs()).sum()
}

fn ordered_diff(left: &[String], right: &[String]) -> usize {
    if left == right {
        return 0;
    }
    let common = left.len().min(right.len());
    let mismatches = left[..common]
        .iter()
        .zip(&right[..common])
        .filter(|(left, right)| left != right)
        .count();
    mismatches + left.len().abs_diff(right.len())
}

fn describe_candidates<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    index: &CardIndex<'_>,
    candidates: &[tcg_core::observation::CandidateAction],
    actor: u8,
) -> Vec<CandidateView> {
    candidates
        .iter()
        .enumerate()
        .map(|(position, candidate)| {
            let resolve = |handle: Option<OpaqueHandle>| -> Option<(String, Option<u8>)> {
                let handle = handle?;
                let reference = session.duel().visible_choice_entity(seat(actor), handle)?;
                let world = session.duel().world();
                let state = world.entity(reference.entity)?;
                Some((
                    index.card_slug(state.definition).to_owned(),
                    world
                        .locate(reference.entity)
                        .map(|location| location.zone.0),
                ))
            };
            let (subject, subject_zone) = match resolve(candidate.subject) {
                Some((subject, zone)) => (Some(subject), zone),
                None => (None, None),
            };
            let target = resolve(candidate.target).map(|(target, _)| target);
            CandidateView {
                index: position,
                kind: kind_name(candidate.kind),
                kind_code: candidate.kind,
                subject,
                subject_zone,
                target,
                aux: candidate.aux,
                flags: candidate.flags,
            }
        })
        .collect()
}

fn summarize_snapshot(snapshot: &Snapshot) -> String {
    let seats: Vec<String> = snapshot
        .seats
        .iter()
        .map(|seat| {
            format!(
                "hand{:?} deck{} runes={:?} base={:?} bfA={:?} bfB={:?} trash{} score{}",
                seat.hand
                    .iter()
                    .map(|unit| unit.card.rsplit(':').next().unwrap_or(&unit.card))
                    .collect::<Vec<_>>(),
                seat.deck.len(),
                seat.runes
                    .iter()
                    .map(|unit| format!(
                        "{}{}",
                        unit.card.rsplit(':').next().unwrap_or(&unit.card),
                        if unit.exhausted { "X" } else { "" }
                    ))
                    .collect::<Vec<_>>(),
                seat.base
                    .iter()
                    .map(|unit| unit.card.rsplit(':').next().unwrap_or(&unit.card))
                    .collect::<Vec<_>>(),
                seat.battlefield_a
                    .iter()
                    .map(|unit| unit.card.rsplit(':').next().unwrap_or(&unit.card))
                    .collect::<Vec<_>>(),
                seat.battlefield_b
                    .iter()
                    .map(|unit| unit.card.rsplit(':').next().unwrap_or(&unit.card))
                    .collect::<Vec<_>>(),
                seat.trash.len(),
                seat.score,
            )
        })
        .collect();
    format!(
        "turn={:?} active={:?} phase={} | {}",
        snapshot.turn,
        snapshot.active_seat,
        snapshot.phase,
        seats.join(" || ")
    )
}

fn replay_step_summary(replay: &Replay, step: &Step) -> serde_json::Value {
    let frame = &replay.frames[step.raw_index];
    json!({
        "raw": step.raw_index,
        "index": frame.index,
        "actionType": step.action_type,
        "phase": frame.state.phase,
        "turnNumber": frame.state.turn_number,
        "active": frame.state.active_turn_player_id,
        "step": frame.state.active_turn_step,
        "text": step.new_log.first().and_then(|entry| entry.text.clone()),
        "log": step
            .new_log
            .iter()
            .map(|entry| json!({
                "type": entry.action_type,
                "text": entry.text,
                "author": entry.author_player_id,
            }))
            .collect::<Vec<_>>(),
    })
}

#[allow(clippy::too_many_arguments)]
fn build_divergence<R: RngSource + Clone>(
    replay: &Replay,
    session: &RiftboundSession<'_, R>,
    index: &CardIndex<'_>,
    symbols: &Symbols,
    mapping: Option<usize>,
    decision: usize,
    kernel_raw: usize,
    target: &TargetState,
    kernel: &Snapshot,
    replay_window: &[serde_json::Value],
    candidates: &[CandidateView],
    classification: &str,
    reason: &str,
    rule_evidence: Vec<String>,
) -> DivergenceSlice {
    let expected = target.snapshot.normalized();
    let actual = kernel.normalized();
    let state_diffs = snapshot::diff(&expected, &actual, 60);
    let pending = (0..2).find_map(|seat_index| session.request(seat(seat_index)));
    let _ = (index, symbols, mapping);
    DivergenceSlice {
        decision,
        raw_cursor: kernel_raw,
        target_raw: Some(target.step.raw_index),
        turn: replay.frames[target.step.raw_index].state.turn_number,
        classification: classification.to_owned(),
        reason: reason.to_owned(),
        actor: pending.map(|request| request.actor.index()),
        phase: pending
            .map(|request| format!("{:?}", request.phase))
            .unwrap_or_default(),
        request: pending.map(|request| request.request.get()).unwrap_or(0),
        replay_window: replay_window.to_vec(),
        kernel_state: serde_json::to_value(actual.normalized()).unwrap_or(serde_json::Value::Null),
        replay_target_state: serde_json::to_value(expected.normalized())
            .unwrap_or(serde_json::Value::Null),
        state_diffs,
        candidates: candidates.to_vec(),
        legal_candidate_count: candidates.len(),
        rule_evidence,
    }
}
