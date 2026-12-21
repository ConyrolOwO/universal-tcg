//! Phase 2: desktop micro-operation -> canonical macro game intents.
//!
//! RiftAtlas records every UI drag/tap as a frame: paying for a card, tapping a
//! rune, nudging a damage counter, looking at the top of the deck, or reordering
//! cards in a zone all produce frames.  A kernel replay needs only the *player
//! decisions*: play this card, move these units, conquer that battlefield, pass
//! the turn.  This module folds the rewind-corrected frame sequence back into
//! such macro intents and isolates purely cosmetic/desktop-maintenance frames
//! as `noise`.
//!
//! The classification is driven by state deltas (which card moved from which
//! zone to which zone, what was exhausted, what counter changed) and uses the
//! log text only as supporting evidence (`authorPlayerId`, card names, cost
//! texts).  That keeps the grouping stable on masked replays and rewind-heavy
//! histories where text alone is ambiguous.
//!
//! Every folded step ends up in exactly one intent (guaranteed by construction
//! and re-asserted by a coverage pass; anything that could not be grouped is
//! emitted as `unknown_<actionType>` with a note).

#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::{Map as JsonMap, Value, json};

use crate::fold::{Folded, Step};
use crate::model::{Card, Frame, Replay, State};

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Canonical snake_case taxonomy this normalizer can emit.
///
/// Kinds that never occurred in the studied corpus (`combat_assignment`,
/// `accept_trigger`, `decline_trigger`, `declare_targets`) are kept for schema
/// stability: Phase 3 may need them once a replay with those choices appears.
pub const INTENT_KINDS: &[&str] = &[
    // setup
    "select_battlefield",
    "roll_initiative",
    "choose_first_player",
    "sideboard",
    "mulligan",
    // turn structure
    "end_turn",
    "end_beginning_phase",
    // plays / board actions
    "play_unit",
    "play_gear",
    "play_spell",
    "play_card",
    "hide_card",
    "move_units",
    "activate_gear",
    "activate_ability",
    "equip_card",
    "chain_response",
    // combat / conquest
    "battlefield_conquer",
    "combat_assignment",
    // trigger / chain decisions
    "accept_trigger",
    "decline_trigger",
    "declare_targets",
    // resource decisions that never found a consumer
    "tap_runes",
    "recycle_runes",
    "payment_batch",
    // terminal
    "concession",
    // noise (noise = true)
    "adjust_counter",
    "clear_counter",
    "set_hand_reveal",
    "set_card_label",
    "set_card_revealed",
    "floating_resource_adjust",
    "deck_peek",
    "manual_toggle",
    "manual_move",
    "manual_move_to_trash",
    "equip_noop",
    "target_arrow",
    "auto_event",
    "game_start",
];

/// Result of normalization: ordered macro intents plus ambiguity notes.
#[derive(Clone, Debug, Default)]
pub struct Normalization {
    pub intents: Vec<MacroIntent>,
    pub notes: Vec<String>,
    /// Number of non-noise (genuine decision) intents.
    pub decisions: usize,
    /// Number of folded steps consumed by noise intents.
    pub noise_steps: usize,
}

/// One canonical macro game intent spanning one or more folded steps.
#[derive(Clone, Debug, Default)]
pub struct MacroIntent {
    /// Stable snake_case taxonomy kind.
    pub kind: String,
    /// Seat the intent is attributable to (0 = first seat in `Replay::players`).
    pub actor: Option<u8>,
    /// Oldest raw frame belonging to the intent (inclusive).
    pub raw_start: usize,
    /// Newest raw frame belonging to the intent (inclusive).
    pub raw_end: usize,
    /// Raw frame indices grouped into this intent, ascending.
    pub frames: Vec<usize>,
    /// Structured evidence: card/cardCode/zone/targets/costTexts/...
    pub details: Value,
    /// True for desktop-maintenance / purely automatic intents.
    pub noise: bool,
}

impl MacroIntent {
    pub fn is_decision(&self) -> bool {
        !self.noise
    }

    pub fn step_count(&self) -> usize {
        self.frames.len()
    }

    pub fn label(&self) -> String {
        self.details
            .get("card")
            .and_then(Value::as_str)
            .map(|card| format!("{} {card}", self.kind))
            .unwrap_or_else(|| self.kind.clone())
    }
}

impl Normalization {
    /// Iterate genuine macro decisions (skips noise intents).
    pub fn decision_intents(&self) -> impl Iterator<Item = &MacroIntent> {
        self.intents.iter().filter(|intent| !intent.noise)
    }

    /// Iterate desktop-maintenance intents.
    pub fn noise_intents(&self) -> impl Iterator<Item = &MacroIntent> {
        self.intents.iter().filter(|intent| intent.noise)
    }

    pub fn decision_count(&self) -> usize {
        self.decisions
    }

    pub fn covered_steps(&self) -> usize {
        self.intents.iter().map(MacroIntent::step_count).sum()
    }

    pub fn kinds(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for intent in &self.intents {
            *counts.entry(intent.kind.clone()).or_insert(0) += 1;
        }
        counts
    }

    /// Counts for the purposes of `summarize`.
    pub fn summary(&self, folded: &Folded) -> IntentSummary {
        IntentSummary::from_normalization(self, folded)
    }
}

/// Aggregated view over a `Normalization`.
#[derive(Clone, Debug, Default)]
pub struct IntentSummary {
    pub intents: usize,
    pub decisions: usize,
    pub noise_intents: usize,
    pub folded_steps: usize,
    pub covered_steps: usize,
    pub noise_steps: usize,
    pub by_kind: BTreeMap<String, KindSummary>,
    pub first_decision: Option<DecisionRef>,
    pub last_decision: Option<DecisionRef>,
}

#[derive(Clone, Debug, Default)]
pub struct KindSummary {
    pub intents: usize,
    pub decisions: usize,
    pub steps: usize,
    pub noise: bool,
}

#[derive(Clone, Debug)]
pub struct DecisionRef {
    pub raw_start: usize,
    pub raw_end: usize,
    pub kind: String,
    pub actor: Option<u8>,
}

impl IntentSummary {
    pub fn from_normalization(norm: &Normalization, folded: &Folded) -> Self {
        let mut summary = IntentSummary {
            intents: norm.intents.len(),
            decisions: norm.decisions,
            noise_intents: norm.intents.iter().filter(|intent| intent.noise).count(),
            folded_steps: folded.steps.len(),
            covered_steps: norm.covered_steps(),
            noise_steps: norm.noise_steps,
            ..IntentSummary::default()
        };
        for intent in &norm.intents {
            let entry = summary
                .by_kind
                .entry(intent.kind.clone())
                .or_insert(KindSummary {
                    noise: intent.noise,
                    ..KindSummary::default()
                });
            entry.intents += 1;
            entry.steps += intent.frames.len();
            if !intent.noise {
                entry.decisions += 1;
            }
            if !intent.noise {
                let reference = DecisionRef {
                    raw_start: intent.raw_start,
                    raw_end: intent.raw_end,
                    kind: intent.kind.clone(),
                    actor: intent.actor,
                };
                if summary.first_decision.is_none() {
                    summary.first_decision = Some(reference.clone());
                }
                summary.last_decision = Some(reference);
            }
        }
        summary
    }
}

/// Compact machine-readable summary: per-kind counts, decision vs noise split,
/// first/last decision frames.
pub fn summarize(replay: &Replay, folded: &Folded, norm: &Normalization) -> Value {
    let summary = norm.summary(folded);
    let by_kind: serde_json::Map<String, Value> = summary
        .by_kind
        .iter()
        .map(|(kind, counts)| {
            (
                kind.clone(),
                json!({
                    "intents": counts.intents,
                    "decisions": counts.decisions,
                    "steps": counts.steps,
                    "noise": counts.noise,
                }),
            )
        })
        .collect();
    json!({
        "replayId": replay.replay_id,
        "frames": replay.frames.len(),
        "foldedSteps": folded.steps.len(),
        "rewinds": folded.rewinds.len(),
        "unresolvedRewinds": folded.unresolved.len(),
        "intents": summary.intents,
        "decisions": summary.decisions,
        "noiseIntents": summary.noise_intents,
        "coveredSteps": summary.covered_steps,
        "noiseSteps": summary.noise_steps,
        "byKind": by_kind,
        "firstDecision": summary.first_decision.as_ref().map(|decision| json!({
            "raw": decision.raw_start,
            "rawStart": decision.raw_start,
            "rawEnd": decision.raw_end,
            "kind": decision.kind,
            "actor": decision.actor,
        })),
        "lastDecision": summary.last_decision.as_ref().map(|decision| json!({
            "raw": decision.raw_start,
            "rawStart": decision.raw_start,
            "rawEnd": decision.raw_end,
            "kind": decision.kind,
            "actor": decision.actor,
        })),
        "notes": norm.notes,
    })
}

// ---------------------------------------------------------------------------
// Normalization driver
// ---------------------------------------------------------------------------

pub fn normalize(replay: &Replay, folded: &Folded) -> Normalization {
    let steps: &[Step] = &folded.steps;
    if steps.is_empty() {
        return Normalization {
            notes: vec!["folded history has no effective steps".to_owned()],
            ..Normalization::default()
        };
    }
    let mut notes: Vec<String> = Vec::new();
    if !folded.rewinds.is_empty() {
        notes.push(format!(
            "folded history applied {} rewind marker(s) ({} unresolved); intents use effective frame indices only",
            folded.rewinds.len(),
            folded.unresolved.len()
        ));
    }

    // Snapshot 0 = state before the first effective step; snapshot k+1 = state
    // after folded step k.
    let snapshots = build_snapshots(replay, folded);
    let classes = classify_steps(replay, folded, &snapshots, &mut notes);
    let drafts = group_steps(folded, &classes, &mut notes);

    // Finalize drafts into intents.
    let mut intents: Vec<MacroIntent> = Vec::with_capacity(drafts.len());
    let mut seen_steps: Vec<bool> = vec![false; steps.len()];
    for draft in &drafts {
        let mut frames: Vec<usize> = draft
            .members
            .iter()
            .filter_map(|&member| steps.get(member).map(|step| step.raw_index))
            .collect();
        frames.sort_unstable();
        frames.dedup();
        if frames.is_empty() {
            continue;
        }
        for &member in &draft.members {
            if member < seen_steps.len() && !seen_steps[member] {
                seen_steps[member] = true;
            }
        }
        let raw_start = frames[0];
        let raw_end = *frames.last().expect("non-empty frames");
        if !draft.noise && draft.actor.is_none() {
            notes.push(format!(
                "decision {kind} raw {raw_start}..{raw_end} has no attributable actor",
                kind = draft.kind
            ));
        }
        intents.push(MacroIntent {
            kind: draft.kind.clone(),
            actor: draft.actor,
            raw_start,
            raw_end,
            frames,
            details: draft.finalize_documents(&classes),
            noise: draft.noise,
        });
    }

    // Sort intents into a deterministic folded-history order.  A rewind-resolved
    // chain can attach a bookkeeping frame to an earlier intent (frames then
    // span a wider range); ordering by the first frame keeps the history walk
    // monotonic.
    intents.sort_by(|a, b| {
        a.raw_start
            .cmp(&b.raw_start)
            .then(a.raw_end.cmp(&b.raw_end))
            .then(a.kind.cmp(&b.kind))
    });

    // Coverage: every folded step must appear exactly once.  Anything left
    // (defensive; should not happen) becomes an `unknown_<action>` fallback.
    for (index, step) in steps.iter().enumerate() {
        if seen_steps[index] {
            continue;
        }
        let class = &classes[index];
        let kind = if class.kind.starts_with("unknown_") {
            class.kind.clone()
        } else {
            format!("unknown_{}", step.action_type)
        };
        notes.push(format!(
            "uncovered step raw {} ({}) fell back to {kind}",
            step.raw_index, step.action_type
        ));
        intents.push(MacroIntent {
            kind,
            actor: class.actor,
            raw_start: step.raw_index,
            raw_end: step.raw_index,
            frames: vec![step.raw_index],
            details: json!({"texts": class.texts, "action": step.action_type}),
            noise: !class.changed_units,
        });
        seen_steps[index] = true;
    }
    intents.sort_by(|a, b| {
        a.raw_start
            .cmp(&b.raw_start)
            .then(a.raw_end.cmp(&b.raw_end))
            .then(a.kind.cmp(&b.kind))
    });

    // Aggregate notes about kinds/taxonomy that did not show up.
    let peeks_with_take = intents
        .iter()
        .filter(|intent| {
            intent.kind == "deck_peek"
                && intent
                    .details
                    .get("taken")
                    .and_then(Value::as_array)
                    .is_some_and(|taken| !taken.is_empty())
        })
        .count();
    if peeks_with_take > 0 {
        notes.push(format!(
            "{peeks_with_take} deck_peek intent(s) moved cards into hand; classified noise per taxonomy, \
             a driver that replays look-at-top choices may need to promote them"
        ));
    }
    let standalone_resources = intents
        .iter()
        .filter(|intent| {
            matches!(
                intent.kind.as_str(),
                "tap_runes" | "recycle_runes" | "payment_batch"
            )
        })
        .count();
    if standalone_resources > 0 {
        notes.push(format!(
            "{standalone_resources} standalone resource intent(s) had no play/move/activate consumer within 3 steps"
        ));
    }
    let unknown_intents = intents
        .iter()
        .filter(|intent| intent.kind.starts_with("unknown_"))
        .count();
    if unknown_intents > 0 {
        notes.push(format!(
            "{unknown_intents} intent(s) fell back to unknown_<actionType>; inspect details.bookkeeping"
        ));
    }
    let emitted: HashSet<&str> = intents.iter().map(|intent| intent.kind.as_str()).collect();
    let reserved: Vec<&str> = [
        "combat_assignment",
        "accept_trigger",
        "decline_trigger",
        "declare_targets",
    ]
    .into_iter()
    .filter(|kind| !emitted.contains(kind))
    .collect();
    if !reserved.is_empty() {
        notes.push(format!(
            "taxonomy kinds not emitted by this replay: {}",
            reserved.join(", ")
        ));
    }
    notes.sort();
    notes.dedup();

    let decisions = intents.iter().filter(|intent| !intent.noise).count();
    let noise_steps = intents
        .iter()
        .filter(|intent| intent.noise)
        .map(MacroIntent::step_count)
        .sum();
    Normalization {
        intents,
        notes,
        decisions,
        noise_steps,
    }
}

// ---------------------------------------------------------------------------
// Causal replay windows
// ---------------------------------------------------------------------------

const CAUSAL_WINDOW_LIMIT: usize = 12;

/// A candidate endpoint for a multi-frame tabletop operation.
///
/// Both indices refer to positions in the supplied effective step sequence.
/// The driver must still verify the endpoint against the native state and
/// account for the intervening observations. An endpoint supplies no evidence
/// that any particular native option was chosen.
pub fn causal_end(replay: &Replay, steps: &[Step], first: usize) -> Option<usize> {
    let before = replay
        .frames
        .get(steps.get(first.checked_sub(1)?)?.raw_index)?;
    let step = steps.get(first)?;
    let first_frame = replay.frames.get(step.raw_index)?;
    let limit = first.saturating_add(CAUSAL_WINDOW_LIMIT).min(steps.len());
    let successors = steps[first..limit]
        .iter()
        .enumerate()
        .map_while(|(offset, step)| {
            replay
                .frames
                .get(step.raw_index)
                .map(|frame| (first + offset, step, frame))
        });

    if matches!(step.action_type.as_str(), "rune_batch" | "toggle_exhausted")
        && before
            .state
            .chain_entries
            .as_ref()
            .is_none_or(|chain| chain.as_array().is_some_and(Vec::is_empty))
    {
        let actor = first_frame.actor_player_id.as_deref()?;
        let seat = seat_of(replay, actor)?;
        orientation_correction_end(before, successors, actor, seat)
    } else {
        split_resolution_end(before, successors, first)
    }
}

fn same_turn_step(before: &State, after: &State) -> bool {
    before.phase.as_deref() == Some("in_game")
        && before.phase == after.phase
        && before.turn_number.is_some()
        && before.turn_number == after.turn_number
        && before.active_turn_player_id == after.active_turn_player_id
        && before.active_turn_step == after.active_turn_step
        && before.game_outcome.is_none()
        && after.game_outcome.is_none()
}

fn orientation_correction_end<'a>(
    before: &Frame,
    steps: impl Iterator<Item = (usize, &'a Step, &'a Frame)>,
    actor: &str,
    seat: u8,
) -> Option<usize> {
    let baseline = snapshot(&before.state);
    let mut previous = baseline.clone();
    let mut correction = None;
    for (index, step, frame) in steps {
        if !matches!(step.action_type.as_str(), "rune_batch" | "toggle_exhausted")
            || frame.actor_player_id.as_deref() != Some(actor)
            || !same_turn_step(&before.state, &frame.state)
            || frame.state.chain_entries != before.state.chain_entries
            || frame.state.target_arrows_by_player != before.state.target_arrows_by_player
        {
            return None;
        }

        let current = snapshot(&frame.state);
        let next_correction = orientation_change(&previous, &current, seat, &step.action_type)?;
        if correction
            .as_ref()
            .is_some_and(|first| *first != next_correction)
        {
            return None;
        }
        correction.get_or_insert(next_correction);
        if current == baseline {
            return Some(index);
        }
        previous = current;
    }
    None
}

#[derive(PartialEq, Eq)]
enum OrientationCorrection {
    Runes,
    Unit(String),
}

fn orientation_change(
    before: &Snapshot,
    after: &Snapshot,
    seat: u8,
    action: &str,
) -> Option<OrientationCorrection> {
    let mut restored = after.clone();
    let mut toggles = restored.cards.values_mut().filter_map(|card| {
        let previous = before.cards.get(card.id.as_str())?;
        if card.exhausted == previous.exhausted {
            return None;
        }
        card.exhausted = previous.exhausted;
        Some(card)
    });
    let first = toggles.next()?;
    let correction = match first.zone {
        "runeArea"
            if first.seat == seat
                && toggles.all(|card| card.seat == seat && card.zone == "runeArea") =>
        {
            OrientationCorrection::Runes
        }
        zone if action == "toggle_exhausted"
            && first.seat == seat
            && (zone == "base" || is_battlefield_zone(zone))
            && first
                .card_type
                .as_deref()
                .is_some_and(|kind| kind.eq_ignore_ascii_case("unit"))
            && toggles.next().is_none() =>
        {
            OrientationCorrection::Unit(first.id.clone())
        }
        _ => return None,
    };
    (restored == *before).then_some(correction)
}

fn split_resolution_end<'a>(
    before: &Frame,
    steps: impl Iterator<Item = (usize, &'a Step, &'a Frame)>,
    first: usize,
) -> Option<usize> {
    // RiftAtlas prepends new chain entries. Following the first entry alone
    // would miss an intervening response elsewhere in the chain array.
    let chain = before.state.chain_entries.as_ref()?.as_array()?;
    let top = chain.first()?.get("id")?.as_str()?;
    let mut previous = &before.state;
    let mut last = None;
    for (index, step, frame) in steps {
        let current = &frame.state;
        if !same_turn_step(&before.state, current) {
            break;
        }
        let Some(current_chain) = current.chain_entries.as_ref().and_then(Value::as_array) else {
            break;
        };
        if step.action_type == "chain_resolve"
            && current_chain.as_slice() == &chain[1..]
            && current_chain
                .iter()
                .all(|entry| entry.get("id").and_then(Value::as_str) != Some(top))
        {
            return last.map(|_| index);
        }
        if current_chain != chain
            || current.target_arrows_by_player != previous.target_arrows_by_player
            || !observed_resolution_effect(&step.action_type, previous, current)
        {
            break;
        }
        last = Some(index);
        previous = current;
    }
    last.filter(|end| *end > first)
}

fn observed_resolution_effect(action: &str, before: &State, after: &State) -> bool {
    let routes = match action {
        "draw_cards" => &[("deck", "hand")][..],
        "take_card_from_deck" => &[("deck", "hand"), ("deck", "trash")],
        "rune_batch" => &[("runeDeck", "runeArea")],
        "move_cards_to_trash_batch" => &[("hand", "trash")],
        "move_card" => &[("trash", "banished"), ("banished", "trash")],
        "send_to_deck" => &[("trash", "deck"), ("banished", "deck")],
        "set_hand_reveal" | "adjust_card_counter" | "clear_card_counter" => &[],
        _ => return false,
    };
    let delta = diff_state(&snapshot(before), &snapshot(after));
    if delta.score_delta != [0, 0]
        || delta.xp_delta != [0, 0]
        || delta.floating_delta != [[0, 0]; 2]
        || !delta.appeared.is_empty()
        || !delta.vanished.is_empty()
        || !delta.reordered.is_empty()
        || !delta.toggles.is_empty()
        || !delta.hidden_changes.is_empty()
        || !delta.attaches.is_empty()
    {
        return false;
    }

    if routes.is_empty() {
        // The reveal can be log-only in omniscient captures.
        delta.moved.is_empty()
            && match action {
                "set_hand_reveal" => delta.counters.is_empty(),
                _ => delta.hand_reveal == [None, None],
            }
    } else {
        !delta.moved.is_empty()
            && delta.counters.is_empty()
            && delta.hand_reveal == [None, None]
            && delta.moved.iter().all(|movement| {
                movement.from_seat == movement.to_seat
                    && routes.contains(&(movement.from, movement.to))
            })
    }
}

// ---------------------------------------------------------------------------
// State snapshots and deltas
// ---------------------------------------------------------------------------

const ZONES: [&str; 13] = [
    "deck",
    "hand",
    "trash",
    "banished",
    "base",
    "battlefieldA",
    "battlefieldB",
    "battlefieldC",
    "battlefieldToken",
    "runeDeck",
    "runeArea",
    "champion",
    "legend",
];

fn is_battlefield_zone(zone: &str) -> bool {
    matches!(
        zone,
        "battlefieldA" | "battlefieldB" | "battlefieldC" | "battlefieldToken"
    )
}

fn is_play_zone(zone: &str) -> bool {
    zone == "base" || zone == "champion" || is_battlefield_zone(zone)
}

fn is_board_zone(zone: &str) -> bool {
    matches!(
        zone,
        "hand" | "base" | "champion" | "trash" | "battlefieldToken"
    ) || is_battlefield_zone(zone)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CardRef {
    id: String,
    name: String,
    code: Option<String>,
    card_type: Option<String>,
    seat: u8,
    zone: &'static str,
    exhausted: bool,
    hidden: bool,
    red: i64,
    white: i64,
    effective_might: Option<i64>,
    attached_to: Option<String>,
    keywords: Vec<String>,
}

impl CardRef {
    fn from_card(card: &Card, seat: u8, zone: &'static str) -> Self {
        CardRef {
            id: card.id.clone(),
            name: card.name.clone(),
            code: card.card_code.clone(),
            card_type: card.card_type.clone(),
            seat,
            zone,
            exhausted: card.exhausted,
            hidden: card.hidden,
            red: card.red_counter,
            white: card.white_counter,
            effective_might: card.effective_might,
            attached_to: card.attached_to_card_id.clone(),
            keywords: card
                .keywords
                .iter()
                .map(|word| word.to_lowercase())
                .collect(),
        }
    }

    fn label(&self) -> String {
        if self.name.is_empty() {
            self.code.clone().unwrap_or_else(|| self.id.clone())
        } else {
            self.name.clone()
        }
    }

    fn type_lower(&self) -> String {
        self.card_type.as_deref().unwrap_or_default().to_lowercase()
    }

    fn is_reaction(&self) -> bool {
        self.keywords.iter().any(|keyword| keyword == "reaction")
    }

    fn play_kind(&self) -> &'static str {
        match self.type_lower().as_str() {
            "unit" => "play_unit",
            "spell" => "play_spell",
            "gear" => "play_gear",
            _ => "play_card",
        }
    }

    fn insert_details(&self, details: &mut JsonMap<String, Value>) {
        details.insert("card".to_owned(), json!(self.label()));
        details.insert("cardId".to_owned(), json!(self.id));
        if let Some(code) = &self.code {
            details.insert("cardCode".to_owned(), json!(code));
        }
        if let Some(card_type) = &self.card_type {
            details.insert("cardType".to_owned(), json!(card_type));
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Snapshot {
    cards: HashMap<String, CardRef>,
    orders: HashMap<(&'static str, u8), Vec<String>>,
    selected: [Option<String>; 2],
    selected_code: [Option<String>; 2],
    scores: [i64; 2],
    xp: [i64; 2],
    floating: [[i64; 2]; 2],
    hand_reveal: [bool; 2],
}

fn snapshot(state: &State) -> Snapshot {
    let mut snap = Snapshot::default();
    for (seat, player) in state.seats().iter().enumerate() {
        let Some(player) = player else { continue };
        let seat = seat as u8;
        snap.selected[seat as usize] = player.selected_battlefield.clone();
        snap.selected_code[seat as usize] = player.selected_battlefield_card_code.clone();
        snap.scores[seat as usize] = i64::from(player.board.score);
        snap.xp[seat as usize] = player.board.legend_xp;
        snap.floating[seat as usize] = [
            player.board.floating_energy.unwrap_or_default(),
            player.board.floating_power,
        ];
        snap.hand_reveal[seat as usize] = player
            .board
            .hand_reveal_to_opponent
            .as_ref()
            .and_then(Value::as_bool)
            .unwrap_or(false);
        for (zone, cards) in player.board.all_zones() {
            let mut order = Vec::with_capacity(cards.len());
            for card in cards {
                if card.is_placeholder {
                    continue;
                }
                order.push(card.id.clone());
                snap.cards
                    .insert(card.id.clone(), CardRef::from_card(card, seat, zone));
            }
            snap.orders.insert((zone, seat), order);
        }
    }
    snap
}

fn build_snapshots(replay: &Replay, folded: &Folded) -> Vec<Snapshot> {
    let mut snapshots = Vec::with_capacity(folded.steps.len() + 1);
    let base = replay
        .frames
        .get(folded.base_raw)
        .map(|frame| snapshot(&frame.state))
        .unwrap_or_default();
    snapshots.push(base);
    for step in &folded.steps {
        let state = replay
            .frames
            .get(step.raw_index)
            .map(|frame| snapshot(&frame.state))
            .unwrap_or_default();
        snapshots.push(state);
    }
    snapshots
}

#[derive(Clone, Debug)]
struct CardMove {
    card: CardRef,
    from: &'static str,
    to: &'static str,
    from_seat: u8,
    to_seat: u8,
    attachment_follow: bool,
}

#[derive(Clone, Debug)]
struct CardToggle {
    card: CardRef,
    exhausted: bool,
    rune: bool,
}

#[derive(Clone, Debug, Default)]
struct StateDiff {
    moved: Vec<CardMove>,
    toggles: Vec<CardToggle>,
    hidden_changes: Vec<(CardRef, bool)>,
    attaches: Vec<(CardRef, Option<String>)>,
    counters: Vec<(CardRef, i64, i64)>,
    appeared: Vec<CardRef>,
    vanished: Vec<CardRef>,
    reordered: Vec<&'static str>,
    score_delta: [i64; 2],
    xp_delta: [i64; 2],
    floating_delta: [[i64; 2]; 2],
    hand_reveal: [Option<bool>; 2],
    changed_units: bool,
    changed: bool,
}

fn diff_state(before: &Snapshot, after: &Snapshot) -> StateDiff {
    let mut diff = StateDiff::default();
    for (id, current) in &after.cards {
        match before.cards.get(id) {
            Some(previous) => {
                if current.zone != previous.zone || current.seat != previous.seat {
                    diff.changed = true;
                    diff.changed_units |=
                        is_board_zone(current.zone) || is_board_zone(previous.zone);
                    diff.moved.push(CardMove {
                        card: current.clone(),
                        from: previous.zone,
                        to: current.zone,
                        from_seat: previous.seat,
                        to_seat: current.seat,
                        attachment_follow: false,
                    });
                } else {
                    if current.exhausted != previous.exhausted {
                        diff.changed = true;
                        diff.toggles.push(CardToggle {
                            card: current.clone(),
                            exhausted: current.exhausted,
                            rune: current.zone == "runeArea" || current.zone == "runeDeck",
                        });
                    }
                    if current.hidden != previous.hidden {
                        diff.changed = true;
                        diff.hidden_changes.push((current.clone(), current.hidden));
                    }
                    if current.attached_to != previous.attached_to {
                        diff.changed = true;
                        diff.attaches
                            .push((current.clone(), current.attached_to.clone()));
                    }
                    if current.red != previous.red || current.white != previous.white {
                        diff.changed = true;
                        diff.counters.push((
                            current.clone(),
                            current.red - previous.red,
                            current.white - previous.white,
                        ));
                    }
                }
            }
            None => {
                diff.changed = true;
                diff.changed_units |= is_board_zone(current.zone);
                diff.appeared.push(current.clone());
            }
        }
    }
    for (id, previous) in &before.cards {
        if !after.cards.contains_key(id) {
            diff.changed = true;
            diff.changed_units |= is_board_zone(previous.zone);
            diff.vanished.push(previous.clone());
        }
    }
    // Mark cards that moved only because the host they are attached to moved.
    for index in 0..diff.moved.len() {
        let host = diff.moved[index].card.attached_to.clone();
        let Some(host) = host else { continue };
        let from = diff.moved[index].from;
        let to = diff.moved[index].to;
        if diff
            .moved
            .iter()
            .any(|other| other.card.id == host && other.from == from && other.to == to)
        {
            diff.moved[index].attachment_follow = true;
        }
    }
    for (zone, seat) in after.orders.keys() {
        let Some(after_ids) = after.orders.get(&(*zone, *seat)) else {
            continue;
        };
        let Some(before_ids) = before.orders.get(&(*zone, *seat)) else {
            continue;
        };
        if after_ids != before_ids && after_ids.len() == before_ids.len() {
            let mut sorted_after = after_ids.clone();
            let mut sorted_before = before_ids.clone();
            sorted_after.sort();
            sorted_before.sort();
            if sorted_after == sorted_before {
                diff.changed = true;
                if !diff.reordered.contains(zone) {
                    diff.reordered.push(zone);
                }
            }
        }
    }
    for seat in 0..2 {
        diff.score_delta[seat] = after.scores[seat] - before.scores[seat];
        diff.xp_delta[seat] = after.xp[seat] - before.xp[seat];
        diff.floating_delta[seat] = [
            after.floating[seat][0] - before.floating[seat][0],
            after.floating[seat][1] - before.floating[seat][1],
        ];
        if after.hand_reveal[seat] != before.hand_reveal[seat] {
            diff.changed = true;
            diff.hand_reveal[seat] = Some(after.hand_reveal[seat]);
        }
    }
    diff
}

fn battlefield_name(snapshot: &Snapshot, zone: &str) -> Option<String> {
    match zone {
        "battlefieldA" => snapshot.selected[0].clone(),
        "battlefieldB" => snapshot.selected[1].clone(),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    /// Standalone structure/setup decision; never absorbs other steps.
    Boundary,
    /// Anchor of a play/board-action container intent.
    PlayAnchor,
    /// Anchor of an equip action (can fold into the gear play that set it up).
    EquipAnchor,
    SubPayment,
    SubRune,
    SubToggleRune,
    SubToggleOther,
    SubTarget,
    SubChain,
    SubEffect,
    SubCounter,
    SubPeek,
    SubHide,
    SubConquer,
    Noise,
    Unknown,
}

#[derive(Clone, Debug)]
struct Classified {
    idx: usize,
    action: String,
    class: Class,
    kind: String,
    actor: Option<u8>,
    texts: Vec<String>,
    card: Option<CardRef>,
    chain_name: Option<String>,
    details: JsonMap<String, Value>,
    changed_units: bool,
    battlefield: Option<String>,
    noise: bool,
}

impl Classified {
    fn new(idx: usize, action: &str) -> Self {
        Classified {
            idx,
            action: action.to_owned(),
            class: Class::Unknown,
            kind: format!("unknown_{action}"),
            actor: None,
            texts: Vec::new(),
            card: None,
            chain_name: None,
            details: JsonMap::new(),
            changed_units: false,
            battlefield: None,
            noise: false,
        }
    }
}

fn seat_of(replay: &Replay, player_id: &str) -> Option<u8> {
    replay
        .players
        .iter()
        .find(|player| player.id == player_id)
        .map(|player| player.seat)
}

fn actor_from_log(replay: &Replay, step: &Step) -> Option<u8> {
    step.new_log
        .iter()
        .filter_map(|entry| entry.author_player_id.as_deref())
        .find_map(|author| seat_of(replay, author))
}

fn actor_from_frame(replay: &Replay, step: &Step) -> Option<u8> {
    let frame = replay.frames.get(step.raw_index)?;
    [
        frame.actor_player_id.as_deref(),
        frame.active_player_id.as_deref(),
        frame.state.active_turn_player_id.as_deref(),
    ]
    .into_iter()
    .flatten()
    .find_map(|active| seat_of(replay, active))
}

/// Infer the actor of a `chain_add` frame from the payment/toggle frames that
/// follow it (the "Played X from hand." log entry itself has no author).
fn infer_actor_from_following(replay: &Replay, folded: &Folded, start: usize) -> Option<u8> {
    let keywords = ["paid ", "exhausted ", "readied ", "equipped ", "conquered "];
    for step in folded.steps.iter().skip(start).take(4) {
        for entry in &step.new_log {
            let text = entry.text.as_deref().unwrap_or_default();
            if !keywords.iter().any(|keyword| text.contains(keyword)) {
                continue;
            }
            if let Some(author) = entry.author_player_id.as_deref()
                && let Some(seat) = seat_of(replay, author)
            {
                return Some(seat);
            }
        }
    }
    None
}

fn parse_after<'a>(text: &'a str, marker: &str) -> Option<&'a str> {
    let start = text.find(marker)? + marker.len();
    Some(&text[start..])
}

fn parse_played_name(texts: &[String]) -> Option<String> {
    for text in texts {
        if let Some(rest) = parse_after(text, " played ") {
            let end = rest.find(" from ").unwrap_or(rest.len());
            let name = rest[..end].trim().trim_end_matches('.').trim();
            if !name.is_empty() {
                return Some(name.to_owned());
            }
        }
        if let Some(rest) = text.strip_prefix("Played ") {
            let end = rest.find(" from ").unwrap_or(rest.len());
            let name = rest[..end].trim().trim_end_matches('.').trim();
            if !name.is_empty() {
                return Some(name.to_owned());
            }
        }
    }
    None
}

fn parse_equip_targets(texts: &[String]) -> Option<(String, String)> {
    let rest = parse_after(texts.first()?, " equipped ")?;
    let (equip, target) = rest.split_once(" to ")?;
    Some((
        equip.trim().to_owned(),
        target.trim().trim_end_matches('.').trim().to_owned(),
    ))
}

fn parse_battlefield(texts: &[String]) -> Option<String> {
    for text in texts {
        if let Some(rest) = parse_after(text, " at ") {
            let name = rest.trim().trim_end_matches('.').trim();
            if !name.is_empty() {
                return Some(name.to_owned());
            }
        }
        if let Some(rest) = parse_after(text, "conquered ") {
            let end = rest.find(" and ").unwrap_or(rest.len());
            let name = rest[..end].trim().trim_end_matches('.').trim();
            if !name.is_empty() {
                return Some(name.to_owned());
            }
        }
    }
    None
}

fn text_marker_exists(texts: &[String], marker: &str) -> bool {
    texts.iter().any(|text| text.contains(marker))
}

fn first_two_numbers(text: &str) -> (Option<u64>, Option<u64>) {
    let inner = text.find('(').map(|open| &text[open + 1..]).unwrap_or(text);
    let numbers: Vec<u64> = inner
        .split(|character: char| !character.is_ascii_digit())
        .filter(|part| !part.is_empty())
        .filter_map(|part| part.parse().ok())
        .collect();
    (numbers.first().copied(), numbers.get(1).copied())
}

fn has_action_consumer(folded: &Folded, index: usize, window: usize) -> bool {
    for step in folded.steps.iter().skip(index + 1).take(window) {
        match step.action_type.as_str() {
            "payment_batch"
            | "rune_batch"
            | "target_arrow_add"
            | "target_arrow_remove"
            | "chain_add"
            | "chain_set_resolve_vote"
            | "chain_resolve"
            | "equip_card" => {
                return true;
            }
            "end_turn" | "end_beginning_phase" => return false,
            _ => {}
        }
    }
    false
}

fn classify_steps(
    replay: &Replay,
    folded: &Folded,
    snapshots: &[Snapshot],
    notes: &mut Vec<String>,
) -> Vec<Classified> {
    let mut classes = Vec::with_capacity(folded.steps.len());
    for (index, step) in folded.steps.iter().enumerate() {
        let action = step.action_type.as_str();
        let before = &snapshots[index];
        let after = &snapshots[index + 1];
        let diff = diff_state(before, after);
        let texts: Vec<String> = step
            .new_log
            .iter()
            .filter_map(|entry| entry.text.clone())
            .filter(|text| !text.is_empty())
            .collect();
        let joined = texts.join(" | ");
        let lower = joined.to_lowercase();
        let log_actor = actor_from_log(replay, step);
        let fallback_actor = actor_from_frame(replay, step);
        let mut classified = Classified::new(index, action);
        classified.texts = texts.clone();
        classified.actor = log_actor.or(fallback_actor);
        classified.changed_units = diff.changed_units;

        match action {
            "game_start" => {
                classified.class = Class::Boundary;
                classified.kind = "game_start".to_owned();
                classified.noise = true;
                classified.details.insert("texts".to_owned(), json!(texts));
            }
            "select_battlefield" => {
                classified.class = Class::Boundary;
                classified.kind = "select_battlefield".to_owned();
                let actor = log_actor.or_else(|| {
                    (0..2)
                        .find(|&seat| {
                            before.selected[seat] != after.selected[seat]
                                || before.selected_code[seat] != after.selected_code[seat]
                        })
                        .map(|seat| seat as u8)
                });
                classified.actor = actor;
                if let Some(seat) = actor.filter(|seat| usize::from(*seat) < 2) {
                    let slot = usize::from(seat);
                    if let Some(name) = &after.selected[slot] {
                        classified
                            .details
                            .insert("battlefield".to_owned(), json!(name));
                    }
                    if let Some(code) = &after.selected_code[slot] {
                        classified
                            .details
                            .insert("cardCode".to_owned(), json!(code));
                    }
                    classified.details.insert("seat".to_owned(), json!(seat));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "roll_initiative" => {
                classified.class = Class::Boundary;
                classified.kind = "roll_initiative".to_owned();
                let mut rolls = JsonMap::new();
                if let Some(frame) = replay.frames.get(step.raw_index)
                    && let Some(Value::Object(values)) = &frame.state.initiative_rolls
                {
                    for (player_id, value) in values {
                        if let Some(seat) = seat_of(replay, player_id) {
                            rolls.insert(seat.to_string(), value.clone());
                        }
                    }
                }
                if !rolls.is_empty() {
                    classified
                        .details
                        .insert("rollsBySeat".to_owned(), Value::Object(rolls));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "choose_first_player" => {
                classified.class = Class::Boundary;
                classified.kind = "choose_first_player".to_owned();
                if let Some(frame) = replay.frames.get(step.raw_index) {
                    let state = &frame.state;
                    if let Some(player_id) = state.first_player_id.as_deref()
                        && let Some(seat) = seat_of(replay, player_id)
                    {
                        classified
                            .details
                            .insert("firstPlayer".to_owned(), json!(seat));
                    }
                    if let Some(player_id) = state.first_player_chooser_id.as_deref()
                        && let Some(seat) = seat_of(replay, player_id)
                    {
                        classified.details.insert("chooser".to_owned(), json!(seat));
                    }
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "submit_mulligan" => {
                classified.class = Class::Boundary;
                classified.kind = "mulligan".to_owned();
                for text in &texts {
                    let (recycled, redrawn) = first_two_numbers(text);
                    if let (Some(recycled), Some(redrawn)) = (recycled, redrawn) {
                        classified
                            .details
                            .insert("recycled".to_owned(), json!(recycled));
                        classified
                            .details
                            .insert("redrawn".to_owned(), json!(redrawn));
                        break;
                    }
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "submit_sideboard" | "request_sideboard_skip" | "respond_sideboard_skip" => {
                classified.class = Class::Boundary;
                classified.kind = "sideboard".to_owned();
                classified
                    .details
                    .insert("action".to_owned(), json!(action));
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "concession" => {
                classified.class = Class::Boundary;
                classified.kind = "concession".to_owned();
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "end_turn" => {
                classified.class = Class::Boundary;
                classified.kind = "end_turn".to_owned();
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "end_beginning_phase" => {
                classified.class = Class::Boundary;
                classified.kind = "end_beginning_phase".to_owned();
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "chain_add" => {
                let vanished = diff
                    .vanished
                    .iter()
                    .find(|card| {
                        matches!(
                            card.zone,
                            "hand" | "trash" | "battlefieldA" | "battlefieldB" | "battlefieldC"
                        )
                    })
                    .cloned();
                let played_name = parse_played_name(&texts);
                let performed = lower.contains("performed card activity");
                if let Some(card) = vanished {
                    classified.class = Class::PlayAnchor;
                    classified.kind = card.play_kind().to_owned();
                    classified.actor = Some(card.seat);
                    classified.chain_name =
                        Some(played_name.clone().unwrap_or_else(|| card.label()));
                    classified.details.insert("zone".to_owned(), json!("chain"));
                    classified
                        .details
                        .insert("from".to_owned(), json!(card.zone));
                    if card.zone != "hand" {
                        classified
                            .details
                            .insert("playedFromZone".to_owned(), json!(card.zone));
                    }
                    if card.is_reaction() {
                        classified
                            .details
                            .insert("reaction".to_owned(), json!(true));
                    }
                    card.insert_details(&mut classified.details);
                    classified.details.insert("texts".to_owned(), json!(texts));
                    classified.card = Some(card);
                } else if performed {
                    classified.class = Class::PlayAnchor;
                    classified.kind = "activate_gear".to_owned();
                    classified.actor = infer_actor_from_following(replay, folded, index + 1)
                        .or(log_actor)
                        .or(fallback_actor);
                    classified.details.insert("texts".to_owned(), json!(texts));
                    classified
                        .details
                        .insert("activity".to_owned(), json!(true));
                } else if let Some(name) = played_name {
                    classified.class = Class::PlayAnchor;
                    classified.kind = "play_card".to_owned();
                    classified.actor = infer_actor_from_following(replay, folded, index + 1)
                        .or(log_actor)
                        .or(fallback_actor);
                    classified.chain_name = Some(name.clone());
                    classified.details.insert("card".to_owned(), json!(name));
                    classified.details.insert("texts".to_owned(), json!(texts));
                } else {
                    classified.class = Class::SubChain;
                    classified.kind = "auto_event".to_owned();
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "payment_batch" => {
                classified.class = Class::SubPayment;
                classified.kind = "payment_batch".to_owned();
                classified.details.insert("costs".to_owned(), json!(texts));
            }
            "rune_batch" => {
                classified.class = Class::SubRune;
                classified.kind = "tap_runes".to_owned();
                if !diff.moved.is_empty() {
                    classified
                        .details
                        .insert("runeMoves".to_owned(), json!(diff.moved.len()));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "toggle_exhausted" => {
                let toggled = diff.toggles.iter().find(|toggle| !toggle.rune).cloned();
                if let Some(toggle) = toggled {
                    if toggle.exhausted && has_action_consumer(folded, index, 2) {
                        classified.class = Class::PlayAnchor;
                        classified.kind = "activate_gear".to_owned();
                        classified.actor = log_actor.or(fallback_actor).or(Some(toggle.card.seat));
                        classified.card = Some(toggle.card.clone());
                        toggle.card.insert_details(&mut classified.details);
                        classified
                            .details
                            .insert("exhausted".to_owned(), json!(true));
                        classified.details.insert("texts".to_owned(), json!(texts));
                    } else {
                        classified.class = Class::SubToggleOther;
                        classified.kind = "manual_toggle".to_owned();
                        classified.card = Some(toggle.card.clone());
                        toggle.card.insert_details(&mut classified.details);
                        classified
                            .details
                            .insert("exhausted".to_owned(), json!(toggle.exhausted));
                        classified.details.insert("texts".to_owned(), json!(texts));
                    }
                } else if diff.toggles.iter().any(|toggle| toggle.rune) {
                    classified.class = Class::SubToggleRune;
                    classified.kind = "tap_runes".to_owned();
                    if !texts.is_empty() {
                        classified.details.insert("texts".to_owned(), json!(texts));
                    }
                } else {
                    classified.class = Class::Noise;
                    classified.kind = "manual_toggle".to_owned();
                    classified.noise = true;
                    if !texts.is_empty() {
                        classified.details.insert("texts".to_owned(), json!(texts));
                    }
                }
            }
            "move_card" => classify_move_card(&mut classified, &diff, &lower, &texts, after),
            "equip_card" => {
                let attached = diff
                    .attaches
                    .iter()
                    .find(|(card, target)| {
                        card.attached_to.is_some() && *target == card.attached_to
                    })
                    .map(|(card, _)| card.clone())
                    .or_else(|| diff.attaches.first().map(|(card, _)| card.clone()));
                let parsed = parse_equip_targets(&texts);
                let card_name = attached
                    .as_ref()
                    .map(CardRef::label)
                    .or_else(|| parsed.as_ref().map(|(equip, _)| equip.clone()));
                let target_name = attached
                    .as_ref()
                    .and_then(|card| card.attached_to.as_ref())
                    .cloned()
                    .or_else(|| parsed.as_ref().map(|(_, target)| target.clone()));
                if card_name.is_some() || parsed.is_some() {
                    classified.class = Class::EquipAnchor;
                    classified.kind = "equip_card".to_owned();
                    classified.actor = log_actor.or(fallback_actor);
                    if let Some(name) = &card_name {
                        classified.details.insert("card".to_owned(), json!(name));
                    }
                    if let Some(target) = &target_name {
                        classified
                            .details
                            .insert("target".to_owned(), json!(target));
                    }
                    classified.card = attached;
                    classified.details.insert("texts".to_owned(), json!(texts));
                } else {
                    classified.class = Class::Noise;
                    classified.kind = "equip_noop".to_owned();
                    classified.noise = true;
                    if !texts.is_empty() {
                        classified.details.insert("texts".to_owned(), json!(texts));
                    }
                }
            }
            "target_arrow_add" | "target_arrow_remove" | "target_arrow_remove_from_source" => {
                classified.class = Class::SubTarget;
                classified.kind = "target_arrow".to_owned();
                classified.details.insert("arrow".to_owned(), json!(action));
                if let Some(target) = infer_target(index, folded, snapshots) {
                    classified
                        .details
                        .insert("target".to_owned(), json!(target));
                }
            }
            "chain_set_resolve_vote" | "chain_resolve" => {
                classified.class = Class::SubChain;
                let name = if action == "chain_resolve" {
                    texts
                        .iter()
                        .find_map(|text| parse_after(text, "Chain resolved: ").map(str::to_owned))
                } else {
                    texts
                        .iter()
                        .find_map(|text| parse_after(text, "Approved ").map(str::to_owned))
                };
                classified.chain_name = name
                    .as_ref()
                    .map(|name| name.trim().trim_end_matches('.').trim().to_owned());
                classified.kind = "chain_bookkeeping".to_owned();
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "chain_set_repeat" | "chain_set_flow" => {
                classified.class = Class::SubChain;
                classified.kind = "chain_bookkeeping".to_owned();
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "battlefield_conquer_pass_focus"
            | "battlefield_conquer_pass_response"
            | "battlefield_conquer_confirm"
            | "battlefield_conquer_dismiss" => {
                classified.class = Class::SubConquer;
                classified.kind = "battlefield_conquer".to_owned();
                classified.battlefield = parse_battlefield(&texts);
                if let Some(battlefield) = &classified.battlefield {
                    classified
                        .details
                        .insert("battlefield".to_owned(), json!(battlefield));
                }
                if action == "battlefield_conquer_confirm"
                    && let Some(seat) = classified.actor.filter(|seat| usize::from(*seat) < 2)
                {
                    let delta = diff.score_delta[usize::from(seat)];
                    if delta != 0 {
                        classified
                            .details
                            .insert("scoreDelta".to_owned(), json!(delta));
                    }
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "draw_cards" => {
                classified.class = Class::SubEffect;
                classified.kind = "auto_event".to_owned();
                let drawn: Vec<String> = diff
                    .moved
                    .iter()
                    .filter(|movement| movement.from == "deck" && movement.to == "hand")
                    .map(|movement| movement.card.label())
                    .collect();
                classified
                    .details
                    .insert("effect".to_owned(), json!("draw"));
                if !drawn.is_empty() {
                    classified.details.insert("cards".to_owned(), json!(drawn));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "move_cards_to_trash_batch" | "move_off_board_cards_batch" => {
                classified.class = Class::SubEffect;
                classified.kind = "auto_event".to_owned();
                let cards: Vec<String> = diff
                    .moved
                    .iter()
                    .filter(|movement| movement.to == "trash" || movement.to == "banished")
                    .map(|movement| movement.card.label())
                    .collect();
                classified
                    .details
                    .insert("effect".to_owned(), json!("destroy"));
                if !cards.is_empty() {
                    classified.details.insert("cards".to_owned(), json!(cards));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "create_token" => {
                classified.class = Class::SubEffect;
                classified.kind = "auto_event".to_owned();
                let tokens: Vec<String> = diff
                    .appeared
                    .iter()
                    .filter(|card| card.card_type.is_some() || card.is_board_token())
                    .map(CardRef::label)
                    .collect();
                classified
                    .details
                    .insert("effect".to_owned(), json!("create_token"));
                if !tokens.is_empty() {
                    classified.details.insert("cards".to_owned(), json!(tokens));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "duplicate_card" => {
                classified.class = Class::SubEffect;
                classified.kind = "auto_event".to_owned();
                let cards: Vec<String> = diff.appeared.iter().map(CardRef::label).collect();
                classified
                    .details
                    .insert("effect".to_owned(), json!("duplicate"));
                if !cards.is_empty() {
                    classified.details.insert("cards".to_owned(), json!(cards));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "adjust_card_might" => {
                classified.class = Class::SubEffect;
                classified.kind = "auto_event".to_owned();
                classified
                    .details
                    .insert("effect".to_owned(), json!("might"));
                let target = texts.iter().find_map(|text| {
                    parse_after(text, "applied buff to ")
                        .map(|rest| rest.trim().trim_end_matches('.').trim().to_owned())
                });
                if let Some(target) = target {
                    classified
                        .details
                        .insert("target".to_owned(), json!(target));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "send_to_deck" | "send_to_rune_deck" | "recycle_all_trash_to_deck" => {
                classified.class = Class::SubEffect;
                classified.kind = "auto_event".to_owned();
                classified
                    .details
                    .insert("effect".to_owned(), json!("recycle"));
                let cards: Vec<String> = diff
                    .moved
                    .iter()
                    .map(|movement| movement.card.label())
                    .collect();
                if !cards.is_empty() {
                    classified.details.insert("cards".to_owned(), json!(cards));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "set_extra_turn" | "animate_orianna_gear" | "roll_die" => {
                classified.class = Class::SubEffect;
                classified.kind = "auto_event".to_owned();
                classified
                    .details
                    .insert("effect".to_owned(), json!(action));
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "set_score" | "adjust_legend_xp" => {
                classified.class = Class::SubEffect;
                classified.kind = "auto_event".to_owned();
                classified
                    .details
                    .insert("effect".to_owned(), json!(action));
                let delta = match action {
                    "set_score" => diff.score_delta.to_vec(),
                    _ => diff.xp_delta.to_vec(),
                };
                classified.details.insert(
                    "deltas".to_owned(),
                    json!({"seat0": delta[0], "seat1": delta[1]}),
                );
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "adjust_card_counter" => {
                classified.class = Class::SubCounter;
                classified.kind = "adjust_counter".to_owned();
                let counters: Vec<Value> = diff
                    .counters
                    .iter()
                    .map(|(card, red, white)| {
                        json!({"card": card.label(), "red": red, "white": white})
                    })
                    .collect();
                if !counters.is_empty() {
                    classified
                        .details
                        .insert("counters".to_owned(), json!(counters));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "clear_card_counter" => {
                classified.class = Class::SubCounter;
                classified.kind = "clear_counter".to_owned();
                let cards: Vec<String> = diff
                    .counters
                    .iter()
                    .map(|(card, _, _)| card.label())
                    .collect();
                if !cards.is_empty() {
                    classified.details.insert("cards".to_owned(), json!(cards));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "peek_deck_top"
            | "set_deck_peek_card_reveal"
            | "set_deck_peek_cards_reveal"
            | "take_card_from_deck"
            | "take_top_from_deck"
            | "clear_deck_peek"
            | "dismiss_deck_peek"
            | "recycle_deck_peek_card"
            | "put_deck_peek_card_on_top" => {
                classified.class = Class::SubPeek;
                classified.kind = "deck_peek".to_owned();
                let taken: Vec<String> = diff
                    .moved
                    .iter()
                    .filter(|movement| movement.from == "deck" && movement.to == "hand")
                    .map(|movement| movement.card.label())
                    .collect();
                if !taken.is_empty() {
                    classified.details.insert("taken".to_owned(), json!(taken));
                }
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "set_card_hidden" => {
                if let Some((card, hidden)) = diff
                    .hidden_changes
                    .iter()
                    .find(|(_, hidden)| *hidden)
                    .cloned()
                {
                    classified.class = Class::SubHide;
                    classified.kind = "hide_card".to_owned();
                    classified.card = Some(card.clone());
                    classified.actor = log_actor.or(fallback_actor).or(Some(card.seat));
                    card.insert_details(&mut classified.details);
                    classified
                        .details
                        .insert("hidden".to_owned(), json!(hidden));
                    if !texts.is_empty() {
                        classified.details.insert("texts".to_owned(), json!(texts));
                    }
                } else {
                    classified.class = Class::Noise;
                    classified.kind = "set_card_revealed".to_owned();
                    classified.noise = true;
                    if let Some(card) = diff.hidden_changes.first().map(|(card, _)| card) {
                        card.insert_details(&mut classified.details);
                    }
                    if !texts.is_empty() {
                        classified.details.insert("texts".to_owned(), json!(texts));
                    }
                }
            }
            "set_card_revealed_to_opponent" => {
                classified.class = Class::Noise;
                classified.kind = "set_card_revealed".to_owned();
                classified.noise = true;
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "set_card_label" => {
                classified.class = Class::Noise;
                classified.kind = "set_card_label".to_owned();
                classified.noise = true;
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "set_hand_reveal" => {
                classified.class = Class::Noise;
                classified.kind = "set_hand_reveal".to_owned();
                classified.noise = true;
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "adjust_floating_resource" => {
                classified.class = Class::Noise;
                classified.kind = "floating_resource_adjust".to_owned();
                classified.noise = true;
                classified.details.insert(
                    "delta".to_owned(),
                    json!({
                        "seat0": diff.floating_delta[0],
                        "seat1": diff.floating_delta[1],
                    }),
                );
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "set_stop_at_beginning_phase" | "set_show_legend_xp_counter" => {
                classified.class = Class::Noise;
                classified.kind = "manual_toggle".to_owned();
                classified.noise = true;
                classified
                    .details
                    .insert("action".to_owned(), json!(action));
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
            }
            "rewind_last_action" => {
                classified.class = Class::Unknown;
                classified.kind = "unknown_rewind_last_action".to_owned();
                classified.noise = true;
                notes.push(format!(
                    "rewind frame raw {} leaked into the folded step list",
                    step.raw_index
                ));
            }
            _ => {
                classified.class = Class::Unknown;
                classified.kind = format!("unknown_{action}");
                classified.noise = !diff.changed_units;
                if !texts.is_empty() {
                    classified.details.insert("texts".to_owned(), json!(texts));
                }
                notes.push(format!(
                    "unclassified actionType {action:?} at raw {}",
                    step.raw_index
                ));
            }
        }
        classes.push(classified);
    }
    classes
}

impl CardRef {
    /// Tokens are created without a card code but with a normal name.
    fn is_board_token(&self) -> bool {
        self.code.is_none() && !self.name.is_empty() && self.card_type.is_some()
    }
}

fn infer_target(index: usize, folded: &Folded, snapshots: &[Snapshot]) -> Option<String> {
    for j in index + 1..(index + 4).min(folded.steps.len()) {
        let diff = diff_state(&snapshots[j], &snapshots[j + 1]);
        if let Some((card, _, _)) = diff.counters.first() {
            return Some(card.label());
        }
        if let Some((card, _)) = diff.hidden_changes.first() {
            return Some(card.label());
        }
        if let Some((card, _)) = diff.attaches.first() {
            return Some(card.label());
        }
        for toggle in &diff.toggles {
            if !toggle.rune {
                return Some(toggle.card.label());
            }
        }
        for text in &folded.steps[j].new_log {
            if let Some(rest) = text
                .text
                .as_deref()
                .and_then(|text| parse_after(text, "applied buff to "))
            {
                return Some(rest.trim().trim_end_matches('.').trim().to_owned());
            }
        }
    }
    None
}

fn classify_move_card(
    classified: &mut Classified,
    diff: &StateDiff,
    lower: &str,
    texts: &[String],
    after: &Snapshot,
) {
    let primaries: Vec<&CardMove> = diff
        .moved
        .iter()
        .filter(|movement| !movement.attachment_follow)
        .collect();
    if primaries.is_empty() {
        classified.class = Class::Noise;
        classified.kind = if lower.contains("to trash") {
            "manual_move_to_trash".to_owned()
        } else {
            "manual_move".to_owned()
        };
        classified.noise = true;
        if !diff.reordered.is_empty() {
            classified
                .details
                .insert("reorderedZones".to_owned(), json!(diff.reordered));
        }
        if !texts.is_empty() {
            classified.details.insert("texts".to_owned(), json!(texts));
        }
        return;
    }
    let primary = primaries[0];
    let card = primary.card.clone();
    classified.actor = classified.actor.or(Some(card.seat));
    classified.card = Some(card.clone());
    card.insert_details(&mut classified.details);

    let mut from_zones: Vec<&'static str> = primaries.iter().map(|m| m.from).collect();
    from_zones.sort_unstable();
    from_zones.dedup();
    let mut to_zones: Vec<&'static str> = primaries.iter().map(|m| m.to).collect();
    to_zones.sort_unstable();
    to_zones.dedup();
    let from = from_zones.first().copied().unwrap_or(card.zone);
    let to = to_zones.first().copied().unwrap_or(card.zone);
    classified.details.insert("from".to_owned(), json!(from));
    classified.details.insert("to".to_owned(), json!(to));
    classified.details.insert("zone".to_owned(), json!(to));

    if to_zones.len() == 1 && is_battlefield_zone(to) {
        if let Some(name) = battlefield_name(after, to) {
            classified
                .details
                .insert("battlefield".to_owned(), json!(name));
            classified.battlefield = Some(name);
        }
    } else if let Some(name) = parse_after(before_or_after_text(texts), " to ") {
        let name = name.trim().trim_end_matches('.').trim();
        if !name.is_empty() && !matches!(name, "hand" | "base" | "trash" | "deck") {
            classified
                .details
                .insert("battlefield".to_owned(), json!(name));
        }
    }

    let hidden =
        primaries.iter().any(|movement| movement.card.hidden) || lower.contains("hidden card");
    let played = lower.contains("played")
        || primaries.iter().any(|movement| {
            (movement.from == "hand" || movement.from == "trash" || movement.from == "champion")
                && is_play_zone(movement.to)
        });
    let moved_to_battlefield = primaries
        .iter()
        .any(|movement| is_battlefield_zone(movement.to));
    let moved_from_battlefield = primaries
        .iter()
        .any(|movement| is_battlefield_zone(movement.from));

    let mut units: Vec<String> = primaries
        .iter()
        .map(|movement| movement.card.label())
        .collect();
    units.dedup();
    let mut attachments: Vec<String> = diff
        .moved
        .iter()
        .filter(|movement| movement.attachment_follow)
        .map(|movement| movement.card.label())
        .collect();
    attachments.dedup();
    if !attachments.is_empty() {
        classified
            .details
            .insert("attachments".to_owned(), json!(attachments));
    }
    classified.details.insert("units".to_owned(), json!(units));

    if hidden && (lower.contains("put a hidden card") || moved_to_battlefield) {
        classified.class = Class::PlayAnchor;
        classified.kind = "hide_card".to_owned();
        classified.details.insert("hidden".to_owned(), json!(true));
        classified.chain_name = Some(card.label());
    } else if played {
        classified.class = Class::PlayAnchor;
        classified.kind = card.play_kind().to_owned();
        if card.is_reaction() {
            classified
                .details
                .insert("reaction".to_owned(), json!(true));
        }
        classified.chain_name = Some(card.label());
    } else if moved_to_battlefield || (moved_from_battlefield && to == "base") {
        classified.class = Class::PlayAnchor;
        classified.kind = "move_units".to_owned();
    } else if to_zones.len() == 1
        && matches!(to, "hand" | "deck" | "runeDeck" | "banished" | "trash")
    {
        classified.class = Class::SubEffect;
        classified.kind = "auto_event".to_owned();
        classified
            .details
            .insert("effect".to_owned(), json!("move"));
        if !texts.is_empty() {
            classified.details.insert("texts".to_owned(), json!(texts));
        }
    } else {
        // A real zone change we cannot attribute to a play or a move: keep it
        // as a state-changing unknown so the driver sees it.
        classified.class = Class::Unknown;
        classified.kind = "unknown_move_card".to_owned();
        classified.noise = false;
    }
    if is_battlefield_zone(from) && is_battlefield_zone(to) {
        classified.kind = "move_units".to_owned();
        classified.class = Class::PlayAnchor;
    }
    if !texts.is_empty() {
        classified.details.insert("texts".to_owned(), json!(texts));
    }
}

fn before_or_after_text(texts: &[String]) -> &str {
    texts.first().map(String::as_str).unwrap_or("")
}

// ---------------------------------------------------------------------------
// Grouping
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Draft {
    kind: String,
    actor: Option<u8>,
    members: Vec<usize>,
    last_member: usize,
    noise: bool,
    base_details: JsonMap<String, Value>,
    texts: Vec<String>,
    cost_texts: Vec<String>,
    targets: Vec<String>,
    bookkeeping: Vec<String>,
    actions: Vec<String>,
    card_id: Option<String>,
    card_name: Option<String>,
    chain_name: Option<String>,
    chain_done: bool,
    pending_conquer: bool,
    conquer_done: bool,
    conquer_battlefield: Option<String>,
}

impl Draft {
    fn new(kind: &str, actor: Option<u8>, noise: bool) -> Self {
        Draft {
            kind: kind.to_owned(),
            actor,
            members: Vec::new(),
            last_member: 0,
            noise,
            base_details: JsonMap::new(),
            texts: Vec::new(),
            cost_texts: Vec::new(),
            targets: Vec::new(),
            bookkeeping: Vec::new(),
            actions: Vec::new(),
            card_id: None,
            card_name: None,
            chain_name: None,
            chain_done: false,
            pending_conquer: false,
            conquer_done: false,
            conquer_battlefield: None,
        }
    }

    fn single(c: &Classified) -> Self {
        let mut draft = Draft::new(&c.kind, c.actor, c.noise);
        draft.add_anchor(c);
        draft.noise = c.noise;
        draft
    }

    fn container(&self) -> bool {
        self.kind.starts_with("play_")
            || matches!(
                self.kind.as_str(),
                "hide_card"
                    | "move_units"
                    | "activate_gear"
                    | "activate_ability"
                    | "equip_card"
                    | "battlefield_conquer"
                    | "chain_response"
                    | "declare_targets"
            )
    }

    fn add_anchor(&mut self, c: &Classified) {
        self.members.push(c.idx);
        self.last_member = c.idx;
        if self.actor.is_none() {
            self.actor = c.actor;
        }
        if let Some(card) = &c.card {
            if self.card_id.is_none() {
                self.card_id = Some(card.id.clone());
            }
            if self.card_name.is_none() {
                self.card_name = Some(card.label());
            }
        }
        if self.chain_name.is_none() {
            self.chain_name = c.chain_name.clone();
        }
        if let Some(battlefield) = &c.battlefield {
            self.conquer_battlefield = Some(battlefield.clone());
        }
        for (key, value) in &c.details {
            self.base_details.insert(key.clone(), value.clone());
        }
        for text in &c.texts {
            push_unique(&mut self.texts, text);
        }
        push_unique(&mut self.actions, &c.action);
    }

    fn add_member(&mut self, c: &Classified) {
        self.members.push(c.idx);
        self.last_member = c.idx;
        if self.actor.is_none() {
            self.actor = c.actor;
        }
        if self.card_id.is_none()
            && let Some(card) = &c.card
        {
            self.card_id = Some(card.id.clone());
            if self.card_name.is_none() {
                self.card_name = Some(card.label());
            }
        }
        for text in &c.texts {
            push_unique(&mut self.texts, text);
        }
        push_unique(&mut self.actions, &c.action);
        merge_details(&mut self.base_details, &c.details);
        match c.class {
            Class::SubPayment | Class::SubRune | Class::SubToggleRune => {
                for text in &c.texts {
                    push_unique(&mut self.cost_texts, text);
                }
                push_unique(&mut self.bookkeeping, &c.action);
            }
            Class::SubToggleOther => {
                push_unique(&mut self.bookkeeping, &c.action);
            }
            Class::SubTarget => {
                push_unique(&mut self.bookkeeping, &c.action);
                if let Some(target) = c.details.get("target").and_then(Value::as_str) {
                    push_unique(&mut self.targets, target);
                }
            }
            Class::SubChain => {
                push_unique(&mut self.bookkeeping, &c.action);
                if c.action == "chain_resolve" {
                    self.chain_done = true;
                }
            }
            Class::SubConquer => {
                push_unique(&mut self.bookkeeping, &c.action);
                if let Some(battlefield) = &c.battlefield {
                    self.conquer_battlefield = Some(battlefield.clone());
                }
                if c.action == "battlefield_conquer_pass_focus" {
                    self.pending_conquer = true;
                }
                if c.action == "battlefield_conquer_confirm"
                    || c.action == "battlefield_conquer_dismiss"
                {
                    self.conquer_done = true;
                    self.pending_conquer = false;
                }
                merge_details(&mut self.base_details, &c.details);
            }
            Class::SubEffect | Class::SubPeek | Class::SubCounter | Class::SubHide => {
                push_unique(&mut self.bookkeeping, &c.action);
                merge_details(&mut self.base_details, &c.details);
            }
            Class::Noise | Class::Unknown => {
                push_unique(&mut self.bookkeeping, &c.action);
            }
            _ => {}
        }
    }

    fn chain_matches(&self, name: &str) -> bool {
        let name = name.trim().trim_end_matches('.').trim();
        if name.is_empty() {
            return false;
        }
        self.chain_name
            .as_deref()
            .into_iter()
            .chain(self.card_name.as_deref())
            .any(|candidate| name_eq(candidate, name))
    }

    fn card_id_matches(&self, c: &Classified) -> bool {
        match (&self.card_id, &c.card) {
            (Some(left), Some(right)) => left == &right.id,
            _ => false,
        }
    }

    fn actor_compatible(&self, c: &Classified) -> bool {
        match (self.actor, c.actor) {
            (Some(left), Some(right)) => left == right,
            _ => true,
        }
    }

    fn can_absorb_anchor(&self, c: &Classified, distance: usize) -> bool {
        if self.noise || !self.container() {
            return false;
        }
        match c.class {
            Class::EquipAnchor => {
                let name_matches = c
                    .details
                    .get("card")
                    .and_then(Value::as_str)
                    .is_some_and(|name| self.chain_matches(name));
                (self.card_id_matches(c)
                    || name_matches
                    || c.chain_name
                        .as_deref()
                        .is_some_and(|name| self.chain_matches(name)))
                    && distance <= 2
            }
            Class::PlayAnchor if c.kind == "hide_card" => self.card_id_matches(c) && distance <= 2,
            Class::PlayAnchor if c.kind == "activate_gear" => {
                self.kind.starts_with("play_") && distance <= 2
            }
            _ => false,
        }
    }

    fn can_absorb(&self, c: &Classified, distance: usize) -> bool {
        if self.noise || !self.container() {
            return false;
        }
        match c.class {
            Class::SubPayment | Class::SubRune | Class::SubToggleRune => {
                // Moves and conquest sequences are free; energy/rune taps seen
                // next to them belong to the surrounding play, not to the move.
                !matches!(self.kind.as_str(), "move_units" | "battlefield_conquer")
                    && !self.chain_done
                    && !self.conquer_done
                    && distance <= 6
                    && self.actor_compatible(c)
            }
            Class::SubToggleOther => {
                !self.chain_done && !self.conquer_done && distance <= 2 && self.actor_compatible(c)
            }
            Class::SubTarget => !self.conquer_done && distance <= 8,
            Class::SubChain => {
                c.chain_name
                    .as_deref()
                    .is_some_and(|name| self.chain_matches(name))
                    || (!self.chain_done && distance <= 2)
            }
            Class::SubEffect => !self.conquer_done && distance <= 4,
            Class::SubConquer => {
                (self.kind == "move_units" || self.kind == "battlefield_conquer")
                    && !self.conquer_done
                    && distance <= 40
                    && self.battlefield_compatible(c)
            }
            Class::SubHide => distance <= 2 && (self.card_id.is_none() || self.card_id_matches(c)),
            _ => false,
        }
    }

    fn battlefield_compatible(&self, c: &Classified) -> bool {
        match (&self.conquer_battlefield, &c.battlefield) {
            (Some(mine), Some(theirs)) => name_eq(mine, theirs),
            _ => true,
        }
    }

    fn finalize_documents(&self, classes: &[Classified]) -> Value {
        let mut details = self.base_details.clone();
        if !self.texts.is_empty() {
            details.insert("texts".to_owned(), json!(self.texts));
        }
        if !self.cost_texts.is_empty() {
            details.insert("costTexts".to_owned(), json!(self.cost_texts));
        }
        if !self.targets.is_empty() {
            details.insert("targets".to_owned(), json!(self.targets));
        }
        if !self.bookkeeping.is_empty() {
            details.insert("bookkeeping".to_owned(), json!(self.bookkeeping));
        }
        if !self.actions.is_empty() {
            details.insert("actions".to_owned(), json!(self.actions));
        }
        if !self.noise
            && let Some(seat) = self.actor
        {
            details.insert("actor".to_owned(), json!(seat));
        }
        let _ = classes;
        Value::Object(details)
    }
}

fn name_eq(left: &str, right: &str) -> bool {
    let left = left.trim().trim_end_matches('.').trim().to_lowercase();
    let right = right.trim().trim_end_matches('.').trim().to_lowercase();
    left == right
}

fn push_unique(values: &mut Vec<String>, value: &str) {
    if value.is_empty() {
        return;
    }
    if values.last().is_some_and(|last| last == value) {
        return;
    }
    if values.len() >= 48 {
        return;
    }
    values.push(value.to_owned());
}

fn merge_details(target: &mut JsonMap<String, Value>, source: &JsonMap<String, Value>) {
    for (key, value) in source {
        match (target.get_mut(key), value) {
            (Some(Value::Array(existing)), Value::Array(additional)) => {
                for item in additional {
                    if !existing.contains(item) && existing.len() < 48 {
                        existing.push(item.clone());
                    }
                }
            }
            (Some(_), _) => {}
            (None, value) => {
                target.insert(key.clone(), value.clone());
            }
        }
    }
}

fn standalone_key(c: &Classified) -> String {
    match c.class {
        Class::SubPayment | Class::SubRune | Class::SubToggleRune => "resource".to_owned(),
        Class::SubToggleOther => "manual_toggle".to_owned(),
        Class::SubEffect => "auto".to_owned(),
        Class::SubCounter => "counter".to_owned(),
        Class::SubPeek => "peek".to_owned(),
        Class::SubTarget => "arrow".to_owned(),
        Class::SubHide => "hide".to_owned(),
        Class::SubChain => "chain".to_owned(),
        Class::Noise => format!("noise:{}", c.kind),
        Class::Unknown => format!("unknown:{}", c.action),
        _ => String::new(),
    }
}

fn standalone_draft(classes: &[Classified], start: usize) -> (Draft, usize) {
    let key = standalone_key(&classes[start]);
    let mut end = start + 1;
    while end < classes.len() && standalone_key(&classes[end]) == key {
        end += 1;
    }
    let members = &classes[start..end];
    let first = &members[0];
    let (kind, noise) = match first.class {
        Class::SubPayment | Class::SubRune | Class::SubToggleRune => {
            let kind = if members.iter().any(|c| c.action == "payment_batch") {
                "payment_batch".to_owned()
            } else if members.iter().any(|c| {
                c.texts
                    .iter()
                    .any(|text| text.contains("recycled") || text.contains("readied"))
            }) {
                "recycle_runes".to_owned()
            } else {
                "tap_runes".to_owned()
            };
            (kind, false)
        }
        Class::SubToggleOther => ("manual_toggle".to_owned(), true),
        Class::SubEffect => ("auto_event".to_owned(), true),
        Class::SubCounter => {
            let kind = if members.iter().any(|c| c.action == "adjust_card_counter") {
                "adjust_counter".to_owned()
            } else {
                "clear_counter".to_owned()
            };
            (kind, true)
        }
        Class::SubPeek => ("deck_peek".to_owned(), true),
        Class::SubTarget => ("target_arrow".to_owned(), true),
        Class::SubHide => ("hide_card".to_owned(), false),
        Class::SubChain => ("auto_event".to_owned(), true),
        Class::Noise => (first.kind.clone(), true),
        Class::Unknown => (first.kind.clone(), !members.iter().any(|c| c.changed_units)),
        _ => (first.kind.clone(), first.noise),
    };
    let mut draft = Draft::new(&kind, first.actor, noise);
    for member in members {
        draft.add_member(member);
    }
    (draft, end)
}

fn open_anchor(drafts: &mut Vec<Draft>, c: &Classified) -> usize {
    let mut draft = Draft::new(&c.kind, c.actor, false);
    draft.add_anchor(c);
    drafts.push(draft);
    drafts.len() - 1
}

fn open_forward_group(
    drafts: &mut Vec<Draft>,
    classes: &[Classified],
    assigned: &mut [bool],
    start: usize,
    anchor: usize,
) -> usize {
    let anchor_class = &classes[anchor];
    let mut draft = Draft::new(&anchor_class.kind, anchor_class.actor, false);
    for index in start..anchor {
        if !assigned[index] {
            draft.add_member(&classes[index]);
            assigned[index] = true;
        }
    }
    draft.add_anchor(anchor_class);
    assigned[anchor] = true;
    drafts.push(draft);
    drafts.len() - 1
}

fn absorb_forward(
    drafts: &mut Vec<Draft>,
    index: usize,
    classes: &[Classified],
    assigned: &mut [bool],
    mut cursor: usize,
) -> usize {
    while cursor < classes.len() && !assigned[cursor] {
        let candidate = &classes[cursor];
        // Chain resolutions and conquest confirmations interleave with other
        // intents; let the main loop attach them to the intent they actually
        // belong to instead of swallowing them into this one.
        let claimed_elsewhere = match candidate.class {
            Class::SubChain => {
                find_chain_draft_excluding(drafts.as_slice(), candidate, cursor, Some(index))
                    .is_some()
            }
            Class::SubConquer => {
                find_pending_conquer_excluding(drafts.as_slice(), candidate, cursor, Some(index))
                    .is_some()
            }
            _ => false,
        };
        if claimed_elsewhere {
            break;
        }
        let distance = cursor.saturating_sub(drafts[index].last_member);
        if !drafts[index].can_absorb(candidate, distance) {
            break;
        }
        let action = candidate.action.clone();
        drafts[index].add_member(candidate);
        if action == "chain_resolve" {
            drafts[index].chain_done = true;
        }
        assigned[cursor] = true;
        cursor += 1;
    }
    cursor
}

fn find_pending_conquer_excluding(
    drafts: &[Draft],
    c: &Classified,
    index: usize,
    exclude: Option<usize>,
) -> Option<usize> {
    drafts
        .iter()
        .enumerate()
        .rev()
        .find_map(|(candidate, draft)| {
            if Some(candidate) == exclude {
                return None;
            }
            if draft.noise || draft.conquer_done {
                return None;
            }
            let matches_kind = draft.kind == "move_units" || draft.kind == "battlefield_conquer";
            if !matches_kind {
                return None;
            }
            if draft.kind == "move_units" && !draft.pending_conquer {
                return None;
            }
            if index.saturating_sub(draft.last_member) > 40 {
                return None;
            }
            if !draft.battlefield_compatible(c) {
                return None;
            }
            Some(candidate)
        })
}

fn find_pending_conquer(drafts: &[Draft], c: &Classified, index: usize) -> Option<usize> {
    find_pending_conquer_excluding(drafts, c, index, None)
}

fn find_chain_draft_excluding(
    drafts: &[Draft],
    c: &Classified,
    index: usize,
    exclude: Option<usize>,
) -> Option<usize> {
    let name = c.chain_name.as_deref()?;
    drafts
        .iter()
        .enumerate()
        .rev()
        .find_map(|(candidate, draft)| {
            if Some(candidate) == exclude {
                return None;
            }
            if draft.noise || draft.chain_done || !draft.container() {
                return None;
            }
            if index.saturating_sub(draft.last_member) > 40 {
                return None;
            }
            draft.chain_matches(name).then_some(candidate)
        })
}

fn find_chain_draft(drafts: &[Draft], c: &Classified, index: usize) -> Option<usize> {
    find_chain_draft_excluding(drafts, c, index, None)
}

fn open_conquer(
    drafts: &mut Vec<Draft>,
    classes: &[Classified],
    assigned: &mut [bool],
    start: usize,
) -> usize {
    let first = &classes[start];
    let mut draft = Draft::new("battlefield_conquer", first.actor, false);
    draft.add_anchor(first);
    assigned[start] = true;
    drafts.push(draft);
    drafts.len() - 1
}

fn drain_conquer(
    drafts: &mut [Draft],
    index: usize,
    classes: &[Classified],
    assigned: &mut [bool],
    mut cursor: usize,
) -> usize {
    while cursor < classes.len() && !assigned[cursor] {
        let candidate = &classes[cursor];
        let distance = cursor.saturating_sub(drafts[index].last_member);
        let absorb = match candidate.class {
            Class::SubConquer => drafts[index].can_absorb(candidate, distance),
            Class::SubEffect | Class::SubTarget => !drafts[index].conquer_done && distance <= 4,
            _ => false,
        };
        if !absorb {
            break;
        }
        drafts[index].add_member(candidate);
        assigned[cursor] = true;
        cursor += 1;
        if drafts[index].conquer_done {
            break;
        }
    }
    cursor
}

fn find_forward_anchor(classes: &[Classified], start: usize, window: usize) -> Option<usize> {
    // `start` is the first step after the resource sub-op; an anchor at
    // `start + window - 1` is exactly `window` folded steps away from it.
    let limit = (start + window).min(classes.len());
    for (index, candidate) in classes.iter().enumerate().take(limit).skip(start) {
        match candidate.class {
            Class::PlayAnchor | Class::EquipAnchor => return Some(index),
            Class::Boundary | Class::Noise | Class::Unknown => return None,
            _ => {}
        }
    }
    None
}

fn forward_attachable(class: Class) -> bool {
    matches!(
        class,
        Class::SubPayment
            | Class::SubRune
            | Class::SubToggleRune
            | Class::SubToggleOther
            | Class::SubHide
    )
}

fn forward_group_possible(classes: &[Classified], start: usize, anchor: usize) -> bool {
    let first = &classes[start];
    let anchor_class = &classes[anchor];
    // Only pure payment/setup sub-operations may be pulled forward into the
    // following decision; automatic effects in between are their own event.
    let resource_like = |class: Class| {
        matches!(
            class,
            Class::SubPayment
                | Class::SubRune
                | Class::SubToggleRune
                | Class::SubToggleOther
                | Class::SubHide
        )
    };
    if !resource_like(first.class) {
        return false;
    }
    if classes[start..anchor]
        .iter()
        .any(|candidate| !resource_like(candidate.class))
    {
        return false;
    }
    if first.actor.is_none() && anchor_class.actor.is_none() {
        return true;
    }
    let anchor_actor = anchor_class.actor.or(first.actor);
    for candidate in &classes[start..anchor] {
        if let (Some(left), Some(right)) = (candidate.actor, anchor_actor)
            && left != right
        {
            return false;
        }
    }
    true
}

fn group_steps(folded: &Folded, classes: &[Classified], notes: &mut Vec<String>) -> Vec<Draft> {
    let count = classes.len();
    let mut drafts: Vec<Draft> = Vec::new();
    let mut assigned = vec![false; count];
    let mut active: Option<usize> = None;
    let mut cursor = 0usize;
    while cursor < count {
        if assigned[cursor] {
            cursor += 1;
            continue;
        }
        let candidate = &classes[cursor];
        match candidate.class {
            Class::Boundary => {
                assigned[cursor] = true;
                drafts.push(Draft::single(candidate));
                active = None;
                cursor += 1;
            }
            Class::PlayAnchor | Class::EquipAnchor => {
                if let Some(index) = active {
                    let distance = cursor.saturating_sub(drafts[index].last_member);
                    if drafts[index].can_absorb_anchor(candidate, distance) {
                        drafts[index].add_member(candidate);
                        assigned[cursor] = true;
                        cursor += 1;
                        continue;
                    }
                }
                let index = open_anchor(&mut drafts, candidate);
                assigned[cursor] = true;
                active = Some(index);
                cursor = absorb_forward(&mut drafts, index, classes, &mut assigned, cursor + 1);
            }
            Class::SubConquer => {
                if let Some(index) = active {
                    let distance = cursor.saturating_sub(drafts[index].last_member);
                    if drafts[index].can_absorb(candidate, distance) {
                        drafts[index].add_member(candidate);
                        assigned[cursor] = true;
                        cursor += 1;
                        continue;
                    }
                }
                if let Some(index) = find_pending_conquer(&drafts, candidate, cursor) {
                    let raw = folded.steps[cursor].raw_index;
                    notes.push(format!(
                        "attached {} (raw {raw}) to the earlier {} intent out of order",
                        candidate.action, drafts[index].kind
                    ));
                    drafts[index].add_member(candidate);
                    assigned[cursor] = true;
                    cursor += 1;
                    continue;
                }
                let index = open_conquer(&mut drafts, classes, &mut assigned, cursor);
                active = Some(index);
                cursor = drain_conquer(&mut drafts, index, classes, &mut assigned, cursor + 1);
            }
            Class::SubChain => {
                if let Some(index) = find_chain_draft(&drafts, candidate, cursor) {
                    let distance = cursor.saturating_sub(drafts[index].last_member);
                    if distance > 1 {
                        notes.push(format!(
                            "attached chain step {} (raw {}) to an earlier {} intent out of order",
                            candidate.action, folded.steps[cursor].raw_index, drafts[index].kind
                        ));
                    }
                    let resolved = candidate.action == "chain_resolve";
                    drafts[index].add_member(candidate);
                    if resolved {
                        drafts[index].chain_done = true;
                    }
                    assigned[cursor] = true;
                    cursor += 1;
                    continue;
                }
                if let Some(index) = active {
                    let distance = cursor.saturating_sub(drafts[index].last_member);
                    if drafts[index].can_absorb(candidate, distance) {
                        let resolved = candidate.action == "chain_resolve";
                        drafts[index].add_member(candidate);
                        if resolved {
                            drafts[index].chain_done = true;
                        }
                        assigned[cursor] = true;
                        cursor += 1;
                        continue;
                    }
                }
                let (draft, next) = standalone_draft(classes, cursor);
                assigned[cursor..next].fill(true);
                drafts.push(draft);
                cursor = next;
            }
            _ => {
                if let Some(index) = active {
                    let distance = cursor.saturating_sub(drafts[index].last_member);
                    if drafts[index].can_absorb(candidate, distance) {
                        drafts[index].add_member(candidate);
                        assigned[cursor] = true;
                        cursor += 1;
                        continue;
                    }
                }
                if forward_attachable(candidate.class)
                    && let Some(anchor) = find_forward_anchor(classes, cursor + 1, 3)
                    && forward_group_possible(classes, cursor, anchor)
                {
                    let index =
                        open_forward_group(&mut drafts, classes, &mut assigned, cursor, anchor);
                    active = Some(index);
                    cursor = absorb_forward(&mut drafts, index, classes, &mut assigned, anchor + 1);
                    continue;
                }
                let (draft, next) = standalone_draft(classes, cursor);
                assigned[cursor..next].fill(true);
                if draft.container() {
                    active = Some(drafts.len());
                }
                drafts.push(draft);
                cursor = next;
            }
        }
    }
    // Defensive: any step still unassigned becomes an unknown intent so that
    // coverage is exact even if a new classification branch slips through.
    for index in 0..count {
        if assigned[index] {
            continue;
        }
        let candidate = &classes[index];
        let mut draft = Draft::new(
            &format!("unknown_{}", candidate.action),
            candidate.actor,
            true,
        );
        draft.add_member(candidate);
        drafts.push(draft);
        assigned[index] = true;
    }
    drafts
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fold::fold;
    use crate::model::{Frame, PlayerRef};
    use serde_json::json;

    // -- synthetic replay building blocks -----------------------------------

    fn card(id: &str, code: &str, name: &str, card_type: &str) -> Value {
        json!({"id": id, "cardCode": code, "name": name, "type": card_type})
    }

    fn card_with(id: &str, code: &str, name: &str, card_type: &str, extra: Value) -> Value {
        let mut value = card(id, code, name, card_type);
        if let Value::Object(extra) = extra {
            for (key, item) in extra {
                value[key] = item;
            }
        }
        value
    }

    fn player(seat: u8, board: Value) -> Value {
        let (id, name, battlefield) = if seat == 0 {
            ("p0", "Alice", "Ornn's Forge")
        } else {
            ("p1", "Bob", "Frozen Fortress")
        };
        json!({
            "id": id,
            "name": name,
            "seat": seat,
            "selectedBattlefield": battlefield,
            "board": board,
        })
    }

    fn state(players: Vec<Value>, log: Vec<Value>) -> State {
        serde_json::from_value(json!({
            "phase": "in_game",
            "turnNumber": 1,
            "players": players,
            "log": log,
        }))
        .expect("synthetic state deserializes")
    }

    fn entry(id: &str, action: &str, text: &str, author: Option<&str>) -> Value {
        let mut value = json!({"id": id, "actionType": action, "text": text});
        if let Some(author) = author {
            value["authorPlayerId"] = json!(author);
        }
        value
    }

    fn frame(action: &str, state: State) -> Frame {
        Frame {
            index: 0,
            action_type: Some(action.to_owned()),
            active_player_id: None,
            actor_player_id: None,
            state,
        }
    }

    fn seeded(frames: Vec<Frame>) -> Replay {
        Replay {
            replay_id: Some("TEST".to_owned()),
            can_switch_perspective: true,
            players: vec![
                PlayerRef {
                    id: "p0".to_owned(),
                    seat: 0,
                },
                PlayerRef {
                    id: "p1".to_owned(),
                    seat: 1,
                },
            ],
            frames,
        }
    }

    fn run(frames: Vec<Frame>) -> (Replay, Folded, Normalization) {
        let replay = seeded(frames);
        let folded = fold(&replay);
        let norm = normalize(&replay, &folded);
        (replay, folded, norm)
    }

    fn causal_frame(action: &str, actor: &str, board: Value, chain: &[&str]) -> Frame {
        let mut state = state(vec![player(0, board), player(1, json!({}))], vec![]);
        state.active_turn_player_id = Some("p0".to_owned());
        state.active_turn_step = Some("main".to_owned());
        state.chain_entries = Some(Value::Array(
            chain.iter().map(|id| json!({"id": id})).collect(),
        ));
        let mut frame = frame(action, state);
        frame.actor_player_id = Some(actor.to_owned());
        frame
    }

    fn causal_last_raw(frames: Vec<Frame>, first_raw: usize) -> Option<usize> {
        let replay = seeded(frames);
        let folded = fold(&replay);
        let first = folded
            .steps
            .iter()
            .position(|step| step.raw_index == first_raw)?;
        let last = causal_end(&replay, &folded.steps, first)?;
        Some(folded.steps[last].raw_index)
    }

    fn chaos_rune(id: &str, exhausted: bool) -> Value {
        card_with(
            id,
            "CHAOS",
            "Chaos Rune",
            "rune",
            json!({"exhausted": exhausted}),
        )
    }

    #[test]
    fn causal_window_closes_an_exact_rune_correction() {
        let board = |a, b| json!({"runeArea": [chaos_rune("a", a), chaos_rune("b", b)]});
        let frames = vec![
            causal_frame("game_start", "p0", board(false, false), &[]),
            causal_frame("end_beginning_phase", "p0", board(false, false), &[]),
            causal_frame("rune_batch", "p0", board(true, false), &[]),
            causal_frame("toggle_exhausted", "p0", board(true, true), &[]),
            causal_frame("rune_batch", "p0", board(true, false), &[]),
            causal_frame("rune_batch", "p0", board(true, true), &[]),
        ];
        assert_eq!(causal_last_raw(frames.clone(), 2), None);
        assert_eq!(causal_last_raw(frames, 3), Some(4));
    }

    #[test]
    fn causal_window_rejects_same_color_substitution_and_cross_actor_correction() {
        let board = |a, b| json!({"runeArea": [chaos_rune("a", a), chaos_rune("b", b)]});
        let start = vec![
            causal_frame("game_start", "p0", board(false, true), &[]),
            causal_frame("end_beginning_phase", "p0", board(false, true), &[]),
            causal_frame("rune_batch", "p0", board(true, true), &[]),
        ];
        let mut different_instance = start.clone();
        different_instance.push(causal_frame("rune_batch", "p0", board(true, false), &[]));
        let mut different_actor = start;
        different_actor.push(causal_frame("rune_batch", "p1", board(false, true), &[]));

        assert_eq!(causal_last_raw(different_instance, 2), None);
        assert_eq!(causal_last_raw(different_actor, 2), None);
    }

    #[test]
    fn causal_window_closes_same_instance_unit_toggle_before_a_turn_end() {
        let board = |first, second| {
            json!({"base": [
                card_with("u1", "TEST-01", "Unit", "unit", json!({"exhausted": first})),
                card_with("u2", "TEST-01", "Unit", "unit", json!({"exhausted": second})),
            ]})
        };
        let frames = vec![
            causal_frame("game_start", "p0", board(true, false), &[]),
            causal_frame("move_card", "p0", board(true, false), &[]),
            causal_frame("toggle_exhausted", "p0", board(false, false), &[]),
        ];
        let mut restored = frames.clone();
        restored.push(causal_frame(
            "toggle_exhausted",
            "p0",
            board(true, false),
            &[],
        ));
        restored.push(causal_frame("end_turn", "p0", board(true, false), &[]));
        let mut different_unit = frames;
        different_unit.push(causal_frame(
            "toggle_exhausted",
            "p0",
            board(false, true),
            &[],
        ));
        different_unit.push(causal_frame(
            "toggle_exhausted",
            "p0",
            board(false, false),
            &[],
        ));
        different_unit.push(causal_frame(
            "toggle_exhausted",
            "p0",
            board(true, false),
            &[],
        ));

        assert_eq!(causal_last_raw(restored, 2), Some(3));
        assert_eq!(causal_last_raw(different_unit, 2), None);
    }

    #[test]
    fn causal_window_collects_split_resolution_without_swallowing_a_turn_end() {
        let spell = card("spell", "TEST-01", "Test Spell", "spell");
        let rune = chaos_rune("a", true);
        let before = json!({"deck": [spell], "runeDeck": [rune]});
        let drawn = json!({"hand": [spell], "runeDeck": [rune]});
        let channeled = json!({"hand": [spell], "runeArea": [rune]});
        let mut turn_end = causal_frame("end_turn", "p0", channeled.clone(), &[]);
        turn_end.state.turn_number = Some(2);
        let frames = vec![
            causal_frame("game_start", "p0", before.clone(), &[]),
            causal_frame("chain_add", "p0", before, &["test", "older"]),
            causal_frame("draw_cards", "p0", drawn, &["test", "older"]),
            causal_frame("rune_batch", "p0", channeled, &["test", "older"]),
            turn_end,
        ];
        assert_eq!(causal_last_raw(frames, 2), Some(3));
    }

    #[test]
    fn causal_window_groups_deck_inspection_hand_and_trash_transfers() {
        let selected = card("keep", "TEST-01", "Keep", "unit");
        let discarded = card("discard", "TEST-02", "Discard", "unit");
        let opening = json!({"deck": [selected, discarded]});
        let drawn = json!({"hand": [selected], "deck": [discarded]});
        let resolved = json!({"hand": [selected], "trash": [discarded]});
        let frames = vec![
            causal_frame("game_start", "p0", opening.clone(), &[]),
            causal_frame("chain_add", "p0", opening, &["inspect"]),
            causal_frame("take_card_from_deck", "p0", drawn, &["inspect"]),
            causal_frame("take_card_from_deck", "p0", resolved.clone(), &["inspect"]),
            causal_frame("chain_resolve", "p0", resolved, &[]),
        ];
        assert_eq!(causal_last_raw(frames, 2), Some(4));
    }

    #[test]
    fn causal_window_closes_at_top_entry_removal_after_manual_recycle_steps() {
        let spell = card("chosen", "TEST-01", "Test Spell", "spell");
        let before = json!({"hand": [spell]});
        let frames = vec![
            causal_frame("game_start", "p0", before.clone(), &[]),
            causal_frame("chain_add", "p0", before, &["test", "older"]),
            causal_frame(
                "move_cards_to_trash_batch",
                "p1",
                json!({"trash": [spell]}),
                &["test", "older"],
            ),
            causal_frame(
                "move_card",
                "p1",
                json!({"banished": [spell]}),
                &["test", "older"],
            ),
            causal_frame(
                "send_to_deck",
                "p1",
                json!({"deck": [spell]}),
                &["test", "older"],
            ),
            causal_frame("chain_resolve", "p0", json!({"deck": [spell]}), &["older"]),
            causal_frame("chain_resolve", "p1", json!({"deck": [spell]}), &[]),
        ];
        assert_eq!(causal_last_raw(frames, 2), Some(5));
    }

    /// Every folded step must be covered exactly once, in ascending order.
    fn assert_coverage(folded: &Folded, norm: &Normalization) {
        let mut seen: Vec<usize> = norm
            .intents
            .iter()
            .flat_map(|intent| intent.frames.iter().copied())
            .collect();
        assert_eq!(
            seen.len(),
            folded.steps.len(),
            "every folded step must be covered exactly once (intents: {:?})",
            norm.intents
                .iter()
                .map(|intent| (intent.kind.clone(), intent.frames.clone()))
                .collect::<Vec<_>>()
        );
        seen.sort_unstable();
        let mut expected: Vec<usize> = folded.steps.iter().map(|step| step.raw_index).collect();
        expected.sort_unstable();
        assert_eq!(
            seen, expected,
            "covered frames must equal folded step frames"
        );
        for intent in &norm.intents {
            assert!(!intent.frames.is_empty());
            assert!(!intent.kind.is_empty());
            assert_eq!(intent.raw_start, intent.frames[0]);
            assert_eq!(intent.raw_end, *intent.frames.last().unwrap());
        }
    }

    fn kinds(norm: &Normalization) -> Vec<&str> {
        norm.intents
            .iter()
            .map(|intent| intent.kind.as_str())
            .collect()
    }

    // -- tests --------------------------------------------------------------

    #[test]
    fn plain_move_groups_with_its_conquest_sequence() {
        let mut frames = Vec::new();
        frames.push(frame(
            "game_start",
            state(
                vec![
                    player(
                        0,
                        json!({"base": [card("u1", "OGN-091", "Pit Crew", "unit")]}),
                    ),
                    player(1, json!({})),
                ],
                vec![],
            ),
        ));
        frames.push(frame(
            "move_card",
            state(
                vec![
                    player(
                        0,
                        json!({"battlefieldA": [card("u1", "OGN-091", "Pit Crew", "unit")]}),
                    ),
                    player(1, json!({})),
                ],
                vec![entry(
                    "l1",
                    "move_card",
                    "Alice moved Pit Crew to Ornn's Forge.",
                    Some("p0"),
                )],
            ),
        ));
        frames.push(frame(
            "battlefield_conquer_pass_focus",
            state(
                vec![
                    player(
                        0,
                        json!({"battlefieldA": [card("u1", "OGN-091", "Pit Crew", "unit")]}),
                    ),
                    player(1, json!({})),
                ],
                vec![
                    entry(
                        "l2",
                        "battlefield_conquer_pass_focus",
                        "Alice passed focus at Ornn's Forge.",
                        Some("p0"),
                    ),
                    entry(
                        "l1",
                        "move_card",
                        "Alice moved Pit Crew to Ornn's Forge.",
                        Some("p0"),
                    ),
                ],
            ),
        ));
        frames.push(frame(
            "battlefield_conquer_pass_response",
            state(
                vec![
                    player(
                        0,
                        json!({"battlefieldA": [card("u1", "OGN-091", "Pit Crew", "unit")]}),
                    ),
                    player(1, json!({})),
                ],
                vec![
                    entry(
                        "l3",
                        "battlefield_conquer_pass_response",
                        "Bob ended showdown responses at Ornn's Forge.",
                        Some("p1"),
                    ),
                    entry(
                        "l2",
                        "battlefield_conquer_pass_focus",
                        "Alice passed focus at Ornn's Forge.",
                        Some("p0"),
                    ),
                    entry(
                        "l1",
                        "move_card",
                        "Alice moved Pit Crew to Ornn's Forge.",
                        Some("p0"),
                    ),
                ],
            ),
        ));
        frames.push(frame(
            "battlefield_conquer_confirm",
            state(
                vec![
                    player(
                        0,
                        json!({"battlefieldA": [card("u1", "OGN-091", "Pit Crew", "unit")], "score": 1}),
                    ),
                    player(1, json!({})),
                ],
                vec![
                    entry(
                        "l4",
                        "battlefield_conquer_confirm",
                        "Alice conquered Ornn's Forge and scored 1.",
                        Some("p0"),
                    ),
                    entry(
                        "l3",
                        "battlefield_conquer_pass_response",
                        "Bob ended showdown responses at Ornn's Forge.",
                        Some("p1"),
                    ),
                    entry(
                        "l2",
                        "battlefield_conquer_pass_focus",
                        "Alice passed focus at Ornn's Forge.",
                        Some("p0"),
                    ),
                    entry("l1", "move_card", "Alice moved Pit Crew to Ornn's Forge.", Some("p0")),
                ],
            ),
        ));
        let (_replay, folded, norm) = run(frames);
        assert_eq!(folded.steps.len(), 4);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["move_units"]);
        let intent = &norm.intents[0];
        assert!(!intent.noise);
        assert_eq!(intent.frames, vec![1, 2, 3, 4]);
        assert_eq!(intent.actor, Some(0));
        assert_eq!(intent.details["battlefield"], "Ornn's Forge");
        assert_eq!(intent.details["from"], "base");
        assert_eq!(intent.details["to"], "battlefieldA");
    }

    #[test]
    fn play_payment_and_chain_bookkeeping_are_grouped() {
        let hand = json!({"hand": [card("g1", "SFD-042", "Brutalizer", "gear")]});
        let board_base = json!({"base": [card("g1", "SFD-042", "Brutalizer", "gear")]});
        let mut frames = Vec::new();
        frames.push(frame(
            "game_start",
            state(vec![player(0, hand), player(1, json!({}))], vec![]),
        ));
        frames.push(frame(
            "payment_batch",
            state(
                vec![
                    player(
                        0,
                        json!({"hand": [card("g1", "SFD-042", "Brutalizer", "gear")]}),
                    ),
                    player(1, json!({})),
                ],
                vec![entry(
                    "l1",
                    "payment_batch",
                    "Alice paid 2E — Exhaust 2.",
                    Some("p0"),
                )],
            ),
        ));
        frames.push(frame(
            "move_card",
            state(
                vec![player(0, board_base.clone()), player(1, json!({}))],
                vec![
                    entry(
                        "l2",
                        "move_card",
                        "Alice played Brutalizer from hand to base.",
                        Some("p0"),
                    ),
                    entry(
                        "l1",
                        "payment_batch",
                        "Alice paid 2E — Exhaust 2.",
                        Some("p0"),
                    ),
                ],
            ),
        ));
        frames.push(frame(
            "chain_set_resolve_vote",
            state(
                vec![player(0, board_base.clone()), player(1, json!({}))],
                vec![
                    entry(
                        "l3",
                        "chain_set_resolve_vote",
                        "Approved Brutalizer.",
                        Some("p0"),
                    ),
                    entry(
                        "l2",
                        "move_card",
                        "Alice played Brutalizer from hand to base.",
                        Some("p0"),
                    ),
                    entry(
                        "l1",
                        "payment_batch",
                        "Alice paid 2E — Exhaust 2.",
                        Some("p0"),
                    ),
                ],
            ),
        ));
        frames.push(frame(
            "chain_resolve",
            state(
                vec![player(0, board_base), player(1, json!({}))],
                vec![
                    entry(
                        "l4",
                        "chain_resolve",
                        "Chain resolved: Brutalizer.",
                        Some("p0"),
                    ),
                    entry(
                        "l3",
                        "chain_set_resolve_vote",
                        "Approved Brutalizer.",
                        Some("p0"),
                    ),
                    entry(
                        "l2",
                        "move_card",
                        "Alice played Brutalizer from hand to base.",
                        Some("p0"),
                    ),
                    entry(
                        "l1",
                        "payment_batch",
                        "Alice paid 2E — Exhaust 2.",
                        Some("p0"),
                    ),
                ],
            ),
        ));
        let (_replay, folded, norm) = run(frames);
        assert_eq!(folded.steps.len(), 4);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["play_gear"]);
        let intent = &norm.intents[0];
        assert_eq!(intent.frames, vec![1, 2, 3, 4]);
        let costs = intent.details["costTexts"]
            .as_array()
            .expect("cost texts recorded")
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>();
        assert!(
            costs.iter().any(|text| text.contains("paid 2E")),
            "{costs:?}"
        );
    }

    #[test]
    fn counter_adjustment_is_noise() {
        let before = json!({"base": [card("u1", "OGN-091", "Pit Crew", "unit")]});
        let after = json!({"base": [card_with(
            "u1",
            "OGN-091",
            "Pit Crew",
            "unit",
            json!({"redCounter": 1}),
        )]});
        let frames = vec![
            frame(
                "game_start",
                state(vec![player(0, before), player(1, json!({}))], vec![]),
            ),
            frame(
                "adjust_card_counter",
                state(vec![player(0, after), player(1, json!({}))], vec![]),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_eq!(folded.steps.len(), 1);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["adjust_counter"]);
        assert!(norm.intents[0].noise);
        assert_eq!(norm.noise_steps, 1);
        assert_eq!(norm.decision_count(), 0);
    }

    #[test]
    fn every_folded_step_is_covered_exactly_once() {
        let mut frames = Vec::new();
        frames.push(frame(
            "game_start",
            state(
                vec![
                    player(
                        0,
                        json!({
                            "hand": [
                                card("u1", "OGN-044", "Clockwork Keeper", "unit"),
                                card("g1", "SFD-042", "Brutalizer", "gear")
                            ]
                        }),
                    ),
                    player(1, json!({})),
                ],
                vec![],
            ),
        ));
        frames.push(frame(
            "select_battlefield",
            state(
                vec![
                    player(
                        0,
                        json!({
                            "hand": [
                                card("u1", "OGN-044", "Clockwork Keeper", "unit"),
                                card("g1", "SFD-042", "Brutalizer", "gear")
                            ]
                        }),
                    ),
                    player(1, json!({})),
                ],
                vec![entry(
                    "l1",
                    "select_battlefield",
                    "Alice locked in a battlefield.",
                    Some("p0"),
                )],
            ),
        ));
        frames.push(frame(
            "move_card",
            state(
                vec![
                    player(
                        0,
                        json!({
                            "hand": [card("g1", "SFD-042", "Brutalizer", "gear")],
                            "base": [card("u1", "OGN-044", "Clockwork Keeper", "unit")]
                        }),
                    ),
                    player(1, json!({})),
                ],
                vec![
                    entry(
                        "l2",
                        "move_card",
                        "Alice played Clockwork Keeper from hand to base.",
                        Some("p0"),
                    ),
                    entry(
                        "l1",
                        "select_battlefield",
                        "Alice locked in a battlefield.",
                        Some("p0"),
                    ),
                ],
            ),
        ));
        frames.push(frame(
            "adjust_card_counter",
            state(
                vec![
                    player(
                        0,
                        json!({
                            "hand": [card("g1", "SFD-042", "Brutalizer", "gear")],
                            "base": [card_with("u1", "OGN-044", "Clockwork Keeper", "unit", json!({"whiteCounter": 1}))]
                        }),
                    ),
                    player(1, json!({})),
                ],
                vec![
                    entry(
                        "l2",
                        "move_card",
                        "Alice played Clockwork Keeper from hand to base.",
                        Some("p0"),
                    ),
                    entry(
                        "l1",
                        "select_battlefield",
                        "Alice locked in a battlefield.",
                        Some("p0"),
                    ),
                ],
            ),
        ));
        frames.push(frame(
            "end_turn",
            state(
                vec![
                    player(
                        0,
                        json!({
                            "hand": [card("g1", "SFD-042", "Brutalizer", "gear")],
                            "base": [card_with("u1", "OGN-044", "Clockwork Keeper", "unit", json!({"whiteCounter": 1}))]
                        }),
                    ),
                    player(1, json!({})),
                ],
                vec![
                    entry("l3", "end_turn", "Alice ended their turn.", Some("p0")),
                    entry(
                        "l2",
                        "move_card",
                        "Alice played Clockwork Keeper from hand to base.",
                        Some("p0"),
                    ),
                    entry(
                        "l1",
                        "select_battlefield",
                        "Alice locked in a battlefield.",
                        Some("p0"),
                    ),
                ],
            ),
        ));
        let (_replay, folded, norm) = run(frames);
        assert_eq!(folded.steps.len(), 4);
        assert_coverage(&folded, &norm);
    }

    #[test]
    fn end_turn_stops_the_previous_play_intent() {
        let frames = vec![
            frame(
                "game_start",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "hand": [
                                    card("u1", "OGN-044", "Clockwork Keeper", "unit"),
                                    card("u2", "VEN-058", "Patched Porobot", "unit")
                                ]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "move_card",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "hand": [card("u2", "VEN-058", "Patched Porobot", "unit")],
                                "base": [card("u1", "OGN-044", "Clockwork Keeper", "unit")]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![entry(
                        "l1",
                        "move_card",
                        "Alice played Clockwork Keeper from hand to base.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "end_turn",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "hand": [card("u2", "VEN-058", "Patched Porobot", "unit")],
                                "base": [card("u1", "OGN-044", "Clockwork Keeper", "unit")]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![
                        entry("l2", "end_turn", "Alice ended their turn.", Some("p0")),
                        entry(
                            "l1",
                            "move_card",
                            "Alice played Clockwork Keeper from hand to base.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
            frame(
                "move_card",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "hand": [],
                                "base": [
                                    card("u1", "OGN-044", "Clockwork Keeper", "unit"),
                                    card("u2", "VEN-058", "Patched Porobot", "unit")
                                ]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![
                        entry(
                            "l3",
                            "move_card",
                            "Alice played Patched Porobot from hand to base.",
                            Some("p0"),
                        ),
                        entry("l2", "end_turn", "Alice ended their turn.", Some("p0")),
                        entry(
                            "l1",
                            "move_card",
                            "Alice played Clockwork Keeper from hand to base.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_eq!(folded.steps.len(), 3);
        assert_coverage(&folded, &norm);
        assert_eq!(
            kinds(&norm),
            vec!["play_unit", "end_turn", "play_unit"],
            "end_turn must be a standalone boundary"
        );
        assert_eq!(norm.intents[0].frames, vec![1]);
        assert_eq!(norm.intents[1].frames, vec![2]);
        assert_eq!(norm.intents[2].frames, vec![3]);
    }

    #[test]
    fn rune_taps_before_a_play_attach_forward() {
        let runes = json!({"runeArea": [
            card("r1", "RAD-R02A", "Calm Rune", "rune"),
            card("r2", "RAD-R02A", "Calm Rune", "rune")
        ]});
        let mut exhausted = vec![card("r1", "RAD-R02A", "Calm Rune", "rune")];
        exhausted[0]["exhausted"] = json!(true);
        exhausted.push(card("r2", "RAD-R02A", "Calm Rune", "rune"));
        let frames = vec![
            frame(
                "game_start",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "runeArea": [
                                    card("r1", "RAD-R02A", "Calm Rune", "rune"),
                                    card("r2", "RAD-R02A", "Calm Rune", "rune")
                                ],
                                "hand": [card("u1", "OGN-091", "Pit Crew", "unit")]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "rune_batch",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "runeArea": exhausted.clone(),
                                "hand": [card("u1", "OGN-091", "Pit Crew", "unit")]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![entry(
                        "l1",
                        "rune_batch",
                        "Alice exhausted 1 Calm rune.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "move_card",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "runeArea": exhausted,
                                "base": [card("u1", "OGN-091", "Pit Crew", "unit")]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![
                        entry(
                            "l2",
                            "move_card",
                            "Alice played Pit Crew from hand to base.",
                            Some("p0"),
                        ),
                        entry(
                            "l1",
                            "rune_batch",
                            "Alice exhausted 1 Calm rune.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["play_unit"]);
        assert_eq!(norm.intents[0].frames, vec![1, 2]);
        let costs = norm.intents[0].details["costTexts"]
            .as_array()
            .expect("cost texts");
        assert!(
            costs
                .iter()
                .filter_map(Value::as_str)
                .any(|text| text.contains("exhausted 1 Calm rune")),
            "{costs:?}"
        );
        let _ = runes;
    }

    #[test]
    fn rune_taps_after_a_play_are_absorbed_by_the_play() {
        let mut tapped = vec![card("r1", "RAD-R02A", "Calm Rune", "rune")];
        tapped[0]["exhausted"] = json!(true);
        let frames = vec![
            frame(
                "game_start",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "runeArea": [card("r1", "RAD-R02A", "Calm Rune", "rune")],
                                "hand": [card("u1", "OGN-091", "Pit Crew", "unit")]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "move_card",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "runeArea": [card("r1", "RAD-R02A", "Calm Rune", "rune")],
                                "base": [card("u1", "OGN-091", "Pit Crew", "unit")]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![entry(
                        "l1",
                        "move_card",
                        "Alice played Pit Crew from hand to base.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "rune_batch",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "runeArea": tapped.clone(),
                                "base": [card("u1", "OGN-091", "Pit Crew", "unit")]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![
                        entry(
                            "l2",
                            "rune_batch",
                            "Alice exhausted 1 Calm rune.",
                            Some("p0"),
                        ),
                        entry(
                            "l1",
                            "move_card",
                            "Alice played Pit Crew from hand to base.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["play_unit"]);
        assert_eq!(norm.intents[0].frames, vec![1, 2]);
    }

    #[test]
    fn standalone_rune_taps_become_a_resource_decision() {
        let mut tapped = vec![card("r1", "RAD-R02A", "Calm Rune", "rune")];
        tapped[0]["exhausted"] = json!(true);
        let frames = vec![
            frame(
                "game_start",
                state(
                    vec![
                        player(
                            0,
                            json!({"runeArea": [card("r1", "RAD-R02A", "Calm Rune", "rune")]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "rune_batch",
                state(
                    vec![player(0, json!({"runeArea": tapped})), player(1, json!({}))],
                    vec![entry(
                        "l1",
                        "rune_batch",
                        "Alice exhausted 1 Calm rune.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "end_turn",
                state(
                    vec![
                        player(
                            0,
                            json!({"runeArea": [card_with("r1", "RAD-R02A", "Calm Rune", "rune", json!({"exhausted": true}))]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![
                        entry("l2", "end_turn", "Alice ended their turn.", Some("p0")),
                        entry(
                            "l1",
                            "rune_batch",
                            "Alice exhausted 1 Calm rune.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["tap_runes", "end_turn"]);
        assert!(
            !norm.intents[0].noise,
            "standalone taps are a resource decision"
        );
        assert_eq!(norm.intents[0].frames, vec![1]);
    }

    #[test]
    fn reorder_only_move_is_noise() {
        let frames = vec![
            frame(
                "game_start",
                state(
                    vec![
                        player(
                            0,
                            json!({"hand": [
                                card("a", "OGN-044", "Clockwork Keeper", "unit"),
                                card("b", "VEN-058", "Patched Porobot", "unit")
                            ]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "move_card",
                state(
                    vec![
                        player(
                            0,
                            json!({"hand": [
                                card("b", "VEN-058", "Patched Porobot", "unit"),
                                card("a", "OGN-044", "Clockwork Keeper", "unit")
                            ]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["manual_move"]);
        assert!(norm.intents[0].noise);
        assert_eq!(norm.intents[0].details["reorderedZones"], json!(["hand"]));
    }

    #[test]
    fn hidden_card_play_groups_set_hidden_with_move() {
        let frames = vec![
            frame(
                "game_start",
                state(
                    vec![
                        player(
                            0,
                            json!({"hand": [card("h1", "VEN-031", "Twilight Shroud", "spell")]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "set_card_hidden",
                state(
                    vec![
                        player(
                            0,
                            json!({"hand": [card_with("h1", "VEN-031", "Twilight Shroud", "spell", json!({"hidden": true}))]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "move_card",
                state(
                    vec![
                        player(
                            0,
                            json!({"battlefieldA": [card_with("h1", "VEN-031", "Twilight Shroud", "spell", json!({"hidden": true}))]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![entry(
                        "l1",
                        "move_card",
                        "Alice put a hidden card to Ornn's Forge.",
                        Some("p0"),
                    )],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["hide_card"]);
        assert!(!norm.intents[0].noise);
        assert_eq!(norm.intents[0].frames, vec![1, 2]);
        assert_eq!(norm.intents[0].details["battlefield"], "Ornn's Forge");
    }

    #[test]
    fn conquer_without_a_move_is_its_own_intent() {
        let frames = vec![
            frame(
                "game_start",
                state(vec![player(0, json!({})), player(1, json!({}))], vec![]),
            ),
            frame(
                "battlefield_conquer_pass_focus",
                state(
                    vec![player(0, json!({})), player(1, json!({}))],
                    vec![entry(
                        "l1",
                        "battlefield_conquer_pass_focus",
                        "Alice passed focus at Ornn's Forge.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "battlefield_conquer_pass_response",
                state(
                    vec![player(0, json!({})), player(1, json!({}))],
                    vec![
                        entry(
                            "l2",
                            "battlefield_conquer_pass_response",
                            "Bob ended showdown responses at Ornn's Forge.",
                            Some("p1"),
                        ),
                        entry(
                            "l1",
                            "battlefield_conquer_pass_focus",
                            "Alice passed focus at Ornn's Forge.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
            frame(
                "battlefield_conquer_confirm",
                state(
                    vec![player(0, json!({"score": 1})), player(1, json!({}))],
                    vec![
                        entry(
                            "l3",
                            "battlefield_conquer_confirm",
                            "Alice conquered Ornn's Forge and scored 1.",
                            Some("p0"),
                        ),
                        entry(
                            "l2",
                            "battlefield_conquer_pass_response",
                            "Bob ended showdown responses at Ornn's Forge.",
                            Some("p1"),
                        ),
                        entry(
                            "l1",
                            "battlefield_conquer_pass_focus",
                            "Alice passed focus at Ornn's Forge.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["battlefield_conquer"]);
        assert_eq!(norm.intents[0].frames, vec![1, 2, 3]);
        assert_eq!(norm.intents[0].details["battlefield"], "Ornn's Forge");
        assert_eq!(norm.intents[0].details["scoreDelta"], 1);
    }

    #[test]
    fn summary_reports_counts_and_decision_frames() {
        let frames = vec![
            frame(
                "game_start",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "hand": [card("u1", "OGN-044", "Clockwork Keeper", "unit")],
                                "base": [card("u2", "VEN-058", "Patched Porobot", "unit")]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "move_card",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "hand": [],
                                "base": [
                                    card("u2", "VEN-058", "Patched Porobot", "unit"),
                                    card("u1", "OGN-044", "Clockwork Keeper", "unit")
                                ]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![entry(
                        "l1",
                        "move_card",
                        "Alice played Clockwork Keeper from hand to base.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "adjust_card_counter",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "hand": [],
                                "base": [
                                    card_with("u2", "VEN-058", "Patched Porobot", "unit", json!({"redCounter": 1})),
                                    card("u1", "OGN-044", "Clockwork Keeper", "unit")
                                ]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![entry(
                        "l1",
                        "move_card",
                        "Alice played Clockwork Keeper from hand to base.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "end_turn",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "hand": [],
                                "base": [
                                    card_with("u2", "VEN-058", "Patched Porobot", "unit", json!({"redCounter": 1})),
                                    card("u1", "OGN-044", "Clockwork Keeper", "unit")
                                ]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![
                        entry("l2", "end_turn", "Alice ended their turn.", Some("p0")),
                        entry(
                            "l1",
                            "move_card",
                            "Alice played Clockwork Keeper from hand to base.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
        ];
        let (replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        let summary = summarize(&replay, &folded, &norm);
        assert_eq!(summary["foldedSteps"], 3);
        assert_eq!(summary["decisions"], 2);
        assert_eq!(summary["noiseIntents"], 1);
        assert_eq!(summary["byKind"]["play_unit"]["intents"], 1);
        assert_eq!(summary["byKind"]["adjust_counter"]["noise"], true);
        assert_eq!(summary["firstDecision"]["raw"], 1);
        assert_eq!(summary["firstDecision"]["kind"], "play_unit");
        assert_eq!(summary["lastDecision"]["raw"], 3);
        assert_eq!(summary["lastDecision"]["kind"], "end_turn");
    }

    #[test]
    fn unknown_action_with_board_change_is_not_noise() {
        let frames = vec![
            frame(
                "game_start",
                state(
                    vec![
                        player(
                            0,
                            json!({"hand": [card("u1", "OGN-044", "Clockwork Keeper", "unit")]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "mystery_action",
                state(
                    vec![
                        player(
                            0,
                            json!({"base": [card("u1", "OGN-044", "Clockwork Keeper", "unit")]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        assert_eq!(kinds(&norm), vec!["unknown_mystery_action"]);
        assert!(!norm.intents[0].noise);
        assert!(
            norm.notes
                .iter()
                .any(|note| note.contains("unclassified actionType \"mystery_action\"")),
            "{:?}",
            norm.notes
        );
    }

    #[test]
    fn decision_intents_skip_noise_entries() {
        let frames = vec![
            frame(
                "game_start",
                state(
                    vec![
                        player(
                            0,
                            json!({"hand": [card("u1", "OGN-044", "Clockwork Keeper", "unit")]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![],
                ),
            ),
            frame(
                "move_card",
                state(
                    vec![
                        player(
                            0,
                            json!({"base": [card("u1", "OGN-044", "Clockwork Keeper", "unit")]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![entry(
                        "l1",
                        "move_card",
                        "Alice played Clockwork Keeper from hand to base.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "adjust_card_counter",
                state(
                    vec![
                        player(
                            0,
                            json!({"base": [card_with("u1", "OGN-044", "Clockwork Keeper", "unit", json!({"redCounter": 1}))]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![entry(
                        "l1",
                        "move_card",
                        "Alice played Clockwork Keeper from hand to base.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "end_turn",
                state(
                    vec![
                        player(
                            0,
                            json!({"base": [card_with("u1", "OGN-044", "Clockwork Keeper", "unit", json!({"redCounter": 1}))]}),
                        ),
                        player(1, json!({})),
                    ],
                    vec![
                        entry("l2", "end_turn", "Alice ended their turn.", Some("p0")),
                        entry(
                            "l1",
                            "move_card",
                            "Alice played Clockwork Keeper from hand to base.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        let decisions: Vec<(&str, Option<u8>)> = norm
            .decision_intents()
            .map(|intent| (intent.kind.as_str(), intent.actor))
            .collect();
        assert_eq!(
            decisions,
            vec![("play_unit", Some(0)), ("end_turn", Some(0))]
        );
        assert_eq!(norm.noise_intents().count(), 1);
    }

    #[test]
    fn rewind_folded_frames_are_normalized_without_the_discarded_steps() {
        let base_board = json!({"hand": [card("u1", "OGN-044", "Clockwork Keeper", "unit")]});
        let moved_board = json!({"base": [card("u1", "OGN-044", "Clockwork Keeper", "unit")]});
        let frames = vec![
            frame(
                "game_start",
                state(vec![player(0, base_board), player(1, json!({}))], vec![]),
            ),
            frame(
                "move_card",
                state(
                    vec![player(0, moved_board.clone()), player(1, json!({}))],
                    vec![entry(
                        "l1",
                        "move_card",
                        "Alice played Clockwork Keeper from hand to base.",
                        Some("p0"),
                    )],
                ),
            ),
            frame(
                "move_card",
                state(
                    vec![
                        player(
                            0,
                            json!({
                                "base": [
                                    card("u1", "OGN-044", "Clockwork Keeper", "unit"),
                                    card("u2", "VEN-058", "Patched Porobot", "unit")
                                ]
                            }),
                        ),
                        player(1, json!({})),
                    ],
                    vec![
                        entry(
                            "l2",
                            "move_card",
                            "Alice played Patched Porobot from hand to base.",
                            Some("p0"),
                        ),
                        entry(
                            "l1",
                            "move_card",
                            "Alice played Clockwork Keeper from hand to base.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
            frame(
                "rewind_last_action",
                state(
                    vec![player(0, moved_board), player(1, json!({}))],
                    vec![
                        entry(
                            "rw",
                            "rewind_last_action",
                            "Alice rewound to before their last action.",
                            Some("p0"),
                        ),
                        entry(
                            "l1",
                            "move_card",
                            "Alice played Clockwork Keeper from hand to base.",
                            Some("p0"),
                        ),
                    ],
                ),
            ),
        ];
        let (_replay, folded, norm) = run(frames);
        assert_eq!(folded.steps.len(), 1, "rewind must discard the second move");
        assert_coverage(&folded, &norm);
        assert_eq!(norm.intents.len(), 1);
        assert_eq!(norm.intents[0].kind, "play_unit");
        assert_eq!(norm.intents[0].frames, vec![1]);
    }

    #[test]
    fn empty_folded_history_is_graceful() {
        let replay = seeded(Vec::new());
        let folded = fold(&replay);
        let norm = normalize(&replay, &folded);
        assert!(norm.intents.is_empty());
        assert_eq!(norm.covered_steps(), 0);
        assert_eq!(norm.decision_count(), 0);
        assert!(!norm.notes.is_empty(), "empty history should be noted");
    }

    #[test]
    fn setup_choreography_becomes_individual_decisions() {
        let players = || vec![player(0, json!({})), player(1, json!({}))];
        let mut frames = Vec::new();
        frames.push(frame("game_start", state(players(), vec![])));
        frames.push(frame(
            "select_battlefield",
            state(
                players(),
                vec![entry(
                    "l1",
                    "select_battlefield",
                    "Alice locked in a battlefield.",
                    Some("p0"),
                )],
            ),
        ));
        frames.push(frame(
            "roll_initiative",
            state(
                players(),
                vec![
                    entry(
                        "l2",
                        "roll_initiative",
                        "Both battlefields are locked. Roll a d20 to decide first player.",
                        None,
                    ),
                    entry(
                        "l1",
                        "select_battlefield",
                        "Alice locked in a battlefield.",
                        Some("p0"),
                    ),
                ],
            ),
        ));
        let mut chooser_state = state(
            players(),
            vec![
                entry(
                    "l3",
                    "choose_first_player",
                    "Bob chose Bob to take the first turn.",
                    Some("p1"),
                ),
                entry(
                    "l2",
                    "roll_initiative",
                    "Both battlefields are locked. Roll a d20 to decide first player.",
                    None,
                ),
                entry(
                    "l1",
                    "select_battlefield",
                    "Alice locked in a battlefield.",
                    Some("p0"),
                ),
            ],
        );
        chooser_state.first_player_id = Some("p1".to_owned());
        chooser_state.first_player_chooser_id = Some("p1".to_owned());
        frames.push(frame("choose_first_player", chooser_state.clone()));
        let mut mulligan_state = state(
            players(),
            vec![
                entry(
                    "l4",
                    "submit_mulligan",
                    "Bob finalized mulligan (1 recycled, 1 redrawn).",
                    Some("p1"),
                ),
                entry(
                    "l3",
                    "choose_first_player",
                    "Bob chose Bob to take the first turn.",
                    Some("p1"),
                ),
                entry(
                    "l2",
                    "roll_initiative",
                    "Both battlefields are locked. Roll a d20 to decide first player.",
                    None,
                ),
                entry(
                    "l1",
                    "select_battlefield",
                    "Alice locked in a battlefield.",
                    Some("p0"),
                ),
            ],
        );
        mulligan_state.first_player_id = Some("p1".to_owned());
        mulligan_state.first_player_chooser_id = Some("p1".to_owned());
        frames.push(frame("submit_mulligan", mulligan_state));
        let mut beginning_state = state(
            players(),
            vec![
                entry(
                    "l5",
                    "end_beginning_phase",
                    "Bob ended beginning phase.",
                    Some("p1"),
                ),
                entry(
                    "l4",
                    "submit_mulligan",
                    "Bob finalized mulligan (1 recycled, 1 redrawn).",
                    Some("p1"),
                ),
                entry(
                    "l3",
                    "choose_first_player",
                    "Bob chose Bob to take the first turn.",
                    Some("p1"),
                ),
                entry(
                    "l2",
                    "roll_initiative",
                    "Both battlefields are locked. Roll a d20 to decide first player.",
                    None,
                ),
                entry(
                    "l1",
                    "select_battlefield",
                    "Alice locked in a battlefield.",
                    Some("p0"),
                ),
            ],
        );
        beginning_state.first_player_id = Some("p1".to_owned());
        beginning_state.first_player_chooser_id = Some("p1".to_owned());
        frames.push(frame("end_beginning_phase", beginning_state));
        let (_replay, folded, norm) = run(frames);
        assert_coverage(&folded, &norm);
        assert_eq!(
            kinds(&norm),
            vec![
                "select_battlefield",
                "roll_initiative",
                "choose_first_player",
                "mulligan",
                "end_beginning_phase",
            ]
        );
        assert_eq!(norm.intents[0].details["battlefield"], "Ornn's Forge");
        assert_eq!(norm.intents[2].details["firstPlayer"], 1);
        assert_eq!(norm.intents[3].details["recycled"], 1);
        assert_eq!(norm.intents[3].details["redrawn"], 1);
    }

    fn corpus() -> std::path::PathBuf {
        std::env::var_os("RIFTATLAS_REPLAYS")
            .expect("set RIFTATLAS_REPLAYS")
            .into()
    }

    #[test]
    #[ignore = "requires RIFTATLAS_REPLAYS"]
    fn real_causal_windows_smoke() {
        let directory = corpus();
        for (game, first_raw, last_raw) in [
            ("6BGB8ZYFRYRU", 13, 14),
            ("6UPF9XYBPZ8A", 25, 26),
            ("F77XMT7387YU", 17, 20),
            ("NCW6TX364YGN", 24, 27),
            ("QJS5PFB2XUJ3", 27, 30),
            ("TT8HG3HWEFKX", 29, 30),
        ] {
            let path = directory.join(format!("{game}.replay.json"));
            let (replay, _) =
                crate::recon::decode_replay_file(&path).expect("decode RiftAtlas replay");
            let folded = fold(&replay);
            let first = folded
                .steps
                .iter()
                .position(|step| step.raw_index == first_raw)
                .expect("first raw frame must survive rewind folding");
            let last = causal_end(&replay, &folded.steps, first);
            assert_eq!(
                last.map(|index| folded.steps[index].raw_index),
                Some(last_raw),
                "{game}"
            );
        }
    }

    #[test]
    #[ignore = "requires RIFTATLAS_REPLAYS"]
    fn real_game_zy_summary_prints_counts() {
        let path = corpus().join("ZYSVS7BZCLLF.replay.json");
        let (replay, _document) =
            crate::recon::decode_replay_file(&path).expect("decode RiftAtlas replay");
        let folded = fold(&replay);
        let norm = normalize(&replay, &folded);
        let summary = summarize(&replay, &folded, &norm);
        for intent in &norm.intents {
            println!(
                "{:>4}-{:<4} {:<22} actor={:<4} frames={:?} {}",
                intent.raw_start,
                intent.raw_end,
                intent.kind,
                intent
                    .actor
                    .map(|seat| seat.to_string())
                    .unwrap_or_else(|| "-".to_owned()),
                intent.frames,
                if intent.noise { "noise" } else { "decision" },
            );
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&summary).expect("summary json")
        );
        assert_coverage(&folded, &norm);
        assert_eq!(norm.covered_steps(), folded.steps.len());
        assert!(
            norm.intents.iter().any(|intent| intent.kind == "play_unit"),
            "expected at least one play_unit intent"
        );
        assert!(
            norm.intents
                .iter()
                .any(|intent| intent.kind == "battlefield_conquer"),
            "expected at least one conquest"
        );
    }

    /// Read-only corpus smoke test: every replay under the default corpus
    /// directory must normalize with exact step coverage and without panicking.
    #[test]
    #[ignore = "requires RIFTATLAS_REPLAYS"]
    fn real_corpus_coverage_smoke() {
        let directory = corpus();
        let mut files: Vec<_> = std::fs::read_dir(directory)
            .expect("read replay corpus")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.ends_with(".replay.json"))
            })
            .collect();
        files.sort();
        let mut games = 0usize;
        let mut checkable = 0usize;
        let mut failures: Vec<String> = Vec::new();
        let mut kind_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut unknown_actions: BTreeMap<String, usize> = BTreeMap::new();
        let mut total_steps = 0usize;
        let mut total_intents = 0usize;
        let mut total_decisions = 0usize;
        let mut total_noise_steps = 0usize;
        for file in &files {
            games += 1;
            let (replay, _document) = match crate::recon::decode_replay_file(file) {
                Ok(decoded) => decoded,
                Err(error) => {
                    failures.push(format!("{} decode: {error}", file.display()));
                    continue;
                }
            };
            let folded = fold(&replay);
            let norm = normalize(&replay, &folded);
            let covered = norm.covered_steps();
            if covered != folded.steps.len() {
                failures.push(format!(
                    "{}: covered {covered} of {} folded steps",
                    file.display(),
                    folded.steps.len()
                ));
                continue;
            }
            let mut seen: Vec<usize> = norm
                .intents
                .iter()
                .flat_map(|intent| intent.frames.iter().copied())
                .collect();
            seen.sort_unstable();
            let mut expected: Vec<usize> = folded.steps.iter().map(|step| step.raw_index).collect();
            expected.sort_unstable();
            if seen != expected {
                failures.push(format!(
                    "{}: frames are not an exact permutation of folded steps",
                    file.display()
                ));
                continue;
            }
            checkable += 1;
            total_steps += folded.steps.len();
            total_intents += norm.intents.len();
            total_decisions += norm.decisions;
            total_noise_steps += norm.noise_steps;
            for intent in &norm.intents {
                *kind_counts.entry(intent.kind.clone()).or_insert(0) += 1;
                if intent.kind.starts_with("unknown_") {
                    *unknown_actions.entry(intent.kind.clone()).or_insert(0) += 1;
                }
            }
        }
        println!(
            "corpus: {games} files, {checkable} normalized, {total_steps} folded steps, \
             {total_intents} intents, {total_decisions} decisions, {total_noise_steps} noise steps"
        );
        println!(
            "kinds: {}",
            serde_json::to_string(&kind_counts).expect("kinds")
        );
        println!(
            "unknown: {}",
            serde_json::to_string(&unknown_actions).expect("unknown")
        );
        for failure in &failures {
            eprintln!("FAIL {failure}");
        }
        assert!(
            failures.is_empty(),
            "{} corpus normalization failures",
            failures.len()
        );
        assert_eq!(checkable, games, "every corpus replay must normalize");
    }
}
