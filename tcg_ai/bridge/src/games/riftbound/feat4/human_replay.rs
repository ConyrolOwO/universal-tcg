//! Native Rayon-parallel ArenaBar `.kernel_replay.json` -> `feat4` BC encoder.
//!
//! Replays both full-pass and verified-prefix human games through the exact
//! `RiftboundSession` + `encode_opening` / `encode_request` + `PublicHistory`
//! pipeline used by `Feat4EnvPool`, projecting policy masks with
//! `fold_equivalent_runes` and `suppress_basic_runes` so Stage 1 human BC
//! matches Stage 2 RL (`payment_version=2`) with zero feature or grammar skew.

use std::{collections::BTreeMap, fs, path::Path, sync::Arc};

use rayon::prelude::*;
use serde::Deserialize;
use serde_json::Value;
use tcg_core::{
    SeatId,
    deck_validator::LegalityPolicy,
    random::{RngError, RngSource},
};
use tcg_pack::{DeckEntry, DeckMeta, DeckSpec};
use tcg_riftbound::{
    duel::{Duel, DuelRules, PriorityPrompt, RiftboundSession, SessionPhase, SessionProgress},
    resources::PaymentVersion,
    setup::{OpeningProgress, PreparedOpening},
};

use super::{
    Decklist, PublicHistory, Symbol, encode_request, world::opening::encode_opening_with_inventory,
};
use crate::{
    common::{features::UniversalWorldIr, schema::BridgeAction},
    riftbound::{
        adapter::{is_rune_action, rune_representatives},
        pack_store::{LoadedDeck, LoadedPack},
    },
};

const HAND: usize = 4;
const MAIN: usize = 39;
const RUNES: usize = 12;

#[derive(Clone, Debug)]
struct TapeRng {
    words: Arc<[u64]>,
    cursor: usize,
}

impl RngSource for TapeRng {
    fn next_u64(&mut self) -> Result<u64, RngError> {
        let word = *self.words.get(self.cursor).ok_or(RngError::TapeExhausted {
            cursor: self.cursor,
        })?;
        self.cursor += 1;
        Ok(word)
    }
}

#[derive(Deserialize)]
struct ReplayFile {
    winner_seat: u8,
    #[serde(default)]
    banlist_waived: bool,
    opening: PlanJson,
    decisions: Vec<DecisionJson>,
    verification: VerificationJson,
}

#[derive(Deserialize)]
struct VerificationJson {
    reached_terminal: bool,
}

#[derive(Deserialize)]
struct PlanJson {
    first: u8,
    fields: [String; 2],
    mulligans: [Vec<usize>; 2],
    #[serde(default)]
    recycle_words: Vec<u64>,
    seats: [SeatJson; 2],
}

#[derive(Deserialize)]
struct SeatJson {
    legend: String,
    chosen_champion: String,
    #[serde(default)]
    extra_legends: Vec<String>,
    battlefields: Vec<String>,
    main: Vec<String>,
    runes: Vec<String>,
    #[serde(default)]
    sideboard: Vec<String>,
    #[serde(default)]
    reverse_pair: bool,
}

#[derive(Deserialize)]
struct DecisionJson {
    seat: u8,
    action: Value,
    #[serde(default)]
    bridge_action: Option<Value>,
}

/// Options controlling policy-aligned human replay encoding.
#[derive(Clone, Copy, Debug)]
pub struct HumanReplayOptions {
    pub known_to_viewer: bool,
    pub fold_equivalent_runes: bool,
    pub suppress_basic_runes: bool,
    pub allow_banned: bool,
    pub skip_forced: bool,
}

/// Aggregate counters returned alongside encoded frames.
#[derive(Default, Debug, Clone)]
pub struct HumanReplayStats {
    pub games_ok: usize,
    pub games_full: usize,
    pub games_prefix: usize,
    pub games_err: usize,
    pub emitted_frames: usize,
    pub v2_rewound_frames: usize,
    pub skipped_v2_unmatched: usize,
    pub skipped_basic_rune: usize,
    pub skipped_bridge_decline: usize,
    pub skipped_forced: usize,
    pub sample_errors: Vec<String>,
}

/// Contiguous `feat4` batch encoded from a list of human replays.
pub struct HumanReplayBatch {
    pub worlds: Vec<UniversalWorldIr>,
    pub paths: Vec<Vec<Symbol>>,
    pub masks: Vec<Vec<Symbol>>,
    pub outcomes: Vec<f32>,
    pub value_valid: Vec<bool>,
    pub actors: Vec<u8>,
    pub game_ids: Vec<u64>,
    pub is_forced: Vec<bool>,
    pub stats: HumanReplayStats,
}

struct EncodedGame {
    worlds: Vec<UniversalWorldIr>,
    paths: Vec<Vec<Symbol>>,
    masks: Vec<Vec<Symbol>>,
    outcomes: Vec<f32>,
    value_valid: Vec<bool>,
    actors: Vec<u8>,
    game_ids: Vec<u64>,
    is_forced: Vec<bool>,
    is_full: bool,
    v2_rewound_frames: usize,
    skipped_v2_unmatched: usize,
    skipped_basic_rune: usize,
    skipped_bridge_decline: usize,
    skipped_forced: usize,
}

impl SeatJson {
    fn to_deck_spec(&self, index: usize) -> DeckSpec {
        let mut sections = BTreeMap::new();
        for (section, values) in [
            ("legend", std::slice::from_ref(&self.legend)),
            (
                "chosen_champion",
                std::slice::from_ref(&self.chosen_champion),
            ),
            ("battlefields", self.battlefields.as_slice()),
            ("main", self.main.as_slice()),
            ("runes", self.runes.as_slice()),
            ("sideboard", self.sideboard.as_slice()),
            ("extra_legends", self.extra_legends.as_slice()),
        ] {
            if !values.is_empty() {
                sections.insert(
                    section.into(),
                    values
                        .iter()
                        .map(|id| DeckEntry {
                            card_id: id.clone(),
                            count: 1,
                            preferred_printing_id: None,
                        })
                        .collect(),
                );
            }
        }
        DeckSpec {
            game_id: "riftbound".into(),
            name: format!("seat_{index}"),
            target_format: Some("standard".into()),
            sections,
            metadata: DeckMeta {
                origin_kind: "arenabar".into(),
                ..Default::default()
            },
        }
    }

    fn to_loaded_deck(&self, index: usize, pack: &LoadedPack) -> Result<LoadedDeck, String> {
        let spec = self.to_deck_spec(index);
        let count_sections =
            |sections: &[&str]| -> Result<BTreeMap<tcg_core::CardDefId, u16>, String> {
                let mut counts = BTreeMap::new();
                for &section in sections {
                    for entry in spec.sections.get(section).into_iter().flatten() {
                        let &def = pack.id_to_def.get(&entry.card_id).ok_or_else(|| {
                            format!("unknown card {} in section {section}", entry.card_id)
                        })?;
                        *counts.entry(def).or_insert(0) += u16::from(entry.count);
                    }
                }
                Ok(counts)
            };
        Ok(LoadedDeck {
            main_counts: count_sections(&["main", "chosen_champion"])?,
            rune_counts: count_sections(&["runes"])?,
            battlefield_counts: count_sections(&["battlefields"])?,
            deck_id: format!("seat_{index}"),
            spec,
        })
    }
}

type OpeningTape = (SeatId, Vec<u64>, [Vec<u16>; 2]);

impl PlanJson {
    fn build_tape(&self) -> Result<OpeningTape, String> {
        let first = usize::from(self.first);
        let first_seat = SeatId::new(self.first).ok_or("invalid first seat")?;
        let mut words = vec![u64::MAX; 2 * ((MAIN - 1) + (RUNES - 1))];
        for (i, seat) in self.seats.iter().enumerate() {
            if seat.main.len() != MAIN
                || seat.runes.len() != RUNES
                || seat.battlefields.len() != 3
                || seat.sideboard.len() > 10
                || seat.extra_legends.len() > 3
            {
                return Err("invalid deck section size".into());
            }
            let field = seat
                .battlefields
                .iter()
                .position(|x| x == &self.fields[i])
                .ok_or("unavailable battlefield")?;
            words.push([u64::MAX / 6, u64::MAX / 2, u64::MAX / 6 * 5][field]);
        }
        let mut mulligans = [vec![], vec![]];
        for (slot, i) in [first, 1 - first].into_iter().enumerate() {
            let selected = &self.mulligans[i];
            if selected.len() > 2
                || !selected.iter().all(|&p| p < HAND)
                || !selected.windows(2).all(|w| w[0] < w[1])
            {
                return Err("invalid mulligan positions".into());
            }
            if selected.len() == 2 {
                words.push(if self.seats[i].reverse_pair {
                    u64::MAX
                } else {
                    0
                });
            } else if self.seats[i].reverse_pair {
                return Err("unexpected pair flip".into());
            }
            mulligans[slot] = selected.iter().map(|&pos| pos as u16).collect();
        }
        words.extend_from_slice(&self.recycle_words);
        Ok((first_seat, words, mulligans))
    }
}

fn decode_action(val: &Value) -> Result<BridgeAction, String> {
    let kind = val
        .get(0)
        .and_then(Value::as_str)
        .ok_or("invalid action tag")?;
    let payload = val.get(1).ok_or("missing action payload")?;
    match kind {
        "option" => {
            let n: u16 = serde_json::from_value(payload.clone()).map_err(|e| e.to_string())?;
            Ok(BridgeAction::Option(n))
        }
        "amount" => {
            let n: u32 = serde_json::from_value(payload.clone()).map_err(|e| e.to_string())?;
            Ok(BridgeAction::Amount(n))
        }
        "set" => {
            let v: Vec<u16> = serde_json::from_value(payload.clone()).map_err(|e| e.to_string())?;
            Ok(BridgeAction::Set(v))
        }
        "ordered" => {
            let v: Vec<u16> = serde_json::from_value(payload.clone()).map_err(|e| e.to_string())?;
            Ok(BridgeAction::Ordered(v))
        }
        other => Err(format!("unsupported action kind {other}")),
    }
}

type CandidateIdentity = (
    u16,
    Option<tcg_core::EntityRef>,
    Option<tcg_core::EntityRef>,
    u16,
    u16,
);

fn candidate_identity<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    actor: SeatId,
    c: &tcg_core::observation::CandidateAction,
) -> CandidateIdentity {
    let duel = session.duel();
    let subj = c.subject.and_then(|h| duel.visible_choice_entity(actor, h));
    let tgt = c.target.and_then(|h| duel.visible_choice_entity(actor, h));
    (c.kind, subj, tgt, c.aux, c.flags)
}

fn find_matching_candidate<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    actor: SeatId,
    target_id: CandidateIdentity,
) -> Option<u16> {
    let view = session.observe(actor)?;
    let cs = view.candidates()?;
    for (j, cand) in cs.iter().enumerate() {
        if candidate_identity(session, actor, cand) == target_id {
            return u16::try_from(j).ok();
        }
    }
    None
}

fn encode_one_replay(
    pack: &'static LoadedPack,
    auto_rules: Option<&Arc<DuelRules<'static>>>,
    path: &Path,
    game_id: u64,
    opts: HumanReplayOptions,
) -> Result<EncodedGame, String> {
    let raw_bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let replay: ReplayFile =
        serde_json::from_slice(&raw_bytes).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if replay.decisions.len() < 2 {
        return Err("replay has fewer than 2 decisions".into());
    }
    if replay.banlist_waived && !opts.allow_banned {
        return Err("replay requires allow_banned".into());
    }
    let decks = [
        replay.opening.seats[0].to_loaded_deck(0, pack)?,
        replay.opening.seats[1].to_loaded_deck(1, pack)?,
    ];
    let (first_seat, words, _mulligans) = replay.opening.build_tape()?;
    let policy = if replay.banlist_waived {
        LegalityPolicy::AllowBanned
    } else {
        LegalityPolicy::Standard
    };
    let prepared =
        PreparedOpening::new_with_policy(&pack.view, [&decks[0].spec, &decks[1].spec], policy)
            .map_err(|e| format!("opening prepare: {e}"))?;
    let mut opening = prepared
        .start(
            Some(first_seat),
            TapeRng {
                words: words.into(),
                cursor: 0,
            },
        )
        .map_err(|e| format!("opening start: {e}"))?;

    let is_full = replay.verification.reached_terminal;
    let outcome_for = |seat: u8| -> f32 {
        if !is_full {
            0.5
        } else if replay.winner_seat == seat {
            1.0
        } else {
            0.0
        }
    };
    let opp_for = |actor: SeatId| -> Decklist<'_> {
        if opts.known_to_viewer {
            Decklist::KnownToViewer(&decks[usize::from(1 - actor.index())])
        } else {
            Decklist::UnknownToViewer
        }
    };

    let cap = replay.decisions.len();
    let mut out = EncodedGame {
        worlds: Vec::with_capacity(cap),
        paths: Vec::with_capacity(cap),
        masks: Vec::with_capacity(cap * 3),
        outcomes: Vec::with_capacity(cap),
        value_valid: Vec::with_capacity(cap),
        actors: Vec::with_capacity(cap),
        game_ids: Vec::with_capacity(cap),
        is_forced: Vec::with_capacity(cap),
        is_full,
        v2_rewound_frames: 0,
        skipped_v2_unmatched: 0,
        skipped_basic_rune: 0,
        skipped_bridge_decline: 0,
        skipped_forced: 0,
    };

    // 1. Opening mulligan decisions (decisions[0..2]).
    for dec in &replay.decisions[..2] {
        let OpeningProgress::Mulligan { actor, .. } = opening.advance() else {
            return Err("expected mulligan progress".into());
        };
        if actor.index() != dec.seat {
            return Err(format!(
                "mulligan seat mismatch: expected {}, got {}",
                dec.seat,
                actor.index()
            ));
        }
        let codec = encode_opening_with_inventory(&opening, pack, opp_for(actor), None)?;
        let BridgeAction::Set(chosen) = decode_action(&dec.action)? else {
            return Err("expected set action for mulligan".into());
        };
        let path_syms = codec
            .encode(&chosen)
            .ok_or("failed to encode mulligan action")?;
        let mut sym_masks = Vec::with_capacity(path_syms.len());
        let mut forced = true;
        for t in 0..path_syms.len() {
            let m = codec.mask(&path_syms[..t]);
            if !m.contains(&path_syms[t]) {
                return Err("mulligan symbol not in prefix mask".into());
            }
            if m.len() > 1 {
                forced = false;
            }
            sym_masks.push(m);
        }
        codec.submit(&mut opening, &path_syms)?;
        if !opts.skip_forced || !forced {
            out.worlds.push(codec.world);
            out.paths.push(path_syms);
            out.masks.extend(sym_masks);
            out.outcomes.push(outcome_for(actor.index()));
            out.value_valid.push(is_full);
            out.actors.push(actor.index());
            out.game_ids.push(game_id);
            out.is_forced.push(forced);
        } else {
            out.skipped_forced += 1;
        }
    }

    // 2. Main duel loop (decisions[2..]).
    let entry = opening
        .into_beginning()
        .ok_or("opening did not transition to beginning")?;
    let game_rules = DuelRules::prepare_with_payment(
        &pack.view,
        pack.default_rules.zones(),
        PaymentVersion::Legacy,
    )
    .map_err(|e| format!("prepare legacy rules: {e}"))?;
    let duel = Duel::from_prepared(&pack.view, entry, game_rules)
        .map_err(|e| format!("duel from_prepared: {e}"))?;
    let mut session = RiftboundSession::new(duel);
    session
        .enable_explicit_deflect()
        .map_err(|e| format!("enable_explicit_deflect: {e}"))?;
    let mut progress = session
        .advance()
        .map_err(|e| format!("initial advance: {e}"))?;
    let mut history = PublicHistory::from_opening();
    // Snapshot of the pre-tap Priority(Choice) state before a burst of manual basic-rune
    // actions (0x100/0x101) so the subsequent Play/Activate/etc. can be emitted directly in
    // native PaymentVersion::Auto space (floating_energy=0, runes ready, full auto-pay mask).
    let mut pending_v2: Option<(SeatId, RiftboundSession<'static, TapeRng>, PublicHistory)> = None;

    for (step_offset, dec) in replay.decisions[2..].iter().enumerate() {
        let SessionProgress::Choice(req) = progress else {
            return Err(format!(
                "unexpected non-choice progress at main step {step_offset}"
            ));
        };
        if req.actor.index() != dec.seat {
            return Err(format!(
                "seat mismatch at main step {step_offset}: expected {}, got {}",
                dec.seat,
                req.actor.index()
            ));
        }
        let action = decode_action(&dec.action)?;
        let raw_codec = encode_request(
            &session,
            req,
            pack,
            Some(first_seat),
            opp_for(req.actor),
            history.for_viewer(req.actor),
        )
        .map_err(|e| format!("step {step_offset} encode_request: {e}"))?;
        let raw_path = raw_codec
            .encode(&action)
            .ok_or_else(|| format!("step {step_offset} raw_codec.encode failed for {action:?}"))?;

        let is_priority_choice = matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        );
        if !is_priority_choice {
            pending_v2 = None;
        }

        if dec.bridge_action.is_some() {
            pending_v2 = None;
            out.skipped_bridge_decline += 1;
        } else {
            let mut is_priority_basic_rune = false;
            let mut is_deflect_rune = false;
            if opts.suppress_basic_runes
                && let BridgeAction::Option(idx) = action
                && let Some(view) = session.observe(req.actor)
                && let Some(cs) = view.candidates()
                && let Some(c) = cs.get(usize::from(idx))
            {
                if is_priority_choice && matches!(c.kind, 0x100 | 0x101) {
                    is_priority_basic_rune = true;
                } else if matches!(
                    req.phase,
                    SessionPhase::Priority(
                        PriorityPrompt::TriggerTarget(_) | PriorityPrompt::TriggerZone(_)
                    )
                ) && matches!(c.kind, 0x2d8 | 0x2d9)
                {
                    is_deflect_rune = true;
                }
            }

            if is_priority_basic_rune {
                if pending_v2
                    .as_ref()
                    .is_none_or(|(saved_actor, _, _)| *saved_actor != req.actor)
                {
                    pending_v2 = Some((req.actor, session.clone(), history.clone()));
                }
                out.skipped_basic_rune += 1;
            } else if is_deflect_rune {
                out.skipped_basic_rune += 1;
            } else if is_priority_choice
                && let Some(v2_rules) = auto_rules
                && let BridgeAction::Option(leg_idx) = action
            {
                let rewound = pending_v2
                    .take()
                    .filter(|(saved_actor, _, _)| *saved_actor == req.actor);
                let is_rewound = rewound.is_some();
                let (base_session, base_hist) = match rewound {
                    Some((_, s, h)) => (s, h),
                    None => (session.clone(), history.clone()),
                };
                let chosen_id = session
                    .observe(req.actor)
                    .and_then(|v| {
                        v.candidates()
                            .and_then(|cs| cs.get(usize::from(leg_idx)))
                            .copied()
                    })
                    .map(|c| candidate_identity(&session, req.actor, &c));
                let reprojected = base_session
                    .reproject_priority_with_rules(Arc::clone(v2_rules))
                    .map_err(|e| format!("step {step_offset} reproject_v2: {e}"))?;
                if let (Some(cid), Some((v2_session, v2_req))) = (chosen_id, reprojected)
                    && let Some(v2_idx) = find_matching_candidate(&v2_session, v2_req.actor, cid)
                {
                    let v2_raw = encode_request(
                        &v2_session,
                        v2_req,
                        pack,
                        Some(first_seat),
                        opp_for(v2_req.actor),
                        base_hist.for_viewer(v2_req.actor),
                    )
                    .map_err(|e| format!("step {step_offset} v2 encode_request: {e}"))?;
                    let pol_codec = v2_raw
                        .for_policy(pack, opts.fold_equivalent_runes, true)
                        .map_err(|e| format!("step {step_offset} v2 for_policy: {e}"))?;
                    if let Some(pol_path) = pol_codec.encode(&BridgeAction::Option(v2_idx)) {
                        let mut sym_masks = Vec::with_capacity(pol_path.len());
                        let mut forced = true;
                        for t in 0..pol_path.len() {
                            let m = pol_codec.mask(&pol_path[..t]);
                            if !m.contains(&pol_path[t]) {
                                return Err(format!(
                                    "step {step_offset} v2 symbol {t} not in policy prefix mask"
                                ));
                            }
                            if m.len() > 1 {
                                forced = false;
                            }
                            sym_masks.push(m);
                        }
                        if !opts.skip_forced || !forced {
                            out.worlds.push(pol_codec.world);
                            out.paths.push(pol_path);
                            out.masks.extend(sym_masks);
                            out.outcomes.push(outcome_for(v2_req.actor.index()));
                            out.value_valid.push(is_full);
                            out.actors.push(v2_req.actor.index());
                            out.game_ids.push(game_id);
                            out.is_forced.push(forced);
                            if is_rewound {
                                out.v2_rewound_frames += 1;
                            }
                        } else {
                            out.skipped_forced += 1;
                        }
                    } else {
                        out.skipped_v2_unmatched += 1;
                    }
                } else {
                    out.skipped_v2_unmatched += 1;
                }
            } else {
                let pol_codec = raw_codec
                    .for_policy(pack, opts.fold_equivalent_runes, opts.suppress_basic_runes)
                    .map_err(|e| format!("step {step_offset} for_policy: {e}"))?;
                let pol_path = if let Some(p) = pol_codec.encode(&action) {
                    p
                } else if opts.fold_equivalent_runes
                    && let BridgeAction::Option(idx) = action
                    && let Some(view) = session.observe(req.actor)
                    && let Some(cs) = view.candidates()
                    && let Some(chosen_cand) = cs.get(usize::from(idx))
                    && is_rune_action(chosen_cand)
                {
                    let groups = rune_representatives(&session, pack, &view, req.actor, cs);
                    let chosen_group = chosen_cand.subject.and_then(|h| groups.get(&h)).copied();
                    let mut mapped = None;
                    if let Some(g) = chosen_group {
                        for (j, cand) in cs.iter().enumerate() {
                            if is_rune_action(cand)
                                && cand.subject.and_then(|h| groups.get(&h)).copied() == Some(g)
                                && (cand.kind, cand.target, cand.aux, cand.flags, cand.cost_ref)
                                    == (
                                        chosen_cand.kind,
                                        chosen_cand.target,
                                        chosen_cand.aux,
                                        chosen_cand.flags,
                                        chosen_cand.cost_ref,
                                    )
                                && let Ok(j16) = u16::try_from(j)
                                && let Some(p) = pol_codec.encode(&BridgeAction::Option(j16))
                            {
                                mapped = Some(p);
                                break;
                            }
                        }
                    }
                    mapped.ok_or_else(|| {
                        format!(
                            "step {step_offset} failed canonical folded-rune remap for {action:?}"
                        )
                    })?
                } else {
                    return Err(format!(
                        "step {step_offset} pol_codec.encode failed for {action:?}"
                    ));
                };

                let mut sym_masks = Vec::with_capacity(pol_path.len());
                let mut forced = true;
                for t in 0..pol_path.len() {
                    let m = pol_codec.mask(&pol_path[..t]);
                    if !m.contains(&pol_path[t]) {
                        return Err(format!(
                            "step {step_offset} symbol {t} not in policy prefix mask"
                        ));
                    }
                    if m.len() > 1 {
                        forced = false;
                    }
                    sym_masks.push(m);
                }

                if !opts.skip_forced || !forced {
                    out.worlds.push(pol_codec.world);
                    out.paths.push(pol_path);
                    out.masks.extend(sym_masks);
                    out.outcomes.push(outcome_for(req.actor.index()));
                    out.value_valid.push(is_full);
                    out.actors.push(req.actor.index());
                    out.game_ids.push(game_id);
                    out.is_forced.push(forced);
                } else {
                    out.skipped_forced += 1;
                }
            }
        }

        progress = history
            .step(
                &mut session,
                req,
                pack,
                Some(first_seat),
                opp_for(req.actor),
                &raw_path,
            )
            .map_err(|e| format!("step {step_offset} history.step: {e}"))?;
    }

    Ok(out)
}

/// Encode a batch of ArenaBar `.kernel_replay.json` files in Rayon parallel.
pub fn encode_human_replays(
    pack: &'static LoadedPack,
    replay_paths: &[String],
    base_game_id: u64,
    opts: HumanReplayOptions,
) -> Result<HumanReplayBatch, String> {
    let auto_rules = if opts.suppress_basic_runes {
        Some(
            DuelRules::prepare_with_payment(
                &pack.view,
                pack.default_rules.zones(),
                PaymentVersion::Auto,
            )
            .map_err(|e| format!("prepare auto rules: {e}"))?,
        )
    } else {
        None
    };
    let results: Vec<Result<EncodedGame, String>> = replay_paths
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            encode_one_replay(
                pack,
                auto_rules.as_ref(),
                Path::new(p),
                base_game_id + i as u64,
                opts,
            )
            .map_err(|e| format!("{p}: {e}"))
        })
        .collect();

    let mut stats = HumanReplayStats::default();
    let mut total_frames = 0usize;
    let mut total_masks = 0usize;
    for g in results.iter().flatten() {
        total_frames += g.worlds.len();
        total_masks += g.masks.len();
    }

    let mut worlds = Vec::with_capacity(total_frames);
    let mut paths = Vec::with_capacity(total_frames);
    let mut masks = Vec::with_capacity(total_masks);
    let mut outcomes = Vec::with_capacity(total_frames);
    let mut value_valid = Vec::with_capacity(total_frames);
    let mut actors = Vec::with_capacity(total_frames);
    let mut game_ids = Vec::with_capacity(total_frames);
    let mut is_forced = Vec::with_capacity(total_frames);

    for res in results {
        match res {
            Ok(g) => {
                stats.games_ok += 1;
                if g.is_full {
                    stats.games_full += 1;
                } else {
                    stats.games_prefix += 1;
                }
                stats.emitted_frames += g.worlds.len();
                stats.v2_rewound_frames += g.v2_rewound_frames;
                stats.skipped_v2_unmatched += g.skipped_v2_unmatched;
                stats.skipped_basic_rune += g.skipped_basic_rune;
                stats.skipped_bridge_decline += g.skipped_bridge_decline;
                stats.skipped_forced += g.skipped_forced;
                worlds.extend(g.worlds);
                paths.extend(g.paths);
                masks.extend(g.masks);
                outcomes.extend(g.outcomes);
                value_valid.extend(g.value_valid);
                actors.extend(g.actors);
                game_ids.extend(g.game_ids);
                is_forced.extend(g.is_forced);
            }
            Err(err) => {
                stats.games_err += 1;
                if stats.sample_errors.len() < 32 {
                    stats.sample_errors.push(err);
                }
            }
        }
    }

    Ok(HumanReplayBatch {
        worlds,
        paths,
        masks,
        outcomes,
        value_valid,
        actors,
        game_ids,
        is_forced,
        stats,
    })
}

/// One live native-V2 decision state extracted from a `.kernel_replay.json` for counterfactual eval.
pub struct HumanReplayFork {
    pub session: RiftboundSession<'static, tcg_core::random::Xoshiro256PlusPlus>,
    pub request: tcg_riftbound::duel::SessionRequest,
    pub history: PublicHistory,
    pub first: SeatId,
    pub decks: Arc<[LoadedDeck; 2]>,
    pub decision_idx: usize,
    pub total_decisions: usize,
    pub actor: u8,
    pub human_winner: u8,
    pub turn: u32,
    pub is_priority_choice: bool,
    pub human_path: Vec<Symbol>,
}

/// Replay one `.kernel_replay.json` and collect every non-forced post-mulligan state in native
/// `PaymentVersion::Auto` space so both `a_H` and `a_theta` can be forked and rolled out identically.
pub fn extract_human_replay_v2_forks(
    pack: &'static LoadedPack,
    auto_rules: &Arc<DuelRules<'static>>,
    path: &Path,
    seed: u64,
    known_to_viewer: bool,
    fold_equivalent_runes: bool,
) -> Result<Vec<HumanReplayFork>, String> {
    let raw_bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let replay: ReplayFile =
        serde_json::from_slice(&raw_bytes).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if replay.decisions.len() < 2 {
        return Err("replay has fewer than 2 decisions".into());
    }
    let decks_arr = Arc::new([
        replay.opening.seats[0].to_loaded_deck(0, pack)?,
        replay.opening.seats[1].to_loaded_deck(1, pack)?,
    ]);
    let (first_seat, words, _mulligans) = replay.opening.build_tape()?;
    let policy = if replay.banlist_waived {
        LegalityPolicy::AllowBanned
    } else {
        LegalityPolicy::Standard
    };
    let prepared = PreparedOpening::new_with_policy(
        &pack.view,
        [&decks_arr[0].spec, &decks_arr[1].spec],
        policy,
    )
    .map_err(|e| format!("opening prepare: {e}"))?;
    let mut opening = prepared
        .start(
            Some(first_seat),
            TapeRng {
                words: words.into(),
                cursor: 0,
            },
        )
        .map_err(|e| format!("opening start: {e}"))?;

    let opp_for = |actor: SeatId| -> Decklist<'_> {
        if known_to_viewer {
            Decklist::KnownToViewer(&decks_arr[usize::from(1 - actor.index())])
        } else {
            Decklist::UnknownToViewer
        }
    };

    for dec in &replay.decisions[..2] {
        let OpeningProgress::Mulligan { actor, .. } = opening.advance() else {
            return Err("expected mulligan progress".into());
        };
        let codec = encode_opening_with_inventory(&opening, pack, opp_for(actor), None)?;
        let BridgeAction::Set(chosen) = decode_action(&dec.action)? else {
            return Err("expected set action for mulligan".into());
        };
        let path_syms = codec
            .encode(&chosen)
            .ok_or("failed to encode mulligan action")?;
        codec.submit(&mut opening, &path_syms)?;
    }

    let entry = opening
        .into_beginning()
        .ok_or("opening did not transition to beginning")?;
    let game_rules = DuelRules::prepare_with_payment(
        &pack.view,
        pack.default_rules.zones(),
        PaymentVersion::Legacy,
    )
    .map_err(|e| format!("prepare legacy rules: {e}"))?;
    let duel = Duel::from_prepared(&pack.view, entry, game_rules)
        .map_err(|e| format!("duel from_prepared: {e}"))?;
    let mut session = RiftboundSession::new(duel);
    session
        .enable_explicit_deflect()
        .map_err(|e| format!("enable_explicit_deflect: {e}"))?;
    let mut progress = session
        .advance()
        .map_err(|e| format!("initial advance: {e}"))?;
    let mut history = PublicHistory::from_opening();
    let mut pending_v2: Option<(SeatId, RiftboundSession<'static, TapeRng>, PublicHistory)> = None;

    let total_decisions = replay.decisions.len();
    let mut forks: Vec<HumanReplayFork> = Vec::new();

    for (step_offset, dec) in replay.decisions[2..].iter().enumerate() {
        let SessionProgress::Choice(req) = progress else {
            return Err(format!(
                "unexpected non-choice progress at main step {step_offset}"
            ));
        };
        if req.actor.index() != dec.seat {
            return Err(format!("seat mismatch at main step {step_offset}"));
        }
        let action = decode_action(&dec.action)?;
        let raw_codec = encode_request(
            &session,
            req,
            pack,
            Some(first_seat),
            opp_for(req.actor),
            history.for_viewer(req.actor),
        )
        .map_err(|e| format!("step {step_offset} encode_request: {e}"))?;
        let raw_path = raw_codec
            .encode(&action)
            .ok_or_else(|| format!("step {step_offset} raw_codec.encode failed"))?;

        let is_priority_choice = matches!(
            req.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        );
        if !is_priority_choice {
            pending_v2 = None;
        }

        if dec.bridge_action.is_some() {
            pending_v2 = None;
        } else {
            let mut is_priority_basic_rune = false;
            let mut is_deflect_rune = false;
            if let BridgeAction::Option(idx) = action
                && let Some(view) = session.observe(req.actor)
                && let Some(cs) = view.candidates()
                && let Some(c) = cs.get(usize::from(idx))
            {
                if is_priority_choice && matches!(c.kind, 0x100 | 0x101) {
                    is_priority_basic_rune = true;
                } else if matches!(
                    req.phase,
                    SessionPhase::Priority(
                        PriorityPrompt::TriggerTarget(_) | PriorityPrompt::TriggerZone(_)
                    )
                ) && matches!(c.kind, 0x2d8 | 0x2d9)
                {
                    is_deflect_rune = true;
                }
            }

            if is_priority_basic_rune {
                if pending_v2
                    .as_ref()
                    .is_none_or(|(saved_actor, _, _)| *saved_actor != req.actor)
                {
                    pending_v2 = Some((req.actor, session.clone(), history.clone()));
                }
            } else if !is_deflect_rune {
                let fork_seed = seed ^ ((step_offset as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                if is_priority_choice && let BridgeAction::Option(leg_idx) = action {
                    let rewound = pending_v2
                        .take()
                        .filter(|(saved_actor, _, _)| *saved_actor == req.actor);
                    let (base_session, base_hist) = match rewound {
                        Some((_, s, h)) => (s, h),
                        None => (session.clone(), history.clone()),
                    };
                    let chosen_id = session
                        .observe(req.actor)
                        .and_then(|v| {
                            v.candidates()
                                .and_then(|cs| cs.get(usize::from(leg_idx)))
                                .copied()
                        })
                        .map(|c| candidate_identity(&session, req.actor, &c));
                    if let (Some(cid), Some((v2_session, v2_req))) = (
                        chosen_id,
                        base_session
                            .reproject_priority_with_rules(Arc::clone(auto_rules))
                            .map_err(|e| format!("step {step_offset} reproject_v2: {e}"))?,
                    ) && let Some(v2_idx) =
                        find_matching_candidate(&v2_session, v2_req.actor, cid)
                    {
                        let v2_raw = encode_request(
                            &v2_session,
                            v2_req,
                            pack,
                            Some(first_seat),
                            opp_for(v2_req.actor),
                            base_hist.for_viewer(v2_req.actor),
                        )
                        .map_err(|e| format!("step {step_offset} v2 encode_request: {e}"))?;
                        let pol_codec = v2_raw
                            .for_policy(pack, fold_equivalent_runes, true)
                            .map_err(|e| format!("step {step_offset} v2 for_policy: {e}"))?;
                        if let Some(pol_path) = pol_codec.encode(&BridgeAction::Option(v2_idx)) {
                            let forced = (0..pol_path.len())
                                .all(|t| pol_codec.mask(&pol_path[..t]).len() <= 1);
                            if !forced {
                                let turn = v2_session.duel().turn().turn();
                                let rng =
                                    tcg_core::random::Xoshiro256PlusPlus::from_seed(fork_seed);
                                forks.push(HumanReplayFork {
                                    session: v2_session.with_rng(rng),
                                    request: v2_req,
                                    history: base_hist,
                                    first: first_seat,
                                    decks: Arc::clone(&decks_arr),
                                    decision_idx: step_offset + 2,
                                    total_decisions,
                                    actor: v2_req.actor.index(),
                                    human_winner: replay.winner_seat,
                                    turn,
                                    is_priority_choice: true,
                                    human_path: pol_path,
                                });
                            }
                        }
                    }
                } else {
                    let pol_codec = raw_codec
                        .for_policy(pack, fold_equivalent_runes, true)
                        .map_err(|e| format!("step {step_offset} for_policy: {e}"))?;
                    let pol_path = pol_codec.encode(&action).or_else(|| {
                        if !fold_equivalent_runes {
                            return None;
                        }
                        let BridgeAction::Option(idx) = action else {
                            return None;
                        };
                        let view = session.observe(req.actor)?;
                        let cs = view.candidates()?;
                        let chosen_cand = cs.get(usize::from(idx))?;
                        if !is_rune_action(chosen_cand) {
                            return None;
                        }
                        let groups = rune_representatives(&session, pack, &view, req.actor, cs);
                        let g = chosen_cand.subject.and_then(|h| groups.get(&h)).copied()?;
                        for (j, cand) in cs.iter().enumerate() {
                            if is_rune_action(cand)
                                && cand.subject.and_then(|h| groups.get(&h)).copied() == Some(g)
                                && (cand.kind, cand.target, cand.aux, cand.flags, cand.cost_ref)
                                    == (
                                        chosen_cand.kind,
                                        chosen_cand.target,
                                        chosen_cand.aux,
                                        chosen_cand.flags,
                                        chosen_cand.cost_ref,
                                    )
                                && let Ok(j16) = u16::try_from(j)
                                && let Some(p) = pol_codec.encode(&BridgeAction::Option(j16))
                            {
                                return Some(p);
                            }
                        }
                        None
                    });
                    if let Some(pol_path) = pol_path {
                        let forced =
                            (0..pol_path.len()).all(|t| pol_codec.mask(&pol_path[..t]).len() <= 1);
                        if !forced {
                            let turn = session.duel().turn().turn();
                            let rng = tcg_core::random::Xoshiro256PlusPlus::from_seed(fork_seed);
                            let v2_sess = session
                                .clone_with_rules(Arc::clone(auto_rules))
                                .with_rng(rng);
                            forks.push(HumanReplayFork {
                                session: v2_sess,
                                request: req,
                                history: history.clone(),
                                first: first_seat,
                                decks: Arc::clone(&decks_arr),
                                decision_idx: step_offset + 2,
                                total_decisions,
                                actor: req.actor.index(),
                                human_winner: replay.winner_seat,
                                turn,
                                is_priority_choice: false,
                                human_path: pol_path,
                            });
                        }
                    }
                }
            }
        }

        progress = history
            .step(
                &mut session,
                req,
                pack,
                Some(first_seat),
                opp_for(req.actor),
                &raw_path,
            )
            .map_err(|e| format!("step {step_offset} history.step: {e}"))?;
    }

    Ok(forks)
}
