//! Public-only Riftbound feature encoder and Rayon-parallel `RiftboundEnvPoolCore`.
//!
//! **ZERO-LEAK INVARIANT**:
//! `encode_public` exclusively reads seat-sanitized `DuelObservation<'_>`, public
//! battlefield control, public turn/score/chain metadata, public recent history, and
//! public decklists minus viewer-visible cards. It NEVER touches opponent hand entities,
//! opponent concealed faces, or unknown deck orders.

use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::Arc,
};

use rayon::prelude::*;
use tcg_core::{
    CardDefId, EntityRef, SeatId, ZoneId,
    choice::ChoiceSchema,
    observation::{CandidateAction, ObservedCard, OpaqueHandle},
    random::{RngSource, Xoshiro256PlusPlus},
};
use tcg_ir::vm::ChoiceAnswer;
use tcg_riftbound::{
    ballots::PriorityActionKind,
    duel::{
        Duel, DuelObservation, PriorityPrompt, RiftboundSession, SessionInput, SessionPhase,
        SessionProgress, SessionRequest,
    },
    priority::Window,
    setup::{OpeningProgress, PreparedOpening, SeatZone},
    turn::TurnPhase,
};

use crate::{
    common::{
        env_pool::{PrivilegedObsBatch, PublicObsBatch},
        folding::{FoldingConfig, RawTraceRecord, try_fold_forced},
        schema::{
            BridgeAction, CAND_FEAT_DIM, CARD_ID_OFFSET, ChoiceMeta, DECK_TRACKER_FEAT_DIM,
            ENTITY_FEAT_DIM, HIDDEN_BACK_CARD_ID, HISTORY_FEAT_DIM, MAX_CANDIDATES, MAX_ENTITIES,
            MAX_HISTORY, OPP_BELIEF_SLOTS, PAD_CARD_ID, PrivilegedObsFrame, PublicObsFrame,
            RelEdgeType, StepStatus,
        },
    },
    riftbound::{
        pack_store::{LoadedDeck, LoadedPack, load_pack_and_decks},
        privileged::encode_privileged,
    },
    tactical_bot::{
        PersonaSuite, TacticalPersona, select_mulligan_handles, select_tactical_action,
    },
};

/// One accepted action with separate actor-visible and shared history identities.
#[derive(Clone, Copy, Debug)]
pub struct PublicHistoryEvent {
    pub turn: u32,
    pub actor_seat: u8,
    pub action_kind: u16,
    pub actor_card_def_idx: u16,
    pub public_card_def_idx: u16,
    pub phase_code: u8,
    pub energy_cost: u16,
}

/// Mapping of active opponent tracker slots (`24..48`) returned so training-only
/// `encode_privileged` can align `belief_target[0..24]` cleanly without coupling.
pub type OppTrackerAlignment = [Option<CardDefId>; OPP_BELIEF_SLOTS];

/// Encode strictly public, seat-sanitized observation features into `out`.
///
/// Never reads hidden entities or unknown deck order!
pub fn encode_public<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    viewer: SeatId,
    request: Option<SessionRequest>,
    decks: [&LoadedDeck; 2],
    history: &[PublicHistoryEvent],
    out: &mut PublicObsFrame,
) -> OppTrackerAlignment {
    out.clear();
    let mut opp_alignment: OppTrackerAlignment = [None; OPP_BELIEF_SLOTS];
    let duel = session.duel();
    let Some(view) = duel.observe(viewer) else {
        out.choice_meta = ChoiceMeta::terminal(duel.turn().winner().map(SeatId::index), false);
        return opp_alignment;
    };
    let zones = duel.zones();
    let world = duel.world();
    let opp = SeatId::new(1 - viewer.index()).unwrap_or(viewer);

    // --- 1. Global features [0..96] ---
    out.global_feat[0] = (view.turn as f32).min(40.0) / 40.0;
    out.global_feat[1] = f32::from(u8::from(view.active == viewer));
    out.global_feat[2] = f32::from(u8::from(view.priority == Some(viewer)));
    out.global_feat[3] = f32::from(viewer.index()); // 0 = first/seat A, 1 = second/seat B
    let own_pts = view.points[usize::from(viewer.index())] as f32;
    let opp_pts = view.points[usize::from(opp.index())] as f32;
    out.global_feat[4] = own_pts / 8.0;
    out.global_feat[5] = opp_pts / 8.0;
    out.global_feat[6] = (own_pts - opp_pts) / 8.0;
    out.global_feat[7] = (8.0 - own_pts).max(0.0) / 8.0;
    out.global_feat[8] = (8.0 - opp_pts).max(0.0) / 8.0;

    // TurnPhase one-hot [10..18]
    let phase_idx = match view.phase {
        TurnPhase::Awaken => 0,
        TurnPhase::Beginning => 1,
        TurnPhase::Channel => 2,
        TurnPhase::Draw => 3,
        TurnPhase::AfterDraw => 4,
        TurnPhase::Main => 5,
        TurnPhase::Ending => 6,
        TurnPhase::Finished => 7,
    };
    out.global_feat[10 + phase_idx] = 1.0;

    // Priority Window one-hot [18..30]
    let window_idx = match duel.turn().priority().window() {
        Window::Main(_) => 0,
        Window::ShowdownFocus(_) => 1,
        Window::ShowdownPriority(_) => 2,
        Window::SpellPriority(_) => 3,
        Window::ReadyToResolve(_) => 4,
        Window::Resolving(_) => 5,
        Window::CleaningUp(_) => 6,
        Window::PlacingTriggers => 7,
        Window::ResolveShowdownAttack => 8,
        Window::FinishShowdown => 9,
        Window::BetweenTurns => 10,
        Window::Ended => 11,
    };
    out.global_feat[18 + window_idx] = 1.0;

    // Chain depth & public zone counts [32..48]
    out.global_feat[32] = (duel.turn().priority().chain().len() as f32).min(16.0) / 16.0;
    let own_hand_cnt = zones
        .owned(viewer, SeatZone::Hand)
        .and_then(|z| view.zone_total(z))
        .unwrap_or(0);
    let opp_hand_cnt = zones
        .owned(opp, SeatZone::Hand)
        .and_then(|z| view.zone_total(z))
        .unwrap_or(0);
    let own_deck_cnt = zones
        .owned(viewer, SeatZone::Deck)
        .and_then(|z| view.zone_total(z))
        .unwrap_or(0);
    let opp_deck_cnt = zones
        .owned(opp, SeatZone::Deck)
        .and_then(|z| view.zone_total(z))
        .unwrap_or(0);
    let own_runes_cnt = zones
        .owned(viewer, SeatZone::Runes)
        .and_then(|z| view.zone_total(z))
        .unwrap_or(0);
    let opp_runes_cnt = zones
        .owned(opp, SeatZone::Runes)
        .and_then(|z| view.zone_total(z))
        .unwrap_or(0);
    out.global_feat[33] = f32::from(own_hand_cnt) / 12.0;
    out.global_feat[34] = f32::from(opp_hand_cnt) / 12.0;
    out.global_feat[35] = f32::from(own_deck_cnt) / 40.0;
    out.global_feat[36] = f32::from(opp_deck_cnt) / 40.0;
    out.global_feat[37] = f32::from(own_runes_cnt) / 12.0;
    out.global_feat[38] = f32::from(opp_runes_cnt) / 12.0;

    // Active battlefields 1..3 control state [40..52]
    let bf_controls = duel.battlefield_control();
    let mut bf_zone_to_slot: HashMap<ZoneId, usize> = HashMap::new();
    for (bf_idx, field) in bf_controls.iter().take(3).enumerate() {
        bf_zone_to_slot.insert(field.site, bf_idx);
        let base = 40 + bf_idx * 4;
        out.global_feat[base] = 1.0; // battlefield exists
        match field.controller {
            Some(c) if c == viewer => out.global_feat[base + 1] = 1.0,
            Some(_) => out.global_feat[base + 2] = 1.0,
            None => out.global_feat[base + 3] = 1.0,
        }
    }

    // --- 2. Public entities [0..96] & visible-card tally for Deck Tracker ---
    let mut handle_to_slot: HashMap<OpaqueHandle, usize> = HashMap::new();
    let mut ent_zones: Vec<(ZoneId, SeatId, bool)> = Vec::with_capacity(MAX_ENTITIES);
    let mut visible_counts: [BTreeMap<CardDefId, u16>; 2] = [BTreeMap::new(), BTreeMap::new()];
    let mut ent_cursor = 0_usize;

    let mut push_observed = |card: &ObservedCard, zone: ZoneId, zone_cat: usize, bf_slot: i8| {
        let owner_idx = usize::from(card.owner.index()).min(1);
        *visible_counts[owner_idx]
            .entry(card.definition)
            .or_insert(0) += 1;
        if ent_cursor >= MAX_ENTITIES {
            return;
        }
        let idx = ent_cursor;
        ent_cursor += 1;
        handle_to_slot.insert(card.handle, idx);
        ent_zones.push((zone, card.controller, bf_slot >= 0));
        out.entity_card_id[idx] =
            CARD_ID_OFFSET.saturating_add(u16::try_from(card.definition.0).unwrap_or(0));
        out.entity_mask[idx] = true;
        let base = idx * ENTITY_FEAT_DIM;
        out.entity_num_feat[base] = f32::from(u8::from(card.owner == viewer));
        out.entity_num_feat[base + 1] = f32::from(u8::from(card.controller == viewer));
        if zone_cat < 12 {
            out.entity_num_feat[base + 2 + zone_cat] = 1.0;
        }
        if (0..3).contains(&bf_slot) {
            out.entity_num_feat[base + 14 + (bf_slot as usize)] = 1.0;
        }
        // Orientation: 0 = ready, non-zero = exhausted/tapped
        out.entity_num_feat[base + 18] = f32::from(u8::from(card.orientation == 0));
        out.entity_num_feat[base + 19] = f32::from(u8::from(card.orientation != 0));
        // Keyword presence summary bits [20..36]
        for kw in 0..16_u8 {
            if card.keywords.contains(kw) {
                out.entity_num_feat[base + 20 + usize::from(kw)] = 1.0;
            }
        }
    };

    // Viewer's own hand (cat 0)
    if let Some(z) = zones.owned(viewer, SeatZone::Hand)
        && let Some(cards) = view.cards_in(z)
    {
        for c in cards {
            push_observed(c, z, 0, -1);
        }
    }

    // Public seat zones for both viewer and opponent (Base=1, Runes=2, Legend=3, Champion=4, Trash=5, Banish=6, Chain=7)
    let seat_order = [viewer, opp];
    let public_zone_specs = [
        (SeatZone::Base, 1_usize),
        (SeatZone::Runes, 2),
        (SeatZone::Legend, 3),
        (SeatZone::Champion, 4),
        (SeatZone::Trash, 5),
        (SeatZone::Banish, 6),
        (SeatZone::Chain, 7),
    ];
    for seat in seat_order {
        for &(sz, cat) in &public_zone_specs {
            if let Some(z) = zones.owned(seat, sz)
                && let Some(cards) = view.cards_in(z)
            {
                // Cap trash/banish entities if board is very full so active units always fit.
                let limit = if matches!(sz, SeatZone::Trash | SeatZone::Banish) {
                    12
                } else {
                    MAX_ENTITIES
                };
                for c in cards.iter().rev().take(limit) {
                    push_observed(c, z, cat, -1);
                }
            }
        }
    }

    // Active battlefields 1..3 (cat 8)
    for (bf_idx, field) in bf_controls.iter().take(3).enumerate() {
        if let Some(cards) = view.cards_in(field.site) {
            for c in cards {
                push_observed(c, field.site, 8, bf_idx as i8);
            }
        }
    }

    // Public hidden card backs (face-down slots visible to viewer as backs, cat 9)
    for back in view.hidden_backs() {
        if ent_cursor >= MAX_ENTITIES {
            break;
        }
        let idx = ent_cursor;
        ent_cursor += 1;
        let bf_slot = bf_zone_to_slot.get(&back.site).copied();
        ent_zones.push((back.site, back.actor, bf_slot.is_some()));
        out.entity_card_id[idx] = HIDDEN_BACK_CARD_ID;
        out.entity_mask[idx] = true;
        let base = idx * ENTITY_FEAT_DIM;
        out.entity_num_feat[base] = f32::from(u8::from(back.actor == viewer));
        out.entity_num_feat[base + 1] = f32::from(u8::from(back.actor == viewer));
        out.entity_num_feat[base + 2 + 9] = 1.0;
        if let Some(slot) = bf_slot
            && slot < 3
        {
            out.entity_num_feat[base + 14 + slot] = 1.0;
        }
    }

    // --- 3. Discrete entity relation matrix [MAX_ENTITIES, MAX_ENTITIES] ---
    for i in 0..ent_zones.len() {
        for j in 0..ent_zones.len() {
            if i == j {
                continue;
            }
            let (zi, ci, bfi) = ent_zones[i];
            let (zj, cj, bfj) = ent_zones[j];
            if zi == zj {
                let edge = if bfi && bfj {
                    if ci == cj {
                        RelEdgeType::SameBattlefield
                    } else {
                        RelEdgeType::ContestOpponent
                    }
                } else {
                    RelEdgeType::SameZone
                };
                out.rel_edge_type[i * MAX_ENTITIES + j] = edge as u8;
            }
        }
    }

    // --- 4. Recent public history [0..32] ---
    for (h_idx, ev) in history.iter().rev().take(MAX_HISTORY).enumerate() {
        let is_actor = ev.actor_seat == viewer.index();
        out.history_card_id[h_idx] = if is_actor {
            ev.actor_card_def_idx
        } else {
            ev.public_card_def_idx
        };
        out.history_mask[h_idx] = true;
        let base = h_idx * HISTORY_FEAT_DIM;
        out.history_feat[base] = f32::from(u8::from(is_actor));
        out.history_feat[base + 1] = ((view.turn.saturating_sub(ev.turn)) as f32).min(20.0) / 20.0;
        out.history_feat[base + 2] = (f32::from(ev.action_kind & 0x3FF)) / 1024.0;
        out.history_feat[base + 3] = f32::from(ev.phase_code) / 8.0;
        if is_actor || ev.public_card_def_idx != PAD_CARD_ID {
            out.history_feat[base + 4] = f32::from(ev.energy_cost).min(12.0) / 12.0;
        }
    }

    // --- 5. Public Deck Tracker [0..24 own remaining | 24..48 opponent unknown pool] ---
    let own_idx = usize::from(viewer.index()).min(1);
    let opp_idx = usize::from(opp.index()).min(1);
    let known_positions = view.known_deck_positions();
    let fill_tracker = |deck: &LoadedDeck,
                        seen: &BTreeMap<CardDefId, u16>,
                        slot_offset: usize,
                        is_own: bool,
                        total_unknown: u16,
                        out: &mut PublicObsFrame,
                        mut align: Option<&mut OppTrackerAlignment>| {
        let mut remaining: Vec<(CardDefId, u16, u16)> = deck
            .main_counts
            .iter()
            .filter_map(|(&def, &orig)| {
                let vis = seen.get(&def).copied().unwrap_or(0);
                let rem = orig.saturating_sub(vis);
                (rem > 0).then_some((def, rem, orig))
            })
            .collect();
        // Deterministic ordering: highest remaining copies first, then CardDefId ascending.
        remaining.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let denom = f32::from(total_unknown.max(1));
        for (i, (def, rem, orig)) in remaining.into_iter().take(OPP_BELIEF_SLOTS).enumerate() {
            let slot = slot_offset + i;
            out.deck_tracker_card_id[slot] =
                CARD_ID_OFFSET.saturating_add(u16::try_from(def.0).unwrap_or(0));
            out.deck_tracker_mask[slot] = true;
            if let Some(a) = align.as_deref_mut() {
                a[i] = Some(def);
            }
            let base = slot * DECK_TRACKER_FEAT_DIM;
            out.deck_tracker_feat[base] = f32::from(u8::from(is_own));
            out.deck_tracker_feat[base + 1] = f32::from(rem) / 4.0;
            out.deck_tracker_feat[base + 2] = f32::from(rem) / denom;
            out.deck_tracker_feat[base + 3] = f32::from(orig) / 4.0;
            let target_deck_zone = zones.owned(if is_own { viewer } else { opp }, SeatZone::Deck);
            let known_pos_hit = target_deck_zone.is_some_and(|dz| {
                known_positions.iter().any(|kp| {
                    kp.zone == dz
                        && duel
                            .visible_choice_entity(viewer, kp.handle)
                            .and_then(|eref| duel.world().resolve_entity(eref))
                            .is_some_and(|st| st.definition == def)
                })
            });
            out.deck_tracker_feat[base + 4] = f32::from(u8::from(known_pos_hit));
        }
    };
    fill_tracker(
        decks[own_idx],
        &visible_counts[own_idx],
        0,
        true,
        own_deck_cnt,
        out,
        None,
    );
    fill_tracker(
        decks[opp_idx],
        &visible_counts[opp_idx],
        OPP_BELIEF_SLOTS,
        false,
        opp_deck_cnt.saturating_add(opp_hand_cnt),
        out,
        Some(&mut opp_alignment),
    );

    // --- 6. Legal candidates [0..64] + ChoiceMeta ---
    let (schema, cand_len) = extract_choice_info(&view, request);
    out.choice_meta = ChoiceMeta::from_schema(schema, cand_len, viewer.index());
    out.global_feat[56 + usize::from(out.choice_meta.schema_kind).min(3)] = 1.0;
    out.global_feat[60] = f32::from(out.choice_meta.min_items) / 8.0;
    out.global_feat[61] = f32::from(out.choice_meta.max_items) / 8.0;
    out.global_feat[62] = (out.choice_meta.budget as f32) / 16.0;
    out.global_feat[63] = f32::from(u8::from(out.choice_meta.allow_unused));

    if let Some(cands) = view.candidates() {
        for (c_idx, cand) in cands.iter().take(MAX_CANDIDATES).enumerate() {
            write_candidate(c_idx, cand, &view, &handle_to_slot, out);
        }
    } else {
        // Typed option prompts (deployment payment / death replacement) without raw CandidateAction slice
        for c_idx in 0..cand_len.min(MAX_CANDIDATES) {
            out.cand_mask[c_idx] = true;
            let base = c_idx * CAND_FEAT_DIM;
            out.cand_feat[base] = 1.0;
            out.cand_feat[base + 1] = (c_idx as f32) / (cand_len.max(1) as f32);
        }
    }

    // Silence unused variable warning if world isn't needed directly for public encoding
    let _ = world;
    opp_alignment
}

fn write_candidate(
    idx: usize,
    cand: &CandidateAction,
    view: &DuelObservation<'_>,
    handle_to_slot: &HashMap<OpaqueHandle, usize>,
    out: &mut PublicObsFrame,
) {
    out.cand_mask[idx] = true;
    let src_slot = cand.subject.and_then(|h| handle_to_slot.get(&h).copied());
    let dst_slot = cand.target.and_then(|h| handle_to_slot.get(&h).copied());
    out.cand_src_ptr[idx] = src_slot.map(|s| s as i16).unwrap_or(-1);
    out.cand_dst_ptr[idx] = dst_slot.map(|s| s as i16).unwrap_or(-1);
    if let Some(s) = src_slot {
        out.cand_card_id[idx] = out.entity_card_id[s];
    }

    let base = idx * CAND_FEAT_DIM;
    // Bucket candidate kind into coarse families + normalized exact kind code
    let kind_bucket = match cand.kind {
        0x100..=0x1FF => 0, // Rune / resource action
        0x200..=0x2FF => 1, // Priority / deploy / spell / pass / end_turn
        0x300..=0x3FF => 2, // Move / trigger / combat / VM choice
        _ => 3,
    };
    out.cand_feat[base + kind_bucket] = 1.0;
    out.cand_feat[base + 4] = f32::from(cand.kind & 0x3FF) / 1024.0;
    out.cand_feat[base + 5] = f32::from(cand.aux & 0xFF) / 255.0;
    for bit in 0..8_u16 {
        if (cand.flags & (1 << bit)) != 0 {
            out.cand_feat[base + 6 + usize::from(bit)] = 1.0;
        }
    }
    if let Some(cost) = view.priority_cost(cand.cost_ref) {
        out.cand_feat[base + 14] = (cost.energy as f32).min(12.0) / 12.0;
        out.cand_feat[base + 15] = (cost.power as f32).min(6.0) / 6.0;
    }
    out.cand_feat[base + 16] = f32::from(u8::from(src_slot.is_some()));
    out.cand_feat[base + 17] = f32::from(u8::from(dst_slot.is_some()));
}

/// Resolve the active `ChoiceSchema` and legal candidate count from `DuelObservation`.
pub fn extract_choice_info(
    view: &DuelObservation<'_>,
    request: Option<SessionRequest>,
) -> (ChoiceSchema, usize) {
    if let Some(req) = request {
        match req.phase {
            SessionPhase::Priority(PriorityPrompt::DeploymentPayment { .. }) => {
                if let Some((_, opts)) = view.deployment_payment() {
                    return (ChoiceSchema::Option, opts.len());
                }
            }
            SessionPhase::Priority(
                PriorityPrompt::DeploymentCostReplacement { .. }
                | PriorityPrompt::SpellCostReplacement { .. }
                | PriorityPrompt::DeathReplacement { .. }
                | PriorityPrompt::CombatDeathReplacement { .. },
            ) => {
                if let Some((_, opts)) = view.death_replacement() {
                    return (ChoiceSchema::Option, opts.len());
                }
            }
            _ => {}
        }
    }
    let schema = view.choice_schema().unwrap_or(ChoiceSchema::Option);
    let len = view.candidates().map(<[CandidateAction]>::len).unwrap_or(0);
    (schema, len)
}

/// Convert a generic `BridgeAction` into Riftbound's `SessionInput`.
fn to_session_input<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    req: SessionRequest,
    action: &BridgeAction,
) -> SessionInput {
    match action {
        BridgeAction::Option(idx) => SessionInput::Option(*idx),
        BridgeAction::Set(items) | BridgeAction::Ordered(items) => SessionInput::Set(items.clone()),
        BridgeAction::Allocate(pairs) => {
            if req.phase == SessionPhase::Effect
                && let Some(view) = session.observe(req.actor)
                && let Some(cands) = view.candidates()
            {
                let mut amounts = vec![0_i32; cands.len()];
                for &(idx, amt) in pairs {
                    if let Some(slot) = amounts.get_mut(usize::from(idx)) {
                        *slot = amt;
                    }
                }
                let mut alloc = Vec::with_capacity(cands.len());
                for (cand, amt) in cands.iter().zip(amounts) {
                    if let Some(handle) = cand.subject
                        && let Some(entity) =
                            session.duel().visible_choice_entity(req.actor, handle)
                    {
                        alloc.push((entity, amt));
                    }
                }
                return SessionInput::Vm(ChoiceAnswer::Allocation(alloc));
            }
            if let Some((_, amt)) = pairs.first() {
                SessionInput::Amount((*amt).max(0) as u32)
            } else {
                SessionInput::Amount(0)
            }
        }
        BridgeAction::Amount(v) => SessionInput::Amount(*v),
    }
}

/// One stateful Riftbound match slot inside `RiftboundEnvPoolCore`.
pub struct RiftboundEnvSlot {
    pub slot_id: usize,
    pub deck_indices: [usize; 2],
    pub seat_personas: [usize; 2],
    pub seed: u64,
    pub bot_rng: Xoshiro256PlusPlus,
    pub session: Option<RiftboundSession<'static, Xoshiro256PlusPlus>>,
    pub pending: Option<SessionRequest>,
    pub done: bool,
    pub winner_seat: Option<u8>,
    pub total_decisions: u32,
    pub last_error: Option<String>,
    pub history: Vec<PublicHistoryEvent>,
    pub trace: Vec<RawTraceRecord>,
    pub public_frame: PublicObsFrame,
    pub priv_frame: PrivilegedObsFrame,
}

impl RiftboundEnvSlot {
    fn new_empty(slot_id: usize) -> Self {
        Self {
            slot_id,
            deck_indices: [0, 0],
            seat_personas: [0, 0],
            seed: 0,
            bot_rng: Xoshiro256PlusPlus::from_seed(slot_id as u64 + 1),
            session: None,
            pending: None,
            done: true,
            winner_seat: None,
            total_decisions: 0,
            last_error: None,
            history: Vec::with_capacity(64),
            trace: Vec::new(),
            public_frame: PublicObsFrame::default(),
            priv_frame: PrivilegedObsFrame::default(),
        }
    }
}

/// Rayon-parallel environment pool for Riftbound V136 tournament matches.
pub struct RiftboundEnvPoolCore {
    pub pack: &'static LoadedPack,
    pub decks: Vec<LoadedDeck>,
    pub personas: Vec<TacticalPersona>,
    pub folding: FoldingConfig,
    pub enable_privileged: bool,
    pub max_decisions_per_game: u32,
    pub slots: Vec<RiftboundEnvSlot>,
}

impl RiftboundEnvPoolCore {
    pub fn new(
        pack_path: &Path,
        decks_dir: &Path,
        num_envs: usize,
        enable_privileged: bool,
        folding: FoldingConfig,
    ) -> Result<Self, String> {
        let (pack, decks) = load_pack_and_decks(pack_path, decks_dir)?;
        let slots = (0..num_envs).map(RiftboundEnvSlot::new_empty).collect();
        let personas = PersonaSuite::default_suite().personas;
        Ok(Self {
            pack,
            decks,
            personas,
            folding,
            enable_privileged,
            max_decisions_per_game: 1024,
            slots,
        })
    }

    pub fn card_ids(&self) -> &[String] {
        &self.pack.card_ids
    }

    pub fn deck_ids(&self) -> Vec<String> {
        self.decks.iter().map(|d| d.deck_id.clone()).collect()
    }

    pub fn persona_names(&self) -> Vec<String> {
        self.personas.iter().map(|p| p.name.clone()).collect()
    }

    pub fn load_personas_yaml(&mut self, yaml_text: &str) -> Result<Vec<String>, String> {
        let suite = PersonaSuite::from_yaml(yaml_text)?;
        let names = suite.personas.iter().map(|p| p.name.clone()).collect();
        self.personas = suite.personas;
        Ok(names)
    }

    pub fn set_slot_personas(&mut self, assignments: &[(usize, usize)]) -> Result<(), String> {
        if assignments.len() != self.slots.len() {
            return Err(format!(
                "expected {} persona assignments, got {}",
                self.slots.len(),
                assignments.len()
            ));
        }
        let n_personas = self.personas.len().max(1);
        for (slot, &(p0, p1)) in self.slots.iter_mut().zip(assignments.iter()) {
            slot.seat_personas = [p0 % n_personas, p1 % n_personas];
        }
        Ok(())
    }

    /// Reset all environment slots in parallel using deterministic `(deck_a, deck_b, seed)` specs.
    pub fn reset_all(&mut self, matchups: &[(usize, usize, u64)]) -> Result<(), String> {
        if matchups.len() != self.slots.len() {
            return Err(format!(
                "expected {} matchups, got {}",
                self.slots.len(),
                matchups.len()
            ));
        }
        let pack = self.pack;
        let decks = &self.decks;
        let personas = &self.personas;
        let folding = self.folding;
        let enable_priv = self.enable_privileged;
        let max_dec = self.max_decisions_per_game;

        self.slots
            .par_iter_mut()
            .zip(matchups.par_iter())
            .for_each(|(slot, &(da, db, seed))| {
                let da = da % decks.len();
                let db = db % decks.len();
                reset_single_slot(
                    slot,
                    pack,
                    decks,
                    personas,
                    da,
                    db,
                    seed,
                    folding,
                    enable_priv,
                    max_dec,
                );
            });
        Ok(())
    }

    /// Reset a subset of finished slots `(slot_id, deck_a, deck_b, seed, p0, p1)` for steady-state collection.
    pub fn reset_slots(
        &mut self,
        updates: &[(usize, usize, usize, u64, usize, usize)],
    ) -> Result<(), String> {
        let n_slots = self.slots.len();
        let n_decks = self.decks.len();
        let n_personas = self.personas.len().max(1);
        for &(slot_id, ..) in updates {
            if slot_id >= n_slots {
                return Err(format!(
                    "slot_id {slot_id} out of range (num_envs={n_slots})"
                ));
            }
        }
        let mut by_slot: HashMap<usize, (usize, usize, u64, usize, usize)> =
            HashMap::with_capacity(updates.len());
        for &(slot_id, da, db, seed, p0, p1) in updates {
            by_slot.insert(
                slot_id,
                (
                    da % n_decks,
                    db % n_decks,
                    seed,
                    p0 % n_personas,
                    p1 % n_personas,
                ),
            );
        }
        let pack = self.pack;
        let decks = &self.decks;
        let personas = &self.personas;
        let folding = self.folding;
        let enable_priv = self.enable_privileged;
        let max_dec = self.max_decisions_per_game;

        self.slots.par_iter_mut().for_each(|slot| {
            if let Some(&(da, db, seed, p0, p1)) = by_slot.get(&slot.slot_id) {
                slot.seat_personas = [p0, p1];
                reset_single_slot(
                    slot,
                    pack,
                    decks,
                    personas,
                    da,
                    db,
                    seed,
                    folding,
                    enable_priv,
                    max_dec,
                );
            }
        });
        Ok(())
    }

    /// Step all environment slots in parallel with one `BridgeAction` per slot.
    pub fn step_all(&mut self, actions: &[BridgeAction]) -> Result<Vec<StepStatus>, String> {
        if actions.len() != self.slots.len() {
            return Err(format!(
                "expected {} actions, got {}",
                self.slots.len(),
                actions.len()
            ));
        }
        let decks = &self.decks;
        let folding = self.folding;
        let enable_priv = self.enable_privileged;
        let max_dec = self.max_decisions_per_game;

        let statuses: Vec<StepStatus> = self
            .slots
            .par_iter_mut()
            .zip(actions.par_iter())
            .map(|(slot, action)| {
                step_single_slot(slot, decks, action, folding, enable_priv, max_dec)
            })
            .collect();
        Ok(statuses)
    }

    /// Gather all public observation frames into a contiguous batch.
    pub fn observe_public_batch(&self) -> PublicObsBatch {
        let frames: Vec<PublicObsFrame> =
            self.slots.iter().map(|s| s.public_frame.clone()).collect();
        PublicObsBatch::from_frames(&frames)
    }

    /// Gather training-only privileged frames (fails hard if `enable_privileged == false`).
    pub fn observe_privileged_batch(&self) -> Result<PrivilegedObsBatch, String> {
        if !self.enable_privileged {
            return Err(
                "privileged observation is disabled on this EnvPool (inference privacy guard)"
                    .into(),
            );
        }
        let frames: Vec<PrivilegedObsFrame> =
            self.slots.iter().map(|s| s.priv_frame.clone()).collect();
        Ok(PrivilegedObsBatch::from_frames(&frames))
    }

    /// Return the native next-index mask and stop flag for the current slot selection.
    pub fn set_prefix_legality(
        &self,
        slot_id: usize,
        prefix: &[u16],
    ) -> Result<(Vec<bool>, bool), String> {
        let slot = self
            .slots
            .get(slot_id)
            .ok_or_else(|| format!("slot index out of range: {slot_id}"))?;
        if slot.done {
            return Ok((vec![false; MAX_CANDIDATES], false));
        }
        let (Some(session), Some(request)) = (&slot.session, slot.pending) else {
            return Ok((vec![false; MAX_CANDIDATES], false));
        };
        Ok(session.set_prefix_legality(request, prefix, MAX_CANDIDATES))
    }

    /// Pick actions for all active slots in parallel using the universal Rust tactical engine.
    pub fn select_tactical_actions(&mut self, temperature: f32, epsilon: f32) -> Vec<BridgeAction> {
        let pack = self.pack;
        let personas = &self.personas;
        let fallback = TacticalPersona::default();
        self.slots
            .par_iter_mut()
            .map(|slot| {
                let (Some(session), Some(req)) = (&slot.session, slot.pending) else {
                    return BridgeAction::Option(0);
                };
                let seat_idx = usize::from(req.actor.index()).min(1);
                let p_idx = slot.seat_personas[seat_idx];
                let persona = personas.get(p_idx).unwrap_or(&fallback);
                select_tactical_action(
                    session,
                    pack,
                    req,
                    persona,
                    temperature,
                    epsilon,
                    &mut slot.bot_rng,
                )
            })
            .collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn reset_single_slot(
    slot: &mut RiftboundEnvSlot,
    pack: &'static LoadedPack,
    decks: &[LoadedDeck],
    personas: &[TacticalPersona],
    da: usize,
    db: usize,
    seed: u64,
    folding: FoldingConfig,
    enable_priv: bool,
    max_dec: u32,
) {
    slot.deck_indices = [da, db];
    slot.seed = seed;
    slot.bot_rng = Xoshiro256PlusPlus::from_seed(seed ^ 0x9E37_79B9_7F4A_7C15);
    slot.history.clear();
    slot.trace.clear();
    slot.total_decisions = 0;
    slot.last_error = None;
    slot.done = false;
    slot.winner_seat = None;
    slot.pending = None;
    slot.session = None;

    let init_res: Result<RiftboundSession<'static, Xoshiro256PlusPlus>, String> = (|| {
        let prepared = PreparedOpening::new(&pack.view, [&decks[da].spec, &decks[db].spec])
            .map_err(|e| format!("opening prepare: {e}"))?;
        let mut opening = prepared
            .start(None, Xoshiro256PlusPlus::from_seed(seed))
            .map_err(|e| format!("opening start: {e}"))?;
        let zones = opening.zones();
        // Universal curve mulligan using each seat's assigned persona max-cost threshold.
        for _ in 0..2 {
            match opening.advance() {
                OpeningProgress::Mulligan { actor, request_id } => {
                    let seat_idx = usize::from(actor.index()).min(1);
                    let max_cost = personas
                        .get(slot.seat_personas[seat_idx])
                        .map_or(3, |p| p.mulligan_max_cost);
                    let handles = zones
                        .owned(actor, SeatZone::Hand)
                        .and_then(|hz| {
                            opening
                                .observe(actor)
                                .map(|v| select_mulligan_handles(&v, pack, hz, max_cost))
                        })
                        .unwrap_or_default();
                    opening
                        .submit_mulligan(actor, request_id, &handles)
                        .map_err(|e| format!("mulligan: {e}"))?;
                }
                _ => break,
            }
        }
        let entry = opening
            .into_beginning()
            .ok_or_else(|| "opening did not transition into beginning".to_owned())?;
        let duel = Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules))
            .map_err(|e| format!("duel init: {e}"))?;
        Ok(RiftboundSession::new(duel))
    })();

    match init_res {
        Ok(session) => {
            slot.session = Some(session);
            let _ = advance_and_fold(slot, decks, folding, enable_priv, max_dec);
        }
        Err(err) => {
            slot.done = true;
            slot.last_error = Some(err);
            slot.public_frame.clear();
            slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
            slot.priv_frame.clear();
        }
    }
}

fn capture_history_event<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    actor: SeatId,
    action: &BridgeAction,
) -> Option<(PublicHistoryEvent, Option<EntityRef>)> {
    let view = session.observe(actor)?;
    let mut event = PublicHistoryEvent {
        turn: view.turn,
        actor_seat: actor.index(),
        action_kind: 0,
        actor_card_def_idx: PAD_CARD_ID,
        public_card_def_idx: PAD_CARD_ID,
        phase_code: view.phase as u8,
        energy_cost: 0,
    };

    let mut source = None;
    if let BridgeAction::Option(index) = action
        && let Some(candidate) = view
            .candidates()
            .and_then(|cands| cands.get(usize::from(*index)))
    {
        event.action_kind = candidate.kind;
        if let Some(cost) = view.priority_cost(candidate.cost_ref) {
            event.energy_cost = u16::try_from(cost.energy).unwrap_or(u16::MAX);
        }
        let duel = session.duel();
        // The actor gets a face only for a handle the actor's observer can resolve.
        source = candidate
            .subject
            .and_then(|handle| duel.visible_choice_entity(actor, handle));
        if let Some(state) = source.and_then(|entity| duel.world().resolve_entity(entity)) {
            event.actor_card_def_idx = encode_history_card_id(state.definition);
        }
    }
    Some((event, source))
}

fn encode_history_card_id(definition: CardDefId) -> u16 {
    u16::try_from(definition.0)
        .ok()
        .and_then(|id| id.checked_add(CARD_ID_OFFSET))
        .unwrap_or(PAD_CARD_ID)
}

fn public_history_card<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    actor: SeatId,
    source: EntityRef,
) -> Option<u16> {
    let opponent = SeatId::new(1 - actor.index())?;
    let duel = session.duel();
    let zone = duel.world().locate(source.entity)?.zone;
    let visibility = duel.world().zone(zone)?.visible_to;
    if !(visibility.contains(actor) && visibility.contains(opponent)) {
        return None;
    }

    // The action may have changed incarnations. Only confirm a face projected
    // by the opponent's observation for the same object in a public zone.
    session
        .observe(opponent)?
        .cards_in(zone)?
        .iter()
        .find_map(|card| {
            let visible = duel.visible_choice_entity(opponent, card.handle)?;
            duel.world()
                .same_object(visible, source)
                .then(|| encode_history_card_id(card.definition))
        })
}

fn step_single_slot(
    slot: &mut RiftboundEnvSlot,
    decks: &[LoadedDeck],
    action: &BridgeAction,
    folding: FoldingConfig,
    enable_priv: bool,
    max_dec: u32,
) -> StepStatus {
    if slot.done {
        return StepStatus {
            done: true,
            winner_seat: slot.winner_seat,
            folded_steps: 0,
            total_decisions: slot.total_decisions,
            reward_seat_0: 0.0,
            reward_seat_1: 0.0,
            error: slot.last_error.clone(),
        };
    }

    let (Some(session), Some(req)) = (slot.session.as_mut(), slot.pending) else {
        slot.done = true;
        return StepStatus {
            done: true,
            error: Some("step called on slot without pending request".into()),
            ..StepStatus::default()
        };
    };

    let history_event = capture_history_event(session, req.actor, action);

    if folding.record_trace {
        slot.trace.push(RawTraceRecord {
            decision_index: slot.total_decisions,
            actor_seat: req.actor.index(),
            request_id: req.request.get(),
            folded: false,
            action: action.clone(),
        });
    }

    let input = to_session_input(session, req, action);
    if let Err(err) = session.submit(req.actor, req.request, &input) {
        slot.done = true;
        slot.last_error = Some(format!("submit error: {err}"));
        slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
        return StepStatus {
            done: true,
            total_decisions: slot.total_decisions,
            error: slot.last_error.clone(),
            ..StepStatus::default()
        };
    }
    if let Some((mut event, source)) = history_event {
        if event.action_kind != PriorityActionKind::Hide as u16
            && let Some(card_id) =
                source.and_then(|source| public_history_card(session, req.actor, source))
        {
            event.public_card_def_idx = card_id;
        }
        slot.history.push(event);
    }
    slot.total_decisions = slot.total_decisions.saturating_add(1);
    slot.pending = None;

    advance_and_fold(slot, decks, folding, enable_priv, max_dec)
}

fn advance_and_fold(
    slot: &mut RiftboundEnvSlot,
    decks: &[LoadedDeck],
    folding: FoldingConfig,
    enable_priv: bool,
    max_dec: u32,
) -> StepStatus {
    let mut folded_steps = 0_u32;
    loop {
        if slot.total_decisions >= max_dec {
            slot.done = true;
            slot.winner_seat = None;
            slot.public_frame.choice_meta = ChoiceMeta::terminal(None, false);
            return StepStatus {
                done: true,
                winner_seat: None,
                folded_steps,
                total_decisions: slot.total_decisions,
                reward_seat_0: 0.0,
                reward_seat_1: 0.0,
                error: None,
            };
        }

        let Some(session) = slot.session.as_mut() else {
            slot.done = true;
            return StepStatus {
                done: true,
                error: Some("missing session".into()),
                ..StepStatus::default()
            };
        };

        match session.advance() {
            Ok(SessionProgress::Finished { winner }) => {
                let w = winner.index();
                slot.done = true;
                slot.winner_seat = Some(w);
                slot.pending = None;
                slot.public_frame.choice_meta = ChoiceMeta::terminal(Some(w), false);
                return StepStatus {
                    done: true,
                    winner_seat: Some(w),
                    folded_steps,
                    total_decisions: slot.total_decisions,
                    reward_seat_0: if w == 0 { 1.0 } else { -1.0 },
                    reward_seat_1: if w == 1 { 1.0 } else { -1.0 },
                    error: None,
                };
            }
            Ok(SessionProgress::Choice(req)) => {
                // Attempt white-listed forced micro-action folding
                let folded_act =
                    if folding.fold_forced_single && folded_steps < folding.max_consecutive_folds {
                        session.observe(req.actor).and_then(|view| {
                            let (schema, len) = extract_choice_info(&view, Some(req));
                            try_fold_forced(schema, len).filter(|action| match action {
                                BridgeAction::Set(items) | BridgeAction::Ordered(items) => {
                                    session.set_prefix_legality(req, items, MAX_CANDIDATES).1
                                }
                                _ => true,
                            })
                        })
                    } else {
                        None
                    };

                if let Some(act) = folded_act {
                    if folding.record_trace {
                        slot.trace.push(RawTraceRecord {
                            decision_index: slot.total_decisions,
                            actor_seat: req.actor.index(),
                            request_id: req.request.get(),
                            folded: true,
                            action: act.clone(),
                        });
                    }
                    let input = to_session_input(session, req, &act);
                    if let Err(err) = session.submit(req.actor, req.request, &input) {
                        slot.done = true;
                        slot.last_error = Some(format!("folded submit error: {err}"));
                        slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
                        return StepStatus {
                            done: true,
                            folded_steps,
                            total_decisions: slot.total_decisions,
                            error: slot.last_error.clone(),
                            ..StepStatus::default()
                        };
                    }
                    folded_steps = folded_steps.saturating_add(1);
                    slot.total_decisions = slot.total_decisions.saturating_add(1);
                    continue;
                }

                // Expose non-trivial decision frame to caller
                slot.pending = Some(req);
                let deck_pair = [&decks[slot.deck_indices[0]], &decks[slot.deck_indices[1]]];
                let align = encode_public(
                    session,
                    req.actor,
                    Some(req),
                    deck_pair,
                    &slot.history,
                    &mut slot.public_frame,
                );
                if enable_priv {
                    encode_privileged(session.duel(), req.actor, &align, &mut slot.priv_frame);
                }
                return StepStatus {
                    done: false,
                    winner_seat: None,
                    folded_steps,
                    total_decisions: slot.total_decisions,
                    reward_seat_0: 0.0,
                    reward_seat_1: 0.0,
                    error: None,
                };
            }
            Err(err) => {
                slot.done = true;
                slot.last_error = Some(format!("advance error: {err}"));
                slot.public_frame.choice_meta = ChoiceMeta::terminal(None, true);
                return StepStatus {
                    done: true,
                    folded_steps,
                    total_decisions: slot.total_decisions,
                    error: slot.last_error.clone(),
                    ..StepStatus::default()
                };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FoldingConfig, RiftboundEnvSlot, advance_and_fold};

    #[test]
    fn decision_cap_is_terminal_and_zero_sum() {
        let mut slot = RiftboundEnvSlot::new_empty(0);
        slot.total_decisions = 1;
        let status = advance_and_fold(&mut slot, &[], FoldingConfig::default(), false, 1);
        assert!(status.done && slot.done);
        assert_eq!(status.winner_seat, None);
        assert_eq!(status.error, None);
        assert_eq!((status.reward_seat_0, status.reward_seat_1), (0.0, 0.0));
    }
}
