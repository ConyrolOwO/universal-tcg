//! Training-only privileged encoder for Asymmetric Actor-Critic and Belief supervision.
//!
//! **HARD PRIVACY BOUNDARY**:
//! This module is strictly forbidden from being called by inference, MCTS, or UI analysis
//! code paths. It inspects hidden zones (opponent hand, face-down concealed slots, and
//! top-4 main deck cards) solely to populate `PrivilegedObsFrame` for low-variance
//! Critic value targets and `BeliefHead` binary cross-entropy supervision.

use std::collections::BTreeMap;

use tcg_core::{CardDefId, SeatId, WorldState, ZoneId};
use tcg_riftbound::{
    duel::Duel,
    setup::{SeatZone, Zones},
};

use crate::common::schema::{
    CARD_ID_OFFSET, MAX_PRIV_TOKENS, OPP_BELIEF_SLOTS, PRIV_FEAT_DIM, PrivilegedObsFrame,
};

/// Encode hidden ground-truth tokens and the 24-slot opponent hand `belief_target`.
///
/// `opp_tracker_defs` must be the exact ordered list of up to 24 `CardDefId`s placed
/// into slots `24..48` of the public `deck_tracker` tensor so `belief_target[i]` aligns
/// 1-to-1 with `deck_tracker[24 + i]`.
pub fn encode_privileged<R: tcg_core::random::RngSource + Clone>(
    duel: &Duel<'_, R>,
    viewer: SeatId,
    opp_tracker_defs: &[Option<CardDefId>; OPP_BELIEF_SLOTS],
    out: &mut PrivilegedObsFrame,
) {
    out.clear();
    let world = duel.world();
    let zones = duel.zones();
    let opp = SeatId::new(1 - viewer.index()).unwrap_or(viewer);

    let mut cursor = 0_usize;
    let mut opp_hand_counts: BTreeMap<CardDefId, u16> = BTreeMap::new();

    // 1. Opponent real hand (up to 16 slots, hidden_kind = 0)
    if let Some(hand_zone) = zones.owned(opp, SeatZone::Hand)
        && let Some(members) = world.members(hand_zone)
    {
        for (slot_idx, &eid) in members.iter().take(16).enumerate() {
            if let Some(state) = world.entity(eid) {
                *opp_hand_counts.entry(state.definition).or_insert(0) += 1;
                if cursor < MAX_PRIV_TOKENS {
                    write_priv_token(out, cursor, state.definition, 0, slot_idx, 1.0);
                    cursor += 1;
                }
            }
        }
    }

    // 2. Hidden / concealed face-down slots across all private zones visible via `hidden_backs()`
    if let Some(view) = duel.observe(viewer) {
        let mut seen_private: Vec<ZoneId> = Vec::new();
        for back in view.hidden_backs() {
            if !seen_private.contains(&back.private_zone) {
                seen_private.push(back.private_zone);
            }
        }
        for private_zone in seen_private {
            if let Some(members) = world.members(private_zone) {
                for (slot_idx, &eid) in members.iter().enumerate() {
                    if cursor >= MAX_PRIV_TOKENS.min(24) {
                        break;
                    }
                    if let Some(state) = world.entity(eid) {
                        let kind = if state.controller == viewer { 1 } else { 2 };
                        write_priv_token(out, cursor, state.definition, kind, slot_idx, 1.0);
                        cursor += 1;
                    }
                }
            }
        }
    }

    // 3. Top-4 of viewer's main deck (hidden_kind = 3) and opponent's main deck (hidden_kind = 4)
    push_top_deck(world, zones, viewer, 3, 4, &mut cursor, out);
    push_top_deck(world, zones, opp, 4, 4, &mut cursor, out);

    // 4. Populate `belief_target[0..24]`: 1.0 if opponent currently holds >= 1 copy in hand
    for (slot_idx, maybe_def) in opp_tracker_defs.iter().enumerate() {
        if let Some(def) = maybe_def {
            let in_hand = opp_hand_counts.get(def).copied().unwrap_or(0);
            out.belief_target[slot_idx] = if in_hand > 0 { 1.0 } else { 0.0 };
        }
    }
}

fn push_top_deck(
    world: &WorldState,
    zones: Zones,
    seat: SeatId,
    kind: usize,
    limit: usize,
    cursor: &mut usize,
    out: &mut PrivilegedObsFrame,
) {
    let Some(deck_zone) = zones.owned(seat, SeatZone::Deck) else {
        return;
    };
    let Some(members) = world.members(deck_zone) else {
        return;
    };
    // Top of deck is at the back/front depending on convention; inspect last `limit` reversed
    // so index 0 corresponds to the immediate next draw.
    for (pos, &eid) in members.iter().rev().take(limit).enumerate() {
        if *cursor >= MAX_PRIV_TOKENS {
            break;
        }
        if let Some(state) = world.entity(eid) {
            write_priv_token(out, *cursor, state.definition, kind, pos, 1.0);
            *cursor += 1;
        }
    }
}

fn write_priv_token(
    out: &mut PrivilegedObsFrame,
    idx: usize,
    def: CardDefId,
    hidden_kind: usize,
    pos: usize,
    present: f32,
) {
    out.priv_card_id[idx] = CARD_ID_OFFSET.saturating_add(u16::try_from(def.0).unwrap_or(0));
    out.priv_mask[idx] = true;
    let base = idx * PRIV_FEAT_DIM;
    if hidden_kind < 6 {
        out.priv_feat[base + hidden_kind] = 1.0;
    }
    out.priv_feat[base + 6] = (pos as f32) / 16.0;
    out.priv_feat[base + 7] = present;
}
