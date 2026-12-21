//! Strictly public-only `feat3` encoding, prefix legality, tactical selection, and
//! JSON text description for exposed opening mulligan (`ChoiceSchema::Set { min: 0, max: 2 }`).

use std::collections::{BTreeMap, HashMap};

use serde_json::{Value, json};
use tcg_core::{
    CardDefId, SeatId, ZoneId,
    choice::ChoiceSchema,
    observation::{ObservedCard, OpaqueHandle},
    random::RngSource,
};
use tcg_riftbound::setup::{MULLIGAN_ACTION, Opening, READY, SeatZone};

use super::{
    BridgeAction, CARD_ID_OFFSET, ChoiceMeta, LoadedPack, MAX_CANDIDATES, MAX_HISTORY,
    OPP_BELIEF_SLOTS, OppTrackerAlignment, PAD_CARD_ID, PublicHistoryEvent, PublicMatchContext,
    PublicObsFrame, RiftboundEnvSlot, encode_card_id,
    feat3::{
        PublicResourceSummary, TrackerCard, bit, encode_action_kind, norm, other_seat,
        rank_tracker_cards,
    },
};
use crate::{
    common::schema::{
        CAND_FEAT_DIM, DECK_TRACKER_FEAT_DIM, ENTITY_FEAT_DIM, HISTORY_FEAT_DIM, MAX_ENTITIES,
        RelEdgeType,
    },
    tactical_bot::select_mulligan_handles,
};

const MULLIGAN_MAX_SELECT: usize = 2;

/// Canonical strictly-increasing prefix legality for `ChoiceSchema::Set { min: 0, max: 2 }`.
pub(super) fn mulligan_prefix_legality(cand_count: usize, prefix: &[u16]) -> (Vec<bool>, bool) {
    let mut mask = vec![false; MAX_CANDIDATES];
    let count = cand_count.min(MAX_CANDIDATES);
    if prefix.len() > MULLIGAN_MAX_SELECT
        || prefix.windows(2).any(|pair| pair[0] >= pair[1])
        || prefix.iter().any(|&item| usize::from(item) >= count)
    {
        return (mask, false);
    }
    if prefix.len() < MULLIGAN_MAX_SELECT {
        let start = prefix.last().map_or(0, |&last| usize::from(last) + 1);
        for valid in &mut mask[start..count] {
            *valid = true;
        }
    }
    (mask, true)
}

/// Convert `select_mulligan_handles` into a canonical strictly-increasing `BridgeAction::Set`.
pub(super) fn select_tactical_mulligan<R: RngSource + Clone>(
    opening: &Opening<R>,
    pack: &LoadedPack,
    actor: SeatId,
    max_cost: u8,
) -> BridgeAction {
    let Some(view) = opening.observe(actor) else {
        return BridgeAction::Set(Vec::new());
    };
    let Some(hand_zone) = opening.zones().owned(actor, SeatZone::Hand) else {
        return BridgeAction::Set(Vec::new());
    };
    let handles = select_mulligan_handles(&view, pack, hand_zone, max_cost);
    let candidates = view.candidates().unwrap_or_default();
    let mut indices: Vec<u16> = candidates
        .iter()
        .take(MAX_CANDIDATES)
        .enumerate()
        .filter_map(|(idx, cand)| {
            cand.subject
                .is_some_and(|handle| handles.contains(&handle))
                .then_some(idx as u16)
        })
        .collect();
    indices.sort_unstable();
    indices.truncate(MULLIGAN_MAX_SELECT);
    BridgeAction::Set(indices)
}

/// Encode strictly seat-sanitized `feat3` public features during an opening mulligan step.
///
/// **ZERO-LEAK INVARIANT**: reads exclusively from `opening.observe(viewer)` and the public
/// pre-match decklists. Never touches opponent hand entities, deck orders, or reserve cards.
pub fn encode_opening_public<R: RngSource + Clone>(
    opening: &Opening<R>,
    pack: &LoadedPack,
    viewer: SeatId,
    game: PublicMatchContext<'_>,
    history: &[PublicHistoryEvent],
    out: &mut PublicObsFrame,
) -> OppTrackerAlignment {
    out.clear();
    let Some(view) = opening.observe(viewer) else {
        out.choice_meta = ChoiceMeta::terminal(None, false);
        return [None; OPP_BELIEF_SLOTS];
    };
    let zones = opening.zones();
    let opp = other_seat(viewer);
    let seats = [viewer, opp];

    // 1. Global features [136]
    let g = &mut out.global_feat;
    g[0] = 0.0; // Turn 0 (opening mulligan)
    g[1] = 0.0; // No active turn seat yet
    g[2] = 0.0; // No priority window yet
    g[3] = bit(game.starting_seat.unwrap_or(view.first) == viewer);
    // Two active battlefields exist and start uncontrolled (`+2 = 1.0`).
    for bf_idx in 0..zones.fields.len().min(3) {
        g[48 + bf_idx * 8 + 2] = 1.0;
    }
    for (i, seat) in seats.into_iter().enumerate() {
        for (j, (role, cap)) in [
            (SeatZone::Hand, 12),
            (SeatZone::Deck, 40),
            (SeatZone::RuneDeck, 12),
            (SeatZone::Trash, 40),
            (SeatZone::Banish, 20),
        ]
        .into_iter()
        .enumerate()
        {
            let count = zones
                .owned(seat, role)
                .and_then(|zone| view.zone_total(zone))
                .map_or(0, u32::from);
            g[124 + i * 6 + j] = norm(count, cap);
        }
    }

    // 2. Public entities: Tier 0 (viewer hand candidates), Tier 1 (battlefields), Tier 4 (legends + champions)
    let mut by_handle: HashMap<OpaqueHandle, usize> = HashMap::new();
    let mut slotted: Vec<(Option<ZoneId>, SeatId, SeatId, usize)> = Vec::new();
    let mut legends = [None; 2];

    let mut push_card = |card: &ObservedCard, category: usize, bf_slot: Option<usize>| {
        if let Some(&existing) = by_handle.get(&card.handle) {
            return Some(existing);
        }
        let slot = slotted.len();
        if slot == MAX_ENTITIES {
            return None;
        }
        let card_id = encode_card_id(card.definition);
        out.entity_card_id[slot] = card_id;
        out.entity_mask[slot] = true;
        let num = &mut out.entity_num_feat[slot * ENTITY_FEAT_DIM..][..ENTITY_FEAT_DIM];
        num[0] = bit(card.owner == viewer);
        num[1] = bit(card.controller == viewer);
        num[2 + category] = 1.0;
        if let Some(bf) = bf_slot {
            num[16 + bf] = 1.0;
        }
        num[19 + usize::from(card.orientation != READY)] = 1.0;
        let meta = pack.quick_meta(card.definition);
        if meta.is_unit {
            let might = f32::from(meta.might.min(24)) / 12.0;
            num[21] = might;
            num[22] = might;
            num[23] = 0.0;
            num[24] = might;
        }
        let kind = meta.type_category();
        if kind < 6 {
            num[25 + kind] = 1.0;
        }
        for keyword in 0..35_u8 {
            num[38 + usize::from(keyword)] = bit(card.keywords.contains(keyword));
        }
        if category == 3 && meta.is_legend {
            legends[usize::from(card.owner.index())].get_or_insert(slot);
        }
        by_handle.insert(card.handle, slot);
        slotted.push((
            Some(card.anchor.zone),
            card.owner,
            card.controller,
            category,
        ));
        Some(slot)
    };

    if let Some(hand_cards) = zones
        .owned(viewer, SeatZone::Hand)
        .and_then(|zone| view.cards_in(zone))
    {
        for card in hand_cards {
            push_card(card, 0, None);
        }
    }
    if let Some(bf_cards) = view.cards_in(zones.battlefield_cards) {
        for card in bf_cards {
            let bf_slot = usize::from(card.owner.index()).min(1);
            push_card(card, 10, Some(bf_slot));
        }
    }
    for (role, category) in [(SeatZone::Legend, 3), (SeatZone::Champion, 4)] {
        for seat in seats {
            if let Some(cards) = zones.owned(seat, role).and_then(|z| view.cards_in(z)) {
                for card in cards {
                    push_card(card, category, None);
                }
            }
        }
    }

    // Base edges (`SameZone` & `OwnerLegend`)
    for (src, &(zone_a, owner_a, ctrl_a, cat_a)) in slotted.iter().enumerate() {
        for (dst, &(zone_b, _, ctrl_b, cat_b)) in slotted.iter().enumerate() {
            if src == dst {
                continue;
            }
            if cat_a != 10
                && cat_b != 10
                && zone_a.is_some()
                && zone_a == zone_b
                && ctrl_a == ctrl_b
            {
                out.rel_edge_type[src * MAX_ENTITIES + dst] = RelEdgeType::SameZone as u8;
            }
        }
        if let Some(legend) = legends[usize::from(owner_a.index())]
            && src != legend
        {
            out.rel_edge_type[src * MAX_ENTITIES + legend] = RelEdgeType::OwnerLegend as u8;
        }
    }

    // 3. Choice meta [16] & candidates
    let candidates = view.candidates().unwrap_or_default();
    let schema = view
        .choice_schema()
        .unwrap_or(ChoiceSchema::Set { min: 0, max: 2 });
    let cand_len = candidates.len().min(MAX_CANDIDATES);
    out.choice_meta = ChoiceMeta::from_schema(schema, cand_len, viewer.index());
    if view.choice_schema().is_some() {
        let meta = out.choice_meta;
        out.choice_meta_feat[usize::from(meta.schema_kind)] = 1.0;
        out.choice_meta_feat[4..10].copy_from_slice(&[
            norm(u32::from(meta.min_items), 16),
            norm(u32::from(meta.max_items), 16),
            norm(meta.budget.max(0) as u32, 32),
            norm(meta.min_each.max(0) as u32, 16),
            norm(meta.max_each.max(0) as u32, 16),
            bit(meta.allow_unused),
        ]);
    }
    out.prompt_source_card_id = PAD_CARD_ID;
    out.prompt_source_ptr = -1;

    for (i, cand) in candidates.iter().take(cand_len).enumerate() {
        out.cand_mask[i] = true;
        out.cand_action_kind[i] = encode_action_kind(cand.kind);
        let src = cand
            .subject
            .and_then(|handle| by_handle.get(&handle).copied());
        let face_id = src.map_or(PAD_CARD_ID, |slot| out.entity_card_id[slot]);
        out.cand_card_id[i] = face_id;
        out.cand_src_ptr[i] = src.map_or(-1, |slot| slot as i16);
        out.cand_dst_ptr[i] = -1;
        let row = &mut out.cand_feat[i * CAND_FEAT_DIM..][..CAND_FEAT_DIM];
        row[3] = 1.0; // Special family (MULLIGAN_ACTION = 1)
        row[4] = 1.0; // None destination
        for flag in 0..8 {
            row[10 + flag] = bit(cand.flags & (1 << flag) != 0);
        }
        if let Some(def) = face_id.checked_sub(CARD_ID_OFFSET) {
            let meta = pack.quick_meta(CardDefId(u32::from(def)));
            row[18] = norm(u32::from(meta.energy), 12);
            row[19] = norm(u32::from(meta.power), 6);
            for domain in 0..6 {
                row[20 + domain] = bit(meta.power_domains & (1 << domain) != 0);
            }
        }
        row[27] = bit(src.is_some());
        row[28] = 0.0;
        row[30] = i as f32 / cand_len as f32;
        row[31] = 1.0;
    }

    // 4. Public history (at most the first seat's public mulligan count)
    for (i, event) in history.iter().rev().take(MAX_HISTORY).enumerate() {
        let own = event.actor_seat == viewer.index();
        out.history_mask[i] = true;
        out.history_action_kind[i] = encode_action_kind(event.action_kind);
        out.history_card_id[i] = if own {
            event.actor_card_def_idx
        } else {
            event.public_card_def_idx
        };
        let row = &mut out.history_feat[i * HISTORY_FEAT_DIM..][..HISTORY_FEAT_DIM];
        row[0] = bit(own);
        row[1] = 0.0;
        row[2] = norm(u32::from(event.phase_code), 8);
        row[5 + usize::from(event.schema_kind).min(3)] = 1.0;
        row[9] = 1.0; // None destination
        row[15] = norm(event.selected_count.min(8) as u32, 8);
    }

    // 5. Public deck tracker [48, 16] (identical untruncated denominator & sorting as feat3)
    let mut seen: [BTreeMap<CardDefId, u16>; 2] = std::array::from_fn(|_| BTreeMap::new());
    for seat in seats {
        for role in [SeatZone::Hand, SeatZone::Champion] {
            if let Some(cards) = zones.owned(seat, role).and_then(|z| view.cards_in(z)) {
                for card in cards {
                    *seen[usize::from(card.owner.index())]
                        .entry(card.definition)
                        .or_default() += 1;
                }
            }
        }
    }
    let zero_resources = PublicResourceSummary::default();
    let mut alignment = [None; OPP_BELIEF_SLOTS];
    for (i, seat) in seats.into_iter().enumerate() {
        let own = i == 0;
        let seat_index = usize::from(seat.index());
        let deck_count = zones
            .owned(seat, SeatZone::Deck)
            .and_then(|zone| view.zone_total(zone))
            .map_or(0, u32::from);
        let hand_count = zones
            .owned(seat, SeatZone::Hand)
            .and_then(|zone| view.zone_total(zone))
            .map_or(0, u32::from);
        let unknown = deck_count + if own { 0 } else { hand_count };
        if unknown == 0 {
            continue;
        }
        let (remaining, total) = rank_tracker_cards(
            &game.decks[seat_index].main_counts,
            &seen[seat_index],
            |definition| pack.quick_meta(definition),
            |card| zero_resources.can_afford_card(card, false),
        );
        for (index, entry) in remaining.into_iter().enumerate() {
            let slot = i * OPP_BELIEF_SLOTS + index;
            let TrackerCard {
                def,
                rem,
                orig,
                card,
                payable,
            } = entry;
            if !own {
                alignment[index] = Some(def);
            }
            out.deck_tracker_card_id[slot] = encode_card_id(def);
            out.deck_tracker_mask[slot] = true;
            out.deck_tracker_feat[slot * DECK_TRACKER_FEAT_DIM..][..DECK_TRACKER_FEAT_DIM]
                .copy_from_slice(&[
                    bit(own),
                    norm(u32::from(rem), 4),
                    f32::from(rem) / total as f32,
                    norm(u32::from(orig), 4),
                    0.0,
                    bit(card.is_reaction),
                    bit(card.is_hidden),
                    bit(card.is_spell),
                    norm(u32::from(card.energy), 12),
                    norm(u32::from(card.power), 6),
                    bit(payable),
                    bit(card.is_unit),
                    bit(card.is_gear),
                    f32::from(card.might.min(24)) / 12.0,
                    bit(!own && payable),
                    0.0,
                ]);
        }
    }
    alignment
}

/// Produce a strictly public JSON description during an exposed opening mulligan.
pub(super) fn describe_opening_slot<R: RngSource + Clone>(
    slot: &RiftboundEnvSlot,
    pack: &LoadedPack,
    opening: &Opening<R>,
    pending: (SeatId, u32),
) -> Result<String, String> {
    let (viewer, request_id) = pending;
    let view = opening
        .observe(viewer)
        .ok_or("opening observation unavailable")?;
    let zones = opening.zones();
    let seats = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()];
    let card_slug = |def: CardDefId| {
        pack.card_ids
            .get(def.0 as usize)
            .map_or("unknown", String::as_str)
    };
    let card_name = |def: CardDefId| {
        let body = pack.view.body;
        body.cards
            .get(def.0 as usize)
            .and_then(|card| body.strings.get(card.name.to_native() as usize))
            .map_or_else(|| card_slug(def), |name| name.as_str())
    };
    let describe_card = |card: &ObservedCard| {
        let meta = pack.quick_meta(card.definition);
        json!({
            "handle": card.handle.get(),
            "card_id": card_slug(card.definition),
            "name": card_name(card.definition),
            "zone_id": card.anchor.zone.0,
            "owner": card.owner.index(),
            "controller": card.controller.index(),
            "energy": meta.energy,
            "power": meta.power,
            "power_domains": meta.power_domains,
            "base_might": meta.might,
        })
    };
    let zone_cards = |zone: Option<ZoneId>| -> Vec<Value> {
        zone.and_then(|z| view.cards_in(z))
            .unwrap_or_default()
            .iter()
            .map(describe_card)
            .collect()
    };
    let seat_zones = seats.map(|seat| {
        let count = |kind| zones.owned(seat, kind).and_then(|z| view.zone_total(z));
        json!({
            "seat": seat.index(),
            "hand_count": count(SeatZone::Hand),
            "deck_count": count(SeatZone::Deck),
            "rune_deck_count": count(SeatZone::RuneDeck),
            "discard": [],
            "banish": [],
            "legend": zone_cards(zones.owned(seat, SeatZone::Legend)),
            "champion": zone_cards(zones.owned(seat, SeatZone::Champion)),
            "runes": [],
        })
    });
    let bf_cards = view.cards_in(zones.battlefield_cards).unwrap_or_default();
    let battlefields: Vec<_> = zones
        .fields
        .iter()
        .enumerate()
        .map(|(idx, &site)| {
            let face = bf_cards
                .iter()
                .find(|card| usize::from(card.owner.index()) == idx);
            json!({
                "zone_id": site.0,
                "name": face.map_or_else(|| format!("battlefield {}", site.0), |c| card_name(c.definition).to_owned()),
                "card_id": face.map(|c| card_slug(c.definition)),
                "handle": face.map(|c| c.handle.get()),
                "controller": Value::Null,
                "scored": [false, false],
            })
        })
        .collect();
    let hand_cards = zones
        .owned(viewer, SeatZone::Hand)
        .and_then(|z| view.cards_in(z))
        .unwrap_or_default();
    let hand: Vec<_> = hand_cards.iter().map(describe_card).collect();
    let candidates: Vec<_> = view
        .candidates()
        .unwrap_or_default()
        .iter()
        .enumerate()
        .map(|(idx, cand)| {
            let subject = cand
                .subject
                .and_then(|handle| hand_cards.iter().find(|c| c.handle == handle))
                .map(describe_card);
            json!({
                "idx": idx,
                "action_kind": "Mulligan",
                "kind_code": cand.kind,
                "subject": subject,
                "target": Value::Null,
                "destination": Value::Null,
            })
        })
        .collect();
    let (mask, can_stop) = mulligan_prefix_legality(candidates.len(), &[]);
    let next_indices: Vec<_> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &ok)| ok.then_some(i))
        .collect();
    let recent_history: Vec<_> = slot
        .history
        .iter()
        .rev()
        .take(MAX_HISTORY)
        .rev()
        .map(|event| {
            json!({
                "turn": event.turn,
                "actor_seat": event.actor_seat,
                "phase_code": event.phase_code,
                "action_kind": if event.action_kind == MULLIGAN_ACTION { "Mulligan" } else { "RuleChoice" },
                "kind_code": event.action_kind,
                "selected_count": event.selected_count,
            })
        })
        .collect();
    Ok(json!({
        "done": slot.done,
        "winner_seat": slot.winner_seat,
        "active_seat": viewer.index(),
        "request_id": request_id,
        "turn_seat": view.first.index(),
        "turn": 0,
        "phase": "Mulligan",
        "window": "Mulligan",
        "priority_seat": Value::Null,
        "starting_seat": slot.starting_seat.map(SeatId::index),
        "total_decisions": slot.total_decisions,
        "scores": [0, 0],
        "zones": seat_zones,
        "hand": hand,
        "board": [],
        "battlefields": battlefields,
        "chain": [],
        "showdown": Value::Null,
        "recent_history": recent_history,
        "choice_schema": {
            "kind": "Set",
            "min": 0,
            "max": MULLIGAN_MAX_SELECT,
            "candidate_count": candidates.len(),
        },
        "prompt_context": Value::Null,
        "candidates": candidates,
        "set_prefix_legality": {
            "next_indices": next_indices,
            "can_stop": can_stop,
        },
    })
    .to_string())
}

#[cfg(test)]
mod tests {
    use tcg_core::random::{Xoshiro256PlusPlus, shuffle};
    use tcg_riftbound::setup::{OpeningProgress, PreparedOpening};

    use super::*;
    use crate::{
        common::folding::FoldingConfig,
        riftbound::tests::real_pack_and_decks,
        riftbound::{adapter::RiftboundEnvPoolCore, pack_store::load_pack_and_decks},
    };

    #[test]
    fn mulligan_prefix_legality_enforces_strictly_increasing_zero_to_two_set() {
        let (mask, stop) = mulligan_prefix_legality(4, &[]);
        assert!(stop);
        assert_eq!(&mask[..6], &[true, true, true, true, false, false]);

        let (mask, stop) = mulligan_prefix_legality(4, &[1]);
        assert!(stop);
        assert_eq!(&mask[..5], &[false, false, true, true, false]);

        let (mask, stop) = mulligan_prefix_legality(4, &[1, 3]);
        assert!(stop);
        assert!(mask.iter().all(|&v| !v));

        // Out-of-order, duplicate, over-max, or out-of-range prefixes are rejected.
        for bad in [&[2, 1][..], &[1, 1], &[0, 1, 2], &[4]] {
            let (mask, stop) = mulligan_prefix_legality(4, bad);
            assert!(!stop, "{bad:?}");
            assert!(mask.iter().all(|&v| !v), "{bad:?}");
        }
    }

    #[test]
    fn v136_exposed_mulligan_is_zero_leak_under_opponent_hand_and_deck_permutation() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let (pack, decks) = load_pack_and_decks(&pack_path, &decks_dir).unwrap();
        let mut pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks_dir,
            1,
            true,
            FoldingConfig {
                expose_mulligan: true,
                record_trace: true,
                ..FoldingConfig::default()
            },
        )
        .unwrap();
        pool.reset_all_with_first(&[(0, 1, 20261208)], Some(SeatId::new(0).unwrap()))
            .unwrap();

        let slot = &pool.slots[0];
        let (actor, req_id) = slot.pending_mulligan.expect("first seat mulligan exposed");
        assert_eq!(actor, SeatId::new(0).unwrap());
        assert_eq!(req_id, 1);
        assert!(slot.opening.is_some() && slot.session.is_none());
        assert_eq!(slot.public_frame.choice_meta.schema_kind, 1); // Set
        assert_eq!(slot.public_frame.choice_meta.min_items, 0);
        assert_eq!(slot.public_frame.choice_meta.max_items, 2);
        assert_eq!(slot.public_frame.choice_meta.candidate_count, 4);
        assert_eq!(slot.public_frame.global_feat[3], 1.0); // starting_seat
        assert_eq!(
            slot.public_frame.cand_action_kind[..4],
            [MULLIGAN_ACTION; 4]
        );
        // Privileged frame must carry real opponent opening hand & top deck.
        assert!(slot.priv_frame.priv_mask[..4].iter().all(|&m| m));
        assert!(slot.priv_frame.belief_target.contains(&1.0));

        // Permute opponent's entire hidden hand + deck and confirm public bytes stay identical.
        let opening = slot.opening.as_ref().unwrap();
        let opp = other_seat(actor);
        let zones = opening.zones();
        let entities: Vec<_> = [SeatZone::Hand, SeatZone::Deck]
            .into_iter()
            .flat_map(|role| {
                opening
                    .world()
                    .members(zones.owned(opp, role).unwrap())
                    .unwrap()
            })
            .copied()
            .collect();
        let original: Vec<_> = entities
            .iter()
            .map(|&id| opening.world().entity(id).unwrap().definition)
            .collect();
        let mut permuted = original.clone();
        shuffle(&mut permuted, &mut Xoshiro256PlusPlus::from_seed(999)).unwrap();
        assert_ne!(permuted, original);
        let replacements: Vec<_> = entities.into_iter().zip(permuted).collect();
        let forked = opening
            .privacy_test_fork_with_definitions(&replacements)
            .unwrap();
        let mut perturbed_frame = PublicObsFrame::default();
        encode_opening_public(
            &forked,
            pack,
            actor,
            PublicMatchContext {
                starting_seat: slot.starting_seat,
                decks: [&decks[0], &decks[1]],
            },
            &slot.history,
            &mut perturbed_frame,
        );
        assert_eq!(
            slot.public_frame.to_audit_bytes(),
            perturbed_frame.to_audit_bytes()
        );

        // Public JSON description must also hide opponent hand identities.
        let text = pool.describe_public_slot(0).unwrap();
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["phase"], "Mulligan");
        assert_eq!(parsed["candidates"].as_array().unwrap().len(), 4);
        assert!(
            pool.validate_public_action(0, &BridgeAction::Set(vec![0, 2]))
                .is_ok()
        );
        assert!(
            pool.validate_public_action(0, &BridgeAction::Set(vec![0, 1, 2]))
                .is_err()
        );
        assert!(
            pool.validate_public_action(0, &BridgeAction::Option(0))
                .is_err()
        );

        // Step first seat mulligan [0, 2] -> advances to second seat mulligan.
        let st1 = pool.step_all(&[BridgeAction::Set(vec![0, 2])]).unwrap();
        assert!(!st1[0].done && st1[0].error.is_none());
        let (actor2, _) = pool.slots[0]
            .pending_mulligan
            .expect("second seat mulligan");
        assert_eq!(actor2, SeatId::new(1).unwrap());
        assert_eq!(pool.slots[0].public_frame.global_feat[3], 0.0);
        // Second seat sees public mulligan count (2) in history, never hidden faces.
        assert!(pool.slots[0].public_frame.history_mask[0]);
        assert_eq!(
            pool.slots[0].public_frame.history_action_kind[0],
            MULLIGAN_ACTION
        );
        assert_eq!(pool.slots[0].public_frame.history_card_id[0], PAD_CARD_ID);
        assert_eq!(pool.slots[0].public_frame.history_feat[15], 2.0 / 8.0);

        // Tactical bot selects canonical increasing mulligan indices and transitions into Duel.
        let acts = pool.select_tactical_actions(0.0, 0.0);
        assert!(matches!(acts[0], BridgeAction::Set(_)));
        assert!(pool.validate_public_action(0, &acts[0]).is_ok());
        let st2 = pool.step_all(&acts).unwrap();
        assert!(!st2[0].done && st2[0].error.is_none());
        assert!(pool.slots[0].opening.is_none());
        assert!(pool.slots[0].session.is_some());
        assert!(pool.slots[0].pending.is_some());
        assert_eq!(pool.slots[0].trace.len(), 2);

        // Verify exact equivalence against default (expose_mulligan=false) when tactical actions are used!
        let mut auto_pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks_dir,
            1,
            false,
            FoldingConfig {
                expose_mulligan: false,
                ..FoldingConfig::default()
            },
        )
        .unwrap();
        let mut exposed_pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks_dir,
            1,
            false,
            FoldingConfig {
                expose_mulligan: true,
                ..FoldingConfig::default()
            },
        )
        .unwrap();
        auto_pool
            .reset_all_with_first(&[(0, 1, 777)], Some(SeatId::new(0).unwrap()))
            .unwrap();
        exposed_pool
            .reset_all_with_first(&[(0, 1, 777)], Some(SeatId::new(0).unwrap()))
            .unwrap();
        for _ in 0..2 {
            let acts = exposed_pool.select_tactical_actions(0.0, 0.0);
            let res = exposed_pool.step_all(&acts).unwrap();
            assert!(!res[0].done && res[0].error.is_none());
        }
        assert!(exposed_pool.slots[0].session.is_some());
        // Both sessions must reach the exact same Turn 1 board/hand state!
        let auto_duel = auto_pool.slots[0].session.as_ref().unwrap().duel();
        let exp_duel = exposed_pool.slots[0].session.as_ref().unwrap().duel();
        assert_eq!(auto_duel.turn().turn(), exp_duel.turn().turn());
        assert_eq!(
            auto_pool.slots[0].public_frame.global_feat,
            exposed_pool.slots[0].public_frame.global_feat
        );
        assert_eq!(
            auto_pool.slots[0].public_frame.entity_card_id,
            exposed_pool.slots[0].public_frame.entity_card_id
        );
        assert_eq!(
            auto_pool.slots[0].public_frame.deck_tracker_card_id,
            exposed_pool.slots[0].public_frame.deck_tracker_card_id
        );
        // Verify SearchPosition cleanly rejects an active Opening mulligan slot.
        let mut mcts_pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks_dir,
            1,
            false,
            FoldingConfig {
                expose_mulligan: true,
                ..FoldingConfig::default()
            },
        )
        .unwrap();
        mcts_pool.reset_all(&[(0, 1, 777)]).unwrap();
        assert!(mcts_pool.search_positions(&[0]).is_err());
        // Also confirm raw Opening replay matches trace[0..2].
        let prepared = PreparedOpening::new(&pack.view, [&decks[0].spec, &decks[1].spec]).unwrap();
        let mut replay = prepared
            .start(
                Some(SeatId::new(0).unwrap()),
                Xoshiro256PlusPlus::from_seed(20261208),
            )
            .unwrap();
        for record in &pool.slots[0].trace[..2] {
            let OpeningProgress::Mulligan { actor, request_id } = replay.advance() else {
                panic!("expected mulligan");
            };
            assert_eq!(actor.index(), record.actor_seat);
            assert_eq!(request_id, record.request_id);
            let BridgeAction::Set(indices) = &record.action else {
                panic!("mulligan trace must be Set");
            };
            let view = replay.observe(actor).unwrap();
            let cands = view.candidates().unwrap();
            let handles: Vec<_> = indices
                .iter()
                .map(|&i| cands[usize::from(i)].subject.unwrap())
                .collect();
            replay.submit_mulligan(actor, request_id, &handles).unwrap();
        }
        assert!(replay.into_beginning().is_some());
    }

    #[test]
    fn v136_exposed_mulligan_runs_all_36_decks_into_duel_with_clean_history() {
        let Some((pack_path, decks_dir)) = real_pack_and_decks() else {
            return;
        };
        let mut pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks_dir,
            36,
            true,
            FoldingConfig {
                expose_mulligan: true,
                record_trace: true,
                ..FoldingConfig::default()
            },
        )
        .unwrap();
        let matchups: Vec<_> = (0..36).map(|i| (i, (i + 1) % 36, 500 + i as u64)).collect();
        pool.reset_all(&matchups).unwrap();
        assert!(
            pool.slots
                .iter()
                .all(|s| s.pending_mulligan.is_some() && !s.done)
        );
        // Step both mulligan decisions + 4 Duel decisions across all 36 tournament decks.
        for step in 0..6 {
            let acts = pool.select_tactical_actions(0.0, 0.0);
            if step < 2 {
                assert!(acts.iter().all(|a| matches!(a, BridgeAction::Set(_))));
            }
            let statuses = pool.step_all(&acts).unwrap();
            assert!(
                statuses.iter().all(|s| s.error.is_none()),
                "step {step}: {statuses:?}"
            );
        }
        assert!(
            pool.slots
                .iter()
                .all(|s| s.opening.is_none() && s.session.is_some())
        );
        let desc: Value = serde_json::from_str(&pool.describe_public_slot(0).unwrap()).unwrap();
        let history = desc["recent_history"].as_array().unwrap();
        assert_eq!(history[0]["action_kind"], "Mulligan");
        assert_eq!(history[1]["action_kind"], "Mulligan");
    }
}
