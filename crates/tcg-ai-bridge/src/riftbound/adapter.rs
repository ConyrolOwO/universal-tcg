//! Public-only Riftbound feature encoder and Rayon-parallel `RiftboundEnvPoolCore`.
//!
//! **ZERO-LEAK INVARIANT**:
//! `encode_public` exclusively reads seat-sanitized `DuelObservation<'_>`, public
//! battlefield control, public resources and turn/score/chain metadata, public recent history, and
//! public decklists minus viewer-visible cards. It NEVER touches opponent hand entities,
//! opponent concealed faces, or unknown deck orders.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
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
use tcg_ir::{eval::ExprHost, vm::ChoiceAnswer};
use tcg_riftbound::{
    ballots::PriorityActionKind,
    duel::{
        Duel, DuelObservation, PriorityPrompt, RiftboundSession, SessionInput, SessionPhase,
        SessionProgress, SessionRequest,
    },
    priority::Window,
    resources::RuneDomain,
    setup::{OpeningProgress, PreparedOpening, READY, SeatZone, Zones},
    spells::SpellChainItem,
    turn::{EXHAUSTED, TurnPhase},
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
        pack_store::{CardQuickMeta, LoadedDeck, LoadedPack, load_pack_and_decks},
        privileged::encode_privileged,
    },
    tactical_bot::{
        PersonaSuite, TacticalPersona, select_mulligan_handles, select_tactical_action,
    },
};

mod search_position;

pub use search_position::SearchPosition;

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

const RUNE_DOMAIN_COUNT: usize = RuneDomain::ALL.len();

#[derive(Default)]
struct PublicResourceSummary {
    energy: u32,
    power: [u32; RUNE_DOMAIN_COUNT],
    wild_power: u32,
    rune_totals: [u32; RUNE_DOMAIN_COUNT],
    ready_runes: [u32; RUNE_DOMAIN_COUNT],
}

impl PublicResourceSummary {
    // Printed box affordability using ordinary rune actions. Timing, alternate
    // costs, discounts, Deflect and other supplemental rules may change a quote.
    fn can_afford(&self, energy: u32, power: u32, domain_mask: u8) -> bool {
        let available_energy = self
            .ready_runes
            .into_iter()
            .fold(self.energy, u32::saturating_add);
        if energy > available_energy {
            return false;
        }
        if power == 0 {
            return true;
        }
        let allowed_domains = (0..RUNE_DOMAIN_COUNT).filter(|&i| domain_mask & (1 << i) != 0);
        let mut affordable_power = self.wild_power;
        let mut has_domain = false;
        for i in allowed_domains {
            has_domain = true;
            // Native payment produces Energy before recycling, so one ready
            // rune can contribute to these two requirements in the same quote.
            affordable_power = affordable_power
                .saturating_add(self.power[i])
                .saturating_add(self.rune_totals[i]);
        }
        has_domain && power <= affordable_power
    }

    fn write_runes(&self, total_start: usize, ready_start: usize, global: &mut [f32]) {
        for d in 0..RUNE_DOMAIN_COUNT {
            global[total_start + d] = self.rune_totals[d] as f32 / 12.0;
            global[ready_start + d] = self.ready_runes[d] as f32 / 12.0;
        }
    }
}

fn public_resource_summary<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    zones: Zones,
    view: &DuelObservation<'_>,
    seat: SeatId,
) -> PublicResourceSummary {
    // Consult only ordinary public currency IDs, never rule-expression entity queries.
    let amount = |id| ExprHost::resource_amount(duel, seat, id).unwrap_or(0);
    let mut summary = PublicResourceSummary {
        energy: amount(pack.energy_resource),
        power: pack.power_resources.map(amount),
        wild_power: amount(pack.wild_resource),
        ..PublicResourceSummary::default()
    };
    if let Some(cards) = zones
        .owned(seat, SeatZone::Runes)
        .and_then(|zone| view.cards_in(zone))
    {
        for card in cards {
            if card.owner != seat
                || card.controller != seat
                || !matches!(card.orientation, READY | EXHAUSTED)
            {
                continue;
            }
            let domain_mask = pack.quick_meta(card.definition).rune_domain_mask;
            let domain = domain_mask.trailing_zeros() as usize;
            if domain_mask.is_power_of_two() && domain < RUNE_DOMAIN_COUNT {
                summary.rune_totals[domain] += 1;
                summary.ready_runes[domain] += u32::from(card.orientation == READY);
            }
        }
    }
    summary
}

/// Encode strictly public, seat-sanitized observation features into `out`.
///
/// Never reads hidden entities or unknown deck order!
pub fn encode_public<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    pack: &LoadedPack,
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
    let own_public_resources = public_resource_summary(duel, pack, zones, &view, viewer);
    let opp_public_resources = public_resource_summary(duel, pack, zones, &view, opp);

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
    out.global_feat[9] = own_public_resources.energy as f32 / 12.0;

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
    let score_track = duel.turn().scores();
    let showdown_site = duel
        .turn()
        .priority()
        .showdown()
        .map(|showdown| showdown.battlefield);
    for (bf_idx, field) in bf_controls.iter().take(3).enumerate() {
        bf_zone_to_slot.insert(field.site, bf_idx);
        let base = 40 + bf_idx * 4;
        out.global_feat[base] = 1.0; // battlefield exists
        match field.controller {
            Some(c) if c == viewer => out.global_feat[base + 1] = 1.0,
            Some(_) => out.global_feat[base + 2] = 1.0,
            None => out.global_feat[base + 3] = 1.0,
        }
        // Retain both per-seat score flags in one previously unused scalar.
        let own_scored = u8::from(score_track.has_scored(viewer, field.site).unwrap_or(false));
        let opp_scored = u8::from(score_track.has_scored(opp, field.site).unwrap_or(false));
        out.global_feat[[30, 31, 39][bf_idx]] = f32::from(own_scored + 2 * opp_scored) / 3.0;
        out.global_feat[52 + bf_idx] = f32::from(u8::from(showdown_site == Some(field.site)));
    }

    // Six domains in rules order: Body, Calm, Chaos, Fury, Mind, and Order.
    for (d, power) in own_public_resources.power.into_iter().enumerate() {
        out.global_feat[64 + d] = power as f32 / 6.0;
    }
    own_public_resources.write_runes(70, 76, &mut out.global_feat);
    opp_public_resources.write_runes(82, 88, &mut out.global_feat);

    // --- 2–3. Public entities, complete deck tally, and relations ---
    let mut listed_zones = HashSet::new();
    let mut zone = |id: ZoneId, category, battlefield| {
        if !listed_zones.insert(id) {
            return None;
        }
        Some(VisibleZone {
            id,
            category,
            battlefield,
            cards: view.cards_in(id)?,
        })
    };
    let seats = [viewer, opp];
    let mut ordered_zones = Vec::with_capacity(15);
    for (slot, field) in bf_controls.iter().take(3).enumerate() {
        ordered_zones.extend(zone(field.site, 8, Some(slot)));
    }
    for (kind, category) in [(SeatZone::Chain, 7), (SeatZone::Base, 1)] {
        for seat in seats {
            ordered_zones.extend(
                zones
                    .owned(seat, kind)
                    .and_then(|id| zone(id, category, None)),
            );
        }
    }
    ordered_zones.extend(
        zones
            .owned(viewer, SeatZone::Hand)
            .and_then(|id| zone(id, 0, None)),
    );
    let before_backs = ordered_zones.len();
    for seat in seats {
        for (kind, category) in [(SeatZone::Legend, 3), (SeatZone::Champion, 4)] {
            ordered_zones.extend(
                zones
                    .owned(seat, kind)
                    .and_then(|id| zone(id, category, None)),
            );
        }
    }
    for seat in seats {
        ordered_zones.extend(
            zones
                .owned(seat, SeatZone::Runes)
                .and_then(|id| zone(id, 2, None)),
        );
    }
    let discard_zones = seats.map(|seat| {
        [(SeatZone::Trash, 5), (SeatZone::Banish, 6)].map(|(kind, category)| {
            zones
                .owned(seat, kind)
                .and_then(|id| zone(id, category, None))
        })
    });
    let normal_zones = ordered_zones
        .iter()
        .chain(discard_zones.iter().flatten().flatten());

    let mut visible_counts: [BTreeMap<CardDefId, u16>; 2] = [BTreeMap::new(), BTreeMap::new()];
    for zone in normal_zones.clone() {
        for card in zone.cards {
            let owner = usize::from(card.owner.index()).min(1);
            *visible_counts[owner].entry(card.definition).or_default() += 1;
        }
    }

    let mut pinned = HashSet::new();
    if let Some(candidates) = view.candidates() {
        for candidate in candidates.iter().take(MAX_CANDIDATES) {
            pinned.extend([candidate.subject, candidate.target].into_iter().flatten());
        }
    }
    let mut entities = EntitySlots {
        viewer,
        frame: out,
        locations: Vec::with_capacity(MAX_ENTITIES),
        by_handle: HashMap::with_capacity(MAX_ENTITIES),
    };
    let mut overflow_faces = HashMap::new();
    for zone in normal_zones {
        for card in zone.cards {
            if pinned.contains(&card.handle) {
                entities.pin(card, *zone, &mut overflow_faces);
            }
        }
    }

    // A request can also refer to viewer-visible cards elsewhere (e.g. an inspected
    // deck card). Include only its projected candidates, without counting the zone
    // as a deck exit or reading any authoritative hidden card data.
    if pinned.len() > entities.by_handle.len() + overflow_faces.len() {
        for id in (0..world.zone_count()).map(ZoneId) {
            if listed_zones.contains(&id) {
                continue;
            }
            if let Some(cards) = view.cards_in(id) {
                let outside = VisibleZone {
                    id,
                    category: 12,
                    battlefield: None,
                    cards,
                };
                for card in cards {
                    if pinned.contains(&card.handle) {
                        entities.pin(card, outside, &mut overflow_faces);
                    }
                }
            }
        }
    }

    let backs = view.hidden_backs().map(|back| {
        (
            back.site,
            back.actor,
            bf_zone_to_slot.get(&back.site).copied(),
        )
    });
    entities.fill_tactical(
        &ordered_zones[..before_backs],
        backs,
        &ordered_zones[before_backs..],
    );

    let mut piles = discard_zones.map(newest_pile_cards);
    while !entities.is_full() {
        let mut added = false;
        for pile in &mut piles {
            if entities.is_full() {
                break;
            }
            if let Some((zone, card)) =
                pile.find(|(_, card)| !entities.by_handle.contains_key(&card.handle))
            {
                entities.push(card, zone);
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    entities.write_relations();
    entities.write_visible_details(duel, pack);
    let handle_to_slot = entities.by_handle;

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
        let seat = if is_own { viewer } else { opp };
        let resources = if is_own {
            &own_public_resources
        } else {
            &opp_public_resources
        };
        let remaining = rank_tracker_cards(
            &deck.main_counts,
            seen,
            |def| pack.quick_meta(def),
            |card| {
                card.has_printed_cost
                    && resources.can_afford(
                        u32::from(card.energy),
                        u32::from(card.power),
                        card.power_domains,
                    )
            },
        );
        let denom = f32::from(total_unknown.max(1));
        let target_deck_zone = zones.owned(seat, SeatZone::Deck);
        for (i, row) in remaining.into_iter().enumerate() {
            let TrackerCard {
                def,
                rem,
                orig,
                card,
                payable,
            } = row;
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
            out.deck_tracker_feat[base + 5] = f32::from(u8::from(card.is_reaction));
            out.deck_tracker_feat[base + 6] = f32::from(u8::from(card.is_hidden));
            out.deck_tracker_feat[base + 7] = f32::from(u8::from(card.is_spell));
            out.deck_tracker_feat[base + 8] = f32::from(card.energy.min(12)) / 12.0;
            out.deck_tracker_feat[base + 9] = f32::from(card.power.min(6)) / 6.0;
            out.deck_tracker_feat[base + 10] = f32::from(u8::from(payable));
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
    out.global_feat[94] = (out.choice_meta.min_each as f32) / 16.0;
    out.global_feat[95] = (out.choice_meta.max_each as f32) / 16.0;

    if let Some(cands) = view.candidates() {
        for (c_idx, cand) in cands.iter().take(MAX_CANDIDATES).enumerate() {
            write_candidate(c_idx, cand, &view, &handle_to_slot, &overflow_faces, out);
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

    opp_alignment
}

struct TrackerCard {
    def: CardDefId,
    rem: u16,
    orig: u16,
    card: CardQuickMeta,
    payable: bool,
}

fn rank_tracker_cards(
    deck: &BTreeMap<CardDefId, u16>,
    seen: &BTreeMap<CardDefId, u16>,
    card_meta: impl Fn(CardDefId) -> CardQuickMeta,
    can_pay: impl Fn(CardQuickMeta) -> bool,
) -> Vec<TrackerCard> {
    let mut cards: Vec<_> = deck
        .iter()
        .filter_map(|(&def, &orig)| {
            let rem = orig.saturating_sub(seen.get(&def).copied().unwrap_or(0));
            (rem > 0).then(|| {
                let card = card_meta(def);
                TrackerCard {
                    def,
                    rem,
                    orig,
                    card,
                    payable: can_pay(card),
                }
            })
        })
        .collect();
    cards.sort_unstable_by_key(|row| {
        let priority = if row.card.is_reaction {
            3
        } else if row.card.is_hidden {
            2
        } else {
            u8::from(row.card.is_spell)
        };
        (std::cmp::Reverse((priority, row.payable, row.rem)), row.def)
    });
    cards.truncate(OPP_BELIEF_SLOTS);
    cards
}

#[derive(Clone, Copy)]
struct VisibleZone<'a> {
    id: ZoneId,
    category: usize,
    battlefield: Option<usize>,
    cards: &'a [ObservedCard],
}

/// Visit the two piles for one seat in alternating order, newest first within each.
fn newest_pile_cards<'a>(
    piles: [Option<VisibleZone<'a>>; 2],
) -> impl Iterator<Item = (VisibleZone<'a>, &'a ObservedCard)> {
    let depth = piles
        .iter()
        .flatten()
        .map(|pile| pile.cards.len())
        .max()
        .unwrap_or(0);
    (0..depth).flat_map(move |offset| {
        piles
            .into_iter()
            .flatten()
            .filter_map(move |pile| pile.cards.iter().rev().nth(offset).map(|card| (pile, card)))
    })
}

struct EntitySlots<'a> {
    viewer: SeatId,
    frame: &'a mut PublicObsFrame,
    locations: Vec<(ZoneId, SeatId, bool)>,
    by_handle: HashMap<OpaqueHandle, usize>,
}

#[derive(Clone, Copy)]
struct VisibleEntity {
    object: Option<EntityRef>,
    owner: SeatId,
    card: CardQuickMeta,
}

impl EntitySlots<'_> {
    fn is_full(&self) -> bool {
        self.locations.len() == MAX_ENTITIES
    }

    fn fill_tactical(
        &mut self,
        before_backs: &[VisibleZone<'_>],
        backs: impl Iterator<Item = (ZoneId, SeatId, Option<usize>)>,
        after_backs: &[VisibleZone<'_>],
    ) {
        for zone in before_backs {
            self.fill(*zone);
        }
        for (site, actor, battlefield) in backs {
            if self.is_full() {
                break;
            }
            self.push_back(site, actor, battlefield);
        }
        for zone in after_backs {
            self.fill(*zone);
        }
    }

    fn fill(&mut self, zone: VisibleZone<'_>) {
        for card in zone.cards {
            if self.is_full() {
                break;
            }
            self.push(card, zone);
        }
    }

    fn pin(
        &mut self,
        card: &ObservedCard,
        zone: VisibleZone<'_>,
        overflow: &mut HashMap<OpaqueHandle, u16>,
    ) {
        if self.is_full() {
            // The fixed frame can represent at most 96 distinct endpoints.
            // Keep the projected face for candidates with no slot left.
            if !self.by_handle.contains_key(&card.handle) {
                overflow
                    .entry(card.handle)
                    .or_insert_with(|| encode_card_id(card.definition));
            }
        } else {
            self.push(card, zone);
        }
    }

    fn push(&mut self, card: &ObservedCard, zone: VisibleZone<'_>) {
        let std::collections::hash_map::Entry::Vacant(handle) = self.by_handle.entry(card.handle)
        else {
            return;
        };
        let idx = self.locations.len();
        handle.insert(idx);
        self.locations
            .push((zone.id, card.controller, zone.battlefield.is_some()));
        self.frame.entity_card_id[idx] = encode_card_id(card.definition);
        self.frame.entity_mask[idx] = true;
        let base = idx * ENTITY_FEAT_DIM;
        let features = &mut self.frame.entity_num_feat;
        features[base] = f32::from(u8::from(card.owner == self.viewer));
        features[base + 1] = f32::from(u8::from(card.controller == self.viewer));
        if zone.category < 12 {
            features[base + 2 + zone.category] = 1.0;
        }
        if let Some(slot) = zone.battlefield {
            features[base + 14 + slot] = 1.0;
        }
        features[base + 18] = f32::from(u8::from(card.orientation == 0));
        features[base + 19] = f32::from(u8::from(card.orientation != 0));
        for kw in 0..16_u8 {
            if card.keywords.contains(kw) {
                features[base + 20 + usize::from(kw)] = 1.0;
            }
        }
    }

    fn push_back(&mut self, site: ZoneId, actor: SeatId, battlefield: Option<usize>) {
        let idx = self.locations.len();
        self.locations.push((site, actor, battlefield.is_some()));
        self.frame.entity_card_id[idx] = HIDDEN_BACK_CARD_ID;
        self.frame.entity_mask[idx] = true;
        let base = idx * ENTITY_FEAT_DIM;
        let features = &mut self.frame.entity_num_feat;
        features[base] = f32::from(u8::from(actor == self.viewer));
        features[base + 1] = f32::from(u8::from(actor == self.viewer));
        features[base + 2 + 9] = 1.0;
        if let Some(slot) = battlefield {
            features[base + 14 + slot] = 1.0;
        }
    }

    fn write_relations(&mut self) {
        for (i, &(zi, ci, bfi)) in self.locations.iter().enumerate() {
            for (j, &(zj, cj, bfj)) in self.locations.iter().enumerate() {
                if i == j || zi != zj {
                    continue;
                }
                let edge = if bfi && bfj {
                    if ci == cj {
                        RelEdgeType::SameBattlefield
                    } else {
                        RelEdgeType::ContestOpponent
                    }
                } else {
                    RelEdgeType::SameZone
                };
                self.frame.rel_edge_type[i * MAX_ENTITIES + j] = edge as u8;
            }
        }
    }

    fn write_visible_details<R: RngSource + Clone>(
        &mut self,
        duel: &Duel<'_, R>,
        pack: &LoadedPack,
    ) {
        let mut visible = [None; MAX_ENTITIES];
        let opponent = SeatId::new(self.viewer.index() ^ 1).unwrap();
        let zones = duel.zones();
        let bases = [self.viewer, opponent].map(|seat| zones.owned(seat, SeatZone::Base));
        let mut legends = [None; 2];
        for (&handle, &slot) in &self.by_handle {
            // Backs have no projected handle. Only a face already in this frame may
            // contribute a definition or authorize object-level queries.
            let Some(definition) = self.frame.entity_card_id[slot].checked_sub(CARD_ID_OFFSET)
            else {
                continue;
            };
            let card = pack.quick_meta(CardDefId(u32::from(definition)));
            let features =
                &mut self.frame.entity_num_feat[slot * ENTITY_FEAT_DIM..][..ENTITY_FEAT_DIM];
            let owner = if features[0] == 1.0 {
                self.viewer
            } else {
                opponent
            };
            let (zone, _, battlefield) = self.locations[slot];
            let object = duel.visible_choice_entity(self.viewer, handle);
            let base_might = i32::from(card.might);
            let mut might = base_might;
            let mut damage = 0;
            if card.is_unit
                && (battlefield || bases.contains(&Some(zone)))
                && let Some(unit) = object
            {
                might = pack
                    .might_stat
                    .and_then(|stat| duel.derived_stat(unit, stat))
                    .unwrap_or(base_might);
                damage = pack
                    .damage_counter
                    .and_then(|counter| duel.counter(unit, counter))
                    .unwrap_or(0);
            }
            write_entity_numbers(features, card, might, damage);
            visible[slot] = Some(VisibleEntity {
                object,
                owner,
                card,
            });
            if card.is_legend && zones.owned(owner, SeatZone::Legend) == Some(zone) {
                let legend: &mut Option<usize> = &mut legends[usize::from(owner.index())];
                *legend = Some(legend.map_or(slot, |earlier| earlier.min(slot)));
            }
        }

        let mut by_object = HashMap::with_capacity(self.by_handle.len());
        for (slot, entity) in visible.into_iter().enumerate() {
            let Some(entity) = entity else {
                continue;
            };
            if let Some(legend) = legends[usize::from(entity.owner.index())] {
                self.write_edge(slot, legend, RelEdgeType::OwnerLegend);
            }
            if let Some(object) = entity.object {
                by_object.insert(object, slot);
            }
        }

        for entry in duel.turn().priority().chain() {
            let Some(source) = entry
                .payload
                .physical_card()
                .and_then(|object| by_object.get(&object))
            else {
                continue;
            };
            if let Some(item) = entry.payload.finalized(entry.id, entry.controller) {
                for target in item.declared_objects {
                    if let Some(&target) = by_object.get(target) {
                        self.write_edge(*source, target, RelEdgeType::ChainTargets);
                    }
                }
            }
        }

        if let Some(attached) = pack.attached_relation {
            for (gear_slot, gear) in visible.into_iter().enumerate() {
                let Some(gear) = gear
                    .filter(|entity| entity.card.is_gear)
                    .and_then(|entity| entity.object)
                else {
                    continue;
                };
                for (host_slot, host) in visible.into_iter().enumerate() {
                    if let Some(host) = host.and_then(|entity| entity.object)
                        && duel.related(attached, gear, host) == Some(true)
                    {
                        self.write_edge(gear_slot, host_slot, RelEdgeType::AttachedTo);
                        self.write_edge(host_slot, gear_slot, RelEdgeType::AttachedTo);
                    }
                }
            }
        }
        // Linked Banish's source-to-card ledger has no viewer-authorized projection.
        // Its replay ballot exposes card choices, but cannot authenticate the link's source.
    }

    fn write_edge(&mut self, source: usize, target: usize, edge: RelEdgeType) {
        if source != target {
            self.frame.rel_edge_type[source * MAX_ENTITIES + target] = edge as u8;
        }
    }
}

fn write_entity_numbers(features: &mut [f32], card: CardQuickMeta, might: i32, damage: i32) {
    if card.is_unit {
        features[36] = might as f32 / 12.0;
        features[37] = f32::from(card.might) / 12.0;
        features[38] = damage as f32 / 12.0;
        features[39] = might.saturating_sub(damage) as f32 / 12.0;
    }
    for (value, enabled) in features[40..46].iter_mut().zip([
        card.is_unit,
        card.is_spell,
        card.is_gear,
        card.is_rune,
        card.is_legend,
        card.is_battlefield,
    ]) {
        *value = f32::from(u8::from(enabled));
    }
}

fn write_candidate(
    idx: usize,
    cand: &CandidateAction,
    view: &DuelObservation<'_>,
    handle_to_slot: &HashMap<OpaqueHandle, usize>,
    overflow_faces: &HashMap<OpaqueHandle, u16>,
    out: &mut PublicObsFrame,
) {
    out.cand_mask[idx] = true;
    let src_slot = cand.subject.and_then(|h| handle_to_slot.get(&h).copied());
    let dst_slot = cand.target.and_then(|h| handle_to_slot.get(&h).copied());
    out.cand_src_ptr[idx] = src_slot.map(|s| s as i16).unwrap_or(-1);
    out.cand_dst_ptr[idx] = dst_slot.map(|s| s as i16).unwrap_or(-1);
    let projected_face = |handle| {
        handle_to_slot
            .get(&handle)
            .map(|&s| out.entity_card_id[s])
            .or_else(|| overflow_faces.get(&handle).copied())
    };
    if let Some(face) = cand
        .subject
        .and_then(projected_face)
        .or_else(|| cand.target.and_then(projected_face))
    {
        out.cand_card_id[idx] = face;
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
#[derive(Clone)]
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

    fn set_prefix_legality(&self, prefix: &[u16]) -> (Vec<bool>, bool) {
        if !self.done
            && let (Some(session), Some(request)) = (&self.session, self.pending)
        {
            return session.set_prefix_legality(request, prefix, MAX_CANDIDATES);
        }
        (vec![false; MAX_CANDIDATES], false)
    }
}

/// Rayon-parallel environment pool for Riftbound V136 tournament matches.
pub struct RiftboundEnvPoolCore {
    pub pack: &'static LoadedPack,
    pub decks: Arc<[LoadedDeck]>,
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
            decks: decks.into(),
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
        let pack = self.pack;
        let decks = &self.decks;
        let folding = self.folding;
        let enable_priv = self.enable_privileged;
        let max_dec = self.max_decisions_per_game;

        let statuses: Vec<StepStatus> = self
            .slots
            .par_iter_mut()
            .zip(actions.par_iter())
            .map(|(slot, action)| {
                step_single_slot(slot, pack, decks, action, folding, enable_priv, max_dec)
            })
            .collect();
        Ok(statuses)
    }

    /// Gather all public observation frames into a contiguous batch.
    pub fn observe_public_batch(&self) -> PublicObsBatch {
        PublicObsBatch::from_frame_refs(self.slots.iter().map(|s| &s.public_frame))
    }

    /// Gather the requested public observations in caller order.
    pub fn observe_public_slots(&self, slot_ids: &[usize]) -> Result<PublicObsBatch, String> {
        let frames = slot_ids
            .iter()
            .map(|&id| {
                self.slots
                    .get(id)
                    .map(|slot| &slot.public_frame)
                    .ok_or_else(|| format!("slot index out of range: {id}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PublicObsBatch::from_frame_refs(frames.into_iter()))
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
        Ok(slot.set_prefix_legality(prefix))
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
            let _ = advance_and_fold(slot, pack, decks, folding, enable_priv, max_dec);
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
            event.actor_card_def_idx = encode_card_id(state.definition);
        }
    }
    Some((event, source))
}

fn encode_card_id(definition: CardDefId) -> u16 {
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
                .then(|| encode_card_id(card.definition))
        })
}

fn step_single_slot(
    slot: &mut RiftboundEnvSlot,
    pack: &LoadedPack,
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

    advance_and_fold(slot, pack, decks, folding, enable_priv, max_dec)
}

fn decision_cap(
    slot: &mut RiftboundEnvSlot,
    max_dec: u32,
    folded_steps: u32,
) -> Option<StepStatus> {
    if slot.total_decisions < max_dec {
        return None;
    }
    slot.done = true;
    slot.winner_seat = None;
    slot.public_frame.choice_meta = ChoiceMeta::terminal(None, false);
    Some(StepStatus {
        done: true,
        winner_seat: None,
        folded_steps,
        total_decisions: slot.total_decisions,
        reward_seat_0: 0.0,
        reward_seat_1: 0.0,
        error: None,
    })
}

fn forced_action<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
) -> Option<BridgeAction> {
    let view = session.observe(request.actor)?;
    let (schema, len) = extract_choice_info(&view, Some(request));
    try_fold_forced(schema, len).filter(|action| match action {
        BridgeAction::Set(items) | BridgeAction::Ordered(items) => {
            session
                .set_prefix_legality(request, items, MAX_CANDIDATES)
                .1
        }
        _ => true,
    })
}

fn advance_and_fold(
    slot: &mut RiftboundEnvSlot,
    pack: &LoadedPack,
    decks: &[LoadedDeck],
    folding: FoldingConfig,
    enable_priv: bool,
    max_dec: u32,
) -> StepStatus {
    let mut folded_steps = 0_u32;
    loop {
        if let Some(status) = decision_cap(slot, max_dec, folded_steps) {
            return status;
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
                let folded_act = (folding.fold_forced_single
                    && folded_steps < folding.max_consecutive_folds)
                    .then(|| forced_action(session, req))
                    .flatten();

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
                    pack,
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
mod deck_tracker_tests {
    use super::{
        BTreeMap, CardDefId, CardQuickMeta, ENTITY_FEAT_DIM, OPP_BELIEF_SLOTS, rank_tracker_cards,
        write_entity_numbers,
    };

    #[test]
    fn tracker_retains_singleton_interactions_and_breaks_ties_deterministically() {
        let main: BTreeMap<_, _> = (0..30)
            .rev()
            .map(|id| (CardDefId(id), 3))
            .chain((30..34).map(|id| (CardDefId(id), 1)))
            .collect();
        let seen = BTreeMap::from([(CardDefId(33), 1)]);
        let rank = || {
            rank_tracker_cards(
                &main,
                &seen,
                |def| CardQuickMeta {
                    energy: u8::from(def == CardDefId(0)) * 2,
                    is_reaction: def == CardDefId(30),
                    is_hidden: def == CardDefId(31),
                    is_spell: matches!(def.0, 30 | 32 | 33),
                    ..CardQuickMeta::default()
                },
                |card| card.energy <= 1,
            )
            .into_iter()
            .map(|row| (row.def, row.rem))
            .collect::<Vec<_>>()
        };
        let rows = rank();
        assert_eq!(rows.len(), OPP_BELIEF_SLOTS);
        assert_eq!(
            &rows[..3],
            &[(CardDefId(30), 1), (CardDefId(31), 1), (CardDefId(32), 1)]
        );
        assert_eq!(rows[3], (CardDefId(1), 3));
        assert_eq!(rows[OPP_BELIEF_SLOTS - 1], (CardDefId(21), 3));
        assert_eq!(rows, rank());
    }

    #[test]
    fn visible_entity_stats_fill_only_the_reserved_channels() {
        let mut features = [0.0; ENTITY_FEAT_DIM];
        features[14] = 1.0;
        write_entity_numbers(
            &mut features,
            CardQuickMeta {
                might: 4,
                is_unit: true,
                ..CardQuickMeta::default()
            },
            6,
            2,
        );
        assert_eq!(features[14], 1.0);
        assert_eq!(
            &features[36..40],
            &[6.0 / 12.0, 4.0 / 12.0, 2.0 / 12.0, 4.0 / 12.0]
        );
        assert_eq!(&features[40..48], &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use tcg_core::observation::SpatialAnchor;
    use tcg_riftbound::resources::RuneActionKind;

    use super::{
        BridgeAction, CardDefId, ENTITY_FEAT_DIM, EntitySlots, FoldingConfig, HIDDEN_BACK_CARD_ID,
        HashMap, MAX_ENTITIES, ObservedCard, OpaqueHandle, PublicObsFrame, PublicResourceSummary,
        RelEdgeType, RiftboundEnvPoolCore, RiftboundEnvSlot, RuneDomain, SeatId, SeatZone,
        VisibleZone, ZoneId, decision_cap, encode_card_id,
    };

    #[test]
    fn public_printed_affordability_uses_energy_and_compatible_power() {
        let body = RuneDomain::Body as usize;
        let calm = RuneDomain::Calm as usize;
        let mut resources = PublicResourceSummary {
            energy: 1,
            wild_power: 1,
            ..PublicResourceSummary::default()
        };
        resources.power[body] = 1;
        resources.rune_totals[body] = 2;
        resources.ready_runes[body] = 1;
        resources.rune_totals[calm] = 1;
        resources.ready_runes[calm] = 1;

        assert!(resources.can_afford(3, 4, 1 << body));
        assert!(resources.can_afford(3, 5, (1 << body) | (1 << calm)));
        assert!(!resources.can_afford(4, 0, 0));
        assert!(!resources.can_afford(3, 3, 1 << calm));
        assert!(!resources.can_afford(0, 1, 0));
    }

    #[test]
    fn global_features_track_native_exhaust_and_recycle() {
        let Some(pack_path) = std::env::var_os("TCG_PACK_PATH").map(PathBuf::from) else {
            return;
        };
        let decks = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../decks/reference/tournament");
        let mut pool = RiftboundEnvPoolCore::new(
            &pack_path,
            &decks,
            1,
            false,
            FoldingConfig {
                fold_forced_single: false,
                ..FoldingConfig::default()
            },
        )
        .expect("signed pack loads");
        pool.reset_all(&[(0, 1, 20261206)]).unwrap();
        let before = pool.slots[0].public_frame.global_feat;
        let first_actor = pool.slots[0].pending.unwrap().actor;
        let (exhaust, handle, domain) = {
            let session = pool.slots[0].session.as_ref().unwrap();
            let view = session.observe(first_actor).unwrap();
            let (index, candidate) = view
                .candidates()
                .unwrap()
                .iter()
                .enumerate()
                .find(|(_, candidate)| candidate.kind == RuneActionKind::Exhaust as u16)
                .expect("the opening actor can exhaust a ready rune");
            let handle = candidate.subject.unwrap();
            let runes = session
                .duel()
                .zones()
                .owned(first_actor, SeatZone::Runes)
                .unwrap();
            let card = view
                .cards_in(runes)
                .unwrap()
                .iter()
                .find(|card| card.handle == handle)
                .unwrap();
            let mask = pool.pack.quick_meta(card.definition).rune_domain_mask;
            assert!(mask.is_power_of_two());
            (
                u16::try_from(index).unwrap(),
                handle,
                mask.trailing_zeros() as usize,
            )
        };
        let status = pool.step_all(&[BridgeAction::Option(exhaust)]).unwrap();
        assert!(!status[0].done && status[0].error.is_none());
        assert_eq!(pool.slots[0].pending.unwrap().actor, first_actor);
        let exhausted = pool.slots[0].public_frame.global_feat;
        assert!((exhausted[9] - before[9] - 1.0 / 12.0).abs() < 1e-6);
        assert!((exhausted[76 + domain] - before[76 + domain] + 1.0 / 12.0).abs() < 1e-6);
        let recycle = {
            let session = pool.slots[0].session.as_ref().unwrap();
            let view = session.observe(first_actor).unwrap();
            view.candidates()
                .unwrap()
                .iter()
                .position(|candidate| {
                    candidate.kind == RuneActionKind::Recycle as u16
                        && candidate.subject == Some(handle)
                })
                .expect("the exhausted rune remains recyclable")
        };
        let status = pool
            .step_all(&[BridgeAction::Option(u16::try_from(recycle).unwrap())])
            .unwrap();
        assert!(!status[0].done && status[0].error.is_none());
        let recycled = pool.slots[0].public_frame.global_feat;
        assert!((recycled[64 + domain] - exhausted[64 + domain] - 1.0 / 6.0).abs() < 1e-6);
        assert!((recycled[70 + domain] - exhausted[70 + domain] + 1.0 / 12.0).abs() < 1e-6);
        assert_eq!(recycled[9], exhausted[9]);
    }

    #[test]
    fn tactical_slots_keep_battlefield_and_both_backs_ahead_of_overflowing_runes() {
        let viewer = SeatId::new(0).unwrap();
        let opponent = SeatId::new(1).unwrap();
        let battlefield = ZoneId(3);
        let runes = ZoneId(7);
        let card = |id, zone, definition| ObservedCard {
            handle: OpaqueHandle::new(id).unwrap(),
            definition: CardDefId(definition),
            anchor: SpatialAnchor { zone, slot: None },
            owner: viewer,
            controller: viewer,
            orientation: 0,
            keywords: Default::default(),
        };
        let field_cards = [card(1, battlefield, 10), card(2, battlefield, 11)];
        let rune_cards: Vec<_> = (0..MAX_ENTITIES)
            .map(|index| card(3 + index as u32, runes, 12))
            .collect();
        let mut frame = PublicObsFrame::default();
        let mut slots = EntitySlots {
            viewer,
            frame: &mut frame,
            locations: Vec::new(),
            by_handle: HashMap::new(),
        };
        slots.fill_tactical(
            &[VisibleZone {
                id: battlefield,
                category: 8,
                battlefield: Some(0),
                cards: &field_cards,
            }],
            [(battlefield, opponent, Some(0)); 2].into_iter(),
            &[VisibleZone {
                id: runes,
                category: 2,
                battlefield: None,
                cards: &rune_cards,
            }],
        );
        slots.write_relations();
        assert!(slots.is_full());
        assert_eq!(
            &frame.entity_card_id[..4],
            &[
                encode_card_id(CardDefId(10)),
                encode_card_id(CardDefId(11)),
                HIDDEN_BACK_CARD_ID,
                HIDDEN_BACK_CARD_ID,
            ],
        );
        for index in [2, 3] {
            assert_eq!(frame.entity_num_feat[index * ENTITY_FEAT_DIM], 0.0);
            assert_eq!(frame.entity_num_feat[index * ENTITY_FEAT_DIM + 2 + 9], 1.0);
            assert_eq!(frame.entity_num_feat[index * ENTITY_FEAT_DIM + 14], 1.0);
            assert_eq!(
                frame.rel_edge_type[index],
                RelEdgeType::ContestOpponent as u8
            );
        }
    }

    #[test]
    fn decision_cap_is_terminal_and_zero_sum() {
        let mut slot = RiftboundEnvSlot::new_empty(0);
        slot.total_decisions = 1;
        let status = decision_cap(&mut slot, 1, 0).expect("slot has reached the decision limit");
        assert!(status.done && slot.done);
        assert_eq!(status.winner_seat, None);
        assert_eq!(status.error, None);
        assert_eq!((status.reward_seat_0, status.reward_seat_1), (0.0, 0.0));
    }
}
