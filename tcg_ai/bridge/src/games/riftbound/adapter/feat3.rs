//! Frozen numeric slots for the public Riftbound observation.

use std::collections::BTreeMap;

use tcg_core::{CardDefId, SeatId, ZoneId, observation::CandidateAction, random::RngSource};
use tcg_ir::eval::ExprHost;
use tcg_riftbound::{
    ballots::{PriorityActionKind, SPELL_CONCEALED},
    duel::{
        Duel, DuelObservation, PublicChainItemKind, PublicChainItemView, PublicPromptContext,
        SessionPhase, SessionRequest,
    },
    priority::Window,
    resources::RuneDomain,
    setup::{READY, SeatZone, Zones},
    spells::{SELECT_CHAIN_SPELL, SELECT_ORDERED_DESTINATION, SPELL_CHOOSE_ZONE},
    triggers::zone_ballot::CHOOSE_ZONE,
    turn::{EXHAUSTED, TurnPhase},
};

use super::{
    LoadedDeck, LoadedPack, OppTrackerAlignment, PublicHistoryEvent, PublicObsFrame,
    encode_card_id, entities::EntityEncoding,
};
use crate::{
    common::schema::{
        CAND_FEAT_DIM, CARD_ID_OFFSET, DECK_TRACKER_FEAT_DIM, HIDDEN_BACK_CARD_ID,
        HISTORY_FEAT_DIM, MAX_HISTORY, NUM_ACTION_KINDS, OPP_BELIEF_SLOTS, PAD_CARD_ID,
    },
    riftbound::pack_store::CardQuickMeta,
};

const DOMAINS: usize = RuneDomain::ALL.len();
const RESOURCE_DIM: usize = 26;

pub(super) const fn other_seat(seat: SeatId) -> SeatId {
    SeatId::new(1 - seat.index()).expect("Riftbound has two seats")
}

pub(super) fn bit(value: bool) -> f32 {
    f32::from(u8::from(value))
}

pub(super) fn norm(value: u32, maximum: u32) -> f32 {
    value.min(maximum) as f32 / maximum as f32
}

pub(super) struct PublicBoard {
    viewer: SeatId,
    zones: Zones,
    fields: [Option<ZoneId>; 3],
    concealed_zones: [Option<ZoneId>; 3],
    concealed: [u32; 2],
    in_showdown: bool,
}

impl PublicBoard {
    pub(super) fn new<R: RngSource + Clone>(
        duel: &Duel<'_, R>,
        view: &DuelObservation<'_>,
        viewer: SeatId,
    ) -> Self {
        let mut concealed = [0; 2];
        for back in view.hidden_backs() {
            concealed[usize::from(back.actor.index())] += 1;
        }
        let fields = duel.battlefield_control();
        let zones = duel.zones();
        let extra = zones
            .additional_battlefield(duel.world())
            .and_then(|site| site.0.checked_add(1))
            .map(ZoneId)
            .filter(|&zone| {
                duel.world()
                    .zone(zone)
                    .zip(duel.world().zone(zones.concealed[0]))
                    .is_some_and(|(zone, initial)| zone.kind == initial.kind)
            });
        let concealed_zones = [Some(zones.concealed[0]), Some(zones.concealed[1]), extra];
        concealed[usize::from(viewer.index())] = concealed_zones
            .into_iter()
            .flatten()
            .flat_map(|zone| view.cards_in(zone).into_iter().flatten())
            .filter(|card| card.controller == viewer)
            .count() as u32;
        Self {
            viewer,
            zones,
            fields: std::array::from_fn(|i| fields.get(i).map(|field| field.site)),
            concealed_zones,
            concealed,
            in_showdown: duel.turn().priority().showdown().is_some(),
        }
    }

    fn battlefield(&self, zone: ZoneId) -> Option<usize> {
        self.fields.iter().position(|slot| *slot == Some(zone))
    }

    fn destination(&self, zone: Option<ZoneId>) -> usize {
        if let Some(zone) = zone {
            if let Some(index) = self.battlefield(zone) {
                return 3 + index;
            }
            if self.zones.owned(self.viewer, SeatZone::Base) == Some(zone) {
                return 1;
            }
            if self.zones.owned(other_seat(self.viewer), SeatZone::Base) == Some(zone) {
                return 2;
            }
        }
        0
    }

    fn count(&self, view: &DuelObservation<'_>, seat: SeatId, role: SeatZone) -> u32 {
        self.zones
            .owned(seat, role)
            .and_then(|zone| view.zone_total(zone))
            .map_or(0, u32::from)
    }
}

#[derive(Default)]
pub(in crate::games::riftbound) struct PublicResourceSummary {
    pub(in crate::games::riftbound) energy: u32,
    pub(in crate::games::riftbound) power: [u32; DOMAINS],
    pub(super) wild_power: u32,
    pub(in crate::games::riftbound) rune_totals: [u32; DOMAINS],
    pub(super) ready_runes: [u32; DOMAINS],
    pub(in crate::games::riftbound) total_ready_runes: u32,
    pub(super) multi_domain_runes: u32,
    pub(in crate::games::riftbound) power_spell: u32,
    pub(in crate::games::riftbound) power_gear: u32,
    pub(in crate::games::riftbound) energy_showdown: u32,
    rune_masks: Vec<u8>,
}

impl PublicResourceSummary {
    pub(in crate::games::riftbound) fn can_afford_card(
        &self,
        card: CardQuickMeta,
        in_showdown: bool,
    ) -> bool {
        let restricted_power = match (card.is_spell, card.is_gear) {
            (true, _) => self.power_spell,
            (_, true) => self.power_gear,
            _ => 0,
        };
        self.can_afford(
            card,
            if in_showdown { self.energy_showdown } else { 0 },
            restricted_power,
        )
    }

    fn can_afford(&self, card: CardQuickMeta, energy_credit: u32, power_credit: u32) -> bool {
        let energy = self.energy.saturating_add(self.total_ready_runes);
        if !card.has_printed_cost || u32::from(card.energy).saturating_sub(energy_credit) > energy {
            return false;
        }
        let power = u32::from(card.power).saturating_sub(power_credit);
        if power == 0 {
            return true;
        }
        if card.power_domains == 0 {
            return false;
        }
        let compatible_pool = self
            .power
            .iter()
            .enumerate()
            .filter(|(i, _)| card.power_domains & (1 << i) != 0)
            .fold(self.wild_power, |sum, (_, amount)| {
                sum.saturating_add(*amount)
            });
        let compatible_runes = self
            .rune_masks
            .iter()
            .filter(|&&mask| mask & card.power_domains != 0)
            .count() as u32;
        power <= compatible_pool.saturating_add(compatible_runes)
    }

    fn write(&self, row: &mut [f32]) {
        row[..5].copy_from_slice(&[
            norm(self.energy, 12),
            norm(self.wild_power, 6),
            norm(self.total_ready_runes, 12),
            norm(self.energy.saturating_add(self.total_ready_runes), 16),
            norm(self.multi_domain_runes, 12),
        ]);
        for domain in 0..DOMAINS {
            row[5 + domain] = norm(self.power[domain], 6);
            row[11 + domain] = norm(self.rune_totals[domain], 12);
            row[17 + domain] = norm(self.ready_runes[domain], 12);
        }
        row[23..].copy_from_slice(&[
            norm(self.power_spell, 6),
            norm(self.power_gear, 6),
            norm(self.energy_showdown, 12),
        ]);
    }
}

pub(in crate::games::riftbound) fn public_resource_summary<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    zones: Zones,
    view: &DuelObservation<'_>,
    seat: SeatId,
) -> PublicResourceSummary {
    let amount = |id| ExprHost::resource_amount(duel, seat, id).unwrap_or(0);
    let mut summary = PublicResourceSummary {
        energy: amount(pack.energy_resource),
        power: pack.power_resources.map(amount),
        wild_power: amount(pack.wild_resource),
        power_spell: pack.power_spell_resource.map_or(0, amount),
        power_gear: pack.power_gear_resource.map_or(0, amount),
        energy_showdown: pack.energy_showdown_resource.map_or(0, amount),
        ..PublicResourceSummary::default()
    };
    for card in zones
        .owned(seat, SeatZone::Runes)
        .and_then(|zone| view.cards_in(zone))
        .into_iter()
        .flatten()
    {
        if card.owner != seat
            || card.controller != seat
            || !matches!(card.orientation, READY | EXHAUSTED)
        {
            continue;
        }
        let mask = pack.quick_meta(card.definition).rune_domain_mask;
        if mask == 0 {
            continue;
        }
        let ready = u32::from(card.orientation == READY);
        summary.rune_masks.push(mask);
        summary.total_ready_runes += ready;
        summary.multi_domain_runes += u32::from(mask.count_ones() > 1);
        for domain in 0..DOMAINS {
            if mask & (1 << domain) != 0 {
                summary.rune_totals[domain] += 1;
                summary.ready_runes[domain] += ready;
            }
        }
    }
    summary
}

pub(super) const fn phase_index(phase: TurnPhase) -> usize {
    match phase {
        TurnPhase::Awaken => 0,
        TurnPhase::Beginning => 1,
        TurnPhase::Channel => 2,
        TurnPhase::Draw => 3,
        TurnPhase::AfterDraw => 4,
        TurnPhase::Main => 5,
        TurnPhase::Ending => 6,
        TurnPhase::Finished => 7,
    }
}

pub(in crate::games::riftbound) fn window_index(window: Window) -> usize {
    match window {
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
    }
}

pub(super) struct MatchSignals<'a> {
    pub starting_seat: Option<SeatId>,
    pub resources: &'a [PublicResourceSummary; 2],
    pub chain: &'a [PublicChainItemView],
}

pub(super) fn write_global<R: RngSource + Clone>(
    duel: &Duel<'_, R>,
    pack: &LoadedPack,
    view: &DuelObservation<'_>,
    board: &PublicBoard,
    signals: MatchSignals<'_>,
    out: &mut PublicObsFrame,
) {
    let g = &mut out.global_feat;
    let seats = [board.viewer, other_seat(board.viewer)];
    let points = seats.map(|seat| view.points[usize::from(seat.index())]);
    g[..7].copy_from_slice(&[
        norm(view.turn, 40),
        bit(view.active == board.viewer),
        bit(view.priority == Some(board.viewer)),
        bit(signals.starting_seat == Some(board.viewer)),
        norm(points[0], 8),
        norm(points[1], 8),
        ((f64::from(points[0]) - f64::from(points[1])) / 8.0).clamp(-1.0, 1.0) as f32,
    ]);
    g[16 + phase_index(view.phase)] = 1.0;
    let priority = duel.turn().priority();
    g[24 + window_index(priority.window())] = 1.0;
    let chain = signals.chain;
    let own_chain = chain
        .iter()
        .filter(|item| item.controller == board.viewer)
        .count();
    g[36] = norm(chain.len() as u32, 16);
    g[37] = norm(own_chain as u32, 8);
    g[38] = norm((chain.len() - own_chain) as u32, 8);
    if let Some(top) = chain.last() {
        g[39 + usize::from(top.controller != board.viewer)] = 1.0;
        g[41 + match top.kind {
            PublicChainItemKind::Spell => 0,
            PublicChainItemKind::Deployment => 1,
            PublicChainItemKind::Activation => 2,
            PublicChainItemKind::Trigger => 3,
            PublicChainItemKind::Token => 4,
        }] = 1.0;
    }
    let showdown = priority.showdown();
    if let Some(showdown) = showdown {
        g[46] = bit(showdown.attacker == board.viewer);
        g[47] = bit(showdown.focus == Some(board.viewer));
    }
    let fields = duel.battlefield_control();
    let mut held = [0; 2];
    let mut scored = [0; 2];
    for (index, field) in fields.iter().take(3).enumerate() {
        let row = &mut g[48 + index * 8..][..8];
        let controller = field
            .controller
            .and_then(|owner| seats.iter().position(|&seat| seat == owner));
        row[controller.unwrap_or(2)] = 1.0;
        if let Some(owner) = controller {
            held[owner] += 1;
        }
        for (i, seat) in seats.into_iter().enumerate() {
            let did_score = duel
                .turn()
                .scores()
                .has_scored(seat, field.site)
                .unwrap_or(false);
            row[3 + i] = bit(did_score);
            scored[i] += usize::from(did_score);
        }
        row[5] = bit(showdown.is_some_and(|showdown| showdown.battlefield == field.site));
        let mut might = [0u32; 2];
        if let Some(stat) = pack.might_stat {
            for card in view.cards_in(field.site).into_iter().flatten() {
                if !pack.quick_meta(card.definition).is_unit {
                    continue;
                }
                if let Some(value) = duel
                    .visible_choice_entity(board.viewer, card.handle)
                    .and_then(|entity| duel.derived_stat(entity, stat))
                {
                    let i = usize::from(card.controller != board.viewer);
                    might[i] = might[i].saturating_add(value.max(0) as u32);
                }
            }
        }
        row[6] = norm(might[0], 32);
        row[7] = norm(might[1], 32);
    }
    for i in 0..2 {
        g[7 + i] = norm(held[i], 3);
        g[9 + i] = bit(points[i] == 7);
        g[11 + i] = bit(points[i] < 8 && points[i] + held[i] >= 8);
        g[13 + i] = bit(!fields.is_empty() && scored[i] == fields.len());
        signals.resources[i].write(&mut g[72 + i * RESOURCE_DIM..][..RESOURCE_DIM]);
        for (j, (zone, cap)) in [
            (SeatZone::Hand, 12),
            (SeatZone::Deck, 40),
            (SeatZone::RuneDeck, 12),
            (SeatZone::Trash, 40),
            (SeatZone::Banish, 20),
        ]
        .into_iter()
        .enumerate()
        {
            g[124 + i * 6 + j] = norm(board.count(view, seats[i], zone), cap);
        }
        g[129 + i * 6] = norm(board.concealed[usize::from(seats[i].index())], 4);
    }
    g[15] = bit(points[0] == 7 && scored[0] + 1 == fields.len());
}

pub(super) fn write_choice(
    board: &PublicBoard,
    slots: &EntityEncoding,
    request: Option<SessionRequest>,
    prompt: Option<&PublicPromptContext>,
    out: &mut PublicObsFrame,
) {
    if request.is_none() {
        return;
    }
    let meta = out.choice_meta;
    let row = &mut out.choice_meta_feat;
    row[usize::from(meta.schema_kind)] = 1.0;
    row[4..10].copy_from_slice(&[
        norm(u32::from(meta.min_items), 16),
        norm(u32::from(meta.max_items), 16),
        norm(meta.budget.max(0) as u32, 32),
        norm(meta.min_each.max(0) as u32, 16),
        norm(meta.max_each.max(0) as u32, 16),
        bit(meta.allow_unused),
    ]);
    if let Some(ctx) = prompt {
        if let Some(index) = ctx.target_zone.and_then(|zone| board.battlefield(zone)) {
            row[10 + index] = 1.0;
        }
        row[13] = bit(ctx.source_card_def.is_some()
            || ctx.source_handle.is_some()
            || ctx.source_chain_id.is_some());
        row[14] = bit(ctx.is_trigger_choice);
        row[15] = bit(ctx.is_effect_resolution);
        let hidden = ctx.is_trigger_choice
            && ctx.source_card_def.is_none()
            && ctx.source_handle.is_none()
            && !request.is_some_and(|req| req.phase == SessionPhase::TriggerOrder);
        out.prompt_source_card_id = ctx
            .source_card_def
            .map(encode_card_id)
            .unwrap_or(if hidden {
                HIDDEN_BACK_CARD_ID
            } else {
                PAD_CARD_ID
            });
        out.prompt_source_ptr = ctx
            .source_chain_id
            .and_then(|id| slots.chain_slots.get(&id))
            .or_else(|| {
                ctx.source_handle
                    .and_then(|handle| slots.by_handle.get(&handle))
            })
            .map_or(-1, |&slot| slot as i16);
    }
}

pub(super) const UNKNOWN_ACTION: u16 = (NUM_ACTION_KINDS - 1) as u16;

pub(super) fn encode_action_kind(kind: u16) -> u16 {
    if usize::from(kind) < NUM_ACTION_KINDS {
        kind
    } else {
        UNKNOWN_ACTION
    }
}

pub(super) fn candidate_destination(
    candidate: &CandidateAction,
    target_zone: Option<ZoneId>,
    token_destination: bool,
) -> Option<ZoneId> {
    let kind = candidate.kind;
    let zone_aux = [
        PriorityActionKind::PlayUnit as u16,
        PriorityActionKind::PlayGear as u16,
        PriorityActionKind::Move as u16,
        PriorityActionKind::Hide as u16,
        PriorityActionKind::Deferred as u16,
        SPELL_CHOOSE_ZONE,
        SELECT_ORDERED_DESTINATION,
        CHOOSE_ZONE,
    ]
    .contains(&kind)
        || (kind == PriorityActionKind::PlaySpell as u16 && candidate.flags & SPELL_CONCEALED != 0)
        || token_destination;
    if zone_aux {
        u8::try_from(candidate.aux).ok().map(ZoneId)
    } else {
        target_zone
    }
}

pub(super) fn write_history(
    board: &PublicBoard,
    turn: u32,
    history: &[PublicHistoryEvent],
    out: &mut PublicObsFrame,
) {
    for (i, event) in history.iter().rev().take(MAX_HISTORY).enumerate() {
        let own = event.actor_seat == board.viewer.index();
        out.history_mask[i] = true;
        out.history_action_kind[i] = encode_action_kind(event.action_kind);
        out.history_card_id[i] = if own {
            event.actor_card_def_idx
        } else {
            event.public_card_def_idx
        };
        let row = &mut out.history_feat[i * HISTORY_FEAT_DIM..][..HISTORY_FEAT_DIM];
        row[0] = bit(own);
        row[1] = norm(turn.saturating_sub(event.turn), 20);
        row[2] = norm(u32::from(event.phase_code), 8);
        if event.public_card_def_idx != PAD_CARD_ID
            && event.action_kind != PriorityActionKind::Hide as u16
        {
            row[3] = norm(event.energy_cost, 12);
            row[4] = norm(event.power_cost, 6);
        }
        row[5 + usize::from(event.schema_kind).min(3)] = 1.0;
        row[9 + board.destination(event.destination)] = 1.0;
        row[15] = norm(event.selected_count.min(8) as u32, 8);
    }
}

pub(super) fn write_candidates(
    pack: &LoadedPack,
    view: &DuelObservation<'_>,
    board: &PublicBoard,
    slots: &EntityEncoding,
    native_indices: &[u16],
    prompt: Option<&PublicPromptContext>,
    out: &mut PublicObsFrame,
) {
    let candidates = view.candidates().unwrap_or_default();
    let token_destination = view.token_destination().is_some();
    let advertised = native_indices.len();
    for (i, &native) in native_indices.iter().enumerate() {
        let native = usize::from(native);
        let row = &mut out.cand_feat[i * CAND_FEAT_DIM..][..CAND_FEAT_DIM];
        out.cand_mask[i] = true;
        row[30] = i as f32 / advertised as f32;
        row[31] = 1.0;
        let Some(cand) = candidates.get(native) else {
            row[3] = 1.0;
            row[4] = 1.0;
            row[29] = 1.0;
            out.cand_action_kind[i] = UNKNOWN_ACTION;
            continue;
        };
        out.cand_action_kind[i] = encode_action_kind(cand.kind);
        let family = match cand.kind {
            0x100..=0x1ff if view.priority_request().is_some() => 0,
            0x200..=0x2ff if view.priority_request().is_some() => 1,
            0x100..=0x3ff => 2,
            _ => 3,
        };
        row[family] = 1.0;
        let destination =
            candidate_destination(cand, prompt.and_then(|p| p.target_zone), token_destination);
        row[4 + board.destination(destination)] = 1.0;
        for flag in 0..8 {
            row[10 + flag] = bit(cand.flags & (1 << flag) != 0);
        }
        if let Some(cost) = view.priority_cost(cand.cost_ref) {
            row[18] = norm(cost.energy, 12);
            row[19] = norm(cost.power, 6);
        } else if view.priority_request().is_none() {
            row[26] = norm(u32::from(cand.cost_ref), 6);
        }
        let subject_slot = cand
            .subject
            .and_then(|handle| slots.by_handle.get(&handle).copied());
        let chain_slot = if subject_slot.is_none() {
            view.candidate_chain_target(native)
                .and_then(|id| slots.chain_slots.get(&id).copied())
        } else {
            None
        };
        let src = subject_slot.or(chain_slot);
        let dst = destination
            .and_then(|zone| slots.battlefield_slots.get(&zone).copied())
            .or_else(|| {
                cand.target
                    .and_then(|handle| slots.by_handle.get(&handle).copied())
            });
        let face = |handle| {
            slots
                .by_handle
                .get(&handle)
                .map(|&slot| out.entity_card_id[slot])
                .or_else(|| slots.overflow_faces.get(&handle).copied())
        };
        let face_id = chain_slot
            .map(|slot| out.entity_card_id[slot])
            .or_else(|| cand.subject.and_then(face))
            .or_else(|| cand.target.and_then(face))
            .or_else(|| prompt.and_then(|p| p.source_card_def).map(encode_card_id))
            .unwrap_or(PAD_CARD_ID);
        out.cand_card_id[i] = face_id;
        let cost_id = prompt
            .and_then(|p| p.source_card_def)
            .map(encode_card_id)
            .filter(|_| view.priority_request().is_none() && cand.kind != SELECT_CHAIN_SPELL)
            .unwrap_or(face_id);
        if let Some(def) = cost_id.checked_sub(CARD_ID_OFFSET) {
            let mask = pack.quick_meta(CardDefId(u32::from(def))).power_domains;
            for domain in 0..DOMAINS {
                row[20 + domain] = bit(mask & (1 << domain) != 0);
            }
        }
        out.cand_src_ptr[i] = src.map_or(-1, |slot| slot as i16);
        out.cand_dst_ptr[i] = dst.map_or(-1, |slot| slot as i16);
        row[27] = bit(src.is_some());
        row[28] = bit(dst.is_some());
    }
}

pub(super) struct TrackerCard {
    pub(super) def: CardDefId,
    pub(super) rem: u16,
    pub(super) orig: u16,
    pub(super) card: CardQuickMeta,
    pub(super) payable: bool,
}

pub(super) fn rank_tracker_cards(
    deck: &BTreeMap<CardDefId, u16>,
    seen: &BTreeMap<CardDefId, u16>,
    card_meta: impl Fn(CardDefId) -> CardQuickMeta,
    can_pay: impl Fn(CardQuickMeta) -> bool,
) -> (Vec<TrackerCard>, u32) {
    let mut total = 0;
    let mut cards: Vec<_> = deck
        .iter()
        .filter_map(|(&def, &orig)| {
            let rem = orig.saturating_sub(seen.get(&def).copied().unwrap_or(0));
            if rem == 0 {
                return None;
            }
            total += u32::from(rem);
            let card = card_meta(def);
            Some(TrackerCard {
                def,
                rem,
                orig,
                card,
                payable: can_pay(card),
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
    (cards, total)
}

pub(super) fn write_tracker(
    view: &DuelObservation<'_>,
    pack: &LoadedPack,
    board: &PublicBoard,
    decks: [&LoadedDeck; 2],
    resources: &[PublicResourceSummary; 2],
    out: &mut PublicObsFrame,
) -> OppTrackerAlignment {
    let mut seen: [BTreeMap<CardDefId, u16>; 2] = std::array::from_fn(|_| BTreeMap::new());
    let seats = [board.viewer, other_seat(board.viewer)];
    let mut tally = |zone| {
        for card in view.cards_in(zone).into_iter().flatten() {
            if !view.is_copied_token(card.handle) {
                *seen[usize::from(card.owner.index())]
                    .entry(card.definition)
                    .or_default() += 1;
            }
        }
    };
    for zone in board.fields.into_iter().flatten() {
        tally(zone);
    }
    for zone in board.concealed_zones.into_iter().flatten() {
        tally(zone);
    }
    for seat in seats {
        for role in [
            SeatZone::Base,
            SeatZone::Champion,
            SeatZone::Trash,
            SeatZone::Banish,
            SeatZone::Chain,
            SeatZone::Hand,
        ] {
            if let Some(zone) = board.zones.owned(seat, role) {
                tally(zone);
            }
        }
    }
    let positions = view.known_deck_positions();
    let mut alignment = [None; OPP_BELIEF_SLOTS];
    for (i, seat) in seats.into_iter().enumerate() {
        let own = i == 0;
        let seat_index = usize::from(seat.index());
        let target_deck = board.zones.owned(seat, SeatZone::Deck);
        let unknown = board.count(view, seat, SeatZone::Deck)
            + if own {
                0
            } else {
                board.count(view, seat, SeatZone::Hand) + board.concealed[seat_index]
            };
        if unknown == 0 {
            continue;
        }
        let (remaining, total) = rank_tracker_cards(
            &decks[seat_index].main_counts,
            &seen[seat_index],
            |definition| pack.quick_meta(definition),
            |card| resources[i].can_afford_card(card, board.in_showdown),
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
            let has_position = positions.iter().any(|pos| {
                Some(pos.zone) == target_deck
                    && view
                        .cards_in(pos.zone)
                        .into_iter()
                        .flatten()
                        .any(|known| known.handle == pos.handle && known.definition == def)
            });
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
                    bit(has_position),
                    bit(card.is_reaction),
                    bit(card.is_hidden),
                    bit(card.is_spell),
                    norm(u32::from(card.energy), 12),
                    norm(u32::from(card.power), 6),
                    bit(if own {
                        payable
                    } else {
                        resources[i].can_afford(card, 0, 0)
                    }),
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

#[cfg(test)]
mod tests;
