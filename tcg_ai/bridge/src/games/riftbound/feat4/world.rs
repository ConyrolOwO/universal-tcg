pub(super) mod opening;
use super::RequestCodec;
use crate::common::features::*;
use crate::riftbound::{
    adapter::feat3::{public_resource_summary, window_index},
    pack_store::{CardQuickMeta, LoadedDeck, LoadedPack},
};
use std::collections::{BTreeMap, BTreeSet};
use tcg_core::{
    SeatId, ZoneId,
    choice::ChoiceSchema,
    observation::{ObservedCard, OpaqueHandle},
    random::RngSource,
};
use tcg_ir::eval::ExprHost;
use tcg_riftbound::{
    duel::{RiftboundSession, SessionRequest},
    priority::ChainId,
    setup::{READY, SeatZone},
};

fn card_role(meta: CardQuickMeta, champion: bool) -> EntityRole {
    if champion {
        EntityRole::Champion
    } else if meta.is_rune {
        EntityRole::Container
    } else if meta.is_legend {
        EntityRole::Legend
    } else if meta.is_spell {
        EntityRole::Spell
    } else if meta.is_gear {
        EntityRole::Gear
    } else {
        EntityRole::Unit
    }
}

/// The closed-list variant cannot access a deck, even accidentally.
pub enum Decklist<'a> {
    KnownToViewer(&'a LoadedDeck),
    UnknownToViewer,
}
/// Constructed from a single viewer's public event stream. Handles, when still visible,
/// create links in this frame only. Hide/draw records are always redacted.
#[derive(Clone)]
pub struct PublicEvent {
    pub(super) viewer: SeatId,
    pub(super) actor: SeatId,
    pub(super) turn: u32,
    pub(super) step: u32,
    pub(super) phase: u8,
    pub(super) response: bool,
    pub(super) verb: Option<Verb>,
    pub(super) public_face: Option<u32>,
    pub(super) source: Option<OpaqueHandle>,
    pub(super) target: Option<OpaqueHandle>,
    pub(super) cost: u32,
    pub(super) open_resources: u32,
    pub(super) hand_size: u16,
    pub(super) score_delta: i32,
    pub(super) destroyed: u32,
}
#[derive(Default)]
pub(super) struct Index {
    pub(super) cards: BTreeMap<OpaqueHandle, usize>,
    pub(super) zones: BTreeMap<ZoneId, usize>,
    pub(super) chains: BTreeMap<ChainId, usize>,
    pub(super) options: BTreeMap<usize, usize>,
}
#[derive(Default)]
struct Graph {
    tokens: Vec<WorldToken>,
    edges: Vec<(usize, usize, Relation)>,
    links: Vec<OrderedTargetLink>,
    pinned: BTreeSet<usize>,
    grave: Vec<usize>,
    history: Vec<usize>,
    index: Index,
}
impl Graph {
    fn push(
        &mut self,
        kind: TokenKind,
        definition: Option<u32>,
        topology: ZoneTopology,
        local_position: usize,
    ) -> usize {
        let i = self.tokens.len();
        self.tokens.push(WorldToken {
            header: WorldTokenHeader {
                kind,
                role: match kind {
                    TokenKind::Battlefield => EntityRole::Battlefield,
                    TokenKind::ChoiceOption => EntityRole::TempOption,
                    _ => EntityRole::Container,
                },
                definition,
                topology,
                local_position,
            },
            entity: EntityTokenVec {
                stack_count: 1,
                ..Default::default()
            },
            event: None,
        });
        i
    }
    fn zone(&mut self, kind: TokenKind, owner: Option<usize>, ordered: bool) -> usize {
        let i = self.push(
            kind,
            None,
            if ordered {
                ZoneTopology::Ordered1D
            } else {
                ZoneTopology::UnorderedSet
            },
            0,
        );
        if let Some(p) = owner {
            self.edges.push((i, p, Relation::ControlledBy));
            self.tokens[i].entity.is_own = p == 1
        }
        i
    }
    fn link(&mut self, a: usize, b: usize, r: Relation) {
        self.edges.push((a, b, r));
        self.pinned.extend([a, b]);
    }
    fn target(&mut self, source: usize, target: usize, role: u8, ordinal: usize) {
        self.link(source, target, Relation::Targets);
        self.tokens[target].entity.incoming_chain_target_count += 1;
        self.links.push(OrderedTargetLink {
            source_chain_idx: source,
            role_id: role,
            ordinal,
            target_idx: target,
        });
    }
    fn trim(&mut self) -> RelBitmaskMatrix {
        let mut drop = BTreeSet::new();
        for &i in self.history.iter().chain(&self.grave) {
            if self.tokens.len() - drop.len() <= MAX_TOKENS {
                break;
            }
            if !self.pinned.contains(&i) {
                drop.insert(i);
            }
        }
        let mut remap = vec![None; self.tokens.len()];
        let mut next = 0;
        for (i, slot) in remap.iter_mut().enumerate() {
            if !drop.contains(&i) {
                *slot = Some(next);
                next += 1
            }
        }
        let mut matrix = RelBitmaskMatrix::new(next);
        for &(a, b, r) in &self.edges {
            if let (Some(a), Some(b)) = (remap[a], remap[b]) {
                matrix.add(a, b, r)
            }
        }
        let mut previous = None;
        for (position, (&old, new)) in self
            .history
            .iter()
            .filter_map(|old| Some((old, remap[*old]?)))
            .enumerate()
        {
            self.tokens[old].header.local_position = position;
            if let Some(prev) = previous {
                matrix.add(prev, new, Relation::AdjacentNext)
            }
            previous = Some(new);
        }
        for link in &mut self.links {
            link.source_chain_idx = remap[link.source_chain_idx].unwrap();
            link.target_idx = remap[link.target_idx].unwrap()
        }
        let adjust = |v: &mut usize| {
            if let Some(i) = remap[*v] {
                *v = i;
                true
            } else {
                false
            }
        };
        self.index.cards.retain(|_, v| adjust(v));
        self.index.zones.retain(|_, v| adjust(v));
        self.index.chains.retain(|_, v| adjust(v));
        self.index.options.retain(|_, v| adjust(v));
        self.tokens = std::mem::take(&mut self.tokens)
            .into_iter()
            .enumerate()
            .filter_map(|(i, t)| remap[i].map(|_| t))
            .collect();
        matrix
    }
}

fn add_history(g: &mut Graph, history: super::HistoryView<'_>, actor: SeatId, turn: u32) {
    let hist = g.zone(TokenKind::History, None, true);
    let mut recent: Vec<_> = history
        .events()
        .iter()
        .rev()
        .filter(|e| e.viewer == actor)
        .take(20)
        .collect();
    recent.reverse();
    let step = history.public_step;
    for (n, e) in recent.iter().enumerate() {
        let i = g.push(TokenKind::Event, None, ZoneTopology::Ordered1D, n);
        g.history.push(i);
        g.edges.push((i, hist, Relation::InZone));
        if n > 0 {
            g.edges.push((i - 1, i, Relation::AdjacentNext))
        }
        let hidden = e.verb.is_none() || e.verb == Some(Verb::HideOrSet);
        g.tokens[i].event = Some(HistoryEventVec {
            is_draw: e.verb.is_none(),
            verb: e.verb,
            actor_is_own: e.actor == actor,
            turns_ago: turn.saturating_sub(e.turn),
            steps_ago: step.saturating_sub(e.step),
            phase_id: e.phase,
            is_chain_response: e.response,
            card: if hidden {
                HistoryCard::HiddenCard
            } else {
                e.public_face.map_or(HistoryCard::None, HistoryCard::Public)
            },
            cost_paid: e.cost,
            open_resources_after: e.open_resources,
            hand_size_after: e.hand_size,
            score_delta: e.score_delta,
            units_destroyed: e.destroyed,
        });
        if !hidden {
            for (h, r) in [
                (e.source, Relation::EffectSource),
                (e.target, Relation::HistTarget),
            ] {
                if let Some(&j) = h.and_then(|h| g.index.cards.get(&h)) {
                    g.link(i, j, r)
                }
            }
        }
    }
}

fn link_declarations(
    g: &mut Graph,
    chain: &[tcg_riftbound::duel::PublicChainItemView],
    actor: SeatId,
) -> Result<(), String> {
    for item in chain {
        let i = g.index.chains[&item.chain_id];
        if let Some(j) = item
            .source_handle
            .and_then(|h| g.index.cards.get(&h).copied())
        {
            g.link(i, j, Relation::EffectSource)
        }
        for (n, h) in item.target_handles.iter().enumerate() {
            let j = *g.index.cards.get(h).ok_or("unmapped public chain target")?;
            g.target(i, j, 0, n)
        }
        for (n, id) in item.target_chain_ids.iter().enumerate() {
            g.target(i, g.index.chains[id], 1, n);
        }
        if let Some(z) = item.target_zone {
            g.target(i, g.index.zones[&z], 2, 0);
        }
        if let Some(s) = item.target_player {
            g.target(i, if s == actor { 1 } else { 2 }, 3, 0)
        }
    }
    Ok(())
}

fn record_schema(global: &mut GlobalStateVec, schema: ChoiceSchema) {
    match schema {
        ChoiceSchema::Option => {
            global.min = 1;
            global.max = 1
        }
        ChoiceSchema::Set { min, max } | ChoiceSchema::Ordered { min, max } => {
            global.min = min;
            global.max = max;
            global.shape = if matches!(schema, ChoiceSchema::Set { .. }) {
                1
            } else {
                2
            }
        }
        ChoiceSchema::Allocate {
            budget,
            min_each,
            max_each,
            allow_unused,
        } => {
            global.shape = 3;
            global.budget = budget;
            global.min_each = min_each;
            global.max_each = max_each;
            global.allow_unused = allow_unused
        }
    }
}

pub fn encode_request<'s, 'p, R: RngSource + Clone>(
    session: &'s RiftboundSession<'p, R>,
    request: SessionRequest,
    pack: &LoadedPack,
    first: Option<SeatId>,
    deck: Decklist<'_>,
    history: super::HistoryView<'_>,
) -> Result<RequestCodec<'s, 'p, R>, String> {
    let actor = request.actor;
    if session.request(actor) != Some(request) {
        return Err("stale feat4 request".into());
    }
    let view = session.observe(actor).ok_or("missing seat projection")?;
    let candidates = view.candidates().ok_or("missing projected candidates")?;
    let schema = view.choice_schema().ok_or("missing choice shape")?;
    encode_ballot(
        session,
        request,
        pack,
        first,
        deck,
        history,
        (schema, candidates),
    )
}

/// Project one seat-visible ballot. Production callers always bind the exact
/// schema and candidates validated by encode_request.
pub(super) fn encode_ballot<'s, 'p, R: RngSource + Clone>(
    session: &'s RiftboundSession<'p, R>,
    request: SessionRequest,
    pack: &LoadedPack,
    first: Option<SeatId>,
    deck: Decklist<'_>,
    history: super::HistoryView<'_>,
    (schema, candidates): (ChoiceSchema, &[tcg_core::observation::CandidateAction]),
) -> Result<RequestCodec<'s, 'p, R>, String> {
    encode_indexed_ballot(
        session,
        request,
        pack,
        first,
        deck,
        history,
        (schema, candidates),
        |_| {},
    )
}

/// Offline labelling can resolve visible root token indices using the same
/// post-eviction mapping. Neither the mapping nor engine IDs enter the IR.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_indexed_ballot<'s, 'p, R: RngSource + Clone>(
    session: &'s RiftboundSession<'p, R>,
    request: SessionRequest,
    pack: &LoadedPack,
    first: Option<SeatId>,
    deck: Decklist<'_>,
    history: super::HistoryView<'_>,
    (schema, candidates): (ChoiceSchema, &[tcg_core::observation::CandidateAction]),
    inspect: impl FnOnce(&Index),
) -> Result<RequestCodec<'s, 'p, R>, String> {
    let actor = request.actor;
    let view = session.observe(actor).ok_or("missing seat projection")?;
    let duel = session.duel();
    let zones = duel.zones();
    let opponent = SeatId::new(1 - actor.index()).unwrap();
    let seats = [actor, opponent];
    let player = |s: SeatId| if s == actor { 1 } else { 2 };
    let zone = |s, role| zones.owned(s, role).unwrap();
    let chain = view.public_chain_items();
    let prompt = session.public_prompt_context(actor).unwrap_or_default();
    let showdown = duel.turn().priority().showdown();
    let mut g = Graph::default();
    g.zone(TokenKind::GameState, None, false);
    for s in seats {
        let i = g.zone(TokenKind::Player, None, false);
        g.tokens[i].entity.is_own = s == actor;
    }
    let resources = seats.map(|s| public_resource_summary(duel, pack, zones, &view, s));
    let mut players = seats.map(|s| {
        let r = &resources[player(s) - 1];
        let count = |role| view.zone_total(zone(s, role)).unwrap_or(0);
        let mut dialect = [0; 15];
        for i in 0..6 {
            dialect[i] = r.power[i] as i32;
            dialect[6 + i] = r.rune_totals[i] as i32
        }
        dialect[12..].copy_from_slice(&[
            r.power_spell as i32,
            r.power_gear as i32,
            r.energy_showdown as i32,
        ]);
        let score = view.points[usize::from(s.index())];
        let win_target = duel.turn().scores().victory_target();
        let distance = win_target.saturating_sub(score);
        let pending = if s == view.active
            && matches!(
                view.phase,
                tcg_riftbound::turn::TurnPhase::Beginning | tcg_riftbound::turn::TurnPhase::Awaken
            ) {
            duel.battlefield_control()
                .iter()
                .filter(|f| {
                    f.controller == Some(s)
                        && !duel.turn().scores().has_scored(s, f.site).unwrap_or(false)
                })
                .count() as u32
        } else {
            0
        };
        PlayerHeaderVec {
            is_own: s == actor,
            score,
            win_target,
            distance_to_win: distance,
            is_match_point: distance <= 1,
            pending_hold_score: Some(pending),
            acted_this_turn: history
                .clock(actor, view.turn)
                .map(|(_, acted)| acted[usize::from(s.index())]),
            hand_count: count(SeatZone::Hand),
            hidden_hand_count: count(SeatZone::Hand)
                - view
                    .cards_in(zone(s, SeatZone::Hand))
                    .unwrap_or_default()
                    .len() as u16,
            deck_left: count(SeatZone::Deck),
            graveyard_count: count(SeatZone::Trash),
            concealed_count: view.hidden_backs().filter(|b| b.actor == s).count(),
            total_resources: u32::from(count(SeatZone::Runes)) + r.energy,
            available_resources: r.total_ready_runes + r.energy,
            dialect,
            ..Default::default()
        }
    });
    let mut seen = BTreeMap::<u32, u16>::new();
    let mut add_faces = |g: &mut Graph, parent: usize, z: ZoneId, ordered: bool, hidden: bool| {
        let mut cards: Vec<&ObservedCard> = view.cards_in(z).into_iter().flatten().collect();
        if z == zone(actor, SeatZone::BattlefieldReserve) {
            // Only the acting player's extra legends can be private search choices.
            cards.retain(|c| pack.quick_meta(c.definition).is_legend);
        }
        let is_battlefield = g.tokens[parent].header.kind == TokenKind::Battlefield;
        let on_field = |c: &ObservedCard| is_battlefield || z == zone(c.controller, SeatZone::Base);
        let visible_might = |c: &ObservedCard| {
            let meta = pack.quick_meta(c.definition);
            duel.visible_choice_entity(actor, c.handle)
                .filter(|&e| on_field(c) && (meta.is_unit || meta.is_gear && duel.is_unit(e)))
                .zip(pack.might_stat)
                .and_then(|(e, s)| duel.derived_stat(e, s))
                .unwrap_or(i32::from(meta.might))
        };
        if !ordered {
            cards.sort_by_cached_key(|c| {
                let entity = duel.visible_choice_entity(actor, c.handle);
                let counter = |id| {
                    entity
                        .zip(id)
                        .and_then(|(e, k)| duel.counter(e, k))
                        .unwrap_or(0)
                };
                (
                    player(c.controller),
                    c.definition,
                    c.orientation,
                    c.keywords.words(),
                    counter(pack.buff_counter),
                    counter(pack.damage_counter),
                    visible_might(c),
                    c.handle,
                )
            })
        }
        let mut prev = None;
        for (pos, c) in cards.into_iter().enumerate() {
            if g.index.cards.contains_key(&c.handle) {
                continue;
            }
            let meta = pack.quick_meta(c.definition);
            let idx = g.push(
                TokenKind::Card,
                Some(c.definition.0),
                if ordered {
                    ZoneTopology::Ordered1D
                } else {
                    ZoneTopology::UnorderedSet
                },
                if ordered { pos } else { 0 },
            );
            g.tokens[idx].header.role = card_role(meta, z == zone(c.owner, SeatZone::Champion));
            g.index.cards.insert(c.handle, idx);
            g.edges.extend([
                (idx, parent, Relation::InZone),
                (idx, player(c.controller), Relation::ControlledBy),
            ]);
            if g.tokens[parent].header.kind == TokenKind::Graveyard {
                g.grave.push(idx)
            }
            if ordered && let Some(previous) = prev {
                g.edges.push((previous, idx, Relation::AdjacentNext))
            }
            prev = Some(idx);
            let entity = duel.visible_choice_entity(actor, c.handle);
            let field = on_field(c);
            let unit =
                meta.is_unit || (meta.is_gear && field && entity.is_some_and(|e| duel.is_unit(e)));
            if unit && meta.is_gear {
                g.tokens[idx].header.role = EntityRole::Unit;
            }
            let stat = visible_might(c);
            let counter = |id| {
                entity
                    .zip(id)
                    .and_then(|(e, k)| duel.counter(e, k))
                    .unwrap_or(0)
            };
            let t = &mut g.tokens[idx].entity;
            t.is_own = c.controller == actor;
            t.is_face_down_hidden = hidden;
            t.is_resource_card = meta.is_rune;
            t.is_exhausted = c.orientation != READY;
            t.summoning_sick = unit.then_some(false);
            if let Some((turns, uses)) = history.age(actor, c.handle, view.turn) {
                t.turns_on_board = turns;
                t.acted_count = Some(uses);
            }
            t.curr_atk = stat;
            t.curr_hp = stat;
            t.damage_taken = counter(pack.damage_counter);
            t.remaining_hp = stat - t.damage_taken;
            t.atk_delta = stat - i32::from(meta.might);
            t.counters = counter(pack.buff_counter);
            t.curr_cost = meta.energy.into();
            t.can_afford = meta.has_printed_cost.then(|| {
                resources[player(c.controller) - 1].can_afford_card(meta, showdown.is_some())
            });
            for k in 0..35u8 {
                if entity
                    .filter(|_| field)
                    .and_then(|e| duel.has_keyword(e, k.into()))
                    .unwrap_or_else(|| c.keywords.contains(k))
                {
                    t.keywords |= 1 << k
                }
            }
            if c.owner == opponent && !view.is_copied_token(c.handle) {
                *seen.entry(c.definition.0).or_default() += 1
            }
        }
    };
    for s in seats {
        let i = g.zone(TokenKind::LegendChampion, Some(player(s)), false);
        for role in [SeatZone::Legend, SeatZone::Champion] {
            let z = zone(s, role);
            g.index.zones.insert(z, i);
            add_faces(&mut g, i, z, false, false)
        }
    }
    for s in seats {
        let i = g.zone(TokenKind::Base, Some(player(s)), false);
        for role in [SeatZone::Base, SeatZone::Runes] {
            let z = zone(s, role);
            g.index.zones.insert(z, i);
            add_faces(&mut g, i, z, false, false)
        }
    }
    for field in duel.battlefield_control() {
        let i = g.zone(TokenKind::Battlefield, field.controller.map(player), false);
        g.index.zones.insert(field.site, i);
        if let Some(source) = duel.battlefield_sources().find(|s| s.site == field.site) {
            g.tokens[i].header.definition = Some(source.definition.0);
            if let Some(card) = view
                .cards_in(zones.battlefield_cards)
                .into_iter()
                .flatten()
                .find(|c| duel.visible_choice_entity(actor, c.handle) == Some(source.card))
            {
                g.index.cards.insert(card.handle, i);
            }
        }
        g.tokens[i].entity.controller_is_own = field.controller.map(|s| s == actor);
        g.tokens[i].entity.has_scored = seats.map(|s| {
            duel.turn()
                .scores()
                .has_scored(s, field.site)
                .unwrap_or(false)
        });
        add_faces(&mut g, i, field.site, false, false);
        let back_zone = zones
            .fields
            .iter()
            .position(|&z| z == field.site)
            .map(|n| zones.concealed[n])
            .or_else(|| {
                field.site.0.checked_add(1).map(ZoneId).filter(|&z| {
                    duel.world()
                        .zone(z)
                        .zip(duel.world().zone(zones.concealed[0]))
                        .is_some_and(|(a, b)| a.kind == b.kind)
                })
            });
        if let Some(z) = back_zone {
            add_faces(&mut g, i, z, false, true);
            let own = view
                .cards_in(z)
                .unwrap_or_default()
                .iter()
                .filter(|c| c.owner == actor)
                .count();
            g.tokens[i].entity.concealed_slots[0] = own;
            players[0].concealed_count += own;
        }
        for card in view
            .hidden_cards_with_faces()
            .filter(|c| c.back.site == field.site)
        {
            let back = card.back;
            g.tokens[i].entity.concealed_slots[player(back.actor) - 1] += 1;
            if card.face.is_none() {
                let j = g.push(TokenKind::Card, None, ZoneTopology::UnorderedSet, 0);
                g.tokens[j].entity.is_face_down_hidden = true;
                g.edges.extend([
                    (j, i, Relation::InZone),
                    (j, player(back.actor), Relation::ControlledBy),
                ]);
            }
        }
    }
    for s in seats {
        let i = g.zone(TokenKind::Hand, Some(player(s)), false);
        let z = zone(s, SeatZone::Hand);
        g.index.zones.insert(z, i);
        add_faces(&mut g, i, z, false, false)
    }
    let mut chain_seen = BTreeMap::new();
    let container = g.zone(TokenKind::Chain, None, true);
    let mut previous = None;
    for (pos, item) in chain.iter().enumerate() {
        let i = g.push(
            TokenKind::ChainItem,
            item.declared_card_def.map(|c| c.0),
            ZoneTopology::Ordered1D,
            pos,
        );
        g.index.chains.insert(item.chain_id, i);
        if let Some(h) = item.physical_handle {
            g.index.cards.insert(h, i);
            if let Some(c) = seats
                .iter()
                .flat_map(|&s| {
                    view.cards_in(zone(s, SeatZone::Chain))
                        .into_iter()
                        .flatten()
                })
                .find(|c| c.handle == h)
                && c.owner == opponent
                && !view.is_copied_token(h)
            {
                *chain_seen.entry(c.definition.0).or_insert(0u16) += 1
            }
        }
        g.edges.extend([
            (i, container, Relation::InZone),
            (i, player(item.controller), Relation::ControlledBy),
        ]);
        if let Some(j) = previous {
            g.edges.push((j, i, Relation::AdjacentNext))
        }
        previous = Some(i);
        let t = &mut g.tokens[i].entity;
        t.chain_kind = Some(item.kind as u8);
        t.is_reflexive = item.is_reflexive;
        t.selected_mode = item.selected_mode;
        t.is_on_chain = true;
        t.is_own = item.controller == actor;
        t.chain_pos_from_top = chain.len() - pos;
        if item.is_scoring_trigger {
            t.is_scoring_or_win_trigger = true;
            g.link(i, player(item.controller), Relation::ScoresFor)
        }
    }
    let temp = g.zone(TokenKind::Temporary, None, true);
    add_faces(
        &mut g,
        temp,
        zone(actor, SeatZone::BattlefieldReserve),
        false,
        false,
    );
    for s in seats {
        for role in [
            SeatZone::Deck,
            SeatZone::RuneDeck,
            SeatZone::Banish,
            SeatZone::Chain,
        ] {
            add_faces(
                &mut g,
                temp,
                zone(s, role),
                matches!(role, SeatZone::Deck | SeatZone::RuneDeck),
                false,
            )
        }
    }
    // A public declaration can outlive its target chain item. Preserve the
    // relation (and repeated references) with a frame-local, faceless anchor.
    for id in chain
        .iter()
        .flat_map(|item| item.target_chain_ids.iter().copied())
        .chain(prompt.source_chain_id)
    {
        if !g.index.chains.contains_key(&id) {
            let i = g.push(TokenKind::ChainItem, None, ZoneTopology::UnorderedSet, 0);
            g.index.chains.insert(id, i);
            g.edges.push((i, temp, Relation::InZone));
        }
    }
    for z in chain
        .iter()
        .filter_map(|item| item.target_zone)
        .chain(prompt.target_zone)
    {
        if !g.index.zones.contains_key(&z) && !seats.iter().any(|&s| zone(s, SeatZone::Trash) == z)
        {
            let spec = duel.world().zone(z).ok_or("unmapped declared zone")?;
            let i = g.zone(TokenKind::Temporary, spec.owner.map(player), false);
            g.tokens[i].entity.zone_kind = Some(spec.kind);
            g.index.zones.insert(z, i);
            g.edges.push((i, temp, Relation::InZone));
        }
    }
    if prompt.source_handle.is_none()
        && prompt.source_chain_id.is_none()
        && let Some(def) = prompt.source_card_def
    {
        let i = g.push(TokenKind::Card, Some(def.0), ZoneTopology::UnorderedSet, 0);
        g.tokens[i].header.role = card_role(pack.quick_meta(def), false);
        g.tokens[i].entity.is_prompt_source = true;
        g.pinned.insert(i);
        g.edges.push((i, temp, Relation::InZone));
    }
    // Abstract options beyond the four mode slots get distinct, visible temporary tokens.
    let large = super::codec::large_modal(request.phase, candidates);
    let activation_routes =
        super::codec::activation_routes(duel.pack(), request.phase, candidates)?;
    let mut options: Vec<_> = candidates
        .iter()
        .enumerate()
        .filter(|(n, c)| {
            super::codec::needs_option(request.phase, c, large)
                || activation_routes
                    .get(n)
                    .is_some_and(|route| route.needs_option)
        })
        .collect();
    options.sort_by_key(|(_, c)| {
        (
            c.kind,
            c.aux,
            c.cost_ref,
            c.flags,
            c.subject.and_then(|h| g.index.cards.get(&h)),
            c.target.and_then(|h| g.index.cards.get(&h)),
        )
    });
    for (p, (n, c)) in options.into_iter().enumerate() {
        let definition = activation_routes.get(&n).map(|route| route.definition);
        let i = g.push(
            TokenKind::ChoiceOption,
            definition,
            ZoneTopology::Ordered1D,
            p,
        );
        let third = if c.kind == 0x288 { c.cost_ref } else { c.flags };
        g.tokens[i].entity.option_parameters = Some([c.kind, c.aux, third]);
        if c.kind == 0x208
            && let Some(cost) = view.priority_cost(c.cost_ref)
        {
            g.tokens[i].entity.quotes.push((cost.energy, cost.power));
        }
        if c.kind == 0x288 {
            g.tokens[i]
                .entity
                .quotes
                .push((u32::from(c.aux), u32::from(c.cost_ref)));
        }
        g.index.options.insert(n, i);
        g.edges.push((i, temp, Relation::InZone));
    }
    for s in seats {
        let i = g.zone(TokenKind::Graveyard, Some(player(s)), false);
        let z = zone(s, SeatZone::Trash);
        g.index.zones.insert(z, i);
        add_faces(&mut g, i, z, false, false)
    }
    link_declarations(&mut g, &chain, actor)?;
    if let Some(rel) = pack.attached_relation {
        for (&handle, &i) in &g.index.cards {
            if !g.tokens[i]
                .header
                .definition
                .is_some_and(|d| pack.quick_meta(tcg_core::CardDefId(d)).is_gear)
            {
                continue;
            }
            let Some(gear) = duel.visible_choice_entity(actor, handle) else {
                continue;
            };
            for (&h, &j) in &g.index.cards {
                if duel
                    .visible_choice_entity(actor, h)
                    .is_some_and(|host| duel.related(rel, gear, host) == Some(true))
                {
                    g.edges.push((i, j, Relation::AttachedTo));
                    g.pinned.extend([i, j])
                }
            }
        }
    }
    for i in [
        prompt.source_handle.and_then(|h| g.index.cards.get(&h)),
        prompt
            .source_chain_id
            .and_then(|id| g.index.chains.get(&id)),
    ]
    .into_iter()
    .flatten()
    {
        g.tokens[*i].entity.is_prompt_source = true;
        g.pinned.insert(*i);
    }
    for (n, h) in prompt.already_selected_handles.iter().enumerate() {
        if let Some(&i) = g.index.cards.get(h) {
            g.tokens[i].entity.already_selected_order.push(n);
            g.pinned.insert(i);
        }
    }
    for c in candidates {
        for h in [c.subject, c.target].into_iter().flatten() {
            let i = *g
                .index
                .cards
                .get(&h)
                .ok_or_else(|| format!("unmapped candidate handle for kind {:x}", c.kind))?;
            g.pinned.insert(i);
        }
        let class = super::classify(request.phase, c)?;
        if matches!(
            class,
            super::CandidateClass::Wait | super::CandidateClass::UnsupportedDeferred
        ) {
            continue;
        }
        if let Some(i) = c.subject.and_then(|h| g.index.cards.get(&h)) {
            let t = &mut g.tokens[*i].entity;
            t.can_act_now = true;
            if matches!(
                request.phase,
                tcg_riftbound::duel::SessionPhase::Priority(
                    tcg_riftbound::duel::PriorityPrompt::Choice { .. }
                )
            ) && let Some(cost) = view.priority_cost(c.cost_ref)
            {
                let quote = (cost.energy, cost.power);
                match c.kind {
                    0x207 => {
                        t.hide_quote = Some(quote);
                        continue;
                    }
                    0x200 | 0x201 | 0x206 => {}
                    _ => continue,
                }
                t.quotes.push(quote);
                t.quotes.sort_unstable();
                t.quotes.dedup();
                t.can_afford = Some(true);
                let printed = t.curr_cost - t.cost_delta;
                t.curr_cost = t.quotes[0].0 as i32;
                t.cost_delta = t.curr_cost - printed;
                t.alternate_cost |=
                    matches!(class, super::CandidateClass::Executable(Verb::PlayAlt1));
            }
        }
    }
    add_history(&mut g, history, actor, view.turn);
    let known_deck_positions = view
        .known_deck_positions()
        .into_iter()
        .filter_map(|p| {
            let c = view
                .cards_in(p.zone)?
                .iter()
                .find(|c| c.handle == p.handle)?;
            Some((c.owner == actor, p.slot, c.definition.0))
        })
        .collect();
    for (def, n) in chain_seen {
        *seen.entry(def).or_default() += n
    }
    let mut revealed = BTreeSet::new();
    for event in view.information_events() {
        use tcg_riftbound::duel::InformationEvent::*;
        match event {
            DeckTopRevealed { player, card, .. }
            | InspectedDeckCardRevealed { player, card, .. } => {
                revealed.insert((*player == actor, card.0));
            }
            HandRevealed(event) => {
                revealed.extend(event.cards.iter().map(|c| (event.player == actor, c.0)))
            }
            _ => {}
        }
    }
    let revealed_faces = revealed.into_iter().collect();
    let registered = duel.remaining_registered_main(
        actor,
        match &deck {
            Decklist::UnknownToViewer => None,
            Decklist::KnownToViewer(d) => Some(&d.main_counts),
        },
    )?;
    let mut own_pool = None;
    let (decklist_visibility, opp_pool) = if let Some([own, other]) = registered {
        let flat = |counts: BTreeMap<tcg_core::CardDefId, u16>| {
            counts.into_iter().map(|(d, n)| (d.0, n)).collect()
        };
        own_pool = Some(flat(own));
        let visibility = match deck {
            Decklist::UnknownToViewer => OppDecklistVisibility::UnknownToViewer,
            Decklist::KnownToViewer(_) => OppDecklistVisibility::KnownToViewer,
        };
        (visibility, flat(other))
    } else {
        match deck {
            Decklist::UnknownToViewer => (OppDecklistVisibility::UnknownToViewer, BTreeMap::new()),
            Decklist::KnownToViewer(deck) => (
                OppDecklistVisibility::KnownToViewer,
                deck.main_counts
                    .iter()
                    .filter_map(|(d, n)| {
                        let remaining = n.saturating_sub(seen.get(&d.0).copied().unwrap_or(0));
                        (remaining > 0).then_some((d.0, remaining))
                    })
                    .collect(),
            ),
        }
    };
    let untrimmed_len = g.tokens.len();
    let relations = g.trim();
    let mut global = GlobalStateVec {
        turn: view.turn,
        starting_seat_is_own: first.map(|s| s == actor),
        is_my_turn: view.active == actor,
        steps_in_turn: history.clock(actor, view.turn).map(|(steps, _)| steps),
        has_priority: view.priority == Some(actor),
        phase_id: view.phase as u8,
        window_type: window_index(duel.turn().priority().window()) as u8,
        chain_len: chain.len(),
        is_chain_window: !chain.is_empty(),
        showdown_site: showdown.and_then(|s| g.index.zones.get(&s.battlefield).copied()),
        attacker_is_own: showdown.map(|s| s.attacker == actor),
        focus_is_own: showdown.and_then(|s| s.focus).map(|s| s == actor),
        ..Default::default()
    };
    record_schema(&mut global, schema);
    let mut world = UniversalWorldIr {
        abi: FEAT_ABI_VERSION,
        viewer: actor.index(),
        request: u64::from(request.request.get()),
        global,
        players,
        tokens: g.tokens,
        relations,
        ordered_targets: g.links,
        decklist_visibility,
        own_pool,
        syn_bitmask_u16: None,
        syn_entity_scalars: None,
        opp_pool,
        known_deck_positions,
        revealed_faces,
        untrimmed_len,
    };
    for (index, seat) in seats.into_iter().enumerate() {
        let discounts = duel
            .public_play_discounts(actor, seat)
            .map_err(|e| e.to_string())?;
        let mut totals = BTreeMap::<_, [u32; 2]>::new();
        for modifier in discounts.modifiers {
            let source = *g
                .index
                .cards
                .get(&modifier.source)
                .ok_or("missing public discount source")?;
            let destination = *g
                .index
                .zones
                .get(&modifier.destination)
                .ok_or("missing public discount destination")?;
            let t = &mut world.tokens[source].entity;
            t.cost_modifiers.push(PublicDiscount {
                beneficiary_is_own: index == 0,
                destination,
                route: modifier.route as u8,
                resource: modifier.resource,
                amount: modifier.amount,
                floor: modifier.floor,
                once_per_turn: modifier.once_per_turn,
                consumed: modifier.consumed,
            });
            if !modifier.once_per_turn && !modifier.consumed {
                let pair = totals.entry((modifier.route, destination)).or_default();
                let amount = &mut pair[usize::from(modifier.resource != pack.energy_resource)];
                *amount = amount.saturating_add(modifier.amount);
            }
        }
        let player = &mut world.players[index];
        player.one_shot_discount = Some(discounts.next_energy);
        player.one_shot_power_discount = Some(discounts.next_power);
        player.persistent_discount = Some(totals.values().map(|v| v[0]).max().unwrap_or(0));
        player.persistent_power_discount = Some(totals.values().map(|v| v[1]).max().unwrap_or(0));
    }
    world.validate()?;
    inspect(&g.index);
    RequestCodec::new(
        session,
        request,
        world,
        g.index,
        schema,
        candidates,
        &activation_routes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordered_multigraph_and_eviction() {
        let build = |reverse: bool| {
            let mut g = Graph::default();
            for _ in 0..4 {
                g.zone(TokenKind::ChainItem, None, false);
            }
            for (i, targets) in [[2, 3], if reverse { [3, 2] } else { [2, 3] }]
                .into_iter()
                .enumerate()
            {
                for (ordinal, target) in targets.into_iter().enumerate() {
                    g.target(i, target, 0, ordinal)
                }
            }
            for n in 0..40 {
                g.target(0, 2, 1, n)
            }
            (g.trim(), g.links)
        };
        let (matrix, a) = build(false);
        let (other, b) = build(true);
        assert_eq!(matrix, other);
        assert_eq!(a.len(), 44);
        assert_ne!(a, b);
        assert_eq!(a[43].ordinal, 39);
        assert_eq!(matrix.get(0, 2), 1 << 6);
        assert_eq!(matrix.get(2, 0), 1 << 7);
        let mut g = Graph::default();
        for _ in 0..250 {
            g.zone(TokenKind::Card, None, false);
        }
        for _ in 0..6 {
            let i = g.zone(TokenKind::Card, None, false);
            g.grave.push(i);
        }
        for n in 0..4 {
            let i = g.push(
                TokenKind::Event,
                Some(n),
                ZoneTopology::Ordered1D,
                n as usize,
            );
            g.history.push(i);
        }
        g.link(256, 0, Relation::HistTarget);
        let matrix = g.trim();
        assert_eq!(g.tokens.len(), 256);
        assert_eq!(g.tokens[255].header.definition, Some(0));
        assert_eq!(matrix.get(255, 0), 1 << 14);
    }
}
