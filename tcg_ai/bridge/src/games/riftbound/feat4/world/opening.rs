use super::super::Symbol;
use super::*;
use crate::common::schema::BridgeAction;
use tcg_riftbound::setup::{Opening, OpeningProgress};

pub struct OpeningCodec {
    pub world: UniversalWorldIr,
    paths: BTreeMap<Vec<Symbol>, Vec<u16>>,
    handles: Vec<OpaqueHandle>,
    actor: SeatId,
    request: u32,
}
impl OpeningCodec {
    pub fn mask(&self, path: &[Symbol]) -> Vec<Symbol> {
        self.paths
            .keys()
            .filter_map(|s| s.strip_prefix(path)?.first().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
    pub fn encode(&self, choice: &[u16]) -> Option<Vec<Symbol>> {
        let mut indices = choice.to_vec();
        indices.sort_unstable();
        self.paths
            .iter()
            .find_map(|(p, v)| (v == &indices).then(|| p.clone()))
    }
    pub fn decode(&self, path: &[Symbol]) -> Option<BridgeAction> {
        Some(BridgeAction::Set(self.paths.get(path)?.clone()))
    }
    pub fn submit<R: RngSource + Clone>(
        &self,
        opening: &mut Opening<R>,
        path: &[Symbol],
    ) -> Result<(), String> {
        let chosen: Vec<_> = self
            .paths
            .get(path)
            .ok_or("invalid mulligan path")?
            .iter()
            .map(|&i| self.handles[usize::from(i)])
            .collect();
        opening
            .submit_mulligan(self.actor, self.request, &chosen)
            .map_err(|e| e.to_string())
    }
}
pub fn encode_opening<R: RngSource + Clone>(
    opening: &Opening<R>,
    pack: &LoadedPack,
    deck: Decklist<'_>,
) -> Result<OpeningCodec, String> {
    encode_opening_with_inventory(opening, pack, deck, None)
}

pub(crate) fn encode_opening_with_inventory<R: RngSource + Clone>(
    opening: &Opening<R>,
    pack: &LoadedPack,
    deck: Decklist<'_>,
    own: Option<&LoadedDeck>,
) -> Result<OpeningCodec, String> {
    let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
        return Err("no mulligan".into());
    };
    let seats = [actor, SeatId::new(1 - actor.index()).unwrap()];
    let view = opening.observe(actor).ok_or("missing opening view")?;
    let zones = opening.zones();
    let zone = |s, r| zones.owned(s, r).unwrap();
    let mut g = Graph::default();
    g.zone(TokenKind::GameState, None, false);
    g.zone(TokenKind::Player, None, false);
    g.zone(TokenKind::Player, None, false);
    g.tokens[1].entity.is_own = true;
    let players = seats.map(|s| {
        let hand = zone(s, SeatZone::Hand);
        let count = view.zone_total(hand).unwrap_or(0);
        PlayerHeaderVec {
            is_own: s == actor,
            win_target: opening.victory_target(),
            distance_to_win: opening.victory_target(),
            pending_hold_score: Some(0),
            one_shot_discount: Some(0),
            one_shot_power_discount: Some(0),
            persistent_discount: Some(0),
            persistent_power_discount: Some(0),
            acted_this_turn: Some(false),
            hand_count: count,
            hidden_hand_count: count - view.cards_in(hand).unwrap_or_default().len() as u16,
            deck_left: view.zone_total(zone(s, SeatZone::Deck)).unwrap_or(0),
            ..Default::default()
        }
    });
    for kind in [
        TokenKind::LegendChampion,
        TokenKind::Base,
        TokenKind::Battlefield,
        TokenKind::Hand,
        TokenKind::Chain,
        TokenKind::Temporary,
        TokenKind::Graveyard,
        TokenKind::History,
    ] {
        if kind == TokenKind::Battlefield {
            for field in opening.battlefields() {
                let i = g.zone(kind, None, false);
                g.tokens[i].header.definition = Some(field.definition.0)
            }
            continue;
        }
        let roles: &[SeatZone] = match kind {
            TokenKind::LegendChampion => &[SeatZone::Legend, SeatZone::Champion],
            TokenKind::Base => &[SeatZone::Base, SeatZone::Runes],
            TokenKind::Hand => &[SeatZone::Hand],
            TokenKind::Graveyard => &[SeatZone::Trash],
            _ => &[],
        };
        if roles.is_empty() {
            g.zone(kind, None, true);
            continue;
        }
        for (p, s) in seats.into_iter().enumerate() {
            let i = g.zone(kind, Some(p + 1), false);
            for &role in roles {
                let mut faces = view.cards_in(zone(s, role)).unwrap_or_default().to_vec();
                faces.sort_by_key(|c| (c.definition, c.orientation, c.handle));
                for c in faces {
                    let j = g.push(
                        TokenKind::Card,
                        Some(c.definition.0),
                        ZoneTopology::UnorderedSet,
                        0,
                    );
                    g.index.cards.insert(c.handle, j);
                    let meta = pack.quick_meta(c.definition);
                    g.tokens[j].header.role = card_role(meta, role == SeatZone::Champion);
                    let entity = &mut g.tokens[j].entity;
                    entity.curr_atk = i32::from(meta.might);
                    entity.curr_hp = entity.curr_atk;
                    entity.remaining_hp = entity.curr_hp;
                    entity.curr_cost = i32::from(meta.energy);
                    entity.can_afford = meta
                        .has_printed_cost
                        .then_some(meta.energy == 0 && meta.power == 0);
                    entity.is_resource_card = meta.is_rune;
                    entity.summoning_sick = meta.is_unit.then_some(false);
                    entity.is_exhausted = c.orientation != READY;
                    for k in 0..35 {
                        if c.keywords.contains(k) {
                            entity.keywords |= 1 << k
                        }
                    }
                    entity.is_own = s == actor;
                    g.edges
                        .extend([(j, p + 1, Relation::ControlledBy), (j, i, Relation::InZone)]);
                }
            }
        }
    }
    let inventory = |s: SeatId, d: &LoadedDeck| -> Result<BTreeMap<u32, u16>, String> {
        let mut counts = d.main_counts.clone();
        for role in [SeatZone::Hand, SeatZone::Champion] {
            for c in view.cards_in(zone(s, role)).unwrap_or_default() {
                let n = counts
                    .get_mut(&c.definition)
                    .ok_or("unknown opening main card")?;
                *n = n.checked_sub(1).ok_or("extra opening copy")?;
            }
        }
        let p = &players[usize::from(s != actor)];
        if counts.values().map(|&n| usize::from(n)).sum::<usize>()
            != usize::from(p.deck_left) + usize::from(p.hidden_hand_count)
        {
            return Err("opening pool size mismatch".into());
        }
        Ok(counts
            .into_iter()
            .filter(|(_, n)| *n > 0)
            .map(|(d, n)| (d.0, n))
            .collect())
    };
    let own_pool = own.map(|d| inventory(actor, d)).transpose()?;
    let (visibility, pool) = match deck {
        Decklist::UnknownToViewer => (OppDecklistVisibility::UnknownToViewer, BTreeMap::new()),
        Decklist::KnownToViewer(d) if own.is_some() => (
            OppDecklistVisibility::KnownToViewer,
            inventory(seats[1], d)?,
        ),
        Decklist::KnownToViewer(d) => {
            let mut counts = d.main_counts.clone();
            for role in [SeatZone::Hand, SeatZone::Champion] {
                for c in view.cards_in(zone(seats[1], role)).unwrap_or_default() {
                    if let Some(n) = counts.get_mut(&c.definition) {
                        *n = n.saturating_sub(1)
                    }
                }
            }
            (
                OppDecklistVisibility::KnownToViewer,
                counts
                    .into_iter()
                    .filter(|(_, n)| *n > 0)
                    .map(|(d, n)| (d.0, n))
                    .collect(),
            )
        }
    };
    let relations = g.trim();
    let ChoiceSchema::Set { min, max } = view.choice_schema().ok_or("opening shape absent")? else {
        return Err("unexpected opening shape".into());
    };
    let world = UniversalWorldIr {
        abi: FEAT_ABI_VERSION,
        viewer: actor.index(),
        request: (1u64 << 32) + u64::from(request_id),
        global: GlobalStateVec {
            steps_in_turn: Some(0),
            starting_seat_is_own: Some(view.first == actor),
            turn: view.turn,
            shape: 1,
            min,
            max,
            ..Default::default()
        },
        players,
        untrimmed_len: g.tokens.len(),
        tokens: g.tokens,
        relations,
        ordered_targets: vec![],
        decklist_visibility: visibility,
        own_pool,
        syn_bitmask_u16: None,
        syn_entity_scalars: None,
        opp_pool: pool,
        known_deck_positions: vec![],
        revealed_faces: vec![],
    };
    world.validate()?;
    let handles = view
        .candidates()
        .ok_or("missing mulligan candidates")?
        .iter()
        .map(|c| c.subject.ok_or("missing mulligan handle"))
        .collect::<Result<Vec<_>, _>>()?;
    let indices: Vec<_> = (0..handles.len() as u16).collect();
    let schema = ChoiceSchema::Set { min, max };
    let mut paths = BTreeMap::new();
    let mut todo = vec![vec![]];
    while let Some(native) = todo.pop() {
        if schema.accepts_selection(&indices, &native) {
            let mut keys: Vec<_> = native
                .iter()
                .map(|&i| {
                    Symbol::Pointer(world.key(g.index.cards[&handles[usize::from(i)]]).unwrap())
                })
                .collect();
            keys.sort_unstable();
            let mut seq = vec![Symbol::Verb(Verb::MulliganSwap)];
            seq.extend(keys);
            seq.push(Symbol::Verb(Verb::Stop));
            paths.insert(seq, native.clone());
        }
        if native.len() < usize::from(max) {
            for &i in &indices {
                if native.last().is_none_or(|&last| i > last) {
                    let mut next = native.clone();
                    next.push(i);
                    todo.push(next)
                }
            }
        }
    }
    Ok(OpeningCodec {
        world,
        paths,
        handles,
        actor,
        request: request_id,
    })
}
