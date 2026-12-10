//! Native feat4 environment. Opening and duel requests share the same scoped
//! action wire; no legacy folding, policies, cached privileged features or logits.
use super::{
    Decklist, OpeningCodec, PublicHistory, RequestCodec, Symbol, encode_opening, encode_request,
};
use crate::{
    common::schema::BridgeAction,
    riftbound::pack_store::{LoadedDeck, LoadedPack, load_pack_and_decks},
    tactical_bot::{
        TacticalPersona, baseline, select_mulligan_handles, select_tactical_action_with_policy,
    },
    v4::{OppDecklistVisibility, RequestEntityKey, UniversalWorldIr, Verb},
};
use std::{collections::BTreeSet, path::Path};
use tcg_core::{SeatId, ZoneId, random::Xoshiro256PlusPlus};
use tcg_riftbound::{
    duel::{Duel, RiftboundSession, SessionProgress, SessionRequest},
    hidden::FACE_DOWN,
    setup::{Opening, OpeningProgress, PreparedOpening, SeatZone},
};

type Rng = Xoshiro256PlusPlus;
type Session = RiftboundSession<'static, Rng>;
/// A row is [kind, value, viewer, request]. Nonpointers have zero scope.
pub type WirePath = Vec<[u64; 4]>;
const VERBS: [Verb; 32] = {
    use Verb::*;
    [
        Stop,
        Pass,
        EndTurn,
        AcceptOrPay,
        DeclineOrSkip,
        Play,
        PlayAlt1,
        PlayAlt2,
        HideOrSet,
        RevealOrFlip,
        Move,
        Attack,
        Block,
        EquipOrAttach,
        ChangeStance,
        Activate1,
        Activate2,
        Activate3,
        ResourceTap,
        ResourceRecycle,
        PaySacOrDiscard,
        SelectTarget,
        MulliganSwap,
        ChooseSet,
        ChooseOrder,
        ChooseAllocate,
        Mode1,
        Mode2,
        Mode3,
        Mode4,
        Reserved0,
        Reserved1,
    ]
};
fn row(s: &Symbol) -> [u64; 4] {
    match s {
        Symbol::Verb(v) => [0, *v as u64, 0, 0],
        Symbol::Pointer(k) => [1, k.index as u64, k.viewer.into(), k.request],
        Symbol::Integer(n) => [2, (*n).into(), 0, 0],
    }
}
pub fn to_wire(path: &[Symbol]) -> WirePath {
    path.iter().map(row).collect()
}
pub fn from_wire(path: &[[u64; 4]]) -> Result<Vec<Symbol>, String> {
    path.iter()
        .map(|&s| match s {
            [0, v @ 0..=31, 0, 0] => Ok(Symbol::Verb(VERBS[v as usize])),
            [1, index, viewer @ 0..=1, request] => Ok(Symbol::Pointer(RequestEntityKey {
                index: index.try_into().map_err(|_| "pointer overflow")?,
                viewer: viewer as u8,
                request,
            })),
            [2, n @ 0..=15, 0, 0] => Ok(Symbol::Integer(n as u8)),
            _ => Err("invalid feat4 symbol or scope".into()),
        })
        .collect()
}

/// CSR paths for either a list of complete actions or one allowed-symbol list per prefix.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PackedPaths {
    pub offsets: Vec<u64>,
    pub symbols: WirePath,
}
impl PackedPaths {
    pub fn pack(paths: &[Vec<Symbol>]) -> Self {
        let mut offsets = Vec::with_capacity(paths.len() + 1);
        let mut symbols = Vec::with_capacity(paths.iter().map(Vec::len).sum());
        offsets.push(0);
        for path in paths {
            symbols.extend(path.iter().map(row));
            offsets.push(symbols.len() as u64);
        }
        Self { offsets, symbols }
    }
}

pub struct SearchRoot<'a> {
    pub session: &'a Session,
    pub request: SessionRequest,
    pub history: &'a PublicHistory,
    pub first: Option<SeatId>,
    pub pack: &'static LoadedPack,
    pub own: &'a LoadedDeck,
    /// Only public lists, in absolute seat order. None for a closed-list request.
    pub decks: Option<[&'a LoadedDeck; 2]>,
}

#[derive(Clone)]
enum State {
    Mulligan(Box<Opening<Rng>>),
    Main(Box<Session>, SessionRequest),
    Finished(SeatId),
}
#[derive(Clone)]
struct Slot {
    state: State,
    history: PublicHistory,
    first: SeatId,
    decks: [usize; 2],
}

pub enum Decision<'a> {
    Opening(OpeningCodec),
    Main(RequestCodec<'a, 'static, Rng>),
}
impl Decision<'_> {
    pub fn world(&self) -> &UniversalWorldIr {
        match self {
            Self::Opening(c) => &c.world,
            Self::Main(c) => &c.world,
        }
    }
    pub fn into_world(self) -> UniversalWorldIr {
        match self {
            Self::Opening(c) => c.world,
            Self::Main(c) => c.world,
        }
    }
    pub fn encode(&self, action: &BridgeAction) -> Option<Vec<Symbol>> {
        match (self, action) {
            (Self::Opening(c), BridgeAction::Set(s)) => c.encode(s),
            (Self::Opening(_), _) => None,
            (Self::Main(c), a) => c.encode(a),
        }
    }
    pub fn decode(&self, path: &[Symbol]) -> Option<BridgeAction> {
        match self {
            Self::Opening(c) => c.decode(path),
            Self::Main(c) => c.decode(path),
        }
    }
    pub fn mask(&self, prefix: &[Symbol]) -> Vec<Symbol> {
        match self {
            Self::Opening(c) => c.mask(prefix),
            Self::Main(c) => c.mask(prefix),
        }
    }
    /// Every mask used to teacher-force a legal path, including the final STOP.
    pub fn path_masks(&self, path: &[Symbol]) -> Result<Vec<Vec<Symbol>>, String> {
        self.decode(path).ok_or("invalid complete sequence")?;
        Ok((0..path.len()).map(|i| self.mask(&path[..i])).collect())
    }
    pub fn legal_sequences(&self, limit: usize) -> (Vec<Vec<Symbol>>, bool) {
        if let Self::Main(c) = self {
            return c.legal_sequences(limit);
        }
        let mut paths = vec![];
        let mut stack = vec![vec![]];
        while let Some(p) = stack.pop() {
            if self.decode(&p).is_some() {
                if paths.len() == limit {
                    return (paths, false);
                }
                paths.push(p);
            } else {
                for s in self.mask(&p).into_iter().rev() {
                    let mut next = p.clone();
                    next.push(s);
                    stack.push(next);
                }
            }
        }
        (paths, true)
    }
}

pub struct EnvPool {
    pub pack: &'static LoadedPack,
    /// Public catalog of permitted deck templates, not slot-to-deck mappings.
    pub catalog: Vec<LoadedDeck>,
    slots: Vec<Option<Slot>>,
    visibility: OppDecklistVisibility,
    enable_privileged: bool,
}
impl EnvPool {
    pub fn new(
        pack_path: &Path,
        decks_dir: &Path,
        size: usize,
        visibility: OppDecklistVisibility,
    ) -> Result<Self, String> {
        if size == 0 {
            return Err("a feat4 pool needs at least one slot".into());
        }
        let (pack, catalog) = load_pack_and_decks(pack_path, decks_dir)?;
        Ok(Self {
            pack,
            catalog,
            slots: vec![None; size],
            visibility,
            enable_privileged: false,
        })
    }
    /// Opt in at construction time. The inference pool never caches hidden cards.
    pub fn with_privileged(mut self, enabled: bool) -> Self {
        self.enable_privileged = enabled;
        self
    }

    /// Training only. Rows are raw definition, kind (hand, concealed, deck),
    /// viewer ownership, and zero-based position in the corresponding stream.
    pub fn privileged_cards(&self, id: usize, top_k: usize) -> Result<Vec<[u64; 4]>, String> {
        if !self.enable_privileged {
            return Err("privileged observation is disabled on this feat4 pool".into());
        }
        let (world, zones, actor, session) = match &self.slot(id)?.state {
            State::Mulligan(o) => {
                let OpeningProgress::Mulligan { actor, .. } = o.advance() else {
                    return Err("stale opening".into());
                };
                (o.world(), o.zones(), actor, None)
            }
            State::Main(s, r) => (s.duel().world(), s.duel().zones(), r.actor, Some(s)),
            State::Finished(_) => return Err("finished slot has no privileged frame".into()),
        };
        let other = SeatId::new(1 - actor.index()).ok_or("invalid opponent")?;
        let mut rows = Vec::new();
        let hand = zones.owned(other, SeatZone::Hand).ok_or("missing hand")?;
        // Seen hand faces and revealed backs are fixed in the public belief
        // layout. Keep only the unknown slots, in physical zone order.
        let view = session.and_then(|s| s.observe(actor));
        let concealed = zones.concealed.into_iter().chain(
            zones
                .additional_battlefield(world)
                .map(|site| ZoneId(site.0 + 1)),
        );
        let mut next = [0, 0];
        for zone in std::iter::once(hand).chain(concealed) {
            let kind = usize::from(zone != hand);
            let visible = view
                .as_ref()
                .and_then(|v| v.cards_in(zone))
                .unwrap_or_default();
            for &entity in world.members(zone).ok_or("missing hidden zone")? {
                if session.is_some_and(|s| {
                    visible.iter().any(|card| {
                        s.duel()
                            .visible_choice_entity(actor, card.handle)
                            .is_some_and(|e| e.entity == entity)
                    })
                }) {
                    continue;
                }
                let card = world.entity(entity).ok_or("missing hidden card")?;
                if kind == 1 && (card.controller != other || card.orientation != FACE_DOWN) {
                    continue;
                }
                rows.push([u64::from(card.definition.0), kind as u64, 0, next[kind]]);
                next[kind] += 1;
            }
        }
        for seat in [actor, other] {
            let deck = zones
                .owned(seat, SeatZone::Deck)
                .and_then(|z| world.members(z))
                .ok_or("missing main deck")?;
            for (i, &entity) in deck.iter().take(top_k).enumerate() {
                let card = world.entity(entity).ok_or("missing deck card")?;
                rows.push([
                    u64::from(card.definition.0),
                    2,
                    u64::from(seat == actor),
                    i as u64,
                ]);
            }
        }
        Ok(rows)
    }

    /// A repeatable read-only teacher. Only seat-visible candidates participate.
    /// No lookahead into cloned hidden states, no slot or gameplay RNG advances.
    pub fn tactical_actions(
        &self,
        temperature: f32,
        epsilon: f32,
        legacy: bool,
    ) -> Result<Vec<(usize, WirePath)>, String> {
        if !temperature.is_finite() || temperature < 0.0 || !(0.0..=1.0).contains(&epsilon) {
            return Err("expected finite temperature >= 0 and epsilon in [0,1]".into());
        }
        let persona = TacticalPersona {
            use_clone_lookahead: false,
            lookahead_weight: 0.0,
            ..Default::default()
        };
        let mut actions = Vec::with_capacity(self.num_envs());
        for id in 0..self.num_envs() {
            if self.winner(id)?.is_some() {
                continue;
            }
            let codec = self.decision(id)?;
            let actor = SeatId::new(codec.world().viewer).ok_or("invalid viewer")?;
            let action = match &self.slot(id)?.state {
                State::Mulligan(o) => {
                    let view = o.observe(actor).ok_or("missing opening projection")?;
                    let zone = o
                        .zones()
                        .owned(actor, SeatZone::Hand)
                        .ok_or("missing hand")?;
                    let picks =
                        select_mulligan_handles(&view, self.pack, zone, persona.mulligan_max_cost);
                    let indices = view
                        .candidates()
                        .ok_or("missing mulligan candidates")?
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| c.subject.is_some_and(|h| picks.contains(&h)))
                        .map(|(i, _)| i as u16)
                        .collect();
                    BridgeAction::Set(indices)
                }
                State::Main(session, request) => {
                    let view = session.observe(actor).ok_or("missing seat projection")?;
                    // Exclude Deferred options before epsilon sampling. Both
                    // teachers return a representative index for Option only.
                    let candidates = view.candidates().ok_or("missing candidates")?;
                    let native: Vec<_> = (0..candidates.len())
                        .filter_map(|i| u16::try_from(i).ok())
                        .filter(|&i| codec.encode(&BridgeAction::Option(i)).is_some())
                        .collect();
                    let seed = codec.world().request ^ ((id as u64) << 32) ^ 0x5851_f42d_4c95_7f2d;
                    let mut rng = Rng::from_seed(seed);
                    let selected = if legacy {
                        baseline::select_tactical_action_public(
                            session,
                            self.pack,
                            *request,
                            &persona,
                            temperature,
                            epsilon,
                            &mut rng,
                            &native,
                        )
                    } else {
                        select_tactical_action_with_policy(
                            session,
                            self.pack,
                            *request,
                            &persona,
                            temperature,
                            epsilon,
                            &mut rng,
                            &native,
                        )
                        .action
                    };
                    match selected {
                        BridgeAction::Option(i) => BridgeAction::Option(
                            *native
                                .get(usize::from(i))
                                .ok_or("invalid tactical option")?,
                        ),
                        action => action,
                    }
                }
                State::Finished(_) => unreachable!(),
            };
            let path = codec
                .encode(&action)
                .ok_or_else(|| format!("invalid tactical action {action:?} at slot {id}"))?;
            actions.push((id, to_wire(&path)));
        }
        Ok(actions)
    }
    pub fn privileged_enabled(&self) -> bool {
        self.enable_privileged
    }
    pub fn num_envs(&self) -> usize {
        self.slots.len()
    }
    pub fn reset(&mut self, games: &[(usize, usize, u64)]) -> Result<(), String> {
        self.reset_with_first(games, None)
    }

    /// Replays may fix the starting seat instead of consuming a random draw.
    pub fn reset_with_first(
        &mut self,
        games: &[(usize, usize, u64)],
        first_seat: Option<u8>,
    ) -> Result<(), String> {
        let first = match first_seat {
            Some(index @ 0..=1) => SeatId::new(index),
            Some(_) => return Err("first_seat must be 0 or 1".into()),
            None => None,
        };
        if games.len() != self.slots.len() {
            return Err("expected one matchup per slot".into());
        }
        let next = games
            .iter()
            .map(|&(a, b, seed)| {
                let spec = |n| {
                    self.catalog
                        .get(n)
                        .map(|d: &LoadedDeck| &d.spec)
                        .ok_or("deck index out of bounds")
                };
                let opening = PreparedOpening::new(&self.pack.view, [spec(a)?, spec(b)?])
                    .map_err(|e| e.to_string())?
                    .start(first, Rng::from_seed(seed))
                    .map_err(|e| e.to_string())?;
                Ok(Some(Slot {
                    first: opening.first(),
                    decks: [a, b],
                    history: PublicHistory::from_opening(),
                    state: State::Mulligan(Box::new(opening)),
                }))
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.slots = next;
        Ok(())
    }
    fn slot(&self, id: usize) -> Result<&Slot, String> {
        self.slots
            .get(id)
            .ok_or("slot out of range")?
            .as_ref()
            .ok_or_else(|| "slot requires reset".into())
    }
    pub fn winner(&self, id: usize) -> Result<Option<u8>, String> {
        Ok(match self.slot(id)?.state {
            State::Finished(s) => Some(s.index()),
            _ => None,
        })
    }
    pub fn root(&self, id: usize) -> Result<SearchRoot<'_>, String> {
        let slot = self.slot(id)?;
        let State::Main(session, request) = &slot.state else {
            return Err("search requires an active post-mulligan request".into());
        };
        let decks = (self.visibility == OppDecklistVisibility::KnownToViewer)
            .then(|| slot.decks.map(|i| &self.catalog[i]));
        Ok(SearchRoot {
            session,
            request: *request,
            history: &slot.history,
            first: Some(slot.first),
            pack: self.pack,
            own: &self.catalog[slot.decks[usize::from(request.actor.index())]],
            decks,
        })
    }
    fn opponent(&self, decks: &[usize; 2], actor: SeatId) -> Decklist<'_> {
        match self.visibility {
            OppDecklistVisibility::UnknownToViewer => Decklist::UnknownToViewer,
            OppDecklistVisibility::KnownToViewer => {
                Decklist::KnownToViewer(&self.catalog[decks[1 - usize::from(actor.index())]])
            }
        }
    }
    pub fn decision(&self, id: usize) -> Result<Decision<'_>, String> {
        let slot = self.slot(id)?;
        match &slot.state {
            State::Mulligan(o) => {
                let OpeningProgress::Mulligan { actor, .. } = o.advance() else {
                    return Err("stale opening".into());
                };
                Ok(Decision::Opening(encode_opening(
                    o,
                    self.pack,
                    self.opponent(&slot.decks, actor),
                )?))
            }
            State::Main(s, r) => Ok(Decision::Main(encode_request(
                s,
                *r,
                self.pack,
                Some(slot.first),
                self.opponent(&slot.decks, r.actor),
                slot.history.for_viewer(r.actor),
            )?)),
            State::Finished(_) => Err("finished slot has no ballot".into()),
        }
    }
    /// Stage all changes before committing, including public history and RNG.
    /// A malformed action in a later slot must not advance an earlier game.
    pub fn step(&mut self, actions: &[(usize, Vec<Symbol>)]) -> Result<(), String> {
        let mut seen = BTreeSet::new();
        let mut pending = Vec::with_capacity(actions.len());
        for (id, path) in actions {
            if !seen.insert(*id) {
                return Err("duplicate slot in feat4 batch".into());
            }
            let mut next = self.slot(*id)?.clone();
            next.state = match next.state {
                State::Mulligan(mut opening) => {
                    let Decision::Opening(c) = self.decision(*id)? else {
                        unreachable!()
                    };
                    c.submit(&mut opening, path)?;
                    if matches!(opening.advance(), OpeningProgress::Mulligan { .. }) {
                        State::Mulligan(opening)
                    } else {
                        let entry = opening
                            .into_beginning()
                            .ok_or("opening did not enter beginning")?;
                        let d = Duel::from_prepared(
                            &self.pack.view,
                            entry,
                            self.pack.default_rules.clone(),
                        )
                        .map_err(|e| e.to_string())?;
                        let mut s = Box::new(Session::new(d));
                        let p = s.advance().map_err(|e| e.to_string())?;
                        State::advance(s, p)
                    }
                }
                State::Main(mut s, r) => {
                    let p = next.history.step(
                        &mut s,
                        r,
                        self.pack,
                        Some(next.first),
                        self.opponent(&next.decks, r.actor),
                        path,
                    )?;
                    State::advance(s, p)
                }
                State::Finished(_) => return Err("cannot advance finished slot".into()),
            };
            pending.push((*id, next));
        }
        for (id, slot) in pending {
            self.slots[id] = Some(slot)
        }
        Ok(())
    }
}
impl State {
    fn advance(s: Box<Session>, p: SessionProgress) -> Self {
        match p {
            SessionProgress::Choice(r) => Self::Main(s, r),
            SessionProgress::Finished { winner } => Self::Finished(winner),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        common::folding::FoldingConfig, riftbound::adapter::RiftboundEnvPoolCore,
        v4::pack::PackedWorldBatch,
    };

    #[test]
    #[ignore = "requires signed V136 card data"]
    fn feat4_training_views_are_opt_in_and_teachers_cannot_read_other_hands() {
        let (pack, decks) = crate::tests::real_pack_and_decks().expect("V136 required");
        let mut pool =
            EnvPool::new(&pack, &decks, 1, OppDecklistVisibility::UnknownToViewer).unwrap();
        pool.reset(&[(0, 1, 3000)]).unwrap();
        assert!(
            pool.privileged_cards(0, 3)
                .unwrap_err()
                .contains("disabled")
        );
        let public = pool.decision(0).unwrap().into_world();
        let teachers = |p: &EnvPool| {
            [false, true].map(|legacy| p.tactical_actions(0.6, 0.02, legacy).unwrap())
        };
        let before = teachers(&pool);
        let mut pool = pool.with_privileged(true);
        let truth = pool.privileged_cards(0, 3).unwrap();
        assert_eq!(truth.iter().filter(|c| c[1] == 0).count(), 4);
        assert_eq!(truth.iter().filter(|c| c[1] == 2).count(), 6);
        assert_eq!(pool.privileged_cards(0, 0).unwrap(), truth[..4]);
        assert_eq!(teachers(&pool), before);
        assert_eq!(pool.decision(0).unwrap().into_world(), public);
        let State::Mulligan(o) = &pool.slot(0).unwrap().state else {
            unreachable!()
        };
        let other = SeatId::new(1 - public.viewer).unwrap();
        let hand = o.zones().owned(other, SeatZone::Hand).unwrap();
        let entity = o.world().members(hand).unwrap()[0];
        let replacement = truth.iter().find(|c| c[0] != truth[0][0]).unwrap()[0];
        let fork = o
            .privacy_test_fork_with_definitions(&[(
                entity,
                tcg_core::CardDefId(replacement as u32),
            )])
            .unwrap();
        pool.slots[0].as_mut().unwrap().state = State::Mulligan(Box::new(fork));
        assert_ne!(pool.privileged_cards(0, 3).unwrap(), truth);
        assert_eq!(pool.decision(0).unwrap().into_world(), public);
        assert_eq!(teachers(&pool), before);
        assert!(pool.tactical_actions(f32::NAN, 0.0, false).is_err());
        assert!(pool.tactical_actions(0.0, 1.1, false).is_err());
    }

    #[test]
    #[ignore = "requires signed V136 Deflect replays"]
    fn feat4_trigger_target_deflect_replays_both_tournament_matches() {
        use tcg_riftbound::{
            duel::{PriorityPrompt, SessionPhase},
            triggers::target_ballot::TriggerTargetStage,
        };
        let (pack, decks) = crate::tests::real_pack_and_decks().expect("V136 required");
        let mut pool = EnvPool::new(&pack, &decks, 1, OppDecklistVisibility::UnknownToViewer)
            .unwrap()
            .with_privileged(true);
        let mut oracle = RiftboundEnvPoolCore::new(
            &pack,
            &decks,
            1,
            false,
            FoldingConfig {
                fold_forced_single: false,
                fold_equivalent_runes: false,
                expose_mulligan: true,
                ..Default::default()
            },
        )
        .unwrap();
        for (game, expected) in [((9, 27, 4011), 219), ((13, 31, 4015), 128)] {
            pool.reset(&[game]).unwrap();
            oracle.reset_all(&[game]).unwrap();
            let mut reached = false;
            for step in 0..1024 {
                let actions = oracle.select_tactical_actions(0.6, 0.02);
                let decision = pool.decision(0).unwrap();
                let private = pool.privileged_cards(0, 3).unwrap();
                assert_eq!(
                    private.iter().filter(|c| c[1] == 0).count(),
                    usize::from(decision.world().players[1].hidden_hand_count)
                );
                for legacy in [false, true] {
                    let reply = pool.tactical_actions(0.6, 0.02, legacy).unwrap();
                    assert_eq!(reply.len(), 1);
                    assert!(decision.decode(&from_wire(&reply[0].1).unwrap()).is_some());
                }
                if step == expected {
                    let root = pool.root(0).unwrap();
                    assert!(matches!(root.request.phase,
                        SessionPhase::Priority(PriorityPrompt::TriggerTarget(t)) if t.stage == TriggerTargetStage::Deflect));
                    let Decision::Main(c) = &decision else {
                        unreachable!()
                    };
                    for (index, verb) in [(0, Verb::AcceptOrPay), (1, Verb::DeclineOrSkip)] {
                        let action = BridgeAction::Option(index);
                        let path = decision.encode(&action).unwrap();
                        assert_eq!(path, [Symbol::Verb(verb), Symbol::Verb(Verb::Stop)]);
                        assert_eq!(decision.decode(&path), Some(action));
                        assert!(decision.mask(&[]).contains(&path[0]));
                        c.replay(&path).unwrap();
                    }
                    reached = true;
                }
                let path = decision.encode(&actions[0]).unwrap();
                pool.step(&[(0, path)]).unwrap();
                let result = oracle.step_all(&actions).unwrap().remove(0);
                assert!(result.error.is_none());
                assert_eq!(pool.winner(0).unwrap(), result.winner_seat);
                if result.done {
                    break;
                }
            }
            assert!(reached && pool.winner(0).unwrap().is_some());
            assert!(pool.tactical_actions(0.0, 0.0, false).unwrap().is_empty());
        }
    }

    #[test]
    fn wire_scopes_and_mask_rows_are_lossless() {
        let all = VERBS.map(Symbol::Verb);
        for (i, &v) in all.iter().enumerate() {
            assert_eq!(row(&v), [0, i as u64, 0, 0]);
        }
        let lists = vec![
            vec![],
            all.to_vec(),
            vec![
                Symbol::Pointer(RequestEntityKey {
                    viewer: 1,
                    request: u64::MAX,
                    index: 321,
                }),
                Symbol::Integer(15),
            ],
        ];
        let paths = PackedPaths::pack(&lists);
        for (i, p) in lists.iter().enumerate() {
            assert_eq!(
                from_wire(&paths.symbols[paths.offsets[i] as usize..paths.offsets[i + 1] as usize])
                    .unwrap(),
                *p
            );
        }
        for bad in [
            [0, 32, 0, 0],
            [0, 1, 0, 1],
            [1, 0, 2, 0],
            [2, 16, 0, 0],
            [3, 1, 0, 0],
        ] {
            assert!(from_wire(&[bad]).is_err());
        }
        assert_eq!(PackedPaths::pack(&[]).offsets, [0]);
        let empty = PackedWorldBatch::pack(&[]).unwrap();
        assert!(empty.frames.is_empty() && empty.pages.is_empty());
        assert_eq!(empty.into_buffers().len(), PackedWorldBatch::COLUMNS.len());
    }

    #[test]
    #[ignore = "requires signed V136 card data"]
    fn feat4_env_replays_a_complete_native_game_and_rejects_partial_batch() {
        let (pack, decks) = crate::tests::real_pack_and_decks().expect("V136 required");
        let mut pool =
            EnvPool::new(&pack, &decks, 2, OppDecklistVisibility::KnownToViewer).unwrap();
        let mut closed =
            EnvPool::new(&pack, &decks, 1, OppDecklistVisibility::UnknownToViewer).unwrap();
        let game = (0, 1, 3000);
        pool.reset(&[game, game]).unwrap();
        closed.reset(&[game]).unwrap();
        let mut oracle = RiftboundEnvPoolCore::new(
            &pack,
            &decks,
            1,
            false,
            FoldingConfig {
                fold_forced_single: false,
                fold_equivalent_runes: false,
                expose_mulligan: true,
                ..Default::default()
            },
        )
        .unwrap();
        oracle.reset_all(&[game]).unwrap();
        assert!(pool.root(0).is_err());
        let before = pool.decision(0).unwrap().into_world();
        let valid = pool
            .decision(0)
            .unwrap()
            .encode(&BridgeAction::Set(vec![]))
            .unwrap();
        assert!(pool.step(&[(0, valid.clone()), (1, vec![])]).is_err());
        assert!(pool.step(&[(0, valid.clone()), (0, valid)]).is_err());
        assert_eq!(*pool.decision(0).unwrap().world(), before);
        for step in 0..1024 {
            let actions = oracle.select_tactical_actions(0.6, 0.02);
            let decision = pool.decision(0).unwrap();
            let seq = decision
                .encode(&actions[0])
                .expect("oracle action is legal");
            let wire = from_wire(&to_wire(&seq)).unwrap();
            assert_eq!(
                decision.encode(&decision.decode(&wire).unwrap()).unwrap(),
                seq
            );
            let masks = decision.path_masks(&seq).unwrap();
            let packed = PackedPaths::pack(&masks);
            for (n, pair) in packed.offsets.windows(2).enumerate() {
                assert!(
                    from_wire(&packed.symbols[pair[0] as usize..pair[1] as usize])
                        .unwrap()
                        .contains(&seq[n])
                );
            }
            let (paths, all) = decision.legal_sequences(2);
            assert!(!paths.is_empty() && paths.len() <= 2);
            if all {
                assert!(paths.contains(&seq));
            }
            let other = closed.decision(0).unwrap();
            assert_eq!(other.encode(&actions[0]), Some(seq.clone()));
            let worlds = PackedWorldBatch::pack(&[decision.world(), other.world()]).unwrap();
            assert_eq!(worlds.frames[0][2], 0);
            assert_eq!(worlds.frames[1][2], 1);
            assert!(worlds.opp_pool.iter().all(|r| r[0] == 0));
            assert_eq!(worlds.frames[0][1], worlds.frames[1][1]);
            if step >= 2 {
                assert!(pool.root(0).unwrap().decks.is_some());
                assert!(closed.root(0).unwrap().decks.is_none());
            }
            pool.step(&[(0, seq.clone())]).unwrap();
            closed.step(&[(0, wire)]).unwrap();
            let result = oracle.step_all(&actions).unwrap().remove(0);
            assert!(result.error.is_none());
            assert_eq!(pool.winner(0).unwrap(), result.winner_seat);
            assert_eq!(closed.winner(0).unwrap(), result.winner_seat);
            if result.done {
                assert!(pool.decision(0).is_err() && pool.root(0).is_err());
                assert!(pool.step(&[(0, seq)]).is_err());
                assert_eq!(*pool.decision(1).unwrap().world(), before);
                println!(
                    "FEAT4_ENV_MATCH\t{}\t{}",
                    step + 1,
                    result.winner_seat.unwrap()
                );
                return;
            }
        }
        panic!("recorded native game did not finish");
    }
}
