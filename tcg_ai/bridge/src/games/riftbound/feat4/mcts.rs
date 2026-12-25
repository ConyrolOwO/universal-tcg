//! Riftbound implementation of the complete-world and search boundaries.
//! Neither the engine nor the simulator sees the evaluator's marginal predictions.
use super::{
    Decklist, PublicHistory, RequestCodec, Symbol,
    belief::{OpponentDeck, WorldAssignment, WorldPlan},
    encode_request,
    env::{SearchRoot, SynergyRuntime},
};
use crate::{
    common::features::{
        EntityRole, HistoryCard, Relation, TokenKind, UniversalWorldIr, Verb,
        mcts::{Position, Projection, Search, Successor, V4SearchBudget},
    },
    riftbound::pack_store::{LoadedDeck, LoadedPack},
    synergy::LoadedSynergySidecar,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};
use tcg_core::{
    CardDefId, SeatId,
    random::{RngSource, Xoshiro256PlusPlus},
};
use tcg_riftbound::duel::{RiftboundSession, SessionProgress, SessionRequest};

pub type Action = Vec<Symbol>;
pub type RiftSearch = Search<RiftPosition>;
type Session = RiftboundSession<'static, Xoshiro256PlusPlus>;

/// Cached per-node public token card definitions and board sets derived once from `UniversalWorldIr`.
///
/// Built strictly from the acting seat's public/projected `UniversalWorldIr` during `project()`,
/// avoiding any extra `encode_request()` calls and skipping all face-down hidden or unknown tokens.
#[derive(Clone, Debug, Default)]
struct PublicSynergyFrameCache {
    token_public_defs: Vec<Option<u32>>,
    token_kinds: Vec<TokenKind>,
    opp_public_threats: Vec<u32>,
    own_board_permanents: Vec<u32>,
    prior_turn_public_own_cards: Vec<u32>,
    available_energy: u32,
    /// `(token_idx, card_def, min_energy_cost)` for own visible actionable cards/permanents.
    affordable_own_actions: Vec<(usize, u32, u32)>,
}

impl PublicSynergyFrameCache {
    fn from_world(world: &UniversalWorldIr, pack: &LoadedPack) -> Self {
        let n = world.tokens.len();
        let mut token_public_defs = vec![None; n];
        let mut token_kinds = Vec::with_capacity(n);
        let mut field_containers = Vec::with_capacity(8);

        for (i, tok) in world.tokens.iter().enumerate() {
            let kind = tok.header.kind;
            token_kinds.push(kind);
            if matches!(kind, TokenKind::Base | TokenKind::Battlefield) {
                field_containers.push(i);
            }
            if !matches!(
                kind,
                TokenKind::Card
                    | TokenKind::Battlefield
                    | TokenKind::ChainItem
                    | TokenKind::ChoiceOption
            ) {
                continue;
            }
            if tok.entity.is_face_down_hidden || tok.entity.is_resource_card {
                continue;
            }
            let Some(def) = tok.header.definition else {
                continue;
            };
            if pack.quick_meta(CardDefId(def)).is_rune {
                continue;
            }
            token_public_defs[i] = Some(def);
        }

        let in_field = |idx: usize| {
            let mask = 1u16 << (Relation::InZone as u8);
            field_containers
                .iter()
                .any(|&z| world.relations.get(idx, z) & mask != 0)
        };

        let mut opp_public_threats = Vec::new();
        let mut own_board_permanents = Vec::new();
        let mut prior_turn_public_own_cards = Vec::new();
        let mut affordable_own_actions = Vec::new();
        let available_energy = world.players[0].available_resources;

        for tok in &world.tokens {
            if let Some(ev) = &tok.event
                && !ev.is_draw
                && ev.actor_is_own
                && ev.turns_ago == 0
                && !matches!(
                    ev.verb,
                    Some(
                        Verb::Pass
                            | Verb::EndTurn
                            | Verb::HideOrSet
                            | Verb::ResourceTap
                            | Verb::ResourceRecycle
                            | Verb::DeclineOrSkip
                    )
                )
                && let HistoryCard::Public(def) = ev.card
                && !pack.quick_meta(CardDefId(def)).is_rune
                && !prior_turn_public_own_cards.contains(&def)
            {
                prior_turn_public_own_cards.push(def);
            }
        }

        for (i, tok) in world.tokens.iter().enumerate() {
            let Some(def) = token_public_defs[i] else {
                continue;
            };
            let kind = tok.header.kind;
            if kind == TokenKind::Battlefield {
                if tok.entity.controller_is_own == Some(true)
                    && !own_board_permanents.contains(&def)
                {
                    own_board_permanents.push(def);
                }
                affordable_own_actions.push((i, def, 0));
                continue;
            }
            if !tok.entity.is_own {
                let is_threat =
                    (kind == TokenKind::Card && in_field(i)) || kind == TokenKind::ChainItem;
                if is_threat && !opp_public_threats.contains(&def) {
                    opp_public_threats.push(def);
                }
                continue;
            }
            if kind == TokenKind::Card {
                let on_board = in_field(i) || tok.header.role == EntityRole::Legend;
                if on_board && !own_board_permanents.contains(&def) {
                    own_board_permanents.push(def);
                }
                let min_play_quote = tok.entity.quotes.iter().map(|q| q.0).min();
                let min_act_quote = tok.entity.activation_quotes.iter().map(|(_, q)| q.0).min();
                let cost = match (min_play_quote, min_act_quote) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) if on_board && !tok.entity.is_exhausted => Some(0),
                    (None, None) if tok.entity.can_afford == Some(true) => {
                        Some(tok.entity.curr_cost.max(0) as u32)
                    }
                    _ => None,
                };
                if let Some(c) = cost
                    && c <= available_energy
                {
                    affordable_own_actions.push((i, def, c));
                }
            }
        }

        Self {
            token_public_defs,
            token_kinds,
            opp_public_threats,
            own_board_permanents,
            prior_turn_public_own_cards,
            available_energy,
            affordable_own_actions,
        }
    }
}

pub struct RiftPosition {
    fold_equivalent_runes: bool,
    suppress_basic_runes: bool,
    session: Session,
    request: SessionRequest,
    history: PublicHistory,
    first: Option<SeatId>,
    pack: &'static LoadedPack,
    /// Closed tournaments never retain a reference to either actual list.
    decks: Option<Arc<[LoadedDeck; 2]>>,
    seat_main_counts: [Arc<BTreeMap<CardDefId, u16>>; 2],
    world_synergy: Option<SynergyRuntime>,
    synergy: Option<Arc<LoadedSynergySidecar>>,
    synergy_cache: OnceLock<PublicSynergyFrameCache>,
}

impl RiftPosition {
    #[cfg(feature = "python")]
    pub(crate) fn session_and_request(&self) -> (&Session, SessionRequest) {
        (&self.session, self.request)
    }
    #[cfg(feature = "python")]
    pub(crate) fn pack(&self) -> &'static LoadedPack {
        self.pack
    }
    fn deck(&self) -> Decklist<'_> {
        match &self.decks {
            Some(decks) => {
                Decklist::KnownToViewer(&decks[1 - usize::from(self.request.actor.index())])
            }
            None => Decklist::UnknownToViewer,
        }
    }
    pub fn codec(&self) -> Result<RequestCodec<'_, 'static, Xoshiro256PlusPlus>, String> {
        let codec = encode_request(
            &self.session,
            self.request,
            self.pack,
            self.first,
            self.deck(),
            self.history.for_viewer(self.request.actor),
        )?;
        codec.for_policy(
            self.pack,
            self.fold_equivalent_runes,
            self.suppress_basic_runes,
        )
    }
    fn frame_cache(&self) -> Option<&PublicSynergyFrameCache> {
        if let Some(cached) = self.synergy_cache.get() {
            return Some(cached);
        }
        let codec = self.codec().ok()?;
        Some(
            self.synergy_cache
                .get_or_init(|| PublicSynergyFrameCache::from_world(&codec.world, self.pack)),
        )
    }
}
impl Position for RiftPosition {
    type Action = Action;
    fn main_turn(&self) -> Option<u32> {
        use tcg_riftbound::{
            duel::{PriorityPrompt, SessionPhase},
            priority::Window,
        };
        let turn = self.session.duel().turn();
        (matches!(
            self.request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ) && matches!(turn.priority().window(), Window::Main(_)))
        .then(|| turn.turn())
    }
    fn turn_number(&self) -> Option<u32> {
        Some(self.session.duel().turn().turn())
    }
    fn action_public_card_defs(&self, seq: &Action) -> Vec<u32> {
        if matches!(
            seq.first(),
            Some(Symbol::Verb(
                Verb::Pass
                    | Verb::EndTurn
                    | Verb::HideOrSet
                    | Verb::ResourceTap
                    | Verb::ResourceRecycle
                    | Verb::DeclineOrSkip
            ))
        ) {
            return Vec::new();
        }
        let Some(cache) = self.frame_cache() else {
            return Vec::new();
        };
        let mut defs = Vec::new();
        for sym in seq {
            if let Symbol::Pointer(k) = sym
                && let Some(Some(def)) = cache.token_public_defs.get(k.index)
                && !defs.contains(def)
            {
                defs.push(*def);
            }
        }
        defs
    }
    fn synergy_continuation_tier(&self, acted_this_turn: &[u32], seq: &Action) -> (u8, bool) {
        let Some(sidecar) = &self.synergy else {
            return (0, false);
        };
        let Some(Symbol::Verb(verb)) = seq.first() else {
            return (0, false);
        };
        if matches!(
            verb,
            Verb::Pass
                | Verb::EndTurn
                | Verb::HideOrSet
                | Verb::ResourceTap
                | Verb::ResourceRecycle
                | Verb::DeclineOrSkip
        ) {
            return (0, false);
        }
        let Some(cache) = self.frame_cache() else {
            return (0, false);
        };
        if acted_this_turn.is_empty() && cache.prior_turn_public_own_cards.is_empty() {
            return (0, false);
        }
        let include_battlefield = *verb == Verb::Move;
        let mut cand_buf = [0u32; 8];
        let mut cand_len = 0usize;
        for sym in seq {
            if let Symbol::Pointer(k) = sym {
                if !include_battlefield
                    && cache.token_kinds.get(k.index) == Some(&TokenKind::Battlefield)
                {
                    continue;
                }
                if let Some(Some(def)) = cache.token_public_defs.get(k.index)
                    && !cand_buf[..cand_len].contains(def)
                    && cand_len < cand_buf.len()
                {
                    cand_buf[cand_len] = *def;
                    cand_len += 1;
                }
            }
        }
        if cand_len == 0 {
            return (0, false);
        }
        let mut best_tier = 0u8;
        let mut best_loop = false;
        let mut promote = |tier: u8, on_loop: bool| {
            if (tier, on_loop) > (best_tier, best_loop) {
                best_tier = tier;
                best_loop = on_loop;
            }
        };
        for &c_raw in &cand_buf[..cand_len] {
            let c = CardDefId(c_raw);
            for &t_raw in acted_this_turn
                .iter()
                .chain(cache.prior_turn_public_own_cards.iter())
            {
                let t = CardDefId(t_raw);
                if sidecar.is_same_seat_synergy(t, c) {
                    let on_loop = sidecar.is_same_seat_loop(t, c);
                    if sidecar.is_specific_same_seat_synergy(t, c) {
                        promote(3, on_loop);
                    } else if sidecar.is_causal_same_seat_synergy(t, c) {
                        promote(2, on_loop);
                    } else {
                        promote(1, on_loop);
                    }
                }
            }
            for &opp_raw in &cache.opp_public_threats {
                let opp = CardDefId(opp_raw);
                if sidecar.answers(c, opp) {
                    if sidecar.is_specific_answer(c, opp) {
                        promote(3, false);
                    } else {
                        promote(2, false);
                    }
                }
            }
            for &eng_raw in &cache.own_board_permanents {
                let eng = CardDefId(eng_raw);
                if sidecar.is_specific_same_seat_synergy(eng, c) {
                    let on_loop = sidecar.is_same_seat_loop(eng, c);
                    promote(1, on_loop);
                }
            }
        }
        (best_tier, best_loop)
    }
    fn synergy_dedup_key(&self, seq: &Action) -> Option<(u8, u32)> {
        let (verb, ptr_idx) = self.tactical_key(seq)?;
        let cache = self.frame_cache()?;
        let def = (*cache.token_public_defs.get(ptr_idx)?)?;
        Some((verb, def))
    }
    fn synergy_root_proposal_depth(&self, seq: &Action) -> u8 {
        let Some(sidecar) = &self.synergy else {
            return 0;
        };
        let Some(Symbol::Verb(verb)) = seq.first() else {
            return 0;
        };
        if matches!(
            verb,
            Verb::Pass
                | Verb::EndTurn
                | Verb::HideOrSet
                | Verb::ResourceTap
                | Verb::ResourceRecycle
                | Verb::DeclineOrSkip
        ) {
            return 0;
        }
        let Some(cache) = self.frame_cache() else {
            return 0;
        };
        let Some(first_idx) = seq.iter().find_map(|s| match s {
            Symbol::Pointer(k) => Some(k.index),
            _ => None,
        }) else {
            return 0;
        };
        let Some(Some(start_def)) = cache.token_public_defs.get(first_idx).copied() else {
            return 0;
        };
        let start_cost = cache
            .affordable_own_actions
            .iter()
            .find_map(|&(idx, _, cost)| (idx == first_idx).then_some(cost))
            .unwrap_or(0);
        if start_cost > cache.available_energy {
            return 0;
        }
        fn dfs(
            sidecar: &LoadedSynergySidecar,
            pool: &[(usize, u32, u32)],
            curr_def: u32,
            rem_energy: u32,
            used_tokens: &mut [usize; 4],
            used_defs: &mut [u32; 4],
            depth: usize,
        ) -> u8 {
            if depth >= 4 {
                return depth as u8;
            }
            let mut best = depth as u8;
            for &(idx, next_def, cost) in pool {
                if cost > rem_energy
                    || used_tokens[..depth].contains(&idx)
                    || used_defs[..depth].contains(&next_def)
                {
                    continue;
                }
                if !sidecar.is_specific_same_seat_synergy(CardDefId(curr_def), CardDefId(next_def))
                {
                    continue;
                }
                used_tokens[depth] = idx;
                used_defs[depth] = next_def;
                best = best.max(dfs(
                    sidecar,
                    pool,
                    next_def,
                    rem_energy - cost,
                    used_tokens,
                    used_defs,
                    depth + 1,
                ));
                if best >= 4 {
                    return 4;
                }
            }
            best
        }
        let mut used_tokens = [0usize; 4];
        let mut used_defs = [0u32; 4];
        used_tokens[0] = first_idx;
        used_defs[0] = start_def;
        dfs(
            sidecar,
            &cache.affordable_own_actions,
            start_def,
            cache.available_energy - start_cost,
            &mut used_tokens,
            &mut used_defs,
            1,
        )
    }
    fn response(&self) -> bool {
        use tcg_riftbound::duel::{PriorityPrompt, SessionPhase};
        matches!(
            self.request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ) && self.main_turn().is_none()
    }
    fn mobility(&self, a: &Action) -> bool {
        matches!(a.first(), Some(Symbol::Verb(Verb::Move)))
    }
    fn public_margin(&self) -> i32 {
        let o = self
            .session
            .observe(self.request.actor)
            .expect("supported seat");
        let i = usize::from(self.request.actor.index());
        o.points[i] as i32 - o.points[1 - i] as i32
    }
    fn information_changed(&self, next: &Self) -> bool {
        let a = self.session.duel();
        let b = next.session.duel();
        if a.rng() != b.rng()
            || a.turn().turn() != b.turn().turn()
            || a.deck_actions().len() != b.deck_actions().len()
        {
            return true;
        }
        [0, 1].into_iter().any(|i| {
            let seat = SeatId::new(i).unwrap();
            let x = self.session.observe(seat).unwrap();
            let y = next.session.observe(seat).unwrap();
            x.information_events().ne(y.information_events())
                || x.known_deck_positions() != y.known_deck_positions()
                || x.predict_events().ne(y.predict_events())
        })
    }
    fn tactical_key(&self, seq: &Action) -> Option<(u8, usize)> {
        use tcg_riftbound::duel::{PriorityPrompt, SessionPhase};
        if !matches!(
            self.request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        ) {
            return None;
        }
        let Symbol::Verb(verb) = seq.first()? else {
            return None;
        };
        if !matches!(
            verb,
            Verb::Play
                | Verb::PlayAlt1
                | Verb::PlayAlt2
                | Verb::Move
                | Verb::HideOrSet
                | Verb::RevealOrFlip
                | Verb::Activate1
                | Verb::Activate2
                | Verb::Activate3
        ) {
            return None;
        }
        let ptr = seq.iter().find_map(|s| match s {
            Symbol::Pointer(k) => Some(k.index),
            _ => None,
        })?;
        Some((*verb as u8, ptr))
    }
    fn review_parameter(&self) -> bool {
        use tcg_riftbound::duel::{PriorityPrompt as Q, SessionPhase as S};
        self.local_parameter()
            || matches!(
                self.request.phase,
                S::TriggerOrder
                    | S::TriggerOptional
                    | S::Combat
                    | S::Priority(
                        Q::ChainSpell { .. }
                            | Q::SpellModal { .. }
                            | Q::SpellBuff { .. }
                            | Q::TokenProducer { .. }
                            | Q::OptionalZoneMove { .. }
                    )
            )
    }
    fn proposal_parameter(&self) -> bool {
        use tcg_riftbound::duel::{PriorityPrompt as Q, SessionPhase as S};
        self.review_parameter()
            || matches!(
                self.request.phase,
                S::Priority(
                    Q::DeploymentResources { .. }
                        | Q::SpellResources { .. }
                        | Q::TriggerFee { .. }
                        | Q::TriggerTarget(_)
                )
            )
    }
    fn local_parameter(&self) -> bool {
        use tcg_riftbound::duel::{PriorityPrompt as Q, SessionPhase as S};
        // Declaration ballots only. In particular, do not run through arbitrary effects,
        // revealed hands, payment choices, hidden predictions or trigger ordering.
        matches!(
            self.request.phase,
            S::Move
                | S::Priority(
                    Q::SpellTarget { .. } | Q::OrderedStrike { .. } | Q::SpellZoneFirst { .. }
                )
        )
    }
    fn pass_action(&self, path: &Action) -> bool {
        matches!(path.first(), Some(Symbol::Verb(Verb::Pass)))
    }
    fn end_turn(&self, path: &Action) -> bool {
        matches!(path.first(), Some(Symbol::Verb(Verb::EndTurn)))
    }
    fn actor(&self) -> u8 {
        self.request.actor.index()
    }
    fn project(
        &self,
        limit: usize,
        protect_responses: bool,
        deadline: Instant,
    ) -> Result<Projection<Action>, String> {
        let codec = self.codec()?;
        let mut protected = vec![];
        let (actions, count, exact) = if let Some(paths) = codec.option_sequences() {
            let mut first = Vec::new();
            let mut n = 0;
            for path in paths {
                if n < limit {
                    first.push(path.clone())
                }
                n += 1;
                if matches!(path.first(), Some(Symbol::Verb(Verb::Pass | Verb::EndTurn)))
                    || (protect_responses
                        && codec.world.global.is_chain_window
                        && matches!(
                            path.first(),
                            Some(Symbol::Verb(
                                Verb::Play
                                    | Verb::PlayAlt1
                                    | Verb::PlayAlt2
                                    | Verb::Activate1
                                    | Verb::Activate2
                                    | Verb::Activate3
                                    | Verb::RevealOrFlip
                            ))
                        ))
                {
                    protected.push(path.clone());
                }
            }
            (first, n, true)
        } else {
            let (paths, complete) = codec.legal_sequences_until(limit, Some(deadline));
            let count = paths.len();
            (paths, count, complete)
        };
        if self.synergy.is_some() {
            let _ = self
                .synergy_cache
                .set(PublicSynergyFrameCache::from_world(&codec.world, self.pack));
        }
        let mut world = codec.world;
        if let Some(ref syn) = self.world_synergy {
            let own_counts = &self.seat_main_counts[usize::from(self.request.actor.index())];
            syn.populate(&mut world, Some(own_counts), exact.then_some(&actions));
        }
        Ok(Projection {
            world,
            actions,
            protected,
            count,
            exact,
        })
    }
    fn check_actions(&self, actions: &[(Action, f32)]) -> Result<(), String> {
        let codec = self.codec()?;
        for (seq, _) in actions {
            let action = codec.decode(seq).ok_or("illegal Beam leaf")?;
            if codec.encode(&action).as_ref() != Some(seq) {
                return Err("noncanonical Beam sequence".into());
            }
        }
        Ok(())
    }
    fn advance(&self, seq: &Action) -> Result<Successor<Self>, String> {
        let mut session = self.session.clone();
        let mut history = self.history.clone();
        match history.step(
            &mut session,
            self.request,
            self.pack,
            self.first,
            self.deck(),
            seq,
        )? {
            SessionProgress::Finished { winner } => Ok(Successor::Winner(winner.index())),
            SessionProgress::Choice(request) => Ok(Successor::Play(Self {
                fold_equivalent_runes: self.fold_equivalent_runes,
                suppress_basic_runes: self.suppress_basic_runes,
                session,
                request,
                history,
                first: self.first,
                pack: self.pack,
                decks: self.decks.clone(),
                seat_main_counts: self.seat_main_counts.clone(),
                world_synergy: self.world_synergy.clone(),
                synergy: self.synergy.clone(),
                synergy_cache: OnceLock::new(),
            })),
        }
    }
}

pub enum Worlds<'a> {
    Sampled(usize),
    Explicit(&'a [WorldAssignment]),
    /// Locked single-world search directly over the slot's exact physical state
    /// (preserving exact deck order, hands, concealed cards, public history, and RNG).
    ExactCurrent,
}
/// Closed-list callers must supply one externally drawn, legal deck per world
/// (or one fixed hypothesis). These hypotheses never enter the public IR.
pub struct SearchInput<'a> {
    pub worlds: Worlds<'a>,
    pub weights: Option<&'a [f32]>,
    pub hypotheses: Option<&'a [&'a LoadedDeck]>,
    pub seed: u64,
    pub budget: V4SearchBudget,
    /// Time already spent on the current request, e.g. external Belief inference.
    pub elapsed: Duration,
    /// Optional verified `TCGSYN01` synergy sidecar bound to `root.pack` (off by default).
    pub synergy: Option<Arc<LoadedSynergySidecar>>,
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum HypothesisDeckJson {
    Wrapped {
        deck_id: Option<String>,
        deck: tcg_pack::DeckSpec,
    },
    Plain(tcg_pack::DeckSpec),
}

/// Parse one in-memory JSON `DeckSpec` (or `{deck_id, deck}` wrapper) into a
/// `LoadedDeck` using the verified pack mapping. Never touches `pool.catalog`
/// or private deck files on disk.
pub fn parse_hypothesis_deck(
    pack: &LoadedPack,
    raw_json: &str,
    fallback_id: &str,
) -> Result<LoadedDeck, String> {
    let (raw_id, spec) = match serde_json::from_str::<HypothesisDeckJson>(raw_json) {
        Ok(HypothesisDeckJson::Wrapped { deck_id, deck }) => (deck_id, deck),
        Ok(HypothesisDeckJson::Plain(deck)) => (None, deck),
        Err(err) => return Err(format!("invalid hypothesis deck JSON: {err}")),
    };
    let deck_id = raw_id
        .filter(|id| !id.trim().is_empty())
        .unwrap_or_else(|| fallback_id.to_owned());
    let count_sections = |sections: &[&str]| -> Result<BTreeMap<CardDefId, u16>, String> {
        let mut counts = BTreeMap::new();
        for &section in sections {
            for entry in spec.sections.get(section).into_iter().flatten() {
                let &def = pack.id_to_def.get(&entry.card_id).ok_or_else(|| {
                    format!(
                        "unknown card {} in section {section} of hypothesis {deck_id}",
                        entry.card_id
                    )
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
        deck_id,
        spec,
    })
}

pub fn start(root: SearchRoot<'_>, input: SearchInput<'_>) -> Result<RiftSearch, String> {
    let begin = Instant::now();
    let start = begin
        .checked_sub(input.elapsed)
        .ok_or("elapsed request time overflow")?;
    input.budget.validate()?;
    let m = match input.worlds {
        Worlds::Sampled(m) => m,
        Worlds::Explicit(worlds) => worlds.len(),
        Worlds::ExactCurrent => {
            return Err("Worlds::ExactCurrent must be launched via mcts::start_exact".into());
        }
    };
    if m == 0 {
        return Err("need at least one complete world".into());
    }
    if root.decks.is_some() && input.hypotheses.is_some() {
        return Err("cannot override a public decklist".into());
    }
    if root.decks.is_none()
        && !input
            .hypotheses
            .is_some_and(|d| d.len() == 1 || d.len() == m)
    {
        return Err(
            "closed search requires an explicit legal deck hypothesis for each world".into(),
        );
    }
    if let Some(weights) = input.weights
        && (weights.len() != m
            || !weights.iter().any(|&w| w > 0.)
            || weights.iter().any(|w| !w.is_finite() || *w < 0.))
    {
        return Err("invalid world weights".into());
    }
    let decks = root.decks.map(|pair| Arc::new(pair.map(Clone::clone)));
    let root_actor_idx = usize::from(root.request.actor.index());
    let own_counts_arc = Arc::new(root.own.main_counts.clone());
    let mut positions = Vec::new();
    let mut rng = Xoshiro256PlusPlus::from_seed(input.seed);
    let mut cached = None;
    for i in 0..m {
        // Never draw another sample after expiry. Explicit inputs are always
        // validated in full, even when no simulation time remains. A partial
        // batch can report a legal fallback only and cannot enter search.
        if i > 0
            && matches!(input.worlds, Worlds::Sampled(_))
            && start.elapsed() >= Duration::from_millis(input.budget.deadline_ms)
        {
            break;
        }
        let different = input.hypotheses.is_some_and(|h| h.len() > 1);
        let hyp_deck = input.hypotheses.map(|h| h[if different { i } else { 0 }]);
        if i == 0 || different {
            let opponent = if let Some(pair) = root.decks {
                OpponentDeck::KnownToViewer(pair[1 - root_actor_idx])
            } else {
                OpponentDeck::UnknownToViewer(hyp_deck)
            };
            cached = Some(WorldPlan::new(
                root.session,
                root.request,
                root.pack,
                root.first,
                root.history.for_viewer(root.request.actor),
                root.own,
                opponent,
            )?);
        }
        let opp_counts_arc = if let Some(pair) = root.decks {
            Arc::new(pair[1 - root_actor_idx].main_counts.clone())
        } else {
            Arc::new(hyp_deck.map(|d| d.main_counts.clone()).unwrap_or_default())
        };
        let seat_main_counts = if root_actor_idx == 0 {
            [Arc::clone(&own_counts_arc), opp_counts_arc]
        } else {
            [opp_counts_arc, Arc::clone(&own_counts_arc)]
        };
        let plan = cached.as_ref().unwrap();
        let sample_seed = rng.next_u64().map_err(|e| format!("{e:?}"))?;
        let world_seed = rng.next_u64().map_err(|e| format!("{e:?}"))?;
        let sampled;
        let assignment = match input.worlds {
            Worlds::Sampled(_) => {
                sampled = plan.sample(sample_seed)?;
                &sampled
            }
            Worlds::Explicit(worlds) => &worlds[i],
            Worlds::ExactCurrent => unreachable!("handled above"),
        };
        let session = plan
            .submit(assignment, world_seed)
            .map_err(|err| format!("world {i}: {err}"))?;
        let history = root.history.for_search(&session, root.request.actor);
        positions.push(RiftPosition {
            fold_equivalent_runes: input.budget.unified_fold && root.fold_equivalent_runes,
            suppress_basic_runes: root.suppress_basic_runes,
            session,
            request: root.request,
            history,
            first: root.first,
            pack: root.pack,
            decks: decks.clone(),
            seat_main_counts,
            world_synergy: root.world_synergy.clone(),
            synergy: input.synergy.clone().or_else(|| {
                root.world_synergy
                    .as_ref()
                    .map(|rt| Arc::clone(&rt.sidecar))
            }),
            synergy_cache: OnceLock::new(),
        });
    }
    let weights = if positions.len() == m {
        input.weights
    } else {
        None
    };
    Search::from_validated(
        positions,
        weights,
        input.budget,
        input.seed,
        start,
        begin.elapsed(),
    )
}

/// Start a single fixed-world search directly over the slot's exact physical state,
/// without resampling deck order, hidden zones, or gameplay RNG.
pub fn start_exact(
    root: SearchRoot<'_>,
    seat_decks: [&LoadedDeck; 2],
    input: SearchInput<'_>,
) -> Result<RiftSearch, String> {
    let begin = Instant::now();
    let start = begin
        .checked_sub(input.elapsed)
        .ok_or("elapsed request time overflow")?;
    input.budget.validate()?;
    if !matches!(input.worlds, Worlds::ExactCurrent) {
        return Err("start_exact requires Worlds::ExactCurrent".into());
    }
    if input.weights.is_some() || input.hypotheses.is_some() {
        return Err("exact-world search does not accept external weights or hypotheses".into());
    }
    let decks = root.decks.map(|pair| Arc::new(pair.map(Clone::clone)));
    let seat_main_counts = [
        Arc::new(seat_decks[0].main_counts.clone()),
        Arc::new(seat_decks[1].main_counts.clone()),
    ];
    let pos = RiftPosition {
        fold_equivalent_runes: input.budget.unified_fold && root.fold_equivalent_runes,
        suppress_basic_runes: root.suppress_basic_runes,
        session: root.session.clone(),
        request: root.request,
        history: root.history.clone(),
        first: root.first,
        pack: root.pack,
        decks,
        seat_main_counts,
        world_synergy: root.world_synergy.clone(),
        synergy: input.synergy.clone().or_else(|| {
            root.world_synergy
                .as_ref()
                .map(|rt| Arc::clone(&rt.sidecar))
        }),
        synergy_cache: OnceLock::new(),
    };
    Search::from_validated(
        vec![pos],
        None,
        input.budget,
        input.seed,
        start,
        begin.elapsed(),
    )
}

// These tests use real signed sessions. Model replies are exact distributions
// over the native legal paths of a leaf, never substituted game transitions.
#[cfg(test)]
mod tests;
