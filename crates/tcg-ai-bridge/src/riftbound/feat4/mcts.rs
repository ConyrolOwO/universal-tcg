//! Riftbound implementation of the complete-world and search boundaries.
//! Neither the engine nor the simulator sees the evaluator's marginal predictions.
use super::{
    Decklist, PublicHistory, RequestCodec, Symbol,
    belief::{OpponentDeck, WorldAssignment, WorldPlan},
    encode_request,
    env::SearchRoot,
};
use crate::{
    riftbound::pack_store::{LoadedDeck, LoadedPack},
    v4::{
        Verb,
        mcts::{Position, Projection, Search, Successor, V4SearchBudget},
    },
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tcg_core::{
    SeatId,
    random::{RngSource, Xoshiro256PlusPlus},
};
use tcg_riftbound::duel::{RiftboundSession, SessionProgress, SessionRequest};

pub type Action = Vec<Symbol>;
pub type RiftSearch = Search<RiftPosition>;
type Session = RiftboundSession<'static, Xoshiro256PlusPlus>;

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
}

impl RiftPosition {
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
        Ok(Projection {
            world: codec.world,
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
            })),
        }
    }
}

pub enum Worlds<'a> {
    Sampled(usize),
    Explicit(&'a [WorldAssignment]),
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
        if i == 0 || different {
            let opponent = if let Some(pair) = root.decks {
                OpponentDeck::KnownToViewer(pair[1 - usize::from(root.request.actor.index())])
            } else {
                OpponentDeck::UnknownToViewer(
                    input.hypotheses.map(|h| h[if different { i } else { 0 }]),
                )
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

// These tests use real signed sessions. Model replies are exact distributions
// over the native legal paths of a leaf, never substituted game transitions.
#[cfg(test)]
#[path = "mcts_tests.rs"]
mod tests;
