//! trans28.v1: one explicit public action plus its bounded parameter choices.
//! No world graph, opponent list, teacher or neural evaluation in the search.
use super::{Decision, Session, Symbol, consequence::quiet};
use crate::{
    common::schema::BridgeAction,
    riftbound::{
        adapter::{is_rune_action, to_session_input},
        feat4::sandbox::{Placeholders, PublicSanitizedSandbox},
        pack_store::LoadedPack,
    },
};
use std::rc::Rc;
use tcg_core::{
    CardDefId, EntityId, SeatId, ZoneId, choice::ChoiceSchema, observation::CandidateAction,
    random::Xoshiro256PlusPlus,
};
use tcg_ir::eval::ExprHost;
use tcg_riftbound::{
    ballots::PriorityActionKind,
    combat::CombatUnit,
    duel::{
        DuelObservation, InformationEvent, PriorityPrompt, SessionPhase, SessionProgress,
        SessionRequest, vm_selection_prefix_legality,
    },
    hidden::ObservedHiddenCard,
    main_deck::DeckEvent,
    predict::{KnownDeckPosition, PredictEvent},
    setup::{READY, SeatZone},
};

pub type Features = [f32; 28];

#[derive(Default)]
pub struct TransitionBatch {
    pub features: Vec<Features>,
    pub valid: Vec<bool>,
}

impl TransitionBatch {
    pub(super) fn push(&mut self, rows: Option<Vec<Features>>, count: usize) {
        self.valid.push(rows.is_some());
        if let Some(rows) = rows {
            debug_assert_eq!(rows.len(), count);
            self.features.extend(rows);
        } else {
            self.features.resize(self.features.len() + count, [0.; 28]);
        }
    }
}

/// All limits are per candidate (except max_paths, which gates the frame).
#[derive(Clone, Copy)]
pub struct TransitionBudget {
    pub max_paths: usize,
    pub max_choice_depth: usize,
    pub max_sim_steps: usize,
    pub max_branch: usize,
    pub max_leaves: usize,
}

impl Default for TransitionBudget {
    fn default() -> Self {
        Self {
            max_paths: 32,
            max_choice_depth: 8,
            max_sim_steps: 256,
            max_branch: 6,
            max_leaves: 8,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Config {
    budget: TransitionBudget,
    markers: Placeholders,
}

impl Config {
    pub(super) fn new(pack: &LoadedPack, budget: TransitionBudget) -> Result<Self, String> {
        if budget.max_branch == 0 || budget.max_leaves == 0 || budget.max_sim_steps == 0 {
            return Err("transition branch, leaves and steps must be positive".into());
        }
        Ok(Self {
            budget,
            markers: Placeholders::new(pack)?,
        })
    }

    pub(super) fn accepts(&self, paths: usize) -> bool {
        (2..=self.budget.max_paths).contains(&paths)
    }

    pub(super) fn evaluate(
        &self,
        pack: &LoadedPack,
        live: &Session,
        request: SessionRequest,
        codec: &Decision<'_>,
        paths: &[Vec<Symbol>],
    ) -> Result<Vec<Features>, String> {
        let sandbox = PublicSanitizedSandbox::new(live, request, pack, self.markers)?;
        let actor = request.actor;
        let root = PublicState::at(&sandbox.session, pack, actor)?;
        let initial = RootBoundary::new(&sandbox.session, actor)?;
        let mut session = Some(Rc::new(sandbox.session));
        let search = Search {
            initial,
            blank: self.markers.blank,
            actor,
            pack,
            root,
            budget: self.budget,
        };
        let total = paths.len();
        paths
            .iter()
            .enumerate()
            .map(|(idx, path)| {
                let action = codec.decode(path).ok_or("invalid legal root action")?;
                let node_session = if idx + 1 == total {
                    session.take().unwrap()
                } else {
                    Rc::clone(session.as_ref().unwrap())
                };
                search.run(Node {
                    session: node_session,
                    request,
                    action,
                    trail: Trail::default(),
                })
            })
            .collect()
    }
}

#[derive(Default)]
struct PublicState {
    scores: [f32; 2],
    units: [f32; 2],
    power: [f32; 2],
    control: [f32; 2],
    hands: [f32; 2],
    resources: f32,
}

impl PublicState {
    fn at(session: &Session, pack: &LoadedPack, actor: SeatId) -> Result<Self, String> {
        let mut state = Self::default();
        let duel = session.duel();
        let zones = duel.zones();
        let world = duel.world();
        let energy = ExprHost::resource_amount(duel, actor, pack.energy_resource).unwrap_or(0);
        let mut ready_runes = 0u32;
        if let Some(runes_zone) = zones.owned(actor, SeatZone::Runes) {
            for &id in world.members(runes_zone).unwrap_or_default() {
                let Some(card) = world.entity(id) else {
                    continue;
                };
                if card.owner == actor
                    && card.controller == actor
                    && card.orientation == READY
                    && pack.quick_meta(card.definition).rune_domain_mask != 0
                {
                    ready_runes += 1;
                }
            }
        }
        state.resources = (ready_runes + energy) as f32;
        let seats = [actor, SeatId::new(1 - actor.index()).unwrap()];
        for (i, seat) in seats.into_iter().enumerate() {
            state.scores[i] = duel.turn().scores().points(seat).unwrap() as f32;
            let hand = zones.owned(seat, SeatZone::Hand).unwrap();
            state.hands[i] = world.members(hand).unwrap().len() as f32;
        }
        let bases = seats.map(|s| zones.owned(s, SeatZone::Base).unwrap());
        let fields = duel.battlefield_control();
        for field in fields {
            if let Some(owner) = field.controller {
                state.control[usize::from(owner != actor)] += 1.;
            }
        }
        for zone in bases.into_iter().chain(fields.iter().map(|f| f.site)) {
            for &id in world.members(zone).unwrap_or_default() {
                let card = world.entity(id).ok_or("missing board card")?;
                let meta = pack.quick_meta(card.definition);
                if meta.is_unit {
                    let side = usize::from(card.controller != actor);
                    state.units[side] += 1.;
                    state.power[side] += pack
                        .might_stat
                        .and_then(|stat| {
                            let obj = world.bind_entity(id)?;
                            duel.derived_stat(obj, stat)
                        })
                        .unwrap_or(i32::from(meta.might))
                        .max(0) as f32;
                }
            }
        }
        Ok(state)
    }
}

#[derive(Default, Clone, Copy)]
struct Trail {
    depth: usize,
    crossed: bool,
    combat: Option<f32>,
}

fn combat_difference(actor: SeatId, roster: &[CombatUnit]) -> Option<f32> {
    let mut present = [false; 2];
    let mut might = [0.; 2];
    for unit in roster {
        let side = usize::from(unit.controller != actor);
        present[side] = true;
        if unit.contributes {
            might[side] += unit.might as f32;
        }
    }
    (present == [true, true]).then_some(((might[0] - might[1]) / 12.).clamp(-1., 1.))
}

struct Node {
    session: Rc<Session>,
    request: SessionRequest,
    action: BridgeAction,
    trail: Trail,
}

#[derive(Clone, Copy, PartialEq)]
enum Stop {
    Settled,
    Terminal(SeatId),
    Hidden,
    OppChoice,
    Capped,
}

#[derive(Default)]
struct Summary {
    rows: usize,
    values: Features,
}

impl Summary {
    fn add(
        &mut self,
        root: &PublicState,
        end: &PublicState,
        actor: SeatId,
        trail: Trail,
        stop: Stop,
    ) {
        let v = &mut self.values;
        if let Stop::Terminal(winner) = stop {
            v[usize::from(winner != actor)] = 1.;
        }
        // Each pair is a mean followed by the root actor's favorable extreme.
        let norm = |x: f32, scale: f32| (x / scale).clamp(-1., 1.);
        for (i, before, after, scale) in [
            (2, root.scores, end.scores, 8.),
            (6, root.units, end.units, 8.),
            (10, root.power, end.power, 24.),
        ] {
            let own = norm(after[0] - before[0], scale);
            let opp = norm(after[1] - before[1], scale);
            v[i] += own;
            v[i + 1] = if self.rows == 0 {
                own
            } else {
                v[i + 1].max(own)
            };
            v[i + 2] += opp;
            v[i + 3] = if self.rows == 0 {
                opp
            } else {
                v[i + 3].min(opp)
            };
        }
        // A branch with no fight must not erase a negative combat maximum.
        if let Some(diff) = trail.combat {
            v[16] = if v[14] == 0. { diff } else { v[16].max(diff) };
            v[14] += 1.;
            v[15] += diff;
        }
        let own = norm(end.control[0] - root.control[0], 2.);
        let opp = norm(end.control[1] - root.control[1], 2.);
        v[17] = if self.rows == 0 { own } else { v[17].max(own) };
        v[18] = if self.rows == 0 { opp } else { v[18].min(opp) };
        v[19] += norm(end.resources, 12.);
        v[20] += norm(end.resources - root.resources, 12.);
        v[21] += norm(end.hands[0] - root.hands[0], 8.);
        v[22] += norm(end.hands[1] - root.hands[1], 8.);
        v[23] += f32::from(stop == Stop::Settled);
        v[24] += f32::from(matches!(stop, Stop::Terminal(_)));
        v[25] += f32::from(trail.crossed);
        v[26] += f32::from(stop == Stop::Hidden);
        v[27] += f32::from(stop == Stop::Capped);
        self.rows += 1;
    }

    fn finish(mut self) -> Features {
        debug_assert!(self.rows > 0);
        self.values[15] /= self.values[14].max(1.);
        for i in [2, 4, 6, 8, 10, 12, 14, 19, 20, 21, 22, 23, 24, 25, 26, 27] {
            self.values[i] /= self.rows as f32;
        }
        self.values
    }
}

struct DeckSnapshot {
    zone: ZoneId,
    members: Vec<EntityId>,
    /// None when all members are unknown to the root actor (the common case).
    unknown: Option<Vec<EntityId>>,
}

impl DeckSnapshot {
    fn unknown_members(&self) -> &[EntityId] {
        self.unknown.as_deref().unwrap_or(&self.members)
    }
}

/// Owned snapshot of the sanitized root's public boundary.
/// Storing only owned root metadata avoids borrowing `&Session` across candidates
/// (allowing the last candidate to mutate in place) and avoids re-scanning root
/// observations on every simulation step.
struct RootBoundary {
    rng: Xoshiro256PlusPlus,
    deck_actions_len: usize,
    info_counts: [usize; 2],
    predict_events: [Vec<PredictEvent>; 2],
    known_deck_positions: [Vec<KnownDeckPosition>; 2],
    has_visible_deck: [bool; 2],
    unknown_hidden: Vec<ObservedHiddenCard>,
    decks: [DeckSnapshot; 2],
    rune_decks: [DeckSnapshot; 2],
}

impl RootBoundary {
    fn new(session: &Session, actor: SeatId) -> Result<Self, String> {
        let seats = [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()];
        let [v0, v1] = seats.map(|s| session.observe(s).ok_or("missing observation"));
        let views = [v0?, v1?];
        let actor_view = &views[usize::from(actor.index())];
        let duel = session.duel();
        let zones = duel.zones();
        let world = duel.world();

        let snapshot_zone = |seat: SeatId, role: SeatZone| -> DeckSnapshot {
            let zone = zones.owned(seat, role).unwrap();
            let members = world.members(zone).unwrap().to_vec();
            let visible = actor_view.cards_in(zone).unwrap_or_default();
            let unknown = (!visible.is_empty()).then(|| {
                members
                    .iter()
                    .copied()
                    .filter(|&id| {
                        !visible.iter().any(|c| {
                            duel.visible_choice_entity(actor, c.handle)
                                .is_some_and(|e| e.entity == id)
                        })
                    })
                    .collect()
            });
            DeckSnapshot {
                zone,
                members,
                unknown,
            }
        };

        let decks = seats.map(|s| snapshot_zone(s, SeatZone::Deck));
        let rune_decks = seats.map(|s| snapshot_zone(s, SeatZone::RuneDeck));
        let info_counts = [
            views[0].information_events().count(),
            views[1].information_events().count(),
        ];
        let predict_events = [
            views[0].predict_events().cloned().collect(),
            views[1].predict_events().cloned().collect(),
        ];
        let has_visible_deck = [0, 1].map(|idx| {
            decks.iter().any(|snap| {
                views[idx]
                    .cards_in(snap.zone)
                    .is_some_and(|c| !c.is_empty())
            })
        });
        let known_deck_positions = [0, 1].map(|idx| {
            if has_visible_deck[idx] {
                views[idx].known_deck_positions()
            } else {
                Vec::new()
            }
        });
        let unknown_hidden = actor_view
            .hidden_cards_with_faces()
            .filter(|c| c.face.is_none())
            .collect();

        Ok(Self {
            rng: *duel.rng(),
            deck_actions_len: duel.deck_actions().len(),
            info_counts,
            predict_events,
            known_deck_positions,
            has_visible_deck,
            unknown_hidden,
            decks,
            rune_decks,
        })
    }

    fn predict_or_positions_changed(
        &self,
        actor_idx: usize,
        view_actor: &DuelObservation<'_>,
        opp_idx: usize,
        view_opp: &DuelObservation<'_>,
    ) -> bool {
        for (idx, after_view) in [(actor_idx, view_actor), (opp_idx, view_opp)] {
            if self.predict_events[idx]
                .iter()
                .ne(after_view.predict_events())
            {
                return true;
            }
            let after_visible = self.decks.iter().any(|snap| {
                after_view
                    .cards_in(snap.zone)
                    .is_some_and(|cards| !cards.is_empty())
            });
            if (self.has_visible_deck[idx] || after_visible)
                && self.known_deck_positions[idx] != after_view.known_deck_positions()
            {
                return true;
            }
        }
        false
    }
}

enum StepCheck<'a> {
    Hidden,
    Done,
    Continue {
        candidates: &'a [CandidateAction],
        schema: Option<ChoiceSchema>,
    },
}

struct Search<'a> {
    actor: SeatId,
    pack: &'a LoadedPack,
    root: PublicState,
    initial: RootBoundary,
    blank: CardDefId,
    budget: TransitionBudget,
}

impl Search<'_> {
    /// Check hidden boundary; when not crossed and continuing, return the
    /// observation for `req.actor` without calling `observe()` again.
    fn inspect_step<'s>(
        &self,
        next: &'s Session,
        req: SessionRequest,
        is_leaf: bool,
    ) -> Result<StepCheck<'s>, String> {
        let duel = next.duel();
        // Fast path: pure RNG/world/deck checks require zero observe() calls.
        if *duel.rng() != self.initial.rng {
            return Ok(StepCheck::Hidden);
        }
        let deck_actions = duel.deck_actions();
        if deck_actions.iter().flat_map(|d| &d.events).any(|e| {
            matches!(e, DeckEvent::Shuffled)
                || matches!(e, DeckEvent::Taken { cards, .. } if cards.iter().any(|c| c.definition == self.blank))
        }) {
            return Ok(StepCheck::Hidden);
        }
        let world = duel.world();
        for snap in &self.initial.rune_decks {
            if world.members(snap.zone) != Some(snap.members.as_slice())
                && snap
                    .unknown_members()
                    .iter()
                    .any(|&id| world.locate(id).is_none_or(|p| p.zone != snap.zone))
            {
                return Ok(StepCheck::Hidden);
            }
        }
        let mut deck_changed = false;
        for snap in &self.initial.decks {
            if world.members(snap.zone) != Some(snap.members.as_slice()) {
                deck_changed = true;
                if snap
                    .unknown_members()
                    .iter()
                    .any(|&id| world.locate(id).is_none_or(|p| p.zone != snap.zone))
                {
                    return Ok(StepCheck::Hidden);
                }
            }
        }

        // Check actor observation first so actor-visible hidden stops skip observe(opponent).
        let actor = self.actor;
        let opponent = SeatId::new(1 - actor.index()).unwrap();
        let actor_idx = usize::from(actor.index());
        let opp_idx = usize::from(opponent.index());
        let bad_info = |event: &InformationEvent| match event {
            InformationEvent::DeckTopRevealed { card, .. }
            | InformationEvent::InspectedDeckCardRevealed { card, .. } => *card == self.blank,
            InformationEvent::HandRevealed(hand) => hand.cards.contains(&self.blank),
            InformationEvent::FacedownViewingGranted(grant) => grant.viewer == actor,
            InformationEvent::HandRevealEnded(_) => false,
        };

        let view_actor = next.observe(actor).ok_or("missing observation")?;
        if view_actor
            .information_events()
            .skip(self.initial.info_counts[actor_idx])
            .any(bad_info)
        {
            return Ok(StepCheck::Hidden);
        }
        // A facedown card can leave its zone without a hand/deck journal entry.
        if !self.initial.unknown_hidden.is_empty()
            && self
                .initial
                .unknown_hidden
                .iter()
                .any(|c| !view_actor.hidden_cards_with_faces().any(|x| x == *c))
        {
            return Ok(StepCheck::Hidden);
        }
        let deck_event_known = deck_changed
            || deck_actions.len() != self.initial.deck_actions_len
            || matches!(
                req.phase,
                SessionPhase::Priority(
                    PriorityPrompt::DeckInspection { .. }
                        | PriorityPrompt::Predict { .. }
                        | PriorityPrompt::ShownPrediction { .. }
                )
            );
        let actor_sees_blank_in_deck = self.initial.decks.iter().any(|snap| {
            view_actor
                .cards_in(snap.zone)
                .is_some_and(|cards| cards.iter().any(|c| c.definition == self.blank))
        });
        if deck_event_known && actor_sees_blank_in_deck {
            return Ok(StepCheck::Hidden);
        }

        let view_opp = next.observe(opponent).ok_or("missing observation")?;
        if view_opp
            .information_events()
            .skip(self.initial.info_counts[opp_idx])
            .any(bad_info)
        {
            return Ok(StepCheck::Hidden);
        }
        let opp_sees_blank_in_deck = self.initial.decks.iter().any(|snap| {
            view_opp
                .cards_in(snap.zone)
                .is_some_and(|cards| cards.iter().any(|c| c.definition == self.blank))
        });
        if (actor_sees_blank_in_deck || opp_sees_blank_in_deck)
            && (deck_event_known
                || self.initial.predict_or_positions_changed(
                    actor_idx,
                    &view_actor,
                    opp_idx,
                    &view_opp,
                ))
        {
            return Ok(StepCheck::Hidden);
        }

        if is_leaf {
            Ok(StepCheck::Done)
        } else {
            let active_view = if req.actor == actor {
                view_actor
            } else {
                view_opp
            };
            let candidates = active_view.candidates().ok_or("missing child candidates")?;
            let schema = active_view.choice_schema();
            Ok(StepCheck::Continue { candidates, schema })
        }
    }

    fn run(&self, first: Node) -> Result<Features, String> {
        // Clear-stack-first (LIFO): finish the current branch all the way to `quiet()`
        // before exploring siblings so a shared `max_sim_steps` budget does not starve
        // every sibling simultaneously mid-chain.
        let mut frontier = vec![first];
        let mut leaves = Summary::default();
        let mut steps = 0;
        while let Some(Node {
            mut session,
            request,
            action,
            mut trail,
        }) = frontier.pop()
        {
            if steps == self.budget.max_sim_steps {
                if leaves.rows == 0 {
                    let end = PublicState::at(&session, self.pack, self.actor)?;
                    leaves.add(&self.root, &end, self.actor, trail, Stop::Capped);
                }
                continue;
            }
            steps += 1;
            // Only roots and siblings share a state. Forced follow-ups and
            // all-Pass chains advance the same sanitized session in place.
            let next = Rc::make_mut(&mut session);
            let input = to_session_input(next, request, &action);
            let progress = match next.submit(request.actor, request.request, &input) {
                Ok(()) => match next.advance_observing_combat(|_, roster| {
                    if trail.combat.is_none() {
                        trail.combat = combat_difference(self.actor, roster);
                    }
                }) {
                    Ok(p) => p,
                    Err(_) => {
                        if leaves.rows == 0 && frontier.is_empty() {
                            leaves.add(&self.root, &self.root, self.actor, trail, Stop::Capped);
                        }
                        continue;
                    }
                },
                Err(_) => {
                    if leaves.rows == 0 && frontier.is_empty() {
                        leaves.add(&self.root, &self.root, self.actor, trail, Stop::Capped);
                    }
                    continue;
                }
            };
            let mut leaf = |state: &Session, trail, reason| -> Result<(), String> {
                let end = PublicState::at(state, self.pack, self.actor)?;
                leaves.add(&self.root, &end, self.actor, trail, reason);
                Ok(())
            };
            let request = match progress {
                SessionProgress::Finished { winner } => {
                    leaf(next, trail, Stop::Terminal(winner))?;
                    continue;
                }
                SessionProgress::Choice(r) => r,
            };
            let is_quiet = quiet(next, request);
            let is_leaf = is_quiet || steps == self.budget.max_sim_steps;
            let (candidates, schema) = match self.inspect_step(next, request, is_leaf)? {
                StepCheck::Hidden => {
                    leaf(next, trail, Stop::Hidden)?;
                    continue;
                }
                StepCheck::Done => {
                    leaf(
                        next,
                        trail,
                        if is_quiet {
                            Stop::Settled
                        } else {
                            Stop::Capped
                        },
                    )?;
                    continue;
                }
                StepCheck::Continue { candidates, schema } => (candidates, schema),
            };

            // Passing closes response windows on both sides. Adding a fresh
            // spell here would change the physical effect of the root action.
            let opponent = request.actor != self.actor;
            if matches!(
                request.phase,
                SessionPhase::Priority(PriorityPrompt::Choice { .. })
            ) && let Some(i) = candidates
                .iter()
                .position(|c| c.kind == PriorityActionKind::Pass as u16)
            {
                trail.crossed |= opponent;
                frontier.push(Node {
                    session,
                    request,
                    action: BridgeAction::Option(i as u16),
                    trail,
                });
                continue;
            }

            let schema = schema.ok_or("missing child schema")?;
            let branch_limit = if opponent {
                2
            } else {
                let tapered = match trail.depth {
                    0 => self.budget.max_branch,
                    1 => self.budget.max_branch.min(3),
                    _ => self.budget.max_branch.min(2),
                };
                tapered.max(2)
            };
            let mut actions = continuations(
                next,
                self.pack,
                request,
                schema,
                candidates,
                branch_limit,
            );
            if actions.is_empty() {
                leaf(next, trail, Stop::Capped)?;
                continue;
            }
            if actions.len() > 1 {
                if opponent {
                    leaf(next, trail, Stop::OppChoice)?;
                    continue;
                }
                if trail.depth >= self.budget.max_choice_depth {
                    leaf(next, trail, Stop::Capped)?;
                    continue;
                }
                let available = self.budget.max_leaves - leaves.rows - frontier.len();
                actions.truncate(available.min(branch_limit));
                if actions.len() > 1 {
                    trail.depth += 1;
                }
            }
            let mut session = Some(session);
            for (idx, action) in actions.into_iter().enumerate().rev() {
                let child_session = if idx == 0 {
                    session.take().unwrap()
                } else {
                    Rc::clone(session.as_ref().unwrap())
                };
                frontier.push(Node {
                    session: child_session,
                    request,
                    action,
                    trail,
                });
            }
        }
        Ok(leaves.finish())
    }
}

fn is_rune_payment_phase(phase: SessionPhase) -> bool {
    matches!(
        phase,
        SessionPhase::Priority(
            PriorityPrompt::DeploymentResources { .. }
                | PriorityPrompt::DeploymentPayment { .. }
                | PriorityPrompt::SpellResources { .. }
                | PriorityPrompt::TriggerFee { .. }
                | PriorityPrompt::EquipmentCost { .. }
                | PriorityPrompt::EmpowerCost { .. }
                | PriorityPrompt::RuneRecycle { .. }
                | PriorityPrompt::ReadyRunes { .. }
                | PriorityPrompt::TokenProducer { paying: true, .. }
        )
    )
}

fn all_candidates_are_runes(
    session: &Session,
    pack: &LoadedPack,
    actor: SeatId,
    candidates: &[CandidateAction],
) -> bool {
    if candidates.is_empty() {
        return false;
    }
    let duel = session.duel();
    let world = duel.world();
    candidates.iter().all(|c| {
        if is_rune_action(c) {
            return true;
        }
        let Some(handle) = c.target else {
            return false;
        };
        let Some(visible) = duel.visible_choice_entity(actor, handle) else {
            return false;
        };
        let Some(entity) = world.entity(visible.entity) else {
            return false;
        };
        pack.quick_meta(entity.definition).rune_domain_mask != 0
    })
}

/// Traverse native ballots only. A single candidate does not imply a single
/// legal answer: optional selections can include e.g. both [] and [0].
/// Pure rune-payment ballots collapse to a canonical legal payment (plus
/// empty-set decline if optional) so equivalent rune combinations do not burn
/// depth, leaf slots, or simulation steps.
fn continuations(
    session: &Session,
    pack: &LoadedPack,
    req: SessionRequest,
    schema: ChoiceSchema,
    candidates: &[CandidateAction],
    limit: usize,
) -> Vec<BridgeAction> {
    let rune_payment =
        is_rune_payment_phase(req.phase) || all_candidates_are_runes(session, pack, req.actor, candidates);
    match schema {
        ChoiceSchema::Option => {
            let mut out: Vec<BridgeAction> = candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| !is_rune_action(c))
                .take(limit)
                .map(|(i, c)| match c.kind {
                    0x285 | 0x348 => BridgeAction::Amount(u32::from(c.aux)),
                    _ => BridgeAction::Option(i as u16),
                })
                .collect();
            if out.is_empty() && rune_payment && !candidates.is_empty() {
                let c = &candidates[0];
                out.push(match c.kind {
                    0x285 | 0x348 => BridgeAction::Amount(u32::from(c.aux)),
                    _ => BridgeAction::Option(0),
                });
            }
            out
        }
        ChoiceSchema::Allocate {
            budget,
            min_each,
            max_each,
            allow_unused,
        } => {
            let mut out = Vec::new();
            let mut stack = vec![(vec![], budget)];
            while let Some((prefix, remaining)) = stack.pop() {
                if prefix.len() == candidates.len() {
                    out.push(BridgeAction::Allocate(prefix));
                    if out.len() == limit {
                        break;
                    }
                    continue;
                }
                let left = (candidates.len() - prefix.len() - 1) as i32;
                let low = if allow_unused {
                    min_each
                } else {
                    min_each.max(remaining.saturating_sub(max_each.saturating_mul(left)))
                };
                let high = max_each.min(remaining.saturating_sub(min_each.saturating_mul(left)));
                let last = high.min(low.saturating_add(limit as i32 - 1));
                for amount in (low..=last).rev() {
                    let mut next = prefix.clone();
                    next.push((prefix.len() as u16, amount));
                    stack.push((next, remaining - amount));
                }
            }
            out
        }
        ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. } => {
            let mut out = Vec::new();
            let mut rune_empty: Option<BridgeAction> = None;
            let mut rune_nonempty: Option<BridgeAction> = None;
            let order: Vec<_> = (0..candidates.len() as u16).collect();
            let mut stack = vec![vec![]];
            while let Some(prefix) = stack.pop() {
                let (mask, stop) = if req.phase == SessionPhase::Effect {
                    vm_selection_prefix_legality(schema, &order, &prefix)
                } else {
                    session.set_prefix_legality(req, &prefix, candidates.len())
                };
                if stop {
                    let act = if matches!(schema, ChoiceSchema::Set { .. }) {
                        BridgeAction::Set(prefix.clone())
                    } else {
                        BridgeAction::Ordered(prefix.clone())
                    };
                    if rune_payment {
                        if prefix.is_empty() {
                            rune_empty = Some(act);
                        } else {
                            rune_nonempty = Some(act);
                            break;
                        }
                    } else {
                        out.push(act);
                        if out.len() == limit {
                            break;
                        }
                    }
                }
                let take_n = if rune_payment { mask.len() } else { limit };
                for (i, _) in mask
                    .iter()
                    .enumerate()
                    .filter(|(_, ok)| **ok)
                    .take(take_n)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                {
                    let mut next = prefix.clone();
                    next.push(i as u16);
                    stack.push(next);
                }
            }
            if rune_payment {
                if let Some(act) = rune_nonempty {
                    out.push(act);
                }
                if let Some(act) = rune_empty {
                    out.push(act);
                }
            }
            out
        }
    }
}

#[cfg(test)]
#[path = "transition_tests.rs"]
mod tests;
