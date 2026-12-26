//! Drives authoritative Riftbound timing until a seat must make a choice.

pub mod checkpoint;
mod choices;
mod combat;
mod deflect;
#[cfg(test)]
mod performance;
mod public_prompt;

pub use public_prompt::PublicPromptContext;

pub(crate) use choices::{
    PAY_OPTIONAL_DEPLOYMENT, SELECT_DEATH_REPLACEMENT, SKIP_OPTIONAL_DEPLOYMENT,
};

use std::collections::BTreeMap;

use tcg_core::{
    SamplingError,
    observation::{ActionSpec, entity_visible_to},
    random::Xoshiro256PlusPlus,
};
use tcg_ir::vm::{Ballot as EffectBallot, ChoiceKind, TargetBindings};

use super::*;
use crate::{
    combat::{AssignmentAnswer, AssignmentChoice, AssignmentRequest},
    spells::SpellTargetResponse,
    turn::TurnPhase,
};

const MOVE_UNIT: u16 = 0x340;
const ORDER_TRIGGER: u16 = 0x341;
const ACCEPT_TRIGGER: u16 = 0x342;
const DECLINE_TRIGGER: u16 = 0x343;
const CHOOSE_VM: u16 = 0x344;

/// Indices refer to the current actor's projected ballot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SessionInput {
    Option(u16),
    Set(Vec<u16>),
    Amount(u32),
    Vm(ChoiceAnswer),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionPhase {
    Priority(PriorityPrompt),
    Move,
    TriggerOrder,
    TriggerOptional,
    Combat,
    Effect,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionRequest {
    pub actor: SeatId,
    pub request: NonZeroU32,
    pub phase: SessionPhase,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SessionProgress {
    Choice(SessionRequest),
    Finished { winner: SeatId },
}

#[derive(Clone)]
enum Decision {
    NameTag(ChainId),
    AnnounceTag(ChainId),
    Priority(PriorityPrompt),
    Move(PreparedMove),
    TriggerOrder(Vec<usize>),
    TriggerOptional(usize),
    Combat(AssignmentRequest),
    Effect(EffectBallot),
}

/// The authoritative caller can access the Duel. Seat-facing clients should
/// read through `observe` and submit answers using the active request ID.
#[derive(Clone)]
pub struct RiftboundSession<'p, R> {
    duel: Duel<'p, R>,
    pending: Option<(SessionRequest, Decision)>,
    request_sequence: u32,
    moving: Option<PreparedMove>,
    opening_trigger: Option<(SeatId, usize)>,
    held: usize,
    showdown: combat::ShowdownFlow,
}

impl<'p> RiftboundSession<'p, Xoshiro256PlusPlus> {
    /// Retain a live request while applying the exact externally supplied world.
    pub fn determinize_with_assignment(
        &self,
        request: SessionRequest,
        decks: [DeterminizationDeck<'_>; 2],
        assignment: &HiddenAssignment,
        world_seed: u64,
    ) -> std::result::Result<Self, SamplingError<DeterminizationError>> {
        if self.request(request.actor) != Some(request) {
            return Err(SamplingError::Sampler(DeterminizationError::InactiveSeat));
        }
        let duel =
            self.duel
                .determinize_with_assignment(request.actor, decks, assignment, world_seed)?;
        Ok(self.with_duel(duel))
    }

    /// Fork a sampled world from this seat's visible state while retaining its active request.
    pub fn determinize_for_seat(
        &self,
        viewer: SeatId,
        decks: [DeterminizationDeck<'_>; 2],
        belief_weights: &BTreeMap<CardDefId, f32>,
        uniform_floor: f32,
        world_seed: u64,
    ) -> std::result::Result<Self, SamplingError<DeterminizationError>> {
        if self
            .pending
            .as_ref()
            .is_some_and(|(request, _)| request.actor != viewer)
        {
            return Err(SamplingError::Sampler(DeterminizationError::InactiveSeat));
        }
        let duel = self.duel.determinize_for_seat(
            viewer,
            decks,
            belief_weights,
            uniform_floor,
            world_seed,
        )?;
        Ok(self.with_duel(duel))
    }

    fn with_duel(&self, duel: Duel<'p, Xoshiro256PlusPlus>) -> Self {
        Self {
            duel,
            pending: self.pending.clone(),
            request_sequence: self.request_sequence,
            moving: self.moving.clone(),
            opening_trigger: self.opening_trigger,
            held: self.held,
            showdown: self.showdown.clone(),
        }
    }
}

pub(super) fn standard_route(_: &WorldState, _: MoveRoute) -> RouteRule {
    RouteRule::default()
}

pub(super) fn score_policy<R: RngSource + Clone>(duel: &Duel<'_, R>) -> ScorePolicy {
    ScorePolicy {
        threshold: duel.threshold,
        battlefield_prevented: false,
        point_gain_prevented: false,
        replace_point_with_draw: None,
    }
}

// Budget checks and accepts must see exactly the slice used for submission.
fn native_selection(schema: ChoiceSchema, order: &[u16], ranks: &[u16]) -> Vec<u16> {
    let mut indices: Vec<_> = ranks.iter().map(|&rank| order[usize::from(rank)]).collect();
    if matches!(schema, ChoiceSchema::Set { .. }) {
        indices.sort_unstable();
    }
    indices
}

#[test]
fn ranked_precheck_preserves_order_only_for_ordered() {
    let order = [4, 3, 2, 1, 0];
    let ranks = [0, 1];
    assert_eq!(
        native_selection(ChoiceSchema::Set { min: 2, max: 2 }, &order, &ranks),
        [3, 4]
    );
    assert_eq!(
        native_selection(ChoiceSchema::Ordered { min: 2, max: 2 }, &order, &ranks),
        [4, 3]
    );
}

fn is_rank_permutation(order: &[u16]) -> bool {
    let mut seen = vec![false; order.len()];
    order.iter().all(|&index| {
        seen.get_mut(usize::from(index))
            .is_some_and(|flag| !std::mem::replace(flag, true))
    })
}

/// VM entity lists have only cardinality and uniqueness constraints. Run the
/// same native completion search and map back to submission order for accepts.
pub fn vm_selection_prefix_legality(
    schema: ChoiceSchema,
    order: &[u16],
    prefix: &[u16],
) -> (Vec<bool>, bool) {
    if !is_rank_permutation(order) {
        return (vec![false; order.len()], false);
    }
    let candidates: Vec<_> = (0..order.len()).map(|i| i as u16).collect();
    choices::selection_prefix_legality(
        schema,
        &candidates,
        prefix,
        order.len(),
        |_| true,
        |items| schema.accepts_selection(&candidates, &native_selection(schema, order, items)),
    )
}

impl<'p, R: RngSource + Clone> RiftboundSession<'p, R> {
    pub fn new(duel: Duel<'p, R>) -> Self {
        Self {
            duel,
            pending: None,
            request_sequence: 0,
            moving: None,
            opening_trigger: None,
            held: 0,
            showdown: combat::ShowdownFlow::default(),
        }
    }

    pub fn duel(&self) -> &Duel<'p, R> {
        &self.duel
    }

    /// Enable optional copy-on-write causal recording on this session's match.
    pub fn enable_causal_ledger(&mut self) {
        self.duel.enable_causal_ledger();
    }

    /// Disable causal recording and return to zero-overhead mode.
    pub fn disable_causal_ledger(&mut self) {
        self.duel.disable_causal_ledger();
    }

    /// Detach and return the accumulated causal ledger.
    pub fn take_causal_ledger(&mut self) -> Option<CausalLedger> {
        self.duel.take_causal_ledger()
    }

    pub fn observe(&self, actor: SeatId) -> Option<DuelObservation<'_>> {
        self.duel.observe(actor)
    }

    pub fn request(&self, actor: SeatId) -> Option<SessionRequest> {
        self.pending
            .as_ref()
            .map(|(request, _)| *request)
            .filter(|request| request.actor == actor)
    }

    /// Replace the underlying RNG while preserving all physical world state and pending requests.
    pub fn with_rng<R2>(self, rng: R2) -> RiftboundSession<'p, R2> {
        RiftboundSession {
            duel: self.duel.with_rng(rng),
            pending: self.pending,
            request_sequence: self.request_sequence,
            moving: self.moving,
            opening_trigger: self.opening_trigger,
            held: self.held,
            showdown: self.showdown,
        }
    }

    /// Clone this session while swapping `DuelRules` for subsequent windows without altering
    /// the currently active non-`Priority(Choice)` prompt.
    pub fn clone_with_rules(&self, rules: Arc<DuelRules<'p>>) -> Self {
        let mut copy = self.clone();
        copy.duel.rules = rules;
        copy
    }

    /// Clone this session at a `Priority(Choice)` prompt and re-project its
    /// priority ballot under alternate prepared rules (e.g., `PaymentVersion::Auto`)
    /// without mutating the original session.
    pub fn reproject_priority_with_rules(
        &self,
        rules: Arc<DuelRules<'p>>,
    ) -> Result<Option<(Self, SessionRequest)>> {
        if !matches!(
            self.pending,
            Some((
                SessionRequest {
                    phase: SessionPhase::Priority(PriorityPrompt::Choice { .. }),
                    ..
                },
                Decision::Priority(PriorityPrompt::Choice { .. })
            ))
        ) {
            return Ok(None);
        }
        let mut copy = self.clone();
        copy.duel.rules = rules;
        copy.duel.invalidate_priority_ballot();
        copy.pending = None;
        let native = copy.duel.open_priority_standard()?;
        match copy.publish_native(native)? {
            Some(SessionProgress::Choice(req))
                if matches!(
                    req.phase,
                    SessionPhase::Priority(PriorityPrompt::Choice { .. })
                ) =>
            {
                Ok(Some((copy, req)))
            }
            _ => Ok(None),
        }
    }

    /// Return the legal next indices and whether this prefix is a legal complete submission.
    /// Sets use increasing indices to represent each unordered action once.
    pub fn set_prefix_legality(
        &self,
        request: SessionRequest,
        prefix: &[u16],
        max_candidates: usize,
    ) -> (Vec<bool>, bool) {
        self.selection_legality(request, prefix, max_candidates, None)
    }

    /// Prefix and mask are in canonical rank space. rank_to_native must be a
    /// permutation of the entire seat-local ballot, including for Ordered.
    pub fn ranked_prefix_legality(
        &self,
        request: SessionRequest,
        prefix: &[u16],
        rank_to_native: &[u16],
    ) -> (Vec<bool>, bool) {
        self.selection_legality(request, prefix, rank_to_native.len(), Some(rank_to_native))
    }

    fn selection_legality(
        &self,
        request: SessionRequest,
        prefix: &[u16],
        max_candidates: usize,
        rank_to_native: Option<&[u16]>,
    ) -> (Vec<bool>, bool) {
        let empty = || (vec![false; max_candidates], false);
        let Some((active, decision)) = &self.pending else {
            return empty();
        };
        if *active != request {
            return empty();
        }
        let Some(view) = self.observe(request.actor) else {
            return empty();
        };
        let Some(schema) = view.choice_schema() else {
            return empty();
        };
        let observed = view.candidates().unwrap_or_default();
        let count = observed.len().min(max_candidates);
        let candidates: Vec<_> = (0..count).filter_map(|i| u16::try_from(i).ok()).collect();

        if let Some(order) = rank_to_native
            && (order.len() != observed.len() || !is_rank_permutation(order))
        {
            return empty();
        }
        let within_budget = |selected: &[u16]| {
            if !matches!(
                decision,
                Decision::Priority(
                    PriorityPrompt::SpellTarget { .. }
                        | PriorityPrompt::SpellRepeatTarget { .. }
                        | PriorityPrompt::SpellZoneFirst { .. }
                )
            ) {
                return true;
            }
            view.spell_target_deflect_cap().is_none_or(|limit| {
                selected
                    .iter()
                    .map(|&i| u32::from(observed[usize::from(i)].cost_ref))
                    .sum::<u32>()
                    <= limit
            }) && view.spell_target_budget().is_none_or(|budget| {
                selected
                    .iter()
                    .map(|&i| u32::from(observed[usize::from(i)].aux))
                    .sum::<u32>()
                    <= budget.max_total_stat
            })
        };

        let accepts = |selected: &[u16]| {
            if !schema.accepts_selection(&candidates, selected) {
                return false;
            }
            let Decision::Priority(prompt) = decision else {
                // Move exposes independently payable unit choices. VM sets and ordered
                // lists have precisely the projected shape constraints.
                return true;
            };
            let Some((actor, native_request)) = choices::prompt_identity(prompt) else {
                return false;
            };
            if matches!(
                prompt,
                PriorityPrompt::DeckInspection { .. }
                    | PriorityPrompt::HandSelection { .. }
                    | PriorityPrompt::ReadyRunes { .. }
                    | PriorityPrompt::RuneRecycle { .. }
                    | PriorityPrompt::ShownPrediction { .. }
                    | PriorityPrompt::SplitDamage { .. }
                    | PriorityPrompt::Weaponmaster { .. }
            ) {
                // The published indices already denote actors' visible entities.
                // Check the VM's request without applying the continuation, which
                // may draw, inspect, shuffle or otherwise use match randomness.
                let observer = &self.duel.entry.observers[usize::from(actor.index())];
                let entities: Option<Vec<_>> = selected
                    .iter()
                    .map(|&index| {
                        let handle = observed[usize::from(index)].subject?;
                        observer.resolve_handle(self.duel.world(), handle)
                    })
                    .collect();
                return entities.is_some_and(|entities| {
                    self.duel.resolving.as_ref().is_some_and(|(_, vm)| {
                        vm.accepts_pending_choice(actor, &ChoiceAnswer::Entities(entities))
                    })
                });
            }
            if matches!(prompt, PriorityPrompt::SpellTarget { .. })
                && let Some(ballot) = self.duel.spell_target()
            {
                if ballot.payable_pairs().is_some() {
                    return <[u16; 2]>::try_from(selected)
                        .is_ok_and(|pair| ballot.accepts_payable_pair(pair));
                }
                return self
                    .duel
                    .clone()
                    .prepare_spell_target(
                        ballot,
                        actor,
                        SpellTargetResponse {
                            request: native_request,
                            options: selected,
                        },
                    )
                    .is_ok();
            }
            // These ballots bind public targets or check aggregate payment.
            // They prepare or announce actions, without advancing a resolving VM.
            match prompt {
                PriorityPrompt::EquipmentCost { .. } => self
                    .duel
                    .bind_equipment_cost(
                        actor,
                        SpellTargetResponse {
                            request: native_request,
                            options: selected,
                        },
                    )
                    .is_ok(),
                PriorityPrompt::ShowOff { .. } => self
                    .duel
                    .clone()
                    .validate_show_off_selection(
                        actor,
                        ShowOffResponse {
                            request: native_request,
                            options: selected,
                        },
                    )
                    .is_ok(),
                PriorityPrompt::DeploymentObject { .. }
                | PriorityPrompt::EquipmentHost { .. }
                | PriorityPrompt::OrderedStrike { .. }
                | PriorityPrompt::SpellBuff { .. }
                | PriorityPrompt::SpellModal { .. }
                | PriorityPrompt::SpellRepeatTarget { .. }
                | PriorityPrompt::SpellTargetRepair { .. }
                | PriorityPrompt::SpellZoneFirst { .. }
                | PriorityPrompt::TriggerObjectFee { .. }
                | PriorityPrompt::TriggerTarget(_) => choices::submit(
                    &mut self.duel.clone(),
                    *prompt,
                    actor,
                    native_request,
                    &SessionInput::Set(selected.to_vec()),
                )
                .is_ok(),
                _ => false,
            }
        };
        if let Some(order) = rank_to_native {
            let native = |ranks: &[u16]| native_selection(schema, order, ranks);
            return choices::selection_prefix_legality(
                schema,
                &candidates,
                prefix,
                max_candidates,
                |ranks| within_budget(&native(ranks)),
                |ranks| accepts(&native(ranks)),
            );
        }
        choices::selection_prefix_legality(
            schema,
            &candidates,
            prefix,
            max_candidates,
            within_budget,
            accepts,
        )
    }

    pub fn advance(&mut self) -> Result<SessionProgress> {
        self.advance_observing_combat(|_, _| {})
    }

    /// As `advance`, with a read-only observer of the frozen assignment roster.
    /// A battle may finish inside one transition without issuing a ballot. The
    /// same roster can be observed again when a pending choice is resumed.
    pub fn advance_observing_combat(
        &mut self,
        mut observe: impl FnMut(tcg_core::ZoneId, &[crate::combat::CombatUnit]),
    ) -> Result<SessionProgress> {
        if let Some((request, _)) = &self.pending {
            return Ok(SessionProgress::Choice(*request));
        }
        loop {
            if let Some(winner) = self.duel.turn().winner() {
                return Ok(SessionProgress::Finished { winner });
            }
            if let Some(pending) = &self.duel.pending_tag {
                let actor = pending.actor;
                let id = pending.id;
                let choices = pending
                    .tags
                    .iter()
                    .map(|&tag| -> Result<_> {
                        Ok(ActionSpec {
                            kind: CHOOSE_VM,
                            aux: self.duel.tag_choice_index(tag)?,
                            ..ActionSpec::default()
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.project(actor, ChoiceSchema::Option, &choices)?;
                return self.publish(actor, SessionPhase::Effect, Decision::AnnounceTag(id));
            }
            if let Some(movement) = self.moving.take() {
                let actor = movement.command().actor;
                let actions: Vec<_> = movement.actions(MOVE_UNIT).collect();
                self.project(actor, movement.schema(), &actions)?;
                return self.publish(actor, SessionPhase::Move, Decision::Move(movement));
            }
            if let Some((actor, index)) = self.opening_trigger.take() {
                if let Some(progress) = self.open_trigger(actor, index)? {
                    return Ok(progress);
                }
                continue;
            }
            let window = self.duel.turn().priority().window();
            if !self.duel.pending_triggers().is_empty()
                && !matches!(
                    window,
                    Window::PlacingTriggers
                        | Window::Resolving(_)
                        | Window::ReadyToResolve(_)
                        | Window::CleaningUp(_)
                )
                && !self.duel.board_resolution.has_pending()
                && !self.duel.has_combat_death_choice()
                && !self.duel.token_plays.has_pending()
            {
                self.duel.begin_trigger_placement()?;
                continue;
            }
            if matches!(window, Window::Main(_) | Window::BetweenTurns) {
                self.duel.open_queued_move_contest()?;
                if self.duel.turn().priority().window() != window {
                    continue;
                }
            }
            match window {
                Window::BetweenTurns => {
                    self.advance_turn()?;
                }
                Window::Main(_)
                | Window::ShowdownFocus(_)
                | Window::ShowdownPriority(_)
                | Window::SpellPriority(_) => {
                    let native = self.duel.open_priority_standard()?;
                    if let Some(progress) = self.publish_native(native)? {
                        return Ok(progress);
                    }
                    if window == self.duel.turn().priority().window() {
                        return Err(MatchError::Window(window).into());
                    }
                }
                Window::PlacingTriggers => {
                    if let Some(progress) = self.advance_triggers()? {
                        return Ok(progress);
                    }
                }
                Window::ReadyToResolve(id) => {
                    if let Some(actor) = self.duel.tag_chooser(id) {
                        let choices = self
                            .duel
                            .legal_tags()
                            .iter()
                            .enumerate()
                            .map(|(index, _)| ActionSpec {
                                kind: CHOOSE_VM,
                                aux: index as u16,
                                ..ActionSpec::default()
                            })
                            .collect::<Vec<_>>();
                        self.project(actor, ChoiceSchema::Option, &choices)?;
                        return self.publish(actor, SessionPhase::Effect, Decision::NameTag(id));
                    }
                    self.duel
                        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)?;
                }
                Window::Resolving(_) => {
                    if let Some(progress) = self.advance_effect()? {
                        return Ok(progress);
                    }
                }
                Window::CleaningUp(id) => {
                    let next = match self.duel.finish_chain_cleanup(id) {
                        Err(error)
                            if matches!(
                                error.downcast_ref::<MatchError>(),
                                Some(MatchError::PendingTriggers)
                            ) =>
                        {
                            self.duel.begin_trigger_placement()?;
                            continue;
                        }
                        result => result?,
                    };
                    if next == window {
                        let native = self.duel.open_priority_standard()?;
                        if let Some(progress) = self.publish_native(native)? {
                            return Ok(progress);
                        }
                        if self.duel.turn().priority().window() == window {
                            if self.duel.pending_triggers().is_empty() {
                                return Err(MatchError::Window(window).into());
                            }
                            // No choice remains on this item. A captured trigger
                            // must enter placement before cleanup can progress.
                            self.duel.begin_trigger_placement()?;
                        }
                    }
                }
                Window::ResolveShowdownAttack => {
                    self.duel
                        .turn
                        .priority_mut()
                        .finish_showdown_attack(false)?;
                }
                Window::FinishShowdown => {
                    if self.duel.board_resolution.has_pending() {
                        let native = self.duel.open_priority_standard()?;
                        return self
                            .publish_native(native)?
                            .ok_or_else(|| MatchError::Window(window).into());
                    }
                    match self.showdown.advance(&mut self.duel, &mut observe)? {
                        combat::ShowdownStep::Choice(request) => {
                            return self.publish_combat(request);
                        }
                        combat::ShowdownStep::Progressed | combat::ShowdownStep::Finished => {}
                    }
                }
                Window::Ended => return Err(MatchError::Window(window).into()),
            }
        }
    }

    pub fn submit(
        &mut self,
        actor: SeatId,
        request: NonZeroU32,
        input: &SessionInput,
    ) -> Result<()> {
        let Some((offered, mut decision)) = self.pending.take() else {
            return Err(BallotError::StaleRequest.into());
        };
        if (offered.actor, offered.request) != (actor, request) {
            self.pending = Some((offered, decision));
            return Err(BallotError::StaleRequest.into());
        }
        let result = self.apply_choice(actor, &mut decision, input);
        if result.is_err() {
            self.pending = Some((offered, decision));
        } else {
            self.duel.capture_recycled_runes()?;
        }
        result
    }

    fn apply_choice(
        &mut self,
        actor: SeatId,
        decision: &mut Decision,
        input: &SessionInput,
    ) -> Result<()> {
        match decision {
            Decision::NameTag(id) => self.duel.enter_with_tag(*id, actor, option(input)?)?,
            Decision::AnnounceTag(id) => self.duel.announce_tag(*id, actor, option(input)?)?,
            Decision::Priority(prompt) => {
                let (_, native) =
                    choices::prompt_identity(prompt).ok_or(BallotError::StaleRequest)?;
                if let Some(submission) =
                    choices::submit(&mut self.duel, *prompt, actor, native, input)?
                    && let PrioritySubmission::Move(movement) = submission
                {
                    self.moving = Some(movement);
                }
            }
            Decision::Move(movement) => {
                let SessionInput::Set(units) = input else {
                    return Err(BallotError::InvalidOption.into());
                };
                let MoveCommit::Applied(receipt) =
                    self.duel.commit_move(movement, units, standard_route)?
                else {
                    return Err(BallotError::StaleRequest.into());
                };
                self.duel.capture_moved(receipt)?;
                if let Some(contest) = receipt.showdown(
                    &self.duel.movement(),
                    self.duel.world(),
                    self.duel.battlefield_control(),
                ) {
                    self.duel
                        .queue_move_contest(contest.attacker, contest.battlefield);
                }
            }
            Decision::TriggerOrder(indices) => {
                let index = *indices
                    .get(option(input)?)
                    .ok_or(BallotError::InvalidOption)?;
                self.opening_trigger = Some((actor, index));
            }
            Decision::TriggerOptional(index) => {
                let accepted = match option(input)? {
                    0 => true,
                    1 => false,
                    _ => return Err(BallotError::InvalidOption.into()),
                };
                self.place_plain_trigger(actor, *index, accepted)?;
            }
            Decision::Combat(request) => {
                let answer = assignment_answer(&request.choice, input)?;
                self.showdown.submit(actor, request.id, answer)?;
            }
            Decision::Effect(ballot) => {
                let answer = effect_answer(&ballot.request.kind, input)?;
                self.duel.resume_effect(ballot.ticket, actor, &answer)?;
            }
        }
        Ok(())
    }

    fn advance_turn(&mut self) -> Result<()> {
        let actor = self.duel.turn().active();
        match self.duel.turn().phase() {
            TurnPhase::Awaken => {
                self.duel.awaken(false)?;
            }
            TurnPhase::Beginning => {
                if !self.duel.beginning_dispatched {
                    self.duel.capture_beginning()?;
                    return Ok(());
                }
                // Score the Hold step before placing its captures. Reaching the
                // winning score ends the match at that battlefield.
                while let Some(field) = self.duel.battlefield_control().get(self.held).copied() {
                    self.held += 1;
                    if field.controller == Some(actor) {
                        let policy = score_policy(&self.duel);
                        self.duel.score(
                            BattlefieldScore {
                                actor,
                                site: field.site,
                                kind: UnitScoringKind::Hold,
                            },
                            policy,
                        )?;
                        if self.duel.turn().winner().is_some() {
                            return Ok(());
                        }
                        if let Some(winner) = self.duel.turn().scores().winner(self.duel.threshold)
                        {
                            self.duel.turn.finish(winner);
                            self.duel.clear_finished_information()?;
                            return Ok(());
                        }
                    }
                }
                if self.duel.pending_triggers().is_empty() {
                    self.held = 0;
                    self.duel.finish_beginning()?;
                }
            }
            TurnPhase::Channel => {
                self.duel
                    .channel(self.duel.turn().base_channel_limit(), 0)?;
            }
            TurnPhase::Draw => {
                self.duel.draw_for_turn()?;
            }
            TurnPhase::AfterDraw => self.duel.finish_draw()?,
            TurnPhase::Ending => {
                self.duel.finish_ending()?;
            }
            phase => {
                return Err(VmError::HostFailure(format!(
                    "unhandled automatic turn phase {phase:?}"
                ))
                .into());
            }
        }
        Ok(())
    }

    fn advance_triggers(&mut self) -> Result<Option<SessionProgress>> {
        if self.duel.pending_triggers().is_empty() {
            self.duel.finish_trigger_placement()?;
            return Ok(None);
        }
        let native = self.duel.open_priority_standard()?;
        if let Some(choice) = self.publish_native(native)? {
            return Ok(Some(choice));
        }
        if self.duel.turn().priority().window() != Window::PlacingTriggers
            || self.duel.pending_triggers().is_empty()
        {
            return Ok(None);
        }
        let indices: Vec<_> = self.duel.trigger_placement_options().collect();
        let Some(&index) = indices.first() else {
            return Err(MatchError::InvalidTriggerChoice.into());
        };
        let actor = self.duel.pending_triggers()[index].chooser;
        if indices.len() == 1 {
            return self.open_trigger(actor, index);
        }
        let actions: Vec<_> = indices
            .iter()
            .map(|&index| self.trigger_action(actor, index, ORDER_TRIGGER))
            .collect();
        self.project(actor, ChoiceSchema::Option, &actions)?;
        self.publish(
            actor,
            SessionPhase::TriggerOrder,
            Decision::TriggerOrder(indices),
        )
        .map(Some)
    }

    fn open_trigger(&mut self, actor: SeatId, index: usize) -> Result<Option<SessionProgress>> {
        let before = self.duel.pending_triggers().len();
        let capture = &self.duel.pending_triggers()[index];
        if !capture.has_declaration() && !capture.optional && capture.scheduled_selection.is_none()
        {
            self.place_plain_trigger(actor, index, true)?;
            return Ok(None);
        }
        let spec = capture
            .has_declaration()
            .then(|| self.duel.rules.triggers.declaration(capture))
            .transpose()?;
        let chosen =
            if spec.is_none() && !capture.payment_required && capture.scheduled_selection.is_some()
            {
                self.duel.open_trigger_targets(actor, index)?
            } else if spec.is_some_and(|spec| spec.player_target.is_some()) {
                self.duel.open_opponent_trigger(actor, index)?
            } else if spec.is_some_and(|spec| spec.zone_target.is_some()) {
                self.duel.open_zone_trigger(actor, index)?
            } else if capture.payment_required {
                self.duel.open_trigger_fee(actor, index)?
            } else if self.duel.is_token_producer(capture)?
                || spec.is_some_and(|spec| !spec.targets.is_empty())
            {
                self.duel.open_trigger_targets(actor, index)?
            } else if let Some(prompt) = self.duel.open_exchange_trigger(actor, index)? {
                Some(prompt)
            } else if !self.duel.pending_triggers()[index].optional {
                self.place_plain_trigger(actor, index, true)?;
                None
            } else {
                let actions = [ACCEPT_TRIGGER, DECLINE_TRIGGER]
                    .map(|kind| self.trigger_action(actor, index, kind));
                self.project(actor, ChoiceSchema::Option, &actions)?;
                return self
                    .publish(
                        actor,
                        SessionPhase::TriggerOptional,
                        Decision::TriggerOptional(index),
                    )
                    .map(Some);
            };
        if let Some(prompt) = chosen
            && let Some(opened) = self.publish_native(prompt)?
        {
            return Ok(Some(opened));
        }
        if self.duel.turn().priority().window() == Window::PlacingTriggers
            && self.duel.pending_triggers().len() == before
        {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        Ok(None)
    }

    fn trigger_action(&self, actor: SeatId, index: usize, kind: u16) -> ActionSpec {
        let capture = &self.duel.pending_triggers()[index];
        // A captured trigger survives a donor leaving its original incarnation.
        let subject = entity_visible_to(
            self.duel.world(),
            actor,
            capture.donor,
            |seat, card, location, zone| self.duel.private_visibility(seat, card, location, zone),
        )
        .then_some(capture.donor);
        ActionSpec {
            kind,
            subject,
            aux: capture.event.0,
            // A mode keeps its identity even when earlier alternatives have
            // already been used or lack a legal target.
            flags: if capture.modal_wave.is_some() {
                u16::try_from(capture.slot + 1).unwrap_or(u16::MAX)
            } else {
                capture
                    .scoring_site()
                    .map_or(0, |site| u16::from(site.0) + 1)
            },
            ..ActionSpec::default()
        }
    }

    fn place_plain_trigger(&mut self, actor: SeatId, index: usize, accepted: bool) -> Result<()> {
        self.duel.place_trigger(
            actor,
            index,
            Announcement {
                accepted,
                targets: TargetBindings::new(),
                payment: None,
            },
        )?;
        Ok(())
    }

    fn advance_effect(&mut self) -> Result<Option<SessionProgress>> {
        let native = self.duel.open_priority_standard()?;
        if let Some(progress) = self.publish_native(native)? {
            return Ok(Some(progress));
        }
        if let ChainProgress::Effect(Progress::NeedChoice(ballot)) = self.duel.advance_effect(96)? {
            let native = self.duel.open_priority_standard()?;
            if let Some(progress) = self.publish_native(native)? {
                return Ok(Some(progress));
            }
            let actor = ballot.request.player;
            let mut actions = effect_actions(&ballot.request.kind);
            if let Some(choice) = self
                .duel
                .inspection_pause
                .as_ref()
                .and_then(|plan| plan.choice_for(actor))
                && let [action] = actions.as_mut_slice()
            {
                action.flags = choice as u16;
                action.cost_ref = u16::from(choice == InspectionChoice::Play);
            }
            self.project(actor, ballot.request.kind.schema(), &actions)?;
            return self
                .publish(actor, SessionPhase::Effect, Decision::Effect(ballot))
                .map(Some);
        }
        Ok(None)
    }

    fn publish_native(&mut self, prompt: PriorityPrompt) -> Result<Option<SessionProgress>> {
        let Some((actor, _)) = choices::prompt_identity(&prompt) else {
            return Ok(None);
        };
        choices::project_special(&mut self.duel, actor, prompt)?;
        self.publish(
            actor,
            SessionPhase::Priority(prompt),
            Decision::Priority(prompt),
        )
        .map(Some)
    }

    fn publish_combat(&mut self, request: AssignmentRequest) -> Result<SessionProgress> {
        let actions = combat_actions(&request.choice)?;
        self.project(request.seat, ChoiceSchema::Option, &actions)?;
        self.publish(
            request.seat,
            SessionPhase::Combat,
            Decision::Combat(request),
        )
    }

    fn publish(
        &mut self,
        actor: SeatId,
        phase: SessionPhase,
        decision: Decision,
    ) -> Result<SessionProgress> {
        let request = self
            .request_sequence
            .checked_add(1)
            .and_then(NonZeroU32::new)
            .ok_or(MatchError::PrioritySequenceExhausted)?;
        self.request_sequence = request.get();
        let record = SessionRequest {
            actor,
            request,
            phase,
        };
        self.pending = Some((record, decision));
        Ok(SessionProgress::Choice(record))
    }

    fn project(
        &mut self,
        actor: SeatId,
        schema: ChoiceSchema,
        actions: &[ActionSpec],
    ) -> Result<()> {
        self.duel.project(Some(ProjectionBallot {
            active: actor,
            schema,
            actions,
        }))
    }
}

fn option(input: &SessionInput) -> Result<usize> {
    match input {
        SessionInput::Option(index) => Ok(usize::from(*index)),
        _ => Err(BallotError::InvalidOption.into()),
    }
}

fn assignment_answer(choice: &AssignmentChoice, input: &SessionInput) -> Result<AssignmentAnswer> {
    match choice {
        AssignmentChoice::Priority { options, .. } => options
            .get(option(input)?)
            .copied()
            .map(AssignmentAnswer::Priority),
        AssignmentChoice::Allocate(options) => options
            .get(option(input)?)
            .copied()
            .map(AssignmentAnswer::Allocate),
        AssignmentChoice::OverflowTarget(options) => options
            .get(option(input)?)
            .copied()
            .map(AssignmentAnswer::OverflowTarget),
        AssignmentChoice::OverflowAmount { max, .. } => match input {
            SessionInput::Amount(amount) if (1..=*max).contains(amount) => {
                Some(AssignmentAnswer::OverflowAmount(*amount))
            }
            SessionInput::Option(index) if u32::from(*index) < *max => {
                Some(AssignmentAnswer::OverflowAmount(u32::from(*index) + 1))
            }
            _ => None,
        },
    }
    .ok_or_else(|| BallotError::InvalidOption.into())
}

fn combat_actions(choice: &AssignmentChoice) -> Result<Vec<ActionSpec>> {
    let candidate = |kind, subject, aux| ActionSpec {
        kind,
        subject,
        aux,
        ..ActionSpec::default()
    };
    Ok(match choice {
        AssignmentChoice::Priority { options, .. } => options
            .iter()
            .enumerate()
            .map(|(index, _)| candidate(0x345, None, index as u16))
            .collect(),
        AssignmentChoice::Allocate(options) => options
            .iter()
            .map(|allocation| {
                candidate(
                    0x346,
                    Some(allocation.target),
                    u16::try_from(allocation.amount).unwrap_or(u16::MAX),
                )
            })
            .collect(),
        AssignmentChoice::OverflowTarget(options) => options
            .iter()
            .map(|&target| candidate(0x347, Some(target), 0))
            .collect(),
        AssignmentChoice::OverflowAmount { target, max } => (1..=u16::try_from(*max)?)
            .map(|amount| candidate(0x348, Some(*target), amount))
            .collect(),
    })
}

fn effect_actions(choice: &ChoiceKind) -> Vec<ActionSpec> {
    match choice {
        ChoiceKind::Modes { candidates } => candidates
            .iter()
            .map(|&candidate| ActionSpec {
                kind: CHOOSE_VM,
                flags: u16::from(candidate & super::resolution_payment::AMOUNT != 0),
                aux: u16::try_from(candidate & !super::resolution_payment::AMOUNT)
                    .unwrap_or(u16::MAX),
                ..ActionSpec::default()
            })
            .collect(),
        ChoiceKind::Entity { candidates, .. }
        | ChoiceKind::Entities { candidates, .. }
        | ChoiceKind::Ordered { candidates, .. }
        | ChoiceKind::Allocation { candidates, .. } => candidates
            .iter()
            .map(|&entity| ActionSpec {
                kind: CHOOSE_VM,
                subject: Some(entity),
                ..ActionSpec::default()
            })
            .collect(),
    }
}

fn effect_answer(choice: &ChoiceKind, input: &SessionInput) -> Result<ChoiceAnswer> {
    if let SessionInput::Vm(answer) = input {
        return Ok(answer.clone());
    }
    match choice {
        ChoiceKind::Modes { candidates } => candidates
            .get(option(input)?)
            .copied()
            .map(ChoiceAnswer::Mode)
            .ok_or_else(|| BallotError::InvalidOption.into()),
        ChoiceKind::Entity { candidates, .. } => candidates
            .get(option(input)?)
            .copied()
            .map(|entity| ChoiceAnswer::Entities(vec![entity]))
            .ok_or_else(|| BallotError::InvalidOption.into()),
        ChoiceKind::Entities { candidates, .. } | ChoiceKind::Ordered { candidates, .. } => {
            let SessionInput::Set(selected) = input else {
                return Err(BallotError::InvalidOption.into());
            };
            let entities = selected
                .iter()
                .map(|&index| {
                    candidates
                        .get(usize::from(index))
                        .copied()
                        .ok_or(BallotError::InvalidOption)
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(ChoiceAnswer::Entities(entities))
        }
        ChoiceKind::Allocation { .. } => Err(BallotError::InvalidOption.into()),
    }
}
