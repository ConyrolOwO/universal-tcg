//! Drives authoritative Riftbound timing until a seat must make a choice.

pub mod checkpoint;
mod choices;
mod combat;
#[cfg(test)]
mod performance;

pub(crate) use choices::{
    PAY_OPTIONAL_DEPLOYMENT, SELECT_DEATH_REPLACEMENT, SKIP_OPTIONAL_DEPLOYMENT,
};

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::{Ballot as EffectBallot, ChoiceKind, TargetBindings};

use super::*;
use crate::{
    combat::{AssignmentAnswer, AssignmentChoice, AssignmentRequest},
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

enum Decision {
    Priority(PriorityPrompt),
    Move(PreparedMove),
    TriggerOrder(Vec<usize>),
    TriggerOptional(usize),
    Combat(AssignmentRequest),
    Effect(EffectBallot),
}

/// The authoritative caller can access the Duel. Seat-facing clients should
/// read through `observe` and submit answers using the active request ID.
pub struct RiftboundSession<'p, R> {
    duel: Duel<'p, R>,
    pending: Option<(SessionRequest, Decision)>,
    request_sequence: u32,
    moving: Option<PreparedMove>,
    moved: Option<MoveReceipt>,
    opening_trigger: Option<(SeatId, usize)>,
    held: usize,
    showdown: combat::ShowdownFlow,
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

impl<'p, R: RngSource + Clone> RiftboundSession<'p, R> {
    pub fn new(duel: Duel<'p, R>) -> Self {
        Self {
            duel,
            pending: None,
            request_sequence: 0,
            moving: None,
            moved: None,
            opening_trigger: None,
            held: 0,
            showdown: combat::ShowdownFlow::default(),
        }
    }

    pub fn duel(&self) -> &Duel<'p, R> {
        &self.duel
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

    pub fn advance(&mut self) -> Result<SessionProgress> {
        if let Some((request, _)) = &self.pending {
            return Ok(SessionProgress::Choice(*request));
        }
        loop {
            if let Some(winner) = self.duel.turn().winner() {
                return Ok(SessionProgress::Finished { winner });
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
                    Window::PlacingTriggers | Window::Resolving(_) | Window::ReadyToResolve(_)
                )
                && !self.duel.board_resolution.has_pending()
                && !self.duel.has_combat_death_choice()
                && !self.duel.token_plays.has_pending()
            {
                self.duel.begin_trigger_placement()?;
                continue;
            }
            if matches!(window, Window::Main(_))
                && let Some(moved) = self.moved.take()
            {
                self.duel.open_move_showdown(&moved, false)?;
                continue;
            }
            match window {
                Window::BetweenTurns => self.advance_turn()?,
                Window::Main(_)
                | Window::ShowdownFocus(_)
                | Window::ShowdownPriority(_)
                | Window::SpellPriority(_) => {
                    let native = self.duel.open_priority(standard_route, &[])?;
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
                Window::ReadyToResolve(_) => {
                    self.duel
                        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)?;
                }
                Window::Resolving(_) => {
                    if let Some(progress) = self.advance_effect()? {
                        return Ok(progress);
                    }
                }
                Window::CleaningUp(id) => {
                    let next = self.duel.finish_chain_cleanup(id)?;
                    if next == window {
                        let native = self.duel.open_priority(standard_route, &[])?;
                        if let Some(progress) = self.publish_native(native)? {
                            return Ok(progress);
                        }
                        if self.duel.turn().priority().window() == window
                            && self.duel.pending_triggers().is_empty()
                        {
                            return Err(MatchError::Window(window).into());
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
                        let native = self.duel.open_priority(standard_route, &[])?;
                        return self
                            .publish_native(native)?
                            .ok_or_else(|| MatchError::Window(window).into());
                    }
                    match self.showdown.advance(&mut self.duel)? {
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
                self.moved = Some(receipt.clone());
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
                } else if let Some(field) = self.duel.battlefield_control().get(self.held).copied()
                {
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
                    }
                } else {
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
        let native = self.duel.open_priority(standard_route, &[])?;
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
            .map(|&index| ActionSpec {
                kind: ORDER_TRIGGER,
                subject: Some(self.duel.pending_triggers()[index].donor),
                aux: self.duel.pending_triggers()[index].event.0,
                ..ActionSpec::default()
            })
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
        let capture = &self.duel.pending_triggers()[index];
        let spec = self.duel.rules.triggers.declaration(capture)?;
        let chosen = if spec.player_target.is_some() {
            self.duel.open_opponent_trigger(actor, index)?
        } else if spec.zone_target.is_some() {
            self.duel.open_zone_trigger(actor, index)?
        } else if capture.payment_required && !capture.is_reflexive() {
            self.duel.open_trigger_fee(actor, index)?
        } else if self.duel.is_token_producer(capture)? || !spec.targets.is_empty() {
            self.duel.open_trigger_targets(actor, index)?
        } else if let Some(prompt) = self.duel.open_exchange_trigger(actor, index)? {
            Some(prompt)
        } else if !self.duel.pending_triggers()[index].optional {
            self.place_plain_trigger(actor, index, true)?;
            None
        } else {
            let capture = &self.duel.pending_triggers()[index];
            let actions = [ACCEPT_TRIGGER, DECLINE_TRIGGER].map(|kind| ActionSpec {
                kind,
                subject: Some(capture.donor),
                aux: capture.event.0,
                ..ActionSpec::default()
            });
            self.project(actor, ChoiceSchema::Option, &actions)?;
            return self
                .publish(
                    actor,
                    SessionPhase::TriggerOptional,
                    Decision::TriggerOptional(index),
                )
                .map(Some);
        };
        chosen
            .map(|prompt| self.publish_native(prompt))
            .transpose()
            .map(Option::flatten)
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
        let native = self.duel.open_priority(standard_route, &[])?;
        if let Some(progress) = self.publish_native(native)? {
            return Ok(Some(progress));
        }
        if let ChainProgress::Effect(Progress::NeedChoice(ballot)) = self.duel.advance_effect(96)? {
            let native = self.duel.open_priority(standard_route, &[])?;
            if let Some(progress) = self.publish_native(native)? {
                return Ok(Some(progress));
            }
            let actor = ballot.request.player;
            let actions = effect_actions(&ballot.request.kind);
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
                aux: u16::try_from(candidate).unwrap_or(u16::MAX),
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
