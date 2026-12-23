//! Seat-local player declarations before a captured trigger enters the Chain.

use std::{fmt, num::NonZeroU32};

use tcg_core::{
    SeatId, WorldState,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, CandidateAction, ObservationCache},
};
use tcg_ir::{eval::ExprHost, vm::TargetBindings};

use crate::priority::Window;

use super::{Announcement, CapturedTrigger, TriggerError, Triggers, placement_options};

pub const CHOOSE_OPPONENT: u16 = 0x273;

#[derive(Clone, Copy)]
pub struct OpponentPlacement<'a> {
    pub pending: &'a [CapturedTrigger],
    pub active: SeatId,
    pub window: Window,
}

pub struct OpponentBallotContext<'a, H> {
    pub world: &'a WorldState,
    pub host: &'a H,
    pub placement: OpponentPlacement<'a>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OpponentRequest {
    pub request: NonZeroU32,
    pub index: usize,
    pub chooser: SeatId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OpponentResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

#[derive(Debug)]
pub enum OpponentBallotError {
    WrongWindow,
    WrongSeat,
    StaleRequest,
    StaleProjection,
    InvalidOption,
    Unsupported,
    Rules(TriggerError),
}

impl fmt::Display for OpponentBallotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongWindow => f.write_str("opponent declarations require trigger placement"),
            Self::WrongSeat => f.write_str("the opponent declaration belongs to another seat"),
            Self::StaleRequest => f.write_str("the opponent declaration is no longer pending"),
            Self::StaleProjection => f.write_str("the opponent declaration projection is stale"),
            Self::InvalidOption => {
                f.write_str("the opponent approval is outside the offered declaration")
            }
            Self::Unsupported => f.write_str("the trigger needs an additional declaration"),
            Self::Rules(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for OpponentBallotError {}

impl From<TriggerError> for OpponentBallotError {
    fn from(error: TriggerError) -> Self {
        Self::Rules(error)
    }
}

#[derive(Clone)]
pub struct OpponentBallot {
    request: OpponentRequest,
    capture: CapturedTrigger,
    opponent: SeatId,
    actions: Vec<ActionSpec>,
}

impl OpponentBallot {
    /// Even the singleton legal opponent requires an explicit seat choice.
    pub fn offer(
        triggers: &Triggers<'_>,
        context: &OpponentBallotContext<'_, impl ExprHost>,
        request: OpponentRequest,
    ) -> Result<Option<Self>, OpponentBallotError> {
        let capture = pending_capture(context.placement, request)?;
        let spec = triggers.declaration(capture)?;
        if spec.player_target.is_none()
            || spec.optional
            || spec.finalization_cost.is_some()
            || !spec.targets.is_empty()
            // Per-capture limits have already been consumed by the host.
            || capture.usage.is_some()
        {
            return Err(OpponentBallotError::Unsupported);
        }
        let Some(opponent) = triggers
            .opponent_target(capture, context.host)?
            .filter(|seat| seat.index() < context.world.seat_count())
        else {
            return Ok(None);
        };
        let mut actions = vec![ActionSpec {
            kind: CHOOSE_OPPONENT,
            aux: u16::from(opponent.index()),
            ..Default::default()
        }];
        if matches!(
            spec.player_target,
            Some(super::PlayerTargetSpecRef::AnyPlayer { .. })
        ) {
            actions.push(ActionSpec {
                kind: CHOOSE_OPPONENT,
                aux: u16::from(capture.origin.actor.index()),
                ..Default::default()
            });
        }
        Ok(Some(Self {
            request,
            capture: capture.clone(),
            opponent,
            actions,
        }))
    }

    pub const fn request(&self) -> OpponentRequest {
        self.request
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.request.chooser,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    /// Validates the offer against the current pending capture and cache.
    /// The host can then call `Triggers::prepare_with_player` and enqueue.
    pub fn bind(
        &self,
        triggers: &Triggers<'_>,
        context: &OpponentBallotContext<'_, impl ExprHost>,
        cache: &ObservationCache,
        chooser: SeatId,
        response: OpponentResponse,
    ) -> Result<SeatId, OpponentBallotError> {
        let view = cache.observe_view();
        if chooser != self.request.chooser || view.viewer != chooser {
            return Err(OpponentBallotError::WrongSeat);
        }
        if response.request != self.request.request
            || pending_capture(context.placement, self.request)? != &self.capture
            || triggers.opponent_target(&self.capture, context.host)? != Some(self.opponent)
        {
            return Err(OpponentBallotError::StaleRequest);
        }
        let index = usize::from(response.option);
        let action = self
            .actions
            .get(index)
            .ok_or(OpponentBallotError::InvalidOption)?;
        let expected = CandidateAction {
            subject: None,
            target: None,
            kind: CHOOSE_OPPONENT,
            aux: action.aux,
            flags: 0,
            cost_ref: 0,
        };
        if !cache.is_current(context.world)
            || view.choice_schema != Some(ChoiceSchema::Option)
            || !view.candidates.is_some_and(|choices| {
                choices.len() == self.actions.len() && choices.get(index) == Some(&expected)
            })
        {
            return Err(OpponentBallotError::StaleProjection);
        }
        Ok(if index == 0 {
            self.opponent
        } else {
            self.capture.origin.actor
        })
    }

    pub fn announcement() -> Announcement {
        Announcement {
            accepted: true,
            targets: TargetBindings::new(),
            payment: None,
        }
    }
}

fn pending_capture(
    placement: OpponentPlacement<'_>,
    request: OpponentRequest,
) -> Result<&CapturedTrigger, OpponentBallotError> {
    if placement.window != Window::PlacingTriggers {
        return Err(OpponentBallotError::WrongWindow);
    }
    let capture = placement
        .pending
        .get(request.index)
        .ok_or(OpponentBallotError::StaleRequest)?;
    if !placement_options(placement.pending, placement.active).any(|index| index == request.index) {
        return Err(OpponentBallotError::StaleRequest);
    }
    if capture.chooser != request.chooser {
        return Err(OpponentBallotError::WrongSeat);
    }
    Ok(capture)
}
