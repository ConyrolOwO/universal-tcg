//! Seat-local target selection and Deflect finalization for captured triggers.

use std::{fmt, num::NonZeroU32};

use tcg_core::{
    EntityRef, Location, SeatId, WorldState, ZoneSpec,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, ObservationCache, entity_visible_to},
};
use tcg_ir::{eval::ExprHost, trigger_spec::TriggerCapture, vm::TargetBindings};

use crate::priority::Window;

use super::{
    Announcement, CapturedTrigger, PreparedTrigger, TriggerError, Triggers, placement_options,
};

#[cfg(test)]
#[path = "target_ballot_tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u16)]
pub enum TriggerActionKind {
    Accept = 0x270,
    Decline,
    Target,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TriggerTargetStage {
    Optional,
    Target,
    Deflect,
}

#[derive(Clone, Copy)]
pub struct TriggerPlacementWindow<'a> {
    pub pending: &'a [CapturedTrigger],
    pub active: SeatId,
    pub window: Window,
}

pub struct TriggerTargetContext<'a, H> {
    pub world: &'a WorldState,
    pub host: &'a H,
    pub placement: TriggerPlacementWindow<'a>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TriggerTargetRequest {
    pub request: NonZeroU32,
    pub index: usize,
    pub chooser: SeatId,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TriggerTargetResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

#[derive(Debug)]
pub enum TriggerTargetError {
    WrongWindow,
    Ineligible,
    WrongSeat,
    StaleRequest,
    StaleProjection,
    InvalidOption,
    Unsupported,
    Rules(TriggerError),
}

impl fmt::Display for TriggerTargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongWindow => f.write_str("trigger placement is unavailable in this window"),
            Self::Ineligible => f.write_str("that trigger is outside the current placement order"),
            Self::WrongSeat => f.write_str("the trigger choice belongs to another seat"),
            Self::StaleRequest => f.write_str("the trigger choice is no longer pending"),
            Self::StaleProjection => f.write_str("the trigger choice projection is stale"),
            Self::InvalidOption => {
                f.write_str("the response is outside the offered trigger choice")
            }
            Self::Unsupported => f.write_str("the trigger requires a different declaration flow"),
            Self::Rules(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for TriggerTargetError {}

impl From<TriggerError> for TriggerTargetError {
    fn from(error: TriggerError) -> Self {
        Self::Rules(error)
    }
}

pub enum TriggerTargetChoice {
    Accepted(AcceptedTriggerTarget),
    NextTarget(NextTriggerTarget),
    Announce(Announcement),
    DeclineDeflect,
    PayDeflect {
        announcement: Announcement,
        amount: u16,
    },
}

pub struct NextTriggerTarget {
    request: TriggerTargetRequest,
    capture: CapturedTrigger,
    role_index: usize,
    bound: TargetBindings,
}

impl NextTriggerTarget {
    /// Continue a multi-target trigger declaration to the next target role.
    pub fn target_ballot(
        self,
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        request: NonZeroU32,
        visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<Option<TriggerTargetBallot>, TriggerTargetError> {
        if request <= self.request.request {
            return Err(TriggerTargetError::StaleRequest);
        }
        validate_capture(context.placement, self.request, &self.capture)?;
        TriggerTargetBallot::target_ballot_for_role(
            triggers,
            context,
            TriggerTargetRequest {
                request,
                ..self.request
            },
            self.capture,
            self.role_index,
            self.bound,
            visibility,
        )
    }
}

pub struct AcceptedTriggerTarget {
    request: TriggerTargetRequest,
    capture: CapturedTrigger,
}

impl AcceptedTriggerTarget {
    /// An accepted optional trigger starts a new private target request.
    /// No legal target leaves the host to remove this capture unannounced.
    pub fn target_ballot(
        self,
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        request: NonZeroU32,
        visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<Option<TriggerTargetBallot>, TriggerTargetError> {
        if request <= self.request.request {
            return Err(TriggerTargetError::StaleRequest);
        }
        validate_capture(context.placement, self.request, &self.capture)?;
        TriggerTargetBallot::target_ballot(
            triggers,
            context,
            TriggerTargetRequest {
                request,
                ..self.request
            },
            self.capture,
            visibility,
        )
    }
}

#[derive(Clone)]
pub struct TriggerTargetBallot {
    request: TriggerTargetRequest,
    capture: CapturedTrigger,
    stage: TriggerTargetStage,
    role_index: usize,
    bound: TargetBindings,
    actions: Vec<ActionSpec>,
    deflect: Option<Box<Announcement>>,
    destinations: Option<(Box<Announcement>, Vec<tcg_core::ZoneId>)>,
    locked_destination: Option<tcg_core::ZoneId>,
}

impl TriggerTargetBallot {
    pub(crate) fn selected_targets(&self) -> impl Iterator<Item = EntityRef> + '_ {
        self.bound
            .values()
            .flatten()
            .copied()
            .chain(
                self.deflect
                    .iter()
                    .chain(
                        self.destinations
                            .iter()
                            .map(|(announcement, _)| announcement),
                    )
                    .flat_map(|declaration| declaration.targets.values().flatten().copied()),
            )
    }

    pub(crate) fn offer_paid(
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        request: TriggerTargetRequest,
        visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<Option<Self>, TriggerTargetError> {
        let capture = pending_capture(context.placement, request)?.clone();
        if !capture.payment_required || !capture.optional {
            return Err(TriggerTargetError::Unsupported);
        }
        Self::target_ballot(triggers, context, request, capture, visibility)
    }

    /// A captured route's optional Move ability can choose a target or decline in one request.
    /// Other optional triggers first ask whether to announce.
    pub fn offer(
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        request: TriggerTargetRequest,
        mut visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<Option<Self>, TriggerTargetError> {
        let capture = pending_capture(context.placement, request)?.clone();
        let (combined_move, announce_before_targets) = if !capture.has_declaration() {
            if !capture.optional || capture.payment_required {
                return Err(TriggerTargetError::Unsupported);
            }
            (false, true)
        } else {
            let spec = triggers.declaration(&capture)?;
            if spec.finalization_cost.is_some()
                || spec.zone_target.is_some()
                || spec.player_target.is_some()
            {
                return Err(TriggerTargetError::Unsupported);
            }
            match spec.targets.as_slice() {
                [] if capture.optional => (false, true),
                [target] if target.count == [1, 1] => {
                    let moves = spec.event.event.name == "move";
                    (
                        moves && spec.capture == TriggerCapture::EventRoute,
                        moves && spec.capture == TriggerCapture::EventDestination,
                    )
                }
                targets if !targets.is_empty() && targets.iter().all(|t| t.count == [1, 1]) => {
                    (false, false)
                }
                _ => return Err(TriggerTargetError::Unsupported),
            }
        };
        if capture.optional {
            if !announce_before_targets {
                let Some(mut ballot) = Self::target_ballot(
                    triggers,
                    context,
                    request,
                    capture.clone(),
                    &mut visibility,
                )?
                else {
                    return Ok(None);
                };
                if combined_move {
                    ballot
                        .actions
                        .push(action(TriggerActionKind::Decline, None));
                    return Ok(Some(ballot));
                }
            }
            return Ok(Some(Self {
                request,
                capture,
                stage: TriggerTargetStage::Optional,
                role_index: 0,
                bound: TargetBindings::new(),
                actions: [TriggerActionKind::Accept, TriggerActionKind::Decline]
                    .into_iter()
                    .map(|kind| action(kind, None))
                    .collect(),
                deflect: None,
                destinations: None,
                locked_destination: None,
            }));
        }
        Self::target_ballot(triggers, context, request, capture, visibility)
    }

    pub const fn request(&self) -> TriggerTargetRequest {
        self.request
    }

    pub const fn stage(&self) -> TriggerTargetStage {
        self.stage
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.request.chooser,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    pub(crate) fn with_destinations(
        &self,
        request: NonZeroU32,
        announcement: Announcement,
        choices: Vec<(EntityRef, tcg_core::ZoneId)>,
    ) -> Self {
        let (actions, zones) = choices
            .into_iter()
            .map(|(anchor, zone)| (action(TriggerActionKind::Target, Some(anchor)), zone))
            .unzip();
        Self {
            request: TriggerTargetRequest {
                request,
                ..self.request
            },
            actions,
            destinations: Some((Box::new(announcement), zones)),
            ..self.clone()
        }
    }

    pub(crate) fn destination(&self, index: u16) -> Option<tcg_core::ZoneId> {
        self.locked_destination.or_else(|| {
            self.destinations
                .as_ref()?
                .1
                .get(usize::from(index))
                .copied()
        })
    }

    pub(crate) fn deflect(
        request: TriggerTargetRequest,
        capture: CapturedTrigger,
        announcement: Announcement,
        amount: u16,
        destination: Option<tcg_core::ZoneId>,
    ) -> Self {
        use crate::triggers::zone_ballot::deflect::{DECLINE_LOCAL_DEFLECT, PAY_LOCAL_DEFLECT};

        Self {
            request,
            capture,
            stage: TriggerTargetStage::Deflect,
            role_index: 0,
            bound: TargetBindings::new(),
            actions: [PAY_LOCAL_DEFLECT, DECLINE_LOCAL_DEFLECT]
                .map(|kind| ActionSpec {
                    kind,
                    cost_ref: amount,
                    ..ActionSpec::default()
                })
                .to_vec(),
            deflect: Some(Box::new(announcement)),
            destinations: None,
            locked_destination: destination,
        }
    }

    pub fn bind(
        &self,
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        cache: &ObservationCache,
        chooser: SeatId,
        response: TriggerTargetResponse,
    ) -> Result<TriggerTargetChoice, TriggerTargetError> {
        self.bind_prepared(triggers, context, cache, chooser, response)
            .map(|(choice, _)| choice)
    }

    pub(crate) fn bind_prepared(
        &self,
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        cache: &ObservationCache,
        chooser: SeatId,
        response: TriggerTargetResponse,
    ) -> Result<(TriggerTargetChoice, Option<PreparedTrigger>), TriggerTargetError> {
        let view = cache.observe_view();
        if chooser != self.request.chooser || view.viewer != chooser {
            return Err(TriggerTargetError::WrongSeat);
        }
        if response.request != self.request.request {
            return Err(TriggerTargetError::StaleRequest);
        }
        validate_capture(context.placement, self.request, &self.capture)?;
        if !cache.is_current(context.world) {
            return Err(TriggerTargetError::StaleProjection);
        }
        let index = usize::from(response.option);
        let expected = self
            .actions
            .get(index)
            .ok_or(TriggerTargetError::InvalidOption)?;
        let selected = view
            .candidates
            .filter(|choices| {
                choices.len() == self.actions.len()
                    && view.choice_schema == Some(ChoiceSchema::Option)
            })
            .and_then(|choices| choices.get(index))
            .filter(|selected| {
                selected.kind == expected.kind
                    && selected.target.is_none()
                    && selected.aux == 0
                    && selected.flags == 0
                    && selected.cost_ref == expected.cost_ref
            })
            .ok_or(TriggerTargetError::StaleProjection)?;
        if let Some(announcement) = &self.deflect {
            if selected.subject.is_some() {
                return Err(TriggerTargetError::StaleProjection);
            }
            return if index == 0 {
                Ok((
                    TriggerTargetChoice::PayDeflect {
                        announcement: (**announcement).clone(),
                        amount: expected.cost_ref,
                    },
                    None,
                ))
            } else {
                Ok((TriggerTargetChoice::DeclineDeflect, None))
            };
        }
        match (selected.subject, expected.subject) {
            (Some(handle), Some(target))
                if cache.projected_handle(context.world, target) == Some(handle) =>
            {
                if let Some((announcement, _)) = &self.destinations {
                    return Ok((TriggerTargetChoice::Announce((**announcement).clone()), None));
                }
                let spec = triggers.declaration(&self.capture)?;
                let role = spec
                    .targets
                    .get(self.role_index)
                    .ok_or(TriggerTargetError::StaleRequest)?;
                let mut targets = self.bound.clone();
                targets.insert(role.bind.index, vec![target]);
                if self.role_index + 1 < spec.targets.len() {
                    let offered =
                        triggers.target_offers(&self.capture, context.host, &self.bound)?;
                    if !offered.get(self.role_index).is_some_and(|offer| {
                        offer.bind == role.bind.index && offer.candidates.contains(&target)
                    }) {
                        return Err(TriggerTargetError::StaleRequest);
                    }
                    return Ok((
                        TriggerTargetChoice::NextTarget(NextTriggerTarget {
                            request: self.request,
                            capture: self.capture.clone(),
                            role_index: self.role_index + 1,
                            bound: targets,
                        }),
                        None,
                    ));
                }
                let announcement = Announcement {
                    accepted: true,
                    targets,
                    payment: None,
                };
                let prepared = if self.capture.payment_required {
                    let offered =
                        triggers.target_offers(&self.capture, context.host, &self.bound)?;
                    if !offered.get(self.role_index).is_some_and(|offer| {
                        offer.bind == role.bind.index && offer.candidates.contains(&target)
                    }) {
                        return Err(TriggerTargetError::StaleRequest);
                    }
                    None
                } else {
                    triggers.prepare(self.capture.clone(), context.host, announcement.clone())?
                };
                Ok((TriggerTargetChoice::Announce(announcement), prepared))
            }
            (None, None) if expected.kind == TriggerActionKind::Accept as u16 => {
                if !self.capture.has_declaration()
                    || triggers.declaration(&self.capture)?.targets.is_empty()
                {
                    let announcement = Announcement {
                        accepted: true,
                        targets: TargetBindings::new(),
                        payment: None,
                    };
                    let prepared = triggers.prepare(
                        self.capture.clone(),
                        context.host,
                        announcement.clone(),
                    )?;
                    return Ok((TriggerTargetChoice::Announce(announcement), prepared));
                }
                Ok((
                    TriggerTargetChoice::Accepted(AcceptedTriggerTarget {
                        request: self.request,
                        capture: self.capture.clone(),
                    }),
                    None,
                ))
            }
            (None, None) if expected.kind == TriggerActionKind::Decline as u16 => {
                let announcement = Announcement {
                    accepted: false,
                    targets: TargetBindings::new(),
                    payment: None,
                };
                let prepared =
                    triggers.prepare(self.capture.clone(), context.host, announcement.clone())?;
                Ok((TriggerTargetChoice::Announce(announcement), prepared))
            }
            _ => Err(TriggerTargetError::StaleProjection),
        }
    }

    fn target_ballot(
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        request: TriggerTargetRequest,
        capture: CapturedTrigger,
        visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<Option<Self>, TriggerTargetError> {
        Self::target_ballot_for_role(
            triggers,
            context,
            request,
            capture,
            0,
            TargetBindings::new(),
            visibility,
        )
    }

    fn has_completion(
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        chooser: SeatId,
        capture: &CapturedTrigger,
        role_index: usize,
        bound: &TargetBindings,
        visibility: &mut impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<bool, TriggerTargetError> {
        let offers = triggers.target_offers(capture, context.host, bound)?;
        let Some(offer) = offers.get(role_index) else {
            return Ok(true);
        };
        for &candidate in &offer.candidates {
            if !entity_visible_to(context.world, chooser, candidate, &mut *visibility) {
                continue;
            }
            let mut next = bound.clone();
            next.insert(offer.bind, vec![candidate]);
            if role_index + 1 < offers.len() {
                if Self::has_completion(
                    triggers,
                    context,
                    chooser,
                    capture,
                    role_index + 1,
                    &next,
                    visibility,
                )? {
                    return Ok(true);
                }
            } else if offer.group_constraint.is_some() {
                let announcement = Announcement {
                    accepted: true,
                    targets: next,
                    payment: None,
                };
                match triggers.prepare(capture.clone(), context.host, announcement) {
                    Err(TriggerError::InvalidTargets) => continue,
                    result => {
                        result?;
                        return Ok(true);
                    }
                }
            } else {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn target_ballot_for_role(
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        request: TriggerTargetRequest,
        capture: CapturedTrigger,
        role_index: usize,
        bound: TargetBindings,
        mut visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<Option<Self>, TriggerTargetError> {
        let offers = triggers.target_offers(&capture, context.host, &bound)?;
        if offers.is_empty()
            || role_index >= offers.len()
            || !offers.iter().all(|offer| offer.count == [1, 1])
        {
            return Err(TriggerTargetError::Unsupported);
        }
        let offer = &offers[role_index];
        let mut actions = Vec::new();
        for &target in &offer.candidates {
            if !entity_visible_to(context.world, request.chooser, target, &mut visibility) {
                continue;
            }
            if role_index + 1 < offers.len() {
                let mut next = bound.clone();
                next.insert(offer.bind, vec![target]);
                if !Self::has_completion(
                    triggers,
                    context,
                    request.chooser,
                    &capture,
                    role_index + 1,
                    &next,
                    &mut visibility,
                )? {
                    continue;
                }
            } else if offer.group_constraint.is_some() {
                // Individual legal targets can still fail an archived group predicate.
                let mut next = bound.clone();
                next.insert(offer.bind, vec![target]);
                let announcement = Announcement {
                    accepted: true,
                    targets: next,
                    payment: None,
                };
                match triggers.prepare(capture.clone(), context.host, announcement) {
                    Err(TriggerError::InvalidTargets) => continue,
                    result => {
                        result?;
                    }
                }
            }
            actions.push(action(TriggerActionKind::Target, Some(target)));
        }
        Ok((!actions.is_empty()).then_some(Self {
            request,
            capture,
            stage: TriggerTargetStage::Target,
            role_index,
            bound,
            actions,
            deflect: None,
            destinations: None,
            locked_destination: None,
        }))
    }
}

fn action(kind: TriggerActionKind, subject: Option<EntityRef>) -> ActionSpec {
    ActionSpec {
        kind: kind as u16,
        subject,
        ..ActionSpec::default()
    }
}

pub(super) fn pending_capture(
    placement: TriggerPlacementWindow<'_>,
    request: TriggerTargetRequest,
) -> Result<&CapturedTrigger, TriggerTargetError> {
    if placement.window != Window::PlacingTriggers {
        return Err(TriggerTargetError::WrongWindow);
    }
    let capture = placement
        .pending
        .get(request.index)
        .ok_or(TriggerTargetError::StaleRequest)?;
    if !placement_options(placement.pending, placement.active).any(|index| index == request.index) {
        return Err(TriggerTargetError::Ineligible);
    }
    if capture.chooser != request.chooser {
        return Err(TriggerTargetError::WrongSeat);
    }
    Ok(capture)
}

fn validate_capture(
    placement: TriggerPlacementWindow<'_>,
    request: TriggerTargetRequest,
    capture: &CapturedTrigger,
) -> Result<(), TriggerTargetError> {
    if pending_capture(placement, request)? != capture {
        return Err(TriggerTargetError::StaleRequest);
    }
    Ok(())
}
