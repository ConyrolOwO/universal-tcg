//! An authenticated set of targets for an ordinary trigger.

use tcg_core::{
    Location, ZoneId, ZoneSpec,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, ObservationCache, entity_visible_to},
};

use super::zone_ballot::deflect::{DeflectFunds, ZoneDeflectError};
use super::{
    Announcement, CapturedTrigger, EntityRef, ExprHost, SeatId, TargetBindings, Triggers,
    target_ballot::{
        TriggerActionKind, TriggerTargetContext, TriggerTargetError, TriggerTargetRequest,
        pending_capture,
    },
};
use std::num::NonZeroU32;

pub struct TriggerTargetGroupResponse<'a> {
    pub request: NonZeroU32,
    pub options: &'a [u16],
}

#[derive(Clone)]
pub(crate) struct TriggerTargetGroup {
    pub(crate) request: TriggerTargetRequest,
    capture: CapturedTrigger,
    bind: u32,
    schema: ChoiceSchema,
    actions: Vec<ActionSpec>,
    waivers: Vec<EntityRef>,
    locations: Option<LocationChoices>,
}

#[derive(Clone)]
struct LocationChoices {
    remaining: std::collections::VecDeque<ZoneId>,
    offered: Vec<EntityRef>,
    selected: Vec<EntityRef>,
    paid_power: u16,
}

impl TriggerTargetGroup {
    pub(crate) fn locked_targets(&self) -> (Option<ZoneId>, &[EntityRef]) {
        let Some(locations) = &self.locations else {
            return (None, &[]);
        };
        let zone = self
            .actions
            .first()
            .and_then(|action| u8::try_from(action.aux).ok());
        (zone.map(ZoneId), &locations.selected)
    }

    pub(crate) fn offer(
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, crate::board_view::BoardView<'_, '_>>,
        request: TriggerTargetRequest,
        mut visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
        funds: &DeflectFunds<'_>,
        locations: impl IntoIterator<Item = ZoneId>,
        after_fee: bool,
    ) -> Result<Option<Self>, ZoneDeflectError> {
        let capture = pending_capture(context.placement, request)?;
        let supported_fee = if after_fee {
            capture.optional && capture.payment_required
        } else {
            !capture.optional && !capture.payment_required
        };
        let offers;
        let (offer, distinct_zones) = if let Some(offered) = capture.scheduled_selection.as_deref()
        {
            (offered, None)
        } else {
            if !capture.has_declaration() || !supported_fee {
                return Ok(None);
            }
            let spec = triggers.declaration(capture)?;
            let [target] = spec.targets.as_slice() else {
                return Ok(None);
            };
            if spec.zone_target.is_some()
                || (after_fee && target.group_constraint.is_some())
                || (target.group_constraint.is_some() && target.distinct_zones.is_none())
                || target.count[0] != 0
                || target.count[1] == 0
            {
                return Ok(None);
            }
            offers = triggers.target_offers(capture, context.host, &TargetBindings::new())?;
            let [offer] = offers.as_slice() else {
                return Ok(None);
            };
            (offer, target.distinct_zones)
        };
        let mut actions = Vec::new();
        let mut waivers = Vec::new();
        for &object in &offer.candidates {
            if !entity_visible_to(context.world, request.chooser, object, &mut visibility) {
                continue;
            }
            let actor = capture.origin.actor;
            let cost = funds.amount(triggers, context.host, actor, object)?;
            if context.host.waives_deflect(object) {
                waivers.push(object);
            }
            actions.push(ActionSpec {
                kind: TriggerActionKind::Target as u16,
                subject: Some(object),
                cost_ref: cost,
                ..ActionSpec::default()
            });
        }
        if waivers.is_empty() || offer.count[1] < 2 {
            actions.retain(|action| {
                action.cost_ref == 0
                    || funds
                        .quote(context.world, capture.origin.actor, action.cost_ref)
                        .is_some()
            });
        }
        if actions.len() < usize::from(offer.count[0]) {
            return Ok(None);
        }
        let max = offer.count[1].min(u16::try_from(actions.len()).unwrap_or(u16::MAX));
        let locations = distinct_zones.map(|_| LocationChoices {
            remaining: locations.into_iter().collect(),
            offered: actions.iter().filter_map(|action| action.subject).collect(),
            selected: Vec::new(),
            paid_power: 0,
        });
        let min = offer.count[0];
        Ok(Some(Self {
            request,
            capture: capture.clone(),
            bind: offer.bind,
            schema: ChoiceSchema::Set { min, max },
            actions,
            waivers,
            locations,
        }))
    }

    pub(crate) fn is_per_location(&self) -> bool {
        self.locations.is_some()
    }

    pub(crate) fn next_location(
        &mut self,
        triggers: &Triggers<'_>,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        funds: &DeflectFunds<'_>,
    ) -> Result<Option<(Announcement, u16)>, ZoneDeflectError> {
        let choices = self
            .locations
            .as_mut()
            .ok_or(TriggerTargetError::Unsupported)?;
        let actor = self.capture.origin.actor;
        self.actions.clear();
        self.schema = ChoiceSchema::Option;
        while let Some(zone) = choices.remaining.pop_front() {
            let waived = choices
                .selected
                .iter()
                .any(|card| self.waivers.contains(card));
            let future_waiver = self.waivers.iter().any(|&card| {
                context
                    .host
                    .entity_zone(card)
                    .is_some_and(|site| choices.remaining.contains(&site))
            });
            let payable = |total| {
                waived
                    || future_waiver
                    || total == 0
                    || funds.quote(context.world, actor, total).is_some()
            };
            for &object in &choices.offered {
                if context.host.entity_zone(object) != Some(zone) {
                    continue;
                }
                let cost = if waived {
                    0
                } else {
                    funds.amount(triggers, context.host, actor, object)?
                };
                if self.waivers.contains(&object)
                    || choices.paid_power.checked_add(cost).is_some_and(payable)
                {
                    self.actions.push(ActionSpec {
                        kind: TriggerActionKind::Target as u16,
                        subject: Some(object),
                        cost_ref: cost,
                        aux: u16::from(zone.0),
                        ..ActionSpec::default()
                    });
                }
            }
            if !self.actions.is_empty() {
                if payable(choices.paid_power) {
                    self.actions.push(ActionSpec {
                        kind: TriggerActionKind::Decline as u16,
                        aux: u16::from(zone.0),
                        ..ActionSpec::default()
                    });
                }
                return Ok(None);
            }
        }
        Ok(Some((
            Announcement {
                accepted: true,
                targets: TargetBindings::from([(self.bind, std::mem::take(&mut choices.selected))]),
                payment: None,
            },
            choices.paid_power,
        )))
    }

    pub(crate) fn bind_location(
        &mut self,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        cache: &ObservationCache,
        chooser: SeatId,
        response: TriggerTargetGroupResponse<'_>,
    ) -> Result<(), TriggerTargetError> {
        let [option] = response.options else {
            return Err(TriggerTargetError::InvalidOption);
        };
        let index = usize::from(*option);
        let candidates = self.checked_projection(context, cache, chooser, response.request)?;
        let action = self
            .actions
            .get(index)
            .ok_or(TriggerTargetError::InvalidOption)?;
        let selected = &candidates[index];
        let subject = selected
            .subject
            .map(|handle| {
                cache
                    .resolve_handle(context.world, handle)
                    .ok_or(TriggerTargetError::StaleProjection)
            })
            .transpose()?;
        if subject != action.subject
            || selected.kind != action.kind
            || selected.cost_ref != action.cost_ref
            || selected.aux != action.aux
            || selected.target.is_some()
            || selected.flags != action.flags
        {
            return Err(TriggerTargetError::StaleProjection);
        }
        if let Some(subject) = subject {
            let choices = self
                .locations
                .as_mut()
                .ok_or(TriggerTargetError::Unsupported)?;
            choices.paid_power = if self.waivers.contains(&subject) {
                0
            } else {
                choices
                    .paid_power
                    .checked_add(action.cost_ref)
                    .ok_or(TriggerTargetError::InvalidOption)?
            };
            choices.selected.push(subject);
        }
        Ok(())
    }

    pub(crate) fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.request.chooser,
            schema: self.schema,
            actions: &self.actions,
        }
    }

    pub(crate) fn bind(
        &self,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        cache: &ObservationCache,
        chooser: SeatId,
        response: TriggerTargetGroupResponse<'_>,
    ) -> Result<(Announcement, u16), TriggerTargetError> {
        let candidates = self.checked_projection(context, cache, chooser, response.request)?;
        let indices: Vec<_> = (0..self.actions.len()).map(|index| index as u16).collect();
        if !self.schema.accepts_selection(&indices, response.options) {
            return Err(TriggerTargetError::InvalidOption);
        }
        let mut cost = 0_u16;
        let targets = response
            .options
            .iter()
            .map(|&index| {
                let index = usize::from(index);
                let choice = candidates[index];
                let expected = self.actions[index];
                let target = choice
                    .subject
                    .and_then(|handle| cache.resolve_handle(context.world, handle))
                    .filter(|&entity| {
                        expected.subject == Some(entity)
                            && choice.kind == expected.kind
                            && choice.target.is_none()
                            && choice.cost_ref == expected.cost_ref
                            && choice.aux == 0
                            && choice.flags == 0
                    })
                    .ok_or(TriggerTargetError::StaleProjection)?;
                cost = cost
                    .checked_add(expected.cost_ref)
                    .ok_or(TriggerTargetError::InvalidOption)?;
                Ok(target)
            })
            .collect::<Result<Vec<_>, TriggerTargetError>>()?;
        if targets.iter().any(|target| self.waivers.contains(target)) {
            cost = 0;
        }
        Ok((
            Announcement {
                accepted: true,
                targets: TargetBindings::from([(self.bind, targets)]),
                payment: None,
            },
            cost,
        ))
    }

    fn checked_projection<'a>(
        &self,
        context: &TriggerTargetContext<'_, impl ExprHost>,
        cache: &'a ObservationCache,
        chooser: SeatId,
        request: NonZeroU32,
    ) -> Result<&'a [tcg_core::observation::CandidateAction], TriggerTargetError> {
        let view = cache.observe_view();
        if chooser != self.request.chooser || view.viewer != chooser {
            return Err(TriggerTargetError::WrongSeat);
        }
        if request != self.request.request
            || pending_capture(context.placement, self.request)? != &self.capture
        {
            return Err(TriggerTargetError::StaleRequest);
        }
        view.candidates
            .filter(|choices| {
                cache.is_current(context.world)
                    && view.choice_schema == Some(self.schema)
                    && choices.len() == self.actions.len()
            })
            .ok_or(TriggerTargetError::StaleProjection)
    }
}
