//! Declare a physical site, then a unit in that site, before publishing the trigger.

use std::num::NonZeroU32;

use tcg_core::{
    EntityRef, Location, SeatId, WorldState, ZoneId, ZoneSpec,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, ObservationCache, entity_visible_to},
};
use tcg_ir::eval::ExprHost;

use crate::setup::{SelectedBattlefield, Zones};

use super::{
    CapturedTrigger, Triggers,
    target_ballot::{
        TriggerPlacementWindow, TriggerTargetError, TriggerTargetRequest, TriggerTargetResponse,
        pending_capture,
    },
};

pub mod deflect;
pub mod return_choice;

#[cfg(test)]
mod tests;

pub const CHOOSE_ZONE: u16 = 0x274;
pub const CHOOSE_LOCAL_TARGET: u16 = 0x275;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeclaredField {
    pub zone: ZoneId,
    pub anchor: EntityRef,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ZoneTargetSelection {
    pub field: DeclaredField,
    pub target: EntityRef,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ZoneTargetStage {
    Zone,
    Unit,
}

pub struct ZoneTriggerContext<'a, H> {
    pub world: &'a WorldState,
    pub host: &'a H,
    pub placement: TriggerPlacementWindow<'a>,
    pub zones: Zones,
    pub fields: &'a [SelectedBattlefield],
}

#[derive(Clone)]
pub struct ZoneTriggerBallot {
    request: TriggerTargetRequest,
    capture: CapturedTrigger,
    field: Option<DeclaredField>,
    actions: Vec<ActionSpec>,
}

pub enum ZoneTriggerAnswer {
    Field(ChosenField),
    Unit(ZoneTargetSelection),
    Unavailable,
}

pub struct ChosenField(Box<ZoneTriggerBallot>);

impl ChosenField {
    pub fn into_unit_ballot(
        mut self,
        request: NonZeroU32,
        rules: &Triggers<'_>,
        context: &ZoneTriggerContext<'_, impl ExprHost>,
        funds: &deflect::DeflectFunds<'_>,
    ) -> Result<ZoneTriggerBallot, deflect::ZoneDeflectError> {
        if request <= self.0.request.request {
            return Err(TriggerTargetError::StaleRequest.into());
        }
        for action in &mut self.0.actions {
            let target = action.subject.ok_or(TriggerTargetError::InvalidOption)?;
            let price = funds.price(rules, context, self.0.capture.origin.actor, target)?;
            action.cost_ref = price.amount;
            action.flags = u16::from(price.payable) * deflect::TARGET_TAX_PAYABLE;
        }
        self.0.request.request = request;
        Ok(*self.0)
    }
}

impl ZoneTriggerBallot {
    pub(crate) const fn selected_field(&self) -> Option<DeclaredField> {
        self.field
    }

    pub fn offer(
        rules: &Triggers<'_>,
        context: &ZoneTriggerContext<'_, impl ExprHost>,
        request: TriggerTargetRequest,
        mut visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<Option<Self>, TriggerTargetError> {
        let capture = pending_capture(context.placement, request)?;
        let spec = rules.declaration(capture)?;
        if spec.zone_target.is_none()
            || spec.optional
            || spec.player_target.is_some()
            || spec.finalization_cost.is_some()
            || spec.usage_limit.is_some()
            || !matches!(spec.targets.as_slice(), [role] if role.count == [1, 1] && role.group_constraint.is_none())
        {
            return Err(TriggerTargetError::Unsupported);
        }

        let mut actions = Vec::new();
        for field in context.fields.iter().copied().map(DeclaredField::from) {
            if field_is_current(context.world, context.zones, context.fields, field)
                && entity_visible_to(
                    context.world,
                    request.chooser,
                    field.anchor,
                    &mut visibility,
                )
                && !unit_actions(
                    rules,
                    context,
                    capture,
                    field,
                    request.chooser,
                    &mut visibility,
                )?
                .is_empty()
            {
                actions.push(action(CHOOSE_ZONE, field, field.anchor));
            }
        }
        Ok((!actions.is_empty()).then(|| Self {
            request,
            capture: capture.clone(),
            field: None,
            actions,
        }))
    }

    pub const fn request(&self) -> TriggerTargetRequest {
        self.request
    }

    pub const fn stage(&self) -> ZoneTargetStage {
        if self.field.is_some() {
            ZoneTargetStage::Unit
        } else {
            ZoneTargetStage::Zone
        }
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.request.chooser,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    pub fn bind(
        &self,
        rules: &Triggers<'_>,
        context: &ZoneTriggerContext<'_, impl ExprHost>,
        observer: &ObservationCache,
        chooser: SeatId,
        response: TriggerTargetResponse,
        mut visibility: impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
    ) -> Result<ZoneTriggerAnswer, TriggerTargetError> {
        if chooser != self.request.chooser || observer.observe_view().viewer != chooser {
            return Err(TriggerTargetError::WrongSeat);
        }
        if response.request != self.request.request
            || pending_capture(context.placement, self.request)? != &self.capture
        {
            return Err(TriggerTargetError::StaleRequest);
        }
        let picked = checked_action(context.world, observer, &self.actions, response.option)?;
        let subject = picked.subject.ok_or(TriggerTargetError::InvalidOption)?;
        if let Some(field) = self.field {
            if !field_is_current(context.world, context.zones, context.fields, field)
                || !unit_actions(
                    rules,
                    context,
                    &self.capture,
                    field,
                    chooser,
                    &mut visibility,
                )?
                .iter()
                .any(|action| action.subject == Some(subject))
            {
                return Err(TriggerTargetError::StaleRequest);
            }
            return Ok(ZoneTriggerAnswer::Unit(ZoneTargetSelection {
                field,
                target: subject,
            }));
        }

        let field = DeclaredField {
            zone: ZoneId(u8::try_from(picked.aux).map_err(|_| TriggerTargetError::InvalidOption)?),
            anchor: subject,
        };
        if !field_is_current(context.world, context.zones, context.fields, field) {
            return Err(TriggerTargetError::StaleRequest);
        }
        let actions = unit_actions(
            rules,
            context,
            &self.capture,
            field,
            chooser,
            &mut visibility,
        )?;
        if actions.is_empty() {
            return Ok(ZoneTriggerAnswer::Unavailable);
        }
        Ok(ZoneTriggerAnswer::Field(ChosenField(Box::new(Self {
            request: self.request,
            capture: self.capture.clone(),
            field: Some(field),
            actions,
        }))))
    }
}

impl From<SelectedBattlefield> for DeclaredField {
    fn from(field: SelectedBattlefield) -> Self {
        Self {
            zone: field.site,
            anchor: field.card,
        }
    }
}

pub(crate) fn field_is_current(
    world: &WorldState,
    zones: Zones,
    fields: &[SelectedBattlefield],
    field: DeclaredField,
) -> bool {
    fields
        .iter()
        .copied()
        .any(|current| DeclaredField::from(current) == field)
        && zones.is_battlefield(world, field.zone)
        && world.resolve_entity(field.anchor).is_some()
        && world
            .locate(field.anchor.entity)
            .is_some_and(|location| location.zone == zones.battlefield_cards)
}

fn unit_actions(
    rules: &Triggers<'_>,
    context: &ZoneTriggerContext<'_, impl ExprHost>,
    capture: &CapturedTrigger,
    field: DeclaredField,
    chooser: SeatId,
    visibility: &mut impl FnMut(SeatId, EntityRef, Location, ZoneSpec) -> Option<bool>,
) -> Result<Vec<ActionSpec>, TriggerTargetError> {
    Ok(rules
        .zone_target_offers(capture, context.host, field)?
        .into_iter()
        .filter(|&entity| entity_visible_to(context.world, chooser, entity, &mut *visibility))
        .map(|entity| action(CHOOSE_LOCAL_TARGET, field, entity))
        .collect())
}

fn action(kind: u16, field: DeclaredField, subject: EntityRef) -> ActionSpec {
    ActionSpec {
        kind,
        aux: u16::from(field.zone.0),
        subject: Some(subject),
        ..Default::default()
    }
}

fn checked_action(
    world: &WorldState,
    observer: &ObservationCache,
    actions: &[ActionSpec],
    option: u16,
) -> Result<ActionSpec, TriggerTargetError> {
    let view = observer.observe_view();
    if !observer.is_current(world) || view.choice_schema != Some(ChoiceSchema::Option) {
        return Err(TriggerTargetError::StaleProjection);
    }
    let index = usize::from(option);
    let expected = *actions
        .get(index)
        .ok_or(TriggerTargetError::InvalidOption)?;
    let selected = view
        .candidates
        .filter(|candidates| candidates.len() == actions.len())
        .and_then(|candidates| candidates.get(index))
        .ok_or(TriggerTargetError::StaleProjection)?;
    if selected.kind != expected.kind
        || selected.aux != expected.aux
        || selected.flags != expected.flags
        || selected.cost_ref != expected.cost_ref
        || selected.target.is_some()
        || selected
            .subject
            .and_then(|handle| observer.resolve_handle(world, handle))
            != expected.subject
        || selected.subject.is_some() != expected.subject.is_some()
    {
        return Err(TriggerTargetError::StaleProjection);
    }
    Ok(expected)
}
