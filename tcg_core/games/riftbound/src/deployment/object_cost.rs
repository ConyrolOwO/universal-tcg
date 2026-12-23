//! Object payments for a declared deployment.

use std::num::NonZeroU32;

use tcg_core::{
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, ObservationCache, entity_visible_to},
    play::{PaymentFact, TriggerPaymentRequest},
};
use tcg_ir::{
    play_spec::{ObjectCostActionRef, TextRef},
    vm::VmValue,
};

use super::*;
use crate::battlefield_effects::{BoardEffectReceipt, DeathReceipt, DepartureKind};

pub const DEPLOYMENT_OBJECT_COST_ACTION: u16 = 0x238;
const DESTROY_COST: u16 = 0x22a;
const SKIP_DESTROY_COST: u16 = 0x22b;
const RETURN_COST: u16 = 0x22c;
const DISCARD_COST: u16 = 0x22d;

#[derive(Clone)]
pub(super) enum ObjectElection {
    Discover,
    Skip,
    Pay(EntityRef, Vec<EntityRef>),
}

impl ObjectElection {
    fn accepts(&self, target: Option<EntityRef>) -> bool {
        match self {
            Self::Discover => true,
            Self::Skip => target.is_none(),
            Self::Pay(entity, _) => target == Some(*entity),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoardObjectAction {
    Destroy {
        component: Option<u32>,
    },
    Discard {
        component: u32,
        trash: ZoneId,
    },
    ReturnToHand {
        destination: ZoneId,
        component: Option<u32>,
        energy: u32,
    },
    Exhaust {
        component: u32,
    },
    RemoveCounter {
        component: u32,
    },
    Exchange {
        component: u32,
        resource: ResourceId,
        amount: u32,
    },
}

impl BoardObjectAction {
    const fn code(self) -> u16 {
        match self {
            Self::Destroy { .. } => DESTROY_COST,
            Self::ReturnToHand { .. } => RETURN_COST,
            Self::Exhaust { .. } => 0x229,
            Self::RemoveCounter { .. } => 0x22e,
            Self::Exchange { .. } => 0x22f,
            Self::Discard { .. } => DISCARD_COST,
        }
    }
}

pub(super) struct ObjectCost<'a> {
    bind: Option<TextRef<'a>>,
    targets: Vec<(EntityRef, BoardObjectAction)>,
    election: ObjectElection,
}

impl ObjectCost<'_> {
    pub(super) const fn is_optional(&self) -> bool {
        self.bind.is_some()
    }
}

impl<'a> ObjectCost<'a> {
    pub(super) fn exchange(
        spec: &PlaySpecRef<'a>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        election: ObjectElection,
    ) -> Result<Self, DeploymentError> {
        let unsupported = || DeploymentError::Unsupported(spec.card);
        let [fee] = spec.repeat_costs.as_slice() else {
            return Err(unsupported());
        };
        let [stage] = fee.cost.stages.as_slice() else {
            return Err(unsupported());
        };
        let [
            PaymentRef::Resource {
                payer: None,
                resource,
                amount,
            },
        ] = stage.payments.as_slice()
        else {
            return Err(unsupported());
        };
        if resource.name != "experience"
            || fee.max_repetitions != 1
            || fee.condition.is_some()
            || fee.extra_resolutions != 0
            || fee.extra_mode_selections != 0
        {
            return Err(unsupported());
        }
        let amount = u32::try_from(eval.int(amount.index).map_err(VmError::from)?)
            .map_err(|_| unsupported())?;
        let resource = ResourceId(u8::try_from(resource.id).map_err(|_| unsupported())?);
        // Use the same price ballot for an optional resource exchange. The
        // component receipt records a resource spend only, never a target.
        Ok(Self {
            bind: Some(fee.id),
            targets: vec![(
                eval.source,
                BoardObjectAction::Exchange {
                    component: fee.id.index,
                    resource,
                    amount,
                },
            )],
            election,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct ObjectOption {
    target: Option<(EntityRef, BoardObjectAction)>,
    minimum: Option<u16>,
    energy: u32,
    power: u32,
    show_price: bool,
}

type QuotedPrice = (BoxCost, CostBundle, bool);
pub(super) type ObjectPrice = (BoxCost, CostBundle, bool, Option<Vec<ObjectOption>>);

#[derive(Clone, Copy)]
pub struct DeploymentObjectResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

#[derive(Clone)]
pub struct DeploymentObjectBallot {
    schema: ChoiceSchema,
    acceleration: Option<DeploymentAcceleration>,
    instructed: Option<StagedRoute>,
    request: NonZeroU32,
    choice: DeploymentChoice,
    window: Window,
    definition: CardDefId,
    actions: Vec<ActionSpec>,
}

impl DeploymentObjectBallot {
    pub const fn request(&self) -> NonZeroU32 {
        self.request
    }

    pub const fn choice(&self) -> DeploymentChoice {
        self.choice
    }

    pub const fn window(&self) -> Window {
        self.window
    }

    pub fn projection(&self) -> Ballot<'_> {
        Ballot {
            active: self.choice.actor,
            schema: self.schema,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: DeploymentObjectResponse,
    ) -> Result<Option<EntityRef>, DeploymentError> {
        let view = cache.observe_view();
        if view.viewer != self.choice.actor
            || response.request != self.request
            || !cache.is_current(world)
        {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        let index = usize::from(response.option);
        let expected = self
            .actions
            .get(index)
            .ok_or(DeploymentError::InvalidObjectPayment)?;
        let visible = view
            .candidates
            .filter(|choices| {
                choices.len() == self.actions.len() && view.choice_schema == Some(self.schema)
            })
            .and_then(|choices| choices.get(index))
            .filter(|choice| {
                choice.kind == expected.kind
                    && choice.aux == expected.aux
                    && choice.target.is_none()
                    && choice.flags == expected.flags
                    && choice.cost_ref == expected.cost_ref
            })
            .ok_or(DeploymentError::InvalidObjectPayment)?;
        match (expected.subject, visible.subject) {
            (None, None) => Ok(None),
            (Some(object), Some(handle)) if cache.resolve_handle(world, handle) == Some(object) => {
                Ok(Some(object))
            }
            _ => Err(DeploymentError::InvalidObjectPayment),
        }
    }
}

#[derive(Clone)]
pub struct PreparedDeploymentObject {
    acceleration: Option<DeploymentAcceleration>,
    additional: Vec<EntityRef>,
    instructed: Option<StagedRoute>,
    choice: DeploymentChoice,
    window: Window,
    definition: CardDefId,
    target: EntityRef,
    action: BoardObjectAction,
}

impl PreparedDeploymentObject {
    pub const fn choice(&self) -> DeploymentChoice {
        self.choice
    }

    pub const fn target(&self) -> EntityRef {
        self.target
    }

    pub(crate) fn donors(&self) -> Option<Vec<EntityRef>> {
        matches!(self.action, BoardObjectAction::RemoveCounter { .. }).then(|| {
            std::iter::once(self.target)
                .chain(self.additional.iter().copied())
                .collect()
        })
    }

    pub(crate) const fn exhausts(&self) -> bool {
        matches!(self.action, BoardObjectAction::Exhaust { .. })
    }

    pub(crate) const fn destroys(&self) -> bool {
        matches!(self.action, BoardObjectAction::Destroy { .. })
    }

    pub(crate) const fn move_destination(&self) -> Option<ZoneId> {
        match self.action {
            BoardObjectAction::ReturnToHand { destination, .. } => Some(destination),
            BoardObjectAction::Discard { trash, .. } => Some(trash),
            _ => None,
        }
    }
}

/// The resource price has been paid. The deployment destination remains the
/// one verified before the selected object is used to pay the additional cost.
#[derive(Clone)]
pub struct PendingDeploymentDestroy {
    prepared: PreparedDeploymentObject,
    plan: DeploymentPlan,
    receipt: PaymentReceipt,
}

impl PendingDeploymentDestroy {
    pub const fn choice(&self) -> DeploymentChoice {
        self.prepared.choice
    }

    pub const fn target(&self) -> EntityRef {
        self.prepared.target
    }

    pub(crate) fn targets(&self) -> Vec<EntityRef> {
        std::iter::once(self.prepared.target)
            .chain(self.prepared.additional.iter().copied())
            .collect()
    }
}

pub(super) struct PaidObject {
    additional: Vec<EntityRef>,
    target: EntityRef,
    action: BoardObjectAction,
    receipt: PaymentReceipt,
}

impl PaidObject {
    pub(super) fn returned_energy(&self) -> Option<i32> {
        match self.action {
            BoardObjectAction::ReturnToHand { energy, .. } => i32::try_from(energy).ok(),
            _ => None,
        }
    }

    pub(super) fn into_receipt(self) -> (Option<EntityRef>, PaymentReceipt) {
        let mut receipt = self.receipt;
        let fact = PaymentFact::Objects {
            action: self.action.code(),
            selected: std::iter::once(self.target)
                .chain(self.additional)
                .collect(),
        };
        let fact = match self.action {
            BoardObjectAction::Destroy {
                component: Some(id),
            }
            | BoardObjectAction::ReturnToHand {
                component: Some(id),
                ..
            }
            | BoardObjectAction::Exhaust { component: id }
            | BoardObjectAction::RemoveCounter { component: id }
            | BoardObjectAction::Discard { component: id, .. } => PaymentFact::Component {
                id,
                receipt: PaymentReceipt {
                    stages: vec![vec![fact]],
                },
            },
            BoardObjectAction::Exchange { .. } => return (None, receipt),
            _ => fact,
        };
        receipt.stages.push(vec![fact]);
        (Some(self.target), receipt)
    }
}

impl Deployments<'_> {
    pub fn object_payment<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        request: NonZeroU32,
    ) -> Result<Option<DeploymentObjectBallot>, DeploymentError> {
        self.selected_object_payment(context, priority, choice, request, None)
    }

    pub(crate) fn selected_object_payment<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        request: NonZeroU32,
        acceleration: Option<DeploymentAcceleration>,
    ) -> Result<Option<DeploymentObjectBallot>, DeploymentError> {
        let plan = self.prepare_scoped(
            context,
            priority,
            choice,
            false,
            ScopedQuote::selected(false, acceleration),
        )?;
        let mut ballot = self.object_ballot(plan, priority.window(), choice, request)?;
        if let Some(ballot) = &mut ballot {
            ballot.acceleration = acceleration;
        }
        Ok(ballot)
    }

    pub(super) fn object_ballot(
        &self,
        plan: DeploymentPlan,
        window: Window,
        choice: DeploymentChoice,
        request: NonZeroU32,
    ) -> Result<Option<DeploymentObjectBallot>, DeploymentError> {
        let Some(candidates) = plan.object_cost else {
            return Ok(None);
        };
        let mut actions = Vec::with_capacity(candidates.len());
        let schema =
            candidates
                .first()
                .and_then(|c| c.minimum)
                .map_or(ChoiceSchema::Option, |min| ChoiceSchema::Set {
                    min,
                    max: candidates.len() as u16,
                });
        for option in candidates {
            let mut action = ActionSpec {
                kind: DEPLOYMENT_OBJECT_COST_ACTION,
                subject: option.target.map(|(target, _)| target),
                aux: option
                    .target
                    .map_or(SKIP_DESTROY_COST, |(_, action)| action.code()),
                ..ActionSpec::default()
            };
            if option.show_price {
                action.flags = u16::try_from(option.energy)
                    .map_err(|_| DeploymentError::InvalidObjectPayment)?;
                action.cost_ref = u16::try_from(option.power)
                    .map_err(|_| DeploymentError::InvalidObjectPayment)?;
            }
            actions.push(action);
        }
        Ok(Some(DeploymentObjectBallot {
            schema,
            acceleration: None,
            instructed: plan.instructed,
            request,
            choice,
            window,
            definition: plan.definition,
            actions,
        }))
    }

    pub fn declare_deployment_object<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        ballot: &DeploymentObjectBallot,
        cache: &ObservationCache,
        response: DeploymentObjectResponse,
    ) -> Result<PreparedDeploymentObject, DeploymentError> {
        self.select_deployment_object(context, priority, ballot, cache, response)?
            .ok_or(DeploymentError::InvalidObjectPayment)
    }

    pub(crate) fn select_deployment_object<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        ballot: &DeploymentObjectBallot,
        cache: &ObservationCache,
        response: DeploymentObjectResponse,
    ) -> Result<Option<PreparedDeploymentObject>, DeploymentError> {
        self.select_payment_group(
            context,
            priority,
            ballot,
            cache,
            response.request,
            &[response.option],
        )
    }

    pub(crate) fn select_payment_group<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        ballot: &DeploymentObjectBallot,
        cache: &ObservationCache,
        request: NonZeroU32,
        options: &[u16],
    ) -> Result<Option<PreparedDeploymentObject>, DeploymentError> {
        if priority.window() != ballot.window
            || request != ballot.request
            || !cache.is_current(context.world)
            || cache.observe_view().viewer != ballot.choice.actor
            || !ballot.schema.accepts_selection(
                &(0..ballot.actions.len() as u16).collect::<Vec<_>>(),
                options,
            )
        {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        let mut targets = Vec::new();
        for &option in options {
            if let Some(object) = ballot.bind(
                context.world,
                cache,
                DeploymentObjectResponse { request, option },
            )? {
                targets.push(object);
            }
        }
        let Some((&target, additional)) = targets.split_first() else {
            return Ok(None);
        };
        let plan = self.prepare_object(
            context,
            priority,
            ballot.choice,
            false,
            ballot.instructed.map_or(
                ScopedQuote::selected(false, ballot.acceleration),
                StagedRoute::quote,
            ),
            ObjectElection::Pay(target, additional.to_vec()),
        )?;
        let action = require_object(&plan, ballot.definition, target)?;
        Ok(Some(PreparedDeploymentObject {
            acceleration: ballot.acceleration,
            additional: additional.to_vec(),
            instructed: ballot.instructed,
            choice: ballot.choice,
            window: ballot.window,
            definition: ballot.definition,
            target,
            action,
        }))
    }

    pub(crate) fn announce_skipped_deployment_object<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        ballot: &DeploymentObjectBallot,
    ) -> Result<ChainId, DeploymentError> {
        let choice = ballot.choice;
        let plan = self.prepare_object(
            context,
            priority,
            choice,
            false,
            ballot.instructed.map_or(
                ScopedQuote::selected(false, ballot.acceleration),
                StagedRoute::quote,
            ),
            ObjectElection::Skip,
        )?;
        self.commit(context, priority, choice, plan, None)
    }

    /// Spend the resource price once before applying the selected object payment.
    pub fn commit_deployment_object<T>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        prepared: PreparedDeploymentObject,
    ) -> Result<PendingDeploymentDestroy, DeploymentError> {
        if priority.window() != prepared.window {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        let plan = self.prepare_object(
            context,
            priority,
            prepared.choice,
            false,
            prepared.instructed.map_or(
                ScopedQuote::selected(false, prepared.acceleration),
                StagedRoute::quote,
            ),
            ObjectElection::Pay(prepared.target, prepared.additional.clone()),
        )?;
        if require_object(&plan, prepared.definition, prepared.target)? != prepared.action {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        let payment = DeploymentPayment {
            runes: context.runes,
            timing: plan.request.grant.timing,
        };
        let receipt = play::pay_trigger_payment(
            context.world,
            context.pools,
            &payment,
            &TriggerPaymentRequest {
                actor: prepared.choice.actor,
                source: prepared.choice.source,
                targets: &[],
                costs: &plan.request.costs,
            },
        )?;
        Ok(PendingDeploymentDestroy {
            prepared,
            plan,
            receipt,
        })
    }

    /// The original site was valid when payment committed. Destruction may
    /// remove its last friendly Unit without reopening placement or payment.
    pub fn complete_deployment_destroy<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        pending: &PendingDeploymentDestroy,
        deaths: &DeathReceipt,
    ) -> Result<ChainId, DeploymentError> {
        let prepared = &pending.prepared;
        let choice = prepared.choice;
        let target = prepared.target;
        if !matches!(prepared.action, BoardObjectAction::Destroy { .. }) {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        let expected = std::iter::once(target)
            .chain(prepared.additional.iter().copied())
            .collect::<Vec<_>>();
        let completed = deaths.original.departures.len() + deaths.replacements.len()
            == expected.len()
            && expected.iter().all(|&victim| {
                deaths.original.departures.iter().any(|exit| {
                    exit.draft.cause == DepartureKind::Destroy
                        && exit.draft.actor == choice.actor
                        && exit.draft.before.lki.entity == victim
                        && exit.draft.before.controller() == choice.actor
                }) || deaths.replacements.iter().any(|replaced| {
                    replaced.choice.target == victim && replaced.before.controller() == choice.actor
                })
            });
        if !completed {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        self.complete_deployment_object(context, priority, pending)
    }

    pub(crate) fn complete_deployment_move<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        pending: &PendingDeploymentDestroy,
        returned: Option<BoardEffectReceipt>,
    ) -> Result<ChainId, DeploymentError> {
        let prepared = &pending.prepared;
        match (prepared.action, returned) {
            (BoardObjectAction::Discard { trash, .. }, None)
                if context.world.resolve_entity(prepared.target).is_none()
                    && context
                        .world
                        .locate(prepared.target.entity)
                        .is_some_and(|at| at.zone == trash) => {}
            (BoardObjectAction::Exhaust { .. }, None)
                if context
                    .world
                    .resolve_entity(prepared.target)
                    .is_some_and(|v| v.orientation == EXHAUSTED) => {}
            (
                BoardObjectAction::RemoveCounter { .. } | BoardObjectAction::Exchange { .. },
                None,
            ) => {}
            (BoardObjectAction::ReturnToHand { destination, .. }, Some(receipt))
                if matches!(receipt.departures.as_slice(), [exit]
                    if exit.draft.cause == DepartureKind::Return
                    && exit.draft.actor == prepared.choice.actor
                    && exit.draft.before.lki.entity == prepared.target
                    && exit.draft.destination == destination) => {}
            _ => return Err(DeploymentError::InvalidObjectPayment),
        }
        self.complete_deployment_object(context, priority, pending)
    }

    fn complete_deployment_object<T: From<AnnouncedDeployment>>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &mut Priority<T>,
        pending: &PendingDeploymentDestroy,
    ) -> Result<ChainId, DeploymentError> {
        let prepared = &pending.prepared;
        let choice = prepared.choice;
        let source = context
            .world
            .resolve_entity(choice.source)
            .ok_or(DeploymentError::InvalidSource)?;
        if priority.window() != prepared.window
            || source.definition != prepared.definition
            || prepared.instructed.is_none() && source.owner != choice.actor
            || source.controller != choice.actor
            || context
                .world
                .locate(choice.source.entity)
                .is_none_or(|place| place.zone != pending.plan.origin)
        {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        if prepared.instructed.is_none() {
            priority.check_announcement(choice.actor, pending.plan.timing)?;
        }
        self.commit(
            context,
            priority,
            choice,
            pending.plan.clone(),
            Some(PaidObject {
                additional: prepared.additional.clone(),
                target: prepared.target,
                action: prepared.action,
                receipt: pending.receipt.clone(),
            }),
        )
    }

    pub(super) fn object_cost_options<'a>(
        &self,
        world: &WorldState,
        spec: &PlaySpecRef<'a>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        election: ObjectElection,
    ) -> Result<ObjectCost<'a>, DeploymentError> {
        let unsupported = || DeploymentError::Unsupported(spec.card);
        let cost = spec.additional_cost.as_ref().ok_or_else(unsupported)?;
        let [stage] = &cost.stages[..] else {
            return Err(unsupported());
        };
        let [
            PaymentRef::Object {
                action,
                candidates,
                count,
                bind,
            },
        ] = &stage.payments[..]
        else {
            return Err(unsupported());
        };
        if !matches!((count, bind), ([1, 1], None) | ([0, 1], Some(_)))
            && !matches!(
                (action, count, bind),
                (
                    ObjectCostActionRef::RemoveCounter { .. } | ObjectCostActionRef::Destroy,
                    [0, u16::MAX],
                    Some(_)
                )
            )
        {
            return Err(unsupported());
        }
        if !matches!(
            action,
            ObjectCostActionRef::Destroy
                | ObjectCostActionRef::Move { .. }
                | ObjectCostActionRef::Exhaust
                | ObjectCostActionRef::RemoveCounter { .. }
                | ObjectCostActionRef::Discard
        ) {
            return Err(unsupported());
        }
        let board = (0..world.seat_count())
            .filter_map(SeatId::new)
            .filter_map(|seat| self.zones.owned(seat, SeatZone::Base))
            .chain(self.zones.active_battlefields(world));
        let mut result = Vec::new();
        let discard = matches!(action, ObjectCostActionRef::Discard);
        let hand = self
            .zones
            .owned(eval.actor, SeatZone::Hand)
            .filter(|_| discard);
        let exhaust = matches!(action, ObjectCostActionRef::Exhaust);
        let legend = self
            .zones
            .owned(eval.actor, SeatZone::Legend)
            .filter(|_| exhaust);
        for zone in board
            .filter(|_| !discard && !exhaust)
            .chain(hand)
            .chain(legend)
        {
            let members = world.members(zone).ok_or(WorldError::NoZone(zone))?;
            for &id in members {
                let target = world.bind_entity(id).ok_or(WorldError::NoEntity(id))?;
                if target != eval.source
                    && entity_visible_to(world, eval.actor, target, |_, _, _, _| None)
                    && eval
                        .filter(candidates.index, target)
                        .map_err(VmError::from)?
                {
                    let action = match action {
                        ObjectCostActionRef::Exhaust => BoardObjectAction::Exhaust {
                            component: bind.ok_or_else(unsupported)?.index,
                        },
                        ObjectCostActionRef::RemoveCounter { counter, amount }
                            if counter.name == "buff"
                                && eval.int(amount.index).map_err(VmError::from)? == 1 =>
                        {
                            BoardObjectAction::RemoveCounter {
                                component: bind.ok_or_else(unsupported)?.index,
                            }
                        }
                        ObjectCostActionRef::RemoveCounter { .. } => return Err(unsupported()),
                        ObjectCostActionRef::Discard => BoardObjectAction::Discard {
                            component: bind.ok_or_else(unsupported)?.index,
                            trash: self
                                .zones
                                .owned(eval.actor, SeatZone::Trash)
                                .ok_or_else(unsupported)?,
                        },
                        ObjectCostActionRef::Destroy => BoardObjectAction::Destroy {
                            component: bind.map(|name| name.index),
                        },
                        ObjectCostActionRef::Move { destination } => {
                            let owner = world
                                .resolve_entity(target)
                                .ok_or(WorldError::NoEntity(id))?
                                .owner;
                            let to = eval
                                .zone_for_candidate(destination.index, target)
                                .map_err(VmError::from)?;
                            if self.zones.owned(owner, SeatZone::Hand) != Some(to) {
                                return Err(unsupported());
                            }
                            let energy = self
                                .profile(
                                    world
                                        .resolve_entity(target)
                                        .ok_or(WorldError::NoEntity(id))?
                                        .definition,
                                )
                                .map_or(0, |profile| profile.printed.energy);
                            BoardObjectAction::ReturnToHand {
                                destination: to,
                                component: bind.map(|name| name.index),
                                energy,
                            }
                        }
                        _ => unreachable!("validated board object payment"),
                    };
                    result.push((target, action));
                }
            }
        }
        if (result.is_empty() && bind.is_none()) || result.len() >= usize::from(u16::MAX) {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        Ok(ObjectCost {
            bind: *bind,
            targets: result,
            election,
        })
    }

    pub(super) fn quote_object_price(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        spec: &PlaySpecRef<'_>,
        choice: DeploymentChoice,
        objects: ObjectCost<'_>,
        printed: BoxCost,
        quote: impl Fn(BoxCost) -> Result<Option<QuotedPrice>, DeploymentError>,
    ) -> Result<ObjectPrice, DeploymentError> {
        let host = context.board.expressions(context.world);
        let grant = spec
            .default
            .as_ref()
            .ok_or(DeploymentError::Unsupported(spec.card))?;
        let discounted = |bind: TextRef<'_>, selected| {
            let bindings = Bindings::from([(bind.index, VmValue::EntitySet(selected))]);
            let eval = EvalContext {
                program: spec.program(),
                pack: self.pack,
                host: &host,
                registers: &bindings,
                inputs: &Bindings::new(),
                targets: &TargetBindings::new(),
                actor: choice.actor,
                source: choice.source,
            };
            Self::discounted_unit_price(
                context.runes,
                spec.card,
                &grant.cost_override,
                &eval,
                printed.clone(),
            )
        };
        let unbounded_set = spec.additional_cost.as_ref().is_some_and(|cost| {
            matches!(
                cost.stages.as_slice(),
                [stage] if matches!(
                    stage.payments.as_slice(),
                    [PaymentRef::Object { count: [0, u16::MAX], .. }]
                )
            )
        });
        if unbounded_set
            && matches!(
                objects.targets.first(),
                Some((
                    _,
                    BoardObjectAction::RemoveCounter { .. } | BoardObjectAction::Destroy { .. }
                ))
            )
        {
            let bind = objects.bind.ok_or(DeploymentError::InvalidObjectPayment)?;
            let mut donors = Vec::new();
            let discover = matches!(objects.election, ObjectElection::Discover);
            if let ObjectElection::Pay(first, others) = &objects.election {
                for &object in std::iter::once(first).chain(others) {
                    if donors.contains(&object)
                        || !objects
                            .targets
                            .iter()
                            .any(|(candidate, _)| *candidate == object)
                    {
                        return Err(DeploymentError::InvalidObjectPayment);
                    }
                    donors.push(object);
                }
            }
            // One set ballot, not one action per subset. A counter discount
            // is monotone and the minimum affordable set can be found by size.
            loop {
                let price = discounted(bind, donors.clone())?;
                if let Some((price, costs, scoped)) = quote(price)? {
                    let options = (!matches!(objects.election, ObjectElection::Skip)).then(|| {
                        objects
                            .targets
                            .into_iter()
                            .map(|target| ObjectOption {
                                minimum: Some(donors.len() as u16),
                                target: Some(target),
                                energy: price.energy,
                                power: price.power.total(),
                                show_price: true,
                            })
                            .collect()
                    });
                    return Ok((price, costs, scoped, options));
                }
                if !discover
                    || donors.len() == objects.targets.len()
                    || donors.len() >= printed.power.total() as usize
                {
                    return Err(DeploymentError::Unaffordable);
                }
                donors.push(objects.targets[donors.len()].0);
            }
        }
        let targets = objects.targets.into_iter().map(Some);
        let Some(bind) = objects.bind else {
            let (cost, costs, scoped) = quote(printed)?.ok_or(DeploymentError::Unaffordable)?;
            let options: Vec<_> = targets
                .filter(|&target| objects.election.accepts(target.map(|(entity, _)| entity)))
                .map(|target| ObjectOption {
                    minimum: None,
                    target,
                    energy: 0,
                    power: 0,
                    show_price: false,
                })
                .collect();
            if options.is_empty() {
                return Err(DeploymentError::InvalidObjectPayment);
            }
            return Ok((cost, costs, scoped, Some(options)));
        };
        let mut options = Vec::new();
        let mut first_price = None;
        let mut any_scoped = false;
        let offered = std::iter::once(None)
            .chain(targets)
            .filter(|&target| objects.election.accepts(target.map(|(entity, _)| entity)));
        for target in offered {
            let selected = target.map(|(entity, _)| entity).into_iter().collect();
            let mut price = discounted(bind, selected)?;
            let mut fee = None;
            if let Some((
                _,
                BoardObjectAction::Exchange {
                    component,
                    resource,
                    amount,
                },
            )) = target
            {
                if context
                    .pools
                    .amount(choice.actor, resource)
                    .is_none_or(|n| n < amount)
                {
                    continue;
                }
                price.energy = price.energy.saturating_sub(amount);
                fee = Some(Payment::Component {
                    id: component,
                    bundle: CostBundle {
                        stages: vec![vec![Payment::Spend {
                            payer: choice.actor,
                            resource,
                            amount,
                        }]],
                    },
                });
            }
            let Some((price, mut costs, scoped)) = quote(price)? else {
                continue;
            };
            if let Some(fee) = fee {
                costs.stages.push(vec![fee]);
            }
            let power = price.power.total();
            options.push(ObjectOption {
                minimum: None,
                target,
                energy: price.energy,
                power,
                show_price: true,
            });
            any_scoped |= scoped;
            first_price.get_or_insert((price, costs));
        }
        let (cost, costs) = first_price.ok_or(DeploymentError::Unaffordable)?;
        Ok((
            cost,
            costs,
            any_scoped,
            (!matches!(objects.election, ObjectElection::Skip)).then_some(options),
        ))
    }

    /// Share Energy and single-domain Power pricing with unconditional deployments.
    pub(super) fn discounted_unit_price(
        runes: &RuneRules,
        definition: CardDefId,
        override_cost: &CostOverrideRef<'_>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
        mut cost: BoxCost,
    ) -> Result<BoxCost, DeploymentError> {
        // A free instructed play has no remaining printed domain to discount.
        if cost.energy == 0 && matches!(cost.power, PowerRequirement::None) {
            return Ok(cost);
        }
        let unsupported = || DeploymentError::Unsupported(definition);
        let energy = u32::from(runes.energy().0);
        let power = match &cost.power {
            PowerRequirement::OneOf { domains, .. } if domains.len() == 1 => {
                Some(u32::from(runes.power(domains[0]).0))
            }
            _ => None,
        };
        if let CostOverrideRef::Discount(discounts) = override_cost
            && discounts.iter().any(|discount| {
                discount.resource.id != energy && Some(discount.resource.id) != power
            })
        {
            return Err(unsupported());
        }
        let discounted = |resource, printed| {
            override_cost
                .discounted_base_amount(eval, resource, printed)
                .map_err(VmError::from)?
                .ok_or_else(unsupported)
        };
        cost.energy = discounted(energy, cost.energy)?;
        if let (Some(power), PowerRequirement::OneOf { amount, .. }) = (power, &mut cost.power) {
            *amount = discounted(power, *amount)?;
        }
        Ok(cost)
    }
}

fn require_object(
    plan: &DeploymentPlan,
    definition: CardDefId,
    target: EntityRef,
) -> Result<BoardObjectAction, DeploymentError> {
    if plan.definition != definition {
        return Err(DeploymentError::InvalidObjectPayment);
    }
    plan.object_cost
        .iter()
        .flatten()
        .filter_map(|choice| choice.target)
        .find_map(|(entity, action)| (entity == target).then_some(action))
        .ok_or(DeploymentError::InvalidObjectPayment)
}
