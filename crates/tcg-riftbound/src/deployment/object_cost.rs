//! Mandatory object payments for a declared deployment.

use std::num::NonZeroU32;

use tcg_core::{
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, ObservationCache, entity_visible_to},
    play::{PaymentFact, TriggerPaymentRequest},
};
use tcg_ir::play_spec::ObjectCostActionRef;

use super::*;
use crate::battlefield_effects::{DeathReceipt, DepartureKind};

pub const DEPLOYMENT_OBJECT_COST_ACTION: u16 = 0x238;
const DESTROY_COST: u16 = 0x22a;

pub struct DeploymentObjectResponse {
    pub request: NonZeroU32,
    pub option: u16,
}

#[derive(Clone)]
pub struct DeploymentObjectBallot {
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
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        response: DeploymentObjectResponse,
    ) -> Result<EntityRef, DeploymentError> {
        let view = cache.observe_view();
        if view.viewer != self.choice.actor || response.request != self.request {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        let index = usize::from(response.option);
        let expected = self
            .actions
            .get(index)
            .ok_or(DeploymentError::InvalidObjectPayment)?;
        view.candidates
            .filter(|choices| {
                choices.len() == self.actions.len()
                    && view.choice_schema == Some(ChoiceSchema::Option)
            })
            .and_then(|choices| choices.get(index))
            .filter(|choice| {
                choice.kind == expected.kind
                    && choice.aux == expected.aux
                    && choice.target.is_none()
                    && choice.flags == 0
                    && choice.cost_ref == 0
            })
            .and_then(|choice| cache.resolve_handle(world, choice.subject?))
            .filter(|&object| expected.subject == Some(object))
            .ok_or(DeploymentError::InvalidObjectPayment)
    }
}

#[derive(Clone)]
pub struct PreparedDeploymentObject {
    choice: DeploymentChoice,
    window: Window,
    definition: CardDefId,
    target: EntityRef,
}

impl PreparedDeploymentObject {
    pub const fn choice(&self) -> DeploymentChoice {
        self.choice
    }

    pub const fn target(&self) -> EntityRef {
        self.target
    }
}

/// The printed cost has been paid. The destination remains the one verified
/// before the selected object entered the death reducer.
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
}

impl Deployments<'_> {
    pub fn object_payment<T>(
        &self,
        context: &DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        choice: DeploymentChoice,
        request: NonZeroU32,
    ) -> Result<Option<DeploymentObjectBallot>, DeploymentError> {
        let plan = self.prepare_scoped(context, priority, choice, false, ScopedQuote::Preview)?;
        let Some(candidates) = plan.object_cost else {
            return Ok(None);
        };
        let actions = candidates
            .into_iter()
            .map(|object| ActionSpec {
                kind: DEPLOYMENT_OBJECT_COST_ACTION,
                subject: Some(object),
                aux: DESTROY_COST,
                ..ActionSpec::default()
            })
            .collect();
        Ok(Some(DeploymentObjectBallot {
            request,
            choice,
            window: priority.window(),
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
        if priority.window() != ballot.window {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        let target = ballot.bind(context.world, cache, response)?;
        let plan = self.prepare_scoped(
            context,
            priority,
            ballot.choice,
            false,
            ScopedQuote::Preview,
        )?;
        require_object(&plan, ballot.definition, target)?;
        Ok(PreparedDeploymentObject {
            choice: ballot.choice,
            window: ballot.window,
            definition: ballot.definition,
            target,
        })
    }

    /// Spend the ordinary price once, then allow the authoritative death
    /// reducer to resolve the one chosen Destroy or its replacement.
    pub fn commit_deployment_object<T>(
        &self,
        context: &mut DeploymentContext<'_, impl DeploymentState>,
        priority: &Priority<T>,
        prepared: PreparedDeploymentObject,
    ) -> Result<PendingDeploymentDestroy, DeploymentError> {
        if priority.window() != prepared.window {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        let plan = self.prepare(context, priority, prepared.choice, false)?;
        require_object(&plan, prepared.definition, prepared.target)?;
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
        let source = context
            .world
            .resolve_entity(choice.source)
            .ok_or(DeploymentError::InvalidSource)?;
        if priority.window() != prepared.window
            || source.definition != prepared.definition
            || source.owner != choice.actor
            || source.controller != choice.actor
            || context
                .world
                .locate(choice.source.entity)
                .is_none_or(|place| place.zone != pending.plan.origin)
        {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        let completed = match (&deaths.original.departures[..], &deaths.replacements[..]) {
            ([exit], []) => {
                exit.draft.cause == DepartureKind::Destroy
                    && exit.draft.actor == choice.actor
                    && exit.draft.before.lki.entity == target
                    && exit.draft.before.controller() == choice.actor
            }
            ([], [replaced]) => {
                replaced.choice.target == target && replaced.before.controller() == choice.actor
            }
            _ => false,
        };
        if !completed {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        priority.check_announcement(choice.actor, pending.plan.timing)?;
        self.commit(
            context,
            priority,
            choice,
            pending.plan.clone(),
            Some((target, pending.receipt.clone())),
        )
    }

    pub(super) fn destroy_cost_options(
        &self,
        world: &WorldState,
        spec: &PlaySpecRef<'_>,
        eval: &EvalContext<'_, '_, impl ExprHost>,
    ) -> Result<Vec<EntityRef>, DeploymentError> {
        let unsupported = || DeploymentError::Unsupported(spec.card);
        let cost = spec.additional_cost.as_ref().ok_or_else(unsupported)?;
        let [stage] = &cost.stages[..] else {
            return Err(unsupported());
        };
        let [
            PaymentRef::Object {
                action: ObjectCostActionRef::Destroy,
                candidates,
                count: [1, 1],
                bind: None,
            },
        ] = &stage.payments[..]
        else {
            return Err(unsupported());
        };
        let board = (0..world.seat_count())
            .filter_map(SeatId::new)
            .filter_map(|seat| self.zones.owned(seat, SeatZone::Base))
            .chain(self.zones.fields);
        let mut result = Vec::new();
        for zone in board {
            let members = world.members(zone).ok_or(WorldError::NoZone(zone))?;
            for &id in members {
                let target = world.bind_entity(id).ok_or(WorldError::NoEntity(id))?;
                if entity_visible_to(world, eval.actor, target, |_, _, _, _| None)
                    && eval
                        .filter(candidates.index, target)
                        .map_err(VmError::from)?
                {
                    result.push(target);
                }
            }
        }
        if result.is_empty() || result.len() > usize::from(u16::MAX) {
            return Err(DeploymentError::InvalidObjectPayment);
        }
        Ok(result)
    }
}

fn require_object(
    plan: &DeploymentPlan,
    definition: CardDefId,
    target: EntityRef,
) -> Result<(), DeploymentError> {
    if plan.definition != definition
        || !plan
            .object_cost
            .as_ref()
            .is_some_and(|choices| choices.contains(&target))
    {
        return Err(DeploymentError::InvalidObjectPayment);
    }
    Ok(())
}

pub(super) fn destroy_fact(object: EntityRef) -> PaymentFact {
    PaymentFact::Objects {
        action: DESTROY_COST,
        selected: vec![object],
    }
}
