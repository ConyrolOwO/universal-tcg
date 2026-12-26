//! The optional payment prompted by a legal scoped target's Deflect.

use std::fmt;

use tcg_core::{
    EntityRef, SeatId, WorldState,
    choice::ChoiceSchema,
    observation::{ActionSpec, Ballot, ObservationCache},
    play::{CostBundle, PaymentReceipt, PlayError, ResourcePools},
};
use tcg_ir::eval::ExprHost;

use crate::{
    priority::{Priority, PriorityError},
    resources::{BoxCost, PowerRequirement, RuneRules},
    spells::printed_deflect,
    triggers::{PreparedTrigger, TriggerError},
};

use super::{
    CapturedTrigger, TriggerTargetError, TriggerTargetRequest, TriggerTargetResponse, Triggers,
    ZoneTargetSelection, ZoneTriggerContext, checked_action, field_is_current, pending_capture,
};

pub const PAY_LOCAL_DEFLECT: u16 = 0x278;
pub const DECLINE_LOCAL_DEFLECT: u16 = 0x279;
pub const TARGET_TAX_PAYABLE: u16 = 1;

pub struct DeflectFunds<'a> {
    pub runes: &'a RuneRules,
    pub pools: &'a ResourcePools,
    /// The host can supply numeric grants or a live waiver. `None` uses the
    /// archived printed occurrences when Deflect is active on the target.
    pub effective_amount: &'a dyn Fn(SeatId, EntityRef) -> Option<u16>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct DeflectPrice {
    pub amount: u16,
    pub payable: bool,
}

impl DeflectFunds<'_> {
    pub(super) fn price(
        &self,
        rules: &Triggers<'_>,
        context: &ZoneTriggerContext<'_, impl ExprHost>,
        actor: SeatId,
        target: EntityRef,
    ) -> Result<DeflectPrice, ZoneDeflectError> {
        let amount = self.amount(rules, context.host, actor, target)?;
        Ok(DeflectPrice {
            amount,
            payable: amount == 0
                || self.runes.can_afford_box(
                    context.world,
                    self.pools,
                    actor,
                    &BoxCost {
                        energy: 0,
                        power: PowerRequirement::OneOf {
                            amount: u32::from(amount),
                            domains: crate::resources::DomainList::ALL,
                        },
                    },
                ),
        })
    }

    pub(crate) fn amount(
        &self,
        rules: &Triggers<'_>,
        host: &impl ExprHost,
        actor: SeatId,
        target: EntityRef,
    ) -> Result<u16, ZoneDeflectError> {
        let controller = host
            .controller(target)
            .ok_or(TriggerTargetError::StaleRequest)?;
        if controller == actor {
            return Ok(0);
        }
        if let Some(amount) = (self.effective_amount)(actor, target) {
            return Ok(amount);
        }
        let deflect = rules
            .deflect_keyword
            .ok_or(ZoneDeflectError::UnknownDeflect)?;
        if host.has_keyword(target, deflect) == Some(false) {
            return Ok(0);
        }
        host.card_definition(target)
            .and_then(|definition| rules.pack.cards.get(definition.0 as usize))
            .and_then(|card| printed_deflect(rules.pack, card))
            .ok_or(ZoneDeflectError::UnknownDeflect)
    }

    pub(crate) fn quote(
        &self,
        world: &WorldState,
        actor: SeatId,
        amount: u16,
    ) -> Option<CostBundle> {
        self.runes.quote_box(
            world,
            self.pools,
            actor,
            &BoxCost {
                energy: 0,
                power: PowerRequirement::OneOf {
                    amount: u32::from(amount),
                    domains: crate::resources::DomainList::ALL,
                },
            },
        )
    }
}

#[derive(Debug)]
pub enum ZoneDeflectError {
    Choice(TriggerTargetError),
    Rule(TriggerError),
    Priority(PriorityError),
    Payment(PlayError),
    UnknownDeflect,
    Unaffordable,
}

impl fmt::Display for ZoneDeflectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Choice(error) => error.fmt(f),
            Self::Rule(error) => error.fmt(f),
            Self::Priority(error) => error.fmt(f),
            Self::Payment(error) => error.fmt(f),
            Self::UnknownDeflect => {
                f.write_str("the target's effective Deflect value is unavailable")
            }
            Self::Unaffordable => f.write_str("the current Power cannot pay this Deflect cost"),
        }
    }
}

impl std::error::Error for ZoneDeflectError {}

impl From<TriggerTargetError> for ZoneDeflectError {
    fn from(error: TriggerTargetError) -> Self {
        Self::Choice(error)
    }
}

impl From<TriggerError> for ZoneDeflectError {
    fn from(error: TriggerError) -> Self {
        Self::Rule(error)
    }
}

pub enum DeflectOffer {
    Free(PreparedTrigger),
    Unaffordable,
    Choice(DeflectBallot),
}

pub enum DeflectAnswer {
    Declined,
    Pay(DeflectPayment),
}

#[derive(Clone)]
pub struct DeflectBallot {
    request: TriggerTargetRequest,
    capture: CapturedTrigger,
    selection: ZoneTargetSelection,
    charge: u16,
    actions: [ActionSpec; 2],
}

pub struct DeflectPayment {
    charge: u16,
    prepared: Box<PreparedTrigger>,
    selection: ZoneTargetSelection,
    costs: CostBundle,
}

pub struct PaidDeflect {
    pub charge: u16,
    pub prepared: PreparedTrigger,
    pub receipt: PaymentReceipt,
}

impl DeflectBallot {
    pub(crate) const fn selection(&self) -> ZoneTargetSelection {
        self.selection
    }

    /// Run after the mandatory unit response. The caller assigns this stage a
    /// fresh request before publishing a choice and has not announced it yet.
    pub fn offer(
        rules: &Triggers<'_>,
        context: &ZoneTriggerContext<'_, impl ExprHost>,
        funds: &DeflectFunds<'_>,
        request: TriggerTargetRequest,
        selection: ZoneTargetSelection,
    ) -> Result<DeflectOffer, ZoneDeflectError> {
        let capture = pending_capture(context.placement, request)?;
        if !field_is_current(
            context.world,
            context.zones,
            context.fields,
            selection.field,
        ) {
            return Err(TriggerTargetError::StaleRequest.into());
        }
        let prepared = rules
            .prepare_zone_selection(capture.clone(), context.host, selection)?
            .ok_or(TriggerTargetError::InvalidOption)?;
        let charge = funds.amount(rules, context.host, capture.origin.actor, selection.target)?;
        if charge == 0 {
            return Ok(DeflectOffer::Free(prepared));
        }
        if funds
            .quote(context.world, capture.origin.actor, charge)
            .is_none()
        {
            return Ok(DeflectOffer::Unaffordable);
        }
        let actions = [PAY_LOCAL_DEFLECT, DECLINE_LOCAL_DEFLECT].map(|kind| ActionSpec {
            kind,
            cost_ref: charge,
            ..Default::default()
        });
        Ok(DeflectOffer::Choice(Self {
            request,
            capture: capture.clone(),
            selection,
            charge,
            actions,
        }))
    }

    pub const fn request(&self) -> TriggerTargetRequest {
        self.request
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
        funds: &DeflectFunds<'_>,
        observer: &ObservationCache,
        chooser: SeatId,
        response: TriggerTargetResponse,
    ) -> Result<DeflectAnswer, ZoneDeflectError> {
        if chooser != self.request.chooser || observer.observe_view().viewer != chooser {
            return Err(TriggerTargetError::WrongSeat.into());
        }
        if response.request != self.request.request
            || pending_capture(context.placement, self.request)? != &self.capture
        {
            return Err(TriggerTargetError::StaleRequest.into());
        }
        let action = checked_action(context.world, observer, &self.actions, response.option)?;
        if action.kind == DECLINE_LOCAL_DEFLECT {
            return Ok(DeflectAnswer::Declined);
        }
        let actor = self.capture.origin.actor;
        if funds.amount(rules, context.host, actor, self.selection.target)? != self.charge {
            return Err(TriggerTargetError::StaleRequest.into());
        }
        let prepared = rules
            .prepare_zone_selection(self.capture.clone(), context.host, self.selection)?
            .ok_or(TriggerTargetError::InvalidOption)?;
        let costs = funds
            .quote(context.world, actor, self.charge)
            .ok_or(ZoneDeflectError::Unaffordable)?;
        Ok(DeflectAnswer::Pay(DeflectPayment {
            charge: self.charge,
            prepared: Box::new(prepared),
            selection: self.selection,
            costs,
        }))
    }
}

impl DeflectPayment {
    /// Commit in the same host transition that inserts the returned item.
    /// Prior to deduction this preflights the matching trigger insertion.
    pub fn commit<T>(
        self,
        world: &mut WorldState,
        pools: &mut ResourcePools,
        runes: &RuneRules,
        observer: &ObservationCache,
        priority: &Priority<T>,
    ) -> Result<PaidDeflect, ZoneDeflectError> {
        let capture = &self.prepared.capture;
        if observer.observe_view().viewer != capture.chooser || !observer.is_current(world) {
            return Err(TriggerTargetError::StaleProjection.into());
        }
        if world.resolve_entity(self.selection.target).is_none()
            || world.resolve_entity(self.selection.field.anchor).is_none()
            || world
                .locate(self.selection.target.entity)
                .is_none_or(|location| location.zone != self.selection.field.zone)
        {
            return Err(TriggerTargetError::StaleRequest.into());
        }
        let actor = capture.origin.actor;
        priority
            .check_trigger_placement(actor)
            .map_err(ZoneDeflectError::Priority)?;
        let receipt = runes
            .pay_trigger_cost(world, pools, actor, capture.origin.source, &self.costs)
            .map_err(ZoneDeflectError::Payment)?;
        Ok(PaidDeflect {
            charge: self.charge,
            prepared: *self.prepared,
            receipt,
        })
    }
}
