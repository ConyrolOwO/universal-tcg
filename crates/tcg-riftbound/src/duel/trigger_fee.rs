//! Authenticated costs for optional triggered abilities.

use tcg_core::{
    observation::ActionSpec,
    play::{CostBundle, PaymentFact},
};
use tcg_ir::{
    eval::EvalContext,
    play_spec::{ObjectCostActionRef, PaymentRef},
    vm::{Bindings, TargetBindings},
};

use super::*;
use crate::{
    legend_resources::{SpendContext, SpendPurpose},
    resources::{BoxCost, PowerRequirement, RuneDomain},
    setup::READY,
    turn::EXHAUSTED,
};

pub const PAY_TRIGGER_FEE: u16 = 0x280;
pub const SKIP_TRIGGER_FEE: u16 = 0x281;
pub const DISCARD_TRIGGER_FEE: u16 = 0x2d2;
pub const DESTROY_TRIGGER_FEE: u16 = 0x2d3;
pub const BANISH_SOURCE_TRIGGER_FEE: u16 = 0x2b3;
const EXHAUST_SOURCE: u16 = 0x39;

struct TriggerFee {
    price: BoxCost,
    exhaust_source: bool,
    available: bool,
    objects: Option<TriggerFeeObjects>,
}

struct TriggerFeeObjects {
    action: u16,
    candidates: Vec<EntityRef>,
}

#[derive(Clone)]
pub(super) struct TriggerFeeBallot {
    request: NonZeroU32,
    index: usize,
    capture: CapturedTrigger,
    payable: bool,
}

#[derive(Clone)]
pub(super) struct TriggerObjectFeeBallot {
    request: NonZeroU32,
    index: usize,
    capture: CapturedTrigger,
    announcement: Announcement,
    deflect: u16,
    actions: Vec<ActionSpec>,
}

impl TriggerObjectFeeBallot {
    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::TriggerObjectFee {
            request: self.request,
            actor: self.capture.chooser,
        }
    }

    pub(super) fn visible_request(&self, viewer: SeatId, current: bool) -> Option<NonZeroU32> {
        (current && viewer == self.capture.chooser).then_some(self.request)
    }
}

impl TriggerFeeBallot {
    fn actor(&self) -> SeatId {
        self.capture.chooser
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::TriggerFee {
            request: self.request,
            actor: self.actor(),
        }
    }

    pub(super) fn visible_request(&self, viewer: SeatId, current: bool) -> Option<NonZeroU32> {
        (current && viewer == self.actor()).then_some(self.request)
    }
}

impl DuelObservation<'_> {
    pub const fn trigger_fee_request(&self) -> Option<NonZeroU32> {
        self.trigger_fee_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn trigger_object_fee_ballot(&self) -> Option<&TriggerObjectFeeBallot> {
        let ProjectedChoice::TriggerObjectFee(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::PlacingTriggers).then_some(ballot)
    }

    pub(super) fn trigger_fee_ballot(&self) -> Option<&TriggerFeeBallot> {
        let ProjectedChoice::TriggerFee(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::PlacingTriggers).then_some(ballot)
    }

    pub(super) fn open_sole_trigger_fee(&mut self) -> Result<Option<PriorityPrompt>> {
        let (index, chooser) = {
            let mut options = self.trigger_placement_options();
            let (Some(index), None) = (options.next(), options.next()) else {
                return Ok(None);
            };
            (index, self.pending_triggers[index].chooser)
        };
        self.open_trigger_fee(chooser, index)
    }

    /// Offer the known resource fee for the selected APNAP trigger.
    pub fn open_trigger_fee(
        &mut self,
        chooser: SeatId,
        index: usize,
    ) -> Result<Option<PriorityPrompt>> {
        if let Some(ballot) = self.trigger_fee_ballot() {
            if ballot.actor() == chooser && ballot.index == index {
                return Ok(Some(ballot.prompt()));
            }
            return Err(BallotError::StaleRequest.into());
        }
        if !matches!(
            self.projected_choice,
            ProjectedChoice::None | ProjectedChoice::External
        ) || self.turn.priority().window() != Window::PlacingTriggers
            || !self
                .trigger_placement_options()
                .any(|candidate| index == candidate)
            || self.pending_triggers[index].chooser != chooser
        {
            return Err(BallotError::StaleRequest.into());
        }
        let capture = self.pending_triggers[index].clone();
        let Some(fee) = self.resource_trigger_fee(&capture)? else {
            return Ok(None);
        };
        let payable = self.quote_trigger_fee(&capture, &fee).is_some();
        if payable
            && fee.exhaust_source
            && fee.price.energy == 0
            && fee.price.power == PowerRequirement::None
            && self
                .rules
                .triggers
                .declaration(&capture)?
                .targets
                .is_empty()
            && self.entity_zone(capture.origin.source)
                == self.zones().owned(capture.origin.actor, SeatZone::Legend)
            && let Some(objects) = fee
                .objects
                .filter(|objects| objects.action == DISCARD_TRIGGER_FEE)
        {
            let announcement = Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            };
            let prompt =
                self.publish_trigger_object_fee(index, capture, announcement, 0, objects, true)?;
            return Ok(Some(prompt));
        }
        let actions = fee_actions();
        let request = self.next_priority_request()?;
        let ballot = TriggerFeeBallot {
            request,
            index,
            capture,
            payable,
        };
        self.rebuild_observers(Some(ProjectionBallot {
            active: chooser,
            schema: ChoiceSchema::Option,
            actions: &actions[usize::from(!payable)..],
        }))?;
        self.priority_sequence = request.get();
        let prompt = ballot.prompt();
        self.projected_choice = ProjectedChoice::TriggerFee(Box::new(ballot));
        Ok(Some(prompt))
    }

    /// Commit the resource quote only after authenticating the election.
    pub fn submit_trigger_fee(
        &mut self,
        chooser: SeatId,
        response: PriorityResponse,
    ) -> Result<TriggerTargetSubmission> {
        let ballot = self.trigger_fee_ballot().ok_or(BallotError::StaleRequest)?;
        if ballot.actor() != chooser {
            return Err(BallotError::WrongSeat.into());
        }
        if ballot.request != response.request
            || self.pending_triggers.get(ballot.index) != Some(&ballot.capture)
            || !self
                .trigger_placement_options()
                .any(|candidate| candidate == ballot.index)
        {
            return Err(BallotError::StaleRequest.into());
        }
        let index = ballot.index;
        let option = usize::from(response.option);
        let actions = fee_actions();
        let expected = actions[usize::from(!ballot.payable)..]
            .get(option)
            .ok_or(BallotError::InvalidOption)?
            .kind;
        let observer = &self.entry.observers[usize::from(chooser.index())];
        if !observer.is_current(self.world())
            || observer
                .observe_view()
                .candidates
                .and_then(|options| options.get(option))
                .is_none_or(|candidate| candidate.kind != expected)
        {
            return Err(BallotError::StaleProjection.into());
        }
        let capture = ballot.capture.clone();
        let accept = expected == PAY_TRIGGER_FEE;
        if accept
            && !self
                .rules
                .triggers
                .declaration(&capture)?
                .targets
                .is_empty()
        {
            if matches!(self.rules.triggers.declaration(&capture)?.targets.as_slice(),
                [target] if target.count == [1, 1] && target.group_constraint.is_none())
            {
                return self.open_paid_trigger_target(chooser, index);
            }
            return self.open_paid_trigger_group(chooser, index);
        }
        self.continue_trigger_fee(
            index,
            Announcement {
                accepted: accept,
                targets: TargetBindings::new(),
                payment: None,
            },
            0,
        )
    }

    pub(super) fn finish_trigger_fee(
        &mut self,
        index: usize,
        announcement: Announcement,
    ) -> Result<TriggerTargetSubmission> {
        self.continue_trigger_fee(index, announcement, 0)
    }

    pub(super) fn continue_trigger_fee(
        &mut self,
        index: usize,
        announcement: Announcement,
        deflect: u16,
    ) -> Result<TriggerTargetSubmission> {
        let capture = self.pending_triggers[index].clone();
        if announcement.accepted
            && let Some(objects) = self
                .resource_trigger_fee(&capture)?
                .and_then(|fee| fee.objects)
        {
            if objects.candidates.is_empty() {
                return Err(BallotError::StaleRequest.into());
            }
            if objects.action == BANISH_SOURCE_TRIGGER_FEE {
                return self.commit_trigger_fee(
                    index,
                    announcement,
                    deflect,
                    Some((objects.action, capture.origin.source)),
                );
            }
            let prompt = self.publish_trigger_object_fee(
                index,
                capture,
                announcement,
                deflect,
                objects,
                false,
            )?;
            return Ok(TriggerTargetSubmission::Choice(prompt));
        }
        self.commit_trigger_fee(index, announcement, deflect, None)
    }

    fn publish_trigger_object_fee(
        &mut self,
        index: usize,
        capture: CapturedTrigger,
        announcement: Announcement,
        deflect: u16,
        objects: TriggerFeeObjects,
        may_decline: bool,
    ) -> Result<PriorityPrompt> {
        let request = self.next_priority_request()?;
        let mut actions = objects
            .candidates
            .into_iter()
            .map(|object| ActionSpec {
                kind: objects.action,
                subject: Some(object),
                ..ActionSpec::default()
            })
            .collect::<Vec<_>>();
        if may_decline {
            actions.push(ActionSpec {
                kind: SKIP_TRIGGER_FEE,
                ..ActionSpec::default()
            });
        }
        self.rebuild_observers(Some(ProjectionBallot {
            active: capture.chooser,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        let ballot = TriggerObjectFeeBallot {
            request,
            index,
            capture,
            announcement,
            deflect,
            actions,
        };
        let prompt = ballot.prompt();
        self.projected_choice = ProjectedChoice::TriggerObjectFee(Box::new(ballot));
        Ok(prompt)
    }

    pub fn submit_trigger_object_fee(
        &mut self,
        chooser: SeatId,
        response: PriorityResponse,
    ) -> Result<TriggerTargetSubmission> {
        let ballot = self
            .trigger_object_fee_ballot()
            .filter(|ballot| ballot.request == response.request)
            .ok_or(BallotError::StaleRequest)?;
        if ballot.capture.chooser != chooser {
            return Err(BallotError::WrongSeat.into());
        }
        if self.pending_triggers.get(ballot.index) != Some(&ballot.capture)
            || !self
                .trigger_placement_options()
                .any(|index| ballot.index == index)
        {
            return Err(BallotError::StaleRequest.into());
        }
        let observer = &self.entry.observers[usize::from(chooser.index())];
        let index = usize::from(response.option);
        let action = ballot
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        if !observer.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let candidate = observer
            .observe_view()
            .candidates
            .and_then(|candidates| candidates.get(index))
            .filter(|candidate| candidate.kind == action.kind)
            .ok_or(BallotError::StaleProjection)?;
        if action.kind == SKIP_TRIGGER_FEE && candidate.subject.is_none() {
            return self.commit_trigger_fee(
                ballot.index,
                Announcement {
                    accepted: false,
                    targets: TargetBindings::new(),
                    payment: None,
                },
                0,
                None,
            );
        }
        let selected = candidate
            .subject
            .and_then(|handle| observer.resolve_handle(self.world(), handle))
            .filter(|object| action.subject == Some(*object))
            .ok_or(BallotError::StaleProjection)?;
        self.commit_trigger_fee(
            ballot.index,
            ballot.announcement.clone(),
            ballot.deflect,
            Some((action.kind, selected)),
        )
    }

    fn commit_trigger_fee(
        &mut self,
        index: usize,
        mut announcement: Announcement,
        deflect: u16,
        object: Option<(u16, EntityRef)>,
    ) -> Result<TriggerTargetSubmission> {
        let capture = self.pending_triggers[index].clone();
        let chooser = capture.chooser;
        let mut paid_state = None;
        announcement.payment = if announcement.accepted {
            let fee = self
                .resource_trigger_fee(&capture)?
                .ok_or(BallotError::StaleRequest)?;
            match (&fee.objects, object) {
                (None, None) => {}
                (Some(objects), Some((action, selected)))
                    if objects.action == action && objects.candidates.contains(&selected) => {}
                _ => return Err(BallotError::InvalidOption.into()),
            }
            let costs = self
                .quote_trigger_fee(&capture, &fee)
                .ok_or(BallotError::StaleRequest)?;
            let mut world = self.world().clone();
            let mut pools = self.resources.clone();
            let mut paid = self.rules.runes.pay_trigger_cost(
                &mut world,
                &mut pools,
                capture.origin.actor,
                capture.origin.source,
                &costs,
            )?;
            let source = capture.origin.source;
            if deflect > 0 {
                let funds = crate::triggers::zone_ballot::deflect::DeflectFunds {
                    runes: &self.rules.runes,
                    pools: &pools,
                    effective_amount: &|_, _| None,
                };
                let cost = funds
                    .quote(&world, capture.origin.actor, deflect)
                    .ok_or(BallotError::InvalidOption)?;
                let deflect_paid = self.rules.runes.pay_trigger_cost(
                    &mut world,
                    &mut pools,
                    capture.origin.actor,
                    source,
                    &cost,
                )?;
                paid.stages.extend(deflect_paid.stages);
            }
            if fee.exhaust_source {
                world.set_orientation(source.entity, EXHAUSTED)?;
                paid.stages[0].insert(
                    0,
                    PaymentFact::Objects {
                        action: EXHAUST_SOURCE,
                        selected: vec![source],
                    },
                );
            }
            if let Some((action, selected)) = object {
                paid.stages[0].push(PaymentFact::Objects {
                    action,
                    selected: vec![selected],
                });
            }
            paid_state = Some((
                world,
                pools,
                fee.exhaust_source.then_some((chooser, source)),
            ));
            Some(paid)
        } else {
            None
        };
        let prepared = self
            .rules
            .triggers
            .prepare(capture.clone(), &self.view(), announcement)?;
        if let Some((action, selected)) = object {
            let mut next = self.clone();
            let Some((world, pools, exhausted)) = paid_state else {
                return Err(BallotError::InvalidOption.into());
            };
            next.entry.world = world;
            next.resources = pools;
            if let Some((actor, source)) = exhausted {
                next.capture_orientation_change(actor, source)?;
            }
            let actor = capture.origin.actor;
            match action {
                DISCARD_TRIGGER_FEE => {
                    let trash = next
                        .zones()
                        .owned(actor, SeatZone::Trash)
                        .ok_or(BallotError::WrongSeat)?;
                    next.discard_hand_cards(actor, &[selected], trash)?;
                }
                DESTROY_TRIGGER_FEE => {
                    let result = next.resolve_board_intent(
                        capture.origin,
                        &VmIntent::Destroy {
                            cards: vec![selected],
                        },
                    )?;
                    if !matches!(result, HostStep::Complete(_)) {
                        return Err(MatchError::PendingDeathReplacement.into());
                    }
                }
                BANISH_SOURCE_TRIGGER_FEE => {
                    let banish = pack_symbol(next.pack, "zone", "banish")
                        .ok_or(MatchError::MissingSymbol("banish"))?;
                    next.return_to_owners(actor, &[selected], banish)?;
                }
                _ => return Err(BallotError::InvalidOption.into()),
            }
            let chain = next.finish_prepared_trigger(index, prepared)?;
            next.projected_choice = ProjectedChoice::None;
            let result = next.finish_targeted_trigger(chain)?;
            *self = next;
            return Ok(result);
        }
        let chain = self.finish_prepared_trigger(index, prepared)?;
        if let Some((world, pools, exhausted)) = paid_state {
            self.entry.world = world;
            self.resources = pools;
            if let Some((actor, source)) = exhausted {
                self.capture_orientation_change(actor, source)?;
            }
        }
        self.projected_choice = ProjectedChoice::None;
        self.finish_targeted_trigger(chain)
    }

    fn resource_trigger_fee(&self, capture: &CapturedTrigger) -> Result<Option<TriggerFee>> {
        if !capture.optional || !capture.payment_required || capture.is_reflexive() {
            return Ok(None);
        }
        let spec = self.rules.triggers.declaration(capture)?;
        let supported_targets = match spec.targets.as_slice() {
            [] => true,
            [target] => {
                (target.count == [1, 1] || target.count[0] == 0 && target.count[1] > 1)
                    && target.group_constraint.is_none()
            }
            _ => false,
        };
        if !supported_targets || spec.zone_target.is_some() || spec.player_target.is_some() {
            return Ok(None);
        }
        let Some(fee) = &spec.finalization_cost else {
            return Ok(None);
        };
        let [stage] = fee.stages.as_slice() else {
            return Ok(None);
        };
        let mut inputs = Bindings::new();
        if let Some((bind, input)) = spec.capture_binding().zip(capture.captures.first()) {
            inputs.insert(bind, input.clone());
        }
        let eval = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &self.view(),
            actor: capture.origin.actor,
            source: capture.origin.source,
            registers: &Bindings::new(),
            inputs: &inputs,
            targets: &TargetBindings::new(),
        };
        let runes = &self.rules.runes;
        let mut energy = None;
        let mut power = PowerRequirement::None;
        let mut exhaust_source = false;
        let mut available = true;
        let mut objects = None;
        for payment in &stage.payments {
            match payment {
                PaymentRef::Resource {
                    payer: None,
                    resource,
                    amount,
                } if resource.id == u32::from(runes.energy().0) && energy.is_none() => {
                    energy = Some(u32::try_from(eval.int(amount.index)?)?);
                }
                PaymentRef::Resource {
                    payer: None,
                    resource,
                    amount,
                } if power == PowerRequirement::None => {
                    let Some(domain) = RuneDomain::ALL
                        .into_iter()
                        .find(|&domain| resource.id == u32::from(runes.power(domain).0))
                    else {
                        return Ok(None);
                    };
                    power = PowerRequirement::OneOf {
                        amount: u32::try_from(eval.int(amount.index)?)?,
                        domains: vec![domain],
                    };
                }
                PaymentRef::AnyResource {
                    payer: None,
                    resources,
                    amount,
                } if power == PowerRequirement::None => {
                    let domains: Vec<_> = RuneDomain::ALL
                        .into_iter()
                        .filter(|&domain| {
                            resources
                                .iter()
                                .any(|resource| resource.id == u32::from(runes.power(domain).0))
                        })
                        .collect();
                    if domains.is_empty() || domains.len() != resources.len() {
                        return Ok(None);
                    }
                    power = PowerRequirement::OneOf {
                        amount: u32::try_from(eval.int(amount.index)?)?,
                        domains,
                    };
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Exhaust,
                    candidates,
                    count: [1, 1],
                    bind: None,
                } if !exhaust_source => {
                    exhaust_source = true;
                    let source = capture.origin.source;
                    available = self
                        .world()
                        .resolve_entity(source)
                        .is_some_and(|entity| entity.orientation == READY)
                        && eval.filter(candidates.index, source)?;
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::Move { destination },
                    candidates,
                    count: [1, 1],
                    bind: None,
                } if objects.is_none() => {
                    let actor = capture.origin.actor;
                    let source = capture.origin.source;
                    let banish = eval.zone(destination.index)?;
                    if self.zones().owned(actor, SeatZone::Banish) != Some(banish) {
                        return Ok(None);
                    }
                    let legal = self
                        .entity_zone(source)
                        .is_some_and(|zone| self.is_board_zone(zone))
                        && self.controller(source) == Some(actor)
                        && self.owner(source) == Some(actor)
                        && eval.filter(candidates.index, source)?;
                    available &= legal;
                    objects = Some(TriggerFeeObjects {
                        action: BANISH_SOURCE_TRIGGER_FEE,
                        candidates: legal.then_some(source).into_iter().collect(),
                    });
                }
                PaymentRef::Object {
                    action,
                    candidates,
                    count: [1, 1],
                    bind: None,
                } if objects.is_none()
                    && matches!(
                        action,
                        ObjectCostActionRef::Discard | ObjectCostActionRef::Destroy
                    ) =>
                {
                    let actor = capture.origin.actor;
                    let hand = self.zones().owned(actor, SeatZone::Hand);
                    let discard = matches!(action, ObjectCostActionRef::Discard);
                    let gear = pack_symbol(self.pack, "card_type", "gear");
                    let kind = if discard {
                        DISCARD_TRIGGER_FEE
                    } else {
                        DESTROY_TRIGGER_FEE
                    };
                    let mut legal = Vec::new();
                    for object in eval.host.entities() {
                        let eligible = if discard {
                            hand.is_some()
                                && self.entity_zone(object) == hand
                                && self.owner(object) == Some(actor)
                        } else {
                            self.entity_zone(object)
                                .is_some_and(|zone| self.is_board_zone(zone))
                                && self.controller(object) == Some(actor)
                                && gear.is_some_and(|kind| {
                                    self.has_card_type(object, kind) == Some(true)
                                })
                        };
                        if eligible && eval.filter(candidates.index, object)? {
                            legal.push(object);
                        }
                    }
                    available &= !legal.is_empty();
                    objects = Some(TriggerFeeObjects {
                        action: kind,
                        candidates: legal,
                    });
                }
                _ => return Ok(None),
            }
        }
        Ok(Some(TriggerFee {
            price: BoxCost {
                energy: energy.unwrap_or_default(),
                power,
            },
            exhaust_source,
            available,
            objects,
        }))
    }

    fn quote_trigger_fee(&self, capture: &CapturedTrigger, fee: &TriggerFee) -> Option<CostBundle> {
        if !fee.available {
            return None;
        }
        self.rules.deployment.legend_resources().quote_box(
            &self.rules.runes,
            self.world(),
            &self.resources,
            capture.origin.actor,
            &fee.price,
            SpendContext::from_priority(SpendPurpose::Other, self.turn.priority()),
        )
    }
}

fn fee_actions() -> [ActionSpec; 2] {
    [PAY_TRIGGER_FEE, SKIP_TRIGGER_FEE].map(|kind| ActionSpec {
        kind,
        ..ActionSpec::default()
    })
}
