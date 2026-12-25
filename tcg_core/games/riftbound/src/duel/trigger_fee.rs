//! Authenticated costs for optional triggered abilities.

use tcg_core::{
    observation::{ActionSpec, entity_visible_to},
    play::{CostBundle, PaymentFact},
};
use tcg_ir::{
    eval::EvalContext,
    play_spec::{ObjectCostActionRef, PaymentRef},
    vm::{Bindings, TargetBindings},
};

use super::*;
use crate::{
    legend_resources::{LegendResourceAction, SpendContext, SpendPurpose},
    resources::{BoxCost, PowerRequirement, RuneDomain},
    setup::READY,
    spells::{CONTINUE_SPELL_PAYMENT, SpellResourceOption},
    turn::EXHAUSTED,
};

pub const PAY_TRIGGER_FEE: u16 = 0x280;
pub const SKIP_TRIGGER_FEE: u16 = 0x281;
pub const DISCARD_TRIGGER_FEE: u16 = 0x2d2;
pub const DESTROY_TRIGGER_FEE: u16 = 0x2d3;
pub const REMOVE_BUFF_TRIGGER_FEE: u16 = 0x2d6;
pub const RETURN_TRIGGER_FEE: u16 = 0x2d7;
pub const REMOVE_EMPOWER_TRIGGER_FEE: u16 = 0x2d8;
pub const BANISH_SOURCE_TRIGGER_FEE: u16 = 0x2b3;
const EXHAUST_SOURCE: u16 = 0x39;
const RECYCLE_SOURCE: u16 = 0x3a;
const BURN_TOP: u16 = 0x3b;

struct TriggerFee {
    experience: Option<(tcg_core::play::ResourceId, u32)>,
    price: BoxCost,
    exhaust_source: bool,
    available: bool,
    objects: Option<TriggerFeeObjects>,
}

struct TriggerFeeObjects {
    action: u16,
    count: u16,
    candidates: Vec<EntityRef>,
}

#[derive(Clone)]
pub(super) struct TriggerFeeBallot {
    request: NonZeroU32,
    index: usize,
    capture: CapturedTrigger,
    payable: bool,
    resources: Option<Vec<SpellResourceOption>>,
}

#[derive(Clone)]
pub(super) struct TriggerObjectFeeBallot {
    request: NonZeroU32,
    index: usize,
    count: u16,
    capture: CapturedTrigger,
    announcement: Announcement,
    deflect: u16,
    actions: Vec<ActionSpec>,
}

impl TriggerObjectFeeBallot {
    pub(super) fn capture(&self) -> &CapturedTrigger {
        &self.capture
    }

    pub(super) fn selected_targets(&self) -> impl Iterator<Item = EntityRef> + '_ {
        self.announcement.targets.values().flatten().copied()
    }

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
    pub(super) fn capture(&self) -> &CapturedTrigger {
        &self.capture
    }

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
        let payable = self.can_fund_trigger_fee(&capture, &fee)?
            && (!capture.has_declaration() || self.has_minimum_trigger_targets(&capture)?);
        // An obligatory source cost has no decline ballot. Recheck the
        // incarnation after earlier members of the trigger group have paid.
        if !capture.optional {
            if !payable {
                self.remove_unavailable_trigger(index)?;
                return Ok(None);
            }
            let object =
                fee.objects
                    .as_ref()
                    .and_then(|objects| match objects.candidates.as_slice() {
                        [only] if objects.action == RECYCLE_SOURCE => {
                            Some((objects.action, vec![*only]))
                        }
                        _ => None,
                    });
            let announcement = Announcement {
                accepted: true,
                targets: TargetBindings::new(),
                payment: None,
            };
            return match self.commit_trigger_fee(index, announcement, 0, object)? {
                TriggerTargetSubmission::Finished { .. } => Ok(None),
                TriggerTargetSubmission::Choice(prompt) => Ok(Some(prompt)),
            };
        }
        if fee.price.energy == 0
            && fee.price.power == PowerRequirement::None
            && capture.has_declaration()
            && self
                .rules
                .triggers
                .declaration(&capture)?
                .targets
                .is_empty()
            && let Some(objects) = fee.objects.filter(|objects| match objects.action {
                REMOVE_BUFF_TRIGGER_FEE | REMOVE_EMPOWER_TRIGGER_FEE => {
                    !fee.exhaust_source && objects.count == 1
                }
                DISCARD_TRIGGER_FEE => {
                    objects.count == 1
                        && fee.exhaust_source
                        && self.entity_zone(capture.origin.source)
                            == self.zones().owned(capture.origin.actor, SeatZone::Legend)
                }
                _ => false,
            })
        {
            if !payable {
                self.remove_unavailable_trigger(index)?;
                return Ok(None);
            }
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
            resources: None,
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
        if let Some(resources) = &ballot.resources {
            let choice = *resources.get(option).ok_or(BallotError::InvalidOption)?;
            let observer = &self.entry.observers[usize::from(chooser.index())];
            let expected = trigger_resource_action(choice);
            let actual = observer
                .observe_view()
                .candidates
                .and_then(|options| options.get(option))
                .ok_or(BallotError::StaleProjection)?;
            if !observer.is_current(self.world())
                || actual.kind != expected.kind
                || actual.flags != expected.flags
                || actual.cost_ref != expected.cost_ref
                || actual.aux != expected.aux
                || actual
                    .subject
                    .and_then(|handle| observer.resolve_handle(self.world(), handle))
                    != expected.subject
                || actual.subject.is_some() != expected.subject.is_some()
                || actual
                    .target
                    .and_then(|handle| observer.resolve_handle(self.world(), handle))
                    != expected.target
                || actual.target.is_some() != expected.target.is_some()
            {
                return Err(BallotError::StaleProjection.into());
            }
            return match choice {
                SpellResourceOption::Activate(action) => {
                    self.activate_trigger_resource(index, action)
                }
                SpellResourceOption::Continue => self.finish_trigger_fee_election(index, true),
            };
        }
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
        let accept = expected == PAY_TRIGGER_FEE;
        if accept && let Some(prompt) = self.publish_trigger_resources(index, false)? {
            return Ok(TriggerTargetSubmission::Choice(prompt));
        }
        self.finish_trigger_fee_election(index, accept)
    }

    fn finish_trigger_fee_election(
        &mut self,
        index: usize,
        accept: bool,
    ) -> Result<TriggerTargetSubmission> {
        let capture = &self.pending_triggers[index];
        let chooser = capture.chooser;
        if accept
            && capture.has_declaration()
            && !self.rules.triggers.declaration(capture)?.targets.is_empty()
        {
            if matches!(self.rules.triggers.declaration(capture)?.targets.as_slice(),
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

    fn trigger_resources(
        &self,
        capture: &CapturedTrigger,
        fee: &TriggerFee,
    ) -> Result<Vec<LegendResourceAction>> {
        let actor = capture.origin.actor;
        if actor != capture.chooser {
            return Ok(Vec::new());
        }
        let board = DeploymentBoard {
            board: &self.board,
            fields: self.battlefield_control(),
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let spending = SpendContext::from_priority(SpendPurpose::Other, self.turn.priority());
        let legends = self.rules.deployment.legend_resources();
        let mut actions = legends.payment_options(self.world(), actor, &board, Some(spending))?;
        actions.retain(|&action| {
            legends.useful(
                self.world(),
                action,
                fee.price.energy > 0,
                fee.price.power != PowerRequirement::None,
            )
        });
        Ok(legends.expand_amounts(
            self.world(),
            &self.resources,
            actor,
            spending.during_showdown,
            actions,
            false,
        ))
    }

    fn can_fund_trigger_fee(&self, capture: &CapturedTrigger, fee: &TriggerFee) -> Result<bool> {
        if !fee.available {
            return Ok(false);
        }
        if self
            .quote_trigger_fee(capture, fee, &self.resources)
            .is_some()
        {
            return Ok(true);
        }
        let activations = self.trigger_resources(capture, fee)?;
        if activations.is_empty() {
            return Ok(false);
        }
        let actor = capture.origin.actor;
        let legends = self.rules.deployment.legend_resources();
        let Some(preview) =
            legends.preview_credits(self.world(), &self.resources, actor, &activations)?
        else {
            return Ok(false);
        };
        let board = DeploymentBoard {
            board: &self.board,
            fields: self.battlefield_control(),
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        Ok(self.quote_trigger_fee(capture, fee, &preview).is_some()
            || legends
                .preview_exchange(
                    self.world(),
                    &preview,
                    actor,
                    &board,
                    self.turn.priority().showdown().is_some(),
                    &activations,
                    |_, pools| self.quote_trigger_fee(capture, fee, pools),
                )?
                .is_some())
    }

    fn publish_trigger_resources(
        &mut self,
        index: usize,
        continuing: bool,
    ) -> Result<Option<PriorityPrompt>> {
        let capture = self.pending_triggers[index].clone();
        let actor = capture.origin.actor;
        let fee = self
            .resource_trigger_fee(&capture)?
            .ok_or(BallotError::StaleRequest)?;
        let mut resources: Vec<_> = self
            .trigger_resources(&capture, &fee)?
            .into_iter()
            .map(SpellResourceOption::Activate)
            .collect();
        if resources.is_empty() && !continuing {
            return Ok(None);
        }
        let payable = self
            .quote_trigger_fee(&capture, &fee, &self.resources)
            .is_some();
        if payable {
            resources.push(SpellResourceOption::Continue);
        }
        if resources.is_empty() {
            return Err(BallotError::StaleProjection.into());
        }
        let actions: Vec<_> = resources
            .iter()
            .copied()
            .map(trigger_resource_action)
            .collect();
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        let ballot = TriggerFeeBallot {
            request,
            index,
            capture,
            payable,
            resources: Some(resources),
        };
        let prompt = ballot.prompt();
        self.projected_choice = ProjectedChoice::TriggerFee(Box::new(ballot));
        Ok(Some(prompt))
    }

    fn activate_trigger_resource(
        &mut self,
        index: usize,
        action: LegendResourceAction,
    ) -> Result<TriggerTargetSubmission> {
        let mut next = self.clone();
        let actor = next.pending_triggers[index].chooser;
        next.add_trigger_resource(actor, action)?;
        let prompt = next
            .publish_trigger_resources(index, true)?
            .ok_or(BallotError::StaleRequest)?;
        *self = next;
        Ok(TriggerTargetSubmission::Choice(prompt))
    }

    pub(super) fn has_only_object_trigger_cost(&self, capture: &CapturedTrigger) -> Result<bool> {
        Ok(self.resource_trigger_fee(capture)?.is_some_and(|fee| {
            fee.objects.is_some()
                && fee.price.energy == 0
                && fee.price.power == PowerRequirement::None
        }))
    }

    pub(super) fn deflect_resources(
        &self,
        capture: &CapturedTrigger,
    ) -> Result<Vec<LegendResourceAction>> {
        self.trigger_resources(
            capture,
            &TriggerFee {
                experience: None,
                price: BoxCost {
                    energy: 0,
                    power: PowerRequirement::OneOf {
                        amount: 1,
                        domains: crate::resources::DomainList::ALL,
                    },
                },
                exhaust_source: false,
                available: true,
                objects: None,
            },
        )
    }

    pub(super) fn add_trigger_resource(
        &mut self,
        actor: SeatId,
        action: LegendResourceAction,
    ) -> Result<()> {
        let prior = self.pre_resource_snapshot(action.source);
        let board = DeploymentBoard {
            board: &self.board,
            fields: &self.fields[..self.field_count()],
            services: BoardServices {
                history: self.turn.history(),
                resources: None,
                facts: &self.facts,
            },
        };
        let added = self.rules.deployment.legend_resources().commit_activation(
            &mut self.entry.world,
            &mut self.resources,
            actor,
            action,
            &board,
            self.turn.priority().showdown().is_some(),
        )?;
        self.capture_resource_activation(&added, prior)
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
            if objects.candidates.len() < usize::from(objects.count) {
                return Err(BallotError::StaleRequest.into());
            }
            if objects.action == BURN_TOP {
                return self.commit_trigger_fee(
                    index,
                    announcement,
                    deflect,
                    Some((BURN_TOP, vec![objects.candidates[0]])),
                );
            }
            if objects.action == BANISH_SOURCE_TRIGGER_FEE {
                return self.commit_trigger_fee(
                    index,
                    announcement,
                    deflect,
                    Some((objects.action, vec![capture.origin.source])),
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
        let count = objects.count;
        let mut actions = objects
            .candidates
            .into_iter()
            .map(|object| ActionSpec {
                kind: objects.action,
                subject: Some(object),
                ..ActionSpec::default()
            })
            .collect::<Vec<_>>();
        if may_decline && count == 1 {
            actions.push(ActionSpec {
                kind: SKIP_TRIGGER_FEE,
                ..ActionSpec::default()
            });
        }
        let schema = if count > 1 {
            ChoiceSchema::Set {
                min: count,
                max: count,
            }
        } else {
            ChoiceSchema::Option
        };
        self.rebuild_observers(Some(ProjectionBallot {
            active: capture.chooser,
            schema,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        let ballot = TriggerObjectFeeBallot {
            request,
            index,
            count,
            capture,
            announcement,
            deflect,
            actions,
        };
        let prompt = ballot.prompt();
        self.projected_choice = ProjectedChoice::TriggerObjectFee(Box::new(ballot));
        Ok(prompt)
    }

    pub fn submit_trigger_object_fees(
        &mut self,
        chooser: SeatId,
        request: NonZeroU32,
        options: &[u16],
    ) -> Result<TriggerTargetSubmission> {
        let ballot = self
            .trigger_object_fee_ballot()
            .filter(|ballot| ballot.request == request && ballot.count > 1)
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
        if options.len() != usize::from(ballot.count)
            || options.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(BallotError::InvalidOption.into());
        }
        let observer = &self.entry.observers[usize::from(chooser.index())];
        if !observer.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let mut selected = Vec::with_capacity(options.len());
        let mut action_kind = None;
        for &raw in options {
            let index = usize::from(raw);
            let action = ballot
                .actions
                .get(index)
                .ok_or(BallotError::InvalidOption)?;
            let candidate = observer
                .observe_view()
                .candidates
                .and_then(|candidates| candidates.get(index))
                .filter(|candidate| candidate.kind == action.kind)
                .ok_or(BallotError::StaleProjection)?;
            let object = candidate
                .subject
                .and_then(|handle| observer.resolve_handle(self.world(), handle))
                .filter(|object| action.subject == Some(*object))
                .ok_or(BallotError::StaleProjection)?;
            action_kind = Some(action.kind);
            selected.push(object);
        }
        self.commit_trigger_fee(
            ballot.index,
            ballot.announcement.clone(),
            ballot.deflect,
            Some((action_kind.ok_or(BallotError::InvalidOption)?, selected)),
        )
    }

    pub fn submit_trigger_object_fee(
        &mut self,
        chooser: SeatId,
        response: PriorityResponse,
    ) -> Result<TriggerTargetSubmission> {
        let ballot = self
            .trigger_object_fee_ballot()
            .filter(|ballot| ballot.request == response.request && ballot.count == 1)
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
            Some((action.kind, vec![selected])),
        )
    }

    fn commit_trigger_fee(
        &mut self,
        index: usize,
        mut announcement: Announcement,
        deflect: u16,
        object: Option<(u16, Vec<EntityRef>)>,
    ) -> Result<TriggerTargetSubmission> {
        let capture = self.pending_triggers[index].clone();
        let chooser = capture.chooser;
        let mut paid_state = None;
        if object.is_none() {
            let mut payment_plan = None;
            if announcement.accepted {
                let fee = self
                    .resource_trigger_fee(&capture)?
                    .ok_or(BallotError::StaleRequest)?;
                if fee.objects.is_some() {
                    return Err(BallotError::InvalidOption.into());
                }
                let costs = self
                    .quote_trigger_fee(&capture, &fee, &self.resources)
                    .ok_or(BallotError::StaleRequest)?;
                payment_plan = Some((fee, costs));
                announcement.payment = Some(tcg_core::play::PaymentReceipt::default());
            } else {
                announcement.payment = None;
            }
            let mut prepared =
                self.rules
                    .triggers
                    .prepare(capture.clone(), &self.view(), announcement)?;
            let mut exhausted = None;
            if let Some((fee, costs)) = payment_plan {
                let source = capture.origin.source;
                if fee.exhaust_source && self.entry.world.resolve_entity(source).is_none() {
                    return Err(BallotError::StaleRequest.into());
                }
                let paid = if deflect == 0 {
                    let mut paid = self.rules.runes.pay_trigger_cost(
                        &mut self.entry.world,
                        &mut self.resources,
                        capture.origin.actor,
                        source,
                        &costs,
                    )?;
                    if fee.exhaust_source {
                        self.entry.world.set_orientation(source.entity, EXHAUSTED)?;
                        paid.stages[0].insert(
                            0,
                            PaymentFact::Objects {
                                action: EXHAUST_SOURCE,
                                selected: vec![source],
                            },
                        );
                    }
                    paid
                } else {
                    let mut world = self.entry.world.clone();
                    let mut pools = self.resources.clone();
                    let mut paid = self.rules.runes.pay_trigger_cost(
                        &mut world,
                        &mut pools,
                        capture.origin.actor,
                        source,
                        &costs,
                    )?;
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
                    self.entry.world = world;
                    self.resources = pools;
                    paid
                };
                if let Some(prepared) = &mut prepared {
                    prepared.payment = Some(paid);
                }
                if fee.exhaust_source {
                    exhausted = Some((chooser, source));
                }
            }
            let chain = self.finish_prepared_trigger(index, prepared)?;
            if let Some((actor, source)) = exhausted {
                self.capture_orientation_change(actor, source)?;
            }
            self.projected_choice = ProjectedChoice::None;
            return self.finish_targeted_trigger(chain);
        }
        announcement.payment = if announcement.accepted {
            let fee = self
                .resource_trigger_fee(&capture)?
                .ok_or(BallotError::StaleRequest)?;
            match (&fee.objects, &object) {
                (None, None) => {}
                (Some(objects), Some((action, selected)))
                    if objects.action == *action
                        && selected.len() == usize::from(objects.count)
                        && selected.iter().enumerate().all(|(i, item)| {
                            objects.candidates.contains(item) && !selected[..i].contains(item)
                        }) => {}
                _ => return Err(BallotError::InvalidOption.into()),
            }
            let costs = self
                .quote_trigger_fee(&capture, &fee, &self.resources)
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
            if let Some((action, ref selected)) = object {
                paid.stages[0].push(PaymentFact::Objects {
                    action,
                    selected: selected.clone(),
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
                BURN_TOP => {
                    next.take_cards(actor, DeckAction::Burn, 1)?;
                }
                DISCARD_TRIGGER_FEE => {
                    let trash = next
                        .zones()
                        .owned(actor, SeatZone::Trash)
                        .ok_or(BallotError::WrongSeat)?;
                    next.discard_hand_cards(actor, &selected, trash)?;
                }
                DESTROY_TRIGGER_FEE => {
                    let prepared = prepared.ok_or(MatchError::InvalidTriggerChoice)?;
                    let result = next.begin_trigger_cost_death(index, prepared, &selected)?;
                    *self = next;
                    return Ok(result);
                }
                RETURN_TRIGGER_FEE => {
                    let hand = next
                        .rules
                        .symbols
                        .zone_hand
                        .ok_or(MatchError::MissingSymbol("hand"))?;
                    next.return_to_owners(actor, &selected, hand)?;
                }
                RECYCLE_SOURCE => {
                    let deck = next
                        .rules
                        .symbols
                        .zone_deck
                        .ok_or(MatchError::MissingSymbol("deck"))?;
                    next.return_to_owners(actor, &selected, deck)?;
                }
                BANISH_SOURCE_TRIGGER_FEE => {
                    let banish = next
                        .rules
                        .symbols
                        .zone_banish
                        .ok_or(MatchError::MissingSymbol("banish"))?;
                    next.return_to_owners(actor, &selected, banish)?;
                }
                REMOVE_BUFF_TRIGGER_FEE => {
                    next.spend_unit_buff(selected[0])?;
                }
                REMOVE_EMPOWER_TRIGGER_FEE => {
                    let counter = next.rules.showdown_members.empowered_counter();
                    next.set_board_counter(actor, selected[0], counter, 0)?;
                }
                _ => return Err(BallotError::InvalidOption.into()),
            }
            let chain = next.finish_prepared_trigger(index, prepared)?;
            next.projected_choice = ProjectedChoice::None;
            let result = next.finish_targeted_trigger(chain)?;
            if action == REMOVE_BUFF_TRIGGER_FEE
                && let Some(item) = chain
            {
                next.settle_buff_payment(item, actor)?;
            }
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
        if !capture.payment_required {
            return Ok(None);
        }
        if let Some((resource, amount)) = capture.reflexive_fee() {
            let runes = &self.rules.runes;
            let price = if resource == u32::from(runes.energy().0) {
                BoxCost {
                    energy: amount,
                    power: PowerRequirement::None,
                }
            } else {
                let Some(domain) = RuneDomain::ALL
                    .into_iter()
                    .find(|&domain| resource == u32::from(runes.power(domain).0))
                else {
                    return Ok(None);
                };
                BoxCost {
                    energy: 0,
                    power: PowerRequirement::OneOf {
                        amount,
                        domains: crate::resources::DomainList::single(domain),
                    },
                }
            };
            return Ok(Some(TriggerFee {
                experience: None,
                price,
                exhaust_source: false,
                available: true,
                objects: None,
            }));
        }
        if !capture.has_declaration() {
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
        let mut experience = None;
        let mut power = PowerRequirement::None;
        let mut exhaust_source = false;
        let mut available = true;
        let mut objects = None;
        for payment in &stage.payments {
            match payment {
                PaymentRef::Resource {
                    payer,
                    resource,
                    amount,
                } if resource.name == "experience" && experience.is_none() => {
                    if let Some(payer) = payer
                        && eval.player(payer.index)? != capture.origin.actor
                    {
                        return Ok(None);
                    }
                    experience = Some((
                        tcg_core::play::ResourceId(u8::try_from(resource.id)?),
                        u32::try_from(eval.int(amount.index)?)?,
                    ));
                }
                PaymentRef::Resource {
                    payer,
                    resource,
                    amount,
                } if resource.id == u32::from(runes.energy().0) && energy.is_none() => {
                    if let Some(payer) = payer
                        && eval.player(payer.index)? != capture.origin.actor
                    {
                        return Ok(None);
                    }
                    energy = Some(u32::try_from(eval.int(amount.index)?)?);
                }
                PaymentRef::Resource {
                    payer,
                    resource,
                    amount,
                } if power == PowerRequirement::None => {
                    if let Some(payer) = payer
                        && eval.player(payer.index)? != capture.origin.actor
                    {
                        return Ok(None);
                    }
                    let Some(domain) = RuneDomain::ALL
                        .into_iter()
                        .find(|&domain| resource.id == u32::from(runes.power(domain).0))
                    else {
                        return Ok(None);
                    };
                    power = PowerRequirement::OneOf {
                        amount: u32::try_from(eval.int(amount.index)?)?,
                        domains: crate::resources::DomainList::single(domain),
                    };
                }
                PaymentRef::AnyResource {
                    payer,
                    resources,
                    amount,
                } if power == PowerRequirement::None => {
                    if let Some(payer) = payer
                        && eval.player(payer.index)? != capture.origin.actor
                    {
                        return Ok(None);
                    }
                    let domains: crate::resources::DomainList = RuneDomain::ALL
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
                    available &= self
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
                    let to = eval.zone_for_candidate(destination.index, source)?;
                    if self
                        .owner(source)
                        .and_then(|owner| self.zones().owned(owner, SeatZone::Hand))
                        == Some(to)
                    {
                        let mut legal = Vec::new();
                        for object in eval.host.entities() {
                            if self
                                .entity_zone(object)
                                .is_some_and(|zone| self.is_board_zone(zone))
                                && self.controller(object) == Some(actor)
                                && eval.filter(candidates.index, object)?
                                && self
                                    .owner(object)
                                    .and_then(|owner| self.zones().owned(owner, SeatZone::Hand))
                                    == Some(eval.zone_for_candidate(destination.index, object)?)
                            {
                                legal.push(object);
                            }
                        }
                        available &= !legal.is_empty();
                        objects = Some(TriggerFeeObjects {
                            action: RETURN_TRIGGER_FEE,
                            count: 1,
                            candidates: legal,
                        });
                        continue;
                    }
                    if !capture.optional
                        && capture.last_known.is_some()
                        && self.zones().owned(actor, SeatZone::Deck) == Some(to)
                    {
                        let mut legal = Vec::new();
                        if let Some(arrived) = self.world().bind_entity(source.entity)
                            && self.world().same_object(arrived, source)
                            && self.owner(arrived) == Some(actor)
                            && self.entity_zone(arrived)
                                == self.zones().owned(actor, SeatZone::Trash)
                            && eval.filter(candidates.index, arrived)?
                        {
                            legal.push(arrived);
                        }
                        available &= !legal.is_empty();
                        objects = Some(TriggerFeeObjects {
                            action: RECYCLE_SOURCE,
                            count: 1,
                            candidates: legal,
                        });
                        continue;
                    }
                    if self.zones().owned(actor, SeatZone::Trash) == Some(to) {
                        // Burn as a cost must already be payable. Never offer a
                        // hidden object ballot or burn out to finance a fee.
                        let deck = self
                            .zones()
                            .owned(actor, SeatZone::Deck)
                            .ok_or(BallotError::WrongSeat)?;
                        let top = self
                            .world()
                            .members(deck)
                            .and_then(|cards| cards.first())
                            .and_then(|&id| self.world().bind_entity(id));
                        let mut legal = Vec::new();
                        if let Some(card) = top
                            && eval.filter(candidates.index, card)?
                        {
                            legal.push(card);
                        }
                        available &= !legal.is_empty();
                        objects = Some(TriggerFeeObjects {
                            action: BURN_TOP,
                            count: 1,
                            candidates: legal,
                        });
                        continue;
                    }
                    if self.zones().owned(actor, SeatZone::Banish) != Some(to) {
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
                        count: 1,
                        candidates: legal.then_some(source).into_iter().collect(),
                    });
                }
                PaymentRef::Object {
                    action,
                    candidates,
                    count: [min, max],
                    bind: None,
                } if objects.is_none()
                    && min == max
                    && *min >= 1
                    && (*min == 1 || matches!(action, ObjectCostActionRef::Destroy))
                    && matches!(
                        action,
                        ObjectCostActionRef::Discard | ObjectCostActionRef::Destroy
                    ) =>
                {
                    let actor = capture.origin.actor;
                    let hand = self.zones().owned(actor, SeatZone::Hand);
                    let discard = matches!(action, ObjectCostActionRef::Discard);
                    let permanents = [
                        self.rules.symbols.card_type_unit,
                        self.rules.symbols.card_type_gear,
                    ];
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
                                && permanents
                                    .iter()
                                    .flatten()
                                    .any(|&kind| self.has_card_type(object, kind) == Some(true))
                        };
                        if eligible && eval.filter(candidates.index, object)? {
                            legal.push(object);
                        }
                    }
                    available &= legal.len() >= usize::from(*min);
                    objects = Some(TriggerFeeObjects {
                        action: kind,
                        count: *min,
                        candidates: legal,
                    });
                }
                PaymentRef::Object {
                    action: ObjectCostActionRef::RemoveCounter { counter, amount },
                    candidates,
                    count: [1, 1],
                    bind: None,
                } if objects.is_none()
                    && (Some(counter.id) == self.rules.symbols.ctr_buff
                        || Some(counter.id) == self.rules.symbols.ctr_empowered)
                    && eval.int(amount.index)? == 1 =>
                {
                    let actor = capture.origin.actor;
                    let is_empower =
                        Some(counter.id) == self.rules.symbols.ctr_empowered;
                    let legend_zone = self.zones().owned(actor, SeatZone::Legend);
                    let mut legal = Vec::new();
                    for object in eval.host.entities() {
                        let eligible = self.entity_zone(object).is_some_and(|zone| {
                            self.is_board_zone(zone) || (is_empower && legend_zone == Some(zone))
                        }) && self.controller(object) == Some(actor)
                            && eval.host.counter(object, counter.id).unwrap_or_default() > 0
                            && entity_visible_to(
                                self.world(),
                                capture.chooser,
                                object,
                                |seat, card, location, zone| {
                                    self.private_visibility(seat, card, location, zone)
                                },
                            );
                        if eligible && eval.filter(candidates.index, object)? {
                            legal.push(object);
                        }
                    }
                    available &= !legal.is_empty();
                    objects = Some(TriggerFeeObjects {
                        action: if is_empower {
                            REMOVE_EMPOWER_TRIGGER_FEE
                        } else {
                            REMOVE_BUFF_TRIGGER_FEE
                        },
                        count: 1,
                        candidates: legal,
                    });
                }
                _ => return Ok(None),
            }
        }
        Ok(Some(TriggerFee {
            experience,
            price: BoxCost {
                energy: energy.unwrap_or_default(),
                power,
            },
            exhaust_source,
            available,
            objects,
        }))
    }

    fn quote_trigger_fee(
        &self,
        capture: &CapturedTrigger,
        fee: &TriggerFee,
        pools: &ResourcePools,
    ) -> Option<CostBundle> {
        if !fee.available {
            return None;
        }
        let mut cost = self.rules.deployment.legend_resources().quote_box(
            &self.rules.runes,
            self.world(),
            pools,
            capture.origin.actor,
            &fee.price,
            SpendContext::from_priority(SpendPurpose::Other, self.turn.priority()),
        )?;
        if let Some((resource, amount)) = fee.experience {
            let payer = capture.origin.actor;
            if pools.amount(payer, resource)? < amount {
                return None;
            }
            cost.stages
                .first_mut()?
                .push(tcg_core::play::Payment::Spend {
                    payer,
                    resource,
                    amount,
                });
        }
        Some(cost)
    }
}

fn fee_actions() -> [ActionSpec; 2] {
    [PAY_TRIGGER_FEE, SKIP_TRIGGER_FEE].map(|kind| ActionSpec {
        kind,
        ..ActionSpec::default()
    })
}

fn trigger_resource_action(choice: SpellResourceOption) -> ActionSpec {
    match choice {
        SpellResourceOption::Activate(action) => action.projection(),
        SpellResourceOption::Continue => ActionSpec {
            kind: CONTINUE_SPELL_PAYMENT,
            ..ActionSpec::default()
        },
    }
}
