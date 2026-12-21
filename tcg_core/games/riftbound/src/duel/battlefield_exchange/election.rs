//! Protected announcement of an optional battlefield-source exchange.

use tcg_core::{
    observation::ActionSpec,
    play::{
        self, CostBundle, Payment, PaymentContext, PlayError, PlayPolicy, TargetSelection,
        TargetSpec, TriggerPaymentRequest,
    },
};
use tcg_ir::{
    ArchivedCellValue,
    eval::EvalContext,
    play_spec::{ObjectCostActionRef, PaymentRef},
    trigger_spec::TriggerSpecRef,
    vm::{Bindings, TargetBindings, VmValue},
};
use tcg_pack::{Opcode, symbol_tag};

use crate::{setup::READY, turn::EXHAUSTED};

use super::super::*;

pub const ACCEPT_BATTLEFIELD_EXCHANGE: u16 = 0x22e;
pub const DECLINE_BATTLEFIELD_EXCHANGE: u16 = 0x22f;

const ACTIONS: [ActionSpec; 2] = [
    ActionSpec {
        kind: ACCEPT_BATTLEFIELD_EXCHANGE,
        subject: None,
        target: None,
        aux: 0,
        flags: 0,
        cost_ref: 0,
    },
    ActionSpec {
        kind: DECLINE_BATTLEFIELD_EXCHANGE,
        subject: None,
        target: None,
        aux: 0,
        flags: 0,
        cost_ref: 0,
    },
];
const SELF_EXHAUST: u16 = 0x39;

#[derive(Clone)]
pub(in crate::duel) struct ExchangeElection {
    request: NonZeroU32,
    index: usize,
    capture: CapturedTrigger,
}

impl ExchangeElection {
    pub(in crate::duel) fn capture(&self) -> &CapturedTrigger {
        &self.capture
    }

    fn actor(&self) -> SeatId {
        self.capture.chooser
    }

    pub(in crate::duel) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::BattlefieldExchangeElection {
            request: self.request,
            actor: self.actor(),
        }
    }

    pub(in crate::duel) fn visible_request(
        &self,
        seat: SeatId,
        observer: &ObservationCache,
        world: &WorldState,
    ) -> Option<NonZeroU32> {
        (seat == self.actor() && observer.is_current(world)).then_some(self.request)
    }
}

pub(in crate::duel) fn is_exchange_trigger(op: u16, spec: &TriggerSpecRef<'_>) -> Result<bool> {
    let [index] = spec.body.as_slice() else {
        return Ok(false);
    };
    let program = spec.program();
    if program.opcode(*index)? != Opcode::DialectOp {
        return Ok(false);
    }
    Ok(program.instruction_fields(*index)?.iter().any(|field| {
        field.key.to_native() == symbol_tag("op_id")
            && matches!(&field.value, ArchivedCellValue::Unsigned(id) if id.to_native() == u64::from(op))
    }))
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(in crate::duel) fn exchange_election(&self) -> Option<&ExchangeElection> {
        if self.turn.priority().window() != Window::PlacingTriggers {
            return None;
        }
        match &self.projected_choice {
            ProjectedChoice::ExchangeElection(ballot) => Some(ballot),
            _ => None,
        }
    }

    pub(in crate::duel) fn open_sole_exchange_trigger(&mut self) -> Result<Option<PriorityPrompt>> {
        if self.rules.battlefield_exchange_op.is_none() {
            return Ok(None);
        }
        let (index, actor) = {
            let mut choices = self.trigger_placement_options();
            let Some(index) = choices.next() else {
                return Ok(None);
            };
            if choices.next().is_some() {
                return Ok(None);
            }
            (index, self.pending_triggers[index].chooser)
        };
        self.open_exchange_trigger(actor, index)
    }

    pub fn open_exchange_trigger(
        &mut self,
        chooser: SeatId,
        index: usize,
    ) -> Result<Option<PriorityPrompt>> {
        if let Some(ballot) = self.exchange_election() {
            if chooser != ballot.actor() || index != ballot.index {
                return Err(BallotError::StaleRequest.into());
            }
            return Ok(Some(ballot.prompt()));
        }
        if !matches!(
            self.projected_choice,
            ProjectedChoice::None | ProjectedChoice::External
        ) || self.turn.priority().window() != Window::PlacingTriggers
            || !self
                .trigger_placement_options()
                .any(|candidate| candidate == index)
            || self.pending_triggers[index].chooser != chooser
        {
            return Err(BallotError::StaleRequest.into());
        }
        let capture = self.pending_triggers[index].clone();
        let Some(op) = self.rules.battlefield_exchange_op else {
            return Ok(None);
        };
        let spec = self.rules.triggers.declaration(&capture)?;
        if !is_exchange_trigger(op, spec)? {
            return Ok(None);
        }
        let Some(_) = self.exchange_cost(&capture, spec)? else {
            self.remove_unavailable_trigger(index)?;
            return Ok(None);
        };
        let ballot = ExchangeElection {
            request: self.next_priority_request()?,
            index,
            capture,
        };
        self.rebuild_observers(Some(ProjectionBallot {
            active: chooser,
            schema: ChoiceSchema::Option,
            actions: &ACTIONS,
        }))?;
        self.priority_sequence = ballot.request.get();
        let prompt = ballot.prompt();
        self.projected_choice = ProjectedChoice::ExchangeElection(ballot);
        Ok(Some(prompt))
    }

    pub fn submit_exchange_trigger(
        &mut self,
        chooser: SeatId,
        response: PriorityResponse,
    ) -> Result<TriggerTargetSubmission> {
        let ballot = self.exchange_election().ok_or(BallotError::StaleRequest)?;
        if chooser != ballot.actor() {
            return Err(BallotError::WrongSeat.into());
        }
        if response.request != ballot.request
            || self.pending_triggers.get(ballot.index) != Some(&ballot.capture)
        {
            return Err(BallotError::StaleRequest.into());
        }
        let index = ballot.index;
        let observer = &self.entry.observers[usize::from(chooser.index())];
        if !observer.is_current(&self.entry.world) {
            return Err(BallotError::StaleProjection.into());
        }
        let option = usize::from(response.option);
        let expected = ACTIONS.get(option).ok_or(BallotError::InvalidOption)?.kind;
        if observer
            .observe_view()
            .candidates
            .and_then(|choices| choices.get(option))
            .map(|candidate| candidate.kind)
            != Some(expected)
        {
            return Err(BallotError::StaleProjection.into());
        }

        let capture = ballot.capture.clone();
        let spec = self.rules.triggers.declaration(&capture)?;
        let cost = self
            .exchange_cost(&capture, spec)?
            .ok_or(BallotError::StaleRequest)?;
        let actor = capture.origin.actor;
        let source = capture.origin.source;
        let accept = expected == ACCEPT_BATTLEFIELD_EXCHANGE;
        let mut paid_world = None;
        let payment = if accept {
            cost.map(|(filter, costs)| {
                let mut world = self.entry.world.clone();
                let mut pools = self.resources.clone();
                let payment = play::pay_trigger_payment(
                    &mut world,
                    &mut pools,
                    &SelfExhaust {
                        actor,
                        source,
                        filter,
                    },
                    &TriggerPaymentRequest {
                        actor,
                        source,
                        targets: &[],
                        costs: &costs,
                    },
                )?;
                paid_world = Some((world, pools));
                Ok::<_, PlayError>(payment)
            })
            .transpose()?
        } else {
            None
        };
        let prepared = self.rules.triggers.prepare(
            capture,
            &self.view(),
            Announcement {
                accepted: accept,
                targets: TargetBindings::new(),
                payment,
            },
        )?;
        let chain = self.finish_prepared_trigger(index, prepared)?;
        if let Some((world, pools)) = paid_world {
            self.entry.world = world;
            self.resources = pools;
            self.capture_orientation_change(actor, source)?;
        }
        self.projected_choice = ProjectedChoice::None;
        self.finish_targeted_trigger(chain)
    }

    fn exchange_cost(
        &self,
        capture: &CapturedTrigger,
        spec: &TriggerSpecRef<'_>,
    ) -> Result<Option<Option<(u32, CostBundle)>>> {
        if !spec.optional
            || !spec.targets.is_empty()
            || spec.zone_target.is_some()
            || spec.player_target.is_some()
        {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        let [VmValue::Zone(site)] = capture.captures.as_slice() else {
            return Err(MatchError::InvalidTriggerChoice.into());
        };
        if !self.zones().fields.contains(site) {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        let Some(cost) = &spec.finalization_cost else {
            return Ok(self
                .battlefield_exchange
                .has_live_history(&self.entry.world, self.zones(), *site)
                .then_some(None));
        };
        let [stage] = cost.stages.as_slice() else {
            return Err(MatchError::InvalidTriggerChoice.into());
        };
        let [
            PaymentRef::Object {
                candidates,
                action: ObjectCostActionRef::Exhaust,
                count: [1, 1],
                bind: None,
            },
        ] = stage.payments.as_slice()
        else {
            return Err(MatchError::InvalidTriggerChoice.into());
        };
        let mut inputs = Bindings::new();
        if let Some(name) = spec.capture_binding() {
            inputs.insert(name, VmValue::Zone(*site));
        }
        let host = self.view();
        let context = EvalContext {
            program: spec.program(),
            pack: self.pack,
            host: &host,
            registers: &Bindings::new(),
            inputs: &inputs,
            targets: &TargetBindings::new(),
            actor: capture.origin.actor,
            source: capture.origin.source,
        };
        if !self.is_live(capture.origin.source)
            || !context.filter(candidates.index, capture.origin.source)?
            || !self
                .entry
                .world
                .resolve_entity(capture.origin.source)
                .is_some_and(|object| object.orientation == READY)
        {
            return Ok(None);
        }
        let filter = candidates.index;
        let selection = TargetSelection {
            spec: TargetSpec {
                filter,
                count: [1, 1],
                group_constraint: None,
            },
            objects: vec![capture.origin.source],
        };
        Ok(Some(Some((
            filter,
            CostBundle {
                stages: vec![vec![Payment::Objects {
                    action: SELF_EXHAUST,
                    selection,
                }]],
            },
        ))))
    }
}

struct SelfExhaust {
    actor: SeatId,
    source: EntityRef,
    filter: u32,
}

impl PlayPolicy for SelfExhaust {
    fn timing_allows(&self, _: &WorldState, _: SeatId, _: EntityRef, _: u16) -> bool {
        false
    }

    fn modes_allow(&self, _: &WorldState, _: SeatId, _: EntityRef, _: &[u16]) -> bool {
        false
    }

    fn matches_target(
        &self,
        world: &WorldState,
        actor: SeatId,
        source: EntityRef,
        filter: u32,
        target: EntityRef,
    ) -> bool {
        (actor, source, filter, target) == (self.actor, self.source, self.filter, self.source)
            && world
                .resolve_entity(target)
                .is_some_and(|object| object.orientation == READY)
    }

    fn matches_group(
        &self,
        _: &WorldState,
        _: SeatId,
        _: EntityRef,
        _: u32,
        _: &[EntityRef],
    ) -> bool {
        false
    }

    fn pay_objects(
        &self,
        context: &mut PaymentContext<'_>,
        actor: SeatId,
        action: u16,
        choices: &[EntityRef],
    ) -> std::result::Result<(), PlayError> {
        if actor != self.actor || action != SELF_EXHAUST || choices != [self.source] {
            return Err(PlayError::UnsupportedPayment(action));
        }
        context.set_orientation(self.source, EXHAUSTED)
    }
}
