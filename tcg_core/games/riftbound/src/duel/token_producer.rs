//! Choose a triggered token or draw before it is announced, then pay at resolution.

use tcg_core::{observation::ActionSpec, play::CostBundle};
use tcg_ir::vm::{ChoiceKind, ChoiceRequest, Immediate, TargetBindings};

use super::token_play::TokenRequest;
use super::*;
use crate::resources::{BoxCost, PowerRequirement, RuneDomain};

pub(super) const OPERATION: &str = "resolve_token_or_draw";
pub const CHOOSE_TOKEN: u16 = 0x2a0;
pub const CHOOSE_DRAW: u16 = 0x2a1;
pub const PAY_DRAW_FEE: u16 = 0x2a2;
pub const SKIP_DRAW_FEE: u16 = 0x2a3;
const DRAW_FEE: ResumePayload = ResumePayload([b'G'; 64]);

#[derive(Clone)]
pub(super) struct ProducerElection {
    request: NonZeroU32,
    index: usize,
    capture: CapturedTrigger,
}

impl ProducerElection {
    pub(super) fn capture(&self) -> &CapturedTrigger {
        &self.capture
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::TokenProducer {
            request: self.request,
            actor: self.capture.chooser,
            paying: false,
        }
    }

    pub(super) fn request_for(&self, actor: SeatId) -> Option<NonZeroU32> {
        (actor == self.capture.chooser).then_some(self.request)
    }
}

#[derive(Clone)]
pub(super) struct ProducerFee {
    origin: Origin,
    cost: BoxCost,
    cards: u32,
    ballot: Option<(NonZeroU32, u64)>,
}

impl ProducerFee {
    pub(super) fn prompt(&self) -> Option<(NonZeroU32, SeatId)> {
        self.ballot.map(|(request, _)| (request, self.origin.actor))
    }
}

impl DuelObservation<'_> {
    pub const fn token_producer_request(&self) -> Option<(NonZeroU32, bool)> {
        self.token_producer_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn is_token_producer(&self, capture: &CapturedTrigger) -> Result<bool> {
        let Some(op) = self.rules.token_producer_op else {
            return Ok(false);
        };
        if !capture.has_declaration() {
            return Ok(false);
        }
        battlefield_exchange::is_exchange_trigger(op, self.rules.triggers.declaration(capture)?)
    }

    pub(super) fn producer_election(&self) -> Option<&ProducerElection> {
        let ProjectedChoice::ProducerElection(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::PlacingTriggers).then_some(ballot)
    }

    pub fn open_token_producer(
        &mut self,
        actor: SeatId,
        index: usize,
    ) -> Result<Option<PriorityPrompt>> {
        if let Some(ballot) = self.producer_election() {
            if ballot.index != index || ballot.capture.chooser != actor {
                return Err(BallotError::StaleRequest.into());
            }
            return Ok(Some(ballot.prompt()));
        }
        if self.turn.priority().window() != Window::PlacingTriggers
            || !self
                .trigger_placement_options()
                .any(|available| available == index)
            || self.pending_triggers[index].chooser != actor
        {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        let capture = self.pending_triggers[index].clone();
        if !self.is_token_producer(&capture)? {
            return Ok(None);
        }
        let request = self.project_producer(actor, &[CHOOSE_TOKEN, CHOOSE_DRAW], 0)?;
        let ballot = ProducerElection {
            request,
            index,
            capture,
        };
        let prompt = ballot.prompt();
        self.projected_choice = ProjectedChoice::ProducerElection(ballot);
        Ok(Some(prompt))
    }

    pub(super) fn open_sole_token_producer(&mut self) -> Result<Option<PriorityPrompt>> {
        let (index, actor) = {
            let mut options = self.trigger_placement_options();
            let (Some(index), None) = (options.next(), options.next()) else {
                return Ok(None);
            };
            (index, self.pending_triggers[index].chooser)
        };
        self.open_token_producer(actor, index)
    }

    pub fn submit_token_producer_mode(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<TriggerTargetSubmission> {
        let ballot = self
            .producer_election()
            .filter(|ballot| {
                ballot.request == response.request
                    && self.pending_triggers.get(ballot.index) == Some(&ballot.capture)
            })
            .ok_or(BallotError::StaleRequest)?;
        if actor != ballot.capture.chooser {
            return Err(BallotError::WrongSeat.into());
        }
        let selected =
            self.bind_producer(actor, response.option, &[CHOOSE_TOKEN, CHOOSE_DRAW], 0)?;
        let index = ballot.index;
        let mut prepared = self
            .rules
            .triggers
            .prepare(
                ballot.capture.clone(),
                &self.view(),
                Announcement {
                    accepted: true,
                    targets: TargetBindings::new(),
                    payment: None,
                },
            )?
            .ok_or(BallotError::StaleRequest)?;
        prepared.select_mode(selected);
        let chain = self.finish_prepared_trigger(index, Some(prepared))?;
        self.finish_targeted_trigger(chain)
    }

    fn project_producer(&mut self, actor: SeatId, choices: &[u16], fee: u16) -> Result<NonZeroU32> {
        let request = self.next_priority_request()?;
        let actions: Vec<_> = choices
            .iter()
            .map(|&kind| ActionSpec {
                kind,
                cost_ref: fee,
                ..Default::default()
            })
            .collect();
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        Ok(request)
    }

    fn bind_producer(&self, actor: SeatId, option: u16, choices: &[u16], fee: u16) -> Result<u16> {
        let cache = &self.entry.observers[usize::from(actor.index())];
        let view = cache.observe_view();
        let index = usize::from(option);
        let expected = *choices.get(index).ok_or(BallotError::InvalidOption)?;
        let choice = view
            .candidates
            .filter(|actions| {
                cache.is_current(self.world())
                    && view.choice_schema == Some(ChoiceSchema::Option)
                    && actions.len() == choices.len()
            })
            .and_then(|actions| actions.get(index))
            .ok_or(BallotError::StaleProjection)?;
        if choice.subject.is_some()
            || choice.target.is_some()
            || choice.aux != 0
            || choice.flags != 0
            || choice.kind != expected
            || choice.cost_ref != fee
        {
            return Err(BallotError::StaleProjection.into());
        }
        Ok(expected)
    }

    fn quote_draw_fee(&self, fee: &ProducerFee) -> Option<CostBundle> {
        self.rules
            .runes
            .quote_box(self.world(), &self.resources, fee.origin.actor, &fee.cost)
    }

    pub(super) fn start_token_producer(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [
            Immediate::Card(token),
            Immediate::Resource(power),
            Immediate::Int(amount),
            Immediate::Int(draws),
        ] = arguments
        else {
            return Err(VmError::Malformed("token producer arguments"));
        };
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        if prepared.capture.origin.actor != origin.actor
            || prepared.capture.origin.source != origin.source
        {
            return Err(VmError::InvalidChoice);
        }
        match prepared.selected_mode() {
            Some(CHOOSE_TOKEN) => {
                let zones = self.zones();
                let base = zones
                    .owned(origin.actor, SeatZone::Base)
                    .ok_or(VmError::InvalidChoice)?;
                let intent = VmIntent::QueueTokenPlays {
                    player: origin.actor,
                    token_card: CardDefId(*token),
                    count: 1,
                    destination: base,
                    ready: false,
                };
                let play = TokenRequest::from_intent(&intent, None).map_err(producer_host_error)?;
                self.causal
                    .record_token_producer(id.get(), self.causal.active);
                self.token_plays
                    .enqueue(self.pack, &mut self.entry.world, zones, id, play, false)
                    .map_err(producer_host_error)?;
                Ok(HostStep::Complete(()))
            }
            Some(CHOOSE_DRAW) => {
                let domain = RuneDomain::ALL
                    .into_iter()
                    .find(|domain| u32::from(self.rules.runes.power(*domain).0) == *power)
                    .ok_or(VmError::Malformed("token producer Power domain"))?;
                let amount = u32::try_from(*amount).map_err(producer_host_error)?;
                let cards = u32::try_from(*draws).map_err(producer_host_error)?;
                let fee = ProducerFee {
                    origin,
                    cost: BoxCost {
                        energy: 0,
                        power: PowerRequirement::OneOf {
                            amount,
                            domains: crate::resources::DomainList::single(domain),
                        },
                    },
                    cards,
                    ballot: None,
                };
                if self.quote_draw_fee(&fee).is_none() {
                    return Ok(HostStep::Complete(()));
                }
                self.producer_fee = Some(fee);
                Ok(HostStep::NeedChoice {
                    request: ChoiceRequest {
                        player: origin.actor,
                        kind: ChoiceKind::Modes {
                            candidates: vec![u32::from(PAY_DRAW_FEE), u32::from(SKIP_DRAW_FEE)],
                        },
                    },
                    payload: DRAW_FEE,
                })
            }
            _ => Err(VmError::InvalidChoice),
        }
    }

    pub(super) fn resume_token_producer(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let fee = self
            .producer_fee
            .as_ref()
            .filter(|fee| fee.origin == origin && payload == DRAW_FEE)
            .ok_or(VmError::InvalidChoice)?;
        let cards = fee.cards;
        match answer {
            ChoiceAnswer::Mode(mode) if *mode == u32::from(PAY_DRAW_FEE) => {
                let price = self.quote_draw_fee(fee).ok_or(VmError::InvalidChoice)?;
                self.rules
                    .runes
                    .pay_trigger_cost(
                        &mut self.entry.world,
                        &mut self.resources,
                        origin.actor,
                        origin.source,
                        &price,
                    )
                    .map_err(producer_host_error)?;
                self.take_cards(origin.actor, DeckAction::Draw, cards)
                    .map_err(producer_host_error)?;
            }
            ChoiceAnswer::Mode(mode) if *mode == u32::from(SKIP_DRAW_FEE) => {}
            _ => return Err(VmError::InvalidChoice),
        }
        self.producer_fee = None;
        self.rebuild_observers(None).map_err(producer_host_error)?;
        Ok(HostStep::Complete(()))
    }

    pub(super) fn sync_producer_fee(&mut self, progress: &Progress) -> Result<()> {
        let (Some(fee), Progress::NeedChoice(vm)) = (&self.producer_fee, progress) else {
            return Ok(());
        };
        if fee.ballot.is_some_and(|(_, ticket)| ticket == vm.ticket) {
            return Ok(());
        }
        let PowerRequirement::OneOf { amount, .. } = fee.cost.power else {
            return Err(BallotError::StaleRequest.into());
        };
        let request = self.project_producer(
            vm.request.player,
            &[PAY_DRAW_FEE, SKIP_DRAW_FEE],
            amount.try_into()?,
        )?;
        self.producer_fee
            .as_mut()
            .ok_or(BallotError::StaleRequest)?
            .ballot = Some((request, vm.ticket));
        Ok(())
    }

    pub fn submit_token_producer_fee(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        let fee = self
            .producer_fee
            .as_ref()
            .filter(|fee| fee.origin.actor == actor)
            .filter(|fee| {
                fee.ballot
                    .is_some_and(|(request, _)| request == response.request)
            })
            .ok_or(BallotError::StaleRequest)?;
        let (_, ticket) = fee.ballot.ok_or(BallotError::StaleRequest)?;
        let PowerRequirement::OneOf { amount, .. } = fee.cost.power else {
            return Err(BallotError::StaleRequest.into());
        };
        let mode = self.bind_producer(
            actor,
            response.option,
            &[PAY_DRAW_FEE, SKIP_DRAW_FEE],
            amount.try_into()?,
        )?;
        self.run_effect(|vm, host| {
            vm.resume(host, ticket, actor, &ChoiceAnswer::Mode(u32::from(mode)))
        })
    }
}

fn producer_host_error(error: impl std::fmt::Display) -> VmError {
    VmError::HostFailure(error.to_string())
}
