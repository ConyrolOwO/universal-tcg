//! Preserve the target controller's replacement order across VM suspension.

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::{ChoiceKind, ChoiceRequest};

use super::{
    damage_rules::{PreventionAnswer, PreventionElection},
    *,
};

pub const CHOOSE_DAMAGE_PREVENTION: u16 = 0x2d5;
const DAMAGE_ORDER: ResumePayload = ResumePayload([b'G'; 64]);

#[derive(Clone)]
pub(super) struct PendingDamage {
    origin: Origin,
    intent: VmIntent,
    answers: Vec<PreventionAnswer>,
    election: PreventionElection,
    ballot: Option<(NonZeroU32, u64)>,
}

impl PendingDamage {
    pub(super) fn source_and_target(&self) -> (EntityRef, EntityRef) {
        (self.origin.source, self.election.target)
    }

    pub(super) fn prompt(&self) -> Option<(NonZeroU32, SeatId)> {
        Some((self.ballot?.0, self.election.chooser))
    }
}

impl DuelObservation<'_> {
    pub const fn damage_prevention_request(&self) -> Option<NonZeroU32> {
        self.damage_prevention_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn resolve_damage_or_board_intent(
        &mut self,
        origin: Origin,
        intent: &VmIntent,
        answers: Vec<PreventionAnswer>,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        match self.apply_board_intent_with_prevention(origin, intent, &answers)? {
            Ok(receipt) => Ok(HostStep::Complete(receipt.vm_outcome())),
            Err(election) => {
                let request = ChoiceRequest {
                    player: election.chooser,
                    kind: ChoiceKind::Modes {
                        candidates: (0..election.choices.len() as u32).collect(),
                    },
                };
                self.damage_effects.pending = Some(Box::new(PendingDamage {
                    origin,
                    intent: intent.clone(),
                    answers,
                    election,
                    ballot: None,
                }));
                Ok(HostStep::NeedChoice {
                    request,
                    payload: DAMAGE_ORDER,
                })
            }
        }
    }

    pub(super) fn resume_damage_prevention(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let ChoiceAnswer::Mode(choice) = answer else {
            return Err(VmError::InvalidChoice);
        };
        let pending = self
            .damage_effects
            .pending
            .as_ref()
            .filter(|pending| pending.origin == origin && payload == DAMAGE_ORDER)
            .ok_or(VmError::InvalidChoice)?;
        let source = *pending
            .election
            .choices
            .get(*choice as usize)
            .ok_or(VmError::InvalidChoice)?;
        let mut next = (**pending).clone();
        next.answers.push(PreventionAnswer {
            target: next.election.target,
            source,
        });
        self.damage_effects.pending = None;
        self.resolve_damage_or_board_intent(origin, &next.intent, next.answers)
    }

    pub(super) fn sync_damage_prevention(&mut self, progress: &Progress) -> Result<()> {
        let (Some(pending), Progress::NeedChoice(choice)) =
            (&self.damage_effects.pending, progress)
        else {
            return Ok(());
        };
        if pending
            .ballot
            .is_some_and(|(_, ticket)| ticket == choice.ticket)
        {
            return Ok(());
        }
        let actor = pending.election.chooser;
        if actor != choice.request.player {
            return Err(BallotError::StaleRequest.into());
        }
        let actions = pending
            .election
            .choices
            .iter()
            .map(|source| {
                Ok::<_, std::num::TryFromIntError>(ActionSpec {
                    kind: CHOOSE_DAMAGE_PREVENTION,
                    subject: self.world().bind_entity(source.object.entity),
                    target: Some(pending.election.target),
                    aux: u16::try_from(source.definition.0)?,
                    ..ActionSpec::default()
                })
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.damage_effects
            .pending
            .as_mut()
            .expect("pending choice")
            .ballot = Some((request, choice.ticket));
        Ok(())
    }

    pub fn submit_damage_prevention(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        let pending = self
            .damage_effects
            .pending
            .as_ref()
            .filter(|pending| {
                pending
                    .ballot
                    .is_some_and(|(request, _)| request == response.request)
            })
            .ok_or(BallotError::StaleRequest)?;
        if actor != pending.election.chooser {
            return Err(BallotError::WrongSeat.into());
        }
        let index = usize::from(response.option);
        let source = pending
            .election
            .choices
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let cache = &self.entry.observers[usize::from(actor.index())];
        if !cache.is_current(self.world())
            || cache
                .observe_view()
                .candidates
                .and_then(|candidates| candidates.get(index))
                .is_none_or(|candidate| {
                    candidate.kind != CHOOSE_DAMAGE_PREVENTION
                        || u32::from(candidate.aux) != source.definition.0
                        || candidate
                            .target
                            .and_then(|handle| cache.resolve_handle(self.world(), handle))
                            != Some(pending.election.target)
                        || candidate
                            .subject
                            .and_then(|handle| cache.resolve_handle(self.world(), handle))
                            != self.world().bind_entity(source.object.entity)
                })
        {
            return Err(BallotError::StaleProjection.into());
        }
        let (_, ticket) = pending.ballot.expect("authenticated request");
        self.run_effect(|vm, host| {
            vm.resume(
                host,
                ticket,
                actor,
                &ChoiceAnswer::Mode(u32::from(response.option)),
            )
        })
    }
}
