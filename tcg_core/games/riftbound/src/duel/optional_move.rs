//! Public Move or decline offered by a resolving field-first spell.

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::{ChoiceKind, ChoiceRequest, Immediate, VmMoveRoute};

use super::*;

pub(super) const OP: &str = "optional_enemy_move_to_zone";
pub const PERFORM_OPTIONAL_MOVE: u16 = 0x2c1;
pub const SKIP_OPTIONAL_MOVE: u16 = 0x2c2;
const PAYLOAD: ResumePayload = ResumePayload([b'M'; 64]);

#[derive(Clone, Copy)]
pub(super) struct OptionalMove {
    origin: Origin,
    target: EntityRef,
    site: ZoneId,
    prompt: Option<(NonZeroU32, u64)>,
}

impl OptionalMove {
    pub(super) const fn destination_and_target(&self) -> (ZoneId, EntityRef) {
        (self.site, self.target)
    }

    pub(super) fn prompt(self) -> Option<(NonZeroU32, SeatId)> {
        Some((self.prompt?.0, self.origin.actor))
    }

    fn actions(self) -> [ActionSpec; 2] {
        [PERFORM_OPTIONAL_MOVE, SKIP_OPTIONAL_MOVE].map(|kind| ActionSpec {
            kind,
            subject: Some(self.target),
            aux: u16::from(self.site.0),
            ..ActionSpec::default()
        })
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn offer_optional_zone_move(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let invalid = || VmError::HostFailure("invalid optional Move declaration".into());
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(invalid());
        };
        if !arguments.is_empty()
            || origin.chain_item != Some(id.get())
            || self.optional_move.is_some()
        {
            return Err(invalid());
        }
        let Some(Item::Spell(spell)) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id)
            .map(|entry| &entry.payload)
        else {
            return Err(invalid());
        };
        if (spell.paid.actor, spell.paid.source) != (origin.actor, origin.source) {
            return Err(invalid());
        }
        let Some(site) = spell.preselected_zone() else {
            return Err(invalid());
        };
        let [group] = spell.paid.targets.as_slice() else {
            return Err(invalid());
        };
        let [target] = group.objects.as_slice() else {
            return Ok(HostStep::Complete(()));
        };
        let target = *target;
        if !self
            .entity_zone(target)
            .is_some_and(|zone| zone != site && self.is_board_zone(zone))
            || self.controller(target) == Some(origin.actor)
        {
            return Ok(HostStep::Complete(()));
        }
        self.optional_move = Some(OptionalMove {
            origin,
            target,
            site,
            prompt: None,
        });
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player: origin.actor,
                kind: ChoiceKind::Modes {
                    candidates: vec![0, 1],
                },
            },
            payload: PAYLOAD,
        })
    }

    pub(super) fn resolve_optional_zone_move(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let Some(choice) = self
            .optional_move
            .filter(|choice| choice.origin == origin && payload == PAYLOAD)
        else {
            return Err(VmError::InvalidChoice);
        };
        match answer {
            ChoiceAnswer::Mode(0) => {
                self.relocate_units(
                    origin.actor,
                    [VmMoveRoute {
                        entity: choice.target,
                        destination: choice.site,
                    }],
                )
                .map_err(|error| VmError::HostFailure(error.to_string()))?;
            }
            ChoiceAnswer::Mode(1) => {}
            _ => return Err(VmError::InvalidChoice),
        }
        self.optional_move = None;
        Ok(HostStep::Complete(()))
    }

    pub(super) fn sync_optional_zone_move(&mut self, progress: &Progress) -> Result<()> {
        let (Some(choice), Progress::NeedChoice(ballot)) = (self.optional_move, progress) else {
            return Ok(());
        };
        if choice
            .prompt
            .is_some_and(|(_, ticket)| ballot.ticket == ticket)
        {
            return Ok(());
        }
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: choice.origin.actor,
            schema: ChoiceSchema::Option,
            actions: &choice.actions(),
        }))?;
        self.priority_sequence = request.get();
        self.optional_move = Some(OptionalMove {
            prompt: Some((request, ballot.ticket)),
            ..choice
        });
        Ok(())
    }

    pub fn submit_optional_zone_move(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        let choice = self.optional_move.ok_or(BallotError::StaleRequest)?;
        let (request, ticket) = choice.prompt.ok_or(BallotError::StaleRequest)?;
        if actor != choice.origin.actor {
            return Err(BallotError::WrongSeat.into());
        }
        if request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        if !cache.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let view = cache.observe_view();
        let index = usize::from(response.option);
        let actual = view
            .candidates
            .and_then(|actions| actions.get(index))
            .ok_or(BallotError::InvalidOption)?;
        let expected = choice
            .actions()
            .get(index)
            .copied()
            .ok_or(BallotError::InvalidOption)?;
        if actual.kind != expected.kind
            || actual.aux != expected.aux
            || actual
                .subject
                .and_then(|handle| cache.resolve_handle(self.world(), handle))
                != expected.subject
        {
            return Err(BallotError::StaleProjection.into());
        }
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
