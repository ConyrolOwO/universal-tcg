//! Project a resolving dialect choice without exposing physical source keys.

use tcg_core::observation::{ActionSpec, entity_visible_to};
use tcg_ir::vm::{ChoiceKind, SelectionVisibility};

use super::super::*;
use super::is_exchange_trigger;

pub const RESTORE_BATTLEFIELD_SOURCE: u16 = 0x230;

#[derive(Clone)]
pub(in crate::duel) struct RestoreBallot {
    request: NonZeroU32,
    ticket: u64,
    actor: SeatId,
    item: ChainId,
    actions: Vec<ActionSpec>,
}

impl RestoreBallot {
    pub(in crate::duel) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::BattlefieldExchangeRestore {
            request: self.request,
            actor: self.actor,
        }
    }

    pub(in crate::duel) fn visible_request(
        &self,
        viewer: SeatId,
        cache: &ObservationCache,
        world: &WorldState,
    ) -> Option<NonZeroU32> {
        (viewer == self.actor && cache.is_current(world)).then_some(self.request)
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(in crate::duel) fn exchange_restore(&self) -> Option<&RestoreBallot> {
        let ProjectedChoice::ExchangeRestore(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::Resolving(ballot.item)).then_some(ballot)
    }

    pub fn submit_exchange_restore(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        let ballot = self.exchange_restore().ok_or(BallotError::StaleRequest)?;
        if actor != ballot.actor {
            return Err(BallotError::WrongSeat.into());
        }
        if response.request != ballot.request {
            return Err(BallotError::StaleRequest.into());
        }
        let index = usize::from(response.option);
        let expected = ballot
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let cache = &self.entry.observers[usize::from(actor.index())];
        let choice = cache
            .observe_view()
            .candidates
            .and_then(|choices| choices.get(index))
            .filter(|choice| choice.kind == expected.kind)
            .and_then(|choice| choice.subject)
            .and_then(|handle| cache.resolve_handle(&self.entry.world, handle))
            .filter(|&binding| expected.subject == Some(binding))
            .ok_or(BallotError::StaleProjection)?;
        let ticket = ballot.ticket;
        self.run_effect(|vm, host| {
            vm.resume(host, ticket, actor, &ChoiceAnswer::Entities(vec![choice]))
        })
    }

    pub(in crate::duel) fn sync_exchange_restore(&mut self, progress: &Progress) -> Result<()> {
        let Progress::NeedChoice(choice) = progress else {
            return self.clear_exchange_restore();
        };
        if self
            .exchange_restore()
            .is_some_and(|ballot| ballot.ticket == choice.ticket)
        {
            return Ok(());
        }
        let Window::Resolving(item) = self.turn.priority().window() else {
            return Ok(());
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == item)
            .map(|entry| &entry.payload)
        else {
            return Ok(());
        };
        let Some(op) = self.rules.battlefield_exchange_op else {
            return Ok(());
        };
        if !prepared.capture.has_declaration()
            || !is_exchange_trigger(op, self.rules.triggers.declaration(&prepared.capture)?)?
        {
            return Ok(());
        }
        let ChoiceKind::Entity {
            candidates,
            visibility: SelectionVisibility::Public,
        } = &choice.request.kind
        else {
            return Err(VmError::InvalidChoice.into());
        };
        let actor = choice.request.player;
        if actor != prepared.capture.origin.actor
            || candidates.len() < 2
            || !candidates
                .iter()
                .all(|&card| entity_visible_to(&self.entry.world, actor, card, |_, _, _, _| None))
        {
            return Err(VmError::InvalidChoice.into());
        }
        let actions: Vec<_> = candidates
            .iter()
            .map(|&card| ActionSpec {
                kind: RESTORE_BATTLEFIELD_SOURCE,
                subject: Some(card),
                ..ActionSpec::default()
            })
            .collect();
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::ExchangeRestore(RestoreBallot {
            request,
            ticket: choice.ticket,
            actor,
            item,
            actions,
        });
        Ok(())
    }

    pub(in crate::duel) fn clear_exchange_restore(&mut self) -> Result<()> {
        if matches!(self.projected_choice, ProjectedChoice::ExchangeRestore(_)) {
            self.rebuild_observers(None)?;
            self.projected_choice = ProjectedChoice::None;
        }
        Ok(())
    }
}
