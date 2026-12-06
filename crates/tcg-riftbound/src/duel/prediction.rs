use crate::main_deck::DeckEvent;

use super::*;

#[derive(Clone, Copy)]
pub(super) struct PredictionRequest {
    pub request: NonZeroU32,
    pub actor: SeatId,
    ticket: u64,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn sync_predict_request(&mut self, progress: &Progress) -> Result<()> {
        let Some(actor) = self.predict.pending_player() else {
            return self.clear_predict_request();
        };
        let Progress::NeedChoice(ballot) = progress else {
            return Ok(());
        };
        if self
            .prediction_request
            .is_some_and(|pending| pending.ticket == ballot.ticket && pending.actor == actor)
        {
            return Ok(());
        }
        let request = self.next_priority_request()?;
        let actions = self
            .predict
            .ballot_for(actor)
            .expect("pending actor")
            .actions;
        let actions = [actions[0], actions[1]];
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.prediction_request = Some(PredictionRequest {
            request,
            actor,
            ticket: ballot.ticket,
        });
        Ok(())
    }

    pub(super) fn clear_predict_request(&mut self) -> Result<()> {
        if self.prediction_request.is_some() {
            self.rebuild_observers(None)?;
            self.prediction_request = None;
        }
        Ok(())
    }

    /// Consume one seat-local Predict option when the looked-at object is current.
    pub fn submit_predict(
        &mut self,
        seat: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        let pending = self.prediction_request.ok_or(BallotError::StaleRequest)?;
        if pending.request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        if pending.actor != seat {
            return Err(BallotError::WrongSeat.into());
        }
        let expected = self
            .predict
            .ballot_for(seat)
            .ok_or(BallotError::StaleRequest)?;
        let option = usize::from(response.option);
        let option_spec = expected
            .actions
            .get(option)
            .ok_or(BallotError::InvalidOption)?;
        let observer = &self.entry.observers[usize::from(seat.index())];
        let projected = observer
            .observe_view()
            .candidates
            .and_then(|candidates| candidates.get(option))
            .ok_or(BallotError::StaleProjection)?;
        let object = projected
            .subject
            .and_then(|handle| observer.resolve_handle(&self.entry.world, handle));
        if object != option_spec.subject || projected.kind != option_spec.kind {
            return Err(BallotError::StaleProjection.into());
        }
        let answer = self.predict.answer_for(seat, response.option)?;
        self.resume_effect(pending.ticket, seat, &answer)
    }

    pub(super) fn update_deck_knowledge(&mut self, outcome: &DeckOutcome) -> Result<()> {
        let player = outcome.player;
        if self.predict.events_for(player).next().is_none() {
            return Ok(());
        }
        if outcome
            .events
            .iter()
            .any(|event| matches!(event, DeckEvent::Shuffled))
            && let Some(zone) = self.entry.zones.owned(player, SeatZone::Deck)
        {
            self.predict.forget_zone(zone);
        }
        self.predict.retain_live(&self.entry.world);
        self.rebuild_observers(None)
    }
}
