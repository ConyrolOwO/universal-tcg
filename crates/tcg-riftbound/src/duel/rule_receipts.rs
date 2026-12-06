use crate::main_deck::DeckEvent;

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn record_deck_outcome(&mut self, outcome: DeckOutcome) -> Result<()> {
        self.update_deck_knowledge(&outcome)?;
        let actor = outcome.player;
        let just_drew = outcome.events.iter().fold(0u8, |draws, event| match event {
            DeckEvent::Taken {
                action: DeckAction::Draw,
                cards,
            } => draws.saturating_add(u8::try_from(cards.len()).unwrap_or(u8::MAX)),
            _ => draws,
        });
        let draws = &mut self.successful_draws[usize::from(actor.index())];
        let crossed_second = *draws < 2 && draws.saturating_add(just_drew) >= 2;
        *draws = draws.saturating_add(just_drew).min(2);
        let ended = outcome.winner.is_some();
        self.deck_actions.push(outcome);
        if crossed_second
            && !ended
            && let Some(kind) = self.event_kind("second_card_drawn")
        {
            self.capture_event(&board_event(kind, actor, None), |_, _| 0)?;
        }
        Ok(())
    }

    pub(super) fn is_board_zone(&self, zone: ZoneId) -> bool {
        self.entry.zones.fields.contains(&zone)
            || (0..self.entry.world.seat_count()).any(|index| {
                SeatId::new(index).and_then(|seat| self.zones().owned(seat, SeatZone::Base))
                    == Some(zone)
            })
    }

    pub(super) fn capture_board_exit(
        &mut self,
        actor: SeatId,
        before: LkiSnapshot,
        to: ZoneId,
    ) -> Result<()> {
        if let Some(kind) = self.event_kind("board_departure")
            && self.is_board_zone(before.location.zone)
            && !self.is_board_zone(to)
        {
            let controller = before
                .derived
                .map_or(before.state.controller, |derived| derived.controller);
            let event = Event {
                payload: Committed {
                    subject: Some(TriggerSubject {
                        object: before.entity,
                        controller,
                    }),
                    from: Some(before.location.zone),
                    to: Some(to),
                    completed: None,
                },
                lki: vec![before],
                ..board_event(kind, actor, None)
            };
            self.capture_event(&event, |_, _| 0)?;
        }
        Ok(())
    }
}
