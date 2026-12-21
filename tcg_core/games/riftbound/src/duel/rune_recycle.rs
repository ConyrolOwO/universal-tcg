//! Observe committed returns to the rune deck, including automatic payments,
//! without exposing speculative payment transactions to the trigger engine.

use super::*;

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn capture_recycled_runes(&mut self) -> Result<usize> {
        let Some(kind) = self.event_kind("rune_recycled") else {
            return Ok(0);
        };
        let mut watched = std::mem::take(&mut self.watched_runes);
        let mut count = 0;
        for (actor, prior) in watched.drain(..) {
            let Some(card) = self.world().bind_entity(prior.entity) else {
                continue;
            };
            if self.world().same_object(card, prior)
                && self.entity_zone(card) == self.zones().owned(actor, SeatZone::RuneDeck)
            {
                count += self.capture_event(
                    &self.caused_board_event(kind, actor, Some(card), Some(card)),
                    |_, _| 0,
                )?;
            }
        }
        for actor in [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()] {
            let observes = self
                .zones()
                .owned(actor, SeatZone::Legend)
                .and_then(|zone| self.world().members(zone))
                .is_some_and(|cards| {
                    cards.iter().any(|&id| {
                        self.world().entity(id).is_some_and(|state| {
                            self.rules.triggers.has_event(state.definition, kind)
                        })
                    })
                });
            if observes && let Some(zone) = self.zones().owned(actor, SeatZone::Runes) {
                watched.extend(
                    self.world()
                        .members(zone)
                        .unwrap_or_default()
                        .iter()
                        .filter_map(|&id| self.world().bind_entity(id).map(|card| (actor, card))),
                );
            }
        }
        self.watched_runes = watched;
        Ok(count)
    }
}
