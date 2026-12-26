//! Observe committed returns to the rune deck, including automatic payments,
//! without exposing speculative payment transactions to the trigger engine.

use super::*;
use tcg_ir::vm::{ChoiceKind, ChoiceRequest, SelectionVisibility};

pub(super) const ORDER_RUNES: ResumePayload = ResumePayload([0xa7; 64]);

impl<R: RngSource + Clone> Duel<'_, R> {
    /// CR 417.5.a puts the chosen first rune nearest the top of the returned batch.
    pub(super) fn order_recycled_runes(
        &self,
        player: SeatId,
        candidates: Vec<EntityRef>,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let count = u16::try_from(candidates.len()).map_err(|_| VmError::InvalidChoice)?;
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player,
                kind: ChoiceKind::Ordered {
                    candidates,
                    min: count,
                    max: count,
                    visibility: SelectionVisibility::Public,
                },
            },
            payload: ORDER_RUNES,
        })
    }

    pub(super) fn finish_recycling_runes(
        &mut self,
        actor: SeatId,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let ChoiceAnswer::Entities(cards) = answer else {
            return Err(VmError::InvalidChoice);
        };
        let deck = self
            .rules
            .symbols
            .zone_rune_deck
            .ok_or(VmError::InvalidChoice)?;
        let result = self
            .return_to_owners(actor, cards, deck)
            .map_err(|err| VmError::HostFailure(err.to_string()))?;
        self.capture_recycled_runes()
            .map_err(|err| VmError::HostFailure(err.to_string()))?;
        Ok(HostStep::Complete(result))
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn capture_recycled_runes(&mut self) -> Result<usize> {
        let Some(kind) = self.rules.event_rune_recycled else {
            return Ok(0);
        };
        let mut count = 0;
        if !self.watched_runes.is_empty() {
            let mut watched = std::mem::take(&mut self.watched_runes);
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
            self.watched_runes = watched;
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
                let world = &self.entry.world;
                self.watched_runes.extend(
                    world
                        .members(zone)
                        .unwrap_or_default()
                        .iter()
                        .filter_map(|&id| world.bind_entity(id).map(|card| (actor, card))),
                );
            }
        }
        Ok(count)
    }
}
