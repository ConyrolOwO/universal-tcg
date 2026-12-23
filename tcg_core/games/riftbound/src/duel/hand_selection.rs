//! Authenticate private choices from the resolving player's own hand.

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::{ChoiceKind, SelectionVisibility};

use super::*;
use crate::spells::SpellTargetResponse;

pub const SELECT_OWN_HAND_CARD: u16 = 0x286;

#[derive(Clone)]
pub(super) struct HandSelection {
    request: NonZeroU32,
    ticket: u64,
    item: ChainId,
    actor: SeatId,
    actions: Vec<ActionSpec>,
}

impl HandSelection {
    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::HandSelection {
            request: self.request,
            actor: self.actor,
        }
    }

    pub(super) fn visible_request(&self, seat: SeatId, current: bool) -> Option<NonZeroU32> {
        (seat == self.actor && current).then_some(self.request)
    }
}

impl DuelObservation<'_> {
    pub const fn hand_selection_request(&self) -> Option<NonZeroU32> {
        self.hand_selection_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn hand_selection(&self) -> Option<&HandSelection> {
        let ProjectedChoice::HandSelection(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::Resolving(ballot.item)).then_some(ballot)
    }

    pub(super) fn clear_hand_selection(&mut self) -> Result<()> {
        if matches!(self.projected_choice, ProjectedChoice::HandSelection(_)) {
            self.invalidate_priority_ballot();
            self.rebuild_observers(None)?;
        }
        Ok(())
    }

    pub(super) fn sync_hand_selection(&mut self, progress: &Progress) -> Result<()> {
        let Progress::NeedChoice(ballot) = progress else {
            return self.clear_hand_selection();
        };
        if self
            .hand_selection()
            .is_some_and(|selection| selection.ticket == ballot.ticket)
        {
            return Ok(());
        }
        let ChoiceKind::Entities {
            candidates,
            visibility: SelectionVisibility::PrivateSearch,
            ..
        } = &ballot.request.kind
        else {
            return self.clear_hand_selection();
        };
        let Window::Resolving(item) = self.turn.priority().window() else {
            return Ok(());
        };
        let actor = ballot.request.player;
        let hand = self.zones().owned(actor, SeatZone::Hand);
        // An instructed play has its own signed Option ballot, including decline.
        if self.instructed_units.choosing_source()
            || candidates.is_empty()
            || candidates
                .iter()
                .any(|&card| self.entity_zone(card) != hand)
        {
            return self.clear_hand_selection();
        }
        let actions: Vec<_> = self
            .world()
            .members(hand.ok_or(BallotError::WrongSeat)?)
            .unwrap_or_default()
            .iter()
            .filter_map(|&entity| self.world().bind_entity(entity))
            .filter(|card| candidates.contains(card))
            .map(|card| ActionSpec {
                kind: SELECT_OWN_HAND_CARD,
                subject: Some(card),
                ..Default::default()
            })
            .collect();
        if actions.len() != candidates.len() {
            return Err(BallotError::StaleProjection.into());
        }
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ballot.request.kind.schema(),
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::HandSelection(HandSelection {
            request,
            ticket: ballot.ticket,
            item,
            actor,
            actions,
        });
        Ok(())
    }

    pub fn submit_hand_selection(
        &mut self,
        actor: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<ChainProgress> {
        let ballot = self
            .hand_selection()
            .filter(|ballot| ballot.request == response.request)
            .ok_or(BallotError::StaleRequest)?;
        if actor != ballot.actor {
            return Err(BallotError::WrongSeat.into());
        }
        let cache = &self.entry.observers[usize::from(actor.index())];
        if !cache.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let visible = cache
            .observe_view()
            .candidates
            .ok_or(BallotError::StaleProjection)?;
        let cards = response
            .options
            .iter()
            .map(|&index| {
                let index = usize::from(index);
                let expected = ballot
                    .actions
                    .get(index)
                    .ok_or(BallotError::InvalidOption)?;
                visible
                    .get(index)
                    .filter(|choice| choice.kind == expected.kind)
                    .and_then(|choice| choice.subject)
                    .and_then(|handle| cache.resolve_handle(self.world(), handle))
                    .filter(|&card| expected.subject == Some(card))
                    .ok_or(BallotError::StaleProjection)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let ticket = ballot.ticket;
        let item = ballot.item;
        let selected = cards.clone();
        let progress = self.run_effect(|vm, host| {
            vm.resume(host, ticket, actor, &ChoiceAnswer::Entities(cards))
        })?;
        if matches!(progress, ChainProgress::Effect(Progress::Running)) {
            self.private_hand_selection = Some((item, actor, selected));
        }
        Ok(progress)
    }

    pub(super) fn place_hand_card(
        &mut self,
        origin: Origin,
        cards: &[EntityRef],
        deck: ZoneId,
        position: tcg_ir::vm::Placement,
    ) -> Result<VmOutcome> {
        let [card] = cards else {
            return Err(VmError::InvalidChoice.into());
        };
        if self.entity_zone(*card) != self.zones().owned(origin.actor, SeatZone::Hand)
            || !self
                .private_hand_selection
                .as_ref()
                .is_some_and(|(id, actor, selected)| {
                    Some(id.get()) == origin.chain_item
                        && *actor == origin.actor
                        && selected == cards
                })
        {
            return Err(VmError::InvalidChoice.into());
        }
        let slot = match position {
            tcg_ir::vm::Placement::Top => 0,
            tcg_ir::vm::Placement::Bottom => u16::try_from(
                self.world()
                    .members(deck)
                    .ok_or(WorldError::NoZone(deck))?
                    .len(),
            )?,
        };
        self.entry.world.move_entity(
            card.entity,
            Location { zone: deck, slot },
            IncarnationChange::Advance,
        )?;
        self.private_hand_selection = None;
        self.rebuild_observers(None)?;
        Ok(applied(1, Some(deck)))
    }

    pub(super) fn discard_hand_cards(
        &mut self,
        actor: SeatId,
        cards: &[EntityRef],
        trash: ZoneId,
    ) -> Result<VmOutcome> {
        let zones = self.zones();
        let hand = zones
            .owned(actor, SeatZone::Hand)
            .ok_or(BallotError::WrongSeat)?;
        if zones.owned(actor, SeatZone::Trash) != Some(trash)
            || cards
                .iter()
                .any(|&card| self.entity_zone(card) != Some(hand))
        {
            return Err(VmError::InvalidChoice.into());
        }
        let world = &mut self.entry.world;
        let mark = world.begin()?;
        let result = cards.iter().try_for_each(|&card| {
            crate::combat_apply::move_to(world, card, trash, IncarnationChange::Advance).map(|_| ())
        });
        if let Err(error) = result {
            world.rollback(mark)?;
            return Err(error.into());
        }
        world.commit(mark)?;
        self.capture_discards(actor, cards)?;
        self.rebuild_observers(None)?;
        Ok(applied(i32::try_from(cards.len())?, Some(trash)))
    }

    pub(super) fn capture_discards(&mut self, actor: SeatId, cards: &[EntityRef]) -> Result<()> {
        if !cards.is_empty() {
            self.turn
                .history_mut()
                .record_discards(actor, cards.len())?;
        }
        if !cards.is_empty()
            && let Some(kind) = self.event_kind("cards_discarded")
        {
            self.capture_event(&self.caused_board_event(kind, actor, None, None), |_, _| 0)?;
        }
        if let Some(kind) = self.event_kind("card_discarded") {
            // The trigger is active in the destination, on the new incarnation.
            for discarded in cards {
                let subject = self
                    .world()
                    .bind_entity(discarded.entity)
                    .ok_or(VmError::InvalidChoice)?;
                self.capture_event(&board_event(kind, actor, Some(subject)), |_, _| 0)?;
            }
        }
        Ok(())
    }
}
