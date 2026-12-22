use tcg_core::observation::ActionSpec;
use tcg_ir::vm::{
    ChoiceKind, PrefixInspection, PrefixResolution, PrefixSelection, PrintedCardFilter,
};

use crate::main_deck::{DeckCard, DeckEvent};

use super::*;

pub const INSPECT_DECK_CARD: u16 = 0x224;

pub struct DeckInspectionResponse<'a> {
    pub request: NonZeroU32,
    pub options: &'a [u16],
}

#[derive(Clone)]
pub(super) struct DeckInspection {
    captured: PrefixInspection,
    route: InspectionRoute,
    actions: Vec<ActionSpec>,
    request: Option<(NonZeroU32, u64)>,
}

#[derive(Clone, Copy)]
pub(super) enum InspectionRoute {
    DrawAndTrash(ZoneId),
    RevealAndRecycle,
    DrawOneAndRecycle,
    TakeOneAndRecycle,
    RevealAutomaticAndRecycle,
    RevealAutomaticAndTrash(ZoneId),
}

impl DeckInspection {
    pub(super) fn zone(&self) -> ZoneId {
        self.captured.zone()
    }

    pub(super) fn prompt(&self) -> Option<(NonZeroU32, SeatId)> {
        self.request
            .map(|(request, _)| (request, self.captured.player()))
    }

    pub(super) fn visibility(&self, viewer: SeatId, card: EntityRef, zone: ZoneId) -> Option<bool> {
        (viewer == self.captured.player()
            && zone == self.captured.zone()
            && self.captured.cards().contains(&card))
        .then_some(true)
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn begin_deck_inspection(
        &mut self,
        origin: Origin,
        player: SeatId,
        max_count: u16,
        filter: &PrintedCardFilter,
        zones: [ZoneId; 2],
        route: InspectionRoute,
    ) -> Result<HostStep<VmOutcome>> {
        let [deck, hand] = zones;
        if self.deck_inspection.is_some()
            || player != origin.actor
            || self.zones().owned(player, SeatZone::Deck) != Some(deck)
            || self.zones().owned(player, SeatZone::Hand) != Some(hand)
        {
            return Err(VmError::InvalidChoice.into());
        }
        let selection = match route {
            InspectionRoute::DrawAndTrash(trash)
                if self.zones().owned(player, SeatZone::Trash) == Some(trash) =>
            {
                PrefixSelection::LookThenOptionalDrawOne
            }
            InspectionRoute::RevealAutomaticAndTrash(trash)
                if self.zones().owned(player, SeatZone::Trash) == Some(trash) =>
            {
                PrefixSelection::RevealThenAutomatic
            }
            InspectionRoute::DrawAndTrash(_) | InspectionRoute::RevealAutomaticAndTrash(_) => {
                return Err(VmError::InvalidChoice.into());
            }
            InspectionRoute::RevealAndRecycle => PrefixSelection::LookThenOptionalRevealOne,
            InspectionRoute::DrawOneAndRecycle => PrefixSelection::LookThenChooseOne,
            InspectionRoute::TakeOneAndRecycle => PrefixSelection::LookThenTakeOne,
            InspectionRoute::RevealAutomaticAndRecycle => PrefixSelection::RevealThenAutomatic,
        };
        let Some(captured) = PrefixInspection::capture(
            &self.entry.world,
            self.pack,
            player,
            deck,
            max_count,
            selection,
            filter,
        )?
        else {
            return Ok(HostStep::Complete(applied(0, None)));
        };
        let Some(request) = captured.request() else {
            let resolved = captured.resolve(&self.entry.world, None)?;
            return Ok(HostStep::Complete(
                self.apply_deck_inspection(origin, resolved, route)?,
            ));
        };
        let (ChoiceKind::Entities { candidates, .. } | ChoiceKind::Entity { candidates, .. }) =
            &request.kind
        else {
            return Err(VmError::InvalidChoice.into());
        };
        let actions = candidates
            .iter()
            .map(|&card| ActionSpec {
                kind: INSPECT_DECK_CARD,
                subject: Some(card),
                ..ActionSpec::default()
            })
            .collect();
        let payload = captured.payload();
        self.deck_inspection = Some(DeckInspection {
            captured,
            route,
            actions,
            request: None,
        });
        Ok(HostStep::NeedChoice { request, payload })
    }

    pub(super) fn sync_deck_inspection(&mut self, progress: &Progress) -> Result<()> {
        let (Some(pending), Progress::NeedChoice(ballot)) = (&self.deck_inspection, progress)
        else {
            return Ok(());
        };
        if pending
            .request
            .is_some_and(|(_, ticket)| ticket == ballot.ticket)
        {
            return Ok(());
        }
        if pending.captured.request().as_ref() != Some(&ballot.request) {
            return Err(VmError::InvalidChoice.into());
        }
        let request = self.next_priority_request()?;
        let actions = pending.actions.clone();
        self.rebuild_observers(Some(ProjectionBallot {
            active: ballot.request.player,
            schema: ballot.request.kind.schema(),
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.deck_inspection
            .as_mut()
            .expect("inspection is pending")
            .request = Some((request, ballot.ticket));
        Ok(())
    }

    pub fn submit_deck_inspection(
        &mut self,
        actor: SeatId,
        response: DeckInspectionResponse<'_>,
    ) -> Result<ChainProgress> {
        let pending = self
            .deck_inspection
            .as_ref()
            .ok_or(BallotError::StaleRequest)?;
        let (request, ticket) = pending.request.ok_or(BallotError::StaleRequest)?;
        if actor != pending.captured.player() {
            return Err(BallotError::WrongSeat.into());
        }
        if request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        let observer = &self.entry.observers[usize::from(actor.index())];
        let view = observer.observe_view();
        let candidates = view.candidates.ok_or(BallotError::StaleProjection)?;
        if response.options.len() > 1
            || candidates.len() != pending.actions.len()
            || view.choice_schema
                != pending
                    .captured
                    .request()
                    .map(|request| request.kind.schema())
            || matches!(
                pending.route,
                InspectionRoute::DrawOneAndRecycle | InspectionRoute::TakeOneAndRecycle
            ) && response.options.len() != 1
        {
            return Err(BallotError::InvalidOption.into());
        }
        let cards = response
            .options
            .iter()
            .map(|&index| {
                let actual = candidates
                    .get(usize::from(index))
                    .ok_or(BallotError::InvalidOption)?;
                let expected = pending.actions[usize::from(index)];
                let card = actual
                    .subject
                    .and_then(|handle| observer.resolve_handle(&self.entry.world, handle))
                    .filter(|&card| expected.subject == Some(card) && expected.kind == actual.kind)
                    .ok_or(BallotError::StaleProjection)?;
                Ok(card)
            })
            .collect::<std::result::Result<Vec<_>, BallotError>>()?;
        self.resume_effect(ticket, actor, &ChoiceAnswer::Entities(cards))
    }

    pub(super) fn resume_optional_draw_inspection(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> Result<HostStep<VmOutcome>> {
        let pending = self
            .deck_inspection
            .as_ref()
            .ok_or(VmError::InvalidChoice)?;
        if pending.captured.payload() != payload || pending.captured.player() != origin.actor {
            return Err(VmError::InvalidChoice.into());
        }
        let result = pending.captured.resolve(&self.entry.world, Some(answer))?;
        if result.reveal_selected {
            self.deck_inspection = None;
            return self.expose_selected(origin, result);
        }
        let outcome = self.apply_deck_inspection(origin, result, pending.route)?;
        self.deck_inspection = None;
        self.rebuild_observers(None)?;
        Ok(HostStep::Complete(outcome))
    }

    /// Resource additions that occur *as* the card is revealed are immediate.
    /// The card is still in the deck and no affordability check has run yet.
    pub(super) fn apply_deck_reveal(&mut self, player: SeatId, object: EntityRef) -> Result<()> {
        let Some(kind) = self.event_kind("immediate_deck_reveal") else {
            return Ok(());
        };
        let definition = self.card_definition(object).ok_or(VmError::InvalidChoice)?;
        if !self.rules.triggers.card_observes(definition, kind) {
            return Ok(());
        }
        let event = self.caused_board_event(kind, player, Some(object), Some(object));
        let captures = self.rules.triggers.capture_filtered(
            self.world(),
            &self.view(),
            &event,
            self.turn.active(),
            |_, _| 0,
            |donor| donor == object,
        )?;
        self.apply_immediate_adds(captures)
    }

    /// Inspect privately without firing reveal reactions or publishing identities.
    pub(super) fn look_at_deck_prefix(
        &mut self,
        viewers: &[SeatId],
        cards: &[EntityRef],
    ) -> Result<VmOutcome> {
        let [player] = viewers else {
            return Err(VmError::InvalidChoice.into());
        };
        let deck = self
            .zones()
            .owned(*player, SeatZone::Deck)
            .ok_or(VmError::InvalidChoice)?;
        if !self
            .view()
            .zone_members(deck)
            .is_some_and(|members| members.starts_with(cards))
        {
            return Err(VmError::InvalidChoice.into());
        }
        for &object in cards {
            self.predict.mark_private_deck_card(*player, object, deck);
        }
        Ok(applied(i32::try_from(cards.len())?, None))
    }

    pub(super) fn reveal_deck_prefix(
        &mut self,
        origin: Origin,
        cards: &[EntityRef],
    ) -> Result<VmOutcome> {
        let Window::Resolving(item) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice.into());
        };
        let player = cards
            .first()
            .and_then(|&card| self.owner(card))
            .unwrap_or(origin.actor);
        let deck = if let Some(zone) = cards.first().and_then(|&card| self.entity_zone(card))
            && self.zones().owned(player, SeatZone::RuneDeck) == Some(zone)
        {
            zone
        } else {
            self.zones()
                .owned(player, SeatZone::Deck)
                .ok_or(VmError::InvalidChoice)?
        };
        if !self
            .view()
            .zone_members(deck)
            .is_some_and(|objects| objects.starts_with(cards))
        {
            return Err(VmError::InvalidChoice.into());
        }
        for &object in cards {
            let card = self.card_definition(object).ok_or(VmError::InvalidChoice)?;
            self.apply_deck_reveal(player, object)?;
            self.predict
                .mark_public_deck_card(&self.entry.world, object, deck);
            self.information_events
                .push(InformationEvent::InspectedDeckCardRevealed { item, player, card });
        }
        Ok(applied(i32::try_from(cards.len())?, None))
    }

    pub(super) fn recycle_revealed(
        &mut self,
        origin: Origin,
        remainder: Vec<EntityRef>,
    ) -> Result<()> {
        if !remainder.is_empty() {
            self.apply_deck_inspection(
                origin,
                PrefixResolution {
                    selected: None,
                    reveal_selected: false,
                    draw_selected: false,
                    remainder,
                },
                InspectionRoute::RevealAndRecycle,
            )?;
        }
        self.predict.retain_live(&self.entry.world);
        Ok(())
    }

    pub(super) fn apply_deck_inspection(
        &mut self,
        origin: Origin,
        result: PrefixResolution,
        route: InspectionRoute,
    ) -> Result<VmOutcome> {
        let player = origin.actor;
        let zones = self.zones();
        let hand = zones
            .owned(player, SeatZone::Hand)
            .ok_or(VmError::InvalidChoice)?;
        let randomized = matches!(
            route,
            InspectionRoute::RevealAndRecycle
                | InspectionRoute::DrawOneAndRecycle
                | InspectionRoute::TakeOneAndRecycle
                | InspectionRoute::RevealAutomaticAndRecycle
        );
        let automatic = matches!(
            route,
            InspectionRoute::RevealAutomaticAndRecycle
                | InspectionRoute::RevealAutomaticAndTrash(_)
        );
        let exposed = if automatic || result.reveal_selected {
            result.selected.or_else(|| {
                automatic
                    .then(|| result.remainder.first().copied())
                    .flatten()
            })
        } else {
            None
        };
        if let Some(object) = exposed {
            self.apply_deck_reveal(player, object)?;
        }
        let mut rng = self.entry.rng.clone();
        let (remainder, destination) = match route {
            InspectionRoute::DrawAndTrash(trash)
            | InspectionRoute::RevealAutomaticAndTrash(trash) => (result.remainder, trash),
            InspectionRoute::RevealAndRecycle
            | InspectionRoute::DrawOneAndRecycle
            | InspectionRoute::TakeOneAndRecycle
            | InspectionRoute::RevealAutomaticAndRecycle => (
                result.randomized_bottom(&mut rng)?,
                zones
                    .owned(player, SeatZone::Deck)
                    .ok_or(VmError::InvalidChoice)?,
            ),
        };
        let world = &mut self.entry.world;
        let mut draw = Vec::new();
        let mut moved_remainder = Vec::with_capacity(remainder.len());
        let mark = world.begin()?;
        let moved = (|| {
            if let Some(card) = result.selected {
                draw.push(move_to_end(world, card, hand)?);
            }
            for card in remainder {
                moved_remainder.push(move_to_end(world, card, destination)?);
            }
            Ok::<_, WorldError>(())
        })();
        if let Err(error) = moved {
            world.rollback(mark)?;
            return Err(error.into());
        }
        world.commit(mark)?;
        if randomized {
            self.entry.rng = rng;
        }
        let count = draw.len();
        let mut events = Vec::new();
        if let Some(exposed) = exposed.and_then(|reference| world.bind_entity(reference.entity))
            && let Window::Resolving(item) = self.turn.priority().window()
            && let Some(card) = world.resolve_entity(exposed)
        {
            if draw.is_empty() && randomized {
                self.predict
                    .mark_public_deck_card(world, exposed, destination);
            } else if !draw.is_empty() {
                self.information.remember_public_hand_card(exposed, hand);
            }
            self.information_events
                .push(InformationEvent::InspectedDeckCardRevealed {
                    item,
                    player,
                    card: card.definition,
                });
        }
        // Putting the chosen card into hand is not a Draw.
        if !draw.is_empty() && !matches!(route, InspectionRoute::TakeOneAndRecycle) {
            events.push(DeckEvent::Taken {
                action: DeckAction::Draw,
                cards: draw,
            });
        }
        if result.reveal_selected
            && let Some(kind) = self.event_kind("inspected_card_drawn")
            && let Some(Item::Trigger { prepared, .. }) = self
                .turn
                .priority()
                .chain()
                .iter()
                .find(|entry| Some(entry.id.get()) == origin.chain_item)
                .map(|entry| &entry.payload)
            && prepared.capture.origin.source == origin.source
            && self
                .rules
                .triggers
                .card_observes(prepared.capture.donor_definition, kind)
            && let Some(subject) = result
                .selected
                .and_then(|card| self.world().bind_entity(card.entity))
        {
            // "If you revealed ... do this" creates a separate targeted
            // item. Only the rule that performed this inspection observes it.
            let event = self.caused_board_event(kind, player, Some(subject), Some(origin.source));
            let captures = self.rules.triggers.capture_linked(
                self.world(),
                &self.view(),
                &event,
                &prepared.capture,
            )?;
            self.observe_causal_event_and_triggers(&event, &captures);
            self.append_trigger_captures(captures)?;
        }
        if !moved_remainder.is_empty() {
            let event = if randomized {
                DeckEvent::Recycled(moved_remainder)
            } else {
                DeckEvent::Trashed(moved_remainder)
            };
            events.push(event);
        }
        self.predict.retain_live(&self.entry.world);
        self.record_deck_outcome(DeckOutcome {
            player,
            count: count as u32,
            winner: None,
            events,
        })?;
        // A single automatic reveal has one unambiguous destination even
        // when it missed the filter. Empty inspections returned earlier.
        Ok(applied(
            count as i32,
            if count != 0 {
                Some(hand)
            } else if automatic {
                Some(destination)
            } else {
                None
            },
        ))
    }
}

fn move_to_end(
    world: &mut WorldState,
    card: EntityRef,
    zone: ZoneId,
) -> std::result::Result<DeckCard, WorldError> {
    let definition = world
        .resolve_entity(card)
        .ok_or(WorldError::NoEntity(card.entity))?
        .definition;
    let slot = world.members(zone).ok_or(WorldError::NoZone(zone))?.len();
    let slot = slot - usize::from(world.locate(card.entity).is_some_and(|at| at.zone == zone));
    let slot = u16::try_from(slot).map_err(|_| WorldError::ZoneCapacity)?;
    world.move_entity(
        card.entity,
        Location { zone, slot },
        IncarnationChange::Advance,
    )?;
    let object = world
        .bind_entity(card.entity)
        .ok_or(WorldError::NoEntity(card.entity))?;
    Ok(DeckCard { object, definition })
}
