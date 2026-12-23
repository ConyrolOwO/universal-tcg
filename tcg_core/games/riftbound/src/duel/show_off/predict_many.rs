//! Owner-only selection of recycled and reordered deck cards.

use tcg_ir::vm::{ChoiceKind, ChoiceRequest, SelectionVisibility};

use super::*;

pub const RECYCLE_SHOWN_DECK_CARD: u16 = 0x28c;
pub const ORDER_SHOWN_DECK_CARD: u16 = 0x28d;
const RECYCLE: ResumePayload = ResumePayload([b'R'; 64]);
const ORDER: ResumePayload = ResumePayload([b'O'; 64]);

#[derive(Clone)]
pub(super) struct PrivatePrediction {
    origin: Origin,
    deck: ZoneId,
    original: Vec<EntityRef>,
    remaining: Vec<EntityRef>,
    recycled: Vec<EntityRef>,
    kept: Vec<EntityRef>,
    projection: Option<(u64, Selection)>,
}

impl PrivatePrediction {
    fn choice(&self, payload: ResumePayload) -> HostStep<()> {
        let max = if payload == RECYCLE {
            u16::try_from(self.remaining.len()).expect("deck fits a world zone")
        } else {
            1
        };
        HostStep::NeedChoice {
            request: ChoiceRequest {
                player: self.origin.actor,
                kind: ChoiceKind::Entities {
                    candidates: self.remaining.clone(),
                    min: u16::from(payload == ORDER),
                    max,
                    visibility: SelectionVisibility::PrivateSearch,
                },
            },
            payload,
        }
    }
}

impl ShowOff {
    pub(in crate::duel) fn prediction_visible(
        &self,
        seat: SeatId,
        object: EntityRef,
        zone: ZoneId,
    ) -> bool {
        self.prediction.as_ref().is_some_and(|prediction| {
            prediction.origin.actor == seat
                && prediction.deck == zone
                && prediction.original.contains(&object)
        })
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(in crate::duel) fn shown_prediction_zone(&self) -> Option<ZoneId> {
        self.show_off
            .prediction
            .as_ref()
            .map(|prediction| prediction.deck)
    }

    pub(in crate::duel) fn shown_prediction_prompt(&self) -> Option<(NonZeroU32, SeatId)> {
        let prediction = self.show_off.prediction.as_ref()?;
        let (_, projection) = prediction.projection.as_ref()?;
        Some((projection.request, prediction.origin.actor))
    }

    pub(in crate::duel) fn start_shown_prediction(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let invalid = || VmError::HostFailure("invalid disclosed Power prediction".into());
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(invalid());
        };
        if !arguments.is_empty()
            || origin.chain_item != Some(id.get())
            || self.show_off.prediction.is_some()
        {
            return Err(invalid());
        }
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .map(|entry| &entry.payload)
        else {
            return Err(invalid());
        };
        if prepared.capture.origin.source != origin.source
            || prepared.capture.origin.actor != origin.actor
        {
            return Err(invalid());
        }
        let count = *self
            .show_off
            .completed
            .get(&origin.source)
            .ok_or_else(invalid)?;
        self.inspect_for_dialect(
            origin,
            count as usize,
            inspection_replacements::Continuation::PrivateOrder,
        )
        .map_err(inspection_replacements::failure)
    }

    pub(in crate::duel) fn start_signed_prefix_prediction(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let invalid = || VmError::HostFailure("invalid signed private prediction".into());
        let [Immediate::Int(count)] = arguments else {
            return Err(invalid());
        };
        let count = u16::try_from(*count)
            .ok()
            .filter(|&count| count != 0)
            .ok_or_else(invalid)?;
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(invalid());
        };
        let Some(entry) = self.turn.priority().chain().last() else {
            return Err(invalid());
        };
        let Item::Trigger { prepared, .. } = &entry.payload else {
            return Err(invalid());
        };
        if entry.id != id
            || origin.chain_item != Some(id.get())
            || prepared.capture.origin.source != origin.source
            || prepared.capture.origin.actor != origin.actor
        {
            return Err(invalid());
        }
        self.inspect_for_dialect(
            origin,
            usize::from(count),
            inspection_replacements::Continuation::PrivateOrder,
        )
        .map_err(inspection_replacements::failure)
    }

    pub(in crate::duel) fn start_private_prediction(
        &mut self,
        origin: Origin,
        count: u32,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let invalid = || VmError::HostFailure("invalid private deck prediction".into());
        if self.show_off.prediction.is_some() {
            return Err(invalid());
        }
        if count == 0 {
            return Ok(HostStep::Complete(()));
        }
        let deck = self
            .zones()
            .owned(origin.actor, SeatZone::Deck)
            .ok_or_else(invalid)?;
        let original: Vec<_> = self
            .world()
            .members(deck)
            .ok_or_else(invalid)?
            .iter()
            .take(count as usize)
            .filter_map(|&id| self.world().bind_entity(id))
            .collect();
        if original.is_empty() {
            return Ok(HostStep::Complete(()));
        }
        let prediction = PrivatePrediction {
            origin,
            deck,
            remaining: original.clone(),
            original,
            recycled: Vec::new(),
            kept: Vec::new(),
            projection: None,
        };
        let step = prediction.choice(RECYCLE);
        self.show_off.prediction = Some(prediction);
        Ok(step)
    }

    pub(in crate::duel) fn resume_shown_prediction(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let Some(mut prediction) = self
            .show_off
            .prediction
            .clone()
            .filter(|prediction| prediction.origin == origin)
        else {
            return Err(VmError::InvalidChoice);
        };
        let ChoiceAnswer::Entities(chosen) = answer else {
            return Err(VmError::InvalidChoice);
        };
        if !chosen.iter().enumerate().all(|(index, object)| {
            prediction.remaining.contains(object) && !chosen[..index].contains(object)
        }) {
            return Err(VmError::InvalidChoice);
        }
        match (payload, chosen.as_slice()) {
            (RECYCLE, choices) => {
                prediction.recycled.extend(
                    prediction
                        .remaining
                        .iter()
                        .copied()
                        .filter(|object| choices.contains(object)),
                );
                prediction
                    .remaining
                    .retain(|object| !choices.contains(object));
            }
            (ORDER, [object]) => {
                prediction.kept.push(*object);
                prediction.remaining.retain(|candidate| candidate != object);
            }
            _ => return Err(VmError::InvalidChoice),
        }
        if prediction.remaining.len() > 1 {
            prediction.projection = None;
            let step = prediction.choice(ORDER);
            self.show_off.prediction = Some(prediction);
            return Ok(step);
        }
        prediction.kept.extend(prediction.remaining.iter().copied());
        self.finalize_shown_prediction(&prediction)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        self.show_off.prediction = None;
        Ok(HostStep::Complete(()))
    }

    fn finalize_shown_prediction(&mut self, prediction: &PrivatePrediction) -> Result<()> {
        let world = &mut self.entry.world;
        let cards = world
            .members(prediction.deck)
            .ok_or(WorldError::NoZone(prediction.deck))?;
        if !cards.starts_with(
            &prediction
                .original
                .iter()
                .map(|card| card.entity)
                .collect::<Vec<_>>(),
        ) || prediction
            .original
            .iter()
            .any(|&card| world.resolve_entity(card).is_none())
        {
            return Err(BallotError::StaleProjection.into());
        }
        let bottom = u16::try_from(cards.len() - 1).map_err(|_| BallotError::StaleProjection)?;
        let place = |world: &mut WorldState, card: EntityRef, slot| {
            world.move_entity(
                card.entity,
                Location {
                    zone: prediction.deck,
                    slot,
                },
                IncarnationChange::Preserve,
            )
        };
        // CR 417.5: simultaneously recycled cards go under the deck in random order.
        let mut rng = self.entry.rng.clone();
        let mut recycled = prediction.recycled.clone();
        if !self.rules.compat.prior_merge() {
            tcg_core::random::shuffle(&mut recycled, &mut rng)?;
        }
        let mark = world.begin()?;
        let result = (|| {
            for &card in &recycled {
                place(world, card, bottom)?;
            }
            for &card in prediction.kept.iter().rev() {
                place(world, card, 0)?;
            }
            Ok::<_, WorldError>(())
        })();
        if let Err(error) = result {
            world.rollback(mark)?;
            return Err(error.into());
        }
        world.commit(mark)?;
        if self.rules.compat.prior_merge() {
            for &card in &prediction.original {
                self.predict
                    .mark_private_deck_card(prediction.origin.actor, card, prediction.deck);
            }
            return Ok(());
        }
        self.entry.rng = rng;
        self.predict
            .forget_cards(prediction.deck, &prediction.original);
        if !recycled.is_empty() {
            self.capture_card_recycle(prediction.origin.actor)?;
        }
        // A single card has a known bottom position. Shuffled groups do not.
        if let [card] = recycled.as_slice() {
            self.predict
                .mark_private_deck_card(prediction.origin.actor, *card, prediction.deck);
        }
        for &card in &prediction.kept {
            self.predict
                .mark_private_deck_card(prediction.origin.actor, card, prediction.deck);
        }
        Ok(())
    }

    pub(in crate::duel) fn sync_shown_prediction(&mut self, progress: &Progress) -> Result<()> {
        let (Some(prediction), Progress::NeedChoice(ballot)) =
            (self.show_off.prediction.as_ref(), progress)
        else {
            return Ok(());
        };
        if prediction
            .projection
            .as_ref()
            .is_some_and(|(ticket, _)| *ticket == ballot.ticket)
        {
            return Ok(());
        }
        let ChoiceKind::Entities {
            candidates, min, ..
        } = &ballot.request.kind
        else {
            return Err(VmError::InvalidChoice.into());
        };
        let kind = if *min == 0 {
            RECYCLE_SHOWN_DECK_CARD
        } else {
            ORDER_SHOWN_DECK_CARD
        };
        let selection = Selection {
            actor: prediction.origin.actor,
            request: self.next_priority_request()?,
            window: self.turn.priority().window(),
            schema: ballot.request.kind.schema(),
            actions: candidates
                .iter()
                .map(|&card| ActionSpec {
                    kind,
                    subject: Some(card),
                    ..ActionSpec::default()
                })
                .collect(),
        };
        self.rebuild_observers(Some(selection.projection()))?;
        self.priority_sequence = selection.request.get();
        self.show_off
            .prediction
            .as_mut()
            .expect("prediction is pending")
            .projection = Some((ballot.ticket, selection));
        Ok(())
    }

    pub fn submit_shown_prediction(
        &mut self,
        actor: SeatId,
        response: ShowOffResponse<'_>,
    ) -> Result<ChainProgress> {
        let prediction = self
            .show_off
            .prediction
            .as_ref()
            .ok_or(BallotError::StaleRequest)?;
        let (ticket, selection) = prediction
            .projection
            .as_ref()
            .ok_or(BallotError::StaleRequest)?;
        let cache = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let selected = selection.bind(
            self.world(),
            self.turn.priority().window(),
            cache,
            actor,
            response,
        )?;
        let answer = ChoiceAnswer::Entities(selected.into_iter().flatten().collect());
        let ticket = *ticket;
        self.run_effect(|vm, host| vm.resume(host, ticket, actor, &answer))
    }
}
