//! Synchronous replacements on an ordered inspection (CR 370.1.c.1).
//! The suspended continuation owns the original limit and stopping predicate.
//! A preparatory look changes the deck before the prefix is read. A simultaneous
//! replacement, in contrast, consumes a position without revealing that object.
use super::*;
use tcg_ir::vm::{
    Audience, ChoiceKind, ChoiceRequest, RevealPrefix, SelectionVisibility, TargetBindings, VmHost,
};

pub(super) const INSPECTION: ResumePayload = ResumePayload([0x93; 64]);

#[derive(Clone)]
pub(super) enum Continuation {
    Intent(Box<VmIntent>),
    PrivateOrder,
    OfferFromDeck(ChainId),
    DrawSpell,
    Selected(Box<tcg_ir::vm::PrefixResolution>),
}

/// Meaning of the acting player's private optional inspection selection.
/// The session also projects this value in the candidate's flags.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
#[repr(u16)]
pub enum InspectionChoice {
    Banish = 1,
    Play = 2,
    Recycle = 3,
}

#[derive(Clone, Copy)]
enum Decision {
    Banish { preparing: bool },
    Play,
    Recycle,
}

#[derive(Clone)]
pub(super) struct Inspection {
    origin: Origin,
    viewer: SeatId,
    deck: ZoneId,
    // Remaining preparatory looks. Each replacement applies only once.
    prepare: usize,
    remaining: usize,
    cursor: usize,
    prefix: Option<RevealPrefix>,
    resume: Continuation,
    choice: Option<(Decision, EntityRef)>,
}

/// Execute the archived preparatory replacement, checking both the viewer and
/// the event-supplied zone. Do not turn private looks into public reveals.
struct PrepareLooks {
    viewer: SeatId,
    deck: ZoneId,
    count: usize,
}
impl ExprHost for PrepareLooks {
    fn entities(&self) -> Vec<EntityRef> {
        Vec::new()
    }
}
impl VmHost for PrepareLooks {
    fn emit(
        &mut self,
        origin: Origin,
        intent: VmIntent,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let VmIntent::InspectTop { player, zone } = intent else {
            return Err(VmError::InvalidChoice);
        };
        if player != self.viewer || origin.actor != player || zone != self.deck {
            return Err(VmError::InvalidChoice);
        }
        self.count += 1;
        Ok(HostStep::Complete(applied(1, None)))
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    fn before_public_inspection(&self, viewer: SeatId, deck: ZoneId) -> Result<usize> {
        let Some(kind) = self.event_kind("before_deck_reveal") else {
            return Ok(0);
        };
        let mut event = self.caused_board_event(kind, viewer, None, None);
        event.payload.from = Some(deck);
        let captures = self.rules.triggers.capture_filtered(
            self.world(),
            &self.view(),
            &event,
            self.turn.active(),
            |_, _| 0,
            |_| true,
        )?;
        let mut host = PrepareLooks {
            viewer,
            deck,
            count: 0,
        };
        for capture in captures {
            let mut vm = Vm::new(
                self.pack,
                capture.donor_definition,
                capture.slot,
                capture.origin,
                TargetBindings::new(),
                capture.captures,
            )?;
            if !matches!(vm.advance(&mut host, 32)?, Progress::Complete(_)) {
                return Err(VmError::Malformed("invalid preparatory inspection").into());
            }
        }
        Ok(host.count)
    }

    fn inspection_capture(
        &self,
        viewer: SeatId,
        card: EntityRef,
    ) -> Result<Option<CapturedTrigger>> {
        let Some(kind) = self.event_kind("immediate_deck_inspection") else {
            return Ok(None);
        };
        if self.owner(card) != Some(viewer)
            || !self.rules.triggers.card_observes(
                self.card_definition(card).ok_or(VmError::InvalidChoice)?,
                kind,
            )
        {
            return Ok(None);
        }
        let event = self.caused_board_event(kind, viewer, Some(card), Some(card));
        let mut captures = self.rules.triggers.capture_filtered(
            self.world(),
            &self.view(),
            &event,
            self.turn.active(),
            |_, _| 0,
            |donor| donor == card,
        )?;
        let Some(capture) = captures.pop() else {
            return Ok(None);
        };
        if !captures.is_empty() || !self.rules.triggers.declaration(&capture)?.optional {
            return Err(VmError::Malformed("expected a single optional self-replacement").into());
        }
        Ok(Some(capture))
    }

    pub(super) fn emit_inspection(
        &mut self,
        origin: Origin,
        intent: VmIntent,
        prefix: Option<RevealPrefix>,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let (viewer, deck, count, public) = match &intent {
            VmIntent::InspectReorder {
                player,
                zone,
                max_count,
            } => (*player, *zone, usize::from(*max_count), false),
            VmIntent::InspectTop { player, zone } => (*player, *zone, 1, false),
            VmIntent::InspectPrefix {
                player,
                zone,
                max_count,
                selection,
                ..
            } => (
                *player,
                *zone,
                usize::from(*max_count),
                *selection == PrefixSelection::RevealThenAutomatic,
            ),
            VmIntent::Reveal { cards, audience } if !cards.is_empty() => {
                let viewer = match audience {
                    Audience::Players(viewers) if viewers.len() == 1 => viewers[0],
                    // A player normally reveals their own deck. An instruction
                    // can explicitly have someone else reveal an opponent's.
                    Audience::All => prefix
                        .as_ref()
                        .and_then(|p| p.revealer)
                        .or_else(|| self.owner(cards[0]))
                        .ok_or(VmError::InvalidChoice)?,
                    _ => return self.emit_inner(origin, intent),
                };
                let zone = self.entity_zone(cards[0]).ok_or(VmError::InvalidChoice)?;
                if !self
                    .view()
                    .zone_members(zone)
                    .is_some_and(|members| members.starts_with(cards))
                    || prefix.as_ref().is_some_and(|p| p.zone != zone)
                {
                    return Err(VmError::InvalidChoice);
                }
                (
                    viewer,
                    zone,
                    prefix.as_ref().map_or(cards.len(), |p| p.limit),
                    matches!(audience, Audience::All),
                )
            }
            _ => return self.emit_inner(origin, intent),
        };
        let prepare = if public {
            self.before_public_inspection(viewer, deck)
                .map_err(failure)?
        } else {
            0
        };
        self.advance_inspection(Inspection {
            origin,
            viewer,
            deck,
            remaining: count,
            cursor: 0,
            prepare,
            prefix,
            resume: Continuation::Intent(Box::new(intent)),
            choice: None,
        })
        .map_err(failure)
    }

    pub(super) fn inspect_for_dialect(
        &mut self,
        origin: Origin,
        count: usize,
        resume: Continuation,
    ) -> Result<HostStep<()>> {
        let viewer = origin.actor;
        let deck = self
            .zones()
            .owned(viewer, SeatZone::Deck)
            .ok_or(VmError::InvalidChoice)?;
        let prepare = if matches!(resume, Continuation::PrivateOrder) {
            0
        } else {
            self.before_public_inspection(viewer, deck)?
        };
        Ok(discard(self.advance_inspection(Inspection {
            origin,
            viewer,
            deck,
            remaining: count,
            cursor: 0,
            prepare,
            prefix: None,
            resume,
            choice: None,
        })?))
    }

    /// Revealing a particular card chosen from a private inspection is a
    /// distinct public action. Recheck the selected object, not an arbitrary
    /// new top card, after any preparatory replacement.
    pub(super) fn expose_selected(
        &mut self,
        origin: Origin,
        result: tcg_ir::vm::PrefixResolution,
    ) -> Result<HostStep<VmOutcome>> {
        let viewer = origin.actor;
        let deck = self
            .zones()
            .owned(viewer, SeatZone::Deck)
            .ok_or(VmError::InvalidChoice)?;
        let prepare = self.before_public_inspection(viewer, deck)?;
        self.advance_inspection(Inspection {
            origin,
            viewer,
            deck,
            prepare,
            remaining: 1,
            cursor: 0,
            prefix: None,
            resume: Continuation::Selected(Box::new(result)),
            choice: None,
        })
    }

    fn ask_inspection(
        &mut self,
        mut plan: Inspection,
        decision: Decision,
        card: EntityRef,
    ) -> Result<HostStep<VmOutcome>> {
        let player = plan.viewer;
        if !matches!(decision, Decision::Play) {
            self.predict.mark_private_deck_card(player, card, plan.deck);
        }
        plan.choice = Some((decision, card));
        self.inspection_pause = Some(Box::new(plan));
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player,
                kind: ChoiceKind::Entities {
                    candidates: vec![card],
                    min: 0,
                    max: 1,
                    visibility: SelectionVisibility::PrivateSearch,
                },
            },
            payload: INSPECTION,
        })
    }

    fn advance_inspection(&mut self, mut plan: Inspection) -> Result<HostStep<VmOutcome>> {
        let cards = self
            .view()
            .zone_members(plan.deck)
            .ok_or(VmError::InvalidChoice)?;
        if plan.prepare > 0
            && let Some(&card) = cards.first()
        {
            plan.prepare -= 1;
            let decision = if self.inspection_capture(plan.viewer, card)?.is_some() {
                Decision::Banish { preparing: true }
            } else {
                Decision::Recycle
            };
            return self.ask_inspection(plan, decision, card);
        }
        if let Continuation::Selected(result) = &mut plan.resume {
            result.remainder.retain(|card| cards.contains(card));
            result.selected = result.selected.filter(|card| cards.contains(card));
            if plan.remaining > 0
                && let Some(card) = result.selected
                && self.inspection_capture(plan.viewer, card)?.is_some()
            {
                plan.remaining = 0;
                return self.ask_inspection(plan, Decision::Banish { preparing: false }, card);
            }
            result.reveal_selected = result.selected.is_some();
            let outcome = self.apply_deck_inspection(
                plan.origin,
                result.as_ref().clone(),
                deck_inspection::InspectionRoute::RevealAndRecycle,
            )?;
            self.rebuild_observers(None)?;
            return Ok(HostStep::Complete(outcome));
        }
        while plan.remaining > 0
            && let Some(&card) = cards.get(plan.cursor)
        {
            plan.remaining -= 1;
            if self.inspection_capture(plan.viewer, card)?.is_some() {
                return self.ask_inspection(plan, Decision::Banish { preparing: false }, card);
            }
            plan.keep(card);
        }
        let count = plan.cursor;
        let origin = plan.origin;
        match plan.resume {
            Continuation::Intent(mut intent) => {
                match intent.as_mut() {
                    VmIntent::Reveal { cards: shown, .. } => {
                        let result = cards[..count].to_vec();
                        if *shown != result
                            && let Some(prefix) = plan.prefix
                        {
                            self.reveal_result = Some((prefix.register, result.clone()));
                        }
                        *shown = result;
                    }
                    _ if count == 0 => return Ok(HostStep::Complete(applied(0, None))),
                    VmIntent::InspectPrefix { max_count, .. }
                    | VmIntent::InspectReorder { max_count, .. } => {
                        *max_count = u16::try_from(count)?
                    }
                    _ => {}
                }
                Ok(self.emit_inner(origin, *intent)?)
            }
            Continuation::Selected(_) => unreachable!("selected-card reveal handled above"),
            _ if count == 0 => Ok(HostStep::Complete(applied(0, None))),
            Continuation::PrivateOrder => Ok(inspection_step(
                self.start_private_prediction(origin, u32::try_from(count)?)?,
            )),
            Continuation::OfferFromDeck(parent) => Ok(inspection_step(
                self.offer_revealed_play(origin, parent, count)?,
            )),
            Continuation::DrawSpell => {
                self.reveal_spell_at_top(origin)?;
                Ok(HostStep::Complete(applied(1, None)))
            }
        }
    }

    pub(super) fn resume_inspection(
        &mut self,
        origin: Origin,
        answer: &ChoiceAnswer,
    ) -> Result<HostStep<VmOutcome>> {
        let mut plan = *self.inspection_pause.take().ok_or(VmError::InvalidChoice)?;
        let (decision, card) = plan.choice.take().ok_or(VmError::InvalidChoice)?;
        let ChoiceAnswer::Entities(chosen) = answer else {
            return Err(VmError::InvalidChoice.into());
        };
        if plan.origin != origin || !(chosen.is_empty() || chosen.as_slice() == [card]) {
            return Err(VmError::InvalidChoice.into());
        }
        let yes = !chosen.is_empty();
        match decision {
            Decision::Play => self.decide_inspection_play(card, yes)?,
            Decision::Recycle => {
                if yes {
                    let length = self
                        .world()
                        .members(plan.deck)
                        .ok_or(VmError::InvalidChoice)?
                        .len();
                    let slot = u16::try_from(length.checked_sub(1).ok_or(VmError::InvalidChoice)?)?;
                    self.entry.world.move_entity(
                        card.entity,
                        Location {
                            zone: plan.deck,
                            slot,
                        },
                        IncarnationChange::Preserve,
                    )?;
                    if let Some(owner) = self.owner(card)
                        && self.zones().owned(owner, SeatZone::Deck) == Some(plan.deck)
                    {
                        self.capture_card_recycle(owner)?;
                    }
                }
            }
            Decision::Banish { preparing } if !yes => {
                if preparing {
                    return self.ask_inspection(plan, Decision::Recycle, card);
                }
                plan.keep(card);
            }
            Decision::Banish { .. } => {
                let capture = self
                    .inspection_capture(plan.viewer, card)?
                    .ok_or(VmError::InvalidChoice)?;
                let mut vm = Vm::new(
                    self.pack,
                    capture.donor_definition,
                    capture.slot,
                    Origin {
                        chain_item: origin.chain_item,
                        ..capture.origin
                    },
                    TargetBindings::new(),
                    capture.captures,
                )?;
                if !matches!(vm.advance(self, 32)?, Progress::Complete(_)) {
                    return Err(
                        VmError::Malformed("invalid synchronous inspection replacement").into(),
                    );
                }
                self.predict.retain_live(&self.entry.world);
                if let Some(source) = self.inspection_play(card)? {
                    return self.ask_inspection(plan, Decision::Play, source);
                }
            }
        }
        self.advance_inspection(plan)
    }
}

impl Inspection {
    pub(super) fn choice_for(&self, seat: SeatId) -> Option<InspectionChoice> {
        if self.viewer != seat {
            return None;
        }
        Some(match self.choice?.0 {
            Decision::Banish { .. } => InspectionChoice::Banish,
            Decision::Play => InspectionChoice::Play,
            Decision::Recycle => InspectionChoice::Recycle,
        })
    }

    fn keep(&mut self, card: EntityRef) {
        self.cursor += 1;
        if self
            .prefix
            .as_ref()
            .is_some_and(|prefix| prefix.stop_after.contains(&card))
        {
            self.remaining = 0;
        }
    }
}

pub(super) fn discard(step: HostStep<VmOutcome>) -> HostStep<()> {
    match step {
        HostStep::Complete(_) => HostStep::Complete(()),
        HostStep::NeedChoice { request, payload } => HostStep::NeedChoice { request, payload },
    }
}

pub(super) fn failure(error: Box<dyn Error + Send + Sync>) -> VmError {
    VmError::HostFailure(error.to_string())
}
