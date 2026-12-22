//! Committed battlefield action receipts and public deck-top disclosures.

use tcg_core::observation::ActionSpec;
use tcg_ir::vm::{ChoiceKind, ChoiceRequest, Immediate};

use super::*;
use crate::has_type;

pub(super) const SHOWDOWN_EVENT: &str = "showdown_began_here";
pub(super) const UNIT_RETURNED_EVENT: &str = "unit_returned_to_hand";
pub(super) const REVEAL_TOP_RULE: &str = "reveal_top_and_draw_spell";
pub(super) const DETACH_RULE: &str = "offer_detach_declared_equipment";

pub const DETACH_EQUIPMENT: u16 = 0x282;
pub const KEEP_EQUIPMENT: u16 = 0x283;
const DETACH_PAYLOAD: ResumePayload = ResumePayload([b'T'; 64]);

#[derive(Clone, Copy)]
pub(super) struct ActionObservers {
    pub reveal_top: Option<u16>,
    pub detach: Option<u16>,
    showdown: Option<EventKind>,
    unit_returned: Option<EventKind>,
    unit: u32,
    spell: u32,
    gear: u32,
    pub(super) attached: Option<u32>,
}

impl ActionObservers {
    pub(super) fn read(pack: &ArchivedGamePack) -> Result<Self> {
        let event = |name| {
            pack_symbol(pack, "event", name)
                .map(u16::try_from)
                .transpose()
                .map(|id| id.map(EventKind))
        };
        let card_type =
            |name| pack_symbol(pack, "card_type", name).ok_or(MatchError::MissingSymbol(name));
        Ok(Self {
            reveal_top: pack_symbol(pack, "dialect_op", REVEAL_TOP_RULE)
                .map(u16::try_from)
                .transpose()?,
            detach: pack_symbol(pack, "dialect_op", DETACH_RULE)
                .map(u16::try_from)
                .transpose()?,
            showdown: event(SHOWDOWN_EVENT)?,
            unit_returned: event(UNIT_RETURNED_EVENT)?,
            unit: card_type("unit")?,
            spell: card_type("spell")?,
            gear: card_type("gear")?,
            attached: pack_symbol(pack, "relation", "attached"),
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct EquipmentDetach {
    origin: Origin,
    gear: EntityRef,
    host: EntityRef,
    ballot: Option<(NonZeroU32, u64)>,
}

impl EquipmentDetach {
    pub(super) const fn source_and_host(&self) -> (EntityRef, EntityRef) {
        (self.gear, self.host)
    }

    pub(super) fn prompt(self) -> Option<(NonZeroU32, SeatId)> {
        self.ballot.map(|(request, _)| (request, self.origin.actor))
    }
}

impl DuelObservation<'_> {
    pub const fn detach_equipment_request(&self) -> Option<NonZeroU32> {
        self.detach_equipment_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn capture_showdown_beginning(
        &mut self,
        attacker: SeatId,
        battlefield: ZoneId,
    ) -> Result<()> {
        let Some(kind) = self.rules.action_observers.showdown else {
            return Ok(());
        };
        let observes = self.world().members(battlefield).is_some_and(|members| {
            members.iter().any(|&member| {
                self.world()
                    .entity(member)
                    .is_some_and(|state| self.rules.triggers.has_event(state.definition, kind))
            })
        });
        if !observes {
            return Ok(());
        }
        let mut event = self.caused_board_event(kind, attacker, None, None);
        event.payload.to = Some(battlefield);
        self.capture_event(&event, |_, _| 0)?;
        Ok(())
    }

    pub(super) fn capture_site_unit_return(
        &mut self,
        before: LkiSnapshot,
        destination: ZoneId,
    ) -> Result<()> {
        let Some(kind) = self.rules.action_observers.unit_returned else {
            return Ok(());
        };
        let Some(receiver) = self.world().zone(destination).and_then(|zone| zone.owner) else {
            return Ok(());
        };
        if self.zones().owned(receiver, SeatZone::Hand) != Some(destination) {
            return Ok(());
        }
        let Some(site) = self
            .battlefield_sources()
            .find(|site| site.site == before.location.zone)
        else {
            return Ok(());
        };
        if !self.rules.triggers.has_event(site.definition, kind)
            || !has_type(
                &self.pack.cards[before.state.definition.0 as usize],
                self.rules.action_observers.unit,
            )
        {
            return Ok(());
        }
        let arrived = self
            .world()
            .bind_entity(before.entity.entity)
            .filter(|&arrived| {
                self.world()
                    .locate(arrived.entity)
                    .map(|location| location.zone)
                    == Some(destination)
                    && self.world().same_object(arrived, before.entity)
            });
        let Some(arrived) = arrived else {
            return Ok(());
        };
        let mut event = self.caused_board_event(kind, receiver, Some(arrived), Some(arrived));
        event.payload.from = Some(site.site);
        event.payload.to = Some(destination);
        event.lki.push(before);
        let captures = self.rules.triggers.capture_filtered(
            self.world(),
            &self.view(),
            &event,
            self.turn.active(),
            |_, _| 0,
            |donor| donor == site.card,
        )?;
        self.observe_causal_event_and_triggers(&event, &captures);
        self.append_trigger_captures(captures)?;
        Ok(())
    }

    pub(super) fn reveal_top_and_draw_spell(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        if !arguments.is_empty() {
            return Err(VmError::Malformed(
                "public deck top rule takes no arguments",
            ));
        }
        self.inspect_for_dialect(origin, 1, inspection_replacements::Continuation::DrawSpell)
            .map_err(inspection_replacements::failure)
    }

    pub(super) fn reveal_spell_at_top(&mut self, origin: Origin) -> Result<()> {
        let Window::Resolving(item) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice.into());
        };
        if origin.chain_item != Some(item.get()) {
            return Err(VmError::InvalidChoice.into());
        }
        let player = origin.actor;
        let deck = self
            .zones()
            .owned(player, SeatZone::Deck)
            .ok_or(VmError::InvalidChoice)?;
        let Some(&top) = self.world().members(deck).and_then(|cards| cards.first()) else {
            return Ok(());
        };
        let card = self
            .world()
            .entity(top)
            .ok_or(WorldError::NoEntity(top))?
            .definition;
        let drawn = has_type(
            &self.pack.cards[card.0 as usize],
            self.rules.action_observers.spell,
        );
        let object = self
            .world()
            .bind_entity(top)
            .ok_or(WorldError::NoEntity(top))?;
        self.apply_deck_reveal(player, object)?;
        self.information_events
            .push(InformationEvent::DeckTopRevealed { item, player, card });
        if drawn {
            self.take_cards(player, DeckAction::Draw, 1)?;
            let hand = self
                .zones()
                .owned(player, SeatZone::Hand)
                .ok_or(VmError::InvalidChoice)?;
            let handle = self
                .world()
                .bind_entity(top)
                .ok_or(WorldError::NoEntity(top))?;
            self.information.remember_public_hand_card(handle, hand);
        } else {
            self.predict
                .mark_public_deck_card(&self.entry.world, object, deck);
        }
        self.rebuild_observers(None)
    }

    pub(super) fn start_equipment_detach(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        if !arguments.is_empty() {
            return Err(VmError::Malformed("equipment detach takes no arguments"));
        }
        let Window::Resolving(item) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == item && origin.chain_item == Some(item.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        if self.event_kind("battlefield_conquer") != Some(prepared.capture.event)
            || prepared.capture.origin.actor != origin.actor
            || prepared.capture.origin.source != origin.source
        {
            return Err(VmError::InvalidChoice);
        }
        let mut targets = prepared.targets.values().flatten();
        let (Some(&gear), None) = (targets.next(), targets.next()) else {
            return Ok(HostStep::Complete(()));
        };
        let Some(host) = self.live_equipment_host(origin.actor, gear) else {
            return Ok(HostStep::Complete(()));
        };
        self.equipment_detach = Some(EquipmentDetach {
            origin,
            gear,
            host,
            ballot: None,
        });
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player: origin.actor,
                kind: ChoiceKind::Modes {
                    candidates: vec![0, 1],
                },
            },
            payload: DETACH_PAYLOAD,
        })
    }

    fn live_equipment_host(&self, actor: SeatId, gear: EntityRef) -> Option<EntityRef> {
        let view = self.view();
        let kind = self.rules.action_observers;
        let state = self.world().resolve_entity(gear)?;
        if !self
            .entity_zone(gear)
            .is_some_and(|zone| self.is_board_zone(zone))
            || self.controller(gear) != Some(actor)
            || !has_type(&self.pack.cards[state.definition.0 as usize], kind.gear)
        {
            return None;
        }
        let host = self.facts.relation_target(kind.attached?, gear)?;
        let zone = view.entity_zone(host)?;
        self.is_board_zone(zone).then_some(host)
    }

    pub(super) fn resume_equipment_detach(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let offer = self.equipment_detach.ok_or(VmError::InvalidChoice)?;
        if payload != DETACH_PAYLOAD
            || offer.origin != origin
            || !matches!(answer, ChoiceAnswer::Mode(0 | 1))
        {
            return Err(VmError::InvalidChoice);
        }
        if *answer == ChoiceAnswer::Mode(0)
            && let Some(attached) = self.rules.action_observers.attached
            && self.live_equipment_host(origin.actor, offer.gear) == Some(offer.host)
        {
            self.facts
                .set_relation(attached, offer.gear, offer.host, false);
            if let Err(error) = self.refresh_witness_layers() {
                self.facts
                    .set_relation(attached, offer.gear, offer.host, true);
                return Err(VmError::HostFailure(error.to_string()));
            }
            self.board_resolution.affects_lethality(origin.actor);
        }
        self.equipment_detach = None;
        self.rebuild_observers(None)
            .map_err(|error| VmError::HostFailure(error.to_string()))?;
        Ok(HostStep::Complete(()))
    }

    pub(super) fn sync_equipment_detach(&mut self, progress: &Progress) -> Result<()> {
        let (Some(mut offer), Progress::NeedChoice(choice)) = (self.equipment_detach, progress)
        else {
            return Ok(());
        };
        if offer.ballot.is_some() {
            return Ok(());
        }
        let request = self.next_priority_request()?;
        let actions = [DETACH_EQUIPMENT, KEEP_EQUIPMENT].map(|kind| ActionSpec {
            kind,
            subject: Some(offer.gear),
            ..ActionSpec::default()
        });
        self.rebuild_observers(Some(ProjectionBallot {
            active: offer.origin.actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        offer.ballot = Some((request, choice.ticket));
        self.equipment_detach = Some(offer);
        Ok(())
    }

    /// Authenticate the resolving attachment choice shown to the Gear's controller.
    pub fn submit_equipment_detach(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        let offer = self.equipment_detach.ok_or(BallotError::StaleRequest)?;
        let (request, ticket) = offer.ballot.ok_or(BallotError::StaleRequest)?;
        if request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        if actor != offer.origin.actor {
            return Err(BallotError::WrongSeat.into());
        }
        let option = usize::from(response.option);
        let kind = [DETACH_EQUIPMENT, KEEP_EQUIPMENT]
            .get(option)
            .ok_or(BallotError::InvalidOption)?;
        let observer = &self.entry.observers[usize::from(actor.index())];
        let candidate = observer
            .observe_view()
            .candidates
            .and_then(|options| options.get(option));
        if !observer.is_current(self.world())
            || candidate.is_none_or(|candidate| {
                candidate.kind != *kind
                    || candidate
                        .subject
                        .and_then(|subject| observer.resolve_handle(self.world(), subject))
                        != Some(offer.gear)
            })
        {
            return Err(BallotError::StaleProjection.into());
        }
        self.run_effect(|vm, host| {
            vm.resume(host, ticket, actor, &ChoiceAnswer::Mode(option as u32))
        })
    }
}
