//! Play a copy token first, then place the original producer's typed copy trigger.

use tcg_core::Incarnation;
use tcg_ir::{
    schedule::ReadyTrigger,
    trigger_spec::read_trigger_spec,
    vm::{Immediate, VmTokenDestination, VmValue},
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus};

use super::*;

pub(super) const PLAY_COPY_TOKEN: &str = "play_unit_copy_token";
pub(super) const APPLY_COPY_TOKEN: &str = "apply_unit_copy_token";
const COPY_TOKEN_ENTERED: &str = "unit_copy_token_entered";

#[derive(Clone, Copy)]
enum CopyTarget {
    Fixed(EntityRef),
    Local(ZoneId),
    Producer(ChainId),
}

#[derive(Clone, Copy)]
struct PendingCopy {
    token: EntityRef,
    source: EntityRef,
    definition: CardDefId,
    target: CopyTarget,
    expiry: CopyExpiry,
}

#[derive(Clone, Copy)]
struct CopyExpiry {
    token: EntityRef,
    definition: CardDefId,
    slot: u32,
}

#[derive(Clone, Default)]
pub(super) struct UnitCopies {
    queued: Vec<PendingCopy>,
    on_board: Vec<PendingCopy>,
    temporary: Vec<CopyExpiry>,
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn play_unit_copy_token(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let invalid = || VmError::HostFailure("invalid copy token producer".into());
        let [Immediate::Card(token), Immediate::Int(mode)] = arguments else {
            return Err(invalid());
        };
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(invalid());
        };
        if origin.chain_item != Some(id.get()) {
            return Err(invalid());
        }
        let item = &self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|item| item.id == id)
            .ok_or_else(invalid)?
            .payload;
        let (definition, target, destination) = match (*mode, item) {
            (0, Item::Spell(spell))
                if (spell.paid.actor, spell.paid.source) == (origin.actor, origin.source) =>
            {
                let [binding] = spell.paid.targets.as_slice() else {
                    return Err(invalid());
                };
                let [target] = binding.objects.as_slice() else {
                    return Err(invalid());
                };
                if !self.is_live_unit(*target) {
                    return Ok(HostStep::Complete(()));
                }
                let base = self
                    .zones()
                    .owned(origin.actor, SeatZone::Base)
                    .ok_or_else(invalid)?;
                (spell.definition, CopyTarget::Fixed(*target), base)
            }
            (1, Item::Trigger { prepared, .. })
                if (
                    prepared.capture.origin.actor,
                    prepared.capture.origin.source,
                ) == (origin.actor, origin.source) =>
            {
                let [VmValue::Zone(site)] = prepared.capture.captures.as_slice() else {
                    return Err(invalid());
                };
                if !self.zones().is_battlefield(self.world(), *site) {
                    return Ok(HostStep::Complete(()));
                }
                (
                    prepared.capture.donor_definition,
                    CopyTarget::Local(*site),
                    *site,
                )
            }
            (2, Item::Trigger { prepared, .. })
                if (
                    prepared.capture.origin.actor,
                    prepared.capture.origin.source,
                ) == (origin.actor, origin.source) =>
            {
                let [VmValue::Zone(site)] = prepared.capture.captures.as_slice() else {
                    return Err(invalid());
                };
                if !self.is_board_zone(*site) {
                    return Ok(HostStep::Complete(()));
                }
                (
                    prepared.capture.donor_definition,
                    CopyTarget::Producer(id),
                    *site,
                )
            }
            _ => return Err(invalid()),
        };
        let token = CardDefId(*token);
        let Some(slot) = self.temporary_expiry_slot(token) else {
            return Err(invalid());
        };
        let intent = VmIntent::PlayUnitTokens {
            player: origin.actor,
            token_card: token,
            count: if *mode == 2 { 2 } else { 1 },
            destination: VmTokenDestination::Fixed(destination),
            ready: *mode != 2,
        };
        let result = self
            .emit_fixed_token_play(origin, &intent, None, false)
            .map_err(vm_failure)?;
        let count = usize::try_from(result.actual_count).map_err(|_| invalid())?;
        for offset in 0..count {
            let object = self
                .zones()
                .owned(origin.actor, SeatZone::Chain)
                .and_then(|zone| self.world().members(zone))
                .and_then(|objects| objects.iter().rev().nth(offset))
                .and_then(|&entity| self.world().bind_entity(entity))
                .filter(|&object| self.view().card_definition(object) == Some(token))
                .ok_or_else(invalid)?;
            self.unit_copies.queued.push(PendingCopy {
                token: object,
                source: origin.source,
                definition,
                target,
                expiry: CopyExpiry {
                    token: object,
                    definition: token,
                    slot,
                },
            });
        }
        Ok(HostStep::Complete(()))
    }

    fn is_live_unit(&self, object: EntityRef) -> bool {
        self.entity_zone(object)
            .is_some_and(|zone| self.is_board_zone(zone))
            && self
                .rules
                .symbols
                .card_type_unit
                .is_some_and(|unit| self.view().has_card_type(object, unit) == Some(true))
    }

    pub(super) fn register_granted_temporary(
        &mut self,
        definition: CardDefId,
        targets: impl IntoIterator<Item = EntityRef>,
    ) -> Result<()> {
        let (owner_definition, slot) = self
            .temporary_expiry_slot(definition)
            .map(|slot| (definition, slot))
            .or_else(|| {
                (0..self.pack.cards.len() as u32)
                    .map(CardDefId)
                    .find_map(|card| self.temporary_expiry_slot(card).map(|slot| (card, slot)))
            })
            .ok_or(VmError::Malformed(
                "Temporary grant has no expiry declaration",
            ))?;
        self.unit_copies
            .temporary
            .extend(targets.into_iter().map(|token| CopyExpiry {
                token,
                definition: owner_definition,
                slot,
            }));
        Ok(())
    }

    fn temporary_expiry_slot(&self, token: CardDefId) -> Option<u32> {
        let card = self.pack.cards.get(token.0 as usize)?;
        let start = card.slots.start.to_native();
        (start..start + card.slots.len.to_native()).find(|&slot| {
            let header = &self.pack.bytecode.slots[slot as usize];
            matches!(header.kind, ArchivedSlotKind::Effect)
                && matches!(header.status, ArchivedSlotStatus::Executable)
                && read_trigger_spec(self.pack, token, slot).is_ok_and(|spec| {
                    spec.is_some_and(|spec| {
                        spec.keyword
                            .is_some_and(|keyword| keyword.name == "Temporary")
                            && spec.event.event.name == "beginning_phase_start"
                    })
                })
        })
    }

    pub(super) fn duplicate_queued_copy(&mut self, original: EntityRef, copy_object: EntityRef) {
        if let Some(mut pending_copy) = self
            .unit_copies
            .queued
            .iter()
            .find(|copy| copy.token == original)
            .cloned()
        {
            pending_copy.token = copy_object;
            pending_copy.expiry.token = copy_object;
            self.unit_copies.queued.push(pending_copy);
        }
    }

    pub(super) fn capture_copy_token(
        &mut self,
        token: QueuedTokenPlay,
        object: EntityRef,
    ) -> Result<()> {
        let Some(index) = self
            .unit_copies
            .queued
            .iter()
            .position(|copy| copy.token == token.object)
        else {
            return Ok(());
        };
        let copy = self.unit_copies.queued.remove(index);
        if token.definition != copy.expiry.definition {
            // The original copy token was replaced before its play.
            return Ok(());
        }
        let Some(kind) = self.event_kind(COPY_TOKEN_ENTERED) else {
            return Err(MatchError::MissingSymbol(COPY_TOKEN_ENTERED).into());
        };
        let incarnation = match copy.target {
            CopyTarget::Fixed(_) => copy.source.incarnation.0.checked_add(1).map(Incarnation),
            CopyTarget::Local(_) | CopyTarget::Producer(_) => Some(copy.source.incarnation),
        };
        let Some(source) = self
            .world()
            .bind_entity(copy.source.entity)
            .filter(|&source| {
                Some(source.incarnation) == incarnation
                    && self.view().card_definition(source) == Some(copy.definition)
            })
        else {
            return Ok(());
        };
        if let CopyTarget::Producer(id) = copy.target
            && self
                .unit_copies
                .queued
                .iter()
                .any(|pending| matches!(pending.target,CopyTarget::Producer(other) if id == other))
        {
            // One reflexive trigger for the entire group, after every play.
            self.unit_copies.on_board.push(PendingCopy {
                token: object,
                expiry: CopyExpiry {
                    token: object,
                    ..copy.expiry
                },
                ..copy
            });
            return Ok(());
        }
        let mut event = self.caused_board_event(kind, token.actor, Some(object), Some(source));
        event.payload.to = Some(token.destination);
        let captures = self.rules.triggers.capture_filtered(
            self.world(),
            &self.view(),
            &event,
            self.turn.active(),
            |_, _| 0,
            |donor| donor == source,
        )?;
        if !captures.is_empty() {
            self.unit_copies.on_board.push(PendingCopy {
                token: object,
                source,
                expiry: CopyExpiry {
                    token: object,
                    ..copy.expiry
                },
                ..copy
            });
            self.append_trigger_captures(captures)?;
        }
        Ok(())
    }

    pub(super) fn apply_unit_copy_token(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let invalid = || VmError::HostFailure("invalid copy token trigger".into());
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(invalid());
        };
        if !arguments.is_empty() || origin.chain_item != Some(id.get()) {
            return Err(invalid());
        }
        let Some(Item::Trigger { prepared, .. }) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|item| item.id == id)
            .map(|item| &item.payload)
        else {
            return Err(invalid());
        };
        if (
            prepared.capture.origin.actor,
            prepared.capture.origin.source,
        ) != (origin.actor, origin.source)
        {
            return Err(invalid());
        }
        let Some(VmValue::Entity(token)) = prepared.capture.captures.first() else {
            return Err(invalid());
        };
        let Some(index) = self.unit_copies.on_board.iter().position(|copy| {
            copy.token == *token
                && copy.source == origin.source
                && copy.definition == prepared.capture.donor_definition
        }) else {
            return Err(invalid());
        };
        let copy = self.unit_copies.on_board.remove(index);
        if let CopyTarget::Producer(id) = copy.target {
            let mut recipients = vec![copy.token];
            self.unit_copies.on_board.retain(|pending| {
                if matches!(pending.target,CopyTarget::Producer(other) if id == other) {
                    recipients.push(pending.token);
                    false
                } else {
                    true
                }
            });
            for recipient in recipients {
                if self.is_live_unit(recipient) {
                    self.copy_printed_unit(recipient, Some(copy.definition))
                        .map_err(vm_failure)?;
                }
            }
            return Ok(HostStep::Complete(()));
        }
        if !self.is_live_unit(copy.token) {
            return Ok(HostStep::Complete(()));
        }
        let donor = match copy.target {
            CopyTarget::Producer(_) => unreachable!("grouped producer copies resolved above"),
            CopyTarget::Fixed(donor) => self.is_live_unit(donor).then_some(donor),
            CopyTarget::Local(site) => self
                .rules
                .triggers
                .revalidate(
                    prepared.clone(),
                    &self.view(),
                    FizzlePolicy::KeepIndependentEffects,
                )
                .map_err(|error| VmError::HostFailure(error.to_string()))?
                .and_then(|live| {
                    live.targets.into_values().flatten().find(|&donor| {
                        donor != copy.token
                            && self.is_live_unit(donor)
                            && self.entity_zone(donor) == Some(site)
                    })
                }),
        };
        let definition = donor.and_then(|donor| self.view().card_definition(donor));
        self.copy_printed_unit(copy.token, definition)
            .map_err(vm_failure)?;
        self.unit_copies.temporary.push(copy.expiry);
        Ok(HostStep::Complete(()))
    }

    fn copy_printed_unit(&mut self, recipient: EntityRef, donor: Option<CardDefId>) -> Result<()> {
        let current = self
            .entry
            .world
            .resolve_entity(recipient)
            .ok_or(WorldError::NoEntity(recipient.entity))?;
        let definition = donor.unwrap_or(current.definition);
        let keywords = donor
            .and_then(|donor| self.board.printed_keywords(donor))
            .unwrap_or(current.keywords);
        let temporary = self
            .rules
            .symbols
            .kw_temporary
            .ok_or(MatchError::MissingSymbol("Temporary"))?;
        let keywords = keywords
            .with(u8::try_from(temporary)?, true)
            .ok_or(MatchError::MissingSymbol("Temporary"))?;
        self.entry
            .world
            .set_definition(recipient.entity, definition)?;
        self.entry.world.set_keywords(recipient.entity, keywords)?;
        self.facts.mark_copied_token(recipient);
        self.refresh_witness_layers()?;
        self.rebuild_observers(None)?;
        Ok(())
    }

    pub(super) fn capture_copied_temporary(
        &mut self,
        actor: SeatId,
        pending: &mut Vec<CapturedTrigger>,
    ) {
        self.unit_copies
            .on_board
            .retain(|copy| self.entry.world.resolve_entity(copy.token).is_some());
        let mut remaining = std::mem::take(&mut self.unit_copies.temporary);
        // Temporary can be granted to gear as well as copied units.
        remaining.retain(|expiry| {
            self.entity_zone(expiry.token)
                .is_some_and(|zone| self.is_board_zone(zone))
        });
        if remaining.is_empty() {
            return;
        }
        let temporary = self.rules.symbols.kw_temporary;
        for expiry in &remaining {
            if self.controller(expiry.token) != Some(actor)
                || self.has_keyword(expiry.token, temporary.unwrap_or(u32::MAX)) != Some(true)
                || pending.iter().any(|trigger| {
                    trigger.donor == expiry.token
                        && self.rules.triggers.declaration(trigger).is_ok_and(|spec| {
                            spec.keyword
                                .is_some_and(|keyword| Some(keyword.id) == temporary)
                        })
                })
            {
                continue;
            }
            pending.push(CapturedTrigger::from_reflexive(
                expiry.token,
                expiry.definition,
                ReadyTrigger {
                    origin: Origin {
                        actor,
                        source: expiry.token,
                        chain_item: None,
                    },
                    body_slot: expiry.slot,
                    captures: Vec::new(),
                    optional: false,
                    optional_fee: None,
                },
            ));
        }
        self.unit_copies.temporary = remaining;
    }
}

fn vm_failure(error: Box<dyn Error + Send + Sync>) -> VmError {
    VmError::HostFailure(error.to_string())
}
