//! Attachment-scoped snapshots of a unit's copyable characteristics.

use tcg_core::derived::{LayerDuration, LayerOp, LayerPredicate};
use tcg_core::observation::entity_visible_to;
use tcg_ir::{
    static_spec::read_static_spec,
    vm::{AttachmentEligibility, ChoiceKind, ChoiceRequest, SelectionVisibility},
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus};

use super::*;

const CHOOSE_COPY: ResumePayload =
    ResumePayload(*b"attachment-copy.................................................");

#[derive(Clone, Copy)]
struct PendingCopy {
    origin: Origin,
    gear: EntityRef,
    host: EntityRef,
    outcome: VmOutcome,
}

#[derive(Clone, Copy)]
struct Copy {
    gear: EntityRef,
    host: EntityRef,
    definition: CardDefId,
    instance: u16,
}

#[derive(Clone, Default)]
pub(super) struct EquipmentCopies {
    pending: Option<PendingCopy>,
    active: Vec<Copy>,
    sequence: u16,
}

impl EquipmentCopies {
    pub(super) const fn waiting(&self) -> bool {
        self.pending.is_some()
    }

    pub(super) fn waiting_for(&self, payload: ResumePayload) -> bool {
        self.waiting() && payload == CHOOSE_COPY
    }

    pub(super) fn forget_gear(&mut self, gear: EntityRef) {
        self.active.retain(|copy| copy.gear != gear);
    }

    pub(super) fn changed_faces(&self) -> bool {
        self.sequence != 0
    }

    pub(super) fn has_copies(&self) -> bool {
        !self.active.is_empty()
    }
}

pub(super) fn discard_outcome(step: HostStep<VmOutcome>) -> HostStep<()> {
    match step {
        HostStep::Complete(_) => HostStep::Complete(()),
        HostStep::NeedChoice { request, payload } => HostStep::NeedChoice { request, payload },
    }
}

pub(super) fn vm_failure(error: Box<dyn Error + Send + Sync>) -> VmError {
    VmError::HostFailure(error.to_string())
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn attach_with_followup(
        &mut self,
        origin: Origin,
        relation: u32,
        gear: EntityRef,
        host: EntityRef,
        eligibility: AttachmentEligibility,
    ) -> Result<HostStep<VmOutcome>> {
        if pack_symbol(self.pack, "relation", "bound_card") == Some(relation) {
            let legend = self.entity_zone(host)
                == self.zones().owned(origin.actor, SeatZone::Legend)
                && host == origin.source;
            let donor = self.turn.priority().chain().last().is_some_and(|entry| {
                origin.chain_item == Some(entry.id.get())
                    && matches!(&entry.payload, Item::Trigger { prepared, .. }
                        if prepared.capture.donor == host && prepared.capture.origin.source == origin.source)
            });
            let legal = eligibility == AttachmentEligibility::Eligible
                && self.owner(gear).is_some_and(|owner| {
                    self.entity_zone(gear) == self.zones().owned(owner, SeatZone::Banish)
                })
                && (legend || donor);
            if legal {
                self.facts.set_relation(relation, gear, host, true);
            }
            return Ok(HostStep::Complete(applied(i32::from(legal), None)));
        }
        let outcome = self.apply_attachment(origin.actor, relation, gear, host, eligibility)?;
        if outcome.actual_count == 0 || !self.copy_when_attached(gear, host)? {
            return Ok(HostStep::Complete(outcome));
        }
        let candidates = self
            .view()
            .entities()
            .into_iter()
            .filter(|&donor| self.copy_donor_eligible(origin.actor, host, donor))
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            return Ok(HostStep::Complete(outcome));
        }
        self.equipment_copies.pending = Some(PendingCopy {
            origin,
            gear,
            host,
            outcome,
        });
        Ok(HostStep::NeedChoice {
            request: ChoiceRequest {
                player: origin.actor,
                kind: ChoiceKind::Entities {
                    candidates,
                    min: 1,
                    max: 1,
                    visibility: SelectionVisibility::Public,
                },
            },
            payload: CHOOSE_COPY,
        })
    }

    // Copy only the unit's printed rules as of attachment. A text grant is
    // never itself a donor, so attaching several copies stays linear.
    pub(super) fn snapshot_host_text(&mut self, gear: EntityRef, host: EntityRef) -> Result<()> {
        self.facts.text_copies.retain(|copy| copy.gear != gear);
        let Some(marker) = pack_symbol(self.pack, "trait", "copy_host_text") else {
            return Ok(());
        };
        let Some(id) = self.card_definition(gear) else {
            return Ok(());
        };
        let slots = &self.pack.cards[id.0 as usize].slots;
        for slot in slots.start.to_native()..slots.start.to_native() + slots.len.to_native() {
            let entry = &self.pack.bytecode.slots[slot as usize];
            if !matches!(entry.kind, ArchivedSlotKind::StaticAbility)
                || !matches!(entry.status, ArchivedSlotStatus::Executable)
            {
                continue;
            }
            let spec = read_static_spec(self.pack, id, slot)?;
            if spec.layer.name == "traits" && spec.modifiers_for(&self.view(), gear, host)?.iter()
                .any(|modifier| matches!(modifier, tcg_ir::vm::VmModifier::AddTrait(id) if *id == marker))
            {
                let definition = self.card_definition(host).ok_or(BallotError::StaleRequest)?;
                let instance = self.equipment_copies.sequence.checked_add(1)
                    .ok_or(VmError::Malformed("attachment copy sequence exhausted"))?;
                self.equipment_copies.sequence = instance;
                self.facts.text_copies.push(crate::board_view::TextCopy { gear, host, definition, instance });
                break;
            }
        }
        Ok(())
    }

    fn copy_when_attached(&self, gear: EntityRef, host: EntityRef) -> Result<bool> {
        let Some(definition) = self.card_definition(gear) else {
            return Ok(false);
        };
        let card = &self.pack.cards[definition.0 as usize];
        let start = card.slots.start.to_native();
        for slot in start..start + card.slots.len.to_native() {
            let entry = &self.pack.bytecode.slots[slot as usize];
            if matches!(entry.kind, ArchivedSlotKind::StaticAbility)
                && matches!(entry.status, ArchivedSlotStatus::Executable)
            {
                let spec = read_static_spec(self.pack, definition, slot)?;
                if spec.copies_on_attach()? && spec.applies_to(&self.view(), gear, host)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn copy_donor_eligible(&self, actor: SeatId, host: EntityRef, donor: EntityRef) -> bool {
        let unit = pack_symbol(self.pack, "card_type", "unit");
        donor != host
            && self.controller(donor) == Some(actor)
            && unit.is_some_and(|unit| self.has_card_type(donor, unit) == Some(true))
            && self
                .entity_zone(donor)
                .is_some_and(|zone| self.is_board_zone(zone))
            && entity_visible_to(self.world(), actor, donor, |_, _, _, _| None)
    }

    pub(super) fn resume_attachment_copy(
        &mut self,
        origin: Origin,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<VmOutcome>, VmError> {
        let pending = self
            .equipment_copies
            .pending
            .filter(|pending| pending.origin == origin)
            .ok_or(VmError::InvalidChoice)?;
        let ChoiceAnswer::Entities(chosen) = answer else {
            return Err(VmError::InvalidChoice);
        };
        let [donor] = chosen.as_slice() else {
            return Err(VmError::InvalidChoice);
        };
        if !self.copy_donor_eligible(origin.actor, pending.host, *donor)
            || !self.attachment_live(pending.gear, pending.host)
        {
            return Err(VmError::InvalidChoice);
        }
        let definition = self.card_definition(*donor).ok_or(VmError::InvalidChoice)?;
        let instance = self
            .equipment_copies
            .sequence
            .checked_add(1)
            .ok_or(VmError::Malformed("attachment copy sequence exhausted"))?;
        self.equipment_copies.active.push(Copy {
            gear: pending.gear,
            host: pending.host,
            definition,
            instance,
        });
        self.equipment_copies.sequence = instance;
        self.equipment_copies.pending = None;
        self.refresh_witness_layers().map_err(vm_failure)?;
        self.board_resolution.affects_lethality(origin.actor);
        Ok(HostStep::Complete(pending.outcome))
    }

    pub(super) fn project_attachment_faces(&mut self) {
        if !self.equipment_copies.changed_faces() {
            return;
        }
        let board = self.view();
        let faces = board
            .entities()
            .into_iter()
            .filter(|&entity| {
                board
                    .entity_zone(entity)
                    .is_some_and(|zone| self.is_board_zone(zone))
            })
            .filter_map(|entity| {
                let printed = self.world().resolve_entity(entity)?;
                let copied = self
                    .equipment_copies
                    .active
                    .iter()
                    .any(|copy| copy.host == entity && self.attachment_live(copy.gear, entity));
                let face = if copied {
                    let effective = board.effective(entity)?;
                    (effective.definition, effective.keywords)
                } else {
                    (printed.definition, printed.keywords)
                };
                Some((entity, face))
            })
            .collect::<Vec<_>>();
        let world = &self.entry.world;
        for observer in &mut self.entry.observers {
            for &(entity, (definition, keywords)) in &faces {
                observer.set_visible_face(world, entity, definition, keywords);
            }
        }
    }

    pub(super) fn attachment_copy_ability(&self, host: EntityRef, slot: u32) -> u32 {
        self.equipment_copies
            .active
            .iter()
            .rev()
            .find(|copy| copy.host == host && self.attachment_live(copy.gear, host))
            .map_or(slot, |copy| (u32::from(copy.instance) << 16) | slot)
    }

    pub(super) fn attachment_copy_layers(&self) -> Result<Vec<LayerRule>> {
        if !self.equipment_copies.has_copies() {
            return Ok(Vec::new());
        }
        let layer = pack_symbol(self.pack, "layer", "set_might")
            .ok_or(MatchError::MissingSymbol("set_might"))?;
        let layer = u8::try_from(layer)?;
        let mut layers = Vec::new();
        for copy in &self.equipment_copies.active {
            if !self.attachment_live(copy.gear, copy.host) {
                continue;
            }
            let Some(properties) = self.board.base_properties(copy.definition) else {
                continue;
            };
            let Some(mut keywords) = self.board.printed_keywords(copy.definition) else {
                continue;
            };
            if self.facts.is_copied_token(copy.host)
                && let Some(temporary) = pack_symbol(self.pack, "keyword", "Temporary")
            {
                keywords = keywords
                    .with(u8::try_from(temporary)?, true)
                    .ok_or(MatchError::MissingSymbol("Temporary"))?;
            }
            layers.push(LayerRule {
                layer,
                timestamp: 0,
                source: Some(copy.gear),
                duration: LayerDuration::Ongoing,
                predicate: LayerPredicate::Entity(copy.host),
                operation: LayerOp::CopyCharacteristics {
                    definition: copy.definition,
                    properties,
                    keywords,
                },
            });
        }
        Ok(layers)
    }
}
