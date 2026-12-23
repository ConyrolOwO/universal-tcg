//! A resolving ability can stage an eligible paid Spell through its signed grant.

use tcg_core::observation::ActionSpec;
use tcg_ir::{
    eval::EvalContext,
    play_spec::{CostOverrideRef, GrantDurationRef, TimingRef, read_inline_play_grant},
    vm::{
        Bindings, ChoiceKind, ChoiceRequest, OfferPlayRequest, SelectionVisibility, TargetBindings,
    },
};

use super::*;
use crate::deployment::InstructedPayment;
use crate::spells::{InstructedSpellPermission, SpellError, SpellOption, SpellOrigin};

pub const SELECT_INSTRUCTED_SPELL: u16 = 0x292;
const SELECT_SPELL: ResumePayload = ResumePayload([b'F'; 64]);

#[derive(Clone, Default)]
pub(super) struct InstructedSpells {
    source: Option<SourceSelection>,
    opened: bool,
}

#[derive(Clone)]
struct SourceSelection {
    origin: Origin,
    actions: Vec<ActionSpec>,
    permission: InstructedSpellPermission,
    ballot: Option<(NonZeroU32, u64)>,
}

impl InstructedSpells {
    pub(super) fn choosing_source(&self) -> bool {
        self.source.is_some()
    }

    pub(super) fn prompt(&self) -> Option<(NonZeroU32, SeatId)> {
        let choice = self.source.as_ref()?;
        Some((choice.ballot?.0, choice.origin.actor))
    }
}

impl DuelObservation<'_> {
    pub const fn instructed_spell_play_request(&self) -> Option<NonZeroU32> {
        self.instructed_spell_play_request
    }
}

impl<'p, R: RngSource + Clone> Duel<'p, R> {
    pub(super) fn offer_scoped_spell(
        &mut self,
        request: OfferPlayRequest,
    ) -> Result<HostStep<VmOutcome>> {
        let Window::Resolving(parent) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice.into());
        };
        let Some(entry) = self.turn.priority().chain().last().filter(|entry| {
            entry.id == parent
                && (entry.controller == request.player || entry.controller == request.origin.actor)
        }) else {
            return Err(VmError::InvalidChoice.into());
        };
        let Item::Trigger { prepared, .. } = &entry.payload else {
            return Err(VmError::InvalidChoice.into());
        };
        if prepared.capture.is_reflexive()
            || matches!(
                read_inline_play_grant(self.pack, request.grant)?.cost_override,
                CostOverrideRef::Alternative(_)
            )
        {
            return self
                .offer_instructed_replay(request)
                .map(HostStep::Complete);
        }
        if request.origin.chain_item != Some(parent.get())
            || prepared.capture.origin.actor != request.player
            || prepared.capture.origin.source != request.origin.source
            || prepared.capture.slot != request.grant.slot
            || self.instructed_spells.source.is_some()
            || self.facts.instructed_spell.is_some()
        {
            return Err(VmError::InvalidChoice.into());
        }
        let grant = read_inline_play_grant(self.pack, request.grant)?;
        let ([zone], Some(filter), Some(exit)) = (
            grant.origin_zones.as_slice(),
            grant.target_filter,
            grant.exit_replacement,
        ) else {
            return Err(VmError::Malformed("instructed Spell grant").into());
        };
        if zone.name != "trash"
            || grant.condition.is_some()
            || !matches!(grant.timing, TimingRef::Immediate)
            || !matches!(grant.duration, GrantDurationRef::Static)
        {
            return Err(VmError::Malformed("unsupported instructed Spell grant").into());
        }
        let actor = request.player;
        let trash = self
            .zones()
            .owned(actor, SeatZone::Trash)
            .ok_or(VmError::InvalidChoice)?;
        let deck = self
            .zones()
            .owned(actor, SeatZone::Deck)
            .ok_or(VmError::InvalidChoice)?;
        let view = self.view();
        let eval = EvalContext {
            program: tcg_ir::RuleProgram::new(self.pack, request.grant.slot)?,
            pack: self.pack,
            host: &view,
            actor,
            source: request.origin.source,
            registers: &Bindings::new(),
            inputs: &Bindings::new(),
            targets: &TargetBindings::new(),
        };
        if eval.zone(exit.index)? != deck {
            return Err(VmError::Malformed("instructed Spell exit").into());
        }
        let energy_id = u32::from(self.rules.runes.energy().0);
        let (energy_reduction, waive_energy) = match grant.cost_override {
            CostOverrideRef::Discount(discounts) => {
                let [discount] = discounts.as_slice() else {
                    return Err(VmError::Malformed("instructed Spell Energy reduction").into());
                };
                if discount.resource.id != energy_id || discount.floor.unwrap_or_default() != 0 {
                    return Err(VmError::Malformed("unsupported instructed Spell grant").into());
                }
                (u32::try_from(eval.int(discount.amount.index)?)?, false)
            }
            CostOverrideRef::WaiveBase(resource) if resource.id == energy_id => (0, true),
            _ => return Err(VmError::Malformed("unsupported instructed Spell grant").into()),
        };
        let mut candidates = Vec::new();
        for &entity in self.world().members(trash).unwrap_or_default() {
            let source = self
                .world()
                .bind_entity(entity)
                .ok_or(VmError::InvalidChoice)?;
            if eval.filter(filter.index, source)? {
                candidates.push(source);
            }
        }
        let permission = InstructedSpellPermission {
            parent,
            actor,
            origin: SpellOrigin::InstructedTrash,
            source: request.origin.source,
            exit: deck,
            energy_reduction,
            waive_energy,
            waive_power: false,
            total_discount: 0,
            staged: false,
        };
        let mut actions = Vec::new();
        for source in candidates {
            let candidate = InstructedSpellPermission {
                source,
                ..permission
            };
            if let Some(option) = self.preview_scoped_spell(candidate)? {
                actions.push(ActionSpec {
                    kind: SELECT_INSTRUCTED_SPELL,
                    subject: Some(source),
                    cost_ref: u16::try_from(option.power)?,
                    ..ActionSpec::default()
                });
            }
        }
        if actions.is_empty() {
            return Ok(HostStep::Complete(applied(0, None)));
        }
        let subject_candidates: Vec<_> =
            actions.iter().filter_map(|action| action.subject).collect();
        let kind = if request.optional {
            actions.push(ActionSpec {
                kind: super::instructed_units::DECLINE_INSTRUCTED_UNIT,
                ..ActionSpec::default()
            });
            ChoiceKind::Entities {
                candidates: subject_candidates,
                min: 0,
                max: 1,
                visibility: SelectionVisibility::PrivateSearch,
            }
        } else {
            ChoiceKind::Entity {
                candidates: subject_candidates,
                visibility: SelectionVisibility::PrivateSearch,
            }
        };
        let ballot = ChoiceRequest {
            player: actor,
            kind,
        };
        self.instructed_spells.source = Some(SourceSelection {
            origin: request.origin,
            actions,
            permission,
            ballot: None,
        });
        Ok(HostStep::NeedChoice {
            request: ballot,
            payload: SELECT_SPELL,
        })
    }

    pub(super) fn preview_scoped_spell(
        &mut self,
        permission: InstructedSpellPermission,
    ) -> Result<Option<SpellOption>> {
        if self.facts.instructed_spell.is_some() {
            return Err(VmError::InvalidChoice.into());
        }
        self.facts.instructed_spell = Some(permission);
        let quote = self.quote_scoped_spell(permission.actor, permission.source);
        self.facts.instructed_spell = None;
        match quote {
            Ok(option) => Ok(Some(option)),
            Err(
                SpellError::Unsupported(_)
                | SpellError::InvalidSource
                | SpellError::Unaffordable
                | SpellError::WrongTargetShape
                | SpellError::NeedsRule(_),
            ) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    fn revealed_spell_permission(
        &self,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<InstructedSpellPermission> {
        let (Window::Resolving(parent) | Window::CleaningUp(parent)) =
            self.turn.priority().window()
        else {
            return Err(VmError::InvalidChoice.into());
        };
        Ok(InstructedSpellPermission {
            parent,
            actor,
            source,
            origin: SpellOrigin::InstructedBanish,
            exit: self
                .zones()
                .owned(actor, SeatZone::Trash)
                .ok_or(VmError::InvalidChoice)?,
            energy_reduction: 0,
            waive_energy: false,
            waive_power: false,
            total_discount: 0,
            staged: false,
        })
    }

    pub(super) fn can_play_revealed_spell(
        &mut self,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<bool> {
        let permission = self.revealed_spell_permission(actor, source)?;
        Ok(self.preview_scoped_spell(permission)?.is_some())
    }

    pub(super) fn stage_revealed_spell(
        &mut self,
        parent: ChainId,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<()> {
        self.stage_banished_spell(parent, actor, source, InstructedPayment::Printed)
    }

    fn banished_permission(
        &self,
        parent: ChainId,
        actor: SeatId,
        source: EntityRef,
        payment: InstructedPayment,
    ) -> Result<InstructedSpellPermission> {
        let mut permission = self.revealed_spell_permission(actor, source)?;
        if permission.parent != parent {
            return Err(VmError::InvalidChoice.into());
        }
        match payment {
            InstructedPayment::Printed => {}
            InstructedPayment::Free => {
                permission.waive_energy = true;
                permission.waive_power = true;
                permission.exit = self
                    .owner(source)
                    .and_then(|owner| self.zones().owned(owner, SeatZone::Trash))
                    .ok_or(VmError::InvalidChoice)?;
            }
            InstructedPayment::WaiveEnergy => permission.waive_energy = true,
            InstructedPayment::ReduceEnergy(amount) => permission.total_discount = amount,
            _ => return Err(VmError::InvalidChoice.into()),
        }
        Ok(permission)
    }

    pub(super) fn preview_banished_spell(
        &mut self,
        parent: ChainId,
        actor: SeatId,
        source: EntityRef,
        payment: InstructedPayment,
    ) -> Result<Option<SpellOption>> {
        let permission = self.banished_permission(parent, actor, source, payment)?;
        self.preview_scoped_spell(permission)
    }

    pub(super) fn stage_banished_spell(
        &mut self,
        parent: ChainId,
        actor: SeatId,
        source: EntityRef,
        payment: InstructedPayment,
    ) -> Result<()> {
        let permission = self.banished_permission(parent, actor, source, payment)?;
        if permission.parent != parent
            || self.facts.instructed_spell.is_some()
            || !self.is_live(source)
            || self.entity_zone(source)
                != self
                    .owner(source)
                    .and_then(|owner| self.zones().owned(owner, SeatZone::Banish))
        {
            return Err(VmError::InvalidChoice.into());
        }
        let chain = self
            .zones()
            .owned(actor, SeatZone::Chain)
            .ok_or(VmError::InvalidChoice)?;
        let source = move_scoped_spell(&mut self.entry.world, source, chain)?;
        self.entry.world.set_controller(source.entity, actor)?;
        self.facts.instructed_spell = Some(InstructedSpellPermission {
            source,
            staged: true,
            ..permission
        });
        self.rebuild_observers(None)
    }

    fn quote_scoped_spell(
        &mut self,
        actor: SeatId,
        source: EntityRef,
    ) -> std::result::Result<SpellOption, SpellError> {
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        self.rules.spells.quote_instructed_spell(
            &mut SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            self.turn.priority(),
            actor,
            source,
        )
    }

    pub(super) fn sync_scoped_spell(&mut self, progress: &Progress) -> Result<()> {
        let (Some(choice), Progress::NeedChoice(ballot)) =
            (&self.instructed_spells.source, progress)
        else {
            return Ok(());
        };
        if choice
            .ballot
            .is_some_and(|(_, ticket)| ballot.ticket == ticket)
        {
            return Ok(());
        }
        let (active, actions) = (choice.origin.actor, choice.actions.clone());
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.instructed_spells
            .source
            .as_mut()
            .expect("source selection still present")
            .ballot = Some((request, ballot.ticket));
        Ok(())
    }

    pub(super) fn resume_scoped_spell(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> Result<Option<HostStep<VmOutcome>>> {
        let Some(choice) = &self.instructed_spells.source else {
            return Ok(None);
        };
        let ChoiceAnswer::Entities(cards) = answer else {
            return Err(VmError::InvalidChoice.into());
        };
        if payload != SELECT_SPELL || choice.origin != origin {
            return Err(VmError::InvalidChoice.into());
        }
        if cards.is_empty()
            && choice
                .actions
                .iter()
                .any(|action| action.kind == super::instructed_units::DECLINE_INSTRUCTED_UNIT)
        {
            self.instructed_spells.source = None;
            self.rebuild_observers(None)?;
            return Ok(Some(HostStep::Complete(applied(0, None))));
        }
        let [source] = cards.as_slice() else {
            return Err(VmError::InvalidChoice.into());
        };
        if !choice
            .actions
            .iter()
            .any(|action| action.subject == Some(*source))
        {
            return Err(VmError::InvalidChoice.into());
        }
        let actor = origin.actor;
        let chain = self
            .zones()
            .owned(actor, SeatZone::Chain)
            .ok_or(VmError::InvalidChoice)?;
        let exit = if self.facts.temporary_flow.contains(&(actor, *source)) {
            self.zones()
                .owned(actor, SeatZone::Banish)
                .ok_or(VmError::InvalidChoice)?
        } else {
            choice.permission.exit
        };
        let permission = InstructedSpellPermission {
            source: *source,
            exit,
            ..choice.permission
        };
        self.facts.instructed_spell = Some(permission);
        let quote = self.quote_scoped_spell(actor, *source);
        self.facts.instructed_spell = None;
        quote?;
        let source = move_scoped_spell(&mut self.entry.world, *source, chain)?;
        self.facts.instructed_spell = Some(InstructedSpellPermission {
            source,
            staged: true,
            ..permission
        });
        self.instructed_spells.source = None;
        self.rebuild_observers(None)?;
        Ok(Some(HostStep::Complete(applied(1, Some(chain)))))
    }

    pub(super) fn quote_staged_spell(
        &mut self,
        actor: SeatId,
        source: EntityRef,
    ) -> Result<Option<SpellOption>> {
        if !self.facts.instructed_spell.is_some_and(|permission| {
            permission.staged && permission.actor == actor && permission.source == source
        }) {
            return Ok(None);
        }
        match self.quote_scoped_spell(actor, source) {
            Ok(quote) => Ok(Some(quote)),
            Err(
                SpellError::Unaffordable | SpellError::WrongTargetShape | SpellError::InvalidSource,
            ) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    pub(super) fn open_scoped_spell_after_cleanup(
        &mut self,
        parent: ChainId,
    ) -> Result<Option<Window>> {
        let Some(permission) = self.facts.instructed_spell else {
            return Ok(None);
        };
        if parent != permission.parent || !permission.staged {
            return Ok(None);
        }
        if self.instructed_spells.opened {
            return Ok(Some(Window::CleaningUp(parent)));
        }
        let Some(option) = self.quote_staged_spell(permission.actor, permission.source)? else {
            let trash = self
                .zones()
                .owned(permission.actor, SeatZone::Trash)
                .ok_or(VmError::InvalidChoice)?;
            if self.is_live(permission.source) {
                move_scoped_spell(&mut self.entry.world, permission.source, trash)?;
            }
            self.facts.instructed_spell = None;
            self.rebuild_observers(None)?;
            return Ok(None);
        };
        if self
            .offer_show_off(PriorityAction::Spell(option))?
            .is_none()
        {
            self.select_spell(option)?;
        }
        self.instructed_spells.opened = self.facts.instructed_spell.is_some();
        Ok(Some(self.turn.priority().window()))
    }

    pub(super) fn finish_scoped_spell_announcement(&mut self, actor: SeatId, source: EntityRef) {
        if self.facts.instructed_spell.is_some_and(|permission| {
            permission.actor == actor && self.world().same_object(source, permission.source)
        }) {
            let permission = self
                .facts
                .instructed_spell
                .take()
                .expect("validated announcement");
            if self.pending_after_spell(permission.parent) {
                self.turn
                    .priority_mut()
                    .continue_instructed_batch(permission.parent);
            }
            self.instructed_spells = InstructedSpells::default();
        }
    }

    pub fn submit_instructed_spell_play(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        let (request, chooser) = self
            .instructed_spells
            .prompt()
            .ok_or(BallotError::StaleRequest)?;
        if chooser != actor {
            return Err(BallotError::WrongSeat.into());
        }
        if request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        let index = usize::from(response.option);
        let choice = self
            .instructed_spells
            .source
            .as_ref()
            .ok_or(BallotError::StaleRequest)?;
        let (_, ticket) = choice.ballot.ok_or(BallotError::StaleRequest)?;
        let expected = choice
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        if expected.kind == super::instructed_units::DECLINE_INSTRUCTED_UNIT {
            let observer = &self.entry.observers[usize::from(actor.index())];
            if !observer.is_current(self.world())
                || observer
                    .observe_view()
                    .candidates
                    .and_then(|actions| actions.get(index))
                    .is_none_or(|action| action.kind != expected.kind || action.subject.is_some())
            {
                return Err(BallotError::StaleProjection.into());
            }
            return self.run_effect(|vm, host| {
                vm.resume(host, ticket, actor, &ChoiceAnswer::Entities(Vec::new()))
            });
        }
        let source = self.bind_scoped_spell_choice(actor, index, expected)?;
        self.run_effect(|vm, host| {
            vm.resume(host, ticket, actor, &ChoiceAnswer::Entities(vec![source]))
        })
    }

    fn bind_scoped_spell_choice(
        &self,
        seat: SeatId,
        index: usize,
        expected: &ActionSpec,
    ) -> Result<EntityRef> {
        let observer = &self.entry.observers[usize::from(seat.index())];
        if !observer.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        observer
            .observe_view()
            .candidates
            .and_then(|actions| actions.get(index))
            .filter(|action| action.kind == expected.kind && action.cost_ref == expected.cost_ref)
            .and_then(|action| action.subject)
            .and_then(|handle| observer.resolve_handle(self.world(), handle))
            .filter(|&source| expected.subject == Some(source))
            .ok_or_else(|| BallotError::StaleProjection.into())
    }
}

fn move_scoped_spell(
    world: &mut WorldState,
    source: EntityRef,
    destination: ZoneId,
) -> Result<EntityRef> {
    let slot = u16::try_from(
        world
            .members(destination)
            .ok_or(WorldError::NoZone(destination))?
            .len(),
    )?;
    world.move_entity(
        source.entity,
        Location {
            zone: destination,
            slot,
        },
        IncarnationChange::Advance,
    )?;
    world
        .bind_entity(source.entity)
        .ok_or_else(|| WorldError::NoEntity(source.entity).into())
}
