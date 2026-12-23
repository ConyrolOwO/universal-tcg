use tcg_core::observation::ActionSpec;
use tcg_ir::{
    RuleProgram,
    schedule::{SourceExit, TriggerQueue},
    vm::{OfferPlayRequest, TriggerRequest, TriggerSchedule},
};
use tcg_pack::game_pack::ArchivedSlotKind;

use super::*;
use crate::spells::InstructedReplay;

pub const INSTRUCTED_SPELL_TARGET: u16 = 0x27b;

#[derive(Clone, Default)]
pub(super) struct ReflexivePlay {
    pub(super) queue: TriggerQueue,
    staged: Option<(ChainId, InstructedReplay)>,
    after_entry: Vec<(EntityRef, CardDefId, TriggerRequest)>,
}

#[derive(Clone)]
pub(super) struct ReplayBallot {
    request: NonZeroU32,
    parent: ChainId,
    actor: SeatId,
    actions: Vec<ActionSpec>,
}

impl ReplayBallot {
    pub(super) fn projection(&self) -> ProjectionBallot<'_> {
        ProjectionBallot {
            active: self.actor,
            schema: ChoiceSchema::Option,
            actions: &self.actions,
        }
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::InstructedSpellTarget {
            request: self.request,
            actor: self.actor,
        }
    }
}

impl DuelObservation<'_> {
    pub fn instructed_spell_request(&self) -> Option<NonZeroU32> {
        self.instructed_spell_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn register_reflexive(
        &mut self,
        request: TriggerRequest,
    ) -> std::result::Result<(), VmError> {
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::HostFailure(
                "reflexive source has no resolving spell".into(),
            ));
        };
        if request.schedule == TriggerSchedule::Reflexive {
            let entry = self
                .turn
                .priority()
                .chain()
                .last()
                .filter(|e| e.id == id && e.controller == request.origin.actor)
                .ok_or(VmError::InvalidChoice)?;
            let (donor, definition) = match &entry.payload {
                Item::Spell(spell) => (spell.paid.source, spell.definition),
                Item::Trigger { prepared, .. } => (
                    prepared.capture.origin.source,
                    prepared.capture.donor_definition,
                ),
                _ => return Err(VmError::InvalidChoice),
            };
            if request.origin.source != donor
                || request.origin.chain_item != Some(id.get())
                || !matches!(
                    RuleProgram::new(self.pack, request.body_slot)?.slot().kind,
                    ArchivedSlotKind::Subroutine
                )
            {
                return Err(VmError::InvalidChoice);
            }
            if let Some(child) = self
                .instructed_units
                .staged_source()
                .or_else(|| self.instructed_units.last_pending_source(id))
            {
                // A grant stages a real permanent on the chain (or pending from
                // banish). The reflexive ability exists only if this exact child
                // finishes entering.
                if !matches!(request.captures.as_slice(), [tcg_ir::vm::VmValue::EntitySet(set)] if set.as_slice() == [child])
                {
                    return Err(VmError::InvalidChoice);
                }
                self.reflexive_play
                    .after_entry
                    .push((child, definition, request));
                return Ok(());
            }
            if !request.captures.is_empty() {
                return Err(VmError::InvalidChoice);
            }
            let mut capture = CapturedTrigger::from_reflexive(
                donor,
                definition,
                tcg_ir::schedule::ReadyTrigger {
                    origin: request.origin,
                    body_slot: request.body_slot,
                    captures: Vec::new(),
                    optional: false,
                    optional_fee: None,
                },
            );
            if let Some(bind) =
                super::delayed_triggers::delayed_selection_bind(self.pack, capture.slot)
            {
                let mut vm = Vm::new(
                    self.pack,
                    capture.donor_definition,
                    capture.slot,
                    capture.origin,
                    tcg_ir::vm::TargetBindings::new(),
                    capture.captures.clone(),
                )?;
                let Progress::NeedChoice(ballot) = vm.step(self)? else {
                    return Err(VmError::InvalidChoice);
                };
                let (candidates, min, max) = match ballot.request.kind {
                    tcg_ir::vm::ChoiceKind::Entity {
                        candidates,
                        visibility: tcg_ir::vm::SelectionVisibility::Public,
                    } => (candidates, 1, 1),
                    tcg_ir::vm::ChoiceKind::Entities {
                        candidates,
                        min,
                        max,
                        visibility: tcg_ir::vm::SelectionVisibility::Public,
                    } if max >= 1 => (candidates, min, max),
                    _ => return Err(VmError::InvalidChoice),
                };
                if candidates.len() < usize::from(min) || candidates.is_empty() {
                    return Ok(());
                }
                capture.optional = min == 0;
                capture.scheduled_selection = Some(Box::new(crate::triggers::TriggerTargetOffer {
                    bind,
                    count: [min, max],
                    candidates,
                    group_constraint: None,
                }));
            }
            self.pending_triggers.push(capture);
            return Ok(());
        }
        let Some(crate::priority::ChainEntry {
            controller,
            payload: Item::Spell(spell),
            ..
        }) = self.turn.priority().chain().last()
        else {
            return Err(VmError::HostFailure(
                "reflexive source has no paid spell".into(),
            ));
        };
        let TriggerSchedule::ReflexiveAfterSourceExit { zone_kind, .. } = request.schedule else {
            return Err(VmError::HostUnsupported(
                tcg_pack::game_pack::Opcode::EmitReflexiveTrigger,
            ));
        };
        let trash_kind = pack_symbol(self.pack, "zone", "trash");
        // The originating spell VM emits only subroutines of its own archived definition.
        let declaration = RuleProgram::new(self.pack, request.body_slot)?;
        if request.origin.chain_item != Some(id.get())
            || request.origin.source != spell.paid.source
            || request.origin.actor != *controller
            || trash_kind != Some(zone_kind)
            || !matches!(declaration.slot().kind, ArchivedSlotKind::Subroutine)
        {
            return Err(VmError::HostFailure(
                "invalid reflexive source-exit request".into(),
            ));
        }
        self.reflexive_play.queue.register(request);
        Ok(())
    }

    pub(super) fn rebind_after_entry_source(&mut self, old: EntityRef, current: EntityRef) {
        for (child, _, _) in &mut self.reflexive_play.after_entry {
            if *child == old {
                *child = current;
            }
        }
    }

    pub(super) fn finish_instructed_trigger(&mut self, staged: EntityRef, entered: EntityRef) {
        if let Some(index) = self
            .reflexive_play
            .after_entry
            .iter()
            .position(|(child, _, _)| *child == staged)
        {
            let (_, definition, request) = self.reflexive_play.after_entry.remove(index);
            self.pending_triggers.push(CapturedTrigger::from_reflexive(
                request.origin.source,
                definition,
                tcg_ir::schedule::ReadyTrigger {
                    origin: request.origin,
                    body_slot: request.body_slot,
                    captures: vec![tcg_ir::vm::VmValue::EntitySet(vec![entered])],
                    optional: false,
                    optional_fee: None,
                },
            ));
        }
    }

    pub(super) fn finish_reflexive_source(
        &mut self,
        id: ChainId,
        spell: &CastSpell,
        source: Option<EntityRef>,
    ) {
        let previous = spell.paid.source;
        let exit = source.and_then(|current| {
            let destination = self.entry.world.locate(current.entity)?.zone;
            Some(SourceExit {
                previous,
                current,
                destination,
            })
        });
        let origin = Origin {
            actor: spell.paid.actor,
            source: previous,
            chain_item: Some(id.get()),
        };
        self.reflexive_play
            .queue
            .finish_source_play(&self.entry.world, origin, exit);
        while let Some(ready) = self.reflexive_play.queue.pop_ready() {
            self.pending_triggers.push(CapturedTrigger::from_reflexive(
                previous,
                spell.definition,
                ready,
            ));
        }
    }

    pub(super) fn offer_instructed_replay(
        &mut self,
        request: OfferPlayRequest,
    ) -> Result<VmOutcome> {
        let Window::Resolving(parent) = self.turn.priority().window() else {
            return Err(MatchError::NoResolution.into());
        };
        let valid = self.turn.priority().chain().last().is_some_and(|entry| {
            matches!(&entry.payload, Item::Trigger { prepared, .. }
                if (prepared.capture.is_reflexive() || self.event_kind("completed_play") == Some(prepared.capture.event))
                    && prepared.capture.slot == request.grant.slot
                    && prepared.capture.origin.source == request.origin.source
                    && (entry.controller == request.player || entry.controller == request.origin.actor))
        });
        if !valid
            || request.origin.chain_item != Some(parent.get())
            || self.reflexive_play.staged.is_some()
        {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        let board = self
            .board
            .spells_for_play(self.turn.history(), &self.facts, &self.resources);
        let context = SpellContext {
            world: &mut self.entry.world,
            pools: &mut self.resources,
            rune_rules: &self.rules.runes,
            board: &board,
        };
        let Some(mut staged) = self
            .rules
            .spells
            .prepare_instructed_replay(&context, request)?
        else {
            return Ok(applied(0, None));
        };
        if self
            .rules
            .spells
            .instructed_targets(&context, self.turn.priority(), &staged)?
            .is_empty()
        {
            return Ok(applied(0, None));
        }
        move_replayed(context.world, staged.source, staged.chain, staged.actor)?;
        staged.source = context
            .world
            .bind_entity(staged.source.entity)
            .expect("moving a staged spell keeps its allocation");
        self.reflexive_play.staged = Some((parent, staged));
        Ok(applied(1, None))
    }

    pub(super) fn replay_prompt_source(&self) -> Option<(ChainId, EntityRef)> {
        let ballot = self.replay_ballot()?;
        let (parent, replay) = self.reflexive_play.staged.as_ref()?;
        (*parent == ballot.parent).then_some((*parent, replay.source))
    }

    pub(super) fn replay_ballot(&self) -> Option<&ReplayBallot> {
        let ProjectedChoice::InstructedSpell(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::CleaningUp(ballot.parent)).then_some(ballot)
    }

    pub(super) fn instructed_spell_request(
        &self,
        seat: SeatId,
        current: bool,
    ) -> Option<NonZeroU32> {
        self.replay_ballot()
            .filter(|ballot| current && ballot.actor == seat)
            .map(|ballot| ballot.request)
    }

    pub(super) fn open_replay_after_cleanup(&mut self, id: ChainId) -> Result<bool> {
        let Some((parent, staged)) = self.reflexive_play.staged.clone() else {
            return Ok(false);
        };
        if parent != id {
            return Err(MatchError::InvalidTriggerChoice.into());
        }
        if (self.replay_ballot().is_some() || self.spell_buff_ballot().is_some())
            && self.entry.observers[usize::from(staged.actor.index())].is_current(&self.entry.world)
        {
            return Ok(true);
        }
        let targets = if self.entry.world.resolve_entity(staged.source).is_some()
            && self
                .entry
                .world
                .locate(staged.source.entity)
                .map(|at| at.zone)
                == Some(staged.chain)
        {
            let board =
                self.board
                    .spells_for_play(self.turn.history(), &self.facts, &self.resources);
            self.rules.spells.instructed_targets(
                &SpellContext {
                    world: &mut self.entry.world,
                    pools: &mut self.resources,
                    rune_rules: &self.rules.runes,
                    board: &board,
                },
                self.turn.priority(),
                &staged,
            )?
        } else {
            Vec::new()
        };
        if targets.is_empty() {
            if self.entry.world.resolve_entity(staged.source).is_some()
                && self
                    .entry
                    .world
                    .locate(staged.source.entity)
                    .map(|at| at.zone)
                    == Some(staged.chain)
            {
                move_replayed(
                    &mut self.entry.world,
                    staged.source,
                    staged.trash,
                    staged.owner,
                )?;
            }
            self.reflexive_play.staged = None;
            self.invalidate_priority_ballot();
            return Ok(false);
        }
        let request = self.next_priority_request()?;
        let mut actions = targets
            .into_iter()
            .map(|(target, tax)| ActionSpec {
                kind: INSTRUCTED_SPELL_TARGET,
                subject: Some(target),
                cost_ref: tax,
                ..ActionSpec::default()
            })
            .collect::<Vec<_>>();
        if staged.optional {
            actions.push(ActionSpec {
                kind: super::instructed_units::DECLINE_INSTRUCTED_UNIT,
                ..ActionSpec::default()
            });
        }
        self.rebuild_observers(Some(ProjectionBallot {
            active: staged.actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::InstructedSpell(ReplayBallot {
            request,
            parent,
            actor: staged.actor,
            actions,
        });
        Ok(true)
    }

    /// Finalize a staged instructed spell using the authenticated target and tax.
    pub fn submit_instructed_spell_target(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainId> {
        self.submit_optional_instructed_spell_target(actor, response)?
            .ok_or_else(|| BallotError::InvalidOption.into())
    }

    pub fn submit_optional_instructed_spell_target(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<Option<ChainId>> {
        let ballot = self.replay_ballot().ok_or(BallotError::StaleRequest)?;
        if ballot.actor != actor {
            return Err(BallotError::WrongSeat.into());
        }
        if ballot.request != response.request {
            return Err(BallotError::StaleRequest.into());
        }
        let parent = ballot.parent;
        let (pending_parent, staged) = self
            .reflexive_play
            .staged
            .clone()
            .ok_or(BallotError::StaleRequest)?;
        if pending_parent != parent || staged.actor != actor {
            return Err(BallotError::StaleRequest.into());
        }
        let index = usize::from(response.option);
        let expected = ballot
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let cache = &self.entry.observers[usize::from(actor.index())];
        if !cache.is_current(&self.entry.world) {
            return Err(BallotError::StaleProjection.into());
        }
        if expected.kind == super::instructed_units::DECLINE_INSTRUCTED_UNIT && staged.optional {
            let candidate = cache
                .observe_view()
                .candidates
                .and_then(|choices| choices.get(index))
                .filter(|action| {
                    action.kind == super::instructed_units::DECLINE_INSTRUCTED_UNIT
                        && action.subject.is_none()
                })
                .ok_or(BallotError::StaleProjection)?;
            let _ = candidate;
            if self.entry.world.resolve_entity(staged.source).is_some()
                && self
                    .entry
                    .world
                    .locate(staged.source.entity)
                    .map(|at| at.zone)
                    == Some(staged.chain)
            {
                move_replayed(
                    &mut self.entry.world,
                    staged.source,
                    staged.trash,
                    staged.owner,
                )?;
            }
            self.reflexive_play.staged = None;
            self.invalidate_priority_ballot();
            self.rebuild_observers(None)?;
            return Ok(None);
        }
        let target = cache
            .observe_view()
            .candidates
            .and_then(|choices| choices.get(index))
            .filter(|action| {
                action.kind == INSTRUCTED_SPELL_TARGET && action.cost_ref == expected.cost_ref
            })
            .and_then(|action| action.subject)
            .and_then(|handle| cache.resolve_handle(&self.entry.world, handle))
            .filter(|&target| expected.subject == Some(target))
            .ok_or(BallotError::StaleProjection)?;
        let tax = expected.cost_ref;
        let ordinal = self.next_ordinal(actor)?;
        let (history, priority) = self.turn.history_and_priority();
        priority.check_instructed_announcement(parent, actor)?;
        let board = self
            .board
            .spells_for_play(history, &self.facts, &self.resources);
        let cast = self.rules.spells.pay_instructed_spell(
            &mut SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            priority,
            &staged,
            target,
            tax,
        )?;
        drop(board);
        let replay_bonus = if staged.bonus_per_turn_damage {
            self.facts
                .spell_damage_counts
                .get(&staged.source.entity)
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        let cast_source = cast.paid.source;
        let id = priority.announce_instructed_spell(parent, actor, Item::Spell(cast))?;
        self.reflexive_play.staged = None;
        self.invalidate_priority_ballot();
        self.record_announced(actor, id, ordinal)?;
        if replay_bonus > 0 {
            *self.facts.spell_damage.entry(cast_source).or_default() += replay_bonus;
        }
        self.rebuild_observers(None)?;
        Ok(Some(id))
    }
}

fn move_replayed(
    world: &mut WorldState,
    source: EntityRef,
    zone: ZoneId,
    controller: SeatId,
) -> Result<()> {
    let slot = world.members(zone).ok_or(WorldError::NoZone(zone))?.len() as u16;
    world.move_entity(
        source.entity,
        Location { zone, slot },
        IncarnationChange::Advance,
    )?;
    world.set_controller(source.entity, controller)?;
    Ok(())
}
