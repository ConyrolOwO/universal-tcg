//! A seat-local ballot for repairing an already paid target group.

use tcg_core::observation::ActionSpec;

use crate::spells::{SpellTargetRepair, SpellTargetResponse, TargetRepairSelection};

use super::*;

pub const REPAIR_SPELL_TARGET_ACTION: u16 = 0x22d;

#[derive(Clone)]
pub(super) struct SpellTargetRepairBallot {
    request: NonZeroU32,
    repair: SpellTargetRepair,
    schema: ChoiceSchema,
    actions: Vec<ActionSpec>,
}

impl SpellTargetRepairBallot {
    pub(super) const fn chain_id(&self) -> ChainId {
        self.repair.item
    }

    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::SpellTargetRepair {
            request: self.request,
            actor: self.repair.actor,
        }
    }

    pub(super) fn progress(&self) -> ChainProgress {
        ChainProgress::RepairTargets {
            id: self.repair.item,
            request: self.request,
            actor: self.repair.actor,
        }
    }

    pub(super) fn visible(
        &self,
        actor: SeatId,
        cache: &ObservationCache,
        world: &WorldState,
    ) -> Option<(NonZeroU32, Option<u32>)> {
        let limit = match self.repair.selection {
            TargetRepairSelection::Stat { limit, .. } => Some(limit),
            TargetRepairSelection::SameZone(_) => None,
        };
        (actor == self.repair.actor && cache.is_current(world)).then_some((self.request, limit))
    }

    fn bind(
        &self,
        world: &WorldState,
        cache: &ObservationCache,
        actor: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<Vec<EntityRef>> {
        if actor != self.repair.actor {
            return Err(BallotError::WrongSeat.into());
        }
        if response.request != self.request {
            return Err(BallotError::StaleRequest.into());
        }
        let view = cache.observe_view();
        let visible = view
            .candidates
            .filter(|choices| {
                view.viewer == actor
                    && cache.is_current(world)
                    && choices.len() == self.actions.len()
                    && view.choice_schema == Some(self.schema)
            })
            .ok_or(BallotError::StaleProjection)?;
        let indices: Vec<_> = (0..self.actions.len()).map(|index| index as u16).collect();
        if !self.schema.accepts_selection(&indices, response.options) {
            return Err(BallotError::InvalidOption.into());
        }
        response
            .options
            .iter()
            .map(|&index| {
                let index = usize::from(index);
                let expected = self.actions[index];
                let projected = visible[index];
                let source = projected
                    .subject
                    .and_then(|handle| cache.resolve_handle(world, handle))
                    .filter(|&source| expected.subject == Some(source))
                    .ok_or(BallotError::StaleProjection)?;
                if projected.kind != expected.kind
                    || projected.aux != expected.aux
                    || projected.target.is_some()
                    || projected.flags != 0
                    || projected.cost_ref != 0
                {
                    return Err(BallotError::StaleProjection.into());
                }
                Ok(source)
            })
            .collect()
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn spell_target_repair(&self) -> Option<&SpellTargetRepairBallot> {
        let ProjectedChoice::SpellTargetRepair(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::Resolving(ballot.repair.item)).then_some(ballot)
    }

    pub(super) fn publish_spell_target_repair(
        &mut self,
        repair: SpellTargetRepair,
    ) -> Result<ChainProgress> {
        let starts_resolution = match self.turn.priority().window() {
            Window::ReadyToResolve(item) if item == repair.item && repair.execution == 0 => true,
            Window::Resolving(item) if item == repair.item && repair.execution != 0 => false,
            _ => return Err(BallotError::StaleRequest.into()),
        };
        let request = self.next_priority_request()?;
        let actions = match &repair.selection {
            TargetRepairSelection::Stat { selection, .. } => selection
                .candidates()
                .iter()
                .map(|candidate| {
                    Ok(ActionSpec {
                        kind: REPAIR_SPELL_TARGET_ACTION,
                        subject: Some(candidate.target),
                        aux: u16::try_from(candidate.weight)?,
                        ..ActionSpec::default()
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            TargetRepairSelection::SameZone(selection) => selection
                .options()
                .iter()
                .flatten()
                .map(|&target| ActionSpec {
                    kind: REPAIR_SPELL_TARGET_ACTION,
                    subject: Some(target),
                    ..ActionSpec::default()
                })
                .collect(),
        };
        let schema = ChoiceSchema::Set {
            min: 1,
            max: u16::try_from(actions.len())?,
        };
        self.rebuild_observers(Some(ProjectionBallot {
            active: repair.actor,
            schema,
            actions: &actions,
        }))?;
        if starts_resolution {
            self.turn.priority_mut().begin_resolution(repair.item)?;
        }
        let ballot = SpellTargetRepairBallot {
            request,
            repair,
            schema,
            actions,
        };
        let progress = ballot.progress();
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::SpellTargetRepair(ballot);
        Ok(progress)
    }

    pub fn submit_spell_target_repair(
        &mut self,
        actor: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<ChainProgress> {
        let ballot = self
            .spell_target_repair()
            .ok_or(BallotError::StaleRequest)?;
        let observer = self
            .entry
            .observers
            .get(usize::from(actor.index()))
            .ok_or(BallotError::WrongSeat)?;
        let selection = ballot.bind(&self.entry.world, observer, actor, response)?;
        let repair = ballot.repair.clone();
        let priority = self.turn.priority();
        let Some(Item::Spell(spell)) = priority
            .chain()
            .last()
            .filter(|entry| entry.id == repair.item && entry.controller == actor)
            .map(|entry| &entry.payload)
        else {
            return Err(BallotError::StaleRequest.into());
        };
        let board = self.board.spells(BoardServices {
            history: self.turn.history(),
            resources: None,
            facts: &self.facts,
        });
        let vm = self.rules.spells.resume_target_repair(
            &SpellContext {
                world: &mut self.entry.world,
                pools: &mut self.resources,
                rune_rules: &self.rules.runes,
                board: &board,
            },
            priority,
            spell,
            &repair,
            &selection,
        )?;
        drop(board);
        self.rebuild_observers(None)?;
        self.projected_choice = ProjectedChoice::None;
        self.resolving = Some((repair.item, vm));
        Ok(ChainProgress::Effect(Progress::Running))
    }
}
