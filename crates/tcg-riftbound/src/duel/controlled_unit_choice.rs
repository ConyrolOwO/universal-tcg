use tcg_core::observation::{ActionSpec, ObservationCache, entity_visible_to};
use tcg_ir::vm::{ChoiceKind, SelectionVisibility};

use super::*;

pub const SELECT_CONTROLLED_UNIT: u16 = 0x27a;

#[derive(Clone)]
pub(super) struct ControlledUnitBallot {
    request: NonZeroU32,
    ticket: u64,
    item: ChainId,
    actor: SeatId,
    actions: Vec<ActionSpec>,
}

impl ControlledUnitBallot {
    pub(super) fn prompt(&self) -> PriorityPrompt {
        PriorityPrompt::ControlledUnit {
            request: self.request,
            actor: self.actor,
        }
    }

    pub(super) fn visible_request(
        &self,
        viewer: SeatId,
        cache: &ObservationCache,
        world: &WorldState,
    ) -> Option<NonZeroU32> {
        (viewer == self.actor && cache.is_current(world)).then_some(self.request)
    }
}

impl DuelObservation<'_> {
    pub fn controlled_unit_request(&self) -> Option<NonZeroU32> {
        self.controlled_unit_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn controlled_unit_choice(&self) -> Option<&ControlledUnitBallot> {
        let ProjectedChoice::ControlledUnit(ballot) = &self.projected_choice else {
            return None;
        };
        (self.turn.priority().window() == Window::Resolving(ballot.item)).then_some(ballot)
    }

    pub fn submit_controlled_unit(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        let ballot = self
            .controlled_unit_choice()
            .ok_or(BallotError::StaleRequest)?;
        if actor != ballot.actor {
            return Err(BallotError::WrongSeat.into());
        }
        if response.request != ballot.request {
            return Err(BallotError::StaleRequest.into());
        }
        let index = usize::from(response.option);
        let selected = ballot
            .actions
            .get(index)
            .ok_or(BallotError::InvalidOption)?;
        let cache = &self.entry.observers[usize::from(actor.index())];
        if !cache.is_current(&self.entry.world) {
            return Err(BallotError::StaleProjection.into());
        }
        let visible = cache
            .observe_view()
            .candidates
            .and_then(|actions| actions.get(index));
        let entity = visible
            .filter(|choice| choice.kind == SELECT_CONTROLLED_UNIT && choice.aux == selected.aux)
            .and_then(|choice| choice.subject)
            .and_then(|handle| cache.resolve_handle(&self.entry.world, handle))
            .filter(|&entity| selected.subject == Some(entity))
            .ok_or(BallotError::StaleProjection)?;
        let ticket = ballot.ticket;
        self.run_effect(|vm, host| {
            vm.resume(host, ticket, actor, &ChoiceAnswer::Entities(vec![entity]))
        })
    }

    pub(super) fn sync_controlled_unit_choice(&mut self, progress: &Progress) -> Result<()> {
        let Progress::NeedChoice(vm) = progress else {
            return self.clear_controlled_unit_choice();
        };
        if self
            .controlled_unit_choice()
            .is_some_and(|pending| pending.ticket == vm.ticket)
        {
            return Ok(());
        }
        let ChoiceKind::Entities {
            candidates,
            min: 1,
            max: 1,
            visibility: SelectionVisibility::Public,
        } = &vm.request.kind
        else {
            return self.clear_controlled_unit_choice();
        };
        let Window::Resolving(item) = self.turn.priority().window() else {
            return Ok(());
        };
        if self
            .turn
            .priority()
            .chain()
            .last()
            .is_none_or(|entry| !matches!(entry.payload, Item::Spell(_)))
        {
            return Ok(());
        }
        let actor = vm.request.player;
        let unit =
            pack_symbol(self.pack, "card_type", "unit").ok_or(MatchError::MissingSymbol("unit"))?;
        if !candidates.iter().all(|&entity| {
            self.controller(entity) == Some(actor)
                && self.has_card_type(entity, unit) == Some(true)
                && self
                    .entity_zone(entity)
                    .is_some_and(|zone| self.is_board_zone(zone))
                && entity_visible_to(&self.entry.world, actor, entity, |_, _, _, _| None)
        }) {
            return self.clear_controlled_unit_choice();
        }
        let mut actions = Vec::with_capacity(candidates.len());
        for zone in (0..self.entry.world.zone_count())
            .map(ZoneId)
            .filter(|&zone| self.is_board_zone(zone))
        {
            for &id in self.entry.world.members(zone).unwrap_or_default() {
                let Some(entity) = self.entry.world.bind_entity(id) else {
                    continue;
                };
                if candidates.contains(&entity) {
                    actions.push(ActionSpec {
                        kind: SELECT_CONTROLLED_UNIT,
                        subject: Some(entity),
                        aux: u16::from(zone.0),
                        ..Default::default()
                    });
                }
            }
        }
        if actions.len() != candidates.len() || actions.is_empty() {
            return Err(BallotError::StaleProjection.into());
        }
        let request = self.next_priority_request()?;
        self.rebuild_observers(Some(ProjectionBallot {
            active: actor,
            schema: ChoiceSchema::Option,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::ControlledUnit(ControlledUnitBallot {
            request,
            ticket: vm.ticket,
            item,
            actor,
            actions,
        });
        Ok(())
    }

    pub(super) fn clear_controlled_unit_choice(&mut self) -> Result<()> {
        if matches!(self.projected_choice, ProjectedChoice::ControlledUnit(_)) {
            self.invalidate_priority_ballot();
            self.rebuild_observers(None)?;
        }
        Ok(())
    }
}
