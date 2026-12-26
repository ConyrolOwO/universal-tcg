use tcg_core::observation::{ActionSpec, ObservationCache, entity_visible_to};
use tcg_ir::vm::{ChoiceKind, SelectionVisibility};

use super::*;

pub const SELECT_CONTROLLED_UNIT: u16 = 0x27a;
pub const SELECT_RECYCLED_RUNE: u16 = 0x27d;
pub const SELECT_RUNE_TO_READY: u16 = 0x295;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum CardChoiceKind {
    Unit,
    RecycleRune,
    ReadyRunes,
}

#[derive(Clone)]
pub(super) struct ControlledUnitBallot {
    request: NonZeroU32,
    ticket: u64,
    item: ChainId,
    actor: SeatId,
    kind: CardChoiceKind,
    schema: ChoiceSchema,
    actions: Vec<ActionSpec>,
}

impl ControlledUnitBallot {
    pub(super) fn prompt(&self) -> PriorityPrompt {
        match self.kind {
            CardChoiceKind::RecycleRune => PriorityPrompt::RuneRecycle {
                request: self.request,
                actor: self.actor,
            },
            CardChoiceKind::ReadyRunes => PriorityPrompt::ReadyRunes {
                request: self.request,
                actor: self.actor,
            },
            CardChoiceKind::Unit => PriorityPrompt::ControlledUnit {
                request: self.request,
                actor: self.actor,
            },
        }
    }

    pub(super) fn visible_request(
        &self,
        viewer: SeatId,
        cache: &ObservationCache,
        world: &WorldState,
    ) -> Option<(NonZeroU32, CardChoiceKind)> {
        (viewer == self.actor && cache.is_current(world)).then_some((self.request, self.kind))
    }
}

impl DuelObservation<'_> {
    pub fn controlled_unit_request(&self) -> Option<NonZeroU32> {
        self.controlled_unit_request
            .and_then(|(request, kind)| (kind == CardChoiceKind::Unit).then_some(request))
    }

    pub fn rune_recycle_request(&self) -> Option<NonZeroU32> {
        self.controlled_unit_request
            .and_then(|(request, kind)| (kind == CardChoiceKind::RecycleRune).then_some(request))
    }

    pub fn ready_runes_request(&self) -> Option<NonZeroU32> {
        self.controlled_unit_request
            .and_then(|(request, kind)| (kind == CardChoiceKind::ReadyRunes).then_some(request))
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
        self.submit_controlled_cards(
            actor,
            response.request,
            &[response.option],
            CardChoiceKind::Unit,
        )
    }

    pub fn submit_rune_recycle(
        &mut self,
        actor: SeatId,
        response: PriorityResponse,
    ) -> Result<ChainProgress> {
        self.submit_controlled_cards(
            actor,
            response.request,
            &[response.option],
            CardChoiceKind::RecycleRune,
        )
    }

    pub fn submit_ready_runes(
        &mut self,
        actor: SeatId,
        response: crate::spells::SpellTargetResponse<'_>,
    ) -> Result<ChainProgress> {
        self.submit_controlled_cards(
            actor,
            response.request,
            response.options,
            CardChoiceKind::ReadyRunes,
        )
    }

    fn submit_controlled_cards(
        &mut self,
        actor: SeatId,
        request: NonZeroU32,
        options: &[u16],
        kind: CardChoiceKind,
    ) -> Result<ChainProgress> {
        let ballot = self
            .controlled_unit_choice()
            .filter(|ballot| ballot.kind == kind)
            .ok_or(BallotError::StaleRequest)?;
        if actor != ballot.actor {
            return Err(BallotError::WrongSeat.into());
        }
        if request != ballot.request {
            return Err(BallotError::StaleRequest.into());
        }
        let cache = &self.entry.observers[usize::from(actor.index())];
        if !cache.is_current(&self.entry.world) {
            return Err(BallotError::StaleProjection.into());
        }
        let view = cache.observe_view();
        let visible = view
            .candidates
            .filter(|actions| {
                actions.len() == ballot.actions.len() && view.choice_schema == Some(ballot.schema)
            })
            .ok_or(BallotError::StaleProjection)?;
        let available = (0..ballot.actions.len() as u16).collect::<Vec<_>>();
        if !ballot.schema.accepts_selection(&available, options) {
            return Err(BallotError::InvalidOption.into());
        }
        let entities = options
            .iter()
            .map(|&index| {
                let index = usize::from(index);
                let choice = &visible[index];
                let selected = &ballot.actions[index];
                choice
                    .subject
                    .filter(|_| {
                        choice.kind == selected.kind
                            && choice.aux == selected.aux
                            && choice.cost_ref == 0
                            && choice.flags == 0
                            && choice.target.is_none()
                    })
                    .and_then(|handle| cache.resolve_handle(&self.entry.world, handle))
                    .filter(|&entity| selected.subject == Some(entity))
                    .ok_or(BallotError::StaleProjection)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let ticket = ballot.ticket;
        self.run_effect(|vm, host| {
            vm.resume(host, ticket, actor, &ChoiceAnswer::Entities(entities))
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
            min,
            max,
            visibility: SelectionVisibility::Public,
        } = &vm.request.kind
        else {
            return self.clear_controlled_unit_choice();
        };
        let Window::Resolving(item) = self.turn.priority().window() else {
            return Ok(());
        };
        if self.turn.priority().chain().last().is_none_or(|entry| {
            !matches!(entry.payload, Item::Spell(_) | Item::Trigger { .. })
                && (!matches!(entry.payload, Item::Activation(_))
                    || !self.equipment_copies.waiting())
        }) {
            return Ok(());
        }
        let actor = vm.request.player;
        let unit = self
            .rules
            .symbols
            .card_type_unit
            .ok_or(MatchError::MissingSymbol("unit"))?;
        let rune_zone = self.zones().owned(actor, SeatZone::Runes);
        let rune_type = self.rules.symbols.card_type_rune.filter(|&kind| {
            candidates.iter().all(|&entity| {
                self.has_card_type(entity, kind) == Some(true)
                    && self.entity_zone(entity) == rune_zone
            })
        });
        let rune = rune_type.is_some();
        let (kind, schema, action) = match (rune, *min, *max) {
            (false, 1, 1) => (
                CardChoiceKind::Unit,
                ChoiceSchema::Option,
                SELECT_CONTROLLED_UNIT,
            ),
            (true, 1, 1) => (
                CardChoiceKind::RecycleRune,
                ChoiceSchema::Set { min: 1, max: 1 },
                SELECT_RECYCLED_RUNE,
            ),
            (true, 0, max) if max > 0 => (
                CardChoiceKind::ReadyRunes,
                ChoiceSchema::Set {
                    min: 0,
                    max: max.min(candidates.len() as u16),
                },
                SELECT_RUNE_TO_READY,
            ),
            _ => return self.clear_controlled_unit_choice(),
        };
        let allowed_zone = |zone| {
            if rune {
                Some(zone) == rune_zone
            } else {
                self.is_board_zone(zone)
            }
        };
        let card_type = rune_type.unwrap_or(unit);
        if !candidates.iter().all(|&entity| {
            self.controller(entity) == Some(actor)
                && self.has_card_type(entity, card_type) == Some(true)
                && self.entity_zone(entity).is_some_and(allowed_zone)
                && entity_visible_to(&self.entry.world, actor, entity, |_, _, _, _| None)
        }) {
            return self.clear_controlled_unit_choice();
        }
        let mut actions = Vec::with_capacity(candidates.len());
        for zone in (0..self.entry.world.zone_count())
            .map(ZoneId)
            .filter(|&zone| allowed_zone(zone))
        {
            for &id in self.entry.world.members(zone).unwrap_or_default() {
                let Some(entity) = self.entry.world.bind_entity(id) else {
                    continue;
                };
                if candidates.contains(&entity) {
                    actions.push(ActionSpec {
                        kind: action,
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
            schema,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.projected_choice = ProjectedChoice::ControlledUnit(ControlledUnitBallot {
            request,
            ticket: vm.ticket,
            item,
            actor,
            kind,
            schema,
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
