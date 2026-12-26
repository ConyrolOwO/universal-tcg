//! Select and assign a friendly Unit's damage to its paid targets.

use tcg_core::{choice::ChoiceSchema, observation::ActionSpec};
use tcg_ir::{
    play_spec::read_play_spec,
    schedule::ReadyTrigger,
    vm::{ChoiceKind, ChoiceRequest, Immediate, SelectionVisibility, VmDamageHit},
};
use tcg_pack::{ArchivedSlotKind, ArchivedSlotStatus};

use super::*;
use crate::{
    battlefield_effects::{BoardDeparture, DepartureKind, PermanentKind},
    spells::SpellTargetResponse,
};

pub(super) const OPERATION: &str = "resolve_split_damage";
pub const KEEP_SPLIT_TARGET: u16 = 0x284;
pub const ASSIGN_SPLIT_AMOUNT: u16 = 0x285;
const KEEP: ResumePayload = ResumePayload([b'K'; 64]);
const ASSIGN: ResumePayload = ResumePayload([b'S'; 64]);

#[derive(Clone, Default)]
pub(super) struct SplitDamage {
    assignment: Option<Assignment>,
    kills: Option<Kills>,
}

#[derive(Clone)]
struct Assignment {
    origin: Origin,
    definition: CardDefId,
    body: u32,
    dealer: EntityRef,
    targets: Vec<EntityRef>,
    remaining: u16,
    amounts: Vec<u16>,
    projected: Option<Projected>,
}

#[derive(Clone)]
struct Projected {
    request: NonZeroU32,
    ticket: u64,
    schema: ChoiceSchema,
    actions: Vec<ActionSpec>,
}

#[derive(Clone)]
struct Kills {
    origin: Origin,
    definition: CardDefId,
    body: u32,
    marked: Vec<EntityRef>,
    departed: Vec<BoardDeparture>,
}

impl SplitDamage {
    pub(super) fn committed_targets(&self) -> &[EntityRef] {
        self.assignment
            .as_ref()
            .filter(|assignment| {
                assignment.targets.len()
                    <= usize::from(assignment.remaining) + assignment.amounts.len()
            })
            .map_or(&[], |assignment| assignment.targets.as_slice())
    }

    pub(super) fn prompt(&self) -> Option<(NonZeroU32, SeatId)> {
        let assignment = self.assignment.as_ref()?;
        Some((
            assignment.projected.as_ref()?.request,
            assignment.origin.actor,
        ))
    }

    pub(super) fn waiting(&self) -> bool {
        self.assignment.is_some()
    }
}

impl Assignment {
    fn remaining_targets(&self) -> &[EntityRef] {
        &self.targets[self.amounts.len()..]
    }

    fn choice(&self, kind: ChoiceKind, payload: ResumePayload) -> HostStep<()> {
        HostStep::NeedChoice {
            request: ChoiceRequest {
                player: self.origin.actor,
                kind,
            },
            payload,
        }
    }

    fn next(&mut self) -> Option<HostStep<()>> {
        let remaining = self.remaining_targets().len();
        let remaining_amount = usize::from(self.remaining);
        if self.amounts.is_empty() && remaining > remaining_amount {
            return Some(self.choice(
                ChoiceKind::Entities {
                    candidates: self.targets.clone(),
                    min: self.remaining,
                    max: self.remaining,
                    visibility: SelectionVisibility::Public,
                },
                KEEP,
            ));
        }
        if remaining == 1 {
            self.amounts.push(self.remaining);
        } else if remaining == remaining_amount {
            self.amounts.extend(std::iter::repeat_n(1, remaining));
        } else {
            return Some(self.choice(
                ChoiceKind::Modes {
                    candidates: (1..=(remaining_amount - remaining + 1) as u32).collect(),
                },
                ASSIGN,
            ));
        }
        self.remaining = 0;
        None
    }

    fn accept(&mut self, payload: ResumePayload, answer: &ChoiceAnswer) -> Option<()> {
        let remaining = self.remaining_targets().len();
        match (payload, answer) {
            (KEEP, ChoiceAnswer::Entities(targets))
                if self.amounts.is_empty()
                    && remaining > usize::from(self.remaining)
                    && ChoiceSchema::Set {
                        min: self.remaining,
                        max: self.remaining,
                    }
                    .accepts_selection(&self.targets, targets) =>
            {
                self.targets.retain(|target| targets.contains(target));
            }
            (ASSIGN, ChoiceAnswer::Mode(value))
                if remaining > 1 && usize::from(self.remaining) > remaining =>
            {
                let value = u16::try_from(*value).ok()?;
                if value == 0 || usize::from(value) > usize::from(self.remaining) - remaining + 1 {
                    return None;
                }
                self.amounts.push(value);
                self.remaining -= value;
            }
            _ => return None,
        }
        self.projected = None;
        Some(())
    }
}

impl DuelObservation<'_> {
    pub const fn split_damage_request(&self) -> Option<NonZeroU32> {
        self.split_damage_request
    }
}

impl<R: RngSource + Clone> Duel<'_, R> {
    pub(super) fn start_split_damage(
        &mut self,
        origin: Origin,
        arguments: &[Immediate],
    ) -> std::result::Result<HostStep<()>, VmError> {
        let [
            Immediate::Text(dealer_role),
            Immediate::Text(target_role),
            Immediate::Stat(stat),
            Immediate::Text(subroutine),
        ] = arguments
        else {
            return Err(VmError::Malformed("split damage arguments"));
        };
        let Window::Resolving(id) = self.turn.priority().window() else {
            return Err(VmError::InvalidChoice);
        };
        let Some(Item::Spell(spell)) = self
            .turn
            .priority()
            .chain()
            .last()
            .filter(|entry| entry.id == id && origin.chain_item == Some(id.get()))
            .map(|entry| &entry.payload)
        else {
            return Err(VmError::InvalidChoice);
        };
        if spell.paid.actor != origin.actor
            || spell.paid.source != origin.source
            || self.split_damage.waiting()
            || self.split_damage.kills.is_some()
        {
            return Err(VmError::InvalidChoice);
        }
        let definition = spell.definition;
        let spec = read_play_spec(self.pack, definition)
            .map_err(host_error)?
            .ok_or(VmError::Malformed("split damage play specification"))?;
        let group = |role| {
            let index = spec
                .targets
                .iter()
                .position(|group| group.bind.index == role)?;
            Some(spell.paid.targets.get(index)?.objects.as_slice())
        };
        let Some([dealer]) = group(*dealer_role) else {
            return Err(VmError::Malformed(
                "split damage requires one declared dealer",
            ));
        };
        let dealer = *dealer;
        let unit = self
            .rules
            .symbols
            .card_type_unit
            .ok_or(VmError::Malformed("missing unit type"))?;
        let view = self.view();
        if view.has_card_type(dealer, unit) != Some(true)
            || view.controller(dealer) != Some(origin.actor)
            || !view
                .entity_zone(dealer)
                .is_some_and(|zone| self.is_board_zone(zone))
        {
            return Ok(HostStep::Complete(()));
        }
        let targets: Vec<_> = group(*target_role)
            .ok_or(VmError::Malformed("split damage recipient group"))?
            .iter()
            .copied()
            .filter(|&target| {
                view.has_card_type(target, unit) == Some(true)
                    && view.controller(target) == self.opponent(origin.actor)
                    && view
                        .entity_zone(target)
                        .is_some_and(|zone| self.zones().is_battlefield(self.world(), zone))
            })
            .collect();
        let remaining = view
            .combat_or_derived_might(dealer, *stat)
            .unwrap_or_default();
        if targets.is_empty() || remaining == 0 {
            return Ok(HostStep::Complete(()));
        }
        let remaining = u16::try_from(remaining).map_err(host_error)?;
        let card = &self.pack.cards[definition.0 as usize];
        let first = card.slots.start.to_native();
        let body = (first..first + card.slots.len.to_native())
            .find(|&index| {
                let slot = &self.pack.bytecode.slots[index as usize];
                matches!(slot.kind, ArchivedSlotKind::Subroutine)
                    && matches!(slot.status, ArchivedSlotStatus::Executable)
                    && slot
                        .binding
                        .as_ref()
                        .is_some_and(|name| name.to_native() == *subroutine)
            })
            .ok_or(VmError::UnknownSubroutine(*subroutine))?;
        self.continue_split_damage(Assignment {
            origin,
            definition,
            body,
            dealer,
            targets,
            remaining,
            amounts: Vec::new(),
            projected: None,
        })
    }

    pub(super) fn resume_split_damage(
        &mut self,
        origin: Origin,
        payload: ResumePayload,
        answer: &ChoiceAnswer,
    ) -> std::result::Result<HostStep<()>, VmError> {
        let mut assignment = self
            .split_damage
            .assignment
            .clone()
            .ok_or(VmError::InvalidChoice)?;
        if assignment.origin != origin || assignment.accept(payload, answer).is_none() {
            return Err(VmError::InvalidChoice);
        }
        self.continue_split_damage(assignment)
    }

    fn continue_split_damage(
        &mut self,
        mut assignment: Assignment,
    ) -> std::result::Result<HostStep<()>, VmError> {
        if let Some(choice) = assignment.next() {
            self.split_damage.assignment = Some(assignment);
            return Ok(choice);
        }
        let hits = assignment
            .targets
            .iter()
            .zip(&assignment.amounts)
            .map(|(&target, &amount)| VmDamageHit {
                source: assignment.dealer,
                target,
                amount: i32::from(amount),
            })
            .collect();
        let receipt =
            self.apply_board_intent(assignment.origin, &VmIntent::DealDamageBatch { hits })?;
        self.split_damage.assignment = None;
        if !receipt.marks.is_empty() {
            self.split_damage.kills = Some(Kills {
                origin: assignment.origin,
                definition: assignment.definition,
                body: assignment.body,
                marked: receipt
                    .marks
                    .into_iter()
                    .map(|mark| mark.draft.target.lki.entity)
                    .collect(),
                departed: Vec::new(),
            });
        }
        Ok(HostStep::Complete(()))
    }

    pub(super) fn record_split_damage_death(&mut self, departure: BoardDeparture) {
        let Some(kills) = self.split_damage.kills.as_mut() else {
            return;
        };
        if departure.draft.kind != PermanentKind::Unit
            || departure.draft.cause != DepartureKind::LethalDamage
        {
            return;
        }
        if let Some(index) = kills
            .marked
            .iter()
            .position(|&entity| entity == departure.draft.before.lki.entity)
        {
            kills.marked.swap_remove(index);
            kills.departed.push(departure);
        }
    }

    pub(super) fn finish_split_damage_cleanup(&mut self, id: ChainId) {
        let Some(kills) = self
            .split_damage
            .kills
            .take_if(|kills| kills.origin.chain_item == Some(id.get()))
        else {
            return;
        };
        let source = self
            .world()
            .bind_entity(kills.origin.source.entity)
            .unwrap_or(kills.origin.source);
        for death in kills.departed {
            let before = death.draft.before.lki;
            let donor = death.arrived.unwrap_or(before.entity);
            let mut capture = CapturedTrigger::from_reflexive(
                donor,
                kills.definition,
                ReadyTrigger {
                    origin: Origin {
                        source,
                        ..kills.origin
                    },
                    body_slot: kills.body,
                    captures: Vec::new(),
                    optional: false,
                    optional_fee: None,
                },
            );
            capture.last_known = Some(Box::new(before));
            self.pending_triggers.push(capture);
        }
    }

    pub(super) fn sync_split_damage(&mut self, progress: &Progress) -> Result<()> {
        let (Some(assignment), Progress::NeedChoice(ballot)) =
            (&self.split_damage.assignment, progress)
        else {
            return Ok(());
        };
        if assignment
            .projected
            .as_ref()
            .is_some_and(|projection| projection.ticket == ballot.ticket)
        {
            return Ok(());
        }
        let actions: Vec<_> = match &ballot.request.kind {
            ChoiceKind::Entities { candidates, .. } => candidates
                .iter()
                .map(|&target| ActionSpec {
                    kind: KEEP_SPLIT_TARGET,
                    subject: Some(target),
                    ..ActionSpec::default()
                })
                .collect(),
            ChoiceKind::Modes { candidates } => candidates
                .iter()
                .map(|&amount| ActionSpec {
                    kind: ASSIGN_SPLIT_AMOUNT,
                    subject: assignment.remaining_targets().first().copied(),
                    aux: amount as u16,
                    ..ActionSpec::default()
                })
                .collect(),
            _ => return Err(VmError::InvalidChoice.into()),
        };
        let request = self.next_priority_request()?;
        let schema = ballot.request.kind.schema();
        self.rebuild_observers(Some(ProjectionBallot {
            active: ballot.request.player,
            schema,
            actions: &actions,
        }))?;
        self.priority_sequence = request.get();
        self.split_damage
            .assignment
            .as_mut()
            .expect("pending split assignment")
            .projected = Some(Projected {
            request,
            ticket: ballot.ticket,
            schema,
            actions,
        });
        Ok(())
    }

    /// Answer the active seat's exact keep set or single damage amount.
    pub fn submit_split_damage(
        &mut self,
        actor: SeatId,
        response: SpellTargetResponse<'_>,
    ) -> Result<ChainProgress> {
        let assignment = self
            .split_damage
            .assignment
            .as_ref()
            .ok_or(BallotError::StaleRequest)?;
        let projection = assignment
            .projected
            .as_ref()
            .filter(|projection| projection.request == response.request)
            .ok_or(BallotError::StaleRequest)?;
        if actor != assignment.origin.actor {
            return Err(BallotError::WrongSeat.into());
        }
        let observer = &self.entry.observers[usize::from(actor.index())];
        if !observer.is_current(self.world()) {
            return Err(BallotError::StaleProjection.into());
        }
        let visible = observer
            .observe_view()
            .candidates
            .ok_or(BallotError::StaleProjection)?;
        let selected = response
            .options
            .iter()
            .map(|&index| {
                let index = usize::from(index);
                let action = projection
                    .actions
                    .get(index)
                    .ok_or(BallotError::InvalidOption)?;
                let candidate = visible.get(index).ok_or(BallotError::StaleProjection)?;
                if candidate.kind != action.kind
                    || candidate.aux != action.aux
                    || candidate
                        .subject
                        .and_then(|handle| observer.resolve_handle(self.world(), handle))
                        != action.subject
                {
                    return Err(BallotError::StaleProjection);
                }
                Ok(*action)
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let answer = match (projection.schema, selected.as_slice()) {
            (ChoiceSchema::Option, [action]) => ChoiceAnswer::Mode(u32::from(action.aux)),
            (ChoiceSchema::Set { .. }, actions) => {
                ChoiceAnswer::Entities(actions.iter().filter_map(|action| action.subject).collect())
            }
            _ => return Err(BallotError::InvalidOption.into()),
        };
        let ticket = projection.ticket;
        self.run_effect(|vm, host| vm.resume(host, ticket, actor, &answer))
    }
}

fn host_error(error: impl std::fmt::Display) -> VmError {
    VmError::HostFailure(error.to_string())
}

#[cfg(test)]
mod tests {
    use tcg_core::{EntityId, Incarnation};

    use super::*;

    fn unit(id: u16) -> EntityRef {
        EntityRef {
            entity: EntityId(id),
            incarnation: Incarnation(1),
        }
    }

    fn assignment(remaining: u16) -> Assignment {
        Assignment {
            origin: Origin {
                actor: SeatId::default(),
                source: unit(0),
                chain_item: Some(1),
            },
            definition: CardDefId(0),
            body: 0,
            dealer: unit(1),
            targets: vec![unit(2), unit(3), unit(4)],
            remaining,
            amounts: Vec::new(),
            projected: None,
        }
    }

    #[test]
    fn split_damage_trims_original_group_then_forces_equal_budget() {
        let mut work = assignment(2);
        let Some(HostStep::NeedChoice {
            request,
            payload: KEEP,
        }) = work.next()
        else {
            panic!("a reduced live budget requires a selection from the paid group");
        };
        assert_eq!(request.kind.schema(), ChoiceSchema::Set { min: 2, max: 2 });
        assert!(
            work.accept(KEEP, &ChoiceAnswer::Entities(vec![unit(4)]))
                .is_none()
        );
        assert!(
            work.accept(KEEP, &ChoiceAnswer::Entities(vec![unit(4), unit(5)]))
                .is_none()
        );
        assert!(
            work.accept(KEEP, &ChoiceAnswer::Entities(vec![unit(4), unit(2)]))
                .is_some()
        );
        assert!(work.next().is_none());
        assert_eq!(work.targets, [unit(2), unit(4)]);
        assert_eq!(work.amounts, [1, 1]);
    }

    #[test]
    fn split_damage_reserves_one_for_later_targets_and_forces_the_last() {
        let mut work = assignment(6);
        for (candidates, amount) in [(vec![1, 2, 3, 4], 2), (vec![1, 2, 3], 1)] {
            let Some(HostStep::NeedChoice {
                request,
                payload: ASSIGN,
            }) = work.next()
            else {
                panic!("multiple positive allocations are possible");
            };
            assert_eq!(request.kind, ChoiceKind::Modes { candidates });
            assert!(work.accept(ASSIGN, &ChoiceAnswer::Mode(0)).is_none());
            assert!(work.accept(ASSIGN, &ChoiceAnswer::Mode(amount)).is_some());
        }
        assert!(work.next().is_none());
        assert_eq!(work.amounts, [2, 1, 3]);
    }
}
