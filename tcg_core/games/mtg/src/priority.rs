//! Timing and trigger ordering from Magic Comprehensive Rules 117 and 603.

use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    fmt,
};

use tcg_core::SeatId;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct StackId(u64);

impl StackId {
    pub fn get(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StackKind {
    Spell,
    ActivatedAbility,
    TriggeredAbility,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StackObject<T> {
    pub id: StackId,
    pub kind: StackKind,
    pub controller: SeatId,
    pub value: T,
}

/// CR 603.3b places the second group only after all ordinary triggers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TriggerCondition {
    Event,
    AbilityTriggered,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Action<T> {
    Cast(T),
    Activate(T),
    Special,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum State {
    CheckStateBasedActions,
    ChooseTriggerOrder(SeatId),
    Priority(SeatId),
    Resolving(StackId),
    StepEnded,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Pass {
    NextPlayer(SeatId),
    Resolve(StackId),
    EndStep,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PriorityError {
    InvalidSeatCount(u8),
    SeatOutsideGame(SeatId),
    WrongState(State),
    WrongPlayer { expected: SeatId, received: SeatId },
    WrongResolution(StackId),
    InvalidTriggerOrder,
    IdExhausted,
}

impl fmt::Display for PriorityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSeatCount(count) => write!(f, "invalid Magic seat count {count}"),
            Self::SeatOutsideGame(seat) => write!(f, "seat {} is outside the game", seat.index()),
            Self::WrongState(state) => write!(f, "this operation is unavailable during {state:?}"),
            Self::WrongPlayer { expected, received } => write!(
                f,
                "seat {} must act before seat {}",
                expected.index(),
                received.index()
            ),
            Self::WrongResolution(id) => write!(f, "stack object {id:?} is not resolving"),
            Self::InvalidTriggerOrder => f.write_str("submit each offered trigger exactly once"),
            Self::IdExhausted => f.write_str("stack object identifier exhausted"),
        }
    }
}

impl std::error::Error for PriorityError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ManaError<E> {
    Priority(PriorityError),
    Activation(E),
}

impl<E: fmt::Display> fmt::Display for ManaError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Priority(error) => error.fmt(f),
            Self::Activation(error) => error.fmt(f),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for ManaError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Priority(error) => Some(error),
            Self::Activation(error) => Some(error),
        }
    }
}

#[derive(Clone, Copy)]
enum Stage {
    CheckState { next: SeatId },
    OrderTriggers { next: SeatId },
    Priority { holder: SeatId, passed: u8 },
    Resolving(StackId),
    StepEnded,
}

struct TriggerGroup<T> {
    controller: SeatId,
    choices: Vec<StackObject<T>>,
}

/// Native timing without ownership of the world or card VM. The caller pays
/// fees, resolves returned objects, and supplies SBA and trigger observations.
pub struct Priority<T> {
    seat_count: u8,
    active: SeatId,
    stage: Stage,
    next_id: u64,
    stack: Vec<StackObject<T>>,
    waiting: Vec<(TriggerCondition, StackObject<T>)>,
    groups: VecDeque<TriggerGroup<T>>,
}

impl<T> Priority<T> {
    /// Begin a priority-bearing step or phase with the active player.
    pub fn new(seat_count: u8, active: SeatId) -> Result<Self, PriorityError> {
        if !(2..=SeatId::MAX_SEATS).contains(&seat_count) {
            return Err(PriorityError::InvalidSeatCount(seat_count));
        }
        if active.index() >= seat_count {
            return Err(PriorityError::SeatOutsideGame(active));
        }
        Ok(Self {
            seat_count,
            active,
            stage: Stage::CheckState { next: active },
            next_id: 0,
            stack: Vec::new(),
            waiting: Vec::new(),
            groups: VecDeque::new(),
        })
    }

    pub fn state(&self) -> State {
        match self.stage {
            Stage::CheckState { .. } => State::CheckStateBasedActions,
            Stage::OrderTriggers { .. } => State::ChooseTriggerOrder(
                self.groups
                    .front()
                    .expect("trigger group exists")
                    .controller,
            ),
            Stage::Priority { holder, .. } => State::Priority(holder),
            Stage::Resolving(id) => State::Resolving(id),
            Stage::StepEnded => State::StepEnded,
        }
    }

    /// From bottom to top, including the resolving object until it completes.
    pub fn stack(&self) -> &[StackObject<T>] {
        &self.stack
    }

    pub fn resolving(&self) -> Option<&StackObject<T>> {
        if matches!(self.stage, Stage::Resolving(_)) {
            self.stack.last()
        } else {
            None
        }
    }

    pub fn start_step(&mut self, active: SeatId) -> Result<(), PriorityError> {
        if !matches!(self.stage, Stage::StepEnded) {
            return Err(PriorityError::WrongState(self.state()));
        }
        self.check_seat(active)?;
        self.active = active;
        self.stage = Stage::CheckState { next: active };
        Ok(())
    }

    /// Capture a trigger with the controller at the triggering event. Each
    /// occurrence gets an independent ID even if its value equals another.
    /// During priority actions, report triggers after committing the action and
    /// before the next state-based-action check.
    pub fn capture_trigger(
        &mut self,
        controller: SeatId,
        condition: TriggerCondition,
        value: T,
    ) -> Result<StackId, PriorityError> {
        if matches!(self.stage, Stage::Priority { .. } | Stage::StepEnded) {
            return Err(PriorityError::WrongState(self.state()));
        }
        self.check_seat(controller)?;
        let object = self.new_object(controller, StackKind::TriggeredAbility, value)?;
        let id = object.id;
        self.waiting.push((condition, object));
        Ok(id)
    }

    /// Report one simultaneous SBA batch. An applied batch requires another
    /// check before any waiting trigger can be placed on the stack.
    pub fn state_based_actions_checked(&mut self, applied: bool) -> Result<(), PriorityError> {
        let Stage::CheckState { next } = self.stage else {
            return Err(PriorityError::WrongState(self.state()));
        };
        if applied {
            return Ok(());
        }
        if self.waiting.is_empty() {
            self.stage = Stage::Priority {
                holder: next,
                passed: 0,
            };
            return Ok(());
        }
        self.group_waiting_triggers();
        self.stage = Stage::OrderTriggers { next };
        Ok(())
    }

    pub fn offered_triggers(&self) -> &[StackObject<T>] {
        self.groups.front().map_or(&[], |group| &group.choices)
    }

    /// Announce the current controller's triggers in bottom-to-top order.
    /// A rejected permutation leaves the whole group available to retry.
    pub fn put_triggers(
        &mut self,
        controller: SeatId,
        order: &[StackId],
    ) -> Result<(), PriorityError> {
        let Stage::OrderTriggers { next } = self.stage else {
            return Err(PriorityError::WrongState(self.state()));
        };
        let group = self.groups.front().expect("trigger group exists");
        check_player(group.controller, controller)?;
        let requested: BTreeSet<_> = order.iter().copied().collect();
        if requested.len() != order.len()
            || requested.len() != group.choices.len()
            || !group
                .choices
                .iter()
                .all(|object| requested.contains(&object.id))
        {
            return Err(PriorityError::InvalidTriggerOrder);
        }
        let mut choices: BTreeMap<_, _> = self
            .groups
            .pop_front()
            .expect("group was checked")
            .choices
            .into_iter()
            .map(|object| (object.id, object))
            .collect();
        self.stack.extend(
            order
                .iter()
                .map(|id| choices.remove(id).expect("permutation was checked")),
        );
        if self.groups.is_empty() {
            self.stage = Stage::CheckState { next };
        }
        Ok(())
    }

    /// Commit an action once its external legality and payment checks pass.
    /// The actor keeps their priority opportunity, with a new pass sequence.
    pub fn act(
        &mut self,
        actor: SeatId,
        action: Action<T>,
    ) -> Result<Option<StackId>, PriorityError> {
        self.require_priority(actor)?;
        let object = match action {
            Action::Cast(value) => Some(self.new_object(actor, StackKind::Spell, value)?),
            Action::Activate(value) => {
                Some(self.new_object(actor, StackKind::ActivatedAbility, value)?)
            }
            Action::Special => None,
        };
        let id = object.as_ref().map(|object| object.id);
        self.stack.extend(object);
        self.stage = Stage::CheckState { next: actor };
        Ok(id)
    }

    /// Resolve an activated mana ability during its player's priority under
    /// CR 605.3b. The callback checks card-specific legality, pays, and applies
    /// the ability synchronously. A callback error leaves scheduling unchanged.
    /// A host handling a mana request during another operation owns that window.
    pub fn activate_mana<R, E>(
        &mut self,
        actor: SeatId,
        execute: impl FnOnce() -> Result<R, E>,
    ) -> Result<R, ManaError<E>> {
        self.require_priority(actor).map_err(ManaError::Priority)?;
        let value = execute().map_err(ManaError::Activation)?;
        self.stage = Stage::CheckState { next: actor };
        Ok(value)
    }

    pub fn pass(&mut self, actor: SeatId) -> Result<Pass, PriorityError> {
        let passed = self.require_priority(actor)? + 1;
        if passed < self.seat_count {
            let holder =
                SeatId::new((actor.index() + 1) % self.seat_count).expect("seats validated");
            self.stage = Stage::Priority { holder, passed };
            return Ok(Pass::NextPlayer(holder));
        }
        if let Some(object) = self.stack.last() {
            self.stage = Stage::Resolving(object.id);
            return Ok(Pass::Resolve(object.id));
        }
        self.stage = Stage::StepEnded;
        Ok(Pass::EndStep)
    }

    /// After this object completes, priority goes to the active player even
    /// when the previous object was controlled by another player.
    pub fn finish_resolution(&mut self, id: StackId) -> Result<(), PriorityError> {
        let Stage::Resolving(resolving) = self.stage else {
            return Err(PriorityError::WrongState(self.state()));
        };
        if id != resolving {
            return Err(PriorityError::WrongResolution(id));
        }
        self.stack.pop();
        self.stage = Stage::CheckState { next: self.active };
        Ok(())
    }

    fn check_seat(&self, seat: SeatId) -> Result<(), PriorityError> {
        if seat.index() >= self.seat_count {
            return Err(PriorityError::SeatOutsideGame(seat));
        }
        Ok(())
    }

    fn require_priority(&self, actor: SeatId) -> Result<u8, PriorityError> {
        let Stage::Priority { holder, passed } = self.stage else {
            return Err(PriorityError::WrongState(self.state()));
        };
        check_player(holder, actor)?;
        Ok(passed)
    }

    fn new_object(
        &mut self,
        controller: SeatId,
        kind: StackKind,
        value: T,
    ) -> Result<StackObject<T>, PriorityError> {
        let id = StackId(self.next_id);
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(PriorityError::IdExhausted)?;
        Ok(StackObject {
            id,
            kind,
            controller,
            value,
        })
    }

    fn group_waiting_triggers(&mut self) {
        let seats = self.seat_count as usize;
        let active = self.active.index() as usize;
        let mut choices: Vec<Vec<_>> = (0..2 * seats).map(|_| Vec::new()).collect();
        for (condition, object) in self.waiting.drain(..) {
            let rank = (object.controller.index() as usize + seats - active) % seats;
            let round = usize::from(condition == TriggerCondition::AbilityTriggered);
            choices[round * seats + rank].push(object);
        }
        self.groups
            .extend(choices.into_iter().filter_map(|choices| {
                Some(TriggerGroup {
                    controller: choices.first()?.controller,
                    choices,
                })
            }));
    }
}

fn check_player(expected: SeatId, received: SeatId) -> Result<(), PriorityError> {
    if expected != received {
        return Err(PriorityError::WrongPlayer { expected, received });
    }
    Ok(())
}
