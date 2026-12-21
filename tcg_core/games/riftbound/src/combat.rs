//! Riftbound V136 combat assignment after the Showdown's Focus window closes.

mod printed;
#[cfg(test)]
mod tests;

pub use printed::{CombatCatalog, CombatPrint};

use std::fmt;
use tcg_core::{EntityRef, SeatId};

/// Effective battlefield facts after role bonuses, effects and attachments.
/// The roster preserves the battlefield's public member order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CombatUnit {
    pub unit: EntityRef,
    pub controller: SeatId,
    pub might: u32,
    pub marked: u32,
    pub tank: bool,
    pub backline: bool,
    pub contributes: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AssignmentRules {
    pub ignore_attacker_targets_tank: bool,
    pub ignore_defender_targets_tank: bool,
    pub recall_defenders_on_tie: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DamagePriority {
    Tank,
    Backline,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Allocation {
    pub target: EntityRef,
    pub amount: u32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AssignmentChoice {
    Priority {
        target: EntityRef,
        options: [DamagePriority; 2],
    },
    Allocate(Vec<Allocation>),
    OverflowTarget(Vec<EntityRef>),
    OverflowAmount {
        target: EntityRef,
        max: u32,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssignmentRequest {
    pub seat: SeatId,
    pub id: u32,
    pub choice: AssignmentChoice,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AssignmentAnswer {
    Priority(DamagePriority),
    Allocate(Allocation),
    OverflowTarget(EntityRef),
    OverflowAmount(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AssignedDamage {
    pub seat: SeatId,
    pub allocation: Allocation,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CombatOutcome {
    /// All positive damage from the two sides, aggregated in first-hit order.
    pub damage: Vec<Allocation>,
    /// Units to process together in battlefield order.
    pub defeated: Vec<EntityRef>,
    /// Surviving attackers recalled before a defender retains control on a tie.
    pub recalled: Vec<EntityRef>,
    pub winner: Option<SeatId>,
    pub controller: Option<SeatId>,
    /// The seat entitled to a Conquer when control changes to that seat.
    pub conquer: Option<SeatId>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CombatProgress<'a> {
    Awaiting(&'a AssignmentRequest),
    Resolved(&'a CombatOutcome),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CombatError {
    InvalidSeat(SeatId),
    RepeatedUnit(EntityRef),
    InvalidChoice,
    AmountOverflow,
    RequestOverflow,
    MissingSymbol(&'static str),
    InvalidUnitPrint(tcg_core::CardDefId),
    EffectiveMightRequired(EntityRef),
}

impl fmt::Display for CombatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSeat(seat) => write!(f, "invalid 1v1 combat seat {}", seat.index()),
            Self::RepeatedUnit(reference) => write!(f, "repeated combat unit {reference:?}"),
            Self::InvalidChoice => f.write_str("invalid combat assignment"),
            Self::AmountOverflow => f.write_str("combat damage amount overflow"),
            Self::RequestOverflow => f.write_str("combat request IDs exhausted"),
            Self::MissingSymbol(name) => write!(f, "missing pack symbol {name}"),
            Self::InvalidUnitPrint(id) => write!(f, "invalid printed combat profile {}", id.0),
            Self::EffectiveMightRequired(reference) => {
                write!(f, "effective base Might is required for {reference:?}")
            }
        }
    }
}

impl std::error::Error for CombatError {}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Target {
    unit: CombatUnit,
    // CR 467.2.c.10: a damage-immune unit is exempt from mandatory assignment.
    minimum_lethal: Option<u32>,
    priority: Option<DamagePriority>,
    assigned: bool,
    damage: u32,
}

/// Both sides assign against one frozen roster. The host receives the combined
/// damage batch before moving victims or following up on the control change.
#[derive(Clone, Debug)]
pub struct Combat {
    attacker: SeatId,
    previous_controller: Option<SeatId>,
    declared: bool,
    rules: AssignmentRules,
    roster: Vec<Target>,
    remaining: [u32; 2],
    assigner: SeatId,
    overflow_target: Option<EntityRef>,
    request: Option<AssignmentRequest>,
    sequence: u32,
    assignments: Vec<AssignedDamage>,
    outcome: Option<CombatOutcome>,
}

impl Combat {
    pub fn new(
        attacker: SeatId,
        previous_controller: Option<SeatId>,
        declared: bool,
        roster: impl IntoIterator<Item = CombatUnit>,
        rules: AssignmentRules,
    ) -> Result<Self, CombatError> {
        Self::new_with_lethal(
            attacker,
            previous_controller,
            declared,
            roster,
            rules,
            |unit| Some(unit.might.saturating_sub(unit.marked).max(1)),
        )
    }

    pub(crate) fn new_with_lethal(
        attacker: SeatId,
        previous_controller: Option<SeatId>,
        declared: bool,
        roster: impl IntoIterator<Item = CombatUnit>,
        rules: AssignmentRules,
        minimum_lethal: impl Fn(CombatUnit) -> Option<u32>,
    ) -> Result<Self, CombatError> {
        check_seat(attacker)?;
        if let Some(controller) = previous_controller {
            check_seat(controller)?;
        }
        let mut targets: Vec<Target> = Vec::new();
        let mut remaining = [0u32; 2];
        let mut present = [false; 2];
        for unit in roster {
            check_seat(unit.controller)?;
            if targets
                .iter()
                .any(|target| target.unit.unit.entity == unit.unit.entity)
            {
                return Err(CombatError::RepeatedUnit(unit.unit));
            }
            let seat = index(unit.controller);
            present[seat] = true;
            if unit.contributes && declared {
                remaining[seat] = remaining[seat]
                    .checked_add(unit.might)
                    .ok_or(CombatError::AmountOverflow)?;
            }
            targets.push(Target {
                unit,
                minimum_lethal: minimum_lethal(unit),
                priority: None,
                assigned: false,
                damage: 0,
            });
        }
        if !present.into_iter().all(|side| side) {
            remaining = [0; 2];
        }
        Ok(Self {
            attacker,
            previous_controller,
            declared,
            rules,
            roster: targets,
            remaining,
            assigner: attacker,
            overflow_target: None,
            request: None,
            sequence: 0,
            assignments: Vec::new(),
            outcome: None,
        })
    }

    pub fn assignments(&self) -> &[AssignedDamage] {
        &self.assignments
    }

    pub fn advance(&mut self) -> Result<CombatProgress<'_>, CombatError> {
        while self.request.is_none() && self.outcome.is_none() {
            let remaining = self.remaining[index(self.assigner)];
            if remaining == 0 {
                if self.assigner == self.attacker {
                    self.assigner = opponent(self.attacker);
                } else {
                    self.outcome = Some(self.resolve());
                }
                continue;
            }
            let all = self
                .roster
                .iter()
                .filter(|target| target.unit.controller != self.assigner)
                .collect::<Vec<_>>();
            if let [target] = all.as_slice() {
                self.allocate(Allocation {
                    target: target.unit.unit,
                    amount: remaining,
                });
                continue;
            }
            let unassigned = all
                .iter()
                .copied()
                .filter(|target| !target.assigned && target.minimum_lethal.is_some());
            let choice = match self.preferred(unassigned) {
                Preferred::Conflict(target) => AssignmentChoice::Priority {
                    target,
                    options: [DamagePriority::Tank, DamagePriority::Backline],
                },
                Preferred::Targets(targets) if !targets.is_empty() => AssignmentChoice::Allocate(
                    targets
                        .into_iter()
                        .map(|target| Allocation {
                            target: target.unit.unit,
                            amount: remaining.min(target.minimum_lethal.expect("required target")),
                        })
                        .collect(),
                ),
                _ => self.overflow_target.map_or_else(
                    || {
                        AssignmentChoice::OverflowTarget(
                            all.iter().map(|target| target.unit.unit).collect(),
                        )
                    },
                    |target| AssignmentChoice::OverflowAmount {
                        target,
                        max: remaining,
                    },
                ),
            };
            self.sequence = self
                .sequence
                .checked_add(1)
                .ok_or(CombatError::RequestOverflow)?;
            self.request = Some(AssignmentRequest {
                seat: self.assigner,
                id: self.sequence,
                choice,
            });
        }
        if let Some(request) = &self.request {
            Ok(CombatProgress::Awaiting(request))
        } else {
            Ok(CombatProgress::Resolved(
                self.outcome.as_ref().expect("computed outcome"),
            ))
        }
    }

    pub fn submit(
        &mut self,
        seat: SeatId,
        id: u32,
        answer: AssignmentAnswer,
    ) -> Result<(), CombatError> {
        let request = self
            .request
            .as_ref()
            .filter(|request| request.seat == seat && request.id == id)
            .ok_or(CombatError::InvalidChoice)?;
        match (&request.choice, answer) {
            (
                AssignmentChoice::Priority { target, options },
                AssignmentAnswer::Priority(priority),
            ) if options.contains(&priority) => {
                let target = *target;
                self.target_mut(target).priority = Some(priority);
            }
            (AssignmentChoice::Allocate(options), AssignmentAnswer::Allocate(allocation))
                if options.contains(&allocation) =>
            {
                self.allocate(allocation);
            }
            (
                AssignmentChoice::OverflowTarget(options),
                AssignmentAnswer::OverflowTarget(target),
            ) if options.contains(&target) => {
                self.overflow_target = Some(target);
            }
            (
                AssignmentChoice::OverflowAmount { target, max },
                AssignmentAnswer::OverflowAmount(amount),
            ) if (1..=*max).contains(&amount) => {
                let target = *target;
                self.allocate(Allocation { target, amount });
                self.overflow_target = None;
            }
            _ => return Err(CombatError::InvalidChoice),
        }
        self.request = None;
        Ok(())
    }

    fn preferred<'a>(&self, unassigned: impl Iterator<Item = &'a Target> + Clone) -> Preferred<'a> {
        let ignore_tank = if self.assigner == self.attacker {
            self.rules.ignore_attacker_targets_tank
        } else {
            self.rules.ignore_defender_targets_tank
        };
        let tank = |target: &Target| target.unit.tank && !ignore_tank;
        let is_ordinary = |target: &Target| !tank(target) && !target.unit.backline;
        let is_unresolved =
            |target: &Target| tank(target) && target.unit.backline && target.priority.is_none();
        if unassigned.clone().any(is_ordinary)
            && let Some(unresolved) = unassigned.clone().find(|target| is_unresolved(target))
        {
            return Preferred::Conflict(unresolved.unit.unit);
        }
        let rank = |target: &Target| {
            if tank(target)
                && (!target.unit.backline || target.priority == Some(DamagePriority::Tank))
            {
                0
            } else if is_ordinary(target) {
                1
            } else if is_unresolved(target) {
                2
            } else {
                3
            }
        };
        let best = unassigned.clone().map(rank).min();
        Preferred::Targets(
            unassigned
                .filter(|target| Some(rank(target)) == best)
                .collect(),
        )
    }

    fn allocate(&mut self, allocation: Allocation) {
        self.remaining[index(self.assigner)] -= allocation.amount;
        let target = self.target_mut(allocation.target);
        target.assigned = true;
        target.damage += allocation.amount;
        self.assignments.push(AssignedDamage {
            seat: self.assigner,
            allocation,
        });
    }

    fn target_mut(&mut self, unit: EntityRef) -> &mut Target {
        self.roster
            .iter_mut()
            .find(|target| target.unit.unit == unit)
            .expect("assigned roster target")
    }

    fn resolve(&self) -> CombatOutcome {
        let mut damage: Vec<Allocation> = Vec::new();
        for entry in &self.assignments {
            if let Some(existing) = damage
                .iter_mut()
                .find(|existing| existing.target == entry.allocation.target)
            {
                existing.amount += entry.allocation.amount;
            } else {
                damage.push(entry.allocation);
            }
        }
        let mut defeated = Vec::new();
        let mut surviving = [Vec::new(), Vec::new()];
        for target in &self.roster {
            let unit = target.unit;
            let already_lethal = unit.marked > 0 && unit.marked >= unit.might;
            if self.declared
                && (already_lethal
                    || target
                        .minimum_lethal
                        .is_some_and(|minimum| target.damage >= minimum))
            {
                defeated.push(unit.unit);
            } else {
                surviving[index(unit.controller)].push(unit.unit);
            }
        }
        let defender = opponent(self.attacker);
        let mut recalled = Vec::new();
        if self.declared && !surviving[index(defender)].is_empty() {
            recalled.append(&mut surviving[index(self.attacker)]);
            if !recalled.is_empty() && self.rules.recall_defenders_on_tie {
                recalled.append(&mut surviving[index(defender)]);
            }
        }
        let controller = match (surviving[0].is_empty(), surviving[1].is_empty()) {
            (false, true) => SeatId::new(0),
            (true, false) => SeatId::new(1),
            _ => None,
        };
        CombatOutcome {
            damage,
            defeated,
            winner: (self.declared && recalled.is_empty())
                .then_some(controller)
                .flatten(),
            controller,
            conquer: controller.filter(|controller| Some(*controller) != self.previous_controller),
            recalled,
        }
    }
}

enum Preferred<'a> {
    Conflict(EntityRef),
    Targets(Vec<&'a Target>),
}

fn check_seat(seat: SeatId) -> Result<(), CombatError> {
    if seat.index() < 2 {
        Ok(())
    } else {
        Err(CombatError::InvalidSeat(seat))
    }
}

fn index(seat: SeatId) -> usize {
    usize::from(seat.index())
}

fn opponent(seat: SeatId) -> SeatId {
    SeatId::new(seat.index() ^ 1).expect("validated 1v1 seat")
}
