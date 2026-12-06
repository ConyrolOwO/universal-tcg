//! 按化生、实体或牌定义与席位记录能力次数。

use std::{collections::BTreeMap, fmt};

use crate::{CardDefId, EntityId, EntityRef, SeatId, WorldState};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UsageScope {
    PerIncarnation,
    PerEntity,
    PerEntityPerPlayer,
    PerCardDefPerPlayer,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UsageReset {
    Never,
    PerTurn,
    PerRound,
    /// 本能力槽中的事件过滤器下标。
    OnEvent(u32),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UsageLimit {
    pub scope: UsageScope,
    pub count: u16,
    pub reset: UsageReset,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct UsageClock {
    pub turn: u64,
    pub round: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UsageAttempt {
    pub ability: u32,
    pub source: EntityRef,
    pub actor: SeatId,
    pub clock: UsageClock,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UsageResetRequest {
    pub filter: u32,
    pub origin: UsageAttempt,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UsageError {
    StaleSource(EntityRef),
    InvalidSeat(SeatId),
    ZeroLimit,
    LimitReached { ability: u32, max: u16 },
}

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::StaleSource(source) => write!(f, "invalid ability source {source:?}"),
            Self::InvalidSeat(seat) => write!(f, "no seat {} in the world", seat.index()),
            Self::ZeroLimit => f.write_str("an ability usage limit must be positive"),
            Self::LimitReached { ability, max } => {
                write!(f, "ability {ability} has been used {max} times")
            }
        }
    }
}

impl std::error::Error for UsageError {}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Instance {
    Incarnation(EntityRef),
    Entity(EntityId),
    EntityAndSeat(EntityId, SeatId),
    CardAndSeat(CardDefId, SeatId),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Key {
    ability: u32,
    instance: Instance,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Count {
    reset: UsageReset,
    epoch: u64,
    used: u16,
    origin: UsageAttempt,
}

/// 只在提交能力时写入。报价和合法性查询借用同一账本读取剩余额度。
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UsageTracker {
    counts: BTreeMap<Key, Count>,
}

impl UsageTracker {
    pub fn remaining(
        &self,
        world: &WorldState,
        limit: UsageLimit,
        attempt: UsageAttempt,
    ) -> Result<u16, UsageError> {
        let key = key(world, limit, attempt)?;
        Ok(limit
            .count
            .saturating_sub(self.used(key, limit.reset, attempt.clock)))
    }

    pub fn record(
        &mut self,
        world: &WorldState,
        limit: UsageLimit,
        attempt: UsageAttempt,
    ) -> Result<(), UsageError> {
        let key = key(world, limit, attempt)?;
        let used = self.used(key, limit.reset, attempt.clock);
        if used >= limit.count {
            return Err(UsageError::LimitReached {
                ability: attempt.ability,
                max: limit.count,
            });
        }
        self.counts.insert(
            key,
            Count {
                reset: limit.reset,
                epoch: epoch(limit.reset, attempt.clock),
                used: used + 1,
                origin: attempt,
            },
        );
        Ok(())
    }

    /// 由事件调度器在指定时点通知符合过滤器的计数重置。
    pub fn reset_matching_event(&mut self, mut matches: impl FnMut(UsageResetRequest) -> bool) {
        self.counts.retain(|_, count| {
            !matches!(count.reset, UsageReset::OnEvent(filter) if matches(UsageResetRequest { filter, origin: count.origin }))
        });
    }

    /// 清理已过期的计数，保留当前回合、当前轮及事件门控条目。
    pub fn discard_expired(&mut self, world: &WorldState, clock: UsageClock) {
        self.counts.retain(|key, count| {
            let live = match key.instance {
                Instance::Incarnation(reference) => world.resolve_entity(reference).is_some(),
                Instance::Entity(id) | Instance::EntityAndSeat(id, _) => world.entity(id).is_some(),
                Instance::CardAndSeat(_, _) => true,
            };
            live && count.epoch == epoch(count.reset, clock)
        });
    }

    fn used(&self, key: Key, reset: UsageReset, clock: UsageClock) -> u16 {
        let current = epoch(reset, clock);
        self.counts
            .get(&key)
            .filter(|count| count.reset == reset && count.epoch == current)
            .map_or(0, |count| count.used)
    }
}

fn key(world: &WorldState, limit: UsageLimit, attempt: UsageAttempt) -> Result<Key, UsageError> {
    if limit.count == 0 {
        return Err(UsageError::ZeroLimit);
    }
    if attempt.actor.index() >= world.seat_count() {
        return Err(UsageError::InvalidSeat(attempt.actor));
    }
    let entity = world
        .resolve_entity(attempt.source)
        .ok_or(UsageError::StaleSource(attempt.source))?;
    let instance = match limit.scope {
        UsageScope::PerIncarnation => Instance::Incarnation(attempt.source),
        UsageScope::PerEntity => Instance::Entity(attempt.source.entity),
        UsageScope::PerEntityPerPlayer => {
            Instance::EntityAndSeat(attempt.source.entity, attempt.actor)
        }
        UsageScope::PerCardDefPerPlayer => Instance::CardAndSeat(entity.definition, attempt.actor),
    };
    Ok(Key {
        ability: attempt.ability,
        instance,
    })
}

fn epoch(reset: UsageReset, clock: UsageClock) -> u64 {
    match reset {
        UsageReset::PerTurn => clock.turn,
        UsageReset::PerRound => clock.round,
        UsageReset::Never | UsageReset::OnEvent(_) => 0,
    }
}

#[cfg(test)]
mod tests {
    use crate::{EntityState, IncarnationChange, Location, ZoneSpec};

    use super::*;

    #[test]
    fn each_limit_scope_uses_its_own_identity_and_reset_boundary() {
        let mut world = WorldState::new(2).unwrap();
        let from = world.add_zone(ZoneSpec::default()).unwrap();
        let to = world.add_zone(ZoneSpec::default()).unwrap();
        let first = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: from,
                    slot: 0,
                },
            )
            .unwrap();
        let second = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: from,
                    slot: 1,
                },
            )
            .unwrap();
        let mut attempt = UsageAttempt {
            ability: 3,
            source: world.bind_entity(first).unwrap(),
            actor: SeatId::new(0).unwrap(),
            clock: UsageClock { turn: 5, round: 1 },
        };
        let mut tracker = UsageTracker::default();
        let incarnation = UsageLimit {
            scope: UsageScope::PerIncarnation,
            count: 1,
            reset: UsageReset::Never,
        };
        let entity = UsageLimit {
            scope: UsageScope::PerEntity,
            count: 2,
            reset: UsageReset::PerRound,
        };
        let definition = UsageLimit {
            scope: UsageScope::PerCardDefPerPlayer,
            count: 1,
            reset: UsageReset::PerTurn,
        };
        let physical_and_seat = UsageLimit {
            scope: UsageScope::PerEntityPerPlayer,
            count: 1,
            reset: UsageReset::PerTurn,
        };
        for limit in [incarnation, entity, definition, physical_and_seat] {
            tracker.record(&world, limit, attempt).unwrap();
        }

        world
            .move_entity(
                first,
                Location { zone: to, slot: 0 },
                IncarnationChange::Advance,
            )
            .unwrap();
        assert_eq!(
            tracker.remaining(&world, incarnation, attempt),
            Err(UsageError::StaleSource(attempt.source))
        );
        attempt.source = world.bind_entity(first).unwrap();
        assert_eq!(tracker.remaining(&world, incarnation, attempt), Ok(1));
        assert_eq!(tracker.remaining(&world, entity, attempt), Ok(1));
        assert_eq!(tracker.remaining(&world, physical_and_seat, attempt), Ok(0));
        assert_eq!(
            tracker.remaining(
                &world,
                physical_and_seat,
                UsageAttempt {
                    actor: SeatId::new(1).unwrap(),
                    ..attempt
                }
            ),
            Ok(1)
        );
        attempt.source = world.bind_entity(second).unwrap();
        assert_eq!(tracker.remaining(&world, physical_and_seat, attempt), Ok(1));
        assert_eq!(tracker.remaining(&world, entity, attempt), Ok(2));
        assert_eq!(tracker.remaining(&world, definition, attempt), Ok(0));
        let other_seat = UsageAttempt {
            actor: SeatId::new(1).unwrap(),
            ..attempt
        };
        assert_eq!(tracker.remaining(&world, definition, other_seat), Ok(1));
        attempt.clock.turn += 1;
        assert_eq!(tracker.remaining(&world, definition, attempt), Ok(1));
    }

    #[test]
    fn event_filters_reset_the_matching_ability_without_touching_other_counts() {
        let mut world = WorldState::new(2).unwrap();
        let zone = world.add_zone(ZoneSpec::default()).unwrap();
        let id = world
            .add_entity(EntityState::default(), Location { zone, slot: 0 })
            .unwrap();
        let attempt = UsageAttempt {
            ability: 4,
            source: world.bind_entity(id).unwrap(),
            actor: SeatId::default(),
            clock: UsageClock::default(),
        };
        let other = UsageAttempt {
            ability: 5,
            ..attempt
        };
        let limit = UsageLimit {
            scope: UsageScope::PerEntity,
            count: 1,
            reset: UsageReset::OnEvent(9),
        };
        let mut tracker = UsageTracker::default();
        tracker.record(&world, limit, attempt).unwrap();
        tracker.record(&world, limit, other).unwrap();
        assert_eq!(
            tracker.record(&world, limit, attempt),
            Err(UsageError::LimitReached { ability: 4, max: 1 })
        );
        tracker.reset_matching_event(|request| (request.origin.ability, request.filter) == (4, 9));
        assert_eq!(tracker.remaining(&world, limit, attempt), Ok(1));
        assert_eq!(tracker.remaining(&world, limit, other), Ok(0));
    }
}
