//! Ordered delivery of typed trigger invocations emitted by resolution frames.

use std::{collections::VecDeque, num::NonZeroU16};

use tcg_core::{EntityRef, WorldState, ZoneId};

use crate::vm::{
    DeclarationRef, Origin, TriggerDuration, TriggerRequest, TriggerSchedule, VmValue,
};

/// Body and inputs to pass to a new VM resolution after the caller places the trigger.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadyTrigger {
    pub origin: Origin,
    pub body_slot: u32,
    pub captures: Vec<VmValue>,
    pub optional: bool,
    /// Resource symbol and amount quoted when the player accepts the trigger.
    pub optional_fee: Option<(u32, u32)>,
}

/// A move across the parent play's resolution boundary, after it commits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceExit {
    pub previous: EntityRef,
    pub current: EntityRef,
    pub destination: ZoneId,
}

#[derive(Clone)]
struct ExitTrigger {
    zone_kind: u32,
    invocation: ReadyTrigger,
}

#[derive(Clone)]
struct DelayedTrigger {
    event: DeclarationRef,
    duration: TriggerDuration,
    invocation: ReadyTrigger,
    capture_subject: bool,
}

/// Ready invocations are delivered FIFO. Delayed registrations are examined in order.
#[derive(Clone, Default)]
pub struct TriggerQueue {
    ready: VecDeque<ReadyTrigger>,
    delayed: Vec<DelayedTrigger>,
    waiting_for_exit: Vec<ExitTrigger>,
}

impl TriggerQueue {
    pub fn register(&mut self, request: TriggerRequest) {
        let invocation = ReadyTrigger {
            origin: request.origin,
            body_slot: request.body_slot,
            captures: request.captures,
            optional: false,
            optional_fee: None,
        };
        match request.schedule {
            TriggerSchedule::Reflexive => self.ready.push_back(invocation),
            TriggerSchedule::ReflexiveAfterSourceExit {
                zone_kind,
                optional,
                optional_fee,
            } => {
                if invocation.origin.chain_item.is_some() {
                    self.waiting_for_exit.push(ExitTrigger {
                        zone_kind,
                        invocation: ReadyTrigger {
                            optional,
                            optional_fee,
                            ..invocation
                        },
                    });
                }
            }
            TriggerSchedule::Delayed { event, duration }
            | TriggerSchedule::DelayedWithSubject { event, duration } => {
                self.delayed.push(DelayedTrigger {
                    event,
                    duration,
                    invocation,
                    capture_subject: matches!(
                        request.schedule,
                        TriggerSchedule::DelayedWithSubject { .. }
                    ),
                });
            }
        }
    }

    pub fn ready_len(&self) -> usize {
        self.ready.len()
    }

    pub fn delayed_len(&self) -> usize {
        self.delayed.len()
    }

    pub fn pop_ready(&mut self) -> Option<ReadyTrigger> {
        self.ready.pop_front()
    }

    /// Finish the parent before capturing its additional post-resolution events.
    /// Preserve an optional invocation even if the source took a different exit.
    /// Its body still sees the original, now stale source in that case.
    pub fn finish_source_play(
        &mut self,
        world: &WorldState,
        origin: Origin,
        exit: Option<SourceExit>,
    ) -> usize {
        let bound = exit.filter(|exit| {
            exit.previous == origin.source
                && exit.current != exit.previous
                && world.same_object(exit.current, exit.previous)
                && world
                    .locate(exit.current.entity)
                    .is_some_and(|location| location.zone == exit.destination)
        });
        let ready = &mut self.ready;
        let before = ready.len();
        self.waiting_for_exit.retain_mut(|trigger| {
            if trigger.invocation.origin != origin {
                return true;
            }
            let source = bound
                .filter(|exit| {
                    world
                        .zone(exit.destination)
                        .is_some_and(|zone| u32::from(zone.kind) == trigger.zone_kind)
                })
                .map_or(origin.source, |exit| exit.current);
            ready.push_back(ReadyTrigger {
                origin: Origin { source, ..origin },
                body_slot: trigger.invocation.body_slot,
                captures: std::mem::take(&mut trigger.invocation.captures),
                optional: trigger.invocation.optional,
                optional_fee: trigger.invocation.optional_fee,
            });
            false
        });
        ready.len() - before
    }

    pub fn cancel_source_play(&mut self, origin: Origin) -> usize {
        let before = self.waiting_for_exit.len();
        self.waiting_for_exit
            .retain(|trigger| trigger.invocation.origin != origin);
        before - self.waiting_for_exit.len()
    }

    /// Scan a committed event and return how many invocations became ready.
    ///
    /// An expiration declaration is tested before its registration's trigger
    /// declaration. The expiry event is therefore outside the active duration.
    /// A matcher error leaves registrations and ready invocations untouched.
    pub fn observe<E: ?Sized, Error>(
        &mut self,
        event: &E,
        matches: impl FnMut(DeclarationRef, Origin, &E) -> Result<bool, Error>,
    ) -> Result<usize, Error> {
        self.observe_with_subject(event, None, matches)
    }

    /// Attach the committed event subject to each invocation that requested it.
    pub fn observe_with_subject<E: ?Sized, Error>(
        &mut self,
        event: &E,
        subject: Option<EntityRef>,
        mut matches: impl FnMut(DeclarationRef, Origin, &E) -> Result<bool, Error>,
    ) -> Result<usize, Error> {
        self.observe_with_captures(event, subject, |filter, invocation, event| {
            matches(filter, invocation.origin, event)
        })
    }

    /// Supply the registration's original captures while matching either its event
    /// or its expiry. A committed event subject is appended only as the invocation
    /// becomes ready, so the matcher can distinguish it from registered bindings.
    pub fn observe_with_captures<E: ?Sized, Error>(
        &mut self,
        event: &E,
        subject: Option<EntityRef>,
        mut matches: impl FnMut(DeclarationRef, &ReadyTrigger, &E) -> Result<bool, Error>,
    ) -> Result<usize, Error> {
        let mut decisions = Vec::with_capacity(self.delayed.len());
        for trigger in &self.delayed {
            let expires = match trigger.duration {
                TriggerDuration::UntilEvent(expiry)
                | TriggerDuration::NextOccurrences {
                    expires: expiry, ..
                } => Some(expiry),
                _ => None,
            };
            let decision = if let Some(expiry) = expires
                && matches(expiry, &trigger.invocation, event)?
            {
                Decision::Expire
            } else if (!trigger.capture_subject || subject.is_some())
                && matches(trigger.event, &trigger.invocation, event)?
            {
                match trigger.duration {
                    TriggerDuration::NextOccurrence => Decision::ReadyOnce,
                    TriggerDuration::NextOccurrences { remaining, expires } => {
                        if let Some(remaining) = NonZeroU16::new(remaining.get() - 1) {
                            Decision::ReadyAndKeep(TriggerDuration::NextOccurrences {
                                remaining,
                                expires,
                            })
                        } else {
                            Decision::ReadyOnce
                        }
                    }
                    duration => Decision::ReadyAndKeep(duration),
                }
            } else {
                Decision::Keep
            };
            decisions.push(decision);
        }

        let ready = &mut self.ready;
        let previous = ready.len();
        let mut decisions = decisions.into_iter();
        self.delayed.retain_mut(|trigger| {
            let deliver = |mut invocation: ReadyTrigger, ready: &mut VecDeque<ReadyTrigger>| {
                if trigger.capture_subject
                    && let Some(subject) = subject
                {
                    invocation.captures.push(VmValue::Entity(subject));
                }
                ready.push_back(invocation);
            };
            match decisions.next().expect("one decision per registration") {
                Decision::Expire => false,
                Decision::ReadyOnce => {
                    deliver(
                        ReadyTrigger {
                            origin: trigger.invocation.origin,
                            body_slot: trigger.invocation.body_slot,
                            captures: std::mem::take(&mut trigger.invocation.captures),
                            optional: trigger.invocation.optional,
                            optional_fee: trigger.invocation.optional_fee,
                        },
                        ready,
                    );
                    false
                }
                Decision::ReadyAndKeep(duration) => {
                    deliver(trigger.invocation.clone(), ready);
                    trigger.duration = duration;
                    true
                }
                Decision::Keep => true,
            }
        });
        Ok(ready.len() - previous)
    }

    /// Remove turn-limited registrations after the end-turn event is observed.
    /// Invocations already made ready retain their positions in the queue.
    pub fn end_turn(&mut self) -> usize {
        let previous = self.delayed.len();
        self.delayed
            .retain(|trigger| trigger.duration != TriggerDuration::UntilEndOfTurn);
        previous - self.delayed.len()
    }
}

enum Decision {
    Keep,
    Expire,
    ReadyOnce,
    ReadyAndKeep(TriggerDuration),
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use tcg_core::{EntityId, EntityRef, Incarnation, SeatId};

    use super::*;

    fn reference(node: u32) -> DeclarationRef {
        DeclarationRef { slot: 0, node }
    }

    fn request(body_slot: u32, schedule: TriggerSchedule) -> TriggerRequest {
        TriggerRequest {
            origin: Origin {
                actor: SeatId::default(),
                source: EntityRef {
                    entity: EntityId(9),
                    incarnation: Incarnation(2),
                },
                chain_item: Some(7),
            },
            body_slot,
            captures: vec![VmValue::Int(body_slot as i32), VmValue::Bool(true)],
            schedule,
        }
    }

    fn matcher(filter: DeclarationRef, origin: Origin, event: &[u32]) -> Result<bool, Infallible> {
        assert_eq!(origin.source.entity, EntityId(9));
        assert_eq!(origin.source.incarnation, Incarnation(2));
        assert_eq!(origin.chain_item, Some(7));
        Ok(event.contains(&filter.node))
    }

    #[test]
    fn exit_bound_trigger_uses_only_the_exact_committed_incarnation_and_parent() {
        use tcg_core::{EntityState, IncarnationChange, Location, ZoneSpec};

        let mut world = WorldState::new(2).unwrap();
        let chain = world.add_zone(ZoneSpec::default()).unwrap();
        let expected = world
            .add_zone(ZoneSpec {
                kind: 2,
                ..ZoneSpec::default()
            })
            .unwrap();
        let other = world
            .add_zone(ZoneSpec {
                kind: 3,
                ..ZoneSpec::default()
            })
            .unwrap();
        let deferred = TriggerSchedule::ReflexiveAfterSourceExit {
            zone_kind: 2,
            optional: true,
            optional_fee: Some((4, 1)),
        };
        let mut queue = TriggerQueue::default();
        let mut invocation = request(20, deferred);
        let entity = world
            .add_entity(
                EntityState::default(),
                Location {
                    zone: chain,
                    slot: 0,
                },
            )
            .unwrap();
        invocation.origin.source = world.bind_entity(entity).unwrap();
        let parent = invocation.origin;
        queue.register(invocation.clone());
        assert!(queue.pop_ready().is_none());
        assert_eq!(
            queue.finish_source_play(
                &world,
                Origin {
                    chain_item: Some(40),
                    ..parent
                },
                None
            ),
            0
        );

        world
            .move_entity(
                entity,
                Location {
                    zone: expected,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        let current = world.bind_entity(entity).unwrap();
        let exit = SourceExit {
            previous: parent.source,
            current,
            destination: expected,
        };
        assert_eq!(queue.finish_source_play(&world, parent, Some(exit)), 1);
        let ready = queue.pop_ready().unwrap();
        assert_eq!(ready.origin.source, current);
        assert!(ready.optional);
        assert_eq!(ready.optional_fee, Some((4, 1)));
        assert_eq!(queue.finish_source_play(&world, parent, Some(exit)), 0);

        queue.register(invocation.clone());
        world
            .move_entity(
                entity,
                Location {
                    zone: other,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        world
            .move_entity(
                entity,
                Location {
                    zone: expected,
                    slot: 0,
                },
                IncarnationChange::Advance,
            )
            .unwrap();
        assert_eq!(queue.finish_source_play(&world, parent, Some(exit)), 1);
        assert_eq!(queue.pop_ready().unwrap().origin.source, parent.source);
        assert!(world.resolve_entity(parent.source).is_none());

        queue.register(invocation);
        assert_eq!(queue.cancel_source_play(parent), 1);
        assert_eq!(queue.finish_source_play(&world, parent, Some(exit)), 0);
    }

    #[test]
    fn nested_reflexive_registrations_join_the_ready_fifo() {
        let mut queue = TriggerQueue::default();
        queue.register(request(21, TriggerSchedule::Reflexive));
        queue.register(request(22, TriggerSchedule::Reflexive));
        assert_eq!(queue.ready_len(), 2);
        assert_eq!(queue.delayed_len(), 0);
        let first = queue.pop_ready().unwrap();
        assert_eq!(first.body_slot, 21);
        assert_eq!(first.origin.source.incarnation, Incarnation(2));
        assert_eq!(first.captures, [VmValue::Int(21), VmValue::Bool(true)]);

        queue.register(request(23, TriggerSchedule::Reflexive));
        assert_eq!(queue.pop_ready().unwrap().body_slot, 22);
        assert_eq!(queue.pop_ready().unwrap().body_slot, 23);
        assert!(queue.pop_ready().is_none());
    }

    #[test]
    fn delayed_delivery_preserves_registration_order_and_excludes_expiry_events() {
        let mut queue = TriggerQueue::default();
        queue.register(request(11, TriggerSchedule::Reflexive));
        for (body_slot, duration) in [
            (12, TriggerDuration::NextOccurrence),
            (13, TriggerDuration::UntilEndOfTurn),
            (14, TriggerDuration::UntilEvent(reference(2))),
            (15, TriggerDuration::UntilEvent(reference(1))),
        ] {
            queue.register(request(
                body_slot,
                TriggerSchedule::Delayed {
                    event: reference(1),
                    duration,
                },
            ));
        }
        assert_eq!(queue.observe(&[9][..], matcher), Ok(0));
        assert_eq!(queue.delayed_len(), 4);
        assert_eq!(queue.observe(&[1][..], matcher), Ok(3));
        assert_eq!(queue.delayed_len(), 2);
        assert_eq!(queue.observe(&[1, 2][..], matcher), Ok(1));
        assert_eq!(queue.delayed_len(), 1);
        assert_eq!(queue.ready_len(), 5);
        assert_eq!(queue.end_turn(), 1);
        assert_eq!(queue.delayed_len(), 0);
        assert_eq!(queue.observe(&[1][..], matcher), Ok(0));

        let ready = std::iter::from_fn(|| queue.pop_ready()).collect::<Vec<_>>();
        assert_eq!(
            ready.iter().map(|item| item.body_slot).collect::<Vec<_>>(),
            [11, 12, 13, 14, 13]
        );
        assert_eq!(ready[3].captures, [VmValue::Int(14), VmValue::Bool(true)]);
    }

    #[test]
    fn matcher_receives_frozen_captures_before_appending_subject() {
        let watched = EntityRef {
            entity: EntityId(5),
            incarnation: Incarnation(1),
        };
        let returned = EntityRef {
            incarnation: Incarnation(2),
            ..watched
        };
        let mut queue = TriggerQueue::default();
        for candidate in [watched, returned] {
            let mut request = request(
                4,
                TriggerSchedule::DelayedWithSubject {
                    event: reference(1),
                    duration: TriggerDuration::UntilEvent(reference(2)),
                },
            );
            request.captures = vec![VmValue::Entity(candidate)];
            queue.register(request);
        }
        let count = queue.observe_with_captures(
            &returned,
            Some(returned),
            |reference, trigger, subject| {
                assert_eq!(trigger.captures.len(), 1);
                let is_subject = trigger.captures == [VmValue::Entity(*subject)];
                Ok::<_, Infallible>(reference.node == 1 && is_subject)
            },
        );
        assert_eq!(count, Ok(1));
        let ready = queue.pop_ready().unwrap();
        assert_eq!(
            ready.captures,
            [VmValue::Entity(returned), VmValue::Entity(returned)]
        );
    }

    #[test]
    fn a_matcher_error_does_not_consume_an_earlier_matching_registration() {
        let mut queue = TriggerQueue::default();
        queue.register(request(10, TriggerSchedule::Reflexive));
        for body_slot in 1..=2 {
            queue.register(request(
                body_slot,
                TriggerSchedule::Delayed {
                    event: reference(body_slot),
                    duration: TriggerDuration::NextOccurrence,
                },
            ));
        }

        let failed = queue.observe(&[1, 2][..], |declaration, _, _| {
            if declaration.node == 2 {
                Err("test failure")
            } else {
                Ok(true)
            }
        });
        assert_eq!(failed, Err("test failure"));
        assert_eq!((queue.ready_len(), queue.delayed_len()), (1, 2));
        assert_eq!(queue.observe(&[1, 2][..], matcher), Ok(2));
        assert_eq!(queue.delayed_len(), 0);
        assert_eq!(queue.pop_ready().unwrap().body_slot, 10);
        assert_eq!(queue.pop_ready().unwrap().body_slot, 1);
        assert_eq!(queue.pop_ready().unwrap().body_slot, 2);
    }

    #[test]
    fn counted_registrations_expire_and_spend_only_matching_occurrences() {
        let mut queue = TriggerQueue::default();
        for (body, remaining, expires) in [(1, 2, 8), (2, 3, 9)] {
            queue.register(request(
                body,
                TriggerSchedule::Delayed {
                    event: reference(1),
                    duration: TriggerDuration::NextOccurrences {
                        remaining: NonZeroU16::new(remaining).unwrap(),
                        expires: reference(expires),
                    },
                },
            ));
        }
        assert_eq!(queue.observe(&[3][..], matcher), Ok(0));
        assert_eq!(queue.observe(&[1][..], matcher), Ok(2));
        assert_eq!(queue.observe(&[1, 9][..], matcher), Ok(1));
        assert_eq!(queue.delayed_len(), 0);
        assert_eq!(queue.observe(&[1][..], matcher), Ok(0));
        let ready = std::iter::from_fn(|| queue.pop_ready()).collect::<Vec<_>>();
        assert_eq!(
            ready.iter().map(|item| item.body_slot).collect::<Vec<_>>(),
            [1, 2, 1]
        );
        assert_eq!(ready.first(), ready.last());
    }

    #[test]
    fn matching_event_subjects_are_appended_to_independent_invocations() {
        let mut queue = TriggerQueue::default();
        queue.register(request(
            1,
            TriggerSchedule::DelayedWithSubject {
                event: reference(4),
                duration: TriggerDuration::UntilEvent(reference(9)),
            },
        ));
        let first = EntityRef {
            entity: EntityId(11),
            incarnation: Incarnation(1),
        };
        let second = EntityRef {
            entity: EntityId(11),
            incarnation: Incarnation(2),
        };
        assert_eq!(queue.observe(&[4][..], matcher), Ok(0));
        assert_eq!(
            queue.observe_with_subject(&[4][..], Some(first), matcher),
            Ok(1)
        );
        assert_eq!(
            queue.observe_with_subject(&[4][..], Some(second), matcher),
            Ok(1)
        );
        assert_eq!(
            queue.observe_with_subject(&[4, 9][..], Some(first), matcher),
            Ok(0)
        );
        assert_eq!(queue.delayed_len(), 0);
        for subject in [first, second] {
            assert_eq!(
                queue.pop_ready().unwrap().captures,
                [
                    VmValue::Int(1),
                    VmValue::Bool(true),
                    VmValue::Entity(subject)
                ]
            );
        }
        assert!(queue.pop_ready().is_none());
    }
}
