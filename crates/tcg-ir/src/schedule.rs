//! Ordered delivery of typed trigger invocations emitted by resolution frames.

use std::collections::VecDeque;

use crate::vm::{
    DeclarationRef, Origin, TriggerDuration, TriggerRequest, TriggerSchedule, VmValue,
};

/// Body and inputs to pass to a new VM resolution after the caller places the trigger.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadyTrigger {
    pub origin: Origin,
    pub body_slot: u32,
    pub captures: Vec<VmValue>,
}

#[derive(Clone)]
struct DelayedTrigger {
    event: DeclarationRef,
    duration: TriggerDuration,
    invocation: ReadyTrigger,
}

/// Ready invocations are delivered FIFO. Delayed registrations are examined in order.
#[derive(Clone, Default)]
pub struct TriggerQueue {
    ready: VecDeque<ReadyTrigger>,
    delayed: Vec<DelayedTrigger>,
}

impl TriggerQueue {
    pub fn register(&mut self, request: TriggerRequest) {
        let invocation = ReadyTrigger {
            origin: request.origin,
            body_slot: request.body_slot,
            captures: request.captures,
        };
        match request.schedule {
            TriggerSchedule::Reflexive => self.ready.push_back(invocation),
            TriggerSchedule::Delayed { event, duration } => {
                self.delayed.push(DelayedTrigger {
                    event,
                    duration,
                    invocation,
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

    /// Scan a committed event and return how many invocations became ready.
    ///
    /// An expiration declaration is tested before its registration's trigger
    /// declaration. The expiry event is therefore outside the active duration.
    /// A matcher error leaves registrations and ready invocations untouched.
    pub fn observe<E: ?Sized, Error>(
        &mut self,
        event: &E,
        mut matches: impl FnMut(DeclarationRef, Origin, &E) -> Result<bool, Error>,
    ) -> Result<usize, Error> {
        let mut decisions = Vec::with_capacity(self.delayed.len());
        for trigger in &self.delayed {
            let origin = trigger.invocation.origin;
            let decision = if let TriggerDuration::UntilEvent(expiry) = trigger.duration
                && matches(expiry, origin, event)?
            {
                Decision::Expire
            } else if matches(trigger.event, origin, event)? {
                if trigger.duration == TriggerDuration::NextOccurrence {
                    Decision::ReadyOnce
                } else {
                    Decision::ReadyAndKeep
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
            match decisions.next().expect("one decision per registration") {
                Decision::Expire => false,
                Decision::ReadyOnce => {
                    ready.push_back(ReadyTrigger {
                        origin: trigger.invocation.origin,
                        body_slot: trigger.invocation.body_slot,
                        captures: std::mem::take(&mut trigger.invocation.captures),
                    });
                    false
                }
                Decision::ReadyAndKeep => {
                    ready.push_back(trigger.invocation.clone());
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
    ReadyAndKeep,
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
}
