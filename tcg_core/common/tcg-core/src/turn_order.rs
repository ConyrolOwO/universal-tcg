//! Seats for ordinary turns and explicitly queued extra turns.

use std::{collections::VecDeque, fmt};

use crate::SeatId;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TurnOrderError {
    InvalidSeatCount(u8),
    SeatUnavailable(SeatId),
}

impl fmt::Display for TurnOrderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSeatCount(count) => write!(formatter, "invalid turn seat count {count}"),
            Self::SeatUnavailable(seat) => write!(formatter, "turn seat {seat:?} is unavailable"),
        }
    }
}

impl std::error::Error for TurnOrderError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TurnStart {
    pub seat: SeatId,
    pub is_extra: bool,
}

/// Normal turns advance through seat indices. Extra turns defer the normal sequence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TurnOrder {
    seat_count: u8,
    active: SeatId,
    next_normal: SeatId,
    pending: VecDeque<SeatId>,
}

impl TurnOrder {
    pub fn new(
        seat_count: u8,
        active: SeatId,
        next_normal: SeatId,
    ) -> Result<Self, TurnOrderError> {
        if !(1..=SeatId::MAX_SEATS).contains(&seat_count) {
            return Err(TurnOrderError::InvalidSeatCount(seat_count));
        }
        for seat in [active, next_normal] {
            if seat.index() >= seat_count {
                return Err(TurnOrderError::SeatUnavailable(seat));
            }
        }
        Ok(Self {
            seat_count,
            active,
            next_normal,
            pending: VecDeque::new(),
        })
    }

    pub fn active(&self) -> SeatId {
        self.active
    }

    pub fn next_normal(&self) -> SeatId {
        self.next_normal
    }

    pub fn pending_extra_turns(&self) -> impl ExactSizeIterator<Item = SeatId> + '_ {
        self.pending.iter().copied()
    }

    /// Put a turn directly after the current turn, ahead of previously queued turns.
    pub fn queue_extra_turn(&mut self, seat: SeatId) -> Result<(), TurnOrderError> {
        if seat.index() >= self.seat_count {
            return Err(TurnOrderError::SeatUnavailable(seat));
        }
        self.pending.push_front(seat);
        Ok(())
    }

    /// Select the next turn once the host has finished the current turn.
    pub fn advance(&mut self) -> TurnStart {
        let (seat, is_extra) = match self.pending.pop_front() {
            Some(seat) => (seat, true),
            None => {
                let seat = self.next_normal;
                self.next_normal = SeatId::new((seat.index() + 1) % self.seat_count)
                    .expect("validated seat count");
                (seat, false)
            }
        };
        self.active = seat;
        TurnStart { seat, is_extra }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newest_extra_turn_precedes_older_ones_and_normal_order_resumes() {
        let [first, second, third] = [0, 1, 2].map(|seat| SeatId::new(seat).unwrap());
        let mut order = TurnOrder::new(3, first, second).unwrap();
        order.queue_extra_turn(second).unwrap();
        order.queue_extra_turn(first).unwrap();
        assert_eq!(order.active(), first);
        assert!(order.pending_extra_turns().eq([first, second]));
        assert_eq!(
            order.advance(),
            TurnStart {
                seat: first,
                is_extra: true
            }
        );
        order.queue_extra_turn(third).unwrap();
        assert_eq!(order.next_normal(), second);
        assert_eq!(
            [
                order.advance(),
                order.advance(),
                order.advance(),
                order.advance()
            ],
            [
                (third, true),
                (second, true),
                (second, false),
                (third, false)
            ]
            .map(|(seat, is_extra)| TurnStart { seat, is_extra })
        );
        assert_eq!(order.active(), third);
        assert_eq!(order.next_normal(), first);
    }

    #[test]
    fn unavailable_seats_do_not_enter_the_schedule() {
        let [first, second] = [0, 1].map(|seat| SeatId::new(seat).unwrap());
        assert_eq!(
            TurnOrder::new(0, first, second),
            Err(TurnOrderError::InvalidSeatCount(0))
        );
        assert_eq!(
            TurnOrder::new(1, first, second),
            Err(TurnOrderError::SeatUnavailable(second))
        );
        let mut order = TurnOrder::new(1, first, first).unwrap();
        assert_eq!(
            order.queue_extra_turn(second),
            Err(TurnOrderError::SeatUnavailable(second))
        );
        assert_eq!(order.pending_extra_turns().len(), 0);
        assert!(!order.advance().is_extra);
    }
}
