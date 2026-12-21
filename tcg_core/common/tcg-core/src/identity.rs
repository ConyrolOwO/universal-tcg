/// 对局内的稠密实体下标。
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct EntityId(pub u16);

/// 区域数组中的下标。
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct ZoneId(pub u8);

/// 实体跨越对象身份边界时递增的版本。
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct Incarnation(pub u32);

/// 同时绑定实体下标和对象版本的引用。
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EntityRef {
    pub entity: EntityId,
    pub incarnation: Incarnation,
}

/// 对局席位。不超过八个，统一以零为起点。
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct SeatId(u8);

impl SeatId {
    pub const MAX_SEATS: u8 = 8;

    pub const fn new(index: u8) -> Option<Self> {
        if index < Self::MAX_SEATS {
            Some(Self(index))
        } else {
            None
        }
    }

    pub const fn index(self) -> u8 {
        self.0
    }
}

/// 单字节的席位集合。
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct SeatMask(u8);

impl SeatMask {
    pub const EMPTY: Self = Self(0);

    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn one(seat: SeatId) -> Self {
        Self(1 << seat.index())
    }

    pub const fn contains(self, seat: SeatId) -> bool {
        self.0 & Self::one(seat).0 != 0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn without(self, seat: SeatId) -> Self {
        Self(self.0 & !Self::one(seat).0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seat_masks_hold_eight_distinct_seats_in_one_byte() {
        assert_eq!(size_of::<SeatMask>(), 1);
        assert_eq!(SeatId::new(8), None);
        let first = SeatId::new(0).unwrap();
        let last = SeatId::new(7).unwrap();
        let mask = SeatMask::one(first).union(SeatMask::one(last));
        assert_eq!(mask.bits(), 129);
        assert!(mask.contains(first));
        assert!(!mask.without(first).contains(first));
        assert!(mask.without(first).contains(last));
    }
}
