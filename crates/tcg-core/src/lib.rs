//! 游戏无关的对局状态与运行时标识。

#![forbid(unsafe_code)]

mod identity;

pub use identity::{EntityId, EntityRef, Incarnation, SeatId, SeatMask, ZoneId};
pub use tcg_pack::CardDefId;
