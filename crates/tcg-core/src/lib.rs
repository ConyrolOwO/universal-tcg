//! 游戏无关的对局状态与运行时标识。

#![forbid(unsafe_code)]

pub mod deck_validator;
pub mod derived;
pub mod events;
mod identity;
pub mod play;
pub mod usage;
mod world;

pub use identity::{EntityId, EntityRef, Incarnation, SeatId, SeatMask, ZoneId};
pub use tcg_pack::CardDefId;
pub use world::{
    ENTITY_CAPACITY, EntityState, IncarnationChange, KeywordBitset, Location, Savepoint,
    WorldError, WorldState, ZONE_CAPACITY, ZoneSpec,
};
