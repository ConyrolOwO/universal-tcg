//! 游戏无关的对局状态与运行时标识。

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod choice;
pub mod concealed;
pub mod deck_validator;
pub mod derived;
pub mod events;
mod identity;
pub mod observation;
pub mod play;
pub mod random;
pub mod turn_order;
pub mod usage;
mod world;

pub use identity::{EntityId, EntityRef, Incarnation, SeatId, SeatMask, ZoneId};
pub use tcg_pack::CardDefId;
pub use world::{
    ENTITY_CAPACITY, EntityState, HiddenCard, HiddenZone, IncarnationChange, KeywordBitset,
    Location, SamplingError, Savepoint, SnapshotError, SnapshotIdentity, WorldError, WorldState,
    ZONE_CAPACITY, ZoneRedirect, ZoneSpec, assign_hidden, determinize, mix_belief_with_floor,
};
