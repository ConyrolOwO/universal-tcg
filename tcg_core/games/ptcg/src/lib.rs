//! Native rules for two-seat Pokémon TCG matches, including the archived reproduction.

#![forbid(unsafe_code)]

mod combat;
mod duel;
mod pool;
mod printed;
mod setup;
pub use duel::equipment::FieldStats;

pub use duel::{
    Duel, DuelAction, DuelAnswer, DuelChoice, DuelError, DuelEvent, DuelObservation, DuelProgress,
    DuelResult, DuelWindow, WinReason,
};
pub use pool::{DeckError, PoolError, ReproductionPool};
pub use setup::{
    FirstMain, RandomAction, RandomSource, Setup, SetupAnswer, SetupChoice, SetupChoiceKind,
    SetupError, SetupEvent, SetupObservation, SetupProgress, SetupRandom, ZoneKind, Zones,
};
