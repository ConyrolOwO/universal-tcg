//! Native rules for the archived two-seat Pokémon TCG reproduction.

#![forbid(unsafe_code)]

mod pool;
mod setup;

pub use pool::{DeckError, PoolError, ReproductionPool};
pub use setup::{
    FirstMain, RandomAction, RandomSource, Setup, SetupAnswer, SetupChoice, SetupChoiceKind,
    SetupError, SetupEvent, SetupObservation, SetupProgress, SetupRandom, ZoneKind, Zones,
};
