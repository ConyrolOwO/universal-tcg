//! Riftbound-specific adapter linking `tcg-riftbound` into `tcg-ai-bridge`.

pub mod adapter;
pub mod assets;
pub mod feat4;
pub mod mcts;
pub mod pack_store;
pub mod privileged;
pub mod synergy;
pub mod tactical_bot;

#[cfg(feature = "python")]
pub(crate) mod py_bindings;

#[cfg(test)]
mod raw_trace_tests;
#[cfg(test)]
mod tests;
