//! Riftbound projection and request-local action grammar.
mod codec;
mod history;
pub use history::{HistoryView, PublicHistory};
mod world;
pub use codec::{CandidateClass, RequestCodec, Symbol, classify};
pub use world::opening::{OpeningCodec, encode_opening};
pub use world::{Decklist, PublicEvent, encode_request};
#[cfg(test)]
mod tests;

#[cfg(test)]
mod fixtures;
