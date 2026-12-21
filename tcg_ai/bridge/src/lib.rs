//! High-throughput Rust simulation and tensor encoding bridge.

pub mod common;
pub mod games;

// Public Rust entry points, including the RiftAtlas replay adapter.
pub use common::analysis;
pub use games::riftbound::{self, mcts, synergy, tactical_bot};

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
#[pymodule]
fn _tcg_ai_bridge(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("BRIDGE_GIT_SHA", env!("BRIDGE_GIT_SHA"))?;
    m.add(
        "BRIDGE_CAPABILITIES",
        env!("BRIDGE_CAPABILITIES").split(',').collect::<Vec<_>>(),
    )?;
    riftbound::py_bindings::register_module(m)
}
