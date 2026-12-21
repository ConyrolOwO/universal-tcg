//! Independent feat4 exports; the public feat3 names retain their original meaning.
use pyo3::prelude::*;
mod belief;
mod env;
mod l1;
mod search;

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "FEAT4_ABI_VERSION",
        crate::common::features::FEAT_ABI_VERSION,
    )?;
    belief::register(m)?;
    env::register(m)?;
    l1::register(m)?;
    search::register(m)
}
