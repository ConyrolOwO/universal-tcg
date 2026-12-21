//! Independent feat4 belief interface. A deck hypothesis is always explicit.
use crate::common::features::{
    OppDecklistVisibility,
    belief::{BeliefSample, BeliefSpec, BeliefStage},
};
use numpy::IntoPyArray;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use tcg_core::random::Xoshiro256PlusPlus;

/// Two-stage reference model for a candidate deck. Inventory excludes public
/// positions. Slots and card_ids set the row and column order for residuals.
#[pyclass(name = "Feat4Belief", frozen)]
pub(super) struct PyBelief(pub(super) BeliefSpec, pub(super) Option<Vec<u16>>);

fn pack_sample(py: Python<'_>, sample: BeliefSample) -> PyResult<Bound<'_, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("concealed", sample.concealed.into_pyarray(py))?;
    result.set_item("hand", sample.hand.into_pyarray(py))?;
    result.set_item("deck", sample.deck.into_pyarray(py))?;
    result.set_item("log_p_con", sample.log_p_con)?;
    result.set_item("log_p_hand", sample.log_p_hand)?;
    result.set_item("log_p_joint", sample.log_p_joint)?;
    Ok(result)
}

#[pymethods]
impl PyBelief {
    #[new]
    #[pyo3(signature=(inventory, eligible, hand_size, *, known_to_viewer=true, public_totals=None))]
    fn new(
        inventory: Vec<(u32, u16)>,
        eligible: Vec<Vec<u32>>,
        hand_size: usize,
        known_to_viewer: bool,
        public_totals: Option<Vec<u16>>,
    ) -> PyResult<Self> {
        let visibility = if known_to_viewer {
            OppDecklistVisibility::KnownToViewer
        } else {
            OppDecklistVisibility::UnknownToViewer
        };
        let spec =
            BeliefSpec::new(inventory, eligible, hand_size).map_err(PyValueError::new_err)?;
        if let Some(totals) = &public_totals
            && (!known_to_viewer
                || totals.len() != spec.card_ids().len()
                || spec
                    .inventory()
                    .iter()
                    .zip(totals)
                    .any(|((_, rem), total)| rem > total))
        {
            return Err(PyValueError::new_err("invalid public deck multiplicities"));
        }
        Ok(Self(spec.with_visibility(visibility), public_totals))
    }

    /// Original main-deck counts aligned to card_ids. Never exported for a closed list.
    #[getter]
    fn public_totals(&self) -> Option<Vec<u16>> {
        self.1.clone()
    }

    #[getter]
    fn card_ids(&self) -> Vec<u32> {
        self.0.card_ids().to_vec()
    }

    #[getter]
    fn inventory(&self) -> Vec<(u32, u16)> {
        self.0.inventory()
    }

    #[getter]
    fn eligible(&self) -> Vec<Vec<u32>> {
        self.0.eligible()
    }

    #[getter]
    fn hand_size(&self) -> usize {
        self.0.hand_size()
    }

    /// Legal columns, log prior and normalized logits for one prefix.
    #[pyo3(signature=(concealed, hand, residual=None))]
    fn step<'py>(
        &self,
        py: Python<'py>,
        concealed: Vec<u32>,
        hand: Vec<u32>,
        residual: Option<Vec<f64>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let step = self
            .0
            .step(&concealed, &hand, residual.as_deref())
            .map_err(PyValueError::new_err)?;
        let result = PyDict::new(py);
        let name = match step.stage {
            BeliefStage::Concealed => "concealed",
            BeliefStage::Hand => "hand",
            BeliefStage::Complete => "complete",
        };
        result.set_item("stage", name)?;
        result.set_item("mask", step.mask.into_pyarray(py))?;
        result.set_item("log_prior", step.log_prior.into_pyarray(py))?;
        result.set_item("log_prob", step.log_prob.into_pyarray(py))?;
        Ok(result)
    }

    /// Teacher-forced log probabilities. Rows cover concealed slots then hand.
    #[pyo3(signature=(concealed, hand, residuals=None))]
    fn score<'py>(
        &self,
        py: Python<'py>,
        concealed: Vec<u32>,
        hand: Vec<u32>,
        residuals: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let score = self
            .0
            .score(&concealed, &hand, residuals.as_deref())
            .map_err(PyValueError::new_err)?;
        let result = PyDict::new(py);
        result.set_item("log_p_con", score.log_p_con)?;
        result.set_item("log_p_hand", score.log_p_hand)?;
        result.set_item("log_p_joint", score.log_p_joint)?;
        Ok(result)
    }

    /// Complete an external AR prediction, shuffling only unknown deck slots.
    #[pyo3(signature=(concealed, hand, seed, residuals=None))]
    fn complete<'py>(
        &self,
        py: Python<'py>,
        concealed: Vec<u32>,
        hand: Vec<u32>,
        seed: u64,
        residuals: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sample = self
            .0
            .complete(
                &concealed,
                &hand,
                &mut Xoshiro256PlusPlus::from_seed(seed),
                residuals.as_deref(),
            )
            .map_err(PyValueError::new_err)?;
        pack_sample(py, sample)
    }

    /// Draw a world from fixed residual rows or the reference law. Deck
    /// contains only the shuffled unknown positions, never a second hand draw.
    #[pyo3(signature=(seed, residuals=None))]
    fn sample<'py>(
        &self,
        py: Python<'py>,
        seed: u64,
        residuals: Option<Vec<Vec<f64>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let sample = self
            .0
            .sample(
                &mut Xoshiro256PlusPlus::from_seed(seed),
                residuals.as_deref(),
            )
            .map_err(PyValueError::new_err)?;
        pack_sample(py, sample)
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBelief>()
}
