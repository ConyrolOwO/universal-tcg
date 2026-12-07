//! PyO3 + `rust-numpy` zero-copy Python bindings for `_tcg_ai_bridge`.

use std::{path::PathBuf, sync::Mutex};

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};

use crate::{
    common::{
        folding::FoldingConfig,
        schema::{
            BridgeAction, CAND_FEAT_DIM, DECK_TRACKER_FEAT_DIM, ENTITY_FEAT_DIM, GLOBAL_DIM,
            HISTORY_FEAT_DIM, MAX_CANDIDATES, MAX_DECK_TRACKER, MAX_ENTITIES, MAX_HISTORY,
            MAX_PRIV_TOKENS, OPP_BELIEF_SLOTS, PRIV_FEAT_DIM,
        },
    },
    mcts::{SearchBudget, aggregate_cross_world_votes, mix_belief_with_floor},
    riftbound::adapter::RiftboundEnvPoolCore,
};

/// Python-facing Rayon parallel Riftbound environment pool (`Send + Sync` via outer `Mutex`).
#[pyclass(name = "RiftboundEnvPool")]
pub struct PyRiftboundEnvPool {
    core: Mutex<RiftboundEnvPoolCore>,
}

impl PyRiftboundEnvPool {
    fn lock_core(&self) -> PyResult<std::sync::MutexGuard<'_, RiftboundEnvPoolCore>> {
        self.core
            .lock()
            .map_err(|_| PyRuntimeError::new_err("EnvPool mutex poisoned"))
    }
}

#[pymethods]
impl PyRiftboundEnvPool {
    #[new]
    #[pyo3(signature = (pack_path, decks_dir, num_envs, enable_privileged=false, fold_forced_single=true, record_trace=false))]
    fn new(
        pack_path: String,
        decks_dir: String,
        num_envs: usize,
        enable_privileged: bool,
        fold_forced_single: bool,
        record_trace: bool,
    ) -> PyResult<Self> {
        let folding = FoldingConfig {
            fold_forced_single,
            record_trace,
            ..FoldingConfig::default()
        };
        let core = RiftboundEnvPoolCore::new(
            &PathBuf::from(pack_path),
            &PathBuf::from(decks_dir),
            num_envs,
            enable_privileged,
            folding,
        )
        .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            core: Mutex::new(core),
        })
    }

    #[getter]
    fn num_envs(&self) -> PyResult<usize> {
        Ok(self.lock_core()?.slots.len())
    }

    #[getter]
    fn enable_privileged(&self) -> PyResult<bool> {
        Ok(self.lock_core()?.enable_privileged)
    }

    fn card_ids(&self) -> PyResult<Vec<String>> {
        Ok(self.lock_core()?.card_ids().to_vec())
    }

    fn deck_ids(&self) -> PyResult<Vec<String>> {
        Ok(self.lock_core()?.deck_ids())
    }

    fn persona_names(&self) -> PyResult<Vec<String>> {
        Ok(self.lock_core()?.persona_names())
    }

    fn load_personas_yaml(&self, yaml_text: &str) -> PyResult<Vec<String>> {
        self.lock_core()?
            .load_personas_yaml(yaml_text)
            .map_err(PyValueError::new_err)
    }

    fn set_slot_personas(&self, assignments: Vec<(usize, usize)>) -> PyResult<()> {
        self.lock_core()?
            .set_slot_personas(&assignments)
            .map_err(PyValueError::new_err)
    }

    /// Reset all slots in parallel (releases Python GIL during Rayon execution).
    fn reset(&self, py: Python<'_>, matchups: Vec<(usize, usize, u64)>) -> PyResult<()> {
        py.allow_threads(|| {
            let mut guard = self
                .core
                .lock()
                .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
            guard.reset_all(&matchups)
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// Reset only specified slots `(slot_id, deck_a, deck_b, seed, p0, p1)` in parallel.
    fn reset_slots(
        &self,
        py: Python<'_>,
        updates: Vec<(usize, usize, usize, u64, usize, usize)>,
    ) -> PyResult<()> {
        py.allow_threads(|| {
            let mut guard = self
                .core
                .lock()
                .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
            guard.reset_slots(&updates)
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// Return a dict of contiguous NumPy arrays for strictly public observations.
    fn observe_public<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let batch = py
            .allow_threads(|| {
                let guard = self
                    .core
                    .lock()
                    .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
                Ok::<_, String>(guard.observe_public_batch())
            })
            .map_err(PyRuntimeError::new_err)?;
        let b = batch.batch_size;
        let dict = PyDict::new(py);

        dict.set_item(
            "global_feat",
            PyArray2::from_vec2(
                py,
                &batch
                    .global_feat
                    .chunks(GLOBAL_DIM)
                    .map(|c| c.to_vec())
                    .collect::<Vec<_>>(),
            )
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "entity_card_id",
            PyArray1::from_vec(py, batch.entity_card_id)
                .reshape([b, MAX_ENTITIES])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "entity_num_feat",
            PyArray1::from_vec(py, batch.entity_num_feat)
                .reshape([b, MAX_ENTITIES, ENTITY_FEAT_DIM])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "entity_mask",
            PyArray1::from_vec(py, batch.entity_mask)
                .reshape([b, MAX_ENTITIES])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "rel_edge_type",
            PyArray1::from_vec(py, batch.rel_edge_type)
                .reshape([b, MAX_ENTITIES, MAX_ENTITIES])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "history_card_id",
            PyArray1::from_vec(py, batch.history_card_id)
                .reshape([b, MAX_HISTORY])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "history_feat",
            PyArray1::from_vec(py, batch.history_feat)
                .reshape([b, MAX_HISTORY, HISTORY_FEAT_DIM])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "history_mask",
            PyArray1::from_vec(py, batch.history_mask)
                .reshape([b, MAX_HISTORY])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "deck_tracker_card_id",
            PyArray1::from_vec(py, batch.deck_tracker_card_id)
                .reshape([b, MAX_DECK_TRACKER])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "deck_tracker_feat",
            PyArray1::from_vec(py, batch.deck_tracker_feat)
                .reshape([b, MAX_DECK_TRACKER, DECK_TRACKER_FEAT_DIM])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "deck_tracker_mask",
            PyArray1::from_vec(py, batch.deck_tracker_mask)
                .reshape([b, MAX_DECK_TRACKER])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "cand_card_id",
            PyArray1::from_vec(py, batch.cand_card_id)
                .reshape([b, MAX_CANDIDATES])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "cand_feat",
            PyArray1::from_vec(py, batch.cand_feat)
                .reshape([b, MAX_CANDIDATES, CAND_FEAT_DIM])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "cand_src_ptr",
            PyArray1::from_vec(py, batch.cand_src_ptr)
                .reshape([b, MAX_CANDIDATES])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "cand_dst_ptr",
            PyArray1::from_vec(py, batch.cand_dst_ptr)
                .reshape([b, MAX_CANDIDATES])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "cand_mask",
            PyArray1::from_vec(py, batch.cand_mask)
                .reshape([b, MAX_CANDIDATES])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;

        let schema_kind: Vec<u8> = batch.choice_meta.iter().map(|m| m.schema_kind).collect();
        let min_items: Vec<u16> = batch.choice_meta.iter().map(|m| m.min_items).collect();
        let max_items: Vec<u16> = batch.choice_meta.iter().map(|m| m.max_items).collect();
        let budget: Vec<i32> = batch.choice_meta.iter().map(|m| m.budget).collect();
        let alloc_min_each: Vec<i32> = batch.choice_meta.iter().map(|m| m.min_each).collect();
        let alloc_max_each: Vec<i32> = batch.choice_meta.iter().map(|m| m.max_each).collect();
        let alloc_allow_unused: Vec<bool> =
            batch.choice_meta.iter().map(|m| m.allow_unused).collect();
        let cand_count: Vec<u16> = batch
            .choice_meta
            .iter()
            .map(|m| m.candidate_count)
            .collect();
        let acting_seat: Vec<u8> = batch.choice_meta.iter().map(|m| m.acting_seat).collect();
        let done: Vec<bool> = batch.choice_meta.iter().map(|m| m.done).collect();
        let winner_code: Vec<i8> = batch.choice_meta.iter().map(|m| m.winner_code).collect();

        dict.set_item("choice_schema_kind", schema_kind.into_pyarray(py))?;
        dict.set_item("choice_min_items", min_items.into_pyarray(py))?;
        dict.set_item("choice_max_items", max_items.into_pyarray(py))?;
        dict.set_item("choice_budget", budget.into_pyarray(py))?;
        dict.set_item("choice_alloc_min_each", alloc_min_each.into_pyarray(py))?;
        dict.set_item("choice_alloc_max_each", alloc_max_each.into_pyarray(py))?;
        dict.set_item(
            "choice_alloc_allow_unused",
            alloc_allow_unused.into_pyarray(py),
        )?;
        dict.set_item("choice_candidate_count", cand_count.into_pyarray(py))?;
        dict.set_item("acting_seat", acting_seat.into_pyarray(py))?;
        dict.set_item("done", done.into_pyarray(py))?;
        dict.set_item("winner_code", winner_code.into_pyarray(py))?;
        Ok(dict)
    }

    /// Return training-only privileged tensors (raises `RuntimeError` if disabled).
    fn observe_privileged<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let batch = py
            .allow_threads(|| {
                let guard = self
                    .core
                    .lock()
                    .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
                guard.observe_privileged_batch()
            })
            .map_err(PyRuntimeError::new_err)?;
        let b = batch.batch_size;
        let dict = PyDict::new(py);
        dict.set_item(
            "priv_card_id",
            PyArray1::from_vec(py, batch.priv_card_id)
                .reshape([b, MAX_PRIV_TOKENS])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        let priv_feat: Bound<'py, PyArray3<f32>> = PyArray1::from_vec(py, batch.priv_feat)
            .reshape([b, MAX_PRIV_TOKENS, PRIV_FEAT_DIM])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        dict.set_item("priv_feat", priv_feat)?;
        dict.set_item(
            "priv_mask",
            PyArray1::from_vec(py, batch.priv_mask)
                .reshape([b, MAX_PRIV_TOKENS])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        dict.set_item(
            "belief_target",
            PyArray1::from_vec(py, batch.belief_target)
                .reshape([b, OPP_BELIEF_SLOTS])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
        )?;
        Ok(dict)
    }

    /// Step all slots in parallel. Each element of `actions` is a `(kind_str, payload)` tuple:
    /// - `("option", idx)`
    /// - `("set", [i0, i1, ...])`
    /// - `("ordered", [i0, i1, ...])`
    /// - `("allocate", [(idx, amt), ...])`
    /// - `("amount", val)`
    fn step<'py>(
        &self,
        py: Python<'py>,
        actions: Vec<(String, PyObject)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut parsed = Vec::with_capacity(actions.len());
        for (kind, payload) in actions {
            let act = match kind.as_str() {
                "option" => BridgeAction::Option(payload.extract::<u16>(py)?),
                "set" => BridgeAction::Set(payload.extract::<Vec<u16>>(py)?),
                "ordered" => BridgeAction::Ordered(payload.extract::<Vec<u16>>(py)?),
                "allocate" => BridgeAction::Allocate(payload.extract::<Vec<(u16, i32)>>(py)?),
                "amount" => BridgeAction::Amount(payload.extract::<u32>(py)?),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown action kind: {other}"
                    )));
                }
            };
            parsed.push(act);
        }
        let statuses = py
            .allow_threads(|| {
                let mut guard = self
                    .core
                    .lock()
                    .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
                guard.step_all(&parsed)
            })
            .map_err(PyRuntimeError::new_err)?;

        let dict = PyDict::new(py);
        dict.set_item(
            "done",
            statuses
                .iter()
                .map(|s| s.done)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        dict.set_item(
            "reward_seat_0",
            statuses
                .iter()
                .map(|s| s.reward_seat_0)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        dict.set_item(
            "reward_seat_1",
            statuses
                .iter()
                .map(|s| s.reward_seat_1)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        dict.set_item(
            "folded_steps",
            statuses
                .iter()
                .map(|s| s.folded_steps)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        dict.set_item(
            "total_decisions",
            statuses
                .iter()
                .map(|s| s.total_decisions)
                .collect::<Vec<_>>()
                .into_pyarray(py),
        )?;
        dict.set_item(
            "errors",
            statuses.iter().map(|s| s.error.clone()).collect::<Vec<_>>(),
        )?;
        Ok(dict)
    }

    /// Return the native next-candidate mask and stop flag for the current request.
    fn set_prefix_legality(
        &self,
        py: Python<'_>,
        slot_id: usize,
        prefix: Vec<u16>,
    ) -> PyResult<(Vec<bool>, bool)> {
        py.allow_threads(|| {
            self.core
                .lock()
                .map_err(|_| "EnvPool mutex poisoned".to_owned())?
                .set_prefix_legality(slot_id, &prefix)
        })
        .map_err(PyValueError::new_err)
    }

    /// Ask the universal Rust Stage 1 tactical engine for actions across all active slots.
    #[pyo3(signature = (temperature=0.0, epsilon=0.0))]
    fn select_tactical_actions(
        &self,
        py: Python<'_>,
        temperature: f32,
        epsilon: f32,
    ) -> PyResult<Vec<(String, PyObject)>> {
        let acts = py
            .allow_threads(|| {
                let mut guard = self
                    .core
                    .lock()
                    .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
                Ok::<_, String>(guard.select_tactical_actions(temperature, epsilon))
            })
            .map_err(PyRuntimeError::new_err)?;
        let mut out = Vec::with_capacity(acts.len());
        for act in acts {
            let pair = match act {
                BridgeAction::Option(v) => (
                    "option".to_owned(),
                    v.into_pyobject(py)?.into_any().unbind(),
                ),
                BridgeAction::Set(v) => {
                    ("set".to_owned(), v.into_pyobject(py)?.into_any().unbind())
                }
                BridgeAction::Ordered(v) => (
                    "ordered".to_owned(),
                    v.into_pyobject(py)?.into_any().unbind(),
                ),
                BridgeAction::Allocate(v) => (
                    "allocate".to_owned(),
                    v.into_pyobject(py)?.into_any().unbind(),
                ),
                BridgeAction::Amount(v) => (
                    "amount".to_owned(),
                    v.into_pyobject(py)?.into_any().unbind(),
                ),
            };
            out.push(pair);
        }
        Ok(out)
    }

    /// Export serialized JSON trace for slot `slot_id` (requires `record_trace=True`).
    fn export_trace_json(&self, slot_id: usize) -> PyResult<String> {
        let guard = self.lock_core()?;
        let slot = guard
            .slots
            .get(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id out of range"))?;
        serde_json::to_string(&slot.trace).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

/// Expose MCTS risk-averse voting helper directly to Python inference/search tests.
#[pyfunction]
#[pyo3(signature = (prior_logits, per_world_q, per_world_visits, risk_lambda=0.15))]
fn mcts_aggregate_votes<'py>(
    py: Python<'py>,
    prior_logits: Vec<f32>,
    per_world_q: Vec<Vec<f32>>,
    per_world_visits: Vec<Vec<u32>>,
    risk_lambda: f32,
) -> PyResult<Bound<'py, PyDict>> {
    let mut budget = SearchBudget::fast();
    budget.risk_lambda = risk_lambda;
    let res = aggregate_cross_world_votes(&prior_logits, &per_world_q, &per_world_visits, &budget);
    let dict = PyDict::new(py);
    dict.set_item("best_action", res.best_action)?;
    dict.set_item("improved_policy", res.improved_policy.into_pyarray(py))?;
    dict.set_item("q_means", res.q_means.into_pyarray(py))?;
    dict.set_item("q_stds", res.q_stds.into_pyarray(py))?;
    dict.set_item("risk_scores", res.risk_scores.into_pyarray(py))?;
    Ok(dict)
}

#[pyfunction]
#[pyo3(signature = (belief_probs, uniform_floor=0.25))]
fn mcts_mix_belief(belief_probs: Vec<f32>, uniform_floor: f32) -> Vec<f32> {
    mix_belief_with_floor(&belief_probs, uniform_floor)
}

pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyRiftboundEnvPool>()?;
    m.add_function(wrap_pyfunction!(mcts_aggregate_votes, m)?)?;
    m.add_function(wrap_pyfunction!(mcts_mix_belief, m)?)?;
    Ok(())
}
