//! PyO3 + `rust-numpy` zero-copy Python bindings for `_tcg_ai_bridge`.

use std::{path::PathBuf, sync::Mutex, time::Instant};

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use tcg_riftbound::resources::PaymentVersion;

use crate::{
    common::{
        env_pool::PublicObsBatch,
        folding::FoldingConfig,
        schema::{
            BridgeAction, CAND_FEAT_DIM, CARD_STRUCT_DIM, CHOICE_META_DIM, DECK_TRACKER_FEAT_DIM,
            ENTITY_FEAT_DIM, FEAT_ABI_VERSION, GLOBAL_DIM, HISTORY_FEAT_DIM, MAX_CANDIDATES,
            MAX_DECK_TRACKER, MAX_ENTITIES, MAX_HISTORY, MAX_PRIV_TOKENS, NUM_ACTION_KINDS,
            NUM_REL_EDGE_TYPES, OPP_BELIEF_SLOTS, PRIV_FEAT_DIM,
        },
    },
    mcts::{
        ActionPrior, FpuMode, LeafEvaluation, MctsBatchSearch, MctsSearchOutput, RootSpec,
        SearchBudget, VoteMode, aggregate_cross_world_votes, mix_belief_with_floor,
    },
    riftbound::adapter::RiftboundEnvPoolCore,
};

type ActionWire = (String, PyObject);
type LeafBatch<'py> = (Bound<'py, PyDict>, Vec<(usize, usize)>);
type TacticalBatch<'py> = (
    Vec<ActionWire>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<bool>>,
);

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
    #[pyo3(signature = (pack_path, decks_dir, num_envs, enable_privileged=false, fold_forced_single=true, record_trace=false, fold_equivalent_runes=true, expose_mulligan=false, payment_version=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        pack_path: String,
        decks_dir: String,
        num_envs: usize,
        enable_privileged: bool,
        fold_forced_single: bool,
        record_trace: bool,
        fold_equivalent_runes: bool,
        expose_mulligan: bool,
        payment_version: u8,
    ) -> PyResult<Self> {
        let payment_version = match payment_version {
            0 => PaymentVersion::Legacy,
            1 => PaymentVersion::Overlap,
            2 => PaymentVersion::Auto,
            _ => {
                return Err(PyValueError::new_err(
                    "payment_version must be 0 (Legacy), 1 (Overlap) or 2 (Auto)",
                ));
            }
        };
        let folding = FoldingConfig {
            fold_forced_single,
            record_trace,
            fold_equivalent_runes,
            expose_mulligan,
            ..FoldingConfig::default()
        };
        let core = RiftboundEnvPoolCore::new_with_payment(
            &PathBuf::from(pack_path),
            &PathBuf::from(decks_dir),
            num_envs,
            enable_privileged,
            folding,
            payment_version,
        )
        .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            core: Mutex::new(core),
        })
    }

    #[getter]
    fn payment_version(&self) -> PyResult<u8> {
        Ok(self.lock_core()?.payment_version() as u8)
    }

    #[getter]
    fn num_envs(&self) -> PyResult<usize> {
        Ok(self.lock_core()?.slots.len())
    }

    #[getter]
    fn enable_privileged(&self) -> PyResult<bool> {
        Ok(self.lock_core()?.enable_privileged)
    }

    #[getter]
    fn expose_mulligan(&self) -> PyResult<bool> {
        Ok(self.lock_core()?.folding.expose_mulligan)
    }

    fn card_ids(&self) -> PyResult<Vec<String>> {
        Ok(self.lock_core()?.card_ids().to_vec())
    }

    fn card_struct_features<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let features = self.lock_core()?.card_struct_features().to_vec();
        let rows = features.len() / CARD_STRUCT_DIM;
        PyArray1::from_vec(py, features)
            .reshape([rows, CARD_STRUCT_DIM])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn feat_abi_version(&self) -> &'static str {
        FEAT_ABI_VERSION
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
    #[pyo3(signature = (matchups, *, first_seat=None))]
    fn reset(
        &self,
        py: Python<'_>,
        matchups: Vec<(usize, usize, u64)>,
        first_seat: Option<u8>,
    ) -> PyResult<()> {
        let first = first_seat
            .map(|seat| {
                (seat < 2)
                    .then(|| tcg_core::SeatId::new(seat))
                    .flatten()
                    .ok_or_else(|| PyValueError::new_err("first_seat must be 0 or 1"))
            })
            .transpose()?;
        py.allow_threads(|| {
            let mut guard = self
                .core
                .lock()
                .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
            guard.reset_all_with_first(&matchups, first)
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
        public_batch_to_pydict(py, batch)
    }

    /// Collect a subset of public frames in the requested order.
    fn observe_public_slots<'py>(
        &self,
        py: Python<'py>,
        slot_ids: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let batch = py
            .allow_threads(|| {
                self.core
                    .lock()
                    .map_err(|_| "EnvPool mutex poisoned".to_owned())?
                    .observe_public_slots(&slot_ids)
            })
            .map_err(PyValueError::new_err)?;
        public_batch_to_pydict(py, batch)
    }

    /// Start a public-only search without retaining a lock on the live pool.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (slot_ids, root_actions, root_priors, root_values, root_beliefs, budget_profile, seed, num_worlds=None, sims_per_world=None, deadline_ms=None, risk_lambda=None, vote_mode=None, c_scale=None, c_puct=None, *, fpu_mode=None, root_fpu_reduction=None, child_fpu_reduction=None, min_key_action_visits_per_world=None, key_action_coverage_width=None, root_puct=None, root_gumbel_scale=None))]
    fn init_mcts_search(
        &self,
        py: Python<'_>,
        slot_ids: Vec<usize>,
        root_actions: Vec<Vec<ActionWire>>,
        root_priors: Vec<Vec<f32>>,
        root_values: Vec<f32>,
        root_beliefs: Vec<Vec<f32>>,
        budget_profile: &str,
        seed: u64,
        num_worlds: Option<usize>,
        sims_per_world: Option<usize>,
        deadline_ms: Option<u64>,
        risk_lambda: Option<f32>,
        vote_mode: Option<&str>,
        c_scale: Option<f32>,
        c_puct: Option<f32>,
        fpu_mode: Option<&str>,
        root_fpu_reduction: Option<f32>,
        child_fpu_reduction: Option<f32>,
        min_key_action_visits_per_world: Option<u32>,
        key_action_coverage_width: Option<usize>,
        root_puct: Option<bool>,
        root_gumbel_scale: Option<f32>,
    ) -> PyResult<PyMctsBatchRunner> {
        let count = slot_ids.len();
        if [
            root_actions.len(),
            root_priors.len(),
            root_values.len(),
            root_beliefs.len(),
        ]
        .into_iter()
        .any(|length| length != count)
            || root_beliefs.iter().any(|row| row.len() != OPP_BELIEF_SLOTS)
        {
            return Err(PyValueError::new_err(
                "MCTS root tensors must match the slot count and Belief width",
            ));
        }
        let mut budget = match budget_profile {
            "ex-it-train" => SearchBudget::ex_it_train(),
            "neural-v3-fast" | "neural-v2-fast" => SearchBudget::fast(),
            "neural-v3-tournament" | "neural-v2-tournament" => SearchBudget::tournament(),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown search budget: {budget_profile}"
                )));
            }
        };
        budget.num_worlds = num_worlds.unwrap_or(budget.num_worlds);
        budget.sims_per_world = sims_per_world.unwrap_or(budget.sims_per_world);
        budget.deadline_ms = deadline_ms.unwrap_or(budget.deadline_ms);
        budget.risk_lambda = risk_lambda.unwrap_or(budget.risk_lambda);
        if let Some(mode) = vote_mode {
            budget.vote_mode = match mode {
                "improved" => VoteMode::ImprovedPolicy,
                "visits" => VoteMode::TotalVisits,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown vote mode: {mode} (expected 'improved' or 'visits')"
                    )));
                }
            };
        }
        budget.c_scale = c_scale.unwrap_or(budget.c_scale);
        budget.c_puct = c_puct.unwrap_or(budget.c_puct);
        if let Some(mode) = fpu_mode {
            budget.fpu_mode = match mode {
                "public_value" | "PublicValue" => FpuMode::PublicValue,
                "katago" | "KataGo" => FpuMode::KataGo,
                "parent_mean" | "ParentMean" => FpuMode::ParentMean,
                _ => {
                    return Err(PyValueError::new_err(
                        "fpu_mode must be 'public_value', 'katago', or 'parent_mean'",
                    ));
                }
            };
        }
        budget.root_fpu_reduction = root_fpu_reduction.unwrap_or(budget.root_fpu_reduction);
        budget.child_fpu_reduction = child_fpu_reduction.unwrap_or(budget.child_fpu_reduction);
        budget.min_key_action_visits_per_world =
            min_key_action_visits_per_world.unwrap_or(budget.min_key_action_visits_per_world);
        budget.key_action_coverage_width =
            key_action_coverage_width.unwrap_or(budget.key_action_coverage_width);
        budget.root_puct = root_puct.unwrap_or(budget.root_puct);
        budget.root_gumbel_scale = root_gumbel_scale.unwrap_or(budget.root_gumbel_scale);
        let actions = parse_action_priors(py, root_actions, root_priors)?;
        let search = py
            .allow_threads(|| {
                let started = Instant::now();
                let positions = self
                    .core
                    .lock()
                    .map_err(|_| "EnvPool mutex poisoned".to_owned())?
                    .search_positions(&slot_ids)?;
                let specs = positions
                    .into_iter()
                    .zip(actions)
                    .zip(root_values)
                    .zip(root_beliefs)
                    .map(|(((position, actions), value), belief)| RootSpec {
                        position,
                        actions,
                        belief,
                        value,
                    })
                    .collect();
                MctsBatchSearch::init_roots_at(specs, budget, seed, started)
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyMctsBatchRunner {
            search: Mutex::new(Some(search)),
        })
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
    fn step<'py>(&self, py: Python<'py>, actions: Vec<ActionWire>) -> PyResult<Bound<'py, PyDict>> {
        let parsed = actions
            .into_iter()
            .map(|action| parse_action(py, action))
            .collect::<PyResult<Vec<_>>>()?;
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

    /// Return a seat's observation and, only for the acting seat, its ballot.
    #[pyo3(signature = (slot_id, viewer_seat=None))]
    fn describe_public_slot(&self, slot_id: usize, viewer_seat: Option<usize>) -> PyResult<String> {
        self.lock_core()?
            .describe_public_slot_for(slot_id, viewer_seat)
            .map_err(PyValueError::new_err)
    }

    /// Check an action against the current projected ballot without applying it.
    fn validate_public_action(
        &self,
        py: Python<'_>,
        slot_id: usize,
        action: ActionWire,
    ) -> PyResult<()> {
        self.lock_core()?
            .validate_public_action(slot_id, &parse_action(py, action)?)
            .map_err(PyValueError::new_err)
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
    ) -> PyResult<Vec<ActionWire>> {
        let acts = py
            .allow_threads(|| {
                let mut guard = self
                    .core
                    .lock()
                    .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
                Ok::<_, String>(guard.select_tactical_actions(temperature, epsilon))
            })
            .map_err(PyRuntimeError::new_err)?;
        acts.into_iter()
            .map(|action| action_to_python(py, action))
            .collect()
    }

    /// Ask the frozen legacy V2 1-ply tactical baseline for actions across all active slots.
    #[pyo3(signature = (temperature=0.0, epsilon=0.0))]
    fn select_legacy_tactical_actions(
        &self,
        py: Python<'_>,
        temperature: f32,
        epsilon: f32,
    ) -> PyResult<Vec<ActionWire>> {
        let acts = py
            .allow_threads(|| {
                let mut guard = self
                    .core
                    .lock()
                    .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
                Ok::<_, String>(guard.select_legacy_tactical_actions(temperature, epsilon))
            })
            .map_err(PyRuntimeError::new_err)?;
        acts.into_iter()
            .map(|action| action_to_python(py, action))
            .collect()
    }

    /// Return the actions, the teacher distribution, and the epsilon exploration mask.
    #[pyo3(signature = (temperature=0.0, epsilon=0.0))]
    fn select_tactical_actions_with_policy<'py>(
        &self,
        py: Python<'py>,
        temperature: f32,
        epsilon: f32,
    ) -> PyResult<TacticalBatch<'py>> {
        let (actions, policy, explored) = py
            .allow_threads(|| {
                let mut core = self
                    .core
                    .lock()
                    .map_err(|_| "EnvPool mutex poisoned".to_owned())?;
                Ok::<_, String>(core.select_tactical_actions_with_policy(temperature, epsilon))
            })
            .map_err(PyRuntimeError::new_err)?;
        let batch = actions.len();
        let actions = actions
            .into_iter()
            .map(|action| action_to_python(py, action))
            .collect::<PyResult<_>>()?;
        let policy = PyArray1::from_vec(py, policy.into_flattened())
            .reshape([batch, MAX_CANDIDATES])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok((actions, policy, explored.into_pyarray(py)))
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

/// Python handle for one independent Rust wave-batched search.
#[pyclass(name = "MctsBatchRunner")]
pub struct PyMctsBatchRunner {
    search: Mutex<Option<MctsBatchSearch>>,
}

impl PyMctsBatchRunner {
    fn with_search<T>(
        &self,
        operation: impl FnOnce(&mut MctsBatchSearch) -> Result<T, String>,
    ) -> Result<T, String> {
        let mut guard = self
            .search
            .lock()
            .map_err(|_| "MCTS mutex poisoned".to_owned())?;
        operation(guard.as_mut().ok_or("MCTS search already finished")?)
    }
}

#[pymethods]
impl PyMctsBatchRunner {
    /// Advance all worlds one wave and return a single public tensor batch.
    fn observe_leaves<'py>(&self, py: Python<'py>) -> PyResult<LeafBatch<'py>> {
        let (batch, meta) = py
            .allow_threads(|| self.with_search(MctsBatchSearch::collect_pending_leaves))
            .map_err(PyRuntimeError::new_err)?;
        Ok((
            public_batch_to_pydict(py, batch)?,
            meta.into_iter()
                .map(|row| (row.slot_id, row.world_index))
                .collect(),
        ))
    }

    /// Query a macro beam prefix against the native leaf ballot.
    fn set_prefix_legality(
        &self,
        py: Python<'_>,
        row_id: usize,
        prefix: Vec<u16>,
    ) -> PyResult<(Vec<bool>, bool)> {
        py.allow_threads(|| {
            self.with_search(|search| search.leaf_set_prefix_legality(row_id, &prefix))
        })
        .map_err(PyValueError::new_err)
    }

    /// Supply public evaluations in the order returned by observe_leaves.
    fn apply_leaf_evaluations(
        &self,
        py: Python<'_>,
        leaf_actions: Vec<Vec<ActionWire>>,
        leaf_priors: Vec<Vec<f32>>,
        leaf_values: Vec<f32>,
    ) -> PyResult<bool> {
        if leaf_actions.len() != leaf_values.len() {
            return Err(PyValueError::new_err(
                "leaf value count must match the action rows",
            ));
        }
        let evaluated = parse_action_priors(py, leaf_actions, leaf_priors)?
            .into_iter()
            .zip(leaf_values)
            .map(|(actions, value)| LeafEvaluation { actions, value })
            .collect();
        py.allow_threads(|| self.with_search(|search| search.apply_leaf_evaluations(evaluated)))
            .map_err(PyRuntimeError::new_err)
    }

    fn is_done(&self, py: Python<'_>) -> PyResult<bool> {
        py.allow_threads(|| self.with_search(|search| Ok(search.is_done())))
            .map_err(PyRuntimeError::new_err)
    }

    /// Consume the search and aggregate the completed simulations for each root.
    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let search = py
            .allow_threads(|| {
                let search = self
                    .search
                    .lock()
                    .map_err(|_| "MCTS mutex poisoned")?
                    .take()
                    .ok_or("MCTS search already finished")?;
                Ok::<_, &str>(search.finish())
            })
            .map_err(PyRuntimeError::new_err)?;
        search
            .into_iter()
            .map(|output| search_output_to_python(py, output))
            .collect()
    }
}

fn parse_action(py: Python<'_>, (kind, payload): ActionWire) -> PyResult<BridgeAction> {
    Ok(match kind.as_str() {
        "option" => BridgeAction::Option(payload.extract(py)?),
        "set" => BridgeAction::Set(payload.extract(py)?),
        "ordered" => BridgeAction::Ordered(payload.extract(py)?),
        "allocate" => BridgeAction::Allocate(payload.extract(py)?),
        "amount" => BridgeAction::Amount(payload.extract(py)?),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown action kind: {other}"
            )));
        }
    })
}

fn parse_action_priors(
    py: Python<'_>,
    actions: Vec<Vec<ActionWire>>,
    priors: Vec<Vec<f32>>,
) -> PyResult<Vec<Vec<ActionPrior>>> {
    if actions.len() != priors.len() {
        return Err(PyValueError::new_err("action and prior row counts differ"));
    }
    actions
        .into_iter()
        .zip(priors)
        .map(|(actions, priors)| {
            if actions.len() != priors.len() {
                return Err(PyValueError::new_err("each action must have one prior"));
            }
            actions
                .into_iter()
                .zip(priors)
                .map(|(action, logit)| {
                    Ok(ActionPrior {
                        action: parse_action(py, action)?,
                        logit,
                    })
                })
                .collect()
        })
        .collect()
}

fn action_to_python(py: Python<'_>, action: BridgeAction) -> PyResult<ActionWire> {
    let (kind, payload) = match action {
        BridgeAction::Option(v) => ("option", v.into_pyobject(py)?.into_any().unbind()),
        BridgeAction::Set(v) => ("set", v.into_pyobject(py)?.into_any().unbind()),
        BridgeAction::Ordered(v) => ("ordered", v.into_pyobject(py)?.into_any().unbind()),
        BridgeAction::Allocate(v) => ("allocate", v.into_pyobject(py)?.into_any().unbind()),
        BridgeAction::Amount(v) => ("amount", v.into_pyobject(py)?.into_any().unbind()),
    };
    Ok((kind.to_owned(), payload))
}

fn search_output_to_python(
    py: Python<'_>,
    output: MctsSearchOutput,
) -> PyResult<Bound<'_, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("slot_id", output.slot_id)?;
    dict.set_item("best_action", action_to_python(py, output.best_action)?)?;
    let policy = output
        .improved_policy
        .into_iter()
        .map(|(action, prob)| Ok((action_to_python(py, action)?, prob)))
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("improved_policy", policy)?;
    dict.set_item("search_winrate", output.search_winrate)?;
    dict.set_item(
        "winrate_std_across_worlds",
        output.winrate_std_across_worlds,
    )?;
    dict.set_item("simulations_completed", output.simulations_completed)?;
    dict.set_item("worlds_sampled", output.worlds_sampled)?;
    dict.set_item("elapsed_ms", output.elapsed_ms)?;
    dict.set_item("diagnostics", output.diagnostics)?;
    let candidates = output
        .top_candidates
        .into_iter()
        .map(|candidate| {
            let dict = PyDict::new(py);
            dict.set_item("candidate_index", candidate.candidate_index)?;
            dict.set_item("action", action_to_python(py, candidate.action)?)?;
            dict.set_item("prior_prob", candidate.prior_prob)?;
            dict.set_item("visit_share", candidate.visit_share)?;
            dict.set_item("q_mean", candidate.q_mean)?;
            dict.set_item("q_std", candidate.q_std)?;
            dict.set_item("risk_adjusted_score", candidate.risk_adjusted_score)?;
            dict.set_item("raw_prior_rank", candidate.raw_prior_rank)?;
            dict.set_item("protected_root_admitted", candidate.protected_root_admitted)?;
            dict.set_item("worlds_visited", candidate.worlds_visited)?;
            dict.set_item("world_coverage", candidate.world_coverage)?;
            let variation = candidate
                .principal_variation
                .into_iter()
                .map(|action| action_to_python(py, action))
                .collect::<PyResult<Vec<_>>>()?;
            dict.set_item("principal_variation", variation)?;
            Ok(dict)
        })
        .collect::<PyResult<Vec<_>>>()?;
    dict.set_item("top_candidates", candidates)?;
    Ok(dict)
}

fn public_batch_to_pydict<'py>(
    py: Python<'py>,
    batch: PublicObsBatch,
) -> PyResult<Bound<'py, PyDict>> {
    let b = batch.batch_size;
    let dict = PyDict::new(py);
    dict.set_item("feat_abi_version", FEAT_ABI_VERSION)?;

    dict.set_item(
        "global_feat",
        PyArray1::from_vec(py, batch.global_feat)
            .reshape([b, GLOBAL_DIM])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )?;
    dict.set_item(
        "choice_meta_feat",
        PyArray1::from_vec(py, batch.choice_meta_feat)
            .reshape([b, CHOICE_META_DIM])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
    )?;
    dict.set_item(
        "prompt_source_card_id",
        batch.prompt_source_card_id.into_pyarray(py),
    )?;
    dict.set_item(
        "prompt_source_ptr",
        batch.prompt_source_ptr.into_pyarray(py),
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
        "history_action_kind",
        PyArray1::from_vec(py, batch.history_action_kind)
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
        "cand_action_kind",
        PyArray1::from_vec(py, batch.cand_action_kind)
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
    let alloc_allow_unused: Vec<bool> = batch.choice_meta.iter().map(|m| m.allow_unused).collect();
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

/// Expose MCTS risk-averse voting helper directly to Python inference/search tests.
#[pyfunction]
#[pyo3(signature = (prior_logits, per_world_q, per_world_visits, risk_lambda=0.15, world_weights=None))]
fn mcts_aggregate_votes<'py>(
    py: Python<'py>,
    prior_logits: Vec<f32>,
    per_world_q: Vec<Vec<f32>>,
    per_world_visits: Vec<Vec<u32>>,
    risk_lambda: f32,
    world_weights: Option<Vec<f32>>,
) -> PyResult<Bound<'py, PyDict>> {
    let width = prior_logits.len();
    if width == 0
        || per_world_q.len() != per_world_visits.len()
        || per_world_q.iter().any(|row| row.len() != width)
        || per_world_visits.iter().any(|row| row.len() != width)
        || !risk_lambda.is_finite()
        || risk_lambda < 0.0
    {
        return Err(PyValueError::new_err(
            "invalid root dimensions or risk penalty",
        ));
    }
    let mut budget = SearchBudget::fast();
    budget.risk_lambda = risk_lambda;
    let res = py
        .allow_threads(|| {
            aggregate_cross_world_votes(
                &prior_logits,
                &per_world_q,
                &per_world_visits,
                &budget,
                world_weights.as_deref(),
            )
        })
        .map_err(PyValueError::new_err)?;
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

mod feat4;

pub fn register_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    feat4::register(m)?;
    m.add("FEAT_ABI_VERSION", FEAT_ABI_VERSION)?;
    m.add("NUM_REL_EDGE_TYPES", NUM_REL_EDGE_TYPES)?;
    for (name, value) in [
        ("GLOBAL_DIM", GLOBAL_DIM),
        ("CHOICE_META_DIM", CHOICE_META_DIM),
        ("ENTITY_FEAT_DIM", ENTITY_FEAT_DIM),
        ("CAND_FEAT_DIM", CAND_FEAT_DIM),
        ("HISTORY_FEAT_DIM", HISTORY_FEAT_DIM),
        ("CARD_STRUCT_DIM", CARD_STRUCT_DIM),
        ("NUM_ACTION_KINDS", NUM_ACTION_KINDS),
        ("MAX_ENTITIES", MAX_ENTITIES),
        ("MAX_HISTORY", MAX_HISTORY),
        ("MAX_DECK_TRACKER", MAX_DECK_TRACKER),
        ("OPP_BELIEF_SLOTS", OPP_BELIEF_SLOTS),
        ("DECK_TRACKER_FEAT_DIM", DECK_TRACKER_FEAT_DIM),
        ("MAX_CANDIDATES", MAX_CANDIDATES),
        ("MAX_PRIV_TOKENS", MAX_PRIV_TOKENS),
        ("PRIV_FEAT_DIM", PRIV_FEAT_DIM),
    ] {
        m.add(name, value)?;
    }
    m.add_class::<PyRiftboundEnvPool>()?;
    m.add_class::<PyMctsBatchRunner>()?;
    m.add_function(wrap_pyfunction!(mcts_aggregate_votes, m)?)?;
    m.add_function(wrap_pyfunction!(mcts_mix_belief, m)?)?;
    Ok(())
}
