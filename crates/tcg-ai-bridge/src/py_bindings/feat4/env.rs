//! NumPy owns each Rust Vec after transfer. Frame rows carry exact lengths,
//! offsets and the visibility policy; no card list is fetched by Python.
use crate::{
    common::schema::{BridgeAction, CARD_STRUCT_DIM},
    riftbound::{
        feat4::{
            Symbol,
            env::{
                EnvPool, FoldedStepOutput, PackedPaths, ResilientStepOutput, RestrictedForks,
                SearchRoot, WirePath, from_wire, to_wire,
            },
        },
        pack_store::LoadedDeck,
    },
    v4::{
        OppDecklistVisibility, UniversalWorldIr,
        pack::{NumericBuffer, PackedWorldBatch},
    },
};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::{
    path::Path,
    sync::{Mutex, MutexGuard},
};
use tcg_riftbound::resources::PaymentVersion;

fn invalid(msg: impl ToString) -> PyErr {
    PyValueError::new_err(msg.to_string())
}

pub(super) fn pack_worlds<'py>(
    py: Python<'py>,
    worlds: &[&UniversalWorldIr],
) -> PyResult<Bound<'py, PyDict>> {
    let batch = PackedWorldBatch::pack(worlds).map_err(invalid)?;
    let out = PyDict::new(py);
    out.set_item("abi", batch.abi)?;
    for (name, columns, values) in batch.into_buffers() {
        let n = columns.len();
        match values {
            NumericBuffer::I64(v) => {
                let rows = v.len() / n;
                out.set_item(name, PyArray1::from_vec(py, v).reshape([rows, n])?)?;
            }
            NumericBuffer::U64(v) => {
                let rows = v.len() / n;
                out.set_item(name, PyArray1::from_vec(py, v).reshape([rows, n])?)?;
            }
            NumericBuffer::U16(v) => out.set_item(name, PyArray1::from_vec(py, v))?,
        }
    }
    Ok(out)
}

pub(super) fn pack_paths<'py>(
    py: Python<'py>,
    paths: &[Vec<Symbol>],
) -> PyResult<Bound<'py, PyDict>> {
    let batch = PackedPaths::pack(paths);
    let out = PyDict::new(py);
    let n = batch.symbols.len();
    out.set_item(
        "symbols",
        PyArray1::from_vec(py, batch.symbols.into_flattened()).reshape([n, 4])?,
    )?;
    out.set_item("offsets", PyArray1::from_vec(py, batch.offsets))?;
    Ok(out)
}

fn native(kind: &str, values: &[u32]) -> PyResult<BridgeAction> {
    let index = |n: u32| u16::try_from(n).map_err(invalid);
    Ok(match (kind, values) {
        ("option", [n]) => BridgeAction::Option(index(*n)?),
        ("amount", [v]) => BridgeAction::Amount(*v),
        ("set", v) => BridgeAction::Set(v.iter().copied().map(index).collect::<PyResult<_>>()?),
        ("ordered", v) => {
            BridgeAction::Ordered(v.iter().copied().map(index).collect::<PyResult<_>>()?)
        }
        ("allocate", v) if v.len().is_multiple_of(2) => BridgeAction::Allocate(
            v.as_chunks::<2>()
                .0
                .iter()
                .map(|pair| Ok((index(pair[0])?, i32::try_from(pair[1]).map_err(invalid)?)))
                .collect::<PyResult<_>>()?,
        ),
        _ => {
            return Err(invalid(
                "expected option, amount, set, ordered, or flat allocate pairs",
            ));
        }
    })
}

/// A seat-scoped pool. reset takes (deck_a, deck_b, seed) per slot.
/// All paths use [tag, value, viewer, request] rows, with tags 0=verb, 1=pointer,
/// 2=integer. Viewer and request are zero on non-pointer symbols.
#[pyclass]
pub(super) struct Feat4EnvPool {
    core: Mutex<EnvPool>,
}
impl Feat4EnvPool {
    pub(super) fn lock(&self) -> PyResult<LockedPool<'_>> {
        let core = self
            .core
            .lock()
            .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("feat4 pool mutex poisoned"))?;
        Ok(LockedPool { core })
    }
}
pub(super) struct LockedPool<'a> {
    core: MutexGuard<'a, EnvPool>,
}
impl LockedPool<'_> {
    pub(super) fn search_defaults(&self) -> (bool, bool) {
        (self.core.fold_equivalent_runes(), self.core.skip_forced())
    }

    pub(super) fn root(&self, slot: usize) -> PyResult<SearchRoot<'_>> {
        self.core.root(slot).map_err(invalid)
    }
    pub(super) fn deck(&self, index: usize) -> PyResult<&LoadedDeck> {
        self.core
            .catalog
            .get(index)
            .ok_or_else(|| invalid("deck index out of bounds"))
    }
}
#[pymethods]
impl Feat4EnvPool {
    #[new]
    #[pyo3(signature=(pack_path,decks_dir,num_envs,known_to_viewer=false,enable_privileged=false,fold_equivalent_runes=false,*,payment_version=0,skip_forced=false,use_deck_summary=false,suppress_basic_runes=None,enable_transition=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        pack_path: &str,
        decks_dir: &str,
        num_envs: usize,
        known_to_viewer: bool,
        enable_privileged: bool,
        fold_equivalent_runes: bool,
        payment_version: u8,
        skip_forced: bool,
        use_deck_summary: bool,
        suppress_basic_runes: Option<bool>,
        enable_transition: bool,
    ) -> PyResult<Self> {
        let payment_version = match payment_version {
            0 => PaymentVersion::Legacy,
            1 => PaymentVersion::Overlap,
            2 => PaymentVersion::Auto,
            _ => {
                return Err(invalid(
                    "payment_version must be 0 (Legacy), 1 (Overlap) or 2 (Auto)",
                ));
            }
        };
        let visibility = if known_to_viewer {
            OppDecklistVisibility::KnownToViewer
        } else {
            OppDecklistVisibility::UnknownToViewer
        };
        let pool = EnvPool::new_with_payment(
            Path::new(pack_path),
            Path::new(decks_dir),
            num_envs,
            visibility,
            payment_version,
        )
        .map_err(invalid)?
        .with_privileged(enable_privileged)
        .with_skip_forced(skip_forced)
        .with_suppress_basic_runes(
            suppress_basic_runes.unwrap_or(payment_version == PaymentVersion::Auto),
        )
        .with_deck_summary(use_deck_summary)
        .with_fold_equivalent_runes(fold_equivalent_runes);
        Ok(Self {
            core: Mutex::new(if enable_transition {
                pool.with_transition(Default::default()).map_err(invalid)?
            } else {
                pool
            }),
        })
    }
    #[getter]
    fn fold_equivalent_runes(&self) -> PyResult<bool> {
        Ok(self.lock()?.core.fold_equivalent_runes())
    }
    #[getter]
    fn skip_forced(&self) -> PyResult<bool> {
        Ok(self.lock()?.core.skip_forced())
    }
    #[getter]
    fn use_deck_summary(&self) -> PyResult<bool> {
        Ok(self.lock()?.core.use_deck_summary())
    }
    #[getter]
    fn payment_version(&self) -> PyResult<u8> {
        Ok(self.lock()?.core.payment_version() as u8)
    }
    #[getter]
    fn suppress_basic_runes(&self) -> PyResult<bool> {
        Ok(self.lock()?.core.suppress_basic_runes())
    }
    #[getter]
    fn num_envs(&self) -> PyResult<usize> {
        Ok(self.lock()?.core.num_envs())
    }
    #[getter]
    fn deck_ids(&self) -> PyResult<Vec<String>> {
        Ok(self
            .lock()?
            .core
            .catalog
            .iter()
            .map(|d| d.deck_id.clone())
            .collect())
    }
    #[getter]
    fn card_ids(&self) -> PyResult<Vec<String>> {
        Ok(self.lock()?.core.pack.card_ids.clone())
    }
    #[getter]
    fn persona_names(&self) -> PyResult<Vec<String>> {
        Ok(self.lock()?.core.persona_names())
    }
    fn load_personas(&self, yaml_text: &str) -> PyResult<()> {
        self.lock()?.core.load_personas(yaml_text).map_err(invalid)
    }
    /// Export the frozen 64-dim public card structural feature matrix [N_cards, 64]
    /// aligned 1:1 with `card_ids`, removing any dependency on the feat3 bridge.
    fn card_struct_features<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let features = self.lock()?.core.pack.card_struct_features.clone();
        let rows = features.len() / CARD_STRUCT_DIM;
        PyArray1::from_vec(py, features)
            .reshape([rows, CARD_STRUCT_DIM])
            .map_err(invalid)
    }
    /// Replay a fixed starting seat without changing the default seeded opening.
    #[pyo3(signature=(games, *, first_seat=None))]
    fn reset(
        &mut self,
        py: Python<'_>,
        games: Vec<(usize, usize, u64)>,
        first_seat: Option<u8>,
    ) -> PyResult<()> {
        py.allow_threads(|| {
            let mut env = self.lock()?;
            match first_seat {
                None => env.core.reset(&games),
                Some(_) => env.core.reset_with_first(&games, first_seat),
            }
            .map_err(invalid)
        })
    }
    /// Reset a nonduplicated subset of slots in parallel, leaving all other slots untouched.
    #[pyo3(signature=(games, *, first_seat=None, slot_personas=None))]
    fn reset_slots(
        &mut self,
        py: Python<'_>,
        games: Vec<(usize, usize, usize, u64)>,
        first_seat: Option<u8>,
        slot_personas: Option<Vec<(usize, usize)>>,
    ) -> PyResult<()> {
        py.allow_threads(|| {
            let mut env = self.lock()?;
            env.core
                .reset_slots(&games, first_seat, slot_personas.as_deref())
                .map_err(invalid)
        })
    }
    /// Public, native window tags in caller order. No hidden data is returned.
    fn restricted_windows(&self, slot_ids: Vec<usize>) -> PyResult<Vec<&'static str>> {
        self.lock()?
            .core
            .restricted_windows(&slot_ids)
            .map_err(invalid)
    }

    /// Return a closed pool ordered by root/world/copy, row offsets, world hashes,
    /// and one optional fallback reason per root. Rejected roots have zero rows.
    fn restricted_forks(
        &self,
        py: Python<'_>,
        slot_ids: Vec<usize>,
        seeds: Vec<u64>,
        copies: Vec<usize>,
    ) -> PyResult<RestrictedForks<Self>> {
        let (core, offsets, fingerprints, errors) = py.allow_threads(|| {
            self.lock()?
                .core
                .restricted_forks(&slot_ids, &seeds, &copies)
                .map_err(invalid)
        })?;
        Ok((
            Self {
                core: Mutex::new(core),
            },
            offsets,
            fingerprints,
            errors,
        ))
    }

    /// Paired evaluation only. Switch the controller view without mutating game rules.
    fn diagnostic_rune_projection(&self, enabled: bool) -> PyResult<()> {
        self.lock()?.core.diagnostic_rune_projection(enabled);
        Ok(())
    }
    fn diagnostic_worlds(&self, source: usize, seeds: Vec<u64>) -> PyResult<()> {
        self.lock()?
            .core
            .diagnostic_worlds(source, &seeds)
            .map_err(invalid)
    }
    fn diagnostic_combat(
        &self,
        deck: usize,
        seed: u64,
        site: usize,
        attacker: &str,
        defenders: Vec<String>,
        bonus: i16,
    ) -> PyResult<Vec<u8>> {
        self.lock()?
            .core
            .diagnostic_combat(deck, seed, site, attacker, &defenders, bonus)
            .map_err(invalid)
    }
    /// Clone a complete slot into independent destinations for paired offline diagnostics.
    fn diagnostic_copy_slots(
        &mut self,
        py: Python<'_>,
        source: usize,
        destinations: Vec<usize>,
    ) -> PyResult<()> {
        py.allow_threads(|| {
            self.lock()?
                .core
                .diagnostic_copy_slots(source, &destinations)
                .map_err(invalid)
        })
    }
    /// Fast metadata-only scan of active slots and acting seats without encoding world graphs.
    fn active_actors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = py.allow_threads(|| self.lock()?.core.active_actors().map_err(invalid))?;
        let out = PyDict::new(py);
        out.set_item("slot_ids", PyArray1::from_vec(py, info.slot_ids))?;
        out.set_item("actors", PyArray1::from_vec(py, info.actors))?;
        out.set_item("winners", PyArray1::from_vec(py, info.winners))?;
        Ok(out)
    }
    /// Return exact-length active frames in slot order, with slot_ids for scatter.
    /// Winners is indexed by original slot (-1 live, 0/1 finished, -2 errored).
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let observed = py.allow_threads(|| self.lock()?.core.observe_active().map_err(invalid))?;
        let refs: Vec<_> = observed.worlds.iter().collect();
        let d = pack_worlds(py, &refs)?;
        d.set_item("slot_ids", PyArray1::from_vec(py, observed.slot_ids))?;
        d.set_item("winners", PyArray1::from_vec(py, observed.winners))?;
        Ok(d)
    }
    /// Parallel feat4 observation encoding for a caller-selected subset of active slots.
    fn observe_for_slots<'py>(
        &self,
        py: Python<'py>,
        slots: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let worlds =
            py.allow_threads(|| self.lock()?.core.observe_for_slots(&slots).map_err(invalid))?;
        let refs: Vec<_> = worlds.iter().collect();
        let d = pack_worlds(py, &refs)?;
        let slot_ids: Vec<u64> = slots.into_iter().map(|s| s as u64).collect();
        d.set_item("slot_ids", PyArray1::from_vec(py, slot_ids))?;
        Ok(d)
    }
    /// Training-only deterministic fork. Optional entity/field arguments are
    /// root-local token indices. Internal IDs and snapshots are private data.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(slot, wire, *, entities=None, battlefield=None, max_steps=64, snapshot=false))]
    fn collect_consequence<'py>(
        &self,
        py: Python<'py>,
        slot: usize,
        wire: WirePath,
        entities: Option<[Option<usize>; 2]>,
        battlefield: Option<usize>,
        max_steps: usize,
        snapshot: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let path = from_wire(&wire).map_err(invalid)?;
        let data = py.allow_threads(|| {
            let row = self
                .lock()?
                .core
                .collect_consequence(
                    slot,
                    &path,
                    entities.unwrap_or_default(),
                    battlefield,
                    max_steps,
                    snapshot,
                )
                .map_err(invalid)?;
            serde_json::to_string(&row).map_err(invalid)
        })?;
        py.import("json")?.call_method1("loads", (data,))
    }
    /// Parallel deterministic all-Pass chain settlement probe on read-only clones of active slots.
    #[pyo3(signature=(slots, max_steps=64))]
    fn all_pass_outcomes_for_slots<'py>(
        &self,
        py: Python<'py>,
        slots: Vec<usize>,
        max_steps: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let outcomes = py.allow_threads(|| {
            self.lock()?
                .core
                .all_pass_outcomes_for_slots(&slots, max_steps)
                .map_err(invalid)
        })?;
        let n = outcomes.len();
        let mut slot_ids = Vec::with_capacity(n);
        let mut status = Vec::with_capacity(n);
        let mut opp_lethal = Vec::with_capacity(n);
        let mut own_lethal = Vec::with_capacity(n);
        let mut provably_lost_public = Vec::with_capacity(n);
        let mut score_swing = Vec::with_capacity(n);
        let mut own_score = Vec::with_capacity(n);
        let mut opp_score = Vec::with_capacity(n);
        let mut win_target = Vec::with_capacity(n);
        for o in outcomes {
            slot_ids.push(o.slot_id);
            status.push(o.status);
            opp_lethal.push(o.opp_lethal);
            own_lethal.push(o.own_lethal);
            provably_lost_public.push(o.provably_lost_public);
            score_swing.push(o.score_swing);
            own_score.push(o.own_score);
            opp_score.push(o.opp_score);
            win_target.push(o.win_target);
        }
        let d = PyDict::new(py);
        d.set_item("slot_ids", PyArray1::from_vec(py, slot_ids))?;
        d.set_item("status", PyArray1::from_vec(py, status))?;
        d.set_item("opp_lethal", PyArray1::from_vec(py, opp_lethal))?;
        d.set_item("own_lethal", PyArray1::from_vec(py, own_lethal))?;
        d.set_item(
            "provably_lost_public",
            PyArray1::from_vec(py, provably_lost_public),
        )?;
        d.set_item("score_swing", PyArray1::from_vec(py, score_swing))?;
        d.set_item("own_score", PyArray1::from_vec(py, own_score))?;
        d.set_item("opp_score", PyArray1::from_vec(py, opp_score))?;
        d.set_item("win_target", PyArray1::from_vec(py, win_target))?;
        Ok(d)
    }
    /// Training-only CSR in active slot order. cards rows contain
    /// [raw definition, kind (0 hidden hand, 1 concealed, 2 deck), is_own, ordinal].
    #[pyo3(signature=(top_k=3))]
    fn observe_privileged<'py>(
        &self,
        py: Python<'py>,
        top_k: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let env = self.lock()?;
        if !env.core.privileged_enabled() {
            return Err(invalid(
                "privileged observation is disabled on this feat4 pool",
            ));
        }
        let mut slots = vec![];
        let mut offsets = vec![0u64];
        let mut cards = vec![];
        for id in 0..env.core.num_envs() {
            if env.core.winner(id).map_err(invalid)?.is_none() {
                slots.push(id as u64);
                cards.extend(env.core.privileged_cards(id, top_k).map_err(invalid)?);
                offsets.push(cards.len() as u64);
            }
        }
        drop(env);
        let rows = cards.len();
        let out = PyDict::new(py);
        out.set_item("slot_ids", PyArray1::from_vec(py, slots))?;
        out.set_item("offsets", PyArray1::from_vec(py, offsets))?;
        out.set_item(
            "cards",
            PyArray1::from_vec(py, cards.into_flattened()).reshape([rows, 4])?,
        )?;
        Ok(out)
    }
    /// Parallel training-only privileged CSR for a selected subset of active slots.
    #[pyo3(signature=(slots, top_k=3))]
    fn observe_privileged_for_slots<'py>(
        &self,
        py: Python<'py>,
        slots: Vec<usize>,
        top_k: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let batch = py.allow_threads(|| {
            self.lock()?
                .core
                .observe_privileged_for_slots(&slots, top_k)
                .map_err(invalid)
        })?;
        let rows = batch.cards.len();
        let out = PyDict::new(py);
        out.set_item("slot_ids", PyArray1::from_vec(py, batch.slot_ids))?;
        out.set_item("offsets", PyArray1::from_vec(py, batch.offsets))?;
        out.set_item(
            "cards",
            PyArray1::from_vec(py, batch.cards.into_flattened()).reshape([rows, 4])?,
        )?;
        Ok(out)
    }
    /// Read-only teacher replies in slot order, directly accepted by step().
    #[pyo3(signature=(temperature=0.6, epsilon=0.02, legacy=false))]
    fn tactical_actions(
        &self,
        py: Python<'_>,
        temperature: f32,
        epsilon: f32,
        legacy: bool,
    ) -> PyResult<Vec<(usize, WirePath)>> {
        py.allow_threads(|| {
            self.lock()?
                .core
                .tactical_actions(temperature, epsilon, legacy)
                .map_err(invalid)
        })
    }
    /// Parallel teacher replies for a selected subset of active slots.
    #[pyo3(signature=(slots, temperature=0.6, epsilon=0.02, legacy=false, use_slot_personas=false))]
    fn tactical_actions_for_slots(
        &self,
        py: Python<'_>,
        slots: Vec<usize>,
        temperature: f32,
        epsilon: f32,
        legacy: bool,
        use_slot_personas: bool,
    ) -> PyResult<Vec<(usize, WirePath)>> {
        py.allow_threads(|| {
            self.lock()?
                .core
                .tactical_actions_for_slots(&slots, temperature, epsilon, legacy, use_slot_personas)
                .map_err(invalid)
        })
    }
    /// One-pass Rayon observation + persona teacher decision + noiseless soft teacher paths & masks.
    #[pyo3(signature=(temperature=0.85, epsilon=0.10, legacy=false, use_slot_personas=true, max_teacher_paths=8))]
    fn tactical_observe_and_decide<'py>(
        &self,
        py: Python<'py>,
        temperature: f32,
        epsilon: f32,
        legacy: bool,
        use_slot_personas: bool,
        max_teacher_paths: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let batch = py.allow_threads(|| {
            self.lock()?
                .core
                .tactical_observe_and_decide(
                    temperature,
                    epsilon,
                    legacy,
                    use_slot_personas,
                    max_teacher_paths,
                )
                .map_err(invalid)
        })?;
        let refs: Vec<_> = batch.worlds.iter().collect();
        let obs = pack_worlds(py, &refs)?;
        obs.set_item("slot_ids", PyArray1::from_vec(py, batch.slot_ids.clone()))?;
        obs.set_item("winners", PyArray1::from_vec(py, batch.winners.clone()))?;
        let step_wire: Vec<WirePath> = batch.step_paths.iter().map(|p| to_wire(p)).collect();
        let out = PyDict::new(py);
        out.set_item("observation", obs)?;
        out.set_item("slot_ids", PyArray1::from_vec(py, batch.slot_ids))?;
        out.set_item("winners", PyArray1::from_vec(py, batch.winners))?;
        out.set_item("step_paths", step_wire)?;
        out.set_item(
            "frame_path_offsets",
            PyArray1::from_vec(py, batch.frame_path_offsets),
        )?;
        out.set_item("paths", pack_paths(py, &batch.paths)?)?;
        out.set_item("teacher_probs", PyArray1::from_vec(py, batch.teacher_probs))?;
        out.set_item("masks", pack_paths(py, &batch.masks)?)?;
        out.set_item("is_forced", PyArray1::from_vec(py, batch.is_forced))?;
        out.set_item(
            "is_random_explore",
            PyArray1::from_vec(py, batch.is_random_explore),
        )?;
        out.set_item("persona_ids", PyArray1::from_vec(py, batch.persona_ids))?;
        out.set_item("errors", batch.errors)?;
        Ok(out)
    }
    /// One-pass Rayon observation + legal action enumeration + deduplicated prefix masks for batched policy inference.
    #[pyo3(signature=(slots, limit=4096, *, compute_transition=true))]
    fn observe_and_legal_batch<'py>(
        &self,
        py: Python<'py>,
        slots: Vec<usize>,
        limit: usize,
        compute_transition: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let batch = py.allow_threads(|| {
            self.lock()?
                .core
                .observe_and_legal_batch_with_transition(&slots, limit, compute_transition)
                .map_err(invalid)
        })?;
        let refs: Vec<_> = batch.worlds.iter().collect();
        let obs = pack_worlds(py, &refs)?;
        obs.set_item(
            "slot_ids",
            PyArray1::from_vec(py, batch.model_slots.clone()),
        )?;
        let forced_wire: Vec<WirePath> = batch.forced_paths.iter().map(|p| to_wire(p)).collect();
        let out = PyDict::new(py);
        out.set_item("forced_slots", PyArray1::from_vec(py, batch.forced_slots))?;
        out.set_item("forced_paths", forced_wire)?;
        out.set_item("model_slots", PyArray1::from_vec(py, batch.model_slots))?;
        out.set_item("observation", obs)?;
        out.set_item("exhaustive", PyArray1::from_vec(py, batch.exhaustive))?;
        out.set_item("frame_offsets", PyArray1::from_vec(py, batch.frame_offsets))?;
        if let Some(sidecar) = batch.transition {
            let rows = sidecar.features.len();
            out.set_item(
                "transition_feat",
                PyArray1::from_vec(py, sidecar.features.into_flattened()).reshape([rows, 28])?,
            )?;
            out.set_item("trans_valid", PyArray1::from_vec(py, sidecar.valid))?;
        }
        out.set_item("sequences", pack_paths(py, &batch.paths)?)?;
        out.set_item("masks", pack_paths(py, &batch.masks)?)?;
        out.set_item("errors", batch.errors)?;
        Ok(out)
    }
    /// Sparse complete action list, plus an exhaustive flag. A cap does not
    /// silently turn a partial list into the native legal action count.
    #[pyo3(signature=(slot,limit=32))]
    fn legal_sequences<'py>(
        &self,
        py: Python<'py>,
        slot: usize,
        limit: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let env = self.lock()?;
        let (paths, all) = env
            .core
            .decision(slot)
            .map_err(invalid)?
            .legal_sequences(limit);
        drop(env);
        let result = pack_paths(py, &paths)?;
        result.set_item("exhaustive", all)?;
        Ok(result)
    }
    fn prefix_mask(&self, slot: usize, prefix: WirePath) -> PyResult<WirePath> {
        let env = self.lock()?;
        let c = env.core.decision(slot).map_err(invalid)?;
        Ok(to_wire(&c.mask(&from_wire(&prefix).map_err(invalid)?)))
    }
    /// CSR of legal symbols for each supplied (slot, prefix) pair.
    fn prefix_masks<'py>(
        &self,
        py: Python<'py>,
        queries: Vec<(usize, WirePath)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let env = self.lock()?;
        let mut masks = Vec::with_capacity(queries.len());
        let mut codecs = std::collections::BTreeMap::new();
        for (slot, prefix) in queries {
            let codec = match codecs.entry(slot) {
                std::collections::btree_map::Entry::Vacant(v) => {
                    v.insert(env.core.decision(slot).map_err(invalid)?)
                }
                std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            };
            masks.push(codec.mask(&from_wire(&prefix).map_err(invalid)?));
        }
        drop(codecs);
        drop(env);
        pack_paths(py, &masks)
    }
    /// Encode option/amount with one value, set/ordered with candidate indices,
    /// or allocate with alternating candidate indices and amounts.
    fn encode(&self, slot: usize, kind: &str, values: Vec<u32>) -> PyResult<WirePath> {
        let env = self.lock()?;
        let codec = env.core.decision(slot).map_err(invalid)?;
        let seq = codec
            .encode(&native(kind, &values)?)
            .ok_or_else(|| invalid("illegal native action"))?;
        Ok(to_wire(&seq))
    }
    fn decode(&self, slot: usize, path: WirePath) -> PyResult<(&'static str, Vec<u32>)> {
        let env = self.lock()?;
        let codec = env.core.decision(slot).map_err(invalid)?;
        let action = codec
            .decode(&from_wire(&path).map_err(invalid)?)
            .ok_or_else(|| invalid("illegal complete action"))?;
        Ok(match action {
            BridgeAction::Option(v) => ("option", vec![v.into()]),
            BridgeAction::Amount(v) => ("amount", vec![v]),
            BridgeAction::Set(v) => ("set", v.into_iter().map(u32::from).collect()),
            BridgeAction::Ordered(v) => ("ordered", v.into_iter().map(u32::from).collect()),
            BridgeAction::Allocate(v) => (
                "allocate",
                v.into_iter()
                    .flat_map(|(i, a)| [u32::from(i), a as u32])
                    .collect(),
            ),
        })
    }
    /// Atomically advance any nonduplicated subset. Returns winners in input
    /// order (None for a still-live game).
    fn step(&mut self, actions: Vec<(usize, WirePath)>) -> PyResult<Vec<Option<u8>>> {
        let batch = actions
            .into_iter()
            .map(|(id, path)| Ok((id, from_wire(&path)?)))
            .collect::<Result<Vec<_>, String>>()
            .map_err(invalid)?;
        let mut env = self.lock()?;
        env.core.step(&batch).map_err(invalid)?;
        batch
            .iter()
            .map(|(id, _)| env.core.winner(*id).map_err(invalid))
            .collect()
    }
    /// Parallel in-place step with per-slot fault isolation. Returns (winners, errors) in input order.
    fn step_resilient(
        &mut self,
        py: Python<'_>,
        actions: Vec<(usize, WirePath)>,
    ) -> PyResult<ResilientStepOutput> {
        let batch = actions
            .into_iter()
            .map(|(id, path)| Ok((id, from_wire(&path)?)))
            .collect::<Result<Vec<_>, String>>()
            .map_err(invalid)?;
        py.allow_threads(|| self.lock()?.core.step_resilient(&batch).map_err(invalid))
    }
    /// Parallel resilient step that auto-folds strictly single-choice forced follow-up steps.
    #[pyo3(signature=(actions, max_forced=64))]
    fn step_resilient_and_fold_forced(
        &mut self,
        py: Python<'_>,
        actions: Vec<(usize, WirePath)>,
        max_forced: usize,
    ) -> PyResult<FoldedStepOutput> {
        let batch = actions
            .into_iter()
            .map(|(id, path)| Ok((id, from_wire(&path)?)))
            .collect::<Result<Vec<_>, String>>()
            .map_err(invalid)?;
        py.allow_threads(|| {
            self.lock()?
                .core
                .step_resilient_and_fold_forced(&batch, max_forced)
                .map_err(invalid)
        })
    }
    /// Auto-fold strictly single-choice forced steps on freshly reset slots.
    #[pyo3(signature=(slots, max_forced=64))]
    fn fold_forced_slots(
        &mut self,
        py: Python<'_>,
        slots: Vec<usize>,
        max_forced: usize,
    ) -> PyResult<FoldedStepOutput> {
        py.allow_threads(|| {
            self.lock()?
                .core
                .fold_forced_slots(&slots, max_forced)
                .map_err(invalid)
        })
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Feat4EnvPool>()?;
    let schema = PyDict::new(m.py());
    for &(name, cols) in PackedWorldBatch::COLUMNS {
        schema.set_item(name, cols.to_vec())?;
    }
    schema.set_item("symbols", ["kind", "value", "viewer", "request"])?;
    m.add("FEAT4_COLUMNS", schema)
}
