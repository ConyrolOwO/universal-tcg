//! NumPy owns each Rust Vec after transfer. Frame rows carry exact lengths,
//! offsets and the visibility policy; no card list is fetched by Python.
use crate::{
    common::features::{
        EntityRole, FEAT_ABI_VERSION, GlobalStateVec, OppDecklistVisibility, PlayerHeaderVec,
        RelBitmaskMatrix, TokenKind, UniversalWorldIr, Verb, WorldToken, WorldTokenHeader,
        ZoneTopology,
        pack::{NumericBuffer, PackedWorldBatch},
    },
    common::schema::{BridgeAction, CARD_STRUCT_DIM},
    riftbound::{
        feat4::{
            Symbol,
            env::{
                EnvPool, FoldedStepOutput, PackedPaths, ResilientStepOutput, RestrictedForks,
                SearchRoot, WirePath, from_wire, to_wire,
            },
            human_replay::{HumanReplayOptions, encode_human_replays},
        },
        pack_store::{LoadedDeck, load_pack_and_decks},
    },
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBytes, PyDict},
};
use std::{
    collections::BTreeMap,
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
            NumericBuffer::F32(v) => {
                let rows = v.len() / n;
                out.set_item(name, PyArray1::from_vec(py, v).reshape([rows, n])?)?;
            }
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
    pub(super) fn root_exact(&self, slot: usize) -> PyResult<(SearchRoot<'_>, [&LoadedDeck; 2])> {
        self.core.root_exact(slot).map_err(invalid)
    }
    pub(super) fn transition_config(
        &self,
    ) -> Option<crate::riftbound::feat4::env::transition::Config> {
        self.core.transition_config()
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
    #[pyo3(signature=(pack_path,decks_dir,num_envs,known_to_viewer=false,enable_privileged=false,fold_equivalent_runes=false,*,payment_version=0,skip_forced=false,use_deck_summary=false,suppress_basic_runes=None,enable_transition=false,enable_synergy=false,synergy_sidecar=None,synergy_permute_seed=None,allow_banned=false))]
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
        enable_synergy: bool,
        synergy_sidecar: Option<String>,
        synergy_permute_seed: Option<u64>,
        allow_banned: bool,
    ) -> PyResult<Self> {
        if !enable_synergy && (synergy_sidecar.is_some() || synergy_permute_seed.is_some()) {
            return Err(invalid(
                "synergy_sidecar and synergy_permute_seed require enable_synergy=True",
            ));
        }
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
        let mut pool = EnvPool::new_with_payment(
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
        .with_fold_equivalent_runes(fold_equivalent_runes)
        .with_allow_banned(allow_banned);
        if enable_transition {
            pool = pool.with_transition(Default::default()).map_err(invalid)?;
        }
        if enable_synergy {
            let Some(sidecar_path) = synergy_sidecar.as_deref() else {
                return Err(invalid("enable_synergy=True requires synergy_sidecar"));
            };
            pool = pool
                .with_synergy_path(Path::new(sidecar_path), synergy_permute_seed)
                .map_err(invalid)?;
        }
        Ok(Self {
            core: Mutex::new(pool),
        })
    }
    #[getter]
    fn enable_transition(&self) -> PyResult<bool> {
        Ok(self.lock()?.core.transition_enabled())
    }
    #[getter]
    fn enable_synergy(&self) -> PyResult<bool> {
        Ok(self.lock()?.core.synergy().is_some())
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
    fn allow_banned(&self) -> PyResult<bool> {
        Ok(self.lock()?.core.allow_banned())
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
    /// Load all non-forced post-mulligan native-V2 decision states of a human `.kernel_replay.json`
    /// into slots `0..N` for paired counterfactual policy/value evaluation.
    #[pyo3(signature=(replay_path, *, seed=20261224, max_slots=None))]
    fn load_human_replay_game<'py>(
        &mut self,
        py: Python<'py>,
        replay_path: &str,
        seed: u64,
        max_slots: Option<usize>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let rows = py.allow_threads(|| {
            self.lock()?
                .core
                .load_human_replay_game(Path::new(replay_path), seed, max_slots)
                .map_err(invalid)
        })?;
        rows.into_iter()
            .map(
                |(
                    slot_id,
                    decision_idx,
                    total_decisions,
                    actor,
                    human_winner,
                    turn,
                    is_priority_choice,
                    human_path,
                )| {
                    let d = PyDict::new(py);
                    d.set_item("slot_id", slot_id)?;
                    d.set_item("decision_idx", decision_idx)?;
                    d.set_item("total_decisions", total_decisions)?;
                    d.set_item("actor", actor)?;
                    d.set_item("human_winner", human_winner)?;
                    d.set_item("turn", turn)?;
                    d.set_item("is_priority_choice", is_priority_choice)?;
                    d.set_item("human_path", human_path)?;
                    Ok(d)
                },
            )
            .collect()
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
    #[pyo3(signature=(*, compute_synergy=true))]
    fn observe<'py>(&self, py: Python<'py>, compute_synergy: bool) -> PyResult<Bound<'py, PyDict>> {
        let observed = py.allow_threads(|| {
            self.lock()?
                .core
                .observe_active_with_synergy(compute_synergy)
                .map_err(invalid)
        })?;
        let refs: Vec<_> = observed.worlds.iter().collect();
        let d = pack_worlds(py, &refs)?;
        d.set_item("slot_ids", PyArray1::from_vec(py, observed.slot_ids))?;
        d.set_item("winners", PyArray1::from_vec(py, observed.winners))?;
        Ok(d)
    }
    /// Parallel feat4 observation encoding for a caller-selected subset of active slots.
    #[pyo3(signature=(slots, *, compute_synergy=true))]
    fn observe_for_slots<'py>(
        &self,
        py: Python<'py>,
        slots: Vec<usize>,
        compute_synergy: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let worlds = py.allow_threads(|| {
            self.lock()?
                .core
                .observe_for_slots_with_synergy(&slots, compute_synergy)
                .map_err(invalid)
        })?;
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
    #[pyo3(signature=(slots, limit=4096, *, compute_transition=true, compute_synergy=true))]
    fn observe_and_legal_batch<'py>(
        &self,
        py: Python<'py>,
        slots: Vec<usize>,
        limit: usize,
        compute_transition: bool,
        compute_synergy: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let batch = py.allow_threads(|| {
            self.lock()?
                .core
                .observe_and_legal_batch_with_options(
                    &slots,
                    limit,
                    compute_transition,
                    compute_synergy,
                )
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
    /// Save an active post-mulligan slot into a checksummed binary snapshot (exact deck order,
    /// both hands, concealed cards, 20-step public history, and RNG).
    fn save_snapshot<'py>(&self, py: Python<'py>, slot: usize) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = py.allow_threads(|| self.lock()?.core.save_snapshot(slot).map_err(invalid))?;
        Ok(PyBytes::new(py, &bytes))
    }
    /// Losslessly restore an exact physical world snapshot into `slot`.
    fn load_snapshot_exact(&mut self, py: Python<'_>, slot: usize, blob: &[u8]) -> PyResult<()> {
        py.allow_threads(|| {
            self.lock()?
                .core
                .load_snapshot_exact(slot, blob)
                .map_err(invalid)
        })
    }
    /// Restore exact public board and 20-step public history into `slot`, then legally resample
    /// hidden zones and deck orders via `WorldPlan`.
    fn load_snapshot_resampled(
        &mut self,
        py: Python<'_>,
        slot: usize,
        blob: &[u8],
        sample_seed: u64,
        world_seed: u64,
    ) -> PyResult<()> {
        py.allow_threads(|| {
            self.lock()?
                .core
                .load_snapshot_resampled(slot, blob, sample_seed, world_seed)
                .map_err(invalid)
        })
    }
    /// Way A mutation: legally resample unknown hidden zones and deck orders via `WorldPlan`.
    fn mutate_slot_worldplan(
        &mut self,
        py: Python<'_>,
        source: usize,
        dest: usize,
        sample_seed: u64,
        world_seed: u64,
    ) -> PyResult<bool> {
        py.allow_threads(|| {
            self.lock()?
                .core
                .mutate_slot_worldplan(source, dest, sample_seed, world_seed)
                .map_err(invalid)
        })
    }
    /// Way B mutation: deterministically permute only unrevealed main (and optional rune) deck
    /// cards while preserving both hands, concealed cards, known deck positions, and public IR.
    #[pyo3(signature=(source, dest, permute_seed, world_seed, *, include_rune_decks=false))]
    fn mutate_slot_deck_order(
        &mut self,
        py: Python<'_>,
        source: usize,
        dest: usize,
        permute_seed: u64,
        world_seed: u64,
        include_rune_decks: bool,
    ) -> PyResult<bool> {
        py.allow_threads(|| {
            self.lock()?
                .core
                .mutate_slot_deck_order(source, dest, permute_seed, world_seed, include_rune_decks)
                .map_err(invalid)
        })
    }
    /// Fast O(1) scan of `(turn, actor, is_main)` per active slot with zero graph encoding or hashing.
    fn slot_turns_and_actors(&self, slots: Vec<usize>) -> PyResult<Vec<(u32, u8, bool)>> {
        self.lock()?
            .core
            .slot_turns_and_actors(&slots)
            .map_err(invalid)
    }
    /// Parallel generic board-complexity and fingerprint telemetry for active slots.
    #[pyo3(signature=(slots, *, compute_fingerprints=true, compute_legal_count=true))]
    fn endgame_metrics_for_slots<'py>(
        &self,
        py: Python<'py>,
        slots: Vec<usize>,
        compute_fingerprints: bool,
        compute_legal_count: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let rows = py.allow_threads(|| {
            self.lock()?
                .core
                .endgame_metrics_for_slots_with_options(
                    &slots,
                    compute_fingerprints,
                    compute_legal_count,
                )
                .map_err(invalid)
        })?;
        rows.into_iter()
            .map(|m| {
                let d = PyDict::new(py);
                d.set_item("slot_id", m.slot_id)?;
                d.set_item("actor", m.actor)?;
                d.set_item("turn", m.turn)?;
                d.set_item("request_id", m.request_id)?;
                d.set_item("scores", m.scores.to_vec())?;
                d.set_item("win_target", m.win_target)?;
                d.set_item("points_to_win_actor", m.points_to_win_actor)?;
                d.set_item("points_to_win_opp", m.points_to_win_opp)?;
                d.set_item("min_points_to_win", m.min_points_to_win)?;
                d.set_item("board_entities", m.board_entities)?;
                d.set_item("board_units", m.board_units)?;
                d.set_item("board_gear", m.board_gear)?;
                d.set_item("concealed_count", m.concealed_count)?;
                d.set_item("chain_len", m.chain_len)?;
                d.set_item("is_chain_window", m.is_chain_window)?;
                d.set_item("is_showdown", m.is_showdown)?;
                d.set_item("occupied_battlefields", m.occupied_battlefields)?;
                d.set_item("contested_battlefields", m.contested_battlefields)?;
                d.set_item("total_hand", m.total_hand)?;
                d.set_item("actor_hand", m.actor_hand)?;
                d.set_item("opp_hand", m.opp_hand)?;
                d.set_item("actor_available_resources", m.actor_available_resources)?;
                d.set_item("opp_available_resources", m.opp_available_resources)?;
                d.set_item("actor_total_resources", m.actor_total_resources)?;
                d.set_item("opp_total_resources", m.opp_total_resources)?;
                d.set_item("actor_deck_left", m.actor_deck_left)?;
                d.set_item("opp_deck_left", m.opp_deck_left)?;
                d.set_item("legal_action_count", m.legal_action_count)?;
                d.set_item("phase_tag", m.phase_tag)?;
                d.set_item("deck_ids", m.deck_ids.to_vec())?;
                d.set_item("public_board_fingerprint", m.public_board_fingerprint)?;
                d.set_item("exact_state_fingerprint", m.exact_state_fingerprint)?;
                d.set_item("deck_orders_sha256", m.deck_orders_sha256)?;
                d.set_item("deck_actions_count", m.deck_actions_count)?;
                d.set_item("battlefield_controllers", m.battlefield_controllers)?;
                Ok(d)
            })
            .collect()
    }
    /// Render a readable generic JSON board summary for an active post-mulligan slot.
    fn slot_board_summary<'py>(&self, py: Python<'py>, slot: usize) -> PyResult<Bound<'py, PyAny>> {
        let data =
            py.allow_threads(|| self.lock()?.core.slot_board_summary(slot).map_err(invalid))?;
        py.import("json")?.call_method1("loads", (data,))
    }
    /// Enrich an offline packed `feat4` observation dictionary (e.g. frozen holdout `.npz` frames)
    /// in-place with native `feat4.1` `syn_bitmask_u16` and `syn_entity_scalars`.
    #[pyo3(signature=(obs, *, sequences=None, frame_offsets=None))]
    fn enrich_obs_synergy<'py>(
        &self,
        py: Python<'py>,
        obs: &Bound<'py, PyDict>,
        sequences: Option<&Bound<'py, PyDict>>,
        frame_offsets: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let (syn, catalog, id_to_def) = {
            let guard = self.lock()?;
            let syn = guard
                .core
                .synergy()
                .cloned()
                .ok_or_else(|| invalid("synergy is not enabled on this Feat4EnvPool"))?;
            (syn, guard.core.catalog.clone(), &guard.core.pack.id_to_def)
        };
        let get_u64_2 = |key: &str| -> PyResult<PyReadonlyArray2<'py, u64>> {
            obs.get_item(key)?
                .ok_or_else(|| invalid(format!("missing {key}")))?
                .extract()
        };
        let get_i64_2 = |key: &str| -> PyResult<PyReadonlyArray2<'py, i64>> {
            obs.get_item(key)?
                .ok_or_else(|| invalid(format!("missing {key}")))?
                .extract()
        };
        let frames_arr = get_u64_2("frames")?;
        let gp_arr = get_i64_2("global_player")?;
        let th_arr = get_i64_2("token_header")?;
        let ed_arr = get_i64_2("entity_dyn")?;
        let q_arr = get_i64_2("quotes")?;
        let aq_arr = get_i64_2("activation_quotes")?;
        let opp_arr = get_i64_2("opp_pool")?;
        let rel_arr: PyReadonlyArray1<'py, u16> = obs
            .get_item("rel_bitmask_u16")?
            .ok_or_else(|| invalid("missing rel_bitmask_u16"))?
            .extract()?;
        let own_arr: Option<PyReadonlyArray2<'py, i64>> = match obs.get_item("own_pool")? {
            Some(v) => Some(v.extract()?),
            None => None,
        };

        let frames = frames_arr.as_array();
        let gp = gp_arr.as_array();
        let th = th_arr.as_array();
        let ed = ed_arr.as_array();
        let q = q_arr.as_array();
        let aq = aq_arr.as_array();
        let opp = opp_arr.as_array();
        let rel = rel_arr.as_slice()?;
        let num_frames = frames.nrows();
        let total_tokens = th.nrows();

        let decoded_paths: Option<Vec<Vec<Vec<Symbol>>>> = if let Some(seq_dict) = sequences {
            let offs_arr: PyReadonlyArray1<'py, u64> = seq_dict
                .get_item("offsets")?
                .ok_or_else(|| invalid("missing sequences.offsets"))?
                .extract()?;
            let syms_arr: PyReadonlyArray2<'py, u64> = seq_dict
                .get_item("symbols")?
                .ok_or_else(|| invalid("missing sequences.symbols"))?
                .extract()?;
            let offs = offs_arr.as_slice()?;
            let syms = syms_arr.as_array();
            let f_offs = frame_offsets.unwrap_or_else(|| vec![0, offs.len().saturating_sub(1)]);
            if f_offs.len() != num_frames + 1 {
                return Err(invalid("frame_offsets length must equal num_frames + 1"));
            }
            let mut per_frame = Vec::with_capacity(num_frames);
            for f in 0..num_frames {
                let p0 = f_offs[f];
                let p1 = f_offs[f + 1];
                let mut fp = Vec::with_capacity(p1.saturating_sub(p0));
                for p in p0..p1 {
                    let s0 = offs[p] as usize;
                    let s1 = offs[p + 1] as usize;
                    let mut wire = Vec::with_capacity(s1.saturating_sub(s0));
                    for s in s0..s1 {
                        wire.push([syms[[s, 0]], syms[[s, 1]], syms[[s, 2]], syms[[s, 3]]]);
                    }
                    fp.push(from_wire(&wire).map_err(invalid)?);
                }
                per_frame.push(fp);
            }
            Some(per_frame)
        } else {
            None
        };

        const KINDS: [TokenKind; 14] = [
            TokenKind::GameState,
            TokenKind::Player,
            TokenKind::LegendChampion,
            TokenKind::Base,
            TokenKind::Battlefield,
            TokenKind::Hand,
            TokenKind::Chain,
            TokenKind::Temporary,
            TokenKind::Graveyard,
            TokenKind::History,
            TokenKind::Card,
            TokenKind::ChainItem,
            TokenKind::Event,
            TokenKind::ChoiceOption,
        ];
        const ROLES: [EntityRole; 8] = [
            EntityRole::Unit,
            EntityRole::Spell,
            EntityRole::Gear,
            EntityRole::Legend,
            EntityRole::Champion,
            EntityRole::Battlefield,
            EntityRole::Container,
            EntityRole::TempOption,
        ];
        const TOPOS: [ZoneTopology; 3] = [
            ZoneTopology::UnorderedSet,
            ZoneTopology::Ordered1D,
            ZoneTopology::Grid2D,
        ];

        let mut all_syn_bits = Vec::with_capacity(rel.len());
        let mut all_scalars: Vec<[f32; 5]> = Vec::with_capacity(total_tokens);

        for f in 0..num_frames {
            let viewer = frames[[f, 0]] as u8;
            let request = frames[[f, 1]];
            let vis = if frames[[f, 2]] == 0 {
                OppDecklistVisibility::KnownToViewer
            } else {
                OppDecklistVisibility::UnknownToViewer
            };
            let t_start = frames[[f, 3]] as usize;
            let n = frames[[f, 4]] as usize;
            let untrimmed_len = frames[[f, 5]] as usize;
            let r_start = frames[[f, 7]] as usize;

            let mut tokens = Vec::with_capacity(n);
            for k in t_start..t_start + n {
                let kind = *KINDS
                    .get(th[[k, 0]] as usize)
                    .ok_or_else(|| invalid("invalid token kind"))?;
                let role = *ROLES
                    .get(th[[k, 1]] as usize)
                    .ok_or_else(|| invalid("invalid token role"))?;
                let topology = *TOPOS
                    .get(th[[k, 2]] as usize)
                    .ok_or_else(|| invalid("invalid token topology"))?;
                let local_position = th[[k, 3]] as usize;
                let definition = (th[[k, 4]] >= 0).then(|| th[[k, 4]] as u32);
                let ent = crate::common::features::EntityTokenVec {
                    curr_cost: ed[[k, 4]] as i32,
                    is_own: ed[[k, 8]] != 0,
                    is_resource_card: ed[[k, 9]] != 0,
                    is_exhausted: ed[[k, 10]] != 0,
                    is_face_down_hidden: ed[[k, 13]] != 0,
                    is_on_chain: ed[[k, 14]] != 0,
                    controller_is_own: match ed[[k, 16]] {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    },
                    can_afford: match ed[[k, 23]] {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    },
                    is_prompt_source: ed[[k, 25]] != 0,
                    ..Default::default()
                };
                tokens.push(WorldToken {
                    header: WorldTokenHeader {
                        kind,
                        role,
                        topology,
                        local_position,
                        definition,
                    },
                    entity: ent,
                    event: None,
                });
            }
            for row in q.rows() {
                let k = row[0] as usize;
                if k >= t_start && k < t_start + n {
                    tokens[k - t_start]
                        .entity
                        .quotes
                        .push((row[1] as u32, row[2] as u32));
                }
            }
            for row in aq.rows() {
                let k = row[0] as usize;
                if k >= t_start && k < t_start + n {
                    let v = crate::riftbound::feat4::env::from_wire(&[[0, row[1] as u64, 0, 0]])
                        .ok()
                        .and_then(|s| match s.first() {
                            Some(Symbol::Verb(vb)) => Some(*vb),
                            _ => None,
                        })
                        .unwrap_or(Verb::Activate1);
                    tokens[k - t_start]
                        .entity
                        .activation_quotes
                        .push((v, (row[2] as u32, row[3] as u32)));
                }
            }

            let mut opp_pool = BTreeMap::new();
            for row in opp.rows() {
                if row[0] == f as i64 {
                    opp_pool.insert(row[1] as u32, row[2] as u16);
                }
            }
            let own_pool = own_arr.as_ref().map(|arr| {
                let mut m = BTreeMap::new();
                for row in arr.as_array().rows() {
                    if row[0] == f as i64 {
                        m.insert(row[1] as u32, row[2] as u16);
                    }
                }
                m
            });

            // Public catalog inference of viewer's own registered list when `own_pool` was omitted:
            // match viewer's own Legend + seen own cards against `catalog`.
            let own_legend = tokens.iter().find_map(|t| {
                (t.entity.is_own && t.header.role == EntityRole::Legend)
                    .then_some(t.header.definition)
                    .flatten()
            });
            let mut seen_own = BTreeMap::<u32, u16>::new();
            for t in &tokens {
                if matches!(t.header.kind, TokenKind::Card | TokenKind::ChainItem)
                    && t.entity.is_own
                    && !t.entity.is_resource_card
                    && t.header.role != EntityRole::Legend
                    && let Some(def) = t.header.definition
                {
                    *seen_own.entry(def).or_default() += 1;
                }
            }
            let matched_own_counts = if own_pool.is_none() {
                catalog
                    .iter()
                    .find(|d| {
                        let legend_ok = match own_legend {
                            Some(leg_def) => d.spec.sections.get("legend").is_some_and(|rows| {
                                rows.iter().any(|r| {
                                    id_to_def.get(&r.card_id).map(|c| c.0) == Some(leg_def)
                                })
                            }),
                            None => true,
                        };
                        legend_ok
                            && seen_own.iter().all(|(&def, &cnt)| {
                                d.main_counts
                                    .get(&tcg_core::CardDefId(def))
                                    .copied()
                                    .unwrap_or(0)
                                    >= cnt
                            })
                    })
                    .map(|d| &d.main_counts)
            } else {
                None
            };

            let p0 = PlayerHeaderVec {
                is_own: true,
                available_resources: gp[[2 * f, 7]].max(0) as u32,
                deck_left: gp[[2 * f, 10]].max(0) as u16,
                ..Default::default()
            };
            let p1 = PlayerHeaderVec {
                is_own: false,
                available_resources: gp[[2 * f + 1, 7]].max(0) as u32,
                deck_left: gp[[2 * f + 1, 10]].max(0) as u16,
                ..Default::default()
            };
            let mut relations = RelBitmaskMatrix::new(n);
            relations
                .bits
                .copy_from_slice(&rel[r_start..r_start + n * n]);

            let mut world = UniversalWorldIr {
                abi: FEAT_ABI_VERSION,
                viewer,
                request,
                global: GlobalStateVec::default(),
                players: [p0, p1],
                tokens,
                relations,
                ordered_targets: Vec::new(),
                decklist_visibility: vis,
                opp_pool,
                own_pool,
                syn_bitmask_u16: None,
                syn_entity_scalars: None,
                known_deck_positions: Vec::new(),
                revealed_faces: Vec::new(),
                untrimmed_len,
            };
            let f_paths = decoded_paths.as_ref().map(|v| v[f].as_slice());
            syn.populate(&mut world, matched_own_counts, f_paths);
            all_syn_bits.extend(world.syn_bitmask_u16.unwrap());
            all_scalars.extend(world.syn_entity_scalars.unwrap());
        }

        obs.set_item("syn_bitmask_u16", PyArray1::from_vec(py, all_syn_bits))?;
        obs.set_item(
            "syn_entity_scalars",
            PyArray1::from_vec(py, all_scalars.into_flattened()).reshape([total_tokens, 5])?,
        )?;
        Ok(())
    }
}

#[pyfunction]
#[pyo3(signature=(pack_path, decks_dir, replay_paths, *, base_game_id=0, known_to_viewer=true, fold_equivalent_runes=true, suppress_basic_runes=true, allow_banned=true, skip_forced=false))]
#[allow(clippy::too_many_arguments)]
fn encode_human_replays_feat4<'py>(
    py: Python<'py>,
    pack_path: &str,
    decks_dir: &str,
    replay_paths: Vec<String>,
    base_game_id: u64,
    known_to_viewer: bool,
    fold_equivalent_runes: bool,
    suppress_basic_runes: bool,
    allow_banned: bool,
    skip_forced: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = HumanReplayOptions {
        known_to_viewer,
        fold_equivalent_runes,
        suppress_basic_runes,
        allow_banned,
        skip_forced,
    };
    let batch = py
        .allow_threads(|| {
            let (pack, _) = load_pack_and_decks(Path::new(pack_path), Path::new(decks_dir))?;
            encode_human_replays(pack, &replay_paths, base_game_id, opts)
        })
        .map_err(invalid)?;

    let out = PyDict::new(py);
    let stats = PyDict::new(py);
    stats.set_item("games_ok", batch.stats.games_ok)?;
    stats.set_item("games_full", batch.stats.games_full)?;
    stats.set_item("games_prefix", batch.stats.games_prefix)?;
    stats.set_item("games_err", batch.stats.games_err)?;
    stats.set_item("emitted_frames", batch.stats.emitted_frames)?;
    stats.set_item("v2_rewound_frames", batch.stats.v2_rewound_frames)?;
    stats.set_item("skipped_v2_unmatched", batch.stats.skipped_v2_unmatched)?;
    stats.set_item("skipped_basic_rune", batch.stats.skipped_basic_rune)?;
    stats.set_item("skipped_bridge_decline", batch.stats.skipped_bridge_decline)?;
    stats.set_item("skipped_forced", batch.stats.skipped_forced)?;
    stats.set_item("sample_errors", batch.stats.sample_errors)?;
    out.set_item("stats", stats)?;

    if batch.worlds.is_empty() {
        out.set_item("empty", true)?;
        return Ok(out);
    }
    out.set_item("empty", false)?;
    let refs: Vec<&UniversalWorldIr> = batch.worlds.iter().collect();
    out.set_item("observation", pack_worlds(py, &refs)?)?;
    out.set_item("paths", pack_paths(py, &batch.paths)?)?;
    out.set_item("masks", pack_paths(py, &batch.masks)?)?;
    out.set_item("outcomes", PyArray1::from_vec(py, batch.outcomes))?;
    out.set_item("value_valid", PyArray1::from_vec(py, batch.value_valid))?;
    out.set_item("actors", PyArray1::from_vec(py, batch.actors))?;
    out.set_item("game_ids", PyArray1::from_vec(py, batch.game_ids))?;
    out.set_item("is_forced", PyArray1::from_vec(py, batch.is_forced))?;
    Ok(out)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Feat4EnvPool>()?;
    m.add_function(wrap_pyfunction!(encode_human_replays_feat4, m)?)?;
    let schema = PyDict::new(m.py());
    for &(name, cols) in PackedWorldBatch::COLUMNS {
        schema.set_item(name, cols.to_vec())?;
    }
    schema.set_item("symbols", ["kind", "value", "viewer", "request"])?;
    m.add("FEAT4_COLUMNS", schema)
}
