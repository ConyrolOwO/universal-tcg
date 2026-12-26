//! Public Python wire protocol. A row is identified by (slot, leaf_id).
//! Only Beam results carry paths back. Teacher-forced rows reuse Rust's paths.
use super::{
    belief::PyBelief,
    env::{Feat4EnvPool, LockedPool, pack_paths, pack_worlds},
};
use crate::{
    common::features::mcts::{Evaluation, EvaluationKind, V4SearchBudget},
    riftbound::{
        feat4::{
            belief::{OpponentDeck, WorldAssignment, WorldPlan},
            env::{
                Decision, TransitionBatch, WirePath, from_wire, to_wire,
                transition::Config as TransitionConfig,
            },
            mcts::{self, RiftSearch, SearchInput, Worlds},
        },
        pack_store::LoadedDeck,
    },
    synergy::LoadedSynergySidecar,
};
use numpy::{IntoPyArray, PyArray1, PyArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::{
    collections::BTreeSet,
    path::Path,
    time::{Duration, Instant},
};

type Row = (usize, u64, f32, Vec<f32>, Vec<WirePath>);
type Layout = std::collections::BTreeMap<u8, Vec<Option<u32>>>;
type SearchTrace = Vec<(
    usize,
    Vec<crate::common::features::mcts::TraceNode<WirePath>>,
)>;
type ConditionalTrace = Vec<(usize, Vec<(usize, usize, usize, u32)>)>;

fn bad(reason: impl ToString) -> PyErr {
    PyValueError::new_err(reason.to_string())
}
fn budget(options: Option<&Bound<'_, PyDict>>) -> PyResult<V4SearchBudget> {
    let mut b = V4SearchBudget::default();
    if let Some(options) = options {
        macro_rules! parse {
            ($($field:ident),+) => {
                for (key,v) in options.iter(){
                    match key.extract::<String>()?.as_str(){
                        $(stringify!($field)=>b.$field=v.extract()?,)+
                        other=>return Err(bad(format!("unknown V4 budget parameter {other}"))),
                    }
                }
            }
        }
        parse!(
            fast_pass,
            split_visits,
            adapt_steps,
            stage_quota,
            review_top_k,
            review_rounds,
            guard_ms,
            parallel_worlds,
            unified_fold,
            skip_forced,
            exploration,
            first_budget,
            local_parameters,
            pass_extension,
            sims_per_world,
            max_depth,
            quiescence_depth,
            deadline_ms,
            k_enum,
            force_beam,
            b0,
            b_max,
            c_pw,
            alpha,
            z_min,
            protect_responses,
            c_puct,
            risk_lambda,
            root_gumbel_scale,
            synergy_continuation,
            synergy_quota,
            synergy_dfs_proposal
        );
    }
    b.validate().map_err(bad)?;
    Ok(b)
}
fn plan<'a>(
    pool: &'a LockedPool<'_>,
    slot: usize,
    hypothesis: Option<usize>,
) -> PyResult<WorldPlan<'a, 'static>> {
    let r = pool.root(slot)?;
    let opponent = match (r.decks, hypothesis) {
        (Some(decks), None) => {
            OpponentDeck::KnownToViewer(decks[1 - usize::from(r.request.actor.index())])
        }
        (None, Some(index)) => OpponentDeck::UnknownToViewer(Some(pool.deck(index)?)),
        (Some(_), Some(_)) => return Err(bad("cannot replace a public decklist")),
        _ => return Err(bad("closed-list belief requires a sampled legal deck")),
    };
    WorldPlan::new(
        r.session,
        r.request,
        r.pack,
        r.first,
        r.history.for_viewer(r.request.actor),
        r.own,
        opponent,
    )
    .map_err(bad)
}

/// Batch one or more active post-mulligan requests. All nested input lists
/// follow slots, then worlds. Assignments are zone -> full ordered definition IDs.
#[pyclass(name = "Feat4MctsBatchSearch")]
struct PySearch {
    searches: std::sync::Mutex<Vec<(usize, RiftSearch)>>,
    transition: Option<TransitionConfig>,
}

impl PySearch {
    fn inner(&mut self) -> PyResult<&mut Vec<(usize, RiftSearch)>> {
        self.searches
            .get_mut()
            .map_err(|_| bad("poisoned search state"))
    }
}
#[pymethods]
impl PySearch {
    #[new]
    #[pyo3(signature=(pool,slots,*,num_worlds=16,seed=0,options=None,assignments=None,weights=None,hypotheses=None,elapsed_us=0,synergy_sidecar=None,synergy_permute_seed=None,exact_world=false,enable_transition=false,hypothesis_specs=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        pool: &Feat4EnvPool,
        slots: Vec<usize>,
        num_worlds: usize,
        seed: u64,
        options: Option<&Bound<'_, PyDict>>,
        assignments: Option<Vec<Vec<WorldAssignment>>>,
        weights: Option<Vec<Vec<f32>>>,
        hypotheses: Option<Vec<Vec<usize>>>,
        elapsed_us: u64,
        synergy_sidecar: Option<String>,
        synergy_permute_seed: Option<u64>,
        exact_world: bool,
        enable_transition: bool,
        hypothesis_specs: Option<Vec<Vec<String>>>,
    ) -> PyResult<Self> {
        let started = Instant::now();
        let mut budget = budget(options)?;
        if synergy_permute_seed.is_some() && synergy_sidecar.is_none() {
            return Err(bad("synergy_permute_seed requires synergy_sidecar"));
        }
        if hypotheses.is_some() && hypothesis_specs.is_some() {
            return Err(bad(
                "hypotheses and hypothesis_specs are mutually exclusive",
            ));
        }
        if exact_world
            && (assignments.is_some()
                || weights.is_some()
                || hypotheses.is_some()
                || hypothesis_specs.is_some())
        {
            return Err(bad(
                "exact_world=True cannot be combined with assignments, weights, hypotheses, or hypothesis_specs",
            ));
        }
        if slots.is_empty()
            || slots.iter().collect::<BTreeSet<_>>().len() != slots.len()
            || [
                assignments.as_ref().map(Vec::len),
                weights.as_ref().map(Vec::len),
                hypotheses.as_ref().map(Vec::len),
                hypothesis_specs.as_ref().map(Vec::len),
            ]
            .into_iter()
            .flatten()
            .any(|n| n != slots.len())
        {
            return Err(bad("expected unique slots and one input group per slot"));
        }
        let pool = pool.lock()?;
        let (fold, skip) = pool.search_defaults();
        if skip {
            if !options
                .map(|o| o.contains("skip_forced"))
                .transpose()?
                .unwrap_or(false)
            {
                budget.skip_forced = true;
            }
            if !options
                .map(|o| o.contains("unified_fold"))
                .transpose()?
                .unwrap_or(false)
            {
                budget.unified_fold = fold;
            }
        }
        let mut searches = Vec::new();
        let mut loaded_synergy = None;
        let mut transition_cfg = if enable_transition {
            pool.transition_config()
        } else {
            None
        };
        for (i, slot) in slots.into_iter().enumerate() {
            let (root, exact_decks) = if exact_world {
                let (r, decks) = pool.root_exact(slot)?;
                (r, Some(decks))
            } else {
                (pool.root(slot)?, None)
            };
            if enable_transition && transition_cfg.is_none() {
                transition_cfg =
                    Some(TransitionConfig::new(root.pack, Default::default()).map_err(bad)?);
            }
            if loaded_synergy.is_none()
                && let Some(ref sidecar_path) = synergy_sidecar
            {
                loaded_synergy = Some(
                    LoadedSynergySidecar::load_cached_for_pack(
                        Path::new(sidecar_path),
                        root.pack,
                        synergy_permute_seed,
                    )
                    .map_err(bad)?,
                );
            }
            if let Some(seat_decks) = exact_decks {
                let input = SearchInput {
                    worlds: Worlds::ExactCurrent,
                    budget: budget.clone(),
                    weights: None,
                    seed: seed.wrapping_add(slot as u64),
                    hypotheses: None,
                    elapsed: Duration::from_micros(elapsed_us).saturating_add(started.elapsed()),
                    synergy: loaded_synergy.clone(),
                };
                searches.push((
                    slot,
                    mcts::start_exact(root, seat_decks, input).map_err(bad)?,
                ));
            } else {
                let owned_hypotheses: Option<Vec<LoadedDeck>> = hypothesis_specs
                    .as_ref()
                    .map(|rows| {
                        rows[i]
                            .iter()
                            .enumerate()
                            .map(|(w, raw)| {
                                mcts::parse_hypothesis_deck(
                                    root.pack,
                                    raw,
                                    &format!("hypothesis-s{slot}-w{w}"),
                                )
                            })
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .transpose()
                    .map_err(bad)?;
                let decks: Option<Vec<&LoadedDeck>> = if let Some(ref owned) = owned_hypotheses {
                    Some(owned.iter().collect())
                } else {
                    hypotheses
                        .as_ref()
                        .map(|rows| {
                            rows[i]
                                .iter()
                                .map(|&id| pool.deck(id))
                                .collect::<PyResult<_>>()
                        })
                        .transpose()?
                };
                let input = SearchInput {
                    worlds: assignments
                        .as_ref()
                        .map_or(Worlds::Sampled(num_worlds), |a| Worlds::Explicit(&a[i])),
                    budget: budget.clone(),
                    weights: weights.as_ref().map(|rows| rows[i].as_slice()),
                    seed: seed.wrapping_add(slot as u64),
                    hypotheses: decks.as_deref(),
                    elapsed: Duration::from_micros(elapsed_us).saturating_add(started.elapsed()),
                    synergy: loaded_synergy.clone(),
                };
                searches.push((slot, mcts::start(root, input).map_err(bad)?));
            }
        }
        Ok(Self {
            searches: std::sync::Mutex::new(searches),
            transition: transition_cfg,
        })
    }

    /// Returns the stepwise Belief and public slot layout. None denotes a free slot.
    #[staticmethod]
    #[pyo3(signature=(pool,slot,hypothesis=None))]
    fn belief_plan(
        pool: &Feat4EnvPool,
        slot: usize,
        hypothesis: Option<usize>,
    ) -> PyResult<(PyBelief, Layout)> {
        let pool = pool.lock()?;
        let p = plan(&pool, slot, hypothesis)?;
        let spec = p.spec();
        // A copied token can look identical to a physical card in the frozen graph.
        // Use only the viewer-authorized deck, never the hidden list or a hypothesis.
        let root = pool.root(slot)?;
        let totals = root
            .decks
            .map(|decks| {
                let deck = decks[1 - usize::from(root.request.actor.index())];
                spec.card_ids()
                    .iter()
                    .map(|&id| {
                        deck.main_counts
                            .get(&tcg_core::CardDefId(id))
                            .copied()
                            .ok_or_else(|| bad("public belief card missing from deck"))
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        Ok((PyBelief(spec, totals), p.layout()))
    }
    /// Bind explicit AR results in top-to-bottom order without resampling them.
    #[staticmethod]
    #[pyo3(signature=(pool,slot,concealed,hand,deck,*,seed=0,hypothesis=None))]
    fn materialize(
        pool: &Feat4EnvPool,
        slot: usize,
        concealed: Vec<u32>,
        hand: Vec<u32>,
        deck: Vec<u32>,
        seed: u64,
        hypothesis: Option<usize>,
    ) -> PyResult<WorldAssignment> {
        plan(&pool.lock()?, slot, hypothesis)?
            .materialize(&concealed, &hand, &deck, seed)
            .map_err(bad)
    }
    #[staticmethod]
    #[pyo3(signature=(pool,slot,seed,hypothesis=None))]
    fn sample_world(
        pool: &Feat4EnvPool,
        slot: usize,
        seed: u64,
        hypothesis: Option<usize>,
    ) -> PyResult<WorldAssignment> {
        plan(&pool.lock()?, slot, hypothesis)?
            .sample(seed)
            .map_err(bad)
    }

    /// Rows contain (slot, id, kind, width, depth, world index or None).
    /// sequence_offsets index teacher-forcing paths. masks has one path per
    /// symbol of the flattened teacher-forcing paths, including STOP.
    fn observe_leaves<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut frames = Vec::new();
        let mut times = Vec::new();
        let mut meta = Vec::new();
        let mut paths = vec![];
        let mut protected = vec![];
        let mut masks = vec![];
        let mut offsets = vec![0u64];
        let mut protected_offsets = vec![0u64];
        let transition_cfg = self.transition;
        let mut transition_batch = transition_cfg.map(|_| TransitionBatch::default());
        for (slot, s) in self.inner()? {
            if !s.begin_wave() {
                continue;
            }
            let started = Instant::now();
            for q in s.leaves() {
                let kind = match q.kind {
                    EvaluationKind::Enumerate => "enumerate",
                    EvaluationKind::Beam => "beam",
                    EvaluationKind::Protected => "protected",
                };
                let width = if q.kind == EvaluationKind::Protected {
                    q.sequences.len()
                } else {
                    q.width
                };
                meta.push((*slot, q.id, kind, width, q.depth, q.world_index));
                frames.push(q.world.as_ref());
                if !q.sequences.is_empty() {
                    let pos = s.position(q.id).map_err(bad)?;
                    let codec = pos.codec().map_err(bad)?;
                    for path in &q.sequences {
                        for k in 0..path.len() {
                            masks.push(codec.mask(&path[..k]))
                        }
                    }
                    if let (Some(cfg), Some(t_batch)) = (transition_cfg, transition_batch.as_mut())
                    {
                        let rows = if q.kind == EvaluationKind::Enumerate
                            && cfg.accepts(q.sequences.len())
                        {
                            let (sess, req) = pos.session_and_request();
                            let dec = Decision::Main(codec);
                            cfg.evaluate(pos.pack(), sess, req, &dec, &q.sequences).ok()
                        } else {
                            None
                        };
                        t_batch.push(rows, q.sequences.len());
                    }
                } else if let Some(t_batch) = transition_batch.as_mut() {
                    t_batch.push(None, 0);
                }
                paths.extend_from_slice(&q.sequences);
                offsets.push(paths.len() as u64);
                protected.extend_from_slice(&q.protected);
                protected_offsets.push(protected.len() as u64);
            }
            times.push((*slot, started.elapsed()));
        }
        let packing = Instant::now();
        let out = PyDict::new(py);
        out.set_item("rows", meta)?;
        out.set_item("observation", pack_worlds(py, &frames)?)?;
        out.set_item("sequences", pack_paths(py, &paths)?)?;
        out.set_item("sequence_offsets", offsets.into_pyarray(py))?;
        out.set_item("protected", pack_paths(py, &protected)?)?;
        out.set_item("protected_offsets", protected_offsets.into_pyarray(py))?;
        out.set_item("masks", pack_paths(py, &masks)?)?;
        if let Some(sidecar) = transition_batch {
            let rows = sidecar.features.len();
            out.set_item(
                "transition_feat",
                PyArray1::from_vec(py, sidecar.features.into_flattened()).reshape([rows, 28])?,
            )?;
            out.set_item("trans_valid", PyArray1::from_vec(py, sidecar.valid))?;
        }
        let packed = packing.elapsed();
        for (slot, s) in self.inner()? {
            if let Some((_, elapsed)) = times.iter().find(|(k, _)| *k == *slot) {
                s.record_encoding(*elapsed + packed)
            }
        }
        Ok(out)
    }
    /// One native continuation mask per Beam prefix on this row.
    fn prefix_masks<'py>(
        &mut self,
        py: Python<'py>,
        slot: usize,
        id: u64,
        prefixes: Vec<WirePath>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (_, s) = self
            .inner()?
            .iter_mut()
            .find(|(k, _)| *k == slot)
            .ok_or_else(|| bad("unknown search slot"))?;
        if s.expired() {
            return Err(bad("search deadline reached"));
        }
        let begin = Instant::now();
        let codec = s.position(id).map_err(bad)?.codec().map_err(bad)?;
        let masks = prefixes
            .iter()
            .map(|p| from_wire(p).map(|path| codec.mask(&path)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(bad)?;
        let out = pack_paths(py, &masks)?;
        s.record_encoding(begin.elapsed());
        Ok(out)
    }

    /// (slot, id, acting-seat value, joint log probabilities, Beam paths).
    /// Pass [] as the last field for enumerate and protected rows.
    fn apply_leaf_evaluations(&mut self, py: Python<'_>, rows: Vec<Row>) -> PyResult<bool> {
        let mut it = rows.into_iter();
        let mut batches = Vec::new();
        for (slot, s) in self.inner()? {
            let mut evals = vec![];
            for q in s.leaves() {
                let (k, id, value, logp, paths) =
                    it.next().ok_or_else(|| bad("incomplete wave"))?;
                if *slot != k || id != q.id {
                    return Err(bad("stale or reordered wave"));
                }
                let actions = if q.kind == EvaluationKind::Beam {
                    paths
                        .iter()
                        .map(|p| from_wire(p))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(bad)?
                } else if paths.is_empty() {
                    q.sequences.clone()
                } else {
                    return Err(bad("unexpected teacher-forcing paths"));
                };
                if actions.len() != logp.len() {
                    return Err(bad("one joint score per sequence required"));
                }
                evals.push(Evaluation {
                    id,
                    value,
                    scores: actions.into_iter().zip(logp).collect(),
                })
            }
            batches.push(evals);
        }
        if it.next().is_some() {
            return Err(bad("extra wave rows"));
        }
        let searches = self.inner()?;
        py.allow_threads(|| {
            let mut prepared = Vec::new();
            for ((_, s), evals) in searches.iter_mut().zip(batches) {
                prepared.push(if evals.is_empty() {
                    None
                } else {
                    Some(s.prepare(evals)?)
                });
            }
            for ((_, s), updates) in searches.iter_mut().zip(prepared) {
                if let Some(updates) = updates {
                    s.commit(updates)?
                }
            }
            Ok::<(), String>(())
        })
        .map_err(bad)?;
        self.is_done()
    }
    fn is_done(&mut self) -> PyResult<bool> {
        Ok(self.inner()?.iter_mut().all(|(_, s)| s.check_stop()))
    }
    /// Offline verification on the sampled branch, after voting. Only the root seat's
    /// own projection is available. Traversal statistics stay separate from inference.
    fn diagnostic_positions<'py>(
        &mut self,
        py: Python<'py>,
        slot: usize,
        world: usize,
        node_ids: Vec<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (_, s) = self
            .inner()?
            .iter_mut()
            .find(|(k, _)| *k == slot)
            .ok_or_else(|| bad("unknown slot"))?;
        if !s.check_stop() {
            return Err(bad("search still needs evaluations"));
        }
        let observations = node_ids
            .into_iter()
            .map(|id| {
                let pos = s
                    .diagnostic_position(world, id)
                    .ok_or_else(|| bad("invalid node or seat"))?;
                Ok(pos.codec().map_err(bad)?.world)
            })
            .collect::<PyResult<Vec<_>>>()?;
        pack_worlds(py, &observations.iter().collect::<Vec<_>>())
    }
    fn diagnostic_tree(&mut self) -> PyResult<SearchTrace> {
        let searches = self.inner()?;
        if !searches.iter_mut().all(|(_, s)| s.check_stop()) {
            return Err(bad("tree diagnostics require a completed search"));
        }
        Ok(searches
            .iter()
            .map(|(slot, s)| (*slot, s.diagnostic_tree(|p| to_wire(p))))
            .collect())
    }
    fn diagnostic_g0(&mut self) -> PyResult<ConditionalTrace> {
        let searches = self.inner()?;
        if !searches.iter_mut().all(|(_, s)| s.check_stop()) {
            return Err(bad("search still active"));
        }
        Ok(searches
            .iter()
            .map(|(slot, s)| (*slot, s.conditional_edges()))
            .collect())
    }
    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner()?
            .iter_mut()
            .map(|(slot, s)| {
                let result = s.finish().map_err(bad)?;
                let d = PyDict::new(py);
                d.set_item("slot", *slot)?;
                d.set_item("best_action", result.best_action.map(|path| to_wire(&path)))?;
                d.set_item(
                    "original_action",
                    result.original_action.map(|path| to_wire(&path)),
                )?;
                d.set_item("reviewed", result.reviewed)?;
                d.set_item("actions", pack_paths(py, &result.actions)?)?;
                d.set_item("log_pi", result.log_pi.into_pyarray(py))?;
                d.set_item("prior", result.prior.into_pyarray(py))?;
                d.set_item("improved_policy", result.improved_policy.into_pyarray(py))?;
                d.set_item("q_means", result.q_means.into_pyarray(py))?;
                d.set_item("q_stds", result.q_stds.into_pyarray(py))?;
                d.set_item("per_world_visits", result.per_world_visits)?;
                d.set_item("per_world_q", result.per_world_q)?;
                let t = result.telemetry;
                d.set_item("fast_pass_steps", t.fast_pass_steps)?;
                d.set_item("verified", s.verified())?;
                if s.split_visits() {
                    for (prefix, paired) in [("probe", false), ("review", true)] {
                        let (counts, q) = s.accounts(paired);
                        d.set_item(format!("per_world_{prefix}_visits"), counts)?;
                        d.set_item(format!("per_world_{prefix}_q"), q)?;
                    }
                }
                d.set_item("response_reviews", s.responses())?;
                d.set_item("fast_pass_us", t.fast_pass_us)?;
                d.set_item("review_sims", t.review_sims)?;
                d.set_item("review_pairs", t.review_pairs)?;
                d.set_item("vote_us", t.vote_us)?;
                d.set_item("guarded", t.guarded)?;
                d.set_item("native_legal_action_count", t.native_legal_action_count)?;
                d.set_item("native_count_exact", t.native_count_exact)?;
                d.set_item("is_forced_single_action", t.is_forced_single_action)?;
                d.set_item("is_searchable_request", t.is_searchable_request)?;
                d.set_item("reached_target_sims", t.reached_target_sims)?;
                d.set_item("timed_out", t.timed_out)?;
                d.set_item("z_union_mass", t.z_union_mass)?;
                d.set_item("widening_count", t.widening_count)?;
                d.set_item("protected_rescore_count", t.protected_rescore_count)?;
                d.set_item("quiescence_steps", t.quiescence_steps)?;
                d.set_item("completed_sims", t.completed_sims)?;
                d.set_item("worlds_validated", t.worlds_validated)?;
                d.set_item("world_validate_us", t.world_validate_us)?;
                d.set_item("encode_us", t.encode_us)?;
                d.set_item("tree_advance_us", t.tree_advance_us)?;
                d.set_item("total_us", t.total_us)?;
                Ok(d)
            })
            .collect()
    }
}
pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySearch>()
}
