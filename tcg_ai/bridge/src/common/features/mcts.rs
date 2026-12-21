//! Wave-driven two-player search. Policy probabilities are always joint sequence
//! probabilities. Estimates belong to the acting seat, not to alternating plies.
use super::UniversalWorldIr;
use crate::common::mcts::{SearchBudget, aggregate_cross_world_votes, sample_gumbel};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::{Duration, Instant},
};
use tcg_core::random::Xoshiro256PlusPlus;
mod exploration;
mod g0;
#[cfg(feature = "python")]
pub(crate) use exploration::TraceNode;
use g0::{Clock, Frontier, Review};
#[cfg(test)]
mod guess;

#[derive(Clone, Debug)]
pub struct V4SearchBudget {
    pub fast_pass: u8,
    pub split_visits: bool,
    pub adapt_steps: u8,
    pub stage_quota: u32,
    pub review_top_k: usize,
    pub review_rounds: u32,
    pub guard_ms: u64,
    pub parallel_worlds: bool,
    pub unified_fold: bool,
    pub skip_forced: bool,
    pub exploration: String,
    pub first_budget: usize,
    pub local_parameters: bool,
    pub pass_extension: bool,
    pub sims_per_world: u32,
    pub max_depth: u16,
    pub quiescence_depth: u8,
    pub deadline_ms: u64,
    pub k_enum: usize,
    pub force_beam: bool,
    pub b0: usize,
    pub b_max: usize,
    pub c_pw: f32,
    pub alpha: f32,
    pub z_min: f32,
    pub protect_responses: bool,
    pub c_puct: f32,
    pub risk_lambda: f32,
    /// Exploration affects selection only, never the model mass or reported priors.
    pub root_gumbel_scale: f32,
    /// Stage 1A.2 E4: opt-in synergy-guided same-turn continuation ordering & quota protection.
    pub synergy_continuation: bool,
    /// Stage 1A.2 E4: depth-decayed high-tier synergy slots reserved inside `first_budget` (0 = auto/full sort).
    pub synergy_quota: usize,
    /// Stage 1A.2 E4: opt-in root bounded synergy chain proposal (`<= 4` hops) prioritizing multi-hop starters.
    pub synergy_dfs_proposal: bool,
}
impl Default for V4SearchBudget {
    fn default() -> Self {
        Self {
            fast_pass: 0,
            split_visits: false,
            adapt_steps: 0,
            stage_quota: 0,
            review_top_k: 0,
            review_rounds: 0,
            guard_ms: 0,
            parallel_worlds: false,
            unified_fold: false,
            skip_forced: false,
            exploration: String::new(),
            first_budget: 12,
            local_parameters: false,
            pass_extension: false,
            sims_per_world: 64,
            max_depth: 64,
            quiescence_depth: 0,
            deadline_ms: 2000,
            k_enum: 64,
            force_beam: false,
            b0: 4,
            b_max: 64,
            c_pw: 1.,
            alpha: 0.5,
            z_min: 0.0,
            protect_responses: false,
            c_puct: 1.5,
            risk_lambda: 0.05,
            root_gumbel_scale: 0.,
            synergy_continuation: false,
            synergy_quota: 0,
            synergy_dfs_proposal: false,
        }
    }
}
impl V4SearchBudget {
    pub fn validate(&self) -> Result<(), String> {
        if self.fast_pass > 16
            || self.adapt_steps > 64
            || self.review_top_k > 8
            || self.guard_ms >= self.deadline_ms && self.guard_ms != 0
            || (self.review_top_k == 0) != (self.review_rounds == 0)
            || self.review_top_k == 1
            || u64::from(self.stage_quota)
                + self.review_top_k as u64 * u64::from(self.review_rounds)
                > u64::from(self.sims_per_world)
        {
            return Err("invalid G0 probe, quota, vote or timing limits".into());
        }
        if !matches!(
            self.exploration.as_str(),
            "" | "puct" | "first_visit" | "gumbel_sh"
        ) || self.first_budget > 64
            || self.synergy_quota > 64
        {
            return Err("unknown exploration mode or first_budget > 64".into());
        }
        if self.max_depth == 0
            || self.sims_per_world == 0
            || self.b0 == 0
            || self.b_max < self.b0
            || !(0.0..=1.0).contains(&self.z_min)
            || !(0.0..=1.0).contains(&self.alpha)
            || [
                self.c_pw,
                self.c_puct,
                self.risk_lambda,
                self.root_gumbel_scale,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.)
        {
            return Err("invalid V4 search budget".into());
        }
        Ok(())
    }
    fn width(&self, n: u32) -> usize {
        self.b_max.min(
            self.b0
                .saturating_add((self.c_pw * (n as f32).powf(self.alpha)).floor() as usize),
        )
    }
}

pub struct Projection<A> {
    pub world: UniversalWorldIr,
    pub actions: Vec<A>,
    pub protected: Vec<A>,
    /// Exact count, or a certified lower bound with at least two leaves.
    pub count: usize,
    pub exact: bool,
}
pub enum Successor<P> {
    Play(P),
    Winner(u8),
}
pub trait Position: Sized + Send {
    type Action: Clone + Ord + Send + Sync;
    fn main_turn(&self) -> Option<u32> {
        None
    }
    fn turn_number(&self) -> Option<u32> {
        self.main_turn()
    }
    fn action_public_card_defs(&self, _action: &Self::Action) -> Vec<u32> {
        Vec::new()
    }
    fn synergy_continuation_tier(
        &self,
        _acted_this_turn: &[u32],
        _action: &Self::Action,
    ) -> (u8, bool) {
        (0, false)
    }
    fn synergy_root_proposal_depth(&self, _action: &Self::Action) -> u8 {
        0
    }
    fn synergy_dedup_key(&self, _action: &Self::Action) -> Option<(u8, u32)> {
        None
    }
    fn response(&self) -> bool {
        false
    }
    fn information_changed(&self, _next: &Self) -> bool {
        false
    }
    fn public_margin(&self) -> i32 {
        0
    }
    fn mobility(&self, _a: &Self::Action) -> bool {
        false
    }
    fn tactical_key(&self, _: &Self::Action) -> Option<(u8, usize)> {
        None
    }
    fn local_parameter(&self) -> bool {
        false
    }
    fn review_parameter(&self) -> bool {
        self.local_parameter()
    }
    fn proposal_parameter(&self) -> bool {
        self.review_parameter()
    }
    fn pass_action(&self, _: &Self::Action) -> bool {
        false
    }
    fn end_turn(&self, _: &Self::Action) -> bool {
        false
    }
    fn actor(&self) -> u8;
    fn project(
        &self,
        limit: usize,
        protect_responses: bool,
        deadline: Instant,
    ) -> Result<Projection<Self::Action>, String>;
    fn check_actions(&self, actions: &[(Self::Action, f32)]) -> Result<(), String>;
    fn advance(&self, action: &Self::Action) -> Result<Successor<Self>, String>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvaluationKind {
    Enumerate,
    Beam,
    Protected,
}
/// One row per pending leaf. Root rows are shared by all determinizations.
pub struct Leaf<A> {
    pub id: u64,
    pub kind: EvaluationKind,
    pub world: Arc<UniversalWorldIr>,
    pub width: usize,
    pub sequences: Vec<A>,
    pub protected: Vec<A>,
    pub depth: usize,
    pub world_index: Option<usize>,
}
pub struct Evaluation<A> {
    pub id: u64,
    pub value: f32,
    pub scores: Vec<(A, f32)>,
}
#[derive(Default, Clone, Debug, serde::Serialize)]
pub struct Telemetry {
    pub fast_pass_steps: u64,
    pub fast_pass_us: u64,
    pub review_sims: u64,
    pub review_pairs: u64,
    pub vote_us: u64,
    pub guarded: bool,
    pub native_legal_action_count: usize,
    pub native_count_exact: bool,
    pub is_forced_single_action: bool,
    pub is_searchable_request: bool,
    pub reached_target_sims: bool,
    pub timed_out: bool,
    pub z_union_mass: f32,
    pub widening_count: u32,
    pub protected_rescore_count: u32,
    pub quiescence_steps: u64,
    pub completed_sims: u64,
    pub worlds_validated: usize,
    pub world_validate_us: u64,
    pub encode_us: u64,
    pub tree_advance_us: u64,
    pub total_us: u64,
}
impl Telemetry {
    fn record_count(&mut self, count: usize, exact: bool) {
        self.native_legal_action_count = count;
        self.native_count_exact = exact;
        self.is_forced_single_action = count == 1;
        self.is_searchable_request = count >= 2;
    }
    // A deadline can truncate a later projection to only two leaves.
    // Widening may certify the original bound, but never reclassify the root.
    fn refine_count(&mut self, count: usize, exact: bool) {
        if exact && !self.native_count_exact && count >= self.native_legal_action_count {
            self.native_legal_action_count = count;
            self.native_count_exact = true;
        }
    }
}

pub struct SearchOutput<A> {
    pub original_action: Option<A>,
    pub reviewed: bool,
    pub best_action: Option<A>,
    pub actions: Vec<A>,
    pub prior: Vec<f32>,
    pub log_pi: Vec<f32>,
    pub improved_policy: Vec<f32>,
    pub q_means: Vec<f32>,
    pub q_stds: Vec<f32>,
    pub per_world_visits: Vec<Vec<u32>>,
    pub per_world_q: Vec<Vec<f32>>,
    pub telemetry: Telemetry,
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Child {
    Node(usize),
    Winner(u8),
}
#[derive(Clone, Debug, Default)]
struct Edge {
    probe: g0::Returns,
    paired: g0::Returns,
    conditional: u32,
    first: u64,
    log_pi: f32,
    prior: f32,
    visits: u32,
    value_sum: f64,
    child: Option<Child>,
    // Sampled once per admitted root edge and world. Keep the scaled logit
    // in f64 so even a very large finite f32 scale stays finite.
    gumbel_logit: f64,
    exploration_prior: f32,
}
impl Edge {
    fn traversals(&self) -> u32 {
        self.visits + self.probe.n + self.paired.n
    }
    fn q(&self, default: f32) -> f32 {
        if self.visits == 0 {
            default
        } else {
            (self.value_sum / f64::from(self.visits)) as f32
        }
    }
}

struct Policy<A> {
    edges: BTreeMap<A, Edge>,
    z: f32,
    beam_width: usize,
    exhausted: bool,
}
impl<A: Clone + Ord> Policy<A> {
    fn new() -> Self {
        Self {
            edges: BTreeMap::new(),
            z: 0.,
            beam_width: 0,
            exhausted: false,
        }
    }
    fn next_width(&self, b: &V4SearchBudget, visits: u32) -> Option<usize> {
        if self.exhausted || self.beam_width >= b.b_max {
            return None;
        }
        let mut next = b.width(visits);
        if self.z < b.z_min {
            next = next.max(self.beam_width.saturating_mul(2)).min(b.b_max)
        }
        (next > self.beam_width).then_some(next)
    }
    /// Prepare the union before changing any simulation. Retaining the original
    /// joint scores makes a widening request independent of its return order.
    fn union(&self, scores: &[(A, f32)], total: Option<usize>) -> Result<Union<A>, String> {
        let mut logits: BTreeMap<_, _> = self
            .edges
            .iter()
            .map(|(a, e)| (a.clone(), e.log_pi))
            .collect();
        for (a, logp) in scores {
            if !logp.is_finite() || *logp > 0. {
                return Err("invalid joint log probability".into());
            }
            let old = logits.entry(a.clone()).or_insert(*logp);
            if (*old - *logp).abs() > 1e-5 {
                return Err("inconsistent joint score for admitted action".into());
            }
        }
        let max = logits
            .values()
            .copied()
            .reduce(f32::max)
            .ok_or("empty policy")?;
        let exp = |x: f32| (f64::from(x) - f64::from(max)).exp();
        let denom: f64 = logits.values().map(|&x| exp(x)).sum();
        let z = f64::from(max).exp() * denom;
        let exhausted = total == Some(logits.len());
        if z > 1.00001
            || (exhausted && (1. - z).abs() > 1e-5)
            || total.is_some_and(|n| logits.len() > n)
        {
            return Err("joint scores do not describe the native probability mass".into());
        }
        Ok(Union {
            z: z.min(1.) as f32,
            exhausted,
            entries: logits
                .into_iter()
                .map(|(a, l)| (a, l, (exp(l) / denom) as f32))
                .collect(),
        })
    }
    fn install(
        &mut self,
        union: &Union<A>,
        width: usize,
        mut noise: Option<(f32, &mut Xoshiro256PlusPlus)>,
    ) {
        for (a, logp, prior) in &union.entries {
            let edge = self.edges.entry(a.clone()).or_insert_with(|| Edge {
                first: 0,
                gumbel_logit: noise.as_mut().map_or(0., |(scale, rng)| {
                    f64::from(*scale) * f64::from(sample_gumbel(*rng))
                }),
                ..Default::default()
            });
            edge.log_pi = *logp;
            edge.prior = *prior;
            edge.exploration_prior = *prior;
        }
        if noise.is_some() {
            // Only admission changes the sibling set. Cache the full union's
            // softmax here so PUCT visits never resample or renormalize it.
            let logit = |e: &Edge| f64::from(e.log_pi) + e.gumbel_logit;
            let peak = self
                .edges
                .values()
                .map(logit)
                .fold(f64::NEG_INFINITY, f64::max);
            let weight = |e: &Edge| (logit(e) - peak).exp();
            let sum: f64 = self.edges.values().map(weight).sum();
            for edge in self.edges.values_mut() {
                edge.exploration_prior = (weight(edge) / sum) as f32;
            }
        }
        self.z = union.z;
        self.exhausted = union.exhausted;
        self.beam_width = width;
    }
}
struct Union<A> {
    entries: Vec<(A, f32, f32)>,
    z: f32,
    exhausted: bool,
}

struct Node<P: Position> {
    deferred: bool,
    auto: bool,
    explore: Option<Box<exploration::Schedule<P::Action>>>,
    state: Box<P>,
    policy: Policy<P::Action>,
    visits: u32,
    value: f32,
    noisy: bool,
}
impl<P: Position> Node<P> {
    fn new(state: P) -> Self {
        Self {
            deferred: false,
            auto: false,
            explore: None,
            state: Box::new(state),
            policy: Policy::new(),
            visits: 0,
            value: 0.,
            noisy: false,
        }
    }
    fn select(&self, b: &V4SearchBudget, greedy: bool) -> P::Action {
        let n = if b.split_visits {
            self.policy.edges.values().map(|e| e.visits).sum()
        } else {
            self.visits
        };
        let scale = b.c_puct * ((n as f32) + 1.).sqrt();
        let score = |e: &Edge| {
            if greedy {
                e.log_pi
            } else {
                e.q(self.value) + scale * e.exploration_prior / (1. + e.visits as f32)
            }
        };
        self.policy
            .edges
            .iter()
            .max_by(|a, b| score(a.1).total_cmp(&score(b.1)).then_with(|| b.0.cmp(a.0)))
            .unwrap()
            .0
            .clone()
    }
}
struct Tree<P: Position> {
    g0: Frontier<P::Action>,
    simulation: u64,
    skipped: usize,
    nodes: Vec<Node<P>>,
    cursor: usize,
    path: Vec<(usize, P::Action)>,
    /// None while descending, Some(remaining) after reaching a fresh leaf.
    quiet: Option<u8>,
    rng: Xoshiro256PlusPlus,
}
impl<P: Position> Tree<P> {
    fn new(position: P, seed: u64) -> Self {
        Self {
            g0: Frontier::new(seed),
            skipped: 0,
            simulation: 0,
            nodes: vec![Node::new(position)],
            cursor: 0,
            path: Vec::new(),
            quiet: None,
            rng: Xoshiro256PlusPlus::from_seed(seed),
        }
    }
    pub(super) fn acted_on_path(
        nodes: &[Node<P>],
        path: &[(usize, P::Action)],
        target_node: usize,
    ) -> Vec<u32> {
        let curr = &nodes[target_node].state;
        let Some(turn) = curr.turn_number() else {
            return Vec::new();
        };
        let actor = curr.actor();
        let mut acted = Vec::new();
        for (anc_id, act) in path {
            let anc = &nodes[*anc_id].state;
            if anc.actor() != actor || anc.turn_number() != Some(turn) {
                continue;
            }
            if anc.pass_action(act) || anc.end_turn(act) {
                continue;
            }
            for def in anc.action_public_card_defs(act) {
                if !acted.contains(&def) {
                    acted.push(def);
                }
            }
        }
        acted
    }

    fn backup(&mut self, seat: u8, value: f32) {
        let account = self.g0.account();
        self.finish_probe(seat, value);
        for (id, key) in self.path.drain(..) {
            let parent = &mut self.nodes[id];
            let sign = if parent.state.actor() == seat {
                1.
            } else {
                -1.
            };
            let edge = parent.policy.edges.get_mut(&key).unwrap();
            let v = sign * f64::from(value);
            match account {
                g0::Account::Play => {
                    edge.visits += 1;
                    edge.value_sum += v;
                }
                g0::Account::Probe => edge.probe.add(v),
                g0::Account::Pair => edge.paired.add(v),
            }
            // Independent clock for the fixed budget and admission schedule.
            parent.visits += 1;
        }
        self.cursor = 0;
        self.skipped = 0;
        self.quiet = None;
    }
    /// Run at most one simulation per wave, pausing at every required inference.
    fn walk(
        &mut self,
        b: &V4SearchBudget,
        deadline: Instant,
        stats: &mut Telemetry,
        started: &mut u64,
    ) -> Result<Option<usize>, String> {
        while Instant::now() < deadline {
            if self.cursor == 0
                && (b.fast_pass > 0 || b.stage_quota > 0 || b.review_top_k > 0)
                && self.nodes[0].state.main_turn().is_some()
            {
                self.plan_probe(b);
            }
            let depth = self.path.len() - self.skipped;
            let pass = depth < usize::from(b.max_depth) && self.roll_pass(b, deadline)?;
            let scripted = self.scheduled();
            let node = &self.nodes[self.cursor];
            let reselect = self.g0.verifying
                && (b.adapt_steps == 0 || node.state.actor() != self.nodes[0].state.actor());
            if node.policy.edges.is_empty() || node.deferred && (!scripted || reselect) {
                return Ok(Some(b.b0));
            }
            let adapting = self.g0.adapting()
                && node
                    .state
                    .main_turn()
                    .is_none_or(|t| Some(t) == self.nodes[0].state.main_turn());
            if self.g0.verifying && !scripted && !adapting {
                self.backup(node.state.actor(), node.value);
                break;
            }
            let allow_proposal_param = b.synergy_dfs_proposal && !self.g0.changed;
            let is_param = |n: &Node<P>| {
                n.state.local_parameter() || (allow_proposal_param && n.state.proposal_parameter())
            };
            let local = b.local_parameters
                && self.quiet.is_some()
                && !node.auto
                && is_param(node)
                && node.policy.exhausted
                && node.policy.edges.len() <= 4
                && self
                    .path
                    .iter()
                    .rev()
                    .take(4)
                    .take_while(|(i, _)| self.nodes[*i].state.actor() == node.state.actor())
                    .find(|(i, _)| !is_param(&self.nodes[*i]))
                    .is_some_and(|(i, a)| self.nodes[*i].state.tactical_key(a).is_some());
            if depth >= usize::from(b.max_depth)
                || (!scripted
                    && !adapting
                    && !node.auto
                    && !local
                    && self.quiet.is_some_and(|left| left == 0 || !node.noisy))
            {
                self.backup(node.state.actor(), node.value);
                break;
            }
            if self.cursor != 0
                && !scripted
                && self.quiet.is_none()
                && let Some(width) = node.policy.next_width(b, node.visits)
            {
                return Ok(Some(width));
            }
            let auto = node.auto;
            if self.cursor == 0 {
                *started += 1;
                self.simulation = *started;
            }
            let action = if scripted {
                self.scripted(b).expect("scripted edge")
            } else if adapting {
                let a = node.select(b, true);
                self.g0.adapt(node.state.end_turn(&a));
                a
            } else if local && self.g0.live {
                self.stage_parameter()
                    .unwrap_or_else(|| node.select(b, true))
            } else if self.quiet.is_some() && b.pass_extension && !auto && !local {
                let Some(action) = node.policy.edges.keys().find(|a| node.state.pass_action(a))
                else {
                    self.backup(node.state.actor(), node.value);
                    break;
                };
                action.clone()
            } else if !auto
                && self.quiet.is_none()
                && (!self.g0.split || (self.cursor == 0 && node.visits >= 2))
                && matches!(b.exploration.as_str(), "first_visit" | "gumbel_sh")
            {
                let acted = if b.synergy_continuation && self.nodes[self.cursor].explore.is_none() {
                    Self::acted_on_path(&self.nodes, &self.path, self.cursor)
                } else {
                    Vec::new()
                };
                let node = &mut self.nodes[self.cursor];
                if let Some(a) = node.explore_action(b, depth, &acted, &mut self.rng) {
                    self.g0.scout = true;
                    a
                } else {
                    node.select(b, false)
                }
            } else {
                node.select(b, self.quiet.is_some())
            };
            let node = &self.nodes[self.cursor];
            if self.g0.live
                && (!self.g0.split || self.g0.discovery())
                && !self.g0.changed
                && self.g0.evaluating.is_none()
                && !self.g0.verifying
                && b.fast_pass > 0
                && node.state.actor() == self.nodes[0].state.actor()
                && ((node.state.main_turn().is_some()
                    && node.state.tactical_key(&action).is_some())
                    || ((local || scripted || auto)
                        && (node.state.review_parameter()
                            || (allow_proposal_param && node.state.proposal_parameter()))))
                && (self.g0.split || node.policy.edges[&action].child.is_none())
            {
                self.g0.left = b.fast_pass;
            }
            let began = pass.then(Instant::now);
            let child = if let Some(child) = node.policy.edges[&action].child {
                child
            } else {
                let child = match node.state.advance(&action)? {
                    Successor::Play(next) => {
                        let i = self.nodes.len();
                        self.nodes.push(Node::new(next));
                        Child::Node(i)
                    }
                    Successor::Winner(winner) => Child::Winner(winner),
                };
                let first = self.simulation;
                let edge = self.nodes[self.cursor]
                    .policy
                    .edges
                    .get_mut(&action)
                    .unwrap();
                edge.child = Some(child);
                edge.first = first;
                child
            };
            if self.g0.live
                && let Child::Node(j) = child
                && self.nodes[self.cursor]
                    .state
                    .information_changed(&self.nodes[j].state)
            {
                self.g0.left = 0;
                self.g0.changed = true;
            }
            if let Some(t) = began {
                self.g0.elapsed += t.elapsed();
            }
            if Instant::now() >= deadline {
                break;
            }
            if auto {
                self.skipped += 1;
            } else if local || scripted || adapting {
                // Resolve a bounded same-seat parameter before starting the quiet horizon.
            } else if let Some(left) = &mut self.quiet {
                *left -= 1;
                stats.quiescence_steps += 1;
            }
            self.path.push((self.cursor, action));
            match child {
                Child::Node(i) => self.cursor = i,
                Child::Winner(winner) => {
                    self.backup(winner, 1.);
                    break;
                }
            }
        }
        Ok(None)
    }
}

struct Pending<A> {
    leaf: Leaf<A>,
    total: Option<usize>,
    held: Option<Evaluation<A>>,
}
pub(crate) struct Prepared<A>(Vec<Update<A>>);
enum Update<A> {
    Rescore(Pending<A>),
    Install {
        index: Option<usize>,
        policy: Union<A>,
        width: usize,
        value: f32,
        noisy: bool,
    },
}

fn micros(d: Duration) -> u64 {
    d.as_micros() as u64
}

/// At most one outstanding row per world, or a single common root row.
/// No simulator references cross the inference boundary.
pub struct Search<P: Position> {
    clock: Clock,
    review: Review<P::Action>,
    trees: Vec<Tree<P>>,
    weights: Option<Vec<f32>>,
    budget: V4SearchBudget,
    pending: Vec<Pending<P::Action>>,
    serial: u64,
    started_sims: u64,
    stats: Telemetry,
    fallback: Option<P::Action>,
    start: Instant,
    deadline: Instant,
    stopped: bool,
    encoding: Duration,
    advancing: Duration,
}
impl<P: Position> Search<P> {
    /// The dialect constructs and validates full worlds before calling here.
    /// The request clock includes that work and any caller-supplied elapsed time.
    pub(crate) fn from_validated(
        positions: Vec<P>,
        weights: Option<&[f32]>,
        budget: V4SearchBudget,
        seed: u64,
        start: Instant,
        validation: Duration,
    ) -> Result<Self, String> {
        budget.validate()?;
        if positions.is_empty() {
            return Err("need at least one complete world".into());
        }
        if let Some(w) = weights
            && (w.len() != positions.len()
                || !w.iter().any(|x| *x > 0.)
                || w.iter().any(|x| !x.is_finite() || *x < 0.))
        {
            return Err("invalid world weights".into());
        }
        let deadline = start
            .checked_add(Duration::from_millis(budget.deadline_ms - budget.guard_ms))
            .ok_or("deadline overflow")?;
        let worlds_validated = positions.len();
        let trees = positions
            .into_iter()
            .enumerate()
            .map(|(i, p)| Tree::new(p, seed.wrapping_add(i as u64)))
            .collect();
        let mut search = Self {
            clock: Clock::default(),
            review: Review::new(),
            trees,
            weights: weights.map(<[f32]>::to_vec),
            budget,
            pending: vec![],
            serial: 0,
            started_sims: 0,
            stats: Telemetry {
                worlds_validated,
                world_validate_us: micros(validation),
                ..Default::default()
            },
            fallback: None,
            start,
            deadline,
            stopped: false,
            encoding: Duration::ZERO,
            advancing: Duration::ZERO,
        };
        search.request(None, search.budget.b0)?;
        search.check_stop();
        Ok(search)
    }
    pub fn leaves(&self) -> impl ExactSizeIterator<Item = &Leaf<P::Action>> {
        self.pending.iter().map(|p| &p.leaf)
    }
    pub fn position(&self, id: u64) -> Result<&P, String> {
        let row = self
            .pending
            .iter()
            .find(|p| p.leaf.id == id)
            .ok_or("unknown or stale leaf")?;
        Ok(&self.node(row.leaf.world_index).state)
    }
    fn node(&self, index: Option<usize>) -> &Node<P> {
        match index {
            None => &self.trees[0].nodes[0],
            Some(i) => &self.trees[i].nodes[self.trees[i].cursor],
        }
    }
    fn request(&mut self, index: Option<usize>, width: usize) -> Result<(), String> {
        let begin = Instant::now();
        let cap = if Instant::now() >= self.deadline {
            2
        } else if self.budget.force_beam {
            width.max(2)
        } else {
            self.budget.k_enum.saturating_add(1).max(width).max(2)
        };
        let proj = self.node(index).state.project(
            cap,
            index.is_none() && self.budget.protect_responses,
            self.deadline,
        )?;
        self.encoding += begin.elapsed();
        self.install_request(index, width, proj)
    }
    fn install_request(
        &mut self,
        index: Option<usize>,
        width: usize,
        proj: Projection<P::Action>,
    ) -> Result<(), String> {
        if let Some(i) = index
            && self.budget.skip_forced
            && proj.exact
            && proj.count == 1
            && proj.actions.len() == 1
            && self.trees[i].skipped < 64
        {
            let tree = &mut self.trees[i];
            let node = &mut tree.nodes[tree.cursor];
            let forced = node
                .policy
                .union(&[(proj.actions[0].clone(), 0.)], Some(1))?;
            node.policy.install(&forced, 1, None);
            node.auto = true;
            node.deferred = false;
            return Ok(());
        }
        if !proj.exact && proj.count < 2 {
            return Err("uncertified legal action count".into());
        }
        let initial = index.is_none() && self.serial == 0;
        if initial {
            self.stats.record_count(proj.count, proj.exact);
            self.fallback = proj
                .protected
                .first()
                .or_else(|| proj.actions.first())
                .cloned();
            if proj.count <= 1 {
                if proj.count == 1 {
                    self.stats.z_union_mass = 1.;
                }
                return Ok(());
            }
        } else if index.is_none() {
            self.stats.refine_count(proj.count, proj.exact);
        }
        if proj.count == 0 {
            return Err("nonterminal leaf with no executable action".into());
        }
        let enumerate = proj.exact && proj.count <= self.budget.k_enum && !self.budget.force_beam;
        let kind = if enumerate {
            EvaluationKind::Enumerate
        } else {
            EvaluationKind::Beam
        };
        let depth = index.map_or(0, |i| self.trees[i].path.len() - self.trees[i].skipped);
        self.serial += 1;
        self.pending.push(Pending {
            total: proj.exact.then_some(proj.count),
            held: None,
            leaf: Leaf {
                id: self.serial,
                kind,
                world: Arc::new(proj.world),
                width: if enumerate {
                    proj.count
                } else {
                    width.min(proj.count)
                },
                sequences: if enumerate { proj.actions } else { vec![] },
                protected: if index.is_none() {
                    proj.protected
                } else {
                    vec![]
                },
                depth,
                world_index: index,
            },
        });
        Ok(())
    }
    fn plan(
        &self,
        row: &Pending<P::Action>,
        mut eval: Evaluation<P::Action>,
    ) -> Result<Update<P::Action>, String> {
        let q = &row.leaf;
        let node = self.node(q.world_index);
        let expected = if q.kind == EvaluationKind::Beam {
            q.width
        } else {
            q.sequences.len()
        };
        if eval.id != q.id || !(-1.0..=1.0).contains(&eval.value) || eval.scores.len() != expected {
            return Err("invalid leaf id, value or result count".into());
        }
        let mut keys = BTreeSet::new();
        for (a, l) in &eval.scores {
            if !l.is_finite() || *l > 0. || !keys.insert(a) {
                return Err("bad score or duplicate sequence".into());
            }
        }
        if q.kind == EvaluationKind::Beam {
            node.state.check_actions(&eval.scores)?;
            let missing: Vec<_> = q
                .protected
                .iter()
                .filter(|a| !keys.contains(a) && !node.policy.edges.contains_key(a))
                .cloned()
                .collect();
            if !missing.is_empty() {
                node.policy.union(&eval.scores, row.total)?;
                return Ok(Update::Rescore(Pending {
                    total: row.total,
                    held: Some(eval),
                    leaf: Leaf {
                        id: self.serial + 1,
                        kind: EvaluationKind::Protected,
                        world: q.world.clone(),
                        width: q.width,
                        sequences: missing,
                        protected: vec![],
                        depth: 0,
                        world_index: None,
                    },
                }));
            }
        } else if q.sequences.iter().any(|a| !keys.contains(a)) {
            return Err("teacher-forcing rows must exactly match requested actions".into());
        }
        if let Some(held) = &row.held {
            eval.value = held.value;
            eval.scores.extend_from_slice(&held.scores);
        }
        let policy = if node.deferred {
            if row.total != Some(node.policy.edges.len())
                || eval.scores.len() != node.policy.edges.len()
                || eval
                    .scores
                    .iter()
                    .any(|(a, _)| !node.policy.edges.contains_key(a))
            {
                return Err("deferred response ballot changed".into());
            }
            Policy::new().union(&eval.scores, row.total)?
        } else {
            node.policy.union(&eval.scores, row.total)?
        };
        let noisy = q.world.global.chain_len != 0
            || q.world.global.showdown_site.is_some()
            || q.world
                .tokens
                .iter()
                .any(|t| t.entity.is_scoring_or_win_trigger);
        Ok(Update::Install {
            index: q.world_index,
            policy,
            width: q.width,
            value: eval.value,
            noisy,
        })
    }
    /// Validate every row, including legality, before installing any of the wave.
    pub fn apply(&mut self, evals: Vec<Evaluation<P::Action>>) -> Result<(), String> {
        let changes = self.prepare(evals)?;
        self.commit(changes)
    }

    pub(crate) fn prepare(
        &mut self,
        evals: Vec<Evaluation<P::Action>>,
    ) -> Result<Prepared<P::Action>, String> {
        if self.stopped || self.pending.is_empty() {
            return Err("no outstanding wave".into());
        }

        if evals.len() != self.pending.len() {
            return Err("wrong wave length".into());
        }
        let start = Instant::now();
        let mut updates = Vec::new();
        for (row, eval) in self.pending.iter().zip(evals) {
            if Instant::now() >= self.deadline {
                break;
            }
            updates.push(self.plan(row, eval)?);
        }
        self.advancing += start.elapsed();
        Ok(Prepared(updates))
    }
    pub(crate) fn commit(&mut self, Prepared(updates): Prepared<P::Action>) -> Result<(), String> {
        self.clock.complete();
        if self.check_stop() {
            return Ok(());
        }
        self.pending.clear();
        let start = Instant::now();
        for update in updates {
            match update {
                Update::Rescore(p) => {
                    self.serial = p.leaf.id;
                    self.stats.protected_rescore_count += p.leaf.sequences.len() as u32;
                    self.pending.push(p);
                }
                Update::Install {
                    index,
                    policy,
                    width,
                    value,
                    noisy,
                } => {
                    let root = index.is_none();
                    if !self.node(index).policy.edges.is_empty() && !self.node(index).deferred {
                        self.stats.widening_count += 1;
                    }
                    if root {
                        self.stats.z_union_mass = policy.z;
                    }
                    let range = index.map_or(0..self.trees.len(), |i| i..i + 1);
                    for i in range {
                        let tree = &mut self.trees[i];
                        let id = if root { 0 } else { tree.cursor };
                        let node = &mut tree.nodes[id];
                        let fresh = node.policy.edges.is_empty();
                        let scale = self.budget.root_gumbel_scale;
                        let noise = (root && scale > 0.).then_some((scale, &mut tree.rng));
                        node.policy.install(&policy, width, noise);
                        if node.deferred {
                            node.deferred = false;
                            node.value = value;
                            node.noisy = noisy;
                        }
                        if fresh {
                            node.value = value;
                            node.noisy = noisy;
                            if !root && tree.quiet.is_none() {
                                tree.quiet = Some(self.budget.quiescence_depth);
                            }
                        }
                    }
                }
            }
        }
        self.advancing += start.elapsed();
        self.drive()
    }

    fn drive(&mut self) -> Result<(), String> {
        while !self.check_stop() && self.pending.is_empty() {
            let n = self.trees.iter().map(|t| t.nodes[0].visits).min().unwrap();
            if let Some(width) = self.node(None).policy.next_width(&self.budget, n) {
                self.request(None, width)?;
                continue;
            }
            self.schedule_review(n);
            if self.budget.parallel_worlds && self.trees.len() > 1 {
                self.parallel_step()?;
                continue;
            }
            for i in 0..self.trees.len() {
                if Instant::now() >= self.deadline {
                    break;
                }
                let tree = &mut self.trees[i];
                if tree.nodes[0].visits >= self.budget.sims_per_world {
                    continue;
                }
                let begin = Instant::now();
                let query = tree.walk(
                    &self.budget,
                    self.deadline,
                    &mut self.stats,
                    &mut self.started_sims,
                )?;
                self.advancing += begin.elapsed();
                if let Some(width) = query
                    && Instant::now() < self.deadline
                {
                    self.request(Some(i), width)?
                }
            }
        }
        Ok(())
    }
    pub fn check_stop(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        let completed = self
            .trees
            .iter()
            .map(|t| u64::from(t.nodes[0].visits))
            .sum::<u64>();
        let reached = completed == self.trees.len() as u64 * u64::from(self.budget.sims_per_world);
        let expired = Instant::now() >= self.deadline;
        if !self.stats.is_searchable_request || reached || expired || self.stats.guarded {
            self.stats.completed_sims = completed;
            self.stats.reached_target_sims = reached;
            self.stats.timed_out = expired;
            self.stats.encode_us = micros(self.encoding);
            self.stats.tree_advance_us = micros(self.advancing);
            self.stats.total_us = micros(self.start.elapsed());
            self.pending.clear();
            self.stopped = true;
        }
        self.stopped
    }
    #[cfg(feature = "python")]
    pub(crate) fn record_encoding(&mut self, time: Duration) {
        self.encoding += time;
    }
    #[cfg(feature = "python")]
    pub(crate) fn expired(&self) -> bool {
        Instant::now() >= self.deadline
    }

    // Include the final vote, but do not charge a finished slot for time
    // spent waiting on unrelated roots before the caller collects it.
    fn final_stats(&self, started: Instant) -> Telemetry {
        let mut stats = self.stats.clone();
        let vote_us = micros(started.elapsed());
        stats.vote_us = vote_us;
        stats.fast_pass_steps = self.trees.iter().map(|t| t.g0.passes).sum();
        stats.fast_pass_us = self.trees.iter().map(|t| micros(t.g0.elapsed)).sum();
        stats.review_sims = self.trees.iter().map(|t| u64::from(t.g0.used)).sum();
        stats.review_pairs = self.trees.iter().map(|t| t.g0.checked.len() as u64).sum();
        stats.total_us += vote_us;
        stats.tree_advance_us += vote_us;
        stats.timed_out |= stats.total_us >= self.budget.deadline_ms.saturating_mul(1000);
        stats
    }

    pub fn finish(&mut self) -> Result<SearchOutput<P::Action>, String> {
        if !self.check_stop() {
            return Err("search still needs evaluations".into());
        }
        let voting = Instant::now();
        let root = &self.trees[0].nodes[0];
        let policy = &root.policy;
        if policy.edges.is_empty() {
            let forced = self.stats.is_forced_single_action;
            let actions: Vec<_> = self
                .fallback
                .clone()
                .filter(|_| forced)
                .into_iter()
                .collect();
            return Ok(SearchOutput {
                original_action: self.fallback.clone(),
                reviewed: false,
                best_action: self.fallback.clone(),
                prior: vec![1.; actions.len()],
                log_pi: vec![0.; actions.len()],
                improved_policy: vec![1.; actions.len()],
                actions,
                q_means: vec![],
                q_stds: vec![],
                per_world_visits: vec![],
                per_world_q: vec![],
                telemetry: self.final_stats(voting),
            });
        }
        let actions: Vec<_> = policy.edges.keys().cloned().collect();
        let log_pi: Vec<_> = policy.edges.values().map(|e| e.log_pi).collect();
        let prior = policy.edges.values().map(|e| e.prior).collect();
        let mut per_world_q = Vec::new();
        let mut per_world_visits = Vec::new();
        for tree in &self.trees {
            let root = &tree.nodes[0];
            per_world_q.push(
                root.policy
                    .edges
                    .values()
                    .map(|e| e.q(root.value))
                    .collect(),
            );
            per_world_visits.push(root.policy.edges.values().map(|e| e.visits).collect());
        }
        let mut vote = SearchBudget::tournament();
        vote.risk_lambda = self.budget.risk_lambda;
        let result = aggregate_cross_world_votes(
            &log_pi,
            &per_world_q,
            &per_world_visits,
            &vote,
            self.weights.as_deref(),
        )?;
        let checked = self.review_vote(&actions, &per_world_visits);
        Ok(SearchOutput {
            original_action: Some(actions[result.best_action].clone()),
            reviewed: checked.is_some(),
            best_action: Some(actions[checked.unwrap_or(result.best_action)].clone()),
            actions,
            prior,
            log_pi,
            improved_policy: result.improved_policy,
            q_means: result.q_means,
            q_stds: result.q_stds,
            per_world_q,
            per_world_visits,
            telemetry: self.final_stats(voting),
        })
    }
}

#[cfg(test)]
impl<P: Position> Search<P> {
    pub(crate) fn root_edge(
        &self,
        i: usize,
        a: &P::Action,
    ) -> Option<(u32, f64, Option<usize>, f32)> {
        let e = self.trees[i].nodes[0].policy.edges.get(a)?;
        let child = match e.child {
            Some(Child::Node(k)) => Some(k),
            _ => None,
        };
        Some((e.visits, e.value_sum, child, e.prior))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn root_count_survives_truncation_and_only_upgrades_to_exact() {
        let mut stats = Telemetry::default();
        stats.record_count(65, false);
        for (count, exact) in [(2, false), (72, false), (2, true)] {
            stats.refine_count(count, exact);
            assert_eq!(
                (stats.native_legal_action_count, stats.native_count_exact),
                (65, false)
            );
        }
        stats.refine_count(83, true);
        stats.refine_count(2, false);
        stats.refine_count(91, true);
        assert_eq!(
            (stats.native_legal_action_count, stats.native_count_exact),
            (83, true)
        );
        assert!(stats.is_searchable_request && !stats.is_forced_single_action);
    }

    #[test]
    fn root_gumbel_is_normalized_across_widening_without_resampling() {
        let budget = V4SearchBudget {
            root_gumbel_scale: 1.,
            ..Default::default()
        };
        let mut rng = Xoshiro256PlusPlus::from_seed(123);
        let mut reference = rng;
        let mut policy = Policy::new();
        let first = policy.union(&[("A", 0.3f32.ln())], None).unwrap();
        policy.install(&first, 1, Some((budget.root_gumbel_scale, &mut rng)));
        let a = f64::from(sample_gumbel(&mut reference));
        assert_eq!(policy.edges["A"].gumbel_logit, a);
        assert_eq!(policy.edges["A"].exploration_prior, 1.);
        let wider = policy
            .union(&[("B", 0.2f32.ln()), ("C", 0.1f32.ln())], None)
            .unwrap();
        policy.install(&wider, 2, Some((budget.root_gumbel_scale, &mut rng)));
        let noise = [
            a,
            f64::from(sample_gumbel(&mut reference)),
            f64::from(sample_gumbel(&mut reference)),
        ];
        let weights = [
            0.3 * noise[0].exp(),
            0.2 * noise[1].exp(),
            0.1 * noise[2].exp(),
        ];
        let total = weights.iter().sum::<f64>();
        for (i, (key, mass)) in [("A", 0.3f32), ("B", 0.2), ("C", 0.1)]
            .into_iter()
            .enumerate()
        {
            let edge = &policy.edges[key];
            assert_eq!(edge.gumbel_logit, noise[i]);
            assert!((f64::from(edge.exploration_prior) - weights[i] / total).abs() < 1e-6);
            assert_eq!(edge.log_pi, mass.ln());
            assert!((edge.prior - mass / 0.6).abs() < 1e-6);
        }
        assert!((policy.z - 0.6).abs() < 1e-6);

        // Both the scale product and a naive exp(logit) can overflow f32.
        let mut extreme = Policy::new();
        extreme.install(&wider, 2, Some((f32::MAX, &mut rng)));
        let sum = extreme
            .edges
            .values()
            .map(|e| e.exploration_prior)
            .sum::<f32>();
        assert!((sum - 1.).abs() < 1e-6);
    }

    #[test]
    fn non_nested_beams_keep_the_old_subtree_and_recover_raw_mass() {
        let mut policy = Policy::new();
        let first = policy.union(&[("Aax", 0.3f32.ln())], None).unwrap();
        policy.install(&first, 1, None);
        let old = policy.edges.get_mut("Aax").unwrap();
        old.child = Some(Child::Node(7));
        old.visits = 9;
        old.value_sum = 3.;
        let wider = policy
            .union(&[("Bax", 0.21f32.ln()), ("Bay", 0.19f32.ln())], None)
            .unwrap();
        policy.install(&wider, 2, None);
        assert_eq!(policy.edges.len(), 3);
        let old = &policy.edges["Aax"];
        assert_eq!(
            (old.child, old.visits, old.value_sum, old.q(0.)),
            (Some(Child::Node(7)), 9, 3., 1. / 3.)
        );
        assert!((policy.z - 0.7).abs() < 1e-6);
        for (key, p) in [("Aax", 0.3), ("Bax", 0.21), ("Bay", 0.19)] {
            assert!((policy.edges[key].prior - p / 0.7).abs() < 1e-6)
        }
        assert!(policy.union(&[("Bax", -9.)], None).is_err());
        let b = V4SearchBudget {
            b0: 1,
            b_max: 4,
            c_pw: 0.,
            z_min: 0.8,
            ..Default::default()
        };
        assert_eq!(policy.next_width(&b, 0), Some(4));
        let tiny = Policy::new()
            .union(&[("rare", -1000.), ("rarer", -1001.)], None)
            .unwrap();
        assert!((tiny.entries[0].2 - 0.7310586).abs() < 1e-6);
    }
}
