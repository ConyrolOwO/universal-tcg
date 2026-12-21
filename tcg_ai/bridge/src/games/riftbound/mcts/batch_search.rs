//! Drive one simulation per live world per wave and pack public leaves in row order.

use std::{
    collections::HashSet,
    ops::Range,
    time::{Duration, Instant},
};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use tcg_core::random::{RngSource, Xoshiro256PlusPlus};
use tcg_riftbound::ballots::PriorityActionKind;

use super::{
    SearchBudget,
    tree::{RootPlan, WorldTree, compare_statistics, prior_probabilities, ranked_legal_actions},
    vote_sampled_worlds,
};
use crate::{
    common::{
        env_pool::PublicObsBatch,
        schema::{BridgeAction, MAX_CANDIDATES},
    },
    riftbound::adapter::SearchPosition,
};

const SAMPLING_ATTEMPTS: usize = 3;
const MAX_DIAGNOSTICS: usize = 4;

/// One complete bridge action and its unnormalized logarithmic prior.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActionPrior {
    pub action: BridgeAction,
    pub logit: f32,
}

/// An active environment snapshot and its root public network output.
pub struct RootSpec {
    pub position: SearchPosition,
    pub actions: Vec<ActionPrior>,
    pub belief: Vec<f32>,
    pub value: f32,
}

/// Public network output for exactly one collected leaf row.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeafEvaluation {
    pub actions: Vec<ActionPrior>,
    pub value: f32,
}

/// Source of a row in the contiguous leaf observation batch.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct LeafMeta {
    pub slot_id: usize,
    pub world_index: usize,
}

/// Risk and visit statistics for a complete root action.
#[derive(Clone, Debug, Serialize)]
pub struct MctsCandidate {
    pub candidate_index: usize,
    pub action: BridgeAction,
    pub prior_prob: f32,
    pub visit_share: f32,
    pub q_mean: f32,
    pub q_std: f32,
    pub risk_adjusted_score: f32,
    pub principal_variation: Vec<BridgeAction>,
    /// One-based rank under the original public priors, before Top-K and Gumbel.
    pub raw_prior_rank: usize,
    /// A protected option displaced an ordinary action at the Top-K cutoff.
    pub protected_root_admitted: bool,
    /// Number of successfully sampled worlds with a completed visit to this action.
    pub worlds_visited: u32,
    /// Fraction of successfully sampled worlds that visited the action.
    pub world_coverage: f32,
}

/// Search decision and diagnostics for one root, in the caller's slot order.
#[derive(Clone, Debug, Serialize)]
pub struct MctsSearchOutput {
    pub slot_id: usize,
    pub best_action: BridgeAction,
    pub improved_policy: Vec<(BridgeAction, f32)>,
    pub search_winrate: f32,
    pub winrate_std_across_worlds: f32,
    pub simulations_completed: u32,
    pub worlds_sampled: u32,
    pub elapsed_ms: u64,
    pub top_candidates: Vec<MctsCandidate>,
    pub diagnostics: Vec<String>,
}

struct Root {
    slot_id: usize,
    actions: Vec<ActionPrior>,
    public_value: f32,
    plan: RootPlan,
    worlds: Range<usize>,
    elapsed_ms: Option<u64>,
}

struct World {
    root_index: usize,
    world_index: usize,
    tree: Option<WorldTree>,
    pending_row: Option<usize>,
    diagnostic: Option<String>,
}

impl World {
    fn is_done(&self) -> bool {
        self.diagnostic.is_some() || self.tree.as_ref().is_none_or(WorldTree::is_done)
    }
}

/// Stateful K-root, M-world search. PyO3 can drive this through one GPU call per wave.
pub struct MctsBatchSearch {
    roots: Vec<Root>,
    worlds: Vec<World>,
    budget: SearchBudget,
    started_at: Instant,
    deadline: Instant,
    pending_worlds: Vec<usize>,
}

impl MctsBatchSearch {
    /// Validate root actions and sample independent worlds in Rayon.
    pub fn init_roots(
        specs: Vec<RootSpec>,
        budget: SearchBudget,
        seed: u64,
    ) -> Result<Self, String> {
        Self::init_roots_at(specs, budget, seed, Instant::now())
    }

    /// Include the caller's snapshot preparation time in the search deadline.
    pub fn init_roots_at(
        mut specs: Vec<RootSpec>,
        budget: SearchBudget,
        seed: u64,
        started_at: Instant,
    ) -> Result<Self, String> {
        validate_budget(&budget)?;
        let deadline = started_at
            .checked_add(Duration::from_millis(budget.deadline_ms))
            .ok_or("search deadline out of range")?;
        let mut slots = HashSet::with_capacity(specs.len());
        let mut roots = Vec::with_capacity(specs.len());
        for spec in &mut specs {
            let slot_id = spec.position.slot_id();
            if !slots.insert(slot_id) {
                return Err(format!("duplicate search slot {slot_id}"));
            }
            if !spec.value.is_finite() {
                return Err(format!("search slot {slot_id} has a non-finite root value"));
            }
            let protected = protected_options(&spec.position);
            add_protected_actions(&mut spec.actions, &protected);
            let actions = ranked_legal_actions(&spec.position, &spec.actions, MAX_CANDIDATES);
            if actions.is_empty() {
                return Err(format!("search slot {slot_id} has no legal root action"));
            }
            let slot_seed = root_seed(seed, slot_id);
            let plan = RootPlan::new(&actions, &budget, slot_seed, |index| {
                protected.contains(&actions[index].action)
            });
            roots.push(Root {
                slot_id,
                actions,
                public_value: spec.value.clamp(-1.0, 1.0),
                plan,
                worlds: 0..0,
                elapsed_ms: None,
            });
        }
        let grouped: Vec<Vec<World>> = specs
            .into_par_iter()
            .zip(&roots)
            .enumerate()
            .map(|(root_index, (spec, root))| {
                init_worlds(root_index, root, spec, &budget, seed, deadline)
            })
            .collect();
        let mut worlds = Vec::new();
        for (root, group) in roots.iter_mut().zip(grouped) {
            let beginning = worlds.len();
            worlds.extend(group);
            root.worlds = beginning..worlds.len();
        }
        let mut search = Self {
            roots,
            worlds,
            budget,
            started_at,
            deadline,
            pending_worlds: Vec::new(),
        };
        search.record_finished_roots();
        Ok(search)
    }

    /// Run one wave. Terminal simulations are counted on the Rust side.
    ///
    /// An empty batch can mean a terminal-only wave, so callers also check `is_done`.
    pub fn collect_pending_leaves(&mut self) -> Result<(PublicObsBatch, Vec<LeafMeta>), String> {
        if !self.pending_worlds.is_empty() {
            return Err("apply the current leaf evaluations before collecting another wave".into());
        }
        if self.is_done() {
            self.record_finished_roots();
            return Ok((PublicObsBatch::from_frames(&[]), Vec::new()));
        }
        let wave: Vec<_> = self
            .worlds
            .par_iter_mut()
            .map(|world| {
                if world.is_done() || Instant::now() >= self.deadline {
                    return None;
                }
                let tree = world.tree.as_mut()?;
                match tree.collect(&self.budget) {
                    Ok(frame) => frame,
                    Err(error) => {
                        world.diagnostic = Some(format!("simulation: {error}"));
                        None
                    }
                }
            })
            .collect();
        let mut frames = Vec::new();
        let mut metadata = Vec::new();
        for (world_index, frame) in wave.into_iter().enumerate() {
            let Some(frame) = frame else { continue };
            let world = &mut self.worlds[world_index];
            world.pending_row = Some(frames.len());
            self.pending_worlds.push(world_index);
            frames.push(frame);
            metadata.push(LeafMeta {
                slot_id: self.roots[world.root_index].slot_id,
                world_index: world.world_index,
            });
        }
        if frames.is_empty() {
            self.record_finished_roots();
        }
        Ok((PublicObsBatch::from_frames(&frames), metadata))
    }

    /// Query native completion and next-index legality for a pending macro-action leaf.
    pub fn leaf_set_prefix_legality(
        &self,
        leaf_index: usize,
        prefix: &[u16],
    ) -> Result<(Vec<bool>, bool), String> {
        let position = self
            .pending_worlds
            .get(leaf_index)
            .and_then(|&index| self.worlds[index].tree.as_ref())
            .and_then(WorldTree::pending_position)
            .ok_or_else(|| format!("no pending search leaf at row {leaf_index}"))?;
        position.set_prefix_legality(prefix)
    }

    /// Expand all collected leaves in Rayon and back up their actor-relative values.
    pub fn apply_leaf_evaluations(
        &mut self,
        evaluations: Vec<LeafEvaluation>,
    ) -> Result<bool, String> {
        let expected = self.pending_worlds.len();
        if evaluations.len() != expected {
            return Err(format!(
                "expected {expected} leaf evaluations, got {}",
                evaluations.len()
            ));
        }
        if let Some(row) = evaluations.iter().position(|leaf| !leaf.value.is_finite()) {
            return Err(format!("non-finite public value for leaf row {row}"));
        }
        self.worlds.par_iter_mut().for_each(|world| {
            if let Some(row) = world.pending_row.take()
                && let Some(tree) = world.tree.as_mut()
                && let Err(error) = tree.apply(&evaluations[row], &self.budget)
            {
                world.diagnostic = Some(format!("leaf expansion: {error}"));
            }
        });
        self.pending_worlds.clear();
        self.record_finished_roots();
        Ok(self.is_done())
    }

    /// A pending wave can still be completed after the deadline. No new one is started.
    pub fn is_done(&self) -> bool {
        self.pending_worlds.is_empty()
            && (Instant::now() >= self.deadline || self.worlds.iter().all(World::is_done))
    }

    /// Aggregate completed simulations. If none ran, return the best legal public prior.
    pub fn finish(mut self) -> Vec<MctsSearchOutput> {
        self.record_finished_roots();
        let elapsed_ms = self.elapsed_ms();
        self.roots
            .into_iter()
            .map(|root| finish_root(&self.worlds, root, &self.budget, elapsed_ms))
            .collect()
    }

    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn record_finished_roots(&mut self) {
        let now = Instant::now();
        let elapsed_ms = self.elapsed_ms();
        for root in &mut self.roots {
            if root.elapsed_ms.is_none()
                && (now >= self.deadline
                    || self.worlds[root.worlds.clone()].iter().all(World::is_done))
            {
                root.elapsed_ms = Some(elapsed_ms);
            }
        }
    }
}

fn root_seed(seed: u64, slot_id: usize) -> u64 {
    seed ^ (slot_id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn protected_options(position: &SearchPosition) -> Vec<BridgeAction> {
    (0..MAX_CANDIDATES)
        .filter_map(|index| {
            let kind = position.candidate_kind(index)?;
            let action = BridgeAction::Option(index as u16);
            ((kind == PriorityActionKind::Pass as u16
                || kind == PriorityActionKind::EndTurn as u16)
                && position.accepts_action(&action))
            .then_some(action)
        })
        .collect()
}

fn add_protected_actions(actions: &mut Vec<ActionPrior>, protected: &[BridgeAction]) {
    let missing_logit = actions
        .iter()
        .map(|prior| prior.logit)
        .filter(|logit| logit.is_finite())
        .fold(-80.0_f32, f32::min)
        .next_down()
        .max(-f32::MAX);
    for action in protected {
        if !actions.iter().any(|prior| prior.action == *action) {
            actions.push(ActionPrior {
                action: action.clone(),
                logit: missing_logit,
            });
        }
    }
}

fn init_worlds(
    root_index: usize,
    root: &Root,
    spec: RootSpec,
    budget: &SearchBudget,
    seed: u64,
    deadline: Instant,
) -> Vec<World> {
    if root.actions.len() == 1 || Instant::now() >= deadline {
        return Vec::new();
    }
    let slot_seed = root_seed(seed, root.slot_id);
    let mut rng = Xoshiro256PlusPlus::from_seed(slot_seed ^ 0x5186_8547_7d08_4883);
    // Sessions can move between threads. Their derived board caches are local.
    let sources: Vec<_> = (0..budget.num_worlds)
        .take_while(|_| Instant::now() < deadline)
        .map(|world_index| {
            let seed = rng.next_u64().unwrap_or(world_index as u64);
            (spec.position.clone(), seed)
        })
        .collect();
    sources
        .into_par_iter()
        .enumerate()
        .map(|(world_index, (position, world_seed))| {
            let mut world = World {
                root_index,
                world_index,
                tree: None,
                pending_row: None,
                diagnostic: None,
            };
            let mut rng = Xoshiro256PlusPlus::from_seed(world_seed);
            let mut last_error = None;
            for _ in 0..SAMPLING_ATTEMPTS {
                if Instant::now() >= deadline {
                    break;
                }
                let seed = rng.next_u64().unwrap_or(world_seed);
                match position.determinized(&spec.belief, budget.belief_uniform_floor, seed) {
                    Ok(position) => {
                        world.tree = Some(WorldTree::new(
                            position,
                            &root.actions,
                            &root.plan,
                            root.public_value,
                        ));
                        return world;
                    }
                    Err(error) => last_error = Some(error),
                }
            }
            world.diagnostic = last_error.map(|error| format!("determinization: {error}"));
            world
        })
        .collect()
}

fn validate_budget(budget: &SearchBudget) -> Result<(), String> {
    if budget.num_worlds == 0 || budget.sims_per_world == 0 || budget.top_k_actions == 0 {
        return Err("search worlds, simulations and root width must be positive".into());
    }
    if budget
        .num_worlds
        .checked_mul(budget.sims_per_world)
        .is_none_or(|total| u32::try_from(total).is_err())
    {
        return Err("total search simulations exceed a 32-bit count".into());
    }
    if !(0.0..=1.0).contains(&budget.belief_uniform_floor)
        || [
            budget.risk_lambda,
            budget.c_visit,
            budget.c_scale,
            budget.root_gumbel_scale,
            budget.root_fpu_reduction,
            budget.child_fpu_reduction,
        ]
        .iter()
        .any(|&value| !value.is_finite() || value < 0.0)
        || !budget.c_puct.is_finite()
        || budget.c_puct <= 0.0
        || (budget.min_key_action_visits_per_world > 0 && budget.key_action_coverage_width == 0)
    {
        return Err(
            "invalid search risk, Belief floor, PUCT, Gumbel, FPU or coverage settings".into(),
        );
    }
    Ok(())
}

fn finish_root(
    all_worlds: &[World],
    root: Root,
    budget: &SearchBudget,
    elapsed_ms: u64,
) -> MctsSearchOutput {
    let worlds = &all_worlds[root.worlds];
    let sampled: Vec<_> = worlds
        .iter()
        .filter_map(|world| world.tree.as_ref())
        .collect();
    // A sampled world without completed simulations still has a public root
    // estimate and contributes its share of the world distribution.
    let (mut q, mut visits): (Vec<_>, Vec<_>) = sampled
        .iter()
        .map(|world| world.root_statistics(root.actions.len()))
        .unzip();
    let simulations: u32 = sampled.iter().map(|world| world.simulations()).sum();
    if sampled.is_empty() {
        q.push(vec![root.public_value; root.actions.len()]);
        visits.push(vec![0; root.actions.len()]);
    }
    let logits: Vec<_> = root.actions.iter().map(|action| action.logit).collect();
    let priors = prior_probabilities(&logits);
    let vote = vote_sampled_worlds(&logits, &q, &visits, budget);
    let best = vote.best_action;
    let (mut candidates, mut diagnostics) = (Vec::with_capacity(root.actions.len()), Vec::new());
    for (index, (prior, prior_prob)) in root.actions.iter().zip(priors).enumerate() {
        let action_visits: u32 = visits.iter().map(|row| row[index]).sum();
        let worlds_visited = visits.iter().filter(|row| row[index] > 0).count() as u32;
        let representative_world = sampled
            .iter()
            .enumerate()
            .filter(|&(world, _)| visits[world][index] > 0)
            .max_by(|(a, _), (b, _)| {
                visits[*a][index]
                    .cmp(&visits[*b][index])
                    .then_with(|| {
                        let distance = |world: usize| (q[world][index] - vote.q_means[index]).abs();
                        distance(*b).total_cmp(&distance(*a))
                    })
                    .then_with(|| b.cmp(a))
            });
        candidates.push(MctsCandidate {
            candidate_index: match prior.action {
                BridgeAction::Option(option) => usize::from(option),
                _ => index,
            },
            action: prior.action.clone(),
            prior_prob,
            visit_share: action_visits as f32 / simulations.max(1) as f32,
            q_mean: vote.q_means[index],
            q_std: vote.q_stds[index],
            risk_adjusted_score: vote.risk_scores[index],
            principal_variation: representative_world
                .map_or_else(Vec::new, |(_, world)| world.principal_variation(index)),
            raw_prior_rank: index + 1,
            protected_root_admitted: root.plan.protected_admitted[index],
            worlds_visited,
            world_coverage: worlds_visited as f32 / sampled.len().max(1) as f32,
        });
    }
    for error in worlds.iter().filter_map(|world| world.diagnostic.as_ref()) {
        if diagnostics.len() == MAX_DIAGNOSTICS {
            break;
        }
        if !diagnostics.contains(error) {
            diagnostics.push(error.clone());
        }
    }
    let best_action = root.actions[best].action.clone();
    candidates.sort_by(|a, b| {
        (b.action == best_action)
            .cmp(&(a.action == best_action))
            .then_with(|| {
                compare_statistics(
                    (b.visit_share > 0.0, b.risk_adjusted_score, b.prior_prob),
                    (a.visit_share > 0.0, a.risk_adjusted_score, a.prior_prob),
                )
            })
            .then_with(|| a.candidate_index.cmp(&b.candidate_index))
    });
    MctsSearchOutput {
        slot_id: root.slot_id,
        best_action,
        improved_policy: root
            .actions
            .into_iter()
            .map(|prior| prior.action)
            .zip(vote.improved_policy)
            .collect(),
        search_winrate: (vote.q_means[best] + 1.0) * 0.5,
        winrate_std_across_worlds: vote.q_stds[best] * 0.5,
        simulations_completed: simulations,
        worlds_sampled: sampled.len() as u32,
        elapsed_ms: root.elapsed_ms.unwrap_or(elapsed_ms),
        top_candidates: candidates,
        diagnostics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        common::{folding::FoldingConfig, schema::ChoiceMeta},
        riftbound::adapter::RiftboundEnvPoolCore,
        riftbound::tests::real_pack_and_decks,
    };

    fn test_leaf_actions(
        search: &MctsBatchSearch,
        row: usize,
        meta: ChoiceMeta,
    ) -> Vec<ActionPrior> {
        let action = match meta.schema_kind {
            0 => {
                return (0..meta.candidate_count)
                    .map(|index| ActionPrior {
                        action: BridgeAction::Option(index),
                        logit: -(f32::from(index) * 0.1),
                    })
                    .collect();
            }
            1 | 2 => {
                let mut prefix = Vec::new();
                loop {
                    let (valid, can_stop) = search.leaf_set_prefix_legality(row, &prefix).unwrap();
                    if can_stop {
                        break;
                    }
                    let next = valid.iter().position(|&valid| valid).expect("legal prefix");
                    assert!(prefix.len() < usize::from(meta.max_items));
                    prefix.push(next as u16);
                }
                if meta.schema_kind == 1 {
                    BridgeAction::Set(prefix)
                } else {
                    BridgeAction::Ordered(prefix)
                }
            }
            3 => {
                let mut remaining = meta.budget - i32::from(meta.candidate_count) * meta.min_each;
                let allocation = (0..meta.candidate_count)
                    .map(|index| {
                        let extra = remaining.min(meta.max_each - meta.min_each);
                        remaining -= extra;
                        (index, meta.min_each + extra)
                    })
                    .collect();
                BridgeAction::Allocate(allocation)
            }
            schema => panic!("unknown leaf schema {schema}"),
        };
        vec![ActionPrior { action, logit: 0.0 }]
    }

    #[test]
    fn real_pack_batches_two_roots_and_leaves_live_games_untouched() {
        let Some((pack, decks)) = real_pack_and_decks() else {
            return;
        };
        let mut pool = RiftboundEnvPoolCore::new(&pack, &decks, 2, false, FoldingConfig::default())
            .expect("load real pack");
        pool.reset_all(&[(0, 1, 103), (7, 15, 208)])
            .expect("start live games");
        let slot_order = [1, 0];
        let snapshots: Vec<_> = pool
            .slots
            .iter()
            .map(|slot| slot.public_frame.digest_bytes())
            .collect();
        let root_specs = || {
            pool.search_positions(&slot_order)
                .unwrap()
                .into_iter()
                .map(|position| {
                    let meta = pool.slots[position.slot_id()].public_frame.choice_meta;
                    assert_eq!(meta.schema_kind, 0);
                    assert!(meta.candidate_count > 1);
                    RootSpec {
                        position,
                        actions: (0..meta.candidate_count)
                            .map(|index| ActionPrior {
                                action: BridgeAction::Option(index),
                                logit: -(f32::from(index) * 0.1),
                            })
                            .collect(),
                        belief: vec![0.5; crate::common::schema::OPP_BELIEF_SLOTS],
                        value: 0.0,
                    }
                })
                .collect()
        };
        let budget = SearchBudget {
            num_worlds: 3,
            sims_per_world: 8,
            deadline_ms: 10_000,
            min_key_action_visits_per_world: 1,
            key_action_coverage_width: 2,
            ..SearchBudget::fast()
        };
        let mut search = MctsBatchSearch::init_roots(root_specs(), budget.clone(), 93).unwrap();
        let (leaves, metadata) = search.collect_pending_leaves().unwrap();
        assert_eq!(leaves.batch_size, 6);
        assert_eq!(
            metadata.iter().map(|leaf| leaf.slot_id).collect::<Vec<_>>(),
            [1, 1, 1, 0, 0, 0]
        );
        assert!(search.apply_leaf_evaluations(Vec::new()).is_err());
        assert!(search.collect_pending_leaves().is_err());
        let eval = |search: &MctsBatchSearch, observations: PublicObsBatch| {
            observations
                .choice_meta
                .into_iter()
                .enumerate()
                .map(|(row, meta)| LeafEvaluation {
                    actions: test_leaf_actions(search, row, meta),
                    value: 0.5,
                })
                .collect()
        };
        search
            .apply_leaf_evaluations(eval(&search, leaves))
            .unwrap();
        while !search.is_done() {
            let (leaves, metadata) = search.collect_pending_leaves().unwrap();
            assert_eq!(leaves.batch_size, metadata.len());
            search
                .apply_leaf_evaluations(eval(&search, leaves))
                .unwrap();
        }
        let outputs = search.finish();
        for (output, slot_id) in outputs.iter().zip(slot_order) {
            assert_eq!(output.slot_id, slot_id);
            assert!(output.diagnostics.is_empty(), "{:?}", output.diagnostics);
            assert_eq!(output.simulations_completed, 24);
            assert_eq!(output.worlds_sampled, 3);
            for rank in 1..=2 {
                let candidate = output
                    .top_candidates
                    .iter()
                    .find(|item| item.raw_prior_rank == rank)
                    .unwrap();
                assert_eq!(candidate.worlds_visited, 3);
                assert_eq!(candidate.world_coverage, 1.0);
            }
            assert_eq!(output.best_action, output.top_candidates[0].action);
            assert_eq!(
                output.top_candidates[0].principal_variation.first(),
                Some(&output.best_action)
            );
            assert!(
                (output
                    .top_candidates
                    .iter()
                    .map(|item| item.visit_share)
                    .sum::<f32>()
                    - 1.0)
                    .abs()
                    < 1e-6
            );
        }
        let expired = MctsBatchSearch::init_roots_at(
            root_specs(),
            SearchBudget {
                deadline_ms: 1,
                ..budget
            },
            93,
            Instant::now() - Duration::from_millis(2),
        )
        .unwrap()
        .finish();
        assert!(
            expired
                .iter()
                .all(|output| output.simulations_completed == 0)
        );
        for (slot, snapshot) in pool.slots.iter().zip(snapshots) {
            assert_eq!(slot.public_frame.digest_bytes(), snapshot);
            assert_eq!(slot.total_decisions, 0);
        }
        let actions: Vec<_> = outputs
            .into_iter()
            .rev()
            .map(|output| output.best_action)
            .collect();
        assert!(
            pool.step_all(&actions)
                .unwrap()
                .iter()
                .all(|status| status.error.is_none())
        );
    }

    #[test]
    fn expired_search_uses_a_legal_prior_and_keeps_a_normalized_policy() {
        let mut budget = SearchBudget::fast();
        budget.deadline_ms = 1;
        let actions = vec![
            ActionPrior {
                action: BridgeAction::Option(7),
                logit: 0.0,
            },
            ActionPrior {
                action: BridgeAction::Option(2),
                logit: -1.0,
            },
        ];
        let root = Root {
            slot_id: 4,
            plan: RootPlan::new(&actions, &budget, 0, |_| false),
            actions,
            public_value: 0.25,
            worlds: 0..0,
            elapsed_ms: None,
        };
        let started_at = Instant::now() - Duration::from_millis(2);
        let mut search = MctsBatchSearch {
            roots: vec![root],
            worlds: vec![],
            budget,
            started_at,
            deadline: started_at + Duration::from_millis(1),
            pending_worlds: vec![],
        };
        assert!(search.is_done());
        let (batch, metadata) = search.collect_pending_leaves().unwrap();
        assert_eq!(batch.batch_size, 0);
        assert!(metadata.is_empty());
        let output = search.finish().pop().unwrap();
        assert_eq!(output.slot_id, 4);
        assert_eq!(output.best_action, BridgeAction::Option(7));
        assert_eq!(output.top_candidates[0].candidate_index, 7);
        assert_eq!(output.simulations_completed, 0);
        assert_eq!(output.search_winrate, 0.625);
        assert!((output.improved_policy.iter().map(|(_, p)| p).sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn omitted_legal_end_turn_is_restored_and_hard_admitted_in_a_real_root() {
        let Some((pack, decks)) = real_pack_and_decks() else {
            return;
        };
        let mut pool = RiftboundEnvPoolCore::new(&pack, &decks, 1, false, FoldingConfig::default())
            .expect("load real pack");
        pool.reset_all(&[(0, 1, 103)]).expect("start live game");
        let position = pool.search_positions(&[0]).unwrap().pop().unwrap();
        let protected = protected_options(&position);
        let [BridgeAction::Option(end)] = protected.as_slice() else {
            panic!("opening root should expose exactly one accepted EndTurn option");
        };
        assert_eq!(
            position.candidate_kind(usize::from(*end)),
            Some(PriorityActionKind::EndTurn as u16)
        );
        let meta = pool.slots[0].public_frame.choice_meta;
        let actions: Vec<_> = (0..meta.candidate_count)
            .filter(|index| index != end)
            .map(|index| ActionPrior {
                action: BridgeAction::Option(index),
                logit: -f32::from(index),
            })
            .collect();
        assert!(actions.len() >= 2);
        let raw_rank = actions.len() + 1;
        let budget = SearchBudget {
            top_k_actions: 2,
            deadline_ms: 1,
            ..SearchBudget::fast()
        };
        let root = RootSpec {
            position,
            actions,
            belief: Vec::new(),
            value: 0.0,
        };
        let output = MctsBatchSearch::init_roots_at(
            vec![root],
            budget,
            45,
            Instant::now() - Duration::from_secs(1),
        )
        .unwrap()
        .finish()
        .pop()
        .unwrap();
        let end_turn = output
            .top_candidates
            .iter()
            .find(|item| item.action == protected[0])
            .unwrap();
        assert_eq!(end_turn.raw_prior_rank, raw_rank);
        assert!(end_turn.protected_root_admitted);
        assert_eq!(end_turn.worlds_visited, 0);
        assert_eq!(end_turn.world_coverage, 0.0);
    }

    #[test]
    fn rejects_invalid_fpu_reductions_and_enabled_empty_key_coverage() {
        let mut budget = SearchBudget::fast();
        budget.root_fpu_reduction = -0.01;
        assert!(validate_budget(&budget).is_err());
        budget.root_fpu_reduction = 0.0;
        budget.child_fpu_reduction = f32::INFINITY;
        assert!(validate_budget(&budget).is_err());
        budget.child_fpu_reduction = 0.15;
        budget.key_action_coverage_width = 0;
        budget.min_key_action_visits_per_world = 1;
        assert!(validate_budget(&budget).is_err());
    }
}
