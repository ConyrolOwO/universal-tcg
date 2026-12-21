//! One search tree over an independently determinized Riftbound position.

use std::cmp::Ordering;

use tcg_core::{SeatId, random::Xoshiro256PlusPlus};

use super::{
    FpuMode, SearchBudget,
    batch_search::{ActionPrior, LeafEvaluation},
    sample_gumbel, sequential_halving_schedule, sigma_q,
};
use crate::{
    common::schema::{BridgeAction, PublicObsFrame},
    riftbound::adapter::SearchPosition,
};

struct Edge {
    action: BridgeAction,
    probability: f32,
    child: Option<usize>,
}

struct Node {
    parent: Option<usize>,
    actor: SeatId,
    visits: u32,
    value_sum: f32,
    public_value: f32,
    edges: Vec<Edge>,
    position: Option<Box<SearchPosition>>,
    terminal_value: Option<f32>,
}

impl Node {
    fn new(parent: Option<usize>, actor: SeatId, position: Option<SearchPosition>) -> Self {
        Self {
            parent,
            actor,
            visits: 0,
            value_sum: 0.0,
            public_value: 0.0,
            edges: Vec::new(),
            position: position.map(Box::new),
            terminal_value: None,
        }
    }

    fn mean(&self) -> f32 {
        if self.visits == 0 {
            self.public_value
        } else {
            self.value_sum / self.visits as f32
        }
    }

    fn mean_for(&self, actor: SeatId) -> f32 {
        if self.actor == actor {
            self.mean()
        } else {
            -self.mean()
        }
    }
}

pub(super) struct RootPlan {
    /// Root list indices in descending order of (optionally Gumbel-perturbed) logit.
    indices: Vec<usize>,
    perturbed_logits: Vec<f32>,
    phases: Vec<(usize, usize)>,
    root_puct: bool,
    sims_per_world: u32,
    /// True only for a protected action admitted by replacing an ordinary top-K action.
    pub(super) protected_admitted: Vec<bool>,
}

impl RootPlan {
    pub(super) fn new(
        actions: &[ActionPrior],
        budget: &SearchBudget,
        seed: u64,
        is_protected: impl Fn(usize) -> bool,
    ) -> Self {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let logits: Vec<_> = if budget.root_gumbel_scale > 0.0 {
            actions
                .iter()
                .map(|prior| budget.root_gumbel_scale * sample_gumbel(&mut rng) + prior.logit)
                .collect()
        } else {
            actions.iter().map(|prior| prior.logit).collect()
        };
        let count = if budget.root_puct {
            actions.len().min(budget.top_k_actions)
        } else {
            actions
                .len()
                .min(budget.top_k_actions)
                .min(budget.sims_per_world)
        };
        let rank = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]).then_with(|| a.cmp(b));
        let mut ranked: Vec<_> = (0..actions.len()).collect();
        ranked.sort_by(rank);
        let (top, remainder) = ranked.split_at(count);
        let mut indices = top.to_vec();
        let mut protected_admitted = vec![false; actions.len()];
        for &protected in remainder.iter().filter(|&&index| is_protected(index)) {
            let Some(displaced) = indices.iter().rposition(|&index| !is_protected(index)) else {
                break;
            };
            indices[displaced] = protected;
            protected_admitted[protected] = true;
        }
        indices.sort_by(rank);
        let perturbed_logits = indices.iter().map(|&index| logits[index]).collect();
        let phases = if budget.root_puct {
            Vec::new()
        } else {
            sequential_halving_schedule(count, budget.sims_per_world)
        };
        Self {
            indices,
            perturbed_logits,
            phases,
            root_puct: budget.root_puct,
            sims_per_world: u32::try_from(budget.sims_per_world).unwrap_or(u32::MAX),
            protected_admitted,
        }
    }
}

enum RootSelector {
    Puct {
        max_simulations: u32,
        completed: u32,
    },
    Halving(RootHalving),
}

impl RootSelector {
    fn new(plan: &RootPlan) -> Self {
        if plan.root_puct {
            Self::Puct {
                max_simulations: plan.sims_per_world,
                completed: 0,
            }
        } else {
            Self::Halving(RootHalving::new(plan))
        }
    }

    fn is_done(&self) -> bool {
        match self {
            Self::Puct {
                max_simulations,
                completed,
            } => *completed >= *max_simulations,
            Self::Halving(halving) => halving.next_edge().is_none(),
        }
    }
}

struct RootHalving {
    active: Vec<usize>,
    logits: Vec<f32>,
    phases: Vec<(usize, usize)>,
    phase: usize,
    phase_visits: usize,
}

impl RootHalving {
    fn new(plan: &RootPlan) -> Self {
        Self {
            active: (0..plan.indices.len()).collect(),
            logits: plan.perturbed_logits.clone(),
            phases: plan.phases.clone(),
            phase: 0,
            phase_visits: 0,
        }
    }

    fn next_edge(&self) -> Option<usize> {
        (self.phase < self.phases.len()).then(|| self.active[self.phase_visits % self.active.len()])
    }

    fn complete_visit(&mut self, statistics: impl Fn(usize) -> (u32, f32), budget: &SearchBudget) {
        self.phase_visits += 1;
        let (width, visits_each) = self.phases[self.phase];
        if self.phase_visits < width * visits_each {
            return;
        }
        self.phase += 1;
        self.phase_visits = 0;
        if let Some(&(next_width, _)) = self.phases.get(self.phase) {
            let max_visits = (0..self.logits.len())
                .map(|edge| statistics(edge).0)
                .max()
                .unwrap_or(0);
            let score = |edge: usize| {
                self.logits[edge]
                    + sigma_q(
                        statistics(edge).1,
                        max_visits,
                        budget.c_visit,
                        budget.c_scale,
                    )
            };
            self.active
                .sort_by(|&a, &b| score(b).total_cmp(&score(a)).then_with(|| a.cmp(&b)));
            self.active.truncate(next_width);
        }
    }
}

pub(super) struct WorldTree {
    nodes: Vec<Node>,
    indices: Vec<usize>,
    selector: RootSelector,
    pending: Option<usize>,
}

impl WorldTree {
    pub(super) fn new(
        position: SearchPosition,
        priors: &[ActionPrior],
        plan: &RootPlan,
        root_value: f32,
    ) -> Self {
        let mut root = Node::new(None, position.actor(), Some(position));
        root.public_value = root_value;
        root.edges = make_edges(plan.indices.iter().map(|&index| &priors[index]));
        Self {
            nodes: vec![root],
            indices: plan.indices.clone(),
            selector: RootSelector::new(plan),
            pending: None,
        }
    }

    pub(super) fn is_done(&self) -> bool {
        self.selector.is_done()
    }

    pub(super) fn collect(
        &mut self,
        budget: &SearchBudget,
    ) -> Result<Option<PublicObsFrame>, String> {
        let root_edge = match &self.selector {
            RootSelector::Puct {
                max_simulations,
                completed,
            } => {
                if *completed >= *max_simulations {
                    return Ok(None);
                }
                self.uncovered_root_edge(budget)
                    .unwrap_or_else(|| self.puct_edge(0, budget))
            }
            RootSelector::Halving(halving) => {
                let Some(edge) = halving.next_edge() else {
                    return Ok(None);
                };
                edge
            }
        };
        let mut node = self.follow(0, root_edge)?;
        loop {
            if let Some(value) = self.nodes[node].terminal_value {
                self.backup(node, value, budget);
                return Ok(None);
            }
            if self.nodes[node].edges.is_empty() {
                let position = self.nodes[node]
                    .position
                    .as_deref()
                    .ok_or("missing unevaluated position")?;
                let (observation, _) = position.encode();
                self.pending = Some(node);
                return Ok(Some(observation));
            }
            let edge = self.puct_edge(node, budget);
            node = self.follow(node, edge)?;
        }
    }

    fn follow(&mut self, node: usize, edge: usize) -> Result<usize, String> {
        let source = &mut self.nodes[node];
        if let Some(child) = source.edges[edge].child {
            return Ok(child);
        }
        let has_other_unvisited = source
            .edges
            .iter()
            .enumerate()
            .any(|(index, other)| index != edge && other.child.is_none());
        let position = if has_other_unvisited {
            source.position.clone()
        } else {
            source.position.take()
        };
        let mut position = position.ok_or("missing position for unvisited edge")?;
        let outcome = position.apply(&source.edges[edge].action);
        if let Some(error) = outcome.error {
            return Err(error);
        }
        let child = if outcome.done {
            let mut terminal = Node::new(Some(node), source.actor, None);
            terminal.terminal_value = Some(match outcome.winner_seat {
                Some(winner) if winner == source.actor.index() => 1.0,
                Some(_) => -1.0,
                None => 0.0,
            });
            terminal
        } else {
            let mut child = Node::new(Some(node), position.actor(), None);
            child.position = Some(position);
            child
        };
        let child_index = self.nodes.len();
        self.nodes[node].edges[edge].child = Some(child_index);
        self.nodes.push(child);
        Ok(child_index)
    }

    fn uncovered_root_edge(&self, budget: &SearchBudget) -> Option<usize> {
        let minimum = budget.min_key_action_visits_per_world;
        if minimum == 0 {
            return None;
        }
        self.nodes[0]
            .edges
            .iter()
            .take(budget.key_action_coverage_width)
            .enumerate()
            .map(|(index, edge)| {
                let visits = edge.child.map_or(0, |child| self.nodes[child].visits);
                (visits, index)
            })
            .filter(|&(visits, _)| visits < minimum)
            .min()
            .map(|(_, index)| index)
    }

    fn puct_edge(&self, node: usize, budget: &SearchBudget) -> usize {
        let source = &self.nodes[node];
        let explore = budget.c_puct * ((source.visits as f32) + 1.0).sqrt();
        let first_play = self.first_play_value(node, budget);
        let score = |edge: &Edge| {
            let child = edge
                .child
                .map(|index| &self.nodes[index])
                .filter(|child| child.visits > 0);
            let visits = child.map_or(0, |child| child.visits);
            let q = child.map_or(first_play, |child| child.mean_for(source.actor));
            q + explore * edge.probability / (1.0 + visits as f32)
        };
        source
            .edges
            .iter()
            .enumerate()
            .max_by(|(a, lhs), (b, rhs)| score(lhs).total_cmp(&score(rhs)).then_with(|| b.cmp(a)))
            .map_or(0, |(edge, _)| edge)
    }

    fn first_play_value(&self, node: usize, budget: &SearchBudget) -> f32 {
        let source = &self.nodes[node];
        let reduction = if node == 0 {
            budget.root_fpu_reduction
        } else {
            budget.child_fpu_reduction
        };
        let estimate = match budget.fpu_mode {
            FpuMode::PublicValue => source.public_value - reduction,
            FpuMode::ParentMean => source.mean() - reduction,
            FpuMode::KataGo if node == 0 => source.public_value - reduction,
            FpuMode::KataGo => {
                let explored_mass: f32 = source
                    .edges
                    .iter()
                    .filter(|edge| edge.child.is_some_and(|child| self.nodes[child].visits > 0))
                    .map(|edge| edge.probability)
                    .sum();
                source.mean() - reduction * explored_mass.clamp(0.0, 1.0).sqrt()
            }
        };
        estimate.clamp(-1.0, 1.0)
    }

    pub(super) fn pending_position(&self) -> Option<&SearchPosition> {
        self.pending
            .and_then(|index| self.nodes[index].position.as_deref())
    }

    pub(super) fn apply(
        &mut self,
        evaluation: &LeafEvaluation,
        budget: &SearchBudget,
    ) -> Result<(), String> {
        let leaf = self.pending.take().ok_or("world has no pending leaf")?;
        let node = &mut self.nodes[leaf];
        let position = node.position.as_deref().ok_or("missing leaf position")?;
        let actions = ranked_legal_actions(position, &evaluation.actions, budget.top_k_actions);
        if actions.is_empty() {
            return Err("leaf evaluation contains no legal action".into());
        }
        node.edges = make_edges(&actions);
        node.public_value = evaluation.value.clamp(-1.0, 1.0);
        self.backup(leaf, evaluation.value.clamp(-1.0, 1.0), budget);
        Ok(())
    }

    fn backup(&mut self, leaf: usize, value: f32, budget: &SearchBudget) {
        backpropagate(&mut self.nodes, leaf, value);
        let root = &self.nodes[0];
        match &mut self.selector {
            RootSelector::Puct { completed, .. } => {
                *completed = completed.saturating_add(1);
            }
            RootSelector::Halving(halving) => {
                halving.complete_visit(
                    |edge| {
                        root.edges[edge].child.map_or_else(
                            || (0, root.mean()),
                            |index| {
                                let child = &self.nodes[index];
                                (child.visits, child.mean_for(root.actor))
                            },
                        )
                    },
                    budget,
                );
            }
        }
    }

    pub(super) fn simulations(&self) -> u32 {
        self.nodes[0].visits
    }

    pub(super) fn root_statistics(&self, action_count: usize) -> (Vec<f32>, Vec<u32>) {
        let root = &self.nodes[0];
        // Complete unsampled actions with the world's current root evaluation.
        let mut q = vec![root.mean(); action_count];
        let mut visits = vec![0; action_count];
        for (index, edge) in self.indices.iter().copied().zip(&root.edges) {
            if let Some(child) = edge.child.map(|child| &self.nodes[child])
                && child.visits > 0
            {
                q[index] = child.mean_for(root.actor);
                visits[index] = child.visits;
            }
        }
        (q, visits)
    }

    pub(super) fn principal_variation(&self, action_index: usize) -> Vec<BridgeAction> {
        let Some(root_edge) = self.indices.iter().position(|&index| index == action_index) else {
            return Vec::new();
        };
        let mut variation = Vec::new();
        let mut edge = &self.nodes[0].edges[root_edge];
        while let Some(child) = edge.child.map(|index| &self.nodes[index])
            && child.visits > 0
        {
            variation.push(edge.action.clone());
            let next = child
                .edges
                .iter()
                .enumerate()
                .filter_map(|(index, edge)| {
                    edge.child
                        .map(|child| (self.nodes[child].visits, index, edge))
                })
                .max_by(|(a, a_index, _), (b, b_index, _)| {
                    a.cmp(b).then_with(|| b_index.cmp(a_index))
                });
            let Some((_, _, next)) = next else { break };
            edge = next;
        }
        variation
    }
}

fn backpropagate(nodes: &mut [Node], leaf: usize, mut value: f32) {
    let mut index = leaf;
    let mut actor = nodes[leaf].actor;
    loop {
        let node = &mut nodes[index];
        if actor != node.actor {
            value = -value;
            actor = node.actor;
        }
        node.visits += 1;
        node.value_sum += value;
        match node.parent {
            Some(parent) => index = parent,
            None => break,
        }
    }
}

pub(super) fn ranked_legal_actions(
    position: &SearchPosition,
    priors: &[ActionPrior],
    limit: usize,
) -> Vec<ActionPrior> {
    let mut ordered: Vec<_> = priors.iter().collect();
    ordered.sort_by(|a, b| {
        finite_logit(b.logit)
            .total_cmp(&finite_logit(a.logit))
            .then_with(|| {
                let index = |prior: &ActionPrior| match prior.action {
                    BridgeAction::Option(index) => Some(index),
                    _ => None,
                };
                index(a).cmp(&index(b))
            })
    });
    let mut actions: Vec<ActionPrior> = Vec::new();
    for prior in ordered {
        if actions.len() == limit {
            break;
        }
        let mut action = prior.action.clone();
        match &mut action {
            BridgeAction::Set(items) => items.sort_unstable(),
            BridgeAction::Allocate(pairs) => pairs.sort_unstable(),
            _ => {}
        }
        if !actions.iter().any(|existing| existing.action == action)
            && position.accepts_action(&action)
        {
            actions.push(ActionPrior {
                action,
                logit: finite_logit(prior.logit),
            });
        }
    }
    if actions.is_empty()
        && let Some(action) = position.forced_action()
    {
        actions.push(ActionPrior { action, logit: 0.0 });
    }
    actions
}

fn finite_logit(logit: f32) -> f32 {
    if logit.is_finite() { logit } else { -80.0 }
}

pub(super) fn prior_probabilities(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities: Vec<_> = logits.iter().map(|logit| (logit - max).exp()).collect();
    let sum: f32 = probabilities.iter().sum();
    for probability in &mut probabilities {
        *probability /= sum;
    }
    probabilities
}

fn make_edges<'a>(priors: impl IntoIterator<Item = &'a ActionPrior>) -> Vec<Edge> {
    let priors: Vec<_> = priors.into_iter().collect();
    let logits: Vec<_> = priors.iter().map(|prior| prior.logit).collect();
    priors
        .into_iter()
        .zip(prior_probabilities(&logits))
        .map(|(prior, probability)| Edge {
            action: prior.action.clone(),
            probability,
            child: None,
        })
        .collect()
}

pub(super) fn compare_statistics(a: (bool, f32, f32), b: (bool, f32, f32)) -> Ordering {
    a.0.cmp(&b.0)
        .then_with(|| a.1.total_cmp(&b.1))
        .then_with(|| a.2.total_cmp(&b.2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backup_flips_only_when_the_actor_changes() {
        let first = SeatId::new(0).unwrap();
        let second = SeatId::new(1).unwrap();
        let mut nodes = [
            Node::new(None, first, None),
            Node::new(Some(0), first, None),
            Node::new(Some(1), second, None),
            Node::new(Some(2), second, None),
            Node::new(Some(3), first, None),
        ];
        backpropagate(&mut nodes, 4, 0.5);
        backpropagate(&mut nodes, 3, 1.0);
        assert_eq!(
            nodes.map(|node| (node.visits, node.value_sum)),
            [(2, -0.5), (2, -0.5), (2, 0.5), (2, 0.5), (1, 0.5)]
        );
    }

    #[test]
    fn halving_uses_q_after_equal_visits_and_drops_weak_candidates() {
        let budget = SearchBudget::fast();
        let plan = RootPlan {
            indices: vec![0, 1, 2, 3],
            perturbed_logits: vec![0.3, 0.2, 0.1, -0.2],
            phases: sequential_halving_schedule(4, 12),
            root_puct: false,
            sims_per_world: 12,
            protected_admitted: vec![false; 4],
        };
        let mut halving = RootHalving::new(&plan);
        let mut order = Vec::new();
        let mut visits = [0; 4];
        while let Some(edge) = halving.next_edge() {
            order.push(edge);
            visits[edge] += 1;
            let q = [0.0, 0.45, -0.7, 0.8];
            halving.complete_visit(|edge| (visits[edge], q[edge]), &budget);
        }
        assert_eq!(order, [0, 1, 2, 3, 3, 1, 3, 1, 3, 1, 3, 1]);
        assert_eq!(visits, [1, 5, 1, 5]);
    }

    #[test]
    fn tournament_root_plan_is_deterministic_without_gumbel_noise() {
        let actions: Vec<_> = (0..6)
            .map(|i| ActionPrior {
                action: BridgeAction::Option(i),
                logit: -(f32::from(i) * 0.2),
            })
            .collect();
        let budget = SearchBudget::tournament();
        let plan_a = RootPlan::new(&actions, &budget, 1, |_| false);
        let plan_b = RootPlan::new(&actions, &budget, 999_999, |_| false);
        assert!(plan_a.root_puct);
        assert_eq!(plan_a.indices, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(plan_a.indices, plan_b.indices);
        assert_eq!(plan_a.perturbed_logits, plan_b.perturbed_logits);
    }

    #[test]
    fn root_puct_backtracks_when_initial_favorite_is_refuted() {
        let actor = SeatId::new(0).unwrap();
        let mut root = Node::new(None, actor, None);
        root.public_value = 0.0;
        root.edges = vec![
            Edge {
                action: BridgeAction::Option(0),
                probability: 0.70,
                child: Some(1),
            },
            Edge {
                action: BridgeAction::Option(1),
                probability: 0.30,
                child: Some(2),
            },
        ];
        let mut child0 = Node::new(Some(0), actor, None);
        child0.visits = 10;
        child0.value_sum = -4.0; // Q = -0.40 (refuted!)
        let mut child1 = Node::new(Some(0), actor, None);
        child1.visits = 5;
        child1.value_sum = 1.5; // Q = +0.30 (strong!)
        root.visits = 15;
        root.value_sum = -2.5;
        let tree = WorldTree {
            nodes: vec![root, child0, child1],
            indices: vec![0, 1],
            selector: RootSelector::Puct {
                max_simulations: 64,
                completed: 15,
            },
            pending: None,
        };
        let budget = SearchBudget {
            c_puct: 1.5,
            ..SearchBudget::fast()
        };
        assert_eq!(tree.puct_edge(0, &budget), 1);
    }

    #[test]
    fn top_k_hard_admits_pass_and_end_turn_ranked_fifteenth_and_twentieth() {
        let actions: Vec<_> = (0..24)
            .map(|idx| ActionPrior {
                action: BridgeAction::Option(idx),
                logit: -f32::from(idx),
            })
            .collect();
        let budget = SearchBudget {
            top_k_actions: 8,
            ..SearchBudget::fast()
        };
        let plan = RootPlan::new(&actions, &budget, 43, |index| matches!(index, 14 | 19));
        assert_eq!(plan.indices, [0, 1, 2, 3, 4, 5, 14, 19]);
        assert_eq!(
            plan.protected_admitted
                .iter()
                .enumerate()
                .filter_map(|(index, &admitted)| admitted.then_some(index + 1))
                .collect::<Vec<_>>(),
            [15, 20]
        );
        let already_admitted = RootPlan::new(&actions, &budget, 43, |index| index == 3);
        assert_eq!(already_admitted.indices, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(!already_admitted.protected_admitted[3]);
    }

    #[test]
    fn fpu_modes_match_frozen_root_and_internal_values() {
        let actor = SeatId::new(0).unwrap();
        let mut root = Node::new(None, actor, None);
        root.public_value = 0.7;
        root.visits = 10;
        root.value_sum = 3.0;
        let mut internal = Node::new(Some(0), actor, None);
        internal.public_value = 0.5;
        internal.visits = 4;
        internal.value_sum = -0.8;
        internal.edges = vec![
            Edge {
                action: BridgeAction::Option(0),
                probability: 0.25,
                child: Some(2),
            },
            Edge {
                action: BridgeAction::Option(1),
                probability: 0.75,
                child: None,
            },
        ];
        let mut explored = Node::new(Some(1), actor, None);
        explored.visits = 3;
        let tree = WorldTree {
            nodes: vec![root, internal, explored],
            indices: Vec::new(),
            selector: RootSelector::Puct {
                max_simulations: 24,
                completed: 10,
            },
            pending: None,
        };
        let mut budget = SearchBudget {
            root_fpu_reduction: 0.1,
            child_fpu_reduction: 0.4,
            ..SearchBudget::fast()
        };
        for (mode, root, internal) in [
            (FpuMode::PublicValue, 0.6, 0.1),
            (FpuMode::KataGo, 0.6, -0.4),
            (FpuMode::ParentMean, 0.2, -0.6),
        ] {
            budget.fpu_mode = mode;
            assert!(
                (tree.first_play_value(0, &budget) - root).abs() < 1e-6,
                "{mode:?}"
            );
            assert!(
                (tree.first_play_value(1, &budget) - internal).abs() < 1e-6,
                "{mode:?}"
            );
        }
        budget.child_fpu_reduction = 4.0;
        assert_eq!(tree.first_play_value(1, &budget), -1.0);
    }

    #[test]
    fn public_value_and_katago_explore_after_refutation_while_parent_mean_stays_locked() {
        let actor = SeatId::new(0).unwrap();
        let mut root = Node::new(None, actor, None);
        root.public_value = 0.2;
        root.edges = vec![
            Edge {
                action: BridgeAction::Option(0),
                probability: 0.95,
                child: Some(1),
            },
            Edge {
                action: BridgeAction::Option(1),
                probability: 0.05,
                child: None,
            },
        ];
        let refuted = Node::new(Some(0), actor, None);
        let mut tree = WorldTree {
            nodes: vec![root, refuted],
            indices: vec![0, 1],
            selector: RootSelector::Puct {
                max_simulations: 24,
                completed: 0,
            },
            pending: None,
        };
        let mut budget = SearchBudget::fast();
        assert_eq!(tree.puct_edge(0, &budget), 0);
        for _ in 0..4 {
            tree.backup(1, -0.8, &budget);
        }
        assert_eq!(tree.puct_edge(0, &budget), 1);
        budget.fpu_mode = FpuMode::KataGo;
        assert_eq!(tree.puct_edge(0, &budget), 1);
        budget.fpu_mode = FpuMode::ParentMean;
        assert_eq!(tree.puct_edge(0, &budget), 0);
    }

    #[test]
    fn key_root_actions_get_coverage_before_puct_even_for_small_budgets() {
        let actor = SeatId::new(0).unwrap();
        let mut root = Node::new(None, actor, None);
        root.edges = (0_u16..3)
            .map(|index| Edge {
                action: BridgeAction::Option(index),
                probability: [0.95, 0.04, 0.01][index as usize],
                child: Some(index as usize + 1),
            })
            .collect();
        let mut tree = WorldTree {
            nodes: vec![
                root,
                Node::new(Some(0), actor, None),
                Node::new(Some(0), actor, None),
                Node::new(Some(0), actor, None),
            ],
            indices: vec![0, 1, 2],
            selector: RootSelector::Puct {
                max_simulations: 4,
                completed: 0,
            },
            pending: None,
        };
        let budget = SearchBudget {
            min_key_action_visits_per_world: 2,
            key_action_coverage_width: 2,
            ..SearchBudget::fast()
        };
        let order: Vec<_> = (0..4)
            .map(|_| {
                let selected = tree.uncovered_root_edge(&budget).unwrap();
                tree.backup(selected + 1, 0.25, &budget);
                selected
            })
            .collect();
        assert_eq!(order, [0, 1, 0, 1]);
        assert_eq!(tree.root_statistics(3).1, [2, 2, 0]);
        assert_eq!(tree.uncovered_root_edge(&budget), None);
        assert!(tree.is_done());
    }
}
