//! One search tree over an independently determinized Riftbound position.

use std::cmp::Ordering;

use tcg_core::{SeatId, random::Xoshiro256PlusPlus};

use super::{
    SearchBudget,
    batch_search::{ActionPrior, LeafEvaluation},
    sample_gumbel, sequential_halving_schedule, sigma_q,
};
use crate::{
    common::schema::{BridgeAction, PublicObsFrame},
    riftbound::adapter::SearchPosition,
};

const C_PUCT: f32 = 1.5;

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
    /// Root list indices in descending order of perturbed logit.
    indices: Vec<usize>,
    perturbed_logits: Vec<f32>,
    phases: Vec<(usize, usize)>,
}

impl RootPlan {
    pub(super) fn new(actions: &[ActionPrior], budget: &SearchBudget, seed: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let logits: Vec<_> = actions
            .iter()
            .map(|prior| sample_gumbel(&mut rng) + prior.logit)
            .collect();
        let count = actions
            .len()
            .min(budget.top_k_actions)
            .min(budget.sims_per_world);
        let mut indices: Vec<_> = (0..actions.len()).collect();
        indices.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
        indices.truncate(count);
        let perturbed_logits = indices.iter().map(|&index| logits[index]).collect();
        Self {
            indices,
            perturbed_logits,
            phases: sequential_halving_schedule(count, budget.sims_per_world),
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
    halving: RootHalving,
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
            halving: RootHalving::new(plan),
            pending: None,
        }
    }

    pub(super) fn is_done(&self) -> bool {
        self.halving.next_edge().is_none()
    }

    pub(super) fn collect(
        &mut self,
        budget: &SearchBudget,
    ) -> Result<Option<PublicObsFrame>, String> {
        let Some(root_edge) = self.halving.next_edge() else {
            return Ok(None);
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
            let edge = self.puct_edge(node);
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

    fn puct_edge(&self, node: usize) -> usize {
        let source = &self.nodes[node];
        let explore = C_PUCT * (source.visits as f32).sqrt();
        let score = |edge: &Edge| {
            let child = edge.child.map(|index| &self.nodes[index]);
            let visits = child.map_or(0, |child| child.visits);
            let q = child.map_or_else(|| source.mean(), |child| child.mean_for(source.actor));
            q + explore * edge.probability / (1.0 + visits as f32)
        };
        source
            .edges
            .iter()
            .enumerate()
            .max_by(|(a, lhs), (b, rhs)| score(lhs).total_cmp(&score(rhs)).then_with(|| b.cmp(a)))
            .map_or(0, |(edge, _)| edge)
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
        self.halving.complete_visit(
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
    ordered.sort_by(|a, b| finite_logit(b.logit).total_cmp(&finite_logit(a.logit)));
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
}
