//! Optional action coverage. A round charges only real traversals of admitted edges.
//! Never insert sampled edges into the policy or change their model probability.
use super::{Node, Position, V4SearchBudget, Xoshiro256PlusPlus, sample_gumbel};
use std::collections::BTreeMap;

pub(super) struct Schedule<A> {
    active: Vec<(A, f32)>,
    offset: usize,
    halving: bool,
}

impl<P: Position> Node<P> {
    pub(super) fn explore_action(
        &mut self,
        b: &V4SearchBudget,
        depth: usize,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Option<P::Action> {
        if depth > 10 || b.first_budget == 0 || self.noisy || self.policy.edges.len() < 2 {
            return None;
        }
        let edges = &self.policy.edges;
        let state = &self.state;
        let schedule = self.explore.get_or_insert_with(|| {
            let halving = b.exploration == "gumbel_sh";
            let mut by_source = BTreeMap::new();
            for (a, e) in edges {
                let Some(key) = state.tactical_key(a) else {
                    continue;
                };
                let best = by_source.entry(key).or_insert((a, e.log_pi));
                if e.log_pi > best.1 {
                    *best = (a, e.log_pi);
                }
            }
            let mut active: Vec<_> = by_source
                .into_values()
                .map(|(a, logp)| {
                    let priority = if halving {
                        logp * 0.2 + sample_gumbel(rng)
                    } else {
                        logp
                    };
                    (a.clone(), priority)
                })
                .collect();
            active.sort_by(|a, b| b.1.total_cmp(&a.1));
            // Up to 2k rounds including the winning singleton for halving.
            // Reserve at least one ordinary PUCT visit on small budgets.
            let cap =
                (b.first_budget >> (depth / 4)).min((b.sims_per_world as usize).saturating_sub(1));
            active.truncate(if halving {
                cap.min(8).min(b.sims_per_world as usize / 3)
            } else {
                cap
            });
            Box::new(Schedule {
                active,
                offset: 0,
                halving,
            })
        });
        if schedule.offset == schedule.active.len() {
            if !schedule.halving || schedule.active.len() <= 1 {
                return None;
            }
            // Fixed Gumbel draw per source. One additional simulation per survivor in each round.
            let rank = |(a, g): &(P::Action, f32)| *g + 4. * edges[a].q(self.value);
            schedule.active.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
            schedule.active.truncate(schedule.active.len().div_ceil(2));
            schedule.offset = 0;
        }
        let action = schedule.active[schedule.offset].0.clone();
        schedule.offset += 1;
        Some(action)
    }
}

#[cfg(feature = "python")]
pub(crate) type TraceNode<A> = (usize, usize, u8, Vec<A>, Vec<(usize, i64, u64, u32)>, bool);

#[cfg(feature = "python")]
impl<P: Position> super::Search<P> {
    pub(crate) fn diagnostic_position(&self, world: usize, node: usize) -> Option<&P> {
        let t = self.trees.get(world)?;
        let state = &t.nodes.get(node)?.state;
        (state.actor() == t.nodes.first()?.state.actor()).then_some(state.as_ref())
    }
    /// Explicit offline diagnostics. Neither observations nor hidden engine states are exported.
    pub(crate) fn diagnostic_tree<A>(&self, wire: impl Fn(&P::Action) -> A) -> Vec<TraceNode<A>> {
        let mut nodes = Vec::new();
        for (w, tree) in self.trees.iter().enumerate() {
            for (i, node) in tree.nodes.iter().enumerate() {
                let mut used = Vec::new();
                for (j, e) in node.policy.edges.values().enumerate() {
                    let child = match e.child {
                        None => continue,
                        Some(super::Child::Node(k)) => k as i64,
                        Some(super::Child::Winner(winner)) => -1 - i64::from(winner),
                    };
                    used.push((j, child, e.first, e.traversals()));
                }
                nodes.push((
                    w,
                    i,
                    node.state.actor(),
                    node.policy.edges.keys().map(&wire).collect(),
                    used,
                    node.auto,
                ));
            }
        }
        nodes
    }
}
