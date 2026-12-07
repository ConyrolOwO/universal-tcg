//! Belief-weighted Gumbel-IS-MCTS with batched public leaf evaluations.
//!
//! Implements the exact core mathematical building blocks of Stage 3 search:
//! - Belief + uniform floor world weight mixing (`0.75 * p_belief + 0.25 * p_uniform`).
//! - Gumbel-Top-k + Sequential Halving root allocation for small budgets (16–64 sims).
//! - Risk-averse cross-world voting (`mean(Q) - lambda * std(Q)`) to guard against
//!   opponent counter-spells / high-variance lines.

use serde::{Deserialize, Serialize};
pub use tcg_core::mix_belief_with_floor;
use tcg_core::random::{RngSource, uniform_below};

mod batch_search;
mod tree;

pub use batch_search::{ActionPrior, LeafEvaluation, LeafMeta, MctsBatchSearch, RootSpec};
pub use batch_search::{MctsCandidate, MctsSearchOutput};

/// Search budget profile (`ex-it-train`, `neural-v2-fast`, `neural-v2-tournament`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchBudget {
    pub profile_name: String,
    pub num_worlds: usize,
    pub sims_per_world: usize,
    pub top_k_actions: usize,
    pub belief_uniform_floor: f32,
    pub risk_lambda: f32,
    pub c_visit: f32,
    pub c_scale: f32,
    pub deadline_ms: u64,
}

impl SearchBudget {
    pub fn ex_it_train() -> Self {
        Self {
            profile_name: "ex-it-train".into(),
            num_worlds: 4,
            sims_per_world: 24,
            top_k_actions: 8,
            belief_uniform_floor: 0.25,
            risk_lambda: 0.15,
            c_visit: 50.0,
            c_scale: 1.0,
            deadline_ms: 500,
        }
    }

    pub fn fast() -> Self {
        Self {
            profile_name: "neural-v2-fast".into(),
            num_worlds: 8,
            sims_per_world: 32,
            top_k_actions: 12,
            belief_uniform_floor: 0.25,
            risk_lambda: 0.15,
            c_visit: 50.0,
            c_scale: 1.0,
            deadline_ms: 300,
        }
    }

    pub fn tournament() -> Self {
        Self {
            profile_name: "neural-v2-tournament".into(),
            num_worlds: 16,
            sims_per_world: 64,
            top_k_actions: 12,
            belief_uniform_floor: 0.25,
            risk_lambda: 0.15,
            c_visit: 50.0,
            c_scale: 1.0,
            deadline_ms: 2_000,
        }
    }
}

/// Deterministic Gumbel(0, 1) draw derived from `RngSource` (zero `rand` dependency).
pub fn sample_gumbel<R: RngSource>(rng: &mut R) -> f32 {
    let bits = uniform_below(rng, 1_000_000).unwrap_or(500_000);
    let u = ((bits as f64) + 0.5) / 1_000_000.0;
    (-(-u.ln()).ln()) as f32
}

/// Compute Gumbel AlphaZero monotone Q transformation `sigma(q)`.
pub fn sigma_q(q_value: f32, max_visits: u32, c_visit: f32, c_scale: f32) -> f32 {
    (c_visit + max_visits as f32) * c_scale * q_value
}

/// Per-action statistics aggregated across `M` determinized worlds.
#[derive(Clone, Debug)]
pub struct RootVoteResult {
    pub best_action: usize,
    pub improved_policy: Vec<f32>,
    pub q_means: Vec<f32>,
    pub q_stds: Vec<f32>,
    pub risk_scores: Vec<f32>,
}

/// Risk-averse cross-world voting (`mean(Q) - lambda * std(Q)`) plus improved root policy.
pub fn aggregate_cross_world_votes(
    prior_logits: &[f32],
    per_world_q: &[Vec<f32>],
    per_world_visits: &[Vec<u32>],
    budget: &SearchBudget,
) -> RootVoteResult {
    let n = prior_logits.len();
    assert!(n > 0, "root must have at least one legal action");
    let worlds = per_world_q.len().max(1) as f32;
    let mut q_means = vec![0.0_f32; n];
    let mut q_stds = vec![0.0_f32; n];
    let mut total_visits = vec![0_u32; n];

    for a in 0..n {
        let mut sum = 0.0_f32;
        let mut vis = 0_u32;
        for w in 0..per_world_q.len() {
            sum += per_world_q[w][a];
            vis = vis.saturating_add(per_world_visits[w][a]);
        }
        let mean = sum / worlds;
        let mut var_sum = 0.0_f32;
        for world_q in per_world_q {
            let diff = world_q[a] - mean;
            var_sum += diff * diff;
        }
        q_means[a] = mean;
        q_stds[a] = (var_sum / worlds).sqrt();
        total_visits[a] = vis;
    }

    let max_visits = total_visits.iter().copied().max().unwrap_or(0);
    let mean_max_visits = (max_visits as f32 / worlds).round() as u32;
    let mut risk_scores = vec![0.0_f32; n];
    let mut improved_logits = vec![0.0_f32; n];
    for a in 0..n {
        risk_scores[a] = q_means[a] - budget.risk_lambda * q_stds[a];
        improved_logits[a] = prior_logits[a]
            + sigma_q(
                risk_scores[a],
                mean_max_visits,
                budget.c_visit,
                budget.c_scale,
            );
    }

    let max_logit = improved_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut improved_policy: Vec<f32> = improved_logits
        .iter()
        .map(|&x| (x - max_logit).exp())
        .collect();
    let z: f32 = improved_policy.iter().sum();
    for p in &mut improved_policy {
        *p /= z.max(1e-12);
    }

    let visit_tier = max_visits.div_ceil(2);
    let best_action = risk_scores
        .iter()
        .enumerate()
        .filter(|(index, _)| total_visits[*index] >= visit_tier)
        .max_by(|(a_idx, a), (b_idx, b)| {
            a.total_cmp(b)
                .then_with(|| prior_logits[*a_idx].total_cmp(&prior_logits[*b_idx]))
                .then_with(|| b_idx.cmp(a_idx))
        })
        .map(|(idx, _)| idx)
        .unwrap_or(0);

    RootVoteResult {
        best_action,
        improved_policy,
        q_means,
        q_stds,
        risk_scores,
    }
}

/// Partition `sims_per_world` across Sequential Halving phases for `k` top actions.
pub fn sequential_halving_schedule(k: usize, sims_per_world: usize) -> Vec<(usize, usize)> {
    if k <= 1 || sims_per_world == 0 {
        return vec![(k.max(1), sims_per_world)];
    }
    let phases = (k - 1).ilog2() as usize + 1;
    let mut schedule = Vec::with_capacity(phases + 1);
    let mut active = k.min(sims_per_world);
    let mut remaining = sims_per_world;
    for phase in 0..phases {
        let phases_left = phases - phase;
        let phase_budget = (remaining / phases_left).max(active);
        let visits_each = phase_budget / active;
        schedule.push((active, visits_each));
        remaining -= visits_each * active;
        if remaining == 0 {
            break;
        }
        active = (active / 2).max(1).min(remaining);
    }
    if remaining > 0 {
        schedule.push((1, remaining));
    }
    schedule
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn risk_averse_vote_prefers_stable_line_over_high_variance_gamble() {
        let budget = SearchBudget::fast();
        let prior = vec![0.0, 0.0];
        // Action 0: stable +0.55 across all 4 worlds (mean 0.55, std 0.0)
        // Action 1: +0.90 in 2 worlds, +0.22 in 2 worlds (mean 0.56, std 0.34 -> risk score 0.509)
        let q = vec![
            vec![0.55, 0.90],
            vec![0.55, 0.90],
            vec![0.55, 0.22],
            vec![0.55, 0.22],
        ];
        let v = vec![vec![8, 8]; 4];
        let res = aggregate_cross_world_votes(&prior, &q, &v, &budget);
        assert_eq!(res.best_action, 0);
        assert!((res.improved_policy.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn belief_floor_prevents_overconfident_zeros() {
        let mixed = mix_belief_with_floor(&[1.0, 0.0, 0.0, 0.0], 0.25);
        assert!(mixed[1] > 0.05);
        assert!((mixed.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn duplicating_worlds_does_not_sharpen_the_improved_policy() {
        let mut budget = SearchBudget::fast();
        budget.c_visit = 0.0;
        let one =
            aggregate_cross_world_votes(&[0.0, 0.0], &[vec![0.0, 0.25]], &[vec![6, 6]], &budget);
        let many = aggregate_cross_world_votes(
            &[0.0, 0.0],
            &vec![vec![0.0, 0.25]; 16],
            &vec![vec![6, 6]; 16],
            &budget,
        );
        assert_eq!(one.improved_policy, many.improved_policy);
        assert!(many.improved_policy[1] < 0.9);
    }

    #[test]
    fn an_underexplored_candidate_cannot_win_the_risk_vote() {
        let budget = SearchBudget::fast();
        let vote = aggregate_cross_world_votes(
            &[0.0, 0.0, 3.0],
            &[vec![0.4, 0.38, 0.99], vec![0.4, 0.44, 0.99]],
            &[vec![8, 4, 2], vec![8, 4, 0]],
            &budget,
        );
        assert_eq!(vote.best_action, 1);
    }

    #[test]
    fn halving_allocates_every_simulation_in_even_rounds() {
        for actions in 1..=64 {
            for simulations in 1..=128 {
                let schedule = sequential_halving_schedule(actions, simulations);
                assert_eq!(schedule[0].0, actions.min(simulations));
                assert_eq!(
                    schedule.iter().map(|(n, visits)| n * visits).sum::<usize>(),
                    simulations
                );
                for phase in schedule.windows(2) {
                    assert!(phase[1].0 <= (phase[0].0 / 2).max(1));
                }
            }
        }
    }
}
