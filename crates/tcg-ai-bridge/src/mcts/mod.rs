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

/// How cross-world root statistics select `best_action`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VoteMode {
    /// Select by prior-regularized risk-adjusted `improved_logits` among high-visit moves.
    ImprovedPolicy,
    /// Classic IS-MCTS voting: select by highest total visit count summed across worlds.
    TotalVisits,
}

/// First-play urgency for an unvisited action.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum FpuMode {
    /// Anchor first play to the source node's public network value.
    #[default]
    PublicValue,
    /// Use a public root anchor and an internal reduction scaled by explored policy mass.
    KataGo,
    /// Anchor first play to the source node's search mean.
    ParentMean,
}

/// Search budget profile (`ex-it-train`, `neural-v3-fast`, `neural-v3-tournament`).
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
    pub c_puct: f32,
    pub root_puct: bool,
    pub root_gumbel_scale: f32,
    pub vote_mode: VoteMode,
    pub deadline_ms: u64,
    #[serde(default)]
    pub fpu_mode: FpuMode,
    #[serde(default)]
    pub root_fpu_reduction: f32,
    #[serde(default = "default_child_fpu_reduction")]
    pub child_fpu_reduction: f32,
    #[serde(default)]
    pub min_key_action_visits_per_world: u32,
    #[serde(default = "default_key_action_coverage_width")]
    pub key_action_coverage_width: usize,
}

fn default_child_fpu_reduction() -> f32 {
    0.15
}

fn default_key_action_coverage_width() -> usize {
    4
}

impl SearchBudget {
    pub fn ex_it_train() -> Self {
        Self::preset("ex-it-train", 4, 24, 8, 2_000)
    }

    pub fn fast() -> Self {
        Self::preset("neural-v3-fast", 8, 32, 12, 500)
    }

    pub fn tournament() -> Self {
        Self::preset("neural-v3-tournament", 16, 64, 16, 2_000)
    }

    fn preset(
        profile_name: &str,
        num_worlds: usize,
        sims_per_world: usize,
        top_k_actions: usize,
        deadline_ms: u64,
    ) -> Self {
        Self {
            profile_name: profile_name.into(),
            num_worlds,
            sims_per_world,
            top_k_actions,
            belief_uniform_floor: 0.25,
            risk_lambda: 0.05,
            c_visit: 15.0,
            c_scale: 0.35,
            c_puct: 1.0,
            root_puct: true,
            root_gumbel_scale: 0.0,
            vote_mode: VoteMode::ImprovedPolicy,
            deadline_ms,
            fpu_mode: FpuMode::PublicValue,
            root_fpu_reduction: 0.0,
            child_fpu_reduction: default_child_fpu_reduction(),
            min_key_action_visits_per_world: 0,
            key_action_coverage_width: default_key_action_coverage_width(),
        }
    }
}

/// Deterministic Gumbel(0, 1) draw derived from `RngSource` (zero `rand` dependency).
pub fn sample_gumbel<R: RngSource>(rng: &mut R) -> f32 {
    let bits = uniform_below(rng, 1_000_000).unwrap_or(500_000);
    let u = ((bits as f64) + 0.5) / 1_000_000.0;
    (-(-u.ln()).ln()) as f32
}

/// Compute Gumbel AlphaZero monotone Q transformation `sigma(q)` scaled for `q in [-1, 1]`.
pub fn sigma_q(q_value: f32, max_visits: u32, c_visit: f32, c_scale: f32) -> f32 {
    (c_visit + max_visits as f32) * c_scale * (0.5 * q_value)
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

/// World-weighted risk-averse voting (`mean(Q) - lambda * std(Q)`) and improved root policy.
///
/// A world where an action was skipped contributes its root search mean, or
/// that world's supplied public estimate if no simulations completed there.
/// An action skipped everywhere uses the shared completed-simulation fallback.
pub fn aggregate_cross_world_votes(
    prior_logits: &[f32],
    per_world_q: &[Vec<f32>],
    per_world_visits: &[Vec<u32>],
    budget: &SearchBudget,
    world_weights: Option<&[f32]>,
) -> Result<RootVoteResult, String> {
    let n = prior_logits.len();
    let world_count = per_world_q.len();
    if n == 0
        || prior_logits.iter().any(|value| !value.is_finite())
        || world_count != per_world_visits.len()
        || per_world_q
            .iter()
            .any(|row| row.len() != n || row.iter().any(|value| !value.is_finite()))
        || per_world_visits.iter().any(|row| row.len() != n)
    {
        return Err("invalid root voting dimensions or non-finite estimates".into());
    }
    let weights = normalized_world_weights(world_count, world_weights)?;
    Ok(vote_across_worlds(
        prior_logits,
        per_world_q,
        per_world_visits,
        budget,
        &weights,
    ))
}

fn normalized_world_weights(count: usize, weights: Option<&[f32]>) -> Result<Vec<f64>, String> {
    let Some(weights) = weights else {
        return Ok(vec![1.0 / count.max(1) as f64; count]);
    };
    if weights.len() != count
        || weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
    {
        return Err(
            "world weights must match the world count and be finite and nonnegative".into(),
        );
    }
    let sum: f64 = weights.iter().copied().map(f64::from).sum();
    if count > 0 && sum <= 0.0 {
        return Err("world weights must have positive total mass".into());
    }
    Ok(weights
        .iter()
        .map(|&weight| f64::from(weight) / sum)
        .collect())
}

/// Aggregate already validated internal rows whose worlds all have equal mass.
pub(super) fn vote_sampled_worlds(
    prior_logits: &[f32],
    per_world_q: &[Vec<f32>],
    per_world_visits: &[Vec<u32>],
    budget: &SearchBudget,
) -> RootVoteResult {
    let count = per_world_q.len();
    vote_across_worlds(
        prior_logits,
        per_world_q,
        per_world_visits,
        budget,
        &vec![1.0 / count.max(1) as f64; count],
    )
}

fn vote_across_worlds(
    prior_logits: &[f32],
    per_world_q: &[Vec<f32>],
    per_world_visits: &[Vec<u32>],
    budget: &SearchBudget,
    weights: &[f64],
) -> RootVoteResult {
    let n = prior_logits.len();
    let active_worlds = weights.iter().filter(|&&weight| weight > 0.0).count();
    let mut q_means = vec![0.0_f32; n];
    let mut q_stds = vec![0.0_f32; n];
    let mut total_visits = vec![0_u32; n];

    let mut global_q_sum = 0.0_f64;
    let mut global_visits = 0.0_f64;
    let worlds: Vec<_> = per_world_q
        .iter()
        .zip(per_world_visits)
        .zip(weights)
        .filter_map(|((q, visits), &weight)| {
            if weight == 0.0 {
                return None;
            }
            let mut world_sum = 0.0;
            let mut world_visits = 0_u64;
            for ((&q, &visits), total) in q.iter().zip(visits).zip(&mut total_visits) {
                world_sum += f64::from(q) * f64::from(visits);
                world_visits += u64::from(visits);
                *total = total.saturating_add(visits);
            }
            global_q_sum += weight * world_sum;
            global_visits += weight * world_visits as f64;
            let fallback = (world_visits > 0).then(|| world_sum / world_visits as f64);
            Some((q, visits, weight, fallback))
        })
        .collect();
    let completed_fallback = (global_visits > 0.0).then(|| global_q_sum / global_visits);

    for a in 0..n {
        let estimate = |q: &[f32], visits: &[u32], fallback: Option<f64>| {
            if visits[a] > 0 {
                f64::from(q[a])
            } else {
                fallback.unwrap_or(f64::from(q[a]))
            }
        };
        if total_visits[a] > 0 {
            let mean: f64 = worlds
                .iter()
                .map(|&(q, visits, weight, fallback)| weight * estimate(q, visits, fallback))
                .sum();
            let variance: f64 = worlds
                .iter()
                .map(|&(q, visits, weight, fallback)| {
                    weight * (estimate(q, visits, fallback) - mean).powi(2)
                })
                .sum();
            q_means[a] = mean as f32;
            q_stds[a] = variance.sqrt() as f32;
        } else {
            q_means[a] = completed_fallback.unwrap_or_else(|| {
                worlds
                    .iter()
                    .map(|&(q, _, weight, _)| weight * f64::from(q[a]))
                    .sum()
            }) as f32;
        }
    }

    let max_visits = total_visits.iter().copied().max().unwrap_or(0);
    let mean_max_visits = (f64::from(max_visits) / active_worlds.max(1) as f64).round() as u32;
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

    let best_action = if max_visits == 0 {
        (0..n)
            .max_by(|&a, &b| {
                prior_logits[a]
                    .total_cmp(&prior_logits[b])
                    .then_with(|| b.cmp(&a))
            })
            .unwrap_or(0)
    } else {
        match budget.vote_mode {
            VoteMode::TotalVisits => (0..n)
                .max_by(|&a, &b| {
                    total_visits[a]
                        .cmp(&total_visits[b])
                        .then_with(|| improved_logits[a].total_cmp(&improved_logits[b]))
                        .then_with(|| prior_logits[a].total_cmp(&prior_logits[b]))
                        .then_with(|| b.cmp(&a))
                })
                .unwrap_or(0),
            VoteMode::ImprovedPolicy => {
                let visit_tier = max_visits.div_ceil(2);
                (0..n)
                    .filter(|&index| total_visits[index] >= visit_tier)
                    .max_by(|&a, &b| {
                        improved_logits[a]
                            .total_cmp(&improved_logits[b])
                            .then_with(|| total_visits[a].cmp(&total_visits[b]))
                            .then_with(|| prior_logits[a].total_cmp(&prior_logits[b]))
                            .then_with(|| b.cmp(&a))
                    })
                    .unwrap_or(0)
            }
        }
    };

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
        let res = vote_sampled_worlds(&prior, &q, &v, &budget);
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
        let one = vote_sampled_worlds(&[0.0, 0.0], &[vec![0.0, 0.25]], &[vec![6, 6]], &budget);
        let many = vote_sampled_worlds(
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
        let vote = vote_sampled_worlds(
            &[0.0, 0.0, 3.0],
            &[vec![0.4, 0.38, 0.99], vec![0.4, 0.44, 0.99]],
            &[vec![8, 4, 2], vec![8, 4, 0]],
            &budget,
        );
        assert_eq!(vote.best_action, 1);
    }

    #[test]
    fn high_prior_action_is_not_overridden_by_tiny_q_noise() {
        let budget = SearchBudget::tournament();
        // 98.9% vs 0.2% prior (~6.2 logit gap); +0.001 Q noise must not flip best_action.
        let vote = vote_sampled_worlds(
            &[6.2, 0.0],
            &vec![vec![-0.154, -0.153]; 16],
            &vec![vec![12, 10]; 16],
            &budget,
        );
        assert_eq!(vote.best_action, 0);
    }

    #[test]
    fn genuine_tactical_q_advantage_overrides_moderate_prior() {
        let budget = SearchBudget::tournament();
        // 80% vs 20% prior (~1.39 logit gap); genuine +0.25 Q gain easily overrides prior.
        let vote = vote_sampled_worlds(
            &[1.39, 0.0],
            &vec![vec![-0.10, 0.15]; 16],
            &vec![vec![20, 36]; 16],
            &budget,
        );
        assert_eq!(vote.best_action, 1);
    }

    #[test]
    fn skipping_an_action_uses_that_worlds_root_value() {
        let budget = SearchBudget::tournament();
        let vote = aggregate_cross_world_votes(
            &[0.0, 0.0, 0.0],
            &[
                vec![0.4, 0.1, 0.9],
                vec![-0.5, 0.1, 0.9],
                vec![-0.8, 0.1, 0.9],
                vec![0.9, -0.4, -0.8],
            ],
            &[
                vec![30, 10, 0],
                vec![1, 10, 0],
                vec![0, 10, 0],
                vec![0, 0, 0],
            ],
            &budget,
            Some(&[2.0, 2.0, 1.0, 1.0]),
        )
        .unwrap();
        let expected_a = (2.0 * 0.4 - 2.0 * 0.5 + 0.1 + 0.9) / 6.0;
        let expected_b = (5.0 * 0.1 - 0.4) / 6.0;
        let expected_global = (2.0 * 13.0 + 2.0 * 0.5 + 1.0) / (2.0 * 40.0 + 2.0 * 11.0 + 10.0);
        assert!((vote.q_means[0] - expected_a).abs() < 1e-6, "{vote:?}");
        assert!((vote.q_means[1] - expected_b).abs() < 1e-6, "{vote:?}");
        assert!((vote.q_means[2] - expected_global).abs() < 1e-6, "{vote:?}");
        assert_eq!(vote.q_stds[2], 0.0);
    }

    #[test]
    fn equally_weighted_worlds_prefer_the_steady_action_in_the_review_counterexample() {
        let budget = SearchBudget::fast();
        let vote = vote_sampled_worlds(
            &[0.0, 0.0],
            &[vec![1.0, 0.2], vec![-1.0, 0.2]],
            &[vec![23, 1], vec![1, 23]],
            &budget,
        );
        assert_eq!(vote.q_means, [0.0, 0.2]);
        assert_eq!(vote.q_stds, [1.0, 0.0]);
        assert_eq!(vote.best_action, 1);
    }

    #[test]
    fn blind_guess_strategy_fusion_exceeds_the_information_set_bound() {
        // Entering the blind guess gives the same public observation in both
        // worlds. The second decision can guess A or B, while the other root
        // action ends immediately for a guaranteed signed payoff of +0.2.
        let guesses = [[1.0_f32, -1.0], [-1.0, 1.0]];
        let independently_best = guesses.map(|outcomes| outcomes[0].max(outcomes[1]));
        let shared_strategy_values =
            [0, 1].map(|guess| (guesses[0][guess] + guesses[1][guess]) / 2.0);
        let information_set_bound = shared_strategy_values[0].max(shared_strategy_values[1]);
        assert_eq!(independently_best, [1.0, 1.0]);
        assert_eq!(information_set_bound, 0.0);

        let budget = SearchBudget::fast();
        let policy = [0.0, 0.0];
        let visits = [vec![23, 1], vec![1, 23]];
        let fused = independently_best.map(|q| vec![q, 0.2]);
        let fused_vote = vote_sampled_worlds(&policy, &fused, &visits, &budget);
        assert_eq!(fused_vote.best_action, 0);
        assert!(fused_vote.q_means[0] > information_set_bound);

        // Commit to the same second-step policy in both worlds, then apply
        // world-weighted risk voting rather than weighting by root visits.
        let realizable = guesses.map(|outcomes| vec![outcomes[0], 0.2]);
        let legal_vote = vote_sampled_worlds(&policy, &realizable, &visits, &budget);
        assert_eq!(legal_vote.q_means, [information_set_bound, 0.2]);
        assert_eq!(legal_vote.best_action, 1);
    }

    #[test]
    fn world_weight_validation_and_zero_mass_are_explicit() {
        let prior = [0.0, 0.0];
        let q = [vec![0.4, 0.1], vec![-0.9, 0.8]];
        let visits = [vec![20, 0], vec![0, 20]];
        let budget = SearchBudget::fast();
        for invalid in [&[1.0][..], &[0.0, 0.0], &[1.0, -1.0], &[1.0, f32::NAN]] {
            assert!(
                aggregate_cross_world_votes(&prior, &q, &visits, &budget, Some(invalid)).is_err()
            );
        }
        let result =
            aggregate_cross_world_votes(&prior, &q, &visits, &budget, Some(&[17.0, 0.0])).unwrap();
        assert_eq!(result.q_means, [0.4, 0.4]);
        assert_eq!(result.q_stds, [0.0, 0.0]);
        assert_eq!(result.best_action, 0);
    }

    #[test]
    fn explicit_world_weights_are_normalized_and_ignore_world_visit_imbalance() {
        let prior = [0.0, 0.0];
        let q = [vec![1.0, 0.2], vec![-1.0, 0.2]];
        let visits = [vec![1, 23], vec![23, 1]];
        let budget = SearchBudget::fast();
        let vote =
            aggregate_cross_world_votes(&prior, &q, &visits, &budget, Some(&[6.0, 2.0])).unwrap();
        assert_eq!(vote.q_means, [0.5, 0.2]);
        assert_eq!(vote.q_stds, [0.75_f32.sqrt(), 0.0]);
        assert_eq!(vote.best_action, 0);
        let unit_weights =
            aggregate_cross_world_votes(&prior, &q, &visits, &budget, Some(&[0.75, 0.25])).unwrap();
        assert_eq!(vote.improved_policy, unit_weights.improved_policy);
    }

    #[test]
    fn total_visits_vote_mode_selects_most_visited_action() {
        let mut budget = SearchBudget::tournament();
        budget.vote_mode = VoteMode::TotalVisits;
        let vote = vote_sampled_worlds(
            &[2.0, 0.0],
            &vec![vec![0.10, 0.12]; 4],
            &vec![vec![15, 45]; 4],
            &budget,
        );
        assert_eq!(vote.best_action, 1);
    }

    #[test]
    fn v3_search_presets_share_the_frozen_defaults() {
        for (preset, name, worlds, sims, top_k, deadline) in [
            (SearchBudget::ex_it_train(), "ex-it-train", 4, 24, 8, 2_000),
            (SearchBudget::fast(), "neural-v3-fast", 8, 32, 12, 500),
            (
                SearchBudget::tournament(),
                "neural-v3-tournament",
                16,
                64,
                16,
                2_000,
            ),
        ] {
            assert_eq!(preset.profile_name, name);
            assert_eq!(
                (
                    preset.num_worlds,
                    preset.sims_per_world,
                    preset.top_k_actions,
                    preset.deadline_ms
                ),
                (worlds, sims, top_k, deadline)
            );
            assert!(preset.root_puct);
            assert_eq!(
                (preset.root_gumbel_scale, preset.c_puct, preset.c_scale),
                (0.0, 1.0, 0.35)
            );
            assert_eq!(
                (preset.risk_lambda, preset.belief_uniform_floor),
                (0.05, 0.25)
            );
            assert_eq!(preset.vote_mode, VoteMode::ImprovedPolicy);
            assert_eq!(
                (
                    preset.fpu_mode,
                    preset.root_fpu_reduction,
                    preset.child_fpu_reduction
                ),
                (FpuMode::PublicValue, 0.0, 0.15)
            );
            assert_eq!(
                (
                    preset.min_key_action_visits_per_world,
                    preset.key_action_coverage_width
                ),
                (0, 4)
            );
        }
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
