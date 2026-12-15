use super::*;
use crate::{
    common::schema::BridgeAction,
    riftbound::feat4::env::EnvPool,
    v4::{
        OppDecklistVisibility,
        mcts::{Evaluation, EvaluationKind},
    },
};

fn pool() -> EnvPool {
    let (pack, decks) = crate::tests::real_pack_and_decks().unwrap();
    let mut pool = EnvPool::new(&pack, &decks, 1, OppDecklistVisibility::KnownToViewer).unwrap();
    pool.reset(&[(0, 1, 3000)]).unwrap();
    for _ in 0..2 {
        let p = pool
            .decision(0)
            .unwrap()
            .encode(&BridgeAction::Set(vec![]))
            .unwrap();
        pool.step(&[(0, p)]).unwrap();
    }
    pool
}

fn settings() -> V4SearchBudget {
    V4SearchBudget {
        deadline_ms: 30000,
        sims_per_world: 1,
        ..Default::default()
    }
}
fn sampled(pool: &EnvPool, budget: V4SearchBudget, count: usize) -> RiftSearch {
    start(
        pool.root(0).unwrap(),
        SearchInput {
            budget,
            worlds: Worlds::Sampled(count),
            seed: 123,
            hypotheses: None,
            weights: None,
            elapsed: Duration::ZERO,
        },
    )
    .unwrap()
}
fn fixed_scores(search: &RiftSearch, root: u8) -> Vec<Evaluation<Action>> {
    search
        .leaves()
        .map(|q| {
            let value = if q.world_index == Some(1) { -1. } else { 1. };
            let value = if q.world.viewer == root {
                value
            } else {
                -value
            };
            let (paths, n) = if q.kind == EvaluationKind::Beam {
                let (mut all, exact) = search
                    .position(q.id)
                    .unwrap()
                    .codec()
                    .unwrap()
                    .legal_sequences(4096);
                assert!(exact);
                let n = all.len();
                all.truncate(q.width);
                (all, n)
            } else {
                (q.sequences.clone(), q.sequences.len())
            };
            Evaluation {
                id: q.id,
                value,
                scores: paths.into_iter().map(|a| (a, -(n as f32).ln())).collect(),
            }
        })
        .collect()
}
fn score_one(search: &mut RiftSearch, scores: Vec<(Action, f32)>) {
    assert_eq!(search.leaves().len(), 1);
    let id = search.leaves().next().unwrap().id;
    search
        .apply(vec![Evaluation {
            id,
            value: 0.,
            scores,
        }])
        .unwrap()
}

#[test]
#[ignore = "requires signed V136 data"]
fn root_noise_changes_world_selection_but_keeps_the_public_policy_clean() {
    let pool = pool();
    let root = pool.root(0).unwrap().request.actor.index();
    let mut search = sampled(
        &pool,
        V4SearchBudget {
            root_gumbel_scale: 1.,
            ..settings()
        },
        4,
    );
    while !search.check_stop() {
        search.apply(fixed_scores(&search, root)).unwrap();
    }
    let out = search.finish().unwrap();
    let n = out.actions.len();
    assert!(n >= 2);
    assert!(out.log_pi.iter().all(|&p| p == -(n as f32).ln()));
    assert!(out.prior.iter().all(|&p| (p - 1. / n as f32).abs() < 1e-6));
    assert!((out.telemetry.z_union_mass - 1.).abs() < 1e-6);
    // With tied values and a uniform model, the first PUCT visit in each
    // world must follow that world's independently sampled Gumbel maximum.
    let mut selected = std::collections::BTreeSet::new();
    for (i, visits) in out.per_world_visits.iter().enumerate() {
        let mut rng = Xoshiro256PlusPlus::from_seed(123 + i as u64);
        let (expected, _) = (0..n)
            .map(|j| (j, crate::mcts::sample_gumbel(&mut rng)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .unwrap();
        assert_eq!(visits.iter().sum::<u32>(), 1);
        assert_eq!(visits[expected], 1);
        selected.insert(expected);
    }
    assert!(selected.len() > 1);
}

#[test]
#[ignore = "requires signed V136 data"]
fn sampled_and_explicit_share_root_and_weight_actor_relative_values() {
    let pool = pool();
    let r = pool.root(0).unwrap();
    let a = r.request.actor;
    let deck = r.decks.unwrap()[1 - usize::from(a.index())];
    let plan = WorldPlan::new(
        r.session,
        r.request,
        r.pack,
        r.first,
        r.history.for_viewer(a),
        r.own,
        OpponentDeck::KnownToViewer(deck),
    )
    .unwrap();
    let mut rng = Xoshiro256PlusPlus::from_seed(123);
    let explicit: Vec<_> = (0..2)
        .map(|_| {
            let sample = plan.sample(rng.next_u64().unwrap()).unwrap();
            rng.next_u64().unwrap();
            sample
        })
        .collect();
    let run = |worlds| {
        start(
            pool.root(0).unwrap(),
            SearchInput {
                budget: settings(),
                worlds,
                weights: Some(&[0.75, 0.25]),
                hypotheses: None,
                seed: 123,
                elapsed: Duration::ZERO,
            },
        )
        .unwrap()
    };
    let mut invalid = explicit.clone();
    invalid[1].clear();
    assert!(
        start(
            pool.root(0).unwrap(),
            SearchInput {
                worlds: Worlds::Explicit(&invalid),
                weights: None,
                hypotheses: None,
                seed: 123,
                budget: V4SearchBudget {
                    deadline_ms: 0,
                    ..settings()
                },
                elapsed: Duration::ZERO
            }
        )
        .is_err()
    );
    let mut left = run(Worlds::Sampled(2));
    let mut right = run(Worlds::Explicit(&explicit));
    for rows in [1, 2] {
        assert_eq!(left.leaves().len(), rows);
        assert_eq!(right.leaves().len(), rows);
        for (x, y) in left.leaves().zip(right.leaves()) {
            assert_eq!(x.world, y.world);
            assert_eq!(x.kind, EvaluationKind::Enumerate);
            assert_eq!(x.sequences, y.sequences);
        }
        for s in [&mut left, &mut right] {
            s.apply(fixed_scores(s, a.index())).unwrap()
        }
    }
    let expected = left.finish().unwrap();
    let out = right.finish().unwrap();
    assert_eq!(out.actions, expected.actions);
    assert_eq!(out.per_world_q, expected.per_world_q);
    let i = out.per_world_visits[0]
        .iter()
        .position(|&v| v == 1)
        .unwrap();
    assert_eq!((out.per_world_q[0][i], out.per_world_q[1][i]), (1., -1.));
    assert!((out.q_means[i] - 0.5).abs() < 1e-6);
    assert_eq!(out.telemetry.completed_sims, 2);
    assert!(out.telemetry.reached_target_sims && !out.telemetry.timed_out);
    assert_eq!(out.telemetry.worlds_validated, 2);
    assert_eq!(pool.root(0).unwrap().request, r.request);
    let mut large = sampled(&pool, settings(), 16);
    assert_eq!(large.leaves().len(), 1);
    assert_eq!(
        large.leaves().next().unwrap().world.as_ref(),
        pool.decision(0).unwrap().world()
    );
    large.apply(fixed_scores(&large, a.index())).unwrap();
    assert_eq!(large.leaves().len(), 16);
    large.apply(fixed_scores(&large, a.index())).unwrap();
    assert_eq!(large.finish().unwrap().telemetry.completed_sims, 16);
}

#[test]
#[ignore = "requires signed V136 data"]
fn protected_rescore_then_non_nested_widening_preserves_simulation() {
    let pool = pool();
    let root = pool.root(0).unwrap().request.actor.index();
    let mut s = sampled(
        &pool,
        V4SearchBudget {
            force_beam: true,
            b0: 1,
            b_max: 2,
            sims_per_world: 2,
            ..settings()
        },
        1,
    );
    let q = s.leaves().next().unwrap();
    assert_eq!((q.kind, q.width), (EvaluationKind::Beam, 1));
    let end = vec![Symbol::Verb(Verb::EndTurn), Symbol::Verb(Verb::Stop)];
    assert_eq!(q.protected, std::slice::from_ref(&end));
    let (paths, exact) = s
        .position(q.id)
        .unwrap()
        .codec()
        .unwrap()
        .legal_sequences(256);
    assert!(exact && paths.len() >= 4);
    let mut choices = paths.iter().filter(|p| **p != end).cloned();
    let first = choices.next().unwrap();
    let b = choices.next().unwrap();
    let c = choices.next().unwrap();
    let id = q.id;
    assert!(
        s.apply(vec![Evaluation {
            id,
            value: 0.,
            scores: vec![(vec![], 0.)]
        }])
        .is_err()
    );
    assert_eq!(s.leaves().next().unwrap().id, id);
    score_one(&mut s, vec![(first.clone(), 0.4f32.ln())]);
    let q = s.leaves().next().unwrap();
    assert_eq!(q.kind, EvaluationKind::Protected);
    assert_eq!(q.sequences, std::slice::from_ref(&end));
    assert!(s.root_edge(0, &first).is_none());
    score_one(&mut s, vec![(end.clone(), 0.1f32.ln())]);
    let before = s.root_edge(0, &first).unwrap();
    assert!((before.3 - 0.8).abs() < 1e-6);
    s.apply(fixed_scores(&s, root)).unwrap();
    let q = s.leaves().next().unwrap();
    assert_eq!((q.kind, q.width, q.depth), (EvaluationKind::Beam, 2, 0));
    let saved = s.root_edge(0, &first).unwrap();
    assert_eq!((saved.0, saved.1), (1, 1.));
    assert!(saved.2.is_some());
    let p = if paths.len() == 4 { 0.25f32 } else { 0.2 };
    score_one(&mut s, vec![(b, p.ln()), (c, p.ln())]);
    let updated = s.root_edge(0, &first).unwrap();
    assert_eq!(
        (updated.0, updated.1, updated.2),
        (saved.0, saved.1, saved.2)
    );
    let z = 0.5 + 2. * p;
    assert!((updated.3 - 0.4 / z).abs() < 1e-6);
    while !s.check_stop() {
        s.apply(fixed_scores(&s, root)).unwrap()
    }
    let out = s.finish().unwrap();
    assert_eq!(out.actions.len(), 4);
    assert_eq!(out.telemetry.protected_rescore_count, 1);
    assert!(out.telemetry.widening_count >= 1 && (out.telemetry.z_union_mass - z).abs() < 1e-6);
    for (path, prior) in out.actions.iter().zip(out.prior) {
        let raw = if path == &first {
            0.4
        } else if path == &end {
            0.1
        } else {
            p
        };
        assert!((prior - raw / z).abs() < 1e-6)
    }
}

#[test]
#[ignore = "requires signed V136 data"]
fn single_admitted_action_is_still_searchable_and_timeout_is_not_completion() {
    let pool = pool();
    let root = pool.root(0).unwrap().request.actor.index();
    let mut s = sampled(
        &pool,
        V4SearchBudget {
            force_beam: true,
            b0: 1,
            b_max: 1,
            ..settings()
        },
        1,
    );
    let end = s.leaves().next().unwrap().protected[0].clone();
    score_one(&mut s, vec![(end, 0.25f32.ln())]);
    while !s.check_stop() {
        s.apply(fixed_scores(&s, root)).unwrap()
    }
    let out = s.finish().unwrap();
    assert_eq!(out.actions.len(), 1);
    let t = out.telemetry;
    assert!(
        t.native_legal_action_count >= 2 && t.is_searchable_request && !t.is_forced_single_action
    );
    assert_eq!(t.completed_sims, 1);
    let mut late = sampled(
        &pool,
        V4SearchBudget {
            deadline_ms: 0,
            ..settings()
        },
        2,
    );
    let result = late.finish().unwrap();
    let t = result.telemetry;
    assert!(
        t.timed_out && !t.reached_target_sims && t.is_searchable_request && t.completed_sims == 0
    );
    assert!(
        pool.decision(0)
            .unwrap()
            .decode(&result.best_action.unwrap())
            .is_some()
    );
    assert!(t.total_us >= t.world_validate_us + t.encode_us);
}

#[test]
#[ignore = "requires signed V136 data"]
fn quiescence_follows_real_priority_and_preserves_forced_denominator() {
    let (session, pack, request) = super::super::fixtures::search_chain();
    let root = || RiftPosition {
        fold_equivalent_runes: false,
        suppress_basic_runes: false,
        session: session.clone(),
        request,
        history: PublicHistory::default(),
        first: Some(request.actor),
        pack,
        decks: None,
    };
    let pass = vec![Symbol::Verb(Verb::Pass), Symbol::Verb(Verb::Stop)];
    let Successor::Play(forced) = root().advance(&pass).unwrap() else {
        panic!()
    };
    assert_ne!(forced.actor(), request.actor.index());
    // The responding seat can also have legal resource actions. Use the
    // sole real Falling Star target for the forced-root denominator.
    let (session2, _, r2) = super::super::fixtures::forced_spell_target();
    let forced = RiftPosition {
        session: session2,
        request: r2,
        ..root()
    };
    let only = forced.codec().unwrap().legal_sequences(2).0;
    assert_eq!(only.len(), 1);
    let mut fast = Search::from_validated(
        vec![forced],
        None,
        settings(),
        0,
        Instant::now(),
        Duration::ZERO,
    )
    .unwrap();
    let out = fast.finish().unwrap();
    let t = out.telemetry;
    assert!(t.is_forced_single_action && !t.is_searchable_request && !t.reached_target_sims);
    assert_eq!(t.native_legal_action_count, 1);
    assert_eq!(out.best_action.as_ref(), only.first());
    for (depth, max_depth, expected_steps) in [(0, 8, 0), (4, 8, 1), (4, 1, 0)] {
        let mut s = Search::from_validated(
            vec![root()],
            None,
            V4SearchBudget {
                quiescence_depth: depth,
                max_depth,
                ..settings()
            },
            0,
            Instant::now(),
            Duration::ZERO,
        )
        .unwrap();
        let mut seen = vec![];
        while !s.check_stop() {
            let q = s.leaves().next().unwrap();
            seen.push((q.depth, q.world.viewer, q.world.global.chain_len));
            let n = q.sequences.len();
            let favor_pass = q.sequences.contains(&pass) && n > 1;
            let scores = q
                .sequences
                .iter()
                .map(|p| {
                    let prob = if !favor_pass {
                        1. / n as f32
                    } else if *p == pass {
                        0.95
                    } else {
                        0.05 / (n - 1) as f32
                    };
                    (p.clone(), prob.ln())
                })
                .collect();
            let val = if q.world.global.chain_len == 0 {
                0.75
            } else {
                0.25
            };
            let value = if q.world.viewer == request.actor.index() {
                val
            } else {
                -val
            };
            s.apply(vec![Evaluation {
                id: q.id,
                scores,
                value,
            }])
            .unwrap();
        }
        let out = s.finish().unwrap();
        assert_eq!(seen.len(), 2 + expected_steps);
        assert_eq!(seen[1].2, 1);
        assert_eq!(out.telemetry.quiescence_steps, expected_steps as u64);
        if expected_steps > 0 {
            assert_eq!(seen.last().unwrap().2, 0);
        }
        let i = out.actions.iter().position(|a| a == &pass).unwrap();
        assert_eq!(out.q_means[i], if expected_steps > 0 { 0.75 } else { 0.25 });
    }
}
