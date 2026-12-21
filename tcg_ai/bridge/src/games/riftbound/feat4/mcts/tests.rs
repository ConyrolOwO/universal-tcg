use super::*;
use crate::{
    common::features::{
        OppDecklistVisibility,
        mcts::{Evaluation, EvaluationKind},
    },
    common::schema::BridgeAction,
    riftbound::feat4::env::EnvPool,
};

fn pool() -> EnvPool {
    let (pack, decks) = crate::riftbound::tests::real_pack_and_decks().unwrap();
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
            synergy: None,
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
                synergy: None,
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
                elapsed: Duration::ZERO,
                synergy: None,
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
        seat_main_counts: [Arc::new(BTreeMap::new()), Arc::new(BTreeMap::new())],
        world_synergy: None,
        synergy: None,
        synergy_cache: OnceLock::new(),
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

fn synthetic_pack_sidecar(pack: &LoadedPack) -> Arc<LoadedSynergySidecar> {
    use crate::synergy::{
        sidecar::{SYNERGY_SIDECAR_MAGIC, SYNERGY_SIDECAR_VERSION, SynergySidecarMeta, hex_lower},
        syn_bits,
    };
    let n = pack.card_ids.len();
    let mut matrix = vec![0u16; n * n];
    // Populate deterministic sparse non-trivial same-seat and answer edges across non-rune cards
    // using card slot parity only (zero card-name hardcoding).
    for a in 0..n {
        if pack.quick_meta(CardDefId(a as u32)).is_rune {
            continue;
        }
        for b in (a + 1)..n {
            if pack.quick_meta(CardDefId(b as u32)).is_rune {
                continue;
            }
            if (a * 131 + b * 17) % 19 == 0 {
                matrix[a * n + b] |= syn_bits::TRIGGERS_FWD | syn_bits::SPECIFIC | syn_bits::LOOP;
                matrix[b * n + a] |= syn_bits::TRIGGERS_REV | syn_bits::SPECIFIC | syn_bits::LOOP;
            } else if (a * 73 + b * 29) % 11 == 0 {
                matrix[a * n + b] |= syn_bits::ANSWERS_FWD;
                matrix[b * n + a] |= syn_bits::ANSWERS_REV;
            }
        }
    }
    let meta = SynergySidecarMeta {
        game_id: "riftbound".to_owned(),
        pack_sha256: hex_lower(&pack.sha256),
        card_count: n as u32,
        card_ids: pack.card_ids.clone(),
        suppressed_rules_mask: vec![0; n],
        has_escape_hatch: vec![false; n],
    };
    let meta_bytes = serde_json::to_vec(&meta).unwrap();
    let mut bytes = Vec::with_capacity(52 + meta_bytes.len() + matrix.len() * 2);
    bytes.extend_from_slice(SYNERGY_SIDECAR_MAGIC);
    bytes.extend_from_slice(&SYNERGY_SIDECAR_VERSION.to_le_bytes());
    bytes.extend_from_slice(&pack.sha256);
    bytes.extend_from_slice(&(n as u32).to_le_bytes());
    bytes.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&meta_bytes);
    for &c in &matrix {
        bytes.extend_from_slice(&c.to_le_bytes());
    }
    Arc::new(LoadedSynergySidecar::from_bytes(&bytes).unwrap())
}

#[test]
fn stage1a2_off_mode_bit_exact_and_zero_q_logpi_contamination() {
    let Some((pack_path, decks_dir)) = crate::riftbound::tests::real_pack_and_decks() else {
        return;
    };
    let mut env = EnvPool::new(
        &pack_path,
        &decks_dir,
        1,
        OppDecklistVisibility::KnownToViewer,
    )
    .unwrap();
    env.reset(&[(14, 31, 3001)]).unwrap();
    for _ in 0..2 {
        let p = env
            .decision(0)
            .unwrap()
            .encode(&BridgeAction::Set(vec![]))
            .unwrap();
        env.step(&[(0, p)]).unwrap();
    }
    let root_actor = env.root(0).unwrap().request.actor.index();
    let sidecar = synthetic_pack_sidecar(env.root(0).unwrap().pack);

    let run_with = |budget: V4SearchBudget, syn: Option<Arc<LoadedSynergySidecar>>| {
        let mut s = start(
            env.root(0).unwrap(),
            SearchInput {
                budget,
                worlds: Worlds::Sampled(2),
                seed: 20261218,
                hypotheses: None,
                weights: None,
                elapsed: Duration::ZERO,
                synergy: syn,
            },
        )
        .unwrap();
        while !s.check_stop() {
            let evals: Vec<_> = s
                .leaves()
                .map(|q| {
                    let n = q.sequences.len();
                    let raw_weights: Vec<f64> =
                        (0..n).map(|idx| (-0.35 * (idx as f64)).exp()).collect();
                    let sum: f64 = raw_weights.iter().sum();
                    let scores = q
                        .sequences
                        .iter()
                        .zip(raw_weights)
                        .map(|(a, w)| (a.clone(), ((w / sum) as f32).ln()))
                        .collect();
                    let v = if q.world.viewer == root_actor {
                        0.25
                    } else {
                        -0.25
                    };
                    Evaluation {
                        id: q.id,
                        value: v,
                        scores,
                    }
                })
                .collect();
            s.apply(evals).unwrap();
        }
        s.finish().unwrap()
    };

    let base_budget = V4SearchBudget {
        deadline_ms: 30000,
        sims_per_world: 12,
        exploration: "first_visit".into(),
        first_budget: 8,
        unified_fold: true,
        skip_forced: true,
        local_parameters: true,
        fast_pass: 4,
        ..Default::default()
    };

    let out_off_none = run_with(base_budget.clone(), None);
    let out_off_with_sidecar = run_with(base_budget.clone(), Some(Arc::clone(&sidecar)));

    // 1. Off-mode bit-exact equivalence (with or without sidecar loaded):
    assert_eq!(out_off_none.actions, out_off_with_sidecar.actions);
    assert_eq!(out_off_none.best_action, out_off_with_sidecar.best_action);
    assert_eq!(out_off_none.log_pi, out_off_with_sidecar.log_pi);
    assert_eq!(out_off_none.prior, out_off_with_sidecar.prior);
    assert_eq!(
        out_off_none.per_world_visits,
        out_off_with_sidecar.per_world_visits
    );
    assert_eq!(out_off_none.per_world_q, out_off_with_sidecar.per_world_q);
    assert_eq!(
        out_off_none.improved_policy,
        out_off_with_sidecar.improved_policy
    );

    // 2. Enabled mode zero log_pi / prior / Q contamination:
    let on_budget = V4SearchBudget {
        synergy_continuation: true,
        synergy_quota: 4,
        ..base_budget
    };
    let out_on = run_with(on_budget, Some(sidecar));
    assert_eq!(out_on.actions, out_off_none.actions);
    assert_eq!(
        out_on.log_pi, out_off_none.log_pi,
        "synergy_continuation must never alter raw model log_pi"
    );
    assert_eq!(
        out_on.prior, out_off_none.prior,
        "synergy_continuation must never alter normalized model priors"
    );
    for (w_visits, w_qs) in out_on.per_world_visits.iter().zip(&out_on.per_world_q) {
        for (&v, &q) in w_visits.iter().zip(w_qs) {
            // Every leaf returned +0.25 from root_actor's perspective -> every visited edge must have exact Q = 0.25!
            assert!(
                (q - 0.25).abs() < 1e-6,
                "visited={v} edge Q must equal exact backed-up value 0.25 without synergy bias, got {q}"
            );
        }
    }
}

#[test]
fn stage1a2_hidden_zone_permutation_zero_diff() {
    let Some((pack_path, decks_dir)) = crate::riftbound::tests::real_pack_and_decks() else {
        return;
    };
    let mut env = EnvPool::new(
        &pack_path,
        &decks_dir,
        1,
        OppDecklistVisibility::KnownToViewer,
    )
    .unwrap();
    env.reset(&[(14, 31, 4242)]).unwrap();
    for _ in 0..2 {
        let p = env
            .decision(0)
            .unwrap()
            .encode(&BridgeAction::Set(vec![]))
            .unwrap();
        env.step(&[(0, p)]).unwrap();
    }
    let r = env.root(0).unwrap();
    let actor = r.request.actor;
    let opp_deck = r.decks.unwrap()[1 - usize::from(actor.index())];
    let sidecar = synthetic_pack_sidecar(r.pack);

    let plan = WorldPlan::new(
        r.session,
        r.request,
        r.pack,
        r.first,
        r.history.for_viewer(actor),
        r.own,
        OpponentDeck::KnownToViewer(opp_deck),
    )
    .unwrap();

    // Sample two distinct hidden opponent hand + hidden deck assignments sharing the exact same public state:
    let assign_a = plan.sample(10001).unwrap();
    let assign_b = plan.sample(99999).unwrap();
    assert_ne!(
        assign_a, assign_b,
        "distinct seeds must permute hidden hand/deck assignments"
    );

    let make_pos = |assign: &WorldAssignment, world_seed: u64| {
        let session = plan.submit(assign, world_seed).unwrap();
        let history = r.history.for_search(&session, actor);
        RiftPosition {
            fold_equivalent_runes: true,
            suppress_basic_runes: r.suppress_basic_runes,
            session,
            request: r.request,
            history,
            first: r.first,
            pack: r.pack,
            decks: r.decks.map(|pair| Arc::new(pair.map(Clone::clone))),
            seat_main_counts: [Arc::new(BTreeMap::new()), Arc::new(BTreeMap::new())],
            world_synergy: None,
            synergy: Some(Arc::clone(&sidecar)),
            synergy_cache: OnceLock::new(),
        }
    };

    let pos_a = make_pos(&assign_a, 777);
    let pos_b = make_pos(&assign_b, 888);
    let proj_a = pos_a
        .project(4096, false, Instant::now() + Duration::from_secs(10))
        .unwrap();
    let proj_b = pos_b
        .project(4096, false, Instant::now() + Duration::from_secs(10))
        .unwrap();
    assert_eq!(proj_a.actions, proj_b.actions);

    let acted_sample: Vec<u32> = (0..12).collect();
    for act in &proj_a.actions {
        assert_eq!(
            pos_a.action_public_card_defs(act),
            pos_b.action_public_card_defs(act),
            "action_public_card_defs leaked hidden opponent zone state"
        );
        assert_eq!(
            pos_a.synergy_continuation_tier(&acted_sample, act),
            pos_b.synergy_continuation_tier(&acted_sample, act),
            "synergy_continuation_tier leaked hidden opponent zone state"
        );
        assert_eq!(
            pos_a.synergy_root_proposal_depth(act),
            pos_b.synergy_root_proposal_depth(act),
            "synergy_root_proposal_depth leaked hidden opponent zone state"
        );
    }

    // Run 1-turn root exploration across both hidden-permuted worlds (sims_per_world = 8, max_depth = 1 so no random draw diverges):
    let run_single_world = |assign: &WorldAssignment| {
        let mut s = start(
            env.root(0).unwrap(),
            SearchInput {
                budget: V4SearchBudget {
                    deadline_ms: 30000,
                    sims_per_world: 8,
                    max_depth: 1,
                    exploration: "first_visit".into(),
                    first_budget: 8,
                    synergy_continuation: true,
                    synergy_quota: 4,
                    synergy_dfs_proposal: true,
                    unified_fold: true,
                    skip_forced: true,
                    ..Default::default()
                },
                worlds: Worlds::Explicit(std::slice::from_ref(assign)),
                seed: 555,
                hypotheses: None,
                weights: None,
                elapsed: Duration::ZERO,
                synergy: Some(Arc::clone(&sidecar)),
            },
        )
        .unwrap();
        while !s.check_stop() {
            let evals = fixed_scores(&s, actor.index());
            s.apply(evals).unwrap();
        }
        s.finish().unwrap()
    };

    let out_a = run_single_world(&assign_a);
    let out_b = run_single_world(&assign_b);
    assert_eq!(
        out_a.per_world_visits, out_b.per_world_visits,
        "hidden zone permutation must produce 0 visit diff"
    );
    assert_eq!(out_a.best_action, out_b.best_action);
    assert_eq!(out_a.improved_policy, out_b.improved_policy);
}
