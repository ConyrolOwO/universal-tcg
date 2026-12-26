use super::*;
use crate::{
    common::features::{OppDecklistVisibility, Verb},
    riftbound::feat4::env::{EnvPool, ObserveLegalBatch, WirePath, from_wire},
};
use serde::Deserialize;
use tcg_core::random::Xoshiro256PlusPlus;

#[derive(Deserialize)]
struct Case {
    setup: (usize, usize, u64),
    first: u8,
    history: Vec<WirePath>,
}

// Source-only checkouts have no signed archive. A configured but invalid
// release must still fail in Pack::fixture or real_pack_and_decks below.
fn tournament_configured() -> bool {
    crate::riftbound::assets::Pack::Tournament
        .fixture()
        .is_some()
}

fn replay(name: &str, waste: bool) -> EnvPool {
    let (pack, decks) =
        crate::riftbound::tests::real_pack_and_decks().expect("signed V136 pack required");
    let mut pool = EnvPool::new(&pack, &decks, 4, OppDecklistVisibility::KnownToViewer)
        .unwrap()
        .with_privileged(true)
        .with_transition(TransitionBudget::default())
        .unwrap();
    let cases: serde_json::Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tcg_ai/python/tests/feat4/fixtures/transitions.json"
    )))
    .unwrap();
    let case: Case = serde_json::from_value(cases[name].clone()).unwrap();
    let (a, b, seed) = case.setup;
    if waste {
        let deck = &mut pool.catalog[b];
        let field = deck
            .spec
            .sections
            .get_mut("battlefields")
            .unwrap()
            .iter_mut()
            .find(|entry| entry.card_id == "riftbound:forge-of-the-fluft")
            .unwrap();
        let old = pool.pack.id_to_def[&field.card_id];
        field.card_id = "riftbound:forbidding-waste".into();
        let count = deck.battlefield_counts.remove(&old).unwrap();
        deck.battlefield_counts
            .insert(pool.pack.id_to_def[&field.card_id], count);
    }
    pool.reset_slots(&[(0, a, b, seed)], Some(case.first), None)
        .unwrap();
    for wire in case.history {
        pool.step(&[(0, from_wire(&wire).unwrap())]).unwrap();
    }
    pool
}

fn observe(pool: &mut EnvPool) -> ObserveLegalBatch {
    let b = pool.observe_and_legal_batch(&[0], 4096).unwrap();
    assert!(b.errors.is_empty(), "{:?}", b.errors);
    assert_eq!(b.transition.as_ref().unwrap().valid, [true]);
    b
}

fn play(pool: &EnvPool, batch: &ObserveLegalBatch, slug: &str) -> usize {
    let def = pool.pack.id_to_def[slug].0;
    batch
        .paths
        .iter()
        .position(|p| {
            matches!(p.as_slice(),[Symbol::Verb(Verb::Play),Symbol::Pointer(k),..]
            if batch.worlds[0].tokens[k.index].header.definition == Some(def))
        })
        .unwrap()
}

#[test]
fn yi_cast_follows_target_and_zone_before_the_first_fight() {
    if !tournament_configured() {
        return;
    }
    for waste in [false, true] {
        let mut pool = replay("yi", waste);
        let cast = observe(&mut pool);
        assert_eq!(cast.worlds[0].request, 13);
        let i = play(&pool, &cast, "riftbound:charm");
        let row = cast.transition.unwrap().features[i];
        let diff = if waste { -1. / 12. } else { 1. / 12. };
        assert_eq!((row[14], row[16], row[25]), (0.5, diff, 1.));
        assert_eq!(row[if waste { 6 } else { 8 }], -0.5 / 8.);
        assert_eq!((row[17], row[18]), (0., if waste { 0.5 } else { 0. }));
        pool.step(&[(0, cast.paths[i].clone())]).unwrap();
        assert_eq!(pool.root(0).unwrap().request.request.get(), 14);
        let forced = pool.observe_and_legal_batch(&[0], 4096).unwrap();
        assert_eq!(forced.forced_slots, [0]);
        assert!(forced.transition.unwrap().features.is_empty());
        pool.step(&[(0, forced.forced_paths[0].clone())]).unwrap();
        let dest = observe(&mut pool);
        assert_eq!(dest.worlds[0].request, 15);
        let rows = dest.transition.unwrap().features;
        assert_eq!(rows.len(), 2);
        let fight = rows.iter().find(|r| r[14] == 1.).unwrap();
        assert_eq!(fight[16], diff);
        assert_eq!(fight[if waste { 6 } else { 8 }], -1. / 8.);
        assert_eq!(fight[if waste { 8 } else { 6 }], 0.);
        assert_eq!(fight[23], 1.);
    }
}

#[test]
fn unknown_draw_keeps_discipline_buff_and_cost_then_stops() {
    if !tournament_configured() {
        return;
    }
    let mut pool = replay("yi", false);
    let cast = observe(&mut pool);
    let i = play(&pool, &cast, "riftbound:discipline");
    let row = cast.transition.unwrap().features[i];
    assert_eq!(row[11], 2. / 24.);
    assert_eq!(row[20], -2. / 12.);
    assert_eq!(row[21], 0.); // one spell spent, one blank drawn
    assert_eq!(&row[23..], &[0., 0., 1., 1., 0.]);
}

#[test]
fn s156_pass_and_recycle_both_lose_at_match_point() {
    if !tournament_configured() {
        return;
    }
    let mut pool = replay("s156", false);
    let batch = observe(&mut pool);
    assert_eq!(batch.worlds[0].players.each_ref().map(|p| p.score), [7, 7]);
    assert!(batch.paths.iter().any(|p| p[0] == Symbol::Verb(Verb::Pass)));
    assert!(
        batch
            .paths
            .iter()
            .any(|p| p[0] == Symbol::Verb(Verb::ResourceRecycle))
    );
    for (p, r) in batch.paths.iter().zip(batch.transition.unwrap().features) {
        if matches!(p[0], Symbol::Verb(Verb::Pass | Verb::ResourceRecycle)) {
            assert_eq!((r[0], r[1], r[24]), (0., 1., 1.));
        }
    }
}

#[test]
fn sandbox_erases_private_faces_and_rng_without_touching_the_live_decision() {
    if !tournament_configured() {
        return;
    }
    let mut pool = replay("yi", false);
    let truth = pool.privileged_cards(0, 50).unwrap();
    pool.diagnostic_worlds(0, &[3, 17, 28]).unwrap();
    let mut baseline = None;
    for slot in 0..4 {
        let root = pool.root(slot).unwrap();
        let blank = PublicSanitizedSandbox::new(
            root.session,
            root.request,
            pool.pack,
            Placeholders::new(pool.pack).unwrap(),
        )
        .unwrap();
        let duel = blank.session.duel();
        assert_eq!(*duel.rng(), Xoshiro256PlusPlus::from_seed(0));
        assert_ne!(duel.rng(), root.session.duel().rng());
        let mut defs = std::collections::BTreeSet::new();
        for (seat, role) in [
            (1, SeatZone::Hand),
            (0, SeatZone::Deck),
            (1, SeatZone::Deck),
        ] {
            let zone = duel
                .zones()
                .owned(SeatId::new(seat).unwrap(), role)
                .unwrap();
            let members = duel.world().members(zone).unwrap();
            assert_eq!(
                members.len(),
                root.session.duel().world().members(zone).unwrap().len()
            );
            defs.extend(
                members
                    .iter()
                    .map(|&id| duel.world().entity(id).unwrap().definition),
            );
        }
        assert_eq!(defs.len(), 1);
        let meta = pool.pack.quick_meta(defs.pop_first().unwrap());
        assert!(!meta.has_printed_cost && !meta.is_reaction);
        let batch = pool.observe_and_legal_batch(&[slot], 4096).unwrap();
        assert!(batch.errors.is_empty());
        let features = batch.transition.unwrap().features;
        assert!(!features.is_empty());
        assert_eq!(baseline.get_or_insert_with(|| features.clone()), &features);
    }
    assert_ne!(truth, pool.privileged_cards(1, 50).unwrap());
    assert_eq!(truth, pool.privileged_cards(0, 50).unwrap());
}

#[test]
fn step_and_frame_budgets_do_not_truncate_the_real_ballot() {
    if !tournament_configured() {
        return;
    }
    let mut pool = replay("yi", false);
    let normal = observe(&mut pool);
    pool = pool
        .with_transition(TransitionBudget {
            max_sim_steps: 1,
            ..Default::default()
        })
        .unwrap();
    let short = observe(&mut pool);
    assert_eq!(short.paths, normal.paths);
    let i = play(&pool, &short, "riftbound:charm");
    assert_eq!(short.transition.unwrap().features[i][27], 1.);
    pool = pool
        .with_transition(TransitionBudget {
            max_paths: 2,
            ..Default::default()
        })
        .unwrap();
    let skipped = pool.observe_and_legal_batch(&[0], 4096).unwrap();
    let rows = skipped.transition.unwrap();
    assert_eq!(rows.valid, [false]);
    assert_eq!(rows.features, vec![[0.; 28]; normal.paths.len()]);
    let beam = pool
        .observe_and_legal_batch(&[0], 1)
        .unwrap()
        .transition
        .unwrap();
    assert_eq!(beam.valid, [false]);
    assert!(beam.features.is_empty());
}

#[test]
fn known_prediction_resolution_does_not_rediscover_the_top() {
    if !tournament_configured() {
        return;
    }
    use tcg_riftbound::resources::PaymentVersion;
    let (pack, decks) =
        crate::riftbound::tests::real_pack_and_decks().expect("signed V136 pack required");
    let mut pool = EnvPool::new_with_payment(
        &pack,
        &decks,
        10,
        OppDecklistVisibility::KnownToViewer,
        PaymentVersion::Auto,
    )
    .unwrap()
    .with_fold_equivalent_runes(true)
    .with_transition(TransitionBudget::default())
    .unwrap();
    pool.reset_slots(&[(9, 9, 28, 701009)], Some(0), None)
        .unwrap();
    for _ in 0..29 {
        let actions = pool
            .tactical_actions_for_slots(&[9], 0.6, 0.02, false, false)
            .unwrap();
        pool.step(&[(9, from_wire(&actions[0].1).unwrap())])
            .unwrap();
    }
    let b = pool.observe_and_legal_batch(&[9], 4096).unwrap();
    assert_eq!(b.worlds[0].request, 28);
    assert_eq!(b.worlds[0].known_deck_positions.len(), 1);
    let rows = b.transition.unwrap().features;
    assert_eq!(rows.len(), 2);
    // The same effect reveals the new top to both players. Keeping the
    // actor-known face is safe, recycling it exposes another unknown card.
    assert_eq!(b.paths[0][0], Symbol::Verb(Verb::ResourceRecycle));
    assert_eq!(b.paths[1][0], Symbol::Verb(Verb::SelectTarget));
    assert_eq!((rows[0][26], rows[1][26]), (1., 0.), "{rows:?}");
    assert_eq!(rows[1][23], 1.);
}

#[test]
fn compute_transition_false_skips_sidecar_with_identical_ballot() {
    if !tournament_configured() {
        return;
    }
    let mut pool = replay("yi", false);
    let with = pool.observe_and_legal_batch(&[0], 4096).unwrap();
    let without = pool
        .observe_and_legal_batch_with_transition(&[0], 4096, false)
        .unwrap();
    assert!(with.transition.is_some());
    assert!(without.transition.is_none());
    assert_eq!(with.paths, without.paths);
    assert_eq!(with.masks, without.masks);
    assert_eq!(with.frame_offsets, without.frame_offsets);
    assert_eq!(with.exhaustive, without.exhaustive);
    assert!(without.errors.is_empty());
}

#[test]
fn clear_stack_rune_folding_slashed_capping_and_preserves_privacy_on_irelia_nasus() {
    if !tournament_configured() {
        return;
    }
    use tcg_riftbound::resources::PaymentVersion;
    let (pack, decks) =
        crate::riftbound::tests::real_pack_and_decks().expect("signed V136 pack required");
    let mut pool = EnvPool::new_with_payment(
        &pack,
        &decks,
        4,
        OppDecklistVisibility::KnownToViewer,
        PaymentVersion::Auto,
    )
    .unwrap()
    .with_privileged(true)
    .with_fold_equivalent_runes(true)
    .with_transition(TransitionBudget::default())
    .unwrap();
    let irelia = pool
        .catalog
        .iter()
        .position(|d| d.deck_id == "budapest-irelia")
        .unwrap();
    let nasus = pool
        .catalog
        .iter()
        .position(|d| d.deck_id == "shanghai-nasus")
        .unwrap();
    pool.reset_slots(&[(0, irelia, nasus, 770001)], Some(0), None)
        .unwrap();

    let mut total_paths = 0usize;
    let mut capped_sum = 0.0f64;
    let mut settled_sum = 0.0f64;
    let mut checked_privacy = false;
    for step in 0..120 {
        let batch = pool.observe_and_legal_batch(&[0], 4096).unwrap();
        assert!(batch.errors.is_empty(), "{:?}", batch.errors);
        if !batch.forced_slots.is_empty() {
            pool.step(&[(0, batch.forced_paths[0].clone())]).unwrap();
            continue;
        }
        if batch.model_slots.is_empty() {
            break;
        }
        let trans = batch.transition.as_ref().unwrap();
        if trans.valid[0] {
            for row in &trans.features {
                total_paths += 1;
                settled_sum += f64::from(row[23]);
                capped_sum += f64::from(row[27]);
            }
            if step >= 15 && !checked_privacy && pool.root(0).is_ok() {
                pool.diagnostic_worlds(0, &[11, 29, 47]).unwrap();
                let priv_batch = pool.observe_and_legal_batch(&[0, 1, 2, 3], 4096).unwrap();
                assert!(priv_batch.errors.is_empty());
                let feats = &priv_batch.transition.as_ref().unwrap().features;
                let k = (priv_batch.frame_offsets[1] - priv_batch.frame_offsets[0]) as usize;
                for s in 1..4 {
                    let s0 = priv_batch.frame_offsets[s] as usize;
                    let s1 = priv_batch.frame_offsets[s + 1] as usize;
                    assert_eq!(s1 - s0, k);
                    assert_eq!(&feats[0..k], &feats[s0..s1]);
                }
                checked_privacy = true;
            }
        }
        let pick = step % batch.paths.len();
        pool.step(&[(0, batch.paths[pick].clone())]).unwrap();
    }
    assert!(
        total_paths >= 30,
        "expected >=30 measured paths, got {total_paths}"
    );
    assert!(checked_privacy, "expected dark-zone privacy check to run");
    let capped_rate = capped_sum / total_paths as f64;
    let settled_rate = settled_sum / total_paths as f64;
    assert!(
        capped_rate < 0.01,
        "expected capped_rate < 1% under zero-cap clear-stack budget, got {:.2}% (settled {:.2}%)",
        capped_rate * 100.0,
        settled_rate * 100.0
    );
}
