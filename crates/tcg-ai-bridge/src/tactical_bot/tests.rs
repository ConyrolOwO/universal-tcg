use std::sync::Arc;

use rayon::prelude::*;
use tcg_core::{EntityState, Location};
use tcg_ir::vm::{Origin, VmHost, VmIntent};
use tcg_riftbound::{
    duel::SessionProgress,
    setup::{DuelEntry, OpeningProgress, PreparedOpening},
};

use super::*;
use crate::{
    riftbound::{
        adapter::to_session_input,
        pack_store::{LoadedDeck, load_pack_and_decks},
    },
    tests::real_pack_and_decks,
};

fn assets() -> Option<(&'static LoadedPack, Vec<LoadedDeck>)> {
    let (pack, decks) = real_pack_and_decks()?;
    Some(load_pack_and_decks(&pack, &decks).expect("v136 archives and tournament lists"))
}

fn opening_entry(
    pack: &'static LoadedPack,
    decks: [&LoadedDeck; 2],
    seed: u64,
    first: SeatId,
) -> Result<DuelEntry<Xoshiro256PlusPlus>, String> {
    let prepared = PreparedOpening::new(&pack.view, decks.map(|deck| &deck.spec))
        .map_err(|err| err.to_string())?;
    let mut opening = prepared
        .start(Some(first), Xoshiro256PlusPlus::from_seed(seed))
        .map_err(|err| err.to_string())?;
    let zones = opening.zones();
    let persona = TacticalPersona::default();
    for _ in 0..2 {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            return Err("opening must offer both mulligans".into());
        };
        let hand = zones
            .owned(actor, SeatZone::Hand)
            .expect("valid player seat");
        let handles = select_mulligan_handles(
            &opening
                .observe(actor)
                .expect("mulligan actor has observation"),
            pack,
            hand,
            persona.mulligan_max_cost,
        );
        opening
            .submit_mulligan(actor, request_id, &handles)
            .map_err(|err| err.to_string())?;
    }
    Ok(opening.into_beginning().expect("mulligans complete"))
}

fn game(
    pack: &'static LoadedPack,
    decks: [&LoadedDeck; 2],
    seed: u64,
    first: SeatId,
    upgraded: SeatId,
) -> Result<Option<SeatId>, String> {
    let entry = opening_entry(pack, decks, seed, first)?;
    let duel = Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules))
        .map_err(|err| err.to_string())?;
    let mut session = RiftboundSession::new(duel);
    let persona = TacticalPersona::default();
    let mut bots = [
        Xoshiro256PlusPlus::from_seed(seed ^ 11),
        Xoshiro256PlusPlus::from_seed(seed ^ 29),
    ];
    for step in 0..1800 {
        let progress = session
            .advance()
            .map_err(|err| format!("advance at step {step}: {err}"))?;
        let request = match progress {
            SessionProgress::Choice(request) => request,
            SessionProgress::Finished { winner } => return Ok(Some(winner)),
        };
        let bot = &mut bots[usize::from(request.actor.index())];
        let select = if request.actor == upgraded {
            select_tactical_action
        } else {
            baseline::select_tactical_action
        };
        let action = select(&session, pack, request, &persona, 0.0, 0.0, bot);
        let input = to_session_input(&session, request, &action);
        session
            .submit(request.actor, request.request, &input)
            .map_err(|err| format!("submit at step {step}, {request:?}, {action:?}: {err}"))?;
    }
    Ok(None)
}

#[test]
fn tactical_policy_softmax_is_unchanged_when_epsilon_explores() {
    let scores = [1.2, 2.1, -0.3];
    let mut first = Xoshiro256PlusPlus::from_seed(12);
    let mut second = first;
    let plain = choose_option(&scores, 0.8, 0.0, &mut first);
    let exploring = choose_option(&scores, 0.8, 1.0, &mut second);
    assert!(!plain.is_random_explore);
    assert!(exploring.is_random_explore);
    assert_eq!(plain.policy_probs, exploring.policy_probs);
    assert!(exploring.policy_probs[..3].iter().all(|&value| value > 0.0));
    assert!(
        exploring.policy_probs[3..]
            .iter()
            .all(|&value| value == 0.0)
    );
    assert!((exploring.policy_probs.iter().sum::<f32>() - 1.0).abs() < 1e-6);
}

#[test]
fn tactical_allocate_spends_on_lethal_threats_before_overflow() {
    let actor = SeatId::new(0).unwrap();
    let opponent = SeatId::new(1).unwrap();
    let make = |controller, might, health| heuristics::Fighter::fixture(controller, might, health);
    let targets = [
        Some(make(opponent, 2, 7)),
        Some(make(opponent, 8, 2)),
        Some(make(opponent, 4, 3)),
        Some(make(actor, 9, 1)),
    ];
    let allocation = heuristics::allocate(&targets, 5, 0, 5, false, actor);
    assert_eq!(allocation, vec![(1, 2), (2, 3)]);
    let schema = ChoiceSchema::Allocate {
        budget: 5,
        min_each: 0,
        max_each: 5,
        allow_unused: false,
    };
    assert!(schema.accepts_allocation(&[0, 1, 2, 3], &allocation));
}

#[test]
fn tactical_board_evaluation_tracks_public_buffs_and_damage() {
    let Some((pack, decks)) = assets() else {
        return;
    };
    let actor = SeatId::new(0).unwrap();
    let mut entry = opening_entry(pack, [&decks[0], &decks[1]], 20261208, actor).unwrap();
    let base = entry.zones.owned(actor, SeatZone::Base).unwrap();
    let slot = entry.world.members(base).unwrap().len() as u16;
    let definition = pack.id_to_def["riftbound:watchful-sentry"];
    let entity = entry
        .world
        .add_entity(
            EntityState {
                definition,
                owner: actor,
                controller: actor,
                orientation: READY,
                ..EntityState::default()
            },
            Location { zone: base, slot },
        )
        .unwrap();
    let source = entry.world.bind_entity(entity).unwrap();
    let mut duel = Duel::from_prepared(&pack.view, entry, Arc::clone(&pack.default_rules)).unwrap();
    duel.project(None).unwrap();
    let old = baseline::public_board_score(&duel, pack, actor);
    let before = public_board_score(&duel, pack, actor);
    let origin = Origin {
        actor,
        source,
        chain_item: None,
    };
    VmHost::emit(
        &mut duel,
        origin,
        VmIntent::AddCounters {
            targets: vec![source],
            counter: pack.buff_counter.unwrap(),
            amount: 1,
        },
    )
    .unwrap();
    duel.project(None).unwrap();
    let buffed = public_board_score(&duel, pack, actor);
    VmHost::emit(
        &mut duel,
        origin,
        VmIntent::SetCounter {
            target: source,
            counter: pack.damage_counter.unwrap(),
            amount: 1,
        },
    )
    .unwrap();
    duel.project(None).unwrap();
    let damaged = public_board_score(&duel, pack, actor);
    assert!(buffed > before);
    assert!(damaged < buffed);
    assert_eq!(baseline::public_board_score(&duel, pack, actor), old);
}

#[test]
fn tactical_bot_completes_a_mirrored_pair_against_frozen_baseline() {
    let Some((pack, decks)) = assets() else {
        return;
    };
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let results =
        [a, b].map(|upgraded| game(pack, [&decks[0], &decks[1]], 20261208, a, upgraded).unwrap());
    assert!(results.iter().all(Option::is_some), "{results:?}");
}

#[test]
fn env_pool_legacy_tactical_actions_complete_clean_games_with_rune_folding() {
    let Some((pack, decks)) = real_pack_and_decks() else {
        return;
    };
    let mut pool = crate::riftbound::adapter::RiftboundEnvPoolCore::new(
        &pack,
        &decks,
        2,
        false,
        crate::common::folding::FoldingConfig {
            fold_forced_single: true,
            fold_equivalent_runes: true,
            expose_mulligan: true,
            record_trace: false,
            max_consecutive_folds: 64,
        },
    )
    .expect("construct pool with rune folding and mulligan");
    pool.reset_all(&[(0, 1, 2026120901), (1, 0, 2026120902)])
        .expect("reset pool");
    let mut finished = [false; 2];
    for step in 0..1600 {
        let actions = pool.select_legacy_tactical_actions(0.0, 0.0);
        let statuses = pool
            .step_all(&actions)
            .unwrap_or_else(|err| panic!("step {step} failed: {err}"));
        for (idx, status) in statuses.iter().enumerate() {
            assert!(
                status.error.is_none(),
                "slot {idx} step {step} error: {:?}",
                status.error
            );
            if status.done {
                finished[idx] = true;
            }
        }
        if finished.iter().all(|&done| done) {
            break;
        }
    }
    assert!(finished.iter().all(|&done| done), "{finished:?}");
}

#[test]
#[ignore = "plays 400 native v136 games, 200 paired seeds with seats swapped"]
fn tactical_bot_400_game_mirrored_release_benchmark() {
    let (pack, decks) = assets().expect("set TCG_PACK_PATH to the v136 tournament archive");
    assert_eq!(
        decks.len(),
        36,
        "benchmark uses the full tournament deck suite"
    );
    let a = SeatId::new(0).unwrap();
    let b = SeatId::new(1).unwrap();
    let games: Vec<_> = (0..400usize)
        .into_par_iter()
        .map(|game_index| {
            let pair = game_index / 2;
            let first = [a, b][(pair / decks.len()) % 2];
            let upgraded = [a, b][game_index % 2];
            let left = pair % decks.len();
            let right = (left + 1 + 7 * (pair / decks.len())) % decks.len();
            let seed = 2026120800 + pair as u64 * 1009;
            let winner = game(pack, [&decks[left], &decks[right]], seed, first, upgraded);
            (game_index, pair, left, right, first, upgraded, winner)
        })
        .collect();
    let mut wins = 0;
    let mut losses = 0;
    let mut capped = 0;
    let mut errors = Vec::new();
    for (index, pair, left, right, first, upgraded, outcome) in games {
        match outcome {
            Ok(Some(winner)) if winner == upgraded => wins += 1,
            Ok(Some(_)) => losses += 1,
            Ok(None) => capped += 1,
            Err(error) => errors.push(format!(
                "game {index}, pair {pair}, decks {} / {}, first {first:?}, new {upgraded:?}: {error}",
                decks[left].deck_id, decks[right].deck_id
            )),
        }
    }
    let rate = f64::from(wins) / 400.0;
    println!(
        "V3 tactical bot vs frozen V2: {wins} W / {losses} L / {capped} stopped at 1800 decisions / {} errors; net wins {}; {:.2}% of all 400 games",
        errors.len(),
        wins - losses,
        rate * 100.0,
    );
    assert!(errors.is_empty(), "{}", errors.join("\n"));
    assert!(
        rate > 0.55,
        "the V3 teacher needs >55% wins, got {:.2}%",
        rate * 100.0
    );
}
