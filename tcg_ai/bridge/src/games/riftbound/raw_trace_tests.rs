use tcg_core::SeatId;
use tcg_riftbound::duel::SessionProgress;

use crate::{
    common::{
        folding::{FoldingConfig, RawTraceRecord},
        schema::{BridgeAction, MAX_CANDIDATES},
    },
    riftbound::adapter::{RiftboundEnvPoolCore, to_session_input},
    riftbound::tests::real_pack_and_decks,
};

#[test]
fn v136_tactical_teacher_policy_uses_displayed_legal_prefix_before_epsilon() {
    let Some((pack, decks)) = real_pack_and_decks() else {
        return;
    };
    let setup = || {
        let mut pool = RiftboundEnvPoolCore::new(
            &pack,
            &decks,
            1,
            false,
            FoldingConfig {
                fold_forced_single: false,
                ..FoldingConfig::default()
            },
        )
        .unwrap();
        pool.reset_all(&[(0, 1, 136_101)]).unwrap();
        pool
    };
    let mut direct = setup();
    let mut explore = setup();
    let count = usize::from(direct.slots[0].public_frame.choice_meta.candidate_count);
    assert!(count > 1);
    assert_eq!(direct.slots[0].public_frame.choice_meta.schema_kind, 0);
    let (regular, teacher, not_random) = direct.select_tactical_actions_with_policy(0.85, 0.0);
    let (random, student, is_random) = explore.select_tactical_actions_with_policy(0.85, 1.0);
    for action in regular.into_iter().chain(random) {
        assert!(matches!(action, BridgeAction::Option(index) if usize::from(index) < count));
    }
    assert_eq!(not_random, [false]);
    assert_eq!(is_random, [true]);
    assert_eq!(teacher, student);
    assert!(
        teacher[0][..count]
            .iter()
            .all(|p| p.is_finite() && *p > 0.0)
    );
    assert!((teacher[0][..count].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(teacher[0][count..].iter().all(|p| *p == 0.0));
    direct.slots[0].done = true;
    let (_, terminal, explored) = direct.select_tactical_actions_with_policy(0.85, 1.0);
    assert_eq!(terminal, [[0.0; MAX_CANDIDATES]]);
    assert_eq!(explored, [false]);
}

#[test]
#[ignore = "plays and replays one complete signed v136 game for each of the 36 tournament decks"]
fn v136_all_tournament_decks_replay_folded_raw_trace() {
    let (pack, decks) =
        real_pack_and_decks().expect("set TCG_PACK_PATH to the signed v136 archive");
    let deck_count = 36;
    let mut folded = RiftboundEnvPoolCore::new(
        &pack,
        &decks,
        deck_count,
        false,
        FoldingConfig {
            fold_forced_single: true,
            fold_equivalent_runes: true,
            record_trace: true,
            ..FoldingConfig::default()
        },
    )
    .unwrap();
    let mut native = RiftboundEnvPoolCore::new(
        &pack,
        &decks,
        deck_count,
        false,
        FoldingConfig {
            fold_forced_single: false,
            fold_equivalent_runes: false,
            ..FoldingConfig::default()
        },
    )
    .unwrap();
    assert_eq!(folded.deck_ids().len(), deck_count);
    let matchups: Vec<_> = (0..deck_count)
        .map(|i| (i, (i + 1) % deck_count, 136_004 + i as u64))
        .collect();
    folded.reset_all(&matchups).unwrap();
    native.reset_all(&matchups).unwrap();

    let mut remapped_frames = 0;
    while folded.slots.iter().any(|slot| !slot.done) {
        remapped_frames += folded
            .slots
            .iter()
            .filter(|slot| {
                !slot.done
                    && slot
                        .cand_to_native
                        .iter()
                        .enumerate()
                        .any(|(index, &raw)| index != usize::from(raw))
            })
            .count();
        let actions = folded.select_tactical_actions(0.0, 0.0);
        folded.step_all(&actions).unwrap();
        for slot in &folded.slots {
            assert!(
                slot.last_error.is_none(),
                "slot {}: {:?}",
                slot.slot_id,
                slot.last_error
            );
        }
    }

    let mut submissions = 0;
    let mut forced_submissions = 0;
    for (finished, baseline) in folded.slots.iter().zip(&mut native.slots) {
        assert_eq!(finished.starting_seat, baseline.starting_seat);
        let winner = finished
            .winner_seat
            .expect("v136 fixture must finish with a native winner");
        let replay = baseline.session.as_mut().unwrap();
        let exported = serde_json::to_string(&finished.trace).unwrap();
        let trace: Vec<RawTraceRecord> = serde_json::from_str(&exported).unwrap();
        assert!(!trace.is_empty());
        for (index, raw) in trace.iter().enumerate() {
            let SessionProgress::Choice(request) = replay.advance().unwrap() else {
                panic!(
                    "slot {} finished before trace action {index}",
                    finished.slot_id
                );
            };
            assert_eq!(raw.decision_index as usize, index);
            assert_eq!(raw.request_id, request.request.get());
            assert_eq!(raw.actor_seat, request.actor.index());
            let input = to_session_input(replay, request, &raw.action);
            replay
                .submit(request.actor, request.request, &input)
                .unwrap_or_else(|error| {
                    panic!(
                        "slot {} rejected raw action {index} {raw:?}: {error}",
                        finished.slot_id
                    )
                });
            submissions += 1;
            forced_submissions += usize::from(raw.folded);
        }
        assert_eq!(
            replay.advance().unwrap(),
            SessionProgress::Finished {
                winner: SeatId::new(winner).unwrap()
            },
            "slot {} left a different final native state",
            finished.slot_id
        );
        let expected = finished.session.as_ref().unwrap().duel();
        let actual = replay.duel();
        assert_eq!(actual.turn().turn(), expected.turn().turn());
        for seat in [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()] {
            assert_eq!(
                actual.turn().scores().points(seat),
                expected.turn().scores().points(seat)
            );
        }
    }
    assert!(forced_submissions > 0);
    assert!(
        remapped_frames > 0,
        "the schedule must exercise an actual rune representative mapping"
    );
    println!(
        "v136 raw replay: {deck_count}/{deck_count} complete games, {submissions} native submissions, \
         {forced_submissions} forced, {remapped_frames} displayed frames with representative remapping"
    );
}
