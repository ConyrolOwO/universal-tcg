use std::{fs, num::NonZeroU32};

use tcg_core::{choice::ChoiceSchema, random::RngSource};
use tcg_pack::game_pack::{PackBytes, read_pack};

use crate::{
    ballots::PriorityActionKind,
    duel::{PriorityPrompt, SessionPhase},
    setup::tests::deck,
};

use super::*;

#[test]
fn codec_preserves_deck_order_and_indexed_answers() {
    let mut first = deck();
    first.metadata.source_ref = Some("来源".into());
    first
        .metadata
        .attributes
        .insert("variant".into(), "a".into());
    let mut second = first.clone();
    second.sections.get_mut("main").unwrap().reverse();
    let origin = MatchOrigin {
        decks: [first, second],
        first: None,
        random: CheckpointRandom::Scripted(vec![0, 1, u64::MAX]),
        mulligans: [vec![2, 0], vec![1]],
    };
    let journal: Vec<_> = [
        Selection::Option(5),
        Selection::Set(vec![3, 1]),
        Selection::Allocate(vec![(2, 8), (3, 10)]),
    ]
    .into_iter()
    .enumerate()
    .map(|(index, selection)| JournalChoice {
        actor: SeatId::new((index % 2) as u8).unwrap(),
        request: NonZeroU32::new(index as u32 + 1).unwrap(),
        offer_sha256: [index as u8; 32],
        selection,
    })
    .collect();
    let mut writer = Writer::default();
    writer.origin(&origin).unwrap();
    writer.list(&journal, Writer::journal_choice).unwrap();
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(reader.origin().unwrap(), origin);
    assert_eq!(reader.list(38, Reader::journal_choice).unwrap(), journal);
    assert!(reader.is_empty());
    for length in 0..bytes.len() {
        let mut truncated = Reader::new(&bytes[..length]);
        assert!(
            truncated
                .origin()
                .and_then(|_| truncated.list(38, Reader::journal_choice))
                .is_err()
        );
    }
}

const BUDAPEST_04: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-04.json"
);
const BUDAPEST_05: &str = include_str!(
    "../../../../../../../tcg_database/games/riftbound/decks/tournament/budapest-05.json"
);

fn tournament_deck(json: &str) -> DeckSpec {
    let fixture: serde_json::Value = serde_json::from_str(json).unwrap();
    serde_json::from_value(fixture["deck"].clone()).unwrap()
}

fn progression<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    request: SessionRequest,
) -> SessionInput {
    let observation = session.observe(request.actor).unwrap();
    let candidates = observation.candidates().unwrap_or_default();
    if let Some(ChoiceSchema::Set { min, .. } | ChoiceSchema::Ordered { min, .. }) =
        observation.choice_schema()
    {
        return SessionInput::Set((0..min).collect());
    }
    if let SessionPhase::Priority(PriorityPrompt::Choice { .. }) = request.phase {
        let mut ranked = [
            PriorityActionKind::Move,
            PriorityActionKind::PlayUnit,
            PriorityActionKind::Pass,
            PriorityActionKind::EndTurn,
        ]
        .into_iter()
        .filter_map(|kind| {
            candidates
                .iter()
                .position(|option| option.kind == kind as u16)
        });
        return SessionInput::Option(ranked.next().unwrap_or_default().try_into().unwrap());
    }
    SessionInput::Option(0)
}

fn validation_pack() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_SETUP_PACK")
        .or_else(|| std::env::var_os("TCG_RIFTBOUND_V136_PACK"))
        .expect("set TCG_RIFTBOUND_SETUP_PACK or TCG_RIFTBOUND_V136_PACK to the validation pack");
    let data = fs::read(path).unwrap();
    let mut bytes = PackBytes::with_capacity(data.len());
    bytes.extend_from_slice(&data);
    bytes
}

#[test]
#[ignore = "requires the frozen V136 pack"]
fn waiver_roundtrip_rejects_flag_changes_even_with_a_new_checksum() {
    fn resign(bytes: &mut [u8]) {
        let (payload, checksum) = bytes.split_at_mut(bytes.len() - CHECKSUM_BYTES);
        checksum.copy_from_slice(&Sha256::digest(payload));
    }

    let bytes = validation_pack();
    let pack = read_pack(&bytes).unwrap();
    let mut origin = MatchOrigin {
        decks: [deck(), deck()],
        first: None,
        random: CheckpointRandom::Seed(2),
        mulligans: [vec![2, 0], vec![1]],
    };
    let policy = LegalityPolicy::AllowBanned;
    let mut clean = origin.start(&pack).unwrap();
    clean.advance().unwrap();
    let mut standard = save(&pack, &clean, &origin, &[]).unwrap();
    assert_eq!(
        standard,
        save_with_policy(&pack, &clean, &origin, &[], policy).unwrap()
    );
    let version = MAGIC.len();
    let flag = version + size_of::<u16>();
    assert_eq!(&standard[version..flag], &[1, 0]);
    standard[version..flag].copy_from_slice(&WAIVED_VERSION.to_le_bytes());
    standard.insert(flag, BANLIST_WAIVED);
    resign(&mut standard);
    assert!(matches!(
        restore(&pack, &standard),
        Err(CheckpointError::Format("waiver without banned card"))
    ));

    for deck in &mut origin.decks {
        deck.sections.get_mut("battlefields").unwrap()[0].card_id = "riftbound:star-spring".into();
    }
    origin.decks[1].sections.get_mut("battlefields").unwrap()[1].card_id =
        "riftbound:emperor-s-dais".into();
    assert_eq!(
        origin.banned_cards(&pack),
        ["riftbound:emperor-s-dais", "riftbound:star-spring"]
    );
    assert!(origin.start(&pack).is_err());
    let mut session = origin.start_with_policy(&pack, policy).unwrap();
    session.advance().unwrap();
    assert!(save(&pack, &session, &origin, &[]).is_err());
    let mut saved = save_with_policy(&pack, &session, &origin, &[], policy).unwrap();
    assert_eq!(&saved[version..=flag], &[2, 0, 1]);
    let restored = restore(&pack, &saved).unwrap();
    assert_eq!(
        saved,
        save_with_policy(&pack, &restored, &origin, &[], policy).unwrap()
    );

    saved[flag] = 0;
    resign(&mut saved);
    assert!(matches!(
        restore(&pack, &saved),
        Err(CheckpointError::Format("banlist_waived flag"))
    ));
    // A syntactically valid v1 header has to pass strict construction again.
    saved[version..flag].copy_from_slice(&STANDARD_VERSION.to_le_bytes());
    saved.remove(flag);
    resign(&mut saved);
    assert!(matches!(
        restore(&pack, &saved),
        Err(CheckpointError::Engine(_))
    ));
}

#[test]
#[ignore = "requires the frozen tournament validation pack"]
fn prior_merge_projection_requires_a_pre_952_pack() {
    use crate::compat::packs;
    let bytes = validation_pack();
    let mut pack = read_pack(&bytes).unwrap();
    let origin = MatchOrigin {
        decks: [tournament_deck(BUDAPEST_04), tournament_deck(BUDAPEST_05)],
        first: None,
        random: CheckpointRandom::Seed(2),
        mulligans: [vec![2, 0], vec![1]],
    };
    assert!(
        !origin
            .start(&pack)
            .unwrap()
            .duel()
            .rules
            .compat
            .prior_merge()
    );
    let digest = pack.header.content_sha256;
    let replay = ReplayProjection::PriorMerge.start(&origin, &pack, LegalityPolicy::Standard);
    if packs::is_pre_merge(digest) {
        let old = replay.unwrap();
        let rules = &old.duel().rules;
        assert!(rules.compat.prior_merge());
        assert_eq!(rules.compat.legacy_scoring(), digest != packs::WAVE_TWO);
        assert_eq!(
            rules.explicit_deflect,
            matches!(digest, packs::WAVE_ONE | packs::WAVE_TWO)
        );
    } else {
        assert!(matches!(replay, Err(CheckpointError::IdentityMismatch)));
    }
    pack.header.content_sha256[0] ^= 1;
    assert!(matches!(
        ReplayProjection::PriorMerge.start(&origin, &pack, LegalityPolicy::Standard),
        Err(CheckpointError::IdentityMismatch)
    ));
}

#[test]
#[ignore = "requires the frozen tournament validation pack"]
fn explicit_projection_survives_an_identical_opening_prefix() {
    let bytes = validation_pack();
    let pack = read_pack(&bytes).unwrap();
    let origin = MatchOrigin {
        decks: [tournament_deck(BUDAPEST_04), tournament_deck(BUDAPEST_05)],
        first: None,
        random: CheckpointRandom::Seed(2),
        mulligans: [vec![2, 0], vec![1]],
    };
    let mut original = ReplayProjection::Explicit
        .start(&origin, &pack, LegalityPolicy::Standard)
        .unwrap();
    let mut plain = origin.start(&pack).unwrap();
    assert_eq!(original.advance().unwrap(), plain.advance().unwrap());
    let saved = save(&pack, &original, &origin, &[]).unwrap();
    assert_eq!(saved, save(&pack, &plain, &origin, &[]).unwrap());
    let resumed = restore_with_projection(&pack, &saved, ReplayProjection::Explicit).unwrap();
    assert!(resumed.duel().rules.explicit_deflect);
    assert!(
        !restore(&pack, &saved)
            .unwrap()
            .duel()
            .rules
            .explicit_deflect
    );
    assert!(plain.enable_explicit_deflect().is_err());
    assert_eq!(saved, save(&pack, &resumed, &origin, &[]).unwrap());
}

#[test]
#[ignore = "requires the frozen tournament validation pack"]
fn tournament_pending_requests_restore_with_the_same_observation_and_resume() {
    let bytes = validation_pack();
    let pack = read_pack(&bytes).unwrap();
    let origin = MatchOrigin {
        decks: [tournament_deck(BUDAPEST_04), tournament_deck(BUDAPEST_05)],
        first: None,
        random: CheckpointRandom::Seed(2),
        mulligans: [vec![2, 0], vec![1]],
    };
    let mut original = origin.start(&pack).unwrap();
    let mut journal = Vec::new();
    let mut typed_checkpoints = 0;
    for index in 0..18 {
        let SessionProgress::Choice(request) = original.advance().unwrap() else {
            panic!("unexpected terminal at {index}");
        };
        let input = progression(&original, request);
        let typed = !matches!(
            request.phase,
            SessionPhase::Priority(PriorityPrompt::Choice { .. })
        );
        if index == 0 || typed {
            let saved = save(&pack, &original, &origin, &journal).unwrap();
            let mut resumed = restore(&pack, &saved).unwrap();
            assert_eq!(resumed.request(request.actor), Some(request));
            for seat in [SeatId::new(0).unwrap(), SeatId::new(1).unwrap()] {
                assert_eq!(
                    observation_bytes(&resumed, seat).unwrap(),
                    observation_bytes(&original, seat).unwrap(),
                    "checkpoint {index}, seat {seat:?}"
                );
            }
            assert_eq!(save(&pack, &resumed, &origin, &journal).unwrap(), saved);
            let mut resumed_journal = journal.clone();
            submit_journaled(&mut resumed, request, &input, &mut resumed_journal).unwrap();
            submit_journaled(&mut original, request, &input, &mut journal).unwrap();
            assert_eq!(resumed.advance().unwrap(), original.advance().unwrap());
            assert_eq!(resumed_journal, journal);
            assert_eq!(
                save(&pack, &resumed, &origin, &resumed_journal).unwrap(),
                save(&pack, &original, &origin, &journal).unwrap()
            );
            let mut corrupt = saved;
            corrupt[3] ^= 0x80;
            assert!(matches!(
                restore(&pack, &corrupt),
                Err(CheckpointError::ChecksumMismatch)
            ));
            typed_checkpoints += usize::from(typed);
        } else {
            submit_journaled(&mut original, request, &input, &mut journal).unwrap();
        }
    }
    assert!(
        typed_checkpoints >= 2,
        "restored {typed_checkpoints} typed requests"
    );
}
