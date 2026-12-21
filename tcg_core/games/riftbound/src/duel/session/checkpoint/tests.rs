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

#[test]
#[ignore = "requires the frozen tournament validation pack"]
fn tournament_pending_requests_restore_with_the_same_observation_and_resume() {
    let path = std::env::var_os("TCG_RIFTBOUND_SETUP_PACK")
        .or_else(|| std::env::var_os("TCG_RIFTBOUND_V136_PACK"))
        .expect("set TCG_RIFTBOUND_SETUP_PACK or TCG_RIFTBOUND_V136_PACK to the validation pack");
    let data = fs::read(path).unwrap();
    let mut bytes = PackBytes::with_capacity(data.len());
    bytes.extend_from_slice(&data);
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
