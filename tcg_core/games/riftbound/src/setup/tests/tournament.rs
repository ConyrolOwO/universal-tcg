use std::{
    collections::{BTreeMap, BTreeSet},
    io::{BufRead, BufReader},
    path::PathBuf,
};

use serde_json::{Value, json};

use super::*;

mod first_decision;
mod full_match;

const RELEASE: &str = "6fe85e10ada222758628ce1af115ac8d16e2bd8a3ab8370c1b48ddb4780c0ed9";

fn decks() -> BTreeMap<String, DeckSpec> {
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../tcg_database/games/riftbound/decks/tournament");
    fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .map(|path| {
            let fixture: Value = serde_json::from_reader(fs::File::open(path).unwrap()).unwrap();
            (
                fixture["deck_id"].as_str().unwrap().to_owned(),
                serde_json::from_value(fixture["deck"].clone()).unwrap(),
            )
        })
        .collect()
}

fn card_id(pack: &ArchivedGamePack, definition: CardDefId) -> &str {
    let card = &pack.cards[definition.0 as usize];
    pack.strings[card.card_id.to_native() as usize].as_str()
}

fn named_zones(zones: Zones) -> Vec<(String, ZoneId)> {
    let mut named = vec![
        ("battlefield.1".to_owned(), zones.fields[0]),
        ("battlefield.2".to_owned(), zones.fields[1]),
        ("battlefields".to_owned(), zones.battlefield_cards),
        ("hidden.battlefield.1".to_owned(), zones.concealed[0]),
        ("hidden.battlefield.2".to_owned(), zones.concealed[1]),
    ];
    for seat in SEATS {
        named.extend(SeatZone::ALL.map(|role| {
            (
                format!("{}.{}", seat_name(Some(seat)), role.kind()),
                zones.get(seat, role),
            )
        }));
    }
    named
}

fn board(game: &Opening<ScriptedRng<'_>>, pack: &ArchivedGamePack, expected: &Value, label: &str) {
    let named = named_zones(game.zones());
    // The legacy engine only allocates facedown locations for rosters that
    // register a rule using them. V2 allocates those locations at match setup.
    let legacy_world = expected["world"].as_object().unwrap();
    let legacy_has_concealed = legacy_world.contains_key("hidden.battlefield.1");
    assert_eq!(
        legacy_has_concealed,
        legacy_world.contains_key("hidden.battlefield.2"),
        "{label} facedown locations"
    );
    let absent = |name: &str| !legacy_has_concealed && name.starts_with("hidden.battlefield.");
    let count = named.len() - if legacy_has_concealed { 0 } else { 2 };
    assert_eq!(legacy_world.len(), count, "{label} trusted zones");
    for (name, zone) in &named {
        let physical: Vec<_> = members(&game.entry.world, *zone)
            .iter()
            .map(|entity| entity.0 + 1)
            .collect();
        if absent(name) {
            assert!(physical.is_empty(), "{label} dormant {name}");
        } else {
            assert_eq!(
                json!(physical),
                legacy_world[name],
                "{label} trusted {name}"
            );
        }
    }
    for viewer in SEATS {
        let observation = game.observe(viewer).unwrap();
        let seat = seat_name(Some(viewer));
        let projection = &expected["views"][seat];
        assert_eq!(
            projection.as_object().unwrap().len(),
            count,
            "{label} {seat}"
        );
        for (name, zone) in &named {
            let cards = observation.cards_in(*zone).unwrap();
            assert!(cards.iter().all(|card| card.orientation == READY));
            let faces: Vec<_> = cards
                .iter()
                .map(|card| card_id(pack, card.definition))
                .collect();
            let zone_view = json!([observation.zone_total(*zone), faces]);
            if absent(name) {
                assert_eq!(zone_view, json!([0, []]), "{label} {seat} sees {name}");
            } else {
                assert_eq!(zone_view, projection[name], "{label} {seat} sees {name}");
            }
        }
    }
}

fn random_tape(picks: &Value) -> Vec<u64> {
    let bounded: Vec<(u32, u32)> = serde_json::from_value(picks.clone()).unwrap();
    bounded
        .into_iter()
        .map(|(upper, pick)| {
            assert!(pick < upper && upper >= 2);
            // Choose the midpoint of the bounded result's Lemire interval.
            (((2 * u128::from(pick) + 1) << 63) / u128::from(upper)) as u64
        })
        .collect()
}

fn replay<'t>(
    pack: &PackView<'_>,
    decks: [&DeckSpec; 2],
    oracle: &Value,
    script: &'t [u64],
    label: &str,
) -> DuelEntry<ScriptedRng<'t>> {
    let mut game = Opening::new(pack, decks, None, ScriptedRng::new(script))
        .unwrap_or_else(|error| panic!("{label} native opening: {error:?}"));
    let mulligans = oracle["mulligans"].as_array().unwrap();
    assert_eq!(mulligans.len(), 2, "{label}");
    for (index, step) in mulligans.iter().enumerate() {
        let phase = format!("{label} mulligan {}", index + 1);
        let OpeningProgress::Mulligan { actor, request_id } = game.advance() else {
            panic!("{phase} expected mulligan");
        };
        assert_eq!(seat_name(Some(actor)), step["actor"], "{phase} actor");
        board(&game, pack.body, step, &phase);
        let view = game.observe(actor).unwrap();
        let inactive = game.observe(other(actor)).unwrap();
        assert!(inactive.candidates().is_none(), "{phase} other ballot");
        assert_eq!(view.request_id, Some(request_id));
        let Some(ChoiceSchema::Set { min, max }) = view.choice_schema() else {
            panic!("{phase} expected set schema");
        };
        assert_eq!(json!(["set", min, max]), step["schema"], "{phase}");
        let options = view.candidates().unwrap();
        let cache = &game.entry.observers[usize::from(actor.index())];
        let world = &game.entry.world;
        let actual: Vec<_> = options
            .iter()
            .map(|option| {
                let entity = cache
                    .resolve_handle(world, option.subject.unwrap())
                    .unwrap();
                let definition = world.resolve_entity(entity).unwrap().definition;
                (entity.entity.0 + 1, card_id(pack.body, definition))
            })
            .collect();
        assert_eq!(json!(actual), step["options"], "{phase} exact candidates");
        let indexes: Vec<usize> = serde_json::from_value(step["answer"].clone()).unwrap();
        let answer: Vec<_> = indexes
            .into_iter()
            .map(|index| options[index].subject.unwrap())
            .collect();
        game.submit_mulligan(actor, request_id, &answer)
            .unwrap_or_else(|error| panic!("{phase} submit: {error:?}"));
    }
    assert_eq!(
        game.advance(),
        OpeningProgress::Beginning {
            active: game.entry.first
        },
        "{label}"
    );
    board(&game, pack.body, &oracle["handoff"], label);
    let entry = game.into_beginning().unwrap();
    assert_eq!(
        entry.rng.cursor(),
        oracle["random"].as_array().unwrap().len(),
        "{label} opening random tape"
    );
    entry
}

#[test]
#[ignore = "requires the frozen Standard archive and Python V136 tournament opening transcript"]
fn v136_tournament_all_ordered_openings() {
    let archive = archive();
    let pack = read_pack(&archive).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let decks = decks();
    assert_eq!(decks.len(), 36);
    let path = std::env::var_os("TCG_RIFTBOUND_OPENING_ORACLE")
        .expect("run v136_opening_oracle.py and set TCG_RIFTBOUND_OPENING_ORACLE");
    let transcript = BufReader::new(fs::File::open(path).unwrap());
    let mut seen = BTreeSet::new();
    let mut rejected = Vec::new();
    for (index, row) in transcript.lines().enumerate() {
        let row: Value = serde_json::from_str(&row.unwrap()).unwrap();
        let pair: [String; 2] = serde_json::from_value(row["decks"].clone()).unwrap();
        let seed = row["seed"].as_u64().unwrap();
        assert_eq!(seed, index as u64 + 1);
        assert_eq!(row["snapshot"], SNAPSHOT);
        assert_eq!(row["release"], RELEASE);
        assert!(seen.insert(pair.clone()), "duplicate pairing {pair:?}");
        let label = format!("{} against {} seed {seed}", pair[0], pair[1]);
        if let Some(reason) = row["legacy_rejection"].as_str() {
            rejected.push(format!("{label}: {reason}"));
        } else {
            let tape = random_tape(&row["random"]);
            replay(
                &pack,
                [&decks[&pair[0]], &decks[&pair[1]]],
                &row,
                &tape,
                &label,
            );
        }
    }
    assert_eq!(seen.len(), decks.len().pow(2));
    assert!(
        rejected.is_empty(),
        "{} pairings rejected by Python V136; first sample: {:?}",
        rejected.len(),
        &rejected[..rejected.len().min(5)]
    );
    println!(
        "{} ordered pairings, {} mulligan ballots, both seats' views and exact random tapes",
        seen.len(),
        seen.len() * 2
    );
}
