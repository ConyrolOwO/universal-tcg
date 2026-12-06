use std::{fmt::Write, fs};

use tcg_core::random::ScriptedRng;
use tcg_pack::{
    DeckEntry, DeckMeta,
    game_pack::{PackBytes, read_pack},
};

use super::*;

mod tournament;

const SEED_1: &str = include_str!("tests/v136-seed-1.txt");
const SEED_2: &str = include_str!("tests/v136-seed-2.txt");
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

// V1's actual published Constructed Bashful Bloom fixture, with the chosen
// champion extracted from main and all the remaining physical order retained.
pub(crate) fn deck() -> DeckSpec {
    let entry = |slug, count| DeckEntry {
        card_id: format!("riftbound:{slug}"),
        count,
        preferred_printing_id: None,
    };
    let main = [
        "apprentice-smith",
        "clockwork-keeper",
        "forecaster",
        "icevale-archer",
        "lonely-poro",
        "mournful-witness",
        "mutated-mouser",
        "otterpus",
        "plundering-poro",
        "scuttle-crab",
        "stalwart-poro",
        "steel-paws",
        "watchful-sentry",
    ];
    DeckSpec {
        game_id: "riftbound".into(),
        name: "V136 Bashful Bloom".into(),
        target_format: Some("standard".into()),
        sections: [
            ("legend", vec![entry("bashful-bloom", 1)]),
            ("chosen_champion", vec![entry("lillia-fae-fawn", 1)]),
            (
                "main",
                main.into_iter().map(|slug| entry(slug, 3)).collect(),
            ),
            (
                "runes",
                ["mind-rune", "calm-rune"]
                    .into_iter()
                    .cycle()
                    .take(12)
                    .map(|slug| entry(slug, 1))
                    .collect(),
            ),
            (
                "battlefields",
                [
                    "black-flame-altar",
                    "void-gate",
                    "heisho-shell-of-the-world",
                ]
                .into_iter()
                .map(|slug| entry(slug, 1))
                .collect(),
            ),
        ]
        .into_iter()
        .map(|(key, cards)| (key.to_owned(), cards))
        .collect(),
        metadata: DeckMeta::default(),
    }
}

fn archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_SETUP_PACK")
        .expect("set TCG_RIFTBOUND_SETUP_PACK to the archived V136 Constructed candidate");
    let bytes = fs::read(path).expect("read V136 Constructed candidate");
    let mut archive = PackBytes::with_capacity(bytes.len());
    archive.extend_from_slice(&bytes);
    archive
}

fn tape(expected: &str) -> Vec<u64> {
    expected
        .lines()
        .find_map(|line| line.strip_prefix("random|"))
        .unwrap()
        .split(',')
        .map(|draw| {
            let (upper, pick) = draw.split_once(':').unwrap();
            let upper: u128 = upper.parse().unwrap();
            let pick: u128 = pick.parse().unwrap();
            // The midpoint of the Lemire interval encodes this exact bounded result.
            ((((2 * pick) + 1) << 63) / upper) as u64
        })
        .collect()
}

#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_SETUP_PACK"]
fn v136_oracle_opening_fixed_and_random_first() {
    let archive = archive();
    let pack = read_pack(&archive).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let deck = deck();
    let prepared = PreparedOpening::new(&pack, [&deck, &deck]).unwrap();
    for (fixture, fixed, first, answers) in [
        (SEED_1, Some(A), A, [[3, 0].as_slice(), [2].as_slice()]),
        (SEED_2, None, B, [[3, 1].as_slice(), [].as_slice()]),
    ] {
        let words = tape(fixture);
        let mut game = prepared.start(fixed, ScriptedRng::new(&words)).unwrap();
        assert!(matches!(
            game.finish_empty_beginning(),
            Err(OpeningError::WrongPhase)
        ));
        let mut actual = String::new();
        for (turn, (actor, answer)) in [first, other(first)].into_iter().zip(answers).enumerate() {
            record(&mut actual, &game, pack.body, turn);
            let OpeningProgress::Mulligan {
                actor: actual_actor,
                request_id,
            } = game.advance()
            else {
                panic!("expected an opening mulligan");
            };
            assert_eq!(actor, actual_actor);
            let view = game.observe(actor).unwrap();
            let own_hand = view
                .cards_in(game.zones().get(actor, SeatZone::Hand))
                .unwrap();
            let candidates = view.candidates().unwrap();
            let handles: Vec<_> = answer
                .iter()
                .map(|&index| candidates[index].subject.unwrap())
                .collect();
            assert_eq!(
                candidates
                    .iter()
                    .map(|action| action.subject.unwrap())
                    .collect::<Vec<_>>(),
                own_hand.iter().map(|card| card.handle).collect::<Vec<_>>()
            );
            let duplicate = candidates[0].subject.unwrap();
            let arbitrary = game
                .observe(actor)
                .unwrap()
                .cards_in(game.zones().get(actor, SeatZone::Legend))
                .unwrap()[0]
                .handle;
            assert!(matches!(
                game.submit_mulligan(actor, request_id, &[arbitrary]),
                Err(OpeningError::InvalidChoice)
            ));
            assert!(matches!(
                game.submit_mulligan(other(actor), request_id, &handles),
                Err(OpeningError::InvalidChoice)
            ));
            assert!(matches!(
                game.submit_mulligan(actor, request_id, &[duplicate, duplicate]),
                Err(OpeningError::InvalidChoice)
            ));
            assert!(matches!(
                game.submit_mulligan(actor, request_id + 1, &handles),
                Err(OpeningError::InvalidChoice)
            ));
            game.submit_mulligan(actor, request_id, &handles).unwrap();
        }
        assert_eq!(game.advance(), OpeningProgress::Beginning { active: first });
        game.finish_empty_beginning().unwrap();
        assert_eq!(game.advance(), OpeningProgress::FirstMain { active: first });
        record(&mut actual, &game, pack.body, 2);
        let expected = fixture
            .lines()
            .filter(|line| !line.starts_with('#') && !line.starts_with("random|"));
        for (line, (actual, expected)) in actual.lines().zip(expected.clone()).enumerate() {
            assert_eq!(actual, expected, "{fixed:?} line {}", line + 1);
        }
        assert_eq!(actual.lines().count(), expected.count());
        let duel = game.into_first_main().unwrap();
        assert_eq!(duel.rng.cursor(), words.len());
        assert_eq!(duel.first, first);
        assert_eq!(
            duel.turns_started,
            SEATS.map(|seat| u32::from(seat == first))
        );
        assert_eq!(duel.priority, Some(first));
        assert_eq!(
            duel.battlefields.map(|selected| selected.site),
            duel.zones.fields
        );
        for selected in duel.battlefields {
            assert_eq!(
                duel.world.resolve_entity(selected.card).unwrap().definition,
                selected.definition
            );
        }
    }
}

#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_SETUP_PACK"]
fn v136_missing_pair_coin_rolls_back_both_views_and_retries() {
    let archive = archive();
    let pack = read_pack(&archive).unwrap();
    let deck = deck();
    let words = tape(SEED_2);
    let mut game = Opening::new(
        &pack,
        [&deck, &deck],
        None,
        ScriptedRng::new(&words[..words.len() - 1]),
    )
    .unwrap();
    let mut before = String::new();
    record(&mut before, &game, pack.body, 0);
    let view = game.observe(B).unwrap();
    let request = view.request_id.unwrap();
    let ballot = view.candidates().unwrap();
    let selected = [ballot[3].subject.unwrap(), ballot[1].subject.unwrap()];
    assert!(matches!(
        game.submit_mulligan(B, request, &selected),
        Err(OpeningError::Rng(_))
    ));
    let mut after = String::new();
    record(&mut after, &game, pack.body, 0);
    assert_eq!(after, before);
    assert_eq!(game.entry.rng.cursor(), words.len() - 1);
    game.submit_mulligan(B, request, &[selected[0]]).unwrap();
    game.submit_mulligan(A, request, &[]).unwrap();
    assert_eq!(game.advance(), OpeningProgress::Beginning { active: B });
    let duel = game.into_beginning().unwrap();
    assert_eq!(duel.priority, None);
    assert!(members(&duel.world, duel.zones.get(B, SeatZone::Runes)).is_empty());
    assert_eq!(duel.rng.cursor(), words.len() - 1);
}

fn seat_name(seat: Option<SeatId>) -> &'static str {
    match seat {
        Some(A) => "A",
        Some(B) => "B",
        None => "-",
        _ => unreachable!(),
    }
}

fn record(
    out: &mut String,
    game: &Opening<ScriptedRng<'_>>,
    pack: &ArchivedGamePack,
    phase: usize,
) {
    let world = &game.entry.world;
    let zones = game.zones();
    let mut names = vec![
        "battlefield.1".to_owned(),
        "battlefield.2".to_owned(),
        "battlefields".to_owned(),
    ];
    for seat in SEATS {
        names
            .extend(SeatZone::ALL.map(|role| format!("{}.{}", seat_name(Some(seat)), role.kind())));
    }
    let zone_name = |zone: ZoneId| names[usize::from(zone.0)].as_str();
    let def = |id: CardDefId| {
        pack.strings[pack.cards[id.0 as usize].card_id.to_native() as usize]
            .as_str()
            .strip_prefix("riftbound:")
            .unwrap()
    };
    let faces = |ids: &[CardDefId]| ids.iter().copied().map(def).collect::<Vec<_>>().join(",");
    writeln!(out, "phase|{phase}").unwrap();
    for (index, name) in names.iter().enumerate() {
        let physical = members(world, ZoneId(index as u8))
            .iter()
            .map(|entity| (entity.0 + 1).to_string())
            .collect::<Vec<_>>()
            .join(",");
        writeln!(out, "world|{name}|{physical}").unwrap();
    }
    for viewer in SEATS {
        let view = game.observe(viewer).unwrap();
        let seat = seat_name(Some(viewer));
        let name = match view.phase {
            OpeningPhase::Mulligan => "mulligan",
            OpeningPhase::Beginning => "beginning",
            OpeningPhase::Main => "main",
        };
        writeln!(
            out,
            "match|{seat}|{name}|{}|{}|{}|{}",
            seat_name(Some(view.first)),
            seat_name(view.active),
            seat_name(view.priority),
            view.turn
        )
        .unwrap();
        for (index, name) in names.iter().enumerate() {
            let zone = ZoneId(index as u8);
            let cards = view.cards_in(zone).unwrap();
            assert!(cards.iter().all(|card| card.orientation == READY));
            let total = view
                .zone_total(zone)
                .map_or_else(|| "-".to_owned(), |n| n.to_string());
            let ids = cards
                .iter()
                .map(|card| def(card.definition))
                .collect::<Vec<_>>()
                .join(",");
            writeln!(out, "view|{seat}|{name}|{total}|{ids}").unwrap();
        }
        if phase < 2 {
            match view.choice_schema() {
                Some(ChoiceSchema::Set { min, max }) => {
                    assert_eq!(view.request_id, Some(1));
                    let own_hand = view.cards_in(zones.get(viewer, SeatZone::Hand)).unwrap();
                    let actions = view.candidates().unwrap();
                    let ordered = actions
                        .iter()
                        .map(|action| {
                            def(own_hand
                                .iter()
                                .find(|card| Some(card.handle) == action.subject)
                                .unwrap()
                                .definition)
                        })
                        .collect::<Vec<_>>()
                        .join(",");
                    writeln!(out, "choice|{seat}|set|{min}|{max}|{ordered}").unwrap();
                }
                None => writeln!(out, "choice|{seat}|-").unwrap(),
                _ => unreachable!(),
            }
        } else {
            assert!(view.candidates().is_none());
        }
        for event in view.events {
            write!(out, "event|{seat}|").unwrap();
            match *event {
                OpeningEvent::ZoneShuffled(zone) => {
                    writeln!(out, "ZoneShuffled|{}", zone_name(zone))
                }
                OpeningEvent::ZoneMoved {
                    from,
                    to,
                    count,
                    faces: visible,
                } => writeln!(
                    out,
                    "ZoneMoved|{}|{}|{count}|{}",
                    zone_name(from),
                    zone_name(to),
                    faces(visible.as_slice())
                ),
                OpeningEvent::BattlefieldsSelected(selected) => {
                    writeln!(out, "BattlefieldsSelected|{}", faces(&selected))
                }
                OpeningEvent::FirstPlayerDetermined(actor) => {
                    writeln!(out, "FirstPlayerDetermined|{}", seat_name(Some(actor)))
                }
                OpeningEvent::CardsRecycled {
                    seat: actor,
                    destination,
                    count,
                } => writeln!(
                    out,
                    "CardsRecycled|{}|{}|{count}",
                    seat_name(Some(actor)),
                    zone_name(destination)
                ),
                OpeningEvent::MulliganCompleted { seat: actor, count } => {
                    writeln!(out, "MulliganCompleted|{}|{count}", seat_name(Some(actor)))
                }
                OpeningEvent::TurnStarted(actor) => {
                    writeln!(out, "TurnStarted|{}", seat_name(Some(actor)))
                }
                OpeningEvent::BeginningStepStarted(actor) => {
                    writeln!(out, "BeginningStepStarted|{}", seat_name(Some(actor)))
                }
                OpeningEvent::RunesChanneled { seat: actor, count } => {
                    writeln!(out, "RunesChanneled|{}|{count}", seat_name(Some(actor)))
                }
            }
            .unwrap();
        }
    }
}

#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_SETUP_PACK"]
fn v136_oracle_first_three_main_steps() {
    use std::num::NonZeroU32;

    use tcg_core::play::{ResourceId, ResourcePools};

    use crate::{
        pack_symbol,
        priority::Window,
        turn::{TurnFlow, TurnPhase},
    };

    let archive = archive();
    let pack = read_pack(&archive).unwrap();
    let deck = deck();
    let script = tape(include_str!("tests/v136-seed-1.txt"));
    let mut setup =
        Opening::new(&pack, [&deck, &deck], Some(A), ScriptedRng::new(&script)).unwrap();
    for (actor, indexes) in [(A, &[3usize, 0][..]), (B, &[2usize][..])] {
        let OpeningProgress::Mulligan { request_id, .. } = setup.advance() else {
            panic!("expected mulligan request");
        };
        let view = setup.observe(actor).unwrap();
        let options = view.candidates().unwrap();
        let handles: Vec<_> = indexes
            .iter()
            .map(|&index| options[index].subject.unwrap())
            .collect();
        setup.submit_mulligan(actor, request_id, &handles).unwrap();
    }
    let mut entry = setup.into_beginning().unwrap();
    let mut turn = TurnFlow::<()>::from_opening(pack.body, &entry).unwrap();
    let mut pools = ResourcePools::default();
    let resource = |name| ResourceId(pack_symbol(pack.body, "resource", name).unwrap() as u8);
    let threshold = NonZeroU32::new(8).unwrap();
    let expected = [
        (A, 2, &[44u16, 48][..], &[5u16, 40, 4, 35, 38][..]),
        (B, 3, &[101u16, 106, 104][..], &[91u16, 97, 63, 61, 94][..]),
        (
            A,
            2,
            &[44u16, 48, 53, 47][..],
            &[5u16, 40, 4, 35, 38, 20][..],
        ),
    ];
    let cursor = entry.rng.cursor();
    for (offset, (actor, expected_channel, runes, hand)) in expected.into_iter().enumerate() {
        assert_eq!(turn.turn(), offset as u32 + 1);
        assert_eq!(turn.active(), actor);
        if offset > 0 {
            assert!(
                turn.awaken(pack.body, &mut entry.world, false)
                    .unwrap()
                    .is_empty()
            );
        }
        assert_eq!(turn.phase(), TurnPhase::Beginning);
        turn.finish_beginning(threshold).unwrap();
        assert_eq!(turn.base_channel_limit(), expected_channel);
        let channel = turn.channel(&mut entry.world, expected_channel, 0).unwrap();
        assert_eq!(channel.ready.len(), usize::from(expected_channel));
        assert!(channel.exhausted.is_empty());
        let drawn = turn
            .draw(&mut entry.world, &mut entry.rng, threshold, false)
            .unwrap();
        assert_eq!(drawn.count, 1);
        turn.finish_draw().unwrap();
        assert_eq!(turn.priority().window(), Window::Main(actor));
        assert_eq!(turn.scores().points(A).unwrap(), 0);
        assert_eq!(turn.scores().points(B).unwrap(), 0);
        for (role, expected) in [(SeatZone::Runes, runes), (SeatZone::Hand, hand)] {
            let zone = entry.zones.owned(actor, role).unwrap();
            let physical = entry
                .world
                .members(zone)
                .unwrap()
                .iter()
                .map(|entity| entity.0 + 1)
                .collect::<Vec<_>>();
            assert_eq!(physical, expected);
        }
        if offset < 2 {
            pools.set(A, resource("energy"), 2).unwrap();
            pools.set(B, resource("power_mind"), 1).unwrap();
            pools.set(A, resource("experience"), 3).unwrap();
            turn.begin_ending(actor).unwrap();
            let started = turn.finish_ending(&mut pools).unwrap();
            assert_eq!(started.seat, other(actor));
            assert!(!started.is_extra);
            assert_eq!(pools.amount(A, resource("energy")), Some(0));
            assert_eq!(pools.amount(B, resource("power_mind")), Some(0));
            assert_eq!(pools.amount(A, resource("experience")), Some(3));
        }
    }
    assert_eq!(turn.turns_started(), [2, 1]);
    assert_eq!(entry.rng.cursor(), cursor);
}

#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_SETUP_PACK"]
fn v136_duel_integrates_opening_runes_and_immediate_deployment() {
    use tcg_core::play::FizzlePolicy;

    use crate::{
        deployment::DeploymentChoice,
        duel::{ChainProgress, Duel},
        priority::Window,
    };

    let archive = archive();
    let pack = read_pack(&archive).unwrap();
    let deck = deck();
    let script = tape(include_str!("tests/v136-seed-1.txt"));
    let mut setup =
        Opening::new(&pack, [&deck, &deck], Some(A), ScriptedRng::new(&script)).unwrap();
    for (actor, indexes) in [(A, &[3usize, 0][..]), (B, &[2usize][..])] {
        let OpeningProgress::Mulligan { request_id, .. } = setup.advance() else {
            panic!("expected mulligan");
        };
        let view = setup.observe(actor).unwrap();
        let candidates = view.candidates().unwrap();
        let handles = indexes
            .iter()
            .map(|&index| candidates[index].subject.unwrap())
            .collect::<Vec<_>>();
        setup.submit_mulligan(actor, request_id, &handles).unwrap();
    }
    let mut duel = Duel::from_opening(&pack, setup.into_beginning().unwrap()).unwrap();
    let zones = duel.zones();
    for (turn, actor, channel) in [(1, A, 2), (2, B, 3), (3, A, 2)] {
        assert_eq!(duel.turn().active(), actor);
        assert_eq!(duel.turn().turn(), turn);
        if turn > 1 {
            assert!(duel.awaken(false).unwrap().is_empty());
        }
        duel.finish_beginning().unwrap();
        assert_eq!(
            duel.channel(channel, 0).unwrap().ready.len(),
            channel as usize
        );
        assert_eq!(duel.draw_for_turn().unwrap().count, 1);
        duel.finish_draw().unwrap();
        if turn < 3 {
            duel.begin_ending(actor).unwrap();
            assert_eq!(duel.finish_ending().unwrap(), other(actor));
        }
    }

    let [champion, base, runes, rune_deck] = [
        SeatZone::Champion,
        SeatZone::Base,
        SeatZone::Runes,
        SeatZone::RuneDeck,
    ]
    .map(|role| zones.owned(A, role).unwrap());
    let source = duel
        .world()
        .bind_entity(duel.world().members(champion).unwrap()[0])
        .unwrap();
    assert_eq!(source.entity.0 + 1, 2);
    let id = duel
        .deploy(DeploymentChoice {
            actor: A,
            source,
            destination: base,
            accelerate: true,
        })
        .unwrap();
    assert_eq!(duel.turn().priority().window(), Window::ReadyToResolve(id));
    let ChainProgress::CleaningUp {
        id: resolved,
        entered: Some(entered),
    } = duel
        .begin_chain_resolution(FizzlePolicy::KeepIndependentEffects)
        .unwrap()
    else {
        panic!("normal deployment should enter immediately");
    };
    assert_eq!(resolved, id);
    assert_eq!(entered.object.entity, source.entity);
    assert_ne!(entered.object.incarnation, source.incarnation);
    assert_eq!(entered.destination, base);
    assert_eq!(entered.orientation, READY);
    assert_eq!(duel.finish_chain_cleanup(id).unwrap(), Window::Main(A));
    let physical = |zone| {
        duel.world()
            .members(zone)
            .unwrap()
            .iter()
            .map(|entity| entity.0 + 1)
            .collect::<Vec<_>>()
    };
    assert_eq!(physical(runes), [48, 53, 47]);
    assert_eq!(physical(rune_deck), [43, 46, 51, 52, 49, 45, 50, 42, 44]);

    duel.project(None).unwrap();
    let a = duel.observe(A).unwrap();
    let b = duel.observe(B).unwrap();
    let opponent_reserve = zones.owned(B, SeatZone::BattlefieldReserve).unwrap();
    assert_eq!(a.zone_total(opponent_reserve), None);
    assert_eq!(b.zone_total(opponent_reserve), Some(2));
    assert_eq!(a.cards_in(base).unwrap().len(), 1);
    assert_eq!(b.cards_in(base).unwrap().len(), 1);
}

#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_SETUP_PACK"]
fn v136_whole_bashful_mirror_conquer_and_hold_reaches_eight() {
    use std::num::NonZeroU32;

    use crate::{
        deployment::DeploymentChoice,
        duel::{ChainProgress, Duel},
        movement::{MoveCommand, MoveCommit, RouteRule},
        points::{BattlefieldScore, ScorePolicy},
        priority::Window,
        scoring::UnitScoringKind,
        turn::TurnPhase,
    };
    use tcg_core::play::FizzlePolicy;

    let archive = archive();
    let pack = read_pack(&archive).unwrap();
    let deck = deck();
    let script = tape(include_str!("tests/v136-seed-1.txt"));
    let mut setup =
        Opening::new(&pack, [&deck, &deck], Some(A), ScriptedRng::new(&script)).unwrap();
    for (actor, indexes) in [(A, &[3usize, 0][..]), (B, &[2usize][..])] {
        let OpeningProgress::Mulligan { request_id, .. } = setup.advance() else {
            panic!("expected mulligan")
        };
        let view = setup.observe(actor).unwrap();
        let handles = indexes
            .iter()
            .map(|&index| view.candidates().unwrap()[index].subject.unwrap())
            .collect::<Vec<_>>();
        setup.submit_mulligan(actor, request_id, &handles).unwrap();
    }
    let mut duel = Duel::from_opening(&pack, setup.into_beginning().unwrap()).unwrap();
    let zones = duel.zones();
    let base = zones.owned(A, SeatZone::Base).unwrap();
    let hand = zones.owned(A, SeatZone::Hand).unwrap();
    let site = zones.fields[1];
    let points = ScorePolicy {
        threshold: NonZeroU32::new(8).unwrap(),
        battlefield_prevented: false,
        point_gain_prevented: false,
        replace_point_with_draw: None,
    };
    let expected_score = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8];
    for (offset, expected) in expected_score.into_iter().enumerate() {
        let number = offset as u32 + 1;
        let actor = if number % 2 == 1 { A } else { B };
        assert_eq!((duel.turn().turn(), duel.turn().active()), (number, actor));
        if number > 1 {
            duel.awaken(false).unwrap();
        }
        assert_eq!(duel.capture_beginning().unwrap(), 0);
        if actor == A && number >= 5 {
            duel.score(
                BattlefieldScore {
                    actor,
                    site,
                    kind: UnitScoringKind::Hold,
                },
                points,
            )
            .unwrap();
        }
        duel.finish_beginning().unwrap();
        if number == 17 {
            assert_eq!(duel.turn().phase(), TurnPhase::Finished);
            assert_eq!(duel.turn().winner(), Some(A));
        } else {
            let runes = duel.turn().base_channel_limit();
            duel.channel(runes, 0).unwrap();
            duel.draw_for_turn().unwrap();
            duel.finish_draw().unwrap();
        }

        if number == 1 {
            let id = duel
                .world()
                .members(hand)
                .unwrap()
                .iter()
                .copied()
                .find(|&id| id.0 + 1 == 40)
                .unwrap();
            let source = duel.world().bind_entity(id).unwrap();
            let card = &pack.body.cards
                [duel.world().resolve_entity(source).unwrap().definition.0 as usize];
            assert_eq!(
                pack.body.strings[card.card_id.to_native() as usize].as_str(),
                "riftbound:watchful-sentry"
            );
            let chain = duel
                .deploy(DeploymentChoice {
                    actor,
                    source,
                    destination: base,
                    accelerate: false,
                })
                .unwrap();
            assert!(
                matches!(duel.begin_chain_resolution(FizzlePolicy::KeepIndependentEffects).unwrap(), ChainProgress::CleaningUp { id, entered: Some(_) } if id == chain)
            );
            duel.finish_chain_cleanup(chain).unwrap();
        }

        if number == 3 {
            let mut request = duel
                .prepare_move(
                    MoveCommand {
                        actor,
                        destination: site,
                    },
                    |_, _| RouteRule::default(),
                )
                .unwrap();
            let MoveCommit::Applied(moved) = duel
                .commit_move(&mut request, &[0], |_, _| RouteRule::default())
                .unwrap()
            else {
                panic!("expected actual move")
            };
            duel.capture_moved(moved).unwrap();
            assert!(duel.open_move_showdown(moved, false).unwrap());
            assert_eq!(duel.pass(A).unwrap(), Window::ShowdownFocus(B));
            assert_eq!(duel.pass(B).unwrap(), Window::FinishShowdown);
            let control = duel.update_showdown_control().unwrap();
            duel.score(control.conquer.unwrap(), points).unwrap();
            duel.finish_showdown().unwrap();
        }
        assert_eq!(
            duel.turn().scores().points(A).unwrap(),
            expected,
            "turn {number}"
        );
        assert_eq!(duel.turn().scores().points(B).unwrap(), 0, "turn {number}");
        if number != 17 {
            duel.begin_ending(actor).unwrap();
            duel.finish_ending().unwrap();
        }
    }
    let (id, orientation) = duel
        .world()
        .members(site)
        .unwrap()
        .iter()
        .map(|&id| (id.0 + 1, duel.world().entity(id).unwrap().orientation))
        .next()
        .unwrap();
    assert_eq!((id, orientation), (40, READY));
    assert_eq!(duel.turn().priority().window(), Window::Ended);
}

#[test]
#[ignore = "requires the real V136 Constructed archive in TCG_RIFTBOUND_SETUP_PACK"]
fn prepared_opening_preserves_physical_deal_and_seat_local_ballots_across_starts() {
    let archive = archive();
    let pack = read_pack(&archive).unwrap();
    let first_deck = deck();
    let mut second_deck = deck();
    for section in ["main", "runes", "battlefields"] {
        second_deck.sections.get_mut(section).unwrap().reverse();
    }
    let decks = [&first_deck, &second_deck];
    let prepared = PreparedOpening::new(&pack, decks).unwrap();
    assert!(matches!(
        prepared.start(None, ScriptedRng::new(&[])),
        Err(OpeningError::Rng(_))
    ));
    for (fixture, fixed) in [(SEED_1, Some(A)), (SEED_2, None), (SEED_1, Some(A))] {
        let words = tape(fixture);
        let mut ordinary = Opening::new(&pack, decks, fixed, ScriptedRng::new(&words)).unwrap();
        let mut repeated = prepared.start(fixed, ScriptedRng::new(&words)).unwrap();
        for count in [2, 1] {
            assert_same_opening(&ordinary, &repeated);
            for game in [&mut ordinary, &mut repeated] {
                let OpeningProgress::Mulligan { actor, request_id } = game.advance() else {
                    panic!("expected mulligan");
                };
                let options = game.observe(actor).unwrap().candidates().unwrap();
                let handles: Vec<_> = options
                    .iter()
                    .take(count)
                    .map(|option| option.subject.unwrap())
                    .collect();
                game.submit_mulligan(actor, request_id, &handles).unwrap();
            }
        }
        assert_same_opening(&ordinary, &repeated);
        ordinary.finish_empty_beginning().unwrap();
        repeated.finish_empty_beginning().unwrap();
        assert_same_opening(&ordinary, &repeated);
    }

    let mut invalid = second_deck;
    invalid.sections.remove("legend");
    assert!(matches!(
        PreparedOpening::new(&pack, [&first_deck, &invalid]),
        Err(OpeningError::IllegalDeck { seat: B, .. })
    ));
    let bad_first = SeatId::new(2).unwrap();
    assert!(
        matches!(prepared.start(Some(bad_first), ScriptedRng::new(&[])), Err(OpeningError::InvalidFirstSeat(seat)) if seat == bad_first)
    );
    assert!(
        matches!(Opening::new(&pack, [&invalid, &invalid], Some(bad_first), ScriptedRng::new(&[])), Err(OpeningError::InvalidFirstSeat(seat)) if seat == bad_first)
    );
}

fn assert_same_opening(left: &Opening<ScriptedRng<'_>>, right: &Opening<ScriptedRng<'_>>) {
    assert_eq!(left.progress, right.progress);
    assert_eq!(left.zones(), right.zones());
    assert_eq!(left.entry.battlefields, right.entry.battlefields);
    assert_eq!(left.entry.extra_legends, right.entry.extra_legends);
    assert_eq!(left.entry.rng.cursor(), right.entry.rng.cursor());
    let a = &left.entry.world;
    let b = &right.entry.world;
    assert!(a.entities().eq(b.entities()));
    assert_eq!(a.zone_count(), b.zone_count());
    for zone in (0..a.zone_count()).map(ZoneId) {
        assert_eq!(a.zone(zone), b.zone(zone));
        assert_eq!(a.members(zone), b.members(zone));
    }
    for seat in SEATS {
        let a = left.observe(seat).unwrap();
        let b = right.observe(seat).unwrap();
        assert_eq!(a.board, b.board);
        assert_eq!(a.events, b.events);
        assert_eq!(a.request_id, b.request_id);
        let opposing_hand = left.zones().get(other(seat), SeatZone::Hand);
        assert!(a.cards_in(opposing_hand).unwrap().is_empty());
        let opposing_reserve = left.zones().get(other(seat), SeatZone::BattlefieldReserve);
        assert_eq!(a.zone_total(opposing_reserve), None);
    }
}
