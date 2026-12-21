//! V1 V136 read-only mirror opening witnesses, including ordered physical choices.

#[path = "hidden_tests.rs"]
mod hidden_tests;

use std::{fs, sync::OnceLock};

use tcg_core::{IncarnationChange, Location, SnapshotIdentity, random::ScriptedRng};
use tcg_ir::{
    activation_spec::read_activation_spec,
    eval::{EvalContext, ExprHost},
    play_spec::PaymentRef,
    vm::{Bindings, TargetBindings},
};
use tcg_pack::{
    ArchivedSlotStatus, DeckEntry, DeckMeta, DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::{
    board_view::{BoardFacts, BoardModel, BoardServices},
    history::TurnHistory,
    resources::RuneRules,
    setup::{DuelEntry, Opening, OpeningProgress, SeatZone},
};

use super::*;
use tcg_core::play::ResourcePools;

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SEED1: &str = include_str!("../setup/tests/v136-seed-1.txt");
const SEED2: &str = include_str!("../setup/tests/v136-seed-2.txt");
const REQUEST: NonZeroU32 = NonZeroU32::new(4).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

const MAIN1: &[&str] = &[
    "unit/5/apprentice-smith/A.base/2/0/false",
    "unit/40/watchful-sentry/A.base/2/0/false",
    "unit/4/apprentice-smith/A.base/2/0/false",
    "unit/35/stalwart-poro/A.base/2/0/false",
    "unit/38/steel-paws/A.base/1/0/false",
    "tap/44/mind-rune",
    "recycle/44/mind-rune",
    "tap/48/mind-rune",
    "recycle/48/mind-rune",
    "end_turn",
];

const MAIN2: &[&str] = &[
    "unit/65/forecaster/B.base/2/0/false",
    "unit/61/apprentice-smith/B.base/2/0/false",
    "unit/62/clockwork-keeper/B.base/2/0/false",
    "unit/68/icevale-archer/B.base/2/0/false",
    "unit/76/mournful-witness/B.base/2/0/false",
    "tap/98/mind-rune",
    "recycle/98/mind-rune",
    "tap/99/calm-rune",
    "recycle/99/calm-rune",
    "end_turn",
];

const SEED2_COHORT: &[(u16, &str)] = &[
    (65, "forecaster"),
    (62, "clockwork-keeper"),
    (76, "mournful-witness"),
];
const ARCHIVE_446: [u8; 32] = [
    0x94, 0x4b, 0x4b, 0x69, 0x05, 0x86, 0xe3, 0xfa, 0x3a, 0x42, 0xa7, 0x4a, 0x47, 0x86, 0x4e, 0x25,
    0x5f, 0x31, 0xc3, 0x5d, 0xcf, 0x2b, 0x3a, 0x0a, 0xe8, 0x03, 0xf5, 0x53, 0x1a, 0x09, 0x47, 0xeb,
];
const ARCHIVE_458: [u8; 32] = [
    0x31, 0xc8, 0xb1, 0x79, 0xd1, 0xec, 0xf4, 0x76, 0x4b, 0x4f, 0xd9, 0x7a, 0xac, 0xe8, 0xe6, 0xa5,
    0x45, 0x9f, 0xa6, 0x30, 0x25, 0x1c, 0x8d, 0xba, 0x7b, 0x5b, 0x59, 0xeb, 0xff, 0xae, 0xf8, 0x93,
];

fn pack() -> PackView<'static> {
    static BYTES: OnceLock<PackBytes> = OnceLock::new();
    let archive = read_pack(BYTES.get_or_init(|| {
        let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
            .expect("set the V136 Constructed archive path");
        let file = fs::read(path).expect("read actual V136 archive");
        let mut aligned = PackBytes::with_capacity(file.len());
        aligned.extend_from_slice(&file);
        aligned
    }))
    .unwrap();
    assert_eq!(
        (archive.header.game_id, archive.header.snapshot_id),
        ("riftbound", SNAPSHOT)
    );
    assert_eq!(archive.body.cards.len(), 1106);
    archive
}

fn deck() -> DeckSpec {
    let card = |slug, count| DeckEntry {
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
            ("legend", vec![card("bashful-bloom", 1)]),
            ("chosen_champion", vec![card("lillia-fae-fawn", 1)]),
            ("main", main.into_iter().map(|name| card(name, 3)).collect()),
            (
                "runes",
                ["mind-rune", "calm-rune"]
                    .into_iter()
                    .cycle()
                    .take(12)
                    .map(|name| card(name, 1))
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
                .map(|name| card(name, 1))
                .collect(),
            ),
        ]
        .into_iter()
        .map(|(name, cards)| (name.into(), cards))
        .collect(),
        metadata: DeckMeta::default(),
    }
}

fn tape(fixture: &str) -> Vec<u64> {
    fixture
        .lines()
        .find_map(|line| line.strip_prefix("random|"))
        .unwrap()
        .split(',')
        .map(|pick| {
            let (upper, pick) = pick.split_once(':').unwrap();
            let upper: u128 = upper.parse().unwrap();
            let pick: u128 = pick.parse().unwrap();
            ((((2 * pick) + 1) << 63) / upper) as u64
        })
        .collect()
}

fn open<'t>(
    view: &PackView<'_>,
    tape: &'t [u64],
    fixed: Option<SeatId>,
    picks: [&[usize]; 2],
) -> DuelEntry<ScriptedRng<'t>> {
    let deck = deck();
    let mut opening = Opening::new(view, [&deck, &deck], fixed, ScriptedRng::new(tape)).unwrap();
    for answer in picks {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("mulligan choices precede first Main");
        };
        let observed = opening.observe(actor).unwrap();
        let options = observed.candidates().unwrap();
        let selected = answer
            .iter()
            .map(|&index| options[index].subject.unwrap())
            .collect::<Vec<_>>();
        opening
            .submit_mulligan(actor, request_id, &selected)
            .unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    opening.into_first_main().unwrap()
}

struct TestBoard<'a, 'p> {
    board: &'a BoardModel<'p>,
    history: &'a TurnHistory,
    facts: &'a BoardFacts,
    fields: &'a [BattlefieldControl],
}

impl DeploymentState for TestBoard<'_, '_> {
    fn expressions<'a>(&'a self, world: &'a WorldState) -> impl ExprHost + 'a {
        self.board.view(
            world,
            BoardServices {
                history: self.history,
                resources: None,
                facts: self.facts,
            },
        )
    }

    fn battlefield_controller(&self, _: &WorldState, site: ZoneId) -> Option<SeatId> {
        self.fields
            .iter()
            .find(|field| field.site == site)?
            .controller
    }
}

fn key(pack: &PackView<'_>, world: &WorldState, subject: EntityRef) -> String {
    let id = world.resolve_entity(subject).unwrap().definition;
    let card = &pack.body.cards[id.0 as usize];
    let raw = pack.body.strings[card.card_id.to_native() as usize].as_str();
    format!(
        "{}/{}",
        subject.entity.0 + 1,
        raw.strip_prefix("riftbound:").unwrap()
    )
}

fn check_main(pack: &PackView<'_>, world: &WorldState, ballot: &PriorityBallot, expected: &[&str]) {
    let functions = |action| match action {
        PriorityAction::Deploy(option) => {
            assert_eq!(option.kind, DeploymentKind::Unit);
            assert_eq!(
                world.zone(option.choice.destination).unwrap().owner,
                Some(ballot.actor())
            );
            format!(
                "unit/{}/{}.base/{}/{}/{}",
                key(pack, world, option.choice.source),
                ["A", "B"][usize::from(option.choice.actor.index())],
                option.energy,
                option.power,
                option.choice.accelerate,
            )
        }
        PriorityAction::Rune(rune) => {
            let kind = match rune.kind {
                RuneActionKind::Exhaust => "tap",
                RuneActionKind::Recycle => "recycle",
            };
            format!("{kind}/{}", key(pack, world, rune.source))
        }
        PriorityAction::EndTurn => "end_turn".to_owned(),
        unexpected => panic!("unexpected first Main action {unexpected:?}"),
    };
    let rows = ballot
        .trusted_actions()
        .iter()
        .copied()
        .map(functions)
        .collect::<Vec<_>>();
    assert_eq!(rows, expected);
}

fn act<'p>(
    pack: &PackView<'p>,
    tape: &[u64],
    fixed: Option<SeatId>,
    picks: [&[usize]; 2],
    expected: &[&str],
    cohort: &[(u16, &str)],
) {
    let mut entry = open(pack, tape, fixed, picks);
    let player = entry.first;
    let enemy = SeatId::new(player.index() ^ 1).unwrap();
    let me = usize::from(player.index());
    let them = usize::from(enemy.index());
    let zones = entry.zones;
    let deployment = Deployments::from_pack(pack.body, zones).unwrap();
    let movement = Movement::from_archive(pack.body, zones).unwrap();
    let runes = RuneRules::read(pack, zones).unwrap();
    let board = BoardModel::from_archive(pack.body).unwrap();
    let mut pools = ResourcePools::default();
    let turn = TurnFlow::<()>::from_opening(pack.body, &entry).unwrap();
    let facts = BoardFacts::default();
    let fields = zones.fields.map(|site| BattlefieldControl {
        site,
        controller: None,
    });
    let board = TestBoard {
        board: &board,
        history: turn.history(),
        facts: &facts,
        fields: &fields,
    };
    let rules = PriorityChoices {
        deployments: &deployment,
        movement: &movement,
        fields: &fields,
    };
    let identity = SnapshotIdentity {
        pack_sha256: pack.header.content_sha256,
        ir_abi_version: pack.header.ir_abi_version,
        dialect_abi_version: pack.header.dialect_abi_version,
    };
    let before = entry.world.snapshot(identity).unwrap();
    let PriorityBallotState::Choice(ballot) = rules
        .build(
            &DeploymentContext {
                world: &mut entry.world,
                pools: &mut pools,
                runes: &runes,
                board: &board,
            },
            &turn,
            REQUEST,
            |_, _| RouteRule::default(),
            &[],
        )
        .unwrap()
    else {
        panic!("first Main must offer a ballot");
    };
    assert_eq!(entry.world.snapshot(identity).unwrap(), before);
    assert_eq!(pools, ResourcePools::default());
    let expected = without_unimplemented(pack, &entry.world, player, zones, expected, cohort);
    check_main(pack, &entry.world, &ballot, &expected);
    assert_eq!(ballot.projection().schema, ChoiceSchema::Option);

    for observer in &mut entry.observers {
        observer
            .rebuild(&entry.world, Some(ballot.projection()), |_, _, _, _| None)
            .unwrap();
    }
    let first = entry.observers[me].observe_dto(pack.body).unwrap();
    let observed = entry.observers[me].observe_view();
    let candidates = observed.candidates.unwrap();
    assert!(entry.observers[them].observe_view().candidates.is_none());
    for (index, (&native, candidate)) in ballot.trusted_actions().iter().zip(candidates).enumerate()
    {
        let answer = PriorityResponse {
            request: REQUEST,
            option: index as u16,
        };
        assert_eq!(
            ballot.bind(
                &entry.world,
                turn.priority().window(),
                &entry.observers[me],
                player,
                answer
            ),
            Ok(native)
        );
        assert_eq!(
            ballot.bind(
                &entry.world,
                turn.priority().window(),
                &entry.observers[them],
                enemy,
                answer
            ),
            Err(BallotError::WrongSeat)
        );
        match native {
            PriorityAction::Deploy(option) => {
                assert_eq!(
                    ballot.cost(candidate.cost_ref),
                    Some(ActionCost {
                        energy: option.energy,
                        power: option.power
                    })
                );
                assert_eq!(
                    entry.observers[me].resolve_handle(&entry.world, candidate.subject.unwrap()),
                    Some(option.choice.source)
                );
            }
            PriorityAction::Rune(_) => {
                assert_eq!(ballot.cost(candidate.cost_ref), None);
            }
            PriorityAction::EndTurn => {
                assert_eq!(candidate.subject, None);
            }
            _ => unreachable!(),
        }
    }

    let enemy_hand = zones.owned(enemy, SeatZone::Hand).unwrap();
    let enemy_deck = zones.owned(enemy, SeatZone::Deck).unwrap();
    let from_hand = entry.world.members(enemy_hand).unwrap()[0];
    let from_deck = entry.world.members(enemy_deck).unwrap()[0];
    let last = entry.world.members(enemy_deck).unwrap().len() as u16;
    entry
        .world
        .move_entity(
            from_hand,
            Location {
                zone: enemy_deck,
                slot: last,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    entry
        .world
        .move_entity(
            from_deck,
            Location {
                zone: enemy_hand,
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let end = PriorityResponse {
        request: REQUEST,
        option: (expected.len() - 1) as u16,
    };
    assert_eq!(
        ballot.bind(
            &entry.world,
            turn.priority().window(),
            &entry.observers[me],
            player,
            end
        ),
        Err(BallotError::StaleProjection)
    );
    let PriorityBallotState::Choice(again) = rules
        .build(
            &DeploymentContext {
                world: &mut entry.world,
                pools: &mut pools,
                runes: &runes,
                board: &board,
            },
            &turn,
            REQUEST,
            |_, _| RouteRule::default(),
            &[],
        )
        .unwrap()
    else {
        panic!("opponent hidden permutation changes the window");
    };
    entry.observers[me]
        .rebuild(&entry.world, Some(again.projection()), |_, _, _, _| None)
        .unwrap();
    assert_eq!(entry.observers[me].observe_dto(pack.body).unwrap(), first);
    assert_eq!(again.trusted_actions(), ballot.trusted_actions());
    let before = first
        .candidates
        .unwrap()
        .into_iter()
        .flat_map(CandidateAction::to_le_bytes)
        .collect::<Vec<_>>();
    let after = entry.observers[me]
        .observe_view()
        .candidates
        .unwrap()
        .iter()
        .copied()
        .flat_map(CandidateAction::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(after, before);
}

fn without_unimplemented<'a>(
    pack: &PackView<'_>,
    world: &WorldState,
    actor: SeatId,
    zones: crate::setup::Zones,
    expected: &[&'a str],
    cohort: &[(u16, &str)],
) -> Vec<&'a str> {
    let unsupported = cohort
        .iter()
        .filter_map(|&(id, slug)| {
            let entity = tcg_core::EntityId(id - 1);
            let hand = zones.owned(actor, SeatZone::Hand).unwrap();
            assert_eq!(world.locate(entity).unwrap().zone, hand);
            let reference = world.bind_entity(entity).unwrap();
            let name = key(pack, world, reference);
            assert_eq!(name, format!("{id}/{slug}"));
            let definition = world.resolve_entity(reference).unwrap().definition;
            let span = &pack.body.cards[definition.0 as usize].slots;
            let start = span.start.to_native() as usize;
            let end = start + span.len.to_native() as usize;
            let slots = &pack.body.bytecode.slots[start..end];
            let unavailable = slots
                .iter()
                .any(|slot| matches!(slot.status, ArchivedSlotStatus::Unimplemented));
            match pack.header.content_sha256 {
                ARCHIVE_446 => assert!(unavailable, "{name}"),
                ARCHIVE_458 => {
                    assert!(!unavailable, "{name}");
                    assert!(
                        slots
                            .iter()
                            .any(|slot| matches!(slot.status, ArchivedSlotStatus::Executable)),
                        "{name}"
                    );
                }
                _ => (),
            }
            let prefix = format!("unit/{name}/");
            assert_eq!(
                expected
                    .iter()
                    .filter(|row| row.starts_with(&prefix))
                    .count(),
                1
            );
            unavailable.then_some(prefix)
        })
        .collect::<Vec<_>>();
    expected
        .iter()
        .copied()
        .filter(|row| !unsupported.iter().any(|prefix| row.starts_with(prefix)))
        .collect()
}

#[test]
#[ignore = "requires the real V136 Constructed archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_priority_ballot_matches_seed_1_and_hides_opponent_permutations() {
    let pack = pack();
    act(&pack, &tape(SEED1), Some(A), [&[3, 0], &[2]], MAIN1, &[]);
}

#[test]
#[ignore = "requires the real V136 Constructed archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_priority_ballot_matches_seed_2_signed_declaration_coverage() {
    let pack = pack();
    act(
        &pack,
        &tape(SEED2),
        None,
        [&[3, 1], &[]],
        MAIN2,
        SEED2_COHORT,
    );
}

#[test]
#[ignore = "requires the real V136 Constructed archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_priority_ballot_wait_pass_movement_and_deferred_round_trip() {
    let pack = pack();
    let tape = tape(SEED1);
    let mut entry = open(&pack, &tape, Some(A), [&[3, 0], &[2]]);
    let zones = entry.zones;
    let deployments = Deployments::from_pack(pack.body, zones).unwrap();
    let movement = Movement::from_archive(pack.body, zones).unwrap();
    let runes = RuneRules::read(&pack, zones).unwrap();
    let mut pools = ResourcePools::default();
    let mut turn = TurnFlow::<()>::from_opening(pack.body, &entry).unwrap();
    let model = BoardModel::from_archive(pack.body).unwrap();
    let facts = BoardFacts::default();
    let fields = zones.fields.map(|site| BattlefieldControl {
        site,
        controller: None,
    });
    let history = turn.history().clone();
    let board = TestBoard {
        board: &model,
        history: &history,
        facts: &facts,
        fields: &fields,
    };
    let rules = PriorityChoices {
        deployments: &deployments,
        movement: &movement,
        fields: &fields,
    };
    let destination = zones.fields[0];
    let source = entry
        .world
        .members(zones.owned(A, SeatZone::Hand).unwrap())
        .unwrap()[0];
    entry
        .world
        .move_entity(
            source,
            Location {
                zone: zones.owned(A, SeatZone::Base).unwrap(),
                slot: 0,
            },
            IncarnationChange::Advance,
        )
        .unwrap();
    let legend_zone = zones.owned(A, SeatZone::Legend).unwrap();
    let legend = entry
        .world
        .bind_entity(entry.world.members(legend_zone).unwrap()[0])
        .unwrap();
    let definition = entry.world.resolve_entity(legend).unwrap().definition;
    let slots = &pack.body.cards[definition.0 as usize].slots;
    let start = slots.start.to_native();
    let activation = (start..start + slots.len.to_native())
        .find_map(|index| {
            read_activation_spec(pack.body, definition, index)
                .ok()
                .flatten()
        })
        .unwrap();
    let oracle_view = model.view(
        &entry.world,
        BoardServices {
            history: &history,
            facts: &facts,
            resources: None,
        },
    );
    let eval = EvalContext {
        program: activation.program(),
        pack: pack.body,
        host: &oracle_view,
        registers: &Bindings::default(),
        inputs: &Bindings::default(),
        targets: &TargetBindings::default(),
        actor: A,
        source: legend,
    };
    assert!(eval.bool(activation.condition.unwrap().index).unwrap());
    let PaymentRef::Resource {
        resource, amount, ..
    } = activation.cost.stages[0].payments[0]
    else {
        panic!("Bashful Bloom must have its printed activation price");
    };
    assert_eq!(
        (resource.name, eval.int(amount.index).unwrap()),
        ("energy", 4)
    );
    pools.set(A, runes.energy(), 4).unwrap();
    let supplied = DeferredAction {
        rule: DeferredRule::Activation,
        source: Some(legend),
        target: None,
        destination: None,
        ticket: activation.slot_index,
    };

    let context = DeploymentContext {
        world: &mut entry.world,
        pools: &mut pools,
        runes: &runes,
        board: &board,
    };
    let PriorityBallotState::Choice(main) = rules
        .build(
            &context,
            &turn,
            REQUEST,
            |_, _| RouteRule::default(),
            &[supplied],
        )
        .unwrap()
    else {
        panic!("Main must expose movement and end turn");
    };
    assert!(
        main.trusted_actions()
            .contains(&PriorityAction::Move(MoveCommand {
                actor: A,
                destination
            }))
    );
    assert_eq!(
        main.trusted_actions().last(),
        Some(&PriorityAction::EndTurn)
    );
    let request = NonZeroU32::new(5).unwrap();
    let option = main
        .trusted_actions()
        .iter()
        .position(|action| *action == PriorityAction::Unsupported(supplied))
        .unwrap();

    let mut cache = ObservationCache::new(A);
    cache
        .rebuild(context.world, Some(main.projection()), |_, _, _, _| None)
        .unwrap();
    let projected = cache.observe_view().candidates.unwrap()[option];
    assert_eq!(
        (projected.kind, projected.aux, projected.flags),
        (
            PriorityActionKind::Deferred as u16,
            NO_ZONE,
            DeferredRule::Activation as u16
        )
    );
    assert_eq!(
        cache.resolve_handle(context.world, projected.subject.unwrap()),
        Some(legend)
    );
    let reply = PriorityResponse {
        request: REQUEST,
        option: option as u16,
    };
    let bound = main
        .bind(context.world, turn.priority().window(), &cache, A, reply)
        .unwrap();
    assert_eq!(bound, PriorityAction::Unsupported(supplied));
    assert_eq!(bound.rule_gap(), Some(DeferredRule::Activation));
    assert_eq!(
        main.bind(
            context.world,
            turn.priority().window(),
            &cache,
            A,
            PriorityResponse { request, ..reply }
        ),
        Err(BallotError::StaleRequest)
    );
    assert_eq!(
        main.bind(
            context.world,
            turn.priority().window(),
            &cache,
            A,
            PriorityResponse {
                option: u16::MAX,
                ..reply
            }
        ),
        Err(BallotError::InvalidOption)
    );

    turn.priority_mut()
        .open_showdown(destination, A, false)
        .unwrap();
    let PriorityBallotState::Choice(showdown) = rules
        .build(&context, &turn, request, |_, _| RouteRule::default(), &[])
        .unwrap()
    else {
        panic!("Showdown Focus must expose pass");
    };
    assert!(
        showdown
            .trusted_actions()
            .iter()
            .all(|action| matches!(action, PriorityAction::Rune(_) | PriorityAction::Pass))
    );
    assert_eq!(
        showdown.trusted_actions().last(),
        Some(&PriorityAction::Pass)
    );
    turn.priority_mut().pass(A).unwrap();
    turn.priority_mut().pass(B).unwrap();
    assert_eq!(turn.priority().window(), Window::FinishShowdown);
    assert!(matches!(
        rules
            .build(&context, &turn, request, |_, _| RouteRule::default(), &[])
            .unwrap(),
        PriorityBallotState::Wait(Window::FinishShowdown)
    ));
}

#[test]
#[ignore = "requires the signed 491 archive and V136 tournament first-decision oracle"]
fn seed_340_scoped_fire_quote_keeps_the_gear_in_hand_until_payment() {
    use crate::{
        deployment::{AnnouncedDeployment, DeploymentResourceOption},
        legend_resources::{LegendResourceAction, SpendingScope},
    };

    use std::io::{BufRead, BufReader};

    let pack = pack();
    let oracle_path = std::env::var_os("TCG_RIFTBOUND_OPENING_ORACLE")
        .expect("set TCG_RIFTBOUND_OPENING_ORACLE to the V136 tournament JSONL");
    let row: serde_json::Value = BufReader::new(fs::File::open(oracle_path).unwrap())
        .lines()
        .map(|line| serde_json::from_str(&line.unwrap()).unwrap())
        .find(|row: &serde_json::Value| row["seed"] == 340)
        .expect("legacy tournament seed 340");
    assert_eq!(
        row["decks"],
        serde_json::json!(["budapest-13", "budapest-ornn"])
    );
    let [a, b]: [DeckSpec; 2] = [
        include_str!(
            "../../../../../tcg_database/games/riftbound/decks/tournament/budapest-13.json"
        ),
        include_str!(
            "../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ),
    ]
    .map(|source| {
        serde_json::from_value(
            serde_json::from_str::<serde_json::Value>(source).unwrap()["deck"].clone(),
        )
        .unwrap()
    });
    let draws = row["random"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pick| {
            let upper = u128::from(pick[0].as_u64().unwrap());
            let number = u128::from(pick[1].as_u64().unwrap());
            ((((2 * number) + 1) << 63) / upper) as u64
        })
        .collect::<Vec<_>>();
    let mut opening = Opening::new(&pack, [&a, &b], None, ScriptedRng::new(&draws)).unwrap();
    for step in row["mulligans"].as_array().unwrap() {
        let OpeningProgress::Mulligan { actor, request_id } = opening.advance() else {
            panic!("expected mulligan")
        };
        let view = opening.observe(actor).unwrap();
        let handles = step["answer"]
            .as_array()
            .unwrap()
            .iter()
            .map(|index| {
                view.candidates().unwrap()[index.as_u64().unwrap() as usize]
                    .subject
                    .unwrap()
            })
            .collect::<Vec<_>>();
        opening
            .submit_mulligan(actor, request_id, &handles)
            .unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    let mut entry = opening.into_first_main().unwrap();
    assert_eq!(entry.first, B);
    let zones = entry.zones;
    let rune_zone = zones.owned(B, SeatZone::Runes).unwrap();
    assert_eq!(
        entry
            .world
            .members(rune_zone)
            .unwrap()
            .iter()
            .map(|id| id.0 + 1)
            .collect::<Vec<_>>(),
        [107, 109]
    );
    let runes = RuneRules::read(&pack, zones).unwrap();
    let deployments = Deployments::from_pack(pack.body, zones).unwrap();
    let movement = Movement::from_archive(pack.body, zones).unwrap();
    let fields = zones.fields.map(|site| BattlefieldControl {
        site,
        controller: None,
    });
    let model = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let facts = BoardFacts::default();
    let board = TestBoard {
        board: &model,
        history: &history,
        facts: &facts,
        fields: &fields,
    };
    let choices = PriorityChoices {
        deployments: &deployments,
        movement: &movement,
        fields: &fields,
    };
    let mut flow = TurnFlow::<AnnouncedDeployment>::from_opening(pack.body, &entry).unwrap();
    let mut pools = ResourcePools::default();
    let mut payment = DeploymentContext {
        world: &mut entry.world,
        pools: &mut pools,
        runes: &runes,
        board: &board,
    };
    let PriorityBallotState::Choice(ballot) = choices
        .build(&payment, &flow, REQUEST, |_, _| RouteRule::default(), &[])
        .unwrap()
    else {
        panic!("expected first Main priority ballot")
    };
    let projected = ballot
        .trusted_actions()
        .iter()
        .map(|action| match action {
            PriorityAction::Rune(rune) => {
                let name = match rune.kind {
                    RuneActionKind::Exhaust => "tap_rune",
                    RuneActionKind::Recycle => "recycle_rune",
                };
                (name, Some(rune.source.entity.0 + 1))
            }
            PriorityAction::Deploy(option) if option.kind == DeploymentKind::Gear => {
                ("play_gear", Some(option.choice.source.entity.0 + 1))
            }
            PriorityAction::LegendResource(option) => {
                ("activate_resource", Some(option.source.entity.0 + 1))
            }
            PriorityAction::EndTurn => ("end_turn", None),
            unexpected => panic!("unexpected seed 340 action {unexpected:?}"),
        })
        .collect::<Vec<_>>();
    let legacy = row["first_decision"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|choice| {
            let value = &choice["value"];
            let id = value
                .get("card")
                .or_else(|| value.get("rune"))
                .and_then(serde_json::Value::as_u64)
                .map(|id| id as u16);
            // Brutalizer and Guardian Angel still have uncovered source slots.
            if matches!(id, Some(81 | 84)) {
                return None;
            }
            Some((choice["public"]["action"].as_str().unwrap(), id))
        })
        .collect::<Vec<_>>();
    assert_eq!(projected, legacy);
    for observer in &mut entry.observers {
        observer
            .rebuild(payment.world, Some(ballot.projection()), |_, _, _, _| None)
            .unwrap();
    }
    assert!(entry.observers[0].observe_view().candidates.is_none());
    let observer = &entry.observers[1];
    let poro_index = projected
        .iter()
        .position(|&row| row == ("play_gear", Some(87)))
        .unwrap();
    let scope_index = projected
        .iter()
        .position(|&row| row == ("activate_resource", Some(57)))
        .unwrap();
    let choice = |index| {
        ballot
            .bind(
                payment.world,
                flow.priority().window(),
                observer,
                B,
                PriorityResponse {
                    request: REQUEST,
                    option: index as u16,
                },
            )
            .unwrap()
    };
    let PriorityAction::Deploy(poro) = choice(poro_index) else {
        panic!("expected Poro Snax")
    };
    assert_eq!((poro.energy, poro.power), (1, 1));
    let PriorityAction::LegendResource(fire) = choice(scope_index) else {
        panic!("expected Fire")
    };
    assert_eq!(
        fire,
        LegendResourceAction {
            source: fire.source,
            scope: SpendingScope::Gear,
            credit: crate::legend_resources::ActivationCredit::Fixed(1),
            banish: None,
        }
    );
    let candidate = observer.observe_view().candidates.unwrap()[scope_index];
    assert_eq!(
        candidate.kind,
        crate::legend_resources::LEGEND_RESOURCE_ACTION
    );
    assert_eq!(candidate.aux, SpendingScope::Gear as u16);
    assert_eq!(
        observer.resolve_handle(payment.world, candidate.subject.unwrap()),
        Some(fire.source)
    );

    let pending = deployments
        .resource_payment(&payment, flow.priority(), poro.choice)
        .unwrap()
        .unwrap();
    assert_eq!(
        deployments
            .resource_payment_options(&payment, flow.priority(), &pending, B)
            .unwrap(),
        [DeploymentResourceOption::Activate(fire)]
    );
    assert!(
        deployments
            .resource_payment_options(&payment, flow.priority(), &pending, A)
            .unwrap()
            .is_empty()
    );
    assert!(matches!(
        deployments.continue_resource_payment(&payment, flow.priority(), &pending, B),
        Err(crate::deployment::DeploymentError::Unaffordable)
    ));
    let power = deployments
        .legend_resources()
        .resource_id(SpendingScope::Gear)
        .unwrap();
    let orientation = |world: &WorldState| world.resolve_entity(fire.source).unwrap().orientation;
    assert_eq!(orientation(payment.world), crate::setup::READY);
    assert_eq!(payment.pools.amount(B, power), Some(0));
    assert_eq!(
        payment
            .world
            .locate(poro.choice.source.entity)
            .unwrap()
            .zone,
        zones.owned(B, SeatZone::Hand).unwrap()
    );

    deployments
        .legend_resources()
        .commit(
            payment.world,
            payment.pools,
            flow.priority_mut(),
            B,
            fire,
            &board,
        )
        .unwrap();
    assert_eq!(flow.priority().window(), Window::Main(B));
    assert!(flow.priority().chain().is_empty());
    assert_eq!(orientation(payment.world), crate::turn::EXHAUSTED);
    assert_eq!(payment.pools.amount(B, power), Some(1));
    assert_eq!(
        deployments
            .resource_payment_options(&payment, flow.priority(), &pending, B)
            .unwrap(),
        [DeploymentResourceOption::Continue]
    );
    let choice = deployments
        .continue_resource_payment(&payment, flow.priority(), &pending, B)
        .unwrap();
    let receipt = deployments
        .quote(&mut payment, flow.priority(), choice)
        .unwrap();
    assert_eq!(receipt.spent_amount(B, power), 1);
    assert_eq!(payment.pools.amount(B, power), Some(1));
    let chain = deployments
        .announce(&mut payment, flow.priority_mut(), choice)
        .unwrap();
    assert_eq!(payment.pools.amount(B, power), Some(0));
    assert_eq!(
        payment
            .world
            .members(rune_zone)
            .unwrap()
            .iter()
            .map(|id| id.0 + 1)
            .collect::<Vec<_>>(),
        [107, 109]
    );
    assert!(matches!(
        deployments.continue_resource_payment(&payment, flow.priority(), &pending, B),
        Err(crate::deployment::DeploymentError::InvalidResourcePayment)
    ));
    let priority = flow.priority_mut();
    priority.begin_resolution(chain).unwrap();
    let item = &priority.chain()[0].payload;
    assert_eq!(item.paid.receipt, receipt);
    let entered = deployments
        .finish_entry(&mut payment, priority, chain, item)
        .unwrap();
    assert_eq!(
        (entered.object.entity.0 + 1, entered.destination),
        (87, zones.owned(B, SeatZone::Base).unwrap())
    );
}
