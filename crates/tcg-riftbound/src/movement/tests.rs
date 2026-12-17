//! Directed V136 public choices from published release 6fe85e10…ed9.

use std::{fs, sync::OnceLock};

use tcg_core::{
    CardDefId, EntityState, Location, SnapshotIdentity,
    observation::{Ballot, ObservationCache},
    play::PaymentFact,
    random::Xoshiro256PlusPlus,
};
use tcg_ir::{trigger_spec::read_trigger_spec, vm::VmValue};
use tcg_pack::{
    DeckEntry, DeckMeta, DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use crate::setup::{DuelEntry, Opening};

use super::*;
use Place::{Base, First, OtherBase, Second};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archive() -> PackView<'static> {
    static BYTES: OnceLock<PackBytes> = OnceLock::new();
    let view = read_pack(BYTES.get_or_init(|| {
        let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
            .expect("set the V136 Constructed archive path");
        let data = fs::read(path).expect("read signed V136 Constructed archive");
        let mut bytes = PackBytes::with_capacity(data.len());
        bytes.extend_from_slice(&data);
        bytes
    }))
    .unwrap();
    assert_eq!(view.header.game_id, "riftbound");
    assert_eq!(view.header.snapshot_id, SNAPSHOT);
    view
}

fn entry(view: &PackView<'_>) -> DuelEntry<Xoshiro256PlusPlus> {
    // The published Bashful Bloom deck used in the V136 opening goldens.
    let entry = |name, count| DeckEntry {
        card_id: format!("riftbound:{name}"),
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
    let deck = DeckSpec {
        game_id: "riftbound".into(),
        name: "V136 Bashful Bloom".into(),
        target_format: Some("standard".into()),
        sections: [
            ("legend", vec![entry("bashful-bloom", 1)]),
            ("chosen_champion", vec![entry("lillia-fae-fawn", 1)]),
            (
                "main",
                main.into_iter().map(|name| entry(name, 3)).collect(),
            ),
            ("runes", vec![entry("mind-rune", 6), entry("calm-rune", 6)]),
            (
                "battlefields",
                [
                    "black-flame-altar",
                    "void-gate",
                    "heisho-shell-of-the-world",
                ]
                .into_iter()
                .map(|name| entry(name, 1))
                .collect(),
            ),
        ]
        .into_iter()
        .map(|(key, cards)| (key.into(), cards))
        .collect(),
        metadata: DeckMeta::default(),
    };
    let mut opening = Opening::new(
        view,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for actor in [A, B] {
        let choice = opening.observe(actor).unwrap().request_id.unwrap();
        opening.submit_mulligan(actor, choice, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    opening.into_first_main().unwrap()
}

fn card(view: &PackView<'_>, key: &str) -> CardDefId {
    CardDefId(
        view.body
            .cards
            .iter()
            .position(|card| view.body.strings[card.card_id.to_native() as usize].as_str() == key)
            .unwrap() as u32,
    )
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Place {
    Base,
    OtherBase,
    First,
    Second,
}

impl Place {
    fn zone(self, zones: Zones) -> ZoneId {
        match self {
            Self::Base => zones.owned(A, SeatZone::Base).unwrap(),
            Self::OtherBase => zones.owned(B, SeatZone::Base).unwrap(),
            Self::First => zones.fields[0],
            Self::Second => zones.fields[1],
        }
    }
}

#[derive(Clone, Copy)]
enum Grant {
    Printed,
    Keyword,
    Rule,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Next {
    Main,
    Showdown { combat: bool },
    Trigger,
}

type PrintedUnit = (&'static str, SeatId, Place, u8, Grant, bool);

struct Golden {
    initial: [Option<SeatId>; 2],
    roster: &'static [PrintedUnit],
    destinations: &'static [Place],
    destination: Place,
    options: &'static [(usize, Place)],
    selected: &'static [u16],
    final_control: [Option<SeatId>; 2],
    members: [&'static [usize]; 3],
    next: Next,
}

const CONTESTED_GROUP: Golden = Golden {
    initial: [Some(B), Some(A)],
    roster: &[
        (
            "riftbound:stalwart-poro",
            A,
            Base,
            READY,
            Grant::Printed,
            false,
        ),
        (
            "riftbound:master-yi-honed",
            A,
            Second,
            READY,
            Grant::Printed,
            false,
        ),
        (
            "riftbound:laurent-bladekeeper",
            A,
            Base,
            EXHAUSTED,
            Grant::Printed,
            false,
        ),
        (
            "riftbound:garen-rugged",
            B,
            First,
            READY,
            Grant::Printed,
            false,
        ),
    ],
    destinations: &[Base, First, Second],
    destination: First,
    options: &[(0, Base), (1, Second)],
    selected: &[0, 1],
    final_control: [Some(B), None],
    members: [&[2], &[3, 0, 1], &[]],
    next: Next::Showdown { combat: true },
};

const GRANTED_AND_RESTRICTED: Golden = Golden {
    initial: [None, Some(A)],
    roster: &[
        (
            "riftbound:garen-rugged",
            A,
            Second,
            READY,
            Grant::Printed,
            false,
        ),
        (
            "riftbound:stalwart-poro",
            A,
            Second,
            READY,
            Grant::Keyword,
            false,
        ),
        (
            "riftbound:master-yi-honed",
            A,
            Second,
            READY,
            Grant::Printed,
            true,
        ),
        (
            "riftbound:stalwart-poro",
            A,
            Second,
            READY,
            Grant::Rule,
            false,
        ),
    ],
    destinations: &[Base, First],
    destination: First,
    options: &[(1, Second), (3, Second)],
    selected: &[0, 1],
    final_control: [None, Some(A)],
    members: [&[], &[1, 3], &[0, 2]],
    next: Next::Showdown { combat: false },
};

const CAPTURES_BEFORE_SHOWDOWN: Golden = Golden {
    initial: [None, None],
    roster: &[
        (
            "riftbound:irresistible-faefolk",
            A,
            Base,
            READY,
            Grant::Printed,
            false,
        ),
        (
            "riftbound:garen-rugged",
            B,
            OtherBase,
            READY,
            Grant::Printed,
            false,
        ),
    ],
    destinations: &[First, Second],
    destination: First,
    options: &[(0, Base)],
    selected: &[0],
    final_control: [None, None],
    members: [&[], &[0], &[]],
    next: Next::Trigger,
};

const RETURN_TO_BASE: Golden = Golden {
    initial: [None, Some(A)],
    roster: &[(
        "riftbound:garen-rugged",
        A,
        Second,
        READY,
        Grant::Printed,
        false,
    )],
    destinations: &[Base],
    destination: Base,
    options: &[(0, Second)],
    selected: &[0],
    final_control: [None, None],
    members: [&[0], &[], &[]],
    next: Next::Main,
};

fn put_roster(
    entry: &mut DuelEntry<Xoshiro256PlusPlus>,
    view: &PackView<'_>,
    movement: &Movement<'_>,
    golden: &Golden,
) -> Vec<EntityRef> {
    golden
        .roster
        .iter()
        .map(|&(key, seat, place, orientation, grant, _)| {
            let definition = card(view, key);
            let zone = place.zone(entry.zones);
            let mut state = EntityState {
                definition,
                owner: seat,
                controller: seat,
                orientation,
                ..EntityState::default()
            };
            if matches!(grant, Grant::Keyword) {
                state.keywords = state.keywords.with(movement.ganking, true).unwrap();
            }
            let slot = entry.world.members(zone).unwrap().len() as u16;
            let id = entry
                .world
                .add_entity(state, Location { zone, slot })
                .unwrap();
            entry.world.bind_entity(id).unwrap()
        })
        .collect()
}

fn run(case: &Golden) {
    let view = archive();
    let mut entry = entry(&view);
    let zones = entry.zones;
    let movement = Movement::from_archive(view.body, zones).unwrap();
    let entities = put_roster(&mut entry, &view, &movement, case);
    let mut turn = TurnFlow::<()>::from_opening(view.body, &entry).unwrap();
    let mut resources = ResourcePools::default();
    let mut fields = std::array::from_fn(|i| BattlefieldControl {
        site: zones.fields[i],
        controller: case.initial[i],
    });
    let rules = |_: &WorldState, route: MoveRoute| {
        let index = entities
            .iter()
            .position(|&id| id == route.candidate.unit)
            .unwrap();
        RouteRule {
            forbidden: case.roster[index].5,
            allow_between_fields: matches!(case.roster[index].4, Grant::Rule),
        }
    };
    let expected_destinations: Vec<_> = case
        .destinations
        .iter()
        .map(|place| place.zone(zones))
        .collect();
    assert_eq!(
        movement
            .destinations(&entry.world, &turn, &fields, A, rules)
            .unwrap(),
        expected_destinations
    );
    let command = MoveCommand {
        actor: A,
        destination: case.destination.zone(zones),
    };
    let mut request = movement
        .prepare(&entry.world, &turn, &fields, command, rules)
        .unwrap();
    let expected_options: Vec<_> = case
        .options
        .iter()
        .map(|&(id, origin)| MoveCandidate {
            unit: entities[id],
            origin: origin.zone(zones),
        })
        .collect();
    assert_eq!(request.candidates(), expected_options);
    assert_eq!(
        request.schema(),
        ChoiceSchema::Set {
            min: 1,
            max: expected_options.len() as u16
        }
    );
    assert!(matches!(
        movement.prepare(
            &entry.world,
            &turn,
            &fields,
            MoveCommand {
                actor: B,
                ..command
            },
            rules
        ),
        Err(MoveError::WrongWindow)
    ));

    let mut cache = ObservationCache::new(A);
    let actions = request.actions(17).collect::<Vec<_>>();
    cache
        .rebuild(
            &entry.world,
            Some(Ballot {
                active: A,
                schema: request.schema(),
                actions: &actions,
            }),
            |_, _, _, _| None,
        )
        .unwrap();
    let handles = cache
        .observe_view()
        .candidates
        .unwrap()
        .iter()
        .map(|option| option.subject.unwrap())
        .collect::<Vec<_>>();
    let mut state = MoveState {
        world: &mut entry.world,
        turn: &mut turn,
        resources: &mut resources,
        fields: &mut fields,
    };
    assert_eq!(
        movement.commit(&mut state, &mut request, &[0, 0], rules),
        Err(MoveError::InvalidSelection)
    );
    let late = expected_options[usize::from(*case.selected.last().unwrap())].unit;
    let late_restriction = |world: &WorldState, route: MoveRoute| {
        let mut rule = rules(world, route);
        rule.forbidden |= route.candidate.unit == late;
        rule
    };
    assert_eq!(
        movement.commit(&mut state, &mut request, case.selected, late_restriction),
        Err(MoveError::StaleCandidate(late))
    );
    assert_eq!(state.world.resolve_entity(late).unwrap().orientation, READY);
    let reversed: Vec<_> = case.selected.iter().rev().copied().collect();
    let receipt = match movement
        .commit(&mut state, &mut request, &reversed, rules)
        .unwrap()
    {
        MoveCommit::Applied(receipt) => receipt.clone(),
        _ => panic!("first answer must commit"),
    };
    assert_eq!(
        movement
            .commit(&mut state, &mut request, case.selected, rules)
            .unwrap(),
        MoveCommit::Replayed(&receipt)
    );
    if case.selected.len() > 1 {
        assert_eq!(
            movement.commit(&mut state, &mut request, &case.selected[..1], rules),
            Err(MoveError::AlreadyCommitted)
        );
    }
    assert_eq!(receipt.command, command);
    let moved = case
        .selected
        .iter()
        .map(|&choice| expected_options[usize::from(choice)])
        .collect::<Vec<_>>();
    assert_eq!(
        receipt.payment.stages,
        [vec![PaymentFact::Objects {
            action: EXHAUST_AND_PLACE,
            selected: moved.iter().map(|option| option.unit).collect(),
        }]]
    );
    assert_eq!(
        receipt
            .units
            .iter()
            .map(|entry| MoveCandidate {
                unit: entry.before.entity,
                origin: entry.before.location.zone
            })
            .collect::<Vec<_>>(),
        moved
    );
    let events = receipt.unit_events().collect::<Vec<_>>();
    assert_eq!(events.len(), moved.len());
    for (event, expected) in events.iter().zip(&moved) {
        assert_eq!(event.actor, Some(A));
        assert_eq!(event.payload.before.state.orientation, READY);
        assert_eq!(event.lki[0].location.zone, expected.origin);
        assert_eq!(event.lki[0].entity, expected.unit);
        assert_eq!(event.payload.destination, command.destination);
        assert_eq!(
            event.payload.origin_controller,
            zones
                .fields
                .iter()
                .position(|&zone| zone == expected.origin)
                .and_then(|i| case.initial[i])
        );
        assert_eq!(
            state
                .world
                .resolve_entity(expected.unit)
                .unwrap()
                .orientation,
            EXHAUSTED
        );
    }
    let expected_abandoned: Vec<_> = zones
        .fields
        .into_iter()
        .enumerate()
        .filter_map(|(index, site)| {
            (case.initial[index].is_some() && case.final_control[index].is_none()).then_some(
                BattlefieldControl {
                    site,
                    controller: case.initial[index],
                },
            )
        })
        .collect();
    assert_eq!(receipt.abandoned, expected_abandoned);
    assert_eq!(fields.map(|field| field.controller), case.final_control);
    for (place, expected) in [Base, First, Second].into_iter().zip(case.members) {
        let ids = expected
            .iter()
            .map(|&id| entities[id].entity)
            .collect::<Vec<_>>();
        assert_eq!(entry.world.members(place.zone(zones)).unwrap(), ids);
    }
    cache
        .rebuild(&entry.world, None, |_, _, _, _| None)
        .unwrap();
    for (index, candidate) in expected_options.iter().enumerate() {
        assert_eq!(
            cache.resolve_handle(&entry.world, handles[index]),
            Some(candidate.unit)
        );
    }

    let showdown = receipt.showdown(&movement, &entry.world, &fields);
    match case.next {
        Next::Main => assert!(showdown.is_none()),
        Next::Showdown { combat } => {
            let show = showdown.unwrap();
            assert_eq!(show.battlefield, command.destination);
            assert_eq!(show.attacker, A);
            assert_eq!(show.combat, combat);
            let controller = fields
                .iter()
                .find(|field| field.site == command.destination)
                .unwrap()
                .controller;
            assert_eq!(show.previous_controller, controller);
            turn.priority_mut()
                .open_showdown(show.battlefield, show.attacker, false)
                .unwrap();
            assert_eq!(turn.priority().window(), Window::ShowdownFocus(A));
        }
        Next::Trigger => {
            // Irresistible Faefolk receives the captured destination while the
            // move has committed and the host has not opened a Showdown.
            let source = entry.world.resolve_entity(entities[0]).unwrap();
            let archived = &view.body.cards[source.definition.0 as usize];
            let start = archived.slots.start.to_native();
            let end = start + archived.slots.len.to_native();
            let capture = (start..end).find_map(|index| {
                read_trigger_spec(view.body, source.definition, index)
                    .ok()
                    .flatten()
                    .and_then(|spec| {
                        spec.capture_event_destination(&events[0], |event| Some(event.destination))
                    })
            });
            assert_eq!(capture, Some(VmValue::Zone(command.destination)));
            assert_eq!(turn.priority().window(), Window::Main(A));
            assert!(showdown.is_some());

            // A response can remove the initiating Unit during that trigger.
            entry
                .world
                .move_entity(
                    entities[0].entity,
                    Location {
                        zone: Base.zone(zones),
                        slot: 0,
                    },
                    IncarnationChange::Preserve,
                )
                .unwrap();
            assert_eq!(receipt.showdown(&movement, &entry.world, &fields), None);
        }
    }
}

#[test]
#[ignore = "requires the signed V136 Constructed archive at TCG_RIFTBOUND_V136_PACK"]
fn original_v136_standard_move_windows_and_handoffs() {
    for case in [
        &CONTESTED_GROUP,
        &GRANTED_AND_RESTRICTED,
        &RETURN_TO_BASE,
        &CAPTURES_BEFORE_SHOWDOWN,
    ] {
        run(case);
    }
}

#[test]
#[ignore = "requires the signed V136 Constructed archive at TCG_RIFTBOUND_V136_PACK"]
fn original_v136_standard_move_rolls_back_exhaust_when_placement_fails() {
    let view = archive();
    let mut entry = entry(&view);
    let zones = entry.zones;
    let movement = Movement::from_archive(view.body, zones).unwrap();
    let pieces = put_roster(&mut entry, &view, &movement, &CONTESTED_GROUP);
    let copy = |world: &WorldState, unit| LkiSnapshot {
        entity: unit,
        state: *world.resolve_entity(unit).unwrap(),
        location: world.locate(unit.entity).unwrap(),
        derived: None,
    };
    let missing = (0..=u8::MAX)
        .map(ZoneId)
        .find(|&zone| entry.world.zone(zone).is_none())
        .unwrap();
    let units = [pieces[0], pieces[1]].map(|unit| UnitMove {
        before: copy(&entry.world, unit),
        origin_controller: None,
        destination: missing,
    });
    let mut pools = ResourcePools::default();
    let initial = pools.clone();
    let identity = SnapshotIdentity {
        pack_sha256: view.header.content_sha256,
        ir_abi_version: view.header.ir_abi_version,
        dialect_abi_version: view.header.dialect_abi_version,
    };
    let original = entry.world.snapshot(identity).unwrap();
    let command = MoveCommand {
        actor: A,
        destination: missing,
    };
    assert!(matches!(
        movement.pay_and_place(&mut entry.world, &mut pools, &PreparedMove {
            command,turn:1,candidates:Vec::new(),max:2,charge:None,committed:None,
        }, &units),
        Err(MoveError::Play(PlayError::State(tcg_core::WorldError::NoZone(zone)))) if zone == missing
    ));
    assert_eq!(pools, initial);
    assert_eq!(entry.world.snapshot(identity).unwrap(), original);
    for unit in &units {
        assert_eq!(copy(&entry.world, unit.before.entity), unit.before);
    }
}
