use std::{collections::BTreeMap, fs, num::NonZeroU32};

use tcg_core::{EntityId, EntityState, random::Xoshiro256PlusPlus};
use tcg_pack::{
    DeckEntry, DeckMeta, DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use super::*;
use crate::{
    combat::{Allocation, CombatCatalog},
    points::ScorePolicy,
    setup::{DuelEntry, Opening, READY},
    turn::{EXHAUSTED, TurnFlow},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archive() -> PackBytes {
    let path = std::env::var_os("TCG_RIFTBOUND_V136_PACK")
        .expect("set TCG_RIFTBOUND_V136_PACK to the actual Constructed candidate");
    let data = fs::read(path).unwrap();
    let mut bytes = PackBytes::with_capacity(data.len());
    bytes.extend_from_slice(&data);
    bytes
}

fn opening(pack: &PackView<'_>) -> DuelEntry<Xoshiro256PlusPlus> {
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
    let deck = DeckSpec {
        game_id: "riftbound".into(),
        name: "V136 Bashful Bloom".into(),
        target_format: Some("standard".into()),
        metadata: DeckMeta::default(),
        sections: [
            ("legend", vec![entry("bashful-bloom", 1)]),
            ("chosen_champion", vec![entry("lillia-fae-fawn", 1)]),
            ("main", main.map(|name| entry(name, 3)).to_vec()),
            ("runes", vec![entry("mind-rune", 6), entry("calm-rune", 6)]),
            (
                "battlefields",
                [
                    "black-flame-altar",
                    "void-gate",
                    "heisho-shell-of-the-world",
                ]
                .map(|name| entry(name, 1))
                .to_vec(),
            ),
        ]
        .into_iter()
        .map(|(section, cards)| (section.into(), cards))
        .collect(),
    };
    let mut opening = Opening::new(
        pack,
        [&deck, &deck],
        Some(A),
        Xoshiro256PlusPlus::from_seed(17),
    )
    .unwrap();
    for seat in [A, B] {
        let request = opening.observe(seat).unwrap().request_id.unwrap();
        opening.submit_mulligan(seat, request, &[]).unwrap();
    }
    opening.finish_empty_beginning().unwrap();
    opening.into_first_main().unwrap()
}

fn definition(pack: &ArchivedGamePack, slug: &str) -> CardDefId {
    let id = format!("riftbound:{slug}");
    CardDefId(
        pack.cards
            .iter()
            .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == id)
            .unwrap() as u32,
    )
}

fn place(
    world: &mut WorldState,
    pack: &ArchivedGamePack,
    site: ZoneId,
    slug: &str,
    owner: SeatId,
    controller: SeatId,
) -> EntityRef {
    let slot = world.members(site).unwrap().len() as u16;
    let id = world
        .add_entity(
            EntityState {
                definition: definition(pack, slug),
                owner,
                controller,
                orientation: if controller == A { EXHAUSTED } else { READY },
                ..EntityState::default()
            },
            Location { zone: site, slot },
        )
        .unwrap();
    world.bind_entity(id).unwrap()
}

type FixtureUnit<'a> = (u16, &'a str, SeatId, u32, u32);

#[derive(Default)]
struct Oracle<'a> {
    name: &'a str,
    roster: Vec<FixtureUnit<'a>>,
    marks: Vec<(u16, u32)>,
    deaths: Vec<u16>,
    destinations: BTreeMap<u16, &'a str>,
    field: Vec<u16>,
    winner: Option<SeatId>,
    controller: Option<SeatId>,
    score: [u32; 2],
}

fn seat(name: &str) -> Option<SeatId> {
    match name {
        "A" => Some(A),
        "B" => Some(B),
        "-" => None,
        _ => panic!("unknown fixture seat: {name}"),
    }
}

fn parse_oracle() -> Vec<Oracle<'static>> {
    let mut cases = Vec::new();
    for line in include_str!("v136.txt")
        .lines()
        .filter(|line| !line.starts_with('#'))
    {
        let parts = line.split('|').collect::<Vec<_>>();
        if let ["case", name] = parts.as_slice() {
            cases.push(Oracle {
                name,
                ..Oracle::default()
            });
            continue;
        }
        let active = cases.last_mut().unwrap();
        match parts.as_slice() {
            ["unit", label, slug, owner, might, damage] => active.roster.push((
                label.parse().unwrap(),
                slug,
                seat(owner).unwrap(),
                might.parse().unwrap(),
                damage.parse().unwrap(),
            )),
            ["damage", label, amount] => active
                .marks
                .push((label.parse().unwrap(), amount.parse().unwrap())),
            ["death", label] => active.deaths.push(label.parse().unwrap()),
            ["out", label, destination] => {
                active
                    .destinations
                    .insert(label.parse().unwrap(), destination);
            }
            ["field", list] => {
                active.field = list
                    .split(',')
                    .filter(|item| !item.is_empty())
                    .map(|item| item.parse().unwrap())
                    .collect()
            }
            ["result", winner, controller, a, b] => {
                active.winner = seat(winner);
                active.controller = seat(controller);
                active.score = [a.parse().unwrap(), b.parse().unwrap()];
            }
            _ => panic!("invalid oracle line: {line}"),
        }
    }
    cases
}

fn destination(zones: Zones, label: &str) -> ZoneId {
    if label == "battlefield.1" {
        return zones.fields[0];
    }
    let (owner, section) = label.split_once('.').unwrap();
    let zone = match section {
        "base" => SeatZone::Base,
        "trash" => SeatZone::Trash,
        _ => panic!("unknown destination {label}"),
    };
    zones.owned(seat(owner).unwrap(), zone).unwrap()
}

fn members(world: &WorldState, site: ZoneId) -> Vec<EntityId> {
    world.members(site).unwrap().to_vec()
}

#[test]
#[ignore = "requires the actual V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn v136_all_frozen_assignments_apply_with_exact_deaths_recall_and_score() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let model = BoardModel::from_archive(pack.body).unwrap();
    let damage = pack_symbol(pack.body, "counter", "damage").unwrap();
    for case in parse_oracle() {
        let mut entry = opening(&pack);
        let zones = entry.zones;
        let site = zones.fields[0];
        let mut flow = TurnFlow::<()>::from_opening(pack.body, &entry).unwrap();
        let history = flow.history().clone();
        let mut facts = BoardFacts::default();
        let mut by_label = BTreeMap::new();
        let mut roster = Vec::new();
        for &(label, slug, seat, might, marked) in &case.roster {
            let unit = place(&mut entry.world, pack.body, site, slug, seat, seat);
            by_label.insert(label, unit);
            facts.set_counter(unit, damage, marked as i32);
            roster.push(CombatUnit {
                unit,
                controller: seat,
                might,
                marked,
                tank: false,
                backline: false,
                contributes: true,
            });
        }
        // For the legacy cases the attacker always begins under B's control.
        let old = BattlefieldControl {
            site,
            controller: Some(B),
        };
        let outcome = CombatOutcome {
            damage: case
                .marks
                .iter()
                .map(|&(label, amount)| Allocation {
                    target: by_label[&label],
                    amount,
                })
                .collect(),
            defeated: case.deaths.iter().map(|label| by_label[label]).collect(),
            recalled: case
                .destinations
                .iter()
                .filter(|(_, zone)| zone.ends_with(".base"))
                .map(|(label, _)| by_label[label])
                .collect(),
            winner: case.winner,
            controller: case.controller,
            conquer: case
                .controller
                .filter(|_| case.score[0] > 0 || case.score[1] > 0),
        };
        let showdown = ShowdownStart {
            battlefield: site,
            attacker: A,
            previous_controller: old.controller,
            combat: true,
        };
        let input = CombatInput {
            showdown,
            roster: &roster,
            outcome: &outcome,
            rules: AssignmentRules::default(),
        };
        let application = CombatApplication::from_archive(pack.body, zones).unwrap();
        let unrelated_base = zones.owned(B, SeatZone::Base).unwrap();
        let side_unit = place(
            &mut entry.world,
            pack.body,
            unrelated_base,
            "veteran-poro",
            B,
            B,
        );
        facts.set_counter(side_unit, damage, 1);
        let before_facts = facts.clone();
        let field_before = members(&entry.world, site);
        let mut state = CombatState {
            world: &mut entry.world,
            facts: &mut facts,
            model: &model,
            history: &history,
            pools: None,
        };
        let trial = application
            .preview(&mut state, input, &OrdinaryCombat)
            .unwrap();
        assert_eq!(*state.facts, before_facts, "{}", case.name);
        assert_eq!(members(state.world, site), field_before, "{}", case.name);
        let applied = application
            .apply(&mut state, input, &OrdinaryCombat)
            .unwrap();
        assert_eq!(trial, applied, "{}", case.name);
        assert_eq!(
            members(state.world, site),
            case.field
                .iter()
                .map(|label| by_label[label].entity)
                .collect::<Vec<_>>(),
            "{}",
            case.name
        );
        for (label, zone) in &case.destinations {
            assert_eq!(
                state.world.locate(by_label[label].entity).unwrap().zone,
                destination(zones, zone),
                "{}",
                case.name
            );
        }
        let ordered_hits = applied
            .damage
            .iter()
            .map(|hit| (hit.before.lki.entity, hit.placed))
            .collect::<Vec<_>>();
        assert_eq!(
            ordered_hits,
            outcome
                .damage
                .iter()
                .map(|hit| (hit.target, hit.amount))
                .collect::<Vec<_>>(),
            "{}",
            case.name
        );
        assert_eq!(
            applied
                .deaths
                .iter()
                .map(|death| death.before.lki.entity)
                .collect::<Vec<_>>(),
            outcome.defeated,
            "{}",
            case.name
        );
        for event in applied.death_events() {
            let before = event.payload.before;
            let original_slot = field_before
                .iter()
                .position(|&id| id == before.lki.entity.entity)
                .unwrap();
            assert_eq!(
                before.lki.location,
                Location {
                    zone: site,
                    slot: original_slot as u16
                }
            );
            let profile = roster[original_slot];
            let expected = profile.marked
                + outcome
                    .damage
                    .iter()
                    .find(|damage| damage.target == profile.unit)
                    .map_or(0, |damage| damage.amount);
            assert_eq!(before.marked, expected);
            assert_eq!(event.lki.first(), Some(&before.lki));
            assert_eq!(event.lki.len(), roster.len());
            for peer in &event.lki {
                assert_eq!(peer.location.zone, site);
                assert_eq!(
                    field_before[usize::from(peer.location.slot)],
                    peer.entity.entity
                );
            }
            assert!(before.lki.derived.is_some());
            assert!(state.world.resolve_entity(before.lki.entity).is_none());
        }
        for recall in &applied.recalls {
            assert_eq!(recall.before.lki.entity, recall.object);
            assert_eq!(
                state
                    .world
                    .resolve_entity(recall.object)
                    .unwrap()
                    .orientation,
                EXHAUSTED
            );
        }
        assert_eq!(state.view().counter(side_unit, damage), Some(0));
        let victory = application.victory(&state, &applied).unwrap().unwrap();
        assert_eq!(victory.winner, case.winner);
        assert_eq!(victory.recalled, outcome.recalled.len());
        let change = application.control_change(&state, old).unwrap();
        assert_eq!(change.next.controller, case.controller);
        if let Some(score) = change.conquer {
            flow.score_site(
                score,
                change.next.controller,
                ScorePolicy {
                    threshold: NonZeroU32::new(8).unwrap(),
                    battlefield_prevented: false,
                    point_gain_prevented: false,
                    replace_point_with_draw: None,
                },
            )
            .unwrap();
        }
        assert_eq!(
            [
                flow.scores().points(A).unwrap(),
                flow.scores().points(B).unwrap()
            ],
            case.score,
            "{}",
            case.name
        );
        if case.name == "reciprocal" {
            // A Combat Win observer can move the winning Unit before control
            // is established. Re-adjudicate the live field at that boundary.
            let winner = by_label[&4];
            let base = zones.owned(A, SeatZone::Base).unwrap();
            move_to(state.world, winner, base, IncarnationChange::Preserve).unwrap();
            let changed = application.control_change(&state, old).unwrap();
            assert_eq!(victory.winner, Some(A));
            assert_eq!(changed.next.controller, None);
            assert_eq!(changed.conquer, None);
        }
    }
}

struct PauseAfterMarks {
    witness: EntityRef,
    damage: u32,
}

struct PreventOne(EntityRef);

impl CombatPolicy for PreventOne {
    fn placed_damage(&self, _: &BoardView<'_, '_>, hit: &CombatHit) -> Option<u32> {
        Some(if hit.before.lki.entity == self.0 {
            0
        } else {
            hit.assigned
        })
    }
}

impl CombatPolicy for PauseAfterMarks {
    fn is_defeated(&self, board: &BoardView<'_, '_>, _: &DefeatCandidate) -> Option<bool> {
        assert_eq!(board.counter(self.witness, self.damage), Some(4));
        None
    }
}

#[test]
#[ignore = "requires the actual V136 archive at TCG_RIFTBOUND_V136_PACK"]
fn actual_token_and_captured_unit_deaths_plus_deferred_rollback() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut entry = opening(&pack);
    let zones = entry.zones;
    let site = zones.fields[0];
    let model = BoardModel::from_archive(pack.body).unwrap();
    let history = TurnHistory::from_pack(pack.body, 2).unwrap();
    let mut facts = BoardFacts::default();
    let application = CombatApplication::from_archive(pack.body, zones).unwrap();
    let scout = place(&mut entry.world, pack.body, site, "soaring-scout", A, B);
    let sprite = place(&mut entry.world, pack.body, site, "sprite", A, A);
    let catalog = CombatCatalog::from_archive(pack.body).unwrap();
    let roster = [(scout, B), (sprite, A)].map(|(unit, controller)| {
        let definition = entry.world.resolve_entity(unit).unwrap().definition;
        catalog
            .read(definition)
            .unwrap()
            .unit(unit, controller, A, 0)
            .unwrap()
    });
    let outcome = CombatOutcome {
        damage: vec![
            Allocation {
                target: scout,
                amount: roster[0].might.max(1),
            },
            Allocation {
                target: sprite,
                amount: 4,
            },
        ],
        defeated: vec![scout, sprite],
        recalled: Vec::new(),
        winner: None,
        controller: None,
        conquer: None,
    };
    let input = CombatInput {
        showdown: ShowdownStart {
            battlefield: site,
            attacker: A,
            previous_controller: Some(B),
            combat: true,
        },
        roster: &roster,
        outcome: &outcome,
        rules: AssignmentRules::default(),
    };
    let mut state = CombatState {
        world: &mut entry.world,
        facts: &mut facts,
        model: &model,
        history: &history,
        pools: None,
    };
    let field_before = members(state.world, site);
    assert!(
        matches!(application.apply(&mut state,input,&PauseAfterMarks{witness:sprite,damage:application.damage}),Err(CombatApplyError::NeedsHost{stage:CombatRuleStage::Defeat,unit}) if unit==scout)
    );
    assert_eq!(members(state.world, site), field_before);
    assert_eq!(state.view().counter(scout, application.damage), Some(0));
    assert_eq!(state.view().counter(sprite, application.damage), Some(0));
    let prevented = application
        .preview(&mut state, input, &PreventOne(scout))
        .unwrap();
    assert_eq!(prevented.damage.len(), 1);
    assert_eq!(prevented.deaths.len(), 1);
    assert_eq!(prevented.deaths[0].before.lki.entity, sprite);
    assert_eq!(members(state.world, site), field_before);
    let outer = state.world.begin().unwrap();
    assert!(matches!(
        application.apply(&mut state, input, &OrdinaryCombat),
        Err(CombatApplyError::OpenSavepoint)
    ));
    let preview = application
        .preview(&mut state, input, &OrdinaryCombat)
        .unwrap();
    state.world.rollback(outer).unwrap();
    let applied = application
        .apply(&mut state, input, &OrdinaryCombat)
        .unwrap();
    assert_eq!(preview, applied);
    assert_eq!(applied.deaths[0].before.controller(), B);
    let corpse = applied.deaths[0].in_trash.unwrap();
    assert_eq!(
        state.world.locate(corpse.entity).unwrap().zone,
        zones.owned(A, SeatZone::Trash).unwrap()
    );
    assert!(applied.deaths[1].in_trash.is_none());
    assert!(state.world.entity(sprite.entity).is_none());
    let archived_trigger =
        &pack.body.cards[definition(pack.body, "soaring-scout").0 as usize].slots;
    let captured = (archived_trigger.start.to_native()
        ..archived_trigger.start.to_native() + archived_trigger.len.to_native())
        .filter_map(|index| {
            tcg_ir::trigger_spec::read_trigger_spec(
                pack.body,
                definition(pack.body, "soaring-scout"),
                index,
            )
            .ok()
            .flatten()
        })
        .find_map(|trigger| {
            trigger
                .capture_last_known(
                    scout,
                    &applied.death_events().next().unwrap(),
                    |zone| state.world.zone(zone).map(|z| u32::from(z.kind)),
                    |_, _| 0,
                )
                .unwrap()
        });
    assert_eq!(captured.unwrap().source, applied.deaths[0].before.lki);
}
