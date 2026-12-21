use std::fs;

use tcg_core::{EntityState, IncarnationChange, Location, random::Xoshiro256PlusPlus};
use tcg_ir::vm::{HostStep, Origin, OutcomeStatus, Progress, VmHost, VmIntent, VmOutcome};
use tcg_pack::{
    DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use super::*;
use crate::{
    board_view::{BoardModel, BoardServices, BoardView},
    combat_apply::move_to,
    history::TurnHistory,
    setup::Opening,
    triggers::{Announcement, CapturedTrigger, Triggers},
};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const WITNESS: &str = "riftbound:mournful-witness";
const SNAPSHOT: &str = "6fb29fefb7c5c3370b143f515fb5c676ca52ef8f023cd3a84f3587a9a6b15b5f";

fn archive() -> PackBytes {
    let file = std::env::var_os("TCG_RIFTBOUND_SHOWDOWN_MEMBERS_PACK")
        .expect("set TCG_RIFTBOUND_SHOWDOWN_MEMBERS_PACK to the real V136 candidate");
    let bytes = fs::read(file).unwrap();
    let mut archive = PackBytes::with_capacity(bytes.len());
    archive.extend_from_slice(&bytes);
    archive
}

struct Fixture<'p> {
    pack: &'p ArchivedGamePack,
    world: WorldState,
    zones: Zones,
    model: BoardModel<'p>,
    facts: BoardFacts,
    history: TurnHistory,
    rules: ShowdownMemberRules<'p>,
    triggers: Triggers<'p>,
    empowerment_events: Vec<EmpowerChange>,
}

impl<'p> Fixture<'p> {
    fn new(pack: &PackView<'p>) -> Self {
        let raw: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
        ))
        .unwrap();
        let deck: DeckSpec = serde_json::from_value(raw["deck"].clone()).unwrap();
        let mut opening = Opening::new(
            pack,
            [&deck, &deck],
            Some(A),
            Xoshiro256PlusPlus::from_seed(17),
        )
        .unwrap();
        for player in [A, B] {
            let id = opening.observe(player).unwrap().request_id.unwrap();
            opening.submit_mulligan(player, id, &[]).unwrap();
        }
        let opened = opening.into_beginning().unwrap();
        let mut world = WorldState::new(2).unwrap();
        for id in 0..opened.world.zone_count() {
            world
                .add_zone(opened.world.zone(ZoneId(id)).unwrap())
                .unwrap();
        }
        let zones = opened.zones;
        Self {
            pack: pack.body,
            world,
            zones,
            model: BoardModel::from_archive(pack.body).unwrap(),
            facts: BoardFacts::default(),
            history: TurnHistory::from_pack(pack.body, 2).unwrap(),
            rules: ShowdownMemberRules::from_archive(pack.body, zones).unwrap(),
            triggers: Triggers::from_archive(pack.body).unwrap(),
            empowerment_events: Vec::new(),
        }
    }

    fn view(&self) -> BoardView<'_, 'p> {
        self.model.view(
            &self.world,
            BoardServices {
                facts: &self.facts,
                history: &self.history,
                resources: None,
            },
        )
    }

    fn put(&mut self, key: &str, zone: ZoneId, owner: SeatId, controller: SeatId) -> EntityRef {
        let definition = CardDefId(
            self.pack
                .cards
                .iter()
                .position(|card| {
                    self.pack.strings[card.card_id.to_native() as usize].as_str() == key
                })
                .unwrap() as u32,
        );
        let id = self
            .world
            .add_entity(
                EntityState {
                    definition,
                    owner,
                    controller,
                    keywords: self.model.printed_keywords(definition).unwrap(),
                    ..EntityState::default()
                },
                Location {
                    zone,
                    slot: self.world.members(zone).unwrap().len() as u16,
                },
            )
            .unwrap();
        self.world.bind_entity(id).unwrap()
    }

    fn move_member(
        &mut self,
        members: &mut ShowdownMembers,
        member: EntityRef,
        to: ZoneId,
        incarnation: IncarnationChange,
    ) -> EntityRef {
        let from = self.view().entity_zone(member).unwrap();
        let arrived = move_to(&mut self.world, member, to, incarnation).unwrap();
        self.rules
            .clear_empower_after_move(&mut self.world, &mut self.facts, from, arrived)
            .unwrap();
        self.facts.retain_live(&self.world);
        self.rules
            .after_zone_move(members, &self.view(), from, to)
            .unwrap();
        arrived
    }

    fn open(&self, combat: bool) -> ShowdownMembers {
        self.rules
            .open(
                &self.view(),
                ShowdownStart {
                    battlefield: self.zones.fields[0],
                    attacker: A,
                    previous_controller: combat.then_some(B),
                    combat,
                },
            )
            .unwrap()
    }

    fn capture(&self, members: ShowdownMembers) -> Vec<CapturedTrigger> {
        self.rules
            .end_events(members, &self.view())
            .iter()
            .flat_map(|event| {
                self.triggers
                    .capture(&self.world, &self.view(), event, A, |_, _| 0)
                    .unwrap()
            })
            .collect()
    }

    fn resolve(&mut self, trigger: CapturedTrigger) {
        let prepared = self
            .triggers
            .prepare(
                trigger,
                &self.view(),
                Announcement {
                    accepted: true,
                    targets: Default::default(),
                    payment: None,
                },
            )
            .unwrap()
            .unwrap();
        let mut vm = prepared.start(self.pack, 1).unwrap();
        assert!(matches!(
            vm.advance(self, 120).unwrap(),
            Progress::Complete(_)
        ));
        let rules = self.rules.witness_might_layers(&self.view()).unwrap();
        self.model.replace_rules(rules).unwrap();
    }
}

impl ExprHost for Fixture<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.view().entities()
    }
    fn is_live(&self, object: EntityRef) -> bool {
        self.view().is_live(object)
    }
    fn entity_zone(&self, object: EntityRef) -> Option<ZoneId> {
        self.view().entity_zone(object)
    }
    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        self.view().zone_kind(zone)
    }
    fn counter(&self, object: EntityRef, counter: u32) -> Option<i32> {
        self.view().counter(object, counter)
    }
}

impl VmHost for Fixture<'_> {
    fn emit(&mut self, origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        let VmIntent::SetCounter {
            target,
            counter,
            amount,
        } = intent
        else {
            panic!("unexpected Witness intent {intent:?}");
        };
        assert_eq!(counter, self.rules.empowered_counter());
        let change = self
            .rules
            .set_empowered(
                &mut self.world,
                &mut self.facts,
                origin.actor,
                target,
                amount,
            )
            .unwrap();
        self.empowerment_events.extend(change);
        Ok(HostStep::Complete(VmOutcome {
            status: if change.is_some() {
                OutcomeStatus::Applied
            } else {
                OutcomeStatus::Fizzled
            },
            actual_count: i32::from(change.is_some()),
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

// The frozen release's Fight or Flight goldens return Witness to A.base
// before either Focus pass. Its original board incarnation still observes
// CombatEnd and applies the signed Empower status and +2 Might declaration.
#[test]
#[ignore = "requires the real V136 candidate at TCG_RIFTBOUND_SHOWDOWN_MEMBERS_PACK"]
fn actual_mournful_witness_empowers_once_after_board_movement() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.snapshot_id, SNAPSHOT);
    let mut fixture = Fixture::new(&pack);
    let fields = fixture.zones.fields;
    let base = fixture.zones.owned(A, SeatZone::Base).unwrap();
    let hand = fixture.zones.owned(A, SeatZone::Hand).unwrap();
    let source = fixture.put(WITNESS, fields[0], A, A);
    let defender = fixture.put("riftbound:veteran-poro", fields[0], B, B);
    let mut members = fixture.open(true);
    assert_eq!(members.participants(), [source, defender]);
    let arrived = fixture.move_member(&mut members, source, base, IncarnationChange::Preserve);
    assert_eq!(arrived, source);
    assert_eq!(members.participants(), [source, defender]);
    let might = pack_symbol(pack.body, "stat", "might").unwrap();
    assert_eq!(fixture.view().derived_stat(source, might), Some(2));
    let [capture] = fixture.capture(members).try_into().unwrap();
    assert_eq!((capture.origin.actor, capture.donor), (A, source));
    assert!(!capture.optional);
    assert!(fixture.empowerment_events.is_empty());

    fixture.resolve(capture.clone());
    assert_eq!(
        fixture.empowerment_events,
        [EmpowerChange {
            actor: A,
            object: source,
            empowered: true
        }]
    );
    assert_eq!(fixture.view().derived_stat(source, might), Some(4));
    fixture.resolve(capture);
    assert_eq!(fixture.empowerment_events.len(), 1);
    assert_eq!(fixture.view().derived_stat(source, might), Some(4));

    let mut later = fixture.open(false);
    assert!(!later.is_combat());
    let in_hand = fixture.move_member(&mut later, source, hand, IncarnationChange::Advance);
    let new_source = fixture.move_member(&mut later, in_hand, base, IncarnationChange::Advance);
    assert_eq!(fixture.view().derived_stat(new_source, might), Some(2));
    assert_eq!(
        fixture
            .view()
            .counter(new_source, fixture.rules.empowered_counter()),
        Some(0)
    );
    assert!(fixture.capture(later).is_empty());
}

#[test]
#[ignore = "requires the real V136 candidate at TCG_RIFTBOUND_SHOWDOWN_MEMBERS_PACK"]
fn actual_showdown_tracks_late_arrivals_and_rejects_an_old_incarnation() {
    let bytes = archive();
    let pack = read_pack(&bytes).unwrap();
    let mut fixture = Fixture::new(&pack);
    let [field, other] = fixture.zones.fields;
    let base_a = fixture.zones.owned(A, SeatZone::Base).unwrap();
    let base_b = fixture.zones.owned(B, SeatZone::Base).unwrap();
    let hand = fixture.zones.owned(A, SeatZone::Hand).unwrap();
    let returned = fixture.put(WITNESS, field, A, A);
    let rejoined = fixture.put(WITNESS, field, A, A);
    let uninvolved = fixture.put(WITNESS, other, A, A);
    let pending = fixture.put(WITNESS, hand, A, A);
    let gear = fixture.put("riftbound:zhonya-s-hourglass", field, B, B);
    let enemy = fixture.put("riftbound:veteran-poro", base_b, B, B);
    let mut members = fixture.open(false);
    assert!(members.participants().is_empty());
    fixture.move_member(&mut members, enemy, field, IncarnationChange::Preserve);
    assert!(members.participants().is_empty());
    fixture
        .rules
        .begin_combat(&mut members, &fixture.view())
        .unwrap();
    assert_eq!(members.participants(), [returned, rejoined, enemy]);
    assert!(!members.participants().contains(&gear));

    let pending = fixture.move_member(&mut members, pending, field, IncarnationChange::Advance);
    assert_eq!(members.participants(), [returned, rejoined, enemy, pending]);
    assert_eq!(
        fixture.move_member(&mut members, pending, other, IncarnationChange::Preserve),
        pending
    );
    let in_hand = fixture.move_member(&mut members, returned, hand, IncarnationChange::Advance);
    let new_at_base =
        fixture.move_member(&mut members, in_hand, base_a, IncarnationChange::Advance);
    let off_field = fixture.move_member(&mut members, rejoined, hand, IncarnationChange::Advance);
    let new_at_field =
        fixture.move_member(&mut members, off_field, field, IncarnationChange::Advance);
    assert_eq!(members.participants(), [enemy, pending, new_at_field]);
    assert_ne!(new_at_field, rejoined);
    assert!(fixture.view().same_allocation(new_at_field, rejoined));
    assert!(!members.participants().contains(&new_at_base));
    assert!(!members.participants().contains(&uninvolved));
    let captures = fixture.capture(members);
    assert_eq!(
        captures
            .iter()
            .map(|capture| capture.origin.source)
            .collect::<Vec<_>>(),
        [pending, new_at_field]
    );
}
