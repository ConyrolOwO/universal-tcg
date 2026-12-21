use tcg_core::{EntityState, IncarnationChange, Location, WorldState, ZoneSpec};
use tcg_pack::game_pack::{CellValue, PackBytes, SchemaSymbol, SlotKind, read_pack};

use crate::{
    Opcode,
    vm::{
        HostStep, Origin, OutcomeStatus, Progress, TargetBindings, Vm, VmHost, VmOutcome,
        tests::{Body, packed},
    },
};

use super::*;

struct CounterHost {
    world: WorldState,
    requests: Vec<VmIntent>,
}

impl ExprHost for CounterHost {
    fn entities(&self) -> Vec<EntityRef> {
        self.world
            .entities()
            .filter_map(|(id, _)| self.world.bind_entity(id))
            .collect()
    }

    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.world.resolve_entity(entity)?;
        Some(self.world.locate(entity.entity)?.zone)
    }

    fn zone_kind(&self, zone: ZoneId) -> Option<u32> {
        Some(self.world.zone(zone)?.kind.into())
    }

    fn zone_members(&self, zone: ZoneId) -> Option<Vec<EntityRef>> {
        self.world
            .members(zone)?
            .iter()
            .map(|id| self.world.bind_entity(*id))
            .collect()
    }

    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        Some(self.world.resolve_entity(entity)?.controller)
    }

    fn has_card_type(&self, entity: EntityRef, card_type: u32) -> Option<bool> {
        self.world.resolve_entity(entity)?;
        Some(card_type == 3)
    }
}

impl VmHost for CounterHost {
    fn emit(&mut self, _origin: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        self.requests.push(intent);
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 0,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

fn grant_branch(
    body: &mut Body,
    filter: CellValue,
    targets: CellValue,
    amount: CellValue,
) -> CellValue {
    let source = body.node("self", &[]);
    let condition = body.node("matches", &[("entity", source), ("filter", filter)]);
    let intent = body.node(
        "add_counters",
        &[
            ("targets", targets),
            ("counter", CellValue::Symbol(2)),
            ("amount", amount),
        ],
    );
    let emit = body.instruction(
        Opcode::EmitIntent,
        &[("intent", intent), ("bind", CellValue::Null)],
    );
    let then = body.list([emit]);
    let otherwise = body.list([]);
    body.instruction(
        Opcode::Branch,
        &[
            ("condition", condition),
            ("then", then),
            ("else", otherwise),
        ],
    )
}

fn counter_pack(amount: i64) -> PackBytes {
    let mut body = Body::default();
    let source = body.node("self", &[]);
    let base = body.node("zone_kind", &[("zone", CellValue::Symbol(0))]);
    let shared_area = body.node("zone_kind", &[("zone", CellValue::Symbol(1))]);
    let unit = body.node("card_type", &[("card_type", CellValue::Symbol(3))]);
    let board_zones = body.list([base, shared_area]);
    let board = body.node("any_of", &[("filters", board_zones)]);
    let board_units = body.list([board, unit]);
    let own_scope = body.node("all", &[("filters", board_units)]);
    let source_only = body.list([source]);
    let own = body.node("entities", &[("entities", source_only)]);
    let amount = body.constant(amount);
    let first = grant_branch(&mut body, own_scope, own, amount);

    let area_members = body.list([shared_area, unit]);
    let local_scope = body.node("all", &[("filters", area_members)]);
    let local_zone = body.node("entity_zone", &[("entity", source)]);
    let actor = body.node("actor", &[]);
    let controlled = body.node("controlled_by", &[("player", actor)]);
    let original_source = body.node("entity", &[("entity", source)]);
    let other = body.node("not", &[("filter", original_source)]);
    let local_filters = body.list([unit, controlled, other]);
    let local = body.node("all", &[("filters", local_filters)]);
    let recipients = body.node("zone_members", &[("zone", local_zone), ("filter", local)]);
    let second = grant_branch(&mut body, local_scope, recipients, amount);
    let root = body.root([first, second]);
    packed(
        vec![(body, root, SlotKind::Effect, None)],
        &[
            "fixture",
            "zone",
            "base",
            "shared_area",
            "counter",
            "marker",
            "card_type",
            "unit",
        ],
        [(1, 2, 1), (1, 3, 2), (4, 5, 7), (6, 7, 3)]
            .map(|(kind, name, id)| SchemaSymbol {
                kind,
                name,
                id,
                arg_kinds: Vec::new(),
            })
            .to_vec(),
    )
}

#[test]
fn counter_batches_follow_the_original_source_and_current_zone_order() {
    let bytes = counter_pack(1);
    let pack = read_pack(&bytes).unwrap();
    for destination in ["base", "other_area", "leave_and_return"] {
        let mut world = WorldState::new(2).unwrap();
        let [base, here, there, hand] = [1, 2, 2, 4].map(|kind| {
            world
                .add_zone(ZoneSpec {
                    kind,
                    ..ZoneSpec::default()
                })
                .unwrap()
        });
        let mut place = |zone, slot, seat| {
            world
                .add_entity(
                    EntityState {
                        controller: SeatId::new(seat).unwrap(),
                        ..EntityState::default()
                    },
                    Location { zone, slot },
                )
                .unwrap()
        };
        let source_id = place(here, 0, 0);
        place(here, 1, 0);
        let lower_id = place(there, 0, 0);
        let higher_id = place(there, 0, 0);
        place(there, 2, 1);
        let source = world.bind_entity(source_id).unwrap();
        let friends_in_zone_order = vec![
            world.bind_entity(higher_id).unwrap(),
            world.bind_entity(lower_id).unwrap(),
        ];

        let mut world_move = |zone, change| {
            world
                .move_entity(source_id, Location { zone, slot: 0 }, change)
                .unwrap();
        };
        let request = |targets| VmIntent::AddCounters {
            targets,
            counter: 7,
            amount: 1,
        };
        let expected = match destination {
            "base" => {
                world_move(base, IncarnationChange::Preserve);
                vec![request(vec![source])]
            }
            "other_area" => {
                world_move(there, IncarnationChange::Preserve);
                vec![request(vec![source]), request(friends_in_zone_order)]
            }
            _ => {
                world_move(hand, IncarnationChange::Advance);
                world_move(there, IncarnationChange::Advance);
                Vec::new()
            }
        };
        let mut host = CounterHost {
            world,
            requests: Vec::new(),
        };
        let origin = Origin {
            actor: SeatId::default(),
            source,
            chain_item: None,
        };
        let mut vm = Vm::new(
            pack.body,
            CardDefId(0),
            0,
            origin,
            TargetBindings::new(),
            Vec::new(),
        )
        .unwrap();
        assert_eq!(vm.advance(&mut host, 16).unwrap(), Progress::Complete(None));
        assert_eq!(host.requests, expected, "{destination}");
    }
}
