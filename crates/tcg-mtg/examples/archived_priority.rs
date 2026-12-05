//! Execute the priority and APNAP probes against a caller-supplied MTG pack.

use std::{convert::Infallible, env, fs};

use tcg_core::{
    CardDefId, EntityRef, EntityState, IncarnationChange, Location, SeatId, SeatMask, WorldState,
    ZoneId, ZoneSpec,
};
use tcg_ir::{
    ArchivedGamePack, RuleProgram,
    activation_spec::read_activation_spec,
    eval::{EvalContext, ExprHost},
    play_spec::{ObjectCostActionRef, PaymentRef, TimingRef, read_play_spec},
    trigger_spec::read_trigger_spec,
    vm::{
        Bindings, HostStep, Orientation, Origin, OutcomeStatus, Progress, TargetBindings, Vm,
        VmError, VmHost, VmIntent, VmModifier, VmOutcome,
    },
};
use tcg_mtg::priority::{Action, Pass, Priority, StackId, State, TriggerCondition};
use tcg_pack::{
    ArchivedCellValue, ArchivedSlotKind,
    game_pack::{ArchivedSlotStatus, read_pack},
};

const ACTIVE: SeatId = SeatId::new(0).unwrap();
const OTHER: SeatId = SeatId::new(1).unwrap();
const BOTH: SeatMask = SeatMask::one(ACTIVE).union(SeatMask::one(OTHER));
static BINDINGS: Bindings = Bindings::new();
static TARGETS: TargetBindings = TargetBindings::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    Permanent(EntityRef),
    Spell {
        source: EntityRef,
        target: EntityRef,
    },
    Trigger {
        source: EntityRef,
        card: CardDefId,
        slot: u32,
    },
}

struct Probe<'p> {
    pack: &'p ArchivedGamePack,
    world: WorldState,
    life: [i32; 2],
    green: [i32; 2],
    modifiers: Vec<(EntityRef, VmModifier)>,
}

impl ExprHost for Probe<'_> {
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

    fn controller(&self, entity: EntityRef) -> Option<SeatId> {
        Some(self.world.resolve_entity(entity)?.controller)
    }

    fn orientation(&self, entity: EntityRef) -> Option<Orientation> {
        match self.world.resolve_entity(entity)?.orientation {
            0 => Some(Orientation::Ready),
            1 => Some(Orientation::Exhausted),
            _ => None,
        }
    }

    fn has_card_type(&self, entity: EntityRef, id: u32) -> Option<bool> {
        assert_eq!(id, symbol(self.pack, "card_type", "creature"));
        let state = self.world.resolve_entity(entity)?;
        let line = type_line(self.pack, state.definition);
        let before_subtypes = line.split_once(" — ").map_or(line, |(prefix, _)| prefix);
        Some(
            before_subtypes
                .split_ascii_whitespace()
                .any(|word| word == "Creature"),
        )
    }

    fn has_trait(&self, entity: EntityRef, id: u32) -> Option<bool> {
        assert_eq!(id, symbol(self.pack, "trait", "Forest"));
        let state = self.world.resolve_entity(entity)?;
        let line = type_line(self.pack, state.definition);
        Some(
            line.split_once(" — ").is_some_and(|(_, types)| {
                types.split_ascii_whitespace().any(|name| name == "Forest")
            }),
        )
    }
}

impl VmHost for Probe<'_> {
    fn emit(&mut self, _: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        match intent {
            VmIntent::GainLife { player, amount } => self.life[player.index() as usize] += amount,
            VmIntent::AddResource {
                player,
                resource,
                count,
            } => {
                assert_eq!(resource, symbol(self.pack, "resource", "mana_green"));
                self.green[player.index() as usize] += count;
            }
            VmIntent::AddModifier {
                target, modifier, ..
            } => self.modifiers.push((target, modifier)),
            _ => panic!("unexpected archived probe intent {intent:?}"),
        }
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

impl<'p> Probe<'p> {
    fn context(
        &self,
        program: RuleProgram<'p>,
        actor: SeatId,
        source: EntityRef,
    ) -> EvalContext<'_, 'p, Self> {
        EvalContext {
            program,
            pack: self.pack,
            host: self,
            registers: &BINDINGS,
            inputs: &BINDINGS,
            targets: &TARGETS,
            actor,
            source,
        }
    }

    fn add_zone(&mut self, name: &str) -> ZoneId {
        self.world
            .add_zone(ZoneSpec {
                kind: symbol(self.pack, "zone", name) as u8,
                owner: None,
                visible_to: BOTH,
            })
            .unwrap()
    }

    fn add(&mut self, code: &str, actor: SeatId, zone: ZoneId) -> EntityRef {
        let definition = card(self.pack, code);
        let state = EntityState {
            definition,
            owner: actor,
            controller: actor,
            ..EntityState::default()
        };
        let slot = self.world.members(zone).unwrap().len() as u16;
        let id = self
            .world
            .add_entity(state, Location { zone, slot })
            .unwrap();
        self.world.bind_entity(id).unwrap()
    }

    fn move_to(&mut self, entity: EntityRef, zone: ZoneId) -> EntityRef {
        assert!(self.world.resolve_entity(entity).is_some());
        let slot = self.world.members(zone).unwrap().len() as u16;
        self.world
            .move_entity(
                entity.entity,
                Location { zone, slot },
                IncarnationChange::Advance,
            )
            .unwrap();
        self.world.bind_entity(entity.entity).unwrap()
    }

    fn run(&mut self, card: CardDefId, slot: u32, origin: Origin, bindings: TargetBindings) {
        let mut vm = Vm::new(self.pack, card, slot, origin, bindings, Vec::new()).unwrap();
        assert!(matches!(
            vm.advance(self, 256).unwrap(),
            Progress::Complete(None)
        ));
    }

    fn resolve(&mut self, priority: &mut Priority<Item>, destination: ZoneId) {
        let object = priority.resolving().expect("passes selected one object");
        let id = object.id;
        let actor = object.controller;
        let chain_item = Some(u32::try_from(id.get()).unwrap());
        match object.value {
            Item::Permanent(source) => {
                let entrant = self.move_to(source, destination);
                self.capture_entry(priority, entrant);
            }
            Item::Spell { source, target } => {
                let card = self.world.resolve_entity(source).unwrap().definition;
                let play = read_play_spec(self.pack, card).unwrap().unwrap();
                let [spec] = play.targets.as_slice() else {
                    panic!("growth has one target")
                };
                let legal = self
                    .context(play.program(), actor, source)
                    .filter(spec.item_filter.index, target)
                    .unwrap();
                let bindings = TargetBindings::from([(
                    spec.bind.index,
                    if legal { vec![target] } else { Vec::new() },
                )]);
                self.run(
                    card,
                    effect_slots(self.pack, card).next().unwrap(),
                    Origin {
                        actor,
                        source,
                        chain_item,
                    },
                    bindings,
                );
                self.move_to(source, destination);
            }
            Item::Trigger { source, card, slot } => self.run(
                card,
                slot,
                Origin {
                    actor,
                    source,
                    chain_item,
                },
                TargetBindings::new(),
            ),
        }
        priority.finish_resolution(id).unwrap();
    }

    fn capture_entry(&self, priority: &mut Priority<Item>, entrant: EntityRef) {
        for (id, entity) in self.world.entities() {
            let source = self.world.bind_entity(id).unwrap();
            let zone = self
                .entity_zone(source)
                .and_then(|zone| self.zone_kind(zone))
                .unwrap();
            let card = entity.definition;
            for slot in effect_slots(self.pack, card) {
                let Some(spec) = read_trigger_spec(self.pack, card, slot).unwrap() else {
                    continue;
                };
                if spec.event.event.name != "permanent_enters"
                    || !spec.active_zones.iter().any(|allowed| allowed.id == zone)
                {
                    continue;
                }
                assert!(!spec.optional && spec.targets.is_empty() && spec.condition.is_none());
                let actor = entity.controller;
                let filter = spec.event.subject.unwrap();
                if self
                    .context(spec.program(), actor, source)
                    .filter(filter.index, entrant)
                    .unwrap()
                {
                    priority
                        .capture_trigger(
                            actor,
                            TriggerCondition::Event,
                            Item::Trigger { source, card, slot },
                        )
                        .unwrap();
                }
            }
        }
    }

    fn tap_forest(&mut self, actor: SeatId, source: EntityRef) -> Result<(), Infallible> {
        let card = self.world.resolve_entity(source).unwrap().definition;
        let slot = effect_slots(self.pack, card).next().unwrap();
        let spec = read_activation_spec(self.pack, card, slot)
            .unwrap()
            .unwrap();
        assert!(
            matches!(spec.timing, TimingRef::ImmediateNamed(timing) if timing.name == "mana_ability")
        );
        assert!(spec.targets.is_empty());
        let [stage] = spec.cost.stages.as_slice() else {
            panic!("one tap stage")
        };
        let [
            PaymentRef::Object {
                action: ObjectCostActionRef::Exhaust,
                candidates,
                count: [1, 1],
                ..
            },
        ] = stage.payments.as_slice()
        else {
            panic!("one tap")
        };
        let eval = self.context(spec.program(), actor, source);
        assert!(eval.bool(spec.condition.unwrap().index).unwrap());
        assert!(eval.filter(candidates.index, source).unwrap());
        self.world.set_orientation(source.entity, 1).unwrap();
        self.run(
            card,
            slot,
            Origin {
                actor,
                source,
                chain_item: None,
            },
            TargetBindings::new(),
        );
        Ok(())
    }
}

fn effect_slots(pack: &ArchivedGamePack, card: CardDefId) -> impl Iterator<Item = u32> + '_ {
    let span = &pack.cards[card.0 as usize].slots;
    let start = span.start.to_native();
    (start..start + span.len.to_native()).filter(|&slot| {
        let slot = &pack.bytecode.slots[slot as usize];
        matches!(slot.kind, ArchivedSlotKind::Effect)
            && matches!(slot.status, ArchivedSlotStatus::Executable)
    })
}

fn type_line(pack: &ArchivedGamePack, card: CardDefId) -> &str {
    let card = &pack.cards[card.0 as usize];
    let object = &card.payload.nodes[card.payload_root.to_native() as usize];
    let start = object.fields.start.to_native() as usize;
    let end = start + object.fields.len.to_native() as usize;
    let operand = card.payload.operands[start..end]
        .iter()
        .find(|op| pack.strings[op.key.to_native() as usize].as_str() == "type_line")
        .unwrap();
    let ArchivedCellValue::String(name) = operand.value else {
        panic!("type_line text")
    };
    pack.strings[name.to_native() as usize].as_str()
}

fn card(pack: &ArchivedGamePack, code: &str) -> CardDefId {
    CardDefId(
        pack.cards
            .iter()
            .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == code)
            .unwrap() as u32,
    )
}

fn symbol(pack: &ArchivedGamePack, namespace: &str, name: &str) -> u32 {
    pack.schema
        .symbols
        .iter()
        .find(|symbol| {
            pack.strings[symbol.kind.to_native() as usize].as_str() == namespace
                && pack.strings[symbol.name.to_native() as usize].as_str() == name
        })
        .unwrap()
        .id
        .to_native()
}

fn resolve_top(
    probe: &mut Probe<'_>,
    priority: &mut Priority<Item>,
    top: StackId,
    destination: ZoneId,
) {
    let State::Priority(first) = priority.state() else {
        panic!("priority must be open")
    };
    let Pass::NextPlayer(second) = priority.pass(first).unwrap() else {
        panic!("two seats")
    };
    assert_eq!(priority.pass(second).unwrap(), Pass::Resolve(top));
    probe.resolve(priority, destination);
}

fn main() {
    let path = env::args_os()
        .nth(1)
        .expect("usage: archived_priority PATH_TO_MTG_PACK");
    let data = fs::read(path).unwrap();
    let pack = read_pack(&data).unwrap();
    assert_eq!(pack.header.game_id, "mtg");
    assert_eq!(
        pack.header.snapshot_id,
        "081277144281559e6c53594cc75e34380376b68e2e9a1bb760872a82ba3c80fc"
    );
    let mut probe = Probe {
        pack: pack.body,
        world: WorldState::new(2).unwrap(),
        life: [20; 2],
        green: [0; 2],
        modifiers: Vec::new(),
    };
    let battlefield = probe.add_zone("battlefield");
    let stack_zone = probe.add_zone("stack");
    let hand = probe.add_zone("hand");
    let graveyard = probe.add_zone("graveyard");
    let soul = "mtg:f3fad295-1af2-4ecc-8546-b121ad6be27b";
    let essence = "mtg:6ca2a89e-7032-4864-b4e9-66f3178f90ab";
    let first = probe.add(soul, ACTIVE, battlefield);
    let second = probe.add(essence, ACTIVE, battlefield);
    let third = probe.add(soul, OTHER, battlefield);
    let forest = probe.add(
        "mtg:b34bb2dc-c1af-4d77-b0b3-a0fb342a5fc6",
        OTHER,
        battlefield,
    );
    let permanent = probe.add("mtg:3191c6ca-4d25-4ba3-bfe1-4aeab1295573", ACTIVE, hand);
    let growth = probe.add("mtg:5748ebf1-24e3-499d-ab7c-c2cebd462a24", OTHER, hand);

    let mut priority = Priority::new(2, ACTIVE).unwrap();
    priority.state_based_actions_checked(false).unwrap();
    let source = probe.move_to(permanent, stack_zone);
    let creature = priority
        .act(ACTIVE, Action::Cast(Item::Permanent(source)))
        .unwrap()
        .unwrap();
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.pass(ACTIVE).unwrap(), Pass::NextPlayer(OTHER));

    priority
        .activate_mana(OTHER, || probe.tap_forest(OTHER, forest))
        .unwrap();
    assert_eq!(probe.green, [0, 1]);
    assert_eq!(probe.orientation(forest), Some(Orientation::Exhausted));
    assert_eq!(
        priority
            .stack()
            .iter()
            .map(|item| item.id)
            .collect::<Vec<_>>(),
        [creature]
    );
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.state(), State::Priority(OTHER));
    let source = probe.move_to(growth, stack_zone);
    let instant = priority
        .act(
            OTHER,
            Action::Cast(Item::Spell {
                source,
                target: first,
            }),
        )
        .unwrap()
        .unwrap();
    priority.state_based_actions_checked(false).unwrap();
    resolve_top(&mut probe, &mut priority, instant, graveyard);
    assert_eq!(probe.modifiers.len(), 2);
    assert!(
        probe
            .modifiers
            .iter()
            .all(|(target, modifier)| *target == first
                && matches!(modifier, VmModifier::AddStat { amount: 3, .. }))
    );
    assert_eq!(probe.life, [20, 20]);
    assert_eq!(priority.stack().len(), 1);
    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.state(), State::Priority(ACTIVE));
    resolve_top(&mut probe, &mut priority, creature, battlefield);

    priority.state_based_actions_checked(false).unwrap();
    assert_eq!(priority.state(), State::ChooseTriggerOrder(ACTIVE));
    let [first_trigger, second_trigger] = priority.offered_triggers() else {
        panic!("two active triggers")
    };
    let first_id = first_trigger.id;
    let second_id = second_trigger.id;
    assert!(matches!(first_trigger.value, Item::Trigger {source, ..} if source == first));
    assert!(matches!(second_trigger.value, Item::Trigger {source, ..} if source == second));
    priority
        .put_triggers(ACTIVE, &[second_id, first_id])
        .unwrap();
    assert_eq!(priority.state(), State::ChooseTriggerOrder(OTHER));
    let [third_trigger] = priority.offered_triggers() else {
        panic!("one nonactive trigger")
    };
    let third_id = third_trigger.id;
    assert!(matches!(third_trigger.value, Item::Trigger {source, ..} if source == third));
    priority.put_triggers(OTHER, &[third_id]).unwrap();

    for (id, life) in [
        (third_id, [20, 21]),
        (first_id, [21, 21]),
        (second_id, [22, 21]),
    ] {
        priority.state_based_actions_checked(false).unwrap();
        assert_eq!(priority.state(), State::Priority(ACTIVE));
        assert_ne!(probe.life, life);
        resolve_top(&mut probe, &mut priority, id, graveyard);
        assert_eq!(probe.life, life);
    }
    assert!(priority.stack().is_empty());
    println!(
        "Archived Giant Growth and Forest passed stack/priority checks. Warden triggers resolved nonactive first and then in the active seat's chosen order."
    );
}
