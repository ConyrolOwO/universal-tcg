//! Exercise continuous characteristics from a real MTG archive.

use std::{env, fs};

use tcg_core::{
    CardDefId, EntityRef, EntityState, IncarnationChange, Location, SeatId, SeatMask, WorldState,
    ZoneId, ZoneSpec,
};
use tcg_ir::{
    ArchivedGamePack,
    eval::{EvalContext, ExprHost},
    play_spec::read_play_spec,
    vm::{
        HostStep, Origin, OutcomeStatus, Progress, TargetBindings, Vm, VmError, VmHost, VmIntent,
        VmOutcome,
    },
};
use tcg_mtg::layers::{LayerView, Layers, StaticEffect};
use tcg_pack::{ArchivedSlotKind, game_pack::read_pack};

const A: SeatId = SeatId::new(0).unwrap();
const B: SeatId = SeatId::new(1).unwrap();
const PUBLIC: SeatMask = SeatMask::one(A).union(SeatMask::one(B));

struct Recorder<'a> {
    view: LayerView<'a>,
    intents: Vec<VmIntent>,
}

impl ExprHost for Recorder<'_> {
    fn entities(&self) -> Vec<EntityRef> {
        self.view.entities()
    }
    fn entity_zone(&self, entity: EntityRef) -> Option<ZoneId> {
        self.view.entity_zone(entity)
    }
}

impl VmHost for Recorder<'_> {
    fn emit(&mut self, _: Origin, intent: VmIntent) -> Result<HostStep<VmOutcome>, VmError> {
        self.intents.push(intent);
        Ok(HostStep::Complete(VmOutcome {
            status: OutcomeStatus::Applied,
            actual_count: 1,
            excess: 0,
            destination: None,
            lki: None,
        }))
    }
}

fn lookup_symbol(pack: &ArchivedGamePack, kind: &str, name: &str) -> u32 {
    pack.schema
        .symbols
        .iter()
        .find(|symbol| {
            pack.strings[symbol.kind.to_native() as usize].as_str() == kind
                && pack.strings[symbol.name.to_native() as usize].as_str() == name
        })
        .unwrap()
        .id
        .to_native()
}

fn card(pack: &ArchivedGamePack, code: &str) -> CardDefId {
    CardDefId(
        pack.cards
            .iter()
            .position(|card| pack.strings[card.card_id.to_native() as usize].as_str() == code)
            .unwrap() as u32,
    )
}

fn slot_indices(pack: &ArchivedGamePack, card: CardDefId) -> std::ops::Range<u32> {
    let slots = &pack.cards[card.0 as usize].slots;
    let start = slots.start.to_native();
    start..start + slots.len.to_native()
}

fn static_slots(pack: &ArchivedGamePack, card: CardDefId) -> Vec<u32> {
    slot_indices(pack, card)
        .filter(|&slot| {
            matches!(
                pack.bytecode.slots[slot as usize].kind,
                ArchivedSlotKind::StaticAbility
            )
        })
        .collect()
}

fn effect_slot(pack: &ArchivedGamePack, card: CardDefId) -> u32 {
    slot_indices(pack, card)
        .find(|&slot| {
            matches!(
                pack.bytecode.slots[slot as usize].kind,
                ArchivedSlotKind::Effect
            )
        })
        .unwrap()
}

fn zone(world: &mut WorldState, pack: &ArchivedGamePack, name: &str) -> ZoneId {
    world
        .add_zone(ZoneSpec {
            kind: lookup_symbol(pack, "zone", name) as u8,
            owner: None,
            visible_to: PUBLIC,
        })
        .unwrap()
}

fn add(
    world: &mut WorldState,
    pack: &ArchivedGamePack,
    code: &str,
    actor: SeatId,
    zone: ZoneId,
) -> EntityRef {
    let state = EntityState {
        definition: card(pack, code),
        owner: actor,
        controller: actor,
        ..EntityState::default()
    };
    let slot = world.members(zone).unwrap().len() as u16;
    let id = world.add_entity(state, Location { zone, slot }).unwrap();
    world.bind_entity(id).unwrap()
}

fn move_to(world: &mut WorldState, object: EntityRef, zone: ZoneId) -> EntityRef {
    let slot = world.members(zone).unwrap().len() as u16;
    world
        .move_entity(
            object.entity,
            Location { zone, slot },
            IncarnationChange::Advance,
        )
        .unwrap();
    world.bind_entity(object.entity).unwrap()
}

fn effect<'p>(
    layers: &Layers<'p>,
    pack: &'p ArchivedGamePack,
    world: &WorldState,
    source: EntityRef,
    timestamp: u64,
    expected_slots: usize,
) -> StaticEffect<'p> {
    let def = world.resolve_entity(source).unwrap().definition;
    let slots = static_slots(pack, def);
    assert_eq!(slots.len(), expected_slots);
    layers
        .static_effect(source, def, timestamp, &slots)
        .unwrap()
}

fn legal_target(
    pack: &ArchivedGamePack,
    view: &LayerView<'_>,
    source: EntityRef,
    candidate: EntityRef,
) -> bool {
    let card = view.card_definition(source).unwrap();
    let play = read_play_spec(pack, card).unwrap().unwrap();
    let actor = view.controller(source).unwrap();
    let eval = EvalContext {
        program: play.program(),
        pack,
        host: view,
        registers: &Default::default(),
        inputs: &Default::default(),
        targets: &Default::default(),
        actor,
        source,
    };
    eval.filter(play.targets[0].item_filter.index, candidate)
        .unwrap()
}

fn power_toughness(view: &LayerView<'_>, entity: EntityRef) -> (Option<i32>, Option<i32>) {
    let object = view.object(entity).unwrap();
    (object.power, object.toughness)
}

fn main() {
    let mut args = env::args_os().skip(1);
    let file = args
        .next()
        .expect("usage: archived_layers MTG_PACK [--opalescence]");
    let check_opalescence = args.next().is_some_and(|flag| {
        assert_eq!(flag, "--opalescence");
        true
    });
    assert!(args.next().is_none());
    let bytes = fs::read(file).unwrap();
    let pack = read_pack(&bytes).unwrap();
    assert_eq!(pack.header.game_id, "mtg");
    assert_eq!(
        pack.header.snapshot_id,
        "081277144281559e6c53594cc75e34380376b68e2e9a1bb760872a82ba3c80fc"
    );
    let pack = pack.body;
    let layers = Layers::from_pack(pack).unwrap();
    let mut world = WorldState::new(2).unwrap();
    let field = zone(&mut world, pack, "battlefield");
    let grave = zone(&mut world, pack, "graveyard");
    let stack = zone(&mut world, pack, "stack");
    let forest = add(
        &mut world,
        pack,
        "mtg:b34bb2dc-c1af-4d77-b0b3-a0fb342a5fc6",
        A,
        field,
    );
    let evening = add(
        &mut world,
        pack,
        "mtg:c56ea5ce-c8de-46c2-a8dd-bdd41467a28c",
        A,
        field,
    );
    let humility = add(
        &mut world,
        pack,
        "mtg:ed7bdb3e-5c51-4547-9266-76a791e0b2b0",
        B,
        field,
    );
    let anthem = add(
        &mut world,
        pack,
        "mtg:e3886fe8-9b76-4613-8891-4ec74657c087",
        A,
        field,
    );
    let own_warden = add(
        &mut world,
        pack,
        "mtg:f3fad295-1af2-4ecc-8546-b121ad6be27b",
        A,
        field,
    );
    let opposing_warden = add(
        &mut world,
        pack,
        "mtg:6ca2a89e-7032-4864-b4e9-66f3178f90ab",
        B,
        field,
    );
    let wall = add(
        &mut world,
        pack,
        "mtg:5f601f48-d24b-4883-9fde-b3f620e7c9ea",
        A,
        field,
    );
    let disenchant = add(
        &mut world,
        pack,
        "mtg:a7e97fa9-4b72-4548-b854-5be5f18a6f1a",
        A,
        stack,
    );
    let image = add(
        &mut world,
        pack,
        "mtg:4a40cee1-fc09-4f97-aef8-440778d8c0ca",
        A,
        stack,
    );

    let unlayered = layers.calculate(&world, &[], &[], 1).unwrap();
    assert!(!legal_target(pack, &unlayered, disenchant, forest));
    assert_eq!(power_toughness(&unlayered, wall), (Some(0), Some(4)));
    let warden_slot = effect_slot(pack, unlayered.card_definition(own_warden).unwrap());
    assert!(
        unlayered
            .object(own_warden)
            .unwrap()
            .has_ability(warden_slot)
    );
    let static_effects = [
        effect(&layers, pack, &world, anthem, 3, 1),
        effect(&layers, pack, &world, evening, 2, 1),
        // Both archived clauses describe the same original continuous effect.
        effect(&layers, pack, &world, humility, 1, 2),
    ];
    let view = layers.calculate(&world, &static_effects, &[], 1).unwrap();
    assert!(legal_target(pack, &view, disenchant, forest));
    assert_eq!(power_toughness(&view, own_warden), (Some(2), Some(2)));
    assert_eq!(power_toughness(&view, opposing_warden), (Some(1), Some(1)));
    assert!(!view.object(own_warden).unwrap().has_ability(warden_slot));
    assert_eq!(power_toughness(&view, wall), (Some(2), Some(2)));

    let image_def = view.card_definition(image).unwrap();
    let play = read_play_spec(pack, image_def).unwrap().unwrap();
    let bind = play.targets[0].bind.index;
    assert!(legal_target(pack, &view, image, wall));
    let mut vm = Vm::new(
        pack,
        image_def,
        effect_slot(pack, image_def),
        Origin {
            actor: A,
            source: image,
            chain_item: Some(1),
        },
        TargetBindings::from([(bind, vec![wall])]),
        Vec::new(),
    )
    .unwrap();
    let mut recorder = Recorder {
        view,
        intents: Vec::new(),
    };
    assert!(matches!(
        vm.advance(&mut recorder, 100).unwrap(),
        Progress::Complete(None)
    ));
    let [modifier, VmIntent::Draw { player, count: 1 }] = recorder.intents.as_slice() else {
        panic!("Twisted Image swap then draw")
    };
    assert_eq!(*player, A);
    let resolved = [layers
        .resolved_effect(4, 2, std::slice::from_ref(modifier))
        .unwrap()];
    move_to(&mut world, humility, grave);
    let swapped = layers
        .calculate(&world, &static_effects, &resolved, 1)
        .unwrap();
    assert_eq!(power_toughness(&swapped, wall), (Some(5), Some(1)));
    assert!(swapped.object(own_warden).unwrap().has_ability(warden_slot));
    let expired = layers
        .calculate(&world, &static_effects, &resolved, 2)
        .unwrap();
    assert_eq!(power_toughness(&expired, wall), (Some(1), Some(5)));
    let moved = move_to(&mut world, wall, grave);
    let returned = move_to(&mut world, moved, field);
    let fresh = layers
        .calculate(&world, &static_effects, &resolved, 1)
        .unwrap();
    assert!(fresh.object(wall).is_none());
    assert_eq!(power_toughness(&fresh, returned), (Some(1), Some(5)));
    println!(
        "Actual Enchanted Evening, Humility, Glorious Anthem and Twisted Image passed layers 4/6/7 and expiration checks."
    );

    if check_opalescence {
        let opalescence = add(
            &mut world,
            pack,
            "mtg:59489b46-9d02-4f3c-bcd0-884e7605e9a5",
            B,
            field,
        );
        let recent_humility = world.bind_entity(humility.entity).unwrap();
        let humility = move_to(&mut world, recent_humility, field);
        let effects = [
            effect(&layers, pack, &world, opalescence, 1, 2),
            effect(&layers, pack, &world, evening, 3, 1),
            effect(&layers, pack, &world, humility, 4, 2),
        ];
        let view = layers.calculate(&world, &effects, &[], 1).unwrap();
        let creature = lookup_symbol(pack, "card_type", "creature");
        let enchantment = lookup_symbol(pack, "card_type", "enchantment");
        let land = lookup_symbol(pack, "card_type", "land");
        assert!(view.object(forest).unwrap().has_type(creature));
        assert!(view.object(forest).unwrap().has_type(enchantment));
        assert!(view.object(forest).unwrap().has_type(land));
        assert!(!view.object(opalescence).unwrap().has_type(creature));
        assert_eq!(power_toughness(&view, forest), (Some(1), Some(1)));
        assert_eq!(power_toughness(&view, humility), (Some(1), Some(1)));
        let humility_def = view.card_definition(humility).unwrap();
        assert!(
            static_slots(pack, humility_def)
                .iter()
                .all(|&slot| !view.object(humility).unwrap().has_ability(slot))
        );
        println!(
            "Actual Opalescence waited for later Enchanted Evening. Humility retained its original affected objects through loss of its own ability."
        );
    }
}
